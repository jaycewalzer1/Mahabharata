"""Turn the saved outcome pools into the report tables (out/tables.md)."""
import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from priors import KERN_W, MARKETS, ORIGIN_P, TAUS, draw_videos, too_small
from run import OUT, THRESHOLDS, exceed

H_HOURS = np.array([1, 6, 24, 72, 168, 720.0])
H_NAMES = ["1 h", "6 h", "24 h", "3 d", "7 d", "30 d"]
T_NAMES = ["10k", "100k", "1M", "10M", "100M"]
VGRID = 10 ** np.arange(1, 10.01, 0.5)  # clips posted in one burst
RGRID = 10 ** np.arange(1, 9.01, 0.5)   # clips posted per day
TDAYS = np.array([30, 180, 365, 730, 1460])
TARGETS = [0.1, 1.0, 5.0]               # shift in percentage points
ATTACK_V = [1e3, 1e4, 1e5, 1e6]
REPS = 24
AGES = np.array([0, 1, 6, 24, 72, 168, 720]) / 24  # days
P_WORLD, P_US = MARKETS["world"][1], MARKETS["us"][1]
SPEED_BINS = ((1, 12), (12, 23), (23, 47), (47, 720))  # hours from posting to correction


def small_arrived(hp, hours=H_HOURS):
    """Share of a small video's reach that has arrived by each horizon (first wave only)."""
    taus = TAUS * hp["tempo"]
    return np.array([ORIGIN_P @ (KERN_W * -np.expm1(-h / taus)).sum(axis=1) for h in hours])


def small_live(hp, hours=H_HOURS):
    """small_arrived, with each exposure fading at the half-life."""
    taus, nu = TAUS * hp["tempo"], np.log(2) / hp["half_life"]
    return np.array([ORIGIN_P @ (KERN_W * (np.exp(-h / taus) - np.exp(-nu * h)) / (taus * nu - 1)).sum(axis=1) for h in hours])


def touched(x, hp):
    """Share of people reached at least once when exposures per person average x, unevenly spread."""
    return 1 - (1 + x / hp["conc"]) ** -hp["conc"]


def stock(hp, unc, live, hours=H_HOURS):
    """Exposures still working at each horizon: most fade in days (live), a share fades slowly."""
    return (1 - hp["persist"]) * live + hp["persist"] * unc * 0.5 ** (hours / 24 / hp["slow_days"])


def moved_pp(hp, working, P):
    """Net shift, in percentage points of a population of P, from the exposures still working.

    Each is worth shift_pp * attention to whoever gets it, a person tops out at sat_pp,
    and exposure is spread unevenly across people (gamma, shape conc).
    """
    linear = hp["shift_pp"] * hp["attention"] * working / P
    return hp["sat_pp"] * touched(linear / hp["sat_pp"], hp)


def counts(p, V, reps, rng):
    """How many of V clips land on each simulated outcome, as [reps, outcomes]."""
    return rng.poisson(V * p["w"], (reps, len(p["w"])))


def burst(hp, p, V, reps, rng):
    """V clips posted at once. Exposures before correction, raw and faded, as [reps, horizon]."""
    N = counts(p, V, reps, rng)
    return N @ p["unc"] + V * p["small"] * small_arrived(hp), N @ p["live"] + V * p["small"] * small_live(hp)


def views(p, V, reps, rng):
    """Total views of V clips after 30 days, as [reps]."""
    return counts(p, V, reps, rng) @ p["total"][:, -1] + V * p["small"]


def sustained(hp, p, P, rate, reps, rng):
    """rate clips a day, every day. Standing shift in pp after each of TDAYS, as [reps, len(TDAYS)]."""
    w, n = p["w"], len(p["w"])
    fade, slow = hp["half_life"] / 24 / np.log(2), hp["slow_days"] / np.log(2)  # mean lifetimes, days
    at_edges = np.concatenate([np.zeros((n, 1)), p["live"]], axis=1)
    mid = 0.5 * (at_edges[:, 1:] + at_edges[:, :-1])
    young = sum(rng.poisson(rate * width * w, (reps, n)) @ mid[:, b] for b, width in enumerate(np.diff(AGES)))
    out = np.zeros((reps, len(TDAYS)))
    for j, T in enumerate(TDAYS):
        older = T - 30
        # clips older than 30 days: their faded reach at day 30, faded further since
        old = rng.poisson(rate * older * w, (reps, n)) @ p["live"][:, -1] * (fade * -np.expm1(-older / fade) / older) if older else 0
        live = young + old + rate * p["small"] * fade * -np.expm1(-T / fade)
        # the slow share of every clip posted so far, faded by its age
        lasting = (rng.poisson(rate * T * w, (reps, n)) @ p["unc"][:, -1] + rate * T * p["small"]) * (slow * -np.expm1(-T / slow) / T)
        out[:, j] = moved_pp(hp, (1 - hp["persist"]) * live + hp["persist"] * lasting, P)
    return out


@lru_cache
def run_args():
    """The seed and batch size run.py was started with."""
    return json.loads((OUT / "draws.json").read_text())["args"]


def per_draw(path):
    d = np.load(path)
    hp = json.loads(str(d["hp"]))
    rng = np.random.default_rng([11, int(path.stem)])
    org, us, swarm = ({key: d[f"{name}_{key}"].astype(float) for key in ("w", "total", "unc", "live", "small")} for name in ("org", "us", "swarm"))
    hack = {key: d[f"hack_{key}"].astype(float) for key in ("total", "unc", "live")}
    w, tot30 = org["w"], org["total"][:, -1]
    res = dict(hp=hp, p_unc=exceed(w, org["unc"]), p_tot=exceed(w, org["total"]), fast_p_unc=d["fast_p_unc"])

    with np.errstate(invalid="ignore", divide="ignore"):
        wt = w[:, None] * (tot30[:, None] >= THRESHOLDS)
        res["arrive"] = (wt.T @ org["total"]) / (wt.T @ tot30)[:, None]
        res["before"] = (wt.T @ org["unc"][:, -1]) / (wt.T @ tot30)
        wu = w[:, None] * (org["unc"][:, -1:] >= THRESHOLDS)
        res["alive"] = (wu.T @ org["live"]) / (wu.T @ org["unc"][:, -1])[:, None]

    # Reach lost to corrections. The run with and the run without share random numbers only
    # until the first correction, so videos must be picked on what was set before either
    # run (correctable or not, earliest hour a correction can appear), never on how they went.
    v = draw_videos(hp, run_args()["videos"], np.random.default_rng([run_args()["seed"], int(path.stem), 1]))
    kept = ~too_small(v["R"], v["seed"])
    assert np.allclose(v["w"][kept] / len(kept), w)
    able, lag = v["cmax"][kept] > 0, v["lag"][kept]
    lost, corrected = w * (d["none_total"] - tot30), w * tot30 * (d["org_onset"] < 720)
    groups = [able] + [able & (lag >= lo) & (lag < hi) for lo, hi in SPEED_BINS]
    res["corr_lost"], res["corr_reach"] = [lost[m].sum() for m in groups], [corrected[m].sum() for m in groups]
    # Placebo: videos that can never be corrected. A loss there is the two runs' random numbers and nothing else.
    res["placebo"], res["reach_all"] = [lost[~able].sum(), (w * tot30)[~able].sum()], (w * tot30).sum()

    # quantities with a real-world counterpart (section 8)
    res["mean_reach"] = w @ tot30 + org["small"]
    res["median_reach"] = float(d["org_median"])
    res["p_131k"], res["p_8m"] = w @ (tot30 > 131072), w @ (tot30 > 8388608)
    res["share_10k"] = (w @ (tot30 * (tot30 >= 1e4))) / res["mean_reach"]
    res["storm"] = views(org, 175_000, REPS, rng)
    res["ira_fb"] = P_US * touched(views(us, 80_000, REPS, rng) / P_US, hp)
    res["ira_ig"] = P_US * touched(views(us, 120_000, REPS, rng) / P_US, hp)
    res["ira_shift"] = sustained(hp, us, P_US, 376_000 / 730, REPS, rng)[:, 3]
    fade, slow, rho = hp["half_life"] / 24 / np.log(2), hp["slow_days"] / np.log(2), hp["persist"]
    per_day = 5 / 7  # 2.5 minutes a week of one-sided TV, counted as five 30-second exposures
    res["fox"] = moved_pp(hp, per_day * ((1 - rho) * fade + rho * slow * -np.expm1(-1460 / slow)), 1)
    res["election_day"] = hp["shift_pp"] * ((1 - rho) * 0.5 ** (60 * 24 / hp["half_life"]) + rho * 0.5 ** (60 / hp["slow_days"]))

    for name, p, P in (("world", org, P_WORLD), ("us", us, P_US), ("swarm", swarm, P_US)):
        shift = np.array([moved_pp(hp, stock(hp, *burst(hp, p, V, REPS, rng)), P) for V in VGRID])  # [V, reps, horizon]
        res[f"burst_peak_{name}"], res[f"burst_d30_{name}"] = shift.max(axis=2), shift[:, :, -1]
        res[f"drift_{name}"] = np.array([sustained(hp, p, P, r, REPS // 2, rng) for r in RGRID])  # [rate, reps, T]

    def damage(name, unc, live, believe):
        people = P_US * touched(unc / P_US, hp)  # distinct people, before correction
        res[f"att_people_{name}"] = people
        res[f"att_believe_{name}"] = believe * hp["attention"] * people[:, 4]
        res[f"att_moved_{name}"] = moved_pp(hp, stock(hp, unc, live), P_US)

    for V in ATTACK_V:
        damage(f"{V:.0e}", *burst(hp, swarm, V, REPS, rng), hp["believe"])
    rows = rng.integers(0, len(hack["unc"]), (REPS, 3))
    damage("outlet", hack["unc"][rows[:, 0]], hack["live"][rows[:, 0]], hp["hack_believe"])
    s_unc, s_live = burst(hp, swarm, 1e4, REPS, rng)
    h_unc, h_live = hack["unc"][rows].sum(axis=1), hack["live"][rows].sum(axis=1)
    mix = (hp["believe"] * s_unc[:, 4] + hp["hack_believe"] * h_unc[:, 4]) / (s_unc[:, 4] + h_unc[:, 4])
    damage("both", s_unc + h_unc, s_live + h_live, mix)
    return res


def num(x):
    if not np.isfinite(x):
        return "n/a"
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= size * 10 or (unit != "k" and abs(x) >= size):
            return f"{x / size:.3g}{unit}"
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.2g}"


def count(x):
    """num(), for counts that can be missing or run past billions."""
    if x is None or not np.isfinite(x):
        return "no amount"
    if x >= 1e15:
        return f"{x / 10 ** int(np.log10(x)):.1f} × 10" + str(int(np.log10(x))).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{x / 1e12:.3g} trillion" if x >= 1e12 else num(x)


def pct(x):
    return "n/a" if not np.isfinite(x) else (f"{100 * x:.0f}%" if abs(x) >= 0.095 else f"{100 * x:.2g}%")


def pp(x):
    return "n/a" if not np.isfinite(x) else (f"{x:.2f}" if abs(x) >= 0.095 else f"{x:.2g}")


def mean_2se(a, fmt=num):
    """Mean across draws with twice its standard error, for quantities too noisy to show per draw."""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return f"{fmt(a.mean())} (± {fmt(2 * a.std(ddof=1) / np.sqrt(len(a)))})"


def pooled(lost, reach, rng):
    """Share of reach lost to corrections, pooled over draws, with a bootstrap 5% to 95% range."""
    pick = rng.integers(0, len(lost), (2000, len(lost)))
    boot = lost[pick].sum(axis=1) / (reach[pick].sum(axis=1) + lost[pick].sum(axis=1))
    return f"{pct(lost.sum() / (reach.sum() + lost.sum()))} ({pct(np.percentile(boot, 5))} to {pct(np.percentile(boot, 95))})", np.percentile(boot, [5, 95])


def band(a, scale=1.0, fmt=num):
    lo, mid, hi = np.nanpercentile(np.asarray(a, float) * scale, [5, 50, 95])
    return f"{fmt(mid)} ({fmt(lo)} to {fmt(hi)})"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def dose(curves, grid, target, conf):
    """Smallest dose at which the share of runs reaching target is at least conf (nan if none), and the best share at any dose.

    curves: [draw, dose, reps]. A dose at the bottom of the grid means "that or less".
    """
    frac = (curves >= target).mean(axis=(0, 2))
    above = np.nonzero(frac >= conf)[0]
    if not len(above):
        return np.nan, frac.max()
    j = above[0]
    if j == 0:
        return grid[0], frac.max()
    t = (conf - frac[j - 1]) / (frac[j] - frac[j - 1])
    return 10 ** (np.log10(grid[j - 1]) + t * np.log10(grid[j] / grid[j - 1])), frac.max()


def need(curves, grid, target, conf):
    """dose(), as text."""
    d, best = dose(curves, grid, target, conf)
    if np.isnan(d):
        return f"out of reach (best {pct(best)} of runs)"
    return f"under {num(grid[0])}" if d == grid[0] else num(d)


def spearman(x, y):
    rank = lambda a: np.argsort(np.argsort(a))
    return np.corrcoef(rank(x), rank(y))[0, 1]


def collect(workers=9):
    paths = sorted((OUT / "draws").glob("*.npz"))
    with ProcessPoolExecutor(workers) as ex:
        draws = list(ex.map(per_draw, paths))
    return {key: ([d[key] for d in draws] if key == "hp" else np.array([d[key] for d in draws])) for key in draws[0]}


POOLS = (("world", "the internet (5.2B), ordinary clips"), ("us", "US (250M), ordinary clips"), ("swarm", "US (250M), clips pushed by AI accounts"))


def checks(D):
    """(what, role, observed low, observed high, model values, formatter, source)."""
    arrive = D["arrive"][:, 1, :]
    return [
        ("Share of videos passing 10,000 views", "fitted", 0.01, 0.045, D["p_tot"][:, 0, -1], pct, "TikTok 1-2%, YouTube 3.4-4% (random samples)"),
        ("Share of videos passing 1M views", "fitted", 2e-4, 1.5e-3, D["p_tot"][:, 2, -1], pct, "TikTok 0.029%, YouTube 0.116%"),
        ("Share of a 100k+ video's reach that arrives in 24 h", "fitted", 0.3, 0.9, arrive[:, 2], pct, "X 75% of retweets; YouTube 64% of week one"),
        ("Share that arrives in 7 days", "fitted", 0.7, 1.0, arrive[:, 4], pct, "same sources"),
        ("Share of videos passing 131k views", "held out", 0.00177, 0.00605, D["p_131k"], pct, "TikTok 0.177%, YouTube 0.605%"),
        ("Share of videos passing 8.4M views", "held out", 2.9e-5, 1.16e-4, D["p_8m"], pct, "YouTube 0.0116%; TikTok not published, taken as a quarter of that"),
        ("Mean views per video", "held out", 2317, 11256, D["mean_reach"], num, "TikTok 2,317; YouTube 5,868 to 11,256"),
        ("Median views per video", "held out", 35, 160, D["median_reach"], num, "YouTube 35 to 41; TikTok 160"),
        ("Share of all views going to videos with 10,000+", "held out", 0.90, 0.97, D["share_10k"], pct, "YouTube 93.6%"),

        ("Views from 175,000 posts (Storm-1516, 2025)", "held out", 274e6, 274e6, D["storm"], num, "274M views on X; the model counts all platforms"),
        ("People reached by 80,000 posts (IRA on Facebook)", "used for a fix", 126e6, 126e6, D["ira_fb"], num, "126M people, Facebook testimony"),
        ("People reached by 120,000 posts (IRA on Instagram)", "held out", 20e6, 20e6, D["ira_ig"], num, "20M users, Senate report"),
        ("Vote shift from the IRA's 376,000 posts over two years (pp)", "held out", -1.0, 1.0, D["ira_shift"], pp, "no measurable effect (Eady et al. 2023); scored as under 1 point"),
        ("Vote shift from 2.5 extra minutes a week of one-sided TV (pp)", "used for a fix", 0.3, 0.3, D["fox"], pp, "0.3 (Martin & Yurukoglu 2017); 30 seconds counted as one exposure"),
        ("What is left of one full viewing after two months (pp)", "held out", -0.5, 1.66, D["election_day"], pp, "field experiments near election day: 0.58, interval -0.5 to 1.66 (Kalla & Broockman 2018)"),
    ]


def report(D):
    out = []
    say = out.append
    hps = D["hp"]

    say("## 1. How often a fake political video reaches N people before a correction catches up\n")
    say("Incidents per million videos posted, worldwide across the ten platforms. Median, with the 5% to 95% range across the kept draws of the unknowns. Multiply by the number of videos actually posted to get incidents.\n")
    say(table(["People reached uncorrected"] + H_NAMES, [[f"at least {T_NAMES[t]}"] + [band(D["p_unc"][:, t, h], 1e6) for h in range(6)] for t in range(5)]))
    say("Same, counting everyone reached, corrected or not:\n")
    say(table(["People reached"] + H_NAMES, [[f"at least {T_NAMES[t]}"] + [band(D["p_tot"][:, t, h], 1e6) for h in range(6)] for t in range(5)]))

    say("## 2. Timing and correction\n")
    say("Share of a video's 30-day reach that has arrived by each time, and the share of its reach that happened before the correction, by final size.\n")
    say(table(["Final reach"] + H_NAMES[:5] + ["reached before correction"], [[f"at least {T_NAMES[t]}"] + [band(D["arrive"][:, t, h], fmt=pct) for h in range(5)] + [band(D["before"][:, t], fmt=pct)] for t in range(4)]))
    with np.errstate(invalid="ignore", divide="ignore"):
        cut = 1 - D["fast_p_unc"][:, :, -1] / D["p_unc"][:, :, -1]
    say("If videos were noticed and corrected four times sooner, uncorrected incidents at 30 days would fall by (mean across draws, ± twice its standard error):\n")
    say(table(["Size"] + T_NAMES[:4], [["fewer incidents"] + [mean_2se(cut[:, t], pct) for t in range(4)]]))

    say("## 3. Believing and being moved, per incident\n")
    say("For a video that reaches N people uncorrected. Moved = net shift toward the party, in people, at its peak and what is left at day 30.\n")
    b = np.array([hp["believe"] * hp["attention"] for hp in hps])
    delta = np.array([hp["shift_pp"] * hp["attention"] for hp in hps]) / 100
    rho = np.array([hp["persist"] for hp in hps])
    slow30 = np.array([0.5 ** (30 / hp["slow_days"]) for hp in hps])
    rows = []
    for t in range(4):
        N, alive = THRESHOLDS[t], D["alive"][:, t, :]
        rows.append([T_NAMES[t], band(b * N), band(delta * N * np.nanmax(alive, axis=1)), band(delta * N * ((1 - rho) * alive[:, -1] + rho * slow30))])
    say(table(["N", "believe it", "moved at peak", "still moved at day 30"], rows))

    say("## 4. Immediate damage of a coordinated attack (United States, 250M users)\n")
    say("Distinct people reached before correction, by time since launch.\n")
    names = [(f"{V:.0e}", f"{num(V)} clips pushed by AI accounts") for V in ATTACK_V] + [("outlet", "one hijacked outlet post"), ("both", "10k clips + 3 hijacked outlets")]
    say(table(["Attack"] + [H_NAMES[h] for h in (0, 1, 2, 4)] + ["believe it (day 7)"], [[label] + [band(D[f"att_people_{key}"][:, :, h]) for h in (0, 1, 2, 4)] + [band(D[f"att_believe_{key}"])] for key, label in names]))
    say("Net shift toward the party, in percentage points of the 250M, and in people:\n")
    say(table(["Attack", "peak shift (pp)", "peak shift (people)", "left at day 30 (pp)"], [[label, band(D[f"att_moved_{key}"].max(axis=2), fmt=pp), band(D[f"att_moved_{key}"].max(axis=2), P_US / 100), band(D[f"att_moved_{key}"][:, :, -1], fmt=pp)] for key, label in names]))

    say("## 5. How much clipping it takes: one burst\n")
    say("Number of clips, all posted at once, needed to shift a population by the target. \"50%\" = an even chance; \"90%\" = nine runs in ten. Confidence covers both luck and what is not known.\n")
    rows = [[label, f"{target} pp"] + [need(D[f"burst_{when}_{name}"], VGRID, target, c) for when in ("peak", "d30") for c in (0.5, 0.9)] for name, label in POOLS for target in TARGETS]
    say(table(["Population", "shift", "at peak, 50%", "at peak, 90%", "still there day 30, 50%", "still there day 30, 90%"], rows))

    say("## 6. The long game: steady posting\n")
    say("Clips per day, every day, needed to hold a standing shift after one and four years.\n")
    rows = [[label, f"{target} pp"] + [need(D[f"drift_{name}"][:, :, :, j], RGRID, target, c) for j in (2, 4) for c in (0.5, 0.9)] for name, label in POOLS for target in TARGETS]
    say(table(["Population", "shift", "after 1 year, 50%", "after 1 year, 90%", "after 4 years, 50%", "after 4 years, 90%"], rows))
    say("Standing shift in the US over time, in percentage points, for a fixed posting rate (ordinary clips):\n")
    say(table(["Clips per day", "30 d", "6 months", "1 year", "2 years", "4 years"], [[num(RGRID[i])] + [band(D["drift_us"][:, i, :, j], fmt=pp) for j in range(5)] for i in (4, 6, 8, 10, 12)]))

    say("## 7. Which unknowns matter most\n")
    say("Rank correlation between each unknown and the result, across the kept draws. The top ones are what to measure first.\n")
    X = {k: np.array([hp[k] for hp in hps]) for k in hps[0]}
    targets = {
        "incidents of 1M+ uncorrected": np.log(D["p_unc"][:, 2, -1] + 1e-12),
        "peak shift from a burst of 1M US clips": np.log(np.median(D["burst_peak_us"][:, 10, :], axis=1) + 1e-12),
        "4-year drift from 100k US clips a day": np.log(np.median(D["drift_us"][:, 8, :, 4], axis=1) + 1e-12),
    }
    for label, y in targets.items():
        rs = sorted(((spearman(X[k], y), k) for k in X), key=lambda r: -abs(r[0]))[:6]
        say(f"- {label}: " + ", ".join(f"{k} {r:+.2f}" for r, k in rs))
    say("")

    say("## 8. Model against the real world\n")
    say("\"Fitted\" rows were used to choose which draws to keep, so they match by construction. \"Held out\" rows were not used; a hit means the observed value falls inside the model's 5% to 95% range.\n")
    rows, hits, held = [], 0, 0
    for what, role, lo, hi, values, fmt, source in checks(D):
        m_lo, mid, m_hi = np.nanpercentile(values, [5, 50, 95])
        hit = m_lo <= hi and m_hi >= lo
        if role == "held out":
            held += 1
            hits += hit
        rows.append([what, role, fmt(lo) if lo == hi else f"{fmt(lo)} to {fmt(hi)}", f"{fmt(mid)} ({fmt(m_lo)} to {fmt(m_hi)})", "hit" if hit else "MISS", source])
    say(table(["Quantity", "Role", "Observed", "Model", "Result", "Source"], rows))
    boot = np.random.default_rng(5)
    cuts = [pooled(D["corr_lost"][:, j], D["corr_reach"][:, j], boot) for j in range(5)]
    life_hit = cuts[0][1][0] <= 0.055 <= cuts[0][1][1]
    say(f"Held-out score: {hits + life_hit} of {held + 1}, counting the correction row below.\n")
    say("\"Used for a fix\" rows were held out, missed on the first full run, and exposed a modelling error that was then corrected (see README, \"What the checks changed\"). They no longer count as independent.\n")
    say(f"Views lost to a correction over the post's life, among corrected posts: model {cuts[0][0]}, observed 5.5% (X Community Notes, PNAS 2025): {'hit' if life_hit else 'MISS'}. This one is pooled over all draws, and its range is how well the pooled value is pinned down, not the spread across the unknowns. By how fast the correction arrived (the study reports reposts, the model reach, so compare the slope, not the level):\n")
    say(table(["Correction arrives after"] + [f"{lo} to {hi} h" if hi < 720 else f"{lo}+ h" for lo, hi in SPEED_BINS],
              [["model, reach lost"] + [c[0] for c in cuts[1:]], ["observed, reposts lost", "24.9%", "12.3%", "4.3%", "0.1%"]]))
    fake = pooled(D["placebo"][:, 0], D["placebo"][:, 1], boot)[0]
    whole = pooled(D["corr_lost"][:, 0], D["reach_all"], boot)[0]
    say(f"Placebo for this estimate: the same sum over videos that can never be corrected should be zero, and is {fake}. Over all simulated videos, corrections remove {whole} of reach.\n")

    say("## 9. Predictions that can be checked\n")
    say("Written down on 2026-12-06. Ranges are 5% to 95%.\n")
    preds = [
        (f"Of every 1M fake political videos posted, {band(D['p_tot'][:, 2, -1], 1e6)} pass 1M people within 30 days, and {band(D['p_tot'][:, 3, -1], 1e6)} pass 10M.",
         "A random sample of AI-labelled political videos with view counts, the way TokStats samples TikTok."),
        (f"For videos that pass 1M people, {band(D['before'][:, 2], fmt=pct)} of the reach comes before any correction.",
         "X Community Notes public data joined to hourly view counts."),
        (f"Corrections arriving four times sooner cut uncorrected 1M+ incidents by {mean_2se(cut[:, 2], pct)}.",
         "A platform test that speeds up notes on a random half of flagged posts."),
        (f"A post from a hijacked major outlet reaches {band(D['att_people_outlet'][:, :, 0])} people in the first hour and {band(D['att_people_outlet'][:, :, 2])} in a day, uncorrected.",
         "View counts from the next such incident."),
        (f"A burst of 100,000 clips aimed at the US moves vote intention by {band(D['burst_peak_us'][:, 8, :], fmt=pp)} points at its peak.",
         "A panel survey around a documented burst of that size."),
        (f"10,000 clips a day for a year, aimed at the US, hold a standing shift of {band(D['drift_us'][:, 6, :, 2], fmt=pp)} points.",
         "Tracking polls against a measured campaign volume, as Eady et al. did for 2016."),
    ]
    for i, (claim, data) in enumerate(preds, 1):
        say(f"{i}. {claim} Settled by: {data}")
    say("")
    return "\n".join(out)


if __name__ == "__main__":
    D = collect()
    text = report(D)
    np.savez_compressed(OUT / "analysis.npz", **{k: v for k, v in D.items() if k != "hp"}, hp=json.dumps(D["hp"]))
    (OUT / "tables.md").write_text(text)
    print(text if "-q" not in sys.argv else f"wrote {OUT / 'tables.md'} from {len(D['hp'])} draws")
