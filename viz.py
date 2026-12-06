"""Build the visualization: the median outcome of one typical draw, for the attack and the drift.

Reads out/analysis.npz and out/draws/, simulates the typical draw again on a fine time
grid, and writes out/visualization.html (open this one) and out/visualization.artifact.html
(the same page without the document wrapper).

The map needs two downloads in data/geo/, then `uv run python -I geo.py`:
  census/CenPop2020_Mean_TR.txt  https://www2.census.gov/geo/docs/reference/cenpop2020/tract/CenPop2020_Mean_TR.txt
  nasa/us_night.jpg              NASA GIBS, layer VIIRS_Black_Marble, EPSG:4326, box -126,23.5,-65.5,50.5, 3200x1428
"""
import base64
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from analyze import ATTACK_V, P_US, RGRID, TARGETS, TDAYS, VGRID, band, count, dose, moved_pp, need, num, pct, pp, run_args, small_arrived, small_live, stock, table, touched
from engine import simulate
from feasible import outlook
from feasible import page as timing
from priors import KERN_W, MARKETS, POOLED, TAUS, draw_hacked, draw_videos, first_wave, mixing, too_small
from rsi import AGAINST, CEILING, ISSUE, NEVER, SHIFT_LOGS
from rsi import TARGETS as RSI_TARGETS
from run import OUT, arm

HERE = Path(__file__).parent
# hours: every 15 min to 12 h, hourly to 3 d, 4-hourly to 7 d, daily to 30 d
GRID = np.concatenate([np.arange(1, 49) * 0.25, np.arange(13, 73), np.arange(76, 169, 4), np.arange(192, 721, 24)]).astype(float)
DAYS = np.arange(1, 1461)
T_END = len(DAYS)                 # the change is wanted by the last day on screen
START = dict(drift=1.0, rsi=5.0)  # the change shown first, in points
BINS = [(0, "under 1k"), (1e3, "1k to 10k"), (1e4, "10k to 100k"), (1e5, "100k to 1M"), (1e6, "1M to 10M"), (1e7, "over 10M")]
REPS = 201


def typical_draw(A):
    """The kept draw whose headline results and exposure concentration sit closest to the middle."""
    hps = json.loads(str(A["hp"]))
    keys = [
        np.median(A["att_people_both"][:, :, 2], axis=1),
        np.median(A["att_moved_both"].max(axis=2), axis=1),
        np.median(A["burst_peak_swarm"][:, 10], axis=1),
        np.median(A["drift_us"][:, 8, :, 4], axis=1),
        np.array([hp["conc"] for hp in hps]),
    ]
    z = np.array([(np.log(k) - np.median(np.log(k))) / np.log(k).std() for k in keys])
    return int((z**2).sum(axis=0).argmin())


def at(series, t):
    return float(np.interp(t, GRID, series, left=0.0))


def rounded(a):
    return [float(f"{x:.4g}") for x in np.asarray(a, float)]


def share(x):
    """A share as text, keeping one decimal when it would otherwise round to 100%."""
    return f"{100 * x:.1f}%" if 0.995 <= x < 1 else pct(x)


def hours_text(t):
    return f"{t * 60:.0f} minutes" if t < 1.5 else f"{t:.0f} hours" if t < 72 else f"{t / 24:.0f} days"


def attack(key, label, V, n_hack, hp, A, pool, hack, sizes, rng, start=False):
    """One attack: V clips pushed by AI accounts and n_hack hijacked outlet posts, median outcome."""
    T = len(GRID)
    i24, i7 = np.searchsorted(GRID, [24, 168])
    clip = dict(unc=np.zeros(T), total=np.zeros(T), live=np.zeros(T))
    t_corr = None
    if V:
        N = rng.poisson(V * pool["w"], (REPS, len(pool["w"])))
        run = N[np.argsort(N @ pool["unc"][:, i7])[REPS // 2]]
        clip = dict(unc=run @ pool["unc"] + V * pool["small"] * small_arrived(hp, GRID),
                    total=run @ pool["total"] + V * pool["small"] * small_arrived(hp, GRID),
                    live=run @ pool["live"] + V * pool["small"] * small_live(hp, GRID))
        seen = run * pool["total"][:, -1] * np.isfinite(pool["onset"])
        if seen.sum():  # when the correction started on the clip in the middle of the corrected reach
            order = np.argsort(pool["onset"])
            t_corr = float(pool["onset"][order][np.searchsorted(np.cumsum(seen[order]), seen.sum() / 2)])
    out = dict(unc=np.zeros(T), total=np.zeros(T), live=np.zeros(T))
    t_deny = None
    if n_hack:
        rows = rng.integers(0, len(hack["unc"]), (REPS, n_hack))
        rows = rows[np.argsort(hack["unc"][rows, i24].sum(axis=1))[REPS // 2]]
        out = {k: hack[k][rows].sum(axis=0) for k in out}
        t_deny = float(np.median(hack["onset"][rows]))

    unc, total, live = (clip[k] + out[k] for k in ("unc", "total", "live"))
    people_unc, people_all = P_US * touched(unc / P_US, hp), P_US * touched(total / P_US, hp)
    working = stock(hp, unc, live, GRID)
    moved = moved_pp(hp, working, P_US) / 100 * P_US
    trust = (hp["believe"] * clip["unc"] + hp["hack_believe"] * out["unc"]) / np.maximum(unc, 1e-9)
    bel = trust * hp["attention"] * people_unc

    t_half = float(GRID[np.searchsorted(people_unc, people_unc[-1] / 2)])
    before = people_unc[-1] / people_all[-1]
    peak = int(moved.argmax())
    what = (f"{num(V)} fake clips go up at once, pushed by AI accounts on ten platforms." if V else "") + \
           ((" " if V else "") + (f"{'Three' if n_hack == 3 else 'One'} hijacked news account{'s post' if n_hack > 1 else ' posts'} {'the same fake' if V else 'a fake video'}." if n_hack else ""))
    caps = [(0, what), (1, f"One hour in. {num(at(people_unc, 1))} people have seen it with no correction."),
            (t_half, f"Half of everyone this will ever reach has now seen it. It took {hours_text(t_half)}."),
            (72, f"The spread is over. {share(before)} of the people it reached never saw a correction."),
            (168, f"The nudge is fading. Half of it is gone every {hp['half_life'] / 24:.1f} days."),
            (600, f"Day 30. {num(moved[-1])} moved votes are left, of {num(moved[peak])} at the peak.")]
    events = []
    if t_deny:
        caps.append((t_deny, f"The outlet{'s get their accounts' if n_hack > 1 else ' gets its account'} back and den{'y' if n_hack > 1 else 'ies'} it. {num(P_US * touched(at(out['unc'], t_deny) / P_US, hp))} people already saw the post{'s' if n_hack > 1 else ''}."))
        events.append(dict(t=t_deny, label="outlets deny it" if n_hack > 1 else "outlet denies it"))
    if t_corr:
        caps.append((t_corr, f"Corrections start to appear on the big clips. {pct(at(people_unc, t_corr) / people_unc[-1])} of the reach has already happened."))
        events.append(dict(t=t_corr, label="corrections reach the big clips"))

    cards = []
    if V:
        reach, w = sizes
        edges = [b[0] for b in BINS] + [np.inf]
        bins = [dict(label=name, clips=float(w[(reach >= lo) & (reach < hi)].sum() / w.sum()),
                     views=float((w * reach)[(reach >= lo) & (reach < hi)].sum() / (w @ reach))) for (lo, name), hi in zip(BINS, edges[1:])]
        big = sum(b["clips"] for b in bins[3:])
        cards.append(dict(title="Most clips go nowhere", big=pct(bins[0]["clips"]), bins=bins,
                          text=f"of clips reach fewer than 1,000 people. One clip in {1 / big:,.0f} passes 100,000, and those few carry {pct(sum(b['views'] for b in bins[3:]))} of all the views."))
    cards += [
        dict(title="It is over in a day", big=pct(at(people_unc, 24) / people_unc[-1]),
             text=f"of the uncorrected reach lands in the first 24 hours. Half of it lands in the first {hours_text(t_half)}."),
        dict(title="The correction comes after", big=share(before),
             text="of the people reached saw it with no correction." + (f" On the big clips the correction started about {hours_text(t_corr)} after posting." if t_corr else "") + (f" The hijacked post was denied after {hours_text(t_deny)}." if t_deny else "")),
        dict(title="Seeing is not voting", big=f"1 in {people_unc[peak] / max(moved[peak], 1):,.0f}",
             text=f"At the peak, {num(people_unc[peak])} have seen it uncorrected, {num(bel[peak])} believe it, and the net move toward the party is {num(moved[peak])} people: {pp(moved[peak] / P_US * 100)} points of vote intention."),
    ]
    return dict(
        key=key, label=label, start=start, x_unc=rounded(unc / P_US), x_all=rounded(total / P_US),
        unc=rounded(people_unc), cor=rounded(people_all - people_unc), bel=rounded(bel), mov=rounded(moved),
        alive=rounded(live / np.maximum(unc, 1e-9)), L=rounded(hp["shift_pp"] * hp["attention"] * working / P_US),
        events=events, captions=[dict(t=float(t), text=text) for t, text in sorted(caps)], cards=cards,
        bands=dict(unc=f"all runs, 24 h: {band(A[f'att_people_{key}'][:, :, 2])}", bel=f"all runs, day 7: {band(A[f'att_believe_{key}'])}",
                   mov=f"all runs, peak: {band(A[f'att_moved_{key}'].max(axis=2), P_US / 100)}"),
    )


def points(t):
    return f"{t:g} point{'s' if t != 1 else ''}"


def linear_for(G, hp):
    """The push L, in points if every exposure simply added, at which the net shift is G. inf past the ceiling."""
    c, m = hp["conc"], hp["sat_pp"]
    if G >= m:
        return np.inf
    with np.errstate(over="ignore"):
        return float(c * m * ((1 - G / m) ** (-1 / c) - 1))


def days_worth(hp, T):
    """Views still working on day T per view a day of steady posting: the part that fades in days plus the part that lingers."""
    keep, slow, rho = 0.5 ** (24 / hp["half_life"]), 0.5 ** (1 / hp["slow_days"]), hp["persist"]
    return (1 - rho) * (1 - keep**T) / (1 - keep) + rho * (1 - slow**T) / (1 - slow)


def daily_views_for(G, hp, T=T_END):
    """Uncorrected views per user per day that leave the country G points up on day T."""
    return linear_for(G, hp) / (hp["shift_pp"] * hp["attention"] * days_worth(hp, T))


def daily(rate, hp, us, rng):
    """rate clips a day for four years: views each day (uncorrected, and all), and what is left of them fading fast and slowly.

    Median of 9 runs. Views are booked on the day a clip is posted.
    """
    keep, slow = 0.5 ** (24 / hp["half_life"]), 0.5 ** (1 / hp["slow_days"])
    runs = []
    for _ in range(9):
        N = rng.poisson(rate * us["w"], (len(DAYS), len(us["w"])))
        x, xa = N @ us["unc"][:, -1] + rate * us["small"], N @ us["total"][:, -1] + rate * us["small"]
        fast, lasting, F, S = np.zeros(len(DAYS)), np.zeros(len(DAYS)), 0.0, 0.0
        for d, views in enumerate(x):
            F, S = F * keep + views, S * slow + views
            fast[d], lasting[d] = F, S
        runs.append((x, xa, fast, lasting))
    return sorted(runs, key=lambda r: r[3][-1])[len(runs) // 2]


def paced(job):
    """The run on screen for one change wanted: the pace at which it ends G points up, found by re-running it.

    Starts from the pace the average clip would need and corrects it against the simulated run, which has its
    own luck with the few big clips. Returns the pace in clips a day, whether any pace on the grid gets there,
    and the run.
    """
    G, hp, us, seed = job
    mu = us["w"] @ us["unc"][:, -1] + us["small"]
    pace = daily_views_for(G, hp) * P_US / mu
    if not pace <= RGRID[-1]:
        return float(RGRID[-1]), False, daily(RGRID[-1], hp, us, np.random.default_rng(seed))
    want, rho, best = linear_for(G, hp), hp["persist"], None
    for _ in range(6):
        run = daily(pace, hp, us, np.random.default_rng(seed))
        got = hp["shift_pp"] * hp["attention"] * ((1 - rho) * run[2][-1] + rho * run[3][-1]) / P_US
        miss = abs(np.log(got / want))
        if best is None or miss < best[0]:
            best = (miss, pace, run)
        if miss < 0.005:
            break
        pace *= want / got
    return float(best[1]), True, best[2]


def confident(curves, grid, G, scale=1.0):
    """Doses, times scale, that reach G in 50% and in 90% of all runs (None where no dose does), and the best share of runs."""
    found = [dose(curves, grid, G, c) for c in (0.5, 0.9)]
    return [None if np.isnan(d) else float(d * scale) for d, _ in found], float(found[0][1])


def clip_means(paths):
    """Per kept setting: uncorrected and total views of the average ordinary clip in the US."""
    out = []
    for path in paths:
        d = np.load(path)
        w, small = d["us_w"].astype(float), float(d["us_small"])
        out.append((w @ d["us_unc"][:, -1] + small, w @ d["us_total"][:, -1] + small))
    return np.array(out)


def views_needed(G, hps, means):
    """Per kept setting: total views over the four years that leave the country G points up. inf where no pace on the grid does."""
    out = []
    for hp, (mu, mu_all) in zip(hps, means):
        x = daily_views_for(G, hp)
        out.append(x * P_US * T_END * mu_all / mu if x * P_US / mu <= RGRID[-1] else np.inf)
    return np.array(out)


def sure(values):
    """The 50% and 90% points of per-setting needs (None where that many settings cannot get there), and the share that can."""
    q = np.quantile(values, [0.5, 0.9], method="inverted_cdf")
    return [float(v) if np.isfinite(v) else None for v in q], float(np.isfinite(values).mean())


def bands_at(runs, pace):
    """5%, 50% and 95% of all runs at each of TDAYS for a pace between two paces on the grid, as [TDAYS, 3]."""
    pcs = np.percentile(runs, [5, 50, 95], axis=(0, 2))  # [3, pace, TDAYS]
    j = int(np.clip(np.searchsorted(RGRID, pace), 1, len(RGRID) - 1))
    f = float(np.clip(np.log(pace / RGRID[j - 1]) / np.log(RGRID[j] / RGRID[j - 1]), 0, 1))
    return (pcs[:, j - 1] + f * (pcs[:, j] - pcs[:, j - 1])).T


def steady(kind, G, hp, found, runs, bursts, us, top, need_views, base=0.0, major=100.0, start=False):
    """One change wanted, worked backwards to a pace, and that pace played for the four years on screen."""
    pace, reach, (x, xa, fast, lasting) = found
    rsi, rho = kind == "rsi", hp["persist"]
    working = (1 - rho) * fast + rho * lasting
    shift = moved_pp(hp, working, P_US)
    clips, views, end = pace * T_END, xa.sum(), shift[-1]
    (c50, c90), c_best = confident(runs[:, :, :, 4], RGRID, G, T_END)
    (y50, y90), _ = confident(runs[:, :, :, 2], RGRID, G, 365)
    (b50, b90), _ = confident(bursts, VGRID, G)
    (v50, v90), v_best = sure(need_views)
    bands = bands_at(runs, pace)
    so_far = lambda d: f"{count(pace * d)} clips, {count(xa[:d].sum())} views"
    if rsi:
        whole = G >= major - base
        label = f"A majority (+{G:g})" if whole else f"+{points(G)}"
        wanted = "a majority in favor" if whole else f"{base + G:.0f}% in favor"
        fav = lambda s: f"{base + s:.1f}%"
        caps = [(0, f"The change wanted: {base:.0f}% in favor today, {wanted} four years from now. "
                    + (f"Working backwards, this run needs {count(clips)} clips." if reach else f"No number of clips gets there in this run. This is {num(pace)} a day, the most the model tries.")),
                (25, f"One full viewing moves an opinion {hp['shift_pp']:.0f} points. A view in a feed is worth {pct(hp['attention'])} of that."),
                (120, f"The same people keep getting hit. 1% of users take {pct(top[0])} of all the views."),
                (365, f"One year in: {so_far(365)}, {fav(shift[364])} in favor."),
                (600, f"{pct(rho)} of each nudge lingers, with a half-life of {hp['slow_days']:.0f} days. That part is what builds."),
                (1000, "The heavy users are as far as they will go. Each further point costs more clips than the last."),
                (1400, f"Four years: {so_far(T_END)}. {fav(end)} in favor." + ("" if reach else f" Still {major - base - end:.0f} points short of a majority."))]
        f = (lambda s: f"{base + s:.1f}%") if G < 3 else (lambda s: f"{base + s:.0f}%")
        live = dict(favor=f"all runs at this pace, 4 yr: {f(bands[-1][1])} ({f(bands[-1][0])} to {f(bands[-1][2])})")
        context = [
            dict(title="Where it starts", big=f"{base:.0f}%",
                 text=f"of US adults were bought in to building superhuman AI in a 2025 poll that described it as AI improving itself. {AGAINST:.0f}% were not, and {NEVER:.0f}% said never."),
            dict(title="Softer than a vote", big=f"{hp['shift_pp']:.0f} pt",
                 text=f"is what one full viewing moves an opinion on an unfamiliar issue, pooled from four studies. For a vote it is about 1. {pct(rho)} of it is assumed to last."),
        ]
    else:
        label, wanted = points(G), f"{points(G)} of vote intention toward one party"
        caps = [(0, f"The change wanted: {wanted}, four years from now. "
                    + (f"Working backwards, this run needs {count(clips)} clips." if reach else f"No number of clips gets there in this run. This is {num(pace)} a day, the most the model tries.")),
                (25, f"Each view is worth little, and half of that is gone in {hp['half_life'] / 24:.1f} days."),
                (120, f"The same people keep getting hit. 1% of users take {pct(top[0])} of all the views."),
                (365, f"One year in: {so_far(365)}, {pp(shift[364])} points."),
                (600, f"What still builds is the {pct(rho)} of each nudge that lingers, with a half-life of {hp['slow_days']:.0f} days."),
                (1000, f"Nobody moves more than {hp['sat_pp']:.0f} points, so the people hit hardest stop adding to the total."),
                (1400, f"Four years: {so_far(T_END)}. {pp(end)} points, or {num(end / 100 * P_US)} people.")]
        live = dict(shift=f"all runs at this pace, 4 yr: {pp(bands[-1][1])} ({pp(bands[-1][0])} to {pp(bands[-1][2])}) pt")
        context = [
            dict(title="Gone in days", big=f"{hp['half_life'] / 24:.1f} d",
                 text=f"is the half-life of a nudge. {pct(1 - rho)} of each one fades at that rate; the rest lingers with a half-life of {hp['slow_days']:.0f} days."),
            dict(title="The ceiling", big=f"{hp['sat_pp']:.0f} pt",
                 text="is the most one person's vote moves in this run. The people who take most of the views reach it early, and their further views are wasted."),
        ]
    headline = lambda v: "No amount" if v is None else count(v)
    none = lambda best, things: f"of {things} makes it likely. Only {pct(best)} of all runs get there, however many are posted."
    cards = [
        dict(title="Clips needed", big=headline(c50),
             text=(f"clips over four years, to be 50% sure of the change. To be 90% sure: {count(c90)}." if c50 is not None else none(c_best, "clips"))
                  + (f" The run on screen needed {count(clips)}." if reach else " The run on screen never gets there.")),
        dict(title="Views needed", big=headline(v50),
             text=(f"views of those clips, to be 50% sure. To be 90% sure: {count(v90)}." if v50 is not None else none(v_best, "views"))
                  + (f" The run on screen needed {count(views)}, which is {views / P_US / T_END:.2g} per user per day." if reach else "")),
        dict(title="In one year, not four", big=headline(y50),
             text=(f"clips, to be 50% sure the change is there after one year. " if y50 is not None else "of clips makes it likely within a year. ")
                  + (f"In a single burst: {count(b50)}, at its peak, and most of that is gone within weeks." if b50 is not None else "No single burst makes it likely either.")),
        dict(title="The same people", big=pct(top[0]),
             text=f"of all views land on the same 1% of users, and {pct(top[1])} on the same 10%. More clips mostly reach people who have already moved, which is why each further point costs more."),
    ] + context
    return dict(
        key=f"{G:g}", label=label, start=start, G=G, reach=reach, pace=float(f"{pace:.4g}"),
        x=rounded(x / P_US), va=rounded(xa / P_US), L=rounded(hp["shift_pp"] * hp["attention"] * working / P_US),
        shift=rounded(shift), fast=rounded(moved_pp(hp, (1 - rho) * fast, P_US)),
        band=[rounded(b) for b in bands], captions=[dict(t=t, text=text) for t, text in caps], cards=cards,
        need=dict(clips=[c50, c90], views=[v50, v90], best=dict(clips=c_best, views=v_best), year=[y50, y90], burst=[b50, b90]),
        bands=dict(live, clips=f"the run on screen: {count(clips) if reach else 'never'}", views=f"the run on screen: {count(views) if reach else 'never'}"),
    )


def unknowns(hp, hp_i):
    """Every number the equations use, for the table on the page: symbol, meaning, range, source, this run's value."""
    g2, days, each = (lambda x: f"{x:.2g}"), (lambda x: f"{x:.3g} days"), "assumed"
    row = lambda tex, what, rng, src, run: dict(tex=tex, what=what, range=rng, src=src, run=run)
    return [
        dict(group="How one clip spreads"),
        row("R_{\\mathrm{med}}", "Onward showings caused by one viewer, for the median clip", "0.03 to 0.3", each, g2(hp["R_med"])),
        row("\\sigma_R", "Spread of that across clips, on a log scale", "0.7 to 1.4", each, g2(hp["R_sig"])),
        row("s_{\\mathrm{med}}", "First-wave audience of the median poster", "20 to 300 people", each, f"{hp['seed_med']:.0f}"),
        row("\\sigma_s", "Spread of that across clips, on a log scale", "1.2 to 2.2", each, g2(hp["seed_sig"])),
        row("f_{\\mathrm{med}}", "Share of each platform that could ever be shown the median clip", "0.0003% to 0.05%", each, f"{100 * hp['f_med']:.2g}%"),
        row("\\sigma_f", "Spread of that across clips, on a log scale", "1.0 to 2.0", each, g2(hp["f_sig"])),
        row("k", "How much a few viewers dominate the sharing (small: a few do most of it)", "0.02 to 0.5", each, g2(hp["k"])),
        row("\\ell", "Share of onward showings that land on another platform", "0.5% to 10%", each, pct(hp["leak"])),
        row("\\tau_j", "Delays before a showing lands: 2, 12, 72 and 336 hours, all times this tempo", "0.02 to 0.3", each, g2(hp["tempo"])),
        dict(group="Corrections"),
        row("\\theta", "Reach at which the median clip gets noticed", "10,000 to 300,000 people", each, num(hp["theta_med"])),
        row("\\mathrm{lag}", "Hours from posting to a correction, median clip", "14 to 23 hours", "five studies of X Community Notes", f"{hp['lag_med']:.0f} h"),
        row("c_{\\max}", "Share of later viewers a correction reaches", "20% to 80%", each, pct(hp["cmax"])),
        row("\\tau_c", "How fast it gets there", "6 to 48 hours", each, f"{hp['tau_spread']:.0f} h"),
        row("", "Share of clips that are never corrected", "50% to 95%", "assumed; one report found a note on 10% of big false posts", pct(hp["p_never"])),
        row("\\delta", "Cut in sharing among viewers who see the correction", f"{POOLED['damp'][0]:.0%} ± {POOLED['damp'][1]:.0%}", "pooled from five studies", pct(hp["damp"])),
        dict(group="From exposure to a vote"),
        row("b", "Share of uncorrected viewers who take an unlabelled fake as real", f"{POOLED['believe'][0]:.0%} ± {POOLED['believe'][1]:.0%}", "pooled from studies", pct(hp["believe"])),
        row("e", "Points of vote intention moved by one full viewing", f"median {POOLED['shift_pp'][0]:.2f}, log-sd {POOLED['shift_pp'][1]:.2f}", "pooled from ad experiments", f"{hp['shift_pp']:.2f}"),
        row("h", "Half-life of a nudge", f"median {POOLED['half_life_days'][0]:.1f} days, log-sd {POOLED['half_life_days'][1]:.2f}", "pooled from studies", days(hp["half_life"] / 24)),
        row("a", "What a view in a feed is worth next to a full viewing", "5% to 100%", each, pct(hp["attention"])),
        row("c", "How evenly exposure is spread across people (small: the same few people)", "0.02 to 1", "loosely from one study of the IRA on Twitter", g2(hp["conc"])),
        row("\\rho", "Share of a nudge that lingers", "0.5% to 10%", "loosely from one study of TV ads", pct(hp["persist"])),
        row("H", "Half-life of the part that lingers", "30 to 1,500 days", each, days(hp["slow_days"])),
        row("m", "The most one person's vote moves", "5 to 15 points", "loosely from two studies", f"{hp['sat_pp']:.1f}"),
        dict(group="From exposure to an opinion on RSI (replaces four rows above)"),
        row("e", "Points of opinion moved by one full viewing", f"median {np.exp(SHIFT_LOGS.mean()):.1f}, log-sd {SHIFT_LOGS.std(ddof=1):.2f}, kept between 2 and 25", "pooled from four survey experiments", f"{hp_i['shift_pp']:.1f}"),
        row("\\rho", "Share of a nudge that lingers", "15% to 60%", "assumed; one op-ed study found about half", pct(hp_i["persist"])),
        row("H", "Half-life of the part that lingers", "60 to 1,500 days", each, days(hp_i["slow_days"])),
        row("m", "The most the share in favor can rise", f"{CEILING[0]:.0f} to {CEILING[1]:.0f} points", "assumed from the poll: the undecided, up to everyone but those who say never", f"{hp_i['sat_pp']:.0f}"),
        dict(group="The attack: AI accounts and hijacked outlets"),
        row("", "Real people the AI accounts add to a clip's first wave, median", "10 to 2,000", "loosely from the IRA's reach per post", f"{hp['swarm_med']:.0f}"),
        row("", "Their lift to R", "1 to 1.5 times", each, f"{hp['swarm_R']:.2f}×"),
        row("", "Followers of a hijacked outlet on the platform, median", "1M to 20M", "assumed; AP had 2M", num(hp["hack_aud_med"])),
        row("", "Share of them who see the post before it comes down", "1% to 10%", each, pct(hp["hack_seen"])),
        row("", "Lift to R from a trusted source", "1 to 3 times", each, f"{hp['hack_R']:.2f}×"),
        row("", "Time until the outlet denies it, median", "9 to 60 minutes", "the AP, SEC, PAP and Qatar hijacks", f"{60 * hp['hack_lag']:.0f} min"),
        row("", "Share of later viewers the denial reaches, and how fast", "50% to 90%, in 0.5 to 6 hours", each, f"{pct(hp['hack_cmax'])}, {hp['hack_tau']:.1f} h"),
        row("", "Share who believe a hijacked outlet's post", "50% to 80%", each, pct(hp["hack_believe"])),
    ]


if __name__ == "__main__":
    A = np.load(OUT / "analysis.npz")
    G = np.load(OUT / "rsi.npz")
    paths = sorted((OUT / "draws").glob("*.npz"))
    i = typical_draw(A)
    d = np.load(paths[i])
    hp = json.loads(str(d["hp"]))
    stream = lambda k: np.random.default_rng([77, int(paths[i].stem), k])
    print(f"typical draw {paths[i].stem}: " + ", ".join(f"{k} {hp[k]:.3g}" for k in ("conc", "attention", "shift_pp", "half_life", "persist", "slow_days", "sat_pp", "tempo")))

    # the same two arms run.py saves, on the fine grid
    vu = draw_videos(hp, 40_000, stream(1), "us")
    pool = arm(hp, vu, stream(2), "us", swarm=True, horizons=GRID)
    R, seed = vu["R"] * hp["swarm_R"], first_wave(vu, True).sum(axis=1)
    skip = too_small(R, seed)
    sizes = (np.concatenate([pool["total"][:, -1], seed[skip] / (1 - R[skip])]), np.concatenate([pool["w"], vu["w"][skip] / len(R)]))
    h = draw_hacked(hp, 2000, stream(3))
    hack = simulate(h["R"], h["seed"], h["cap"], h["people"], h["theta"], h["lag"], h["cmax"],
                    k=hp["k"], mix=mixing(hp["leak"], MARKETS["us"][0]), kern_w=KERN_W, taus=TAUS * hp["tempo"], rng=stream(4),
                    damp=hp["damp"], tau_spread=hp["hack_tau"], half_life=hp["half_life"], horizons=GRID)
    us = {k: d[f"us_{k}"].astype(float) for k in ("w", "unc", "total", "small")}

    g = np.sort(stream(5).gamma(hp["conc"], size=4_000_000))[::-1]
    top = (g[:40_000].sum() / g.sum(), g[:400_000].sum() / g.sum())

    rng = stream(6)
    scenarios = [attack("both", "10k clips + 3 hijacked outlets", 1e4, 3, hp, A, pool, hack, sizes, rng, start=True)]
    scenarios += [attack(f"{V:.0e}", f"{num(V)} clips", V, 0, hp, A, pool, hack, sizes, rng) for V in ATTACK_V]
    scenarios.append(attack("outlet", "One hijacked outlet", 0, 1, hp, A, pool, hack, sizes, rng))
    assert TDAYS[-1] == T_END and TDAYS[2] == 365
    # the same draw, with the middle of the issue-opinion numbers in place of the vote ones
    vote_hps, issue_hps = json.loads(str(A["hp"])), json.loads(str(G["hp"]))
    hp_i = dict(hp, **{k: float(np.median([h[k] for h in issue_hps])) for k in ISSUE})
    base, major = float(G["base"]), float(G["majority"])

    # the long game and the RSI test run backwards: each change wanted is turned into a pace, then played
    wants = [("drift", t, hp) for t in TARGETS] + [("rsi", t, hp_i) for t in RSI_TARGETS]
    with ProcessPoolExecutor(len(wants)) as ex:
        found = list(ex.map(paced, [(t, h, us, [77, int(paths[i].stem), 100 + k]) for k, (_, t, h) in enumerate(wants)]))
    means = clip_means(paths)
    drifts = [steady("drift", t, hp, found[k], A["drift_us"], A["burst_peak_us"], us, top, views_needed(t, vote_hps, means), start=t == START["drift"])
              for k, t in enumerate(TARGETS)]
    rsis = [steady("rsi", t, hp_i, found[len(TARGETS) + k], G["steady_us"], G["burst_peak_us"], us, top, views_needed(t, issue_hps, means),
                   base=base, major=major, start=t == START["rsi"]) for k, t in enumerate(RSI_TARGETS)]

    for s in drifts + rsis:  # when a campaign that size could be carried out
        s["when"] = outlook(s["need"])
    mu, mu_all, big = us["w"] @ us["unc"][:, -1] + us["small"], us["w"] @ us["total"][:, -1] + us["small"], us["unc"][:, -1] >= 1e6
    clip = dict(mu=float(mu), u=float(mu / mu_all), big=float(us["w"][big].sum()), bigviews=float(us["w"][big] @ us["unc"][big, -1] / mu), top=float(RGRID[-1]))
    all_runs = lambda scenes: [[s["label"]] + [count(v) for v in s["need"]["clips"] + s["need"]["views"]] for s in scenes]
    needs = dict(
        attack=dict(what="clips in one burst, pushed by AI accounts, for a peak shift of", reps=A["burst_peak_swarm"].shape[2],
                    rows=[[points(t)] + [need(A["burst_peak_swarm"], VGRID, t, c) for c in (0.5, 0.9)] for t in TARGETS]),
        drift=dict(reps=A["drift_us"].shape[2], rows=all_runs(drifts)),
        rsi=dict(reps=G["steady_us"].shape[2], rows=all_runs(rsis)),
    )
    math = dict(draw=paths[i].stem, kept=len(paths), ids=[int(p.stem) for p in paths], draws=run_args()["draws"], unknowns=unknowns(hp, hp_i), need=needs,
                vote=dict(shift=POOLED["shift_pp"], half=POOLED["half_life_days"]),
                issue=dict(values=[float(f"{v:.4g}") for v in np.exp(SHIFT_LOGS)], median=float(np.exp(SHIFT_LOGS.mean())), logsd=float(SHIFT_LOGS.std(ddof=1))))
    data = dict(P=P_US, hp=hp, math=math, top1=top[0], top10=top[1], when=timing(),
                attack=dict(hours=GRID.tolist(), scenarios=scenarios), drift=dict(days=DAYS.tolist(), tdays=TDAYS.tolist(), clip=clip, scenarios=drifts),
                rsi=dict(days=DAYS.tolist(), tdays=TDAYS.tolist(), base=base, majority=major, clip=clip, hp=hp_i, scenarios=rsis))
    head = ["Change wanted", "Clips, 50% sure", "Clips, 90% sure", "Views, 50% sure", "Views, 90% sure", "Run on screen: clips", "Run on screen: views"]
    rows = lambda scenes: [r + [s["bands"]["clips"].split(": ")[1], s["bands"]["views"].split(": ")[1]] for r, s in zip(all_runs(scenes), scenes)]
    (OUT / "reverse.md").write_text(
        "# Working backwards: clips and views needed for a change\n\nOrdinary clips in the US (250M users), posted evenly over four years, the change measured at the end. "
        f"Clips: {len(paths)} kept settings, each played {needs['rsi']['reps']} times. Views: worked out for each kept setting from the same equations run backwards. "
        "\"No amount\" means fewer than that share of runs get there at any number of clips up to a billion a day.\n\n"
        "## Opinion on RSI (16% in favor today)\n\n" + table(head, rows(rsis)) + "\n## Vote intention toward one party\n\n" + table(head, rows(drifts)))
    (OUT / "page.json").write_text(json.dumps(data, separators=(",", ":")))  # short.py builds the short video from the same numbers
    page = (HERE / "viz" / "page.html").read_text()
    for mark, value in (("__DATA__", json.dumps(data, separators=(",", ":"))),
                        ("__TRACTS__", base64.b64encode((HERE / "data" / "geo" / "tracts.bin").read_bytes()).decode()),
                        ("__MAP__", base64.b64encode((HERE / "data" / "geo" / "nasa" / "us_night.jpg").read_bytes()).decode())):
        assert page.count(mark) == 1, mark
        page = page.replace(mark, value)
    (OUT / "visualization.artifact.html").write_text(page)
    (OUT / "visualization.html").write_text('<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>body{margin:0}</style></head><body>\n' + page + "</body></html>\n")
    for s in scenarios:
        print(f"attack {s['label']}: 24 h {num(at(np.array(s['unc']), 24))} uncorrected, peak moved {num(max(s['mov']))}")
    (OUT / "reverse.json").write_text(json.dumps({kind: [dict(label=s["label"], G=s["G"], pace=s["pace"], reach=s["reach"], need=s["need"]) for s in scenes]
                                                  for kind, scenes in (("drift", drifts), ("rsi", rsis))}, indent=1))
    print((OUT / "reverse.md").read_text())
    for s in drifts + rsis:
        print(f"{s['label']}: pace {num(s['pace'])} a day, ends {s['shift'][-1]:.3g} pt of {s['G']:g} wanted, all runs at this pace {s['band'][-1]}")
    print(f"wrote {OUT / 'visualization.html'} ({len(page) / 1e6:.1f} MB)")
