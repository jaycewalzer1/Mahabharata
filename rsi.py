"""The RSI test: how hard is it to move US opinion toward favoring recursive self-improvement of AI?

Puts the pieces together. The spread side is the saved outcome pools (how far a clip
travels). The campaign shapes are the three already in the project: one burst, a year of
weekly attacks, steady posting. The persuasion side is swapped from a vote to an issue
opinion: more per viewing, more of it lasting, a higher ceiling. The polls and studies
are in data/issue.jsonl. Writes out/rsi.md and out/rsi.npz.

    uv run python rsi.py
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from analyze import P_US, REPS, RGRID, TDAYS, VGRID, band, burst, moved_pp, need, num, pct, pp, spearman, stock, sustained, table
from run import OUT
from series import KEYS, OUTLETS, year

ROWS = [json.loads(line) for line in (Path(__file__).parent / "data" / "issue.jsonl").read_text().splitlines() if line.strip()]
BASE, AGAINST, NEVER = 16.0, 64.0, 30.0  # percent of US adults: bought in, not bought in, "never" (FLI 2025)
MAJORITY = 50.0
TARGETS = [1.0, 5.0, 10.0, 20.0, MAJORITY - BASE]  # points added to the share who favor it
SIZES = [1e4, 1e5, 1e6]  # clips per weekly attack
SHIFT_LOGS = np.log([r["value"] for r in ROWS if r["quantity"] == "issue_shift"])
CEILING = (100 - AGAINST - BASE, 100 - BASE - NEVER)  # only the undecided, up to everyone but "never"
ISSUE = ("shift_pp", "persist", "slow_days", "sat_pp")
POOLS = (("us", "ordinary clips"), ("swarm", "clips pushed by AI accounts"))


def issue(rng):
    """One draw of the persuasion numbers for an issue opinion. shift_pp is STUDY, the rest ASSUMED."""
    return dict(
        shift_pp=float(np.clip(np.exp(rng.normal(SHIFT_LOGS.mean(), SHIFT_LOGS.std(ddof=1))), 2, 25)),  # points from one full viewing; 23 is the most any study found
        persist=rng.uniform(0.15, 0.6),  # share that lingers: about half for a long read, less assumed for a clip
        slow_days=float(np.exp(rng.uniform(np.log(60), np.log(1500)))),  # its half-life; the op-ed effect barely moved from day 10 to day 30
        sat_pp=rng.uniform(*CEILING),  # the most the share can rise if everyone is saturated
    )


def per_draw(path):
    d = np.load(path)
    rng = np.random.default_rng([17, int(path.stem)])
    hp = dict(json.loads(str(d["hp"])), **issue(rng))
    pools = {name: {key: d[f"{name}_{key}"].astype(float) for key in ("w", "unc", "live", "small")} for name, _ in POOLS}
    hack = {key: d[f"hack_{key}"].astype(float) for key in ("unc", "live")}
    res = dict(hp=hp)
    for name, p in pools.items():
        shift = np.array([moved_pp(hp, stock(hp, *burst(hp, p, V, REPS, rng)), P_US) for V in VGRID])  # [V, reps, horizon]
        res[f"burst_peak_{name}"], res[f"burst_d30_{name}"] = shift.max(axis=2), shift[:, :, -1]
        res[f"steady_{name}"] = np.array([sustained(hp, p, P_US, r, REPS // 2, rng) for r in RGRID])  # [rate, reps, T]
    res["weekly"] = np.array([[year(hp, pools["swarm"], hack, V, 7, rng) for _ in range(REPS // 2)] for V in SIZES])  # [size, rep, key]
    return res


def favor(shift):
    """Share who favor it after a shift in points, as text with the 5% to 95% range."""
    lo, mid, hi = BASE + np.percentile(shift, [5, 50, 95])
    f = (lambda x: f"{x:.1f}%") if mid < BASE + 3 else (lambda x: f"{x:.0f}%")
    return f"{f(mid)} ({f(lo)} to {f(hi)})"


def main(workers=9):
    paths = sorted((OUT / "draws").glob("*.npz"))
    with ProcessPoolExecutor(workers) as ex:
        draws = list(ex.map(per_draw, paths))
    D = {key: ([d[key] for d in draws] if key == "hp" else np.array([d[key] for d in draws])) for key in draws[0]}
    np.savez_compressed(OUT / "rsi.npz", hp=json.dumps(D["hp"]), base=BASE, majority=MAJORITY, **{k: v for k, v in D.items() if k != "hp"})
    vote = np.load(OUT / "analysis.npz")

    out = []
    say = out.append
    say(f"# The RSI test\n\nHow hard is it to move US opinion toward favoring recursive self-improvement of AI? {len(paths)} kept draws. "
        "Median, with the 5% to 95% range in brackets. Nothing in the model pushes back, so every figure is an upper limit on what clips alone could do.\n")

    say("## 1. Where the country stands\n")
    say(table(["Poll", "Finding", "Value", "How it was read"], [[r["item"], r["metric"], f"{r['value']:g}%", r["verified"]] for r in ROWS if r["quantity"] == "baseline"]))
    say(f"No poll asks about recursive self-improvement by name. The start line used is the {BASE:.0f}% bought in to superhuman AI, whose description to respondents included AI improving itself. "
        f"A majority is {MAJORITY - BASE:.0f} points away.\n")

    say("## 2. Persuasion numbers for an issue opinion\n")
    say(table(["Study", "What one message did", "Points", "How it was read"], [[r["item"], r["metric"], f"{r['value']:g}", r["verified"]] for r in ROWS if r["quantity"] == "issue_shift"]))
    hps = D["hp"]
    say(table(["Number", "Used here", "Kind", "The vote version"],
              [["Points from one full viewing", f"lognormal, median {np.exp(SHIFT_LOGS.mean()):.1f}, log-sd {SHIFT_LOGS.std(ddof=1):.2f}, kept between 2 and 25", "pooled from the four studies above", "about 1"],
               ["Share that lingers", "15% to 60%", "assumed; one op-ed study found about half left after 10 and 30 days", "0.5% to 10%"],
               ["Half-life of the part that lingers", "60 to 1,500 days", "assumed", "30 to 1,500 days"],
               ["Ceiling on the rise", f"{CEILING[0]:.0f} to {CEILING[1]:.0f} points", "assumed from the poll: only the undecided, up to everyone but those who say never", "5 to 15"],
               ["Worth of a view in a feed against a full viewing", "5% to 100%", "assumed, as before", "same"]]))

    say("## 3. One burst: clips needed\n")
    rows = [[label, f"+{t:g} ({BASE + t:.0f}% favor)"] + [need(D[f"burst_{when}_{name}"], VGRID, t, c) for when in ("peak", "d30") for c in (0.5, 0.9)] for name, label in POOLS for t in TARGETS]
    say(table(["Clips", "Rise in points", "At the peak, 50% confidence", "At the peak, 90%", "Still there at day 30, 50%", "Still there at day 30, 90%"], rows))

    say("## 4. Steady posting: clips a day needed\n")
    rows = [[label, f"+{t:g} ({BASE + t:.0f}% favor)"] + [need(D[f"steady_{name}"][:, :, :, j], RGRID, t, c) for j in (2, 4) for c in (0.5, 0.9)] for name, label in POOLS for t in TARGETS]
    say(table(["Clips", "Rise in points", "After 1 year, 50% confidence", "After 1 year, 90%", "After 4 years, 50%", "After 4 years, 90%"], rows))

    say("## 5. Share who favor RSI under steady posting of ordinary clips\n")
    rates = [i for i, r in enumerate(RGRID) if abs(np.log10(r) % 1) < 1e-9 and r >= 1e3]
    say(table(["Clips a day"] + [f"after {t} days" if t < 365 else f"after {t // 365} year{'s' if t > 365 else ''}" for t in TDAYS[[0, 2, 4]]] + ["Runs with a majority after 4 years"],
              [[num(RGRID[i])] + [favor(D["steady_us"][:, i, :, j]) for j in (0, 2, 4)] + [pct(np.mean(D["steady_us"][:, i, :, 4] >= MAJORITY - BASE))] for i in rates]))

    say("## 6. A year of weekly attacks (clips pushed by AI accounts plus three hijacked outlets)\n")
    k = {key: n for n, key in enumerate(KEYS)}
    say(table(["Each attack", "Highest point of the year", "Just before the next attack, at year end", "30 days after the last one"],
              [[f"{num(V)} clips + {OUTLETS} outlets"] + [favor(D["weekly"][:, i, :, k[key]]) for key in ("peak", "before_next", "month_after")] for i, V in enumerate(SIZES)]))

    say("## 7. What decides it\n")
    names = dict(shift_pp="points from one full viewing", persist="share that lingers", slow_days="half-life of the part that lingers", sat_pp="ceiling on the rise",
                 attention="worth of a view in a feed", conc="how evenly exposure is spread")
    cols = [("100,000 clips a day, after 1 year", np.median(D["steady_us"][:, 8, :, 2], axis=1)), ("1 billion clips a day, after 4 years", np.median(D["steady_us"][:, -1, :, 4], axis=1))]
    assert RGRID[8] == 1e5
    say(table(["Unknown"] + [c[0] for c in cols], [[text] + [f"{spearman(np.array([h[key] for h in hps]), y):+.2f}" for _, y in cols] for key, text in names.items()]))
    say("Rank correlation between each unknown and the rise, across draws. Past about a million clips a day more clips add little: the ceiling and the unevenness of exposure decide the result.\n")

    say("## 8. Against a vote\n")
    say(table(["To move by 1 point, held for a year, ordinary clips", "50% confidence", "90% confidence"],
              [["Vote intention toward a party", need(vote["drift_us"][:, :, :, 2], RGRID, 1.0, 0.5), need(vote["drift_us"][:, :, :, 2], RGRID, 1.0, 0.9)],
               ["Opinion on RSI", need(D["steady_us"][:, :, :, 2], RGRID, 1.0, 0.5), need(D["steady_us"][:, :, :, 2], RGRID, 1.0, 0.9)]]))
    say("The issue version has no real-world check of its own. The vote version was scored against ten outside numbers; this one rests on four survey experiments and three assumed ranges.\n")

    text = "\n".join(out)
    (OUT / "rsi.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
