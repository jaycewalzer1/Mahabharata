"""A year of repeated attacks on the US, from the saved outcome pools.

One attack is V clips pushed by AI accounts plus three hijacked outlet posts. It is
repeated every `gap` days for a year. Every attack is a fresh random draw from the pools;
what the earlier ones left behind is added to it before the ceiling on how far one person
can move is applied. Writes out/series.md and out/series.npz.

    uv run python series.py
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from analyze import H_HOURS, P_US, REPS, band, burst, moved_pp, num, pct, pp, table, touched
from run import OUT

SIZES = [1e4, 1e5, 1e6]  # clips per attack
GAPS = ((30, "monthly"), (7, "weekly"))  # days between attacks
OUTLETS = 3
KEYS = ("first", "peak", "last", "before_next", "month_after", "people")


def aged(hp, unc, live, age):
    """Exposures still working `age` hours after each attack, for attacks [k, horizon] and ages [k].

    Between two saved horizons the reach is interpolated in a straight line and the faded
    reach geometrically. Past day 30 the spread is over: reach stays, faded reach keeps fading.
    """
    hi = np.clip(np.searchsorted(H_HOURS, age), 1, len(H_HOURS) - 1)
    f = np.clip((age - H_HOURS[hi - 1]) / (H_HOURS[hi] - H_HOURS[hi - 1]), 0, 1)
    k = np.arange(len(age))
    u = unc[k, hi - 1] + f * (unc[k, hi] - unc[k, hi - 1])
    a, b = live[k, hi - 1], live[k, hi]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where((a > 0) & (b > 0), a * (b / a) ** f, a + f * (b - a))
    v = v * 0.5 ** (np.maximum(age - H_HOURS[-1], 0) / hp["half_life"])
    return (1 - hp["persist"]) * v + hp["persist"] * u * 0.5 ** (age / 24 / hp["slow_days"])


def year(hp, swarm, hack, V, gap, rng):
    """One year of attacks every `gap` days. Shifts in pp of the US, and people reached."""
    K = 365 // gap
    unc, live = burst(hp, swarm, V, K, rng)  # [attack, horizon]
    rows = rng.integers(0, len(hack["unc"]), (K, OUTLETS))
    unc, live = unc + hack["unc"][rows].sum(axis=1), live + hack["live"][rows].sum(axis=1)
    start = 24.0 * gap * np.arange(K)
    looks = H_HOURS[H_HOURS <= 24 * gap]  # the last look is the moment before the next attack
    level = np.array([[aged(hp, unc[:k + 1], live[:k + 1], start[k] - start[:k + 1] + h).sum() for h in looks] for k in range(K)])
    shift = moved_pp(hp, level, P_US)
    after = moved_pp(hp, aged(hp, unc, live, start[-1] - start + 720).sum(), P_US)
    return shift[0].max(), shift.max(), shift[-1].max(), shift[-1, -1], after, P_US * touched(unc[:, -1].sum() / P_US, hp)


def per_draw(path):
    d = np.load(path)
    hp = json.loads(str(d["hp"]))
    rng = np.random.default_rng([13, int(path.stem)])
    swarm = {key: d[f"swarm_{key}"].astype(float) for key in ("w", "unc", "live", "small")}
    hack = {key: d[f"hack_{key}"].astype(float) for key in ("unc", "live")}
    return np.array([[[year(hp, swarm, hack, V, gap, rng) for _ in range(REPS)] for gap, _ in GAPS] for V in SIZES])  # [size, gap, rep, key]


def main(workers=9):
    paths = sorted((OUT / "draws").glob("*.npz"))
    with ProcessPoolExecutor(workers) as ex:
        A = np.array(list(ex.map(per_draw, paths)))  # [draw, size, gap, rep, key]
    np.savez_compressed(OUT / "series.npz", runs=A, sizes=SIZES, gaps=[g for g, _ in GAPS], keys=KEYS)
    rows = []
    for i, V in enumerate(SIZES):
        for j, (gap, name) in enumerate(GAPS):
            r = {key: A[:, i, j, :, n].ravel() for n, key in enumerate(KEYS)}
            rows.append([f"{num(V)} clips + {OUTLETS} outlets, {name} ({365 // gap} attacks, {num(V * (365 // gap))} clips)",
                         band(r["first"], fmt=pp), band(r["peak"], fmt=pp), band(r["before_next"], fmt=pp), band(r["month_after"], fmt=pp),
                         band(r["peak"] * P_US / 100), band(r["people"]),
                         f"{pct(np.mean(r['peak'] >= 0.1))} / {pct(np.mean(r['peak'] >= 1))}", f"{np.median(r['last'] / r['first']):.2g}×"])
    text = (f"# A year of repeated attacks on the US\n\n{len(paths)} kept draws × {REPS} random years each. Median, with the 5% to 95% range in brackets. "
            "Shifts are points of vote intention across 250M users.\n\n"
            + table(["Attack, repeated", "Peak after the first attack", "Highest point of the year", "Just before the next attack, at year end",
                     "30 days after the last one", "People moved at the highest point", "People who saw one uncorrected",
                     "Runs where the high point passes 0.1 / 1 point", "Last attack's peak over the first's"], rows))
    (OUT / "series.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
