"""Monte Carlo over the unknowns.

Each draw fixes the population-level unknowns, simulates a batch of ordinary videos,
and is kept only if the simulated view distribution matches the public anchors. Kept
draws then run the other arms and save their outcome pools for analyze.py.
"""
import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from engine import HORIZONS, simulate
from priors import ANCHORS, KERN_W, MARKETS, TAUS, TIMING, draw_hacked, draw_hyper, draw_videos, first_wave, mixing, too_small

THRESHOLDS = np.array([1e4, 1e5, 1e6, 1e7, 1e8])
OUT = Path(__file__).with_name("out")


def exceed(w, x):
    """P(x >= threshold) per video, as [threshold, horizon]."""
    return (w[:, None, None] * (x[:, None, :] >= THRESHOLDS[None, :, None])).sum(axis=0)


def arm(hp, v, rng, market="world", *, swarm=False, speed=1.0, correct=True, horizons=HORIZONS):
    """Simulate the videos in v that are big enough to matter. speed < 1 = faster correction."""
    R = v["R"] * (hp["swarm_R"] if swarm else 1.0)
    seed = first_wave(v, swarm)
    keep = ~too_small(R, seed.sum(axis=1))
    out = simulate(
        R[keep], seed[keep], v["cap"][keep], v["people"][keep], v["theta"][keep] * speed, v["lag"][keep] * speed,
        v["cmax"][keep] if correct else np.zeros(keep.sum()),
        k=hp["k"], mix=mixing(hp["leak"], MARKETS[market][0]), kern_w=KERN_W, taus=TAUS * hp["tempo"], rng=rng,
        damp=hp["damp"], tau_spread=hp["tau_spread"], half_life=hp["half_life"], horizons=horizons,
    )
    out["w"] = v["w"][keep] / len(R)
    # mean reach per video of the ones not simulated
    out["small"] = (v["w"][~keep] * seed[~keep].sum(axis=1) / (1 - R[~keep])).sum() / len(R)
    return out


def run_draw(task):
    i, base, n, n_hack = task
    hp = draw_hyper(np.random.default_rng([base, i, 0]))

    def organic(n, stream, slack):
        v = draw_videos(hp, n, np.random.default_rng([base, i, stream]))
        org = arm(hp, v, np.random.default_rng([base, i, stream + 1]))
        share = dict(zip(THRESHOLDS, exceed(org["w"], org["total"])[:, -1]))
        big = org["w"] * (org["total"][:, -1] >= 1e5)
        arrived = dict(zip(HORIZONS, (big @ org["total"]) / max(big @ org["total"][:, -1], 1e-300)))
        ok = all(lo / slack <= share[level] <= hi * slack for level, lo, hi in ANCHORS)
        ok = ok and all(lo / slack <= arrived[h] <= hi * slack for h, lo, hi in TIMING)
        return v, org, dict(i=i, hp=hp, p_tot30=list(share.values()), arrived=list(arrived.values()), accepted=bool(ok))

    # a quarter-size batch first, with the bands doubled, to drop hopeless draws cheaply
    res = organic(n // 4, 7, 2.0)[2]
    if not res["accepted"]:
        return res
    v, org, res = organic(n, 1, 1.0)
    if not res["accepted"]:
        return res
    # same random numbers as org, so the only difference is the correction
    none = arm(hp, v, np.random.default_rng([base, i, 2]), correct=False)
    fast = arm(hp, v, np.random.default_rng([base, i, 2]), speed=0.25)
    save = dict(hp=json.dumps(hp), fast_p_unc=exceed(fast["w"], fast["unc"]), none_total=none["total"][:, -1])
    # median reach of an ordinary video, which is far too small to be simulated
    z = np.random.default_rng([base, i, 9]).standard_normal((100_000, 2))
    save["org_median"] = np.median(hp["seed_med"] * np.exp(hp["seed_sig"] * z[:, 1]) / (1 - np.minimum(hp["R_med"] * np.exp(hp["R_sig"] * z[:, 0]), 0.9)))
    vu = draw_videos(hp, n, np.random.default_rng([base, i, 3]), "us")
    pools = dict(
        org=org,
        us=arm(hp, vu, np.random.default_rng([base, i, 4]), "us"),
        swarm=arm(hp, vu, np.random.default_rng([base, i, 4]), "us", swarm=True),
    )
    h = draw_hacked(hp, n_hack, np.random.default_rng([base, i, 5]))
    pools["hack"] = simulate(
        h["R"], h["seed"], h["cap"], h["people"], h["theta"], h["lag"], h["cmax"],
        k=hp["k"], mix=mixing(hp["leak"], MARKETS["us"][0]), kern_w=KERN_W, taus=TAUS * hp["tempo"],
        rng=np.random.default_rng([base, i, 6]),
        damp=hp["damp"], tau_spread=hp["hack_tau"], half_life=hp["half_life"],
    )
    for name, pool in pools.items():
        for key, value in pool.items():
            save[f"{name}_{key}"] = np.asarray(value, dtype=np.float64 if key in ("w", "small") else np.float32)
    (OUT / "draws").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "draws" / f"{i:05d}.npz", **save)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--videos", type=int, default=40000, help="videos per draw")
    ap.add_argument("--hacked", type=int, default=2000, help="hijacked-outlet posts per draw")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(args.workers) as ex:
        for res in ex.map(run_draw, [(i, args.seed, args.videos, args.hacked) for i in range(args.draws)]):
            results.append(res)
            if len(results) % 20 == 0:
                kept = sum(r["accepted"] for r in results)
                print(f"{len(results)}/{args.draws} draws, {kept} kept, {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "draws.json").write_text(json.dumps(dict(args=vars(args), draws=results)))
    kept = sum(r["accepted"] for r in results)
    print(f"done: {kept} of {args.draws} draws kept, {args.draws * args.videos:,} videos drawn, {time.time() - t0:.0f} s")
