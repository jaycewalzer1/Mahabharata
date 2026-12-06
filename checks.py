"""Check the simulator against results that can be worked out exactly on paper."""
import time

import numpy as np

from engine import simulate
from priors import KERN_W, TAUS, draw_hyper, draw_videos, first_wave, mixing, too_small

rng = np.random.default_rng(0)
failed = []


def generations(R, seed, n, k, pool, steps, horizons=None, taus=(1e-9,)):
    """One platform, no correction. With the default taus one step is one generation."""
    out = simulate(
        np.full(n, float(R)), np.full((n, 1), float(seed)), np.full((n, 1), float(pool)),
        np.full(n, float(pool)), np.full(n, np.inf), np.zeros(n), np.zeros(n),
        k=k, mix=np.eye(1), kern_w=np.ones((1, 1)), taus=np.array(taus), rng=rng,
        hours=np.arange(1.0, steps + 1), horizons=np.array([float(steps)] if horizons is None else horizons),
        stop_when_dead=True,
    )
    return out["total"]


def report(name, got, want, tol):
    ok = abs(got - want) <= tol
    if not ok:
        failed.append(name)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: simulated {got:.5g}, exact {want:.5g}, tolerance {tol:.2g}")


t0 = time.time()

# 1. mean cascade size below the tipping point: seed / (1 - R)
R, k, seed, n = 0.6, 0.1, 100, 100_000
sd = np.sqrt(seed * (R + R * R / k) / (1 - R) ** 3 + seed / (1 - R) ** 2)
report("mean size, R=0.6", generations(R, seed, n, k, 1e13, 300).mean(), seed / (1 - R), 4 * sd / np.sqrt(n))

# 2. size tail at the tipping point: P(size >= m) = sqrt(2 / (pi var m)), var = R + R^2/k
m, n = 1e4, 200_000
p = np.sqrt(2 / (np.pi * 2 * m))
report("tail at R=1, P(size>=10k)", (generations(1.0, 1, n, 1.0, 1e13, 3000) >= m).mean(), p, 4 * np.sqrt(p / n))

# 3 and 4. above the tipping point: chance of taking off, and share of the pool reached
R, k, seed, pool, n = 1.5, 0.5, 2, 1e7, 20_000
q = 0.5
for _ in range(500):
    q = (1 + R * (1 - q) / k) ** -k
p = 1 - np.exp(-seed * (1 - q))
z = 0.5
for _ in range(500):
    z = 1 - np.exp(-R * z)
size = generations(R, seed, n, k, pool, 500)[:, 0]
took_off = size > 0.01 * pool
report("chance of take-off, R=1.5", took_off.mean(), p, 4 * np.sqrt(p * (1 - p) / n))
report("share of pool reached, R=1.5", size[took_off].mean() / pool, z, 0.002)

# 5. growth per step with an exponential delay kernel: rho + R (1 - rho)
R, tau = 2.0, 5.0
steps = np.arange(30.0, 61.0)
mean = generations(R, 1e4, 400, 10.0, 1e15, 60, horizons=steps, taus=(tau,)).mean(axis=0)
rho = np.exp(-1 / tau)
report("growth per step, R=2", np.exp(np.diff(np.log(np.diff(mean))).mean()), rho + R * (1 - rho), 0.003)

# 6. videos the main run skips as too small really stay under 10,000 people
hp = draw_hyper(np.random.default_rng(1))
v = draw_videos(hp, 60_000, rng)
skip = too_small(v["R"], v["seed"])
out = simulate(
    v["R"][skip], first_wave(v)[skip], v["cap"][skip], v["people"][skip],
    np.full(skip.sum(), np.inf), v["lag"][skip], np.zeros(skip.sum()),
    k=hp["k"], mix=mixing(hp["leak"]), kern_w=KERN_W, taus=TAUS, rng=rng,
)
biggest = out["total"][:, -1].max()
if biggest >= 1e4:
    failed.append("skipped videos")
print(f"{'PASS' if biggest < 1e4 else 'FAIL'}  skipped videos: largest of {skip.sum():,} reached {biggest:,.0f} people (must be under 10,000)")

print(f"\n{6 - len(failed)} of 6 checks passed in {time.time() - t0:.0f} s")
raise SystemExit(1 if failed else 0)
