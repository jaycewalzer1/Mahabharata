"""Discrete-time multi-platform branching simulator.

No per-person state: each video carries counts per platform, so one row stands for
an audience of any size. See README.md for the equations.
"""
import numpy as np

# step end times in hours: 15 min steps to 12 h, 1 h steps to 7 d, 4 h steps to 30 d
HOURS = np.concatenate([np.arange(1, 49) * 0.25, np.arange(13, 169), np.arange(172, 721, 4)]).astype(float)
HORIZONS = np.array([1, 6, 24, 72, 168, 720], dtype=float)


def unique(E, people):
    """Distinct people reached, given per-platform reach and independent overlap between platforms."""
    with np.errstate(divide="ignore"):
        return people * -np.expm1(np.log1p(-E / people[:, None]).sum(axis=1))


def simulate(R, seed, cap, people, theta, lag, cmax, *, k, mix, kern_w, taus, rng,
             damp=0.0, tau_spread=12.0, half_life=96.0, hours=HOURS, horizons=HORIZONS,
             stop_when_dead=False):
    """Simulate n videos at once.

    Per video (length n): R reproduction number, seed[n, K] expected first-wave audience
    on each platform, cap[n, K] audience pool per platform, people distinct people in
    the pool, theta reach at which the video gets noticed, lag hours from posting to
    the earliest a correction can be out, cmax share of later viewers it reaches. The
    correction starts once both theta and lag have passed.

    Returns total, unc (reached before correction) and live (unc, decayed with
    half_life) as [n, len(horizons)] arrays of distinct people, and onset, the hour
    the correction started (inf if never).
    """
    n, K = cap.shape
    a = seed[:, :, None] * kern_w  # pending onward exposures, per kernel component
    E = np.zeros((n, K))
    Eu = np.zeros((n, K))
    onset = np.full(n, np.inf)
    live = np.zeros(n)
    unc_prev = np.zeros(n)
    out = {name: np.zeros((n, len(horizons))) for name in ("total", "unc", "live")}
    t_prev, h = 0.0, 0
    for t in hours:
        dt, t_prev = t - t_prev, t
        rho = np.exp(-dt / taus)
        lam = (a * (1 - rho)).sum(axis=2) @ mix
        a *= rho
        room = cap - E
        # lam impressions thrown at random into the pool; only unexposed people count
        new = np.minimum(rng.poisson(room * -np.expm1(-lam / cap)), room)
        c = cmax * -np.expm1(-np.clip(t - onset, 0, None) / tau_spread)
        E += new
        Eu += new * (1 - c)[:, None]
        # each new viewer's onward reach is Gamma(k, R/k); the sum over viewers is Gamma too
        a += rng.gamma(new * k, (R * (1 - damp * c) / k)[:, None])[:, :, None] * kern_w
        found = np.isinf(onset) & (E.sum(axis=1) >= theta)
        onset[found] = np.maximum(t, lag[found])
        unc = unique(Eu, people)
        live = live * 0.5 ** (dt / half_life) + unc - unc_prev
        unc_prev = unc
        dead = stop_when_dead and not a.any()
        while h < len(horizons) and (t >= horizons[h] or dead):
            out["total"][:, h] = unique(E, people)
            out["unc"][:, h] = unc
            out["live"][:, h] = live
            h += 1
        if dead:
            break
    out["onset"] = onset
    return out
