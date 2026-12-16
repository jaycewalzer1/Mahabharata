"""Analytical Verification Suite: 10 exact paper-math vs simulator checks."""
from __future__ import annotations

import time
import numpy as np

from model import (
    BATTLEGROUND_BALLOTS_2024,
    KERNEL_BY_PLAT,
    PLATFORMS,
    STRATA_N,
    TAUS_BASE,
    artifact_intensity,
    battleground_statewide_shift,
    draw_hyper,
    draw_video_batch,
    gamma_saturation,
    mixing_matrix,
    simulate_cascades,
    too_small_screen,
    unique_clayton,
)


def single_platform_generations(
    R: float, seed: float, n: int, k_disp: float, pool: float, steps: int,
    rng: np.random.Generator, horizons: np.ndarray | None = None, taus: tuple[float, ...] = (1e-9,)
) -> np.ndarray:
    """1-platform idealized branching process without freshness cutoff or correction."""
    out = simulate_cascades(
        np.full(n, float(R)),
        np.full((n, 1), float(seed)),
        np.full((n, 1), float(pool)),
        np.full(n, float(pool)),
        np.full(n, np.inf),
        np.zeros(n),
        np.zeros(n),
        k_disp=k_disp,
        mix=np.eye(1),
        kern_w=np.ones((1, 1)),
        taus=np.array(taus, dtype=float),
        fresh_tau=None,
        theta_cop=0.5,
        rng=rng,
        hours=np.arange(1.0, steps + 1.0),
        horizons=np.array([float(steps)] if horizons is None else horizons),
        stop_when_dead=True,
    )
    return out["total"]


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(42)
    failures: list[str] = []

    def verify(name: str, got: float, exact: float, tol: float) -> None:
        err = abs(got - exact)
        ok = err <= tol
        if not ok:
            failures.append(name)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: got={got:.6g}, exact={exact:.6g}, err={err:.3g} (tol={tol:.3g})")

    # 1. Subcritical branching mean cascade size: seed / (1 - R)
    R, k, seed, n = 0.6, 0.15, 100.0, 100_000
    sd = np.sqrt(seed * (R + R * R / k) / (1 - R) ** 3 + seed / (1 - R) ** 2)
    verify("1. Subcritical mean cascade size (R=0.6)",
           float(single_platform_generations(R, seed, n, k, 1e13, 300, rng).mean()),
           seed / (1.0 - R), 4.0 * sd / np.sqrt(n))

    # 2. Critical branching (R=1) power-law tail P(Z >= m) = sqrt(2 / (pi * var * m))
    m, n = 1e4, 160_000
    p_exact = float(np.sqrt(2.0 / (np.pi * 2.0 * m)))
    got_tail = float((single_platform_generations(1.0, 1.0, n, 1.0, 1e13, 2500, rng) >= m).mean())
    verify("2. Critical cascade tail P(Z>=10k) at R=1", got_tail, p_exact, 4.0 * np.sqrt(p_exact / n))

    # 3 & 4. Supercritical outbreak probability & Kermack-McKendrick final pool share
    R, k, seed, pool, n = 1.5, 0.5, 2.0, 1e7, 20_000
    q = 0.5
    for _ in range(500):
        q = (1.0 + R * (1.0 - q) / k) ** (-k)
    p_outbreak = 1.0 - np.exp(-seed * (1.0 - q))
    z_final = 0.5
    for _ in range(500):
        z_final = 1.0 - np.exp(-R * z_final)
    sizes = single_platform_generations(R, seed, n, k, pool, 450, rng)[:, 0]
    took_off = sizes > 0.01 * pool
    verify("3. Supercritical outbreak probability (R=1.5)",
           float(took_off.mean()), p_outbreak, 4.0 * np.sqrt(p_outbreak * (1.0 - p_outbreak) / n))
    verify("4. Supercritical pool saturation share (R=1.5)",
           float(sizes[took_off].mean() / pool), z_final, 0.0025)

    # 5. Exponential delay kernel discrete growth rate: rho + R*(1 - rho)
    R, tau = 2.0, 5.0
    steps = np.arange(30.0, 61.0)
    mean_traj = single_platform_generations(R, 1e4, 400, 10.0, 1e15, 60, rng, horizons=steps, taus=(tau,)).mean(axis=0)
    rho = float(np.exp(-1.0 / tau))
    got_growth = float(np.exp(np.diff(np.log(np.diff(mean_traj))).mean()))
    verify("5. Delayed kernel Lotka-Euler growth factor", got_growth, rho + R * (1.0 - rho), 0.003)

    # 6. Clayton Copula multi-platform overlap exact boundary laws
    P_test = 250e6
    E_single = np.array([[42e6, 0.0, 0.0, 0.0]])
    verify("6a. Clayton copula single-platform marginal exactness",
           float(unique_clayton(E_single, P_test, theta_cop=0.9)[0]), 42e6, 1e-4)
    E_multi = np.array([[50e6, 75e6, 40e6, 25e6]])
    ind_exact = float(P_test * (1.0 - np.prod(1.0 - E_multi[0] / P_test)))
    verify("6b. Clayton copula theta->0 independence limit",
           float(unique_clayton(E_multi, P_test, theta_cop=1e-7)[0]), ind_exact, 1.0)
    verify("6c. Clayton copula theta->inf comonotonic overlap limit",
           float(unique_clayton(E_multi, P_test, theta_cop=80.0)[0]), float(E_multi.max()), 5e4)

    # 7. Gamma-frailty individual saturation integral vs 2,000,000-person Monte Carlo
    m_ceil, conc, L_push = 12.0, 0.25, 4.5
    u_person = rng.gamma(conc, 1.0 / conc, size=2_000_000)
    mc_shift = float((m_ceil * (1.0 - np.exp(-u_person * L_push / m_ceil))).mean())
    exact_shift = float(gamma_saturation(L_push, m_ceil, conc))
    verify("7. Gamma-exposure saturation integral vs 2M-person MC", mc_shift, exact_shift, 0.015)

    # 8. Skipped subcritical videos screen (<10k viewers)
    hp = draw_hyper(np.random.default_rng(7))
    v = draw_video_batch(hp, 50_000, rng)
    skip = too_small_screen(v["R"], v["seed"].sum(axis=1))
    out_skip = simulate_cascades(
        v["R"][skip], v["seed"][skip], v["cap"][skip], v["people"][skip],
        np.full(skip.sum(), np.inf), v["lag"][skip], np.zeros(skip.sum()),
        k_disp=hp["k_disp"], mix=mixing_matrix(hp["leak"], np.ones(len(PLATFORMS)) * 1e9),
        kern_w=KERNEL_BY_PLAT, taus=TAUS_BASE * hp["tempo"], fresh_tau=None,
        theta_cop=hp["theta_cop"], rng=rng,
    )
    max_skip = float(out_skip["total"][:, -1].max())
    ok_skip = max_skip < 1e4
    if not ok_skip:
        failures.append("8. Skipped videos screen")
    print(f"{'PASS' if ok_skip else 'FAIL'}  8. Skipped videos screen: max of {skip.sum():,} skipped videos reached {max_skip:,.0f} (< 10,000)")

    # 9. Battleground statewide ballot dilution conservation law across 31,938,368 ballots
    hp_bg = dict(hp, pocket_turnout=0.65, nonpocket_social_share=0.68)
    test_shifts = np.array([[5.0, 2.0, 0.50]])
    pocket_votes = STRATA_N[1] * 0.65
    nonpocket_votes = BATTLEGROUND_BALLOTS_2024 - pocket_votes
    exact_bg = (pocket_votes * 2.0 + nonpocket_votes * 0.68 * 0.50) / BATTLEGROUND_BALLOTS_2024
    verify("9a. Statewide battleground ballot dilution identity",
           float(battleground_statewide_shift(test_shifts, hp_bg)[0]), exact_bg, 1e-12)
    verify("9b. Full-social uniform shift invariance (psi=1)",
           float(battleground_statewide_shift(np.array([[1.4, 1.4, 1.4]]), dict(hp_bg, nonpocket_social_share=1.0))[0]),
           1.4, 1e-12)

    # 10. Diffusion clock: no-RSI exponential limit & single-shot I2V ratio identity
    a_no_rsi = float(artifact_intensity(2028.5, hp, curated=False, i2v=False, rsi_enabled=False))
    verify("10a. No-RSI pure DiT exponential decay identity",
           a_no_rsi, hp["a_2026"] * np.exp(-hp["kappa_base"] * 2.5), 1e-12)
    a_i2v_single = float(artifact_intensity(2028.5, hp, curated=False, i2v=True, rsi_enabled=False))
    verify("10b. Single-shot keyframe I2V exact ratio identity",
           a_i2v_single / a_no_rsi, hp["i2v_factor"], 1e-12)

    print(f"\nCompleted all analytical checks in {time.time() - t0:.1f} s ({len(failures)} failures).")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
