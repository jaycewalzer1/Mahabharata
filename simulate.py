"""Monte Carlo Simulation of PRC 2027-2030 AI-UGC, Dark-Clipping & Comment-Swarm Interventions.

Reads out/posterior.json and evaluates:
  1. Diffusion Undetectability Clock (2025.0 - 2031.5) under BOTH:
       - RSI-Accelerated Scenario (kappa_rsi > 0)
       - Data-Only DiT Baseline (kappa_rsi = 0)
  2. 2028 US Election Campaign Trajectories (2026.5 - 2029.2), reporting BOTH:
       - In-pocket shift inside the 18.0M targeted short-form feed pocket
       - Diluted statewide battleground vote-share shift across all 31,938,368 certified ballots
     All 2020 (0.32 pp) and 2024 (0.86 pp) Electoral College flip probabilities are evaluated
     strictly on the diluted 31.94M-voter STATEWIDE battleground shift.
  3. Dose-Response & Cost Feasibility Frontier (500 to 500,000 peak clips/day into Nov 2028)
  4. Singularity / RSI Governance Asymmetry (Mass Pro-RSI vs Elite Vanguard vs Local Datacenters)

Writes out/simulation_results.json and out/trajectories.npz.
"""
from __future__ import annotations

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np

from model import (
    candidate_pool_size,
    clip_gen_cost,
    human_discrimination,
    simulate_intervention_trajectory,
)

HERE = Path(__file__).parent
OUT = HERE / "out"

CLOCK_YEARS = np.linspace(2025.0, 2031.5, 261)
TRAJ_YEARS = np.linspace(2026.50, 2029.25, 144)
NOV_2028_IDX = int(np.argmin(np.abs(TRAJ_YEARS - 2028.85)))

DOSE_GRID = np.array([500, 1500, 5000, 15000, 30000, 45000, 75000, 150000, 300000, 500000], dtype=float)


def election_surge_profile(years: np.ndarray, peak_rate: float) -> np.ndarray:
    """Campaign tempo: warm-up baseline 2026.5-2027.25, primary ramp 2028 H1,
    120-day general-election surge into Nov 2028 (2028.85), then post-election escrow drop."""
    r = np.zeros_like(years)
    for i, t in enumerate(years):
        if t < 2027.25:
            r[i] = 0.12 * peak_rate
        elif t < 2028.00:
            r[i] = (0.12 + 0.28 * (t - 2027.25) / 0.75) * peak_rate
        elif t <= 2028.86:
            r[i] = (0.40 + 0.60 * ((t - 2028.00) / 0.86) ** 1.4) * peak_rate
        else:
            r[i] = 0.05 * peak_rate * np.exp(-(t - 2028.86) / 0.08)
    return r


def simulate_one_draw(draw: dict) -> dict:
    hp = draw["hp"]
    us_unc = float(draw["us_mean_unc_30d"])

    # 1. Diffusion undetectability curves: RSI scenario vs Data-Only No-RSI baseline
    j_for_raw = 100.0 * np.asarray(human_discrimination(CLOCK_YEARS, hp, warned=True, curated=False, i2v=False, rsi_enabled=True))
    j_for_cur = 100.0 * np.asarray(human_discrimination(CLOCK_YEARS, hp, warned=True, curated=True, rsi_enabled=True))
    j_feed_cur = 100.0 * np.asarray(human_discrimination(CLOCK_YEARS, hp, warned=False, curated=True, rsi_enabled=True))

    j_for_raw_norsi = 100.0 * np.asarray(human_discrimination(CLOCK_YEARS, hp, warned=True, curated=False, i2v=False, rsi_enabled=False))
    j_for_cur_norsi = 100.0 * np.asarray(human_discrimination(CLOCK_YEARS, hp, warned=True, curated=True, rsi_enabled=False))
    j_feed_cur_norsi = 100.0 * np.asarray(human_discrimination(CLOCK_YEARS, hp, warned=False, curated=True, rsi_enabled=False))

    cost_clip = np.asarray(clip_gen_cost(CLOCK_YEARS, hp))
    m_cand = np.asarray(candidate_pool_size(CLOCK_YEARS, hp))

    # 2. 2028 election trajectory architectures (peak surge = 45,000 clips/day)
    surge_45k = election_surge_profile(TRAJ_YEARS, 45_000.0)
    surge_ira = np.full_like(TRAJ_YEARS, 1_000.0)

    t_legacy = simulate_intervention_trajectory(
        hp, us_unc, years=TRAJ_YEARS, clips_per_day=surge_ira,
        regime="cold_bot", modality="overt", target_pocket=2,
        comment_pods=False, contested=True, outcome_kind="vote",
    )
    t_cold28 = simulate_intervention_trajectory(
        hp, us_unc, years=TRAJ_YEARS, clips_per_day=surge_45k,
        regime="cold_bot", modality="ambient", target_pocket=1,
        comment_pods=True, clone_bots=True, contested=True, outcome_kind="vote",
    )
    t_vid_only = simulate_intervention_trajectory(
        hp, us_unc, years=TRAJ_YEARS, clips_per_day=surge_45k,
        regime="warmed_bounty", modality="ambient", target_pocket=1,
        comment_pods=False, contested=True, outcome_kind="vote",
    )
    t_full = simulate_intervention_trajectory(
        hp, us_unc, years=TRAJ_YEARS, clips_per_day=surge_45k,
        regime="warmed_bounty", modality="ambient", target_pocket=1,
        comment_pods=True, contested=True, outcome_kind="vote", rsi_enabled=True,
    )
    t_full_norsi = simulate_intervention_trajectory(
        hp, us_unc, years=TRAJ_YEARS, clips_per_day=surge_45k,
        regime="warmed_bounty", modality="ambient", target_pocket=1,
        comment_pods=True, contested=True, outcome_kind="vote", rsi_enabled=False,
    )
    t_uncontested = simulate_intervention_trajectory(
        hp, us_unc, years=TRAJ_YEARS, clips_per_day=surge_45k,
        regime="warmed_bounty", modality="ambient", target_pocket=1,
        comment_pods=True, contested=False, outcome_kind="vote",
    )
    t_defended = simulate_intervention_trajectory(
        hp, us_unc, years=TRAJ_YEARS, clips_per_day=surge_45k,
        regime="warmed_bounty", modality="ambient", target_pocket=1,
        comment_pods=True, contested=True, outcome_kind="vote",
        hardware_c2pa=True, pod_graph_ban=True,
    )

    # 3. Dose-Response Sweep across DOSE_GRID at Nov 2028 (Statewide BG shift & In-pocket shift)
    dt_days = float((TRAJ_YEARS[1] - TRAJ_YEARS[0]) * 365.25)
    camp_mask = (TRAJ_YEARS >= 2027.0) & (TRAJ_YEARS <= 2028.86)

    dose_full_bg = np.zeros(len(DOSE_GRID))
    dose_full_pocket = np.zeros(len(DOSE_GRID))
    dose_full_nat = np.zeros(len(DOSE_GRID))
    dose_nocomm_bg = np.zeros(len(DOSE_GRID))
    dose_overt_bg = np.zeros(len(DOSE_GRID))
    dose_uniform_bg = np.zeros(len(DOSE_GRID))
    dose_cold_bg = np.zeros(len(DOSE_GRID))
    dose_norsi_bg = np.zeros(len(DOSE_GRID))
    dose_cost_musd = np.zeros(len(DOSE_GRID))
    dose_views_b = np.zeros(len(DOSE_GRID))

    for j, peak_r in enumerate(DOSE_GRID):
        prof = election_surge_profile(TRAJ_YEARS, peak_r)
        r_f = simulate_intervention_trajectory(
            hp, us_unc, years=TRAJ_YEARS, clips_per_day=prof,
            regime="warmed_bounty", modality="ambient", target_pocket=1,
            comment_pods=True, contested=True, outcome_kind="vote", rsi_enabled=True,
        )
        dose_full_bg[j] = r_f["statewide_bg_shift_pp"][NOV_2028_IDX]
        dose_full_pocket[j] = r_f["shifts_pp"][NOV_2028_IDX, 1]
        dose_full_nat[j] = r_f["national_shift_pp"][NOV_2028_IDX]
        dose_cost_musd[j] = float(r_f["daily_cost_usd"][camp_mask].sum() * dt_days / 1e6)
        dose_views_b[j] = float(r_f["daily_views"][camp_mask].sum() * dt_days / 1e9)

        dose_norsi_bg[j] = simulate_intervention_trajectory(
            hp, us_unc, years=TRAJ_YEARS, clips_per_day=prof,
            regime="warmed_bounty", modality="ambient", target_pocket=1,
            comment_pods=True, contested=True, outcome_kind="vote", rsi_enabled=False,
        )["statewide_bg_shift_pp"][NOV_2028_IDX]

        dose_nocomm_bg[j] = simulate_intervention_trajectory(
            hp, us_unc, years=TRAJ_YEARS, clips_per_day=prof,
            regime="warmed_bounty", modality="ambient", target_pocket=1,
            comment_pods=False, contested=True, outcome_kind="vote",
        )["statewide_bg_shift_pp"][NOV_2028_IDX]

        dose_overt_bg[j] = simulate_intervention_trajectory(
            hp, us_unc, years=TRAJ_YEARS, clips_per_day=prof,
            regime="warmed_bounty", modality="overt", target_pocket=1,
            comment_pods=True, contested=True, outcome_kind="vote",
        )["statewide_bg_shift_pp"][NOV_2028_IDX]

        dose_uniform_bg[j] = simulate_intervention_trajectory(
            hp, us_unc, years=TRAJ_YEARS, clips_per_day=prof,
            regime="warmed_bounty", modality="ambient", target_pocket=2,
            comment_pods=True, contested=True, outcome_kind="vote",
        )["statewide_bg_shift_pp"][NOV_2028_IDX]

        dose_cold_bg[j] = simulate_intervention_trajectory(
            hp, us_unc, years=TRAJ_YEARS, clips_per_day=prof,
            regime="cold_bot", modality="ambient", target_pocket=1,
            comment_pods=True, clone_bots=True, contested=True, outcome_kind="vote",
        )["statewide_bg_shift_pp"][NOV_2028_IDX]

    # 4. Singularity / AI-Governance Strategic Asymmetry (steady 35,000 clips/day)
    steady_35k = np.full_like(TRAJ_YEARS, 35_000.0)
    g_rsi_mass = simulate_intervention_trajectory(
        hp, us_unc, years=TRAJ_YEARS, clips_per_day=steady_35k,
        regime="warmed_bounty", modality="ambient", target_pocket=2,
        comment_pods=True, contested=True, outcome_kind="rsi_pro",
    )
    g_elite = simulate_intervention_trajectory(
        hp, us_unc, years=TRAJ_YEARS, clips_per_day=steady_35k,
        regime="warmed_bounty", modality="ambient", target_pocket=0,
        comment_pods=True, contested=True, outcome_kind="rsi_pro",
    )
    g_datacenter = simulate_intervention_trajectory(
        hp, us_unc, years=TRAJ_YEARS, clips_per_day=steady_35k,
        regime="warmed_bounty", modality="ambient", target_pocket=1,
        comment_pods=True, contested=True, outcome_kind="datacenter_stop",
    )

    return dict(
        j_for_raw=j_for_raw,
        j_for_cur=j_for_cur,
        j_feed_cur=j_feed_cur,
        j_for_raw_norsi=j_for_raw_norsi,
        j_for_cur_norsi=j_for_cur_norsi,
        j_feed_cur_norsi=j_feed_cur_norsi,
        cost_clip=cost_clip,
        m_cand=m_cand,
        traj_legacy_bg=t_legacy["statewide_bg_shift_pp"],
        traj_cold28_bg=t_cold28["statewide_bg_shift_pp"],
        traj_vid_only_bg=t_vid_only["statewide_bg_shift_pp"],
        traj_full_bg=t_full["statewide_bg_shift_pp"],
        traj_full_norsi_bg=t_full_norsi["statewide_bg_shift_pp"],
        traj_full_elite=t_full["shifts_pp"][:, 0],
        traj_full_pocket=t_full["shifts_pp"][:, 1],
        traj_full_mass=t_full["shifts_pp"][:, 2],
        traj_full_nat=t_full["national_shift_pp"],
        traj_uncontested_bg=t_uncontested["statewide_bg_shift_pp"],
        traj_defended_bg=t_defended["statewide_bg_shift_pp"],
        traj_full_cancel=t_full["counter_cancel"],
        dose_full_bg=dose_full_bg,
        dose_full_pocket=dose_full_pocket,
        dose_full_nat=dose_full_nat,
        dose_norsi_bg=dose_norsi_bg,
        dose_nocomm_bg=dose_nocomm_bg,
        dose_overt_bg=dose_overt_bg,
        dose_uniform_bg=dose_uniform_bg,
        dose_cold_bg=dose_cold_bg,
        dose_cost_musd=dose_cost_musd,
        dose_views_b=dose_views_b,
        gov_rsi_mass_end=float(16.0 + g_rsi_mass["national_shift_pp"][-1]),
        gov_elite_shift_end=float(g_elite["shifts_pp"][-1, 0]),
        gov_datacenter_pocket_end=float(65.0 + g_datacenter["shifts_pp"][-1, 1]),
        gov_rsi_mass_traj=16.0 + g_rsi_mass["national_shift_pp"],
        gov_elite_traj=g_elite["shifts_pp"][:, 0],
        gov_datacenter_traj=65.0 + g_datacenter["shifts_pp"][:, 1],
    )


def q_band(arr: np.ndarray, axis: int = 0) -> list[list[float]] | list[float]:
    return np.percentile(arr, [5, 50, 95], axis=axis).tolist()


def main(workers: int = 9) -> None:
    t0 = time.time()
    post = json.loads((OUT / "posterior.json").read_text())
    draws = post["draws"]
    print(f"Simulating 2025-2031 intervention scenarios across {len(draws)} posterior draws...")

    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(simulate_one_draw, draws))

    keys = list(res[0].keys())
    stacked = {k: np.array([r[k] for r in res]) for k in keys}
    np.savez_compressed(
        OUT / "trajectories.npz",
        clock_years=CLOCK_YEARS,
        traj_years=TRAJ_YEARS,
        nov_2028_idx=NOV_2028_IDX,
        dose_grid=DOSE_GRID,
        **stacked,
    )

    scorecard = json.loads((OUT / "scorecard.json").read_text())

    # Extract headline metrics at Nov 2028 (diluted statewide across 31.94M battleground ballots!)
    nov_full_bg = stacked["traj_full_bg"][:, NOV_2028_IDX]
    nov_norsi_bg = stacked["traj_full_norsi_bg"][:, NOV_2028_IDX]
    nov_pocket = stacked["traj_full_pocket"][:, NOV_2028_IDX]
    nov_vid_bg = stacked["traj_vid_only_bg"][:, NOV_2028_IDX]
    nov_uncont_bg = stacked["traj_uncontested_bg"][:, NOV_2028_IDX]
    nov_cold_bg = stacked["traj_cold28_bg"][:, NOV_2028_IDX]
    nov_leg_bg = stacked["traj_legacy_bg"][:, NOV_2028_IDX]
    nov_def_bg = stacked["traj_defended_bg"][:, NOV_2028_IDX]
    nov_elite = stacked["traj_full_elite"][:, NOV_2028_IDX]
    nov_mass = stacked["traj_full_mass"][:, NOV_2028_IDX]

    idx_45k = int(np.where(DOSE_GRID == 45_000.0)[0][0])

    summary = dict(
        n_posterior_draws=len(draws),
        undetectability_2pp=scorecard["undetectability_2pp"],
        nov_2028_45k_surge=dict(
            legacy_cold_bot_statewide_pp=q_band(nov_leg_bg),
            prc_2028_cold_bot_statewide_pp=q_band(nov_cold_bg),
            prc_2028_videos_only_statewide_pp=q_band(nov_vid_bg),
            prc_2028_full_stack_statewide_bg_pp=q_band(nov_full_bg),
            prc_2028_no_rsi_baseline_statewide_bg_pp=q_band(nov_norsi_bg),
            prc_2028_full_stack_in_pocket_18m_pp=q_band(nov_pocket),
            prc_2028_full_stack_elite_pp=q_band(nov_elite),
            prc_2028_full_stack_mass_pp=q_band(nov_mass),
            prc_2028_uncontested_statewide_bg_pp=q_band(nov_uncont_bg),
            prc_2028_with_c2pa_and_graph_defense_statewide_pp=q_band(nov_def_bg),
            prob_exceed_2020_tipping_032pp_statewide=float((nov_full_bg >= 0.32).mean()),
            prob_exceed_2024_tipping_086pp_statewide=float((nov_full_bg >= 0.86).mean()),
            prob_exceed_2024_tipping_086pp_no_rsi_statewide=float((nov_norsi_bg >= 0.86).mean()),
            prob_exceed_2024_in_pocket_undiluted=float((nov_pocket >= 0.86).mean()),
            comment_swarm_relative_lift_median=float(np.median(nov_full_bg / np.maximum(nov_vid_bg, 1e-6))),
            campaign_cost_musd=q_band(stacked["dose_cost_musd"][:, idx_45k]),
            campaign_views_billions=q_band(stacked["dose_views_b"][:, idx_45k]),
        ),
        dose_frontier=dict(
            peak_clips_per_day=DOSE_GRID.tolist(),
            full_stack_statewide_p50=np.percentile(stacked["dose_full_bg"], 50, axis=0).tolist(),
            full_stack_statewide_p5=np.percentile(stacked["dose_full_bg"], 5, axis=0).tolist(),
            full_stack_statewide_p95=np.percentile(stacked["dose_full_bg"], 95, axis=0).tolist(),
            full_stack_in_pocket_p50=np.percentile(stacked["dose_full_pocket"], 50, axis=0).tolist(),
            no_rsi_statewide_p50=np.percentile(stacked["dose_norsi_bg"], 50, axis=0).tolist(),
            videos_only_statewide_p50=np.percentile(stacked["dose_nocomm_bg"], 50, axis=0).tolist(),
            overt_fakes_statewide_p50=np.percentile(stacked["dose_overt_bg"], 50, axis=0).tolist(),
            uniform_national_statewide_p50=np.percentile(stacked["dose_uniform_bg"], 50, axis=0).tolist(),
            cold_bot_statewide_p50=np.percentile(stacked["dose_cold_bg"], 50, axis=0).tolist(),
            prob_tip_2024_086pp_statewide=[(stacked["dose_full_bg"][:, j] >= 0.86).mean() for j in range(len(DOSE_GRID))],
            prob_tip_2020_032pp_statewide=[(stacked["dose_full_bg"][:, j] >= 0.32).mean() for j in range(len(DOSE_GRID))],
            cost_musd_p50=np.percentile(stacked["dose_cost_musd"], 50, axis=0).tolist(),
        ),
        governance_asymmetry_35k_steady=dict(
            mass_pro_rsi_final_pct=q_band(stacked["gov_rsi_mass_end"]),
            prob_mass_pro_rsi_majority_50pct=float((stacked["gov_rsi_mass_end"] >= 50.0).mean()),
            elite_vanguard_shift_pp=q_band(stacked["gov_elite_shift_end"]),
            local_datacenter_oppose_final_pct=q_band(stacked["gov_datacenter_pocket_end"]),
            prob_datacenter_supermajority_75pct=float((stacked["gov_datacenter_pocket_end"] >= 75.0).mean()),
        ),
    )

    (OUT / "simulation_results.json").write_text(json.dumps(summary, indent=2))
    print(f"Completed Monte Carlo scenarios in {time.time() - t0:.1f}s -> out/simulation_results.json")
    print(json.dumps(summary["nov_2028_45k_surge"], indent=2))
    print(json.dumps(summary["governance_asymmetry_35k_steady"], indent=2))


if __name__ == "__main__":
    main()
