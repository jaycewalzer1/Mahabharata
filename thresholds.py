"""Exact Worked Calculations & Statewide Battleground Tipping-Threshold Solver.

1. Extracts the central/median posterior draw and traces every intermediate numerical
   step from raw parameters to:
     - In-pocket shift inside the 18.0M swing-state short-form feed pocket
     - Diluted statewide battleground shift across all 31,938,368 certified 2024 ballots
2. Solves critical tipping thresholds strictly on the DILUTED STATEWIDE battleground shift
   against:
     - 2020 Electoral College tipping margin (WI/GA/AZ: +0.32 pp statewide two-party shift)
     - 2024 Electoral College tipping margin (PA/MI/WI: +0.86 pp statewide two-party shift)

Writes out/thresholds.json.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from model import (
    BATTLEGROUND_BALLOTS_2024,
    PEOPLE_US,
    STRATA_N,
    artifact_intensity,
    candidate_pool_size,
    clip_gen_cost,
    human_discrimination,
    platform_auto_label_rate,
    simulate_intervention_trajectory,
    undetectability_year,
)
from simulate import NOV_2028_IDX, TRAJ_YEARS, election_surge_profile

HERE = Path(__file__).parent
OUT = HERE / "out"


def eval_nov2028_statewide(
    hp: dict,
    us_unc: float,
    *,
    peak_rate: float = 45_000.0,
    comment_pods: bool = True,
    contested: bool = True,
    c2pa_coverage: float | None = None,
    graph_suppression: float | None = None,
    rsi_enabled: bool = True,
) -> tuple[float, float, dict]:
    """Return (Nov 2028 diluted statewide battleground shift pp, 2027-2028 cost $M, diagnostics)."""
    prof = election_surge_profile(TRAJ_YEARS, peak_rate)
    res = simulate_intervention_trajectory(
        hp, us_unc,
        years=TRAJ_YEARS,
        clips_per_day=prof,
        regime="warmed_bounty",
        modality="ambient",
        target_pocket=1,
        comment_pods=comment_pods,
        contested=contested,
        outcome_kind="vote",
        hardware_c2pa=(c2pa_coverage is not None),
        c2pa_coverage=(0.92 if c2pa_coverage is None else float(c2pa_coverage)),
        pod_graph_ban=(graph_suppression is not None),
        graph_suppression=(0.0 if graph_suppression is None else float(graph_suppression)),
        rsi_enabled=rsi_enabled,
    )
    dt_days = float((TRAJ_YEARS[1] - TRAJ_YEARS[0]) * 365.25)
    camp_mask = (TRAJ_YEARS >= 2027.0) & (TRAJ_YEARS <= 2028.86)
    cost_m = float(res["daily_cost_usd"][camp_mask].sum() * dt_days / 1e6)
    views_b = float(res["daily_views"][camp_mask].sum() * dt_days / 1e9)
    bg_pp = float(res["statewide_bg_shift_pp"][NOV_2028_IDX])
    pocket_pp = float(res["shifts_pp"][NOV_2028_IDX, 1])
    elite_pp = float(res["shifts_pp"][NOV_2028_IDX, 0])
    mass_pp = float(res["shifts_pp"][NOV_2028_IDX, 2])
    nat_pp = float(res["national_shift_pp"][NOV_2028_IDX])
    cancel_nov = float(res["counter_cancel"][NOV_2028_IDX])
    return bg_pp, cost_m, dict(
        in_pocket_pp=pocket_pp, views_b=views_b, elite_pp=elite_pp,
        mass_pp=mass_pp, nat_pp=nat_pp, cancel_nov=cancel_nov,
    )


def find_representative_draw(draws: list[dict]) -> tuple[int, dict, dict]:
    """Pick the posterior draw closest to posterior medians on statewide BG shift, feed clock, and cost."""
    bgs, t_feeds, costs = [], [], []
    for d in draws:
        bg, cm, _ = eval_nov2028_statewide(d["hp"], float(d["us_mean_unc_30d"]))
        tf = undetectability_year(d["hp"], warned=False, curated=True, rsi_enabled=True)
        bgs.append(bg)
        t_feeds.append(tf)
        costs.append(cm)
    bgs_a = np.array(bgs)
    tf_a = np.array(t_feeds)
    cm_a = np.array(costs)

    z = (
        ((bgs_a - np.median(bgs_a)) / max(np.std(bgs_a), 1e-6)) ** 2
        + ((tf_a - np.median(tf_a)) / max(np.std(tf_a), 1e-6)) ** 2
        + 0.4 * ((cm_a - np.median(cm_a)) / max(np.std(cm_a), 1e-6)) ** 2
    )
    idx = int(np.argmin(z))
    _, _, diag = eval_nov2028_statewide(draws[idx]["hp"], float(draws[idx]["us_mean_unc_30d"]))
    return idx, draws[idx], dict(statewide_bg_pp=float(bgs_a[idx]), cost_m=float(cm_a[idx]),
                                 t_feed=float(tf_a[idx]), **diag)


def trace_worked_calculation(draw: dict) -> dict:
    """Step-by-step arithmetic audit on the representative median posterior draw."""
    hp = draw["hp"]
    us_unc = float(draw["us_mean_unc_30d"])
    t_star_feed = undetectability_year(hp, warned=False, curated=True, rsi_enabled=True)
    t_star_for = undetectability_year(hp, warned=True, curated=True, rsi_enabled=True)
    t_star_feed_norsi = undetectability_year(hp, warned=False, curated=True, rsi_enabled=False)
    t_star_for_norsi = undetectability_year(hp, warned=True, curated=True, rsi_enabled=False)

    t_27 = round(t_star_feed, 2)
    t_28 = float(TRAJ_YEARS[NOV_2028_IDX])

    # Step 1: Diffusion Undetectability Clock (RSI vs No-RSI)
    m_27 = float(candidate_pool_size(t_27, hp))
    a_raw_26 = float(artifact_intensity(2026.0, hp, curated=False, i2v=False))
    a_raw_27 = float(artifact_intensity(t_27, hp, curated=False, i2v=False, rsi_enabled=True))
    a_cur_27 = float(artifact_intensity(t_27, hp, curated=True, rsi_enabled=True))
    j_warn_26 = 100.0 * float(human_discrimination(2026.0, hp, warned=True, curated=False, i2v=False))
    j_feed_27 = 100.0 * float(human_discrimination(t_27, hp, warned=False, curated=True, rsi_enabled=True))
    j_feed_28 = 100.0 * float(human_discrimination(t_28, hp, warned=False, curated=True, rsi_enabled=True))
    j_feed_28_norsi = 100.0 * float(human_discrimination(t_28, hp, warned=False, curated=True, rsi_enabled=False))

    # Step 2: Daily Cascade & Pocket Routing at Peak Election Surge (r_peak = 45,000 clips/day)
    r_day = float(election_surge_profile(np.array([t_28]), 45_000.0)[0])
    omega_mult = hp["omega_warm"] ** 1.18
    cib_mult = (1.0 + r_day / hp["cib_rate_warm"]) ** (-0.55)
    ai_hook = 1.0 + 0.32 * float(np.clip((t_28 - 2026.0) / 3.0, 0.0, 1.2))
    pod_int = 1.2
    loop_mult = 1.0 + hp["beta_loop_lift"] * (pod_int / (1.0 + pod_int))

    unc_us_raw = r_day * us_unc * omega_mult * cib_mult * ai_hook * loop_mult
    para_exp = 0.35 * (r_day * 10.0) * hp["parasitic_views_per_comment"] * cib_mult
    tot_raw_exp = unc_us_raw + para_exp

    pop_shares = STRATA_N / PEOPLE_US
    enrich = hp["pocket_enrichment"]
    w_route = pop_shares.copy()
    w_route[1] *= enrich
    w_route[0] *= (1.0 + 0.25 * (enrich - 1.0))
    route = w_route / w_route.sum()

    raw_pc_swing = (tot_raw_exp * route[1]) / STRATA_N[1]
    slot_cap_swing = hp["topic_slot_cap_day"]
    realized_pc_swing = raw_pc_swing / (1.0 + raw_pc_swing / slot_cap_swing)

    # Step 3: Competitive Counter-Framing Cancellation at Nov 2028
    elec_pulse = 1.0 + 0.90 * float(np.exp(-((t_28 - 2028.78) / 0.28) ** 2))
    eff_sal = realized_pc_swing * elec_pulse
    base_contest = 0.36 * float(np.exp(-((t_28 - 2028.80) / 0.32) ** 2))
    sal_cancel = hp["comp_cancel_max"] * 0.62 * (
        (eff_sal ** 1.35) / (hp["salience_crit"] ** 1.35 + eff_sal ** 1.35)
    )
    cancel_frac = float(np.clip(base_contest + (1.0 - base_contest) * sal_cancel, 0.0, 0.88))
    net_pc_swing = realized_pc_swing * (1.0 - cancel_frac)

    # Step 4: Effective Per-Exposure Persuasion Value e_eff(t_28)
    lab_28 = float(platform_auto_label_rate(t_28, hp, stripped_metadata=True, hardware_c2pa_mandate=False))
    cred_28 = (1.0 - 0.45 * (j_feed_28 / 100.0)) * (1.0 - (hp["label_cut"] * 0.55) * lab_28)
    ai_flood_28 = float(np.clip((t_28 - 2026.4) / 2.2, 0.0, 2.5))
    trust_28 = hp["cynicism_floor"] + (1.0 - hp["cynicism_floor"]) * float(np.exp(-hp["cynicism_rate"] * ai_flood_28))
    norm_mult = 1.0 + hp["gamma_bandwagon"] * (pod_int / (1.0 + pod_int))
    e_eff_28 = hp["vote_shift_pp"] * hp["attention_feed"] * cred_28 * trust_28 * norm_mult

    # Step 5: In-Pocket Saturation AND Statewide Battleground Ballot Dilution (31.94M ballots)
    bg_pp, cost_m, diag = eval_nov2028_statewide(hp, us_unc, rsi_enabled=True)
    bg_norsi_pp, _, _ = eval_nov2028_statewide(hp, us_unc, rsi_enabled=False)
    pocket_ballots = STRATA_N[1] * hp["pocket_turnout"]
    theta_bg = float(pocket_ballots / BATTLEGROUND_BALLOTS_2024)
    c_clip_28 = float(clip_gen_cost(t_28, hp))

    return dict(
        hp_selected={k: round(float(hp[k]), 4) for k in (
            "a_2026", "kappa_base", "kappa_rsi", "t_rsi_onset", "i2v_factor", "eta_best_of_m",
            "unwarned_ratio", "omega_warm", "cib_rate_warm", "beta_loop_lift", "gamma_bandwagon",
            "parasitic_views_per_comment", "pocket_enrichment", "pocket_turnout",
            "nonpocket_social_share", "topic_slot_cap_day", "comp_cancel_max", "salience_crit",
            "vote_shift_pp", "attention_feed", "cynicism_floor", "cynicism_rate",
            "half_life_h", "persist_ambient", "slow_days", "sat_vote_pp", "conc_pocket",
            "fj_peer_weight", "bounty_cpm", "repeat_views"
        )},
        us_mean_unc_30d=round(us_unc, 1),
        step1_diffusion=dict(
            a_raw_2026=round(a_raw_26, 3),
            j_warned_raw_2026_pp=round(j_warn_26, 2),
            t_eval=t_27,
            M_candidates_at_t_eval=round(m_27, 2),
            a_raw_at_t_eval=round(a_raw_27, 3),
            a_curated_at_t_eval=round(a_cur_27, 3),
            j_feed_at_t_eval_pp=round(j_feed_27, 2),
            j_feed_nov2028_rsi_pp=round(j_feed_28, 2),
            j_feed_nov2028_no_rsi_pp=round(j_feed_28_norsi, 2),
            t_undetect_feed_rsi=round(t_star_feed, 2),
            t_undetect_forensic_rsi=round(t_star_for, 2),
            t_undetect_feed_no_rsi=round(t_star_feed_norsi, 2),
            t_undetect_forensic_no_rsi=round(t_star_for_norsi, 2),
        ),
        step2_exposure=dict(
            r_peak_day=round(r_day, 0),
            omega_reach_mult=round(omega_mult, 3),
            cib_mult=round(cib_mult, 3),
            ai_hook_mult=round(ai_hook, 3),
            comment_loop_mult=round(loop_mult, 3),
            raw_video_exposures_us_day=round(unc_us_raw, 0),
            parasitic_comment_exposures_day=round(para_exp, 0),
            swing_pocket_route_share=round(float(route[1]), 4),
            uncapped_exposures_per_swing_user_day=round(raw_pc_swing, 3),
            slot_cap_day=round(slot_cap_swing, 3),
            realized_exposures_per_swing_user_day=round(realized_pc_swing, 3),
        ),
        step3_competition=dict(
            elec_pulse=round(elec_pulse, 3),
            effective_salience=round(eff_sal, 3),
            competitive_cancel_share=round(cancel_frac, 3),
            net_uncontested_eq_exposures_user_day=round(net_pc_swing, 3),
        ),
        step4_persuasion=dict(
            e0_vote_pp=round(hp["vote_shift_pp"], 3),
            attention_feed=round(hp["attention_feed"], 3),
            credibility_mult=round(cred_28, 3),
            epistemic_trust_mult=round(trust_28, 3),
            comment_bandwagon_mult=round(norm_mult, 3),
            e_eff_pp_per_exposure=round(e_eff_28, 4),
        ),
        step5_outcome_and_dilution=dict(
            in_pocket_18m_shift_pp=round(diag["in_pocket_pp"], 3),
            general_mass_spillover_pp=round(diag["mass_pp"], 3),
            elite_shift_pp=round(diag["elite_pp"], 3),
            pocket_turnout=round(hp["pocket_turnout"], 3),
            pocket_ballots_millions=round(pocket_ballots / 1e6, 2),
            battleground_total_ballots_millions=round(BATTLEGROUND_BALLOTS_2024 / 1e6, 2),
            theta_bg_pocket_ballot_share=round(theta_bg, 4),
            nonpocket_social_share=round(hp["nonpocket_social_share"], 3),
            nov2028_statewide_battleground_shift_rsi_pp=round(bg_pp, 3),
            nov2028_statewide_battleground_shift_no_rsi_pp=round(bg_norsi_pp, 3),
            nov2028_national_shift_pp=round(diag["nat_pp"], 3),
            clip_gen_cost_nov2028_usd=round(c_clip_28, 4),
            total_campaign_views_billions=round(diag["views_b"], 2),
            total_campaign_cost_musd=round(cost_m, 2),
        ),
    )


def _eval_draw_bundle(d: dict) -> dict:
    hp = d["hp"]
    u = float(d["us_mean_unc_30d"])
    rate_grid = np.geomspace(300.0, 500_000.0, 26)
    r_bg, r_cost = [], []
    for r in rate_grid:
        bg, cm, _ = eval_nov2028_statewide(hp, u, peak_rate=float(r))
        r_bg.append(bg)
        r_cost.append(cm)

    P_RATE = 45_000.0
    sweeps = {}
    specs = [
        ("omega", "omega_warm", np.linspace(0.10, 3.20, 15), "hp"),
        ("attention", "attention_feed", np.linspace(0.04, 0.65, 15), "hp"),
        ("persist", "persist_ambient", np.linspace(0.002, 0.080, 15), "hp"),
        ("enrich", "pocket_enrichment", np.linspace(1.0, 10.0, 15), "hp"),
        ("conc", "conc_pocket", np.geomspace(0.015, 0.90, 15), "hp"),
        ("cynicism", "cynicism_floor", np.linspace(0.08, 0.85, 15), "hp"),
        ("comp", "comp_cancel_max", np.linspace(0.20, 0.98, 15), "hp"),
        ("c2pa", "c2pa", np.linspace(0.0, 1.0, 15), "c2pa"),
        ("graph_ban", "graph_ban", np.linspace(0.0, 0.95, 15), "graph_ban"),
    ]
    for key, p_name, g_vals, mode in specs:
        vals = []
        for val in g_vals:
            hp_c = dict(hp)
            if mode == "hp":
                hp_c[p_name] = float(val)
                bg, _, _ = eval_nov2028_statewide(hp_c, u, peak_rate=P_RATE)
            elif mode == "c2pa":
                bg, _, _ = eval_nov2028_statewide(hp_c, u, peak_rate=P_RATE, c2pa_coverage=float(val))
            else:
                bg, _, _ = eval_nov2028_statewide(hp_c, u, peak_rate=P_RATE, graph_suppression=float(val))
            vals.append(bg)
        sweeps[key] = vals

    r_fine = np.geomspace(1_500.0, 250_000.0, 18)
    with_c = [eval_nov2028_statewide(hp, u, peak_rate=float(r), comment_pods=True)[0] for r in r_fine]
    no_c = [eval_nov2028_statewide(hp, u, peak_rate=float(r), comment_pods=False)[0] for r in r_fine]
    return dict(r_bg=r_bg, r_cost=r_cost, sweeps=sweeps, with_c=with_c, no_c=no_c)


def solve_posterior_thresholds(draws: list[dict]) -> dict:
    """Compute critical STATEWIDE battleground tipping thresholds across the full posterior."""
    rate_grid = np.geomspace(300.0, 500_000.0, 26)
    r_fine = np.geomspace(1_500.0, 250_000.0, 18)
    specs = {
        "omega": np.linspace(0.10, 3.20, 15),
        "attention": np.linspace(0.04, 0.65, 15),
        "persist": np.linspace(0.002, 0.080, 15),
        "enrich": np.linspace(1.0, 10.0, 15),
        "conc": np.geomspace(0.015, 0.90, 15),
        "cynicism": np.linspace(0.08, 0.85, 15),
        "comp": np.linspace(0.20, 0.98, 15),
        "c2pa": np.linspace(0.0, 1.0, 15),
        "graph_ban": np.linspace(0.0, 0.95, 15),
    }

    with ProcessPoolExecutor(9) as ex:
        bundles = list(ex.map(_eval_draw_bundle, draws))

    mat_bg = np.array([b["r_bg"] for b in bundles])
    mat_cost = np.array([b["r_cost"] for b in bundles])

    def interp_rate_for_prob(target_pp: float, prob_req: float) -> tuple[float | None, float | None]:
        probs = (mat_bg >= target_pp).mean(axis=0)
        med_costs = np.median(mat_cost, axis=0)
        if probs.max() < prob_req:
            return None, None
        if probs[0] >= prob_req:
            return round(float(rate_grid[0]), 0), round(float(med_costs[0]), 1)
        k = int(np.nonzero(probs >= prob_req)[0][0])
        frac = (prob_req - probs[k - 1]) / max(probs[k] - probs[k - 1], 1e-9)
        r_star = float(10 ** (np.log10(rate_grid[k - 1]) + frac * np.log10(rate_grid[k] / rate_grid[k - 1])))
        c_star = float(med_costs[k - 1] + frac * (med_costs[k] - med_costs[k - 1]))
        return round(r_star, 0), round(c_star, 1)

    r_2020_50, c_2020_50 = interp_rate_for_prob(0.32, 0.50)
    r_2020_80, c_2020_80 = interp_rate_for_prob(0.32, 0.80)
    r_2024_50, c_2024_50 = interp_rate_for_prob(0.86, 0.50)
    r_2024_65, c_2024_65 = interp_rate_for_prob(0.86, 0.65)
    r_2024_80, c_2024_80 = interp_rate_for_prob(0.86, 0.80)
    max_prob_2024 = round(float((mat_bg[:, -1] >= 0.86).mean()), 3)
    max_prob_2020 = round(float((mat_bg[:, -1] >= 0.32).mean()), 3)

    def summarize_sweep(key: str, target_pp: float = 0.86) -> dict:
        grid_vals = specs[key]
        mat = np.array([b["sweeps"][key] for b in bundles])
        med_a = np.median(mat, axis=0)
        probs = (mat >= target_pp).mean(axis=0)
        diffs = med_a - target_pp
        cross = None
        for k in range(1, len(diffs)):
            if diffs[k - 1] * diffs[k] <= 0:
                frac = abs(diffs[k - 1]) / max(abs(diffs[k] - diffs[k - 1]), 1e-12)
                cross = float(grid_vals[k - 1] + frac * (grid_vals[k] - grid_vals[k - 1]))
                break
        return dict(
            grid=[round(float(x), 4) for x in grid_vals],
            median_shift_pp=[round(float(x), 3) for x in med_a],
            prob_exceed_target=[round(float(x), 3) for x in probs],
            threshold_median_cross=round(cross, 4) if cross is not None else None,
        )

    t_res_086 = {k: summarize_sweep(k, 0.86) for k in specs}
    t_res_032 = {k: summarize_sweep(k, 0.32) for k in specs}

    med_with_comm = np.median(np.array([b["with_c"] for b in bundles]), axis=0)
    med_no_comm = np.median(np.array([b["no_c"] for b in bundles]), axis=0)

    def cross_at(r_arr, y_arr, target):
        for k in range(1, len(y_arr)):
            if (y_arr[k - 1] - target) * (y_arr[k] - target) <= 0:
                f = (target - y_arr[k - 1]) / (y_arr[k] - y_arr[k - 1])
                return round(float(10 ** (np.log10(r_arr[k - 1]) + f * np.log10(r_arr[k] / r_arr[k - 1]))), 0)
        return None

    return dict(
        sweep_benchmark_peak_clips_day=45000,
        max_achievable_prob_at_500k_day=dict(prob_2020_032pp=max_prob_2020, prob_2024_086pp=max_prob_2024),
        scale_and_budget_thresholds_statewide=dict(
            flip_2020_032pp_50pct_odds=dict(peak_clips_day=r_2020_50, budget_musd=c_2020_50),
            flip_2020_032pp_80pct_odds=dict(peak_clips_day=r_2020_80, budget_musd=c_2020_80),
            flip_2024_086pp_50pct_odds=dict(peak_clips_day=r_2024_50, budget_musd=c_2024_50),
            flip_2024_086pp_65pct_odds=dict(peak_clips_day=r_2024_65, budget_musd=c_2024_65),
            flip_2024_086pp_80pct_odds=dict(peak_clips_day=r_2024_80, budget_musd=c_2024_80),
        ),
        comment_bot_tiebreaker_statewide=dict(
            clips_with_vlm_comments_for_032pp=cross_at(r_fine, med_with_comm, 0.32),
            clips_videos_only_for_032pp=cross_at(r_fine, med_no_comm, 0.32),
            clips_with_vlm_comments_for_086pp=cross_at(r_fine, med_with_comm, 0.86),
            clips_videos_only_for_086pp=cross_at(r_fine, med_no_comm, 0.86),
        ),
        parameter_thresholds_at_45k_clips_day=dict(
            thresholds_086pp={k: t_res_086[k]["threshold_median_cross"] for k in specs},
            thresholds_032pp={k: t_res_032[k]["threshold_median_cross"] for k in specs},
            sweeps_086pp=t_res_086,
            sweeps_032pp=t_res_032,
        ),
    )


def main() -> None:
    post = json.loads((OUT / "posterior.json").read_text())
    draws = post["draws"]
    idx, rep_draw, _ = find_representative_draw(draws)
    worked = trace_worked_calculation(rep_draw)
    thresholds = solve_posterior_thresholds(draws)

    bundle = dict(
        representative_posterior_draw_index=idx,
        worked_calculation=worked,
        tipping_thresholds=thresholds,
    )
    (OUT / "thresholds.json").write_text(json.dumps(bundle, indent=2))
    print("=== REPRESENTATIVE MEDIAN POSTERIOR DRAW WORKED CALCULATION ===")
    print(json.dumps(worked, indent=2))
    print("\n=== STATEWIDE BATTLEGROUND TIPPING THRESHOLDS (31.94M VOTERS) ===")
    print(json.dumps({
        "max_achievable_prob_at_500k_day": thresholds["max_achievable_prob_at_500k_day"],
        "scale_and_budget_thresholds_statewide": thresholds["scale_and_budget_thresholds_statewide"],
        "comment_bot_tiebreaker_statewide": thresholds["comment_bot_tiebreaker_statewide"],
        "thresholds_086pp": thresholds["parameter_thresholds_at_45k_clips_day"]["thresholds_086pp"],
        "thresholds_032pp": thresholds["parameter_thresholds_at_45k_clips_day"]["thresholds_032pp"],
    }, indent=2))


if __name__ == "__main__":
    main()
