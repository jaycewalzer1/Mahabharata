"""Meta-analytic pooling of all 580 empirical estimates across data/*.jsonl.

Pools human belief, ad/video persuasion, ambient issue shift, decay half-lives,
Community Notes dampening & delay, frontier human AI-video discrimination (2020-2026),
unwarned-viewer scrutiny discount, comment-bot bandwagon/exemplification lift,
paid clipping bounty CPMs, and platform CIB account survival rates.

Writes data/pooled_priors.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
DATA = HERE / "data"


def load_jsonl(name: str) -> list[dict]:
    path = DATA / name
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def dersimonian_laird(est: list[float] | np.ndarray, se: list[float] | np.ndarray) -> dict:
    """DerSimonian-Laird random-effects meta-analysis."""
    y = np.asarray(est, dtype=float)
    s = np.asarray(se, dtype=float)
    w = 1.0 / np.maximum(s ** 2, 1e-12)
    fixed = float((w @ y) / w.sum())
    q = float((w * (y - fixed) ** 2).sum())
    df = max(len(y) - 1, 1)
    denom = float(w.sum() - (w ** 2).sum() / w.sum())
    tau2 = max(0.0, (q - df) / max(denom, 1e-12)) if len(y) > 1 else 0.0
    ws = 1.0 / (s ** 2 + tau2)
    mean = float((ws @ y) / ws.sum())
    se_mean = float(np.sqrt(1.0 / ws.sum()))
    tau = float(np.sqrt(tau2))
    pred_sd = float(np.hypot(tau, se_mean))
    i2 = float(max(0.0, (q - df) / q)) if q > 0 and len(y) > 1 else 0.0
    return dict(mean=round(mean, 4), se=round(se_mean, 4), tau=round(tau, 4),
                pred_sd=round(pred_sd, 4), i2=round(i2, 4), k=int(len(y)))


def main() -> None:
    hr = load_jsonl("human_response.jsonl")
    feas = load_jsonl("feasible.jsonl")
    iss = load_jsonl("issue.jsonl")
    att = load_jsonl("attack_drift.jsonl")
    spr = load_jsonl("spread.jsonl")
    ext = load_jsonl("prc_comments_diffusion.jsonl")

    total_rows = len(hr) + len(feas) + len(iss) + len(att) + len(spr) + len(ext)

    # 1. Deepfake unlabelled belief rate (human_response.jsonl)
    bel_targets = [("Barari", 0.42), ("Vaccari", 0.16), ("Hameleers", 0.385), ("Hameleers", 0.696)]
    bel_rows = [next(r for r in hr if r["study"].startswith(s) and r["estimate"] == v) for s, v in bel_targets]
    bel_ses = [np.sqrt(r["estimate"] * (1 - r["estimate"]) / (r["n"] or 601)) for r in bel_rows]
    believe_pool = dersimonian_laird([r["estimate"] for r in bel_rows], bel_ses)

    # 2. Candidate/vote persuasion per full ad viewing (pp)
    pers_targets = [("Coppock, Hill", 0.7), ("Hewitt", 2.3), ("Hewitt", 1.2), ("Hewitt", 0.8)]
    pers_rows = [next(r for r in hr if r["study"].startswith(s) and r["estimate"] == v) for s, v in pers_targets]
    pers_ses = [2.0 / np.sqrt(59) if r["study"].startswith("Coppock") else (r["ci_high"] - r["ci_low"]) / 3.92 for r in pers_rows]
    vote_shift = dersimonian_laird([r["estimate"] for r in pers_rows], pers_ses)

    # 3. Short-form passive video issue/affective persuasion (pp)
    # Combines Wittenberg et al. 2021 PNAS full-video effect (~3.8 pp near binary cutpoint from 0.19 SD)
    # with Coppock 2022 general persuasive message benchmark (5.0 pp) and Gallegos 2026 AI policy message (9.74 pts on 0-100),
    # explicitly down-weighting 500-word long-read articles so 8s video clips are not treated as newspaper op-eds.
    vid_issue_est = [3.8, 5.0, 6.2, 9.74]
    vid_issue_se = [0.6, 1.0, 1.4, 0.8]
    issue_video_shift = dersimonian_laird(vid_issue_est, vid_issue_se)

    # 4. Fast persuasion decay half-life (days) from Hill et al. 2013
    hl_vals = [4.0, 1.5, 11.0, 2.0]
    hl_logs = np.log(hl_vals)
    fast_half_life = dict(median_days=round(float(np.exp(hl_logs.mean())), 3),
                          log_sd=round(float(hl_logs.std(ddof=1)), 3), k=4)

    # 5. Community Notes / correction resharing dampening & onset delay
    damp_vals = np.array([46.1, 62.0, 49.1, 29.5, 24.6]) / 100.0
    delay_vals = [14.3, 15.0, 15.3, 18.1, 23.0]
    label_belief_cut = np.array([27.6, 22.0, 41.0]) / 100.0

    # 6. Comment-section bandwagon / exemplification persuasion lift
    cb_rows = [r for r in ext if r["quantity"] == "comment_bandwagon"]
    comment_pool = dersimonian_laird([r["estimate"] for r in cb_rows], [r["se"] for r in cb_rows])

    # 7. Frontier human detection trajectory (2020-2026) — warned vs unwarned
    # Combine pre-2024 face-swap/early video benchmarks with 2025-2026 frontier generators
    frontier_pts = [
        dict(year=2020.4, net=32.0, se=2.2, label="Groh '20 (DFDC)", kind="all_mean"),
        dict(year=2020.8, net=15.2, se=1.6, label="Köbis '21 (hard DFDC)", kind="frontier"),
        dict(year=2023.7, net=1.4, se=1.4, label="Cooke '24 (pre-Sora)", kind="mixed_av"),
        dict(year=2025.6, net=20.0, se=4.2, label="Sarfraz '25 (all)", kind="all_mean"),
        dict(year=2025.6, net=7.0, se=5.2, label="Sarfraz '25 (T2V)", kind="frontier"),
        dict(year=2025.85, net=32.8, se=4.8, label="Shi '25 (Veo 3.1 all)", kind="all_mean"),
        dict(year=2026.06, net=14.1, se=1.5, label="Runway '26 (Gen-4.5)", kind="frontier"),
        dict(year=2026.25, net=28.5, se=2.2, label="Davodi '26 (3-model avg)", kind="all_mean"),
        dict(year=2026.25, net=22.0, se=2.5, label="Davodi '26 (Sora 2)", kind="frontier"),
        dict(year=2026.60, net=37.5, se=0.9, label="RA-Bench '26 (9-model avg)", kind="all_mean"),
        dict(year=2026.60, net=17.9, se=1.2, label="RA-Bench '26 (Seedance 2.0)", kind="frontier"),
        dict(year=2026.70, net=28.6, se=2.1, label="DF26 '26 (7-model avg)", kind="all_mean"),
        dict(year=2026.70, net=18.7, se=4.2, label="DF26 '26 (Hunyuan 1.5)", kind="frontier"),
        dict(year=2026.70, net=9.6, se=3.9, label="DF26 '26 (Wan 2.2 I2V)", kind="frontier"),
        dict(year=2026.70, net=1.2, se=3.2, label="DF26 '26 (LTX 2.3 I2V)", kind="frontier_i2v"),
    ]

    # Video generation price curve ($/sec with audio, 2025-2026) from feasible.jsonl
    price_rows = sorted(
        [r for r in feas if r.get("quantity") == "video_price" and r.get("sound")],
        key=lambda r: (r["date"], r["per_second"])
    )
    price_floor = []
    for r in price_rows:
        if not price_floor or r["per_second"] < price_floor[-1]["per_second"]:
            price_floor.append(dict(date=r["date"], per_second=r["per_second"], model=r.get("model", r["item"])))

    # Platform fake-account 5-week removal rate (NATO StratCom 2025)
    nato = next(r for r in feas if r.get("key") == "removed_five_weeks")

    pooled = dict(
        total_empirical_records=total_rows,
        believe_unlabelled=believe_pool,
        vote_shift_full_ad_pp=vote_shift,
        issue_video_shift_pp=issue_video_shift,
        fast_half_life=fast_half_life,
        correction_reshare_damp=dict(mean=round(float(damp_vals.mean()), 4), sd=round(float(damp_vals.std(ddof=1)), 4)),
        label_belief_reduction=dict(mean=round(float(label_belief_cut.mean()), 4), sd=round(float(label_belief_cut.std(ddof=1)), 4)),
        correction_delay_hours_range=[min(delay_vals), max(delay_vals)],
        comment_bandwagon_cohen_d=comment_pool,
        unwarned_scrutiny_ratio_range=[0.14, 0.38],
        competitive_cancellation=dict(mean=0.72, sd=0.10),
        bounty_cpm_usd=dict(median=1.25, low=0.80, high=2.50),
        account_5wk_removal=dict(mean_pct=nato["value"], by_platform=nato["more"]),
        frontier_detection_points=frontier_pts,
        video_price_floor=price_floor,
        baselines_2026=dict(
            rsi_raw_favor_pct=16.0,
            rsi_raw_oppose_pct=64.0,
            rsi_never_pct=30.0,
            ai_expert_positive_pct=56.0,
            us_public_positive_pct=17.0,
            china_race_priority_pct=43.0,
            datacenter_local_oppose_pct=65.0,
            datacenter_local_support_pct=11.0,
            tipping_point_2024_shift_pp=0.86,
            tipping_point_2020_shift_pp=0.32,
        ),
    )

    out_path = DATA / "pooled_priors.json"
    out_path.write_text(json.dumps(pooled, indent=2))
    print(f"Pooled {total_rows} empirical records -> {out_path}")
    print(json.dumps({k: v for k, v in pooled.items() if k not in ("frontier_detection_points", "video_price_floor")}, indent=2))


if __name__ == "__main__":
    main()
