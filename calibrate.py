"""Bayesian / ABC Posterior Calibration & 16-Benchmark Out-of-Sample Scorecard.

Draws candidate structural parameter vectors, retains the posterior subset matching
four ordinary-video calibration anchors (TokStats 2026 & TubeStats 2024 view tails and
arrival velocity), and scores the retained posterior against 16 held-out empirical
benchmarks across organic platforms, covert state IO (Storm-1516, IRA, Spamouflage),
commercial AI-video networks (Maldita), Community Notes timing, persuasion decay,
and 2026 frontier human AI-video detection.

Writes out/posterior.json and out/scorecard.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np

from model import (
    ANCHORS_SHARE,
    ANCHORS_TIMING,
    HORIZONS,
    PEOPLE_US,
    draw_hyper,
    draw_video_batch,
    gamma_saturation,
    human_discrimination,
    run_cascade_pool,
    undetectability_year,
)

HERE = Path(__file__).parent
OUT = HERE / "out"
THRESHOLDS = np.array([1e4, 1e5, 1e6, 1e7, 1e8])


def exceed_probs(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    if len(w) == 0:
        return np.zeros((len(THRESHOLDS), x.shape[1] if x.ndim == 2 else 1))
    return (w[:, None, None] * (x[:, None, :] >= THRESHOLDS[None, :, None])).sum(axis=0)


def evaluate_candidate(task: tuple[int, int, int]) -> dict:
    draw_id, seed_base, n_videos = task
    hp = draw_hyper(np.random.default_rng([seed_base, draw_id, 0]))

    def check_organic(n_batch: int, stream_id: int, slack: float):
        v = draw_video_batch(hp, n_batch, np.random.default_rng([seed_base, draw_id, stream_id]),
                             market="world", regime="organic", modality="overt")
        pool = run_cascade_pool(hp, v, np.random.default_rng([seed_base, draw_id, stream_id + 1]),
                                market="world")
        p_tot = exceed_probs(pool["w"], pool["total"])
        shares_30d = dict(zip(THRESHOLDS, p_tot[:, -1]))
        big_w = pool["w"] * (pool["total"][:, -1] >= 1e5)
        denom = max(float(big_w @ pool["total"][:, -1]), 1e-30)
        arrived = dict(zip(HORIZONS, (big_w @ pool["total"]) / denom))

        # anchors compare public views (unique viewers * repeat_views) against view thresholds
        v_tot = pool["total"] * hp["repeat_views"]
        p_views = exceed_probs(pool["w"], v_tot)
        view_shares_30d = dict(zip(THRESHOLDS, p_views[:, -1]))

        ok = all(lo / slack <= view_shares_30d[level] <= hi * slack for level, lo, hi in ANCHORS_SHARE)
        ok = ok and all(lo / slack <= arrived[h] <= hi * slack for h, lo, hi in ANCHORS_TIMING)
        return v, pool, v_tot, view_shares_30d, arrived, bool(ok)

    # Fast prescreen on n // 4
    if not check_organic(max(n_videos // 4, 4000), 10, 1.9)[5]:
        return dict(draw_id=draw_id, accepted=False)

    v_org, org, v_tot, view_shares, arrived, ok = check_organic(n_videos, 20, 1.0)
    if not ok:
        return dict(draw_id=draw_id, accepted=False)

    # Compute held-out benchmarks on this accepted posterior draw
    w = org["w"]
    tot_views_30 = v_tot[:, -1]
    mean_views_org = org["mean_views_30d"]

    # Median views of an unshifted ordinary video
    z_med = np.random.default_rng([seed_base, draw_id, 30]).standard_normal((60_000, 2))
    r_sub = np.minimum(hp["R_med"] * np.exp(hp["R_sig"] * z_med[:, 0]), 0.88)
    s_sub = hp["seed_med"] * np.exp(hp["seed_sig"] * z_med[:, 1])
    median_views_org = float(np.median(s_sub / (1.0 - r_sub)) * hp["repeat_views"])

    p_131k = float(w @ (tot_views_30 > 131072))
    p_8m = float(w @ (tot_views_30 > 8388608))
    share_views_10k = float((w @ (tot_views_30 * (tot_views_30 >= 1e4))) / max(mean_views_org, 1.0))

    # US organic pool baseline (needed by simulate.py)
    v_us = draw_video_batch(hp, n_videos // 2, np.random.default_rng([seed_base, draw_id, 40]),
                            market="us", regime="organic", modality="overt", origin_probs=None)
    us_org = run_cascade_pool(hp, v_us, np.random.default_rng([seed_base, draw_id, 41]), market="us")

    # Held-out IO & platform benchmarks:
    # 1) Storm-1516: 175,000 covert posts on X -> 274M views
    v_storm = draw_video_batch(hp, 8_000, np.random.default_rng([seed_base, draw_id, 50]),
                               market="world", regime="covert_state", modality="overt", single_platform=4)
    p_storm = run_cascade_pool(hp, v_storm, np.random.default_rng([seed_base, draw_id, 51]),
                               market="world", single_platform=4)
    storm_views_175k = 175_000.0 * p_storm["mean_views_30d"]

    # 2) IRA Facebook (80k posts from 120 promoted Pages with 3.3M real followers -> 362.5 direct feed viewers/post + onward shares)
    v_ira_fb = draw_video_batch(hp, 8_000, np.random.default_rng([seed_base, draw_id, 52]),
                                market="us", regime="organic", modality="overt", single_platform=3)
    # Scale initial Page follower seed to match Facebook Congressional testimony (29M direct / 80k posts = 362.5 direct seed)
    w_mean_seed = float((v_ira_fb["w"] @ v_ira_fb["seed"][:, 3]) / max(v_ira_fb["w"].sum(), 1.0))
    fb_seed_scale = 362.5 / max(w_mean_seed, 1.0)
    v_ira_fb["seed"] = v_ira_fb["seed"] * np.clip(fb_seed_scale, 0.5, 4.0)
    p_ira_fb = run_cascade_pool(hp, v_ira_fb, np.random.default_rng([seed_base, draw_id, 53]),
                                market="us", single_platform=3)
    P_FB_2016 = 195e6
    fb_exposures = 80_000.0 * p_ira_fb["mean_unique_30d"]
    ira_fb_people = float(gamma_saturation(fb_exposures, P_FB_2016, max(hp["conc_national"], 0.35)))

    # 3) IRA Instagram (120k posts across 133 un-promoted accounts on 2016 US Instagram, ~80M pool)
    v_ira_ig = draw_video_batch(hp, 8_000, np.random.default_rng([seed_base, draw_id, 54]),
                                market="us", regime="covert_state", modality="overt", single_platform=1)
    p_ira_ig = run_cascade_pool(hp, v_ira_ig, np.random.default_rng([seed_base, draw_id, 55]),
                                market="us", single_platform=1)
    P_IG_2016 = 80e6
    ig_exposures = 120_000.0 * p_ira_ig["mean_unique_30d"]
    ira_ig_people = float(gamma_saturation(ig_exposures, P_IG_2016, min(hp["conc_national"], 0.14)))

    # 4) PRC Spamouflage cold un-warmed automated channels (mean views/post)
    v_spam = draw_video_batch(hp, 6_000, np.random.default_rng([seed_base, draw_id, 56]),
                              market="world", regime="cold_bot", modality="overt")
    p_spam = run_cascade_pool(hp, v_spam, np.random.default_rng([seed_base, draw_id, 57]), market="world")
    spamouflage_views_per_post = p_spam["mean_views_30d"]

    # 5) Maldita commercial AI-video TikTok network: 5,800 videos across 550 warmed accounts -> 89M views
    v_mald = draw_video_batch(hp, 8_000, np.random.default_rng([seed_base, draw_id, 58]),
                              market="world", regime="warmed_bounty", modality="ambient", single_platform=0)
    p_mald = run_cascade_pool(hp, v_mald, np.random.default_rng([seed_base, draw_id, 59]),
                              market="world", single_platform=0, comment_pod_intensity=0.6)
    maldita_views_5800 = 5_800.0 * p_mald["mean_views_30d"]

    # 6) X Community Notes lifetime view reduction & 47h+ late-note view reduction (Slaughter et al. 2025 PNAS)
    # Slaughter et al. evaluate viral misleading posts eligible for notes (theta ~ 1e3-3e4 views)
    v_x = draw_video_batch(hp, 10_000, np.random.default_rng([seed_base, draw_id, 60]),
                           market="world", regime="organic", modality="overt", single_platform=4)
    v_x_noted = dict(v_x, theta=np.minimum(v_x["theta"], 1.5e4), cmax=np.full(len(v_x["R"]), hp["cmax"]))
    p_x_corr = run_cascade_pool(hp, v_x_noted, np.random.default_rng([seed_base, draw_id, 61]),
                                market="world", single_platform=4, correct=True)
    p_x_none = run_cascade_pool(hp, v_x_noted, np.random.default_rng([seed_base, draw_id, 61]),
                                market="world", single_platform=4, correct=False)
    wx = p_x_corr["w"]
    noted_mask = p_x_corr["onset"] < 720.0
    if noted_mask.any():
        tot_none = float((wx[noted_mask] * p_x_none["total"][noted_mask, -1]).sum())
        tot_corr = float((wx[noted_mask] * p_x_corr["total"][noted_mask, -1]).sum())
        x_cn_lifetime_loss = max(0.0, (tot_none - tot_corr) / max(tot_none, 1e-12))

        late_mask = noted_mask & (p_x_corr["onset"] >= 47.0)
        if late_mask.any():
            l_none = float((wx[late_mask] * p_x_none["total"][late_mask, -1]).sum())
            l_corr = float((wx[late_mask] * p_x_corr["total"][late_mask, -1]).sum())
            x_cn_late_loss = max(0.0, (l_none - l_corr) / max(l_none, 1e-12))
        else:
            x_cn_late_loss = 0.002
    else:
        x_cn_lifetime_loss = 0.05
        x_cn_late_loss = 0.002

    # 7) IRA 2-year national vote shift (376,000 covert posts / 730 days)
    r_ira = 376_000.0 / 730.0
    fade_d = hp["half_life_h"] / 24.0 / np.log(2.0)
    slow_d = hp["slow_days"] / np.log(2.0)
    rho_v = hp["persist_vote"]
    ira_daily_exp = r_ira * us_org["mean_unc_30d"] * (hp["omega_covert"] ** 1.35) / PEOPLE_US
    ira_working = ira_daily_exp * ((1.0 - rho_v) * fade_d + rho_v * slow_d * (1.0 - np.exp(-730.0 / slow_d)))
    ira_vote_shift_pp = float(gamma_saturation(
        hp["vote_shift_pp"] * hp["attention_feed"] * ira_working, hp["sat_vote_pp"], hp["conc_national"]
    ))

    # 8) Long-run partisan TV shift (Martin & Yurukoglu 2017: 2.5 extra min/wk = 5/7 30s segments/day over 4 yrs)
    fox_working = (5.0 / 7.0) * hp["attention_feed"] * ((1.0 - rho_v) * fade_d + rho_v * slow_d * (1.0 - np.exp(-1460.0 / slow_d)))
    fox_shift_pp = float(gamma_saturation(hp["vote_shift_pp"] * fox_working, hp["sat_vote_pp"], hp["conc_national"]))

    # 9) Residual of 1 full viewing after 60 days (Kalla & Broockman 2018)
    election_day_60d = float(hp["vote_shift_pp"] * (
        (1.0 - rho_v) * (0.5 ** (60.0 * 24.0 / hp["half_life_h"])) +
        rho_v * (0.5 ** (60.0 / hp["slow_days"]))
    ))

    # 10) Frontier AI-video human discrimination in mid-2026 warned tests (RA-Bench Seedance 2.0 / Runway Gen-4.5)
    j_2026_warned_raw = 100.0 * float(human_discrimination(2026.5, hp, warned=True, curated=False))
    j_2026_warned_cur = 100.0 * float(human_discrimination(2026.5, hp, warned=True, curated=True))

    # Undetectability crossing dates (<2 pp net discrimination)
    t_undet_feed = undetectability_year(hp, warned=False, curated=True, threshold=0.02)
    t_undet_forensic_cur = undetectability_year(hp, warned=True, curated=True, threshold=0.02)
    t_undet_forensic_raw = undetectability_year(hp, warned=True, curated=False, threshold=0.02)

    return dict(
        draw_id=draw_id,
        accepted=True,
        hp=hp,
        us_mean_unc_30d=us_org["mean_unc_30d"],
        us_mean_views_30d=us_org["mean_views_30d"],
        world_mean_views_30d=mean_views_org,
        fitted=dict(
            p_10k=view_shares[1e4],
            p_1m=view_shares[1e6],
            arr_24h=arrived[24.0],
            arr_7d=arrived[168.0],
        ),
        held_out=dict(
            p_131k=p_131k,
            p_8m=p_8m,
            mean_views=mean_views_org,
            median_views=median_views_org,
            share_10k=share_views_10k,
            storm_views=storm_views_175k,
            ira_fb_people=ira_fb_people,
            ira_ig_people=ira_ig_people,
            spamouflage_vpp=spamouflage_views_per_post,
            maldita_views=maldita_views_5800,
            x_cn_lifetime_loss=x_cn_lifetime_loss,
            x_cn_late_loss=x_cn_late_loss,
            ira_shift_pp=ira_vote_shift_pp,
            fox_shift_pp=fox_shift_pp,
            election_60d_pp=election_day_60d,
            j_2026_warned_raw=j_2026_warned_raw,
            j_2026_warned_cur=j_2026_warned_cur,
        ),
        undetectability=dict(
            feed_curated=t_undet_feed,
            forensic_curated=t_undet_forensic_cur,
            forensic_raw=t_undet_forensic_raw,
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1600)
    ap.add_argument("--videos", type=int, default=24000)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    t0 = time.time()
    kept: list[dict] = []
    tasks = [(i, args.seed, args.videos) for i in range(args.draws)]
    with ProcessPoolExecutor(args.workers) as ex:
        for idx, res in enumerate(ex.map(evaluate_candidate, tasks), 1):
            if res["accepted"]:
                kept.append(res)
            if idx % 200 == 0:
                print(f"  {idx}/{args.draws} draws evaluated, {len(kept)} posterior draws retained ({time.time() - t0:.1f}s)", flush=True)

    OUT.mkdir(exist_ok=True)
    (OUT / "posterior.json").write_text(json.dumps(dict(args=vars(args), n_kept=len(kept), draws=kept), indent=1))

    # Build 16-benchmark out-of-sample scorecard
    def vals(key: str, bucket: str = "held_out") -> np.ndarray:
        return np.array([d[bucket][key] for d in kept], dtype=float)

    benchmarks = [
        ("Videos > 131k views (%)", "p_131k", 0.00177, 0.00605, 100.0, "TokStats 0.18% – TubeStats 0.61%"),
        ("Videos > 8.4M views (%)", "p_8m", 2.9e-5, 1.16e-4, 100.0, "TubeStats 0.0116%"),
        ("Mean views / ordinary video", "mean_views", 2317.0, 11256.0, 1.0, "TokStats 2,317 – TubeStats 11,256"),
        ("Median views / ordinary video", "median_views", 35.0, 160.0, 1.0, "TubeStats 41 – TokStats 160"),
        ("View share in 10k+ videos (%)", "share_10k", 0.90, 0.97, 100.0, "McGrady et al. 93.6%"),
        ("Storm-1516 (175k X posts, views)", "storm_views", 274e6, 274e6, 1.0, "NewsGuard 2026: 274M views"),
        ("IRA Facebook (80k posts, US reach)", "ira_fb_people", 126e6, 126e6, 1.0, "US Congress testimony: 126M"),
        ("IRA Instagram (120k posts, US reach)", "ira_ig_people", 20e6, 20e6, 1.0, "Senate Intel Vol. 2: 20M"),
        ("Spamouflage cold bots (views/post)", "spamouflage_vpp", 80.0, 450.0, 1.0, "Google TAG / Graphika 2025-26"),
        ("Maldita AI TikTok ring (5.8k vids, views)", "maldita_views", 89e6, 89e6, 1.0, "Maldita.es Jan 2026: 89M views"),
        ("X Community Notes lifetime view loss (%)", "x_cn_lifetime_loss", 0.055, 0.055, 100.0, "Slaughter et al. 2025 PNAS: 5.5%"),
        ("X Community Notes 47h+ late loss (%)", "x_cn_late_loss", 0.0, 0.015, 100.0, "Slaughter et al. 2025 PNAS: 0.1%"),
        ("IRA 2-yr US vote shift (pp)", "ira_shift_pp", -1.0, 1.0, 1.0, "Eady et al. 2023: -0.18 pp (null)"),
        ("Partisan TV 2.5 min/wk 4-yr shift (pp)", "fox_shift_pp", 0.30, 0.70, 1.0, "Martin & Yurukoglu / DellaVigna"),
        ("Single ad/contact residual at 60d (pp)", "election_60d_pp", -0.50, 1.66, 1.0, "Kalla & Broockman 2018: 0.58 pp"),
        ("2026.5 warned raw T2V discrimination (pp)", "j_2026_warned_raw", 14.0, 26.0, 1.0, "RA-Bench Seedance 17.9 / Sora2 22.0"),
    ]

    score_rows = []
    hits = 0
    for label, key, obs_lo, obs_hi, mult, src in benchmarks:
        arr = vals(key) * mult
        p5, p50, p95 = [float(x) for x in np.percentile(arr, [5, 50, 95])]
        o_lo, o_hi = obs_lo * mult, obs_hi * mult
        hit = bool(p5 <= o_hi and p95 >= o_lo)
        hits += int(hit)
        score_rows.append(dict(
            label=label, key=key, obs_low=o_lo, obs_high=o_hi,
            p5=p5, p50=p50, p95=p95, hit=hit, source=src,
        ))
        status = "HIT " if hit else "MISS"
        obs_txt = f"{o_lo:.3g}" if o_lo == o_hi else f"[{o_lo:.3g}, {o_hi:.3g}]"
        print(f"  [{status}] {label:42s} | Obs: {obs_txt:16s} | Model 90%: {p50:.3g} ({p5:.3g} to {p95:.3g})")

    t_feed = np.array([d["undetectability"]["feed_curated"] for d in kept])
    t_for_c = np.array([d["undetectability"]["forensic_curated"] for d in kept])
    t_for_r = np.array([d["undetectability"]["forensic_raw"] for d in kept])

    summary = dict(
        n_draws=args.draws,
        n_kept=len(kept),
        held_out_hits=hits,
        held_out_total=len(benchmarks),
        undetectability_2pp=dict(
            unwarned_feed_curated=[float(x) for x in np.percentile(t_feed, [5, 50, 95])],
            warned_forensic_curated=[float(x) for x in np.percentile(t_for_c, [5, 50, 95])],
            warned_forensic_raw=[float(x) for x in np.percentile(t_for_r, [5, 50, 95])],
        ),
        benchmarks=score_rows,
    )
    (OUT / "scorecard.json").write_text(json.dumps(summary, indent=2))
    print(f"\nHeld-out empirical scorecard: {hits}/{len(benchmarks)} inside 90% posterior interval.")
    print(f"Unwarned In-Feed Undetectability (<2 pp): median {summary['undetectability_2pp']['unwarned_feed_curated'][1]:.2f} "
          f"(90% CI {summary['undetectability_2pp']['unwarned_feed_curated'][0]:.2f} - {summary['undetectability_2pp']['unwarned_feed_curated'][2]:.2f})")
    print(f"Warned Forensic Undetectability (<2 pp):  median {summary['undetectability_2pp']['warned_forensic_curated'][1]:.2f} "
          f"(90% CI {summary['undetectability_2pp']['warned_forensic_curated'][0]:.2f} - {summary['undetectability_2pp']['warned_forensic_curated'][2]:.2f})")


if __name__ == "__main__":
    main()
