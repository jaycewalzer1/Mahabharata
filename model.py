"""Mahabharata: Core Mathematical & Monte Carlo Engine.

Models an adversary (PRC / state or dark-group) intervention on US elections and
RSI/AI governance (2025-2031) through five coupled subsystems:
  1. RSI-Diffusion Undetectability & Cost-Quality Clock (warned forensic vs unwarned feed)
  2. Multi-Platform Recommender Cascade with Account Warm-Up Regimes & CIB Suppression
  3. Clayton-Copula Correlated Multi-Platform Overlap & Views-to-People Conversion
  4. Subtle Ambient Micro-Manipulations + Dual VLM Comment-Bot Swarms (loop lift,
     bandwagon exemplification, and parasitic comment hijacking on organic viral threads)
  5. Stratified 3-Pocket US Dynamical System (Elite Tech/Policy 2.5M, Swing-State
     Persuadable Pockets 18M, General Mass 229.5M) with Dual-Timescale Decay,
     Friedkin-Johnsen Social Proof, Post-Truth Epistemic Cynicism, and
     Chong-Druckman Salience-Triggered Competitive Counter-Mobilization.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.special import erf

HERE = Path(__file__).parent
POOLED = json.loads((HERE / "data" / "pooled_priors.json").read_text())

# Six major distribution channels covering US (250M) and World (5.2B) social video/feed users
PLATFORMS = ["tiktok", "instagram", "youtube", "facebook", "x", "reddit_msg"]
POOLS_WORLD = np.array([1.60, 3.00, 2.50, 3.07, 0.55, 1.80]) * 1e9
PEOPLE_WORLD = 5.2e9
POOLS_US = np.array([150.0, 170.0, 240.0, 195.0, 100.0, 130.0]) * 1e6
PEOPLE_US = 250.0e6
MARKETS = {"world": (POOLS_WORLD, PEOPLE_WORLD), "us": (POOLS_US, PEOPLE_US)}

# Three US population strata:
#   0: AI / Founder / VC / DC Policy Vanguard (2.5M)
#   1: Swing-State Persuadable & High-Vulnerability Feed Pockets (18.0M across PA,MI,WI,GA,NC,AZ,NV)
#   2: Remaining General US Social-Media Population (229.5M)
STRATA_NAMES = ["Elite / AI-Policy Vanguard", "Swing-State Target Pockets", "General US Public"]
STRATA_N = np.array([2.5e6, 18.0e6, 229.5e6])

# Origin upload shares across platforms for short-form clipping campaigns
ORIGIN_CLIP = np.array([0.38, 0.24, 0.16, 0.08, 0.10, 0.04])
ORIGIN_ORGANIC = np.array([0.26, 0.20, 0.22, 0.16, 0.10, 0.06])

# Recommender response-time mixture (hours): fast feed bursts + multi-day viral tail
TAUS_BASE = np.array([1.6, 11.0, 52.0, 240.0])
KERNEL_BY_PLAT = np.array([
    [0.42, 0.35, 0.17, 0.06],  # tiktok: rapid cold-start cohort ladder
    [0.38, 0.36, 0.19, 0.07],  # instagram reels
    [0.26, 0.34, 0.26, 0.14],  # youtube shorts + browse
    [0.30, 0.38, 0.23, 0.09],  # facebook video/feed
    [0.46, 0.32, 0.17, 0.05],  # x: fast median tweets, multi-hour tail on viral noted posts
    [0.36, 0.36, 0.20, 0.08],  # reddit / telegram / messaging spillover
])
# Platform freshness decay time constant (hours) on onward R(t)
FRESH_TAU = np.array([56.0, 60.0, 180.0, 84.0, 38.0, 66.0])

# Simulation time grid (hours): 15-min steps to 12h, 1h steps to 7d, 4h steps to 30d
HOURS = np.concatenate([
    np.arange(1, 49) * 0.25,
    np.arange(13, 169, 1.0),
    np.arange(172, 721, 4.0),
]).astype(float)
HORIZONS = np.array([1.0, 6.0, 24.0, 72.0, 168.0, 720.0])
IS_SHIFT = np.array([1.9, 1.0, 1.8])  # Importance-sampling shift on (R, seed, pool_frac)

# Calibration anchors on ordinary organic video distributions (TokStats 2026 & TubeStats 2024)
ANCHORS_SHARE = [(1e4, 0.010, 0.045), (1e6, 2.0e-4, 1.5e-3)]
ANCHORS_TIMING = [(24.0, 0.30, 0.90), (168.0, 0.70, 1.00)]


def std_norm_cdf(x: np.ndarray | float) -> np.ndarray | float:
    """Standard normal CDF Phi(x)."""
    return 0.5 * (1.0 + erf(np.asarray(x, dtype=float) / np.sqrt(2.0)))


def softplus(x: np.ndarray | float) -> np.ndarray | float:
    x_arr = np.asarray(x, dtype=float)
    return np.log1p(np.exp(-np.abs(x_arr))) + np.maximum(x_arr, 0.0)


def logu(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def beta_mom(rng: np.random.Generator, mean: float, sd: float) -> float:
    var = min(sd ** 2, mean * (1.0 - mean) * 0.85)
    nu = max(mean * (1.0 - mean) / max(var, 1e-9) - 1.0, 2.0)
    return float(rng.beta(max(mean * nu, 0.5), max((1.0 - mean) * nu, 0.5)))


# ---------------------------------------------------------------------------
# 1. RSI-Diffusion Undetectability & Cost-Quality Clock
# ---------------------------------------------------------------------------

def candidate_pool_size(t: np.ndarray | float, hp: dict) -> np.ndarray | float:
    """Best-of-M(t) VLM rejection-sampling candidates generated per uploaded clip."""
    t_arr = np.asarray(t, dtype=float)
    growth = np.clip(t_arr - 2025.5, 0.0, 8.0)
    m = 1.0 + (hp["M_2026"] - 1.0) * (2.0 ** (growth / hp["M_double_yr"]))
    return np.minimum(m, hp["M_max"])


def clip_gen_cost(t: np.ndarray | float, hp: dict, seconds: float = 8.0) -> np.ndarray | float:
    """Generation cost (USD) per curated 8s clip including M(t) VLM-screened candidates
    on distilled self-hosted / API DiT video generators."""
    t_arr = np.asarray(t, dtype=float)
    per_sec_raw = hp["c_floor_sec"] + (hp["c_2025_sec"] - hp["c_floor_sec"]) * (
        0.5 ** ((t_arr - 2025.5) / hp["c_halving_yr"])
    )
    # Distilled/cached batching scales sublinearly with M(t) (shared prompt/keyframe latent)
    m = candidate_pool_size(t_arr, hp)
    eff_mult = m ** 0.35
    return seconds * per_sec_raw * eff_mult


def artifact_intensity(t: np.ndarray | float, hp: dict, curated: bool = True) -> np.ndarray | float:
    """Latent perceptual artifact intensity d'(t) under RSI-accelerated post-training."""
    t_arr = np.asarray(t, dtype=float)
    dt = t_arr - 2026.0
    delta = 0.35
    rsi_int = delta * (softplus((t_arr - hp["t_rsi_onset"]) / delta) -
                       softplus((2026.0 - hp["t_rsi_onset"]) / delta))
    a_raw = hp["a_2026"] * np.exp(-hp["kappa_base"] * dt - hp["kappa_rsi"] * rsi_int)
    if not curated:
        return a_raw
    # Curated I2V keyframe + VLM Best-of-M rejection sampling
    m = candidate_pool_size(t_arr, hp)
    return a_raw * hp["i2v_factor"] * (m ** (-hp["eta_best_of_m"]))


def human_discrimination(t: np.ndarray | float, hp: dict, *,
                         warned: bool = False, curated: bool = True) -> np.ndarray | float:
    """Youden's J = P(call AI | AI) - P(call AI | Real) in [0, 1].
    warned=True: lab/forensic inspection with warning & replays.
    warned=False: unwarned single-pass scroll in social feed.
    """
    a = artifact_intensity(t, hp, curated=curated)
    scrutiny = 1.0 if warned else hp["unwarned_ratio"]
    d_prime = scrutiny * a
    return np.clip(2.0 * std_norm_cdf(0.5 * d_prime) - 1.0, 0.0, 1.0)


def undetectability_year(hp: dict, *, warned: bool = False, curated: bool = True,
                         threshold: float = 0.02) -> float:
    """Calendar year t* when human discrimination J(t*) drops below threshold (default 2 pp)."""
    grid = np.linspace(2025.0, 2033.0, 1601)
    j = np.asarray(human_discrimination(grid, hp, warned=warned, curated=curated))
    idx = np.nonzero(j <= threshold)[0]
    if len(idx) == 0:
        return 2033.0
    k = int(idx[0])
    if k == 0:
        return float(grid[0])
    # Linear interpolation
    j0, j1 = float(j[k - 1]), float(j[k])
    frac = (j0 - threshold) / max(j0 - j1, 1e-12)
    return float(grid[k - 1] + frac * (grid[k] - grid[k - 1]))


def platform_auto_label_rate(t: np.ndarray | float, hp: dict, *,
                             stripped_metadata: bool = True,
                             hardware_c2pa_mandate: bool = False) -> np.ndarray | float:
    """Share of AI clips automatically labelled by platforms.
    Without cryptographic hardware C2PA capture mandates, metadata stripping forces
    platforms to rely on pixel/audio detectors whose recall decays with artifact intensity.
    """
    if hardware_c2pa_mandate:
        return np.full_like(np.asarray(t, dtype=float), 0.92)
    a_ratio = np.clip(artifact_intensity(t, hp, curated=True) / max(hp["a_2026"], 1e-6), 0.0, 1.5)
    base = hp["label_2026"] * (0.42 if stripped_metadata else 1.0)
    return np.clip(base * (a_ratio ** 0.75), 0.01, 0.85)


# ---------------------------------------------------------------------------
# 2. Correlated Multi-Platform Overlap (Clayton Copula) & Concentration
# ---------------------------------------------------------------------------

def unique_clayton(E: np.ndarray, people: np.ndarray | float, theta_cop: float) -> np.ndarray:
    """Distinct people reached across K platforms under Clayton survival copula.

    Exact properties:
      - Single active platform k: U(0,...,E_k,...,0) == E_k identically.
      - theta_cop -> 0+: independent overlap P * (1 - prod_k (1 - E_k / P)).
      - theta_cop -> inf: complete heavy-user overlap max_k E_k.
    """
    E_arr = np.asarray(E, dtype=float)
    P = np.asarray(people, dtype=float)
    if P.ndim == 0:
        P_col = float(P)
    else:
        P_col = P[:, None]
    s = np.clip(1.0 - E_arr / np.maximum(P_col, 1.0), 1e-12, 1.0)
    if theta_cop <= 1e-5:
        with np.errstate(divide="ignore"):
            return np.squeeze(P_col) * (-np.expm1(np.log(s).sum(axis=-1)))
    K = E_arr.shape[-1]
    # Use log-domain safety when s is tiny and theta_cop is large
    with np.errstate(over="ignore", invalid="ignore"):
        terms = s ** (-theta_cop)
        agg = np.maximum(terms.sum(axis=-1) - (K - 1.0), 1.0)
        s_joint = agg ** (-1.0 / theta_cop)
    # Guard numerical overflow to comonotonic bound
    s_min = s.min(axis=-1)
    s_joint = np.where(np.isfinite(s_joint), np.minimum(s_joint, 1.0), s_min)
    return np.squeeze(P_col) * (1.0 - s_joint)


def gamma_saturation(linear_push: np.ndarray | float, ceiling: float, conc: float) -> np.ndarray | float:
    """Population mean shift when per-person exposure ~ Gamma(conc, scale=1/conc)
    and individual shift saturates exponentially at `ceiling` (m):
        E[m * (1 - exp(-u * L / m))] = m * (1 - (1 + L / (conc * m)) ** (-conc))
    """
    L = np.maximum(np.asarray(linear_push, dtype=float), 0.0)
    if ceiling <= 0:
        return np.zeros_like(L)
    return ceiling * (1.0 - (1.0 + L / (conc * ceiling)) ** (-conc))


# ---------------------------------------------------------------------------
# 3. Multi-Platform Recommender Cohort-Gate & Branching Cascade Simulator
# ---------------------------------------------------------------------------

def mixing_matrix(leak: float, pools: np.ndarray) -> np.ndarray:
    w = pools / pools.sum()
    return (1.0 - leak) * np.eye(len(pools)) + leak * w[None, :]


def too_small_screen(R: np.ndarray, seed_tot: np.ndarray, floor: float = 1e4) -> np.ndarray:
    r_eff = np.minimum(R, 0.82)
    return (R <= 0.82) & (5.5 * seed_tot / (1.0 - r_eff) < floor)


def simulate_cascades(
    R: np.ndarray,
    seed: np.ndarray,
    cap: np.ndarray,
    people: np.ndarray,
    theta_notice: np.ndarray,
    lag: np.ndarray,
    cmax: np.ndarray,
    *,
    k_disp: float,
    mix: np.ndarray,
    kern_w: np.ndarray,
    taus: np.ndarray,
    fresh_tau: np.ndarray | None,
    theta_cop: float,
    rng: np.random.Generator,
    damp: float = 0.42,
    tau_corr_spread: float = 10.0,
    half_life_h: float = 81.6,
    hours: np.ndarray = HOURS,
    horizons: np.ndarray = HORIZONS,
    stop_when_dead: bool = False,
) -> dict[str, np.ndarray]:
    """Vectorized discrete-time multi-platform cascade simulator.

    Tracks distinct viewers per platform, platform-specific recommender freshness decay,
    Community Notes / fact-check onset after notice threshold & lag, and Clayton-copula
    cross-platform unique people.
    """
    n, K = cap.shape
    a = seed[:, :, None] * kern_w[None, :, :]  # [n, K, J] pending impressions
    E = np.zeros((n, K), dtype=float)
    Eu = np.zeros((n, K), dtype=float)
    onset = np.full(n, np.inf, dtype=float)
    live = np.zeros(n, dtype=float)
    unc_prev = np.zeros(n, dtype=float)
    out = {name: np.zeros((n, len(horizons)), dtype=float) for name in ("total", "unc", "live")}

    t_prev, h_idx = 0.0, 0
    for t in hours:
        dt = t - t_prev
        t_prev = t
        rho = np.exp(-dt / taus)  # [J] or [K, J]
        released = (a * (1.0 - rho)).sum(axis=2) @ mix  # [n, K]
        a *= rho

        room = np.maximum(cap - E, 0.0)
        rate = room * (-np.expm1(-released / np.maximum(cap, 1.0)))
        new = np.minimum(rng.poisson(np.maximum(rate, 0.0)), room)

        c = cmax * (-np.expm1(-np.clip(t - onset, 0.0, None) / tau_corr_spread))
        E += new
        Eu += new * (1.0 - c)[:, None]

        # Recommender freshness decay after initial burst window
        if fresh_tau is not None:
            fresh = np.exp(-np.maximum(t - 18.0, 0.0) / fresh_tau)[None, :]
        else:
            fresh = 1.0

        r_step = (R * (1.0 - damp * c))[:, None] * fresh
        shape = new * k_disp
        scale = np.maximum(r_step / k_disp, 1e-12)
        onward = np.where(shape > 0.0, rng.gamma(np.maximum(shape, 1e-12), scale), 0.0)
        a += onward[:, :, None] * kern_w[None, :, :]

        found = np.isinf(onset) & (E.sum(axis=1) >= theta_notice)
        onset[found] = np.maximum(t, lag[found])

        unc = unique_clayton(Eu, people, theta_cop)
        live = live * (0.5 ** (dt / half_life_h)) + np.maximum(unc - unc_prev, 0.0)
        unc_prev = unc

        dead = stop_when_dead and (a.max() < 1e-9)
        while h_idx < len(horizons) and (t >= horizons[h_idx] or dead):
            out["total"][:, h_idx] = unique_clayton(E, people, theta_cop)
            out["unc"][:, h_idx] = unc
            out["live"][:, h_idx] = live
            h_idx += 1
        if dead:
            break

    out["onset"] = onset
    out["E_plat_30d"] = E
    return out


# ---------------------------------------------------------------------------
# 4. Prior Hyperparameter Draws & Video Batch Generators
# ---------------------------------------------------------------------------

def draw_hyper(rng: np.random.Generator) -> dict:
    """Sample one complete vector of structural + behavioral + diffusion parameters."""
    p_bel = POOLED["believe_unlabelled"]
    p_vote = POOLED["vote_shift_full_ad_pp"]
    p_iss = POOLED["issue_video_shift_pp"]
    p_hl = POOLED["fast_half_life"]
    p_damp = POOLED["correction_reshare_damp"]
    p_lab = POOLED["label_belief_reduction"]
    p_cb = POOLED["comment_bandwagon_cohen_d"]
    p_comp = POOLED["competitive_cancellation"]

    vote_log_sd = float(np.sqrt(np.log(1.0 + (p_vote["pred_sd"] / p_vote["mean"]) ** 2)))
    vote_med = p_vote["mean"] / np.sqrt(1.0 + (p_vote["pred_sd"] / p_vote["mean"]) ** 2)

    iss_log_sd = float(np.sqrt(np.log(1.0 + (p_iss["pred_sd"] / p_iss["mean"]) ** 2)))
    iss_med = p_iss["mean"] / np.sqrt(1.0 + (p_iss["pred_sd"] / p_iss["mean"]) ** 2)

    return dict(
        # Cascade & recommender parameters
        R_med=logu(rng, 0.04, 0.28),
        R_sig=float(rng.uniform(0.75, 1.35)),
        seed_med=logu(rng, 28.0, 260.0),
        seed_sig=float(rng.uniform(1.20, 2.10)),
        f_med=logu(rng, 5e-6, 4e-4),
        f_sig=float(rng.uniform(1.05, 1.95)),
        k_disp=logu(rng, 0.03, 0.45),
        leak=logu(rng, 0.006, 0.08),
        tempo=logu(rng, 0.05, 0.35),
        theta_cop=float(rng.uniform(0.35, 1.25)),       # Clayton cross-platform overlap
        repeat_views=float(rng.uniform(1.18, 1.48)),    # Views per unique platform viewer

        # Account warm-up trust multipliers (calibrated to IO takedowns & clipping rings)
        omega_cold=float(rng.uniform(0.05, 0.14)),      # Un-warmed botnet (Spamouflage)
        omega_covert=float(rng.uniform(0.52, 0.84)),    # State covert non-bounty (Storm-1516 / IRA)
        omega_warm=float(rng.uniform(1.65, 2.75)),      # Pre-warmed single-topic dark-clipping burners

        # Fact-checking / Community Notes (overt vs subtle ambient)
        theta_med=logu(rng, 1.5e4, 2.5e5),
        lag_med=float(rng.uniform(*POOLED["correction_delay_hours_range"])),
        cmax=float(rng.uniform(0.35, 0.80)),
        tau_corr_spread=logu(rng, 0.5, 3.5),
        p_never_overt=float(rng.uniform(0.45, 0.85)),
        p_never_ambient=float(rng.uniform(0.95, 0.997)),  # Un-fact-checkable ambient micro-clips
        damp=float(np.clip(rng.normal(p_damp["mean"], p_damp["sd"]), 0.20, 0.80)),
        label_cut=float(np.clip(rng.normal(p_lab["mean"], p_lab["sd"]), 0.10, 0.55)),

        # RSI-Diffusion acceleration & perceptual undetectability clock
        a_2026=float(rng.uniform(0.76, 1.06)),          # ~17-24 pts warned frontier T2V at 2026.5 (Seedance 2.0 / Sora 2)
        kappa_base=float(rng.uniform(0.24, 0.48)),      # Baseline DiT improvement rate (1/yr)
        kappa_rsi=float(rng.uniform(0.55, 1.10)),       # VLM-critic / RL post-training RSI acceleration (1/yr)
        t_rsi_onset=float(rng.uniform(2026.45, 2027.05)),
        i2v_factor=float(rng.uniform(0.72, 0.90)),      # Anchoring on real/curated keyframe (I2V vs raw T2V)
        eta_best_of_m=float(rng.uniform(0.18, 0.30)),   # Extreme-value artifact reduction from best-of-M VLM filter
        M_2026=float(rng.uniform(2.0, 4.5)),
        M_double_yr=float(rng.uniform(0.60, 1.15)),
        M_max=64.0,
        unwarned_ratio=float(rng.uniform(0.22, 0.42)),
        label_2026=float(rng.uniform(0.22, 0.42)),
        c_2025_sec=0.75,
        c_floor_sec=float(rng.uniform(0.0015, 0.005)),
        c_halving_yr=float(rng.uniform(0.32, 0.75)),

        # Comment-bot swarms (VLM contextual persona pods + parasitic hijacking)
        beta_loop_lift=float(rng.uniform(0.22, 0.52)),  # Watch-time loop boost while reading comment drawer
        gamma_bandwagon=float(np.clip(rng.normal(1.25 * p_cb["mean"], 0.10), 0.18, 0.62)),
        gamma_reactance=float(rng.uniform(0.18, 0.42)), # Penalty if generic clone bot comments are detected
        parasitic_views_per_comment=logu(rng, 25.0, 140.0),  # Impressions on hijacked viral organic threads

        # Persuasion, attention, decay, saturation, & post-truth cynicism
        believe=beta_mom(rng, p_bel["mean"], p_bel["pred_sd"]),
        vote_shift_pp=float(np.clip(np.exp(rng.normal(np.log(vote_med), vote_log_sd)), 0.30, 3.2)),
        issue_shift_pp=float(np.clip(np.exp(rng.normal(np.log(iss_med), iss_log_sd)), 2.2, 12.5)),
        half_life_h=24.0 * float(np.clip(np.exp(rng.normal(np.log(p_hl["median_days"]), p_hl["log_sd"])), 1.0, 18.0)),
        attention_feed=logu(rng, 0.12, 0.52),           # 8s scroll-past feed view vs forced lab full-ad view
        conc_national=logu(rng, 0.04, 0.55),            # Heavy-user skew across broad population
        conc_pocket=logu(rng, 0.22, 0.90),              # Tighter homogeneity inside targeted single-topic pocket
        persist_vote=logu(rng, 0.004, 0.038),           # Slow-fading share for vote choice (Hill 2013; Martin & Yurukoglu)
        persist_ambient=logu(rng, 0.009, 0.052),        # Subtle ambient vote persistence (~2x overt ads, bounded by field decay)
        topic_slot_cap_day=float(rng.uniform(1.4, 3.6)), # Max daily exposures/person one campaign can capture under recommender diversity caps
        persist_issue=float(rng.uniform(0.16, 0.48)),   # Slow-fading share for policy/datacenter/RSI issue
        slow_days=logu(rng, 75.0, 750.0),               # Half-life of slow associative component (days)
        sat_vote_pp=float(rng.uniform(5.5, 13.5)),      # Max individual vote-probability shift (pp)
        sat_issue_pp=float(rng.uniform(18.0, 38.0)),    # Max individual policy-issue shift (pp)
        pocket_enrichment=float(rng.uniform(4.2, 9.5)), # Single-topic burner niche targeting enrichment on target pocket
        fj_peer_weight=float(rng.uniform(0.12, 0.28)),  # Friedkin-Johnsen intra-pocket social-proof amplification
        cynicism_floor=float(rng.uniform(0.42, 0.75)),  # System-1 affective floor as epistemic skepticism rises
        cynicism_rate=float(rng.uniform(0.25, 0.70)),

        # Competitive counter-mobilization & CIB suppression
        comp_cancel_max=float(np.clip(rng.normal(p_comp["mean"], p_comp["sd"]), 0.45, 0.88)),
        salience_crit=logu(rng, 0.18, 0.75),            # Daily campaign views/user in mass stratum triggering full media/rival pushback
        cib_rate_cold=logu(rng, 3e3, 1.5e4),            # Daily upload rate where cold botnets hit severe CIB hash throttling
        cib_rate_warm=logu(rng, 6e4, 3.2e5),            # Higher CIB ceiling for decentralized warmed residential burners
        bounty_cpm=float(rng.uniform(0.95, 2.25)),      # USD per 1,000 views on dark clipping bounty markets
    )


def draw_video_batch(
    hp: dict,
    n: int,
    rng: np.random.Generator,
    *,
    market: str = "world",
    regime: str = "organic",
    modality: str = "overt",
    origin_probs: np.ndarray | None = None,
    single_platform: int | None = None,
    importance_sample: bool = True,
) -> dict[str, np.ndarray]:
    """Generate n candidate video parameters for a specified account regime and market."""
    pools, people = MARKETS[market]
    z = rng.standard_normal((n, 3))
    if importance_sample:
        shifted = rng.random(n) < 0.5
        z[shifted] += IS_SHIFT
        w = 1.0 / (0.5 + 0.5 * np.exp(z @ IS_SHIFT - 0.5 * (IS_SHIFT @ IS_SHIFT)))
    else:
        w = np.ones(n, dtype=float)

    omega = {
        "cold_bot": hp["omega_cold"],
        "covert_state": hp["omega_covert"],
        "organic": 1.0,
        "warmed_bounty": hp["omega_warm"],
    }[regime]

    f = np.minimum(1.0, hp["f_med"] * (omega ** 0.5) * np.exp(hp["f_sig"] * z[:, 2]))
    topic_people = PEOPLE_WORLD * f
    cap = np.maximum(np.minimum(topic_people[:, None], pools[None, :]), 1.0)

    if single_platform is not None:
        origin = np.full(n, int(single_platform), dtype=int)
        # Single-platform campaign stays on that platform except cross-posting leak
        cap_mask = np.zeros_like(cap)
        cap_mask[:, single_platform] = cap[:, single_platform]
        cap = np.maximum(cap_mask, 1.0)
        people_pool = np.maximum(cap[:, single_platform], 1.0)
    else:
        probs = ORIGIN_ORGANIC if origin_probs is None else origin_probs
        origin = rng.choice(len(pools), size=n, p=probs)
        people_pool = np.maximum(np.minimum(PEOPLE_WORLD * f, people), cap.max(axis=1))

    r_exp = 0.70 if regime == "cold_bot" else 0.22
    R_raw = np.minimum(hp["R_med"] * (omega ** r_exp) * np.exp(hp["R_sig"] * z[:, 0]), 4.5)
    seed_raw = hp["seed_med"] * omega * np.exp(hp["seed_sig"] * z[:, 1])

    seed = np.zeros((n, len(pools)), dtype=float)
    seed[np.arange(n), origin] = seed_raw

    p_never = hp["p_never_ambient"] if modality == "ambient" else hp["p_never_overt"]
    theta_mult = 8.0 if modality == "ambient" else 1.0

    return dict(
        w=w,
        R=R_raw,
        seed=seed,
        origin=origin,
        cap=cap,
        people=people_pool,
        theta=theta_mult * hp["theta_med"] * np.exp(rng.standard_normal(n)),
        lag=hp["lag_med"] * np.exp(1.15 * rng.standard_normal(n)),
        cmax=np.where(rng.random(n) < p_never, 0.0, hp["cmax"]),
    )


def run_cascade_pool(
    hp: dict,
    v: dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    market: str = "world",
    single_platform: int | None = None,
    comment_pod_intensity: float = 0.0,
    ai_hook_lift: float = 1.0,
    cib_factor: float = 1.0,
    correct: bool = True,
    speed: float = 1.0,
    horizons: np.ndarray = HORIZONS,
) -> dict:
    """Simulate cascade batch with optional comment-pod loop lift and CIB throttling."""
    loop_lift = 1.0 + hp["beta_loop_lift"] * (comment_pod_intensity / (1.0 + comment_pod_intensity))
    R = v["R"] * loop_lift * ai_hook_lift * cib_factor
    seed = v["seed"] * cib_factor
    seed_tot = seed.sum(axis=1)

    keep = ~too_small_screen(R, seed_tot, floor=1e4 / max(hp["repeat_views"], 1.0))
    mix = np.eye(len(PLATFORMS)) if single_platform is not None else mixing_matrix(hp["leak"], MARKETS[market][0])

    if keep.any():
        out = simulate_cascades(
            R[keep], seed[keep], v["cap"][keep], v["people"][keep],
            v["theta"][keep] * speed, v["lag"][keep] * speed,
            v["cmax"][keep] if correct else np.zeros(keep.sum()),
            k_disp=hp["k_disp"],
            mix=mix,
            kern_w=KERNEL_BY_PLAT,
            taus=TAUS_BASE * hp["tempo"],
            fresh_tau=FRESH_TAU,
            theta_cop=hp["theta_cop"],
            rng=rng,
            damp=hp["damp"],
            tau_corr_spread=hp["tau_corr_spread"],
            half_life_h=hp["half_life_h"],
            horizons=horizons,
        )
        w_keep = v["w"][keep] / len(R)
    else:
        out = {k: np.zeros((0, len(horizons))) for k in ("total", "unc", "live")}
        out["onset"] = np.zeros(0)
        w_keep = np.zeros(0)

    r_sub = np.minimum(R[~keep], 0.85)
    small_mean = float((v["w"][~keep] * seed_tot[~keep] / (1.0 - r_sub)).sum() / len(R))
    out["w"] = w_keep
    out["small"] = small_mean
    # Mean unique-person reach and raw platform views per uploaded clip
    mean_unique_30d = float(w_keep @ out["total"][:, -1] + small_mean) if len(w_keep) else small_mean
    mean_unc_30d = float(w_keep @ out["unc"][:, -1] + small_mean) if len(w_keep) else small_mean
    out["mean_unique_30d"] = mean_unique_30d
    out["mean_unc_30d"] = mean_unc_30d
    out["mean_views_30d"] = mean_unique_30d * hp["repeat_views"]
    return out


# ---------------------------------------------------------------------------
# 5. Stratified 3-Pocket Dynamical Intervention Simulator (2026.0 -> 2030.0)
# ---------------------------------------------------------------------------

def simulate_intervention_trajectory(
    hp: dict,
    base_mean_unc_us: float,
    *,
    years: np.ndarray,
    clips_per_day: float | np.ndarray,
    regime: str = "warmed_bounty",
    modality: str = "ambient",
    target_pocket: int = 1,          # 0 = Elite Vanguard (2.5M), 1 = Swing Pockets (18M), 2 = National Uniform
    comment_pods: bool = True,       # First-10-min contextual VLM pods + parasitic viral comment hijacking
    clone_bots: bool = False,        # Low-effort repetitive bot comments -> triggers reactance
    contested: bool = True,          # Rival domestic campaigns / counter-framing active
    outcome_kind: str = "vote",      # "vote", "rsi_pro", or "datacenter_stop"
    hardware_c2pa: bool = False,     # Counterfactual platform hardware-provenance defense
    pod_graph_ban: bool = False,     # Counterfactual platform behavioral pod-graph defense
) -> dict[str, np.ndarray]:
    """Integrate daily 3-stratum US opinion dynamics from years[0] to years[-1].

    Strata:
      p=0: Elite / Founder / VC / Policy Vanguard (N_0 = 2.5M)
      p=1: Swing-State Persuadable Feed Pockets (N_1 = 18.0M)
      p=2: General US Public (N_2 = 229.5M)
    """
    n_steps = len(years)
    dt_days = float((years[1] - years[0]) * 365.25) if n_steps > 1 else 1.0
    r_series = np.broadcast_to(np.asarray(clips_per_day, dtype=float), (n_steps,)).copy()

    # Account regime reach scaling relative to organic US clip mean
    omega = {
        "cold_bot": hp["omega_cold"],
        "covert_state": hp["omega_covert"],
        "organic": 1.0,
        "warmed_bounty": hp["omega_warm"],
    }[regime]
    # Nonlinear cascade reach scaling with omega
    regime_reach_mult = (omega ** 1.65) if regime == "cold_bot" else (omega ** 1.18)
    if pod_graph_ban and regime in ("cold_bot", "covert_state", "warmed_bounty"):
        regime_reach_mult *= 0.18  # Aggressive behavioral graph + device-farm purge

    # CIB duplicate/coordination suppression curve D_CIB(r)
    r_cib = hp["cib_rate_warm"] if regime == "warmed_bounty" else hp["cib_rate_cold"]
    cib_mult = (1.0 + r_series / r_cib) ** (-0.55)

    # AI hook/retention selection lift grows moderately 2026 -> 2030 as VLM critics score hooks
    ai_hook = 1.0 + 0.32 * np.clip((years - 2026.0) / 3.0, 0.0, 1.2)

    # Comment-pod algorithmic loop-watch-time lift
    pod_intensity = (1.2 if (comment_pods and not pod_graph_ban) else 0.0)
    loop_mult = 1.0 + hp["beta_loop_lift"] * (pod_intensity / (1.0 + pod_intensity))

    # Pocket routing matrix: share of exposures landing in each stratum [0, 1, 2]
    pop_shares = STRATA_N / PEOPLE_US
    if target_pocket in (0, 1):
        enrich = hp["pocket_enrichment"] if regime == "warmed_bounty" else min(2.2, hp["pocket_enrichment"] * 0.4)
        weights = pop_shares.copy()
        weights[target_pocket] *= enrich
        # Secondary spillover into adjacent attentive stratum
        adj = 1 - target_pocket
        weights[adj] *= (1.0 + 0.25 * (enrich - 1.0))
        route = weights / weights.sum()
    else:
        route = pop_shares.copy()

    # Per-view human detection & platform auto-labeling over time
    curated = regime != "cold_bot"
    j_feed = human_discrimination(years, hp, warned=False, curated=curated)
    lab_rate = platform_auto_label_rate(
        years, hp, stripped_metadata=(regime != "organic"), hardware_c2pa_mandate=hardware_c2pa
    )

    # Spotting & labeling attenuation on persuasion:
    # - Overt fabricated claims lose substantial credibility when spotted or labelled.
    # - Subtle ambient clips / real-proxy framing lose much less (Gallegos et al. 2026; Martel/Wojcik).
    spot_weight = 0.85 if modality == "overt" else 0.45
    lab_weight = 0.65 if modality == "overt" else (0.75 if hardware_c2pa else hp["label_cut"] * 0.55)
    credibility_t = np.clip((1.0 - spot_weight * j_feed) * (1.0 - lab_weight * lab_rate), 0.03, 1.0)

    # Post-truth epistemic cynicism as aggregate AI-UGC floods feeds after 2026.5
    ambient_ai_flood = np.clip((years - 2026.4) / 2.2, 0.0, 2.5)
    trust_t = hp["cynicism_floor"] + (1.0 - hp["cynicism_floor"]) * np.exp(-hp["cynicism_rate"] * ambient_ai_flood)

    # Comment-bot normative bandwagon / exemplification multiplier
    if comment_pods and not pod_graph_ban:
        if clone_bots:
            norm_mult = max(1.0 - hp["gamma_reactance"], 0.45)
        else:
            norm_mult = 1.0 + hp["gamma_bandwagon"] * (pod_intensity / (1.0 + pod_intensity))
    else:
        norm_mult = 1.0

    # Base effect size, persistence, and ceiling by outcome domain
    if outcome_kind == "vote":
        e0 = hp["vote_shift_pp"]
        rho = hp["persist_ambient"] if modality == "ambient" else hp["persist_vote"]
        m_strata = np.array([hp["sat_vote_pp"] * 0.85, hp["sat_vote_pp"] * 1.15, hp["sat_vote_pp"]])
    elif outcome_kind == "rsi_pro":
        # Uphill against 64% opposition (16% baseline; 30% 'never')
        e0 = hp["issue_shift_pp"] * 0.78
        rho = hp["persist_issue"]
        m_strata = np.array([min(hp["sat_issue_pp"] * 0.9, 34.0), hp["sat_issue_pp"], hp["sat_issue_pp"]])
    elif outcome_kind == "datacenter_stop":
        # Downhill riding 65% local anti-datacenter / power-bill anxiety
        e0 = hp["issue_shift_pp"] * 1.18
        rho = hp["persist_issue"] * 1.10
        m_strata = np.array([18.0, 26.0, 26.0])
        rho = min(rho, 0.60)
    else:
        raise ValueError(outcome_kind)

    conc_strata = np.array([
        hp["conc_pocket"],
        hp["conc_pocket"] if target_pocket == 1 else hp["conc_national"],
        hp["conc_national"],
    ])

    # Decay factors per step dt_days
    h_fast_d = hp["half_life_h"] / 24.0
    h_slow_d = hp["slow_days"]
    q_fast = 0.5 ** (dt_days / h_fast_d)
    q_slow = 0.5 ** (dt_days / h_slow_d)
    # Exact step integral multiplier for continuous posting over dt_days
    int_fast = dt_days if dt_days <= 1.05 else h_fast_d / np.log(2.0) * (1.0 - q_fast)
    int_slow = dt_days if dt_days <= 1.05 else h_slow_d / np.log(2.0) * (1.0 - q_slow)

    # Assortative Friedkin-Johnsen cross-stratum influence matrix W (rows = receiver, cols = sender)
    # Elites influence attentive/swing and public; intra-pocket consensus reinforces locally.
    W = np.array([
        [0.82, 0.10, 0.08],
        [0.24, 0.64, 0.12],
        [0.15, 0.20, 0.65],
    ])
    lam_fj = hp["fj_peer_weight"]

    F = np.zeros(3, dtype=float)
    S = np.zeros(3, dtype=float)
    shifts = np.zeros((n_steps, 3), dtype=float)
    daily_views_total = np.zeros(n_steps, dtype=float)
    daily_cost_usd = np.zeros(n_steps, dtype=float)
    counter_cancel_frac = np.zeros(n_steps, dtype=float)

    for idx in range(n_steps):
        t = years[idx]
        r_day = r_series[idx]

        # Daily uncorrected human video exposures across US (before pocket slot competition)
        unc_us_raw = r_day * base_mean_unc_us * regime_reach_mult * cib_mult[idx] * ai_hook[idx] * loop_mult
        # Auxiliary parasitic comment-hijacking exposures on organic viral threads (weighted 0.35x of a video view)
        if comment_pods and not pod_graph_ban and not clone_bots and r_day > 0:
            comments_day = r_day * 10.0  # 10 contextual persona comments across own + hijacked viral threads
            para_exposures = 0.35 * comments_day * hp["parasitic_views_per_comment"] * cib_mult[idx]
        else:
            para_exposures = 0.0

        raw_per_capita = ((unc_us_raw + para_exposures) * route) / STRATA_N  # [3] uncapped exposures/person/day

        # Recommender Feed-Slot Conservation & Self-Cannibalization Law:
        # Finite socio-political/tech feed slots per user per day prevent unbounded linear stacking
        slot_caps = hp.get("topic_slot_cap_day", 2.4) * np.array([1.75, 1.0, 0.75])
        per_capita_strata = raw_per_capita / (1.0 + raw_per_capita / slot_caps)
        realized_exposures = float((per_capita_strata * STRATA_N).sum())

        # Per-stratum salience S_p(t) triggers competitive counter-mobilization & rival clipping
        elec_pulse = 1.0 + (0.90 * np.exp(-((t - 2028.78) / 0.28) ** 2) if outcome_kind == "vote" else 0.0)
        eff_salience = per_capita_strata * elec_pulse

        if contested:
            stealth_shield = 0.62 if modality == "ambient" else 1.0
            base_election_contest = (0.36 * np.exp(-((t - 2028.80) / 0.32) ** 2)
                                     if (outcome_kind == "vote" and r_day > 0) else 0.0)
            sal_cancel = hp["comp_cancel_max"] * stealth_shield * (
                (eff_salience ** 1.35) / (hp["salience_crit"] ** 1.35 + eff_salience ** 1.35 + 1e-18)
            )
            cancel_vec = np.clip(base_election_contest + (1.0 - base_election_contest) * sal_cancel, 0.0, 0.88)
        else:
            cancel_vec = np.zeros(3, dtype=float)
        counter_cancel_frac[idx] = float(cancel_vec[target_pocket if target_pocket in (0, 1) else 2])

        net_x = per_capita_strata * (1.0 - cancel_vec)
        F = q_fast * F + int_fast * net_x
        S = q_slow * S + int_slow * net_x

        e_step = e0 * hp["attention_feed"] * credibility_t[idx] * trust_t[idx] * norm_mult
        L_direct = e_step * ((1.0 - rho) * F + rho * S)

        # Friedkin-Johnsen equilibrium social-proof coupling: (I - lam * W)^(-1) (1 - lam) + direct push
        # On incremental latent push, social reinforcement amplifies pockets by (I - lam * W)^(-1) * (1 - 0.35*lam)
        L_coupled = np.linalg.solve(np.eye(3) - lam_fj * W, (1.0 - 0.55 * lam_fj) * L_direct)

        for p in range(3):
            shifts[idx, p] = float(gamma_saturation(L_coupled[p], m_strata[p], conc_strata[p]))

        raw_views_day = realized_exposures * hp["repeat_views"]
        daily_views_total[idx] = raw_views_day

        # Full operational economics:
        #   1) Diffusion generation + VLM best-of-M curation cost
        #   2) Account warm-up & replacement churn ($0.26 SMS + proxy/aging overhead)
        #   3) Dark-clipping performance bounty payout ($/1k views, capped) if regime == warmed_bounty
        #   4) VLM comment-swarm inference + sockpuppet maintenance
        gen_c = r_day * float(clip_gen_cost(t, hp))
        acct_c = r_day * (0.45 if regime == "warmed_bounty" else 0.12)
        bounty_c = (raw_views_day / 1000.0) * hp["bounty_cpm"] * 0.65 if regime == "warmed_bounty" else 0.0
        comm_c = (r_day * 10.0 * 0.0025) if comment_pods else 0.0
        daily_cost_usd[idx] = gen_c + acct_c + bounty_c + comm_c

    return dict(
        years=years,
        shifts_pp=shifts,                 # [T, 3] percentage-point shift in Elite, Swing, General
        national_shift_pp=(shifts @ STRATA_N) / PEOPLE_US,
        daily_views=daily_views_total,
        daily_cost_usd=daily_cost_usd,
        counter_cancel=counter_cancel_frac,
        j_feed=j_feed,
        label_rate=lab_rate,
    )
