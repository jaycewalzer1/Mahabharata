"""Mahabharata: Core Mathematical & Monte Carlo Engine.

Models an adversary (PRC / state or dark-group) intervention on US elections and
RSI/AI governance (2025-2031) through five coupled subsystems:
  1. RSI-Diffusion Undetectability & Cost-Quality Clock (warned forensic vs unwarned feed;
     supports both data-only baseline kappa_rsi=0 and RSI-accelerated scenario kappa_rsi>0)
  2. Multi-Platform Recommender Cascade with Account Warm-Up Regimes & CIB Suppression
  3. Clayton-Copula Correlated Multi-Platform Overlap & Views-to-People Conversion
  4. Subtle Ambient Micro-Manipulations + Dual VLM Comment-Bot Swarms (loop lift,
     bandwagon exemplification, and parasitic comment hijacking on organic viral threads)
  5. Stratified 3-Pocket US Dynamical System (Elite Tech/Policy 2.5M, Swing-State
     Persuadable Feed Pockets 18M, General Mass 229.5M) with Statewide Battleground
     Voter Dilution across all 31,938,368 certified 2024 battleground ballots.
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

# Certified 2024 presidential ballots cast across the 7 battleground states
# (PA 7,034,206 + MI 5,664,186 + NC 5,699,141 + GA 5,250,047 + WI 3,415,787 + AZ 3,390,161 + NV 1,484,840)
BATTLEGROUND_BALLOTS_2024 = float(POOLED.get("battleground_2024_ballots", 31_938_368))

# Three US social-media population strata:
#   0: AI / Founder / VC / DC Policy Vanguard (2.5M)
#   1: Swing-State Persuadable & Short-Form Feed Pockets (18.0M adults across PA,MI,WI,GA,NC,AZ,NV)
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
    """Generation cost (USD) per curated 8s clip including M(t) VLM-screened candidates."""
    t_arr = np.asarray(t, dtype=float)
    per_sec_raw = hp["c_floor_sec"] + (hp["c_2025_sec"] - hp["c_floor_sec"]) * (
        0.5 ** ((t_arr - 2025.5) / hp["c_halving_yr"])
    )
    m = candidate_pool_size(t_arr, hp)
    eff_mult = m ** 0.35
    return seconds * per_sec_raw * eff_mult


def artifact_intensity(
    t: np.ndarray | float,
    hp: dict,
    curated: bool = True,
    *,
    i2v: bool | None = None,
    rsi_enabled: bool = True,
) -> np.ndarray | float:
    """Latent perceptual artifact intensity d'(t).

    Modes:
      - curated=False, i2v=False: single-shot raw T2V (M=1, no keyframe conditioning)
      - curated=False, i2v=True:  single-shot I2V (M=1, real keyframe conditioning)
      - curated=True:             attacker-curated keyframe I2V + best-of-M(t) VLM filter
    """
    t_arr = np.asarray(t, dtype=float)
    dt = t_arr - 2026.0
    delta = 0.35
    k_rsi = hp["kappa_rsi"] if rsi_enabled else 0.0
    rsi_int = delta * (softplus((t_arr - hp["t_rsi_onset"]) / delta) -
                       softplus((2026.0 - hp["t_rsi_onset"]) / delta))
    a_raw = hp["a_2026"] * np.exp(-hp["kappa_base"] * dt - k_rsi * rsi_int)
    use_i2v = curated if i2v is None else bool(i2v)
    a_mod = a_raw * (hp["i2v_factor"] if use_i2v else 1.0)
    if not curated:
        return a_mod
    m = candidate_pool_size(t_arr, hp)
    return a_mod * (m ** (-hp["eta_best_of_m"]))


def human_discrimination(
    t: np.ndarray | float,
    hp: dict,
    *,
    warned: bool = False,
    curated: bool = True,
    i2v: bool | None = None,
    rsi_enabled: bool = True,
) -> np.ndarray | float:
    """Youden's J = P(call AI | AI) - P(call AI | Real) in [0, 1]."""
    a = artifact_intensity(t, hp, curated=curated, i2v=i2v, rsi_enabled=rsi_enabled)
    scrutiny = 1.0 if warned else hp["unwarned_ratio"]
    d_prime = scrutiny * a
    return np.clip(2.0 * std_norm_cdf(0.5 * d_prime) - 1.0, 0.0, 1.0)


def undetectability_year(
    hp: dict,
    *,
    warned: bool = False,
    curated: bool = True,
    i2v: bool | None = None,
    rsi_enabled: bool = True,
    threshold: float = 0.02,
) -> float:
    """Calendar year t* when human discrimination J(t*) drops below threshold (default 2 pp)."""
    grid = np.linspace(2025.0, 2035.0, 2001)
    j = np.asarray(human_discrimination(
        grid, hp, warned=warned, curated=curated, i2v=i2v, rsi_enabled=rsi_enabled
    ))
    idx = np.nonzero(j <= threshold)[0]
    if len(idx) == 0:
        return 2035.0
    k = int(idx[0])
    if k == 0:
        return float(grid[0])
    j0, j1 = float(j[k - 1]), float(j[k])
    frac = (j0 - threshold) / max(j0 - j1, 1e-12)
    return float(grid[k - 1] + frac * (grid[k] - grid[k - 1]))


def platform_auto_label_rate(
    t: np.ndarray | float,
    hp: dict,
    *,
    stripped_metadata: bool = True,
    hardware_c2pa_mandate: bool = False,
    c2pa_coverage: float = 0.92,
    rsi_enabled: bool = True,
) -> np.ndarray | float:
    """Share of AI clips automatically labelled by platforms."""
    if hardware_c2pa_mandate:
        return np.full_like(np.asarray(t, dtype=float), float(c2pa_coverage))
    a_ratio = np.clip(
        artifact_intensity(t, hp, curated=True, rsi_enabled=rsi_enabled) / max(hp["a_2026"], 1e-6),
        0.0, 1.5
    )
    base = hp["label_2026"] * (0.42 if stripped_metadata else 1.0)
    return np.clip(base * (a_ratio ** 0.75), 0.01, 0.85)


# ---------------------------------------------------------------------------
# 2. Correlated Multi-Platform Overlap (Clayton Copula) & Saturation
# ---------------------------------------------------------------------------

def unique_clayton(E: np.ndarray, people: np.ndarray | float, theta_cop: float) -> np.ndarray:
    """Distinct people reached across K platforms under Clayton survival copula."""
    E_arr = np.asarray(E, dtype=float)
    P = np.asarray(people, dtype=float)
    P_col = float(P) if P.ndim == 0 else P[:, None]
    s = np.clip(1.0 - E_arr / np.maximum(P_col, 1.0), 1e-12, 1.0)
    if theta_cop <= 1e-5:
        with np.errstate(divide="ignore"):
            return np.squeeze(P_col) * (-np.expm1(np.log(s).sum(axis=-1)))
    K = E_arr.shape[-1]
    with np.errstate(over="ignore", invalid="ignore"):
        terms = s ** (-theta_cop)
        agg = np.maximum(terms.sum(axis=-1) - (K - 1.0), 1.0)
        s_joint = agg ** (-1.0 / theta_cop)
    s_min = s.min(axis=-1)
    s_joint = np.where(np.isfinite(s_joint), np.minimum(s_joint, 1.0), s_min)
    return np.squeeze(P_col) * (1.0 - s_joint)


def gamma_saturation(linear_push: np.ndarray | float, ceiling: float, conc: float) -> np.ndarray | float:
    """Population mean shift under Gamma(conc, 1/conc) exposure heterogeneity."""
    L = np.maximum(np.asarray(linear_push, dtype=float), 0.0)
    if ceiling <= 0:
        return np.zeros_like(L)
    return ceiling * (1.0 - (1.0 + L / (conc * ceiling)) ** (-conc))


def battleground_statewide_shift(shifts_pp: np.ndarray, hp: dict) -> np.ndarray:
    """Convert 3-stratum social-media shifts [..., 3] into diluted statewide two-party
    vote-share shift across all 31,938,368 certified battleground ballots (PA,MI,NC,GA,WI,AZ,NV).

    Accounts for:
      1) Turnout of the 18.0M battleground short-form feed pocket (`pocket_turnout`),
         yielding theta_bg = (18.0M * pocket_turnout) / 31.94M (~36.6% of battleground ballots).
      2) Remaining (1 - theta_bg) battleground voters: fraction `nonpocket_social_share` (~67%)
         receive general Stratum-3 spillover `shifts_pp[..., 2]`, while offline voters get 0.
    """
    arr = np.asarray(shifts_pp, dtype=float)
    pocket_ballots = STRATA_N[1] * hp["pocket_turnout"]
    theta_bg = float(np.clip(pocket_ballots / BATTLEGROUND_BALLOTS_2024, 0.0, 1.0))
    nonpocket = hp["nonpocket_social_share"] * arr[..., 2]
    return theta_bg * arr[..., 1] + (1.0 - theta_bg) * nonpocket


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
    tau_corr_spread: float = 2.0,
    half_life_h: float = 81.6,
    hours: np.ndarray = HOURS,
    horizons: np.ndarray = HORIZONS,
    stop_when_dead: bool = False,
) -> dict[str, np.ndarray]:
    """Vectorized discrete-time multi-platform cascade simulator."""
    n, K = cap.shape
    a = seed[:, :, None] * kern_w[None, :, :]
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
        rho = np.exp(-dt / taus)
        released = (a * (1.0 - rho)).sum(axis=2) @ mix
        a *= rho

        room = np.maximum(cap - E, 0.0)
        rate = room * (-np.expm1(-released / np.maximum(cap, 1.0)))
        new = np.minimum(rng.poisson(np.maximum(rate, 0.0)), room)

        c = cmax * (-np.expm1(-np.clip(t - onset, 0.0, None) / tau_corr_spread))
        E += new
        Eu += new * (1.0 - c)[:, None]

        fresh = np.exp(-np.maximum(t - 18.0, 0.0) / fresh_tau)[None, :] if fresh_tau is not None else 1.0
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
# 4. Wide Hyperparameter Priors & Parameter Classification Metadata
# ---------------------------------------------------------------------------

# Maps every hyperparameter to its epistemic role before empirical updating
PARAMETER_META: dict[str, tuple[str, str]] = {
    "R_med": ("cascade_calib", "Median organic branching ratio"),
    "R_sig": ("cascade_calib", "Log-SD of organic branching ratio"),
    "seed_med": ("cascade_calib", "Median cold-start cohort seed impressions"),
    "seed_sig": ("cascade_calib", "Log-SD of initial cohort seed"),
    "f_med": ("cascade_calib", "Median topic audience fraction"),
    "f_sig": ("cascade_calib", "Log-SD of topic audience fraction"),
    "k_disp": ("cascade_calib", "Gamma onward branching dispersion"),
    "leak": ("assumption", "Cross-platform resharing leak rate"),
    "tempo": ("cascade_calib", "Recommender latency multiplier"),
    "theta_cop": ("assumption", "Clayton copula cross-platform audience overlap"),
    "repeat_views": ("cascade_calib", "Platform views per distinct viewer"),
    "omega_cold": ("regime_calib", "Cold botnet trust multiplier (Spamouflage)"),
    "omega_covert": ("regime_calib", "Covert state non-bounty multiplier (IRA IG)"),
    "omega_warm": ("regime_calib", "Warmed bounty burner multiplier (Maldita ring)"),
    "theta_med": ("assumption", "Median viral views before fact-check notice"),
    "lag_med": ("literature_prior", "Community Notes consensus delay (hours)"),
    "cmax": ("assumption", "Max fraction of post-note viewers seeing correction"),
    "tau_corr_spread": ("assumption", "Note rollout time constant after consensus (h)"),
    "p_never_overt": ("assumption", "Share of overt claims never receiving a note"),
    "p_never_ambient": ("assumption", "Share of un-fact-checkable ambient clips never noted"),
    "damp": ("literature_prior", "Post-note resharing reduction"),
    "label_cut": ("literature_prior", "Belief discount on AI-labelled clips"),
    "a_2026": ("diffusion_calib", "2026.0 frontier T2V artifact intensity d'"),
    "kappa_base": ("diffusion_calib", "2024-2026 empirical DiT artifact decay rate (1/yr)"),
    "kappa_rsi": ("scenario_assumption", "Post-2026 RSI VLM-critic acceleration (1/yr)"),
    "t_rsi_onset": ("scenario_assumption", "Onset year of RSI diffusion post-training"),
    "i2v_factor": ("diffusion_calib", "Single-shot keyframe I2V vs raw T2V artifact ratio"),
    "eta_best_of_m": ("scenario_assumption", "Best-of-M VLM rejection-sampling scaling exponent"),
    "M_2026": ("scenario_assumption", "2026 VLM candidate pool size per uploaded clip"),
    "M_double_yr": ("scenario_assumption", "Doubling time of candidate pool M(t) (yr)"),
    "unwarned_ratio": ("diffusion_calib", "Unwarned feed scroll vs warned forensic scrutiny ratio"),
    "label_2026": ("assumption", "2026 baseline automated platform AI-label recall"),
    "c_floor_sec": ("assumption", "Asymptotic distilled inference floor ($/sec)"),
    "c_halving_yr": ("diffusion_calib", "2025-2026 audio-video $/sec API price halving time (yr)"),
    "beta_loop_lift": ("assumption", "First-10-min comment-drawer video loop-completion lift"),
    "gamma_bandwagon": ("literature_prior", "Congruent comment bandwagon persuasion lift"),
    "gamma_reactance": ("literature_prior", "Repetitive clone-bot reactance backlash"),
    "parasitic_views_per_comment": ("assumption", "Views per hijacked comment on organic viral threads"),
    "believe": ("literature_prior", "Baseline unlabelled synthetic-clip credence"),
    "vote_shift_pp": ("persuasion_calib", "Full-watch presidential vote shift e_0 (pp)"),
    "issue_shift_pp": ("literature_prior", "Full-watch policy/evaluative attitude shift (pp)"),
    "half_life_h": ("persuasion_calib", "Fast persuasion decay half-life (hours)"),
    "attention_feed": ("persuasion_calib", "Passive scroll-past feed attention fraction a_attn"),
    "conc_national": ("assumption", "National Gamma exposure dispersion c_3"),
    "conc_pocket": ("assumption", "Targeted single-topic pocket dispersion c_2"),
    "persist_vote": ("persuasion_calib", "Slow-fading associative share for overt ads"),
    "persist_ambient": ("assumption", "Slow-fading associative share for ambient clips"),
    "topic_slot_cap_day": ("assumption", "Daily per-user socio-political feed-slot cap"),
    "persist_issue": ("literature_prior", "Slow-fading share for policy/datacenter issues"),
    "slow_days": ("persuasion_calib", "Half-life of slow associative memory stock (days)"),
    "sat_vote_pp": ("assumption", "Individual vote-probability saturation ceiling (pp)"),
    "sat_issue_pp": ("assumption", "Individual issue-attitude saturation ceiling (pp)"),
    "pocket_enrichment": ("assumption", "Single-topic burner niche routing enrichment"),
    "pocket_turnout": ("assumption", "Validated turnout rate of 18M swing-state feed pocket"),
    "nonpocket_social_share": ("assumption", "Share of non-pocket swing voters on general social platforms"),
    "fj_peer_weight": ("assumption", "Friedkin-Johnsen peer reinforcement weight"),
    "cynicism_floor": ("scenario_assumption", "Post-truth System-1 affective trust floor tau_inf"),
    "cynicism_rate": ("scenario_assumption", "Epistemic cynicism adaptation rate"),
    "comp_cancel_max": ("persuasion_calib", "Chong-Druckman max rival counter-framing cancellation"),
    "salience_crit": ("assumption", "Per-capita daily salience triggering 50% rival pushback"),
    "cib_rate_cold": ("assumption", "Daily upload rate where cold botnets hit CIB hash throttling"),
    "cib_rate_warm": ("assumption", "Daily upload rate where warmed burners hit CIB throttling"),
    "bounty_cpm": ("literature_prior", "Dark-clipping bounty payout ($ per 1,000 views)"),
}


def draw_hyper(rng: np.random.Generator) -> dict:
    """Sample one complete vector from wide priors before empirical likelihood updating."""
    p_bel = POOLED["believe_unlabelled"]
    p_iss = POOLED["issue_video_shift_pp"]
    p_damp = POOLED["correction_reshare_damp"]
    p_lab = POOLED["label_belief_reduction"]
    p_cb = POOLED["comment_bandwagon_cohen_d"]

    iss_log_sd = float(np.sqrt(np.log(1.0 + (p_iss["pred_sd"] / p_iss["mean"]) ** 2)))
    iss_med = p_iss["mean"] / np.sqrt(1.0 + (p_iss["pred_sd"] / p_iss["mean"]) ** 2)

    persist_v = logu(rng, 0.003, 0.080)
    ambient_mult = float(rng.uniform(1.15, 2.10))

    return dict(
        # Block 1a: Cascade & recommender priors (wide; updated by TokStats/TubeStats anchors)
        R_med=logu(rng, 0.04, 0.28),
        R_sig=float(rng.uniform(0.75, 1.35)),
        seed_med=logu(rng, 28.0, 260.0),
        seed_sig=float(rng.uniform(1.20, 2.10)),
        f_med=logu(rng, 5e-6, 4e-4),
        f_sig=float(rng.uniform(1.05, 1.95)),
        k_disp=logu(rng, 0.03, 0.45),
        leak=logu(rng, 0.006, 0.08),
        tempo=logu(rng, 0.05, 0.35),
        theta_cop=float(rng.uniform(0.35, 1.25)),
        repeat_views=float(rng.uniform(1.18, 1.48)),

        # Block 1b: Wide account warm-up priors (updated by Spamouflage, IRA IG, & Maldita likelihoods)
        omega_cold=float(rng.uniform(0.02, 0.35)),
        omega_covert=float(rng.uniform(0.25, 1.25)),
        omega_warm=float(rng.uniform(0.85, 3.80)),

        # Fact-checking / Community Notes
        theta_med=logu(rng, 1.5e4, 2.5e5),
        lag_med=float(rng.uniform(*POOLED["correction_delay_hours_range"])),
        cmax=float(rng.uniform(0.35, 0.80)),
        tau_corr_spread=logu(rng, 0.5, 3.5),
        p_never_overt=float(rng.uniform(0.45, 0.85)),
        p_never_ambient=float(rng.uniform(0.95, 0.997)),
        damp=float(np.clip(rng.normal(p_damp["mean"], p_damp["sd"]), 0.20, 0.80)),
        label_cut=float(np.clip(rng.normal(p_lab["mean"], p_lab["sd"]), 0.10, 0.55)),

        # Block 2: Wide diffusion priors (a_2026, kappa_base, i2v_factor, unwarned_ratio, c_halving_yr
        # are updated by 2024.5-2026.7 human detection & price data; kappa_rsi is a scenario parameter)
        a_2026=float(rng.uniform(0.35, 1.45)),
        kappa_base=float(rng.uniform(0.08, 0.85)),
        kappa_rsi=float(rng.uniform(0.55, 1.10)),
        t_rsi_onset=float(rng.uniform(2026.45, 2027.05)),
        i2v_factor=float(rng.uniform(0.25, 1.00)),
        eta_best_of_m=float(rng.uniform(0.18, 0.30)),
        M_2026=float(rng.uniform(2.0, 4.5)),
        M_double_yr=float(rng.uniform(0.60, 1.15)),
        M_max=64.0,
        unwarned_ratio=float(rng.uniform(0.05, 0.65)),
        label_2026=float(rng.uniform(0.22, 0.42)),
        c_2025_sec=0.75,
        c_floor_sec=float(rng.uniform(0.0015, 0.005)),
        c_halving_yr=float(rng.uniform(0.20, 1.30)),

        # Comment-bot swarms
        beta_loop_lift=float(rng.uniform(0.22, 0.52)),
        gamma_bandwagon=float(np.clip(rng.normal(1.25 * p_cb["mean"], 0.09), 0.18, 0.62)),
        gamma_reactance=float(rng.uniform(0.18, 0.42)),
        parasitic_views_per_comment=logu(rng, 25.0, 140.0),

        # Block 3: Wide persuasion, passive feed attention, & decay priors
        # (updated by Coppock/Hewitt, Aggarwal 2023 in-feed RCT, Gerber 2011, Hill 2013, Chong-Druckman)
        believe=beta_mom(rng, p_bel["mean"], p_bel["pred_sd"]),
        vote_shift_pp=logu(rng, 0.25, 2.50),
        issue_shift_pp=float(np.clip(np.exp(rng.normal(np.log(iss_med), iss_log_sd)), 2.2, 12.5)),
        half_life_h=24.0 * logu(rng, 0.80, 16.0),
        attention_feed=logu(rng, 0.05, 0.85),
        conc_national=logu(rng, 0.04, 0.55),
        conc_pocket=logu(rng, 0.22, 0.90),
        persist_vote=persist_v,
        persist_ambient=min(persist_v * ambient_mult, 0.09),
        topic_slot_cap_day=float(rng.uniform(1.4, 3.6)),
        persist_issue=float(rng.uniform(0.16, 0.48)),
        slow_days=logu(rng, 40.0, 800.0),
        sat_vote_pp=float(rng.uniform(5.5, 13.5)),
        sat_issue_pp=float(rng.uniform(18.0, 38.0)),
        pocket_enrichment=float(rng.uniform(4.2, 9.5)),
        pocket_turnout=float(rng.uniform(0.58, 0.72)),
        nonpocket_social_share=float(rng.uniform(0.58, 0.76)),
        fj_peer_weight=float(rng.uniform(0.12, 0.28)),
        cynicism_floor=float(rng.uniform(0.42, 0.75)),
        cynicism_rate=float(rng.uniform(0.25, 0.70)),

        # Competitive counter-mobilization & CIB suppression
        comp_cancel_max=float(rng.uniform(0.30, 0.95)),
        salience_crit=logu(rng, 0.18, 0.75),
        cib_rate_cold=logu(rng, 3e3, 1.5e4),
        cib_rate_warm=logu(rng, 6e4, 3.2e5),
        bounty_cpm=float(rng.uniform(0.95, 2.45)),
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
    comment_pods: bool = True,
    clone_bots: bool = False,
    contested: bool = True,
    outcome_kind: str = "vote",      # "vote", "rsi_pro", or "datacenter_stop"
    hardware_c2pa: bool = False,
    c2pa_coverage: float = 0.92,
    pod_graph_ban: bool = False,
    graph_suppression: float = 0.82,
    rsi_enabled: bool = True,
) -> dict[str, np.ndarray]:
    """Integrate daily 3-stratum US opinion dynamics and compute both in-pocket
    shifts (`shifts_pp`) and diluted 7-state battleground ballot shifts (`statewide_bg_shift_pp`).
    """
    n_steps = len(years)
    dt_days = float((years[1] - years[0]) * 365.25) if n_steps > 1 else 1.0
    r_series = np.broadcast_to(np.asarray(clips_per_day, dtype=float), (n_steps,)).copy()

    omega = {
        "cold_bot": hp["omega_cold"],
        "covert_state": hp["omega_covert"],
        "organic": 1.0,
        "warmed_bounty": hp["omega_warm"],
    }[regime]
    regime_reach_mult = (omega ** 1.65) if regime == "cold_bot" else (omega ** 1.18)
    supp = float(np.clip(graph_suppression, 0.0, 0.99)) if pod_graph_ban else 0.0
    if supp > 0.0 and regime in ("cold_bot", "covert_state", "warmed_bounty"):
        regime_reach_mult *= (1.0 - supp)

    r_cib = hp["cib_rate_warm"] if regime == "warmed_bounty" else hp["cib_rate_cold"]
    cib_mult = (1.0 + r_series / r_cib) ** (-0.55)
    ai_hook = 1.0 + 0.32 * np.clip((years - 2026.0) / 3.0, 0.0, 1.2)

    pod_intensity = (1.2 * (1.0 - supp)) if comment_pods else 0.0
    loop_mult = 1.0 + hp["beta_loop_lift"] * (pod_intensity / (1.0 + pod_intensity))

    pop_shares = STRATA_N / PEOPLE_US
    if target_pocket in (0, 1):
        enrich = hp["pocket_enrichment"] if regime == "warmed_bounty" else min(2.2, hp["pocket_enrichment"] * 0.4)
        weights = pop_shares.copy()
        weights[target_pocket] *= enrich
        adj = 1 - target_pocket
        weights[adj] *= (1.0 + 0.25 * (enrich - 1.0))
        route = weights / weights.sum()
    else:
        route = pop_shares.copy()

    curated = regime != "cold_bot"
    j_feed = human_discrimination(years, hp, warned=False, curated=curated, rsi_enabled=rsi_enabled)
    lab_rate = platform_auto_label_rate(
        years, hp, stripped_metadata=(regime != "organic"),
        hardware_c2pa_mandate=hardware_c2pa, c2pa_coverage=c2pa_coverage,
        rsi_enabled=rsi_enabled,
    )

    spot_weight = 0.85 if modality == "overt" else 0.45
    lab_weight = 0.65 if modality == "overt" else (0.75 if hardware_c2pa else hp["label_cut"] * 0.55)
    credibility_t = np.clip((1.0 - spot_weight * j_feed) * (1.0 - lab_weight * lab_rate), 0.03, 1.0)

    ambient_ai_flood = np.clip((years - 2026.4) / 2.2, 0.0, 2.5)
    trust_t = hp["cynicism_floor"] + (1.0 - hp["cynicism_floor"]) * np.exp(-hp["cynicism_rate"] * ambient_ai_flood)

    if comment_pods and pod_intensity > 0:
        if clone_bots:
            norm_mult = max(1.0 - hp["gamma_reactance"], 0.45)
        else:
            norm_mult = 1.0 + hp["gamma_bandwagon"] * (pod_intensity / (1.0 + pod_intensity))
    else:
        norm_mult = 1.0

    if outcome_kind == "vote":
        e0 = hp["vote_shift_pp"]
        rho = hp["persist_ambient"] if modality == "ambient" else hp["persist_vote"]
        m_strata = np.array([hp["sat_vote_pp"] * 0.85, hp["sat_vote_pp"] * 1.15, hp["sat_vote_pp"]])
    elif outcome_kind == "rsi_pro":
        e0 = hp["issue_shift_pp"] * 0.78
        rho = hp["persist_issue"]
        m_strata = np.array([min(hp["sat_issue_pp"] * 0.9, 34.0), hp["sat_issue_pp"], hp["sat_issue_pp"]])
    elif outcome_kind == "datacenter_stop":
        e0 = hp["issue_shift_pp"] * 1.18
        rho = min(hp["persist_issue"] * 1.10, 0.60)
        m_strata = np.array([18.0, 26.0, 26.0])
    else:
        raise ValueError(outcome_kind)

    conc_strata = np.array([
        hp["conc_pocket"],
        hp["conc_pocket"] if target_pocket == 1 else hp["conc_national"],
        hp["conc_national"],
    ])

    h_fast_d = hp["half_life_h"] / 24.0
    h_slow_d = hp["slow_days"]
    q_fast = 0.5 ** (dt_days / h_fast_d)
    q_slow = 0.5 ** (dt_days / h_slow_d)
    int_fast = dt_days if dt_days <= 1.05 else h_fast_d / np.log(2.0) * (1.0 - q_fast)
    int_slow = dt_days if dt_days <= 1.05 else h_slow_d / np.log(2.0) * (1.0 - q_slow)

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

        unc_us_raw = r_day * base_mean_unc_us * regime_reach_mult * cib_mult[idx] * ai_hook[idx] * loop_mult
        if comment_pods and pod_intensity > 0 and not clone_bots and r_day > 0:
            comments_day = r_day * 10.0 * (1.0 - supp)
            para_exposures = 0.35 * comments_day * hp["parasitic_views_per_comment"] * cib_mult[idx]
        else:
            para_exposures = 0.0

        raw_per_capita = ((unc_us_raw + para_exposures) * route) / STRATA_N
        slot_caps = hp.get("topic_slot_cap_day", 2.4) * np.array([1.75, 1.0, 0.75])
        per_capita_strata = raw_per_capita / (1.0 + raw_per_capita / slot_caps)
        realized_exposures = float((per_capita_strata * STRATA_N).sum())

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
        L_coupled = np.linalg.solve(np.eye(3) - lam_fj * W, (1.0 - 0.55 * lam_fj) * L_direct)

        for p in range(3):
            shifts[idx, p] = float(gamma_saturation(L_coupled[p], m_strata[p], conc_strata[p]))

        raw_views_day = realized_exposures * hp["repeat_views"]
        daily_views_total[idx] = raw_views_day

        gen_c = r_day * float(clip_gen_cost(t, hp))
        acct_c = r_day * (0.45 if regime == "warmed_bounty" else 0.12)
        bounty_c = (raw_views_day / 1000.0) * hp["bounty_cpm"] * 0.65 if regime == "warmed_bounty" else 0.0
        comm_c = (r_day * 10.0 * 0.0025) if comment_pods else 0.0
        daily_cost_usd[idx] = gen_c + acct_c + bounty_c + comm_c

    return dict(
        years=years,
        shifts_pp=shifts,                                      # [T, 3]: Elite (2.5M), Pocket (18M), Mass (229.5M)
        statewide_bg_shift_pp=battleground_statewide_shift(shifts, hp),  # [T] across 31.94M battleground ballots
        national_shift_pp=(shifts @ STRATA_N) / PEOPLE_US,
        daily_views=daily_views_total,
        daily_cost_usd=daily_cost_usd,
        counter_cancel=counter_cancel_frac,
        j_feed=j_feed,
        label_rate=lab_rate,
    )
