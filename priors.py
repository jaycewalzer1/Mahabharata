"""Every number the simulator assumes, with where it comes from.

PUBLIC  = published figure, quoted from memory or a search on 2026-12-06
STUDY   = pooled from the studies in data/ by meta.py, or one named study
ASSUMED = my guess; wide on purpose; replace with fitted values when there is data
"""
import json
from pathlib import Path

import numpy as np

PLATFORMS = ["facebook", "youtube", "instagram", "whatsapp", "tiktok", "wechat", "telegram", "snapchat", "x", "reddit"]
# PUBLIC, rough: monthly users
POOLS = np.array([3.07, 2.5, 3.0, 3.0, 1.6, 1.4, 1.0, 0.9, 0.55, 0.4]) * 1e9
PEOPLE = 5.2e9  # distinct social-media users
POOLS_US = np.array([195, 240, 170, 100, 150, 4, 15, 105, 100, 100]) * 1e6
PEOPLE_US = 250e6
MARKETS = {"world": (POOLS, PEOPLE), "us": (POOLS_US, PEOPLE_US)}

KIND = ["graph", "rec", "rec", "msg", "rec", "msg", "msg", "rec", "feed", "feed"]
# ASSUMED: share of fake political videos first posted on each platform
ORIGIN_P = np.array([0.15, 0.10, 0.15, 0.05, 0.25, 0.03, 0.05, 0.02, 0.15, 0.05])
HACK_PLATFORMS = [0, 1, 2, 4, 8]  # where a hijacked outlet posts: facebook, youtube, instagram, tiktok, x
# ASSUMED: how long after seeing a video its onward exposures arrive.
# Mixture of exponentials (hours) standing in for a heavy-tailed response time.
TAUS = np.array([2.0, 12.0, 72.0, 336.0])
KERNEL = {
    "rec": [0.40, 0.35, 0.20, 0.05],
    "feed": [0.65, 0.25, 0.09, 0.01],
    "graph": [0.35, 0.40, 0.20, 0.05],
    "msg": [0.30, 0.40, 0.25, 0.05],
}
KERN_W = np.array([KERNEL[kind] for kind in KIND])

# importance-sampling shift, in standard deviations, for R, seed and pool size
SHIFT = np.array([2.0, 1.0, 2.0])

# STUDY values. meta.py rewrites data/pooled.json from the collected studies; these
# fallbacks are single-study values.
POOLED = {
    "believe": [0.42, 0.11],        # mean, sd. Share who take an unlabelled deepfake as real
    "shift_pp": [0.7, 0.5],         # median, log-sd. Vote-choice shift from one full viewing, right after
    "half_life_days": [4.0, 0.6],   # median, log-sd. Fading of that shift
    "damp": [0.46, 0.08],           # mean, sd. Cut in resharing once a correction is attached
}
_pooled = Path(__file__).with_name("data") / "pooled.json"
if _pooled.exists():
    POOLED.update(json.loads(_pooled.read_text()))

# Share of ordinary videos passing a reach level within 30 days: (level, low, high).
# A draw of the unknowns is kept only if the simulated share falls inside every band.
# Bands run from the TikTok random sample (TokStats, Feb 2026) to the YouTube one (TubeStats, 2024).
ANCHORS = [(1e4, 0.01, 0.045), (1e6, 2e-4, 1.5e-3)]
# Share of 30-day reach that has arrived by a horizon, for videos passing 100k: (hours, low, high).
# X: 75% of retweets within a day (Kwak et al. 2010). YouTube: 64% of first-week views on day one
# for popular channels (Pew 2019).
TIMING = [(24, 0.3, 0.9), (168, 0.7, 1.0)]


def logu(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def beta(rng, mean, sd):
    nu = mean * (1 - mean) / sd**2 - 1
    return float(rng.beta(mean * nu, (1 - mean) * nu))


def draw_hyper(rng):
    """One draw of the population-level unknowns."""
    return dict(
        # ASSUMED: spread. R = onward exposures per viewer, lognormal across videos
        R_med=logu(rng, 0.03, 0.3), R_sig=rng.uniform(0.7, 1.4),
        # ASSUMED: expected first-wave audience of the poster, lognormal
        seed_med=logu(rng, 20, 300), seed_sig=rng.uniform(1.2, 2.2),
        # ASSUMED: share of each platform that could ever be shown this video, lognormal
        f_med=logu(rng, 3e-6, 5e-4), f_sig=rng.uniform(1.0, 2.0),
        # ASSUMED: k = dispersion of onward reach (small = a few viewers do most of the spreading)
        k=logu(rng, 0.02, 0.5),
        # ASSUMED: share of onward exposures that land on a different platform
        leak=logu(rng, 0.005, 0.1),
        # ASSUMED: multiplier on every response time in TAUS (small = everything happens sooner)
        tempo=logu(rng, 0.02, 0.3),
        # ASSUMED: reach at which a video gets noticed
        theta_med=logu(rng, 1e4, 3e5),
        # STUDY: median hours from posting to a correction being shown; five Community Notes
        # studies give 14 to 23 (out/meta.md)
        lag_med=logu(rng, 14, 23),
        # ASSUMED: share of later viewers a correction reaches, how fast, share never corrected
        # (one report found a note on only 10% of high-engagement false posts)
        cmax=rng.uniform(0.2, 0.8), tau_spread=logu(rng, 6, 48), p_never=rng.uniform(0.5, 0.95),
        # STUDY: cut in onward sharing among viewers who see the correction
        damp=float(np.clip(rng.normal(*POOLED["damp"]), 0.05, 0.9)),
        # STUDY: share of uncorrected viewers who take the video as real
        believe=beta(rng, *POOLED["believe"]),
        # STUDY: net shift in vote choice per uncorrected viewer, percentage points
        shift_pp=float(np.exp(rng.normal(np.log(POOLED["shift_pp"][0]), POOLED["shift_pp"][1]))),
        # STUDY: half-life of that shift, hours
        half_life=24 * float(np.exp(rng.normal(np.log(POOLED["half_life_days"][0]), POOLED["half_life_days"][1]))),
        # ASSUMED: what a counted view in a feed is worth next to the forced, full viewing of a
        # representative sample that the studies measure. Covers scroll-past views and exposure
        # landing on people who already agree. Scales both believing and shifting.
        attention=logu(rng, 0.05, 1.0),
        # STUDY, loosely: how unevenly exposure falls across people (gamma shape). 0.02 is the IRA
        # on Twitter, where 1% of users got 70% of exposures (Eady et al. 2023); 1 is fairly even
        conc=logu(rng, 0.02, 1.0),
        # STUDY, loosely: share of each nudge that fades slowly instead of in days. 5 to 10% of
        # a TV ad's effect survives six weeks (Hill et al. 2013)
        persist=logu(rng, 0.005, 0.1),
        # ASSUMED: half-life of that slow share, days. A month of cross-cutting TV had receded
        # two months later (Broockman & Kalla); nothing measures a single nudge past that
        slow_days=logu(rng, 30, 1500),
        # STUDY, loosely: the most one person's vote probability moves under heavy one-sided
        # exposure (pp). 7 to 11 for a free newspaper subscription (Gerber, Karlan & Bergan 2009),
        # about 10 for heavy Mediaset viewers (Durante, Pinotti & Tesei 2019)
        sat_pp=rng.uniform(5, 15),
        # AI-account swarm. STUDY, loosely: real people it puts in a clip's first wave. The IRA's
        # Facebook pages reached about 360 people directly per post; Spamouflage-type networks
        # reached close to none. ASSUMED: its lift to R from fake engagement
        swarm_med=logu(rng, 10, 2000), swarm_R=rng.uniform(1.0, 1.5),
        # Hijacked outlet. STUDY: hours to correction; AP, SEC, PAP and Qatar were denied in 10
        # to 45 minutes. ASSUMED: its audience on the platform (AP had 2M followers), share who
        # see the post before it comes down, lift to R and to belief from a trusted source,
        # how far and how fast the correction reaches
        hack_lag=logu(rng, 0.15, 1.0),
        hack_aud_med=logu(rng, 1e6, 2e7), hack_seen=rng.uniform(0.01, 0.1), hack_R=rng.uniform(1.0, 3.0),
        hack_cmax=rng.uniform(0.5, 0.9), hack_tau=logu(rng, 0.5, 6), hack_believe=rng.uniform(0.5, 0.8),
    )


def draw_videos(hp, n, rng, market="world"):
    """n videos. Half come from a proposal shifted toward big cascades; w undoes the shift."""
    pools, people = MARKETS[market]
    z = rng.standard_normal((n, 3))
    z[rng.random(n) < 0.5] += SHIFT
    w = 1 / (0.5 + 0.5 * np.exp(z @ SHIFT - 0.5 * SHIFT @ SHIFT))
    f = np.minimum(1.0, hp["f_med"] * np.exp(hp["f_sig"] * z[:, 2]))
    # the pool is a number of people, fitted on worldwide view counts; a market only caps it
    cap = np.maximum(np.minimum(POOLS * f[:, None], pools), 1.0)
    return dict(
        w=w,
        R=hp["R_med"] * np.exp(hp["R_sig"] * z[:, 0]),
        seed=hp["seed_med"] * np.exp(hp["seed_sig"] * z[:, 1]),
        origin=rng.choice(len(pools), n, p=ORIGIN_P),
        cap=cap,
        people=np.maximum(np.minimum(PEOPLE * f, people), cap.max(axis=1)),
        theta=hp["theta_med"] * np.exp(rng.standard_normal(n)),
        # log-sd 1.25: quartiles of 12, 23 and 47 h imply 1.0, a mean of 61 h on a median of 18 h implies 1.6
        lag=hp["lag_med"] * np.exp(1.25 * rng.standard_normal(n)),
        cmax=np.where(rng.random(n) < hp["p_never"], 0.0, hp["cmax"]),
        swarm=hp["swarm_med"] * np.exp(rng.standard_normal(n)),
    )


def draw_hacked(hp, n, rng, market="us"):
    """n posts from a hijacked outlet: a large trusted first wave, corrected fast."""
    pools, people = MARKETS[market]
    origin = rng.choice(HACK_PLATFORMS, n)
    audience = np.minimum(hp["hack_aud_med"] * np.exp(rng.standard_normal(n)), 0.5 * pools[origin])
    f = np.minimum(1.0, np.maximum(hp["f_med"] * np.exp(hp["f_sig"] * rng.standard_normal(n)), 5 * audience / POOLS[origin]))
    cap = np.maximum(np.minimum(POOLS * f[:, None], pools), 1.0)
    seed = np.zeros((n, len(pools)))
    seed[np.arange(n), origin] = audience * hp["hack_seen"]
    return dict(
        R=hp["hack_R"] * hp["R_med"] * np.exp(hp["R_sig"] * rng.standard_normal(n)),
        seed=seed,
        cap=cap,
        people=np.maximum(np.minimum(PEOPLE * f, people), cap.max(axis=1)),
        theta=np.zeros(n),
        lag=hp["hack_lag"] * np.exp(0.5 * rng.standard_normal(n)),
        cmax=np.full(n, hp["hack_cmax"]),
    )


def first_wave(v, swarm=False):
    """[n, K] expected first-wave audience: the poster's, plus the swarm's across platforms."""
    seed = np.zeros(v["cap"].shape)
    seed[np.arange(len(seed)), v["origin"]] = v["seed"]
    return seed + v["swarm"][:, None] * ORIGIN_P if swarm else seed


def mixing(leak, pools=POOLS):
    """Row j: where an onward exposure from platform j lands."""
    return (1 - leak) * np.eye(len(pools)) + leak * pools / pools.sum()


def too_small(R, seed, floor=1e4):
    """Videos whose expected reach is at least 5x below the smallest threshold; not simulated."""
    return (R <= 0.8) & (5 * seed / (1 - np.minimum(R, 0.8)) < floor)
