# Mahabharata

Unwarned human detection of VLM-curated keyframe-I2V video in social feeds already sits near coin-flip (`J < 2 pp` crossed in **2026 Q2**, `90% CI: 2025 Q1 – 2027 Q3` even with zero RSI acceleration). Multi-replay forensic human study (`up to 10 replays`) crosses `< 2 pp` in **2027 Q3** (`2027.68`, `90% CI: 2027 Q1 – 2028 Q2`) under the RSI-accelerated post-training scenario, versus **2029 Q1** (`2029.02`, `2028 Q1 – 2030 Q4`) under pure 2024–2026 DiT extrapolation ($\kappa_{\mathrm{RSI}} = 0$). Cold state botnets (*Spamouflage* / 2016 IRA style) move statewide vote share by `< 0.02 pp`, and brute-force national conversion to raw pro-RSI (`16% → 50%`) fails (`0%` probability, stalling at `23.7%`). A 2028 PRC campaign laundered through **pre-warmed dark-clipping burners** (`45k` peak clips/day, `~$124M`), **un-fact-checkable ambient clips**, and **first-10-minute VLM comment-bot pods** shifts the `18.0M` 7-state short-form feed pocket by **`+1.22 pp`** (`+0.54 to +2.71 pp`), which dilutes across all **`31.94M` certified battleground voters** to **`+0.68 pp` statewide** (`+0.28 to +1.45 pp`)—clearing a 2020-scale Electoral College margin (`0.32 pp`) in **`93.6%`** of posterior runs and a 2024-scale PA/MI/WI margin (`0.86 pp`) in **`33.7%`**. On AI governance, the same engine shifts the `2.5M` AI/founder/policy pocket **`+15.9 pp`** or pushes local AI-datacenter opposition from `65%` to **`82.0%`** (`91.6%` probability of a `>75%` local permitting-veto supermajority). Combining **hardware C2PA capture provenance** with **behavioral pod-graph suppression** cuts the 2028 statewide battleground shift from `+0.68 pp` down to **`+0.095 pp`**.

![Mahabharata System Simulation](figs/mahabharata.gif)

*Posterior trajectories (`249` calibrated draws across `583` empirical estimates from `261` primary sources in `data/*.jsonl`): `18M`-pocket shifts dilute by `~2x` across `31.94M` battleground ballots, reliably clearing 2020-scale margins (`94%`) while putting 2024-scale margins at `1-in-3` odds.*

![Diffusion Clock and 2028 Dose Frontier](figs/fig1_diffusion_and_frontier.png)

*Left: 2024–2026 longitudinal DiT fit (`M = 1` T2V) versus curated keyframe-I2V trajectories with and without post-2026 RSI acceleration. Right: Diluted `31.94M`-voter statewide battleground shift versus undiluted `18M` feed-pocket shift across upload scales; without VLM comment-bot swarms, median statewide shift never reaches `0.86 pp` even at `250k` clips/day.*

![Governance Asymmetry and Empirical Calibration](figs/fig2_governance_and_calibration.png)

*Left: Downhill local AI-datacenter opposition (`65% → 82%`) and `2.5M` elite-pocket drift (`+15.9 pp`) dominate uphill mass pro-RSI conversion. Right: Zero-tolerance out-of-sample validation across `16` strictly held-out benchmarks (`6/16` point estimates inside the `50%` IQR; `15/16` inside the `90%` CI).*

---

## Math

### 1. Perceptual Diffusion Clock (Empirical DiT Baseline vs. RSI Scenario)

Single-shot T2V artifact intensity $a_{\mathrm{raw}}(t)$ decays at empirical 2024–2026 DiT rate $\kappa_0$ plus optional post-2026 VLM-critic acceleration $\kappa_{\mathrm{RSI}}$ (`0` in the data-only baseline), while keyframe conditioning ($\xi_{\mathrm{I2V}}$) and VLM rejection sampling over $M(t)$ candidates reduce artifacts to $a_{\mathrm{cur}}(t)$:

$$
a_{\mathrm{raw}}(t) = a_{2026}\exp\left[-\kappa_0(t - 2026) - \kappa_{\mathrm{RSI}}\Delta\left(\mathrm{softplus}\left(\frac{t - t_{\mathrm{RSI}}}{\Delta}\right) - \mathrm{softplus}\left(\frac{2026 - t_{\mathrm{RSI}}}{\Delta}\right)\right)\right]
$$

$$
a_{\mathrm{cur}}(t) = \xi_{\mathrm{I2V}} a_{\mathrm{raw}}(t) M(t)^{-\eta}, \qquad J_\psi(t) = 2\Phi\left(\frac{\psi a_{\mathrm{cur}}(t)}{2}\right) - 1
$$

where $\psi = 1$ under warned multi-replay forensic study and $\psi = \nu_{\mathrm{feed}}$ under unwarned single-pass feed scroll.

### 2. Multi-Platform Recommender Cascade & Clayton-Copula Overlap

Across platforms $k \in \{1,\dots,6\}$ and delay kernels $j \in \{1,\dots,4\}$ ($\rho_j = e^{-\Delta t / \tau_j}$), pending impressions $a_{v,k,j}$ release through cross-platform mixing $M$, finite topic-pool depletion $C_{v,k}$, freshness decay $\tau_{\mathrm{fresh},k}$, and Gamma-dispersed onward branching ($k_d$):

$$
I_{v,k}(t) = \sum_{m=1}^6 \sum_{j=1}^4 a_{v,m,j}(t)(1 - \rho_j)M_{mk}, \qquad \Delta E_{v,k}(t) \sim \mathrm{Poisson}\left((C_{v,k} - E_{v,k})\left(1 - e^{-I_{v,k}/C_{v,k}}\right)\right)
$$

$$
\Delta a_{v,k,j}(t) = w_{k,j} \mathrm{Gamma}\left(\Delta E_{v,k} k_d, \frac{R_v(1 - \delta c_v(t))e^{-\max(t - 18, 0)/\tau_{\mathrm{fresh},k}}}{k_d}\right)
$$

Distinct people across correlated platforms follow a Clayton survival copula ($\theta_{\mathrm{cop}} \gt 0$):

$$
U(\mathbf{E}) = P\left[1 - \left(\sum_{k=1}^6 \left(1 - \frac{E_k}{P}\right)^{-\theta_{\mathrm{cop}}} - 5\right)^{-1/\theta_{\mathrm{cop}}}\right]
$$

### 3. Warmed Burners, Comment-Pod Loop Lift, & Feed-Slot Conservation

Account warm-up trust $\omega_g$, first-10-minute VLM comment-pod loop completion $b_{\mathrm{pod}}$, AI hook selection $\Lambda_{\mathrm{AI}}(t)$, and CIB duplicate suppression $D_{\mathrm{CIB}}(r) = (1 + r/r_{\mathrm{CIB},g})^{-\zeta}$ scale reach; parasitic comment hijacking adds exposures on organic viral threads. Daily per-capita exposures in US social-media stratum $p \in \{1, 2, 3\}$ (`2.5M` Elite, `18.0M` Battleground Feed Pocket, `229.5M` General Social Mass) obey a Michaelis–Menten feed-slot cap $\bar{s}_p$:

$$
R_v = R_{0,v} \omega_g^{\alpha}\left(1 + \beta_{\mathrm{loop}}\frac{b_{\mathrm{pod}}}{1 + b_{\mathrm{pod}}}\right)\Lambda_{\mathrm{AI}}(t) D_{\mathrm{CIB}}(r), \qquad x_p(t) = \frac{x^{\mathrm{raw}}_p(t)}{1 + x^{\mathrm{raw}}_p(t)/\bar{s}_p}
$$

### 4. Persuasion, Post-Truth Cynicism, & Salience Counter-Framing

Effective shift per exposure combines presidential full-ad shift $e_0$, passive scroll-past feed attention $a_{\mathrm{attn}}$, spotting and labeling discounts ($\phi_s, \phi_\ell$), VLM comment bandwagon lift $\gamma_{\mathrm{bw}}$, post-truth cynicism $\tau_{\mathrm{trust}}(t) = \tau_\infty + (1 - \tau_\infty)e^{-\lambda_c \Sigma_{\mathrm{AI}}(t)}$, and Chong–Druckman rival counter-framing $\chi_p(t)$:

$$
e_{\mathrm{eff}}(t) = e_0 a_{\mathrm{attn}}\left(1 - \phi_s J_{\mathrm{feed}}(t)\right)\left(1 - \phi_\ell \ell_{\mathrm{plat}}(t)\right)\tau_{\mathrm{trust}}(t)\left(1 + \gamma_{\mathrm{bw}}\frac{b_{\mathrm{pod}}}{1 + b_{\mathrm{pod}}}\right)
$$

$$
\chi_p(t) = \chi_0(t) + \left(1 - \chi_0(t)\right)\chi_{\max}\psi_{\mathrm{stealth}}\frac{\mathcal{S}_p(t)^{\nu}}{\mathcal{S}_{\mathrm{crit}}^{\nu} + \mathcal{S}_p(t)^{\nu}}, \qquad x^{\mathrm{net}}_p(t) = x_p(t)\left(1 - \chi_p(t)\right)
$$

### 5. Dual-Timescale Decay, Friedkin–Johnsen Coupling, & Statewide Ballot Dilution

Fast persuasion stock $F_p$ (half-life $h$) and slow associative memory $S_p$ (share $\rho$, half-life $H$) couple via Friedkin–Johnsen peer matrix $W$, saturate under Gamma dispersion $c_p$ at ceiling $m_p$, and dilute across all $V_{\mathrm{BG}} = 31{,}938{,}368$ certified 7-state battleground ballots via pocket turnout $\tau_{\mathrm{turn}}$ and non-pocket social reach $\psi_{\mathrm{soc}}$:

$$
F_p(t + \Delta t) = 2^{-\Delta t/h}F_p(t) + \kappa_f x^{\mathrm{net}}_p(t), \qquad S_p(t + \Delta t) = 2^{-\Delta t/H}S_p(t) + \kappa_s x^{\mathrm{net}}_p(t)
$$

$$
\tilde{\mathbf{L}}(t) = (I - \lambda_{\mathrm{FJ}} W)^{-1}(1 - 0.55\lambda_{\mathrm{FJ}}) e_{\mathrm{eff}}(t)\left[(1 - \rho)\mathbf{F}(t) + \rho\mathbf{S}(t)\right], \qquad \Delta y_p(t) = m_p\left[1 - \left(1 + \frac{\tilde{L}_p(t)}{c_p m_p}\right)^{-c_p}\right]
$$

$$
\Delta y_{\mathrm{BG}}(t) = \theta_{\mathrm{BG}}\Delta y_2(t) + \left(1 - \theta_{\mathrm{BG}}\right)\psi_{\mathrm{soc}}\Delta y_3(t), \qquad \theta_{\mathrm{BG}} = \frac{N_2 \tau_{\mathrm{turn}}}{V_{\mathrm{BG}}}
$$

---

## Worked Calculation (Representative Median Draw)

Plugging the central calibrated posterior draw (`thresholds.py` → `out/thresholds.json`) into Equations 1–5:

1. **Undetectability clock (RSI vs. No-RSI):** Longitudinal 2024–2026 calibration sets $a_{2026} = 0.612$ (`24.0 pp` warned raw T2V edge) and $\kappa_0 = 0.300\text{ yr}^{-1}$. At $t = 2026.24$, $a_{\mathrm{raw}} = 0.563$; keyframe I2V ($\xi_{\mathrm{I2V}} = 0.506$) and VLM filtering across $M = 6.44$ candidates ($6.44^{-0.216} = 0.669$) give $a_{\mathrm{cur}} = 0.190$. Under unwarned feed scrutiny ($\nu_{\mathrm{feed}} = 0.263$):

$$
J_{\mathrm{feed}}(2026.24) = 2\Phi\left(\frac{0.2634 \times 0.190}{2}\right) - 1 = 0.0200 \text{ (2.00 pp)}
$$

dropping to `0.18 pp` by `Nov 2028` (`0.58 pp` with $\kappa_{\mathrm{RSI}} = 0$). Warned 10-replay forensic study ($\psi = 1$) crosses `2.00 pp` at $t^* = 2027.89$ (**2027 Q4**) with RSI versus $t^* = 2029.08$ (**2029 Q1**) with $\kappa_{\mathrm{RSI}} = 0$.

2. **Daily pocket exposures (`Nov 2028` surge, $r = 44,393$ clips/day):** With US baseline reach `2,474` unique viewers/clip, warmed burner lift $2.725^{1.18} = 3.263$, CIB hash throttling $(1 + 44,393/91,137)^{-0.55} = 0.804$, AI hook lift `1.304`, and comment-pod loop lift `1.143`, raw US exposures hit `429.3M/day` plus `5.4M/day` parasitic comment views (`434.7M/day` total). Niche routing (`4.89x`) sends `27.30%` into the `18.0M` battleground pocket (`6.591` per user per day uncapped), which the daily feed-slot cap (`3.448` per day) throttles to:

$$
x_2 = \frac{6.591}{1 + 6.591 / 3.448} = 2.264 \text{ realized exposures/person/day}
$$

3. **Rival cancellation & effective persuasion per view:** General-election salience (`4.19` vs `0.461` critical) triggers `64.3%` Chong–Druckman counter-framing cancellation, leaving $x_{\mathrm{net}} = 2.264(1 - 0.643) = 0.807$ per day. Multiplying calibrated presidential full-ad shift ($e_0 = 0.748\text{ pp}$), passive feed attention ($a_{\mathrm{attn}} = 0.342$), credibility (`0.998`), post-truth cynicism (`0.838`), and VLM comment bandwagon lift (`1.237`) gives:

$$
e_{\mathrm{eff}} = 0.748 \times 0.342 \times 0.998 \times 0.838 \times 1.237 = 0.2648 \text{ pp/exposure}
$$

4. **In-pocket saturation & `31.94M`-voter statewide dilution:** Integrating fast decay ($h = 3.92\text{ d}$) + slow memory ($\rho = 0.0114$, $H = 54.7\text{ d}$) with Friedkin–Johnsen coupling yields **`+1.207 pp`** inside the `18.0M` targeted pocket and **`+0.592 pp`** in general social mass. With pocket turnout `66.8%` (`12.02M` ballots out of `31.94M` certified battleground ballots, $\theta_{\mathrm{BG}} = 0.3763$) and `70.7%` social reach among non-pocket voters:

$$
\Delta y_{\mathrm{BG}}(\text{Nov 2028}) = 0.3763(1.207) + (1 - 0.3763)(0.707)(0.592) = \mathbf{+0.715\text{ pp}}
$$

(`+0.713 pp` when $\kappa_{\mathrm{RSI}} = 0$; `+0.640 pp` national). Across `110.5B` realized views, total 2027–2028 spend is **`$123.7M`**.

---

## Critical Statewide Thresholds for Flipping the Result

![Critical Tipping Thresholds](figs/fig3_tipping_thresholds.png)

*Posterior median Nov 2028 diluted statewide battleground shift (`31.94M` voters) across single-parameter sweeps at a `45k` peak clips/day (`~$124M`) benchmark against the 2024 (`0.86 pp`) and 2020 (`0.32 pp`) Electoral College margins.*

| Variable / Operational Lever | Statewide `2020` Flip (`+0.32 pp`) | Statewide `2024` Flip (`+0.86 pp`) | Empirical Regime & Interpretation |
|---|---|---|---|
| **Peak upload rate & budget (50% odds)** | `6,300` clips/day (`$28.2M`) | `172,300` clips/day (`$252.6M`) | `45k`/day (`$124M`) gives `93.6%` (>2020) & `33.7%` (>2024) |
| **Peak upload rate & budget (80% odds)** | `15,900` clips/day (`$60.1M`) | Unreachable (`58.6%` max at `500k`/day) | Feed-slot caps & `31.94M` voter dilution bound ceiling |
| **VLM comment-bot swarms (tie-breaker)** | Cuts required clips `43%` (`10.9k → 6.2k`/day) | **Required** (`168k`/day vs unreachable on video-only) | Without VLM comment pods, median never reaches `0.86 pp` |
| **Account warm-up trust ($\omega_g$, at `45k`/day)** | Requires $\omega_g \ge 0.44$ | Median peaks at `0.77 pp` at $\omega_g = 3.2$ | *Spamouflage* `0.06–0.33` fails; warmed burners `1.1–3.7` flip 2020 |
| **Scroll-past feed attention ($a_{\mathrm{attn}}$, at `45k`/day)** | Requires $a_{\mathrm{attn}} \ge 10.9\%$ of full ad | Requires $a_{\mathrm{attn}} \ge 35.4\%$ of full ad | Calibrated posterior median is `25.1%` (`90% CI: 7.8%–63.0%`) |
| **Ambient slow persistence ($\rho$, at `45k`/day)** | Flips across prior range at `45k`/day | Requires $\rho \ge 0.042$ | Assumed median is `0.022` (`0.005–0.090`) |
| **Hardware C2PA provenance (defense, at `45k`/day)** | Stops `0.32 pp` flip at $\ge 78.4\%$ coverage | Median already `< 0.86 pp` (`33.7%` tail risk) | Unmandated today (`<15%` after metadata stripping) |
| **Burner/pod graph suppression (defense, at `45k`/day)** | Stops `0.32 pp` flip at $\ge 78.7\%$ suppression | Combined with C2PA cuts shift to **`+0.095 pp`** | Eliminates both `0.86 pp` and `0.32 pp` flip risk (`95th pct: 0.24 pp`) |

---

## Prior vs. Posterior Audit (Calibrated Parameters vs. Unidentified Assumptions)

Full 57-parameter audit is exported in `out/prior_vs_posterior.json`. Key headline drivers:

| Parameter | Prior Median (`90% CI`) | Posterior Median (`90% CI`) | 90%-Width Shrinkage | Epistemic Status |
|---|---|---|---|---|
| `c_halving_yr` (USD/sec price halving, yr) | `0.755` (`0.258 – 1.244`) | `0.322` (`0.268 – 0.402`) | **`86.4%`** | **Calibrated** (`2025–26` video API floor) |
| `a_2026` (2026.0 raw T2V $d'$) | `0.905` (`0.401 – 1.394`) | `0.642` (`0.539 – 0.744`) | **`79.3%`** | **Calibrated** (`2024–26` human T2V trials) |
| `vote_shift_pp` ($e_0$, full-ad vote shift, pp) | `0.816` (`0.281 – 2.243`) | `0.810` (`0.570 – 1.047`) | **`75.7%`** | **Calibrated** (Coppock '20, Hewitt '24 pres.) |
| `half_life_h` (fast decay half-life, h) | `86.1` (`22.5 – 329.8`) | `76.6` (`41.5 – 145.6`) | **`66.1%`** | **Calibrated** (Hill '13, Gerber '11) |
| `e_0 * a_attn` (in-feed shift/view, pp) | `0.165` (`0.028 – 0.947`) | `0.197` (`0.062 – 0.459`) | **`56.7%`** | **Calibrated** (Aggarwal '23 2M-voter feed RCT) |
| `kappa_base` ($\kappa_0$, DiT decay, $\text{yr}^{-1}$) | `0.472` (`0.123 – 0.811`) | `0.365` (`0.222 – 0.520`) | **`56.6%`** | **Calibrated** (`DF26/DSv2` '24 → '26 longitudinal) |
| `unwarned_ratio` ($\nu_{\mathrm{feed}}$) | `0.349` (`0.080 – 0.621`) | `0.231` (`0.116 – 0.381`) | **`51.1%`** | **Calibrated** (Groh '24, Appel '22, Dobber '21) |
| `comp_cancel_max` ($\chi_{\max}$) | `0.624` (`0.335 – 0.918`) | `0.755` (`0.590 – 0.898`) | **`47.2%`** | **Calibrated** (Chong–Druckman, Aggarwal '23) |
| `i2v_factor` ($\xi_{\mathrm{I2V}}$) | `0.627` (`0.288 – 0.962`) | `0.573` (`0.404 – 0.790`) | **`42.7%`** | **Calibrated** (Runway Gen-4.5 single-shot I2V) |
| `kappa_rsi` (post-2026 RSI accel., $\text{yr}^{-1}$) | `0.829` (`0.578 – 1.072`) | `0.806` (`0.573 – 1.070`) | `0%` | **Scenario Assumption** (compared vs $\kappa_{\mathrm{RSI}}=0$) |
| `cynicism_floor` ($\tau_\infty$, post-truth floor) | `0.586` (`0.438 – 0.733`) | `0.586` (`0.440 – 0.738`) | `0%` | **Assumption** (unobservable before `J < 2 pp`) |
| `pocket_turnout` ($\tau_{\mathrm{turn}}$) | `0.650` (`0.587 – 0.713`) | `0.645` (`0.589 – 0.712`) | `2.4%` | **Assumption** (youth/feed turnout prior) |
| `topic_slot_cap_day` ($\bar{s}_2$, slots/day) | `2.500` (`1.514 – 3.484`) | `2.563` (`1.530 – 3.473`) | `1.4%` | **Assumption** (recommender diversity cap) |

---

## Limitations

- **Unidentified post-2026 assumptions:** `38` of `56` structural parameters (including `kappa_rsi`, post-truth System-1 trust floor `tau_inf`, recommender slot cap `s_p`, CIB hash thresholds `r_CIB`, and ambient persistence multiplier) cannot be narrowed by pre-2027 data and remain explicit prior assumptions (`out/prior_vs_posterior.json`).
- **Ambient clip -> binary presidential vote link:** While `e_0 * a_attn` is calibrated to Aggarwal et al.'s (2023) `2M`-voter battleground Facebook/Instagram feed RCT and validated out-of-sample against Dobber et al.'s (2021) unwarned awkward-politician clip experiment (`5.17` vs `5.75` pts) and Broockman & Kalla's (2025) 4-week slant experiment (`0.14` vs `0.11 SD`), no large-scale field RCT has yet measured binary US presidential vote choice after months of unwarned synthetic street clips.
- **Strict out-of-sample coverage:** Under zero-tolerance point containment on `16` held-out benchmarks, `6/16` (`37.5%`) noisy point estimates fall inside the model's `50%` IQR and `15/16` (`93.8%`) fall inside the `90%` CI; the sole `90%` miss is 2016 IRA Facebook reach (`74.5M` median vs `126M` served via paid Page-like community building).
- **Attribution vs. platform telemetry:** Warmed clipping laundry denies *public* forensic attribution from pixels alone, but the model does not simulate intelligence-agency SIGINT/financial tracing, and coordinated comment-pod graphs remain detectable in internal platform telemetry (`>=79%` suppression stops a `0.32 pp` flip).
- **Offline shocks:** Debates, recessions, wars, and frontier AI incidents are excluded and can dwarf a `0.68 pp` feed-driven shift.

---

## Reproduce

```bash
uv sync
uv run python pool_data.py                             # pool 583 empirical records (261 sources) -> data/pooled_priors.json
uv run python checks.py                                # 10 exact closed-form analytical proofs vs simulator
uv run python calibrate.py --draws 1400 --workers 9    # Bayesian SIR+ABC posterior, prior-vs-posterior audit & scorecard
uv run python simulate.py                              # 2025-2031 statewide-diluted Monte Carlo trajectories & ablations
uv run python thresholds.py                            # worked median-draw arithmetic & statewide battleground flip thresholds
uv run python plots.py                                 # render Nature-style figs/*.png and figs/mahabharata.gif
```
