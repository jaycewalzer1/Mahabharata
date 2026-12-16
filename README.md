# Mahabharata

Unwarned human detection of VLM-curated AI video in social feeds falls below coin-flip (`J < 2 pp`) in **2027 Q2** (`90% CI: 2026 Q4 – 2027 Q3`), and unlimited-replay forensic human study crosses `< 2 pp` in **2028 Q1** (`2027 Q4 – 2028 Q3`). Cold state botnets (*Spamouflage* / 2016 IRA style) move US vote share by `< 0.02 pp`, and brute-force national conversion to raw pro-RSI (`16% → 50%`) fails (`0%` probability, stalling at `25%`). However, a 2028 PRC campaign laundered through **pre-warmed dark-clipping burners** (`45k` peak clips/day, `~$127M`), **un-fact-checkable ambient clips**, and **first-10-minute VLM comment-bot pods** shifts 7-state persuadable swing pockets (`18M` users) by **`+1.90 pp`** (`+0.68 to +4.45 pp`)—exceeding the 2020 Electoral College tipping margin (`0.32 pp`) in **`100%`** of runs and the 2024 PA/MI/WI margin (`0.86 pp`) in **`90%`**. Applied to singularity governance, the same engine shifts the `2.5M` AI/founder/policy vanguard **`+16.7 pp`** or pushes local AI-datacenter opposition from `65%` to **`83.7%`** (`98%` probability of a `>75%` permitting-veto supermajority). Once pixel detection hits zero in 2027, only **hardware C2PA capture provenance** plus **behavioral pod-graph takedowns** cut the 2028 swing-pocket shift back down to **`+0.26 pp`**.

![Mahabharata System Simulation](figs/mahabharata.gif)

*Live posterior median (`227` calibrated draws from `28M` simulated cascades across `580` empirical records in `data/*.jsonl`): unwarned feed detectability collapses before 2028 while warmed pocket-clipping + VLM comment swarms cross US presidential tipping margins.*

![Diffusion Clock and 2028 Dose Frontier](figs/fig1_diffusion_and_frontier.png)

*Left: Attacker best-of-M VLM filtering + keyframe I2V reaches unwarned feed indistinguishability ~11 months ahead of forensic replay tests. Right: Even at `15k` peak clips/day (`~$57M`), full-stack swing-pocket shift reaches `+1.44 pp` (`78% > 0.86 pp`); VLM comment swarms add `+20% to +42%` net persuasion via loop-retention and bandwagon cues.*

![Governance Asymmetry and Empirical Calibration](figs/fig2_governance_and_calibration.png)

*Left: Beijing's highest-leverage AI-governance play is downhill local compute/datacenter sabotage (`65% → 84%` opposition) or elite-pocket drift (`+16.7 pp`), not mass pro-RSI conversion. Right: Out-of-sample posterior validation hits `15/16` held-out real-world benchmarks.*

---

## Math

### 1. RSI-Diffusion Perceptual Clock & Best-of-M Curation

Frontier single-shot artifact intensity $a_{\mathrm{raw}}(t)$ decays at baseline DiT rate $\kappa_0$ plus VLM-critic post-training acceleration $\kappa_{\mathrm{RSI}}$ after $t_{\mathrm{RSI}}$, while falling generation cost $c_1(t)$ permits VLM rejection sampling over $M(t)$ candidates and keyframe conditioning ($\xi_{\mathrm{I2V}}$):

$$
a_{\mathrm{raw}}(t) = a_{2026}\exp\left[-\kappa_0(t - 2026) - \kappa_{\mathrm{RSI}}\Delta\left(\mathrm{softplus}\left(\frac{t - t_{\mathrm{RSI}}}{\Delta}\right) - \mathrm{softplus}\left(\frac{2026 - t_{\mathrm{RSI}}}{\Delta}\right)\right)\right]
$$

$$
a_{\mathrm{cur}}(t) = \xi_{\mathrm{I2V}} a_{\mathrm{raw}}(t) M(t)^{-\eta}, \qquad J_\psi(t) = 2\Phi\left(\frac{\psi a_{\mathrm{cur}}(t)}{2}\right) - 1
$$

where $\psi = 1$ under warned multi-replay forensic study and $\psi = \nu_{\mathrm{feed}} \in [0.22, 0.42]$ under unwarned single-pass feed scroll.

### 2. Multi-Platform Recommender Cascade & Clayton-Copula Overlap

For video $v$ across platforms $k \in \{1,\dots,6\}$ and response-delay classes $j \in \{1,\dots,4\}$ ($\rho_j = e^{-\Delta t / \tau_j}$), pending impressions $a_{v,k,j}$ release through cross-platform mixing $M$, finite topic-pool depletion $C_{v,k}$, freshness decay $\tau_{\mathrm{fresh},k}$, and Gamma-dispersed onward branching ($k_d$):

$$
I_{v,k}(t) = \sum_{m=1}^6 \sum_{j=1}^4 a_{v,m,j}(t)(1 - \rho_j)M_{mk}, \qquad \Delta E_{v,k}(t) \sim \mathrm{Poisson}\left((C_{v,k} - E_{v,k})\left(1 - e^{-I_{v,k}/C_{v,k}}\right)\right)
$$

$$
\Delta a_{v,k,j}(t) = w_{k,j} \mathrm{Gamma}\left(\Delta E_{v,k} k_d, \frac{R_v(1 - \delta c_v(t))e^{-\max(t - 18, 0)/\tau_{\mathrm{fresh},k}}}{k_d}\right)
$$

Distinct people across correlated platforms follow a Clayton survival copula ($\theta_{\mathrm{cop}} \gt 0$), which preserves exact single-platform marginals and spans independence ($\theta_{\mathrm{cop}} \to 0^+$) to complete heavy-user overlap ($\theta_{\mathrm{cop}} \to \infty$):

$$
U(\mathbf{E}) = P\left[1 - \left(\sum_{k=1}^6 \left(1 - \frac{E_k}{P}\right)^{-\theta_{\mathrm{cop}}} - 5\right)^{-1/\theta_{\mathrm{cop}}}\right]
$$

### 3. Warmed Burners, Comment-Pod Loop Lift, & Feed-Slot Conservation

Account warm-up trust $\omega_g$ (`cold_bot` $\omega_g \ll 1$, `covert_state` $\omega_g \lt 1$, `warmed_bounty` $\omega_g \gt 1$), first-10-minute VLM comment-pod loop completion $b_{\mathrm{pod}}$, AI hook selection $\Lambda_{\mathrm{AI}}(t)$, and CIB duplicate suppression $D_{\mathrm{CIB}}(r) = (1 + r/r_{\mathrm{CIB},g})^{-\zeta}$ scale cascade reach; parasitic comment hijacking adds exposures $x^{\mathrm{para}}(r)$ on organic viral threads. Per-capita daily exposures in US stratum $p \in \{1, 2, 3\}$ (`2.5M` Elite, `18M` Swing Pockets, `229.5M` General Mass) obey a Michaelis–Menten recommender feed-slot cap $\bar{s}_p$:

$$
R_v = R_{0,v} \omega_g^{\alpha}\left(1 + \beta_{\mathrm{loop}}\frac{b_{\mathrm{pod}}}{1 + b_{\mathrm{pod}}}\right)\Lambda_{\mathrm{AI}}(t) D_{\mathrm{CIB}}(r), \qquad x_p(t) = \frac{x^{\mathrm{raw}}_p(t)}{1 + x^{\mathrm{raw}}_p(t)/\bar{s}_p}
$$

### 4. Persuasion, Post-Truth Cynicism, & Salience Counter-Framing

Effective shift per exposure combines base effect $e_0$, scroll-past attention $a_{\mathrm{attn}}$, spotting and labeling discounts ($\phi_s, \phi_\ell$), VLM comment-section bandwagon lift $\gamma_{\mathrm{bw}}$ (or clone-bot reactance $-\gamma_{\mathrm{react}}$), adaptive post-truth epistemic cynicism $\tau_{\mathrm{trust}}(t) = \tau_\infty + (1 - \tau_\infty)e^{-\lambda_c \Sigma_{\mathrm{AI}}(t)}$, and Chong–Druckman competitive counter-framing $\chi_p(t)$ triggered by stratum salience $\mathcal{S}_p(t)$:

$$
e_{\mathrm{eff}}(t) = e_0 a_{\mathrm{attn}}\left(1 - \phi_s J_{\mathrm{feed}}(t)\right)\left(1 - \phi_\ell \ell_{\mathrm{plat}}(t)\right)\tau_{\mathrm{trust}}(t)\left(1 + \gamma_{\mathrm{bw}}\frac{b_{\mathrm{pod}}}{1 + b_{\mathrm{pod}}}\right)
$$

$$
\chi_p(t) = \chi_0(t) + \left(1 - \chi_0(t)\right)\chi_{\max}\psi_{\mathrm{stealth}}\frac{\mathcal{S}_p(t)^{\nu}}{\mathcal{S}_{\mathrm{crit}}^{\nu} + \mathcal{S}_p(t)^{\nu}}, \qquad x^{\mathrm{net}}_p(t) = x_p(t)\left(1 - \chi_p(t)\right)
$$

### 5. Dual-Timescale Decay, Friedkin–Johnsen Social Proof, & Saturation

Fast persuasion stock $F_p$ (half-life $h \approx 3.4\text{ d}$) and slow associative memory $S_p$ (share $\rho$, half-life $H$) couple across strata via Friedkin–Johnsen peer matrix $W$ and saturate under Gamma exposure concentration $c_p$ at individual ceiling $m_p$:

$$
F_p(t + \Delta t) = 2^{-\Delta t/h}F_p(t) + \kappa_f x^{\mathrm{net}}_p(t), \qquad S_p(t + \Delta t) = 2^{-\Delta t/H}S_p(t) + \kappa_s x^{\mathrm{net}}_p(t)
$$

$$
\tilde{\mathbf{L}}(t) = (I - \lambda_{\mathrm{FJ}} W)^{-1}(1 - 0.55\lambda_{\mathrm{FJ}}) e_{\mathrm{eff}}(t)\left[(1 - \rho)\mathbf{F}(t) + \rho\mathbf{S}(t)\right]
$$

$$
\Delta y_p(t) = m_p\left[1 - \left(1 + \frac{\tilde{L}_p(t)}{c_p m_p}\right)^{-c_p}\right]
$$

---

## Worked Calculation (Representative Median Draw)

Plugging the central posterior draw (`thresholds.py` → `out/thresholds.json`) directly into Equations 1–5 reproduces every headline figure step by step:

1. **Undetectability crossing (`2027 Q2`):** From $a_{2026} = 1.033$ (`39.5 pp` warned raw T2V edge), DiT + VLM-critic decay ($\kappa_0 = 0.435\text{ yr}^{-1}$, $\kappa_{\mathrm{RSI}} = 0.945\text{ yr}^{-1}$ after $t_{\mathrm{RSI}} = 2026.87$) yields $a_{\mathrm{raw}}(2027.34) = 0.352$. Keyframe I2V ($\xi_{\mathrm{I2V}} = 0.866$) and VLM filtering across $M = 14.2$ candidates ($14.22^{-0.270} = 0.488$) reduce artifacts to $a_{\mathrm{cur}} = 0.866 \times 0.352 \times 0.488 = 0.149$. Under unwarned feed scrutiny ($\nu_{\mathrm{feed}} = 0.357$):

$$
J_{\mathrm{feed}}(2027.34) = 2\Phi\left(\frac{0.357 \times 0.149}{2}\right) - 1 = 0.0212 \text{ (2.12 pp)}
$$

which crosses `2.00 pp` at $t^* = 2027.38$ (**May 2027**) and drops to `0.20 pp` by `Nov 2028` (warned forensic replay crosses `2.00 pp` at $t^* = 2028.05$, **Jan 2028**).

2. **Daily swing-pocket exposures (`Nov 2028` surge, $r = 44,393$ clips/day):** With organic US reach $\mu_{\mathrm{US}} = 5,016$ unique viewers/clip, warmed burner lift $\omega_{\mathrm{warm}}^{1.18} = 1.928^{1.18} = 2.169$, CIB hash throttling $D_{\mathrm{CIB}} = (1 + 44,393/62,374)^{-0.55} = 0.744$, AI hook lift $\Lambda_{\mathrm{AI}} = 1.304$, and VLM comment-pod loop lift $\Lambda_{\mathrm{loop}} = 1 + 0.395(1.2/2.2) = 1.215$, raw US exposures hit $569.4\text{M/day}$ plus $6.2\text{M/day}$ parasitic viral-thread comment views ($575.6\text{M/day}$ total). Niche routing ($\xi_{\mathrm{pocket}} = 7.65$) sends `36.85%` into the `18M` swing pocket ($11.78$ per person per day uncapped), which the daily feed-slot cap ($\bar{s}_2 = 3.054$ per day) throttles to:

$$
x_{\mathrm{swing}} = \frac{11.783}{1 + 11.783 / 3.054} = 2.425 \text{ realized exposures/person/day}
$$

3. **Rival cancellation & effective persuasion per view:** General-election salience ($S_{\mathrm{eff}} = 4.49$ vs $S_{\mathrm{crit}} = 0.326$) triggers Chong–Druckman counter-campaign cancellation of $\chi = 62.0\%$, leaving $x_{\mathrm{net,swing}} = 2.425(1 - 0.620) = 0.921$ per day. Multiplying full-ad vote shift ($e_0 = 0.568\mathrm{\ pp}$), scroll-past attention ($a_{\mathrm{attn}} = 0.300$), near-zero spotting/labeling loss ($0.997$), post-truth cynicism discount ($\tau_{\mathrm{trust}} = 0.867$), and VLM comment bandwagon lift ($\Lambda_{\mathrm{norm}} = 1 + 0.438(1.2/2.2) = 1.239$) gives:

$$
e_{\mathrm{eff}} = 0.568 \times 0.300 \times 0.997 \times 0.867 \times 1.239 = 0.1825 \text{ pp/exposure}
$$

4. **Accumulated shift & total cost:** Integrating fast decay ($h = 4.33\text{ d}$, weight $0.9869$) + slow associative memory ($\rho = 0.0131$, $H = 686\text{ d}$) across the 2027–2028 ramp with Friedkin–Johnsen peer reinforcement ($\lambda_{\mathrm{FJ}} = 0.228$) yields coupled linear push $\tilde{L}_{\mathrm{swing}} = 2.13\text{ pp}$. Gamma exposure concentration ($c_2 = 0.296$, ceiling $m = 12.89\text{ pp}$) gives:

$$
\Delta y_{\mathrm{swing}}(\text{Nov 2028}) = 12.89\left[1 - \left(1 + \frac{2.13}{0.296 \times 12.89}\right)^{-0.296}\right] = \mathbf{+1.905\text{ pp}}
$$

(`+0.748 pp` national average across `250M` adults). Across `132B` realized views (`$1.43` bounty CPM $\times 0.65$ effective payout share + `$0.15`/clip diffusion synthesis + burner churn + VLM comment inference), total 2027–2028 spend is **`$132.0M`**.

---

## Critical Thresholds for Flipping the Result

![Critical Tipping Thresholds](figs/fig3_tipping_thresholds.png)

*Posterior median Nov 2028 swing-pocket shift across single-parameter sweeps at a `30k` peak clips/day (`~$96M`) state benchmark against the 2024 (`0.86 pp`) and 2020 (`0.32 pp`) Electoral College tipping thresholds.*

| Variable / Operational Lever | Threshold to Flip `2020` Margin (`+0.32 pp`) | Threshold to Flip `2024` Margin (`+0.86 pp`) | Current Empirical Regime |
|---|---|---|---|
| **Peak upload rate & budget (50% odds)** | `1,080` clips/day (`$5.3M`) | `4,840` clips/day (`$21.9M`) | Within mid-tier PAC / state IO budget |
| **Peak upload rate & budget (80% / 90% odds)** | `2,585` clips/day (`$12.2M`, 80%) | `16,790` / `47,450` clips/day (`$62.5M` / `$132.2M`) | Well below major state intelligence spend |
| **VLM comment-bot swarms (tie-breaker)** | Cuts required clips by `~38%` | Drops `0.86 pp` threshold from `8,795` to `5,297` clips/day | Decisive between `5.3k` and `8.8k` clips/day |
| **Account warm-up trust ($\omega_g$, at `30k`/day)** | Flips even at $\omega_g \approx 0.12$ | Requires $\omega_g \ge 0.44$ | *Spamouflage* `0.05–0.14` (fails); warmed burners `1.65–2.75` (flips) |
| **Scroll-past feed attention ($a_{\mathrm{attn}}$, at `30k`/day)** | Requires $a_{\mathrm{attn}} \ge 3.5\%$ of full ad | Requires $a_{\mathrm{attn}} \ge 10.2\%$ of full ad | 8s avg watch vs 30s ad sits at `12%–52%` |
| **Pocket exposure dispersion ($c_2$, at `30k`/day)** | Flips down to $c_2 \approx 0.012$ | Requires $c_2 \ge 0.051$ | Below `0.051`, top `1%` heavy users saturate early |
| **Hardware C2PA provenance ($\ell_{\mathrm{C2PA}}$, defense)** | Needs `>96%` alone to drop `<0.32 pp` | Stops `0.86 pp` flip at $\ell_{\mathrm{C2PA}} \ge 76.2\%$ | Unmandated today (`<15%` after metadata stripping) |
| **Burner/pod graph suppression (defense)** | Needs `>95%` alone to drop `<0.32 pp` | Stops `0.86 pp` flip at $\ge 83.0\%$ suppression | Combined with C2PA cuts shift to **`+0.26 pp`** |

---

## Limitations

- Platforms do not publish internal device-graph, SIM-farm, or shadowban telemetry, so CIB suppression thresholds ($r_{\mathrm{CIB},g}$) are inferred indirectly from public takedowns and covert campaign view totals.
- Baseline cascade tails are anchored to random organic samples of TikTok and YouTube (`TokStats` 2026, `TubeStats` 2024) because no random sample of covert AI-political clips exists.
- Scroll-past feed attention ($a_{\mathrm{attn}}$) and multi-month associative persistence ($\rho, H$) for subtle un-fact-checkable clips carry the widest parameter uncertainty and dominate the 90% credible width.
- The posterior hits `15/16` held-out real-world benchmarks; its sole miss under-predicts 2016 IRA Facebook reach (`77M` median, `55M–99M` vs `126M` served), where paid micro-targeted Page-like ads built concentrated repeat-sharing communities over two years.
- Post-2027 System-1 affective floor ($\tau_\infty$) under universal AI-feed skepticism has never been measured longitudinally, because no electorate has yet lived inside a `J < 2 pp` video environment.
- Offline shocks (debates, recessions, wars, frontier AI accidents) are excluded and can dwarf or amplify feed-driven margin shifts.

---

## Reproduce

```bash
uv sync
uv run python pool_data.py                             # pool 580 empirical records -> data/pooled_priors.json
uv run python checks.py                                # 8 exact closed-form math proofs vs simulator
uv run python calibrate.py --draws 1400 --workers 9    # ABC posterior + 16-benchmark out-of-sample scorecard
uv run python simulate.py                              # 2025-2030 Monte Carlo trajectories & ablations
uv run python thresholds.py                            # worked median-draw arithmetic & critical flip thresholds
uv run python plots.py                                 # render Nature-style figs/*.png and figs/mahabharata.gif
```
