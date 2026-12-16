# Mahabharata

Unwarned human detection of VLM-curated AI video in social feeds falls below coin-flip (`J < 2 pp`) in **2027 Q2** (`90% CI: 2026 Q4 – 2027 Q3`), and unlimited-replay forensic human study crosses `< 2 pp` in **2028 Q1** (`2027 Q4 – 2028 Q3`). Cold state botnets (*Spamouflage* / 2016 IRA style) move US vote share by `< 0.02 pp`, and brute-force national conversion to raw pro-RSI (`16% → 50%`) fails (`0%` probability, stalling at `25%`). However, a 2028 PRC campaign laundered through **pre-warmed dark-clipping burners** (`45k` peak clips/day, `~$127M`), **un-fact-checkable ambient clips**, and **first-10-minute VLM comment-bot pods** shifts 7-state persuadable swing pockets (`18M` users) by **`+1.90 pp`** (`+0.68 to +4.45 pp`)—exceeding the 2020 Electoral College tipping margin (`0.32 pp`) in **`100%`** of runs and the 2024 PA/MI/WI margin (`0.86 pp`) in **`90%`**. Applied to singularity governance, the same engine shifts the `2.5M` AI/founder/policy vanguard **`+16.7 pp`** or pushes local AI-datacenter opposition from `65%` to **`83.7%`** (`98%` probability of a `>75%` permitting-veto supermajority). Once pixel detection hits zero in 2027, only **hardware C2PA capture provenance** plus **behavioral pod-graph takedowns** cut the 2028 swing-pocket shift back down to **`+0.26 pp`**.

![Mahabharata System Simulation](figs/mahabharata.gif)

*Live posterior median (`227` calibrated draws from `28M` simulated cascades across `580` empirical records in `data/*.jsonl`): unwarned feed detectability collapses before 2028 while warmed pocket-clipping + VLM comment swarms cross US presidential tipping margins.*

![Diffusion Clock and 2028 Dose Frontier](figs/fig1_diffusion_and_frontier.png)

*Left: Attacker best-of-$M$ VLM filtering + keyframe I2V reaches unwarned feed indistinguishability ~11 months ahead of forensic replay tests. Right: Even at `15k` peak clips/day (`~$57M`), full-stack swing-pocket shift reaches `+1.44 pp` (`78% > 0.86 pp`); VLM comment swarms add `+20% to +42%` net persuasion via loop-retention and bandwagon cues.*

![Governance Asymmetry and Empirical Calibration](figs/fig2_governance_and_calibration.png)

*Left: Beijing's highest-leverage AI-governance play is downhill local compute/datacenter sabotage (`65% → 84%` opposition) or elite-pocket drift (`+16.7 pp`), not mass pro-RSI conversion. Right: Out-of-sample posterior validation hits `15/16` held-out real-world benchmarks.*

---

## Math

### 1. RSI-Diffusion Perceptual Clock & Best-of-$M$ Curation
Frontier single-shot artifact intensity $a_{\text{raw}}(t)$ decays at baseline DiT rate $\kappa_0$ plus VLM-critic post-training acceleration $\kappa_{\text{RSI}}$ after $t_{\text{RSI}}$, while falling generation cost $c_1(t)$ permits best-of-$M(t)$ VLM rejection sampling and keyframe conditioning ($\xi_{\text{I2V}}$):

$$a_{\text{raw}}(t) = a_{2026}\exp\!\left[-\kappa_0(t-2026) - \kappa_{\text{RSI}}\Delta\Big(\operatorname{softplus}\!\tfrac{t-t_{\text{RSI}}}{\Delta} - \operatorname{softplus}\!\tfrac{2026-t_{\text{RSI}}}{\Delta}\Big)\right], \qquad a_{\text{cur}}(t) = \xi_{\text{I2V}}\,a_{\text{raw}}(t)\,M(t)^{-\eta}$$

$$J_\psi(t) = 2\Phi\!\left(\frac{\psi\,a_{\text{cur}}(t)}{2}\right) - 1, \qquad \psi = \begin{cases} 1 & \text{warned forensic replay} \\ \nu_{\text{feed}} \in [0.22, 0.42] & \text{unwarned feed scroll} \end{cases}$$

### 2. Multi-Platform Recommender Cascade & Clayton-Copula Overlap
For video $v$ across platforms $k \in \{1,\dots,6\}$ and response-delay classes $j \in \{1,\dots,4\}$ ($\rho_j = e^{-\Delta t / \tau_j}$), pending impressions $a_{v,k,j}$ release through cross-platform mixing $M$, finite topic-pool depletion $C_{v,k}$, freshness decay $\tau_{\text{fresh},k}$, and Gamma-dispersed onward branching ($k_d$):

$$I_{v,k}(t) = \sum_{m=1}^6 \sum_{j=1}^4 a_{v,m,j}(t)(1-\rho_j)M_{mk}, \qquad \Delta E_{v,k}(t) \sim \operatorname{Poisson}\!\left((C_{v,k}-E_{v,k})\big(1 - e^{-I_{v,k}/C_{v,k}}\big)\right)$$

$$\Delta a_{v,k,j}(t) = w_{k,j}\,\operatorname{Gamma}\!\left(\Delta E_{v,k}\,k_d,\; \frac{R_v\,(1 - \delta\,c_v(t))\,e^{-\max(t-18,0)/\tau_{\text{fresh},k}}}{k_d}\right)$$

Distinct people across correlated platforms follow a Clayton survival copula ($\theta_{\text{cop}} > 0$), which preserves exact single-platform marginals and spans independence ($\theta_{\text{cop}}\to 0^+$) to complete heavy-user overlap ($\theta_{\text{cop}}\to\infty$):

$$U(\mathbf{E}) = P\left[1 - \left(\sum_{k=1}^6 \left(1 - \frac{E_k}{P}\right)^{-\theta_{\text{cop}}} - 5\right)^{-1/\theta_{\text{cop}}}\right]$$

### 3. Warmed Burners, Comment-Pod Loop Lift, & Feed-Slot Conservation
Account warm-up trust $\omega_g$ (`cold_bot` $\ll 1$, `covert_state` $< 1$, `warmed_bounty` $> 1$), first-10-minute VLM comment-pod loop completion $b_{\text{pod}}$, AI hook selection $\Lambda_{\text{AI}}(t)$, and CIB duplicate suppression $D_{\text{CIB}}(r) = (1 + r/r_{\text{CIB},g})^{-\zeta}$ scale cascade reach; parasitic comment hijacking adds exposures $x^{\text{para}}(r)$ on organic viral threads. Per-capita daily exposures in US stratum $p \in \{\text{Elite } 2.5\text{M},\; \text{Swing } 18\text{M},\; \text{Mass } 229.5\text{M}\}$ obey a Michaelis–Menten recommender feed-slot cap $\bar{s}_p$:

$$R_v = R_{0,v}\,\omega_g^{\alpha}\left(1 + \beta_{\text{loop}}\frac{b_{\text{pod}}}{1+b_{\text{pod}}}\right)\Lambda_{\text{AI}}(t)\,D_{\text{CIB}}(r), \qquad x_p(t) = \frac{x^{\text{raw}}_p(t)}{1 + x^{\text{raw}}_p(t)/\bar{s}_p}$$

### 4. Persuasion, Post-Truth Cynicism, & Salience Counter-Framing
Effective shift per exposure combines base effect $e_0$, scroll-past attention $a_{\text{attn}}$, spotting/labeling discounts ($\phi_s, \phi_\ell$), VLM comment-section bandwagon lift $\gamma_{\text{bw}}$ (or clone-bot reactance $-\gamma_{\text{react}}$), adaptive post-truth epistemic cynicism $\tau_{\text{trust}}(t) = \tau_\infty + (1-\tau_\infty)e^{-\lambda_c \Sigma_{\text{AI}}(t)}$, and Chong–Druckman competitive counter-framing $\chi_p(t)$ triggered by stratum salience $\mathcal{S}_p(t)$:

$$e_{\text{eff}}(t) = e_0\,a_{\text{attn}}\big(1 - \phi_s J_{\text{feed}}(t)\big)\big(1 - \phi_\ell \ell_{\text{plat}}(t)\big)\tau_{\text{trust}}(t)\left(1 + \gamma_{\text{bw}}\frac{b_{\text{pod}}}{1+b_{\text{pod}}}\right)$$

$$\chi_p(t) = \chi_0(t) + \big(1-\chi_0(t)\big)\,\chi_{\max}\,\psi_{\text{stealth}}\frac{\mathcal{S}_p(t)^{\nu}}{\mathcal{S}_{\text{crit}}^{\nu} + \mathcal{S}_p(t)^{\nu}}, \qquad x^{\text{net}}_p(t) = x_p(t)\big(1 - \chi_p(t)\big)$$

### 5. Dual-Timescale Decay, Friedkin–Johnsen Social Proof, & Saturation
Fast persuasion stock $F_p$ (half-life $h \approx 3.4\text{ d}$) and slow associative memory $S_p$ (share $\rho$, half-life $H$) couple across strata via Friedkin–Johnsen peer matrix $W$ and saturate under Gamma exposure concentration $c_p$ at individual ceiling $m_p$:

$$F_p(t+\Delta t) = 2^{-\Delta t/h}F_p(t) + \kappa_f x^{\text{net}}_p(t), \qquad S_p(t+\Delta t) = 2^{-\Delta t/H}S_p(t) + \kappa_s x^{\text{net}}_p(t)$$

$$\tilde{\mathbf{L}}(t) = (I - \lambda_{\text{FJ}} W)^{-1}(1 - 0.55\lambda_{\text{FJ}})\,e_{\text{eff}}(t)\Big[(1-\rho)\mathbf{F}(t) + \rho\mathbf{S}(t)\Big], \qquad \Delta y_p(t) = m_p\left[1 - \left(1 + \frac{\tilde{L}_p(t)}{c_p m_p}\right)^{-c_p}\right]$$

---

## Limitations

- Platforms do not publish internal device-graph, SIM-farm, or shadowban telemetry, so CIB suppression thresholds ($r_{\text{CIB},g}$) are inferred indirectly from public takedowns and covert campaign view totals.
- Baseline cascade tails are anchored to random organic samples of TikTok and YouTube (`TokStats` 2026, `TubeStats` 2024) because no random sample of covert AI-political clips exists.
- Scroll-past feed attention ($a_{\text{attn}}$) and multi-month associative persistence ($\rho, H$) for subtle un-fact-checkable clips carry the widest parameter uncertainty and dominate the 90% credible width.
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
uv run python plots.py                                 # render figs/*.png and figs/mahabharata.gif
```
