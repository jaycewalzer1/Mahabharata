"""Publication Graphs & Animated System Visual Generator for Mahabharata.

Reads out/trajectories.npz, out/simulation_results.json, out/scorecard.json, and
data/pooled_priors.json, and renders:
  1. figs/mahabharata.gif                    -- Animated 3-panel dynamical system visual
  2. figs/fig1_diffusion_and_frontier.png    -- Undetectability clock + 2028 dose/ablation frontier
  3. figs/fig2_governance_and_calibration.png -- AI/RSI governance asymmetry + 16-benchmark scorecard
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE / "out"
FIGS = HERE / "figs"


def fmt_quarter(yr: float) -> str:
    y = int(np.floor(yr))
    q = int(np.clip(np.floor((yr - y) * 4.0) + 1, 1, 4))
    return f"{y} Q{q}"


def make_static_figures(npz: dict, sim: dict, score: dict, pooled: dict) -> None:
    FIGS.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })

    # -----------------------------------------------------------------------
    # FIGURE 1: (A) RSI-Diffusion Undetectability Clock & (B) 2028 Frontier
    # -----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3), dpi=260)
    fig.patch.set_facecolor("white")

    cy = npz["clock_years"]
    for arr, color, label, ls, alpha_band in [
        (npz["j_for_raw"], "#64748B", "Warned forensic study (raw single-shot T2V)", "--", 0.12),
        (npz["j_for_cur"], "#D97706", "Warned forensic study (I2V + VLM best-of-M)", "-", 0.16),
        (npz["j_feed_cur"], "#0284C7", "Unwarned in-feed scroll (curated AI-UGC)", "-", 0.22),
    ]:
        p5, p50, p95 = np.percentile(arr, [5, 50, 95], axis=0)
        ax1.fill_between(cy, p5, p95, color=color, alpha=alpha_band, lw=0)
        ax1.plot(cy, p50, color=color, lw=2.3, ls=ls, label=label)

    # Overlay empirical 2025-2026 frontier human-detection studies
    pts = [p for p in pooled["frontier_detection_points"] if p["year"] >= 2025.0 and p["kind"] in ("frontier", "frontier_i2v")]
    px = [p["year"] for p in pts]
    py = [p["net"] for p in pts]
    pse = [p["se"] for p in pts]
    ax1.errorbar(px, py, yerr=pse, fmt="o", color="#0F172A", ecolor="#94A3B8",
                 elinewidth=1.1, capsize=2.5, ms=5.2, zorder=6,
                 label="2025–26 warned frontier benchmarks (±1 SE)")

    # Annotate key empirical points cleanly
    ann_map = {
        "Runway '26 (Gen-4.5)": (2026.06, 14.1, (-52, -16)),
        "Davodi '26 (Sora 2)": (2026.25, 22.0, (-46, 8)),
        "RA-Bench '26 (Seedance 2.0)": (2026.60, 17.9, (-68, -16)),
        "DF26 '26 (LTX 2.3 I2V)": (2026.70, 1.2, (10, 4)),
    }
    for name, (x0, y0, off) in ann_map.items():
        short_lbl = name.split("(")[1].rstrip(")")
        ax1.annotate(short_lbl, xy=(x0, y0), xytext=off, textcoords="offset points",
                     fontsize=7.8, color="#1E293B",
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7))

    ax1.axhspan(0, 2.0, color="#EF4444", alpha=0.10)
    ax1.axhline(2.0, color="#DC2626", lw=1.1, ls=":")
    t_feed_med = sim["undetectability_2pp"]["unwarned_feed_curated"][1]
    ax1.axvline(t_feed_med, color="#0284C7", lw=1.2, ls=":")
    ax1.text(t_feed_med + 0.05, 15.0, f"In-feed <2 pp:\n{fmt_quarter(t_feed_med)}",
             fontsize=8.3, fontweight="bold", color="#0369A1")
    ax1.axvline(2028.85, color="#7C3AED", lw=1.2, ls="-.")
    ax1.text(2028.88, 25.0, "Nov 2028\nUS Election", fontsize=8.0, color="#6D28D9", fontweight="bold")

    ax1.set_xlim(2025.3, 2030.2)
    ax1.set_ylim(0, 38)
    ax1.grid(True, alpha=0.7)
    ax1.set_xlabel("Calendar Year", fontsize=10, fontweight="bold", color="#0F172A")
    ax1.set_ylabel("Human Net Discrimination  J = Hit − False Alarm (pp)", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax1.set_title("A. RSI-Diffusion Undetectability Clock (2025–2030)", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Dose-Response & Ablation Frontier at Nov 2028
    dg = np.array(sim["dose_frontier"]["peak_clips_per_day"]) / 1e3  # thousands/day
    f50 = np.array(sim["dose_frontier"]["full_stack_swing_p50"])
    f5 = np.array(sim["dose_frontier"]["full_stack_swing_p5"])
    f95 = np.array(sim["dose_frontier"]["full_stack_swing_p95"])

    ax2.fill_between(dg, f5, f95, color="#DC2626", alpha=0.15, lw=0)
    ax2.plot(dg, f50, "-o", color="#DC2626", lw=2.4, ms=4.8,
             label="Full stack: warmed burners + ambient + VLM comment pods")
    ax2.plot(dg, sim["dose_frontier"]["videos_only_swing_p50"], "--s", color="#0284C7", lw=1.9, ms=4.0,
             label="Videos only (no VLM comment-bot consensus swarms)")
    ax2.plot(dg, sim["dose_frontier"]["overt_fakes_swing_p50"], "-.^", color="#D97706", lw=1.8, ms=4.2,
             label="Overt falsifiable deepfakes (exposed to fact-checking)")
    ax2.plot(dg, sim["dose_frontier"]["uniform_national_swing_p50"], ":d", color="#7C3AED", lw=1.8, ms=4.2,
             label="Uniform national broadcast (no swing-pocket targeting)")
    ax2.plot(dg, sim["dose_frontier"]["cold_bot_swing_p50"], "-", color="#64748B", lw=1.8,
             label="Cold state botnet (Spamouflage / un-warmed accounts)")

    ax2.axhline(0.86, color="#0F172A", lw=1.2, ls="--")
    ax2.text(0.58, 0.90, "2024 PA/MI/WI Electoral College tipping shift (+0.86 pp)", fontsize=8.0,
             fontweight="bold", color="#0F172A")
    ax2.axhline(0.32, color="#475569", lw=1.0, ls=":")
    ax2.text(0.58, 0.35, "2020 WI/GA/AZ tipping shift (+0.32 pp)", fontsize=7.8, color="#475569")

    # Secondary cost annotations at 15k, 45k, 150k clips/day
    costs = sim["dose_frontier"]["cost_musd_p50"]
    for target_k in (15.0, 45.0, 150.0):
        j = int(np.argmin(np.abs(dg - target_k)))
        ax2.annotate(f"${costs[j]:.0f}M", xy=(dg[j], f50[j]), xytext=(0, 9),
                     textcoords="offset points", ha="center", fontsize=7.8,
                     fontweight="bold", color="#991B1B")

    ax2.set_xscale("log")
    ax2.set_xlim(0.45, 550)
    ax2.set_ylim(0, max(3.2, float(f95.max()) * 1.05))
    ax2.grid(True, which="both", alpha=0.65)
    ax2.set_xlabel("Peak 2028 Campaign Upload Rate (thousands of clips / day, log scale)", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax2.set_ylabel("Contested Nov 2028 Swing-Pocket Vote Shift (pp)", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax2.set_title("B. 2028 Swing-Pocket Dose–Response & Mechanism Ablations", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(pad=1.4)
    fig.savefig(FIGS / "fig1_diffusion_and_frontier.png", dpi=260)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # FIGURE 2: (A) AI/RSI Governance Asymmetry & (B) 16-Benchmark Scorecard
    # -----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=260)
    fig.patch.set_facecolor("white")

    ty = npz["traj_years"]
    # Plot change from baseline (pp) OR absolute support % for the 3 AI-governance vectors
    for key, base_val, color, lbl in [
        ("gov_datacenter_traj", 65.0, "#DC2626", "Downhill Sabotage: Local US AI-Datacenter Opposition (65% base)"),
        ("gov_rsi_mass_traj", 16.0, "#64748B", "Uphill Mass Plebiscite: National Raw Pro-RSI Support (16% base)"),
    ]:
        arr = npz[key]
        p5, p50, p95 = np.percentile(arr, [5, 50, 95], axis=0)
        ax1.fill_between(ty, p5, p95, color=color, alpha=0.16, lw=0)
        ax1.plot(ty, p50, color=color, lw=2.3, label=lbl)

    # Also plot Elite AI/Founder/VC Vanguard support (starting from 56% Pew AI-expert optimism baseline!)
    elite_abs = 56.0 + npz["gov_elite_traj"]
    e5, e50, e95 = np.percentile(elite_abs, [5, 50, 95], axis=0)
    ax1.fill_between(ty, e5, e95, color="#0284C7", alpha=0.17, lw=0)
    ax1.plot(ty, e50, color="#0284C7", lw=2.3,
             label="Elite Pocket Capture: AI Researcher/Founder/VC Vanguard (56% base)")

    ax1.axhline(50.0, color="#0F172A", lw=1.2, ls="--")
    ax1.text(2026.55, 51.2, "50% National Majority Threshold (Mass Pro-RSI never reaches)", fontsize=8.0,
             fontweight="bold", color="#0F172A")
    ax1.axhline(75.0, color="#991B1B", lw=1.0, ls=":")
    ax1.text(2026.55, 76.2, "75% Local Permitting Veto Supermajority (Datacenter moratoriums)", fontsize=7.9,
             color="#991B1B", fontweight="bold")

    ax1.set_xlim(2026.5, 2029.25)
    ax1.set_ylim(10, 88)
    ax1.grid(True, alpha=0.7)
    ax1.set_xlabel("Calendar Year (35,000 warmed clips/day + VLM comment swarms)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Stratum Support / Opposition Share (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Singularity / RSI Governance Asymmetry (3 PRC Vectors)", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="center left", bbox_to_anchor=(0.0, 0.43), fontsize=7.7, frameon=True, facecolor="white", framealpha=0.93)

    # Panel B: 16 Held-Out Real-World Benchmarks Forest Plot (Normalized Position vs Model 90% CI)
    benches = score["benchmarks"][::-1]
    y_pos = np.arange(len(benches))
    # Map each benchmark onto standardized scale: 0 = model p5, 1 = model p95, 0.5 = model p50
    for idx, b in enumerate(benches):
        span = max(b["p95"] - b["p5"], 1e-9)
        med_norm = (b["p50"] - b["p5"]) / span
        o_lo = (b["obs_low"] - b["p5"]) / span
        o_hi = (b["obs_high"] - b["p5"]) / span

        c_bar = "#CBD5E1"
        c_obs = "#059669" if b["hit"] else "#DC2626"
        ax2.plot([0.0, 1.0], [idx, idx], color=c_bar, lw=4.5, solid_capstyle="round", zorder=2)
        ax2.plot(med_norm, idx, "o", color="#334155", ms=4.2, zorder=3)
        if abs(o_hi - o_lo) < 1e-6:
            ax2.plot(np.clip(o_lo, -0.34, 1.72), idx, "D", color=c_obs, ms=5.5, zorder=5)
        else:
            c_lo, c_hi = float(np.clip(o_lo, -0.34, 1.72)), float(np.clip(o_hi, -0.34, 1.72))
            ax2.plot([c_lo, c_hi], [idx, idx], color=c_obs, lw=2.4, zorder=5)
            ax2.plot([c_lo, c_hi], [idx, idx], "|", color=c_obs, ms=7, mew=1.6, zorder=5)

    ax2.axvline(0.0, color="#64748B", lw=1.0, ls=":")
    ax2.axvline(1.0, color="#64748B", lw=1.0, ls=":")
    ax2.axvspan(0.0, 1.0, color="#F1F5F9", alpha=0.6, zorder=0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([b["label"] for b in benches], fontsize=7.8, color="#0F172A")
    ax2.set_xlim(-0.38, 1.78)
    ax2.set_xticks([0.0, 0.5, 1.0])
    ax2.set_xticklabels(["Model 5th pct", "Posterior Median", "Model 95th pct"], fontsize=8.4, fontweight="bold")
    ax2.set_xlabel(f"Out-of-Sample Empirical Calibration ({score['held_out_hits']}/{score['held_out_total']} inside 90% CI)",
                   fontsize=9.6, fontweight="bold")
    ax2.set_title("B. Out-of-Sample Empirical Validation (Green = Hit, Red = Miss)", fontsize=10.6, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="x", alpha=0.5)

    fig.tight_layout(pad=1.3)
    fig.savefig(FIGS / "fig2_governance_and_calibration.png", dpi=260)
    plt.close(fig)
    print("Wrote static publication graphs -> figs/fig1_diffusion_and_frontier.png & figs/fig2_governance_and_calibration.png")


def make_system_gif(npz: dict, sim: dict, pooled: dict) -> None:
    """Render figs/mahabharata.gif: unique animated 3-panel dynamical system visual."""
    FIGS.mkdir(exist_ok=True)

    cy = npz["clock_years"]
    ty = npz["traj_years"]

    j_for_p50 = np.percentile(npz["j_for_cur"], 50, axis=0)
    j_for_p5, j_for_p95 = np.percentile(npz["j_for_cur"], [5, 95], axis=0)
    j_feed_p50 = np.percentile(npz["j_feed_cur"], 50, axis=0)
    j_feed_p5, j_feed_p95 = np.percentile(npz["j_feed_cur"], [5, 95], axis=0)

    sw_p5, sw_p50, sw_p95 = np.percentile(npz["traj_full_swing"], [5, 50, 95], axis=0)
    vid_p50 = np.percentile(npz["traj_vid_only_swing"], 50, axis=0)
    cold_p50 = np.percentile(npz["traj_cold28_swing"], 50, axis=0)
    def_p50 = np.percentile(npz["traj_defended_swing"], 50, axis=0)
    el_p50 = np.percentile(npz["traj_full_elite"], 50, axis=0)
    ma_p50 = np.percentile(npz["traj_full_mass"], 50, axis=0)

    t_feed_cross = sim["undetectability_2pp"]["unwarned_feed_curated"][1]
    nov_28 = float(ty[int(npz["nov_2028_idx"])])

    # Animation timeline: ramp to Nov 2028 election (pause 10 frames at election peak!), then escrow cliff + final hold
    anim_years = np.concatenate([
        np.linspace(2025.60, 2028.85, 48),
        np.full(10, 2028.85),
        np.linspace(2028.88, 2029.20, 8),
        np.full(14, 2029.20),
    ])

    pts = [p for p in pooled["frontier_detection_points"] if p["year"] >= 2025.4 and p["kind"] in ("frontier", "frontier_i2v")]

    frames: list[Image.Image] = []
    bg_dark = "#0B1120"
    panel_bg = "#111827"
    border_col = "#1E293B"
    text_main = "#F8FAFC"
    text_dim = "#94A3B8"

    for f_idx, t_now in enumerate(anim_years):
        fig = plt.figure(figsize=(12.0, 6.75), dpi=100, facecolor=bg_dark)

        # Header banner
        ax_hdr = fig.add_axes([0.03, 0.905, 0.94, 0.075], facecolor=bg_dark)
        ax_hdr.set_xlim(0.0, 1.0)
        ax_hdr.set_ylim(0.0, 1.0)
        ax_hdr.axis("off")
        ax_hdr.text(0.0, 0.58, "MAHABHARATA // RSI-DIFFUSION, DARK CLIPPING & COMMENT-SWARM SYSTEM",
                    fontsize=11.5, fontweight="bold", color=text_main, family="monospace")

        if t_now < t_feed_cross:
            phase_txt = f"{fmt_quarter(t_now)} | PHASE 1: ARTIFACT DECAY & WARM-UP"
            badge_col = "#38BDF8"
        elif t_now < 2028.45:
            phase_txt = f"{fmt_quarter(t_now)} | PHASE 2: FEED UNDETECTABILITY (<2 pp)"
            badge_col = "#F59E0B"
        elif t_now <= 2028.86:
            phase_txt = "2028 Q4 (ELECTION) | PHASE 3: SWING POCKETS TIPPED"
            badge_col = "#F43F5E"
        else:
            phase_txt = f"{fmt_quarter(t_now)} | POST-ELECTION ESCROW CLIFF"
            badge_col = "#C084FC"

        ax_hdr.text(1.0, 0.58, phase_txt, fontsize=10.2, fontweight="bold",
                    color=badge_col, ha="right", family="monospace")
        ax_hdr.plot([0.0, 1.0], [0.12, 0.12], color="#1E293B", lw=1.5)

        # -------------------------------------------------------------------
        # PANEL 1 (Top-Left): RSI-Diffusion Undetectability Clock
        # -------------------------------------------------------------------
        ax1 = fig.add_axes([0.055, 0.51, 0.40, 0.34], facecolor=panel_bg)
        for sp in ax1.spines.values():
            sp.set_color("#334155")
        ax1.tick_params(colors=text_dim, labelsize=8.5)
        ax1.grid(True, color="#1E293B", lw=0.8)

        m_c = cy <= t_now
        if m_c.sum() >= 2:
            ax1.fill_between(cy[m_c], j_for_p5[m_c], j_for_p95[m_c], color="#F59E0B", alpha=0.15)
            ax1.plot(cy[m_c], j_for_p50[m_c], color="#F59E0B", lw=2.0, label="Warned forensic (curated)")
            ax1.fill_between(cy[m_c], j_feed_p5[m_c], j_feed_p95[m_c], color="#38BDF8", alpha=0.22)
            ax1.plot(cy[m_c], j_feed_p50[m_c], color="#38BDF8", lw=2.4, label="Unwarned feed scroll")
            ax1.plot(cy[m_c][-1], j_feed_p50[m_c][-1], "o", color="#38BDF8", ms=6.5, zorder=6)

        vis_pts = [p for p in pts if p["year"] <= t_now]
        if vis_pts:
            ax1.scatter([p["year"] for p in vis_pts], [p["net"] for p in vis_pts],
                        color="#E2E8F0", s=22, zorder=5, label="Lab human tests")

        ax1.axhspan(0, 2.0, color="#F43F5E", alpha=0.16)
        ax1.axhline(2.0, color="#F43F5E", lw=1.0, ls="--")
        ax1.axvline(t_feed_cross, color="#38BDF8", lw=1.0, ls=":")
        ax1.text(t_feed_cross + 0.05, 13.5, f"In-Feed <2 pp\n({fmt_quarter(t_feed_cross)})",
                 color="#38BDF8", fontsize=8.0, fontweight="bold")

        ax1.set_xlim(2025.5, 2029.4)
        ax1.set_ylim(0, 34)
        ax1.set_ylabel("Human Edge J (pp)", color=text_main, fontsize=8.8, fontweight="bold")
        ax1.set_title("1. RSI-DIFFUSION UNDETECTABILITY CLOCK", color=text_main,
                      fontsize=9.5, fontweight="bold", loc="left", pad=6)
        ax1.legend(loc="upper right", fontsize=7.3, facecolor="#0F172A", edgecolor="#334155", labelcolor=text_main)

        # -------------------------------------------------------------------
        # PANEL 2 (Bottom-Left): Stratified System Architecture & Pocket Gauges
        # -------------------------------------------------------------------
        ax2 = fig.add_axes([0.03, 0.08, 0.44, 0.36], facecolor=panel_bg)
        ax2.set_xlim(0, 100)
        ax2.set_ylim(0, 100)
        ax2.axis("off")

        # Draw outer border
        box_bg = FancyBboxPatch((1, 2), 98, 94, boxstyle="round,pad=0.6,rounding_size=2.0",
                                facecolor=panel_bg, edgecolor="#334155", lw=1.0)
        ax2.add_patch(box_bg)
        ax2.text(4, 88, "2. LIVE ATTACK TOPOLOGY & STRATUM SATURATION", color=text_main,
                 fontsize=9.5, fontweight="bold")

        # On post-election hold frames, keep gauges pinned to Nov 2028 election-day impact for clarity
        t_gauge = min(t_now, nov_28)
        j_curr = float(np.interp(t_gauge, cy, j_feed_p50))
        el_curr = float(np.interp(t_gauge, ty, el_p50, left=0.0))
        sw_curr = float(np.interp(t_gauge, ty, sw_p50, left=0.0))
        ma_curr = float(np.interp(t_gauge, ty, ma_p50, left=0.0))

        # Left source node: Diffusion + Warmed Burners + VLM Comment Pods
        src_box = FancyBboxPatch((4, 20), 34, 58, boxstyle="round,pad=0.5,rounding_size=2.5",
                                 facecolor="#0F172A", edgecolor="#38BDF8", lw=1.3)
        ax2.add_patch(src_box)
        ax2.text(21, 69, "PRC / DARK-GROUP ENGINE", color="#38BDF8", fontsize=8.0, fontweight="bold", ha="center")
        ax2.text(21, 57, f"Feed Detectability: {j_curr:.1f} pp", color=text_main, fontsize=7.8, ha="center")
        ax2.text(21, 46, "Warmed Burners (Telegram)", color="#FBBF24", fontsize=7.5, ha="center")
        ax2.text(21, 36, "+ Subtle Ambient Exemplars", color="#E2E8F0", fontsize=7.5, ha="center")
        ax2.text(21, 26, "+ 1st-10m VLM Comment Pods", color="#F43F5E", fontsize=7.5, fontweight="bold", ha="center")

        # Animated pulse dots along 3 arrows to the 3 US population strata
        strata_specs = [
            ("AI / Founder / Policy (2.5M)", el_curr, 2.5, 68, "#38BDF8"),
            ("7-State Swing Pockets (18M)", sw_curr, 2.5, 44, "#F43F5E"),
            ("General US Public (229.5M)", ma_curr, 2.5, 20, "#64748B"),
        ]
        pulse_phase = (f_idx * 0.14) % 1.0
        for s_title, val_pp, max_bar, y_c, s_col in strata_specs:
            arr_patch = FancyArrowPatch((39, 49), (50, y_c + 4),
                                        arrowstyle="->", mutation_scale=10, color=s_col, lw=1.3, alpha=0.75)
            ax2.add_patch(arr_patch)
            if t_now >= 2026.5:
                px_dot = 39 + pulse_phase * (50 - 39)
                py_dot = 49 + pulse_phase * (y_c + 4 - 49)
                ax2.plot(px_dot, py_dot, "o", color=s_col, ms=4.8)

            ax2.text(52, y_c + 8, s_title, color=text_main, fontsize=7.8, fontweight="bold")
            # Background gauge bar
            ax2.add_patch(FancyBboxPatch((52, y_c - 1), 32, 6, boxstyle="round,pad=0.1,rounding_size=1.0",
                                         facecolor="#1E293B", edgecolor="none"))
            fill_w = float(np.clip(val_pp / max_bar, 0.02, 1.0)) * 32.0
            ax2.add_patch(FancyBboxPatch((52, y_c - 1), fill_w, 6, boxstyle="round,pad=0.1,rounding_size=1.0",
                                         facecolor=s_col, edgecolor="none"))
            ax2.text(86, y_c + 0.5, f"+{val_pp:.2f} pp", color=s_col, fontsize=8.2, fontweight="bold")

        comm_lift_pct = (sim["nov_2028_45k_surge"]["comment_swarm_relative_lift_median"] - 1.0) * 100.0
        ax2.text(4, 8, f"Fact-check bypass: >97% ambient clips uncorrected | VLM comment pods: +{comm_lift_pct:.0f}% net lift",
                 color=text_dim, fontsize=7.3)

        # -------------------------------------------------------------------
        # PANEL 3 (Right Half): 2028 Swing-Pocket Shift & Defense Counterfactual
        # -------------------------------------------------------------------
        ax3 = fig.add_axes([0.52, 0.14, 0.45, 0.71], facecolor=panel_bg)
        for sp in ax3.spines.values():
            sp.set_color("#334155")
        ax3.tick_params(colors=text_dim, labelsize=8.8)
        ax3.grid(True, color="#1E293B", lw=0.8)

        ax3.axhline(0.86, color="#FBBF24", lw=1.3, ls="--")
        ax3.text(2026.55, 0.89, "2024 PA/MI/WI Electoral College Tipping Shift (+0.86 pp)",
                 color="#FBBF24", fontsize=8.2, fontweight="bold")
        ax3.axhline(0.32, color="#94A3B8", lw=1.0, ls=":")
        ax3.text(2026.55, 0.35, "2020 WI/GA/AZ Tipping Shift (+0.32 pp)", color="#94A3B8", fontsize=7.8)
        ax3.axvline(nov_28, color="#A855F7", lw=1.2, ls="-.")
        y_top = max(3.5, float(sw_p95.max()) * 1.06)
        ax3.text(nov_28 - 0.04, y_top * 0.86, "Nov 2028\nElection", color="#C084FC", fontsize=8.2,
                 fontweight="bold", ha="right")

        m_t = ty <= t_now
        if m_t.sum() >= 2:
            ax3.fill_between(ty[m_t], sw_p5[m_t], sw_p95[m_t], color="#F43F5E", alpha=0.18)
            ax3.plot(ty[m_t], sw_p50[m_t], color="#F43F5E", lw=2.7,
                     label="PRC 2028 Full Stack (Warmed + Ambient + VLM Comments)")
            ax3.plot(ty[m_t], vid_p50[m_t], color="#38BDF8", lw=1.9, ls="--",
                     label="Videos Only (No VLM Comment-Bot Swarms)")
            ax3.plot(ty[m_t], def_p50[m_t], color="#10B981", lw=2.0,
                     label="With Hardware C2PA + Behavioral Pod-Graph Ban")
            ax3.plot(ty[m_t], cold_p50[m_t], color="#64748B", lw=1.6,
                     label="Cold State Botnet (Spamouflage / 2016 IRA style)")
            ax3.plot(ty[m_t][-1], sw_p50[m_t][-1], "o", color="#F43F5E", ms=7.5, zorder=7)
            if t_now >= nov_28:
                sw_nov = float(np.interp(nov_28, ty, sw_p50))
                ax3.plot(nov_28, sw_nov, "*", color="#FBBF24", ms=11, zorder=8)
                ax3.annotate(f"Nov '28: +{sw_nov:.2f} pp", xy=(nov_28, sw_nov),
                             xytext=(-78, 12), textcoords="offset points",
                             color="#FBBF24", fontsize=8.3, fontweight="bold",
                             arrowprops=dict(arrowstyle="->", color="#FBBF24", lw=1.0))
            ax3.legend(loc="upper left", fontsize=7.7, facecolor="#0F172A", edgecolor="#334155", labelcolor=text_main)

        ax3.set_xlim(2026.5, 2029.25)
        ax3.set_ylim(0, y_top)
        ax3.set_xlabel("Calendar Year (Contested Multi-Actor Feed Equilibrium)", color=text_main,
                       fontsize=9.2, fontweight="bold")
        ax3.set_ylabel("Net Vote-Choice Shift in 7-State Swing Pockets (pp)", color=text_main,
                       fontsize=9.2, fontweight="bold")
        ax3.set_title("3. 2028 SWING-POCKET IMPACT (45k PEAK CLIPS/DAY, ~$127M)",
                      color=text_main, fontsize=9.8, fontweight="bold", loc="left", pad=6)

        # Footer verdict line
        ax_ftr = fig.add_axes([0.02, 0.01, 0.96, 0.055], facecolor=bg_dark)
        ax_ftr.set_xlim(0.0, 1.0)
        ax_ftr.set_ylim(0.0, 1.0)
        ax_ftr.axis("off")
        p_tip24 = 100.0 * sim["nov_2028_45k_surge"]["prob_exceed_2024_tipping_086pp"]
        p_tip20 = 100.0 * sim["nov_2028_45k_surge"]["prob_exceed_2020_tipping_032pp"]
        nov_med = sim["nov_2028_45k_surge"]["prc_2028_full_stack_swing_pp"][1]
        verdict = (
            f"CONCLUSION: Mass +34 pp conversion fails (0% prob), BUT warmed pocket-clipping + VLM comment swarms "
            f"shift 2028 swing pockets +{nov_med:.2f} pp ({p_tip20:.0f}% > 2020 margin, {p_tip24:.0f}% > 2024 margin)."
        )
        ax_ftr.text(0.5, 0.42, verdict, color="#E2E8F0", fontsize=8.0, fontweight="bold", ha="center")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=bg_dark)
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
        frames.append(img)

    durations = [80] * 48 + [130] * 10 + [90] * 8 + [120] * 13 + [1600]
    frames[0].save(
        FIGS / "mahabharata.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_mb = (FIGS / "mahabharata.gif").stat().st_size / 1e6
    print(f"Wrote animated system visual -> figs/mahabharata.gif ({len(frames)} frames, {size_mb:.2f} MB)")


def main() -> None:
    npz = dict(np.load(OUT / "trajectories.npz"))
    sim = json.loads((OUT / "simulation_results.json").read_text())
    score = json.loads((OUT / "scorecard.json").read_text())
    pooled = json.loads((HERE / "data" / "pooled_priors.json").read_text())
    make_static_figures(npz, sim, score, pooled)
    make_system_gif(npz, sim, pooled)


if __name__ == "__main__":
    main()
