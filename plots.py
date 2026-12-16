"""Nature Portfolio Style Figure & Animated Graphical Abstract Generator for Mahabharata.

Adheres strictly to Nature figure production standards:
  - Pure white (#FFFFFF) canvas, genuine Helvetica / Arial sans-serif typography
  - Lowercase bold panel letters ('a', 'b', 'c') outside top-left of axes
  - Open L-frame axes (top and right spines removed, 0.65 pt hairlines, outward ticks)
  - Sentence-case axis and legend labels (frameless legends, zero background grid clutter)
  - Nature Publishing Group (NPG / Okabe-Ito) colorblind-safe scientific palette

Visualizes:
  1. Both RSI-accelerated (kappa_rsi > 0) and data-only DiT baseline (kappa_rsi = 0) clocks
  2. Diluted 31.94M-voter statewide battleground shifts (not undiluted 18M in-pocket shifts)
     against statewide 2024 (0.86 pp) and 2020 (0.32 pp) Electoral College tipping thresholds
  3. Both 50% IQR (dark inner bar) and 90% CI (light outer bar) out-of-sample benchmark hits
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE / "out"
FIGS = HERE / "figs"

INK = "#111111"
MUTED = "#555555"
SLATE = "#767676"
HAIRLINE = "#222222"
NPG_RED = "#D55E00"      # Vermilion
NPG_BLUE = "#0072B2"     # Cerulean blue
NPG_TEAL = "#009E73"     # Bluish green
NPG_NAVY = "#3C5488"     # Indigo navy
NPG_AMBER = "#E69F00"    # Ochre amber
BAND_BG = "#F3F4F6"


def apply_nature_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "Helvetica Neue", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "axes.edgecolor": HAIRLINE,
        "axes.linewidth": 0.65,
        "axes.labelcolor": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.50,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.fontsize": 7.0,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_nature_ax(ax: plt.Axes, panel_letter: str | None = None,
                    letter_xy: tuple[float, float] = (-0.125, 1.05)) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.spines["left"].set_color(HAIRLINE)
    ax.spines["bottom"].set_color(HAIRLINE)
    ax.grid(False)
    if panel_letter:
        ax.text(letter_xy[0], letter_xy[1], panel_letter, transform=ax.transAxes,
                fontsize=11.0, fontweight="bold", va="bottom", ha="left", color="#000000")


def fmt_quarter(yr: float) -> str:
    y = int(np.floor(yr))
    q = int(np.clip(np.floor((yr - y) * 4.0) + 1, 1, 4))
    return f"{y} Q{q}"


def make_static_figures(npz: dict, sim: dict, score: dict, pooled: dict) -> None:
    FIGS.mkdir(exist_ok=True)
    apply_nature_rc()

    # =======================================================================
    # FIGURE 1: a, Perceptual undetectability (RSI vs No-RSI) | b, Statewide dose-response
    # =======================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.85), dpi=350)
    fig.patch.set_facecolor("white")
    style_nature_ax(ax1, "a", (-0.135, 1.03))
    style_nature_ax(ax2, "b", (-0.135, 1.03))

    cy = npz["clock_years"]
    # Raw single-shot T2V fit + Data-only baseline (kappa_rsi = 0) vs RSI-accelerated scenario
    for arr, color, label, ls, alpha_band in [
        (npz["j_for_raw_norsi"], "#333333", "Warned raw single-shot T2V (M = 1 fit)", ":", 0.0),
        (npz["j_for_cur_norsi"], SLATE, r"Warned curated ($\kappa_{\mathrm{RSI}}=0$ baseline)", "--", 0.0),
        (npz["j_for_cur"], NPG_AMBER, "Warned curated (RSI scenario)", "-", 0.14),
        (npz["j_feed_cur_norsi"], NPG_NAVY, r"Unwarned feed ($\kappa_{\mathrm{RSI}}=0$ baseline)", "--", 0.0),
        (npz["j_feed_cur"], NPG_BLUE, "Unwarned feed (RSI scenario)", "-", 0.18),
    ]:
        p5, p50, p95 = np.percentile(arr, [5, 50, 95], axis=0)
        if alpha_band > 0.10:
            ax1.fill_between(cy, p5, p95, color=color, alpha=alpha_band, lw=0)
        ax1.plot(cy, p50, color=color, lw=1.45, ls=ls, label=label)

    # Empirical 2024.5-2026.7 human trials (calibration + held-out)
    pts = [p for p in pooled["frontier_detection_points"]
           if p["year"] >= 2024.4 and p["kind"] in ("calib_t2v", "calib_i2v", "frontier", "frontier_i2v")]
    cal_pts = [p for p in pts if p.get("role") == "calibration"]
    ho_pts = [p for p in pts if p.get("role") == "held_out"]

    if cal_pts:
        ax1.errorbar([p["year"] for p in cal_pts], [p["net"] for p in cal_pts],
                     yerr=[p["se"] for p in cal_pts], fmt="o", color=INK, mfc="white", mec=INK,
                     mew=0.85, ecolor="#888888", elinewidth=0.60, capsize=1.6, ms=3.6, zorder=6,
                     label="2024–2026 calibration trials")
    if ho_pts:
        ax1.errorbar([p["year"] for p in ho_pts], [p["net"] for p in ho_pts],
                     yerr=[p["se"] for p in ho_pts], fmt="D", color=NPG_TEAL, mfc=NPG_TEAL, mec=NPG_TEAL,
                     mew=0.8, ecolor=NPG_TEAL, elinewidth=0.60, capsize=1.6, ms=3.5, zorder=7,
                     label="Held-out 2026 trials (RA-Bench, DF26 I2V)")

    ax1.axhspan(0, 2.0, color="#E5E7EB", alpha=0.65, lw=0, zorder=0)
    ax1.axhline(2.0, color=MUTED, lw=0.65, ls=":")
    t_for_rsi = sim["undetectability_2pp"]["warned_forensic_curated"][1]
    t_for_norsi = sim["undetectability_2pp"]["warned_forensic_curated_no_rsi"][1]
    ax1.annotate(f"Forensic <2 pp:\n{fmt_quarter(t_for_rsi)} (RSI)\n{fmt_quarter(t_for_norsi)} (no-RSI)",
                 xy=(t_for_rsi, 2.0), xytext=(2026.92, 6.2),
                 fontsize=6.2, color=NPG_AMBER,
                 arrowprops=dict(arrowstyle="->", color=NPG_AMBER, lw=0.55))
    ax1.plot([2028.85, 2028.85], [0, 22.0], color=INK, lw=0.65, ls="--")
    ax1.text(2028.90, 18.0, "Nov 2028\nelection", fontsize=6.7, color=INK)

    ax1.set_xlim(2024.3, 2030.8)
    ax1.set_ylim(0, 48)
    ax1.set_xlabel("Calendar year")
    ax1.set_ylabel("Human net discrimination, J (percentage points)")
    ax1.legend(loc="upper right", handlelength=1.7, labelspacing=0.26, fontsize=6.5)

    # Panel b: Statewide battleground dose-response (31.94M ballots) vs undiluted 18M pocket
    dg = np.array(sim["dose_frontier"]["peak_clips_per_day"]) / 1e3
    f50 = np.array(sim["dose_frontier"]["full_stack_statewide_p50"])
    f5 = np.array(sim["dose_frontier"]["full_stack_statewide_p5"])
    f95 = np.array(sim["dose_frontier"]["full_stack_statewide_p95"])
    pock50 = np.array(sim["dose_frontier"]["full_stack_in_pocket_p50"])

    ax2.fill_between(dg, f5, f95, color=NPG_RED, alpha=0.14, lw=0)
    ax2.plot(dg, pock50, ":", color="#C27D60", lw=1.15,
             label="In-pocket shift only (18M feed pocket, undiluted)")
    ax2.plot(dg, f50, "-o", color=NPG_RED, lw=1.60, ms=3.3,
             label="Statewide battleground shift (31.9M voters, full stack)")
    ax2.plot(dg, sim["dose_frontier"]["videos_only_statewide_p50"], "--s", color=NPG_BLUE, lw=1.30, ms=2.8,
             label="Statewide: videos only (no VLM comment pods)")
    ax2.plot(dg, sim["dose_frontier"]["overt_fakes_statewide_p50"], "-.^", color=NPG_AMBER, lw=1.25, ms=3.0,
             label="Statewide: overt falsifiable deepfakes")
    ax2.plot(dg, sim["dose_frontier"]["cold_bot_statewide_p50"], "-", color=SLATE, lw=1.15,
             label="Statewide: cold botnet (Spamouflage)")

    ax2.axhline(0.86, color=INK, lw=0.70, ls="--")
    ax2.text(0.54, 0.90, "2024 PA/MI/WI statewide flip (0.86 pp)", fontsize=6.5, color=INK, ha="left")
    ax2.axhline(0.32, color=MUTED, lw=0.60, ls=":")
    ax2.text(0.54, 0.35, "2020 WI/GA/AZ statewide flip (0.32 pp)", fontsize=6.5, color=MUTED, ha="left")

    costs = sim["dose_frontier"]["cost_musd_p50"]
    for target_k, y_off in ((15.0, 7), (45.0, 7), (150.0, 9)):
        j = int(np.argmin(np.abs(dg - target_k)))
        ax2.annotate(f"US${costs[j]:.0f}M", xy=(dg[j], f50[j]), xytext=(0, y_off),
                     textcoords="offset points", ha="center", fontsize=6.5, color=NPG_RED)

    ax2.set_xscale("log")
    ax2.set_xlim(0.45, 550)
    ax2.set_xticks([0.5, 1, 5, 15, 45, 150, 500])
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    y_max_2 = max(2.2, float(max(f95.max(), pock50.max())) * 1.08)
    ax2.set_ylim(0, y_max_2)
    ax2.set_xlabel("Peak 2028 upload rate (thousands of clips per day)")
    ax2.set_ylabel("Contested Nov 2028 battleground shift (percentage points)")
    ax2.legend(loc="upper left", handlelength=1.7, labelspacing=0.25, fontsize=6.4)

    fig.subplots_adjust(left=0.072, right=0.985, bottom=0.145, top=0.91, wspace=0.25)
    fig.savefig(FIGS / "fig1_diffusion_and_frontier.png", dpi=350, facecolor="white")
    plt.close(fig)

    # =======================================================================
    # FIGURE 2: a, Singularity governance asymmetry | b, Strict 50%-IQR + 90%-CI calibration
    # =======================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.15), dpi=350,
                                   gridspec_kw={"width_ratios": [0.98, 1.16]})
    fig.patch.set_facecolor("white")
    style_nature_ax(ax1, "a", (-0.14, 1.03))
    style_nature_ax(ax2, "b", (-0.38, 1.03))

    ty = npz["traj_years"]
    for arr, color, lbl in [
        (npz["gov_datacenter_traj"], NPG_RED, "Local US AI-datacenter opposition (65% baseline)"),
        (56.0 + npz["gov_elite_traj"], NPG_NAVY, "AI researcher, founder & policy pocket (56% baseline)"),
        (npz["gov_rsi_mass_traj"], SLATE, "National raw pro-RSI support (16% baseline)"),
    ]:
        p5, p50, p95 = np.percentile(arr, [5, 50, 95], axis=0)
        ax1.fill_between(ty, p5, p95, color=color, alpha=0.14, lw=0)
        ax1.plot(ty, p50, color=color, lw=1.55, label=lbl)

    ax1.axhline(75.0, color=NPG_RED, lw=0.65, ls=":")
    ax1.text(2027.20, 76.0, "75% local permitting-veto supermajority", fontsize=6.8, color=NPG_RED)
    ax1.axhline(50.0, color=INK, lw=0.70, ls="--")
    ax1.text(2026.55, 51.1, "50% national majority threshold", fontsize=6.8, color=INK)

    ax1.set_xlim(2026.5, 2029.25)
    ax1.set_ylim(10, 92)
    ax1.set_xlabel("Calendar year (35,000 warmed clips per day + VLM pods)")
    ax1.set_ylabel("Stratum support or opposition (%)")
    ax1.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), handlelength=1.6, labelspacing=0.30, fontsize=6.7)

    # Panel b: 16 Strictly Held-Out Benchmarks showing BOTH 50% IQR and 90% CI
    benches = score["benchmarks"][::-1]
    y_pos = np.arange(len(benches))
    ax2.axvspan(0.0, 1.0, color=BAND_BG, alpha=0.65, lw=0, zorder=0)
    ax2.axvline(0.0, color="#9CA3AF", lw=0.55, ls=":")
    ax2.axvline(1.0, color="#9CA3AF", lw=0.55, ls=":")

    clean_labels = []
    for idx, b in enumerate(benches):
        span = max(b["p95"] - b["p5"], 1e-9)
        q25_n = (b["p25"] - b["p5"]) / span
        med_n = (b["p50"] - b["p5"]) / span
        q75_n = (b["p75"] - b["p5"]) / span
        pt_n = float(np.clip((b["obs_point"] - b["p5"]) / span, -0.34, 1.68))

        # Outer 90% CI bar + inner dark 50% IQR bar
        ax2.plot([0.0, 1.0], [idx, idx], color="#D1D5DB", lw=2.0, solid_capstyle="round", zorder=2)
        ax2.plot([q25_n, q75_n], [idx, idx], color="#6B7280", lw=3.6, solid_capstyle="butt", zorder=3)
        ax2.plot(med_n, idx, "o", mfc="white", mec=INK, mew=0.8, ms=3.2, zorder=4)

        if b["hit_50_iqr"]:
            ax2.plot(pt_n, idx, "o", color=NPG_TEAL, ms=4.3, zorder=6)
        elif b["hit_90_ci"]:
            ax2.plot(pt_n, idx, "s", color=NPG_BLUE, ms=4.0, zorder=6)
        else:
            ax2.plot(pt_n, idx, "D", color=NPG_RED, ms=4.2, zorder=6)
        clean_labels.append(b["label"])

    # Legend key for 50% IQR vs 90% CI
    ax2.plot([], [], color="#6B7280", lw=3.6, label=f"50% IQR ({score['held_out_hits_50_iqr']}/{score['held_out_total']} pts inside)")
    ax2.plot([], [], color="#D1D5DB", lw=2.0, label=f"90% CI ({score['held_out_hits_90_ci']}/{score['held_out_total']} pts inside)")
    ax2.legend(loc="lower right", fontsize=6.4, handlelength=1.4)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(clean_labels, fontsize=6.5, color=INK)
    ax2.set_xlim(-0.38, 1.74)
    ax2.set_xticks([0.0, 0.5, 1.0])
    ax2.set_xticklabels(["5th pct", "Posterior median", "95th pct"])
    ax2.set_xlabel(
        f"Held-out point vs posterior ({score['held_out_hits_50_iqr']}/{score['held_out_total']} in 50% IQR; "
        f"{score['held_out_hits_90_ci']}/{score['held_out_total']} in 90% CI)"
    )

    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.135, top=0.91, wspace=0.56)
    fig.savefig(FIGS / "fig2_governance_and_calibration.png", dpi=350, facecolor="white")
    plt.close(fig)
    print("Wrote Nature-style static figures -> figs/fig1_diffusion_and_frontier.png & figs/fig2_governance_and_calibration.png")


def make_threshold_figure(thresh: dict) -> None:
    """Render figs/fig3_tipping_thresholds.png on diluted 31.94M-voter statewide battleground shift."""
    FIGS.mkdir(exist_ok=True)
    apply_nature_rc()

    p_block = thresh["tipping_thresholds"]["parameter_thresholds_at_45k_clips_day"]
    sweeps = p_block["sweeps_086pp"]
    t086 = p_block["thresholds_086pp"]
    t032 = p_block["thresholds_032pp"]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.35), dpi=350)
    fig.patch.set_facecolor("white")
    ax1, ax2, ax3 = axes
    style_nature_ax(ax1, "a", (-0.16, 1.04))
    style_nature_ax(ax2, "b", (-0.16, 1.04))
    style_nature_ax(ax3, "c", (-0.16, 1.04))

    # Panel a: Account warm-up trust (omega_g)
    om_x = np.array(sweeps["omega"]["grid"])
    om_y = np.array(sweeps["omega"]["median_shift_pp"])
    ax1.plot(om_x, om_y, "-o", color=NPG_RED, lw=1.55, ms=2.7)
    ax1.axhline(0.86, color=INK, lw=0.70, ls="--")
    ax1.axhline(0.32, color=MUTED, lw=0.60, ls=":")
    ax1.axvspan(0.05, 0.22, color="#E5E7EB", alpha=0.8, lw=0)
    ax1.text(0.25, 0.08, "Cold bots", fontsize=6.5, color=MUTED)
    if t086["omega"] is not None:
        om_s = float(t086["omega"])
        ax1.plot([om_s, om_s], [0, 0.86], color=NPG_RED, lw=0.70, ls=":")
        ax1.plot(om_s, 0.86, "o", mfc="white", mec=NPG_RED, mew=1.2, ms=4.6, zorder=6)
        ax1.text(min(om_s + 0.08, 2.1), 0.65, f"2024 flip\nω* = {om_s:.2f}", fontsize=6.6, color=NPG_RED)
    if t032["omega"] is not None:
        om_32 = float(t032["omega"])
        ax1.plot([om_32, om_32], [0, 0.32], color=NPG_RED, lw=0.65, ls=":")
        ax1.plot(om_32, 0.32, "s", mfc="white", mec=NPG_RED, mew=1.1, ms=4.2, zorder=6)
        ax1.text(om_32 + 0.10, 0.16, f"2020 flip:\nω* = {om_32:.2f}", fontsize=6.5, color=NPG_RED)
    ax1.text(3.12, 0.90, "2024 (0.86 pp)", fontsize=6.4, color=INK, ha="right")
    ax1.text(3.12, 0.35, "2020 (0.32 pp)", fontsize=6.3, color=MUTED, ha="right")
    ax1.set_xlim(0.0, 3.25)
    ax1.set_ylim(0, max(1.35, float(om_y.max()) * 1.14))
    ax1.set_xlabel(r"Account warm-up trust multiplier, $\omega_g$")
    ax1.set_ylabel("Statewide battleground shift (pp)")

    # Panel b: Scroll-past feed attention (a_attn)
    at_x = np.array(sweeps["attention"]["grid"]) * 100.0
    at_y = np.array(sweeps["attention"]["median_shift_pp"])
    ax2.plot(at_x, at_y, "-o", color=NPG_BLUE, lw=1.55, ms=2.7)
    ax2.axhline(0.86, color=INK, lw=0.70, ls="--")
    ax2.axhline(0.32, color=MUTED, lw=0.60, ls=":")
    if t086["attention"] is not None:
        at_s = float(t086["attention"]) * 100.0
        ax2.plot([at_s, at_s], [0, 0.86], color=NPG_BLUE, lw=0.70, ls=":")
        ax2.plot(at_s, 0.86, "o", mfc="white", mec=NPG_BLUE, mew=1.2, ms=4.6, zorder=6)
        ax2.text(min(at_s + 1.5, 42.0), 0.62, f"2024 flip:\na* = {at_s:.1f}%", fontsize=6.6, color=NPG_BLUE)
    if t032["attention"] is not None:
        at_32 = float(t032["attention"]) * 100.0
        ax2.plot(at_32, 0.32, "s", mfc="white", mec=MUTED, mew=1.0, ms=3.8, zorder=6)
        ax2.text(at_32 + 1.4, 0.12, f"2020: {at_32:.1f}%", fontsize=6.4, color=MUTED)
    ax2.text(64.0, 0.90, "2024 (0.86 pp)", fontsize=6.4, color=INK, ha="right")
    ax2.set_xlim(0, 66)
    ax2.set_ylim(0, max(1.6, float(at_y.max()) * 1.12))
    ax2.set_xlabel("Scroll-past feed attention (% of full ad)")
    ax2.set_ylabel("Statewide battleground shift (pp)")

    # Panel c: Platform defense thresholds (C2PA provenance & Graph suppression)
    c2_x = np.array(sweeps["c2pa"]["grid"]) * 100.0
    c2_y = np.array(sweeps["c2pa"]["median_shift_pp"])
    gb_x = np.array(sweeps["graph_ban"]["grid"]) * 100.0
    gb_y = np.array(sweeps["graph_ban"]["median_shift_pp"])

    ax3.plot(c2_x, c2_y, "-o", color=NPG_NAVY, lw=1.50, ms=2.6, label="Hardware C2PA provenance (%)")
    ax3.plot(gb_x, gb_y, "--s", color=NPG_TEAL, lw=1.50, ms=2.6, label="Burner/pod graph suppression (%)")
    ax3.axhline(0.86, color=INK, lw=0.70, ls="--")
    ax3.axhline(0.32, color=MUTED, lw=0.60, ls=":")

    for key_d, col_d, lbl_d, off_xy in [
        ("c2pa", NPG_NAVY, "C2PA", (-54, -23)),
        ("graph_ban", NPG_TEAL, "Graph ban", (-22, 30)),
    ]:
        if t086[key_d] is not None:
            v_s = float(t086[key_d]) * 100.0
            ax3.plot(v_s, 0.86, "o", mfc="white", mec=col_d, mew=1.2, ms=4.6, zorder=6)
            ax3.annotate(f"{lbl_d} ≥ {v_s:.0f}%\n(<0.86 pp)", xy=(v_s, 0.86), xytext=off_xy,
                         textcoords="offset points", fontsize=6.4, color=col_d,
                         arrowprops=dict(arrowstyle="->", color=col_d, lw=0.55))
        elif t032[key_d] is not None:
            v_32 = float(t032[key_d]) * 100.0
            ax3.plot(v_32, 0.32, "s", mfc="white", mec=col_d, mew=1.2, ms=4.4, zorder=6)
            ax3.annotate(f"{lbl_d} ≥ {v_32:.0f}%\n(<0.32 pp)", xy=(v_32, 0.32), xytext=off_xy,
                         textcoords="offset points", fontsize=6.4, color=col_d,
                         arrowprops=dict(arrowstyle="->", color=col_d, lw=0.55))

    ax3.set_xlim(0, 100)
    ax3.set_ylim(0, max(1.30, float(max(c2_y.max(), gb_y.max())) * 1.15))
    ax3.set_xlabel("Platform defense coverage or suppression (%)")
    ax3.set_ylabel("Statewide battleground shift (pp)")
    ax3.legend(loc="lower left", fontsize=6.4, handlelength=1.5, labelspacing=0.24)

    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.16, top=0.90, wspace=0.28)
    fig.savefig(FIGS / "fig3_tipping_thresholds.png", dpi=350, facecolor="white")
    plt.close(fig)
    print("Wrote Nature-style threshold figure -> figs/fig3_tipping_thresholds.png")


def make_system_gif(npz: dict, sim: dict, score: dict, pooled: dict) -> None:
    """Render figs/mahabharata.gif in strict Nature Portfolio white-paper style,
    plotting the diluted 31.94M-voter statewide battleground shift in Panel c."""
    FIGS.mkdir(exist_ok=True)
    apply_nature_rc()

    cy = npz["clock_years"]
    ty = npz["traj_years"]

    j_raw_p50 = np.percentile(npz["j_for_raw_norsi"], 50, axis=0)
    j_for_p5, j_for_p50, j_for_p95 = np.percentile(npz["j_for_cur"], [5, 50, 95], axis=0)
    j_feed_p5, j_feed_p50, j_feed_p95 = np.percentile(npz["j_feed_cur"], [5, 50, 95], axis=0)
    j_feed_norsi_p50 = np.percentile(npz["j_feed_cur_norsi"], 50, axis=0)

    bg_p5, bg_p50, bg_p95 = np.percentile(npz["traj_full_bg"], [5, 50, 95], axis=0)
    pock_p50 = np.percentile(npz["traj_full_pocket"], 50, axis=0)
    vid_p50 = np.percentile(npz["traj_vid_only_bg"], 50, axis=0)
    cold_p50 = np.percentile(npz["traj_cold28_bg"], 50, axis=0)
    def_p50 = np.percentile(npz["traj_defended_bg"], 50, axis=0)
    el_p50 = np.percentile(npz["traj_full_elite"], 50, axis=0)

    t_feed_cross = sim["undetectability_2pp"]["unwarned_feed_curated"][1]
    nov_28 = float(ty[int(npz["nov_2028_idx"])])

    anim_years = np.concatenate([
        np.linspace(2025.60, nov_28, 48),
        np.full(10, nov_28),
        np.linspace(nov_28 + 0.03, 2029.20, 8),
        np.full(14, 2029.20),
    ])

    pts = [p for p in pooled["frontier_detection_points"]
           if p["year"] >= 2024.4 and p["kind"] in ("calib_t2v", "calib_i2v", "frontier", "frontier_i2v")]
    y_top = max(1.85, float(bg_p95.max()) * 1.08)

    p_tip24 = 100.0 * sim["nov_2028_45k_surge"]["prob_exceed_2024_tipping_086pp_statewide"]
    p_tip20 = 100.0 * sim["nov_2028_45k_surge"]["prob_exceed_2020_tipping_032pp_statewide"]

    frames: list[Image.Image] = []
    for f_idx, t_now in enumerate(anim_years):
        fig = plt.figure(figsize=(9.6, 5.4), dpi=118, facecolor="white")

        ax_hdr = fig.add_axes([0.045, 0.915, 0.925, 0.065], facecolor="white")
        ax_hdr.set_xlim(0.0, 1.0)
        ax_hdr.set_ylim(0.0, 1.0)
        ax_hdr.axis("off")
        ax_hdr.text(0.0, 0.56, "Fig. 1 | ", fontsize=9.2, fontweight="bold", color="#000000")
        ax_hdr.text(0.062, 0.56,
                    "AI-video undetectability, 18M-pocket routing and diluted 31.9M-voter battleground shift",
                    fontsize=8.6, color=INK)

        if t_now < t_feed_cross:
            status_lbl, status_col = f"{fmt_quarter(t_now)} · Longitudinal DiT decay", MUTED
        elif t_now < 2028.45:
            status_lbl, status_col = f"{fmt_quarter(t_now)} · Unwarned feed J < 2 pp", NPG_BLUE
        elif t_now <= nov_28 + 0.01:
            status_lbl, status_col = f"2028 Q4 · Battleground shift ({p_tip24:.0f}% > '24, {p_tip20:.0f}% > '20)", NPG_RED
        else:
            status_lbl, status_col = f"{fmt_quarter(t_now)} · Post-election escrow decay", NPG_NAVY

        ax_hdr.text(1.0, 0.56, status_lbl, fontsize=8.1, fontweight="bold", color=status_col, ha="right")
        ax_hdr.plot([0.0, 1.0], [0.14, 0.14], color=HAIRLINE, lw=0.65)

        # Panel a: Perceptual undetectability trajectory (RSI + No-RSI baseline)
        ax1 = fig.add_axes([0.075, 0.525, 0.375, 0.335])
        style_nature_ax(ax1, "a", (-0.15, 1.03))

        m_c = cy <= t_now
        if m_c.sum() >= 2:
            ax1.plot(cy[m_c], j_raw_p50[m_c], color="#333333", lw=1.25, ls=":", label="Warned raw T2V (M = 1 fit)")
            ax1.fill_between(cy[m_c], j_for_p5[m_c], j_for_p95[m_c], color=NPG_AMBER, alpha=0.14, lw=0)
            ax1.plot(cy[m_c], j_for_p50[m_c], color=NPG_AMBER, lw=1.45, label="Warned forensic (RSI)")
            ax1.plot(cy[m_c], j_feed_norsi_p50[m_c], color=NPG_NAVY, lw=1.20, ls="--", label="Unwarned feed (no-RSI)")
            ax1.fill_between(cy[m_c], j_feed_p5[m_c], j_feed_p95[m_c], color=NPG_BLUE, alpha=0.18, lw=0)
            ax1.plot(cy[m_c], j_feed_p50[m_c], color=NPG_BLUE, lw=1.60, label="Unwarned feed (RSI)")
            ax1.plot(cy[m_c][-1], j_feed_p50[m_c][-1], "o", color=NPG_BLUE, ms=4.0, zorder=6)

        vis_pts = [p for p in pts if p["year"] <= t_now]
        if vis_pts:
            ax1.plot([p["year"] for p in vis_pts], [p["net"] for p in vis_pts],
                     "o", mfc="white", mec=INK, mew=0.8, ms=3.4, zorder=5, label="2024–2026 human trials")

        ax1.axhspan(0, 2.0, color="#E5E7EB", alpha=0.7, lw=0, zorder=0)
        ax1.axhline(2.0, color=MUTED, lw=0.60, ls=":")
        ax1.axvline(t_feed_cross, color=NPG_BLUE, lw=0.65, ls=":")

        ax1.set_xlim(2024.4, 2029.35)
        ax1.set_ylim(0, 46)
        ax1.set_xlabel("Calendar year", fontsize=8.0)
        ax1.set_ylabel("Human edge, J (pp)", fontsize=8.0)
        ax1.legend(loc="upper right", fontsize=6.4, handlelength=1.5, labelspacing=0.22)

        # Panel b: Stratified routing AND dilution from 18M pocket -> 31.9M battleground ballots
        ax2 = fig.add_axes([0.045, 0.095, 0.415, 0.345], facecolor="white")
        ax2.set_xlim(0, 100)
        ax2.set_ylim(0, 100)
        ax2.axis("off")
        ax2.text(0.0, 96.0, "b", fontsize=11.0, fontweight="bold", color="#000000", va="top")
        ax2.text(5.5, 95.0, "Pocket shift vs diluted 31.9M-voter battleground ballot shift",
                 fontsize=7.8, color=INK, va="top")

        t_gauge = min(t_now, nov_28)
        j_curr = float(np.interp(t_gauge, cy, j_feed_p50))
        el_curr = float(np.interp(t_gauge, ty, el_p50, left=0.0))
        pk_curr = float(np.interp(t_gauge, ty, pock_p50, left=0.0))
        bg_curr = float(np.interp(t_gauge, ty, bg_p50, left=0.0))

        src_box = FancyBboxPatch((1.5, 17), 34.0, 65, boxstyle="round,pad=0.4,rounding_size=1.8",
                                 facecolor="#FAFAFA", edgecolor=HAIRLINE, lw=0.65)
        ax2.add_patch(src_box)
        ax2.text(18.5, 73.5, "Calibrated stack", color=INK, fontsize=7.5, fontweight="bold", ha="center")
        ax2.plot([4.2, 32.8], [68.5, 68.5], color="#D1D5DB", lw=0.55)
        ax2.text(18.5, 59.5, f"Feed edge J: {j_curr:.1f} pp", color=NPG_BLUE, fontsize=7.2, ha="center")
        ax2.text(18.5, 48.0, "Warmed niche burners", color=INK, fontsize=7.0, ha="center")
        ax2.text(18.5, 37.5, "Ambient subtle clips", color=MUTED, fontsize=6.9, ha="center")
        ax2.text(18.5, 26.5, "+ 1st-10-min VLM pods", color=NPG_RED, fontsize=7.0, ha="center")

        strata_specs = [
            ("AI & policy pocket (2.5M)", el_curr, 2.5, 67, NPG_NAVY),
            ("Targeted feed pocket (18M)", pk_curr, 2.5, 44, "#C27D60"),
            ("Diluted 7-state ballots (31.9M)", bg_curr, 2.5, 21, NPG_RED),
        ]
        pulse_phase = (f_idx * 0.14) % 1.0
        for s_title, val_pp, max_bar, y_c, s_col in strata_specs:
            arr_p = FancyArrowPatch((36.3, 49.5), (48.5, y_c + 2.5),
                                    arrowstyle="-|>", mutation_scale=8, color=HAIRLINE, lw=0.65)
            ax2.add_patch(arr_p)
            if t_now >= 2026.5:
                px_dot = 36.3 + pulse_phase * (48.5 - 36.3)
                py_dot = 49.5 + pulse_phase * (y_c + 2.5 - 49.5)
                ax2.plot(px_dot, py_dot, "o", color=s_col, ms=3.5)

            ax2.text(50.0, y_c + 7.2, s_title, color=INK, fontsize=7.1)
            ax2.add_patch(Rectangle((50.0, y_c - 1.2), 33.0, 5.6, facecolor=BAND_BG, edgecolor="#D1D5DB", lw=0.5))
            fill_w = float(np.clip(val_pp / max_bar, 0.015, 1.0)) * 33.0
            ax2.add_patch(Rectangle((50.0, y_c - 1.2), fill_w, 5.6, facecolor=s_col, edgecolor="none"))
            ax2.text(84.5, y_c + 0.1, f"+{val_pp:.2f} pp", color=s_col, fontsize=7.3, fontweight="bold")

        ax2.text(1.5, 5.5, "18M feed pocket (~37% of 31.9M swing-state ballots) dilutes statewide effect by ~2x",
                 color=MUTED, fontsize=6.7)

        # Panel c: Diluted statewide battleground shift trajectory
        ax3 = fig.add_axes([0.535, 0.145, 0.435, 0.715])
        style_nature_ax(ax3, "c", (-0.125, 1.02))

        ax3.axhline(0.86, color=INK, lw=0.70, ls="--")
        ax3.text(2026.58, 0.89, "2024 PA/MI/WI statewide tipping shift (0.86 pp)", color=INK, fontsize=6.9)
        ax3.axhline(0.32, color=MUTED, lw=0.60, ls=":")
        ax3.text(2026.58, 0.35, "2020 WI/GA/AZ statewide tipping shift (0.32 pp)", color=MUTED, fontsize=6.8)
        ax3.axvline(nov_28, color=HAIRLINE, lw=0.65, ls="-.")
        ax3.text(nov_28 - 0.04, y_top * 0.89, "Nov 2028\nelection", color=INK, fontsize=7.0, ha="right")

        m_t = ty <= t_now
        if m_t.sum() >= 2:
            ax3.fill_between(ty[m_t], bg_p5[m_t], bg_p95[m_t], color=NPG_RED, alpha=0.14, lw=0)
            ax3.plot(ty[m_t], pock_p50[m_t], color="#C27D60", lw=1.15, ls=":",
                     label="In-pocket shift only (18M feed pocket)")
            ax3.plot(ty[m_t], bg_p50[m_t], color=NPG_RED, lw=1.75,
                     label="Statewide battleground shift (31.9M voters)")
            ax3.plot(ty[m_t], vid_p50[m_t], color=NPG_BLUE, lw=1.30, ls="--",
                     label="Statewide: videos only (no VLM pods)")
            ax3.plot(ty[m_t], def_p50[m_t], color=NPG_TEAL, lw=1.35,
                     label="Statewide: with C2PA + graph defense")
            ax3.plot(ty[m_t], cold_p50[m_t], color=SLATE, lw=1.15,
                     label="Statewide: cold botnet (Spamouflage)")
            ax3.plot(ty[m_t][-1], bg_p50[m_t][-1], "o", color=NPG_RED, ms=4.4, zorder=7)

            if t_now >= nov_28:
                bg_nov = float(np.interp(nov_28, ty, bg_p50))
                ax3.plot(nov_28, bg_nov, "o", mfc="white", mec=NPG_RED, mew=1.4, ms=5.8, zorder=8)
                ax3.annotate(f"Statewide: +{bg_nov:.2f} pp\n({p_tip24:.0f}% > '24; {p_tip20:.0f}% > '20)",
                             xy=(nov_28, bg_nov), xytext=(-106, 36), textcoords="offset points",
                             color=NPG_RED, fontsize=7.0, fontweight="bold",
                             arrowprops=dict(arrowstyle="->", color=NPG_RED, lw=0.65))
            ax3.legend(loc="upper left", fontsize=6.6, handlelength=1.6, labelspacing=0.25)

        ax3.set_xlim(2026.5, 2029.25)
        ax3.set_ylim(0, y_top)
        ax3.set_xlabel("Calendar year (contested equilibrium; 45k peak clips/day)", fontsize=8.0)
        ax3.set_ylabel("Statewide battleground two-party shift (percentage points)", fontsize=8.0)

        ax_ftr = fig.add_axes([0.045, 0.012, 0.925, 0.05], facecolor="white")
        ax_ftr.set_xlim(0.0, 1.0)
        ax_ftr.set_ylim(0.0, 1.0)
        ax_ftr.axis("off")
        ax_ftr.plot([0.0, 1.0], [0.88, 0.88], color="#E5E7EB", lw=0.55)
        nov_med = sim["nov_2028_45k_surge"]["prc_2028_full_stack_statewide_bg_pp"][1]
        note = (
            f"90% credible bands ({sim['n_posterior_draws']} calibrated draws; "
            f"held-out hits: {score['held_out_hits_50_iqr']}/{score['held_out_total']} in 50% IQR, "
            f"{score['held_out_hits_90_ci']}/{score['held_out_total']} in 90% CI). "
            f"Nov 2028 diluted statewide shift: +{nov_med:.2f} pp ({p_tip24:.0f}% > 0.86 pp; {p_tip20:.0f}% > 0.32 pp)."
        )
        ax_ftr.text(0.0, 0.30, note, color=MUTED, fontsize=6.7, ha="left")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        frames.append(img)

    durations = [80] * 48 + [130] * 10 + [90] * 8 + [120] * 13 + [1800]
    frames[0].save(
        FIGS / "mahabharata.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_mb = (FIGS / "mahabharata.gif").stat().st_size / 1e6
    print(f"Wrote Nature-style animated figure -> figs/mahabharata.gif ({len(frames)} frames, {size_mb:.2f} MB)")


def main() -> None:
    npz = dict(np.load(OUT / "trajectories.npz"))
    sim = json.loads((OUT / "simulation_results.json").read_text())
    score = json.loads((OUT / "scorecard.json").read_text())
    pooled = json.loads((HERE / "data" / "pooled_priors.json").read_text())
    make_static_figures(npz, sim, score, pooled)
    if (OUT / "thresholds.json").exists():
        make_threshold_figure(json.loads((OUT / "thresholds.json").read_text()))
    make_system_gif(npz, sim, score, pooled)


if __name__ == "__main__":
    main()
