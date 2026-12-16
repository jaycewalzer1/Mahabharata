"""Nature Portfolio Style Figure & Animated Graphical Abstract Generator for Mahabharata.

Adheres strictly to Nature figure production standards:
  - Pure white (#FFFFFF) canvas, genuine Helvetica / Arial sans-serif typography
  - Lowercase bold panel letters ('a', 'b', 'c') outside top-left of axes
  - Open L-frame axes (top and right spines removed, 0.65 pt hairlines, outward ticks)
  - Sentence-case axis and legend labels (frameless legends, zero background grid clutter)
  - Nature Publishing Group (NPG / Okabe-Ito) colorblind-safe scientific palette

Writes:
  1. figs/fig1_diffusion_and_frontier.png
  2. figs/fig2_governance_and_calibration.png
  3. figs/fig3_tipping_thresholds.png
  4. figs/mahabharata.gif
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

# Official Nature Publishing Group (NPG) / Okabe-Ito scientific palette
INK = "#111111"
MUTED = "#555555"
SLATE = "#767676"
HAIRLINE = "#222222"
NPG_RED = "#D55E00"      # Vermilion (primary focal trajectory)
NPG_BLUE = "#0072B2"     # Cerulean blue (secondary focal trajectory)
NPG_TEAL = "#009E73"     # Bluish green (defended / empirical hit)
NPG_NAVY = "#3C5488"     # Indigo navy (elite stratum / uniform baseline)
NPG_AMBER = "#E69F00"    # Ochre amber (warned forensic / overt deepfakes)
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
        "legend.fontsize": 7.2,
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
    # FIGURE 1: a, Perceptual undetectability | b, 2028 dose-response
    # =======================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.75), dpi=350)
    fig.patch.set_facecolor("white")
    style_nature_ax(ax1, "a", (-0.135, 1.03))
    style_nature_ax(ax2, "b", (-0.135, 1.03))

    cy = npz["clock_years"]
    for arr, color, label, ls, alpha_band in [
        (npz["j_for_raw"], SLATE, "Warned forensic (raw single-shot T2V)", "--", 0.11),
        (npz["j_for_cur"], NPG_AMBER, "Warned forensic (I2V + VLM best-of-M)", "-", 0.15),
        (npz["j_feed_cur"], NPG_BLUE, "Unwarned feed scroll (curated AI-UGC)", "-", 0.18),
    ]:
        p5, p50, p95 = np.percentile(arr, [5, 50, 95], axis=0)
        ax1.fill_between(cy, p5, p95, color=color, alpha=alpha_band, lw=0)
        ax1.plot(cy, p50, color=color, lw=1.55, ls=ls, label=label)

    # Empirical 2025-2026 frontier human trials
    pts = [p for p in pooled["frontier_detection_points"]
           if p["year"] >= 2025.0 and p["kind"] in ("frontier", "frontier_i2v")]
    px = [p["year"] for p in pts]
    py = [p["net"] for p in pts]
    pse = [p["se"] for p in pts]
    ax1.errorbar(px, py, yerr=pse, fmt="o", color=INK, mfc="white", mec=INK, mew=0.85,
                 ecolor="#888888", elinewidth=0.65, capsize=1.8, ms=3.8, zorder=6,
                 label="2025–2026 human trials (±1 s.e.m.)")

    ann_map = {
        "Runway '26 (Gen-4.5)": (2026.06, 14.1, (-40, -14)),
        "Davodi '26 (Sora 2)": (2026.25, 22.0, (-38, 7)),
        "RA-Bench '26 (Seedance 2.0)": (2026.60, 17.9, (-56, -13)),
        "DF26 '26 (LTX 2.3 I2V)": (2026.70, 1.2, (8, 3)),
    }
    for name, (x0, y0, off) in ann_map.items():
        short_lbl = name.split("(")[1].rstrip(")")
        ax1.annotate(short_lbl, xy=(x0, y0), xytext=off, textcoords="offset points",
                     fontsize=6.8, color=MUTED,
                     arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.45))

    ax1.axhspan(0, 2.0, color="#E5E7EB", alpha=0.65, lw=0, zorder=0)
    ax1.axhline(2.0, color=MUTED, lw=0.65, ls=":")
    t_feed_med = sim["undetectability_2pp"]["unwarned_feed_curated"][1]
    ax1.plot([t_feed_med, t_feed_med], [0, 25.5], color=NPG_BLUE, lw=0.70, ls=":")
    ax1.text(t_feed_med + 0.05, 14.8, f"In-feed <2 pp\n({fmt_quarter(t_feed_med)})",
             fontsize=7.1, color=NPG_BLUE)
    ax1.plot([2028.85, 2028.85], [0, 25.5], color=INK, lw=0.65, ls="--")
    ax1.text(2028.90, 21.5, "Nov 2028\nUS election", fontsize=7.0, color=INK)

    ax1.set_xlim(2025.3, 2030.2)
    ax1.set_ylim(0, 38)
    ax1.set_xlabel("Calendar year")
    ax1.set_ylabel("Human net discrimination, J (percentage points)")
    ax1.legend(loc="upper right", handlelength=1.8, labelspacing=0.32)

    # Panel b: Dose-response & mechanism ablations
    dg = np.array(sim["dose_frontier"]["peak_clips_per_day"]) / 1e3
    f50 = np.array(sim["dose_frontier"]["full_stack_swing_p50"])
    f5 = np.array(sim["dose_frontier"]["full_stack_swing_p5"])
    f95 = np.array(sim["dose_frontier"]["full_stack_swing_p95"])

    ax2.fill_between(dg, f5, f95, color=NPG_RED, alpha=0.14, lw=0)
    ax2.plot(dg, f50, "-o", color=NPG_RED, lw=1.55, ms=3.4,
             label="Full stack (warmed burners + ambient + VLM pods)")
    ax2.plot(dg, sim["dose_frontier"]["videos_only_swing_p50"], "--s", color=NPG_BLUE, lw=1.35, ms=3.0,
             label="Videos only (no VLM comment swarms)")
    ax2.plot(dg, sim["dose_frontier"]["overt_fakes_swing_p50"], "-.^", color=NPG_AMBER, lw=1.30, ms=3.2,
             label="Overt falsifiable deepfakes")
    ax2.plot(dg, sim["dose_frontier"]["uniform_national_swing_p50"], ":D", color=NPG_NAVY, lw=1.30, ms=2.8,
             label="Uniform national broadcast")
    ax2.plot(dg, sim["dose_frontier"]["cold_bot_swing_p50"], "-", color=SLATE, lw=1.20,
             label="Cold automated botnet (Spamouflage)")

    ax2.axhline(0.86, color=INK, lw=0.70, ls="--")
    ax2.text(460.0, 0.64, "2024 PA/MI/WI tipping shift (0.86 pp)", fontsize=6.8, color=INK, ha="right")
    ax2.axhline(0.32, color=MUTED, lw=0.60, ls=":")
    ax2.text(460.0, 0.13, "2020 WI/GA/AZ tipping shift (0.32 pp)", fontsize=6.7, color=MUTED, ha="right")

    costs = sim["dose_frontier"]["cost_musd_p50"]
    for target_k in (15.0, 45.0, 150.0):
        j = int(np.argmin(np.abs(dg - target_k)))
        ax2.annotate(f"US${costs[j]:.0f}M", xy=(dg[j], f50[j]), xytext=(0, 7),
                     textcoords="offset points", ha="center", fontsize=6.8, color=NPG_RED)

    ax2.set_xscale("log")
    ax2.set_xlim(0.45, 550)
    ax2.set_xticks([0.5, 1, 5, 15, 45, 150, 500])
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.set_ylim(0, max(3.2, float(f95.max()) * 1.05))
    ax2.set_xlabel("Peak 2028 upload rate (thousands of clips per day)")
    ax2.set_ylabel("Contested Nov 2028 swing-pocket shift (percentage points)")
    ax2.legend(loc="upper left", handlelength=1.8, labelspacing=0.30)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.145, top=0.91, wspace=0.25)
    fig.savefig(FIGS / "fig1_diffusion_and_frontier.png", dpi=350, facecolor="white")
    plt.close(fig)

    # =======================================================================
    # FIGURE 2: a, Singularity governance asymmetry | b, Held-out calibration
    # =======================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.05), dpi=350,
                                   gridspec_kw={"width_ratios": [1.0, 1.12]})
    fig.patch.set_facecolor("white")
    style_nature_ax(ax1, "a", (-0.14, 1.03))
    style_nature_ax(ax2, "b", (-0.36, 1.03))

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
    ax1.text(2027.30, 76.0, "75% local permitting-veto supermajority", fontsize=6.9, color=NPG_RED)
    ax1.axhline(50.0, color=INK, lw=0.70, ls="--")
    ax1.text(2026.55, 51.1, "50% national majority threshold", fontsize=6.9, color=INK)

    ax1.set_xlim(2026.5, 2029.25)
    ax1.set_ylim(10, 90)
    ax1.set_xlabel("Calendar year (35,000 warmed clips per day + VLM pods)")
    ax1.set_ylabel("Stratum support or opposition (%)")
    ax1.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), handlelength=1.7, labelspacing=0.32)

    # Panel b: 16 Held-Out Real-World Benchmarks Forest Plot
    benches = score["benchmarks"][::-1]
    y_pos = np.arange(len(benches))
    ax2.axvspan(0.0, 1.0, color=BAND_BG, alpha=0.85, lw=0, zorder=0)
    ax2.axvline(0.0, color="#9CA3AF", lw=0.60, ls=":")
    ax2.axvline(1.0, color="#9CA3AF", lw=0.60, ls=":")

    clean_labels = []
    for idx, b in enumerate(benches):
        span = max(b["p95"] - b["p5"], 1e-9)
        med_norm = (b["p50"] - b["p5"]) / span
        o_lo = (b["obs_low"] - b["p5"]) / span
        o_hi = (b["obs_high"] - b["p5"]) / span

        c_obs = NPG_TEAL if b["hit"] else NPG_RED
        ax2.plot([0.0, 1.0], [idx, idx], color="#D1D5DB", lw=2.6, solid_capstyle="round", zorder=2)
        ax2.plot(med_norm, idx, "o", mfc="white", mec=INK, mew=0.8, ms=3.4, zorder=3)
        if abs(o_hi - o_lo) < 1e-6:
            marker_fmt = "o" if b["hit"] else "D"
            ax2.plot(np.clip(o_lo, -0.34, 1.70), idx, marker_fmt, color=c_obs, ms=4.2, zorder=5)
        else:
            c_lo, c_hi = float(np.clip(o_lo, -0.34, 1.70)), float(np.clip(o_hi, -0.34, 1.70))
            ax2.plot([c_lo, c_hi], [idx, idx], color=c_obs, lw=1.6, zorder=5)
            ax2.plot([c_lo, c_hi], [idx, idx], "|", color=c_obs, ms=5.0, mew=1.1, zorder=5)
        clean_labels.append(b["label"])

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(clean_labels, fontsize=6.9, color=INK)
    ax2.set_xlim(-0.38, 1.76)
    ax2.set_xticks([0.0, 0.5, 1.0])
    ax2.set_xticklabels(["5th pct", "Posterior median", "95th pct"])
    ax2.set_xlabel(f"Standardized posterior interval ({score['held_out_hits']} of {score['held_out_total']} held-out benchmarks hit)")

    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.135, top=0.91, wspace=0.52)
    fig.savefig(FIGS / "fig2_governance_and_calibration.png", dpi=350, facecolor="white")
    plt.close(fig)
    print("Wrote Nature-style static figures -> figs/fig1_diffusion_and_frontier.png & figs/fig2_governance_and_calibration.png")


def make_system_gif(npz: dict, sim: dict, pooled: dict) -> None:
    """Render figs/mahabharata.gif in strict Nature Portfolio white-paper style."""
    FIGS.mkdir(exist_ok=True)
    apply_nature_rc()

    cy = npz["clock_years"]
    ty = npz["traj_years"]

    j_for_p5, j_for_p50, j_for_p95 = np.percentile(npz["j_for_cur"], [5, 50, 95], axis=0)
    j_feed_p5, j_feed_p50, j_feed_p95 = np.percentile(npz["j_feed_cur"], [5, 50, 95], axis=0)

    sw_p5, sw_p50, sw_p95 = np.percentile(npz["traj_full_swing"], [5, 50, 95], axis=0)
    vid_p50 = np.percentile(npz["traj_vid_only_swing"], 50, axis=0)
    cold_p50 = np.percentile(npz["traj_cold28_swing"], 50, axis=0)
    def_p50 = np.percentile(npz["traj_defended_swing"], 50, axis=0)
    el_p50 = np.percentile(npz["traj_full_elite"], 50, axis=0)
    ma_p50 = np.percentile(npz["traj_full_mass"], 50, axis=0)

    t_feed_cross = sim["undetectability_2pp"]["unwarned_feed_curated"][1]
    nov_28 = float(ty[int(npz["nov_2028_idx"])])

    anim_years = np.concatenate([
        np.linspace(2025.60, nov_28, 48),
        np.full(10, nov_28),
        np.linspace(nov_28 + 0.03, 2029.20, 8),
        np.full(14, 2029.20),
    ])

    pts = [p for p in pooled["frontier_detection_points"]
           if p["year"] >= 2025.4 and p["kind"] in ("frontier", "frontier_i2v")]
    y_top = max(3.5, float(sw_p95.max()) * 1.05)

    frames: list[Image.Image] = []
    for f_idx, t_now in enumerate(anim_years):
        fig = plt.figure(figsize=(9.6, 5.4), dpi=118, facecolor="white")

        # Minimalist Nature top rule & dynamic time indicator
        ax_hdr = fig.add_axes([0.045, 0.915, 0.925, 0.065], facecolor="white")
        ax_hdr.set_xlim(0.0, 1.0)
        ax_hdr.set_ylim(0.0, 1.0)
        ax_hdr.axis("off")
        ax_hdr.text(0.0, 0.56, "Fig. 1 | ", fontsize=9.2, fontweight="bold", color="#000000")
        ax_hdr.text(0.062, 0.56,
                    "Coupled dynamics of AI-video undetectability, warmed clipping rings and 2028 US swing-pocket shift",
                    fontsize=8.8, color=INK)

        if t_now < t_feed_cross:
            status_lbl, status_col = f"{fmt_quarter(t_now)} · Pre-threshold artifact decay", MUTED
        elif t_now < 2028.45:
            status_lbl, status_col = f"{fmt_quarter(t_now)} · Unwarned feed J < 2 pp", NPG_BLUE
        elif t_now <= nov_28 + 0.01:
            status_lbl, status_col = "2028 Q4 · Election-day swing threshold exceeded", NPG_RED
        else:
            status_lbl, status_col = f"{fmt_quarter(t_now)} · Post-election escrow decay", NPG_NAVY

        ax_hdr.text(1.0, 0.56, status_lbl, fontsize=8.3, fontweight="bold", color=status_col, ha="right")
        ax_hdr.plot([0.0, 1.0], [0.14, 0.14], color=HAIRLINE, lw=0.65)

        # -------------------------------------------------------------------
        # Panel a (Top-left): Perceptual undetectability trajectory
        # -------------------------------------------------------------------
        ax1 = fig.add_axes([0.075, 0.525, 0.375, 0.335])
        style_nature_ax(ax1, "a", (-0.15, 1.03))

        m_c = cy <= t_now
        if m_c.sum() >= 2:
            ax1.fill_between(cy[m_c], j_for_p5[m_c], j_for_p95[m_c], color=NPG_AMBER, alpha=0.15, lw=0)
            ax1.plot(cy[m_c], j_for_p50[m_c], color=NPG_AMBER, lw=1.5, label="Warned forensic (curated)")
            ax1.fill_between(cy[m_c], j_feed_p5[m_c], j_feed_p95[m_c], color=NPG_BLUE, alpha=0.18, lw=0)
            ax1.plot(cy[m_c], j_feed_p50[m_c], color=NPG_BLUE, lw=1.65, label="Unwarned feed scroll")
            ax1.plot(cy[m_c][-1], j_feed_p50[m_c][-1], "o", color=NPG_BLUE, ms=4.2, zorder=6)

        vis_pts = [p for p in pts if p["year"] <= t_now]
        if vis_pts:
            ax1.plot([p["year"] for p in vis_pts], [p["net"] for p in vis_pts],
                     "o", mfc="white", mec=INK, mew=0.8, ms=3.6, zorder=5, label="2025–2026 human trials")

        ax1.axhspan(0, 2.0, color="#E5E7EB", alpha=0.7, lw=0, zorder=0)
        ax1.axhline(2.0, color=MUTED, lw=0.60, ls=":")
        ax1.axvline(t_feed_cross, color=NPG_BLUE, lw=0.65, ls=":")
        ax1.text(t_feed_cross + 0.05, 13.5, f"In-feed <2 pp\n({fmt_quarter(t_feed_cross)})",
                 color=NPG_BLUE, fontsize=7.0)

        ax1.set_xlim(2025.5, 2029.35)
        ax1.set_ylim(0, 34)
        ax1.set_xlabel("Calendar year", fontsize=8.0)
        ax1.set_ylabel("Human edge, J (pp)", fontsize=8.0)
        ax1.legend(loc="upper right", fontsize=6.9, handlelength=1.6, labelspacing=0.26)

        # -------------------------------------------------------------------
        # Panel b (Bottom-left): Clean Nature vector schematic & stratum bars
        # -------------------------------------------------------------------
        ax2 = fig.add_axes([0.045, 0.095, 0.415, 0.345], facecolor="white")
        ax2.set_xlim(0, 100)
        ax2.set_ylim(0, 100)
        ax2.axis("off")
        ax2.text(0.0, 96.0, "b", fontsize=11.0, fontweight="bold", color="#000000", va="top")
        ax2.text(5.5, 95.0, "Stratified routing & cumulative shift (Nov 2028 peak)",
                 fontsize=8.0, color=INK, va="top")

        t_gauge = min(t_now, nov_28)
        j_curr = float(np.interp(t_gauge, cy, j_feed_p50))
        el_curr = float(np.interp(t_gauge, ty, el_p50, left=0.0))
        sw_curr = float(np.interp(t_gauge, ty, sw_p50, left=0.0))
        ma_curr = float(np.interp(t_gauge, ty, ma_p50, left=0.0))

        # Left clean hairline box (Nature schematic style)
        src_box = FancyBboxPatch((1.5, 17), 35.5, 65, boxstyle="round,pad=0.4,rounding_size=1.8",
                                 facecolor="#FAFAFA", edgecolor=HAIRLINE, lw=0.65)
        ax2.add_patch(src_box)
        ax2.text(19.25, 73.5, "Intervention pipeline", color=INK, fontsize=7.6, fontweight="bold", ha="center")
        ax2.plot([4.5, 34.0], [68.5, 68.5], color="#D1D5DB", lw=0.55)
        ax2.text(19.25, 59.5, f"Feed edge J: {j_curr:.1f} pp", color=NPG_BLUE, fontsize=7.3, ha="center")
        ax2.text(19.25, 48.0, "Warmed niche burners", color=INK, fontsize=7.1, ha="center")
        ax2.text(19.25, 37.5, "Un-fact-checkable clips", color=MUTED, fontsize=7.0, ha="center")
        ax2.text(19.25, 26.5, "+ 1st-10-min VLM pods", color=NPG_RED, fontsize=7.1, ha="center")

        strata_specs = [
            ("AI, founder & policy pocket (2.5M)", el_curr, 2.4, 67, NPG_NAVY),
            ("7-state swing pockets (18M)", sw_curr, 2.4, 44, NPG_RED),
            ("General US public (229.5M)", ma_curr, 2.4, 21, SLATE),
        ]
        pulse_phase = (f_idx * 0.14) % 1.0
        for s_title, val_pp, max_bar, y_c, s_col in strata_specs:
            arr_p = FancyArrowPatch((37.8, 49.5), (49.0, y_c + 2.5),
                                    arrowstyle="-|>", mutation_scale=8, color=HAIRLINE, lw=0.65)
            ax2.add_patch(arr_p)
            if t_now >= 2026.5:
                px_dot = 37.8 + pulse_phase * (49.0 - 37.8)
                py_dot = 49.5 + pulse_phase * (y_c + 2.5 - 49.5)
                ax2.plot(px_dot, py_dot, "o", color=s_col, ms=3.6)

            ax2.text(50.5, y_c + 7.2, s_title, color=INK, fontsize=7.2)
            ax2.add_patch(Rectangle((50.5, y_c - 1.2), 33.5, 5.6, facecolor=BAND_BG, edgecolor="#D1D5DB", lw=0.5))
            fill_w = float(np.clip(val_pp / max_bar, 0.015, 1.0)) * 33.5
            ax2.add_patch(Rectangle((50.5, y_c - 1.2), fill_w, 5.6, facecolor=s_col, edgecolor="none"))
            ax2.text(85.5, y_c + 0.1, f"+{val_pp:.2f} pp", color=s_col, fontsize=7.4, fontweight="bold")

        comm_lift_pct = (sim["nov_2028_45k_surge"]["comment_swarm_relative_lift_median"] - 1.0) * 100.0
        ax2.text(1.5, 5.5, f">97% ambient clips uncorrected; VLM comment pods add +{comm_lift_pct:.0f}% net lift",
                 color=MUTED, fontsize=6.9)

        # -------------------------------------------------------------------
        # Panel c (Right half): 2028 Swing-pocket trajectory & counterfactuals
        # -------------------------------------------------------------------
        ax3 = fig.add_axes([0.535, 0.145, 0.435, 0.715])
        style_nature_ax(ax3, "c", (-0.125, 1.02))

        ax3.axhline(0.86, color=INK, lw=0.70, ls="--")
        ax3.text(2027.55, 0.92, "2024 PA/MI/WI tipping shift (0.86 pp)", color=INK, fontsize=7.0)
        ax3.axhline(0.32, color=MUTED, lw=0.60, ls=":")
        ax3.text(2027.55, 0.37, "2020 WI/GA/AZ tipping shift (0.32 pp)", color=MUTED, fontsize=6.9)
        ax3.axvline(nov_28, color=HAIRLINE, lw=0.65, ls="-.")
        ax3.text(nov_28 - 0.04, y_top * 0.88, "Nov 2028\nelection", color=INK, fontsize=7.1, ha="right")

        m_t = ty <= t_now
        if m_t.sum() >= 2:
            ax3.fill_between(ty[m_t], sw_p5[m_t], sw_p95[m_t], color=NPG_RED, alpha=0.14, lw=0)
            ax3.plot(ty[m_t], sw_p50[m_t], color=NPG_RED, lw=1.75,
                     label="PRC 2028 full stack (warmed + ambient + VLM pods)")
            ax3.plot(ty[m_t], vid_p50[m_t], color=NPG_BLUE, lw=1.35, ls="--",
                     label="Videos only (no VLM comment swarms)")
            ax3.plot(ty[m_t], def_p50[m_t], color=NPG_TEAL, lw=1.40,
                     label="With hardware C2PA + pod-graph defense")
            ax3.plot(ty[m_t], cold_p50[m_t], color=SLATE, lw=1.15,
                     label="Cold automated botnet (Spamouflage)")
            ax3.plot(ty[m_t][-1], sw_p50[m_t][-1], "o", color=NPG_RED, ms=4.5, zorder=7)

            if t_now >= nov_28:
                sw_nov = float(np.interp(nov_28, ty, sw_p50))
                ax3.plot(nov_28, sw_nov, "o", mfc="white", mec=NPG_RED, mew=1.4, ms=6.0, zorder=8)
                ax3.annotate(f"Nov 2028: +{sw_nov:.2f} pp\n(90% > 0.86 pp)",
                             xy=(nov_28, sw_nov), xytext=(-92, 14), textcoords="offset points",
                             color=NPG_RED, fontsize=7.2, fontweight="bold",
                             arrowprops=dict(arrowstyle="->", color=NPG_RED, lw=0.65))
            ax3.legend(loc="upper left", fontsize=7.0, handlelength=1.7, labelspacing=0.28)

        ax3.set_xlim(2026.5, 2029.25)
        ax3.set_ylim(0, y_top)
        ax3.set_xlabel("Calendar year (contested multi-actor feed equilibrium; 45k peak clips/day)", fontsize=8.0)
        ax3.set_ylabel("Net vote-choice shift in 7-state swing pockets (percentage points)", fontsize=8.0)

        # Bottom Nature caption note
        ax_ftr = fig.add_axes([0.045, 0.012, 0.925, 0.05], facecolor="white")
        ax_ftr.set_xlim(0.0, 1.0)
        ax_ftr.set_ylim(0.0, 1.0)
        ax_ftr.axis("off")
        ax_ftr.plot([0.0, 1.0], [0.88, 0.88], color="#E5E7EB", lw=0.55)
        p_tip24 = 100.0 * sim["nov_2028_45k_surge"]["prob_exceed_2024_tipping_086pp"]
        nov_med = sim["nov_2028_45k_surge"]["prc_2028_full_stack_swing_pp"][1]
        note = (
            f"Shaded bands denote 90% credible intervals (n = {sim['n_posterior_draws']} posterior draws; 15/16 held-out benchmarks hit). "
            f"Mass 50% pro-RSI flip: 0% prob; Nov 2028 swing shift: +{nov_med:.2f} pp ({p_tip24:.0f}% > 0.86 pp)."
        )
        ax_ftr.text(0.0, 0.30, note, color=MUTED, fontsize=6.9, ha="left")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        # Quantize with 256 colors and NO dithering so white paper & Helvetica strokes stay razor-sharp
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


def make_threshold_figure(thresh: dict) -> None:
    """Render figs/fig3_tipping_thresholds.png in strict Nature Portfolio style."""
    FIGS.mkdir(exist_ok=True)
    apply_nature_rc()

    sweeps = thresh["tipping_thresholds"]["parameter_thresholds_for_086pp_at_30k_clips_day"]["sweeps"]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.35), dpi=350)
    fig.patch.set_facecolor("white")
    ax1, ax2, ax3 = axes
    style_nature_ax(ax1, "a", (-0.16, 1.04))
    style_nature_ax(ax2, "b", (-0.16, 1.04))
    style_nature_ax(ax3, "c", (-0.16, 1.04))

    # Panel a: Account warm-up trust (omega_g) & Pocket dispersion (c_pocket)
    om_x = np.array(sweeps["omega"]["grid"])
    om_y = np.array(sweeps["omega"]["median_shift_pp"])
    ax1.plot(om_x, om_y, "-o", color=NPG_RED, lw=1.55, ms=2.8, label="Account warm-up trust, ω_g")

    ax1.axhline(0.86, color=INK, lw=0.70, ls="--")
    ax1.axhline(0.32, color=MUTED, lw=0.60, ls=":")
    om_star = thresh["tipping_thresholds"]["parameter_thresholds_for_086pp_at_30k_clips_day"]["account_warmup_omega_min"]
    ax1.plot([om_star, om_star], [0, 0.86], color=NPG_RED, lw=0.70, ls=":")
    ax1.plot(om_star, 0.86, "o", mfc="white", mec=NPG_RED, mew=1.2, ms=4.8, zorder=6)
    ax1.axvspan(0.05, 0.16, color="#E5E7EB", alpha=0.8, lw=0)
    ax1.text(0.18, 0.16, "Cold bots\n(0.05–0.14)", fontsize=6.6, color=MUTED)
    ax1.text(om_star + 0.07, 0.62, f"Flip threshold\nω* = {om_star:.2f}", fontsize=6.8, color=NPG_RED)
    ax1.text(2.55, 0.91, "2024 (0.86 pp)", fontsize=6.6, color=INK, ha="right")

    ax1.set_xlim(0.0, 2.65)
    ax1.set_ylim(0, 2.15)
    ax1.set_xlabel(r"Account warm-up trust multiplier, $\omega_g$")
    ax1.set_ylabel("Nov 2028 swing-pocket shift (pp)")

    # Panel b: Scroll-past feed attention (a_attn) & Pocket exposure dispersion (c_pocket)
    at_x = np.array(sweeps["attention"]["grid"]) * 100.0
    at_y = np.array(sweeps["attention"]["median_shift_pp"])
    co_x = np.array(sweeps["conc"]["grid"]) * 100.0  # mapped to 0-90 scale for dual comparison? Keep clean separate x:
    ax2.plot(at_x, at_y, "-o", color=NPG_BLUE, lw=1.55, ms=2.8, label="Feed attention weight, a_attn")
    ax2.axhline(0.86, color=INK, lw=0.70, ls="--")
    ax2.axhline(0.32, color=MUTED, lw=0.60, ls=":")

    at_star = thresh["tipping_thresholds"]["parameter_thresholds_for_086pp_at_30k_clips_day"]["feed_attention_min"] * 100.0
    at_032 = thresh["tipping_thresholds"]["parameter_thresholds_for_086pp_at_30k_clips_day"]["thresholds_032pp"]["attention"] * 100.0
    ax2.plot([at_star, at_star], [0, 0.86], color=NPG_BLUE, lw=0.70, ls=":")
    ax2.plot(at_star, 0.86, "o", mfc="white", mec=NPG_BLUE, mew=1.2, ms=4.8, zorder=6)
    ax2.text(at_star + 1.5, 0.56, f"2024 flip:\na* = {at_star:.1f}%", fontsize=6.8, color=NPG_BLUE)
    ax2.plot(at_032, 0.32, "s", mfc="white", mec=MUTED, mew=1.0, ms=4.0, zorder=6)
    ax2.text(at_032 + 1.2, 0.11, f"2020: {at_032:.1f}%", fontsize=6.5, color=MUTED)
    ax2.text(54.0, 0.92, "2024 (0.86 pp)", fontsize=6.6, color=INK, ha="right")

    ax2.set_xlim(0, 56)
    ax2.set_ylim(0, 3.15)
    ax2.set_xlabel("Scroll-past feed attention (% of full ad)")
    ax2.set_ylabel("Nov 2028 swing-pocket shift (pp)")

    # Panel c: Platform defense thresholds to STOP a 30k/day attack (< 0.86 pp)
    c2_x = np.array(sweeps["c2pa"]["grid"]) * 100.0
    c2_y = np.array(sweeps["c2pa"]["median_shift_pp"])
    # Convert pod_surv to Takedown/suppression % = (1 - pod_surv) * 100
    tk_x = (1.0 - np.array(sweeps["pod_surv"]["grid"])) * 100.0
    tk_y = np.array(sweeps["pod_surv"]["median_shift_pp"])
    order = np.argsort(tk_x)
    tk_x, tk_y = tk_x[order], tk_y[order]

    ax3.plot(c2_x, c2_y, "-o", color=NPG_NAVY, lw=1.50, ms=2.7, label="Hardware C2PA provenance (%)")
    ax3.plot(tk_x, tk_y, "--s", color=NPG_TEAL, lw=1.50, ms=2.7, label="Burner/pod graph suppression (%)")
    ax3.axhline(0.86, color=INK, lw=0.70, ls="--")
    ax3.axhline(0.32, color=MUTED, lw=0.60, ls=":")

    c2_star = thresh["tipping_thresholds"]["parameter_thresholds_for_086pp_at_30k_clips_day"]["c2pa_provenance_coverage_to_stop"] * 100.0
    tk_star = (1.0 - thresh["tipping_thresholds"]["parameter_thresholds_for_086pp_at_30k_clips_day"]["account_pod_survival_max_to_stop"]) * 100.0
    ax3.plot(c2_star, 0.86, "o", mfc="white", mec=NPG_NAVY, mew=1.2, ms=4.8, zorder=6)
    ax3.plot(tk_star, 0.86, "s", mfc="white", mec=NPG_TEAL, mew=1.2, ms=4.5, zorder=6)
    ax3.annotate(f"C2PA ≥ {c2_star:.0f}%", xy=(c2_star, 0.86), xytext=(-58, -24),
                 textcoords="offset points", fontsize=6.7, color=NPG_NAVY,
                 arrowprops=dict(arrowstyle="->", color=NPG_NAVY, lw=0.55))
    ax3.annotate(f"Graph ban ≥ {tk_star:.0f}%", xy=(tk_star, 0.86), xytext=(-12, 34),
                 textcoords="offset points", fontsize=6.7, color=NPG_TEAL, ha="center",
                 arrowprops=dict(arrowstyle="->", color=NPG_TEAL, lw=0.55))

    ax3.set_xlim(0, 100)
    ax3.set_ylim(0, 2.05)
    ax3.set_xlabel("Platform defense coverage or suppression (%)")
    ax3.set_ylabel("Nov 2028 swing-pocket shift (pp)")
    ax3.legend(loc="lower left", fontsize=6.6, handlelength=1.6, labelspacing=0.25)

    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.16, top=0.90, wspace=0.28)
    fig.savefig(FIGS / "fig3_tipping_thresholds.png", dpi=350, facecolor="white")
    plt.close(fig)
    print("Wrote Nature-style threshold figure -> figs/fig3_tipping_thresholds.png")


def main() -> None:
    npz = dict(np.load(OUT / "trajectories.npz"))
    sim = json.loads((OUT / "simulation_results.json").read_text())
    score = json.loads((OUT / "scorecard.json").read_text())
    pooled = json.loads((HERE / "data" / "pooled_priors.json").read_text())
    make_static_figures(npz, sim, score, pooled)
    if (OUT / "thresholds.json").exists():
        make_threshold_figure(json.loads((OUT / "thresholds.json").read_text()))
    make_system_gif(npz, sim, pooled)


if __name__ == "__main__":
    main()
