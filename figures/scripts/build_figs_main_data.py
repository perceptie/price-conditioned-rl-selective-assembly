"""Build ALL 8 main-paper vector data figures (Figs. 3, 5, 6, 7, 8, 9, 10, 11) for JIMS.

Follows locked options from SELECTED_FIGURE_SPECS.md:
  Fig. 3  (3A): 174 x 72 mm  — Thm 6 MPFR paired-endpoint bounds + finite-budget paradox
  Fig. 5  (5A): 174 x 100 mm — 4-column shared-regime forest plot (16 regimes x 2 comparators x Q/Y)
  Fig. 6  (6A): 174 x 78 mm  — Fixed-state 0-2Gamma dose-response + 2x2 action/priority interaction
  Fig. 7  (7A): 84 x 72 mm   — E6-Causal 9-row grouped forest plot (sensor16, O/H/F)
  Fig. 8  (8A): 174 x 84 mm  — 1,440 s continuous campaign disturbance, shadow prices, Q & WIP
  Fig. 9  (9A): 174 x 78 mm  — Side-by-side 12s & 8s annotated diverging capacity heatmaps
  Fig. 10 (10B): 174 x 92 mm — 2x4 engine x regime faceted empirical Pareto clouds
  Fig. 11 (11A): 84 x 76 mm  — Horizontal 3-quantile p50/p95/p99 real-time decision latency
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Tuple

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from jims_style import (
    COLORS,
    CERT_DIR,
    DATA_BENCH,
    DATA_3A,
    DATA_3B,
    OUT_AUDIT,
    OUT_MAIN,
    POLICY_ORDER_12,
    POLICY_SHORT,
    REGIME_ORDER,
    TABLES_3B,
    add_panel_label,
    apply_jims_rcparams,
    clean_axes,
    make_audit_strip,
    mm_to_in,
    save_figure,
)


def parse_ci(s: str) -> Tuple[float, float]:
    vals = json.loads(s)
    return float(vals[0]), float(vals[1])


# =============================================================================
# FIG. 3 (Option 3A, 174 x 72 mm): Thm 6 MPFR Bounds + Budget Paradox
# =============================================================================
def build_fig3() -> Path:
    apply_jims_rcparams()
    fig = plt.figure(figsize=mm_to_in(174, 72))

    # Left panel (a): two stacked mini-axes for the two continuous neighborhoods
    # Right panels (b, c, d): 3 aligned columns sharing x = B
    gs_outer = gridspec.GridSpec(1, 2, width_ratios=[1.08, 2.42], wspace=0.28,
                                 left=0.045, right=0.975, top=0.78, bottom=0.175)
    gs_left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[0], hspace=0.66)
    gs_right = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[1], wspace=0.42)

    # Load Thm 6 MPFR 128-bit certificate
    thm6 = json.load(open(CERT_DIR / "theorem6_mpfr" / "thm6_first.json"))
    regs = [r for r in thm6["regions"] if r["epsilon"] == "1/1000"]
    reg_obs = [r for r in regs if r["winner"] == "OBS"][0]
    reg_com = [r for r in regs if r["winner"] == "COM"][0]

    for idx, (reg, xlim, subtitle, col) in enumerate([
        (reg_obs, (0.258, 0.276), r"$m \in [-0.001, 0.001]$: OBS wins", COLORS["lg"]),
        (reg_com, (0.000, 0.018), r"$m \in [1.799, 1.801]$: COM wins", COLORS["masc"]),
    ]):
        ax = fig.add_subplot(gs_left[idx])
        clean_axes(ax, grid_axis="x")
        comp_ub = float(reg["competitor_UB"])
        win_lb = float(reg["winner_LB"])
        gap_lb = float(reg["gap_over_all_alternatives_LB"])

        y0 = 0.0
        ax.plot([comp_ub, win_lb], [y0, y0], color=col, lw=2.0, zorder=3)
        ax.scatter([comp_ub], [y0], s=30, facecolor=COLORS["white"], edgecolor=col, lw=1.2, zorder=4, label="Competitor UB" if idx == 0 else None)
        ax.scatter([win_lb], [y0], s=34, facecolor=col, edgecolor=COLORS["ink"], lw=0.6, zorder=5, label="Winner LB" if idx == 0 else None)

        from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
        comp_ub_str = str(Decimal(str(reg["competitor_UB"])).quantize(Decimal("0.00001"), rounding=ROUND_CEILING))
        win_lb_str = str(Decimal(str(reg["winner_LB"])).quantize(Decimal("0.00001"), rounding=ROUND_FLOOR))
        gap_lb_str = str(Decimal(str(reg["gap_over_all_alternatives_LB"])).quantize(Decimal("0.00001"), rounding=ROUND_FLOOR))
        ax.text(comp_ub, 0.24, comp_ub_str, ha="center", va="bottom", fontsize=7.2, color=COLORS["ink"])
        ax.text(win_lb, 0.24, win_lb_str, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
        ax.text(0.5 * (comp_ub + win_lb), -0.30, f"gap > {gap_lb_str}", ha="center", va="top",
                fontsize=7.3, fontweight="bold", color=col)

        ax.set_xlim(*xlim)
        ax.set_ylim(-0.62, 0.62)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(subtitle, loc="left", fontsize=8.0, fontweight="bold", pad=2.5)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=7.5)
        if idx == 0:
            add_panel_label(ax, "(a)", "Thm. 6 MPFR bounds", x_off=-0.02, y_off=1.60)
            ax.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.56), ncol=2, frameon=False,
                      fontsize=6.8, handletextpad=0.2, columnspacing=0.6)
        else:
            ax.set_xlabel("Certified Bellman value (128-bit MPFR)", fontsize=7.9)

    # Load budget_norm.csv
    bn = pd.read_csv(DATA_BENCH / "budget_norm.csv")
    bn = bn[bn["case"] == "norm"].sort_values("B")
    d_df = bn[bn["obj"] == "D"]
    j_df = bn[bn["obj"] == "J"]

    specs = [
        ("(b)", "Conforming prob. D", "D", "Conforming prob. D", (0.40, 1.04)),
        ("(c)", "Inspection burden", "reads", "Reads / order", (0.0, 32.5)),
        ("(d)", "Shared fluid Q", "busy_D", "Fluid Q (mod./480 s)", (12.0, 42.0)),
    ]
    for i, (lab, ttl, colname, ylabel, ylim) in enumerate(specs):
        ax = fig.add_subplot(gs_right[i])
        clean_axes(ax, grid_axis="y")
        ax.plot(d_df["B"], d_df[colname], color=COLORS["obj_D"], lw=1.25, marker="o", ms=3.5,
                mfc=COLORS["obj_D"], mec=COLORS["obj_D"], label="D-opt (conforming)", zorder=4)
        ax.plot(j_df["B"], j_df[colname], color=COLORS["obj_J"], lw=1.1, ls="--", marker="D", ms=3.3,
                mfc=COLORS["white"], mec=COLORS["obj_J"], mew=0.85, label="J-opt (release)", zorder=3)

        # Highlight B=16 and B=40 on D-opt curve
        for bval, dx, dy, ha in [(16, -2.5, 0.0, "right"), (40, -1.5, 0.0, "right")]:
            sub = d_df[d_df["B"] == bval]
            if len(sub):
                yv = float(sub[colname].iloc[0])
                ax.axvline(bval, color=COLORS["grid"], ls=":", lw=0.7, zorder=1)
                if colname == "D":
                    txt = f"{yv:.3f}"
                    off = (-20, 4) if bval == 16 else (-18, -12)
                elif colname == "reads":
                    txt = f"{yv:.1f}"
                    off = (4, -8) if bval == 16 else (-25, 3)
                else:
                    txt = f"{yv:.1f}"
                    off = (3, 5) if bval == 16 else (-22, 6)
                ax.annotate(txt, (bval, yv), xytext=off, textcoords="offset points",
                            fontsize=7.0, fontweight="bold", color=COLORS["obj_D"])

        ax.set_xlim(2, 43)
        ax.set_xticks([4, 16, 28, 40])
        ax.set_ylim(*ylim)
        ax.set_xlabel("Read budget B", fontsize=8.0)
        ax.set_ylabel(ylabel, fontsize=8.0, labelpad=2.0)
        ax.tick_params(labelsize=7.4)
        add_panel_label(ax, lab, ttl, x_off=-0.16, y_off=1.06)
        if i == 1:
            ax.legend(loc="upper left", frameon=False, fontsize=7.2, handlelength=1.8)

    paths = save_figure(fig, "fig3_reversal_and_paradox", OUT_MAIN)
    make_audit_strip(paths["png"], OUT_AUDIT / "fig3_audit.png")
    return paths["png"]


# =============================================================================
# FIG. 5 (Option 5A, 174 x 100 mm): 4-Column Shared-Regime Forest Plot
# =============================================================================
def build_fig5() -> Path:
    apply_jims_rcparams()
    pi = pd.read_csv(TABLES_3B / "paired_inference.csv")
    df = pi[(pi["split"] == "F") & (pi["family"] == "J2_primary")].copy()

    def parse_comp(terms_str: str) -> str:
        t = json.loads(terms_str)
        # term[1][1][3] is comparator policy name
        return str(t[1][1][3])

    df["comp"] = df["terms"].map(parse_comp)
    df[["lo", "hi"]] = df["percentile95"].apply(lambda s: pd.Series(parse_ci(s)))

    fig = plt.figure(figsize=mm_to_in(174, 100))
    gs = gridspec.GridSpec(1, 4, wspace=0.14, left=0.115, right=0.985, top=0.865, bottom=0.105)

    cols = [
        ("(a)", "vs. PD-SP-MASC", "PD-SP-MASC", "Q", (-2.5, 2.7), COLORS["masc"], "s", True, "ΔQ (modules/480 s)"),
        ("(b)", "vs. Pooled-SP-LG-PPO", "Pooled-SP-LG-PPO", "Q", (-2.5, 2.7), COLORS["lg"], "o", False, "ΔQ (modules/480 s)"),
        ("(c)", "vs. PD-SP-MASC", "PD-SP-MASC", "Y", (-7.2, 2.3), COLORS["masc"], "s", True, "ΔY (pp)"),
        ("(d)", "vs. Pooled-SP-LG-PPO", "Pooled-SP-LG-PPO", "Y", (-7.2, 2.3), COLORS["lg"], "o", False, "ΔY (pp)"),
    ]
    ys = np.arange(len(REGIME_ORDER))[::-1]

    # Super group headers (concise, zero collision!)
    fig.text(0.320, 0.955, "ΔQ: PD-SP-LG-PPO − Comparator",
             ha="center", va="center", fontsize=8.8, fontweight="bold", color=COLORS["ink"])
    fig.text(0.775, 0.955, "ΔY: PD-SP-LG-PPO − Comparator",
             ha="center", va="center", fontsize=8.8, fontweight="bold", color=COLORS["ink"])

    for ci, (lab, ttl, comp, metric, xlim, col, mk, filled, xlabel) in enumerate(cols):
        ax = fig.add_subplot(gs[ci])
        clean_axes(ax, grid_axis="x")
        ax.axvline(0.0, color=COLORS["ink"], ls="--", lw=0.8, zorder=2)

        # Subtle zebra striping for horizontal readability + group divider lines (steady | stress | ref/campaign)
        for ri in range(len(REGIME_ORDER)):
            if ri % 2 == 1:
                ax.axhspan(ys[ri] - 0.45, ys[ri] + 0.45, color="#F5F7F9", zorder=0)
        # Visual regime group dividers after overload16 (idx 6) and cv32 (idx 10)
        ax.axhline(ys[6] - 0.5, color=COLORS["grid"], ls=":", lw=0.75, zorder=1)
        ax.axhline(ys[10] - 0.5, color=COLORS["grid"], ls=":", lw=0.75, zorder=1)

        sub = df[(df["comp"] == comp) & (df["metric"] == metric)].set_index("case")
        for ri, reg in enumerate(REGIME_ORDER):
            row = sub.loc[reg]
            y = ys[ri]
            d = float(row["delta"])
            lo, hi = float(row["lo"]), float(row["hi"])
            sig = float(row["p_holm"]) < 0.05
            ax.plot([lo, hi], [y, y], color=col, lw=1.05, zorder=3)
            ax.plot([lo, lo], [y - 0.16, y + 0.16], color=col, lw=0.75, zorder=3)
            ax.plot([hi, hi], [y - 0.16, y + 0.16], color=col, lw=0.75, zorder=3)
            ax.scatter([d], [y], s=22, marker=mk,
                       facecolor=(col if filled else COLORS["white"]),
                       edgecolor=col, lw=0.95, zorder=4)
            if sig:
                ax.text(xlim[1] - 0.04 * (xlim[1] - xlim[0]), y - 0.08, "*",
                        ha="right", va="center", fontsize=9.0, fontweight="bold", color=col)

        ax.set_xlim(*xlim)
        ax.set_ylim(-0.7, len(REGIME_ORDER) - 0.3)
        ax.set_yticks(ys)
        if ci == 0:
            ax.set_yticklabels(REGIME_ORDER, fontsize=7.8)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
        ax.set_xlabel(xlabel, fontsize=8.0, labelpad=3.0)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_title(f"{lab} {ttl}", loc="left", fontsize=8.3, fontweight="bold", pad=4.0)

    # (Clean bottom margin; statistical family note sits in LaTeX caption)
    paths = save_figure(fig, "fig5_closed_loop_forest", OUT_MAIN)
    make_audit_strip(paths["png"], OUT_AUDIT / "fig5_audit.png")
    return paths["png"]


# =============================================================================
# FIG. 6 (Option 6A, 174 x 78 mm): Dose-Response + 2x2 Action/Priority
# =============================================================================
def build_fig6() -> Path:
    apply_jims_rcparams()
    fs = json.load(open(DATA_3B / "fixed_states" / "F_summary.json"))
    ap = pd.read_csv(TABLES_3B / "action_priority.csv")
    pi = pd.read_csv(TABLES_3B / "paired_inference.csv")
    cr = pi[(pi["family"] == "J2a_cross") & (pi["metric"] == "Q")]

    fig = plt.figure(figsize=mm_to_in(174, 78))
    gs_outer = gridspec.GridSpec(1, 2, width_ratios=[1.15, 2.05], wspace=0.22,
                                 left=0.065, right=0.985, top=0.88, bottom=0.14)
    ax_a = fig.add_subplot(gs_outer[0])
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=gs_outer[1], hspace=0.34, wspace=0.14)

    # Panel (a): Fixed-state 0 -> 2*Gamma dose-response on 20,000 F reachable states
    clean_axes(ax_a, grid_axis="y")
    ax_a.axvspan(1.0, 2.1, color=COLORS["ood_bg"], zorder=0)
    ax_a.axvline(1.0, color=COLORS["baseline"], ls="--", lw=0.85, zorder=1)
    ax_a.text(1.52, 12.0, "Out-of-domain\n(> Γ)", ha="center", va="bottom", fontsize=7.4, color=COLORS["baseline"])

    scales = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    for pol, lbl, col, mk in [
        ("LG-PPO_deploy", "SP-LG-PPO (×5)", COLORS["lg"], "o"),
        ("MASC_deploy", "SP-MASC (tree)", COLORS["masc"], "s"),
    ]:
        ys_pct = []
        for sc in scales:
            if sc == 0.0:
                recs = [r for r in fs if r["policy"] == pol and r["group"] == "all" and r["direction_scale"] == [0, 0, 0, 0.0]]
            else:
                recs = [r for r in fs if r["policy"] == pol and r["group"] == "all" and r["direction_scale"] == [1, 1, 1, sc]]
            r = recs[0]
            ys_pct.append(100.0 * r["changed"] / r["states"])
        ax_a.plot(scales, ys_pct, color=col, lw=1.3, marker=mk, ms=4.2, mfc=col, mec=COLORS["white"], mew=0.4, label=lbl, zorder=4)
        # Annotate 1*Gamma and 2*Gamma cleanly
        dy1 = -11 if pol == "LG-PPO_deploy" else 5
        dy2 = 5 if pol == "LG-PPO_deploy" else -11
        ax_a.annotate(f"{ys_pct[3]:.1f}%", (1.0, ys_pct[3]), xytext=(-4, dy1), textcoords="offset points",
                      ha="right", fontsize=7.2, fontweight="bold", color=col)
        ax_a.annotate(f"{ys_pct[5]:.1f}%", (2.0, ys_pct[5]), xytext=(-2, dy2), textcoords="offset points",
                      ha="right", fontsize=7.2, fontweight="bold", color=col)

    ax_a.set_xlim(-0.08, 2.12)
    ax_a.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_a.set_xticklabels(["0", "0.5Γ", "1Γ", "1.5Γ", "2Γ"])
    ax_a.set_ylim(-3, 108)
    ax_a.set_xlabel("Uniform station-price scale (× Γ)", fontsize=8.3)
    ax_a.set_ylabel("States changing action (%)", fontsize=8.3)
    add_panel_label(ax_a, "(a)", "Fixed-state response", x_off=-0.16, y_off=1.05)
    ax_a.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), frameon=False, fontsize=7.4)

    # Panels (b) top row Q, (c) bottom row Y(%) across 4 regimes
    tags = ["busy8", "busy64", "slow", "ref11"]
    sig_notes = {}
    for _, r in cr.iterrows():
        t = json.loads(r["terms"])
        if len(t) == 2 and t[0][1][2] == "1" and t[0][1][3] == "0":
            if float(r["p_holm"]) < 0.05:
                sig_notes[r["case"]] = f"{float(r['delta']):+.3f}*"

    for col_i, tag in enumerate(tags):
        sub = ap[ap["tag"] == tag]
        ax_q = fig.add_subplot(gs_r[0, col_i])
        ax_y = fig.add_subplot(gs_r[1, col_i])
        for row_i, (ax, colname, mult, ylim) in enumerate([
            (ax_q, "Q_per480", 1.0, (20.2, 28.6)),
            (ax_y, "Y", 100.0, (71.5, 92.0)),
        ]):
            clean_axes(ax, grid_axis="y")
            for prio_on, ls, mfc, lbl in [
                (False, "--", COLORS["white"], "Priority price off"),
                (True, "-", COLORS["lg"], "Priority price on"),
            ]:
                s2 = sub[sub["priority_price_enabled"] == prio_on].sort_values("action_price_enabled")
                xs = [0, 1]
                ys_v = [float(v) * mult for v in s2[colname]]
                ax.plot(xs, ys_v, color=COLORS["lg"], lw=1.15, ls=ls, marker="o", ms=4.0,
                        mfc=mfc, mec=COLORS["lg"], mew=0.95, label=lbl if (row_i == 0 and col_i == 0) else None, zorder=4)
            ax.set_xlim(-0.25, 1.25)
            ax.set_xticks([0, 1])
            ax.set_ylim(*ylim)
            if col_i > 0:
                ax.set_yticklabels([])
            if row_i == 0:
                ax.set_xticklabels([])
                ax.set_title(tag, fontsize=8.3, fontweight="bold", pad=3.0)
                if tag in sig_notes:
                    ax.text(0.5, 27.6, f"act-only {sig_notes[tag]}", ha="center", va="top",
                            fontsize=6.7, fontweight="bold", color=COLORS["masc"])
            else:
                ax.set_xticklabels(["Off", "On"], fontsize=7.6)
                if col_i == 1:
                    ax.set_xlabel("Action-price switch (PD-SP-LG-PPO)", fontsize=8.1, x=1.08)
            ax.tick_params(labelsize=7.5)

        if col_i == 0:
            ax_q.set_ylabel("Q (mod./480 s)", fontsize=8.0, labelpad=2.0)
            ax_y.set_ylabel("Y (%)", fontsize=8.0, labelpad=2.0)
            add_panel_label(ax_q, "(b)", "Closed-loop Q", x_off=-0.32, y_off=1.22)
            add_panel_label(ax_y, "(c)", "Closed-loop Y", x_off=-0.32, y_off=1.08)

    # Legend cleanly placed top-right above panels (b)
    handles, labels = fig.axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.985, 0.99), ncol=2, frameon=False, fontsize=7.6)

    paths = save_figure(fig, "fig6_mechanism_decomposition", OUT_MAIN)
    make_audit_strip(paths["png"], OUT_AUDIT / "fig6_audit.png")
    return paths["png"]


# =============================================================================
# FIG. 7 (Option 7A, 84 x 72 mm): E6-Causal 9-Row Grouped Forest Plot
# =============================================================================
def build_fig7() -> Path:
    apply_jims_rcparams()
    e6 = pd.read_csv(DATA_BENCH / "e6_causal_paired.csv")
    sub = e6[(e6["regime"] == "sensor16") & (e6["policy"] == "Pure-Zero-Price MASC")].copy()

    fig, ax = plt.subplots(figsize=mm_to_in(84, 72))
    fig.subplots_adjust(left=0.31, right=0.95, top=0.90, bottom=0.17)
    clean_axes(ax, grid_axis="x")
    ax.axvline(0.0, color=COLORS["ink"], ls="--", lw=0.8, zorder=2)

    groups = [
        ("Shared", "shared"),
        ("Isolated", "isolated"),
        ("Interaction\n(Shared − Iso.)", "interaction"),
    ]
    batches = [
        ("original", "O", "o", False, COLORS["baseline"]),
        ("holdout", "H", "s", False, COLORS["lg"]),
        ("fresh", "F", "^", True, COLORS["masc"]),
    ]

    # Build 9 rows with group gaps
    y_positions = []
    y_labels = []
    cur_y = 10.5
    group_centers = []
    for gi, (gtitle, est) in enumerate(groups):
        ys_g = []
        for bi, (bkey, blab, mk, filled, col) in enumerate(batches):
            row = sub[(sub["estimand"] == est) & (sub["batch"] == bkey)].iloc[0]
            d, lo, hi = float(row["delta"]), float(row["ci_low"]), float(row["ci_high"])
            sig = float(row["p_holm"]) < 0.05
            ax.plot([lo, hi], [cur_y, cur_y], color=col, lw=1.1, zorder=3)
            ax.plot([lo, lo], [cur_y - 0.16, cur_y + 0.16], color=col, lw=0.8, zorder=3)
            ax.plot([hi, hi], [cur_y - 0.16, cur_y + 0.16], color=col, lw=0.8, zorder=3)
            ax.scatter([d], [cur_y], s=28, marker=mk,
                       facecolor=(col if filled else COLORS["white"]), edgecolor=col, lw=1.0, zorder=4)
            txt_x = hi + 0.06
            star = "*" if sig else ""
            ax.text(txt_x, cur_y, f"{d:+.3f}{star}", ha="left", va="center", fontsize=7.1,
                    fontweight=("bold" if bkey == "fresh" else "normal"), color=col)
            y_positions.append(cur_y)
            y_labels.append(f"{gtitle.splitlines()[0]} · {blab}")
            ys_g.append(cur_y)
            cur_y -= 1.0
        group_centers.append((gtitle, np.mean(ys_g)))
        if gi < 2:
            ax.axhline(cur_y + 0.25, color=COLORS["grid"], ls=":", lw=0.75)
            cur_y -= 0.55

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=7.5)
    ax.set_xlim(-1.48, 2.42)
    ax.set_ylim(cur_y + 0.35, 11.25)
    ax.set_xlabel("AANN − NNAA (modules / 480 s)", fontsize=7.9)
    ax.set_title("sensor16 · Pure-Zero-Price MASC", loc="left", fontsize=8.2, fontweight="bold", pad=5.0)
    ax.tick_params(axis="x", labelsize=7.5)

    paths = save_figure(fig, "fig7_causal_route_forest", OUT_MAIN)
    make_audit_strip(paths["png"], OUT_AUDIT / "fig7_audit.png")
    return paths["png"]


# =============================================================================
# FIG. 8 (Option 8A, 174 x 84 mm): Continuous 1,440 s Campaign Multi-Track
# =============================================================================
def build_fig8() -> Path:
    apply_jims_rcparams()
    cl = pd.read_csv(TABLES_3B / "closed_loop.csv")
    cw = pd.read_csv(TABLES_3B / "campaign_windows.csv")
    pb = pd.read_csv(TABLES_3B / "price_bands.csv.gz")

    sub_cl = cl[(cl["split"] == "F") & (cl["tag"] == "campaign") & (cl["fit_label"] == "deploy")]
    pk_pd = sub_cl[sub_cl["policy"] == "PD-SP-LG-PPO"]["physical_key"].iloc[0]
    pk_pool = sub_cl[sub_cl["policy"] == "Pooled-SP-LG-PPO"]["physical_key"].iloc[0]

    pb_pd = pb[pb["physical_key"] == pk_pd].sort_values(["station", "start"])
    cw_pd = cw[cw["physical_key"] == pk_pd].sort_values("window")
    cw_pool = cw[cw["physical_key"] == pk_pool].sort_values("window")

    fig = plt.figure(figsize=mm_to_in(174, 84))
    gs = gridspec.GridSpec(4, 1, height_ratios=[0.42, 1.40, 1.0, 1.0], hspace=0.48,
                           left=0.088, right=0.968, top=0.915, bottom=0.105)

    axes = [fig.add_subplot(gs[i]) for i in range(4)]

    # Common disturbance & window styling across all 4 vertically aligned tracks
    for idx, ax in enumerate(axes):
        ax.set_xlim(-12, 1455)
        ax.axvspan(640, 800, color=COLORS["disturb_bg"], zorder=0)
        ax.axvspan(1120, 1280, color=COLORS["disturb_bg"], zorder=0)
        ax.axvline(480, color=COLORS["baseline"], ls=":", lw=0.8, zorder=1)
        ax.axvline(960, color=COLORS["baseline"], ls=":", lw=0.8, zorder=1)
        if idx < 3:
            ax.set_xticklabels([])
            ax.tick_params(axis="x", length=0)

    # Track (a): Event schedule ribbon
    ax0 = axes[0]
    ax0.set_ylim(0, 1)
    ax0.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax0.spines[sp].set_visible(False)
    ax0.add_patch(mpatches.Rectangle((0, 0.15), 1440, 0.70, facecolor="#F5F7F9", edgecolor=COLORS["grid"], lw=0.6, zorder=0))
    ax0.add_patch(mpatches.Rectangle((640, 0.15), 160, 0.70, facecolor="#DCD6EE", edgecolor=COLORS["lag"], lw=0.6, zorder=1))
    ax0.add_patch(mpatches.Rectangle((1120, 0.15), 160, 0.70, facecolor="#DCD6EE", edgecolor=COLORS["lag"], lw=0.6, zorder=1))
    ax0.text(240, 0.50, "W1: Nominal (gap 12 s, d = 0)", ha="center", va="center", fontsize=7.6, fontweight="bold")
    ax0.text(720, 0.50, "W2: Surge 6 s, d = +0.05", ha="center", va="center", fontsize=7.4, fontweight="bold", color=COLORS["lag"])
    ax0.text(1200, 0.50, "W3: Surge 6 s, d = −0.05", ha="center", va="center", fontsize=7.4, fontweight="bold", color=COLORS["lag"])
    add_panel_label(ax0, "(a)", "Continuous 3-shift schedule", x_off=0.0, y_off=1.06)

    # Track (b): 3-station PD-SP-LG-PPO 20 s step-mean & pointwise CI bands
    ax1 = axes[1]
    clean_axes(ax1, grid_axis="y")
    st_meta = [
        (0, r"Inspection $\rho_I$", COLORS["station_I"], "-"),
        (1, r"Transfer $\rho_T$", COLORS["station_T_edge"], "--"),
        (2, r"Weld $\rho_W$", COLORS["station_W"], "-."),
    ]
    for sid, lbl, col, ls in st_meta:
        s = pb_pd[pb_pd["station"] == sid].sort_values("start")
        x_step = np.append(s["start"].values, s["start"].values[-1] + 20.0)
        y_m = np.append(s["mean"].values, s["mean"].values[-1])
        y_lo = np.append(s["pointwise_lo"].values, s["pointwise_lo"].values[-1])
        y_hi = np.append(s["pointwise_hi"].values, s["pointwise_hi"].values[-1])
        ax1.fill_between(x_step, y_lo, y_hi, step="post", color=col, alpha=0.16, lw=0, zorder=2)
        ax1.step(x_step, y_m, where="post", color=col, ls=ls, lw=1.15, label=lbl, zorder=3)
    ax1.set_ylabel("Shadow price\n(mod./station-s)", fontsize=7.8)
    ax1.set_ylim(-0.002, max(0.055, pb_pd["pointwise_hi"].max() * 1.15))
    ax1.tick_params(labelsize=7.5)
    ax1.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.3, handlelength=1.8, columnspacing=1.0)
    add_panel_label(ax1, "(b)", "PD-SP-LG-PPO shadow prices (20 s pointwise bands)", x_off=0.0, y_off=1.06)

    # Track (c): Window-centered qualified throughput Q (no misleading continuous curve!)
    ax2 = axes[2]
    clean_axes(ax2, grid_axis="y")
    wx = np.array([240.0, 720.0, 1200.0])
    dx = 26.0
    q_pd = cw_pd["Q"].values
    q_po = cw_pool["Q"].values
    ax2.scatter(wx - dx, q_pd, s=34, color=COLORS["lg"], marker="o", zorder=4, label="PD-SP-LG-PPO")
    ax2.scatter(wx + dx, q_po, s=34, facecolor=COLORS["white"], edgecolor=COLORS["lg"], lw=1.1, marker="o", zorder=4, label="Pooled-SP-LG-PPO")
    for i in range(3):
        ax2.plot([wx[i] - dx, wx[i] + dx], [q_pd[i], q_po[i]], color=COLORS["grid"], lw=0.8, zorder=2)
        ax2.text(wx[i] - dx - 14, q_pd[i], f"{q_pd[i] + 1e-9:.2f}", ha="right", va="center", fontsize=7.3, fontweight="bold", color=COLORS["lg"])
        ax2.text(wx[i] + dx + 14, q_po[i], f"{q_po[i] + 1e-9:.2f}", ha="left", va="center", fontsize=7.3, color=COLORS["ink"])
    ax2.set_ylim(22.2, 26.6)
    ax2.set_ylabel("Window Q\n(mod./480 s)", fontsize=7.8)
    ax2.tick_params(labelsize=7.5)
    ax2.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.3)
    add_panel_label(ax2, "(c)", "Window-mean qualified throughput", x_off=0.0, y_off=1.08)

    # Track (d): Window-centered System WIP divergence (14.22 vs 38.39 in W3!)
    ax3 = axes[3]
    clean_axes(ax3, grid_axis="y")
    w_pd = cw_pd["system_wip"].values
    w_po = cw_pool["system_wip"].values
    ax3.scatter(wx - dx, w_pd, s=34, color=COLORS["lg"], marker="o", zorder=4)
    ax3.scatter(wx + dx, w_po, s=34, facecolor=COLORS["white"], edgecolor=COLORS["lg"], lw=1.1, marker="o", zorder=4)
    for i in range(3):
        ax3.plot([wx[i] - dx, wx[i] + dx], [w_pd[i], w_po[i]], color=COLORS["grid"], lw=0.8, zorder=2)
        ax3.text(wx[i] - dx - 14, w_pd[i], f"{w_pd[i]:.1f}", ha="right", va="center", fontsize=7.3, fontweight="bold", color=COLORS["lg"])
        ax3.text(wx[i] + dx + 14, w_po[i], f"{w_po[i]:.1f}", ha="left", va="center", fontsize=7.3, color=COLORS["ink"])
    ax3.set_ylim(0, 46.0)
    ax3.set_xticks([0, 240, 480, 640, 800, 960, 1120, 1280, 1440])
    ax3.set_ylabel("System WIP\n(orders)", fontsize=7.8)
    ax3.set_xlabel("Campaign clock time t (s; continuous state across windows W1–W3)", fontsize=8.2)
    ax3.tick_params(labelsize=7.5)
    add_panel_label(ax3, "(d)", "Window-mean system WIP (backlog + in-cell)", x_off=0.0, y_off=1.08)

    paths = save_figure(fig, "fig8_campaign_timeline", OUT_MAIN)
    make_audit_strip(paths["png"], OUT_AUDIT / "fig8_audit.png")
    return paths["png"]


# =============================================================================
# FIG. 9 (Option 9A, 174 x 78 mm): Side-by-Side Diverging Capacity Heatmaps
# =============================================================================
def build_fig9() -> Path:
    apply_jims_rcparams()
    pi = pd.read_csv(TABLES_3B / "paired_inference.csv")
    cap = pi[(pi["family"] == "J3_capacity") & (pi["metric"] == "Q")].copy()

    def parse_j3(row):
        t = json.loads(row["terms"])
        a = t[0][1]  # ["J3", gap, trays, cap_str, policy]
        b = t[1][1]
        gap = str(a[1])
        pol = str(a[4])
        if a[2] == "3" and b[2] == "2" and a[3] == "111":
            iv = "P:2→3"
        elif a[2] == "4" and b[2] == "3" and a[3] == "111":
            iv = "P:3→4"
        elif a[3] == "211" and b[3] == "111":
            iv = "+Insp."
        elif a[3] == "121" and b[3] == "111":
            iv = "+Trans."
        else:
            iv = "other"
        return pd.Series({"gap": gap, "pol": pol, "iv": iv})

    cap[["gap", "pol", "iv"]] = cap.apply(parse_j3, axis=1)
    iv_order = ["P:2→3", "P:3→4", "+Insp.", "+Trans."]

    cmap = LinearSegmentedColormap.from_list(
        "jims_div", [COLORS["div_neg"], COLORS["div_zero"], COLORS["div_pos"]], N=256
    )

    fig = plt.figure(figsize=mm_to_in(174, 78))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.0, 0.06], wspace=0.14,
                           left=0.175, right=0.925, top=0.89, bottom=0.105)

    im = None
    for gi, (gap_val, lab, ttl) in enumerate([
        ("12", "(a)", "Nominal arrival gap (12 s)"),
        ("8", "(b)", "Overload arrival gap (8 s)"),
    ]):
        ax = fig.add_subplot(gs[gi])
        mat = np.zeros((len(POLICY_ORDER_12), len(iv_order)))
        sigs = np.zeros_like(mat, dtype=bool)
        sub = cap[cap["gap"] == gap_val]
        for r_i, pol in enumerate(POLICY_ORDER_12):
            for c_i, iv in enumerate(iv_order):
                rec = sub[(sub["pol"] == pol) & (sub["iv"] == iv)].iloc[0]
                mat[r_i, c_i] = float(rec["delta"])
                sigs[r_i, c_i] = float(rec["p_holm"]) < 0.05

        im = ax.imshow(mat, cmap=cmap, vmin=-10.0, vmax=10.0, aspect="auto")
        # Thin white cell separators
        ax.set_xticks(np.arange(len(iv_order)) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(POLICY_ORDER_12)) - 0.5, minor=True)
        ax.grid(which="minor", color=COLORS["white"], linestyle="-", linewidth=1.0)
        ax.tick_params(which="minor", length=0)

        def _wcag_lum(rgb):
            def _lin(c):
                return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
            return 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])

        norm_div = mpl.colors.Normalize(vmin=-10.0, vmax=10.0)
        for r_i in range(len(POLICY_ORDER_12)):
            for c_i in range(len(iv_order)):
                v = mat[r_i, c_i]
                st = "*" if sigs[r_i, c_i] else ""
                rgba = cmap(norm_div(v))
                l_bg = _wcag_lum(rgba[:3])
                c_white = (1.0 + 0.05) / (l_bg + 0.05)
                c_dark = (l_bg + 0.05) / (_wcag_lum((0.067, 0.067, 0.067)) + 0.05)
                txt_col = COLORS["white"] if (c_white >= 4.5 and c_white >= c_dark) else COLORS["ink"]
                ax.text(c_i, r_i, f"{v:+.2f}{st}", ha="center", va="center",
                        fontsize=7.3, fontweight=("bold" if (v <= -1.5 or v >= 8.5) else "normal"),
                        color=txt_col)

        ax.set_xticks(np.arange(len(iv_order)))
        ax.set_xticklabels(iv_order, fontsize=7.8)
        ax.set_yticks(np.arange(len(POLICY_ORDER_12)))
        if gi == 0:
            ax.set_yticklabels([POLICY_SHORT[p] for p in POLICY_ORDER_12], fontsize=7.6)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
            sp.set_color(COLORS["baseline"])
        ax.set_title(f"{lab} {ttl}", loc="left", fontsize=8.5, fontweight="bold", pad=5.0)

    cax = fig.add_subplot(gs[2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("ΔQ (modules / 480 s)", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_linewidth(0.6)

    # (Clean bottom margin; full Holm & extreme-CI details sit in LaTeX caption)
    paths = save_figure(fig, "fig9_capacity_heatmaps", OUT_MAIN)
    make_audit_strip(paths["png"], OUT_AUDIT / "fig9_audit.png")
    return paths["png"]


# =============================================================================
# FIG. 10 (Option 10B, 174 x 92 mm): 2x4 Engine x Regime Empirical Pareto Cloud
# =============================================================================
def build_fig10() -> Path:
    apply_jims_rcparams()
    pc = pd.read_csv(TABLES_3B / "pareto_cloud.csv")
    df = pc[pc["split"] == "F"].copy()

    engines = [
        ("LG-PPO", "SP-LG-PPO (×5)", COLORS["lg"], "o"),
        ("MASC", "SP-MASC (tree)", COLORS["masc"], "s"),
    ]
    tags = ["busy16", "busy64", "overload16", "ref11"]

    fig = plt.figure(figsize=mm_to_in(174, 92))
    gs = gridspec.GridSpec(2, 4, hspace=0.28, wspace=0.14,
                           left=0.075, right=0.985, top=0.87, bottom=0.13)

    panel_letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"]
    p_idx = 0
    for r_i, (eng, eng_lbl, col, mk) in enumerate(engines):
        for c_i, tag in enumerate(tags):
            ax = fig.add_subplot(gs[r_i, c_i])
            clean_axes(ax, grid_axis="both")

            # Feasible vs below-threshold shading around Y = 85%
            ax.axhspan(85.0, 100.5, color=COLORS["feasible_bg"], alpha=0.55, zorder=0)
            ax.axhspan(69.0, 85.0, color=COLORS["infeasible_bg"], alpha=0.45, zorder=0)
            ax.axhline(85.0, color=COLORS["ink"], ls="--", lw=0.75, zorder=1)

            sub = df[(df["engine"] == eng) & (df["tag"] == tag)]
            stat = sub[sub["grid"] != "PD"]
            pd_row = sub[sub["grid"] == "PD"]

            pos = stat[stat["L_total"] > 0]
            n_zero = int((stat["L_total"] == 0).sum())

            dom = pos[~pos["nondominated"].astype(bool)]
            nd = pos[pos["nondominated"].astype(bool)]

            # Dominated positive static points
            ax.scatter(dom["Q"], dom["Y"] * 100.0, s=11, marker=mk, facecolor=col, alpha=0.28,
                       edgecolor="none", zorder=2, label=("Static grid" if p_idx == 0 else None))
            # 5-objective non-dominated static points
            ax.scatter(nd["Q"], nd["Y"] * 100.0, s=18, marker=mk, facecolor=col, alpha=0.75,
                       edgecolor=COLORS["ink"], lw=0.55, zorder=3, label=("5-obj. non-dom." if p_idx == 0 else None))

            # Validation-selected feasible winner
            sel = stat[stat["selected_on_V4V"].astype(bool)]
            if len(sel) > 0:
                sr = sel.iloc[0]
                sx, sy = float(sr["Q"]), float(sr["Y"]) * 100.0
                ax.scatter([sx], [sy], s=58, marker="o", facecolor="none", edgecolor=COLORS["ink"], lw=1.35, zorder=5,
                           label=("Val winner" if p_idx == 0 else None))
                ax.annotate(f"#{sr['grid']}", (sx, sy), xytext=(-6, 6), textcoords="offset points",
                            ha="right", fontsize=6.9, fontweight="bold", color=COLORS["ink"])
            elif tag == "ref11":
                ax.text(15.0, 96.2, "4-read cal. on\nVal feas.: 0/120", ha="center", va="top",
                        fontsize=7.2, fontweight="bold", color=COLORS["masc"],
                        bbox=dict(boxstyle="round,pad=0.22", fc=COLORS["white"], ec=COLORS["masc"], lw=0.6))

            # Dynamic PD operating point
            if len(pd_row) > 0:
                pr = pd_row.iloc[0]
                px, py = float(pr["Q"]), float(pr["Y"]) * 100.0
                ax.scatter([px], [py], s=42, marker="D", facecolor=COLORS["lag"], edgecolor=COLORS["white"],
                           lw=0.6, zorder=6, label=("PD-Online" if p_idx == 0 else None))
                dy_pd = -11 if tag != "ref11" else 6
                dx_pd = -6 if r_i == 0 else -12
                ax.annotate("PD", (px, py), xytext=(dx_pd, dy_pd), textcoords="offset points",
                            ha="right", fontsize=7.2, fontweight="bold", color=COLORS["lag"])

            # Shutdown badge (L=0 count)
            ax.text(0.04, 0.05, f"L=0: {n_zero}/120", transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=7.2, color=COLORS["ink"],
                    bbox=dict(boxstyle="square,pad=0.20", fc=COLORS["shutdown_bg"], ec=COLORS["baseline"], lw=0.45))

            ax.set_xlim(0, 31.2)
            ax.set_ylim(69.5, 100.2)
            ax.set_xticks([0, 10, 20, 30])
            ax.set_yticks([70, 80, 85, 90, 100])
            ax.tick_params(labelsize=7.3)
            if r_i == 0:
                ax.set_xticklabels([])
                ax.set_title(f"{panel_letters[p_idx]} {tag}", loc="left", fontsize=8.2, fontweight="bold", pad=3.0)
            else:
                ax.set_title(f"{panel_letters[p_idx]}", loc="left", fontsize=8.0, fontweight="bold", pad=2.0)
                if c_i in (1, 2):
                    ax.set_xlabel("Q (modules / 480 s)", fontsize=7.9)
            if c_i > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(f"{eng_lbl}\nYield Y (%)", fontsize=7.8, fontweight="bold", labelpad=2.0)
            p_idx += 1

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.985), ncol=4,
               frameon=False, fontsize=7.6, handletextpad=0.35, columnspacing=1.2)

    paths = save_figure(fig, "fig10_pareto_frontier", OUT_MAIN)
    make_audit_strip(paths["png"], OUT_AUDIT / "fig10_audit.png")
    return paths["png"]


# =============================================================================
# FIG. 11 (Option 11A, 84 x 76 mm): Real-Time Batch=1 Decision Latency
# =============================================================================
def build_fig11() -> Path:
    apply_jims_rcparams()
    lat = pd.read_csv(TABLES_3B / "latency.csv")
    pd_lat = lat[lat["pricing"] == "pd"].copy()

    order_specs = [
        ("LG-PPO", "cpu", 1, False, "SP-LG-PPO · CPU (×1)", COLORS["lg"]),
        ("LG-PPO", "cpu", 5, False, "SP-LG-PPO · CPU (×5)", COLORS["lg"]),
        ("LG-PPO", "4090", 1, False, "SP-LG-PPO · 4090 (×1)", COLORS["lg"]),
        ("LG-PPO", "4090", 5, False, "SP-LG-PPO · 4090 (×5)", COLORS["lg"]),
        ("LG-PPO", "2080Ti", 1, False, "SP-LG-PPO · 2080Ti (×1)", COLORS["lg"]),
        ("LG-PPO", "2080Ti", 5, False, "SP-LG-PPO · 2080Ti (×5)", COLORS["lg"]),
        ("MASC", "cpu", 1, False, "SP-MASC · CPU (warm)", COLORS["masc"]),
        ("MASC", "cpu", 1, True, "SP-MASC · CPU (cold)", COLORS["masc"]),
    ]

    fig, ax = plt.subplots(figsize=mm_to_in(84, 76))
    fig.subplots_adjust(left=0.435, right=0.96, top=0.85, bottom=0.15)
    clean_axes(ax, grid_axis="x")

    ys = np.arange(len(order_specs))[::-1]
    labels_y = []
    for i, (eng, bk, mod, cold, lbl, col) in enumerate(order_specs):
        r = pd_lat[(pd_lat["engine"] == eng) & (pd_lat["backend"] == bk) &
                   (pd_lat["models"] == mod) & (pd_lat["native_cold_cache"] == cold)].iloc[0]
        p50 = float(r["median_us"]) / 1000.0
        p95 = float(r["p95_us"]) / 1000.0
        p99 = float(r["p99_us"]) / 1000.0
        y = ys[i]
        ax.plot([p50, p99], [y, y], color=col, lw=1.6, zorder=3)
        ax.plot([p95, p95], [y - 0.22, y + 0.22], color=col, lw=1.2, zorder=4)
        ax.scatter([p50], [y], s=26, facecolor=COLORS["white"], edgecolor=col, lw=1.0, zorder=5,
                   label=("p50 (median)" if i == 0 else None))
        ax.scatter([p99], [y], s=30, facecolor=col, edgecolor=COLORS["ink"], lw=0.45, zorder=6,
                   label=("p99 (tail)" if i == 0 else None))
        ax.text(p99 + 0.35, y, f"{p99:.3f}", ha="left", va="center", fontsize=7.0,
                fontweight=("bold" if (bk == "cpu" and mod == 5) or (eng == "MASC" and not cold) else "normal"),
                color=col)
        labels_y.append(lbl)

    # Divider between LG-PPO and MASC Tree
    ax.axhline(1.5, color=COLORS["grid"], ls=":", lw=0.8)

    ax.set_yticks(ys)
    ax.set_yticklabels(labels_y, fontsize=7.1)
    ax.set_xlim(0.0, 17.8)
    ax.set_xticks([0, 3, 6, 9, 12, 15])
    ax.set_xlabel("Decision latency (ms; PD mode)", fontsize=7.8)
    ax.tick_params(axis="x", labelsize=7.3)

    # Custom compact legend for p50 / p95 / p99
    h_p50 = mpl.lines.Line2D([], [], color=COLORS["ink"], marker="o", mfc=COLORS["white"], ms=4.5, lw=0, label="p50")
    h_p95 = mpl.lines.Line2D([], [], color=COLORS["ink"], marker="|", ms=6.5, mew=1.2, lw=0, label="p95")
    h_p99 = mpl.lines.Line2D([], [], color=COLORS["ink"], marker="o", mfc=COLORS["ink"], ms=4.5, lw=0, label="p99 (ms)")
    ax.legend(handles=[h_p50, h_p95, h_p99], loc="upper center", bbox_to_anchor=(0.45, 1.15),
              ncol=3, frameon=False, fontsize=7.3, handletextpad=0.25, columnspacing=0.9)

    # Clean in-plot callout in open top-right white space (rows 7, 6, 5 have p99 <= 4.2 ms!)
    ax.text(17.2, 6.45, "Inspection cycle:\n1,200 ms\n(CPU ×5 p99 = 0.34%)",
            ha="right", va="center", fontsize=6.6, color=COLORS["ink"],
            bbox=dict(boxstyle="round,pad=0.25", fc=COLORS["ledger_bg"], ec=COLORS["baseline"], lw=0.55))

    paths = save_figure(fig, "fig11_decision_latency", OUT_MAIN)
    make_audit_strip(paths["png"], OUT_AUDIT / "fig11_audit.png")
    return paths["png"]


if __name__ == "__main__":
    outs = [
        build_fig3(),
        build_fig5(),
        build_fig6(),
        build_fig7(),
        build_fig8(),
        build_fig9(),
        build_fig10(),
        build_fig11(),
    ]
    for p in outs:
        print("BUILT:", p)
    print("ALL_8_MAIN_DATA_FIGS_DONE")
