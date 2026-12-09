"""Build ALL 8 Online Resource vector data figures (Figs. S1–S8) for JIMS using unified jims_style.py.

  Fig. S1: 174 x 114 mm — D vs J objectives across norm & cell2 + J-tail to B=104
  Fig. S2: 174 x 162 mm — 2-slot heterogeneous ordering gap heatmaps + G-refinement + 3-slot static vs dynamic
  Fig. S3: 84 x 86 mm   — Incoming lot-mean drift (E3b: Anticip-EB vs gate-only vs iid vs oracle)
  Fig. S4: 174 x 156 mm — 5 warm starts + 8 order-level recipes (40 fits) + 5 full-cell PPO-Lagrangian dual traces
  Fig. S5: 174 x 168 mm — Fixed-state 7-direction 0-2Gamma price response (S/F x all/root/reread) + OOD exposure
  Fig. S6: 174 x 148 mm — Individual 5-seed fits & two-way bootstrap vs deployed ensemble (J2 & J2a, Q & Y)
  Fig. S7: 174 x 186 mm — 3-station online shadow-price bands across O/H/F stress & campaign + recovery medians
  Fig. S8: 174 x 154 mm — All 108 E6-Causal shared / isolated / interaction estimates (O/H/F x 4 regimes x 3 trees)
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from jims_style import (
    COLORS,
    ROOT,
    DATA_BENCH,
    DATA_3A,
    DATA_3B,
    OUT_AUDIT,
    OUT_OR,
    REGIME_ORDER,
    TABLES_3B,
    add_panel_label,
    apply_jims_rcparams,
    clean_axes,
    make_audit_strip,
    mm_to_in,
    save_figure,
)

SEEDS = [1381, 2731, 4621, 6481, 8017]
SEED_COLS = ["#0072B2", "#D55E00", "#009E73", "#AA3377", "#626B73"]


# =============================================================================
# FIG. S1 (174 x 114 mm): Budget Objectives (norm & cell2) & J-Tail to B=104
# =============================================================================
def build_figS1() -> Path:
    apply_jims_rcparams()
    bn = pd.read_csv(DATA_BENCH / "budget_norm.csv")
    bc = pd.read_csv(DATA_BENCH / "budget_cell2.csv")
    je = pd.read_csv(DATA_BENCH / "j_extended.csv").sort_values("B")
    jt = pd.read_csv(DATA_BENCH / "j_tail.csv").sort_values("B")

    fig = plt.figure(figsize=mm_to_in(174, 114))
    gs = gridspec.GridSpec(3, 4, height_ratios=[1.0, 1.0, 1.05], hspace=0.52, wspace=0.38,
                           left=0.075, right=0.985, top=0.915, bottom=0.085)

    cols = [
        ("D", "Qualified D"),
        ("reads", "Reads / order"),
        ("busy_D", "Busy fluid Q"),
        ("overload_D", "Overload fluid Q"),
    ]
    letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"]
    idx = 0
    for r_i, (df, rname) in enumerate([(bn, "norm"), (bc, "cell2")]):
        d_df = df[df["obj"] == "D"].sort_values("B")
        j_df = df[df["obj"] == "J"].sort_values("B")
        for c_i, (col, ylabel) in enumerate(cols):
            ax = fig.add_subplot(gs[r_i, c_i])
            clean_axes(ax, grid_axis="y")
            ax.plot(d_df["B"], d_df[col], color=COLORS["obj_D"], lw=1.15, marker="o", ms=2.8,
                    label=("D-opt" if idx == 0 else None))
            ax.plot(j_df["B"], j_df[col], color=COLORS["obj_J"], lw=1.05, ls="--", marker="D", ms=2.6,
                    mfc=COLORS["white"], mec=COLORS["obj_J"], label=("J-opt" if idx == 0 else None))
            ax.set_ylabel(ylabel, fontsize=7.3, labelpad=1.5)
            ax.set_xlabel("B" if r_i == 1 else "", fontsize=7.3)
            ax.tick_params(labelsize=6.9)
            ax.set_title(f"{letters[idx]} {rname}", loc="left", fontsize=7.8, fontweight="bold", pad=2.5)
            idx += 1

    # Bottom row: (i) log10 failprob to B=104 (cols 0-1), (j) J-opt reads to B=104 (cols 2-3)
    ax_i = fig.add_subplot(gs[2, 0:2])
    clean_axes(ax_i, grid_axis="y")
    ax_i.semilogy(jt["B"], jt["failprob"], color=COLORS["lg"], lw=1.2, label="J-tail (B=2..104)")
    ax_i.semilogy(je["B"], je["failprob"], color=COLORS["masc"], lw=0, marker="o", ms=3.5, label="J-extended checks")
    ax_i.set_xlabel("Read budget B", fontsize=7.8)
    ax_i.set_ylabel("Release fail prob. (1 − J)", fontsize=7.6)
    ax_i.tick_params(labelsize=7.2)
    ax_i.legend(loc="lower left", frameon=False, fontsize=7.0)
    ax_i.set_title("(i) Release-tail failure probability (log scale)", loc="left", fontsize=8.0, fontweight="bold", pad=3.0)

    ax_j = fig.add_subplot(gs[2, 2:4])
    clean_axes(ax_j, grid_axis="y")
    ax_j.plot(jt["B"], jt["reads"], color=COLORS["lg"], lw=1.2, label="J-tail reads/order")
    ax_j.plot(je["B"], je["reads"], color=COLORS["masc"], lw=0, marker="o", ms=3.5, label="J-extended checks")
    r104 = float(jt[jt["B"] == 104]["reads"].iloc[0])
    ax_j.annotate(f"B=104: {r104:.3f} reads", (104, r104), xytext=(-58, -14), textcoords="offset points",
                  fontsize=7.2, fontweight="bold", color=COLORS["lg"])
    ax_j.set_xlabel("Read budget B", fontsize=7.8)
    ax_j.set_ylabel("Expected reads / order", fontsize=7.6)
    ax_j.tick_params(labelsize=7.2)
    ax_j.set_title("(j) Bounded J-opt inspection burden to B = 104", loc="left", fontsize=8.0, fontweight="bold", pad=3.0)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.99), ncol=2, frameon=False, fontsize=8.0)

    paths = save_figure(fig, "figS1_budget_objectives_tail", OUT_OR)
    return paths["png"]


# =============================================================================
# FIG. S2 (174 x 162 mm): 2-Slot Ordering Heatmaps + G-Refinement + 3-Slot DP
# =============================================================================
def build_figS2() -> Path:
    apply_jims_rcparams()
    b1 = pd.read_csv(DATA_BENCH / "b1.csv")
    b1_f = pd.read_csv(DATA_BENCH / "b1_fine.csv")
    b1_251 = pd.read_csv(DATA_BENCH / "b1_G251.csv")

    fig = plt.figure(figsize=mm_to_in(174, 162))
    gs = gridspec.GridSpec(3, 2, height_ratios=[1.15, 0.85, 1.05], hspace=0.45, wspace=0.25,
                           left=0.27, right=0.91, top=0.94, bottom=0.065)

    # (a) Top full-width: 2-slot ordering gap (omega=0) heatmap across (case, b, beta) x B
    ax_a = fig.add_subplot(gs[0, :])
    sub0 = b1[b1["omega"] == 0.0].copy()
    sub0["row_id"] = sub0.apply(lambda r: f"{str(r['case']).replace('hetero_','h_')} b={r['b']:.2g} β={r['beta']:.2f}", axis=1)
    piv = sub0.pivot_table(index="row_id", columns="B", values="gapD_pp", aggfunc="mean")
    # Select up to 12 most informative rows (largest abs range) so labels stay crisp!
    order_rows = piv.abs().max(axis=1).sort_values(ascending=False).head(12).index.tolist()
    piv_top = piv.loc[sorted(order_rows)]
    cmap = LinearSegmentedColormap.from_list("jims_div", [COLORS["div_neg"], COLORS["div_zero"], COLORS["div_pos"]], N=256)
    vmax = max(14.0, float(np.nanmax(np.abs(piv_top.values))))
    im = ax_a.imshow(piv_top.values, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax_a.set_yticks(np.arange(len(piv_top.index)))
    ax_a.set_yticklabels(piv_top.index, fontsize=6.7)
    ax_a.set_xticks(np.arange(len(piv_top.columns)))
    ax_a.set_xticklabels([str(int(c)) for c in piv_top.columns], fontsize=7.0)
    ax_a.set_xlabel(r"Read budget $B$ ($\omega = 0$, deterministic 2-slot DP)", fontsize=7.8)
    cb = fig.colorbar(im, ax=ax_a, fraction=0.025, pad=0.015)
    cb.set_label(r"$D_{12} - D_{21}$ (pp)", fontsize=7.4)
    cb.ax.tick_params(labelsize=6.8)
    ax_a.set_title(r"(a) Two-slot ordering advantage $D_{12}-D_{21}$ (pp; top 12 slices)", loc="left", fontsize=8.3, fontweight="bold", pad=3.5)

    # (b) Grid refinement verification: G=151 & G=251 vs G=101
    ax_b = fig.add_subplot(gs[1, :])
    clean_axes(ax_b, grid_axis="x")
    ax_b.axvline(0.0, color=COLORS["ink"], ls="--", lw=0.75)
    m151 = pd.merge(b1_f, b1, on=["case", "b", "beta", "B", "omega"], suffixes=("_151", "_101"))
    d151 = m151["gapD_pp_151"] - m151["gapD_pp_101"]
    b1_z = b1[b1["omega"] == 0.0]
    m251 = pd.merge(b1_251, b1_z, on=["case", "b", "beta", "B"], suffixes=("_251", "_101"))
    d251 = m251["gapD_pp_251"] - m251["gapD_pp_101"]
    rng = np.random.default_rng(7)
    ax_b.scatter(d151, np.ones(len(d151)) + rng.uniform(-0.18, 0.18, len(d151)), s=12, color=COLORS["lg"], alpha=0.55, label=f"G=151 − G=101 (n={len(d151)}, max |Δ|={d151.abs().max():.3f} pp)")
    ax_b.scatter(d251, np.zeros(len(d251)) + rng.uniform(-0.12, 0.12, len(d251)), s=26, marker="D", color=COLORS["masc"], label=f"G=251 − G=101 (n={len(d251)}, max |Δ|={d251.abs().max():.3f} pp)")
    ax_b.set_yticks([0, 1])
    ax_b.set_yticklabels(["G=251 vs 101", "G=151 vs 101"], fontsize=7.6)
    ax_b.set_xlabel(r"Grid-refinement difference in $D_{12}-D_{21}$ (pp)", fontsize=7.8)
    ax_b.legend(loc="upper left", frameon=False, fontsize=7.0)
    ax_b.set_title("(b) Discretization stability of two-slot ordering gap", loc="left", fontsize=8.3, fontweight="bold", pad=3.5)

    # (c, d) 3-slot static 6 permutations vs adaptive DP (sensor G=101, spread G=71)
    for ci, (fname, lab, ttl) in enumerate([
        ("b2_sensor_b0.8_G101.json", "(c)", "3-slot sensor (G=101)"),
        ("b2_spread_G71.json", "(d)", "3-slot spread (G=71)"),
    ]):
        ax = fig.add_subplot(gs[2, ci])
        clean_axes(ax, grid_axis="y")
        d = json.load(open(DATA_BENCH / fname))
        stat_dict = d["static"]
        dyn_dict = d["dynamic"]
        best_stat = np.max(np.array(list(stat_dict.values())), axis=0)
        best_dyn = np.max(np.array(list(dyn_dict.values())), axis=0)
        bs = np.arange(len(best_dyn))
        for p_idx, (perm, vals) in enumerate(stat_dict.items()):
            ax.plot(bs, vals, color=COLORS["grid"], lw=0.85, zorder=2, label=("6 static orders" if p_idx == 0 else None))
        ax.plot(bs, best_stat, color=COLORS["masc"], lw=1.25, ls="--", zorder=3, label="Best static envelope")
        ax.plot(bs, best_dyn, color=COLORS["lg"], lw=1.35, zorder=4, label="Adaptive dynamic DP")
        max_gap_pp = 100.0 * float(np.max(best_dyn - best_stat))
        ax.text(0.04, 0.92, f"max dyn − best static\n= +{max_gap_pp:.4f} pp", transform=ax.transAxes,
                ha="left", va="top", fontsize=7.1, fontweight="bold", color=COLORS["lg"])
        ax.set_xlabel("Read budget B", fontsize=7.8)
        ax.set_ylabel("Qualified delivery prob. D" if ci == 0 else "", fontsize=7.8)
        ax.tick_params(labelsize=7.2)
        ax.set_title(f"{lab} {ttl}", loc="left", fontsize=8.1, fontweight="bold", pad=3.0)
        if ci == 0:
            ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.50), frameon=False, fontsize=6.9)

    paths = save_figure(fig, "figS2_heterogeneous_ordering", OUT_OR)
    return paths["png"]


# =============================================================================
# FIG. S3 (84 x 86 mm): Incoming Lot-Mean Drift (E3b Anticip-EB vs Gate-Only)
# =============================================================================
def build_figS3() -> Path:
    apply_jims_rcparams()
    df = pd.read_csv(DATA_BENCH / "e3b_lot_drift_counts.csv")
    agg = df.groupby(["mu", "mode"], as_index=False)[["qualified", "delivered", "orders"]].sum()
    agg["D_pct"] = 100.0 * agg["qualified"] / agg["orders"]
    agg["Y_pct"] = 100.0 * agg["qualified"] / agg["delivered"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=mm_to_in(84, 86), sharex=True)
    fig.subplots_adjust(left=0.18, right=0.96, top=0.80, bottom=0.11, hspace=0.26)

    modes = [
        ("oracle", "Oracle (true μ)", COLORS["baseline"], ":", "^", False),
        ("anticip", "Anticip-EB-MASC", COLORS["lg"], "-", "o", True),
        ("gate", "Gate-only EB", COLORS["masc"], "--", "s", False),
        ("iid", "Nominal i.i.d.", COLORS["lag"], "-.", "D", False),
    ]
    for mode, lbl, col, ls, mk, filled in modes:
        s = agg[agg["mode"] == mode].sort_values("mu")
        ax1.plot(s["mu"], s["D_pct"], color=col, ls=ls, lw=1.2, marker=mk, ms=4.0,
                 mfc=(col if filled else COLORS["white"]), mec=col, label=lbl)
        ax2.plot(s["mu"], s["Y_pct"], color=col, ls=ls, lw=1.2, marker=mk, ms=4.0,
                 mfc=(col if filled else COLORS["white"]), mec=col)

    clean_axes(ax1, grid_axis="y")
    clean_axes(ax2, grid_axis="y")
    ax2.axhline(85.0, color=COLORS["ink"], ls="--", lw=0.75)
    ax1.set_ylabel("Qualified / orders (%)", fontsize=7.8)
    ax2.set_ylabel("Conditional yield Y (%)", fontsize=7.8)
    ax2.set_xlabel("Incoming lot-mean shift μ / τ", fontsize=8.0)
    ax2.set_xticks([0.0, 0.25, 0.5, 0.75])
    ax1.set_title("(a) Qualified delivery per order", loc="left", fontsize=8.1, fontweight="bold", pad=3.0)
    ax2.set_title("(b) Conditional qualified yield", loc="left", fontsize=8.1, fontweight="bold", pad=3.0)
    ax1.tick_params(labelsize=7.4); ax2.tick_params(labelsize=7.4)
    fig.legend(loc="upper center", bbox_to_anchor=(0.54, 0.99), ncol=2, frameon=False, fontsize=7.0, columnspacing=0.8)

    paths = save_figure(fig, "figS3_lot_drift_calibration", OUT_OR)
    return paths["png"]


# =============================================================================
# FIG. S4 (174 x 156 mm): 5 Warm Starts + 8 Order Recipes + PPO-Lagrangian Duals
# =============================================================================
def build_figS4() -> Path:
    apply_jims_rcparams()
    fig = plt.figure(figsize=mm_to_in(174, 156))
    gs = gridspec.GridSpec(4, 3, height_ratios=[0.95, 1.0, 1.0, 1.0], hspace=0.52, wspace=0.28,
                           left=0.07, right=0.985, top=0.94, bottom=0.06)

    # Distinct linestyles and markers so all 5 seeds remain distinguishable in color and grayscale
    seed_ls = ["-", "--", "-.", ":", (0, (4, 1.5, 1, 1.5))]
    seed_mk = ["o", "s", "^", "D", "v"]

    # Row 0: (a) Warm starts (col 0) | (b) PPO-Lag lambda_I (col 1) | (c) PPO-Lag lambda_T (col 2)
    ax_w = fig.add_subplot(gs[0, 0])
    clean_axes(ax_w, grid_axis="y")
    for si, sd in enumerate(SEEDS):
        df = pd.read_csv(DATA_3B / "warm" / f"cell_full_{sd}.csv")
        df["bin"] = (df["environment_steps"] // 150000)
        g = df.groupby("bin", as_index=False)[["environment_steps", "qualification"]].mean()
        ax_w.plot(g["environment_steps"] / 1e6, g["qualification"], color=SEED_COLS[si], ls=seed_ls[si], lw=1.0, label=str(sd))
    ax_w.set_title("(a) Warm starts (stage-1)", loc="left", fontsize=7.9, fontweight="bold", pad=2.5)
    ax_w.set_xlabel("Env. steps (M)", fontsize=7.2)
    ax_w.set_ylabel("Qualification rate", fontsize=7.2)
    ax_w.tick_params(labelsize=6.9)

    ax_li = fig.add_subplot(gs[0, 1])
    ax_lt = fig.add_subplot(gs[0, 2])
    clean_axes(ax_li, grid_axis="y"); clean_axes(ax_lt, grid_axis="y")
    for si, sd in enumerate(SEEDS):
        c = json.load(gzip.open(ROOT / "models" / "training_curves" / f"collector_{sd}.json.gz", "rt"))
        h = c["history"]
        xs = np.cumsum([e["optimized_decisions"] for e in h]) / 1e6
        ax_li.plot(xs, [e["lambda_I"] for e in h], color=SEED_COLS[si], ls=seed_ls[si], lw=1.0)
        ax_lt.plot(xs, [e["lambda_T"] for e in h], color=SEED_COLS[si], ls=seed_ls[si], lw=1.0)
    ax_li.set_title(r"(b) PPO-Lag dual $\lambda_I$", loc="left", fontsize=7.9, fontweight="bold", pad=2.5)
    ax_lt.set_title(r"(c) PPO-Lag dual $\lambda_T$", loc="left", fontsize=7.9, fontweight="bold", pad=2.5)
    ax_li.set_xlabel("Cell decisions (M)", fontsize=7.2); ax_lt.set_xlabel("Cell decisions (M)", fontsize=7.2)
    ax_li.set_ylabel("Dual multiplier", fontsize=7.2)
    ax_li.tick_params(labelsize=6.9); ax_lt.tick_params(labelsize=6.9)

    # Rows 1-3: 8 independent-order recipes across 9 slots (leave 9th slot for clean seed legend!)
    recipes = [
        ("full", "(d) Full SP-LG-PPO"),
        ("no_switch", "(e) No intra-order switch"),
        ("old_sampler", "(f) Old price sampler"),
        ("no_anchor", "(g) No zero-price anchor"),
        ("no_curriculum", "(h) No curriculum ramp"),
        ("price_blind", "(i) Price-blind (5/5 collapse)"),
        ("lg", "(j) LG-PPO-EqBudget"),
        ("a2c", "(k) Synchronous A2C"),
    ]
    for ri, (rec, ttl) in enumerate(recipes):
        r_row = 1 + ri // 3
        r_col = ri % 3
        ax = fig.add_subplot(gs[r_row, r_col])
        clean_axes(ax, grid_axis="y")
        for si, sd in enumerate(SEEDS):
            df = pd.read_csv(ROOT / "models" / "training_curves" / f"{rec}_{sd}.csv.gz")
            # Bin every 300 updates
            df["bin"] = (df["update"] - 1) // 300
            g = df.groupby("bin", as_index=False)[["qualified", "ended"]].sum()
            rate = g["qualified"] / np.maximum(1, g["ended"])
            xs = (g["bin"] + 1) * 300
            ax.plot(xs, rate, color=SEED_COLS[si], ls=seed_ls[si], lw=1.0, marker=seed_mk[si], ms=2.6, mfc=(SEED_COLS[si] if si % 2 == 0 else COLORS["white"]))
        ax.set_ylim(-0.04, 1.04)
        ax.set_xticks([300, 900, 1500, 1800])
        ax.set_title(ttl, loc="left", fontsize=7.8, fontweight="bold", pad=2.5)
        if r_col == 0:
            ax.set_ylabel("Qual. / ended", fontsize=7.2)
        if r_row == 3 or ri in (6, 7):
            ax.set_xlabel("PPO / A2C update", fontsize=7.2)
        ax.tick_params(labelsize=6.9)

    # 9th slot: crisp legend + training budget box
    ax_leg = fig.add_subplot(gs[3, 2])
    ax_leg.axis("off")
    handles = [mpl.lines.Line2D([], [], color=SEED_COLS[i], ls=seed_ls[i], marker=seed_mk[i], ms=3.5, mfc=(SEED_COLS[i] if i % 2 == 0 else COLORS["white"]), lw=1.3, label=f"Seed {SEEDS[i]}") for i in range(5)]
    ax_leg.legend(handles=handles, loc="center", frameon=True, facecolor=COLORS["ledger_bg"],
                  edgecolor=COLORS["grid"], fontsize=7.5, title="5 Training Seeds", title_fontsize=8.0)

    paths = save_figure(fig, "figS4_training_diagnostics", OUT_OR)
    return paths["png"]


# =============================================================================
# FIG. S5 (174 x 168 mm): Fixed-State 7-Direction Response + OOD Exposure
# =============================================================================
def build_figS5() -> Path:
    apply_jims_rcparams()
    s_sum = json.load(open(DATA_3B / "fixed_states" / "S_summary.json"))
    f_sum = json.load(open(DATA_3B / "fixed_states" / "F_summary.json"))
    cl = pd.read_csv(TABLES_3B / "closed_loop.csv")

    dirs = [
        ([1, 0, 0], "I"), ([0, 1, 0], "T"), ([0, 0, 1], "W"),
        ([1, 1, 0], "I+T"), ([1, 0, 1], "I+W"), ([0, 1, 1], "T+W"), ([1, 1, 1], "I+T+W"),
    ]
    scales = [0.25, 0.5, 1.0, 1.5, 2.0]

    fig = plt.figure(figsize=mm_to_in(174, 168))
    gs = gridspec.GridSpec(4, 1, height_ratios=[1.0, 1.0, 1.0, 0.95], hspace=0.46,
                           left=0.08, right=0.985, top=0.915, bottom=0.085)

    # Top 3 bands: F split x (all, root, reread) across all 7 price directions (concise, crystal clear!)
    for gi, (grp, lab, ttl) in enumerate([
        ("all", "(a)", "F reachable states: all (n = 20,000)"),
        ("root", "(b)", "F reachable states: root (n = 2,432)"),
        ("reread", "(c)", "F reachable states: reread-eligible"),
    ]):
        ax = fig.add_subplot(gs[gi])
        clean_axes(ax, grid_axis="y")
        # Plot each of 7 direction segments cleanly separated on x-axis
        x_ticks, x_labels = [], []
        for di, (dvec, dname) in enumerate(dirs):
            base_x = di * 6.0
            xs = np.array([base_x + j for j in range(len(scales))])
            ax.axvspan(base_x + 2.5, base_x + 4.4, color=COLORS["ood_bg"], zorder=0)
            ax.axvline(base_x + 2.0, color=COLORS["grid"], ls=":", lw=0.7, zorder=1)
            for pol, col, mk, lw, lbl in [
                ("LG-PPO_deploy", COLORS["lg"], "o", 1.25, "SP-LG-PPO (×5)"),
                ("MASC_deploy", COLORS["masc"], "s", 1.25, "SP-MASC (tree)"),
            ]:
                ys = []
                for sc in scales:
                    rec = [r for r in f_sum if r["policy"] == pol and r["group"] == grp and r["direction_scale"] == dvec + [sc]][0]
                    ys.append(100.0 * rec["changed"] / max(1, rec["states"]))
                ax.plot(xs, ys, color=col, lw=lw, marker=mk, ms=2.8, label=(lbl if (gi == 0 and di == 0) else None), zorder=4)
            # Light individual seed traces
            for sd in SEEDS:
                ys_s = []
                for sc in scales:
                    rec = [r for r in f_sum if r["policy"] == f"LG-PPO_{sd}" and r["group"] == grp and r["direction_scale"] == dvec + [sc]]
                    if rec:
                        ys_s.append(100.0 * rec[0]["changed"] / max(1, rec[0]["states"]))
                if len(ys_s) == len(scales):
                    ax.plot(xs, ys_s, color=COLORS["lg"], lw=0.45, alpha=0.35, zorder=3)
            x_ticks.append(base_x + 2.0)
            x_labels.append(dname)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels, fontsize=7.6)
        ax.set_ylim(-4, 106)
        ax.set_ylabel("Changed (%)", fontsize=7.6)
        ax.tick_params(labelsize=7.1)
        ax.set_title(f"{lab} {ttl}  [each segment: 0.25→2Γ; shaded >Γ]", loc="left", fontsize=8.0, fontweight="bold", pad=2.5)

    handles_s5, labels_s5 = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles_s5, labels_s5, loc="upper center", bbox_to_anchor=(0.54, 0.988), ncol=2, frameon=False, fontsize=7.6)

    # Bottom band (d): Observed out-of-domain price fraction across F regimes
    ax_d = fig.add_subplot(gs[3])
    clean_axes(ax_d, grid_axis="y")
    sub_cl = cl[(cl["split"] == "F") & (cl["fit_label"] == "deploy")]
    xs_r = np.arange(len(REGIME_ORDER))
    for pol, col, mk, dx, lbl in [
        ("PD-SP-LG-PPO", COLORS["lg"], "o", -0.15, "PD-SP-LG-PPO"),
        ("PD-SP-MASC", COLORS["masc"], "s", +0.15, "PD-SP-MASC"),
    ]:
        s = sub_cl[sub_cl["policy"] == pol].set_index("tag")
        vals = [100.0 * float(s.loc[rg, "ood_per_decision"]) for rg in REGIME_ORDER]
        ax_d.scatter(xs_r + dx, vals, s=24, color=col, marker=mk, label=lbl, zorder=4)
    ax_d.set_xticks(xs_r)
    ax_d.set_xticklabels(REGIME_ORDER, rotation=32, ha="right", fontsize=7.1)
    ax_d.set_ylabel("OOD price (%)", fontsize=7.6)
    ax_d.tick_params(labelsize=7.1)
    ax_d.set_ylim(-0.04, 0.45)
    ax_d.text(0.98, 0.78, "0.000% out-of-domain across all 16 regimes (all closed-loop ρ stay inside Γ)",
              transform=ax_d.transAxes, ha="right", va="center", fontsize=7.2, fontweight="bold", color=COLORS["lg"])
    ax_d.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.3)
    ax_d.set_title("(d) Observed closed-loop out-of-domain (>Γ) price decisions on F", loc="left", fontsize=8.0, fontweight="bold", pad=2.5)

    paths = save_figure(fig, "figS5_fixed_state_ood", OUT_OR)
    return paths["png"]


# =============================================================================
# FIG. S6 (174 x 148 mm): Individual Fits & Two-Way Bootstrap vs Ensemble
# =============================================================================
def build_figS6() -> Path:
    apply_jims_rcparams()
    ind = pd.read_csv(TABLES_3B / "individual_fits_two_way_absolute.csv")
    tw = pd.read_csv(TABLES_3B / "two_way_seed_shift.csv")
    cl = pd.read_csv(TABLES_3B / "closed_loop.csv")
    ab = pd.read_csv(TABLES_3B / "ablation.csv")
    pi = pd.read_csv(TABLES_3B / "paired_inference.csv")

    cl_f = cl[(cl["split"] == "F") & (cl["fit_label"] == "deploy")].set_index(["tag", "policy"])
    ab_f = ab[(ab["split"] == "F") & (ab["fit_label"] == "deploy")].set_index(["tag", "recipe"])
    pi_f = pi[pi["split"] == "F"].set_index(["family", "case", "metric", "terms"])

    fig = plt.figure(figsize=mm_to_in(174, 148))
    gs = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.25,
                           left=0.085, right=0.98, top=0.92, bottom=0.085)

    # (a) Absolute Q (J2+J2a): deployed ensemble x vs 5-seed mean & two-way CI y
    # (b) Absolute Y (%) (J2+J2a)
    for mi, (metric, mult, lab, ttl, unit) in enumerate([
        ("Q", 1.0, "(a)", "Absolute Q: 5-seed fits vs. deployed ensemble", "mod./480 s"),
        ("Y", 100.0, "(b)", "Absolute Y: 5-seed fits vs. deployed ensemble", "%"),
    ]):
        ax = fig.add_subplot(gs[0, mi])
        clean_axes(ax, grid_axis="both")
        sub = ind[ind["metric"] == metric]
        xs, ys, los, his = [], [], [], []
        for _, r in sub.iterrows():
            if pd.isna(r["mean"]) or pd.isna(r["interval"]):
                continue
            fam, case, pol = r["family"], r["case"], r["policy_or_recipe"]
            try:
                if fam == "J2":
                    xv = float(cl_f.loc[(case, pol), "Q_per480" if metric == "Q" else "Y"]) * mult
                else:
                    xv = float(ab_f.loc[(case, pol), "Q_per480" if metric == "Q" else "Y"]) * mult
            except KeyError:
                continue
            if np.isnan(xv):
                continue
            iv = json.loads(r["interval"])
            if iv is None or any(v is None for v in iv):
                continue
            yv = float(r["mean"]) * mult
            xs.append(xv); ys.append(yv); los.append(float(iv[0]) * mult); his.append(float(iv[1]) * mult)
            seeds_v = json.loads(r["per_seed"])
            for sv in seeds_v:
                if sv is not None:
                    ax.scatter([xv], [float(sv) * mult], s=5, color=COLORS["grid"], alpha=0.55, zorder=2)
        xs, ys, los, his = np.array(xs), np.array(ys), np.array(los), np.array(his)
        lo_lim = min(xs.min(), los.min()) - 0.5
        hi_lim = max(xs.max(), his.max()) + 0.5
        ax.plot([lo_lim, hi_lim], [lo_lim, hi_lim], color=COLORS["ink"], ls="--", lw=0.75, zorder=1)
        ax.errorbar(xs, ys, yerr=[np.maximum(0, ys - los), np.maximum(0, his - ys)],
                    fmt="o", ms=3.0, color=COLORS["lg"], ecolor=COLORS["lg"], elinewidth=0.6, alpha=0.75, zorder=3)
        ax.set_xlabel(f"Deployed ensemble {metric} ({unit})", fontsize=7.8)
        ax.set_ylabel(f"Single-fit mean & two-way CI ({unit})", fontsize=7.8)
        ax.set_title(f"{lab} {ttl}", loc="left", fontsize=8.0, fontweight="bold", pad=3.0)
        ax.tick_params(labelsize=7.1)

    # (c, d) Paired differences: deployed delta x vs two-way seed×shift delta y
    for mi, (metric, lab, ttl, unit) in enumerate([
        ("Q", "(c)", "Paired ΔQ: two-way seed×shift vs. ensemble", "mod./480 s"),
        ("Y", "(d)", "Paired ΔY: two-way seed×shift vs. ensemble", "pp"),
    ]):
        ax = fig.add_subplot(gs[1, mi])
        clean_axes(ax, grid_axis="both")
        sub = tw[tw["metric"] == metric]
        xs, ys, los, his = [], [], [], []
        for _, r in sub.iterrows():
            if pd.isna(r["mean"]) or pd.isna(r["interval"]):
                continue
            key = (r["family"], r["case"], metric, r["terms"])
            if key not in pi_f.index:
                continue
            xv = float(pi_f.loc[key, "delta"])
            iv = json.loads(r["interval"])
            if np.isnan(xv) or iv is None or any(v is None for v in iv):
                continue
            yv = float(r["mean"])
            xs.append(xv); ys.append(yv); los.append(float(iv[0])); his.append(float(iv[1]))
        xs, ys, los, his = np.array(xs), np.array(ys), np.array(los), np.array(his)
        lo_lim = min(xs.min(), ys.min()) - 0.5
        hi_lim = max(xs.max(), ys.max()) + 0.5
        ax.axhline(0, color=COLORS["grid"], lw=0.7); ax.axvline(0, color=COLORS["grid"], lw=0.7)
        ax.plot([lo_lim, hi_lim], [lo_lim, hi_lim], color=COLORS["ink"], ls="--", lw=0.75, zorder=1)
        ax.errorbar(xs, ys, yerr=[np.maximum(0, ys - los), np.maximum(0, his - ys)],
                    fmt="s", ms=2.8, color=COLORS["masc"], ecolor=COLORS["masc"], elinewidth=0.55, alpha=0.7, zorder=3)
        ax.set_xlabel(f"Deployed ensemble Δ{metric} ({unit})", fontsize=7.8)
        ax.set_ylabel(f"Two-way seed×shift Δ{metric} ({unit})", fontsize=7.8)
        ax.set_title(f"{lab} {ttl}", loc="left", fontsize=8.0, fontweight="bold", pad=3.0)
        ax.tick_params(labelsize=7.1)

    paths = save_figure(fig, "figS6_individual_vs_ensemble", OUT_OR)
    return paths["png"]


# =============================================================================
# FIG. S7 (174 x 186 mm): Shadow-Price Bands Across O/H/F Stress & Campaign
# =============================================================================
def build_figS7() -> Path:
    apply_jims_rcparams()
    cl = pd.read_csv(TABLES_3B / "closed_loop.csv")
    pb = pd.read_csv(TABLES_3B / "price_bands.csv.gz")

    panels = [
        ("O", "burst"), ("H", "burst"), ("F", "burst"),
        ("O", "slow"), ("H", "slow"), ("F", "slow"),
        ("F", "ref00"), ("F", "ref11"), ("F", "campaign"),
    ]
    fig = plt.figure(figsize=mm_to_in(174, 186))
    gs = gridspec.GridSpec(3, 3, hspace=0.45, wspace=0.22,
                           left=0.075, right=0.985, top=0.92, bottom=0.065)

    letters = [f"({chr(ord('a') + i)})" for i in range(9)]
    for pi, (spl, tag) in enumerate(panels):
        ax = fig.add_subplot(gs[pi // 3, pi % 3])
        clean_axes(ax, grid_axis="y")
        sub_cl = cl[(cl["split"] == spl) & (cl["tag"] == tag) & (cl["fit_label"] == "deploy")]
        for pol, ls, alpha_band, lbl_pref in [
            ("PD-SP-LG-PPO", "-", 0.16, "LG"),
            ("PD-SP-MASC", "--", 0.08, "MASC"),
        ]:
            rows = sub_cl[sub_cl["policy"] == pol]
            if len(rows) == 0:
                continue
            pk = rows["physical_key"].iloc[0]
            sub_pb = pb[pb["physical_key"] == pk]
            # Plot Inspection (0) and Transfer (1) cleanly (Weld=0 near-baseline)
            for sid, col, sname in [(0, COLORS["station_I"], "I"), (1, COLORS["station_T_edge"], "T")]:
                s = sub_pb[sub_pb["station"] == sid].sort_values("start")
                if len(s) == 0:
                    continue
                x_step = np.append(s["start"].values, s["start"].values[-1] + 20.0)
                ym = np.append(s["mean"].values, s["mean"].values[-1])
                ylo = np.append(s["pointwise_lo"].values, s["pointwise_lo"].values[-1])
                yhi = np.append(s["pointwise_hi"].values, s["pointwise_hi"].values[-1])
                ax.fill_between(x_step, ylo, yhi, step="post", color=col, alpha=alpha_band, lw=0)
                ax.step(x_step, ym, where="post", color=col, ls=ls, lw=1.0,
                        label=(rf"{lbl_pref} $\rho_{{{sname}}}$" if pi == 0 else None))
        ax.set_title(f"{letters[pi]} {spl} · {tag}", loc="left", fontsize=8.0, fontweight="bold", pad=2.5)
        if pi % 3 == 0:
            ax.set_ylabel("Shadow price", fontsize=7.5)
        if pi // 3 == 2:
            ax.set_xlabel("Time t (s)", fontsize=7.5)
        ax.tick_params(labelsize=6.9)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.985), ncol=4, frameon=False, fontsize=7.6)

    paths = save_figure(fig, "figS7_price_bands_all", OUT_OR)
    return paths["png"]


# =============================================================================
# FIG. S8 (174 x 154 mm): All 108 E6-Causal Shared / Isolated / Interaction
# =============================================================================
def build_figS8() -> Path:
    apply_jims_rcparams()
    e6 = pd.read_csv(DATA_BENCH / "e6_causal_paired.csv")
    batches = [("original", "O"), ("holdout", "H"), ("fresh", "F")]
    ests = [("shared", "Shared"), ("isolated", "Isolated"), ("interaction", "Interaction")]
    regimes = ["sensor16", "sensor32", "spread16", "spread32"]
    pols = [
        ("Pure-Zero-Price MASC", "Pure-0", COLORS["masc"], "s"),
        ("MASC-Cell", "MASC-C", COLORS["baseline"], "^"),
        ("SP-MASC (PD-Online)", "PD-Tree", COLORS["lg"], "o"),
    ]

    fig = plt.figure(figsize=mm_to_in(174, 154))
    gs = gridspec.GridSpec(3, 3, hspace=0.26, wspace=0.14,
                           left=0.185, right=0.985, top=0.91, bottom=0.07)

    row_keys = [(rg, p_full, p_sh, col, mk) for rg in regimes for (p_full, p_sh, col, mk) in pols]
    ys = np.arange(len(row_keys))[::-1]
    ylabels = [f"{rg} · {p_sh}" for (rg, _, p_sh, _, _) in row_keys]

    letters = [f"({chr(ord('a') + i)})" for i in range(9)]
    p_idx = 0
    for bi, (bkey, blab) in enumerate(batches):
        for ei, (ekey, elab) in enumerate(ests):
            ax = fig.add_subplot(gs[bi, ei])
            clean_axes(ax, grid_axis="x")
            ax.axvline(0.0, color=COLORS["ink"], ls="--", lw=0.75, zorder=2)
            sub = e6[(e6["batch"] == bkey) & (e6["estimand"] == ekey)]
            for ri, (rg, p_full, _, col, mk) in enumerate(row_keys):
                if ri % 3 == 0 and ri > 0:
                    ax.axhline(ys[ri] + 0.5, color=COLORS["grid"], ls=":", lw=0.6)
                rec = sub[(sub["regime"] == rg) & (sub["policy"] == p_full)].iloc[0]
                d, lo, hi = float(rec["delta"]), float(rec["ci_low"]), float(rec["ci_high"])
                sig = float(rec["p_holm"]) < 0.05
                ax.plot([lo, hi], [ys[ri], ys[ri]], color=col, lw=0.85, zorder=3)
                ax.scatter([d], [ys[ri]], s=16, color=col, marker=mk, zorder=4)
                if sig:
                    ax.text(7.78, ys[ri] - 0.05, "*", ha="right", va="center", fontsize=7.5, fontweight="bold", color=col)
            ax.set_xlim(-2.30, 8.00)
            ax.set_xticks([-2, 0, 2, 4, 6])
            ax.set_ylim(-0.6, len(row_keys) - 0.4)
            ax.set_yticks(ys)
            if ei == 0:
                ax.set_yticklabels(ylabels, fontsize=6.4)
            else:
                ax.set_yticklabels([])
                ax.tick_params(axis="y", length=0)
            if bi < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Easy − Hard (mod./480 s)", fontsize=7.3)
            ax.tick_params(axis="x", labelsize=6.9)
            ax.set_title(f"{letters[p_idx]} {blab} · {elab}", loc="left", fontsize=7.8, fontweight="bold", pad=2.5)
            p_idx += 1

    paths = save_figure(fig, "figS8_all_causal_interactions", OUT_OR)
    return paths["png"]


if __name__ == "__main__":
    outs = [
        build_figS1(),
        build_figS2(),
        build_figS3(),
        build_figS4(),
        build_figS5(),
        build_figS6(),
        build_figS7(),
        build_figS8(),
    ]
    for p in outs:
        print("BUILT_OR:", p)
    print("ALL_8_OR_FIGS_DONE")
