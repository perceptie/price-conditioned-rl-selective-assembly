"""Compose Fig. 1 (Option 1A, 174 x 72 mm):
600 dpi Blender 5.2.2 LTS isometric cutaway + exact camera-projected vector callouts.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from PIL import Image

from jims_style import (
    COLORS,
    OUT_AUDIT,
    OUT_MAIN,
    SRC_DIR,
    apply_jims_rcparams,
    make_audit_strip,
    mm_to_in,
    save_figure,
)


def build_fig1() -> Path:
    apply_jims_rcparams()
    base_png = SRC_DIR / "fig1_render_base.png"
    anchors = json.load(open(SRC_DIR / "fig1_anchors.json"))
    img = Image.open(base_png).convert("RGBA")
    # Composite RGBA over pure white
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    comp = Image.alpha_composite(bg, img).convert("RGB")

    fig = plt.figure(figsize=mm_to_in(174, 72))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(comp, extent=[0.0, 1.0, 0.0, 1.0], aspect="auto", zorder=1)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    def draw_callout(anchor_key: str, text_xy, text: str, ha: str, va: str = "center",
                     col: str = COLORS["ink"], accent: str | None = None, elbow_x: float | None = None,
                     bold_first: bool = True, subtext: str = ""):
        u, v = anchors[anchor_key]["u"], anchors[anchor_key]["v"]
        tx, ty = text_xy
        # Clean bent engineering leader line (0.7 pt) + crisp anchor dot
        ex = elbow_x if elbow_x is not None else (tx + (0.025 if ha == "right" else -0.025))
        ax.plot([u, ex, tx + (0.008 if ha == "right" else -0.008)], [v, ty, ty],
                color=col, lw=0.72, solid_capstyle="round", zorder=4)
        ax.scatter([u], [v], s=14, facecolor=(accent or col), edgecolor=COLORS["white"], lw=0.55, zorder=5)

        if accent is not None:
            # Small station pill badge + crisp two-line label
            ax.text(tx, ty + (0.015 if subtext else 0.0), text, ha=ha, va="center",
                    fontsize=7.6, fontweight="bold", color=col, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.18", fc=COLORS["white"], ec=accent, lw=0.85))
            if subtext:
                ax.text(tx, ty - 0.044, subtext, ha=ha, va="top",
                        fontsize=6.6, color=COLORS["baseline"], zorder=6)
        else:
            full = text if not subtext else f"{text}\n{subtext}"
            if bold_first and subtext:
                ax.text(tx, ty + 0.012, text, ha=ha, va="bottom", fontsize=7.2, fontweight="bold", color=col, zorder=6)
                ax.text(tx, ty - 0.006, subtext, ha=ha, va="top", fontsize=6.5, color=COLORS["baseline"], zorder=6)
            else:
                ax.text(tx, ty, full, ha=ha, va=va, fontsize=7.0, fontweight=("bold" if bold_first else "normal"),
                        color=col, zorder=6)

    # --- LEFT SIDE CALLOUTS ---
    draw_callout(
        "station_I", (0.242, 0.908),
        r"Inspection Station I  ($\rho_I$, $u_I$)", ha="right",
        col="#22756B", accent=COLORS["station_I"], elbow_x=0.315,
        subtext="1.2 s/read · OBS sensor reading"
    )
    draw_callout(
        "ref_artifact", (0.215, 0.725),
        "Traceable Reference Block", ha="right",
        col=COLORS["ink"], elbow_x=0.265,
        subtext="zero-bias check (30 s, ref/campaign)"
    )
    draw_callout(
        "locked_cells", (0.215, 0.545),
        "Locked Committed Cells", ha="right",
        col=COLORS["lg"], elbow_x=0.305,
        subtext="irreversible install — no re-read"
    )
    draw_callout(
        "intake_rack", (0.215, 0.355),
        "Candidate Cell Intake", ha="right",
        col=COLORS["ink"], elbow_x=0.315,
        subtext="4-slot module · fresh draw after REJ"
    )

    # --- TOP-CENTER CALLOUT (Station T Transfer Robot) ---
    u_t, v_t = anchors["station_T"]["u"], anchors["station_T"]["v"]
    ax.plot([u_t, 0.542], [v_t, 0.858], color=COLORS["station_T_edge"], lw=0.72, zorder=4)
    ax.scatter([u_t], [v_t], s=14, facecolor=COLORS["station_T"], edgecolor=COLORS["station_T_edge"], lw=0.65, zorder=5)
    ax.text(0.542, 0.935, r"Transfer Robot T  ($\rho_T$, $u_T$)", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=COLORS["station_T_edge"], zorder=6,
            bbox=dict(boxstyle="round,pad=0.18", fc=COLORS["white"], ec=COLORS["station_T_edge"], lw=0.85))
    ax.text(0.542, 0.882, "COM install (2.5 s) · REJ recycle (1.5 s)", ha="center", va="top",
            fontsize=6.5, color=COLORS["baseline"], zorder=6)

    # --- RIGHT SIDE CALLOUTS (x_text = 0.775, ha="left") ---
    draw_callout(
        "station_W", (0.765, 0.885),
        r"Welding Station W  ($\rho_W$, $u_W$)", ha="left",
        col=COLORS["station_W"], accent=COLORS["station_W"], elbow_x=0.720,
        subtext="4.0 s/module · ACC busbar weld"
    )
    draw_callout(
        "welded_module", (0.765, 0.645),
        "Finished 4-Slot Module", ha="left",
        col=COLORS["ink"], elbow_x=0.715,
        subtext="joint gate ≥ β → weld → release (L, Q)"
    )
    draw_callout(
        "recycle_bin", (0.765, 0.415),
        "Recycle Chute (REJ)", ha="left",
        col=COLORS["masc"], elbow_x=0.680,
        subtext="discarded candidates; reads count to B"
    )

    # --- BOTTOM-CENTER RETURN LOOP CALLOUT (cleanly separated from bottom disclaimer) ---
    u_r, v_r = anchors["return_rail"]["u"], anchors["return_rail"]["v"]
    ax.plot([u_r, 0.445], [v_r, 0.195], color=COLORS["signal"], lw=0.72, zorder=4)
    ax.scatter([u_r], [v_r], s=14, facecolor=COLORS["signal"], edgecolor=COLORS["white"], lw=0.55, zorder=5)
    ax.text(0.445, 0.178, "Circulating 3-Pallet Return Loop", ha="center", va="top",
            fontsize=7.2, fontweight="bold", color=COLORS["signal"], zorder=6,
            bbox=dict(boxstyle="round,pad=0.10", fc=COLORS["white"], ec="none", alpha=0.88))
    ax.text(0.445, 0.125, "pallet freed on ACC completion or order abort (ABT)", ha="center", va="top",
            fontsize=6.4, color=COLORS["baseline"], zorder=6,
            bbox=dict(boxstyle="round,pad=0.08", fc=COLORS["white"], ec="none", alpha=0.88))

    # Clean bottom-right schematic note in completely open studio white space
    ax.text(0.988, 0.022, "Engineering schematic of simulated cell · nominal (I,T,W)=(1,1,1), P=3, 480 s",
            ha="right", va="bottom", fontsize=6.2, style="italic", color=COLORS["baseline"], zorder=6)

    paths = save_figure(fig, "fig1_assembly_cell", OUT_MAIN)
    make_audit_strip(paths["png"], OUT_AUDIT / "fig1_audit.png")
    return paths["png"]


if __name__ == "__main__":
    p = build_fig1()
    print("COMPOSED_FIG1:", p)
