"""Unified visual style module for the Journal of Intelligent Manufacturing (JIMS) figures.

Locked visual specifications from SELECTED_FIGURE_SPECS.md:
- Font: Arial Regular / Bold, TrueType embedded (pdf.fonttype=42, svg.fonttype='none')
- Palette: Okabe-Ito + Paul Tol colorblind-safe semantic mapping
- Exact mother-figure dimensions: 84 mm (single-col) or 174 mm (double-col), height <= 234 mm
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

MM_PER_INCH = 25.4
ROOT = Path(__file__).resolve().parents[2]
DATA_BENCH = ROOT / "data" / "benchmarks"
CERT_DIR = ROOT / "certificates"
TABLES_3B = ROOT / "data" / "tables"
DATA_3A = DATA_BENCH
DATA_3B = ROOT / "data"
OUT_MAIN = ROOT / "figures" / "out" / "main"
OUT_OR = ROOT / "figures" / "out" / "or"
OUT_AUDIT = ROOT / "figures" / "out" / "audit"
SRC_DIR = ROOT / "figures" / "src"

# Semantic color palette (sRGB HEX)
COLORS: Dict[str, str] = {
    "lg": "#0072B2",          # SP-LG-PPO family (Okabe-Ito blue)
    "masc": "#D55E00",        # SP-MASC family (Okabe-Ito vermilion)
    "lg_eq": "#009E73",       # LG-PPO-EqBudget (Okabe-Ito bluish green)
    "lag": "#AA3377",         # PPO-Lagrangian (Paul Tol purple)
    "a2c": "#332288",         # A2C (Paul Tol indigo)
    "baseline": "#626B73",    # MASC-Cell / Rolling-SPT / FIFO-Fixed (slate)
    "station_I": "#44AA99",   # Inspection station (Paul Tol teal)
    "station_T": "#DDCC77",   # Transfer station (Paul Tol sand)
    "station_T_edge": "#8C7A2B",  # Dark border/text accent for Transfer
    "station_W": "#AA4499",   # Weld station (Paul Tol magenta-purple)
    "signal": "#263746",      # Primary control/material arrow
    "ledger_bg": "#E8EDF0",   # Ledger/neutral container fill
    "truth": "#626B73",       # Ground-truth scoring dotted arrow
    "feasible_bg": "#E4F3ED", # Y >= 0.85 feasible band
    "infeasible_bg": "#F8EDE4",  # Y < 0.85 band
    "shutdown_bg": "#D8DDE1", # L = 0 shutdown box
    "disturb_bg": "#E9E6F2",  # Campaign disturbance shading
    "ood_bg": "#EEF0F2",      # Out-of-domain >Gamma shading
    "div_neg": "#4477AA",     # Diverging negative
    "div_zero": "#F7F7F7",    # Diverging zero
    "div_pos": "#EE6677",     # Diverging positive
    "ink": "#17212B",         # Primary text / axes
    "white": "#FFFFFF",
    "grid": "#CFD5DA",
    "obj_D": "#17212B",       # Objective D (charcoal solid)
    "obj_J": "#626B73",       # Objective J (slate dashed)
}

REGIME_ORDER = [
    "light8", "light16", "busy8", "busy16", "busy32", "busy64", "overload16",
    "burst", "slow", "cv16", "cv32", "ref00", "ref10", "ref01", "ref11", "campaign",
]

REGIME_LABELS = {
    "light8": "light8",
    "light16": "light16",
    "busy8": "busy8",
    "busy16": "busy16",
    "busy32": "busy32",
    "busy64": "busy64",
    "overload16": "overload16",
    "burst": "burst",
    "slow": "slow",
    "cv16": "cv16",
    "cv32": "cv32",
    "ref00": "ref00",
    "ref10": "ref10",
    "ref01": "ref01",
    "ref11": "ref11",
    "campaign": "campaign",
}

POLICY_ORDER_12 = [
    "PD-SP-LG-PPO",
    "Pooled-SP-LG-PPO",
    "Matched-SP-LG-PPO",
    "PD-SP-MASC",
    "Pooled-SP-MASC",
    "Matched-SP-MASC",
    "LG-PPO-EqBudget",
    "PPO-Lagrangian",
    "A2C",
    "MASC-Cell",
    "Rolling-SPT",
    "FIFO-Fixed",
]

POLICY_SHORT = {
    "PD-SP-LG-PPO": "PD-SP-LG-PPO",
    "Pooled-SP-LG-PPO": "Pooled-SP-LG-PPO",
    "Matched-SP-LG-PPO": "Matched-SP-LG-PPO",
    "PD-SP-MASC": "PD-SP-MASC",
    "Pooled-SP-MASC": "Pooled-SP-MASC",
    "Matched-SP-MASC": "Matched-SP-MASC",
    "LG-PPO-EqBudget": "LG-PPO (Eq.)",
    "PPO-Lagrangian": "PPO-Lagrangian",
    "A2C": "A2C",
    "MASC-Cell": "MASC-Cell",
    "Rolling-SPT": "Rolling-SPT",
    "FIFO-Fixed": "FIFO-Fixed",
}


def mm_to_in(w_mm: float, h_mm: float) -> Tuple[float, float]:
    return (w_mm / MM_PER_INCH, h_mm / MM_PER_INCH)


def apply_jims_rcparams() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "text.color": COLORS["ink"],
        "axes.labelcolor": COLORS["ink"],
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "axes.edgecolor": COLORS["ink"],
        "axes.linewidth": 0.65,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.4,
        "grid.linestyle": "-",
        "lines.linewidth": 1.15,
        "lines.markersize": 3.8,
        "figure.facecolor": COLORS["white"],
        "axes.facecolor": COLORS["white"],
        "savefig.facecolor": COLORS["white"],
        "savefig.edgecolor": "none",
    })


def clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(direction="out", pad=2.5)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=COLORS["grid"], linewidth=0.4, zorder=0)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def add_panel_label(ax: plt.Axes, label: str, title: str = "", x_off: float = 0.0, y_off: float = 1.04) -> None:
    """Place bold panel letter + title as ONE non-overlapping string aligned on top baseline."""
    txt = f"{label}  {title}" if title else label
    ax.text(
        x_off, y_off, txt,
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=8.8, fontweight="bold", color=COLORS["ink"],
    )


def save_figure(fig: plt.Figure, stem: str, out_dir: Path = OUT_MAIN, dpi_png: int = 600) -> Dict[str, Path]:
    """Save exact fixed-canvas PDF, SVG, and 600-dpi PNG without bbox_inches='tight' distortion."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pdf": out_dir / f"{stem}.pdf",
        "svg": out_dir / f"{stem}.svg",
        "png": out_dir / f"{stem}.png",
    }
    fig.savefig(paths["pdf"], format="pdf", dpi=600)
    fig.savefig(paths["svg"], format="svg")
    fig.savefig(paths["png"], format="png", dpi=dpi_png)
    plt.close(fig)
    return paths


def make_audit_strip(png_path: Path, audit_out: Path) -> Path:
    """Create a 3-panel visual check strip: Original / Grayscale / Deuteranopia (Viénot 1999)."""
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(png_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    # sRGB to linear
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    # Grayscale luminance
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    gray_srgb = np.where(lum <= 0.0031308, lum * 12.92, 1.055 * (np.clip(lum, 0, 1) ** (1 / 2.4)) - 0.055)
    gray_rgb = np.stack([gray_srgb, gray_srgb, gray_srgb], axis=-1)
    # Viénot et al. (1999) deuteranopia simulation in linear sRGB
    M_deut = np.array([
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501,  0.047413],
        [-0.011820, 0.042940,  0.968881],
    ], dtype=np.float32)
    deut_lin = np.clip(lin @ M_deut.T, 0.0, 1.0)
    deut_srgb = np.where(deut_lin <= 0.0031308, deut_lin * 12.92, 1.055 * (deut_lin ** (1 / 2.4)) - 0.055)

    # Resize to crisp preview width (max 1400 px per copy) stacked vertically
    w, h = img.size
    scale = min(1.0, 1200.0 / w)
    nw, nh = int(w * scale), int(h * scale)
    orig_p = img.resize((nw, nh), Image.Resampling.LANCZOS)
    gray_p = Image.fromarray((np.clip(gray_rgb, 0, 1) * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.LANCZOS)
    deut_p = Image.fromarray((np.clip(deut_srgb, 0, 1) * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.LANCZOS)

    pad = 12
    canvas = Image.new("RGB", (nw, nh * 3 + pad * 2), (235, 238, 242))
    canvas.paste(orig_p, (0, 0))
    canvas.paste(gray_p, (0, nh + pad))
    canvas.paste(deut_p, (0, 2 * (nh + pad)))
    canvas.save(audit_out)
    return audit_out
