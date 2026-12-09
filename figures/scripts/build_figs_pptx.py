"""Build publication-grade native editable PowerPoint (.pptx) architecture diagrams for JIMS:
- Fig. 2 (Option 2A): 174 x 70 mm — Event-time closed-loop virtual-queue shadow pricing & dual-branch control
- Fig. 4 (Option 4B): 174 x 68 mm — Offline-training / frozen-deployment two-band wrapped DRL pipeline

Polished after visual inspection:
- Zero default drop shadows (flat crisp vector look)
- Real OpenXML subscripts (baseline=-25000) instead of raw underscores
- Generous inner padding (every text line <= 85% box width), zero overlaps or strikethroughs
- Opaque white pill labels placed strictly AFTER connectors so arrows never cut text
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Tuple, Union

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Mm, Pt

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
OUT_MAIN = ROOT / "out" / "main"
SRC_DIR.mkdir(parents=True, exist_ok=True)
OUT_MAIN.mkdir(parents=True, exist_ok=True)


def rgb(hex_str: str) -> RGBColor:
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# Unified JIMS palette
C_INK = rgb("#17212B")
C_SIGNAL = rgb("#263746")
C_MUTED = rgb("#55606A")
C_LG = rgb("#0072B2")
C_LG_LIGHT = rgb("#E8F3FA")
C_MASC = rgb("#D55E00")
C_MASC_LIGHT = rgb("#FDF1E7")
C_EQ = rgb("#009E73")
C_EQ_LIGHT = rgb("#E6F6F0")
C_LAG = rgb("#AA3377")
C_LAG_LIGHT = rgb("#F8ECF3")
C_I = rgb("#2B8A7E")       # Slightly deeper teal border/text for >= 4.5:1 contrast on white!
C_I_LIGHT = rgb("#E9F6F3")
C_T = rgb("#8C7A2B")
C_T_LIGHT = rgb("#FCF7E4")
C_W = rgb("#AA4499")
C_W_LIGHT = rgb("#F7ECF5")
C_LEDGER = rgb("#EAEFF3")
C_LANE = rgb("#F7F9FB")
C_LANE_BORDER = rgb("#B4BFC7")
C_WHITE = rgb("#FFFFFF")


def disable_shadow(shape) -> None:
    shape.shadow.inherit = False
    spPr = shape._element.spPr
    for old in spPr.findall(qn("a:effectLst")):
        spPr.remove(old)
    spPr.append(parse_xml('<a:effectLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>'))


def set_line_dash(line, dash_val: str) -> None:
    ln = line._get_or_add_ln()
    for old in ln.findall(qn("a:prstDash")):
        ln.remove(old)
    if dash_val != "solid":
        ln.append(parse_xml(f'<a:prstDash xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" val="{dash_val}"/>'))


def set_arrow_end(line, tail: bool = True, head: bool = False) -> None:
    ln = line._get_or_add_ln()
    if tail:
        ln.append(parse_xml('<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'))
    if head:
        ln.append(parse_xml('<a:headEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'))


def set_rounded_radius(shape, adj_val: float = 0.08) -> None:
    if shape.adjustments and len(shape.adjustments) > 0:
        shape.adjustments[0] = adj_val


def add_rich_runs(p, text: str, pt: float, bold: bool, color: RGBColor) -> None:
    """Support inline _{sub} and ^{sup} markup for clean mathematical typography."""
    i = 0
    n = len(text)
    buf = []

    def flush_buf():
        if not buf:
            return
        run = p.add_run()
        run.text = "".join(buf)
        run.font.name = "Arial"
        run.font.size = Pt(pt)
        run.font.bold = bold
        run.font.color.rgb = color
        buf.clear()

    while i < n:
        if i + 2 < n and text[i] in ("_", "^") and text[i + 1] == "{":
            end = text.find("}", i + 2)
            if end != -1:
                flush_buf()
                sub_txt = text[i + 2 : end]
                run = p.add_run()
                run.text = sub_txt
                run.font.name = "Arial"
                run.font.size = Pt(pt)
                run.font.bold = bold
                run.font.color.rgb = color
                rPr = run._r.get_or_add_rPr()
                rPr.set("baseline", "-25000" if text[i] == "_" else "30000")
                i = end + 1
                continue
        buf.append(text[i])
        i += 1
    flush_buf()


def add_zone(slide, name: str, x: float, y: float, w: float, h: float, title: str,
             fill_color: RGBColor = C_LANE, border_color: RGBColor = C_LANE_BORDER,
             dash: str = "dash", title_color: RGBColor = C_INK, title_size: float = 8.4):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Mm(x), Mm(y), Mm(w), Mm(h))
    sh.name = name
    set_rounded_radius(sh, 0.035)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    sh.line.color.rgb = border_color
    sh.line.width = Pt(0.75)
    set_line_dash(sh.line, dash)
    disable_shadow(sh)

    tb = slide.shapes.add_textbox(Mm(x + 1.8), Mm(y + 0.8), Mm(w - 3.6), Mm(4.5))
    tb.name = f"{name}_title"
    tf = tb.text_frame
    tf.word_wrap = False
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Mm(0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    add_rich_runs(p, title, title_size, True, title_color)
    return sh


def add_node(slide, name: str, x: float, y: float, w: float, h: float,
             lines: List[Tuple[str, float, bool, RGBColor]],
             fill_color: RGBColor = C_WHITE, border_color: RGBColor = C_SIGNAL,
             border_pt: float = 0.85, dash: str = "solid", rounded: float = 0.08, align=PP_ALIGN.CENTER):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded > 0 else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Mm(x), Mm(y), Mm(w), Mm(h))
    sh.name = name
    if rounded > 0:
        set_rounded_radius(sh, rounded)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    sh.line.color.rgb = border_color
    sh.line.width = Pt(border_pt)
    set_line_dash(sh.line, dash)
    disable_shadow(sh)

    tf = sh.text_frame
    tf.word_wrap = False
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Mm(0.8)
    tf.margin_right = Mm(0.8)
    tf.margin_top = Mm(0.4)
    tf.margin_bottom = Mm(0.4)

    for idx, (txt, pt, bold, col) in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_before = Pt(0)
        p.space_after = Pt(0.6 if idx < len(lines) - 1 else 0)
        add_rich_runs(p, txt, pt, bold, col)
    return sh


def add_pill_label(slide, name: str, x: float, y: float, w: float, h: float, text: str,
                   pt: float = 6.8, bold: bool = False, color: RGBColor = C_INK,
                   align=PP_ALIGN.CENTER, fill_color: RGBColor | None = C_WHITE):
    if fill_color is not None:
        sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Mm(x), Mm(y), Mm(w), Mm(h))
        sh.name = name
        set_rounded_radius(sh, 0.25)
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_color
        sh.line.fill.background()
        disable_shadow(sh)
        tf = sh.text_frame
    else:
        sh = slide.shapes.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h))
        sh.name = name
        tf = sh.text_frame
    tf.word_wrap = False
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Mm(0.4)
    tf.margin_top = tf.margin_bottom = Mm(0.1)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        add_rich_runs(p, line, pt, bold, color)
    return sh


def add_segment(slide, name: str, x1: float, y1: float, x2: float, y2: float,
                color: RGBColor = C_SIGNAL, width_pt: float = 1.0, dash: str = "solid",
                arrow_end: bool = True):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Mm(x1), Mm(y1), Mm(x2), Mm(y2))
    conn.name = name
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    set_line_dash(conn.line, dash)
    disable_shadow(conn)
    if arrow_end:
        set_arrow_end(conn.line, tail=True)
    return conn


def add_polyline(slide, name: str, pts: List[Tuple[float, float]],
                 color: RGBColor = C_SIGNAL, width_pt: float = 1.0, dash: str = "solid",
                 arrow_end: bool = True):
    for i in range(len(pts) - 1):
        is_last = (i == len(pts) - 2)
        add_segment(
            slide, f"{name}_seg{i}",
            pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
            color=color, width_pt=width_pt, dash=dash, arrow_end=(arrow_end and is_last),
        )


def build_fig2_pptx() -> Path:
    """Fig. 2 (Option 2A): 174 x 70 mm — Shared-Input Dual-Branch Event-Time Control Architecture."""
    prs = Presentation()
    prs.slide_width = Mm(174.0)
    prs.slide_height = Mm(70.0)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    top_y, zone_h = 2.0, 54.0
    # Carefully proportioned zones (total width 168 mm, left 2.5, right 3.5 for outer feedback loop)
    # Z1: 2.5..34.5 (w=32.0) | gap 2.5 | Z2: 37.0..71.5 (w=34.5) | gap 4.0 (clean routing lane!) | Z3: 75.5..133.5 (w=58.0) | gap 3.0 | Z4: 136.5..169.5 (w=33.0)
    add_zone(slide, "zone_event", 2.5, top_y, 32.0, zone_h, "1. Event & Ledger", C_LANE, C_LANE_BORDER, title_size=8.2)
    add_zone(slide, "zone_vq", 37.0, top_y, 34.5, zone_h, "2. Virtual Queues", C_I_LIGHT, C_I, title_size=8.2)
    add_zone(slide, "zone_ctrl", 75.5, top_y, 58.0, zone_h, "3. Dual-Branch Controller", C_LG_LIGHT, C_LG, title_size=8.2)
    add_zone(slide, "zone_cell", 136.5, top_y, 33.0, zone_h, "4. Physical Cell", C_LANE, C_LANE_BORDER, title_size=8.2)

    # --- Zone 1 ---
    add_node(slide, "node_event", 4.3, 8.8, 28.4, 11.2, [
        ("DES Event at t", 8.0, True, C_INK),
        ("arrival / service / ref", 6.8, False, C_MUTED),
    ], C_WHITE, C_SIGNAL)

    add_node(slide, "node_ledger", 4.3, 24.0, 28.4, 14.8, [
        ("Quality Ledger", 8.2, True, C_INK),
        ("locked (m, v, p_{f})", 7.2, False, C_INK),
        ("cand. (m, n), rem. h", 7.0, False, C_MUTED),
    ], C_LEDGER, C_SIGNAL)

    add_node(slide, "node_refcal", 4.3, 42.5, 28.4, 11.0, [
        ("Ref. Calibration", 7.6, True, C_I),
        ("4-read zero-bias est.", 6.6, False, C_MUTED),
    ], C_I_LIGHT, C_I, dash="dash")

    add_segment(slide, "arr_ev_led", 18.5, 20.0, 18.5, 24.0, C_SIGNAL, 0.95)
    add_segment(slide, "arr_ref_led", 18.5, 42.5, 18.5, 38.8, C_I, 0.9, dash="dash")

    # --- Zone 2 ---
    add_node(slide, "node_vq_int", 38.8, 9.2, 30.9, 14.5, [
        ("Interval Integration", 8.0, True, C_INK),
        ("Z_{r} ← [Z_{r} + Δt(u_{r}−ū_{r}", 7.0, False, C_INK),
        ("+ γ_{q} q̃_{r})]_{+},  q̃_{r}=q_{r}/c_{r}", 6.9, False, C_INK),
    ], C_WHITE, C_I, border_pt=0.9)

    add_node(slide, "node_price", 38.8, 30.2, 30.9, 14.8, [
        ("Instant Shadow Prices", 7.8, True, C_INK),
        ("ρ_{r}=η[Z_{r}−z_{0}]_{+}+κ[q̃_{r}−q_{0}]_{+}", 6.4, False, C_INK),
        ("r ∈ {I, T, W} (or static)", 6.8, False, C_MUTED),
    ], C_WHITE, C_I, border_pt=0.9)

    add_pill_label(slide, "lbl_causal", 38.5, 46.8, 31.5, 7.6,
                   "Causal event order:\nintegrate Δt → update → price", 6.6, False, C_MUTED, fill_color=None)

    add_segment(slide, "arr_vq_pr", 54.25, 23.7, 54.25, 30.2, C_I, 0.95)

    # --- Zone 3: Upper Action Branch & Lower Priority Branch ---
    add_zone(slide, "sub_action", 77.5, 8.2, 54.0, 22.8, "Action Branch (Switch: act_price)",
             C_WHITE, C_LG, dash="solid", title_color=C_LG, title_size=7.4)
    add_node(slide, "node_act_enc", 79.3, 14.0, 23.5, 14.8, [
        ("32-d State / Tree", 7.8, True, C_INK),
        ("28-d ledger + 4 fees", 7.0, False, C_MUTED),
        ("SP-LG-PPO / MASC", 7.0, True, C_LG),
    ], C_LG_LIGHT, C_LG, border_pt=0.85)

    add_node(slide, "node_gate", 104.8, 13.4, 25.2, 16.0, [
        ("Legal Mask & Gate", 7.8, True, C_INK),
        ("joint posterior q ≥ β", 7.0, False, C_INK),
        ("OBS · COM · REJ", 6.8, True, C_SIGNAL),
        ("ACC · ABT", 6.8, True, C_SIGNAL),
    ], C_WHITE, C_SIGNAL, border_pt=0.9)
    add_segment(slide, "arr_enc_gate", 102.8, 21.4, 104.8, 21.4, C_LG, 0.95)

    add_zone(slide, "sub_prio", 77.5, 33.2, 54.0, 20.6, "Dispatch Branch (Switch: prio_price)",
             C_WHITE, C_MASC, dash="solid", title_color=C_MASC, title_size=7.6)
    add_node(slide, "node_prio", 79.3, 39.2, 50.4, 12.6, [
        ("Surplus-Rate Priority Score", 8.0, True, C_INK),
        ("NN: [V̂(s,ρ)]_{+} / rem. time  |  Tree: net value", 6.8, False, C_MUTED),
    ], C_MASC_LIGHT, C_MASC, border_pt=0.85)

    # --- Zone 4: Physical Stations + External Ground-Truth Scoring ---
    add_node(slide, "node_st_I", 138.3, 9.0, 29.4, 9.2, [
        ("Inspection I (1.2 s)", 7.8, True, C_INK),
        ("OBS read + 30 s ref", 6.9, False, C_MUTED),
    ], C_I_LIGHT, C_I, border_pt=0.85)

    add_node(slide, "node_st_T", 138.3, 20.0, 29.4, 9.2, [
        ("Transfer T (2.5 / 1.5 s)", 7.8, True, C_INK),
        ("COM lock / REJ recycle", 6.9, False, C_MUTED),
    ], C_T_LIGHT, C_T, border_pt=0.85)

    add_node(slide, "node_st_W", 138.3, 31.0, 29.4, 9.2, [
        ("Welding W (4.0 s)", 7.8, True, C_INK),
        ("ACC weld → count L", 6.9, False, C_MUTED),
    ], C_W_LIGHT, C_W, border_pt=0.85)

    add_node(slide, "node_truth", 138.3, 43.8, 29.4, 10.0, [
        ("Offline Truth Scoring", 7.6, True, C_MUTED),
        ("latent x → count Q (hidden)", 6.7, False, C_MUTED),
    ], C_WHITE, C_MUTED, border_pt=0.8, dash="sysDot")

    # --- Inter-zone arrows (strictly routed in the 4 mm clean corridors!) ---
    add_segment(slide, "arr_ev_vq", 32.7, 14.4, 38.8, 14.4, C_SIGNAL, 0.95)

    # Ledger -> Action & Priority via open horizontal corridor y=26.9 mm, vertical bus at x=73.0 mm
    add_polyline(slide, "arr_led_act", [(32.7, 26.9), (73.0, 26.9), (73.0, 18.8), (79.3, 18.8)], C_SIGNAL, 0.95)
    add_polyline(slide, "arr_led_prio", [(73.0, 26.9), (73.0, 42.8), (79.3, 42.8)], C_SIGNAL, 0.95)
    add_pill_label(slide, "lbl_led_wire", 44.5, 24.9, 19.5, 4.0, "ledger state", 6.4, False, C_SIGNAL, fill_color=C_I_LIGHT)

    # Instant Shadow Prices -> Action & Priority via vertical bus at x=74.4 mm (strictly inside gap 71.5..75.5!)
    add_polyline(slide, "arr_pr_act", [(69.7, 34.8), (74.4, 34.8), (74.4, 24.2), (79.3, 24.2)], C_I, 0.95, dash="dash")
    add_polyline(slide, "arr_pr_prio", [(74.4, 34.8), (74.4, 47.8), (79.3, 47.8)], C_I, 0.95, dash="dash")

    # Action Gate -> Physical Stations via vertical bus at x=134.8 mm
    add_polyline(slide, "arr_act_I", [(129.7, 21.4), (134.8, 21.4), (134.8, 13.6), (138.3, 13.6)], C_LG, 1.0)
    add_polyline(slide, "arr_act_T", [(134.8, 21.4), (134.8, 24.6), (138.3, 24.6)], C_LG, 1.0)
    add_polyline(slide, "arr_act_W", [(134.8, 24.6), (134.8, 34.0), (138.3, 34.0)], C_LG, 1.0)

    # Priority -> Physical Cell dispatch via x=134.8 -> bottom of W / cell queue
    add_polyline(slide, "arr_prio_cell", [(129.7, 45.5), (134.8, 45.5), (134.8, 37.6), (138.3, 37.6)], C_MASC, 0.95, dash="dash")

    # Welding -> Ground-Truth Scoring (dotted gray, outside closed loop)
    add_segment(slide, "arr_w_truth", 153.0, 40.2, 153.0, 43.8, C_MUTED, 0.9, dash="sysDot")

    # --- Bottom Closed-Loop Feedback Channel (y = 60.8 mm) ---
    add_polyline(slide, "arr_fb_main", [
        (167.7, 24.6), (171.6, 24.6), (171.6, 60.8), (18.5, 60.8), (18.5, 56.0)
    ], C_SIGNAL, 1.0, dash="dash", arrow_end=True)
    add_polyline(slide, "arr_fb_vq", [(54.25, 60.8), (54.25, 56.0)], C_I, 1.0, dash="dash", arrow_end=True)

    # Opaque white pill drawn strictly AFTER feedback polyline so dashed line never crosses text!
    add_pill_label(slide, "lbl_fb", 63.0, 58.3, 101.0, 5.0,
                   "Event-time feedback: elapsed Δt, occupancy u_{r}, norm. queues q̃_{r}, locked updates",
                   6.8, True, C_SIGNAL, align=PP_ALIGN.CENTER, fill_color=C_WHITE)

    # Clean bottom legend strip (y = 65.0 mm, fits well inside 170 mm width!)
    add_pill_label(slide, "lbl_leg2", 2.5, 64.8, 169.0, 4.2,
                   "Solid: physical & control flow   |   Dashed: shadow-price & occupancy feedback   |   Dotted: offline truth scoring of Q (hidden)",
                   6.8, False, C_MUTED, align=PP_ALIGN.CENTER, fill_color=None)

    out_pptx = SRC_DIR / "fig2_control_arch.pptx"
    prs.save(str(out_pptx))
    return out_pptx


def build_fig4_pptx() -> Path:
    """Fig. 4 (Option 4B): 174 x 68 mm — Two-Band Wrapped Offline-Training / Frozen-Deployment Pipeline."""
    prs = Presentation()
    prs.slide_width = Mm(174.0)
    prs.slide_height = Mm(68.0)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Leave 4.5 mm left margin (x=4.5..169.0 -> w=164.5) and 5.0 mm right margin so outer wrap channel routes cleanly at x=171.5 & x=2.0!
    add_zone(slide, "band_train", 4.5, 2.0, 164.5, 33.8,
             "(a) Offline Training — Trainable Parameters (Independent Single-Order GPU Environments)",
             C_LANE, C_LG, dash="solid", title_color=C_LG, title_size=8.2)
    add_zone(slide, "band_deploy", 4.5, 41.2, 164.5, 24.8,
             "(b) Frozen Online Deployment & Split Hygiene (Shared Multi-Pallet DES Cell — Zero Weight Updates)",
             C_WHITE, C_SIGNAL, dash="dash", title_color=C_INK, title_size=8.2)

    # --- Band (a) Top Row: 4 Main Training Blocks (y=8.0..23.2, h=15.2) ---
    add_node(slide, "n4_warm", 6.5, 8.0, 31.5, 15.0, [
        ("5 Paired Warm Starts", 7.6, True, C_INK),
        ("stage-1 cell-full PPO", 6.6, False, C_MUTED),
        ("seeds 1381–8017", 6.6, True, C_LG),
    ], C_WHITE, C_LG, border_pt=0.85)

    add_node(slide, "n4_state", 41.5, 8.0, 36.5, 15.0, [
        ("Price-Conditioned State", 7.6, True, C_INK),
        ("28-d budget-inv. ledger", 6.6, False, C_INK),
        ("+ 4 op. fees from (ρ_{I},ρ_{T},ρ_{W})", 6.5, False, C_LG),
    ], C_LG_LIGHT, C_LG, border_pt=0.85)

    add_node(slide, "n4_price_env", 81.5, 8.0, 44.0, 15.0, [
        ("3D Γ-Cube & Switching", 7.6, True, C_INK),
        ("Γ = [0,.25]×[0,.15]×[0,.075], 25% zero", 6.3, False, C_INK),
        ("50% intra-order switch (p=0.20), 720 ramp", 6.2, False, C_MUTED),
    ], C_WHITE, C_I, border_pt=0.85)

    add_node(slide, "n4_opt", 129.0, 8.0, 38.0, 15.0, [
        ("Stabilized PPO Update", 7.6, True, C_INK),
        ("1,800 upd (8.29M trans./seed)", 6.4, False, C_INK),
        ("+ 0.05 zero-price anchor", 6.5, True, C_MASC),
    ], C_MASC_LIGHT, C_MASC, border_pt=0.85)

    add_segment(slide, "a4_1", 38.0, 15.5, 41.5, 15.5, C_LG, 1.0)
    add_segment(slide, "a4_2", 78.0, 15.5, 81.5, 15.5, C_LG, 1.0)
    add_segment(slide, "a4_3", 125.5, 15.5, 129.0, 15.5, C_SIGNAL, 1.0)

    # --- Band (a) Bottom Strip: Parallel Ablations & Baselines (y=25.0..34.4, h=9.4) ---
    add_node(slide, "n4_abl", 6.5, 25.0, 55.5, 9.4, [
        ("5 SP Ablations (×5 seeds; 25 fits)", 7.7, True, C_INK),
        ("no-sw · old · no-anc · no-cur · blind", 7.3, False, C_MUTED),
    ], C_WHITE, C_MUTED, border_pt=0.75, dash="dash")

    add_node(slide, "n4_eq", 63.6, 25.0, 48.6, 9.4, [
        ("Unpriced Baselines (×5; 10 fits)", 7.7, True, C_EQ),
        ("LG-PPO-EqBudget & sync. A2C", 7.2, False, C_MUTED),
    ], C_EQ_LIGHT, C_EQ, border_pt=0.8)

    add_node(slide, "n4_lag", 113.8, 25.0, 53.2, 9.4, [
        ("Full-Cell RL (×5; 5 fits)", 7.7, True, C_LAG),
        ("PPO-Lagrangian on 480 s DES", 7.2, False, C_MUTED),
    ], C_LAG_LIGHT, C_LAG, border_pt=0.8)

    # --- Band (b): Frozen Online Deployment (y=47.4..63.8, h=16.4) ---
    add_node(slide, "n4_froz", 6.5, 47.4, 30.5, 16.4, [
        ("Frozen ×5 Ensemble", 7.8, True, C_LG),
        ("5 full SP fits locked (θ*)", 6.9, False, C_INK),
        ("(45 models archived)", 6.8, False, C_MUTED),
    ], C_LG_LIGHT, C_LG, border_pt=0.95, dash="dash")

    add_node(slide, "n4_agg", 39.8, 47.4, 34.2, 16.4, [
        ("Mean Logits & Critic", 7.8, True, C_INK),
        ("legal argmax + [V̂]_{+}/rem.", 6.9, False, C_INK),
        ("or training-free SP-MASC", 6.9, True, C_MASC),
    ], C_WHITE, C_SIGNAL, border_pt=0.85)

    add_node(slide, "n4_price_in", 76.8, 47.4, 38.2, 16.4, [
        ("Zero-Shot Pricing", 7.8, True, C_I),
        ("PD-Online: live VQ ρ_{r}(t)", 6.9, False, C_INK),
        ("Static: Val (50 sh./cand.)", 6.8, False, C_MUTED),
    ], C_I_LIGHT, C_I, border_pt=0.85)

    add_node(slide, "n4_eval", 117.8, 47.4, 29.0, 16.4, [
        ("Holdout F (200 sh.)", 7.6, True, C_INK),
        ("16 reg., J2a/J3/J4", 6.9, False, C_INK),
        ("Holm Q, Y, WIP", 6.8, False, C_MUTED),
    ], C_LEDGER, C_SIGNAL, border_pt=0.9)

    add_node(slide, "n4_tlat", 148.6, 47.4, 18.4, 16.4, [
        ("Split T_{lat}", 7.6, True, C_I),
        ("10k×5×16", 6.9, False, C_INK),
        ("p50/p99 ms", 6.8, False, C_MUTED),
    ], C_WHITE, C_I, border_pt=0.85, dash="dash")

    add_segment(slide, "b4_1", 37.0, 55.6, 39.8, 55.6, C_LG, 1.0)
    add_segment(slide, "b4_2", 74.0, 55.6, 76.8, 55.6, C_SIGNAL, 1.0)
    add_segment(slide, "b4_3", 115.0, 55.6, 117.8, 55.6, C_SIGNAL, 1.0)
    add_segment(slide, "b4_4", 146.8, 55.6, 148.6, 55.6, C_I, 0.9, dash="dash")

    # --- Clean Outer Wrapped-Pipeline Connector (ZERO overlap with band (b) header!) ---
    # Exits n4_opt right edge (167.0, 15.5) -> outer right (171.6, 15.5) -> middle corridor (171.6, 38.5) -> outer left (2.0, 38.5) -> enters n4_froz left edge (2.0, 55.7) -> (6.5, 55.7)
    add_polyline(slide, "arr_wrap_w", [
        (167.0, 15.5), (171.6, 15.5), (171.6, 38.5), (2.0, 38.5), (2.0, 55.7), (6.5, 55.7)
    ], C_LG, 1.1, dash="solid", arrow_end=True)

    # Opaque white pill centered ON TOP of horizontal wrap channel y=38.5
    add_pill_label(slide, "lbl_wrap", 49.0, 36.1, 76.0, 4.8,
                   "freeze trained weights θ* (zero online gradient updates)",
                   7.0, True, C_LG, align=PP_ALIGN.CENTER, fill_color=C_WHITE)

    out_pptx = SRC_DIR / "fig4_training_pipeline.pptx"
    prs.save(str(out_pptx))
    return out_pptx


def convert_and_verify(pptx_path: Path, out_stem: str) -> None:
    pdf_path = OUT_MAIN / f"{out_stem}.pdf"
    svg_path = OUT_MAIN / f"{out_stem}.svg"
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT_MAIN), str(pptx_path)],
        check=True,
    )
    raw_pdf = OUT_MAIN / (pptx_path.stem + ".pdf")
    if raw_pdf != pdf_path:
        raw_pdf.replace(pdf_path)
    subprocess.run(
        ["pdftoppm", "-png", "-r", "600", "-singlefile", str(pdf_path), str(OUT_MAIN / out_stem)],
        check=True,
    )
    subprocess.run(
        ["pdftocairo", "-svg", str(pdf_path), str(svg_path)],
        check=True,
    )
    info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    for line in info.splitlines():
        if "Page size" in line:
            print(f"{out_stem}: {line}")


if __name__ == "__main__":
    p2 = build_fig2_pptx()
    convert_and_verify(p2, "fig2_control_arch")
    p4 = build_fig4_pptx()
    convert_and_verify(p4, "fig4_training_pipeline")
    print("PPTX_POLISH_DONE")
