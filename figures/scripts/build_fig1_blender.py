"""Blender 5.2.2 LTS procedural 3D render of Fig. 1:
Selective Battery-Module Robotic Assembly Cell (Option 1A: Single-View Isometric Cutaway).

Run with:
  blender --background --python build_fig1_blender.py
Outputs:
  - figures/src/fig1_cell.blend
  - figures/src/fig1_render_base.png (600 dpi for 174 x 72 mm -> 4110 x 1701 px)
  - figures/src/fig1_anchors.json (exact 2D camera projections of 3D callout anchors)
"""
import json
import math
from pathlib import Path

import bpy
from mathutils import Euler, Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
SRC_DIR.mkdir(parents=True, exist_ok=True)


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0):
    h = hex_str.lstrip("#")
    r, g, b = [int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)]
    def s2l(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (s2l(r), s2l(g), s2l(b), alpha)


def make_mat(name: str, hex_col: str, metallic: float = 0.0, roughness: float = 0.45, emission: float = 0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    rgba = hex_to_linear_rgba(hex_col)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def add_beveled_box(name, loc, dim, mat, bevel_width=0.015, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = dim
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel_width > 0:
        mod = obj.modifiers.new(name="Bevel", type="BEVEL")
        mod.width = bevel_width
        mod.segments = 3
    obj.data.materials.append(mat)
    return obj


def add_cylinder(name, loc, radius, depth, mat, rot=(0, 0, 0), vertices=36):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return obj


def build_rounded_track(name, rx, ry, corner_r, z, rail_w, rail_h, mat):
    """Build closed stadium/rounded-rectangle rail loop by extruding rectangular profile along curve."""
    pts = []
    # Four corner arcs in XY plane
    corners = [
        (rx - corner_r, ry - corner_r, 0.0, math.pi / 2),
        (-rx + corner_r, ry - corner_r, math.pi / 2, math.pi),
        (-rx + corner_r, -ry + corner_r, math.pi, 3 * math.pi / 2),
        (rx - corner_r, -ry + corner_r, 3 * math.pi / 2, 2 * math.pi),
    ]
    n_seg = 12
    for cx, cy, a0, a1 in corners:
        for i in range(n_seg + 1):
            a = a0 + (a1 - a0) * (i / n_seg)
            pts.append((cx + corner_r * math.cos(a), cy + corner_r * math.sin(a), z))

    curve_data = bpy.data.curves.new(name=f"{name}_curve", type="CURVE")
    curve_data.dimensions = "3D"
    spline = curve_data.splines.new("POLY")
    spline.points.add(len(pts) - 1)
    for i, (x, y, zz) in enumerate(pts):
        spline.points[i].co = (x, y, zz, 1.0)
    spline.use_cyclic_u = True

    # Profile rectangle
    prof_data = bpy.data.curves.new(name=f"{name}_prof", type="CURVE")
    prof_data.dimensions = "2D"
    ps = prof_data.splines.new("POLY")
    hw, hh = rail_w / 2.0, rail_h / 2.0
    pcoords = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    ps.points.add(len(pcoords) - 1)
    for i, (px, py) in enumerate(pcoords):
        ps.points[i].co = (px, py, 0.0, 1.0)
    ps.use_cyclic_u = True
    prof_obj = bpy.data.objects.new(f"{name}_prof_obj", prof_data)
    bpy.context.collection.objects.link(prof_obj)
    prof_obj.hide_render = True
    prof_obj.hide_viewport = True

    curve_data.bevel_mode = "OBJECT"
    curve_data.bevel_object = prof_obj
    curve_data.use_fill_caps = True
    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def build_pallet_and_cells(prefix, center, yaw, mat_pallet, mat_slot, mat_locked, mat_cand, mat_copper,
                           locked_slots=(0, 1), cand_slot=None, has_busbar=False):
    """Build a precision 4-slot battery module pallet at `center` (x, y, z_bottom)."""
    cx, cy, cz = center
    root = bpy.data.objects.new(f"{prefix}_root", None)
    root.location = (cx, cy, cz)
    root.rotation_euler = (0, 0, yaw)
    bpy.context.collection.objects.link(root)

    def parent(o):
        o.parent = root
        return o

    # Main pallet chassis (0.86 x 0.62 x 0.08)
    base = add_beveled_box(f"{prefix}_base", (0, 0, 0.04), (0.86, 0.62, 0.08), mat_pallet, bevel_width=0.012)
    parent(base)

    # 4 recessed fixture pockets (2x2 or 4-in-a-row prismatic battery module -> 4-in-a-row looks super authentic for EV battery module!)
    slot_xs = [-0.27, -0.09, 0.09, 0.27]
    for idx, sx in enumerate(slot_xs):
        pocket = add_beveled_box(f"{prefix}_slot_{idx}", (sx, 0, 0.085), (0.145, 0.44, 0.025), mat_slot, bevel_width=0.005)
        parent(pocket)
        if idx in locked_slots:
            cell = add_beveled_box(f"{prefix}_locked_cell_{idx}", (sx, 0, 0.195), (0.125, 0.40, 0.21), mat_locked, bevel_width=0.008)
            parent(cell)
            # Positive / negative terminal lugs on top of prismatic cell
            t1 = add_beveled_box(f"{prefix}_lugA_{idx}", (sx, -0.12, 0.312), (0.045, 0.055, 0.026), mat_copper, bevel_width=0.003)
            t2 = add_beveled_box(f"{prefix}_lugB_{idx}", (sx,  0.12, 0.312), (0.045, 0.055, 0.026), mat_copper, bevel_width=0.003)
            parent(t1); parent(t2)
        elif cand_slot == idx:
            cell = add_beveled_box(f"{prefix}_cand_cell_{idx}", (sx, 0, 0.215), (0.125, 0.40, 0.21), mat_cand, bevel_width=0.008)
            parent(cell)
            t1 = add_beveled_box(f"{prefix}_clugA_{idx}", (sx, -0.12, 0.332), (0.045, 0.055, 0.026), mat_copper, bevel_width=0.003)
            t2 = add_beveled_box(f"{prefix}_clugB_{idx}", (sx,  0.12, 0.332), (0.045, 0.055, 0.026), mat_copper, bevel_width=0.003)
            parent(t1); parent(t2)

    if has_busbar:
        # Welded copper/aluminum interconnect busbars spanning all 4 cells
        bar1 = add_beveled_box(f"{prefix}_busbar1", (0, -0.12, 0.334), (0.66, 0.075, 0.018), mat_copper, bevel_width=0.003)
        bar2 = add_beveled_box(f"{prefix}_busbar2", (0,  0.12, 0.334), (0.66, 0.075, 0.018), mat_copper, bevel_width=0.003)
        parent(bar1); parent(bar2)

    return root


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # Materials matching our locked JIMS unified visual style sheet
    m_table = make_mat("TableTop", "#F4F5F3", metallic=0.0, roughness=0.65)
    m_frame = make_mat("AlumFrame", "#B9C3CA", metallic=0.72, roughness=0.32)
    m_housing = make_mat("Housing", "#D9DEE1", metallic=0.12, roughness=0.42)
    m_rail = make_mat("DarkRail", "#515B65", metallic=0.65, roughness=0.35)
    m_pallet = make_mat("Pallet", "#8A959E", metallic=0.25, roughness=0.45)
    m_slot = make_mat("SlotDark", "#3B454F", metallic=0.15, roughness=0.55)
    m_locked = make_mat("LockedCell", "#2D6A8E", metallic=0.42, roughness=0.30)   # Harmonized with #0072B2
    m_cand = make_mat("CandCell", "#3A9E8F", metallic=0.35, roughness=0.28)       # Harmonized with #44AA99
    m_rej = make_mat("RejCell", "#C86A32", metallic=0.30, roughness=0.38)         # Harmonized with #D55E00
    m_copper = make_mat("Copper", "#C98A4B", metallic=0.85, roughness=0.25)
    m_brass = make_mat("RefArtifact", "#D4B348", metallic=0.88, roughness=0.18)
    m_dark = make_mat("DarkTech", "#263746", metallic=0.35, roughness=0.42)
    m_acc_I = make_mat("AccentI", "#44AA99", metallic=0.10, roughness=0.38)
    m_acc_T = make_mat("AccentT", "#DDCC77", metallic=0.10, roughness=0.38)
    m_acc_W = make_mat("AccentW", "#AA4499", metallic=0.10, roughness=0.38)
    m_laser = make_mat("LaserBeam", "#C84BC0", metallic=0.0, roughness=0.2, emission=3.5)
    m_probe_glow = make_mat("ProbeLight", "#44AA99", metallic=0.0, roughness=0.2, emission=2.2)

    # 1. Optical Assembly Bench + Perimeter Extruded Frame
    add_beveled_box("Workbench", (0, 0, -0.06), (6.4, 3.8, 0.12), m_table, bevel_width=0.02)
    # Aluminum perimeter rails
    add_beveled_box("FrameBack", (0, 1.92, -0.05), (6.48, 0.08, 0.14), m_frame, bevel_width=0.008)
    add_beveled_box("FrameFront", (0, -1.92, -0.05), (6.48, 0.08, 0.14), m_frame, bevel_width=0.008)
    add_beveled_box("FrameLeft", (-3.22, 0, -0.05), (0.08, 3.88, 0.14), m_frame, bevel_width=0.008)
    add_beveled_box("FrameRight", (3.22, 0, -0.05), (0.08, 3.88, 0.14), m_frame, bevel_width=0.008)
    # Clean low cutaway safety corner mounts (zero clipped top beam!)
    for px, py, ph in [(-3.15, 1.85, 0.34), (3.15, 1.85, 0.34), (-3.15, -1.85, 0.22), (3.15, -1.85, 0.22)]:
        add_beveled_box(f"Post_{px}_{py}", (px, py, ph / 2), (0.09, 0.09, ph), m_frame, bevel_width=0.008)

    # 2. Closed Dual-Rail Circulating Conveyor Track
    # Outer & inner rails centered at (0, -0.05), spanning x in [-2.35, 2.35], y in [-1.15, 1.05]
    track_y = -0.05
    # Track deck base plate (subtle recess)
    for offset in (-0.24, 0.24):
        rail = build_rounded_track(f"Rail_{offset}", 2.28 + offset, 0.96 + offset, 0.48 + offset * 0.4, 0.06, 0.06, 0.08, m_rail)
        rail.location.y = track_y
    # Support stanchions under rails
    for sx in (-1.8, -0.6, 0.6, 1.8):
        for sy in (track_y + 0.96, track_y - 0.96):
            add_cylinder(f"Stanchion_{sx}_{sy}", (sx, sy, 0.025), 0.045, 0.05, m_frame)

    # 3. Three Circulating 4-Slot Pallets on the Loop
    # Pallet 1: Back-Left at Inspection Station (x=-1.65, y=0.91) — 2 locked cells + 1 active candidate under probe
    build_pallet_and_cells("Pallet1", (-1.65, 0.91, 0.10), 0.0, m_pallet, m_slot, m_locked, m_cand, m_copper,
                           locked_slots=(0, 1), cand_slot=2, has_busbar=False)
    # Pallet 2: Front-Right / Transfer-to-Weld or Center-Front? Wait: Let's place stations cleanly along BACK track:
    # Back-Left (x=-1.65, y=0.91): Inspection Station I
    # Center (x=0.0, y=0.91): Transfer / Commit & Recycle Station T (with 6-axis robot just in front/inside loop at x=0.0, y=0.05!)
    # Back-Right (x=1.65, y=0.91): Welding Station W (all 4 locked + welded busbar)
    # Front Return Track (x=-0.55, y=-1.01): Empty returning pallet showing pallet release & return loop!
    # Wait: the model has 3 circulating pallets total! Let's show EXACTLY 3 pallets (no 4th phantom pallet!):
    #   Pallet 1: at Inspection Station (x=-1.65, y=0.91) — 2 locked + 1 candidate being measured
    #   Pallet 2: at Welding Station (x=1.65, y=0.91) — all 4 locked + busbar being welded
    #   Pallet 3: at Transfer / Commit Station (x=0.0, y=0.91) — 1 locked cell, robot gripper placing/deciding candidate cell right over slot 1 (or between slot 1 and front recycle bin!)
    #   AND on the front return rail (x=0.45, y=-1.01) we put sleek directional conveyor chevron pads (NOT a 4th pallet!) showing empty-pallet return flow! That stays 100% faithful to "3 pallets"!
    build_pallet_and_cells("Pallet2_Transfer", (0.0, 0.91, 0.10), 0.0, m_pallet, m_slot, m_locked, m_cand, m_copper,
                           locked_slots=(0,), cand_slot=None, has_busbar=False)
    build_pallet_and_cells("Pallet3_Weld", (1.65, 0.91, 0.10), 0.0, m_pallet, m_slot, m_locked, m_cand, m_copper,
                           locked_slots=(0, 1, 2, 3), cand_slot=None, has_busbar=True)

    # Directional flow chevron inlays on front return track (showing empty pallet release/return)
    for cx in (-1.1, 0.0, 1.1):
        add_beveled_box(f"FlowChevron_{cx}", (cx, -1.01, 0.015), (0.28, 0.10, 0.012), m_frame, bevel_width=0.003)

    # 4. STATION I (Back-Left, x=-1.65, y=0.91): Optical/Voltage Inspection Gantry + Traceable Reference Artifact
    add_beveled_box("Insp_ColL", (-2.22, 0.91, 0.62), (0.14, 0.24, 1.24), m_housing, bevel_width=0.012)
    add_beveled_box("Insp_ColR", (-1.08, 0.91, 0.62), (0.14, 0.24, 1.24), m_housing, bevel_width=0.012)
    add_beveled_box("Insp_Bridge", (-1.65, 0.91, 1.22), (1.30, 0.28, 0.18), m_housing, bevel_width=0.012)
    # Station I teal accent stripe
    add_beveled_box("Insp_Accent", (-1.65, 0.765, 1.22), (1.26, 0.02, 0.075), m_acc_I, bevel_width=0.004)
    # Sensor carriage + optical camera barrel + dual voltage test probes over slot 2 (x = -1.65 + 0.09 = -1.56)
    add_beveled_box("Insp_Carriage", (-1.56, 0.91, 1.02), (0.34, 0.30, 0.22), m_dark, bevel_width=0.01)
    add_cylinder("Insp_Lens", (-1.56, 0.91, 0.80), 0.095, 0.22, m_dark)
    add_cylinder("Insp_Ring", (-1.56, 0.91, 0.68), 0.102, 0.03, m_probe_glow)
    # Dual precision spring-loaded voltage contact probes descending toward candidate cell lugs
    add_cylinder("Insp_Probe1", (-1.56, 0.79, 0.60), 0.018, 0.34, m_frame)
    add_cylinder("Insp_Probe2", (-1.56, 1.03, 0.60), 0.018, 0.34, m_frame)
    add_cylinder("Insp_Tip1", (-1.56, 0.79, 0.44), 0.010, 0.06, m_copper)
    add_cylinder("Insp_Tip2", (-1.56, 1.03, 0.44), 0.010, 0.06, m_copper)

    # Traceable Zero-Bias Reference Artifact Block on kinematic mount adjacent to Inspection Gantry (x=-2.58, y=0.91)
    add_beveled_box("Ref_Base", (-2.62, 0.91, 0.11), (0.42, 0.44, 0.22), m_dark, bevel_width=0.01)
    add_beveled_box("Ref_ArtifactBlock", (-2.62, 0.91, 0.29), (0.24, 0.30, 0.16), m_brass, bevel_width=0.01)
    add_cylinder("Ref_Pin1", (-2.62, 0.82, 0.39), 0.025, 0.05, m_frame)
    add_cylinder("Ref_Pin2", (-2.62, 1.00, 0.39), 0.025, 0.05, m_frame)

    # 5. STATION T (Center, x=0.0, y=-0.02): Articulated 6-Axis Pick-and-Place Transfer Robot + Candidate Feeder + Recycle Bin
    # Robot Pedestal at center inside loop (0.0, -0.08)
    add_cylinder("Rob_BasePlate", (0.0, -0.08, 0.06), 0.32, 0.12, m_dark)
    add_cylinder("Rob_Turret", (0.0, -0.08, 0.26), 0.22, 0.30, m_housing)
    # Station T sand-gold collar band
    add_cylinder("Rob_Accent", (0.0, -0.08, 0.27), 0.228, 0.07, m_acc_T)
    # Shoulder joint + Upper arm angled back-upward toward Pallet 2
    add_cylinder("Rob_Shoulder", (0.0, -0.08, 0.45), 0.13, 0.28, m_dark, rot=(0, math.pi / 2, 0))
    add_beveled_box("Rob_UpperArm", (0.0, 0.14, 0.72), (0.14, 0.16, 0.66), m_housing, bevel_width=0.015, rot=(-0.62, 0, 0))
    # Elbow joint + Forearm reaching right over Pallet 2 slot 1 (x=-0.09, y=0.91)
    add_cylinder("Rob_Elbow", (0.0, 0.36, 0.97), 0.105, 0.24, m_dark, rot=(0, math.pi / 2, 0))
    add_beveled_box("Rob_Forearm", (-0.04, 0.64, 0.92), (0.11, 0.62, 0.12), m_housing, bevel_width=0.012, rot=(-0.16, 0, 0.14))
    # Wrist + Parallel 2-finger precision gripper holding a candidate cell right above Pallet 2 slot 1!
    add_cylinder("Rob_Wrist", (-0.09, 0.91, 0.84), 0.075, 0.14, m_dark)
    add_beveled_box("Rob_GripperBar", (-0.09, 0.91, 0.74), (0.22, 0.12, 0.06), m_frame, bevel_width=0.006)
    add_beveled_box("Rob_FingerL", (-0.17, 0.91, 0.64), (0.025, 0.08, 0.16), m_dark, bevel_width=0.003)
    add_beveled_box("Rob_FingerR", (-0.01, 0.91, 0.64), (0.025, 0.08, 0.16), m_dark, bevel_width=0.003)
    # Candidate cell held in gripper poised for COM vs REJ
    add_beveled_box("Gripper_CandCell", (-0.09, 0.91, 0.56), (0.125, 0.38, 0.20), m_cand, bevel_width=0.008)
    add_beveled_box("Gripper_Lug1", (-0.09, 0.79, 0.67), (0.042, 0.05, 0.022), m_copper, bevel_width=0.003)
    add_beveled_box("Gripper_Lug2", (-0.09, 1.03, 0.67), (0.042, 0.05, 0.022), m_copper, bevel_width=0.003)

    # Candidate Intake Magazine (left-front inside loop at x=-1.15, y=-0.10)
    add_beveled_box("Intake_Rack", (-1.18, -0.10, 0.06), (0.68, 0.54, 0.12), m_housing, bevel_width=0.01)
    for k, rx in enumerate((-1.36, -1.18, -1.00)):
        add_beveled_box(f"Intake_Cell_{k}", (rx, -0.10, 0.22), (0.12, 0.38, 0.20), m_cand, bevel_width=0.007)

    # Recycle Bin / Reject Chute (right-front inside loop at x=1.08, y=-0.12)
    add_beveled_box("Rej_BinBase", (1.08, -0.12, 0.05), (0.64, 0.52, 0.10), m_dark, bevel_width=0.01)
    # Bin side walls (open top)
    add_beveled_box("Rej_WallF", (1.08, -0.36, 0.18), (0.64, 0.04, 0.22), m_housing, bevel_width=0.005)
    add_beveled_box("Rej_WallB", (1.08,  0.12, 0.18), (0.64, 0.04, 0.22), m_housing, bevel_width=0.005)
    add_beveled_box("Rej_WallL", (0.78, -0.12, 0.18), (0.04, 0.52, 0.22), m_housing, bevel_width=0.005)
    add_beveled_box("Rej_WallR", (1.38, -0.12, 0.18), (0.04, 0.52, 0.22), m_housing, bevel_width=0.005)
    # 2 rejected cells inside bin
    add_beveled_box("Rej_Cell1", (0.96, -0.12, 0.19), (0.12, 0.36, 0.18), m_rej, bevel_width=0.007, rot=(0, 0, 0.12))
    add_beveled_box("Rej_Cell2", (1.18, -0.10, 0.19), (0.12, 0.36, 0.18), m_rej, bevel_width=0.007, rot=(0, 0, -0.08))

    # 6. STATION W (Back-Right, x=1.65, y=0.91): Vertical Ultrasonic / Laser Module Welding Station
    add_beveled_box("Weld_Pillar", (1.65, 1.48, 0.72), (0.42, 0.26, 1.44), m_housing, bevel_width=0.015)
    add_beveled_box("Weld_Cantilever", (1.65, 1.15, 1.28), (0.40, 0.76, 0.22), m_housing, bevel_width=0.012)
    # Station W magenta-purple accent band
    add_beveled_box("Weld_Accent", (1.65, 0.765, 1.28), (0.38, 0.02, 0.08), m_acc_W, bevel_width=0.004)
    # Linear vertical actuator slide + precision welding head
    add_beveled_box("Weld_Slide", (1.65, 0.91, 0.98), (0.24, 0.24, 0.42), m_dark, bevel_width=0.01)
    add_cylinder("Weld_Nozzle", (1.65, 0.91, 0.68), 0.075, 0.22, m_frame)
    add_cylinder("Weld_Tip", (1.65, 0.91, 0.53), 0.028, 0.10, m_copper)
    # Subtle laser/contact indicator beam onto welded busbar
    add_cylinder("Weld_Beam", (1.65, 0.91, 0.46), 0.012, 0.07, m_laser)

    # 7. White Seamless Studio Backdrop Floor (shadow catcher!)
    bpy.ops.mesh.primitive_plane_add(size=28.0, location=(0, 0, -0.125))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    floor.is_shadow_catcher = True

    # 8. Camera: Orthographic Isometric (-45 deg azimuth, 35.264 deg elevation) targeting cell center
    cam_data = bpy.data.cameras.new("IsoCam")
    cam_data.type = "ORTHO"
    # Aspect ratio 174 / 72 = 2.4167; ortho_scale covers width ~9.9 units so model takes center ~68% and leaves clean left/right annotation margins!
    cam_data.ortho_scale = 11.4
    cam_obj = bpy.data.objects.new("IsoCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    target = Vector((0.0, 0.12, 0.32))
    az = math.radians(-45.0)
    el = math.radians(35.264)
    dist = 14.0
    # Wait: azimuth -45 deg places camera in front-right (+X, -Y); let's check:
    # With camera at (+X, -Y) looking at (0,0), Back-Left (-X,+Y) is upper-left, Back-Right (+X,+Y) is upper-right!
    # Wait: verify cross product! If cam is at (-X, -Y) (azimuth -135 deg), then +X is down-right and +Y is up-right;
    # If cam is at (0, -Y) looking straight +Y (front 3/4 view, slight yaw e.g. azimuth = -72 deg, elev = 32 deg),
    # then Station I (-X, +Y) is clearly LEFT, Station T (0, +Y) is CENTER, Station W (+X, +Y) is clearly RIGHT,
    # AND all 4 prismatic cell slots along X are 100% open & readable without overlapping behind the robot!
    # Let's use clean front-3/4 isometric (azimuth = -68 deg from +X -> cam at (+0.375, -0.927)*dist, elevation = 33 deg) —
    # wait: let's check -74 deg vs -45 deg! At -45 deg, (+X=+1.65, +Y=+0.91) projects to the RIGHT while (-X=-1.65, +Y=+0.91) projects UP-LEFT,
    # giving classic textbook isometric depth while keeping I (left), T (center), W (right) strictly ordered left-to-right!
    # Let's check exact screen X of I, T, W at az=-62 deg, el=33 deg:
    # right vector of camera looking from (cos(az), sin(az)) toward origin is (-sin(az), cos(az)) = (0.883, 0.469)!
    # So dot(I=(-1.65,0.91), right) = -1.03; dot(T=(0,0.91), right) = +0.43; dot(W=(1.65,0.91), right) = +1.88 -> SUPER CLEAN left-to-right isometric separation + rich 3D depth on every box!!
    az = math.radians(-64.0)
    el = math.radians(33.0)
    cam_pos = target + Vector((
        dist * math.cos(el) * math.cos(az),
        dist * math.cos(el) * math.sin(az),
        dist * math.sin(el),
    ))
    cam_obj.location = cam_pos
    direction = target - cam_pos
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # 9. Studio 3-Point Engineering Lighting (soft white industrial look)
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 0.85

    def add_area_light(name, loc, rot_target, energy, size, color=(1.0, 1.0, 1.0)):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = (Vector(rot_target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return lobj

    # Key light (front-left-top)
    add_area_light("KeyLight", (-5.5, -5.0, 7.5), (0, 0.2, 0.4), energy=950.0, size=6.0, color=(1.0, 0.99, 0.97))
    # Soft fill light (right-front)
    add_area_light("FillLight", (6.5, -4.5, 4.5), (0, 0.2, 0.4), energy=420.0, size=7.5, color=(0.95, 0.98, 1.0))
    # Rim light (back-top for metallic edge separation)
    add_area_light("RimLight", (0.5, 6.5, 5.5), (0, 0.3, 0.5), energy=360.0, size=8.0, color=(0.98, 0.99, 1.0))

    # 10. Render Settings: Cycles CPU + OpenImageDenoise, transparent film -> composited cleanly on white!
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 36
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    # 174 x 72 mm at 600 dpi -> 4110 x 1701 px (render at 300 dpi first? No, 300 dpi = 2055 x 850 is super crisp AND fast; let's render 600 dpi = 4110 x 1701 or 450 dpi = 3083 x 1276 — wait 4110x1701 with 48 samples + OIDN takes ~20s on M-series Mac! Let's use exact 600 dpi = 4110 x 1701!)
    scene.render.resolution_x = 4110
    scene.render.resolution_y = 1701
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    # Compute exact normalized (u, v) image coordinates of every 3D callout anchor!
    bpy.context.view_layer.update()
    anchors_3d = {
        "ref_artifact": Vector((-2.62, 0.91, 0.36)),
        "station_I": Vector((-1.65, 0.91, 1.32)),
        "insp_probe": Vector((-1.56, 0.91, 0.52)),
        "locked_cells": Vector((-1.83, 0.91, 0.32)),
        "intake_rack": Vector((-1.18, -0.10, 0.32)),
        "station_T": Vector((0.00, 0.36, 1.05)),
        "gripper_cell": Vector((-0.09, 0.91, 0.56)),
        "recycle_bin": Vector((1.08, -0.12, 0.28)),
        "station_W": Vector((1.65, 1.15, 1.40)),
        "welded_module": Vector((1.65, 0.91, 0.35)),
        "return_rail": Vector((0.15, -1.01, 0.08)),
    }
    anchors_2d = {}
    for k, pt in anchors_3d.items():
        co = world_to_camera_view(scene, cam_obj, pt)
        anchors_2d[k] = {"u": float(co.x), "v": float(co.y), "z": float(co.z)}

    with open(SRC_DIR / "fig1_anchors.json", "w", encoding="utf-8") as f:
        json.dump(anchors_2d, f, indent=2)

    bpy.ops.wm.save_as_mainfile(filepath=str(SRC_DIR / "fig1_cell.blend"))
    scene.render.filepath = str(SRC_DIR / "fig1_render_base.png")
    bpy.ops.render.render(write_still=True)
    print("BLENDER_FIG1_OK:", SRC_DIR / "fig1_render_base.png")


if __name__ == "__main__":
    build_scene()
