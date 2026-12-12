"""Build the three views of the selective assembly cell with Blender Cycles."""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector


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
    m_locked = make_mat("LockedCell", "#136084", metallic=0.42, roughness=0.30)
    m_cand = make_mat("CandCell", "#DC812F", metallic=0.35, roughness=0.28)
    m_rej = make_mat("RejCell", "#C86A32", metallic=0.30, roughness=0.38)
    m_copper = make_mat("Copper", "#C98A4B", metallic=0.85, roughness=0.25)
    m_brass = make_mat("RefArtifact", "#D4B348", metallic=0.88, roughness=0.18)
    m_dark = make_mat("DarkTech", "#263746", metallic=0.35, roughness=0.42)
    m_acc_I = make_mat("AccentI", "#087F75", metallic=0.10, roughness=0.38)
    m_acc_T = make_mat("AccentT", "#BF6627", metallic=0.10, roughness=0.38)
    m_acc_W = make_mat("AccentW", "#236491", metallic=0.10, roughness=0.38)
    m_laser = make_mat("LaserBeam", "#EF8523", metallic=0.0, roughness=0.2, emission=3.5)
    m_probe_glow = make_mat("ProbeLight", "#087F75", metallic=0.0, roughness=0.2, emission=2.2)

    # 1. Optical Assembly Bench + Perimeter Extruded Frame
    add_beveled_box("Workbench", (0, 0, -0.06), (6.4, 3.8, 0.12), m_table, bevel_width=0.02)
    # Aluminum perimeter rails
    add_beveled_box("FrameBack", (0, 1.92, -0.05), (6.48, 0.08, 0.14), m_frame, bevel_width=0.008)
    add_beveled_box("FrameFront", (0, -1.92, -0.05), (6.48, 0.08, 0.14), m_frame, bevel_width=0.008)
    add_beveled_box("FrameLeft", (-3.22, 0, -0.05), (0.08, 3.88, 0.14), m_frame, bevel_width=0.008)
    add_beveled_box("FrameRight", (3.22, 0, -0.05), (0.08, 3.88, 0.14), m_frame, bevel_width=0.008)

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
    build_pallet_and_cells("Waiting", (-1.0, -1.01, 0.10), 0., m_pallet, m_slot, m_locked, m_cand, m_copper,
                           locked_slots=(), cand_slot=0)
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

    add_cylinder("Rob_Wrist", (-0.09, 0.91, 0.84), 0.075, 0.14, m_dark)
    add_beveled_box("Rob_GripperBar", (-0.09, 0.91, 0.74), (0.22, 0.12, 0.06), m_frame, bevel_width=0.006)
    add_beveled_box("Rob_FingerL", (-0.17, 0.91, 0.64), (0.025, 0.08, 0.16), m_dark, bevel_width=0.003)
    add_beveled_box("Rob_FingerR", (-0.01, 0.91, 0.64), (0.025, 0.08, 0.16), m_dark, bevel_width=0.003)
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

    bpy.ops.mesh.primitive_plane_add(size=28.0, location=(0, 0, -0.125))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    floor.is_shadow_catcher = True

    # Production layout and an isolated detail fixture, at the same scale.
    cam_obj = bpy.data.objects.new("Assembly", bpy.data.cameras.new("Camera"))
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.data.type = 'ORTHO'
    def frame(center, scale, azimuth, elevation):
        az, el = math.radians(azimuth), math.radians(elevation)
        v = Vector((math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)))
        cam_obj.data.ortho_scale = scale
        cam_obj.location = Vector(center) + 14*v
        cam_obj.rotation_euler = (-v).to_track_quat('-Z','Y').to_euler()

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

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    bpy.context.preferences.filepaths.save_version = 0
    out = ROOT / 'renders'
    out.mkdir(exist_ok=True)
    scene.render.use_stamp_filename = False
    scene.render.use_stamp_date = False
    def render(name, w, h):
        scene.render.resolution_x, scene.render.resolution_y = w, h
        bpy.ops.render.render()
        bpy.data.images['Render Result'].save_render(str(out / (name + '.png')))
    frame((0,0,.20), 7.78, -104, 32)
    scene.render.resolution_x, scene.render.resolution_y = 2400, 1330
    scene.render.filepath = '//../renders/cell.png'
    # Keep the saved scene portable when a file browser is stored in a workspace.
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == 'FILE_BROWSER' and space.params:
                    # Clear any unused bytes left in Blender's fixed-length path field.
                    space.params.directory = b'/' * 1023
                    space.params.directory = b'//'
    bpy.ops.wm.save_as_mainfile(filepath=str(SRC_DIR / "fig1_cell.blend"))
    if '--scene-only' in sys.argv:
        return
    render('cell',2400,1330)
    for o in list(scene.objects):
        if o.type not in ['LIGHT','CAMERA']:
            o.hide_render = True
    frame((0,0,.24), 1.40, -62, 24)
    for installed in (False, True):
        name = 'Installed' if installed else 'Held'
        build_pallet_and_cells(name, (0,0,0), 0, m_pallet, m_slot, m_locked, m_cand, m_copper,
                               locked_slots=(0,1,2) if installed else (0,1),
                               cand_slot=None if installed else 2)
        for o in scene.objects:
            if o.name.startswith('Held'):
                if installed:
                    o.hide_render = True
                elif '_c' in o.name and 'locked' not in o.name:
                    o.location.z += .15
        render(name,1000,595)


if __name__ == "__main__":
    build_scene()
