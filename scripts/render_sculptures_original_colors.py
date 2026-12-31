#!/usr/bin/env python3
"""
Phase 2 Blender 4.0 Cycles Renderer — Original-Color 3D Sculptures Pass
=======================================================================
Re-renders all 10 3D sculpture scenes using each artwork's true original
colors (KAWS-inspired satin-matte & Koons-inspired colored mirror chrome),
including multi-zone original color mapping for the Mecha monument.
"""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
SPLINE_DIR = ROOT / "assets" / "splines"
OUT_DIR = ROOT / "assets" / "renders"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
import build_bearbrick_3d_minimal as bb_mod  # noqa: E402
import render_phase2_blender as base  # noqa: E402


def hex_to_linear_rgba(hex_str: str):
    h = hex_str.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    # Convert sRGB to linear for physically accurate Cycles AgX rendering
    return (r ** 2.2, g ** 2.2, b ** 2.2, 1.0)


def make_sculpture_mat(name: str, hex_color: str, style: str = "chrome"):
    rgba = hex_to_linear_rgba(hex_color)
    if style == "chrome":
        # Jeff Koons high-reflective colored mirror chrome
        return base.make_material(name, base_color=rgba, metallic=0.96, roughness=0.055, coat=1.0)
    elif style == "gloss":
        # High-gloss lacquered ceramic/vinyl (strong color pop + crisp white highlights)
        return base.make_material(name, base_color=rgba, metallic=0.12, roughness=0.12, coat=1.0)
    else:
        # KAWS-inspired satin-matte cast vinyl/ceramic
        return base.make_material(name, base_color=rgba, metallic=0.02, roughness=0.58, coat=0.08)


def build_multicolor_mecha(name, spline_path: Path, target_height: float, loc=(0, 0, 0)):
    """Build 3D Mecha sculpture from continuous squiggle path with original 3-color zones (red torso, gold arms/leg, blue leg)."""
    data = json.loads(spline_path.read_text(encoding="utf-8"))
    polylines = data["polylines"]
    all_y = [pt[1] for pl in polylines for pt in pl]
    min_y, max_y = min(all_y), max(all_y)
    span_y = max(max_y - min_y, 1e-4)

    mats = {
        "red": make_sculpture_mat("Mecha_Red", "#a81822", style="chrome"),
        "gold": make_sculpture_mat("Mecha_Gold", "#c49622", style="chrome"),
        "blue": make_sculpture_mat("Mecha_Blue", "#1c4a8c", style="chrome"),
    }

    def point_zone(px, py):
        nz = (py - min_y) / span_y
        if nz < 0.48:
            return "blue" if px > 0.0 else "gold"
        return "gold" if abs(px) > 0.14 else "red"

    objs = []
    seg_idx = 0
    for pl in polylines:
        if len(pl) < 2:
            continue
        # Partition continuous polyline into contiguous same-zone runs (sharing boundary point for seamless continuity)
        run = [pl[0]]
        cur_zone = point_zone(pl[0][0], pl[0][1])
        runs = []
        for pt in pl[1:]:
            z = point_zone(pt[0], pt[1])
            run.append(pt)
            if z != cur_zone:
                runs.append((cur_zone, run))
                run = [pt]
                cur_zone = z
        if len(run) >= 2:
            runs.append((cur_zone, run))

        for zone, pts in runs:
            if len(pts) < 2:
                continue
            curve_data = bpy.data.curves.new(name=f"{name}_{seg_idx}", type="CURVE")
            curve_data.dimensions = "3D"
            curve_data.resolution_u = 10
            curve_data.bevel_depth = target_height * 0.016 * 0.5
            curve_data.bevel_resolution = 6
            curve_data.use_fill_caps = True

            spline = curve_data.splines.new("POLY")
            spline.points.add(len(pts) - 1)
            for i, (px, py) in enumerate(pts):
                x = px * (target_height / span_y)
                z_val = (py - min_y) * (target_height / span_y)
                y = -math.cos(min(1.5, abs(px) * 2.2)) * (target_height * 0.07)
                spline.points[i].co = (x, y, z_val, 1.0)

            obj = bpy.data.objects.new(f"{name}_{seg_idx}", curve_data)
            bpy.context.collection.objects.link(obj)
            obj.location = Vector(loc)
            obj.rotation_euler = (0, 0, math.radians(-16))
            obj.data.materials.append(mats[zone])
            objs.append(obj)
            seg_idx += 1
    return objs


def render_p05_bearbrick():
    base.reset_scene()
    base.setup_world(outdoor=False)
    base.add_chrome_reflection_cards()
    wall_mat = base.make_material("LobbyWall", (0.94, 0.94, 0.935, 1.0), roughness=0.84)
    floor_mat = base.make_material("LimestoneFloor", (0.84, 0.835, 0.825, 1.0), roughness=0.22)
    base.add_box("BackWall", (0, 2.8, 3.2), (16, 0.3, 6.4), wall_mat)
    base.add_box("Floor", (0, 0, -0.05), (16, 14, 0.1), floor_mat)
    base.add_box("ColL", (-3.6, 2.4, 3.2), (0.55, 0.55, 6.4), wall_mat)
    base.add_box("ColR", (3.6, 2.4, 3.2), (0.55, 0.55, 6.4), wall_mat)

    # Original Untitled 76 emerald-teal (#00706d) in Koons-style mirror chrome!
    mat = make_sculpture_mat("BearbrickTealChrome", "#007370", style="chrome")
    obj = base.build_bearbrick_sculpture("Bearbrick", target_height=1.45, loc=(0, 0, 0.0), mat=mat)
    obj.rotation_euler = (0, 0, math.radians(-16))

    base.add_area_light("Skylight", (0.0, -0.5, 4.8), (0, 0, 0.8), energy=340, size_x=3.5, size_y=3.5)
    base.add_area_light("KeyL", (-3.2, -2.5, 3.0), (0, 0, 0.72), energy=280, size_x=1.8, size_y=2.2)
    base.add_area_light("RimR", (3.2, 1.0, 2.5), (0, 0, 0.72), energy=200, size_x=1.5, size_y=2.0)
    base.add_camera((0.42, -4.1, 0.80), (0, 0, 0.72), lens=48)
    bpy.context.scene.render.filepath = str(OUT_DIR / "p05_bearbrick_lobby.jpg")
    bpy.ops.render.render(write_still=True)


def render_p08_heart():
    # Original crimson (#9e101f) mirror chrome on plinth
    base.reset_scene()
    base.setup_world(outdoor=False)
    base.add_chrome_reflection_cards()
    base.add_box("BackWall", (0, 2.4, 2.5), (10, 0.3, 5.0), base.make_material("W", (0.95, 0.95, 0.945, 1.0), roughness=0.86))
    base.add_box("Floor", (0, 0, -0.05), (10, 8, 0.1), base.make_material("F", (0.83, 0.83, 0.82, 1.0), roughness=0.35))
    base.add_box("Plinth", (0, 0, 0.48), (0.68, 0.68, 0.96), base.make_material("P", (0.91, 0.91, 0.905, 1.0), roughness=0.52))
    mat = make_sculpture_mat("HeartCrimson", "#a81020", style="chrome")
    obj = base.build_3d_coil_from_spline("Heart", SPLINE_DIR / "Untitled 55.json", target_height=0.76, loc=(0, 0, 0.97), mat=mat, tube_ratio=0.017)
    obj.rotation_euler = (0, 0, math.radians(-16))
    base.add_area_light("TopSoft", (0, -0.4, 3.6), (0, 0, 1.3), energy=260, size_x=2.2, size_y=2.2)
    base.add_area_light("KeyL", (-2.4, -2.0, 2.4), (0, 0, 1.35), energy=230, size_x=1.4, size_y=1.6)
    base.add_area_light("RimR", (2.4, 0.8, 2.2), (0, 0, 1.35), energy=160, size_x=1.2)
    base.add_camera((0.35, -3.1, 1.44), (0, 0, 1.24), lens=50)
    bpy.context.scene.render.filepath = str(OUT_DIR / "p08_pulse_plinth.jpg")
    bpy.ops.render.render(write_still=True)


def render_p09_presence_outdoor():
    # Original Untitled 2 jade-forest green (#0f7a60) in KAWS satin-matte!
    base.reset_scene()
    base.setup_world(outdoor=True)
    base.add_box("Plaza", (0, 0, -0.25), (120, 120, 0.5), base.make_material("Plaza", (0.83, 0.83, 0.82, 1.0), roughness=0.68))
    base.add_box("BaseStep", (0, 0, 0.18), (4.6, 3.2, 0.36), base.make_material("Base", (0.76, 0.76, 0.75, 1.0), roughness=0.58))
    mat = make_sculpture_mat("PresenceJadeMatte", "#128568", style="matte")
    obj = base.build_3d_coil_from_spline("Monument", SPLINE_DIR / "Untitled 2.json", target_height=6.4, loc=(0, 0, 0.36), mat=mat, tube_ratio=0.016, depth_ratio=0.07)
    obj.rotation_euler = (0, 0, math.radians(-16))
    fig_mat = base.make_material("ScaleFig", (0.14, 0.14, 0.14, 1.0), roughness=0.85)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.14, depth=1.35, location=(3.4, -1.2, 0.675))
    bpy.context.active_object.data.materials.append(fig_mat)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.13, location=(3.4, -1.2, 1.56))
    bpy.context.active_object.data.materials.append(fig_mat)
    base.add_sun("Sun", (52, 12, -38), energy=3.2, angle_deg=2.2)
    base.add_camera((1.8, -6.4 * 2.45, 1.75), (0.3, 0, 6.4 * 0.50), lens=36)
    bpy.context.scene.render.filepath = str(OUT_DIR / "p09_presence_outdoor.jpg")
    bpy.ops.render.render(write_still=True)


def render_p12_weight_lobby():
    # Original Untitled 73 warm espresso-mahogany (#5e3832) in KAWS satin-matte!
    base.reset_scene()
    base.setup_world(outdoor=False)
    base.add_chrome_reflection_cards()
    wall_mat = base.make_material("LobbyWall", (0.94, 0.94, 0.935, 1.0), roughness=0.84)
    floor_mat = base.make_material("LimestoneFloor", (0.84, 0.835, 0.825, 1.0), roughness=0.22)
    base.add_box("BackWall", (0, 2.8, 3.2), (16, 0.3, 6.4), wall_mat)
    base.add_box("Floor", (0, 0, -0.05), (16, 14, 0.1), floor_mat)
    base.add_box("ColL", (-3.6, 2.4, 3.2), (0.55, 0.55, 6.4), wall_mat)
    base.add_box("ColR", (3.6, 2.4, 3.2), (0.55, 0.55, 6.4), wall_mat)
    mat = make_sculpture_mat("WeightEspressoMatte", "#5e3832", style="matte")
    obj = base.build_3d_coil_from_spline("Sculpture", SPLINE_DIR / "Untitled 73.json", target_height=1.65, loc=(0, 0, 0.0), mat=mat, tube_ratio=0.017)
    obj.rotation_euler = (0, 0, math.radians(-16))
    base.add_area_light("Skylight", (0.0, -0.5, 4.8), (0, 0, 0.8), energy=340, size_x=3.5, size_y=3.5)
    base.add_area_light("KeyL", (-3.2, -2.5, 3.0), (0, 0, 0.82), energy=260, size_x=1.8, size_y=2.2)
    base.add_area_light("RimR", (3.2, 1.0, 2.5), (0, 0, 0.82), energy=190, size_x=1.5, size_y=2.0)
    base.add_camera((0.42, -4.7, 0.90), (0, 0, 0.82), lens=48)
    bpy.context.scene.render.filepath = str(OUT_DIR / "p12_weight_lobby.jpg")
    bpy.ops.render.render(write_still=True)


def render_p14_permanence_bookends():
    # Original colors: Untitled 60 (#47677b steel blue chrome), Untitled 64 (#2f3655 indigo matte), Untitled 66 (#8a1628 ruby chrome)
    base.reset_scene()
    base.setup_world(outdoor=False)
    base.add_chrome_reflection_cards()
    base.add_box("Wall", (0, 0.35, 1.0), (5, 0.1, 3.0), base.make_material("SW", (0.955, 0.955, 0.95, 1.0), roughness=0.86))
    base.add_box("Shelf", (0, 0.0, -0.04), (3.5, 0.65, 0.08), base.make_material("SS", (0.87, 0.85, 0.815, 1.0), roughness=0.45))

    specs = [
        ("Untitled 60", -0.38, "#476f88", "chrome"),
        ("Untitled 64", 0.0, "#2f3a60", "matte"),
        ("Untitled 66", 0.38, "#8c1528", "chrome"),
    ]
    for i, (stem, x, col, st) in enumerate(specs):
        m = make_sculpture_mat(f"Perm_{i}", col, style=st)
        sc = base.build_3d_coil_from_spline(f"Obj_{i}", SPLINE_DIR / f"{stem}.json", target_height=0.29, loc=(x, 0.0, 0.0), mat=m, tube_ratio=0.017)
        sc.rotation_euler = (0, 0, math.radians(-10 + i * 10))

    base.add_area_light("KeyL", (-1.4, -1.3, 1.5), (0, 0, 0.16), energy=130, size_x=1.0, size_y=1.0)
    base.add_area_light("FillR", (1.6, -1.0, 1.2), (0, 0, 0.16), energy=75, size_x=1.2)
    base.add_camera((0.06, -1.48, 0.22), (0, 0, 0.15), lens=56)
    bpy.context.scene.render.filepath = str(OUT_DIR / "p14_permanence_bookends.jpg")
    bpy.ops.render.render(write_still=True)


def render_p18_monolith_outdoor():
    # Original multi-color Mecha (red torso, gold arms/leg, royal blue leg) in Koons mirror chrome!
    base.reset_scene()
    base.setup_world(outdoor=True)
    base.add_box("Plaza", (0, 0, -0.25), (120, 120, 0.5), base.make_material("Plaza", (0.83, 0.83, 0.82, 1.0), roughness=0.68))
    base.add_box("BaseStep", (0, 0, 0.18), (4.6, 3.2, 0.36), base.make_material("Base", (0.76, 0.76, 0.75, 1.0), roughness=0.58))
    build_multicolor_mecha("Mecha", SPLINE_DIR / "Untitled.json", target_height=8.2, loc=(0, 0, 0.36))
    fig_mat = base.make_material("ScaleFig", (0.14, 0.14, 0.14, 1.0), roughness=0.85)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.14, depth=1.35, location=(3.6, -1.2, 0.675))
    bpy.context.active_object.data.materials.append(fig_mat)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.13, location=(3.6, -1.2, 1.56))
    bpy.context.active_object.data.materials.append(fig_mat)
    base.add_sun("Sun", (52, 12, -38), energy=3.2, angle_deg=2.2)
    base.add_camera((1.8, -8.2 * 2.45, 1.75), (0.3, 0, 8.2 * 0.50), lens=36)
    bpy.context.scene.render.filepath = str(OUT_DIR / "p18_monolith_outdoor.jpg")
    bpy.ops.render.render(write_still=True)


def render_p22_memory_plinth():
    # Original bkaf_n04 SpongeBob vibrant ochre-yellow (#c8c228) in KAWS satin-matte!
    base.reset_scene()
    base.setup_world(outdoor=False)
    base.add_chrome_reflection_cards()
    base.add_box("BackWall", (0, 2.4, 2.5), (10, 0.3, 5.0), base.make_material("W", (0.95, 0.95, 0.945, 1.0), roughness=0.86))
    base.add_box("Floor", (0, 0, -0.05), (10, 8, 0.1), base.make_material("F", (0.83, 0.83, 0.82, 1.0), roughness=0.35))
    base.add_box("Plinth", (0, 0, 0.48), (0.68, 0.68, 0.96), base.make_material("P", (0.91, 0.91, 0.905, 1.0), roughness=0.52))
    mat = make_sculpture_mat("MemoryYellowMatte", "#cfc428", style="gloss")
    obj = base.build_3d_coil_from_spline("Memory", SPLINE_DIR / "bkaf_n04.json", target_height=0.76, loc=(0, 0, 0.97), mat=mat, tube_ratio=0.017)
    obj.rotation_euler = (0, 0, math.radians(-16))
    base.add_area_light("TopSoft", (0, -0.4, 3.6), (0, 0, 1.3), energy=250, size_x=2.2, size_y=2.2)
    base.add_area_light("KeyL", (-2.4, -2.0, 2.4), (0, 0, 1.35), energy=220, size_x=1.4, size_y=1.6)
    base.add_area_light("RimR", (2.4, 0.8, 2.2), (0, 0, 1.35), energy=150, size_x=1.2)
    base.add_camera((0.35, -3.1, 1.44), (0, 0, 1.24), lens=50)
    bpy.context.scene.render.filepath = str(OUT_DIR / "p22_memory_plinth.jpg")
    bpy.ops.render.render(write_still=True)


def render_p26_beginning_bookends():
    # Original Untitled 42 (#7a464d dusty plum matte) & Untitled 4 (#a32d7c berry magenta chrome)
    base.reset_scene()
    base.setup_world(outdoor=False)
    base.add_chrome_reflection_cards()
    base.add_box("Wall", (0, 0.35, 1.0), (5, 0.1, 3.0), base.make_material("SW", (0.955, 0.955, 0.95, 1.0), roughness=0.86))
    base.add_box("Shelf", (0, 0.0, -0.04), (3.5, 0.65, 0.08), base.make_material("SS", (0.87, 0.85, 0.815, 1.0), roughness=0.45))
    book_w = base.make_material("BookWhite", (0.97, 0.965, 0.955, 1.0), roughness=0.82)
    book_g = base.make_material("BookGray", (0.85, 0.85, 0.845, 1.0), roughness=0.82)
    for i, (bw, bh, m) in enumerate([(0.042, 0.30, book_w), (0.036, 0.28, book_g), (0.048, 0.31, book_w), (0.038, 0.29, book_w), (0.044, 0.30, book_g)]):
        base.add_box(f"Mono_{i}", (-0.10 + i * 0.048, 0.0, bh / 2.0), (bw, 0.23, bh), m)

    m1 = make_sculpture_mat("BE_PlumMatte", "#7a464d", style="matte")
    m2 = make_sculpture_mat("BE_BerryChrome", "#a82e80", style="chrome")
    s1 = base.build_3d_coil_from_spline("BE_L", SPLINE_DIR / "Untitled 42.json", target_height=0.30, loc=(-0.29, 0.0, 0.0), mat=m1, tube_ratio=0.017)
    s1.rotation_euler = (0, 0, math.radians(-10))
    s2 = base.build_3d_coil_from_spline("BE_R", SPLINE_DIR / "Untitled 4.json", target_height=0.30, loc=(0.29, 0.0, 0.0), mat=m2, tube_ratio=0.017)
    s2.rotation_euler = (0, 0, math.radians(10))

    base.add_area_light("KeyL", (-1.4, -1.3, 1.5), (0, 0, 0.16), energy=130, size_x=1.0, size_y=1.0)
    base.add_area_light("FillR", (1.6, -1.0, 1.2), (0, 0, 0.16), energy=75, size_x=1.2)
    base.add_camera((0.06, -1.48, 0.22), (0, 0, 0.15), lens=56)
    bpy.context.scene.render.filepath = str(OUT_DIR / "p26_beginning_bookends.jpg")
    bpy.ops.render.render(write_still=True)


def render_p27_elemental_lobby():
    # Original colors: Untitled 36 (#004a73 ocean blue chrome), Untitled 35 (#6b603c olive-bronze matte), Untitled 1 (#c88200 amber gold chrome)
    base.reset_scene()
    base.setup_world(outdoor=False)
    base.add_chrome_reflection_cards()
    wall_mat = base.make_material("LobbyWall", (0.94, 0.94, 0.935, 1.0), roughness=0.84)
    floor_mat = base.make_material("LimestoneFloor", (0.84, 0.835, 0.825, 1.0), roughness=0.22)
    base.add_box("BackWall", (0, 2.8, 3.2), (16, 0.3, 6.4), wall_mat)
    base.add_box("Floor", (0, 0, -0.05), (16, 14, 0.1), floor_mat)
    base.add_box("ColL", (-3.6, 2.4, 3.2), (0.55, 0.55, 6.4), wall_mat)
    base.add_box("ColR", (3.6, 2.4, 3.2), (0.55, 0.55, 6.4), wall_mat)

    wire_mat = base.make_material("Wire", (0.4, 0.4, 0.4, 1.0), metallic=0.9, roughness=0.2)
    specs = [
        ("Untitled 36", -1.35, 0.95, "#004e7a", "chrome"),
        ("Untitled 35", 0.0, 1.30, "#6e623d", "matte"),
        ("Untitled 1", 1.35, 0.85, "#cc8600", "chrome"),
    ]
    for i, (s, x, z, col, st) in enumerate(specs):
        m = make_sculpture_mat(f"Elem_{i}", col, style=st)
        sc = base.build_3d_coil_from_spline(f"Susp_{i}", SPLINE_DIR / f"{s}.json", target_height=0.92, loc=(x, 0, z), mat=m, tube_ratio=0.017)
        sc.rotation_euler = (0, 0, math.radians(-12 + i * 12))
        base.add_box(f"Cable_{i}", (x, 0, z + 2.4), (0.004, 0.004, 3.6), wire_mat)

    base.add_area_light("Skylight", (0.0, -0.5, 4.8), (0, 0, 0.8), energy=340, size_x=3.5, size_y=3.5)
    base.add_area_light("KeyL", (-3.2, -2.5, 3.0), (0, 0, 1.45), energy=260, size_x=1.8, size_y=2.2)
    base.add_area_light("RimR", (3.2, 1.0, 2.5), (0, 0, 1.45), energy=190, size_x=1.5, size_y=2.0)
    base.add_camera((0.42, -5.2, 1.53), (0, 0, 1.45), lens=48)
    bpy.context.scene.render.filepath = str(OUT_DIR / "p27_elemental_lobby.jpg")
    bpy.ops.render.render(write_still=True)


def render_p28_onward_lobby():
    # Original Untitled 75 deep cobalt-indigo (#312c6b) in Koons mirror chrome!
    base.reset_scene()
    base.setup_world(outdoor=False)
    base.add_chrome_reflection_cards()
    wall_mat = base.make_material("LobbyWall", (0.94, 0.94, 0.935, 1.0), roughness=0.84)
    floor_mat = base.make_material("LimestoneFloor", (0.84, 0.835, 0.825, 1.0), roughness=0.22)
    base.add_box("BackWall", (0, 2.8, 3.2), (16, 0.3, 6.4), wall_mat)
    base.add_box("Floor", (0, 0, -0.05), (16, 14, 0.1), floor_mat)
    base.add_box("ColL", (-3.6, 2.4, 3.2), (0.55, 0.55, 6.4), wall_mat)
    base.add_box("ColR", (3.6, 2.4, 3.2), (0.55, 0.55, 6.4), wall_mat)
    mat = make_sculpture_mat("OnwardCobaltChrome", "#312c70", style="chrome")
    obj = base.build_3d_coil_from_spline("Sculpture", SPLINE_DIR / "Untitled 75.json", target_height=1.80, loc=(0, 0, 0.0), mat=mat, tube_ratio=0.016)
    obj.rotation_euler = (0, 0, math.radians(-16))
    base.add_area_light("Skylight", (0.0, -0.5, 4.8), (0, 0, 0.8), energy=340, size_x=3.5, size_y=3.5)
    base.add_area_light("KeyL", (-3.2, -2.5, 3.0), (0, 0, 0.90), energy=260, size_x=1.8, size_y=2.2)
    base.add_area_light("RimR", (3.2, 1.0, 2.5), (0, 0, 0.90), energy=190, size_x=1.5, size_y=2.0)
    base.add_camera((0.42, -5.1, 0.98), (0, 0, 0.90), lens=48)
    bpy.context.scene.render.filepath = str(OUT_DIR / "p28_onward_lobby.jpg")
    bpy.ops.render.render(write_still=True)


def main():
    jobs = [
        ("p05_bearbrick_lobby", render_p05_bearbrick),
        ("p08_pulse_plinth", render_p08_heart),
        ("p09_presence_outdoor", render_p09_presence_outdoor),
        ("p12_weight_lobby", render_p12_weight_lobby),
        ("p14_permanence_bookends", render_p14_permanence_bookends),
        ("p18_monolith_outdoor", render_p18_monolith_outdoor),
        ("p22_memory_plinth", render_p22_memory_plinth),
        ("p26_beginning_bookends", render_p26_beginning_bookends),
        ("p27_elemental_lobby", render_p27_elemental_lobby),
        ("p28_onward_lobby", render_p28_onward_lobby),
    ]
    for name, fn in jobs:
        print(f"[COLOR-3D] {name} ...", flush=True)
        fn()
        print(f"[OK] {name}", flush=True)


if __name__ == "__main__":
    main()
