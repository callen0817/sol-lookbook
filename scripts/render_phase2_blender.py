#!/usr/bin/env python3
"""
Phase 2 Blender 4.0 Cycles Renderer — sōl IN THE ABSENCE OF
===========================================================
Zero-credit, 100% local photorealistic rendering of:
  - Blank white wall canvases (bottom-justified)
  - White cube gallery installations (bottom-justified)
  - Minimalist collector home interiors (bottom-justified)
  - KAWS & Koons inspired 3D sculptures (matte & high-reflective mirror chrome)
    at bookend (12 in), indoor gallery/lobby (3.5–6 ft), and monumental outdoor (20–28 ft) scales.

Run via:
  blender --background --python scripts/render_phase2_blender.py
"""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
CRISP_DIR = ROOT / "assets" / "art_crisp"
SPLINE_DIR = ROOT / "assets" / "splines"
OUT_DIR = ROOT / "assets" / "renders"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Import user's Bearbrick 3D geometry generator
sys.path.insert(0, str(ROOT / "scripts"))
import build_bearbrick_3d_minimal as bb_mod  # noqa: E402

RES_X = 1440
RES_Y = 810
SAMPLES = 32


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 2
    scene.render.resolution_x = RES_X
    scene.render.resolution_y = RES_Y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 93
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.18


def setup_world(outdoor=False):
    scene = bpy.context.scene
    world = bpy.data.worlds.new("SOL_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    if outdoor:
        # Clean architectural overcast pale sky gradient
        tex = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.86, 0.88, 0.90, 1.0)
        ramp.color_ramp.elements[1].position = 0.45
        ramp.color_ramp.elements[1].color = (0.95, 0.96, 0.98, 1.0)
        bg.inputs["Strength"].default_value = 1.15
        nt.links.new(tex.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    else:
        bg.inputs["Color"].default_value = (0.95, 0.95, 0.95, 1.0)
        bg.inputs["Strength"].default_value = 0.72
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def make_material(name, base_color=(0.95, 0.95, 0.95, 1.0), metallic=0.0, roughness=0.5, coat=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    return mat


def make_canvas_material(name, image_path: Path):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.78
    bsdf.inputs["Specular IOR Level"].default_value = 0.25 if "Specular IOR Level" in bsdf.inputs else 0.25

    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(str(image_path))
    tex.image = img
    tex.extension = "CLIP"

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (0.985, 0.982, 0.976, 1.0)  # Pure archival gallery cotton white
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Factor"])
    nt.links.new(tex.outputs["Color"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    return mat


def add_camera(loc, target, lens=50.0):
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = lens
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = Vector(loc)
    direction = Vector(target) - Vector(loc)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj
    return cam_obj


def add_area_light(name, loc, target, energy, size_x, size_y=None, color=(1.0, 0.995, 0.99)):
    ld = bpy.data.lights.new(name=name, type="AREA")
    ld.energy = energy
    ld.shape = "RECTANGLE" if size_y else "SQUARE"
    ld.size = size_x
    if size_y:
        ld.size_y = size_y
    ld.color = color
    obj = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(loc)
    obj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return obj


def add_sun(name, rot_deg, energy=2.5, angle_deg=3.0, color=(1.0, 0.99, 0.97)):
    ld = bpy.data.lights.new(name=name, type="SUN")
    ld.energy = energy
    ld.angle = math.radians(angle_deg)
    ld.color = color
    obj = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(obj)
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    return obj


def add_box(name, loc, scale, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    return obj


def add_chrome_reflection_cards():
    """Place subtle off-camera dark/bright studio reflection strips so Koons-style mirror chrome gleams."""
    dark_mat = make_material("RefCard_Dark", (0.04, 0.04, 0.045, 1.0), metallic=0.0, roughness=0.9)
    mid_mat = make_material("RefCard_Mid", (0.28, 0.28, 0.30, 1.0), metallic=0.0, roughness=0.8)
    # Off-camera left & right vertical negative-fill blades
    add_box("NegFill_L", (-4.2, -1.2, 2.2), (0.08, 1.4, 4.4), dark_mat)
    add_box("NegFill_R", (4.5, -1.8, 2.0), (0.08, 1.1, 4.0), mid_mat)
    add_box("NegFill_Top", (0.0, -3.5, 4.6), (3.8, 0.08, 0.7), dark_mat)


def add_stretched_canvas(name, image_path: Path, x_center, z_bottom, width, height, y_wall=0.0, framed=False):
    """Create a 3D stretched linen canvas (bottom-justified at z_bottom) with UV-mapped crisp art."""
    depth = 0.042
    # Backing stretched box
    side_mat = make_material(f"{name}_Side", (0.95, 0.945, 0.935, 1.0), roughness=0.82)
    add_box(f"{name}_Body", (x_center, y_wall - depth / 2.0, z_bottom + height / 2.0), (width, depth, height), side_mat)

    # Front art plane with clean inset padding so artwork breathes inside canvas
    pad_frac = 0.10
    art_w = width * (1.0 - 2 * pad_frac)
    art_h = height * (1.0 - 2 * pad_frac)

    # Preserve exact aspect ratio of tight-trimmed crisp PNG, bottom-justified inside canvas!
    img = bpy.data.images.load(str(image_path))
    iw, ih = img.size[0], img.size[1]
    aspect = iw / max(1, ih)
    if art_w / art_h > aspect:
        draw_h = art_h
        draw_w = draw_h * aspect
    else:
        draw_w = art_w
        draw_h = draw_w / aspect

    # White canvas front mat
    front_mat = make_material(f"{name}_FrontWhite", (0.985, 0.982, 0.976, 1.0), roughness=0.8)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(x_center, y_wall - depth - 0.001, z_bottom + height / 2.0))
    fp = bpy.context.active_object
    fp.rotation_euler = (math.radians(90), 0, 0)
    fp.scale = (width, height, 1.0)
    fp.data.materials.append(front_mat)

    # Artwork plane bottom-justified to canvas inner bottom baseline!
    art_z_bottom = z_bottom + height * pad_frac
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(x_center, y_wall - depth - 0.0025, art_z_bottom + draw_h / 2.0))
    ap = bpy.context.active_object
    ap.name = f"{name}_Art"
    ap.rotation_euler = (math.radians(90), 0, 0)
    ap.scale = (draw_w, draw_h, 1.0)
    ap.data.materials.append(make_canvas_material(f"{name}_Mat", image_path))

    if framed:
        frame_mat = make_material(f"{name}_Frame", (0.86, 0.80, 0.72, 1.0), roughness=0.55)  # Warm light maple
        ft = 0.022
        fd = depth + 0.018
        yc = y_wall - fd / 2.0
        add_box(f"{name}_FT", (x_center, yc, z_bottom + height + ft / 2), (width + 2 * ft, fd, ft), frame_mat)
        add_box(f"{name}_FB", (x_center, yc, z_bottom - ft / 2), (width + 2 * ft, fd, ft), frame_mat)
        add_box(f"{name}_FL", (x_center - width / 2 - ft / 2, yc, z_bottom + height / 2), (ft, fd, height), frame_mat)
        add_box(f"{name}_FR", (x_center + width / 2 + ft / 2, yc, z_bottom + height / 2), (ft, fd, height), frame_mat)


def build_3d_coil_from_spline(name, spline_path: Path, target_height: float, loc=(0, 0, 0), mat=None, tube_ratio=0.015, depth_ratio=0.08):
    """Turn extracted 2D squiggle splines into sleek continuous 3D bent-tube sculptures seated at z=loc[2]."""
    data = json.loads(spline_path.read_text(encoding="utf-8"))
    polylines = data["polylines"]

    all_y = [pt[1] for pl in polylines for pt in pl]
    min_y = min(all_y) if all_y else -0.5
    max_y = max(all_y) if all_y else 0.5
    span_y = max(max_y - min_y, 1e-4)

    curve_data = bpy.data.curves.new(name=f"{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 10
    curve_data.bevel_depth = target_height * tube_ratio * 0.5
    curve_data.bevel_resolution = 6
    curve_data.use_fill_caps = True

    for idx, pl in enumerate(polylines):
        if len(pl) < 2:
            continue
        spline = curve_data.splines.new("POLY")
        spline.points.add(len(pl) - 1)
        for i, (px, py) in enumerate(pl):
            x = px * (target_height / span_y)
            z = (py - min_y) * (target_height / span_y)
            # Gentle smooth architectural curve in Y (convex sculptural bow, zero jagged spikes!)
            y = -math.cos(min(1.5, abs(px) * 2.2)) * (target_height * depth_ratio)
            spline.points[i].co = (x, y, z, 1.0)

    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(loc)
    if mat:
        obj.data.materials.append(mat)
    return obj


def build_bearbrick_sculpture(name, target_height: float, loc=(0, 0, 0), mat=None):
    """Build user's exact minimal 3D coiled Bearbrick scaled to target_height (meters) seated at loc."""
    pts_mm = bb_mod.build_minimal_bearbrick_path(H=280.0)
    scale = target_height / 280.0
    zs = [p[2] for p in pts_mm]
    z_min = min(zs)

    curve_data = bpy.data.curves.new(name=f"{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 8
    curve_data.bevel_depth = target_height * 0.028 * 0.5
    curve_data.bevel_resolution = 8
    curve_data.use_fill_caps = True

    spline = curve_data.splines.new("POLY")
    spline.points.add(len(pts_mm) - 1)
    for i, (x, y, z) in enumerate(pts_mm):
        spline.points[i].co = (x * scale, y * scale, (z - z_min) * scale, 1.0)

    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(loc)
    if mat:
        obj.data.materials.append(mat)
    return obj


# ==========================================================================
# SCENE BUILDERS
# ==========================================================================

def render_blank_wall(out_name, art_stems, aspect_box=(1.05, 1.05), framed=False):
    reset_scene()
    setup_world(outdoor=False)
    wall_mat = make_material("WhitePlaster", (0.96, 0.96, 0.955, 1.0), roughness=0.88)
    add_box("Wall", (0, 0.1, 1.5), (14, 0.2, 8), wall_mat)

    n = len(art_stems)
    w, h = aspect_box
    gap = 0.24
    total_w = n * w + (n - 1) * gap
    x0 = -total_w / 2.0 + w / 2.0
    z_bottom = 1.05
    for i, stem in enumerate(art_stems):
        add_stretched_canvas(f"Canvas_{i}", CRISP_DIR / f"{stem}.png", x0 + i * (w + gap), z_bottom, w, h, y_wall=0.0, framed=framed)

    add_area_light("Key", (-2.8, -3.2, 3.8), (0, 0, z_bottom + h * 0.5), energy=320, size_x=2.4, size_y=1.8)
    add_area_light("Fill", (2.8, -3.4, 2.2), (0, 0, z_bottom + h * 0.5), energy=120, size_x=3.0, size_y=2.0)

    dist = max(3.6, total_w * 1.18 + 1.25, h * 2.55)
    add_camera((0, -dist, z_bottom + h * 0.5), (0, 0, z_bottom + h * 0.5), lens=48)
    bpy.context.scene.render.filepath = str(OUT_DIR / f"{out_name}.jpg")
    bpy.ops.render.render(write_still=True)


def render_white_gallery(out_name, art_stems, box_size=(1.15, 1.15), framed=False):
    reset_scene()
    setup_world(outdoor=False)
    wall_mat = make_material("GalleryWall", (0.955, 0.955, 0.95, 1.0), roughness=0.86)
    floor_mat = make_material("HonedConcrete", (0.83, 0.825, 0.815, 1.0), roughness=0.38)
    shadow_gap = make_material("ShadowGap", (0.18, 0.18, 0.18, 1.0), roughness=0.9)

    add_box("BackWall", (0, 0.15, 2.8), (16, 0.3, 5.6), wall_mat)
    add_box("Floor", (0, -4.5, -0.05), (16, 12, 0.1), floor_mat)
    add_box("BaseGap", (0, 0.01, 0.012), (16, 0.02, 0.024), shadow_gap)
    add_box("SideWallL", (-6.2, -3.5, 2.8), (0.3, 10, 5.6), wall_mat)

    n = len(art_stems)
    w, h = box_size
    gap = 0.24
    total_w = n * w + (n - 1) * gap
    x0 = -total_w / 2.0 + w / 2.0
    z_bottom = 0.88
    for i, stem in enumerate(art_stems):
        add_stretched_canvas(f"GalCanvas_{i}", CRISP_DIR / f"{stem}.png", x0 + i * (w + gap), z_bottom, w, h, y_wall=0.0, framed=framed)
        add_area_light(f"Track_{i}", (x0 + i * (w + gap), -1.6, 3.8), (x0 + i * (w + gap), 0, z_bottom + h * 0.5), energy=140, size_x=0.6)

    add_area_light("Skylight", (0, -2.8, 4.6), (0, -0.5, 1.2), energy=260, size_x=5.0, size_y=2.5)
    dist = max(4.2, total_w * 1.02 + 1.65, h * 2.5)
    add_camera((0.18, -dist, 1.38), (0, 0, 1.32), lens=42)
    bpy.context.scene.render.filepath = str(OUT_DIR / f"{out_name}.jpg")
    bpy.ops.render.render(write_still=True)


def render_home_interior(out_name, art_stems, box_size=(0.82, 0.98)):
    reset_scene()
    setup_world(outdoor=False)
    wall_mat = make_material("HomePlaster", (0.96, 0.955, 0.945, 1.0), roughness=0.88)
    floor_mat = make_material("PaleOak", (0.80, 0.74, 0.66, 1.0), roughness=0.45)
    cred_mat = make_material("Travertine", (0.88, 0.855, 0.815, 1.0), roughness=0.52)
    cushion_mat = make_material("BoucleWhite", (0.94, 0.935, 0.92, 1.0), roughness=0.92)

    add_box("BackWall", (0, 0.15, 2.4), (12, 0.3, 4.8), wall_mat)
    add_box("Floor", (0, -3.5, -0.05), (12, 9, 0.1), floor_mat)

    add_box("Credenza", (0, -0.26, 0.36), (3.6, 0.50, 0.54), cred_mat)
    add_box("CredLegL", (-1.55, -0.26, 0.045), (0.08, 0.44, 0.09), make_material("LegDark", (0.12, 0.12, 0.12, 1.0), roughness=0.6))
    add_box("CredLegR", (1.55, -0.26, 0.045), (0.08, 0.44, 0.09), make_material("LegDark2", (0.12, 0.12, 0.12, 1.0), roughness=0.6))
    add_box("Book1", (1.28, -0.24, 0.655), (0.34, 0.25, 0.045), cushion_mat)
    add_box("Book2", (1.26, -0.24, 0.695), (0.28, 0.22, 0.035), wall_mat)

    n = len(art_stems)
    w, h = box_size
    gap = 0.20
    total_w = n * w + (n - 1) * gap
    x0 = -total_w / 2.0 + w / 2.0
    z_bottom = 0.96
    for i, stem in enumerate(art_stems):
        add_stretched_canvas(f"HomeArt_{i}", CRISP_DIR / f"{stem}.png", x0 + i * (w + gap), z_bottom, w, h, y_wall=0.0, framed=True)

    add_area_light("WindowL", (-3.8, -1.8, 2.2), (0.4, 0, 1.2), energy=420, size_x=1.8, size_y=2.4, color=(1.0, 0.985, 0.96))
    add_area_light("SoftFill", (2.5, -3.2, 2.6), (0, 0, 1.2), energy=130, size_x=3.0, size_y=2.0)

    dist = max(4.0, total_w * 1.08 + 1.45)
    add_camera((0.12, -dist, 1.22), (0, 0, 1.12), lens=44)
    bpy.context.scene.render.filepath = str(OUT_DIR / f"{out_name}.jpg")
    bpy.ops.render.render(write_still=True)


def render_sculpture_lobby(out_name, stem, finish="chrome", height_m=1.55, is_bearbrick=False, suspended=False, multi_stems=None):
    reset_scene()
    setup_world(outdoor=False)
    add_chrome_reflection_cards()

    wall_mat = make_material("LobbyWall", (0.94, 0.94, 0.935, 1.0), roughness=0.84)
    floor_mat = make_material("LimestoneFloor", (0.83, 0.825, 0.815, 1.0), roughness=0.22)
    add_box("BackWall", (0, 2.8, 3.2), (16, 0.3, 6.4), wall_mat)
    add_box("Floor", (0, 0, -0.05), (16, 14, 0.1), floor_mat)
    add_box("ColL", (-3.6, 2.4, 3.2), (0.55, 0.55, 6.4), wall_mat)
    add_box("ColR", (3.6, 2.4, 3.2), (0.55, 0.55, 6.4), wall_mat)

    mats = {
        "chrome": make_material("KoonsChrome", (0.88, 0.90, 0.92, 1.0), metallic=1.0, roughness=0.05, coat=1.0),
        "obsidian_chrome": make_material("ObsidianChrome", (0.05, 0.055, 0.065, 1.0), metallic=0.96, roughness=0.06, coat=1.0),
        "matte_ivory": make_material("KawsMatteIvory", (0.92, 0.90, 0.865, 1.0), metallic=0.0, roughness=0.68, coat=0.05),
        "matte_obsidian": make_material("KawsMatteObsidian", (0.06, 0.06, 0.065, 1.0), metallic=0.0, roughness=0.72),
        "crimson_chrome": make_material("KoonsCrimson", (0.72, 0.05, 0.08, 1.0), metallic=0.98, roughness=0.05, coat=1.0),
    }

    if is_bearbrick:
        obj = build_bearbrick_sculpture("Bearbrick", target_height=height_m, loc=(0, 0, 0.0), mat=mats[finish])
        obj.rotation_euler = (0, 0, math.radians(-16))
        cam_z = height_m * 0.50
    elif multi_stems:
        finishes = ["chrome", "matte_obsidian", "obsidian_chrome"]
        xs = [-1.35, 0.0, 1.35]
        zs = [0.95, 1.30, 0.85]
        wire_mat = make_material("Wire", (0.4, 0.4, 0.4, 1.0), metallic=0.9, roughness=0.2)
        for i, s in enumerate(multi_stems):
            sc = build_3d_coil_from_spline(f"Susp_{i}", SPLINE_DIR / f"{s}.json", target_height=0.92, loc=(xs[i], 0, zs[i]), mat=mats[finishes[i]], tube_ratio=0.017)
            sc.rotation_euler = (0, 0, math.radians(-12 + i * 12))
            add_box(f"Cable_{i}", (xs[i], 0, zs[i] + 2.4), (0.004, 0.004, 3.6), wire_mat)
        cam_z = 1.45
    else:
        obj = build_3d_coil_from_spline("Sculpture", SPLINE_DIR / f"{stem}.json", target_height=height_m, loc=(0, 0, 0.0), mat=mats[finish], tube_ratio=0.016)
        obj.rotation_euler = (0, 0, math.radians(-16))
        cam_z = height_m * 0.50

    add_area_light("Skylight", (0.0, -0.5, 4.8), (0, 0, 0.8), energy=320, size_x=3.5, size_y=3.5)
    add_area_light("KeyL", (-3.2, -2.5, 3.0), (0, 0, cam_z), energy=260, size_x=1.8, size_y=2.2)
    add_area_light("RimR", (3.2, 1.0, 2.5), (0, 0, cam_z), energy=190, size_x=1.5, size_y=2.0)

    dist = 5.2 if multi_stems else max(3.6, height_m * 2.85)
    add_camera((0.42, -dist, cam_z + 0.08), (0, 0, cam_z), lens=48)
    bpy.context.scene.render.filepath = str(OUT_DIR / f"{out_name}.jpg")
    bpy.ops.render.render(write_still=True)


def render_sculpture_plinth(out_name, stem, finish="crimson_chrome"):
    reset_scene()
    setup_world(outdoor=False)
    add_chrome_reflection_cards()

    wall_mat = make_material("PlinthWall", (0.95, 0.95, 0.945, 1.0), roughness=0.86)
    plinth_mat = make_material("MuseumPlinth", (0.91, 0.91, 0.905, 1.0), roughness=0.52)
    floor_mat = make_material("GalleryFloor", (0.83, 0.83, 0.82, 1.0), roughness=0.35)

    add_box("BackWall", (0, 2.4, 2.5), (10, 0.3, 5.0), wall_mat)
    add_box("Floor", (0, 0, -0.05), (10, 8, 0.1), floor_mat)
    add_box("Plinth", (0, 0, 0.48), (0.68, 0.68, 0.96), plinth_mat)

    if finish == "crimson_chrome":
        mat = make_material("KoonsCrimson", (0.76, 0.04, 0.08, 1.0), metallic=0.98, roughness=0.04, coat=1.0)
    else:
        mat = make_material("ChalkMatte", (0.14, 0.14, 0.145, 1.0), metallic=0.0, roughness=0.68, coat=0.05)

    obj = build_3d_coil_from_spline("PlinthSculpture", SPLINE_DIR / f"{stem}.json", target_height=0.76, loc=(0, 0, 0.97), mat=mat, tube_ratio=0.017)
    obj.rotation_euler = (0, 0, math.radians(-16))

    add_area_light("TopSoft", (0, -0.4, 3.6), (0, 0, 1.3), energy=240, size_x=2.2, size_y=2.2)
    add_area_light("KeyL", (-2.4, -2.0, 2.4), (0, 0, 1.35), energy=220, size_x=1.4, size_y=1.6)
    add_area_light("RimR", (2.4, 0.8, 2.2), (0, 0, 1.35), energy=150, size_x=1.2)

    add_camera((0.35, -3.1, 1.44), (0, 0, 1.24), lens=50)
    bpy.context.scene.render.filepath = str(OUT_DIR / f"{out_name}.jpg")
    bpy.ops.render.render(write_still=True)


def render_bookends(out_name, stems):
    reset_scene()
    setup_world(outdoor=False)
    add_chrome_reflection_cards()

    wall_mat = make_material("ShelfWall", (0.955, 0.955, 0.95, 1.0), roughness=0.86)
    shelf_mat = make_material("TravertineShelf", (0.87, 0.85, 0.815, 1.0), roughness=0.45)
    book_w = make_material("BookWhite", (0.97, 0.965, 0.955, 1.0), roughness=0.82)
    book_g = make_material("BookGray", (0.85, 0.85, 0.845, 1.0), roughness=0.82)
    chrome = make_material("BookendChrome", (0.90, 0.91, 0.93, 1.0), metallic=1.0, roughness=0.04, coat=1.0)
    matte = make_material("BookendMatte", (0.12, 0.12, 0.125, 1.0), metallic=0.0, roughness=0.68)

    add_box("Wall", (0, 0.35, 1.0), (5, 0.1, 3.0), wall_mat)
    add_box("Shelf", (0, 0.0, -0.04), (3.5, 0.65, 0.08), shelf_mat)

    if len(stems) == 2:
        for i, (bw, bh, m) in enumerate([(0.042, 0.30, book_w), (0.036, 0.28, book_g), (0.048, 0.31, book_w), (0.038, 0.29, book_w), (0.044, 0.30, book_g)]):
            bx = -0.10 + i * 0.048
            add_box(f"Mono_{i}", (bx, 0.0, bh / 2.0), (bw, 0.23, bh), m)
        s1 = build_3d_coil_from_spline("BE_L", SPLINE_DIR / f"{stems[0]}.json", target_height=0.30, loc=(-0.29, 0.0, 0.0), mat=matte, tube_ratio=0.017)
        s1.rotation_euler = (0, 0, math.radians(-10))
        s2 = build_3d_coil_from_spline("BE_R", SPLINE_DIR / f"{stems[1]}.json", target_height=0.30, loc=(0.29, 0.0, 0.0), mat=chrome, tube_ratio=0.017)
        s2.rotation_euler = (0, 0, math.radians(10))
    else:
        mats = [chrome, matte, chrome]
        xs = [-0.38, 0.0, 0.38]
        for i, stem in enumerate(stems):
            sc = build_3d_coil_from_spline(f"Obj_{i}", SPLINE_DIR / f"{stem}.json", target_height=0.29, loc=(xs[i], 0.0, 0.0), mat=mats[i % 3], tube_ratio=0.017)
            sc.rotation_euler = (0, 0, math.radians(-10 + i * 10))

    add_area_light("KeyL", (-1.4, -1.3, 1.5), (0, 0, 0.16), energy=120, size_x=1.0, size_y=1.0)
    add_area_light("FillR", (1.6, -1.0, 1.2), (0, 0, 0.16), energy=65, size_x=1.2)
    add_camera((0.06, -1.48, 0.22), (0, 0, 0.15), lens=56)
    bpy.context.scene.render.filepath = str(OUT_DIR / f"{out_name}.jpg")
    bpy.ops.render.render(write_still=True)


def render_outdoor_monument(out_name, stem, finish="matte_obsidian", height_m=7.5):
    reset_scene()
    setup_world(outdoor=True)

    plaza_mat = make_material("ConcretePlaza", (0.82, 0.82, 0.81, 1.0), roughness=0.68)
    ped_mat = make_material("StoneBase", (0.76, 0.76, 0.75, 1.0), roughness=0.58)
    add_box("Plaza", (0, 0, -0.25), (120, 120, 0.5), plaza_mat)
    add_box("BaseStep", (0, 0, 0.18), (4.6, 3.2, 0.36), ped_mat)

    if finish == "chrome":
        mat = make_material("MonumentChrome", (0.90, 0.92, 0.94, 1.0), metallic=1.0, roughness=0.04, coat=1.0)
    else:
        mat = make_material("MonumentObsidian", (0.055, 0.058, 0.062, 1.0), metallic=0.08, roughness=0.62)

    obj = build_3d_coil_from_spline("Monument", SPLINE_DIR / f"{stem}.json", target_height=height_m, loc=(0, 0, 0.36), mat=mat, tube_ratio=0.015, depth_ratio=0.07)
    obj.rotation_euler = (0, 0, math.radians(-16))

    fig_mat = make_material("ScaleFigure", (0.14, 0.14, 0.14, 1.0), roughness=0.85)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.14, depth=1.35, location=(3.4, -1.2, 0.675))
    bpy.context.active_object.data.materials.append(fig_mat)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.13, location=(3.4, -1.2, 1.56))
    bpy.context.active_object.data.materials.append(fig_mat)

    add_sun("Sun", (52, 12, -38), energy=3.2, angle_deg=2.2)
    add_camera((1.8, -height_m * 2.45, 1.75), (0.3, 0, height_m * 0.50), lens=36)
    bpy.context.scene.render.filepath = str(OUT_DIR / f"{out_name}.jpg")
    bpy.ops.render.render(write_still=True)


def main():
    jobs = [
        # --- ACT I (S -> Ō) ---
        ("p05_bearbrick_lobby", lambda: render_sculpture_lobby("p05_bearbrick_lobby", "Untitled 76", finish="chrome", height_m=1.45, is_bearbrick=True)),
        ("p06_luxury_gallery", lambda: render_white_gallery("p06_luxury_gallery", ["Untitled 15", "Untitled 16", "Untitled 17", "Untitled 57"], box_size=(0.82, 0.82), framed=False)),
        ("p07_motion_wall", lambda: render_blank_wall("p07_motion_wall", ["Untitled 20", "Untitled 56"], aspect_box=(1.15, 0.92), framed=False)),
        ("p08_pulse_plinth", lambda: render_sculpture_plinth("p08_pulse_plinth", "Untitled 55", finish="crimson_chrome")),
        ("p09_presence_outdoor", lambda: render_outdoor_monument("p09_presence_outdoor", "Untitled 2", finish="matte_obsidian", height_m=6.4)),
        ("p10_stillness_gallery", lambda: render_white_gallery("p10_stillness_gallery", ["Untitled 69", "Untitled 11"], box_size=(1.15, 1.15), framed=False)),
        ("p11_discipline_home", lambda: render_home_interior("p11_discipline_home", ["Untitled 70", "Untitled 71", "Untitled 72"], box_size=(0.78, 0.96))),
        ("p12_weight_lobby", lambda: render_sculpture_lobby("p12_weight_lobby", "Untitled 73", finish="matte_ivory", height_m=1.65)),
        ("p13_company_home", lambda: render_home_interior("p13_company_home", ["Untitled 10", "Untitled 61"], box_size=(0.92, 1.05))),
        ("p14_permanence_bookends", lambda: render_bookends("p14_permanence_bookends", ["Untitled 60", "Untitled 64", "Untitled 66"])),
        ("p15_poise_wall", lambda: render_blank_wall("p15_poise_wall", ["Untitled 67"], aspect_box=(0.95, 1.35), framed=False)),
        # --- ACT II (Ō -> L) ---
        ("p18_monolith_outdoor", lambda: render_outdoor_monument("p18_monolith_outdoor", "Untitled", finish="chrome", height_m=8.2)),
        ("p19_mythology_gallery", lambda: render_white_gallery("p19_mythology_gallery", ["Untitled 25", "Untitled 24"], box_size=(1.15, 1.15), framed=False)),
        ("p20_brotherhood_gallery", lambda: render_white_gallery("p20_brotherhood_gallery", ["TMNT 001"], box_size=(1.85, 1.55), framed=False)),
        ("p21_saturday_home", lambda: render_home_interior("p21_saturday_home", ["Untitled 07", "Untitled 13", "Untitled 29"], box_size=(0.78, 0.88))),
        ("p22_memory_plinth", lambda: render_sculpture_plinth("p22_memory_plinth", "bkaf_n04", finish="matte_chalk")),
        ("p23_afterschool_wall", lambda: render_blank_wall("p23_afterschool_wall", ["bkaf_cn01", "bkaf_cn03", "bkaf_cn04"], aspect_box=(0.88, 0.88), framed=False)),
        ("p24_familiar_home", lambda: render_home_interior("p24_familiar_home", ["bkaf_n01", "bkaf_n03", "bkaf_n09"], box_size=(0.78, 0.92))),
        ("p25_together_gallery", lambda: render_white_gallery("p25_together_gallery", ["bkaf_br09", "bkaf_n06"], box_size=(1.20, 1.05), framed=False)),
        ("p26_beginning_bookends", lambda: render_bookends("p26_beginning_bookends", ["Untitled 42", "Untitled 4"])),
        ("p27_elemental_lobby", lambda: render_sculpture_lobby("p27_elemental_lobby", None, multi_stems=["Untitled 36", "Untitled 35", "Untitled 1"])),
        ("p28_onward_lobby", lambda: render_sculpture_lobby("p28_onward_lobby", "Untitled 75", finish="obsidian_chrome", height_m=1.80)),
    ]

    canvases_only = "--canvases-only" in sys.argv
    canvas_keys = ("wall", "gallery", "home")
    for name, fn in jobs:
        if canvases_only and not any(k in name for k in canvas_keys):
            continue
        out_file = OUT_DIR / f"{name}.jpg"
        print(f"[RENDER] {name} ...", flush=True)
        fn()
        print(f"[OK] {out_file} ({out_file.stat().st_size // 1024} KB)", flush=True)


if __name__ == "__main__":
    main()
