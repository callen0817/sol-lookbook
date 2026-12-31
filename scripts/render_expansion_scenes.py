#!/usr/bin/env python3
"""
Blender 4.0 Cycles Renderer — 10 Expansion Scenes for the Remaining 46 Artworks
===============================================================================
Renders 5 new Act I scenes and 5 new Act II scenes (blank white walls, white
galleries, collector home interiors, and original-color continuous-coil 3D
sculptures) so all 102 artworks live inside the 50-page palindromic lookbook.
"""

import json
import math
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parent.parent
SPLINE_DIR = ROOT / "assets" / "splines"
OUT_DIR = ROOT / "assets" / "renders"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
import render_phase2_blender as base  # noqa: E402
import render_sculptures_original_colors as col3d  # noqa: E402


def spline_hex(stem: str, fallback: str = "#223344") -> str:
    p = SPLINE_DIR / f"{stem}.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        c = d.get("color")
        if c and c.startswith("#") and len(c) == 7:
            return c
    return fallback


def render_color_lobby(out_name: str, stem: str, height_m: float = 1.55, style: str = "chrome"):
    base.reset_scene()
    base.setup_world(outdoor=False)
    base.add_chrome_reflection_cards()
    wall_mat = base.make_material("LobbyWall", (0.94, 0.94, 0.935, 1.0), roughness=0.84)
    floor_mat = base.make_material("LimestoneFloor", (0.84, 0.835, 0.825, 1.0), roughness=0.22)
    base.add_box("BackWall", (0, 2.8, 3.2), (16, 0.3, 6.4), wall_mat)
    base.add_box("Floor", (0, 0, -0.05), (16, 14, 0.1), floor_mat)
    base.add_box("ColL", (-3.6, 2.4, 3.2), (0.55, 0.55, 6.4), wall_mat)
    base.add_box("ColR", (3.6, 2.4, 3.2), (0.55, 0.55, 6.4), wall_mat)

    mat = col3d.make_sculpture_mat(f"{out_name}_Mat", spline_hex(stem), style=style)
    obj = base.build_3d_coil_from_spline("Sculpture", SPLINE_DIR / f"{stem}.json", target_height=height_m, loc=(0, 0, 0.0), mat=mat, tube_ratio=0.017)
    obj.rotation_euler = (0, 0, math.radians(-16))

    cam_z = height_m * 0.50
    base.add_area_light("Skylight", (0.0, -0.5, 4.8), (0, 0, 0.8), energy=340, size_x=3.5, size_y=3.5)
    base.add_area_light("KeyL", (-3.2, -2.5, 3.0), (0, 0, cam_z), energy=260, size_x=1.8, size_y=2.2)
    base.add_area_light("RimR", (3.2, 1.0, 2.5), (0, 0, cam_z), energy=190, size_x=1.5, size_y=2.0)
    base.add_camera((0.42, -max(3.8, height_m * 2.85), cam_z + 0.08), (0, 0, cam_z), lens=48)
    bpy.context.scene.render.filepath = str(OUT_DIR / f"{out_name}.jpg")
    bpy.ops.render.render(write_still=True)


def render_color_plinth(out_name: str, stem: str, style: str = "matte"):
    base.reset_scene()
    base.setup_world(outdoor=False)
    base.add_chrome_reflection_cards()
    base.add_box("BackWall", (0, 2.4, 2.5), (10, 0.3, 5.0), base.make_material("W", (0.95, 0.95, 0.945, 1.0), roughness=0.86))
    base.add_box("Floor", (0, 0, -0.05), (10, 8, 0.1), base.make_material("F", (0.83, 0.83, 0.82, 1.0), roughness=0.35))
    base.add_box("Plinth", (0, 0, 0.48), (0.68, 0.68, 0.96), base.make_material("P", (0.91, 0.91, 0.905, 1.0), roughness=0.52))
    mat = col3d.make_sculpture_mat(f"{out_name}_Mat", spline_hex(stem), style=style)
    obj = base.build_3d_coil_from_spline("PlinthSculpture", SPLINE_DIR / f"{stem}.json", target_height=0.76, loc=(0, 0, 0.97), mat=mat, tube_ratio=0.017)
    obj.rotation_euler = (0, 0, math.radians(-16))
    base.add_area_light("TopSoft", (0, -0.4, 3.6), (0, 0, 1.3), energy=250, size_x=2.2, size_y=2.2)
    base.add_area_light("KeyL", (-2.4, -2.0, 2.4), (0, 0, 1.35), energy=220, size_x=1.4, size_y=1.6)
    base.add_area_light("RimR", (2.4, 0.8, 2.2), (0, 0, 1.35), energy=150, size_x=1.2)
    base.add_camera((0.35, -3.1, 1.44), (0, 0, 1.24), lens=50)
    bpy.context.scene.render.filepath = str(OUT_DIR / f"{out_name}.jpg")
    bpy.ops.render.render(write_still=True)


def render_color_shelf_trio(out_name: str, stems):
    base.reset_scene()
    base.setup_world(outdoor=False)
    base.add_chrome_reflection_cards()
    base.add_box("Wall", (0, 0.35, 1.0), (5, 0.1, 3.0), base.make_material("SW", (0.955, 0.955, 0.95, 1.0), roughness=0.86))
    base.add_box("Shelf", (0, 0.0, -0.04), (3.5, 0.65, 0.08), base.make_material("SS", (0.87, 0.85, 0.815, 1.0), roughness=0.45))

    xs = [-0.38, 0.0, 0.38]
    styles = ["chrome", "matte", "chrome"]
    for i, stem in enumerate(stems):
        m = col3d.make_sculpture_mat(f"{out_name}_{i}", spline_hex(stem), style=styles[i])
        sc = base.build_3d_coil_from_spline(f"Obj_{i}", SPLINE_DIR / f"{stem}.json", target_height=0.29, loc=(xs[i], 0.0, 0.0), mat=m, tube_ratio=0.017)
        sc.rotation_euler = (0, 0, math.radians(-10 + i * 10))

    base.add_area_light("KeyL", (-1.4, -1.3, 1.5), (0, 0, 0.16), energy=130, size_x=1.0, size_y=1.0)
    base.add_area_light("FillR", (1.6, -1.0, 1.2), (0, 0, 0.16), energy=75, size_x=1.2)
    base.add_camera((0.06, -1.48, 0.22), (0, 0, 0.15), lens=56)
    bpy.context.scene.render.filepath = str(OUT_DIR / f"{out_name}.jpg")
    bpy.ops.render.render(write_still=True)


def main():
    jobs = [
        # Act I (5 rendered scenes + 1 archive sheet = 6 pages)
        ("exp_a1_sovereign_lobby", lambda: render_color_lobby("exp_a1_sovereign_lobby", "Untitled 74", height_m=1.55, style="chrome")),
        ("exp_a2_quiet_gallery", lambda: base.render_white_gallery("exp_a2_quiet_gallery", ["Untitled 3", "Untitled 5", "Untitled 6", "Untitled 14"], box_size=(0.82, 0.96), framed=False)),
        ("exp_a3_posture_home", lambda: base.render_home_interior("exp_a3_posture_home", ["Untitled 39", "Untitled 40", "Untitled 41"], box_size=(0.78, 0.96))),
        ("exp_a4_relics_shelf", lambda: render_color_shelf_trio("exp_a4_relics_shelf", ["Untitled 26", "Untitled 62", "Untitled 63"])),
        ("exp_a5_kinetic_wall", lambda: base.render_blank_wall("exp_a5_kinetic_wall", ["Untitled 08", "Untitled 09", "Untitled 12"], aspect_box=(0.88, 0.92), framed=False)),
        # Act II (5 rendered scenes + 1 archive sheet = 6 pages)
        ("exp_b1_crown_plinth", lambda: render_color_plinth("exp_b1_crown_plinth", "bkaf_br08", style="matte")),
        ("exp_b2_signal_gallery", lambda: base.render_white_gallery("exp_b2_signal_gallery", ["bkaf_ca01", "bkaf_ca02", "bkaf_ca03"], box_size=(0.90, 0.90), framed=False)),
        ("exp_b3_ensemble_home", lambda: base.render_home_interior("exp_b3_ensemble_home", ["bkaf_cn02", "bkaf_cn06"], box_size=(0.96, 0.96))),
        ("exp_b4_companions_wall", lambda: base.render_blank_wall("exp_b4_companions_wall", ["bkaf_n05", "bkaf_n07", "bkaf_n08"], aspect_box=(0.88, 0.88), framed=False)),
        ("exp_b5_spark_lobby", lambda: render_color_lobby("exp_b5_spark_lobby", "bkaf_p01", height_m=1.48, style="chrome")),
    ]
    for name, fn in jobs:
        print(f"[EXP] {name} ...", flush=True)
        fn()
        print(f"[OK] {name}", flush=True)


if __name__ == "__main__":
    main()
