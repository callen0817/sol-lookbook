"""
Blender 5.x script to build the MINIMAL, STRENGTH-OPTIMIZED 3D rounded
SŌL Bearbrick Coil Sculpture (~40% fewer squiggles, bolder tube diameter):
  - 200%  -> 140 mm H  (~73 mm W  x  43 mm D)  |  tube ≈  3.92 mm
  - 400%  -> 280 mm H  (~146 mm W x  86 mm D)  |  tube ≈  7.84 mm
  - 1000% -> 700 mm H  (~365 mm W x 215 mm D)  |  tube ≈ 19.60 mm

Optimized for:
  - Fewer overhangs & easier support removal in FDM/resin 3D printing
  - Stronger, stiffer walls & simpler bends/welds for large-scale metal/resin
  - Clean, iconic minimal negative space while preserving full 3D Be@rbrick roundness
"""

import math
import traceback
from pathlib import Path

import bpy
from mathutils import Vector

OUT_DIR = Path(r"c:\Users\calle\sol-squiggle\output\bearbrick_3d_minimal")
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / "blender_minimal.log"

SIZES = [
    ("200pct_140mm", 140.0),
    ("400pct_280mm", 280.0),
    ("1000pct_700mm", 700.0),
]

# Bolder, stiffer sculptural tube (~2.8% of total height)
TUBE_DIAMETER_RATIO = 0.028

# Primary silver color extracted from the user's Bearbrick (#b6b8ba)
SILVER_RGBA = (0.72, 0.73, 0.74, 1.0)


def log(msg: str):
    print(msg, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_units_mm():
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 0.001
    scene.unit_settings.length_unit = "MILLIMETERS"


def make_silver_material(name="SOL_Silver_Minimal_Sculpture"):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = SILVER_RGBA
        bsdf.inputs["Metallic"].default_value = 0.94
        bsdf.inputs["Roughness"].default_value = 0.22
    return mat


def superellipse_pt(theta: float, rx: float, ry: float, n: float = 2.0):
    c = math.cos(theta)
    s = math.sin(theta)
    p = 2.0 / n
    x = math.copysign(abs(c) ** p, c) * rx
    y = math.copysign(abs(s) ** p, s) * ry
    return x, y


def smooth_interp(t: float, keyframes):
    if t <= keyframes[0][0]:
        return keyframes[0][1]
    if t >= keyframes[-1][0]:
        return keyframes[-1][1]
    for (t0, v0), (t1, v1) in zip(keyframes, keyframes[1:]):
        if t0 <= t <= t1:
            u = (t - t0) / max(1e-9, t1 - t0)
            u = u * u * (3.0 - 2.0 * u)
            return v0 + (v1 - v0) * u
    return keyframes[-1][1]


def helix_points(z0, z1, turns, rx_fn, ry_fn, cx_fn=None, cy_fn=None, n_fn=None, pts_per_turn=32, start_theta=0.0):
    total_pts = max(10, int(round(turns * pts_per_turn)))
    pts = []
    for i in range(total_pts + 1):
        t = i / float(total_pts)
        z = z0 + (z1 - z0) * t
        theta = start_theta + 2.0 * math.pi * turns * t
        rx = rx_fn(t)
        ry = ry_fn(t)
        cx = cx_fn(t) if cx_fn else 0.0
        cy = cy_fn(t) if cy_fn else 0.0
        n = n_fn(t) if n_fn else 2.0
        dx, dy = superellipse_pt(theta, rx, ry, n=n)
        pts.append((cx + dx, cy + dy, z))
    return pts


def ear_helix(side: int, h: float = 280.0):
    """Minimal rounded tilted Bearbrick ear (2.0 bold turns)."""
    cx_base = side * 0.145 * h
    cz_base = 0.892 * h
    tilt = math.radians(side * 28.0)
    cos_t, sin_t = math.cos(tilt), math.sin(tilt)
    pts = []
    turns = 2.0
    steps = int(turns * 28)
    for i in range(steps + 1):
        t = i / float(steps)
        theta = 2.0 * math.pi * turns * t
        rad_scale = math.sin(0.24 + 0.72 * t * math.pi)
        lx = math.cos(theta) * (0.068 * h * rad_scale)
        ly = math.sin(theta) * (0.042 * h * (0.58 + 0.42 * rad_scale))
        lz = (t - 0.15) * (0.105 * h)
        rx = lx * cos_t + lz * sin_t
        rz = -lx * sin_t + lz * cos_t
        pts.append((cx_base + rx, ly, cz_base + rz))
    return pts


def connect_smooth(p0, p1, n=8, bulge=0.0):
    v0 = Vector(p0)
    v1 = Vector(p1)
    out = []
    for i in range(1, n):
        t = i / float(n)
        p = v0.lerp(v1, t)
        if bulge != 0.0:
            p.y += math.sin(math.pi * t) * bulge
        out.append((p.x, p.y, p.z))
    return out


def build_minimal_bearbrick_path(H: float = 280.0):
    """
    ONE continuous, minimal, strength-optimized 3D rounded coil matching
    authentic Medicom Be@rbrick proportions:
      - Ears: 2.0 turns each
      - Head: 6.5 turns (rounded pear shape)
      - Torso: 5.5 turns (plump belly bulge forward)
      - Arms: 4.5 turns each (cylindrical curved)
      - Legs + feet: 5.0 turns each (forward-protruding rounded Bearbrick feet)
    """
    head_rx = [
        (0.00, 0.090 * H),
        (0.14, 0.148 * H),
        (0.30, 0.175 * H),
        (0.55, 0.160 * H),
        (0.78, 0.146 * H),
        (0.92, 0.114 * H),
        (1.00, 0.045 * H),
    ]
    head_ry = [
        (0.00, 0.082 * H),
        (0.16, 0.118 * H),
        (0.34, 0.140 * H),
        (0.60, 0.132 * H),
        (0.82, 0.114 * H),
        (0.95, 0.084 * H),
        (1.00, 0.036 * H),
    ]
    head_cy = [
        (0.00, 0.00),
        (0.30, -0.014 * H),
        (0.65, -0.006 * H),
        (1.00, 0.00),
    ]

    torso_rx = [
        (0.00, 0.128 * H),
        (0.20, 0.135 * H),
        (0.55, 0.144 * H),
        (0.82, 0.138 * H),
        (1.00, 0.118 * H),
    ]
    torso_ry = [
        (0.00, 0.088 * H),
        (0.25, 0.098 * H),
        (0.58, 0.122 * H),
        (0.84, 0.110 * H),
        (1.00, 0.092 * H),
    ]
    torso_cy = [
        (0.00, 0.00),
        (0.58, -0.012 * H),
        (1.00, 0.00),
    ]

    path = []

    # 1. Left ear (tip -> base) -> smooth crown bridge -> Right ear (base -> tip -> base) -> Head
    le = ear_helix(-1, H)
    re = ear_helix(+1, H)
    head_pts = helix_points(
        z0=0.902 * H,
        z1=0.618 * H,
        turns=6.5,
        rx_fn=lambda t: smooth_interp(1.0 - t, head_rx),
        ry_fn=lambda t: smooth_interp(1.0 - t, head_ry),
        cy_fn=lambda t: smooth_interp(1.0 - t, head_cy),
        n_fn=lambda t: 2.15,
        pts_per_turn=34,
        start_theta=math.pi * 0.9,
    )
    path.extend(le[::-1])
    path.extend(connect_smooth(path[-1], re[0], n=10, bulge=-0.012 * H))
    path.extend(re)
    path.extend(connect_smooth(path[-1], re[0], n=6, bulge=-0.008 * H))
    path.extend(connect_smooth(path[-1], head_pts[0], n=6, bulge=-0.006 * H))
    path.extend(head_pts)

    # 2. Torso (5.5 bold rounded-box turns)
    torso_pts = helix_points(
        z0=0.598 * H,
        z1=0.335 * H,
        turns=5.5,
        rx_fn=lambda t: smooth_interp(t, torso_rx),
        ry_fn=lambda t: smooth_interp(t, torso_ry),
        cy_fn=lambda t: smooth_interp(t, torso_cy),
        n_fn=lambda t: 3.1,
        pts_per_turn=34,
        start_theta=0.0,
    )
    path.extend(connect_smooth(path[-1], torso_pts[0], n=6))
    path.extend(torso_pts)

    def arm_helix(side: int, bottom_up=False):
        def cx_fn(t):
            return side * smooth_interp(t, [(0.0, 0.175 * H), (0.5, 0.198 * H), (1.0, 0.205 * H)])

        def cy_fn(t):
            return smooth_interp(t, [(0.0, 0.0), (0.6, -0.008 * H), (1.0, -0.018 * H)])

        def r_fn(t):
            return smooth_interp(t, [(0.0, 0.037 * H), (0.2, 0.044 * H), (0.75, 0.041 * H), (0.90, 0.046 * H), (1.0, 0.030 * H)])

        pts = helix_points(
            z0=0.578 * H,
            z1=0.318 * H,
            turns=4.5,
            rx_fn=r_fn,
            ry_fn=lambda t: r_fn(t) * 1.05,
            cx_fn=cx_fn,
            cy_fn=cy_fn,
            n_fn=lambda t: 2.2,
            pts_per_turn=28,
            start_theta=0.0 if side > 0 else math.pi,
        )
        return pts[::-1] if bottom_up else pts

    la_up = arm_helix(-1, bottom_up=True)
    path.extend(connect_smooth(path[-1], la_up[0], n=8, bulge=-0.012 * H))
    path.extend(la_up)

    ra_down = arm_helix(+1, bottom_up=False)
    path.extend(connect_smooth(path[-1], ra_down[0], n=14, bulge=0.095 * H))
    path.extend(ra_down)

    def leg_helix(side: int, bottom_up=False):
        cx = side * 0.072 * H

        def rx_fn(t):
            return smooth_interp(t, [(0.0, 0.056 * H), (0.76, 0.056 * H), (0.92, 0.060 * H), (1.0, 0.056 * H)])

        def ry_fn(t):
            return smooth_interp(t, [(0.0, 0.068 * H), (0.72, 0.068 * H), (0.88, 0.105 * H), (1.0, 0.098 * H)])

        def cy_fn(t):
            return smooth_interp(t, [(0.0, 0.0), (0.70, 0.0), (0.88, -0.036 * H), (1.0, -0.032 * H)])

        pts = helix_points(
            z0=0.315 * H,
            z1=0.014 * H,  # leaves exact room for bolder tube radius so feet sit solid at Z=0
            turns=5.0,
            rx_fn=rx_fn,
            ry_fn=ry_fn,
            cx_fn=lambda t: cx,
            cy_fn=cy_fn,
            n_fn=lambda t: 3.4 if t < 0.76 else 2.3,
            pts_per_turn=30,
            start_theta=0.0 if side > 0 else math.pi,
        )
        return pts[::-1] if bottom_up else pts

    rl = leg_helix(+1, bottom_up=False)
    path.extend(connect_smooth(path[-1], rl[0], n=8, bulge=-0.012 * H))
    path.extend(rl)

    # Strong base connector uniting both feet right at Z=0 for rock-solid standing stability!
    ll_up = leg_helix(-1, bottom_up=True)
    path.extend(connect_smooth(path[-1], ll_up[0], n=8))
    path.extend(ll_up)

    return path


def create_curve_object(name, points, bevel_radius, mat, col):
    cdata = bpy.data.curves.new(name=name + "_CurveData", type="CURVE")
    cdata.dimensions = "3D"
    cdata.resolution_u = 12
    cdata.bevel_mode = "ROUND"
    cdata.bevel_depth = bevel_radius
    cdata.bevel_resolution = 8
    cdata.use_fill_caps = True
    cdata.fill_mode = "FULL"
    cdata.materials.append(mat)

    spline = cdata.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for idx, (x, y, z) in enumerate(points):
        spline.points[idx].co = (x, y, z, 1.0)
        spline.points[idx].radius = 1.0

    obj = bpy.data.objects.new(name, cdata)
    col.objects.link(obj)
    return obj


def world_bbox(obj):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    corners = [eval_obj.matrix_world @ Vector(c) for c in eval_obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def export_stl(obj, path: Path):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if hasattr(bpy.ops.wm, "stl_export"):
        bpy.ops.wm.stl_export(filepath=str(path), export_selected_objects=True, global_scale=1.0, use_scene_unit=False)
    else:
        bpy.ops.export_mesh.stl(filepath=str(path), use_selection=True, global_scale=1.0)


def setup_studio(center: Vector, height: float):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 1000
    scene.render.film_transparent = False

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.12, 0.12, 0.14, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    bpy.ops.mesh.primitive_plane_add(size=height * 10.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "Preview_Floor"
    fmat = bpy.data.materials.new("FloorMat")
    fmat.use_nodes = True
    fbsdf = fmat.node_tree.nodes.get("Principled BSDF")
    if fbsdf:
        fbsdf.inputs["Base Color"].default_value = (0.16, 0.16, 0.18, 1.0)
        fbsdf.inputs["Roughness"].default_value = 0.45
    floor.data.materials.append(fmat)

    def add_area(name, loc, energy, size):
        bpy.ops.object.light_add(type="AREA", location=loc)
        l = bpy.context.active_object
        l.name = name
        l.data.energy = energy
        l.data.size = size
        direction = center - l.location
        l.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return l

    add_area("KeyLight", (height * 1.4, -height * 1.8, height * 1.5), energy=height * height * 12.0, size=height * 1.2)
    add_area("FillLight", (-height * 1.6, -height * 1.2, height * 0.9), energy=height * height * 5.0, size=height * 1.5)
    add_area("RimLight", (0.0, height * 1.8, height * 1.4), energy=height * height * 11.0, size=height * 1.2)

    bpy.ops.object.camera_add()
    cam = bpy.context.active_object
    cam.name = "Preview_Camera"
    cam.data.lens = 50.0
    cam.data.clip_start = 1.0
    cam.data.clip_end = height * 40.0
    scene.camera = cam
    return cam, floor


def point_camera(cam, loc, target):
    cam.location = Vector(loc)
    direction = Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def main():
    clear_scene()
    set_units_mm()

    mat = make_silver_material()
    col_print = bpy.data.collections.new("SOL_Bearbrick_Minimal_Sizes")
    bpy.context.scene.collection.children.link(col_print)

    col_master = bpy.data.collections.new("Editable_Master_Curve")
    bpy.context.scene.collection.children.link(col_master)

    pts_400 = build_minimal_bearbrick_path(280.0)
    master = create_curve_object("SOL_Bearbrick_MINIMAL_MASTER_CURVE", pts_400, 0.5 * 280.0 * TUBE_DIAMETER_RATIO, mat, col_master)
    master.hide_render = True
    master.location.x = -520.0

    created = []
    for label, target_h in SIZES:
        pts = build_minimal_bearbrick_path(target_h)
        bevel_r = 0.5 * target_h * TUBE_DIAMETER_RATIO
        obj = create_curve_object(f"SOL_Bearbrick_Minimal_{label}", pts, bevel_r, mat, col_print)

        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.convert(target="MESH")

        bmin, bmax = world_bbox(obj)
        s = target_h / max(1e-6, (bmax.z - bmin.z))
        obj.scale = (s, s, s)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        bmin, bmax = world_bbox(obj)
        obj.location = (0.0, 0.0, -bmin.z)
        bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

        stl_path = OUT_DIR / f"sol_bearbrick_minimal_{label}.stl"
        export_stl(obj, stl_path)
        bmin, bmax = world_bbox(obj)
        d = bmax - bmin
        log(
            f"[EXPORTED] {stl_path.name} | "
            f"W={d.x:.1f}mm D={d.y:.1f}mm H={d.z:.1f}mm | "
            f"tube≈{target_h * TUBE_DIAMETER_RATIO:.2f}mm | "
            f"verts={len(obj.data.vertices)} faces={len(obj.data.polygons)}"
        )
        created.append(obj)

    obj_200, obj_400, obj_1000 = created
    obj_200.hide_render = True
    obj_1000.hide_render = True

    c400 = Vector((0.0, 0.0, 140.0))
    cam, _ = setup_studio(center=c400, height=280.0)

    point_camera(cam, (0.0, -560.0, 145.0), c400)
    bpy.context.scene.render.filepath = str(OUT_DIR / "bearbrick_minimal_front.png")
    bpy.ops.render.render(write_still=True)

    point_camera(cam, (560.0, 0.0, 145.0), c400)
    bpy.context.scene.render.filepath = str(OUT_DIR / "bearbrick_minimal_side.png")
    bpy.ops.render.render(write_still=True)

    point_camera(cam, (360.0, -420.0, 200.0), c400)
    bpy.context.scene.render.filepath = str(OUT_DIR / "bearbrick_minimal_angle.png")
    bpy.ops.render.render(write_still=True)

    obj_200.hide_render = False
    obj_1000.hide_render = False
    obj_200.location.x = -260.0
    obj_400.location.x = -90.0
    obj_1000.location.x = 200.0

    c_line = Vector((10.0, 0.0, 310.0))
    point_camera(cam, (10.0, -1420.0, 340.0), c_line)
    bpy.context.scene.render.filepath = str(OUT_DIR / "bearbrick_minimal_lineup.png")
    bpy.ops.render.render(write_still=True)

    blend_path = OUT_DIR / "sol_bearbrick_minimal.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    log(f"[SAVED BLEND] {blend_path}")


if __name__ == "__main__":
    LOG_PATH.write_text("START\n", encoding="utf-8")
    try:
        main()
        log("DONE")
    except Exception:
        log("ERROR:\n" + traceback.format_exc())
        raise
