#!/usr/bin/env python3
"""
Rebuild all 56 curated lookbook artworks using sol_squiggle.py (--method scan --style coil),
preserving each piece's original color and limb separation, stripping sol_tag.png,
tight-trimming PNGs for exact bottom-justification, and exporting clean continuous
SVG polylines for Blender 3D tubular sculpture generation.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "lookbook-manifest.json"
ART_DIR = ROOT / "assets" / "art"
SQUIGGLE_DIR = ROOT / "assets" / "art_squiggle"
CRISP_DIR = ROOT / "assets" / "art_crisp"
SPLINE_DIR = ROOT / "assets" / "splines"
SIL_TMP = ROOT / "assets" / "_sil_tmp"
SCRIPT = ROOT / "scripts" / "sol_squiggle.py"

for d in (SQUIGGLE_DIR, CRISP_DIR, SPLINE_DIR, SIL_TMP):
    d.mkdir(parents=True, exist_ok=True)


def extract_original_hex(bgr: np.ndarray, alpha: np.ndarray) -> str:
    fg = bgr[alpha > 80]
    if len(fg) == 0:
        return "#141414"
    hsv = cv2.cvtColor(fg.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sat = (hsv[:, 1] > 40) & (hsv[:, 2] > 40)
    if sat.sum() > 40:
        med = np.median(fg[sat], axis=0).astype(np.uint8)
    else:
        med = np.array([20, 20, 20], dtype=np.uint8)
    return f"#{med[2]:02x}{med[1]:02x}{med[0]:02x}"


def build_limb_preserving_silhouette(src_path: Path):
    img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
    h, w = img.shape[:2]
    bgr = img[:, :, :3]
    alpha = img[:, :, 3].copy() if img.shape[2] == 4 else np.clip((250 - cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)) * 4, 0, 255).astype(np.uint8)
    # Strip bottom-right sol_tag.png stamp
    alpha[int(h * 0.85):, int(w * 0.82):] = 0

    hex_col = extract_original_hex(bgr, alpha)
    r = int(hex_col[1:3], 16)
    g = int(hex_col[3:5], 16)
    b = int(hex_col[5:7], 16)

    mask = (alpha > 45).astype(np.uint8) * 255
    # Narrow vertical close ONLY (bridges horizontal zig-zag strokes without merging arms/legs!)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 19)))
    closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Fill tiny internal pinholes (< 2.5% of foreground area) while keeping real limb/ring cutouts open
    fg_area = max(1, int((closed > 0).sum()))
    inv = cv2.bitwise_not(closed)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    border_labels = set(labels[0, :].tolist() + labels[-1, :].tolist() + labels[:, 0].tolist() + labels[:, -1].tolist())
    for l in range(1, num_l):
        if l not in border_labels and stats[l, cv2.CC_STAT_AREA] < fg_area * 0.025:
            closed[labels == l] = 255

    closed = cv2.GaussianBlur(closed, (5, 5), 0)
    _, closed = cv2.threshold(closed, 115, 255, cv2.THRESH_BINARY)

    solid = np.zeros((h, w, 4), dtype=np.uint8)
    solid[closed > 0, :3] = (b, g, r)
    solid[closed > 0, 3] = 255
    return solid, hex_col


def parse_svg_to_polylines(svg_path: Path):
    """Parse cubic Bezier <path d="M ... C ..."> from sol_squiggle.py SVG into dense smooth normalized polylines."""
    txt = svg_path.read_text(encoding="utf-8")
    d_matches = re.findall(r'<path[^>]*\sd="([^"]+)"', txt)
    raw_paths = []

    for d in d_matches:
        tokens = re.findall(r'[MLC]|[-+]?\d*\.?\d+', d)
        pts = []
        i = 0
        cmd = None
        cur = (0.0, 0.0)
        while i < len(tokens):
            t = tokens[i]
            if t in ("M", "L", "C"):
                cmd = t
                i += 1
                continue
            if cmd in ("M", "L"):
                x, y = float(tokens[i]), float(tokens[i + 1])
                i += 2
                cur = (x, y)
                pts.append(cur)
                if cmd == "M":
                    cmd = "L"
            elif cmd == "C":
                x1, y1 = float(tokens[i]), float(tokens[i + 1])
                x2, y2 = float(tokens[i + 2]), float(tokens[i + 3])
                x3, y3 = float(tokens[i + 4]), float(tokens[i + 5])
                i += 6
                x0, y0 = cur
                # Sample cubic Bezier smoothly
                for s in range(1, 6):
                    u = s / 5.0
                    om = 1.0 - u
                    bx = om**3 * x0 + 3 * om**2 * u * x1 + 3 * om * u**2 * x2 + u**3 * x3
                    by = om**3 * y0 + 3 * om**2 * u * y1 + 3 * om * u**2 * y2 + u**3 * y3
                    pts.append((bx, by))
                cur = (x3, y3)
            else:
                i += 1
        if len(pts) >= 2:
            raw_paths.append(pts)

    if not raw_paths:
        return []
    all_x = [p[0] for pl in raw_paths for p in pl]
    all_y = [p[1] for pl in raw_paths for p in pl]
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    scale = max(max_x - min_x, max_y - min_y, 1.0)

    return [
        [[round((px - cx) / scale, 5), round((cy - py) / scale, 5)] for px, py in pl]
        for pl in raw_paths
    ]


def tight_trim_png(src_png: Path, dst_png: Path):
    im = Image.open(src_png).convert("RGBA")
    arr = np.array(im)
    ys, xs = np.where(arr[:, :, 3] > 20)
    if len(xs) > 0:
        pad = 10
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(arr.shape[1], int(xs.max()) + pad + 1)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(arr.shape[0], int(ys.max()) + pad + 1)
        arr = arr[y0:y1, x0:x1]
    Image.fromarray(arr, mode="RGBA").save(dst_png, optimize=True)


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    stems = []
    seen = set()
    for p in manifest["pages"]:
        for key in ("sourceImages", "images"):
            for rel in p.get(key, []):
                if "art" not in rel:
                    continue
                stem = Path(rel).stem
                if stem not in seen:
                    seen.add(stem)
                    stems.append(stem)

    print(f"Rebuilding {len(stems)} artworks via sol_squiggle.py ...", flush=True)
    for stem in stems:
        src = ART_DIR / f"{stem}.png"
        if not src.exists():
            print(f"[SKIP] missing {src}")
            continue
        solid, hex_col = build_limb_preserving_silhouette(src)
        sil_path = SIL_TMP / f"{stem}.png"
        cv2.imwrite(str(sil_path), solid)

        r = subprocess.run([
            "python3", str(SCRIPT), str(sil_path),
            "-o", str(SQUIGGLE_DIR),
            "--method", "scan", "--angle", "0", "--style", "coil",
            "--rows", "30", "--stroke-width", "9.5", "--smoothness", "0.35",
            "--color", hex_col, "--size", "1600"
        ], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[ERR] {stem}: {r.stderr[:200]}")
            continue

        gen_png = SQUIGGLE_DIR / f"{stem}_sol.png"
        gen_svg = SQUIGGLE_DIR / f"{stem}_sol.svg"
        # Save clean tight-trimmed PNG into art_crisp/<stem>.png (used by canvases & archive)
        tight_trim_png(gen_png, CRISP_DIR / f"{stem}.png")
        # Export exact continuous SVG spline directly into splines/<stem>.json (used by Blender 3D statues!)
        polylines = parse_svg_to_polylines(gen_svg)
        (SPLINE_DIR / f"{stem}.json").write_text(
            json.dumps({"color": hex_col, "polylines": polylines}), encoding="utf-8"
        )
        print(f"[SQUIGGLE] {stem} ({hex_col}) -> {len(polylines)} continuous path(s)", flush=True)

    # Clean up temporary silhouette folder
    for f in SIL_TMP.glob("*"):
        f.unlink()
    SIL_TMP.rmdir()
    print(f"Done rebuilding {len(stems)} artworks with sol_squiggle.py!")


if __name__ == "__main__":
    main()
