#!/usr/bin/env python3
"""
Phase 2 Step 1 — Crisp Print-Grade Linework Enhancer & 3D Spline Extractor
==========================================================================
Takes the curated sōl one-line artworks, removes the tiny corner watermark stamp,
reconstructs razor-sharp supersampled 2048x2048 vector-clean PNGs (preserving
100% of the silhouette fidelity and multi-color ink), and exports smoothed
centerline polylines (.json) for Blender 3D tubular sculpture generation.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "lookbook-manifest.json"
CRISP_DIR = ROOT / "assets" / "art_crisp"
SPLINE_DIR = ROOT / "assets" / "splines"
CRISP_DIR.mkdir(parents=True, exist_ok=True)
SPLINE_DIR.mkdir(parents=True, exist_ok=True)


def extract_polylines(binary_mask: np.ndarray, min_len: int = 8):
    """Extract ordered, smoothed 2D polylines (normalized to [-0.5, 0.5]) from a binary stroke mask."""
    skel = skeletonize(binary_mask > 0).astype(np.uint8)
    h, w = skel.shape
    ys, xs = np.where(skel > 0)
    if len(xs) == 0:
        return []

    # Build adjacency from 8-connected skeleton pixels
    pts_set = set(zip(xs.tolist(), ys.tolist()))
    adj = {p: [] for p in pts_set}
    for x, y in pts_set:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nb = (x + dx, y + dy)
                if nb in pts_set:
                    adj[(x, y)].append(nb)

    visited_edges = set()
    raw_paths = []

    def edge_key(a, b):
        return (a, b) if a < b else (b, a)

    # Start from endpoints (deg == 1) and junctions (deg != 2) first
    starts = [p for p, nbs in adj.items() if len(nbs) != 2] + [p for p, nbs in adj.items() if len(nbs) == 2]
    for start in starts:
        for nb in adj[start]:
            ek = edge_key(start, nb)
            if ek in visited_edges:
                continue
            path = [start, nb]
            visited_edges.add(ek)
            cur = nb
            prev = start
            while True:
                nexts = [n for n in adj[cur] if n != prev and edge_key(cur, n) not in visited_edges]
                if not nexts:
                    break
                # Pick smoothest continuation
                if len(nexts) > 1:
                    vx, vy = cur[0] - prev[0], cur[1] - prev[1]
                    nexts.sort(key=lambda n: -((n[0] - cur[0]) * vx + (n[1] - cur[1]) * vy))
                nxt = nexts[0]
                visited_edges.add(edge_key(cur, nxt))
                path.append(nxt)
                prev, cur = cur, nxt
            if len(path) >= min_len:
                raw_paths.append(path)

    # Normalize to bounding box centered at (0, 0), height = 1.0, y-up
    all_x = [p[0] for path in raw_paths for p in path]
    all_y = [p[1] for path in raw_paths for p in path]
    if not all_x:
        return []
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    scale = max(max_x - min_x, max_y - min_y, 1.0)

    out_paths = []
    for path in raw_paths:
        # Subsample every 3 pixels + light moving average for silky curves
        arr = np.array(path, dtype=np.float32)
        if len(arr) > 5:
            kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
            for _ in range(2):
                arr[1:-1, 0] = np.convolve(arr[:, 0], kernel, mode="valid")
                arr[1:-1, 1] = np.convolve(arr[:, 1], kernel, mode="valid")
        step = max(1, len(arr) // 180)
        pts = arr[::step]
        if not np.array_equal(pts[-1], arr[-1]):
            pts = np.vstack([pts, arr[-1]])
        norm = [
            [round(float((px - cx) / scale), 5), round(float((cy - py) / scale), 5)]
            for px, py in pts
        ]
        out_paths.append(norm)
    return out_paths


def crisp_artwork(src_path: Path, out_png: Path, out_spline: Path, target_size: int = 1600):
    img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Could not read {src_path}")

    h, w = img.shape[:2]
    if img.shape[2] == 4:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3].copy()
    else:
        bgr = img
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        alpha = np.clip((250 - gray) * 4, 0, 255).astype(np.uint8)

    # Cleanly remove bottom-right sol_tag.png logo stamp (generous corner mask)
    alpha[int(h * 0.85):, int(w * 0.82):] = 0

    # Upscale using bicubic, then apply smooth edge curve on alpha for razor-crisp vector-like ink
    big_bgr = cv2.resize(bgr, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
    big_alpha = cv2.resize(alpha, (target_size, target_size), interpolation=cv2.INTER_CUBIC)

    smooth_a = cv2.GaussianBlur(big_alpha.astype(np.float32) / 255.0, (0, 0), 1.3)
    crisp_a = np.clip((smooth_a - 0.28) / 0.26, 0.0, 1.0)
    crisp_a = crisp_a * crisp_a * (3.0 - 2.0 * crisp_a)

    ink_bgr = np.clip(big_bgr.astype(np.float32) * 0.94, 0, 255).astype(np.uint8)
    rgba = np.zeros((target_size, target_size, 4), dtype=np.uint8)
    rgba[:, :, :3] = ink_bgr[:, :, ::-1]  # BGR -> RGB
    rgba[:, :, 3] = (crisp_a * 255.0).astype(np.uint8)

    # Tight-trim to exact artwork bounding box (+ tiny 8px anti-alias pad) so bottom-justification is millimeter-exact
    ys, xs = np.where(rgba[:, :, 3] > 20)
    if len(xs) > 0:
        pad = 8
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(target_size, int(xs.max()) + pad + 1)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(target_size, int(ys.max()) + pad + 1)
        rgba = rgba[y0:y1, x0:x1]

    Image.fromarray(rgba, mode="RGBA").save(out_png, optimize=True)

    # Extract 3D-ready splines from 500px cleaned mask
    mask_small = (alpha > 55).astype(np.uint8)
    # Extract dominant ink color for Blender shader default
    fg = bgr[alpha > 90]
    if len(fg) > 20:
        hsv = cv2.cvtColor(fg.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        sat = hsv[:, 1] > 45
        med_bgr = np.median(fg[sat], axis=0) if sat.sum() > 30 else np.median(fg, axis=0)
        dom_rgb = [round(float(med_bgr[2]) / 255.0, 3), round(float(med_bgr[1]) / 255.0, 3), round(float(med_bgr[0]) / 255.0, 3)]
    else:
        dom_rgb = [0.08, 0.08, 0.08]

    polylines = extract_polylines(mask_small)
    out_spline.write_text(json.dumps({"dominant_rgb": dom_rgb, "polylines": polylines}), encoding="utf-8")


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    seen = set()
    for p in manifest["pages"]:
        for img_rel in p.get("images", []):
            if img_rel in seen:
                continue
            seen.add(img_rel)
            src = ROOT / img_rel
            stem = src.stem
            out_png = CRISP_DIR / f"{stem}.png"
            out_spline = SPLINE_DIR / f"{stem}.json"
            crisp_artwork(src, out_png, out_spline)
            print(f"[CRISP] {stem}.png")
    print(f"Done: {len(seen)} artworks crisped and spline-extracted.")


if __name__ == "__main__":
    main()
