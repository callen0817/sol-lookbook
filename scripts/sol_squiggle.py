#!/usr/bin/env python3
"""
SŌL Squiggle Generator
======================
Converts logos, cartoons, and silhouettes into steady-hand, uniform-width
continuous zig-zag ("squiggle") vector art in the SŌL style.

Features:
- Ignores backgrounds and soft drop-shadows (supports transparent PNGs and solid backgrounds).
- Automatically extracts the dominant primary foreground color.
- Keeps disconnected parts separate (e.g., Adidas 3 stripes -> 3 separate continuous paths).
- Uses branch-aware scanline graph traversal so each connected shape is drawn as a
  single continuous steady-hand stroke following limbs, ears, and splits.
- Outputs crisp vector SVG and supersampled transparent PNG.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skeleton_fill import skeleton_squiggle  # noqa: E402


Point = Tuple[float, float]


@dataclass
class Span:
    span_id: int
    row: int
    y: float
    x0: float
    x1: float
    neighbors_next: List[int]
    neighbors_prev: List[int]

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)


@dataclass
class ComponentResult:
    points: List[Point]
    color_hex: str
    bbox: Tuple[int, int, int, int]


def rgb_to_hex(rgb: Sequence[float]) -> str:
    r, g, b = (int(max(0, min(255, round(c)))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def load_image_rgba(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGBA")
    return np.array(img, dtype=np.uint8)


def detect_foreground_mask(
    rgba: np.ndarray,
    alpha_thresh: int = 128,
    bg_tol: float = 28.0,
    bg_color: Optional[Tuple[int, int, int]] = None,
    invert: bool = False,
    min_area_ratio: float = 0.002,
    ignore_shadows: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (mask, fg_rgba) where mask is uint8 {0, 255} representing clean foreground
    silhouette pixels, with backgrounds and faint shadows removed.
    """
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.float32)
    alpha = rgba[:, :, 3]

    transparent_frac = np.mean(alpha < 245)

    if transparent_frac > 0.02 and bg_color is None:
        # Image has meaningful transparency; ignore faint drop-shadows
        thresh = max(alpha_thresh, 140) if ignore_shadows else alpha_thresh
        mask = (alpha >= thresh).astype(np.uint8) * 255

        if ignore_shadows:
            # Also exclude semi-dark gray halo/shadow pixels that have partial alpha
            # or very low saturation compared to a strong opaque foreground.
            opaque = alpha >= 220
            if np.any(opaque):
                # Keep pixels that are clearly solid
                mask = (alpha >= 200).astype(np.uint8) * 255
    else:
        # Solid background: sample border pixels (or use explicit bg_color)
        if bg_color is None:
            border = np.concatenate(
                [
                    rgb[0, :, :],
                    rgb[-1, :, :],
                    rgb[:, 0, :],
                    rgb[:, -1, :],
                ],
                axis=0,
            )
            bg_rgb = np.median(border, axis=0)
        else:
            bg_rgb = np.array(bg_color, dtype=np.float32)

        # Compute perceptual distance in CIE Lab space (handles shadows better)
        bgr_u8 = rgba[:, :, [2, 1, 0]]
        lab = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_bgr = np.uint8([[[bg_rgb[2], bg_rgb[1], bg_rgb[0]]]])
        bg_lab = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]

        diff = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

        if ignore_shadows:
            # Shadows on a light background have similar chroma (a, b) to bg and
            # only slightly lower lightness (L). Suppress mild lightness-only drops.
            chroma_diff = np.linalg.norm(lab[:, :, 1:] - bg_lab[None, None, 1:], axis=2)
            l_diff = np.abs(lab[:, :, 0] - bg_lab[0])
            # Consider pixel foreground if chroma differs meaningfully OR L differs strongly
            is_shadow = (chroma_diff < 12.0) & (l_diff < max(bg_tol * 1.45, 38.0))
            # If the whole image is grayscale (like a black logo on white), don't suppress dark ink!
            is_neutral_strong = l_diff > max(bg_tol * 2.2, 65.0)
            fg = (diff > bg_tol) & (~is_shadow | is_neutral_strong)
        else:
            fg = diff > bg_tol

        mask = fg.astype(np.uint8) * 255

    if invert:
        mask = 255 - mask

    # Clean up tiny speckles and smooth jagged threshold boundaries
    k_small = max(3, int(round(min(h, w) * 0.003)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Remove tiny noise components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    total_area = float(h * w)
    min_area = max(30, int(total_area * min_area_ratio))

    clean = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == lbl] = 255

    return clean, rgba


def extract_primary_color(rgba: np.ndarray, mask: np.ndarray, max_samples: int = 8000) -> str:
    """
    Finds the dominant primary color of the foreground mask, ignoring edge
    anti-aliasing and faint shadows.
    """
    if not np.any(mask):
        return "#111111"

    # Erode mask slightly so we sample interior pixels rather than anti-aliased fringes
    k = max(3, int(round(min(mask.shape) * 0.004)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode(mask, kernel)
    sample_mask = eroded if np.count_nonzero(eroded) > 100 else mask

    pixels = rgba[sample_mask > 0][:, :3]
    if len(pixels) == 0:
        return "#111111"

    if len(pixels) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(pixels), size=max_samples, replace=False)
        pixels = pixels[idx]

    pixels_f = pixels.astype(np.float32)

    # Cluster into up to 4 dominant colors
    n_clusters = min(4, len(np.unique(pixels, axis=0)))
    if n_clusters <= 1:
        return rgb_to_hex(np.median(pixels_f, axis=0))

    km = KMeans(n_clusters=n_clusters, n_init=5, random_state=42)
    labels = km.fit_predict(pixels_f)
    centers = km.cluster_centers_
    counts = np.bincount(labels, minlength=n_clusters).astype(np.float32)
    fractions = counts / np.sum(counts)

    # Score each cluster: prefer larger clusters and give a gentle boost to saturated
    # colors so vibrant logos with white text/highlights pick the brand color.
    best_idx = 0
    best_score = -1.0
    for i in range(n_clusters):
        r, g, b = centers[i]
        cmax = max(r, g, b) / 255.0
        cmin = min(r, g, b) / 255.0
        sat = 0.0 if cmax == 0 else (cmax - cmin) / cmax
        # Avoid picking near-white highlights if a substantial darker/colored cluster exists
        is_near_white = (cmin > 230 / 255.0) and (fractions[i] < 0.75)
        penalty = 0.25 if is_near_white else 1.0
        score = fractions[i] * (0.7 + 0.6 * sat) * penalty
        if score > best_score:
            best_score = score
            best_idx = i

    return rgb_to_hex(centers[best_idx])


def rotate_mask(mask: np.ndarray, angle_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rotates a binary mask around its center while expanding canvas to avoid clipping.
    Returns (rotated_mask, forward_matrix, inverse_matrix).
    """
    h, w = mask.shape
    cx, cy = w / 2.0, h / 2.0
    m = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos = abs(m[0, 0])
    sin = abs(m[0, 1])
    new_w = int(math.ceil(h * sin + w * cos))
    new_h = int(math.ceil(h * cos + w * sin))
    m[0, 2] += (new_w / 2.0) - cx
    m[1, 2] += (new_h / 2.0) - cy

    rot = cv2.warpAffine(mask, m, (new_w, new_h), flags=cv2.INTER_NEAREST, borderValue=0)
    m_inv = cv2.invertAffineTransform(m)
    return rot, m, m_inv


def estimate_scan_angle(comp_mask: np.ndarray, mode: str) -> float:
    """
    Returns rotation angle (degrees) to apply to comp_mask so horizontal scanlines
    traverse cleanly across the shape.
    """
    if mode == "0" or mode == "horizontal":
        return 0.0
    if mode == "auto" or mode == "perp":
        ys, xs = np.nonzero(comp_mask)
        if len(xs) < 10:
            return 0.0
        pts = np.stack([xs - xs.mean(), ys - ys.mean()], axis=1).astype(np.float64)
        cov = np.cov(pts, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Major axis eigenvector (largest eigenvalue)
        major = eigvecs[:, 1]
        major_angle = math.degrees(math.atan2(major[1], major[0]))
        ratio = eigvals[1] / max(eigvals[0], 1e-6)
        # Only rotate for strongly elongated components (e.g., swooshes, slanted stripes)
        # Keep upright/squarish characters & logos horizontal like classic SŌL pieces.
        if mode == "perp" or ratio > 3.2:
            # Align major axis vertically (90 deg) so horizontal zig-zags cross perpendicular to it
            return major_angle - 90.0
        return 0.0
    try:
        return float(mode)
    except ValueError:
        return 0.0


def extract_spans(mask: np.ndarray, row_step: float, min_span_px: float = 2.0) -> Tuple[List[List[Span]], List[Span]]:
    """
    Slices a binary mask into horizontal scanline intervals (spans) and builds
    vertical adjacency links between overlapping spans on adjacent rows.
    """
    h, w = mask.shape
    ys_all = np.where(np.any(mask > 0, axis=1))[0]
    if len(ys_all) == 0:
        return [], []

    y_min = float(ys_all[0])
    y_max = float(ys_all[-1])
    height = y_max - y_min
    if height < 1:
        return [], []

    n_rows = max(2, int(round(height / row_step)) + 1)
    y_coords = np.linspace(y_min + min(row_step * 0.25, height * 0.05), y_max - min(row_step * 0.25, height * 0.05), n_rows)

    rows: List[List[Span]] = []
    all_spans: List[Span] = []
    sid = 0

    for r_idx, y_f in enumerate(y_coords):
        y_int = int(max(0, min(h - 1, round(y_f))))
        # Sample a thin horizontal band (max over ±1 px) so thin limbs aren't missed
        y0_b = max(0, y_int - 1)
        y1_b = min(h, y_int + 2)
        row_slice = np.max(mask[y0_b:y1_b, :], axis=0) > 0

        if not np.any(row_slice):
            rows.append([])
            continue

        padded = np.concatenate([[False], row_slice, [False]])
        changes = np.diff(padded.astype(np.int8))
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0] - 1

        row_spans: List[Span] = []
        for s, e in zip(starts, ends):
            if (e - s) < min_span_px and len(starts) > 1:
                continue
            sp = Span(
                span_id=sid,
                row=r_idx,
                y=float(y_f),
                x0=float(s),
                x1=float(e),
                neighbors_next=[],
                neighbors_prev=[],
            )
            row_spans.append(sp)
            all_spans.append(sp)
            sid += 1
        rows.append(row_spans)

    # Connect overlapping spans between adjacent rows (with a small horizontal tolerance
    # proportional to row_step so slanted thin parts stay linked).
    tol = max(2.0, row_step * 0.65)
    for r_idx in range(len(rows) - 1):
        curr_row = rows[r_idx]
        next_row = rows[r_idx + 1]
        for a in curr_row:
            for b in next_row:
                overlap = min(a.x1 + tol, b.x1 + tol) - max(a.x0 - tol, b.x0 - tol)
                if overlap >= 0:
                    a.neighbors_next.append(b.span_id)
                    b.neighbors_prev.append(a.span_id)

    return rows, all_spans


def build_chains(all_spans: List[Span]) -> List[List[int]]:
    """Groups spans into 'limbs': runs of rows where the shape doesn't split or merge."""
    chain_of = {}
    chains: List[List[int]] = []
    for sp in all_spans:  # spans are ordered top-to-bottom
        if sp.span_id in chain_of:
            continue
        # A span starts a new chain unless its single parent links uniquely to it
        chain = [sp.span_id]
        chain_of[sp.span_id] = len(chains)
        cur = sp
        while len(cur.neighbors_next) == 1:
            nxt = all_spans[cur.neighbors_next[0]]
            if len(nxt.neighbors_prev) != 1 or nxt.span_id in chain_of:
                break
            chain.append(nxt.span_id)
            chain_of[nxt.span_id] = len(chains)
            cur = nxt
        chains.append(chain)
    return chains


def geodesic_route(mask: np.ndarray, p0: Point, p1: Point, row_step: float) -> List[Point]:
    """Shortest path from p0 to p1 that stays inside the shape (so connector strokes never
    cut across empty space)."""
    from collections import deque

    h, w = mask.shape
    g = max(1.0, max(h, w) / 320.0)
    small = cv2.resize(mask, (max(1, int(w / g)), max(1, int(h / g))), interpolation=cv2.INTER_AREA) > 40
    sh, sw = small.shape
    ys, xs = np.nonzero(small)
    if len(xs) == 0:
        return [p0, p1]

    def snap(p: Point) -> Tuple[int, int]:
        cx, cy = int(min(sw - 1, max(0, p[0] / g))), int(min(sh - 1, max(0, p[1] / g)))
        if small[cy, cx]:
            return cy, cx
        i = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        return int(ys[i]), int(xs[i])

    s, t = snap(p0), snap(p1)
    prev = np.full((sh, sw), -1, dtype=np.int64)
    prev[s] = s[0] * sw + s[1]
    dq = deque([s])
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while dq:
        cy, cx = dq.popleft()
        if (cy, cx) == t:
            break
        for dy, dx in nbrs:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < sh and 0 <= nx < sw and small[ny, nx] and prev[ny, nx] < 0:
                prev[ny, nx] = cy * sw + cx
                dq.append((ny, nx))
    if prev[t] < 0:
        return [p0, p1]
    cells = []
    cur = t
    while True:
        cells.append((cur[1] * g + g / 2, cur[0] * g + g / 2))
        if cur == s:
            break
        pi = int(prev[cur])
        cur = (pi // sw, pi % sw)
    cells.reverse()
    poly = np.array(cells, dtype=np.float32).reshape(-1, 1, 2)
    simp = cv2.approxPolyDP(poly, max(1.5, row_step * 0.6), False).reshape(-1, 2)
    return [p0] + [(float(x), float(y)) for x, y in simp[1:-1]] + [p1]


def trace_component(mask: np.ndarray, all_spans: List[Span], row_step: float, style: str = "zigzag") -> List[Point]:
    """
    Draws one connected shape as a single continuous stroke:
    - each limb is filled with a zig-zag (or back-and-forth coil)
    - limbs are visited depth-first; moving between non-adjacent limbs follows a route
      inside the silhouette, never jumping across empty space.
    """
    chains = build_chains(all_spans)
    if not chains:
        return []
    chain_of = {sid: ci for ci, ch in enumerate(chains) for sid in ch}

    def ends(ci: int) -> Tuple[Span, Span]:
        return all_spans[chains[ci][0]], all_spans[chains[ci][-1]]

    def adjacent(ci: int) -> List[int]:
        top, bot = ends(ci)
        out = {chain_of[n] for n in top.neighbors_prev} | {chain_of[n] for n in bot.neighbors_next}
        out.discard(ci)
        return list(out)

    # Subtree size helps visit small side-limbs first and finish on the big body
    path: List[Point] = []
    visited = set()
    cur_ci = 0
    cur_pt: Optional[Point] = None

    def draw_chain(ci: int, from_pt: Optional[Point]) -> None:
        top, bot = ends(ci)
        ids = chains[ci]
        if from_pt is not None:
            d_top = min(math.hypot(top.x0 - from_pt[0], top.y - from_pt[1]), math.hypot(top.x1 - from_pt[0], top.y - from_pt[1]))
            d_bot = min(math.hypot(bot.x0 - from_pt[0], bot.y - from_pt[1]), math.hypot(bot.x1 - from_pt[0], bot.y - from_pt[1]))
            if d_bot < d_top:
                ids = ids[::-1]
        first = all_spans[ids[0]]
        side = 0
        if from_pt is not None:
            side = 0 if abs(first.x0 - from_pt[0]) <= abs(first.x1 - from_pt[0]) else 1
        inset = min(row_step * 0.15, 2.0)
        for sid in ids:
            sp = all_spans[sid]
            xl, xr = sp.x0 + inset, max(sp.x0 + inset, sp.x1 - inset)
            if style == "coil":
                a, b = (xl, xr) if side == 0 else (xr, xl)
                path.append((a, sp.y))
                path.append((b, sp.y))
            else:
                path.append((xl if side == 0 else xr, sp.y))
            side = 1 - side

    while True:
        if cur_pt is not None and path:
            # connect from current pen position to the new limb's nearest end
            top, bot = ends(cur_ci)
            cands = [(top.x0, top.y), (top.x1, top.y), (bot.x0, bot.y), (bot.x1, bot.y)]
            target = min(cands, key=lambda p: math.hypot(p[0] - cur_pt[0], p[1] - cur_pt[1]))
            if math.hypot(target[0] - cur_pt[0], target[1] - cur_pt[1]) > row_step * 2.2:
                path.extend(geodesic_route(mask, cur_pt, target, row_step)[1:-1])
        draw_chain(cur_ci, cur_pt)
        visited.add(cur_ci)
        cur_pt = path[-1]

        # Prefer an unvisited limb touching where the pen is now; otherwise nearest frontier limb
        frontier = [c for v in visited for c in adjacent(v) if c not in visited]
        if not frontier:
            remaining = [c for c in range(len(chains)) if c not in visited]
            if not remaining:
                break
            frontier = remaining

        def dist(c: int) -> float:
            t, b = ends(c)
            return min(math.hypot(x - cur_pt[0], y - cur_pt[1]) for x, y in [(t.x0, t.y), (t.x1, t.y), (b.x0, b.y), (b.x1, b.y)])

        cur_ci = min(set(frontier), key=dist)

    return path


def trace_branch_continuous(all_spans: List[Span], start_id: int) -> List[Point]:
    """
    Traces a connected graph of spans into a single continuous zig-zag path using
    branch-aware DFS.

    - Within each linear stretch of spans, alternates left -> right -> left -> right.
    - When splitting into child branches (e.g., legs, arms, ears, or around a hole),
      draws each branch cleanly and backtracks along the edge endpoint before entering
      the next sibling branch so the stroke stays continuous and steady.
    """
    if not all_spans:
        return []

    visited = set()
    path: List[Point] = []
    # Track current horizontal side: 0 = left (x0), 1 = right (x1)
    side = 0

    def add_pt(pt: Point) -> None:
        if not path or math.hypot(pt[0] - path[-1][0], pt[1] - path[-1][1]) > 0.5:
            path.append(pt)

    def draw_span(sp: Span, entry_side: int) -> int:
        # Enter on entry_side, sweep across to opposite side
        p_in = (sp.x0, sp.y) if entry_side == 0 else (sp.x1, sp.y)
        p_out = (sp.x1, sp.y) if entry_side == 0 else (sp.x0, sp.y)
        add_pt(p_in)
        add_pt(p_out)
        return 1 - entry_side

    def choose_best_side(sp: Span, from_pt: Optional[Point]) -> int:
        if from_pt is None:
            return 0
        d_left = math.hypot(sp.x0 - from_pt[0], sp.y - from_pt[1])
        d_right = math.hypot(sp.x1 - from_pt[0], sp.y - from_pt[1])
        return 0 if d_left <= d_right else 1

    def dfs(span_id: int, entry_side: int) -> None:
        nonlocal side
        # Iterative stack to avoid recursion limits on very detailed drawings
        stack: List[Tuple[int, int, Optional[Point]]] = [(span_id, entry_side, None)]
        while stack:
            cur_id, e_side, return_anchor = stack.pop()
            if cur_id == -1:
                # Marker to return smoothly along anchor back to a branch junction
                if return_anchor is not None:
                    add_pt(return_anchor)
                continue
            if cur_id in visited:
                continue
            visited.add(cur_id)
            sp = all_spans[cur_id]

            # If we just jumped back from a finished branch, choose closest entry side
            if path and math.hypot(
                (sp.x0 if e_side == 0 else sp.x1) - path[-1][0],
                sp.y - path[-1][1],
            ) > 1.5 * max(sp.width, 10.0):
                e_side = choose_best_side(sp, path[-1])

            exit_side = draw_span(sp, e_side)
            side = exit_side
            exit_pt = (sp.x0, sp.y) if exit_side == 0 else (sp.x1, sp.y)

            # Gather unvisited neighbors (prefer continuing in the same vertical direction first)
            unvisited_down = [nid for nid in sp.neighbors_next if nid not in visited]
            unvisited_up = [nid for nid in sp.neighbors_prev if nid not in visited]
            neighbors = unvisited_down + unvisited_up

            if not neighbors:
                continue

            # Sort neighbors so the closest to our current exit_pt is visited first
            neighbors.sort(
                key=lambda nid: min(
                    math.hypot(all_spans[nid].x0 - exit_pt[0], all_spans[nid].y - exit_pt[1]),
                    math.hypot(all_spans[nid].x1 - exit_pt[0], all_spans[nid].y - exit_pt[1]),
                )
            )

            # Push in reverse so closest neighbor is popped next.
            # For extra sibling branches, insert a soft return anchor to the junction edge.
            for idx in range(len(neighbors) - 1, -1, -1):
                nid = neighbors[idx]
                nsp = all_spans[nid]
                # Determine side closest to exit_pt
                if idx == 0:
                    next_entry = 0 if abs(nsp.x0 - exit_pt[0]) <= abs(nsp.x1 - exit_pt[0]) else 1
                    stack.append((nid, next_entry, None))
                else:
                    # Insert return to junction edge before branching to sibling
                    anchor_x = sp.x0 if abs(nsp.x0 - sp.x0) < abs(nsp.x1 - sp.x1) else sp.x1
                    next_entry = 0 if abs(nsp.x0 - anchor_x) <= abs(nsp.x1 - anchor_x) else 1
                    stack.append((nid, next_entry, None))
                    stack.append((-1, 0, (anchor_x, sp.y)))

    dfs(start_id, 0)

    # In rare cases where a tiny sub-cluster in the same component wasn't reached
    # due to horizontal step gap, connect it cleanly from its nearest point.
    while len(visited) < len(all_spans):
        remaining = [s for s in all_spans if s.span_id not in visited]
        last_pt = path[-1]
        best_sp = min(
            remaining,
            key=lambda s: min(
                math.hypot(s.x0 - last_pt[0], s.y - last_pt[1]),
                math.hypot(s.x1 - last_pt[0], s.y - last_pt[1]),
            ),
        )
        e_side = choose_best_side(best_sp, last_pt)
        dfs(best_sp.span_id, e_side)

    return path


def apply_transform(points: List[Point], mat: np.ndarray) -> List[Point]:
    if not points:
        return []
    arr = np.array(points, dtype=np.float64)
    ones = np.ones((len(arr), 1), dtype=np.float64)
    hom = np.hstack([arr, ones])
    out = hom @ mat.T
    return [(float(p[0]), float(p[1])) for p in out]


def generate_component_squiggles(
    mask: np.ndarray,
    color_hex: str,
    rows: int = 30,
    angle_mode: str = "auto",
    min_area_ratio: float = 0.002,
    global_row_step: Optional[float] = None,
    style: str = "zigzag",
    method: str = "auto",
) -> List[ComponentResult]:
    """
    Splits the foreground mask into disconnected components and generates one
    continuous zig-zag path per component.
    """
    h, w = mask.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    total_area = float(h * w)
    min_area = max(30, int(total_area * min_area_ratio))

    # Compute a consistent row step based on overall foreground height so multiple
    # disconnected parts (like Adidas 3 stripes or person + dog) share the exact same
    # visual squiggle density!
    ys_all = np.where(np.any(mask > 0, axis=1))[0]
    if len(ys_all) == 0:
        return []
    overall_h = max(1, int(ys_all[-1] - ys_all[0]))
    overall_w = max(1, int(np.where(np.any(mask > 0, axis=0))[0][-1] - np.where(np.any(mask > 0, axis=0))[0][0]))
    row_step = global_row_step if global_row_step is not None else max(4.0, max(overall_h, overall_w) / float(rows))

    results: List[ComponentResult] = []

    # Sort components left-to-right, top-to-bottom for deterministic output order
    comps = []
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x = stats[lbl, cv2.CC_STAT_LEFT]
        y = stats[lbl, cv2.CC_STAT_TOP]
        cw = stats[lbl, cv2.CC_STAT_WIDTH]
        ch = stats[lbl, cv2.CC_STAT_HEIGHT]
        comps.append((x, y, cw, ch, lbl))
    comps.sort(key=lambda c: (c[0], c[1]))

    for x, y, cw, ch, lbl in comps:
        comp_mask = np.zeros_like(mask)
        comp_mask[labels == lbl] = 255

        angle = estimate_scan_angle(comp_mask, angle_mode)
        pts = None
        if method != "scan":
            _, hspans = extract_spans(comp_mask, row_step=row_step)
            branching = len(build_chains(hspans)) > 1
            if method == "skeleton" or branching:
                try:
                    # small separate parts get a slightly denser zig-zag so they stay readable
                    comp_step = max(3.0, min(row_step, max(cw, ch) / 16.0))
                    pts = skeleton_squiggle(comp_mask, comp_step)
                except Exception:
                    pts = None
        if pts is not None:
            pass
        elif abs(angle) > 0.5:
            rot_mask, _, m_inv = rotate_mask(comp_mask, angle)
            _, spans = extract_spans(rot_mask, row_step=row_step)
            if not spans:
                continue
            pts_rot = trace_component(rot_mask, spans, row_step, style)
            pts = apply_transform(pts_rot, m_inv)
        else:
            _, spans = extract_spans(comp_mask, row_step=row_step)
            if not spans:
                continue
            pts = trace_component(comp_mask, spans, row_step, style)

        if len(pts) >= 2:
            results.append(ComponentResult(points=pts, color_hex=color_hex, bbox=(x, y, cw, ch)))

    return results


def points_to_smooth_svg_path(points: List[Point], smoothness: float = 0.35) -> str:
    """
    Converts a polyline to a smooth steady-hand SVG path using quadratic/cubic
    Catmull-Rom Bézier curves with rounded turns.
    """
    n = len(points)
    if n == 0:
        return ""
    if n == 1:
        x, y = points[0]
        return f"M {x:.2f} {y:.2f}"
    if n == 2 or smoothness <= 0.0:
        parts = [f"M {points[0][0]:.2f} {points[0][1]:.2f}"]
        for x, y in points[1:]:
            parts.append(f"L {x:.2f} {y:.2f}")
        return " ".join(parts)

    # Catmull-Rom to cubic Bézier conversion
    s = max(0.0, min(1.0, smoothness))
    factor = s / 2.0

    parts = [f"M {points[0][0]:.2f} {points[0][1]:.2f}"]
    for i in range(n - 1):
        p0 = points[i - 1] if i > 0 else points[i]
        p1 = points[i]
        p2 = points[i + 1]
        p3 = points[i + 2] if i + 2 < n else points[i + 1]

        # Clamp handle length relative to segment length to avoid looping overshoot
        seg_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        c1x = p1[0] + (p2[0] - p0[0]) * factor
        c1y = p1[1] + (p2[1] - p0[1]) * factor
        c2x = p2[0] - (p3[0] - p1[0]) * factor
        c2y = p2[1] - (p3[1] - p1[1]) * factor

        max_h = seg_len * 0.45
        d1 = math.hypot(c1x - p1[0], c1y - p1[1])
        if d1 > max_h and d1 > 1e-6:
            scale = max_h / d1
            c1x = p1[0] + (c1x - p1[0]) * scale
            c1y = p1[1] + (c1y - p1[1]) * scale

        d2 = math.hypot(c2x - p2[0], c2y - p2[1])
        if d2 > max_h and d2 > 1e-6:
            scale = max_h / d2
            c2x = p2[0] + (c2x - p2[0]) * scale
            c2y = p2[1] + (c2y - p2[1]) * scale

        parts.append(f"C {c1x:.2f} {c1y:.2f} {c2x:.2f} {c2y:.2f} {p2[0]:.2f} {p2[1]:.2f}")

    return " ".join(parts)


def sample_smooth_polyline(points: List[Point], smoothness: float = 0.35, samples_per_seg: int = 12) -> List[Point]:
    """
    Samples the same cubic Bézier curve used for SVG so PNG output matches SVG identically.
    """
    n = len(points)
    if n < 3 or smoothness <= 0.0:
        return points

    s = max(0.0, min(1.0, smoothness))
    factor = s / 2.0
    out: List[Point] = [points[0]]

    for i in range(n - 1):
        p0 = points[i - 1] if i > 0 else points[i]
        p1 = points[i]
        p2 = points[i + 1]
        p3 = points[i + 2] if i + 2 < n else points[i + 1]

        seg_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        c1x = p1[0] + (p2[0] - p0[0]) * factor
        c1y = p1[1] + (p2[1] - p0[1]) * factor
        c2x = p2[0] - (p3[0] - p1[0]) * factor
        c2y = p2[1] - (p3[1] - p1[1]) * factor

        max_h = seg_len * 0.45
        d1 = math.hypot(c1x - p1[0], c1y - p1[1])
        if d1 > max_h and d1 > 1e-6:
            scale = max_h / d1
            c1x = p1[0] + (c1x - p1[0]) * scale
            c1y = p1[1] + (c1y - p1[1]) * scale

        d2 = math.hypot(c2x - p2[0], c2y - p2[1])
        if d2 > max_h and d2 > 1e-6:
            scale = max_h / d2
            c2x = p2[0] + (c2x - p2[0]) * scale
            c2y = p2[1] + (c2y - p2[1]) * scale

        for k in range(1, samples_per_seg + 1):
            t = k / float(samples_per_seg)
            mt = 1.0 - t
            x = mt**3 * p1[0] + 3 * mt**2 * t * c1x + 3 * mt * t**2 * c2x + t**3 * p2[0]
            y = mt**3 * p1[1] + 3 * mt**2 * t * c1y + 3 * mt * t**2 * c2y + t**3 * p2[1]
            out.append((x, y))

    return out


def compute_normalization(
    components: List[ComponentResult],
    canvas_size: int,
    padding_ratio: float = 0.10,
) -> Tuple[float, float, float]:
    """
    Computes uniform (scale, offset_x, offset_y) to center all components cleanly
    inside a square canvas_size x canvas_size frame with padding.
    """
    xs = [p[0] for c in components for p in c.points]
    ys = [p[1] for c in components for p in c.points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    w = max(1.0, max_x - min_x)
    h = max(1.0, max_y - min_y)
    usable = canvas_size * (1.0 - 2.0 * padding_ratio)
    scale = usable / max(w, h)

    off_x = (canvas_size - w * scale) / 2.0 - min_x * scale
    off_y = (canvas_size - h * scale) / 2.0 - min_y * scale
    return scale, off_x, off_y


def write_svg(
    components: List[ComponentResult],
    out_path: Path,
    canvas_size: int = 1000,
    stroke_width: Optional[float] = None,
    smoothness: float = 0.35,
    padding_ratio: float = 0.10,
    bg_hex: Optional[str] = None,
) -> None:
    if not components:
        raise ValueError("No foreground components found to render.")

    scale, ox, oy = compute_normalization(components, canvas_size, padding_ratio)
    sw = stroke_width if stroke_width is not None else round(canvas_size * 0.0085, 2)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {canvas_size} {canvas_size}" width="{canvas_size}" height="{canvas_size}">',
    ]
    if bg_hex:
        lines.append(f'  <rect width="{canvas_size}" height="{canvas_size}" fill="{bg_hex}"/>')

    for idx, comp in enumerate(components):
        pts = [(x * scale + ox, y * scale + oy) for x, y in comp.points]
        d = points_to_smooth_svg_path(pts, smoothness=smoothness)
        lines.append(
            f'  <path id="part-{idx + 1}" d="{d}" fill="none" stroke="{comp.color_hex}" '
            f'stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"/>'
        )
    lines.append("</svg>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_png(
    components: List[ComponentResult],
    out_path: Path,
    canvas_size: int = 2048,
    stroke_width: Optional[float] = None,
    smoothness: float = 0.35,
    padding_ratio: float = 0.10,
    bg_hex: Optional[str] = None,
    supersample: int = 2,
) -> None:
    if not components:
        raise ValueError("No foreground components found to render.")

    ss = max(1, min(4, supersample))
    hi = canvas_size * ss
    scale, ox, oy = compute_normalization(components, hi, padding_ratio)
    sw = (stroke_width * (hi / 1000.0)) if stroke_width is not None else (hi * 0.0085)
    sw_i = max(1, int(round(sw)))

    if bg_hex:
        hx = bg_hex.lstrip("#")
        bg_rgba = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), 255)
    else:
        bg_rgba = (0, 0, 0, 0)

    canvas = Image.new("RGBA", (hi, hi), bg_rgba)
    draw = ImageDraw.Draw(canvas)

    radius = sw / 2.0
    for comp in components:
        hx = comp.color_hex.lstrip("#")
        col = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), 255)
        raw_pts = [(x * scale + ox, y * scale + oy) for x, y in comp.points]
        smooth_pts = sample_smooth_polyline(raw_pts, smoothness=smoothness, samples_per_seg=10)

        if len(smooth_pts) >= 2:
            draw.line(smooth_pts, fill=col, width=sw_i, joint="curve")
        # Crisp rounded joints & end caps
        for x, y in smooth_pts:
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=col)

    out_img = canvas.resize((canvas_size, canvas_size), Image.LANCZOS) if ss > 1 else canvas
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_path, "PNG")


def process_image(
    input_path: Path,
    out_dir: Path,
    rows: int = 30,
    angle_mode: str = "auto",
    stroke_width: Optional[float] = None,
    smoothness: float = 0.35,
    color_override: Optional[str] = None,
    size: int = 2048,
    padding: float = 0.10,
    bg_tol: float = 28.0,
    alpha_thresh: int = 128,
    invert: bool = False,
    min_area_ratio: float = 0.002,
    ignore_shadows: bool = True,
    bg_hex: Optional[str] = None,
    save_svg: bool = True,
    save_png: bool = True,
    style: str = "zigzag",
    method: str = "auto",
) -> Tuple[Path, Path, int, str]:
    rgba = load_image_rgba(input_path)
    # Downscale giant source images internally for fast, clean geometry extraction
    max_dim = 1200
    h, w, _ = rgba.shape
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        rgba = np.array(Image.fromarray(rgba).resize((new_w, new_h), Image.LANCZOS), dtype=np.uint8)

    mask, rgba_work = detect_foreground_mask(
        rgba,
        alpha_thresh=alpha_thresh,
        bg_tol=bg_tol,
        invert=invert,
        min_area_ratio=min_area_ratio,
        ignore_shadows=ignore_shadows,
    )

    color_hex = color_override if color_override else extract_primary_color(rgba_work, mask)
    if not color_hex.startswith("#"):
        color_hex = f"#{color_hex}"

    components = generate_component_squiggles(
        mask=mask,
        color_hex=color_hex,
        rows=rows,
        angle_mode=angle_mode,
        min_area_ratio=min_area_ratio,
        style=style,
        method=method,
    )

    if not components:
        raise RuntimeError(f"Could not extract any foreground shapes from {input_path.name}")

    stem = input_path.stem
    svg_path = out_dir / f"{stem}_sol.svg"
    png_path = out_dir / f"{stem}_sol.png"

    if save_svg:
        write_svg(
            components,
            svg_path,
            canvas_size=1000,
            stroke_width=stroke_width,
            smoothness=smoothness,
            padding_ratio=padding,
            bg_hex=bg_hex,
        )
    if save_png:
        write_png(
            components,
            png_path,
            canvas_size=size,
            stroke_width=stroke_width,
            smoothness=smoothness,
            padding_ratio=padding,
            bg_hex=bg_hex,
            supersample=2,
        )

    return svg_path, png_path, len(components), color_hex


def collect_inputs(path: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() in exts])
    raise FileNotFoundError(f"Input path not found: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert logos, cartoons, and silhouettes into SŌL-style continuous squiggle art."
    )
    parser.add_argument("input", type=Path, help="Input image file or folder of images.")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("output"), help="Output directory (default: ./output)."
    )
    parser.add_argument(
        "--rows", type=int, default=30, help="Approximate number of zig-zag rows across the shape (default: 30)."
    )
    parser.add_argument(
        "--angle",
        type=str,
        default="auto",
        help="Scanline angle: 'auto' (rotate strongly elongated shapes), '0' (horizontal), 'perp', or degrees.",
    )
    parser.add_argument(
        "--stroke-width",
        type=float,
        default=None,
        help="Stroke width in 1000-unit SVG coordinates (default: 8.5).",
    )
    parser.add_argument(
        "--smoothness",
        type=float,
        default=0.35,
        help="Steady-hand curve smoothness 0.0 (sharp) to 1.0 (very rounded) (default: 0.35).",
    )
    parser.add_argument(
        "--color",
        type=str,
        default=None,
        help="Override primary color hex (e.g. '#111111' or '#e63946'). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--size", type=int, default=2048, help="Output PNG pixel dimension (square, default: 2048)."
    )
    parser.add_argument(
        "--padding", type=float, default=0.10, help="Canvas padding fraction (default: 0.10)."
    )
    parser.add_argument(
        "--bg-tol", type=float, default=28.0, help="Background color removal tolerance in Lab space (default: 28)."
    )
    parser.add_argument(
        "--min-area", type=float, default=0.002, help="Ignore speckles smaller than this fraction of image area."
    )
    parser.add_argument("--invert", action="store_true", help="Invert foreground/background mask.")
    parser.add_argument("--keep-shadows", action="store_true", help="Disable shadow suppression.")
    parser.add_argument("--bg", type=str, default=None, help="Optional solid background hex (default: transparent).")
    parser.add_argument(
        "--style", choices=["zigzag", "coil"], default="zigzag",
        help="zigzag = sharp sawtooth strokes (default); coil = back-and-forth horizontal loops.",
    )
    parser.add_argument(
        "--method", choices=["auto", "scan", "skeleton"], default="auto",
        help="auto = rows for simple shapes, limb-following for branching shapes; scan/skeleton to force one.",
    )
    parser.add_argument("--svg-only", action="store_true", help="Write SVG only.")
    parser.add_argument("--png-only", action="store_true", help="Write PNG only.")
    args = parser.parse_args()

    inputs = collect_inputs(args.input)
    if not inputs:
        print(f"No supported images found in {args.input}", file=sys.stderr)
        sys.exit(1)

    for inp in inputs:
        try:
            svg_p, png_p, n_parts, col = process_image(
                input_path=inp,
                out_dir=args.output,
                rows=args.rows,
                angle_mode=args.angle,
                stroke_width=args.stroke_width,
                smoothness=args.smoothness,
                color_override=args.color,
                size=args.size,
                padding=args.padding,
                bg_tol=args.bg_tol,
                invert=args.invert,
                min_area_ratio=args.min_area,
                ignore_shadows=not args.keep_shadows,
                bg_hex=args.bg,
                save_svg=not args.png_only,
                save_png=not args.svg_only,
                style=args.style,
                method=args.method,
            )
            print(f"[OK] {inp.name} -> {n_parts} separate stroke(s), primary color {col}")
            if not args.png_only:
                print(f"     SVG: {svg_p}")
            if not args.svg_only:
                print(f"     PNG: {png_p}")
        except Exception as exc:
            print(f"[ERR] {inp.name}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
