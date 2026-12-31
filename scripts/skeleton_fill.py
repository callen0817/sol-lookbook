"""
Skeleton-based continuous squiggle fill for branching shapes (characters, stars, letters).

Idea: find the shape's centre-line (skeleton), then walk it depth-first. Along each limb the
pen zig-zags perpendicular to the limb, touching both edges of the silhouette. When a limb is
finished the pen returns along the limb's edge (like a hand tracing back), so the whole
connected shape stays one continuous stroke that never crosses empty space.
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]


# ----------------------------------------------------------------------------- skeleton
def zhang_suen_thin(mask: np.ndarray) -> np.ndarray:
    img = (mask > 0).astype(np.uint8)
    img = np.pad(img, 1)
    while True:
        changed = False
        for step in (0, 1):
            P2 = img[:-2, 1:-1]; P3 = img[:-2, 2:]; P4 = img[1:-1, 2:]; P5 = img[2:, 2:]
            P6 = img[2:, 1:-1]; P7 = img[2:, :-2]; P8 = img[1:-1, :-2]; P9 = img[:-2, :-2]
            C = img[1:-1, 1:-1]
            seq = [P2, P3, P4, P5, P6, P7, P8, P9, P2]
            B = sum(s.astype(np.int16) for s in seq[:-1])
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.int16) for i in range(8))
            if step == 0:
                c1 = (P2 * P4 * P6) == 0
                c2 = (P4 * P6 * P8) == 0
            else:
                c1 = (P2 * P4 * P8) == 0
                c2 = (P2 * P6 * P8) == 0
            rem = (C == 1) & (B >= 2) & (B <= 6) & (A == 1) & c1 & c2
            if np.any(rem):
                changed = True
                img[1:-1, 1:-1][rem] = 0
        if not changed:
            break
    return img[1:-1, 1:-1]


NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class Graph:
    def __init__(self) -> None:
        self.nodes: Dict[int, np.ndarray] = {}           # id -> (x, y)
        self.edges: Dict[int, Tuple[int, int, np.ndarray]] = {}  # id -> (u, v, polyline Nx2 from u to v)
        self._nid = 0
        self._eid = 0

    def add_node(self, p) -> int:
        self.nodes[self._nid] = np.asarray(p, dtype=np.float64)
        self._nid += 1
        return self._nid - 1

    def add_edge(self, u: int, v: int, poly: np.ndarray) -> int:
        self.edges[self._eid] = (u, v, poly)
        self._eid += 1
        return self._eid - 1

    def incident(self, n: int) -> List[int]:
        return [e for e, (u, v, _) in self.edges.items() if u == n or v == n]

    def degree(self, n: int) -> int:
        return sum((u == n) + (v == n) for u, v, _ in self.edges.values())


def poly_len(p: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) > 1 else 0.0


def skeleton_graph(skel: np.ndarray) -> Graph:
    h, w = skel.shape
    ys, xs = np.nonzero(skel)
    on = set(zip(ys.tolist(), xs.tolist()))

    def nbrs(p):
        y, x = p
        return [(y + dy, x + dx) for dy, dx in NB8 if (y + dy, x + dx) in on]

    deg = {p: len(nbrs(p)) for p in on}
    node_px = {p for p in on if deg[p] != 2}

    g = Graph()
    cluster: Dict[Tuple[int, int], int] = {}
    for p in node_px:
        if p in cluster:
            continue
        stack, members = [p], []
        cluster[p] = -1
        while stack:
            q = stack.pop()
            members.append(q)
            for r in nbrs(q):
                if r in node_px and r not in cluster:
                    cluster[r] = -1
                    stack.append(r)
        arr = np.array(members, dtype=np.float64)
        nid = g.add_node((arr[:, 1].mean(), arr[:, 0].mean()))
        for q in members:
            cluster[q] = nid

    visited = set()
    for p in node_px:
        for q in nbrs(p):
            if q in node_px or q in visited:
                continue
            path = [p, q]
            visited.add(q)
            prev, cur = p, q
            end = None
            while True:
                nxt = [r for r in nbrs(cur) if r != prev and r not in visited and r not in path[-3:]]
                hit = [r for r in nbrs(cur) if r in node_px and r != p] or ([r for r in nbrs(cur) if r in node_px] if len(path) > 3 else [])
                if hit:
                    end = hit[0]
                    path.append(end)
                    break
                nxt = [r for r in nxt if r not in node_px]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                visited.add(cur)
                path.append(cur)
            u = cluster[p]
            v = cluster[end] if end is not None else g.add_node((cur[1], cur[0]))
            poly = np.array([(x, y) for y, x in path], dtype=np.float64)
            poly[0] = g.nodes[u]
            poly[-1] = g.nodes[v]
            g.add_edge(u, v, poly)

    # pure loops with no junctions (e.g. a ring)
    rest = [p for p in on if p not in node_px and p not in visited]
    if rest and not g.edges:
        start = rest[0]
        path = [start]
        visited.add(start)
        cur = start
        while True:
            nxt = [r for r in nbrs(cur) if r not in visited]
            if not nxt:
                break
            cur = nxt[0]
            visited.add(cur)
            path.append(cur)
        n0 = g.add_node((start[1], start[0]))
        poly = np.array([(x, y) for y, x in path] + [(start[1], start[0])], dtype=np.float64)
        g.add_edge(n0, n0, poly)
    return g


def merge_degree2(g: Graph) -> None:
    changed = True
    while changed:
        changed = False
        for n in list(g.nodes):
            inc = g.incident(n)
            if len(inc) != 2 or inc[0] == inc[1]:
                continue
            e1, e2 = inc
            u1, v1, p1 = g.edges[e1]
            u2, v2, p2 = g.edges[e2]
            if u1 == v1 or u2 == v2:
                continue
            a = p1 if v1 == n else p1[::-1]
            b = p2 if u2 == n else p2[::-1]
            s = u1 if v1 == n else v1
            t = v2 if u2 == n else u2
            if s == n or t == n:
                continue
            del g.edges[e1], g.edges[e2]
            del g.nodes[n]
            g.add_edge(s, t, np.vstack([a, b[1:]]))
            changed = True
            break


def prune(g: Graph, dt: np.ndarray, factor: float = 1.35, min_len: float = 4.0) -> None:
    def r_at(p):
        x, y = int(round(p[0])), int(round(p[1]))
        y = min(max(y, 0), dt.shape[0] - 1); x = min(max(x, 0), dt.shape[1] - 1)
        return float(dt[y, x])

    # drop tiny self-loops (thinning artifacts around junction pixels); keep real holes
    for e, (u, v, p) in list(g.edges.items()):
        if u == v and len(g.edges) > 1:
            area = abs(cv2.contourArea(p.astype(np.float32).reshape(-1, 1, 2)))
            if area < max(40.0, 2.0 * r_at(g.nodes[u]) ** 2):
                del g.edges[e]
    # drop duplicate short parallel edges
    seen = {}
    for e, (u, v, p) in sorted(g.edges.items(), key=lambda kv: poly_len(kv[1][2])):
        key = (min(u, v), max(u, v))
        if u != v and key in seen and poly_len(p) < 3 * r_at(g.nodes[u]) + 6:
            del g.edges[e]
        else:
            seen.setdefault(key, e)
    for n in [n for n in g.nodes if g.degree(n) == 0 and len(g.nodes) > 1]:
        del g.nodes[n]
    merge_degree2(g)

    # contract short junction-to-junction edges (collapses star-centre rings and torso clutter)
    for _ in range(200):
        changed = False
        for e, (u, v, p) in sorted(g.edges.items(), key=lambda kv: poly_len(kv[1][2])):
            if u == v or g.degree(u) < 2 or g.degree(v) < 2:
                continue
            thr = max(3.0, 0.9 * min(r_at(g.nodes[u]), r_at(g.nodes[v])))
            if poly_len(p) >= thr:
                continue
            # pick the node with the bigger radius as the survivor
            keep, gone = (u, v) if r_at(g.nodes[u]) >= r_at(g.nodes[v]) else (v, u)
            del g.edges[e]
            for e2, (a, b, q) in list(g.edges.items()):
                if a == gone or b == gone:
                    q = q.copy()
                    a2 = keep if a == gone else a
                    b2 = keep if b == gone else b
                    if a == gone: q[0] = g.nodes[keep]
                    if b == gone: q[-1] = g.nodes[keep]
                    if a2 == b2 and abs(cv2.contourArea(q.astype(np.float32).reshape(-1, 1, 2))) < 4 * r_at(g.nodes[keep]) ** 2:
                        del g.edges[e2]
                    else:
                        g.edges[e2] = (a2, b2, q)
            del g.nodes[gone]
            changed = True
            break
        if not changed:
            break
    for n in [n for n in g.nodes if g.degree(n) == 0 and len(g.nodes) > 1]:
        del g.nodes[n]
    merge_degree2(g)

    for _ in range(30):
        changed = False
        leaves = []
        for e, (u, v, p) in g.edges.items():
            if u == v:
                continue
            du, dv = g.degree(u), g.degree(v)
            if (du == 1) != (dv == 1):
                junction = v if du == 1 else u
                L = poly_len(p)
                if L < max(min_len, factor * r_at(g.nodes[junction])):
                    leaves.append((L, e))
        if leaves and len(g.edges) > 1:
            leaves.sort()
            _, e = leaves[0]
            u, v, _ = g.edges[e]
            leaf = u if g.degree(u) == 1 else v
            del g.edges[e]
            del g.nodes[leaf]
            merge_degree2(g)
            changed = True
        if not changed:
            break
    merge_degree2(g)


def smooth_resample(p: np.ndarray, step: float = 1.0, win: int = 7) -> np.ndarray:
    if len(p) < 3:
        return p
    q = p.copy()
    k = min(win, len(p) // 2 * 2 - 1)
    if k >= 3:
        pad = k // 2
        ext = np.vstack([np.repeat(p[:1], pad, 0), p, np.repeat(p[-1:], pad, 0)])
        ker = np.ones(k) / k
        q[:, 0] = np.convolve(ext[:, 0], ker, mode="valid")
        q[:, 1] = np.convolve(ext[:, 1], ker, mode="valid")
        q[0], q[-1] = p[0], p[-1]
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    if d[-1] < step:
        return q
    s = np.arange(0, d[-1], step)
    s = np.append(s, d[-1])
    return np.stack([np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])], axis=1)


# ----------------------------------------------------------------------------- drawing
def ray(mask: np.ndarray, p: np.ndarray, d: np.ndarray, max_d: float) -> float:
    h, w = mask.shape
    t = 0.0
    while t < max_d:
        x, y = p + d * (t + 1.0)
        xi, yi = int(round(x)), int(round(y))
        if xi < 0 or yi < 0 or xi >= w or yi >= h or not mask[yi, xi]:
            return t
        t += 1.0
    return max_d


def skeleton_squiggle(mask: np.ndarray, row_step: float, inset: float = 1.0) -> Optional[List[Point]]:
    """mask: uint8 single-component mask. Returns a continuous polyline or None."""
    h0, w0 = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    pad = 4
    crop = mask[max(0, y0 - pad):y1 + pad + 1, max(0, x0 - pad):x1 + pad + 1]
    ox, oy = max(0, x0 - pad), max(0, y0 - pad)

    f = min(1.0, 420.0 / max(crop.shape))
    work = cv2.resize(crop, (max(1, int(crop.shape[1] * f)), max(1, int(crop.shape[0] * f))), interpolation=cv2.INTER_AREA)
    work = cv2.GaussianBlur(work, (5, 5), 0)
    work = (work > 127).astype(np.uint8)
    if work.sum() < 20:
        return None
    step = max(2.0, row_step * f)

    dt = cv2.distanceTransform(work, cv2.DIST_L2, 5)
    skel = zhang_suen_thin(work)
    g = skeleton_graph(skel)
    if not g.edges:
        return None
    prune(g, dt)
    if not g.edges:
        return None

    for e, (u, v, p) in list(g.edges.items()):
        g.edges[e] = (u, v, smooth_resample(p, 1.0))

    def dt_at(p):
        x = min(max(int(round(p[0])), 0), dt.shape[1] - 1)
        y = min(max(int(round(p[1])), 0), dt.shape[0] - 1)
        return float(dt[y, x])

    # extend leaf ends to the silhouette tip
    for e, (u, v, p) in list(g.edges.items()):
        if len(p) < 3:
            continue
        for end in ("u", "v"):
            n = u if end == "u" else v
            if g.degree(n) != 1:
                continue
            q = p if end == "v" else p[::-1]
            k = min(len(q) - 1, 6)
            tdir = q[-1] - q[-1 - k]
            nrm = np.linalg.norm(tdir)
            if nrm < 1e-6:
                continue
            tdir /= nrm
            L = ray(work, q[-1], tdir, 3 * dt_at(q[-1]) + 5) - inset - step * 0.3
            if L > 1:
                extra = np.array([q[-1] + tdir * t for t in np.arange(1.0, L + 1e-6, 1.0)])
                q = np.vstack([q, extra])
            p = q if end == "v" else q[::-1]
            g.edges[e] = (u, v, p)
            if end == "u":
                g.nodes[u] = p[0].copy()
            else:
                g.nodes[v] = p[-1].copy()

    # adjacency + dijkstra helpers
    adj: Dict[int, List[Tuple[int, int, float]]] = {n: [] for n in g.nodes}
    for e, (u, v, p) in g.edges.items():
        L = poly_len(p)
        adj[u].append((e, v, L))
        if u != v:
            adj[v].append((e, u, L))

    def dijkstra(src):
        dist = {n: math.inf for n in g.nodes}
        dist[src] = 0.0
        pq = [(0.0, src)]
        while pq:
            d, n = heapq.heappop(pq)
            if d > dist[n]:
                continue
            for _, m, L in adj[n]:
                if d + L < dist[m]:
                    dist[m] = d + L
                    heapq.heappush(pq, (d + L, m))
        return dist

    leaves = [n for n in g.nodes if g.degree(n) == 1] or list(g.nodes)
    # start at the top-most leaf for a natural drawing order, end at the leaf farthest from it
    A = min(leaves, key=lambda n: g.nodes[n][1])
    dA = dijkstra(A)
    B = max(g.nodes, key=lambda n: dA[n] if dA[n] < math.inf else -1)
    dB = dijkstra(B)

    segs: List[Tuple[str, List[np.ndarray]]] = []
    side = [1]
    used = set()

    def amp(pt, nrm, sgn):
        r = dt_at(pt)
        a = ray(work, pt, nrm * sgn, 1.35 * r + 3)
        return max(0.0, a - inset)

    def frame(poly: np.ndarray, d: np.ndarray, s: float):
        """point + unit normal at arc length s, tangent averaged over the local limb width
        so wide parts (torsos, heads) keep a steady zig-zag direction."""
        L = d[-1]
        px = np.interp(s, d, poly[:, 0]); py = np.interp(s, d, poly[:, 1])
        pt = np.array([px, py])
        W = max(2.0 * step, 1.0 * dt_at(pt))
        a, b = max(0.0, s - W), min(L, s + W)
        if b - a < 1e-6:
            a, b = 0.0, L
        pa = np.array([np.interp(a, d, poly[:, 0]), np.interp(a, d, poly[:, 1])])
        pb = np.array([np.interp(b, d, poly[:, 0]), np.interp(b, d, poly[:, 1])])
        tvec = pb - pa
        tn = np.linalg.norm(tvec)
        tvec = tvec / tn if tn > 1e-9 else np.array([1.0, 0.0])
        return pt, np.array([-tvec[1], tvec[0]])

    def zig(poly: np.ndarray, skip: float) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
        L = d[-1]
        tips = []
        if L < 1e-6:
            return [poly[0]], None
        ss = list(np.arange(min(skip, L), L, step))
        if not ss or L - ss[-1] > step * 0.35:
            ss.append(L)
        for s in ss:
            pt, nrm = frame(poly, d, s)
            sg = side[0]
            tips.append(pt + nrm * sg * amp(pt, nrm, sg))
            side[0] = -sg
        return tips, None

    def edge_back(poly: np.ndarray, sg: int) -> List[np.ndarray]:
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
        out = []
        for s in np.arange(d[-1], -1e-6, -step):
            pt, nrm = frame(poly, d, s)
            out.append(pt + nrm * sg * amp(pt, nrm, sg) * 0.92)
        return out

    # --- split the silhouette into one region per limb (nearest skeleton edge) ---
    lab_src = np.zeros(work.shape, np.int32)
    for e, (u, v, p) in g.edges.items():
        cv2.polylines(lab_src, [np.round(p).astype(np.int32).reshape(-1, 1, 2)], False, int(e) + 1, 1)
    zero = (lab_src == 0).astype(np.uint8)
    _, lbl = cv2.distanceTransformWithLabels(zero, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zy, zx = np.nonzero(zero == 0)
    lut = np.zeros(lbl.max() + 1, np.int32)
    # label k corresponds to the k-th zero pixel in row-major scan order
    order = np.argsort(zy * work.shape[1] + zx)
    lut[1:len(order) + 1] = lab_src[zy[order], zx[order]]
    region = lut[lbl] - 1
    region[work == 0] = -1

    # junction hubs (head, shoulders, hips): a disc around each branching node is filled on its own
    yy, xx = np.mgrid[0:work.shape[0], 0:work.shape[1]]
    hub_r: Dict[int, float] = {}
    HUB = 1_000_000
    for n in g.nodes:
        if g.degree(n) >= 3:
            R = dt_at(g.nodes[n]) * 1.05
            hub_r[n] = R
            disc = ((xx - g.nodes[n][0]) ** 2 + (yy - g.nodes[n][1]) ** 2 <= R * R) & (work > 0)
            region[disc] = HUB + n
    reg_pts = {e: np.stack(np.nonzero(region == e)[::-1], axis=1).astype(np.float64) for e in g.edges}
    hub_pts = {n: np.stack(np.nonzero(region == HUB + n)[::-1], axis=1).astype(np.float64) for n in hub_r}

    def pen() -> Optional[np.ndarray]:
        for _, s in reversed(segs):
            if s:
                return np.asarray(s[-1])
        return None

    def rows_fill(P: np.ndarray, a: np.ndarray, tvec: np.ndarray, axis_poly: Optional[np.ndarray]) -> List[np.ndarray]:
        nrm = np.array([-tvec[1], tvec[0]])
        rel = P - a
        s = rel @ tvec
        q = rel @ nrm
        s0, s1 = s.min() + inset, s.max() - inset
        n_rows = max(1, int(round((s1 - s0) / step)))
        rows = list(np.linspace(s0 + 0.5 * (s1 - s0) / n_rows, s1 - 0.5 * (s1 - s0) / n_rows, n_rows))
        if axis_poly is not None:
            ps = (axis_poly - a) @ tvec
            pq = (axis_poly - a) @ nrm
            o = np.argsort(ps)
        # start on the side nearest the pen
        cur = pen()
        if cur is not None:
            r0 = rows[0]
            band = np.abs(s - r0) <= 0.75
            if np.any(band):
                lo_p = a + tvec * r0 + nrm * q[band].min()
                hi_p = a + tvec * r0 + nrm * q[band].max()
                side[0] = 1 if np.linalg.norm(hi_p - cur) < np.linalg.norm(lo_p - cur) else -1
        tips = []
        for sk in rows:
            band = np.abs(s - sk) <= 0.75
            if not np.any(band):
                continue
            qs = np.sort(q[band])
            gaps = np.where(np.diff(qs) > 2.5)[0]
            starts = np.concatenate([[0], gaps + 1]); ends = np.concatenate([gaps, [len(qs) - 1]])
            qa = float(np.interp(sk, ps[o], pq[o])) if axis_poly is not None else float(np.median(qs))
            best = min(range(len(starts)), key=lambda i: 0 if qs[starts[i]] <= qa <= qs[ends[i]] else min(abs(qs[starts[i]] - qa), abs(qs[ends[i]] - qa)))
            lo, hi = qs[starts[best]] + inset, qs[ends[best]] - inset
            if hi < lo:
                lo = hi = 0.5 * (lo + hi)
            sg = side[0]
            tips.append(a + tvec * sk + nrm * (hi if sg > 0 else lo))
            side[0] = -sg
        return tips

    def zig_hub(n: int, toward: Optional[np.ndarray] = None) -> List[np.ndarray]:
        P = hub_pts.get(n)
        if P is None or len(P) < 3:
            return []
        c = g.nodes[n]
        cur = pen()
        if toward is not None:
            tvec = toward - c
        else:
            tvec = (c - cur) if cur is not None else np.array([0.0, 1.0])
        # SŌL bodies read best with straight rows: snap the hub axis to vertical or horizontal
        if abs(tvec[1]) >= abs(tvec[0]) * 0.8:
            tvec = np.array([0.0, 1.0 if tvec[1] >= 0 else -1.0])
        else:
            tvec = np.array([1.0 if tvec[0] >= 0 else -1.0, 0.0])
        start = c - tvec * hub_r[n] * 2
        return rows_fill(P, start, tvec, None)

    def connector(p0: np.ndarray, p1: np.ndarray) -> List[np.ndarray]:
        """Route between two pen positions: hug the edge of a hub instead of cutting across it."""
        if np.linalg.norm(p1 - p0) <= 2.2 * step:
            return []
        for n, R in hub_r.items():
            c = g.nodes[n]
            if np.linalg.norm(p0 - c) < 1.6 * R and np.linalg.norm(p1 - c) < 1.6 * R:
                a0 = math.atan2(p0[1] - c[1], p0[0] - c[0])
                a1 = math.atan2(p1[1] - c[1], p1[0] - c[0])
                da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
                k = max(2, int(abs(da) * R / step))
                out = []
                for i in range(1, k):
                    ang = a0 + da * i / k
                    d = np.array([math.cos(ang), math.sin(ang)])
                    rr = min(R * 0.97, ray(work, c, d, 2 * R) - inset)
                    out.append(c + d * max(rr, 0.0))
                return out
        return []

    def add_zig(tips: List[np.ndarray]) -> None:
        if not tips:
            return
        cur = pen()
        if cur is not None:
            segs.append(("con", connector(cur, np.asarray(tips[0]))))
        segs.append(("zig", tips))

    def zig_region(e: int, poly: np.ndarray) -> List[np.ndarray]:
        """Zig-zag across a limb region, rows perpendicular to the limb's main axis,
        running from the entry end to the far end."""
        P = reg_pts.get(e)
        a, b = poly[0], poly[-1]
        tvec = b - a
        tn = np.linalg.norm(tvec)
        if P is None or len(P) < 3:
            return []
        if tn < 1e-6:
            c = P.mean(0)
            evals, evecs = np.linalg.eigh(np.cov((P - c).T))
            tvec = evecs[:, 1]
        else:
            tvec = tvec / tn
        return rows_fill(P, a, tvec, poly)

    def trim_to_hubs(poly: np.ndarray, u: int, v: int) -> np.ndarray:
        keep = np.ones(len(poly), bool)
        for n in (u, v):
            if n in hub_r:
                keep &= np.linalg.norm(poly - g.nodes[n], axis=1) > hub_r[n]
        return poly[keep] if keep.sum() >= 2 else poly

    hub_done = set()

    def visit(n: int, is_root: bool) -> None:
        inc = [(e, m) for e, m, _ in adj[n] if e not in used]
        # far-from-B branches first, so the branch leading to B is drawn last (no return needed)
        inc.sort(key=lambda em: -dB.get(em[1], 0))
        is_hub = n in hub_r and n not in hub_done
        if is_hub:
            hub_done.add(n)
        if is_hub and not inc:
            add_zig(zig_hub(n))
        for idx, (e, m) in enumerate(inc):
            if e in used:
                continue
            u, v, p = g.edges[e]
            poly = p if u == n else p[::-1]
            if is_hub and idx == len(inc) - 1:
                # fill the hub on the way to the last branch, so the pen ends next to it
                tp = trim_to_hubs(poly, n, m)
                add_zig(zig_hub(n, toward=tp[0]))
            used.add(e)
            add_zig(zig_region(e, poly))
            visit(m, False)
            sg = side[0] * -1  # side of the last tip drawn
            segs.append(("ret", edge_back(trim_to_hubs(poly, n, m), sg)))

    visit(A, True)
    while segs and segs[-1][0] in ("ret", "con"):
        segs.pop()
    skeleton_squiggle.debug = (segs, f, ox, oy)

    pts: List[np.ndarray] = []
    for _, s in segs:
        pts.extend(s)
    if len(pts) < 2:
        return None
    return [((float(x) / f) + ox, (float(y) / f) + oy) for x, y in pts]
