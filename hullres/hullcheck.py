"""
hullcheck.py — is a hull surface fit to compute?

A hull for the hydrostatics and the CFD domain must be one closed surface: no holes (an edge with one face), no
non-manifold edges (an edge shared by more than two faces: pierced or overlapping surfaces, a seam that touches itself),
normals that agree with each other and point out of the hull, no faces of zero area or twice the same face, and
dimensions that look like metres. ``check`` says what it finds, how much and where; ``repair`` fixes what can be fixed
without the CAD (duplicate points merged, degenerate and duplicate faces dropped, normals turned, small holes closed).
Every threshold is relative to the hull's own size.

Faces that cross each other without sharing a point (a surface that passes through itself, two overlapping patches) are
found by :func:`self_intersections`: an edge of one face that passes through the inside of another.  Faces that touch
only along an edge or at a point, and faces that lie in one plane over each other, are not counted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _edge_counts(mesh) -> Tuple[np.ndarray, np.ndarray]:
    """Every undirected edge once (vertex pairs) and how many faces use it."""
    e = np.sort(np.asarray(mesh.edges, dtype=np.int64), axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    return uniq, counts


MAX_FACES_CROSSING = 400_000                     # above this the quick crossing test is left out (it says so)
MAX_PAIRS_CROSSING = 6_000_000                   # nor when the faces lie so close that more pairs would have to be compared


class _TooManyPairs(Exception):
    pass


def _segments_through(p: np.ndarray, q: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, tol: float):
    """For each row: does the segment p-q pass through triangle a-b-c farther than ``tol`` from the segment's ends and
    from the triangle's edges (Moller-Trumbore)?  A crossing that shallow is a touch, not a fold.  Returns (hit, point)."""
    e1, e2, d = b - a, c - a, q - p
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ld = np.linalg.norm(d, axis=1)
    n2 = np.linalg.norm(np.cross(e1, e2), axis=1)          # twice the area
    ok = (np.abs(det) > 1e-12 * np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) * ld, 1e-300)) & (n2 > 0)
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p - a
    u = inv * np.einsum("ij,ij->i", s, h)
    qv = np.cross(s, e1)
    v = inv * np.einsum("ij,ij->i", d, qv)
    t = inv * np.einsum("ij,ij->i", e2, qv)
    w = 1.0 - u - v
    # distances of the point from the three edges of the triangle (barycentric weight x the height over that edge)
    d_ca = u * n2 / np.maximum(np.linalg.norm(e2, axis=1), 1e-300)
    d_ab = v * n2 / np.maximum(np.linalg.norm(e1, axis=1), 1e-300)
    d_bc = w * n2 / np.maximum(np.linalg.norm(c - b, axis=1), 1e-300)
    hit = ok & (d_ca > tol) & (d_ab > tol) & (d_bc > tol) & (t * ld > tol) & ((1.0 - t) * ld > tol)
    return hit, p + t[:, None] * d


def _candidate_pairs(lo: np.ndarray, hi: np.ndarray, max_cells: int = 512, max_pairs: Optional[int] = None) -> np.ndarray:
    """Pairs of faces whose boxes may overlap: every face put in the cells of a grid that its box covers (a cell the
    size of the median face), pairs taken within each cell; a face that covers more than ``max_cells`` cells is paired
    with every face whose box it meets."""
    n = len(lo)
    ext = hi - lo
    h = float(np.percentile(ext.max(axis=1), 50)) or float(ext.max()) or 1.0
    i0 = np.floor(lo / h).astype(np.int64)
    i1 = np.floor(hi / h).astype(np.int64)
    span = i1 - i0 + 1
    ncell = span.prod(axis=1)
    small = np.nonzero(ncell <= max_cells)[0]
    out = []
    c = ncell[small]
    tot = int(c.sum())
    if tot:
        face = np.repeat(small, c)                          # one entry per face and cell it covers
        loc = np.arange(tot) - np.repeat(np.cumsum(c) - c, c)
        sy, sz = span[face, 1], span[face, 2]
        base = i0.min(axis=0)
        dims = i1.max(axis=0) - base + 2
        cx = i0[face, 0] - base[0] + loc // (sy * sz)
        cy = i0[face, 1] - base[1] + (loc // sz) % sy
        cz = i0[face, 2] - base[2] + loc % sz
        k = (cx * dims[1] + cy) * dims[2] + cz
        order = np.argsort(k, kind="stable")
        k, o = k[order], face[order]
        start = np.r_[0, np.nonzero(np.diff(k))[0] + 1]
        end = np.r_[start[1:], len(k)]
        cnt = np.repeat(end, end - start) - np.arange(len(k)) - 1      # the partners after each entry in its cell
        total = int(cnt.sum())
        if max_pairs is not None and total > max_pairs:
            raise _TooManyPairs(total)
        if total:
            ii = np.repeat(np.arange(len(k)), cnt)
            jj = ii + 1 + (np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt))
            out.append(np.column_stack([o[ii], o[jj]]))
    for b in np.nonzero(ncell > max_cells)[0]:              # the few large faces: against every box they meet
        meet = np.nonzero(np.all(lo <= hi[b], axis=1) & np.all(hi >= lo[b], axis=1))[0]
        meet = meet[meet != b]
        if len(meet):
            out.append(np.column_stack([np.full(len(meet), b), meet]))
    if not out:
        return np.zeros((0, 2), dtype=np.int64)
    pr = np.vstack(out)
    pr = np.sort(pr[pr[:, 0] != pr[:, 1]], axis=1)
    code = np.unique(pr[:, 0] * np.int64(n) + pr[:, 1])
    return np.column_stack([code // n, code % n])


def self_intersections(mesh, chunk: int = 2_000_000, depth: float = 1.0e-4, max_faces: Optional[int] = MAX_FACES_CROSSING,
                       max_pairs: Optional[int] = MAX_PAIRS_CROSSING) -> Dict[str, Any]:
    """Faces that cross each other: {"pairs": count, "points": where (at most 400), "faces": the faces involved,
    "skipped": why the test was left out, or None}.  A crossing counts when an edge passes through the other face farther
    than ``depth`` times the hull's length from its own ends and from that face's edges (a sharp stem whose two sides
    overlap by a micrometre is a touch, not a fold).  ``max_faces`` and ``max_pairs`` keep the quick test of the GUI
    quick: beyond them it is left out and says how to run it in full (``python -m hullres.hullcheck <file>``)."""
    f = np.asarray(mesh.faces, dtype=np.int64)
    v = np.asarray(mesh.vertices, dtype=float)
    full = "run python -m hullres.hullcheck <hull file> for the full test"
    if max_faces is not None and len(f) > max_faces:
        return {"pairs": 0, "points": np.zeros((0, 3)), "faces": np.zeros(0, dtype=np.int64),
                "skipped": f"not looked for on more than {max_faces:,} faces; {full}"}
    if not len(f):
        return {"pairs": 0, "points": np.zeros((0, 3)), "faces": np.zeros(0, dtype=np.int64), "skipped": None}
    tri = v[f]
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    tol = float(depth) * float(np.max(v.max(axis=0) - v.min(axis=0)))
    try:
        pr = _candidate_pairs(lo, hi, max_pairs=max_pairs)
    except _TooManyPairs as exc:
        return {"pairs": 0, "points": np.zeros((0, 3)), "faces": np.zeros(0, dtype=np.int64),
                "skipped": f"left out of the quick check: the faces lie so close that {int(str(exc)):,} pairs would be compared; {full}"}
    hits, pts = [], []
    for s in range(0, len(pr), chunk):
        a, b = pr[s:s + chunk, 0], pr[s:s + chunk, 1]
        fa, fb = f[a], f[b]
        share = np.zeros(len(a), dtype=bool)               # neighbours (a point in common) are not crossings
        for i in range(3):
            for j in range(3):
                share |= fa[:, i] == fb[:, j]
        keep = ~share & np.all(lo[a] <= hi[b], axis=1) & np.all(hi[a] >= lo[b], axis=1)
        a, b = a[keep], b[keep]
        if not len(a):
            continue
        cross = np.zeros(len(a), dtype=bool)
        where = np.zeros((len(a), 3))
        for one, two in ((a, b), (b, a)):                    # an edge of either face through the other
            T = tri[two]
            for e0, e1 in ((0, 1), (1, 2), (2, 0)):
                hit, p = _segments_through(tri[one, e0], tri[one, e1], T[:, 0], T[:, 1], T[:, 2], tol)
                new = hit & ~cross
                where[new] = p[new]
                cross |= hit
        if cross.any():
            hits.append(np.column_stack([a[cross], b[cross]]))
            pts.append(where[cross])
    pairs = np.vstack(hits) if hits else np.zeros((0, 2), dtype=np.int64)
    points = np.vstack(pts) if pts else np.zeros((0, 3))
    if len(points) > 400:
        points = points[np.linspace(0, len(points) - 1, 400).astype(int)]
    return {"pairs": int(len(pairs)), "points": points, "faces": np.unique(pairs) if len(pairs) else np.zeros(0, dtype=np.int64),
            "skipped": None}


def check(mesh, merge: bool = True) -> Dict[str, Any]:
    """{"ok", "problems": [{"what", "count", "fix"}], "points": marker positions, "summary", "length"} for a trimesh.
    With ``merge`` the points that coincide are merged on a copy first (a CAD tessellation writes each face's nodes
    separately), so only real gaps count as holes."""
    import trimesh

    m = mesh.copy()
    if merge:
        m.merge_vertices()
    try:
        trimesh.repair.fix_normals(m)              # as the hydro stage's loader does: only what stays wrong after it counts
    except Exception:
        pass
    lo, hi = m.bounds
    L = float(np.max(hi - lo)) if len(m.vertices) else 0.0
    problems: List[Dict[str, Any]] = []
    marks: List[np.ndarray] = []
    if len(m.faces) == 0 or L <= 0:
        return {"ok": False, "problems": [{"what": "no faces", "count": 0, "fix": "the file holds no surface"}], "points": np.zeros((0, 3)),
                "summary": "The file holds no surface.", "length": 0.0}
    uniq, counts = _edge_counts(m)
    v = np.asarray(m.vertices, dtype=float)
    open_e, multi_e = uniq[counts == 1], uniq[counts > 2]
    if len(open_e):
        mids = 0.5 * (v[open_e[:, 0]] + v[open_e[:, 1]])
        problems.append({"what": "open edges (holes or gaps)", "count": int(len(open_e)),
                         "fix": "close the surface in the CAD; small holes can be closed by the repair"})
        marks.append(mids)
    if len(multi_e):
        mids = 0.5 * (v[multi_e[:, 0]] + v[multi_e[:, 1]])
        problems.append({"what": "non-manifold edges (shared by more than two faces)", "count": int(len(multi_e)),
                         "fix": "pierced or touching surfaces, or a seam that meets itself: fix it in the CAD (or wrap the surface)"})
        marks.append(mids)
    crossing = None
    try:
        crossing = self_intersections(m)
    except Exception as exc:                                 # the test must never stop the check
        crossing = {"pairs": 0, "points": np.zeros((0, 3)), "skipped": f"the test failed ({type(exc).__name__})"}
    if crossing["pairs"]:
        problems.append({"what": "faces that cross each other (the surface passes through itself)", "count": int(crossing["pairs"]),
                         "fix": "overlapping patches or a fold: fix it in the CAD (or wrap the surface); the repair cannot"})
        marks.append(crossing["points"])
    area = np.asarray(m.area_faces, dtype=float)
    degenerate = int(np.sum(area <= 1e-12 * L * L))
    if not len(open_e) and not len(multi_e) and not m.is_winding_consistent:
        problems.append({"what": "normals that do not agree with their neighbours", "count": 0,
                         "fix": "the repair turns them consistently"})
    # notes: harmless for the hydrostatics and the mesh, but worth knowing
    notes: List[Dict[str, Any]] = []
    if degenerate:
        notes.append({"what": "faces of (almost) zero area", "count": degenerate, "fix": "harmless; the repair drops them"})
    tri = np.sort(np.asarray(m.faces, dtype=np.int64), axis=1)
    _, fcounts = np.unique(tri, axis=0, return_counts=True)
    dup = int(np.sum(fcounts - 1))
    if dup:
        notes.append({"what": "duplicate faces", "count": dup, "fix": "the repair drops them"})
    if crossing and crossing.get("skipped"):
        notes.append({"what": "faces that cross each other", "count": 0, "fix": crossing["skipped"]})
    if L > 1000.0 or L < 0.05:
        notes.append({"what": f"a length of {L:.4g} m", "count": 0,
                      "fix": "the file may be in millimetres (or kilometres): set its unit on the Geometry page"})
    points = np.vstack(marks) if marks else np.zeros((0, 3))
    if len(points) > 400:                                    # enough markers to see where; not one per edge of a long seam
        points = points[np.linspace(0, len(points) - 1, 400).astype(int)]
    ok = not problems

    def words(items):
        return "; ".join(f"{p['what']}" + (f": {p['count']:,}" if p["count"] else "") + f" — {p['fix']}" for p in items)
    if ok:
        summary = (f"Closed and manifold: {len(m.faces):,} faces, every edge shared by two faces"
                   + (f", volume {abs(m.volume):.4g} m³" if m.is_watertight else "") + "."
                   + (f" Notes: {words(notes)}." if notes else ""))
    else:
        summary = "Not fit to compute: " + words(problems) + "." + (f" Notes: {words(notes)}." if notes else "")
    return {"ok": ok, "problems": problems, "notes": notes, "points": points, "summary": summary, "length": L,
            "faces": int(len(m.faces))}


def merge_close(mesh, tol: float) -> int:
    """Merge the points closer than ``tol`` to each other (in place): a tessellation writes the two sides of a seam
    a few rounding steps apart, so an exact merge leaves them apart and the faces on the seam then look like two
    sheets.  Returns how many points went."""
    from scipy.spatial import cKDTree

    v = np.asarray(mesh.vertices, dtype=float)
    if len(v) < 2 or tol <= 0:
        return 0
    pairs = cKDTree(v).query_pairs(tol, output_type="ndarray")
    if not len(pairs):
        return 0
    parent = np.arange(len(v))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in pairs:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([root(i) for i in range(len(v))])
    n = int(np.sum(roots != np.arange(len(v))))
    mesh.faces = roots[np.asarray(mesh.faces)]
    mesh.remove_unreferenced_vertices()
    return n


def drop_fins(mesh) -> Tuple[int, int]:
    """Drop the faces that enclose nothing (in place): two faces on the same three points with opposite turns are a
    fin of zero thickness (where the two sides of a hull touch, as at the foot of a pointed stern) and both go; the
    same face twice with the same turn keeps one.  Returns (fins, duplicates) removed."""
    F = np.asarray(mesh.faces, dtype=np.int64)
    if not len(F):
        return 0, 0
    key = np.sort(F, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    keep = np.ones(len(F), dtype=bool)
    fins = dups = 0
    for g in np.where(cnt > 1)[0]:
        idx = np.where(inv == g)[0]
        turn = []                                    # the cyclic order of a face's points relative to the sorted order
        for i in idx:
            f = [int(x) for x in F[i]]
            k = f.index(min(f))
            f = f[k:] + f[:k]
            turn.append(1 if f[1] < f[2] else -1)
        turn = np.asarray(turn)
        up, down = idx[turn > 0], idx[turn < 0]
        n_pair = min(len(up), len(down))
        keep[up[:n_pair]] = False                    # back-to-back pairs enclose nothing
        keep[down[:n_pair]] = False
        fins += n_pair
        rest = list(up[n_pair:]) + list(down[n_pair:])
        for i in rest[1:]:                           # what is left: the same face again, keep one
            keep[i] = False
            dups += 1
    if not keep.all():
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
    return fins, dups


def _separate_centerline_pinch(mesh, edge, length):
    """Separate two mirrored face fans sharing one zero-thickness stern edge.

    Splitting the common tip retains every triangle. This is limited to one
    isolated four-face edge with reflected neighbours at tessellation precision.
    """
    import trimesh
    from scipy.spatial import cKDTree

    plane = float(np.mean(mesh.bounds[:, 1]))
    tol = 1e-7 * length
    if abs(plane) < tol:
        plane = 0.0
    gap = max(2 * trimesh.constants.tol.merge, 1e-8 * length,
              2 * abs(float(np.spacing(np.float32(plane)))))
    if gap > tol or np.any(np.abs(mesh.vertices[edge, 1] - plane) > tol):
        return None
    for tip in edge:
        incident = np.flatnonzero(np.any(mesh.faces == tip, axis=1))
        # Only edges with exactly two incident faces are in face_adjacency.
        links = mesh.face_adjacency
        links = links[np.all(np.isin(links, incident), axis=1)]
        fans = trimesh.graph.connected_components(links, nodes=incident, min_len=1)
        if len(fans) != 2 or len(fans[0]) != len(fans[1]):
            continue
        rings = [np.asarray(mesh.vertices[np.unique(mesh.faces[f])]) for f in fans]
        mirror = rings[0].copy()
        mirror[:, 1] = 2 * plane - mirror[:, 1]
        if (len(mirror) != len(rings[1]) or np.max(cKDTree(rings[1]).query(mirror)[0]) > tol
                or abs(np.mean(rings[0][:, 1]) - plane) < tol):
            continue
        vertices = np.vstack([mesh.vertices, mesh.vertices[tip]])
        sign = np.sign(np.mean(rings[0][:, 1]) - plane)
        vertices[tip, 1] = plane + sign * gap
        vertices[-1, 1] = plane - sign * gap
        faces = np.array(mesh.faces)
        faces[fans[1]] = np.where(faces[fans[1]] == tip, len(vertices) - 1, faces[fans[1]])
        candidate = trimesh.Trimesh(vertices, faces, process=False)
        alignment = (mesh.face_normals[incident] * candidate.face_normals[incident]).sum(axis=1)
        if (np.min(alignment) > 0.98 and is_sound(candidate) and candidate.is_volume
                and abs(candidate.volume - mesh.volume) <= 1e-7 * candidate.volume):
            max_move = float(np.max(np.abs(vertices[[tip, -1], 1] - mesh.vertices[tip, 1])))
            return candidate, max_move
    return None


def repair(mesh) -> Tuple[Any, List[str]]:
    """A repaired copy and what was done: points merged (also those a few rounding steps apart), fins of zero
    thickness and degenerate and duplicate faces dropped, normals turned consistently and outward, small holes
    closed."""
    import trimesh

    m = mesh.copy()
    notes: List[str] = []
    n_v = len(m.vertices)
    m.merge_vertices()
    if len(m.vertices) < n_v:
        notes.append(f"{n_v - len(m.vertices):,} coincident points merged")
    L = float(np.max(m.bounds[1] - m.bounds[0])) if len(m.vertices) else 0.0
    edges, counts = _edge_counts(m)
    if np.count_nonzero(counts != 2) == 1 and np.max(counts) == 4:
        result = _separate_centerline_pinch(m, edges[counts == 4][0], L)
        if result is not None:
            separated, max_move = result
            notes.append(f"split one pinched centreline vertex into two mirrored mesh vertices "
                         f"(maximum movement {max_move / L:.2g} L, volume change "
                         f"{abs(separated.volume - m.volume) / separated.volume:.2g} relative)")
            return separated, notes + ["closed"]
    if len(m.faces) and np.any(counts != 2):     # only a surface with a fault is touched
        n_close = merge_close(m, 1e-6 * L)
        if n_close:
            notes.append(f"{n_close:,} points closer than {1e-6 * L * 1e3:.2g} mm to another merged")
        m.update_faces(m.nondegenerate_faces())
        fins, dups = drop_fins(m)
        if fins:
            notes.append(f"{fins:,} fin{'s' if fins > 1 else ''} of zero thickness dropped (two sides of the hull touching)")
        if dups:
            notes.append(f"{dups:,} repeated faces dropped")
    n_f = len(m.faces)
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    if len(m.faces) < n_f:
        notes.append(f"{n_f - len(m.faces):,} degenerate or duplicate faces dropped")
    trimesh.repair.fix_winding(m)
    trimesh.repair.fix_inversion(m)
    if not m.is_watertight:
        before = len(m.faces)
        trimesh.repair.fill_holes(m)
        if len(m.faces) > before:
            notes.append(f"{len(m.faces) - before:,} faces added to close holes")
    if len(m.faces) and np.any(_edge_counts(m)[1] > 2):
        notes.append(f"{int(np.sum(_edge_counts(m)[1] > 2)):,} non-manifold edge(s) left: they need the CAD")
    notes.append("closed" if m.is_watertight else "still not closed: the remaining gaps need the CAD")
    return m, notes


def mirror_gap(mesh, n: int = 3000, y_plane: float = 0.0) -> float:
    """How far the hull's mirror image (about y = y_plane) lies from the hull, as a share of its length: the largest
    distance of n of its points, mirrored, from its surface.  About the tessellation's tolerance for a symmetric hull."""
    import trimesh

    v = np.asarray(mesh.vertices, dtype=float)
    L = float(np.max(mesh.bounds[1] - mesh.bounds[0])) or 1.0
    idx = np.linspace(0, len(v) - 1, min(n, len(v))).astype(int)
    pts = v[idx].copy()
    pts[:, 1] = 2.0 * float(y_plane) - pts[:, 1]
    _, d, _ = trimesh.proximity.closest_point(mesh, pts)
    return float(np.max(d)) / L


def rebuild_symmetric(mesh, max_gap: float = 5e-4) -> Tuple[Any, List[str]]:
    """A whole hull that is symmetric about y = y_sym but whose two sides touch (a pinch at a pointed stern or a keel
    of no thickness) rebuilt from its starboard half: the half cut at y = y_sym, mirrored and joined as for a half
    file (faces lying in the centre plane dropped, the open edge put on the plane).  (None, why) when the hull is
    not symmetric to ``max_gap`` of its length, or the rebuilt hull is not closed and manifold."""
    from .hydrostatics import make_full_hull

    m = mesh.copy()
    m.merge_vertices()
    y_mid = 0.5 * float(m.bounds[0, 1] + m.bounds[1, 1])
    L = float(np.max(m.bounds[1] - m.bounds[0])) or 1.0
    y_plane = y_mid if abs(y_mid) > 1e-4 * L else 0.0
    try:
        gap = mirror_gap(m, y_plane=y_plane)
    except Exception as exc:
        return None, [f"symmetry not measured: {exc}"]
    if gap > max_gap:
        return None, [f"not symmetric (its mirror image is up to {gap:.2g} L away), so not rebuilt from a half"]
    if abs(y_plane) > 0.0:
        m.apply_translation([0.0, -y_plane, 0.0])
    half = m.slice_plane([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], cap=False)
    if half is None or not len(half.faces):
        return None, ["no starboard half"]
    full, info = make_full_hull(half)
    if abs(y_plane) > 0.0:
        full.apply_translation([0.0, y_plane, 0.0])
    if not is_sound(full):
        return None, ["the starboard half, mirrored, is not closed either"]
    dv = abs(abs(full.volume) - abs(m.volume)) / max(abs(m.volume), 1e-12) if m.is_volume else None
    if dv is not None and dv > 0.05:
        return None, [f"rebuilt volume differed by {100 * dv:.2g} % (multihull or hollow interior), keeping original"]
    return full, [f"symmetric to {gap:.1g} L: rebuilt from its starboard half mirrored"
                  + (f" (volume changed by {100 * dv:.2g} %)" if dv is not None else "")]


def is_sound(mesh) -> bool:
    """Closed and every edge shared by exactly two faces."""
    if not len(mesh.faces):
        return False
    return bool(mesh.is_watertight) and bool(np.all(_edge_counts(mesh)[1] == 2))


def repair_file(path: str | Path, out: Optional[str | Path] = None) -> Tuple[Path, List[str]]:
    """Repair a surface-mesh file as it is on disk (its own units and axes) and write ``<name>_repaired.stl``."""
    import trimesh

    path = Path(path)
    mesh = trimesh.load(path, force="mesh")
    fixed, notes = repair(mesh)
    out = Path(out) if out else path.with_name(path.stem + "_repaired.stl")
    fixed.export(out)
    return out, notes
def main(argv=None) -> int:
    """python -m hullres.hullcheck <hull file> [...]: the check of each file in full, the crossing test without limits."""
    import argparse

    import trimesh

    ap = argparse.ArgumentParser(description="Is a hull surface fit to compute? (holes, non-manifold edges, crossing faces, normals)")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    worst = 0
    for name in a.files:
        mesh = trimesh.load(name, force="mesh")
        res = check(mesh)
        m = mesh.copy()
        m.merge_vertices()
        x = self_intersections(m, max_faces=None, max_pairs=None)
        print(f"{name}: {res['summary']}")
        print(f"  faces that cross each other: {x['pairs']:,}" + (f" (e.g. at {np.round(x['points'][0], 5).tolist()})" if x["pairs"] else ""))
        worst = max(worst, 0 if (res["ok"] and not x["pairs"]) else 1)
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
