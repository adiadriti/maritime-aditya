"""Offline blade-fitted hexahedral O-grids for the P4119 reference propeller.

From MaritimeStudio use python tools/structured_blade.py coarse, medium or fine.
The optional wheels and memory limits are the same as in refine_mesh.py.
The centered outer rim and meridians (rotate periodic_minus by 120° around
-X to periodic_plus) require the same Fluent settings. --check omits writing.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time

import refine_mesh as rm
from refine_mesh import tc, tl, ref, RIG, D, HALF, HUB, END, _cylinder

_JOB = tc.memory_guard() if __name__ == "__main__" else None

import numpy as np
import psutil
from scipy.optimize import brentq
from scipy.spatial import cKDTree
import tetgen
import trimesh

DEST = tc.ROOT.parent / "validation44"
LEVELS = {
    "coarse": rm.Level(50, 68, 18, 46, 27, 2.15, 74000, 1800.0),
    "medium": rm.Level(60, 80, 21, 53, 30, 1.87, 98000, 1800.0),
    "fine": rm.Level(72, 92, 24, 60, 33, 1.63, 131000, 1800.0),
}
OPENWATER_SHAFT_LEVELS = {
    "coarse": rm.Level(44, 60, 16, 37, 24, 2.35, 52000, 1800.0),
    "medium": rm.Level(56, 75, 20, 46, 29, 1.92, 92000, 1800.0),
    "fine": rm.Level(70, 92, 25, 57, 34, 1.58, 155000, 1800.0),
}
TRIANGLE = [[0, 1, 2], [0, 2, 3]]
CYCLE = np.arange(4, dtype="i")
NEXT = (CYCLE + 1) % 4


def station(r, n, turn, *, chord_mode="baseline"):
    data = ref.station_data(r)
    c, pd = float(data["c_over_D"]), float(data["P_over_D"])
    u = np.arange(n + 1) / n

    def chord(v):
        base = 0.5 * (1.0 - np.cos(np.pi * v))
        if chord_mode == "symmetric":
            w_tip = float(np.clip((r - 0.985) / 0.011, 0.0, 1.0))
            sym = 0.95 * base + 0.05 * v
            return (1.0 - w_tip) * sym + w_tip * (base - 0.42 * v**4 * (1.0 - v))
        return base - 0.42 * v**4 * (1.0 - v)

    def angle(x):
        hi, lo = ref.section_offsets(r, x)
        return np.degrees(np.arctan2(x, hi) + np.arctan2(x, -lo))

    # Adjust just the leading part of the mapping, smoothly approaching the
    # uniform cosine parameter. The physical TE endpoints remain unchanged.
    if angle(chord(u[1])) > turn:
        a = brentq(lambda z: angle(chord(z)) - turn, 1.0e-8, u[1])
        u = u * (1.0 - (1.0 - a / u[1]) * ((1.0 - u) / (1.0 - u[1])) ** 3)
    xi = chord(u)
    if np.min(np.diff(xi)) <= 0:
        raise ValueError("Folded chord map")
    phi = np.arctan(pd / (np.pi * r))
    s = (xi - 0.5) * c

    def side(y):
        x = s * np.sin(phi) - y * c * np.cos(phi)
        theta = -2.0 * (s * np.cos(phi) + y * c * np.sin(phi)) / r
        return _cylinder(x, r / 2, theta)

    hi, lo = ref.section_offsets(r, xi)
    return side(hi), side(lo), float(angle(xi[1]))


def _extended_hub(level, root, aft_end):
    """Build hub sector with standard -END nose cap and extended +aft_end cylindrical downstream shaft."""
    h = rm.WIDTH * HUB / level.hub_angle
    nx = int(round((END + aft_end) / h))
    x = np.linspace(-END, aft_end, nx + 1)
    arc = np.linspace(-HALF, HALF, level.hub_angle + 1) * HUB
    ring = np.array(
        [(u, arc[0]) for u in x[:-1]]
        + [(x[-1], v) for v in arc[:-1]]
        + [(u, arc[-1]) for u in x[:0:-1]]
        + [(x[0], v) for v in arc[:0:-1]]
    )
    tri = rm.planar(ring, h, root)
    pieces = [_cylinder(tri[:, :, 0], HUB, tri[:, :, 1] / HUB)]
    ncap = max(6, int(round(0.24 / h)))
    for sign, end_x in ((-1.0, END), (1.0, aft_end)):
        rings = []
        for a in np.linspace(0.0, np.pi / 2, ncap + 1):
            x0, r = sign * (end_x + 2 * HUB * np.sin(a)), HUB * np.cos(a)
            n = max(2, int(round(level.hub_angle * np.cos(a))))
            rings.append(_cylinder(x0, r, np.linspace(-HALF, HALF, n + 1)))
        rings[-1] = np.array([[sign * (end_x + 2 * HUB), 0.0, 0.0]])
        pieces.extend(rm.zipper(a, b) for a, b in zip(rings, rings[1:]))
    return np.vstack(pieces)


def _shaft_profile(x_arr, shaft_ratio=1.0, taper_len=0.200, fillet_frac=0.18, collar_end=END):
    """ITTC 7.5-02-03-02.1 C^1-smooth aft hub collar + fairing cone (<10 deg) into stationary drive shaft."""
    x_v = np.asarray(x_arr, dtype=float)
    if shaft_ratio == 1.0:
        return np.full_like(x_v, HUB), np.zeros_like(x_v)
    r_shaft = HUB * float(shaft_ratio)
    dr_total = HUB - r_shaft
    x_start = float(collar_end)
    s = np.clip((x_v - x_start) / taper_len, 0.0, 1.0)
    a = fillet_frac
    denom = 1.0 - a
    f = np.where(
        s < a,
        (s * s) / (2.0 * a * denom),
        np.where(
            s <= 1.0 - a,
            (s - 0.5 * a) / denom,
            1.0 - ((1.0 - s) ** 2) / (2.0 * a * denom),
        ),
    )
    df_ds = np.where(
        s < a,
        s / (a * denom),
        np.where(s <= 1.0 - a, 1.0 / denom, (1.0 - s) / (a * denom)),
    )
    in_taper = (x_v > x_start) & (x_v < x_start + taper_len)
    dr_dx = np.where(in_taper, -dr_total * df_ds / taper_len, 0.0)
    return HUB - dr_total * f, dr_dx


def _split_boss_and_shaft(level, root, aft_end, *, shaft_ratio=1.0, collar_end=END):
    """Build rotating rotor boss (x <= +END) and centered stationary shaft (x >= +END)."""
    h = rm.WIDTH * HUB / level.hub_angle
    nx_boss = int(round(2 * END / h))
    x_boss = np.linspace(-END, END, nx_boss + 1)
    angles = np.linspace(-HALF, HALF, level.hub_angle + 1)
    arc = angles * HUB
    ring = np.array(
        [(u, arc[0]) for u in x_boss[:-1]]
        + [(x_boss[-1], v) for v in arc[:-1]]
        + [(u, arc[-1]) for u in x_boss[:0:-1]]
        + [(x_boss[0], v) for v in arc[:0:-1]]
    )
    tri = rm.planar(ring, h, root)
    boss_pieces = [_cylinder(tri[:, :, 0], HUB, tri[:, :, 1] / HUB)]
    ncap = max(6, int(round(0.24 / h)))
    fore_rings = []
    for a in np.linspace(0.0, np.pi / 2, ncap + 1):
        x0, r = -(END + 2 * HUB * np.sin(a)), HUB * np.cos(a)
        n = max(2, int(round(level.hub_angle * np.cos(a))))
        fore_rings.append(_cylinder(x0, r, np.linspace(-HALF, HALF, n + 1)))
    fore_rings[-1] = np.array([[-(END + 2 * HUB), 0.0, 0.0]])
    boss_pieces.extend(rm.zipper(a, b) for a, b in zip(fore_rings, fore_rings[1:]))

    # Stationary shaft_wall: centered meridian-ring quads along barrel [END, aft_end] and
    # finite-radius ellipsoid stations, terminated by isosceles meridian triangles at the axis apex.
    r_shaft = HUB * float(shaft_ratio)
    if shaft_ratio == 1.0:
        nx_shaft = max(4, int(round((aft_end - (END + 0.036)) / h)))
        x_bar = np.r_[np.linspace(END, END + 0.036, 9)[:-1], np.linspace(END + 0.036, aft_end, nx_shaft + 1)]
        r_bar = np.full_like(x_bar, HUB)
    else:
        x_start = max(END, float(collar_end))
        taper_end = min(aft_end, x_start + 0.200)
        segments = [np.linspace(END, END + 0.036, 9)[:-1]]
        cur = END + 0.036
        if x_start > cur + 1.0e-9:
            n_col = max(3, int(round((x_start - cur) / h)))
            segments.append(np.linspace(cur, x_start, n_col + 1)[:-1])
            cur = x_start
        n_cone = max(12, int(round(1.6 * max(taper_end - cur, 0.01) / h)))
        if aft_end > taper_end:
            nx_tube = max(4, int(round((aft_end - taper_end) / (h * float(shaft_ratio)))))
            segments.append(np.linspace(cur, taper_end, n_cone + 1)[:-1])
            segments.append(np.linspace(taper_end, aft_end, nx_tube + 1))
        else:
            segments.append(np.linspace(cur, aft_end, n_cone + 1))
        x_bar = np.concatenate(segments)
        r_bar, _ = _shaft_profile(x_bar, shaft_ratio, collar_end=x_start)
    shaft_rings = [_cylinder(xv, rv, angles) for xv, rv in zip(x_bar, r_bar)]
    cap_a = np.linspace(0.0, np.pi / 2, ncap + 1)[1:-1]
    for a in cap_a:
        shaft_rings.append(_cylinder(aft_end + 2 * r_shaft * np.sin(a), r_shaft * np.cos(a), angles))
    grid_s = np.stack(shaft_rings, axis=0)
    shaft_quads = np.stack(
        (grid_s[:-1, :-1], grid_s[1:, :-1], grid_s[1:, 1:], grid_s[:-1, 1:]), axis=2
    ).reshape(-1, 4, 3)
    last_ring = shaft_rings[-1]
    apex = np.broadcast_to(np.array([[aft_end + 2 * r_shaft, 0.0, 0.0]]), (level.hub_angle, 3))
    shaft_apex = np.stack((last_ring[:-1], apex, last_ring[1:]), axis=1)
    return np.vstack(boss_pieces), shaft_quads, shaft_apex


def _core_boundary_multi(level, wall):
    sheets, f, tags, cuts, _ = wall
    rim = sheets[-1, cuts]
    curve = np.column_stack((rim[:, 0], np.hypot(rim[:, 1], rim[:, 2])))
    sheet = sheets[-1][f]
    data = dict(blade_wall=sheet[tags == 1], hub_wall=sheet[tags == 2])
    if np.any(tags == 3):
        data["shaft_wall"] = sheet[tags == 3]
    r = np.linspace(0.0, rm.RADIUS, int(round(rm.RADIUS / level.far)) + 1)
    x = np.linspace(rm.X0, rm.X1, int(round((rm.X1 - rm.X0) / level.far)) + 1)
    for name, end in [("inflow", x[0]), ("outflow", x[-1])]:
        rings = [rm.ring(end, rad, level) for rad in r]
        data[name] = np.vstack([rm.zipper(a, b) for a, b in zip(rings, rings[1:])])
    rings = [rm.ring(xi, rm.RADIUS, level) for xi in x]
    caps = rm.pyramid_rim(rings)
    data["outer_slip"] = caps[:, [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]].reshape(-1, 3, 3)

    def axis(origin, end):
        vals = [origin]
        while abs(end - vals[-1]) > 1.3 * level.far:
            step = min(level.far, 0.018 / level.scale + 0.23 * abs(vals[-1] - origin))
            vals.append(vals[-1] + np.sign(end - origin) * step)
        return np.column_stack((vals, np.zeros(len(vals))))

    low, high = axis(curve[0, 0], rm.X0), axis(curve[-1, 0], rm.X1)
    polygon = np.vstack(
        [
            low[:0:-1],
            curve,
            high[1:],
            np.column_stack((np.full(len(r) - 1, rm.X1), r[:-1])),
            np.column_stack((x[::-1], np.full(len(x), rm.RADIUS))),
            np.column_stack((np.full(len(r) - 1, rm.X0), r[-2::-1])),
        ]
    )

    def refine(vertices, area):
        x0, r0 = np.mean(np.asarray(vertices), axis=0)
        nearby = np.hypot(max(0.0, abs(x0) - 0.28), max(0.0, r0 - 0.1))
        h_loc = min(level.far, (0.020 + 0.145 * nearby) / level.scale)
        return bool(area > 0.55 * h_loc * h_loc)

    tri = rm.planar(polygon, level.far, hole=None, refine=refine)
    data["periodic_minus"] = _cylinder(tri[:, :, 0], tri[:, :, 1], -HALF)
    data["periodic_plus"] = _cylinder(tri[:, :, 0], tri[:, :, 1], HALF)
    vertices, ids = np.unique(
        np.round(np.concatenate(list(data.values())).reshape(-1, 3), 11), axis=0, return_inverse=True
    )
    shell = trimesh.Trimesh(vertices, ids.reshape(-1, 3), process=False)
    print("CORE BOUNDARY", {k: len(v) for k, v in data.items()}, flush=True)
    if not shell.is_watertight or shell.body_count != 1:
        bad = np.bincount(shell.edges_unique_inverse) != 2
        print("BAD EDGES", int(bad.sum()), vertices[shell.edges_unique[bad][:4]], flush=True)
        raise ValueError("Unsealed core")
    labels = np.repeat(np.arange(1, len(data) + 1), [len(v) for v in data.values()]).astype("i")
    return vertices, ids.astype("i").reshape(-1, 3), labels, list(data), caps


def _tetra_core_with_shaft(level, wall, aft_end, *, shaft_ratio=1.0):
    x, f, tags, zones, caps = (
        _core_boundary_multi(level, wall) if np.any(wall[2] == 3) else rm.core_boundary(level, wall, True)
    )
    extra = []
    r_shaft = HUB * float(shaft_ratio)
    shaft_tip = aft_end + 2.0 * r_shaft + 0.03
    for i, xp in enumerate(np.arange(0.40, 1.72, 0.073 / level.scale)):
        r_lo = max(0.08, r_shaft + 0.03) if xp < shaft_tip else 0.08
        for rp in np.arange(r_lo, 0.75, 0.071 / level.scale):
            n = max(1, int(round(rm.WIDTH * rp * level.scale / 0.070)))
            angles = -HALF + rm.WIDTH * (np.arange(n) + 0.45 + 0.1 * (i % 2)) / n
            extra.append(_cylinder(xp, rp, angles))
    points = np.vstack([x, *extra])
    volume = 0.018 / level.scale**3
    switches = f"pq1.55/11a{volume:.8f}YQzfnnS{level.steiner}"
    tg = tetgen.TetGen(points, f, tags)
    print("TETGEN", switches, len(points), flush=True)
    xyz, cells, _, flags = tg.tetrahedralize(switches=switches)
    core = xyz * D, cells, tg.trifaces, tg.face2tet, flags, zones
    quality = tc.check(*core)
    return core, switches, quality, caps


def surface(
    level,
    *,
    chord_mode="baseline",
    aft_hub_barrel_d=None,
    split_aft_shaft=False,
    aft_shaft_ratio=1.0,
    aft_collar_d=END,
):
    """Three coaxial O-blocks. Link unequal counts with a conforming strip."""
    rads = RIG.hub_ratio + (1.0 - RIG.hub_ratio) * np.sin(np.linspace(0.0, np.pi / 2, level.radial + 1))
    rings, strips, grids = [], [], []
    blocks, angles = [], []
    for r in rads[:-1]:
        c = float(ref.station_data(r)["c_over_D"])
        n = level.chord if r < 0.9 else round(0.72 * level.chord)
        if r > 0.962:
            n = round(0.33 * level.chord)
        if r > 0.997:
            n = max(5, round(level.chord * c / 0.4622))
        turn = np.interp(r, [0.995, 0.9983, 0.9996], [26, 92, 158])
        hi, lo, angle = station(r, n, turn, chord_mode=chord_mode)
        angles.append(angle)
        rings.append((hi, lo))
    tip = np.array([[0.0, 0.0, 0.5]])
    rings.append((tip, tip))
    for i, ((a, b), (c, d)) in enumerate(zip(rings, rings[1:])):
        if len(a) == len(c) and rads[i + 1] <= 0.997:
            row0 = np.vstack((a, b[-1:0:-1]))
            row1 = np.vstack((c, d[-1:0:-1]))
            grids.append(np.stack((row0, row1, np.roll(row1, -1, axis=0), np.roll(row0, -1, axis=0)), axis=1))
            if not blocks or blocks[-1]["end"] != i:
                blocks.append(dict(start=i, end=i, count=len(row0)))
            blocks[-1]["end"] += 1
        else:
            strips.extend((rm.zipper(a, c), rm.zipper(b, d)))
            edge = np.array([a[-1], b[-1]])
            strips.append(rm.zipper(edge, np.array([c[-1], d[-1]]) if len(c) > 1 else tip))
    for block in blocks:
        block.update(
            r_min=float(rads[block["start"]]),
            r_max=float(rads[block["end"]]),
            span_cells=block["end"] - block["start"],
            wall_cells=level.layers - 1,
        )
    a, b = rings[0]
    root = np.vstack((a, b[-1:0:-1]))
    footprint = np.column_stack((root[:, 0], HUB * np.arctan2(root[:, 1], root[:, 2])))
    shaft_quads = np.empty((0, 4, 3))
    shaft_apex = np.empty((0, 3, 3))
    if split_aft_shaft:
        aft_d = 2.0 if aft_hub_barrel_d is None else float(aft_hub_barrel_d)
        boss, shaft_quads, shaft_apex = _split_boss_and_shaft(
            level, footprint, aft_d, shaft_ratio=aft_shaft_ratio, collar_end=aft_collar_d
        )
    else:
        boss = rm.hub(level, footprint) if aft_hub_barrel_d is None else _extended_hub(level, footprint, aft_hub_barrel_d)
    cap, panels = np.vstack(strips), np.vstack(grids)
    facts = dict(blocks=blocks, turn_deg=angles, radii_over_R=list(rads[:-1]))
    if split_aft_shaft:
        return cap, boss, panels, facts, shaft_quads, shaft_apex
    return cap, boss, panels, facts


def wall_grid(
    level,
    *,
    chord_mode="baseline",
    aft_hub_barrel_d=None,
    split_aft_shaft=False,
    aft_shaft_ratio=1.0,
    aft_collar_d=END,
):
    if split_aft_shaft:
        cap, boss, blade_panels, facts, shaft_quads, shaft_apex = surface(
            level,
            chord_mode=chord_mode,
            aft_hub_barrel_d=aft_hub_barrel_d,
            split_aft_shaft=True,
            aft_shaft_ratio=aft_shaft_ratio,
            aft_collar_d=aft_collar_d,
        )
        w = np.vstack((cap, boss, shaft_apex))
        panels = np.vstack((blade_panels, shaft_quads))
    else:
        cap, boss, blade_panels, facts = surface(
            level, chord_mode=chord_mode, aft_hub_barrel_d=aft_hub_barrel_d, split_aft_shaft=False
        )
        shaft_quads = np.empty((0, 4, 3))
        shaft_apex = np.empty((0, 3, 3))
        w = np.vstack((cap, boss))
        panels = blade_panels
    points = np.vstack((w.reshape(-1, 3), panels.reshape(-1, 3)))
    p, ids = np.unique(np.round(points, 13), axis=0, return_inverse=True)
    ids = ids.ravel().astype("i")
    tri, q = ids[: 3 * len(w)].reshape(-1, 3), ids[3 * len(w) :].reshape(-1, 4)
    faces = np.vstack((tri, q[:, TRIANGLE].reshape(-1, 3)))
    m = trimesh.Trimesh(p, faces, process=False)
    trimesh.repair.fix_winding(m)
    if not m.is_winding_consistent or m.body_count != 1:
        raise ValueError("Inconsistent blade surface")
    if np.sum(tc.dot(m.face_normals, m.triangles_center) * m.area_faces) > 0:
        m.invert()
    normals = -np.asarray(m.vertex_normals).copy()
    tags = np.ones(len(faces), dtype="i")
    tags[len(cap) : len(cap) + len(boss)] = 2
    if split_aft_shaft:
        tags[len(cap) + len(boss) : len(w)] = 3
        tags[len(w) + 2 * len(blade_panels) :] = 3
    rim = np.flatnonzero(np.bincount(m.edges_unique_inverse) == 1)
    boundary = np.unique(m.edges_unique[rim])
    x, y, z = p[boundary].T
    if np.max(np.abs(np.abs(y) * np.cos(HALF) - z * np.sin(HALF))) > 1e-10:
        raise ValueError("Wetted wall has free edges")
    eff_aft = (2.0 if aft_hub_barrel_d is None else float(aft_hub_barrel_d)) if split_aft_shaft else aft_hub_barrel_d
    end_loc = END if eff_aft is None else np.where(x >= 0.0, float(eff_aft), END)
    nx_bound = np.sign(x) * np.maximum(np.abs(x) - end_loc, 0.0) / 4.0
    if split_aft_shaft and aft_shaft_ratio != 1.0:
        r_b, dr_b = _shaft_profile(x, aft_shaft_ratio, collar_end=aft_collar_d)
        in_fairing = (x > END) & (x <= float(eff_aft))
        nx_bound = np.where(in_fairing, -r_b * dr_b, nx_bound)
    normals[boundary] = np.column_stack((nx_bound, y, z))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    cuts = boundary[y >= -1.0e-12]
    cuts = cuts[np.argsort(p[cuts, 0])]
    heights = level.first_um * 1.0e-6 / D * np.r_[0.0, np.cumsum(level.growth ** np.arange(level.layers))]
    sheets = p + heights[:, None, None] * normals
    if split_aft_shaft and aft_shaft_ratio != 1.0:
        b_rad = np.hypot(sheets[:, boundary, 1], sheets[:, boundary, 2])
        b_ang = np.where(y < -1.0e-12, -HALF, np.where(y > 1.0e-12, HALF, 0.0))[None, :]
        sheets[:, boundary] = np.where(
            (np.abs(y) > 1.0e-12)[None, :, None],
            _cylinder(sheets[:, boundary, 0], b_rad, b_ang),
            np.stack((sheets[:, boundary, 0], np.zeros_like(b_rad), b_rad), axis=-1),
        )
    # The cylindrical boss meeting the blade at right angles limits the
    # physical height available to columns at their shared edge.
    shared = np.intersect1d(faces[tags == 1].ravel(), faces[tags == 2].ravel())
    distance = cKDTree(p[shared]).query(p)[0] * D
    root_um = 180.0 if chord_mode == "symmetric" else 275.0
    idx = distance < 0.006
    t = distance[idx] / 0.006
    extent = root_um + (level.depth_um - root_um) * t * t * (3.0 - 2.0 * t)
    low, high = np.ones(len(t)), np.full(len(t), level.growth)
    for _ in range(45):
        ratio = 0.5 * (low + high)
        short = level.first_um * (ratio**level.layers - 1) / (ratio - 1) < extent
        low[short], high[~short] = ratio[short], ratio[~short]
    depth = (
        level.first_um * 1.0e-6 / D * np.cumsum(ratio[None, :] ** np.arange(level.layers)[:, None], axis=0)
    )
    sheets[1:, idx] = p[idx] + depth[:, :, None] * normals[idx]
    facts["root_depth_um"] = root_um
    facts.update(
        quad_panels=len(blade_panels),
        triangles=len(cap),
        boss_triangles=len(boss),
        quad_area_fraction=float(
            m.area_faces[len(w) : len(w) + 2 * len(blade_panels)].sum() / m.area_faces[tags == 1].sum()
        ),
    )
    if split_aft_shaft:
        facts.update(
            shaft_quad_panels=len(shaft_quads),
            shaft_apex_triangles=len(shaft_apex),
        )
    print("O-GRID", facts["blocks"], len(q), len(w), flush=True)
    return (sheets, faces, tags, cuts, None), tri, q, facts


corners = tl.corners
hex_check = tl.hex_check


def assemble(tet, caps, wall, f, q, quad_tag=1):
    """Join the O-grid to an unchanged triangular core, with no hanging nodes.

    wall = (sheets, faces, tags, cuts, hole) in diameter units. f and q
    index the first sheet. faces = vstack((f,q[:,TRIANGLE].reshape(-1,3))).
    tags[:len(f)] identify wall triangles. tags[len(f):] equal quad_tag.
    tet and its unmodified adjacency use SI units. caps is the dimensionless
    pyramid rim returned by rm.core_boundary. Wedge and hex meridian openings
    are connected automatically. Call tl.verify on the result before export.

    The last sheet of each structured column has a pyramid below, four
    pyramids along its sides, and two tets at its outer face. All seven
    share a common apex. Each side matches one undivided quadrilateral.
    """
    x, cells, tri, nb, tags, names = tet
    sheets, faces, flags, _, _ = wall
    nl, nv = len(sheets) - 1, sheets.shape[1]
    nw, nh = len(f), len(q)
    dist, top = cKDTree(x).query(np.round(sheets[-1], 11) * rm.D)
    if dist.max() > 1e-12 or len(np.unique(top)) != nv:
        raise ValueError("Top interface vertex mismatch")
    node = np.vstack((np.arange(len(x), len(x) + nl * nv).reshape(nl, nv), top)).astype("i")
    x = np.vstack((x, sheets[:-1].reshape(-1, 3) * rm.D))
    bottom, outer = node[-2, q], node[-1, q]
    middle = np.arange(len(x), len(x) + nh, dtype="i")
    x = np.vstack((x, 0.5 * (x[bottom].mean(1) + x[outer].mean(1))))

    # Cell ordering matches write_fluent. Each pair of new tets satisfies
    # the same orientation convention as the TetGen core.
    end = np.column_stack((outer[:, TRIANGLE].reshape(-1, 3), np.repeat(middle, 2)))
    a, b, c, d = x[end].transpose(1, 0, 2)
    neg = tc.dot(np.cross(b - a, c - a), d - a) < 0
    end[neg] = end[neg][:, [1, 0, 2, 3]]
    tets = np.vstack((cells, end))
    prisms = np.concatenate((node[:-1, f], node[1:, f]), axis=2).reshape(-1, 6)
    hexa = np.concatenate((node[:-2, q], node[1:-1, q]), axis=2).reshape(-1, 8)
    # The surface indexing fixes handedness consistently around the O-blocks.
    wrong = corners(x, hexa[:nh])[:, 0] < 0
    if np.any(wrong):
        block = hexa.reshape(-1, nh, 8)
        block[:, wrong] = block[:, wrong][:, :, [0, 3, 2, 1, 4, 7, 6, 5]]
    sidebases = np.stack((bottom, bottom[:, NEXT], outer[:, NEXT], outer), axis=2)
    bases = np.concatenate((bottom[:, None, :], sidebases), axis=1)
    transition = np.column_stack((bases.reshape(-1, 4), np.repeat(middle, 5)))

    def index(start, nrows, ncols):
        return np.arange(start, start + nrows * ncols, dtype="i").reshape(nrows, ncols)

    et = index(len(cells), nh, 2)
    wi = index(len(tets), nl, nw)
    pi = index(len(tets) + len(prisms) + len(caps), nh, 5)
    hi = index(int(pi[-1, -1]) + 1, nl - 1, nh)
    nb, tags = nb.copy(), tags.copy()
    rim = rm.cap_rim(
        (
            x,
            tets,
            tri,
            nb,
            tags,
            names,
            prisms,
            np.empty((0, 4), dtype="i"),
            np.empty((0, 2), dtype="i"),
            np.empty(0, dtype="i"),
        ),
        caps,
    )
    pyramids = np.vstack((rim[10], transition))
    qrows, qnbr, qtags = [rim[7]], [rim[8]], [rim[9]]
    # Match the internal triangular interface by an exact incidence permutation.
    q_surface_tags = np.full(nh, quad_tag, dtype="i") if np.ndim(quad_tag) == 0 else np.asarray(quad_tag, dtype="i")
    if q_surface_tags.shape != (nh,) or not np.array_equal(flags[len(f) :], np.repeat(q_surface_tags, 2)):
        raise ValueError("Incorrect surface tag on structured panels")
    ids = np.flatnonzero(np.isin(tags, np.unique(flags)))
    left = np.sort(tri[ids], axis=1)
    right = np.sort(top[faces], axis=1)
    a, b = np.lexsort(left.T), np.lexsort(right.T)
    if not np.array_equal(left[a], right[b]) or not np.array_equal(tags[ids[a]], flags[b]):
        raise ValueError("TetGen changed interface triangles")
    nb[ids[a], 1] = np.r_[wi[-1], et.ravel()][b]
    tags[ids] = 0
    trows, tnbr, ttags = [tri], [nb], [tags]

    # Internal faces of the pyramid/tet transition, one patch per column.
    def links(a, b, one, two):
        trows.append(np.column_stack((a.ravel(), b.ravel(), np.repeat(middle, a.size // nh))))
        tnbr.append(np.column_stack((one.ravel(), two.ravel())))
        ttags.append(np.zeros(a.size, dtype="i"))

    links(bottom, bottom[:, NEXT], np.repeat(pi[:, 0], 4), pi[:, 1:])
    links(bottom, outer, pi[:, 1:], pi[:, [4, 1, 2, 3]])
    links(outer, outer[:, NEXT], pi[:, 1:], et[:, [0, 0, 1, 1]])
    links(outer[:, 0], outer[:, 2], et[:, 0], et[:, 1])

    # Vertical quads are shared by all blocks and all collar prisms.
    perimeter = np.vstack(
        (f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), q[:, np.column_stack((CYCLE, NEXT))].reshape(-1, 2))
    )
    unique, inv, count = np.unique(
        np.sort(perimeter, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if np.any(count > 2):
        raise ValueError("Multiple owners for a cell edge")
    order = np.argsort(inv.ravel(), kind="stable")
    start = np.r_[0, np.cumsum(count[:-1])]
    single = count == 1
    cut_y = sheets[0, unique[single], 1].mean(1)
    if np.any(np.abs(cut_y) < 1e-14):
        raise ValueError("Unexpected free edge")
    cut_tag = np.zeros(len(count), dtype="i")
    cut_tag[single] = np.where(cut_y < 0, names.index("periodic_minus") + 1, names.index("periodic_plus") + 1)
    for k in range(nl):
        lower = hi[k - 1] if k else np.full(nh, -1, dtype="i")
        upper = hi[k] if k < nl - 1 else pi[:, 0]
        qrows.append(node[k, q])
        qnbr.append(np.column_stack((upper, lower)))
        qtags.append(np.zeros(nh, dtype="i") if k else q_surface_tags)
        prev = wi[k - 1] if k else np.full(nw, -1, dtype="i")
        trows.append(node[k, f])
        tnbr.append(np.column_stack((wi[k], prev)))
        ttags.append(np.zeros(nw, dtype="i") if k else flags[:nw])
        owners = np.r_[np.repeat(wi[k], 3), np.repeat(hi[k], 4) if k < nl - 1 else pi[:, 1:].ravel()]
        adj = np.column_stack((owners[order[start]], owners[order[start + count - 1]]))
        adj[single, 1] = -1
        qrows.append(np.column_stack((node[k, unique], node[k + 1, unique[:, ::-1]])))
        qnbr.append(adj)
        qtags.append(cut_tag)
    return (
        x,
        tets,
        np.vstack(trows),
        np.vstack(tnbr),
        np.concatenate(ttags),
        names,
        prisms,
        np.vstack(qrows),
        np.vstack(qnbr),
        np.concatenate(qtags),
        pyramids,
        hexa,
    )


def layer_transition(mesh, wall, level, core_count):
    """Measure actual center distances across the tet-to-transition faces."""
    x, tets, tri, nb, _, _, wedges = mesh[:7]
    idx = np.flatnonzero(
        (nb[:, 0] < core_count) & (nb[:, 1] >= core_count) & (nb[:, 1] < len(tets) + len(wedges))
    )
    if len(idx) != len(wall[1]):
        raise ValueError("Incomplete layer transition")
    n0, n1 = nb[idx].T
    outer = x[tets[n0]].mean(1)
    inner = np.zeros_like(outer)
    cap = n1 < len(tets)
    inner[cap] = x[tets[n1[cap]]].mean(1)
    inner[~cap] = x[wedges[n1[~cap] - len(tets)]].mean(1)
    a, b, c = x[tri[idx]].transpose(1, 0, 2)
    norm = np.cross(b - a, c - a)
    norm /= np.linalg.norm(norm, axis=1)[:, None]
    dt, dp = tc.dot(outer - a, norm), tc.dot(a - inner, norm)
    if min(dt.min(), dp.min()) <= 0:
        raise ValueError("Nonpositive layer transition height")
    height = np.linalg.norm(wall[0][-1] - wall[0][0], axis=1) * D
    step = level.first_um * 1e-6 * level.growth ** (level.layers - 1)
    return dict(
        min_depth_m=float(height.min()),
        max_depth_m=float(height.max()),
        nominal_last_layer_m=step,
        nominal_last_hex_m=step / level.growth,
        median_tet_offset_m=float(np.median(dt)),
        median_transition_offset_m=float(np.median(dp)),
        median_offset_ratio=float(np.median(dt / dp)),
        p95_offset_ratio=float(np.quantile(dt / dp, 0.95)),
        transition_faces=int(cap.sum()),
        prism_faces=int((~cap).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", choices=LEVELS)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--chord-mode",
        default="baseline",
        choices=("baseline", "symmetric"),
        help="Optional chordwise parameterization mode (default: baseline).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional isolated target folder for grid.msh and mesh_check.json.",
    )
    parser.add_argument(
        "--aft-hub-barrel-d",
        type=float,
        default=None,
        help="Optional downstream cylindrical hub barrel half-length in D units (default: 0.146).",
    )
    parser.add_argument(
        "--split-aft-shaft",
        action="store_true",
        help="Separate rotating hub_wall (x <= +0.146D) from centered stationary shaft_wall (x > +0.146D).",
    )
    parser.add_argument(
        "--aft-shaft-ratio",
        type=float,
        default=None,
        help="Optional stationary shaft-to-boss radius ratio r_shaft/r_boss in [0.5, 1.0] (e.g. 0.75 for ITTC 7.5-02-03-02.1).",
    )
    parser.add_argument(
        "--aft-collar-d",
        type=float,
        default=None,
        help="Optional axial end x/D of full-radius aft boss collar before the <10 deg fairing starts (default: 0.146).",
    )
    parser.add_argument(
        "--use-baseline-levels",
        action="store_true",
        help="Use asymptotic LEVELS O-grid counts even with --split-aft-shaft.",
    )
    args = parser.parse_args()
    if args.aft_shaft_ratio is not None:
        if not args.split_aft_shaft:
            parser.error("--aft-shaft-ratio requires --split-aft-shaft.")
        if not (0.5 <= args.aft_shaft_ratio <= 1.0):
            parser.error("--aft-shaft-ratio must lie in [0.5, 1.0].")
    if args.aft_collar_d is not None:
        if not args.split_aft_shaft or args.aft_shaft_ratio is None:
            parser.error("--aft-collar-d requires --split-aft-shaft and --aft-shaft-ratio.")
        if not (END <= args.aft_collar_d <= 1.0):
            parser.error("--aft-collar-d must lie in [0.146, 1.0].")
    shaft_ratio = 1.0 if args.aft_shaft_ratio is None else float(args.aft_shaft_ratio)
    collar_end = END if args.aft_collar_d is None else float(args.aft_collar_d)
    if args.split_aft_shaft and args.aft_hub_barrel_d is None:
        args.aft_hub_barrel_d = 2.0
    if args.aft_hub_barrel_d is not None and not (END <= args.aft_hub_barrel_d <= 4.0):
        parser.error("--aft-hub-barrel-d must lie in [0.146, 4.0].")
    level_table = (
        LEVELS
        if (not args.split_aft_shaft or args.use_baseline_levels)
        else OPENWATER_SHAFT_LEVELS
    )
    level = level_table[args.level]
    start = time.perf_counter()
    folder = args.output_dir if args.output_dir is not None else DEST / ("p-structured-" + args.level)
    target = folder / "grid.msh"
    if not args.check:
        if target.exists():
            raise FileExistsError(target)
        disk_probe = folder.anchor or DEST.parent
        if shutil.disk_usage(disk_probe).free < 2_000_000_000:
            raise RuntimeError("Insufficient disk space")
    wall, f, q, facts = wall_grid(
        level,
        chord_mode=args.chord_mode,
        aft_hub_barrel_d=args.aft_hub_barrel_d,
        split_aft_shaft=args.split_aft_shaft,
        aft_shaft_ratio=shaft_ratio,
        aft_collar_d=collar_end,
    )
    if args.chord_mode != "baseline":
        facts["chord_mode"] = args.chord_mode
    if args.aft_hub_barrel_d is not None:
        facts["aft_hub_barrel_d"] = float(args.aft_hub_barrel_d)
    if args.aft_shaft_ratio is not None:
        facts["aft_shaft_ratio"] = shaft_ratio
        if args.aft_collar_d is not None:
            facts["aft_collar_d"] = collar_end
        facts["fairing_max_slope_deg"] = float(
            np.degrees(np.arctan((1.0 - shaft_ratio) * HUB / (0.200 * (1.0 - 0.18))))
        )
    tet, switches, quality, caps = (
        rm.tetra_core(level, wall, True)
        if args.aft_hub_barrel_d is None
        else _tetra_core_with_shaft(level, wall, float(args.aft_hub_barrel_d), shaft_ratio=shaft_ratio)
    )
    quad_tag_arg = (
        np.r_[
            np.ones(facts["quad_panels"], dtype="i"),
            np.full(facts["shaft_quad_panels"], 3, dtype="i"),
        ]
        if args.split_aft_shaft
        else 1
    )
    mesh = assemble(tet, caps, wall, f, q, quad_tag=quad_tag_arg)
    receipt = tl.verify(mesh)
    facts["scaled_corner_jacobian"] = receipt.pop("scaled_corner_jacobian")
    extra_meta = {}
    if args.split_aft_shaft:
        x_m, _, tri_m, _, ttags_m, names_m, _, quad_m, _, qtags_m = mesh[:10]
        stag = names_m.index("shaft_wall") + 1
        q_pts = x_m[quad_m[qtags_m == stag]]
        t_pts = x_m[tri_m[ttags_m == stag]]
        if len(q_pts) != facts["shaft_quad_panels"] or len(t_pts) != facts["shaft_apex_triangles"]:
            raise ValueError("Exported shaft_wall panel count mismatch")
        offsets = []
        if len(q_pts):
            nq = np.cross(q_pts[:, 2] - q_pts[:, 0], q_pts[:, 3] - q_pts[:, 1])
            nq /= np.linalg.norm(nq, axis=1)[:, None]
            tq = np.cross(np.array([1.0, 0.0, 0.0]), q_pts.mean(axis=1))
            offsets.append(float(np.max(np.abs(tc.dot(nq, tq)))))
        if len(t_pts):
            nt = np.cross(t_pts[:, 1] - t_pts[:, 0], t_pts[:, 2] - t_pts[:, 0])
            nt /= np.linalg.norm(nt, axis=1)[:, None]
            tt = np.cross(np.array([1.0, 0.0, 0.0]), t_pts.mean(axis=1))
            offsets.append(float(np.max(np.abs(tc.dot(nt, tt)))))
        max_shaft_speed = float(2.0 * np.pi * RIG.rps * max(offsets, default=0.0))
        if max_shaft_speed >= 1.0e-7:
            raise ValueError(f"Non-tangential stationary shaft frame motion: {max_shaft_speed} m/s")
        extra_meta["max_shaft_grid_normal_m_s"] = max_shaft_speed
    study_name = (
        ("p4119-ittc-stepped-shaft" if shaft_ratio < 1.0 else "p4119-openwater-shaft")
        if args.split_aft_shaft
        else "p4119-structured"
    )
    receipt.update(
        study=study_name,
        **extra_meta,
        level=args.level,
        code=RIG.code,
        D_m=D,
        rig=asdict(RIG),
        sector_multiplier=RIG.blades,
        sector_angle_deg=360.0 / RIG.blades,
        rotation_axis=[-1, 0, 0],
        origin_m=[0, 0, 0],
        source_sha256=hashlib.sha256(Path(ref.__file__).read_bytes()).hexdigest(),
        units_per_m=1,
        layer_count=level.layers,
        first_layer_m=level.first_um * 1e-6,
        growth=level.growth,
        total_thickness_m=level.depth_um * 1e-6,
        resolution=asdict(level),
        tetrahedral_core=quality,
        switches=switches,
        tetgen=tetgen.__version__,
        x_inlet_m=rm.X0 * D,
        x_outlet_m=rm.X1 * D,
        radius_m=rm.RADIUS * D,
        finite_te_m_at_07R=float(
            np.ptp(ref.section_offsets(0.7, 1.0)) * ref.station_data(0.7)["c_over_D"] * D
        ),
        structured=facts,
        periodic=rm.periodic_checks(mesh),
        outer_slip=rm.rim_check(mesh[:10] + (mesh[10][: len(caps)],)),
        layer_transition=layer_transition(mesh, wall, level, len(tet[1])),
        limitations=(
            "O-grid on the blade with prism joins, tip and boss. "
            "One transition layer of pyramids and tets. Signed volumes use face centroid fans. "
            "Geometric cosines and sampled Jacobians require solver mesh checks."
        ),
    )
    print(
        "CHECKED",
        receipt["cells"],
        receipt["hexahedra"],
        facts["scaled_corner_jacobian"],
        receipt["orthogonality_cosine"],
        receipt["periodic"],
        flush=True,
    )
    if not args.check:
        folder.mkdir(exist_ok=True, parents=True)
        tmp = folder / "grid.tmp"
        tc.write_fluent(tmp, *mesh)
        with tmp.open("rb") as stream:
            receipt["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        receipt["peak_rss_MB"] = round(psutil.Process().memory_info().peak_wset / 1e6, 2)
        receipt["elapsed_s"] = time.perf_counter() - start
        data = json.dumps(receipt, indent=2, allow_nan=False)
        tmp.rename(target)
        (folder / "mesh_check.json").write_text(data, encoding="utf8")
        print("READY", target, receipt["peak_rss_MB"], flush=True)


if __name__ == "__main__":
    main()
