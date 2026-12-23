r"""Controlled P4119 and Ka 4-70 sector meshes, made offline. No Fluent launch.

Use the Windows environment and isolated wheels described in tet_check.py.
Install meshpy==2026.1.1 into the same optional directory with --no-deps.
From MaritimeStudio use python tools/refine_mesh.py LEVEL [--quad] [--check].
Coarse, medium and fine are the baseline P4119 study (lowercase arguments).
Separate sensitivity levels layer and le use a thicker medium prism stack.
The latter also refines the nose locally. ka470 and ka470-deep use a
90° ducted sector. --quad adds one pyramid under each outside quadrilateral.
--check runs all validations without storing a grid or launching a solver.
The source dimensions, blade sections and finite edge are reevaluated at
each resolution. The two meridians are paired by rotating periodic_minus
120 (P4119) or 90 (Ka 4-70) degrees about -X, and need a rotational periodic pair in the solver.
Results from this sector must be multiplied by blade count before normalization.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import tet_check as tc
import tet_layers as tl

_JOB = tc.memory_guard() if __name__ == "__main__" else None

import numpy as np
import meshpy.triangle as tr
import psutil
from scipy.optimize import brentq
from scipy.spatial import cKDTree
import tetgen
import trimesh

from hullres.blade import p4119_reference as ref
from hullres.blade.benchmark_domain import RIGS, _cylinder

DEST = tc.ROOT.parent / "validation43"
KA = False
X0, X1, RADIUS = -4.0, 8.0, 5.0
RIG = RIGS["p4119"]
D = RIG.diameter
HALF = np.pi / RIG.blades
HUB = RIG.hub_ratio / 2
END = 0.146
WIDTH = 2 * HALF


@dataclass(frozen=True)
class Level:
    radial: int
    chord: int
    hub_angle: int
    far_angle: int
    layers: int
    first_um: float
    steiner: int
    depth_um: float = 128.0
    nose: bool = False
    duct_scale: float = 1.0

    @property
    def far(self):
        return RADIUS * WIDTH / self.far_angle

    @property
    def scale(self):
        return self.far_angle / 34 if not KA else 1.45 * self.duct_scale

    @property
    def growth(self):
        return brentq(
            lambda q: self.first_um * sum(q**j for j in range(self.layers)) - self.depth_um, 1.0, 1.5
        )


LEVELS = {
    "coarse": Level(39, 66, 16, 41, 13, 2.54, 40000),
    "medium": Level(49, 82, 20, 51, 17, 2.02, 78000),
    "fine": Level(61, 102, 25, 64, 21, 1.62, 145000),
    "layer": Level(49, 82, 20, 51, 29, 2.02, 78000, 1800.0),
    "le": Level(49, 82, 20, 51, 29, 2.02, 78000, 1800.0, nose=True),
    "ka470": Level(67, 67, 13, 30, 16, 2.1, 108000),
    # Same nominal prism depth, 1 mm clearance, 19A curve and centered quad rim.
    "ka470-coarse": Level(42, 42, 8, 19, 12, 3.36, 31000, 340.0, duct_scale=0.625),
    "ka470-medium": Level(53, 53, 10, 24, 15, 2.66, 58500, 340.0, duct_scale=0.79),
    "ka470-fine": Level(67, 67, 13, 30, 19, 2.1, 108000, 340.0),
    "ka470-superfine": Level(79, 79, 15, 35, 22, 1.79, 162000, 340.0, duct_scale=1.175),
    "ka470-deep": Level(67, 67, 13, 30, 19, 2.1, 108000, 340.0),
}


def select_ka():
    global ref, RIG, D, HALF, HUB, END, WIDTH, KA, X0, X1, RADIUS
    from hullres.blade import ka470_reference as ref

    KA = True
    RIG = RIGS["ka470"]
    D, HALF, HUB, END = RIG.diameter, np.pi / RIG.blades, RIG.hub_ratio / 2, 0.16
    WIDTH = 2 * HALF
    X0, X1, RADIUS = -10.0, 15.0, 7.5


def zipper(a, b):
    """Connect two open polylines, allowing angular and chord counts to vary."""
    out = []
    i = j = 0
    na, nb = len(a) - 1, len(b) - 1
    while i < na or j < nb:
        if j == nb or i < na and (2 * i + 1) * nb <= (2 * j + 1) * na:
            out.append([a[i], b[j], a[i + 1]])
            i += 1
        else:
            out.append([a[i], b[j], b[j + 1]])
            j += 1
    return np.array(out)


def planar(ring, h, hole=None, refine=None):
    """Constrained planar triangulation with immutable interface segments."""
    info = tr.MeshInfo()
    vertices = list(ring)

    def cycle(start, size):
        return [(start + i, start + (i + 1) % size) for i in range(size)]

    facets = cycle(0, len(ring))
    if hole is not None:
        info.set_holes([hole.mean(axis=0)])
        facets += cycle(len(ring), len(hole))
        vertices += list(hole)
    info.set_points(vertices)
    info.set_facets(facets)
    mesh = tr.build(
        info, max_volume=0.55 * h * h, min_angle=24, refinement_func=refine, allow_boundary_steiner=False
    )
    return np.asarray(mesh.points)[np.asarray(mesh.elements)]


def nose_arc(r, xi, angle=30.0):
    """Resolve the section nose in sqrt(x/c), the analytic profile variable."""

    def turn(s):
        hi, lo = ref.section_offsets(r, s)
        return np.degrees(np.arctan2(s, hi) + np.arctan2(s, -lo))

    # The two last finite rows meet a single apex. A uniform turn limit
    # here folds the thick prisms around micron-scale panels at the tip.
    if r > 0.99:
        angle = np.interp(r, [0.99343, 0.99630, 0.99836, 0.99959], [30, 30, 90, 150])
    if turn(xi[1]) <= angle:
        return xi
    start = np.sqrt(brentq(lambda s: turn(s) - angle, 1.0e-10, xi[1], xtol=1.0e-14))
    # Rejoin the unmodified section at its third chord station.
    span = np.sqrt(xi[3]) / start
    count = max(3, int(round(np.log1p(0.4 * span) / np.log(1.4))))
    q = brentq(lambda value: np.sum(value ** np.arange(count)) - span, 0.6, 2.0)
    front = start * np.cumsum(q ** np.arange(count - 1))
    return np.r_[0.0, front**2, xi[3:]]


def nose_strip(rows, coordinates, radii, side):
    """Refine the leading panels spanwise while retaining the back of the blade."""
    faces = []
    for i, (a, b) in enumerate(zip(rows, rows[1:])):
        r0, r1 = radii[i : i + 2]
        if r0 < 0.62 or r1 > 0.997:
            faces.append(zipper(a, b))
            continue
        counts = [5, 5, 4, 3, 2, 1] if r0 < 0.85 else [9, 9, 8, 6, 4, 2, 1]
        columns = []
        for j, segments in enumerate(counts):
            if segments == 1:
                columns.append(np.array([a[j], b[j]]))
                continue
            t = np.arange(1, segments) / segments
            r = (1.0 - t) * r0 + t * r1
            x0, x1 = coordinates[i][j], coordinates[i + 1][j]
            xi = ((1.0 - t) * np.sqrt(x0) + t * np.sqrt(x1)) ** 2
            props = ref.station_data(r)
            c = props["c_over_D"]
            phi = np.arctan(props["P_over_D"] / (np.pi * r))
            y = c * ref.section_offsets(r, xi)[side]
            s = (xi - 0.5) * c
            x = s * np.sin(phi) - y * np.cos(phi)
            angle = -2 * (s * np.cos(phi) + y * np.sin(phi)) / r
            columns.append(np.vstack((a[j], _cylinder(x, r / 2, angle), b[j])))
        faces.extend(zipper(p, q) for p, q in zip(columns, columns[1:]))
        last = len(counts) - 1
        faces.append(zipper(a[last:], b[last:]))
    return faces


def blade(level):
    """Preserve foil side values and all edge nodes, including nonzero TE."""
    beta = np.linspace(0.0, np.pi / 2, level.radial + 1)
    radius = RIG.hub_ratio + (1 - RIG.hub_ratio) * np.sin(beta)
    if KA:
        u = np.linspace(0.0, 1.0, level.radial + 1)
        radius = RIG.hub_ratio + (1.0 - RIG.hub_ratio) * (0.27 * u + 0.73 * np.sin(np.pi / 2 * u))
    stations = ref.station_data(radius)
    upper, lower, te, coordinates = [], [], [], []
    for r, c, pd, deg in zip(
        radius if KA else radius[:-1], stations["c_over_D"], stations["P_over_D"], stations["skew_deg"]
    ):
        n = max(3, int(round(level.chord * c / 0.4622)))
        u = np.linspace(0.0, 1.0, n + 1)
        xi = 0.5 * (1.0 - np.cos(np.pi * u)) - 0.42 * u**4 * (1 - u)
        if KA:
            xi = 0.49 * (1.0 - np.cos(np.pi * u)) + 0.02 * u - 0.03 * u**5 * (1.0 - u)
        if level.nose:
            xi = nose_arc(r, xi)
        coordinates.append(xi)
        hi, lo = ref.section_offsets(r, xi)
        phi = math.atan(pd / (np.pi * r))
        s = (xi - 0.5) * c

        def surface(y):
            x = s * np.sin(phi) - c * y * np.cos(phi)
            angle = -2 * (s * np.cos(phi) + c * y * np.sin(phi)) / r
            if KA:
                angle -= np.radians(deg)
                x += 0.5 * r * np.radians(deg) * np.tan(phi)
            return _cylinder(x, r / 2, angle)

        upper.append(surface(hi))
        lower.append(surface(lo))
        te.append(np.array([upper[-1][-1], lower[-1][-1]]))
    root = np.vstack([upper[0], lower[0][-2:0:-1] if KA else lower[0][:0:-1]])
    footprint = np.column_stack((root[:, 0], HUB * np.arctan2(root[:, 1], root[:, 2])))
    faces = []
    if KA:
        cap = zipper(upper[-1], lower[-1])
        area2 = np.linalg.norm(np.cross(cap[:, 1] - cap[:, 0], cap[:, 2] - cap[:, 0]), axis=1)
        faces.append(cap[area2 > 1e-14])
    for side, sections in enumerate((upper, lower) if KA else (upper, lower, te)):
        if not KA:
            sections.append(np.array([[0.0, 0.0, 0.5]]))
        if level.nose and side < 2:
            faces.extend(nose_strip(sections, coordinates, radius, side))
        else:
            faces.extend(zipper(a, b) for a, b in zip(sections, sections[1:]))
    return np.vstack(faces), footprint


def hub(level, root):
    """Constrained hub perforation, matching meridians and 2:1 ellipsoid caps."""
    h = WIDTH * HUB / level.hub_angle
    nx = int(round(2 * END / h))
    x = np.linspace(-END, END, nx + 1)
    arc = np.linspace(-HALF, HALF, level.hub_angle + 1) * HUB
    ring = np.array(
        [(u, arc[0]) for u in x[:-1]]
        + [(x[-1], v) for v in arc[:-1]]
        + [(u, arc[-1]) for u in x[:0:-1]]
        + [(x[0], v) for v in arc[:0:-1]]
    )
    tri = planar(ring, h, root)
    pieces = [_cylinder(tri[:, :, 0], HUB, tri[:, :, 1] / HUB)]
    ncap = max(6, int(round(0.24 / h)))
    for sign in (-1.0, 1.0):
        rings = []
        for a in np.linspace(0.0, np.pi / 2, ncap + 1):
            x0, r = sign * (END + 2 * HUB * np.sin(a)), HUB * np.cos(a)
            n = max(2, int(round(level.hub_angle * np.cos(a))))
            rings.append(_cylinder(x0, r, np.linspace(-HALF, HALF, n + 1)))
        rings[-1] = np.array([[sign * (END + 2 * HUB), 0.0, 0.0]])
        pieces.extend(zipper(a, b) for a, b in zip(rings, rings[1:]))
    return np.vstack(pieces)


def deep_layers(level, sheets, f, tags, normals):
    """Resolve the concave boss intersection with shorter local columns.

    At the blade root the offset hub rolls through the blade when extrapolated
    1.8 mm along the averaged normals. Smoothly taper over 6 mm from the shared
    edge. Keep first-layer thickness and the medium surface exactly unchanged.
    """
    p = sheets[0]
    root = np.intersect1d(f[tags == 1].ravel(), f[tags == 2].ravel())
    distance_mm = cKDTree(p[root]).query(p)[0] * D * 1e3
    mask = distance_mm < 6.0
    w = distance_mm[mask] / 6.0
    total = 500.0 + (level.depth_um - 500.0) * w * w * (3.0 - 2.0 * w)
    upper, lower = np.full(len(w), level.growth), np.ones(len(w))
    for _ in range(44):
        q = 0.5 * (upper + lower)
        short = level.first_um * ((q**level.layers - 1) / (q - 1)) < total
        lower[short] = q[short]
        upper[~short] = q[~short]
    steps = q[None, :] ** np.arange(level.layers)[:, None]
    heights = level.first_um * 1e-6 / D * np.cumsum(steps, axis=0)
    sheets[2:, mask] = p[mask] + heights[1:, :, None] * normals[mask]


def transition(mesh, wall, level):
    """Face-normal center offsets on each side of the outermost prism sheet."""
    x, cells, tri, nb, _, _, prisms = mesh[:7]
    nt = len(cells)
    idx = np.flatnonzero((nb[:, 0] < nt) & (nb[:, 1] >= nt) & (nb[:, 1] < nt + len(prisms)))
    a, b, c = x[tri[idx]].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1)[:, None]
    cp = x[prisms[nb[idx, 1] - nt]].mean(axis=1)
    ct = x[cells[nb[idx, 0]]].mean(axis=1)
    dp, dt = tc.dot(n, a - cp), tc.dot(n, ct - a)
    if len(idx) != len(wall[1]) or min(dp.min(), dt.min()) <= 0:
        raise ValueError("Invalid transition between prisms and tets")
    depth = np.linalg.norm(wall[0][-1] - wall[0][0], axis=1) * D
    return dict(
        min_depth_m=float(np.min(depth)),
        max_depth_m=float(np.max(depth)),
        nominal_last_layer_m=level.first_um * 1e-6 * level.growth ** (level.layers - 1),
        median_tet_offset_m=float(np.median(dt)),
        median_prism_offset_m=float(np.median(dp)),
        median_offset_ratio=float(np.median(dt / dp)),
        p95_offset_ratio=float(np.quantile(dt / dp, 0.95)),
    )


def build_wall(level):
    surf, root = blade(level)
    boss = hub(level, root)
    pts, idx = np.unique(np.round(np.vstack([surf, boss]).reshape(-1, 3), 13), axis=0, return_inverse=True)
    m = trimesh.Trimesh(pts, idx.reshape(-1, 3), process=False)
    trimesh.repair.fix_winding(m)
    if not m.is_winding_consistent or m.body_count != 1:
        raise ValueError("Rotor is not a consistent sector")
    if np.sum(tc.dot(m.face_normals, m.triangles_center) * m.area_faces) > 0:
        m.invert()
    faces = np.asarray(m.faces)
    normals = -np.array(m.vertex_normals)
    tags = np.where(np.arange(len(faces)) < len(surf), 1, 2).astype("i")
    # Only the hub intersects the sector cuts. At each cut use the exact
    # meridian normal, avoiding the one-sided average across the open rim.
    rim = np.flatnonzero(np.bincount(m.edges_unique_inverse) == 1)
    boundary = np.unique(m.edges_unique[rim])
    x, y, z = pts[boundary].T
    if np.max(np.abs(np.abs(y) * np.cos(HALF) - z * np.sin(HALF))) > 1e-10:
        raise ValueError("Unexpected free edge on a wetted wall")
    normals[boundary] = np.column_stack((np.sign(x) * np.maximum(np.abs(x) - END, 0.0) / 4.0, y, z))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    cuts = boundary[y >= -1e-12]
    cuts = cuts[np.argsort(pts[cuts, 0])]
    heights = level.first_um * 1e-6 / D * np.r_[0.0, np.cumsum(level.growth ** np.arange(level.layers))]
    sheets = pts[None, :, :] + heights[:, None, None] * normals
    if level.depth_um > 128.0 and not KA:
        deep_layers(level, sheets, faces, tags, normals)
    print("WALL", len(surf), len(boss), len(cuts), "layer growth", level.growth, flush=True)
    return sheets, faces, tags, cuts, None


def _scaled_rounded_nozzle_profile(scale: float):
    """Evaluate the analytical 19A rounded section at scaled station density (scale > 1)."""
    from scipy.interpolate import CubicSpline, PchipInterpolator

    angle = math.radians(8 + 49 / 60)
    radius = 0.0378 / 2
    cx = 1.0 - radius
    slope = -math.tan(angle)
    cy = 0.2080 + slope * (cx - 0.05) - radius / math.cos(angle)

    x0 = 0.95
    y0 = float(ref._INNER(math.sqrt(x0)))
    m0 = float(ref._INNER(math.sqrt(x0), 1)) / (2 * math.sqrt(x0))

    def contact_residual(theta):
        dx = cx + radius * math.sin(theta) - x0
        dy = cy - radius * math.cos(theta) - y0
        return 2 * dy - dx * (m0 + math.tan(theta))

    theta = brentq(contact_residual, 0.0, math.pi / 4)
    contact_x = cx + radius * math.sin(theta)
    curvature_term = 0.5 * (math.tan(theta) - m0) / (contact_x - x0)

    nose_dydz = math.sqrt(0.0557)
    z = np.sqrt(ref._X_L[:11])
    inlet = CubicSpline(z, ref._INNER(z), bc_type=((1, -nose_dydz), (1, 0.0)))
    lip = CubicSpline(z[:4], ref._OUTER(z[:4]), bc_type=((1, nose_dydz), (1, 2 * z[3] * slope)))

    def samples(stations, counts):
        scaled = [max(1, round(c * scale)) for c in counts]
        index = np.cumsum([0, *scaled])
        return PchipInterpolator(index, np.sqrt(stations))(np.arange(index[-1]))

    zi = samples(
        np.r_[ref._X_L[:-1], 0.9805, contact_x],
        [7, 3, 4, 3, 3, 4, 4, 4, 3, 6, 6, 6, 6, 6, 6, 4, 5, 2],
    )
    xi = zi**2
    yi = np.where(xi < 0.4, inlet(zi), ref._INNER(zi))
    dx = xi - x0
    yi = np.where(xi > x0, y0 + dx * (m0 + curvature_term * dx), yi)
    zo = samples(ref._X_L[:4], [8, 5, 4])

    n_arc1 = max(2, round(9 * scale))
    n_arc2 = max(2, round(10 * scale)) + 1
    arc = np.r_[
        np.linspace(theta - math.pi / 2, 0.0, n_arc1, endpoint=False),
        np.linspace(0.0, math.pi / 2 - angle, n_arc2),
    ]
    xa, ya = cx + radius * np.cos(arc), cy + radius * np.sin(arc)
    n_line = max(2, round(58 * scale))
    i = np.arange(n_line)
    rate = 1.23 ** (1.0 / scale)
    steps = np.minimum(1.0, np.minimum((0.16 / scale) * rate**i, (0.48 / scale) * rate ** i[::-1]))
    line = xa[-1] + (0.05 - xa[-1]) * np.cumsum(steps) / steps.sum()
    x = np.r_[xi, xa, line, zo[:0:-1] ** 2]
    y = np.r_[yi, ya, 0.2080 + slope * (line - 0.05), lip(zo[:0:-1])]
    return ref.LENGTH_OVER_D * x, 0.5 + ref.GAP_OVER_D + ref.LENGTH_OVER_D * y


def with_nozzle(level, wall, *, circumferential=None, profile=None):
    """Offset the closed 19A section meridian without changing its wall stations."""
    rotor, faces, tags, cuts, _ = wall
    if profile is not None:
        x, r = profile
    elif level.duct_scale > 1.0:
        x, r = _scaled_rounded_nozzle_profile(level.duct_scale)
    else:
        x, r = ref.rounded_nozzle_profile()
    # Restrict the master curve to a subset of its stations. Keep the
    # endpoints, tangent contacts, throat limits and extrema on all levels.
    if level.duct_scale < 1.0:
        anchors = np.array([0, *np.cumsum([7, 3, 4, 3, 3, 4, 4, 4, 3, 6, 6, 6, 6, 6, 6, 4, 5, 2])])
        anchors = np.unique(
            np.r_[
                anchors,
                anchors[-1] + 9,
                anchors[-1] + 19,
                anchors[-1] + 77,
                len(x) - 13,
                len(x) - 8,
                len(x),
                np.argmax(x),
                np.argmin(r),
                np.argmax(r),
            ]
        )
        ids = np.concatenate(
            [
                np.rint(np.linspace(a, b, max(1, round((b - a) * level.duct_scale)), endpoint=False)).astype(
                    int
                )
                for a, b in zip(anchors, anchors[1:])
            ]
        )
        x, r = x[ids], r[ids]
    x = x - ref.ROTOR_FROM_LE_OVER_D
    curve = np.column_stack((x, r))
    edges = np.roll(curve, -1, axis=0) - curve
    edges /= np.linalg.norm(edges, axis=1)[:, None]
    tangent = edges + np.roll(edges, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    heights = level.first_um * 1e-6 / D * np.r_[0.0, np.cumsum(level.growth ** np.arange(level.layers))]
    sections = curve[None, :, :] + heights[:, None, None] * normal
    if np.min(sections[-1, :, 1]) <= 0.5 + heights[-1]:
        raise ValueError("Tip and nozzle layers overlap")
    # Tight, constant angular spacing at the throat controls the reduction of
    # the gap due to piecewise planar inner wall facets.
    n = np.rint(
        level.duct_scale
        * (
            67
            + 13 * np.clip((np.abs(x) - 0.21) / 0.03, 0.0, 1.0)
            + 28 * np.exp(-(((r - 0.504) / 0.04) ** 4) - (x / 0.17) ** 6)
        )
    ).astype(int)
    if circumferential is not None:
        if circumferential < 8:
            raise ValueError("Insufficient quadrilateral stations")
        n.fill(circumferential)
    rings, indices = [], []
    first = 0
    for i, ni in enumerate(n):
        angle = np.linspace(-HALF, HALF, ni + 1)
        rings.append(_cylinder(sections[:, i, 0, None], sections[:, i, 1, None], angle))
        indices.append(np.arange(first, first + ni + 1))
        first += ni + 1
    sheets = np.concatenate(rings, axis=1)
    if circumferential is not None:
        a = np.asarray(indices)
        b = np.roll(a, -1, axis=0)
        q = np.stack((a[:, :-1], a[:, 1:], b[:, 1:], b[:, :-1]), axis=-1).reshape(-1, 4)
        q += rotor.shape[1]
        tri = q[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
        return (
            np.concatenate((rotor, sheets), axis=1),
            np.vstack((faces, tri)),
            np.r_[tags, np.full(len(tri), 3, dtype="i")],
            cuts,
            sections[-1],
        ), q
    tri = np.vstack([zipper(a, b) for a, b in zip(indices, indices[1:] + indices[:1])])
    m = trimesh.Trimesh(sheets[0], tri, process=False)
    trimesh.repair.fix_winding(m)
    if not m.is_winding_consistent or m.body_count != 1:
        raise ValueError("Inconsistent nozzle panel winding")
    if np.sum(tc.dot(m.face_normals, m.triangles_center) * m.area_faces) > 0:
        m.invert()
    print("NOZZLE", len(m.faces), len(x), flush=True)
    return (
        np.concatenate((rotor, sheets), axis=1),
        np.vstack((faces, np.asarray(m.faces) + rotor.shape[1])),
        np.r_[tags, np.full(len(m.faces), 3, dtype="i")],
        cuts,
        sections[-1],
    )


def ring(x, r, level):
    if r < 1e-12:
        return np.array([[x, 0.0, 0.0]])
    n = max(2, int(round(level.far_angle * r / RADIUS)))
    return _cylinder(x, r, np.linspace(-HALF, HALF, n + 1))


def pyramid_rim(rings):
    """Planar quadrilateral rim panels, each backed by a single pyramid.

    An axial extrusion of the full angular edge places the centroid on the
    normal bisector. Thus the frame rotation at its centroid is tangential
    even on a coarse polygon. Base edges remain on the periodic cuts.
    """
    grid = np.stack(rings)
    panels = np.stack((grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]), axis=2)
    panels = panels.reshape(-1, 4, 3)
    apex = panels.mean(axis=1)
    radius = np.linalg.norm(apex[:, 1:], axis=1)
    dx = np.linalg.norm(panels[:, 1] - panels[:, 0], axis=1)
    da = np.linalg.norm(panels[:, 2] - panels[:, 1], axis=1)
    apex[:, 1:] *= (1.0 - 0.48 * np.minimum(dx, da) / radius)[:, None]
    return np.concatenate((panels, apex[:, None, :]), axis=1)


def cap_rim(mesh, points):
    """Attach the four exposed tet-core triangles to each outside pyramid."""
    x, cells, tri, nbr, tags, names, wedges, quad, qnbr, qtags = mesh
    tag = names.index("outer_slip") + 1
    base = np.flatnonzero(tags == tag)
    dist, ids = cKDTree(x).query(np.round(points, 11) * D)
    if dist.max() > 1e-12 or len(base) != 4 * len(ids):
        raise ValueError("Pyramid interface was changed by the core mesh")
    sides = ids[:, [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]].reshape(-1, 3)
    left, right = np.sort(tri[base], axis=1), np.sort(sides, axis=1)
    a, b = np.lexsort(left.T), np.lexsort(right.T)
    if not np.array_equal(left[a], right[b]) or np.any(nbr[base, 1] != -1):
        raise ValueError("Pyramid side connectivity changed")
    indices = len(cells) + len(wedges) + np.arange(len(ids), dtype="i")
    nbr[base[a], 1] = indices[b // 4]
    tags[base] = 0
    quad = np.vstack((quad, ids[:, :4].astype("i")))
    qnbr = np.vstack((qnbr, np.column_stack((indices, np.full_like(indices, -1)))))
    qtags = np.r_[qtags, np.full_like(indices, tag)]
    return x, cells, tri, nbr, tags, names, wedges, quad, qnbr, qtags, ids


def rim_check(mesh):
    """Check the actual frame velocity against every exported rim face."""
    x, _, _, _, tags, names, _, quad, _, qtags, pyramids = mesh
    tag = names.index("outer_slip") + 1
    pts = x[quad[qtags == tag]]
    if np.any(tags == tag) or len(pts) != len(pyramids):
        raise ValueError("Farfield was not fully replaced by quads")
    normal = np.cross(pts[:, 2] - pts[:, 0], pts[:, 3] - pts[:, 1])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    radius = pts.mean(axis=1)
    tangent = np.cross(np.array([1.0, 0.0, 0.0]), radius)
    offset = np.max(np.abs(tc.dot(normal, tangent)))
    if offset > 1e-9:
        raise ValueError("Rotational velocity not tangent at outer panel centers")
    return dict(quads=len(pts), max_abs_rotation_normal_per_rad_s_m=float(offset))


def core_boundary(level, wall, quad_rim=False):
    sheets, f, tags, cuts, hole = wall
    rim = sheets[-1, cuts]
    curve = np.column_stack((rim[:, 0], np.hypot(rim[:, 1], rim[:, 2])))
    sheet = sheets[-1][f]
    data = dict(blade_wall=sheet[tags == 1], hub_wall=sheet[tags == 2])
    if hole is not None:
        data["nozzle_wall"] = sheet[tags == 3]
    r = np.linspace(0.0, RADIUS, int(round(RADIUS / level.far)) + 1)
    x = np.linspace(X0, X1, int(round((X1 - X0) / level.far)) + 1)
    for name, end in [("inflow", x[0]), ("outflow", x[-1])]:
        rings = [ring(end, rad, level) for rad in r]
        data[name] = np.vstack([zipper(a, b) for a, b in zip(rings, rings[1:])])
    rings = [ring(xi, RADIUS, level) for xi in x]
    caps = None
    if quad_rim:
        caps = pyramid_rim(rings)
        data["outer_slip"] = caps[:, [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]].reshape(-1, 3, 3)
    else:
        data["outer_slip"] = np.vstack([zipper(a, b) for a, b in zip(rings, rings[1:])])

    def axis(origin, end):
        vals = [origin]
        while abs(end - vals[-1]) > 1.3 * level.far:
            step = min(level.far, 0.018 / level.scale + 0.23 * abs(vals[-1] - origin))
            vals.append(vals[-1] + np.sign(end - origin) * step)
        return np.column_stack((vals, np.zeros(len(vals))))

    low, high = axis(curve[0, 0], X0), axis(curve[-1, 0], X1)
    polygon = np.vstack(
        [
            low[:0:-1],
            curve,
            high[1:],
            np.column_stack((np.full(len(r) - 1, X1), r[:-1])),
            np.column_stack((x[::-1], np.full(len(x), RADIUS))),
            np.column_stack((np.full(len(r) - 1, X0), r[-2::-1])),
        ]
    )

    def refine(vertices, area):
        x0, r0 = np.mean(np.asarray(vertices), axis=0)
        nearby = np.hypot(max(0.0, abs(x0) - 0.28), max(0.0, r0 - 0.1))
        h = min(level.far, (0.020 + 0.145 * nearby) / level.scale)
        if KA:
            dist = np.hypot(max(0.0, abs(x0) - 0.26), max(0.0, abs(r0 - 0.55) - 0.07))
            h = min(level.far, 0.018 + 0.17 * nearby, 0.009 + 0.22 * dist)
        return bool(area > 0.55 * h * h)

    tri = planar(polygon, level.far, hole=hole, refine=refine)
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


def tetra_core(level, wall, quad_rim=False):
    x, f, tags, zones, caps = core_boundary(level, wall, quad_rim)
    # Add distinct wake samples downstream of the end of the hub.
    extra = []
    for i, xp in enumerate(np.arange(0.40, 1.72, 0.073 / level.scale)):
        for rp in np.arange(0.08, 0.75, 0.071 / level.scale):
            n = max(1, int(round(WIDTH * rp * level.scale / 0.070)))
            angles = -HALF + WIDTH * (np.arange(n) + 0.45 + 0.1 * (i % 2)) / n
            extra.append(_cylinder(xp, rp, angles))
    if KA:
        nt = round(108 * level.duct_scale)
        for i, axial in enumerate(np.linspace(-0.067, 0.067, 1 + round(24 * level.duct_scale))):
            theta = -HALF + WIDTH * (np.arange(nt) + 0.4 + 0.2 * (i % 2)) / nt
            extra.append(_cylinder(axial, 0.5 + ref.GAP_OVER_D / 2, theta))
    points = np.vstack([x, *extra])
    volume = 0.032 / level.duct_scale**3 if KA else 0.018 / level.scale**3
    switches = f"pq1.55/11a{volume:.8f}YQzfnnS{level.steiner}"
    tg = tetgen.TetGen(points, f, tags)
    print("TETGEN", switches, len(points), flush=True)
    xyz, cells, _, flags = tg.tetrahedralize(switches=switches)
    core = xyz * D, cells, tg.trifaces, tg.face2tet, flags, zones
    print("TETS", len(cells), "PRISMS", len(wall[1]) * level.layers, flush=True)
    quality = tc.check(*core)
    print("CORE", quality, flush=True)
    return core, switches, quality, caps


def run_core(level, wall, quad_rim=False):
    core, switches, quality, caps = tetra_core(level, wall, quad_rim)
    sheets, faces, ids, cuts, hole = wall
    # Match roundoff from the exported PLC exactly at the common sheet.
    sheets[-1] = np.round(sheets[-1], 11)
    mesh = tl.extrude(core, (sheets * D, faces, ids, 3 if KA else 2), periodic=True)
    if caps is not None:
        mesh = cap_rim(mesh, caps)
    return mesh, switches, quality


def periodic_checks(mesh):
    """Recover the vertex permutation and verify one-to-one face incidences."""
    x, _, tri, _, tags, names, _, quad, _, qtags = mesh[:10]
    low, high = names.index("periodic_minus") + 1, names.index("periodic_plus") + 1
    ids = [np.unique(np.r_[tri[tags == k].ravel(), quad[qtags == k].ravel()]) for k in (low, high)]
    a, b = ids
    c, s = np.cos(WIDTH), np.sin(WIDTH)
    rot = x[a] @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    distance, pos = cKDTree(x[b]).query(rot)
    if len(np.unique(pos)) != len(a) or len(a) != len(b) or distance.max() > 1e-10:
        raise ValueError(f"Periodic node mismatch {len(a)} {len(b)} {distance.max()}")
    mapping = np.full(len(x), -1, dtype=int)
    mapping[a] = b[pos]
    counts = {}
    for ft, t, key in ((tri, tags, "triangles"), (quad, qtags, "quads")):
        source = np.sort(mapping[ft[t == low]], axis=1)
        target = np.sort(ft[t == high], axis=1)
        if not np.array_equal(source[np.lexsort(source.T)], target[np.lexsort(target.T)]):
            raise ValueError("Unpaired periodic faces")
        counts[key] = len(source)
    return dict(nodes=len(a), max_pair_error_m=float(distance.max()), **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", choices=LEVELS)
    parser.add_argument("--quad", action="store_true", help="Center outer panels on the radial bisector")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    level = LEVELS[args.level]
    if args.level.startswith("ka470"):
        select_ka()
    folder = DEST / ({"ka470": "k-sector", "ka470-deep": "k-deep"}.get(args.level, "p-" + args.level))
    if args.quad:
        folder = folder.with_name(folder.name + "-quad")
    if args.level in {"ka470-coarse", "ka470-medium", "ka470-fine"}:
        if not args.quad:
            parser.error("The related duct family uses centered outer quads. Supply --quad.")
        folder = tc.ROOT.parent / "validation44" / ("k-" + args.level.split("-")[1])
    target = folder / "grid.msh"
    if not args.check and target.exists():
        raise FileExistsError(target)
    if shutil.disk_usage(DEST.parent).free < 2_000_000_000:
        raise RuntimeError("Insufficient space for the grid and solver output")
    wall = build_wall(level)
    if KA:
        wall = with_nozzle(level, wall)
    mesh, switches, core = run_core(level, wall, args.quad)
    receipt = tl.verify(mesh)
    if args.quad:
        receipt["outer_slip"] = rim_check(mesh)
        receipt["pyramids"] = len(mesh[10])
    receipt["periodic"] = periodic_checks(mesh)
    receipt["layer_transition"] = transition(mesh, wall, level)
    receipt.update(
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
        tetrahedral_core=core,
        switches=switches,
        tetgen=tetgen.__version__,
        x_inlet_m=X0 * D,
        x_outlet_m=X1 * D,
        radius_m=RADIUS * D,
        finite_te_m_at_07R=float(
            np.ptp(ref.section_offsets(0.7, 1.0)) * ref.station_data(0.7)["c_over_D"] * D
        ),
        limitations="Geometric normal cosines. Solver mesh checks and periodic pairing required.",
    )
    if level.nose:
        receipt["leading_edge"] = dict(
            section_turn_target_deg=30.0,
            through_r_R=0.9963,
            tip_targets_deg=[90.0, 150.0],
            profile_variable="sqrt(x/c)",
            spanwise_panels=[5, 9],
            same_trailing_edge_as="medium",
        )
    if KA:
        # Radial projection onto the bisector of each triangular facet's
        # angular span is bounded below by r_min*cos(half-span).
        points = wall[0][0]
        duct = points[wall[1][wall[2] == 3]]
        radii = np.hypot(duct[:, :, 1], duct[:, :, 2])
        spread = np.ptp(np.arctan2(duct[:, :, 1], duct[:, :, 2]), axis=1)
        low = np.min(np.min(radii, axis=1) * np.cos(spread / 2))
        tip = points[wall[1][wall[2] == 1]]
        high = np.max(np.hypot(tip[:, :, 1], tip[:, :, 2]))
        if low <= high:
            raise ValueError("No positive lower bound on tip clearance")
        receipt.update(
            nozzle_profile="19A rounded (ka470_reference.rounded_nozzle_profile)",
            nozzle_stations=len(wall[4]),
            tip_gap_nominal_m=ref.GAP_OVER_D * D,
            tip_gap_lower_bound_m=float((low - high) * D),
            tip_gap_core_lower_bound_m=float((low - high) * D - 2.0 * level.depth_um * 1e-6 - 1.0e-11),
            mid_gap_sample_radius_m=(0.5 + ref.GAP_OVER_D / 2) * D,
        )
    if folder.parent.name == "validation44":
        receipt["study"] = "ka470-19a-340"
        receipt["level"] = args.level.split("-")[1]
    print(
        "CHECKED",
        json.dumps({k: receipt[k] for k in ("cells", "prisms", "periodic", "orthogonality_cosine")}),
        flush=True,
    )
    if not args.check:
        folder.mkdir(exist_ok=True, parents=True)
        tmp = folder / "grid.tmp"
        tc.write_fluent(tmp, *mesh)
        with tmp.open("rb") as stream:
            receipt["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        tmp.rename(target)
        receipt["peak_rss_MB"] = round(psutil.Process().memory_info().peak_wset / 1e6, 2)
        receipt["elapsed_s"] = time.perf_counter() - start
        (folder / "mesh_check.json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False), encoding="utf8"
        )
        print("READY", target, receipt["peak_rss_MB"], flush=True)


if __name__ == "__main__":
    main()
