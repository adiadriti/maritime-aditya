"""Conformal, labelled reference surfaces for full-annulus open-water tests.

The fluid rotates about -X. Inlet velocity and nozzle motion are absolute.
All dimensions are fractions of diameter until the final conversion to SI.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import Delaunay
from shapely import Polygon, contains_xy, distance, points


@dataclass(frozen=True)
class TestRig:
    code: str
    diameter: float
    blades: int
    hub_ratio: float
    rps: float
    advance_ratios: tuple[float, ...]
    rho: float = 998.2
    mu: float = 0.001003


RIGS = {
    "p4119": TestRig("p4119", 0.3048, 3, 0.2, 10, (1.10, 0.833, 0.50)),
    "ka470": TestRig("ka470", 0.240, 4, 0.167, 15, (0.0, 0.40)),
}


def _cylinder(x, radius, a):
    return np.stack(np.broadcast_arrays(x, radius * np.sin(a), radius * np.cos(a)), axis=-1)


def _strips(grid, *, wrap=True):
    """Triangulate a tensor-product patch, including caps with collapsed ends."""
    if wrap:
        grid = np.concatenate([grid, grid[:, :1]], axis=1)
    a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]
    return np.concatenate([np.stack([a, b, c], axis=-2), np.stack([a, c, d], axis=-2)]).reshape(-1, 3, 3)


def _revolve(x, radius, count):
    return _strips(
        _cylinder(np.asarray(x)[:, None], np.asarray(radius)[:, None], np.arange(count) * 2 * np.pi / count)
    )


def _closed(zones, *, inward):
    """Check every edge and orientation before any solver process is started."""
    labels = np.concatenate([np.repeat(k, len(v)) for k, v in zones.items()])
    cells = np.concatenate(list(zones.values()))
    if not np.isfinite(cells).all():
        raise ValueError("Nonfinite reference coordinates")
    nodes, idx = np.unique(np.round(cells.reshape(-1, 3), 11), axis=0, return_inverse=True)
    idx = idx.reshape(-1, 3)
    use = np.all(idx != np.roll(idx, 1, axis=1), axis=1)
    m = trimesh.Trimesh(nodes, idx[use], process=False)
    if not m.is_watertight or m.body_count != 1 or m.area_faces.min() <= 0:
        raise ValueError("Nonmanifold or disconnected benchmark surface")
    m.fix_normals()
    if not m.is_volume:
        raise ValueError("Invalid benchmark orientation")
    if inward:
        m.invert()
    return {key: m.triangles[labels[use] == key] for key in zones}


def _hub_sheet(root, rad, count, extent, n_theta):
    """Cut the developed blade footprint out of one repeating hub sector."""
    step = 2 * np.pi * rad / count
    polygon = Polygon(root)
    half = step / 2
    if not polygon.is_valid or not Polygon(
        [(-extent, -half), (extent, -half), (extent, half), (-extent, half)]
    ).contains(polygon):
        raise ValueError("Blade root exceeds its hub patch")
    xi, arc = np.meshgrid(np.linspace(-extent, extent, 45), np.linspace(-half, half, n_theta + 1))
    grid = np.column_stack((xi.ravel(), arc.ravel()))
    grid = grid[distance(polygon, points(grid)) > 0.002]
    joined = np.vstack((root, grid))
    tris = joined[Delaunay(joined).simplices]
    mid = tris.mean(axis=1)
    return tris[~contains_xy(polygon, mid[:, 0], mid[:, 1])]


def rotor(rig: TestRig, profile):
    """Return blade and hub as two face sets on a single watertight solid."""
    ducted = rig.code == "ka470"
    a = np.linspace(0, np.pi / 2, 41)
    r = rig.hub_ratio + (1 - rig.hub_ratio) * np.sin(a)
    if not ducted:
        r = r[:-2]
    xi = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 53)))
    st = profile.station_data(r)
    hi, lo = profile.section_offsets(r[:, None], xi[None, :])
    if np.min(hi - lo) < -1e-9:
        raise ValueError("Pressure and suction surfaces intersect")
    s = (np.r_[xi, xi[::-1]] - 0.5) * st["c_over_D"][:, None]
    y = np.hstack([hi, lo[:, ::-1]]) * st["c_over_D"][:, None]
    phi = np.arctan(st["P_over_D"] / (np.pi * r))[:, None]
    skew = np.radians(st["skew_deg"])[:, None]
    x = st["rake_over_D"][:, None] + 0.5 * r[:, None] * skew * np.tan(phi) + s * np.sin(phi) - y * np.cos(phi)
    angle = -skew - 2 * (s * np.cos(phi) + y * np.sin(phi)) / r[:, None]
    rad = rig.hub_ratio / 2
    extent = 0.16 if ducted else 0.146
    root = np.column_stack([x[0], angle[0] * rad])
    root = root[np.linalg.norm(root - np.roll(root, 1, axis=0), axis=-1) > 1e-10]
    nt = 44
    sheet = _hub_sheet(root, rad, rig.blades, extent, nt)
    blades, hub = [], []
    for j in range(rig.blades):
        theta = j * 2 * np.pi / rig.blades
        xyz = _cylinder(x, r[:, None] / 2, angle + theta)
        if ducted:
            cap = np.stack([xyz[-1, : len(xi)], xyz[-1, -1 : -len(xi) - 1 : -1]])
            blades.append(_strips(cap, wrap=False))
        else:
            xyz = np.concatenate([xyz, np.broadcast_to(_cylinder(0, 0.5, theta), xyz[:1].shape)])
        blades.append(_strips(xyz))
        hub.append(_cylinder(sheet[..., 0], rad, theta + sheet[..., 1] / rad))
    t = np.linspace(0, np.pi / 2, 19)
    for sign in (-1, 1):
        hub.append(_revolve(sign * (extent + 2 * rad * np.sin(t)), rad * np.cos(t), nt * rig.blades))
    return _closed(dict(blade_wall=np.vstack(blades), hub_wall=np.vstack(hub)), inward=True)


def domain(rig: TestRig):
    if rig.code == "p4119":
        from . import p4119_reference as profile
    else:
        from . import ka470_reference as profile
    faces = rotor(rig, profile)
    if rig.code == "ka470":
        x = 0.25 * (1 - np.cos(np.linspace(0, np.pi, 53)))
        inside, outside = profile.nozzle(x)
        if (outside - inside).min() < -1e-9 or inside.min() <= 0.5:
            raise ValueError("Invalid nozzle section or tip clearance")
        xd = np.r_[x, x[::-1], x[:1]] - 0.25
        rr = np.r_[inside, outside[::-1], inside[:1]]
        faces.update(_closed(dict(nozzle_wall=_revolve(xd, rr, 240)), inward=True))
    faces.update(
        _closed(
            dict(
                inflow=_revolve([-4, -4], [0, 5], 160),
                outer_slip=_revolve([-4, 8], [5, 5], 160),
                outflow=_revolve([8, 8], [5, 0], 160),
            ),
            inward=False,
        )
    )
    return {k: v * rig.diameter for k, v in faces.items()}


def export_domain(rig: TestRig, path: Path):
    faces = domain(rig)
    with path.open("x", encoding="ascii", newline="\n") as f:
        for label, tris in faces.items():
            normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
            f.write(f"solid {label}\n")
            fmt = (
                "  facet normal %.10e %.10e %.10e\n    outer loop\n"
                + "      vertex %.10e %.10e %.10e\n" * 3
                + "    endloop\n  endfacet\n"
            )
            for row in np.column_stack((normals, tris.reshape(-1, 9))):
                f.write(fmt % tuple(row))
            f.write(f"endsolid {label}\n")
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "triangles": {k: len(v) for k, v in faces.items()},
    }
