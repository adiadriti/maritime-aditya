"""Ka 4-70 with a fully structured wall block on the stationary 19A nozzle.

Run from MaritimeStudio using the optional wheels documented in refine_mesh.py.
Each 90-degree meridian has a matching mesh. Centered quadrilateral walls
make rigid axial rotation tangential at the panel centers. The exterior
sheet connects through conforming pyramid/tet cells to the water core.
No licensed software is launched here.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import refine_mesh as rm
from structured_blade import assemble, corners
import numpy as np

tc, tl = rm.tc, rm.tl
_JOB = tc.memory_guard() if __name__ == "__main__" else None


def build(level, n, profile=None):
    rm.select_ka()
    wall0 = rm.build_wall(level)
    wall, q = rm.with_nozzle(level, wall0, circumferential=n, profile=profile)
    core, switches, quality, caps = rm.tetra_core(level, wall, True)
    mesh = assemble(core, caps, wall, wall0[1], q, quad_tag=3)
    verify = tl.verify(mesh)
    verify["outer_slip"] = rm.rim_check(mesh[:10] + (mesh[10][: len(caps)],))
    verify["periodic"] = rm.periodic_checks(mesh)
    x = mesh[0]
    hexes = mesh[11]
    corner_min = min(float(corners(x, hexes[i : i + 20000]).min()) for i in range(0, len(hexes), 20000))
    if not np.isfinite(corner_min) or corner_min <= 0:
        raise ValueError("Invalid duct hexahedron")
    tag = mesh[5].index("nozzle_wall") + 1
    if (mesh[4] == tag).any() or np.count_nonzero(mesh[9] == tag) != len(q):
        raise ValueError("Duct block contains partial panels")
    pts = x[mesh[7][mesh[9] == tag]]
    normal = np.cross(pts[:, 2] - pts[:, 0], pts[:, 3] - pts[:, 1])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    tangent = np.cross(np.array([1.0, 0.0, 0.0]), pts.mean(axis=1))
    offset = np.max(np.abs(tc.dot(normal, tangent)))
    if offset > 1e-9:
        raise ValueError("Non-tangential nozzle frame motion")
    lower_bound = np.min(np.hypot(pts[:, :, 1], pts[:, :, 2])) * np.cos(rm.HALF / n) - rm.D * 0.5
    core_gap = lower_bound - 2.0 * level.depth_um * 1.0e-6 - 1.0e-11
    if core_gap <= 0 or lower_bound < 0.98 * rm.ref.GAP_OVER_D * rm.D:
        raise ValueError("Insufficient radial tip clearance")
    verify.update(
        code=rm.RIG.code,
        D_m=rm.D,
        rig=asdict(rm.RIG),
        sector_multiplier=rm.RIG.blades,
        sector_angle_deg=90.0,
        rotation_axis=[-1, 0, 0],
        origin_m=[0, 0, 0],
        source_sha256=hashlib.sha256(Path(rm.ref.__file__).read_bytes()).hexdigest(),
        units_per_m=1,
        layer_count=level.layers,
        first_layer_m=level.first_um * 1.0e-6,
        growth=level.growth,
        total_thickness_m=level.depth_um * 1.0e-6,
        resolution=asdict(level),
        tetrahedral_core=quality,
        switches=switches,
        tetgen=rm.tetgen.__version__,
        x_inlet_m=rm.X0 * rm.D,
        x_outlet_m=rm.X1 * rm.D,
        radius_m=rm.RADIUS * rm.D,
        finite_te_m_at_07R=0.0,
        nozzle_profile="19A rounded (ka470_reference.rounded_nozzle_profile)",
        nozzle_stations=len(wall[4]),
        tip_gap_nominal_m=rm.ref.GAP_OVER_D * rm.D,
        tip_gap_lower_bound_m=float(lower_bound),
        tip_gap_core_lower_bound_m=float(core_gap),
        mid_gap_sample_radius_m=(0.5 + rm.ref.GAP_OVER_D / 2) * rm.D,
        duct_quads=len(q),
        duct_intervals=n,
        hexahedra=len(hexes),
        pyramids=len(mesh[10]),
        min_scaled_jacobian=corner_min,
        max_duct_grid_normal_m_s=float(2.0 * np.pi * rm.RIG.rps * offset),
        study="19a-structured",
        limitations="Duct block only. Rotor prisms and tetrahedral fluid core.",
    )
    return mesh, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", choices=("coarse", "medium", "fine", "superfine"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional target folder for grid.msh and mesh_check.json.",
    )
    options = parser.parse_args()
    level = rm.LEVELS["ka470-" + options.level]
    folder = (
        options.output_dir
        if options.output_dir is not None
        else tc.ROOT.parent / "validation44" / ("duct-" + options.level)
    )
    if not options.check and folder.exists():
        raise FileExistsError(folder)
    start = time.monotonic()
    mesh, d = build(level, round(95 * level.duct_scale))
    d["level"] = options.level
    print(
        "CHECKED",
        {
            k: d[k]
            for k in (
                "cells",
                "duct_quads",
                "hexahedra",
                "min_scaled_jacobian",
                "orthogonality_cosine",
                "max_duct_grid_normal_m_s",
            )
        },
        flush=True,
    )
    if options.check:
        return
    folder.mkdir(parents=True)
    temp = folder / "grid.tmp"
    tc.write_fluent(temp, *mesh)
    with temp.open("rb") as f:
        d["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    temp.rename(folder / "grid.msh")
    d["elapsed_s"] = time.monotonic() - start
    (folder / "mesh_check.json").write_text(json.dumps(d, indent=2, allow_nan=False), encoding="utf-8")
    print("READY", folder, flush=True)


if __name__ == "__main__":
    main()
