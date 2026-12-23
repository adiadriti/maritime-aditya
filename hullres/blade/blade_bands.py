"""Offline radial loads for the structured 120-degree P4119 blade sector.

From the application directory, pass the common stem of the saved .json,
.cas.h5 and .dat.h5 files. The module prints JSON and writes no sidecars.

    python -m hullres.blade.blade_bands C:/cases/p-structured-coarse/structured

To include the breakdown in a newly generated wall report, before saving it

    from hullres.blade.benchmark_checkpoint import inspect_series
    from hullres.blade.blade_bands import inspect_blade_bands
    report = inspect_series(stem)
    report["blade_bands"] = inspect_blade_bands(stem, checkpoint=report)

The loads describe the last saved field. Each face has one uniform resultant
traction. Linear interpolation of vertex radii on a triangle fan approximates
the cylindrical cuts. Sub-face gradients cannot be recovered from these files.
Band coefficients use the full diameter and shaft rate, so they add to the
full-rotor coefficients. For comparison per unit span, divide each band load
by its width in r/R, especially near the tip where bins are narrower.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .benchmark_checkpoint import _face_values, digest


BAND_LIMITS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 1.0)


def _triangle_prefix(radius, points, cut):
    """Return area fraction and first moment per unit area below a radial cut.

    Vertices are ordered by increasing radius. A cut leaves a triangle at the
    low end or removes a triangle at the high end. The two edge parameters
    multiply to give the area fraction. Equal-radius edges need no division.
    """
    low, middle, high = radius.T
    fraction = (high <= cut).astype(float)
    moment = fraction[:, None] * points.mean(axis=1)
    for mask, i, j in (((low < cut) & (cut < middle), 0, 2), ((middle <= cut) & (cut < high), 2, 0)):
        if not mask.any():
            continue
        r = radius[mask]
        p = points[mask]
        u = (cut - r[:, i]) / (r[:, 1] - r[:, i])
        v = (cut - r[:, i]) / (r[:, j] - r[:, i])
        center = p[:, i] + (u[:, None] * (p[:, 1] - p[:, i]) + v[:, None] * (p[:, j] - p[:, i])) / 3.0
        part = u * v
        if i == 0:
            fraction[mask] = part
            moment[mask] = part[:, None] * center
        else:
            fraction[mask] = 1.0 - part
            moment[mask] = p.mean(axis=1) - part[:, None] * center
    return fraction, moment


def radial_breakdown(vertices, counts, pressure, shear, *, diameter, rho, rps, copies):
    """Partition signed thrust, input torque and area from ordered face loops.

    Pressure acts on the face area vector. Fluent's SV_WALL_SHEAR is already
    a force per face. The stored vectors act on the water, giving thrust +Fx
    and input torque −Mx for this propeller rotating about the negative x axis.
    Only the stored face count remains in sector units.
    """
    n = len(counts)
    if (
        not n
        or counts.shape != (n,)
        or not np.isin(counts, (3, 4)).all()
        or vertices.shape != (int(counts.sum()), 3)
        or pressure.shape != (n,)
        or shear.shape != (n, 3)
        or not all(np.isfinite(x).all() for x in (vertices, pressure, shear))
        or not np.isfinite([diameter, rho, rps, copies]).all()
        or min(diameter, rho, rps) <= 0
        or copies != 3
    ):
        raise ValueError("Invalid P4119 sector face data or dimensional scale")
    counts = counts.astype(np.int64)
    starts = counts.cumsum() - counts
    owner = np.repeat(np.arange(n), counts)
    following = np.arange(len(vertices)) + 1
    following[starts + counts - 1] = starts
    center = np.add.reduceat(vertices, starts, axis=0) / counts[:, None]
    v0, v1, v2 = center[owner], vertices, vertices[following]
    cross = 0.5 * np.cross(v1 - v0, v2 - v0)
    area_vec = np.add.reduceat(cross, starts, axis=0)
    area = np.linalg.norm(area_vec, axis=1)
    tri_area = np.linalg.norm(cross, axis=1)
    if np.any(area <= 0) or np.any(tri_area <= 0) or np.any((cross * area_vec[owner]).sum(axis=1) <= 0):
        raise ValueError("Degenerate or folded blade face")

    # The arithmetic face center sets the fan origin. Surface-area weights
    # then give the moment arm, including warped quads. Normalize per face
    # so that every part receives its share of the original face resultant.
    weight = tri_area / np.add.reduceat(tri_area, starts)[owner]
    pressure_force = pressure[:, None] * area_vec
    centroid = np.add.reduceat(((v0 + v1 + v2) / 3.0) * weight[:, None], starts, axis=0)
    radius = np.hypot(vertices[:, 1], vertices[:, 2]) * (2.0 / diameter)
    if radius.min() < 0.2 - 1e-8 or radius.max() > 1.0 + 1e-8:
        raise ValueError("Blade vertices are outside the hub-to-tip interval")
    radius = np.clip(radius, 0.2, 1.0)
    fan_radius = np.add.reduceat(radius, starts) / counts
    r = np.column_stack((fan_radius[owner], radius, radius[following]))
    order = np.argsort(r, axis=1)
    r = np.take_along_axis(r, order, axis=1)
    points = np.take_along_axis(np.stack((v0, v1, v2), axis=1), order[:, :, None], axis=1)

    def totals(fraction, moment):
        # Moment has dimensions of length and already includes the area fraction.
        def component(force):
            thrust = float(fraction @ force[:, 0]) * copies
            torque = -float(np.cross(moment, force)[:, 0].sum()) * copies
            return thrust, torque

        tp, qp = component(pressure_force)
        ts, qs = component(shear)
        scale = rho * rps**2 * diameter**4
        return {
            "area_m2": float(fraction @ area) * copies,
            "pressure_N": tp,
            "shear_N": ts,
            "thrust_N": tp + ts,
            "pressure_Nm": qp,
            "shear_Nm": qs,
            "torque_Nm": qp + qs,
            "KT_pressure": tp / scale,
            "KT_shear": ts / scale,
            "KT": (tp + ts) / scale,
            "10KQ_pressure": 10 * qp / (scale * diameter),
            "10KQ_shear": 10 * qs / (scale * diameter),
            "10KQ": 10 * (qp + qs) / (scale * diameter),
        }

    whole = totals(np.ones(n), centroid)
    rows = []
    previous = np.zeros(n)
    old_moment = np.zeros_like(center)
    for start, end in zip(BAND_LIMITS[:-1], BAND_LIMITS[1:], strict=True):
        f, m = _triangle_prefix(r, points, end)
        fraction = np.add.reduceat(f * weight, starts)
        moment = np.add.reduceat(m * weight[:, None], starts, axis=0)
        row = totals(fraction - previous, moment - old_moment)
        rows.append(dict(r_min_over_R=start, r_max_over_R=end, **row))
        previous, old_moment = fraction, moment
    for key, value in whole.items():
        if not np.isclose(sum(row[key] for row in rows), value, atol=1e-10, rtol=1e-11):
            raise ValueError(f"Radial bands failed to conserve {key}")
    return dict(
        **whole,
        bands=rows,
        faces=n,
        sector_multiplier=copies,
        basis="Full rotor, blades only, final field",
        method="Area-weighted triangle fans with linear vertex r/R and uniform face traction",
    )


def inspect_blade_bands(stem: Path, *, checkpoint=None):
    """Verify sector totals against the saved monitor and optional wall report."""
    stem = Path(stem)
    case, data, history = (stem.with_suffix(ext) for ext in (".cas.h5", ".dat.h5", ".json"))
    run = json.loads(history.read_text(encoding="utf-8"))
    grid = run["grid"]
    rig = grid["domain"]["rig"]
    diagnostic = grid.get("diagnostic", {})
    copies = run.get("sector_multiplier")
    if (
        rig["code"] != "p4119"
        or diagnostic.get("study")
        not in {"p4119-structured", "p4119-openwater-shaft", "p4119-ittc-stepped-shaft"}
        or rig["blades"] != 3
        or copies != 3
        or diagnostic.get("sector_multiplier") != copies
        or run.get("load_basis") != "full annulus"
        or diagnostic.get("sha256") != grid["sha256"]
        or diagnostic.get("D_m") != rig["diameter"]
        or diagnostic.get("sector_angle_deg") != 120
        or diagnostic.get("rotation_axis") != [-1, 0, 0]
        or diagnostic.get("origin_m") != [0, 0, 0]
    ):
        raise ValueError("Expected a structured P4119 sector with full-annulus monitor loads")
    j = next(reversed(run["history"]))
    last = run["history"][j][-1]
    ids = dict(
        j=j,
        solver_iteration=last["solver_iteration"],
        grid_sha256=grid["sha256"],
        history_sha256=digest(history),
        case_sha256=digest(case),
        data_sha256=digest(data),
    )
    if checkpoint is not None and (
        checkpoint.get("sector_multiplier") != copies
        or any(checkpoint.get(k) != value for k, value in ids.items())
    ):
        raise ValueError("Wall report does not match this checkpoint")

    with h5py.File(case) as f, h5py.File(data) as h:
        iterations = h.get("results/residuals/phase-1/continuity/iterations")
        if iterations is not None and (not len(iterations) or iterations[-1] != last["solver_iteration"]):
            raise ValueError("Saved field iteration differs from the final monitor")
        mesh = f["meshes/1"]
        (xyz,) = mesh["nodes/coords"].values()
        (faces,) = mesh["faces/nodes"].values()
        if xyz.attrs["minId"].item() != 1 or faces.attrs["minId"].item() != 1:
            raise ValueError("Expected one-based, single-partition mesh indices")
        top = mesh["faces/zoneTopology"]
        names = top["name"][0].decode().split(";")
        if names.count("blade_wall") != 1:
            raise ValueError("Expected one structured blade zone")
        index = names.index("blade_wall")
        lo, hi = int(top["minId"][index]), int(top["maxId"][index])
        counts = faces["nnodes"][lo - 1 : hi].astype(np.int64)
        shape = diagnostic["structured"]
        if (
            (counts == 3).sum() != shape["triangles"]
            or (counts == 4).sum() != shape["quad_panels"]
            or len(counts) != diagnostic["boundary_faces"]["blade_wall"]
        ):
            raise ValueError("Blade zone does not match the structured grid")
        offset = int(faces["nnodes"][: lo - 1].sum())
        nodes = faces["nodes"][offset : offset + int(counts.sum())].astype(np.int64) - 1
        if np.any(nodes < 0) or np.any(nodes >= len(xyz)):
            raise ValueError("Missing blade vertex")
        fields = h["results/1/phase-1/faces"]
        result = radial_breakdown(
            xyz[:][nodes],
            counts,
            _face_values(fields, "SV_P", lo, hi),
            _face_values(fields, "SV_WALL_SHEAR", lo, hi),
            diameter=rig["diameter"],
            rho=rig["rho"],
            rps=rig["rps"],
            copies=copies,
        )

    for key, unit in (("thrust", "N"), ("torque", "Nm")):
        value = result[f"{key}_{unit}"]
        target = last["loads"][key + "_blade"]
        local = last["local_loads"][key + "_blade"]
        if not (
            np.isclose(value, target, atol=1e-7, rtol=1e-9)
            and np.isclose(value, local * copies, atol=1e-7, rtol=1e-9)
        ):
            raise ValueError(f"Checkpoint {key} differs from the final blade monitor")
    for key in ("KT", "10KQ"):
        if not np.isclose(result[key], last[key], atol=1e-9, rtol=1e-9):
            raise ValueError(f"Checkpoint {key} differs from the recorded normalization")
    if checkpoint is not None and "blade_integral" in checkpoint:
        for key in ("pressure_N", "shear_N", "thrust_N"):
            if not np.isclose(result[key], checkpoint["blade_integral"][key], atol=1e-7, rtol=1e-9):
                raise ValueError(f"Independent blade integral differs for {key}")
    return dict(
        **ids,
        **result,
        thrust_difference_N=result["thrust_N"] - last["loads"]["thrust_blade"],
        torque_difference_Nm=result["torque_Nm"] - last["loads"]["torque_blade"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stem", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect_blade_bands(args.stem), indent=2, allow_nan=False))
