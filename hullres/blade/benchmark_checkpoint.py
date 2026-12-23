"""Inspect final single-partition Fluent checkpoint walls and mass flux without a solver.

For a Ka checkpoint, read the matching .json, .cas.h5 and .dat.h5 without writing
any sidecars. Pass the common path without an extension, for example

    from pathlib import Path
    from hullres.blade.benchmark_checkpoint import inspect_checkpoint
    bands = inspect_checkpoint(Path("case/transition"))["nozzle_bands"]
    print(bands["bands"][0])  # First 10% of duct length, starting at the inlet.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _face_values(fields, name, lo, hi):
    for dataset in fields[name].values():
        first, last = (int(dataset.attrs[key].item()) for key in ("minId", "maxId"))
        if first <= lo <= hi <= last:
            q = dataset[lo - first : hi - first + 1]
            if len(q) == hi - lo + 1 and np.isfinite(q).all():
                return q
    raise ValueError(f"Missing or invalid field {name}")


def _wall_area(coords, faces, lo, hi, *, vectors=False, moment_centers=False):
    counts = faces["nnodes"][lo - 1 : hi].astype(np.int64)
    if np.any(counts < 3):
        raise ValueError("Invalid polygon")
    offset = int(np.sum(faces["nnodes"][: lo - 1]))
    starts = np.cumsum(counts) - counts
    nodes = faces["nodes"][offset : offset + int(np.sum(counts))].astype(np.int64) - 1
    if np.min(nodes) < 0 or np.max(nodes) >= len(coords):
        raise ValueError("Unmatched wall vertices")
    pos = coords[nodes]
    next_pos = np.roll(pos, -1, axis=0)
    next_pos[starts + counts - 1] = pos[starts]
    area_vectors = 0.5 * np.add.reduceat(np.cross(pos, next_pos), starts, axis=0)
    centers = np.add.reduceat(pos, starts, axis=0) / counts[:, None]
    if moment_centers and np.any(counts > 3):
        # Fluent takes the area-weighted centroid of the triangles joining
        # each edge to the vertex mean. Keep the signed area vector above
        # for the force, even for a warped quadrilateral.
        center = np.repeat(centers, counts, axis=0)
        weights = np.linalg.norm(np.cross(pos - center, next_pos - center), axis=1)
        den = np.add.reduceat(weights, starts)
        if np.any(den <= 0) or not np.isfinite(den).all():
            raise ValueError("Invalid polygon moment arm")
        fan = np.add.reduceat((center + pos + next_pos) * weights[:, None], starts, axis=0) / (
            3 * den[:, None]
        )
        centers[counts > 3] = fan[counts > 3]
    areas = np.linalg.norm(area_vectors, axis=1)
    if np.min(areas) <= 0 or not np.isfinite(areas).all():
        raise ValueError("Invalid face area")
    return (centers, areas, area_vectors) if vectors else (centers, areas)


def _wall(y, area):
    if not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("Invalid wall y+")
    order = np.argsort(y)
    cdf = np.cumsum(area[order]) / area.sum()
    return dict(
        faces=len(y),
        area_m2=float(area.sum()),
        mean=float(np.average(y, weights=area)),
        p95=float(y[order[np.searchsorted(cdf, 0.95)]]),
        maximum=float(y.max()),
        area_over_1_pct=float(100 * area[y > 1].sum() / area.sum()),
        area_over_5_pct=float(100 * area[y > 5].sum() / area.sum()),
        area_over_30_pct=float(100 * area[y > 30].sum() / area.sum()),
    )


def blade_integral(centers, vectors, p, shear, sector, loads, copies=1):
    """Reintegrate signed pressure and stored viscous face forces on the final grid.

    These Fluent boundary loops and integrated shear vectors act on the water.
    The reaction on the blade is reversed, with thrust along -X and input
    torque based on the opposing +X reaction. Polygon face centres for the blade use the
    area-weighted moment arm of the face triangles.
    """
    pressure = p[:, None] * vectors * copies
    shear = shear * copies
    total = pressure + shear
    thrust = float(total[:, 0].sum())
    torque = -float(np.cross(centers, total)[:, 0].sum())
    return dict(
        pressure_N=float(pressure[:, 0].sum()),
        shear_N=float(shear[:, 0].sum()),
        thrust_N=thrust,
        torque_Nm=torque,
        thrust_by_sector_N=(
            [thrust / copies] * copies if copies > 1 else np.bincount(sector, weights=total[:, 0]).tolist()
        ),
        thrust_difference_N=thrust - loads["thrust_blade"],
        torque_difference_Nm=torque - loads["torque_blade"],
    )


def nozzle_integral(vectors, p, shear, loads, copies):
    """Compute full-ring axial reaction, without adding the hub or rotor."""
    pressure_N = float(np.dot(p, vectors[:, 0])) * copies
    shear_N = float(np.sum(shear[:, 0])) * copies
    return dict(
        pressure_N=pressure_N,
        shear_N=shear_N,
        thrust_N=pressure_N + shear_N,
        thrust_difference_N=pressure_N + shear_N - loads["thrust_nozzle"],
    )


def shaft_integral(centers, vectors, p, shear, loads, copies):
    """Reintegrate stationary downstream shaft axial reaction and shaft moment."""
    pressure = p[:, None] * vectors * copies
    shear = shear * copies
    total = pressure + shear
    thrust = float(total[:, 0].sum())
    torque = -float(np.cross(centers, total)[:, 0].sum())
    return dict(
        pressure_N=float(pressure[:, 0].sum()),
        shear_N=float(shear[:, 0].sum()),
        thrust_N=thrust,
        torque_Nm=torque,
        thrust_difference_N=thrust - loads["thrust_shaft"],
        torque_difference_Nm=torque - loads["torque_shaft"],
    )


def _normal_grid_speed(centers, areas, vectors, rps):
    """Project rotation about −X onto the signed face normal."""
    cross = centers[:, 2] * vectors[:, 1] - centers[:, 1] * vectors[:, 2]
    return 2 * np.pi * rps * cross / areas


def radial_diagnostics(centers, areas, vectors, pressure, rps):
    """Report grid velocity projected on the actual outer face normal.

    This is a geometric speed, independent of simulated water mass flux.
    An axial, centered quad on a cylinder should give zero up to roundoff.
    """
    normal_speed = _normal_grid_speed(centers, areas, vectors, rps)
    return dict(
        max_grid_normal_m_s=float(np.max(np.abs(normal_speed))),
        rms_grid_normal_m_s=float(np.sqrt(np.average(normal_speed**2, weights=areas))),
        pressure_min_Pa=float(np.min(pressure)),
        pressure_max_Pa=float(np.max(pressure)),
    )


def nozzle_bands(centers, areas, vectors, pressure, shear, diameter, rps, copies):
    """Integrate 19A wall loads by axial decile, using the rotor at mid-length.

    Each face is assigned once by its vertex-mean x. The reported area and
    signed axial loads cover the full ring. Counts refer to stored faces.
    Grid-normal speed is geometric, independent of wall speed and fluid flux.
    The pressure split compares opposite facet orientations within each band.
    Rounded-zero speeds on centered quadrilaterals are omitted from this split.
    """
    n = len(areas)
    if (
        not n
        or centers.shape != (n, 3)
        or vectors.shape != (n, 3)
        or shear.shape != (n, 3)
        or pressure.shape != (n,)
        or areas.shape != (n,)
        or np.any(areas <= 0)
        or diameter <= 0
        or copies < 1
        or not np.isfinite([diameter, rps, copies]).all()
        or not all(np.isfinite(q).all() for q in (centers, areas, vectors, pressure, shear))
    ):
        raise ValueError("Invalid nozzle face data")
    station = np.round(0.5 + centers[:, 0] / (0.5 * diameter), 10)
    if np.any((station < 0.0) | (station > 1.0)):
        raise ValueError("Expected a 19A nozzle centered at x = 0 with length D/2")
    index = np.minimum(np.floor(10 * station).astype(int), 9)
    speed = _normal_grid_speed(centers, areas, vectors, rps)
    threshold = 1.0e-7

    def summarize(mask):
        pressure_n = float(np.dot(pressure[mask], vectors[mask, 0])) * copies
        shear_n = float(np.sum(shear[mask, 0])) * copies
        positive = mask & (speed > threshold)
        negative = mask & (speed < -threshold)
        split = None
        if positive.any() and negative.any():
            split = float(
                np.average(pressure[positive], weights=areas[positive])
                - np.average(pressure[negative], weights=areas[negative])
            )
        return dict(
            faces=int(mask.sum()),
            area_m2=float(areas[mask].sum()) * copies,
            pressure_N=pressure_n,
            shear_N=shear_n,
            thrust_N=pressure_n + shear_n,
            max_grid_normal_m_s=float(np.max(np.abs(speed[mask]))) if mask.any() else None,
            rms_grid_normal_m_s=(
                float(np.sqrt(np.average(speed[mask] ** 2, weights=areas[mask]))) if mask.any() else None
            ),
            positive_minus_negative_grid_pressure_Pa=split,
        )

    return dict(
        **summarize(np.ones(n, dtype=bool)),
        station_origin="nozzle leading edge",
        length_m=0.5 * diameter,
        pressure_split_threshold_m_s=threshold,
        bands=[
            dict(start_x_over_L=i / 10, end_x_over_L=(i + 1) / 10, **summarize(index == i)) for i in range(10)
        ],
    )


def inspect_checkpoint(stem: Path):
    """Use mass flux and friction-velocity wall y+ from the last saved operating point."""
    case = stem.with_suffix(".cas.h5")
    data = stem.with_suffix(".dat.h5")
    history = stem.with_suffix(".json")
    run = json.loads(history.read_text(encoding="utf-8"))
    rig = run["grid"]["domain"]["rig"]
    j = next(reversed(run["history"]))
    last = run["history"][j][-1]
    copies = run.get("sector_multiplier", 1)
    if copies not in (1, rig["blades"]) or copies != run["grid"].get("diagnostic", {}).get(
        "sector_multiplier", 1
    ):
        raise ValueError("Invalid checkpoint sector count")
    radial = run.get("radial_boundary") == "ambient total pressure"
    record = dict(
        sector_multiplier=copies,
        j=j,
        solver_iteration=last["solver_iteration"],
        grid_sha256=run["grid"]["sha256"],
        history_sha256=digest(history),
        case_sha256=digest(case),
        data_sha256=digest(data),
        wall_field="SV_WALL_YPLUS_UTAU",
        walls={},
        flux={},
    )
    with h5py.File(case) as f, h5py.File(data) as h:
        mesh = f["meshes/1"]
        (xyz,) = mesh["nodes/coords"].values()
        (faces,) = mesh["faces/nodes"].values()
        if xyz.attrs["minId"].item() != 1 or faces.attrs["minId"].item() != 1:
            raise ValueError("Expected a single partition with one-based indices")
        coords = xyz[:]
        fields = h["results/1/phase-1/faces"]
        top = mesh["faces/zoneTopology"]
        for name, lo, hi in zip(
            top["name"][0].decode().split(";"), top["minId"][:], top["maxId"][:], strict=True
        ):
            lo, hi = int(lo), int(hi)
            if name in ("inflow", "outflow") or (radial and name == "outer_slip"):
                q = _face_values(fields, "SV_FLUX", lo, hi)
                forward = q if name == "outflow" else -q
                _, areas = _wall_area(coords, faces, lo, hi)
                mean_speed = float(forward.sum() / (rig["rho"] * areas.sum()))
                record["flux"]["radial" if name == "outer_slip" else name] = dict(
                    entering_kg_s=float(-q[q < 0].sum()),
                    leaving_kg_s=float(q[q > 0].sum()),
                    net_kg_s=float(q.sum()),
                    area_m2=float(areas.sum()),
                    mean_normal_m_s=mean_speed,
                    mean_normal_over_nD=mean_speed / (rig["diameter"] * rig["rps"]),
                    reverse_faces=int(np.sum(forward < 0)),
                    faces=len(q),
                    reverse_kg_s=float(-forward[forward < 0].sum()),
                )
            if name == "outer_slip" and copies > 1:
                record["radial_geometry"] = radial_diagnostics(
                    *_wall_area(coords, faces, lo, hi, vectors=True),
                    _face_values(fields, "SV_P", lo, hi),
                    rig["rps"],
                )
            if not name.startswith(("blade_wall", "hub_wall", "nozzle_wall", "shaft_wall")):
                continue
            centers, areas, vectors = _wall_area(
                coords,
                faces,
                lo,
                hi,
                vectors=True,
                moment_centers=name.startswith(("blade_wall", "shaft_wall")),
            )
            r = 2 * np.hypot(centers[:, 1], centers[:, 2]) / rig["diameter"]
            if name.startswith("nozzle_wall"):
                kind = "nozzle"
            elif name.startswith("shaft_wall"):
                kind = "shaft"
            else:
                kind = "blade" if r.max() > 0.95 else "hub"
            if kind in record["walls"] or (kind in ("hub", "shaft") and abs(r.max() - rig["hub_ratio"]) > 0.005):
                raise ValueError(f"Ambiguous wall assignment {name}")
            y = _face_values(fields, record["wall_field"], lo, hi)
            wall = record["walls"][kind] = _wall(y, areas)
            if kind == "shaft":
                pressure = _face_values(fields, "SV_P", lo, hi)
                shear = _face_values(fields, "SV_WALL_SHEAR", lo, hi)
                s_geom = radial_diagnostics(centers, areas, vectors, pressure, rig["rps"])
                if not 0.0 <= s_geom["max_grid_normal_m_s"] < 1.0e-7:
                    raise ValueError(f"Non-tangential stationary shaft frame motion: {s_geom['max_grid_normal_m_s']}")
                record["shaft_geometry"] = s_geom
                record["shaft_integral"] = shaft_integral(centers, vectors, pressure, shear, last["loads"], copies)
            if kind == "nozzle":
                pressure = _face_values(fields, "SV_P", lo, hi)
                shear = _face_values(fields, "SV_WALL_SHEAR", lo, hi)
                record["nozzle_integral"] = nozzle_integral(vectors, pressure, shear, last["loads"], copies)
                record["nozzle_bands"] = nozzle_bands(
                    centers,
                    areas,
                    vectors,
                    pressure,
                    shear,
                    rig["diameter"],
                    rig["rps"],
                    copies,
                )
            if kind == "blade":
                angle = np.arctan2(centers[:, 1], centers[:, 2])
                index = np.rint(angle * rig["blades"] / (2 * np.pi)).astype(int) % rig["blades"]
                record["blade_integral"] = blade_integral(
                    centers,
                    vectors,
                    _face_values(fields, "SV_P", lo, hi),
                    _face_values(fields, "SV_WALL_SHEAR", lo, hi),
                    index,
                    last["loads"],
                    copies,
                )
                if copies > 1:
                    wall["by_sector"] = [_wall(y, areas)]
                else:
                    wall["by_sector"] = [
                        _wall(y[index == b], areas[index == b]) for b in range(rig["blades"])
                    ]
    has_shaft = (
        run["grid"].get("diagnostic", {}).get("study")
        in {"p4119-openwater-shaft", "p4119-ittc-stepped-shaft"}
        or "shaft" in record["walls"]
    )
    expected_walls = (
        {"blade", "hub", "nozzle"}
        if rig["code"] == "ka470"
        else ({"blade", "hub", "shaft"} if has_shaft else {"blade", "hub"})
    )
    if set(record["walls"]) != expected_walls:
        raise ValueError("Incomplete wall groups")
    expected = {"inflow", "outflow", "radial"} if radial else {"inflow", "outflow"}
    if set(record["flux"]) != expected:
        raise ValueError(f"Missing open boundaries: {expected - set(record['flux'])}")
    net = [z["net_kg_s"] for z in record["flux"].values()]
    throughput = max(sum(value for value in net if value > 0), -sum(value for value in net if value < 0))
    record["imbalance_pct"] = None if throughput == 0 else 100 * abs(sum(net)) / throughput
    record["net_imbalance_kg_s"] = abs(sum(net))
    if run["grid"].get("diagnostic", {}).get("study") in {
        "p4119-structured",
        "p4119-openwater-shaft",
        "p4119-ittc-stepped-shaft",
    }:
        from .blade_bands import inspect_blade_bands
        from .angular_transport import inspect_transport

        record["blade_bands"] = inspect_blade_bands(stem, checkpoint=record)
        record["angular_transport"] = inspect_transport(stem, checkpoint=record)
    return record


def inspect_series(stem: Path):
    """Store earlier checkpoints only when their monitor prefixes match the final run."""
    final = inspect_checkpoint(stem)
    run = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    if not run.get("independent_points"):
        return final
    earlier = {}
    partial = {}
    for j, rows in list(run["history"].items())[:-1]:
        key = stem.with_name(stem.name + f"-J{round(float(j) * 1000):04d}")
        prior = json.loads(key.with_suffix(".json").read_text(encoding="utf-8"))
        partial[j] = rows
        if prior != dict(run, history=partial):
            raise ValueError("Inconsistent history in the earlier field")
        earlier[j] = inspect_checkpoint(key)
    final["earlier_points"] = earlier
    return final
