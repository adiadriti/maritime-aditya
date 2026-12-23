"""Offline axial and angular momentum diagnostics for P4119, runs 09–11.

These sums compare instantaneous saved surface fields at the final iteration.
Neither the volume residual nor open-boundary viscous/turbulent stresses can be
reconstructed here. No term feeds back into the measured-load comparison.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .angular_transport import inspect_transport
from .benchmark_checkpoint import _face_values, _wall_area
from .p4119_reference import D_M, OPEN_WATER, SHAFT_RPS

LEVELS = ("coarse", "medium", "fine")
WALLS = ("blade_wall", "hub_wall")
PLANES = ("inflow", "outflow")
PERIODIC = ("periodic_minus", "periodic_plus")
ZONES = (*WALLS, *PLANES, "outer_slip", *PERIODIC)
IDENTITY = ("grid_sha256", "case_sha256", "data_sha256", "history_sha256")
SPEED = 1.1 * SHAFT_RPS * D_M
COPIES = 3
LIMITS = (
    "Partial steady control volume. Unresolved contributions include boundary diffusion, "
    "iteration residuals and discretization. The differences do not bound thrust or torque error."
)


def _same(a, b, what, atol=1e-8):
    if not np.allclose(a, b, rtol=1e-10, atol=atol):
        raise ValueError("Inconsistent " + what)


def _about_x(x, vector):
    return x[:, 2] * vector[:, 1] - x[:, 1] * vector[:, 2]


def _load(x, area_vector, pressure, shear):
    """Inward area vector. SV_WALL_SHEAR is already a face force on fluid."""
    pressure_force = area_vector * pressure[:, None]
    return dict(
        area_x_m2=float(COPIES * area_vector[:, 0].sum()),
        area_moment_m3=float(COPIES * _about_x(x, area_vector).sum()),
        pressure_N=float(COPIES * pressure_force[:, 0].sum()),
        shear_N=float(COPIES * shear[:, 0].sum()),
        moment_Nm=float(COPIES * _about_x(x, pressure_force + shear).sum()),
    )


def _convection(flux, speed, angular):
    """Flux is positive outward. Also report the small continuity contribution."""
    return dict(
        mass_kg_s=float(COPIES * flux.sum()),
        convection_N=float(COPIES * (flux @ speed)),
        excess_N=float(COPIES * (flux @ (speed - SPEED))),
        angular_Nm=float(COPIES * (flux @ angular)),
    )


def _periodic(minus, plus):
    """Verify a bijection and reconstruct the opposite flux on the Fluent shadow."""
    x, a, p, u, m, f = minus
    y, b, q, v, n, g = plus
    # Rotate from the -60 degree seam toward +60 degrees about the -X shaft.
    angle = 2 * np.pi / 3
    co, si = np.cos(angle), np.sin(angle)
    rot = np.asarray([[1.0, 0, 0], [0, co, si], [0, -si, co]])
    distance, idx = cKDTree(y).query(x @ rot.T)
    if len(y) != len(x) or not len(x) or len(np.unique(idx)) != len(y) or distance.max() > 1e-10:
        raise ValueError("Unpaired periodic surfaces")
    _same((a @ rot.T), -b[idx], "periodic inward normals", 1e-12)
    _same(p, q[idx], "periodic pressure")
    _same(u, v[idx], "periodic axial velocity")
    _same(m, n[idx], "periodic angular momentum per unit mass")
    if not np.any(f) or np.any(g):
        raise ValueError("Expected a populated periodic master and zero-filled shadow flux")
    return dict(
        pairs=len(idx),
        max_separation_m=float(distance.max()),
        max_pressure_delta_Pa=float(np.max(np.abs(p - q[idx]))),
        max_axial_delta_m_s=float(np.max(np.abs(u - v[idx]))),
        max_angular_delta_m2_s=float(np.max(np.abs(m - n[idx]))),
        convection_N=float(COPIES * (f @ (u - v[idx]))),
        angular_Nm=float(COPIES * (f @ (m - n[idx]))),
    )


def _sums(zones, periodic):
    """Retain absolute-velocity convection as primary. Inflow subtraction is a sensitivity."""

    def total(key, names):
        return math.fsum(zones[name][key] for name in names)

    _same(total("area_x_m2", ZONES), 0.0, "constant pressure cancellation", 1e-10)
    # A single pressure force at a face centroid reproduces the solver moment
    # but is not exact on warped quads. Retain its constant-pressure sensitivity.
    moment_per_pa = total("area_moment_m3", ZONES)
    external = (*PLANES, "outer_slip", *PERIODIC)
    wall = total("pressure_N", WALLS) + total("shear_N", WALLS)
    pressure = total("pressure_N", external)
    convection = total("convection_N", PLANES) + periodic["convection_N"]
    excess = total("excess_N", PLANES) + periodic["convection_N"]
    mass = total("mass_kg_s", PLANES)
    _same(convection - excess, SPEED * mass, "mass and momentum flux")
    wall_moment = total("moment_Nm", WALLS)
    ext_moment = total("moment_Nm", external)
    angular = total("angular_Nm", PLANES) + periodic["angular_Nm"]
    return dict(
        wall_N=wall,
        external_pressure_N=pressure,
        convection_N=convection,
        moment_per_Pa_Nm=moment_per_pa,
        imbalance_kg_s=mass,
        continuity_N=SPEED * mass,
        excess_N=excess,
        axial_difference_N=wall + pressure - convection,
        excess_difference_N=wall + pressure - excess,
        wall_moment_Nm=wall_moment,
        external_moment_Nm=ext_moment,
        angular_Nm=angular,
        angular_difference_Nm=wall_moment + ext_moment - angular,
    )


def _integrate(stem, grid):
    output, seams = {}, {}
    with (
        h5py.File(stem.with_suffix(".cas.h5"), "r") as case,
        h5py.File(stem.with_suffix(".dat.h5"), "r") as data,
    ):
        mesh = case["meshes/1"]
        fields = data["results/1/phase-1/faces"]
        (nodes,) = mesh["nodes/coords"].values()
        (faces,) = mesh["faces/nodes"].values()
        xyz = nodes[:]
        top = mesh["faces/zoneTopology"]
        names = top["name"][0].decode().split(";")
        if sorted(names) != sorted(["interior", *ZONES]):
            raise ValueError("Unexpected control surface")
        for name, lo, hi in zip(names, top["minId"][:], top["maxId"][:], strict=True):
            if name == "interior":
                continue
            lo, hi = int(lo), int(hi)
            if not 1 <= lo <= hi <= grid["faces"] or hi - lo + 1 != grid["boundary_faces"][name]:
                raise ValueError("Unmatched control surface size")
            x, area, a = _wall_area(xyz, faces, lo, hi, vectors=True, moment_centers=True)

            def read(key, shape=area.shape):
                values = _face_values(fields, key, lo, hi)
                if values.shape != shape:
                    raise ValueError("Unexpected face field dimensions")
                return values

            p = read("SV_P")
            shear = read("SV_WALL_SHEAR", a.shape) if name in WALLS else np.zeros_like(a)
            output[name] = _load(x, a, p, shear)
            flux = read("SV_FLUX")
            if name in WALLS or name == "outer_slip":
                if np.any(flux):
                    raise ValueError("Nonzero flux at an impermeable wall")
                continue
            velocity = np.column_stack([read(k) for k in ("SV_U", "SV_V", "SV_W")])
            u = velocity[:, 0]
            m = _about_x(x, velocity)
            if name in PLANES:
                output[name].update(_convection(flux, u, m))
            else:
                seams[name] = x, a, p, u, m, flux
    return output, _periodic(*(seams[name] for name in PERIODIC))


def _evidence(root, level):
    base = Path(root) / "benchmarks" / "verification" / "p4119" / f"run-{9 + LEVELS.index(level):02d}"
    proof = json.loads(base.with_suffix(".walls").read_bytes())
    raw = base.with_suffix(".json").read_bytes()
    run = json.loads(raw)
    grid = run["grid"]["diagnostic"]
    rig = run["grid"]["domain"]["rig"]
    if (
        hashlib.sha256(raw).hexdigest() != proof["history_sha256"]
        or grid["sha256"] != proof["grid_sha256"]
        or grid["level"] != level
        or proof["solver_iteration"] != 1800
        or proof["j"] != "1.100"
        or proof["sector_multiplier"] != COPIES
        or rig["rps"] != SHAFT_RPS
        or rig["rho"] != 998.2
    ):
        raise ValueError("Unmatched structured P4119 run")
    final = run["history"]["1.100"][-1]
    if final["solver_iteration"] != 1800:
        raise ValueError("Unmatched monitor iteration")
    return proof, grid, final["loads"]


def _row(root, level, zones, periodic):
    proof, grid, loads = _evidence(root, level)
    sums = _sums(zones, periodic)
    for wall in WALLS:
        key = wall.removesuffix("_wall")
        item = zones[wall]
        _same(item["pressure_N"] + item["shear_N"], loads["thrust_" + key], key + " thrust")
        _same(item["moment_Nm"], loads["torque_" + key], key + " torque")
    for key in ("pressure_N", "shear_N"):
        _same(zones["blade_wall"][key], proof["blade_integral"][key], "blade " + key)
    for name in PLANES:
        plane = proof["angular_transport"][name]
        _same(zones[name]["mass_kg_s"], plane["mass_flow_kg_s"], name + " mass")
        _same(zones[name]["angular_Nm"], plane["angular_momentum_flux_Nm"], name + " moment")
    ref = float(OPEN_WATER[OPEN_WATER[:, 0] == 1.1, 1][0]) * 998.2 * SHAFT_RPS**2 * D_M**4
    return dict(
        level=level,
        cells=grid["cells"],
        **{key: proof[key] for key in IDENTITY},
        reference_N=ref,
        blade_N=loads["thrust_blade"],
        hub_N=loads["thrust_hub"],
        blade_deficit_N=ref - loads["thrust_blade"],
        zones=zones,
        periodic=periodic,
        sums=sums,
    )


def build_archive(root, saved):
    """Require original runs, cases and data. The previous archive remains untouched."""
    rows = []
    for level in LEVELS:
        stem = Path(saved) / f"p-structured-{level}" / "transport"
        proof, grid, _ = _evidence(root, level)
        # Verifies all four source hashes, velocity frame, iteration, units,
        # mesh counts, inlet condition and axial plane orientations.
        inspect_transport(stem, checkpoint=proof)
        zones, periodic = _integrate(stem, grid)
        rows.append(_row(root, level, zones, periodic))
    return dict(
        study="DTMB P4119 structured",
        J=1.1,
        iteration=1800,
        inlet_m_s=SPEED,
        basis="Full rotor. Positive +X force on water, -X shaft moment and outward flux.",
        seam="Master mass flux with opposite sign on the matched periodic shadow.",
        limitations=LIMITS,
        levels=rows,
    )


# Fixed archive for the three historical runs. New studies require new identities.
ARCHIVE_SHA256 = "5967851bd9e02509918c49dc8ae7ecdfc0b511b209757e6231dc7fdb7b74a529"


def load_archive(root):
    """Validate the saved summary against its original runs without a Fluent installation."""
    raw = (Path(root) / "docs" / "control-volume.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected control-volume archive digest")
    archive = json.loads(raw)
    for level, row in zip(LEVELS, archive["levels"], strict=True):
        rebuilt = _row(root, level, row["zones"], row["periodic"])
        if rebuilt != row:
            raise ValueError("Unmatched control-volume operands or source identities")
    return archive


def control_volume_markdown(root):
    """Informational section only. Qualification must use measured coefficients."""
    heading = "## P4119 · momentum diagnostics at J = 1.100"
    try:
        rows = load_archive(root)["levels"]
    except (ArithmeticError, ValueError, KeyError, TypeError, IndexError, OSError):
        return heading + "\n\nVerified diagnostic unavailable. No acceptance criteria changed.\n"
    lines = [
        heading,
        "",
        "Final field at iteration 1,800. The reference comparison uses blade thrust only. "
        "The momentum check includes the blade and hub. Differences are integrated surface loads "
        "minus net outward convective transport, with positive axial force along +X and moment about −X.",
        "",
        "| Grid | Blade (N) | Blade shortfall (N) | Hub (N) | Axial difference (N) | Angular difference (N m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        sums = row["sums"]
        lines.append(
            f"| {row['level'].capitalize()} | {row['blade_N']:.4f} | {row['blade_deficit_N']:.4f} | "
            f"{row['hub_N']:+.4f} | {sums['axial_difference_N']:+.5f} | {sums['angular_difference_Nm']:+.5f} |"
        )
    lines += [
        "",
        LIMITS,
        "The axial difference is small compared with the light-load thrust deficit. "
        "Investigate blade pressure distributions and include the unresolved terms before interpreting the torque difference.",
        "",
        f"Diagnostic archive docs/control-volume.json · SHA-256 `{ARCHIVE_SHA256}`",
    ]
    return "\n".join(lines) + "\n"
