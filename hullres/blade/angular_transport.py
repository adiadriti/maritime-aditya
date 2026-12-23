"""Read-only absolute angular momentum transport from P4119 Fluent checkpoints.

The result covers convection through the two axial planes. A comparison with
blade torque alone cannot close a control-volume angular momentum budget.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

import h5py
import numpy as np

from .benchmark_checkpoint import _face_values, _wall_area, digest
from .p4119_reference import D_M


def _motion(centers, velocity):
    # The shaft points along -X, so (r cross U) dot axis = z V - y W.
    radius = np.hypot(centers[:, 1], centers[:, 2])
    specific = centers[:, 2] * velocity[:, 1] - centers[:, 1] * velocity[:, 2]
    tangential = np.divide(specific, radius, out=np.zeros_like(radius), where=radius > 0)
    return radius, specific, tangential


def _plane(centers, area, vectors, velocity, flux, *, inlet, rho, diameter, copies):
    direction = -1 if inlet else 1
    if np.any(direction * vectors[:, 0] >= 0) or not np.allclose(
        np.abs(vectors[:, 0]), area, rtol=1e-9, atol=1e-15
    ):
        raise ValueError("Expected axial planar faces with inward vertex winding")
    # Fluent stores signed, integrated mass flux, not flux per square metre.
    # Compare against velocity projected on the outward area vector. Pressure
    # corrections can make these two reconstructions slightly different.
    projected = -rho * np.einsum("ij,ij->i", velocity, vectors)
    if direction * flux.sum() <= 0 or direction * projected.sum() <= 0:
        raise ValueError("Wrong integrated mass flux direction")
    radius, specific, tangential = _motion(centers, velocity)

    def summary(mask):
        if not np.any(mask):
            raise ValueError("No faces in the outer annulus")
        weights = area[mask]
        return dict(
            faces_in_sector=int(mask.sum()),
            area_m2=float(weights.sum() * copies),
            mass_flow_kg_s=float(flux[mask].sum() * copies),
            angular_momentum_flux_Nm=float(np.dot(flux[mask], specific[mask]) * copies),
            area_mean_tangential_velocity_m_s=float(np.average(tangential[mask], weights=weights)),
            area_mean_tangential_speed_m_s=float(np.average(np.abs(tangential[mask]), weights=weights)),
        )

    return dict(
        **summary(np.ones(len(flux), dtype=bool)),
        projected_mass_flow_kg_s=float(projected.sum() * copies),
        outer_annulus=summary(radius >= 2 * diameter),
    )


def _profile(centers, area, velocity, diameter):
    x = centers[:, 0] / diameter
    _, _, tangential = _motion(centers, velocity)
    profile = []
    for lo in range(-4, 8):
        mask = (x >= lo) & (x < lo + 1)
        if mask.any():
            profile.append(
                dict(
                    start_x_over_D=lo,
                    end_x_over_D=lo + 1,
                    faces_in_sector=int(mask.sum()),
                    area_mean_tangential_velocity_m_s=float(np.average(tangential[mask], weights=area[mask])),
                )
            )
    return profile


def _check_run(run):
    grid = run["grid"]
    diagnostic = grid["diagnostic"]
    rig = grid["domain"]["rig"]
    if (
        rig["code"] != "p4119"
        or rig["blades"] != 3
        or not np.allclose([rig["diameter"], diagnostic["D_m"]], D_M, rtol=0, atol=1e-12)
        or not np.isfinite([rig["rho"], rig["rps"]]).all()
        or min(rig["rho"], rig["rps"]) <= 0
        or diagnostic.get("study")
        not in {"p4119-structured", "p4119-openwater-shaft", "p4119-ittc-stepped-shaft"}
        or diagnostic["units_per_m"] != 1
        or diagnostic["sector_angle_deg"] != 120
        or diagnostic["rotation_axis"] != [-1, 0, 0]
        or diagnostic["origin_m"] != [0, 0, 0]
        or diagnostic["sector_multiplier"] != 3
        or run["sector_multiplier"] != 3
        or grid["sha256"] != diagnostic["sha256"]
        or run["load_basis"] != "full annulus"
        or run["radial_boundary"] != "symmetry"
        or run["numerical_methods"]["expert"]["velocity_formulation"] != "absolute"
        or not np.allclose(
            [diagnostic["x_inlet_m"], diagnostic["x_outlet_m"], diagnostic["radius_m"]],
            np.array([-4.0, 8.0, 5.0]) * D_M,
            rtol=0,
            atol=1e-9,
        )
    ):
        raise ValueError("Expected a structured P4119 sector in SI with absolute velocity")
    return rig, diagnostic


def inspect_transport(stem, checkpoint=None):
    """Audit the final point from the common stem of .json, .cas.h5 and .dat.h5.

    If supplied, checkpoint is the wall report for that same point, or its
    partially built dictionary. The input files and dictionary are read only.
    """
    base = Path(stem)
    history, case, data = (base.with_suffix(ext) for ext in (".json", ".cas.h5", ".dat.h5"))
    run = json.loads(history.read_text(encoding="utf-8"))
    rig, grid = _check_run(run)
    j = next(reversed(run["history"]))
    last = run["history"][j][-1]
    iteration = last["solver_iteration"]
    copies = run["sector_multiplier"]
    ids = dict(
        j=j,
        solver_iteration=iteration,
        sector_multiplier=copies,
        grid_sha256=grid["sha256"],
        history_sha256=digest(history),
        case_sha256=digest(case),
        data_sha256=digest(data),
    )
    if checkpoint is not None and any(checkpoint.get(k) != v for k, v in ids.items()):
        raise ValueError("Transport fields and checkpoint identity differ")
    result = dict(
        **ids,
        axis=[-1, 0, 0],
        origin_m=[0, 0, 0],
        diameter_m=D_M,
        basis="Full annulus. Positive mass flow leaves the domain. Positive swirl follows the shaft about -X.",
        fields="results/1/phase-1/faces SV_FLUX in kg/s and absolute SV_U, SV_V, SV_W in m/s",
        geometry="meshes/1 face connectivity and area-weighted face centers in m",
        method="Sector multiplier times sum of SV_FLUX * (z * SV_V - y * SV_W). Outer annulus uses face centers at r/D >= 2.",
        limitations=(
            "Axial-plane convection only. Excludes pressure, wall and diffusive moments and "
            "angular momentum storage. This quantity alone cannot establish torque balance, "
            "load error or convergence."
        ),
    )
    with h5py.File(case, "r") as source, h5py.File(data, "r") as solution:
        mesh = source["meshes/1"]
        fields = solution["results/1/phase-1/faces"]
        (nodes,) = mesh["nodes/coords"].values()
        (faces,) = mesh["faces/nodes"].values()
        if (
            int(nodes.attrs["minId"].item()) != 1
            or int(faces.attrs["minId"].item()) != 1
            or nodes.shape != (grid["nodes"], 3)
            or len(faces["nnodes"]) != grid["faces"]
        ):
            raise ValueError("Expected a matching single-partition, one-based grid")
        if "settings/Data Variables" in solution:
            metadata = solution["settings/Data Variables"][0].decode("utf-8", errors="replace")
            # Restarts include both the parent and the new checkpoint in save order.
            for line in metadata.splitlines():
                if "(autosave/solution-points" in line:
                    saved = re.findall(r"\((\d+)\s+\(unsteady\?", line)
                    if saved and int(saved[-1]) != iteration:
                        raise ValueError("Saved field iteration differs from the monitor record")
        counters = solution.get("results/residuals/phase-1/continuity/iterations")
        if counters is not None and (not len(counters) or counters[-1] != iteration):
            raise ValueError("Saved residual iteration differs from the monitor record")
        xyz = nodes[:]
        if not np.isfinite(xyz).all() or not np.allclose(
            [xyz[:, 0].min(), xyz[:, 0].max(), np.hypot(xyz[:, 1], xyz[:, 2]).max()],
            [-4 * D_M, 8 * D_M, 5 * D_M],
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError("Sector coordinates disagree with diameter or units")
        top = mesh["faces/zoneTopology"]
        names = top["name"][0].decode().split(";")
        limits = list(zip(top["minId"][:], top["maxId"][:], strict=True))
        if len(limits) != len(names):
            raise ValueError("Invalid face zone table")
        for name in ("inflow", "outflow", "outer_slip"):
            if names.count(name) != 1:
                raise ValueError(f"Expected exactly one {name} zone")
            lo, hi = map(int, limits[names.index(name)])
            if not 1 <= lo <= hi <= grid["faces"] or hi - lo + 1 != grid["boundary_faces"][name]:
                raise ValueError(f"Invalid {name} face range")
            centers, area, vectors = _wall_area(xyz, faces, lo, hi, vectors=True, moment_centers=True)

            def read(key):
                values = _face_values(fields, key, lo, hi)
                if values.shape != area.shape:
                    raise ValueError(f"Expected scalar values for {key}")
                return values

            velocity = np.column_stack([read(key) for key in ("SV_U", "SV_V", "SV_W")])
            if name == "outer_slip":
                result["outer_slip_profile"] = _profile(centers, area, velocity, D_M)
                continue
            inlet = name == "inflow"
            expected_x = (-4 if inlet else 8) * D_M
            if not np.allclose(centers[:, 0], expected_x, rtol=0, atol=1e-8):
                raise ValueError(f"Misplaced {name} plane")
            flux = read("SV_FLUX")
            plane = _plane(
                centers,
                area,
                vectors,
                velocity,
                flux,
                inlet=inlet,
                rho=rig["rho"],
                diameter=D_M,
                copies=copies,
            )
            if inlet:
                speed = float(j) * D_M * rig["rps"]
                expected = speed * plane["area_m2"] * rig["rho"]
                if (
                    speed <= 0
                    or not np.allclose(velocity[:, 0], speed, rtol=1e-5, atol=1e-7)
                    or not np.isclose(-plane["mass_flow_kg_s"], expected, rtol=1e-5, atol=1e-7)
                ):
                    raise ValueError("Inlet speed or mass flux disagrees with the stated advance ratio")
            if checkpoint is not None and not np.isclose(
                plane["mass_flow_kg_s"], checkpoint["flux"][name]["net_kg_s"] * copies, atol=1e-7, rtol=1e-9
            ):
                raise ValueError(f"Mass flow differs from {name} checkpoint")
            result[name] = plane
    result["net_angular_momentum_flux_Nm"] = sum(
        result[name]["angular_momentum_flux_Nm"] for name in ("inflow", "outflow")
    )
    return result
