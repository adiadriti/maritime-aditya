"""Licensed, single-frame Fluent verification for axisymmetric test rigs."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import re
from pathlib import Path
from datetime import datetime, timezone
import time


def _set(obj, value):
    if isinstance(value, str) and hasattr(obj, "allowed_values"):
        choices = obj.allowed_values() or []
        normalized = {str(x).casefold(): x for x in choices}
        if value.casefold() in normalized:
            value = normalized[value.casefold()]
        elif value == "Moving Wall" and "motion-bc-moving" in normalized:
            value = "motion-bc-moving"
        elif choices:
            print("REQUEST", value, "OPTIONS", choices, flush=True)
    obj.set_state(value)
    actual = obj()
    if isinstance(value, (int, float)):
        if math.isclose(float(actual), value, rel_tol=1e-7, abs_tol=1e-10):
            return
    if (value, actual) == ("constant", "value"):
        return
    if actual != value:
        raise RuntimeError(f"Fluent rejected {value!r}, read back {actual!r}")


def _inlet(bc, rig, j, *, turbulent_intensity=None, turbulent_viscosity_ratio=None):
    kind = "velocity-inlet" if j > 0 else "pressure-inlet"
    desired, other = (
        (bc.velocity_inlet, bc.pressure_inlet) if j > 0 else (bc.pressure_inlet, bc.velocity_inlet)
    )
    for name in list(other.get_object_names()):
        if name.split(":", 1)[0] != "inflow":
            continue
        bc.set_zone_type(zone_list=[name], new_type=kind)
    (name,) = [n for n in desired.get_object_names() if n.split(":", 1)[0] == "inflow"]
    inlet = desired[name]
    mom = inlet.momentum
    _set(mom.reference_frame, "Absolute")
    if j > 0:
        _set(mom.velocity_specification_method, "Magnitude, Normal to Boundary")
        _set(mom.velocity_magnitude.value, j * rig.diameter * rig.rps)
    else:
        _set(mom.gauge_total_pressure.value, 0.0)
    turb = inlet.turbulence
    ti = 0.01 if turbulent_intensity is None else float(turbulent_intensity)
    tvr = 1.0 if turbulent_viscosity_ratio is None else float(turbulent_viscosity_ratio)
    spec_choices = (
        turb.turbulence_specification.allowed_values()
        if hasattr(turb.turbulence_specification, "allowed_values")
        else []
    ) or []
    spec = (
        "Intermittency, Intensity and Viscosity Ratio"
        if any(str(x).casefold() == "intermittency, intensity and viscosity ratio" for x in spec_choices)
        else "Intensity and Viscosity Ratio"
    )
    _set(turb.turbulence_specification, spec)
    if hasattr(turb, "intermittency") and turb.intermittency.is_active():
        gamma_obj = turb.intermittency.value if hasattr(turb.intermittency, "value") else turb.intermittency
        _set(gamma_obj, 1.0)
    _set(turb.turbulent_intensity, ti)
    _set(turb.turbulent_viscosity_ratio, tvr)
    print("INLET", mom(), "TURB", turb(), flush=True)
    return kind, name


def _profile_walls(path, rig):
    # When both material regions were meshed, Fluent names their common
    # patches after the regions. Classify these using the actual radii.
    import h5py
    import numpy as np

    with h5py.File(path, "r") as h:
        faces = h["meshes/1/faces"]
        top = faces["zoneTopology"]
        names = top["name"][0].decode().split(";")
        nodes = h["meshes/1/nodes/coords"]
        coords = np.vstack([nodes[k][:] for k in sorted(nodes, key=int)])
        wall_patches = {}
        for idx, name in enumerate(names, 1):
            if not name.startswith("blade_wall-"):
                continue
            points = coords[faces["nodes"][str(idx)]["nodes"][:] - 1]
            rmax = 2 * np.hypot(points[:, 1], points[:, 2]).max() / rig.diameter
            if math.isclose(rmax, rig.hub_ratio, rel_tol=0.01):
                wall_patches[name] = "hub"
            elif math.isclose(rmax, 1.0, rel_tol=0.01):
                wall_patches[name] = "blade"
            else:
                raise ValueError("Unidentified rotor patch")
        return wall_patches


def periodic_multiplier(grid, rig):
    mesh = grid.get("diagnostic") or {}
    copies = mesh.get("sector_multiplier", 1)
    if type(copies) is not int or copies not in (1, rig.blades):
        raise ValueError("Unverified rotational sector count")
    if not math.isclose(copies * mesh.get("sector_angle_deg", 360.0), 360.0, abs_tol=1e-7):
        raise ValueError("Sector does not close the full annulus")
    if copies != 1:
        counts = mesh["boundary_faces"]
        if counts["periodic_minus"] <= 0 or counts["periodic_minus"] != counts["periodic_plus"]:
            raise ValueError("Nonconformal periodic sectors")
    return copies


def periodic_pair(S, bc):
    # Rotation axis is read from the adjacent rotating cell zone.
    pair = {"periodic_minus", "periodic_plus"}
    if not pair.issubset(bc.wall.get_object_names()):
        raise ValueError("Missing matching periodic patches")
    cmd = S.mesh.modify_zones.make_periodic
    result = cmd(
        zone_name="periodic_minus", shadow_zone_name="periodic_plus", rotate_periodic=True, create=True
    )
    periodic = list(bc.periodic.get_object_names())
    print("PERIODIC PAIR", result, periodic, bc.periodic(), flush=True)
    if pair.intersection(bc.wall.get_object_names()) or not periodic:
        raise RuntimeError("Fluent did not establish a conformal periodic pair")


def annulus_loads(values, copies):
    # Report definitions return dimensional, local forces and moments. A
    # scalar surface average (e.g. wall shear) is invariant under replication.
    return {k: (v * copies if k.startswith(("thrust_", "torque_")) else v) for k, v in values.items()}


def setup(
    session,
    rig,
    j,
    patches=None,
    copies=1,
    algebraic_transition=False,
    *,
    transition_model=None,
    turbulent_intensity=None,
    turbulent_viscosity_ratio=None,
):
    from ..solver_pyfluent import ensure_water, _set_pseudo_transient

    S = session.settings
    bc = S.setup.boundary_conditions
    print("ZONES", list(bc.wall.get_object_names()), flush=True)
    _set(S.setup.general.solver.type, "pressure-based")
    _set(S.setup.general.solver.time, "steady")
    if transition_model == "transition-sst":
        _set(S.setup.models.viscous.model, "transition-sst")
        print("TRANSITION", S.setup.models.viscous.model(), flush=True)
    else:
        _set(S.setup.models.viscous.model, "k-omega")
        _set(S.setup.models.viscous.k_omega_model, "sst")
        if algebraic_transition:
            module = S.setup.models.viscous.transition_module
            choices = module.allowed_values()
            print("SST TRANSITION OPTIONS", choices, flush=True)
            opts = [
                x
                for x in choices
                if str(x).casefold().replace("_", "-") in {"gamma-algebraic", "algebraic", "algebraic-transition"}
            ]
            if len(opts) != 1:
                raise ValueError("Solver does not offer a unique algebraic transition model")
            _set(module, opts[0])
            print("TRANSITION", module(), flush=True)
        elif transition_model is not None:
            module = S.setup.models.viscous.transition_module
            choices = module.allowed_values()
            print("SST TRANSITION OPTIONS", choices, flush=True)
            _set(module, transition_model)
            print("TRANSITION", module(), flush=True)
    ensure_water(S.setup.materials, print)
    water = S.setup.materials.fluid["water-liquid"]
    for attr, value in ((water.density, rig.rho), (water.viscosity, rig.mu)):
        _set(attr.option, "value" if "value" in attr.option.allowed_values() else "constant")
        _set(attr.value, value)
    fluids = S.setup.cell_zone_conditions.fluid
    (zone,) = fluids.get_object_names()
    f = fluids[zone]
    _set(f.general.material, "water-liquid")
    frame = f.reference_frame
    _set(frame.frame_motion, True)
    for i, axis in enumerate([-1.0, 0.0, 0.0]):
        _set(frame.reference_frame_axis_direction[i].value, axis)
        _set(frame.reference_frame_axis_origin[i].value, 0.0)
    _set(frame.mrf_omega.value, 2 * math.pi * rig.rps)
    print("FRAME", frame(), flush=True)
    if copies > 1:
        periodic_pair(S, bc)
    # Imported compound region names can include the far-field patch label.
    # Only an exact token or a numerical Fluent suffix denotes a boundary.
    for name in list(bc.symmetry.get_object_names()):
        if name in (patches or {}):
            bc.set_zone_type(zone_list=[name], new_type="wall")
    for token, kind in [
        ("outer_slip", "symmetry"),
        ("inflow", "velocity-inlet"),
        ("outflow", "pressure-outlet"),
    ]:
        for wall in list(bc.wall.get_object_names()):
            if wall.split(":", 1)[0] == token:
                bc.set_zone_type(zone_list=[wall], new_type=kind)
    for zone_name in list(bc.outflow.get_object_names()):
        bc.set_zone_type(zone_list=[zone_name], new_type="pressure-outlet")
    walls = list(bc.wall.get_object_names())
    groups = {
        key: [w for w in walls if ((patches[w] == key) if patches and w in patches else key + "_wall" in w)]
        for key in ("blade", "hub", "nozzle", "shaft")
    }
    if (
        not groups["blade"]
        or not groups["hub"]
        or bool(groups["nozzle"]) != (rig.code == "ka470")
        or (bool(groups["shaft"]) and rig.code != "p4119")
        or sum(map(len, groups.values())) != len(walls)
    ):
        raise RuntimeError(f"Wrong load partition {walls}")
    if len(bc.symmetry.get_object_names()) != 1:
        raise RuntimeError("Invalid far-field zone")
    for name in walls:
        wall = bc.wall[name].momentum
        stationary = name in groups["nozzle"] or name in groups["shaft"]
        _set(wall.wall_motion, "Moving Wall")
        _set(wall.relative, "Absolute" if stationary else "Relative to Adjacent Cell Zone")
        _set(wall.velocity_spec, "Rotational")
        if wall.rotation_axis_origin.is_active():
            wall.rotation_axis_origin = [0.0, 0.0, 0.0]
        if wall.rotation_axis_direction.is_active():
            wall.rotation_axis_direction = [-1.0, 0.0, 0.0]
        _set(wall.rotation_speed.value, 0.0)
        print("WALL", name, wall(), flush=True)
    (out,) = bc.pressure_outlet.get_object_names()
    outlet = bc.pressure_outlet[out].momentum
    _set(outlet.gauge_pressure.value, 0.0)
    print("OUTLET", outlet(), flush=True)
    if outlet.backflow_reference_frame.is_active():
        _set(outlet.backflow_reference_frame, "Absolute")
    inlet_kw = {}
    if turbulent_intensity is not None:
        inlet_kw["turbulent_intensity"] = turbulent_intensity
    if turbulent_viscosity_ratio is not None:
        inlet_kw["turbulent_viscosity_ratio"] = turbulent_viscosity_ratio
    kind, name = _inlet(bc, rig, j, **inlet_kw)
    _set(S.solution.methods.p_v_coupling.flow_scheme, "Coupled")
    if not _set_pseudo_transient(session, print):
        raise ValueError("Pseudo-transient method unavailable")
    _set(S.solution.monitor.residual.options.criterion_type, "none")
    print("METHODS", S.solution.methods(), flush=True)
    rd = S.solution.report_definitions
    reports = []
    for key, zones in groups.items():
        if not zones:
            continue
        thrust = "thrust_" + key
        rd.drag[thrust] = dict(zones=zones, force_vector=[-1.0, 0.0, 0.0], report_output_type="Drag Force")
        print("FORCE", rd.drag[thrust]())
        reports.append(thrust)
        if key != "nozzle":
            tq = "torque_" + key
            rd.moment[tq] = dict(
                zones=zones, mom_center=[0.0, 0.0, 0.0], mom_axis=[1.0, 0.0, 0.0], report_output_type="Moment"
            )
            print("TORQUE", rd.moment[tq]())
            reports.append(tq)
        if key not in ("hub", "shaft"):
            # Native GPU report fields in 26.1 include wall shear, but omit y+.
            yp = "mean_shear_pa_" + key
            rd.surface[yp] = dict(report_type="surface-areaavg", field="wall-shear", surface_names=zones)
            reports.append(yp)
    initialize_inlet(S, kind, name)
    return reports


def initialize_inlet(S, kind, name):
    init = S.solution.initialization
    _set(init.initialization_type, "standard")
    _set(init.reference_frame, "absolute")
    init.compute_defaults(from_zone_type=kind, from_zone_name=name)
    init.standard_initialize()


def set_next_point(S, rig, j, carry_inflow, *, turbulent_intensity=None, turbulent_viscosity_ratio=None):
    """At zero tow speed a pressure inlet alone does not remove the previous bulk velocity."""
    inlet_kw = {}
    if turbulent_intensity is not None:
        inlet_kw["turbulent_intensity"] = turbulent_intensity
    if turbulent_viscosity_ratio is not None:
        inlet_kw["turbulent_viscosity_ratio"] = turbulent_viscosity_ratio
    kind, name = _inlet(S.setup.boundary_conditions, rig, j, **inlet_kw)
    if j == 0 and not carry_inflow:
        print("BOLLARD RESET · standard initialization from absolute total pressure", flush=True)
        initialize_inlet(S, kind, name)


def measurement(rig, j, loads):
    denom = rig.rho * rig.rps**2 * rig.diameter**4
    kt = loads["thrust_blade"] / denom
    kq10 = 10 * loads["torque_blade"] / (denom * rig.diameter)
    if kq10 == 0 or any(not math.isfinite(x) for x in loads.values()):
        raise ValueError("Invalid force monitor")
    nozzle = loads.get("thrust_nozzle", 0.0) / denom
    total = kt + nozzle
    eta = j * total * 10 / (2 * math.pi * kq10) if j > 0 else (max(0, total) / math.pi) ** 1.5 * 5 / kq10
    if rig.code == "ka470":
        return {"KT_rotor": kt, "KT_nozzle": nozzle, "KT_total": total, "10KQ": kq10, "eta": eta}
    return {"KT": kt, "10KQ": kq10, "eta_0": eta}


def settled(samples):
    """Conservative early stop. Do not use the size or sign of reference errors."""
    if len(samples) < 5 or samples[-1]["iteration"] < 200:
        return False
    tail = samples[-5:]
    for row in tail:
        residuals = row.get("residual_row") or []
        if len(residuals) < 7 or not all(
            math.isfinite(float(x)) and 0 <= float(x) < 1e-3 for x in residuals[1:7]
        ):
            return False
    if any(b["solver_iteration"] - a["solver_iteration"] != 20 for a, b in zip(tail, tail[1:])):
        return False
    for key in ("thrust_blade", "torque_blade", "thrust_nozzle"):
        if key not in tail[-1]["loads"]:
            continue
        q = [row["loads"][key] for row in tail]
        if min(q) <= 0 or max(q) - min(q) > 0.005 * abs(sum(q) / len(q)):
            return False
    return True


def restart_record(stem, grid):
    """Reject a mismatched field before acquiring a Fluent seat."""
    from .benchmark_checkpoint import digest

    src = Path(stem)
    record = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
    checkpoint = src.with_suffix(".walls")
    if not checkpoint.is_file():
        raise ValueError("Missing restart checksums. Run the inspect action for the previous label first.")
    hashes = json.loads(checkpoint.read_text(encoding="utf-8"))
    if (
        record["grid"]["sha256"] != grid["sha256"]
        or hashes["grid_sha256"] != grid["sha256"]
        or record["grid"]["domain"]["rig"] != json.loads(json.dumps(grid["domain"]["rig"]))
    ):
        raise ValueError("Restart is for a different mesh or rig")
    for key, ext in (("history", ".json"), ("case", ".cas.h5"), ("data", ".dat.h5")):
        if digest(src.with_suffix(ext)) != hashes[key + "_sha256"]:
            raise ValueError(f"Restart {key} differs from the inspected file")
    return record, hashes


def solve(args, rig, launch):
    from ..solver_pyfluent import _first_number, cell_count

    if args.diagnostic_tet:
        path = Path("grid.msh").resolve()
        report = json.loads(Path("mesh_check.json").read_text())
        if (
            report["water_regions"] != 1
            or report.get("nonpositive_cells", report.get("nonpositive_tets")) != 0
            or report["units_per_m"] != 1
            or report["code"] != rig.code
            or report["D_m"] != rig.diameter
        ):
            raise ValueError("Invalid diagnostic tetrahedral grid")
        grid = dict(
            domain=dict(rig=asdict(rig), sha256=report.get("source_stl_sha256") or report["source_sha256"]),
            sha256=report["sha256"],
            units_per_m=1,
            cells=report["cells"],
            layers=report.get("layer_count", 0),
            diagnostic=report,
        )
    else:
        path = Path("grid.msh.h5").resolve()
        grid = json.loads(Path("grid.json").read_text())
    with path.open("rb") as stream:
        if (
            grid["domain"]["rig"]["code"] != rig.code
            or grid["sha256"] != hashlib.file_digest(stream, "sha256").hexdigest()
        ):
            raise ValueError("Inconsistent grid metadata")
    if grid.get("units_per_m") != 1:
        raise ValueError("A checked SI mesh is required")
    result = Path(args.label + ".json")
    for existing in [result, result.with_suffix(".cas.h5"), result.with_suffix(".dat.h5")]:
        if existing.exists():
            raise FileExistsError(existing)
    schedule = args.j or rig.advance_ratios
    copies = periodic_multiplier(grid, rig)
    if args.independent:
        for point in schedule[:-1]:
            for suffix in ("cas.h5", "dat.h5", "json"):
                target = Path(f"{args.label}-J{round(1000 * point):04d}.{suffix}")
                if target.exists():
                    raise FileExistsError(target)
    previous, hashes = restart_record(args.restart, grid) if args.restart else (None, None)
    if args.continue_point and float(next(reversed(previous["history"]))) != schedule[0]:
        raise ValueError("Can only continue the same final advance ratio")
    with launch(args, "solver") as session:
        S = session.settings
        if args.restart:
            if previous["version"] != str(session.get_fluent_version()):
                raise ValueError("Restart is for a different solver release")
            S.file.read_case_data(file_name=str(Path(args.restart + ".cas.h5").resolve()))
        else:
            S.file.read_mesh(file_name=str(path))
        solids = list(S.setup.cell_zone_conditions.solid.get_object_names())
        patches = {}
        if solids:
            if args.diagnostic_tet or rig.code != "p4119" or solids != ["blade_wall"]:
                raise ValueError(f"Unexpected solid zones {solids}")
            patches = _profile_walls(path, rig)
            if sorted(patches.values()) != ["blade", "hub"]:
                raise ValueError("Cannot distinguish blade and hub")
            print("SOLID REGIONS", solids, patches, flush=True)
            S.mesh.modify_zones.delete_cell_zone(cell_zones=solids)
        S.mesh.check()
        cells = cell_count(session, {}, print)
        print("GRID INFO", cells, flush=True)
        if args.diagnostic_tet and grid.get("cells")!=cells:
            raise ValueError("Imported Fluent cell count disagrees with the grid receipt")
        rd = S.solution.report_definitions
        inlet_ti = getattr(args, "inlet_turbulence_intensity", None)
        inlet_tvr = getattr(args, "inlet_viscosity_ratio", None)
        trans_opt = getattr(args, "transition_model", None)
        if args.restart:
            bc = S.setup.boundary_conditions
            reports = ["thrust_blade", "torque_blade", "thrust_hub", "torque_hub", "mean_shear_pa_blade"]
            if rig.code == "ka470":
                reports += ["thrust_nozzle", "mean_shear_pa_nozzle"]
            if any("shaft_wall" in w for w in bc.wall.get_object_names()):
                reports += ["thrust_shaft", "torque_shaft"]
            (out,) = bc.pressure_outlet.get_object_names()
            outlet = bc.pressure_outlet[out].momentum
            print("RESTART OUTLET", outlet(), flush=True)
            if outlet.backflow_reference_frame.is_active():
                _set(outlet.backflow_reference_frame, "Absolute")
            if not args.continue_point:
                set_next_point(
                    S,
                    rig,
                    schedule[0],
                    args.carry_inflow,
                    turbulent_intensity=inlet_ti,
                    turbulent_viscosity_ratio=inlet_tvr,
                )
        else:
            reports = setup(
                session,
                rig,
                schedule[0],
                patches,
                copies,
                args.algebraic_transition,
                transition_model=trans_opt,
                turbulent_intensity=inlet_ti,
                turbulent_viscosity_ratio=inlet_tvr,
            )
        if (
            args.continue_point
            and previous.get("radial_boundary") == "ambient total pressure"
            and not args.open_radial
        ):
            raise ValueError("Restart did not request the previous open radial boundary")
        if args.open_radial and not (
            previous and previous.get("radial_boundary") == "ambient total pressure"
        ):
            bc = S.setup.boundary_conditions
            (name,) = bc.symmetry.get_object_names()
            if not name.startswith("outer_slip"):
                raise ValueError("Unknown radial boundary")
            bc.set_zone_type(zone_list=[name], new_type="pressure-inlet")
            opening = bc.pressure_inlet[name]
            _set(opening.momentum.reference_frame, "Absolute")
            _set(opening.momentum.gauge_total_pressure.value, 0.0)
            _set(opening.turbulence.turbulence_specification, "Intensity and Viscosity Ratio")
            _set(opening.turbulence.turbulent_intensity, 0.01)
            _set(opening.turbulence.turbulent_viscosity_ratio, 1.0)
            print("RADIAL OPENING", name, opening.momentum(), flush=True)
        record = dict(
            transition_model=previous.get("transition_model")
            if previous
            else (
                S.setup.models.viscous.model()
                if trans_opt == "transition-sst"
                else (
                    S.setup.models.viscous.transition_module()
                    if (args.algebraic_transition or trans_opt)
                    else None
                )
            ),
            radial_boundary="ambient total pressure" if args.open_radial else "symmetry",
            continued_same_point=args.continue_point,
            independent_points=args.independent,
            sector_multiplier=copies,
            numerical_methods=S.solution.methods(),
            load_basis="full annulus",
            started=datetime.now(timezone.utc).isoformat(),
            grid=grid,
            cells=cells,
            version=str(session.get_fluent_version()),
            gpu_requested=args.gpu,
            restart=args.restart,
            restart_history_sha256=hashes["history_sha256"] if hashes else None,
            bollard_initialization=(
                "continued"
                if args.continue_point
                else "inherited"
                if args.carry_inflow and (args.restart or schedule[0] != 0)
                else "from rest"
            )
            if 0 in schedule
            else None,
            history={},
        )
        if inlet_ti is not None or inlet_tvr is not None:
            record["inlet_turbulence"] = {
                "turbulent_intensity": 0.01 if inlet_ti is None else float(inlet_ti),
                "turbulent_viscosity_ratio": 1.0 if inlet_tvr is None else float(inlet_tvr),
            }
        transcript = []
        session.transcript.register_callback(transcript.append, keep_new_lines=True)
        for idx, j in enumerate(schedule):
            t0 = time.perf_counter()
            rows = []
            record["history"][f"{j:.3f}"] = rows
            if idx:
                inlet_kw = {}
                if inlet_ti is not None:
                    inlet_kw["turbulent_intensity"] = inlet_ti
                if inlet_tvr is not None:
                    inlet_kw["turbulent_viscosity_ratio"] = inlet_tvr
                if args.independent:
                    kind, name = _inlet(S.setup.boundary_conditions, rig, j, **inlet_kw)
                    initialize_inlet(S, kind, name)
                else:
                    set_next_point(S, rig, j, args.carry_inflow, **inlet_kw)
            max_steps = (args.bollard_iterations or args.iterations) if j == 0 else args.iterations
            if rig.code=="p4119" and j==1.1:
                max_steps=getattr(args,"light_load_iterations",None) or args.iterations
            for k in range(0, max_steps, 20):
                steps = min(20, max_steps - k)
                transcript.clear()
                S.solution.run_calculation.iterate(iter_count=steps)
                residuals = [
                    line.strip().split()
                    for line in "".join(transcript).splitlines()
                    if re.match(r"^\s*\d+\s+[-+0-9.]+[eE][+-]\d+\s+", line)
                ]
                if residuals and len(residuals[-1]) > 6:
                    print("Residual checkpoint", residuals[-1], flush=True)
                local = {r: float(_first_number(rd.compute(report_defs=[r]))) for r in reports}
                loads = annulus_loads(local, copies)
                row = dict(
                    iteration=k + steps,
                    last_reverse_flow_faces={
                        zone: int(count)
                        for count, zone in re.findall(
                            r"Reverse flow on (\d+) faces of (?:inlet|outlet) boundary \(([^)]+)\)",
                            "".join(transcript),
                        )
                    },
                    solver_iteration=int(residuals[-1][0]) if residuals else None,
                    residual_row=residuals[-1] if residuals else None,
                    elapsed_s=time.perf_counter() - t0,
                    local_loads=local,
                    loads=loads,
                    **measurement(rig, j, loads),
                )
                rows.append(row)
                print("LOADS", j, row, flush=True)
                tmp = result.with_suffix(".tmp")
                tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                tmp.replace(result)
                if args.until_steady and settled(rows):
                    print("Stable loads and residuals", j, flush=True)
                    break
            if args.independent and idx < len(schedule) - 1:
                name = f"{args.label}-J{round(1000 * j):04d}"
                S.file.write_case_data(file_name=str(Path(name + ".cas.h5").resolve()))
                Path(name + ".json").write_bytes(result.read_bytes())
        S.file.write_case_data(file_name=str((Path(args.label + ".cas.h5")).resolve()))
