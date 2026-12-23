"""Reintegrate dimensional monitor values and audit independent references.

The original EFD-labelled fields and reported CFD coefficients are never inputs
to this calculation. Reports keep them available as a separate historical view.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .benchmark_domain import RIGS
from .benchmark_solver import measurement
from .ka470_reference import reference_point
from .p4119_reference import OPEN_WATER, REFERENCE

RIG_CODES = {"DTMB_P4119": "p4119", "MARIN_KA470_19A": "ka470"}


def reference_values(rig, j):
    if rig.code == "ka470":
        return reference_point(j)
    (row,) = OPEN_WATER[OPEN_WATER[:, 0] == j]
    return dict(zip(("KT", "10KQ", "eta_0"), map(float, row[1:])))


def _finite(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Load or iteration is not a finite number")
    return float(value)


def _loads(rig, row, archived):
    if archived:
        if rig.code == "ka470":
            return dict(
                thrust_blade=_finite(row["T_rotor_N"]),
                torque_blade=_finite(row["Q_rotor_Nm"]),
                thrust_nozzle=_finite(row["T_nozzle_N"]),
            )
        return dict(thrust_blade=_finite(row["T_blades_N"]), torque_blade=_finite(row["Q_blades_Nm"]))
    names = ["thrust_blade", "torque_blade", "thrust_hub", "torque_hub"]
    if rig.code == "ka470":
        names.extend(["thrust_nozzle"])
    elif "thrust_shaft" in row["loads"]:
        names.extend(["thrust_shaft", "torque_shaft"])
    return {key: _finite(row["loads"][key]) for key in names}


def evaluate_history(rig, j, rows, archived):
    """Four saved blocks, with <=1% peak-to-peak force variation as a stationarity check."""
    if not isinstance(rows, list) or len(rows) < 4:
        raise ValueError("Fewer than four monitor records")
    iters = [_finite(row["iter" if archived else "iteration"]) for row in rows]
    if iters[0] <= 0 or min(np.diff(iters)) <= 0:
        raise ValueError("Monitor history is out of order")
    residual_peak = None
    if not archived:
        counters = [_finite(row["solver_iteration"]) for row in rows]
        if counters[0] < iters[0] or not np.array_equal(np.diff(counters), np.diff(iters)):
            raise ValueError("Incomplete solver iteration history")
        residuals = []
        for row, counter in zip(rows, counters):
            values = row["residual_row"]
            if not isinstance(values, list) or len(values) < 7 or int(values[0]) != counter:
                raise ValueError("Residual checkpoint is missing or mismatched")
            residuals.append(max(_finite(float(value)) for value in values[1:7]))
            if any(float(value) < 0 for value in values[1:7]):
                raise ValueError("Negative residual")
        residual_peak = max(residuals[-4:])
    tail = [_loads(rig, row, archived) for row in rows[-4:]]
    means = {name: math.fsum(q[name] for q in tail) / len(tail) for name in tail[0]}
    span = max(
        100 * (max(q[k] for q in tail) - min(q[k] for q in tail)) / max(abs(means[k]), 1e-12)
        for k in means
        if k in ("thrust_blade", "torque_blade", "thrust_nozzle")
    )
    calc = measurement(rig, j, means)
    raw_coefficients = [measurement(rig, j, sample) for sample in tail]
    ranges = {key: float(np.ptp([sample[key] for sample in raw_coefficients])) for key in calc}
    if any(not math.isfinite(v) for v in calc.values()):
        raise ValueError("Invalid averaged coefficient")
    return dict(
        averages=means,
        coefficients=calc,
        ranges=ranges,
        span_pct=span,
        stable=bool(span <= 1),
        residual_peak=residual_peak,
        solver_first=None if archived else counters[-4],
        solver_last=None if archived else counters[-1],
        first=iters[-4],
        last=iters[-1],
    )


def _check_rig(rig, source, archived):
    if archived:
        geom = source["geometry"]
        fields = ("D_m", "shaft_rps", "Z", "hub_ratio")
        mesh = source["mesh"]["cell_count"]
        solver = source["solver_version"]
        history = source["convergence_history"]
    else:
        grid = source["grid"]
        geom = grid["domain"]["rig"]
        fields = ("diameter", "rps", "blades", "hub_ratio")
        if geom["code"] != rig.code or (geom["rho"], geom["mu"]) != (rig.rho, rig.mu):
            raise ValueError("Wrong test conditions")
        from .benchmark_solver import periodic_multiplier, annulus_loads

        copies = periodic_multiplier(grid, rig)
        if copies != source.get("sector_multiplier", 1):
            raise ValueError("Wrong sector expansion")
        if copies > 1:
            if source.get("load_basis") != "full annulus":
                raise ValueError("Unknown load basis")
            for series in source["history"].values():
                for row in series:
                    if annulus_loads(row["local_loads"], copies) != row["loads"]:
                        raise ValueError("Sector and full-annulus forces disagree")
        mesh = source.get("cells") or grid["cells"]
        if grid["units_per_m"] != 1:
            raise ValueError("Unverified scale")
        solver = source["version"] + " · single rotating frame · SST"
        if source.get("transition_model"):
            solver += " · " + source["transition_model"]
        history = source["history"]
    if [_finite(geom[k]) for k in fields] != [rig.diameter, rig.rps, rig.blades, rig.hub_ratio]:
        raise ValueError("Wrong model or shaft speed")
    if not isinstance(history, dict) or _finite(mesh) <= 0:
        raise ValueError("Missing grid or history")
    return history, mesh, solver


def compare(entry, data, *, source, label, archived, scoped=False):
    from ..validation_suite import _status_badge_label, _verdict, _error

    rig = RIGS[RIG_CODES[entry["code"]]]
    ka = rig.code == "ka470"
    history, cells, solver = _check_rig(rig, data, archived)
    notes = [
        "Load check uses the last four monitor samples for each J. A peak-to-peak span above 1% flags drift. "
        "Stationary loads alone do not establish mesh independence or experimental uncertainty."
    ]
    if ka:
        citation = "Oosterveld (1970), Table 4 · Ka 4-70 / 19A, P/D = 1 · corrected series"
        notes.append(
            "Published series fit with the 1972 total-thrust term A₂₂. Rotor thrust equals total minus nozzle. "
            "At J = 0 the displayed value is the static merit coefficient. Open-water efficiency is zero."
        )
    else:
        citation = REFERENCE
        notes.append(
            "Blade loads exclude the hub. The reference uses the measured open-water table, including its "
            "printed efficiencies. They differ slightly from ratios of the rounded thrust and torque coefficients."
        )
    if archived:
        notes.append(
            "The same archived Fluent loads are normalized with 998.2 kg/m³. This isolates the effect of "
            "the reference and averaging. It does not validate the rebuilt geometry."
        )
        notes.append(
            "The saved rotor has 1.92 mm clearance instead of 1 mm and a different nozzle section."
            if ka
            else "The archived blade has a 0.15 mm trailing edge at 0.7R. The specified edge is 0.508 mm."
        )
    else:
        if data.get("restart"):
            notes.append(
                "Continued from a saved solution on the same grid. The iteration ranges below use Fluent counters."
            )
        copies = data.get("sector_multiplier", 1)
        extent = (
            "Full annulus"
            if copies == 1
            else f"Rotationally periodic {360 / copies:g}° sector with full-propeller loads (×{copies})"
        )
        notes.append(
            extent
            + ". The rotating frame uses absolute inlet conditions and separate blade and hub load monitors."
        )
        if data.get("independent_points"):
            notes.append("Fresh initialization and separate field for each advance ratio.")
        if data.get("radial_boundary") == "ambient total pressure":
            notes.append(
                "Sensitivity check only. The side boundary admits ambient flow at zero gauge total pressure."
            )

        if ka:
            mode = data.get("bollard_initialization")
            if mode == "inherited" or (
                not mode and data.get("restart") and next(iter(history), None) == "0.400"
            ):
                notes.append(
                    "Bollard inherited the towing flow. A pressure inlet alone may leave a significant axial current. Treat the static result as a starting-field sensitivity test."
                )
            elif mode == "from rest":
                notes.append(
                    "Bollard used a fresh absolute-frame initialization from the zero total-pressure inlet."
                )
    points = []
    summaries = {}
    stable = True
    residuals_ok = True
    schedule = sorted(rig.advance_ratios)
    if scoped:
        if archived or len(history) != 1 or float(next(iter(history))) not in schedule:
            raise ValueError("Single-point evidence requires a recognized condition")
        schedule = [float(next(iter(history)))]
        notes.append("Single-condition diagnostic. Other operating points are outside the scope of this run.")
    for j in schedule:
        condition = f"J = {j:.2f}" if ka else f"J = {j:.3f}"
        calculated = {}
        try:
            (series,) = [v for key, v in history.items() if math.isclose(float(key), j, abs_tol=1e-7)]
            sample = evaluate_history(rig, j, series, archived)
            summaries[f"{j:.3f}"] = sample
            calculated = sample["coefficients"]
            stable = stable and sample["stable"]
            if not sample["stable"]:
                notes.append(f"{condition} is still drifting. The reported differences are provisional.")
            first = sample["solver_first"] or sample["first"]
            last = sample["solver_last"] or sample["last"]
            note = f"{condition} · iterations {first:.0f}–{last:.0f} · maximum load span {sample['span_pct']:.3f}%."
            if not archived:
                peak = sample["residual_peak"]
                residuals_ok = residuals_ok and peak < 1e-3
                note += f" Largest sampled residual {peak:.3g}."
            notes.append(note)
        except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
            notes.append(f"{condition} lacks a unique, complete monitor history.")
        for key, ref in reference_values(rig, j).items():
            cfd = calculated.get(key)
            metric = ("eta_BP" if j == 0 else "eta_0") if key == "eta" else key
            err = _error(cfd, ref)
            points.append(
                dict(
                    condition=condition,
                    metric=metric,
                    unit="1",
                    reference=ref,
                    cfd=cfd,
                    delta=None if cfd is None else cfd - ref,
                    error_pct=err,
                    verdict=_status_badge_label(err),
                )
            )
    verdict = _verdict(points)
    status = "Geometry differs" if archived else "Single grid"
    if len(summaries) != len(schedule):
        status = "Partial run"
    elif not stable:
        status = "Loads drifting"
        if verdict == "PASS":
            verdict = "REVIEW"
    elif not residuals_ok:
        status = "High residuals"
        if verdict == "PASS":
            verdict = "REVIEW"
    if not archived and data["grid"].get("diagnostic"):
        status = "Diagnostic mesh" if status == "Single grid" else "Diagnostic · " + status.lower()
        diagnostic = data["grid"]["diagnostic"]
        if diagnostic.get("hexahedra") or diagnostic.get("hexes"):
            count = diagnostic.get("hexahedra") or diagnostic.get("hexes")
            region = "stationary duct" if diagnostic.get("duct_quads") else "blade"
            notes.append(
                f"Structured {region} block with {count:,} hexahedra. Hybrid grid with a tetrahedral core."
            )
        if diagnostic.get("nozzle_stations"):
            notes.append(
                f"19A nozzle with {diagnostic['nozzle_stations']} profile stations. Minimum clearance bound {1000 * diagnostic['tip_gap_lower_bound_m']:.4f} mm."
            )
        notes.append(
            "Independently generated diagnostic grid. Boundary layer and mesh sensitivity still require verification."
        )
        if verdict == "PASS":
            verdict = "REVIEW"
    if not archived:
        grid = data["grid"]
        quality = grid.get("min_orthogonality")
        if quality is not None:
            notes.append(f"Minimum Fluent orthogonal quality {_finite(quality):.5f}.")
            if quality < 0.01:
                notes.append("Poor-quality cells require local mesh refinement.")
            if quality < 0.01 and verdict == "PASS":
                verdict = "REVIEW"
        elif not grid.get("diagnostic") and verdict == "PASS":
            verdict = "REVIEW"
            notes.append("Missing Fluent mesh quality record.")
        if not residuals_ok:
            notes.append("One or more final residual checkpoints exceeded the 0.001 screening limit.")
    return dict(
        id=entry["id"],
        code=entry["code"],
        label=label,
        title=entry["title"],
        reference=citation,
        solver=solver,
        mesh_cells=cells,
        source=source,
        verdict=verdict,
        evidence_status=status,
        worst_error_pct=max(
            (abs(p["error_pct"]) for p in points if p["error_pct"] is not None), default=None
        ),
        points=points,
        limitations=notes,
        monitor_summary=summaries,
        scoped_condition=points[0]["condition"] if scoped else None,
        sector_multiplier=None if archived else data.get("sector_multiplier", 1),
    )


def _validate_sector_forces(details, key, data):
    """Every independent field must reproduce its last monitor without averaging."""
    if data.get("sector_multiplier", 1) == 1:
        return
    rig = data["grid"]["domain"]["rig"]
    last = data["history"][key][-1]
    if details["sector_multiplier"] != rig["blades"] or details["wall_field"] != "SV_WALL_YPLUS_UTAU":
        raise ValueError("Wrong sector or field")
    for kind in ["blade", "nozzle"] if rig["code"] == "ka470" else ["blade"]:
        part = details[kind + "_integral"]
        total = _finite(part["pressure_N"]) + _finite(part["shear_N"])
        if not math.isclose(_finite(part["thrust_N"]), total, abs_tol=1e-7):
            raise ValueError("Incomplete pressure and shear balance")
        if not math.isclose(total, last["loads"]["thrust_" + kind], rel_tol=0.001, abs_tol=1e-6):
            raise ValueError("Integrated thrust differs from force monitor")
    if not math.isclose(
        _finite(details["blade_integral"]["torque_Nm"]),
        last["loads"]["torque_blade"],
        rel_tol=0.001,
        abs_tol=1e-6,
    ):
        raise ValueError("Integrated torque differs from moment monitor")
    family = data["grid"].get("diagnostic", {}).get("study")
    if family not in {
        "19a-structured",
        "p4119-structured",
        "p4119-openwater-shaft",
        "p4119-ittc-stepped-shaft",
    }:
        return
    rotor = family in {"p4119-structured", "p4119-openwater-shaft", "p4119-ittc-stepped-shaft"}
    if family in {"p4119-openwater-shaft", "p4119-ittc-stepped-shaft"}:
        s_geom = details.get("shaft_geometry", {})
        if not 0.0 <= _finite(s_geom.get("max_grid_normal_m_s")) < 1.0e-7:
            raise ValueError("Unverified stationary shaft geometry")
        s_int = details.get("shaft_integral", {})
        s_tot = _finite(s_int["pressure_N"]) + _finite(s_int["shear_N"])
        if not math.isclose(_finite(s_int["thrust_N"]), s_tot, abs_tol=1e-7) or not math.isclose(
            s_tot, last["loads"]["thrust_shaft"], rel_tol=0.001, abs_tol=1e-6
        ):
            raise ValueError("Integrated shaft thrust differs from force monitor")
    part = "blade" if rotor else "nozzle"
    breakdown = details[part + "_bands"]
    if not breakdown["bands"]:
        raise ValueError("Missing integrated bands")
    for name in ["pressure_N", "shear_N", "thrust_N"] + (["torque_Nm"] if rotor else []):
        reference = _finite(details[part + "_integral"][name])
        summed = math.fsum(_finite(band[name]) for band in breakdown["bands"])
        if any(
            not math.isclose(total, reference, abs_tol=1.0e-6) for total in (_finite(breakdown[name]), summed)
        ):
            raise ValueError("Integrated bands disagree with the field")
    if rotor:
        transport = details["angular_transport"]
        for section in (breakdown, transport):
            for field in (
                "history_sha256",
                "grid_sha256",
                "case_sha256",
                "data_sha256",
                "j",
                "solver_iteration",
                "sector_multiplier",
            ):
                if (
                    details.get("segment_sha256", details[field])
                    if field == "history_sha256"
                    else details[field]
                ) != section[field]:
                    raise ValueError("Inconsistent field identity")
        net = 0.0
        for name in ("inflow", "outflow"):
            expected = details["sector_multiplier"] * _finite(details["flux"][name]["net_kg_s"])
            if not math.isclose(_finite(transport[name]["mass_flow_kg_s"]), expected, abs_tol=1.0e-7):
                raise ValueError("Transport disagrees with the boundary mass flux")
            net += _finite(transport[name]["angular_momentum_flux_Nm"])
        if not math.isclose(net, _finite(transport["net_angular_momentum_flux_Nm"]), abs_tol=1.0e-7):
            raise ValueError("Incorrect net angular momentum transport")
    elif len(breakdown["bands"]) != 10 or not 0 <= _finite(breakdown["max_grid_normal_m_s"]) < 1.0e-7:
        raise ValueError("Unverified stationary nozzle geometry")


def joined_history(first, last):
    """Combine independently initialized P4119 segments with unchanged numerical settings."""
    if (
        list(first["history"]) != ["1.100", "0.833"]
        or list(last["history"]) != ["0.500"]
        or not first["independent_points"]
        or first["restart"]
        or first["continued_same_point"]
        or first["grid"]["diagnostic"].get("study") != "p4119-structured"
        or first["grid"]["diagnostic"].get("level") != "fine"
        or dict(first, history=last["history"], started=last["started"]) != last
    ):
        raise ValueError("Incompatible independent P4119 segments")
    combined = dict(first, history={**first["history"], **last["history"]})
    for point, rows in combined["history"].items():
        end = 720 if point == "1.100" else 440
        if [row["solver_iteration"] for row in rows] != list(range(20, end + 1, 20)):
            raise ValueError("An independent segment has missing iterations")
    return combined


def _check_join(path, data, details):
    """Bind the combined history to both unmodified original monitor files."""
    locations = [path.parent / "segments" / (path.stem + suffix) for suffix in ("-first.json", "-last.json")]
    first, last = [file.read_bytes() for file in locations]
    if (
        joined_history(json.loads(first), json.loads(last)) != data
        or hashlib.sha256(first).hexdigest() != details["earlier_points"]["0.833"]["history_sha256"]
        or hashlib.sha256(last).hexdigest() != details["segment_sha256"]
    ):
        raise ValueError("Changed independent solver histories")


def attach_checkpoint(comparison, path, data):
    """Bind final-state diagnostics to the immutable run that produced them."""
    try:
        details = json.loads(path.with_suffix(".walls").read_text(encoding="utf-8"))
        j = next(reversed(data["history"]))
        if (
            details["grid_sha256"] != data["grid"]["sha256"]
            or details["history_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
            or details["j"] != j
            or details["solver_iteration"] != data["history"][j][-1]["solver_iteration"]
            or details["wall_field"] != "SV_WALL_YPLUS_UTAU"
        ):
            raise ValueError("Stale checkpoint")
        walls = details["walls"]
        has_shaft = data["grid"].get("diagnostic", {}).get("study") in {
            "p4119-openwater-shaft",
            "p4119-ittc-stepped-shaft",
        }
        names = (
            {"blade", "hub", "nozzle"}
            if data["grid"]["domain"]["rig"]["code"] == "ka470"
            else ({"blade", "hub", "shaft"} if has_shaft else {"blade", "hub"})
        )
        if set(walls) != names:
            raise ValueError("Wrong wall group")
        for wall in walls.values():
            for key in ("mean", "p95", "maximum", "area_over_1_pct", "area_over_5_pct", "area_over_30_pct"):
                if _finite(wall[key]) < 0:
                    raise ValueError("Invalid wall statistics")
            if not (wall["area_over_30_pct"] <= wall["area_over_5_pct"] <= wall["area_over_1_pct"] <= 100):
                raise ValueError("Inconsistent wall areas")
        flux = details["flux"]
        if details.get("sector_multiplier", 1) != data.get("sector_multiplier", 1):
            raise ValueError("Wrong sector count in field data")
        radial = data.get("radial_boundary") == "ambient total pressure"
        if set(flux) != ({"inflow", "outflow", "radial"} if radial else {"inflow", "outflow"}):
            raise ValueError("Open boundary accounting incomplete")
        if "segment_sha256" in details:
            _check_join(path, data, details)
            comparison["limitations"].append(
                "J = 0.500 was rerun independently after an interruption. The original two monitor files are verified separately."
            )
        _validate_sector_forces(details, j, data)
        if data.get("independent_points"):
            earlier = details["earlier_points"]
            if set(earlier) != set(data["history"]) - {j}:
                raise ValueError("Missing earlier field")
            for key, checkpoint in earlier.items():
                sample = data["history"][key][-1]
                if (
                    checkpoint["grid_sha256"] != details["grid_sha256"]
                    or checkpoint["j"] != key
                    or checkpoint["solver_iteration"] != sample["solver_iteration"]
                ):
                    raise ValueError("Unmatched field checkpoint")
                _validate_sector_forces(checkpoint, key, data)
                integ = checkpoint["blade_integral"]
                if not math.isclose(
                    _finite(integ["thrust_N"]), sample["loads"]["thrust_blade"], rel_tol=0.001, abs_tol=1e-6
                ):
                    raise ValueError("Blade pressure disagrees with force monitor")
                comparison["limitations"].append(
                    f"J = {key} · maximum blade y+ {_finite(checkpoint['walls']['blade']['maximum']):.3g} · mass imbalance {_finite(checkpoint['imbalance_pct']):.3g}%."
                )
        for key in flux:
            zone = flux[key]
            if (
                not (0 <= _finite(zone["reverse_faces"]) <= _finite(zone["faces"]))
                or _finite(zone["reverse_kg_s"]) < 0
            ):
                raise ValueError("Invalid boundary totals")
            _finite(zone["net_kg_s"])
        imbalance = _finite(details["imbalance_pct"])
        thrust = walls["blade"]
        note = (
            f"Final checkpoint at J = {j} only. Blade y+ has area-weighted mean {thrust['mean']:.3f}, "
            f"peak {thrust['maximum']:.2f} and {thrust['area_over_30_pct']:.3f}% of area above 30. "
            f"Net mass imbalance {imbalance:.3g}%."
        )
        inlet = flux["inflow"]
        if "mean_normal_m_s" in inlet:
            speed = _finite(inlet["mean_normal_m_s"])
            ratio = _finite(inlet["mean_normal_over_nD"])
            note += f" Mean inlet speed {speed:.4g} m/s, or {ratio:.4g} times nD."
        if any(v["reverse_faces"] for v in flux.values()):
            note += f" Reverse flow on {flux['inflow']['reverse_faces']} inlet and {flux['outflow']['reverse_faces']} outlet faces. Check sensitivity to domain boundaries."
        if comparison["verdict"] == "PASS" and (
            imbalance > 0.1
            or any(v["area_over_30_pct"] > 0 for v in walls.values())
            or any(v["reverse_faces"] for v in flux.values())
        ):
            comparison["verdict"] = "REVIEW"
        if radial:
            note += f" Radial net flow {_finite(flux['radial']['net_kg_s']):.4g} kg/s (positive out)."
        if "blade_integral" in details:
            audit = details["blade_integral"]
            last = data["history"][j][-1]["loads"]
            thrust_secondary = _finite(audit["thrust_N"])
            torque_secondary = _finite(audit["torque_Nm"])
            if not math.isclose(
                thrust_secondary, _finite(audit["pressure_N"]) + _finite(audit["shear_N"]), abs_tol=1e-7
            ):
                raise ValueError("Invalid force decomposition")
            note += f" Blade pressure and shear give {thrust_secondary:.5g} N and {torque_secondary:.5g} N m at the final iteration."
            if not all(
                math.isclose(a, b, rel_tol=0.001, abs_tol=1e-6)
                for a, b in (
                    (thrust_secondary, last["thrust_blade"]),
                    (torque_secondary, last["torque_blade"]),
                )
            ):
                note += " Integrated blade loads differ from the force monitors by more than 0.1%."
                if comparison["verdict"] == "PASS":
                    comparison["verdict"] = "REVIEW"
        if "nozzle_integral" in details:
            nozzle = details["nozzle_integral"]
            note += f" Nozzle thrust at this iteration is {nozzle['pressure_N']:.5g} N from pressure and {nozzle['shear_N']:.5g} N from shear."
        comparison["limitations"].append(note)
        comparison["checkpoint"] = details
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, StopIteration, OSError):
        comparison["limitations"].append("Missing or unmatched final wall and mass-flow checkpoint.")
        if comparison["verdict"] == "PASS":
            comparison["verdict"] = "REVIEW"


def _same_grid_continuation(entry, data, case, previous):
    """Pair a verified towing continuation with the cold static solve on its own grid.

    Keep both raw histories immutable. Reject an unrelated speed, missing audit,
    changed physics or a break in solver counters. Never apply this to a changed
    side opening or to a restart from the final bollard field.
    """
    if (
        not previous
        or "checkpoint" not in case
        or not data.get("continued_same_point")
        or list(data["history"]) != ["0.400"]
    ):
        return case
    original, parent = previous
    saved = parent.get("checkpoint", {})
    tow = saved.get("earlier_points", {}).get("0.400")
    if (
        not tow
        or saved.get("j") != "0.000"
        or original.get("bollard_initialization") != "from rest"
        or not original.get("independent_points")
        or original.get("sector_multiplier") != 4
        or not data.get("restart_history_sha256")
        or data["restart_history_sha256"] != tow["history_sha256"]
        or any(
            data.get(k) != original.get(k)
            for k in (
                "grid",
                "sector_multiplier",
                "version",
                "radial_boundary",
                "numerical_methods",
                "gpu_requested",
                "transition_model",
            )
        )
    ):
        return case
    new = data["history"]["0.400"]
    if new[0]["solver_iteration"] != tow["solver_iteration"] + new[0]["iteration"]:
        return case
    paired = compare(
        entry,
        dict(
            data,
            bollard_initialization="from rest",
            history={"0.000": original["history"]["0.000"], "0.400": new},
        ),
        source=case["source"],
        label=case["label"],
        archived=False,
    )
    paired["checkpoint"] = case["checkpoint"]
    paired["point_sources"] = {"0.000": parent["source"], "0.400": case["source"]}
    paired["limitations"].insert(
        0,
        f"Paired checkpoints. J = 0 uses the independent cold solve in {parent['label']}. "
        f"Only J = 0.4 was extended from that run's verified towing field at iteration {tow['solver_iteration']}.",
    )
    paired["limitations"].append(case["limitations"][-1])
    return paired


def _duct_series(folder, bdir, entry, records):
    """Use the exact archived fine-grid field once. Never relabel it as a new solve."""
    spec = json.loads((folder / "duct-study.json").read_bytes())
    if [r["level"] for r in spec] != ["coarse", "medium", "fine"] or spec[2][
        "file"
    ] != "sensitivity/k-transition.json":
        raise ValueError("Invalid duct study manifest")
    study = [records[item["file"]] for item in spec[:2]]
    path = folder / spec[2]["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec[2]["history_sha256"]:
        raise ValueError("Wrong fine-grid history")
    fine = json.loads(path.read_bytes())
    case = compare(
        entry,
        fine,
        source=path.relative_to(bdir.parent).as_posix(),
        label="Fine grid · 0.43",
        archived=False,
        scoped=True,
    )
    attach_checkpoint(case, path, fine)
    case["limitations"].insert(
        0, "Reused the previous cold solve. The rebuilt fine grid matches its mesh SHA-256."
    )
    study.append((fine, case))
    if any(
        data["grid"]["sha256"] != item["grid_sha256"] or "checkpoint" not in result
        for (data, result), item in zip(study, spec)
    ):
        raise ValueError("Unmatched duct level")
    checks = entry["comparisons"]
    checks.insert(checks.index(study[1][1]) + 1, case)
    return study


def _structured_continuations(records, *, blade, family=None, levels=("coarse", "medium", "fine")):
    """Validate the three same-grid restart chains without changing any history."""
    if family is None:
        family = "p4119-structured" if blade else "19a-structured"
    point, split, final = ("1.100", 720, 1800) if blade else ("0.000", 960, 1920)
    cold = {}
    continued = []
    for data, case in records.values():
        diag = data["grid"].get("diagnostic", {})
        if diag.get("study") != family:
            continue
        lvl = diag.get("level")
        if levels is not None and (
            lvl not in levels if lvl is not None else tuple(levels) != ("coarse", "medium", "fine")
        ):
            continue
        state = case.get("checkpoint")
        if not state or next(iter(data["history"]), None) != point:
            raise ValueError("Missing initial operating point or field")
        if data.get("continued_same_point"):
            if not blade and state["solver_iteration"] == 2880:
                continue
            if list(data["history"]) != [point] or state["j"] != point or state["solver_iteration"] != final:
                raise ValueError("Invalid restart scope")
            continued.append((data, case))
            continue
        if state["j"] != point:
            # The fine P4119 light-load field preceded two fresh solves.
            # The prefix saved at 720 must reproduce its original hash.
            if not blade:
                raise ValueError("Unexpected operating point")
            state = state["earlier_points"][point]
            prefix = dict(data, history={point: data["history"][point]})
            raw = json.dumps(prefix, indent=2, allow_nan=False) + "\n"
            if state["history_sha256"] not in {
                hashlib.sha256(raw.replace("\n", newline).encode("utf-8")).hexdigest()
                for newline in ("\n", "\r\n")
            }:
                raise ValueError("Inconsistent history prefix")
        if state["history_sha256"] in cold or state["j"] != point or state["solver_iteration"] != split:
            raise ValueError("Missing or duplicated original field")
        cold[state["history_sha256"]] = (data, case)
    if not continued:
        return []
    if len(cold) != len(continued) or len(continued) != 3:
        raise ValueError("Three parents and three continuations required")
    links = []
    for data, case in continued:
        digest = data["restart_history_sha256"]
        if digest not in cold:
            raise ValueError("Unknown or reused parent history")
        initial, source = cold.pop(digest)
        if (
            not initial.get("independent_points")
            or initial.get("restart")
            or not data["restart"]
            or data["independent_points"]
            or (
                not blade
                and (
                    initial["bollard_initialization"] != "from rest"
                    or data["bollard_initialization"] != "continued"
                )
            )
            or any(
                initial.get(k) != data.get(k)
                for k in (
                    "grid",
                    "version",
                    "transition_model",
                    "numerical_methods",
                    "radial_boundary",
                    "sector_multiplier",
                    "gpu_requested",
                    "load_basis",
                    "cells",
                )
            )
        ):
            raise ValueError("Inconsistent continuation protocol")
        seq = initial["history"][point] + data["history"][point]
        if [r["solver_iteration"] for r in seq] != list(range(20, final + 1, 20)):
            raise ValueError("Non-contiguous solver history")
        links.append((case, source, digest))
    for case, source, digest in links:
        start = "from the inlet" if blade else "from rest"
        case["continuation_of"] = {
            "source": source["source"],
            "history_sha256": digest,
            "solver_iteration": split,
            "initialization": start,
        }
        note = (
            f"Verified continuation of {source['label']} at J = {point}. The first {split} iterations started {start}. "
            f"The {final:,}-iteration result uses the last four new monitor samples."
        )
        if note not in case["limitations"]:
            case["limitations"].insert(0, note)
    return continued


def _duct_continuations(records, *, levels=("coarse", "medium", "fine")):
    return _structured_continuations(records, blade=False, levels=levels)


def _extended_duct_continuations(records, *, levels=("coarse", "medium", "fine")):
    """Validate the 1,920 -> 2,880 structured 19A duct continuations back to their cold 960 starts."""
    point = "0.000"
    cold = {}
    mid = {}
    continued = []
    for data, case in records.values():
        diag = data["grid"].get("diagnostic", {})
        if diag.get("study") != "19a-structured":
            continue
        lvl = diag.get("level")
        if levels is not None and (
            lvl not in levels if lvl is not None else tuple(levels) != ("coarse", "medium", "fine")
        ):
            continue
        state = case.get("checkpoint")
        if not state or next(iter(data["history"]), None) != point:
            raise ValueError("Missing initial operating point or field")
        if data.get("continued_same_point"):
            if list(data["history"]) != [point] or state["j"] != point:
                raise ValueError("Invalid restart scope")
            if state["solver_iteration"] == 1920:
                if state["history_sha256"] in mid:
                    raise ValueError("Duplicated intermediate duct field")
                mid[state["history_sha256"]] = (data, case)
            elif state["solver_iteration"] == 2880:
                continued.append((data, case))
            else:
                raise ValueError("Invalid restart scope")
            continue
        if state["history_sha256"] in cold or state["j"] != point or state["solver_iteration"] != 960:
            raise ValueError("Missing or duplicated original field")
        cold[state["history_sha256"]] = (data, case)
    if not continued:
        return []
    if len(cold) != 3 or len(mid) != 3 or len(continued) != 3:
        raise ValueError("Three parents and three continuations required")
    protocol_keys = (
        "grid",
        "version",
        "transition_model",
        "numerical_methods",
        "radial_boundary",
        "sector_multiplier",
        "gpu_requested",
        "load_basis",
        "cells",
    )
    links = []
    for data, case in continued:
        mid_digest = data["restart_history_sha256"]
        if mid_digest not in mid:
            raise ValueError("Unknown or reused parent history")
        mid_data, mid_case = mid.pop(mid_digest)
        cold_digest = mid_data["restart_history_sha256"]
        if cold_digest not in cold:
            raise ValueError("Unknown or reused cold parent history")
        cold_data, _ = cold.pop(cold_digest)
        if (
            not cold_data.get("independent_points")
            or cold_data.get("restart")
            or cold_data.get("bollard_initialization") != "from rest"
            or not mid_data.get("restart")
            or mid_data.get("independent_points")
            or mid_data.get("bollard_initialization") != "continued"
            or not data.get("restart")
            or data.get("independent_points")
            or data.get("bollard_initialization") != "continued"
            or any(cold_data.get(k) != mid_data.get(k) or mid_data.get(k) != data.get(k) for k in protocol_keys)
        ):
            raise ValueError("Inconsistent continuation protocol")
        seq = cold_data["history"][point] + mid_data["history"][point] + data["history"][point]
        if [r["solver_iteration"] for r in seq] != list(range(20, 2881, 20)):
            raise ValueError("Non-contiguous solver history")
        links.append((case, mid_case, mid_digest))
    for case, source, digest in links:
        case["continuation_of"] = {
            "source": source["source"],
            "history_sha256": digest,
            "solver_iteration": 1920,
            "initialization": "continued",
        }
        note = (
            f"Verified continuation of {source['label']} at J = {point}. Resumed the verified 1,920-iteration "
            "continuation field on the same mesh. The 2,880-iteration result uses the last four new monitor samples."
        )
        if note not in case["limitations"]:
            case["limitations"].insert(0, note)
    return continued


def _heavy_load_sensitivity(entry, records, folder, bdir):
    """Keep the independent heavy-load extension separate from the three-grid series."""
    path = folder / "sensitivity" / "p-heavy-720.json"
    if not path.is_file():
        return
    data = json.loads(path.read_bytes())
    (parent,) = [
        pair
        for pair in records.values()
        if pair[1].get("checkpoint", {}).get("segment_sha256")
        and pair[1]["checkpoint"]["segment_sha256"] == data.get("restart_history_sha256")
    ]
    raw, original = parent
    if (
        not data["continued_same_point"]
        or not data["restart"]
        or data["independent_points"]
        or list(data["history"]) != ["0.500"]
        or any(
            raw[key] != data[key]
            for key in (
                "grid",
                "transition_model",
                "numerical_methods",
                "radial_boundary",
                "sector_multiplier",
                "load_basis",
                "cells",
                "version",
                "gpu_requested",
            )
        )
        or [row["solver_iteration"] for row in data["history"]["0.500"]] != list(range(460, 721, 20))
    ):
        raise ValueError("Invalid J = 0.500 continuation")
    check = compare(
        entry,
        data,
        source=path.relative_to(bdir.parent).as_posix(),
        label="Heavy load at 720",
        archived=False,
        scoped=True,
    )
    attach_checkpoint(check, path, data)
    if "checkpoint" not in check or len(check["monitor_summary"]) != 1:
        raise ValueError("Missing J = 0.500 continuation field")
    original["heavy_load_check"] = check
    sample = check["monitor_summary"]["0.500"]
    original["limitations"].append(
        f"Separate J = 0.500 check at 720 iterations. Largest error {check['worst_error_pct']:.3f}%, "
        f"load span {sample['span_pct']:.3f}% and peak residual {sample['residual_peak']:.3g}. "
        "The comparison above retains 440 iterations."
    )


def add_comparisons(assessment, raw, bdir: Path):
    for entry in assessment["benchmarks"]:
        if entry["code"] not in RIG_CODES:
            continue
        comparisons = entry["comparisons"] = []
        try:
            comparisons.append(
                compare(
                    entry, raw[entry["id"]], source=entry["source"], label="Reference audit", archived=True
                )
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            entry["limitations"].append("Metadata or force history unavailable for the reference audit.")
        folder = bdir / "verification" / RIG_CODES[entry["code"]]
        study = []
        structured = []
        openwater_shaft = []
        ittc_stepped_shaft = []
        previous = None
        records = {}
        for i, path in enumerate(sorted(folder.glob("run-*.json")), 1):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                comparisons.append(
                    compare(
                        entry,
                        data,
                        source=path.relative_to(bdir.parent).as_posix(),
                        label=f"Rerun {int(path.stem.split('-')[-1])}",
                        archived=False,
                        scoped=bool(
                            len(data["history"]) == 1
                            and (data.get("independent_points") or data.get("continued_same_point"))
                            and data["grid"].get("diagnostic", {}).get("study")
                        ),
                    )
                )
                attach_checkpoint(comparisons[-1], path, data)
                records[path.name] = (data, comparisons[-1])
                if data["grid"].get("diagnostic", {}).get("study") == "p4119-structured" and not data.get(
                    "restart"
                ):
                    structured.append((data, comparisons[-1]))
                if data["grid"].get("diagnostic", {}).get("study") == "p4119-openwater-shaft" and not data.get(
                    "restart"
                ):
                    openwater_shaft.append((data, comparisons[-1]))
                if (
                    data["grid"].get("diagnostic", {}).get("study") == "p4119-ittc-stepped-shaft"
                    and not data.get("restart")
                ):
                    ittc_stepped_shaft.append((data, comparisons[-1]))
                if RIG_CODES[entry["code"]] == "ka470":
                    comparisons[-1] = _same_grid_continuation(entry, data, comparisons[-1], previous)
                    previous = data, comparisons[-1]
                if (
                    entry["code"] == "DTMB_P4119"
                    and data.get("independent_points")
                    and data.get("sector_multiplier") == 3
                    and not data["grid"]["diagnostic"].get("hexahedra")
                    and not data["grid"]["diagnostic"].get("hexes")
                    and len(data["history"]) == 3
                ):
                    study.append((data, comparisons[-1]))
            except (KeyError, TypeError, ValueError, OverflowError, OSError):
                entry["limitations"].append(f"Could not verify {path.name}.")
        if entry["code"] == "MARIN_KA470_19A" and (folder / "duct-study.json").exists():
            try:
                structured = _duct_continuations(records)
            except (KeyError, ValueError, TypeError):
                entry["limitations"].append("Incomplete or invalid structured duct continuation.")
            try:
                study = _duct_series(folder, bdir, entry, records)
            except (TypeError, ValueError, KeyError, OverflowError, OSError):
                entry["limitations"].append(
                    "Duct grid study missing a matching monitor history or checkpoint."
                )
        if len(structured) == 3:
            from .grid_convergence import refinement

            try:
                entry["structured_refinement"] = refinement(structured)
            except (TypeError, ValueError, KeyError, OverflowError):
                entry["limitations"].append(
                    "Unmatched numerical settings or checkpoints in the structured study."
                )
        if entry["code"] == "MARIN_KA470_19A" and "structured_refinement" in entry:
            from .grid_convergence import refinement

            try:
                duct_extra = _extended_duct_continuations(records)
                if duct_extra:
                    entry["extended_duct_refinement"] = refinement(duct_extra)
            except (TypeError, ValueError, KeyError, OverflowError):
                entry["limitations"].append(
                    "Incomplete or invalid extended structured duct continuation."
                )
            if any(
                d["grid"].get("diagnostic", {}).get("level") == "superfine" for d, _ in records.values()
            ):
                asymptotic_levels = ("medium", "fine", "superfine")
                try:
                    asym_duct = _duct_continuations(records, levels=asymptotic_levels)
                    if asym_duct:
                        entry["asymptotic_duct_refinement"] = refinement(asym_duct)
                except (TypeError, ValueError, KeyError, OverflowError):
                    entry["limitations"].append(
                        "Incomplete or invalid asymptotic structured duct continuation."
                    )
                try:
                    asym_duct_extra = _extended_duct_continuations(records, levels=asymptotic_levels)
                    if asym_duct_extra:
                        entry["asymptotic_extended_duct_refinement"] = refinement(asym_duct_extra)
                except (TypeError, ValueError, KeyError, OverflowError):
                    entry["limitations"].append(
                        "Incomplete or invalid asymptotic extended structured duct continuation."
                    )
        if entry["code"] == "DTMB_P4119" and "structured_refinement" in entry:
            try:
                extra = _structured_continuations(records, blade=True)
                if extra:
                    entry["extended_refinement"] = refinement(extra)
            except (TypeError, ValueError, KeyError, OverflowError):
                entry["limitations"].append("Unmatched light-load continuations or checkpoints.")
        if entry["code"] == "DTMB_P4119" and len(openwater_shaft) == 3:
            from .grid_convergence import refinement

            try:
                entry["openwater_shaft_refinement"] = refinement(openwater_shaft)
            except (TypeError, ValueError, KeyError, OverflowError):
                entry["limitations"].append(
                    "Unmatched numerical settings or checkpoints in the open-water shaft study."
                )
        if entry["code"] == "DTMB_P4119" and "openwater_shaft_refinement" in entry:
            from .grid_convergence import refinement

            try:
                shaft_extra = _structured_continuations(
                    records, blade=True, family="p4119-openwater-shaft"
                )
                if shaft_extra:
                    entry["openwater_shaft_extended_refinement"] = refinement(shaft_extra)
            except (TypeError, ValueError, KeyError, OverflowError):
                entry["limitations"].append("Unmatched open-water shaft continuations or checkpoints.")
        if entry["code"] == "DTMB_P4119" and len(ittc_stepped_shaft) == 3:
            from .grid_convergence import refinement

            try:
                entry["ittc_stepped_shaft_refinement"] = refinement(ittc_stepped_shaft)
            except (TypeError, ValueError, KeyError, OverflowError):
                entry["limitations"].append(
                    "Unmatched numerical settings or checkpoints in the ITTC stepped-shaft study."
                )
        if entry["code"] == "DTMB_P4119" and "ittc_stepped_shaft_refinement" in entry:
            from .grid_convergence import refinement

            try:
                stepped_extra = _structured_continuations(
                    records, blade=True, family="p4119-ittc-stepped-shaft"
                )
                if stepped_extra:
                    entry["ittc_stepped_shaft_extended_refinement"] = refinement(stepped_extra)
            except (TypeError, ValueError, KeyError, OverflowError):
                entry["limitations"].append(
                    "Unmatched ITTC stepped-shaft continuations or checkpoints."
                )
        if entry["code"] == "DTMB_P4119":
            try:
                _heavy_load_sensitivity(entry, records, folder, bdir)
            except (ValueError, TypeError, OSError, KeyError, OverflowError):
                entry["limitations"].append("Unverified J = 0.500 sensitivity run.")
        if len(study) == 3:
            from .grid_convergence import refinement

            try:
                entry["refinement"] = refinement(study)
            except (TypeError, ValueError, KeyError, OverflowError):
                entry["limitations"].append(
                    "The grid study lacks matching operating conditions or checkpoints."
                )
    return assessment
