"""Three related grids, coarse to fine.

Generalized Richardson fit for unequal spacing ratios with h=(V/N)**(1/3).
See ITTC 7.5-03-01-01 rev 05 and ASME JFE numerical accuracy policy.
This is a discretization diagnostic, never a performance correction.
"""

from __future__ import annotations

import math

from scipy.optimize import brentq


def triplet(h, values, spans=(0.0, 0.0, 0.0)):
    """Only extrapolate a resolvable, monotonic power law with positive order."""
    if not len(h) == len(values) == len(spans) == 3:
        raise ValueError("Exactly three grids required")
    if not all(math.isfinite(x) for seq in (h, values, spans) for x in seq) or min(spans) < 0:
        raise ValueError("Invalid data for grid verification")
    a, b, c = h
    if not a > b > c > 0:
        raise ValueError("Mesh spacing must be in descending order")
    x, y, z = values
    # Signed changes with a consistent ordering, independent of the reference.
    d32 = x - y
    d21 = y - z
    ratio = d21 / d32 if d32 else None
    out = dict(
        values=list(values), ratio=ratio, order=None, gci_pct=None, extrapolated=None, trend="Unresolved"
    )
    if not d32 or not d21 or not z:
        return out
    if ratio < 0:
        return dict(out, trend="Oscillatory" if abs(ratio) < 1 else "Reversing, growing")
    # For E=A*h**p the p -> 0+ limit of d21/d32 is log(b/c)/log(a/b).
    # On unequal grids a larger fine-to-medium step can yield d21/d32 >= 1
    # even for an exact, positive-order power law.
    log32, log21 = math.log(a / b), math.log(b / c)
    if ratio >= log21 / log32:
        return dict(out, trend="Diverging")
    if min(a / b, b / c) < 1.1:
        return dict(out, trend="Small spacing change")
    if abs(d32) <= spans[0] + spans[1] or abs(d21) <= spans[1] + spans[2]:
        return dict(out, trend="Within load variation")

    # E(h)=A*h**p. Work relative to the middle level for numerical stability.
    def residual(p):
        return math.expm1(p * math.log(a / b)) / (-math.expm1(p * math.log(c / b))) - d32 / d21

    if residual(1e-7) >= 0 or residual(40) <= 0:
        return dict(out, trend="No positive fit")
    order_tol = 2e-12
    p = brentq(residual, 1e-7, 40.0, xtol=order_tol)
    # Avoid rejecting an exactly second-order series due to root-finder roundoff.
    if math.isclose(p, 2.0, rel_tol=0.0, abs_tol=order_tol):
        p = 2.0
    correction = d21 / math.expm1(p * log21)
    return dict(
        out,
        trend="Monotone" if p <= 2 else "High apparent order",
        order=p,
        extrapolated=z - correction,
        gci_pct=125 * abs(correction / z),
    )


def screened_triplet(h, values, spans, screen):
    """Retain the algebraic fit for audit but withhold an unsupported uncertainty bound."""
    result = triplet(h, values, spans)
    if result["order"] is not None and (not screen or result["order"] > 2.0):
        result["provisional_fit"] = dict(gci_pct=result["gci_pct"], extrapolated=result["extrapolated"])
        result.update(gci_pct=None, extrapolated=None)
        if not screen and result["trend"] == "Monotone":
            result["trend"] = "Load or residual drift"
    return result


def _window_sensitivity(record, j, key, reference):
    """Recompute a longer average from dimensional loads without changing the decision window."""
    from .benchmark_domain import RIGS
    from .benchmark_solver import measurement

    rows = record["history"][f"{j:.3f}"][-12:]
    counters = [row["solver_iteration"] for row in rows]
    if len(rows) != 12 or any(b - a != 20 for a, b in zip(counters, counters[1:])):
        raise ValueError("Missing consecutive samples for the sensitivity check")
    rig = RIGS[record["grid"]["domain"]["rig"]["code"]]
    names = ["thrust_blade", "torque_blade"]
    if rig.code == "ka470":
        names.append("thrust_nozzle")
    series = [{name: row["loads"][name] for name in names} for row in rows]

    def coefficient(samples):
        # In particular, compute efficiency *after* averaging the dimensional loads.
        average = {name: math.fsum(q[name] for q in samples) / len(samples) for name in names}
        return measurement(rig, j, average)[key]

    value = coefficient(series)
    errors = [100 * (measurement(rig, j, q)[key] / reference - 1) for q in series]
    # The windows overlap. These are endpoint sensitivity checks only, never
    # independent replicates or a search for an alternative scoring window.
    windows = []
    for stop in range(4, len(series) + 1):
        start = stop - 4
        v = coefficient(series[start:stop])
        windows.append(
            dict(first=counters[start], last=counters[stop - 1], value=v, error_pct=100 * (v / reference - 1))
        )
    window_errors = [window["error_pct"] for window in windows]
    return dict(
        first=counters[0],
        last=counters[-1],
        samples=len(rows),
        value=value,
        error_pct=100 * (value / reference - 1),
        sample_min_error_pct=min(errors),
        sample_max_error_pct=max(errors),
        samples_within_target=sum(abs(e) <= 5.0 for e in errors),
        rolling_four=dict(
            windows=windows,
            min_error_pct=min(window_errors),
            max_error_pct=max(window_errors),
            windows_within_target=sum(abs(e) <= 5.0 for e in window_errors),
        ),
    )


def refinement(grids):
    """Reject any changed operating conditions, solver, model, domain or incompatible evidence."""
    if len(grids) != 3:
        raise ValueError("Incomplete refinement study")
    grids = sorted(grids, key=lambda x: x[1]["mesh_cells"])
    records, cases = zip(*grids)
    checks = [r["grid"]["diagnostic"] for r in records]
    duct = checks[0]["code"] == "ka470"
    structured = checks[0].get("study") in {
        "p4119-structured",
        "p4119-openwater-shaft",
        "p4119-ittc-stepped-shaft",
    }
    openwater_shaft = checks[0].get("study") in {"p4119-openwater-shaft", "p4119-ittc-stepped-shaft"}
    stepped_shaft = checks[0].get("study") == "p4119-ittc-stepped-shaft"
    blade_restart = structured and records[0].get("continued_same_point")
    if structured:
        if len({d.get("study") for d in checks}) != 1 or [d["level"] for d in checks] != [
            "coarse",
            "medium",
            "fine",
        ]:
            raise ValueError("Mixed structured and hybrid grids")
        if not 0 < checks[0]["hexahedra"] < checks[1]["hexahedra"] < checks[2]["hexahedra"]:
            raise ValueError("Structured block did not refine")
        if blade_restart:
            for r, c in grids:
                parent = c.get("continuation_of", {})
                if (
                    not r.get("continued_same_point")
                    or not r.get("restart")
                    or parent.get("history_sha256") != r.get("restart_history_sha256")
                    or parent.get("initialization") != "from the inlet"
                    or parent.get("solver_iteration") != 720
                    or list(r["history"]) != ["1.100"]
                    or c["checkpoint"]["solver_iteration"] != 1800
                    or [v["solver_iteration"] for v in r["history"]["1.100"]] != list(range(740, 1801, 20))
                ):
                    raise ValueError("Unverified structured blade continuation")
        elif any(
            next(iter(r["history"]), None) != "1.100"
            or [item["solver_iteration"] for item in r["history"]["1.100"]] != list(range(20, 721, 20))
            for r in records
        ):
            raise ValueError("The independent light-load field must be the first point")
    extended = duct and checks[0].get("study") == "19a-structured" and records[0].get("continued_same_point")
    asymptotic_duct = duct and [d.get("level") for d in checks] == ["medium", "fine", "superfine"]
    if duct:
        if checks[0].get("study") == "19a-structured" and [d.get("level") for d in checks] not in (
            ["coarse", "medium", "fine"],
            ["medium", "fine", "superfine"],
        ):
            raise ValueError("Non-consecutive structured duct levels")
        if extended:
            duct_target = cases[0].get("checkpoint", {}).get("solver_iteration")
            if duct_target == 1920:
                duct_split, duct_init = 960, "from rest"
            elif duct_target == 2880:
                duct_split, duct_init = 1920, "continued"
            else:
                raise ValueError("Unverified structured duct continuation")
            for r, c in grids:
                parent = c.get("continuation_of", {})
                if (
                    not r.get("continued_same_point")
                    or parent.get("history_sha256") != r.get("restart_history_sha256")
                    or parent.get("initialization") != duct_init
                    or parent.get("solver_iteration") != duct_split
                    or r.get("bollard_initialization") != "continued"
                    or list(r["history"]) != ["0.000"]
                    or c["checkpoint"]["solver_iteration"] != duct_target
                    or [v["solver_iteration"] for v in r["history"]["0.000"]]
                    != list(range(duct_split + 20, duct_target + 1, 20))
                ):
                    raise ValueError("Unverified structured duct continuation")
        elif any(
            list(r["history"]) != ["0.000"]
            or r["bollard_initialization"] != "from rest"
            or r.get("continued_same_point")
            for r in records
        ):
            raise ValueError("Bollard convergence requires cold, zero-advance runs")
        for count in (
            lambda d: d["nozzle_stations"],
            lambda d: d["boundary_faces"]["nozzle_wall"],
            lambda d: d["layer_count"],
        ):
            if not count(checks[0]) < count(checks[1]) < count(checks[2]):
                raise ValueError("Duct surface and layers must all refine")
        if any(
            d["tip_gap_core_lower_bound_m"] <= 0 or d["tip_gap_lower_bound_m"] < 0.98 * d["tip_gap_nominal_m"]
            for d in checks
        ):
            raise ValueError("Invalid duct clearance")

    def signature(r):
        g = r["grid"]
        mesh = g["diagnostic"]
        geometry = tuple(
            mesh[key]
            for key in (
                "code",
                "D_m",
                "x_inlet_m",
                "x_outlet_m",
                "radius_m",
                "sector_angle_deg",
                "finite_te_m_at_07R",
                "rotation_axis",
                "origin_m",
                "total_thickness_m",
                "units_per_m",
            )
        )
        history = {"1.100": r["history"]["1.100"]} if structured else r["history"]
        steps = tuple(tuple(row["iteration"] for row in rows) for rows in history.values())
        return (
            geometry,
            (
                mesh.get("nozzle_profile"),
                mesh.get("tip_gap_nominal_m"),
                bool(mesh.get("duct_quads")),
                mesh["source_sha256"],
                bool(mesh.get("outer_slip")),
            )
            if duct
            else None,
            steps,
            r["version"],
            r["gpu_requested"],
            r["numerical_methods"],
            r.get("transition_model"),
            g["domain"]["rig"],
            r["radial_boundary"],
            r["sector_multiplier"],
            tuple(history),
            mesh["source_sha256"] if structured else None,
        )

    if any(
        signature(r) != signature(records[0])
        or (not (extended or blade_restart) and (not r["independent_points"] or r["restart"]))
        for r in records
    ):
        raise ValueError("Unlike numerical protocols")
    if len({r["grid"]["sha256"] for r in records}) != 3:
        raise ValueError("Repeated grid")
    if any("checkpoint" not in c for c in cases):
        raise ValueError("Incomplete checkpoint evidence")
    levels = []
    level_names = ("Medium", "Fine", "Superfine") if asymptotic_duct else ("Coarse", "Medium", "Fine")
    for level, check, case, record in zip(level_names, checks, cases, records):
        volume = check["volume_m3"]
        n = case["mesh_cells"]
        if record["grid"]["sha256"] != case["checkpoint"]["grid_sha256"]:
            raise ValueError("Checkpoint belongs to a different grid")
        if check["nonpositive_cells"] or check["water_regions"] != 1:
            raise ValueError("Invalid fluid region")
        if n != check["cells"] or not math.isfinite(volume) or volume <= 0:
            raise ValueError("Wrong grid dimensions")
        levels.append(
            dict(
                label=level,
                cells=n,
                copies=record["sector_multiplier"],
                h_m=(volume / n) ** (1 / 3),
                source=case["source"],
            )
        )
    if max(d["volume_m3"] for d in checks) / min(d["volume_m3"] for d in checks) > 1.01:
        raise ValueError("Inconsistent study volume")
    if not checks[0]["first_layer_m"] > checks[1]["first_layer_m"] > checks[2]["first_layer_m"]:
        raise ValueError("Wall-normal spacing did not decrease")
    if (
        not checks[0]["boundary_faces"]["blade_wall"]
        < checks[1]["boundary_faces"]["blade_wall"]
        < checks[2]["boundary_faces"]["blade_wall"]
    ):
        raise ValueError("Blade surface is not refined")
    h = [level["h_m"] for level in levels]
    rows = []
    for point in cases[-1]["points"]:
        j = float(point["condition"].split("=")[1])
        metric = point["metric"]
        if (duct and j != 0) or (structured and j != 1.1):
            continue
        key = "eta" if duct and metric == "eta_BP" else metric
        samples = [case["monitor_summary"][f"{j:.3f}"] for case in cases]
        spans = [s["ranges"][key] for s in samples]
        values = [s["coefficients"][key] for s in samples]
        screen = all(s["stable"] and s["residual_peak"] < 0.001 for s in samples)
        result = screened_triplet(h, values, spans, screen)
        if structured or extended:
            result["sensitivity"] = [_window_sensitivity(r, j, key, point["reference"]) for r in records]
        rows.append(
            dict(
                **result,
                j=j,
                metric=metric,
                reference=point["reference"],
                fine_error_pct=point["error_pct"],
                sampled_span=spans,
                iteration_screen=screen,
            )
        )
    notes = [
        "One repeating sector per grid. Dimensional blade forces and moments are expanded to the full propeller exactly once.",
        "Effective spacing uses the cube root of water volume per cell. Observed order uses the actual unequal ratios. The fine-grid convergence index (GCI) uses a 1.25 safety factor.",
        "Blank indices mark unresolved changes, non-monotonic data, a missed iteration screen or an apparent order above two. The noise screen uses the combined last-four ranges.",
        "The grid index is conditional on iterative convergence and asymptotic behaviour. It excludes model and experimental uncertainty. The reported fine-grid error always uses the computed loads.",
    ]
    if structured:
        if len(rows) != 3 or {r["metric"] for r in rows} != {"KT", "10KQ", "eta_0"}:
            raise ValueError("Incomplete light-load metrics")
        notes[0] = (
            "P4119 ITTC 7.5-02-03-02.1 stepped open-water shaft configuration at J = 1.100. Split rotating boss and stationary <10° faired 0.75-boss shaft across three blade-fitted structured blocks with 120° periodicity."
            if stepped_shaft
            else "P4119 open-water shaft configuration at J = 1.100. Split rotating boss and stationary downstream shaft (x >= 0.45R) across three blade-fitted structured blocks with 120° periodicity."
            if openwater_shaft
            else "P4119 light load only. Three related blade-fitted structured blocks with a tetrahedral outer core, 120° periodicity and full-rotor forces."
        )
    if duct:
        if {r["metric"] for r in rows} != {"KT_rotor", "KT_nozzle", "KT_total", "10KQ", "eta_BP"} or len(
            rows
        ) != 5:
            raise ValueError("Incomplete static metrics")
        notes[0] = (
            "Cold start at J = 0 on the same 90° rotor and nozzle sector. Forces expand by four. Static merit is separate from open-water efficiency."
        )
    if extended:
        prefix = (
            "Asymptotic (medium, fine, superfine) structured 19A duct walls."
            if asymptotic_duct
            else "Structured 19A duct walls."
        )
        notes[0] = (
            f"{prefix} Each zero-advance sector resumed its verified 1,920-iteration continuation field on that same mesh and ran to 2,880 iterations."
            if cases[0]["checkpoint"]["solver_iteration"] == 2880
            else f"{prefix} Each zero-advance sector started from rest, saved after 960 iterations, then continued on that same mesh to 1,920 iterations."
        )
    if blade_restart:
        notes[0] = (
            "P4119 ITTC 7.5-02-03-02.1 stepped open-water shaft configuration at J = 1.100. Each 120° sector resumed its saved 720-iteration field and ran to 1,800 iterations."
            if stepped_shaft
            else "P4119 open-water shaft configuration at J = 1.100. Each 120° sector with stationary downstream shaft resumed its saved 720-iteration field and ran to 1,800 iterations."
            if openwater_shaft
            else "P4119 at J = 1.100. Each 120° blade sector resumed its own saved 720-iteration field and ran to 1,800 iterations."
        )
    if structured or extended:
        metric = "KT_nozzle" if extended else "KT"
        target = next(row for row in rows if row["metric"] == metric)
        tail = target["sensitivity"][-1]
        finest_label = "Superfine" if asymptotic_duct else "Fine"
        notes.append(
            f"{finest_label} grid {metric} error from the last 4 samples {target['fine_error_pct']:+.3f}%. "
            f"The 12-sample check gives {tail['error_pct']:+.3f}% across iterations {tail['first']}–{tail['last']}. "
            f"{tail['samples_within_target']} of 12 individual readings fall within 5%."
        )
    if not all(r["iteration_screen"] for r in rows):
        notes.append(
            "At least one grid missed the 1% load or 0.001 residual screen. A fitted order alone does not prove convergence."
        )
    return dict(levels=levels, rows=rows, notes=notes)
