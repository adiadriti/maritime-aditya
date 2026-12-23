"""
sanity.py — physical sanity limits on the results of a solve, the same for every hull.

Each test compares a result with a quantity of the same hull and the same run (its buoyancy, its draught, the
ITTC-57 friction line at its Reynolds number, its static wetted area), never with numbers tuned to a particular
hull.  The limits are wide: they catch a solution that has blown up or a set-up that is wrong, not a result that
is merely inaccurate (that is the job of the convergence marks and the refinement study).

    invalid   the numbers cannot describe a hull in steady still-water motion: the results must not be used
    check     plausible in sign and size, but one value lies outside the usual range, or the drag has not settled:
              look before using it

``check(results)`` -> {"verdict": "plausible" | "check" | "invalid", "items": [...], "summary": str}; every item is
{"name", "status" ("invalid" | "check"), "detail"}.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

# the limits, each a ratio between two quantities of the same run
C_T_OVER_FRICTION_MIN = 0.7      # C_T below 70 % of the ITTC-57 friction line: less than the friction of a flat plate
C_T_OVER_FRICTION_MAX = 25.0     # wave resistance of a displacement hull peaks at a few times the friction
C_T_OVER_FRICTION_CHECK = 6.0    # above this: possible at a hump speed, more often a solve that has not settled
CFD_OVER_HOLTROP = (0.5, 2.0)    # the empirical estimate of the same hull; usually within about +-30 % for ordinary hulls
C_F_OVER_ITTC = (0.5, 2.0)       # the wall-shear friction against the ITTC-57 line: outside, the wall resolution is off
LIFT_OVER_BUOYANCY = (0.25, 0.6)  # the flow's vertical force against the buoyancy: check / invalid (a few % is usual)
SINKAGE_OVER_T = (0.25, 0.6)     # the estimated sinkage of the free hull against the draught: check / invalid
TRIM_DEG = (3.0, 10.0)           # the estimated trim of the free hull: check / invalid
WETTED_RATIO = (0.8, 1.25)       # dynamic over static wetted area
WAKE_RANGE = (-0.1, 0.8)         # nominal wake fraction
RESIDUAL_END = 1.0               # a scaled residual above 1 at the end: worse than at the start
V_MAX_OVER_V = 10.0              # the fastest flow in the domain against the ship speed: a calm-water hull flow stays
                                 # within about twice it; far above it are spurious velocities (in the air at the waves)


def _f(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def check(results: Dict[str, Any]) -> Dict[str, Any]:
    r = results or {}
    fs = r.get("full_ship") or {}
    fl = r.get("fluent") or {}
    hyd = r.get("hydrostatics") or {}
    items: List[Dict[str, str]] = []

    def add(name: str, status: str, detail: str) -> None:
        items.append({"name": name, "status": status, "detail": detail})

    C_T, C_F, C_F57 = _f(fs.get("C_T")), _f(fs.get("C_F")), _f(fs.get("C_F_ittc57") or (r.get("speed") or {}).get("Cf_ittc57"))
    R_T = _f(fs.get("R_total"))
    fn = _f(fs.get("fn") or (r.get("speed") or {}).get("Fn"))
    # ---- resistance -------------------------------------------------------------------------------------------
    if C_T is not None and C_T <= 0.0:
        add("Total resistance", "invalid", f"the total resistance is {R_T:.4g} N (C_T {C_T:.4g}): a hull moving through still water is "
            "always resisted, so the solution does not describe the flow (diverged, or the forces are on the wrong faces)"
            if R_T is not None else f"C_T is {C_T:.4g}: a hull moving through still water is always resisted")
    elif C_T is not None and C_F57:
        ratio = C_T / C_F57
        if ratio < C_T_OVER_FRICTION_MIN:
            add("Total resistance", "invalid", f"C_T {C_T:.4g} is {ratio:.2f} times the ITTC-57 friction line ({C_F57:.4g}): less than the "
                "friction of a flat plate of the same length and wetted area, which no hull can have")
        elif ratio > C_T_OVER_FRICTION_MAX:
            add("Total resistance", "invalid", f"C_T {C_T:.4g} is {ratio:.0f} times the ITTC-57 friction line ({C_F57:.4g}): the wave "
                "resistance of a displacement hull peaks at a few times the friction")
        elif ratio > C_T_OVER_FRICTION_CHECK:
            add("Total resistance", "check", f"C_T {C_T:.4g} is {ratio:.1f} times the ITTC-57 friction line: displacement hulls stay "
                f"within about 1.1-{C_T_OVER_FRICTION_CHECK:g} times it; read it with the convergence marks")
    hm = _f((r.get("holtrop_mennen") or {}).get("C_T"))
    if C_T is not None and C_T > 0 and hm:
        rh = C_T / hm
        if not CFD_OVER_HOLTROP[0] <= rh <= CFD_OVER_HOLTROP[1]:
            add("Against Holtrop-Mennen", "check", f"C_T is {rh:.2f} times the Holtrop-Mennen estimate of this hull ({hm:.4g}); the two "
                "usually agree within about 30 % for ordinary hulls: check the convergence marks, and the hull's fit to the method")
    if C_F is not None and C_F57:
        rf = C_F / C_F57
        if C_F <= 0.0:
            add("Friction", "invalid", f"the friction coefficient from the wall shear is {C_F:.4g}: the water drags the hull back, never forward")
        elif not C_F_OVER_ITTC[0] <= rf <= C_F_OVER_ITTC[1]:
            add("Friction", "check", f"the friction from the wall shear is {rf:.2f} times the ITTC-57 line: usually within "
                f"{C_F_OVER_ITTC[0]:g}-{C_F_OVER_ITTC[1]:g}; check the hull y+ and the prism layers")
    # ---- vertical force and the free-hull estimate ---------------------------------------------------------------------
    W = _f(fl.get("buoyancy_full"))
    if W is None and _f(hyd.get("VOLM")) is not None:
        W = float(fs.get("rho", 998.2)) * float(fs.get("g", 9.81)) * float(hyd["VOLM"])
    Fz = _f(fs.get("F_vertical"))
    if W and Fz is not None and (fn is None or fn < 1.0):              # displacement speeds: the flow cannot carry the hull
        q = abs(Fz) / W
        if q > LIFT_OVER_BUOYANCY[1]:
            add("Vertical force", "invalid", f"the flow's vertical force is {Fz:.4g} N, {q:.2g} times the buoyancy ({W:.4g} N); at "
                "displacement speeds it is a few per cent of it")
        elif q > LIFT_OVER_BUOYANCY[0]:
            add("Vertical force", "check", f"the flow's vertical force is {100 * q:.0f} % of the buoyancy; a few per cent is usual at "
                "displacement speeds")
    att = r.get("attitude_estimate") or {}
    T = _f(hyd.get("T"))
    sink, trim = _f(att.get("sinkage_m")), _f(att.get("trim_deg"))
    if T and sink is not None:
        s = abs(sink) / T
        if s > SINKAGE_OVER_T[1] or (trim is not None and abs(trim) > TRIM_DEG[1]):
            add("Sinkage and trim estimate", "invalid", f"the estimated sinkage {1e3 * sink:.4g} mm ({100 * s:.0f} % of the draught) and "
                f"trim {trim:.3g}° lie far outside the small motions the linear estimate describes: not shown as results")
        elif s > SINKAGE_OVER_T[0] or (trim is not None and abs(trim) > TRIM_DEG[0]):
            add("Sinkage and trim estimate", "check", f"the estimated sinkage ({100 * s:.0f} % of the draught) or trim ({trim:.3g}°) is "
                "large for the linear estimate: run with that attitude modelled to confirm it")
    # ---- wetted area, wake ----------------------------------------------------------------------------------------
    a0, a1 = _f(fl.get("wetted_area_model")), _f(fl.get("wetted_area_dynamic_model"))
    if a0 and a1 is not None:
        wr = a1 / a0
        if not WETTED_RATIO[0] <= wr <= WETTED_RATIO[1]:
            add("Wetted area", "check", f"the wetted area under way is {wr:.2f} times the one at rest; usually within "
                f"{WETTED_RATIO[0]:g}-{WETTED_RATIO[1]:g}")
    w = _f((r.get("nominal_wake") or {}).get("w_nominal"))
    if w is not None and not WAKE_RANGE[0] <= w <= WAKE_RANGE[1]:
        add("Nominal wake", "check", f"the nominal wake fraction is {w:.3g}; usually between {WAKE_RANGE[0]:g} and {WAKE_RANGE[1]:g}")
    # ---- the state the results come from -------------------------------------------------------------------------
    eng = ((r.get("convergence") or {}).get("engineering") or {})
    if eng.get("converged") is False:              # results written before the marks existed carry no such entry
        W = int(eng.get("window_used") or eng.get("window") or 0)
        need = max(W, int(eng.get("min_iterations") or 0))
        n_its = r.get("iterations") or eng.get("samples")
        band, drift, trend, tol = (_f(eng.get(k)) for k in ("band_pct", "drift_pct", "trend_pct", "tolerance_pct"))
        tol = tol if tol is not None else 0.5
        if drift is None or trend is None:         # fewer iterations than the check looks at
            add("Steady drag", "check", (f"only {int(n_its)} iterations" if n_its else "too few iterations")
                + f": too few to tell whether the drag has settled (the steady-drag check needs at least {need})"
                + (f", and the drag varied by {band:.3g} % over them" if band is not None else "")
                + "; the resistance given is not a settled value: continue the solve")
        else:
            add("Steady drag", "check", f"the drag has not settled: over the last {W} iterations it varied by {band:.3g} % and drifted "
                f"by {max(drift, trend):.3g} % (the steady-drag check allows {tol:g} % and {0.25 * tol:g} %); the resistance given is not a "
                "settled value: "
                "continue the solve")
    vmax = _f((r.get("monitor_tail_mean") or {}).get("v_max"))
    V_run = _f((r.get("speed") or {}).get("V"))
    if vmax is not None and V_run and vmax > V_MAX_OVER_V * V_run:
        add("Fastest flow", "check", f"the fastest flow in the domain is {vmax:.3g} m/s, {vmax / V_run:.1f} times the ship speed: a "
            "calm-water hull flow stays within about twice it, so these are spurious velocities, usually in the air at the free "
            "surface; look at the velocity above the waves and at the free-surface mesh")
    pw = r.get("powering") or {}
    if pw.get("not_computed"):
        add("Self-propulsion point", "check", "not computed: " + str(pw["not_computed"]))
    elif pw.get("rpm") is not None:
        bits = []
        if not pw.get("settled"):
            bits.append("the thrust balance had not settled when the run ended" + (f"; the point is {pw['point_basis']} of the resistance's swing"
                        if "period" in str(pw.get("point_basis") or "") else ""))
        if pw.get("renorm_clipped"):
            bits.append(f"the load had to be scaled by {float(pw['renorm']):.3g} (the limit) to what the disk's cells carry: the disk is "
                        "too thin for the mesh round it, or its sources act only in part")
        else:
            for k, rk in enumerate(pw.get("renorms") or ([pw["renorm"]] if pw.get("renorm") is not None else [])):
                if rk and not 0.8 <= float(rk) <= 1.25:
                    who = "the disk's" if len(pw.get("renorms") or [1]) == 1 else f"disk {k + 1}'s"
                    bits.append(f"{who} cells carry {1.0 / float(rk):.2f} times the load set (scaled back to it): the disk has too "
                                "few cells across its thickness, so its load is not distributed along the shaft as it should be")
        hist = pw.get("history") or []
        if hist and hist[-1].get("applied_disks") and len(hist[-1]["applied_disks"]) >= 2:
            a = [float(x) for x in hist[-1]["applied_disks"] if x is not None]
            if len(a) >= 2 and max(a) > 0 and (max(a) - min(a)) / (sum(a) / len(a)) > 0.05:
                bits.append(f"the two propellers' disks carry thrusts {100 * (max(a) - min(a)) / (sum(a) / len(a)):.0f} % apart: the flow "
                            "or the mesh is not symmetric about the centre plane")
        if pw.get("R_T0_basis") and pw.get("drag_period") is None and eng.get("converged") is False:
            bits.append(f"R_T0 is {pw['R_T0_basis']}, and the bare hull's drag had not settled: with no whole swing of it found, "
                        "R_T0 can be far from the hull's resistance (10 to 60 % in the live runs), and t, w_T and the powers with it; "
                        "give the bare hull more iterations (powering.bare_iterations)")
        if pw.get("t") is not None and not 0.0 < float(pw["t"]) < 1.0:
            bits.append(f"the thrust deduction is {float(pw['t']):.3g}, outside 0 to 1")
        if pw.get("w_T") is not None and not 0.0 < float(pw["w_T"]) < 1.0:
            bits.append(f"the effective wake is {float(pw['w_T']):.3g}, outside 0 to 1")
        sh = pw.get("ship") or {}
        if sh.get("w_TS") is not None and not 0.0 < float(sh["w_TS"]) < 1.0:
            bits.append(f"the ship's effective wake is {float(sh['w_TS']):.3g}, outside 0 to 1")
        if bits:
            add("Self-propulsion point", "check", "; ".join(bits))
    sq = r.get("sequence") or {}
    if sq.get("settled") is False and sq.get("final_change"):
        fc = sq["final_change"]
        add("Sinkage and trim over the mesh sequence", "check", f"between the last two meshes the sinkage changed by {1e3 * fc['sinkage_change_m']:.3g} mm "
            f"(tolerance {1e3 * fc['tolerance_sinkage_m']:.3g} mm) and the trim by {fc['trim_change_deg']:.3g} deg: the attitude the last mesh was "
            "solved at has not settled; run the sequence with one more level, or continue the last one")
    rr = r.get("divergence_retries") or []
    if rr:
        last = rr[-1]
        add("Recovered blow-up", "check", f"the solve blew up {len(rr)} time{'s' if len(rr) > 1 else ''} and went back to a healthy "
            f"state each time (last: at iteration {int(last['detected_at'])} back to {int(last['restarted_from'])}, time-scale factor "
            f"{float(last['time_scale_factor']):g}); the results come from the solve that went on from there: read them with the "
            "convergence marks")
    num = ((r.get("convergence") or {}).get("numerical") or {})
    rmax = _f(num.get("residual_max"))
    if rmax is not None and rmax > RESIDUAL_END:
        add("Residuals", "invalid", f"the largest scaled residual ended at {rmax:.3g} ({num.get('worst_equation') or 'an equation'}), "
            "worse than at the start of the solve: the solution was diverging")
    verdict = "invalid" if any(i["status"] == "invalid" for i in items) else ("check" if items else "plausible")
    if verdict == "invalid":
        summary = ("NOT VALID — the results fail the physical sanity limits and must not be used: "
                   + "; ".join(f"{i['name'][:1].lower() + i['name'][1:]}: {i['detail']}" for i in items if i["status"] == "invalid") + ".")
    elif verdict == "check":
        summary = "Plausible, with values to check: " + "; ".join(f"{i['name'][:1].lower() + i['name'][1:]}: {i['detail']}" for i in items) + "."
    else:
        summary = ("The results pass the physical sanity limits (sign and size of the forces, friction, sinkage and trim, wetted area, wake)"
                   + (", and the drag has settled." if eng.get("converged") else "."))
    return {"verdict": verdict, "items": items, "summary": summary}


def of(results: Dict[str, Any]) -> Dict[str, Any]:
    """The verdict on the results, worked out now with the current limits (the one stored by the post stage may come
    from an earlier version; the check reads only the results, so it gives the same answer for the same rules)."""
    return check(results)


def attitude_credible(results: Dict[str, Any]) -> bool:
    """False when the sanity limits rule the sinkage and trim estimate out (it is then not shown as a result)."""
    s = of(results)
    return not any(i.get("name") == "Sinkage and trim estimate" and i.get("status") == "invalid" for i in s.get("items") or [])
