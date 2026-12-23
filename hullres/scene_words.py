"""The sentences that go with the tow-tank results in every report (PDF, HTML, PowerPoint): the water, the fastest
flow in the domain, the sinkage and trim history, and the captions of the pictures added in 0.10.1."""
from __future__ import annotations

from typing import Any, Dict, Optional

HYDROSTATICS = ("The hull as it floats in the run (the CFD frame: midship at x = 0, waterline at z = 0), from the side and from "
                "ahead, with the centre of buoyancy B, the centre of flotation F, the transverse metacentre M and the centre of "
                "gravity G when the configuration gives it.")
HULL_AS_UNDERSTOOD = ("What the tool found on the loaded hull before the run: the ends of the waterline (the length the run "
                      "uses), the keel and the still waterline, the stern (a transom and its immersed part, or a pointed stern), a "
                      "bulbous bow, the parallel middle body (shaded), the share of a flat bottom, and the propeller disks the run "
                      "uses, in profile, in the waterplane and in the body plan (fore sections right, aft left). A wrong reading "
                      "(the bow and the stern swapped, the waterline at the wrong height, a transom missed) shows here first.")
FREE_SURFACE = ("The free surface seen from above (to scale), over the wave profile on the hull and along the centre line of the "
                "domain ahead of and behind it, both against x/L from the stern (0) to the bow (1).")
FORCES = "The vertical force and pitch-moment coefficients at every iteration, and the fastest flow in the domain where it is monitored."
SHARES = ("The shares of the drag that come from the shear on the wall (friction) and from the pressure, at every iteration: the "
          "friction coefficient monitor over the drag coefficient monitor, with their mean over the window of the steady-drag check.")
WALL_TIME = ("Left: the wall time since the solve started. Right: the seconds each iteration took, with a moving mean. A step up "
             "in the left line is time spent without progress: a retry after a blow-up goes back and computes iterations again.")


def beach_words(beach: Optional[Dict[str, Any]], scfg: Optional[Dict[str, Any]] = None) -> str:
    """'x 4 .. 6 m before the outlet (1.5 wavelengths of 1.35 m), vertical damping relative to the inflow' or why none."""
    if not beach:
        on = ((scfg or {}).get("numerical_beach") or {}).get("enabled", True)
        return "configured, not in this run's set-up record" if on else "off"
    if not beach.get("enabled"):
        return "none: " + str(beach.get("why") or "off")
    kind = "vertical damping" if str(beach.get("damping_type", "")).startswith("One") else "vertical and streamwise damping"
    return (f"x {beach['x_start']:.3g} .. {beach['x_end']:.3g} m before the outlet ({beach['wavelengths']:.2g} wavelengths of "
            f"{beach['wavelength']:.3g} m), {kind}" + (" relative to the inflow" if beach.get("relative") else ""))


def shares(results: Optional[Dict[str, Any]]) -> str:
    """'shear 52 % and pressure 48 % of the drag over the last 200 iterations' or ''."""
    s = (results or {}).get("force_shares") or {}
    if s.get("shear_pct") is None:
        return ""
    return (f"shear {float(s['shear_pct']):.0f} % and pressure {float(s['pressure_pct']):.0f} % of the drag over the last "
            f"{int(s.get('window') or 0)} iterations")


def wall_time(results: Optional[Dict[str, Any]]) -> str:
    """'2 h 05 min of wall time, 3.1 s per iteration' or ''."""
    w = (results or {}).get("wall_time") or {}
    if not w.get("total_s"):
        return ""
    t = float(w["total_s"])
    h, m = int(t // 3600), int(round((t % 3600) / 60.0))
    if m == 60:
        h, m = h + 1, 0
    span = f"{h} h {m:02d} min" if h else f"{max(m, 1) if t >= 30 else 0} min" if t >= 30 else f"{t:.0f} s"
    per = w.get("median_s_per_iteration")
    return f"{span} of wall time" + (f", {float(per):.3g} s per iteration" if per == per and per else "")


def water(fl: Optional[Dict[str, Any]]) -> str:
    """'fresh water at 15 °C (ITTC ...)' or '' for the program's own values."""
    w = (fl or {}).get("water") or {}
    if w.get("type") in ("fresh", "sea") and w.get("temperature_c") is not None:
        return f"{w['type']} water at {float(w['temperature_c']):g} °C" + (f" ({w['source']})" if w.get("source") else "")
    if w.get("type") == "table" or (w.get("source") and w.get("type") not in (None, "own")):
        return f"water from {w.get('source')}"
    return ""


def v_max(results: Optional[Dict[str, Any]]) -> str:
    """The fastest flow in the domain against the ship speed, or ''."""
    r = results or {}
    vm = (r.get("monitor_tail_mean") or {}).get("v_max")
    if vm is None:
        vm = (r.get("fluent") or {}).get("v_max")
    V = (r.get("speed") or {}).get("V")
    if vm is None or not V:
        return ""
    return f"fastest flow in the domain {float(vm):.3g} m/s, {float(vm) / float(V):.2g} times the ship speed"


def attitude_history(results: Optional[Dict[str, Any]]) -> str:
    """How much the sinkage and trim still moved over the last window, or ''."""
    ah = (results or {}).get("attitude_history") or {}
    if ah.get("sinkage_band_m") is None:
        return ""
    return (f"Over the last {ah.get('samples')} iterations the sinkage moved within {1e3 * float(ah['sinkage_band_m']):.3g} mm and the trim "
            f"within {float(ah['trim_band_deg']):.3g} deg; the means of the two halves of that window differ by "
            f"{1e3 * float(ah['sinkage_drift_m']):.3g} mm and {float(ah['trim_drift_deg']):.3g} deg.")


def powering_rows(p: Dict[str, Any]) -> list:
    """The self-propulsion point as (quantity, value) rows for every report."""
    if not p:
        return []
    if p.get("not_computed"):
        return [("Self-propulsion point", "not computed: " + str(p["not_computed"]))]

    def f(v, fmt="{:.4g}"):
        return fmt.format(v) if isinstance(v, (int, float)) and v == v else "—"
    N = int(p.get("n_propellers") or 1)
    each = " (each propeller)" if N >= 2 else ""
    rows = []
    if N >= 2:
        rows.append(("Propellers", f"{N}, twin screws" + (f", {p['hand']}" if p.get("hand") else "")
                     + ": T, Q, n and J are each propeller's; R, t and P_D the ship's (all shafts)"))
    rn = p.get("renorms")
    rn_txt = (", ".join(f(v, "{:.3f}") for v in rn) if isinstance(rn, (list, tuple)) and len(rn) > 1 else f(p.get("renorm"), "{:.3f}"))
    return rows + [("Rate of revolutions", f"{f(p.get('rpm'))} rpm ({f(p.get('n'))} 1/s)"),
            ("Thrust T / torque Q" + each, f"{f(p.get('T'))} N / {f(p.get('Q'))} N·m"),
            ("Delivered power P_D = 2π n Q" + (f" × {N}" if N >= 2 else ""),
             f"{f(p.get('P_D'))} W" + (f" ({f(p.get('P_D_per_shaft'))} W per shaft)" if N >= 2 and p.get("P_D_per_shaft") is not None else "")),
            ("Bare-hull resistance R_T0 / friction correction F_D", f"{f(p.get('R_T0'))} N / {f(p.get('F_D'))} N"),
            ("Thrust deduction t / effective wake w_T (thrust identity)", f"{f(p.get('t'), '{:.3f}')} / {f(p.get('w_T'), '{:.3f}')}"),
            ("Advance ratio J_T / open-water efficiency η_0", f"{f(p.get('J_T'), '{:.3f}')} / {f(p.get('eta_0'), '{:.3f}')}"),
            ("Hull η_H / relative rotative η_R / propulsive η_D", f"{f(p.get('eta_H'), '{:.3f}')} / {f(p.get('eta_R'), '{:.3f}')} / {f(p.get('eta_D'), '{:.3f}')}"),
            ("Open-water curve", str(p.get("open_water") or "—")),
            ("The rpm loop", ("settled" if p.get("settled") else "NOT settled") + f" after {p.get('updates', 0)} updates; the disk's sources on the "
                             f"{p.get('disk', '—')}; load scaled by {rn_txt} to what the cells carry")] + ship_powering_rows(p)


def ship_powering_rows(p: Dict[str, Any]) -> list:
    """The ship's powering (ITTC-78) as (quantity, value) rows, or a row saying why there is none."""
    s = (p or {}).get("ship") or {}

    def f(v, fmt="{:.4g}"):
        return fmt.format(v) if isinstance(v, (int, float)) and v == v else "—"
    if not s:
        why = (p or {}).get("ship_not_computed")
        return [("Ship (ITTC-78)", "not computed: " + str(why))] if why else []
    N = int(s.get("n_propellers") or 1)
    rows = [("Ship (ITTC-78): rate of revolutions", f"{f(s.get('rpm'))} rpm at {f(s.get('V_S'))} m/s, D {f(s.get('D_S'))} m"
             + (f", {N} propellers" if N >= 2 else "")),
            ("Ship: delivered power P_DS / effective power P_ES", f"{f(s.get('P_DS', 0) / 1e3)} kW / {f(s.get('P_ES', 0) / 1e3)} kW"
             + (f" (P_DS {f(s.get('P_DS_per_shaft', 0) / 1e3)} kW per shaft)" if N >= 2 and s.get("P_DS_per_shaft") is not None else "")),
            ("Ship: thrust T_S / torque Q_S" + (" (each propeller)" if N >= 2 else ""), f"{f(s.get('T_S', 0) / 1e3)} kN / {f(s.get('Q_S', 0) / 1e3)} kN·m"),
            ("Ship: effective wake w_TS / thrust deduction t", f"{f(s.get('w_TS'), '{:.3f}')} / {f(s.get('t'), '{:.3f}')}"
             + (f" ({s['w_TS_rule']})" if N >= 2 and s.get("w_TS_rule") else "")),
            ("Ship: J_TS / η_0 / η_H / η_D", f"{f(s.get('J_TS'), '{:.3f}')} / {f(s.get('eta_0'), '{:.3f}')} / {f(s.get('eta_H'), '{:.3f}')} / "
                                             f"{f(s.get('eta_D'), '{:.3f}')}"),
            ("Ship: open-water curve corrected", str(s.get("curve_correction") or "—"))]
    if s.get("P_DS_bseries_reynolds"):
        rows.append(("Ship: P_DS with the B-series Reynolds correction instead", f"{f(s['P_DS_bseries_reynolds'] / 1e3)} kW at "
                                                                                  f"{f(s.get('rpm_bseries_reynolds'))} rpm (a cross-check)"))
    return rows


def design_data(results: Dict[str, Any]) -> Dict[str, Any]:
    """The run's propeller design data (post/propeller_design.json, named in the results), or {}."""
    import json
    from pathlib import Path

    f = ((results or {}).get("propeller_design") or {}).get("file")
    try:
        return json.loads(Path(f).read_text(encoding="utf-8")) if f and Path(f).is_file() else {}
    except Exception:
        return {}


def _pw(x) -> str:
    if not isinstance(x, (int, float)) or x != x:
        return "—"
    return f"{x / 1e3:.4g} kW" if abs(x) >= 1e4 else f"{x:.4g} W"


def _fo(x) -> str:
    if not isinstance(x, (int, float)) or x != x:
        return "—"
    return f"{x / 1e3:.4g} kN" if abs(x) >= 1e4 else f"{x:.4g} N"


def _holtrop_label(hp: Dict[str, Any]) -> str:
    """Holtrop 1984 (single screw) or Holtrop and Mennen 1982 (twin screws), from the factors' own method."""
    return "Holtrop 1982 (twin)" if "1982" in str((hp or {}).get("method") or "") or int((hp or {}).get("screws") or 1) >= 2 else "Holtrop 1984"


def _short_source(s: str) -> str:
    s = str(s or "")
    if s.startswith("Holtrop"):                         # Holtrop's factors (a CFD point not used is named in the brackets)
        return "Holtrop 1982 (twin)" if "1982" in s else "Holtrop 1984"
    if "self-propulsion" in s:
        return "the CFD self-propulsion point" + (" (ITTC-78 to the ship)" if "ship" in s else "")
    if "nominal" in s:
        return "the CFD nominal wake"
    if "Holtrop" in s:
        return "Holtrop 1982 (twin)" if "1982" in s else "Holtrop 1984"
    return s[:60]


def propeller_design_rows(d: Dict[str, Any], short: bool = False) -> list:
    """The propeller design data as (quantity, value) rows for every report; short: one line each (a slide)."""
    if not d:
        return []
    if short:
        b, f, rm, rq, r = d.get("basis") or {}, d.get("factors") or {}, d.get("room") or {}, d.get("required") or {}, d.get("recommended")

        def g(v, fmt="{:.3f}"):
            return fmt.format(v) if isinstance(v, (int, float)) and v == v else "—"
        N = int(d.get("n_propellers") or 1)
        rows = []
        if r:
            rows += [("Recommended", (f"{N} × " if N >= 2 else "") + f"B{r['Z']}-{100 * r['AE_A0']:.0f}: D {g(r['D'], '{:.4g}')} m, P/D {g(r['P_D'])}, "
                                     f"{g(r['rpm'], '{:.4g}')} rpm"),
                     ("η_0 / η_D", f"{g(r['eta_0'])} / {g(r['eta_D'])}"),
                     ("P_D / P_B / engine rating" + (" (total)" if N >= 2 else ""), f"{_pw(r['P_D_W'])} / {_pw(r['P_B_W'])} / {_pw(r['P_MCR_W'])}")]
            if N >= 2 and r.get("P_MCR_shaft_W") is not None:
                rows.append(("Per shaft", f"{_pw(r.get('P_D_shaft_W'))} / {_pw(r.get('P_B_shaft_W'))} / {_pw(r.get('P_MCR_shaft_W'))}"))
        else:
            rows.append(("Recommended", "none (see the notes)"))
        hp = f.get("holtrop") or {}
        nm = f.get("nominal") or {}
        rows += [("Designed for", f"{b.get('at')}: {g(b.get('V'), '{:.4g}')} m/s, R_T {_fo(b.get('R_T'))}"),
                 ("w / t used", f"{g(f.get('w'))} / {g(f.get('t'))}: {_short_source(f.get('source'))}"),
                 (_holtrop_label(hp) + " w / t / η_R", f"{g(hp.get('w'))} / {g(hp.get('t'))} / {g(hp.get('eta_R'))}"),
                 ("CFD nominal wake w_n", (f"{g(nm.get('w_n_model'))} model" + (f", {g(nm['w_n_ship'])} ship" if nm.get("w_n_ship") is not None else ""))
                  if nm.get("w_n_model") is not None else "—"),
                 ("Room at the stern", f"D up to {g(rm.get('D'), '{:.4g}')} m (D/T {g(rm.get('D_over_T'))})"),
                 ("Thrust asked" + (" (each)" if N >= 2 else ""), f"{_fo(rq.get('T'))} at V_A {g(rq.get('V_A'), '{:.4g}')} m/s")]
        return rows
    b, f, rm, rq, r = d.get("basis") or {}, d.get("factors") or {}, d.get("room") or {}, d.get("required") or {}, d.get("recommended")

    def g(v, fmt="{:.3f}"):
        return fmt.format(v) if isinstance(v, (int, float)) and v == v else "—"
    N = int(d.get("n_propellers") or 1)
    rows = []
    if N >= 2:
        rows.append(("Propellers", f"{N}, twin screws: each propeller carries 1/{N} of the thrust; the powers are given in total and per shaft"))
    if r:
        rows += [("Recommended propeller", (f"{N} × " if N >= 2 else "") + f"B{r['Z']}-{100 * r['AE_A0']:.0f} (Wageningen B-series): "
                                           f"D {g(r['D'], '{:.4g}')} m, P/D {g(r['P_D'])}, {g(r['rpm'], '{:.4g}')} rpm"),
                 ("Open-water / quasi-propulsive efficiency", f"η_0 {g(r['eta_0'])} / η_D {g(r['eta_D'])}"),
                 ("Delivered / brake power / engine rating" + (" (total)" if N >= 2 else ""), f"{_pw(r['P_D_W'])} / {_pw(r['P_B_W'])} / {_pw(r['P_MCR_W'])}")]
        if N >= 2 and r.get("P_MCR_shaft_W") is not None:
            rows.append(("Delivered / brake power / engine rating per shaft",
                         f"{_pw(r.get('P_D_shaft_W'))} / {_pw(r.get('P_B_shaft_W'))} / {_pw(r.get('P_MCR_shaft_W'))}"))
        rows.append(("Why this one", str(r.get("why") or "")))
    else:
        rows.append(("Recommended propeller", str(d.get("no_recommendation") or "none")))
    rows += [("Designed for", f"{b.get('at')}: V {g(b.get('V'), '{:.4g}')} m/s ({g(b.get('knots'), '{:.3g}')} kn), R_T {_fo(b.get('R_T'))} "
                              f"({b.get('R_T_source')})"),
             ("Wake w / thrust deduction t", f"{g(f.get('w'))} / {g(f.get('t'))}: {f.get('source')}")]
    hp = f.get("holtrop") or {}
    if hp:
        rows.append((_holtrop_label(hp) + ": w / t / η_R", f"{g(hp.get('w'))} / {g(hp.get('t'))} / {g(hp.get('eta_R'))}"
                     + (f" (outside MAN's typical range: {', '.join(hp['outside_typical'])})" if hp.get("outside_typical") else "")))
    nm = f.get("nominal") or {}
    if nm.get("w_n_model") is not None:
        rows.append(("CFD nominal wake w_n", f"{g(nm['w_n_model'])} at the model" + (f", {g(nm['w_n_ship'])} at the ship" if nm.get("w_n_ship") is not None else "")))
    rows += [("Room at the stern", f"D up to {g(rm.get('D'), '{:.4g}')} m (D/T {g(rm.get('D_over_T'))}): {rm.get('rule', '')}"),
             ("Thrust asked" + (" (each propeller)" if N >= 2 else ""),
              f"T {_fo(rq.get('T'))} at V_A {g(rq.get('V_A'), '{:.4g}')} m/s, shaft {g(rq.get('h_shaft'), '{:.3g}')} m under the water"
              + (f"; {_fo(rq.get('T_total'))} in total" if N >= 2 and rq.get("T_total") is not None else ""))]
    return rows


def propeller_candidate_rows(d: Dict[str, Any]) -> list:
    """One row per candidate: blades, A_E/A_0, P/D, rpm, eta_0, eta_D, P_D, Burrill margin, the verdict."""
    pool = (d.get("candidates_at_shaft_speed") or []) or (d.get("candidates") or [])
    r = d.get("recommended") or {}
    out = []
    for c in pool:
        bur = c.get("burrill") or {}

        def g(k, fmt="{:.3f}"):
            v = c.get(k)
            return fmt.format(v) if isinstance(v, (int, float)) and v == v else "—"
        rec = bool(r) and c.get("Z") == r.get("Z") and c.get("passes") and abs((c.get("eta_D") or 0) - r.get("eta_D", -1)) < 1e-12
        out.append([str(c.get("Z")), g("AE_A0", "{:.2f}"), g("P_D"), g("rpm", "{:.4g}"), g("eta_0"), g("eta_D"), _pw(c.get("P_D_W")),
                    f"{100 * bur['margin']:+.0f} %" if bur.get("margin") is not None else "—",
                    "recommended" if rec else ("; ".join(c.get("reasons") or []) or ("passes" if c.get("passes") else "fails"))])
    return out


PROPELLER_CANDIDATE_HEADER = ["Z", "A_E/A_0", "P/D", "rpm", "η_0", "η_D", "P_D", "Burrill margin", "Note"]

PROPELLER_DESIGN_NOTE = ("Recommended data for the design of the propeller (Wageningen B-series, one or two propellers). The resistance is "
                         "the ship's (ITTC-78) when the run has a scale; w, t and η_R are the CFD self-propulsion point's, else "
                         "Holtrop's formulas (1984 single screw, 1982 twin screws). The diameter is the largest that keeps the class clearances to the hull (the "
                         "tip 0.25 D, ABS; at 0.7 R (0.35 - 0.02 Z) D, DNV; 0.035 D above the base line; the tip 0.2 D under the "
                         "water). For each blade number: Keller's minimum blade area, the pitch ratio of the best open-water "
                         "efficiency for T = R_T / (1 - t) at V_A = V (1 - w), and Burrill's back-cavitation check at 0.7 R (the "
                         "blade area raised until it passes). The brake power uses the shaft efficiency and MAN's sea and engine "
                         "margins. Twin screws, ducted, controllable-pitch and highly skewed propellers, the blade sections, "
                         "strength and the excitation analysis are for the later propeller-design subsystem.")


POWERING_NOTE = ("A body-force disk loaded from the open-water curve: the relative rotative efficiency is 1 by construction, and the "
                 "effective wake follows from the inflow model (the mean axial velocity half a diameter upstream, less the disk's own "
                 "induction). The point is at model scale; when the run is at a scale, the ship's powering follows from it by the "
                 "ITTC-78 method (procedure 7.5-02-03-01.4, 2021): the full-scale wake, the open-water curve corrected for the "
                 "blade-section drag at 0.7 R, and the ship's propeller loading.")


SEQUENCE_FIGURE = ("Left: the drag coefficient over all the meshes of the sequence on one iteration count, a dashed line where the "
                   "next mesh starts (with its cells). Right: the free sinkage and trim each mesh's forces point to; with free "
                   "sinkage and trim the next mesh is solved there.")


def level_label(row: Dict[str, Any]) -> str:
    """'5', or '6 (again)' for the last mesh solved once more at the sinkage and trim it pointed to."""
    return f"{row.get('level')}" + (" (again)" if row.get("repeat") else "")


def wall(seconds) -> str:
    from .sequencing import wall_words

    return wall_words(seconds)


def started_words(row: Dict[str, Any]) -> str:
    return "the mesh before" if row.get("started_from") == "interpolated" else "the initialisation"


def attitude_pair(sinkage_m: Optional[float], trim_deg: Optional[float]) -> str:
    if sinkage_m is None or trim_deg is None:
        return "—"
    return f"{1e3 * float(sinkage_m):.3g} / {float(trim_deg):.3g}"


def pose_words(seq_p: Dict[str, Any]) -> str:
    """Where the last mesh of a sequence was solved, against the hull at rest."""
    pose = seq_p.get("pose") or {}
    return (f"sinkage {1e3 * float(pose.get('sinkage_m', 0.0)):.3g} mm (down +) and trim {float(pose.get('trim_deg', 0.0)):.3g} deg (bow down +) "
            f"from the waterline given; mesh {seq_p.get('level')} of {seq_p.get('of')}. The hydrostatics above are those at rest.")


def sequence_intro(sq: Dict[str, Any]) -> str:
    n, k = sq.get("n_levels"), sq.get("interpolated", 0)
    motion = ("the hull was moved between them to the sinkage and trim its forces gave (quasi-static free sinkage and trim)" if sq.get("free_motion")
              else "the hull kept its waterline" + (f" ({sq['why_fixed']})" if sq.get("why_fixed") else ""))
    stop = ("The coarse meshes stopped once their drag and the sinkage and trim their forces give had settled, or at their "
            "iteration cap." if sq.get("free_motion") and ((sq.get("settings") or {}).get("level_attitude_stop", True))
            else "The coarse meshes stopped once their drag had settled, or at their iteration cap.")
    again = (" The last mesh was solved once more at the sinkage and trim it pointed to, because they still differed from the "
             "mesh before by more than the tolerance." if sq.get("repeats") else "")
    return (f"The run was solved on {n} meshes, coarse to fine, the last one being the run's own; {k} of them started from the solution "
            f"of the mesh before (Fluent's interpolation), and {motion}. {stop}{again}")


def sequence_settled(sq: Dict[str, Any]) -> str:
    fc = sq.get("final_change")
    if not fc:
        return ""
    return (f"Between the last two meshes the sinkage changed by {1e3 * float(fc['sinkage_change_m']):.3g} mm (tolerance "
            f"{1e3 * float(fc['tolerance_sinkage_m']):.3g} mm) and the trim by {float(fc['trim_change_deg']):.3g} deg: "
            + ("settled." if fc.get("settled") else "not settled; one more mesh, or a continuation of the last, is needed."))


def attitude_caption(results: Optional[Dict[str, Any]]) -> str:
    return ("The sinkage at midship (down +) and the trim (bow down +) the free hull would take under the loads of each iteration "
            "(the same linear hydrostatic response as the final estimate). " + attitude_history(results)).strip()
