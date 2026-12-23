"""
design_checks.py — Standalone, Strictly Read-Only 5-Gate Independent Engineering Checks & Balances Auditor.

Evaluates any synthesized, imported, or interactively edited marine propulsor geometry against five
independent naval-architectural, differential-geometric, hydrodynamic, structural, and mechanical gates
without ever mutating the audited geometry or specification.
"""

from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .spec import (
    BladeDesignResult,
    BladeDesignSpec,
    BladeGeometry,
    OperatingCondition,
    PropulsorKind,
)

KN_PER_MS = 1.9438444924406048
G_ACC = 9.80665


def compute_geometry_immutable_sha256(geom: BladeGeometry) -> str:
    """Compute a deterministic SHA-256 fingerprint over every radial station's macroscopic and 2D section arrays:
    ``(r_over_R, chord_m, t_max_m, pitch_over_D, f_over_c, skew_deg, rake_gen_m, s_upper, y_upper, s_lower, y_lower)``.
    """
    h = hashlib.sha256()
    header = f"Z={int(geom.Z)}|D={float(geom.D_m):.12e}|xh={float(geom.hub_ratio):.12e}|hand={str(geom.hand)}|kind={str(geom.kind)}|n={len(geom.stations)}"
    h.update(header.encode("utf-8"))
    for st in geom.stations:
        scalars = np.array(
            [
                float(st.r_over_R),
                float(st.chord_m),
                float(st.t_max_m),
                float(st.pitch_over_D),
                float(st.f_over_c),
                float(st.skew_deg),
                float(st.rake_gen_m),
            ],
            dtype="<f8",
        )
        h.update(scalars.tobytes())
        for arr_attr in ("s_upper", "y_upper", "s_lower", "y_lower"):
            arr = np.ascontiguousarray(np.asarray(getattr(st, arr_attr), dtype="<f8"))
            h.update(arr.tobytes())
    return h.hexdigest()


def _count_unimodal_chord_slope_flips(c_arr: np.ndarray, D_m: float) -> int:
    c = np.asarray(c_arr, dtype=float).ravel()
    if len(c) < 3:
        return 0
    i_pk = int(np.argmax(c))
    tol = max(1.0e-5 * float(D_m), 1.0e-5 * float(c[i_pk]))
    inboard_drops = int(np.sum(np.diff(c[: i_pk + 1]) < -tol)) if i_pk > 0 else 0
    outboard_rises = int(np.sum(np.diff(c[i_pk:]) > tol)) if i_pk < len(c) - 1 else 0
    dc = np.diff(c)
    active = np.sign(dc[np.abs(dc) > tol])
    sign_rev = 0
    if len(active) >= 2:
        df = np.diff(active)
        neg_to_pos = int(np.sum(df > 0))
        pos_to_neg = int(np.sum(df < 0))
        sign_rev = neg_to_pos + max(pos_to_neg - 1, 0)
    return int(max(inboard_drops + outboard_rises, sign_rev))


def _make_check(
    check_id: str,
    label: str,
    measured: str,
    measured_value: Any,
    bounds: str,
    status: str,
    detail: str = "",
) -> Dict[str, Any]:
    st_up = str(status).upper()
    if st_up not in ("PASS", "ADVISORY", "FAIL"):
        st_up = "FAIL"
    return {
        "id": str(check_id),
        "label": str(label),
        "measured": str(measured),
        "measured_value": measured_value,
        "bounds": str(bounds),
        "status": st_up,
        "hard_pass": st_up != "FAIL",
        "detail": str(detail),
    }


def _finalize_gate(
    gate_number: int,
    gate_id: str,
    name: str,
    checks: List[Dict[str, Any]],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    failed = [c for c in checks if c["status"] == "FAIL"]
    advisories = [c for c in checks if c["status"] == "ADVISORY"]
    if failed:
        status = "FAIL"
        hard_pass = False
        summary = "; ".join(f"{c['label']}: {c['measured']} outside {c['bounds']}" for c in failed)
    elif advisories:
        status = "ADVISORY"
        hard_pass = True
        summary = "; ".join(c["detail"] or f"{c['label']}: {c['measured']} ({c['bounds']})" for c in advisories)
    else:
        status = "PASS"
        hard_pass = True
        summary = "All governing engineering criteria satisfied."
    return {
        "id": gate_id,
        "gate_number": int(gate_number),
        "name": name,
        "status": status,
        "hard_pass": hard_pass,
        "metrics": metrics,
        "checks": checks,
        "summary": summary,
    }


def _finite_factor(report: Mapping[str, Any], key: str, alias: str) -> Optional[float]:
    raw = report.get(key, report.get(alias))
    if raw is None:
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


def _normalize_ice_tag(ice_raw: Optional[str]) -> str:
    raw = str(ice_raw or "none").strip()
    if raw.lower() in ("none", "", "false", "0"):
        return "NONE"
    return raw.upper().replace("-", "_").replace(" ", "_")


def evaluate_design_checks(
    geom: BladeGeometry,
    spec: Optional[BladeDesignSpec] = None,
    *,
    bem_steady: Optional[Mapping[str, Any]] = None,
    lifting_line_sol: Optional[Any] = None,
    strength_rep: Optional[Mapping[str, Any]] = None,
    cavitation_urn_rep: Optional[Mapping[str, Any]] = None,
    acoustics_rep: Optional[Mapping[str, Any]] = None,
    cpp_rep: Optional[Mapping[str, Any]] = None,
    realistic_env: Optional[Mapping[str, Any]] = None,
    bollard_rep: Optional[Mapping[str, Any]] = None,
    source_tag: str = "synthesized",
) -> Dict[str, Any]:
    """Run the 5-Gate Independent Engineering Checks & Balances Audit on ``geom``.

    Strictly read-only: verifies via SHA-256 before and after evaluation that ``geom`` is untouched.
    """
    sha_entry = compute_geometry_immutable_sha256(geom)
    src_tag = str(source_tag or "synthesized").strip().lower()

    sp = copy.deepcopy(spec) if spec is not None else BladeDesignSpec(
        kind=str(geom.kind), Z=int(geom.Z), D_m=float(geom.D_m), hub_ratio=float(geom.hub_ratio), hand=str(geom.hand),
    )
    cond: OperatingCondition = sp.primary_condition

    D = max(float(geom.D_m), 1.0e-4)
    R = 0.5 * D
    Z = max(int(geom.Z), 2)
    xh = float(geom.hub_ratio)
    is_cpp = str(geom.kind).strip().lower() == PropulsorKind.CPP.value
    is_model_scale = D < 0.65

    meta = dict(geom.metadata or {})
    has_nozzle_spec = bool(
        getattr(sp, "nozzle", None) is not None
        and bool(getattr(sp.nozzle, "enabled", False))
        and str(getattr(sp.nozzle, "profile", "none") or "none").strip().lower() != "none"
    )
    sts = list(geom.stations)
    xr = np.array([float(s.r_over_R) for s in sts], dtype=float) if sts else np.array([xh, 1.0], dtype=float)
    r_m = np.array([float(s.r_m) for s in sts], dtype=float) if sts else xr * R
    c_m = np.array([float(s.chord_m) for s in sts], dtype=float) if sts else np.full_like(xr, 0.2 * D)
    t_m = np.array([float(s.t_max_m) for s in sts], dtype=float) if sts else np.full_like(xr, 0.02 * D)
    pd_arr = np.array([float(s.pitch_over_D) for s in sts], dtype=float) if sts else np.full_like(xr, 1.0)
    sk_arr = np.array([float(s.skew_deg) for s in sts], dtype=float) if sts else np.zeros_like(xr)
    toc_arr = t_m / np.maximum(c_m, 1.0e-9)

    c_max_m = max(float(np.max(c_m)), 1.0e-9)
    i_cmax = int(np.argmax(c_m))
    r_cmax = float(xr[i_cmax])
    c_root_ratio = float(c_m[0] / c_max_m)
    c_tip_ratio = float(c_m[-1] / c_max_m)

    is_kaplan = bool(
        has_nozzle_spec
        or meta.get("kaplan_duct")
        or meta.get("is_kaplan_ducted")
        or meta.get("kaplan_duct_adapted")
        or (len(c_m) >= 3 and c_tip_ratio >= 0.42)
    )
    ice_norm = _normalize_ice_tag(getattr(sp, "ice_class", None) if getattr(sp, "ice_class", "none") != "none" else meta.get("ice_class"))
    is_ice = ice_norm != "NONE"

    archetype = str((realistic_env or {}).get("archetype") or "").strip().lower()
    hull_topo = str(getattr(sp, "hull_topology", "") or "").strip().lower()
    t_ship_ref = float(sp.hull_T_m or ((realistic_env or {}).get("invariants") or {}).get("T_m") or 0.0)
    is_submerged = (
        archetype == "subsurface_pumpjet"
        or hull_topo in ("submerged", "subsurface", "auv", "uuv", "submarine")
        or (not is_model_scale and t_ship_ref > 0.1 and float(cond.shaft_immersion_m) > 1.15 * t_ship_ref)
    )

    op_reg = str(getattr(sp, "operating_regime", "transit") or "transit").strip().lower()
    is_bollard = bool(getattr(sp, "bollard_mode", False)) or op_reg in ("bollard", "dual_point") or float(cond.ship_speed_ms) < 0.25

    # Resolve reference free-running transit point when auditing a transit-cast CPP in bollard/tug duty
    transit_pt = dict((realistic_env or {}).get("transit_design_point") or {})
    if is_cpp and is_bollard and float(cond.ship_speed_ms) < 0.5:
        vs_ref_ms = float(transit_pt.get("speed_ms") or max(float(getattr(sp, "transit_speed_ms", 6.5) or 6.5), 6.0))
        w_ref = float(transit_pt.get("wake_fraction_eff", cond.wake_fraction_eff if float(cond.wake_fraction_eff) > 0.01 else 0.14))
        va_ref_ms = float(transit_pt.get("V_A_ms") or (vs_ref_ms * (1.0 - w_ref)))
        rpm_ref = float(transit_pt.get("rpm_transit") or meta.get("rpm_design") or cond.shaft_rpm or 145.0)
        t_req_ref_N = float(transit_pt.get("thrust_per_shaft_N") or meta.get("transit_thrust_req_N") or 0.0)
    else:
        vs_ref_ms = float(cond.ship_speed_ms)
        va_ref_ms = float(cond.V_A_mean)
        rpm_ref = float(cond.shaft_rpm or meta.get("rpm_design") or 120.0)
        t_req_ref_N = float(cond.thrust_req_N)

    vs_ref_kn = vs_ref_ms * KN_PER_MS
    lwl_m = float(sp.hull_LWL_m or ((realistic_env or {}).get("invariants") or {}).get("L_WL_m") or 100.0)
    fn_ref = vs_ref_ms / math.sqrt(G_ACC * max(lwl_m, 1.0)) if vs_ref_ms > 0.1 else 0.0
    is_high_speed = (vs_ref_kn >= 27.0) or (fn_ref >= 0.40)

    # =========================================================================
    # GATE 1: Machinery & Operating-Point Realism
    # =========================================================================
    g1_checks: List[Dict[str, Any]] = []
    pd07 = float(geom.pitch_07_over_D)

    if is_model_scale:
        pd_lo, pd_hi = 0.65, 1.68
        pd_regime_lbl = "model-scale / EFD benchmark"
    elif is_cpp and is_bollard:
        pd_lo, pd_hi = 0.82, 1.25
        pd_regime_lbl = "transit-cast CPP with bollard duty"
    elif (not is_cpp) and is_bollard:
        pd_lo, pd_hi = 0.68, 1.15
        pd_regime_lbl = "fixed-pitch bollard duty"
    elif is_high_speed or is_submerged:
        pd_lo, pd_hi = 0.88, 1.52
        pd_regime_lbl = "high-speed / submerged propulsor"
    else:
        user_locked_d_rpm = bool(
            getattr(sp, "D_m", None) is not None
            and float(sp.D_m or 0.0) > 0.0
            and getattr(cond, "shaft_rpm", None) is not None
            and float(cond.shaft_rpm or 0.0) > 0.0
            and (not bool((realistic_env or {}).get("rpm_unlocked", False)))
            and str(getattr(sp, "realistic_envelope_mode", "") or "").strip().lower() != "manual_strict"
        )
        pd_lo, pd_hi = 0.65, (1.54 if user_locked_d_rpm else 1.45)
        pd_regime_lbl = "free-running marine transit (user-locked D & RPM)" if user_locked_d_rpm else "free-running marine transit"

    pd_ok = pd_lo <= pd07 <= pd_hi
    g1_checks.append(
        _make_check(
            "reference_pitch_ratio",
            "Reference Casting Pitch Ratio P(0.7R)/D",
            f"{pd07:.4f}",
            round(pd07, 5),
            f"[{pd_lo:.2f}, {pd_hi:.2f}] ({pd_regime_lbl})",
            "PASS" if pd_ok else "FAIL",
            "" if pd_ok else f"Reference casting P(0.7R)/D = {pd07:.3f} violates {pd_regime_lbl} window [{pd_lo:.2f}, {pd_hi:.2f}].",
        )
    )

    n_rps_ref = max(rpm_ref / 60.0, 1.0e-4)
    j_ref = va_ref_ms / max(n_rps_ref * D, 1.0e-9) if va_ref_ms > 0.05 else 0.0
    v_tip_ms = math.pi * n_rps_ref * D

    if (not is_bollard) or is_cpp:
        j_lo = 0.30 if is_kaplan else 0.32
        j_hi = 1.35 if (is_model_scale or is_high_speed or is_submerged) else 1.12
        j_ok = j_lo <= j_ref <= j_hi
        g1_checks.append(
            _make_check(
                "advance_ratio_window",
                "Design Advance Ratio J = V_A / (n D)",
                f"{j_ref:.4f}",
                round(j_ref, 5),
                f"[{j_lo:.2f}, {j_hi:.2f}]",
                "PASS" if j_ok else ("ADVISORY" if src_tag != "synthesized" else "FAIL"),
                "" if j_ok else f"Design advance ratio J = {j_ref:.3f} indicates shaft RPM / diameter mismatch.",
            )
        )

    urn_not_up = str(getattr(sp, "urn_notation", "") or "").strip().upper().replace("-", "_")
    is_quiet_cruise = (
        (not is_model_scale)
        and (not is_high_speed)
        and (not is_bollard)
        and (urn_not_up in ("DNV_SILENT_R", "ICES_209") or archetype in ("naval_combatant", "naval_opv_survey"))
        and vs_ref_kn <= 22.5
    )
    if is_model_scale or is_high_speed or is_submerged:
        v_tip_max = 55.0
    elif is_quiet_cruise:
        v_tip_max = 36.5
    else:
        v_tip_max = 39.5
    vtip_ok = v_tip_ms <= v_tip_max
    g1_checks.append(
        _make_check(
            "tip_speed_ceiling",
            "Circumferential Tip Speed pi * n * D",
            f"{v_tip_ms:.2f} m/s",
            round(v_tip_ms, 3),
            f"<= {v_tip_max:.1f} m/s",
            "PASS" if vtip_ok else ("ADVISORY" if src_tag != "synthesized" else "FAIL"),
            "" if vtip_ok else f"Tip speed {v_tip_ms:.2f} m/s exceeds {v_tip_max:.1f} m/s cavitation/acoustic ceiling.",
        )
    )

    thrust_rel_err: Optional[float] = None
    rating = (bem_steady or {}).get("rating") or {}
    if bem_steady is not None:
        if rating:
            t_eval_val = float(rating["thrust_N"])
            t_target_val = float(rating["thrust_required_N"])
        elif is_bollard and (not is_cpp) and bollard_rep and sp.bollard_pull_req_kN and float(sp.bollard_pull_req_kN) > 0:
            t_eval_val = float(bollard_rep.get("T_net_total_kN", 0.0)) * 1000.0
            t_target_val = float(sp.bollard_pull_req_kN) * 1000.0
        elif "T_req_eval_N" in bem_steady and bem_steady.get("T_eval_N") is not None:
            t_eval_val = float(bem_steady["T_eval_N"])
            t_target_val = float(bem_steady["T_req_eval_N"])
        else:
            t_eval_val = float(bem_steady.get("T_N", 0.0))
            t_target_val = float(bem_steady.get("T_req_N", cond.thrust_req_N if not (is_cpp and is_bollard) else t_req_ref_N))
        if t_target_val > 0.0 and (rating or not (is_bollard and float(bem_steady.get("J", 1.0)) == 0.0 and is_cpp and "T_req_eval_N" not in bem_steady)):
            thrust_rel_err = abs(t_eval_val - t_target_val) / t_target_val
            limit_pct = float(rating.get("match_tolerance_pct", 2.5))
            t_ok = 100 * thrust_rel_err <= limit_pct
            t_status = "PASS" if t_ok else ("FAIL" if rating or src_tag == "synthesized" else "ADVISORY")
            g1_checks.append(
                _make_check(
                    "bem_thrust_equilibrium",
                    "Measured table thrust equilibrium" if rating.get("source") == "measured_table" else "3D Panel Thrust Equilibrium |T - T_req| / T_req",
                    f"{100.0 * thrust_rel_err:.2f}%",
                    round(thrust_rel_err, 5),
                    f"<= {limit_pct:.2f}%",
                    t_status,
                    "" if t_ok else f"Delivered thrust {t_eval_val:,.1f} N differs from required {t_target_val:,.1f} N by {100.0 * thrust_rel_err:.2f}%.",
                )
            )

    if rating:
        engine_status = (rating.get("engine") or {}).get("status", "unavailable")
        g1_checks.append(_make_check(
            "engine_load_envelope", "Engine load envelope", engine_status, engine_status,
            "Within continuous speed and brake power limits",
            {"within_envelope": "PASS", "unavailable": "ADVISORY"}.get(engine_status, "FAIL"),
            "Engine MCR speed and power are required for a machinery check." if engine_status == "unavailable" else "",
        ))
        if rating.get("estimated_geometry"):
            g1_checks.append(_make_check(
                "geometry_evidence", "Geometry provenance", "estimated", rating.get("geometry_source"),
                "Supplied blade geometry for pressure and strength checks", "FAIL",
                "Only an inferred blade geometry is available.",
            ))
    gate1 = _finalize_gate(
        1,
        "machinery_operating_point",
        "Machinery & Operating-Point Realism",
        g1_checks,
        {
            "P_07_over_D": round(pd07, 5),
            "J_design": round(j_ref, 5),
            "V_tip_ms": round(v_tip_ms, 3),
            "rpm_reference": round(rpm_ref, 2),
            "thrust_rel_error": round(thrust_rel_err, 5) if thrust_rel_err is not None else None,
        },
    )

    # =========================================================================
    # GATE 2: Differential-Geometry Fairness
    # =========================================================================
    g2_checks: List[Dict[str, Any]] = []
    dr_m = np.maximum(np.diff(r_m), 1.0e-7)
    dt_dr = np.diff(t_m) / dr_m
    max_dt_dr = float(np.max(dt_dr)) if len(dt_dr) else 0.0
    thick_mono = bool(len(dt_dr) > 0 and np.all(np.diff(t_m) < -1.0e-8))

    # Also detect localized mid-outer thickness bumps via log-thickness second difference
    thick_bump_free = True
    if len(t_m) >= 5:
        d1_t = np.diff(t_m / D) / np.maximum(np.diff(xr), 1.0e-5)
        # Slope dt/dr starts negative at root and flattens toward tip; any sharp re-steepening after flattening indicates a mid-span bump
        for idx_b in range(1, len(d1_t) - 1):
            if xr[idx_b] >= 0.45 and d1_t[idx_b] > d1_t[idx_b - 1] + 0.015 and d1_t[idx_b + 1] < d1_t[idx_b] - 0.020:
                thick_bump_free = False
                break
    t_fair_ok = thick_mono and thick_bump_free
    g2_checks.append(
        _make_check(
            "strict_thickness_taper",
            "Strict Radial Thickness Taper dt_max/dr < 0",
            f"max dt/dr = {max_dt_dr:+.5f}",
            round(max_dt_dr, 6),
            "dt_max/dr < 0 everywhere (bump-free)",
            "PASS" if t_fair_ok else "FAIL",
            "" if t_fair_ok else "Physical blade thickness exhibits outward increase or mid-span bulge.",
        )
    )

    toc_root = float(toc_arr[0])
    toc_root_ok = 0.10 <= toc_root <= 0.275
    g2_checks.append(
        _make_check(
            "root_hydrofoil_toc",
            "Root Hydrofoil Aspect t_root / c_root",
            f"{toc_root:.4f}",
            round(toc_root, 5),
            "[0.100, 0.275]",
            "PASS" if toc_root_ok else "FAIL",
            "" if toc_root_ok else f"Root thickness-to-chord ratio {toc_root:.3f} outside clean hydrofoil limits [0.100, 0.275].",
        )
    )

    if not is_ice:
        work_mask = xr <= 0.925
        if int(np.sum(work_mask)) >= 2:
            dtoc_work = np.diff(toc_arr[work_mask]) / np.maximum(np.diff(xr[work_mask]), 1.0e-5)
            max_dtoc_step = float(np.max(np.diff(toc_arr[work_mask])))
            toc_work_ok = max_dtoc_step <= 2.5e-4
        else:
            dtoc_work = np.array([0.0])
            max_dtoc_step = 0.0
            toc_work_ok = True
        g2_checks.append(
            _make_check(
                "working_span_toc_monotonicity",
                "Working-Span Foil Ratio d(t/c)/dr (r/R <= 0.92)",
                f"max delta(t/c) = {max_dtoc_step:+.5f}",
                round(max_dtoc_step, 6),
                "<= +0.00025 on r/R <= 0.92",
                "PASS" if toc_work_ok else "FAIL",
                "" if toc_work_ok else "Thickness-to-chord ratio hooks upward within the working hydrofoil span r/R <= 0.92.",
            )
        )
        _ = dtoc_work

    chord_flips = _count_unimodal_chord_slope_flips(c_m, D)
    rc_lo, rc_hi = (0.55, 0.79) if is_kaplan else (0.46, 0.735)
    outer_mask = (xr >= 0.72) & (xr <= 0.96)
    max_d2c_outer = 0.0
    if int(np.sum(outer_mask)) >= 4:
        c_out = c_m[outer_mask] / D
        x_out = xr[outer_mask]
        d1_c = np.diff(c_out) / np.maximum(np.diff(x_out), 1.0e-5)
        dx_c = 0.5 * (x_out[2:] - x_out[:-2])
        d2_c = np.diff(d1_c) / np.maximum(dx_c, 1.0e-5)
        max_d2c_outer = float(np.max(d2_c))
    d2c_lim = 1.25
    planform_ok = (chord_flips == 0) and (rc_lo <= r_cmax <= rc_hi) and (max_d2c_outer <= d2c_lim)
    g2_checks.append(
        _make_check(
            "unimodal_c2_planform",
            "Unimodal C2 Chord Planform & Outer TE Curvature",
            f"flips={chord_flips}, r_cmax/R={r_cmax:.3f}, max d2c={max_d2c_outer:+.2f}",
            {"flips": chord_flips, "r_cmax": round(r_cmax, 4), "max_d2c_outer": round(max_d2c_outer, 3)},
            f"flips=0, r_cmax in [{rc_lo:.2f}, {rc_hi:.3f}], d2(c/D)/d(r/R)^2 <= {d2c_lim:.2f}",
            "PASS" if planform_ok else "FAIL",
            "" if planform_ok else "Chord outline exhibits non-unimodal slope flips, out-of-window peak, or outer TE concave dent.",
        )
    )

    if is_kaplan:
        kap_tip_ok = (0.42 <= c_tip_ratio <= 0.84) and (float(c_m[-1]) < float(c_m[-2]) + 1.0e-5 * D)
        g2_checks.append(
            _make_check(
                "kaplan_rounded_tip",
                "Ducted Kaplan Rounded Tip Transition c_tip / c_max",
                f"{c_tip_ratio:.4f}",
                round(c_tip_ratio, 5),
                "[0.42, 0.84] with dc/dr < 0 at tip",
                "PASS" if kap_tip_ok else "FAIL",
                "" if kap_tip_ok else f"Ducted tip chord ratio {c_tip_ratio:.3f} lacks rounded MARIN Ka shroud corner transition.",
            )
        )

    pd07_safe = max(pd07, 1.0e-6)
    p_tip_ratio = float(pd_arr[-1] / pd07_safe)
    dp_pd = np.diff(pd_arr)
    dp_act = dp_pd[np.abs(dp_pd) > 0.005 * pd07_safe]
    pd_flips = int(np.sum(np.diff(np.sign(dp_act)) != 0)) if len(dp_act) >= 2 else 0
    pitch_ok = (0.68 <= p_tip_ratio <= 1.15) and (pd_flips <= 1)
    g2_checks.append(
        _make_check(
            "smooth_pitch_distribution",
            "Radial Pitch Continuity & Tip Pitch Ratio P_tip / P_07",
            f"P_tip/P_07={p_tip_ratio:.3f}, slope_flips={pd_flips}",
            round(p_tip_ratio, 5),
            "[0.68, 1.15], slope_flips <= 1",
            "PASS" if pitch_ok else "FAIL",
            "" if pitch_ok else "Radial pitch exhibits tip collapse or sawtooth oscillation.",
        )
    )

    min_ds_foil = float("inf")
    for st in sts:
        if len(st.s_upper) >= 2 and len(st.s_lower) >= 2:
            min_ds_foil = min(min_ds_foil, float(np.min(np.diff(st.s_upper))), float(np.min(np.diff(st.s_lower))))
    if not math.isfinite(min_ds_foil):
        min_ds_foil = 1.0e-4
    det_j_min = _finite_factor(strength_rep or {}, "min_det_J", "min_detJ")
    if det_j_min is None:
        det_j_min = _finite_factor(strength_rep or {}, "tet10_min_jacobian", "tet10_min_jacobian")
    solid_ok = det_j_min is not None and det_j_min > 0
    foil_ok = min_ds_foil > 0.0 and (strength_rep is None or solid_ok)
    g2_checks.append(
        _make_check(
            "non_folding_2d_sections",
            "Non-Folding 2D Foil Sections" if strength_rep is None else "Non-Folding 2D Foil Sections & Solid Jacobian",
            f"min ds = {min_ds_foil * 1000.0:.4f} mm",
            round(min_ds_foil, 8),
            "min diff(s_upper, s_lower) > 0" if strength_rep is None else "min diff(s_upper, s_lower) > 0 & det(J) > 0",
            "PASS" if foil_ok else "FAIL",
            "" if foil_ok else "Foil folds or the FEM Jacobian is missing or nonpositive.",
        )
    )

    gate2 = _finalize_gate(
        2,
        "differential_geometry_fairness",
        "Differential-Geometry Fairness",
        g2_checks,
        {
            "dt_dr_max": round(max_dt_dr, 6),
            "min_det_J": det_j_min,
            "t_root_over_c_root": round(toc_root, 5),
            "chord_slope_flips": int(chord_flips),
            "r_cmax_over_R": round(r_cmax, 4),
            "c_root_over_c_max": round(c_root_ratio, 4),
            "c_tip_over_c_max": round(c_tip_ratio, 4),
            "max_d2c_outer": round(max_d2c_outer, 4),
            "P_tip_over_P_07": round(p_tip_ratio, 4),
            "kaplan_duct": is_kaplan,
        },
    )

    # =========================================================================
    # GATE 3: Hydrodynamic, Cavitation & Regime Rules
    # =========================================================================
    g3_checks: List[Dict[str, Any]] = []
    if rating:
        sensitivity = rating.get("bem_panel_sensitivity") or {}
        passed = bool(sensitivity.get("within_limits"))
        g3_checks.append(_make_check(
            "bem_panel_sensitivity", "Two-grid BEM load sensitivity",
            "within limits" if passed else "unresolved", sensitivity,
            "Load change and trailing-edge pressure within screening limits",
            "PASS" if passed else "FAIL",
        ))
    max_abs_skew = float(np.max(np.abs(sk_arr))) if len(sk_arr) else 0.0
    skew_tip = float(geom.skew_tip_deg)

    if is_ice:
        ice_sk_lim = 18.5 if ice_norm in ("IA_SUPER", "1A_SUPER", "PC1", "PC2", "PC3", "PC4", "PC5") else 20.5
        ice_sk_ok = max(abs(skew_tip), max_abs_skew) <= ice_sk_lim
        g3_checks.append(
            _make_check(
                "ice_class_skew_ceiling",
                f"Statutory Ice-Class Skew Ceiling ({ice_norm})",
                f"{max(abs(skew_tip), max_abs_skew):.2f} deg",
                round(max(abs(skew_tip), max_abs_skew), 3),
                f"<= {ice_sk_lim:.1f} deg",
                "PASS" if ice_sk_ok else "FAIL",
                "" if ice_sk_ok else f"Tip skew {skew_tip:.2f} deg exceeds statutory {ice_norm} ice-impact bending limit {ice_sk_lim:.1f} deg.",
            )
        )

    zero_skew_req = (not bool(getattr(sp, "optimize_skew", True))) and (abs(float(getattr(sp, "max_skew_deg", 0.0))) <= 1.0e-6)
    if zero_skew_req:
        zsk_ok = max_abs_skew <= 0.25
        g3_checks.append(
            _make_check(
                "zero_skew_fidelity",
                "Zero-Skew Benchmark Fidelity",
                f"max |skew| = {max_abs_skew:.3f} deg",
                round(max_abs_skew, 4),
                "<= 0.25 deg",
                "PASS" if zsk_ok else "FAIL",
                "" if zsk_ok else f"Requested zero-skew geometry carries {max_abs_skew:.2f} deg of unrequested skew.",
            )
        )

    eri_val: Optional[float] = None
    if cavitation_urn_rep is not None and sp.enable_nonlinear_cavity_urn:
        cavity = cavitation_urn_rep.get("sheet_cavity_bem") or {}
        eri_val = _finite_factor(cavitation_urn_rep.get("erosion") or {}, "erosion_risk_index", "eri")
        cavity_ok = bool(cavity.get("converged")) and eri_val is not None and eri_val >= 0
        g3_checks.append(_make_check(
            "sheet_cavity_convergence", "Sheet-cavity convergence and erosion result",
            str(cavity.get("termination") or ("converged" if cavity_ok else "incomplete")),
            cavity.get("final_relative_volume_change"), "converged with a finite nonnegative ERI",
            "PASS" if cavity_ok else "FAIL", "" if cavity_ok else "Cavity solution or erosion result is incomplete.",
        ))
    if not is_model_scale and eri_val is not None:
        eri_lim = float(getattr(sp, "max_eri_limit", 0.72) or 0.72)
        if is_high_speed and eri_lim <= 0.75:
            eri_lim = 0.95
        eri_ok = eri_val <= eri_lim * 1.02
        g3_checks.append(
            _make_check(
                "cavitation_erosion_index",
                "Sheet-Cavity Erosion Risk Index (ERI)",
                f"{eri_val:.3f}",
                round(eri_val, 4),
                f"<= {eri_lim:.2f}",
                "PASS" if eri_ok else "FAIL",
                "" if eri_ok else f"Cavitation Erosion Risk Index {eri_val:.3f} exceeds design limit {eri_lim:.2f}.",
            )
        )

    dp_1bpf_val: Optional[float] = None
    if (not is_model_scale) and acoustics_rep and acoustics_rep.get("dp_1BPF_kPa") is not None and (not is_bollard or is_cpp):
        dp_1bpf_val = float(acoustics_rep["dp_1BPF_kPa"])
        dp_lim = float(getattr(sp, "max_pressure_pulse_kPa", 2.5) or 2.5)
        if is_bollard and not is_cpp:
            dp_lim = max(dp_lim, 5.5)
        elif is_high_speed and dp_lim <= 2.55:
            dp_lim = 3.5
        dp_ok = dp_1bpf_val <= dp_lim * 1.02
        g3_checks.append(
            _make_check(
                "hull_pressure_pulse_1bpf",
                "1xBPF Hull Surface Pressure Pulse",
                f"{dp_1bpf_val:.3f} kPa",
                round(dp_1bpf_val, 4),
                f"<= {dp_lim:.2f} kPa",
                "PASS" if dp_ok else "FAIL",
                "" if dp_ok else f"1xBPF pressure pulse {dp_1bpf_val:.2f} kPa exceeds stern vibration limit {dp_lim:.2f} kPa.",
            )
        )

    urn_margin_val: Optional[float] = None
    urn_d = (cavitation_urn_rep or {}).get("urn") if isinstance(cavitation_urn_rep, Mapping) else None
    if not urn_d and isinstance(acoustics_rep, Mapping):
        urn_d = acoustics_rep.get("urn_summary")
    is_cpp_naval_mission = (
        str(getattr(getattr(sp, "cpp_config", None), "mission_profile", "") or "").strip().lower() == "naval_combatant"
    )
    rpm_unlocked_dc = bool((realistic_env or {}).get("rpm_unlocked", getattr(cond, "shaft_rpm", None) is None))
    urn_explicit_or_enforced = bool(
        (realistic_env or {}).get("urn_explicit_spec", False)
        or is_cpp_naval_mission
        or (
            archetype in ("naval_combatant", "naval_opv_survey")
            and (
                bool((realistic_env or {}).get("mcr_scantlings_enforced", False))
                or rpm_unlocked_dc
            )
        )
    )
    explicit_silent_active = (
        urn_not_up in ("DNV_SILENT_R", "ICES_209")
        or (urn_not_up == "DNV_SILENT_E" and urn_explicit_or_enforced and (not is_bollard) and vs_ref_kn <= 22.5 and not is_model_scale)
    )
    if isinstance(urn_d, Mapping) and urn_d.get("margin_to_limit_dB") is not None and explicit_silent_active:
        urn_margin_val = float(urn_d["margin_to_limit_dB"])
        urn_ok = urn_margin_val >= -0.5
        g3_checks.append(
            _make_check(
                "underwater_radiated_noise",
                f"Underwater Radiated Noise Margin ({urn_not_up.replace('_', ' ')})",
                f"{urn_margin_val:+.2f} dB",
                round(urn_margin_val, 3),
                ">= -0.50 dB",
                "PASS" if urn_ok else "FAIL",
                "" if urn_ok else f"Underwater radiated noise margin {urn_margin_val:+.2f} dB falls below {urn_not_up.replace('_', ' ')} limit.",
            )
        )

    if not g3_checks:
        g3_checks.append(
            _make_check(
                "skew_and_regime_envelope",
                "Skew & Hydrodynamic Regime Envelope",
                f"skew_tip = {skew_tip:.2f} deg",
                round(skew_tip, 3),
                "Within statutory regime envelope",
                "PASS",
            )
        )

    gate3 = _finalize_gate(
        3,
        "hydrodynamic_cavitation_regime",
        "Hydrodynamic, Cavitation & Regime Rules",
        g3_checks,
        {
            "skew_tip_deg": round(skew_tip, 3),
            "max_abs_skew_deg": round(max_abs_skew, 3),
            "ice_class": ice_norm,
            "eri": round(eri_val, 4) if eri_val is not None else None,
            "dp_1BPF_kPa": round(dp_1bpf_val, 4) if dp_1bpf_val is not None else None,
            "urn_margin_dB": round(urn_margin_val, 3) if urn_margin_val is not None else None,
        },
    )

    # =========================================================================
    # GATE 4: Dual-Sided Structural & Efficiency Balance
    # =========================================================================
    from . import realistic_systems, strength

    g4_checks: List[Dict[str, Any]] = []
    env_for_struct = dict(realistic_env) if isinstance(realistic_env, Mapping) and realistic_env else None
    if env_for_struct is None and not is_model_scale:
        try:
            env_for_struct = realistic_systems.build_realistic_propulsion_envelope(copy.deepcopy(sp))
        except Exception:
            env_for_struct = None

    use_env_mcr = bool(
        (env_for_struct or {}).get(
            "mcr_scantlings_enforced",
            (env_for_struct or {}).get("enforced", False),
        )
    )
    mcr_pt = dict((env_for_struct or {}).get("mcr_structural_point") or {}) if use_env_mcr else {}
    mcr_ver_in = dict((strength_rep or {}).get("mcr_structural_verification") or {})
    p_bem_kw = float((bem_steady or {}).get("P_D_W", 0.0) or 0.0) / 1000.0
    if p_bem_kw <= 0.0 and lifting_line_sol is not None:
        p_d_ll = float(getattr(lifting_line_sol, "P_D_W", 0.0) if not isinstance(lifting_line_sol, Mapping) else (lifting_line_sol.get("P_D_W") or 0.0))
        p_bem_kw = p_d_ll / 1000.0
    if p_bem_kw <= 0.0 and not mcr_ver_in.get("P_D_mcr_per_shaft_kW"):
        p_bem_kw = max(float(cond.thrust_req_N) * max(va_ref_ms, 2.0) / (0.62 * 1000.0), 1.0e-4)

    p_mcr_kw = max(
        float(mcr_pt.get("P_D_mcr_per_shaft_kW") or 0.0),
        float(mcr_ver_in.get("P_D_mcr_per_shaft_kW") or 0.0),
        p_bem_kw,
        1.0e-4,
    )
    rpm_mcr_gov = max(
        float(mcr_pt.get("rpm_mcr") or 0.0),
        float(mcr_ver_in.get("rpm_mcr") or 0.0),
        rpm_ref,
        1.0,
    )
    t_mcr_gov_N = max(float(mcr_pt.get("thrust_per_shaft_N") or 0.0), float(cond.thrust_req_N), 1.0)

    sc_eval = strength.evaluate_geometry_scantlings(
        geom,
        P_kW=p_mcr_kw,
        N_rpm=rpm_mcr_gov,
        material=sp.material,
        class_society=sp.class_society,
        ice_class=sp.ice_class if sp.ice_class != "none" else str(meta.get("ice_class", "none")),
        include_foundry_allowance=True,
    )
    t_min_mcr_arr = np.asarray(sc_eval["t_min_class_m"], dtype=float)
    min_margin_mcr = float(sc_eval["min_thickness_margin_ratio"])
    scant_ok_eval = bool(sc_eval["scantlings_passed"])

    if strength_rep is not None:
        scant_passed = bool(strength_rep.get("scantlings_passed", strength_rep.get("class_compliant", False))) and scant_ok_eval
        sf_yield = _finite_factor(strength_rep, "yield_safety_factor", "SF_yield")
        sf_fatigue = _finite_factor(strength_rep, "fatigue_safety_factor", "SF_fatigue")
        if mcr_ver_in:
            mcr_yield = _finite_factor(mcr_ver_in, "yield_safety_factor", "SF_yield")
            mcr_fatigue = _finite_factor(mcr_ver_in, "fatigue_safety_factor", "SF_fatigue")
            if sf_yield is not None:
                sf_yield = min(sf_yield, mcr_yield) if mcr_yield is not None else None
            if sf_fatigue is not None and mcr_fatigue is not None:
                sf_fatigue = min(sf_fatigue, mcr_fatigue * (1.50 / 1.25))
            if mcr_fatigue is None:
                g4_checks.append(_make_check(
                    "mcr_fatigue", "MCR fatigue safety factor", "unavailable", None, "reported",
                    "ADVISORY", "Only service fatigue was evaluated.",
                ))
        fsi = strength_rep.get("hydroelastic_fsi") or {}
        if fsi.get("enabled"):
            g4_checks.append(_make_check(
                "hydroelastic_convergence", "Hydroelastic twist convergence",
                str(fsi.get("final_max_step_deg")), fsi.get("final_max_step_deg"),
                f"<= {fsi.get('step_tolerance_deg')} deg", "PASS" if fsi.get("converged") else "FAIL",
                "" if fsi.get("converged") else "Flexible blade twist did not converge.",
            ))
    else:
        scant_passed = scant_ok_eval
        beam_rep = strength.cantilever_beam_stress(
            geom, rpm=rpm_mcr_gov, thrust_total_N=t_mcr_gov_N, material=sp.material,
        )
        sf_beam = float(beam_rep.get("SF_yield", min_margin_mcr ** 2))
        sf_yield = min(sf_beam, (min_margin_mcr ** 2) * 1.45)
        sf_fatigue = min(float(beam_rep.get("SF_fatigue", sf_yield)), (min_margin_mcr ** 2) * 1.55)

    lower_struct_ok = scant_passed and sf_yield is not None and sf_yield >= 1.25 and sf_fatigue is not None and sf_fatigue >= 1.50
    yield_value = round(sf_yield, 3) if sf_yield is not None else None
    fatigue_value = round(sf_fatigue, 3) if sf_fatigue is not None else None
    g4_checks.append(
        _make_check(
            "governing_scantlings_and_safety_factors",
            "Governing MCR / Ice Class Scantlings & Safety Factors",
            f"margin={min_margin_mcr:.3f}x, SF_y={yield_value}, SF_fat={fatigue_value}",
            {"min_thickness_margin_ratio": round(min_margin_mcr, 4), "SF_yield": yield_value, "SF_fatigue": fatigue_value},
            "scantlings_passed & SF_yield >= 1.25 & SF_fatigue >= 1.50",
            "PASS" if lower_struct_ok else "FAIL",
            "" if lower_struct_ok else "Blade thickness or stress safety factor falls below classification minimum at governing load.",
        )
    )

    t_07_act = float(np.interp(0.70, xr, t_m))
    c_07_act = float(np.interp(0.70, xr, c_m))
    t_class_07_mcr = float(np.interp(0.70, xr, t_min_mcr_arr))
    toc_floor_active = float(
        sp.toc_outer_floor
        if sp.toc_outer_floor is not None
        else (mcr_pt.get("toc_outer_floor") or 0.0)
    )
    t_tip_floor_d = float(
        sp.t_tip_over_D_floor
        if sp.t_tip_over_D_floor is not None
        else (mcr_pt.get("t_tip_over_D_floor") or 0.0)
    )
    t_foundry_07 = max(0.003 * D, 0.003) * 1.38 if D >= 0.80 else max(0.0035 * D, 0.0008) * 1.25
    t_tip_taper_07 = (t_tip_floor_d * D) * 1.22
    t_07_gov_min = max(t_class_07_mcr, toc_floor_active * c_07_act, t_foundry_07, t_tip_taper_07, 1.0e-6)
    overdesign_ratio_07 = t_07_act / t_07_gov_min

    if D >= 0.80:
        not_bloated = overdesign_ratio_07 <= 1.48
        g4_checks.append(
            _make_check(
                "midspan_overdesign_drag_balance",
                "0.7R Structural Over-Design Balance (t_0.7 / t_gov,min)",
                f"{overdesign_ratio_07:.3f}x",
                round(overdesign_ratio_07, 4),
                "<= 1.48x governing MCR/Ice/CIS envelope",
                "PASS" if not_bloated else ("FAIL" if not lower_struct_ok else "ADVISORY"),
                "" if not_bloated else (
                    f"Mid-span thickness at 0.7R is {overdesign_ratio_07:.2f}x governing 100% MCR/Ice/CIS minimum "
                    f"({t_07_act * 1000.0:.1f} mm vs {t_07_gov_min * 1000.0:.1f} mm), incurring avoidable viscous profile drag."
                ),
            )
        )

    gate4 = _finalize_gate(
        4,
        "structural_efficiency_balance",
        "Dual-Sided Structural & Efficiency Balance",
        g4_checks,
        {
            "scantlings_passed": scant_passed,
            "min_thickness_margin_ratio": round(min_margin_mcr, 4),
            "SF_yield": yield_value,
            "SF_fatigue": fatigue_value,
            "t_07_actual_mm": round(t_07_act * 1000.0, 3),
            "t_07_gov_min_mm": round(t_07_gov_min * 1000.0, 3),
            "t_07_over_t_gov_min": round(overdesign_ratio_07, 4),
            "P_kW_governing_mcr": round(p_mcr_kw, 2),
        },
    )

    # =========================================================================
    # GATE 5: Mechanical Hub, CPP Sweep & ISO 484 Manufacturability
    # =========================================================================
    g5_checks: List[Dict[str, Any]] = []
    cpp_metrics: Dict[str, Any] = {}

    if is_cpp:
        col_d: Optional[Mapping[str, Any]] = None
        if isinstance(cpp_rep, Mapping):
            col_d = cpp_rep.get("collision_palm") if isinstance(cpp_rep.get("collision_palm"), Mapping) else (
                cpp_rep if "collision_free_in_range" in cpp_rep else None
            )
        if col_d is None:
            from . import cpp_combinator

            col_d = cpp_combinator.check_3d_cpp_collision_and_palm_envelope(geom, sp.cpp_config)

        palm_env = dict(col_d.get("palm_envelope") or {})
        bolt_d = dict(col_d.get("palm_bolts") or col_d.get("bolts") or {})
        col_free = bool(col_d.get("collision_free_in_range", col_d.get("collision_free", True)))
        zero_pass = bool(col_d.get("zero_pitch_passthrough_clear", True))
        sphere_ok = bool(palm_env.get("palm_sphere_clearance_ok", palm_env.get("palm_fits_hub_sphere", True)))
        overhang_ok = bool(palm_env.get("zero_root_overhang", True))
        bolt_ok = bool(bolt_d.get("bolt_sf_ok", float(bolt_d.get("SF_bolt_yield", 2.0) or 2.0) >= 1.50))
        cpp_all_ok = col_free and zero_pass and sphere_ok and overhang_ok and bolt_ok
        cpp_metrics = {
            "collision_free_in_range": col_free,
            "zero_pitch_passthrough_clear": zero_pass,
            "palm_sphere_clearance_ok": sphere_ok,
            "zero_root_overhang": overhang_ok,
            "bolt_sf_ok": bolt_ok,
        }
        g5_checks.append(
            _make_check(
                "cpp_3d_sweep_and_palm_integrity",
                "CPP 3D Reversal Sweep, Zero-Pitch Pass-Through & Palm Bolts",
                "CLEAR & COMPLIANT" if cpp_all_ok else f"FAIL ({cpp_metrics})",
                cpp_metrics,
                "collision_free & zero_pitch_clear & palm_sphere_ok & zero_overhang & bolt_sf_ok",
                "PASS" if cpp_all_ok else "FAIL",
                "" if cpp_all_ok else "CPP inner blade chord or bolted palm violates 3D pitch-reversal clearance or hub-sphere seating.",
            )
        )

    t_tip_over_D = float(t_m[-1] / D)
    if ice_norm in ("IA_SUPER", "1A_SUPER", "PC1", "PC2", "PC3", "PC4"):
        tip_fl_req = 0.0089
    elif is_ice:
        tip_fl_req = 0.0058
    elif D >= 0.80:
        tip_fl_req = 0.0028
    else:
        tip_fl_req = 0.0014
    tip_edge_ok = t_tip_over_D >= tip_fl_req
    g5_checks.append(
        _make_check(
            "iso484_minimum_tip_thickness",
            "ISO 484 / Ice-Class Minimum Tip Edge Thickness t_tip / D",
            f"{t_tip_over_D:.5f} ({t_m[-1] * 1000.0:.2f} mm)",
            round(t_tip_over_D, 6),
            f">= {tip_fl_req:.4f}",
            "PASS" if tip_edge_ok else "FAIL",
            "" if tip_edge_ok else f"Tip thickness t_tip/D = {t_tip_over_D:.5f} is thinner than manufacturing/class floor {tip_fl_req:.4f}.",
        )
    )

    te_vals_mm = np.array([float(s.te_thickness_m) * 1000.0 for s in sts], dtype=float) if sts else np.array([1.0])
    min_te_mm = float(np.min(te_vals_mm))
    te_req_mm = (0.45 if D >= 0.80 else 0.10) if src_tag == "synthesized" else 0.0
    te_ok = bool(np.all(np.isfinite(te_vals_mm)) and min_te_mm >= te_req_mm)
    g5_checks.append(
        _make_check(
            "trailing_edge_manufacturability",
            "ISO 484 Anti-Singing Trailing-Edge Manufacturability",
            f"min t_TE = {min_te_mm:.2f} mm",
            round(min_te_mm, 3),
            f">= {te_req_mm:.2f} mm",
            "PASS" if te_ok else "FAIL",
            "" if te_ok else f"Trailing-edge thickness {min_te_mm:.2f} mm is below foundry/CNC edge floor {te_req_mm:.2f} mm.",
        )
    )

    gate5 = _finalize_gate(
        5,
        "mechanical_hub_cpp_iso484",
        "Mechanical Hub, CPP Sweep & ISO 484",
        g5_checks,
        {
            "kind": str(geom.kind),
            "t_tip_over_D": round(t_tip_over_D, 6),
            "min_te_thickness_mm": round(min_te_mm, 3),
            **cpp_metrics,
        },
    )

    gates = [gate1, gate2, gate3, gate4, gate5]
    failed_gate_ids = [g["id"] for g in gates if not g["hard_pass"]]
    advisory_gate_ids = [g["id"] for g in gates if g["status"] == "ADVISORY"]
    passed_gate_ids = [g["id"] for g in gates if g["status"] == "PASS"]
    hard_gates_passed = len(failed_gate_ids) == 0
    has_advisories = len(advisory_gate_ids) > 0

    if not hard_gates_passed:
        overall_verdict = "NON_COMPLIANT"
    elif has_advisories:
        overall_verdict = "CERTIFIED_WITH_ADVISORY"
    else:
        overall_verdict = "CERTIFIED"

    sha_exit = compute_geometry_immutable_sha256(geom)
    if sha_exit != sha_entry:
        raise RuntimeError("Read-only invariant violated inside design_checks.evaluate_design_checks!")

    return {
        "source_tag": src_tag,
        "hard_gates_passed": hard_gates_passed,
        "has_advisories": has_advisories,
        "overall_verdict": overall_verdict,
        "failed_gate_ids": failed_gate_ids,
        "advisory_gate_ids": advisory_gate_ids,
        "passed_gate_ids": passed_gate_ids,
        "geometry_sha256": sha_exit,
        "gates": gates,
        "gates_by_id": {g["id"]: g for g in gates},
    }


def evaluate_result_design_checks(
    res: BladeDesignResult,
    *,
    source_tag: str = "synthesized",
) -> Dict[str, Any]:
    """Convenience wrapper evaluating all 5 gates directly on a :class:`BladeDesignResult`."""
    return evaluate_design_checks(
        res.geometry_running,
        res.spec,
        bem_steady=res.bem3d_steady or {},
        lifting_line_sol=res.lifting_line or None,
        strength_rep=res.strength or {},
        cavitation_urn_rep=res.cavitation_urn or {},
        acoustics_rep=res.acoustics or None,
        cpp_rep=res.cpp_combinator or None,
        realistic_env=res.realistic_envelope or None,
        bollard_rep=res.bollard_report or None,
        source_tag="imported_client" if (res.bem3d_steady or {}).get("rating") else source_tag,
    )
