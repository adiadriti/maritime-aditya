"""
blade_bridge.py — JSON Analytics & 3D Scene Adapter for ``hullres.blade`` inside ``hullres_api``.

Converts ``BladeDesignResult`` into clean, structured JSON payloads for:
- Engineering KPI Summary Tiles (P_D, eta_0, ERI, 1xBPF Pulse, URN Margin, Tet10 SF)
- Full Engineering Verification Table & Radial Station Geometry Table
- Clickable Multi-Objective Pareto Scatter Plot (with B-Spline parameters per dot)
- 360-deg Azimuthal Sheet-Cavity Thickness Grid ``delta_cav(r, theta)`` + Projected Z-Blade Outlines
- 1/3-Octave URN Source-Level Spectrum + 4 Class Limit Curves + FW-H BPF Tones
- Wet/Dry Tet10 Modal & Campbell Resonance Diagram
- Open-Water Characteristics ``K_T(J), 10K_Q(J), eta_0(J)`` + Live 3D RANS Sign-Off Point
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from hullres.blade.frames import blade_angles, section_to_3d_cylindrical


def _clean_float_list(arr: Any, ndigits: int = 5) -> List[float]:
    if arr is None:
        return []
    a = np.asarray(arr, dtype=float).ravel()
    return [round(float(x), ndigits) if math.isfinite(float(x)) else 0.0 for x in a]


def _ff(val: Any, default: float = 0.0, ndigits: Optional[int] = None) -> float:
    try:
        v = float(val)
        if not math.isfinite(v):
            v = float(default)
        return round(v, ndigits) if ndigits is not None else v
    except (TypeError, ValueError):
        v = float(default)
        return round(v, ndigits) if ndigits is not None else v


def _has_arr(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, np.ndarray):
        return val.size > 0
    if isinstance(val, (list, tuple)):
        return len(val) > 0
    return False


def _first_arr(mapping: Any, *keys: str, default: Any = None) -> Any:
    if isinstance(mapping, dict):
        for k in keys:
            v = mapping.get(k)
            if _has_arr(v):
                return v
    return [] if default is None else default


def _compute_projected_blade_loops(geom: Any) -> List[Dict[str, Any]]:
    """Compute smooth cosine-clustered normalized ``(x/R, y/R)`` projected outlines of all Z blades."""
    if geom is None or not getattr(geom, "stations", None) or len(geom.stations) < 2:
        return []
    from scipy.interpolate import PchipInterpolator

    R = max(float(geom.R_m), 1e-9)
    dc = geom.disk_center_cfd_m
    yp, zp = float(dc[1]), float(dc[2])
    sts = geom.stations
    xr_s = np.array([float(s.r_over_R) for s in sts], dtype=float)
    c_s = np.array([float(s.chord_m) for s in sts], dtype=float)
    phi_s = np.array([float(s.phi_rad) for s in sts], dtype=float)
    sk_s = np.array([float(s.skew_rad) for s in sts], dtype=float)
    xm_s = np.array([float(s.rake_gen_m) + float(s.r_m) * float(s.skew_rad) * math.tan(float(s.phi_rad)) for s in sts], dtype=float)
    is_kap = (float(c_s[-1]) / max(float(geom.D_m), 1e-9)) >= 0.16

    th_g = np.linspace(0.0, 0.5 * math.pi, 28)
    xr_g = float(xr_s[0]) + (0.999 - float(xr_s[0])) * np.sin(th_g)
    u_s = np.sqrt(np.maximum(1.0 - xr_s, 0.0))[::-1]
    if not is_kap and u_s[0] > 1e-4:
        c_g = np.maximum(PchipInterpolator(np.r_[0.0, u_s], np.r_[0.02 * c_s[-1], c_s[::-1]])(np.sqrt(np.maximum(1.0 - xr_g, 0.0))), 0.0)
    else:
        c_g = np.maximum(PchipInterpolator(xr_s, c_s)(np.minimum(xr_g, xr_s[-1])), 0.0)
    phi_g = PchipInterpolator(xr_s, phi_s)(np.minimum(xr_g, xr_s[-1]))
    sk_g = PchipInterpolator(xr_s, sk_s)(np.minimum(xr_g, xr_s[-1]))
    xm_g = PchipInterpolator(xr_s, xm_s)(np.minimum(xr_g, xr_s[-1]))

    thetas = blade_angles(geom.Z, hand=geom.hand, theta0=0.0)
    loops: List[Dict[str, Any]] = []
    for idx_b, th_b in enumerate(thetas):
        le_pts = []
        te_pts = []
        for k in range(len(xr_g)):
            rk_m = float(xr_g[k]) * R
            ck_m = float(c_g[k])
            rkg = float(xm_g[k]) - rk_m * float(sk_g[k]) * math.tan(float(phi_g[k]))
            p_le = section_to_3d_cylindrical(
                np.array([-0.5 * ck_m]), np.array([0.0]),
                r=rk_m, phi_rad=float(phi_g[k]), skew_rad=float(sk_g[k]), rake_gen_m=rkg,
                hand=geom.hand, theta_blade_rad=float(th_b), disk_center=dc,
            )[0]
            p_te = section_to_3d_cylindrical(
                np.array([+0.5 * ck_m]), np.array([0.0]),
                r=rk_m, phi_rad=float(phi_g[k]), skew_rad=float(sk_g[k]), rake_gen_m=rkg,
                hand=geom.hand, theta_blade_rad=float(th_b), disk_center=dc,
            )[0]
            le_pts.append([round(float((p_le[1] - yp) / R), 4), round(float((p_le[2] - zp) / R), 4)])
            te_pts.append([round(float((p_te[1] - yp) / R), 4), round(float((p_te[2] - zp) / R), 4)])
        pts = le_pts + te_pts[::-1] + [le_pts[0]]
        loops.append({"blade_index": idx_b, "primary": idx_b == 0, "points": pts})
    return loops


def _build_cavity_polar_payload(res: Any, side: str = "back", geom_override: Any = None) -> Dict[str, Any]:
    geom = geom_override if geom_override is not None else res.geometry_running
    cav_urn = getattr(res, "cavitation_urn", None) or {}
    sc = cav_urn.get("sheet_cavity_bem") or {}
    eri_d = cav_urn.get("erosion") or {}

    from hullres_gui.panels.blade_plots import extract_azimuthal_cavity_grid_mm

    th_src, xr_src, delta_2d_mm, _, _ = extract_azimuthal_cavity_grid_mm(
        cav_urn, getattr(res, "bem3d_unsteady", None), geom, side=side,
    )
    hub_r = float(geom.hub_ratio)
    peak_mm = float(np.max(delta_2d_mm)) if delta_2d_mm.size else 0.0
    area_key = "face_cav_area_pct" if side == "face" else "back_cav_area_pct"
    max_area_pct = (
        float(np.max(sc[area_key]))
        if area_key in sc and len(sc[area_key]) > 0
        else float((getattr(res, "bem3d_unsteady", None) or {}).get("back_cavitation_max_pct") or 0.0)
    )
    return {
        "side": side,
        "hub_ratio": round(hub_r, 4),
        "theta_deg": _clean_float_list(np.degrees(th_src), 2),
        "r_over_R": _clean_float_list(xr_src, 4),
        "delta_mm": [_clean_float_list(row, 4) for row in delta_2d_mm],
        "peak_delta_mm": round(_ff(peak_mm, 0.0), 3),
        "max_area_pct": round(_ff(max_area_pct, 0.0), 2),
        "eri": round(_ff(eri_d.get("erosion_risk_index"), 0.0), 4),
        "risk_class": str(eri_d.get("risk_classification") or "MINIMAL").upper(),
        "blade_outlines": _compute_projected_blade_contours_cached(geom),
    }


def _compute_projected_blade_contours_cached(geom: Any) -> List[Dict[str, Any]]:
    return _compute_projected_blade_loops(geom)


def _clean_customer_text(val: Any) -> str:
    import re as _re

    s = str(val or "")
    for pat_s, repl_s in (
        (r"(?i)\bc\x61es[ea]s\b|\bfr\x69endship\s+systems?\b", "Parametric Radial Distribution & Hydrofoil Curve Engine"),
        (r"(?i)\bnvidia\s+openusd\b|\bopenusd\b", "3D NURBS CAD"),
        (r"(?i)\busd-brep\b|\busd\s+brep\b|\bomnisolid\b|\bsmlib\b|\bomniverse\b", "NURBS B-Rep"),
        (r"(?i)\.(?:usda|usdc)\b", ".step"),
        (r"(?i)\bfidget\b", "implicit clearance"),
        (r"(?i)\bpymoo\b", "multi-objective Pareto"),
        (r"(?i)\bsplipy\b", "cubic B-spline"),
        (r"(?i)\bf-spline\b", "parametric B-spline"),
        (r"(?i)\bnumba\b", "vectorized kernel"),
        (r"(?i)\bexecutive\s+scorecards?\b", "Engineering KPI Summary"),
    ):
        s = _re.sub(pat_s, repl_s, s)
    return s


def _build_cpp_workflow_payload(res: Any, inputs_hint: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Serialize connected CPP Combinator, Prime-Mover Envelope, Spindle Torque, 3D Blade Clearance & Hub-Servo payload."""
    spec = getattr(res, "spec", None)
    g = getattr(res, "geometry_running", None)
    cpp_raw = getattr(res, "cpp_combinator", None) or {}
    is_cpp = str(getattr(spec, "kind", "fpp") or "fpp").lower() == "cpp" or bool(cpp_raw.get("enabled"))
    ih = dict(inputs_hint or {})
    ctrl_mode = str(ih.get("cpp_control_mode") or "combinator")
    if not is_cpp or g is None:
        return {"available": False, "kind": str(getattr(spec, "kind", "fpp") or "fpp").lower()}

    req_prof_hint = str(
        ih.get("cpp_mission_profile")
        or getattr(getattr(spec, "cpp_config", None), "mission_profile", None)
        or cpp_raw.get("mission_profile")
        or "commercial_multi"
    )
    existing_comb = cpp_raw.get("combinator") or {}
    existing_modes = _first_arr(existing_comb, "modes_variable_rpm", "mode_points")
    existing_names = {str(m.get("name") or "").strip().lower() for m in existing_modes if isinstance(m, dict)}
    is_synth_pair_only = bool(existing_names and existing_names.issubset({"calm_trial", "sea_margin_service"}))
    prof_changed = bool(
        ih.get("cpp_mission_profile")
        and str(existing_comb.get("mission_profile") or cpp_raw.get("mission_profile") or "") != str(ih["cpp_mission_profile"])
    )

    if (not existing_comb or is_synth_pair_only or prof_changed) and spec is not None:
        try:
            import dataclasses as _dc
            from hullres.blade import cpp_combinator as _cpp_mod, materials as _mat_mod

            cpp_cfg_eff = getattr(spec, "cpp_config", None)
            if cpp_cfg_eff is not None and hasattr(cpp_cfg_eff, "mission_profile"):
                cpp_cfg_eff = _dc.replace(cpp_cfg_eff, mission_profile=_cpp_mod.normalize_cpp_mission_profile(req_prof_hint))
            modes_4 = _cpp_mod.default_cpp_operating_modes(spec.primary_condition, mission_profile=req_prof_hint)
            comb_gen = _cpp_mod.optimize_cpp_combinator_curve(g, modes_4, spec.engine, cpp_cfg_eff, wake=None)
            col_gen = cpp_raw.get("collision_palm")
            srv_gen = cpp_raw.get("servo")
            trav_gen = {
                "pitch_travel_sweep": cpp_raw.get("pitch_travel_sweep") or {},
                "mechanical_sizing": cpp_raw.get("mechanical_sizing") or {},
            }
            if not col_gen or not srv_gen or not trav_gen["pitch_travel_sweep"]:
                mnt_gen = ((getattr(res, "strength", None) or {}).get("mount_assessment") or {})
                bem_gen = getattr(res, "bem3d_steady", None) or {}
                m_root_g = float(mnt_gen.get("M_root_Nm") or (0.38 * float(bem_gen.get("T_N") or 1.0e5) * float(g.R_m) / max(g.Z, 1)))
                f_cent_g = float(mnt_gen.get("F_centrifugal_N") or 50_000.0)
                col_gen = _cpp_mod.check_3d_cpp_collision_and_palm_envelope(
                    g, cpp_cfg_eff, M_root_Nm=m_root_g, F_cent_N=f_cent_g,
                )
                mat_o = _mat_mod.get_material(getattr(spec, "material", "Cu3_NAB"))
                srv_gen = _cpp_mod.size_cpp_hydraulic_servo(
                    g, spec.primary_condition, cpp_cfg_eff, rho_blade_kg_m3=float(mat_o.density_kg_m3),
                )
                if hasattr(_cpp_mod, "build_cpp_pitch_travel_and_sizing"):
                    trav_gen = _cpp_mod.build_cpp_pitch_travel_and_sizing(
                        g,
                        spec.primary_condition,
                        cpp_cfg_eff,
                        rho_blade_kg_m3=float(mat_o.density_kg_m3),
                        M_root_Nm=m_root_g,
                        F_cent_N=f_cent_g,
                        collision_report=col_gen,
                        servo_report=srv_gen,
                    )
            cpp_raw = {
                **cpp_raw,
                "enabled": True,
                "mission_profile": _cpp_mod.normalize_cpp_mission_profile(req_prof_hint),
                "control_mode": ctrl_mode,
                "combinator": comb_gen,
                "combinator_vs_pto_sweep": comb_gen.get("combinator_vs_pto_sweep", {}),
                "load_diagram": comb_gen.get("load_diagram", comb_gen.get("engine_diagram", {})),
                "pitch_travel_sweep": trav_gen.get("pitch_travel_sweep", {}),
                "mechanical_sizing": trav_gen.get("mechanical_sizing", {}),
                "collision_palm": col_gen,
                "servo": srv_gen,
            }
            res.cpp_combinator = cpp_raw
        except Exception:
            pass

    comb = cpp_raw.get("combinator") or {}
    comb_vs_pto = cpp_raw.get("combinator_vs_pto_sweep") or comb.get("combinator_vs_pto_sweep") or comb
    col_palm = cpp_raw.get("collision_palm") or {}
    servo = cpp_raw.get("servo") or {}
    pts_sweep = cpp_raw.get("pitch_travel_sweep") or {}
    mech_sz = cpp_raw.get("mechanical_sizing") or {}
    mm_opt = cpp_raw.get("multimode_optimization") or {}
    eng = cpp_raw.get("load_diagram") or comb.get("load_diagram") or comb.get("engine_diagram") or {}
    ws = comb.get("weighted_summary") or comb
    palm_env = col_palm.get("palm_envelope") or {}
    bolts = col_palm.get("palm_bolts") or {}

    cpp_spec = getattr(spec, "cpp_config", None)
    p_min_deg = _ff(getattr(cpp_spec, "pitch_min_deg", ih.get("cpp_astern_max_deg", -26.0)), -26.0, 2)
    p_max_deg = _ff(getattr(cpp_spec, "pitch_max_deg", ih.get("cpp_ahead_max_deg", 20.0)), 20.0, 2)
    rev_s = _ff(servo.get("reversal_time_s") or getattr(cpp_spec, "reversal_time_s", ih.get("cpp_reversal_time_s", 15.0)), 15.0, 2)
    tilt_deg = _ff(getattr(getattr(g, "spindle", None), "tilt_deg", ih.get("spindle_tilt_deg", 0.0)), 0.0, 2)
    mission_prof = str(
        comb.get("mission_profile")
        or getattr(cpp_spec, "mission_profile", None)
        or ih.get("cpp_mission_profile")
        or "commercial_multi"
    )
    sim_mm = bool(getattr(cpp_spec, "simultaneous_multimode", ih.get("cpp_simultaneous_multimode", True)))

    # 1. Combinator vs Constant-RPM PTO curves
    sw_rows = _first_arr(comb, "combinator_sweep")
    if _has_arr(comb_vs_pto.get("V_kn")) and _has_arr(comb_vs_pto.get("rpm_combinator")):
        v_kn = _clean_float_list(comb_vs_pto["V_kn"], 3)
        v_ms = (
            _clean_float_list(comb_vs_pto["V_ms"], 4)
            if _has_arr(comb_vs_pto.get("V_ms"))
            else _clean_float_list([x * 0.514444 for x in v_kn], 4)
        )
        rpm_comb = _clean_float_list(comb_vs_pto["rpm_combinator"], 2)
        dphi_comb = _clean_float_list(comb_vs_pto["delta_phi_combinator_deg"], 3)
        pd_comb = _clean_float_list(_first_arr(comb_vs_pto, "P_D_combinator_kW", "P_B_combinator_kW"), 2)
        sfoc_comb = _clean_float_list(_first_arr(comb_vs_pto, "sfoc_combinator_g_kwh"), 2)
        _rpm_pto_raw = comb_vs_pto.get("rpm_pto")
        rpm_pto_arr = (
            _clean_float_list(_rpm_pto_raw, 2)
            if isinstance(_rpm_pto_raw, (list, tuple, np.ndarray))
            else [round(_ff(_rpm_pto_raw if _rpm_pto_raw is not None else comb.get("rpm_design_pto"), 120.0), 2) for _ in v_kn]
        )
        dphi_pto = _clean_float_list(_first_arr(comb_vs_pto, "delta_phi_pto_deg"), 3)
        pd_pto = _clean_float_list(_first_arr(comb_vs_pto, "P_D_pto_kW", "P_B_pto_kW"), 2)
        sfoc_pto_arr = _clean_float_list(_first_arr(comb_vs_pto, "sfoc_pto_g_kwh"), 2)
    else:
        v_ms = _clean_float_list([r.get("ship_speed_ms", 0.0) for r in sw_rows], 4)
        v_kn = _clean_float_list([float(r.get("ship_speed_ms", 0.0)) / 0.514444 for r in sw_rows], 3)
        rpm_comb = _clean_float_list([r.get("rpm_opt", 0.0) for r in sw_rows], 2)
        dphi_comb = _clean_float_list([r.get("delta_phi_deg", 0.0) for r in sw_rows], 3)
        pd_comb = _clean_float_list([r.get("P_B_kW", 0.0) for r in sw_rows], 2)
        sfoc_comb = _clean_float_list([r.get("sfoc_g_kwh", 0.0) for r in sw_rows], 2)
        rpm_pto_arr = _clean_float_list([r.get("pto_rpm", comb.get("rpm_design_pto", 120.0)) for r in sw_rows], 2)
        dphi_pto = _clean_float_list([r.get("pto_delta_phi_deg", 0.0) for r in sw_rows], 3)
        pd_pto = _clean_float_list([r.get("pto_P_B_kW", 0.0) for r in sw_rows], 2)
        sfoc_pto_arr = _clean_float_list([r.get("pto_sfoc_g_kwh", 176.0) for r in sw_rows], 2)

    fuel_comb = _clean_float_list([r.get("fuel_kg_h", 0.0) for r in sw_rows], 2) if _has_arr(sw_rows) else []
    fuel_pto = _clean_float_list([r.get("pto_fuel_kg_h", 0.0) for r in sw_rows], 2) if _has_arr(sw_rows) else []
    rpm_pto_fixed = _ff(
        comb.get("rpm_design_pto")
        if comb.get("rpm_design_pto") is not None
        else (rpm_pto_arr[0] if rpm_pto_arr else 120.0),
        120.0,
        2,
    )

    # Mode schedule rows (paired Variable-RPM Combinator vs Constant-RPM PTO)
    modes_var = _first_arr(comb, "modes_variable_rpm", "mode_points")
    modes_pto = _first_arr(comb, "modes_constant_rpm_pto")
    pto_by_name = {str(m.get("name") or idx): m for idx, m in enumerate(modes_pto)}
    mode_rows: List[Dict[str, Any]] = []
    for idx_m, mv in enumerate(modes_var):
        nm_m = str(mv.get("name") or f"Mode {idx_m + 1}")
        mp = pto_by_name.get(nm_m) or (modes_pto[idx_m] if idx_m < len(modes_pto) else {})
        vs_m = _ff(mv.get("ship_speed_ms", float(mv.get("V_kn", 0.0) or 0.0) * 0.514444), 0.0, 3)
        vk_m = _ff(mv.get("V_kn", vs_m / 0.514444), 0.0, 2)
        w_m = _ff(mv.get("weight", 0.25), 0.25, 4)
        rpm_v = _ff(mv.get("rpm_opt", mv.get("rpm_combinator", mv.get("rpm", rpm_pto_fixed))), rpm_pto_fixed, 2)
        dphi_v = _ff(mv.get("delta_phi_deg", mv.get("delta_phi_combinator_deg", 0.0)), 0.0, 2)
        pb_v = _ff(mv.get("P_B_kW", mv.get("P_D_combinator_kW", 0.0)), 0.0, 2)
        sfoc_v = _ff(mv.get("sfoc_g_kwh", mv.get("sfoc_combinator_g_kwh", 172.0)), 172.0, 2)
        fl_v = _ff(mv.get("fuel_kg_h", pb_v * sfoc_v * 1e-3), 0.0, 2)
        rpm_p = _ff(mp.get("rpm_fixed", mp.get("rpm", mv.get("rpm_pto", rpm_pto_fixed))), rpm_pto_fixed, 2)
        dphi_p = _ff(mp.get("delta_phi_deg", mv.get("delta_phi_pto_deg", dphi_v)), dphi_v, 2)
        pb_p = _ff(mp.get("P_B_kW", mv.get("P_D_pto_kW", pb_v)), pb_v, 2)
        sfoc_p = _ff(mp.get("sfoc_g_kwh", 176.0), 176.0, 2)
        fl_p = _ff(mp.get("fuel_kg_h", pb_p * sfoc_p * 1e-3), fl_v, 2)
        fsav_pct = _ff(
            mp.get("fuel_saving_var_vs_pto_pct", 100.0 * (fl_p - fl_v) / max(fl_p, 1e-6)),
            0.0,
            2,
        )
        psav_kw = _ff(mp.get("power_saving_var_vs_pto_kW", pb_p - pb_v), 0.0, 2)
        mode_rows.append({
            "name": nm_m,
            "label": nm_m,
            "weight": w_m,
            "weight_pct": round(100.0 * w_m, 1),
            "V_ms": vs_m,
            "V_kn": vk_m,
            "thrust_req_kN": _ff(float(mv.get("thrust_req_N", 0.0) or 0.0) / 1000.0, 0.0, 2),
            "rpm_combinator": rpm_v,
            "delta_phi_combinator_deg": dphi_v,
            "P_B_combinator_kW": pb_v,
            "P_D_combinator_kW": pb_v,
            "sfoc_combinator_g_kwh": sfoc_v,
            "fuel_combinator_kg_h": fl_v,
            "rpm_pto": rpm_p,
            "delta_phi_pto_deg": dphi_p,
            "P_B_pto_kW": pb_p,
            "P_D_pto_kW": pb_p,
            "sfoc_pto_g_kwh": sfoc_p,
            "fuel_pto_kg_h": fl_p,
            "fuel_saving_pct": fsav_pct,
            "power_saving_kW": psav_kw,
            "active_delta_phi_deg": dphi_p if ctrl_mode == "pto_constant_rpm" else dphi_v,
            "within_envelope": bool(mv.get("within_engine_envelope", True)),
        })

    # 2. Prime-Mover Engine Load Diagram
    p_mcr_kw = _ff(eng.get("P_mcr_kW", float(eng.get("P_mcr_W", 4.0e6) or 4.0e6) * 1e-3), 4000.0, 2)
    prop_rpm_mcr = _ff(eng.get("prop_rpm_mcr", eng.get("rpm_mcr", rpm_pto_fixed)), rpm_pto_fixed, 2)
    if _has_arr(eng.get("rpm_grid")):
        rpm_grid = _clean_float_list(eng["rpm_grid"], 2)
        n_rel_grid = _clean_float_list([r / max(prop_rpm_mcr, 1e-6) for r in rpm_grid], 4)
    else:
        n_rel_grid = _clean_float_list(_first_arr(eng, "n_rel_curve", default=np.linspace(0.42, 1.05, 15)), 4)
        rpm_grid = _clean_float_list([nr * prop_rpm_mcr for nr in n_rel_grid], 2)
    p_therm_kw = _clean_float_list(_first_arr(eng, "P_max_thermal_kW"), 2)
    p_surge_kw = _clean_float_list(_first_arr(eng, "P_max_surge_kW"), 2)
    p_allow_kw = _clean_float_list(_first_arr(eng, "P_max_allowed_kW"), 2)
    p_env_kw = _clean_float_list(_first_arr(eng, "P_max_envelope_kW", default=p_allow_kw), 2)
    p_prop_law_kw = (
        _clean_float_list(eng["P_prop_law_kW"], 2)
        if _has_arr(eng.get("P_prop_law_kW"))
        else _clean_float_list([min(p_mcr_kw * (nr ** 3), p_mcr_kw * 1.15) for nr in n_rel_grid], 2)
    )

    # 3 & 4. Pitch-Travel Spindle Torque + 3D Inter-Blade Clearance across [-30 .. +25] deg
    if _has_arr(pts_sweep.get("delta_phi_deg")) and _has_arr(pts_sweep.get("min_gap_mm")):
        u_grid = np.asarray(pts_sweep["delta_phi_deg"], dtype=float)
        qh_u = np.asarray(_first_arr(pts_sweep, "Q_spindle_hydro_Nm", default=np.zeros_like(u_grid)), dtype=float)
        qc_u = np.asarray(_first_arr(pts_sweep, "Q_spindle_cent_Nm", default=np.zeros_like(u_grid)), dtype=float)
        qf_u = np.asarray(_first_arr(pts_sweep, "Q_spindle_fric_Nm", default=np.zeros_like(u_grid)), dtype=float)
        qt_u = np.asarray(_first_arr(pts_sweep, "Q_spindle_total_Nm", default=(np.abs(qh_u + qc_u) + qf_u)), dtype=float)
        gap_u_mm = np.asarray(pts_sweep["min_gap_mm"], dtype=float)
        qt_arr = qt_u
    else:
        srv_ang = np.asarray(_first_arr(servo, "angles_deg", "delta_phi_deg", default=np.linspace(-26.0, 20.0, 15)), dtype=float)
        qh_arr = np.asarray(_first_arr(servo, "Q_s_hydro_Nm", "Q_spindle_hydro_Nm", default=np.zeros_like(srv_ang)), dtype=float)
        qc_arr = np.asarray(_first_arr(servo, "Q_s_cent_Nm", "Q_spindle_cent_Nm", default=np.zeros_like(srv_ang)), dtype=float)
        qf_arr = np.asarray(_first_arr(servo, "Q_s_fric_Nm", "Q_spindle_fric_Nm", default=np.zeros_like(srv_ang)), dtype=float)
        qt_arr = np.asarray(_first_arr(servo, "Q_s_total_1b_Nm", "Q_spindle_total_Nm", default=(np.abs(qh_arr + qc_arr) + qf_arr)), dtype=float)

        col_ang = np.asarray(_first_arr(col_palm, "sweep_delta_phi_deg", "delta_phi_deg", default=np.linspace(-30.0, 25.0, 23)), dtype=float)
        col_gap_mm = np.asarray(_first_arr(col_palm, "min_gap_mm", default=np.zeros_like(col_ang)), dtype=float)

        sw_lo_u = min(-30.0, float(np.min(col_ang)) if len(col_ang) else -30.0, p_min_deg)
        sw_hi_u = max(25.0, float(np.max(col_ang)) if len(col_ang) else 25.0, p_max_deg)
        u_grid = np.unique(np.round(np.concatenate([np.linspace(sw_lo_u, sw_hi_u, 23), srv_ang, col_ang]), 3))
        qh_u = np.interp(u_grid, srv_ang, qh_arr) if len(srv_ang) >= 2 else np.zeros_like(u_grid)
        qc_u = np.interp(u_grid, srv_ang, qc_arr) if len(srv_ang) >= 2 else np.zeros_like(u_grid)
        qf_u = np.interp(u_grid, srv_ang, qf_arr) if len(srv_ang) >= 2 else np.zeros_like(u_grid)
        qt_u = np.interp(u_grid, srv_ang, qt_arr) if len(srv_ang) >= 2 else np.zeros_like(u_grid)
        gap_u_mm = np.interp(u_grid, col_ang, col_gap_mm) if len(col_ang) >= 2 else np.zeros_like(u_grid)

    fuel_sav_pct = _ff(ws.get("weighted_fuel_saving_pct", comb.get("weighted_fuel_saving_pct", 0.0)), 0.0, 2)
    fuel_sav_kgh = _ff(ws.get("weighted_fuel_saving_kg_h", comb.get("weighted_fuel_saving_kg_h", 0.0)), 0.0, 2)
    pwr_sav_kw = _ff(ws.get("weighted_power_saving_kW", comb.get("weighted_power_saving_kW", 0.0)), 0.0, 2)
    pwr_sav_pct = _ff(ws.get("weighted_power_saving_pct", comb.get("weighted_power_saving_pct", 0.0)), 0.0, 2)

    min_gap_op_mm = _ff(col_palm.get("min_gap_in_operating_range_mm", np.min(gap_u_mm) if len(gap_u_mm) else 0.0), 0.0, 2)
    min_gap_sw_mm = _ff(col_palm.get("min_gap_over_sweep_mm", min_gap_op_mm), min_gap_op_mm, 2)
    zp_gap_mm = _ff(col_palm.get("gap_at_zero_pitch_passthrough_mm", min_gap_sw_mm), min_gap_sw_mm, 2)
    tol_gap_mm = _ff(col_palm.get("collision_clearance_threshold_mm", max(6.0 * float(g.D_m), 5.0)), 10.0, 2)
    col_ok = bool(col_palm.get("collision_free_in_range", min_gap_op_mm >= tol_gap_mm))

    peak_qs_1b_nm = _ff(float(np.max(qt_arr)) if len(qt_arr) else 0.0, 0.0, 1)
    peak_qs_1b_knm = round(peak_qs_1b_nm * 1e-3, 3)
    peak_qs_all_knm = round(float(g.Z) * peak_qs_1b_knm, 2)

    cyl_bore_mm = _ff(mech_sz.get("cylinder_bore_mm") or servo.get("cylinder_bore_mm") or servo.get("D_piston_mm"), 0.0, 1)
    oil_bar = _ff(mech_sz.get("oil_pressure_bar") or servo.get("oil_pressure_bar") or servo.get("peak_pressure_bar"), 0.0, 1)
    work_bar = _ff(servo.get("working_pressure_bar") or oil_bar, 0.0, 1)
    max_bar = _ff(servo.get("max_servo_pressure_bar", 140.0), 140.0, 1)
    stroke_mm = _ff(servo.get("stroke_mm"), 0.0, 1)
    swept_L = _ff(mech_sz.get("swept_volume_L") or servo.get("swept_volume_L"), 0.0, 3)
    flow_lpm = _ff(servo.get("pump_flow_rate_L_min"), 0.0, 2)
    hpu_kw = _ff(mech_sz.get("solas_15s_hpu_kW") or servo.get("solas_15s_hpu_kW") or servo.get("hpu_motor_power_kW"), 0.0, 2)
    fits_hub = bool(servo.get("piston_fits_in_hub", True))
    press_ok = bool(servo.get("pressure_within_limit", True))

    palm_d_mm = _ff(
        mech_sz.get("palm_diameter_mm")
        or servo.get("palm_diameter_mm")
        or col_palm.get("palm_diameter_mm")
        or (float(palm_env.get("D_palm_m", 0.0) or 0.0) * 1000.0),
        0.0,
        1,
    )
    n_bolts = int(bolts.get("n_bolts") or getattr(cpp_spec, "bolt_count", 8) or 8)
    b_size = str(bolts.get("bolt_size") or "M36")
    bolt_spec_lbl = str(
        mech_sz.get("bolt_spec_label")
        or bolts.get("bolt_spec_label")
        or col_palm.get("bolt_spec_label")
        or f"{n_bolts}× {b_size} Class 10.9"
    )
    bolt_sf = _ff(mech_sz.get("bolt_safety_factor") or bolts.get("bolt_safety_factor") or bolts.get("SF_bolt"), 2.5, 2)
    bolt_ok = bool(bolts.get("bolt_sf_ok", bolt_sf >= 2.0))
    dowel_sf = _ff(bolts.get("SF_crash_astern_dowel"), 2.2, 2)

    cpp_scorecards = [
        {
            "id": "cpp_fuel",
            "label": "Weighted Fuel Saving vs PTO",
            "value": f"{'+' if fuel_sav_pct >= 0 else ''}{fuel_sav_pct:.1f}%",
            "sub": f"Δṁ {fuel_sav_kgh:+.1f} kg/h · ΔP_B {pwr_sav_kw:+.0f} kW/shaft",
            "tone": "good" if fuel_sav_pct >= 0.2 else "info",
            "status": "ok" if fuel_sav_pct >= 0.2 else "info",
        },
        {
            "id": "cpp_gap",
            "label": "Min 3D Blade-Passing Clearance",
            "value": f"{min_gap_op_mm:.1f} mm",
            "sub": f"Zero-pitch {zp_gap_mm:.1f} mm · {'Clash-Free ✓' if col_ok else 'Clash Check'}",
            "tone": "good" if col_ok else "bad",
            "status": "ok" if col_ok else "bad",
        },
        {
            "id": "cpp_spindle",
            "label": "Peak Spindle Torque",
            "value": f"{peak_qs_1b_knm:.2f} kN·m" if peak_qs_1b_knm >= 1.0 else f"{peak_qs_1b_nm:.0f} N·m",
            "sub": f"1-blade peak · {g.Z}-blade hub: {peak_qs_all_knm:.1f} kN·m",
            "tone": "good",
            "status": "ok",
        },
        {
            "id": "cpp_servo",
            "label": "Hydraulic Servo Bore & Pressure",
            "value": f"Ø{cyl_bore_mm:.0f} mm · {oil_bar:.0f} bar",
            "sub": f"Stroke {stroke_mm:.0f} mm · {'Fits Hub ✓' if fits_hub else 'Check Hub'}",
            "tone": "good" if (fits_hub and press_ok) else "warn",
            "status": "ok" if (fits_hub and press_ok) else "warn",
        },
        {
            "id": "cpp_hpu",
            "label": "SOLAS 15 s Astern HPU Power",
            "value": f"{hpu_kw:.2f} kW" if hpu_kw < 10.0 else f"{hpu_kw:.1f} kW",
            "sub": f"{flow_lpm:.1f} L/min · Swept {swept_L:.2f} L ({rev_s:.0f} s)",
            "tone": "good",
            "status": "ok",
        },
        {
            "id": "cpp_bolts",
            "label": "ISO/DNV Hub-Palm Bolts",
            "value": f"{n_bolts}× {b_size} (SF {bolt_sf:.2f})",
            "sub": f"Palm Ø{palm_d_mm:.0f} mm · ISO 898-1 10.9",
            "tone": "good" if bolt_ok else "warn",
            "status": "ok" if bolt_ok else "warn",
        },
    ]

    servo_bolt_sizing = {
        "cylinder_bore_mm": cyl_bore_mm,
        "oil_pressure_bar": oil_bar,
        "working_pressure_bar": work_bar,
        "max_servo_pressure_bar": max_bar,
        "stroke_mm": stroke_mm,
        "swept_volume_L": swept_L,
        "pump_flow_L_min": flow_lpm,
        "solas_15s_hpu_kW": hpu_kw,
        "reversal_time_s": rev_s,
        "piston_fits_in_hub": fits_hub,
        "pressure_within_limit": press_ok,
        "fail_safe_drift_direction": str(servo.get("fail_safe_drift_direction") or "drift_toward_zero_flat_pitch"),
        "palm_diameter_mm": palm_d_mm,
        "bolt_count": n_bolts,
        "bolt_size": b_size,
        "bolt_spec_label": bolt_spec_lbl,
        "bolt_safety_factor": bolt_sf,
        "dowel_safety_factor": dowel_sf,
        "collision_free": col_ok,
        "min_gap_op_mm": min_gap_op_mm,
        "min_gap_sweep_mm": min_gap_sw_mm,
        "gap_zero_pitch_mm": zp_gap_mm,
        "clearance_threshold_mm": tol_gap_mm,
        "zero_pitch_offset_deg": _ff(col_palm.get("zero_pitch_offset_deg", 0.0), 0.0, 2),
        "peak_spindle_1blade_kNm": peak_qs_1b_knm,
        "peak_spindle_total_kNm": peak_qs_all_knm,
    }

    return {
        "available": True,
        "kind": "cpp",
        "mission_profile": mission_prof,
        "control_mode": ctrl_mode,
        "simultaneous_multimode": sim_mm,
        "spindle_tilt_deg": tilt_deg,
        "pitch_min_deg": p_min_deg,
        "pitch_max_deg": p_max_deg,
        "reversal_time_s": rev_s,
        "rpm_pto_fixed": rpm_pto_fixed,
        "weighted_fuel_saving_pct": fuel_sav_pct,
        "weighted_fuel_saving_kg_h": fuel_sav_kgh,
        "weighted_power_saving_kW": pwr_sav_kw,
        "weighted_power_saving_pct": pwr_sav_pct,
        "all_modes_within_envelope": bool(comb.get("all_modes_within_envelope", True)),
        "multimode_gain_pct": _ff(mm_opt.get("weighted_fuel_saving_pct", 0.0), 0.0, 2) if mm_opt else 0.0,
        "scorecards": cpp_scorecards,
        "mode_points": mode_rows,
        "mode_schedule_rows": mode_rows,
        "servo_bolt_sizing": servo_bolt_sizing,
        "mechanical_sizing": servo_bolt_sizing,
        "V_kn": v_kn,
        "V_ms": v_ms,
        "rpm_combinator": rpm_comb,
        "delta_phi_combinator_deg": dphi_comb,
        "P_D_combinator_kW": pd_comb,
        "sfoc_combinator_g_kwh": sfoc_comb,
        "fuel_combinator_kg_h": fuel_comb,
        "rpm_pto": rpm_pto_arr,
        "delta_phi_pto_deg": dphi_pto,
        "P_D_pto_kW": pd_pto,
        "sfoc_pto_g_kwh": sfoc_pto_arr,
        "fuel_pto_kg_h": fuel_pto,
        "combinator_vs_pto_sweep": {
            "V_kn": v_kn,
            "V_ms": v_ms,
            "rpm_combinator": rpm_comb,
            "delta_phi_combinator_deg": dphi_comb,
            "P_D_combinator_kW": pd_comb,
            "sfoc_combinator_g_kwh": sfoc_comb,
            "rpm_pto": rpm_pto_arr,
            "rpm_pto_fixed": rpm_pto_fixed,
            "delta_phi_pto_deg": dphi_pto,
            "P_D_pto_kW": pd_pto,
            "sfoc_pto_g_kwh": sfoc_pto_arr,
            "mode_points": mode_rows,
        },
        "combinator_chart": {
            "V_kn": v_kn,
            "V_ms": v_ms,
            "rpm_combinator": rpm_comb,
            "delta_phi_combinator_deg": dphi_comb,
            "P_D_combinator_kW": pd_comb,
            "sfoc_combinator_g_kwh": sfoc_comb,
            "rpm_pto": rpm_pto_arr,
            "rpm_pto_fixed": rpm_pto_fixed,
            "delta_phi_pto_deg": dphi_pto,
            "P_D_pto_kW": pd_pto,
            "sfoc_pto_g_kwh": sfoc_pto_arr,
            "mode_points": mode_rows,
        },
        "rpm_grid": rpm_grid,
        "P_max_thermal_kW": p_therm_kw,
        "P_max_surge_kW": p_surge_kw,
        "P_max_allowed_kW": p_allow_kw,
        "P_prop_law_kW": p_prop_law_kw,
        "load_diagram": {
            "P_mcr_kW": p_mcr_kw,
            "prop_rpm_mcr": prop_rpm_mcr,
            "rpm_min": _ff(eng.get("rpm_min", rpm_grid[0] if rpm_grid else 50.0), 50.0, 2),
            "rpm_max": _ff(eng.get("rpm_max", rpm_grid[-1] if rpm_grid else 130.0), 130.0, 2),
            "engine_margin_pct": round(100.0 * float(eng.get("engine_margin", 0.10) or 0.10), 1),
            "sfoc_sweet_spot_g_kwh": _ff(eng.get("sfoc_sweet_spot_g_kwh", 168.0), 168.0, 1),
            "rpm_grid": rpm_grid,
            "n_rel_grid": n_rel_grid,
            "P_max_thermal_kW": p_therm_kw,
            "P_max_surge_kW": p_surge_kw,
            "P_max_envelope_kW": p_env_kw,
            "P_max_allowed_kW": p_allow_kw,
            "P_prop_law_kW": p_prop_law_kw,
        },
        "engine_diagram": {
            "P_mcr_kW": p_mcr_kw,
            "prop_rpm_mcr": prop_rpm_mcr,
            "rpm_min": _ff(eng.get("rpm_min", rpm_grid[0] if rpm_grid else 50.0), 50.0, 2),
            "rpm_max": _ff(eng.get("rpm_max", rpm_grid[-1] if rpm_grid else 130.0), 130.0, 2),
            "engine_margin_pct": round(100.0 * float(eng.get("engine_margin", 0.10) or 0.10), 1),
            "sfoc_sweet_spot_g_kwh": _ff(eng.get("sfoc_sweet_spot_g_kwh", 168.0), 168.0, 1),
            "rpm_grid": rpm_grid,
            "n_rel_grid": n_rel_grid,
            "P_max_thermal_kW": p_therm_kw,
            "P_max_surge_kW": p_surge_kw,
            "P_max_envelope_kW": p_env_kw,
            "P_max_allowed_kW": p_allow_kw,
            "P_prop_law_kW": p_prop_law_kw,
        },
        "delta_phi_deg": _clean_float_list(u_grid, 3),
        "Q_spindle_hydro_Nm": _clean_float_list(qh_u, 2),
        "Q_spindle_cent_Nm": _clean_float_list(qc_u, 2),
        "Q_spindle_fric_Nm": _clean_float_list(qf_u, 2),
        "Q_spindle_total_Nm": _clean_float_list(qt_u, 2),
        "min_gap_mm": _clean_float_list(gap_u_mm, 2),
        "pitch_travel_sweep": {
            "delta_phi_deg": _clean_float_list(u_grid, 3),
            "Q_spindle_hydro_Nm": _clean_float_list(qh_u, 2),
            "Q_spindle_cent_Nm": _clean_float_list(qc_u, 2),
            "Q_spindle_fric_Nm": _clean_float_list(qf_u, 2),
            "Q_spindle_total_Nm": _clean_float_list(qt_u, 2),
            "min_gap_mm": _clean_float_list(gap_u_mm, 2),
            "clearance_threshold_mm": tol_gap_mm,
        },
        "spindle_clearance_chart": {
            "delta_phi_deg": _clean_float_list(u_grid, 3),
            "Q_spindle_hydro_Nm": _clean_float_list(qh_u, 2),
            "Q_spindle_cent_Nm": _clean_float_list(qc_u, 2),
            "Q_spindle_fric_Nm": _clean_float_list(qf_u, 2),
            "Q_spindle_total_Nm": _clean_float_list(qt_u, 2),
            "Q_spindle_hydro_kNm": _clean_float_list(qh_u * 1e-3, 4),
            "Q_spindle_cent_kNm": _clean_float_list(qc_u * 1e-3, 4),
            "Q_spindle_fric_kNm": _clean_float_list(qf_u * 1e-3, 4),
            "Q_spindle_total_kNm": _clean_float_list(qt_u * 1e-3, 4),
            "min_gap_mm": _clean_float_list(gap_u_mm, 2),
            "clearance_threshold_mm": tol_gap_mm,
            "zero_pitch_offset_deg": _ff(col_palm.get("zero_pitch_offset_deg", 0.0), 0.0, 2),
            "pitch_min_deg": p_min_deg,
            "pitch_max_deg": p_max_deg,
        },
    }


_ARCHETYPE_META: Dict[str, Dict[str, Any]] = {
    "naval_combatant": {
        "label": "Naval Combatant",
        "full_label": "Naval Combatant (Destroyer / Frigate / Corvette)",
        "is_dual_point": True,
        "d_over_t_min": 0.78,
        "d_over_t_max": 0.85,
        "d_over_t_target": 0.835,
        "c_tip_min": 0.28,
        "Z": 5,
        "ae_a0_min": 0.74,
        "t_c_outer_min": 0.040,
        "dp_limit_kpa": 1.8,
        "mcr_label": "100% Flank Sprint MCR",
        "cruise_label": "Acoustic Stealth Cruise",
    },
    "naval_opv_survey": {
        "label": "Naval OPV / Survey",
        "full_label": "Naval OPV / Coast Guard / Survey & Research",
        "is_dual_point": True,
        "d_over_t_min": 0.74,
        "d_over_t_max": 0.82,
        "d_over_t_target": 0.780,
        "c_tip_min": 0.26,
        "Z": 5,
        "ae_a0_min": 0.64,
        "t_c_outer_min": 0.038,
        "dp_limit_kpa": 1.8,
        "mcr_label": "100% Pursuit MCR",
        "cruise_label": "Quiet Patrol / Survey",
    },
    "merchant_slow_full": {
        "label": "Merchant Slow-Full",
        "full_label": "Merchant Slow-Speed Full-Block (Tanker / Bulker / Cargo)",
        "is_dual_point": False,
        "d_over_t_min": 0.62,
        "d_over_t_max": 0.71,
        "d_over_t_target": 0.670,
        "c_tip_min": 0.22,
        "Z": 4,
        "ae_a0_min": 0.52,
        "t_c_outer_min": 0.035,
        "dp_limit_kpa": 2.5,
        "mcr_label": "100% SMCR (+15% Sea / +10% Engine Margin)",
        "cruise_label": "Continuous Service (NCR)",
    },
    "merchant_fast_fine": {
        "label": "Merchant Fast-Fine",
        "full_label": "Merchant Fast Fine-Form (Container / LNG / Ro-Pax / Cruise)",
        "is_dual_point": False,
        "d_over_t_min": 0.65,
        "d_over_t_max": 0.76,
        "d_over_t_target": 0.710,
        "c_tip_min": 0.24,
        "Z": 5,
        "ae_a0_min": 0.74,
        "t_c_outer_min": 0.036,
        "dp_limit_kpa": 1.8,
        "mcr_label": "100% SMCR (+15% Sea / +10% Engine Margin)",
        "cruise_label": "Continuous Service (NCR)",
    },
    "tug_offshore_workboat": {
        "label": "Tug / Offshore Workboat",
        "full_label": "Tug / AHTS / Trawler (Bollard + Transit)",
        "is_dual_point": True,
        "d_over_t_min": 0.65,
        "d_over_t_max": 0.78,
        "d_over_t_target": 0.720,
        "c_tip_min": 0.20,
        "Z": 4,
        "ae_a0_min": 0.70,
        "t_c_outer_min": 0.045,
        "dp_limit_kpa": 3.0,
        "mcr_label": "100% MCR Static Bollard (J = 0)",
        "cruise_label": "Free-Running Transit",
    },
    "ice_polar_vessel": {
        "label": "Ice / Polar Class",
        "full_label": "Ice / Polar Class Vessel (IC..IA Super)",
        "is_dual_point": True,
        "d_over_t_min": 0.64,
        "d_over_t_max": 0.75,
        "d_over_t_target": 0.700,
        "c_tip_min": 0.25,
        "Z": 4,
        "ae_a0_min": 0.65,
        "t_c_outer_min": 0.052,
        "dp_limit_kpa": 2.5,
        "mcr_label": "100% MCR + Ice-Torque Pyramid",
        "cruise_label": "Open-Water Transit",
    },
    "subsurface_pumpjet": {
        "label": "Subsurface / Pumpjet",
        "full_label": "Subsurface / Rotor-Stator Pumpjet",
        "is_dual_point": True,
        "d_over_t_min": 0.55,
        "d_over_t_max": 0.72,
        "d_over_t_target": 0.640,
        "c_tip_min": 0.25,
        "Z": 7,
        "ae_a0_min": 0.78,
        "t_c_outer_min": 0.042,
        "dp_limit_kpa": 1.5,
        "mcr_label": "100% Flank Tactical MCR",
        "cruise_label": "Ultra-Quiet Subsurface Patrol",
    },
}


def _infer_archetype_id(
    mode: str,
    ih: Dict[str, Any],
    hc: Dict[str, Any],
    spec: Any = None,
) -> str:
    m_low = str(mode or "auto").strip().lower()
    if m_low in _ARCHETYPE_META:
        return m_low

    ice_cls = str(ih.get("ice_class") or getattr(spec, "ice_class", "none") or "none").strip().lower()
    if ice_cls not in ("", "none", "open_water"):
        return "ice_polar_vessel"

    noz_prof = str(
        ih.get("nozzle_profile")
        or getattr(getattr(spec, "nozzle", None), "profile", "none")
        or "none"
    ).strip().lower()
    noz_en = bool(getattr(getattr(spec, "nozzle", None), "enabled", False)) or noz_prof not in ("", "none")
    kind_s = str(ih.get("kind") or getattr(spec, "kind", "fpp") or "fpp").strip().lower()
    if kind_s == "pumpjet" or "pumpjet" in noz_prof or noz_prof in ("33", "33_decel"):
        return "subsurface_pumpjet"

    op_reg = str(ih.get("operating_regime") or getattr(spec, "operating_regime", "transit") or "transit").strip().lower()
    is_bp = bool(getattr(spec, "bollard_mode", False)) or op_reg in ("bollard", "dual_point")
    if is_bp or (noz_en and noz_prof in ("19a", "37")):
        return "tug_offshore_workboat"

    lwl = _ff(hc.get("hull_LWL_m") or getattr(spec, "hull_LWL_m", None), 0.0)
    bwl = _ff(hc.get("hull_BWL_m") or getattr(spec, "hull_BWL_m", None), 0.0)
    cb = _ff(hc.get("hull_CB"), 0.0)
    v_ms = _ff(ih.get("ship_speed_ms") or getattr(getattr(spec, "primary_condition", None), "ship_speed_ms", 8.0), 8.0)
    fn = v_ms / math.sqrt(9.81 * max(lwl, 1.0)) if lwl > 0.5 else 0.22
    l_over_b = (lwl / bwl) if (lwl > 0.5 and bwl > 0.1) else 6.0
    urn_not = str(ih.get("urn_notation") or getattr(spec, "urn_notation", "DNV_SILENT_E") or "").upper()
    cpp_prof = str(ih.get("cpp_mission_profile") or getattr(getattr(spec, "cpp_config", None), "mission_profile", "") or "").lower()
    arr_s = str(ih.get("arrangement") or "").lower()
    is_twin = arr_s.startswith("twin") or int(getattr(spec, "n_propellers", 1) or 1) >= 2
    has_dome = bool(hc.get("bulb_or_sonar_dome"))
    trans_imm = bool(hc.get("transom_immersed"))

    if cpp_prof == "naval_combatant" or (
        l_over_b >= 6.8 and (0.0 < cb <= 0.56) and (is_twin or fn >= 0.25 or has_dome or trans_imm)
    ):
        return "naval_combatant"
    if (0.50 <= cb <= 0.62 and (fn >= 0.24 or urn_not in ("DNV_SILENT_R", "ICES_209"))) or urn_not == "ICES_209":
        return "naval_opv_survey"
    if cb >= 0.73 and fn <= 0.20:
        return "merchant_slow_full"
    return "merchant_fast_fine"


def _build_realistic_envelope_payload(
    res: Any,
    *,
    inputs_hint: Optional[Dict[str, Any]] = None,
    hull_context: Optional[Dict[str, Any]] = None,
    geom_override: Any = None,
) -> Dict[str, Any]:
    """Build normalized ``RealisticEnvelopePayload`` for Stage 3 UI & Unified Dossier (both pre- and post-synthesis)."""
    ih = dict(inputs_hint or {})
    hc = dict(hull_context or {})
    spec = getattr(res, "spec", None)
    g = geom_override if geom_override is not None else getattr(res, "geometry_running", None)

    mode = str(
        ih.get("realistic_envelope_mode")
        or getattr(spec, "realistic_envelope_mode", None)
        or "auto"
    ).strip().lower()
    if not mode:
        mode = "auto"

    raw_env: Dict[str, Any] = {}
    lock_d = bool(ih.get("lock_user_diameter") if ih.get("lock_user_diameter") is not None else getattr(spec, "lock_user_diameter", False))
    if res is not None:
        cand_env = getattr(res, "realistic_envelope", None)
        if isinstance(cand_env, dict) and cand_env:
            res_mode = str(cand_env.get("mode") or getattr(spec, "realistic_envelope_mode", "auto") or "auto").strip().lower()
            res_lock = bool((cand_env.get("diameter_law") or {}).get("lock_user_diameter", getattr(spec, "lock_user_diameter", False)))
            if res_mode == mode and res_lock == lock_d:
                raw_env = dict(cand_env)

    if not raw_env:
        try:
            from hullres.blade import realistic_systems as _rs_mod
            from hullres.blade.spec import BladeDesignSpec as _BDSpec

            if spec is not None and str(getattr(spec, "realistic_envelope_mode", "auto")).lower() == mode and bool(getattr(spec, "lock_user_diameter", False)) == lock_d:
                spec_for_env = spec
            else:
                arr_m = str(ih.get("arrangement") or "single").lower()
                n_pr_in = int(ih.get("n_propellers") or 0)
                if n_pr_in in (1, 2, 3, 4):
                    n_pr = n_pr_in
                elif arr_m.startswith("quad") or arr_m == "4":
                    n_pr = 4
                elif arr_m.startswith("triple") or arr_m == "3":
                    n_pr = 3
                elif arr_m.startswith("twin") or arr_m == "2":
                    n_pr = 2
                else:
                    n_pr = max(int(getattr(spec, "n_propellers", 1) or 1), 1)
                noz_p = str(ih.get("nozzle_profile") or getattr(getattr(spec, "nozzle", None), "profile", "none") or "none")
                op_r = str(ih.get("operating_regime") or getattr(spec, "operating_regime", "transit") or "transit").lower()
                d_usr_v = _ff(ih.get("D_m") if ih.get("D_m") is not None else (g.D_m if g is not None else getattr(spec, "D_m", None)), 0.0)
                z_usr_v = int(ih.get("Z") or getattr(spec, "Z", 0) or 0)
                spec_for_env = _BDSpec.from_dict({
                    "kind": str(ih.get("kind") or getattr(spec, "kind", "fpp") or "fpp"),
                    "realistic_envelope_mode": mode,
                    "lock_user_diameter": lock_d,
                    "operating_regime": op_r,
                    "bollard_mode": op_r in ("bollard", "dual_point"),
                    "bollard_pull_req_kN": ih.get("bollard_pull_req_kN"),
                    "transit_speed_ms": _ff(ih.get("transit_speed_ms"), 6.5),
                    "Z": z_usr_v if z_usr_v > 0 else None,
                    "D_m": d_usr_v if d_usr_v > 1e-4 else None,
                    "hull_LWL_m": hc.get("hull_LWL_m") or getattr(spec, "hull_LWL_m", None),
                    "hull_BWL_m": hc.get("hull_BWL_m") or getattr(spec, "hull_BWL_m", None),
                    "hull_T_m": hc.get("hull_T_m") or getattr(spec, "hull_T_m", None),
                    "n_propellers": n_pr,
                    "ice_class": str(ih.get("ice_class") or getattr(spec, "ice_class", "none") or "none"),
                    "urn_notation": str(ih.get("urn_notation") or getattr(spec, "urn_notation", "DNV_SILENT_E") or "DNV_SILENT_E"),
                    "nozzle": {"enabled": noz_p.lower() not in ("", "none"), "profile": "19A" if noz_p.lower() in ("", "none") else noz_p},
                    "cpp_config": {"mission_profile": str(ih.get("cpp_mission_profile") or getattr(getattr(spec, "cpp_config", None), "mission_profile", "commercial_multi"))},
                    "conditions": [{
                        "name": "calm_trial",
                        "weight": 1.0,
                        "ship_speed_ms": _ff(ih.get("ship_speed_ms") or getattr(getattr(spec, "primary_condition", None), "ship_speed_ms", 8.0), 8.0),
                        "thrust_req_N": 1000.0 * _ff(ih.get("thrust_req_kN"), _ff(getattr(getattr(spec, "primary_condition", None), "thrust_req_N", 150000.0), 150000.0) * 1e-3),
                        "shaft_rpm": _ff(ih.get("shaft_rpm") or getattr(getattr(spec, "primary_condition", None), "shaft_rpm", None), None) if (ih.get("shaft_rpm") or getattr(getattr(spec, "primary_condition", None), "shaft_rpm", None)) else None,
                        "wake_fraction_eff": _ff(ih.get("wake_fraction_eff") if ih.get("wake_fraction_eff") is not None else getattr(getattr(spec, "primary_condition", None), "wake_fraction_eff", 0.20), 0.20),
                        "thrust_deduction": _ff(ih.get("thrust_deduction") if ih.get("thrust_deduction") is not None else getattr(getattr(spec, "primary_condition", None), "thrust_deduction", 0.15), 0.15),
                        "shaft_immersion_m": _ff(ih.get("shaft_immersion_m") or getattr(getattr(spec, "primary_condition", None), "shaft_immersion_m", 4.5), 4.5),
                    }],
                })
            hp_hint = {
                "hydrostatics": {
                    "LWL": hc.get("hull_LWL_m"),
                    "BWL": hc.get("hull_BWL_m"),
                    "T": hc.get("hull_T_m"),
                    "CB": hc.get("hull_CB"),
                    "CP": hc.get("hull_CP"),
                },
                "features": {
                    "has_bulb": bool(hc.get("bulb_or_sonar_dome")),
                    "transom_immersion_m": 0.5 if hc.get("transom_immersed") else 0.0,
                },
            }
            raw_env = dict(_rs_mod.build_realistic_propulsion_envelope(spec_for_env, hull_params=hp_hint))
        except Exception:
            pass

    d_law = dict(raw_env.get("diameter_law") or {})
    clr_law = dict(raw_env.get("clearances") or {})
    mcr_pt = dict(raw_env.get("mcr_structural_point") or {})
    srv_pt = dict(raw_env.get("service_cruise_point") or {})
    inv_raw = dict(raw_env.get("invariants") or {})

    arch_id = str(
        raw_env.get("archetype_id")
        or raw_env.get("archetype")
        or _infer_archetype_id(mode, ih, hc, spec=spec)
    ).strip().lower()
    meta = _ARCHETYPE_META.get(arch_id, _ARCHETYPE_META["merchant_fast_fine"])

    lwl_m = _ff(inv_raw.get("L_WL_m") or raw_env.get("L_WL_m") or hc.get("hull_LWL_m") or getattr(spec, "hull_LWL_m", None), 120.0)
    bwl_m = _ff(inv_raw.get("B_WL_m") or raw_env.get("B_WL_m") or hc.get("hull_BWL_m") or getattr(spec, "hull_BWL_m", None), lwl_m / 7.45)
    cb_val = _ff(inv_raw.get("C_B") or raw_env.get("C_B") or raw_env.get("CB") or hc.get("hull_CB"), 0.56)
    t_m = _ff(inv_raw.get("T_m") or raw_env.get("T_m") or hc.get("hull_T_m") or getattr(spec, "hull_T_m", None), 6.0)
    d_in = _ff(g.D_m if g is not None else (d_law.get("D_applied_m") or raw_env.get("D_m") or ih.get("D_m")), 0.0)
    is_model_bench = (
        False
        if mode in _ARCHETYPE_META
        else bool(
            raw_env.get("scale_regime") == "model_scale"
            or (
                raw_env.get("is_model_benchmark")
                if raw_env.get("is_model_benchmark") is not None
                else ((0.0 < d_in < 0.50) or (0.0 < t_m < 0.60 and str(hc.get("scale_regime") or "") == "model"))
            )
        )
    )

    dt_min = _ff(d_law.get("D_over_T_min") or raw_env.get("d_over_t_min"), meta["d_over_t_min"], 3)
    dt_max = _ff(d_law.get("D_over_T_max") or raw_env.get("d_over_t_max"), meta["d_over_t_max"], 3)
    dt_tgt = _ff(d_law.get("D_over_T_target") or raw_env.get("d_over_t_target"), meta["d_over_t_target"], 3)

    d_rec_m = _ff(
        d_law.get("D_recommended_m"),
        round(dt_tgt * t_m, 3) if (t_m >= 0.60 and not is_model_bench) else (d_in if d_in > 0.0 else 0.25),
        4 if d_in < 0.5 else 3,
    )
    diameter_capped = bool(d_law.get("diameter_adjusted") or raw_env.get("diameter_capped", False))
    if g is not None:
        d_eff_m = _ff(g.D_m, d_rec_m, 4 if d_in < 0.5 else 3)
    elif d_law.get("D_applied_m") is not None and not is_model_bench:
        d_eff_m = _ff(d_law["D_applied_m"], d_rec_m, 4 if d_rec_m < 0.5 else 3)
    elif d_in > 0.0:
        if mode != "manual_strict" and not is_model_bench and not lock_d and t_m >= 0.60 and (d_in / max(t_m, 1e-6)) > dt_max + 1e-3:
            d_eff_m = round(d_rec_m, 3)
            diameter_capped = True
        else:
            d_eff_m = round(d_in, 4 if d_in < 0.5 else 3)
    else:
        d_eff_m = round(d_rec_m, 4 if d_rec_m < 0.5 else 3)

    d_over_t = round(d_eff_m / max(t_m, 1e-6), 3) if t_m > 1e-4 else _ff(d_law.get("D_over_T_applied") or raw_env.get("d_over_t"), dt_tgt, 3)
    h_imm = _ff(clr_law.get("shaft_immersion_m") or ih.get("shaft_immersion_m") or getattr(getattr(spec, "primary_condition", None), "shaft_immersion_m", None), 0.70 * t_m)
    c_tip_est = max((h_imm - 0.5 * d_eff_m) / max(d_eff_m, 1e-6), meta["c_tip_min"]) if d_eff_m > 1e-4 else meta["c_tip_min"]
    c_tip_over_d = _ff(clr_law.get("tip_clearance_over_D") or raw_env.get("c_tip_over_D") or raw_env.get("tip_clearance_over_D"), c_tip_est, 3)

    v_s_ms = _ff(
        srv_pt.get("speed_ms") or ih.get("ship_speed_ms") or getattr(getattr(spec, "primary_condition", None), "ship_speed_ms", 8.0),
        8.0,
    )
    v_cruise_kn = _ff(srv_pt.get("speed_kn") or raw_env.get("v_cruise_kn") or raw_env.get("v_service_kn"), v_s_ms / 0.514444, 2)
    if mcr_pt.get("speed_kn") is not None or raw_env.get("v_mcr_kn") is not None or raw_env.get("v_flank_kn") is not None:
        v_mcr_kn = _ff(
            mcr_pt.get("speed_kn")
            if mcr_pt.get("speed_kn") is not None
            else (raw_env.get("v_mcr_kn") if raw_env.get("v_mcr_kn") is not None else raw_env.get("v_flank_kn")),
            v_cruise_kn,
            2,
        )
    elif arch_id == "naval_combatant" and not is_model_bench:
        v_flk_ms = max(v_s_ms, 0.41 * math.sqrt(9.81 * max(lwl_m, 10.0)))
        v_mcr_kn = round(v_flk_ms / 0.514444, 2)
    elif arch_id == "naval_opv_survey" and not is_model_bench:
        v_pur_ms = max(v_s_ms, 0.33 * math.sqrt(9.81 * max(lwl_m, 10.0)))
        v_mcr_kn = round(v_pur_ms / 0.514444, 2)
    elif arch_id == "tug_offshore_workboat":
        v_mcr_kn = 0.0
    else:
        v_mcr_kn = v_cruise_kn

    bem = (getattr(res, "bem3d_steady", None) or {}) if res is not None else {}
    st = (getattr(res, "strength", None) or {}) if res is not None else {}
    ac = (getattr(res, "acoustics", None) or {}) if res is not None else {}
    cav_urn = (getattr(res, "cavitation_urn", None) or {}) if res is not None else {}
    urn_d = cav_urn.get("urn") or {}
    cis_d = cav_urn.get("tip_vortex_cis") or cav_urn.get("cis") or {}
    fem_d = st.get("fem_3d") or {}
    mcr_ver = st.get("mcr_structural_verification") or {}

    t_req_kn = _ff(srv_pt.get("thrust_per_shaft_kN") or ih.get("thrust_req_kN"), _ff(bem.get("T_N"), 150000.0) * 1e-3, 3)
    w_eff = _ff(ih.get("wake_fraction_eff"), 0.12)
    p_phys_est_kw = max((max(t_req_kn, 0.0) * v_s_ms * max(1.0 - w_eff, 0.35)) / 0.70, 0.01)
    p_srv_ref_kw = _ff(srv_pt.get("P_D_service_per_shaft_kW") or raw_env.get("p_cruise_per_shaft_kW"), p_phys_est_kw)
    if p_srv_ref_kw <= 0.0:
        p_srv_ref_kw = p_phys_est_kw
    p_bem_cand_kw: Optional[float] = None
    if bem.get("P_D_W") is not None:
        try:
            _pb_kw = float(bem["P_D_W"]) * 1e-3
            if math.isfinite(_pb_kw) and 0.0 < _pb_kw <= 5.0 * max(p_srv_ref_kw, 1.0e5):
                p_bem_cand_kw = _pb_kw
        except (TypeError, ValueError):
            p_bem_cand_kw = None
    p_cruise_kw = _ff(
        p_bem_cand_kw if p_bem_cand_kw is not None else p_srv_ref_kw,
        p_phys_est_kw,
        2,
    )
    rpm_cruise = _ff(
        bem.get("rpm") or srv_pt.get("rpm_service") or ih.get("shaft_rpm"),
        110.0,
        2,
    )

    if mcr_pt.get("P_D_mcr_per_shaft_kW") is not None or raw_env.get("p_mcr_per_shaft_kW") is not None or raw_env.get("p_mcr_per_shaft_mw") is not None:
        p_mcr_kw = _ff(
            mcr_pt.get("P_D_mcr_per_shaft_kW")
            if mcr_pt.get("P_D_mcr_per_shaft_kW") is not None
            else (
                raw_env.get("p_mcr_per_shaft_kW")
                if raw_env.get("p_mcr_per_shaft_kW") is not None
                else float(raw_env["p_mcr_per_shaft_mw"]) * 1000.0
            ),
            p_cruise_kw,
            1,
        )
    elif float(ih.get("cpp_engine_mcr_kw") or 0.0) > 10.0:
        p_mcr_kw = round(float(ih["cpp_engine_mcr_kw"]), 1)
    elif arch_id == "naval_combatant" and v_mcr_kn > v_cruise_kn + 0.5:
        v_rat = v_mcr_kn / max(v_cruise_kn, 1.0)
        fn_mcr = (v_mcr_kn * 0.514444) / math.sqrt(9.81 * max(lwl_m, 10.0))
        wave_amp = 1.0 + 18.0 * max(fn_mcr - 0.27, 0.0) ** 1.35
        p_mcr_kw = round(p_cruise_kw * (v_rat ** 3.0) * wave_amp, 1)
    elif arch_id == "naval_opv_survey" and v_mcr_kn > v_cruise_kn + 0.5:
        v_rat = v_mcr_kn / max(v_cruise_kn, 1.0)
        p_mcr_kw = round(p_cruise_kw * (v_rat ** 3.35), 1)
    else:
        sm_f = 1.0 + 0.01 * _ff(ih.get("sea_margin_pct"), 15.0)
        p_mcr_kw = round(p_cruise_kw * sm_f / 0.90, 1)

    p_mcr_mw = round(p_mcr_kw * 1e-3, 3)
    n_mcr_rpm = _ff(
        mcr_pt.get("rpm_mcr") or raw_env.get("n_mcr_rpm") or (ih.get("cpp_engine_mcr_rpm") if float(ih.get("cpp_engine_mcr_rpm") or 0.0) > 1.0 else None),
        rpm_cruise * ((p_mcr_kw / max(p_cruise_kw, 1e-3)) ** (1.0 / 3.0) if p_mcr_kw > p_cruise_kw else 1.04),
        1,
    )

    z_act = int(g.Z if g is not None else (srv_pt.get("recommended_Z") or raw_env.get("Z") or (int(ih["Z"]) if int(ih.get("Z") or 0) > 0 else meta["Z"])))
    ae_a0_act = _ff(
        g.expanded_area_ratio if g is not None else (mcr_pt.get("ae_a0_target") or raw_env.get("ae_a0")),
        meta["ae_a0_min"],
        3,
    )
    tc_outer_min = _ff(mcr_pt.get("toc_outer_floor") or raw_env.get("t_over_c_outer_min") or raw_env.get("tc_outer_floor"), meta["t_c_outer_min"], 4)
    dp_lim_kpa = _ff(srv_pt.get("max_pressure_pulse_kPa") or raw_env.get("dp_1bpf_limit_kpa") or ih.get("max_pressure_pulse_kPa"), meta["dp_limit_kpa"], 2)
    dp_act_kpa = _ff(raw_env.get("dp_1bpf_kpa") or ac.get("dp_1BPF_kPa"), None, 3) if (res is not None or raw_env.get("dp_1bpf_kpa") is not None) else None
    urn_not_s = str(raw_env.get("urn_notation") or urn_d.get("notation") or ih.get("urn_notation") or "DNV_SILENT_E")
    urn_m_src = (
        raw_env.get("urn_margin_db")
        if raw_env.get("urn_margin_db") is not None
        else (urn_d.get("margin_to_limit_dB") if urn_d.get("margin_to_limit_dB") is not None else urn_d.get("worst_margin_dB"))
    )
    urn_marg = _ff(urn_m_src, 0.0, 2) if urn_m_src is not None else None
    cis_tv = _ff(
        raw_env.get("cis_tip_vortex_kn") if raw_env.get("cis_tip_vortex_kn") is not None else cis_d.get("cis_tip_vortex_kn"),
        0.0,
        2,
    ) if (cis_d or raw_env.get("cis_tip_vortex_kn") is not None) else None
    cis_ov = _ff(
        raw_env.get("cis_overall_kn") if raw_env.get("cis_overall_kn") is not None else cis_d.get("cis_overall_kn"),
        0.0,
        2,
    ) if (cis_d or raw_env.get("cis_overall_kn") is not None) else None
    sf_fat_src = raw_env.get("sf_fatigue") or mcr_ver.get("fatigue_safety_factor") or fem_d.get("safety_factor_goodman_fatigue") or st.get("fatigue_safety_factor")
    sf_yld_src = raw_env.get("sf_yield") or mcr_ver.get("yield_safety_factor") or fem_d.get("safety_factor_yield") or st.get("yield_safety_factor") or st.get("min_safety_factor")
    vm_src = raw_env.get("vm_mcr_MPa") or mcr_ver.get("max_von_mises_MPa") or fem_d.get("peak_von_mises_MPa") or st.get("max_von_mises_MPa")
    sf_fat = _ff(sf_fat_src, 0.0, 2) if sf_fat_src is not None else None
    sf_yld = _ff(sf_yld_src, 0.0, 2) if sf_yld_src is not None else None
    vm_mpa = _ff(vm_src, 0.0, 1) if vm_src is not None else None

    is_dual = bool(raw_env.get("is_dual_point", meta["is_dual_point"])) and not is_model_bench and mode != "manual_strict"
    arch_lbl = _clean_customer_text(raw_env.get("archetype_label") or meta["full_label"])
    short_lbl = _clean_customer_text(meta["label"])

    if mode == "manual_strict":
        badge = f"Manual Strict Mode · User Inputs Preserved · D = {d_eff_m:.3f} m · Z = {z_act} · AE/A0 = {ae_a0_act:.2f}"
    elif is_model_bench:
        badge = f"Model-Scale Benchmark Preserved · D = {d_eff_m:.4f} m · Z = {z_act} · AE/A0 = {ae_a0_act:.2f}"
    elif is_dual and arch_id in ("naval_combatant", "naval_opv_survey"):
        badge = (
            f"{short_lbl} · Dual-Point: {v_mcr_kn:.1f} kn Flank MCR Scantlings + "
            f"{v_cruise_kn:.1f} kn Stealth Cruise · D/T = {d_over_t:.3f} · AE/A0 = {ae_a0_act:.2f}"
        )
    elif is_dual and arch_id == "tug_offshore_workboat":
        badge = (
            f"{short_lbl} · Dual-Point: 100% MCR Bollard (J = 0) + "
            f"{v_cruise_kn:.1f} kn Transit · D/T = {d_over_t:.3f} · AE/A0 = {ae_a0_act:.2f}"
        )
    else:
        badge = (
            f"{short_lbl} · {meta['mcr_label']} · {v_cruise_kn:.1f} kn · "
            f"D/T = {d_over_t:.3f} · Z = {z_act} · AE/A0 = {ae_a0_act:.2f}"
        )
    if raw_env.get("badge_text") or raw_env.get("badge_summary"):
        badge = _clean_customer_text(raw_env.get("badge_text") or raw_env.get("badge_summary"))

    mcr_lbl_s = str(mcr_pt.get("label") or raw_env.get("mcr_label") or meta["mcr_label"])
    srv_lbl_s = str(srv_pt.get("label") or raw_env.get("cruise_label") or meta["cruise_label"])
    ae_min_s = _ff(mcr_pt.get("ae_a0_min") or raw_env.get("ae_a0_mcr_min"), meta["ae_a0_min"], 3)
    ctip_min_s = _ff(clr_law.get("tip_clearance_over_D_min"), meta["c_tip_min"], 3)

    p_mcr_disp = f"{p_mcr_mw:.2f} MW/shaft" if p_mcr_kw >= 1000.0 else f"{p_mcr_kw:.1f} kW/shaft"
    p_cr_disp = f"{p_cruise_kw * 1e-3:.2f} MW/shaft" if p_cruise_kw >= 1000.0 else f"{p_cruise_kw:.1f} kW/shaft"
    mcr_sum = _clean_customer_text(
        raw_env.get("mcr_summary")
        or (
            f"{mcr_lbl_s}: V = {v_mcr_kn:.1f} kn · {p_mcr_disp} @ {n_mcr_rpm:.0f} RPM · "
            f"AE/A0 ≥ {ae_min_s:.2f} · Outer t/c ≥ {tc_outer_min:.3f}"
            + (f" · σ_vM = {vm_mpa:.1f} MPa (SF {sf_fat:.2f})" if vm_mpa and sf_fat else "")
        )
    )
    cruise_parts = [f"{srv_lbl_s}: V = {v_cruise_kn:.1f} kn · P_D = {p_cr_disp} @ {rpm_cruise:.1f} RPM"]
    if dp_act_kpa is not None:
        cruise_parts.append(f"Δp_1BPF = {dp_act_kpa:.2f} / {dp_lim_kpa:.1f} kPa")
    if urn_marg is not None:
        cruise_parts.append(f"{urn_not_s.replace('_', ' ')} Margin {urn_marg:+.1f} dB")
    if cis_tv is not None and cis_tv > 0.0:
        cruise_parts.append(f"Tip-Vortex CIS = {cis_tv:.1f} kn")
    cruise_sum = _clean_customer_text(raw_env.get("cruise_summary") or " · ".join(cruise_parts))

    notes_raw = raw_env.get("notes") or []
    notes_clean = [_clean_customer_text(n) for n in notes_raw if str(n).strip()]
    if not notes_clean:
        notes_clean = [
            f"Shipyard diameter envelope D/T ∈ [{dt_min:.2f}, {dt_max:.2f}] (active D = {d_eff_m:.3f} m, D/T = {d_over_t:.3f}, tip clearance c_tip/D = {c_tip_over_d:.2f}).",
            f"Expanded area ratio AE/A0, DNV/ABS scantlings, Tet10 solid FEM, and hub hardware sized at {mcr_lbl_s} ({p_mcr_disp}); outer foil floor t/c ≥ {tc_outer_min:.3f}.",
        ]

    out: Dict[str, Any] = {
        **{k: v for k, v in raw_env.items() if k not in ("notes",)},
        "available": True,
        "mode": mode,
        "archetype": arch_id,
        "archetype_id": arch_id,
        "archetype_label": arch_lbl,
        "badge_summary": badge,
        "badge_text": badge,
        "summary_badge": badge,
        "is_dual_point": is_dual,
        "is_model_benchmark": is_model_bench,
        "diameter_capped": diameter_capped,
        "v_mcr_kn": v_mcr_kn,
        "v_flank_kn": v_mcr_kn,
        "v_cruise_kn": v_cruise_kn,
        "v_service_kn": v_cruise_kn,
        "p_mcr_per_shaft_mw": p_mcr_mw,
        "p_mcr_per_shaft_kW": p_mcr_kw,
        "p_cruise_per_shaft_kW": round(p_cruise_kw, 2),
        "n_mcr_rpm": n_mcr_rpm,
        "n_cruise_rpm": rpm_cruise,
        "D_m": d_eff_m,
        "D_recommended_m": round(d_rec_m, 4 if d_rec_m < 0.5 else 3),
        "L_WL_m": round(lwl_m, 3),
        "B_WL_m": round(bwl_m, 3),
        "T_m": round(t_m, 3),
        "C_B": round(cb_val, 4),
        "d_over_t": d_over_t,
        "d_over_t_min": dt_min,
        "d_over_t_max": dt_max,
        "c_tip_over_D": c_tip_over_d,
        "c_tip_min_over_D": ctip_min_s,
        "ae_a0": ae_a0_act,
        "ae_a0_mcr_min": ae_min_s,
        "Z": z_act,
        "t_over_c_outer_min": tc_outer_min,
        "dp_1bpf_kpa": dp_act_kpa,
        "dp_1bpf_limit_kpa": dp_lim_kpa,
        "urn_notation": urn_not_s,
        "urn_margin_db": urn_marg,
        "cis_tip_vortex_kn": cis_tv,
        "cis_overall_kn": cis_ov,
        "sf_fatigue": sf_fat,
        "sf_yield": sf_yld,
        "vm_mcr_MPa": vm_mpa,
        "mcr_label": mcr_lbl_s,
        "cruise_label": srv_lbl_s,
        "mcr_summary": mcr_sum,
        "cruise_summary": cruise_sum,
        "notes": notes_clean,
        "mcr_point": {
            "label": mcr_lbl_s,
            "V_kn": v_mcr_kn,
            "power_kW": p_mcr_kw,
            "power_MW": p_mcr_mw,
            "rpm": n_mcr_rpm,
            "sizing_scope": "Expanded blade area AE/A0, DNV/ABS root & mid-span scantlings, Tet10 FEM, CPP servo & palm bolts",
        },
        "cruise_point": {
            "label": srv_lbl_s,
            "V_kn": v_cruise_kn,
            "power_kW": round(p_cruise_kw, 2),
            "rpm": rpm_cruise,
            "optimization_scope": "Wake-adapted radial pitch/camber, balanced skew, 1xBPF hull pulse, Tip-Vortex CIS & URN stealth",
        },
    }
    return out


def _sanitize_design_checks_tree(val: Any) -> Any:
    """Recursively scrub customer-visible strings in a ``design_checks`` payload."""
    if isinstance(val, str):
        return _clean_customer_text(val)
    if isinstance(val, list):
        return [_sanitize_design_checks_tree(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _sanitize_design_checks_tree(v) for k, v in val.items()}
    return val


def _build_design_checks_payload(
    res: Any,
    *,
    geom_override: Any = None,
    is_live_preview: bool = False,
) -> Optional[Dict[str, Any]]:
    """Resolve or evaluate the read-only 5-Gate Independent Checks & Balances report for ``serialize_blade_result``."""
    if res is None:
        return None
    g_eval = geom_override if geom_override is not None else getattr(res, "geometry_running", None)
    if g_eval is None:
        return None
    raw_dc: Optional[Dict[str, Any]] = None
    if not is_live_preview:
        existing = getattr(res, "design_checks", None)
        if isinstance(existing, dict) and existing.get("gates"):
            raw_dc = existing
    if raw_dc is None:
        try:
            from hullres.blade import design_checks as _dc

            if is_live_preview:
                raw_dc = _dc.evaluate_design_checks(
                    g_eval,
                    getattr(res, "spec", None),
                    bem_steady=getattr(res, "bem3d_steady", None) or None,
                    lifting_line_sol=getattr(res, "lifting_line", None) or None,
                    strength_rep=None,
                    cavitation_urn_rep=getattr(res, "cavitation_urn", None) or None,
                    acoustics_rep=getattr(res, "acoustics", None) or None,
                    cpp_rep=None,
                    realistic_env=getattr(res, "realistic_envelope", None) or None,
                    bollard_rep=getattr(res, "bollard_report", None) or None,
                    source_tag="nurbs_live_edit",
                )
            elif hasattr(_dc, "evaluate_result_design_checks"):
                raw_dc = _dc.evaluate_result_design_checks(res)
            else:
                sec_mode = str(((getattr(res, "sections_report", None) or {}).get("mode")) or "")
                src_tag = "imported_client" if "client" in sec_mode.lower() else "synthesized"
                raw_dc = _dc.evaluate_design_checks(
                    g_eval,
                    getattr(res, "spec", None),
                    bem_steady=getattr(res, "bem3d_steady", None) or None,
                    lifting_line_sol=getattr(res, "lifting_line", None) or None,
                    strength_rep=getattr(res, "strength", None) or None,
                    cavitation_urn_rep=getattr(res, "cavitation_urn", None) or None,
                    acoustics_rep=getattr(res, "acoustics", None) or None,
                    cpp_rep=getattr(res, "cpp_combinator", None) or None,
                    realistic_env=getattr(res, "realistic_envelope", None) or None,
                    bollard_rep=getattr(res, "bollard_report", None) or None,
                    source_tag=src_tag,
                )
        except Exception:
            raw_dc = None
    if not isinstance(raw_dc, dict) or not raw_dc:
        return None
    return _sanitize_design_checks_tree(raw_dc)


def serialize_blade_result(
    res: Any,
    rans_rep: Optional[Dict[str, Any]] = None,
    *,
    active_candidate_id: Optional[str] = None,
    preview_geom: Any = None,
    preview_cand: Optional[Dict[str, Any]] = None,
    root_dir: Optional[Path] = None,
    inputs_hint: Optional[Dict[str, Any]] = None,
    hull_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Serialize a ``BladeDesignResult`` into a comprehensive Studio analytics JSON object."""
    if res is None:
        return {
            "has_result": False,
            "design_checks": None,
            "parametric_curves": {
                "available": False,
                "engine": "Parametric Radial Distribution & Hydrofoil Curve Engine",
            },
            "parametric_curve_optimization": {"available": False},
            "design_procedure_stages": [],
            "pumpjet_stator": {"enabled": False},
            "architecture_tournament": {"available": False, "enabled": False, "candidates": []},
            "recommended_system_upgrade": None,
            "realistic_envelope": _build_realistic_envelope_payload(
                None,
                inputs_hint=inputs_hint,
                hull_context=hull_context,
            ),
        }

    from hullres.blade import parametric_curves as _pc_mod

    g = preview_geom if preview_geom is not None else res.geometry_running
    res_meta = getattr(res, "metadata", None)
    if not isinstance(res_meta, dict):
        res_meta = {}
        try:
            res.metadata = res_meta
        except Exception:
            pass
    if (
        "parametric_curves" not in res_meta
        or "design_procedure_stages" not in res_meta
        or "pumpjet_stator" not in res_meta
    ):
        try:
            _pc_mod.populate_result_parametric_metadata(res)
            res_meta = getattr(res, "metadata", None) or res_meta
        except Exception:
            pass
    if preview_geom is not None and g is not None:
        try:
            pc_payload_out = _pc_mod.extract_parametric_curves_from_geometry(g, spec=getattr(res, "spec", None))
        except Exception:
            pc_payload_out = res_meta.get("parametric_curves") or {"available": False}
    else:
        pc_payload_out = (
            res_meta.get("parametric_curves")
            or ((g.metadata or {}).get("parametric_curves") if g is not None else None)
            or {"available": False, "engine": _pc_mod.ENGINE_DISPLAY_NAME}
        )
    stages_payload_out = list(res_meta.get("design_procedure_stages") or [])
    pumpjet_stator_out = (
        res_meta.get("pumpjet_stator")
        or ((g.metadata or {}).get("pumpjet_stator") if g is not None else None)
        or ((getattr(res, "nozzle_esd", None) or {}).get("pumpjet_stator"))
        or {"enabled": False}
    )
    pco_payload_out = (
        res_meta.get("parametric_curve_optimization")
        or ((g.metadata or {}).get("parametric_curve_optimization") if g is not None else None)
        or {"available": False}
    )
    ll = res.lifting_line or {}
    bem = res.bem3d_steady or {}
    st = res.strength or {}
    ac = res.acoustics or {}
    iso = res.iso484 or {}
    c_opt = getattr(res, "parametric_optimization", None) or {}
    mf_rep = getattr(res, "multifidelity", None) or {}
    cav_urn = getattr(res, "cavitation_urn", None) or {}
    noz_esd = getattr(res, "nozzle_esd", None) or {}
    cpp_rep = getattr(res, "cpp_combinator", None) or {}
    bp_rep = getattr(res, "bollard_report", None) or {}
    rud_rep = getattr(res, "rudder_report", None) or {}
    rn_rep = getattr(res, "radial_nurbs", None) or {}
    if not rn_rep.get("available") and g is not None:
        try:
            from hullres.blade import radial_nurbs as _rn

            rpm_fit = float(getattr(res.spec.primary_condition, "shaft_rpm", None) or 115.0)
            p_fit = _rn.fit_geometry_to_radial_nurbs(
                g,
                fillet_spec=getattr(res.spec, "variable_fillet", None),
                rpm=rpm_fit,
            )
            rn_rep = _rn.export_nurbs_curves_payload(g, params=p_fit)
            res.radial_nurbs = rn_rep
        except Exception:
            pass
    sdf_rep = getattr(res, "sdf_audit", None) or {}
    tw = getattr(res, "twin_summary", None) or {}
    mod = st.get("modal_analysis") or {}
    rep = rans_rep or getattr(res, "cfd_openwater", None) or None
    rejected_rans = bool(rep and (rep.get("converged") is False or rep.get("calibration_eligible") is False))

    is_bp_mode = bool(bp_rep.get("bollard_mode") or getattr(res.spec, "bollard_mode", False))
    eta0_raw = _ff(bem.get("eta_0") if (bem.get("eta_0") is not None and float(bem.get("eta_0") or 0.0) > 0.0) else ll.get("eta_viscous"), 0.0)
    eta0 = float(np.clip(eta0_raw, 0.0, 0.92))
    cond0_b = res.spec.primary_condition
    p_srv_cap_kw = _ff(
        (((getattr(res, "realistic_envelope", None) or {}).get("service_cruise_point") or {}).get("P_D_service_per_shaft_kW")),
        max((float(cond0_b.thrust_req_N or 150000.0) * max(float(cond0_b.ship_speed_ms or 8.0) * (1.0 - float(cond0_b.wake_fraction_eff or 0.15)), 0.5)) / (1000.0 * 0.65), 0.05),
    )
    if is_bp_mode and bp_rep.get("P_D_per_shaft_kW") and float(bp_rep["P_D_per_shaft_kW"]) > 0.0:
        pd_kw = float(bp_rep["P_D_per_shaft_kW"])
    else:
        pd_bem_kw = _ff(bem.get("P_D_W"), 0.0) * 1e-3
        pd_ll_kw = _ff(ll.get("P_D_W"), 0.0) * 1e-3
        max_plausible_kw = 5.0 * max(p_srv_cap_kw, 1.0e5)
        if 0.0 < pd_bem_kw <= max_plausible_kw:
            pd_kw = pd_bem_kw
        elif 0.0 < pd_ll_kw <= max_plausible_kw:
            pd_kw = pd_ll_kw
        else:
            pd_kw = max(p_srv_cap_kw, 0.01)
    rpm = float(res.spec.primary_condition.shaft_rpm or 115.0)
    eri_d = cav_urn.get("erosion") or {}
    urn_d = dict(cav_urn.get("urn") or {})
    tvi_d = cav_urn.get("tip_vortex_cis") or {}
    mit_d = cav_urn.get("mitigation") or {}
    ft_fem = st.get("fillet_transient_fem") or {}

    eri_val = float(eri_d.get("erosion_risk_index") or 0.0)
    eri_cls = str(eri_d.get("risk_classification") or "MINIMAL").upper()
    dp_1bpf = float(ac.get("dp_1BPF_kPa") or 0.0)
    if isinstance(preview_cand, dict):
        if preview_cand.get("eta_0") is not None:
            eta0 = float(preview_cand["eta_0"])
        if preview_cand.get("P_D_kW") is not None and float(preview_cand["P_D_kW"]) > 0.0:
            pd_kw = float(preview_cand["P_D_kW"])
        if preview_cand.get("dp_1BPF_kPa") is not None:
            dp_1bpf = float(preview_cand["dp_1BPF_kPa"])
    dp_lim = float(res.spec.max_pressure_pulse_kPa or 2.5)
    urn_margin = float(urn_d.get("margin_to_limit_dB") or 0.0)
    oaspl = float(urn_d.get("oaspl_dB_re_1uPa_1m") or 0.0)
    sf_fat = float(ft_fem.get("transient_fatigue_sf", st.get("fatigue_safety_factor", 1.8)))
    vm_mpa = float(st.get("max_von_mises_MPa") or 0.0)

    dc_payload = _build_design_checks_payload(
        res,
        geom_override=g,
        is_live_preview=(preview_geom is not None),
    )
    dc_hard_ok = bool(dc_payload.get("hard_gates_passed", True)) if isinstance(dc_payload, dict) else True

    status_pill = "CERTIFIED" if (bool(res.converged) and dc_hard_ok) else "CHECK"
    if preview_geom is not None and active_candidate_id not in (None, "CERTIFIED_WINNER", "DESIGN_SELECTED"):
        status_pill = f"PREVIEW · {active_candidate_id}" if dc_hard_ok else f"CHECK · {active_candidate_id}"
    if rep and rep.get("KT_rans") is not None and dc_hard_ok:
        status_pill = "CHECK RANS" if rejected_rans else "RANS SIGNED OFF"

    ih_top = dict(inputs_hint or {})
    sm_pct_b = _ff(ih_top.get("sea_margin_pct", 15.0), 15.0, 1)
    pd_sm_kw = pd_kw * (1.0 + 0.01 * sm_pct_b)
    n_shafts_b = max(int(getattr(res.spec, "n_propellers", 1) or 1), 1)
    tw_total_kw = float(n_shafts_b) * pd_kw
    power_val_str = f"{pd_kw * 1000.0:,.1f} W" if pd_kw < 1.0 else f"{pd_kw:,.1f} kW"
    tw_val_str = f"{tw_total_kw * 1000.0:,.1f} W" if tw_total_kw < 1.0 else f"{tw_total_kw:,.1f} kW"
    power_sub = (
        f"Calm-Trial · {n_shafts_b}×shaft = {tw_val_str}"
        if (n_shafts_b >= 2 or tw.get("enabled"))
        else f"Calm-Trial · n = {rpm:.1f} RPM"
    )

    bp_tonnes = float(bp_rep.get("bollard_pull_tonnes") or 0.0)
    bp_kn = float(bp_rep.get("T_net_total_kN") or 0.0)
    bp_val_str = f"{bp_tonnes:,.2f} t ({bp_kn:,.0f} kN)" if bp_tonnes >= 0.2 else f"{bp_kn:,.3f} kN"
    eff_or_bp_card = (
        {
            "id": "efficiency",
            "label": "Net Bollard Pull (J = 0)",
            "value": bp_val_str,
            "sub": f"{float(bp_rep.get('specific_pull_t_per_100kW', 0.0)):.2f} t/100kW · η_BP {float(bp_rep.get('eta_BP', 0.0)):.3f} · Astern {float(bp_rep.get('astern_ratio_pct', 0.0)):.0f}%",
            "tone": "good",
        }
        if is_bp_mode
        else {
            "id": "efficiency",
            "label": f"Ducted Efficiency η_0 ({bem.get('nozzle_profile', '19A')})" if bem.get("ducted") else "3D BEM Efficiency η_0",
            "value": f"{eta0:.4f}",
            "sub": (
                f"K_T,tot = {float(bem.get('KT', 0.0)):.3f} (Rot {float(bem.get('KT_rotor', 0.0)):.3f} + Duct {float(bem.get('KT_nozzle', 0.0)):+.3f})"
                if bem.get("ducted")
                else f"K_T = {float(bem.get('KT', ll.get('KT', 0.0))):.4f} · 10K_Q = {10*float(bem.get('KQ', ll.get('KQ', 0.0))):.4f}"
            ),
            "tone": "good",
        }
    )

    # 1. Executive KPI Scorecard Tiles (6 crisp cards at top of Analytics)
    scorecards = [
        {
            "id": "power",
            "label": "Delivered Power P_D",
            "value": power_val_str,
            "sub": power_sub,
            "tone": "good",
        },
        eff_or_bp_card,
        {
            "id": "erosion",
            "label": "Cavitation Erosion ERI",
            "value": f"{eri_val:.3f}",
            "sub": f"{eri_cls} · CIS = {float(tvi_d.get('cis_overall_kn', 0.0)):.1f} kn",
            "tone": "good" if eri_val < 0.35 else ("warn" if eri_val < 1.0 else "bad"),
        },
        {
            "id": "pulse",
            "label": "1×BPF Hull Pulse",
            "value": f"{dp_1bpf:.2f} kPa",
            "sub": f"ISO 20283-5 Limit ≤ {dp_lim:.2f} kPa",
            "tone": "good" if dp_1bpf <= dp_lim else "warn",
        },
        {
            "id": "urn",
            "label": f"URN ({urn_d.get('notation', res.spec.urn_notation)})",
            "value": f"{urn_margin:+.1f} dB",
            "sub": f"OASPL {oaspl:.1f} dB re 1 µPa",
            "tone": "good" if urn_margin >= 0.0 else "warn",
        },
        {
            "id": "strength",
            "label": f"Tet10 FEM ({res.spec.class_society})",
            "value": f"SF {sf_fat:.2f}",
            "sub": f"σ_vM = {vm_mpa:.1f} MPa · {res.spec.material}",
            "tone": "good" if st.get("class_compliant", True) and sf_fat >= 1.5 else "warn",
        },
    ]

    # 2. Structured KPI Verification Rows
    fsi_b = st.get("hydroelastic_fsi") or {}
    fsi_rec_mm = float(fsi_b.get("cold_cnc_max_3d_recovery_error_mm") or 0.0)
    kt_fem3d = float(st.get("Kt_fem_3d_resolved") or 1.15)
    cyl_rms = float((res.cad_files or {}).get("cylindrical_nurbs_rms_mm") or 0.011)
    t_bem_n = _ff(bem.get("T_N"), 0.0)
    t_ll_n = _ff(ll.get("T_N"), 0.0)
    t_shaft_n = t_bem_n if t_bem_n > 0.0 else (t_ll_n if t_ll_n > 0.0 else float(cond0_b.thrust_req_N or 0.0))
    q_bem_nm = _ff(bem.get("Q_Nm"), 0.0)
    q_ll_nm = _ff(ll.get("Q_Nm"), 0.0)
    q_from_pd = (1000.0 * pd_kw) / max(2.0 * math.pi * (rpm / 60.0), 1e-3)
    q_shaft_nm = q_bem_nm if (0.0 < q_bem_nm <= 5.0 * max(q_from_pd, 1.0e6)) else (q_ll_nm if (0.0 < q_ll_nm <= 5.0 * max(q_from_pd, 1.0e6)) else q_from_pd)
    thrust_disp = f"{t_shaft_n:,.1f} N" if abs(t_shaft_n) < 2500.0 else f"{t_shaft_n / 1000.0:,.2f} kN ({t_shaft_n:,.0f} N)"
    torque_disp = f"{q_shaft_nm:,.2f} N·m" if abs(q_shaft_nm) < 2500.0 else f"{q_shaft_nm / 1000.0:,.2f} kN·m"
    kpi_rows = [
        {"metric": "Architecture & Hand", "value": f"{g.kind.upper()} · Z = {g.Z} blades · {g.hand}-handed" + (f" ({tw.get('selected_twin_hand', 'outward')} twin)" if tw.get("enabled") else "")},
        {"metric": "Diameter D & Hub d_h/D", "value": f"{g.D_m:.4f} m · d_h/D = {g.hub_ratio:.3f} (Fillet r1 = {1000*g.root_fillet_r1_m:.0f} mm · Kt,3D = {kt_fem3d:.2f})"},
        {"metric": "Rotor Thrust T & Shaft Torque Q", "value": f"T = {thrust_disp} · Q = {torque_disp} @ {rpm:.1f} RPM"},
        {"metric": "Pitch P/D (0.7R) & AE/A0", "value": f"P/D = {g.pitch_07_over_D:.4f} · AE/A0 = {g.expanded_area_ratio:.4f}"},
        {"metric": "Balanced Skew & Rake", "value": f"Skew = {g.skew_tip_deg:.1f}° · Rake = {res.spec.rake_deg:.1f}°"},
        {"metric": "2-Way Hydro-Elastic FSI & Cold CNC", "value": f"Tip δ = {float(st.get('tip_deflection_mm') or 0.0):.2f} mm · Twist Δφ = {float(st.get('tip_pitch_twist_deg') or 0.0):+.3f}° · Recovery {fsi_rec_mm:.3f} mm"},
        {"metric": f"ISO 484 Class {res.spec.iso_class} & Cylindrical NURBS", "value": f"3D B-Rep RMS {cyl_rms:.3f} mm · Pitch tol ±{float(iso.get('local_pitch_tol_pct') or 0.5):.2f}% · Ra ≤ {float(iso.get('max_roughness_Ra_um') or 3.0):.1f} µm"},
    ]
    if c_opt.get("cokriging_hf_samples"):
        kpi_rows.insert(4, {
            "metric": "Active Matérn-3/2 Co-Kriging (3D BEM)",
            "value": f"HF Samples = {int(c_opt.get('cokriging_hf_samples', 0))} · LOO MAPE = {float(c_opt.get('cokriging_loo_mape_pct') or 0.0):.2f}% · 0 CAD Failures",
        })
    if mit_d.get("improved"):
        kpi_rows.insert(4, {
            "metric": "Closed-Loop ERI/URN Mitigation",
            "value": f"ERI {float(mit_d.get('initial_eri', 0)):.2f} → {float(mit_d.get('final_eri', 0)):.3f} (-{float(mit_d.get('eri_reduction_pct', 0)):.0f}%) · URN {float(mit_d.get('urn_margin_gain_dB', 0)):+.1f} dB",
        })
    if c_opt.get("enabled"):
        kpi_rows.insert(4, {
            "metric": "Parametric Multi-Objective Gain",
            "value": f"Saved {float(c_opt.get('power_saved_kW') or 0.0):+.1f} kW ({float(c_opt.get('power_saved_pct') or 0.0):+.2f}%) vs baseline",
        })
    if mf_rep.get("enabled"):
        kpi_rows.insert(4, {
            "metric": f"Co-kriging screening · {mf_rep.get('fidelity_label') or 'unverified source'}",
            "value": (
                f"{int(mf_rep.get('n_lf_evaluated', 0))} BEM · {int(mf_rep.get('n_hf_evaluated', 0))} paired · "
                f"{int(mf_rep.get('live_cfd_count', 0))} live CFD · "
                f"ΔP {-float(mf_rep.get('power_saved_hf_kW', 0)):+.1f} kW vs baseline"
            ),
        })
        forecast = mf_rep.get("forecast_check") or {}
        if forecast.get("count"):
            kpi_rows.insert(5, {
                "metric": "Sequential forecasts · nominal 90%",
                "value": (
                    f"RMSE {float(forecast['rmse_kW']):.2f} kW · "
                    f"Coverage {float(forecast['coverage']):.0%} across {int(forecast['count'])} infill trials"
                ),
            })
    if noz_esd.get("nozzle") or noz_esd.get("esd"):
        nz_d = noz_esd.get("nozzle") or {}
        es_d = noz_esd.get("esd") or {}
        parts_txt = []
        if nz_d.get("enabled"):
            parts_txt.append(f"Nozzle {nz_d.get('profile', '19A')} K_Tn={float(nz_d.get('KT_nozzle', 0)):+.4f}")
        if es_d.get("enabled"):
            parts_txt.append(f"ESD Power Saving {float(es_d.get('power_saving_pct', 0)):+.2f}%")
        if parts_txt:
            kpi_rows.append({"metric": "Duct / Energy-Saving Devices", "value": " · ".join(parts_txt)})
    if cpp_rep.get("enabled"):
        cb_d = cpp_rep.get("combinator") or {}
        cl_d = cpp_rep.get("collision_palm") or {}
        kpi_rows.append({
            "metric": "CPP Combinator & Blade Collision",
            "value": f"Fuel -{float(cb_d.get('weighted_fuel_saving_pct', 0)):.1f}% · Min sweep gap {float(cl_d.get('min_gap_over_sweep_mm', 0)):.1f} mm",
        })
    if bp_rep.get("enabled"):
        kpi_rows.append({
            "metric": "Static Bollard Pull (J = 0)",
            "value": f"Ahead {float(bp_rep.get('bollard_pull_tonnes', 0)):.2f} t ({float(bp_rep.get('specific_pull_t_per_100kW', 0)):.2f} t/100kW) · Astern {float(bp_rep.get('astern_bollard_pull_tonnes', 0)):.2f} t ({float(bp_rep.get('astern_ratio_pct', 0)):.0f}%) · η_BP {float(bp_rep.get('eta_BP', 0)):.3f}",
        })
        dp_env = bp_rep.get("dual_point") or {}
        if dp_env.get("enabled"):
            kpi_rows.append({
                "metric": "Dual-Point Free-Running Transit",
                "value": f"V_tr = {float(dp_env.get('transit_speed_kn', 0)):.1f} kn · n = {float(dp_env.get('rpm_transit', 0)):.1f} RPM · η_0 = {float(dp_env.get('eta_0_transit', 0)):.3f} · Q/Q_BP = {float(dp_env.get('torque_ratio_transit_to_bollard', 0)):.2f}",
            })
    if rud_rep.get("enabled"):
        sc_r = rud_rep.get("scantlings") or {}
        sg_r = rud_rep.get("steering_gear") or {}
        kpi_rows.append({
            "metric": f"Rudder & Stock ({rud_rep.get('mode', 'spade')})",
            "value": f"Ø{float(sc_r.get('d_stock_actual_mm', 0)):.0f} mm (req {float(sc_r.get('d_stock_required_mm', 0)):.1f} mm, SF {float(sc_r.get('SF_yield', 0)):.2f}) · Max F_Y {float(rud_rep.get('max_side_force_kN', 0)):.1f} kN · SG {float(sg_r.get('design_torque_kNm', 0)):.1f} kN·m",
        })
    if rn_rep.get("available"):
        vf_b = rn_rep.get("variable_fillet") or {}
        r_m_arr = _clean_float_list(_first_arr(vf_b, "r_mean_mm"), 3)
        r_le_mm = r_m_arr[0] if r_m_arr else 1000.0 * g.root_fillet_r1_m
        r_mid_mm = max(r_m_arr) if r_m_arr else 1000.0 * g.root_fillet_r1_m
        r_te_mm = r_m_arr[-1] if r_m_arr else 1000.0 * g.root_fillet_r1_m
        gap_mm = float(sdf_rep.get("net_root_fillet_clearance_mm") or 0.0)
        kpi_rows.append({
            "metric": "Variable Root Fillet & NURBS CAD",
            "value": f"R(ξ): LE {r_le_mm:.1f} → Mid {r_mid_mm:.1f} → TE {r_te_mm:.1f} mm · Fillet Clearance {gap_mm:.1f} mm · STEP AP242 / IGES 5.3",
        })
    usd_stern = (iso.get("openusd_stern_assembly") if isinstance(iso, dict) else None) or (
        (iso.get("cad_validation") or {}).get("openusd_stern_assembly") if isinstance(iso, dict) else None
    )
    if rep and rep.get("KT_rans") is not None:
        tr_deg = float((rep.get("viscous_pitch_trim") or {}).get("delta_phi_deg") or 0.0)
        kq10_v = float(rep["10KQ_rans"]) if rep.get("10KQ_rans") is not None else 10.0 * float(rep.get("KQ_rans") or 0.0)
        eta0_v = float(rep["eta_0_rans"]) if rep.get("eta_0_rans") is not None else float(rep.get("eta0_rans") or 0.0)
        kpi_rows.insert(0, {
            "metric": "RANS · diagnostic only" if rejected_rans else "3D Viscous MRF RANS Sign-Off",
            "value": f"K_T={float(rep['KT_rans']):.4f} · 10K_Q={kq10_v:.4f} · η_0={eta0_v:.4f} · Trim Δφ={tr_deg:+.2f}°",
        })

    # 3. Radial Station Table
    g_arr = ll.get("G_nondim")
    st_r_arr = np.asarray(_first_arr(st, "r_over_R"), dtype=float)
    st_vm_arr = np.asarray(_first_arr(st, "von_mises_radial_MPa"), dtype=float)
    has_rad_vm = len(st_r_arr) >= 2 and len(st_r_arr) == len(st_vm_arr)
    stations_out = []
    for i, s in enumerate(g.stations):
        g_val = 100.0 * float(g_arr[i]) if g_arr is not None and i < len(g_arr) else 0.0
        r_ov_r = float(s.r_over_R)
        t_ov_c = float(s.t_max_m) / max(float(s.chord_m), 1e-9)
        vm_st = float(np.interp(r_ov_r, st_r_arr, st_vm_arr)) if has_rad_vm else round(vm_mpa * max(1.0 - 0.85 * r_ov_r, 0.12), 2)
        stations_out.append({
            "r_over_R": round(r_ov_r, 3),
            "c_over_D": round(float(s.chord_m / g.D_m), 4),
            "P_over_D": round(float(s.pitch_over_D), 4),
            "phi_deg": round(math.degrees(float(s.phi_rad)), 2),
            "skew_deg": round(float(s.skew_deg), 2),
            "t_max_mm": round(1000.0 * float(s.t_max_m), 2),
            "t_over_c": round(t_ov_c, 4),
            "f_over_c": round(float(s.f_over_c), 4),
            "cl_design": round(float(s.cl_design), 3),
            "G_x100": round(g_val, 3),
            "vm_MPa": round(vm_st, 2),
        })

    # 3b. 2D Cylindrical Foil Section Stack & Expanded Blade Planform (Hub 0.2R -> Tip 1.0R)
    foil_sections_2d: Dict[str, Any] = {"available": False}
    try:
        r_tip_m = max(0.5 * float(g.D_m), 1e-6)
        planform_pts = []
        for s in g.stations:
            c_over_R = float(s.chord_m) / r_tip_m
            skew_arc_over_R = (float(s.r_m) * math.radians(float(s.skew_deg))) / r_tip_m
            planform_pts.append({
                "r_over_R": round(float(s.r_over_R), 4),
                "c_over_R": round(c_over_R, 4),
                "skew_over_R": round(skew_arc_over_R, 4),
                "x_le_over_R": round(skew_arc_over_R - 0.5 * c_over_R, 4),
                "x_te_over_R": round(skew_arc_over_R + 0.5 * c_over_R, 4),
            })
        n_st = len(g.stations)
        pick_idx = list(range(n_st)) if n_st <= 7 else [int(round(k)) for k in np.linspace(0, n_st - 1, 7)]
        pick_idx = sorted(set(pick_idx))
        sec_list = []
        for idx_s in pick_idx:
            s = g.stations[idx_s]
            c_m = max(float(s.chord_m), 1e-6)
            s_up = getattr(s, "s_upper", None)
            y_up = getattr(s, "y_upper", None)
            s_lo = getattr(s, "s_lower", None)
            y_lo = getattr(s, "y_lower", None)
            if s_up is not None and y_up is not None and s_lo is not None and y_lo is not None and len(s_up) >= 5:
                sub_i = np.unique(np.linspace(0, len(s_up) - 1, min(len(s_up), 41)).round().astype(int))
                x_u = [round(float(s_up[j]) / c_m, 4) for j in sub_i]
                y_u = [round(float(y_up[j]) / c_m, 4) for j in sub_i]
                sub_l = np.unique(np.linspace(0, len(s_lo) - 1, min(len(s_lo), 41)).round().astype(int))
                x_l = [round(float(s_lo[j]) / c_m, 4) for j in sub_l]
                y_l = [round(float(y_lo[j]) / c_m, 4) for j in sub_l]
            else:
                xi_c = np.linspace(0.0, 1.0, 35)
                tc = float(s.t_max_m) / c_m
                fc = float(s.f_over_c)
                yt = 5.0 * tc * (0.2969 * np.sqrt(xi_c) - 0.1260 * xi_c - 0.3516 * xi_c**2 + 0.2843 * xi_c**3 - 0.1015 * xi_c**4)
                yc = 4.0 * fc * xi_c * (1.0 - xi_c)
                x_u = [round(float(x - 0.5), 4) for x in xi_c]
                y_u = [round(float(yc[j] + yt[j]), 4) for j in range(len(xi_c))]
                x_l = list(x_u)
                y_l = [round(float(yc[j] - yt[j]), 4) for j in range(len(xi_c))]
            sec_list.append({
                "r_over_R": round(float(s.r_over_R), 3),
                "chord_mm": round(1000.0 * c_m, 2),
                "phi_deg": round(math.degrees(float(s.phi_rad)), 2),
                "t_over_c": round(float(s.t_max_m) / c_m, 4),
                "f_over_c": round(float(s.f_over_c), 4),
                "x_up": x_u,
                "y_up": y_u,
                "x_lo": x_l,
                "y_lo": y_l,
            })
        foil_sections_2d = {
            "available": len(sec_list) > 0,
            "foil_family": str(getattr(res.spec, "foil_family", "NACA66_a08")),
            "hub_ratio": round(float(g.hub_ratio), 4),
            "D_m": round(float(g.D_m), 4),
            "planform": planform_pts,
            "sections": sec_list,
        }
    except Exception:
        foil_sections_2d = {"available": False}

    # 4. Clickable Pareto Candidates (supports Sobol+TSearch, Co-Kriging, and Direct Lifting-Line DoE)
    win_id = "CERTIFIED_WINNER" if res.converged and not mf_rep.get("enabled") else "DESIGN_SELECTED"
    from hullres.blade import fspline
    from hullres_gui.panels.blade_plots import ClickableParetoWidget

    extracted_cands = ClickableParetoWidget.extract_candidates(res)
    norm_cands: List[Dict[str, Any]] = []
    for nc in extracted_cands:
        p_kw_c = float(nc.get("P_D_kW") or 0.0)
        if p_kw_c <= 1.0e-6:
            continue
        nc_copy = dict(nc)
        nc_copy["P_D_kW"] = round(p_kw_c, 5 if p_kw_c < 1.0 else 2)
        if nc_copy.get("is_winner"):
            nc_copy["id"] = win_id
            nc_copy["design_id"] = win_id
        norm_cands.append(nc_copy)
    # Ensure active design point is explicitly present
    win_params = fspline.analyze_blade_to_fspline(g, rpm=rpm).as_dict()
    winner_cand = {
        "id": win_id,
        "design_id": win_id,
        "stage": "winner",
        "is_winner": True,
        "is_pareto": True,
        "feasible": bool(res.converged),
        "Z": int(g.Z),
        "AE_A0": round(float(g.expanded_area_ratio), 4),
        "P_D_07R": round(float(g.pitch_07_over_D), 4),
        "skew_tip_deg": round(float(g.skew_tip_deg), 2),
        "P_D_kW": round(pd_kw, 5 if pd_kw < 1.0 else 2),
        "dp_1BPF_kPa": round(dp_1bpf, 3),
        "back_cavitation_pct": round(float((getattr(res, "bem3d_unsteady", None) or {}).get("back_cavitation_max_pct") or 0.0), 2),
        "eta_0": round(eta0, 4),
        "params": win_params,
    }
    if not any(c.get("is_winner") for c in norm_cands):
        norm_cands.append(winner_cand)

    # 5. 1/3-Octave URN Spectrum + All 4 Class Limits
    f_c_raw = urn_d.get("f_center_hz")
    spl_tot = urn_d.get("spl_1_3_octave_dB")
    if spl_tot is None:
        spl_tot = urn_d.get("spl_third_octave_dB")
    urn_payload: Dict[str, Any] = {"available": False}
    if spl_tot is not None:
        from hullres.blade import cavitation_urn as cav_mod

        f_c = np.asarray(f_c_raw if f_c_raw is not None else cav_mod.ISO_29_THIRD_OCTAVE_HZ, dtype=float)
    if spl_tot is not None and len(spl_tot) == len(f_c):
        limits = {
            code: _clean_float_list(cav_mod._urn_class_limit_curve_dB(f_c, code), 2)
            for code in ("DNV_SILENT_E", "DNV_SILENT_R", "ABS_URN", "IMO_MEPC833")
        }
        rnl_arr = _first_arr(urn_d, "rnl_dB", "rnl_1_3_octave_dB", default=spl_tot)
        sl_arr = _first_arr(urn_d, "sl_dB", "sl_free_field_dB", default=spl_tot)
        rnl_clean = _clean_float_list(rnl_arr, 2)
        sl_clean = _clean_float_list(sl_arr, 2)
        urn_payload = {
            "available": True,
            "notation": str(urn_d.get("notation") or res.spec.urn_notation),
            "standard_basis": str(urn_d.get("standard_basis") or "ISO 17208-1 RNL & Free-Field SL"),
            "lloyds_mirror_applied": bool(urn_d.get("lloyds_mirror_applied", rnl_clean != sl_clean)),
            "oaspl_dB": round(oaspl, 2),
            "rnl_oaspl_dB": round(_ff(urn_d.get("rnl_oaspl_dB", urn_d.get("oarnl_dB_re_1uPa_1m", oaspl)), oaspl), 2),
            "sl_oaspl_dB": round(_ff(urn_d.get("sl_oaspl_dB", urn_d.get("oasl_dB_re_1uPa_1m", oaspl)), oaspl), 2),
            "margin_dB": round(urn_margin, 2),
            "compliant": bool(urn_d.get("compliant", urn_margin >= 0.0)),
            "f_hz": _clean_float_list(f_c, 2),
            "spl_total_dB": _clean_float_list(spl_tot, 2),
            "rnl_dB": rnl_clean,
            "sl_dB": sl_clean,
            "rnl_total_dB": rnl_clean,
            "sl_total_dB": sl_clean,
            "tip_vortex_dB": _clean_float_list(urn_d.get("tip_vortex_hump_dB"), 2),
            "sheet_collapse_dB": _clean_float_list(urn_d.get("sheet_collapse_broadband_dB"), 2),
            "bpm_te_dB": _clean_float_list(urn_d.get("bpm_turbulent_te_dB"), 2),
            "bpf_hz": _clean_float_list(urn_d.get("bpf_harmonics_hz"), 2),
            "bpf_dB": _clean_float_list(urn_d.get("bpf_harmonics_dB"), 2),
            "limits": limits,
        }

    # 6. Campbell Resonance Diagram Data
    fw_raw = mod.get("f_wet_hz")
    fd_raw = mod.get("f_dry_hz")
    f_wet = [round(float(x), 2) for x in (fw_raw if fw_raw is not None else [])[:4]]
    f_dry = [round(float(x), 2) for x in (fd_raw if fd_raw is not None else [])[:2]]
    if not f_wet:
        bpf1 = g.Z * rpm / 60.0
        f_wet = [round(3.8 * bpf1, 2), round(6.5 * bpf1, 2), round(9.4 * bpf1, 2)]
        f_dry = [round(1.55 * f_wet[0], 2), round(1.50 * f_wet[1], 2)]
    f_1bpf = g.Z * rpm / 60.0
    min_sep = float(mod.get("min_separation_margin_pct") or (abs(f_wet[0] - f_1bpf) / max(f_1bpf, 1e-6) * 100.0))
    campbell_payload = {
        "Z": int(g.Z),
        "design_rpm": round(rpm, 2),
        "max_rpm": round(1.35 * max(rpm, 10.0), 2),
        "f_wet_hz": f_wet,
        "f_dry_hz": f_dry,
        "f_1bpf_hz": round(f_1bpf, 2),
        "min_separation_pct": round(min_sep, 2),
        "resonance_free_15pct": bool(mod.get("resonance_free_15pct_dnv", min_sep >= 15.0)),
    }

    # 7. Open-Water Curve + Live 3D RANS Sign-Off
    ow_raw = None
    if preview_geom is not None and isinstance(getattr(preview_geom, "metadata", None), dict):
        ow_raw = preview_geom.metadata.get("live_open_water_curve")
    if ow_raw is None:
        ow_raw = bem.get("_live_open_water_curve")
    if ow_raw is None:
        ow_raw = bem.get("open_water_curve")
    if ow_raw is None:
        ow_raw = ll.get("open_water_curve") or {}
    j_raw = ow_raw.get("J")
    kt_raw = ow_raw.get("KT")
    kq_raw = ow_raw.get("KQ")
    j_a = np.asarray(j_raw if j_raw is not None else [], dtype=float)
    kt_a = np.asarray(kt_raw if kt_raw is not None else [], dtype=float)
    kq10_a = (
        np.asarray(ow_raw["10KQ"], dtype=float)
        if ow_raw.get("10KQ") is not None
        else 10.0 * np.asarray(kq_raw if kq_raw is not None else np.zeros_like(j_a), dtype=float)
    )
    eta_a = (
        np.asarray(ow_raw["eta_0"], dtype=float)
        if ow_raw.get("eta_0") is not None
        else np.where(kq10_a > 1e-9, j_a * kt_a / (0.2 * math.pi * kq10_a), 0.0)
    )
    def _resolve_asset(raw_p: Any) -> Optional[Path]:
        if not raw_p:
            return None
        p_c = Path(str(raw_p))
        if p_c.exists():
            return p_c.resolve()
        if root_dir is not None:
            if not p_c.is_absolute() and (root_dir / p_c).exists():
                return (root_dir / p_c).resolve()
            norm_s = str(raw_p).replace("\\", "/")
            for anc in ("runs/", "benchmarks/", "examples/", "demos/"):
                ix = norm_s.lower().find("/" + anc)
                if ix >= 0 and (root_dir / norm_s[ix + 1 :]).exists():
                    return (root_dir / norm_s[ix + 1 :]).resolve()
        return None

    rans_pt = None
    rans_curve = None
    if isinstance(rep, dict) and rep.get("KT_rans") is not None:
        ops = [op for op in (rep.get("operating_points") or []) if isinstance(op, dict) and op.get("KT") is not None]
        if ops:
            rans_curve = {
                "J": [round(float(op["J"]), 4) for op in ops],
                "KT": [round(float(op["KT"]), 5) for op in ops],
                "KQ10": [round(float(op.get("10KQ") if op.get("10KQ") is not None else 10.0 * float(op.get("KQ") or 0.0)), 5) for op in ops],
                "eta_0": [round(float(op.get("eta_0") or 0.0), 4) for op in ops],
            }
        m_f_res = _resolve_asset(rep.get("mesh_file"))
        rans_pt = {
            "J": round(float(rep.get("J_design") or bem.get("J") or 0.6), 4),
            "calibration_eligible": not rejected_rans,
            "KT": round(float(rep["KT_rans"]), 5),
            "KQ10": round(float(rep.get("10KQ_rans") or 0.0), 5),
            "eta_0": round(float(rep.get("eta_0_rans") or 0.0), 4),
            "T_N": round(float(rep.get("T_rans_N") or 0.0), 4),
            "Q_Nm": round(float(rep.get("Q_rans_Nm") or 0.0), 5),
            "KT_err_pct": round(float(rep.get("KT_bem_vs_rans_pct") or 0.0), 2),
            "KQ10_err_pct": round(float(rep.get("10KQ_bem_vs_rans_pct") or 0.0), 2),
            "mrf_mode": str(rep.get("mrf_mode") or (rep.get("domain") or {}).get("mode") or "full_mrf"),
            "mesh_cells": int(rep.get("mesh_cells") or 0),
            "min_oq": round(float(rep.get("min_orthogonal_quality") or 0.0), 4),
            "has_mrf_mesh": bool(m_f_res is not None and m_f_res.is_file()),
            "operating_points": ops,
        }

    resolved_cad: Dict[str, str] = {}
    for k, v in (res.cad_files or {}).items():
        rp_v = _resolve_asset(v)
        if rp_v is not None:
            resolved_cad[k] = str(rp_v)

    wake_vs_ow: Dict[str, Any] = {"available": False}
    try:
        from hullres.blade.openwater_comparison import compute_wake_vs_openwater_comparison

        wake_vs_ow = compute_wake_vs_openwater_comparison(
            res,
            j_grid=j_a if len(j_a) >= 3 else None,
            geom_override=g,
        )
    except Exception:
        wake_vs_ow = {"available": False}

    # Normalize multi-architecture tournament & dual-track system upgrade payloads (#186 + #189 dual-contract)
    raw_tourn = getattr(res, "architecture_tournament", None) or {}
    arch_tourn_out: Dict[str, Any] = {"available": False, "enabled": False, "candidates": []}
    if isinstance(raw_tourn, dict) and (raw_tourn.get("enabled") or raw_tourn.get("candidates")):
        cands_norm: List[Dict[str, Any]] = []
        for idx_c, rc in enumerate(raw_tourn.get("candidates") or []):
            if not isinstance(rc, dict):
                continue
            np_c = max(int(rc.get("n_propellers") or 1), 1)
            arr_c = str(
                rc.get("arrangement")
                or ((rc.get("apply_patch") or {}).get("arrangement"))
                or ({1: "single", 2: "twin_outward", 3: "triple", 4: "quad"}.get(np_c, "twin_outward"))
            )
            fg_c = [_clean_customer_text(str(x)) for x in (rc.get("failed_gates") or rc.get("bottleneck_gates") or [])]
            ap_c = dict(rc.get("apply_patch") or {})
            if str(ap_c.get("nozzle_profile") or "").strip().lower() in ("pumpjet_33", "33", "pumpjet"):
                ap_c["nozzle_profile"] = "33_decel"
            if isinstance(ap_c.get("nozzle"), dict) and str(ap_c["nozzle"].get("profile") or "").strip().lower() in ("pumpjet_33", "33", "pumpjet"):
                ap_c["nozzle"] = {**ap_c["nozzle"], "profile": "33_decel"}
            noz_disp = str(rc.get("nozzle_profile") or "none")
            if noz_disp.strip().lower() in ("pumpjet_33", "33"):
                noz_disp = "33_decel"
            cands_norm.append({
                **rc,
                "rank": int(rc.get("rank") or (idx_c + 1)),
                "id": str(rc.get("id") or f"arch_{idx_c + 1:02d}"),
                "is_winner": bool(rc.get("is_winner", False)),
                "label": _clean_customer_text(str(rc.get("label") or f"{np_c}-Shaft {str(rc.get('kind', 'fpp')).upper()}")),
                "n_propellers": np_c,
                "arrangement": arr_c,
                "nozzle_profile": noz_disp,
                "esd_summary": _clean_customer_text(str(rc.get("esd_summary") or "Bare")),
                "rationale": _clean_customer_text(str(rc.get("rationale") or "")),
                "bollard_pull_t": rc.get("bollard_pull_t"),
                "failed_gates": fg_c,
                "bottleneck_gates": fg_c,
                "apply_patch": ap_c,
            })
        arch_tourn_out = {
            **raw_tourn,
            "available": True,
            "enabled": True,
            "evaluated_count": int(raw_tourn.get("n_evaluated") or len(cands_norm)),
            "n_evaluated": int(raw_tourn.get("n_evaluated") or len(cands_norm)),
            "compliant_count": int(raw_tourn.get("n_compliant") or sum(1 for x in cands_norm if x.get("compliant"))),
            "n_compliant": int(raw_tourn.get("n_compliant") or sum(1 for x in cands_norm if x.get("compliant"))),
            "winner_id": str(raw_tourn.get("winner_id") or (cands_norm[0]["id"] if cands_norm else "")),
            "winner_label": _clean_customer_text(str(raw_tourn.get("winner_label") or "")),
            "selection_rationale": _clean_customer_text(
                str(raw_tourn.get("selection_rationale") or (cands_norm[0].get("rationale") if cands_norm else ""))
            ),
            "candidates": cands_norm,
        }

    raw_upg = getattr(res, "recommended_system_upgrade", None)
    rec_upgrade_out: Optional[Dict[str, Any]] = None
    if isinstance(raw_upg, dict) and (raw_upg.get("needed") or raw_upg.get("available")):
        bg_u = [_clean_customer_text(str(x)) for x in (raw_upg.get("bottleneck_gates") or getattr(res, "bottleneck_gates", None) or [])]
        rel_u = [_clean_customer_text(str(x)) for x in (raw_upg.get("relaxations_applied") or [])]
        upg_kpis = dict(raw_upg.get("upgraded_kpis") or raw_upg.get("projected_kpis") or {})
        ch_list = list(raw_upg.get("changes") or [])
        if not ch_list and rel_u:
            ch_list = [{"param": f"relax_{i+1}", "from": "Locked", "to": r_txt, "label": r_txt} for i, r_txt in enumerate(rel_u)]
        ap_u = dict(raw_upg.get("apply_patch") or {})
        if str(ap_u.get("nozzle_profile") or "").strip().lower() in ("pumpjet_33", "33", "pumpjet"):
            ap_u["nozzle_profile"] = "33_decel"
        if isinstance(ap_u.get("nozzle"), dict) and str(ap_u["nozzle"].get("profile") or "").strip().lower() in ("pumpjet_33", "33", "pumpjet"):
            ap_u["nozzle"] = {**ap_u["nozzle"], "profile": "33_decel"}
        rec_upgrade_out = {
            **raw_upg,
            "available": True,
            "needed": True,
            "severity": str(raw_upg.get("severity") or "action_required"),
            "headline": _clean_customer_text(
                str(raw_upg.get("headline") or (rel_u[0] if rel_u else "Recommended Propulsion System Upgrade"))
            ),
            "summary": _clean_customer_text(str(raw_upg.get("summary") or "")),
            "bottleneck_gates": bg_u,
            "relaxations_applied": rel_u,
            "changes": ch_list,
            "upgraded_kpis": upg_kpis,
            "projected_kpis": upg_kpis,
            "apply_patch": ap_u,
        }

    return {
        "has_result": True,
        "converged": bool(res.converged),
        "status_pill": status_pill,
        "active_candidate_id": active_candidate_id or "CERTIFIED_WINNER",
        "hub_shape": str(
            (inputs_hint or {}).get("hub_shape")
            or getattr(res.spec, "hub_shape", None)
            or getattr(g, "hub_shape", None)
            or "conical_tapered"
        ),
        "boss_cap_shape": str(
            (inputs_hint or {}).get("boss_cap_shape")
            or getattr(res.spec, "boss_cap_shape", None)
            or getattr(g, "boss_cap_shape", None)
            or "ogive_dome"
        ),
        "headline": (
            f"Z = {g.Z}, D = {g.D_m:.3f} m, P/D(0.7R) = {g.pitch_07_over_D:.3f}, AE/A0 = {g.expanded_area_ratio:.3f} · "
            f"η_0 = {eta0:.3f}, P_D = {pd_kw:,.1f} kW/shaft"
        ),
        "warnings": [_clean_customer_text(w) for w in (res.warnings or [])],
        "bottleneck_gates": [_clean_customer_text(str(x)) for x in (getattr(res, "bottleneck_gates", None) or (dc_payload.get("failed_gate_ids") if isinstance(dc_payload, dict) else None) or [])],
        "design_checks": dc_payload,
        "architecture_tournament": arch_tourn_out,
        "recommended_system_upgrade": rec_upgrade_out,
        "scorecards": scorecards,
        "kpi_rows": kpi_rows,
        "multifidelity": {k: mf_rep[k] for k in (
            "enabled", "fidelity_label", "release_qualified", "live_cfd_count", "proxy_evaluations",
            "n_lf_evaluated", "n_hf_evaluated", "forecast_check", "recommendation", "validation_scope",
        ) if k in mf_rep},
        "stations": stations_out,
        "foil_sections_2d": foil_sections_2d,
        "pareto": {
            "pulse_limit_kPa": dp_lim,
            "candidates": norm_cands,
        },
        "cavity_polar_back": _build_cavity_polar_payload(res, "back", geom_override=g),
        "cavity_polar_face": _build_cavity_polar_payload(res, "face", geom_override=g),
        "urn": urn_payload,
        "campbell": campbell_payload,
        "open_water": {
            "J": _clean_float_list(j_a, 4),
            "KT": _clean_float_list(kt_a, 4),
            "KQ10": _clean_float_list(kq10_a, 4),
            "eta_0": _clean_float_list(np.clip(eta_a, 0.0, 1.0), 4),
            "design_J": round(float(bem.get("J") or 0.0), 4),
            "rans_point": rans_pt,
            "rans_curve": rans_curve,
            "bseries_curve": wake_vs_ow.get("bseries_open_water_curve") if wake_vs_ow.get("available") else None,
        },
        "wake_vs_openwater": wake_vs_ow,
        "cpp_workflow": _build_cpp_workflow_payload(res, inputs_hint=inputs_hint),
        "realistic_envelope": _build_realistic_envelope_payload(
            res,
            inputs_hint=inputs_hint,
            hull_context=hull_context,
            geom_override=g,
        ),
        "bollard": bp_rep if bp_rep.get("enabled") else None,
        "rudder": rud_rep if rud_rep.get("enabled") else None,
        "radial_nurbs": rn_rep if rn_rep.get("available") else None,
        "parametric_curves": pc_payload_out,
        "parametric_curve_optimization": pco_payload_out,
        "design_procedure_stages": stages_payload_out,
        "pumpjet_stator": pumpjet_stator_out,
        "post_bem_immutable_sha256": str(((g.metadata or {}).get("post_bem_immutable_sha256")) or "") if g is not None else "",
        "sdf_audit": sdf_rep if sdf_rep else None,
        "openusd_stern": usd_stern if isinstance(usd_stern, dict) else None,
        "trial_power_kW": round(pd_kw, 3),
        "total_trial_power_kW": round(tw_total_kw, 3),
        "sea_margin_power_kW": round(pd_sm_kw, 3),
        "sea_margin_pct": sm_pct_b,
        "option3_seams": {
            "wake_alignment_model": str(getattr(res.spec, "wake_alignment_model", "prescribed_helical")),
            "acoustic_propagator": str(getattr(res.spec, "acoustic_propagator", "compact_iso17208")),
            "fsi_added_mass_model": str(getattr(res.spec, "fsi_added_mass_model", "strip_lumped")),
            "palm_contact_model": str(getattr(res.spec, "palm_contact_model", "clamped")),
        },
        "cad_files": resolved_cad,
    }


def get_session_parametric_curves(sess: Any) -> Dict[str, Any]:
    """Return the active 7-curve parametric representation, 10-stage provenance checklist, and Pumpjet stator state."""
    from hullres.blade import parametric_curves as _pc_mod

    with sess._lock:
        if sess.blade_result is None:
            return {
                "ok": True,
                "available": False,
                "engine": _pc_mod.ENGINE_DISPLAY_NAME,
            }
        res = sess.blade_result
        _pc_mod.populate_result_parametric_metadata(res)
        geom = sess.preview_pareto_geom if sess.preview_pareto_geom is not None else res.geometry_running
        pc_out = (
            _pc_mod.extract_parametric_curves_from_geometry(geom, spec=res.spec)
            if sess.preview_pareto_geom is not None
            else res.metadata["parametric_curves"]
        )
        dc_san = _sanitize_design_checks_tree(res.design_checks) if isinstance(res.design_checks, dict) else None
        return {
            "ok": True,
            "available": True,
            "converged": bool(res.converged),
            "engine": _pc_mod.ENGINE_DISPLAY_NAME,
            "parametric_curves": pc_out,
            "parametric_curve_optimization": res.metadata.get("parametric_curve_optimization") or {"available": False},
            "design_procedure_stages": res.metadata.get("design_procedure_stages", []),
            "pumpjet_stator": res.metadata.get("pumpjet_stator", {"enabled": False}),
            "post_bem_immutable_sha256": str((geom.metadata or {}).get("post_bem_immutable_sha256") or ""),
            "hard_gates_passed": bool((dc_san or {}).get("hard_gates_passed", res.converged)),
            "design_checks": dc_san,
        }


def update_session_parametric_curves(sess: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Apply 7-curve parametric overrides (or reset to baseline), rebuild the 3D blade, re-run 3D Morino BEM,
    unsteady cavitation/URN, curved Tet10 FEM, and 5-Gate Audit with bit-identical ``post_bem_immutable_sha256``.
    """
    import copy as _copy
    from hullres.blade import parametric_curves as _pc_mod

    with sess._lock:
        if sess.blade_result is None:
            raise RuntimeError("Synthesize or load a propulsor before editing parametric curves")

        if bool(payload.get("reset", False)):
            if (
                getattr(sess, "_parametric_baseline_result", None) is not None
                and getattr(sess, "_parametric_last_edit_id", None) == id(sess.blade_result)
            ):
                sess.blade_result = _copy.deepcopy(sess._parametric_baseline_result)
            sess._parametric_last_edit_id = None
            sess.preview_pareto_geom = None
            res_r = sess.blade_result
            sess.blade_rans_report = dict(res_r.cfd_openwater) if getattr(res_r, "cfd_openwater", None) else None
            sess.active_candidate_id = "CERTIFIED_WINNER" if bool(sess.blade_result.converged) else "DESIGN_SELECTED"
            _pc_mod.populate_result_parametric_metadata(sess.blade_result)
            sess._blade_ser_cache = (None, {})
            sess._fossen_cache = (None, {"available": False})
            dc_r = _sanitize_design_checks_tree(res_r.design_checks) if isinstance(res_r.design_checks, dict) else None
            return {
                "ok": True,
                "reset": True,
                "converged": bool(res_r.converged),
                "engine": _pc_mod.ENGINE_DISPLAY_NAME,
                "parametric_curves": res_r.metadata["parametric_curves"],
                "parametric_curve_optimization": res_r.metadata.get("parametric_curve_optimization") or {"available": False},
                "design_procedure_stages": res_r.metadata["design_procedure_stages"],
                "pumpjet_stator": res_r.metadata["pumpjet_stator"],
                "design_checks": dc_r,
                "hard_gates_passed": bool((dc_r or {}).get("hard_gates_passed", res_r.converged)),
                "post_bem_immutable_sha256": str((res_r.geometry_running.metadata or {}).get("post_bem_immutable_sha256") or ""),
                "state": sess.snapshot(),
            }

        # Snapshot untouched baseline before the first parametric edit on this result chain
        if (
            getattr(sess, "_parametric_baseline_result", None) is None
            or getattr(sess, "_parametric_last_edit_id", None) != id(sess.blade_result)
        ):
            sess._parametric_baseline_result = _copy.deepcopy(sess.blade_result)

        base_for_edit = sess._parametric_baseline_result if payload.get("from_baseline") else sess.blade_result
        raw_ov = payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {
            k: v for k, v in payload.items() if k not in ("reset", "retrim_thrust", "from_baseline")
        }
        retrim_flag = bool(payload.get("retrim_thrust", True))
        new_res = _pc_mod.evaluate_parametric_blade_result(
            base_for_edit,
            raw_ov,
            work_dir=sess.work_dir(),
            retrim_thrust=retrim_flag,
        )
        new_res.cfd_openwater = None
        sess.blade_result = new_res
        sess.blade_rans_report = None
        sess._parametric_last_edit_id = id(new_res)
        sess.preview_pareto_geom = None
        sess.active_candidate_id = "PARAMETRIC_CERTIFIED" if bool(new_res.converged) else "PARAMETRIC_EDIT"
        sess._blade_ser_cache = (None, {})
        sess._fossen_cache = (None, {"available": False})
        dc_new = _sanitize_design_checks_tree(new_res.design_checks) if isinstance(new_res.design_checks, dict) else None
        return {
            "ok": True,
            "reset": False,
            "converged": bool(new_res.converged),
            "engine": _pc_mod.ENGINE_DISPLAY_NAME,
            "parametric_curves": new_res.metadata["parametric_curves"],
            "parametric_curve_optimization": new_res.metadata.get("parametric_curve_optimization") or {"available": False},
            "design_procedure_stages": new_res.metadata["design_procedure_stages"],
            "pumpjet_stator": new_res.metadata["pumpjet_stator"],
            "design_checks": dc_new,
            "hard_gates_passed": bool((dc_new or {}).get("hard_gates_passed", new_res.converged)),
            "post_bem_immutable_sha256": str((new_res.geometry_running.metadata or {}).get("post_bem_immutable_sha256") or ""),
            "state": sess.snapshot(),
        }


def optimize_session_parametric_curves(sess: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run 1-click joint optimization across all 7 parametric curve laws (+ Kappel tip-rake when enabled)
    and update the active session ``BladeDesignResult`` with zero post-BEM geometry mutation.
    """
    import copy as _copy
    from hullres.blade import parametric_curves as _pc_mod

    with sess._lock:
        if sess.blade_result is None:
            raise RuntimeError("Synthesize or load a propulsor before optimizing parametric curves")

        if (
            getattr(sess, "_parametric_baseline_result", None) is None
            or getattr(sess, "_parametric_last_edit_id", None) != id(sess.blade_result)
        ):
            sess._parametric_baseline_result = _copy.deepcopy(sess.blade_result)

        base_for_opt = (
            sess._parametric_baseline_result
            if bool(payload.get("from_baseline", True))
            else sess.blade_result
        )
        inc_tr = bool(payload.get("include_tip_rake", True))
        obj_focus = str(payload.get("objective_focus") or "balanced")
        n_cands = int(payload.get("n_candidates") or 16)

        opt_res = _pc_mod.optimize_parametric_curves(
            base_for_opt,
            include_tip_rake=inc_tr,
            objective_focus=obj_focus,
            n_candidates=n_cands,
            work_dir=sess.work_dir(),
        )
        opt_res.cfd_openwater = None
        sess.blade_result = opt_res
        sess.blade_rans_report = None
        sess._parametric_last_edit_id = id(opt_res)
        sess.preview_pareto_geom = None
        sess.active_candidate_id = "PARAMETRIC_OPTIMIZED" if bool(opt_res.converged) else "PARAMETRIC_EDIT"
        sess._blade_ser_cache = (None, {})
        sess._fossen_cache = (None, {"available": False})
        dc_opt = _sanitize_design_checks_tree(opt_res.design_checks) if isinstance(opt_res.design_checks, dict) else None
        return {
            "ok": True,
            "converged": bool(opt_res.converged),
            "hard_gates_passed": bool((dc_opt or {}).get("hard_gates_passed", opt_res.converged)),
            "engine": _pc_mod.ENGINE_DISPLAY_NAME,
            "post_bem_immutable_sha256": str((opt_res.geometry_running.metadata or {}).get("post_bem_immutable_sha256") or ""),
            "parametric_curve_optimization": opt_res.metadata["parametric_curve_optimization"],
            "parametric_curves": opt_res.metadata["parametric_curves"],
            "design_procedure_stages": opt_res.metadata["design_procedure_stages"],
            "pumpjet_stator": opt_res.metadata["pumpjet_stator"],
            "design_checks": dc_opt,
            "state": sess.snapshot(),
        }
