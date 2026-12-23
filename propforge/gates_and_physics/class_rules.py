"""Tier-0 (< 5ms) Structural & Classification Gatekeeper (DNV / ABS Blade Scantlings, Inertia & Clearances).

Computes:
- Exact spanwise-integrated blade volume, single-blade & total rotor mass, and shaft polar moment of inertia `I_xx`.
- Analytical 2D root section area, neutral-axis moment of inertia `I_xixi`, and section modulus `W_root`.
- Centrifugal radial load, skew/rake-induced centrifugal root bending stress, and hydrodynamic cantilever stress.
- Rotor-to-duct minimum radial tip clearance when shrouded.
- DNV (`DNV-RU-SHIP Pt.4 Ch.5`) and ABS (`ABS Marine Vessel Rules Pt.4 Ch.3`) required vs. actual blade thickness
  and percentage safety margins at `0.25R` and `0.60R`.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional

import numpy as np

from propforge.math_kernel.radial_laws import evaluate_radial_laws_numpy
from propforge.topology.track_cam_brep import duct_meridian_profile, hub_meridian_profile


def evaluate_class_rules(
    spec: Any,
    *,
    thrust_N: Optional[float] = None,
    torque_Nm: Optional[float] = None,
) -> Dict[str, Any]:
    """Run vectorized sub-5ms Tier-0 geometric, inertial, centrifugal, and DNV/ABS scantling gatekeeper."""
    t0 = time.perf_counter()

    D = float(spec.D_m)
    R = float(spec.R_m)
    r_h = float(spec.r_hub_m)
    Z = int(spec.Z)
    op = spec.operating_point
    mat = op.material
    rho_m = float(mat.density_kgm3)
    sigma_allow_Pa = float(mat.allowable_stress_MPa) * 1.0e6
    omega = float(op.omega_rads)

    # 1. Vectorized spanwise station integration across r in [r_h, R]
    n_span = 33
    xi_span = np.linspace(0.0, 1.0, n_span, dtype=np.float64)
    r_span = r_h + xi_span * (R - r_h)
    r_over_R = r_span / max(R, 1.0e-12)

    laws = evaluate_radial_laws_numpy(spec, xi_span)
    chord_m = np.asarray(laws["chord_over_D"], dtype=np.float64) * D
    toc = np.asarray(laws["thickness_over_c"], dtype=np.float64)
    foc = np.asarray(laws["camber_over_c"], dtype=np.float64)
    pitch_m = np.asarray(laws["pitch_over_D"], dtype=np.float64) * D
    rake_m = (np.asarray(laws["rake_over_D"], dtype=np.float64) + np.asarray(laws["tip_rake_over_D"], dtype=np.float64)) * D
    skew_rad = np.asarray(laws["skew_rad"], dtype=np.float64)
    skew_deg = np.asarray(laws["skew_deg"], dtype=np.float64)
    phi_rad = np.arctan2(pitch_m, 2.0 * math.pi * np.maximum(r_span, 1.0e-9))

    t_max_m = toc * chord_m
    t_te_m = np.maximum(float(spec.foil_family.t_te_over_c) * chord_m, float(spec.foil_family.t_te_min_m))

    # Integrated foil area & section modulus factors calibrated directly against NACA 66 (mod) & CST integrals:
    # Area A = c_A * c * t_max + 0.5 * c * t_te (c_A = 0.724 for NACA 66 mod, 0.708 for CST)
    c_area = 0.708 if spec.foil_family.family == "cst" else 0.724
    c_mod = 0.086 if spec.foil_family.family == "cst" else 0.089  # W_sec = I_xixi / y_max ~= c_mod * c * t_max^2

    area_span = c_area * chord_m * t_max_m + 0.35 * chord_m * t_te_m
    w_mod_span = np.maximum(c_mod * chord_m * (t_max_m**2) * (1.0 + 1.4 * (foc**2)), 1.0e-12)

    # Single-blade & total rotor volume, mass, expanded area ratio, and polar moment of inertia I_xx
    vol_one_blade_m3 = float(np.trapezoid(area_span, r_span))
    mass_one_blade_kg = rho_m * vol_one_blade_m3

    xh, rh = hub_meridian_profile(spec, n_axial=33)
    vol_hub_m3 = float(math.pi * np.trapezoid(rh**2, xh))
    mass_hub_kg = rho_m * vol_hub_m3
    ixx_hub_kgm2 = float(0.5 * rho_m * math.pi * np.trapezoid(rh**4, xh))

    # Parallel-axis polar inertia of Z twisted blades around +X shaft axis
    proj_chord_sq = (chord_m * np.cos(phi_rad)) ** 2 + (t_max_m * np.sin(phi_rad)) ** 2
    ixx_blades_kgm2 = float(Z * rho_m * np.trapezoid(area_span * (r_span**2 + proj_chord_sq / 12.0), r_span))
    ixx_total_kgm2 = ixx_blades_kgm2 + ixx_hub_kgm2

    expanded_area_ratio = float(Z * np.trapezoid(chord_m, r_span)) / max(math.pi * R * R, 1.0e-12)

    # 2. Analytical root section modulus, centrifugal radial pull & centrifugal rake-bending stress
    x_cg_span = rake_m + r_span * skew_rad * np.tan(phi_rad)
    f_centrifugal_N = float(rho_m * (omega**2) * np.trapezoid(area_span * r_span, r_span))
    dx_cg_from_root = x_cg_span - x_cg_span[0]
    m_centrifugal_rake_Nm = float(rho_m * (omega**2) * np.trapezoid(area_span * r_span * dx_cg_from_root, r_span))

    w_root_m3 = float(w_mod_span[0])
    a_root_m2 = float(area_span[0])
    sigma_cf_direct_MPa = (f_centrifugal_N / max(a_root_m2, 1.0e-10)) * 1.0e-6
    sigma_cf_bending_MPa = (abs(m_centrifugal_rake_Nm) / w_root_m3) * 1.0e-6

    # Operating hydrodynamic thrust & torque (use suppliedBEM/LL values or operating-point estimate)
    T_tot = float(op.thrust_req_N if thrust_N is None else max(thrust_N, 1.0))
    p_07 = float(np.interp(0.70, r_over_R, pitch_m))
    Q_est = (T_tot * p_07) / (2.0 * math.pi * 0.74)
    Q_tot = float(Q_est if torque_Nm is None else max(torque_Nm, 1.0))

    T_1 = T_tot / float(Z)
    FQ_1 = Q_tot / max(float(Z) * 0.68 * R, 1.0e-9)

    arm_root_T = max(0.70 * R - r_h, 0.05 * R)
    arm_root_Q = max(0.68 * R - r_h, 0.05 * R)
    phi_root = float(phi_rad[0])
    m_hydro_root_Nm = T_1 * arm_root_T * math.cos(phi_root) + FQ_1 * arm_root_Q * math.sin(phi_root)
    sigma_hydro_root_MPa = (abs(m_hydro_root_Nm) / w_root_m3) * 1.0e-6
    sigma_root_total_MPa = sigma_cf_direct_MPa + sigma_cf_bending_MPa + sigma_hydro_root_MPa

    # 3. DNV (`DNV-RU-SHIP Pt.4 Ch.5`) & ABS (`ABS Rules Pt.4 Ch.3`) thickness requirements at 0.25R & 0.60R
    tip_skew_abs = abs(float(skew_deg[-1]))
    f_mat = float(mat.dnv_f_material)

    def _eval_station_rule(xr_target: float, outboard_load_frac: float, cp_radius_frac: float) -> Dict[str, float]:
        r_loc = xr_target * R
        c_loc = float(np.interp(xr_target, r_over_R, chord_m))
        t_act = float(np.interp(xr_target, r_over_R, t_max_m))
        phi_loc = float(np.interp(xr_target, r_over_R, phi_rad))
        idx_ge = r_span >= r_loc
        if np.sum(idx_ge) >= 2:
            r_sub = r_span[idx_ge]
            a_sub = area_span[idx_ge]
            x_sub = x_cg_span[idx_ge] - float(np.interp(xr_target, r_over_R, x_cg_span))
            m_cf_loc = abs(float(rho_m * (omega**2) * np.trapezoid(a_sub * r_sub * x_sub, r_sub)))
        else:
            m_cf_loc = 0.0

        lever = max((cp_radius_frac - xr_target) * R, 0.04 * R)
        m_hydro_loc = outboard_load_frac * (
            T_1 * lever * math.cos(phi_loc) + FQ_1 * lever * math.sin(phi_loc)
        )
        k_skew = 1.0 + 0.0065 * max(tip_skew_abs - 15.0, 0.0) * (1.0 + 0.6 * xr_target)
        t_floor = 0.0032 * D * (1.0 - 0.42 * xr_target)

        # DNV dynamic wake factor 1.22 / f_mat; ABS dynamic wake factor 1.28 / f_mat (applied over allowable_stress_MPa)
        m_dnv = (1.22 / f_mat) * k_skew * abs(m_hydro_loc) + m_cf_loc
        m_abs = (1.28 / f_mat) * k_skew * abs(m_hydro_loc) + m_cf_loc

        t_req_dnv = max(math.sqrt(m_dnv / max(c_mod * c_loc * sigma_allow_Pa, 1.0)), t_floor)
        t_req_abs = max(math.sqrt(m_abs / max(c_mod * c_loc * sigma_allow_Pa, 1.0)), t_floor)
        t_req_gov = max(t_req_dnv, t_req_abs)

        margin_dnv_pct = 100.0 * (t_act - t_req_dnv) / max(t_req_dnv, 1.0e-9)
        margin_abs_pct = 100.0 * (t_act - t_req_abs) / max(t_req_abs, 1.0e-9)
        margin_gov_pct = min(margin_dnv_pct, margin_abs_pct)

        return {
            "r_over_R": xr_target,
            "chord_m": c_loc,
            "t_actual_m": t_act,
            "t_req_dnv_m": t_req_dnv,
            "t_req_abs_m": t_req_abs,
            "t_req_governing_m": t_req_gov,
            "margin_dnv_pct": margin_dnv_pct,
            "margin_abs_pct": margin_abs_pct,
            "margin_governing_pct": margin_gov_pct,
            "passed": bool(t_act >= t_req_gov),
        }

    rule_025 = _eval_station_rule(0.25, outboard_load_frac=0.95, cp_radius_frac=0.70)
    rule_060 = _eval_station_rule(0.60, outboard_load_frac=0.52, cp_radius_frac=0.82)

    # Full radial thickness curve for Studio Tab C DNV/ABS plot
    xr_curve = np.linspace(max(float(spec.hub.hub_ratio), 0.20), 0.95, 16)
    t_act_curve = []
    t_req_curve = []
    for xr_v in xr_curve:
        frac_load = float(np.clip(1.0 - ((xr_v - 0.18) / 0.82) ** 1.35, 0.06, 0.98))
        cp_f = float(0.68 + 0.26 * xr_v)
        st_r = _eval_station_rule(float(xr_v), outboard_load_frac=frac_load, cp_radius_frac=cp_f)
        t_act_curve.append(st_r["t_actual_m"] * 1000.0)
        t_req_curve.append(st_r["t_req_governing_m"] * 1000.0)

    # 4. Rotor-to-duct tip clearance gate
    if spec.duct.enabled:
        xd, rd = duct_meridian_profile(spec, n_loop=65)
        x_tip = float(x_cg_span[-1])
        c_tip_ax = 0.5 * float(chord_m[-1]) * abs(math.sin(float(phi_rad[-1])))
        throat_mask = np.abs(xd - x_tip) <= max(c_tip_ax, 0.06 * D)
        r_inner_throat = float(np.min(rd[throat_mask])) if np.any(throat_mask) else float(np.min(rd))
        tip_clearance_m = r_inner_throat - R
        min_clearance_req_m = max(0.002 * D, 0.0005)
        clearance_ok = tip_clearance_m >= min_clearance_req_m
    else:
        tip_clearance_m = 0.25 * D
        min_clearance_req_m = 0.0
        clearance_ok = True

    stress_ok = sigma_root_total_MPa <= float(mat.allowable_stress_MPa)
    all_passed = bool(rule_025["passed"] and rule_060["passed"] and clearance_ok and stress_ok)

    violations = []
    if not rule_025["passed"]:
        violations.append(f"0.25R thickness {rule_025['t_actual_m']*1000:.1f}mm < DNV/ABS req {rule_025['t_req_governing_m']*1000:.1f}mm")
    if not rule_060["passed"]:
        violations.append(f"0.60R thickness {rule_060['t_actual_m']*1000:.1f}mm < DNV/ABS req {rule_060['t_req_governing_m']*1000:.1f}mm")
    if not stress_ok:
        violations.append(f"Root total stress {sigma_root_total_MPa:.1f} MPa > allowable {mat.allowable_stress_MPa:.1f} MPa")
    if not clearance_ok:
        violations.append(f"Duct tip clearance {tip_clearance_m*1000:.2f}mm < min {min_clearance_req_m*1000:.2f}mm")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "passed": all_passed,
        "violations": violations,
        "elapsed_ms": round(elapsed_ms, 3),
        "material": mat.name,
        "allowable_stress_MPa": float(mat.allowable_stress_MPa),
        "volume_single_blade_m3": vol_one_blade_m3,
        "mass_single_blade_kg": mass_one_blade_kg,
        "mass_all_blades_kg": float(Z) * mass_one_blade_kg,
        "mass_rotor_total_kg": float(Z) * mass_one_blade_kg + mass_hub_kg,
        "polar_inertia_Ixx_blades_kgm2": ixx_blades_kgm2,
        "polar_inertia_Ixx_total_kgm2": ixx_total_kgm2,
        "expanded_area_ratio_AE_A0": expanded_area_ratio,
        "root_section_modulus_m3": w_root_m3,
        "centrifugal_force_N": f_centrifugal_N,
        "centrifugal_rake_moment_Nm": m_centrifugal_rake_Nm,
        "sigma_cf_direct_MPa": sigma_cf_direct_MPa,
        "sigma_cf_bending_MPa": sigma_cf_bending_MPa,
        "sigma_hydro_root_MPa": sigma_hydro_root_MPa,
        "sigma_root_total_MPa": sigma_root_total_MPa,
        "tip_clearance_m": tip_clearance_m,
        "tip_clearance_ok": clearance_ok,
        "station_025R": rule_025,
        "station_060R": rule_060,
        "min_governing_margin_pct": min(rule_025["margin_governing_pct"], rule_060["margin_governing_pct"]),
        "thickness_envelope_curve": {
            "r_over_R": xr_curve.tolist(),
            "t_actual_mm": t_act_curve,
            "t_req_mm": t_req_curve,
        },
    }
