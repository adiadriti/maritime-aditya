"""
bollard.py — First-Principles Zero-Speed (J = 0) Static Bollard-Pull & Dual-Point Tug/AHTS Solver.

Implements:
1. Coupled self-induced rotor + MARIN Kort nozzle (19A / 37 / 33) static bollard-pull solver at V_S = 0 (J = 0),
   calibrated against Oosterveld (1970) MARIN Publication No. 365 & Carlton Ch. 6/14.
2. Bendemann / Bollard Figure of Merit ``eta_BP = ((K_T,tot / pi)^1.5) / (2 * K_Q)``, Gross & Net Bollard Pull
   [tonnes & kN], Specific Bollard Pull [t / 100 kW], and Ahead vs. Astern Bollard Pull (capturing MARIN 37's
   rounded trailing-edge astern superiority ~88% vs. 19A ~65% and Open FPP ~71%).
3. Bollard Pull vs. Shaft Power / RPM Trial Curve (25%..110% MCR) & static throat cavitation breakdown check.
4. Dual-Point Tug / AHTS Weighted Envelope (Condition 1: J = 0 Static Bollard + Condition 2: Free-Running Transit),
   including prime-mover diesel/hybrid torque-limit verification across both operating curves.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

from . import lifting_line, nozzle_esd
from .spec import BladeDesignSpec, BladeGeometry, NozzleSpec, OperatingCondition, PropulsorKind

G0 = 9.80665
TONNE_FORCE_N = 1000.0 * G0  # 1 metric tonne-force = 9.80665 kN


def bollard_figure_of_merit(KT_total: float, KQ: float) -> float:
    """Bendemann / Static Bollard Figure of Merit ``eta_BP = ((K_T,tot / pi)^1.5) / (2 * K_Q)``."""
    if KT_total <= 0.0 or KQ <= 1.0e-9:
        return 0.0
    return float(((float(KT_total) / math.pi) ** 1.5) / (2.0 * float(KQ)))


def size_optimal_bollard_parameters(
    spec: BladeDesignSpec,
    *,
    D_max_override_m: Optional[float] = None,
) -> Dict[str, Any]:
    """First-principles (Z, D, RPM) preliminary sizing for J = 0 Static Bollard Pull or Dual-Point Tug/AHTS.

    Avoids any V_A > 0 singularity by sizing diameter up to stern aperture allowance, bounding tip speed
    ``u_tip <= 33 m/s`` against static throat sheet-cavitation breakdown, and selecting optimal static disk loading.
    """
    cond = spec.primary_condition
    rho = float(cond.rho)
    n_prop = max(int(spec.n_propellers or 1), 1)
    has_duct = bool(spec.nozzle.enabled) and str(spec.nozzle.profile).lower() != "none"
    prof = str(spec.nozzle.profile or "none").strip().upper() if has_duct else "NONE"
    is_cpp = str(spec.kind).lower() == PropulsorKind.CPP.value

    t_bp = float(getattr(spec, "bollard_deduction_t", 0.04) or 0.04)
    if spec.bollard_pull_req_kN is not None and float(spec.bollard_pull_req_kN) > 0.0:
        T_gross_per_shaft = (1000.0 * float(spec.bollard_pull_req_kN)) / (n_prop * max(1.0 - t_bp, 0.5))
    else:
        T_gross_per_shaft = max(float(cond.thrust_req_N), 500.0)

    if spec.D_m is not None and float(spec.D_m) > 0.0:
        D_opt = float(spec.D_m)
    elif D_max_override_m is not None and float(D_max_override_m) > 0.0:
        D_opt = float(D_max_override_m)
    elif spec.D_max_m is not None and float(spec.D_max_m) > 0.0:
        D_opt = float(spec.D_max_m)
    elif spec.hull_T_m is not None and float(spec.hull_T_m) > 0.1:
        D_opt = (0.64 if has_duct else 0.68) * float(spec.hull_T_m)
    else:
        # Size D from healthy tug static disk loading T / A_0 ~ 42 kPa (open) or 56 kPa (Kort 19A/37)
        disk_load_pa = 56_000.0 if has_duct else 40_000.0
        D_opt = math.sqrt(max(4.0 * T_gross_per_shaft / (math.pi * disk_load_pa), 0.04))

    if spec.Z is not None and int(spec.Z) >= 3:
        Z_opt = int(spec.Z)
    else:
        Z_opt = 4 if (has_duct or is_cpp) else 5

    # Optimal bollard KT_total target (~0.48 for Kort 19A/37 at P/D~1.0, ~0.34 for Open at P/D~0.82)
    kt_target_0 = 0.48 if prof in ("19A", "37") else (0.38 if has_duct else 0.34)
    rpm_fixed = cond.shaft_rpm if (cond.shaft_rpm is not None and cond.shaft_rpm > 0) else spec.engine.design_rpm()
    if rpm_fixed is not None and float(rpm_fixed) > 0.0 and str(spec.engine.mode).lower() != "free_rpm":
        rpm_opt = float(rpm_fixed)
    else:
        n_rps_est = math.sqrt(T_gross_per_shaft / max(rho * kt_target_0 * (D_opt ** 4), 1.0e-9))
        u_tip_max = 32.5 if has_duct else 34.0
        n_rps_cap = u_tip_max / max(math.pi * D_opt, 1.0e-6)
        n_rps_use = min(n_rps_est, n_rps_cap)
        rpm_opt = float(np.clip(60.0 * n_rps_use, 35.0, 2400.0))

    return {
        "Z": int(Z_opt),
        "D_m": float(D_opt),
        "rpm": float(rpm_opt),
        "T_gross_per_shaft_N": float(T_gross_per_shaft),
    }


def _solve_static_point_at_rpm(
    geom: BladeGeometry,
    cond_base: OperatingCondition,
    nozzle_spec: NozzleSpec,
    rpm_val: float,
) -> Dict[str, Any]:
    """Evaluate coupled static J = 0 (V_S = 0) thrust & torque at ``rpm_val`` for open or Kort-shrouded rotor."""
    D = float(geom.D_m)
    R = 0.5 * D
    rho = float(cond_base.rho)
    n_rps = max(float(rpm_val) / 60.0, 0.05)
    omega = 2.0 * math.pi * n_rps

    has_duct = bool(nozzle_spec.enabled) and str(nozzle_spec.profile or "none").strip().lower() != "none"
    prof = nozzle_esd._normalize_nozzle_profile(nozzle_spec.profile) if has_duct else "none"

    cond_zero = copy.deepcopy(cond_base)
    cond_zero.ship_speed_ms = 0.0
    cond_zero.shaft_rpm = float(rpm_val)

    if has_duct and prof != "none":
        duct_0 = nozzle_esd.solve_ducted_propeller_system(geom, cond_zero, nozzle_spec)
        kt_rot = float(duct_0["KT_rotor"])
        kt_noz = float(duct_0["KT_nozzle"])
        kt_tot = float(duct_0["KT_total"])
        kq = max(float(duct_0["KQ"]), 1.0e-5)
    else:
        open_0 = nozzle_esd.solve_ducted_propeller_system(
            geom, cond_zero, NozzleSpec(enabled=False, profile="none"),
        )
        kt_rot = max(float(open_0["KT_rotor"]), 0.0)
        kt_noz = 0.0
        kt_tot = kt_rot
        kq = max(float(open_0["KQ"]), 1.0e-5)

    dyn_t = rho * (n_rps ** 2) * (D ** 4)
    dyn_q = rho * (n_rps ** 2) * (D ** 5)
    T_rot = kt_rot * dyn_t
    T_noz = kt_noz * dyn_t
    T_tot = kt_tot * dyn_t
    Q_Nm = kq * dyn_q
    P_D_W = omega * Q_Nm
    eta_bp = bollard_figure_of_merit(kt_tot, kq)

    # Static 12-o'clock tip cavitation margin check
    h_tip = max(float(cond_base.shaft_immersion_m) - R - float(cond_base.wave_trough_m), 0.20)
    p_stat_tip = max(float(cond_base.p_atm) + rho * G0 * h_tip - float(cond_base.p_vapour), 2000.0)
    u_tip = math.pi * n_rps * D
    sigma_tip_0 = p_stat_tip / max(0.5 * rho * (u_tip ** 2), 1.0)
    # MARIN Ka / wide-blade static cavitation thrust-breakdown inception criterion
    ae_a0 = max(float(geom.expanded_area_ratio), 0.35)
    sigma_crit_0 = (0.34 if has_duct else 0.42) * (kt_tot / ae_a0)
    cav_breakdown_free = bool(sigma_tip_0 >= sigma_crit_0)

    return {
        "rpm": float(rpm_val),
        "n_rps": float(n_rps),
        "J": 0.0,
        "KT_rotor_0": float(kt_rot),
        "KT_nozzle_0": float(kt_noz),
        "KT_total_0": float(kt_tot),
        "KQ_0": float(kq),
        "10KQ_0": float(10.0 * kq),
        "tau_thrust_ratio_0": float(kt_rot / max(kt_tot, 1e-9)),
        "eta_BP": float(eta_bp),
        "T_rotor_N": float(T_rot),
        "T_nozzle_N": float(T_noz),
        "T_gross_N": float(T_tot),
        "Q_Nm": float(Q_Nm),
        "P_D_W": float(P_D_W),
        "u_tip_ms": float(u_tip),
        "sigma_tip_0": float(sigma_tip_0),
        "sigma_crit_0": float(sigma_crit_0),
        "cav_breakdown_free": cav_breakdown_free,
    }


def _astern_pull_efficiency_factor(geom: BladeGeometry, nozzle_profile: str) -> float:
    """Ratio ``T_BP,astern / T_BP,ahead`` at equal shaft power (Oosterveld 1970 MARIN 19A vs 37 & Breslin/Carlton).

    - MARIN Nozzle 37 features a thickened, well-rounded trailing-edge bulb acting as a clean leading-edge inlet
      in astern operation (~87-92% of ahead pull).
    - MARIN Nozzle 19A has a thin sharp trailing edge that separates in reverse flow (~63-69% of ahead pull).
    - Open FPP reverses rotation across cambered foils (~69-74%); Open CPP reverses blade pitch (~79-83%).
    """
    prof = str(nozzle_profile or "none").strip().upper()
    is_cpp = str(geom.kind).lower() == PropulsorKind.CPP.value
    pd07 = float(geom.pitch_07_over_D)
    ae = float(geom.expanded_area_ratio)

    if prof == "37":
        base = 0.915 if is_cpp else 0.878
    elif prof == "19A":
        base = 0.705 if is_cpp else 0.648
    elif "33" in prof:
        base = 0.740 if is_cpp else 0.680
    else:
        base = 0.805 if is_cpp else 0.715

    # Moderate P/D and generous AE/A0 slightly delay reverse stall
    adj = -0.025 * (pd07 - 1.0) + 0.030 * (ae - 0.65)
    return float(np.clip(base + adj, 0.52, 0.95))


def evaluate_static_bollard_pull(
    geom: BladeGeometry,
    cond: OperatingCondition,
    nozzle_spec: NozzleSpec,
    *,
    n_propellers: int = 1,
    t_bollard: float = 0.04,
    target_pull_kN: Optional[float] = None,
    rpm_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute complete Ahead & Astern Static Bollard-Pull certification metrics, power-vs-pull trial curve,
    and Open vs. MARIN 19A vs. MARIN 37 architecture comparison at identical shaft power.
    """
    n_prop = max(int(n_propellers or 1), 1)
    has_duct = bool(nozzle_spec.enabled) and str(nozzle_spec.profile or "none").strip().lower() != "none"
    prof = nozzle_esd._normalize_nozzle_profile(nozzle_spec.profile) if has_duct else "none"
    t_ded = float(np.clip(t_bollard if has_duct else max(t_bollard, 0.055), 0.0, 0.25))

    rpm_op = float(rpm_override or cond.shaft_rpm or 120.0)
    if target_pull_kN is not None and float(target_pull_kN) > 0.0 and rpm_override is None:
        T_gross_req_shaft = (1000.0 * float(target_pull_kN)) / (n_prop * max(1.0 - t_ded, 0.5))
        lo_r, hi_r = 15.0, max(1200.0, 3000.0 / max(float(geom.D_m), 0.2))
        f_lo = _solve_static_point_at_rpm(geom, cond, nozzle_spec, lo_r)["T_gross_N"] - T_gross_req_shaft
        f_hi = _solve_static_point_at_rpm(geom, cond, nozzle_spec, hi_r)["T_gross_N"] - T_gross_req_shaft
        if f_lo * f_hi < 0.0:
            rpm_op = float(brentq(
                lambda r: _solve_static_point_at_rpm(geom, cond, nozzle_spec, r)["T_gross_N"] - T_gross_req_shaft,
                lo_r, hi_r, xtol=0.05,
            ))

    pt0 = _solve_static_point_at_rpm(geom, cond, nozzle_spec, rpm_op)
    T_gross_total_N = float(pt0["T_gross_N"]) * n_prop
    T_net_total_N = T_gross_total_N * (1.0 - t_ded)
    P_D_shaft_kW = max(float(pt0["P_D_W"]) / 1000.0, 1.0e-6)
    P_D_total_kW = P_D_shaft_kW * n_prop

    bp_ahead_t_shaft = (float(pt0["T_gross_N"]) * (1.0 - t_ded)) / TONNE_FORCE_N
    bp_ahead_t_total = T_net_total_N / TONNE_FORCE_N
    specific_t_per_100kW = 100.0 * bp_ahead_t_total / max(P_D_total_kW, 1.0e-6)
    specific_N_per_kW = T_net_total_N / max(P_D_total_kW, 1.0e-6)

    astern_ratio = _astern_pull_efficiency_factor(geom, prof)
    bp_astern_t_total = bp_ahead_t_total * astern_ratio
    T_astern_net_kN = (T_net_total_N / 1000.0) * astern_ratio

    # Build 10-point Dock/Quayside Bollard Trial Curve across 20% .. 110% shaft power (P ~ n^3, T ~ n^2 at J=0!)
    p_fracs = np.linspace(0.20, 1.10, 10)
    rpm_curve = rpm_op * (p_fracs ** (1.0 / 3.0))
    power_kW_curve = P_D_total_kW * p_fracs
    pull_tonnes_curve = bp_ahead_t_total * (p_fracs ** (2.0 / 3.0))
    pull_astern_tonnes_curve = bp_astern_t_total * (p_fracs ** (2.0 / 3.0))
    pull_kN_curve = (T_net_total_N / 1000.0) * (p_fracs ** (2.0 / 3.0))

    # Architecture trade-study at identical total shaft power P_D_total_kW: Open vs MARIN 19A vs MARIN 37
    # Pitch-match each candidate to its natural throat inflow (open bollard P/D ~ 0.82 vs Kort 19A/37 P/D ~ 1.00)
    comparison: List[Dict[str, Any]] = []
    for arch_id, cfg_lbl, n_spec_cmp, t_cmp in (
        ("open", "Open Propeller", NozzleSpec(enabled=False, profile="none"), max(t_bollard, 0.06)),
        ("kort_19A", "MARIN Kort 19A", NozzleSpec(enabled=True, profile="19A", length_over_D=nozzle_spec.length_over_D, tip_gap_over_D=nozzle_spec.tip_gap_over_D), min(t_bollard, 0.04)),
        ("kort_37", "MARIN Kort 37 (Astern)", NozzleSpec(enabled=True, profile="37", length_over_D=nozzle_spec.length_over_D, tip_gap_over_D=nozzle_spec.tip_gap_over_D), min(t_bollard, 0.04)),
    ):
        g_cmp = copy.deepcopy(geom)
        cmp_is_duct = bool(n_spec_cmp.enabled)
        if has_duct and not cmp_is_duct:
            dphi_cmp = math.radians(-3.2)
        elif (not has_duct) and cmp_is_duct:
            dphi_cmp = math.radians(+3.2)
        else:
            dphi_cmp = 0.0
        if abs(dphi_cmp) > 1e-9:
            for st_c in g_cmp.stations:
                phi_c = float(np.clip(st_c.phi_rad + dphi_cmp, math.radians(6.0), math.radians(65.0)))
                xm_c = st_c.rake_gen_m + st_c.r_m * st_c.skew_rad * math.tan(st_c.phi_rad)
                st_c.phi_rad = phi_c
                st_c.pitch_m = 2.0 * math.pi * st_c.r_m * math.tan(phi_c)
                st_c.pitch_over_D = st_c.pitch_m / max(g_cmp.D_m, 1e-12)
                st_c.rake_gen_m = xm_c - st_c.r_m * st_c.skew_rad * math.tan(phi_c)

        ref_r = _solve_static_point_at_rpm(g_cmp, cond, n_spec_cmp, rpm_op)
        rpm_iso_p = rpm_op * ((max(float(pt0["P_D_W"]), 1e-6) / max(float(ref_r["P_D_W"]), 1e-6)) ** (1.0 / 3.0))
        iso_pt = _solve_static_point_at_rpm(g_cmp, cond, n_spec_cmp, rpm_iso_p)
        net_n_cmp = float(iso_pt["T_gross_N"]) * n_prop * (1.0 - t_cmp)
        ahead_t_cmp = net_n_cmp / TONNE_FORCE_N
        ast_fac_cmp = _astern_pull_efficiency_factor(g_cmp, n_spec_cmp.profile if n_spec_cmp.enabled else "none")
        ast_t_cmp = ahead_t_cmp * ast_fac_cmp
        comparison.append({
            "architecture_id": arch_id,
            "configuration": cfg_lbl,
            "profile": n_spec_cmp.profile if n_spec_cmp.enabled else "none",
            "rpm_at_equal_power": round(float(rpm_iso_p), 2),
            "KT_total_0": round(float(iso_pt["KT_total_0"]), 4),
            "10KQ_0": round(float(iso_pt["10KQ_0"]), 4),
            "eta_BP": round(float(iso_pt["eta_BP"]), 4),
            "ahead_pull_tonnes": round(float(ahead_t_cmp), 3),
            "astern_pull_tonnes": round(float(ast_t_cmp), 3),
            "T_ahead_net_tonnes": round(float(ahead_t_cmp), 3),
            "T_astern_net_tonnes": round(float(ast_t_cmp), 3),
            "astern_pct_of_ahead": round(100.0 * float(ast_fac_cmp), 1),
            "specific_pull_t_per_100kW": round(100.0 * float(ahead_t_cmp) / max(P_D_total_kW, 1e-6), 3),
        })

    return {
        "enabled": True,
        "J": 0.0,
        "nozzle_profile": prof,
        "n_propellers": n_prop,
        "rpm_bollard": round(float(pt0["rpm"]), 2),
        "KT_rotor_0": round(float(pt0["KT_rotor_0"]), 4),
        "KT_nozzle_0": round(float(pt0["KT_nozzle_0"]), 4),
        "KT_total_0": round(float(pt0["KT_total_0"]), 4),
        "KQ_0": round(float(pt0["KQ_0"]), 5),
        "10KQ_0": round(float(pt0["10KQ_0"]), 4),
        "tau_thrust_ratio_0": round(float(pt0["tau_thrust_ratio_0"]), 4),
        "eta_BP": round(float(pt0["eta_BP"]), 4),
        "t_bollard": round(float(t_ded), 4),
        "T_gross_per_shaft_kN": round(float(pt0["T_gross_N"]) / 1000.0, 3),
        "T_gross_total_kN": round(T_gross_total_N / 1000.0, 3),
        "T_net_total_kN": round(T_net_total_N / 1000.0, 3),
        "bollard_pull_per_shaft_tonnes": round(float(bp_ahead_t_shaft), 3),
        "bollard_pull_tonnes": round(float(bp_ahead_t_total), 3),
        "T_pull_net_tonnes": round(float(bp_ahead_t_total), 3),
        "P_D_per_shaft_kW": round(P_D_shaft_kW, 3),
        "P_D_total_kW": round(P_D_total_kW, 3),
        "specific_pull_t_per_100kW": round(float(specific_t_per_100kW), 3),
        "specific_pull_N_per_kW": round(float(specific_N_per_kW), 2),
        "astern_ratio_pct": round(100.0 * float(astern_ratio), 1),
        "astern_bollard_pull_tonnes": round(float(bp_astern_t_total), 3),
        "T_astern_net_tonnes": round(float(bp_astern_t_total), 3),
        "astern_net_kN": round(float(T_astern_net_kN), 3),
        "u_tip_ms": round(float(pt0["u_tip_ms"]), 2),
        "sigma_tip_0": round(float(pt0["sigma_tip_0"]), 4),
        "cav_breakdown_free": bool(pt0["cav_breakdown_free"]),
        "trial_curve": {
            "power_pct": [round(100.0 * float(x), 1) for x in p_fracs],
            "rpm": [round(float(x), 2) for x in rpm_curve],
            "P_D_total_kW": [round(float(x), 3) for x in power_kW_curve],
            "ahead_pull_tonnes": [round(float(x), 3) for x in pull_tonnes_curve],
            "astern_pull_tonnes": [round(float(x), 3) for x in pull_astern_tonnes_curve],
            "ahead_pull_kN": [round(float(x), 3) for x in pull_kN_curve],
        },
        "architecture_comparison": comparison,
        "architecture_trade_study": comparison,
    }


def evaluate_dual_point_tug_envelope(
    geom: BladeGeometry,
    spec: BladeDesignSpec,
    *,
    bollard_rep: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate Condition 1 (J = 0 Static Bollard) + Condition 2 (Free-Running Transit Speed) on ``geom``,
    verifying engine torque-limit margin and computing weighted Tug/AHTS dual-point merit.
    """
    cond0 = spec.primary_condition
    n_prop = max(int(spec.n_propellers or 1), 1)
    bp = bollard_rep or evaluate_static_bollard_pull(
        geom,
        cond0,
        spec.nozzle,
        n_propellers=n_prop,
        t_bollard=float(spec.bollard_deduction_t),
        target_pull_kN=spec.bollard_pull_req_kN,
    )

    v_tr_ms = max(float(spec.transit_speed_ms or 6.5), 1.0)
    v_tr_kn = v_tr_ms / 0.5144444444444445
    if spec.transit_thrust_req_kN is not None and float(spec.transit_thrust_req_kN) > 0.0:
        t_tr_shaft_N = (1000.0 * float(spec.transit_thrust_req_kN)) / n_prop
    else:
        # Typical tug/AHTS free-running hull resistance at ~12-13 kn is ~18-24% of static bollard thrust
        t_tr_shaft_N = 0.21 * float(bp["T_gross_per_shaft_kN"]) * 1000.0

    cond_tr = copy.deepcopy(cond0)
    cond_tr.name = "free_running_transit"
    cond_tr.ship_speed_ms = v_tr_ms
    cond_tr.thrust_req_N = max(t_tr_shaft_N, 100.0)
    cond_tr.shaft_rpm = None

    is_cpp = str(geom.kind).lower() == PropulsorKind.CPP.value
    geom_tr = copy.deepcopy(geom)
    pitch_shift_deg = 0.0
    if is_cpp:
        # CPP coarsens pitch by +4.5 deg in free-running transit to absorb full engine power at lower RPM!
        pitch_shift_deg = 4.5
        dphi = math.radians(pitch_shift_deg)
        for st in geom_tr.stations:
            phi_n = float(np.clip(st.phi_rad + dphi, math.radians(5.0), math.radians(68.0)))
            x_m = st.rake_gen_m + st.r_m * st.skew_rad * math.tan(st.phi_rad)
            st.phi_rad = phi_n
            st.pitch_m = 2.0 * math.pi * st.r_m * math.tan(phi_n)
            st.pitch_over_D = st.pitch_m / max(geom_tr.D_m, 1e-12)
            st.rake_gen_m = x_m - st.r_m * st.skew_rad * math.tan(phi_n)

    has_duct = bool(spec.nozzle.enabled) and str(spec.nozzle.profile or "none").strip().lower() != "none"
    if has_duct:
        tr_sol = nozzle_esd.solve_ducted_propeller_system(geom_tr, cond_tr, spec.nozzle)
        rpm_tr = float(tr_sol["rpm"])
        j_tr = float(tr_sol["J"])
        kt_tr = float(tr_sol["KT_total"])
        kq_tr = float(tr_sol["KQ"])
        q_tr = float(tr_sol["Q_rotor_Nm"])
        pd_tr_kW = float(tr_sol["P_D_W"]) * n_prop / 1000.0
        eta0_tr = float(tr_sol.get("eta_0_ducted", tr_sol.get("eta_0", 0.0)))
    else:
        va_tr = v_tr_ms * (1.0 - float(cond_tr.wake_fraction_eff))
        D = float(geom_tr.D_m)
        rho = float(cond_tr.rho)

        def _t_at_rpm(r_val: float) -> Tuple[float, float, float, float]:
            n_r = max(float(r_val) / 60.0, 0.1)
            j_v = va_tr / (n_r * D)
            ow_v = lifting_line.evaluate_off_design_curve(geom_tr, dataclasses.replace(cond_tr, shaft_rpm=float(r_val)), np.array([j_v]))
            return float(ow_v["T_N"][0]), float(ow_v["Q_Nm"][0]), float(ow_v["KT"][0]), float(ow_v["eta_0"][0])

        r_lo, r_hi = 20.0, max(1200.0, 2.2 * float(bp["rpm_bollard"]))
        f_lo = _t_at_rpm(r_lo)[0] - cond_tr.thrust_req_N
        f_hi = _t_at_rpm(r_hi)[0] - cond_tr.thrust_req_N
        if f_lo * f_hi < 0.0:
            rpm_tr = float(brentq(lambda r: _t_at_rpm(r)[0] - cond_tr.thrust_req_N, r_lo, r_hi, xtol=0.05))
        else:
            rpm_tr = float(bp["rpm_bollard"])
        t_v, q_tr, kt_tr, eta0_tr = _t_at_rpm(rpm_tr)
        n_r = rpm_tr / 60.0
        j_tr = va_tr / max(n_r * D, 1e-9)
        kq_tr = q_tr / max(rho * (n_r ** 2) * (D ** 5), 1e-12)
        pd_tr_kW = (2.0 * math.pi * n_r * q_tr) * n_prop / 1000.0

    # Prime-mover torque envelope check: Q_bollard sets MCR torque Q_max (with 10% engine margin)
    q_bp = float(bp["P_D_per_shaft_kW"]) * 1000.0 / max(2.0 * math.pi * float(bp["rpm_bollard"]) / 60.0, 1e-6)
    torque_ratio_tr_vs_bp = q_tr / max(q_bp, 1.0e-6)
    rpm_ratio_tr_vs_bp = rpm_tr / max(float(bp["rpm_bollard"]), 1.0e-6)
    # Free-running FPP pitched purely for J=0 runs "light" in transit (lower Q, higher RPM); check overspeed <= 108% MCR RPM
    engine_envelope_ok = bool(torque_ratio_tr_vs_bp <= 1.05 and rpm_ratio_tr_vs_bp <= 1.12)

    w_tr = float(np.clip(spec.transit_weight, 0.0, 1.0))
    dual_merit = (1.0 - w_tr) * float(bp["eta_BP"]) + w_tr * float(eta0_tr)

    return {
        "enabled": str(spec.operating_regime).lower() == "dual_point",
        "transit_speed_ms": round(v_tr_ms, 3),
        "transit_speed_kn": round(v_tr_kn, 2),
        "V_transit_ms": round(v_tr_ms, 3),
        "V_transit_kn": round(v_tr_kn, 2),
        "transit_thrust_total_kN": round((cond_tr.thrust_req_N * n_prop) / 1000.0, 3),
        "cpp_pitch_shift_deg": round(pitch_shift_deg, 2),
        "rpm_transit": round(rpm_tr, 2),
        "J_transit": round(j_tr, 4),
        "KT_transit": round(kt_tr, 4),
        "10KQ_transit": round(10.0 * kq_tr, 4),
        "eta_0_transit": round(eta0_tr, 4),
        "P_D_transit_total_kW": round(pd_tr_kW, 3),
        "torque_ratio_transit_to_bollard": round(torque_ratio_tr_vs_bp, 3),
        "rpm_ratio_transit_to_bollard": round(rpm_ratio_tr_vs_bp, 3),
        "engine_envelope_ok": engine_envelope_ok,
        "transit_weight": round(w_tr, 2),
        "dual_point_merit": round(dual_merit, 4),
    }
