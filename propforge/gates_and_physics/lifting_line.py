"""Tier-1 Wake-Adapted Viscous-Coupled Lifting-Line / BEMT Solver & Burrill/Keller Cavitation Evaluator."""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence

import numpy as np

from propforge.math_kernel.radial_laws import evaluate_radial_laws_numpy


def radial_wake_profile(r_over_R: np.ndarray, w_effective: float, hub_ratio: float) -> np.ndarray:
    """Construct realistic hull stern boundary-layer radial wake `w(r)` whose disk-area average equals `w_effective`."""
    xr = np.asarray(r_over_R, dtype=np.float64)
    shape = np.exp(-2.1 * np.maximum(xr - hub_ratio, 0.0)) + 0.35
    denom = float(np.trapezoid(shape * xr, xr))
    area_factor = 0.5 * (1.0 - hub_ratio**2)
    norm_shape = shape * (area_factor / max(denom, 1.0e-12))
    return np.clip(float(w_effective) * norm_shape, -0.35, 0.88)


def _solve_bemt_at_advance_ratio(
    *,
    J: float,
    spec: Any,
    r_span: np.ndarray,
    chord_m: np.ndarray,
    phi_rad: np.ndarray,
    toc: np.ndarray,
    foc: np.ndarray,
    wake_radial: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Solve coupled axial/tangential momentum + Prandtl/Goldstein tip/hub loss + viscous polar at advance ratio `J`."""
    D = float(spec.D_m)
    R = float(spec.R_m)
    r_h = float(spec.r_hub_m)
    Z = int(spec.Z)
    op = spec.operating_point
    rho = float(op.rho_kgm3)
    nu = float(op.nu_m2s)
    n_rps = float(op.n_rps)
    omega = 2.0 * math.pi * n_rps

    # Inflow velocity profile V_a(r)
    if wake_radial is not None:
        v_a = float(op.V_s_ms) * (1.0 - wake_radial)
    else:
        v_a = np.full_like(r_span, float(J) * n_rps * D)
    v_a = np.maximum(v_a, 0.02 * n_rps * D)
    v_t0 = omega * r_span

    # Ducted nozzle axial velocity acceleration factor at rotor plane (Kort 19A/37 accelerates inflow; pump-jet diffuses)
    if spec.duct.enabled:
        if spec.duct.profile == "decelerating_pumpjet":
            u_duct_factor = 0.90
        else:
            u_duct_factor = 1.0 + 0.22 * max(1.05 - float(J), 0.0)
    else:
        u_duct_factor = 1.0

    v_a_disk = v_a * u_duct_factor
    beta = np.arctan2(v_a_disk, v_t0)

    # Zero-lift angle from camber ratio (NACA a=0.8 / CST mean line) & Eckhardt-Morgan lifting-surface correction
    alpha_zl = -2.04 * foc
    solidity = (float(Z) * chord_m) / (2.0 * math.pi * r_span)
    xr = r_span / R
    # Lifting-surface wide-blade & tip aspect-ratio correction k_LS(r)
    k_ls = 1.0 / (1.0 + 1.15 * (chord_m / R) + 0.55 * solidity)

    # Fixed-point damped solver on hydrodynamic pitch angle `beta_i`
    beta_i = np.clip(0.55 * beta + 0.45 * np.maximum(phi_rad - alpha_zl, beta + 0.01), 0.02, 1.42)

    for _ in range(18):
        sin_bi = np.maximum(np.sin(beta_i), 1.0e-4)
        cos_bi = np.maximum(np.cos(beta_i), 1.0e-4)

        # Prandtl-Goldstein tip & hub circulation loss factor F(r)
        f_tip = (0.5 * Z) * np.maximum(R - r_span, 1.0e-5 * R) / (r_span * sin_bi)
        if spec.duct.enabled:
            # Small shroud tip gap suppresses tip vortex rollup loss
            gap_eff = max(float(spec.duct.tip_gap_over_D) * 35.0, 0.14)
            f_tip = f_tip / gap_eff
        f_hub = (0.5 * Z) * np.maximum(r_span - r_h, 1.0e-5 * R) / (r_h * sin_bi)

        F_tip = (2.0 / math.pi) * np.arccos(np.clip(np.exp(-np.clip(f_tip, 0.0, 40.0)), 0.0, 0.999999))
        F_hub = (2.0 / math.pi) * np.arccos(np.clip(np.exp(-np.clip(f_hub, 0.0, 40.0)), 0.0, 0.999999))
        F_loss = np.clip(F_tip * F_hub, 0.08, 1.0)

        alpha_eff = phi_rad - beta_i
        cl = 2.0 * math.pi * k_ls * (alpha_eff - alpha_zl)
        cl = np.clip(cl, -0.45, 1.45)

        w_rel = np.hypot(v_a_disk, v_t0) * (cos_bi / np.maximum(np.cos(beta), 1.0e-4))
        re_loc = np.maximum(w_rel * chord_m / nu, 2.0e4)
        cf = 0.075 / ((np.log10(re_loc) - 2.0) ** 2)
        cl_ideal = 2.0 * math.pi * k_ls * (-0.85 * alpha_zl)
        cd = 2.0 * cf * (1.0 + 2.0 * toc + 60.0 * (toc**4)) + 0.014 * ((cl - cl_ideal) ** 2)

        # Momentum balance induced angle update: tan(beta_i - beta) = solidity * C_L / (8 * F * sin(beta_i))
        # (Goldstein-Lerbs lifting-line relation)
        gamma_ind = (solidity * np.maximum(cl, -0.25)) / (8.0 * F_loss * sin_bi)
        beta_i_target = np.clip(beta + np.arctan(gamma_ind), 0.02, 1.44)
        beta_i = 0.55 * beta_i + 0.45 * beta_i_target

    sin_bi = np.sin(beta_i)
    cos_bi = np.cos(beta_i)
    u_a_ind = v_t0 * np.cos(beta_i) * np.sin(beta_i - beta) / np.maximum(np.sin(beta), 0.08)
    w_rel = np.sqrt((v_a_disk + 0.5 * np.maximum(u_a_ind, 0.0)) ** 2 + (v_t0) ** 2) * 0.96 + 0.04 * v_t0

    # Re-evaluate final section forces on converged beta_i
    re_loc = np.maximum(w_rel * chord_m / nu, 2.0e4)
    cf = 0.075 / ((np.log10(re_loc) - 2.0) ** 2)
    alpha_eff = phi_rad - beta_i
    cl = np.clip(2.0 * math.pi * k_ls * (alpha_eff - alpha_zl), -0.45, 1.45)
    cl_ideal = 2.0 * math.pi * k_ls * (-0.85 * alpha_zl)
    cd = 2.0 * cf * (1.0 + 2.0 * toc + 60.0 * (toc**4)) + 0.014 * ((cl - cl_ideal) ** 2)

    cx_force = cl * cos_bi - cd * sin_bi
    ct_force = cl * sin_bi + cd * cos_bi

    q_dyn = 0.5 * rho * (w_rel**2)
    dT_dr = float(Z) * q_dyn * chord_m * cx_force
    dQ_dr = float(Z) * q_dyn * chord_m * ct_force * r_span

    T_rotor = float(np.trapezoid(dT_dr, r_span))
    Q_rotor = float(np.trapezoid(dQ_dr, r_span))

    # Shroud & Stator thrust/torque interaction when ducted
    T_duct = 0.0
    if spec.duct.enabled:
        c_duct = float(spec.duct.length_over_D) * D
        a_shroud_wet = 2.0 * (2.0 * math.pi * R * c_duct)
        v_inf = float(J) * n_rps * D
        re_d = max(v_inf * c_duct / nu, 5.0e4)
        cf_d = 0.075 / ((math.log10(re_d) - 2.0) ** 2)
        drag_duct = 0.5 * rho * (v_inf**2) * a_shroud_wet * cf_d * (1.0 + 1.8 * float(spec.duct.max_thickness_over_c))
        if spec.duct.profile != "decelerating_pumpjet":
            # Accelerating Kort 19A / 37 lip suction thrust fraction (highest at bollard, tapering with J)
            tau_nozzle = 0.34 * max(1.0 - 0.78 * float(J), 0.0)
            T_duct = tau_nozzle * max(T_rotor, 0.0) - drag_duct
        else:
            T_duct = -0.04 * max(T_rotor, 0.0) - drag_duct

        if spec.stator.enabled:
            # Post-swirl / pre-swirl stator recovers rotational slipstream kinetic energy into axial thrust
            T_duct += 0.055 * max(T_rotor, 0.0)

    T_total = T_rotor + T_duct
    Q_total = max(Q_rotor, 1.0e-6)

    denom_kt = max(rho * (n_rps**2) * (D**4), 1.0e-12)
    denom_kq = max(rho * (n_rps**2) * (D**5), 1.0e-12)
    K_T = T_total / denom_kt
    K_Q = Q_total / denom_kq
    eta_0 = (float(J) * K_T) / (2.0 * math.pi * max(K_Q, 1.0e-9)) if K_T > 0.0 and J > 0.0 else 0.0

    return {
        "J": float(J),
        "T_total_N": T_total,
        "T_rotor_N": T_rotor,
        "T_duct_N": T_duct,
        "Q_total_Nm": Q_total,
        "K_T": float(K_T),
        "K_Q": float(K_Q),
        "ten_K_Q": 10.0 * float(K_Q),
        "eta_0": float(np.clip(eta_0, 0.0, 0.92)),
        "cl": cl,
        "cd": cd,
        "w_rel": w_rel,
        "dT_dr": dT_dr,
        "dQ_dr": dQ_dr,
    }


def evaluate_lifting_line(
    spec: Any,
    *,
    j_sweep: Sequence[float] | None = None,
) -> Dict[str, Any]:
    """Run Tier-1 wake-adapted Lifting-Line / BEMT open-water curve + operating-point Burrill/Keller cavitation."""
    D = float(spec.D_m)
    R = float(spec.R_m)
    r_h = float(spec.r_hub_m)
    Z = int(spec.Z)
    op = spec.operating_point

    # Cosine-clustered radial lifting-line stations across wet span [r_h + 0.02*(R-r_h), 0.985*R]
    n_st = 23
    th_s = np.linspace(0.06, 0.97, n_st, dtype=np.float64)
    xi_span = 0.5 * (1.0 - np.cos(math.pi * th_s))
    r_span = r_h + xi_span * (R - r_h)
    r_over_R = r_span / R

    laws = evaluate_radial_laws_numpy(spec, xi_span)
    chord_m = np.asarray(laws["chord_over_D"], dtype=np.float64) * D
    pitch_m = np.asarray(laws["pitch_over_D"], dtype=np.float64) * D
    phi_rad = np.arctan2(pitch_m, 2.0 * math.pi * r_span)
    toc = np.asarray(laws["thickness_over_c"], dtype=np.float64)
    foc = np.asarray(laws["camber_over_c"], dtype=np.float64)

    # 1. Wake-adapted operating point evaluation
    J_design = float(op.advance_ratio_J(D))
    w_rad = radial_wake_profile(r_over_R, float(op.wake_fraction_w), float(spec.hub.hub_ratio))
    op_res = _solve_bemt_at_advance_ratio(
        J=J_design,
        spec=spec,
        r_span=r_span,
        chord_m=chord_m,
        phi_rad=phi_rad,
        toc=toc,
        foc=foc,
        wake_radial=w_rad,
    )

    # 2. Local Burrill back-cavitation margin across radial stations (evaluated at conservative 12-o'clock top passage)
    rho = float(op.rho_kgm3)
    h_top = np.maximum(float(op.immersion_depth_m) - r_span, 0.25)
    p_local = float(op.p_atm_Pa) + rho * 9.80665 * h_top
    # Decelerating pump-jet shroud raises static throat pressure, increasing local cavitation number
    if spec.duct.enabled and spec.duct.profile == "decelerating_pumpjet":
        p_local = p_local + 0.16 * 0.5 * rho * (float(op.V_A_ms) ** 2)

    q_rel = 0.5 * rho * (op_res["w_rel"] ** 2)
    sigma_r = (p_local - float(op.p_vapor_Pa)) / np.maximum(q_rel, 1.0)
    proj_chord = np.maximum(chord_m * np.cos(phi_rad), 1.0e-4 * D)
    tau_c = np.maximum(op_res["dT_dr"], 0.0) / (float(Z) * proj_chord * np.maximum(q_rel, 1.0))

    # Burrill 5% merchant/naval upper cavitation limit: tau_lim = 0.30 * sigma_R^0.72
    tau_burrill_lim = 0.30 * np.power(np.maximum(sigma_r, 1.0e-4), 0.72)
    burrill_margin_pct = 100.0 * (tau_burrill_lim - tau_c) / np.maximum(tau_burrill_lim, 1.0e-6)
    min_burrill_margin_pct = float(np.min(burrill_margin_pct[2:-2]))

    # Keller minimum expanded area ratio check
    ae_a0_actual = float(Z * np.trapezoid(chord_m, r_span)) / (math.pi * R * R)
    p_shaft_minus_pv = max(op.static_pressure_shaft_Pa - float(op.p_vapor_Pa), 1.0e3)
    ae_a0_keller = ((1.3 + 0.3 * Z) * max(op_res["T_rotor_N"], 0.0)) / (p_shaft_minus_pv * (D**2)) + 0.12
    keller_margin_pct = 100.0 * (ae_a0_actual - ae_a0_keller) / max(ae_a0_keller, 1.0e-4)

    # Smooth cavitation penalty objective (0 when strictly clear with >= 12% margin, positive quadratic penalty otherwise)
    deficit_burrill = np.maximum(12.0 - burrill_margin_pct[2:-2], 0.0) / 100.0
    deficit_keller = max(5.0 - keller_margin_pct, 0.0) / 100.0
    cavitation_penalty = float(np.mean(deficit_burrill**2) + deficit_keller**2 + 0.02 * np.mean(tau_c / np.maximum(tau_burrill_lim, 1e-4)))

    # 3. Open-Water Characteristics Sweep `K_T(J), 10*K_Q(J), eta_0(J)`
    if j_sweep is None:
        j_max_auto = max(1.15, min(1.65, J_design * 1.55))
        j_grid = np.linspace(0.15, j_max_auto, 17, dtype=np.float64)
    else:
        j_grid = np.asarray(j_sweep, dtype=np.float64)

    ow_kt: list[float] = []
    ow_kq: list[float] = []
    ow_10kq: list[float] = []
    ow_eta: list[float] = []
    for j_val in j_grid:
        pt = _solve_bemt_at_advance_ratio(
            J=float(j_val),
            spec=spec,
            r_span=r_span,
            chord_m=chord_m,
            phi_rad=phi_rad,
            toc=toc,
            foc=foc,
            wake_radial=None,
        )
        ow_kt.append(pt["K_T"])
        ow_kq.append(pt["K_Q"])
        ow_10kq.append(pt["ten_K_Q"])
        ow_eta.append(pt["eta_0"])

    thrust_err_rel = abs(op_res["T_total_N"] - float(op.thrust_req_N)) / max(float(op.thrust_req_N), 1.0)

    return {
        "J_design": J_design,
        "K_T_design": op_res["K_T"],
        "K_Q_design": op_res["K_Q"],
        "ten_K_Q_design": op_res["ten_K_Q"],
        "eta_0_design": op_res["eta_0"],
        "thrust_N": op_res["T_total_N"],
        "thrust_kN": op_res["T_total_N"] * 1.0e-3,
        "thrust_rotor_kN": op_res["T_rotor_N"] * 1.0e-3,
        "thrust_duct_kN": op_res["T_duct_N"] * 1.0e-3,
        "torque_Nm": op_res["Q_total_Nm"],
        "torque_kNm": op_res["Q_total_Nm"] * 1.0e-3,
        "thrust_target_kN": float(op.thrust_req_N) * 1.0e-3,
        "thrust_rel_error": thrust_err_rel,
        "min_burrill_margin_pct": min_burrill_margin_pct,
        "keller_AE_A0_req": ae_a0_keller,
        "actual_AE_A0": ae_a0_actual,
        "keller_margin_pct": keller_margin_pct,
        "cavitation_margin_pct": min(min_burrill_margin_pct, keller_margin_pct),
        "cavitation_penalty": cavitation_penalty,
        "radial_distribution": {
            "r_over_R": r_over_R.tolist(),
            "wake_w": w_rad.tolist(),
            "cl": op_res["cl"].tolist(),
            "cd": op_res["cd"].tolist(),
            "sigma_r": sigma_r.tolist(),
            "tau_c": tau_c.tolist(),
            "tau_burrill_lim": tau_burrill_lim.tolist(),
            "burrill_margin_pct": burrill_margin_pct.tolist(),
        },
        "open_water_curve": {
            "J": j_grid.tolist(),
            "K_T": ow_kt,
            "K_Q": ow_kq,
            "ten_K_Q": ow_10kq,
            "eta_0": ow_eta,
        },
    }
