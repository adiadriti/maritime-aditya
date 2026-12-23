"""
rudder.py — Coupled Rudder–Propeller–Nozzle Slipstream Hydrodynamics, DNV/ABS Rudder-Stock Scantlings,
Live ±35° 3D Viewport Mesh, and Watertight OpenCascade B-Rep STEP Export.

Supports 3 industrial steering configurations:
1. ``"spade"`` — Semi-Balanced / Spade NACA 0016 Rudder in propeller/nozzle slipstream.
2. ``"twisted_costa"`` — Wake-Adapted Twisted-Leading-Edge Rudder + Hub-Aligned Costa Propulsion Bulb
   (recovering rotational slipstream swirl into net positive axial thrust ``Delta_F_X(0 deg) > 0``).
3. ``"steerable_nozzle"`` — Steerable MARIN Kort Nozzle (``19A`` / ``37``) + Aft Stabilizer Fin pivoting
   around the vertical pintle/stock axis for high-authority tug/workboat steering even at ``J = 0`` Bollard Pull!

References:
- Molland, A. F. & Turnock, S. R. (2007), *Marine Rudders and Control Surfaces*, Butterworth-Heinemann.
- Söding, H. (1998), "Limits of Potential Theory in Rudder Flow Predictions", *Ship Technology Research*.
- DNV Rules for Classification: Ships (DNV-RU-SHIP) Pt.3 Ch.14 — Rudders & Steering.
- ABS Rules for Building and Classing Marine Vessels Pt.3 Ch.2 Sec.14 — Rudders.
- SOLAS Chapter II-1 Regulation 29.3.2 — Main Steering Gear (+35 deg to -30 deg in <= 28 s).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cadquery as cq
import numpy as np
import pyvista as pv
from OCP.BRep import BRep_Builder
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape

from . import cad, sections
from .frames import hand_sign
from .spec import BladeGeometry, NozzleSpec, OperatingCondition, RudderSpec

G0 = 9.80665


def _normalize_rudder_mode(mode: str) -> str:
    m = str(mode or "none").strip().lower()
    if m in ("none", "off", "false", ""):
        return "none"
    if "steer" in m or "nozzle" in m or "kort" in m:
        return "steerable_nozzle"
    if "twist" in m or "costa" in m or "bulb" in m:
        return "twisted_costa"
    return "spade"


def _rotate_xy_around_stock(
    pts_cfd: np.ndarray,
    x_stock: float,
    y_stock: float,
    helm_deg: float,
) -> np.ndarray:
    """Rotate 3D CFD-frame points ``(x, y, z)`` around vertical stock axis ``(x_stock, y_stock)`` by ``helm_deg``.

    Sign convention: ``helm_deg > 0`` deflects the trailing edge (+x aft of ``x_stock``) toward ``+y`` (starboard),
    generating lateral lift force toward port/starboard per ITTC manoeuvring axes.
    """
    if abs(float(helm_deg)) <= 1.0e-9:
        return pts_cfd.copy()
    d = math.radians(float(helm_deg))
    cd, sd = math.cos(d), math.sin(d)
    out = pts_cfd.copy()
    dx = pts_cfd[:, 0] - float(x_stock)
    dy = pts_cfd[:, 1] - float(y_stock)
    out[:, 0] = float(x_stock) + dx * cd - dy * sd
    out[:, 1] = float(y_stock) + dx * sd + dy * cd
    return out


def evaluate_rudder_interaction_and_scantlings(
    geom: BladeGeometry,
    cond: OperatingCondition,
    rudder_spec: RudderSpec,
    *,
    nozzle_spec: Optional[NozzleSpec] = None,
    T_total_N: Optional[float] = None,
    T_rotor_N: Optional[float] = None,
    Q_Nm: Optional[float] = None,
    class_society: str = "DNV+ABS",
    n_propellers: int = 1,
) -> Dict[str, Any]:
    """Evaluate coupled ±35° rudder/steerable-nozzle slipstream helm polars, Costa/twisted swirl-recovery thrust,
    rudder leading-edge cavitation inception margin, DNV/ABS rudder-stock diameter, and SOLAS steering-gear sizing.
    """
    mode = _normalize_rudder_mode(rudder_spec.mode)
    if mode == "none":
        return {"enabled": False, "mode": "none"}

    D = float(geom.D_m)
    R = 0.5 * D
    rho = float(cond.rho)
    n_prop = max(int(n_propellers or 1), 1)
    rpm = float(cond.shaft_rpm or 120.0)
    n_rps = max(rpm / 60.0, 0.05)
    omega = 2.0 * math.pi * n_rps

    T_tot = max(float(T_total_N if T_total_N is not None else cond.thrust_req_N), 10.0)
    T_rot = max(float(T_rotor_N if T_rotor_N is not None else T_tot), 10.0)
    Q_rot = max(float(Q_Nm if Q_Nm is not None else (0.045 * rho * (n_rps ** 2) * (D ** 5))), 1.0)

    V_S = max(float(cond.ship_speed_ms), 0.0)
    V_A = max(V_S * (1.0 - float(cond.wake_fraction_eff)), 0.0)
    A0 = 0.25 * math.pi * (D ** 2)

    # 1. Axial & Tangential Slipstream Velocities at the Rudder Plane (valid all the way down to V_S = 0 Bollard!)
    x_gap_m = max(float(rudder_spec.axial_gap_over_D), 0.16) * D
    has_duct = bool(nozzle_spec is not None and nozzle_spec.enabled and str(nozzle_spec.profile).lower() != "none")
    # Gutsche / Söding axial slipstream development factor k_x(x / R) in [0.5, 1.0]
    xi_r = x_gap_m / max(R, 1e-6)
    k_dev = 0.5 * (1.0 + xi_r / math.sqrt(1.0 + xi_r * xi_r))
    # For an accelerating Kort nozzle, exit jet expands slightly less than open vena-contracta
    jet_fac = 0.86 if (has_duct or mode == "steerable_nozzle") else 1.00
    v_jet_inf = math.sqrt(V_A * V_A + jet_fac * (2.0 * T_tot) / max(rho * A0, 1e-9))
    V_slip = V_A + k_dev * (v_jet_inf - V_A)
    V_slip = max(V_slip, 0.25)

    # Continuity slipstream radius R_slip at rudder plane: A0 * V_disk = A_slip * V_slip
    v_disk = 0.5 * (V_A + v_jet_inf)
    R_slip = R * math.sqrt(np.clip(v_disk / max(V_slip, 1e-6), 0.52, 1.05))

    # Mean circumferential swirl velocity u_t_mean in slipstream from angular momentum Q_rot = rho * A_disk * V_disk * r_eff * u_t
    r_eff = 0.70 * R
    u_t_slip = Q_rot / max(rho * A0 * max(v_disk, 0.25) * r_eff, 1e-6)
    swirl_angle_deg = math.degrees(math.atan2(u_t_slip, V_slip))
    eps_hand = hand_sign(geom.hand)  # +1 right-handed, -1 left-handed

    # 2. Rudder / Steerable-Nozzle Geometric Dimensions
    if mode == "steerable_nozzle":
        L_noz = max(float(nozzle_spec.length_over_D if nozzle_spec else 0.50), 0.35) * D
        b_span = 1.08 * D
        c_mean = L_noz * 1.28  # Shroud chord + aft stabilizer fin chord
        A_rudder = D * L_noz + 0.22 * (D ** 2)
        aspect_eff = 1.85  # Ring airfoil effective lifting aspect ratio (Brix / Oosterveld)
        stock_c_frac = 0.40
        z_arm_m = 0.24 * b_span  # Pintle + headbox dual-supported nozzle stock bending arm
        twist_le_deg = 0.0
        costa_on = False
    else:
        b_span = max(float(rudder_spec.span_over_D), 0.55) * D
        c_mean = max(float(rudder_spec.chord_over_D), 0.30) * D
        A_rudder = b_span * c_mean
        # Mirror image plane under hull stern counter boosts effective aspect ratio by ~1.65
        aspect_geom = b_span / max(c_mean, 1e-6)
        aspect_eff = 1.65 * aspect_geom
        stock_c_frac = float(np.clip(rudder_spec.stock_pos_over_c, 0.18, 0.38))
        # Cantilever spade / semi-balanced neck bearing bending arm (~0.45 * span)
        z_arm_m = 0.45 * b_span
        costa_on = (mode == "twisted_costa") and bool(rudder_spec.costa_bulb)
        twist_le_deg = float(np.clip(0.82 * swirl_angle_deg, 2.5, 7.5)) if mode == "twisted_costa" else 0.0

    # Fraction of rudder span immersed inside contracting propeller slipstream
    imm_slip_frac = float(np.clip((2.0 * R_slip) / max(b_span, 1e-6), 0.25, 1.0))
    # Dynamic pressure weighted over rudder area (slipstream core + outer wake flow)
    V_outer = max(0.85 * V_A, 0.0)
    q_eff = 0.5 * rho * (imm_slip_frac * (V_slip ** 2) + (1.0 - imm_slip_frac) * (V_outer ** 2))
    V_eff_rudder = math.sqrt(max(2.0 * q_eff / rho, 0.05))

    # Whicker & Fehlner finite-aspect-ratio lift slope + cross-flow drag
    dCL_dalpha = (2.0 * math.pi * aspect_eff) / (aspect_eff + math.sqrt(aspect_eff * aspect_eff + 4.0))
    if mode == "steerable_nozzle":
        dCL_dalpha *= 1.32  # Shroud jet deflection momentum vectoring factor

    # Swirl thrust recovery at zero helm for Twisted-LE + Costa Bulb (Molland & Turnock Ch. 11 / MAN Costa Bulb data)
    re_rud = max(V_eff_rudder * c_mean / max(cond.nu, 1e-9), 1.0e5)
    cf_rud = 0.075 / ((math.log10(re_rud) - 2.0) ** 2)
    toc = float(np.clip(rudder_spec.t_over_c, 0.10, 0.25))
    cd0_visc = 2.0 * cf_rud * (1.0 + 2.0 * toc + 60.0 * (toc ** 4))

    swirl_ke_power_frac = (u_t_slip / max(V_slip, 0.5)) ** 2
    if mode == "twisted_costa":
        # Twisted LE recovers ~45% of axial-projected swirl lift + Costa bulb attenuates hub vortex drag (~1.2% T)
        eta_swirl_rec = 0.48 + (0.16 if costa_on else 0.0)
        F_swirl_rec_N = eta_swirl_rec * (0.5 * rho * (u_t_slip ** 2) * (math.pi * R_slip * R_slip)) + (0.011 * T_tot if costa_on else 0.0)
    elif mode == "spade":
        # Untwisted straight rudder recovers a tiny fraction via straightened swirl, offset by incidence drag
        F_swirl_rec_N = 0.14 * (0.5 * rho * (u_t_slip ** 2) * (math.pi * R_slip * R_slip))
    else:
        F_swirl_rec_N = 0.0

    # Local static cavitation number at rudder upper slipstream core (z = z_shaft + 0.7*R_slip)
    h_rud_top = max(float(cond.shaft_immersion_m) - 0.70 * R_slip - float(cond.wave_trough_m), 0.25)
    p_stat_rud = max(float(cond.p_atm) + rho * G0 * h_rud_top - float(cond.p_vapour), 2500.0)
    v_loc_peak2 = (V_slip ** 2) + (u_t_slip ** 2)
    sigma_rudder = p_stat_rud / max(0.5 * rho * v_loc_peak2, 1.0)

    # 3. Sweep Helm Polar delta in [-max_helm_deg, +max_helm_deg]
    max_helm = float(np.clip(rudder_spec.max_helm_deg, 15.0, 45.0))
    helm_grid = np.linspace(-max_helm, +max_helm, 29)
    alpha_stall_deg = 27.5 if mode == "steerable_nozzle" else (24.5 if mode == "twisted_costa" else 22.5)
    # Small natural zero-helm asymmetry on untwisted single-screw spade rudder due to net upper/lower wake-swirl difference
    alpha_zero_asym_deg = (0.85 * eps_hand) if (mode == "spade" and n_prop == 1) else 0.0

    fy_kN_arr: List[float] = []
    dfx_kN_arr: List[float] = []
    cl_arr: List[float] = []
    cd_arr: List[float] = []
    drag_kN_arr: List[float] = []
    fn_N_arr: List[float] = []
    qh_kNm_arr: List[float] = []
    qtot_kNm_arr: List[float] = []
    cp_min_arr: List[float] = []
    xcp_c_arr: List[float] = []
    cav_free_arr: List[bool] = []

    for d_deg in helm_grid:
        a_eff_deg = float(d_deg) + alpha_zero_asym_deg
        a_rad = math.radians(a_eff_deg)
        abs_a_deg = abs(a_eff_deg)

        # Smooth nonlinear stall saturation + Whicker-Fehlner cross-flow lift
        if abs_a_deg <= alpha_stall_deg:
            stall_fac = 1.0 - 0.14 * ((abs_a_deg / alpha_stall_deg) ** 3)
        else:
            over = (abs_a_deg - alpha_stall_deg) / 14.0
            stall_fac = 0.86 * math.exp(-0.55 * (over ** 1.4)) * (alpha_stall_deg / max(abs_a_deg, 1e-6))

        cl_lin = dCL_dalpha * a_rad * stall_fac
        cl_cross = 0.85 * math.sin(a_rad) * abs(math.sin(a_rad)) * math.cos(a_rad)
        cl = cl_lin + cl_cross

        # Induced drag + profile drag + post-stall separation drag
        e_oswald = 0.86 if mode != "steerable_nozzle" else 0.78
        cd_ind = (cl * cl) / max(math.pi * aspect_eff * e_oswald, 0.5)
        cd_sep = 0.45 * (max(0.0, abs_a_deg - 0.80 * alpha_stall_deg) / 15.0) ** 2
        cd = cd0_visc + cd_ind + cd_sep

        L_N = q_eff * A_rudder * cl
        D_rud_N = q_eff * A_rudder * cd
        # Net axial force (+ = forward ship thrust gain, - = added rudder drag)
        dFx_N = (F_swirl_rec_N * math.cos(a_rad) ** 2) - D_rud_N
        if mode == "steerable_nozzle":
            # Vectoring Kort nozzle thrust by cos(delta) reduces forward thrust by T_noz * (1 - cos(delta))
            T_noz_est = max(T_tot - T_rot, 0.25 * T_tot)
            dFx_N -= T_noz_est * (1.0 - math.cos(math.radians(float(d_deg))))

        # Normal force perpendicular to rudder chord & chordwise center of pressure x_CP / c
        FN_N = L_N * math.cos(a_rad) + D_rud_N * math.sin(a_rad)
        # x_CP shifts aft from ~0.215 at small incidence toward ~0.37 at stall (Söding / Brix)
        w_stall = float(np.clip(abs_a_deg / max(alpha_stall_deg, 1.0), 0.0, 1.35))
        x_cp_c = (0.33 + 0.07 * min(w_stall, 1.0)) if mode == "steerable_nozzle" else (0.205 + 0.145 * (w_stall ** 1.35))

        Q_hydro_Nm = FN_N * (stock_c_frac - x_cp_c) * c_mean  # + restoring / - over-balanced
        # Bearing friction torque in neck/carrier bearings (mu_b ~ 0.06, r_bearing ~ 0.06*D)
        Q_fric_Nm = 0.06 * abs(FN_N) * (0.055 * D)
        Q_tot_Nm = abs(Q_hydro_Nm) + Q_fric_Nm

        # Suction-peak -Cp_min on rudder leading edge inside slipstream swirl!
        # Untwisted spade rudder suffers local swirl angle spike +swirl_angle_deg on one half of span!
        uncompensated_swirl_deg = max(0.0, swirl_angle_deg - twist_le_deg) if mode != "steerable_nozzle" else (0.35 * swirl_angle_deg)
        a_peak_local_rad = math.radians(abs_a_deg + uncompensated_swirl_deg)
        le_sharpness = 1.0 / max(toc, 0.08)
        neg_cp_min = 1.0 + 2.25 * toc + (0.68 * abs(cl)) + 0.26 * ((a_peak_local_rad * le_sharpness) ** 1.65)
        cav_ok = bool(neg_cp_min <= sigma_rudder)

        fy_kN_arr.append(round((L_N * n_prop) / 1000.0, 3))
        dfx_kN_arr.append(round((dFx_N * n_prop) / 1000.0, 3))
        cl_arr.append(round(float(cl), 4))
        cd_arr.append(round(float(cd), 4))
        drag_kN_arr.append(round((D_rud_N * n_prop) / 1000.0, 3))
        fn_N_arr.append(abs(FN_N))
        qh_kNm_arr.append(round(Q_hydro_Nm / 1000.0, 3))
        qtot_kNm_arr.append(round(Q_tot_Nm / 1000.0, 3))
        cp_min_arr.append(round(-neg_cp_min, 3))
        xcp_c_arr.append(round(x_cp_c, 4))
        cav_free_arr.append(cav_ok)

    # Determine cavitation-inception helm angle |delta_cav| [deg]
    cav_inc_helm_deg = max_helm
    for h_d, c_ok in zip(helm_grid, cav_free_arr):
        if h_d >= 0.0 and not c_ok:
            cav_inc_helm_deg = max(0.0, float(h_d) - (max_helm / 14.0))
            break

    idx_zero = int(np.argmin(np.abs(helm_grid)))
    dFx_0_kN = float(dfx_kN_arr[idx_zero])
    prop_saving_0_pct = 100.0 * (dFx_0_kN * 1000.0) / max(T_tot * n_prop, 1.0)
    max_fy_kN = float(np.max(np.abs(fy_kN_arr)))

    # 4. DNV-RU-SHIP Pt.3 Ch.14, ABS Pt.3 Ch.2 Sec.14 & LR Pt.3 Ch.13 Rudder-Stock & Bearing Scantlings
    # Rule rudder force C_R [N] (per rudder): IACS UR S10.2.1 / DNV Pt.3 Ch.14 Sec.1 [3.1.1] uses ahead speed V in knots!
    k1_aspect = (aspect_eff + 2.0) / 3.0
    k2_prof = 1.35 if mode == "steerable_nozzle" else (1.15 if mode == "twisted_costa" else 1.10)
    k3_loc = 1.15  # directly behind propeller (slipstream amplification included in K_3)
    V_S_kn = V_S / 0.5144444444444445
    CR_dnv_N = 132.0 * A_rudder * (V_S_kn ** 2) * min(k1_aspect, 1.33) * k2_prof * k3_loc
    CR_gov_N = max(float(np.max(fn_N_arr)), CR_dnv_N)

    # Governing stock torque Q_R [N*m] (floor travel >= 0.10 * c_mean per DNV-RU-SHIP Pt.3 Ch.14 Sec.1 [3.2])
    QR_min_rule_Nm = CR_gov_N * max(abs(stock_c_frac - 0.33), 0.10) * c_mean
    QR_hydro_max_Nm = 1000.0 * float(np.max(np.abs(qh_kNm_arr)))
    QR_gov_Nm = max(QR_hydro_max_Nm, QR_min_rule_Nm)

    # Material factor k_r (IACS UR S10 / DNV-RU-SHIP Pt.3 Ch.14: ReH_ref = 235 MPa)
    ReH_MPa = max(float(rudder_spec.material_yield_MPa), 205.0)
    k_r = ((235.0 / ReH_MPa) ** 0.75) if ReH_MPa > 235.0 else (235.0 / ReH_MPa)

    # DNV Upper Stock Diameter (pure torsion at tiller): d_t = 4.2 * (Q_R * k_r)^(1/3) [mm]
    d_t_dnv_mm = 4.2 * ((QR_gov_Nm * k_r) ** (1.0 / 3.0))
    # DNV Lower Neck Stock Diameter (combined bending M_b + torsion Q_R): d_s = d_t * (1 + 4/3 * (M_b / Q_R)^2)^(1/6)
    Mb_gov_Nm = CR_gov_N * z_arm_m
    d_s_dnv_mm = d_t_dnv_mm * ((1.0 + (4.0 / 3.0) * ((Mb_gov_Nm / max(QR_gov_Nm, 1.0)) ** 2)) ** (1.0 / 6.0))

    # ABS Pt.3 Ch.2 Sec.14 cross-check: equivalent von Mises stress <= 0.50 * ReH (SF >= 2.0 on yield)
    sigma_allow_MPa = 0.50 * ReH_MPa
    m_eq_Nm = math.sqrt(Mb_gov_Nm * Mb_gov_Nm + 0.75 * QR_gov_Nm * QR_gov_Nm)
    # sigma_e = 32 * M_eq / (pi * d^3) <= sigma_allow
    d_s_abs_mm = 1000.0 * (((32.0 * m_eq_Nm) / (math.pi * sigma_allow_MPa * 1.0e6)) ** (1.0 / 3.0))

    # LR Pt.3 Ch.13 Sec.3 cross-check (IACS UR S10.4 torsion + bending stock rule: d_t = 4.2 * (Q_R * k_r)^(1/3))
    d_s_lr_mm = 4.2 * ((QR_gov_Nm * k_r) ** (1.0 / 3.0)) * ((1.0 + (4.0 / 3.0) * ((Mb_gov_Nm / max(QR_gov_Nm, 1.0)) ** 2)) ** (1.0 / 6.0))

    # Neck bearing projected pressure guard (DNV synthetic/bronze liner p_b <= 5.5 MPa with L_liner = 1.25 * d_s)
    r_neck_prelim_N = (1.38 if mode != "steerable_nozzle" else 0.68) * CR_gov_N
    d_s_bearing_mm = math.sqrt(r_neck_prelim_N / (1.25 * 5.5))

    soc_rud = str(class_society or "DNV+ABS").upper()
    d_s_req_mm = max(d_s_dnv_mm, d_s_abs_mm, d_s_lr_mm if "LR" in soc_rud else 0.0, d_s_bearing_mm, 35.0)
    # Select standard marine forged stock bar diameter (>= 8% class safety margin, rounded up to 5 mm step)
    step_mm = 2.0 if d_s_req_mm < 80.0 else 5.0
    d_s_actual_mm = math.ceil((1.08 * d_s_req_mm) / step_mm) * step_mm
    d_m_actual = d_s_actual_mm * 1.0e-3
    w_sec_m3 = (math.pi * (d_m_actual ** 3)) / 32.0
    sigma_b_MPa = (Mb_gov_Nm / max(w_sec_m3, 1e-12)) * 1.0e-6
    tau_t_MPa = (QR_gov_Nm / max(2.0 * w_sec_m3, 1e-12)) * 1.0e-6
    sigma_eq_MPa = math.sqrt(sigma_b_MPa * sigma_b_MPa + 3.0 * tau_t_MPa * tau_t_MPa)
    sf_yield_stock = ReH_MPa / max(sigma_eq_MPa, 1e-6)
    sf_allow_stock = sigma_allow_MPa / max(sigma_eq_MPa, 1e-6)

    # Neck & carrier bearing reaction forces and projected liner pressure (L_liner = 1.2 * d_s)
    R_neck_kN = (1.38 * CR_gov_N) / 1000.0 if mode != "steerable_nozzle" else (0.68 * CR_gov_N) / 1000.0
    R_carrier_kN = (0.38 * CR_gov_N) / 1000.0 if mode != "steerable_nozzle" else (0.42 * CR_gov_N) / 1000.0
    h_liner_mm = 1.25 * d_s_actual_mm
    p_bearing_MPa = (R_neck_kN * 1000.0) / max(d_s_actual_mm * h_liner_mm, 1.0)  # N / mm^2 == MPa

    # 5. SOLAS Reg. 29.3.2 Electro-Hydraulic Steering Gear Sizing (+35 deg -> -30 deg in <= 28 s)
    slew_rad_s = math.radians(65.0) / 28.0
    Q_sg_design_kNm = 1.15 * max(float(np.max(qtot_kNm_arr)), QR_gov_Nm / 1000.0)
    # Peak HPU hydraulic shaft power (assuming 78% hydraulic pump + mechanical efficiency)
    P_hpu_kW = (Q_sg_design_kNm * slew_rad_s) / 0.78
    # Twin Rapson-slide hydraulic ram bore at 160 bar working pressure, tiller radius R_tiller = 2.6 * d_s
    r_tiller_m = max(2.6 * d_m_actual, 0.22 * D)
    F_ram_N = (Q_sg_design_kNm * 1000.0) / max(2.0 * r_tiller_m * math.cos(math.radians(35.0)) ** 2, 1e-4)
    p_work_Pa = 160.0e5  # 160 bar
    d_ram_mm = 1000.0 * math.sqrt((4.0 * F_ram_N) / (math.pi * p_work_Pa))

    scantlings_ok = bool(d_s_actual_mm >= d_s_req_mm and sf_allow_stock >= 1.0 and p_bearing_MPa <= 7.5)

    mode_labels = {
        "spade": "Semi-Balanced Spade Rudder (NACA 0016)",
        "twisted_costa": "Wake-Adapted Twisted-LE Rudder + Costa Bulb" if costa_on else "Wake-Adapted Twisted-LE Rudder",
        "steerable_nozzle": f"Steerable MARIN Kort Nozzle ({nozzle_spec.profile if nozzle_spec else '19A'}) + Fin",
    }

    return {
        "enabled": True,
        "mode": mode,
        "label": mode_labels.get(mode, mode),
        "costa_bulb": costa_on,
        "twist_le_deg": round(twist_le_deg, 2),
        "span_m": round(b_span, 4),
        "chord_mean_m": round(c_mean, 4),
        "area_m2": round(A_rudder, 4),
        "aspect_ratio_eff": round(aspect_eff, 3),
        "V_slip_ms": round(V_slip, 3),
        "swirl_angle_deg": round(swirl_angle_deg, 2),
        "sigma_rudder": round(sigma_rudder, 3),
        "cav_inception_helm_deg": round(cav_inc_helm_deg, 1),
        "max_side_force_kN": round(max_fy_kN, 3),
        "zero_helm_thrust_gain_kN": round(dFx_0_kN, 3),
        "swirl_thrust_bonus_0deg_kN": round(dFx_0_kN, 3),
        "propulsion_saving_pct": round(prop_saving_0_pct, 2),
        "delta_eta_propulsive_pct": round(prop_saving_0_pct, 2),
        "scantlings": {
            "rule": str(class_society),
            "material_ReH_MPa": round(ReH_MPa, 1),
            "k_r": round(k_r, 4),
            "CR_governing_kN": round(CR_gov_N / 1000.0, 3),
            "QR_governing_kNm": round(QR_gov_Nm / 1000.0, 3),
            "Mb_neck_kNm": round(Mb_gov_Nm / 1000.0, 3),
            "d_upper_torsion_mm": round(d_t_dnv_mm, 1),
            "d_neck_dnv_mm": round(d_s_dnv_mm, 1),
            "d_neck_abs_mm": round(d_s_abs_mm, 1),
            "d_s_dnv_mm": round(d_s_dnv_mm, 1),
            "d_s_abs_mm": round(d_s_abs_mm, 1),
            "d_s_lr_mm": round(d_s_lr_mm, 1),
            "CR_dnv_rule_kN": round(CR_dnv_N / 1000.0, 3),
            "d_stock_required_mm": round(d_s_req_mm, 1),
            "d_stock_actual_mm": round(d_s_actual_mm, 1),
            "d_s_adopted_mm": round(d_s_actual_mm, 1),
            "sigma_eq_MPa": round(sigma_eq_MPa, 2),
            "sigma_allow_MPa": round(sigma_allow_MPa, 2),
            "SF_yield": round(sf_yield_stock, 2),
            "SF_allow": round(sf_allow_stock, 2),
            "R_neck_bearing_kN": round(R_neck_kN, 2),
            "R_carrier_bearing_kN": round(R_carrier_kN, 2),
            "bearing_pressure_MPa": round(p_bearing_MPa, 2),
            "scantlings_passed": scantlings_ok,
            "scantlings_pass": scantlings_ok,
        },
        "steering_gear": {
            "standard": "SOLAS II-1 Reg. 29 (+35° → -30° in 28 s)",
            "solas_time_s": 28.0,
            "design_torque_kNm": round(Q_sg_design_kNm, 3),
            "slew_rate_deg_s": round(65.0 / 28.0, 3),
            "ram_bore_mm_at_160bar": round(d_ram_mm, 1),
            "ram_bore_mm": round(d_ram_mm, 1),
            "tiller_radius_m": round(r_tiller_m, 3),
            "HPU_power_kW": round(P_hpu_kW, 2),
            "P_hpu_kW": round(P_hpu_kW, 2),
        },
        "polar": {
            "helm_deg": [round(float(x), 2) for x in helm_grid],
            "CL": cl_arr,
            "CD": cd_arr,
            "Fy_kN": fy_kN_arr,
            "F_Y_kN": fy_kN_arr,
            "D_rudder_kN": drag_kN_arr,
            "dFx_kN": dfx_kN_arr,
            "Q_hydro_kNm": qh_kNm_arr,
            "Q_total_kNm": qtot_kNm_arr,
            "cp_min": cp_min_arr,
            "x_cp_over_c": xcp_c_arr,
            "cavitation_free": cav_free_arr,
        },
    }


def _naca00xx_twisted_ring_cfd(
    z_val: float,
    chord_m: float,
    t_over_c: float,
    x_stock_m: float,
    y_shaft_m: float,
    stock_pos_over_c: float,
    twist_deg: float,
    n_xi: int = 25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 3D upper (+y starboard) & lower (-y port) foil curves at vertical elevation ``z_val``
    in ship CFD coordinates (before helm rotation), including smooth leading-edge wake-swirl twist!
    """
    xi = sections.cosine_chord_grid(n_xi)
    # Standard NACA 00xx symmetric thickness distribution with finite blunt TE
    yt_nd = 5.0 * float(t_over_c) * (
        0.2969 * np.sqrt(np.maximum(xi, 0.0))
        - 0.1260 * xi
        - 0.3516 * (xi ** 2)
        + 0.2843 * (xi ** 3)
        - 0.1015 * (xi ** 4)
    )
    yt_m = np.maximum(yt_nd * float(chord_m), 0.0)
    min_te = max(0.012 * float(chord_m), 4.0e-4)
    if 2.0 * yt_m[-1] < min_te:
        yt_m[-1] = 0.5 * min_te

    # Parabolic forward-camber / leading-edge twist deflection (shifts nose laterally into oncoming swirl while TE stays straight!)
    tw_rad = math.radians(float(twist_deg))
    # Nose deflects by c * stock_pos * tan(tw_rad) at xi = 0, decaying smoothly to 0 for xi >= 0.45
    le_env = np.clip(1.0 - xi / 0.48, 0.0, 1.0) ** 2.0
    y_cam_m = float(chord_m) * 0.32 * math.tan(tw_rad) * le_env

    x_le = float(x_stock_m) - float(stock_pos_over_c) * float(chord_m)
    x_pts = x_le + xi * float(chord_m)
    z_pts = np.full_like(x_pts, float(z_val))

    pu = np.column_stack([x_pts, float(y_shaft_m) + y_cam_m + yt_m, z_pts])
    pl = np.column_stack([x_pts, float(y_shaft_m) + y_cam_m - yt_m, z_pts])
    pl[0] = pu[0]
    return pu, pl


def _rings_to_closed_polydata(
    sections_ul: Sequence[Tuple[np.ndarray, np.ndarray]],
    to_view_fn,
) -> pv.PolyData:
    """Convert ``[(pu, pl), ...]`` spanwise rings into a closed watertight PyVista ``PolyData``."""
    rings: List[np.ndarray] = []
    for pu, pl in sections_ul:
        ring = np.vstack([pl[::-1], pu[1:]])
        rings.append(to_view_fn(ring))

    ns = len(rings)
    nr = len(rings[0])
    bot_cap = rings[0].mean(axis=0, keepdims=True)
    top_cap = rings[-1].mean(axis=0, keepdims=True)
    pts = np.vstack(rings + [bot_cap, top_cap])
    bot_i = ns * nr
    top_i = ns * nr + 1

    faces: List[int] = []
    for i in range(ns - 1):
        for j in range(nr):
            j2 = (j + 1) % nr
            faces += [4, i * nr + j, i * nr + j2, (i + 1) * nr + j2, (i + 1) * nr + j]
    for j in range(nr):
        j2 = (j + 1) % nr
        faces += [3, j2, j, bot_i]
        bt = (ns - 1) * nr
        faces += [3, bt + j, bt + j2, top_i]

    return pv.PolyData(pts, np.asarray(faces, dtype=np.int64)).triangulate().clean(tolerance=1.0e-7)


def _build_revolved_axis_x_polydata(
    x_arr: np.ndarray,
    r_arr: np.ndarray,
    y0: float,
    z0: float,
    x_stock: float,
    helm_deg: float,
    to_view_fn,
    n_theta: int = 36,
) -> pv.PolyData:
    """Build a watertight revolved body around ``(y0, z0)`` along ``x_arr`` (e.g. Costa Propulsion Bulb),
    rotated around ``(x_stock, y0)`` by ``helm_deg``.
    """
    th = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    XA, THA = np.meshgrid(x_arr, th, indexing="ij")
    RA, _ = np.meshgrid(r_arr, th, indexing="ij")
    pts_cfd = np.column_stack([
        XA.ravel(),
        (float(y0) + RA * np.sin(THA)).ravel(),
        (float(z0) + RA * np.cos(THA)).ravel(),
    ])
    pts_rot = _rotate_xy_around_stock(pts_cfd, x_stock, y0, helm_deg)
    pts_v = to_view_fn(pts_rot)
    nx = len(x_arr)
    faces: List[int] = []
    for i in range(nx - 1):
        for j in range(n_theta):
            j2 = (j + 1) % n_theta
            faces += [4, i * n_theta + j, i * n_theta + j2, (i + 1) * n_theta + j2, (i + 1) * n_theta + j]
    return pv.PolyData(pts_v, np.asarray(faces, dtype=np.int64)).triangulate().clean(tolerance=1.0e-7)


def _build_vertical_stock_cylinder_polydata(
    x_stock: float,
    y_stock: float,
    z_bot: float,
    z_top: float,
    radius_m: float,
    to_view_fn,
    n_theta: int = 28,
) -> pv.PolyData:
    """Build a closed vertical cylinder representing the forged steel rudder / nozzle stock."""
    zs = np.array([z_bot, z_bot, z_top, z_top], dtype=float)
    rs = np.array([0.0, radius_m, radius_m, 0.0], dtype=float)
    th = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    ZA, THA = np.meshgrid(zs, th, indexing="ij")
    RA, _ = np.meshgrid(rs, th, indexing="ij")
    pts_cfd = np.column_stack([
        (float(x_stock) + RA * np.cos(THA)).ravel(),
        (float(y_stock) + RA * np.sin(THA)).ravel(),
        ZA.ravel(),
    ])
    pts_v = to_view_fn(pts_cfd)
    faces: List[int] = []
    for i in range(len(zs) - 1):
        for j in range(n_theta):
            j2 = (j + 1) % n_theta
            faces += [4, i * n_theta + j, i * n_theta + j2, (i + 1) * n_theta + j2, (i + 1) * n_theta + j]
    return pv.PolyData(pts_v, np.asarray(faces, dtype=np.int64)).triangulate().clean(tolerance=1.0e-7)


def _compute_rudder_placement(
    geom: BladeGeometry,
    rudder_spec: RudderSpec,
    nozzle_spec: Optional[NozzleSpec] = None,
) -> Dict[str, float]:
    """Resolve physical CFD-frame stock position, leading-edge clearance, span bounds & stock diameter."""
    D = float(geom.D_m)
    xp, yp, zp = float(geom.disk_center_cfd_m[0]), float(geom.disk_center_cfd_m[1]), float(geom.disk_center_cfd_m[2])
    mode = _normalize_rudder_mode(rudder_spec.mode)
    hub_aft_x = float(np.max(geom.hub_x_m)) if len(geom.hub_x_m) else 0.14 * D

    if mode == "steerable_nozzle":
        L_noz = max(float(nozzle_spec.length_over_D if nozzle_spec else 0.50), 0.35) * D
        # Steerable Kort nozzle pivots directly around the rotor/throat vertical pintle axis!
        x_stock = xp
        x_fin_le = xp + 0.46 * L_noz
        c_fin = 0.32 * D
        b_span = 1.06 * D
        return {
            "mode": mode,
            "x_stock": x_stock,
            "y_stock": yp,
            "z_shaft": zp,
            "x_le_mid": x_fin_le,
            "c_root": 1.08 * c_fin,
            "c_tip": 0.85 * c_fin,
            "b_span": b_span,
            "z_bot": zp - 0.50 * b_span,
            "z_top": zp + 0.50 * b_span,
            "r_stock": 0.042 * D,
        }

    has_duct = bool(nozzle_spec is not None and nozzle_spec.enabled and str(nozzle_spec.profile).lower() != "none")
    noz_aft_x = (0.52 * float(nozzle_spec.length_over_D) * D) if has_duct and nozzle_spec else 0.0
    gap_req = max(float(rudder_spec.axial_gap_over_D) * D, hub_aft_x + 0.07 * D, noz_aft_x + 0.08 * D)
    c_mean = max(float(rudder_spec.chord_over_D), 0.30) * D
    taper = float(np.clip(rudder_spec.taper_ratio, 0.55, 1.0))
    c_root = (2.0 * c_mean) / (1.0 + taper)
    c_tip = c_root * taper
    stock_frac = float(np.clip(rudder_spec.stock_pos_over_c, 0.20, 0.36))
    x_le_mid = xp + gap_req
    x_stock = x_le_mid + stock_frac * c_mean
    b_span = max(float(rudder_spec.span_over_D), 0.60) * D
    return {
        "mode": mode,
        "x_stock": x_stock,
        "y_stock": yp,
        "z_shaft": zp,
        "x_le_mid": x_le_mid,
        "c_root": c_root,
        "c_tip": c_tip,
        "b_span": b_span,
        "z_bot": zp - 0.52 * b_span,
        "z_top": zp + 0.48 * b_span,
        "r_stock": 0.044 * D,
    }


def build_rudder_polydata(
    geom: BladeGeometry,
    rudder_spec: RudderSpec,
    *,
    nozzle_spec: Optional[NozzleSpec] = None,
    helm_deg: Optional[float] = None,
    offset_cfd_to_model: np.ndarray = np.zeros(3),
    view_scale: float = 1.0,
    model_disk_cfd: Optional[np.ndarray] = None,
) -> Dict[str, pv.PolyData]:
    """Build watertight 3D PyVista ``PolyData`` meshes for the Rudder Foil (+ Costa Bulb) and Rudder Stock,
    smoothly rotated around the stock axis by ``helm_deg`` [deg].
    """
    mode = _normalize_rudder_mode(rudder_spec.mode)
    if mode == "none" or geom is None or len(geom.stations) < 2:
        return {"rudder": pv.PolyData(), "rudder_stock": pv.PolyData()}

    off = np.asarray(offset_cfd_to_model, dtype=float).reshape(3)
    s_view = max(float(view_scale or 1.0), 1.0e-9)
    c_ship = np.asarray(geom.disk_center_cfd_m, dtype=float).reshape(3)
    c_mod = (
        np.asarray(model_disk_cfd, dtype=float).reshape(3)
        if model_disk_cfd is not None
        else (c_ship / s_view)
    )

    def _to_view(pts_ship_cfd: np.ndarray) -> np.ndarray:
        return (pts_ship_cfd - c_ship[None, :]) / s_view + (c_mod + off)[None, :]

    delta = float(rudder_spec.helm_preview_deg if helm_deg is None else helm_deg)
    pl = _compute_rudder_placement(geom, rudder_spec, nozzle_spec)
    x_stock = pl["x_stock"]
    y_stock = pl["y_stock"]
    z_shaft = pl["z_shaft"]
    z_bot, z_top = pl["z_bot"], pl["z_top"]
    c_root, c_tip = pl["c_root"], pl["c_tip"]
    D = float(geom.D_m)
    eps_h = hand_sign(geom.hand)

    n_span = 19
    zs = np.linspace(z_bot, z_top, n_span)
    u_top_to_bot = (z_top - zs) / max(z_top - z_bot, 1e-9)  # 0 at top root -> 1 at bottom sole
    chords = c_root + (c_tip - c_root) * u_top_to_bot

    # Smooth S-curve leading-edge swirl-adaptation twist across shaftline for twisted_costa
    twist_amp = 5.6 * eps_h if mode == "twisted_costa" else 0.0
    twists = twist_amp * np.tanh((zs - z_shaft) / max(0.085 * D, 1e-4))
    stock_frac = 0.12 if mode == "steerable_nozzle" else float(np.clip(rudder_spec.stock_pos_over_c, 0.20, 0.36))
    x_anchor = pl["x_le_mid"] + stock_frac * 0.5 * (c_root + c_tip) if mode == "steerable_nozzle" else x_stock
    toc_use = 0.13 if mode == "steerable_nozzle" else float(np.clip(rudder_spec.t_over_c, 0.10, 0.24))

    rings_rot: List[Tuple[np.ndarray, np.ndarray]] = []
    for z_v, c_v, tw_v in zip(zs, chords, twists):
        pu, pl_r = _naca00xx_twisted_ring_cfd(
            float(z_v), float(c_v), toc_use, x_anchor, y_stock, stock_frac, float(tw_v), n_xi=25,
        )
        pu_r = _rotate_xy_around_stock(pu, x_stock, y_stock, delta)
        pl_rr = _rotate_xy_around_stock(pl_r, x_stock, y_stock, delta)
        rings_rot.append((pu_r, pl_rr))

    foil_poly = _rings_to_closed_polydata(rings_rot, _to_view)

    # Optional Streamlined Costa Propulsion Bulb integrated on the rudder at shaft height z_shaft!
    if mode == "twisted_costa" and bool(rudder_spec.costa_bulb):
        r_bulb_max = max(0.54 * float(geom.r_hub_m), 0.048 * D)
        c_mid = 0.5 * (c_root + c_tip)
        x_le_b = x_stock - stock_frac * c_mid
        x_b0 = x_le_b - 0.06 * c_mid
        x_b1 = x_le_b + 0.52 * c_mid
        s_b = np.linspace(0.0, 1.0, 24)
        xb_arr = x_b0 + s_b * (x_b1 - x_b0)
        # Peak of sqrt(s)*(1-s)^0.80 is ~0.415 at s=0.385 -> scale by 2.40 so max(rb_arr) == r_bulb_max
        rb_arr = r_bulb_max * np.sqrt(np.maximum(s_b, 0.0)) * ((1.0 - s_b) ** 0.80) * 2.40
        rb_arr[0] = 0.0
        rb_arr[-1] = 0.0
        bulb_poly = _build_revolved_axis_x_polydata(xb_arr, rb_arr, y_stock, z_shaft, x_stock, delta, _to_view, n_theta=32)
        foil_poly = foil_poly.merge(bulb_poly).clean(tolerance=1.0e-7)

    # Vertical forged steel rudder/pintle stock extending into the stern counter / hull headbox
    z_stock_bot = (z_shaft + 0.50 * D) if mode == "steerable_nozzle" else (z_top - 0.06 * D)
    z_stock_top = z_top + 0.28 * D
    stock_poly = _build_vertical_stock_cylinder_polydata(
        x_stock, y_stock, z_stock_bot, z_stock_top, pl["r_stock"], _to_view, n_theta=28,
    )
    return {"rudder": foil_poly, "rudder_stock": stock_poly, "x_stock_cfd": x_stock, "y_stock_cfd": y_stock}


def rotate_polydata_helm_cfd(
    poly: pv.PolyData,
    geom: BladeGeometry,
    helm_deg: float,
    *,
    offset_cfd_to_model: np.ndarray = np.zeros(3),
    view_scale: float = 1.0,
    model_disk_cfd: Optional[np.ndarray] = None,
) -> pv.PolyData:
    """Rotate an existing viewport ``pv.PolyData`` (e.g., Kort nozzle shroud in ``steerable_nozzle`` mode)
    around the vertical rotor/nozzle pintle axis by ``helm_deg`` [deg].
    """
    if poly is None or poly.n_points == 0 or abs(float(helm_deg)) <= 1.0e-6:
        return poly
    off = np.asarray(offset_cfd_to_model, dtype=float).reshape(3)
    s_view = max(float(view_scale or 1.0), 1.0e-9)
    c_ship = np.asarray(geom.disk_center_cfd_m, dtype=float).reshape(3)
    c_mod = (
        np.asarray(model_disk_cfd, dtype=float).reshape(3)
        if model_disk_cfd is not None
        else (c_ship / s_view)
    )
    pivot_view = c_mod + off
    d = math.radians(float(helm_deg))
    cd, sd = math.cos(d), math.sin(d)
    out = poly.copy(deep=True)
    pts = out.points.copy()
    dx = pts[:, 0] - pivot_view[0]
    dy = pts[:, 1] - pivot_view[1]
    pts[:, 0] = pivot_view[0] + dx * cd - dy * sd
    pts[:, 1] = pivot_view[1] + dx * sd + dy * cd
    out.points = pts
    return out


def build_rudder_solid_ocp(
    geom: BladeGeometry,
    rudder_spec: RudderSpec,
    *,
    nozzle_spec: Optional[NozzleSpec] = None,
    helm_deg: Optional[float] = None,
) -> TopoDS_Shape:
    """Build a watertight ``BRepCheck_Analyzer``-valid OpenCascade B-Rep assembly for the Rudder,
    Costa Bulb (when active), and Forged Rudder Stock in exact metre units.
    """
    mode = _normalize_rudder_mode(rudder_spec.mode)
    if mode == "none":
        raise ValueError("Cannot build rudder STEP solid when rudder_spec.mode == 'none'.")

    delta = float(rudder_spec.helm_preview_deg if helm_deg is None else helm_deg)
    pl = _compute_rudder_placement(geom, rudder_spec, nozzle_spec)
    x_stock, y_stock, z_shaft = pl["x_stock"], pl["y_stock"], pl["z_shaft"]
    z_bot, z_top = pl["z_bot"], pl["z_top"]
    c_root, c_tip = pl["c_root"], pl["c_tip"]
    D = float(geom.D_m)
    eps_h = hand_sign(geom.hand)

    n_sec = 9
    zs = np.linspace(z_bot, z_top, n_sec)
    u_tb = (z_top - zs) / max(z_top - z_bot, 1e-9)
    chords = c_root + (c_tip - c_root) * u_tb
    twist_amp = 5.6 * eps_h if mode == "twisted_costa" else 0.0
    twists = twist_amp * np.tanh((zs - z_shaft) / max(0.085 * D, 1e-4))
    stock_frac = 0.12 if mode == "steerable_nozzle" else float(np.clip(rudder_spec.stock_pos_over_c, 0.20, 0.36))
    x_anchor = pl["x_le_mid"] + stock_frac * 0.5 * (c_root + c_tip) if mode == "steerable_nozzle" else x_stock
    toc_use = 0.13 if mode == "steerable_nozzle" else float(np.clip(rudder_spec.t_over_c, 0.10, 0.24))

    wires: List[cq.Wire] = []
    for z_v, c_v, tw_v in zip(zs, chords, twists):
        pu, pl_r = _naca00xx_twisted_ring_cfd(
            float(z_v), float(c_v), toc_use, x_anchor, y_stock, stock_frac, float(tw_v), n_xi=21,
        )
        pu_r = _rotate_xy_around_stock(pu, x_stock, y_stock, delta)
        pl_rr = _rotate_xy_around_stock(pl_r, x_stock, y_stock, delta)
        wires.append(cad._make_3edge_wire_cq(pu_r, pl_rr))

    foil_solid = cq.Solid.makeLoft(wires, ruled=False)
    foil_ocp = cad._fix_ocp_shape(foil_solid.wrapped)
    if not BRepCheck_Analyzer(foil_ocp).IsValid():
        foil_ocp = cad._fix_ocp_shape(cq.Solid.makeLoft(wires, ruled=True).wrapped)

    z_stock_bot = (z_shaft + 0.50 * D) if mode == "steerable_nozzle" else (z_top - 0.06 * D)
    h_stock = max((z_top + 0.28 * D) - z_stock_bot, 0.05 * D)
    stock_solid = cq.Solid.makeCylinder(
        pl["r_stock"],
        h_stock,
        pnt=cq.Vector(x_stock, y_stock, z_stock_bot),
        dir=cq.Vector(0.0, 0.0, 1.0),
    )

    parts_ocp: List[TopoDS_Shape] = [foil_ocp, cad._fix_ocp_shape(stock_solid.wrapped)]

    if mode == "twisted_costa" and bool(rudder_spec.costa_bulb):
        r_bulb = max(0.54 * float(geom.r_hub_m), 0.048 * D)
        c_mid = 0.5 * (c_root + c_tip)
        x_le_b = x_stock - stock_frac * c_mid
        x_b0 = x_le_b - 0.06 * c_mid
        x_b1 = x_le_b + 0.52 * c_mid
        s_b = np.linspace(0.0, 1.0, 19)
        xb = x_b0 + s_b * (x_b1 - x_b0)
        rb = r_bulb * np.sqrt(np.maximum(s_b, 0.0)) * ((1.0 - s_b) ** 0.80) * 2.40
        rb[0] = 0.0
        rb[-1] = 0.0
        pts_prof = [cq.Vector(float(xv), y_stock, z_shaft + float(rv)) for xv, rv in zip(xb, rb)]
        e_arc = cq.Edge.makeSpline(pts_prof)
        e_ax = cq.Edge.makeLine(pts_prof[-1], pts_prof[0])
        f_bulb = cq.Face.makeFromWires(cq.Wire.assembleEdges([e_arc, e_ax]))
        s_bulb = cq.Solid.revolve(f_bulb, 360.0, cq.Vector(x_b0, y_stock, z_shaft), cq.Vector(1.0, 0.0, 0.0))
        if abs(delta) > 1.0e-9:
            s_bulb = s_bulb.rotate((x_stock, y_stock, z_shaft), (x_stock, y_stock, z_shaft + 1.0), delta)
        parts_ocp.append(cad._fix_ocp_shape(s_bulb.wrapped))

    builder = BRep_Builder()
    comp = TopoDS_Compound()
    builder.MakeCompound(comp)
    for shp in parts_ocp:
        builder.Add(comp, shp)
    fixed = cad._fix_ocp_shape(comp)
    if not BRepCheck_Analyzer(fixed).IsValid():
        raise RuntimeError("BRepCheck_Analyzer failed on rudder B-Rep solid.")
    return fixed


def export_rudder_step(
    geom: BladeGeometry,
    rudder_spec: RudderSpec,
    out_dir: Union[str, Path],
    *,
    nozzle_spec: Optional[NozzleSpec] = None,
    helm_deg: Optional[float] = None,
) -> Optional[str]:
    """Export watertight ``propeller_rudder.step`` in exact metre units and validate via ``BRepCheck_Analyzer``."""
    mode = _normalize_rudder_mode(rudder_spec.mode)
    if mode == "none":
        return None
    od = Path(out_dir)
    if od.suffix.lower() in (".step", ".stp"):
        od.parent.mkdir(parents=True, exist_ok=True)
        target_step = od
    else:
        od.mkdir(parents=True, exist_ok=True)
        target_step = od / "propeller_rudder.step"
    shp = build_rudder_solid_ocp(geom, rudder_spec, nozzle_spec=nozzle_spec, helm_deg=helm_deg)
    step_path = cad.write_step_file(shp, target_step)
    _, ok = cad.read_and_validate_step(step_path)
    if not ok:
        raise RuntimeError(f"Exported rudder STEP failed BRepCheck_Analyzer: {step_path}")
    return str(step_path)
