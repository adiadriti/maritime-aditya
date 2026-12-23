"""Compare a selected blade and a B-series reference using one fixed-geometry
lifting-line model at the same thrust and radial mean wake. The section model
does not resolve acoustic loads or cavitation on the stock geometry.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .. import propeller as pr
from .lifting_line import glauert_induction_matrices, glauert_radial_grid, ittc78_hoerner_section_cd, structural_thickness_over_D

# Normalized Wageningen B-Series chord distribution c(x) / c_max across x = r/R
_BSERIES_XR = np.array([0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00], dtype=float)
_BSERIES_C_NORM = np.array([0.736, 0.835, 0.916, 0.972, 1.000, 0.992, 0.928, 0.763, 0.592, 0.080], dtype=float)


def _bseries_chord_profile(xr: np.ndarray, D_m: float, Z: int, ae_a0: float) -> np.ndarray:
    R = 0.5 * float(D_m)
    shape = np.interp(np.clip(xr, 0.15, 1.0), _BSERIES_XR, _BSERIES_C_NORM)
    area_target = float(ae_a0) * math.pi * (R ** 2) / max(int(Z), 1)
    area_unit = max(float(np.trapezoid(shape, xr * R)), 1e-9)
    return shape * (area_target / area_unit)


def _bseries_pitch_over_D_profile(xr: np.ndarray, pd_07: float, Z: int, xh: float) -> np.ndarray:
    """Wageningen B-Series radial pitch law: constant P/D for Z != 4; 20% linear hub reduction below 0.6R for B4."""
    pd = np.full_like(xr, float(pd_07), dtype=float)
    if int(Z) == 4:
        mask = xr < 0.60
        frac = np.clip((xr[mask] - xh) / max(0.60 - xh, 0.05), 0.0, 1.0)
        pd[mask] = float(pd_07) * (0.80 + 0.20 * frac)
    return pd


def _bseries_kt_kq_re_matched(
    Z: int,
    ae: float,
    pd: float,
    J: float,
    *,
    n_rps: float,
    D_m: float,
    nu: float,
) -> Tuple[float, float]:
    """Evaluate Wageningen B-Series (K_T, K_Q) with bidirectional ITTC-1978 Reynolds drag scaling
    from the MARIN B-series tank reference Re_ref = 2.0e6 to actual section Re_0.75R (both model & ship scale)."""
    kt0, kq0 = pr.bseries_kt_kq(Z, ae, pd, J)
    c75_over_d = 2.073 * float(ae) / max(float(Z), 1.0)
    c75_m = c75_over_d * float(D_m)
    t_over_c75 = (0.0185 - 0.00125 * float(Z)) / max(c75_over_d, 0.05)
    v75 = max(float(n_rps) * float(D_m) * math.hypot(max(J, 0.0), 0.75 * math.pi), 0.05)
    re_actual = max(v75 * c75_m / max(float(nu), 1e-9), 2.0e4)
    re_ref = 2.0e6

    # ITTC-1978 section drag formula at Re_actual vs Re_ref = 2.0e6
    cf_act = 0.044 / (re_actual ** (1.0 / 6.0)) - 5.0 / (re_actual ** (2.0 / 3.0))
    cf_ref = 0.044 / (re_ref ** (1.0 / 6.0)) - 5.0 / (re_ref ** (2.0 / 3.0))
    # Guard against laminar-transition formula undershoot below Re=1e5 using Schlichting turbulent floor
    cf_act = max(cf_act, 0.074 / (re_actual ** 0.2))
    cf_ref = max(cf_ref, 0.074 / (re_ref ** 0.2))
    dcd = 2.0 * (1.0 + 2.0 * t_over_c75) * (cf_act - cf_ref)

    d_kt = -0.30 * dcd * pd * c75_over_d * float(Z)
    d_kq = +0.25 * dcd * c75_over_d * float(Z)
    return kt0 + d_kt, kq0 + d_kq


def _matched_bseries_at_operating_point(
    T_req: float,
    V_A: float,
    D_m: float,
    rho: float,
    Z: int,
    ae: float,
    nu: float,
    rpm_design: float,
) -> Dict[str, Any]:
    """Solve for the Wageningen B-Series pitch ratio P/D that delivers exact thrust ``T_req`` at ``(D_m, rpm_design, V_A)``
    (same J_design and K_T_design as Adriti's blade), falling back to free-RPM optimum only if P/D lies outside [0.50, 1.40]."""
    n_des = max(float(rpm_design) / 60.0, 0.1)
    j_des = V_A / max(n_des * D_m, 1e-6)
    kt_target = T_req / max(rho * (n_des ** 2) * (D_m ** 4), 1e-9)

    kt_lo, _ = _bseries_kt_kq_re_matched(Z, ae, 0.50, j_des, n_rps=n_des, D_m=D_m, nu=nu)
    kt_hi, _ = _bseries_kt_kq_re_matched(Z, ae, 1.40, j_des, n_rps=n_des, D_m=D_m, nu=nu)
    if kt_lo <= kt_target <= kt_hi:
        a, b = 0.50, 1.40
        for _ in range(22):
            m = 0.5 * (a + b)
            kt_m, _ = _bseries_kt_kq_re_matched(Z, ae, m, j_des, n_rps=n_des, D_m=D_m, nu=nu)
            if kt_m < kt_target:
                a = m
            else:
                b = m
        pd_m = 0.5 * (a + b)
        kt_s, kq_s = _bseries_kt_kq_re_matched(Z, ae, pd_m, j_des, n_rps=n_des, D_m=D_m, nu=nu)
        if kq_s <= 0:
            return {}
        return {
            "Z": Z,
            "AE_A0": ae,
            "P_D": pd_m,
            "J": j_des,
            "KT": kt_s,
            "KQ": kq_s,
            "eta_0": j_des * kt_s / (2.0 * math.pi * kq_s),
            "rpm": 60.0 * n_des,
            "n_rps": n_des,
            "P_D_W": 2.0 * math.pi * (n_des ** 3) * kq_s * rho * (D_m ** 5),
        }

    # Free-RPM B-series optimum fallback when fixed-RPM requires P/D outside [0.50, 1.40]
    load = T_req / max(rho * (V_A ** 2) * (D_m ** 2), 1e-9)
    best: Optional[Dict[str, Any]] = None
    for pd_cand in np.linspace(0.55, 1.40, 30):
        pd_f = float(pd_cand)
        j_lo, j_hi = 0.08, min(1.45, pd_f * 1.12)
        f_lo = _bseries_kt_kq_re_matched(Z, ae, pd_f, j_lo, n_rps=n_des, D_m=D_m, nu=nu)[0] / (j_lo ** 2) - load
        f_hi = _bseries_kt_kq_re_matched(Z, ae, pd_f, j_hi, n_rps=n_des, D_m=D_m, nu=nu)[0] / (j_hi ** 2) - load
        if f_lo <= 0.0 or f_hi >= 0.0:
            continue
        a, b = j_lo, j_hi
        for _ in range(16):
            m = 0.5 * (a + b)
            n_m = V_A / max(m * D_m, 1e-6)
            kt_m, _ = _bseries_kt_kq_re_matched(Z, ae, pd_f, m, n_rps=n_m, D_m=D_m, nu=nu)
            if kt_m / (m ** 2) > load:
                a = m
            else:
                b = m
        j_sol = 0.5 * (a + b)
        n_sol = V_A / max(j_sol * D_m, 1e-6)
        kt_s, kq_s = _bseries_kt_kq_re_matched(Z, ae, pd_f, j_sol, n_rps=n_sol, D_m=D_m, nu=nu)
        if kt_s <= 1e-4 or kq_s <= 1e-5:
            continue
        eta0_s = j_sol * kt_s / (2.0 * math.pi * kq_s)
        if best is None or eta0_s > best["eta_0"]:
            best = {
                "Z": Z,
                "AE_A0": ae,
                "P_D": pd_f,
                "J": j_sol,
                "KT": kt_s,
                "KQ": kq_s,
                "eta_0": eta0_s,
                "rpm": 60.0 * n_sol,
                "n_rps": n_sol,
                "P_D_W": 2.0 * math.pi * (n_sol ** 3) * kq_s * rho * (D_m ** 5),
            }
    if best is not None:
        return best

    return {}



def _solve_fixed_blade_in_wake(
    *,
    Z: int,
    D_m: float,
    xh: float,
    T_req_N: float,
    V_S_ms: float,
    wa_rad: np.ndarray,
    xr_rad: np.ndarray,
    pd_profile: np.ndarray,
    chord_profile_m: np.ndarray,
    fc_profile: np.ndarray,
    rho: float,
    nu: float,
    rpm_guess: float,
    n_modes: int = 9,
) -> Dict[str, Any]:
    """Solve coupled lifting-line collocation for a fixed-pitch propeller operating inside a radially sheared ship wake,
    adjusting RPM so rotor thrust matches ``T_req_N``."""
    M = int(n_modes)
    R = 0.5 * float(D_m)
    psi, xr, w_fejer = glauert_radial_grid(M, xh)
    r_m = xr * R
    dr_w = R * 0.5 * (1.0 - xh) * w_fejer

    wa_m = np.interp(xr, xr_rad, wa_rad)
    V_A_loc = np.maximum(float(V_S_ms) * (1.0 - wa_m), 0.08 * float(V_S_ms))
    c_m = np.maximum(np.interp(xr, xr_rad, chord_profile_m), 1e-4)
    pd_m = np.interp(xr, xr_rad, pd_profile)
    fc_m = np.interp(xr, xr_rad, fc_profile)
    phi_geom = np.arctan2(pd_m * float(D_m), 2.0 * math.pi * r_m)

    t_over_d = structural_thickness_over_D(xr, Z, T_req_N, D_m)
    tc = np.clip((t_over_d * D_m) / c_m, 0.012, 0.28)
    solidity = float(Z) * c_m / (2.0 * math.pi * r_m)
    k_ls = 1.0 / np.sqrt(1.0 + (1.15 * solidity) ** 2)
    a0 = 2.0 * math.pi * (1.0 + 0.77 * tc) * k_ls

    # Physical thin-airfoil zero-lift angle for NACA a=0.8 / circular-arc meanline: alpha_L0 = -2.06 * (f/c) rad
    alpha_zero_lift = -2.06 * fc_m
    cl_ideal = 12.0 * fc_m

    m_idx = np.arange(1, M + 1, dtype=float)
    sin_mat = np.sin(np.outer(psi, m_idx))

    def _eval_at_rpm(rpm_val: float) -> Dict[str, Any]:
        n_rps = max(rpm_val / 60.0, 0.05)
        omega = 2.0 * math.pi * n_rps
        V_T = omega * r_m
        V_tip = omega * R
        circ_scale = 2.0 * math.pi * R * V_tip
        G_c = np.zeros(M, dtype=float)
        tan_bi = np.clip(np.tan(np.maximum(phi_geom * 0.84, 0.05)), 0.04, 4.0)

        for sub in range(4):
            if sub in (0, 2):
                A_a, A_t = glauert_induction_matrices(psi, xh, Z, tan_bi, n_modes=M, n_cheb=12, include_hub_image=True)
            ua = V_tip * (A_a @ G_c)
            ut = V_tip * (A_t @ G_c)
            vx = np.maximum(V_A_loc + ua, 1e-4)
            vt_eff = np.maximum(V_T - ut, 0.05 * V_T)
            vr = np.hypot(vx, vt_eff)
            bi = np.arctan2(vx, vt_eff)
            alpha_eff = phi_geom - bi - alpha_zero_lift
            rhs = 0.5 * vr * c_m * a0 * alpha_eff - circ_scale * (sin_mat @ G_c)
            dbi_dG = (vt_eff[:, None] * A_a + vx[:, None] * A_t) * (V_tip / np.maximum(vr * vr, 1e-12))[:, None]
            jac = circ_scale * sin_mat + (0.5 * vr * c_m * a0)[:, None] * dbi_dG
            dG = np.linalg.solve(jac, rhs)
            G_c = G_c + 0.85 * dG
            tan_bi = 0.65 * np.clip(vx / vt_eff, 0.035, 5.0) + 0.35 * tan_bi

        gamma = np.maximum(circ_scale * (sin_mat @ G_c), 0.0)
        vr = np.hypot(vx, vt_eff)
        cl_cur = 2.0 * gamma / np.maximum(vr * c_m, 1e-9)
        cd_base = ittc78_hoerner_section_cd(vr * c_m / max(nu, 1e-9), c_m, tc)
        cd_cur = cd_base + 0.016 * ((cl_cur - cl_ideal) ** 2)
        sin_bi = vx / np.maximum(vr, 1e-12)
        cos_bi = vt_eff / np.maximum(vr, 1e-12)
        drag = 0.5 * rho * (vr ** 2) * c_m * cd_cur
        dT = float(Z) * (rho * gamma * vt_eff - drag * sin_bi)
        dQ = float(Z) * r_m * (rho * gamma * vx + drag * cos_bi)
        T_v = float(np.sum(dr_w * dT))
        Q_v = float(np.sum(dr_w * dQ))
        P_D = omega * Q_v
        G_lerbs = gamma / max(2.0 * math.pi * R * float(V_S_ms), 1e-9)
        return {
            "rpm": rpm_val,
            "T_N": T_v,
            "Q_Nm": Q_v,
            "P_D_W": P_D,
            "xr": xr,
            "G_lerbs": G_lerbs,
            "cl": cl_cur,
        }

    rpm0 = max(float(rpm_guess), 5.0)
    s0 = _eval_at_rpm(rpm0)
    if abs(s0["T_N"] - T_req_N) / max(T_req_N, 1e-6) > 0.005:
        rpm1 = rpm0 * math.sqrt(max(T_req_N / max(s0["T_N"], 0.1 * T_req_N), 0.60)) if s0["T_N"] > 0 else rpm0 * 1.18
        rpm1 = float(np.clip(rpm1, 0.55 * rpm0, 1.75 * rpm0))
        if abs(rpm1 - rpm0) < 1e-3:
            rpm1 = rpm0 * 1.05
        s1 = _eval_at_rpm(rpm1)
        for _ in range(8):
            if abs(s1["T_N"] - T_req_N) / max(T_req_N, 1e-6) < 0.002:
                break
            dT_drpm = (s1["T_N"] - s0["T_N"]) / max(abs(rpm1 - rpm0), 1e-5) * (1.0 if rpm1 >= rpm0 else -1.0)
            if abs(dT_drpm) < 1e-9:
                break
            rpm_next = float(np.clip(rpm1 + (T_req_N - s1["T_N"]) / dT_drpm, 0.45 * rpm0, 2.0 * rpm0))
            s0, rpm0 = s1, rpm1
            rpm1 = rpm_next
            s1 = _eval_at_rpm(rpm1)
        return s1
    return s0


def comparison_rows(comparison: Dict[str, Any]) -> List[List[str]]:
    """Consistent units, signed selected-minus-reference deltas and absent data for HTML and PDF."""
    ws = comparison.get("summary") or {}
    if not comparison.get("available") or not ws:
        return []
    pu = str(comparison.get("power_unit") or "kW")

    def show(key: str, unit: str = "", digits: int = 2, *, delta: int = 0) -> str:
        value = ws.get(key)
        if value is None or not math.isfinite(float(value)):
            return "Unavailable"
        if delta:
            return f"{float(value) * delta:+.{digits}f}{unit}"
        return f"{float(value):.{digits}f}{unit}"

    return [
        ["Pitch P/D at 0.7R and tip skew", f"{show('pd07_adriti', digits=3)} / {show('skew_adriti_deg', ' deg', 1)}",
         f"{show('pd_ow', digits=3)} / 0 deg", "Geometry"],
        ["Open-water efficiency", show("eta0_adriti_pct", "%"), show("eta0_ow_pct", "%"), "Operating point"],
        ["Lifting-line efficiency", show("eta_behind_adriti_pct", "%"), show("eta_behind_ow_pct", "%"),
         show("behind_eff_gain_pct", "%", delta=1)],
        ["Lifting-line shaft power", show("pd_adriti_disp", f" {pu}"), show("pd_ow_disp", f" {pu}"),
         show("power_saved_pct", "%", delta=-1)],
        ["1xBPF pressure pulse", show("pulse_adriti_kpa", " kPa", 3), show("pulse_ow_kpa", " kPa", 3),
         show("pulse_cut_pct", "%", 1, delta=-1)],
        ["Erosion risk index", show("eri_adriti", digits=3), show("eri_ow", digits=3), "Separate analysis"],
        ["Matched speed", show("rpm_adriti", " RPM", 1), show("rpm_ow", " RPM", 1), "Equal thrust"],
    ]


def compute_wake_vs_openwater_comparison(
    res: Any,
    *,
    j_grid: Optional[np.ndarray] = None,
    geom_override: Any = None,
) -> Dict[str, Any]:
    """Build complete engineering comparison between Adriti's Wake-Adapted 3D Blade and a thrust-matched
    Uniform Open-Water Propeller Design (Wageningen B-Series / MARIN Ka)."""
    if res is None:
        return {"available": False}

    g = geom_override if geom_override is not None else res.geometry_running
    if g is None or not getattr(g, "stations", None):
        return {"available": False}

    cond = res.spec.primary_condition
    ll = res.lifting_line or {}
    bem = res.bem3d_steady or {}
    ac = res.acoustics or {}
    cav_urn = getattr(res, "cavitation_urn", None) or {}
    bem_un = getattr(res, "bem3d_unsteady", None) or {}

    V_S = max(float(cond.ship_speed_ms or 0.0), 0.0)
    if V_S < 0.08 or bool(getattr(res.spec, "bollard_mode", False)):
        return {"available": False, "reason": "Static bollard pull regime (J = 0)"}

    Z_adriti = int(g.Z)
    D_m = float(g.D_m)
    xh = float(g.hub_ratio)
    ae_adriti = float(g.expanded_area_ratio)
    pd07_adriti = float(g.pitch_07_over_D)
    skew_adriti = float(g.skew_tip_deg)
    rpm_adriti = float(cond.shaft_rpm or 120.0)

    if (bem.get("rating") or {}).get("estimated_geometry"):
        return {"available": False, "reason": "Geometry is estimated from particulars or a measured curve"}
    if bem.get("ducted"):
        return {"available": False, "reason": "The comparison model excludes nozzle thrust"}
    wake_summary = getattr(res, "wake_summary", None) or {}
    w_eff = float(wake_summary.get("w_volumetric_mean", cond.wake_fraction_eff))
    V_A = V_S * (1.0 - w_eff)
    rho = float(cond.rho or 1025.0)
    nu = float(cond.nu or 1.19e-6)
    T_req = float(cond.thrust_req_N)
    if not all(math.isfinite(x) and x > 0 for x in (V_A, D_m, T_req, rho, nu, rpm_adriti)):
        return {"available": False, "reason": "Missing or invalid operating condition"}

    # 1. Solve Matched Uniform Open-Water Wageningen B-Series Propeller at identical (T_req, V_A, D_m, rpm_adriti, Z, AE/A0) & actual Re_0.75R
    Z_ow = int(np.clip(Z_adriti, 2, 7))
    ae_ow = float(np.clip(ae_adriti, 0.32, 1.05))
    pt_ow = _matched_bseries_at_operating_point(T_req, V_A, D_m, rho, Z_ow, ae_ow, nu, rpm_adriti)
    if not pt_ow:
        return {"available": False, "reason": "No B-series reference matched the operating point"}

    pd_ow = float(pt_ow["P_D"])
    rpm_ow = float(pt_ow["rpm"])
    n_ow_rps = float(pt_ow["n_rps"])
    eta0_ow = float(pt_ow["eta_0"])
    j_ow_design = float(pt_ow["J"])
    ow_label = f"Wageningen B{Z_ow}-{int(round(100.0 * ae_ow))} (Open-Water Design)"

    # 2. Evaluate Open-Water B-Series K_T(J), 10K_Q(J), eta_0(J) across Adriti's J grid at actual Reynolds scale
    if j_grid is None or len(j_grid) < 3:
        j_eval = np.linspace(0.15, max(1.15, pd_ow * 1.05), 25)
    else:
        j_eval = np.asarray(j_grid, dtype=float).ravel()

    kt_ow_curve: List[float] = []
    kq10_ow_curve: List[float] = []
    eta_ow_curve: List[float] = []
    for jv in j_eval:
        jf = float(jv)
        kt_j, kq_j = _bseries_kt_kq_re_matched(Z_ow, ae_ow, pd_ow, jf, n_rps=n_ow_rps, D_m=D_m, nu=nu)
        kt_c, kq_c = float(kt_j), float(kq_j)
        eta_c = (jf * kt_c / (2.0 * math.pi * kq_c)) if (kt_c > 1e-4 and kq_c > 1e-5) else 0.0
        kt_ow_curve.append(round(kt_c, 4))
        kq10_ow_curve.append(round(10.0 * kq_c, 4))
        eta_ow_curve.append(round(eta_c, 4))

    # 3. Radial Geometry & Wake-Loading Profiles across Adriti's stations
    st_arr = g.station_arrays()
    xr_st = np.asarray(st_arr["r_over_R"], dtype=float)
    pd_adriti_r = np.asarray(st_arr["pitch_over_D"], dtype=float)
    c_over_d_adriti = np.asarray(st_arr["chord_m"], dtype=float) / max(D_m, 1e-9)
    fc_adriti_r = np.asarray(st_arr["f_over_c"], dtype=float)
    skew_adriti_r = np.asarray(st_arr["skew_deg"], dtype=float)

    if wake_summary.get("r_over_R") is not None and wake_summary.get("w_a_mean") is not None:
        wa_st = np.interp(xr_st, wake_summary["r_over_R"], wake_summary["w_a_mean"])
        wake_basis = "circumferential_mean"
    else:
        wa_st = np.full_like(xr_st, w_eff)
        wake_basis = "uniform_mean"

    c_ow_m = _bseries_chord_profile(xr_st, D_m, Z_ow, ae_ow)
    c_over_d_ow = c_ow_m / max(D_m, 1e-9)
    pd_ow_r = _bseries_pitch_over_D_profile(xr_st, pd_ow, Z_ow, xh)
    fc_ow_r = 0.020 * np.sin(math.pi * np.clip((xr_st - xh) / max(1.0 - xh, 0.1), 0.05, 0.95))
    skew_ow_r = np.zeros_like(xr_st)

    # Compare circulation and power from the same reduced-order solver.

    # Evaluate BOTH Open-Water blade and Adriti blade inside the sheared ship wake w_a(r) on the exact same solver
    ow_in_wake = _solve_fixed_blade_in_wake(
        Z=Z_ow,
        D_m=D_m,
        xh=xh,
        T_req_N=T_req,
        V_S_ms=V_S,
        wa_rad=wa_st,
        xr_rad=xr_st,
        pd_profile=pd_ow_r,
        chord_profile_m=c_ow_m,
        fc_profile=fc_ow_r,
        rho=rho,
        nu=nu,
        rpm_guess=rpm_ow,
    )
    adriti_in_wake = _solve_fixed_blade_in_wake(
        Z=Z_adriti,
        D_m=D_m,
        xh=xh,
        T_req_N=T_req,
        V_S_ms=V_S,
        wa_rad=wa_st,
        xr_rad=xr_st,
        pd_profile=pd_adriti_r,
        chord_profile_m=np.asarray(st_arr["chord_m"], dtype=float),
        fc_profile=fc_adriti_r,
        rho=rho,
        nu=nu,
        rpm_guess=rpm_adriti,
    )

    for point in (ow_in_wake, adriti_in_wake):
        if (not all(math.isfinite(point[k]) and point[k] > 0 for k in ("P_D_W", "T_N", "rpm"))
                or abs(point["T_N"] / T_req - 1.0) > 0.005):
            return {"available": False, "reason": "Lifting-line thrust match did not converge within 0.5%"}
    g100_ow_wake = 100.0 * np.interp(xr_st, ow_in_wake["xr"], ow_in_wake["G_lerbs"])
    g100_adriti = 100.0 * np.interp(xr_st, adriti_in_wake["xr"], adriti_in_wake["G_lerbs"])
    if len(xr_st) >= 2 and xr_st[-1] >= 0.995:
        g100_ow_wake[-1] = g100_adriti[-1] = 0.0

    # Compare the two computed powers directly. Neither design is assumed to
    # outperform the other, and no assumed ESD gain enters the comparison.
    pd_adriti_behind_w = float(adriti_in_wake["P_D_W"])
    pd_ow_behind_w = float(ow_in_wake["P_D_W"])
    eta_b_adriti = V_A * adriti_in_wake["T_N"] / pd_adriti_behind_w
    eta_b_ow = V_A * ow_in_wake["T_N"] / pd_ow_behind_w
    eta0_adriti = float(bem.get("eta_0") or ll.get("eta_viscous") or 0)
    if not all(math.isfinite(x) and 0 < x <= 1 for x in (eta0_adriti, eta0_ow, eta_b_adriti, eta_b_ow)):
        return {"available": False, "reason": "Missing or nonphysical efficiency at the operating point"}

    power_saved_w = pd_ow_behind_w - pd_adriti_behind_w
    power_saved_pct = 100.0 * power_saved_w / pd_ow_behind_w
    behind_eff_gain_pct = 100.0 * (eta_b_adriti / eta_b_ow - 1)

    # Only the selected rotor has an unsteady pressure / sheet-cavity analysis.
    # Lifting-line power alone cannot support a stock noise or erosion estimate.
    def optional_metric(value: Any, digits: int) -> Optional[float]:
        return round(float(value), digits) if value is not None and math.isfinite(float(value)) else None

    dp_adriti_kpa = ac.get("dp_1BPF_kPa", (ac.get("hull_pulses") or {}).get("Delta_p_1BPF_kPa"))
    eri_adriti = (cav_urn.get("erosion") or {}).get("erosion_risk_index")
    cav_pct_adriti = bem_un.get("back_cavitation_max_pct")

    use_watts = pd_ow_behind_w < 1000.0
    p_unit = "W" if use_watts else "kW"
    p_scale = 1.0 if use_watts else 1.0e-3

    return {
        "available": True,
        "power_method": "matched_thrust_lifting_line",
        "wake_basis": wake_basis,
        "stock_acoustics_available": False,
        "adriti_label": f"Adriti Wake-Adapted Z={Z_adriti} (P/D₀.₇={pd07_adriti:.3f}, Skew={skew_adriti:.1f}°)",
        "openwater_label": f"{ow_label} (P/D={pd_ow:.3f}, Skew=0°)",
        "openwater_short": f"Wageningen B{Z_ow}-{int(round(100.0 * ae_ow))}",
        "power_unit": p_unit,
        "summary": {
            "Z_adriti": Z_adriti,
            "Z_ow": Z_ow,
            "D_m": round(D_m, 4),
            "T_req_N": round(T_req, 2),
            "w_eff": round(w_eff, 4),
            "pd07_adriti": round(pd07_adriti, 4),
            "pd_ow": round(pd_ow, 4),
            "ae_adriti": round(ae_adriti, 4),
            "ae_ow": round(ae_ow, 4),
            "skew_adriti_deg": round(skew_adriti, 1),
            "skew_ow_deg": 0.0,
            "rpm_adriti": round(float(adriti_in_wake["rpm"]), 1),
            "rpm_ow": round(float(ow_in_wake["rpm"]), 1),
            "thrust_adriti_N": float(adriti_in_wake["T_N"]),
            "thrust_ow_N": float(ow_in_wake["T_N"]),
            "eta0_adriti_pct": round(100.0 * eta0_adriti, 2),
            "eta0_ow_pct": round(100.0 * eta0_ow, 2),
            "eta_behind_adriti_pct": round(100.0 * eta_b_adriti, 2),
            "eta_behind_ow_pct": round(100.0 * eta_b_ow, 2),
            "eta_R_adriti": round(eta_b_adriti / eta0_adriti, 4),
            "eta_R_ow": round(eta_b_ow / eta0_ow, 4),
            "behind_eff_gain_pct": round(behind_eff_gain_pct, 2),
            "pd_adriti_disp": round(pd_adriti_behind_w * p_scale, 2),
            "pd_ow_disp": round(pd_ow_behind_w * p_scale, 2),
            "power_saved_disp": round(power_saved_w * p_scale, 2),
            "power_saved_pct": round(power_saved_pct, 2),
            "pulse_adriti_kpa": optional_metric(dp_adriti_kpa, 3),
            "pulse_ow_kpa": None,
            "pulse_cut_pct": None,
            "cav_pct_adriti": optional_metric(cav_pct_adriti, 1),
            "cav_pct_ow": None,
            "eri_adriti": optional_metric(eri_adriti, 3),
            "eri_ow": None,
        },
        "bseries_open_water_curve": {
            "label": ow_label,
            "design_J": round(j_ow_design, 4),
            "J": [round(float(x), 4) for x in j_eval],
            "KT": kt_ow_curve,
            "KQ10": kq10_ow_curve,
            "eta_0": eta_ow_curve,
        },
        "radial_profiles": {
            "r_over_R": [round(float(x), 4) for x in xr_st],
            "wake_w_r": [round(float(x), 4) for x in wa_st],
            "P_D_adriti": [round(float(x), 4) for x in pd_adriti_r],
            "P_D_openwater": [round(float(x), 4) for x in pd_ow_r],
            "G100_adriti": [round(float(x), 3) for x in g100_adriti],
            "G100_openwater_in_wake": [round(float(x), 3) for x in g100_ow_wake],
            "c_D_adriti": [round(float(x), 4) for x in c_over_d_adriti],
            "c_D_openwater": [round(float(x), 4) for x in c_over_d_ow],
            "skew_adriti_deg": [round(float(x), 2) for x in skew_adriti_r],
            "skew_openwater_deg": [round(float(x), 2) for x in skew_ow_r],
        },
    }
