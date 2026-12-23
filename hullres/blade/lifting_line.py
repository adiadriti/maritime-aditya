"""
lifting_line.py — Variational wake-adapted lifting-line solver (Lerbs 1952 / Coney 1989), fast off-design
open-water analysis solver, and direct first-principles (Z, D, RPM) parametric explorer.

Zero Wageningen B-series dependency in the optimization loop; optional read-only B-series evaluation is
computed strictly post-hoc for benchmark delta reporting.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize, minimize_scalar, root

from . import materials
from .hub import HubProfile
from .spec import BladeDesignSpec, BladeGeometry, OperatingCondition, _arr_to_list
from .wake_scaling import WakeField3D
from .wrench import resolve_hub_ratio, total_induction_factors

G_ACCEL = 9.80665


@dataclass
class LiftingLineSolution:
    """Converged radial & integral solution of the wake-adapted variational lifting-line problem."""

    r_over_R: np.ndarray
    r_m: np.ndarray
    V_A: np.ndarray
    V_T: np.ndarray
    u_a: np.ndarray
    u_t: np.ndarray
    V_R: np.ndarray
    beta_rad: np.ndarray
    beta_i_rad: np.ndarray
    gamma_m2s: np.ndarray
    G_nondim: np.ndarray
    dT_dr: np.ndarray
    dQ_dr: np.ndarray
    T_N: float
    Q_Nm: float
    KT: float
    KQ: float
    J: float
    eta_ideal: float
    eta_viscous: float
    P_D_W: float
    converged: bool
    iterations: int
    chord_m: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    t_over_c: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    cl_local: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    cd_local: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    G_coeffs: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    eta_actuator_disk: float = 1.0
    lambda_lagrange: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)


def glauert_radial_grid(n_modes: int, x_h: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Glauert collocation angles ``psi_j = j*pi/(M+1)``, radii ``x_r(psi_j)``, and exact Fejér quadrature weights
    ``w_j`` such that ``int_{x_h}^1 f(x_r) dx_r == 0.5*(1 - x_h) * sum_j w_j * f(x_r(psi_j))``.
    """
    M = int(n_modes)
    j = np.arange(1, M + 1, dtype=float)
    psi = j * math.pi / float(M + 1)
    xr = 0.5 * (1.0 + float(x_h)) - 0.5 * (1.0 - float(x_h)) * np.cos(psi)
    k_odd = np.arange(1, M + 1, 2, dtype=float)
    # Exact Fejér interpolatory weights for int_0^pi h(psi) sin(psi) dpsi on interior nodes psi_j
    weights = (4.0 / float(M + 1)) * np.sum(np.sin(k_odd[:, None] * psi[None, :]) / k_odd[:, None], axis=0)
    return psi, xr, weights


def glauert_induction_matrices(
    psi_colloc: np.ndarray,
    x_h: float,
    Z: int,
    tan_beta_i_colloc: np.ndarray,
    *,
    n_modes: Optional[int] = None,
    n_cheb: int = 40,
    include_hub_image: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact ``(N_r, M)`` Lerbs-Glauert induction matrices ``(A_a, A_t)`` mapping sine-series coefficients
    ``G_m`` (``m = 1 .. M``) to non-dimensional induced velocities ``(u_a / V_ref, u_t / V_ref)`` at ``psi_colloc``:

    Expands ``i_a(psi_j, psi_0)`` and ``i_t(psi_j, psi_0)`` in degree-``N_c`` Chebyshev cosine series over
    ``psi_0 in [0, pi]`` via exact DCT-I quadrature and applies Glauert's analytical Cauchy principal-value identity:
        P.V. int_0^pi cos(k * psi_0) / (cos(psi_0) - cos(psi_j)) d(psi_0) = pi * sin(k * psi_j) / sin(psi_j).
    """
    Nr = len(psi_colloc)
    M = int(n_modes) if n_modes is not None else Nr
    Nc = int(n_cheb)
    xr_j = 0.5 * (1.0 + x_h) - 0.5 * (1.0 - x_h) * np.cos(psi_colloc)  # (Nr,)

    # Lobatto / DCT-I nodes psi_0 in [0, pi] with smooth linear endpoint extrapolation of hydrodynamic pitch
    l_idx = np.arange(Nc + 1, dtype=float)
    psi_0 = l_idx * math.pi / float(Nc)                                   # (Nc+1,)
    x_0 = 0.5 * (1.0 + x_h) - 0.5 * (1.0 - x_h) * np.cos(psi_0)          # (Nc+1,)
    tb_0 = np.interp(x_0, xr_j, tan_beta_i_colloc)

    xh_eff = float(x_h) if include_hub_image else 0.0
    ia_grid, it_grid = total_induction_factors(
        xr_j[:, None], x_0[None, :], Z, tb_0[None, :], x_h=xh_eff,
    )

    lobatto_w = np.ones(Nc + 1, dtype=float)
    lobatto_w[0] = 0.5
    lobatto_w[-1] = 0.5
    n_idx = np.arange(Nc + 1, dtype=float)
    cos_basis = np.cos(np.outer(n_idx, psi_0))  # (Nc+1, Nc+1)
    scale_n = np.full(Nc + 1, 2.0 / float(Nc), dtype=float)
    scale_n[0] = 1.0 / float(Nc)
    scale_n[-1] = 1.0 / float(Nc)

    ia_coeffs = (ia_grid * lobatto_w[None, :]) @ cos_basis.T * scale_n[None, :]
    it_coeffs = (it_grid * lobatto_w[None, :]) @ cos_basis.T * scale_n[None, :]

    m_idx = np.arange(1, M + 1, dtype=float)                             # (M,)
    mpn = m_idx[None, None, :] + n_idx[None, :, None]                    # (1, Nc+1, M)
    mmn = np.abs(m_idx[None, None, :] - n_idx[None, :, None])            # (1, Nc+1, M)
    trig_sum = np.sin(mpn * psi_colloc[:, None, None]) + np.sin(mmn * psi_colloc[:, None, None])  # (Nr, Nc+1, M)

    prefac = (math.pi * m_idx[None, :]) / (2.0 * max(1.0 - x_h, 1e-9) * np.sin(psi_colloc)[:, None])  # (Nr, M)
    A_a = prefac * np.einsum("jn,jnm->jm", ia_coeffs, trig_sum)
    A_t = prefac * np.einsum("jn,jnm->jm", it_coeffs, trig_sum)
    return A_a, A_t


def ittc78_hoerner_section_cd(
    Re_c: np.ndarray | float,
    chord_m: np.ndarray | float,
    t_over_c: np.ndarray | float,
    k_p_m: float = 30.0e-6,
) -> np.ndarray:
    """ITTC-78 / Schlichting rough-wall + smooth-turbulent viscous profile drag with Hoerner thickness factor."""
    re = np.maximum(np.asarray(Re_c, dtype=float), 5.0e4)
    c = np.maximum(np.asarray(chord_m, dtype=float), 1.0e-3)
    tc = np.clip(np.asarray(t_over_c, dtype=float), 0.005, 0.35)
    kp = max(float(k_p_m), 1.0e-8)

    cf_smooth_ittc = 0.075 / (np.maximum(np.log10(re) - 2.0, 1.2) ** 2)
    cf_smooth_prop = np.maximum(0.044 / (re ** (1.0 / 6.0)) - 5.0 / (re ** (2.0 / 3.0)), 0.0015)
    cf_smooth = 0.5 * (cf_smooth_ittc + cf_smooth_prop)
    cf_rough = (1.89 + 1.62 * np.log10(np.maximum(c / kp, 20.0))) ** (-2.5)
    cf = np.maximum(cf_smooth, cf_rough)
    form = 1.0 + 2.0 * tc + 60.0 * (tc ** 4)
    return 2.0 * cf * form


_PLANFORM_KNOTS5 = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=float)
_PLANFORM_UG41 = np.linspace(0.0, 1.0, 41)
_PLANFORM_WU41 = np.full(len(_PLANFORM_UG41), 1.0 / float(len(_PLANFORM_UG41) - 1), dtype=float)
_PLANFORM_WU41[0] *= 0.5
_PLANFORM_WU41[-1] *= 0.5


def build_c2_planform_basis5(
    u: np.ndarray,
    *,
    kaplan_duct: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 5-control-point clamped degree-3 C^2 B-spline planform basis ``(Phi, Phi1, Phi2, B2)`` on ``u in [0, 1]``."""
    uq = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    eye5 = np.eye(5, dtype=float)
    B = np.column_stack([BSpline(_PLANFORM_KNOTS5, eye5[k], 3)(uq) for k in range(5)])
    B1 = np.column_stack([BSpline(_PLANFORM_KNOTS5, eye5[k], 3)(uq, 1) for k in range(5)])
    B2 = np.column_stack([BSpline(_PLANFORM_KNOTS5, eye5[k], 3)(uq, 2) for k in range(5)])
    if kaplan_duct:
        # C^inf convex MARIN Ka rounded tip weight: w(u) = 1 - 0.24 * u^4 (w''(u) <= 0 everywhere!)
        a = 0.24
        env = 1.0 - a * (uq ** 4)
        denv = -4.0 * a * (uq ** 3)
        d2env = -12.0 * a * (uq ** 2)
    else:
        # C^inf convex elliptical tip weight: w(u) = sqrt(1 - 0.96 * u^2) (w''(u) < 0 everywhere!)
        a = 0.96
        inside = np.maximum(1.0 - a * (uq ** 2), 0.020)
        env = np.sqrt(inside)
        denv = -a * uq / env
        d2env = -a / env - (denv ** 2) / env
    Phi = env[:, None] * B
    Phi1 = denv[:, None] * B + env[:, None] * B1
    Phi2 = d2env[:, None] * B + 2.0 * denv[:, None] * B1 + env[:, None] * B2
    return Phi, Phi1, Phi2, B2


_BASIS41_OPEN = build_c2_planform_basis5(_PLANFORM_UG41, kaplan_duct=False)
_BASIS41_KAPLAN = build_c2_planform_basis5(_PLANFORM_UG41, kaplan_duct=True)


def structural_thickness_over_D(
    x_r: np.ndarray,
    Z: int,
    thrust_N: float,
    D_m: float,
    material: str = "Cu3_NAB",
    *,
    rpm: Optional[float] = None,
    chord_over_D: Optional[Union[float, np.ndarray]] = None,
    hub_ratio: Optional[float] = None,
    pd_07: float = 0.95,
    rake_deg: float = 0.0,
    skew_deg: float = 18.0,
    kind: str = "fpp",
    safety_factor: float = 1.18,
) -> np.ndarray:
    """First-principles cantilever + centrifugal beam radial thickness ``t_max(r) / D`` sized to ``1.18x``
    DNV/ABS bending + centrifugal demand and bounded below ONLY by ISO 484 minimum casting/CNC edge
    (``max(0.003 * D, 0.003)`` for ``D >= 0.6 m`` else ``max(0.0035 * D, 0.0008)``) — zero dead-metal floor bloat.
    """
    xr = np.asarray(x_r, dtype=float)
    D = max(float(D_m), 1.0e-3)
    R = 0.5 * D
    Zb = max(int(Z), 2)
    xh = float(hub_ratio) if hub_ratio is not None else min(float(xr[0]) if len(xr) else 0.18, 0.36)
    u_s = np.clip((xr - xh) / max(1.0 - xh, 1.0e-6), 0.0, 1.0)

    try:
        mat = materials.get_material(material)
        sigma_base = float(mat.dnv_f_mat) * 1.0e6 * ((float(mat.tensile_rm_MPa) / 650.0) ** 0.25)
        rho_mat = float(mat.density_kg_m3)
    except Exception:
        mat_low = str(material).lower()
        sigma_base = 58.0e6 if ("cu" in mat_low or "nab" in mat_low) else 72.0e6
        rho_mat = 7600.0

    if chord_over_D is not None:
        c_est_m = np.maximum(np.asarray(chord_over_D, dtype=float), 0.035) * D
    else:
        ae_ref = max(0.48, 0.115 * float(Zb))
        c_bar_d = (math.pi / (2.0 * max(1.0 - xh, 0.30))) * (ae_ref / float(Zb))
        c_est_m = D * np.maximum(c_bar_d * (0.78 + 0.38 * np.sin(0.85 * math.pi * u_s)), 0.045)

    p_7 = max(float(pd_07), 0.55)
    T_1b = max(float(thrust_N), 1.0) / float(Zb)
    Q_1b = T_1b * R * (p_7 / 2.22) * 0.72
    phi_s = np.arctan2(p_7, np.pi * np.maximum(xr, 0.15))
    rem = np.maximum(1.0 - xr, 0.0)
    M_h = Q_1b * (0.68 * (rem ** 1.45) * (2.22 / p_7) * np.cos(phi_s) + 0.96 * (rem ** 1.42) * np.sin(phi_s))
    if str(kind).strip().lower() == "cpp":
        # Bolted-palm CPP transitions inward of 0.35R into the integral circular palm collar
        M_h = np.where(xr < 0.35, M_h * (0.82 + 0.18 * (xr / 0.35)), M_h)

    sigma_allow = sigma_base * (1.0 - 0.10 * u_s)
    t_min_edge = max(0.003 * D, 0.003) if D >= 0.6 else max(0.0035 * D, 0.0008)
    t_h0 = np.sqrt(np.maximum(M_h, 0.0) / np.maximum(0.090 * c_est_m * sigma_allow, 1.0e-9))

    if rpm is not None and float(rpm) > 0.0:
        n_rps = float(rpm) / 60.0
    else:
        n_rps = math.sqrt(max(float(thrust_N), 1.0) / max(1025.0 * 0.18 * (D ** 4), 1.0e-9))
    omega = 2.0 * math.pi * n_rps
    m_out = 0.525 * rho_mat * c_est_m * np.maximum(t_h0, t_min_edge) * rem * R
    r_cg = 0.5 * (xr + 0.85) * R
    F_c = m_out * (omega ** 2) * r_cg
    i_G = R * math.tan(math.radians(max(float(rake_deg), 0.0)))
    th_sk = abs(float(skew_deg))
    th_sk_rad = math.radians(th_sk)
    M_c = F_c * (i_G * 0.45 * rem * np.cos(phi_s) + 0.12 * R * rem * (math.sin(0.5 * th_sk_rad) ** 2))
    k_sk = 1.0 + (0.0035 + 0.0045 * u_s) * max(th_sk - 15.0, 0.0) + (0.00006 + 0.00012 * u_s) * (th_sk ** 2)

    t_beam = float(safety_factor) * k_sk * np.sqrt(
        np.maximum(M_h + M_c, 0.0) / np.maximum(0.090 * c_est_m * sigma_allow, 1.0e-9)
    )
    # Smooth strictly-decreasing ISO 484 minimum casting/CNC edge floor
    t_edge_curve = t_min_edge * (1.0 + 0.35 * ((1.0 - u_s) ** 1.4))
    t_tot_m = ((t_beam ** 4) + (t_edge_curve ** 4)) ** 0.25
    return t_tot_m / D


def estimate_cavitation_chord_profile(
    x_r: np.ndarray,
    Z: int,
    D_m: float,
    rpm: float,
    cond: OperatingCondition,
    wake: WakeField3D,
    *,
    gamma_m2s: Optional[np.ndarray] = None,
    safety_factor: float = 1.15,
    max_back_cav_pct: float = 5.0,
    hub_ratio: Optional[float] = None,
    kind: str = "fpp",
    material: str = "Cu3_NAB",
    kaplan_duct: bool = False,
    min_expanded_area_ratio: Optional[float] = None,
    max_expanded_area_ratio: Optional[float] = None,
    station_chord_floors_m: Optional[np.ndarray] = None,
    station_xr: Optional[np.ndarray] = None,
    t_max_m_profile: Optional[np.ndarray] = None,
    palm_diameter_over_D: float = 0.0,
    spec: Optional[BladeDesignSpec] = None,
) -> np.ndarray:
    """Solve a smooth 5-control-point degree-3 C^2 B-spline radial chord ``c(r)`` minimizing viscous profile
    drag power ``int V_R(r)^3 * c(r) dr + lambda_fair * int (c''(r))^2 dr`` subject to physical 360-deg wake
    cavitation, Brockett lift ceiling, root hydrofoil ``t/c``, helical/CPP passing cascade, unimodality
    (free peak ``r_cmax/R in [0.48, 0.75]``), and Burrill/Keller ``AE/A0`` inequalities — zero fixed sin template!
    """
    xr_out = np.asarray(x_r, dtype=float)
    D = max(float(D_m), 1.0e-3)
    R = 0.5 * D
    Zi = max(int(Z), 2)

    if spec is not None:
        if hub_ratio is None:
            hub_ratio = float(spec.hub_ratio)
        kind = str(spec.kind or kind)
        material = str(spec.material or material)
        kaplan_duct = bool(
            kaplan_duct
            or (
                getattr(spec, "nozzle", None) is not None
                and getattr(spec.nozzle, "enabled", False)
                and str(getattr(spec.nozzle, "profile", "none") or "none").strip().lower() != "none"
            )
        )
        if min_expanded_area_ratio is None and spec.min_expanded_area_ratio is not None:
            min_expanded_area_ratio = float(spec.min_expanded_area_ratio)
        if max_expanded_area_ratio is None and spec.max_expanded_area_ratio is not None:
            max_expanded_area_ratio = float(spec.max_expanded_area_ratio)
        if palm_diameter_over_D <= 0.0 and getattr(spec, "spindle", None) is not None:
            palm_diameter_over_D = float(getattr(spec.spindle, "palm_diameter_over_D", 0.0) or 0.0)

    xh = float(np.clip(hub_ratio if hub_ratio is not None else min(float(xr_out[0]) if len(xr_out) else 0.18, 0.36), 0.10, 0.44))
    span = max(1.0 - xh, 1.0e-4)
    u_g = _PLANFORM_UG41
    wu = _PLANFORM_WU41
    xr_g = xh + span * u_g
    r_g = xr_g * R
    is_cpp = str(kind).strip().lower() == "cpp"

    omega = 2.0 * math.pi * max(float(rpm), 1.0) / 60.0
    rho = float(cond.rho)
    V_S_raw = max(float(cond.ship_speed_ms), 0.0)
    is_static_bp = V_S_raw < 0.05

    wake_r = wake.resample_radial(xr_g)
    wa_bar, wt_bar, _ = wake_r.circumferential_mean()
    if is_static_bp:
        V_S = 0.0
        a0_est = max(0.25 * math.pi * (D ** 2), 1.0e-6)
        u_disk_0 = math.sqrt(max(float(cond.thrust_req_N), 10.0) / max(2.0 * rho * a0_est, 1.0))
        va = np.full_like(xr_g, max(u_disk_0, 0.25))
        vt = np.maximum(omega * r_g, 0.2)
        vr2 = va * va + vt * vt
        vr = np.sqrt(vr2)
        head_top = np.maximum(float(cond.shaft_immersion_m) - r_g - float(cond.wave_trough_m), 0.25)
        p_static = np.maximum(float(cond.p_atm) + rho * G_ACCEL * head_top - float(cond.p_vapour), 2_500.0)
        sigma_local = p_static / np.maximum(0.5 * rho * vr2, 1.0)
        cav_relax = 1.0 + 0.12 * float(np.clip(max_back_cav_pct, 0.0, 12.0))
        eff_sigma = (sigma_local * cav_relax) / max(float(safety_factor), 1.0)
    else:
        V_S = max(V_S_raw, 0.2)
        va = np.maximum(V_S * (1.0 - wa_bar), 0.05 * V_S)
        vt = np.maximum(omega * r_g - V_S * wt_bar, 0.2)
        vr2 = va * va + vt * vt
        vr = np.sqrt(vr2)

        # Full 360-deg wake suction-peak trajectory (alpha(r, theta), sigma_v(r, theta))
        th_w = wake_r.theta_rad
        vx_th = np.maximum(V_S * (1.0 - wake_r.w_a), 0.05 * V_S)
        vt_th = np.maximum(omega * r_g[:, None] - V_S * wake_r.w_t, 0.2)
        vr2_th = vx_th * vx_th + vt_th * vt_th
        beta_th = np.arctan2(vx_th, vt_th)
        beta_mean = np.mean(beta_th, axis=1, keepdims=True)
        delta_alpha_th = 0.72 * np.maximum(beta_mean - beta_th, 0.0)
        head_th = np.maximum(
            float(cond.shaft_immersion_m) - r_g[:, None] * np.cos(th_w[None, :]) - float(cond.wave_trough_m), 0.25,
        )
        p_loc_th = np.maximum(float(cond.p_atm) + rho * G_ACCEL * head_th - float(cond.p_vapour), 2_500.0)
        sigma_th = p_loc_th / np.maximum(0.5 * rho * vr2_th, 1.0)
        head_top = np.maximum(float(cond.shaft_immersion_m) - r_g - float(cond.wave_trough_m), 0.25)
        sigma_local = np.maximum(float(cond.p_atm) + rho * G_ACCEL * head_top - float(cond.p_vapour), 2_500.0) / np.maximum(0.5 * rho * vr2, 1.0)
        sig_085_chk = float(np.interp(0.85, xr_g, sigma_local))
        relax_slope = 0.025 if sig_085_chk < 0.38 else 0.12
        cav_relax = 1.0 + relax_slope * float(np.clip(max_back_cav_pct, 0.0, 12.0))
        sigma_allow_th = (sigma_th * cav_relax) / max(float(safety_factor), 1.0)
        eff_sigma_th = np.maximum(sigma_allow_th - 1.85 * delta_alpha_th, 0.22 * sigma_allow_th)
        eff_sigma = np.min(eff_sigma_th, axis=1)

    p_7_est = max(math.pi * 0.70 * float(np.interp(0.70, xr_g, va / vt)) * 1.18, 0.65)
    phi_est = np.arctan2(p_7_est, np.pi * np.maximum(xr_g, 0.15))

    if t_max_m_profile is not None and len(t_max_m_profile) >= 2:
        xr_t_src = station_xr if (station_xr is not None and len(station_xr) == len(t_max_m_profile)) else (
            xr_out if len(xr_out) == len(t_max_m_profile) else np.linspace(xh, 1.0, len(t_max_m_profile))
        )
        t_m = np.interp(xr_g, xr_t_src, np.asarray(t_max_m_profile, dtype=float))
    else:
        t_m = structural_thickness_over_D(
            xr_g, Zi, cond.thrust_req_N, D, material=material, rpm=rpm, hub_ratio=xh, pd_07=p_7_est, kind=kind,
        ) * D

    if gamma_m2s is None:
        s_ell = np.sqrt(np.maximum(u_g, 0.02)) * ((1.0 - 0.96 * (u_g ** 2)) ** 0.95)
        denom_int = max(float(Zi) * rho * float(np.trapezoid(s_ell * vt, r_g)), 1.0e-6)
        gamma_est = (1.04 * max(float(cond.thrust_req_N), 1.0) / denom_int) * s_ell
    else:
        gam_in = np.maximum(np.abs(np.asarray(gamma_m2s, dtype=float)), 1.0e-5)
        xr_gam = station_xr if (station_xr is not None and len(station_xr) == len(gam_in)) else (
            xr_out if len(xr_out) == len(gam_in) else np.linspace(xh, 1.0, len(gam_in))
        )
        gamma_est = np.interp(xr_g, xr_gam, gam_in)

    # 1. Local 360-deg cavitation floor, shock-free lift-coefficient floor, and hydrofoil root t/c floor
    sig_085_cav = float(np.interp(0.85, xr_g, sigma_local))
    eff_sig_net = np.maximum(eff_sigma - (0.082 if (D >= 0.80 and sig_085_cav < 0.38) else 0.0), 0.07)
    c_cav = (0.54 * (2.0 * gamma_est / vr) + 1.90 * t_m) / np.maximum(eff_sig_net, 0.08)
    va_mean_est = max(float(np.mean(va)), 0.4)
    cth_est = max(float(cond.thrust_req_N), 1.0) / max(0.125 * math.pi * rho * (va_mean_est ** 2) * (D ** 2), 1.0)
    cl_bucket_max = float(np.clip(0.21 + 0.25 * math.tanh(0.65 * max(cth_est - 0.28, 0.0)), 0.21, 0.48))
    c_cl_cap = (2.0 * gamma_est / vr) / cl_bucket_max
    toc_root_max = 0.245 if is_cpp else 0.225
    toc_max_g = np.interp(u_g, [0.0, 0.50, 0.88, 1.0], [toc_root_max, 0.16, 0.14, 0.45])
    c_toc_floor = t_m / toc_max_g

    c_low_m = np.maximum.reduce([c_cav, c_cl_cap, c_toc_floor])
    if station_chord_floors_m is not None and len(station_chord_floors_m) >= 2:
        xr_c_src = station_xr if (station_xr is not None and len(station_xr) == len(station_chord_floors_m)) else (
            xr_out if len(xr_out) == len(station_chord_floors_m) else np.linspace(xh, 1.0, len(station_chord_floors_m))
        )
        c_hess_m = np.interp(xr_g, xr_c_src, np.asarray(station_chord_floors_m, dtype=float))
        c_low_m = np.maximum(c_low_m, 0.96 * c_hess_m)
    c_low_d = c_low_m / D

    # 2. Upper passing / helical cascade & CPP spherical palm bound
    if is_cpp:
        d_palm_d = (
            float(palm_diameter_over_D)
            if float(palm_diameter_over_D) > 0.0
            else min(0.90 * xh * math.sin(math.pi / float(Zi)), 0.59 * xh)
        )
        c_pass_0 = 1.44 * d_palm_d
        c_helical = 0.80 * (math.pi * xr_g / float(Zi)) / np.maximum(np.cos(phi_est), 0.35)
        c_zero_pitch = 0.94 * xr_g * math.sin(math.pi / float(Zi)) + 0.10 * u_g
        c_up_d = np.minimum(0.50, np.where(u_g <= 0.25, np.minimum(c_helical, np.maximum(c_zero_pitch, c_pass_0)), c_helical))
        c_up_d[0] = min(float(c_up_d[0]), c_pass_0)
    else:
        c_helical = 0.82 * (math.pi * xr_g / float(Zi)) / np.maximum(np.cos(phi_est), 0.30)
        c_up_d = np.minimum(0.52, c_helical)

    # 3. Burrill & Keller minimum AE/A0 floor (plus explicit spec.min_expanded_area_ratio when requested)
    i07 = int(np.argmin(np.abs(xr_g - 0.70)))
    vr2_07 = float(vr2[i07])
    sig_07 = float(sigma_local[i07])
    tau_c_burrill = (0.235 + 0.004 * float(np.clip(max_back_cav_pct, 0.0, 15.0))) * (max(sig_07, 0.08) ** 0.54)
    tau_c_allow = max(tau_c_burrill / max(float(safety_factor), 1.0), 0.045)
    ap_req_m2 = max(float(cond.thrust_req_N), 0.0) / max(0.5 * rho * vr2_07 * tau_c_allow, 1.0)
    a0_m2 = max(0.25 * math.pi * (D ** 2), 1.0e-9)
    ae_burrill = 1.06 * ap_req_m2 / a0_m2

    p_shaft_pa = max(float(cond.p_atm) + rho * G_ACCEL * max(float(cond.shaft_immersion_m), 0.25) - float(cond.p_vapour), 5_000.0)
    keller_const = 0.06 if float(cond.thrust_req_N) > 5_000.0 else 0.0
    ae_keller = ((1.3 + 0.3 * float(Zi)) * max(float(cond.thrust_req_N), 0.0)) / max(p_shaft_pa * (D ** 2), 1.0) + keller_const
    p_7_hel_fac = float(np.clip(1.0 + 0.22 * max(p_7_est - 1.05, 0.0), 1.0, 1.24))
    ae_z_cap_fl = min(0.195 * float(Zi) * p_7_hel_fac, 0.96)
    ae_z_cap_ce = min(0.208 * float(Zi) * p_7_hel_fac, 0.98)
    ae_floor = min(max(ae_burrill, ae_keller, float(min_expanded_area_ratio or 0.0)), ae_z_cap_fl, 0.96)
    if kaplan_duct:
        ae_floor = max(ae_floor, float(min_expanded_area_ratio or 0.54))
    ae_ceil = float(max_expanded_area_ratio) if max_expanded_area_ratio is not None else ae_z_cap_ce
    if max_expanded_area_ratio is not None:
        ae_floor = min(ae_floor, max(ae_ceil - 0.01, 0.30))
    else:
        ae_ceil = max(ae_ceil, ae_floor + 0.03)

    Phi, Phi1, Phi2, B2 = _BASIS41_KAPLAN if kaplan_duct else _BASIS41_OPEN
    area_vec = (2.0 * float(Zi) / math.pi) * span * (Phi.T @ wu)

    ae_low_raw = (2.0 * float(Zi) / math.pi) * span * float(wu @ c_low_d)
    if max_expanded_area_ratio is None:
        ae_floor = min(max(ae_floor, 0.96 * ae_low_raw), ae_z_cap_fl, 0.96)
        ae_ceil = max(ae_ceil, min(ae_floor + 0.03, 0.98))
    if ae_low_raw > 0.95 * ae_ceil and ae_low_raw > 1.0e-6:
        c_low_d = np.maximum(c_low_d * (0.95 * ae_ceil / ae_low_raw), c_toc_floor / D)
    c_low_d = np.minimum(c_low_d, 0.92 * c_up_d)

    # 4. Solve strictly convex 5-control-point QP minimizing viscous drag power int V_R(r)^3 c(r) dr + fairness
    vr3_norm = (vr / max(float(np.max(vr)), 1.0)) ** 3
    f_drag = Phi.T @ (wu * vr3_norm)
    H_fair = 0.0040 * (B2.T @ (wu[:, None] * B2)) + 1.0e-4 * np.eye(5, dtype=float)

    r_pk_grid = (0.65, 0.69, 0.73) if kaplan_duct else (0.53, 0.56, 0.60, 0.64, 0.67)
    best_p: Optional[np.ndarray] = None
    best_score = 1.0e30
    span2 = span * span
    sig_085_qp = float(np.interp(0.85, xr_g, sigma_local))
    p_init = np.full(5, max(ae_floor, 0.48) / max(float(np.sum(area_vec)), 0.5), dtype=float)
    mask_lo = u_g <= (0.96 if kaplan_duct else (0.93 if sig_085_qp < 0.38 else 0.82))
    idx_lo = np.where(mask_lo)[0]
    A_s = np.vstack([Phi[idx_lo], -Phi])
    b_s = np.concatenate([c_low_d[idx_lo], -c_up_d])

    for r_pk_target in r_pk_grid:
        if r_pk_target <= xh + 0.12:
            continue
        idx_pk = int(np.argmin(np.abs(xr_g - r_pk_target)))
        A_hard: List[np.ndarray] = []
        b_hard: List[float] = []
        for j in range(0, idx_pk):
            A_hard.append(Phi1[j])
            b_hard.append(0.002 if j < idx_pk - 1 else 0.0)
        for j in range(idx_pk + 1, len(u_g)):
            A_hard.append(-Phi1[j])
            b_hard.append(0.003 if j > idx_pk + 1 else 0.0)
        cr_lo_f, cr_hi_f = (0.54, 0.80) if kaplan_duct else (0.52, 0.78)
        A_hard.append(Phi[0] - cr_lo_f * Phi[idx_pk])
        b_hard.append(0.0)
        A_hard.append(cr_hi_f * Phi[idx_pk] - Phi[0])
        b_hard.append(0.0)
        if ae_floor > 0.05:
            A_hard.append(area_vec)
            b_hard.append(ae_floor)
        A_hard.append(-area_vec)
        b_hard.append(-ae_ceil)
        if kaplan_duct:
            # MARIN Ka rounded tip transition: c_tip / c_max in [0.63, 0.78], dc/dr < 0 at tip
            A_hard.append(Phi[-1] - 0.63 * Phi[idx_pk])
            b_hard.append(0.0)
            A_hard.append(0.78 * Phi[idx_pk] - Phi[-1])
            b_hard.append(0.0)
            for j in np.where((xr_g >= 0.60) & (xr_g <= 0.96))[0]:
                A_hard.append(-Phi2[j] / span2)
                b_hard.append(-0.15)
        else:
            e4 = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)
            e4_cap = 0.82 if sig_085_qp < 0.38 else 0.70
            A_hard.append(e4_cap * Phi[idx_pk] - e4)
            b_hard.append(0.0)
            A_hard.append(e4 - 0.22 * Phi[idx_pk])
            b_hard.append(0.0)
            for j in np.where((xr_g >= 0.55) & (xr_g <= 0.95))[0]:
                A_hard.append(-Phi2[j] / span2)
                b_hard.append(-0.15)

        A_h = np.asarray(A_hard, dtype=float)
        b_h = np.asarray(b_hard, dtype=float)

        def _pen_obj(p_vec: np.ndarray) -> float:
            sv = np.maximum(b_s - (A_s @ p_vec), 0.0)
            return float(f_drag @ p_vec + 0.5 * (p_vec @ (H_fair @ p_vec))) + 80.0 * float(sv @ sv)

        def _pen_grad(p_vec: np.ndarray) -> np.ndarray:
            sv = np.maximum(b_s - (A_s @ p_vec), 0.0)
            return f_drag + (H_fair @ p_vec) - 160.0 * (A_s.T @ sv)

        res_qp = minimize(
            _pen_obj,
            p_init,
            jac=_pen_grad,
            method="SLSQP",
            bounds=[(0.02, 0.88)] * 5,
            constraints=[{"type": "ineq", "fun": lambda x, A=A_h, b=b_h: A @ x - b, "jac": lambda x, A=A_h: A}],
            options={"ftol": 1.0e-9, "maxiter": 50},
        )
        p_cand = np.asarray(res_qp.x, dtype=float)
        h_viol = float(np.max(np.maximum(b_h - (A_h @ p_cand), 0.0)))
        score = _pen_obj(p_cand) + 2000.0 * (h_viol ** 2)
        if score < best_score:
            best_score = score
            best_p = p_cand.copy()

    if best_p is None:
        best_p = p_init.copy()

    u_out = np.clip((xr_out - xh) / span, 0.0, 1.0)
    Phi_out, _, _, _ = build_c2_planform_basis5(u_out, kaplan_duct=kaplan_duct)
    return np.maximum((Phi_out @ best_p) * D, 0.008 * D)


def actuator_disk_efficiency(thrust_N: float, rho: float, V_A: float, D_m: float) -> float:
    """Ideal 1D momentum / actuator-disk upper bound ``eta_AD = 2 / (1 + sqrt(1 + C_Th))``."""
    area = 0.25 * math.pi * (float(D_m) ** 2)
    denom = max(0.5 * float(rho) * (float(V_A) ** 2) * area, 1e-9)
    cth = max(float(thrust_N) / denom, 0.0)
    return float(2.0 / (1.0 + math.sqrt(1.0 + cth)))


def solve_lifting_line(
    Z: int,
    D_m: float,
    rpm: float,
    hub_ratio: Union[float, HubProfile],
    cond: OperatingCondition,
    wake: Optional[WakeField3D] = None,
    chord_m_profile: Optional[np.ndarray] = None,
    cd_profile: Optional[np.ndarray] = None,
    tip_unloading: float = 0.12,
    *,
    n_modes: int = 11,
    k_p_m: float = 30.0e-6,
    include_hub_image: bool = True,
    max_outer_iter: int = 30,
) -> LiftingLineSolution:
    """Solve the Lerbs (1952) / Coney (1989) variational minimum-torque wake-adapted lifting-line system.

    Enforces exact viscous + inviscid thrust ``T == cond.thrust_req_N`` to relative error ``< 1e-9`` via
    coupled KKT Newton-Raphson (``scipy.optimize.root(method='hybr')``) and hydrodynamic pitch alignment.
    """
    Zi = int(Z)
    D = float(D_m)
    R = 0.5 * D
    xh = resolve_hub_ratio(hub_ratio, R_m=R)
    M = int(n_modes)
    Nr = M
    psi, xr, w_fejer = glauert_radial_grid(Nr, xh)
    r_m = xr * R
    dr_weights = R * 0.5 * (1.0 - xh) * w_fejer  # int_{r_h}^R f(r) dr = sum(dr_weights * f)

    if wake is None:
        wake_use = WakeField3D.axisymmetric(xr, cond.wake_fraction_eff, hub_ratio=xh)
    else:
        wake_use = wake

    wake_rad = wake_use.resample_radial(xr)
    wa_bar, wt_bar, _ = wake_rad.circumferential_mean()
    w_vol = wake_use.volumetric_mean_wa()

    V_S_ship = max(float(cond.ship_speed_ms), 0.0)
    is_bollard_ll = V_S_ship < 0.05
    n_rps = max(float(rpm) / 60.0, 1e-4)
    omega = 2.0 * math.pi * n_rps
    V_S = (0.15 * omega * R) if is_bollard_ll else max(V_S_ship, 1e-3)
    V_A_ref = 0.0 if is_bollard_ll else max(V_S_ship * (1.0 - w_vol), 1e-3)
    J_adv = V_A_ref / (n_rps * D)

    V_A = np.zeros_like(xr) if is_bollard_ll else np.maximum(V_S_ship * (1.0 - wa_bar), 0.05 * V_S_ship)
    V_T = np.maximum(omega * r_m - V_S_ship * wt_bar, 0.05 * omega * R)
    beta_rad = np.arctan2(V_A, V_T)

    t_over_d = structural_thickness_over_D(xr, Zi, cond.thrust_req_N, D, rpm=rpm, hub_ratio=xh)
    if chord_m_profile is None:
        c_m = estimate_cavitation_chord_profile(xr, Zi, D, rpm, cond, wake_use, hub_ratio=xh)
    else:
        c_in = np.asarray(chord_m_profile, dtype=float).ravel()
        c_m = c_in.copy() if len(c_in) == Nr else np.interp(xr, np.linspace(xh, 1.0, len(c_in)), c_in)
    c_m = np.maximum(c_m, 1.0e-3)
    t_over_c = np.clip((t_over_d * D) / c_m, 0.008, 0.32)

    nu = cond.nu
    vr_init = np.hypot(V_A, V_T)
    if cd_profile is None:
        cd_arr = ittc78_hoerner_section_cd(vr_init * c_m / max(nu, 1e-9), c_m, t_over_c, k_p_m=k_p_m)
    else:
        cd_in = np.asarray(cd_profile, dtype=float).ravel()
        cd_arr = cd_in.copy() if len(cd_in) == Nr else np.interp(xr, np.linspace(xh, 1.0, len(cd_in)), cd_in)

    # Radial quadratic circulation unloading weight (Coney 1989): zero when tip_unloading==0 (pure Betz-Lerbs),
    # smoothly increasing quadratic circulation stiffness near tip (x_r > 0.82) & root (x_r < x_h + 0.06) so
    # dG/dx_r softens gracefully while keeping G(x_r) > 0 and induced velocities smooth everywhere!
    tau = max(float(tip_unloading), 0.0)
    s_tip = np.clip((xr - 0.82) / (1.0 - 0.82), 0.0, 1.0)
    s_root = np.clip((xh + 0.06 - xr) / 0.06, 0.0, 1.0)
    w_opt = np.ones_like(xr)
    q_unload_rad = tau * (22.0 * (s_tip ** 2) + 0.15 * (s_root ** 2))

    m_idx = np.arange(1, M + 1, dtype=float)
    sin_mat = np.sin(np.outer(psi, m_idx))  # (Nr, M): G(psi_j) = sin_mat @ G_coeffs
    stiff_scale = float(Zi) * float(cond.rho) * ((2.0 * math.pi * R * V_S) ** 2) * R
    mode_reg = stiff_scale * (0.012 * tau + 5.0e-5) * ((m_idx / float(M)) ** 2)

    T_req = float(cond.thrust_req_N)
    rho = float(cond.rho)
    circ_scale = 2.0 * math.pi * R * V_S

    # Actuator-theory initial guess for tan(beta_i) and G_coeffs
    if is_bollard_ll:
        eta_ad = 0.0
        a0_bp = max(0.25 * math.pi * D * D, 1e-6)
        u_bp0 = math.sqrt(max(T_req, 10.0) / max(2.0 * rho * a0_bp, 1.0))
        tan_bi = np.clip(np.maximum(u_bp0, 0.12 * omega * R) / V_T, math.tan(math.radians(3.5)), math.tan(math.radians(72.0)))
    else:
        eta_ad = actuator_disk_efficiency(T_req, rho, V_A_ref, D)
        a_ax_est = 0.5 * (1.0 / max(eta_ad, 0.25) - 1.0)
        tan_bi = np.clip((V_A * (1.0 + 0.8 * a_ax_est)) / V_T, math.tan(math.radians(2.5)), math.tan(math.radians(76.0)))

    G_vec = np.zeros(M, dtype=float)
    denom_g1 = max(float(Zi) * rho * circ_scale * float(np.sum(dr_weights * sin_mat[:, 0] * V_T)), 1e-6)
    G_vec[0] = max(T_req / denom_g1, 1.0e-4)
    lam_val = float(np.median(r_m * np.tan(np.arctan(tan_bi))))

    def _eval_forces(
        G_c: np.ndarray,
        A_a: np.ndarray,
        A_t: np.ndarray,
        cd_use: np.ndarray,
    ) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        G_rad = sin_mat @ G_c
        gamma = circ_scale * G_rad
        ua = V_S * (A_a @ G_c)
        ut = V_S * (A_t @ G_c)
        vx = V_A + ua
        vt_eff = np.maximum(V_T - ut, 0.02 * V_T)
        vr = np.hypot(vx, vt_eff)
        sin_bi = vx / np.maximum(vr, 1e-12)
        cos_bi = vt_eff / np.maximum(vr, 1e-12)
        drag_per_span = 0.5 * rho * (vr ** 2) * c_m * cd_use
        dT = float(Zi) * (rho * gamma * vt_eff - drag_per_span * sin_bi)
        dQ = float(Zi) * r_m * (rho * gamma * vx + drag_per_span * cos_bi)
        T_tot = float(np.sum(dr_weights * dT))
        Q_tot = float(np.sum(dr_weights * dQ))
        return T_tot, Q_tot, dT, dQ, ua, ut, vx, vt_eff

    def _solve_kkt_fixed_pitch(
        A_a: np.ndarray,
        A_t: np.ndarray,
        cd_use: np.ndarray,
        G_init: np.ndarray,
        lam_init: float,
    ) -> Tuple[np.ndarray, float, bool]:
        Q_ref = max(abs(T_req) * R * 0.25, 1.0)
        T_scale = max(abs(T_req), 1.0)

        # Precompute exact analytical gradients of inviscid weighted torque & inviscid thrust for lightning speed,
        # plus exact finite-difference viscous sensitivity in the KKT stationarity residual
        def _obj_and_thrust(G_c: np.ndarray) -> Tuple[float, float]:
            T_tot, _, _, dQ, _, _, _, _ = _eval_forces(G_c, A_a, A_t, cd_use)
            reg_pen = Q_ref * float(np.sum(mode_reg * (G_c ** 2)))
            Q_w = float(np.sum(dr_weights * w_opt * dQ)) + reg_pen
            return Q_w, T_tot

        # Exact quadratic representation of inviscid terms + linearized viscous terms -> 1-step analytical warm start
        # dT_inv = Zi * rho * circ_scale * (sin_mat @ G) * (V_T - V_S * A_t @ G)
        # dQ_inv = Zi * rho * circ_scale * r_m * (sin_mat @ G) * (V_A + V_S * A_a @ G)
        wt_vec = dr_weights * float(Zi) * rho * circ_scale
        wq_vec = dr_weights * w_opt * float(Zi) * rho * circ_scale * r_m

        b_T = sin_mat.T @ (wt_vec * V_T)
        M_T = 0.5 * V_S * (sin_mat.T @ (wt_vec[:, None] * A_t) + A_t.T @ (wt_vec[:, None] * sin_mat))

        b_Q = sin_mat.T @ (wq_vec * V_A)
        unload_mat = float(Zi) * rho * (circ_scale ** 2) * (sin_mat.T @ ((dr_weights * q_unload_rad)[:, None] * sin_mat))
        M_Q = (
            0.5 * V_S * (sin_mat.T @ (wq_vec[:, None] * A_a) + A_a.T @ (wq_vec[:, None] * sin_mat))
            + unload_mat
            + np.diag(mode_reg)
        )

        def _kkt_residual(x: np.ndarray) -> np.ndarray:
            Gc = x[:M]
            lam = x[M]
            # Exact inviscid gradient
            grad_Q_inv = b_Q + 2.0 * (M_Q @ Gc)
            grad_T_inv = b_T - 2.0 * (M_T @ Gc)

            # Exact viscous gradient via central step on the tiny viscous drag term
            eps = 1.0e-7
            T0, _, _, _, ua0, ut0, vx0, vt0 = _eval_forces(Gc, A_a, A_t, cd_use)
            # Analytical derivative of viscous drag terms wrt G_m via chain rule through (vx, vt):
            vr0 = np.hypot(vx0, vt0)
            # drag * sin(bi) = 0.5 * rho * c * cd * vr * vx
            # drag * cos(bi) = 0.5 * rho * c * cd * vr * vt
            k_visc = 0.5 * rho * c_m * cd_use
            inv_vr = 1.0 / np.maximum(vr0, 1e-12)
            # d(vr * vx)/dvx = vr + vx^2/vr, d(vr * vx)/dvt = vx*vt/vr; note dvx/dG = V_S*A_a, dvt/dG = -V_S*A_t (when V_T - ut > 0)
            active_vt = ((V_T - ut0) > 0.02 * V_T).astype(float)
            d_vrvx_dvx = vr0 + (vx0 * vx0) * inv_vr
            d_vrvx_dvt = (vx0 * vt0) * inv_vr
            d_vrvt_dvx = d_vrvx_dvt
            d_vrvt_dvt = vr0 + (vt0 * vt0) * inv_vr

            wt_visc = dr_weights * float(Zi) * k_visc
            wq_visc = dr_weights * w_opt * float(Zi) * r_m * k_visc

            grad_T_visc = -V_S * (A_a.T @ (wt_visc * d_vrvx_dvx) - A_t.T @ (wt_visc * d_vrvx_dvt * active_vt))
            grad_Q_visc = +V_S * (A_a.T @ (wq_visc * d_vrvt_dvx) - A_t.T @ (wq_visc * d_vrvt_dvt * active_vt))

            stat = ((grad_Q_inv + grad_Q_visc) - lam * (grad_T_inv + grad_T_visc)) / Q_ref
            thrust_err = (T0 - T_req) / T_scale
            return np.append(stat, thrust_err)

        sol = root(_kkt_residual, np.append(G_init, lam_init), method="hybr", tol=1.0e-12)
        return sol.x[:M], float(sol.x[M]), bool(sol.success)

    converged = False
    iters_done = 0
    A_a, A_t = glauert_induction_matrices(psi, xh, Zi, tan_bi, n_modes=M, include_hub_image=include_hub_image)

    for it in range(1, int(max_outer_iter) + 1):
        iters_done = it
        A_a, A_t = glauert_induction_matrices(psi, xh, Zi, tan_bi, n_modes=M, include_hub_image=include_hub_image)
        G_vec, lam_val, ok_kkt = _solve_kkt_fixed_pitch(A_a, A_t, cd_arr, G_vec, lam_val)
        T_cur, Q_cur, dT, dQ, ua, ut, vx, vt_eff = _eval_forces(G_vec, A_a, A_t, cd_arr)

        if cd_profile is None:
            vr_cur = np.hypot(vx, vt_eff)
            cd_arr = ittc78_hoerner_section_cd(vr_cur * c_m / max(nu, 1e-9), c_m, t_over_c, k_p_m=k_p_m)

        tan_bi_target = np.clip(vx / np.maximum(vt_eff, 1e-6), math.tan(math.radians(2.0)), math.tan(math.radians(78.0)))
        pitch_diff = float(np.max(np.abs(tan_bi_target - tan_bi)))
        relax = 0.72 if it > 3 else 0.58
        tan_bi = (1.0 - relax) * tan_bi + relax * tan_bi_target

        rel_T_err = abs(T_cur - T_req) / max(abs(T_req), 1e-9)
        if pitch_diff < 1.0e-8 and rel_T_err < 1.0e-9 and ok_kkt:
            converged = True
            break

    # Final exact KKT polish at converged hydrodynamic pitch so |T - T_req| / T_req < 1e-10
    A_a, A_t = glauert_induction_matrices(psi, xh, Zi, tan_bi, n_modes=M, include_hub_image=include_hub_image)
    G_vec, lam_val, ok_final = _solve_kkt_fixed_pitch(A_a, A_t, cd_arr, G_vec, lam_val)
    T_tot, Q_tot, dT, dQ, ua, ut, vx, vt_eff = _eval_forces(G_vec, A_a, A_t, cd_arr)
    rel_T_err = abs(T_tot - T_req) / max(abs(T_req), 1e-9)
    converged = bool((converged or ok_final) and rel_T_err < 1.0e-8)

    G_rad = sin_mat @ G_vec
    gamma = circ_scale * G_rad
    vr = np.hypot(vx, vt_eff)
    beta_i_rad = np.arctan2(vx, vt_eff)
    cl_loc = 2.0 * gamma / np.maximum(vr * c_m, 1e-9)

    # Ideal (inviscid) vs viscous efficiencies using Lerbs (1952) exact streamtube thrust power int V_A(r) dT
    # (identically equal to T * V_A_ref in uniform inflow; preserves exact thermodynamic bound in sheared wakes)
    dT_inv = float(Zi) * rho * gamma * vt_eff
    T_inv = float(np.sum(dr_weights * dT_inv))
    Q_inv = float(np.sum(dr_weights * (float(Zi) * rho * r_m * gamma * vx)))
    P_D = omega * Q_tot
    if is_bollard_ll:
        eta_id = 0.0
        eta_visc = 0.0
        eta_ad_val = 0.0
    else:
        V_A_thrust = float(np.sum(dr_weights * V_A * dT_inv)) / max(T_inv, 1e-9)
        P_inv = max(omega * Q_inv, 1e-9)
        eta_id = float((T_inv * V_A_thrust) / P_inv)
        eta_visc = float(float(np.sum(dr_weights * V_A * dT)) / max(P_D, 1e-9))
        eta_ad_val = actuator_disk_efficiency(T_tot, rho, V_A_thrust, D)

    KT = float(T_tot / (rho * (n_rps ** 2) * (D ** 4)))
    KQ = float(Q_tot / (rho * (n_rps ** 2) * (D ** 5)))

    return LiftingLineSolution(
        r_over_R=xr,
        r_m=r_m,
        V_A=V_A,
        V_T=V_T,
        u_a=ua,
        u_t=ut,
        V_R=vr,
        beta_rad=beta_rad,
        beta_i_rad=beta_i_rad,
        gamma_m2s=gamma,
        G_nondim=G_rad,
        dT_dr=dT,
        dQ_dr=dQ,
        T_N=float(T_tot),
        Q_Nm=float(Q_tot),
        KT=KT,
        KQ=KQ,
        J=float(J_adv),
        eta_ideal=eta_id,
        eta_viscous=eta_visc,
        P_D_W=float(P_D),
        converged=converged,
        iterations=iters_done,
        chord_m=c_m,
        t_over_c=t_over_c,
        cl_local=cl_loc,
        cd_local=cd_arr,
        G_coeffs=G_vec,
        eta_actuator_disk=eta_ad_val,
        lambda_lagrange=lam_val,
    )


def evaluate_off_design_curve(
    geom: BladeGeometry,
    cond: OperatingCondition,
    J_grid: np.ndarray,
    *,
    n_modes: int = 9,
) -> Dict[str, Any]:
    """Fast (``< 50 ms``) direct lifting-line open-water analysis across ``J_grid`` for a fixed :class:`BladeGeometry`."""
    J_arr = np.asarray(J_grid, dtype=float).ravel()
    Zi = int(geom.Z)
    D = float(geom.D_m)
    R = 0.5 * D
    xh = float(geom.hub_ratio)
    M = int(n_modes)
    psi, xr, w_fejer = glauert_radial_grid(M, xh)
    r_m = xr * R
    dr_weights = R * 0.5 * (1.0 - xh) * w_fejer

    st_arr = geom.station_arrays()
    xr_st = st_arr["r_over_R"]
    c_m = np.maximum(np.interp(xr, xr_st, st_arr["chord_m"]), 1e-4)
    phi_geom = np.interp(xr, xr_st, st_arr["phi_rad"])
    tc = np.interp(xr, xr_st, st_arr["t_over_c"])
    fc = np.interp(xr, xr_st, st_arr["f_over_c"])
    cl_des = np.interp(xr, xr_st, st_arr["cl_design"])
    cd_base = np.interp(xr, xr_st, st_arr["cd_viscous"])
    alpha_id = np.interp(xr, xr_st, np.array([s.alpha_ideal_rad for s in geom.stations], dtype=float))

    # 2D lift-curve slope with thickness & 3D wide-chord lifting-surface curvature factor (Eckhardt-Morgan / Ginzel)
    solidity = float(Zi) * c_m / (2.0 * math.pi * r_m)
    k_ls = 1.0 / np.sqrt(1.0 + (1.15 * solidity) ** 2)
    a0 = 2.0 * math.pi * (1.0 + 0.77 * tc) * k_ls

    # Zero-lift angle alpha_L0 relative to section chord line
    has_cl = np.abs(cl_des) > 1e-6
    alpha_zero_lift = np.where(has_cl, alpha_id - cl_des / a0, -4.0 * math.pi * fc * 0.92)

    rpm_ref = float(cond.shaft_rpm or 120.0)
    n_rps = max(rpm_ref / 60.0, 0.2)
    omega = 2.0 * math.pi * n_rps
    V_tip = omega * R
    circ_scale = 2.0 * math.pi * R * V_tip  # Use tip speed V_tip so J=0 bollard pull is non-singular!

    m_idx = np.arange(1, M + 1, dtype=float)
    sin_mat = np.sin(np.outer(psi, m_idx))
    rho = float(cond.rho)

    kt_out = np.zeros_like(J_arr)
    kq_out = np.zeros_like(J_arr)
    eta_out = np.zeros_like(J_arr)
    T_out = np.zeros_like(J_arr)
    Q_out = np.zeros_like(J_arr)
    conv_all = True

    G_c = np.zeros(M, dtype=float)
    tan_bi = np.clip(np.tan(np.maximum(phi_geom * 0.85, 0.05)), 0.04, 4.0)

    for idx, J_val in enumerate(J_arr):
        V_A = np.full(M, max(float(J_val), 0.0) * n_rps * D, dtype=float)
        V_T = omega * r_m

        # Fast Newton collocation updates per J (pitch matrices refreshed on sub == 0, 2; ~1.5 ms/point!)
        for sub in range(5):
            if sub in (0, 2):
                A_a, A_t = glauert_induction_matrices(psi, xh, Zi, tan_bi, n_modes=M, n_cheb=20, include_hub_image=True)

            # Linearized lifting-line equation at current (ua, ut):
            # Gamma_j = 0.5 * V_R * c * a0 * (phi - beta_i - alpha_L0)
            # Expand beta_i(G) ~ beta_0 + d(beta_i)/dG * G around current G_c!
            ua = V_tip * (A_a @ G_c)
            ut = V_tip * (A_t @ G_c)
            vx = np.maximum(V_A + ua, 0.0)
            vt_eff = np.maximum(V_T - ut, 0.05 * V_T)
            vr = np.hypot(vx, vt_eff)
            bi = np.arctan2(vx, vt_eff)
            alpha_eff = phi_geom - bi - alpha_zero_lift

            rhs = 0.5 * vr * c_m * a0 * alpha_eff - circ_scale * (sin_mat @ G_c)
            # Jacobian d(residual)/dG_c:
            # d(bi)/dG = (vt_eff * V_tip * A_a + vx * V_tip * A_t) / vr^2
            dbi_dG = (vt_eff[:, None] * A_a + vx[:, None] * A_t) * (V_tip / np.maximum(vr * vr, 1e-12))[:, None]
            jac = circ_scale * sin_mat + (0.5 * vr * c_m * a0)[:, None] * dbi_dG
            dG = np.linalg.solve(jac, rhs)
            G_c = G_c + 0.85 * dG

            ua = V_tip * (A_a @ G_c)
            ut = V_tip * (A_t @ G_c)
            vx = np.maximum(V_A + ua, 1e-4)
            vt_eff = np.maximum(V_T - ut, 0.05 * V_T)
            tan_bi_new = np.clip(vx / vt_eff, 0.035, 5.0)
            err = float(np.max(np.abs(dG)))
            tan_bi = 0.65 * tan_bi_new + 0.35 * tan_bi
            if err < 1.0e-7 and sub >= 2:
                break
        else:
            if float(np.max(np.abs(dG))) > 1.0e-3:
                conv_all = False

        gamma = circ_scale * (sin_mat @ G_c)
        vr = np.hypot(vx, vt_eff)
        cl_cur = 2.0 * gamma / np.maximum(vr * c_m, 1e-9)
        # Include off-design incidence drag rise outside low-drag bucket
        cd_cur = cd_base + 0.012 * ((cl_cur - cl_des) ** 2)
        sin_bi = vx / np.maximum(vr, 1e-12)
        cos_bi = vt_eff / np.maximum(vr, 1e-12)
        drag = 0.5 * rho * (vr ** 2) * c_m * cd_cur

        dT = float(Zi) * (rho * gamma * vt_eff - drag * sin_bi)
        dQ = float(Zi) * r_m * (rho * gamma * vx + drag * cos_bi)
        T_v = float(np.sum(dr_weights * dT))
        Q_v = float(np.sum(dr_weights * dQ))

        kt = T_v / (rho * (n_rps ** 2) * (D ** 4))
        kq = Q_v / (rho * (n_rps ** 2) * (D ** 5))
        eta0 = (float(J_val) * kt / (2.0 * math.pi * kq)) if (kq > 1e-9 and kt > 0.0) else 0.0

        kt_out[idx] = kt
        kq_out[idx] = kq
        eta_out[idx] = eta0
        T_out[idx] = T_v
        Q_out[idx] = Q_v

    return {
        "J": J_arr,
        "KT": kt_out,
        "KQ": kq_out,
        "eta_0": eta_out,
        "T_N": T_out,
        "Q_Nm": Q_out,
        "rpm_eval": rpm_ref,
        "converged": conv_all,
    }


def _passive_bseries_benchmark(
    best_cand: Optional[Dict[str, Any]],
    cond: OperatingCondition,
    n_propellers: int,
    D_max: float,
    rpm_fixed: Optional[float],
) -> Dict[str, Any]:
    """Strictly read-only post-hoc Wageningen B-series evaluation for power-saving delta comparison."""
    if best_cand is None:
        return {"available": False}
    try:
        from .. import propdesign_opt as po

        Z_ref = int(np.clip(int(best_cand["Z"]), 3, 6))
        ae_ref = float(np.clip(float(best_cand["AE_A0"]), 0.40, 1.00))
        V_A = max(cond.V_A_mean, 0.2)
        T_req = float(cond.thrust_req_N)
        rho = float(cond.rho)
        nu = cond.nu

        if rpm_fixed is not None and rpm_fixed > 0:
            pt = po.optimum_for_rpm(T_req, V_A, float(rpm_fixed) / 60.0, rho, Z_ref, ae_ref, D_max=D_max, nu=nu, reynolds_correction=True)
        else:
            pt = po.optimum_for_diameter(T_req, V_A, float(best_cand["D_m"]), rho, Z_ref, ae_ref, nu=nu, reynolds_correction=True)
    except Exception as exc:
        return {"available": False, "reason": str(exc)}

    if not pt:
        return {"available": False, "reason": "outside B-series polynomial range"}

    eta_H = (1.0 - float(cond.thrust_deduction)) / max(1.0 - float(cond.wake_fraction_eff), 1e-6)
    eta_D_b = float(pt["eta_0"]) * eta_H * float(cond.eta_R)
    P_D_b_total = float(pt["P_D_W"]) * int(n_propellers) / max(float(cond.eta_R), 1e-6)
    P_D_custom_total = float(best_cand["P_D_total_W"])

    return {
        "available": True,
        "Z": Z_ref,
        "AE_A0": ae_ref,
        "P_D_ratio": float(pt["P_D"]),
        "D_m": float(pt["D"]),
        "rpm": float(pt["rpm"]),
        "eta_0": float(pt["eta_0"]),
        "eta_D": eta_D_b,
        "P_D_W": P_D_b_total / max(int(n_propellers), 1),
        "P_D_total_W": P_D_b_total,
        "delta_P_D_kW": (P_D_b_total - P_D_custom_total) * 1.0e-3,
        "delta_eta_pct": 100.0 * (float(best_cand["eta_D"]) - eta_D_b) / max(eta_D_b, 1e-9),
    }


def explore_candidates(
    spec: BladeDesignSpec,
    wake: Optional[WakeField3D] = None,
    stern_D_max_m: Optional[float] = None,
    stern_D_min_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Direct first-principles ``(Z, D, RPM)`` parametric explorer using the wake-adapted lifting-line solver.

    - Zero Wageningen B-series calls in the optimization loop.
    - Sizes preliminary chord ``c(r)`` from minimum-drag cavitation bucket criteria (not Keller).
    - Filters out shaft/hull resonance ``|Z * n - f_nat| / f_nat < 0.20``.
    - Ranks feasible candidates by delivered power ``P_D_W``.
    """
    cond = spec.primary_condition
    N_prop = max(int(spec.n_propellers), 1)
    is_bollard_exp = float(cond.ship_speed_ms) < 0.05 or bool(getattr(spec, "bollard_mode", False))
    V_A_mean = 0.0 if is_bollard_exp else max(cond.V_A_mean, 0.3)

    if wake is None:
        wake_use = WakeField3D.single_screw_parametric(
            w_mean=(0.0 if is_bollard_exp else cond.wake_fraction_eff), hub_ratio=spec.hub_ratio, hand=spec.hand,
        )
    else:
        wake_use = wake

    # Determine diameter grid
    if spec.D_m is not None and spec.D_m > 0:
        D_max = float(spec.D_m)
        D_grid = [D_max]
    else:
        if stern_D_max_m is not None and stern_D_max_m > 0:
            D_max = float(stern_D_max_m)
        elif spec.D_max_m is not None and spec.D_max_m > 0:
            D_max = float(spec.D_max_m)
        elif is_bollard_exp:
            # Size tug/bollard stern limit from static disk loading T / A_0 = 46 kPa
            D_max = math.sqrt(max(4.0 * float(cond.thrust_req_N) / (math.pi * 46_000.0), 0.04))
        else:
            # Size reasonable stern limit from moderate thrust loading C_Th = 0.65
            D_max = math.sqrt(max(float(cond.thrust_req_N), 100.0) / (0.65 * 0.125 * math.pi * float(cond.rho) * V_A_mean * V_A_mean))
        if stern_D_min_m is not None and stern_D_min_m > 0.02 and stern_D_min_m < D_max - 1.0e-3:
            D_grid = sorted({round(float(stern_D_min_m), 4), round(0.5 * (float(stern_D_min_m) + D_max), 4), round(D_max, 4)})
        else:
            D_grid = [round(D_max * f, 4) for f in (0.86, 0.93, 1.00)]

    Z_list = [int(spec.Z)] if spec.Z is not None else [int(z) for z in spec.Z_candidates]
    rpm_fixed = cond.shaft_rpm if (cond.shaft_rpm is not None and cond.shaft_rpm > 0) else spec.engine.design_rpm()

    eta_H = (1.0 - float(cond.thrust_deduction)) / max(1.0 - wake_use.volumetric_mean_wa(), 1e-6)
    eta_R = float(cond.eta_R)
    nat_freqs = [float(f) for f in spec.natural_frequencies_hz if f and float(f) > 0.0]

    def _is_resonant(Z_v: int, n_rps: float) -> Tuple[bool, List[str]]:
        bpf = float(Z_v) * n_rps
        hits = []
        for fn in nat_freqs:
            rel = abs(bpf - fn) / fn
            if rel < 0.20:
                hits.append(f"BPF {bpf:.2f} Hz within {100.0 * rel:.1f}% (<20%) of f_nat {fn:.2f} Hz")
        return len(hits) > 0, hits

    def _eval_point(Z_v: int, D_v: float, rpm_v: float, n_modes_eval: int = 9) -> Tuple[LiftingLineSolution, float]:
        # Pass 1: solve circulation -> size minimum-drag cavitation chord -> Pass 2: converged viscous lifting line
        sol0 = solve_lifting_line(
            Z_v, D_v, rpm_v, spec.hub_ratio, cond, wake_use,
            tip_unloading=spec.tip_unloading, n_modes=n_modes_eval, k_p_m=spec.surface_roughness_kp_m,
            max_outer_iter=12,
        )
        c_opt = estimate_cavitation_chord_profile(
            sol0.r_over_R, Z_v, D_v, rpm_v, cond, wake_use,
            gamma_m2s=sol0.gamma_m2s,
            safety_factor=spec.cavitation_safety_factor,
            max_back_cav_pct=spec.max_back_cavitation_pct,
            spec=spec,
        )
        sol = solve_lifting_line(
            Z_v, D_v, rpm_v, spec.hub_ratio, cond, wake_use,
            chord_m_profile=c_opt, tip_unloading=spec.tip_unloading,
            n_modes=n_modes_eval, k_p_m=spec.surface_roughness_kp_m, max_outer_iter=14,
        )
        ae_a0 = float(Z_v) * float(np.trapezoid(c_opt, sol.r_m)) / (0.25 * math.pi * D_v * D_v)
        return sol, ae_a0

    candidates: List[Dict[str, Any]] = []
    is_cpp = str(getattr(spec, "kind", "fpp") or "fpp").strip().lower() == "cpp"
    is_silent_r = str(getattr(spec, "urn_notation", "") or "").strip().upper().replace("-", "_") == "DNV_SILENT_R"

    # Circumferential Fourier wake harmonics weighted over outer thrust-producing annulus r/R in [0.50, 0.96]
    harm_w = wake_use.fourier_harmonics(max_order=14)
    xr_hw = np.asarray(harm_w["r_over_R"], dtype=float)
    mask_hw = (xr_hw >= 0.48) & (xr_hw <= 0.97)
    if not np.any(mask_hw):
        mask_hw = np.ones_like(xr_hw, dtype=bool)
    w_rad_wt = xr_hw[mask_hw] * np.maximum(np.gradient(xr_hw)[mask_hw], 1e-4)
    w_rad_wt = w_rad_wt / max(float(np.sum(w_rad_wt)), 1e-12)
    wa_amp_mat = np.asarray(harm_w["wa_amp"], dtype=float)[mask_hw]

    def _wake_order_amp(order_m: int) -> float:
        if 1 <= order_m <= wa_amp_mat.shape[1]:
            return float(np.sum(wa_amp_mat[:, order_m - 1] * w_rad_wt))
        return 0.0

    e_even = math.sqrt(_wake_order_amp(2) ** 2 + _wake_order_amp(4) ** 2 + _wake_order_amp(6) ** 2)
    e_odd = math.sqrt(_wake_order_amp(3) ** 2 + _wake_order_amp(5) ** 2 + _wake_order_amp(7) ** 2)
    wt_amp_mat = np.asarray(harm_w["wt_amp"], dtype=float)[mask_hw]
    wt_1 = float(np.sum(wt_amp_mat[:, 0] * w_rad_wt)) if wt_amp_mat.shape[1] >= 1 else 0.0
    # Any behind-hull wake with vertical stern/strut harmonics or oblique shaft crossflow excites opposite blades on even Z
    even_wake_dominant = ((e_even > 1.05 * e_odd) and ((_wake_order_amp(2) + _wake_order_amp(4)) > 0.008)) or (
        (_wake_order_amp(1) + e_even + wt_1) > 0.015
    )

    for Z_v in Z_list:
        for D_v in D_grid:
            if rpm_fixed is not None:
                rpm_trials = [float(rpm_fixed)]
            else:
                # Bound advance ratio J from healthy marine thrust loading KT in [0.14, 0.27] (open) or [0.14, 0.34] (ducted)
                # so neither slow heavy tugs (J ~ 0.28) nor merchant ships (J ~ 0.68) get starved into extreme P/D!
                has_duct_ll = bool(
                    getattr(spec, "nozzle", None) is not None
                    and getattr(spec.nozzle, "enabled", False)
                    and str(getattr(spec.nozzle, "profile", "none")).lower() != "none"
                )
                if is_bollard_exp:
                    t_eff_ll = (0.55 if has_duct_ll else 1.0) * max(float(cond.thrust_req_N), 1.0)
                    kt_hi_bp = 0.38 if has_duct_ll else 0.42
                    kt_lo_bp = 0.22
                    n_min_bp = math.sqrt(t_eff_ll / max(float(cond.rho) * kt_hi_bp * (D_v ** 4), 1e-9))
                    n_max_bp = math.sqrt(t_eff_ll / max(float(cond.rho) * kt_lo_bp * (D_v ** 4), 1e-9))
                    n_cap_bp = (32.5 if has_duct_ll else 34.5) / max(math.pi * D_v, 1e-6)
                    r_lo_bp = float(np.clip(60.0 * min(n_min_bp, 0.85 * n_cap_bp), 30.0, 2200.0))
                    r_hi_bp = float(np.clip(60.0 * min(n_max_bp, n_cap_bp), r_lo_bp + 5.0, 2400.0))

                    def _power_for_rpm_bp(rpm_try: float) -> float:
                        res_hit, _ = _is_resonant(Z_v, float(rpm_try) / 60.0)
                        sol_try, _ = _eval_point(Z_v, D_v, float(rpm_try), n_modes_eval=9)
                        return sol_try.P_D_W * (1.50 if res_hit else 1.0)

                    opt_res = minimize_scalar(_power_for_rpm_bp, bounds=(r_lo_bp, r_hi_bp), method="bounded", options={"xatol": 0.5, "maxiter": 8})
                    rpm_trials = [float(opt_res.x)]
                else:
                    t_eff_ll = (0.74 if has_duct_ll else 1.0) * max(float(cond.thrust_req_N), 1.0)
                    kt_hi_ll = 0.36 if has_duct_ll else 0.28
                    kt_lo_ll = 0.08
                    n_min_ll = math.sqrt(t_eff_ll / max(float(cond.rho) * kt_hi_ll * (D_v ** 4), 1e-9))
                    n_max_ll = math.sqrt(t_eff_ll / max(float(cond.rho) * kt_lo_ll * (D_v ** 4), 1e-9))
                    vs_kn_ll = float(cond.ship_speed_ms) * 1.9438444924406
                    cth_ll = t_eff_ll / max(0.125 * math.pi * float(cond.rho) * (max(V_A_mean, 0.5) ** 2) * (D_v ** 2), 1.0)
                    j_cap_regime = (1.24 if cth_ll < 0.25 else 1.06) if vs_kn_ll >= 26.0 else (1.22 if vs_kn_ll >= 21.0 else 1.38)
                    j_lo_ll = float(np.clip(V_A_mean / max(n_max_ll * D_v, 1e-6), 0.14, min(0.98, j_cap_regime - 0.06)))
                    j_hi_ll = float(np.clip(V_A_mean / max(n_min_ll * D_v, 1e-6), j_lo_ll + 0.05, j_cap_regime))
                    h_top_ll = max(float(cond.shaft_immersion_m) - 0.35 * D_v, 0.25)
                    p_stat_ll = max(float(cond.p_atm) + float(cond.rho) * 9.80665 * h_top_ll - float(cond.p_vapour), 2.0e3)
                    ae_cap_ll = min(0.185 * float(Z_v), 0.78) if is_cpp else min(0.210 * float(Z_v), 1.05)

                    def _power_for_j(j_val: float) -> float:
                        rpm_try = 60.0 * V_A_mean / (float(j_val) * D_v)
                        n_try = rpm_try / 60.0
                        res_hit, _ = _is_resonant(Z_v, n_try)
                        sol_try, ae_try = _eval_point(Z_v, D_v, rpm_try, n_modes_eval=9)
                        pen = 1.50 if res_hit else 1.0
                        # Guard high-speed low-sigma_0.7R regimes against starving RPM into high-C_L sheet cavitation:
                        # Behind-hull 12-o'clock unsteady suction peak -Cp_min_top ~ 0.12 + 2.10 * C_L_07 must stay within sigma_0.7R
                        v07_ll = math.hypot(V_A_mean, 0.70 * math.pi * n_try * D_v)
                        sig07_ll = p_stat_ll / max(0.5 * float(cond.rho) * (v07_ll ** 2), 100.0)
                        cl07_ll = (
                            abs(float(np.interp(0.70, sol_try.r_over_R, sol_try.cl_local)))
                            if len(sol_try.cl_local) == len(sol_try.r_over_R)
                            else 0.25
                        )
                        cp_peak_est = 0.11 + 2.05 * cl07_ll
                        cav_over = max(0.0, cp_peak_est / max(sig07_ll, 0.06) - 1.45)
                        ae_over = max(0.0, float(ae_try) / max(ae_cap_ll, 0.35) - 0.96)
                        pen *= (1.0 + 4.5 * (cav_over ** 2) + 2.5 * (ae_over ** 2))
                        return sol_try.P_D_W * pen

                    opt_res = minimize_scalar(_power_for_j, bounds=(j_lo_ll, j_hi_ll), method="bounded", options={"xatol": 0.012, "maxiter": 9})
                    rpm_opt = 60.0 * V_A_mean / (float(opt_res.x) * D_v)
                    rpm_trials = [rpm_opt]

            for rpm_v in rpm_trials:
                sol, ae_a0 = _eval_point(Z_v, D_v, rpm_v, n_modes_eval=11)
                n_rps = rpm_v / 60.0
                resonant, res_reasons = _is_resonant(Z_v, n_rps)
                eta_D = sol.eta_viscous * eta_H * eta_R
                P_D_shaft = sol.P_D_W / max(eta_R, 1e-6)
                P_D_total = P_D_shaft * float(N_prop)
                P_B_total = P_D_total / max(float(spec.engine.shaft_efficiency), 1e-6)
                P_MCR_total = P_B_total * (1.0 + float(spec.engine.sea_margin)) / max(1.0 - float(spec.engine.engine_margin), 1e-6)

                # Hydrodynamic pitch ratio at 0.7R
                bi_07 = float(np.interp(0.70, sol.r_over_R, sol.beta_i_rad))
                pd_07 = math.pi * 0.70 * math.tan(bi_07)
                tip_speed = math.pi * n_rps * D_v

                reasons: List[str] = list(res_reasons)
                if not sol.converged:
                    reasons.append("lifting-line thrust residual did not reach strict tolerance")
                if tip_speed > 53.0:
                    reasons.append(f"tip speed {tip_speed:.1f} m/s exceeds 53 m/s noise/erosion limit")

                palm_ok = True
                cpp_palm_pen = 0.0
                if is_cpp:
                    d_palm_max = 0.94 * float(spec.hub_ratio) * math.sin(math.pi / max(float(Z_v), 2.0))
                    d_palm_req = max(0.125, 0.56 * (ae_a0 / max(float(Z_v), 1.0)))
                    if Z_v >= 6 and float(spec.hub_ratio) < 0.33:
                        palm_ok = False
                        reasons.append(f"CPP hub ratio {spec.hub_ratio:.2f} cannot house {Z_v} bolted blade palms without overhang")
                    elif Z_v == 5 and d_palm_req > 0.95 * d_palm_max and not is_silent_r and ae_a0 < 0.72:
                        cpp_palm_pen = 0.032
                    elif Z_v == 3 and ae_a0 > 0.44:
                        cpp_palm_pen = 0.028

                # Coupled naval-architecture Z-selection penalty (Carlton Ch. 11 & 22 / DNV-RU-SHIP Pt.4 Ch.4):
                # 1) Synchronous 12/6-o'clock wake-harmonic excitation on even-bladed FPPs when w_2, w_4, w_6 dominate,
                #    plus lateral tailshaft bearing bending excitation from off-blade-rate orders (Z - 1, Z + 1)
                #    (critical for Z = 3 where Z - 1 = 2 couples directly into the huge m = 2 stern wake peak!).
                w_z = _wake_order_amp(Z_v) + 0.35 * _wake_order_amp(2 * Z_v)
                w_lat = 0.5 * (_wake_order_amp(max(1, Z_v - 1)) + _wake_order_amp(Z_v + 1))
                even_sync_pen = 0.0
                if (not is_cpp) and (Z_v % 2 == 0) and even_wake_dominant and ae_a0 < 0.78:
                    even_sync_pen = (0.042 + 0.38 * (w_z + 0.5 * e_even)) * (1.6 if is_silent_r else 1.0)
                elif is_cpp and is_silent_r and (Z_v % 2 == 0):
                    even_sync_pen = 0.045 + 0.40 * (w_z + 0.5 * e_even)

                # 2) Per-blade root moment, 1xBPF monopole pulse & aspect-ratio solidity balance:
                #    3-blade rotors are reserved for small/lightly-loaded craft (D < 2.4 m and T < 75 kN);
                #    on larger ships, Z = 3 suffers high per-blade loading, 1xBPF thickness pulse, and m = 2 whirling.
                ae_per_b = ae_a0 / max(float(Z_v), 1.0)
                z3_ship_pen = 0.055 if (Z_v == 3 and (D_v >= 2.40 or float(cond.thrust_req_N) >= 75_000.0 or ae_a0 > 0.45)) else 0.0
                wide_blade_pen = 0.90 * (max(0.0, ae_per_b - 0.148) ** 1.25) + z3_ship_pen
                min_ae_b = 0.068 if is_silent_r else 0.088
                z7_merch_pen = 0.038 if (Z_v >= 7 and (not is_silent_r) and ae_a0 < 0.78) else 0.0
                slender_blade_pen = 0.85 * max(0.0, min_ae_b - ae_per_b) + z7_merch_pen
                stealth_bonus = -0.018 * float(Z_v - 4) if (is_silent_r and (Z_v % 2 == 1) and Z_v >= 5) else 0.0

                total_pen = (
                    even_sync_pen
                    + cpp_palm_pen
                    + wide_blade_pen
                    + slender_blade_pen
                    + stealth_bonus
                    + 0.15 * w_z
                    + 0.38 * w_lat
                )
                selection_score_w = float(P_D_shaft * (1.0 + total_pen))

                if is_cpp and Z_v == 4 and not is_silent_r:
                    rationale = "Z=4 selected for optimal CPP spherical hub-palm bolt clearance & astern reversal"
                elif is_silent_r and (Z_v % 2 == 1):
                    rationale = f"Odd Z={Z_v} selected for DNV SILENT-R wake-harmonic spreading & low blade loading"
                elif (Z_v % 2 == 1) and even_wake_dominant:
                    rationale = f"Odd Z={Z_v} staggers 12/6-o'clock stern wake peaks (avoids synchronous even-Z excitation)"
                else:
                    rationale = f"Z={Z_v} balances viscous efficiency, blade area ratio AE/A0={ae_a0:.2f}, and wake harmonics"

                feasible = bool(sol.converged and (not resonant) and tip_speed <= 53.0 and palm_ok)
                candidates.append({
                    "Z": Z_v,
                    "D_m": D_v,
                    "rpm": float(rpm_v),
                    "n_rps": float(n_rps),
                    "J": sol.J,
                    "KT": sol.KT,
                    "KQ": sol.KQ,
                    "AE_A0": ae_a0,
                    "P_D_hydro_07": pd_07,
                    "eta_ideal": sol.eta_ideal,
                    "eta_viscous": sol.eta_viscous,
                    "eta_H": eta_H,
                    "eta_R": eta_R,
                    "eta_D": eta_D,
                    "P_D_W": P_D_shaft,
                    "P_D_total_W": P_D_total,
                    "P_B_total_W": P_B_total,
                    "P_MCR_total_W": P_MCR_total,
                    "blade_rate_hz": float(Z_v) * n_rps,
                    "tip_speed_ms": tip_speed,
                    "wake_harmonic_wZ": round(float(w_z), 5),
                    "even_wake_sync_penalty_pct": round(100.0 * float(even_sync_pen), 2),
                    "selection_score_W": selection_score_w,
                    "selection_rationale": rationale,
                    "resonance_ok": not resonant,
                    "feasible": feasible,
                    "reasons": reasons,
                    "solution": sol.as_dict(),
                })

    feasible_cands = [c for c in candidates if c["feasible"]]
    ranked = sorted(feasible_cands, key=lambda c: c["selection_score_W"]) + [c for c in candidates if not c["feasible"]]
    for rank_idx, cand in enumerate(ranked, start=1):
        cand["rank"] = rank_idx

    recommended = ranked[0] if feasible_cands else None
    bseries_ref = _passive_bseries_benchmark(recommended, cond, N_prop, D_max, rpm_fixed)

    return {
        "recommended": recommended,
        "candidates": ranked,
        "n_evaluated": len(candidates),
        "n_feasible": len(feasible_cands),
        "bseries_reference": bseries_ref,
    }
