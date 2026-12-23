"""
vlm.py — 3D Vortex-Lattice Inverse Camber/Pitch Aligner (Greeley & Kerwin 1982) + Morgan-Silovic-Denny Cross-Check.

Implements:
1. **Greeley & Kerwin (1982) 3D Lifting-Surface Inverse Alignment** (``align_3d_camber_and_pitch``):
   Discretizes the 3D mean camber surface of all ``Z`` blades into ``N_r x N_c`` cosine-spaced bound/chordwise
   vortex rings + chordwise thickness line-source filaments (``Q = V_R * (dt/ds) * ds``) + two-zone helical
   trailing vortex wake (transition wake contracting/aligning over 0.5 turns + ultimate helical wake over 4.0 turns).
   Evaluates total 3D induced velocity at collocation points and integrates the kinematic flow-tangency slope
   ``dy_c/ds = V_normal / V_chordwise`` along each radial strip to determine the 3D-corrected pitch angle
   ``phi_3d(r)`` and 3D camber ratio ``(f/c)_3d(r)`` in 2-3 fast relaxation passes.
2. **Morgan, Silovic & Denny (1968)** analytical 3D lifting-surface correction factors ``(k_c, k_alpha, k_t)``
   (``morgan_silovic_corrections``) as an independent verification cross-check.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .frames import blade_angles, cylindrical_to_cfd, hand_sign, section_to_3d_cylindrical
from .spec import BladeGeometry, OperatingCondition, RadialStation
from .wake_scaling import WakeField3D


def chordwise_rooftop_load(xi: np.ndarray, a: float = 0.8) -> np.ndarray:
    """Normalized NACA ``a``-rooftop chordwise circulation density ``g(xi)`` satisfying ``int_0^1 g(xi) d_xi = 1``."""
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    aa = float(np.clip(a, 0.05, 0.999))
    height = 2.0 / (1.0 + aa)
    return np.where(x <= aa, height, height * (1.0 - x) / max(1.0 - aa, 1e-9))


def chordwise_rooftop_cdf(xi: np.ndarray, a: float = 0.8) -> np.ndarray:
    """Exact cumulative integral ``G(xi) = int_0^xi g(u) du`` so ``G(0) = 0, G(1) = 1``."""
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    aa = float(np.clip(a, 0.05, 0.999))
    height = 2.0 / (1.0 + aa)
    left = height * x
    dx = np.maximum(x - aa, 0.0)
    right = height * aa + height * (dx - 0.5 * (dx ** 2) / max(1.0 - aa, 1e-9))
    return np.where(x <= aa, left, right)


def morgan_silovic_corrections(
    r_over_R: np.ndarray | Sequence[float],
    *,
    pitch_07_over_D: float,
    expanded_area_ratio: float,
    Z: int,
    skew_tip_deg: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Morgan, Silovic & Denny (1968, SNAME Trans. Vol. 76) / Carlton Ch. 15 3D lifting-surface correction factors.

    Returns ``{"r_over_R": xr, "k_c": k_c, "k_alpha": k_alpha, "k_t": k_t}`` where:
    - ``k_c(r) >= 1.0`` multiplies 2D camber ``(f/c)_2D`` to compensate 3D finite-aspect-ratio streamline curvature;
    - ``k_alpha(r)`` multiplies 2D ideal angle of attack ``alpha_i,2D`` (including skew-induced pitch shift);
    - ``k_t(r)`` gives thickness-induced pitch angle shift ``Delta_alpha_t [rad] = k_t(r) * (t_max(r) / D)``.
    """
    xr = np.clip(np.asarray(r_over_R, dtype=float).ravel(), 0.15, 0.995)
    ae = float(np.clip(expanded_area_ratio, 0.30, 1.25))
    pd = float(np.clip(pitch_07_over_D, 0.50, 2.00))
    z_f = float(max(int(Z), 2))
    sk_rad = math.radians(float(skew_tip_deg))

    # Local blade chord-to-spacing solidity parameter ~ (2*ae) / (Z * r/R) -> aspect-ratio loss grows with ae and toward tip
    ar_inv = ae * (4.0 / z_f) ** 0.35 * (0.75 + 0.35 * pd)
    tip_rise = 1.0 / np.sqrt(np.maximum(1.0 - xr ** 2, 0.035))
    root_rise = 0.16 * np.exp(-6.5 * (xr - 0.20))
    k_c = 1.0 + ar_inv * (0.24 + 0.165 * (tip_rise - 1.0) + root_rise) + 0.08 * (sk_rad ** 2) * (xr ** 2)

    # Ideal angle correction k_alpha (Morgan et al. Tables: ~1.05 - 1.45, plus aft-skew induced downwash at tip / upwash at root)
    skew_grad = sk_rad * (2.2 * (xr - 0.52))
    k_alpha = 1.0 + ar_inv * (0.20 + 0.14 * (tip_rise - 1.0)) + 0.42 * skew_grad

    # Thickness cascade blockage correction k_t(r): highest near root where Z blades converge around hub
    solidity_hub = (z_f / 4.0) * (ae / 0.65) * (0.8 + 0.3 * pd)
    k_t = solidity_hub * (0.42 * np.exp(-3.2 * (xr - 0.20)) + 0.08 * (1.0 - 0.5 * xr))

    return {
        "r_over_R": xr,
        "k_c": np.maximum(k_c, 1.0),
        "k_alpha": k_alpha,
        "k_t": np.maximum(k_t, 0.0),
    }


def _biot_savart_segments(
    pts_eval: np.ndarray,
    seg_p1: np.ndarray,
    seg_p2: np.ndarray,
    seg_gamma: np.ndarray,
    core_radius: float,
) -> np.ndarray:
    """Vectorized 3D Biot-Savart velocity induced at ``pts_eval (M, 3)`` by straight vortex segments ``p1 -> p2 (S, 3)``."""
    r1 = pts_eval[:, None, :] - seg_p1[None, :, :]          # (M, S, 3)
    r2 = pts_eval[:, None, :] - seg_p2[None, :, :]          # (M, S, 3)
    r0 = seg_p2[None, :, :] - seg_p1[None, :, :]            # (1, S, 3)
    cr = np.cross(r1, r2)                                   # (M, S, 3)
    cr_sq = np.einsum("ijk,ijk->ij", cr, cr)
    n1 = np.sqrt(np.einsum("ijk,ijk->ij", r1, r1) + core_radius ** 2)
    n2 = np.sqrt(np.einsum("ijk,ijk->ij", r2, r2) + core_radius ** 2)
    l0_sq = np.einsum("ijk,ijk->ij", r0, r0)
    dot_term = np.einsum("ijk,ijk->ij", r0, r1 / n1[..., None] - r2 / n2[..., None])
    denom = 4.0 * math.pi * (cr_sq + (core_radius ** 2) * np.maximum(l0_sq, 1e-18))
    coef = (seg_gamma[None, :] * dot_term) / np.maximum(denom, 1e-24)
    return np.einsum("ij,ijk->ik", coef, cr)


def _line_source_segments(
    pts_eval: np.ndarray,
    seg_p1: np.ndarray,
    seg_p2: np.ndarray,
    seg_q: np.ndarray,
    core_radius: float,
) -> np.ndarray:
    """Vectorized 3D velocity induced at ``pts_eval (M, 3)`` by line source segments of density ``q [m^2/s]``."""
    L_vec = seg_p2 - seg_p1                                 # (S, 3)
    L_len = np.maximum(np.linalg.norm(L_vec, axis=-1), 1e-12)
    L_hat = L_vec / L_len[:, None]                          # (S, 3)

    r1 = pts_eval[:, None, :] - seg_p1[None, :, :]          # (M, S, 3)
    r2 = pts_eval[:, None, :] - seg_p2[None, :, :]          # (M, S, 3)
    u1 = np.einsum("msd,sd->ms", r1, L_hat)                 # (M, S)
    u2 = u1 - L_len[None, :]                                # (M, S)
    d_perp = r1 - u1[..., None] * L_hat[None, :, :]         # (M, S, 3)
    d_perp_sq = np.einsum("msd,msd->ms", d_perp, d_perp) + core_radius ** 2

    n1 = np.sqrt(np.einsum("msd,msd->ms", r1, r1) + core_radius ** 2)
    n2 = np.sqrt(np.einsum("msd,msd->ms", r2, r2) + core_radius ** 2)

    c_par = (seg_q[None, :] / (4.0 * math.pi)) * (1.0 / n2 - 1.0 / n1)
    c_perp = (seg_q[None, :] / (4.0 * math.pi)) * (u1 / n1 - u2 / n2) / d_perp_sq
    return np.einsum("ms,sd->md", c_par, L_hat) + np.einsum("ms,msd->md", c_perp, d_perp)


def _rotate_segments_z_blades(
    p1_key: np.ndarray,
    p2_key: np.ndarray,
    strength_key: np.ndarray,
    Z: int,
    hand: str,
    disk_center: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replicate key-blade 3D segments around the shaft axis across all ``Z`` blades."""
    xp, yp, zp = float(disk_center[0]), float(disk_center[1]), float(disk_center[2])
    thetas = blade_angles(Z, hand=hand, theta0=0.0)
    p1_all, p2_all = [], []
    for th in thetas:
        # Polar angle theta measured from +z toward +y: rotating by +th maps (y', z') -> (y' cos + z' sin, -y' sin + z' cos)
        ct, st = math.cos(float(th)), math.sin(float(th))
        for arr, dest in ((p1_key, p1_all), (p2_key, p2_all)):
            dy = arr[:, 1] - yp
            dz = arr[:, 2] - zp
            dest.append(np.column_stack([arr[:, 0], yp + dy * ct + dz * st, zp - dy * st + dz * ct]))
    return np.vstack(p1_all), np.vstack(p2_all), np.tile(strength_key, int(Z))


def _default_target_circulation(
    geom: BladeGeometry,
    cond: OperatingCondition,
    r_grid: np.ndarray,
    wa_bar: np.ndarray,
    wt_bar: np.ndarray,
) -> np.ndarray:
    """Derive target radial circulation Gamma(r) [m^2/s] when none is stored on ``geom.stations``."""
    st_gamma = np.array([s.gamma_m2s for s in geom.stations], dtype=float)
    st_r = np.array([s.r_m for s in geom.stations], dtype=float)
    if np.max(np.abs(st_gamma)) > 1e-6:
        return np.interp(r_grid, st_r, st_gamma)

    rpm = float(cond.shaft_rpm or 120.0)
    omega = 2.0 * math.pi * rpm / 60.0
    vs = float(cond.ship_speed_ms)
    ua = vs * (1.0 - wa_bar)
    ut = omega * r_grid - vs * wt_bar
    vr = np.hypot(ua, ut)

    # Smooth Betz-like circulation scaled to match required thrust T = rho * Z * int Gamma(r) * ut(r) dr
    xr = r_grid / geom.R_m
    u_span = np.clip((xr - geom.hub_ratio) / max(1.0 - geom.hub_ratio, 1e-6), 0.0, 1.0)
    shape = np.sqrt(np.maximum(u_span, 0.0)) * ((1.0 - u_span) ** 0.65)
    t_per_prop = float(cond.thrust_req_N)
    denom = float(cond.rho) * float(geom.Z) * float(np.trapezoid(shape * ut, r_grid))
    if abs(denom) > 1e-9 and t_per_prop > 0:
        return shape * (t_per_prop / denom)
    # Fallback from geometric Cl_design: Gamma = 0.5 * V_R * c * Cl
    c_grid = np.interp(r_grid, st_r, [s.chord_m for s in geom.stations])
    cl_grid = np.interp(r_grid, st_r, [s.cl_design for s in geom.stations])
    return 0.5 * vr * c_grid * cl_grid


def align_3d_camber_and_pitch(
    geom: BladeGeometry,
    cond: OperatingCondition,
    *,
    gamma_target_m2s: Optional[np.ndarray] = None,
    wake: Optional[WakeField3D] = None,
    n_rad: int = 14,
    n_chord: int = 12,
    a_load: float = 0.8,
    n_iter: int = 3,
    relaxation: float = 0.65,
) -> Tuple[BladeGeometry, Dict[str, Any]]:
    """Greeley & Kerwin (1982) 3D Vortex-Lattice + Thickness-Source Inverse Camber & Pitch Alignment.

    Returns ``(aligned_geom, vlm_report)`` where ``aligned_geom`` has updated 3D-aligned ``phi_rad``,
    ``pitch_m``, ``pitch_over_D``, ``f_over_c``, ``camber_max_m``, ``y_camber``, ``y_upper``, ``y_lower``.
    """
    out = copy.deepcopy(geom)
    R = out.R_m
    D = out.D_m
    eps = hand_sign(out.hand)
    rpm = float(cond.shaft_rpm or 120.0)
    omega = 2.0 * math.pi * rpm / 60.0
    vs = float(cond.ship_speed_ms)

    # Radial vortex-ring boundaries (n_rad + 1) and strip centers (n_rad)
    u_r = np.linspace(0.0, 1.0, int(n_rad) + 1)
    xr_edges = out.hub_ratio + (0.996 - out.hub_ratio) * (0.5 * (1.0 - np.cos(math.pi * u_r)))
    xr_strips = 0.5 * (xr_edges[:-1] + xr_edges[1:])
    r_edges = xr_edges * R
    r_strips = xr_strips * R

    if wake is not None:
        wa_s, wt_s, _ = wake.circumferential_mean()
        wa_bar = np.interp(xr_strips, wake.r_over_R, wa_s)
        wt_bar = np.interp(xr_strips, wake.r_over_R, wt_s)
    else:
        wa_bar = np.full_like(xr_strips, float(cond.wake_fraction_eff))
        wt_bar = np.zeros_like(xr_strips)

    ua_in = vs * (1.0 - wa_bar)
    ut_in = omega * r_strips - vs * wt_bar
    vr_in = np.hypot(ua_in, ut_in)
    beta_in = np.arctan2(ua_in, np.maximum(ut_in, 1e-6))

    st_xr = np.array([s.r_over_R for s in out.stations], dtype=float)
    c_strips = np.interp(xr_strips, st_xr, [s.chord_m for s in out.stations])
    t_strips = np.interp(xr_strips, st_xr, [s.t_max_m for s in out.stations])
    skew_strips = np.interp(xr_strips, st_xr, [s.skew_rad for s in out.stations])
    rake_strips = np.interp(xr_strips, st_xr, [s.rake_gen_m for s in out.stations])

    if gamma_target_m2s is not None:
        g_in = np.asarray(gamma_target_m2s, dtype=float).ravel()
        if len(g_in) == len(out.stations):
            gamma_strips = np.interp(xr_strips, st_xr, g_in)
        elif len(g_in) == len(xr_strips):
            gamma_strips = g_in.copy()
        else:
            gamma_strips = np.interp(xr_strips, np.linspace(xr_strips[0], xr_strips[-1], len(g_in)), g_in)
    else:
        gamma_strips = _default_target_circulation(out, cond, r_strips, wa_bar, wt_bar)

    # Chordwise cosine grid: bound vortices at quarter-panel, collocation points at three-quarter-panel
    j_edges = np.linspace(0.0, 1.0, int(n_chord) + 1)
    xi_edges = 0.5 * (1.0 - np.cos(math.pi * j_edges))
    dxi = np.diff(xi_edges)
    xi_bound = xi_edges[:-1] + 0.25 * dxi
    xi_colloc = xi_edges[:-1] + 0.75 * dxi

    # Exact integrated chordwise circulation weights dG_j = int_{xi_j}^{xi_{j+1}} g(xi) dxi
    cdf_edges = chordwise_rooftop_cdf(xi_edges, a=a_load)
    dg_weights = np.diff(cdf_edges)                         # (n_chord,) sums to 1.0
    cum_weights = np.cumsum(dg_weights)                     # ring cumulative circulation fraction

    # Thickness slope d(t)/d(xi) along chord from station thickness profile
    xi_st0 = out.stations[0].xi
    t_norm = out.stations[0].y_thick * 2.0 / max(out.stations[0].t_max_m, 1e-9)
    t_edges = np.interp(xi_edges, xi_st0, t_norm)
    dt_panel = np.diff(t_edges)                             # dt_j / t_max across panel j

    phi_strips = np.interp(xr_strips, st_xr, [s.phi_rad for s in out.stations])
    fc_2d_initial = np.interp(xr_strips, st_xr, [s.f_over_c for s in out.stations])
    phi_initial = phi_strips.copy()
    yc_norm_grid = np.outer(fc_2d_initial, np.interp(xi_bound, xi_st0, out.stations[0].y_camber / max(out.stations[0].camber_max_m, 1e-9)))
    yc_colloc_grid = np.outer(fc_2d_initial, np.interp(xi_colloc, xi_st0, out.stations[0].y_camber / max(out.stations[0].camber_max_m, 1e-9)))

    # Momentum thrust estimate for ultimate wake pitch & Greeley-Kerwin wake contraction (non-singular down to V_S = 0!)
    thrust_est = float(cond.rho) * float(out.Z) * float(np.trapezoid(gamma_strips * ut_in, r_strips))
    ann_area = max(math.pi * (R ** 2 - out.r_hub_m ** 2), 1.0e-6)
    ua_mean = max(float(np.mean(ua_in)), 0.0)
    cth_est = 1.5 if ua_mean < 0.05 else max(0.0, 2.0 * thrust_est / max(float(cond.rho) * ann_area * (ua_mean ** 2), 1e-6))
    ua_slip = 0.5 * (math.sqrt(ua_mean * ua_mean + max(0.0, 2.0 * thrust_est / (float(cond.rho) * ann_area))) - ua_mean)
    ua_slip = max(ua_slip, 0.02 * omega * R)
    beta_ult_edges = np.interp(
        xr_edges, xr_strips,
        np.arctan2(ua_in + 1.4 * ua_slip, np.maximum(ut_in, 1e-6)),
    )

    core_r = max(0.30 * float(np.mean(c_strips)) / float(n_chord), 0.003 * D)
    history = []

    for it in range(max(int(n_iter), 1)):
        # 1. Build 3D vortex-ring corner lattice (n_rad + 1, n_chord + 1, 3) on current mean camber surface
        c_edges = np.interp(xr_edges, xr_strips, c_strips)
        phi_edges = np.interp(xr_edges, xr_strips, phi_strips)
        sk_edges = np.interp(xr_edges, xr_strips, skew_strips)
        rk_edges = np.interp(xr_edges, xr_strips, rake_strips)

        # Bound nodes along xi_bound plus trailing edge at xi = 1.0 -> shape (n_rad + 1, n_chord + 1, 3)
        xi_ring = np.r_[xi_bound, 1.0]
        yc_ring_strips = np.column_stack([yc_norm_grid, np.zeros(n_rad)]) * c_strips[:, None]
        lattice = np.zeros((n_rad + 1, n_chord + 1, 3), dtype=float)
        for ir in range(n_rad + 1):
            yc_edge = yc_ring_strips[min(ir, n_rad - 1)] if ir in (0, n_rad) else 0.5 * (yc_ring_strips[ir - 1] + yc_ring_strips[ir])
            s_c = (xi_ring - 0.5) * c_edges[ir]
            lattice[ir] = section_to_3d_cylindrical(
                s_c, yc_edge, r=r_edges[ir], phi_rad=phi_edges[ir], skew_rad=sk_edges[ir],
                rake_gen_m=rk_edges[ir], hand=out.hand, theta_blade_rad=0.0, disk_center=out.disk_center_cfd_m,
            )

        # Collocation points (n_rad, n_chord, 3) and local cylindrical helix basis (e_s, e_n)
        colloc = np.zeros((n_rad, n_chord, 3), dtype=float)
        e_s_arr = np.zeros((n_rad, n_chord, 3), dtype=float)
        e_n_arr = np.zeros((n_rad, n_chord, 3), dtype=float)
        v_inflow_arr = np.zeros((n_rad, n_chord, 3), dtype=float)
        for i in range(n_rad):
            s_col = (xi_colloc - 0.5) * c_strips[i]
            y_col = yc_colloc_grid[i] * c_strips[i]
            pts_c = section_to_3d_cylindrical(
                s_col, y_col, r=r_strips[i], phi_rad=phi_strips[i], skew_rad=skew_strips[i],
                rake_gen_m=rake_strips[i], hand=out.hand, theta_blade_rad=0.0, disk_center=out.disk_center_cfd_m,
            )
            colloc[i] = pts_c
            # Reference inflow pitch helix at beta_in[i]: tangent e_s from LE -> TE, normal e_n toward suction back (+y_sec)
            dy = pts_c[:, 1] - out.disk_center_cfd_m[1]
            dz = pts_c[:, 2] - out.disk_center_cfd_m[2]
            th_c = np.arctan2(dy, dz)
            e_theta_cw = np.column_stack([np.zeros(n_chord), np.cos(th_c), -np.sin(th_c)])
            sb, cb = math.sin(beta_in[i]), math.cos(beta_in[i])
            # Recall frames.py: +s moves +x*sin(b) - eps*e_theta_cw*cos(b); +y_sec moves -x*cos(b) - eps*e_theta_cw*sin(b)
            e_s_arr[i] = np.column_stack([np.full(n_chord, sb), -eps * cb * e_theta_cw[:, 1], -eps * cb * e_theta_cw[:, 2]])
            e_n_arr[i] = np.column_stack([np.full(n_chord, -cb), -eps * sb * e_theta_cw[:, 1], -eps * sb * e_theta_cw[:, 2]])
            v_inflow_arr[i] = np.column_stack([
                np.full(n_chord, ua_in[i]),
                -eps * ut_in[i] * e_theta_cw[:, 1],
                -eps * ut_in[i] * e_theta_cw[:, 2],
            ])

        # 2. Assemble bound + chordwise vortex ring segments on key blade
        # Ring (i, j) has circulation G_ring[i, j] = gamma_strips[i] * cum_weights[j] oriented around -e_n (so bound LE edge i->i+1 has +dGamma)
        G_ring = gamma_strips[:, None] * cum_weights[None, :]  # (n_rad, n_chord)
        seg_p1_list, seg_p2_list, seg_gam_list = [], [], []

        # Spanwise bound segments at j = 0 .. n_chord-1 from lattice[i, j] -> lattice[i+1, j]
        dG_bound = np.empty_like(G_ring)
        dG_bound[:, 0] = G_ring[:, 0]
        dG_bound[:, 1:] = G_ring[:, 1:] - G_ring[:, :-1]
        seg_p1_list.append(lattice[:-1, :-1].reshape(-1, 3))
        seg_p2_list.append(lattice[1:, :-1].reshape(-1, 3))
        seg_gam_list.append(dG_bound.ravel())

        # Chordwise shed segments on blade along radial edges ir = 0 .. n_rad from lattice[ir, j] -> lattice[ir, j+1]
        G_pad = np.vstack([np.zeros((1, n_chord)), G_ring, np.zeros((1, n_chord))])  # (n_rad + 2, n_chord)
        # Segment lattice[ir, j] -> lattice[ir, j+1] carries G_ring[ir - 1, j] - G_ring[ir, j] (right-hand rule continuity!)
        dG_chord = G_pad[:-1, :] - G_pad[1:, :]              # (n_rad + 1, n_chord)
        seg_p1_list.append(lattice[:, :-1].reshape(-1, 3))
        seg_p2_list.append(lattice[:, 1:].reshape(-1, 3))
        seg_gam_list.append(dG_chord.ravel())

        # 3. Helical trailing vortex wake from TE (lattice[:, -1]): 0.5-turn transition + 4.0-turn ultimate wake
        dG_trail = np.r_[gamma_strips[0], np.diff(gamma_strips), -gamma_strips[-1]]  #Wait: check sign!
        # At ir = n_rad (tip), G_pad[n_rad, -1] - G_pad[n_rad+1, -1] = +gamma_strips[-1] going downstream!
        # At ir = 0 (root), 0 - gamma_strips[0] = -gamma_strips[0] going downstream!
        dG_trail = G_pad[:-1, -1] - G_pad[1:, -1]            # (n_rad + 1,) exact Kelvin conservation!

        th_trans = np.linspace(0.0, math.pi, 17)             # 0.5 turns (16 segments)
        th_ult = np.linspace(math.pi, 9.0 * math.pi, 49)[1:] # +4.0 turns (48 segments)
        th_wake = np.concatenate([th_trans, th_ult])         # (65,)
        n_w = len(th_wake)

        te_pts = lattice[:, -1, :]                           # (n_rad + 1, 3)
        xp, yp, zp = out.disk_center_cfd_m
        x_te = te_pts[:, 0] - xp
        r_te = np.hypot(te_pts[:, 1] - yp, te_pts[:, 2] - zp)
        th_te = np.arctan2(te_pts[:, 1] - yp, te_pts[:, 2] - zp)

        # Greeley-Kerwin transition contraction: outer streamlines contract slightly over first half-turn
        blend_w = 1.0 - np.exp(-th_wake / (0.35 * math.pi))  # (n_w,) 0 -> 1
        contr_factor = 1.0 - 0.06 * min(cth_est, 1.5) * ((xr_edges - out.hub_ratio) / max(1.0 - out.hub_ratio, 1e-6)) ** 1.5
        r_wake = r_te[:, None] * (1.0 - (1.0 - contr_factor[:, None]) * blend_w[None, :])
        tan_b_wake = (1.0 - blend_w[None, :]) * np.tan(phi_edges)[:, None] + blend_w[None, :] * np.tan(beta_ult_edges)[:, None]
        dth_w = np.diff(th_wake, prepend=0.0)[None, :]
        dx_w = r_wake * tan_b_wake * dth_w
        x_wake = x_te[:, None] + np.cumsum(dx_w, axis=1)
        # Wake trails opposite to blade rotation (-eps * th_wake)
        theta_wake_grid = th_te[:, None] - eps * th_wake[None, :]
        wake_pts = cylindrical_to_cfd(x_wake, r_wake, theta_wake_grid, disk_center=out.disk_center_cfd_m)  # (n_rad+1, n_w, 3)

        seg_p1_list.append(wake_pts[:, :-1, :].reshape(-1, 3))
        seg_p2_list.append(wake_pts[:, 1:, :].reshape(-1, 3))
        seg_gam_list.append(np.repeat(dG_trail, n_w - 1))

        p1_key = np.vstack(seg_p1_list)
        p2_key = np.vstack(seg_p2_list)
        gam_key = np.concatenate(seg_gam_list)
        p1_all, p2_all, gam_all = _rotate_segments_z_blades(p1_key, p2_key, gam_key, out.Z, out.hand, out.disk_center_cfd_m)

        # 4. Thickness line-source filaments Q_{i,j} = V_R,i * dt_{i,j} across all Z blades
        src_p1_key = lattice[:-1, :-1].reshape(-1, 3)
        src_p2_key = lattice[1:, :-1].reshape(-1, 3)
        q_key = (vr_in[:, None] * t_strips[:, None] * dt_panel[None, :]).ravel()
        sp1_all, sp2_all, sq_all = _rotate_segments_z_blades(src_p1_key, src_p2_key, q_key, out.Z, out.hand, out.disk_center_cfd_m)

        pts_eval = colloc.reshape(-1, 3)
        u_vort = _biot_savart_segments(pts_eval, p1_all, p2_all, gam_all, core_radius=core_r).reshape(n_rad, n_chord, 3)
        u_src = _line_source_segments(pts_eval, sp1_all, sp2_all, sq_all, core_radius=core_r).reshape(n_rad, n_chord, 3)

        # 5. Kinematic flow-tangency integration along each radial strip
        v_tot = v_inflow_arr + u_vort + u_src
        v_s = np.maximum(np.einsum("ijd,ijd->ij", v_tot, e_s_arr), 0.15 * vr_in[:, None])
        v_n = np.einsum("ijd,ijd->ij", v_tot, e_n_arr)
        slope = v_n / v_s                                    # dy_aligned / ds at xi_colloc

        # Integrate dy/dxi = c_i * slope(xi) over [0, 1] on xi_edges
        y_edges_over_c = np.zeros((n_rad, n_chord + 1), dtype=float)
        y_edges_over_c[:, 1:] = np.cumsum(slope * dxi[None, :], axis=1)
        y_te_over_c = y_edges_over_c[:, -1]

        # Secant tilt gives 3D pitch angle: -y_te/c > 0 means downwash requires higher pitch above beta_in!
        phi_target = np.clip(beta_in - np.arctan(y_te_over_c), math.radians(4.0), math.radians(78.0))
        camber_edges_over_c = y_edges_over_c - xi_edges[None, :] * y_te_over_c[:, None]
        fc_target = np.max(camber_edges_over_c, axis=1)

        rlx = float(relaxation) if it < int(n_iter) - 1 else 1.0
        max_dphi_deg = float(np.max(np.abs(np.degrees(phi_target - phi_strips))))
        phi_strips = (1.0 - rlx) * phi_strips + rlx * phi_target
        fc_strips = np.clip(fc_target, -0.02, 0.12)
        for i in range(n_rad):
            yc_norm_grid[i] = np.interp(xi_bound, xi_edges, camber_edges_over_c[i])
            yc_colloc_grid[i] = np.interp(xi_colloc, xi_edges, camber_edges_over_c[i])
        history.append({"iter": it + 1, "max_delta_phi_deg": max_dphi_deg, "mean_f_over_c_3d": float(np.mean(fc_strips))})

    # Map converged 3D pitch & camber back onto out.stations smoothly
    for st in out.stations:
        xr = st.r_over_R
        phi_new = float(np.interp(xr, xr_strips, phi_strips))
        fc_new = float(np.interp(xr, xr_strips, fc_strips))
        # Preserve smooth chordwise camber shape from VLM strip interpolation
        i_hi = int(np.clip(np.searchsorted(xr_strips, xr), 1, len(xr_strips) - 1))
        i_lo = i_hi - 1
        w = float(np.clip((xr - xr_strips[i_lo]) / max(xr_strips[i_hi] - xr_strips[i_lo], 1e-12), 0.0, 1.0))
        cam_ed = (1.0 - w) * camber_edges_over_c[i_lo] + w * camber_edges_over_c[i_hi]
        yc_new = np.interp(st.xi, xi_edges, cam_ed) * st.chord_m

        dyc_dxi = np.gradient(yc_new / max(st.chord_m, 1e-9), np.maximum(st.xi, 0.0))
        sin_th = dyc_dxi / np.sqrt(1.0 + dyc_dxi ** 2)
        cos_th = 1.0 / np.sqrt(1.0 + dyc_dxi ** 2)
        s_mid = (st.xi - 0.5) * st.chord_m

        st.phi_rad = phi_new
        st.pitch_m = 2.0 * math.pi * st.r_m * math.tan(phi_new)
        st.pitch_over_D = st.pitch_m / max(D, 1e-12)
        st.f_over_c = fc_new
        st.camber_max_m = fc_new * st.chord_m
        st.y_camber = yc_new
        st.s_upper = s_mid - st.y_thick * sin_th
        st.y_upper = yc_new + st.y_thick * cos_th
        st.s_lower = s_mid + st.y_thick * sin_th
        st.y_lower = yc_new - st.y_thick * cos_th
        st.gamma_m2s = float(np.interp(xr, xr_strips, gamma_strips))

    msd = morgan_silovic_corrections(
        xr_strips,
        pitch_07_over_D=out.pitch_07_over_D,
        expanded_area_ratio=out.expanded_area_ratio,
        Z=out.Z,
        skew_tip_deg=out.skew_tip_deg,
    )
    # 2D NACA a=0.8 reference camber: (f/c)_2D = 0.06790 * C_L, where C_L = 2 * Gamma / (V_R * c)
    cl_strips = 2.0 * gamma_strips / np.maximum(vr_in * c_strips, 1e-9)
    fc_2d_ref = 0.06790 * cl_strips
    kc_vlm = np.where(np.abs(fc_2d_ref) > 1e-4, fc_strips / np.where(np.abs(fc_2d_ref) > 1e-4, fc_2d_ref, 1.0), msd["k_c"])

    report = {
        "n_rad": int(n_rad),
        "n_chord": int(n_chord),
        "iterations": history,
        "r_over_R": xr_strips,
        "gamma_target_m2s": gamma_strips,
        "cl_strips": cl_strips,
        "phi_initial_deg": np.degrees(phi_initial),
        "phi_3d_deg": np.degrees(phi_strips),
        "pitch_over_D_3d": (2.0 * math.pi * r_strips * np.tan(phi_strips)) / D,
        "f_over_c_2d_ref": fc_2d_ref,
        "f_over_c_3d": fc_strips,
        "k_c_vlm": kc_vlm,
        "morgan_silovic": msd,
        "P_D_07_aligned": out.pitch_07_over_D,
    }
    return out, report
