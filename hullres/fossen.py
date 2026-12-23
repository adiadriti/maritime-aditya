"""
fossen.py — Thor I. Fossen Unified 6-DOF, 4-DOF, and 3-DOF Marine Craft Equations Parameter Extractor,
IMO MSC.137(76) RK4 Maneuverability Verifier, and Standalone Python Simulator Exporter.

Extracts all matrices, hydrodynamic derivatives, restoring coefficients, actuator allocations, and wave-load models for
Thor I. Fossen's vectorial marine craft equations of motion (*Handbook of Marine Craft Hydrodynamics and Motion Control*,
2nd Ed., Wiley, 2021; SNAME / NED body-fixed convention):

    (M_RB + M_A) * nu_dot + (C_RB(nu) + C_A(nu)) * nu + (D_L + D_NL(nu)) * nu + g(eta)
        = tau_prop(nu, n) + tau_rudder(nu, n, delta) + tau_wave(eta, t)

Coordinate Frame Transformation (Studio CFD -> Fossen SNAME / NED Body about midship waterline CO):
    Studio CFD frame : bow -> -x_cfd, starboard -> +y_cfd, upward -> +z_cfd (still water z = 0, midship x = 0)
    Fossen body frame: bow -> +x_b,   starboard -> +y_b,   downward -> +z_b (origin CO at midship, waterline, centerline)
    Proper orthogonal rotation: T = R_y(pi) = diag(-1, +1, -1), det(T) = +1.

Two-Tier Extraction Architecture:
    - Tier 1 (Analytical & Strip-Theory Baseline): Exact 3D mesh hydrostatics & GZ(phi), 41-station 2D Lewis conformal-mapping
      added mass & Ursell-Tasai radiation damping, Clarke/Kijima/Inoue slender-body sway-yaw derivatives, 41-station
      Hoerner 2D cross-flow drag strips, Ikeda roll damping, and coupled Propulsor + Rudder slipstream allocation.
    - Tier 2 (Steady-State CFD Calibration): Automatically ingests solved steady Multi-Speed Sweeps for surge
      (X_u, X_|u|u, X_uuu), steady Static-Drift (beta) runs for (Y'_v, Y'_vvv, N'_v, N'_vvv, K'_v), and steady
      Rotating-Arm MRF (r') runs for (Y'_r, Y'_|r|r, N'_r, N'_|r|r, K'_r).
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import lsq_linear
import yaml

from . import hydrostatics as hs_mod
from . import naval_arch as na
from . import propeller as prop_mod
from . import seakeeping as sk_mod
from .seakeeping import (
    SeakeepingSolverTier,
    WeaklyNonlinearFroudeKrylovHook,
    compute_cummins_retardation_kernel,
)
from . import stability as stab_mod
from . import studies as st_mod
from . import tank as tank_mod
from . import waves as waves_mod

# Proper orthogonal rotation mapping Studio CFD coordinates [-x bow, +y stbd, +z up]
# onto Fossen SNAME / NED body coordinates [+x bow, +y stbd, +z down] about CO = (0, 0, 0).
T_CFD_TO_FOSSEN: np.ndarray = np.diag([-1.0, 1.0, -1.0])


# --------------------------------------------------------------------------------------
# Vectorial Algebra & Skew-Symmetric Coriolis Operators (Fossen 2021 Ch. 2-3 & Ch. 6)
# --------------------------------------------------------------------------------------
def skew3(a: Sequence[float]) -> np.ndarray:
    """3x3 skew-symmetric cross-product matrix S(a) satisfying S(a) @ b = a x b and S(a)^T = -S(a)."""
    a1, a2, a3 = float(a[0]), float(a[1]), float(a[2])
    return np.array(
        [
            [0.0, -a3, a2],
            [a3, 0.0, -a1],
            [-a2, a1, 0.0],
        ],
        dtype=float,
    )


def cfd_vec_to_fossen(v_cfd: Sequence[float], attitude_3x3: Optional[np.ndarray] = None) -> np.ndarray:
    """Transform a 3-vector (position, velocity, force, or moment) from Studio CFD tank frame to Fossen body frame."""
    v = np.asarray(v_cfd, dtype=float).ravel()[:3]
    if attitude_3x3 is not None:
        R_att = np.asarray(attitude_3x3, dtype=float).reshape(3, 3)
        v = R_att.T @ v
    return T_CFD_TO_FOSSEN @ v


def m2c(M: np.ndarray, nu: Sequence[float]) -> np.ndarray:
    """Compute 6x6 skew-symmetric Coriolis-centripetal matrix C(nu) = -C(nu)^T from any symmetric 6x6 inertia matrix M
    (Fossen 2021, Theorem 3.2 & Eq. 6.43). Guarantees nu^T @ C(nu) @ nu == 0 for all nu in R^6.
    """
    Ms = 0.5 * (np.asarray(M, dtype=float).reshape(6, 6) + np.asarray(M, dtype=float).reshape(6, 6).T)
    v = np.asarray(nu, dtype=float).ravel()[:6]
    nu1, nu2 = v[:3], v[3:6]
    M11, M12 = Ms[:3, :3], Ms[:3, 3:6]
    M21, M22 = Ms[3:6, :3], Ms[3:6, 3:6]
    S1 = skew3(M11 @ nu1 + M12 @ nu2)
    S2 = skew3(M21 @ nu1 + M22 @ nu2)
    C = np.zeros((6, 6), dtype=float)
    C[:3, 3:6] = -S1
    C[3:6, :3] = -S1
    C[3:6, 3:6] = -S2
    return C


def reduce_matrix(M6: np.ndarray, idx: Sequence[int]) -> np.ndarray:
    """Extract submatrix for a DOF subset: 3-DOF horizontal [0,1,5] or 4-DOF [0,1,3,5]."""
    ix = np.asarray(idx, dtype=int)
    return np.asarray(M6, dtype=float)[np.ix_(ix, ix)].copy()


def ocean_current_kinematics(
    phi: float,
    theta: float,
    psi: float,
    nu: Sequence[float],
    v_c_ned: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute body-fixed irrotational ocean current ``nu_c`` [6], relative velocity ``nu_r = nu - nu_c`` [6],
    and body-frame kinematic current derivative ``nu_c_dot = [-S(omega) @ v_c_b, 0_3]`` [6] for a constant NED
    current ``v_c_ned = [u_c_n, v_c_n, w_c_n]`` (Fossen 2011, Ch. 8, Eq. 8.5-8.13).

    Using ``M_A @ nu_r_dot + C_A(nu_r) @ nu_r + D(nu_r) @ nu_r`` (i.e. adding ``+M_A @ nu_c_dot`` on the RHS of
    ``(M_RB + M_A) @ nu_dot``) guarantees exact Galilean invariance in uniform irrotational ocean currents and
    ensures the Munk moment uses relative velocity ``nu_r``.
    """
    cp, sp = math.cos(float(phi)), math.sin(float(phi))
    ct, st = math.cos(float(theta)), math.sin(float(theta))
    cs, ss = math.cos(float(psi)), math.sin(float(psi))
    R_nb = np.array(
        [
            [cs * ct, -ss * cp + cs * st * sp, ss * sp + cs * cp * st],
            [ss * ct, cs * cp + sp * st * ss, -cs * sp + st * ss * cp],
            [-st, ct * sp, ct * cp],
        ],
        dtype=float,
    )
    vc_n = np.zeros(3, dtype=float)
    vc_raw = np.asarray(v_c_ned, dtype=float).ravel()
    vc_n[: min(3, len(vc_raw))] = vc_raw[: min(3, len(vc_raw))]
    vc_b = R_nb.T @ vc_n

    nu_vec = np.asarray(nu, dtype=float).ravel()[:6]
    omega_b = nu_vec[3:6]
    nu_c = np.zeros(6, dtype=float)
    nu_c[:3] = vc_b
    nu_r = nu_vec - nu_c
    nu_c_dot = np.zeros(6, dtype=float)
    nu_c_dot[:3] = -(skew3(omega_b) @ vc_b)
    return nu_c, nu_r, nu_c_dot


def _enforce_strict_damping_passivity(D_L: np.ndarray, min_norm_eig: float = 0.08) -> np.ndarray:
    """Ensure ``nu_r^T @ D_L @ nu_r > 0`` for all non-zero ``nu_r in R^6`` while preserving all diagonal
    damping coefficients, sparsity pattern, and skew-symmetric circulation-lift terms ``0.5 * (D_L - D_L^T)``.
    """
    D = np.asarray(D_L, dtype=float).reshape(6, 6).copy()
    D_sym = 0.5 * (D + D.T)
    D_skew = 0.5 * (D - D.T)
    diag = np.maximum(np.diag(D_sym), 1e-9)
    np.fill_diagonal(D_sym, diag)
    inv_s = 1.0 / np.sqrt(diag)
    C_sym = (inv_s[:, None] * D_sym) * inv_s[None, :]
    np.fill_diagonal(C_sym, 1.0)
    min_eig = float(np.min(np.linalg.eigvalsh(C_sym)))
    if min_eig < float(min_norm_eig):
        alpha = (1.0 - float(min_norm_eig)) / max(1.0 - min_eig, 1e-9)
        alpha = float(np.clip(alpha, 0.0, 1.0))
        C_off = C_sym - np.eye(6, dtype=float)
        C_sym = np.eye(6, dtype=float) + alpha * C_off
    s_vec = np.sqrt(diag)
    D_sym_pos = (s_vec[:, None] * C_sym) * s_vec[None, :]
    return D_sym_pos + D_skew


# --------------------------------------------------------------------------------------
# 41-Station Hull Section Slicer & Exact 2D Lewis Conformal Mapping
# --------------------------------------------------------------------------------------
def _slice_submerged_stations(
    full_mesh: Any,
    z_wl: float,
    x_bow: float,
    x_stern: float,
    x_mid: float,
    n_stations: int = 41,
) -> List[Dict[str, float]]:
    """Slice ``full_mesh`` below ``z_wl`` at ``n_stations`` longitudinal positions and compute exact submerged
    sectional breadth B(x), draught T(x), area A(x), fullness sigma_s(x), Lewis coefficients (a1, a3), and Hoerner CD_2D.
    """
    V = np.asarray(full_mesh.vertices[full_mesh.faces], dtype=np.float64)
    B = np.roll(V, -1, axis=1)
    xmin_f = V[:, :, 0].min(axis=1)
    xmax_f = V[:, :, 0].max(axis=1)
    zmin_f = V[:, :, 2].min(axis=1)
    wet_mask = zmin_f < float(z_wl)

    lwl = max(float(x_stern) - float(x_bow), 1e-6)
    xs_cfd = np.linspace(float(x_bow), float(x_stern), int(n_stations))
    eps_x = 1e-5 * lwl
    xs_eval = xs_cfd.copy()
    if n_stations >= 2:
        xs_eval[0] += eps_x
        xs_eval[-1] -= eps_x
    xs_eval = xs_eval + 1.3719283e-11 * lwl

    stations: List[Dict[str, float]] = []
    z = float(z_wl)

    for x_nom, x_raw in zip(xs_cfd, xs_eval):
        xq = float(x_raw)
        x_fossen = float(x_mid) - float(x_nom)  # +forward in Fossen SNAME frame
        mk = wet_mask & (xmin_f < xq) & (xmax_f > xq)
        b_loc, t_loc, area_loc = 0.0, 0.0, 0.0
        contour_yz: List[List[float]] = []
        if np.any(mk):
            Am = V[mk]
            Bm = B[mk]
            ax, bx = Am[:, :, 0], Bm[:, :, 0]
            up = (ax < xq) & (bx > xq)
            dn = (ax > xq) & (bx < xq)
            val = up.any(axis=1) & dn.any(axis=1)
            if np.any(val):
                Am, Bm, up, dn = Am[val], Bm[val], up[val], dn[val]
                ii = np.arange(len(Am))
                iu = np.argmax(up, axis=1)
                idn = np.argmax(dn, axis=1)
                au, bu = Am[ii, iu], Bm[ii, iu]
                tu = (xq - au[:, 0]) / (bu[:, 0] - au[:, 0])
                pu = au[:, 1:3] + tu[:, None] * (bu[:, 1:3] - au[:, 1:3])
                ad, bd = Am[ii, idn], Bm[ii, idn]
                td_v = (xq - ad[:, 0]) / (bd[:, 0] - ad[:, 0])
                pd_pt = ad[:, 1:3] + td_v[:, None] * (bd[:, 1:3] - ad[:, 1:3])

                z1, z2 = pd_pt[:, 1], pu[:, 1]
                keep = (z1 < z) | (z2 < z)
                if np.any(keep):
                    p1, p2 = pd_pt[keep].copy(), pu[keep].copy()
                    z1, z2 = p1[:, 1], p2[:, 1]
                    c1 = z1 > z
                    if np.any(c1):
                        tc = (z - z1[c1]) / (z2[c1] - z1[c1])
                        p1[c1, 0] = p1[c1, 0] + tc * (p2[c1, 0] - p1[c1, 0])
                        p1[c1, 1] = z
                    c2 = z2 > z
                    if np.any(c2):
                        tc = (z - z1[c2]) / (z2[c2] - z1[c2])
                        p2[c2, 0] = p1[c2, 0] + tc * (p2[c2, 0] - p1[c2, 0])
                        p2[c2, 1] = z
                    area_loc = abs(0.5 * float(np.sum((p1[:, 0] + p2[:, 0]) * (p2[:, 1] - p1[:, 1]))))
                    ys_all = np.concatenate([p1[:, 0], p2[:, 0]])
                    zs_all = np.concatenate([p1[:, 1], p2[:, 1]])
                    b_loc = max(0.0, float(ys_all.max() - ys_all.min()))
                    z_max_sec = float(zs_all.max())
                    z_min_sec = float(zs_all.min())
                    raw_span_z = max(0.0, z - z_min_sec)
                    is_sub_st = bool((not np.any(c1)) and (not np.any(c2)) and (z - z_max_sec) > 0.05 * max(raw_span_z, 1e-6))

                    n_hulls_st = 1
                    y_demi_st = 0.0
                    b_demi_st = 0.0
                    demi_contour_yz: List[List[float]] = []

                    if is_sub_st:
                        # Closed submerged vehicle section (submarine / AUV): height is hull diameter, NOT dive depth!
                        t_loc = max(0.0, z_max_sec - z_min_sec)
                        z_top_m = max(0.0, z - z_max_sec)
                        z_bot_m = max(z_top_m + 1e-6, z - z_min_sec)
                        z_center_m = 0.5 * (z_top_m + z_bot_m)
                        if b_loc > 1e-6 and t_loc > 1e-6:
                            y_abs = np.abs(ys_all)
                            z_dep = np.clip(z - zs_all, z_top_m, z_bot_m)
                            skin_m = y_abs > 1e-4 * b_loc
                            if np.count_nonzero(skin_m) >= 3:
                                yk = y_abs[skin_m]
                                zk = z_dep[skin_m]
                                ang_pts = np.arctan2(zk - z_center_m, np.maximum(yk, 1e-9))
                                order_a = np.argsort(-ang_pts)  # +pi/2 (bottom) -> 0 (mid) -> -pi/2 (submerged roof)
                                yk_s, zk_s, ang_s = yk[order_a], zk[order_a], ang_pts[order_a]
                                n_bins = 11
                                a_edges = np.linspace(float(ang_s[0]), float(ang_s[-1]), n_bins + 1)
                                c_pts = [[0.0, round(float(z_bot_m), 6)]]
                                for ib in range(n_bins):
                                    lo_a, hi_a = min(a_edges[ib], a_edges[ib + 1]), max(a_edges[ib], a_edges[ib + 1])
                                    bm = (ang_s >= lo_a - 1e-7) & (ang_s <= hi_a + 1e-7)
                                    if np.any(bm):
                                        rad_b = np.hypot(yk_s[bm], zk_s[bm] - z_center_m)
                                        imax_r = int(np.argmax(rad_b))
                                        c_pts.append([round(float(yk_s[bm][imax_r]), 6), round(float(zk_s[bm][imax_r]), 6)])
                                c_pts.append([0.0, round(float(z_top_m), 6)])
                                contour_yz = c_pts
                    else:
                        t_loc = raw_span_z
                        z_top_m = 0.0
                        z_bot_m = t_loc
                        z_center_m = 0.5 * t_loc
                        if b_loc > 1e-6 and t_loc > 1e-6:
                            y_abs = np.abs(ys_all)
                            z_dep = np.clip(z - zs_all, 0.0, t_loc)
                            min_y_abs = float(np.min(y_abs))
                            y_sorted = np.sort(y_abs)
                            max_gap_y = float(np.max(np.diff(y_sorted))) if len(y_sorted) >= 6 else 0.0

                            if min_y_abs > 0.08 * b_loc:
                                # Catamaran / SWATH: empty air/water tunnel around centerline y = 0
                                n_hulls_st = 2
                                m_stbd = ys_all > 0.0
                                ys_d = ys_all[m_stbd] if np.any(m_stbd) else y_abs
                                zs_d = z_dep[m_stbd] if np.any(m_stbd) else z_dep
                                y_in_s, y_out_s = float(np.min(ys_d)), float(np.max(ys_d))
                                y_demi_st = 0.5 * (y_in_s + y_out_s)
                                b_demi_st = max(y_out_s - y_in_s, 1e-6)
                                yk_d = np.abs(ys_d - y_demi_st)
                                wl_d = zs_d <= 0.05 * t_loc
                                b_wl_d = float(np.max(yk_d[wl_d])) if np.any(wl_d) else (0.5 * b_demi_st)
                                ang_d = np.arctan2(zs_d - 0.5 * t_loc, np.maximum(yk_d, 1e-9))
                                ord_d = np.argsort(-ang_d)
                                ykd_s, zkd_s, ad_s = yk_d[ord_d], zs_d[ord_d], ang_d[ord_d]
                                d_pts: List[List[float]] = [[0.0, round(float(t_loc), 6)]]
                                a_ed = np.linspace(float(ad_s[0]), float(ad_s[-1]), 8)
                                for ib in range(7):
                                    lo_a, hi_a = min(a_ed[ib], a_ed[ib + 1]), max(a_ed[ib], a_ed[ib + 1])
                                    bm = (ad_s >= lo_a - 1e-7) & (ad_s <= hi_a + 1e-7)
                                    if np.any(bm):
                                        im_r = int(np.argmax(np.hypot(ykd_s[bm], zkd_s[bm] - 0.5 * t_loc)))
                                        d_pts.append([round(float(ykd_s[bm][im_r]), 6), round(float(zkd_s[bm][im_r]), 6)])
                                d_pts.append([round(float(b_wl_d), 6), 0.0])
                                demi_contour_yz = d_pts
                                contour_yz = d_pts
                            elif max_gap_y > 0.14 * b_loc:
                                # Trimaran: center main hull + disconnected port/starboard outriggers
                                idx_gap = int(np.argmax(np.diff(y_sorted)))
                                y_c_max = float(y_sorted[idx_gap])
                                y_a_min = float(y_sorted[idx_gap + 1])
                                y_a_max = float(y_sorted[-1])
                                if y_c_max > 0.02 * b_loc and (y_a_max - y_a_min) > 0.015 * b_loc:
                                    n_hulls_st = 3
                                    y_demi_st = 0.5 * (y_a_min + y_a_max)
                                    b_demi_st = max(y_a_max - y_a_min, 1.5 * y_c_max)

                            if n_hulls_st != 2:
                                skin_m = (y_abs > 1e-4 * b_loc) | (z_dep > 0.96 * t_loc)
                                if np.count_nonzero(skin_m) >= 3:
                                    yk = y_abs[skin_m]
                                    zk = z_dep[skin_m]
                                    wl_m = zk <= 0.04 * t_loc
                                    b_wl_half = float(np.max(yk[wl_m])) if np.any(wl_m) else (0.5 * b_loc)
                                    z_ctr = 0.5 * t_loc
                                    ang_pts = np.arctan2(zk - z_ctr, np.maximum(yk, 1e-9))
                                    order_a = np.argsort(-ang_pts)
                                    yk_s = yk[order_a]
                                    zk_s = zk[order_a]
                                    ang_s = ang_pts[order_a]
                                    n_bins = 11
                                    a_edges = np.linspace(float(ang_s[0]), float(ang_s[-1]), n_bins + 1)
                                    c_pts = [[0.0, round(float(t_loc), 6)]]
                                    for ib in range(n_bins):
                                        lo_a, hi_a = min(a_edges[ib], a_edges[ib + 1]), max(a_edges[ib], a_edges[ib + 1])
                                        bm = (ang_s >= lo_a - 1e-7) & (ang_s <= hi_a + 1e-7)
                                        if np.any(bm):
                                            rad_b = np.hypot(yk_s[bm], zk_s[bm] - z_ctr)
                                            imax_r = int(np.argmax(rad_b))
                                            c_pts.append([round(float(yk_s[bm][imax_r]), 6), round(float(zk_s[bm][imax_r]), 6)])
                                    c_pts.append([round(float(b_wl_half), 6), 0.0])
                                    contour_yz = c_pts
                else:
                    is_sub_st = False
                    z_top_m, z_bot_m, z_center_m = 0.0, 0.0, 0.0
                    n_hulls_st, y_demi_st, b_demi_st = 1, 0.0, 0.0
                    demi_contour_yz = []
            else:
                is_sub_st = False
                z_top_m, z_bot_m, z_center_m = 0.0, 0.0, 0.0
                n_hulls_st, y_demi_st, b_demi_st = 1, 0.0, 0.0
                demi_contour_yz = []
        else:
            is_sub_st = False
            z_top_m, z_bot_m, z_center_m = 0.0, 0.0, 0.0
            n_hulls_st, y_demi_st, b_demi_st = 1, 0.0, 0.0
            demi_contour_yz = []

        b_lewis = (n_hulls_st * b_demi_st) if (n_hulls_st >= 2 and b_demi_st > 1e-6) else b_loc
        sigma_s, h0, a1, a3, ms_scale = _solve_lewis_section(b_lewis, t_loc, area_loc)
        cd_2d = _hoerner_cd_2d(h0, sigma_s)
        stations.append(
            {
                "x_b_m": round(x_fossen, 6),
                "x_over_L": round(x_fossen / lwl, 5),
                "B_m": round(b_loc, 6),
                "T_m": round(t_loc, 6),
                "A_m2": round(area_loc, 7),
                "sigma_s": round(sigma_s, 5),
                "H0": round(h0, 5),
                "lewis_a1": round(a1, 5),
                "lewis_a3": round(a3, 5),
                "lewis_Ms": round(ms_scale, 6),
                "cd_2d": round(cd_2d, 4),
                "contour_yz": contour_yz,
                "is_submerged": is_sub_st,
                "z_top_m": round(z_top_m, 6),
                "z_bot_m": round(z_bot_m, 6),
                "z_center_m": round(z_center_m, 6),
                "n_hulls": int(n_hulls_st),
                "y_demi_m": round(y_demi_st, 6),
                "B_demi_m": round(b_demi_st, 6),
                "demihull_contour_yz": demi_contour_yz,
            }
        )

    # Sort ascending in Fossen x_b from stern (-L/2) to bow (+L/2) so integration dx > 0
    stations.sort(key=lambda r: r["x_b_m"])
    return stations


def _solve_lewis_section(B: float, T: float, A: float) -> Tuple[float, float, float, float, float]:
    """Exact closed-form 2-parameter Lewis conformal mapping (Lewis 1929; Landweber & Macagno 1957).
    Returns ``(sigma_s, H0, a1, a3, Ms)`` for half-beam B/2, draft T, and submerged area A.
    """
    if T <= 1e-9 or B <= 1e-9 or A <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    h0 = float(np.clip((0.5 * B) / T, 0.05, 8.0))
    sigma_raw = A / max(B * T, 1e-18)
    # Valid non-reentrant Lewis envelope bounds on sectional area coefficient sigma_s(H0)
    sigma_min = max(0.32, (3.0 * math.pi / 32.0) * (2.0 - min(h0, 1.0)))
    sigma_max = min(0.99, (math.pi / 4.0) * ((h0 + 1.0) ** 2) / max(3.0 * h0, 1e-6) * 0.96)
    sigma_s = float(np.clip(sigma_raw, min(sigma_min, 0.50), max(sigma_max, 0.85)))

    mu = (h0 - 1.0) / (h0 + 1.0)
    k_l = ((h0 - 1.0) ** 2 + (16.0 / math.pi) * sigma_s * h0) / ((h0 + 1.0) ** 2)
    disc = max(0.0, 3.0 - 2.0 * k_l)
    a3 = (-k_l + math.sqrt(disc)) / (k_l + 3.0)
    a3 = float(np.clip(a3, -0.30, 0.50))
    a1 = float(np.clip(mu * (1.0 + a3), -0.95, 0.95))
    denom = max(1.0 - a1 + a3, 0.08)
    ms = T / denom
    return float(np.clip(sigma_raw, 0.0, 1.0)), h0, a1, a3, ms


def _hoerner_cd_2d(h0: float, sigma_s: float) -> float:
    """Hoerner (1965) / Fossen (2021 Fig. 6.7) 2D bluff-section cross-flow drag coefficient CD_2D(B/(2T), sigma_s)."""
    if h0 <= 0.0:
        return 1.20
    # Smooth representation of Hoerner's experimental curve vs B/(2T) from thin skeg (H0->0, CD~1.95) to wide barge (H0>2, CD~0.55)
    h_grid = np.array([0.0, 0.1, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 8.0])
    cd_grid = np.array([1.98, 1.90, 1.65, 1.42, 1.12, 0.96, 0.84, 0.72, 0.62, 0.56, 0.52, 0.50])
    cd_base = float(np.interp(h0, h_grid, cd_grid))
    # Boxier sections (higher sigma_s > pi/4 = 0.785) shed stronger bilge vortices; finer V-sections shed weaker vortices
    bilge_fac = float(np.clip(0.72 + 0.42 * sigma_s, 0.75, 1.22))
    return cd_base * bilge_fac


def _lamb_ellipsoid_factors(L_over_B: float) -> Tuple[float, float, float]:
    """Lamb (1932) 3D prolate-spheroid added-mass reduction factors (k1 surge, k2 sway, k_prime yaw) as functions of L/B."""
    lb = max(float(L_over_B), 1.05)
    e2 = 1.0 - 1.0 / (lb * lb)
    e = math.sqrt(max(e2, 1e-9))
    ln_term = math.log((1.0 + e) / max(1.0 - e, 1e-9))
    alpha0 = (2.0 * (1.0 - e2) / (e ** 3)) * (0.5 * ln_term - e)
    beta0 = (1.0 / e2) - ((1.0 - e2) / (2.0 * (e ** 3))) * ln_term
    k1 = alpha0 / max(2.0 - alpha0, 1e-9)
    k2 = beta0 / max(2.0 - beta0, 1e-9)
    num_kp = (e2 ** 2) * (beta0 - alpha0)
    den_kp = (2.0 - e2) * (2.0 * e2 - (2.0 - e2) * (beta0 - alpha0))
    k_prime = num_kp / max(den_kp, 1e-9)
    return float(np.clip(k1, 0.015, 0.14)), float(np.clip(k2, 0.55, 0.99)), float(np.clip(k_prime, 0.45, 0.98))


def _integrate_strip_added_mass_and_radiation(
    stations: List[Dict[str, float]],
    rho: float,
    g: float,
    m_disp: float,
    L: float,
    B: float,
    T: float,
    cb: float,
    omega_enc: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Integrate 41-station Lewis 2D sections to build symmetric positive-definite 6x6 M_A(omega=0),
    M_A(omega_e), and wave-radiation damping D_rad(omega_e).
    """
    xs = np.array([s["x_b_m"] for s in stations], dtype=float)
    bs = np.array([s["B_m"] for s in stations], dtype=float)
    ts = np.array([s["T_m"] for s in stations], dtype=float)
    a1 = np.array([s["lewis_a1"] for s in stations], dtype=float)
    a3 = np.array([s["lewis_a3"] for s in stations], dtype=float)
    ms = np.array([s["lewis_Ms"] for s in stations], dtype=float)

    # 1. Zero-frequency (maneuvering double-body limit omega -> 0) 2D sectional added masses
    m22_0 = 0.5 * math.pi * rho * (ms ** 2) * (((1.0 - a1) ** 2) + 3.0 * (a3 ** 2))
    # High-frequency / vertical Lewis 2D heave added mass per unit length
    m33_inf = 0.5 * math.pi * rho * (ms ** 2) * (((1.0 + a1) ** 2) + 3.0 * (a3 ** 2))
    # Zero-frequency asymptotic heave limit (bounded pragmatic maneuvering value ~ 1.15 * m33_inf)
    m33_0 = 1.12 * m33_inf

    # 2D sway-roll coupling & roll added inertia about waterline CO (Kumai / Landweber Lewis formula)
    # In Fossen frame (+y stbd, +z down), submerged VCB of section is at z_c ~ +0.44*T > 0;
    # positive sway (+v stbd) pushes water creating roll reaction about CO proportional to -z_eff * m22
    z_arm_2d = 0.42 * ts
    # Pure Kumai shape roll inertia + parallel shift z_arm^2 * m22
    c_roll_shape = (1.0 / math.pi) ** 2 * ((a1 * (1.0 + a3)) ** 2 + 2.2 * (a3 ** 2))
    m44_0 = 0.5 * math.pi * rho * (ms ** 4) * np.maximum(c_roll_shape, 0.028) + (z_arm_2d ** 2) * 0.35 * m22_0
    m24_0 = -0.36 * z_arm_2d * m22_0

    # 2. Finite encounter frequency (omega_e) Ursell-Tasai frequency corrections & Holstein/Havelock wave radiation damping
    w_e = max(float(omega_enc), 0.15)
    xi_b = (w_e * w_e) * (0.5 * np.maximum(bs, 1e-6)) / max(g, 1e-6)
    xi_t = (w_e * w_e) * np.maximum(ts, 1e-6) / max(g, 1e-6)
    # Ursell-Tasai heave added-mass frequency factor: rises modestly at low xi_b, approaches 1.0 at high xi_b
    f_heave_a = 1.0 + 0.38 * np.exp(-1.45 * xi_b) - 0.12 * xi_b * np.exp(-0.85 * xi_b)
    f_sway_a = 1.0 + 0.24 * xi_t * np.exp(-0.90 * xi_t)
    m22_we = m22_0 * f_sway_a
    m33_we = m33_inf * np.clip(f_heave_a, 0.65, 1.55)
    m44_we = m44_0 * (0.94 + 0.12 * np.exp(-0.8 * xi_b))
    m24_we = m24_0 * f_sway_a

    # 2D wave-radiation amplitude ratio A_bar_3(xi_b) (Holstein / Tasai approximation) -> b_33 = rho * g^2 / w_e^3 * A_bar^2
    a_bar_3 = 2.0 * np.sin(np.clip(xi_b, 0.0, 2.4)) * np.exp(-xi_t * (0.65 + 0.25 * cb))
    b33_we = np.where(bs > 1e-6, (rho * (g ** 2) / (w_e ** 3)) * (a_bar_3 ** 2), 0.0)
    a_bar_2 = 1.35 * np.clip(xi_t, 0.0, 1.8) * np.exp(-0.95 * xi_t)
    b22_we = np.where(ts > 1e-6, (rho * (g ** 2) / (w_e ** 3)) * (a_bar_2 ** 2), 0.0)

    # 3. 3D Lamb Slender-Body End-Effect Factors
    k1_lamb, k2_lamb, kp_lamb = _lamb_ellipsoid_factors(L / max(B, 1e-6))
    # Empirical fullness correction on surge added mass (Motora 1959: higher CB / fuller bow raises A11 slightly above ellipsoid k1)
    k1_eff = float(np.clip(k1_lamb * (0.85 + 0.95 * cb), 0.020, 0.12))
    a11 = k1_eff * m_disp

    def _assemble_ma(m22_s: np.ndarray, m33_s: np.ndarray, m44_s: np.ndarray, m24_s: np.ndarray) -> np.ndarray:
        trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
        a22 = k2_lamb * float(trapz(m22_s, xs))
        a33 = 0.94 * float(trapz(m33_s, xs))
        a44 = max(float(trapz(m44_s, xs)), 0.015 * m_disp * (B ** 2) * 0.0625)
        a55 = kp_lamb * float(trapz((xs ** 2) * m33_s, xs))
        a66 = kp_lamb * float(trapz((xs ** 2) * m22_s, xs))
        a24 = 0.90 * float(trapz(m24_s, xs))
        a26 = 0.5 * (k2_lamb + kp_lamb) * float(trapz(xs * m22_s, xs))
        a35 = -0.5 * (0.94 + kp_lamb) * float(trapz(xs * m33_s, xs))  # pitch bow-up (+q) moves bow up (-w) -> -int(x*m33)
        a46 = 0.85 * float(trapz(xs * m24_s, xs))

        # Safeguard off-diagonals so M_A is strictly symmetric positive-definite (M_A = M_A^T > 0)
        a22 = max(a22, 0.08 * m_disp)
        a33 = max(a33, 0.15 * m_disp)
        a55 = max(a55, 0.012 * m_disp * (L ** 2))
        a66 = max(a66, 0.008 * m_disp * (L ** 2))
        a24 = float(np.clip(a24, -0.55 * math.sqrt(a22 * a44), 0.55 * math.sqrt(a22 * a44)))
        a26 = float(np.clip(a26, -0.55 * math.sqrt(a22 * a66), 0.55 * math.sqrt(a22 * a66)))
        a35 = float(np.clip(a35, -0.55 * math.sqrt(a33 * a55), 0.55 * math.sqrt(a33 * a55)))
        a46 = float(np.clip(a46, -0.35 * math.sqrt(a44 * a66), 0.35 * math.sqrt(a44 * a66)))

        M_A = np.zeros((6, 6), dtype=float)
        M_A[0, 0] = a11
        M_A[1, 1] = a22
        M_A[2, 2] = a33
        M_A[3, 3] = a44
        M_A[4, 4] = a55
        M_A[5, 5] = a66
        M_A[1, 3] = M_A[3, 1] = a24
        M_A[1, 5] = M_A[5, 1] = a26
        M_A[2, 4] = M_A[4, 2] = a35
        M_A[3, 5] = M_A[5, 3] = a46
        return M_A

    MA_0 = _assemble_ma(m22_0, m33_0, m44_0, m24_0)
    MA_we = _assemble_ma(m22_we, m33_we, m44_we, m24_we)

    trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    D_rad = np.zeros((6, 6), dtype=float)
    D_rad[1, 1] = float(trapz(b22_we, xs))
    D_rad[2, 2] = float(trapz(b33_we, xs))
    D_rad[3, 3] = float(trapz((z_arm_2d ** 2) * b22_we, xs))
    D_rad[4, 4] = float(trapz((xs ** 2) * b33_we, xs))
    D_rad[5, 5] = float(trapz((xs ** 2) * b22_we, xs))
    d24 = -0.36 * float(trapz(z_arm_2d * b22_we, xs))
    lim_24 = 0.55 * math.sqrt(max(D_rad[1, 1] * D_rad[3, 3], 0.0))
    D_rad[1, 3] = D_rad[3, 1] = float(np.clip(d24, -lim_24, lim_24))
    d26 = float(trapz(xs * b22_we, xs))
    lim_26 = 0.55 * math.sqrt(max(D_rad[1, 1] * D_rad[5, 5], 0.0))
    D_rad[1, 5] = D_rad[5, 1] = float(np.clip(d26, -lim_26, lim_26))
    d35 = -float(trapz(xs * b33_we, xs))
    lim_35 = 0.65 * math.sqrt(max(D_rad[2, 2] * D_rad[4, 4], 0.0))
    D_rad[2, 4] = D_rad[4, 2] = float(np.clip(d35, -lim_35, lim_35))

    meta = {
        "n_stations": len(stations),
        "lamb_k1": round(k1_eff, 5),
        "lamb_k2": round(k2_lamb, 5),
        "lamb_k_prime": round(kp_lamb, 5),
        "omega_enc_rad_s": round(w_e, 4),
    }
    return MA_0, MA_we, D_rad, meta


# --------------------------------------------------------------------------------------
# 3D Zero-Frequency Double-Body Hess-Smith / Neumann Panel BEM for Exact M_A(0)
# --------------------------------------------------------------------------------------
_BEM3D_MA_CACHE: Dict[Tuple[Any, ...], Tuple[np.ndarray, Dict[str, Any]]] = {}


def _clip_triangles_below_waterline(
    verts_tri: np.ndarray,
    z_wl: float,
) -> np.ndarray:
    """Clip triangle soup ``(Nf, 3, 3)`` to submerged region ``z_cfd <= z_wl``, splitting straddling triangles cleanly."""
    z0, z1, z2 = verts_tri[:, 0, 2], verts_tri[:, 1, 2], verts_tri[:, 2, 2]
    b0, b1, b2 = z0 <= z_wl, z1 <= z_wl, z2 <= z_wl
    n_sub = b0.astype(np.int32) + b1.astype(np.int32) + b2.astype(np.int32)

    out_chunks: List[np.ndarray] = []
    full_sub = verts_tri[n_sub == 3]
    if len(full_sub) > 0:
        # Exclude horizontal deck/waterplane caps sitting strictly on z == z_wl
        z_mean_f = np.mean(full_sub[:, :, 2], axis=1)
        out_chunks.append(full_sub[z_mean_f < z_wl - 1e-6])

    # 1 vertex submerged, 2 above -> 1 clipped sub-triangle
    m1 = n_sub == 1
    if np.any(m1):
        t1 = verts_tri[m1]
        bm1 = np.stack([b0[m1], b1[m1], b2[m1]], axis=1)
        idx_in = np.argmax(bm1, axis=1)
        ii = np.arange(len(t1))
        va = t1[ii, idx_in]
        vb = t1[ii, (idx_in + 1) % 3]
        vc = t1[ii, (idx_in + 2) % 3]
        tb = ((z_wl - va[:, 2]) / np.where(np.abs(vb[:, 2] - va[:, 2]) > 1e-12, vb[:, 2] - va[:, 2], 1.0))[:, None]
        tc = ((z_wl - va[:, 2]) / np.where(np.abs(vc[:, 2] - va[:, 2]) > 1e-12, vc[:, 2] - va[:, 2], 1.0))[:, None]
        p_ab = va + np.clip(tb, 0.0, 1.0) * (vb - va)
        p_ac = va + np.clip(tc, 0.0, 1.0) * (vc - va)
        out_chunks.append(np.stack([va, p_ab, p_ac], axis=1))

    # 2 vertices submerged, 1 above -> 2 clipped sub-triangles
    m2 = n_sub == 2
    if np.any(m2):
        t2 = verts_tri[m2]
        bm2 = np.stack([b0[m2], b1[m2], b2[m2]], axis=1)
        idx_out = np.argmin(bm2, axis=1)
        ii = np.arange(len(t2))
        v_out = t2[ii, idx_out]
        v_in1 = t2[ii, (idx_out + 1) % 3]
        v_in2 = t2[ii, (idx_out + 2) % 3]
        t_1 = ((z_wl - v_in1[:, 2]) / np.where(np.abs(v_out[:, 2] - v_in1[:, 2]) > 1e-12, v_out[:, 2] - v_in1[:, 2], 1.0))[:, None]
        t_2 = ((z_wl - v_in2[:, 2]) / np.where(np.abs(v_out[:, 2] - v_in2[:, 2]) > 1e-12, v_out[:, 2] - v_in2[:, 2], 1.0))[:, None]
        p1 = v_in1 + np.clip(t_1, 0.0, 1.0) * (v_out - v_in1)
        p2 = v_in2 + np.clip(t_2, 0.0, 1.0) * (v_out - v_in2)
        out_chunks.append(np.stack([v_in1, v_in2, p2], axis=1))
        out_chunks.append(np.stack([v_in1, p2, p1], axis=1))

    if not out_chunks:
        return np.zeros((0, 3, 3), dtype=float)
    return np.concatenate(out_chunks, axis=0)


def compute_3d_double_body_added_mass(
    full_mesh: Any,
    z_wl: float,
    x_mid: float,
    *,
    rho: float = 1025.0,
    scale_length_fac: float = 1.0,
    target_panels: int = 220,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute the 6x6 zero-frequency 3D added-mass matrix ``M_A(0)`` in Fossen SNAME body coordinates about CO
    using a 3D constant-source Hess-Smith / Neumann Boundary-Element Method on the submerged hull + waterline-mirrored
    double-body surface (resolving 3D bow sonar domes, stern skegs, and finite L/B end effects directly from 3D geometry).
    """
    v_arr = np.asarray(full_mesh.vertices, dtype=np.float64)
    f_arr = np.asarray(full_mesh.faces, dtype=np.int64)
    cache_key = (
        len(v_arr),
        len(f_arr),
        round(float(z_wl), 5),
        round(float(x_mid), 5),
        round(float(rho), 3),
        round(float(scale_length_fac), 5),
        int(target_panels),
        round(float(np.ptp(v_arr[:, 0])), 4) if len(v_arr) else 0.0,
        round(float(np.ptp(v_arr[:, 1])), 4) if len(v_arr) else 0.0,
    )
    if cache_key in _BEM3D_MA_CACHE:
        m_c, meta_c = _BEM3D_MA_CACHE[cache_key]
        return m_c.copy(), dict(meta_c)

    tris_cfd = v_arr[f_arr]
    sub_tris = _clip_triangles_below_waterline(tris_cfd, float(z_wl))
    if len(sub_tris) < 8:
        return np.zeros((6, 6), dtype=float), {"method": "fallback_empty", "n_panels": 0}

    # Map CFD vertices [-x bow, +y stbd, +z up] -> Fossen body about CO [+x bow, +y stbd, +z down >= 0]
    s_f = float(scale_length_fac)
    pts_b = np.empty_like(sub_tris)
    pts_b[:, :, 0] = (float(x_mid) - sub_tris[:, :, 0]) * s_f
    pts_b[:, :, 1] = sub_tris[:, :, 1] * s_f
    pts_b[:, :, 2] = np.maximum((float(z_wl) - sub_tris[:, :, 2]) * s_f, 0.0)

    # det(T_CFD_TO_FOSSEN) == +1 preserves right-handed triangle winding & outward normal orientation
    e1 = pts_b[:, 1] - pts_b[:, 0]
    e2 = pts_b[:, 2] - pts_b[:, 0]
    cross_v = np.cross(e1, e2)
    areas_raw = 0.5 * np.linalg.norm(cross_v, axis=1)
    valid = areas_raw > 1e-12
    pts_b = pts_b[valid]
    cross_v = cross_v[valid]
    areas_t = areas_raw[valid]
    ctrs_t = np.mean(pts_b, axis=1)
    nrms_t = cross_v / (2.0 * areas_t[:, None])

    # Drop any residual centerline symmetry wall faces (y == 0 with |n_y| > 0.999) if present after mesh repair
    not_sym_wall = ~((np.abs(ctrs_t[:, 1]) < 1e-5 * max(float(np.ptp(ctrs_t[:, 0])), 1.0)) & (np.abs(nrms_t[:, 1]) > 0.998))
    ctrs_t = ctrs_t[not_sym_wall]
    nrms_t = nrms_t[not_sym_wall]
    areas_t = areas_t[not_sym_wall]

    # Verify normals point outward from hull into exterior fluid: sum A_i * (r_i - r_ref) . n_i > 0
    z_min_b = float(np.min(ctrs_t[:, 2]))
    z_max_b = float(np.max(ctrs_t[:, 2]))
    h_hull_b = max(z_max_b - z_min_b, 1e-6)
    is_sub_bem = bool(z_min_b > 0.06 * h_hull_b)
    z_ref_bin = 0.5 * (z_min_b + z_max_b) if is_sub_bem else 0.0
    r_ref = np.array([float(np.mean(ctrs_t[:, 0])), 0.0, z_ref_bin], dtype=float)
    flux_sign = float(np.sum(areas_t * np.sum((ctrs_t - r_ref[None, :]) * nrms_t, axis=1)))
    if flux_sign < 0.0:
        nrms_t = -nrms_t

    # Coarsen submerged triangles into ~target_panels macro-panels preserving exact area-weighted normal vectors
    n_target = int(np.clip(target_panels, 64, 400))
    if len(areas_t) <= n_target:
        p_ctrs = ctrs_t
        p_nrms = nrms_t
        p_areas = areas_t
    else:
        nx_bins = max(10, int(round(math.sqrt(n_target * 2.2))))
        ng_bins = max(4, int(round(n_target / (2.0 * nx_bins))))
        x_min, x_max = float(np.min(ctrs_t[:, 0])), float(np.max(ctrs_t[:, 0]))
        x_edges = np.linspace(x_min - 1e-6, x_max + 1e-6, nx_bins + 1)
        ix_b = np.clip(np.searchsorted(x_edges, ctrs_t[:, 0]) - 1, 0, nx_bins - 1)
        if is_sub_bem:
            # Closed 360-deg girth angle around submerged hull axis (0, z_ref_bin) so roof & bottom normals never cancel!
            g_ang = np.arctan2(ctrs_t[:, 1], ctrs_t[:, 2] - z_ref_bin)
            g_edges = np.linspace(-math.pi - 1e-6, math.pi + 1e-6, 2 * ng_bins + 1)
        else:
            # Girth angle on port (-pi/2..0) and starboard (0..+pi/2) about waterline centerline (0, 0)
            g_ang = np.arctan2(ctrs_t[:, 1], np.maximum(ctrs_t[:, 2], 1e-6))
            g_edges = np.linspace(-0.5 * math.pi - 1e-6, 0.5 * math.pi + 1e-6, 2 * ng_bins + 1)
        ig_b = np.clip(np.searchsorted(g_edges, g_ang) - 1, 0, 2 * ng_bins - 1)
        # Separate inner/outer walls of multihull demihulls by normal sign sign(n_y)
        ny_sign = (nrms_t[:, 1] >= 0.0).astype(np.int64)
        cell_id = (ix_b * (2 * ng_bins) + ig_b) * 2 + ny_sign

        uniq_ids = np.unique(cell_id)
        c_list: List[np.ndarray] = []
        n_list: List[np.ndarray] = []
        a_list: List[float] = []
        for cid in uniq_ids:
            m_c = cell_id == cid
            w_a = areas_t[m_c]
            a_sum = float(np.sum(w_a))
            if a_sum <= 1e-12:
                continue
            c_mean = np.sum(ctrs_t[m_c] * w_a[:, None], axis=0) / a_sum
            avec = np.sum(nrms_t[m_c] * w_a[:, None], axis=0)
            a_proj = float(np.linalg.norm(avec))
            if a_proj <= 1e-12:
                continue
            c_list.append(c_mean)
            n_list.append(avec / a_proj)
            a_list.append(a_proj)
        p_ctrs = np.asarray(c_list, dtype=float)
        p_nrms = np.asarray(n_list, dtype=float)
        p_areas = np.asarray(a_list, dtype=float)

    n_pan = len(p_areas)
    p_ctrs[:, 2] = np.maximum(p_ctrs[:, 2], 1e-4 * max(float(np.max(p_ctrs[:, 2])), 1e-3))
    r_eq = np.sqrt(p_areas / math.pi)
    four_pi = 4.0 * math.pi

    # Pairwise displacements to real submerged panels x_j and waterline-mirrored panels x_j' = (x_j, y_j, -z_j)
    dx_r = p_ctrs[:, None, :] - p_ctrs[None, :, :]  # (N, N, 3)
    p_img = p_ctrs.copy()
    p_img[:, 2] = -p_img[:, 2]
    dx_i = p_ctrs[:, None, :] - p_img[None, :, :]

    dist2_r = np.sum(dx_r ** 2, axis=2)
    dist2_i = np.sum(dx_i ** 2, axis=2)
    core2 = 0.20 * (r_eq[None, :] ** 2)

    # Normal velocity kernel: phi(x) = -1/(4*pi) int sigma/r dS -> grad(phi) = +1/(4*pi) int sigma (x - xi)/r^3 dS
    vn_r = (np.sum(dx_r * p_nrms[:, None, :], axis=2) * p_areas[None, :]) / (four_pi * ((dist2_r + core2) ** 1.5))
    np.fill_diagonal(vn_r, 0.5)  # Exact exterior Neumann jump +1/2 on flat constant-source panel
    vn_i = (np.sum(dx_i * p_nrms[:, None, :], axis=2) * p_areas[None, :]) / (four_pi * ((dist2_i + core2) ** 1.5))

    # Potential kernel: self-disk exact integral -R_j / 2, off-diagonal -A_j / (4*pi * sqrt(r^2 + 0.25*R_j^2))
    phi_r = -p_areas[None, :] / (four_pi * np.sqrt(dist2_r + 0.25 * (r_eq[None, :] ** 2)))
    np.fill_diagonal(phi_r, -0.5 * r_eq)
    phi_i = -p_areas[None, :] / (four_pi * np.sqrt(dist2_i + 0.25 * (r_eq[None, :] ** 2)))

    # 6-DOF generalized normal vector N_6 = [n, r x n] on submerged wetted surface S_B
    r_cross_n = np.cross(p_ctrs, p_nrms)
    N6 = np.column_stack([p_nrms, r_cross_n])  # (N, 6)

    reg = 1e-7 * np.eye(n_pan)
    # 1) Symmetric double-body image (+sigma_j at z = -z_j -> dphi/dz = 0 on z = 0) for maneuvering DOFs [0, 1, 3, 5]
    idx_db = [0, 1, 3, 5]
    sig_db = np.linalg.solve(vn_r + vn_i + reg, N6[:, idx_db])
    pot_db = (phi_r + phi_i) @ sig_db  # (N, 4)

    # 2) Antisymmetric free-surface image (-sigma_j at z = -z_j -> phi = 0 on z = 0) for vertical DOFs [2: heave, 4: pitch]
    idx_fs = [2, 4]
    sig_fs = np.linalg.solve(vn_r - vn_i + reg, N6[:, idx_fs])
    pot_fs = (phi_r - phi_i) @ sig_fs  # (N, 2)

    M_A = np.zeros((6, 6), dtype=float)
    # Added mass M_A[p, q] = -rho * int_{S_B} N_p * phi_q dS
    ma_db = -float(rho) * ((N6[:, idx_db] * p_areas[:, None]).T @ pot_db)
    ma_db = 0.5 * (ma_db + ma_db.T)
    for ii_a, r_a in enumerate(idx_db):
        for jj_b, c_b in enumerate(idx_db):
            M_A[r_a, c_b] = ma_db[ii_a, jj_b]

    # Zero-frequency 3D heave/pitch limit: 1.00 on deeply submerged bodies, ~1.08 on surface-piercing ships
    surf_heave_fac = 1.0 if is_sub_bem else (1.0 + 0.08 * math.exp(-2.0 * max(z_min_b, 0.0) / h_hull_b))
    ma_fs = -surf_heave_fac * float(rho) * ((N6[:, idx_fs] * p_areas[:, None]).T @ pot_fs)
    ma_fs = 0.5 * (ma_fs + ma_fs.T)
    for ii_a, r_a in enumerate(idx_fs):
        for jj_b, c_b in enumerate(idx_fs):
            M_A[r_a, c_b] = ma_fs[ii_a, jj_b]

    # Port-starboard symmetry cleanup for triangle/binning discretization noise on symmetric hulls
    y_area_mean = float(np.sum(p_areas * p_ctrs[:, 1]) / max(float(np.sum(p_areas)), 1e-9))
    if abs(y_area_mean) < 0.025 * max(float(np.ptp(p_ctrs[:, 1])), 1e-3):
        for i_even in (0, 2, 4):
            for j_odd in (1, 3, 5):
                M_A[i_even, j_odd] = M_A[j_odd, i_even] = 0.0

    # Guarantee strict symmetry and positive-definiteness
    M_A = 0.5 * (M_A + M_A.T)
    eig_vals, eig_vecs = np.linalg.eigh(M_A)
    floor_eig = max(1e-4 * float(np.max(eig_vals)), 1e-9)
    if np.any(eig_vals < floor_eig):
        M_A = (eig_vecs * np.maximum(eig_vals, floor_eig)[None, :]) @ eig_vecs.T
        M_A = 0.5 * (M_A + M_A.T)

    bem_meta = {
        "method": "3D Double-Body Hess-Smith Panel BEM",
        "n_panels": int(n_pan),
        "wetted_area_bem_m2": round(float(np.sum(p_areas)), 4),
    }
    if len(_BEM3D_MA_CACHE) > 16:
        _BEM3D_MA_CACHE.clear()
    _BEM3D_MA_CACHE[cache_key] = (M_A.copy(), dict(bem_meta))
    return M_A, bem_meta


def _compute_cad_windage_areas(
    full_mesh: Any,
    z_wl: float,
    x_mid: float,
    L: float,
    B: float,
    T: float,
    scale_length_fac: float = 1.0,
) -> Dict[str, Any]:
    """Compute above-waterline projected frontal ``A_fw`` and lateral ``A_lw`` windage areas & centroids from 3D mesh,
    augmenting bare-hull-only meshes cleanly when superstructure geometry is omitted from the hydrodynamics STL.
    """
    v_arr = np.asarray(full_mesh.vertices, dtype=np.float64)
    f_arr = np.asarray(full_mesh.faces, dtype=np.int64)
    tris = v_arr[f_arr]
    z_c = np.mean(tris[:, :, 2], axis=1)
    abv = tris[z_c > float(z_wl) + 1e-5]

    a_fw_min = 0.78 * B * (1.15 * T)
    a_lw_min = 0.68 * L * (1.15 * T)
    if len(abv) < 4:
        return {
            "A_frontal_m2": round(a_fw_min, 3),
            "A_lateral_m2": round(a_lw_min, 3),
            "x_lateral_m": round(-0.04 * L, 4),
            "z_lateral_m": round(-0.85 * T, 4),
            "source": "Superstructure Parametric Allowance",
        }

    s_f = float(scale_length_fac)
    e1 = (abv[:, 1] - abv[:, 0]) * s_f
    e2 = (abv[:, 2] - abv[:, 0]) * s_f
    n_vec = 0.5 * np.cross(e1, e2)
    ctrs = np.mean(abv, axis=1)
    x_b = (float(x_mid) - ctrs[:, 0]) * s_f
    z_b = (float(z_wl) - ctrs[:, 2]) * s_f  # negative above WL

    # Projected silhouette area = 0.5 * sum |n_axis| over closed above-water skin (excluding horizontal deck caps)
    a_fw_cad = 0.5 * float(np.sum(np.abs(n_vec[:, 0])))
    w_lat = np.abs(n_vec[:, 1])
    a_lw_cad = 0.5 * float(np.sum(w_lat))
    w_sum = max(float(np.sum(w_lat)), 1e-9)
    x_lw = float(np.sum(x_b * w_lat)) / w_sum
    z_lw = float(np.sum(z_b * w_lat)) / w_sum

    # If mesh includes real topsides/superstructure, adopt CAD windage + modest superstructure mast/deckhouse allowance
    a_fw = max(a_fw_cad + 0.32 * B * T, 0.55 * a_fw_min)
    a_lw = max(a_lw_cad + 0.28 * L * T, 0.55 * a_lw_min)
    return {
        "A_frontal_m2": round(a_fw, 3),
        "A_lateral_m2": round(a_lw, 3),
        "x_lateral_m": round(x_lw, 4),
        "z_lateral_m": round(min(z_lw, -0.45 * T), 4),
        "source": "3D Above-Waterline CAD Projection + Deckhouse",
    }


# --------------------------------------------------------------------------------------
# Steady-State CFD Calibration Layer (Speed Sweep + Static Drift + Rotating-Arm MRF)
# --------------------------------------------------------------------------------------
def _fit_surge_damping(
    U0: float,
    rho: float,
    wsa: float,
    L: float,
    holtrop_curve: Sequence[Dict[str, Any]],
    cfd_res: Optional[Dict[str, Any]],
    studies_snap: Optional[Dict[str, Any]],
    scale_length_fac: float,
    scale_force_fac: float,
) -> Dict[str, Any]:
    """Fit non-negative surge resistance polynomial R_T(u) = d1*u + d2*|u|*u + d3*u^3 -> X_u = -d1, X_|u|u = -d2, X_uuu = -d3."""
    u_pts: List[float] = []
    rt_pts: List[float] = []
    source = "Holtrop-Mennen Empirical Curve"
    tier = "Tier 1 (Empirical)"

    def points(rows, *, study=False):
        """Keep one speed per run series, rejecting mixed load cases and manoeuvres."""
        speeds = {}
        for row in rows:
            if not isinstance(row, dict) or row.get("state", "done" if not study else "") != "done":
                continue
            if str(row.get("verdict", "")).lower() in {"fail", "failed", "invalid"}:
                continue
            if study and any(row.get(k) is not None for k in ("draft", "displacement_t", "hull_file", "trim_deg")):
                continue
            try:
                if any(not abs(float(row.get(k) or 0)) <= 1e-6 for k in ("drift_deg", "yaw_rate_r_prime", "heel_deg")):
                    continue
                speed = float(row["V_ms"]) * math.sqrt(scale_length_fac)
                force = row.get("R_T0_N")
                if force is None:
                    if row.get("rpm") is not None:
                        continue  # no bare-hull resistance from this powered point
                    force = row["R_T_N"]
                force = float(force) * scale_force_fac
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
            if speed > 0 and force > 0 and math.isfinite(speed) and math.isfinite(force):
                speeds.setdefault(speed, []).append(force)
        return sorted(speeds), [float(np.mean(speeds[u])) for u in sorted(speeds)]

    cfd = cfd_res if (cfd_res or {}).get("available") else {}
    study = studies_snap or {}
    study_kind = (study.get("active_study") or {}).get("kind")
    candidates = [
        ("Speed-sweep CFD", cfd.get("sweep_points") or (cfd.get("sweep") or {}).get("rows") or [], False),
        ("Parametric speed study CFD", (study.get("rows") or []) if study_kind in (None, "speeds") else [], True),
    ]
    cfd_rt0 = None
    for label, rows, is_study in candidates:
        speeds, forces = points(rows, study=is_study)
        if len(speeds) >= 3:
            u_pts, rt_pts = speeds, forces
            source = f"{label} ({len(u_pts)} distinct speeds)"
            tier = "Tier 2 (Steady CFD fit)"
            break
    else:
        u_pts, rt_pts = points(holtrop_curve or [])
        hl = cfd.get("headline") or {}
        sp = hl.get("self_propulsion") or {}
        raw_rt = sp.get("R_T0") if sp else hl.get("R_T_N")
        try:
            anchor = float(raw_rt)
        except (TypeError, ValueError, OverflowError):
            anchor = 0.0
        if len(u_pts) >= 3 and math.isfinite(anchor) and anchor > 0 and u_pts[0] <= U0 <= u_pts[-1]:
            cfd_rt0 = anchor
            ratio_k = anchor * scale_force_fac / float(np.interp(U0, u_pts, rt_pts))
            rt_pts = [v * ratio_k for v in rt_pts]
            source = "Single-Speed CFD + Holtrop Shape"
            tier = "Tier 2 (Steady CFD Anchored)"

    u_fit_ref = max(float(U0), 0.35 * math.sqrt(max(9.81 * (wsa / max(2.2 * L, 1e-4)), 0.05)))
    if len(u_pts) < 3:
        source = "Friction-line estimate (insufficient resistance points)"
        cf = 0.075 / ((math.log10(max(u_fit_ref * L / 1.14e-6, 1e4)) - 2.0) ** 2)
        u_arr = np.linspace(0.25 * u_fit_ref, 1.30 * u_fit_ref, 9)
        rt_arr = 0.5 * rho * wsa * (1.22 * cf) * (u_arr ** 2) * (1.0 + 0.35 * ((u_arr / max(u_fit_ref, 0.1)) ** 2))
    else:
        order = np.argsort(u_pts)
        u_arr = np.asarray(u_pts, dtype=float)[order]
        rt_arr = np.asarray(rt_pts, dtype=float)[order]

    # Include low-speed viscous anchor so d1 > 0 (prevents zero linear damping around u = 0)
    d1_min = 0.06 * (float(np.interp(u_fit_ref, u_arr, rt_arr)) / max(u_fit_ref, 1e-4))
    A_mat = np.column_stack([u_arr, u_arr ** 2, u_arr ** 3])
    res_lsq = lsq_linear(A_mat, rt_arr, bounds=([d1_min, 0.0, 0.0], [np.inf, np.inf, np.inf]))
    d1, d2, d3 = [float(x) for x in res_lsq.x]

    # Anchor exact R_T(U0) when single-point CFD is available
    if cfd_rt0 is not None and float(cfd_rt0) > 0 and "Single-Speed" in source:
        rt_u0_fit = d1 * U0 + d2 * (U0 ** 2) + d3 * (U0 ** 3)
        if rt_u0_fit > 1e-12:
            fac = (float(cfd_rt0) * scale_force_fac) / rt_u0_fit
            d1, d2, d3 = d1 * fac, d2 * fac, d3 * fac

    rt_pred = A_mat @ np.array([d1, d2, d3])
    ss_res = float(np.sum((rt_arr - rt_pred) ** 2))
    ss_tot = float(np.sum((rt_arr - np.mean(rt_arr)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-18) if len(rt_arr) > 1 else 1.0
    rt_at_u0 = d1 * U0 + d2 * (U0 ** 2) + d3 * (U0 ** 3)

    return {
        "X_u": -d1,
        "X_uu": -d2,
        "X_uuu": -d3,
        "R_T_at_U0_N": rt_at_u0,
        "r2": round(float(r2), 5),
        "fit_point_count": len(u_arr),
        "cfd_point_count": (1 if cfd_rt0 is not None else len(u_pts) if tier.startswith("Tier 2") else 0),
        "fit_speed_range_ms": [float(u_arr.min()), float(u_arr.max())],
        "extrapolated_at_U0": bool(U0 < u_arr.min() or U0 > u_arr.max()),
        "source": source,
        "tier": tier,
    }


def _collect_steady_maneuvering_cfd_points(
    work_dir: Optional[Path],
    *,
    include_coupled: bool = False,
) -> Any:
    """Scan ``<work_dir>_studies/*/*/post/resistance_results.json`` (and ``<work_dir>/post/resistance_results.json``)
    for solved steady Static-Drift (``drift_deg != 0``), Steady Rotating-Arm MRF (``yaw_rate_r_prime != 0``),
    coupled Oblique-Turning (``drift_deg != 0`` & ``r_prime != 0``), and Heeled (``heel_deg != 0``) full-domain CFD runs.
    """
    drift_pts: List[Dict[str, float]] = []
    rot_pts: List[Dict[str, float]] = []
    coupled_vr_pts: List[Dict[str, float]] = []
    heel_pts: List[Dict[str, float]] = []
    if work_dir is None:
        return (drift_pts, rot_pts, coupled_vr_pts, heel_pts) if include_coupled else (drift_pts, rot_pts)

    cand_files: List[Path] = []
    main_res = Path(work_dir) / "post" / "resistance_results.json"
    if main_res.is_file():
        cand_files.append(main_res)
    st_root = st_mod.study_root(work_dir)
    if st_root.is_dir():
        cand_files.extend(sorted(st_root.glob("*/*/post/resistance_results.json")))

    for rf in cand_files:
        try:
            r = json.loads(rf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if (r.get("symmetry") or {}).get("domain") != "full":
            continue
        hyd = r.get("hydrostatics") or {}
        sp = r.get("speed") or {}
        L_m = float(hyd.get("LWL") or 0.0)
        U_m = float(sp.get("V") or 0.0)
        rho_m = float(((r.get("fluids") or {}).get("water") or {}).get("rho") or 998.2)
        if L_m <= 0.0 or U_m <= 0.0:
            continue

        hp_file = rf.parent.parent / "hydro" / "hull_params.json"
        hp = json.loads(hp_file.read_text(encoding="utf-8")) if hp_file.is_file() else {}
        ba = hp.get("baseline_adjustment") or {}
        drift_deg = float(ba.get("drift_deg") or 0.0)
        heel_deg = float(ba.get("heel_deg") if ba.get("heel_deg") is not None else (hp.get("heel_deg") or 0.0))
        R_att = np.asarray(ba.get("attitude_matrix_3x3") or np.eye(3), dtype=float)

        man_file = rf.parent.parent / "solver" / "solver_manifest.json"
        man = json.loads(man_file.read_text(encoding="utf-8")) if man_file.is_file() else {}
        rot_info = man.get("rotating_arm_mrf") or r.get("rotating_arm_mrf") or {}
        r_prime = float(rot_info.get("r_prime") or 0.0)

        if abs(drift_deg) <= 1e-6 and abs(r_prime) <= 1e-6 and abs(heel_deg) <= 1e-6:
            continue

        fl = r.get("fluent") or {}
        f_water = fl.get("F_water_6dof_about_co") or {}
        if f_water.get("F_cfd_N") and f_water.get("M_cfd_Nm"):
            F_cfd = np.asarray(f_water["F_cfd_N"], dtype=float)
            M_cfd = np.asarray(f_water["M_cfd_Nm"], dtype=float)
        else:
            fp = np.asarray(fl.get("F_pressure_water") or fl.get("F_pressure") or [0.0, 0.0, 0.0], dtype=float)
            fv = np.asarray(fl.get("F_viscous_water") or fl.get("F_viscous") or [0.0, 0.0, 0.0], dtype=float)
            F_cfd = fp + fv
            M_cfd = np.array(
                [
                    float(fl.get("M_roll_total") or 0.0),
                    float(fl.get("M_pitch_total") or 0.0),
                    float(fl.get("M_yaw_total") or 0.0),
                ],
                dtype=float,
            )

        F_b = cfd_vec_to_fossen(F_cfd, R_att)
        M_b = cfd_vec_to_fossen(M_cfd, R_att)

        q_f = 0.5 * rho_m * (L_m ** 2) * (U_m ** 2)
        q_m = 0.5 * rho_m * (L_m ** 3) * (U_m ** 2)
        Y_p = float(F_b[1]) / max(q_f, 1e-12)
        K_p = float(M_b[0]) / max(q_m, 1e-12)
        N_p = float(M_b[2]) / max(q_m, 1e-12)

        vol_m = float(hyd.get("VOLM") or 0.0)
        m_prime = (rho_m * vol_m) / max(0.5 * rho_m * (L_m ** 3), 1e-12)
        Y_hydro_p = Y_p + (m_prime * r_prime if (abs(r_prime) > 1e-6 and not rot_info.get("centrifugal_buoyancy_removed")) else 0.0)
        v_prime = -math.sin(math.radians(drift_deg))
        phi_rad = math.radians(heel_deg)

        if abs(drift_deg) > 1e-6 and abs(r_prime) <= 1e-6 and abs(heel_deg) <= 1e-6:
            drift_pts.append({"drift_deg": drift_deg, "v_prime": v_prime, "Y_prime": Y_p, "N_prime": N_p, "K_prime": K_p})
        elif abs(r_prime) > 1e-6 and abs(drift_deg) <= 1e-6 and abs(heel_deg) <= 1e-6:
            rot_pts.append({"r_prime": r_prime, "Y_prime": Y_hydro_p, "N_prime": N_p, "K_prime": K_p})
        elif abs(drift_deg) > 1e-6 and abs(r_prime) > 1e-6:
            coupled_vr_pts.append(
                {
                    "drift_deg": drift_deg,
                    "v_prime": v_prime,
                    "r_prime": r_prime,
                    "phi_rad": phi_rad,
                    "Y_prime": Y_hydro_p,
                    "N_prime": N_p,
                    "K_prime": K_p,
                }
            )
        elif abs(heel_deg) > 1e-6:
            heel_pts.append(
                {
                    "heel_deg": heel_deg,
                    "phi_rad": phi_rad,
                    "v_prime": v_prime,
                    "Y_prime": Y_hydro_p,
                    "N_prime": N_p,
                    "K_prime": K_p,
                }
            )

    if include_coupled:
        return drift_pts, rot_pts, coupled_vr_pts, heel_pts
    return drift_pts, rot_pts


# --------------------------------------------------------------------------------------
# Propulsor & Rudder Actuator Extraction
# --------------------------------------------------------------------------------------
def _extract_propulsor_and_rudder(
    cfg: dict,
    hyd: Dict[str, Any],
    U0: float,
    R_T_U0: float,
    rho: float,
    L: float,
    T: float,
    cfd_res: Optional[Dict[str, Any]],
    blade_snap: Optional[Dict[str, Any]],
    scale_length_fac: float,
    model_scale_ratio: float = 1.0,
    blade_inputs: Optional[Dict[str, Any]] = None,
    *,
    x_mid_cfd: float = 0.0,
    y_mid_cfd: float = 0.0,
    z_wl_cfd: float = 0.0,
    n_hulls: int = 1,
    y_demi_m: float = 0.0,
    is_submerged: bool = False,
) -> Dict[str, Any]:
    """Extract quadratic K_T(J), K_Q(J), (1-t), w_T, shaft coordinates, CPP servo/combinator specs, and MMG rudder derivatives."""
    p_cfg = (cfg or {}).get("propeller") or {}
    r_cfg = (cfg or {}).get("rudder") or {}
    ow_cfg = p_cfg.get("open_water") or {}
    b_in: Dict[str, Any] = {**(blade_inputs or {}), **((blade_snap or {}).get("inputs") or {})}
    arr_str = str(b_in.get("arrangement") or p_cfg.get("arrangement") or "single").strip().lower()
    raw_n_prop = int(p_cfg.get("n_propellers") or b_in.get("n_propellers") or 0)
    if raw_n_prop >= 1:
        n_prop = int(np.clip(raw_n_prop, 1, 4))
    elif arr_str.startswith("quad"):
        n_prop = 4
    elif arr_str.startswith("tri"):
        n_prop = 3
    elif arr_str.startswith("twin") or int(n_hulls) == 2:
        n_prop = 2
    else:
        n_prop = 1
    is_twin = n_prop >= 2

    has_explicit_D = p_cfg.get("diameter") is not None
    D_raw = float(p_cfg.get("diameter") or (0.62 * T / max(scale_length_fac, 1e-9)))
    D = D_raw * scale_length_fac
    if b_in.get("D_m") is not None and float(b_in["D_m"]) > 0.0:
        b_d = float(b_in["D_m"])
        if 0.015 * L <= b_d <= 0.25 * L:
            D = b_d
            has_explicit_D = True
    d_hi = (1.15 * T) if has_explicit_D else (0.85 * T)
    D = float(np.clip(D, 0.015 * L if has_explicit_D else 0.018 * L, max(d_hi, 0.02 * L)))

    # Subtract [x_mid_cfd, y_mid_cfd, z_wl_cfd] when CAD coordinates are supplied so arbitrary AP [0, L] or keel z=0 origins
    # map strictly onto the midship-waterline CO body frame!
    placement_auto = str(p_cfg.get("placement") or "auto").strip().lower() == "auto"
    if p_cfg.get("x") is not None:
        x_rel_cfd = (float(p_cfg["x"]) - float(x_mid_cfd)) * scale_length_fac
    else:
        x_rel_cfd = 0.48 * L
    has_explicit_y = (p_cfg.get("y") is not None) and (not placement_auto or abs(float(p_cfg["y"])) > 1e-6)
    if has_explicit_y:
        y_rel_cfd = (float(p_cfg["y"]) - float(y_mid_cfd)) * scale_length_fac
    elif n_hulls >= 2 and y_demi_m > 1e-4:
        y_rel_cfd = float(y_demi_m)  # Place multihull shafts directly on demihull centerlines (never in air tunnel!)
    else:
        y_rel_cfd = (0.14 * float(hyd.get("BWL") or 0.0) * scale_length_fac) if is_twin else 0.0
    if p_cfg.get("z") is not None:
        z_rel_cfd = (float(p_cfg["z"]) - float(z_wl_cfd)) * scale_length_fac
    else:
        z_rel_cfd = 0.0 if is_submerged else (-0.62 * T)
    r_p_b = cfd_vec_to_fossen([x_rel_cfd, y_rel_cfd, z_rel_cfd])  # x_p < 0 aft, z_p > 0 below WL
    if r_p_b[0] > -0.15 * L:
        r_p_b[0] = -0.48 * L
    if not is_submerged and r_p_b[2] < 0.15 * T:
        r_p_b[2] = 0.62 * T

    # Wake fraction w_T & thrust deduction t
    hl = (cfd_res or {}).get("headline") or {}
    sp_res = hl.get("self_propulsion") or {}
    nw_res = hl.get("nominal_wake") or {}
    cb = float(hyd.get("CB") or 0.55)
    w_T = float(
        sp_res.get("w_T")
        if sp_res.get("w_T") is not None
        else (nw_res.get("w_nominal") if nw_res.get("w_nominal") is not None else (0.50 * cb - 0.05 if not is_twin else 0.30 * cb))
    )
    t_ded = float(sp_res.get("t") if sp_res.get("t") is not None else (0.60 * w_T * (1.0 + 0.67 * w_T) if not is_twin else 0.14))
    w_T = float(np.clip(w_T, 0.02, 0.55))
    t_ded = float(np.clip(t_ded, 0.02, 0.38))

    # Fit K_T(J) = a0 + a1*J + a2*J^2 and K_Q(J) = b0 + b1*J + b2*J^2
    prop_source = "Wageningen B-Series Polynomial"
    J_arr, KT_arr, KQ_arr = None, None, None
    ow_data = (blade_snap or {}).get("open_water") or {}
    if ow_data.get("J") and ow_data.get("KT") and len(ow_data["J"]) >= 4:
        J_arr = np.asarray(ow_data["J"], dtype=float)
        KT_arr = np.asarray(ow_data["KT"], dtype=float)
        kq10 = ow_data.get("KQ10") or ow_data.get("ten_KQ")
        KQ_arr = 0.1 * np.asarray(kq10, dtype=float) if kq10 else 0.045 * np.maximum(KT_arr, 0.05)
        prop_source = "3D Propulsor Open-Water MRF + BEM" if ow_data.get("rans_point") else "3D Wake-Adapted Morino BEM"
    else:
        Z_b = int(ow_cfg.get("Z") or 4)
        ae_a0 = float(ow_cfg.get("AE_A0") or 0.55)
        p_over_d = float(ow_cfg.get("P_D") or 0.95)
        ow_obj = prop_mod.bseries(Z_b, ae_a0, p_over_d)
        pos_m = ow_obj.KT > 0.0
        J_arr = ow_obj.J[pos_m]
        KT_arr = ow_obj.KT[pos_m]
        KQ_arr = ow_obj.KQ[pos_m]

    kt_poly = np.polyfit(J_arr, KT_arr, 2)  # [a2, a1, a0]
    kq_poly = np.polyfit(J_arr, KQ_arr, 2)
    kt_a0, kt_a1, kt_a2 = float(kt_poly[2]), float(kt_poly[1]), float(kt_poly[0])
    kq_b0, kq_b1, kq_b2 = float(kq_poly[2]), float(kq_poly[1]), float(kq_poly[0])

    # SOLAS II-1 Reg. 29.3.2 steering rate: 65 deg in 28 s = 2.3214 deg/s at full scale;
    # Froude-scaled by sqrt(lambda) when evaluating in model-scale mode!
    if scale_length_fac > 1.0001 or L >= 25.0:
        lam_rud = 1.0
    elif float(model_scale_ratio) > 1.05:
        lam_rud = float(model_scale_ratio)
    else:
        lam_rud = max(100.0 / max(L, 0.1), 1.0)
    delta_rate_max_deg_s = (65.0 / 28.0) * math.sqrt(lam_rud)

    # Solve nominal self-propulsion shaft rate n0 [rev/s] at U0 (or realistic marine bollard shaft rate when U0 -> 0!)
    VA0 = U0 * (1.0 - w_T)
    if U0 >= 0.05 and R_T_U0 > 1e-6:
        c_quad = n_prop * (1.0 - t_ded) * rho * (D ** 4)
        qa = c_quad * kt_a0
        qb = c_quad * kt_a1 * (VA0 / max(D, 1e-6))
        qc = c_quad * kt_a2 * ((VA0 / max(D, 1e-6)) ** 2) - R_T_U0
        disc_n = max(0.0, qb * qb - 4.0 * qa * qc)
        n0_rps = (-qb + math.sqrt(disc_n)) / max(2.0 * qa, 1e-12)
        n0_rps = max(n0_rps, 0.15)
    else:
        rpm_cfg_val = p_cfg.get("rpm") or b_in.get("rpm") or b_in.get("shaft_rpm")
        if rpm_cfg_val is not None and float(rpm_cfg_val) > 1.0:
            n0_rps = float(rpm_cfg_val) / 60.0
        else:
            # Nominal marine bollard tip-speed ~15.5 m/s full-scale, Froude-scaled when in model mode
            v_tip_bollard = 15.5 / math.sqrt(max(lam_rud, 1.0))
            n0_rps = max(v_tip_bollard / max(math.pi * D, 1e-4), 0.25)
    J0 = VA0 / max(n0_rps * D, 1e-9)
    KT0 = max(kt_a0 + kt_a1 * J0 + kt_a2 * (J0 ** 2), 0.05 * kt_a0)
    KQ0 = max(kq_b0 + kq_b1 * J0 + kq_b2 * (J0 ** 2), 0.05 * kq_b0)

    # Rudder Allocation (Studio 3 coupled slipstream polar, explicit cfg['rudder'] override, or ITTC/Fujii MMG baseline)
    rud_snap = (blade_snap or {}).get("rudder") or {}
    x_R = min(float(r_p_b[0]) - 0.32 * D, -0.475 * L)
    z_R = float(np.clip(float(r_p_b[2]), 0.30 * T, 0.78 * T))
    t_R = float(np.clip(0.38 - 0.28 * cb, 0.14, 0.29))
    a_H = float(np.clip(0.31 * cb, 0.12, 0.34))
    x_H = -0.43 * L
    epsilon_wake = 1.09
    w_R = float(np.clip(1.0 - min(epsilon_wake * (1.0 - w_T), 0.96), 0.02, 0.50))
    kappa_slip = round(0.60 / epsilon_wake, 4)
    gamma_R = float(np.clip(0.32 + 0.20 * cb, 0.36, 0.52))

    rud_mode_cfg = str(r_cfg.get("mode") or r_cfg.get("type") or rud_snap.get("mode") or "spade").strip().lower()
    n_rudders = int(r_cfg.get("n_rudders") or (2 if is_twin else 1))
    aspect_geom = float(r_cfg.get("aspect_ratio") or 1.75)
    has_rud_override = any(r_cfg.get(k) is not None for k in ("area_m2", "A_R_over_LT", "aspect_ratio", "mode", "type", "n_rudders"))
    A0_disk = 0.25 * math.pi * (D ** 2)
    T_bollard_one = max(kt_a0, 0.14) * rho * (n0_rps ** 2) * (D ** 4)
    T_per_shaft = (R_T_U0 / max((1.0 - t_ded) * n_prop, 1e-6)) if (U0 >= 0.05 and R_T_U0 > 1e-6) else T_bollard_one

    if rud_snap.get("enabled") and rud_snap.get("helm_deg") and rud_snap.get("fy_kN") and not has_rud_override:
        h_deg = np.asarray(rud_snap["helm_deg"], dtype=float)
        fy_N = 1000.0 * np.asarray(rud_snap["fy_kN"], dtype=float)
        dfx_N = 1000.0 * np.asarray(rud_snap.get("dfx_kN") or np.zeros_like(h_deg), dtype=float)
        b_D = float(((blade_snap or {}).get("inputs") or {}).get("D_m") or D)
        u_snap = max(float(((blade_snap or {}).get("inputs") or {}).get("ship_speed_kn") or (U0 / 0.514444)) * 0.514444, 0.25)
        f_scale_rud = ((D / max(b_D, 1e-6)) ** 2) * ((max(U0, 0.25) / u_snap) ** 2)
        if U0 >= 0.05 and abs(f_scale_rud - 1.0) > 0.35:
            fy_N = fy_N * f_scale_rud
            dfx_N = dfx_N * f_scale_rud
        lin_mask = np.abs(h_deg) <= 15.0
        slope_mag = abs(float(np.polyfit(np.radians(h_deg[lin_mask]), fy_N[lin_mask], 1)[0]))
        Y_delta_bare = -slope_mag
        dfx0 = float(np.interp(0.0, h_deg, dfx_N))
        d_rad2 = np.radians(h_deg) ** 2
        X_dd_raw = float(np.sum((dfx_N - dfx0) * d_rad2) / max(np.sum(d_rad2 ** 2), 1e-12))
        X_dd = (1.0 - t_R) * min(X_dd_raw, -0.08 * slope_mag)
        A_rudder = float(rud_snap.get("area_m2") or (0.018 * L * T))
        stall_deg = float(rud_snap.get("stall_deg") or 25.0)
        dCL_da = (6.13 * aspect_geom) / (aspect_geom + 2.25)
        rud_source = f"3D Slipstream Rudder ({rud_snap.get('mode', 'spade')})"
    else:
        base_ar_lt = 0.0175 * (1.15 if is_twin else 1.0)
        ar_over_lt = float(r_cfg["A_R_over_LT"]) if r_cfg.get("A_R_over_LT") is not None else base_ar_lt
        if r_cfg.get("area_m2") is not None:
            A_rudder = float(r_cfg["area_m2"])
        elif r_cfg.get("A_R_over_LT") is not None:
            A_rudder = max(ar_over_lt * L * T, 1e-4) * (1.12 if (n_rudders >= 2 and not is_twin) else 1.0)
        else:
            A_rudder = max(ar_over_lt * L * T, 0.00105 * (L ** 2)) * (1.12 if (n_rudders >= 2 and not is_twin) else 1.0)
        dCL_da = (6.13 * aspect_geom) / (aspect_geom + 2.25)
        if "flap" in rud_mode_cfg or "becker" in rud_mode_cfg or "high_lift" in rud_mode_cfg:
            dCL_da *= 1.38
            stall_deg = 32.5
            rud_lbl = "High-Lift Flap Rudder"
        elif "nozzle" in rud_mode_cfg or "kort" in rud_mode_cfg:
            dCL_da *= 1.42
            stall_deg = 30.0
            rud_lbl = "Steerable Kort Nozzle"
        elif "twist" in rud_mode_cfg or "costa" in rud_mode_cfg:
            dCL_da *= 1.06
            stall_deg = 28.5
            rud_lbl = "Twisted-LE Costa Rudder"
        else:
            stall_deg = 27.5
            rud_lbl = "ITTC / Fujii Slipstream Spade Rudder Baseline"
        v_r0 = U0 * (1.0 - w_R)
        v_jet_inc = math.sqrt(v_r0 ** 2 + (2.0 * max(T_per_shaft, 0.0)) / max(rho * A0_disk, 1e-9)) - v_r0
        v_slip = max(v_r0 + 2.0 * kappa_slip * v_jet_inc * 0.82, 0.25)
        eta_rud_span = float(np.clip(D / max(math.sqrt(A_rudder * 1.80), 1e-6), 0.55, 0.92))
        q_rud = 0.5 * rho * (eta_rud_span * (v_slip ** 2) + (1.0 - eta_rud_span) * (v_r0 ** 2))
        Y_delta_bare = -q_rud * A_rudder * dCL_da
        X_dd = -(1.0 - t_R) * 0.34 * abs(Y_delta_bare)
        rud_source = f"{rud_lbl} (Auto-Sized)" if has_rud_override else rud_lbl

    Y_delta = (1.0 + a_H) * Y_delta_bare
    N_delta = (x_R + a_H * x_H) * Y_delta_bare
    z_H_rud = 0.40 * T
    K_delta = -(z_R + a_H * z_H_rud) * Y_delta_bare
    # Store reference q_rud_0 so dynamic simulations evaluate instantaneous slipstream jet q_rud(u, n) even when U0 == 0!
    v_r0_ref = U0 * (1.0 - w_R)
    v_jet0_ref = math.sqrt(v_r0_ref ** 2 + (2.0 * max(T_per_shaft, 0.0)) / max(rho * A0_disk, 1e-9)) - v_r0_ref
    v_slip0_ref = max(v_r0_ref + 2.0 * kappa_slip * v_jet0_ref * 0.82, 0.25)
    eta_span_ref = float(np.clip(D / max(math.sqrt(max(A_rudder, 1e-6) * 1.80), 1e-6), 0.55, 0.92))
    q_rud_ref = max(0.5 * rho * (eta_span_ref * (v_slip0_ref ** 2) + (1.0 - eta_span_ref) * (v_r0_ref ** 2)), 1.0)

    cpp_blk: Dict[str, Any] = (
        (blade_snap or {}).get("cpp_workflow")
        or (blade_snap or {}).get("cpp")
        or (blade_snap or {}).get("cpp_combinator")
        or {}
    )
    if not isinstance(cpp_blk, dict):
        cpp_blk = {}
    kind_raw = str(b_in.get("kind") or p_cfg.get("kind") or "").strip().lower()
    is_cpp = bool(
        kind_raw == "cpp"
        or b_in.get("enable_cpp")
        or cpp_blk.get("available")
        or cpp_blk.get("enabled")
        or cpp_blk.get("combinator")
        or cpp_blk.get("combinator_curve")
        or cpp_blk.get("combinator_sweep")
        or cpp_blk.get("rpm_combinator")
    )
    propulsor_kind = "cpp" if is_cpp else (kind_raw if kind_raw in ("fpp", "ducted", "pod", "pumpjet") else "fpp")

    p_d_ref = float(
        b_in.get("P_D")
        or (blade_snap or {}).get("P_D_07")
        or ow_cfg.get("P_D")
        or max(0.88 * (-kt_a0 / min(kt_a1, -0.18)), 0.72)
    )
    phi_07_design_deg = math.degrees(math.atan(float(np.clip(p_d_ref, 0.50, 1.65)) / (0.7 * math.pi)))

    servo_blk = cpp_blk.get("servo") or cpp_blk.get("spindle_clearance") or {}
    if not isinstance(servo_blk, dict):
        servo_blk = {}
    slew_ship_raw = (
        b_in.get("cpp_slew_time_s")
        or b_in.get("cpp_reversal_time_s")
        or cpp_blk.get("reversal_time_s")
        or servo_blk.get("reversal_time_s")
        or servo_blk.get("slew_time_s")
        or p_cfg.get("cpp_slew_time_s")
        or 15.0
    )
    cpp_slew_ship_s = float(np.clip(float(slew_ship_raw), 2.0, 90.0))
    cpp_slew_time_s = cpp_slew_ship_s / math.sqrt(lam_rud)

    ahead_raw = (
        b_in.get("cpp_ahead_pitch_deg")
        if b_in.get("cpp_ahead_pitch_deg") is not None
        else (p_cfg.get("cpp_ahead_pitch_deg") if p_cfg.get("cpp_ahead_pitch_deg") is not None else 0.0)
    )
    cpp_ahead_pitch_deg = float(ahead_raw)

    ast_raw = (
        b_in.get("cpp_astern_max_deg")
        if b_in.get("cpp_astern_max_deg") is not None
        else (
            b_in.get("cpp_astern_pitch_deg")
            if b_in.get("cpp_astern_pitch_deg") is not None
            else (
                cpp_blk.get("pitch_min_deg")
                if cpp_blk.get("pitch_min_deg") is not None
                else (
                    servo_blk.get("pitch_min_deg")
                    if servo_blk.get("pitch_min_deg") is not None
                    else p_cfg.get("cpp_astern_pitch_deg")
                )
            )
        )
    )
    cpp_astern_pitch_deg = -abs(float(ast_raw)) if (ast_raw is not None and abs(float(ast_raw)) > 1e-6) else -26.0

    cpp_mode_raw = str(
        b_in.get("cpp_control_mode")
        or b_in.get("cpp_mode")
        or cpp_blk.get("control_mode")
        or p_cfg.get("cpp_mode")
        or "combinator"
    ).strip().lower()
    cpp_mode_default = "pto_constant_rpm" if ("pto" in cpp_mode_raw or "constant" in cpp_mode_raw) else "combinator"

    comb_src = cpp_blk.get("combinator") or cpp_blk.get("combinator_curve") or cpp_blk.get("combinator_sweep") or cpp_blk
    cpp_combinator_sched: Optional[Dict[str, List[float]]] = None
    if isinstance(comb_src, dict):
        v_raw_c = comb_src.get("V_s_kn") or comb_src.get("V_kn")
        n_raw_c = comb_src.get("N_rpm") or comb_src.get("rpm_combinator")
        dp_raw_c = comb_src.get("delta_phi_combinator_deg") or comb_src.get("delta_phi_deg")
        if v_raw_c and n_raw_c and dp_raw_c:
            try:
                v_kn_c = [round(float(x), 4) for x in v_raw_c]
                n_rpm_c = [round(float(x), 3) for x in n_raw_c]
                dphi_c = [round(float(x), 4) for x in dp_raw_c]
                if len(v_kn_c) >= 2 and len(v_kn_c) == len(n_rpm_c) == len(dphi_c):
                    cpp_combinator_sched = {"V_s_kn": v_kn_c, "N_rpm": n_rpm_c, "delta_phi_deg": dphi_c}
            except Exception:
                cpp_combinator_sched = None

    return {
        "propeller_source": prop_source,
        "rudder_source": rud_source,
        "is_cpp": is_cpp,
        "propulsor_kind": propulsor_kind,
        "phi_07_design_deg": round(phi_07_design_deg, 3),
        "cpp_mode": cpp_mode_default,
        "cpp_slew_time_s": round(cpp_slew_time_s, 4),
        "cpp_slew_ship_s": round(cpp_slew_ship_s, 3),
        "cpp_ahead_pitch_deg": round(cpp_ahead_pitch_deg, 3),
        "cpp_astern_pitch_deg": round(cpp_astern_pitch_deg, 3),
        "cpp_combinator": cpp_combinator_sched,
        "n_propellers": n_prop,
        "D_m": round(D, 5),
        "x_p_m": round(float(r_p_b[0]), 5),
        "y_p_m": round(float(r_p_b[1]), 5),
        "z_p_m": round(float(r_p_b[2]), 5),
        "t_deduction": round(t_ded, 5),
        "w_wake": round(w_T, 5),
        "n0_rps": round(n0_rps, 5),
        "n0_rpm": round(60.0 * n0_rps, 2),
        "J0": round(J0, 5),
        "KT0": round(KT0, 5),
        "KQ0": round(KQ0, 6),
        "KT_poly": [round(kt_a0, 6), round(kt_a1, 6), round(kt_a2, 6)],
        "KQ_poly": [round(kq_b0, 6), round(kq_b1, 6), round(kq_b2, 6)],
        "A_rudder_m2": round(A_rudder, 5),
        "A_R_over_LT": round(A_rudder / max(L * T, 1e-6), 5),
        "rudder_aspect_ratio": round(aspect_geom, 3),
        "rudder_mode": rud_mode_cfg,
        "n_rudders": n_rudders,
        "q_rud_ref_Pa": round(q_rud_ref, 3),
        "x_R_m": round(x_R, 5),
        "z_R_m": round(z_R, 5),
        "t_R": round(t_R, 4),
        "a_H": round(a_H, 4),
        "x_H_m": round(x_H, 5),
        "x_H_prime": round(x_H / max(L, 1e-6), 4),
        "w_R": round(w_R, 5),
        "epsilon_wake": round(epsilon_wake, 4),
        "kappa_slip": round(kappa_slip, 4),
        "gamma_R": round(gamma_R, 4),
        "gamma_R_windward": round(min(gamma_R * 1.32, 0.68), 4),
        "gamma_R_leeward": round(max(gamma_R * 0.72, 0.24), 4),
        "Y_delta_N_rad": Y_delta,
        "N_delta_Nm_rad": N_delta,
        "K_delta_Nm_rad": K_delta,
        "X_deltadelta_N_rad2": X_dd,
        "delta_max_deg": 35.0,
        "delta_stall_deg": round(stall_deg, 2),
        "delta_rate_max_deg_s": round(delta_rate_max_deg_s, 3),
    }


# --------------------------------------------------------------------------------------
# Asymmetric Twin-Screw MMG Propulsor/Rudder & Nomoto / IMO MSC.137(76) Verifier
# --------------------------------------------------------------------------------------
def _eval_asymmetric_twin_mmg_forces(
    ur: float,
    vr: float,
    r_y: float,
    delta: float,
    n_cmd: float,
    p_cmd: float,
    act: Dict[str, Any],
    U0: float,
    L: float,
    B: float,
    rho: float,
    *,
    twin_diff_rpm_pct: float = 0.0,
    single_rudder_jam: bool = False,
) -> Tuple[float, float, float, float, float, float]:
    """Evaluate Yasukawa & Yoshimura (2015) MMG propeller + rudder 4-DOF forces ``(X, Y, K, N, n_port, n_stbd)``
    with windward/leeward twin-screw wake & rudder flow-straightening asymmetry (``gamma_R_windward`` vs ``gamma_R_leeward``)
    and optional twin-shaft differential thrust ``twin_diff_rpm_pct`` (+% boosts port shaft, turns bow starboard +N).
    """
    n_prop = int(act["n_propellers"])
    n0 = max(float(act["n0_rps"]), 1e-4)
    D_p = float(act["D_m"])
    t_ded = float(act["t_deduction"])
    w_wake = float(act["w_wake"])
    kt_poly = act["KT_poly"]
    kq_poly = act["KQ_poly"]
    x_R = float(act["x_R_m"])
    Y_d = float(act["Y_delta_N_rad"])
    N_d = float(act["N_delta_Nm_rad"])
    K_d = float(act["K_delta_Nm_rad"])
    X_dd = float(act["X_deltadelta_N_rad2"])
    gam_mid = float(act.get("gamma_R") or 0.42)
    gam_wind = float(act.get("gamma_R_windward") or min(gam_mid * 1.32, 0.68))
    gam_lee = float(act.get("gamma_R_leeward") or max(gam_mid * 0.72, 0.24))
    stall_rad = math.radians(float(act["delta_stall_deg"]))
    w_R = float(act.get("w_R") or w_wake)
    kappa_slip = float(act.get("kappa_slip") or 0.55)
    A_rud_tot = max(float(act.get("A_rudder_m2") or (0.018 * L * (0.05 * L))), 1e-6)
    eta_span = float(np.clip(D_p / max(math.sqrt(A_rud_tot * 1.80), 1e-6), 0.55, 0.92))
    A0_disk = 0.25 * math.pi * (D_p ** 2)
    q_rud_ref = float(act.get("q_rud_ref_Pa") or 0.0)
    if q_rud_ref <= 1.0:
        t_ref_0, _, _ = wageningen_4quadrant_thrust_torque(U0, n0, D_p, rho, w_wake, kt_poly, kq_poly, pitch_norm=1.0)
        vr0 = max(U0, 0.0) * (1.0 - w_R)
        vj0 = math.sqrt(vr0 ** 2 + (2.0 * max(t_ref_0, 0.0)) / max(rho * A0_disk, 1e-9)) - vr0
        vs0 = max(vr0 + 2.0 * kappa_slip * vj0 * 0.82, 0.25)
        q_rud_ref = max(0.5 * rho * (eta_span * (vs0 ** 2) + (1.0 - eta_span) * (vr0 ** 2)), 1.0)

    def _slipstream_q_ratio(u_loc: float, t_shaft: float) -> float:
        vr_i = max(u_loc, 0.0) * (1.0 - w_R)
        if t_shaft > 0.0:
            vj_i = math.sqrt(vr_i ** 2 + (2.0 * t_shaft) / max(rho * A0_disk, 1e-9)) - vr_i
            vs_i = vr_i + 2.0 * kappa_slip * vj_i * 0.82
            q_i = 0.5 * rho * (eta_span * (vs_i ** 2) + (1.0 - eta_span) * (vr_i ** 2))
        else:
            q_i = 0.22 * 0.5 * rho * (vr_i ** 2)
        return float(np.clip(q_i / q_rud_ref, 0.0, 2.5))

    # Local lateral velocity of stern at rudder/propeller plane: v_stern < 0 in starboard turn (stern swings port)
    v_stern = vr + x_R * r_y
    v_axial_floor = max(0.20 * U0, 0.15 * n0 * D_p, 0.10)
    drift_stern = math.atan2(-v_stern, max(ur, v_axial_floor))
    asym_s = math.tanh(drift_stern / 0.14)  # > 0 when stern swings port (port side is windward, stbd is leeward)

    if n_prop >= 2:
        y_arm = abs(float(act.get("y_p_m") or 0.0))
        if y_arm < 0.04 * B:
            y_arm = 0.22 * B
        diff_f = float(np.clip(0.01 * float(twin_diff_rpm_pct), -1.75, 1.75))
        n_port = float(np.clip(n_cmd * (1.0 + diff_f), -0.92 * n_cmd, 1.55 * n_cmd))
        n_stbd = float(np.clip(n_cmd * (1.0 - diff_f), -0.92 * n_cmd, 1.55 * n_cmd))
        u_port = ur + y_arm * r_y
        u_stbd = ur - y_arm * r_y
        w_port = float(np.clip(w_wake * (1.0 - 0.28 * asym_s), 0.01, 0.62))
        w_stbd = float(np.clip(w_wake * (1.0 + 0.28 * asym_s), 0.01, 0.62))

        T_port, _, _ = wageningen_4quadrant_thrust_torque(
            u_port, n_port, D_p, rho, w_port, kt_poly, kq_poly, pitch_norm=p_cmd
        )
        T_stbd, _, _ = wageningen_4quadrant_thrust_torque(
            u_stbd, n_stbd, D_p, rho, w_stbd, kt_poly, kq_poly, pitch_norm=p_cmd
        )
        if n_prop == 3:
            T_ctr, _, _ = wageningen_4quadrant_thrust_torque(
                ur, n_cmd, D_p, rho, w_wake, kt_poly, kq_poly, pitch_norm=p_cmd
            )
            X_prop = (1.0 - t_ded) * (T_port + T_ctr + T_stbd)
            N_prop = (1.0 - t_ded) * y_arm * (T_port - T_stbd)
        else:
            pair_mult = 0.5 * float(n_prop)
            X_prop = (1.0 - t_ded) * pair_mult * (T_port + T_stbd)
            N_prop = (1.0 - t_ded) * pair_mult * y_arm * (T_port - T_stbd)

        gam_port = 0.5 * (gam_wind + gam_lee) + 0.5 * (gam_wind - gam_lee) * asym_s
        gam_stbd = 0.5 * (gam_wind + gam_lee) - 0.5 * (gam_wind - gam_lee) * asym_s
        delta_port = 0.0 if single_rudder_jam else delta
        b_port = delta_port - gam_port * drift_stern
        b_stbd = delta - gam_stbd * drift_stern

        def _rud_side(b_ang: float, u_sh: float, t_sh: float) -> Tuple[float, float, float]:
            ab = abs(b_ang)
            sf = 1.0 - 0.14 * min(ab / max(stall_rad, 0.1), 1.3) ** 3 if ab <= stall_rad else 0.86 * (stall_rad / ab)
            uf = _slipstream_q_ratio(u_sh, t_sh)
            return b_ang, sf, uf

        bp1, sf1, uf1 = _rud_side(b_port, u_port, T_port)
        bp2, sf2, uf2 = _rud_side(b_stbd, u_stbd, T_stbd)
        if single_rudder_jam:
            uf2 = _slipstream_q_ratio(u_stbd, 0.0) * 0.22
        X_rud = 0.5 * X_dd * ((bp1 ** 2) * uf1 + (bp2 ** 2) * uf2)
        eff_lat = 0.5 * (bp1 * sf1 * uf1 + bp2 * sf2 * uf2)
        Y_rud = Y_d * eff_lat
        K_rud = K_d * eff_lat
        N_rud = N_d * eff_lat
        return X_prop + X_rud, Y_rud, K_rud, N_prop + N_rud, n_port, n_stbd

    # Single-screw centerline evaluation with instantaneous propeller slipstream velocity (valid down to U0 = 0 bollard!)
    T_one, _, _ = wageningen_4quadrant_thrust_torque(ur, n_cmd, D_p, rho, w_wake, kt_poly, kq_poly, pitch_norm=p_cmd)
    X_prop = (1.0 - t_ded) * T_one
    gam_eff = gam_mid + 0.12 * (gam_wind - gam_lee) * asym_s
    beta_R = delta - gam_eff * drift_stern
    abs_b = abs(beta_R)
    stall_f = 1.0 - 0.14 * min(abs_b / max(stall_rad, 0.1), 1.3) ** 3 if abs_b <= stall_rad else 0.86 * (stall_rad / abs_b)
    u_rud_fac = _slipstream_q_ratio(ur, T_one)
    return (
        X_prop + X_dd * (beta_R ** 2) * u_rud_fac,
        Y_d * beta_R * stall_f * u_rud_fac,
        K_d * beta_R * stall_f * u_rud_fac,
        N_d * beta_R * stall_f * u_rud_fac,
        n_cmd,
        n_cmd,
    )


def _compute_nomoto_and_imo_maneuvers(
    M_RB: np.ndarray,
    M_A0: np.ndarray,
    D_L: np.ndarray,
    G: np.ndarray,
    gz_poly: Sequence[float],
    surge_fit: Dict[str, Any],
    stations: List[Dict[str, float]],
    cf_scale: float,
    d44_quad: float,
    act: Dict[str, Any],
    U0: float,
    L: float,
    rho: float,
    m_disp: float,
    g: float,
    model_scale_ratio: float = 1.0,
    scale_length_fac: float = 1.0,
    *,
    B_wl: Optional[float] = None,
    heel_coupling: Optional[Dict[str, float]] = None,
    twin_diff_rpm_pct: float = 0.0,
    rudder_jam_deg: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute analytical Nomoto (K, T1, T2, T3, T), course-stability index C, and run 4-DOF RK4 simulations
    of the IMO MSC.137(76) 35-deg Starboard Turning Circle and 10/10 & 20/20 Kempf Zig-Zag tests.
    """
    M_tot = M_RB + M_A0
    # Linearized Coriolis at nu0 = [U0, 0, 0, 0, 0, 0] via exact finite-difference Jacobian of C(nu)@nu
    eps_v = 1e-6 * max(U0, 1.0)
    nu0 = np.array([U0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    N_lin6 = D_L.copy()
    for j in (1, 3, 5):
         dnu = np.zeros(6, dtype=float)
         dnu[j] = eps_v
         c_plus = (m2c(M_RB, nu0 + dnu) + m2c(M_A0, nu0 + dnu)) @ (nu0 + dnu)
         c_minus = (m2c(M_RB, nu0 - dnu) + m2c(M_A0, nu0 - dnu)) @ (nu0 - dnu)
         N_lin6[:, j] += (c_plus - c_minus) / (2.0 * eps_v)

    M2 = reduce_matrix(M_tot, [1, 5])
    N2 = reduce_matrix(N_lin6, [1, 5])
    b2 = np.array([act["Y_delta_N_rad"], act["N_delta_Nm_rad"]], dtype=float)

    det_M2 = float(np.linalg.det(M2))
    det_N2 = float(np.linalg.det(N2))
    # Non-dimensional course-stability discriminant C' (guarded for U0 == 0 static bollard)
    t_mean_st = float(np.mean([s["T_m"] for s in stations]) or (0.05 * L))
    u_scale = max(float(U0), 0.45 * math.sqrt(max(g * t_mean_st, 0.05)))
    q_f = 0.5 * rho * (L ** 2) * u_scale
    q_m = 0.5 * rho * (L ** 3) * u_scale
    N2_prime = np.array([[N2[0, 0] / q_f, N2[0, 1] / q_m], [N2[1, 0] / q_m, N2[1, 1] / (0.5 * rho * (L ** 4) * u_scale)]])
    C_stability_index = float(np.linalg.det(N2_prime))

    A_ss = -np.linalg.solve(M2, N2)
    B_ss = np.linalg.solve(M2, b2)
    eigvals = np.linalg.eigvals(A_ss)
    course_stable = bool(np.all(np.real(eigvals) < 0.0))

    # Nomoto transfer function r(s)/delta(s) = K*(1 + T3*s) / ((1 + T1*s)*(1 + T2*s))
    det_A = float(np.linalg.det(A_ss))
    tr_A = float(np.trace(A_ss))
    num_0 = float(A_ss[1, 0] * B_ss[0] - A_ss[0, 0] * B_ss[1])
    num_1 = float(B_ss[1])

    if abs(det_A) > 1e-8:
        K_nomoto = float(np.clip(num_0 / det_A, -25.0 * (u_scale / L), 25.0 * (u_scale / L)))
        T1_plus_T2 = -tr_A / det_A
        T1_T2 = 1.0 / det_A
        T3 = num_1 / num_0 if abs(num_0) > 1e-12 else 0.0
        T_eff = float(np.clip(T1_plus_T2 - T3, -40.0 * (L / u_scale), 40.0 * (L / u_scale)))
        disc_t = max(0.0, T1_plus_T2 ** 2 - 4.0 * T1_T2)
        T1 = 0.5 * (T1_plus_T2 + math.sqrt(disc_t))
        T2 = 0.5 * (T1_plus_T2 - math.sqrt(disc_t))
    else:
        K_nomoto, T1, T2, T3, T_eff = 0.05 * (u_scale / L), 2.5 * (L / u_scale), 0.4 * (L / u_scale), 0.6 * (L / u_scale), 2.3 * (L / u_scale)

    K_prime = K_nomoto * (L / u_scale)
    T_prime = T_eff * (u_scale / max(L, 1e-6))

    # Bech / Dieudonne Reverse-Spiral Hysteresis Loop Width (nonzero when course_stable == False, C' < 0)
    spiral_loop_width_deg = 0.0
    spiral_loop_height_r_prime = 0.0
    if not course_stable and C_stability_index < 0.0:
        n11_p = max(abs(float(N2_prime[0, 0])), 1e-5)
        slope_r_lin = -C_stability_index / n11_p  # > 0 unstable linear yaw slope
        # Cubic cross-flow yaw restoring coefficient c3 > 0 from Hoerner strips
        trapz_sp = getattr(np, "trapezoid", getattr(np, "trapz", None))
        xs_sp = np.array([s["x_b_m"] / max(L, 1e-6) for s in stations], dtype=float) if stations else np.linspace(-0.5, 0.5, 21)
        ts_sp = np.array([s["T_m"] / max(L, 1e-6) for s in stations], dtype=float) if stations else np.full(21, 0.05)
        cd_sp = cf_scale * (np.array([s["cd_2d"] for s in stations], dtype=float) if stations else np.ones(21))
        c3_cubic = max(float(trapz_sp((np.abs(xs_sp) ** 3) * ts_sp * cd_sp, xs_sp)) * 2.2, 1e-4)
        r_fold = math.sqrt(slope_r_lin / (3.0 * c3_cubic))
        n_delta_p = max(abs(float(act["N_delta_Nm_rad"])) / max(0.5 * rho * (L ** 3) * (u_scale ** 2), 1e-6), 1e-4)
        delta_fold_rad = (2.0 / 3.0) * slope_r_lin * r_fold / n_delta_p
        spiral_loop_width_deg = float(np.clip(2.0 * math.degrees(delta_fold_rad), 0.1, 30.0))
        spiral_loop_height_r_prime = round(float(2.0 * r_fold), 4)

    nomoto = {
        "course_stable": course_stable,
        "stability_index_C_prime": round(C_stability_index, 6),
        "spiral_loop_width_deg": round(spiral_loop_width_deg, 3),
        "spiral_loop_height_r_prime": spiral_loop_height_r_prime,
        "K_1_s": round(K_nomoto, 5),
        "K_prime": round(K_prime, 4),
        "T_s": round(T_eff, 3),
        "T_prime": round(T_prime, 4),
        "T1_s": round(T1, 3),
        "T2_s": round(T2, 3),
        "T3_s": round(T3, 3),
    }

    # Pre-build vectorized 4-DOF [u, v, p, r] RK4 simulator with cross-flow strips, nonlinear GZ(phi), propulsor & rudder stall
    idx4 = [0, 1, 3, 5]
    M4 = reduce_matrix(M_tot, idx4)
    M4_inv = np.linalg.inv(M4)
    DL4 = reduce_matrix(D_L, idx4)
    xs_st = np.array([s["x_b_m"] for s in stations], dtype=float)
    w_cf = 0.5 * rho * cf_scale * np.array([s["T_m"] * s["cd_2d"] for s in stations], dtype=float)
    # Simpson/trapezoidal strip quadrature weights dx_i so cross-flow integration is a single fast matrix-vector dot product!
    dx_w = np.zeros_like(xs_st)
    dx_w[1:-1] = 0.5 * (xs_st[2:] - xs_st[:-2])
    dx_w[0] = 0.5 * (xs_st[1] - xs_st[0])
    dx_w[-1] = 0.5 * (xs_st[-1] - xs_st[-2])
    w_strip = w_cf * dx_w
    xw_strip = xs_st * w_strip
    z_cf_arm = 0.42 * float(np.mean([s["T_m"] for s in stations]) or (0.05 * L))

    d1, d2, d3 = -surge_fit["X_u"], -surge_fit["X_uu"], -surge_fit["X_uuu"]
    n0_rps = float(act["n0_rps"])
    D_p = float(act["D_m"])
    n_prop = int(act["n_propellers"])
    t_ded = float(act["t_deduction"])
    w_wake = float(act["w_wake"])
    kt0, kt1, kt2 = act["KT_poly"]
    Y_d = float(act["Y_delta_N_rad"])
    N_d = float(act["N_delta_Nm_rad"])
    K_d = float(act["K_delta_Nm_rad"])
    X_dd = float(act["X_deltadelta_N_rad2"])
    gamma_R = float(act.get("gamma_R") or 0.42)
    d_max_rad = math.radians(float(act["delta_max_deg"]))
    stall_rad = math.radians(float(act["delta_stall_deg"]))
    rate_max = math.radians(float(act["delta_rate_max_deg_s"]))
    k1_gz, k3_gz, k5_gz = [float(c) for c in gz_poly[:3]]
    b_hull = float(B_wl) if B_wl is not None else float(np.max([s["B_m"] for s in stations]) if stations else 0.14 * L)
    c_x_ind = 0.045 * rho * L * t_mean_st
    t_char = L / u_scale
    tau_steer = max(0.035 * t_char, 0.02)
    hc = heel_coupling or {}
    y_phi_p = float(hc.get("Y_phi_prime") or 0.0)
    n_phi_p = float(hc.get("N_phi_prime") or 0.0)
    y_vphi_p = float(hc.get("Y_vphi_prime") or 0.0)
    n_vphi_p = float(hc.get("N_vphi_prime") or 0.0)

    def _rhs_4dof(state: np.ndarray, delta_cmd_rad: float, diff_pct: float = 0.0) -> np.ndarray:
        # state = [u, v, p, r, x_n, y_n, phi, psi, delta]
        u, v, p_r, r_y, _xn, _yn, phi, psi, delta = state
        delta = float(np.clip(delta, -d_max_rad, d_max_rad))
        nu6 = np.array([u, v, 0.0, p_r, 0.0, r_y], dtype=float)
        c6 = (m2c(M_RB, nu6) + m2c(M_A0, nu6)) @ nu6
        c4 = c6[idx4]

        # Linear damping (scale circulation lift off-diagonals smoothly with u/u_scale for low-speed physicality)
        u_rat = float(np.clip(u / max(u_scale, 1e-4), 0.0, 1.5))
        dl_vec = DL4 @ np.array([u, v, p_r, r_y], dtype=float)
        dl_vec[0] = d1 * u + d2 * abs(u) * u + d3 * (u ** 3)  # exact nonlinear surge resistance
        dl_vec[1] *= 0.25 + 0.75 * u_rat
        dl_vec[3] *= 0.25 + 0.75 * u_rat

        # Nonlinear 41-station Hoerner cross-flow drag + Son-Nomoto roll-heel hull lift + quadratic roll damping
        v_loc = v + xs_st * r_y - z_cf_arm * p_r
        av_v = np.abs(v_loc) * v_loc
        Y_cf = -float(np.dot(w_strip, av_v))
        N_cf = -float(np.dot(xw_strip, av_v))
        K_cf = -z_cf_arm * Y_cf - d44_quad * abs(p_r) * p_r

        phi_c = float(np.clip(phi, -1.05, 1.05))
        q_u2_f_inst = 0.5 * rho * (L ** 2) * (max(u, 0.0) ** 2)
        q_u2_m_inst = q_u2_f_inst * L
        vp_inst = v / max(abs(u), 0.15 * u_scale)
        Y_heel = q_u2_f_inst * (y_phi_p * phi_c + y_vphi_p * vp_inst * abs(phi_c))
        N_heel = q_u2_m_inst * (n_phi_p * phi_c + n_vphi_p * vp_inst * abs(phi_c))

        x_cf_diss = c_x_ind * u * ((v * v + (0.25 * L * r_y) ** 2) / math.sqrt(u * u + v * v + 1e-6))
        d_nl = np.array([x_cf_diss, -Y_cf - Y_heel, -K_cf, -N_cf - N_heel], dtype=float)

        # Nonlinear roll restoring g_4(phi) = m * g * GZ(phi)
        gz_val = k1_gz * phi_c + k3_gz * (phi_c ** 3) + k5_gz * (phi_c ** 5)
        g4 = np.array([0.0, 0.0, m_disp * g * gz_val, 0.0], dtype=float)

        fx_mmg, fy_mmg, fk_mmg, fn_mmg, _, _ = _eval_asymmetric_twin_mmg_forces(
            u,
            v,
            r_y,
            delta,
            n0_rps,
            1.0,
            act,
            U0,
            L,
            b_hull,
            rho,
            twin_diff_rpm_pct=diff_pct,
        )
        tau4 = np.array([fx_mmg, fy_mmg, fk_mmg, fn_mmg], dtype=float)

        nu4_dot = M4_inv @ (tau4 - c4 - dl_vec - d_nl - g4)
        cp = math.cos(phi)
        cs, ss = math.cos(psi), math.sin(psi)
        v_earth_y = v * cp
        xn_dot = u * cs - v_earth_y * ss
        yn_dot = u * ss + v_earth_y * cs
        phi_dot = p_r
        psi_dot = r_y * cp
        d_target = float(np.clip(delta_cmd_rad, -d_max_rad, d_max_rad))
        delta_dot = float(np.clip((d_target - delta) / tau_steer, -rate_max, rate_max))
        if (delta >= d_max_rad and delta_dot > 0.0) or (delta <= -d_max_rad and delta_dot < 0.0):
            delta_dot = 0.0
        return np.array([nu4_dot[0], nu4_dot[1], nu4_dot[2], nu4_dot[3], xn_dot, yn_dot, phi_dot, psi_dot, delta_dot], dtype=float)

    t_roll_rk = 2.0 * math.pi * math.sqrt(max(M4[2, 2], 1e-9) / max(m_disp * g * max(k1_gz, 1e-4), 1e-9))
    dt = float(np.clip(min(0.035 * t_char, 0.14 * t_roll_rk, 1.80 * tau_steer), 0.004, 0.45))

    # --- 1. IMO MSC.137(76) 35-deg Starboard Turning Circle (with optional Twin-Screw Differential Thrust / Rudder-Jam) ---
    d_init_tc = math.radians(float(rudder_jam_deg)) if rudder_jam_deg is not None else 0.0
    s_tc = np.array([U0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, d_init_tc], dtype=float)
    d_cmd_tc = math.radians(float(rudder_jam_deg)) if rudder_jam_deg is not None else math.radians(35.0)
    diff_tc = float(twin_diff_rpm_pct)
    max_steps_tc = int(min(max(42.0 * t_char / dt, 400), 2200))
    tc_hist: List[np.ndarray] = [np.concatenate([[0.0], s_tc])]
    adv_m, tr_m, td_m, x_180_m = None, None, None, None

    for k in range(1, max_steps_tc + 1):
        k1 = _rhs_4dof(s_tc, d_cmd_tc, diff_tc)
        k2 = _rhs_4dof(s_tc + 0.5 * dt * k1, d_cmd_tc, diff_tc)
        k3 = _rhs_4dof(s_tc + 0.5 * dt * k2, d_cmd_tc, diff_tc)
        k4 = _rhs_4dof(s_tc + dt * k3, d_cmd_tc, diff_tc)
        s_prev = s_tc.copy()
        s_tc = s_tc + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t_now = k * dt
        tc_hist.append(np.concatenate([[t_now], s_tc]))

        psi_deg_prev = math.degrees(s_prev[7])
        psi_deg_now = math.degrees(s_tc[7])
        if adv_m is None and psi_deg_prev < 90.0 <= psi_deg_now:
            f_i = (90.0 - psi_deg_prev) / max(psi_deg_now - psi_deg_prev, 1e-9)
            adv_m = float(s_prev[4] + f_i * (s_tc[4] - s_prev[4]))
            tr_m = float(s_prev[5] + f_i * (s_tc[5] - s_prev[5]))
        if td_m is None and psi_deg_prev < 180.0 <= psi_deg_now:
            f_i = (180.0 - psi_deg_prev) / max(psi_deg_now - psi_deg_prev, 1e-9)
            td_m = float(s_prev[5] + f_i * (s_tc[5] - s_prev[5]))
            x_180_m = float(s_prev[4] + f_i * (s_tc[4] - s_prev[4]))
        if psi_deg_now >= 500.0:
            break

    tc_arr = np.vstack(tc_hist)
    if adv_m is None:
        adv_m = float(np.max(tc_arr[:, 5]))
        tr_m = 0.5 * float(np.max(tc_arr[:, 6]))
    if td_m is None:
        td_m = float(np.max(tc_arr[:, 6]) - np.min(tc_arr[:, 6]))
    if x_180_m is None:
        idx_ym = int(np.argmax(np.abs(tc_arr[:, 6])))
        x_180_m = float(tc_arr[idx_ym, 5])

    u_steady = float(np.hypot(s_tc[0], s_tc[1]))
    r_steady = abs(float(s_tc[3]))
    rc_over_L = float(np.clip((u_steady / max(r_steady, 1e-5)) / max(L, 1e-6), 0.0, 50.0)) if r_steady > 1e-5 else 0.0
    phi_steady_deg = math.degrees(float(s_tc[6]))
    adv_L = adv_m / L
    tr_L = abs(tr_m) / L
    td_L = abs(td_m) / L
    step_ds = max(1, len(tc_arr) // 140)

    # IMO MSC.137(76) Regulatory Limits (evaluated on full-scale ship L/V ratio [s])
    if scale_length_fac > 1.0001 or L >= 25.0:
        lam_fs = 1.0
    elif float(model_scale_ratio) > 1.05:
        lam_fs = float(model_scale_ratio)
    else:
        lam_fs = max(100.0 / max(L, 0.1), 1.0)
    lv_ship_s = (L * lam_fs) / max(u_scale * math.sqrt(lam_fs), 0.1)
    if lv_ship_s < 10.0:
        imo_10_ov1_lim = 10.0
        imo_10_ov2_lim = 25.0
    elif lv_ship_s < 30.0:
        imo_10_ov1_lim = 5.0 + 0.5 * lv_ship_s
        imo_10_ov2_lim = 17.5 + 0.75 * lv_ship_s
    else:
        imo_10_ov1_lim = 20.0
        imo_10_ov2_lim = 40.0
    imo_20_ov1_lim = 25.0

    # --- 2. IMO MSC.137(76) Kempf 10/10 & 20/20 Zig-Zag Maneuvers ---
    def _run_zigzag(deg_zz: float, ov1_lim_deg: float, ov2_lim_deg: Optional[float] = None) -> Dict[str, Any]:
        s_zz = np.array([U0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        psi_lim = math.radians(deg_zz)
        d_cmd = math.radians(deg_zz)
        stage = 0  # 0: initial +d_cmd until psi >= +psi_lim; 1: -d_cmd until psi <= -psi_lim; 2: +d_cmd until psi >= +psi_lim
        peak_1_rad = 0.0
        peak_2_rad = 0.0
        peak_1_pt: List[float] = [0.0, 0.0, 0.0, 0.0]
        peak_2_pt: List[float] = [0.0, 0.0, 0.0, 0.0]
        exec_pts: List[List[float]] = [[0.0, 0.0, round(float(deg_zz), 1), 0.0]]
        t_reach_10 = None
        dist_reach_10 = None
        zz_hist: List[np.ndarray] = [np.concatenate([[0.0], s_zz])]
        max_steps_zz = int(min(max(26.0 * t_char / dt, 350), 1800))

        for k in range(1, max_steps_zz + 1):
            t_cur = k * dt
            if stage == 0 and s_zz[7] >= psi_lim:
                stage = 1
                d_cmd = -math.radians(deg_zz)
                t_reach_10 = t_cur
                dist_reach_10 = float(np.hypot(s_zz[4], s_zz[5]))
                peak_1_rad = float(s_zz[7])
                peak_1_pt = [round(float(s_zz[4]), 3), round(float(s_zz[5]), 3), round(math.degrees(float(s_zz[7])), 2), round(t_cur, 2)]
                exec_pts.append([round(float(s_zz[4]), 3), round(float(s_zz[5]), 3), round(-float(deg_zz), 1), round(t_cur, 2)])
            elif stage == 1:
                if float(s_zz[7]) > peak_1_rad:
                    peak_1_rad = float(s_zz[7])
                    peak_1_pt = [round(float(s_zz[4]), 3), round(float(s_zz[5]), 3), round(math.degrees(float(s_zz[7])), 2), round(t_cur, 2)]
                if s_zz[7] <= -psi_lim:
                    stage = 2
                    d_cmd = +math.radians(deg_zz)
                    peak_2_rad = float(s_zz[7])
                    peak_2_pt = [round(float(s_zz[4]), 3), round(float(s_zz[5]), 3), round(math.degrees(float(s_zz[7])), 2), round(t_cur, 2)]
                    exec_pts.append([round(float(s_zz[4]), 3), round(float(s_zz[5]), 3), round(+float(deg_zz), 1), round(t_cur, 2)])
            elif stage == 2:
                if float(s_zz[7]) < peak_2_rad:
                    peak_2_rad = float(s_zz[7])
                    peak_2_pt = [round(float(s_zz[4]), 3), round(float(s_zz[5]), 3), round(math.degrees(float(s_zz[7])), 2), round(t_cur, 2)]
                if s_zz[7] >= 0.5 * psi_lim and abs(peak_2_rad) > psi_lim:
                    stage = 3

            k1 = _rhs_4dof(s_zz, d_cmd)
            k2 = _rhs_4dof(s_zz + 0.5 * dt * k1, d_cmd)
            k3 = _rhs_4dof(s_zz + 0.5 * dt * k2, d_cmd)
            k4 = _rhs_4dof(s_zz + dt * k3, d_cmd)
            s_zz = s_zz + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            zz_hist.append(np.concatenate([[t_cur], s_zz]))
            if stage == 3 and t_cur > (t_reach_10 or 1.0) * 4.8:
                break

        ov1 = max(0.0, math.degrees(peak_1_rad) - deg_zz)
        ov2 = max(0.0, abs(math.degrees(peak_2_rad)) - deg_zz)
        zz_pass = bool(ov1 <= ov1_lim_deg and (ov2_lim_deg is None or ov2 <= ov2_lim_deg))
        z_arr = np.vstack(zz_hist)
        st_z = max(1, len(z_arr) // 140)
        z_sub = z_arr[::st_z]
        return {
            "overshoot_1_deg": round(ov1, 2),
            "overshoot_2_deg": round(ov2, 2),
            "initial_turning_L": round((dist_reach_10 or (1.5 * L)) / L, 3),
            "t_s": [round(float(x), 3) for x in z_sub[:, 0]],
            "t_over_Tchar": [round(float(x / t_char), 3) for x in z_sub[:, 0]],
            "psi_deg": [round(float(math.degrees(x)), 3) for x in z_sub[:, 8]],
            "delta_deg": [round(float(math.degrees(x)), 3) for x in z_sub[:, 9]],
            "phi_deg": [round(float(math.degrees(x)), 3) for x in z_sub[:, 7]],
            "replay_3d": _build_replay_3d_payload(
                title=f"IMO {int(deg_zz)}°/{int(deg_zz)}° Kempf Zig-Zag",
                kind="zigzag",
                L_m=L,
                U0_ms=U0,
                n0_rps=n0_rps,
                waypoints_m=[],
                t_s=[round(float(x), 3) for x in z_sub[:, 0]],
                x_m=[round(float(x), 3) for x in z_sub[:, 5]],
                y_m=[round(float(x), 3) for x in z_sub[:, 6]],
                z_m=[0.0 for _ in z_sub[:, 0]],
                phi_deg=[round(float(math.degrees(x)), 3) for x in z_sub[:, 7]],
                theta_deg=[0.0 for _ in z_sub[:, 0]],
                psi_deg=[round(float(math.degrees(x)), 3) for x in z_sub[:, 8]],
                u_ms=[round(float(x), 4) for x in z_sub[:, 1]],
                v_ms=[round(float(x), 4) for x in z_sub[:, 2]],
                n_rps=[round(n0_rps, 4) for _ in z_sub[:, 0]],
                pitch_norm=[1.0 for _ in z_sub[:, 0]],
                cpp_pitch_deg=[round(float(act.get("cpp_ahead_pitch_deg") or 0.0), 3) if act.get("is_cpp") else 0.0 for _ in z_sub[:, 0]],
                delta_deg=[round(float(math.degrees(x)), 3) for x in z_sub[:, 9]],
                is_cpp=bool(act.get("is_cpp", False)),
                propulsor_kind=str(act.get("propulsor_kind") or ("cpp" if act.get("is_cpp") else "fpp")),
                cpp_mode=str(act.get("cpp_mode") or "combinator") if act.get("is_cpp") else "fixed",
                n_propellers=int(act.get("n_propellers") or 1),
                Z_blades=int(act.get("Z_blades") or (5 if act.get("is_cpp") else 4)),
                D_prop_m=float(act.get("D_m") or 0.0),
                phi_07_design_deg=float(act.get("phi_07_design_deg") or 24.4),
                markers={
                    "zigzag_deg": round(float(deg_zz), 1),
                    "overshoot_1_deg": round(ov1, 2),
                    "overshoot_2_deg": round(ov2, 2),
                    "imo_ov1_limit_deg": round(ov1_lim_deg, 2),
                    "imo_ov2_limit_deg": round(ov2_lim_deg, 2) if ov2_lim_deg is not None else None,
                    "pass": zz_pass,
                    "peak_1_pt_m": peak_1_pt,
                    "peak_2_pt_m": peak_2_pt,
                    "exec_pts_m": exec_pts,
                },
            ),
        }

    zz10 = _run_zigzag(10.0, imo_10_ov1_lim, imo_10_ov2_lim)
    zz20 = _run_zigzag(20.0, imo_20_ov1_lim, None)

    pass_adv = adv_L <= 4.5
    pass_td = td_L <= 5.0
    pass_zz10 = zz10["overshoot_1_deg"] <= imo_10_ov1_lim and zz10["overshoot_2_deg"] <= imo_10_ov2_lim
    pass_zz20 = zz20["overshoot_1_deg"] <= imo_20_ov1_lim
    tc_sub = tc_arr[::step_ds]

    imo = {
        "standard": "IMO Resolution MSC.137(76)",
        "overall_pass": bool(pass_adv and pass_td and pass_zz10 and pass_zz20),
        "L_over_V_ship_s": round(lv_ship_s, 2),
        "turning_35": {
            "advance_m": round(adv_m, 3),
            "advance_over_L": round(adv_L, 3),
            "imo_advance_limit_L": 4.5,
            "advance_pass": pass_adv,
            "transfer_over_L": round(tr_L, 3),
            "tactical_diameter_m": round(abs(td_m), 3),
            "tactical_diameter_over_L": round(td_L, 3),
            "imo_tactical_limit_L": 5.0,
            "tactical_pass": pass_td,
            "steady_radius_over_L": round(rc_over_L, 3),
            "speed_loss_pct": round(100.0 * (1.0 - u_steady / max(U0, 1e-6)), 1) if U0 > 0.05 else 0.0,
            "steady_heel_deg": round(phi_steady_deg, 2),
            "twin_diff_rpm_pct": round(float(twin_diff_rpm_pct), 2),
            "rudder_jam_deg": round(float(rudder_jam_deg), 2) if rudder_jam_deg is not None else None,
            "x_over_L": [round(float(x / L), 4) for x in tc_sub[:, 5]],
            "y_over_L": [round(float(y / L), 4) for y in tc_sub[:, 6]],
            "t_s": [round(float(t), 3) for t in tc_sub[:, 0]],
            "u_over_U0": [round(float(np.hypot(u, v) / max(u_scale, 1e-6)), 4) for u, v in zip(tc_sub[:, 1], tc_sub[:, 2])],
            "phi_deg": [round(float(math.degrees(ph)), 3) for ph in tc_sub[:, 7]],
            "replay_3d": _build_replay_3d_payload(
                title="IMO 35° Starboard Turning Circle",
                kind="turning_circle",
                L_m=L,
                U0_ms=U0,
                n0_rps=n0_rps,
                waypoints_m=[],
                t_s=[round(float(t), 3) for t in tc_sub[:, 0]],
                x_m=[round(float(x), 3) for x in tc_sub[:, 5]],
                y_m=[round(float(y), 3) for y in tc_sub[:, 6]],
                z_m=[0.0 for _ in tc_sub[:, 0]],
                phi_deg=[round(float(math.degrees(ph)), 3) for ph in tc_sub[:, 7]],
                theta_deg=[0.0 for _ in tc_sub[:, 0]],
                psi_deg=[round(float(math.degrees(ps)), 3) for ps in tc_sub[:, 8]],
                u_ms=[round(float(u), 4) for u in tc_sub[:, 1]],
                v_ms=[round(float(v), 4) for v in tc_sub[:, 2]],
                n_rps=[round(n0_rps, 4) for _ in tc_sub[:, 0]],
                pitch_norm=[1.0 for _ in tc_sub[:, 0]],
                cpp_pitch_deg=[round(float(act.get("cpp_ahead_pitch_deg") or 0.0), 3) if act.get("is_cpp") else 0.0 for _ in tc_sub[:, 0]],
                delta_deg=[round(float(math.degrees(dl)), 3) for dl in tc_sub[:, 9]],
                is_cpp=bool(act.get("is_cpp", False)),
                propulsor_kind=str(act.get("propulsor_kind") or ("cpp" if act.get("is_cpp") else "fpp")),
                cpp_mode=str(act.get("cpp_mode") or "combinator") if act.get("is_cpp") else "fixed",
                n_propellers=int(act.get("n_propellers") or 1),
                Z_blades=int(act.get("Z_blades") or (5 if act.get("is_cpp") else 4)),
                D_prop_m=float(act.get("D_m") or 0.0),
                phi_07_design_deg=float(act.get("phi_07_design_deg") or 24.4),
                markers={
                    "advance_m": round(adv_m, 3),
                    "advance_over_L": round(adv_L, 3),
                    "transfer_m": round(float(tr_m or 0.0), 3),
                    "transfer_over_L": round(tr_L, 3),
                    "imo_advance_limit_L": 4.5,
                    "advance_pass": bool(pass_adv),
                    "tactical_diameter_m": round(abs(td_m), 3),
                    "tactical_diameter_over_L": round(td_L, 3),
                    "x_at_180_m": round(float(x_180_m), 3),
                    "imo_tactical_limit_L": 5.0,
                    "tactical_pass": bool(pass_td),
                    "steady_heel_deg": round(phi_steady_deg, 2),
                    "speed_loss_pct": round(100.0 * (1.0 - u_steady / max(U0, 1e-6)), 1) if U0 > 0.05 else 0.0,
                    "rudder_cmd_deg": round(math.degrees(d_cmd_tc), 1),
                },
            ),
        },
        "zigzag_10_10": {
            **zz10,
            "imo_ov1_limit_deg": round(imo_10_ov1_lim, 2),
            "imo_ov2_limit_deg": round(imo_10_ov2_lim, 2),
            "pass": pass_zz10,
        },
        "zigzag_20_20": {
            **zz20,
            "imo_ov1_limit_deg": imo_20_ov1_lim,
            "pass": pass_zz20,
        },
    }
    return nomoto, imo


def _build_replay_3d_payload(
    *,
    title: str,
    kind: str = "maneuver",
    L_m: float,
    U0_ms: float,
    n0_rps: float,
    waypoints_m: List[List[float]],
    t_s: List[float],
    x_m: List[float],
    y_m: List[float],
    z_m: List[float],
    phi_deg: List[float],
    theta_deg: List[float],
    psi_deg: List[float],
    u_ms: List[float],
    v_ms: List[float],
    n_rps: List[float],
    pitch_norm: List[float],
    cpp_pitch_deg: List[float],
    delta_deg: List[float],
    is_cpp: bool = False,
    propulsor_kind: str = "fpp",
    cpp_mode: str = "fixed",
    n_propellers: int = 1,
    Z_blades: int = 4,
    D_prop_m: Optional[float] = None,
    phi_07_design_deg: float = 24.4,
    markers: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble dual-indexed 6-DOF sea-trial replay payload with parallel arrays AND per-step ``frames``."""
    frames = [
        {
            "t_s": t_s[i],
            "x_m": x_m[i],
            "y_m": y_m[i],
            "z_m": z_m[i],
            "phi_deg": phi_deg[i],
            "theta_deg": theta_deg[i],
            "psi_deg": psi_deg[i],
            "u_ms": u_ms[i],
            "v_ms": v_ms[i],
            "n_rps": n_rps[i],
            "pitch_norm": pitch_norm[i],
            "cpp_pitch_deg": cpp_pitch_deg[i],
            "delta_deg": delta_deg[i],
        }
        for i in range(len(t_s))
    ]
    return {
        "title": title,
        "kind": str(kind),
        "L_m": round(L_m, 4),
        "U0_ms": round(U0_ms, 4),
        "n0_rps": round(n0_rps, 4),
        "is_cpp": bool(is_cpp),
        "propulsor_kind": str(propulsor_kind),
        "cpp_mode": str(cpp_mode),
        "n_propellers": int(max(n_propellers, 1)),
        "Z_blades": int(max(Z_blades, 2)),
        "D_prop_m": round(float(D_prop_m), 4) if D_prop_m is not None and D_prop_m > 0 else None,
        "phi_07_design_deg": round(float(phi_07_design_deg), 2),
        "markers": dict(markers or {}),
        "waypoints_m": waypoints_m,
        "t_s": t_s,
        "x_m": x_m,
        "y_m": y_m,
        "z_m": z_m,
        "phi_deg": phi_deg,
        "theta_deg": theta_deg,
        "psi_deg": psi_deg,
        "u_ms": u_ms,
        "v_ms": v_ms,
        "n_rps": n_rps,
        "pitch_norm": pitch_norm,
        "cpp_pitch_deg": cpp_pitch_deg,
        "delta_deg": delta_deg,
        "frames": frames,
    }


# --------------------------------------------------------------------------------------
# Track 1: Wageningen 4-Quadrant Propulsor & IMO MSC.137(76) Full-Astern Crash-Stop
# --------------------------------------------------------------------------------------
CRASH_STOP_MODES: Dict[str, str] = {
    "auto": "Auto-Detect from Propulsor",
    "diesel_2stroke": "Direct-Drive 2-Stroke Diesel (Air-Reverse)",
    "electric_geared": "Diesel-Electric / VFD Regenerative",
    "cpp_slew": "Controllable-Pitch Propeller (CPP Blade Slew)",
}


def wageningen_4quadrant_thrust_torque(
    u_body: float,
    n_rps: float,
    D: float,
    rho: float,
    w_wake: float,
    kt_poly: Sequence[float],
    kq_poly: Sequence[float],
    *,
    pitch_norm: float = 1.0,
) -> Tuple[float, float, float]:
    """Nonsingular 4-quadrant Wageningen / Oosterveld-van Oossanen (1975) propeller thrust ``T_one`` [N],
    load torque ``Q_one`` [N·m], and hydrodynamic advance angle ``beta_p_deg`` across
    ``beta_p = atan2(V_A, 0.7*pi*n*D) in [-pi, +pi]``.

    Uses a 2pi-periodic 3-harmonic Fourier series anchored to the propeller's exact bollard ``(a0, b0)`` and
    zero-crossing advance angles ``(beta_T0, beta_Q0)``, C^2-quintic-blended onto the exact 1st-quadrant
    ``KT_poly(J), KQ_poly(J)`` curve in ahead propulsion while remaining smooth across ``n = 0`` and ``u = 0``.
    """
    u_f = float(u_body)
    n_f = float(n_rps)
    d_f = float(D)
    if abs(u_f) < 1e-12 and abs(n_f) < 1e-12:
        return 0.0, 0.0, 0.0

    # Smooth C^inf wake-fraction transition across u = 0 (w_wake ahead -> 0.06*w_wake astern)
    u_scale = max(0.06 * abs(n_f) * d_f, 0.05)
    s_u = 0.5 * (1.0 + math.tanh(float(np.clip(u_f / u_scale, -25.0, 25.0))))
    w_eff = float(w_wake) * (0.06 + 0.94 * s_u)
    V_A = u_f * (1.0 - w_eff)
    v_rot = 0.7 * math.pi * n_f * d_f
    V_R2 = V_A * V_A + v_rot * v_rot
    if V_R2 < 1e-12:
        return 0.0, 0.0, 0.0

    beta_p = math.atan2(V_A, v_rot)
    A0 = 0.25 * math.pi * (d_f ** 2)
    a0, a1, a2 = float(kt_poly[0]), float(kt_poly[1]), float(kt_poly[2])
    b0, b1, b2 = float(kq_poly[0]), float(kq_poly[1]), float(kq_poly[2])

    # Zero-thrust advance ratio J_T0 and zero-torque advance ratio J_Q0
    if abs(a2) > 1e-6:
        disc_j = max(0.0, a1 * a1 - 4.0 * a2 * a0)
        r1 = (-a1 - math.sqrt(disc_j)) / (2.0 * a2)
        r2 = (-a1 + math.sqrt(disc_j)) / (2.0 * a2)
        cand = [r for r in (r1, r2) if r > 0.25]
        J_T0 = float(np.clip(min(cand) if cand else (-a0 / min(a1, -0.15)), 0.60, 1.48))
    else:
        J_T0 = float(np.clip(-a0 / min(a1, -0.15), 0.60, 1.48))

    if abs(b2) > 1e-6:
        disc_q = max(0.0, b1 * b1 - 4.0 * b2 * b0)
        rq1 = (-b1 - math.sqrt(disc_q)) / (2.0 * b2)
        rq2 = (-b1 + math.sqrt(disc_q)) / (2.0 * b2)
        cand_q = [r for r in (rq1, rq2) if r > 0.95 * J_T0]
        J_Q0 = float(np.clip(min(cand_q) if cand_q else (1.09 * J_T0), max(1.03 * J_T0, 0.65), 1.68))
    else:
        J_Q0 = float(np.clip((-b0 / min(b1, -0.015)) if b1 < -0.005 else (1.09 * J_T0), max(1.03 * J_T0, 0.65), 1.68))

    c_conv = 0.49 * (math.pi ** 3) / 8.0  # 1.899150
    ct0 = max(a0, 0.14) / c_conv
    cq0 = max(b0, 0.016) / c_conv
    kappa_t = (0.7 * math.pi) / max(J_T0, 0.35)
    kappa_q = (0.7 * math.pi) / max(J_Q0, 0.40)

    cb1 = math.cos(beta_p)
    sb1 = math.sin(beta_p)

    # 3-harmonic Oosterveld & van Oossanen (1975) Fourier series anchored to exact beta_T0, beta_Q0 & locked-shaft drag
    cb2, sb2 = math.cos(2.0 * beta_p), math.sin(2.0 * beta_p)
    sb3 = math.sin(3.0 * beta_p)

    beta_T0 = math.atan2(J_T0, 0.7 * math.pi)
    den_t = max(math.sin(beta_T0) + math.sin(3.0 * beta_T0), 0.35)
    num_t = 0.06 + 0.88 * math.cos(beta_T0) + 0.06 * math.cos(2.0 * beta_T0) - 0.18 * math.sin(2.0 * beta_T0) + 1.05 * math.sin(3.0 * beta_T0)
    B1_t = -num_t / den_t
    B3_t = B1_t + 1.05
    ct_4q = ct0 * (0.06 + 0.88 * cb1 + 0.06 * cb2 + B1_t * sb1 - 0.18 * sb2 + B3_t * sb3)

    beta_Q0 = math.atan2(J_Q0, 0.7 * math.pi)
    den_q = max(math.sin(beta_Q0) + math.sin(3.0 * beta_Q0), 0.35)
    num_q = 0.045 + 0.91 * math.cos(beta_Q0) + 0.045 * math.cos(2.0 * beta_Q0) - 0.16 * math.sin(2.0 * beta_Q0) + 0.92 * math.sin(3.0 * beta_Q0)
    B1_q = -num_q / den_q
    B3_q = B1_q + 0.92
    cq_4q = cq0 * (0.045 + 0.91 * cb1 + 0.045 * cb2 + B1_q * sb1 - 0.16 * sb2 + B3_q * sb3)

    # Exact C^2 quintic blend to 1st-quadrant polynomial when n > 0, V_A >= 0 and J < 0.96 * J_T0
    if n_f > 1e-6 and V_A >= 0.0:
        J = V_A / (n_f * d_f)
        if J < 0.96 * J_T0:
            denom_c = (math.pi / 8.0) * (J * J + 0.49 * (math.pi ** 2))
            ct_1q = (a0 + a1 * J + a2 * (J ** 2)) / denom_c
            cq_1q = (b0 + b1 * J + b2 * (J ** 2)) / denom_c
            if J <= 0.65 * J_T0:
                w_b = 0.0
            else:
                xi = min(max((J - 0.65 * J_T0) / max(0.31 * J_T0, 1e-6), 0.0), 1.0)
                w_b = (xi ** 3) * (10.0 + xi * (-15.0 + 6.0 * xi))  # C^2 quintic smootherstep
            ct_base = (1.0 - w_b) * ct_1q + w_b * ct_4q
            cq_base = (1.0 - w_b) * cq_1q + w_b * cq_4q
        else:
            ct_base, cq_base = ct_4q, cq_4q
    else:
        ct_base, cq_base = ct_4q, cq_4q

    if abs(pitch_norm - 1.0) <= 1e-7:
        ct_val, cq_val = ct_base, cq_base
    else:
        # C^1-continuous CPP variable-pitch hydrodynamics anchored smoothly to exact ct_base/cq_base at pitch_norm = 1.0
        p_c = float(np.clip(pitch_norm, -1.15, 1.35))
        ct_cpp = ct0 * (p_c * cb1 - 0.92 * kappa_t * sb1) / math.sqrt(1.0 + 0.20 * ((1.0 - p_c) ** 2))
        ct_cpp_1 = ct0 * (cb1 - 0.92 * kappa_t * sb1)
        cq_cpp = cq0 * (0.18 + 0.82 * (p_c ** 2) * cb1 - 0.52 * p_c * kappa_q * sb1)
        cq_cpp_1 = cq0 * (0.18 + 0.82 * cb1 - 0.52 * kappa_q * sb1)
        w_cpp = min(1.0, ((1.0 - p_c) / 0.55) ** 2) if p_c < 1.0 else 0.0
        ct_val = ct_cpp + (1.0 - w_cpp) * (ct_base - ct_cpp_1)
        cq_val = cq_cpp + (1.0 - w_cpp) * (cq_base - cq_cpp_1)

    T_one = 0.5 * float(rho) * V_R2 * A0 * ct_val
    Q_one = 0.5 * float(rho) * V_R2 * A0 * d_f * cq_val
    return T_one, Q_one, math.degrees(beta_p)


def simulate_crash_stop(
    fossen_data: Dict[str, Any],
    *,
    machinery_mode: str = "auto",
    astern_rpm_ratio: float = 0.72,
    rudder_hold_deg: float = 0.0,
    cpp_slew_time_s: Optional[float] = None,
    cpp_ahead_pitch_deg: Optional[float] = None,
    cpp_astern_pitch_deg: Optional[float] = None,
    propulsor_kind: Optional[str] = None,
) -> Dict[str, Any]:
    """Simulate an IMO Resolution MSC.137(76) Full-Astern Crash-Stop maneuver using 4-quadrant Wageningen/CPP
    hydrodynamics, prime-mover shaft/pitch reversal dynamics, and single-screw astern paddle-wheel lateral walk.
    """
    meta = fossen_data["metadata"]
    m6 = fossen_data["matrices_6dof"]
    nl = fossen_data["nonlinear"]
    act = fossen_data["actuators"]
    stations = fossen_data.get("stations") or []

    L = float(meta["L_wl_m"])
    T = float(meta["T_m"])
    cb = float(meta["CB"])
    rho = float(meta["rho_kg_m3"])
    g = float(meta["g_m_s2"])
    m_disp = float(meta["mass_kg"])
    U0 = float(meta["U0_ms"])

    n_prop = int(act["n_propellers"])
    pk_req = str(propulsor_kind).strip().lower() if propulsor_kind is not None else ""
    explicit_fpp = pk_req == "fpp"
    has_cpp_override = any(v is not None for v in (cpp_slew_time_s, cpp_ahead_pitch_deg, cpp_astern_pitch_deg))
    is_cpp_prop = False if explicit_fpp else (bool(act.get("is_cpp", False)) or has_cpp_override)
    mode_req = str(machinery_mode or "auto").strip().lower()
    if mode_req not in CRASH_STOP_MODES or mode_req == "auto" or (mode_req == "cpp_slew" and not is_cpp_prop):
        if is_cpp_prop:
            mode_res = "cpp_slew"
        elif n_prop >= 2:
            mode_res = "electric_geared"
        else:
            mode_res = "diesel_2stroke"
    else:
        mode_res = mode_req

    r_ast = float(np.clip(astern_rpm_ratio, 0.45, 0.95))
    d_hold_rad = math.radians(float(np.clip(rudder_hold_deg, -35.0, 35.0)))

    M_RB = np.asarray(m6["M_RB"], dtype=float)
    M_A0 = np.asarray(m6["M_A_zero_freq"], dtype=float)
    D_L = np.asarray(m6["D_L"], dtype=float)
    idx4 = [0, 1, 3, 5]
    MA4 = reduce_matrix(M_A0, idx4)
    M4_inv = np.linalg.inv(reduce_matrix(M_RB + M_A0, idx4))
    DL4 = reduce_matrix(D_L, idx4)

    xs_st = np.array([float(s["x_b_m"]) for s in stations], dtype=float) if stations else np.linspace(-0.48 * L, 0.48 * L, 21)
    t_cd_st = (
        np.array([float(s["T_m"]) * float(s["cd_2d"]) * float(nl["crossflow_scale"]) for s in stations], dtype=float)
        if stations
        else np.full_like(xs_st, 0.8 * T)
    )
    dx_w = np.zeros_like(xs_st)
    dx_w[1:-1] = 0.5 * (xs_st[2:] - xs_st[:-2])
    dx_w[0] = 0.5 * (xs_st[1] - xs_st[0])
    dx_w[-1] = 0.5 * (xs_st[-1] - xs_st[-2])
    w_strip = 0.5 * rho * t_cd_st * dx_w
    xw_strip = xs_st * w_strip
    z_cf_arm = 0.42 * T

    d1, d2, d3 = -float(nl["surge"]["X_u"]), -float(nl["surge"]["X_uu"]), -float(nl["surge"]["X_uuu"])
    k_pp = float(nl["roll_quad_K_pp"])
    k1_gz, k3_gz, k5_gz = [float(c) for c in nl["gz_poly_rad"][:3]]
    y_phi_ap = float(nl.get("Y_phi_prime") or 0.0)
    n_phi_ap = float(nl.get("N_phi_prime") or 0.0)
    y_vphi_ap = float(nl.get("Y_vphi_prime") or 0.0)
    n_vphi_ap = float(nl.get("N_vphi_prime") or 0.0)

    n0 = float(act["n0_rps"])
    D_p = float(act["D_m"])
    t_ded = float(act["t_deduction"])
    w_wake = float(act["w_wake"])
    kt_poly = act["KT_poly"]
    kq_poly = act["KQ_poly"]
    x_p = float(act["x_p_m"])
    x_R = float(act["x_R_m"])
    Y_d = float(act["Y_delta_N_rad"])
    N_d = float(act["N_delta_Nm_rad"])
    K_d = float(act["K_delta_Nm_rad"])
    X_dd = float(act["X_deltadelta_N_rad2"])
    gamma_R = float(act.get("gamma_R") or 0.42)
    d_max_rad = math.radians(float(act["delta_max_deg"]))
    stall_rad = math.radians(float(act["delta_stall_deg"]))
    rate_max = math.radians(float(act["delta_rate_max_deg_s"]))
    c_x_ind = 0.045 * rho * L * T

    # Characteristic time T_char = L / u_char preserves Froude similarity while staying non-singular at U0 == 0 bollard
    u_char_cs = max(U0, 0.45 * math.sqrt(max(g * T, 0.05)))
    t_char = L / u_char_cs
    tau_steer = max(0.035 * t_char, 0.02)
    t_order = 0.14 * t_char  # ~2.0 s telegraph lag on a 140m ship at 19 kn
    _, Q0_nom, _ = wageningen_4quadrant_thrust_torque(U0, n0, D_p, rho, w_wake, kt_poly, kq_poly)
    Q0_abs = max(abs(Q0_nom), 0.02 * rho * (n0 ** 2) * (D_p ** 5))
    # Polar shaft + entrained water inertia chosen so 2-stroke coast-down + air-reverse takes ~1.6-2.4 T_char
    I_shaft = (Q0_abs * 0.28 * t_char) / max(2.0 * math.pi * n0, 1e-6)

    # SOLAS hydraulic servo pitch-reversal parameters for Controllable-Pitch Propeller (CPP) crash-stop
    phi_07_des_deg = float(act.get("phi_07_design_deg") or 24.4)
    tan_phi_des = math.tan(math.radians(max(phi_07_des_deg, 8.0)))
    if cpp_slew_time_s is not None and float(cpp_slew_time_s) > 0.0:
        slew_time_eff_s = float(np.clip(float(cpp_slew_time_s), 0.05, 120.0))
    elif act.get("cpp_slew_time_s") is not None and (bool(act.get("is_cpp")) or mode_res == "cpp_slew"):
        slew_time_eff_s = float(np.clip(float(act["cpp_slew_time_s"]), 0.05, 120.0))
    else:
        slew_time_eff_s = max(0.85 * t_char, 0.08)

    if cpp_ahead_pitch_deg is not None:
        ahead_pitch_deg = float(cpp_ahead_pitch_deg)
    elif act.get("cpp_ahead_pitch_deg") is not None:
        ahead_pitch_deg = float(act["cpp_ahead_pitch_deg"])
    else:
        ahead_pitch_deg = 0.0

    explicit_ast = cpp_astern_pitch_deg is not None or (bool(act.get("is_cpp")) and act.get("cpp_astern_pitch_deg") is not None)
    if cpp_astern_pitch_deg is not None:
        raw_ast = float(cpp_astern_pitch_deg)
        astern_pitch_deg = -abs(raw_ast) if abs(raw_ast) > 1e-6 else (-36.0 * r_ast)
    elif act.get("cpp_astern_pitch_deg") is not None and bool(act.get("is_cpp")):
        astern_pitch_deg = -abs(float(act["cpp_astern_pitch_deg"]))
    else:
        astern_pitch_deg = -36.0 * r_ast

    if ahead_pitch_deg > 10.0:
        # Caller supplied absolute 0.7R blade pitch angles phi_07 [deg] (e.g. +24.5 deg ahead -> -18.0 deg astern)
        p_ahead = float(np.clip(math.tan(math.radians(min(ahead_pitch_deg, 65.0))) / tan_phi_des, 0.50, 1.30))
        p_target_cpp = float(np.clip(math.tan(math.radians(max(astern_pitch_deg, -65.0))) / tan_phi_des, -0.98, -0.18))
    else:
        # Studio 3 spindle offset convention Delta_phi [deg] relative to design pitch (0 deg ahead -> -26..-30 deg astern)
        p_ahead = float(np.clip(math.tan(math.radians(phi_07_des_deg + ahead_pitch_deg)) / tan_phi_des, 0.55, 1.30))
        if explicit_ast:
            p_target_cpp = float(np.clip(-r_ast * (abs(astern_pitch_deg) / 26.0), -0.98, -0.06))
        else:
            p_target_cpp = -r_ast

    t_roll_cs = 2.0 * math.pi * math.sqrt(max(float(M_RB[3, 3] + M_A0[3, 3]), 1e-9) / max(m_disp * g * max(k1_gz, 1e-4), 1e-9))
    dt = float(np.clip(min(0.03 * t_char, 0.14 * t_roll_cs, 1.80 * tau_steer), 0.004, 0.35))
    max_steps = int(min(max(55.0 * t_char / dt, 500), 6000))

    # state = [u, v, p, r, x_n, y_n, phi, psi, delta, n_rps, pitch_norm]
    p_init = p_ahead if mode_res == "cpp_slew" else 1.0
    st_vec = np.array([U0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, n0, p_init], dtype=float)
    air_brake_engaged = False
    shaft_rev_time_s: Optional[float] = None
    stop_metrics: Optional[Dict[str, float]] = None
    post_stop_frames = 0
    path_s = 0.0

    hist_rows: List[List[float]] = []

    def _eval_forces_and_rhs(sv: np.ndarray, t_cur: float, air_engaged: bool) -> Tuple[np.ndarray, float, float]:
        u, v, p_r, r_y, _xn, _yn, phi, psi, delta, n_cur, p_cur = sv
        T_one, Q_hyd, _bp = wageningen_4quadrant_thrust_torque(
            u, n_cur, D_p, rho, w_wake, kt_poly, kq_poly, pitch_norm=p_cur
        )
        t_eff = t_ded if T_one >= 0.0 else 0.35 * t_ded
        X_prop = n_prop * (1.0 - t_eff) * T_one

        # Single-screw astern transverse "paddle-wheel" walk (stern kicks port Y < 0 -> bow sheers starboard N > 0)
        if n_prop == 1 and T_one < 0.0:
            walk_coeff = 0.095 if mode_res != "cpp_slew" else 0.065
            Y_walk = -walk_coeff * abs(T_one)
            N_walk = x_p * Y_walk
            K_walk = -0.35 * T * Y_walk
        else:
            Y_walk, N_walk, K_walk = 0.0, 0.0, 0.0

        # Prime-mover shaft / CPP actuator dynamics
        if t_cur < t_order:
            n_dot = (n0 - n_cur) / max(0.15 * t_char, 0.05)
            p_dot = 0.0
        elif mode_res == "cpp_slew":
            n_dot = (n0 - n_cur) / max(0.12 * t_char, 0.05)
            p_target = p_target_cpp
            slew_rate = abs(p_ahead - p_target) / max(slew_time_eff_s, 0.05)
            tau_p_servo = min(max(0.05 * slew_time_eff_s, 0.02), max(0.08 * t_char, 0.03))
            p_dot = float(np.clip((p_target - p_cur) / tau_p_servo, -slew_rate, slew_rate))
        elif mode_res == "electric_geared":
            n_target = -r_ast * n0
            ramp_rate = (1.0 + r_ast) * n0 / max(1.05 * t_char, 0.08)
            n_dot = float(np.clip((n_target - n_cur) / max(0.12 * t_char, 0.04), -ramp_rate, ramp_rate))
            p_dot = 0.0
        else:
            # Direct-drive 2-stroke diesel: fuel cutoff + motoring compression drag until air-start interlock engages
            p_dot = 0.0
            q_fric = (0.34 * Q0_abs * (n_cur / max(n0, 1e-6))) + 0.14 * Q0_abs * math.copysign(1.0, n_cur if abs(n_cur) > 1e-5 else 1.0)
            if not air_engaged:
                Q_eng = 0.0
            else:
                n_target = -r_ast * n0
                kp_air = 2.6 * Q0_abs / max(n0, 1e-6)
                Q_eng = float(np.clip(kp_air * (n_target - n_cur) - 0.85 * Q0_abs, -2.15 * Q0_abs, 0.0))
            n_dot = (Q_eng - Q_hyd - q_fric) / max(2.0 * math.pi * I_shaft, 1e-9)

        nu6 = np.array([u, v, 0.0, p_r, 0.0, r_y], dtype=float)
        c4 = ((m2c(M_RB, nu6) + m2c(M_A0, nu6)) @ nu6)[idx4]

        u_rat = float(np.clip(abs(u) / max(u_char_cs, 1e-4), 0.0, 1.5))
        dl_vec = DL4 @ np.array([u, v, p_r, r_y], dtype=float)
        dl_vec[0] = d1 * u + d2 * abs(u) * u + d3 * (u ** 3)
        dl_vec[1] *= 0.20 + 0.80 * u_rat
        dl_vec[3] *= 0.20 + 0.80 * u_rat

        v_loc = v + xs_st * r_y - z_cf_arm * p_r
        av_v = np.abs(v_loc) * v_loc
        Y_cf = -float(np.dot(w_strip, av_v))
        N_cf = -float(np.dot(xw_strip, av_v))
        K_cf = -z_cf_arm * Y_cf + k_pp * abs(p_r) * p_r
        x_cf_diss = c_x_ind * u * ((v * v + (0.25 * L * r_y) ** 2) / math.sqrt(u * u + v * v + 1e-6))
        d_nl = np.array([x_cf_diss, -Y_cf, -K_cf, -N_cf], dtype=float)

        phi_c = float(np.clip(phi, -1.05, 1.05))
        gz_val = k1_gz * phi_c + k3_gz * (phi_c ** 3) + k5_gz * (phi_c ** 5)
        g4 = np.array([0.0, 0.0, m_disp * g * gz_val, 0.0], dtype=float)

        delta_c = float(np.clip(delta, -d_max_rad, d_max_rad))
        beta_R = delta_c - gamma_R * math.atan2(-v - x_R * r_y, max(u, 0.15 * u_char_cs))
        abs_b = abs(beta_R)
        stall_f = 1.0 - 0.14 * min(abs_b / max(stall_rad, 0.1), 1.3) ** 3 if abs_b <= stall_rad else 0.86 * (stall_rad / abs_b)
        A0_cs = 0.25 * math.pi * (D_p ** 2)
        w_R_cs = float(act.get("w_R") or w_wake)
        kap_cs = float(act.get("kappa_slip") or 0.55)
        eta_cs = float(np.clip(D_p / max(math.sqrt(max(float(act.get("A_rudder_m2") or (0.018 * L * T)), 1e-6) * 1.80), 1e-6), 0.55, 0.92))
        q_ref_cs = max(float(act.get("q_rud_ref_Pa") or 1.0), 1.0)
        vr_cs = max(u, 0.0) * (1.0 - w_R_cs)
        if T_one > 0.0:
            vj_cs = math.sqrt(vr_cs ** 2 + (2.0 * T_one) / max(rho * A0_cs, 1e-9)) - vr_cs
            vs_cs = vr_cs + 2.0 * kap_cs * vj_cs * 0.82
            q_inst_cs = 0.5 * rho * (eta_cs * (vs_cs ** 2) + (1.0 - eta_cs) * (vr_cs ** 2))
        else:
            q_inst_cs = 0.22 * 0.5 * rho * (vr_cs ** 2)
        u_rud_fac = float(np.clip(q_inst_cs / q_ref_cs, 0.0, 2.5))

        tau4 = np.array(
            [
                X_prop + X_dd * (beta_R ** 2) * u_rud_fac,
                Y_walk + Y_d * beta_R * stall_f * u_rud_fac,
                K_walk + K_d * beta_R * stall_f * u_rud_fac,
                N_walk + N_d * beta_R * stall_f * u_rud_fac,
            ],
            dtype=float,
        )
        nu4_dot = M4_inv @ (tau4 - c4 - dl_vec - d_nl - g4)
        cp = math.cos(phi)
        cs, ss = math.cos(psi), math.sin(psi)
        xn_dot = u * cs - (v * cp) * ss
        yn_dot = u * ss + (v * cp) * cs
        phi_dot = p_r
        psi_dot = r_y * cp
        d_dot = float(np.clip((d_hold_rad - delta_c) / tau_steer, -rate_max, rate_max))

        rhs = np.array(
            [nu4_dot[0], nu4_dot[1], nu4_dot[2], nu4_dot[3], xn_dot, yn_dot, phi_dot, psi_dot, d_dot, n_dot, p_dot],
            dtype=float,
        )
        return rhs, X_prop, Y_walk

    _, xp0, yw0 = _eval_forces_and_rhs(st_vec, 0.0, False)
    hist_rows.append([0.0, *st_vec.tolist(), xp0, yw0, 0.0])
    if U0 <= 0.02:
        stop_metrics = {
            "stop_time_s": 0.0,
            "track_reach_m": 0.0,
            "head_reach_m": 0.0,
            "lateral_deviation_m": 0.0,
            "final_heading_deg": 0.0,
        }

    for k in range(1, max_steps + 1):
        t_prev = (k - 1) * dt
        t_now = k * dt
        if mode_res == "diesel_2stroke" and not air_brake_engaged and t_prev >= t_order:
            # Engage compressed-air astern start once shaft slows below 0.42 n0 or interlock timer elapses
            if st_vec[9] <= 0.42 * n0 or (t_prev - t_order) >= 1.15 * t_char:
                air_brake_engaged = True

        k1, _, _ = _eval_forces_and_rhs(st_vec, t_prev, air_brake_engaged)
        k2, _, _ = _eval_forces_and_rhs(st_vec + 0.5 * dt * k1, t_prev + 0.5 * dt, air_brake_engaged)
        k3, _, _ = _eval_forces_and_rhs(st_vec + 0.5 * dt * k2, t_prev + 0.5 * dt, air_brake_engaged)
        k4, xp_now, yw_now = _eval_forces_and_rhs(st_vec + dt * k3, t_now, air_brake_engaged)

        s_prev = st_vec.copy()
        st_vec = st_vec + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        ds_step = float(np.hypot(st_vec[4] - s_prev[4], st_vec[5] - s_prev[5]))
        prev_path_s = path_s
        path_s += ds_step

        if shaft_rev_time_s is None:
            if mode_res == "cpp_slew" and s_prev[10] > 0.0 >= st_vec[10]:
                f_r = s_prev[10] / max(s_prev[10] - st_vec[10], 1e-9)
                shaft_rev_time_s = t_prev + f_r * dt
            elif mode_res != "cpp_slew" and s_prev[9] > 0.0 >= st_vec[9]:
                f_r = s_prev[9] / max(s_prev[9] - st_vec[9], 1e-9)
                shaft_rev_time_s = t_prev + f_r * dt

        hist_rows.append([t_now, *st_vec.tolist(), xp_now, yw_now, path_s])

        if stop_metrics is None and s_prev[0] > 0.0 >= st_vec[0]:
            f_z = s_prev[0] / max(s_prev[0] - st_vec[0], 1e-9)
            stop_metrics = {
                "stop_time_s": t_prev + f_z * dt,
                "track_reach_m": prev_path_s + f_z * ds_step,
                "head_reach_m": float(s_prev[4] + f_z * (st_vec[4] - s_prev[4])),
                "lateral_deviation_m": float(s_prev[5] + f_z * (st_vec[5] - s_prev[5])),
                "final_heading_deg": math.degrees(float(s_prev[7] + f_z * (st_vec[7] - s_prev[7]))),
            }
        elif stop_metrics is not None:
            post_stop_frames += 1
            if post_stop_frames >= max(8, int(0.9 * t_char / dt)):
                break

    h_arr = np.asarray(hist_rows, dtype=float)
    if stop_metrics is None:
        stop_metrics = {
            "stop_time_s": float(h_arr[-1, 0]),
            "track_reach_m": float(h_arr[-1, 14]),
            "head_reach_m": float(h_arr[-1, 5]),
            "lateral_deviation_m": float(h_arr[-1, 6]),
            "final_heading_deg": math.degrees(float(h_arr[-1, 8])),
        }

    tr_reach_L = stop_metrics["track_reach_m"] / L
    hd_reach_L = stop_metrics["head_reach_m"] / L
    lat_dev_L = stop_metrics["lateral_deviation_m"] / L
    # IMO MSC.137(76) §5.3.3: 15 L standard; up to 20 L for heavy full-form low-Fn vessels where 15 L is impracticable
    cb_cs = float(meta.get("CB") or 0.55)
    fn_cs = float(meta.get("Fn") or 0.20)
    lam_cs = max(float(fossen_data.get("scale_ratio") or 1.0), 1.0)
    eval_sf_cs = float(fossen_data.get("evaluated_scale_factor") or 1.0)
    sf_ship_cs = (lam_cs / max(eval_sf_cs, 1e-6)) if (L < 25.0 and lam_cs > 1.05) else 1.0
    disp_ship_t = (m_disp * (sf_ship_cs ** 3) * (1025.0 / max(rho, 1.0))) / 1000.0
    if cb_cs >= 0.78 and disp_ship_t >= 60000.0 and fn_cs <= 0.19:
        imo_limit_L = round(min(20.0, 15.0 + 5.0 * min((disp_ship_t - 60000.0) / 140000.0, 1.0)), 2)
    else:
        imo_limit_L = 15.0
    pass_stop = bool(tr_reach_L <= imo_limit_L)

    step_c = max(1, len(h_arr) // 160)
    h_sub = h_arr[::step_c]
    if len(h_arr) > 1 and h_sub[-1, 0] < h_arr[-1, 0]:
        h_sub = np.vstack([h_sub, h_arr[-1:]])

    # Small dynamic bow-down / stern-squat pitch angle proportional to braking thrust for realistic 3D replay
    g55 = max(float(m6["G"][4][4]), 1.0)
    z_p_arm = float(act["z_p_m"])
    theta_deg_arr = [round(math.degrees(float((xp_v * z_p_arm) / g55)) * 2.5, 3) for xp_v in h_sub[:, 12]]

    if mode_res == "cpp_slew":
        denom_p = max(p_ahead - p_target_cpp, 1e-6)
        cpp_pitch_deg_arr = [
            round(float(ahead_pitch_deg + ((p_ahead - float(pv)) / denom_p) * (astern_pitch_deg - ahead_pitch_deg)), 3)
            for pv in h_sub[:, 11]
        ]
    else:
        cpp_pitch_deg_arr = [0.0 for _ in h_sub[:, 0]]

    t_s_out = [round(float(x), 3) for x in h_sub[:, 0]]
    pitch_norm_out = [round(float(x), 4) for x in h_sub[:, 11]]
    rev_t_eff = float(shaft_rev_time_s or (0.6 * stop_metrics["stop_time_s"]))
    x_rev_m = float(np.interp(rev_t_eff, h_arr[:, 0], h_arr[:, 5])) if len(h_arr) >= 2 else 0.0
    y_rev_m = float(np.interp(rev_t_eff, h_arr[:, 0], h_arr[:, 6])) if len(h_arr) >= 2 else 0.0

    return _to_builtin(
        {
            "machinery_mode_requested": mode_req,
            "machinery_mode": mode_res,
            "machinery_label": CRASH_STOP_MODES[mode_res],
            "modes_available": [
                {"id": k, "label": v}
                for k, v in CRASH_STOP_MODES.items()
                if is_cpp_prop or k != "cpp_slew"
            ],
            "astern_rpm_ratio": round(r_ast, 3),
            "rudder_hold_deg": round(math.degrees(d_hold_rad), 2),
            "cpp_slew_time_s": round(slew_time_eff_s, 3) if mode_res == "cpp_slew" else None,
            "cpp_ahead_pitch_deg": round(ahead_pitch_deg, 3) if mode_res == "cpp_slew" else 0.0,
            "cpp_astern_pitch_deg": round(astern_pitch_deg, 3) if mode_res == "cpp_slew" else 0.0,
            "single_screw_walk_active": bool(n_prop == 1),
            "imo_track_reach_limit_L": imo_limit_L,
            "track_reach_pass": pass_stop,
            "track_reach_m": round(stop_metrics["track_reach_m"], 3),
            "track_reach_over_L": round(tr_reach_L, 3),
            "head_reach_m": round(stop_metrics["head_reach_m"], 3),
            "head_reach_over_L": round(hd_reach_L, 3),
            "lateral_deviation_m": round(stop_metrics["lateral_deviation_m"], 3),
            "lateral_deviation_over_L": round(lat_dev_L, 4),
            "final_heading_deg": round(stop_metrics["final_heading_deg"], 2),
            "stop_time_s": round(stop_metrics["stop_time_s"], 2),
            "shaft_reversal_time_s": round(float(shaft_rev_time_s or (0.6 * stop_metrics["stop_time_s"])), 2),
            "peak_astern_thrust_N": round(float(np.min(h_arr[:, 12])), 2),
            "t_s": t_s_out,
            "x_over_L": [round(float(x / L), 4) for x in h_sub[:, 5]],
            "y_over_L": [round(float(x / L), 4) for x in h_sub[:, 6]],
            "u_over_U0": [round(float(x / max(U0, 1e-6)), 4) for x in h_sub[:, 1]],
            "n_over_n0": [round(float(x / max(n0, 1e-6)), 4) for x in h_sub[:, 10]],
            "n_rps": [round(float(x), 4) for x in h_sub[:, 10]],
            "n_rpm": [round(60.0 * float(x), 2) for x in h_sub[:, 10]],
            "pitch_norm": pitch_norm_out,
            "cpp_pitch_deg": cpp_pitch_deg_arr,
            "X_prop_N": [round(float(x), 2) for x in h_sub[:, 12]],
            "psi_deg": [round(float(math.degrees(x)), 3) for x in h_sub[:, 8]],
            "replay_3d": _build_replay_3d_payload(
                title=f"IMO Crash-Stop · {CRASH_STOP_MODES[mode_res]}",
                kind="crash_stop",
                L_m=L,
                U0_ms=U0,
                n0_rps=n0,
                waypoints_m=[],
                t_s=t_s_out,
                x_m=[round(float(x), 3) for x in h_sub[:, 5]],
                y_m=[round(float(x), 3) for x in h_sub[:, 6]],
                z_m=[0.0 for _ in h_sub[:, 0]],
                phi_deg=[round(float(math.degrees(x)), 3) for x in h_sub[:, 7]],
                theta_deg=theta_deg_arr,
                psi_deg=[round(float(math.degrees(x)), 3) for x in h_sub[:, 8]],
                u_ms=[round(float(x), 4) for x in h_sub[:, 1]],
                v_ms=[round(float(x), 4) for x in h_sub[:, 2]],
                n_rps=[round(float(x), 4) for x in h_sub[:, 10]],
                pitch_norm=pitch_norm_out,
                cpp_pitch_deg=cpp_pitch_deg_arr,
                delta_deg=[round(float(math.degrees(x)), 3) for x in h_sub[:, 9]],
                is_cpp=(mode_res == "cpp_slew"),
                propulsor_kind="cpp" if mode_res == "cpp_slew" else str(act.get("propulsor_kind") or "fpp"),
                cpp_mode="cpp_slew" if mode_res == "cpp_slew" else "fixed",
                n_propellers=n_prop,
                Z_blades=int(act.get("Z_blades") or (5 if mode_res == "cpp_slew" else 4)),
                D_prop_m=D_p,
                phi_07_design_deg=phi_07_des_deg,
                markers={
                    "track_reach_m": round(stop_metrics["track_reach_m"], 3),
                    "track_reach_over_L": round(tr_reach_L, 3),
                    "imo_track_reach_limit_L": imo_limit_L,
                    "track_reach_pass": pass_stop,
                    "head_reach_m": round(stop_metrics["head_reach_m"], 3),
                    "head_reach_over_L": round(hd_reach_L, 3),
                    "lateral_deviation_m": round(stop_metrics["lateral_deviation_m"], 3),
                    "lateral_deviation_over_L": round(lat_dev_L, 4),
                    "stop_time_s": round(stop_metrics["stop_time_s"], 2),
                    "shaft_reversal_time_s": round(rev_t_eff, 2),
                    "rev_pt_m": [round(x_rev_m, 3), round(y_rev_m, 3)],
                    "stop_pt_m": [round(stop_metrics["head_reach_m"], 3), round(stop_metrics["lateral_deviation_m"], 3)],
                    "machinery_mode": mode_res,
                    "machinery_label": CRASH_STOP_MODES[mode_res],
                    "cpp_ahead_pitch_deg": round(ahead_pitch_deg, 2) if mode_res == "cpp_slew" else 0.0,
                    "cpp_astern_pitch_deg": round(astern_pitch_deg, 2) if mode_res == "cpp_slew" else 0.0,
                },
            ),
        }
    )


# --------------------------------------------------------------------------------------
# Track 2: Closed-Loop Fossen ILOS + PID Waypoint Autopilot & 6-DOF Sea-Trial Replay
# --------------------------------------------------------------------------------------
MISSION_PRESETS: Dict[str, Dict[str, Any]] = {
    "harbor_sbend": {
        "id": "harbor_sbend",
        "label": "Harbor S-Bend Approach Channel",
        "waypoints_over_L": [[0.0, 0.0], [5.5, 0.0], [12.5, 3.2], [19.5, 3.2], [26.5, -1.6], [33.0, -1.6]],
    },
    "williamson_mob": {
        "id": "williamson_mob",
        "label": "IMO Williamson Man-Overboard Recovery",
        "waypoints_over_L": [[0.0, 0.0], [4.5, 0.0], [8.0, 2.0], [7.8, 5.2], [4.2, 5.4], [1.2, 2.2], [-2.5, 0.0], [-8.5, 0.0]],
    },
    "survey_grid": {
        "id": "survey_grid",
        "label": "Autonomous Lawn-Mower Survey Grid",
        "waypoints_over_L": [[0.0, 0.0], [11.0, 0.0], [13.2, 2.2], [11.0, 4.4], [0.0, 4.4], [-2.2, 6.6], [0.0, 8.8], [11.0, 8.8]],
    },
    "custom": {
        "id": "custom",
        "label": "Custom Waypoint Mission",
        "waypoints_over_L": [[0.0, 0.0], [6.0, 0.0], [12.0, 4.0], [18.0, 2.0], [24.0, 6.0]],
    },
}


def _wrap_pi(ang: float) -> float:
    return math.atan2(math.sin(ang), math.cos(ang))


def simulate_autopilot_mission(
    fossen_data: Dict[str, Any],
    *,
    mission_id: str = "harbor_sbend",
    waypoints_over_L: Optional[Sequence[Sequence[float]]] = None,
    current_speed_kn: float = 0.8,
    current_dir_deg: float = 90.0,
    wind_speed_kn: float = 12.0,
    wind_dir_deg: float = 135.0,
    include_waves: bool = True,
    lookahead_L: float = 2.6,
    propulsor_kind: Optional[str] = None,
    cpp_mode: Optional[str] = None,
    cpp_ahead_pitch_deg: Optional[float] = None,
    twin_diff_rpm_pct: float = 0.0,
    rudder_jam_deg: Optional[float] = None,
) -> Dict[str, Any]:
    """Run a closed-loop Fossen Integral Line-of-Sight (ILOS) + Pole-Placement PID heading & speed/CPP autopilot
    mission under ocean current, CAD-projected wind, wave drift, and optional twin-screw differential-thrust
    rudder-jam survivability control.
    """
    meta = fossen_data["metadata"]
    m6 = fossen_data["matrices_6dof"]
    nl = fossen_data["nonlinear"]
    act = fossen_data["actuators"]
    nom = fossen_data["nomoto"]
    stations = fossen_data.get("stations") or []

    L = float(meta["L_wl_m"])
    B = float(meta["B_wl_m"])
    T = float(meta["T_m"])
    rho = float(meta["rho_kg_m3"])
    g = float(meta["g_m_s2"])
    m_disp = float(meta["mass_kg"])
    U0 = float(meta["U0_ms"])

    preset = MISSION_PRESETS.get(str(mission_id or "harbor_sbend"), MISSION_PRESETS["harbor_sbend"])
    if waypoints_over_L is not None and len(waypoints_over_L) >= 2:
        wps_L = [[float(p[0]), float(p[1])] for p in waypoints_over_L]
    else:
        wps_L = [list(p) for p in preset["waypoints_over_L"]]
    wps_m = np.array([[p[0] * L, p[1] * L] for p in wps_L], dtype=float)

    # Froude-scale environmental speeds if active model is a tow-tank model (L < 25m with scale_ratio > 1)
    lam_cfg = max(float(fossen_data.get("scale_ratio") or 1.0), 1.0)
    eval_sf = float(fossen_data.get("evaluated_scale_factor") or 1.0)
    vel_env_scale = (1.0 / math.sqrt(lam_cfg)) if (L < 25.0 and lam_cfg > 1.05 and eval_sf <= 1.01) else 1.0

    Vc_ms = float(np.clip(na.knots_to_ms(max(float(current_speed_kn), 0.0)) * vel_env_scale, 0.0, 0.42 * U0))
    beta_c = math.radians(float(current_dir_deg))
    uc_n = Vc_ms * math.cos(beta_c)
    vc_n = Vc_ms * math.sin(beta_c)

    Vw_ms = max(float(na.knots_to_ms(max(float(wind_speed_kn), 0.0)) * vel_env_scale), 0.0)
    beta_w = math.radians(float(wind_dir_deg))
    uw_n = Vw_ms * math.cos(beta_w)
    vw_n = Vw_ms * math.sin(beta_w)
    rho_air = 1.225
    wind_meta = meta.get("windage") or {}
    A_fw = float(wind_meta.get("A_frontal_m2") or (0.85 * B * (1.25 * T)))
    A_lw = float(wind_meta.get("A_lateral_m2") or (0.72 * L * (1.25 * T)))
    z_lw_arm = abs(float(wind_meta.get("z_lateral_m") or (-0.9 * T)))

    # Wave drift + 1st-order wave heave/roll/pitch synthesis for 6-DOF 3D Sea-Trial Replay
    wl_info = fossen_data.get("wave_loads") or {}
    x_wd_mean = float(wl_info.get("X_wave_drift_mean_N") or (-0.035 * abs(float(nl["surge"]["R_T_at_U0_N"])))) if include_waves else 0.0
    wave_hdg_rad = math.radians(float(wl_info.get("heading_deg") or 150.0))

    M_RB = np.asarray(m6["M_RB"], dtype=float)
    M_A0 = np.asarray(m6["M_A_zero_freq"], dtype=float)
    D_L = np.asarray(m6["D_L"], dtype=float)
    idx4 = [0, 1, 3, 5]
    MA4 = reduce_matrix(M_A0, idx4)
    M4_inv = np.linalg.inv(reduce_matrix(M_RB + M_A0, idx4))
    DL4 = reduce_matrix(D_L, idx4)

    xs_st = np.array([float(s["x_b_m"]) for s in stations], dtype=float) if stations else np.linspace(-0.48 * L, 0.48 * L, 21)
    t_cd_st = (
        np.array([float(s["T_m"]) * float(s["cd_2d"]) * float(nl["crossflow_scale"]) for s in stations], dtype=float)
        if stations
        else np.full_like(xs_st, 0.8 * T)
    )
    dx_w = np.zeros_like(xs_st)
    dx_w[1:-1] = 0.5 * (xs_st[2:] - xs_st[:-2])
    dx_w[0] = 0.5 * (xs_st[1] - xs_st[0])
    dx_w[-1] = 0.5 * (xs_st[-1] - xs_st[-2])
    w_strip = 0.5 * rho * t_cd_st * dx_w
    xw_strip = xs_st * w_strip
    z_cf_arm = 0.42 * T

    d1, d2, d3 = -float(nl["surge"]["X_u"]), -float(nl["surge"]["X_uu"]), -float(nl["surge"]["X_uuu"])
    k_pp = float(nl["roll_quad_K_pp"])
    k1_gz, k3_gz, k5_gz = [float(c) for c in nl["gz_poly_rad"][:3]]
    y_phi_ap = float(nl.get("Y_phi_prime") or 0.0)
    n_phi_ap = float(nl.get("N_phi_prime") or 0.0)
    y_vphi_ap = float(nl.get("Y_vphi_prime") or 0.0)
    n_vphi_ap = float(nl.get("N_vphi_prime") or 0.0)

    n0 = float(act["n0_rps"])
    D_p = float(act["D_m"])
    n_prop = int(act["n_propellers"])
    t_ded = float(act["t_deduction"])
    w_wake = float(act["w_wake"])
    kt_poly = act["KT_poly"]
    kq_poly = act["KQ_poly"]
    x_R = float(act["x_R_m"])
    Y_d = float(act["Y_delta_N_rad"])
    N_d = float(act["N_delta_Nm_rad"])
    K_d = float(act["K_delta_Nm_rad"])
    X_dd = float(act["X_deltadelta_N_rad2"])
    gamma_R = float(act.get("gamma_R") or 0.42)
    d_max_rad = math.radians(float(act["delta_max_deg"]))
    stall_rad = math.radians(float(act["delta_stall_deg"]))
    rate_max = math.radians(float(act["delta_rate_max_deg_s"]))
    c_x_ind = 0.045 * rho * L * T

    # Exact pole-placement PID heading gains stabilizing BOTH course-stable (C' > 0) and course-unstable (C' < 0) hulls!
    u_lin_base = max(U0, 0.18 * math.sqrt(max(g * T, 0.05)))
    u_ap_target = max(0.62 * n0 * D_p, 0.45 * math.sqrt(max(g * T, 0.05))) if U0 < 0.05 else max(U0, 0.55 * math.sqrt(max(g * T, 0.05)))
    t_char = L / u_ap_target
    tau_steer = max(0.035 * t_char, 0.02)
    wn_pid = 1.45 / t_char
    zeta_pid = 0.92
    if U0 >= 0.05 and bool(nom.get("course_stable", True)) and float(nom.get("K_1_s") or 0.0) > 1e-5 and float(nom.get("T_s") or 0.0) > 0.0:
        K_nom = max(float(nom["K_1_s"]), 0.12 / t_char)
        T_nom = float(np.clip(float(nom["T_s"]), 0.35 * t_char, 5.5 * t_char))
        Kp_psi = float(np.clip((T_nom * (wn_pid ** 2)) / K_nom, 0.85, 4.5))
        Kd_psi = float(np.clip((2.0 * zeta_pid * wn_pid * T_nom - 1.0) / K_nom, 0.35 * t_char, 4.2 * t_char))
    else:
        # Course-unstable hull (C' < 0) or bollard transit (U0 == 0): Routh-Hurwitz pole placement on I_eff * r_dot + N_r_eff * r = N_delta * delta
        I_eff_yaw = float(M_RB[5, 5] + M_A0[5, 5])
        N_d_eff = max(abs(N_d), 0.01 * I_eff_yaw / (t_char ** 2))
        munk_stiff = abs(float(M_A0[1, 1] - M_A0[0, 0])) * (u_ap_target ** 2)
        kp_routh = 1.85 * munk_stiff / N_d_eff
        # Effective unstable yaw damping N_r_eff <= 0 increases required derivative yaw-rate feedback Kd_psi!
        N_r_eff = min(float(D_L[5, 5]) - abs(float(M_A0[1, 1] - M_A0[0, 0])) * u_ap_target, 0.0)
        Kp_psi = float(np.clip(max((I_eff_yaw * (wn_pid ** 2)) / N_d_eff, kp_routh), 1.25, 3.4))
        Kd_psi = float(np.clip((2.0 * zeta_pid * math.sqrt(Kp_psi * N_d_eff * I_eff_yaw) - N_r_eff) / N_d_eff, 0.55 * t_char, 2.8 * t_char))
    Ki_psi = 0.08 * wn_pid * Kp_psi

    # ILOS guidance parameters (Fossen 2021 Eq. 12.104-12.107)
    delta_look = max(float(lookahead_L), 1.4) * L
    kappa_ilos = 0.32 / max(float(lookahead_L), 1.4)
    r_accept = 1.65 * L

    # Resolve propulsor kind & CPP pitch-scheduling law ("combinator" vs "pto_constant_rpm")
    if propulsor_kind is not None and str(propulsor_kind).strip():
        kind_res = str(propulsor_kind).strip().lower()
    else:
        kind_res = "cpp" if bool(act.get("is_cpp", False)) else str(act.get("propulsor_kind") or "fpp").strip().lower()
    is_cpp_ap = kind_res == "cpp"
    cpp_mode_raw = str(cpp_mode if cpp_mode is not None else (act.get("cpp_mode") or "combinator")).strip().lower()
    cpp_mode_res = "pto_constant_rpm" if ("pto" in cpp_mode_raw or "constant" in cpp_mode_raw) else "combinator"

    phi_07_des_deg = float(act.get("phi_07_design_deg") or 24.4)
    tan_phi_des = math.tan(math.radians(max(phi_07_des_deg, 8.0)))
    base_dphi_deg = float(
        cpp_ahead_pitch_deg
        if cpp_ahead_pitch_deg is not None
        else (act.get("cpp_ahead_pitch_deg") if act.get("cpp_ahead_pitch_deg") is not None else 0.0)
    )
    if abs(base_dphi_deg) > 12.0:
        base_dphi_deg = base_dphi_deg - phi_07_des_deg
    p_base = float(np.clip(math.tan(math.radians(phi_07_des_deg + base_dphi_deg)) / tan_phi_des, 0.65, 1.25))
    comb_tbl = act.get("cpp_combinator") if isinstance(act.get("cpp_combinator"), dict) else None
    _, Q0_nom_ap, _ = wageningen_4quadrant_thrust_torque(U0, n0, D_p, rho, w_wake, kt_poly, kq_poly, pitch_norm=p_base)
    Q0_abs_ap = max(abs(Q0_nom_ap), 1e-6)

    # Initialize aligned on first leg
    psi_init = math.atan2(wps_m[1, 1] - wps_m[0, 1], wps_m[1, 0] - wps_m[0, 0])
    jam_active = rudder_jam_deg is not None
    d_jam_rad = math.radians(float(np.clip(float(rudder_jam_deg), -35.0, 35.0))) if jam_active else 0.0
    # state = [u, v, p, r, x_n, y_n, phi, psi, delta]
    st_vec = np.array([u_ap_target, 0.0, 0.0, 0.0, wps_m[0, 0], wps_m[0, 1], 0.0, psi_init, d_jam_rad], dtype=float)
    y_int = 0.0
    psi_err_int = 0.0
    u_err_int = 0.0
    p_state = p_base if is_cpp_ap else 1.0
    seg_idx = 0

    total_leg_dist = float(np.sum(np.hypot(np.diff(wps_m[:, 0]), np.diff(wps_m[:, 1]))))
    t_roll_ap = 2.0 * math.pi * math.sqrt(max(float(M_RB[3, 3] + M_A0[3, 3]), 1e-9) / max(m_disp * g * max(k1_gz, 1e-4), 1e-9))
    dt = float(np.clip(min(0.04 * t_char, 0.14 * t_roll_ap, 1.80 * tau_steer), 0.004, 0.45))
    max_steps = int(min(max((3.40 if U0 < 0.05 else 1.65) * (total_leg_dist / max(u_ap_target, 0.05)) / dt, 400), 9000))
    # Hydraulic CPP spindle servo slew rate limit (~3.8 deg/s full-scale, Froude-scaled at model scale)
    max_dphi_rate_deg_s = 3.8 / max(vel_env_scale, 1e-3)

    def _rhs_ap(sv: np.ndarray, d_cmd: float, n_cmd: float, p_cmd: float, diff_pct: float) -> np.ndarray:
        u, v, p_r, r_y, _xn, _yn, phi, psi, delta = sv
        delta = d_jam_rad if jam_active else float(np.clip(delta, -d_max_rad, d_max_rad))
        cs, ss = math.cos(psi), math.sin(psi)
        cp = math.cos(phi)

        # Exact irrotational ocean current kinematics (Fossen 2011, Ch. 8):
        # nu_r = nu - nu_c, nu_c_dot = [-S(omega) @ v_c_b, 0_3]
        wc_b = (-uc_n * ss + vc_n * cs) * math.sin(phi)
        nu_rb6 = np.array([u, v, wc_b, p_r, 0.0, r_y], dtype=float)
        nu_c6, nu_rel6, nu_c_dot6 = ocean_current_kinematics(phi, 0.0, psi, nu_rb6, [uc_n, vc_n, 0.0])
        nu_rel6[2] = 0.0  # 4-DOF hull has zero relative heave velocity in water
        ur, vr = float(nu_rel6[0]), float(nu_rel6[1])
        c4 = (m2c(M_RB, nu_rb6) @ nu_rb6 + m2c(M_A0, nu_rel6) @ nu_rel6)[idx4]
        ma_nuc_dot4 = MA4 @ nu_c_dot6[idx4]

        if U0 < 0.05:
            # Match linear circulation lift & rotary damping strictly to instantaneous ur / u_lin_base so Munk moment never outgrows Kutta lift!
            u_scale_dl = max(ur, 0.25 * u_lin_base) / max(u_lin_base, 1e-4)
        else:
            u_rat = float(np.clip(max(ur, 0.0) / max(u_ap_target, 1e-4), 0.0, 1.5))
            u_scale_dl = 0.25 + 0.75 * u_rat
        dl_vec = DL4 @ np.array([ur, vr, p_r, r_y], dtype=float)
        dl_vec[0] = d1 * ur + d2 * abs(ur) * ur + d3 * (ur ** 3)
        dl_vec[1] *= u_scale_dl
        dl_vec[3] *= u_scale_dl

        v_loc = vr + xs_st * r_y - z_cf_arm * p_r
        av_v = np.abs(v_loc) * v_loc
        Y_cf = -float(np.dot(w_strip, av_v))
        N_cf = -float(np.dot(xw_strip, av_v))
        K_cf = -z_cf_arm * Y_cf + k_pp * abs(p_r) * p_r

        phi_c = float(np.clip(phi, -1.05, 1.05))
        q_u2_f_ap = 0.5 * rho * (L ** 2) * (max(ur, 0.0) ** 2)
        q_u2_m_ap = q_u2_f_ap * L
        vp_ap = vr / max(abs(ur), 0.15 * u_ap_target)
        Y_heel = q_u2_f_ap * (y_phi_ap * phi_c + y_vphi_ap * vp_ap * abs(phi_c))
        N_heel = q_u2_m_ap * (n_phi_ap * phi_c + n_vphi_ap * vp_ap * abs(phi_c))

        x_cf_diss = c_x_ind * ur * ((vr * vr + (0.25 * L * r_y) ** 2) / math.sqrt(ur * ur + vr * vr + 1e-6))
        d_nl = np.array([x_cf_diss, -Y_cf - Y_heel, -K_cf, -N_cf - N_heel], dtype=float)

        gz_val = k1_gz * phi_c + k3_gz * (phi_c ** 3) + k5_gz * (phi_c ** 5)
        g4 = np.array([0.0, 0.0, m_disp * g * gz_val, 0.0], dtype=float)

        fx_mmg, fy_mmg, fk_mmg, fn_mmg, _, _ = _eval_asymmetric_twin_mmg_forces(
            ur,
            vr,
            r_y,
            delta,
            n_cmd,
            p_cmd,
            act,
            U0,
            L,
            B,
            rho,
            twin_diff_rpm_pct=diff_pct,
            single_rudder_jam=bool(jam_active and abs(d_jam_rad) > 1e-4),
        )

        # Aerodynamic Blendermann wind loads using CAD-projected above-waterline areas + mean wave drift
        ur_w = u - (uw_n * cs + vw_n * ss)
        vr_w = v - (-uw_n * ss + vw_n * cs)
        V_rw2 = ur_w * ur_w + vr_w * vr_w
        if V_rw2 > 1e-6 and Vw_ms > 0.01:
            gam_w = math.atan2(-vr_w, -ur_w)
            X_wind = 0.5 * rho_air * V_rw2 * A_fw * (0.62 * math.cos(gam_w))
            Y_wind = 0.5 * rho_air * V_rw2 * A_lw * (0.82 * math.sin(gam_w))
            N_wind = 0.5 * rho_air * V_rw2 * A_lw * L * (0.14 * math.sin(2.0 * gam_w))
            K_wind = z_lw_arm * Y_wind
        else:
            X_wind, Y_wind, K_wind, N_wind = 0.0, 0.0, 0.0, 0.0

        rel_wave = wave_hdg_rad - psi
        X_wd = abs(x_wd_mean) * math.cos(rel_wave)
        Y_wd = 0.45 * abs(x_wd_mean) * math.sin(rel_wave)
        N_wd = 0.06 * L * abs(x_wd_mean) * math.sin(2.0 * rel_wave)

        tau4 = np.array(
            [
                fx_mmg + X_wind + X_wd,
                fy_mmg + Y_wind + Y_wd,
                fk_mmg + K_wind,
                fn_mmg + N_wind + N_wd,
            ],
            dtype=float,
        )
        # Include +M_A4 @ nu_c_dot4 so M_A acts strictly on relative water acceleration d(nu_r)/dt!
        nu4_dot = M4_inv @ (tau4 + ma_nuc_dot4 - c4 - dl_vec - d_nl - g4)
        xn_dot = ur * cs - (vr * cp) * ss + uc_n
        yn_dot = ur * ss + (vr * cp) * cs + vc_n
        if jam_active:
            d_dot = 0.0
        else:
            d_target = float(np.clip(d_cmd, -d_max_rad, d_max_rad))
            d_dot = float(np.clip((d_target - delta) / tau_steer, -rate_max, rate_max))
            if (delta >= d_max_rad and d_dot > 0.0) or (delta <= -d_max_rad and d_dot < 0.0):
                d_dot = 0.0
        return np.array([nu4_dot[0], nu4_dot[1], nu4_dot[2], nu4_dot[3], xn_dot, yn_dot, p_r, r_y * cp, d_dot], dtype=float)

    ap_rows: List[List[float]] = []

    for k in range(max_steps + 1):
        t_now = k * dt
        p0 = wps_m[seg_idx]
        p1 = wps_m[seg_idx + 1]
        dx_seg = float(p1[0] - p0[0])
        dy_seg = float(p1[1] - p0[1])
        L_seg = max(math.hypot(dx_seg, dy_seg), 1e-6)
        pi_p = math.atan2(dy_seg, dx_seg)

        s_along = (st_vec[4] - p0[0]) * math.cos(pi_p) + (st_vec[5] - p0[1]) * math.sin(pi_p)
        y_e = -(st_vec[4] - p0[0]) * math.sin(pi_p) + (st_vec[5] - p0[1]) * math.cos(pi_p)

        if seg_idx < len(wps_m) - 2 and (L_seg - s_along) <= r_accept:
            seg_idx += 1
            p0 = wps_m[seg_idx]
            p1 = wps_m[seg_idx + 1]
            dx_seg = float(p1[0] - p0[0])
            dy_seg = float(p1[1] - p0[1])
            L_seg = max(math.hypot(dx_seg, dy_seg), 1e-6)
            pi_p = math.atan2(dy_seg, dx_seg)
            s_along = (st_vec[4] - p0[0]) * math.cos(pi_p) + (st_vec[5] - p0[1]) * math.sin(pi_p)
            y_e = -(st_vec[4] - p0[0]) * math.sin(pi_p) + (st_vec[5] - p0[1]) * math.cos(pi_p)
            y_int *= 0.35  # Gentle integral decay across leg transition to avoid turn overshoot

        # ILOS guidance law
        psi_d = pi_p - math.atan((y_e + kappa_ilos * y_int) / delta_look)
        psi_tilde = _wrap_pi(psi_d - st_vec[7])
        d_cmd = float(np.clip(Kp_psi * psi_tilde - Kd_psi * st_vec[3] + Ki_psi * psi_err_int, -d_max_rad, d_max_rad))

        # Surge speed & CPP pitch-scheduling governor ("combinator" vs "pto_constant_rpm" vs FPP)
        u_err = u_ap_target - st_vec[0]
        u_err_norm = u_err / max(u_ap_target, 0.1)
        turn_load = abs(st_vec[8]) / max(d_max_rad, 0.1)
        if not is_cpp_ap:
            n_hi_ap = 1.65 if U0 < 0.05 else 1.38
            n_cmd = float(np.clip(n0 * (1.0 + 0.55 * u_err_norm + 0.08 * u_err_int), 0.55 * n0, n_hi_ap * n0))
            p_des = 1.0
            p_state = 1.0
            cpp_pitch_deg_cur = 0.0
            speed_sat = not (0.56 * n0 < n_cmd < (n_hi_ap - 0.01) * n0)
        elif cpp_mode_res == "pto_constant_rpm":
            # Constant-frequency synchronous PTO shaft generator mode: lock RPM strictly at n0, govern thrust via blade pitch Delta_phi
            n_cmd = n0
            p_des = float(np.clip(p_base + 0.90 * u_err_norm + 0.14 * u_err_int + 0.09 * turn_load, 0.35, 1.32))
            if k > 0:
                cur_dphi = math.degrees(math.atan(p_state * tan_phi_des)) - phi_07_des_deg
                des_dphi = math.degrees(math.atan(p_des * tan_phi_des)) - phi_07_des_deg
                step_dphi = float(np.clip(des_dphi - cur_dphi, -max_dphi_rate_deg_s * dt, max_dphi_rate_deg_s * dt))
                cpp_pitch_deg_cur = cur_dphi + step_dphi
                p_state = float(np.clip(math.tan(math.radians(phi_07_des_deg + cpp_pitch_deg_cur)) / tan_phi_des, 0.35, 1.32))
            else:
                cpp_pitch_deg_cur = math.degrees(math.atan(p_state * tan_phi_des)) - phi_07_des_deg
            speed_sat = not (0.37 < p_des < 1.30)
        else:
            # Coordinated CPP Combinator schedule: co-modulate shaft speed N(t) and blade pitch Delta_phi(t) with torque protection
            if comb_tbl is not None:
                v_dem_kn = na.ms_to_knots(max(u_ap_target * (1.0 + 0.55 * u_err_norm + 0.08 * u_err_int), 0.25 * u_ap_target))
                v_grid = np.asarray(comb_tbl["V_s_kn"], dtype=float)
                n_grid = np.asarray(comb_tbl["N_rpm"], dtype=float) / 60.0
                dp_grid = np.asarray(comb_tbl["delta_phi_deg"], dtype=float)
                v_ref_kn = na.ms_to_knots(u_ap_target)
                n_ref = max(float(np.interp(v_ref_kn, v_grid, n_grid)), 0.1)
                n_cmd = float(np.clip(n0 * (float(np.interp(v_dem_kn, v_grid, n_grid)) / n_ref), 0.60 * n0, 1.25 * n0))
                dphi_sched = float(np.interp(v_dem_kn, v_grid, dp_grid)) + 1.15 * turn_load
                p_des = float(np.clip(math.tan(math.radians(phi_07_des_deg + dphi_sched)) / tan_phi_des, 0.55, 1.26))
            else:
                n_cmd = float(np.clip(n0 * (1.0 + 0.48 * u_err_norm + 0.07 * u_err_int + 0.03 * turn_load), 0.62 * n0, 1.25 * n0))
                p_des = float(np.clip(p_base + 0.22 * u_err_norm + 0.035 * u_err_int + 0.025 * turn_load, 0.78, 1.18))
            # Prime-mover thermal torque-envelope pitch-back protection during severe overload (> 128% MCR torque)
            ur_est = st_vec[0] - (uc_n * math.cos(st_vec[7]) + vc_n * math.sin(st_vec[7]))
            _, q_est, _ = wageningen_4quadrant_thrust_torque(ur_est, n_cmd, D_p, rho, w_wake, kt_poly, kq_poly, pitch_norm=p_des)
            if abs(q_est) > 1.28 * Q0_abs_ap:
                overload_ratio = (abs(q_est) / Q0_abs_ap) - 1.28
                p_des = max(0.75, p_des - 0.12 * overload_ratio)
            if k > 0:
                cur_dphi = math.degrees(math.atan(p_state * tan_phi_des)) - phi_07_des_deg
                des_dphi = math.degrees(math.atan(p_des * tan_phi_des)) - phi_07_des_deg
                step_dphi = float(np.clip(des_dphi - cur_dphi, -max_dphi_rate_deg_s * dt, max_dphi_rate_deg_s * dt))
                cpp_pitch_deg_cur = cur_dphi + step_dphi
                p_state = float(np.clip(math.tan(math.radians(phi_07_des_deg + cpp_pitch_deg_cur)) / tan_phi_des, 0.50, 1.26))
            else:
                cpp_pitch_deg_cur = math.degrees(math.atan(p_state * tan_phi_des)) - phi_07_des_deg
            speed_sat = not (0.63 * n0 < n_cmd < 1.21 * n0 and 0.52 < p_des < 1.25)

        # Twin-screw differential thrust allocation (manual bias or automatic emergency steering when rudder is jammed!)
        if n_prop >= 2 and jam_active:
            raw_heading_ctrl = 2.10 * Kp_psi * psi_tilde - 1.65 * Kd_psi * st_vec[3] + 2.60 * Ki_psi * psi_err_int
            lim_diff = 145.0 if abs(d_jam_rad) > 0.02 else 95.0
            diff_pct_cur = float(np.clip(float(twin_diff_rpm_pct) + 225.0 * (raw_heading_ctrl / max(d_max_rad, 0.1)), -lim_diff, lim_diff))
        elif n_prop >= 2:
            diff_pct_cur = float(np.clip(float(twin_diff_rpm_pct), -145.0, 145.0))
        else:
            diff_pct_cur = 0.0

        crab_deg = math.degrees(math.atan2(st_vec[1], max(abs(st_vec[0]), 1e-4)))
        n_port_cur = float(np.clip(n_cmd * (1.0 + 0.01 * diff_pct_cur), -0.92 * n_cmd, 1.55 * n_cmd)) if n_prop >= 2 else n_cmd
        n_stbd_cur = float(np.clip(n_cmd * (1.0 - 0.01 * diff_pct_cur), -0.92 * n_cmd, 1.55 * n_cmd)) if n_prop >= 2 else n_cmd
        ap_rows.append(
            [
                t_now,
                *st_vec.tolist(),
                math.degrees(psi_d),
                y_e,
                n_cmd,
                crab_deg,
                float(seg_idx),
                p_state,
                cpp_pitch_deg_cur,
                diff_pct_cur,
                n_port_cur,
                n_stbd_cur,
            ]
        )

        if seg_idx == len(wps_m) - 2 and (L_seg - s_along) <= 0.35 * L:
            break

        # Advance ILOS & PID integrators with anti-windup under both deflection & SOLAS rate saturation
        y_int_dot = (delta_look * y_e) / (delta_look ** 2 + (y_e + kappa_ilos * y_int) ** 2)
        y_int = float(np.clip(y_int + dt * y_int_dot, -2.5 * L, 2.5 * L))
        rate_sat = False if jam_active else (abs(d_cmd - st_vec[8]) / tau_steer > 1.05 * rate_max)
        steer_unsat = (abs(diff_pct_cur) < 160.0) if (jam_active and n_prop >= 2) else (abs(d_cmd) < 0.96 * d_max_rad)
        int_lim_psi = 1.25 if (jam_active and n_prop >= 2) else 0.45
        if steer_unsat and (not rate_sat or psi_tilde * psi_err_int <= 0.0):
            psi_err_int = float(np.clip(psi_err_int + dt * psi_tilde, -int_lim_psi, int_lim_psi))
        if not speed_sat or u_err * u_err_int <= 0.0:
            u_err_int = float(np.clip(u_err_int + dt * u_err_norm / max(t_char, 0.5), -1.5, 1.5))

        rk1 = _rhs_ap(st_vec, d_cmd, n_cmd, p_state, diff_pct_cur)
        rk2 = _rhs_ap(st_vec + 0.5 * dt * rk1, d_cmd, n_cmd, p_state, diff_pct_cur)
        rk3 = _rhs_ap(st_vec + 0.5 * dt * rk2, d_cmd, n_cmd, p_state, diff_pct_cur)
        rk4 = _rhs_ap(st_vec + dt * rk3, d_cmd, n_cmd, p_state, diff_pct_cur)
        st_vec = st_vec + (dt / 6.0) * (rk1 + 2.0 * rk2 + 2.0 * rk3 + rk4)
        st_vec[8] = d_jam_rad if jam_active else float(np.clip(st_vec[8], -d_max_rad, d_max_rad))

    a_arr = np.asarray(ap_rows, dtype=float)
    ye_over_L_full = a_arr[:, 11] / L
    cte_rms_L = float(np.sqrt(np.mean(ye_over_L_full ** 2)))
    cte_max_L = float(np.max(np.abs(ye_over_L_full)))
    steady_tail = a_arr[int(0.75 * len(a_arr)) :, :]
    mean_crab_deg = float(np.mean(steady_tail[:, 13])) if len(steady_tail) > 0 else 0.0

    step_a = max(1, len(a_arr) // 190)
    a_sub = a_arr[::step_a]
    if len(a_arr) > 1 and a_sub[-1, 0] < a_arr[-1, 0]:
        a_sub = np.vstack([a_sub, a_arr[-1:]])

    # Superimpose realistic 1st-order wave heave/roll/pitch in 3D Sea-Trial Replay when include_waves is active
    w_enc = 2.0 * math.pi / max(float(meta["T_pitch_s"]) * 1.15, 0.4)
    w_roll_e = 2.0 * math.pi / max(float(meta["T_roll_s"]), 0.5)
    amp_z = (0.14 * T) if include_waves else 0.0
    amp_th_deg = 1.45 if include_waves else 0.0
    amp_ph_deg = 2.10 if include_waves else 0.0

    t_sub = a_sub[:, 0]
    z_wave = [
        round(amp_z * (0.68 * math.sin(w_enc * t_v) + 0.32 * math.sin(1.37 * w_enc * t_v + 0.8)), 4)
        for t_v in t_sub
    ]
    theta_wave = [
        round(amp_th_deg * (0.72 * math.cos(w_enc * t_v + 0.3) + 0.28 * math.cos(1.31 * w_enc * t_v)), 3)
        for t_v in t_sub
    ]
    phi_total = [
        round(
            math.degrees(float(ph_v))
            + amp_ph_deg * math.sin(abs(math.sin(wave_hdg_rad - float(ps_v)))) * math.sin(w_roll_e * float(t_v) + 0.5),
            3,
        )
        for t_v, ph_v, ps_v in zip(t_sub, a_sub[:, 7], a_sub[:, 8])
    ]

    t_sub_list = [round(float(x), 3) for x in t_sub]
    n_rps_sub = [round(float(x), 4) for x in a_sub[:, 12]]
    pitch_norm_sub = [round(float(x), 4) for x in a_sub[:, 15]]
    cpp_pitch_sub = [round(float(x), 3) for x in a_sub[:, 16]]
    diff_pct_sub = [round(float(x), 3) for x in a_sub[:, 17]]
    n_port_sub = [round(float(x), 4) for x in a_sub[:, 18]]
    n_stbd_sub = [round(float(x), 4) for x in a_sub[:, 19]]

    return _to_builtin(
        {
            "mission_id": preset["id"] if waypoints_over_L is None else str(mission_id or "custom"),
            "mission_label": preset["label"] if waypoints_over_L is None else MISSION_PRESETS.get(str(mission_id), MISSION_PRESETS["custom"])["label"],
            "presets": [{"id": v["id"], "label": v["label"], "waypoints_over_L": v["waypoints_over_L"]} for v in MISSION_PRESETS.values()],
            "waypoints_over_L": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in wps_L],
            "propulsor_kind": kind_res,
            "cpp_active": is_cpp_ap,
            "cpp_mode": cpp_mode_res if is_cpp_ap else "fixed",
            "twin_diff_rpm_pct": round(float(twin_diff_rpm_pct), 2),
            "rudder_jam_active": jam_active,
            "rudder_jam_deg": round(float(rudder_jam_deg), 2) if jam_active else None,
            "environment": {
                "current_speed_kn": round(float(current_speed_kn), 2),
                "current_dir_deg": round(float(current_dir_deg), 1),
                "wind_speed_kn": round(float(wind_speed_kn), 2),
                "wind_dir_deg": round(float(wind_dir_deg), 1),
                "include_waves": bool(include_waves),
                "lookahead_L": round(float(lookahead_L), 2),
            },
            "gains": {
                "Kp": round(Kp_psi, 4),
                "Kd_s": round(Kd_psi, 4),
                "Ki_1_s": round(Ki_psi, 5),
                "kappa_ilos": round(kappa_ilos, 4),
            },
            "metrics": {
                "cross_track_rms_L": round(cte_rms_L, 4),
                "cross_track_rms_m": round(cte_rms_L * L, 3),
                "cross_track_max_L": round(cte_max_L, 4),
                "mean_crab_angle_deg": round(mean_crab_deg, 2),
                "max_rudder_deg": round(float(np.max(np.abs(np.degrees(a_arr[:, 9])))), 2),
                "cpp_pitch_min_deg": round(float(np.min(a_arr[:, 16])), 3),
                "cpp_pitch_max_deg": round(float(np.max(a_arr[:, 16])), 3),
                "mission_duration_s": round(float(a_arr[-1, 0]), 2),
                "waypoints_completed": int(seg_idx + 1),
                "waypoints_total": int(len(wps_m) - 1),
            },
            "t_s": t_sub_list,
            "x_over_L": [round(float(x / L), 4) for x in a_sub[:, 5]],
            "y_over_L": [round(float(x / L), 4) for x in a_sub[:, 6]],
            "psi_deg": [round(float(math.degrees(x)), 3) for x in a_sub[:, 8]],
            "psi_cmd_deg": [round(float(x), 3) for x in a_sub[:, 10]],
            "delta_deg": [round(float(math.degrees(x)), 3) for x in a_sub[:, 9]],
            "cross_track_over_L": [round(float(x / L), 4) for x in a_sub[:, 11]],
            "crab_deg": [round(float(x), 3) for x in a_sub[:, 13]],
            "u_over_U0": [round(float(x / max(u_ap_target, 1e-6)), 4) for x in a_sub[:, 1]],
            "n_rps": n_rps_sub,
            "n_rpm": [round(60.0 * x, 2) for x in n_rps_sub],
            "n_port_rps": n_port_sub,
            "n_stbd_rps": n_stbd_sub,
            "twin_diff_rpm_series_pct": diff_pct_sub,
            "pitch_norm": pitch_norm_sub,
            "cpp_pitch_deg": cpp_pitch_sub,
            "replay_3d": _build_replay_3d_payload(
                title=f"ILOS Autopilot · {preset['label'] if waypoints_over_L is None else 'Custom Waypoint Mission'}",
                kind="autopilot",
                L_m=L,
                U0_ms=U0,
                n0_rps=n0,
                waypoints_m=[[round(float(p[0]), 3), round(float(p[1]), 3)] for p in wps_m],
                t_s=t_sub_list,
                x_m=[round(float(x), 3) for x in a_sub[:, 5]],
                y_m=[round(float(x), 3) for x in a_sub[:, 6]],
                z_m=z_wave,
                phi_deg=phi_total,
                theta_deg=theta_wave,
                psi_deg=[round(float(math.degrees(x)), 3) for x in a_sub[:, 8]],
                u_ms=[round(float(x), 4) for x in a_sub[:, 1]],
                v_ms=[round(float(x), 4) for x in a_sub[:, 2]],
                n_rps=n_rps_sub,
                pitch_norm=pitch_norm_sub,
                cpp_pitch_deg=cpp_pitch_sub,
                delta_deg=[round(float(math.degrees(x)), 3) for x in a_sub[:, 9]],
                is_cpp=is_cpp_ap,
                propulsor_kind=kind_res,
                cpp_mode=cpp_mode_res if is_cpp_ap else "fixed",
                n_propellers=int(act.get("n_propellers") or 1),
                Z_blades=int(act.get("Z_blades") or (5 if is_cpp_ap else 4)),
                D_prop_m=float(act.get("D_m") or 0.0),
                phi_07_design_deg=float(act.get("phi_07_design_deg") or 24.4),
                markers={
                    "mission_id": preset["id"] if waypoints_over_L is None else str(mission_id or "custom"),
                    "cross_track_rms_L": round(cte_rms_L, 4),
                    "mean_crab_angle_deg": round(mean_crab_deg, 2),
                    "current_speed_kn": round(float(current_speed_kn), 2),
                    "current_dir_deg": round(float(current_dir_deg), 1),
                    "wind_speed_kn": round(float(wind_speed_kn), 2),
                    "wind_dir_deg": round(float(wind_dir_deg), 1),
                },
            ),
        }
    )


# Alias supporting callers referencing ``simulate_ilos_autopilot`` directly
simulate_ilos_autopilot = simulate_autopilot_mission


def _scale_fossen_to_full_ship_for_seakeeping(fossen_data: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure STF 6-DOF seakeeping RAOs & NORDFORSK / STANAG 4154 criteria are always evaluated on a full-scale
    ship representation (1:1), Froude-scaling model-scale geometry/inertias via exact Froude similarity when needed.
    """
    meta = fossen_data["metadata"]
    L_cur = float(meta["L_wl_m"])
    if L_cur >= 22.0:
        return fossen_data

    lam_cfg = float(fossen_data.get("scale_ratio") or 1.0)
    sf = lam_cfg if lam_cfg >= 2.0 else max(100.0 / max(L_cur, 0.1), 1.0)
    rho_cur = float(meta["rho_kg_m3"])
    rho_fs = 1025.0
    r_fac = rho_fs / max(rho_cur, 1.0)

    M_RB_cur = np.asarray(fossen_data["matrices_6dof"]["M_RB"], dtype=float)
    G_cur = np.asarray(fossen_data["matrices_6dof"]["G"], dtype=float)
    M_RB_fs = np.zeros((6, 6), dtype=float)
    M_RB_fs[:3, :3] = M_RB_cur[:3, :3] * r_fac * (sf ** 3)
    M_RB_fs[:3, 3:6] = M_RB_cur[:3, 3:6] * r_fac * (sf ** 4)
    M_RB_fs[3:6, :3] = M_RB_cur[3:6, :3] * r_fac * (sf ** 4)
    M_RB_fs[3:6, 3:6] = M_RB_cur[3:6, 3:6] * r_fac * (sf ** 5)

    G_fs = np.zeros((6, 6), dtype=float)
    G_fs[2, 2] = G_cur[2, 2] * r_fac * (sf ** 2)
    G_fs[2, 4] = G_fs[4, 2] = G_cur[2, 4] * r_fac * (sf ** 3)
    G_fs[3, 3] = G_cur[3, 3] * r_fac * (sf ** 4)
    G_fs[4, 4] = G_cur[4, 4] * r_fac * (sf ** 4)

    stations_fs = [
        {
            **s,
            "x_b_m": float(s["x_b_m"]) * sf,
            "B_m": float(s["B_m"]) * sf,
            "B_demi_m": float(s.get("B_demi_m", s["B_m"])) * sf,
            "y_demi_m": float(s.get("y_demi_m", 0.0)) * sf,
            "T_m": float(s["T_m"]) * sf,
            "z_top_m": float(s.get("z_top_m", 0.0)) * sf,
            "z_bot_m": float(s.get("z_bot_m", s["T_m"])) * sf,
            "z_center_m": float(s.get("z_center_m", 0.5 * s["T_m"])) * sf,
            "A_m2": float(s["A_m2"]) * (sf ** 2),
            "lewis_Ms": float(s["lewis_Ms"]) * sf,
            "contour_yz": [[round(float(pt[0]) * sf, 5), round(float(pt[1]) * sf, 5)] for pt in (s.get("contour_yz") or [])],
            "demihull_contour_yz": (
                [[round(float(pt[0]) * sf, 5), round(float(pt[1]) * sf, 5)] for pt in s["demihull_contour_yz"]]
                if s.get("demihull_contour_yz")
                else None
            ),
        }
        for s in (fossen_data.get("stations") or [])
    ]

    return {
        "metadata": {
            **meta,
            "L_wl_m": L_cur * sf,
            "B_wl_m": float(meta["B_wl_m"]) * sf,
            "T_m": float(meta["T_m"]) * sf,
            "GM_T_m": float(meta["GM_T_m"]) * sf,
            "freeboard_m": float(meta.get("freeboard_m") or (0.65 * float(meta["T_m"]))) * sf,
            "y_demi_m": float(meta.get("y_demi_m") or 0.0) * sf,
            "submergence_depth_m": float(meta.get("submergence_depth_m") or 0.0) * sf,
            "rho_kg_m3": rho_fs,
            "U0_ms": float(meta["U0_ms"]) * math.sqrt(sf),
        },
        "stations": stations_fs,
        "appendages": fossen_data.get("appendages") or {},
        "matrices_6dof": {"M_RB": M_RB_fs, "G": G_fs},
        "actuators": {
            **fossen_data["actuators"],
            "D_m": float(fossen_data["actuators"]["D_m"]) * sf,
            "z_p_m": float(fossen_data["actuators"]["z_p_m"]) * sf,
        },
    }


# --------------------------------------------------------------------------------------
# Main Public Extractor Entry Point
# --------------------------------------------------------------------------------------
def _resolve_auto_seakeeping_criteria(
    criteria_req: Optional[str],
    *,
    vessel_name: str,
    topology: str,
    cb: float,
    fn: float,
    n_prop: int,
) -> str:
    """Resolve ``seakeeping_criteria='auto'`` from vessel archetype / topology while preserving explicit criteria."""
    raw = str(criteria_req or "nordforsk_merchant").strip().lower()
    if raw and raw != "auto":
        return raw
    vn = str(vessel_name or "").lower()
    if any(tok in vn for tok in ("5415", "combatant", "destroyer", "frigate", "corvette", "naval", "patrol", "usv")):
        return "stanag_4154_naval"
    if topology in ("catamaran", "trimaran", "swath") or any(tok in vn for tok in ("cruise", "ferry", "yacht", "passenger", "sov")):
        return "offshore_cruise"
    if n_prop >= 2 and cb < 0.56 and fn >= 0.26:
        return "stanag_4154_naval"
    return "nordforsk_merchant"


def extract_fossen_model(
    session_or_prj: Any,
    *,
    scale_mode: str = "active",
    gyradius_r44_over_B: float = 0.35,
    gyradius_r55_over_L: float = 0.25,
    gyradius_r66_over_L: float = 0.25,
    omega_enc_override: Optional[float] = None,
    include_stations: bool = True,
    added_mass_mode: str = "bem_3d_double_body",
    machinery_mode: str = "auto",
    astern_rpm_ratio: float = 0.72,
    rudder_hold_deg: float = 0.0,
    cpp_slew_time_s: Optional[float] = None,
    cpp_ahead_pitch_deg: Optional[float] = None,
    cpp_astern_pitch_deg: Optional[float] = None,
    seakeeping_criteria: str = "nordforsk_merchant",
    seakeeping_Hs_m: Optional[float] = None,
    seakeeping_Tp_s: Optional[float] = None,
    seakeeping_heading_deg: Optional[float] = None,
    seakeeping_solver_tier: str = SeakeepingSolverTier.CLOSE_FIT_STF_2P5D.value,
    bridge_xyz_m: Optional[Sequence[float]] = None,
    helideck_xyz_m: Optional[Sequence[float]] = None,
    bilge_keel_length_over_L: Optional[float] = None,
    bilge_keel_height_over_B: Optional[float] = None,
    fin_stabilizer_factor: float = 0.0,
    autopilot_mission_id: str = "harbor_sbend",
    autopilot_waypoints_over_L: Optional[Sequence[Sequence[float]]] = None,
    propulsor_kind: Optional[str] = None,
    cpp_mode: Optional[str] = None,
    twin_diff_rpm_pct: float = 0.0,
    rudder_jam_deg: Optional[float] = None,
    current_speed_kn: float = 0.8,
    current_dir_deg: float = 90.0,
    wind_speed_kn: float = 12.0,
    wind_dir_deg: float = 135.0,
    auto_remediate: bool = False,
    target_operability_pct: float = 75.0,
    target_shol_operability_pct: float = 60.0,
    lock_rudder: bool = False,
    lock_cpp_slew: bool = False,
    lock_stabilizers: bool = False,
    _skip_seakeeping: bool = False,
) -> Dict[str, Any]:
    """Extract complete 6-DOF, 4-DOF, and 3-DOF Fossen equations parameters from ``StudioSession`` or ``Project``.

    Parameters
    ----------
    scale_mode : ``"active"`` | ``"model"`` | ``"ship"``
        ``"active"`` evaluates in the currently active workspace geometry/speed; ``"ship"`` Froude-extrapolates
        model-scale runs to full-scale ship (`1:1`) using ``scale_ratio``.
    """
    if auto_remediate:
        return auto_remediate_dynamics_and_seakeeping(
            session_or_prj,
            scale_mode=scale_mode,
            target_operability_pct=target_operability_pct,
            target_shol_operability_pct=target_shol_operability_pct,
            seakeeping_criteria=seakeeping_criteria,
            seakeeping_Hs_m=seakeeping_Hs_m,
            seakeeping_Tp_s=seakeeping_Tp_s,
            seakeeping_heading_deg=seakeeping_heading_deg,
            lock_rudder=lock_rudder,
            lock_cpp_slew=lock_cpp_slew,
            lock_stabilizers=lock_stabilizers,
            gyradius_r44_over_B=gyradius_r44_over_B,
            gyradius_r55_over_L=gyradius_r55_over_L,
            gyradius_r66_over_L=gyradius_r66_over_L,
            omega_enc_override=omega_enc_override,
            include_stations=include_stations,
            added_mass_mode=added_mass_mode,
            machinery_mode=machinery_mode,
            astern_rpm_ratio=astern_rpm_ratio,
            rudder_hold_deg=rudder_hold_deg,
            cpp_slew_time_s=cpp_slew_time_s,
            cpp_ahead_pitch_deg=cpp_ahead_pitch_deg,
            cpp_astern_pitch_deg=cpp_astern_pitch_deg,
            seakeeping_solver_tier=seakeeping_solver_tier,
            bridge_xyz_m=bridge_xyz_m,
            helideck_xyz_m=helideck_xyz_m,
            bilge_keel_length_over_L=bilge_keel_length_over_L,
            bilge_keel_height_over_B=bilge_keel_height_over_B,
            fin_stabilizer_factor=fin_stabilizer_factor,
            autopilot_mission_id=autopilot_mission_id,
            autopilot_waypoints_over_L=autopilot_waypoints_over_L,
            propulsor_kind=propulsor_kind,
            cpp_mode=cpp_mode,
            twin_diff_rpm_pct=twin_diff_rpm_pct,
            rudder_jam_deg=rudder_jam_deg,
            current_speed_kn=current_speed_kn,
            current_dir_deg=current_dir_deg,
            wind_speed_kn=wind_speed_kn,
            wind_dir_deg=wind_dir_deg,
        )

    is_session = hasattr(session_or_prj, "prj")
    prj = session_or_prj.prj if is_session else session_or_prj
    if prj is None or (getattr(prj, "hull", None) is None and getattr(prj, "full", None) is None):
        return {"available": False, "reason": "No hull geometry loaded yet."}
    full_mesh = getattr(prj, "full", None) if getattr(prj, "full", None) is not None else getattr(prj, "hull", None)
    if full_mesh is None:
        return {"available": False, "reason": "No hull geometry loaded yet."}

    cfg = prj.cfg or {}
    bounds_m = np.asarray(full_mesh.bounds, dtype=float)
    xmin_m, ymin_m, zmin_m = float(bounds_m[0, 0]), float(bounds_m[0, 1]), float(bounds_m[0, 2])
    xmax_m, ymax_m, zmax_m = float(bounds_m[1, 0]), float(bounds_m[1, 1]), float(bounds_m[1, 2])
    z_wl_val = float(getattr(prj, "z_wl", 0.0) or 0.0)

    hyd_obj = getattr(prj, "hyd", None)
    hyd: Dict[str, Any] = dict(hyd_obj.as_dict()) if hyd_obj is not None else {}
    lam_cfg = max(float(getattr(prj, "scale_ratio", 1.0) or 1.0), 1.0)

    mode_req = str(scale_mode or "active").strip().lower()
    if mode_req == "ship" and lam_cfg > 1.0001:
        s_len = lam_cfg
    else:
        s_len = 1.0

    rho_base = float(getattr(prj, "rho", 998.2) or 998.2)
    rho = 1025.0 if (s_len > 1.0001 and rho_base < 1010.0) else rho_base
    g = float(getattr(prj, "g", 9.81) or 9.81)
    s_vol = s_len ** 3
    s_force = (rho / rho_base) * s_vol

    hull_cfg = cfg.get("hull") if isinstance(cfg.get("hull"), dict) else {}
    wl_cfg = cfg.get("waterline") if isinstance(cfg.get("waterline"), dict) else {}
    awp_raw = float(hyd.get("AWP") or 0.0)
    h_hull_raw = max(zmax_m - zmin_m, 1e-3)
    is_submerged = bool(
        str(hull_cfg.get("topology") or "").strip().lower() == "submerged"
        or bool(wl_cfg.get("submerged"))
        or (z_wl_val >= zmax_m - 1e-4)
        or (hyd_obj is None and z_wl_val > zmin_m + 0.85 * h_hull_raw)
        or (awp_raw <= 1e-6 and z_wl_val > zmin_m + 0.85 * h_hull_raw)
    )

    if is_submerged or hyd_obj is None or float(hyd.get("LWL") or 0.0) <= 1e-6:
        L_raw = max(xmax_m - xmin_m, 1e-3)
        B_raw = max(ymax_m - ymin_m, 1e-3)
        T_raw = h_hull_raw if is_submerged else max(z_wl_val - zmin_m, 0.25 * h_hull_raw, 1e-3)
        volm_raw = float(hyd.get("VOLM") or 0.0)
        if volm_raw <= 1e-9:
            try:
                v_mesh = abs(float(full_mesh.volume)) if bool(getattr(full_mesh, "is_volume", False)) else 0.0
            except Exception:
                v_mesh = 0.0
            volm_raw = v_mesh if v_mesh > 1e-9 else (0.52 * L_raw * B_raw * T_raw)
        wsa_raw = float(hyd.get("WSA") or 0.0)
        if wsa_raw <= 1e-9:
            a_mesh = float(getattr(full_mesh, "area", 0.0) or 0.0)
            wsa_raw = a_mesh if a_mesh > 1e-6 else (0.78 * math.pi * L_raw * 0.5 * (B_raw + T_raw))
        awp_use_raw = 0.0 if is_submerged else max(awp_raw, 0.68 * L_raw * B_raw)
        cb = float(np.clip(volm_raw / max(L_raw * B_raw * T_raw, 1e-9), 0.22, 0.92))
        x_bow_m = xmin_m
        x_stern_m = xmax_m
        x_mid_m = 0.5 * (xmin_m + xmax_m)
        y_mid_raw = 0.5 * (ymin_m + ymax_m)
        y_mid_m = 0.0 if abs(y_mid_raw) < 0.02 * B_raw else y_mid_raw
        z_hull_center_m = 0.5 * (zmin_m + zmax_m)
        hyd.setdefault("LWL", L_raw)
        hyd.setdefault("BWL", B_raw)
        hyd["T"] = T_raw
        hyd.setdefault("WSA", wsa_raw)
        hyd["AWP"] = awp_use_raw
        hyd.setdefault("VOLM", volm_raw)
        hyd.setdefault("CB", cb)
        hyd.setdefault("LCB", 0.0)
        hyd.setdefault("LCF", 0.0)
        hyd.setdefault("KB", 0.50 * T_raw)
        hyd.setdefault("BMT", 0.0 if is_submerged else ((B_raw ** 2) / max(12.0 * cb * T_raw, 1e-6)))
        hyd.setdefault("BML", 0.0 if is_submerged else ((L_raw ** 2) / max(12.0 * cb * T_raw, 1e-6)))
        hyd.setdefault("KMT", 0.50 * T_raw if is_submerged else (0.50 * T_raw + hyd["BMT"]))
        hyd.setdefault("KML", 0.50 * T_raw if is_submerged else (0.50 * T_raw + hyd["BML"]))
        hyd.setdefault("freeboard", 0.0 if is_submerged else max(zmax_m - z_wl_val, 0.0))
        L = L_raw * s_len
        B = B_raw * s_len
        T = T_raw * s_len
        wsa = wsa_raw * (s_len ** 2)
        awp = awp_use_raw * (s_len ** 2)
        volm = volm_raw * s_vol
    else:
        L = float(hyd["LWL"]) * s_len
        B = float(hyd["BWL"]) * s_len
        T = float(hyd["T"]) * s_len
        wsa = float(hyd["WSA"]) * (s_len ** 2)
        awp = float(hyd["AWP"]) * (s_len ** 2)
        volm = float(hyd["VOLM"]) * s_vol
        cb = float(hyd.get("CB") or 0.55)
        x_bow_m = float(hyd_obj.x_bow)
        x_stern_m = float(hyd_obj.x_stern)
        x_mid_m = float(hyd_obj.x_mid)
        y_mid_raw = 0.5 * (ymin_m + ymax_m)
        y_mid_m = 0.0 if abs(y_mid_raw) < 0.02 * max(ymax_m - ymin_m, 1e-6) else y_mid_raw
        z_hull_center_m = 0.5 * (zmin_m + z_wl_val)

    m_disp = rho * volm
    submergence_depth_m = max(z_wl_val - z_hull_center_m, 0.5 * (T / max(s_len, 1e-9))) * s_len if is_submerged else 0.0
    freeboard_m = 0.0 if is_submerged else max(float(hyd.get("freeboard") or 0.0) * s_len, 0.0)

    # Preserve exact U0 = 0.0 m/s for static bollard (never falsy `0.0 or 1.0`!)
    raw_spd = getattr(prj, "speed_ms", None)
    if raw_spd is None and isinstance(cfg.get("speed"), dict):
        raw_spd = cfg["speed"].get("speed_ms") if cfg["speed"].get("speed_ms") is not None else cfg["speed"].get("value")
    U0 = max(float(1.0 if raw_spd is None else raw_spd), 0.0) * math.sqrt(s_len)
    U_ref = max(U0, 0.45 * math.sqrt(max(g * T, 0.05)))
    Fn = U0 / math.sqrt(max(g * L, 1e-9))

    # 1. Rigid-Body Inertia M_RB & Centre of Gravity r_g in Fossen SNAME Frame (+x fwd, +y stbd, +z down about CO)
    stab_inp = stab_mod.inputs(cfg)
    cg_d = stab_mod.centre_of_gravity(stab_inp, hyd)
    kg_assumed = cg_d.get("kg") is None
    fsc = float(cg_d["free_surface_correction_m"]) * s_len
    x_g = float(cg_d["lcg"]) * s_len
    y_g = float(cg_d["tcg"]) * s_len
    if is_submerged:
        kb_val = float(hyd["VCB"]) * s_len
        kg_val = kb_val - 0.06 * T if kg_assumed else float(cg_d["kg"]) * s_len
        bg_z = kb_val - kg_val
        z_g = bg_z
        gm_t, gm_l = bg_z - fsc, bg_z
    else:
        bg_z = 0.0
        kg_val = 0.56 * T if kg_assumed else float(cg_d["kg"]) * s_len
        z_g = T - kg_val
        gm_t = float(hyd["KMT"]) * s_len - kg_val - fsc
        gm_l = float(hyd["KML"]) * s_len - kg_val
    if gm_t <= 0 or gm_l <= 0 or not cg_d["loading_matches_displacement"]:
        return {
            "available": False, "GM_T_m": gm_t, "GM_L_m": gm_l,
            "reason": ("Resolve loading mass and displacement before simulating dynamics."
                       if not cg_d["loading_matches_displacement"] else
                       "Linear response requires positive restoring stiffness. Check KG and free surfaces."),
        }

    r44 = float(np.clip(gyradius_r44_over_B, 0.22, 0.48)) * B
    r55 = float(np.clip(gyradius_r55_over_L, 0.18, 0.35)) * L
    r66 = float(np.clip(gyradius_r66_over_L, 0.18, 0.35)) * L
    I_xx_cg = m_disp * (r44 ** 2)
    I_yy_cg = m_disp * (r55 ** 2)
    I_zz_cg = m_disp * (r66 ** 2)
    # Parallel-axis shift from CG to CO: I_O = I_G - m * S(r_g)^2 (Fossen Eq. 3.44)
    r_g_vec = np.array([x_g, y_g, z_g], dtype=float)
    S_rg = skew3(r_g_vec)
    I_O = np.diag([I_xx_cg, I_yy_cg, I_zz_cg]) - m_disp * (S_rg @ S_rg)

    M_RB = np.zeros((6, 6), dtype=float)
    M_RB[:3, :3] = m_disp * np.eye(3)
    M_RB[:3, 3:6] = -m_disp * S_rg
    M_RB[3:6, :3] = m_disp * S_rg
    M_RB[3:6, 3:6] = I_O

    # 2. 41-Station Lewis / Close-Fit Strip Integration -> M_A(omega=0), M_A(omega_e), D_rad(omega_e)
    stations_model = _slice_submerged_stations(
        full_mesh,
        z_wl_val,
        x_bow_m,
        x_stern_m,
        x_mid_m,
        n_stations=41,
    )
    if s_len != 1.0:
        stations = [
            {
                **st_row,
                "x_b_m": round(st_row["x_b_m"] * s_len, 5),
                "B_m": round(st_row["B_m"] * s_len, 5),
                "B_demi_m": round(float(st_row.get("B_demi_m", st_row["B_m"])) * s_len, 5),
                "y_demi_m": round(float(st_row.get("y_demi_m", 0.0)) * s_len, 5),
                "T_m": round(st_row["T_m"] * s_len, 5),
                "z_top_m": round(float(st_row.get("z_top_m", 0.0)) * s_len, 5),
                "z_bot_m": round(float(st_row.get("z_bot_m", st_row["T_m"])) * s_len, 5),
                "z_center_m": round(float(st_row.get("z_center_m", 0.5 * st_row["T_m"])) * s_len, 5),
                "A_m2": round(st_row["A_m2"] * (s_len ** 2), 6),
                "lewis_Ms": round(st_row["lewis_Ms"] * s_len, 5),
                "contour_yz": [
                    [round(float(pt[0]) * s_len, 5), round(float(pt[1]) * s_len, 5)]
                    for pt in (st_row.get("contour_yz") or [])
                ],
                "demihull_contour_yz": (
                    [[round(float(pt[0]) * s_len, 5), round(float(pt[1]) * s_len, 5)] for pt in st_row["demihull_contour_yz"]]
                    if st_row.get("demihull_contour_yz")
                    else None
                ),
            }
            for st_row in stations_model
        ]
    else:
        stations = stations_model

    # Detect multihull / barge / planing / bollard / submerged topology directly from sliced stations & operating regime
    n_hulls_counts = [int(s.get("n_hulls", 1)) for s in stations if float(s.get("A_m2", 0.0)) > 1e-6]
    n_hulls_det = int(np.median(n_hulls_counts)) if n_hulls_counts else 1
    y_demi_vals = [float(s.get("y_demi_m", 0.0)) for s in stations if int(s.get("n_hulls", 1)) >= 2 and float(s.get("y_demi_m", 0.0)) > 0.0]
    y_demi_det = float(np.median(y_demi_vals)) if y_demi_vals else 0.0
    cfg_topo = str(hull_cfg.get("topology") or "").strip().lower()
    if is_submerged:
        topology_det = "submerged"
    elif cfg_topo in ("catamaran", "trimaran", "swath", "planing", "barge"):
        topology_det = cfg_topo
    elif n_hulls_det >= 3:
        topology_det = "trimaran"
    elif n_hulls_det == 2:
        topology_det = "catamaran"
    elif Fn > 0.50:
        topology_det = "planing"
    elif (L / max(B, 1e-6)) < 3.6 and cb >= 0.78:
        topology_det = "barge"
    else:
        topology_det = "monohull"
    regime_det = "bollard" if U0 < 0.05 and not is_submerged else topology_det

    # Default encounter frequency omega_e from configured waves or hull pitch natural frequency
    w_cfg = waves_mod.settings(cfg)
    if omega_enc_override is not None and float(omega_enc_override) > 0.05:
        omega_e = float(omega_enc_override)
    elif w_cfg.get("enabled"):
        t_w = max(float(w_cfg.get("wave_period_s") or 1.25), 0.2)
        if w_cfg.get("at_scale") == "ship" and L < 25.0 and lam_cfg > 1.0:
            t_w = t_w / math.sqrt(lam_cfg / s_len)
        w0 = 2.0 * math.pi / t_w
        beta_w = math.radians(float(w_cfg.get("heading_deg") or 180.0))
        omega_e = max(abs(w0 - (w0 * w0 / g) * U0 * math.cos(beta_w)), 0.08)
    else:
        omega_e = math.sqrt(g / max(2.2 * T, 0.05))

    M_A0_strip, M_A_we, D_rad, strip_meta = _integrate_strip_added_mass_and_radiation(
        stations, rho, g, m_disp, L, B, T, cb, omega_e
    )
    if is_submerged:
        D_rad *= 0.05  # Deeply submerged body has negligible free-surface wave radiation damping
    if str(added_mass_mode or "bem_3d_double_body").strip().lower() != "lewis_strip":
        M_A0_bem, bem_meta = compute_3d_double_body_added_mass(
            full_mesh,
            z_wl_val,
            x_mid_m,
            rho=rho,
            scale_length_fac=s_len,
            target_panels=220,
        )
        if bem_meta.get("n_panels", 0) >= 16:
            M_A0 = M_A0_bem
            # Anchor finite-frequency wave added mass to 3D double-body zero-freq baseline on maneuvering DOFs
            man_idxs = (0, 1, 2, 3, 4, 5) if is_submerged else (0, 1, 3, 5)
            for idx_m in man_idxs:
                ratio_we = 1.0 if is_submerged else (M_A_we[idx_m, idx_m] / max(M_A0_strip[idx_m, idx_m], 1e-9))
                M_A_we[idx_m, idx_m] = M_A0[idx_m, idx_m] * float(np.clip(ratio_we, 0.75, 1.35))
            M_A_we = 0.5 * (M_A_we + M_A_we.T)
            eig_w, vec_w = np.linalg.eigh(M_A_we)
            if np.any(eig_w <= 0.0):
                M_A_we = (vec_w * np.maximum(eig_w, 1e-4 * float(np.max(eig_w)))[None, :]) @ vec_w.T
                M_A_we = 0.5 * (M_A_we + M_A_we.T)
            added_mass_source = str(bem_meta["method"])
            strip_meta["bem_3d_panels"] = int(bem_meta["n_panels"])
        else:
            M_A0 = M_A0_strip
            added_mass_source = "41-Station 2D Close-Fit Strip"
            strip_meta["bem_3d_panels"] = 0
    else:
        M_A0 = M_A0_strip
        added_mass_source = "41-Station 2D Lewis Conformal Mapping"
        strip_meta["bem_3d_panels"] = 0

    windage_info = (
        {"A_Fw_m2": 0.0, "A_Lw_m2": 0.0, "z_Lw_m": 0.0, "source": "Submerged Vehicle (Zero Windage)"}
        if is_submerged
        else _compute_cad_windage_areas(full_mesh, z_wl_val, x_mid_m, L, B, T, s_len)
    )

    # 3. Hydrostatic Restoring Matrix G & 5th-Order Large-Angle GZ(phi) Polynomial
    G_mat = np.zeros((6, 6), dtype=float)
    if is_submerged:
        # Neutrally buoyant submerged pendulum restoring (Fossen 2021 Eq. 4.24): G_33 = 0, G_44 = G_55 = rho*g*V*BG_z > 0
        x_cf = 0.0
        G_mat[3, 3] = rho * g * volm * gm_t
        G_mat[4, 4] = rho * g * volm * bg_z
        gz_poly = [round(gm_t, 6), round(-gm_t / 6.0, 6), round(gm_t / 120.0, 6)]
        T_heave_s = 0.0
        T_roll_s = 2.0 * math.pi * math.sqrt((M_RB[3, 3] + M_A_we[3, 3]) / max(G_mat[3, 3], 1e-9))
        T_pitch_s = 2.0 * math.pi * math.sqrt((M_RB[4, 4] + M_A_we[4, 4]) / max(G_mat[4, 4], 1e-9))
    else:
        bmt = float(hyd["BMT"]) * s_len
        x_cf = float(hyd["LCF"]) * s_len  # +forward of midship

        G_mat[2, 2] = rho * g * awp
        G_mat[2, 4] = G_mat[4, 2] = -rho * g * awp * x_cf
        G_mat[3, 3] = rho * g * volm * gm_t
        # Include waterplane parallel-axis shift rho*g*AWP*x_cf^2 so heave-pitch submatrix is strictly positive-definite about CO!
        G_mat[4, 4] = rho * g * volm * gm_l + rho * g * awp * (x_cf ** 2)

        # Fit 5th-order odd GZ(phi) = k1*phi + k3*phi^3 + k5*phi^5 up to 40 deg
        phis_fit = np.radians(np.linspace(2.0, 40.0, 12))
        gz_pts = np.sin(phis_fit) * (gm_t + 0.5 * bmt * (np.tan(phis_fit) ** 2)) / (
            1.0 + np.maximum(0.0, (np.degrees(phis_fit) - 32.0) / 38.0) ** 2
        )
        X_gz = np.column_stack([phis_fit ** 3, phis_fit ** 5])
        k35, *_ = np.linalg.lstsq(X_gz, gz_pts - gm_t * phis_fit, rcond=None)
        gz_poly = [round(gm_t, 6), round(float(k35[0]), 6), round(float(k35[1]), 6)]

        # Natural heave, roll, and pitch periods
        T_heave_s = 2.0 * math.pi * math.sqrt((M_RB[2, 2] + M_A_we[2, 2]) / max(G_mat[2, 2], 1e-9))
        T_roll_s = 2.0 * math.pi * math.sqrt((M_RB[3, 3] + M_A_we[3, 3]) / max(G_mat[3, 3], 1e-9))
        T_pitch_s = 2.0 * math.pi * math.sqrt((M_RB[4, 4] + M_A_we[4, 4]) / max(G_mat[4, 4], 1e-9))

    # 4. Surge, Sway-Yaw-Roll Linear & Nonlinear Damping (Clarke/Ikeda/Hoerner + Steady CFD Upgrade!)
    cfd_res = session_or_prj._load_cfd_results_cached() if is_session and hasattr(session_or_prj, "_load_cfd_results_cached") else None
    studies_snap = session_or_prj._studies_snapshot() if is_session and hasattr(session_or_prj, "_studies_snapshot") else None
    holtrop_pts = session_or_prj._compute_holtrop_curve() if is_session and hasattr(session_or_prj, "_compute_holtrop_curve") else []
    work_dir = session_or_prj.work_dir() if is_session and hasattr(session_or_prj, "work_dir") else None

    surge_fit = _fit_surge_damping(U0, rho, wsa, L, holtrop_pts, cfd_res, studies_snap, s_len, s_force)

    # Clarke, Gedling & Lavery (1983) + Inoue trim corrections (SNAME L^2 Prime normalization)
    t_over_L = T / max(L, 1e-6)
    b_over_T = B / max(T, 1e-6)
    b_over_L = B / max(L, 1e-6)
    trim_rad = math.radians(float(getattr(prj, "trim_deg", 0.0) or 0.0))
    tau_trim = float(np.clip(-L * math.tan(trim_rad) / max(T, 1e-6), -0.5, 0.5))  # aft-trim positive in Inoue

    m_prime_hull = m_disp / max(0.5 * rho * (L ** 3), 1e-12)
    b_over_L_clarke = min(b_over_L, 0.28)  # Guard Clarke regression against sign reversal on wide barges (L/B < 3.5)
    Yv_p = -math.pi * (t_over_L ** 2) * (1.0 + 0.40 * cb * min(b_over_T, 4.5)) * (1.0 + 0.67 * tau_trim)
    Yr_p_raw = -math.pi * (t_over_L ** 2) * (-0.5 + 2.2 * b_over_L_clarke - 0.080 * min(b_over_T, 4.5)) * (1.0 + 0.80 * tau_trim)
    # Kijima / MARIN physical bound for fine slender hulls (CB < 0.55): Y'_r stays <= 0.34 m' so centrifugal (m' - Y'_r) > 0.66 m'
    Yr_p = min(Yr_p_raw, 0.34 * m_prime_hull)
    Nv_p = -math.pi * (t_over_L ** 2) * (0.5 + 2.4 * t_over_L) * (1.0 + 0.27 * tau_trim / max(cb, 0.35))
    Nr_p_raw = -math.pi * (t_over_L ** 2) * (0.22 + 0.039 * min(b_over_T, 4.5) - 0.56 * b_over_L_clarke) * (1.0 + 0.30 * tau_trim)
    Nr_p = min(Nr_p_raw, -math.pi * (t_over_L ** 2) * (0.085 + 0.020 * min(b_over_T, 4.5)))

    # Optional passive stern skeg / directional-stabilizing fin contribution (cfg["appendages"]["skeg_area_over_LT"])
    app_cfg = (cfg or {}).get("appendages") or {}
    rud_cfg_in = (cfg or {}).get("rudder") or {}
    skeg_ratio = max(float(app_cfg.get("skeg_area_over_LT") or rud_cfg_in.get("skeg_area_over_LT") or 0.0), 0.0)
    if skeg_ratio > 1e-5:
        x_skeg_n = -0.46
        c_la_skeg = 2.20
        dyv_skeg = -2.0 * skeg_ratio * t_over_L * c_la_skeg
        Yv_p += dyv_skeg
        Yr_p += x_skeg_n * dyv_skeg
        Nv_p += x_skeg_n * dyv_skeg
        Nr_p += (x_skeg_n ** 2) * dyv_skeg

    # Underwater vertical center of lateral hydrodynamic force z_H (+down below CO; 0 on axisymmetric submerged centerline)
    z_H_over_L = 0.0 if is_submerged else (0.40 * t_over_L)
    Kv_p = -z_H_over_L * Yv_p
    Kr_p = -z_H_over_L * Yr_p

    drift_pts, rot_pts, coupled_vr_pts, heel_pts = _collect_steady_maneuvering_cfd_points(work_dir, include_coupled=True)
    cf_scale = 0.58  # Pure viscous vortex-separation fraction above linear circulation lift
    sway_source = "Clarke-Kijima Slender-Body + 41-Station Hoerner Strips"
    rot_source = "Clarke-Kijima Slender-Body + 41-Station Hoerner Strips"
    drift_r2, rot_r2 = None, None
    Yrr_cfd_override: Optional[float] = None
    Nrr_cfd_override: Optional[float] = None
    Nvv_cfd_override: Optional[float] = None
    Yvr_cfd_override: Optional[float] = None
    Nvvr_cfd_override: Optional[float] = None

    if len(drift_pts) >= 2:
        vp_arr = np.array([p["v_prime"] for p in drift_pts], dtype=float)
        yp_arr = np.array([p["Y_prime"] for p in drift_pts], dtype=float)
        np_arr = np.array([p["N_prime"] for p in drift_pts], dtype=float)
        kp_arr = np.array([p.get("K_prime", 0.0) for p in drift_pts], dtype=float)
        if np.any(np.abs(kp_arr) > 1e-8):
            Kv_p = float(np.sum(vp_arr * kp_arr) / max(np.sum(vp_arr ** 2), 1e-12))
        else:
            Kv_p = -z_H_over_L * Yv_p
        if len(drift_pts) >= 3 and len(np.unique(np.round(np.abs(vp_arr), 5))) >= 2:
            X_d = np.column_stack([vp_arr, vp_arr ** 3])
            cy, *_ = np.linalg.lstsq(X_d, yp_arr, rcond=None)
            cn, *_ = np.linalg.lstsq(X_d, np_arr, rcond=None)
            if cy[0] < -1e-5:
                Yv_p = float(cy[0])
                if not np.any(np.abs(kp_arr) > 1e-8):
                    Kv_p = -z_H_over_L * Yv_p
            Nv_p = float(cn[0])
            Nvv_cfd_override = float(cn[1])
            # Calibrate Hoerner cross-flow multiplier cf_scale against cubic drift term
            xs_n = np.array([s["x_b_m"] / L for s in stations], dtype=float)
            ts_n = np.array([s["T_m"] / L for s in stations], dtype=float)
            cd_n = np.array([s["cd_2d"] for s in stations], dtype=float)
            trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
            y_cf_unit = float(trapz(ts_n * cd_n, xs_n))
            if cy[1] < 0.0 and y_cf_unit > 1e-6:
                cf_scale = float(np.clip(abs(cy[1]) / y_cf_unit, 0.35, 2.8))
            y_hat = X_d @ cy
            drift_r2 = round(float(np.clip(1.0 - np.sum((yp_arr - y_hat) ** 2) / max(np.sum(yp_arr ** 2), 1e-18), 0.0, 1.0)), 4)
        else:
            Yv_p = float(np.sum(vp_arr * yp_arr) / max(np.sum(vp_arr ** 2), 1e-12))
            Nv_p = float(np.sum(vp_arr * np_arr) / max(np.sum(vp_arr ** 2), 1e-12))
            if not np.any(np.abs(kp_arr) > 1e-8):
                Kv_p = -z_H_over_L * Yv_p
            y_hat = Yv_p * vp_arr
            drift_r2 = round(float(np.clip(1.0 - np.sum((yp_arr - y_hat) ** 2) / max(np.sum(yp_arr ** 2), 1e-18), 0.0, 1.0)), 4)
        sway_source = f"3D VOF Steady Static-Drift CFD ({len(drift_pts)} angles)"

    if len(rot_pts) >= 1:
        rp_arr = np.array([p["r_prime"] for p in rot_pts], dtype=float)
        yp_r = np.array([p["Y_prime"] for p in rot_pts], dtype=float)
        np_r = np.array([p["N_prime"] for p in rot_pts], dtype=float)
        kp_r = np.array([p.get("K_prime", 0.0) for p in rot_pts], dtype=float)
        Nr_clarke = Nr_p
        if len(rot_pts) >= 3 and len(np.unique(np.round(np.abs(rp_arr), 5))) >= 2:
            X_r = np.column_stack([rp_arr, np.abs(rp_arr) * rp_arr])
            cyr, *_ = np.linalg.lstsq(X_r, yp_r, rcond=None)
            cnr, *_ = np.linalg.lstsq(X_r, np_r, rcond=None)
            Yr_p = float(cyr[0])
            Yrr_cfd_override = float(cyr[1])
            if cnr[0] < -1e-5:
                Nr_p = float(cnr[0])
                if cnr[1] <= 0.0:
                    Nrr_cfd_override = float(cnr[1])
                n_hat = X_r @ cnr
            else:
                Nr_p = Nr_clarke
                n_hat = Nr_p * rp_arr
        else:
            Yr_p = float(np.sum(rp_arr * yp_r) / max(np.sum(rp_arr ** 2), 1e-12))
            Nr_cfd = float(np.sum(rp_arr * np_r) / max(np.sum(rp_arr ** 2), 1e-12))
            Nr_p = Nr_cfd if Nr_cfd < -1e-5 else Nr_clarke
            n_hat = Nr_p * rp_arr
        if np.any(np.abs(kp_r) > 1e-8):
            Kr_p = float(np.sum(rp_arr * kp_r) / max(np.sum(rp_arr ** 2), 1e-12))
        else:
            Kr_p = -z_H_over_L * Yr_p
        rot_r2 = round(float(np.clip(1.0 - np.sum((np_r - n_hat) ** 2) / max(np.sum(np_r ** 2), 1e-18), 0.0, 1.0)), 4)
        rot_source = f"3D VOF Steady Rotating-Arm MRF CFD ({len(rot_pts)} rates)"

    # Dimensionalize linear maneuvering derivatives & consistently separate C_A(nu) Munk/Coriolis part (Fossen Eq. 6.116-6.118)
    # U_lin == U0 at forward speed; at U0 -> 0 bollard it provides non-zero viscous oscillatory eddy-shedding damping floor
    U_lin = max(U0, 0.18 * math.sqrt(max(g * T, 0.05)))
    q_f_lin = 0.5 * rho * (L ** 2) * U_lin
    q_m_lin = 0.5 * rho * (L ** 3) * U_lin
    q_r_lin = 0.5 * rho * (L ** 4) * U_lin
    Yv_dim = Yv_p * q_f_lin
    Yr_dim = Yr_p * q_m_lin
    Nv_dim = Nv_p * q_m_lin
    Nr_dim = Nr_p * q_r_lin
    Kv_dim = Kv_p * q_m_lin
    Kr_dim = Kr_p * q_r_lin

    A11, A22, A26 = M_A0[0, 0], M_A0[1, 1], M_A0[1, 5]
    D22 = max(-Yv_dim, 1e-6)
    D26 = -Yr_dim - A11 * U_lin
    D62 = -Nv_dim - (A22 - A11) * U_lin
    D66 = max(-Nr_dim - A26 * U_lin, 0.15 * abs(Nr_dim))

    # Ikeda-Himeno linear + quadratic roll damping
    z_H_m = z_H_over_L * L
    w_roll = 2.0 * math.pi / max(T_roll_s, 0.2)
    b44_crit = 2.0 * (M_RB[3, 3] + M_A_we[3, 3]) * w_roll
    D44_lin = 0.065 * b44_crit + 0.15 * (z_H_m ** 2) * D22
    d44_quad = 0.018 * rho * (L * (B ** 4)) * cb

    D_L = D_rad.copy()
    D_L[0, 0] = -surge_fit["X_u"]
    # Horizontal maneuvering DOFs [1: sway, 5: yaw] use zero-frequency maneuvering derivatives (D22, D26, D62, D66)
    D_L[1, 1] = D22
    D_L[1, 5] = D26
    D_L[5, 1] = D62
    D_L[5, 5] = D66
    D_L[3, 3] = max(D44_lin, D_rad[3, 3])
    # Roll-sway & roll-yaw circulation-lift coupling (K_v, K_r): gyroscopic skew pairing preserves 100% of K_v & K_r and strict passivity!
    D_L[3, 1] = -Kv_dim
    D_L[1, 3] = +Kv_dim
    D_L[3, 5] = -Kr_dim
    D_L[5, 3] = +Kr_dim
    # Ensure heave & pitch have minimum viscous skin/eddy damping even when omega_e is very low or G_33 == 0 (submerged)
    if is_submerged:
        D_L[2, 2] = max(D_L[2, 2], 0.14 * (M_RB[2, 2] + M_A_we[2, 2]) * (U_ref / max(L, 1e-3)))
    else:
        D_L[2, 2] = max(D_L[2, 2], 0.06 * 2.0 * math.sqrt((M_RB[2, 2] + M_A_we[2, 2]) * G_mat[2, 2]))
    D_L[4, 4] = max(D_L[4, 4], 0.06 * 2.0 * math.sqrt((M_RB[4, 4] + M_A_we[4, 4]) * max(G_mat[4, 4], 1e-6)))
    # Enforce strict spectral passivity nu_r^T D_L nu_r > 0 across 6-DOF, 4-DOF, and 3-DOF while preserving skew lift
    D_L = _enforce_strict_damping_passivity(D_L, min_norm_eig=0.08)

    # Equivalent cross-flow SNAME derivatives Y'_|v|v, Y'_{v|r|}, N'_vv, N'_{vvr}, Y'_|r|r, N'_|r|r from 41-station Hoerner strips
    trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    xs_n = np.array([s["x_b_m"] / L for s in stations], dtype=float)
    ts_n = np.array([s["T_m"] / L for s in stations], dtype=float)
    cd_n = cf_scale * np.array([s["cd_2d"] for s in stations], dtype=float)
    Yvv_p = -float(trapz(ts_n * cd_n, xs_n))
    Yvr_p = -2.0 * float(trapz(np.abs(xs_n) * ts_n * cd_n, xs_n))
    Nvv_p = Nvv_cfd_override if Nvv_cfd_override is not None else (-float(trapz(xs_n * ts_n * cd_n, xs_n)))
    Nvvr_p = -(2.0 / 0.22) * float(trapz((xs_n ** 2) * ts_n * cd_n, xs_n))
    Yrr_p = Yrr_cfd_override if Yrr_cfd_override is not None else (-float(trapz(np.abs(xs_n) * xs_n * ts_n * cd_n, xs_n)))
    Nrr_p = Nrr_cfd_override if Nrr_cfd_override is not None else (-float(trapz((np.abs(xs_n) ** 3) * ts_n * cd_n, xs_n)))

    # Fit coupled oblique-turning (v + r') CFD points when present (Y'_{v|r|} & N'_{vvr})
    if len(coupled_vr_pts) >= 2:
        vp_c = np.array([p["v_prime"] for p in coupled_vr_pts], dtype=float)
        rp_c = np.array([p["r_prime"] for p in coupled_vr_pts], dtype=float)
        yp_res = np.array([p["Y_prime"] for p in coupled_vr_pts], dtype=float) - (
            Yv_p * vp_c + Yr_p * rp_c + Yvv_p * np.abs(vp_c) * vp_c + Yrr_p * np.abs(rp_c) * rp_c
        )
        np_res = np.array([p["N_prime"] for p in coupled_vr_pts], dtype=float) - (
            Nv_p * vp_c + Nr_p * rp_c + Nvv_p * (vp_c ** 3) + Nrr_p * np.abs(rp_c) * rp_c
        )
        b_vr = vp_c * np.abs(rp_c)
        b_vvr = (vp_c ** 2) * rp_c
        if float(np.sum(b_vr ** 2)) > 1e-12:
            Yvr_cfd_override = float(np.sum(b_vr * yp_res) / np.sum(b_vr ** 2))
            Yvr_p = Yvr_cfd_override
        if float(np.sum(b_vvr ** 2)) > 1e-12:
            Nvvr_cfd_override = float(np.sum(b_vvr * np_res) / np.sum(b_vvr ** 2))
            Nvvr_p = Nvvr_cfd_override
        sway_source = f"{sway_source} + Coupled v-r ({len(coupled_vr_pts)} pts)"

    # Son & Nomoto (1981) / Yasukawa 4-DOF roll-heel hydrodynamic hull coupling (Y'_phi, N'_phi, Y'_{v|phi|}, N'_{v|phi|})
    Y_phi_p = 0.0 if is_submerged else (-0.00085 * min(b_over_T, 4.5) * cb)
    N_phi_p = 0.0 if is_submerged else (-0.00185 * t_over_L)
    Y_vphi_p = 0.0 if is_submerged else (0.18 * Yv_p)
    N_vphi_p = 0.0 if is_submerged else (-0.22 * abs(Nv_p))
    heel_source = "Axisymmetric Submerged Hull" if is_submerged else "Son-Nomoto 4-DOF Slender-Transom Heel"
    if len(heel_pts) >= 1:
        ph_arr = np.array([p["phi_rad"] for p in heel_pts], dtype=float)
        vp_h = np.array([p["v_prime"] for p in heel_pts], dtype=float)
        yp_h = np.array([p["Y_prime"] for p in heel_pts], dtype=float) - Yv_p * vp_h
        np_h = np.array([p["N_prime"] for p in heel_pts], dtype=float) - Nv_p * vp_h
        pure_h = np.abs(vp_h) <= 1e-5
        if np.any(pure_h) and float(np.sum(ph_arr[pure_h] ** 2)) > 1e-10:
            Y_phi_p = float(np.sum(ph_arr[pure_h] * yp_h[pure_h]) / np.sum(ph_arr[pure_h] ** 2))
            N_phi_p = float(np.sum(ph_arr[pure_h] * np_h[pure_h]) / np.sum(ph_arr[pure_h] ** 2))
        coup_h = ~pure_h
        if np.any(coup_h):
            b_vp = vp_h[coup_h] * np.abs(ph_arr[coup_h])
            if float(np.sum(b_vp ** 2)) > 1e-12:
                Y_vphi_p = float(np.sum(b_vp * (yp_h[coup_h] - Y_phi_p * ph_arr[coup_h])) / np.sum(b_vp ** 2))
                N_vphi_p = float(np.sum(b_vp * (np_h[coup_h] - N_phi_p * ph_arr[coup_h])) / np.sum(b_vp ** 2))
        heel_source = f"3D VOF Steady Heeled CFD ({len(heel_pts)} pts)"
    heel_coupling_dict = {
        "Y_phi_prime": Y_phi_p,
        "N_phi_prime": N_phi_p,
        "Y_vphi_prime": Y_vphi_p,
        "N_vphi_prime": N_vphi_p,
    }

    # 5. Propulsor & Rudder Allocation (subtracting arbitrary CAD origin [x_mid_m, y_mid_m, z_co_m] before cfd_vec_to_fossen!)
    blade_snap = None
    sess_blade_inputs = dict(getattr(session_or_prj, "blade_inputs", None) or {}) if is_session else None
    if is_session and getattr(session_or_prj, "blade_result", None) is not None:
        from hullres_api.blade_bridge import serialize_blade_result

        blade_snap = serialize_blade_result(
            session_or_prj.blade_result,
            getattr(session_or_prj, "blade_rans_report", None),
            root_dir=getattr(session_or_prj, "root", None),
        )
        raw_cpp_wf = getattr(session_or_prj.blade_result, "cpp_workflow", None)
        if isinstance(blade_snap, dict) and raw_cpp_wf is not None and not blade_snap.get("cpp_workflow"):
            blade_snap["cpp_workflow"] = raw_cpp_wf if isinstance(raw_cpp_wf, dict) else getattr(raw_cpp_wf, "__dict__", {})
    z_co_cfd = z_hull_center_m if is_submerged else z_wl_val
    act = _extract_propulsor_and_rudder(
        cfg,
        hyd,
        U0,
        surge_fit["R_T_at_U0_N"],
        rho,
        L,
        T,
        cfd_res,
        blade_snap,
        s_len,
        model_scale_ratio=lam_cfg,
        blade_inputs=sess_blade_inputs,
        x_mid_cfd=x_mid_m,
        y_mid_cfd=y_mid_m,
        z_wl_cfd=z_co_cfd,
        n_hulls=n_hulls_det,
        y_demi_m=y_demi_det,
        is_submerged=is_submerged,
    )

    # 6. Wave Drift / STAWAVE-2 Excitation Summary
    wave_loads: Dict[str, Any] = {"enabled": bool(w_cfg.get("enabled")) and not is_submerged}
    if w_cfg.get("enabled") and not is_submerged:
        try:
            wk = waves_mod.wave_kinematics_and_added_resistance(
                cfg,
                {"hydrostatics": hyd, "domain": prj.domain_cfd()},
                V_ms=float(U0 / max(math.sqrt(s_len), 1e-6)),
                scale=lam_cfg,
            )
            r_aw_val = float(wk["R_AW_ship_N"]) if s_len > 1.0001 else float(wk["R_AW_mean_N"])
            wave_loads.update(
                {
                    "spectrum": str(w_cfg.get("spectrum")),
                    "heading_deg": float(w_cfg.get("heading_deg", 180.0)),
                    "X_wave_drift_mean_N": round(-r_aw_val, 3),
                    "sea_margin_pct": round(float(wk.get("sea_margin_wave_pct", 0.0)), 2),
                    "f_encounter_hz": round(float(wk.get("f_encounter_hz", 0.5)), 4),
                }
            )
        except Exception:
            pass

    # 7. Nomoto Autopilot & IMO MSC.137(76) RK4 Maneuvering Verification
    nomoto, imo = _compute_nomoto_and_imo_maneuvers(
        M_RB,
        M_A0,
        D_L,
        G_mat,
        gz_poly,
        surge_fit,
        stations,
        cf_scale,
        d44_quad,
        act,
        U0,
        L,
        rho,
        m_disp,
        g,
        model_scale_ratio=lam_cfg,
        scale_length_fac=s_len,
        B_wl=B,
        heel_coupling=heel_coupling_dict,
        twin_diff_rpm_pct=twin_diff_rpm_pct,
        rudder_jam_deg=rudder_jam_deg,
    )
    imo["reverse_spiral"] = {
        "course_stable": bool(nomoto["course_stable"]),
        "stability_index_C_prime": float(nomoto["stability_index_C_prime"]),
        "loop_width_deg": float(nomoto.get("spiral_loop_width_deg", 0.0)),
        "loop_height_r_prime": float(nomoto.get("spiral_loop_height_r_prime", 0.0)),
    }

    # 8. Non-Dimensional SNAME Prime (L^2) Derivatives Table with Per-Parameter Provenance
    m_f_norm = 0.5 * rho * (L ** 3)
    m_i_norm = 0.5 * rho * (L ** 5)
    m_c_norm = 0.5 * rho * (L ** 4)
    q_u2_f = max(0.5 * rho * (L ** 2) * (U0 ** 2), float(act.get("q_rud_ref_Pa") or 1.0) * (L ** 2) if U0 < 0.05 else 1e-12)
    q_u2_m = q_u2_f * L
    K_delta_p = act["K_delta_Nm_rad"] / max(q_u2_m, 1e-12)

    sname_prime: List[Dict[str, Any]] = [
        {"symbol": "m'", "dof": "Inertia", "value": round(m_disp / m_f_norm, 6), "dim_value": round(m_disp, 3), "unit": "kg", "source": "3D Mesh Exact"},
        {"symbol": "I'_zz", "dof": "Yaw Inertia", "value": round(M_RB[5, 5] / m_i_norm, 7), "dim_value": round(M_RB[5, 5], 3), "unit": "kg·m²", "source": f"3D Mesh + R66={gyradius_r66_over_L:.2f}L"},
        {"symbol": "X'_udot", "dof": "Surge Added Mass", "value": round(-M_A0[0, 0] / m_f_norm, 6), "dim_value": round(-M_A0[0, 0], 3), "unit": "kg", "source": added_mass_source},
        {"symbol": "Y'_vdot", "dof": "Sway Added Mass", "value": round(-M_A0[1, 1] / m_f_norm, 6), "dim_value": round(-M_A0[1, 1], 3), "unit": "kg", "source": added_mass_source},
        {"symbol": "Y'_rdot", "dof": "Sway-Yaw Added", "value": round(-M_A0[1, 5] / m_c_norm, 7), "dim_value": round(-M_A0[1, 5], 3), "unit": "kg·m", "source": added_mass_source},
        {"symbol": "N'_rdot", "dof": "Yaw Added Inertia", "value": round(-M_A0[5, 5] / m_i_norm, 7), "dim_value": round(-M_A0[5, 5], 3), "unit": "kg·m²", "source": added_mass_source},
        {"symbol": "X'_u", "dof": "Surge Linear", "value": round(surge_fit["X_u"] / max(q_f_lin, 1e-12), 6), "dim_value": round(surge_fit["X_u"], 4), "unit": "N·s/m", "source": surge_fit["source"]},
        {"symbol": "X'_|u|u", "dof": "Surge Quadratic", "value": round(surge_fit["X_uu"] / (0.5 * rho * (L ** 2)), 6), "dim_value": round(surge_fit["X_uu"], 4), "unit": "N·s²/m²", "source": surge_fit["source"]},
        {"symbol": "Y'_v", "dof": "Sway Linear", "value": round(Yv_p, 6), "dim_value": round(Yv_dim, 3), "unit": "N·s/m", "source": sway_source},
        {"symbol": "Y'_r", "dof": "Sway-Rotary", "value": round(Yr_p, 6), "dim_value": round(Yr_dim, 3), "unit": "N·s/rad", "source": rot_source},
        {"symbol": "N'_v", "dof": "Yaw-Drift", "value": round(Nv_p, 6), "dim_value": round(Nv_dim, 3), "unit": "N·m·s/m", "source": sway_source},
        {"symbol": "N'_r", "dof": "Yaw-Rotary", "value": round(Nr_p, 6), "dim_value": round(Nr_dim, 3), "unit": "N·m·s/rad", "source": rot_source},
        {"symbol": "K'_v", "dof": "Roll-Drift", "value": round(-D_L[3, 1] / max(q_m_lin, 1e-12), 6), "dim_value": round(-D_L[3, 1], 3), "unit": "N·m·s/m", "source": sway_source},
        {"symbol": "K'_r", "dof": "Roll-Rotary", "value": round(-D_L[3, 5] / max(q_r_lin, 1e-12), 6), "dim_value": round(-D_L[3, 5], 3), "unit": "N·m·s/rad", "source": rot_source},
        {"symbol": "Y'_|v|v", "dof": "Sway Cross-Flow", "value": round(Yvv_p, 6), "dim_value": round(Yvv_p * 0.5 * rho * (L ** 2), 3), "unit": "N·s²/m²", "source": sway_source},
        {"symbol": "Y'_{v|r|}", "dof": "Sway-Yaw Coupled", "value": round(Yvr_p, 6), "dim_value": round(Yvr_p * 0.5 * rho * (L ** 3), 3), "unit": "N·s²/m", "source": sway_source},
        {"symbol": "N'_{vvr}", "dof": "Yaw Drift-Rotary", "value": round(Nvvr_p, 6), "dim_value": round(Nvvr_p * 0.5 * rho * (L ** 4) / max(U_ref, 1e-6), 3), "unit": "N·m·s³/m²", "source": sway_source},
        {"symbol": "N'_|r|r", "dof": "Yaw Cross-Flow", "value": round(Nrr_p, 6), "dim_value": round(Nrr_p * 0.5 * rho * (L ** 5), 3), "unit": "N·m·s²", "source": rot_source},
        {"symbol": "K'_p", "dof": "Roll Damping", "value": round(-D_L[3, 3] / max(0.5 * rho * (L ** 4) * U_ref, 1e-12), 7), "dim_value": round(-D_L[3, 3], 3), "unit": "N·m·s/rad", "source": "Ikeda-Himeno Roll"},
        {"symbol": "Y'_delta", "dof": "Rudder Lift", "value": round(act["Y_delta_N_rad"] / q_u2_f, 6), "dim_value": round(act["Y_delta_N_rad"], 3), "unit": "N/rad", "source": act["rudder_source"]},
        {"symbol": "N'_delta", "dof": "Rudder Yaw", "value": round(act["N_delta_Nm_rad"] / q_u2_m, 6), "dim_value": round(act["N_delta_Nm_rad"], 3), "unit": "N·m/rad", "source": act["rudder_source"]},
        {"symbol": "K'_delta", "dof": "Rudder Heel", "value": round(K_delta_p, 6), "dim_value": round(act["K_delta_Nm_rad"], 3), "unit": "N·m/rad", "source": act["rudder_source"]},
        {"symbol": "Y'_phi", "dof": "Sway-Heel", "value": round(Y_phi_p, 6), "dim_value": round(Y_phi_p * q_u2_f, 3), "unit": "N/rad", "source": heel_source},
        {"symbol": "N'_phi", "dof": "Yaw-Heel", "value": round(N_phi_p, 6), "dim_value": round(N_phi_p * q_u2_m, 3), "unit": "N·m/rad", "source": heel_source},
    ]

    nu_design = np.array([U0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    C_RB_u0 = m2c(M_RB, nu_design)
    C_A_u0 = m2c(M_A0, nu_design)

    regime_lbl = "Full-Scale Ship (1:1)" if L >= 15.0 or s_len > 1.0001 else f"Model Scale (1:{lam_cfg:g})"

    # Suppress default bilge keels automatically on submerged, multihull, and planing hulls unless explicitly requested
    suppress_bk_default = bool(is_submerged or topology_det in ("catamaran", "trimaran", "swath", "planing"))
    bk_len_def = 0.0 if suppress_bk_default else 0.32
    bk_h_def = 0.0 if suppress_bk_default else 0.018
    appendages_meta = {
        "bilge_keel_length_over_L": float(
            bilge_keel_length_over_L
            if bilge_keel_length_over_L is not None
            else (app_cfg.get("bilge_keel_length_over_L") if app_cfg.get("bilge_keel_length_over_L") is not None else bk_len_def)
        ),
        "bilge_keel_height_over_B": float(
            bilge_keel_height_over_B
            if bilge_keel_height_over_B is not None
            else (app_cfg.get("bilge_keel_height_over_B") if app_cfg.get("bilge_keel_height_over_B") is not None else bk_h_def)
        ),
        "fin_stabilizer_factor": float(
            fin_stabilizer_factor
            if fin_stabilizer_factor != 0.0
            else float(app_cfg.get("fin_stabilizer_factor") or 0.0)
        ),
        "skeg_area_over_LT": round(skeg_ratio, 5),
    }

    vessel_name_str = str(getattr(prj, "project_name", None) or "adriti_vessel")
    criteria_resolved = _resolve_auto_seakeeping_criteria(
        seakeeping_criteria,
        vessel_name=vessel_name_str,
        topology=topology_det,
        cb=cb,
        fn=Fn,
        n_prop=int(act["n_propellers"]),
    )

    out: Dict[str, Any] = {
        "available": True,
        "vessel_name": vessel_name_str,
        "regime_label": regime_lbl,
        "scale_ratio": round(lam_cfg, 4),
        "evaluated_scale_factor": round(s_len, 4),
        "added_mass_method": added_mass_source,
        "double_body_3d": {
            "enabled": bool(int(strip_meta.get("bem_3d_panels") or 0) >= 16),
            "method": added_mass_source,
            "n_panels": int(strip_meta.get("bem_3d_panels") or 0),
        },
        "frame": {
            "name": "Fossen SNAME / NED Body-Fixed Frame",
            "origin": (
                "CO (midship, hull volumetric centerline)"
                if is_submerged
                else "CO (midship, undisturbed waterline, centerline)"
            ),
            "axes": "+x_b forward (bow), +y_b starboard, +z_b downward (keel)",
            "T_cfd_to_fossen_3x3": T_CFD_TO_FOSSEN.tolist(),
            "det_T": round(float(np.linalg.det(T_CFD_TO_FOSSEN)), 6),
        },
        "metadata": {
            "L_wl_m": round(L, 5),
            "B_wl_m": round(B, 5),
            "T_m": round(T, 5),
            "freeboard_m": round(freeboard_m, 5),
            "topology": topology_det,
            "regime": regime_det,
            "is_submerged": is_submerged,
            "submergence_depth_m": round(submergence_depth_m, 5),
            "n_hulls": int(n_hulls_det),
            "y_demi_m": round(y_demi_det, 5),
            "WSA_m2": round(wsa, 5),
            "AWP_m2": round(awp, 5),
            "VOLM_m3": round(volm, 6),
            "mass_kg": round(m_disp, 3),
            "CB": round(cb, 5),
            "rho_kg_m3": round(rho, 3),
            "g_m_s2": round(g, 5),
            "U0_ms": round(U0, 4),
            "U0_kn": round(na.ms_to_knots(U0), 3),
            "Fn": round(Fn, 4),
            "r_g_m": [round(x_g, 5), round(y_g, 5), round(z_g, 5)],
            "GM_T_m": round(gm_t, 5),
            "GM_L_m": round(gm_l, 5),
            "T_heave_s": round(T_heave_s, 3),
            "T_roll_s": round(T_roll_s, 3),
            "T_pitch_s": round(T_pitch_s, 3),
            "gyradius_ratios": [round(gyradius_r44_over_B, 3), round(gyradius_r55_over_L, 3), round(gyradius_r66_over_L, 3)],
            "windage": windage_info,
            **strip_meta,
        },
        "provenance": {
            "hydrostatics": "Submerged body pendulum" if is_submerged else "Integrated mesh hydrostatics",
            "kg_assumed": kg_assumed,
            "kg_source": "Assumed for dynamics preview" if kg_assumed else cg_d["kg_source"],
            "kg_m": kg_val, "free_surface_correction_m": fsc,
            "righting_arm": "Pendulum approximation" if is_submerged else "Wall-sided polynomial approximation",
            "scope": "Engineering simulation. CFD calibration applies only to the indicated derivatives.",
            "added_mass": added_mass_source,
            "added_mass_panels": int(strip_meta.get("bem_3d_panels") or 0),
            "seakeeping_strip_method": "2D Frank Close-Fit Panels + 2.5D High-Speed STF",
            "windage": windage_info["source"],
            "surge_damping": surge_fit["source"],
            "surge_tier": surge_fit["tier"],
            "surge_r2": surge_fit["r2"],
            "sway_yaw_drift": sway_source,
            "drift_cfd_points": len(drift_pts),
            "coupled_vr_cfd_points": len(coupled_vr_pts),
            "heel_cfd_points": len(heel_pts),
            "drift_r2": drift_r2,
            "sway_yaw_rotary": rot_source,
            "rotary_cfd_points": len(rot_pts),
            "rotary_r2": rot_r2,
            "heel_coupling": heel_source,
            "propulsor": act["propeller_source"],
            "rudder": act["rudder_source"],
        },
        "appendages": appendages_meta,
        "matrices_6dof": {
            "dof_labels": ["u (Surge)", "v (Sway)", "w (Heave)", "p (Roll)", "q (Pitch)", "r (Yaw)"],
            "M_RB": np.round(M_RB, 5).tolist(),
            "M_A_zero_freq": np.round(M_A0, 5).tolist(),
            "M_A_wave_freq": np.round(M_A_we, 5).tolist(),
            "M_total_maneuvering": np.round(M_RB + M_A0, 5).tolist(),
            "C_RB_at_U0": np.round(C_RB_u0, 5).tolist(),
            "C_A_at_U0": np.round(C_A_u0, 5).tolist(),
            "D_L": np.round(D_L, 5).tolist(),
            "G": np.round(G_mat, 5).tolist(),
        },
        "matrices_4dof": {
            "dof_labels": ["u (Surge)", "v (Sway)", "p (Roll)", "r (Yaw)"],
            "M_RB": np.round(reduce_matrix(M_RB, [0, 1, 3, 5]), 5).tolist(),
            "M_A": np.round(reduce_matrix(M_A0, [0, 1, 3, 5]), 5).tolist(),
            "D_L": np.round(reduce_matrix(D_L, [0, 1, 3, 5]), 5).tolist(),
            "G": np.round(reduce_matrix(G_mat, [0, 1, 3, 5]), 5).tolist(),
        },
        "matrices_3dof": {
            "dof_labels": ["u (Surge)", "v (Sway)", "r (Yaw)"],
            "M_RB": np.round(reduce_matrix(M_RB, [0, 1, 5]), 5).tolist(),
            "M_A": np.round(reduce_matrix(M_A0, [0, 1, 5]), 5).tolist(),
            "D_L": np.round(reduce_matrix(D_L, [0, 1, 5]), 5).tolist(),
        },
        "nonlinear": {
            "surge": surge_fit,
            "gz_poly_rad": gz_poly,
            "roll_quad_K_pp": round(-d44_quad, 5),
            "crossflow_scale": round(cf_scale, 4),
            "Y_vv_prime": round(Yvv_p, 6),
            "Y_vr_prime": round(Yvr_p, 6),
            "N_vv_prime": round(Nvv_p, 6),
            "N_vvr_prime": round(Nvvr_p, 6),
            "Y_rr_prime": round(Yrr_p, 6),
            "N_rr_prime": round(Nrr_p, 6),
            "K_v_prime": round(-D_L[3, 1] / max(q_m_lin, 1e-12), 6),
            "K_r_prime": round(-D_L[3, 5] / max(q_r_lin, 1e-12), 6),
            "Y_phi_prime": round(Y_phi_p, 6),
            "N_phi_prime": round(N_phi_p, 6),
            "Y_vphi_prime": round(Y_vphi_p, 6),
            "N_vphi_prime": round(N_vphi_p, 6),
        },
        "actuators": act,
        "wave_loads": wave_loads,
        "sname_prime": sname_prime,
        "nomoto": nomoto,
        "imo_maneuvers": imo,
        "stations": stations,
    }

    # 9. Track 1: 4-Quadrant Wageningen / CPP Full-Astern Crash-Stop (IMO MSC.137(76) Track Reach <= 15..20 L)
    crash_stop = simulate_crash_stop(
        out,
        machinery_mode=machinery_mode,
        astern_rpm_ratio=astern_rpm_ratio,
        rudder_hold_deg=rudder_hold_deg,
        cpp_slew_time_s=cpp_slew_time_s,
        cpp_ahead_pitch_deg=cpp_ahead_pitch_deg,
        cpp_astern_pitch_deg=cpp_astern_pitch_deg,
        propulsor_kind=propulsor_kind,
    )
    out["imo_maneuvers"]["crash_stop"] = crash_stop
    out["imo_maneuvers"]["overall_pass"] = bool(out["imo_maneuvers"]["overall_pass"] and crash_stop["track_reach_pass"])

    if _skip_seakeeping:
        if not include_stations:
            out.pop("stations", None)
        return _to_builtin(out)

    # 10. Track 2: Closed-Loop Fossen ILOS + PID Autopilot Waypoint Mission & 6-DOF Sea-Trial Replay
    out["autopilot"] = simulate_autopilot_mission(
        out,
        mission_id=autopilot_mission_id,
        waypoints_over_L=autopilot_waypoints_over_L,
        current_speed_kn=current_speed_kn,
        current_dir_deg=current_dir_deg,
        wind_speed_kn=wind_speed_kn,
        wind_dir_deg=wind_dir_deg,
        include_waves=bool(w_cfg.get("enabled", True)) and not is_submerged,
        propulsor_kind=propulsor_kind,
        cpp_mode=cpp_mode,
        cpp_ahead_pitch_deg=cpp_ahead_pitch_deg,
        twin_diff_rpm_pct=twin_diff_rpm_pct,
        rudder_jam_deg=rudder_jam_deg,
    )

    # 11. Track 3: 2D Close-Fit + 2.5D STF 6-DOF Motion RAOs, STANAG 4154 & SHOL 360-deg Polars (Full-Scale Ship)
    hs_def = float(seakeeping_Hs_m) if seakeeping_Hs_m is not None else (
        float(w_cfg.get("Hs_m") or w_cfg.get("wave_height_m") or 2.5) if w_cfg.get("enabled") else 2.5
    )
    tp_def = float(seakeeping_Tp_s) if seakeeping_Tp_s is not None else (
        float(w_cfg.get("Tp_s") or w_cfg.get("wave_period_s") or 9.0) if w_cfg.get("enabled") else 9.0
    )
    if w_cfg.get("enabled") and w_cfg.get("at_scale") != "ship" and float(hyd["LWL"]) < 22.0 and seakeeping_Hs_m is None:
        sf_w = lam_cfg if lam_cfg >= 2.0 else max(100.0 / max(float(hyd["LWL"]), 0.1), 1.0)
        hs_def = hs_def * sf_w
        tp_def = tp_def * math.sqrt(sf_w)
    hdg_def = float(seakeeping_heading_deg) if seakeeping_heading_deg is not None else float(w_cfg.get("heading_deg") or 180.0)

    sk_in = _scale_fossen_to_full_ship_for_seakeeping(out)
    fb_fs = float(sk_in["metadata"].get("freeboard_m") or 0.0)
    out["seakeeping"] = _to_builtin(
        sk_mod.evaluate_seakeeping_360(
            sk_in,
            criteria_id=criteria_resolved,
            Hs_m=max(hs_def, 0.25),
            Tp_s=max(tp_def, 3.0),
            gamma=float(w_cfg.get("gamma") or 3.3),
            active_heading_deg=hdg_def,
            bridge_xyz_m=bridge_xyz_m,
            helideck_xyz_m=helideck_xyz_m,
            freeboard_bow_m=fb_fs if (not is_submerged and fb_fs > 0.05) else None,
            bilge_keel_length_over_L=appendages_meta["bilge_keel_length_over_L"],
            bilge_keel_height_over_B=appendages_meta["bilge_keel_height_over_B"],
            fin_stabilizer_factor=appendages_meta["fin_stabilizer_factor"],
            solver_tier=seakeeping_solver_tier,
        )
    )
    out["option3_provisions"] = out["seakeeping"].get("option3_provisions") or {}

    if not include_stations:
        out.pop("stations", None)
    return _to_builtin(out)


def auto_remediate_dynamics_and_seakeeping(
    session_or_prj: Any,
    *,
    scale_mode: str = "active",
    target_operability_pct: float = 75.0,
    target_shol_operability_pct: float = 60.0,
    seakeeping_criteria: str = "auto",
    seakeeping_Hs_m: Optional[float] = None,
    seakeeping_Tp_s: Optional[float] = None,
    seakeeping_heading_deg: Optional[float] = None,
    lock_rudder: bool = False,
    lock_cpp_slew: bool = False,
    lock_stabilizers: bool = False,
    apply_to_cfg: bool = True,
    **extract_kwargs: Any,
) -> Dict[str, Any]:
    """Closed-Loop Stage 5 Maneuvering & Seakeeping Auto-Remediation Engine.

    Evaluates IMO MSC.137(76) turning, 10/10 & 20/20 zig-zag, 4-quadrant crash-stop, and 360-deg
    seakeeping / SHOL operability, then automatically sizes minimum-drag rudder geometry, shaft/CPP
    reversal slew schedules, and non-protruding bilge keels / active fin stabilizers when any gate fails.
    """
    is_session = hasattr(session_or_prj, "prj")
    prj = session_or_prj.prj if is_session else session_or_prj
    if prj is None:
        return {"available": False, "reason": "No hull geometry loaded yet."}

    kw = dict(extract_kwargs)
    kw.pop("auto_remediate", None)
    kw.pop("_skip_seakeeping", None)

    cfg_orig = copy.deepcopy(prj.cfg or {})
    cfg_work = copy.deepcopy(cfg_orig)
    prj.cfg = cfg_work

    def _extract_kpis(d: Dict[str, Any]) -> Dict[str, Any]:
        imo_d = d["imo_maneuvers"]
        tc = imo_d["turning_35"]
        zz10 = imo_d["zigzag_10_10"]
        zz20 = imo_d["zigzag_20_20"]
        cs = imo_d["crash_stop"]
        sk = d.get("seakeeping") or {}
        pol = sk.get("polar_360") or {}
        shol = sk.get("shol_polar_360") or {}
        act_pt = sk.get("design_point") or sk.get("active_point") or {}
        op_pct = float(sk.get("operability_index_pct") if sk.get("operability_index_pct") is not None else (pol.get("operability_index_pct") or 0.0))
        shol_pct = float(sk.get("shol_operability_index_pct") if sk.get("shol_operability_index_pct") is not None else (shol.get("operability_index_pct") if shol.get("operability_index_pct") is not None else op_pct))
        roll_rms = float(act_pt.get("roll_rms_deg") or 0.0)
        return {
            "imo_overall_pass": bool(imo_d["overall_pass"]),
            "advance_over_L": round(float(tc["advance_over_L"]), 3),
            "tactical_diameter_over_L": round(float(tc["tactical_diameter_over_L"]), 3),
            "overshoot_10_10_deg": round(float(zz10["overshoot_1_deg"]), 2),
            "zigzag_10_overshoot_deg": round(float(zz10["overshoot_1_deg"]), 2),
            "overshoot_20_20_deg": round(float(zz20["overshoot_1_deg"]), 2),
            "crash_stop_reach_over_L": round(float(cs["track_reach_over_L"]), 3),
            "imo_stop_limit_L": round(float(cs.get("imo_track_reach_limit_L", 15.0)), 2),
            "operability_index_pct": round(op_pct, 2),
            "operability_pct": round(op_pct, 2),
            "shol_operability_index_pct": round(shol_pct, 2),
            "roll_rms_deg": round(roll_rms, 3),
        }

    def _maneuver_passes(d: Dict[str, Any]) -> Tuple[bool, float]:
        imo_d = d["imo_maneuvers"]
        tc = imo_d["turning_35"]
        zz10 = imo_d["zigzag_10_10"]
        zz20 = imo_d["zigzag_20_20"]
        p_turn = bool(tc["advance_pass"] and tc["tactical_pass"])
        p_zz = bool(zz10.get("pass", True) and zz20.get("pass", True))
        ov10_lim = float(zz10.get("imo_ov1_limit_deg", 15.0))
        ov10_lim2 = float(zz10.get("imo_ov2_limit_deg", 30.0))
        viol = (
            max(0.0, float(tc["advance_over_L"]) / 4.5 - 1.0)
            + max(0.0, float(tc["tactical_diameter_over_L"]) / 5.0 - 1.0)
            + max(0.0, float(zz10["overshoot_1_deg"]) / max(ov10_lim, 1.0) - 1.0)
            + max(0.0, float(zz10["overshoot_2_deg"]) / max(ov10_lim2, 1.0) - 1.0)
            + max(0.0, float(zz20["overshoot_1_deg"]) / 25.0 - 1.0)
        )
        return bool(p_turn and p_zz), viol

    try:
        base_out = extract_fossen_model(
            session_or_prj,
            scale_mode=scale_mode,
            seakeeping_criteria=seakeeping_criteria,
            seakeeping_Hs_m=seakeeping_Hs_m,
            seakeeping_Tp_s=seakeeping_Tp_s,
            seakeeping_heading_deg=seakeeping_heading_deg,
            auto_remediate=False,
            **kw,
        )
        if not base_out.get("available"):
            prj.cfg = cfg_orig
            return base_out

        before_kpis = _extract_kpis(base_out)
        meta = base_out["metadata"]
        L = float(meta["L_wl_m"])
        B = float(meta["B_wl_m"])
        T = float(meta["T_m"])
        wsa = float(meta["WSA_m2"])
        U0 = float(meta["U0_ms"])
        U0_kn = float(meta["U0_kn"])
        is_submerged = bool(meta.get("is_submerged", False))
        regime_det = str(meta.get("regime") or meta.get("topology") or "monohull")
        criteria_sel = str((base_out.get("seakeeping") or {}).get("criteria_id") or "nordforsk_merchant")
        course_stable = bool(base_out["nomoto"].get("course_stable", True))

        act0 = base_out["actuators"]
        app0 = base_out["appendages"]
        a_rud0 = float(act0["A_rudder_m2"])
        n_rud0 = int(act0.get("n_rudders") or act0["n_propellers"])
        bk_L0 = float(app0.get("bilge_keel_length_over_L") or 0.0)
        bk_h0 = float(app0.get("bilge_keel_height_over_B") or 0.0)

        actions_applied: List[str] = []
        recommended_rudder_upgrade: Optional[Dict[str, Any]] = None

        cur_out = base_out
        mach_cur = str(kw.get("machinery_mode") or "auto")
        ast_rpm_cur = float(kw.get("astern_rpm_ratio") if kw.get("astern_rpm_ratio") is not None else 0.72)
        slew_cur = kw.get("cpp_slew_time_s")
        ast_pitch_cur = kw.get("cpp_astern_pitch_deg")
        bk_L_cur = app0["bilge_keel_length_over_L"]
        bk_h_cur = app0["bilge_keel_height_over_B"]
        fin_cur = float(app0.get("fin_stabilizer_factor") or 0.0)
        remediated = False

        # 1. IMO Turning Circle & 10/10 + 20/20 Zig-Zag Rudder + Skeg Remediation
        man_ok0, viol0 = _maneuver_passes(cur_out)
        if not man_ok0 and U0 >= 0.05:
            need_twin_rud = bool(int(act0["n_propellers"]) >= 2 or regime_det in ("barge", "catamaran", "trimaran"))
            rud_ladder = [
                {"A_R_over_LT": 0.024, "aspect_ratio": 1.95, "mode": "twisted_costa", "n_rudders": n_rud0, "skeg": 0.0},
                {"A_R_over_LT": 0.030, "aspect_ratio": 2.05, "mode": "twisted_costa", "n_rudders": max(n_rud0, 2 if need_twin_rud else 1), "skeg": 0.008 if not course_stable else 0.0},
                {"A_R_over_LT": 0.036, "aspect_ratio": 2.15, "mode": "high_lift_flap", "n_rudders": max(n_rud0, 2 if need_twin_rud else 1), "skeg": 0.015 if not course_stable else 0.004},
                {"A_R_over_LT": 0.044, "aspect_ratio": 2.25, "mode": "high_lift_flap", "n_rudders": 2, "skeg": 0.024 if not course_stable else 0.010},
                {"A_R_over_LT": 0.050, "aspect_ratio": 2.30, "mode": "steerable_nozzle", "n_rudders": 2, "skeg": 0.032 if not course_stable else 0.014},
            ]
            best_cand = None
            best_trial = None
            best_viol = viol0
            rud_orig = copy.deepcopy(cfg_work.get("rudder") or {})
            app_orig = copy.deepcopy(cfg_work.get("appendages") or {})
            kw_fast = {k: v for k, v in kw.items() if k not in ("machinery_mode", "astern_rpm_ratio", "cpp_slew_time_s", "cpp_astern_pitch_deg")}
            for cand in rud_ladder:
                cfg_work["rudder"] = {
                    **rud_orig,
                    "A_R_over_LT": cand["A_R_over_LT"],
                    "area_m2": None,
                    "aspect_ratio": cand["aspect_ratio"],
                    "mode": cand["mode"],
                    "n_rudders": cand["n_rudders"],
                }
                cfg_work["appendages"] = {**app_orig, "skeg_area_over_LT": cand["skeg"]}
                trial = extract_fossen_model(
                    session_or_prj,
                    scale_mode=scale_mode,
                    seakeeping_criteria=criteria_sel,
                    machinery_mode=mach_cur,
                    astern_rpm_ratio=ast_rpm_cur,
                    cpp_slew_time_s=slew_cur,
                    cpp_astern_pitch_deg=ast_pitch_cur,
                    auto_remediate=False,
                    _skip_seakeeping=True,
                    **kw_fast,
                )
                ok_c, viol_c = _maneuver_passes(trial)
                if ok_c:
                    best_cand = cand
                    best_trial = trial
                    break
                if viol_c < best_viol - 1e-4:
                    best_viol = viol_c
                    best_cand = cand
                    best_trial = trial

            if best_cand is not None and best_trial is not None:
                tc_b = best_trial["imo_maneuvers"]["turning_35"]
                zz_b = best_trial["imo_maneuvers"]["zigzag_10_10"]
                if lock_rudder:
                    cfg_work["rudder"] = rud_orig
                    cfg_work["appendages"] = app_orig
                    recommended_rudder_upgrade = {
                        "needed": True,
                        "reason": "IMO MSC.137(76) turning or zig-zag overshoot exceeded limit with rudder locked.",
                        "A_R_over_LT": round(float(best_cand["A_R_over_LT"]), 4),
                        "A_rudder_m2": round(float(best_trial["actuators"]["A_rudder_m2"]), 4),
                        "aspect_ratio": round(float(best_cand["aspect_ratio"]), 2),
                        "rudder_type": str(best_cand["mode"]),
                        "n_rudders": int(best_cand["n_rudders"]),
                        "skeg_area_over_LT": round(float(best_cand["skeg"]), 4),
                        "projected_tactical_diameter_over_L": round(float(tc_b["tactical_diameter_over_L"]), 3),
                        "projected_overshoot_10_10_deg": round(float(zz_b["overshoot_1_deg"]), 2),
                    }
                else:
                    cfg_work["rudder"] = {
                        **rud_orig,
                        "A_R_over_LT": best_cand["A_R_over_LT"],
                        "area_m2": None,
                        "aspect_ratio": best_cand["aspect_ratio"],
                        "mode": best_cand["mode"],
                        "n_rudders": best_cand["n_rudders"],
                    }
                    cfg_work["appendages"] = {**app_orig, "skeg_area_over_LT": best_cand["skeg"]}
                    cur_out = best_trial
                    remediated = True
                    skeg_note = f" + aft skeg ({100.0 * best_cand['skeg']:.1f}% L·T)" if best_cand["skeg"] > 0.0 else ""
                    actions_applied.append(
                        f"Upgraded steering to {best_cand['n_rudders']}x {best_cand['mode']} rudder "
                        f"(A_R/(L·T)={best_cand['A_R_over_LT']:.3f}, AR={best_cand['aspect_ratio']:.2f}){skeg_note}: "
                        f"TD={tc_b['tactical_diameter_over_L']:.2f}L, 10/10 overshoot={zz_b['overshoot_1_deg']:.1f}°."
                    )
            else:
                cfg_work["rudder"] = rud_orig
                cfg_work["appendages"] = app_orig

        # 2. IMO Full-Astern Crash-Stop Reversal Remediation
        cs_cur = cur_out["imo_maneuvers"]["crash_stop"]
        if not bool(cs_cur["track_reach_pass"]) and U0 >= 0.05 and not lock_cpp_slew:
            cs_ladder = [
                {"mode": "cpp_slew", "slew_s": 8.5, "ast_pitch": -22.0, "ast_rpm": max(ast_rpm_cur, 0.85)},
                {"mode": "cpp_slew", "slew_s": 5.5, "ast_pitch": -25.0, "ast_rpm": max(ast_rpm_cur, 0.92)},
                {"mode": "electric_geared", "slew_s": 4.5, "ast_pitch": -26.0, "ast_rpm": 0.98},
                {"mode": "cpp_slew", "slew_s": 3.5, "ast_pitch": -28.0, "ast_rpm": 1.00},
            ]
            best_cs_cand = None
            best_cs_reach = float(cs_cur["track_reach_over_L"])
            cur_with_st = cur_out if "stations" in cur_out else {**cur_out, "stations": base_out.get("stations") or []}
            for c_cand in cs_ladder:
                cs_try = simulate_crash_stop(
                    cur_with_st,
                    machinery_mode=c_cand["mode"],
                    astern_rpm_ratio=c_cand["ast_rpm"],
                    rudder_hold_deg=float(kw.get("rudder_hold_deg") or 0.0),
                    cpp_slew_time_s=c_cand["slew_s"],
                    cpp_ahead_pitch_deg=kw.get("cpp_ahead_pitch_deg"),
                    cpp_astern_pitch_deg=c_cand["ast_pitch"],
                )
                reach_try = float(cs_try["track_reach_over_L"])
                if bool(cs_try["track_reach_pass"]):
                    best_cs_cand = c_cand
                    best_cs_reach = reach_try
                    break
                if reach_try < best_cs_reach - 0.15:
                    best_cs_reach = reach_try
                    best_cs_cand = c_cand
            if best_cs_cand is not None:
                mach_cur = str(best_cs_cand["mode"])
                slew_cur = float(best_cs_cand["slew_s"])
                ast_pitch_cur = float(best_cs_cand["ast_pitch"])
                ast_rpm_cur = float(best_cs_cand["ast_rpm"])
                p_orig = dict(cfg_work.get("propeller") or {})
                p_orig["cpp_slew_time_s"] = slew_cur
                p_orig["cpp_astern_pitch_deg"] = ast_pitch_cur
                p_orig["astern_rpm_ratio"] = ast_rpm_cur
                if mach_cur == "cpp_slew":
                    p_orig["kind"] = "cpp"
                cfg_work["propeller"] = p_orig
                remediated = True
                actions_applied.append(
                    f"Optimized full-astern reversal ({mach_cur}, slew={slew_cur:.1f}s, astern_rpm={100.0 * ast_rpm_cur:.0f}%): "
                    f"crash-stop reach reduced to {best_cs_reach:.2f}L (limit {cs_cur.get('imo_track_reach_limit_L', 15.0):.1f}L)."
                )

        # Re-evaluate full model if maneuvering or crash-stop updated before checking seakeeping
        kw_final = {
            k: v
            for k, v in kw.items()
            if k
            not in (
                "machinery_mode",
                "astern_rpm_ratio",
                "cpp_slew_time_s",
                "cpp_astern_pitch_deg",
                "bilge_keel_length_over_L",
                "bilge_keel_height_over_B",
                "fin_stabilizer_factor",
            )
        }
        if remediated:
            cur_out = extract_fossen_model(
                session_or_prj,
                scale_mode=scale_mode,
                seakeeping_criteria=criteria_sel,
                seakeeping_Hs_m=seakeeping_Hs_m,
                seakeeping_Tp_s=seakeeping_Tp_s,
                seakeeping_heading_deg=seakeeping_heading_deg,
                machinery_mode=mach_cur,
                astern_rpm_ratio=ast_rpm_cur,
                cpp_slew_time_s=slew_cur,
                cpp_astern_pitch_deg=ast_pitch_cur,
                bilge_keel_length_over_L=bk_L_cur,
                bilge_keel_height_over_B=bk_h_cur,
                fin_stabilizer_factor=fin_cur,
                auto_remediate=False,
                **kw_final,
            )

        # 3. 360-Deg Seakeeping & SHOL Roll Stabilization Remediation (Bilge Keels + Active Fin Stabilizers)
        sk_cur = cur_out["seakeeping"]
        op_cur = float(sk_cur.get("operability_index_pct") or sk_cur["polar_360"].get("operability_index_pct") or 0.0)
        shol_cur = float(sk_cur.get("shol_operability_index_pct") if sk_cur.get("shol_operability_index_pct") is not None else ((sk_cur.get("shol_polar_360") or {}).get("operability_index_pct") or op_cur))
        dp_cur = sk_cur.get("design_point") or sk_cur.get("active_point") or {}
        roll_cur = float(dp_cur.get("roll_rms_deg") or 0.0)
        roll_lim = float((sk_cur.get("limits") or {}).get("roll_rms_deg") or 6.0)
        mean_hs_cur = float(np.mean(sk_cur["polar_360"].get("limiting_Hs_m") or [2.5]))
        need_sk = (
            (op_cur < float(target_operability_pct))
            or (roll_cur > roll_lim)
            or (criteria_sel == "stanag_4154_naval" and shol_cur < float(target_shol_operability_pct))
        )
        if need_sk and not lock_stabilizers and not is_submerged:
            if regime_det in ("catamaran", "trimaran", "swath", "planing"):
                stab_ladder = [
                    (0.0, 0.0, 0.85 if U0_kn >= 6.0 else 0.35),
                    (0.0, 0.0, 1.50 if U0_kn >= 6.0 else 0.50),
                ]
            else:
                stab_ladder = [
                    (max(bk_L_cur, 0.38), max(bk_h_cur, 0.025), max(fin_cur, 0.0)),
                    (max(bk_L_cur, 0.44), max(bk_h_cur, 0.032), max(fin_cur, 0.80 if U0_kn >= 6.0 else 0.0)),
                    (max(bk_L_cur, 0.45), max(bk_h_cur, 0.035), max(fin_cur, 1.50 if U0_kn >= 5.0 else 0.35)),
                ]
            best_stab = None
            best_sk_dict = None
            best_op_score = (
                op_cur
                + (0.35 * shol_cur if criteria_sel == "stanag_4154_naval" else 0.0)
                + 3.5 * mean_hs_cur
                - 1.5 * roll_cur
            )
            out_with_st = cur_out if "stations" in cur_out else {**cur_out, "stations": base_out.get("stations") or []}
            sk_fs_in = _scale_fossen_to_full_ship_for_seakeeping(out_with_st)
            fb_fs_rem = float(sk_fs_in["metadata"].get("freeboard_m") or 0.0)
            for bk_l_try, bk_h_try, fin_try in stab_ladder:
                sk_try = _to_builtin(
                    sk_mod.evaluate_seakeeping_360(
                        sk_fs_in,
                        criteria_id=criteria_sel,
                        Hs_m=float(sk_cur["sea_state"]["Hs_m"]),
                        Tp_s=float(sk_cur["sea_state"]["Tp_s"]),
                        gamma=float(sk_cur["sea_state"]["gamma"]),
                        active_heading_deg=float(sk_cur["sea_state"]["active_heading_deg"]),
                        bridge_xyz_m=kw.get("bridge_xyz_m"),
                        helideck_xyz_m=kw.get("helideck_xyz_m"),
                        freeboard_bow_m=fb_fs_rem if fb_fs_rem > 0.05 else None,
                        bilge_keel_length_over_L=bk_l_try,
                        bilge_keel_height_over_B=bk_h_try,
                        fin_stabilizer_factor=fin_try,
                        solver_tier=str(kw.get("seakeeping_solver_tier") or SeakeepingSolverTier.CLOSE_FIT_STF_2P5D.value),
                    )
                )
                op_t = float(sk_try.get("operability_index_pct") or sk_try["polar_360"].get("operability_index_pct") or 0.0)
                sh_t = float(sk_try.get("shol_operability_index_pct") if sk_try.get("shol_operability_index_pct") is not None else op_t)
                dp_t = sk_try.get("design_point") or sk_try.get("active_point") or {}
                roll_t = float(dp_t.get("roll_rms_deg") or 0.0)
                mean_hs_t = float(np.mean(sk_try["polar_360"].get("limiting_Hs_m") or [2.5]))
                sc_t = (
                    op_t
                    + (0.35 * sh_t if criteria_sel == "stanag_4154_naval" else 0.0)
                    + 3.5 * mean_hs_t
                    - 1.5 * roll_t
                )
                passes_t = (
                    (op_t >= float(target_operability_pct))
                    and (roll_t <= roll_lim)
                    and (criteria_sel != "stanag_4154_naval" or sh_t >= float(target_shol_operability_pct))
                )
                if passes_t:
                    best_stab = (bk_l_try, bk_h_try, fin_try)
                    best_sk_dict = sk_try
                    break
                if sc_t > best_op_score + 0.5:
                    best_op_score = sc_t
                    best_stab = (bk_l_try, bk_h_try, fin_try)
                    best_sk_dict = sk_try

            if best_stab is not None and best_sk_dict is not None:
                bk_L_cur, bk_h_cur, fin_cur = best_stab
                app_upd = dict(cfg_work.get("appendages") or {})
                app_upd["bilge_keel_length_over_L"] = bk_L_cur
                app_upd["bilge_keel_height_over_B"] = bk_h_cur
                app_upd["fin_stabilizer_factor"] = fin_cur
                cfg_work["appendages"] = app_upd
                cur_out["appendages"]["bilge_keel_length_over_L"] = bk_L_cur
                cur_out["appendages"]["bilge_keel_height_over_B"] = bk_h_cur
                cur_out["appendages"]["fin_stabilizer_factor"] = fin_cur
                cur_out["seakeeping"] = best_sk_dict
                cur_out["option3_provisions"] = best_sk_dict.get("option3_provisions") or {}
                remediated = True
                fin_lbl = f" + active fin stabilizers (gain={fin_cur:.2f})" if fin_cur > 0.0 else ""
                bk_lbl = f"bilge keels (L_BK={bk_L_cur:.2f}L, b_BK={bk_h_cur:.3f}B)" if bk_L_cur > 0.0 else "zero-drag hull profile"
                op_new_v = float(best_sk_dict.get("operability_index_pct") or best_sk_dict["polar_360"].get("operability_index_pct") or 0.0)
                dp_new = best_sk_dict.get("design_point") or best_sk_dict.get("active_point") or {}
                actions_applied.append(
                    f"Sized {bk_lbl}{fin_lbl}: 360° operability {op_cur:.1f}% -> "
                    f"{op_new_v:.1f}% (roll RMS {float(dp_new.get('roll_rms_deg') or 0.0):.2f}°)."
                )

        # 4. Safe Operating Speed & Heading Envelope from 360-deg Limiting-Hs Polar
        pol_f = cur_out["seakeeping"]["polar_360"]
        spds_kn = [float(v) for v in (pol_f.get("speed_rings_kn") or pol_f.get("speeds_kn") or [U0_kn])]
        hdgs_deg = [float(h) for h in (pol_f.get("headings_deg") or [180.0])]
        cells_f = pol_f.get("cells") or []
        if cells_f and len(cells_f[0]) == len(spds_kn):
            ring_scores = [
                sum((1.0 if c_row[r_i].get("operable") else 0.0) - 0.005 * float(c_row[r_i].get("max_utilization_pct", 0.0)) for c_row in cells_f)
                for r_i in range(len(spds_kn))
            ]
            if U0_kn >= 1.0 and len(spds_kn) > 1:
                fwd_idxs = [i for i, v in enumerate(spds_kn) if v >= 2.0]
                best_r = int(fwd_idxs[int(np.argmax([ring_scores[i] for i in fwd_idxs]))]) if fwd_idxs else int(np.argmax(ring_scores))
            else:
                best_r = int(np.argmax(ring_scores))
        else:
            best_r = len(spds_kn) - 1
        v_opt_kn = round(float(spds_kn[best_r]), 2)
        lim_hs_arr = np.asarray(pol_f.get("limiting_Hs_m") or [2.5], dtype=float)
        best_c = int(np.argmax(lim_hs_arr))
        center_hdg = float(hdgs_deg[min(best_c, len(hdgs_deg) - 1)])
        sec_lo = round(max(0.0, center_hdg - 30.0), 1)
        sec_hi = round(min(360.0, center_hdg + 30.0), 1)
        sector_label = f"{sec_lo:.0f}°–{sec_hi:.0f}° (Optimum Wave-Heading Window)"

        after_kpis = _extract_kpis(cur_out)
        op_pass_after = (
            bool(after_kpis["operability_index_pct"] >= float(target_operability_pct))
            and bool(after_kpis["roll_rms_deg"] <= roll_lim)
            and (criteria_sel != "stanag_4154_naval" or after_kpis["shol_operability_index_pct"] >= float(target_shol_operability_pct))
        )
        imo_gate_ok = True if U0 < 0.05 else bool(after_kpis["imo_overall_pass"])
        all_gates_passed = bool(imo_gate_ok and (op_pass_after or is_submerged))

        # 5. Appendage Wetted-Area & Bare-Hull Resistance Delta Estimate (for Stage 4 feedback check > 1.5%)
        act_f = cur_out["actuators"]
        a_rud_f = float(act_f["A_rudder_m2"])
        n_rud_f = int(act_f.get("n_rudders") or act_f["n_propellers"])
        skeg_f = float(cur_out["appendages"].get("skeg_area_over_LT") or 0.0)
        s_before = 2.0 * a_rud0 * n_rud0 + 4.0 * (bk_L0 * L) * (bk_h0 * B)
        s_after = (
            2.0 * a_rud_f * n_rud_f
            + 2.0 * skeg_f * L * T
            + 4.0 * (bk_L_cur * L) * (bk_h_cur * B)
            + ((0.0055 * L * T * fin_cur) if fin_cur > 0.0 else 0.0)
        )
        delta_s_m2 = round(float(s_after - s_before), 4)
        delta_res_pct = round(float(100.0 * 1.45 * (s_after - s_before) / max(wsa, 1e-6)), 3)

        crit_profile = "nato_stanag_4154" if criteria_sel == "stanag_4154_naval" else criteria_sel
        cur_out["remediation_summary"] = {
            "available": True,
            "enabled": True,
            "remediated": bool(remediated),
            "auto_remediated": bool(remediated),
            "all_gates_passed": all_gates_passed,
            "regime_detected": regime_det,
            "criteria_selected": criteria_sel,
            "criteria_profile": crit_profile,
            "actions_applied": actions_applied,
            "parameter_updates": {
                "A_rudder_m2": round(a_rud_f, 4),
                "A_R_over_LT": round(float(act_f.get("A_R_over_LT") or (a_rud_f / max(L * T, 1e-6))), 5),
                "rudder_aspect_ratio": round(float(act_f.get("rudder_aspect_ratio") or 1.80), 3),
                "rudder_type": str(act_f.get("rudder_mode") or "spade"),
                "n_rudders": int(n_rud_f),
                "skeg_area_over_LT": round(skeg_f, 5),
                "cpp_slew_time_s": (
                    round(float(cur_out["imo_maneuvers"]["crash_stop"]["cpp_slew_time_s"]), 2)
                    if cur_out["imo_maneuvers"]["crash_stop"].get("cpp_slew_time_s") is not None
                    else 0.0
                ),
                "astern_rpm_ratio": round(float(ast_rpm_cur), 3),
                "bilge_keel_length_over_L": round(float(bk_L_cur), 4),
                "bilge_keel_height_over_B": round(float(bk_h_cur), 4),
                "fin_stabilizer_enabled": bool(fin_cur > 0.0),
                "fin_stabilizer_factor": round(float(fin_cur), 3),
            },
            "delta_appendage_wetted_area_m2": delta_s_m2,
            "delta_resistance_est_pct": delta_res_pct,
            "safe_operating_envelope": {
                "V_opt_kn": v_opt_kn,
                "recommended_heading_sector_deg": [sec_lo, sec_hi],
            },
            "safe_envelope": {
                "recommended_speed_kn": v_opt_kn,
                "preferred_heading_sector": sector_label,
            },
            "before_kpis": before_kpis,
            "after_kpis": after_kpis,
            "recommended_rudder_upgrade": recommended_rudder_upgrade,
        }
        cur_out["recommended_rudder_upgrade"] = recommended_rudder_upgrade

        prj.cfg = cfg_work if apply_to_cfg else cfg_orig
        return _to_builtin(cur_out)
    except Exception:
        prj.cfg = cfg_orig
        raise


def _to_builtin(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays to native Python primitives for clean YAML/JSON serialization."""
    if isinstance(obj, np.generic):
        return _to_builtin(obj.item())
    if isinstance(obj, np.ndarray):
        return [_to_builtin(x) for x in obj.tolist()]
    if obj is None or isinstance(obj, (bool, str, int, float)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(x) for x in obj]
    return obj


# --------------------------------------------------------------------------------------
# Python-First Digital-Twin Exporters (.py Runnable 6-DOF Simulator, .json, .yaml, .npz)
# --------------------------------------------------------------------------------------
def export_fossen_python_sim(fossen_data: Dict[str, Any], out_path: str | Path) -> Path:
    """Export a self-contained, runnable Python NumPy 6-DOF vectorial Fossen marine craft simulator (``.py``)
    exposing ``FossenVessel6DOF`` with exact skew-symmetric Coriolis ``m2c``, 41-station Hoerner cross-flow strips,
    5th-order large-angle ``GZ(phi)``, propulsor ``K_T(J)``, slipstream rudder polar, and CLI demo runner.
    """
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = fossen_data["metadata"]
    m6 = fossen_data["matrices_6dof"]
    nl = fossen_data["nonlinear"]
    act = fossen_data["actuators"]
    st = fossen_data.get("stations") or []
    xs_list = [round(float(s["x_b_m"]), 6) for s in st]
    t_cd_list = [round(float(s["T_m"] * s["cd_2d"] * nl["crossflow_scale"]), 6) for s in st]

    code = f'''#!/usr/bin/env python3
"""
Standalone Python 6-DOF Vectorial Fossen Marine Craft Simulator
Vessel : {fossen_data.get("vessel_name", "adriti_vessel")} ({fossen_data.get("regime_label", "")})
Frame  : Fossen SNAME / NED Body-Fixed (+x_b forward bow, +y_b starboard, +z_b downward about midship WL CO)

Equation of Motion (Thor I. Fossen, Handbook of Marine Craft Hydrodynamics and Motion Control, 2nd Ed., 2021):
    (M_RB + M_A) * nu_dot + (C_RB(nu) + C_A(nu)) * nu + (D_L + D_NL(nu)) * nu + g(eta)
        = tau_prop(nu, n_rps) + tau_rudder(nu, n_rps, delta_rad) + tau_ext

Usage:
    python {p.name}
    # Or import in your own Python control / RL / autonomy loop:
    from {p.stem} import FossenVessel6DOF
    vessel = FossenVessel6DOF()
    eta, nu, hist = vessel.simulate_turning_circle(delta_deg=35.0, t_end=60.0)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import numpy as np


def skew3(a: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -a[2], a[1]],
        [a[2], 0.0, -a[0]],
        [-a[1], a[0], 0.0],
    ], dtype=float)


def m2c(M: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Exact skew-symmetric 6x6 Coriolis-centripetal matrix C(nu) = -C(nu)^T (Fossen Theorem 3.2)."""
    Ms = 0.5 * (M + M.T)
    nu1, nu2 = nu[:3], nu[3:6]
    S1 = skew3(Ms[:3, :3] @ nu1 + Ms[:3, 3:6] @ nu2)
    S2 = skew3(Ms[3:6, :3] @ nu1 + Ms[3:6, 3:6] @ nu2)
    C = np.zeros((6, 6), dtype=float)
    C[:3, 3:6] = -S1
    C[3:6, :3] = -S1
    C[3:6, 3:6] = -S2
    return C


def euler_kinematics_6dof(eta: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """6-DOF body-to-NED kinematic transformation eta_dot = J(eta) @ nu."""
    phi, theta, psi = float(eta[3]), float(eta[4]), float(eta[5])
    cp, sp = math.cos(phi), math.sin(phi)
    ct = math.cos(theta)
    if abs(ct) < 1e-4:
        ct = math.copysign(1e-4, ct if ct != 0.0 else 1.0)
    st = math.sin(theta)
    tt = st / ct
    cs, ss = math.cos(psi), math.sin(psi)

    R_nb = np.array([
        [cs * ct, -ss * cp + cs * st * sp, ss * sp + cs * cp * st],
        [ss * ct, cs * cp + sp * st * ss, -cs * sp + st * ss * cp],
        [-st, ct * sp, ct * cp],
    ], dtype=float)
    T_ang = np.array([
        [1.0, sp * tt, cp * tt],
        [0.0, cp, -sp],
        [0.0, sp / ct, cp / ct],
    ], dtype=float)
    eta_dot = np.zeros(6, dtype=float)
    eta_dot[:3] = R_nb @ nu[:3]
    eta_dot[3:6] = T_ang @ nu[3:6]
    return eta_dot


class FossenVessel6DOF:
    """6-DOF Vectorial Marine Craft Model extracted by Adriti Maritime Studio."""

    VESSEL_NAME: str = {json.dumps(fossen_data.get("vessel_name", "adriti_vessel"))}
    L_WL: float = {meta["L_wl_m"]}
    B_WL: float = {meta["B_wl_m"]}
    DRAFT: float = {meta["T_m"]}
    RHO: float = {meta["rho_kg_m3"]}
    G_ACC: float = {meta["g_m_s2"]}
    MASS: float = {meta["mass_kg"]}
    U0: float = {meta["U0_ms"]}

    def __init__(self, use_wave_freq_added_mass: bool = False) -> None:
        self.M_RB = np.array({json.dumps(m6["M_RB"])}, dtype=float)
        self.M_A0 = np.array({json.dumps(m6["M_A_zero_freq"])}, dtype=float)
        self.M_A_we = np.array({json.dumps(m6["M_A_wave_freq"])}, dtype=float)
        self.M_A = self.M_A_we if use_wave_freq_added_mass else self.M_A0
        self.M_inv = np.linalg.inv(self.M_RB + self.M_A)
        self.D_L = np.array({json.dumps(m6["D_L"])}, dtype=float)
        self.G_lin = np.array({json.dumps(m6["G"])}, dtype=float)

        # Nonlinear surge resistance, 5th-order GZ(phi), quadratic roll, and 41-station Hoerner cross-flow strips
        self.X_u = {nl["surge"]["X_u"]}
        self.X_uu = {nl["surge"]["X_uu"]}
        self.X_uuu = {nl["surge"]["X_uuu"]}
        self.gz_poly = np.array({json.dumps(nl["gz_poly_rad"])}, dtype=float)
        self.K_pp = {nl["roll_quad_K_pp"]}
        self.xs_strip = np.array({json.dumps(xs_list)}, dtype=float)
        t_cd = np.array({json.dumps(t_cd_list)}, dtype=float)
        dx = np.zeros_like(self.xs_strip)
        if len(self.xs_strip) >= 3:
            dx[1:-1] = 0.5 * (self.xs_strip[2:] - self.xs_strip[:-2])
            dx[0] = 0.5 * (self.xs_strip[1] - self.xs_strip[0])
            dx[-1] = 0.5 * (self.xs_strip[-1] - self.xs_strip[-2])
        self.w_strip = 0.5 * self.RHO * t_cd * dx
        self.xw_strip = self.xs_strip * self.w_strip
        self.z_cf_arm = 0.42 * self.DRAFT

        # Propulsor & Rudder allocation
        self.n_prop = {act["n_propellers"]}
        self.D_prop = {act["D_m"]}
        self.t_ded = {act["t_deduction"]}
        self.w_wake = {act["w_wake"]}
        self.n0_rps = {act["n0_rps"]}
        self.x_p = {act["x_p_m"]}
        self.z_p = {act["z_p_m"]}
        self.KT_poly = np.array({json.dumps(act["KT_poly"])}, dtype=float)
        self.KQ_poly = np.array({json.dumps(act["KQ_poly"])}, dtype=float)

        self.x_R = {act["x_R_m"]}
        self.gamma_R = {act.get("gamma_R", 0.42)}
        self.w_R = {act.get("w_R", act["w_wake"])}
        self.kappa_slip = {act.get("kappa_slip", 0.55)}
        self.A_rudder = {act.get("A_rudder_m2", 0.018 * meta["L_wl_m"] * meta["T_m"])}
        self.q_rud_ref = {max(float(act.get("q_rud_ref_Pa") or 1.0), 1.0)}
        self.U_ref = {max(float(meta["U0_ms"]), 0.45 * math.sqrt(max(float(meta["g_m_s2"]) * float(meta["T_m"]), 0.05)))}
        self.Y_delta = {act["Y_delta_N_rad"]}
        self.N_delta = {act["N_delta_Nm_rad"]}
        self.K_delta = {act["K_delta_Nm_rad"]}
        self.X_dd = {act["X_deltadelta_N_rad2"]}
        self.delta_max_rad = math.radians({act["delta_max_deg"]})
        self.delta_stall_rad = math.radians({act["delta_stall_deg"]})
        self.delta_rate_max_rad_s = math.radians({act["delta_rate_max_deg_s"]})

        # Nomoto & ILOS Autopilot default gains
        self.K_nomoto = {fossen_data["nomoto"]["K_1_s"]}
        self.T_nomoto = {fossen_data["nomoto"]["T_s"]}

    def wageningen_4quadrant(self, u: float, n_rps: float, pitch_norm: float = 1.0) -> Tuple[float, float]:
        """Nonsingular 4-quadrant Wageningen thrust [N] & shaft torque [N·m] per shaft across [-pi, +pi]."""
        u_f, n_f = float(u), float(n_rps)
        if abs(u_f) < 1e-12 and abs(n_f) < 1e-12:
            return 0.0, 0.0
        u_sc = max(0.06 * abs(n_f) * self.D_prop, 0.05)
        s_u = 0.5 * (1.0 + math.tanh(float(np.clip(u_f / u_sc, -25.0, 25.0))))
        w_eff = self.w_wake * (0.06 + 0.94 * s_u)
        V_A = u_f * (1.0 - w_eff)
        v_rot = 0.7 * math.pi * n_f * self.D_prop
        V_R2 = V_A * V_A + v_rot * v_rot
        if V_R2 < 1e-12:
            return 0.0, 0.0
        beta_p = math.atan2(V_A, v_rot)
        A0 = 0.25 * math.pi * (self.D_prop ** 2)
        a0, a1, a2 = float(self.KT_poly[0]), float(self.KT_poly[1]), float(self.KT_poly[2])
        b0, b1, b2 = float(self.KQ_poly[0]), float(self.KQ_poly[1]), float(self.KQ_poly[2])
        if abs(a2) > 1e-6:
            dj = max(0.0, a1 * a1 - 4.0 * a2 * a0)
            cands = [r for r in ((-a1 - math.sqrt(dj)) / (2.0 * a2), (-a1 + math.sqrt(dj)) / (2.0 * a2)) if r > 0.25]
            J_T0 = float(np.clip(min(cands) if cands else (-a0 / min(a1, -0.15)), 0.60, 1.48))
        else:
            J_T0 = float(np.clip(-a0 / min(a1, -0.15), 0.60, 1.48))
        J_Q0 = float(np.clip(1.09 * J_T0, 0.65, 1.68))
        c_conv = 0.49 * (math.pi ** 3) / 8.0
        ct0, cq0 = max(a0, 0.14) / c_conv, max(b0, 0.016) / c_conv
        kt_k = (0.7 * math.pi) / J_T0
        cb1, sb1 = math.cos(beta_p), math.sin(beta_p)
        if abs(pitch_norm - 1.0) > 1e-4:
            ct = ct0 * (pitch_norm * cb1 - 0.92 * kt_k * sb1)
            cq = cq0 * (0.18 + 0.82 * (pitch_norm ** 2) * cb1 - 0.50 * pitch_norm * kt_k * sb1)
        else:
            cb2, sb2 = math.cos(2.0 * beta_p), math.sin(2.0 * beta_p)
            sb3 = math.sin(3.0 * beta_p)
            bt0 = math.atan2(J_T0, 0.7 * math.pi)
            B1_t = -(0.06 + 0.88 * math.cos(bt0) + 0.06 * math.cos(2.0 * bt0) - 0.18 * math.sin(2.0 * bt0) + 1.05 * math.sin(3.0 * bt0)) / max(math.sin(bt0) + math.sin(3.0 * bt0), 0.35)
            ct_4q = ct0 * (0.06 + 0.88 * cb1 + 0.06 * cb2 + B1_t * sb1 - 0.18 * sb2 + (B1_t + 1.05) * sb3)
            bq0 = math.atan2(J_Q0, 0.7 * math.pi)
            B1_q = -(0.045 + 0.91 * math.cos(bq0) + 0.045 * math.cos(2.0 * bq0) - 0.16 * math.sin(2.0 * bq0) + 0.92 * math.sin(3.0 * bq0)) / max(math.sin(bq0) + math.sin(3.0 * bq0), 0.35)
            cq_4q = cq0 * (0.045 + 0.91 * cb1 + 0.045 * cb2 + B1_q * sb1 - 0.16 * sb2 + (B1_q + 0.92) * sb3)
            if n_f > 1e-6 and V_A >= 0.0 and (V_A / (n_f * self.D_prop)) < 0.96 * J_T0:
                J = V_A / (n_f * self.D_prop)
                den = (math.pi / 8.0) * (J * J + 0.49 * (math.pi ** 2))
                ct_1q = (a0 + a1 * J + a2 * J * J) / den
                cq_1q = (b0 + b1 * J + b2 * J * J) / den
                xi = 0.0 if J <= 0.65 * J_T0 else min(max((J - 0.65 * J_T0) / max(0.31 * J_T0, 1e-6), 0.0), 1.0)
                wb = (xi ** 3) * (10.0 + xi * (-15.0 + 6.0 * xi))
                ct = (1.0 - wb) * ct_1q + wb * ct_4q
                cq = (1.0 - wb) * cq_1q + wb * cq_4q
            else:
                ct, cq = ct_4q, cq_4q
        return 0.5 * self.RHO * V_R2 * A0 * ct, 0.5 * self.RHO * V_R2 * A0 * self.D_prop * cq

    def restoring_forces(self, eta: np.ndarray) -> np.ndarray:
        g_vec = self.G_lin @ eta
        phi_c = float(np.clip(eta[3], -1.05, 1.05))
        gz = self.gz_poly[0] * phi_c + self.gz_poly[1] * (phi_c ** 3) + self.gz_poly[2] * (phi_c ** 5)
        g_vec[3] = self.MASS * self.G_ACC * gz
        return g_vec

    def actuator_forces(self, nu_r: np.ndarray, n_rps: float, delta_rad: float, pitch_norm: float = 1.0) -> np.ndarray:
        u, v, _w, _p, _q, r = nu_r
        T_one, _ = self.wageningen_4quadrant(float(u), float(n_rps), pitch_norm=pitch_norm)
        t_eff = self.t_ded if T_one >= 0.0 else 0.35 * self.t_ded
        X_p = self.n_prop * (1.0 - t_eff) * T_one
        M_p = self.z_p * X_p
        Y_walk = (-0.095 * abs(T_one)) if (self.n_prop == 1 and T_one < 0.0) else 0.0
        N_walk = self.x_p * Y_walk

        vr_in = max(float(u), 0.0) * (1.0 - self.w_R)
        if T_one > 0.0:
            A0_p = 0.25 * math.pi * (self.D_prop ** 2)
            vj = math.sqrt(vr_in ** 2 + (2.0 * T_one) / max(self.RHO * A0_p, 1e-9)) - vr_in
            vs = vr_in + 2.0 * self.kappa_slip * vj * 0.82
            eta_r = float(np.clip(self.D_prop / max(math.sqrt(max(self.A_rudder, 1e-6) * 1.80), 1e-6), 0.55, 0.92))
            q_inst = 0.5 * self.RHO * (eta_r * (vs ** 2) + (1.0 - eta_r) * (vr_in ** 2))
            v_eff_r = max(vs, 0.15 * self.U_ref)
        else:
            q_inst = 0.22 * 0.5 * self.RHO * (vr_in ** 2)
            v_eff_r = max(abs(float(u)), 0.15 * self.U_ref)
        beta_R = delta_rad - self.gamma_R * math.atan2(-v - self.x_R * r, v_eff_r)
        ab = abs(beta_R)
        st_f = 1.0 - 0.14 * min(ab / max(self.delta_stall_rad, 0.1), 1.3) ** 3 if ab <= self.delta_stall_rad else 0.86 * (self.delta_stall_rad / ab)
        uf = float(np.clip(q_inst / self.q_rud_ref, 0.0, 2.5))
        return np.array([
            X_p + self.X_dd * (beta_R ** 2) * uf,
            Y_walk + self.Y_delta * beta_R * st_f * uf,
            0.0,
            self.K_delta * beta_R * st_f * uf,
            M_p,
            N_walk + self.N_delta * beta_R * st_f * uf,
        ], dtype=float)

    def derivatives(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        n_rps: Optional[float] = None,
        delta_rad: float = 0.0,
        tau_ext: Optional[np.ndarray] = None,
        v_c_ned: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute (eta_dot, nu_dot) for state vectors eta [6] and nu [6] with optional irrotational ocean current v_c_ned [3]."""
        n_use = self.n0_rps if n_rps is None else float(n_rps)
        d_use = float(np.clip(delta_rad, -self.delta_max_rad, self.delta_max_rad))

        if v_c_ned is not None:
            phi, theta, psi = float(eta[3]), float(eta[4]), float(eta[5])
            cp, sp = math.cos(phi), math.sin(phi)
            ct, st = math.cos(theta), math.sin(theta)
            cs, ss = math.cos(psi), math.sin(psi)
            R_nb = np.array([
                [cs * ct, -ss * cp + cs * st * sp, ss * sp + cs * cp * st],
                [ss * ct, cs * cp + sp * st * ss, -cs * sp + st * ss * cp],
                [-st, ct * sp, ct * cp],
            ], dtype=float)
            vc_b = R_nb.T @ np.asarray(v_c_ned, dtype=float).ravel()[:3]
            nu_c = np.array([vc_b[0], vc_b[1], vc_b[2], 0.0, 0.0, 0.0], dtype=float)
            nu_r = nu - nu_c
            nu_c_dot = np.zeros(6, dtype=float)
            nu_c_dot[:3] = -(skew3(nu[3:6]) @ vc_b)
        else:
            nu_r = nu
            nu_c_dot = np.zeros(6, dtype=float)

        c_vec = m2c(self.M_RB, nu) @ nu + m2c(self.M_A, nu_r) @ nu_r
        dl_vec = self.D_L @ nu_r
        ur = float(nu_r[0])
        dl_vec[0] = (-self.X_u) * ur + (-self.X_uu) * abs(ur) * ur + (-self.X_uuu) * (ur ** 3)

        # 41-station Hoerner cross-flow drag + passive roll moment (-z_cf * Y_cf) + nonlinear roll damping
        d_nl = np.zeros(6, dtype=float)
        if len(self.xs_strip) > 0:
            v_loc = nu_r[1] + self.xs_strip * nu_r[5] - self.z_cf_arm * nu_r[3]
            av_v = np.abs(v_loc) * v_loc
            Y_cf = -float(np.dot(self.w_strip, av_v))
            N_cf = -float(np.dot(self.xw_strip, av_v))
            c_xi = 0.045 * self.RHO * self.L_WL * self.DRAFT
            d_nl[0] = c_xi * ur * ((nu_r[1] ** 2 + (0.25 * self.L_WL * nu_r[5]) ** 2) / math.sqrt(ur * ur + nu_r[1] ** 2 + 1e-6))
            d_nl[1] = -Y_cf
            d_nl[3] = -(-self.z_cf_arm * Y_cf + self.K_pp * abs(nu_r[3]) * nu_r[3])
            d_nl[5] = -N_cf

        g_vec = self.restoring_forces(eta)
        tau = self.actuator_forces(nu_r, n_use, d_use)
        if tau_ext is not None:
            tau = tau + np.asarray(tau_ext, dtype=float).ravel()[:6]

        nu_dot = self.M_inv @ (tau + self.M_A @ nu_c_dot - c_vec - dl_vec - d_nl - g_vec)
        eta_dot = euler_kinematics_6dof(eta, nu)
        return eta_dot, nu_dot

    def step_rk4(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        delta_actual: float,
        delta_cmd_rad: float,
        dt: float,
        n_rps: Optional[float] = None,
        tau_ext: Optional[np.ndarray] = None,
        v_c_ned: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Advance (eta, nu, delta_actual) by one 4th-order Runge-Kutta step with SOLAS steering-rate limiting."""
        tau_s = max(0.035 * (self.L_WL / max(self.U0, 0.05)), 0.02)
        d_target = float(np.clip(delta_cmd_rad, -self.delta_max_rad, self.delta_max_rad))
        d_dot = float(np.clip((d_target - delta_actual) / tau_s, -self.delta_rate_max_rad_s, self.delta_rate_max_rad_s))
        d_mid = float(np.clip(delta_actual + 0.5 * dt * d_dot, -self.delta_max_rad, self.delta_max_rad))
        d_next = float(np.clip(delta_actual + dt * d_dot, -self.delta_max_rad, self.delta_max_rad))

        ke1, kn1 = self.derivatives(eta, nu, n_rps, delta_actual, tau_ext, v_c_ned)
        ke2, kn2 = self.derivatives(eta + 0.5 * dt * ke1, nu + 0.5 * dt * kn1, n_rps, d_mid, tau_ext, v_c_ned)
        ke3, kn3 = self.derivatives(eta + 0.5 * dt * ke2, nu + 0.5 * dt * kn2, n_rps, d_mid, tau_ext, v_c_ned)
        ke4, kn4 = self.derivatives(eta + dt * ke3, nu + dt * kn3, n_rps, d_next, tau_ext, v_c_ned)

        eta_next = eta + (dt / 6.0) * (ke1 + 2.0 * ke2 + 2.0 * ke3 + ke4)
        nu_next = nu + (dt / 6.0) * (kn1 + 2.0 * kn2 + 2.0 * kn3 + kn4)
        return eta_next, nu_next, d_next

    def simulate_turning_circle(
        self,
        delta_deg: float = 35.0,
        t_end: Optional[float] = None,
        v_c_ned: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Run a 6-DOF turning-circle simulation (with optional NED ocean current v_c_ned) and return time-history arrays."""
        t_char = self.L_WL / max(self.U0, 0.05)
        dt = float(np.clip(0.035 * t_char, 0.01, 0.40))
        t_total = float(t_end) if t_end is not None else (35.0 * t_char)
        n_steps = int(max(t_total / dt, 100))

        eta = np.zeros(6, dtype=float)
        vc0 = np.asarray(v_c_ned, dtype=float).ravel()[:3] if v_c_ned is not None else np.zeros(3, dtype=float)
        nu = np.array([self.U0 + vc0[0], vc0[1], vc0[2], 0.0, 0.0, 0.0], dtype=float)
        delta = 0.0
        d_cmd = math.radians(delta_deg)

        t_arr = np.zeros(n_steps + 1)
        eta_arr = np.zeros((n_steps + 1, 6))
        nu_arr = np.zeros((n_steps + 1, 6))
        delta_arr = np.zeros(n_steps + 1)
        nu_arr[0] = nu

        for k in range(1, n_steps + 1):
            eta, nu, delta = self.step_rk4(eta, nu, delta, d_cmd, dt, v_c_ned=v_c_ned)
            t_arr[k] = k * dt
            eta_arr[k] = eta
            nu_arr[k] = nu
            delta_arr[k] = delta
        return {{"t": t_arr, "eta": eta_arr, "nu": nu_arr, "delta_rad": delta_arr}}

    def simulate_crash_stop(self, astern_rpm_ratio: float = 0.72) -> Dict[str, np.ndarray]:
        """Run a 6-DOF Full-Astern Crash-Stop (4-quadrant shaft reversal) until u <= 0."""
        t_char = self.L_WL / max(self.U0, 0.05)
        dt = float(np.clip(0.03 * t_char, 0.01, 0.35))
        max_steps = int(max(45.0 * t_char / dt, 300))
        eta = np.zeros(6, dtype=float)
        nu = np.array([self.U0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        delta, n_cur = 0.0, self.n0_rps
        n_target = -abs(astern_rpm_ratio) * self.n0_rps
        ramp = (1.0 + abs(astern_rpm_ratio)) * self.n0_rps / max(1.1 * t_char, 0.1)

        t_hist, eta_hist, nu_hist, n_hist = [0.0], [eta.copy()], [nu.copy()], [n_cur]
        track_reach = 0.0
        for k in range(1, max_steps + 1):
            if k * dt >= 0.14 * t_char:
                n_cur = max(n_target, n_cur - ramp * dt)
            prev_xy = eta[:2].copy()
            eta, nu, delta = self.step_rk4(eta, nu, delta, 0.0, dt, n_rps=n_cur)
            track_reach += float(np.hypot(eta[0] - prev_xy[0], eta[1] - prev_xy[1]))
            t_hist.append(k * dt)
            eta_hist.append(eta.copy())
            nu_hist.append(nu.copy())
            n_hist.append(n_cur)
            if nu[0] <= 0.0:
                break
        return {{
            "t": np.array(t_hist),
            "eta": np.vstack(eta_hist),
            "nu": np.vstack(nu_hist),
            "n_rps": np.array(n_hist),
            "track_reach_over_L": track_reach / self.L_WL,
        }}

    def simulate_waypoint_mission(self, waypoints_over_L: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """Run a closed-loop Fossen ILOS + Pole-Placement PID waypoint-following mission."""
        wps = (
            np.asarray(waypoints_over_L, dtype=float) * self.L_WL
            if waypoints_over_L is not None
            else np.array([[0.0, 0.0], [6.0, 0.0], [13.0, 3.0], [20.0, 3.0]], dtype=float) * self.L_WL
        )
        t_char = self.L_WL / max(self.U_ref, 0.05)
        dt = float(np.clip(0.04 * t_char, 0.01, 0.40))
        K_n = max(abs(self.K_nomoto), 0.12 / t_char)
        T_n = float(np.clip(abs(self.T_nomoto), 0.35 * t_char, 5.5 * t_char))
        wn = 1.45 / t_char
        Kp = float(np.clip((T_n * wn * wn) / K_n, 0.85, 4.2))
        Kd = float(np.clip((2.0 * 0.92 * wn * T_n - 1.0) / K_n, 0.35 * t_char, 3.6 * t_char))
        look = 2.6 * self.L_WL
        kap = 0.12
        eta = np.array([wps[0, 0], wps[0, 1], 0.0, 0.0, 0.0, math.atan2(wps[1, 1] - wps[0, 1], wps[1, 0] - wps[0, 0])], dtype=float)
        nu = np.array([max(self.U0, 0.55 * self.U_ref), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        delta, y_int, seg = 0.0, 0.0, 0
        t_h, eta_h, ye_h = [0.0], [eta.copy()], [0.0]
        max_steps = int(max(55.0 * t_char / dt, 400))
        for k in range(1, max_steps + 1):
            p0, p1 = wps[seg], wps[seg + 1]
            L_s = max(float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])), 1e-6)
            pi_p = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            s_a = (eta[0] - p0[0]) * math.cos(pi_p) + (eta[1] - p0[1]) * math.sin(pi_p)
            y_e = -(eta[0] - p0[0]) * math.sin(pi_p) + (eta[1] - p0[1]) * math.cos(pi_p)
            if seg < len(wps) - 2 and (L_s - s_a) <= 1.65 * self.L_WL:
                seg += 1
                continue
            if seg == len(wps) - 2 and (L_s - s_a) <= 0.4 * self.L_WL:
                break
            y_int += dt * (look * y_e) / (look * look + (y_e + kap * y_int) ** 2)
            psi_d = pi_p - math.atan((y_e + kap * y_int) / look)
            psi_err = math.atan2(math.sin(psi_d - eta[5]), math.cos(psi_d - eta[5]))
            d_cmd = Kp * psi_err - Kd * nu[5]
            eta, nu, delta = self.step_rk4(eta, nu, delta, d_cmd, dt)
            t_h.append(k * dt)
            eta_h.append(eta.copy())
            ye_h.append(y_e)
        return {{"t": np.array(t_h), "eta": np.vstack(eta_h), "cross_track_m": np.array(ye_h), "waypoints_m": wps}}


if __name__ == "__main__":
    vessel = FossenVessel6DOF()
    res = vessel.simulate_turning_circle(delta_deg=35.0)
    cs = vessel.simulate_crash_stop()
    ap = vessel.simulate_waypoint_mission()
    x_over_L = res["eta"][:, 0] / vessel.L_WL
    y_over_L = res["eta"][:, 1] / vessel.L_WL
    psi_deg = np.degrees(res["eta"][:, 5])
    phi_deg = np.degrees(res["eta"][:, 3])
    idx_180 = int(np.argmax(psi_deg >= 180.0)) if np.any(psi_deg >= 180.0) else -1
    td_L = abs(float(y_over_L[idx_180])) if idx_180 > 0 else float(np.max(y_over_L) - np.min(y_over_L))
    cte_rms_L = float(np.sqrt(np.mean((ap["cross_track_m"] / vessel.L_WL) ** 2)))
    print(f"[Fossen 6-DOF Python Simulator] Vessel={{vessel.VESSEL_NAME}} | L_WL={{vessel.L_WL:.3f}} m | U0={{vessel.U0:.3f}} m/s")
    print(f"  35-deg Turning Circle -> Max Heading={{psi_deg.max():.1f}} deg | Tactical Diameter={{td_L:.3f}} L | Peak Heel={{np.max(np.abs(phi_deg)):.2f}} deg")
    print(f"  Full-Astern Crash-Stop -> Track Reach={{cs['track_reach_over_L']:.2f}} L | Stop Time={{cs['t'][-1]:.1f}} s")
    print(f"  ILOS + PID Autopilot   -> Cross-Track RMS={{cte_rms_L:.3f}} L over {{len(ap['waypoints_m'])}} waypoints")
'''
    p.write_text(code, encoding="utf-8")
    return p


def export_fossen_json(fossen_data: Dict[str, Any], out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(fossen_data, indent=2, default=float), encoding="utf-8")
    return p


def export_fossen_yaml(fossen_data: Dict[str, Any], out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(_to_builtin(fossen_data), sort_keys=False), encoding="utf-8")
    return p


def export_fossen_npz(fossen_data: Dict[str, Any], out_path: str | Path) -> Path:
    """Export compressed NumPy ``.npz`` matrices, stations, and STF 6-DOF seakeeping RAO/polar arrays."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    m6 = fossen_data["matrices_6dof"]
    m4 = fossen_data["matrices_4dof"]
    m3 = fossen_data["matrices_3dof"]
    st = fossen_data.get("stations") or []
    sk = fossen_data.get("seakeeping") or {}
    rc = sk.get("rao_curves") or {}
    pl = sk.get("polar_360") or {}
    np.savez_compressed(
        str(p),
        T_cfd_to_fossen=T_CFD_TO_FOSSEN,
        M_RB_6x6=np.asarray(m6["M_RB"], dtype=float),
        M_A_zero_6x6=np.asarray(m6["M_A_zero_freq"], dtype=float),
        M_A_wave_6x6=np.asarray(m6["M_A_wave_freq"], dtype=float),
        D_L_6x6=np.asarray(m6["D_L"], dtype=float),
        G_6x6=np.asarray(m6["G"], dtype=float),
        M_RB_4x4=np.asarray(m4["M_RB"], dtype=float),
        M_A_4x4=np.asarray(m4["M_A"], dtype=float),
        D_L_4x4=np.asarray(m4["D_L"], dtype=float),
        G_4x4=np.asarray(m4["G"], dtype=float),
        M_RB_3x3=np.asarray(m3["M_RB"], dtype=float),
        M_A_3x3=np.asarray(m3["M_A"], dtype=float),
        D_L_3x3=np.asarray(m3["D_L"], dtype=float),
        stations_x_b_m=np.array([s["x_b_m"] for s in st], dtype=float),
        stations_B_m=np.array([s["B_m"] for s in st], dtype=float),
        stations_T_m=np.array([s["T_m"] for s in st], dtype=float),
        stations_A_m2=np.array([s["A_m2"] for s in st], dtype=float),
        stations_cd_2d=np.array([s["cd_2d"] for s in st], dtype=float),
        seakeeping_omega_rad_s=np.asarray(rc.get("omega_rad_s") or [], dtype=float),
        seakeeping_lam_over_L=np.asarray(rc.get("lam_over_L") or [], dtype=float),
        seakeeping_heave_rao=np.asarray(rc.get("heave_m_per_m") or [], dtype=float),
        seakeeping_roll_rao_deg=np.asarray(rc.get("roll_deg_per_m") or [], dtype=float),
        seakeeping_pitch_rao_deg=np.asarray(rc.get("pitch_deg_per_m") or [], dtype=float),
        polar_headings_deg=np.asarray(pl.get("headings_deg") or [], dtype=float),
        polar_limiting_Hs_m=np.asarray(pl.get("limiting_Hs_m") or [], dtype=float),
    )
    return p


def export_fossen_matlab_mss(fossen_data: Dict[str, Any], out_path: str | Path) -> Path:
    """Export a self-contained MATLAB / Fossen Marine Systems Simulator (MSS) compatible 6-DOF vessel function (``.m``):
    ``[xdot, forces] = <vessel>_fossen_mss(x, ui)`` where ``x = [u v w p q r xn yn zn phi theta psi delta]'`` (13x1)
    and ``ui = [delta_cmd_rad, n_rps]'`` (2x1).
    """
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fn_name = st_mod.safe_name(p.stem, 48).replace("-", "_")
    if not fn_name or fn_name[0].isdigit():
        fn_name = f"adriti_{fn_name}"
    meta = fossen_data["metadata"]
    m6 = fossen_data["matrices_6dof"]
    nl = fossen_data["nonlinear"]
    act = fossen_data["actuators"]
    st = fossen_data.get("stations") or []

    def _mat_m(arr: Sequence[Sequence[float]]) -> str:
        return "[\n" + ";\n".join("    " + " ".join(f"{float(v):.8g}" for v in row) for row in arr) + "\n]"

    xs_m = " ".join(f"{float(s['x_b_m']):.6g}" for s in st)
    tcd_m = " ".join(f"{float(s['T_m'] * s['cd_2d'] * nl['crossflow_scale']):.6g}" for s in st)

    m_code = f"""function [xdot, forces] = {fn_name}(x, ui)
% {fn_name.upper()} - 6-DOF Vectorial Fossen Marine Craft Model (MSS Compatible)
% Vessel : {fossen_data.get("vessel_name", "adriti_vessel")} ({fossen_data.get("regime_label", "")})
% Frame  : Fossen SNAME / NED (+x_b fwd bow, +y_b stbd, +z_b down about midship WL CO)
%
% Inputs:
%   x  = [u v w p q r xn yn zn phi theta psi delta]' (13x1 state vector)
%   ui = [delta_cmd_rad, n_rps, uc_ned, vc_ned]'     (2x1 or 4x1 input; default [0, {act['n0_rps']:.5g}, 0, 0])

if nargin < 2 || isempty(ui), ui = [0; {act['n0_rps']:.6g}]; end
nu = x(1:6);
eta = x(7:12);
delta = x(13);
delta_cmd = ui(1);
n_rps = ui(2);
if numel(ui) >= 4
    vc_ned = [ui(3); ui(4); 0];
else
    vc_ned = [0; 0; 0];
end

L_WL = {meta['L_wl_m']}; RHO = {meta['rho_kg_m3']}; G_ACC = {meta['g_m_s2']};
MASS = {meta['mass_kg']}; DRAFT = {meta['T_m']}; U0 = {meta['U0_ms']};

M_RB = {_mat_m(m6['M_RB'])};
M_A  = {_mat_m(m6['M_A_zero_freq'])};
D_L  = {_mat_m(m6['D_L'])};
G_lin = {_mat_m(m6['G'])};

% Irrotational ocean current kinematics (Fossen 2011 Ch. 8): nu_r = nu - nu_c, nu_c_dot = [-S(omega)*vc_b; 0]
[R_nb, ~] = local_rot6(eta);
vc_b = R_nb' * vc_ned;
nu_c = [vc_b; 0; 0; 0];
nu_r = nu - nu_c;
om = nu(4:6);
nu_c_dot = [-cross(om, vc_b); 0; 0; 0];

% Skew-symmetric Coriolis C_RB(nu) & C_A(nu_r) (Fossen Theorem 3.2)
C_RB = local_m2c(M_RB, nu);
C_A  = local_m2c(M_A, nu_r);

% Linear + nonlinear surge & Hoerner 41-station cross-flow damping on relative water velocity nu_r
dl_vec = D_L * nu_r;
u = nu_r(1);
dl_vec(1) = ({-nl['surge']['X_u']:.8g})*u + ({-nl['surge']['X_uu']:.8g})*abs(u)*u + ({-nl['surge']['X_uuu']:.8g})*(u^3);

xs = [{xs_m}]';
t_cd = [{tcd_m}]';
dx = zeros(size(xs));
dx(2:end-1) = 0.5 * (xs(3:end) - xs(1:end-2));
dx(1) = 0.5 * (xs(2) - xs(1)); dx(end) = 0.5 * (xs(end) - xs(end-1));
w_strip = 0.5 * RHO * (t_cd .* dx);
z_cf = 0.42 * DRAFT;
v_loc = nu_r(2) + xs * nu_r(6) - z_cf * nu_r(4);
av_v = abs(v_loc) .* v_loc;
Y_cf = -sum(w_strip .* av_v);
N_cf = -sum((xs .* w_strip) .* av_v);
K_cf = -z_cf * Y_cf + ({nl['roll_quad_K_pp']:.8g}) * abs(nu_r(4)) * nu_r(4);
x_cf_diss = 0.045 * RHO * L_WL * DRAFT * u * ((nu_r(2)^2 + (0.25*L_WL*nu_r(6))^2) / sqrt(u^2 + nu_r(2)^2 + 1e-6));
d_nl = [x_cf_diss; -Y_cf; 0; -K_cf; 0; -N_cf];

% Restoring g(eta) with 5th-order large-angle GZ(phi)
g_vec = G_lin * eta;
phi_c = max(min(eta(4), 1.05), -1.05);
gz = {nl['gz_poly_rad'][0]:.6g}*phi_c + ({nl['gz_poly_rad'][1]:.6g})*phi_c^3 + ({nl['gz_poly_rad'][2]:.6g})*phi_c^5;
g_vec(4) = MASS * G_ACC * gz;

% Nonsingular C^2 4-Quadrant Propulsor (Wageningen beta_p) + MMG Slipstream Rudder allocation
D_p = {act['D_m']}; n_prop = {act['n_propellers']}; t_ded = {act['t_deduction']}; w_wake = {act['w_wake']};
u_sc = max(0.06 * abs(n_rps) * D_p, 0.05);
w_eff = w_wake * (0.06 + 0.47 * (1 + tanh(max(min(u / u_sc, 25), -25))));
V_A = u * (1 - w_eff);
v_rot = 0.7 * pi * n_rps * D_p;
V_R2 = V_A^2 + v_rot^2;
beta_p = atan2(V_A, v_rot + eps);
a0 = {act['KT_poly'][0]:.6g}; a1 = {act['KT_poly'][1]:.6g}; a2 = {act['KT_poly'][2]:.6g};
J_T0 = min(max(-a0 / min(a1, -0.15), 0.60), 1.48);
ct0 = max(a0, 0.14) / (0.49 * pi^3 / 8);
bt0 = atan2(J_T0, 0.7 * pi);
B1_t = -(0.06 + 0.88*cos(bt0) + 0.06*cos(2*bt0) - 0.18*sin(2*bt0) + 1.05*sin(3*bt0)) / max(sin(bt0) + sin(3*bt0), 0.35);
ct_4q = ct0 * (0.06 + 0.88*cos(beta_p) + 0.06*cos(2*beta_p) + B1_t*sin(beta_p) - 0.18*sin(2*beta_p) + (B1_t + 1.05)*sin(3*beta_p));
if n_rps > 1e-6 && V_A >= 0 && (V_A / (n_rps * D_p)) < 0.96 * J_T0
    J = V_A / (n_rps * D_p);
    ct_1q = (a0 + a1*J + a2*J^2) / ((pi/8) * (J^2 + 0.49*pi^2));
    xi = min(max((J - 0.65*J_T0) / max(0.31*J_T0, 1e-6), 0), 1);
    wb = (xi^3) * (10 + xi*(-15 + 6*xi));
    ct = (1 - wb)*ct_1q + wb*ct_4q;
else
    ct = ct_4q;
end
T_one = 0.5 * RHO * V_R2 * (0.25 * pi * D_p^2) * ct;
t_eff = t_ded * (T_one >= 0) + 0.35 * t_ded * (T_one < 0);
X_p = n_prop * (1 - t_eff) * T_one;
Y_walk = -0.095 * abs(T_one) * (n_prop == 1 && T_one < 0);
N_walk = ({act['x_p_m']:.6g}) * Y_walk;

delta_max = deg2rad({act['delta_max_deg']});
delta_stall = deg2rad({act['delta_stall_deg']});
delta_rate_max = deg2rad({act['delta_rate_max_deg_s']});
d_use = max(min(delta, delta_max), -delta_max);
U_ref = max(U0, 0.45 * sqrt(max(G_ACC * DRAFT, 0.05)));
vr_in = max(u, 0) * (1 - {act.get('w_R', act['w_wake']):.5g});
if T_one > 0
    A0_p = 0.25 * pi * D_p^2;
    vj = sqrt(vr_in^2 + (2 * T_one) / max(RHO * A0_p, 1e-9)) - vr_in;
    vs = vr_in + 2 * ({act.get('kappa_slip', 0.55):.4g}) * vj * 0.82;
    eta_r = min(max(D_p / max(sqrt({max(float(act.get('A_rudder_m2') or 1e-4), 1e-4):.6g} * 1.80), 1e-6), 0.55), 0.92);
    q_inst = 0.5 * RHO * (eta_r * vs^2 + (1 - eta_r) * vr_in^2);
    v_eff_r = max(vs, 0.15 * U_ref);
else
    q_inst = 0.22 * 0.5 * RHO * vr_in^2;
    v_eff_r = max(abs(u), 0.15 * U_ref);
end
beta_R = d_use - ({act.get('gamma_R', 0.42):.4g}) * atan2(-nu_r(2) - ({act['x_R_m']})*nu_r(6), v_eff_r);
ab = abs(beta_R);
if ab <= delta_stall
    st_f = 1 - 0.14 * (ab / max(delta_stall, 0.1))^3;
else
    st_f = 0.86 * (delta_stall / ab);
end
uf = min(max(q_inst / {max(float(act.get('q_rud_ref_Pa') or 1.0), 1.0):.8g}, 0), 2.5);
tau = [
    X_p + ({act['X_deltadelta_N_rad2']:.8g}) * (beta_R^2) * uf;
    Y_walk + ({act['Y_delta_N_rad']:.8g}) * beta_R * st_f * uf;
    0;
    ({act['K_delta_Nm_rad']:.8g}) * beta_R * st_f * uf;
    ({act['z_p_m']:.6g}) * X_p;
    N_walk + ({act['N_delta_Nm_rad']:.8g}) * beta_R * st_f * uf
];

nu_dot = (M_RB + M_A) \\ (tau + M_A*nu_c_dot - C_RB*nu - C_A*nu_r - dl_vec - d_nl - g_vec);
eta_dot = local_euler6(eta, nu);
tau_s = max(0.035 * (L_WL / max(U0, 0.05)), 0.02);
d_target = max(min(delta_cmd, delta_max), -delta_max);
delta_dot = max(min((d_target - delta) / tau_s, delta_rate_max), -delta_rate_max);

xdot = [nu_dot; eta_dot; delta_dot];
forces = struct('tau', tau, 'damping', dl_vec + d_nl, 'restoring', g_vec, 'X_prop', X_p, 'nu_r', nu_r);
end

function C = local_m2c(M, nu)
Ms = 0.5 * (M + M');
a1 = Ms(1:3,1:3)*nu(1:3) + Ms(1:3,4:6)*nu(4:6);
a2 = Ms(4:6,1:3)*nu(1:3) + Ms(4:6,4:6)*nu(4:6);
S1 = [0 -a1(3) a1(2); a1(3) 0 -a1(1); -a1(2) a1(1) 0];
S2 = [0 -a2(3) a2(2); a2(3) 0 -a2(1); -a2(2) a2(1) 0];
C = [zeros(3,3) -S1; -S1 -S2];
end

function [R, T] = local_rot6(eta)
phi = eta(4); th = eta(5); psi = eta(6);
cp = cos(phi); sp = sin(phi); ct = cos(th); st = sin(th);
if abs(ct) < 1e-4, ct = sign(ct + eps)*1e-4; end
cs = cos(psi); ss = sin(psi);
R = [cs*ct, -ss*cp+cs*st*sp, ss*sp+cs*cp*st; ss*ct, cs*cp+sp*st*ss, -cs*sp+st*ss*cp; -st, ct*sp, ct*cp];
T = [1, sp*st/ct, cp*st/ct; 0, cp, -sp; 0, sp/ct, cp/ct];
end

function edot = local_euler6(eta, nu)
[R, T] = local_rot6(eta);
edot = [R*nu(1:3); T*nu(4:6)];
end
"""
    p.write_text(m_code, encoding="utf-8")
    return p


def export_fossen_bundle(fossen_data: Dict[str, Any], out_dir: str | Path) -> Dict[str, str]:
    """Write all digital-twin deliverables (Python .py simulator, MATLAB MSS .m, .json, .yaml, .npz) into ``out_dir``."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    stem = st_mod.safe_name(str(fossen_data.get("vessel_name") or "adriti_vessel"), 28).replace("-", "_")
    if not stem or stem[0].isdigit():
        stem = f"vessel_{stem}"
    py_p = export_fossen_python_sim(fossen_data, d / f"{stem}_fossen_6dof.py")
    m_p = export_fossen_matlab_mss(fossen_data, d / f"{stem}_fossen_mss.m")
    js_p = export_fossen_json(fossen_data, d / f"{stem}_fossen_params.json")
    ym_p = export_fossen_yaml(fossen_data, d / f"{stem}_fossen_params.yaml")
    np_p = export_fossen_npz(fossen_data, d / f"{stem}_fossen_matrices.npz")
    return {
        "python_sim": str(py_p),
        "matlab_mss": str(m_p),
        "json": str(js_p),
        "yaml": str(ym_p),
        "npz": str(np_p),
        "directory": str(d),
    }
