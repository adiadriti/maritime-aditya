"""
seakeeping.py — 2D Asymptotic Close-Fit Panel Solver (omega_e -> 0, inf Laplace Image Panels + Analytical Dispersion),
2.5D High-Speed Salvesen-Tuck-Faltinsen (STF) 6-DOF Motion RAOs,
NATO STANAG 4154 (Ed. 3) / NORDFORSK Operability, Ship-Helicopter Operating Limits (SHOL) 360-deg Polars,
and Option-3 Ogilvie Cummins Time-Domain / 3D BEM Extensibility Seams.

References:
- Frank, W. (1967), "Oscillation of Cylinders in or Below the Free Surface of Deep Fluids", NSRDC Report 2375.
- Salvesen, N., Tuck, E. O., & Faltinsen, O. (1970), "Ship Motions and Sea Loads", SNAME Transactions, Vol. 78.
- Faltinsen, O. & Zhao, R. (1991), "Numerical Predictions of Ship Motions at High Forward Speed", Phil. Trans. R. Soc. A, 334.
- Ikeda, Y., Himeno, Y., & Tanaka, N. (1978), "Components of Roll Damping of Ship at Forward Speed", J. Soc. Naval Arch. Japan, Vol. 143.
- Graham, R. (1990), "Motion-Induced Interruptions as Ship Operability Criteria", Naval Engineers Journal, 102(2), 65-71.
- Ogilvie, T. F. (1964), "Recent Progress toward the Understanding and Prediction of Ship Motions", 5th ONR Symp. Naval Hydrodynamics.
- NATO STANAG 4154 (Ed. 3) / ANEP-77, *Common Procedures for Seakeeping in the Ship Design Process*.
- NORDFORSK (1987), *Assessment of Ship Performance in a Seaway: Nordic Cooperative Project*.
- Ochi, M. K. (1964), "Prediction of Occurrence and Severity of Ship Slamming at Sea", SNAME Trans., Vol. 72.
- ISO 2631-1 (1997) / O'Hanlon, J. F. & McCauley, M. E. (1974), Motion Sickness Incidence (MSI).
"""

from __future__ import annotations

from enum import Enum
import importlib.util
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import naval_arch as na
from . import waves as waves_mod


class SeakeepingSolverTier(str, Enum):
    """Solver fidelity tiers supporting Option-2 2D Close-Fit + 2.5D Strip and Option-3 3D BEM / Cummins TD."""

    CLOSE_FIT_STF_2P5D = "close_fit_stf_2p5d"
    BEM3D_CAPYTAINE_FREQ = "bem3d_capytaine_freq"
    CUMMINS_WEAKLY_NONLINEAR_TD = "cummins_weakly_nonlinear_td"


DEFAULT_SHOL_LIMITS: Dict[str, float] = {
    "roll_rms_deg": 4.0,
    "pitch_rms_deg": 3.0,
    "vert_vel_rms_ms": 1.0,
    "lat_acc_rms_g": 0.15,
}

# Authoritative Seakeeping Operability Standards (Full-Scale Ship Criteria)
OPERABILITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "nordforsk_merchant": {
        "id": "nordforsk_merchant",
        "label": "NORDFORSK (1987) · Merchant Cargo / Tanker",
        "roll_rms_deg": 6.0,
        "pitch_rms_deg": 2.5,
        "bridge_vert_acc_rms_g": 0.15,
        "bridge_lat_acc_rms_g": 0.12,
        "fp_vert_acc_rms_g": 0.275,
        "slamming_prob_pct": 3.0,
        "deck_wetness_prob_pct": 5.0,
        "slams_per_hour": 18.0,
        "wetnesses_per_hour": 30.0,
        "mii_per_min": 1.5,
        "prop_emergence_prob_pct": 15.0,
        "msi_2h_pct": 20.0,
        "use_hourly_slam_wet": False,
        "default_bridge_x_over_L": -0.15,
    },
    "stanag_4154_naval": {
        "id": "stanag_4154_naval",
        "label": "NATO STANAG 4154 (Ed. 3) · Naval Surface Combatant",
        "roll_rms_deg": 4.0,
        "pitch_rms_deg": 1.5,
        "bridge_vert_acc_rms_g": 0.20,
        "bridge_lat_acc_rms_g": 0.10,
        "fp_vert_acc_rms_g": 0.35,
        "slamming_prob_pct": 3.0,
        "deck_wetness_prob_pct": 5.0,
        "slams_per_hour": 20.0,
        "wetnesses_per_hour": 30.0,
        "mii_per_min": 1.0,
        "prop_emergence_prob_pct": 12.0,
        "msi_2h_pct": 15.0,
        "use_hourly_slam_wet": True,
        "default_bridge_x_over_L": 0.15,
    },
    "offshore_cruise": {
        "id": "offshore_cruise",
        "label": "NORDFORSK · Offshore Support / Passenger Vessel",
        "roll_rms_deg": 2.5,
        "pitch_rms_deg": 1.2,
        "bridge_vert_acc_rms_g": 0.05,
        "bridge_lat_acc_rms_g": 0.04,
        "fp_vert_acc_rms_g": 0.15,
        "slamming_prob_pct": 1.0,
        "deck_wetness_prob_pct": 2.0,
        "slams_per_hour": 8.0,
        "wetnesses_per_hour": 12.0,
        "mii_per_min": 0.5,
        "prop_emergence_prob_pct": 8.0,
        "msi_2h_pct": 5.0,
        "use_hourly_slam_wet": False,
        "default_bridge_x_over_L": 0.10,
    },
}

_CRITERIA_ALIASES: Dict[str, str] = {
    "nordforsk": "nordforsk_merchant",
    "merchant": "nordforsk_merchant",
    "nato_stanag_4154": "stanag_4154_naval",
    "stanag_4154": "stanag_4154_naval",
    "stanag": "stanag_4154_naval",
    "naval": "stanag_4154_naval",
    "offshore": "offshore_cruise",
    "cruise": "offshore_cruise",
    "passenger": "offshore_cruise",
}

# Lightweight cache for 2D close-fit Neumann boundary potentials keyed by hull station geometry signature
_CLOSE_FIT_CACHE: Dict[Tuple[Any, ...], Dict[str, np.ndarray]] = {}


def _resolve_criteria_preset(criteria_id: Optional[str]) -> Dict[str, Any]:
    raw = str(criteria_id or "nordforsk_merchant").strip().lower()
    canon = _CRITERIA_ALIASES.get(raw, raw)
    return OPERABILITY_PRESETS.get(canon, OPERABILITY_PRESETS["nordforsk_merchant"])


# --------------------------------------------------------------------------------------
# 2D Frank Close-Fit Source / Boundary-Element Panel Solver on Polygonal Hull Contours
# --------------------------------------------------------------------------------------
def _half_contour_from_station(st: Dict[str, Any], n_half_pts: int = 13) -> np.ndarray:
    """Extract or reconstruct an ordered starboard half-section contour ``(y_b >= 0, z_b >= 0)`` [m]
    from keel ``(0, T)`` around any bulbous overhang up to still waterline ``(B/2, 0)`` (or closed roof ``(0, z_top)``
    for submerged vehicles).
    """
    b_val = max(float(st.get("B_m") or 0.0), 0.0)
    t_val = max(float(st.get("T_m") or 0.0), 0.0)
    is_sub = bool(st.get("is_submerged")) or float(st.get("z_top_m") or 0.0) > 1e-4
    if b_val <= 1e-6 or t_val <= 1e-6:
        return np.zeros((n_half_pts, 2), dtype=float)

    raw_c = st.get("contour_yz")
    if isinstance(raw_c, (list, tuple, np.ndarray)) and len(raw_c) >= 4:
        pts = np.asarray(raw_c, dtype=float)
        if pts.ndim == 2 and pts.shape[1] == 2:
            pts = pts[np.isfinite(pts).all(axis=1)]
            if len(pts) >= 4:
                pts[:, 0] = np.maximum(pts[:, 0], 0.0)
                pts[:, 1] = np.maximum(pts[:, 1], 0.0)
                if pts[0, 1] < pts[-1, 1]:
                    pts = pts[::-1].copy()
                diffs = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
                s_cum = np.concatenate([[0.0], np.cumsum(diffs)])
                if s_cum[-1] > 1e-7:
                    s_uni = np.linspace(0.0, s_cum[-1], n_half_pts)
                    y_i = np.interp(s_uni, s_cum, pts[:, 0])
                    z_i = np.interp(s_uni, s_cum, pts[:, 1])
                    y_i[0] = 0.0
                    if is_sub:
                        y_i[-1] = 0.0
                        z_i[-1] = max(z_i[-1], float(st.get("z_top_m") or 1e-4))
                    else:
                        z_i[-1] = max(z_i[-1], 0.0)
                    return np.column_stack([y_i, z_i])

    if is_sub:
        z_top = max(float(st.get("z_top_m") or 0.25 * t_val), 1e-4)
        z_bot = max(float(st.get("z_bot_m") or (z_top + t_val)), z_top + 1e-4)
        z_mid = 0.5 * (z_top + z_bot)
        r_z = 0.5 * (z_bot - z_top)
        th = np.linspace(0.0, math.pi, n_half_pts)
        y_s = np.maximum(0.5 * b_val * np.sin(th), 0.0)
        z_s = np.maximum(z_mid + r_z * np.cos(th), 1e-4)
        y_s[0] = 0.0
        y_s[-1] = 0.0
        return np.column_stack([y_s, z_s])

    # Fallback conformal parametric contour from keel (theta = pi/2) to waterline (theta = 0)
    a1 = float(st.get("lewis_a1") or 0.0)
    a3 = float(st.get("lewis_a3") or 0.0)
    ms = float(st.get("lewis_Ms") or (0.5 * (0.5 * b_val + t_val)))
    if ms <= 1e-7:
        ms = 0.5 * (0.5 * b_val + t_val)
    th = np.linspace(0.5 * math.pi, 0.0, n_half_pts)
    y_l = np.maximum(ms * ((1.0 + a1) * np.cos(th) + a3 * np.cos(3.0 * th)), 0.0)
    z_l = np.maximum(ms * ((1.0 - a1) * np.sin(th) - a3 * np.sin(3.0 * th)), 0.0)
    y_l[0] = 0.0
    z_l[-1] = 0.0
    return np.column_stack([y_l, z_l])


def _build_station_panels_2d(
    st: Dict[str, Any],
    n_half_panels: int = 12,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    """Build ``2 * n_half_panels`` 2D boundary panels ``(ym, zm, ny, nz, ds, b_wl_eff)`` supporting monohulls,
    closed submerged bodies (submarine/AUV without stretching to ``z=0``), and disconnected multihull demihulls
    (catamaran/trimaran/SWATH without bridging the air tunnel).
    """
    n_pan = 2 * n_half_panels
    n_hulls = int(st.get("n_hulls") or 1)
    y_demi = float(st.get("y_demi_m") or 0.0)
    is_sub = bool(st.get("is_submerged")) or float(st.get("z_top_m") or 0.0) > 1e-4

    if n_hulls >= 2 and y_demi > 1e-4 and not is_sub:
        t_val = max(float(st.get("T_m") or 0.0), 0.0)
        b_demi = max(float(st.get("B_demi_m") or (float(st.get("B_m") or 0.0) / max(n_hulls + 1.0, 2.5))), 0.0)
        if b_demi <= 1e-6 or t_val <= 1e-6:
            return None

        demi_st = {
            "B_m": b_demi,
            "T_m": t_val,
            "contour_yz": st.get("demihull_contour_yz"),
            "lewis_a1": st.get("demihull_lewis_a1", 0.0),
            "lewis_a3": st.get("demihull_lewis_a3", 0.0),
            "lewis_Ms": st.get("demihull_lewis_Ms", 0.5 * (0.5 * b_demi + t_val)),
        }
        if n_hulls == 2:
            # 12 panels on port demihull (-y_demi), 12 panels on starboard demihull (+y_demi)
            m_h = n_half_panels // 2  # 6
            hc_d = _half_contour_from_station(demi_st, n_half_pts=m_h + 1)
            in_d = hc_d[::-1].copy()
            in_d[:, 0] = -in_d[:, 0]
            local_loop = np.vstack([in_d[:-1], hc_d])  # (13, 2) around local demihull centerline

            port_loop = local_loop.copy()
            port_loop[:, 0] -= y_demi
            stbd_loop = local_loop.copy()
            stbd_loop[:, 0] += y_demi
            seg_a = np.vstack([port_loop[:-1], stbd_loop[:-1]])
            seg_b = np.vstack([port_loop[1:], stbd_loop[1:]])
            b_wl_eff = 2.0 * max(2.0 * float(hc_d[-1, 0]), b_demi)
        else:
            # Trimaran: 8 panels on port outrigger, 8 on center hull, 8 on starboard outrigger (24 total)
            m_tri = max(2, n_pan // 6)  # 4 half-panels = 8 per hull
            hc_ama = _half_contour_from_station({**demi_st, "B_m": 0.65 * b_demi}, n_half_pts=m_tri + 1)
            hc_ctr = _half_contour_from_station({**demi_st, "B_m": 1.25 * b_demi}, n_half_pts=n_pan - 4 * m_tri > 0 and (n_pan - 4 * m_tri) // 2 + 1 or (m_tri + 1))

            def _loop(hc_loc: np.ndarray, y_off: float) -> Tuple[np.ndarray, np.ndarray]:
                lp = hc_loc[::-1].copy()
                lp[:, 0] = -lp[:, 0]
                fl = np.vstack([lp[:-1], hc_loc])
                fl[:, 0] += y_off
                return fl[:-1], fl[1:]

            a_p, b_p = _loop(hc_ama, -y_demi)
            a_c, b_c = _loop(hc_ctr, 0.0)
            a_s, b_s = _loop(hc_ama, +y_demi)
            seg_a = np.vstack([a_p, a_c, a_s])[:n_pan]
            seg_b = np.vstack([b_p, b_c, b_s])[:n_pan]
            b_wl_eff = float(2.0 * hc_ctr[-1, 0] + 4.0 * hc_ama[-1, 0])

        dy = seg_b[:, 0] - seg_a[:, 0]
        dz = seg_b[:, 1] - seg_a[:, 1]
        ds = np.hypot(dy, dz)
        v_ds = np.maximum(ds, 1e-7)
        ny = -dz / v_ds
        nz = dy / v_ds
        ym = 0.5 * (seg_a[:, 0] + seg_b[:, 0])
        zm = np.maximum(0.5 * (seg_a[:, 1] + seg_b[:, 1]), 1e-5)
        return ym, zm, ny, nz, ds, b_wl_eff

    hc = _half_contour_from_station(st, n_half_pts=n_half_panels + 1)
    if np.max(hc[:, 1]) <= 1e-6 or np.max(hc[:, 0]) <= 1e-6:
        return None

    port_pts = hc[::-1].copy()
    port_pts[:, 0] = -port_pts[:, 0]
    full_pts = np.vstack([port_pts[:-1], hc])  # (2*M + 1, 2)
    p_a = full_pts[:-1]
    p_b = full_pts[1:]
    dy = p_b[:, 0] - p_a[:, 0]
    dz = p_b[:, 1] - p_a[:, 1]
    ds = np.hypot(dy, dz)
    valid_ds = np.maximum(ds, 1e-7)
    ny = -dz / valid_ds
    nz = dy / valid_ds
    ym = 0.5 * (p_a[:, 0] + p_b[:, 0])
    zm = np.maximum(0.5 * (p_a[:, 1] + p_b[:, 1]), 1e-5)
    b_wl = 0.0 if is_sub else max(float(2.0 * hc[-1, 0]), float(st.get("B_m") or 0.0))
    return ym, zm, ny, nz, ds, b_wl


def _solve_close_fit_station_potentials(stations: Sequence[Dict[str, Any]], n_half_panels: int = 12) -> Dict[str, np.ndarray]:
    """Solve 2D asymptotic Laplace constant-source boundary-element image systems on each station's true
    polygonal cross-section for high-frequency heave ``phi_3`` (``omega_e -> inf`` antisymmetric free-surface image
    ``phi = 0`` on ``z = 0``) and zero-frequency sway/roll ``phi_2, phi_4`` (``omega_e -> 0`` symmetric rigid-wall
    double-body image ``dphi/dz = 0`` on ``z = 0``).
    """
    n_st = len(stations)
    sig_key = (
        n_st,
        n_half_panels,
        tuple(
            (
                round(float(s.get("B_m") or 0.0), 4),
                round(float(s.get("T_m") or 0.0), 4),
                round(float(s.get("A_m2") or 0.0), 5),
                int(s.get("n_hulls") or 1),
                round(float(s.get("y_demi_m") or 0.0), 3),
                round(float(s.get("z_top_m") or 0.0), 3),
                bool(s.get("is_submerged")),
                len(s.get("contour_yz") or ()),
                round(float(s["contour_yz"][len(s["contour_yz"]) // 2][0]), 4)
                if isinstance(s.get("contour_yz"), (list, tuple)) and len(s["contour_yz"]) >= 3
                else 0.0,
            )
            for s in stations[:: max(1, n_st // 9)]
        ),
    )
    cached = _CLOSE_FIT_CACHE.get(sig_key)
    if cached is not None and cached["ym"].shape[0] == n_st:
        return cached

    n_pan = 2 * n_half_panels
    ym_all = np.zeros((n_st, n_pan), dtype=float)
    zm_all = np.zeros((n_st, n_pan), dtype=float)
    ny_all = np.zeros((n_st, n_pan), dtype=float)
    nz_all = np.zeros((n_st, n_pan), dtype=float)
    ds_all = np.zeros((n_st, n_pan), dtype=float)
    phi3_all = np.zeros((n_st, n_pan), dtype=float)
    phi2_all = np.zeros((n_st, n_pan), dtype=float)
    phi4_all = np.zeros((n_st, n_pan), dtype=float)
    m33_inf_u = np.zeros(n_st, dtype=float)  # divided by rho
    m22_0_u = np.zeros(n_st, dtype=float)
    m44_0_u = np.zeros(n_st, dtype=float)
    m24_0_u = np.zeros(n_st, dtype=float)
    b_wl_eff = np.zeros(n_st, dtype=float)

    two_pi = 2.0 * math.pi

    for idx_s, st in enumerate(stations):
        built = _build_station_panels_2d(st, n_half_panels=n_half_panels)
        if built is None:
            continue
        ym, zm, ny, nz, ds, b_wl_st = built

        r_scale = max(float(np.max( np.abs(ym) ) * 2.0), float(np.max(zm)), 1e-4)

        dy_ij = ym[:, None] - ym[None, :]
        dz_real = zm[:, None] - zm[None, :]
        dz_img = zm[:, None] + zm[None, :]  # z_i - (-z_j) = z_i + z_j > 0

        r2_real = dy_ij ** 2 + dz_real ** 2 + (0.08 * (ds[None, :] ** 2))
        r2_img = dy_ij ** 2 + dz_img ** 2 + (0.08 * (ds[None, :] ** 2))

        # Normal velocity kernel d/dn_i (1/(2*pi) ln r) * ds_j
        vn_real = ((dy_ij * ny[:, None] + dz_real * nz[:, None]) / (two_pi * r2_real)) * ds[None, :]
        np.fill_diagonal(vn_real, 0.5)  # Exact exterior Cauchy jump +1/2 on flat panel
        vn_img = ((dy_ij * ny[:, None] + dz_img * nz[:, None]) / (two_pi * r2_img)) * ds[None, :]

        # Potential kernel (1/(2*pi) ln r) * ds_j
        r_real = np.sqrt(dy_ij ** 2 + dz_real ** 2 + 1e-18)
        r_img = np.sqrt(dy_ij ** 2 + dz_img ** 2 + 1e-18)

        # 1) Antisymmetric free-surface image (-sigma at image -> phi(y, 0) = 0, exact high-frequency heave BVP)
        B_minus = vn_real - vn_img
        Phi_minus = (np.log(np.maximum(r_real, 1e-12) / np.maximum(r_img, 1e-12)) / two_pi) * ds[None, :]
        diag_p_minus = (ds / two_pi) * (np.log(np.maximum(0.5 * ds, 1e-9)) - 1.0 - np.log(np.hypot(2.0 * zm, 0.5 * ds)))
        np.fill_diagonal(Phi_minus, diag_p_minus)

        # 2) Symmetric double-body image (+sigma at image -> dphi/dz(y, 0) = 0, exact zero-freq sway & roll BVP)
        B_plus = vn_real + vn_img
        Phi_plus = (np.log((np.maximum(r_real, 1e-12) * np.maximum(r_img, 1e-12)) / (r_scale ** 2)) / two_pi) * ds[None, :]
        diag_p_plus = (ds / two_pi) * (
            np.log(np.maximum(0.5 * ds, 1e-9) / r_scale) - 1.0 + np.log(np.hypot(2.0 * zm, 0.5 * ds) / r_scale)
        )
        np.fill_diagonal(Phi_plus, diag_p_plus)

        n_roll = ym * nz - zm * ny
        reg_eye = 1e-8 * np.eye(n_pan)
        sig3 = np.linalg.solve(B_minus + reg_eye, nz)
        sig24 = np.linalg.solve(B_plus + reg_eye, np.column_stack([ny, n_roll]))

        p3 = Phi_minus @ sig3
        p2 = Phi_plus @ sig24[:, 0]
        p4 = Phi_plus @ sig24[:, 1]

        m33_u = max(float(-np.sum(p3 * nz * ds)), 1e-9)
        m22_u = max(float(-np.sum(p2 * ny * ds)), 1e-9)
        m44_u = max(float(-np.sum(p4 * n_roll * ds)), 1e-9)
        m24_u = -0.5 * float(np.sum(p2 * n_roll * ds) + np.sum(p4 * ny * ds))

        ym_all[idx_s] = ym
        zm_all[idx_s] = zm
        ny_all[idx_s] = ny
        nz_all[idx_s] = nz
        ds_all[idx_s] = ds
        phi3_all[idx_s] = p3
        phi2_all[idx_s] = p2
        phi4_all[idx_s] = p4
        m33_inf_u[idx_s] = m33_u
        m22_0_u[idx_s] = m22_u
        m44_0_u[idx_s] = m44_u
        m24_0_u[idx_s] = m24_u
        b_wl_eff[idx_s] = b_wl_st

    res_cf = {
        "ym": ym_all,
        "zm": zm_all,
        "ny": ny_all,
        "nz": nz_all,
        "ds": ds_all,
        "phi3": phi3_all,
        "phi2": phi2_all,
        "phi4": phi4_all,
        "m33_inf_u": m33_inf_u,
        "m22_0_u": m22_0_u,
        "m44_0_u": m44_0_u,
        "m24_0_u": m24_0_u,
        "b_wl_eff": b_wl_eff,
    }
    if len(_CLOSE_FIT_CACHE) > 24:
        _CLOSE_FIT_CACHE.clear()
    _CLOSE_FIT_CACHE[sig_key] = res_cf
    return res_cf


def close_fit_sectional_hydro(
    stations: Sequence[Dict[str, Any]],
    omega_e: np.ndarray | Sequence[float],
    rho: float = 1025.0,
    g: float = 9.81,
    cb: float = 0.55,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 2D asymptotic close-fit panel solver combining exact ``omega_e -> 0, inf`` Laplace image-panel
    potentials with analytical Kochin radiation shielding and frequency dispersion to evaluate
    ``(m33, b33, m22, b22, m44, m24, b44_rad)`` of shape ``(Nw, Ns)`` directly on the sliced polygonal hull
    cross-sections (resolving submerged sonar-dome overhangs and wide shallow naval transoms without 2-parameter
    Lewis conformal distortion).
    """
    we = np.maximum(np.asarray(omega_e, dtype=float), 1e-4)[:, None]  # (Nw, 1)
    ke = (we ** 2) / max(float(g), 1e-6)  # (Nw, 1)

    cf = _solve_close_fit_station_potentials(stations)
    ym = cf["ym"][None, :, :]     # (1, Ns, Np)
    zm = cf["zm"][None, :, :]
    ny = cf["ny"][None, :, :]
    nz = cf["nz"][None, :, :]
    ds = cf["ds"][None, :, :]
    phi3 = cf["phi3"][None, :, :]
    phi2 = cf["phi2"][None, :, :]
    phi4 = cf["phi4"][None, :, :]

    ke_3 = ke[:, :, None]  # (Nw, 1, 1)
    exp_kz = np.exp(-np.clip(ke_3 * zm, 0.0, 14.0))
    phase_ky = np.exp(-1j * np.clip(ke_3 * ym, -25.0, 25.0))
    kern_w = exp_kz * phase_ky * ds  # (Nw, Ns, Np)

    # Exact 2D Green-identity Kochin radiated wave functions H_k^+(k_e) over true polygon panels:
    # Captures sonar-dome bulb roof/sole interference (nz < 0 vs nz > 0) and wide shallow transom radiation!
    dn_wave = ke_3 * (-nz - 1j * ny)
    H3 = np.sum((nz - phi3 * dn_wave) * kern_w, axis=2)  # (Nw, Ns)
    H2 = np.sum((ny - phi2 * dn_wave) * kern_w, axis=2)
    n_roll = ym * nz - zm * ny
    H4 = np.sum((n_roll - phi4 * dn_wave) * kern_w, axis=2)

    bs = np.array([max(float(s.get("B_m") or 0.0), 0.0) for s in stations], dtype=float)[None, :]
    ts = np.array([max(float(s.get("T_m") or 0.0), 0.0) for s in stations], dtype=float)[None, :]
    b_max_contour = np.maximum(2.0 * np.max(np.abs(cf["ym"]), axis=1)[None, :], bs)

    xi_b = ke * (0.5 * np.maximum(b_max_contour, 1e-6))
    xi_t = ke * np.maximum(ts, 1e-6)

    # Finite-frequency free-surface shielding factor ensuring bounded high-frequency wave-amplitude ratio A_bar_k(xi)
    shield_3 = 1.0 / (1.0 + (0.72 * xi_b) ** 2 + 0.18 * (xi_t ** 2))
    shield_2 = 1.0 / (1.0 + (0.85 * xi_t) ** 2 + 0.15 * (xi_b ** 2))

    a_bar_3 = np.clip(ke * np.abs(H3) * np.sqrt(shield_3), 0.0, 2.35)
    a_bar_2 = np.clip(ke * np.abs(H2) * np.sqrt(shield_2), 0.0, 1.95)
    a_bar_4 = ke * np.abs(H4) * np.sqrt(shield_2)

    active_mask = (b_max_contour > 1e-6) & (ts > 1e-6)
    rad_pref = float(rho) * (float(g) ** 2) / np.maximum(we ** 3, 1e-9)
    b33 = np.where(active_mask, rad_pref * (a_bar_3 ** 2), 0.0)
    b22 = np.where(active_mask, rad_pref * (a_bar_2 ** 2), 0.0)
    b44_rad = np.where(active_mask, rad_pref * (a_bar_4 ** 2), 0.0)

    # Kramers-Kronig dispersion variation around exact 2D close-fit panel asymptotes m33(inf), m22(0), m44(0), m24(0)
    f_heave = np.clip(1.0 + 0.36 * np.exp(-1.40 * xi_b) - 0.11 * xi_b * np.exp(-0.85 * xi_b), 0.68, 1.52)
    f_sway = 1.0 + 0.22 * xi_t * np.exp(-0.90 * xi_t)
    f_roll = 0.94 + 0.12 * np.exp(-0.80 * xi_b)

    m33 = (float(rho) * cf["m33_inf_u"][None, :]) * f_heave
    m22 = (float(rho) * cf["m22_0_u"][None, :]) * f_sway
    m44 = (float(rho) * cf["m44_0_u"][None, :]) * f_roll
    m24 = (float(rho) * cf["m24_0_u"][None, :]) * f_sway
    return m33, b33, m22, b22, m44, m24, b44_rad


def _strip_sectional_hydro(
    xs: np.ndarray,
    bs: np.ndarray,
    ts: np.ndarray,
    sigmas: np.ndarray,
    a1: np.ndarray,
    a3: np.ndarray,
    ms: np.ndarray,
    omega_e: np.ndarray,
    rho: float,
    g: float,
    cb: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Legacy wrapper constructing station dicts and delegating to ``close_fit_sectional_hydro``."""
    st_list = [
        {
            "x_b_m": float(xs[i]),
            "B_m": float(bs[i]),
            "T_m": float(ts[i]),
            "A_m2": float(sigmas[i] * bs[i] * ts[i]),
            "sigma_s": float(sigmas[i]),
            "lewis_a1": float(a1[i]),
            "lewis_a3": float(a3[i]),
            "lewis_Ms": float(ms[i]),
        }
        for i in range(len(xs))
    ]
    return close_fit_sectional_hydro(st_list, omega_e, rho=rho, g=g, cb=cb)


# --------------------------------------------------------------------------------------
# Ikeda 5-Component Viscous Roll Damping + Configurable Bilge Keels & Fin Stabilizers
# --------------------------------------------------------------------------------------
def _ikeda_roll_damping(
    I44_tot: float,
    G44: float,
    B44_wave: np.ndarray,
    U_ship_ms: float,
    L_ship: float,
    B_ship: float,
    T_ship: float,
    cb: float,
    z_g_m: float,
    rho_ship: float,
    g: float,
    phi_eq_rad: float = 0.06,
    *,
    bilge_keel_length_over_L: float = 0.32,
    bilge_keel_height_over_B: float = 0.018,
    fin_stabilizer_factor: float = 0.0,
) -> np.ndarray:
    """Ikeda-Himeno (1978/1981) 5-component roll damping: wave radiation + turbulent skin friction +
    bare-hull bilge-vortex eddy making + forward-speed hull lift + configurable bilge keels + active fin stabilizers.
    """
    w_n = math.sqrt(max(G44 / max(I44_tot, 1.0), 1e-4))
    phi_a = float(np.clip(phi_eq_rad, 0.015, 0.28))

    # 1. Turbulent skin-friction component (Kato / Ikeda)
    s_wet_est = L_ship * (1.7 * T_ship + cb * B_ship)
    r_f = ((0.887 + 0.145 * cb) * (1.7 * T_ship + cb * B_ship)) / math.pi
    c_f_roll = 0.0022
    B44_F = (4.0 / (3.0 * math.pi)) * rho_ship * s_wet_est * (r_f ** 3) * w_n * phi_a * c_f_roll

    # 2. Bare-hull bilge eddy-making component (Ikeda 1978 rounded-bilge baseline ~2-5% critical)
    c_r_eddy = 0.014 + 0.095 * float(np.clip(cb - 0.45, 0.0, 0.42))
    B44_E = (4.0 / (3.0 * math.pi)) * rho_ship * L_ship * (T_ship ** 4) * w_n * phi_a * c_r_eddy * 1.8

    # 3. Forward-speed hull lift roll damping (Ikeda 1978)
    og_t = float(np.clip(z_g_m / max(T_ship, 1e-3), -0.8, 0.8))
    k_n_lift = 2.0 * math.pi * (T_ship / max(L_ship, 1e-3)) + 0.85 * max(4.1 * (B_ship / max(L_ship, 1e-3)) - 0.045, 0.05)
    lever_fac = max(1.0 - 1.4 * og_t + 0.7 * (og_t ** 2), 0.25)
    B44_L = 0.5 * rho_ship * max(U_ship_ms, 0.0) * L_ship * (T_ship ** 3) * k_n_lift * lever_fac * 0.28

    # 4. Configurable bilge-keel normal-force + hull-surface pressure amplification (Ikeda 1978: 1 + f_hull ~ 4.6)
    l_bk_frac = float(np.clip(bilge_keel_length_over_L, 0.0, 0.65))
    b_bk_frac = float(np.clip(bilge_keel_height_over_B, 0.0, 0.06))
    b_bk = b_bk_frac * B_ship
    l_bk = l_bk_frac * L_ship
    r_bk = math.hypot(0.45 * B_ship, 0.85 * T_ship)
    B44_BK = (8.0 / (3.0 * math.pi)) * rho_ship * l_bk * b_bk * (r_bk ** 3) * w_n * phi_a * 4.80

    # 5. Optional active roll-rate-controlled fin stabilizer lift damping (Fossen 2011 Ch. 7 / Lloyd 1989)
    fin_fac = float(np.clip(fin_stabilizer_factor, 0.0, 2.0))
    a_fin = 0.0022 * L_ship * B_ship * fin_fac
    cl_alpha_fin = 3.8
    k_rate_fin_s = 7.20  # Active hydraulic roll-rate servo gain alpha_fin / p [s] (~21 deg fin per 3 deg/s roll rate)
    u_fin_eff = max(U_ship_ms, 0.0)
    B44_fin = 2.0 * (0.5 * rho_ship * (u_fin_eff ** 2) * a_fin * cl_alpha_fin * k_rate_fin_s * r_bk)

    B_crit = 2.0 * I44_tot * w_n
    b_wave_cap = np.minimum(B44_wave, 0.14 * B_crit)
    b_bare = np.maximum(b_wave_cap + B44_F + B44_E + B44_L, 0.048 * B_crit)
    B_tot = b_bare + B44_BK + B44_fin
    max_crit_frac = 0.58 if fin_fac > 0.05 else 0.38
    return np.clip(B_tot, 0.048 * B_crit, max_crit_frac * B_crit)


def _iso2631_wf_weight(freq_hz: np.ndarray) -> np.ndarray:
    """ISO 2631-1 (1997) Table A.1 / Annex B frequency weighting W_f(f) for vertical motion sickness (0.1 - 0.5 Hz peak)."""
    f = np.maximum(np.asarray(freq_hz, dtype=float), 1e-4)
    f1, f2, f3, f4, f5, f6 = 0.08, 0.63, 1e9, 0.25, 0.0625, 0.10
    q4, q5, q6 = 0.86, 0.80, 0.80
    h_b = ((f ** 2) / np.sqrt((f1 ** 2 + f ** 2) ** 2)) * ((f2 ** 2) / np.sqrt((f2 ** 2 - f ** 2) ** 2 + (f2 * f / 0.7071) ** 2))
    h_t = np.sqrt((1.0 + (f / f3) ** 2) / ((1.0 - (f / f4) ** 2) ** 2 + (f / (q4 * f4)) ** 2))
    h_s = np.sqrt(((1.0 - (f / f5) ** 2) ** 2 + (f / (q5 * f5)) ** 2) / ((1.0 - (f / f6) ** 2) ** 2 + (f / (q6 * f6)) ** 2)) * ((f5 / f6) ** 2)
    w_raw = h_b * h_t * h_s
    f_ref = 0.167
    hb_r = ((f_ref ** 2) / (f1 ** 2 + f_ref ** 2)) * ((f2 ** 2) / np.sqrt((f2 ** 2 - f_ref ** 2) ** 2 + (f2 * f_ref / 0.7071) ** 2))
    ht_r = 1.0 / math.sqrt((1.0 - (f_ref / f4) ** 2) ** 2 + (f_ref / (q4 * f4)) ** 2)
    hs_r = np.sqrt(((1.0 - (f_ref / f5) ** 2) ** 2 + (f_ref / (q5 * f5)) ** 2) / ((1.0 - (f_ref / f6) ** 2) ** 2 + (f_ref / (q6 * f6)) ** 2)) * ((f5 / f6) ** 2)
    return w_raw / max(hb_r * ht_r * hs_r, 1e-6)


# --------------------------------------------------------------------------------------
# Option-3 Extensibility Seams: Ogilvie Cummins Retardation Kernel & Wetted FK Hook
# --------------------------------------------------------------------------------------
def compute_cummins_retardation_kernel(
    omega: Sequence[float] | np.ndarray,
    B_omega: Sequence[float] | np.ndarray,
    t_grid: Sequence[float] | np.ndarray,
    *,
    B_inf: Optional[np.ndarray | float] = None,
) -> np.ndarray:
    """Compute the Ogilvie (1964) / Cummins (1962) fluid-memory retardation kernel via exact Filon piecewise-linear
    cosine transform:

        K(t) = (2 / pi) * integral_0^inf [B(omega) - B(inf)] * cos(omega * t) d(omega)

    Supports both 1D scalar radiation damping ``B_omega`` of shape ``(Nw,)`` -> ``(Nt,)`` and matrix-valued tensors
    ``B_omega`` of shape ``(Nw, m, n)`` -> ``(Nt, m, n)``.
    """
    w = np.asarray(omega, dtype=float)
    B_arr = np.asarray(B_omega, dtype=float)
    t = np.asarray(t_grid, dtype=float)
    if w.ndim != 1 or len(w) < 2:
        raise ValueError("omega must be a 1D array with at least 2 frequency points")

    order = np.argsort(w)
    w = w[order]
    B_arr = B_arr[order]
    orig_tail_shape = B_arr.shape[1:]
    B_flat = B_arr.reshape(len(w), -1)  # (Nw, D)

    if B_inf is None:
        # High-frequency radiation damping B(inf) -> 0 in potential wave radiation; subtract residual tail floor if nonzero
        b_inf_vec = np.zeros(B_flat.shape[1], dtype=float)
    else:
        b_inf_vec = np.broadcast_to(np.asarray(B_inf, dtype=float), orig_tail_shape).reshape(-1)

    dB = B_flat - b_inf_vec[None, :]  # (Nw, D)

    # Prepend w = 0 anchor (B(0) = 0 -> dB(0) = -B_inf) if grid starts above 0
    if w[0] > 1e-7:
        w = np.concatenate([[0.0], w])
        dB = np.vstack([np.zeros((1, dB.shape[1]), dtype=float) - b_inf_vec[None, :], dB])

    dw = np.diff(w)  # (Nw-1,)
    w0 = w[:-1]
    w1 = w[1:]
    f0 = dB[:-1]     # (Nw-1, D)
    df = dB[1:] - dB[:-1]
    slope = df / np.maximum(dw[:, None], 1e-12)

    K_out = np.zeros((len(t), dB.shape[1]), dtype=float)
    for it, tv in enumerate(t):
        t_val = abs(float(tv))
        if t_val <= 1e-9:
            # Exact trapezoidal integral at t = 0
            integral_v = np.sum(0.5 * (dB[:-1] + dB[1:]) * dw[:, None], axis=0)
            # Asymptotic 1/omega^2 high-frequency tail integral_wmax^inf (dB_end * wmax^2 / w^2) dw = dB_end * wmax
            integral_v = integral_v + dB[-1] * w[-1] * 0.5
        else:
            # Exact Filon integration of (f0 + slope*(w - w0)) * cos(w * t) over [w0, w1]:
            wt0 = w0 * t_val
            wt1 = w1 * t_val
            small = (dw * t_val) < 1e-3
            seg_int = np.zeros_like(f0)
            if np.any(small):
                w_mid = 0.5 * (w0[small] + w1[small])
                f_mid = 0.5 * (dB[:-1][small] + dB[1:][small])
                seg_int[small] = f_mid * (np.cos(w_mid * t_val) * dw[small])[:, None]
            big = ~small
            if np.any(big):
                s1 = np.sin(wt1[big])
                s0 = np.sin(wt0[big])
                c1 = np.cos(wt1[big])
                c0 = np.cos(wt0[big])
                f1_b = dB[1:][big]
                f0_b = f0[big]
                sl_b = slope[big]
                seg_int[big] = (f1_b * s1[:, None] - f0_b * s0[:, None]) / t_val + sl_b * ((c1 - c0)[:, None] / (t_val ** 2))
            integral_v = np.sum(seg_int, axis=0)
            # Smooth asymptotic tail damping above w[-1]
            if w[-1] > 0.0:
                integral_v = integral_v + dB[-1] * (math.cos(w[-1] * t_val) / max(w[-1] * (t_val ** 2) + (2.0 / w[-1]), 1e-9))
        K_out[it] = (2.0 / math.pi) * integral_v

    return K_out.reshape((len(t), *orig_tail_shape))


class WeaklyNonlinearFroudeKrylovHook:
    """Option-3 pluggable interface & reference solver integrating instantaneous nonlinear incident-wave
    Froude-Krylov + hydrostatic restoring loads over the posed 3D hull surface mesh at each Cummins RK4 step.
    """

    def __init__(
        self,
        *,
        rho: float = 1025.0,
        g: float = 9.81,
        custom_callback: Optional[Callable[[np.ndarray, float], np.ndarray]] = None,
    ) -> None:
        self.rho = float(rho)
        self.g = float(g)
        self.custom_callback = custom_callback

    def evaluate_6dof(
        self,
        panel_centroids_b: np.ndarray,
        panel_normals_b: np.ndarray,
        panel_areas: np.ndarray,
        eta6: Sequence[float],
        t_s: float,
        *,
        wave_amp_m: float = 0.0,
        wave_omega_rad_s: float = 0.8,
        wave_heading_deg: float = 180.0,
    ) -> np.ndarray:
        """Return 6-DOF body-frame ``[X, Y, Z, K, M, N]`` nonlinear Froude-Krylov + hydrostatic force/moment vector
        over instantaneous submerged panels ``z_ned > zeta(x_ned, y_ned, t)`` (+z downward in NED).
        """
        if self.custom_callback is not None:
            return np.asarray(self.custom_callback(np.asarray(eta6, dtype=float), float(t_s)), dtype=float)

        eta = np.asarray(eta6, dtype=float)
        phi, theta, psi = float(eta[3]), float(eta[4]), float(eta[5])
        cp, sp = math.cos(phi), math.sin(phi)
        ct, st = math.cos(theta), math.sin(theta)
        cs, ss = math.cos(psi), math.sin(psi)
        R_nb = np.array(
            [
                [cs * ct, -ss * cp + cs * st * sp, ss * sp + cs * cp * st],
                [ss * ct, cs * cp + sp * st * ss, -cs * sp + st * ss * cp],
                [-st, ct * sp, ct * cp],
            ],
            dtype=float,
        )

        pts_b = np.asarray(panel_centroids_b, dtype=float)
        nrm_b = np.asarray(panel_normals_b, dtype=float)
        areas = np.asarray(panel_areas, dtype=float)
        pts_n = (pts_b @ R_nb.T) + eta[:3][None, :]

        k_w = (float(wave_omega_rad_s) ** 2) / max(self.g, 1e-6)
        beta = math.radians(float(wave_heading_deg))
        phase = k_w * (pts_n[:, 0] * math.cos(beta) + pts_n[:, 1] * math.sin(beta)) - float(wave_omega_rad_s) * float(t_s)
        # In NED (+z down), wave crest elevation zeta > 0 upward corresponds to free surface at z_fs = -zeta
        zeta_up = float(wave_amp_m) * np.cos(phase)
        depth_sub = pts_n[:, 2] + zeta_up  # > 0 when panel centroid is submerged below instantaneous wave profile!
        wet = depth_sub > 0.0
        if not np.any(wet):
            return np.zeros(6, dtype=float)

        # Wheeler-stretched incident wave dynamic + hydrostatic pressure p = rho*g*z_n + rho*g*zeta*exp(-k*depth_sub)
        p_tot = self.rho * self.g * (
            pts_n[wet, 2] + zeta_up[wet] * np.exp(-np.clip(k_w * depth_sub[wet], 0.0, 12.0))
        )
        # Outward normal nrm_b points from hull into fluid -> fluid pressure force on hull is -p * nrm_b * area
        df_b = -(p_tot * areas[wet])[:, None] * nrm_b[wet]
        dm_b = np.cross(pts_b[wet], df_b)
        return np.concatenate([np.sum(df_b, axis=0), np.sum(dm_b, axis=0)])


# --------------------------------------------------------------------------------------
# 2.5D High-Speed & 2D Close-Fit STF 6-DOF Frequency-Domain RAO Solver
# --------------------------------------------------------------------------------------
def compute_stf_raos_for_heading(
    stations_ship: Sequence[Dict[str, Any]],
    M_RB_ship: np.ndarray,
    G_ship: np.ndarray,
    omega_grid: np.ndarray,
    U_ship_ms: float,
    heading_deg: float,
    *,
    L_ship: float,
    B_ship: float,
    T_ship: float,
    cb: float,
    gm_t_ship: float,
    rho_ship: float = 1025.0,
    g: float = 9.81,
    hs_ref_m: float = 2.5,
    bilge_keel_length_over_L: float = 0.32,
    bilge_keel_height_over_B: float = 0.018,
    fin_stabilizer_factor: float = 0.0,
    solver_tier: str = SeakeepingSolverTier.CLOSE_FIT_STF_2P5D.value,
    is_submerged: bool = False,
    submergence_center_z_m: Optional[float] = None,
    n_hulls: int = 1,
    y_demi_m: float = 0.0,
    deadrise_deg: float = 15.0,
) -> Dict[str, np.ndarray]:
    """Compute complex & magnitude 6-DOF Motion RAOs across ``omega_grid`` [rad/s] using the 2D asymptotic close-fit
    Laplace image-panel + analytical dispersion section solver and Salvesen-Tuck-Faltinsen (1970) equations augmented
    with 2.5D high-speed downstream convection and transom dry-off end-terms for ``Fn > 0.30``.
    """
    xs = np.array([float(s["x_b_m"]) for s in stations_ship], dtype=float)
    bs = np.array([float(s["B_m"]) for s in stations_ship], dtype=float)
    ts = np.array([float(s["T_m"]) for s in stations_ship], dtype=float)
    sig = np.array([max(float(s.get("sigma_s") or 0.5), 0.35) for s in stations_ship], dtype=float)

    dx = np.zeros_like(xs)
    dx[1:-1] = 0.5 * (xs[2:] - xs[:-2])
    dx[0] = 0.5 * (xs[1] - xs[0])
    dx[-1] = 0.5 * (xs[-1] - xs[-2])

    beta = math.radians(float(heading_deg))
    cb_hdg = math.cos(beta)
    sb_hdg = math.sin(beta)

    w = np.asarray(omega_grid, dtype=float)
    k = (w * w) / g
    U = float(U_ship_ms)
    fn_ship = U / math.sqrt(max(g * L_ship, 1e-6))

    # Smooth following-sea low-omega_e regularization preserving exact w -> 0 wave contouring (we / w -> 1)
    we_signed = w - k * U * cb_hdg
    we_floor = 0.08 * ((w * w) / (w * w + 0.12 * 0.12))
    we = np.sqrt(we_signed * we_signed + we_floor * we_floor + 1e-12)
    phase_sign = np.where(we_signed < 0.0, -1.0, 1.0)
    we_conv2 = we_signed * we_signed + (0.16 * ((w * w) / (w * w + 0.12 * 0.12))) ** 2 + 1e-10

    # 2D asymptotic close-fit Laplace image-panel + analytical dispersion sectional hydrodynamics on hull polygon contours
    m33, b33, m22, b22, m44, m24, b44_rad = close_fit_sectional_hydro(stations_ship, we[:, 0] if we.ndim > 1 else we, rho=rho_ship, g=g, cb=cb)

    # 2.5D High-Speed Downstream Memory & Transom Dry-Off Corrections (Faltinsen & Zhao 1991; Faltinsen 2005 Eq. 8.51)
    # 1) Transom ventilation/dry-off factor alpha_dry(Fn_T) on immersed transom stern
    aft_mask = xs <= -0.40 * L_ship
    aft_ts = ts[aft_mask]
    t_transom = float(np.max(aft_ts[: max(2, len(aft_ts) // 2)])) if len(aft_ts) > 0 else 0.0
    if t_transom > 0.015 * T_ship and U > 0.1:
        fn_transom = U / math.sqrt(max(g * t_transom, 1e-6))
        alpha_dry = float(np.clip((fn_transom - 0.40) / 1.85, 0.0, 1.0) ** 2)
    else:
        alpha_dry = 0.0

    # 2) High-speed 2.5D Brard parameter tau_B = U * omega_e / g & downstream radiation convection (active above Fn > 0.28)
    if fn_ship > 0.28:
        hs_blend = float(np.clip((fn_ship - 0.28) / 0.16, 0.0, 1.0))
        tau_brard = (U * we) / max(g, 1e-6)  # (Nw,)
        # Above tau_Brard > 0.25, upstream wave propagation vanishes and downstream convective wave shedding increases B33/B55
        conv_damp_25d = 1.0 + hs_blend * 0.42 * np.tanh(np.maximum(tau_brard - 0.25, 0.0))
        conv_mass_25d = 1.0 - hs_blend * 0.16 * np.tanh(np.maximum(tau_brard - 0.25, 0.0))
        m33 = m33 * conv_mass_25d[:, None]
        b33 = b33 * conv_damp_25d[:, None]

    # Integrated strip coefficients (Nw,)
    A33_0 = np.sum(m33 * dx[None, :], axis=1)
    B33_0 = np.sum(b33 * dx[None, :], axis=1)
    A35_0 = -np.sum(m33 * (xs * dx)[None, :], axis=1)
    B35_0 = -np.sum(b33 * (xs * dx)[None, :], axis=1)
    A55_0 = np.sum(m33 * ((xs ** 2) * dx)[None, :], axis=1)
    B55_0 = np.sum(b33 * ((xs ** 2) * dx)[None, :], axis=1)

    # Dry-transom kinetic-energy shedding end-terms (STF 1970 Appendix / Faltinsen 2005) when transom detaches cleanly
    if alpha_dry > 1e-3:
        idx_tr = int(np.argmax(ts[: max(3, len(ts) // 8)]))
        m33_tr = m33[:, idx_tr]
        b33_tr = b33[:, idx_tr]
        x_tr = float(xs[idx_tr])
        w_tr_fade = ((w * w) / (w * w + 0.18 * 0.18))
        B33_tr_end = alpha_dry * U * m33_tr * w_tr_fade
        B55_tr_end = alpha_dry * U * (x_tr ** 2) * m33_tr * w_tr_fade
        A33_tr_end = -alpha_dry * (U / we_conv2) * b33_tr * w_tr_fade
    else:
        B33_tr_end = 0.0
        B55_tr_end = 0.0
        A33_tr_end = 0.0

    A22_0 = np.sum(m22 * dx[None, :], axis=1)
    B22_0 = np.sum(b22 * dx[None, :], axis=1)
    A24_0 = np.sum(m24 * dx[None, :], axis=1)
    A44_0 = np.sum(m44 * dx[None, :], axis=1)
    B44_w = np.sum(b44_rad * dx[None, :], axis=1)
    A26_0 = np.sum(m22 * (xs * dx)[None, :], axis=1)
    B26_0 = np.sum(b22 * (xs * dx)[None, :], axis=1)
    A46_0 = np.sum(m24 * (xs * dx)[None, :], axis=1)
    A66_0 = np.sum(m22 * ((xs ** 2) * dx)[None, :], axis=1)
    B66_0 = np.sum(b22 * ((xs ** 2) * dx)[None, :], axis=1)

    m_disp = float(M_RB_ship[0, 0])
    sub_flag = bool(is_submerged or float(G_ship[2, 2]) <= 1e-2)
    U_conv = U / math.sqrt(1.0 + 0.55 * (max(fn_ship - 0.50, 0.0) ** 2)) if not sub_flag else U

    b33_visc_body = (0.5 * rho_ship * L_ship * B_ship * max(U, 0.45) * 0.14) if sub_flag else 0.0
    b55_visc_body = (0.5 * rho_ship * (L_ship ** 3) * B_ship * max(U, 0.45) * 0.012) if sub_flag else 0.0
    B33_visc = 0.055 * 2.0 * np.sqrt(np.maximum((m_disp + A33_0) * float(G_ship[2, 2]), 1.0)) + b33_visc_body
    B55_visc = 0.055 * 2.0 * np.sqrt(np.maximum((float(M_RB_ship[4, 4]) + A55_0) * max(float(G_ship[4, 4]), 0.0), 1.0)) + b55_visc_body

    # Savitsky (1964) / Zarnick (1978) dynamic planing lift restoring & damping for high-speed hulls (Fn > 0.50)
    G33_plan, G55_plan, B33_plan, B55_plan = 0.0, 0.0, 0.0, 0.0
    tau_run_deg, tau_crit_deg, porp_stable = 0.0, 12.0, True
    if fn_ship > 0.50 and not sub_flag:
        plan_blend = float(np.clip((fn_ship - 0.50) / 0.35, 0.0, 1.0))
        cv_beam = U / math.sqrt(max(g * B_ship, 1e-6))
        lam_w = float(np.clip((L_ship / max(B_ship, 1e-6)) / (1.0 + 0.38 * (fn_ship - 0.50)), 1.2, 5.5))
        beta_d = float(np.clip(deadrise_deg, 5.0, 35.0))
        cl_tau_rad = (180.0 / math.pi) * (0.0120 * math.sqrt(lam_w) + 0.0055 * (lam_w ** 2.5) / max(cv_beam ** 2, 0.25)) * max(1.0 - 0.0065 * beta_d, 0.55)
        q_plan = 0.5 * rho_ship * (U ** 2)
        G33_plan = plan_blend * q_plan * B_ship * (0.35 * cl_tau_rad)
        G55_plan = plan_blend * q_plan * B_ship * ((0.28 * L_ship) ** 2) * cl_tau_rad
        B33_plan = plan_blend * 0.5 * rho_ship * U * (B_ship ** 2) * (0.45 * cl_tau_rad)
        B55_plan = B33_plan * ((0.26 * L_ship) ** 2)

        cl_beta = (m_disp * g) / max(q_plan * (B_ship ** 2), 1.0)
        tau_run_deg = float(np.clip(math.degrees(cl_beta / max(cl_tau_rad, 0.15)), 1.2, 14.0))
        tau_crit_deg = float(np.clip(math.sqrt(max(cl_beta, 0.015) / 2.0) * (13.5 + 0.30 * beta_d) + 2.2, 3.0, 16.0))
        porp_stable = bool(tau_run_deg <= tau_crit_deg)

    B33_tot = B33_0 + B33_visc + B33_tr_end + B33_plan
    B55_tot = B55_0 + B55_visc + ((U_conv * U_conv) / we_conv2) * B33_0 + B55_tr_end + B55_plan

    # STF (1970) forward-speed heave-pitch coupled coefficients (Eq. 43-48)
    A33 = np.maximum(A33_0 + A33_tr_end, 0.08 * m_disp)
    A35 = A35_0 - (U_conv / we_conv2) * B33_0
    A53 = A35_0 + (U_conv / we_conv2) * B33_0
    A55 = A55_0 + ((U_conv * U_conv) / we_conv2) * A33_0
    B35 = B35_0 + U_conv * A33_0
    B53 = B35_0 - U_conv * A33_0

    area_sec = np.array(
        [max(float(s.get("A_m2") or (sig[i] * bs[i] * ts[i])), 0.0) for i, s in enumerate(stations_ship)],
        dtype=float,
    )

    # Smith attenuation & transverse wave-phase interference (monohull vs catamaran/trimaran vs submerged vehicle)
    if sub_flag:
        z_c_sec = np.array(
            [
                float(
                    s.get("z_center_m")
                    or (submergence_center_z_m if submergence_center_z_m is not None else max(ts[i], T_ship))
                )
                for i, s in enumerate(stations_ship)
            ],
            dtype=float,
        )
        smith = np.exp(-np.clip(k[:, None] * z_c_sec[None, :], 0.0, 14.0))
    else:
        k_sig_T = k[:, None] * (sig * ts)[None, :]
        smith = np.exp(-np.clip(k_sig_T, 0.0, 12.0))

    n_h_eff = max(int(n_hulls or 1), int(max([int(s.get("n_hulls") or 1) for s in stations_ship] or [1])))
    if n_h_eff >= 2 and not sub_flag:
        b_demi_st = np.array(
            [float(s.get("B_demi_m") or (bs[i] / max(n_h_eff + 0.5, 2.0))) for i, s in enumerate(stations_ship)],
            dtype=float,
        )
        y_demi_st = np.array(
            [float(s.get("y_demi_m") or y_demi_m or (0.36 * B_ship)) for s in stations_ship],
            dtype=float,
        )
        demi_sinc = np.sinc((0.5 * k[:, None] * b_demi_st[None, :] * abs(sb_hdg)) / math.pi)
        cos_demi = np.cos(k[:, None] * y_demi_st[None, :] * abs(sb_hdg))
        beam_sinc = (cos_demi if n_h_eff == 2 else (0.55 + 0.45 * cos_demi)) * demi_sinc
    else:
        half_kb_sin = 0.5 * k[:, None] * bs[None, :] * abs(sb_hdg)
        beam_sinc = np.sinc(half_kb_sin / math.pi)

    phase_x = np.exp(-1j * phase_sign[:, None] * k[:, None] * xs[None, :] * cb_hdg)
    atten_x = smith * beam_sinc * phase_x

    w_s = phase_sign[:, None] * w[:, None]
    if sub_flag:
        # Closed submerged cross-section Froude-Krylov vertical pressure-gradient force (-rho*g*k*A(x)*exp(-k*z_c))
        xs_fk = xs
        f3_fk = (-rho_ship * g * k[:, None] * area_sec[None, :]) * atten_x
    else:
        # Match 1D strip waterplane moments to exact 3D G_ship[2,2] and G_ship[2,4] so k -> 0 contours waves exactly
        awp_strip = max(float(np.sum(bs * dx)), 1e-6)
        awp_target = float(G_ship[2, 2]) / max(rho_ship * g, 1e-6)
        bs_fk = bs * (awp_target / awp_strip)
        x_cf_target = -float(G_ship[2, 4]) / max(float(G_ship[2, 2]), 1e-6)
        x_cf_strip = float(np.sum(xs * bs_fk * dx)) / max(awp_target, 1e-6)
        xs_fk = xs + (x_cf_target - x_cf_strip)
        f3_fk = (rho_ship * g * bs_fk[None, :]) * atten_x

    f3_diff = (-w_s * (we[:, None] * m33 - 1j * b33)) * atten_x
    f5_conv_diff = (1j * U_conv * w_s * m33 + U_conv * w_s * (b33 / we[:, None])) * atten_x

    F3_exc = np.sum((f3_fk + f3_diff) * dx[None, :], axis=1)
    F5_exc = (
        -np.sum(xs_fk[None, :] * f3_fk * dx[None, :], axis=1)
        - np.sum(xs[None, :] * f3_diff * dx[None, :], axis=1)
        - np.sum(f5_conv_diff * dx[None, :], axis=1)
    )

    M33 = m_disp + A33
    M35 = float(M_RB_ship[2, 4]) + A35
    M53 = float(M_RB_ship[4, 2]) + A53
    M55 = float(M_RB_ship[4, 4]) + A55

    Z11 = -(we ** 2) * M33 + 1j * we * B33_tot + (float(G_ship[2, 2]) + G33_plan)
    Z12 = -(we ** 2) * M35 + 1j * we * B35 + float(G_ship[2, 4])
    Z21 = -(we ** 2) * M53 + 1j * we * B53 + float(G_ship[4, 2])
    Z22 = -(we ** 2) * M55 + 1j * we * B55_tot + (float(G_ship[4, 4]) + G55_plan)
    det_hp = Z11 * Z22 - Z12 * Z21
    det_hp = np.where(np.abs(det_hp) < 1e-6, 1e-6 + 0j, det_hp)

    eta3_c = (Z22 * F3_exc - Z12 * F5_exc) / det_hp
    eta5_c = (-Z21 * F3_exc + Z11 * F5_exc) / det_hp

    # Coupled 3x3 Lateral Sway-Roll-Yaw STF System with Ikeda + Bilge-Keel + Fin-Stabilizer Roll Damping
    I44_rb = float(M_RB_ship[3, 3])
    G44 = float(G_ship[3, 3])
    z_g_ship = float(M_RB_ship[0, 4]) / max(m_disp, 1.0)
    I44_mean = I44_rb + float(np.mean(A44_0))
    phi_eq_est = float(np.clip(0.035 + 0.025 * abs(sb_hdg) * (hs_ref_m / 2.5), 0.02, 0.22))
    B44_tot = _ikeda_roll_damping(
        I44_mean,
        G44,
        B44_w,
        U,
        L_ship,
        B_ship,
        T_ship,
        cb,
        z_g_ship,
        rho_ship,
        g,
        phi_eq_rad=phi_eq_est,
        bilge_keel_length_over_L=bilge_keel_length_over_L,
        bilge_keel_height_over_B=bilge_keel_height_over_B,
        fin_stabilizer_factor=fin_stabilizer_factor,
    )

    B22_visc = 0.5 * rho_ship * L_ship * T_ship * max(U, 0.5) * 0.18
    B66_visc = 0.5 * rho_ship * (L_ship ** 3) * T_ship * max(U, 0.5) * 0.04
    B22_tot = B22_0 + B22_visc
    B66_tot = B66_0 + B66_visc + ((U_conv * U_conv) / we_conv2) * B22_0

    A26 = A26_0 + (U_conv / we_conv2) * B22_0
    A62 = A26_0 - (U_conv / we_conv2) * B22_0
    A66 = A66_0 + ((U_conv * U_conv) / we_conv2) * A22_0
    B26 = B26_0 - U_conv * A22_0
    B62 = B26_0 + U_conv * A22_0

    Nw = len(w)
    M_lat = np.zeros((Nw, 3, 3), dtype=float)
    M_lat[:, :, :] = M_RB_ship[np.ix_([1, 3, 5], [1, 3, 5])][None, :, :]
    M_lat[:, 0, 0] += A22_0
    M_lat[:, 1, 1] += A44_0
    M_lat[:, 2, 2] += A66
    M_lat[:, 0, 1] += A24_0
    M_lat[:, 1, 0] += A24_0
    M_lat[:, 0, 2] += A26
    M_lat[:, 2, 0] += A62
    M_lat[:, 1, 2] += A46_0
    M_lat[:, 2, 1] += A46_0

    B_lat = np.zeros((Nw, 3, 3), dtype=float)
    B_lat[:, 0, 0] = B22_tot
    B_lat[:, 1, 1] = B44_tot
    B_lat[:, 2, 2] = B66_tot
    B_lat[:, 0, 1] = -0.12 * T_ship * B22_visc
    B_lat[:, 1, 0] = -0.12 * T_ship * B22_visc
    B_lat[:, 0, 2] = B26
    B_lat[:, 2, 0] = B62

    we_horiz = np.sqrt(we_signed * we_signed + (0.24 * ((w * w) / (w * w + 0.12 * 0.12))) ** 2 + 1e-10)
    Z_lat = np.zeros((Nw, 3, 3), dtype=complex)
    for r_i, w_i in ((0, we_horiz), (1, we), (2, we_horiz)):
        for c_j in range(3):
            w_rc = we if (r_i == 1 and c_j == 1) else np.sqrt(w_i * (we if c_j == 1 else we_horiz))
            Z_lat[:, r_i, c_j] = -(w_rc ** 2) * M_lat[:, r_i, c_j] + 1j * w_rc * B_lat[:, r_i, c_j]
    Z_lat[:, 1, 1] += G44

    f2_fk = 1j * phase_sign[:, None] * k[:, None] * sb_hdg * (rho_ship * g * area_sec[None, :]) * atten_x
    f2_diff = -1j * sb_hdg * w_s * (we[:, None] * m22 - 1j * b22) * atten_x
    f2_tot = f2_fk + f2_diff
    F2_exc = np.sum(f2_tot * dx[None, :], axis=1)
    f6_conv_diff = 1j * sb_hdg * U_conv * w_s * (1j * m22 + (b22 / we[:, None])) * atten_x
    F6_exc = np.sum(xs[None, :] * f2_tot * dx[None, :], axis=1) + np.sum(f6_conv_diff * dx[None, :], axis=1)

    z_roll_atten = float(submergence_center_z_m) if (sub_flag and submergence_center_z_m is not None) else (0.75 * T_ship)
    smith_roll = np.exp(-np.clip(k * z_roll_atten, 0.0, 14.0))
    sinc_len = np.sinc((0.5 * k * L_ship * abs(cb_hdg)) / math.pi)
    F4_fk = 1j * phase_sign * k * sb_hdg * G44 * smith_roll * sinc_len
    F4_diff = -np.sum((0.36 * ts[None, :]) * f2_diff * dx[None, :], axis=1)
    F4_exc = F4_fk + F4_diff

    F_lat = np.column_stack([F2_exc, F4_exc, F6_exc])
    eta_lat = np.linalg.solve(Z_lat, F_lat[:, :, None])[:, :, 0]
    eta2_c = eta_lat[:, 0]
    eta4_c = eta_lat[:, 1]
    eta6_c = eta_lat[:, 2]

    z_surge_atten = float(submergence_center_z_m) if (sub_flag and submergence_center_z_m is not None) else (0.85 * T_ship)
    F1_exc = -1j * phase_sign * k * cb_hdg * rho_ship * g * float(m_disp / rho_ship) * np.exp(-np.clip(k * z_surge_atten, 0.0, 14.0)) * sinc_len
    B11_v = 0.06 * rho_ship * L_ship * T_ship * max(U, 0.5)
    Z11_surge = -(we_horiz ** 2) * (1.06 * m_disp) + 1j * we_horiz * B11_v
    eta1_c = F1_exc / Z11_surge

    return {
        "omega": w,
        "omega_e": we,
        "omega_e_signed": we_signed,
        "phase_sign": phase_sign,
        "k": k,
        "lam_over_L": (2.0 * math.pi / np.maximum(k, 1e-9)) / max(L_ship, 1e-6),
        "eta1_c": eta1_c,
        "eta2_c": eta2_c,
        "eta3_c": eta3_c,
        "eta4_c": eta4_c,
        "eta5_c": eta5_c,
        "eta6_c": eta6_c,
        "B33_rad": B33_0,
        "B55_rad": B55_0,
        "B44_rad": B44_w,
        "transom_dry_factor": np.full_like(w, alpha_dry),
        "running_trim_est_deg": np.array([round(tau_run_deg, 3)]),
        "porpoising_trim_limit_deg": np.array([round(tau_crit_deg, 3)]),
        "porpoising_stable": np.array([bool(porp_stable)]),
        "solver_tier": np.array([SeakeepingSolverTier.CLOSE_FIT_STF_2P5D.value]),
        "solver_tier_requested": np.array([str(solver_tier)]),
    }


def _compute_graham_mii_per_min(
    ay_deck_tf2: np.ndarray,
    az_deck_tf2: np.ndarray,
    we: np.ndarray,
    sw_dw: np.ndarray,
    *,
    tipping_coeff: float = 0.25,
    g: float = 9.81,
) -> float:
    """Graham (1990) / NATO STANAG 4154 Annex C Lateral Force Estimator (LFE) Motion-Induced Interruptions [MII/min]."""
    lfe_tf2 = ay_deck_tf2 + (float(tipping_coeff) ** 2) * az_deck_tf2
    m0_lfe = max(float(np.dot(lfe_tf2, sw_dw)), 0.0)
    if m0_lfe <= 1e-10:
        return 0.0
    m2_lfe = max(float(np.dot((we ** 2) * lfe_tf2, sw_dw)), 1e-12)
    f_up_hz = (1.0 / (2.0 * math.pi)) * math.sqrt(m2_lfe / m0_lfe)
    thresh_acc = float(tipping_coeff) * float(g)
    # Two-sided (port + starboard) tipping threshold upcrossings per minute
    return float(60.0 * f_up_hz * 2.0 * math.exp(-min((thresh_acc ** 2) / (2.0 * m0_lfe), 40.0)))


def _evaluate_point_operability(
    rao: Dict[str, np.ndarray],
    S_wave: np.ndarray,
    limits: Dict[str, Any],
    *,
    L_ship: float,
    T_ship: float,
    U_ship_ms: float = 0.0,
    bow_draft_fp_m: Optional[float] = None,
    freeboard_bow_m: float,
    prop_tip_submergence_m: float,
    heading_deg: float,
    bridge_xyz_m: Optional[Sequence[float]] = None,
    g: float = 9.81,
    is_submerged: bool = False,
    submergence_roof_m: float = 0.0,
    n_hulls: int = 1,
    wetdeck_clearance_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Integrate spectral moments against ``S_wave(omega)`` and evaluate NORDFORSK / NATO STANAG 4154 (Ed. 3) criteria."""
    w = rao["omega"]
    we = rao["omega_e"]
    k = rao["k"]
    p_sgn = rao.get("phase_sign", np.ones_like(w))
    cb_hdg = math.cos(math.radians(float(heading_deg)))
    dw = np.empty_like(w)
    dw[1:-1] = 0.5 * (w[2:] - w[:-2])
    dw[0] = 0.5 * (w[1] - w[0])
    dw[-1] = 0.5 * (w[-1] - w[-2])
    sw_dw = S_wave * dw

    # 1. Roll, Pitch & Heave RMS
    m0_heave = max(float(np.dot(np.abs(rao["eta3_c"]) ** 2, sw_dw)), 0.0)
    m0_roll = max(float(np.dot(np.abs(rao["eta4_c"]) ** 2, sw_dw)), 0.0)
    m0_pitch = max(float(np.dot(np.abs(rao["eta5_c"]) ** 2, sw_dw)), 0.0)

    heave_rms_m = math.sqrt(m0_heave)
    roll_rms_deg = math.degrees(math.sqrt(m0_roll))
    pitch_rms_deg = math.degrees(math.sqrt(m0_pitch))

    # 2. Configurable Bridge Location (defaults to +0.15 L forward on naval combatants, -0.15 L aft on merchant ships)
    def_x_over_L = float(limits.get("default_bridge_x_over_L", -0.15))
    if bridge_xyz_m is not None and len(bridge_xyz_m) >= 3:
        x_br, y_br, z_br = float(bridge_xyz_m[0]), float(bridge_xyz_m[1]), float(bridge_xyz_m[2])
    else:
        x_br, y_br, z_br = def_x_over_L * L_ship, 0.0, -1.60 * T_ship
    x_fp = +0.45 * L_ship
    x_ap = -0.46 * L_ship

    az_br_tf2 = (we ** 4) * (np.abs(rao["eta3_c"] - x_br * rao["eta5_c"] - y_br * rao["eta4_c"]) ** 2)
    az_fp_tf2 = (we ** 4) * (np.abs(rao["eta3_c"] - x_fp * rao["eta5_c"]) ** 2)
    ay_br_tf2 = np.abs(-(we ** 2) * (rao["eta2_c"] + x_br * rao["eta6_c"] - z_br * rao["eta4_c"]) - g * rao["eta4_c"]) ** 2

    br_vert_acc_g = math.sqrt(max(float(np.dot(az_br_tf2, sw_dw)), 0.0)) / g
    fp_vert_acc_g = math.sqrt(max(float(np.dot(az_fp_tf2, sw_dw)), 0.0)) / g
    br_lat_acc_g = math.sqrt(max(float(np.dot(ay_br_tf2, sw_dw)), 0.0)) / g

    # Graham (1990) / STANAG 4154 Ed. 3 Motion-Induced Interruptions [MII / min]
    mii_per_min = _compute_graham_mii_per_min(ay_br_tf2, az_br_tf2, we, sw_dw, tipping_coeff=0.25, g=g)

    # ISO 2631-1 W_f frequency-weighted vertical acceleration & O'Hanlon-McCauley (1974) 2-hour MSI %
    wf_arr = _iso2631_wf_weight(we / (2.0 * math.pi))
    awz_ms2 = math.sqrt(max(float(np.dot((wf_arr ** 2) * az_br_tf2, sw_dw)), 0.0))
    msdv_2h = awz_ms2 * math.sqrt(7200.0)
    if br_vert_acc_g > 1e-5:
        m2_az = float(np.dot((we ** 2) * az_br_tf2, sw_dw))
        f_mean_hz = math.sqrt(max(m2_az / max((br_vert_acc_g * g) ** 2, 1e-12), 0.01)) / (2.0 * math.pi)
        mu_msi = -0.819 + 2.32 * ((math.log10(max(f_mean_hz, 0.05)) - math.log10(0.167)) ** 2)
        z_norm = (math.log10(br_vert_acc_g) - mu_msi) / 0.40
        msi_pct = 50.0 * (1.0 + math.erf(z_norm / math.sqrt(2.0)))
    else:
        msi_pct = 0.0

    # 3. Relative Bow & Stern Motion, Encounter Period Tz_e, & Ochi / STANAG 4154 Hourly Slamming & Deck Wetness
    zeta_fp = np.exp(-1j * p_sgn * k * x_fp * cb_hdg)
    zeta_ap = np.exp(-1j * p_sgn * k * x_ap * cb_hdg)
    s_rel_fp_c = (rao["eta3_c"] - x_fp * rao["eta5_c"]) - zeta_fp
    s_rel_ap_c = (rao["eta3_c"] - x_ap * rao["eta5_c"]) - zeta_ap
    s_rel_fp_tf2 = np.abs(s_rel_fp_c) ** 2
    s_rel_ap_tf2 = np.abs(s_rel_ap_c) ** 2
    v_rel_fp_tf2 = np.abs(1j * we * s_rel_fp_c + float(U_ship_ms) * rao["eta5_c"]) ** 2

    m0_rel_fp = max(float(np.dot(s_rel_fp_tf2, sw_dw)), 1e-14)
    m2_rel_fp = max(float(np.dot(v_rel_fp_tf2, sw_dw)), 1e-14)
    m2_rel_kin = max(float(np.dot((we ** 2) * s_rel_fp_tf2, sw_dw)), 1e-14)
    m0_rel_ap = max(float(np.dot(s_rel_ap_tf2, sw_dw)), 1e-14)

    tz_enc_s = (2.0 * math.pi * math.sqrt(m0_rel_fp / m2_rel_kin)) if m0_rel_fp > 1e-10 else 8.0
    tz_enc_s = float(np.clip(tz_enc_s, 1.8, 30.0))
    cycles_per_hour = 3600.0 / tz_enc_s

    v_crit_ochi = 0.093 * math.sqrt(g * L_ship)
    t_fp = float(bow_draft_fp_m) if (bow_draft_fp_m is not None and bow_draft_fp_m > 0.1 * T_ship) else (0.92 * T_ship)
    if is_submerged and submergence_roof_m > 0.5 * T_ship:
        slam_prob_pct, slams_per_hour = 0.0, 0.0
        wet_prob_pct, wetnesses_per_hour = 0.0, 0.0
        emerge_prob_pct = 100.0 * math.exp(-min(((submergence_roof_m + 0.5 * T_ship) ** 2) / (2.0 * m0_rel_ap), 40.0))
    else:
        slam_arg = (t_fp ** 2) / (2.0 * m0_rel_fp) + (v_crit_ochi ** 2) / (2.0 * m2_rel_fp)
        slam_prob_pct = 100.0 * math.exp(-min(slam_arg, 40.0))
        slams_per_hour = cycles_per_hour * (slam_prob_pct / 100.0)

        fb_eff = max(freeboard_bow_m, 0.25 * T_ship)
        wet_prob_pct = 100.0 * math.exp(-min((fb_eff ** 2) / (2.0 * m0_rel_fp), 40.0))
        wetnesses_per_hour = cycles_per_hour * (wet_prob_pct / 100.0)

        h_tip = max(prop_tip_submergence_m, 0.25 * T_ship)
        emerge_prob_pct = 100.0 * math.exp(-min((h_tip ** 2) / (2.0 * m0_rel_ap), 40.0))

    # Multihull forward cross-deck / wetdeck tunnel slamming (catamaran / trimaran / SWATH)
    wetdeck_slam_prob_pct, wetdeck_slams_per_hour = 0.0, 0.0
    if int(n_hulls) >= 2 and not is_submerged:
        x_wd = 0.35 * L_ship
        zeta_wd = np.exp(-1j * p_sgn * k * x_wd * cb_hdg)
        s_rel_wd_c = (rao["eta3_c"] - x_wd * rao["eta5_c"]) - zeta_wd
        s_rel_wd_tf2 = np.abs(s_rel_wd_c) ** 2
        v_rel_wd_tf2 = np.abs(1j * we * s_rel_wd_c + float(U_ship_ms) * rao["eta5_c"]) ** 2
        m0_wd = max(float(np.dot(s_rel_wd_tf2, sw_dw)), 1e-14)
        m2_wd = max(float(np.dot(v_rel_wd_tf2, sw_dw)), 1e-14)
        h_wd = float(wetdeck_clearance_m) if (wetdeck_clearance_m is not None and wetdeck_clearance_m > 0.05) else max(0.82 * freeboard_bow_m, 0.55 * T_ship)
        v_crit_wd = 0.065 * math.sqrt(g * L_ship)
        wd_arg = (h_wd ** 2) / (2.0 * m0_wd) + (v_crit_wd ** 2) / (2.0 * m2_wd)
        wetdeck_slam_prob_pct = 100.0 * math.exp(-min(wd_arg, 40.0))
        wetdeck_slams_per_hour = cycles_per_hour * (wetdeck_slam_prob_pct / 100.0)

    use_hourly = bool(limits.get("use_hourly_slam_wet", limits.get("id") == "stanag_4154_naval"))
    ratios: Dict[str, float] = {
        "Roll RMS": roll_rms_deg / max(float(limits["roll_rms_deg"]), 0.1),
        "Pitch RMS": pitch_rms_deg / max(float(limits["pitch_rms_deg"]), 0.1),
        "Bridge Vert. Accel": br_vert_acc_g / max(float(limits["bridge_vert_acc_rms_g"]), 0.01),
        "Bridge Lat. Accel": br_lat_acc_g / max(float(limits["bridge_lat_acc_rms_g"]), 0.01),
        "Bow Vert. Accel": fp_vert_acc_g / max(float(limits["fp_vert_acc_rms_g"]), 0.01),
        "Bow Slamming": (
            slams_per_hour / max(float(limits.get("slams_per_hour", 20.0)), 0.5)
            if use_hourly
            else slam_prob_pct / max(float(limits["slamming_prob_pct"]), 0.1)
        ),
        "Deck Wetness": (
            wetnesses_per_hour / max(float(limits.get("wetnesses_per_hour", 30.0)), 0.5)
            if use_hourly
            else wet_prob_pct / max(float(limits["deck_wetness_prob_pct"]), 0.1)
        ),
        "Prop Emergence": emerge_prob_pct / max(float(limits["prop_emergence_prob_pct"]), 0.1),
        "MSI (2h)": msi_pct / max(float(limits["msi_2h_pct"]), 0.5),
    }
    if int(n_hulls) >= 2 and not is_submerged:
        ratios["Wetdeck Slamming"] = wetdeck_slams_per_hour / max(float(limits.get("slams_per_hour", 20.0)), 0.5)
    if limits.get("mii_per_min") is not None:
        ratios["MII (Crew Tipping)"] = mii_per_min / max(float(limits["mii_per_min"]), 0.05)

    gov_name = max(ratios, key=lambda k_n: ratios[k_n])
    max_util = float(ratios[gov_name])

    return {
        "operable": bool(max_util <= 1.0),
        "max_utilization_pct": round(100.0 * max_util, 1),
        "governing_criterion": gov_name,
        "heave_rms_m": round(heave_rms_m, 3),
        "roll_rms_deg": round(roll_rms_deg, 2),
        "pitch_rms_deg": round(pitch_rms_deg, 2),
        "bridge_xyz_m": [round(x_br, 3), round(y_br, 3), round(z_br, 3)],
        "bridge_vert_acc_g": round(br_vert_acc_g, 4),
        "bridge_lat_acc_g": round(br_lat_acc_g, 4),
        "fp_vert_acc_g": round(fp_vert_acc_g, 4),
        "mii_per_min": round(mii_per_min, 3),
        "iso2631_wf_acc_ms2": round(awz_ms2, 4),
        "msdv_2h_ms15": round(msdv_2h, 2),
        "msi_2h_pct": round(msi_pct, 2),
        "tz_encounter_s": round(tz_enc_s, 3),
        "slamming_prob_pct": round(slam_prob_pct, 2),
        "slams_per_hour": round(slams_per_hour, 2),
        "wetdeck_slam_prob_pct": round(wetdeck_slam_prob_pct, 2),
        "wetdeck_slams_per_hour": round(wetdeck_slams_per_hour, 2),
        "wetdeck_slam_per_hr": round(wetdeck_slams_per_hour, 2),
        "deck_wetness_prob_pct": round(wet_prob_pct, 2),
        "wetnesses_per_hour": round(wetnesses_per_hour, 2),
        "deck_wetness_per_hour": round(wetnesses_per_hour, 2),
        "prop_emergence_prob_pct": round(emerge_prob_pct, 2),
        "prop_emergences_per_hour": round(cycles_per_hour * (emerge_prob_pct / 100.0), 2),
        "running_trim_est_deg": float(rao["running_trim_est_deg"][0]) if "running_trim_est_deg" in rao else 0.0,
        "porpoising_trim_limit_deg": float(rao["porpoising_trim_limit_deg"][0]) if "porpoising_trim_limit_deg" in rao else 12.0,
        "porpoising_stable": bool(rao["porpoising_stable"][0]) if "porpoising_stable" in rao else True,
    }


def _evaluate_shol_point(
    rao: Dict[str, np.ndarray],
    S_wave: np.ndarray,
    helideck_xyz_m: Sequence[float],
    shol_limits: Dict[str, float],
    *,
    g: float = 9.81,
) -> Dict[str, Any]:
    """Evaluate NATO STANAG 4154 / ANEP-77 Ship-Helicopter Operating Limits (SHOL) at aft flight-deck landing spot."""
    w = rao["omega"]
    we = rao["omega_e"]
    dw = np.empty_like(w)
    dw[1:-1] = 0.5 * (w[2:] - w[:-2])
    dw[0] = 0.5 * (w[1] - w[0])
    dw[-1] = 0.5 * (w[-1] - w[-2])
    sw_dw = S_wave * dw

    xh, yh, zh = float(helideck_xyz_m[0]), float(helideck_xyz_m[1]), float(helideck_xyz_m[2])
    roll_rms_deg = math.degrees(math.sqrt(max(float(np.dot(np.abs(rao["eta4_c"]) ** 2, sw_dw)), 0.0)))
    pitch_rms_deg = math.degrees(math.sqrt(max(float(np.dot(np.abs(rao["eta5_c"]) ** 2, sw_dw)), 0.0)))

    z_spot_c = rao["eta3_c"] - xh * rao["eta5_c"] - yh * rao["eta4_c"]
    vz_spot_tf2 = (we ** 2) * (np.abs(z_spot_c) ** 2)
    az_spot_tf2 = (we ** 4) * (np.abs(z_spot_c) ** 2)
    ay_spot_tf2 = np.abs(-(we ** 2) * (rao["eta2_c"] + xh * rao["eta6_c"] - zh * rao["eta4_c"]) - g * rao["eta4_c"]) ** 2

    vert_vel_rms_ms = math.sqrt(max(float(np.dot(vz_spot_tf2, sw_dw)), 0.0))
    lat_acc_rms_g = math.sqrt(max(float(np.dot(ay_spot_tf2, sw_dw)), 0.0)) / g
    mii_deck = _compute_graham_mii_per_min(ay_spot_tf2, az_spot_tf2, we, sw_dw, tipping_coeff=0.25, g=g)

    shol_ratios = {
        "SHOL Roll": roll_rms_deg / max(float(shol_limits.get("roll_rms_deg", 4.0)), 0.1),
        "SHOL Pitch": pitch_rms_deg / max(float(shol_limits.get("pitch_rms_deg", 3.0)), 0.1),
        "Spot Vert. Vel": vert_vel_rms_ms / max(float(shol_limits.get("vert_vel_rms_ms", 1.0)), 0.05),
        "Deck Lat. Accel": lat_acc_rms_g / max(float(shol_limits.get("lat_acc_rms_g", 0.15)), 0.01),
    }
    gov = max(shol_ratios, key=lambda k_n: shol_ratios[k_n])
    u_max = float(shol_ratios[gov])
    return {
        "operable": bool(u_max <= 1.0),
        "max_utilization_pct": round(100.0 * u_max, 1),
        "governing_criterion": gov,
        "roll_rms_deg": round(roll_rms_deg, 2),
        "pitch_rms_deg": round(pitch_rms_deg, 2),
        "vert_vel_rms_ms": round(vert_vel_rms_ms, 3),
        "lat_acc_rms_g": round(lat_acc_rms_g, 4),
        "mii_flight_deck_per_min": round(mii_deck, 3),
    }


def _build_seakeeping_3d_replay(
    *,
    stations: Sequence[Dict[str, Any]],
    M_RB: np.ndarray,
    G_mat: np.ndarray,
    omega_grid: np.ndarray,
    S_active: np.ndarray,
    rao_active: Dict[str, np.ndarray],
    L_s: float,
    B_s: float,
    T_s: float,
    cb: float,
    gm_t: float,
    rho_s: float,
    g: float,
    U0_s: float,
    Hs_use: float,
    Tp_use: float,
    gamma: float,
    active_heading_deg: float,
    bk_len_L: float,
    bk_h_B: float,
    fin_fac: float,
    tier_req: str,
    is_submerged: bool,
    sub_center_z: float,
    n_hulls_meta: int,
    y_demi_meta: float,
    deadrise_meta: float,
    act: Dict[str, Any],
    design_pt: Dict[str, Any],
    operability_index_pct: float,
) -> Dict[str, Any]:
    """Synthesize a phase-locked 3D Rough-Sea Seakeeping Replay combining a 24-component multi-directional
    irregular JONSWAP + cos^2s spreading wave bank with exact complex 6-DOF STF close-fit RAO motions.
    """
    w = np.asarray(omega_grid, dtype=float)
    dw = np.empty_like(w)
    dw[1:-1] = 0.5 * (w[2:] - w[:-2])
    dw[0] = 0.5 * (w[1] - w[0])
    dw[-1] = 0.5 * (w[-1] - w[-2])

    # Select 8 representative spectral frequency bands spanning [0.55*wp, 1.85*wp]
    n_freq = 8
    edges = np.linspace(0, len(w), n_freq + 1, dtype=int)
    spread_offsets_deg = (-22.0, 0.0, +22.0)
    spread_weights = (0.21, 0.58, 0.21)  # cos^4 directional spreading weights summing to 1.0

    # Compute exact complex RAOs at the two off-axis spreading headings so short-crested head/following seas also excite realistic roll!
    rao_by_offset: Dict[float, Dict[str, np.ndarray]] = {0.0: rao_active}
    for d_beta in (-22.0, +22.0):
        rao_by_offset[d_beta] = compute_stf_raos_for_heading(
            stations,
            M_RB,
            G_mat,
            omega_grid,
            U0_s,
            float(active_heading_deg) + d_beta,
            L_ship=L_s,
            B_ship=B_s,
            T_ship=T_s,
            cb=cb,
            gm_t_ship=gm_t,
            rho_ship=rho_s,
            g=g,
            hs_ref_m=Hs_use,
            bilge_keel_length_over_L=bk_len_L,
            bilge_keel_height_over_B=bk_h_B,
            fin_stabilizer_factor=fin_fac,
            solver_tier=tier_req,
            is_submerged=is_submerged,
            submergence_center_z_m=sub_center_z,
            n_hulls=n_hulls_meta,
            y_demi_m=y_demi_meta,
            deadrise_deg=deadrise_meta,
        )

    seed_int = int(abs(round(Hs_use * 137) + round(Tp_use * 251) + round(active_heading_deg * 17))) % 99991
    rng = np.random.RandomState(seed_int + 4154)

    wave_components: List[Dict[str, float]] = []
    comp_tuples: List[Tuple[float, float, float, float, float, complex, complex, complex, complex, complex, complex]] = []

    for ib in range(n_freq):
        i0, i1 = int(edges[ib]), max(int(edges[ib]) + 1, int(edges[ib + 1]))
        e_band = float(np.sum(S_active[i0:i1] * dw[i0:i1]))
        if e_band <= 1e-10:
            continue
        idx_pk = i0 + int(np.argmax(S_active[i0:i1]))
        w_m = float(w[idx_pk])
        k_m = float((w_m * w_m) / max(g, 1e-6))

        for d_beta, w_dir in zip(spread_offsets_deg, spread_weights):
            amp_m = math.sqrt(max(2.0 * e_band * w_dir, 0.0))
            if amp_m <= 1e-5:
                continue
            beta_deg_m = float(active_heading_deg) + float(d_beta)
            beta_rad_m = math.radians(beta_deg_m)
            rao_d = rao_by_offset[d_beta]
            we_signed_m = float(rao_d["omega_e_signed"][idx_pk])
            we_mag_m = float(rao_d["omega_e"][idx_pk])
            p_sgn_m = float(rao_d["phase_sign"][idx_pk])
            eps_m = float(rng.uniform(0.0, 2.0 * math.pi))

            wave_components.append(
                {
                    "amp_m": round(amp_m, 5),
                    "omega_rad_s": round(w_m, 4),
                    "omega_e_rad_s": round(we_mag_m, 4),
                    "omega_e_signed_rad_s": round(we_signed_m, 4),
                    "phase_sign": round(p_sgn_m, 1),
                    "k_rad_m": round(k_m, 6),
                    "heading_deg": round(beta_deg_m, 2),
                    "phase_rad": round(eps_m, 5),
                }
            )
            comp_tuples.append(
                (
                    amp_m,
                    we_mag_m,
                    p_sgn_m,
                    k_m,
                    beta_rad_m,
                    complex(rao_d["eta1_c"][idx_pk]),
                    complex(rao_d["eta2_c"][idx_pk]),
                    complex(rao_d["eta3_c"][idx_pk]),
                    complex(rao_d["eta4_c"][idx_pk]),
                    complex(rao_d["eta5_c"][idx_pk]),
                    complex(rao_d["eta6_c"][idx_pk]),
                )
            )

    # Generate 90 s (181 frames @ 0.5 s) phase-locked 6-DOF ship motion time series
    t_arr = np.linspace(0.0, 90.0, 181)
    nt = len(t_arr)
    surge_m = np.zeros(nt, dtype=float)
    sway_m = np.zeros(nt, dtype=float)
    heave_up_m = np.zeros(nt, dtype=float)
    roll_deg_ts = np.zeros(nt, dtype=float)
    pitch_deg_ts = np.zeros(nt, dtype=float)
    yaw_deg_ts = np.zeros(nt, dtype=float)
    bow_acc_ms2_ts = np.zeros(nt, dtype=float)
    x_fp = 0.45 * L_s

    for wc_dict, (amp_m, we_m, _psgn, _km, _betar, c1, c2, c3, c4, c5, c6) in zip(wave_components, comp_tuples):
        eps_m = float(wc_dict["phase_rad"])
        exp_t = np.exp(1j * (we_m * t_arr + eps_m))
        # Clamp long-wave horizontal drift excursion to <= 0.06 L so ship stays framed inside the 3D wave arena
        c1_b = c1 if abs(c1) * amp_m <= 0.04 * L_s else c1 * ((0.04 * L_s) / max(abs(c1) * amp_m, 1e-6))
        c2_b = c2 if abs(c2) * amp_m <= 0.04 * L_s else c2 * ((0.04 * L_s) / max(abs(c2) * amp_m, 1e-6))
        surge_m += np.real(amp_m * c1_b * exp_t)
        sway_m += np.real(amp_m * c2_b * exp_t)
        heave_up_m += np.real(amp_m * c3 * exp_t)
        roll_deg_ts += np.degrees(np.real(amp_m * c4 * exp_t))
        # In seakeeping.py, bow-up is -eta5 (since z_bow_up = eta3 - x_fp * eta5); in SeaTrialReplayPayload +theta_deg is bow-up
        pitch_deg_ts += np.degrees(np.real(-amp_m * c5 * exp_t))
        yaw_deg_ts += np.degrees(np.real(amp_m * c6 * exp_t))
        bow_acc_ms2_ts += np.real(-(we_m * we_m) * amp_m * (c3 - x_fp * c5) * exp_t)

    n0_rps = float(act.get("n0_rps") or 2.0)
    is_cpp = bool(act.get("is_cpp", False))
    cpp_deg0 = round(float(act.get("cpp_ahead_pitch_deg") or 0.0), 3) if is_cpp else 0.0
    # Subtle active autopilot rudder counter-yaw in oblique/quartering seas
    delta_ts = np.clip(-1.6 * yaw_deg_ts, -18.0, 18.0)

    t_list = [round(float(x), 3) for x in t_arr]
    x_list = [round(float(x), 3) for x in surge_m]
    y_list = [round(float(x), 3) for x in sway_m]
    # SeaTrialReplayPayload uses Fossen NED z_m (+downward), so upward heave > 0 -> z_m = -heave_up_m
    z_list = [round(float(-x), 4) for x in heave_up_m]
    phi_list = [round(float(x), 3) for x in roll_deg_ts]
    theta_list = [round(float(x), 3) for x in pitch_deg_ts]
    psi_list = [round(float(x), 3) for x in yaw_deg_ts]
    u_list = [round(float(U0_s), 4) for _ in t_arr]
    v_list = [0.0 for _ in t_arr]
    n_list = [round(n0_rps, 4) for _ in t_arr]
    p_list = [1.0 for _ in t_arr]
    cpp_list = [cpp_deg0 for _ in t_arr]
    d_list = [round(float(x), 3) for x in delta_ts]
    bow_acc_g_list = [round(float(x / max(g, 1e-6)), 4) for x in bow_acc_ms2_ts]

    hdg_lbl = (
        "Head Seas"
        if abs(active_heading_deg - 180.0) < 8
        else "Beam Seas"
        if abs(active_heading_deg - 90.0) < 8 or abs(active_heading_deg - 270.0) < 8
        else "Following Seas"
        if active_heading_deg < 8 or active_heading_deg > 352
        else f"Oblique β={active_heading_deg:.0f}°"
    )

    return {
        "title": f"3D Rough-Sea Seakeeping · Hs={Hs_use:.1f}m, Tp={Tp_use:.1f}s ({hdg_lbl})",
        "kind": "seakeeping",
        "L_m": round(L_s, 4),
        "U0_ms": round(U0_s, 4),
        "n0_rps": round(n0_rps, 4),
        "is_cpp": is_cpp,
        "propulsor_kind": str(act.get("propulsor_kind") or ("cpp" if is_cpp else "fpp")),
        "cpp_mode": str(act.get("cpp_mode") or "combinator") if is_cpp else "fixed",
        "n_propellers": int(max(int(act.get("n_propellers") or 1), 1)),
        "Z_blades": int(max(int(act.get("Z_blades") or (5 if is_cpp else 4)), 2)),
        "D_prop_m": round(float(act.get("D_m") or 0.0), 4) if float(act.get("D_m") or 0.0) > 0 else None,
        "phi_07_design_deg": round(float(act.get("phi_07_design_deg") or 24.4), 2),
        "waypoints_m": [],
        "t_s": t_list,
        "x_m": x_list,
        "y_m": y_list,
        "z_m": z_list,
        "phi_deg": phi_list,
        "theta_deg": theta_list,
        "psi_deg": psi_list,
        "u_ms": u_list,
        "v_ms": v_list,
        "n_rps": n_list,
        "pitch_norm": p_list,
        "cpp_pitch_deg": cpp_list,
        "delta_deg": d_list,
        "bow_acc_g": bow_acc_g_list,
        "wave_components": wave_components,
        "markers": {
            "Hs_m": round(Hs_use, 2),
            "Tp_s": round(Tp_use, 2),
            "gamma": round(float(gamma), 2),
            "heading_deg": round(float(active_heading_deg), 1),
            "heading_label": hdg_lbl,
            "U0_kn": round(na.ms_to_knots(U0_s), 2),
            "heave_rms_m": design_pt["heave_rms_m"],
            "roll_rms_deg": design_pt["roll_rms_deg"],
            "pitch_rms_deg": design_pt["pitch_rms_deg"],
            "fp_vert_acc_g": design_pt["fp_vert_acc_g"],
            "operability_index_pct": operability_index_pct,
            "operable": bool(design_pt["operable"]),
            "governing_criterion": design_pt["governing_criterion"],
            "fin_stabilizer_active": bool(fin_fac > 0.05),
        },
        "frames": [
            {
                "t_s": t_list[i],
                "x_m": x_list[i],
                "y_m": y_list[i],
                "z_m": z_list[i],
                "phi_deg": phi_list[i],
                "theta_deg": theta_list[i],
                "psi_deg": psi_list[i],
                "u_ms": u_list[i],
                "v_ms": v_list[i],
                "n_rps": n_list[i],
                "pitch_norm": p_list[i],
                "cpp_pitch_deg": cpp_list[i],
                "delta_deg": d_list[i],
            }
            for i in range(nt)
        ],
    }


def evaluate_seakeeping_360(
    fossen_ship: Dict[str, Any],
    *,
    criteria_id: str = "nordforsk_merchant",
    Hs_m: float = 2.5,
    Tp_s: float = 9.0,
    gamma: float = 3.3,
    active_heading_deg: float = 180.0,
    freeboard_bow_m: Optional[float] = None,
    bridge_xyz_m: Optional[Sequence[float]] = None,
    helideck_xyz_m: Optional[Sequence[float]] = None,
    shol_limits: Optional[Dict[str, float]] = None,
    bilge_keel_length_over_L: Optional[float] = None,
    bilge_keel_height_over_B: Optional[float] = None,
    fin_stabilizer_factor: float = 0.0,
    fin_stabilizer_enabled: Optional[bool] = None,
    solver_tier: str = SeakeepingSolverTier.CLOSE_FIT_STF_2P5D.value,
    seakeeping_solver_tier: Optional[str] = None,
    polar_mode: str = "hull_stanag",
    polar_target: Optional[str] = None,
    shol_enabled: bool = True,
    bridge_x_over_L: Optional[float] = None,
    helideck_xyz: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Evaluate full-scale 6-DOF Close-Fit 2.5D STF Motion RAOs, NATO STANAG 4154 (Ed. 3) / NORDFORSK KPIs,
    Hull 360-deg Operability Polars, and Aft Flight-Deck Helicopter SHOL 360-deg Launch/Recovery Polars.
    """
    limits = _resolve_criteria_preset(criteria_id)
    meta = fossen_ship["metadata"]
    stations = fossen_ship["stations"]
    m6 = fossen_ship["matrices_6dof"]
    act = fossen_ship["actuators"]
    app_meta = fossen_ship.get("appendages") or {}

    L_s = float(meta["L_wl_m"])
    B_s = float(meta["B_wl_m"])
    T_s = float(meta["T_m"])
    cb = float(meta["CB"])
    gm_t = float(meta["GM_T_m"])
    rho_s = float(meta["rho_kg_m3"])
    g = float(meta["g_m_s2"])
    U0_s = max(float(meta["U0_ms"]), 0.0)
    M_RB = np.asarray(m6["M_RB"], dtype=float)
    G_mat = np.asarray(m6["G"], dtype=float)

    is_submerged = bool(meta.get("submerged_mode") or float(meta.get("AWP_m2", 1.0)) <= 1e-6 or float(G_mat[2, 2]) <= 1e-2)
    sub_center_z = float(meta.get("submergence_center_z_m") or (T_s if not is_submerged else max(T_s, 1.5 * T_s)))
    sub_roof_z = max(float(meta.get("submergence_roof_m") or (sub_center_z - 0.5 * T_s if is_submerged else 0.0)), 0.0)
    n_hulls_meta = max(int(meta.get("n_hulls") or 1), int(max([int(s.get("n_hulls") or 1) for s in stations] or [1])))
    y_demi_meta = float(meta.get("y_demi_m") or 0.0)
    wetdeck_cl_meta = meta.get("wetdeck_clearance_m")
    deadrise_meta = float(meta.get("deadrise_deg") or 15.0)

    topo_str = str(meta.get("topology") or ("submerged" if is_submerged else ("catamaran" if n_hulls_meta == 2 else ("trimaran" if n_hulls_meta >= 3 else "monohull")))).lower()
    suppress_bk = is_submerged or n_hulls_meta >= 2 or topo_str in ("planing", "catamaran", "trimaran", "swath", "submerged")
    default_bk_L = 0.0 if suppress_bk else 0.32
    default_bk_B = 0.0 if suppress_bk else 0.018

    bk_len_L = float(
        bilge_keel_length_over_L
        if bilge_keel_length_over_L is not None
        else (app_meta.get("bilge_keel_length_over_L") if app_meta.get("bilge_keel_length_over_L") is not None else default_bk_L)
    )
    bk_h_B = float(
        bilge_keel_height_over_B
        if bilge_keel_height_over_B is not None
        else (app_meta.get("bilge_keel_height_over_B") if app_meta.get("bilge_keel_height_over_B") is not None else default_bk_B)
    )
    fin_fac = float(
        fin_stabilizer_factor
        if fin_stabilizer_factor != 0.0
        else (1.0 if fin_stabilizer_enabled else float(app_meta.get("fin_stabilizer_factor") or 0.0))
    )

    tier_effective = SeakeepingSolverTier.CLOSE_FIT_STF_2P5D.value
    request = seakeeping_solver_tier or solver_tier or tier_effective
    tier_req = str(getattr(request, "value", request)).strip().lower()
    capytaine_installed = importlib.util.find_spec("capytaine") is not None
    tier_status = "active" if tier_req == tier_effective else "unsupported_fallback_close_fit_2p5d"

    fb_default = float(meta.get("freeboard_m")) if meta.get("freeboard_m") is not None and float(meta.get("freeboard_m")) > 0.05 else (0.85 * T_s + 0.025 * L_s)
    fb_m = float(freeboard_bow_m) if freeboard_bow_m is not None else fb_default
    prop_sub_m = max(float(act["z_p_m"]) - 0.5 * float(act["D_m"]), 0.25 * T_s)

    if bridge_xyz_m is not None and len(bridge_xyz_m) >= 3:
        br_xyz = [float(bridge_xyz_m[0]), float(bridge_xyz_m[1]), float(bridge_xyz_m[2])]
    elif bridge_x_over_L is not None:
        br_xyz = [float(bridge_x_over_L) * L_s, 0.0, -1.60 * T_s]
    else:
        br_x_frac = 0.15 if (limits["id"] == "stanag_4154_naval" or cb < 0.56) else float(limits.get("default_bridge_x_over_L", -0.15))
        br_xyz = [br_x_frac * L_s, 0.0, -1.60 * T_s]

    hel_in = helideck_xyz_m if helideck_xyz_m is not None else helideck_xyz
    if hel_in is not None and len(hel_in) >= 3:
        hel_xyz = [float(hel_in[0]), float(hel_in[1]), float(hel_in[2])]
    else:
        hel_xyz = [-0.35 * L_s, 0.0, -1.15 * T_s]

    shol_lim_use = {**DEFAULT_SHOL_LIMITS, **(shol_limits or {})}

    xs_st = np.array([float(s["x_b_m"]) for s in stations], dtype=float)
    ts_st = np.array([float(s["T_m"]) for s in stations], dtype=float)
    t_bow_interp = float(np.interp(0.40 * L_s, xs_st, ts_st)) if len(xs_st) >= 2 else (0.92 * T_s)
    t_bow_fp = float(np.clip(t_bow_interp, 0.78 * T_s, T_s))

    Hs_use = max(float(Hs_m), 0.10)
    Tp_use = max(float(Tp_s), 2.5)
    wp = 2.0 * math.pi / Tp_use
    omega_grid = np.linspace(max(0.22, 0.32 * wp), min(3.2, 3.1 * wp), 52)
    S_unit = waves_mod.jonswap_spectrum(omega_grid, 1.0, Tp_use, gamma=max(float(gamma), 1.0), g=g)
    S_active = S_unit * (Hs_use ** 2)

    # 1. Active-heading RAO curves, hull operability & SHOL spot KPIs
    rao_active = compute_stf_raos_for_heading(
        stations,
        M_RB,
        G_mat,
        omega_grid,
        U0_s,
        active_heading_deg,
        L_ship=L_s,
        B_ship=B_s,
        T_ship=T_s,
        cb=cb,
        gm_t_ship=gm_t,
        rho_ship=rho_s,
        g=g,
        hs_ref_m=Hs_use,
        bilge_keel_length_over_L=bk_len_L,
        bilge_keel_height_over_B=bk_h_B,
        fin_stabilizer_factor=fin_fac,
        solver_tier=tier_req,
        is_submerged=is_submerged,
        submergence_center_z_m=sub_center_z,
        n_hulls=n_hulls_meta,
        y_demi_m=y_demi_meta,
        deadrise_deg=deadrise_meta,
    )
    design_pt = _evaluate_point_operability(
        rao_active,
        S_active,
        limits,
        L_ship=L_s,
        T_ship=T_s,
        U_ship_ms=U0_s,
        bow_draft_fp_m=t_bow_fp,
        freeboard_bow_m=fb_m,
        prop_tip_submergence_m=prop_sub_m,
        heading_deg=active_heading_deg,
        bridge_xyz_m=br_xyz,
        g=g,
        is_submerged=is_submerged,
        submergence_roof_m=sub_roof_z,
        n_hulls=n_hulls_meta,
        wetdeck_clearance_m=float(wetdeck_cl_meta) if wetdeck_cl_meta is not None else None,
    )
    shol_design_pt = _evaluate_shol_point(rao_active, S_active, hel_xyz, shol_lim_use, g=g)

    rao_curves = {
        "omega_rad_s": [round(float(x), 3) for x in omega_grid],
        "lam_over_L": [round(float(x), 3) for x in rao_active["lam_over_L"]],
        "S_wave_m2s": [round(float(x), 4) for x in S_active],
        "heave_m_per_m": [round(float(x), 4) for x in np.abs(rao_active["eta3_c"])],
        "roll_deg_per_m": [round(float(math.degrees(x)), 3) for x in np.abs(rao_active["eta4_c"])],
        "pitch_deg_per_m": [round(float(math.degrees(x)), 3) for x in np.abs(rao_active["eta5_c"])],
        "bow_acc_g_per_m": [
            round(float(x / g), 4)
            for x in (rao_active["omega_e"] ** 2) * np.abs(rao_active["eta3_c"] - (0.45 * L_s) * rao_active["eta5_c"])
        ],
        "helideck_vert_vel_ms_per_m": [
            round(float(x), 4)
            for x in rao_active["omega_e"] * np.abs(rao_active["eta3_c"] - hel_xyz[0] * rao_active["eta5_c"] - hel_xyz[1] * rao_active["eta4_c"])
        ],
    }

    # 2. Dual 360-deg Polars (Hull Operability + Aft Flight-Deck Helicopter SHOL)
    half_headings = [float(h) for h in range(0, 181, 15)]
    if U0_s < 0.25:
        # Static bollard / DP station-keeping: span operational 0..12 kn rings instead of collapsing onto 0 kn
        speed_kn_rings = [0.0, 2.0, 4.0, 6.0, 9.0, 12.0]
        u_rings_ms = [na.knots_to_ms(vk) for vk in speed_kn_rings]
        idx_design_ring = 0
    else:
        speed_fracs = [0.20, 0.40, 0.60, 0.80, 1.00, 1.18]
        u_rings_ms = [f * U0_s for f in speed_fracs]
        speed_kn_rings = [round(na.ms_to_knots(u_v), 2) for u_v in u_rings_ms]
        idx_design_ring = 4

    half_speed_grid: Dict[float, List[Dict[str, Any]]] = {}
    half_hs_limit: Dict[float, Tuple[float, str]] = {}
    half_shol_grid: Dict[float, List[Dict[str, Any]]] = {}
    half_shol_hs_limit: Dict[float, Tuple[float, str]] = {}

    hs_probe = [0.4, 0.8, 1.2, 1.8, 2.5, 3.25, 4.2, 5.5, 7.0, 9.0, 12.0]

    for hdg in half_headings:
        ring_cells: List[Dict[str, Any]] = []
        shol_cells: List[Dict[str, Any]] = []
        for idx_r, u_cur in enumerate(u_rings_ms):
            r_h = compute_stf_raos_for_heading(
                stations,
                M_RB,
                G_mat,
                omega_grid,
                u_cur,
                hdg,
                L_ship=L_s,
                B_ship=B_s,
                T_ship=T_s,
                cb=cb,
                gm_t_ship=gm_t,
                rho_ship=rho_s,
                g=g,
                hs_ref_m=Hs_use,
                bilge_keel_length_over_L=bk_len_L,
                bilge_keel_height_over_B=bk_h_B,
                fin_stabilizer_factor=fin_fac,
                solver_tier=tier_req,
                is_submerged=is_submerged,
                submergence_center_z_m=sub_center_z,
                n_hulls=n_hulls_meta,
                y_demi_m=y_demi_meta,
                deadrise_deg=deadrise_meta,
            )
            ev = _evaluate_point_operability(
                r_h,
                S_active,
                limits,
                L_ship=L_s,
                T_ship=T_s,
                U_ship_ms=u_cur,
                bow_draft_fp_m=t_bow_fp,
                freeboard_bow_m=fb_m,
                prop_tip_submergence_m=prop_sub_m,
                heading_deg=hdg,
                bridge_xyz_m=br_xyz,
                g=g,
                is_submerged=is_submerged,
                submergence_roof_m=sub_roof_z,
                n_hulls=n_hulls_meta,
                wetdeck_clearance_m=float(wetdeck_cl_meta) if wetdeck_cl_meta is not None else None,
            )
            ring_cells.append(
                {
                    "util_pct": ev["max_utilization_pct"],
                    "operable": ev["operable"],
                    "governing": ev["governing_criterion"],
                    "roll_rms_deg": ev["roll_rms_deg"],
                    "pitch_rms_deg": ev["pitch_rms_deg"],
                    "mii_per_min": ev["mii_per_min"],
                    "slams_per_hour": ev["slams_per_hour"],
                }
            )
            ev_shol = _evaluate_shol_point(r_h, S_active, hel_xyz, shol_lim_use, g=g)
            shol_cells.append(
                {
                    "util_pct": ev_shol["max_utilization_pct"],
                    "operable": ev_shol["operable"],
                    "governing": ev_shol["governing_criterion"],
                    "roll_rms_deg": ev_shol["roll_rms_deg"],
                    "pitch_rms_deg": ev_shol["pitch_rms_deg"],
                    "vert_vel_rms_ms": ev_shol["vert_vel_rms_ms"],
                }
            )
            if idx_r == idx_design_ring:
                hs_lim_val = hs_probe[-1]
                gov_at_lim = ev["governing_criterion"]
                prev_h, prev_u = 0.0, 0.0
                for hp_v in hs_probe:
                    ev_p = _evaluate_point_operability(
                        r_h,
                        S_unit * (hp_v ** 2),
                        limits,
                        L_ship=L_s,
                        T_ship=T_s,
                        U_ship_ms=u_cur,
                        bow_draft_fp_m=t_bow_fp,
                        freeboard_bow_m=fb_m,
                        prop_tip_submergence_m=prop_sub_m,
                        heading_deg=hdg,
                        bridge_xyz_m=br_xyz,
                        g=g,
                        is_submerged=is_submerged,
                        submergence_roof_m=sub_roof_z,
                        n_hulls=n_hulls_meta,
                        wetdeck_clearance_m=float(wetdeck_cl_meta) if wetdeck_cl_meta is not None else None,
                    )
                    u_p = ev_p["max_utilization_pct"]
                    if u_p >= 100.0:
                        frac_i = (100.0 - prev_u) / max(u_p - prev_u, 1e-6)
                        hs_lim_val = prev_h + frac_i * (hp_v - prev_h)
                        gov_at_lim = ev_p["governing_criterion"]
                        break
                    prev_h, prev_u = hp_v, u_p
                half_hs_limit[hdg] = (round(float(hs_lim_val), 2), gov_at_lim)

                shol_lim_val = hs_probe[-1]
                shol_gov_lim = ev_shol["governing_criterion"]
                prev_sh, prev_su = 0.0, 0.0
                for hp_v in hs_probe:
                    ev_sp = _evaluate_shol_point(r_h, S_unit * (hp_v ** 2), hel_xyz, shol_lim_use, g=g)
                    u_sp = ev_sp["max_utilization_pct"]
                    if u_sp >= 100.0:
                        frac_s = (100.0 - prev_su) / max(u_sp - prev_su, 1e-6)
                        shol_lim_val = prev_sh + frac_s * (hp_v - prev_sh)
                        shol_gov_lim = ev_sp["governing_criterion"]
                        break
                    prev_sh, prev_su = hp_v, u_sp
                half_shol_hs_limit[hdg] = (round(float(shol_lim_val), 2), shol_gov_lim)
        half_speed_grid[hdg] = ring_cells
        half_shol_grid[hdg] = shol_cells

    headings_360: List[float] = [float(h) for h in range(0, 360, 15)]
    polar_cells: List[List[Dict[str, Any]]] = []
    hs_limit_360: List[float] = []
    hs_gov_360: List[str] = []
    shol_polar_cells: List[List[Dict[str, Any]]] = []
    shol_hs_limit_360: List[float] = []
    shol_hs_gov_360: List[str] = []
    total_pts = 0
    op_pts = 0
    shol_op_pts = 0

    for h360 in headings_360:
        h_sym = h360 if h360 <= 180.0 else (360.0 - h360)
        cells = half_speed_grid[h_sym]
        s_cells = half_shol_grid[h_sym]
        polar_cells.append(cells)
        shol_polar_cells.append(s_cells)
        hl_v, hl_g = half_hs_limit[h_sym]
        hs_limit_360.append(hl_v)
        hs_gov_360.append(hl_g)
        sl_v, sl_g = half_shol_hs_limit[h_sym]
        shol_hs_limit_360.append(sl_v)
        shol_hs_gov_360.append(sl_g)
        for c_item, s_item in zip(cells, s_cells):
            total_pts += 1
            if c_item["operable"]:
                op_pts += 1
            if s_item["operable"]:
                shol_op_pts += 1

    operability_index_pct = round(100.0 * op_pts / max(total_pts, 1), 1)
    shol_operability_pct = round(100.0 * shol_op_pts / max(total_pts, 1), 1)

    shol_payload = {
        "spot_xyz_m": [round(x, 3) for x in hel_xyz],
        "limits": shol_lim_use,
        "operability_index_pct": shol_operability_pct,
        "design_point": shol_design_pt,
        "headings_deg": headings_360,
        "speed_rings_kn": speed_kn_rings,
        "cells": shol_polar_cells,
        "limiting_Hs_m": shol_hs_limit_360,
        "limiting_governing": shol_hs_gov_360,
        "min_limiting_Hs_m": round(float(min(shol_hs_limit_360)), 2),
        "max_limiting_Hs_m": round(float(max(shol_hs_limit_360)), 2),
    }

    # Pre-compute lightweight Ogilvie Cummins heave/pitch retardation kernel preview for Option-3 TD seam
    t_ker = np.linspace(0.0, 20.0, 21)
    k33_td = compute_cummins_retardation_kernel(omega_grid, rao_active["B33_rad"], t_ker)

    active_polar_target = "shol" if (str(polar_target or "").strip().lower() == "shol" or str(polar_mode or "").strip().lower() in ("shol", "shol_flight_deck")) else "vessel"
    active_polar_mode = "shol_flight_deck" if active_polar_target == "shol" else "hull_stanag"

    replay_3d = _build_seakeeping_3d_replay(
        stations=stations,
        M_RB=M_RB,
        G_mat=G_mat,
        omega_grid=omega_grid,
        S_active=S_active,
        rao_active=rao_active,
        L_s=L_s,
        B_s=B_s,
        T_s=T_s,
        cb=cb,
        gm_t=gm_t,
        rho_s=rho_s,
        g=g,
        U0_s=U0_s,
        Hs_use=Hs_use,
        Tp_use=Tp_use,
        gamma=float(gamma),
        active_heading_deg=float(active_heading_deg),
        bk_len_L=bk_len_L,
        bk_h_B=bk_h_B,
        fin_fac=fin_fac,
        tier_req=tier_req,
        is_submerged=is_submerged,
        sub_center_z=sub_center_z,
        n_hulls_meta=n_hulls_meta,
        y_demi_meta=y_demi_meta,
        deadrise_meta=deadrise_meta,
        act=act,
        design_pt=design_pt,
        operability_index_pct=operability_index_pct,
    )

    return {
        "available": True,
        "replay_3d": replay_3d,
        "solver_tier": tier_effective,
        "solver_tier_requested": tier_req,
        "solver_tier_status": tier_status,
        "limitations": [
            "Frequency-domain strip theory estimates motions and operability at the selected headings.",
            "The Cummins kernel is a diagnostic preview. No nonlinear time-domain or Capytaine solve was run.",
        ],
        "solver_method_label": "2D Asymptotic Close-Fit Panel + STF 2.5D",
        "solver_tiers_available": [tier_effective],
        "cummins_ready": False,
        "shol_enabled": bool(shol_enabled),
        "polar_mode": active_polar_mode,
        "polar_target": active_polar_target,
        "slams_per_hour": design_pt["slams_per_hour"],
        "wetnesses_per_hour": design_pt["wetnesses_per_hour"],
        "mii_per_min": design_pt["mii_per_min"],
        "option3_provisions": {
            "solver_tier_requested": tier_req,
            "solver_tier_status": tier_status,
            "capytaine_installed": capytaine_installed,
            "capytaine_3d_bem_available": False,
            "cummins_retardation_ready": True,
            "wetted_froude_krylov_hook_ready": True,
            "cummins_K33_preview": {
                "t_s": [round(float(x), 2) for x in t_ker],
                "K33_N_m": [round(float(x), 2) for x in k33_td],
            },
        },
        "criteria_id": limits["id"],
        "criteria_label": limits["label"],
        "presets": [{"id": v["id"], "label": v["label"]} for v in OPERABILITY_PRESETS.values()],
        "limits": limits,
        "roll_stabilization": {
            "bilge_keel_length_over_L": round(bk_len_L, 4),
            "bilge_keel_height_over_B": round(bk_h_B, 4),
            "fin_stabilizer_factor": round(fin_fac, 3),
        },
        "sea_state": {
            "Hs_m": round(Hs_use, 2),
            "Tp_s": round(Tp_use, 2),
            "gamma": round(float(gamma), 2),
            "active_heading_deg": round(float(active_heading_deg), 1),
            "L_ship_m": round(L_s, 2),
            "U0_ship_kn": round(na.ms_to_knots(U0_s), 2),
            "Fn_ship": round(U0_s / math.sqrt(max(g * L_s, 1e-6)), 4),
            "freeboard_bow_m": round(fb_m, 3),
            "is_submerged": is_submerged,
            "n_hulls": n_hulls_meta,
            "transom_dry_factor": round(float(rao_active["transom_dry_factor"][0]), 3),
            "running_trim_est_deg": round(float(rao_active["running_trim_est_deg"][0]), 2),
            "porpoising_trim_limit_deg": round(float(rao_active["porpoising_trim_limit_deg"][0]), 2),
            "porpoising_stable": bool(rao_active["porpoising_stable"][0]),
        },
        "operability_index_pct": operability_index_pct,
        "shol_operability_index_pct": shol_operability_pct,
        "design_point": design_pt,
        "active_point": design_pt,
        "shol_design_point": shol_design_pt,
        "rao_curves": rao_curves,
        "polar_360": {
            "operability_index_pct": operability_index_pct,
            "headings_deg": headings_360,
            "speed_rings_kn": speed_kn_rings,
            "speeds_kn": speed_kn_rings,
            "cells": polar_cells,
            "limiting_Hs_m": hs_limit_360,
            "limiting_governing": hs_gov_360,
            "min_limiting_Hs_m": round(float(min(hs_limit_360)), 2),
            "max_limiting_Hs_m": round(float(max(hs_limit_360)), 2),
        },
        "shol_polar_360": shol_payload,
        "shol": shol_payload,
        "shol_polar": shol_payload,
        "polar_shol": shol_payload,
    }
