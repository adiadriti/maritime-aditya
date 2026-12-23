"""
sections.py — Cylindrical hydrofoil synthesis (Inverse Eppler prescribed-rooftop, NACA 66 DTMB-modified + a=0.8,
and exact Wageningen B-series), 2D Hess-Smith panel solver coupled with Thwaites/Michel/Head boundary-layer
integration, and Brockett cavitation-bucket minimum-drag chord optimization.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

from .hub import build_monobloc_fpp_hub, build_spherical_cpp_hub, compound_root_fillet_radii
from .lifting_line import LiftingLineSolution, ittc78_hoerner_section_cd, structural_thickness_over_D
from .spec import (
    BladeDesignSpec,
    BladeGeometry,
    OperatingCondition,
    PropulsorKind,
    RadialStation,
    SectionMode,
)
from .wake_scaling import WakeField3D

G_ACCEL = 9.80665

# Exact 26-station Brockett (1966) *DTMB Report 2080* / Abbott & von Doenhoff NACA 66 (DTMB modified) half-thickness
# y_t / t_max (so max(y_t / t_max) == 0.5000 at xi = 0.45; leading-edge nose radius r_LE / c = 0.448 * (t/c)^2).
_NACA66_MOD_XI = np.array([
    0.0000, 0.0050, 0.0075, 0.0125, 0.0250, 0.0500, 0.0750, 0.1000, 0.1500,
    0.2000, 0.2500, 0.3000, 0.3500, 0.4000, 0.4500, 0.5000, 0.5500, 0.6000,
    0.6500, 0.7000, 0.7500, 0.8000, 0.8500, 0.9000, 0.9500, 1.0000,
], dtype=float)

_NACA66_MOD_YT_OVER_TMAX = np.array([
    0.0000, 0.0665, 0.0812, 0.1044, 0.1466, 0.2066, 0.2525, 0.2907, 0.3521,
    0.4000, 0.4363, 0.4637, 0.4832, 0.4952, 0.5000, 0.4962, 0.4846, 0.4653,
    0.4383, 0.4035, 0.3612, 0.3110, 0.2532, 0.1877, 0.1143, 0.0000,
], dtype=float)

# Spline in s = sqrt(xi) captures the exact analytical sqrt(xi) parabolic nose without LE slope oscillation!
_NACA66_SQRT_SPLINE = CubicSpline(np.sqrt(_NACA66_MOD_XI), _NACA66_MOD_YT_OVER_TMAX, bc_type=((1, 0.9465727653), "natural"))

# Oosterveld & van Oossanen (1975) Wageningen B-series radial outline & thickness tables
_BSERIES_XR = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], dtype=float)
_BSERIES_C1_Z4P = np.array([1.662, 1.882, 2.050, 2.152, 2.187, 2.144, 1.970, 1.582, 0.000], dtype=float)
_BSERIES_C1_Z3 = np.array([1.633, 1.832, 2.000, 2.120, 2.186, 2.168, 2.027, 1.657, 0.000], dtype=float)
_BSERIES_AR = np.array([0.0526, 0.0464, 0.0402, 0.0340, 0.0278, 0.0216, 0.0154, 0.0092, 0.0030], dtype=float)
_BSERIES_BR = np.array([0.0040, 0.0035, 0.0030, 0.0025, 0.0020, 0.0015, 0.0010, 0.0005, 0.0000], dtype=float)


def cosine_chord_grid(n_s: int = 81) -> np.ndarray:
    """Cosine-clustered non-dimensional chord coordinate ``xi in [0, 1]`` from LE (0) to TE (1)."""
    th = np.linspace(0.0, math.pi, int(n_s))
    return 0.5 * (1.0 - np.cos(th))


def naca66_dtmb_thickness(
    xi: np.ndarray,
    t_over_c: float,
    te_thickness_over_c: float = 0.004,
) -> np.ndarray:
    """Exact Brockett (1966) DTMB-modified NACA 66 half-thickness ``y_t(xi) / c`` with analytical ``sqrt(xi)``
    nose behaviour and finite anti-singing trailing-edge thickness ``t_TE / c``.
    """
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    s = np.sqrt(x)
    base_half = np.maximum(_NACA66_SQRT_SPLINE(s), 0.0)  # peaks at 0.5000 -> total thickness = t_over_c
    tc = max(float(t_over_c), 0.0)
    t_te = max(float(te_thickness_over_c), 0.0)
    # Add linear trailing-edge wedge smoothly while keeping exact max(2 * y_t) == t_over_c
    yt = tc * base_half * (1.0 - 0.5 * (t_te / max(tc, 1e-9)) * (x ** 1.5)) + 0.5 * t_te * x
    yt[0] = 0.0
    return yt


def naca00xx_thickness(xi: np.ndarray, t_over_c: float, sharp_te: bool = True) -> np.ndarray:
    """Analytical NACA 4-digit symmetrical half-thickness ``y_t(xi) / c`` (nose radius ``1.1019 * (t/c)^2``)."""
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    a4 = -0.1036 if sharp_te else -0.1015
    return 5.0 * float(t_over_c) * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * (x ** 2) + 0.2843 * (x ** 3) + a4 * (x ** 4)
    )


def naca_a_meanline(
    xi: np.ndarray,
    cl_design: float,
    a: float = 0.80,
    modified: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact analytical NACA ``a`` (and ``a=0.8 modified``) Glauert meanline ``(y_c/c, dy_c/dxi, alpha_ideal_rad)``."""
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    cli = float(cl_design)
    if abs(cli) < 1e-12:
        return np.zeros_like(x), np.zeros_like(x), 0.0

    if modified and abs(float(a) - 0.80) < 0.05:
        # Eckhardt & Morgan (1955) / Brockett NACA a=0.8 (modified): finite viscous TE load plateau
        return eppler_rooftop_meanline(x, cli, a_roof=0.80, xi_nose=0.008, recovery_exp=0.88)[:3]

    af = float(np.clip(a, 0.10, 0.98))
    if abs(1.0 - af) < 1e-6:
        # NACA a=1.0 uniform load limit
        eps = 1.0e-12
        xs = np.clip(x, eps, 1.0 - eps)
        yc = -(cli / (4.0 * math.pi)) * (xs * np.log(xs) + (1.0 - xs) * np.log(1.0 - xs))
        yc[0] = 0.0
        yc[-1] = 0.0
        dyc = -(cli / (4.0 * math.pi)) * (np.log(xs) - np.log(1.0 - xs))
        return yc, dyc, 0.0

    g = -1.0 / (1.0 - af) * (af * af * (0.5 * math.log(af) - 0.25) + 0.25)
    h = 1.0 / (1.0 - af) * (0.5 * ((1.0 - af) ** 2) * math.log(1.0 - af) - 0.25 * ((1.0 - af) ** 2)) + g
    fac = cli / (2.0 * math.pi * (af + 1.0))

    # Safe evaluation avoiding 0 * log(0) at xi = 0, a, 1
    def _u2_ln(u: np.ndarray) -> np.ndarray:
        au = np.abs(u)
        return np.where(au > 1e-15, 0.5 * (u * u) * np.log(np.where(au > 1e-15, au, 1.0)), 0.0)

    def _u_ln(u: np.ndarray) -> np.ndarray:
        au = np.abs(u)
        return np.where(au > 1e-15, u * np.log(np.where(au > 1e-15, au, 1.0)), 0.0)

    term_br = (_u2_ln(af - x) - _u2_ln(1.0 - x) + 0.25 * ((1.0 - x) ** 2) - 0.25 * ((af - x) ** 2)) / (1.0 - af)
    yc = fac * (term_br - _u_ln(x) + g - h * x)
    yc = np.where((x <= 1e-15) | (x >= 1.0 - 1e-15), 0.0, yc)

    xs = np.clip(x, 1e-9, 1.0 - 1e-9)
    dyc = fac * ((_u_ln(1.0 - xs) - _u_ln(af - xs)) / (1.0 - af) - np.log(xs) - 1.0 - h)
    alpha_i = -fac * h
    return yc, dyc, float(alpha_i)


def eppler_rooftop_meanline(
    xi: np.ndarray,
    cl_design: float,
    *,
    a_roof: float = 0.80,
    xi_nose: float = 0.045,
    recovery_exp: float = 1.05,
    n_cheb: int = 128,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Synthesize a prescribed-rooftop Eppler meanline via exact Chebyshev-Glauert Cauchy principal-value
    integration of ``dy_c/dxi - alpha_i = -(1/(2*pi)) * P.V. int_0^1 gamma_norm(xi') / (xi - xi') dxi'``.

    Returns ``(y_c_over_c, dy_c_dxi, alpha_ideal_rad, gamma_norm_at_xi)``.
    """
    x_out = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    cli = float(cl_design)
    if abs(cli) < 1e-12:
        z = np.zeros_like(x_out)
        return z, z.copy(), 0.0, z.copy()

    Ng = int(n_cheb)
    th = np.linspace(0.0, math.pi, Ng + 1)
    x_g = 0.5 * (1.0 - np.cos(th))

    ar = float(np.clip(a_roof, 0.55, 0.92))
    xn = float(np.clip(xi_nose, 0.005, 0.20))
    mu = float(np.clip(recovery_exp, 0.70, 1.60))

    # Smooth Eppler & Shen (1979) zero-singularity nose ramp (gamma(0) == 0 -> finite smooth LE camber slope!),
    # flat suction plateau on [xn, ar], and concave Stratford-style pressure recovery on [ar, 1]
    ramp = np.where(x_g < xn, np.sin(0.5 * math.pi * (np.clip(x_g / xn, 0.0, 1.0) ** 0.75)), 1.0)
    rec_u = np.clip((x_g - ar) / max(1.0 - ar, 1e-6), 0.0, 1.0)
    rec = np.where(x_g > ar, np.clip(1.0 - rec_u, 0.0, 1.0) ** mu, 1.0)
    gam_shape = ramp * rec

    # Normalize so int_0^1 gamma_norm(xi) dxi == cl_design via exact Chebyshev DCT-I
    g_th = gam_shape * np.sin(th)  # vanishes at th=0, pi
    lob_w = np.ones(Ng + 1, dtype=float)
    lob_w[0] = 0.5
    lob_w[-1] = 0.5
    k_idx = np.arange(Ng + 1, dtype=float)
    cos_mat = np.cos(np.outer(k_idx, th))
    scale_k = np.full(Ng + 1, 2.0 / float(Ng), dtype=float)
    scale_k[0] = 1.0 / float(Ng)
    scale_k[-1] = 1.0 / float(Ng)

    c_k = (g_th * lob_w) @ cos_mat.T * scale_k
    # Exact lift integral: int_0^1 gamma dxi = 0.5 * int_0^pi g_th dth = (pi / 2) * c_0
    cl_raw = 0.5 * math.pi * float(c_k[0])
    norm_fac = cli / cl_raw
    c_k *= norm_fac
    gam_norm_g = gam_shape * norm_fac

    # Exact Glauert CPV slope on Chebyshev grid: dy_c/dxi - alpha_i = -0.5 * sum_{k=1}^Ng c_k * U_{k-1}(cos(th))
    # Recall sin(k*th)/sin(th) = U_{k-1}(cos(th)), with limits +k at th=0 and (-1)^{k-1}*k at th=pi!
    sin_th = np.sin(th)
    interior = (th > 1e-9) & (th < math.pi - 1e-9)
    slope_minus_ai = np.zeros_like(th)
    k_pos = k_idx[1:]
    sin_k_th = np.sin(np.outer(k_pos, th[:, None]).reshape(len(k_pos), len(th)))
    slope_minus_ai[interior] = -0.5 * ((c_k[1:] @ sin_k_th[:, interior]) / sin_th[interior])
    slope_minus_ai[0] = -0.5 * float(np.sum(c_k[1:] * k_pos))
    slope_minus_ai[-1] = -0.5 * float(np.sum(c_k[1:] * k_pos * ((-1.0) ** (k_pos - 1.0))))

    # Integrate over xi = 0.5*(1 - cos(th)) so y_c(0) = y_c(1) = 0 determines alpha_ideal to machine precision
    dxi = np.diff(x_g)
    cum_raw = np.r_[0.0, np.cumsum(0.5 * (slope_minus_ai[:-1] + slope_minus_ai[1:]) * dxi)]
    alpha_ideal = -float(cum_raw[-1])
    dyc_g = slope_minus_ai + alpha_ideal
    yc_g = cum_raw + alpha_ideal * x_g
    yc_g[0] = 0.0
    yc_g[-1] = 0.0

    sp_yc = CubicSpline(x_g, yc_g)
    yc_out = sp_yc(x_out)
    yc_out = np.where((x_out <= 1e-15) | (x_out >= 1.0 - 1e-15), 0.0, yc_out)
    dyc_out = np.interp(x_out, x_g, dyc_g)
    gam_out = np.interp(x_out, x_g, gam_norm_g)
    return yc_out, dyc_out, float(alpha_ideal), gam_out


def eppler_blended_thickness(
    xi: np.ndarray,
    t_over_c: float,
    *,
    nose_fullness: float = 0.38,
    peak_shift: float = -0.04,
    te_thickness_over_c: float = 0.004,
) -> np.ndarray:
    """Eppler hydrofoil half-thickness ``y_t(xi)/c`` blending DTMB-modified NACA 66 low-drag midbody with an
    elliptic/NACA-00xx nose mode and chordwise thickness-peak shift to widen the cavitation-free bucket.
    """
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    tc = max(float(t_over_c), 0.0)
    if tc <= 1e-9:
        return np.zeros_like(x)

    # Smooth chordwise coordinate warp shifting max-thickness station without changing endpoints 0, 1
    shift = float(np.clip(peak_shift, -0.15, 0.12))
    xw = np.clip(x - shift * 4.0 * x * (1.0 - x), 0.0, 1.0)

    yt_66 = naca66_dtmb_thickness(xw, 1.0, te_thickness_over_c=0.0)
    yt_ell = naca00xx_thickness(xw, 1.0, sharp_te=True)

    fn = float(np.clip(nose_fullness, 0.0, 0.90))
    # Blend fuller nose forward while preserving low-peak-velocity NACA-66-mod rear recovery
    w_fore = fn * np.exp(-2.8 * (x ** 1.4))
    raw = (1.0 - w_fore) * yt_66 + w_fore * yt_ell
    peak_two = max(2.0 * float(np.max(raw)), 1e-12)
    norm_half = raw / peak_two  # exact max(2 * norm_half) == 0.5 * 2 == 1.0

    t_te = max(float(te_thickness_over_c), 0.0)
    yt = tc * norm_half * (1.0 - 0.5 * (t_te / max(tc, 1e-9)) * (x ** 1.5)) + 0.5 * t_te * x
    yt[0] = 0.0
    return yt


def bseries_radial_outline(r_over_R: np.ndarray | float, Z: int, AE_A0: float, D_m: float) -> Dict[str, np.ndarray | float]:
    """Exact Oosterveld & van Oossanen (1975) Wageningen B-series radial chord ``c(r)`` and thickness ``t_max(r)``."""
    xr = np.asarray(r_over_R, dtype=float)
    c1_tab = _BSERIES_C1_Z3 if int(Z) == 3 else _BSERIES_C1_Z4P
    c1 = np.interp(np.clip(xr, 0.2, 1.0), _BSERIES_XR, c1_tab)
    ar = np.interp(np.clip(xr, 0.2, 1.0), _BSERIES_XR, _BSERIES_AR)
    br = np.interp(np.clip(xr, 0.2, 1.0), _BSERIES_XR, _BSERIES_BR)
    c_m = np.maximum(c1 * float(D_m) * float(AE_A0) / float(Z), 0.008 * float(D_m))
    t_m = np.maximum((ar - br * float(Z)) * float(D_m), 0.0025 * float(D_m))
    if np.ndim(r_over_R) == 0:
        return {"chord_m": float(c_m), "t_max_m": float(t_m), "t_over_c": float(t_m / c_m)}
    return {"chord_m": c_m, "t_max_m": t_m, "t_over_c": t_m / c_m}


def bseries_exact_section(
    xi: np.ndarray,
    t_over_c: float,
    cl_design: float,
    r_over_R: float = 0.70,
    te_thickness_over_c: float = 0.004,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact Oosterveld & van Oossanen (1975) Wageningen B-series section thickness & circular-arc/parabolic
    camber geometry (sharp ogival leading edge ``r_LE/c ~ 0.12*(t/c)^2`` and parabolic mid-chord loading).

    Returns ``(yc_over_c, dyc_dxi, yt_over_c, alpha_ideal_rad)``.
    """
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    tc = max(float(t_over_c), 0.0)
    xr = float(np.clip(r_over_R, 0.2, 1.0))

    # Max-thickness chordwise location shifts from 0.35c (r/R <= 0.5) to 0.50c (r/R >= 0.8) per Wageningen geometry
    x_m = float(np.interp(xr, [0.2, 0.5, 0.7, 0.85, 1.0], [0.35, 0.35, 0.42, 0.50, 0.50]))
    u_fore = np.clip((x_m - x) / max(x_m, 1e-6), 0.0, 1.0)
    u_aft = np.clip((x - x_m) / max(1.0 - x_m, 1e-6), 0.0, 1.0)

    # Wageningen ogival/parabolic back with authentic sharp leading edge (r_LE/c ~ 0.05*(t/c)^2)
    shape_fore = 0.5 * (1.0 - (u_fore ** 2.05)) + 0.08 * np.sqrt(np.clip(1.0 - u_fore, 0.0, 1.0)) * (u_fore ** 1.5)
    shape_aft = 0.5 * (1.0 - 0.82 * (u_aft ** 1.85) - 0.18 * (u_aft ** 3))
    raw_half = np.where(x <= x_m, shape_fore, shape_aft)
    raw_half[0] = 0.0
    raw_half[-1] = 0.0
    raw_half *= 0.5 / max(float(np.max(raw_half)), 1e-12)

    t_te = max(float(te_thickness_over_c), 0.0)
    yt = tc * raw_half * (1.0 - 0.5 * (t_te / max(tc, 1e-9)) * (x ** 1.5)) + 0.5 * t_te * x
    yt[0] = 0.0

    # Circular-arc / parabolic camber y_c/c = 4 * (f/c) * xi * (1 - xi); Glauert ideal CL_i = 4 * pi * (f/c), alpha_i = 0
    f_over_c = float(cl_design) / (4.0 * math.pi)
    yc = 4.0 * f_over_c * x * (1.0 - x)
    dyc = 4.0 * f_over_c * (1.0 - 2.0 * x)
    return yc, dyc, yt, 0.0


def _combine_camber_and_thickness(
    xi: np.ndarray,
    yc_over_c: np.ndarray,
    dyc_dxi: np.ndarray,
    yt_over_c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct upper (suction/back) and lower (pressure/face) non-dimensional coordinates ``(xu, yu, xl, yl)``."""
    th_c = np.arctan(dyc_dxi)
    st, ct = np.sin(th_c), np.cos(th_c)
    # Prevent normal-offset swallowtail crossing near xi -> 0 or xi -> 1 on very thick (t/c > 0.25) cambered roots
    x_arr = np.asarray(xi, dtype=float)
    max_dx = 0.78 * np.maximum(np.minimum(x_arr, 1.0 - x_arr), 0.0)
    shift_x = np.clip(yt_over_c * st, -max_dx, +max_dx)
    xu = x_arr - shift_x
    yu = yc_over_c + yt_over_c * ct
    xl = x_arr + shift_x
    yl = yc_over_c - yt_over_c * ct
    return xu, yu, xl, yl


# --------------------------------------------------------------------------------------
# 2D Hess-Smith Panel Solver + Thwaites / Michel / Head Boundary Layer
# --------------------------------------------------------------------------------------
def _extract_closed_sharp_polygon(
    station_or_coords: Union[RadialStation, Dict[str, Any], Tuple[np.ndarray, ...]],
    n_panels: int = 140,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Build a cosine-clustered clockwise closed polygon ``(x_nod, y_nod)`` in ``[0, 1]`` (lower TE -> LE -> upper TE)
    with smooth Kutta trailing-edge closure, returning ``(x_nod, y_nod, chord_m, te_thick_over_c)``.
    """
    half = max(int(n_panels) // 2, 30)
    xi_p = cosine_chord_grid(half + 1)

    if isinstance(station_or_coords, RadialStation):
        st = station_or_coords
        c = max(float(st.chord_m), 1e-6)
        xi_src = st.xi
        yc = st.y_camber / c
        yt = st.y_thick / c
        t_te_c = float(st.te_thickness_m) / c
        sp_cam = CubicSpline(xi_src, yc)
        yc_p = sp_cam(xi_p)
        dyc_p = np.clip(sp_cam(xi_p, 1), -0.8, 0.8)
        yt_raw = np.interp(xi_p, xi_src, yt)
        # Remove finite anti-singing blunt wedge on the potential polygon so Kutta TE is sharp and spike-free
        yt_sharp = np.maximum(yt_raw - yt_raw[-1] * (xi_p ** 2), 0.0)
        yt_sharp[0] = 0.0
        yt_sharp[-1] = 0.0
        xu, yu, xl, yl = _combine_camber_and_thickness(xi_p, yc_p, dyc_p, yt_sharp)
    elif isinstance(station_or_coords, dict):
        c = float(station_or_coords.get("chord_m", 1.0))
        t_te_c = float(station_or_coords.get("te_thickness_over_c", 0.0))
        xi_src = np.asarray(station_or_coords["xi"], dtype=float)
        xu_s = np.asarray(station_or_coords["x_upper"], dtype=float)
        yu_s = np.asarray(station_or_coords["y_upper"], dtype=float)
        xl_s = np.asarray(station_or_coords["x_lower"], dtype=float)
        yl_s = np.asarray(station_or_coords["y_lower"], dtype=float)
        xu = np.interp(xi_p, xi_src, xu_s)
        yu = np.interp(xi_p, xi_src, yu_s)
        xl = np.interp(xi_p, xi_src, xl_s)
        yl = np.interp(xi_p, xi_src, yl_s)
        gap = 0.5 * (yu[-1] - yl[-1])
        if abs(gap) > 1e-7:
            yu = yu - gap * (xi_p ** 2)
            yl = yl + gap * (xi_p ** 2)
    else:
        tup = tuple(station_or_coords)
        c = 1.0
        t_te_c = 0.0
        if len(tup) == 2:
            # Direct closed clockwise polygon (x_nod, y_nod)
            xn = np.asarray(tup[0], dtype=float).ravel()
            yn = np.asarray(tup[1], dtype=float).ravel()
            return xn, yn, 1.0, 0.0
        if len(tup) == 3:
            xi_src, yu_s, yl_s = (np.asarray(a, dtype=float) for a in tup)
            xu_s, xl_s = xi_src, xi_src
        elif len(tup) == 4:
            xu_s, yu_s, xl_s, yl_s = (np.asarray(a, dtype=float) for a in tup)
            xi_src = 0.5 * (xu_s + xl_s)
            x_min, x_span = float(np.min(xi_src)), max(float(np.max(xi_src) - np.min(xi_src)), 1e-12)
            xu_s, xl_s = (xu_s - x_min) / x_span, (xl_s - x_min) / x_span
            yu_s, yl_s = yu_s / x_span, yl_s / x_span
            xi_src = (xi_src - x_min) / x_span
        else:
            raise ValueError("Unsupported coordinate tuple passed to hess_smith_cp.")
        xu = np.interp(xi_p, xi_src, xu_s)
        yu = np.interp(xi_p, xi_src, yu_s)
        xl = np.interp(xi_p, xi_src, xl_s)
        yl = np.interp(xi_p, xi_src, yl_s)
        gap = 0.5 * (yu[-1] - yl[-1])
        if abs(gap) > 1e-7:
            yu = yu - gap * (xi_p ** 2)
            yl = yl + gap * (xi_p ** 2)

    # Assemble clockwise closed node loop: lower TE -> LE (index half) -> upper TE
    x_nod = np.concatenate([xl[::-1], xu[1:]])
    y_nod = np.concatenate([yl[::-1], yu[1:]])
    return x_nod, y_nod, c, t_te_c


def hess_smith_precompute(
    station_or_coords: Union[RadialStation, Dict[str, Any], Tuple[np.ndarray, ...]],
    n_panels: int = 140,
) -> Dict[str, Any]:
    """Factorize the ``(N+1) x (N+1)`` Hess-Smith linear-vortex/source geometry system ONCE and return the
    exact fundamental tangential-velocity basis ``(vt_cos, vt_sin)`` so ``V_t(alpha) = cos(alpha)*vt_cos + sin(alpha)*vt_sin``
    evaluates exact nonlinear ``Cp(xi, alpha)`` at any incidence in microseconds.
    """
    x_nod, y_nod, chord_m, t_te_c = _extract_closed_sharp_polygon(station_or_coords, n_panels=n_panels)
    N = len(x_nod) - 1
    dx = np.diff(x_nod)
    dy = np.diff(y_nod)
    l_pan = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    xc = 0.5 * (x_nod[:-1] + x_nod[1:])
    yc = 0.5 * (y_nod[:-1] + y_nod[1:])

    dX = xc[:, None] - x_nod[:-1][None, :]
    dY = yc[:, None] - y_nod[:-1][None, :]
    cth = np.cos(th)[None, :]
    sth = np.sin(th)[None, :]
    xt = dX * cth + dY * sth
    yt = -dX * sth + dY * cth
    lj = l_pan[None, :]

    r1_sq = np.maximum(xt * xt + yt * yt, 1e-30)
    r2_sq = np.maximum((xt - lj) ** 2 + yt * yt, 1e-30)
    ln_r = 0.5 * np.log(r1_sq / r2_sq)
    beta = np.arctan2(yt * lj, xt * (xt - lj) + yt * yt)
    np.fill_diagonal(ln_r, 0.0)
    np.fill_diagonal(beta, math.pi)

    inv_2pi = 0.5 / math.pi
    us_loc = ln_r * inv_2pi
    vs_loc = beta * inv_2pi
    uv_loc = beta * inv_2pi
    vv_loc = -ln_r * inv_2pi

    dth = th[:, None] - th[None, :]
    cd, sd = np.cos(dth), np.sin(dth)
    An_s = -us_loc * sd + vs_loc * cd
    At_s = us_loc * cd + vs_loc * sd
    An_v = -uv_loc * sd + vv_loc * cd
    At_v = uv_loc * cd + vv_loc * sd

    A = np.zeros((N + 1, N + 1), dtype=float)
    A[:N, :N] = An_s
    A[:N, N] = An_v.sum(axis=1)
    A[N, :N] = At_s[0, :] + At_s[N - 1, :]
    A[N, N] = float(At_v[0, :].sum() + At_v[N - 1, :].sum())

    # 2-column RHS for alpha = 0 deg (cos=1, sin=0) and alpha = 90 deg (cos=0, sin=1)
    cth_v, sth_v = np.cos(th), np.sin(th)
    B = np.zeros((N + 1, 2), dtype=float)
    B[:N, 0] = sth_v
    B[:N, 1] = -cth_v
    B[N, 0] = -(cth_v[0] + cth_v[N - 1])
    B[N, 1] = -(sth_v[0] + sth_v[N - 1])

    try:
        sol = np.linalg.solve(A, B)  # (N+1, 2)
    except np.linalg.LinAlgError:
        reg_scale = max(float(np.max(np.abs(np.diag(A)))), 1.0)
        A_tik = A + (1.0e-9 * reg_scale) * np.eye(N + 1, dtype=float)
        sol, _, _, _ = np.linalg.lstsq(A_tik, B, rcond=None)
    atv_sum = At_v.sum(axis=1)
    vt_cos = cth_v + At_s @ sol[:N, 0] + atv_sum * sol[N, 0]
    vt_sin = sth_v + At_s @ sol[:N, 1] + atv_sum * sol[N, 1]

    return {
        "N": N,
        "half": N // 2,
        "x_nod": x_nod,
        "y_nod": y_nod,
        "xc": xc,
        "yc": yc,
        "l_pan": l_pan,
        "th": th,
        "vt_cos": vt_cos,
        "vt_sin": vt_sin,
        "gam_cos": float(sol[N, 0]),
        "gam_sin": float(sol[N, 1]),
        "chord_m": chord_m,
        "t_te_over_c": t_te_c,
    }


def _h_from_h1(h1: float) -> float:
    h1c = max(float(h1), 3.305)
    if h1c < 5.301:
        return 0.6778 + 1.1538 * ((h1c - 3.3) ** (-0.326))
    return 1.1 + 0.86 * ((h1c - 3.3) ** (-0.777))


def _h1_from_h(h: float) -> float:
    hc = float(np.clip(h, 1.15, 2.8))
    if hc <= 1.6:
        return 3.3 + 0.8234 * ((hc - 1.1) ** (-1.287))
    return 3.3 + 1.5501 * ((hc - 0.6778) ** (-3.064))


def integrate_boundary_layer_side(
    s_arc: np.ndarray,
    u_edge: np.ndarray,
    Re_c: float,
    k_p_over_c: float = 0.0,
) -> Dict[str, float]:
    """Coupled Thwaites (1949) laminar + Michel (1951) transition + Head (1958) turbulent boundary-layer
    marching from stagnation (``s=0``) to trailing edge, returning Squire-Young drag contribution and TE shape factor.
    """
    s = np.asarray(s_arc, dtype=float)
    ue = np.maximum(np.asarray(u_edge, dtype=float), 0.02)
    Re = max(float(Re_c), 5.0e4)
    nu_nd = 1.0 / Re
    kp_c = max(float(k_p_over_c), 0.0)

    if len(s) < 4:
        return {"cd_side": 0.0035, "H_te": 1.5, "s_tr": 0.1, "separated": False}

    due_ds = np.gradient(ue, np.maximum(s, 1e-9))

    # 1. Thwaites laminar quadrature: theta^2(s) = (0.45 * nu / Ue^6) * int_0^s Ue^5 ds'
    ds = np.diff(s)
    ue5 = ue ** 5
    int_ue5 = np.r_[0.0, np.cumsum(0.5 * (ue5[:-1] + ue5[1:]) * ds)]
    theta_lam = np.sqrt(0.45 * nu_nd * int_ue5 / np.maximum(ue ** 6, 1e-18))

    i_tr = len(s) - 1
    H_cur = 2.2
    theta_cur = float(theta_lam[-1])

    for i in range(1, len(s)):
        th_i = max(float(theta_lam[i]), 1e-8)
        lam_t = float(np.clip((th_i * th_i / nu_nd) * due_ds[i], -0.09, 0.25))
        H_lam = (2.61 - 3.75 * lam_t + 5.24 * lam_t * lam_t) if lam_t >= 0.0 else (2.088 + 0.0731 / (lam_t + 0.14))
        re_s = max(float(ue[i] * s[i] * Re), 10.0)
        re_th = float(ue[i] * th_i * Re)
        michel_crit = 1.174 * (1.0 + 22_400.0 / re_s) * (re_s ** 0.46)
        rough_trip = (kp_c * float(ue[i]) * Re) > 450.0 and s[i] > 0.03
        if lam_t <= -0.084 or re_th >= michel_crit or rough_trip:
            i_tr = i
            theta_cur = th_i
            H_cur = float(np.clip(H_lam - 0.85, 1.35, 1.65))
            break

    # 2. Head's turbulent entrainment marching from i_tr to TE
    separated = False
    h1_cur = _h1_from_h(H_cur)
    cf_rough_plate = ((1.89 + 1.62 * math.log10(max(1.0 / max(kp_c, 1e-8), 25.0))) ** (-2.5)) if kp_c > 1e-8 else 0.0

    for i in range(i_tr, len(s) - 1):
        step = max(float(s[i + 1] - s[i]), 1e-8)
        u_m = 0.5 * float(ue[i] + ue[i + 1])
        du_ds = float(ue[i + 1] - ue[i]) / step
        re_th = max(u_m * theta_cur * Re, 120.0)

        cf_smooth = 0.246 * (10.0 ** (-0.678 * H_cur)) * (re_th ** (-0.268))
        cf_rough = cf_rough_plate * (10.0 ** (-0.678 * max(H_cur - 1.4, 0.0)))
        cf = max(cf_smooth, cf_rough, 5.0e-4)

        ce = 0.0306 * (max(h1_cur - 3.0, 0.305) ** (-0.6169))
        dtheta_ds = 0.5 * cf - (H_cur + 2.0) * (theta_cur / max(u_m, 0.05)) * du_ds

        theta_next = max(theta_cur + step * dtheta_ds, 0.5 * theta_cur)
        uh1_cur = float(ue[i]) * theta_cur * h1_cur
        uh1_next = max(uh1_cur + step * u_m * ce, float(ue[i + 1]) * theta_next * 3.31)
        h1_next = uh1_next / max(float(ue[i + 1]) * theta_next, 1e-12)
        H_next = _h_from_h1(h1_next)

        if H_next >= 2.40:
            separated = True
            H_next = min(H_next, 2.65)
            h1_next = _h1_from_h(H_next)

        theta_cur = theta_next
        h1_cur = h1_next
        H_cur = H_next

    # 3. Squire & Young (1938) drag formula evaluated just ahead of inviscid TE stagnation corner (98% arc)
    idx_sy = max(len(s) - 3, 1)
    ue_te = float(np.clip(ue[idx_sy], 0.72, 1.15))
    h_sy = float(np.clip(H_cur, 1.30, 2.50))
    cd_side = 2.0 * theta_cur * (ue_te ** (0.5 * (h_sy + 5.0)))
    return {
        "cd_side": float(cd_side),
        "H_te": float(H_cur),
        "s_tr": float(s[i_tr]),
        "separated": bool(separated),
    }


def hess_smith_cp(
    station_or_coords: Union[RadialStation, Dict[str, Any], Tuple[np.ndarray, ...]],
    alpha_rad: float = 0.0,
    *,
    Re_c: float = 8.0e6,
    k_p_over_c: float = 0.0,
    n_panels: int = 140,
    include_bl: bool = True,
    precomputed: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """2D Hess-Smith source + vortex panel solver with coupled Thwaites/Michel/Head boundary-layer analysis."""
    pre = precomputed if precomputed is not None else hess_smith_precompute(station_or_coords, n_panels=n_panels)
    N = pre["N"]
    half = pre["half"]
    xc, yc, l_pan, th = pre["xc"], pre["yc"], pre["l_pan"], pre["th"]

    ca, sa = math.cos(float(alpha_rad)), math.sin(float(alpha_rad))
    vt = ca * pre["vt_cos"] + sa * pre["vt_sin"]
    gam = ca * pre["gam_cos"] + sa * pre["gam_sin"]
    cp = 1.0 - vt * vt

    nx, ny = -np.sin(th), np.cos(th)
    fx = -float(np.sum(cp * l_pan * nx))
    fy = -float(np.sum(cp * l_pan * ny))
    cl_panel = fy * ca - fx * sa
    cl_kutta = 2.0 * gam * float(np.sum(l_pan))

    # Pitching moment about quarter-chord (0.25, 0.0) (nose-up positive)
    arm_x = xc - 0.25
    arm_y = yc
    dfx = -cp * l_pan * nx
    dfy = -cp * l_pan * ny
    cm_c4 = -float(np.sum(arm_x * dfy - arm_y * dfx))

    # Split lower (indices half-1 down to 0: LE -> TE) and upper (indices half .. N-1: LE -> TE)
    xi_lower = xc[:half][::-1]
    cp_lower = cp[:half][::-1]
    vt_lower = vt[:half][::-1]
    l_lower = l_pan[:half][::-1]

    xi_upper = xc[half:]
    cp_upper = cp[half:]
    vt_upper = vt[half:]
    l_upper = l_pan[half:]

    out: Dict[str, Any] = {
        "xi_upper": xi_upper,
        "xi_lower": xi_lower,
        "Cp_upper": cp_upper,
        "Cp_lower": cp_lower,
        "Cp_all": cp,
        "xc_all": xc,
        "CL_panel": float(cl_panel),
        "CL_kutta": float(cl_kutta),
        "CM_c4": float(cm_c4),
    }

    if include_bl:
        # Locate stagnation point (vt changes sign from <0 on lower surface to >0 on upper surface)
        i_stag = int(np.argmin(np.abs(vt[max(half - 20, 0): min(half + 20, N)]))) + max(half - 20, 0)
        # Upper path: i_stag .. N-1
        l_u_bl = l_pan[i_stag:]
        s_u = np.r_[0.0, np.cumsum(l_u_bl[:-1])] + 0.5 * l_u_bl[0]
        u_u = np.abs(vt[i_stag:])
        # Lower path: i_stag down to 0
        l_l_bl = l_pan[: i_stag + 1][::-1]
        s_l = np.r_[0.0, np.cumsum(l_l_bl[:-1])] + 0.5 * l_l_bl[0]
        u_l = np.abs(vt[: i_stag + 1][::-1])

        bl_u = integrate_boundary_layer_side(s_u, u_u, Re_c=Re_c, k_p_over_c=k_p_over_c)
        bl_l = integrate_boundary_layer_side(s_l, u_l, Re_c=Re_c, k_p_over_c=k_p_over_c)
        cd_base = 0.12 * float(pre["t_te_over_c"])
        cd_visc = float(np.clip(bl_u["cd_side"] + bl_l["cd_side"] + cd_base, 0.0038, 0.085))
        out.update(
            CD_viscous=cd_visc,
            H_te_upper=bl_u["H_te"],
            H_te_lower=bl_l["H_te"],
            x_tr_upper=bl_u["s_tr"],
            x_tr_lower=bl_l["s_tr"],
            separated=bool(bl_u["separated"] or bl_l["separated"]),
        )
    else:
        out.update(CD_viscous=0.0, H_te_upper=1.5, H_te_lower=1.5, x_tr_upper=0.1, x_tr_lower=0.1, separated=False)

    return out


# --------------------------------------------------------------------------------------
# Brockett Cavitation Bucket & Inverse Section / Minimum-Drag Chord Optimization
# --------------------------------------------------------------------------------------
def brockett_cavitation_bucket(
    station_or_coords: Union[RadialStation, Dict[str, Any], Tuple[np.ndarray, ...]],
    alpha_grid_rad: Optional[np.ndarray] = None,
    *,
    n_panels: int = 128,
    precomputed: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct the exact Brockett (1966) cavitation inception bucket ``sigma_inception(alpha)`` decomposed into:
    - ``sigma_back_sheet``: suction-side leading-edge sheet inception (``xi <= 0.25``)
    - ``sigma_bubble_midchord``: suction-side mid-chord bubble inception (``0.25 < xi <= 0.88``)
    - ``sigma_face_sheet``: pressure-side face sheet inception (``xi <= 0.40``)
    - ``sigma_envelope``: overall cavitation inception curve ``max(-Cp)`` across the entire foil.
    """
    pre = precomputed if precomputed is not None else hess_smith_precompute(station_or_coords, n_panels=n_panels)
    if alpha_grid_rad is None:
        alpha_arr = np.radians(np.linspace(-6.0, 9.0, 121))
    else:
        alpha_arr = np.asarray(alpha_grid_rad, dtype=float).ravel()

    half = pre["half"]
    xc = pre["xc"]
    xi_l = xc[:half][::-1]
    xi_u = xc[half:]

    ca = np.cos(alpha_arr)[:, None]
    sa = np.sin(alpha_arr)[:, None]
    vt_all = ca * pre["vt_cos"][None, :] + sa * pre["vt_sin"][None, :]  # (Na, N)
    cp_all = 1.0 - vt_all * vt_all

    cp_l = cp_all[:, :half][:, ::-1]
    cp_u = cp_all[:, half:]

    mask_back_le = xi_u <= 0.25
    mask_bubble = (xi_u > 0.25) & (xi_u <= 0.88)
    mask_face = xi_l <= 0.45

    sigma_back = np.max(-cp_u[:, mask_back_le], axis=1)
    sigma_bubble = np.max(-cp_u[:, mask_bubble], axis=1)
    sigma_face = np.max(-cp_l[:, mask_face], axis=1)
    sigma_env = np.max(-cp_all, axis=1)

    i_min = int(np.argmin(sigma_env))
    return {
        "alpha_rad": alpha_arr,
        "alpha_deg": np.degrees(alpha_arr),
        "sigma_back_sheet": sigma_back,
        "sigma_bubble_midchord": sigma_bubble,
        "sigma_face_sheet": sigma_face,
        "sigma_envelope": sigma_env,
        "sigma_min_bucket": float(sigma_env[i_min]),
        "alpha_bucket_center_rad": float(alpha_arr[i_min]),
    }


def bucket_width_rad(bucket: Dict[str, Any], sigma_operating: float) -> float:
    """Cavitation-free incidence width [rad] of ``bucket`` at local cavitation number ``sigma_operating``."""
    ok = bucket["sigma_envelope"] <= float(sigma_operating)
    if not np.any(ok):
        return 0.0
    a = bucket["alpha_rad"]
    return float(a[ok][-1] - a[ok][0])


def _design_inverse_eppler_coords(
    xi: np.ndarray,
    cl_design: float,
    t_over_c: float,
    alpha_swing_rad: Tuple[float, float],
    Re_c: float = 8.0e6,
    te_thickness_over_c: float = 0.004,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Synthesize an ``inverse_eppler`` section maximizing cavitation-bucket margin over ``[alpha_min, alpha_max]``
    while keeping turbulent trailing-edge boundary layer separation-free (``H_te < 2.4``).
    """
    swing = max(float(alpha_swing_rad[1] - alpha_swing_rad[0]), math.radians(0.5))
    swing_deg = math.degrees(swing)

    # Tailor rooftop extent, nose load ramp, and leading-edge nose fullness to the wake incidence swing:
    # Larger wake swing -> fuller leading edge + gentler nose ramp + slightly earlier Stratford recovery so H_TE < 2.4!
    best_score = float("inf")
    best_pack = None

    candidates_params = [
        (0.84, 0.035, 0.32, -0.03),
        (0.78, 0.055, 0.48, -0.05),
        (0.72, 0.075, 0.65, -0.06),
        (0.65, 0.095, 0.78, -0.07),
    ]
    if swing_deg < 1.2:
        candidates_params.insert(0, (0.88, 0.020, 0.20, -0.02))

    half_swing = 0.5 * swing
    for a_roof, xi_nose, nose_full, p_shift in candidates_params:
        yc, dyc, alpha_i, _ = eppler_rooftop_meanline(
            xi, cl_design, a_roof=a_roof, xi_nose=xi_nose, recovery_exp=1.08,
        )
        yt = eppler_blended_thickness(
            xi, t_over_c, nose_fullness=nose_full, peak_shift=p_shift, te_thickness_over_c=te_thickness_over_c,
        )
        yt_sharp = np.maximum(yt - yt[-1] * (xi ** 2), 0.0)
        yt_sharp[0] = 0.0
        yt_sharp[-1] = 0.0
        xu, yu, xl, yl = _combine_camber_and_thickness(xi, yc, dyc, yt_sharp)
        pre = hess_smith_precompute((xu, yu, xl, yl), n_panels=112)

        # Calibrate exact panel shock-free center angle matching target CL_panel == cl_design
        # CL_kutta(alpha) = 2 * L_perim * (cos(alpha)*gam_cos + sin(alpha)*gam_sin)
        l_tot = float(np.sum(pre["l_pan"]))
        # Solve 2 * l_tot * (gam_cos * cos(a) + gam_sin * sin(a)) == cl_design near alpha_i
        denom_slope = max(2.0 * l_tot * pre["gam_sin"], 1.0)
        alpha_des = float(np.clip((float(cl_design) - 2.0 * l_tot * pre["gam_cos"]) / denom_slope, -0.25, 0.25))

        a_eval = np.linspace(alpha_des - half_swing, alpha_des + half_swing, 9)
        bkt = brockett_cavitation_bucket(None, a_eval, precomputed=pre)
        peak_sigma = float(np.max(bkt["sigma_envelope"]))

        # Check turbulent boundary-layer separation margin at alpha_des + half_swing
        hs_hi = hess_smith_cp(None, alpha_des + half_swing, Re_c=Re_c, precomputed=pre, include_bl=True)
        h_max = max(float(hs_hi["H_te_upper"]), float(hs_hi["H_te_lower"]))
        sep_pen = 5.0 * max(h_max - 2.35, 0.0)
        score = peak_sigma + sep_pen
        if score < best_score:
            best_score = score
            best_pack = (yc, dyc, yt, alpha_des)

    assert best_pack is not None
    return best_pack


def synthesize_station(
    *,
    r_over_R: float,
    D_m: float,
    chord_m: float,
    t_over_c: float,
    cl_design: float,
    beta_i_rad: float,
    gamma_m2s: float = 0.0,
    mode: str = SectionMode.INVERSE_EPPLER.value,
    alpha_swing_rad: Tuple[float, float] = (-0.02, 0.02),
    Re_c: float = 8.0e6,
    k_p_m: float = 30.0e-6,
    skew_rad: float = 0.0,
    rake_gen_m: float = 0.0,
    n_s: int = 81,
) -> RadialStation:
    """Synthesize a complete :class:`RadialStation` (``N_s = 81`` cosine stations) in any of the 3 ``SectionMode``s
    and calibrate its 2D pitch angle ``phi_rad`` & viscous profile drag ``cd_viscous`` with ``hess_smith_cp``.
    """
    xr = float(r_over_R)
    R = 0.5 * float(D_m)
    r_m = xr * R
    c = max(float(chord_m), 1.0e-4)
    tc = float(np.clip(t_over_c, 0.006, 0.38))
    xi = cosine_chord_grid(n_s)

    # Anti-singing trailing-edge thickness & chamfer per ISO 484 / Carlton Ch. 20
    te_t_m = max(0.0032 * c, 0.6e-3)
    te_t_over_c = te_t_m / c
    chamfer_m = 2.5 * te_t_m

    mode_key = str(mode).lower()
    if mode_key == SectionMode.NACA66_A08.value:
        yc_c, dyc, alpha_i = naca_a_meanline(xi, cl_design, a=0.80, modified=False)
        yt_c = naca66_dtmb_thickness(xi, tc, te_thickness_over_c=te_t_over_c)
    elif mode_key == SectionMode.BSERIES_EXACT.value:
        yc_c, dyc, yt_c, alpha_i = bseries_exact_section(xi, tc, cl_design, r_over_R=xr, te_thickness_over_c=te_t_over_c)
    else:
        yc_c, dyc, yt_c, alpha_i = _design_inverse_eppler_coords(
            xi, cl_design, tc, alpha_swing_rad=alpha_swing_rad, Re_c=Re_c, te_thickness_over_c=te_t_over_c,
        )

    xu_c, yu_c, xl_c, yl_c = _combine_camber_and_thickness(xi, yc_c, dyc, yt_c)
    s_upper = (xu_c - 0.5) * c
    y_upper = yu_c * c
    s_lower = (xl_c - 0.5) * c
    y_lower = yl_c * c
    y_camber = yc_c * c
    y_thick = yt_c * c

    t_max_m = float(2.0 * np.max(y_thick))
    camber_max_m = float(np.max(np.abs(y_camber))) * (1.0 if float(cl_design) >= 0.0 else -1.0)
    f_over_c = camber_max_m / c

    # Panel verification & exact lift-matched design incidence
    yt_sharp = np.maximum(yt_c - yt_c[-1] * (xi ** 2), 0.0)
    yt_sharp[0] = 0.0
    yt_sharp[-1] = 0.0
    xu_s, yu_s, xl_s, yl_s = _combine_camber_and_thickness(xi, yc_c, dyc, yt_sharp)
    pre = hess_smith_precompute((xu_s, yu_s, xl_s, yl_s), n_panels=128)
    l_tot = float(np.sum(pre["l_pan"]))
    alpha_panel_des = float(
        np.clip((float(cl_design) - 2.0 * l_tot * pre["gam_cos"]) / max(2.0 * l_tot * pre["gam_sin"], 1.0), -0.25, 0.25)
    )
    hs_res = hess_smith_cp(
        None, alpha_panel_des, Re_c=Re_c, k_p_over_c=float(k_p_m) / c, precomputed=pre, include_bl=True,
    )

    phi_rad = float(np.clip(float(beta_i_rad) + alpha_panel_des, math.radians(2.0), math.radians(78.0)))
    pitch_m = 2.0 * math.pi * r_m * math.tan(phi_rad)

    return RadialStation(
        r_over_R=xr,
        r_m=r_m,
        chord_m=c,
        pitch_m=pitch_m,
        pitch_over_D=pitch_m / max(float(D_m), 1e-12),
        phi_rad=phi_rad,
        rake_gen_m=float(rake_gen_m),
        skew_rad=float(skew_rad),
        skew_deg=math.degrees(float(skew_rad)),
        t_max_m=t_max_m,
        t_over_c=t_max_m / c,
        camber_max_m=abs(camber_max_m),
        f_over_c=f_over_c,
        xi=xi,
        y_camber=y_camber,
        y_thick=y_thick,
        s_upper=s_upper,
        y_upper=y_upper,
        s_lower=s_lower,
        y_lower=y_lower,
        cl_design=float(cl_design),
        cd_viscous=float(hs_res["CD_viscous"]),
        alpha_ideal_rad=float(alpha_panel_des if mode_key == SectionMode.INVERSE_EPPLER.value else alpha_i),
        gamma_m2s=float(gamma_m2s),
        te_thickness_m=te_t_m,
        anti_singing_chamfer_m=chamfer_m,
    )


def circumferential_cavitation_trajectory(
    r_over_R: float,
    D_m: float,
    rpm: float,
    phi_rad: float,
    cond: OperatingCondition,
    wake: WakeField3D,
    *,
    u_a: float = 0.0,
    u_t: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Evaluate circumferential blade-section trajectory ``(alpha(r, theta), sigma_v(r, theta))`` around 360 deg."""
    th = wake.theta_rad
    wa, wt, _ = wake.sample(np.full_like(th, float(r_over_R)), th)
    r = float(r_over_R) * 0.5 * float(D_m)
    omega = 2.0 * math.pi * float(rpm) / 60.0
    V_S = max(float(cond.ship_speed_ms), 0.1)

    vx = np.maximum(V_S * (1.0 - wa) + float(u_a), 0.02 * V_S)
    vt = np.maximum(omega * r - V_S * wt - float(u_t), 0.05 * omega * max(r, 1e-3))
    vr2 = vx * vx + vt * vt
    beta_i_th = np.arctan2(vx, vt)

    # Unsteady 3D gust attenuation (Sears factor ~ 1 / sqrt(1 + 2*pi*k_red) prevents quasisteady over-prediction)
    bi_mean = float(np.mean(beta_i_th))
    alpha_th = (float(phi_rad) - bi_mean) + 0.72 * (bi_mean - beta_i_th)

    p_loc = np.maximum(
        float(cond.p_atm)
        + float(cond.rho) * G_ACCEL * (float(cond.shaft_immersion_m) - r * np.cos(th) - float(cond.wave_trough_m))
        - float(cond.p_vapour),
        1_500.0,
    )
    sigma_v = p_loc / np.maximum(0.5 * float(cond.rho) * vr2, 1.0)
    return {"theta_rad": th, "alpha_rad": alpha_th, "sigma_v": sigma_v, "V_R": np.sqrt(vr2)}


def _sheet_cavitation_extent_pct(xi_u: np.ndarray, cp_u: np.ndarray, sigma_v: float) -> float:
    """Estimate leading-edge suction sheet cavitation chord fraction [%] where ``-Cp_upper(xi) > sigma_v``."""
    cavitating = (-cp_u > float(sigma_v)) & (xi_u <= 0.65)
    if not np.any(cavitating):
        return 0.0
    return float(100.0 * np.max(xi_u[cavitating]))


def optimize_station_chord_and_section(
    *,
    r_over_R: float,
    Z: int,
    D_m: float,
    rpm: float,
    gamma_m2s: float,
    V_R_mean: float,
    beta_i_rad: float,
    u_a: float,
    u_t: float,
    t_max_m: float,
    cond: OperatingCondition,
    wake: WakeField3D,
    spec: BladeDesignSpec,
    chord_init_m: Optional[float] = None,
    skew_rad: float = 0.0,
    rake_gen_m: float = 0.0,
) -> Tuple[RadialStation, Dict[str, Any]]:
    """Size minimum-drag chord ``c(r)`` and synthesize the station hydrofoil so the 360-deg wake trajectory
    ``(alpha(r, theta), sigma_v(r, theta))`` satisfies:
    - Zero face cavitation with margin ``>= spec.face_cavitation_margin_deg``
    - Zero mid-chord bubble cavitation
    - Suction-side sheet cavitation extent ``<= spec.max_back_cavitation_pct``.
    """
    r_m = float(r_over_R) * 0.5 * float(D_m)
    max_geom_chord = min(0.52 * float(D_m), 0.78 * 2.0 * math.pi * max(r_m, 0.1 * D_m) / float(Z))
    min_geom_chord = max(3.5 * float(t_max_m), 0.055 * float(D_m) / float(Z))

    c_lo = min_geom_chord
    if chord_init_m is not None and chord_init_m > 0:
        c_try = float(np.clip(chord_init_m * 0.85, c_lo, max_geom_chord))
    else:
        c_try = float(np.clip(2.0 * abs(float(gamma_m2s)) / (max(float(V_R_mean), 0.5) * 0.45), c_lo, max_geom_chord))

    nu = cond.nu
    face_margin_rad = math.radians(float(spec.face_cavitation_margin_deg))
    sf_cav = max(float(spec.cavitation_safety_factor), 1.0)
    max_back_pct = float(spec.max_back_cavitation_pct)

    best_station: Optional[RadialStation] = None
    best_diag: Dict[str, Any] = {}

    for step in range(8):
        cl_des = 2.0 * float(gamma_m2s) / max(float(V_R_mean) * c_try, 1e-6)
        tc = float(t_max_m) / c_try
        Re_c = float(V_R_mean) * c_try / max(nu, 1e-9)

        # Estimate circumferential incidence swing around beta_i_rad
        traj0 = circumferential_cavitation_trajectory(r_over_R, D_m, rpm, beta_i_rad, cond, wake, u_a=u_a, u_t=u_t)
        da_min = float(np.min(traj0["alpha_rad"]))
        da_max = float(np.max(traj0["alpha_rad"]))

        st = synthesize_station(
            r_over_R=r_over_R,
            D_m=D_m,
            chord_m=c_try,
            t_over_c=tc,
            cl_design=cl_des,
            beta_i_rad=beta_i_rad,
            gamma_m2s=gamma_m2s,
            mode=spec.section_mode,
            alpha_swing_rad=(da_min, da_max),
            Re_c=Re_c,
            k_p_m=spec.surface_roughness_kp_m,
            skew_rad=skew_rad,
            rake_gen_m=rake_gen_m,
        )

        pre = hess_smith_precompute(st, n_panels=112)
        traj = circumferential_cavitation_trajectory(r_over_R, D_m, rpm, st.phi_rad, cond, wake, u_a=u_a, u_t=u_t)
        a_th = traj["alpha_rad"]
        sig_th = traj["sigma_v"] / sf_cav

        # Evaluate bucket at trajectory angles shifted by -face_margin_rad on face check
        bkt_traj = brockett_cavitation_bucket(st, a_th, precomputed=pre)
        bkt_face_guard = brockett_cavitation_bucket(st, a_th - face_margin_rad, precomputed=pre)

        face_ok = bool(np.all(bkt_face_guard["sigma_face_sheet"] <= sig_th))
        bubble_ok = bool(np.all(bkt_traj["sigma_bubble_midchord"] <= sig_th))

        # Worst-case back sheet extent at peak angle / minimum sigma
        i_worst = int(np.argmax(bkt_traj["sigma_back_sheet"] - sig_th))
        hs_worst = hess_smith_cp(st, float(a_th[i_worst]), precomputed=pre, include_bl=False)
        back_pct = _sheet_cavitation_extent_pct(hs_worst["xi_upper"], hs_worst["Cp_upper"], float(sig_th[i_worst]))
        back_ok = back_pct <= max_back_pct + 1e-6

        full_bkt = brockett_cavitation_bucket(st, precomputed=pre)
        best_station = st
        best_diag = {
            "r_over_R": float(r_over_R),
            "chord_m": c_try,
            "cl_design": cl_des,
            "t_over_c": tc,
            "cd_viscous": st.cd_viscous,
            "face_cavitation_ok": face_ok,
            "bubble_cavitation_ok": bubble_ok,
            "back_sheet_pct": back_pct,
            "back_cavitation_ok": back_ok,
            "passes_all": bool(face_ok and bubble_ok and back_ok),
            "sigma_min_local": float(np.min(traj["sigma_v"])),
            "alpha_min_deg": float(np.degrees(np.min(a_th))),
            "alpha_max_deg": float(np.degrees(np.max(a_th))),
            "bucket_min_sigma": full_bkt["sigma_min_bucket"],
        }

        if (face_ok and bubble_ok and back_ok) or c_try >= max_geom_chord - 1e-6:
            break
        # Grow chord smoothly toward relieving bubble/face/sheet violation
        c_try = min(c_try * 1.16, max_geom_chord)

    assert best_station is not None
    return best_station, best_diag


def synthesize_blade_geometry(
    spec: BladeDesignSpec,
    ll_sol: LiftingLineSolution,
    wake: WakeField3D,
    *,
    Z: Optional[int] = None,
    D_m: Optional[float] = None,
    rpm: Optional[float] = None,
) -> Tuple[BladeGeometry, Dict[str, Any]]:
    """Synthesize a fair, radially smoothed 3D :class:`BladeGeometry` from a :class:`LiftingLineSolution`."""
    cond = spec.primary_condition
    Zi = int(Z if Z is not None else (spec.Z or 4))
    D = float(D_m if D_m is not None else (spec.D_m or 2.0 * float(ll_sol.r_m[-1] / ll_sol.r_over_R[-1])))
    rpm_val = float(rpm if rpm is not None else (cond.shaft_rpm or 120.0))

    n_st = max(int(spec.n_radial), 11)
    xh = float(spec.hub_ratio)
    is_duct = bool(
        getattr(spec, "nozzle", None) is not None
        and getattr(spec.nozzle, "enabled", False)
        and str(getattr(spec.nozzle, "profile", "none") or "none").strip().lower() != "none"
    )
    u_lin = np.linspace(0.0, 1.0, n_st)
    # Cosine-blend outer radial spacing so open-water elliptical tips are smoothly resolved up to 0.995R without facets
    u_rad = u_lin if is_duct else (0.65 * u_lin + 0.35 * np.sin(0.5 * math.pi * u_lin))
    xr_end = 0.996 if is_duct else 0.995
    xr_grid = xh + 0.015 + (xr_end - (xh + 0.015)) * u_rad

    gamma_g = np.interp(xr_grid, ll_sol.r_over_R, ll_sol.gamma_m2s)
    vr_g = np.interp(xr_grid, ll_sol.r_over_R, ll_sol.V_R)
    bi_g = np.interp(xr_grid, ll_sol.r_over_R, ll_sol.beta_i_rad)
    ua_g = np.interp(xr_grid, ll_sol.r_over_R, ll_sol.u_a)
    ut_g = np.interp(xr_grid, ll_sol.r_over_R, ll_sol.u_t)
    c_init_g = np.interp(xr_grid, ll_sol.r_over_R, ll_sol.chord_m) if len(ll_sol.chord_m) else np.full(n_st, 0.18 * D)
    t_max_g = structural_thickness_over_D(xr_grid, Zi, cond.thrust_req_N, D, material=spec.material) * D

    # Smooth balanced skew distribution (0 deg on MARIN Ka ducted rotors; balanced forward knee + aft sweep on open rotors)
    s_norm = np.clip((xr_grid - xh) / max(1.0 - xh, 1e-6), 0.0, 1.0)
    if is_duct or not spec.optimize_skew:
        skew_deg_g = np.zeros_like(xr_grid)
    else:
        skew_deg_g = float(spec.max_skew_deg) * (1.20 * (s_norm ** 2.15) - 0.20 * np.sin(math.pi * s_norm))
    skew_rad_g = np.radians(skew_deg_g)
    rake_gen_g = np.zeros_like(xr_grid) if is_duct else (0.5 * D * xr_grid * math.tan(math.radians(float(spec.rake_deg))))

    raw_chords = np.zeros(n_st, dtype=float)
    diag_list: List[Dict[str, Any]] = []
    for i in range(n_st):
        _, dg = optimize_station_chord_and_section(
            r_over_R=float(xr_grid[i]), Z=Zi, D_m=D, rpm=rpm_val,
            gamma_m2s=float(gamma_g[i]), V_R_mean=float(vr_g[i]), beta_i_rad=float(bi_g[i]),
            u_a=float(ua_g[i]), u_t=float(ut_g[i]), t_max_m=float(t_max_g[i]),
            cond=cond, wake=wake, spec=spec, chord_init_m=float(c_init_g[i]),
            skew_rad=float(skew_rad_g[i]), rake_gen_m=float(rake_gen_g[i]),
        )
        raw_chords[i] = dg["chord_m"]
        diag_list.append(dg)

    # Project stationwise cavitation chords onto a single C^2-smooth analytical marine propeller planform
    # (Oosterveld MARIN Ka when ducted; Wageningen/Kuiper C^2 elliptical-tip planform when open) — zero station kinks!
    from . import fspline

    a0_disk = max(0.25 * math.pi * D * D, 1e-9)
    ae_raw = float(Zi) * float(np.trapezoid(raw_chords, xr_grid * 0.5 * D)) / a0_disk
    mid_mask = (xr_grid >= 0.45) & (xr_grid <= 0.86)
    is_unadapted_stock = (
        not is_duct
        and not bool(getattr(spec, "optimize_skew", True))
        and not bool(getattr(spec, "auto_mitigate_cavitation_urn", True))
        and float(getattr(spec, "tip_unloading", 0.12)) < 0.08
    )
    tip_full_plan = 0.28 if is_unadapted_stock else 0.50
    unit_plan = fspline.fspline_chord_outline(
        xr_grid, hub_ratio=xh, Z=Zi, ae_a0=1.0, r_cmax=0.67, c_root_ratio=0.62, tip_fullness=tip_full_plan, kaplan_duct=is_duct,
    ) * D
    ae_req_80 = float(np.percentile(raw_chords[mid_mask] / np.maximum(unit_plan[mid_mask], 1e-6), 80)) if np.any(mid_mask) else ae_raw
    ae_floor = float(getattr(spec, "min_expanded_area_ratio", None) or (0.55 if is_duct else 0.44))
    ae_ceil_spec = getattr(spec, "max_expanded_area_ratio", None)
    default_ceil = (0.155 * float(Zi)) if is_unadapted_stock else min(0.185 * float(Zi), 0.78 if is_duct else 0.88)
    ae_ceil = float(ae_ceil_spec) if ae_ceil_spec is not None else default_ceil
    ae_target = float(
        np.clip(max(ae_raw, 0.96 * ae_req_80, ae_floor), ae_floor, max(ae_ceil, ae_floor + 0.02))
    )
    smooth_chords = fspline.fspline_chord_outline(
        xr_grid, hub_ratio=xh, Z=Zi, ae_a0=ae_target, r_cmax=0.67, c_root_ratio=(0.69 if is_duct else 0.62),
        tip_fullness=tip_full_plan, kaplan_duct=is_duct,
    ) * D

    # Smooth C^inf thickness envelope ensuring healthy cavitation nose radius without slope kinks
    toc_floor = np.interp(xr_grid, [0.20, 0.65, 1.00], [0.055, 0.030, 0.022])
    t_smooth_g = ((t_max_g ** 6) + ((toc_floor * smooth_chords) ** 6)) ** (1.0 / 6.0)

    stations: List[RadialStation] = []
    for i in range(n_st):
        c_f = float(smooth_chords[i])
        # Smoothly unload section lift coefficient approaching tip so f_0/c tapers monotonically (zero tip hook!)
        tip_taper_cl = 1.0 if is_duct else float(np.sqrt(np.clip(1.0 - 0.88 * (s_norm[i] ** 2.6), 0.08, 1.0)))
        cl_raw = (2.0 * float(gamma_g[i]) / max(float(vr_g[i]) * c_f, 1e-6)) * tip_taper_cl
        cl_cap = (0.44 - 0.14 * float(s_norm[i])) if is_duct else (0.52 - 0.18 * (float(s_norm[i]) ** 1.4))
        cl_f = cl_cap * math.tanh(cl_raw / max(cl_cap, 1e-4))
        tc_f = float(t_smooth_g[i]) / c_f
        traj0 = circumferential_cavitation_trajectory(float(xr_grid[i]), D, rpm_val, float(bi_g[i]), cond, wake, u_a=float(ua_g[i]), u_t=float(ut_g[i]))
        st = synthesize_station(
            r_over_R=float(xr_grid[i]), D_m=D, chord_m=c_f, t_over_c=tc_f, cl_design=cl_f,
            beta_i_rad=float(bi_g[i]), gamma_m2s=float(gamma_g[i]), mode=spec.section_mode,
            alpha_swing_rad=(float(np.min(traj0["alpha_rad"])), float(np.max(traj0["alpha_rad"]))),
            Re_c=float(vr_g[i]) * c_f / max(cond.nu, 1e-9),
            k_p_m=spec.surface_roughness_kp_m,
            skew_rad=float(skew_rad_g[i]), rake_gen_m=float(rake_gen_g[i]),
        )
        stations.append(st)

    # Project radial pitch P(r)/D onto a smooth 4-control-point clamped cubic B-Spline (eliminates root/tip pitch cliffs!)
    pds_raw = np.array([s.pitch_over_D for s in stations], dtype=float)
    pd07_est = float(np.interp(0.70, xr_grid, pds_raw))
    if is_duct:
        pds_fair = pd07_est * (0.985 + 0.022 * np.sin(math.pi * s_norm) - 0.012 * (s_norm ** 2))
    else:
        dp_r = float(np.clip(pds_raw[0] / max(pd07_est, 1e-6) - 1.0, -0.14, 0.02))
        dp_t = float(np.clip(pds_raw[-1] / max(pd07_est, 1e-6) - 1.0, -0.14, -0.02))
        pds_fair = fspline.fspline_pitch_distribution(xr_grid, hub_ratio=xh, pd_07=pd07_est, dpd_root=dp_r, dpd_tip=dp_t)
    for i, st in enumerate(stations):
        st.pitch_over_D = float(pds_fair[i])
        st.pitch_m = float(pds_fair[i]) * D
        st.phi_rad = math.atan2(st.pitch_m, 2.0 * math.pi * st.r_m)

    hub_prof = (
        build_spherical_cpp_hub(D, hub_ratio=xh, spindle=spec.spindle)
        if spec.kind == PropulsorKind.CPP.value
        else build_monobloc_fpp_hub(D, hub_ratio=xh, root_chord_axial_m=stations[0].chord_m * math.sin(stations[0].phi_rad))
    )
    r1, r2 = compound_root_fillet_radii(stations[0].t_max_m, stations[0].chord_m)

    geom = BladeGeometry(
        Z=Zi,
        D_m=D,
        hub_ratio=xh,
        hand=spec.hand,
        kind=spec.kind,
        stations=stations,
        spindle=spec.spindle,
        hub_x_m=hub_prof.x_m,
        hub_r_m=hub_prof.r_m,
        disk_center_cfd_m=list(spec.disk_center_cfd_m),
        root_fillet_r1_m=r1,
        root_fillet_r2_m=r2,
        metadata={"section_mode": spec.section_mode, "rpm_design": rpm_val},
    )
    return geom, {"stations_cavitation": diag_list, "AE_A0": geom.expanded_area_ratio, "P_D_07": geom.pitch_07_over_D}


# --------------------------------------------------------------------------------------
# Curve 7: Parametric 2D Hydrofoil Section Parameterization, Radial Blending & Extraction
# --------------------------------------------------------------------------------------
def mobius_chord_warp(xi: np.ndarray, x_target: float, x_ref: float) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth diffeomorphic Moebius warp ``s(xi) = (a * xi) / ((1 - xi) + a * xi)`` on ``[0, 1]`` mapping
    ``xi = x_target`` to ``s = x_ref`` with ``ds/dxi > 0`` everywhere and preserving ``sqrt(xi)`` LE nose order.
    """
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    xt = float(np.clip(x_target, 0.15, 0.85))
    xr = float(np.clip(x_ref, 0.15, 0.85))
    a = (xr * (1.0 - xt)) / max((1.0 - xr) * xt, 1.0e-9)
    denom = np.maximum((1.0 - x) + a * x, 1.0e-12)
    s = np.clip((a * x) / denom, 0.0, 1.0)
    ds_dxi = a / (denom * denom)
    return s, ds_dxi


def _unit_thickness_family(xi: np.ndarray, family: str, r_over_R: float = 0.70) -> Tuple[np.ndarray, float]:
    """Return unit half-thickness ``y_t(xi)`` (peaking at 0.50 so ``max(2*y_t) == 1``) and its native peak ``xi_ref``."""
    fam = str(family or "naca66_a08").strip().lower()
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    if fam in ("elliptic_structural", "naca00xx", "elliptic_root"):
        yt = naca00xx_thickness(x, 1.0, sharp_te=True)
        yt = np.maximum(yt, 0.0)
        yt *= 0.5 / max(float(np.max(yt)), 1.0e-12)
        return yt, 0.3002
    if fam in ("bseries_ogival", "bseries_exact", "wageningen"):
        _, _, yt_bs, _ = bseries_exact_section(x, 1.0, 0.0, r_over_R=r_over_R, te_thickness_over_c=0.0)
        yt_bs = np.maximum(yt_bs, 0.0)
        yt_bs *= 0.5 / max(float(np.max(yt_bs)), 1.0e-12)
        xm_bs = float(np.interp(np.clip(r_over_R, 0.2, 1.0), [0.2, 0.5, 0.7, 0.85, 1.0], [0.35, 0.35, 0.42, 0.50, 0.50]))
        return yt_bs, xm_bs
    if fam in ("eppler_rooftop", "inverse_eppler", "eppler"):
        yt_ep = eppler_blended_thickness(x, 1.0, nose_fullness=0.36, peak_shift=-0.02, te_thickness_over_c=0.0)
        yt_ep = np.maximum(yt_ep, 0.0)
        yt_ep *= 0.5 / max(float(np.max(yt_ep)), 1.0e-12)
        i_pk = int(np.argmax(yt_ep))
        return yt_ep, float(np.clip(x[i_pk], 0.35, 0.50))
    # Default: NACA 66 (DTMB modified) / Kaplan outer hydrofoil
    yt_66 = naca66_dtmb_thickness(x, 1.0, te_thickness_over_c=0.0)
    yt_66 = np.maximum(yt_66, 0.0)
    yt_66 *= 0.5 / max(float(np.max(yt_66)), 1.0e-12)
    return yt_66, 0.4500


def _unit_camber_family(xi: np.ndarray, family: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return unit camberline ``y_c(xi)`` (peaking at 1.0), ``dy_c/dxi``, and its native peak ``xi_ref``."""
    fam = str(family or "eppler_rooftop").strip().lower()
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    if fam in ("bseries_ogival", "bseries_exact", "kaplan_plano_convex", "parabolic", "elliptic_structural"):
        yc = 4.0 * x * (1.0 - x)
        dyc = 4.0 * (1.0 - 2.0 * x)
        return yc, dyc, 0.5000
    if fam in ("naca66_a08", "naca_a08"):
        yc_raw, dyc_raw, _ = naca_a_meanline(x, 1.0, a=0.80, modified=True)
    else:
        yc_raw, dyc_raw, _, _ = eppler_rooftop_meanline(x, 1.0, a_roof=0.80, xi_nose=0.045, recovery_exp=1.05)
    pk = max(float(np.max(np.abs(yc_raw))), 1.0e-9)
    yc_u = yc_raw / pk
    dyc_u = dyc_raw / pk
    i_pk = int(np.argmax(yc_u))
    return yc_u, dyc_u, float(np.clip(x[i_pk], 0.40, 0.55))


def synthesize_parametric_2d_foil(
    xi: np.ndarray,
    *,
    r_over_R: float,
    hub_ratio: float = 0.20,
    t_over_c: float = 0.06,
    f_over_c: float = 0.020,
    foil_root_family: str = "elliptic_structural",
    foil_tip_family: str = "eppler_rooftop",
    r_blend_center: float = 0.42,
    x_tmax: float = 0.45,
    x_fmax: float = 0.48,
    r_le_scale: float = 1.15,
    te_thickness_over_c: float = 0.0040,
) -> Dict[str, Any]:
    """Synthesize a C2 radially blended 2D hydrofoil section with controllable ``(x_tmax, x_fmax, r_le_scale, t_TE/c)``."""
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    xr = float(np.clip(r_over_R, 0.10, 1.00))
    xh = float(np.clip(hub_ratio, 0.10, 0.45))
    tc = float(np.clip(t_over_c, 0.005, 0.36))
    fc = float(f_over_c)
    t_te = float(np.clip(te_thickness_over_c, 0.0008, min(0.35 * tc, 0.025)))

    root_fam = str(foil_root_family or "elliptic_structural").strip().lower()
    tip_fam = str(foil_tip_family or "eppler_rooftop").strip().lower()
    rc = float(np.clip(r_blend_center, xh + 0.04, 0.78))
    hw = 0.14
    if root_fam == tip_fam:
        w_tip = 1.0
    else:
        tau = float(np.clip((xr - (rc - hw)) / (2.0 * hw), 0.0, 1.0))
        w_tip = (tau ** 3) * (10.0 - 15.0 * tau + 6.0 * (tau ** 2))

    # Effective chordwise max-thickness and max-camber targets across the radial root-to-tip blend
    xt_root = 0.36 if "elliptic" in root_fam else (0.38 if "bseries" in root_fam else float(x_tmax))
    xt_eff = (1.0 - w_tip) * xt_root + w_tip * float(np.clip(x_tmax, 0.30, 0.56))
    xf_root = 0.48 if "elliptic" in root_fam else float(x_fmax)
    xf_eff = (1.0 - w_tip) * xf_root + w_tip * float(np.clip(x_fmax, 0.32, 0.62))

    # 1. Blended unit half-thickness warped cleanly so its global maximum occurs at xi == xt_eff
    _, x_ref_r = _unit_thickness_family(x, root_fam, r_over_R=xr)
    _, x_ref_t = _unit_thickness_family(x, tip_fam, r_over_R=xr)
    s_r, _ = mobius_chord_warp(x, xt_eff, x_ref_r)
    s_t, _ = mobius_chord_warp(x, xt_eff, x_ref_t)
    yt_r, _ = _unit_thickness_family(s_r, root_fam, r_over_R=xr)
    yt_t, _ = _unit_thickness_family(s_t, tip_fam, r_over_R=xr)
    yt_unit = (1.0 - w_tip) * yt_r + w_tip * yt_t
    yt_unit[0] = 0.0
    yt_unit[-1] = 0.0
    yt_unit *= 0.5 / max(float(np.max(yt_unit)), 1.0e-12)

    # Apply localized leading-edge nose-radius factor r_le_scale without disturbing x_tmax (xi >= 0.28 untouched)
    rle_mult_root = max(float(r_le_scale), 1.40) if "elliptic" in root_fam else float(r_le_scale)
    rle_scale_eff = float(np.clip((1.0 - w_tip) * rle_mult_root + w_tip * float(r_le_scale), 0.35, 2.40))
    idx_le = int(np.argmax(x > 1.0e-4))
    if idx_le > 0 and x[idx_le] < 0.03:
        c0_cur = float(yt_unit[idx_le]) / math.sqrt(float(x[idx_le]))
        rle_cur_unit = max(0.5 * c0_cur * c0_cur, 0.04)
        rle_tgt_unit = 0.448 * rle_scale_eff
        amp_le = float(np.clip(math.sqrt(rle_tgt_unit / rle_cur_unit), 0.55, 1.85))
        w_nose = np.exp(-14.0 * (x ** 1.35))
        yt_unit = yt_unit * (1.0 + (amp_le - 1.0) * w_nose)
        yt_unit *= 0.5 / max(float(np.max(yt_unit)), 1.0e-12)

    yt_c = tc * yt_unit * (1.0 - 0.5 * (t_te / max(tc, 1.0e-9)) * (x ** 1.5)) + 0.5 * t_te * x
    yt_c[0] = 0.0

    # 2. Blended unit camberline warped cleanly so its global maximum occurs at xi == xf_eff
    if abs(fc) < 1.0e-9:
        yc_c = np.zeros_like(x)
        dyc_dxi = np.zeros_like(x)
    else:
        _, _, xf_ref_r = _unit_camber_family(x, root_fam)
        _, _, xf_ref_t = _unit_camber_family(x, tip_fam)
        sc_r, dsc_r = mobius_chord_warp(x, xf_eff, xf_ref_r)
        sc_t, dsc_t = mobius_chord_warp(x, xf_eff, xf_ref_t)
        ycr, dycr, _ = _unit_camber_family(sc_r, root_fam)
        yct, dyct, _ = _unit_camber_family(sc_t, tip_fam)
        yc_u = (1.0 - w_tip) * ycr + w_tip * yct
        dyc_u = (1.0 - w_tip) * (dycr * dsc_r) + w_tip * (dyct * dsc_t)
        pk_c = max(float(np.max(np.abs(yc_u))), 1.0e-9)
        yc_c = (yc_u / pk_c) * fc
        dyc_dxi = (dyc_u / pk_c) * fc
        yc_c[0] = 0.0
        yc_c[-1] = 0.0

    xu_c, yu_c, xl_c, yl_c = _combine_camber_and_thickness(x, yc_c, dyc_dxi, yt_c)
    r_le_over_c = 0.0
    if idx_le > 0 and x[idx_le] > 0.0:
        c0_f = float(yt_c[idx_le]) / math.sqrt(float(x[idx_le]))
        r_le_over_c = 0.5 * c0_f * c0_f

    yt_intr = np.maximum(yt_c - yt_c[-1] * x, 0.0) if len(yt_c) >= 3 else yt_c
    xt_meas = _subgrid_peak_xi(x, yt_intr, default_xi=float(xt_eff))
    xf_meas = _subgrid_peak_xi(x, np.abs(yc_c), default_xi=float(xf_eff)) if abs(fc) > 1.0e-5 else 0.50

    return {
        "xi": x,
        "yc_over_c": yc_c,
        "dyc_dxi": dyc_dxi,
        "yt_over_c": yt_c,
        "x_upper": xu_c,
        "y_upper": yu_c,
        "x_lower": xl_c,
        "y_lower": yl_c,
        "blend_weight_tip": float(w_tip),
        "x_tmax_eff": float(xt_eff),
        "x_fmax_eff": float(xf_eff),
        "x_tmax_measured": float(xt_meas),
        "x_fmax_measured": float(xf_meas),
        "r_le_over_c": float(r_le_over_c),
        "te_thickness_over_c": float(2.0 * yt_c[-1]),
        "foil_family_active": tip_fam if w_tip >= 0.5 else root_fam,
    }


def _subgrid_peak_xi(xi: np.ndarray, y_abs: np.ndarray, default_xi: float = 0.45) -> float:
    """Quadratic 3-point sub-grid peak location in ``(0, 1)``."""
    if len(xi) < 3 or float(np.max(y_abs)) <= 1.0e-12:
        return float(default_xi)
    i = int(np.argmax(y_abs))
    if 0 < i < len(xi) - 1:
        x0, x1, x2 = float(xi[i - 1]), float(xi[i]), float(xi[i + 1])
        y0, y1, y2 = float(y_abs[i - 1]), float(y_abs[i]), float(y_abs[i + 1])
        # Fit local quadratic through (x0,y0), (x1,y1), (x2,y2)
        d01, d12, d02 = x0 - x1, x1 - x2, x0 - x2
        denom = d01 * d12 * d02
        if abs(denom) > 1.0e-18:
            a_q = (d12 * (y0 - y1) - d01 * (y1 - y2)) / denom
            b_q = ((x1 * x1 - x2 * x2) * (y0 - y1) - (x0 * x0 - x1 * x1) * (y1 - y2)) / (-denom)
            if a_q < -1.0e-12:
                x_pk = -0.5 * b_q / a_q
                if x0 <= x_pk <= x2:
                    return float(x_pk)
    return float(xi[i])


def extract_2d_foil_section_metrics(st: RadialStation, D_m: float) -> Dict[str, Any]:
    """Measure true 2D hydrofoil geometric parameters ``(x_tmax, x_fmax, r_le_over_c, te_thickness_over_c)``
    and normalized section coordinates from a :class:`RadialStation`.
    """
    c = max(float(st.chord_m), 1.0e-9)
    D = max(float(D_m), 1.0e-9)
    xi = np.asarray(st.xi, dtype=float)
    yt_c = np.asarray(st.y_thick, dtype=float) / c
    yc_c = np.asarray(st.y_camber, dtype=float) / c
    xu_c = np.asarray(st.s_upper, dtype=float) / c + 0.5
    yu_c = np.asarray(st.y_upper, dtype=float) / c
    xl_c = np.asarray(st.s_lower, dtype=float) / c + 0.5
    yl_c = np.asarray(st.y_lower, dtype=float) / c

    # Subtract trailing-edge linear wedge when measuring intrinsic max-thickness station x_tmax
    yt_intrinsic = np.maximum(yt_c - yt_c[-1] * xi, 0.0) if len(yt_c) >= 3 else yt_c
    x_tmax_val = _subgrid_peak_xi(xi, yt_intrinsic, default_xi=0.45)
    x_fmax_val = _subgrid_peak_xi(xi, np.abs(yc_c), default_xi=0.48) if abs(float(st.f_over_c)) > 1.0e-5 else 0.50

    idx_le = int(np.argmax(xi > 1.0e-4)) if len(xi) > 1 else 0
    if idx_le > 0 and xi[idx_le] > 0.0:
        c0 = float(yt_c[idx_le]) / math.sqrt(float(xi[idx_le]))
        r_le_c = 0.5 * c0 * c0
    else:
        r_le_c = 0.448 * (float(st.t_over_c) ** 2)

    t_te_c = float(st.te_thickness_m) / c if float(st.te_thickness_m) > 0.0 else (float(2.0 * yt_c[-1]) if len(yt_c) else 0.004)
    x_g_over_d = (float(st.rake_gen_m) + float(st.r_m) * float(st.skew_rad) * math.tan(float(st.phi_rad))) / D

    return {
        "r_over_R": round(float(st.r_over_R), 4),
        "r_m": round(float(st.r_m), 5),
        "chord_m": round(c, 5),
        "c_over_D": round(c / D, 5),
        "phi_deg": round(math.degrees(float(st.phi_rad)), 3),
        "pitch_over_D": round(float(st.pitch_over_D), 5),
        "skew_deg": round(float(st.skew_deg), 3),
        "x_G_over_D": round(x_g_over_d, 5),
        "t_over_c": round(float(st.t_max_m) / c, 5),
        "f_over_c": round(float(st.f_over_c), 5),
        "x_tmax": round(x_tmax_val, 4),
        "x_fmax": round(x_fmax_val, 4),
        "r_le_over_c": round(r_le_c, 6),
        "te_thickness_over_c": round(t_te_c, 5),
        "xi": [round(float(v), 5) for v in xi],
        "x_upper": [round(float(v), 5) for v in xu_c],
        "y_upper": [round(float(v), 5) for v in yu_c],
        "x_lower": [round(float(v), 5) for v in xl_c],
        "y_lower": [round(float(v), 5) for v in yl_c],
        "y_camber": [round(float(v), 5) for v in yc_c],
    }
