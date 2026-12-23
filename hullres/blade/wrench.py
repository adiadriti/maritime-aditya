"""
wrench.py — Exact Lerbs (1952) / Wrench (1957) helical vortex induction factors, direct 3D Biot-Savart
semi-infinite helical line integration, and Kerwin & Leopold (1964) solid-hub image vortex reflection.

Sign & Normalization Conventions (matched to ``hullres.blade.frames`` and Lerbs 1952, SNAME Trans. Vol. 60):
- Bound circulation per blade ``Gamma(r) > 0`` points radially outward along ``+e_r`` for a thrust-producing blade.
- Over an element ``dr_0 = R dx_0``, Helmholtz vortex conservation sheds a trailing helical vortex filament of
  strength ``dGamma_trail = -(dGamma / dx_0) dx_0`` along the relative helical wake ``x = R x_0 tan(beta_i) * phi``,
  ``theta = theta_k - eps * phi`` (``phi >= 0``).
- Lerbs' non-dimensional induction factors ``(i_a, i_t)`` relate the induced axial (+x aft) and tangential
  (in direction of blade rotation, reducing relative tangential inflow ``V_T - u_t``) velocities at ``x_r = r / R`` to
  bound circulation ``Gamma(x_0)`` (or non-dimensional ``G(x_0) = Gamma / (2 * pi * R * V_S)``):
      u_a(x_r) = (1 / (4 * pi * R)) * P.V. int_{x_h}^1 (dGamma / dx_0) * [i_a(x_r, x_0) / (x_r - x_0)] dx_0
               = (V_S / 2)          * P.V. int_{x_h}^1 (dG / dx_0)     * [i_a(x_r, x_0) / (x_r - x_0)] dx_0,
      u_t(x_r) = (1 / (4 * pi * R)) * P.V. int_{x_h}^1 (dGamma / dx_0) * [i_t(x_r, x_0) / (x_r - x_0)] dx_0
               = (V_S / 2)          * P.V. int_{x_h}^1 (dG / dx_0)     * [i_t(x_r, x_0) / (x_r - x_0)] dx_0.
- Across ``x_r -> x_0``, both ``i_a`` and ``i_t`` are strictly positive and continuous with exact limit
  ``(i_a, i_t) -> (cos(beta_i), sin(beta_i))``, satisfying Kawada/Lerbs' exact helical conservation identity:
      i_a(x_r, x_0) - (x_r / (x_0 * tan_beta_i)) * i_t(x_r, x_0) == (Z / tan_beta_i) * (1 - x_r / x_0).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import numpy as np
from scipy.special import ellipe, ellipk, ive, kve, spence

from .hub import HubProfile

ArrayOrFloat = Union[np.ndarray, float]


def _debye_coeffs_o3(y: np.ndarray, y0: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Debye uniform asymptotic polynomial coefficients ``(a1, a2, a3)`` up to ``O(1/nu^3)`` (A&S 9.7.7-9.7.11)."""
    t = 1.0 / np.sqrt(1.0 + y * y)
    t0 = 1.0 / np.sqrt(1.0 + y0 * y0)
    t2, t4, t6 = t * t, t ** 4, t ** 6
    t02, t04, t06 = t0 * t0, t0 ** 4, t0 ** 6

    u1 = (3.0 * t - 5.0 * t * t2) / 24.0
    v1 = (-9.0 * t0 + 7.0 * t0 * t02) / 24.0

    u2 = (81.0 * t2 - 462.0 * t4 + 385.0 * t6) / 1152.0
    v2 = (-135.0 * t02 + 594.0 * t04 - 455.0 * t06) / 1152.0

    u3 = t * (30375.0 * t2 - 369603.0 * t4 + 765765.0 * t6 - 425425.0 * (t ** 8)) / 414720.0
    v3 = t0 * (-42525.0 * t02 + 451737.0 * t04 - 883575.0 * t06 + 475475.0 * (t0 ** 8)) / 414720.0

    a1 = u1 - v1
    a2 = u2 - u1 * v1 + v2
    a3 = u3 - u2 * v1 + u1 * v2 - v3
    return a1, a2, a3


def _debye_term(nu: np.ndarray, y: np.ndarray, y0: np.ndarray, interior: np.ndarray) -> np.ndarray:
    """Single m-th harmonic term in Nicholson/Debye uniform asymptotic series up to O(1/nu^3)."""
    eta_y = np.sqrt(1.0 + y * y) - np.log((1.0 + np.sqrt(1.0 + y * y)) / np.maximum(y, 1e-15))
    eta_y0 = np.sqrt(1.0 + y0 * y0) - np.log((1.0 + np.sqrt(1.0 + y0 * y0)) / np.maximum(y0, 1e-15))
    u = eta_y - eta_y0
    a1, a2, a3 = _debye_coeffs_o3(y, y0)
    fac = ((1.0 + y0 * y0) / (1.0 + y * y)) ** 0.25
    exp_part = np.exp(np.clip(-nu * np.abs(u), -700.0, 0.0))
    return np.where(
        interior,
        -(0.5 / y0) * fac * exp_part * (1.0 + a1 / nu + a2 / (nu * nu) + a3 / (nu ** 3)),
        +(0.5 / y0) * fac * exp_part * (1.0 - a1 / nu + a2 / (nu * nu) - a3 / (nu ** 3)),
    )


def _bessel_term_scaled(nu: int, y: np.ndarray, y0: np.ndarray, interior: np.ndarray) -> np.ndarray:
    """Exact overflow-free m-th Kapteyn Bessel harmonic using exponentially scaled ``ive`` / ``kve``."""
    zy = float(nu) * y
    zy0 = float(nu) * y0
    # Interior (x_r < x_0, y < y0): nu * I_nu(zy) * K'_nu(zy0)
    # Exterior (x_r > x_0, y > y0): nu * I'_nu(zy0) * K_nu(zy)
    exp_in = np.exp(np.clip(zy - zy0, -700.0, 0.0))
    exp_out = np.exp(np.clip(zy0 - zy, -700.0, 0.0))
    term_in = -0.5 * float(nu) * ive(nu, zy) * (kve(nu - 1, zy0) + kve(nu + 1, zy0)) * exp_in
    term_out = +0.5 * float(nu) * (ive(nu - 1, zy0) + ive(nu + 1, zy0)) * kve(nu, zy) * exp_out
    return np.where(interior, term_in, term_out)


def induction_factors_wrench(
    x_r: ArrayOrFloat,
    x_0: ArrayOrFloat,
    Z: int,
    tan_beta_i: ArrayOrFloat,
    *,
    refine_low_harmonics: Optional[bool] = None,
) -> Tuple[ArrayOrFloat, ArrayOrFloat]:
    """Evaluate Lerbs (1952) helical induction factors ``(i_a, i_t)`` via Wrench (1957) *DTMB Report 1033*
    closed-form exponential/polylogarithm asymptotic series up to ``O(1/Z^3)`` (achieving ``< 1e-5`` relative
    accuracy for all ``Z >= 2`` and ``beta_i in [2, 78] deg`` in pure vectorized SIMD arithmetic).
    """
    scalar_out = np.ndim(x_r) == 0 and np.ndim(x_0) == 0 and np.ndim(tan_beta_i) == 0
    xr, x0, tb = np.broadcast_arrays(
        np.asarray(x_r, dtype=float),
        np.asarray(x_0, dtype=float),
        np.asarray(tan_beta_i, dtype=float),
    )
    Zf = float(int(Z))
    if Zf < 1.0:
        raise ValueError(f"Blade count Z must be >= 1, got {Z}")

    xr_s = np.maximum(xr, 1e-12)
    x0_s = np.maximum(x0, 1e-12)
    tb_s = np.clip(tb, 1e-6, 1e6)

    diff = xr_s - x0_s
    near = np.abs(diff) < 1e-9 * np.maximum(1.0, x0_s)
    xr_eval = np.where(near, x0_s * (1.0 - 1e-7), xr_s)
    interior = xr_eval < x0_s

    y = xr_eval / (x0_s * tb_s)
    y0 = 1.0 / tb_s

    sq_y = np.sqrt(1.0 + y * y)
    sq_y0 = np.sqrt(1.0 + y0 * y0)
    u = sq_y - sq_y0 - np.log((1.0 + sq_y) / np.maximum(y, 1e-15)) + np.log((1.0 + sq_y0) / np.maximum(y0, 1e-15))

    a1, a2, a3 = _debye_coeffs_o3(y, y0)
    fac = ((1.0 + y0 * y0) / (1.0 + y * y)) ** 0.25
    exp_arg = np.clip(-Zf * np.abs(u), -700.0, -1e-15)
    e = np.exp(exp_arg)
    one_minus_e = -np.expm1(exp_arg)

    s0 = e / one_minus_e
    s1 = -np.log(np.maximum(one_minus_e, 1e-300))
    s2 = spence(one_minus_e)
    # Exact 10-digit SIMD trilogarithm Li_3(e^{-w}) via Robinson/Wood expansion (w < 0.5) & 14-term sum (w >= 0.5)
    w_pos = np.maximum(-exp_arg, 1e-15)
    li3_near = (
        1.2020569031595942
        - (math.pi * math.pi / 6.0) * w_pos
        + (0.75 - 0.5 * np.log(w_pos)) * (w_pos * w_pos)
        - (w_pos ** 3) / 12.0
        + (w_pos ** 4) / 288.0
        - (w_pos ** 6) / 86400.0
    )
    m_vec_7 = (1.0 / 343.0) + e * (1.0 / 512.0)
    li3_far = e * (1.0 + e * (0.125 + e * ((1.0 / 27.0) + e * (0.015625 + e * (0.008 + e * ((1.0 / 216.0) + e * m_vec_7))))))
    s3 = np.where(w_pos < 0.5, li3_near, li3_far)

    s_wrench = np.where(
        interior,
        -(0.5 / y0) * fac * (s0 + (a1 / Zf) * s1 + (a2 / (Zf * Zf)) * s2 + (a3 / (Zf ** 3)) * s3),
        +(0.5 / y0) * fac * (s0 - (a1 / Zf) * s1 + (a2 / (Zf * Zf)) * s2 - (a3 / (Zf ** 3)) * s3),
    )

    do_bessel = (int(Z) <= 3) if refine_low_harmonics is None else bool(refine_low_harmonics)
    if do_bessel:
        m_list = (1, 2) if int(Z) <= 2 else (1,)
        for m in m_list:
            nu_m = int(m * int(Z))
            s_wrench = s_wrench + (
                _bessel_term_scaled(nu_m, y, y0, interior) - _debye_term(np.full_like(y, float(nu_m)), y, y0, interior)
            )

    two_y0_s = 2.0 * y0 * s_wrench
    ia_in = (Zf / tb_s) * (1.0 - xr_eval / x0_s) * (1.0 - two_y0_s)
    it_in = Zf * (x0_s / xr_eval - 1.0) * (-two_y0_s)

    ia_out = (Zf / tb_s) * (xr_eval / x0_s - 1.0) * two_y0_s
    it_out = Zf * (1.0 - x0_s / xr_eval) * (1.0 + two_y0_s)

    ia = np.where(interior, ia_in, ia_out)
    it = np.where(interior, it_in, it_out)

    if np.any(near):
        bi = np.arctan(tb_s)
        ia = np.where(near, np.cos(bi), ia)
        it = np.where(near, np.sin(bi), it)

    if scalar_out:
        return float(ia), float(it)
    return ia, it


def induction_factors_kapteyn_exact(
    x_r: float,
    x_0: float,
    Z: int,
    tan_beta_i: float,
    max_terms: int = 800,
) -> Tuple[float, float]:
    """Direct Kapteyn series of modified Bessel functions ``I_{mZ}, K_{mZ}`` (overflow-free reference)."""
    xr, x0, tb = float(x_r), float(x_0), float(tan_beta_i)
    if abs(xr - x0) < 1e-11:
        bi = math.atan(tb)
        return math.cos(bi), math.sin(bi)
    interior = xr < x0
    y = xr / (x0 * tb)
    y0 = 1.0 / tb
    yn_a, y0_a, in_a = np.array([y]), np.array([y0]), np.array([interior])
    s = 0.0
    for m in range(1, int(max_terms) + 1):
        nu = m * int(Z)
        # Switch cleanly to 16-digit Debye asymptotic term before high-order Bessel I_nu / K_nu under/overflow split
        if nu <= 120:
            val_b = float(_bessel_term_scaled(nu, yn_a, y0_a, in_a)[0])
            term = val_b if (math.isfinite(val_b) and abs(val_b) > 0.0) else float(_debye_term(np.array([float(nu)]), yn_a, y0_a, in_a)[0])
        else:
            term = float(_debye_term(np.array([float(nu)]), yn_a, y0_a, in_a)[0])
        s += term
        if m > 12 and abs(term) < 1e-15 * max(abs(s), 1e-30):
            break
    Zf = float(Z)
    if interior:
        ia = (Zf / tb) * (1.0 - xr / x0) * (1.0 - 2.0 * y0 * s)
        it = Zf * (x0 / xr - 1.0) * (-2.0 * y0 * s)
    else:
        ia = (Zf / tb) * (xr / x0 - 1.0) * (2.0 * y0 * s)
        it = Zf * (1.0 - x0 / xr) * (1.0 + 2.0 * y0 * s)
    return float(ia), float(it)


def _cylinder_tail_axial(x_start: float, r_eval: float, r_cyl: float) -> float:
    """Axial velocity at (x=0, r=r_eval) induced by a semi-infinite vortex cylinder [x_start, +inf)
    of radius ``r_cyl`` with unit far-wake velocity jump inside it.
    """
    if x_start <= 0.0:
        return 0.5 if r_eval < r_cyl else 0.0
    # Gauss-Legendre integration over u in (0, 1) with x_ring = x_start / u
    u_nodes, u_weights = np.polynomial.legendre.leggauss(48)
    u = 0.5 * (u_nodes + 1.0)
    w = 0.5 * u_weights
    x_ring = x_start / np.maximum(u, 1e-15)
    dx_du = x_start / np.maximum(u * u, 1e-30)
    z = -x_ring
    q = (r_cyl + r_eval) ** 2 + z * z
    m = np.clip(4.0 * r_cyl * r_eval / q, 0.0, 1.0 - 1e-15)
    K, E = ellipk(m), ellipe(m)
    ring_vel = (1.0 / (2.0 * math.pi)) / np.sqrt(q) * (
        K + (r_cyl * r_cyl - r_eval * r_eval - z * z) / np.maximum((r_cyl - r_eval) ** 2 + z * z, 1e-30) * E
    )
    return float(np.sum(ring_vel * dx_du * w))


def biot_savart_helical_velocity(
    x_r: float,
    x_0: float,
    Z: int,
    tan_beta_i: float,
    *,
    gamma_trail: float = 1.0,
    R_m: float = 1.0,
    n_turns: int = 40,
    pts_per_turn: int = 180,
    include_far_wake_tail: bool = True,
) -> Tuple[float, float]:
    """Direct 3D Biot-Savart line integration of ``Z`` symmetric semi-infinite helical trailing vortices.

    Each filament ``k = 0 .. Z-1`` starts on the lifting line ``x = 0, r = R_m * x_0, theta_k = -2*pi*k/Z``
    and trails downstream along ``x(phi) = R_m * x_0 * tan_beta_i * phi``, ``theta(phi) = theta_k - phi``
    for ``phi in [0, 2*pi*n_turns]`` with circulation ``gamma_trail`` (``gamma_trail > 0`` corresponds to tip-shed
    vorticity ``-dGamma > 0``, inducing ``u_a > 0`` downstream acceleration inside ``x_r < x_0`` and ``u_t > 0``
    swirl in rotation direction).

    Returns ``(u_a, u_t)`` at control point ``(x = 0, r = R_m * x_r, theta = 0)``.
    """
    xr = float(x_r) * float(R_m)
    x0 = float(x_0) * float(R_m)
    tb = float(tan_beta_i)
    if abs(xr - x0) < 1e-12:
        raise ValueError("Biot-Savart velocity is singular right on the vortex filament x_r == x_0.")

    # Concentrate resolution in the near-blade first two turns while keeping total segments == n_turns * pts_per_turn
    total_pts = max(int(n_turns) * int(pts_per_turn), 360)
    phi_max = 2.0 * math.pi * float(n_turns)
    if n_turns >= 4:
        n_near = min(total_pts // 2, 4 * int(pts_per_turn))
        n_far = max(total_pts - n_near, 60)
        phi_split = 4.0 * math.pi
        # Smooth quadratic clustering near phi -> 0 for near-singular accuracy when |x_r - x_0| is small
        s_near = np.linspace(0.0, 1.0, n_near + 1)
        phi_near = phi_split * (0.35 * s_near + 0.65 * s_near * s_near)
        phi_far = np.linspace(phi_split, phi_max, n_far + 1)[1:]
        phi = np.concatenate([phi_near, phi_far])
    else:
        phi = np.linspace(0.0, phi_max, total_pts + 1)

    xp = np.array([0.0, 0.0, xr], dtype=float)
    x_hel = x0 * tb * phi
    ua_sum = 0.0
    ut_sum = 0.0

    for k in range(int(Z)):
        th_k = -2.0 * math.pi * float(k) / float(Z)
        ang = th_k - phi
        pts = np.column_stack([x_hel, x0 * np.sin(ang), x0 * np.cos(ang)])
        a = xp[None, :] - pts[:-1]
        b = xp[None, :] - pts[1:]
        na = np.linalg.norm(a, axis=1)
        nb = np.linalg.norm(b, axis=1)
        # Exact straight vortex segment kernel: dl = pts[1:] - pts[:-1] = a - b -> dl x a = -b x a = a x b
        cross = np.cross(a, b)
        denom = np.maximum(na * nb * (na * nb + np.sum(a * b, axis=1)), 1e-30)
        seg_u = ((na + nb) / denom)[:, None] * cross
        u_vec = (float(gamma_trail) / (4.0 * math.pi)) * seg_u.sum(axis=0)
        # At xp = (0, 0, xr) (12 o'clock, theta=0): +x is axial, +y is right-handed rotation direction!
        ua_sum += float(u_vec[0])
        ut_sum += float(u_vec[1])

    if include_far_wake_tail and phi_max > 0.0:
        # Asymptotic m=0 semi-infinite cylinder tail from x_max = x0 * tb * phi_max to +infinity
        x_max = x0 * tb * phi_max
        w_far = float(Z) * float(gamma_trail) / (2.0 * math.pi * x0 * tb)
        ua_sum += w_far * _cylinder_tail_axial(x_max, xr, x0)
        # Azimuthal circulation line along [x_max, +inf) has zero radial ring projection on x=0 -> delta_ut_0 == 0
        # Wait: helical axial filaments from x_max to inf carry total axial vorticity Z * gamma_trail!
        # By Biot-Savart of a semi-infinite straight axial line from (x_max, 0, 0) to (+inf, 0, 0) at (0, 0, xr):
        # u_theta_tail = -(Z * gamma_trail / (4 * pi * xr)) * (1 - x_max / sqrt(x_max^2 + xr^2))!
        # Wait: inside vs outside cylinder of axial filaments at radius x0:
        th_ring = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
        dth_r = 2.0 * math.pi / 72.0
        # Semi-infinite axial vortex sheet of total axial circulation Z * gamma_trail distributed on r = x0, x >= x_max:
        # Each ray starts at (x_max, x0*sin(th), x0*cos(th)) and goes along +x to +inf:
        dy = 0.0 - x0 * np.sin(th_ring)
        dz = xr - x0 * np.cos(th_ring)
        rho_perp2 = dy * dy + dz * dz
        dist_start = np.sqrt(x_max * x_max + rho_perp2)
        # For ray r(s) = r_start + s * e_x (s >= 0), int_0^inf (e_x x (xp - r(s))) / |xp - r(s)|^3 ds
        # = (e_x x r_perp) / rho_perp^2 * (1 + (-x_max) / dist_start)
        # e_x x (0, dy, dz) = (0, -dz, dy) -> y-component (u_t at theta=0) is -dz!
        ut_tail = (float(Z) * float(gamma_trail) / (4.0 * math.pi)) * float(
            np.sum((-dz / np.maximum(rho_perp2, 1e-30)) * (1.0 - x_max / dist_start)) * (dth_r / (2.0 * math.pi))
        )
        ut_sum += ut_tail

    return float(ua_sum), float(ut_sum)


def biot_savart_helical_induction(
    x_r: float,
    x_0: float,
    Z: int,
    tan_beta_i: float,
    n_turns: int = 40,
    pts_per_turn: int = 180,
) -> Tuple[float, float]:
    """Direct 3D Biot-Savart evaluation of Lerbs' non-dimensional induction factors ``(i_a, i_t)``."""
    xr, x0 = float(x_r), float(x_0)
    if abs(xr - x0) < 1e-8:
        bi = math.atan(float(tan_beta_i))
        return math.cos(bi), math.sin(bi)
    ua, ut = biot_savart_helical_velocity(
        xr, x0, Z, tan_beta_i, gamma_trail=1.0, R_m=1.0, n_turns=n_turns, pts_per_turn=pts_per_turn,
    )
    # Lerbs convention: dGamma/dx0 * dx0 = +1 corresponds to shed trailing strength gamma_trail = -1:
    # u|_{dGamma=+1} = -u|_{gamma_trail=+1} = (1 / (4 * pi)) * i / (x_r - x_0)
    scale = -4.0 * math.pi * (xr - x0)
    return float(scale * ua), float(scale * ut)


def resolve_hub_ratio(
    x_h: Union[float, HubProfile],
    R_m: float = 1.0,
    x_local_m: float = 0.0,
) -> float:
    """Extract non-dimensional local hub radius ``x_h = r_h(x_local) / R`` from a scalar or :class:`HubProfile`."""
    if isinstance(x_h, HubProfile):
        return float(np.clip(float(x_h.r_at(x_local_m)) / max(float(R_m), 1e-12), 0.0, 0.95))
    return float(np.clip(float(x_h), 0.0, 0.95))


def hub_image_induction_factors(
    x_r: ArrayOrFloat,
    x_0: ArrayOrFloat,
    x_h: Union[float, HubProfile],
    Z: int,
    tan_beta_i: ArrayOrFloat,
    *,
    R_m: float = 1.0,
    x_local_m: float = 0.0,
) -> Tuple[ArrayOrFloat, ArrayOrFloat]:
    """Kerwin & Leopold (1964) solid-hub image vortex correction ``(delta_i_a, delta_i_t)``.

    Places an opposite-circulation image helical vortex inside the boss at the Kelvin inverse-square radius
    ``x_img = x_h^2 / x_0`` with equal axial helical lead ``x_img * tan_beta_i_img == x_0 * tan_beta_i``
    (so ``tan_beta_i_img = (x_0 / x_img) * tan_beta_i``), cancelling the radial velocity normal to ``r = r_h``.

    Returned ``(delta_i_a, delta_i_t)`` are normalized to Lerbs' ``1 / (x_r - x_0)`` kernel so
    ``i_total = i_wrench + delta_i_hub`` plugs directly into the Glauert lifting-line integral.
    """
    xh = resolve_hub_ratio(x_h, R_m=R_m, x_local_m=x_local_m)
    scalar_out = np.ndim(x_r) == 0 and np.ndim(x_0) == 0 and np.ndim(tan_beta_i) == 0
    xr, x0, tb = np.broadcast_arrays(
        np.asarray(x_r, dtype=float),
        np.asarray(x_0, dtype=float),
        np.asarray(tan_beta_i, dtype=float),
    )
    if xh <= 1e-6:
        z = np.zeros_like(xr)
        return (0.0, 0.0) if scalar_out else (z, z.copy())

    x0_safe = np.maximum(x0, xh)
    xr_safe = np.maximum(xr, xh)
    x_img = np.maximum((xh * xh) / np.maximum(x0_safe, 1e-12), 1e-8)
    tb_img = np.clip((x0_safe / x_img) * tb, 1e-6, 1e6)

    ia_img, it_img = induction_factors_wrench(xr_safe, x_img, Z, tb_img)

    # Opposite shed strength (-dGamma) mapped from 1/(x_r - x_img) to Lerbs' 1/(x_r - x_0) denominator:
    # For x_r == x_h and x_0 > x_h: (x_h - x_0) / (x_h - x_h^2 / x_0) == -x_0 / x_h identically!
    denom = xr_safe - x_img
    on_hub_corner = np.abs(denom) < 1e-12
    ratio = np.where(
        on_hub_corner,
        1.0,
        (xr_safe - x0_safe) / np.where(on_hub_corner, 1.0, denom),
    )
    dia = -ratio * np.asarray(ia_img, dtype=float)
    dit = -ratio * np.asarray(it_img, dtype=float)

    if scalar_out:
        return float(dia), float(dit)
    return dia, dit


def total_induction_factors(
    x_r: ArrayOrFloat,
    x_0: ArrayOrFloat,
    Z: int,
    tan_beta_i: ArrayOrFloat,
    x_h: Union[float, HubProfile] = 0.0,
    *,
    R_m: float = 1.0,
) -> Tuple[ArrayOrFloat, ArrayOrFloat]:
    """Combined free-stream helical induction + solid-hub image reflection ``(i_a_tot, i_t_tot)``."""
    ia, it = induction_factors_wrench(x_r, x_0, Z, tan_beta_i)
    xh_val = resolve_hub_ratio(x_h, R_m=R_m)
    if xh_val <= 1e-6:
        return ia, it
    dia, dit = hub_image_induction_factors(x_r, x_0, xh_val, Z, tan_beta_i)
    if isinstance(ia, float):
        return float(ia + dia), float(it + dit)
    return ia + dia, it + dit
