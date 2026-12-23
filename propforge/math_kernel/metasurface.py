"""Differentiable 3D Cylindrical-Helical `Center Surface -> MetaSurface` JAX Kernel.

Implements:
- Coaxial cylindrical-helical mapping (+X shaft axis, right-handed marine coordinates, Maritime Studio frame parity).
- Single-patch C^inf wrap-around chordwise parameterization u in [0, 1] (Pressure TE -> LE -> Suction TE)
  using `sigma(u) = -cos(pi * u)` and `s(u) = cos^2(pi * u)` so `||dS/du|| > 0` across the leading edge.
- Singularity-free G2 super-elliptic rounded tip cap across `xi in [0.995, 1.0]`.
- Forward-mode automatic differentiation design sensitivities `dS/dp` and `n . (dS/dp_k)` via `jax.jacfwd` in
  `float64`, paired with vectorized `float64` central-difference `(u, v)` surface partials (`h = 2e-5`) for
  outward unit normals `n(u,v)` and Mean (`H`) / Gaussian (`K`) curvatures.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .hydrofoils import _NACA66_MOD_UNIT_SHAPE, _NACA66_PEAK_S, _NACA66_PEAK_VAL, _NACA_A08_UNIT_CAMBER_VEC, _NACA_A08_UNIT_SLOPE_VEC, _S_DENSE, _SQRT_S_DENSE
from .radial_laws import eval_bernstein, eval_bernstein_d1, eval_cubic_bspline

jax.config.update("jax_enable_x64", True)

XI_TIP_START = 0.995
DXI_TIP = 1.0 - XI_TIP_START


def hand_sign(hand: str) -> float:
    """+1.0 for right-handed propeller, -1.0 for left-handed propeller."""
    return 1.0 if str(hand or "right").strip().lower().startswith("r") else -1.0


def blade_angles_ittc(Z: int, hand: str = "right", theta0: float = 0.0) -> np.ndarray:
    """Maritime Studio / ITTC reference generator polar angles (0 at +Z 12 o'clock, CW looking forward)."""
    eps = hand_sign(hand)
    k = np.arange(int(Z), dtype=np.float64)
    return (float(theta0) - eps * 2.0 * math.pi * k / float(Z)) % (2.0 * math.pi)


def blade_clocking_angles_math(
    Z: int,
    hand: str = "right",
    *,
    convention: str = "maritime_studio",
    theta0: float = 0.0,
) -> np.ndarray:
    """Return mathematical cylindrical clocking angles `theta_clock` for `Y = r cos(theta), Z = r sin(theta)`.

    - `convention='math'`: Blade 0 at `theta_clock = theta0` (e.g. 0 rad along +Y), spaced by `-eps * 2*pi*k/Z`.
    - `convention='maritime_studio'`: Blade 0 at 12 o'clock (+Z, `theta_clock = pi/2 - theta_ittc`), matching
      `hullres.blade.frames.section_to_3d_cylindrical` to IEEE-754 float64 machine precision (< 1e-15 m).
    """
    if convention == "math":
        eps = hand_sign(hand)
        k = np.arange(int(Z), dtype=np.float64)
        return (float(theta0) - eps * 2.0 * math.pi * k / float(Z)) % (2.0 * math.pi)
    th_ittc = blade_angles_ittc(Z, hand=hand, theta0=theta0)
    return (0.5 * math.pi - th_ittc) % (2.0 * math.pi)


def clocked_sector_seams_math(
    Z: int,
    hand: str = "right",
    *,
    convention: str = "maritime_studio",
    theta0: float = 0.0,
) -> np.ndarray:
    """Return Z sector seam angles `(Z, 2)` `[theta_minus, theta_plus]` clocked midway (`+/- pi/Z`) between blades."""
    th_blades = blade_clocking_angles_math(Z, hand=hand, convention=convention, theta0=theta0)
    half_sector = math.pi / float(Z)
    return np.stack([th_blades - half_sector, th_blades + half_sector], axis=-1)


def span_xi_from_v(v: jnp.ndarray, xi_min: float = 0.0) -> jnp.ndarray:
    """Smooth monotone spanwise mapping `v in [0, 1] -> xi in [xi_min, 1.0]` with quadratic tip clustering."""
    v_arr = jnp.asarray(v, dtype=jnp.float64)
    return float(xi_min) + (1.0 - float(xi_min)) * jnp.sin(0.5 * jnp.pi * v_arr)


def g2_tip_cap_factor(v: jnp.ndarray, xi_min: float = 0.0) -> jnp.ndarray:
    """Singularity-free G2 super-elliptic tip rounding factor across `xi in [0.995, 1.0]`.

    Uses exact algebraic factorization `1 - w^3 = (1 - w)*(1 + w + w^2)` with `1 - w = gamma^2`, where
    `gamma(v) = sqrt(2*(1 - xi_min)/DXI_TIP) * sin(pi*(1 - v)/4)`.
    - For `xi <= 0.995`: `g_tip == 1.0` with `g' = g'' = 0` at `xi = 0.995` (exact C2/G2 continuity).
    - At `v = 1.0` (`xi = 1.0`): `g_tip == 0.0` with `dg_tip/dv != 0` and `sqrt(...)` argument in `[1, 3]`,
      guaranteeing zero `sqrt(0)` NaNs in `jax.jacfwd`.
    """
    v_arr = jnp.asarray(v, dtype=jnp.float64)
    scale = math.sqrt(2.0 * (1.0 - float(xi_min)) / DXI_TIP)
    gamma = jnp.minimum(scale * jnp.sin(0.25 * jnp.pi * (1.0 - v_arr)), 1.0)
    g2 = gamma * gamma
    return gamma * jnp.sqrt(3.0 - 3.0 * g2 + g2 * g2)


def _eval_law_from_cfg(coeffs: jnp.ndarray, xi: jnp.ndarray, basis: str, knots: jnp.ndarray | None) -> jnp.ndarray:
    if basis == "cubic_bspline" and knots is not None:
        return eval_cubic_bspline(coeffs, knots, xi)
    return eval_bernstein(coeffs, xi)


def _extract_static_meta(spec: Any) -> Dict[str, Any]:
    """Extract static non-differentiated structural topology metadata from `PropellerSpec`."""
    dvs = spec.get_design_variables(include_locked=False)
    full_laws = {}
    for law_name, law in spec.radial_laws.as_map().items():
        full_laws[law_name] = {
            "base_coeffs": jnp.asarray(law.coeffs, dtype=jnp.float64),
            "basis": str(law.basis),
            "knots": jnp.asarray(law.full_clamped_knots(), dtype=jnp.float64) if law.basis == "cubic_bspline" else None,
        }
    dv_map = [(dv.law_name, dv.cp_index) for dv in dvs]
    return {
        "D_m": float(spec.D_m),
        "R_m": float(spec.R_m),
        "r_hub_m": float(spec.r_hub_m),
        "eps_hand": float(hand_sign(spec.hand)),
        "disk_center": jnp.asarray(spec.disk_center_cfd_m, dtype=jnp.float64),
        "family": str(spec.foil_family.family),
        "cst_t_tpl": jnp.asarray(spec.foil_family.cst_thickness_weights, dtype=jnp.float64),
        "cst_c_tpl": jnp.asarray(spec.foil_family.cst_camber_weights, dtype=jnp.float64),
        "t_te_over_c": float(spec.foil_family.t_te_over_c),
        "t_te_min_m": float(spec.foil_family.t_te_min_m),
        "full_laws": full_laws,
        "dv_map": dv_map,
        "dv_descriptors": dvs,
    }


def _reconstruct_law_coeffs(p_vec: jnp.ndarray, meta: Dict[str, Any]) -> Dict[str, jnp.ndarray]:
    """functional injection of active design vector `p_vec` into the 7 radial law coefficient arrays."""
    coeffs_map = {k: v["base_coeffs"] for k, v in meta["full_laws"].items()}
    for idx, (law_name, cp_idx) in enumerate(meta["dv_map"]):
        coeffs_map[law_name] = coeffs_map[law_name].at[cp_idx].set(p_vec[idx])
    return coeffs_map


def _eval_metasurface_uv_core(
    u: jnp.ndarray,
    v: jnp.ndarray,
    coeffs_map: Dict[str, jnp.ndarray],
    meta: Dict[str, Any],
    *,
    xi_min: float = 0.0,
    theta_clock: float = 0.0,
    apply_disk_center: bool = False,
) -> jnp.ndarray:
    """Pure functional JAX evaluation of `S(u, v) -> (..., 3)` for broadcastable `u, v`."""
    u_arr, v_arr = jnp.broadcast_arrays(jnp.asarray(u, dtype=jnp.float64), jnp.asarray(v, dtype=jnp.float64))
    D = meta["D_m"]
    R = meta["R_m"]
    r_h = meta["r_hub_m"]
    eps = meta["eps_hand"]

    xi = span_xi_from_v(v_arr, xi_min=xi_min)
    g_tip = g2_tip_cap_factor(v_arr, xi_min=xi_min)
    g_tip_sq = g_tip * g_tip
    # Zero-apex-slope C2 planform chord rounding: g_chord_blend == 1 for xi <= 0.995 (C2 smooth onset)
    # and dg_chord_blend/dv == 0 at v == 1.0, preventing chord-shrinkage fold across cambered tip spines.
    g_chord_blend = 1.0 - (1.0 - g_tip_sq) * (1.0 - g_tip_sq)

    # Radius r(xi) floored smoothly well above shaft axis even during xi_min = -0.12 root over-extension
    r_raw = r_h + xi * (R - r_h)
    r = jnp.sqrt(jnp.maximum(r_raw, 0.0) ** 2 + (0.04 * D) ** 2)

    laws = meta["full_laws"]
    p_over_d = _eval_law_from_cfg(coeffs_map["pitch_over_D"], xi, laws["pitch_over_D"]["basis"], laws["pitch_over_D"]["knots"])
    rake_d = _eval_law_from_cfg(coeffs_map["rake_over_D"], xi, laws["rake_over_D"]["basis"], laws["rake_over_D"]["knots"])
    skew_deg = _eval_law_from_cfg(coeffs_map["skew_deg"], xi, laws["skew_deg"]["basis"], laws["skew_deg"]["knots"])
    chord_d_raw = _eval_law_from_cfg(coeffs_map["chord_over_D"], xi, laws["chord_over_D"]["basis"], laws["chord_over_D"]["knots"])
    toc_raw = _eval_law_from_cfg(coeffs_map["thickness_over_c"], xi, laws["thickness_over_c"]["basis"], laws["thickness_over_c"]["knots"])
    foc_raw = _eval_law_from_cfg(coeffs_map["camber_over_c"], xi, laws["camber_over_c"]["basis"], laws["camber_over_c"]["knots"])
    tip_rake_d = _eval_law_from_cfg(coeffs_map["tip_rake_over_D"], xi, laws["tip_rake_over_D"]["basis"], laws["tip_rake_over_D"]["knots"])

    chord_d = jnp.sqrt(chord_d_raw * chord_d_raw + (0.015) ** 2)
    toc = jnp.sqrt(toc_raw * toc_raw + (0.008) ** 2)
    foc = foc_raw * g_tip_sq

    # Smooth G2 planform chord rounding across [0.995, 1.0] + exact G2 thickness dome closure to 0 at v=1
    chord_m = (chord_d * D) * (0.30 + 0.70 * g_chord_blend)
    pitch_m = p_over_d * D
    phi = jnp.arctan2(pitch_m, 2.0 * jnp.pi * r)
    x_g = (rake_d + tip_rake_d) * D
    theta_s_rad = jnp.deg2rad(skew_deg)

    # Wrap-around chordwise coordinate: u=0 (Pressure TE) -> u=0.5 (LE) -> u=1.0 (Suction TE)
    sigma = -jnp.cos(jnp.pi * u_arr)
    s = sigma * sigma  # cos^2(pi * u) in [0, 1]

    # Finite manufacturable TE thickness (collapses smoothly across G2 tip cap xi in [0.995, 1.0])
    t_te_base = jnp.sqrt((meta["t_te_over_c"] * (chord_d * D)) ** 2 + meta["t_te_min_m"] ** 2)
    t_te_eff = t_te_base * g_tip

    if meta["family"] == "cst":
        a_tpl = meta["cst_t_tpl"]
        c_tpl = meta["cst_c_tpl"]
        tpl_half = _SQRT_S_DENSE * (1.0 - _S_DENSE) * eval_bernstein(a_tpl, _S_DENSE)
        p_idx = jnp.argmax(tpl_half)
        peak_val = jnp.maximum(tpl_half[p_idx], 1.0e-9)
        peak_s = _S_DENSE[p_idx]
        t_te_ratio = t_te_base / jnp.maximum(chord_d * D, 1.0e-9)
        net_toc = jnp.sqrt(jnp.maximum(toc - peak_s * t_te_ratio, 0.0) ** 2 + (1.0e-4) ** 2)
        scale_t = (net_toc / (2.0 * peak_val)) * g_tip

        s_t_unit = eval_bernstein(a_tpl, s)
        yt_signed = sigma * ((chord_d * D) * (1.0 - s) * (scale_t * s_t_unit) + s * (0.5 * t_te_eff))

        cam_tpl = _S_DENSE * (1.0 - _S_DENSE) * eval_bernstein(c_tpl, _S_DENSE)
        cam_peak = jnp.maximum(jnp.max(jnp.abs(cam_tpl)), 1.0e-9)
        scale_c = foc / cam_peak
        sc_unit = eval_bernstein(c_tpl, s)
        dsc_unit = eval_bernstein_d1(c_tpl, s)
        y_c = chord_m * (s * (1.0 - s) * (scale_c * sc_unit))
        dyc_dx = scale_c * ((1.0 - 2.0 * s) * sc_unit + s * (1.0 - s) * dsc_unit)
    else:
        t_te_ratio = t_te_base / jnp.maximum(chord_d * D, 1.0e-9)
        net_toc = jnp.sqrt(jnp.maximum(toc - _NACA66_PEAK_S * t_te_ratio, 0.0) ** 2 + (1.0e-4) ** 2)
        scale_t = (net_toc / (2.0 * _NACA66_PEAK_VAL)) * g_tip
        s_t_unit = eval_bernstein(_NACA66_MOD_UNIT_SHAPE, s)
        yt_signed = sigma * ((chord_d * D) * (1.0 - s) * (scale_t * s_t_unit) + s * (0.5 * t_te_eff))

        s_flat = s.reshape(-1)
        yc_u = _NACA_A08_UNIT_CAMBER_VEC(s_flat).reshape(s.shape)
        dyc_u = _NACA_A08_UNIT_SLOPE_VEC(s_flat).reshape(s.shape)
        y_c = (foc * chord_m) * yc_u
        dyc_dx = foc * dyc_u

    alpha_c = jnp.arctan(dyc_dx)
    x_2d = (s - 0.5) * chord_m - yt_signed * jnp.sin(alpha_c)
    y_2d = y_c + yt_signed * jnp.cos(alpha_c)

    sin_p = jnp.sin(phi)
    cos_p = jnp.cos(phi)
    tan_p = jnp.tan(phi)

    X = x_g + r * theta_s_rad * tan_p + x_2d * sin_p - y_2d * cos_p
    theta = float(theta_clock) + eps * (theta_s_rad + (x_2d * cos_p + y_2d * sin_p) / r)
    Y = r * jnp.cos(theta)
    Z = r * jnp.sin(theta)

    pts = jnp.stack([X, Y, Z], axis=-1)
    if apply_disk_center:
        pts = pts + meta["disk_center"]
    return pts


def evaluate_metasurface_grid_jax(
    spec: Any,
    p_vec: jnp.ndarray | None = None,
    *,
    n_u: int = 65,
    n_v: int = 39,
    xi_min: float = 0.0,
    theta_clock: float = 0.0,
    apply_disk_center: bool = False,
) -> Dict[str, jnp.ndarray]:
    """Evaluate 3D MetaSurface coordinates `S(u, v)` on an `(n_u, n_v)` parameter grid."""
    meta = _extract_static_meta(spec)
    p = jnp.asarray(spec.pack_design_vector() if p_vec is None else p_vec, dtype=jnp.float64)
    coeffs_map = _reconstruct_law_coeffs(p, meta)
    u_grid = jnp.linspace(0.0, 1.0, int(n_u), dtype=jnp.float64)
    v_grid = jnp.linspace(0.0, 1.0, int(n_v), dtype=jnp.float64)
    uu, vv = jnp.meshgrid(u_grid, v_grid, indexing="ij")
    S = _eval_metasurface_uv_core(
        uu,
        vv,
        coeffs_map,
        meta,
        xi_min=xi_min,
        theta_clock=theta_clock,
        apply_disk_center=apply_disk_center,
    )
    return {
        "u": u_grid,
        "v": v_grid,
        "xi": span_xi_from_v(v_grid, xi_min=xi_min),
        "S": S,
    }


def evaluate_surface_and_jacobian(
    spec: Any,
    params: jnp.ndarray | np.ndarray | None = None,
    *,
    n_u: int = 49,
    n_v: int = 33,
    xi_min: float = 0.0,
    theta_clock: float = 0.0,
    apply_disk_center: bool = False,
) -> Dict[str, Any]:
    """Evaluate `S(u,v)`, outward normals `n(u,v)`, curvatures `(H, K)`, `dS/dp`, and normal sensitivities `n . dS/dp_k`.

    Design-parameter sensitivities `dS/dp` are computed analytically in `float64` via `jax.jacfwd`, while surface
    `(u, v)` partial derivatives (`S_u, S_v, S_uu, S_uv, S_vv`) use vectorized `float64` central differences (`h = 2e-5`).
    """
    meta = _extract_static_meta(spec)
    p_vec = jnp.asarray(spec.pack_design_vector() if params is None else params, dtype=jnp.float64)
    eps_hand = meta["eps_hand"]

    u_grid = jnp.linspace(0.0, 1.0, int(n_u), dtype=jnp.float64)
    v_grid = jnp.linspace(0.0, 1.0, int(n_v), dtype=jnp.float64)
    uu, vv = jnp.meshgrid(u_grid, v_grid, indexing="ij")

    def _grid_from_p(pv: jnp.ndarray) -> jnp.ndarray:
        cmap = _reconstruct_law_coeffs(pv, meta)
        return _eval_metasurface_uv_core(
            uu,
            vv,
            cmap,
            meta,
            xi_min=xi_min,
            theta_clock=theta_clock,
            apply_disk_center=apply_disk_center,
        )

    S = _grid_from_p(p_vec)  # (n_u, n_v, 3)
    dS_dp = jax.jacfwd(_grid_from_p)(p_vec)  # (n_u, n_v, 3, n_params)

    coeffs_now = _reconstruct_law_coeffs(p_vec, meta)

    # Regularize parameter boundary clustering endpoints (u in {0, 1} cosine TE & v == 1.0 tip spine)
    # and evaluate vectorized float64 surface differentials (S_u, S_v, S_uu, S_uv, S_vv) in one batched pass
    # (eliminates 3-level nested XLA jacfwd(jacfwd(grad)) 38s cold compile while keeping dS/dp 100% exact jacfwd!)
    h_uv = 2.0e-5
    uu_c = jnp.clip(uu, 2.0 * h_uv, 1.0 - 2.0 * h_uv)
    vv_c = jnp.clip(vv, 2.0 * h_uv, 1.0 - 2.0 * h_uv)

    def _ev(u_in: jnp.ndarray, v_in: jnp.ndarray) -> jnp.ndarray:
        return _eval_metasurface_uv_core(
            u_in,
            v_in,
            coeffs_now,
            meta,
            xi_min=xi_min,
            theta_clock=theta_clock,
            apply_disk_center=apply_disk_center,
        )

    S_c = _ev(uu_c, vv_c)
    S_up = _ev(uu_c + h_uv, vv_c)
    S_um = _ev(uu_c - h_uv, vv_c)
    S_vp = _ev(uu_c, vv_c + h_uv)
    S_vm = _ev(uu_c, vv_c - h_uv)
    S_pp = _ev(uu_c + h_uv, vv_c + h_uv)
    S_pm = _ev(uu_c + h_uv, vv_c - h_uv)
    S_mp = _ev(uu_c - h_uv, vv_c + h_uv)
    S_mm = _ev(uu_c - h_uv, vv_c - h_uv)

    inv_2h = 0.5 / h_uv
    inv_h2 = 1.0 / (h_uv * h_uv)
    inv_4h2 = 0.25 / (h_uv * h_uv)

    S_u = (S_up - S_um) * inv_2h
    S_v = (S_vp - S_vm) * inv_2h
    S_uu = (S_up - 2.0 * S_c + S_um) * inv_h2
    S_vv = (S_vp - 2.0 * S_c + S_vm) * inv_h2
    S_uv = (S_pp - S_pm - S_mp + S_mm) * inv_4h2

    cross_uv = eps_hand * jnp.cross(S_u, S_v)
    norm_len = jnp.linalg.norm(cross_uv, axis=-1, keepdims=True)
    normals = cross_uv / jnp.maximum(norm_len, 1.0e-14)

    # First fundamental form (E, F, G) and Second fundamental form (L, M, N)
    E = jnp.sum(S_u * S_u, axis=-1)
    F = jnp.sum(S_u * S_v, axis=-1)
    G = jnp.sum(S_v * S_v, axis=-1)

    L = jnp.sum(S_uu * normals, axis=-1)
    M = jnp.sum(S_uv * normals, axis=-1)
    N = jnp.sum(S_vv * normals, axis=-1)

    denom_ff = jnp.maximum(E * G - F * F, 1.0e-16)
    gaussian_K = (L * N - M * M) / denom_ff
    mean_H = (E * N - 2.0 * F * M + G * L) / (2.0 * denom_ff)

    # Exact surface-normal sensitivity s_k(u, v) = n(u, v) . (dS(u, v) / dp_k) -> shape (n_u, n_v, n_params)
    normal_sensitivities = jnp.einsum("ijk,ijkl->ijl", normals, dS_dp)

    return {
        "u": u_grid,
        "v": v_grid,
        "xi": span_xi_from_v(v_grid, xi_min=xi_min),
        "S": S,
        "normals": normals,
        "mean_H": mean_H,
        "gaussian_K": gaussian_K,
        "dS_dp": dS_dp,
        "normal_sensitivities": normal_sensitivities,
        "design_variables": meta["dv_descriptors"],
    }
