"""Differentiable 2D hydrofoil section synthesizer (NACA 66 a=0.8 modified & Kulfan CST).

Invariants (AGENTS.md Section 2):
- Pure functional `jax.numpy` (`float64`) with zero side effects and zero CAD dependencies.
- Cosine chordwise clustering `s(tau) = 0.5 * (1 - cos(pi * tau))` for `tau in [0, 1]`, utilizing the exact
  trigonometric identity `sqrt(s(tau)) = sin(0.5 * pi * tau)` to eliminate `d/ds sqrt(s)` singularities at LE.
- Explicit leading-edge radius `R_LE = 0.5 * c * A0^2` and finite manufacturable trailing-edge thickness `t_TE > 0`.
- Camber-normal suction (`+`) and pressure (`-`) offset coordinates centered at mid-chord `s = 0.5`.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import jax
import jax.numpy as jnp

from .radial_laws import eval_bernstein, eval_bernstein_d1

jax.config.update("jax_enable_x64", True)

# Calibrated 6-term Bernstein shape polynomial reproducing DTMB Modified NACA 66 thickness distribution:
# - Exact DTMB leading-edge radius constant: R_LE / c = 0.448 * (t_max / c)^2 -> A0_unit = sqrt(2 * 0.448) = 0.9465727653
# - Roof-top minimum-pressure peak thickness at s = 0.45 with parabolic aft closure.
_NACA66_MOD_UNIT_SHAPE = jnp.array(
    [0.9465727653, 1.07624185, 1.24188040, 1.37894210, 1.15842030, 0.89251400],
    dtype=jnp.float64,
)

# Pre-evaluate peak of sqrt(s)*(1-s)*B(s; _NACA66_MOD_UNIT_SHAPE) on [0, 1] for exact t_max/c normalization
_TAU_DENSE = jnp.linspace(0.0, 1.0, 513, dtype=jnp.float64)
_S_DENSE = 0.5 * (1.0 - jnp.cos(jnp.pi * _TAU_DENSE))
_SQRT_S_DENSE = jnp.sin(0.5 * jnp.pi * _TAU_DENSE)
_NACA66_UNIT_HALF_PROFILE = _SQRT_S_DENSE * (1.0 - _S_DENSE) * eval_bernstein(_NACA66_MOD_UNIT_SHAPE, _S_DENSE)
_NACA66_PEAK_IDX = int(jnp.argmax(_NACA66_UNIT_HALF_PROFILE))
_NACA66_PEAK_VAL = float(_NACA66_UNIT_HALF_PROFILE[_NACA66_PEAK_IDX])
_NACA66_PEAK_S = float(_S_DENSE[_NACA66_PEAK_IDX])


def cosine_chord_grid(n_chord: int = 57) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return `(tau, s, sqrt_s)` on `[0, 1]` with cosine clustering at LE (`s=0`) and TE (`s=1`)."""
    tau = jnp.linspace(0.0, 1.0, int(n_chord), dtype=jnp.float64)
    s = 0.5 * (1.0 - jnp.cos(jnp.pi * tau))
    sqrt_s = jnp.sin(0.5 * jnp.pi * tau)
    return tau, s, sqrt_s


def _naca_a08_unit_camber_scalar(s_val: jnp.ndarray) -> jnp.ndarray:
    """Smoothly regularized NACA a=0.8 uniform-load mean line (Carlton Eq. 3.16, Brockett LE regularization).

    Normalized so y_c(0) = 0, y_c(1) = 0, and peak ordinate is 1.0 around mid-chord.
    """
    a = 0.8
    eps_sq = (0.0045) ** 2  # 0.45%c smooth nose/shoulder regularization eliminating log(0) infinite LE hook

    def _raw(x: jnp.ndarray) -> jnp.ndarray:
        ln_x = 0.5 * jnp.log(x * x + eps_sq)
        ln_1mx = 0.5 * jnp.log((1.0 - x) * (1.0 - x) + eps_sq)
        ln_amx = 0.5 * jnp.log((a - x) * (a - x) + eps_sq)

        g = -(1.0 / (1.0 - a)) * (a * a * (0.5 * math.log(a) - 0.25) + 0.25)
        h = (1.0 / (1.0 - a)) * (0.5 * ((1.0 - a) ** 2) * math.log(1.0 - a) - 0.25 * ((1.0 - a) ** 2)) + g
        bracket = (
            0.5 * ((a - x) ** 2) * ln_amx
            - 0.5 * ((1.0 - x) ** 2) * ln_1mx
            + 0.25 * ((1.0 - x) ** 2)
            - 0.25 * ((a - x) ** 2)
        )
        return (1.0 / (2.0 * jnp.pi * (a + 1.0))) * ((1.0 / (1.0 - a)) * bracket - x * ln_x + g - h * x)

    y0 = _raw(jnp.array(0.0, dtype=jnp.float64))
    y1 = _raw(jnp.array(1.0, dtype=jnp.float64))
    y_mid = _raw(jnp.array(0.472, dtype=jnp.float64)) - (1.0 - 0.472) * y0 - 0.472 * y1
    y_clean = _raw(s_val) - (1.0 - s_val) * y0 - s_val * y1
    return y_clean / jnp.maximum(y_mid, 1.0e-12)


_NACA_A08_UNIT_CAMBER_VEC = jax.vmap(_naca_a08_unit_camber_scalar)
_NACA_A08_UNIT_SLOPE_VEC = jax.vmap(jax.grad(_naca_a08_unit_camber_scalar))


def synthesize_cst_explicit_jax(
    chord_m: jnp.ndarray | float,
    a_thickness: jnp.ndarray,
    c_camber: jnp.ndarray,
    t_te_m: jnp.ndarray | float,
    tau: jnp.ndarray,
) -> Dict[str, jnp.ndarray]:
    """Synthesize a 2D CST hydrofoil section from explicit Kulfan Bernstein weights `A` and `C`.

    Satisfies:
    - Exact leading-edge radius: `R_LE = 0.5 * c * A_0^2`
    - Exact finite trailing-edge thickness: `||X_suction(1) - X_pressure(1)||_2 = t_TE > 0`
    - Camber-normal offset coordinates centered at mid-chord `s = 0.5`.
    """
    c = jnp.asarray(chord_m, dtype=jnp.float64)
    a_w = jnp.asarray(a_thickness, dtype=jnp.float64)
    c_w = jnp.asarray(c_camber, dtype=jnp.float64)
    t_te = jnp.asarray(t_te_m, dtype=jnp.float64)
    tau_arr = jnp.asarray(tau, dtype=jnp.float64)

    s = 0.5 * (1.0 - jnp.cos(jnp.pi * tau_arr))
    sqrt_s = jnp.sin(0.5 * jnp.pi * tau_arr)

    # Half-thickness y_t(tau): y_t / c = sqrt(s)*(1-s)*S_t(s) + s * (t_TE / (2*c))
    s_t = eval_bernstein(a_w, s)
    y_t = c * (sqrt_s * (1.0 - s) * s_t) + s * (0.5 * t_te)

    # Camber line y_c(s): y_c / c = s*(1-s)*S_c(s), dy_c / dx = (1/c) * dy_c/ds = (1 - 2s)*S_c(s) + s*(1-s)*S_c'(s)
    s_c = eval_bernstein(c_w, s)
    ds_c = eval_bernstein_d1(c_w, s)
    y_c = c * (s * (1.0 - s) * s_c)
    dyc_dx = (1.0 - 2.0 * s) * s_c + s * (1.0 - s) * ds_c
    alpha_c = jnp.arctan(dyc_dx)

    x_mid = (s - 0.5) * c
    sin_a = jnp.sin(alpha_c)
    cos_a = jnp.cos(alpha_c)

    x_suction = x_mid - y_t * sin_a
    y_suction = y_c + y_t * cos_a
    x_pressure = x_mid + y_t * sin_a
    y_pressure = y_c - y_t * cos_a

    a0 = a_w[0]
    r_le_m = 0.5 * c * (a0 * a0)

    return {
        "tau": tau_arr,
        "s": s,
        "x_camber": x_mid,
        "y_c": y_c,
        "y_t": y_t,
        "alpha_c": alpha_c,
        "x_suction": x_suction,
        "y_suction": y_suction,
        "x_pressure": x_pressure,
        "y_pressure": y_pressure,
        "a0": a0,
        "r_le_m": r_le_m,
        "t_te_m": t_te,
    }


def synthesize_naca66_mod_jax(
    chord_m: jnp.ndarray | float,
    t_max_over_c: jnp.ndarray | float,
    f_max_over_c: jnp.ndarray | float,
    t_te_m: jnp.ndarray | float,
    tau: jnp.ndarray,
) -> Dict[str, jnp.ndarray]:
    """Synthesize a DTMB-modified NACA 66 (a=0.8 mean line) marine hydrofoil section in pure JAX float64."""
    c = jnp.asarray(chord_m, dtype=jnp.float64)
    toc = jnp.asarray(t_max_over_c, dtype=jnp.float64)
    foc = jnp.asarray(f_max_over_c, dtype=jnp.float64)
    t_te = jnp.asarray(t_te_m, dtype=jnp.float64)
    tau_arr = jnp.asarray(tau, dtype=jnp.float64)

    s = 0.5 * (1.0 - jnp.cos(jnp.pi * tau_arr))
    sqrt_s = jnp.sin(0.5 * jnp.pi * tau_arr)

    # Scale NACA 66 (mod) thickness shape so total thickness at peak s ~= 0.45 equals toc * c
    t_te_over_c = t_te / jnp.maximum(c, 1.0e-9)
    net_toc = jnp.sqrt(jnp.maximum(toc - _NACA66_PEAK_S * t_te_over_c, 0.0) ** 2 + (1.0e-4) ** 2)
    scale_t = net_toc / (2.0 * _NACA66_PEAK_VAL)
    a_w = scale_t * _NACA66_MOD_UNIT_SHAPE

    s_t = eval_bernstein(a_w, s)
    y_t = c * (sqrt_s * (1.0 - s) * s_t) + s * (0.5 * t_te)

    # Exact regularized NACA a=0.8 camber line & exact autodiff slope
    yc_unit = _NACA_A08_UNIT_CAMBER_VEC(s)
    dyc_unit_ds = _NACA_A08_UNIT_SLOPE_VEC(s)
    y_c = (foc * c) * yc_unit
    dyc_dx = foc * dyc_unit_ds
    alpha_c = jnp.arctan(dyc_dx)

    x_mid = (s - 0.5) * c
    sin_a = jnp.sin(alpha_c)
    cos_a = jnp.cos(alpha_c)

    x_suction = x_mid - y_t * sin_a
    y_suction = y_c + y_t * cos_a
    x_pressure = x_mid + y_t * sin_a
    y_pressure = y_c - y_t * cos_a

    a0 = a_w[0]
    r_le_m = 0.5 * c * (a0 * a0)

    return {
        "tau": tau_arr,
        "s": s,
        "x_camber": x_mid,
        "y_c": y_c,
        "y_t": y_t,
        "alpha_c": alpha_c,
        "x_suction": x_suction,
        "y_suction": y_suction,
        "x_pressure": x_pressure,
        "y_pressure": y_pressure,
        "a0": a0,
        "r_le_m": r_le_m,
        "t_te_m": t_te,
    }


def synthesize_foil_section_jax(
    *,
    chord_m: jnp.ndarray | float,
    t_max_over_c: jnp.ndarray | float,
    f_max_over_c: jnp.ndarray | float,
    t_te_m: jnp.ndarray | float,
    tau: jnp.ndarray,
    family: str = "naca66_a08",
    cst_thickness_template: jnp.ndarray | None = None,
    cst_camber_template: jnp.ndarray | None = None,
) -> Dict[str, jnp.ndarray]:
    """Unified JAX 2D hydrofoil section evaluator supporting both NACA 66 (a=0.8 mod) and radially scaled CST."""
    if family == "cst":
        a_tpl = (
            jnp.asarray(cst_thickness_template, dtype=jnp.float64)
            if cst_thickness_template is not None
            else jnp.array([0.185, 0.235, 0.215, 0.145], dtype=jnp.float64)
        )
        c_tpl = (
            jnp.asarray(cst_camber_template, dtype=jnp.float64)
            if cst_camber_template is not None
            else jnp.array([0.14, 0.21, 0.19, 0.12], dtype=jnp.float64)
        )
        c = jnp.asarray(chord_m, dtype=jnp.float64)
        toc = jnp.asarray(t_max_over_c, dtype=jnp.float64)
        foc = jnp.asarray(f_max_over_c, dtype=jnp.float64)
        t_te = jnp.asarray(t_te_m, dtype=jnp.float64)

        # Smooth template peak calibration on dense reference grid
        tpl_half = _SQRT_S_DENSE * (1.0 - _S_DENSE) * eval_bernstein(a_tpl, _S_DENSE)
        p_idx = jnp.argmax(tpl_half)
        peak_val = jnp.maximum(tpl_half[p_idx], 1.0e-9)
        peak_s = _S_DENSE[p_idx]
        t_te_ratio = t_te / jnp.maximum(c, 1.0e-9)
        net_toc = jnp.sqrt(jnp.maximum(toc - peak_s * t_te_ratio, 0.0) ** 2 + (1.0e-4) ** 2)
        a_scaled = a_tpl * (net_toc / (2.0 * peak_val))

        cam_tpl = _S_DENSE * (1.0 - _S_DENSE) * eval_bernstein(c_tpl, _S_DENSE)
        cam_peak = jnp.maximum(jnp.max(jnp.abs(cam_tpl)), 1.0e-9)
        c_scaled = c_tpl * (foc / cam_peak)

        return synthesize_cst_explicit_jax(c, a_scaled, c_scaled, t_te, tau)

    return synthesize_naca66_mod_jax(chord_m, t_max_over_c, f_max_over_c, t_te_m, tau)


def synthesize_foil_section(
    *,
    chord_m: float,
    t_max_over_c: float,
    f_max_over_c: float,
    t_te_m: float,
    foil_spec: Any,
) -> Dict[str, jnp.ndarray]:
    """Convenience wrapper evaluating `synthesize_foil_section_jax` from a `FoilFamilySpec`."""
    tau, _, _ = cosine_chord_grid(int(foil_spec.n_chord))
    t_te_eff = max(float(t_te_m), float(foil_spec.t_te_min_m))
    return synthesize_foil_section_jax(
        chord_m=float(chord_m),
        t_max_over_c=float(t_max_over_c),
        f_max_over_c=float(f_max_over_c),
        t_te_m=t_te_eff,
        tau=tau,
        family=str(foil_spec.family),
        cst_thickness_template=jnp.asarray(foil_spec.cst_thickness_weights, dtype=jnp.float64),
        cst_camber_template=jnp.asarray(foil_spec.cst_camber_weights, dtype=jnp.float64),
    )


def estimate_osculating_le_radius(x_upper: jnp.ndarray, y_upper: jnp.ndarray, x_lower: jnp.ndarray, y_lower: jnp.ndarray) -> float:
    """Fit 3-point osculating circle radius through (P_lower[1], P_LE[0], P_upper[1]) around the leading edge."""
    p1 = jnp.array([0.5 * (x_upper[0] + x_lower[0]), 0.5 * (y_upper[0] + y_lower[0])], dtype=jnp.float64)
    p0 = jnp.array([x_lower[1], y_lower[1]], dtype=jnp.float64)
    p2 = jnp.array([x_upper[1], y_upper[1]], dtype=jnp.float64)

    a = jnp.linalg.norm(p1 - p0)
    b = jnp.linalg.norm(p2 - p1)
    c = jnp.linalg.norm(p2 - p0)
    area2 = jnp.abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
    return float((a * b * c) / jnp.maximum(2.0 * area2, 1.0e-18))
