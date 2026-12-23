"""Differentiable Bernstein & clamped cubic B-spline radial distribution laws + C2 fairness energy.

Supports normalized radial coordinate:
    xi = (r - r_h) / (R - r_h) in [-0.12, 1.0]
including smooth C^2 analytic continuation across xi < 0 for blade-root hub over-extension.
Pure functional `jax.numpy` (`float64`), zero CAD imports.
"""

from __future__ import annotations

from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

# 16-point Gauss-Legendre nodes & weights on [-1, 1] (exact for polynomials up to degree 31)
_GL16_NODES_NP, _GL16_WEIGHTS_NP = np.polynomial.legendre.leggauss(16)
_GL16_NODES = jnp.asarray(_GL16_NODES_NP, dtype=jnp.float64)
_GL16_WEIGHTS = jnp.asarray(_GL16_WEIGHTS_NP, dtype=jnp.float64)


def _de_casteljau_1d(coeffs: jnp.ndarray, xi: jnp.ndarray) -> jnp.ndarray:
    """Evaluate degree-n Bernstein polynomial via De Casteljau's algorithm.

    Uses strictly ring operations (+, -, *), avoiding `x ** i` float-power NaN derivatives at xi=0 or xi=1
    and naturally providing exact C^inf polynomial continuation on xi in [-0.12, 1.0].
    """
    c = jnp.asarray(coeffs, dtype=jnp.float64)
    x = jnp.asarray(xi, dtype=jnp.float64)
    n = c.shape[0] - 1
    if n <= 0:
        return jnp.broadcast_to(c[0], x.shape)

    # Shape (n+1, *x.shape)
    b = jnp.broadcast_to(c.reshape((n + 1,) + (1,) * x.ndim), (n + 1,) + x.shape)
    one_minus_x = 1.0 - x
    for _ in range(n):
        b = one_minus_x * b[:-1] + x * b[1:]
    return b[0]


def eval_bernstein(coeffs: jnp.ndarray, xi: jnp.ndarray) -> jnp.ndarray:
    """Evaluate degree-n Bernstein polynomial Phi(xi; coeffs) for xi in [-0.12, 1.0]."""
    return _de_casteljau_1d(coeffs, xi)


def eval_bernstein_d1(coeffs: jnp.ndarray, xi: jnp.ndarray) -> jnp.ndarray:
    """Exact analytical first derivative dPhi / dxi of a degree-n Bernstein polynomial."""
    c = jnp.asarray(coeffs, dtype=jnp.float64)
    x = jnp.asarray(xi, dtype=jnp.float64)
    n = c.shape[0] - 1
    if n <= 0:
        return jnp.zeros_like(x, dtype=jnp.float64)
    dc = float(n) * (c[1:] - c[:-1])
    return _de_casteljau_1d(dc, x)


def eval_bernstein_d2(coeffs: jnp.ndarray, xi: jnp.ndarray) -> jnp.ndarray:
    """Exact analytical second derivative d2Phi / dxi2 of a degree-n Bernstein polynomial."""
    c = jnp.asarray(coeffs, dtype=jnp.float64)
    x = jnp.asarray(xi, dtype=jnp.float64)
    n = c.shape[0] - 1
    if n <= 1:
        return jnp.zeros_like(x, dtype=jnp.float64)
    d2c = float(n * (n - 1)) * (c[2:] - 2.0 * c[1:-1] + c[:-2])
    return _de_casteljau_1d(d2c, x)


def _bspline_basis_matrix(xi: jnp.ndarray, knots: jnp.ndarray, degree: int) -> jnp.ndarray:
    """Evaluate clamped B-spline basis functions N_{i, degree}(xi) with analytic root/tip span continuation.

    By routing xi < t_{degree+1} into the first active polynomial span [t_degree, t_{degree+1}) and
    xi >= t_{M-1} into the last active polynomial span [t_{M-1}, t_M], the clamped cubic B-spline
    remains C^2 across all internal knots on (0, 1) and C^inf across xi = 0 onto [-0.12, 0).
    """
    x = jnp.asarray(xi, dtype=jnp.float64)
    t = jnp.asarray(knots, dtype=jnp.float64)
    n_basis = t.shape[0] - degree - 1  # M control points

    # Identify first and last non-degenerate spans: for clamped degree-p knots, active spans are i in [degree, n_basis - 1]
    first_active = degree
    last_active = n_basis - 1

    # Zero-degree indicator basis N_{i, 0}(x) for i = 0 .. len(t) - 2
    n_spans = t.shape[0] - 1
    idx = jnp.arange(n_spans)
    t_lo = t[:-1].reshape((n_spans,) + (1,) * x.ndim)
    t_hi = t[1:].reshape((n_spans,) + (1,) * x.ndim)
    non_empty = (t_hi - t_lo) > 1.0e-14

    in_interior = (x >= t_lo) & (x < t_hi) & non_empty
    is_first = (idx == first_active).reshape((n_spans,) + (1,) * x.ndim) & (x < t_lo) & non_empty
    is_last = (idx == last_active).reshape((n_spans,) + (1,) * x.ndim) & (x >= t_hi) & non_empty

    N = jnp.where(in_interior | is_first | is_last, 1.0, 0.0).astype(jnp.float64)

    for p in range(1, degree + 1):
        m_curr = t.shape[0] - p - 1
        denom1 = (t[p : p + m_curr] - t[:m_curr]).reshape((m_curr,) + (1,) * x.ndim)
        denom2 = (t[p + 1 : p + 1 + m_curr] - t[1 : 1 + m_curr]).reshape((m_curr,) + (1,) * x.ndim)
        t_i = t[:m_curr].reshape((m_curr,) + (1,) * x.ndim)
        t_ip1 = t[p + 1 : p + 1 + m_curr].reshape((m_curr,) + (1,) * x.ndim)

        w1 = jnp.where(denom1 > 1.0e-14, (x - t_i) / jnp.where(denom1 > 1.0e-14, denom1, 1.0), 0.0)
        w2 = jnp.where(denom2 > 1.0e-14, (t_ip1 - x) / jnp.where(denom2 > 1.0e-14, denom2, 1.0), 0.0)
        N = w1 * N[:-1] + w2 * N[1:]

    return N  # shape (n_basis, *x.shape)


def _bspline_derivative_control_points(
    coeffs: jnp.ndarray, knots: jnp.ndarray, degree: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute exact control points & truncated knot vector for the derivative of a degree-p B-spline."""
    c = jnp.asarray(coeffs, dtype=jnp.float64)
    t = jnp.asarray(knots, dtype=jnp.float64)
    m = c.shape[0] - 1
    dt = t[degree + 1 : degree + 1 + m] - t[1 : 1 + m]
    safe_dt = jnp.where(dt > 1.0e-14, dt, 1.0)
    dc = jnp.where(dt > 1.0e-14, float(degree) * (c[1:] - c[:-1]) / safe_dt, 0.0)
    return dc, t[1:-1]


def eval_cubic_bspline(coeffs: jnp.ndarray, knots: jnp.ndarray, xi: jnp.ndarray) -> jnp.ndarray:
    """Evaluate clamped cubic (p=3) B-spline Phi(xi; coeffs, knots) over xi in [-0.12, 1.0]."""
    c = jnp.asarray(coeffs, dtype=jnp.float64)
    N = _bspline_basis_matrix(xi, knots, degree=3)
    c_view = c.reshape((c.shape[0],) + (1,) * jnp.asarray(xi).ndim)
    return jnp.sum(c_view * N, axis=0)


def eval_cubic_bspline_d1(coeffs: jnp.ndarray, knots: jnp.ndarray, xi: jnp.ndarray) -> jnp.ndarray:
    """Exact analytical first derivative dPhi / dxi of a clamped cubic (p=3) B-spline."""
    dc, t1 = _bspline_derivative_control_points(coeffs, knots, degree=3)
    N2 = _bspline_basis_matrix(xi, t1, degree=2)
    dc_view = dc.reshape((dc.shape[0],) + (1,) * jnp.asarray(xi).ndim)
    return jnp.sum(dc_view * N2, axis=0)


def eval_cubic_bspline_d2(coeffs: jnp.ndarray, knots: jnp.ndarray, xi: jnp.ndarray) -> jnp.ndarray:
    """Exact analytical second derivative d2Phi / dxi2 of a clamped cubic (p=3) B-spline."""
    dc, t1 = _bspline_derivative_control_points(coeffs, knots, degree=3)
    d2c, t2 = _bspline_derivative_control_points(dc, t1, degree=2)
    N1 = _bspline_basis_matrix(xi, t2, degree=1)
    d2c_view = d2c.reshape((d2c.shape[0],) + (1,) * jnp.asarray(xi).ndim)
    return jnp.sum(d2c_view * N1, axis=0)


def radial_fairness_energy_bernstein(coeffs: jnp.ndarray) -> jnp.ndarray:
    """Exact analytical C2 fairness energy integral_0^1 (d2Phi / dxi2)^2 dxi for Bernstein laws."""
    xi_quad = 0.5 * (_GL16_NODES + 1.0)
    w_quad = 0.5 * _GL16_WEIGHTS
    d2 = eval_bernstein_d2(coeffs, xi_quad)
    return jnp.sum(w_quad * (d2 * d2))


def radial_fairness_energy_bspline(coeffs: jnp.ndarray, knots: jnp.ndarray) -> jnp.ndarray:
    """Piecewise-exact C2 fairness energy integral_0^1 (d2Phi / dxi2)^2 dxi across all cubic B-spline spans."""
    t = jnp.asarray(knots, dtype=jnp.float64)
    # Active span endpoints for clamped cubic spline are t[3 .. M], where M = len(t) - 4
    span_breaks = t[3 : t.shape[0] - 3]
    a = span_breaks[:-1]  # (n_spans,)
    b = span_breaks[1:]   # (n_spans,)
    half = 0.5 * (b - a)  # (n_spans,)
    mid = 0.5 * (a + b)   # (n_spans,)

    # Quadrature points across every span: shape (n_spans, 16)
    xi_q = mid[:, None] + half[:, None] * _GL16_NODES[None, :]
    d2 = eval_cubic_bspline_d2(coeffs, t, xi_q)
    span_integrals = half * jnp.sum(_GL16_WEIGHTS[None, :] * (d2 * d2), axis=1)
    return jnp.sum(span_integrals)


def eval_radial_law_jax(
    coeffs: jnp.ndarray,
    xi: jnp.ndarray,
    *,
    basis: str = "bernstein",
    knots: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Unified JAX evaluator for either Bernstein or clamped cubic B-spline radial laws."""
    if basis == "cubic_bspline":
        if knots is None:
            raise ValueError("knots array is required when basis='cubic_bspline'")
        return eval_cubic_bspline(coeffs, knots, xi)
    return eval_bernstein(coeffs, xi)


def total_radial_fairness_energy_jax(
    laws_coeffs: Dict[str, jnp.ndarray],
    laws_meta: Dict[str, tuple[str, jnp.ndarray | None]],
    weights: Dict[str, float] | None = None,
) -> jnp.ndarray:
    """Weighted sum of analytical C2 fairness energies across all 7 radial laws."""
    default_w = {
        "pitch_over_D": 1.0,
        "rake_over_D": 2.0,
        "skew_deg": 1.0e-3,  # normalize deg^2 -> O(1)
        "chord_over_D": 1.5,
        "thickness_over_c": 2.0,
        "camber_over_c": 4.0,
        "tip_rake_over_D": 2.0,
    }
    w_map = default_w if weights is None else weights
    total = jnp.array(0.0, dtype=jnp.float64)
    for name, c_arr in laws_coeffs.items():
        basis, knots = laws_meta[name]
        w = float(w_map.get(name, 1.0))
        if basis == "cubic_bspline" and knots is not None:
            e_i = radial_fairness_energy_bspline(c_arr, knots)
        else:
            e_i = radial_fairness_energy_bernstein(c_arr)
        total = total + w * e_i
    return total


def evaluate_radial_laws_bundle(spec: Any, xi: jnp.ndarray | np.ndarray) -> Dict[str, jnp.ndarray]:
    """Evaluate all 7 radial laws (+ first & second derivatives and fairness energies) from a `PropellerSpec`."""
    xi_j = jnp.asarray(xi, dtype=jnp.float64)
    out: Dict[str, jnp.ndarray] = {"xi": xi_j}
    fairness_total = jnp.array(0.0, dtype=jnp.float64)

    for name, law in spec.radial_laws.as_map().items():
        c = jnp.asarray(law.coeffs, dtype=jnp.float64)
        if law.basis == "cubic_bspline":
            k = jnp.asarray(law.full_clamped_knots(), dtype=jnp.float64)
            val = eval_cubic_bspline(c, k, xi_j)
            d1 = eval_cubic_bspline_d1(c, k, xi_j)
            d2 = eval_cubic_bspline_d2(c, k, xi_j)
            e_c2 = radial_fairness_energy_bspline(c, k)
        else:
            val = eval_bernstein(c, xi_j)
            d1 = eval_bernstein_d1(c, xi_j)
            d2 = eval_bernstein_d2(c, xi_j)
            e_c2 = radial_fairness_energy_bernstein(c)

        # Enforce smooth positive physical floor on chord and thickness during root over-extension xi < 0
        if name == "chord_over_D":
            val = jnp.sqrt(val * val + (0.015) ** 2)
        elif name == "thickness_over_c":
            val = jnp.sqrt(val * val + (0.008) ** 2)

        out[name] = val
        out[f"{name}_d1"] = d1
        out[f"{name}_d2"] = d2
        out[f"{name}_fairness"] = e_c2
        w_scale = 1.0e-3 if name == "skew_deg" else 1.0
        fairness_total = fairness_total + w_scale * e_c2

    out["skew_rad"] = jnp.deg2rad(out["skew_deg"])
    out["fairness_total"] = fairness_total
    return out


def evaluate_radial_laws_numpy(spec: Any, xi: np.ndarray) -> Dict[str, np.ndarray]:
    """Sub-0.2ms pure NumPy evaluation of all 7 radial laws (used by Tier-0 <5ms gatekeeper & BEMT inner loop)."""
    x = np.asarray(xi, dtype=np.float64)
    out: Dict[str, np.ndarray] = {"xi": x}

    for name, law in spec.radial_laws.as_map().items():
        c = np.asarray(law.coeffs, dtype=np.float64)
        if law.basis == "cubic_bspline":
            from scipy.interpolate import BSpline

            k = np.asarray(law.full_clamped_knots(), dtype=np.float64)
            spl = BSpline(k, c, 3, extrapolate=True)
            val = np.asarray(spl(x), dtype=np.float64)
        else:
            n = c.shape[0] - 1
            b = np.broadcast_to(c.reshape((n + 1,) + (1,) * x.ndim), (n + 1,) + x.shape).copy()
            omx = 1.0 - x
            for _ in range(n):
                b = omx * b[:-1] + x * b[1:]
            val = b[0]

        if name == "chord_over_D":
            val = np.sqrt(val * val + (0.015) ** 2)
        elif name == "thickness_over_c":
            val = np.sqrt(val * val + (0.008) ** 2)
        out[name] = val

    out["skew_rad"] = np.deg2rad(out["skew_deg"])
    return out


# ==============================================================================
# Permissive Clamped B-Spline & Rational NURBS 1D Kernel (Replaces GPL `splipy`)
# ==============================================================================


def make_clamped_knots_np(n_ctrl: int, degree: int) -> np.ndarray:
    """Construct open-uniform (clamped) knot vector of length `n_ctrl + degree + 1` on `[0, 1]`."""
    deg = min(int(degree), max(int(n_ctrl) - 1, 1))
    n_int = int(n_ctrl) - deg - 1
    if n_int > 0:
        interior = np.linspace(0.0, 1.0, n_int + 2, dtype=np.float64)[1:-1]
    else:
        interior = np.empty(0, dtype=np.float64)
    return np.concatenate(
        [
            np.zeros(deg + 1, dtype=np.float64),
            interior,
            np.ones(deg + 1, dtype=np.float64),
        ]
    )


def clamped_greville_abscissae_np(
    n_ctrl: int,
    degree: int,
    knots: np.ndarray | list[float] | None = None,
) -> np.ndarray:
    """Compute exact Greville abscissae `xi_i* = (1/p) * sum_{j=1..p} t_{i+j}` on `[0, 1]`."""
    n = max(int(n_ctrl), 2)
    deg = min(int(degree), n - 1)
    t = make_clamped_knots_np(n, deg) if knots is None else np.asarray(knots, dtype=np.float64)
    if deg <= 0:
        return t[:n].copy()
    return np.array([float(np.sum(t[i + 1 : i + 1 + deg])) / float(deg) for i in range(n)], dtype=np.float64)


def bspline_basis_and_derivs_np(
    u: np.ndarray,
    knots: np.ndarray | list[float],
    degree: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate clamped B-spline basis `B0`, 1st derivative `B1`, and 2nd derivative `B2` of shape `(len(u), n_ctrl)`."""
    x = np.asarray(u, dtype=np.float64).ravel()
    t = np.asarray(knots, dtype=np.float64).ravel()
    deg = int(degree)
    n_basis = len(t) - deg - 1
    n_spans = len(t) - 1

    first_active = deg
    last_active = n_basis - 1

    t_lo = t[:-1, None]
    t_hi = t[1:, None]
    non_empty = (t_hi - t_lo) > 1.0e-14
    idx = np.arange(n_spans)[:, None]

    in_interior = (x[None, :] >= t_lo) & (x[None, :] < t_hi) & non_empty
    is_first = (idx == first_active) & (x[None, :] < t_lo) & non_empty
    is_last = (idx == last_active) & (x[None, :] >= t_hi) & non_empty

    levels: list[np.ndarray] = [np.where(in_interior | is_first | is_last, 1.0, 0.0)]
    N = levels[0]
    for p in range(1, deg + 1):
        m_curr = len(t) - p - 1
        d1 = (t[p : p + m_curr] - t[:m_curr])[:, None]
        d2 = (t[p + 1 : p + 1 + m_curr] - t[1 : 1 + m_curr])[:, None]
        ti = t[:m_curr, None]
        tip1 = t[p + 1 : p + 1 + m_curr, None]
        w1 = np.where(d1 > 1.0e-14, (x[None, :] - ti) / np.where(d1 > 1.0e-14, d1, 1.0), 0.0)
        w2 = np.where(d2 > 1.0e-14, (tip1 - x[None, :]) / np.where(d2 > 1.0e-14, d2, 1.0), 0.0)
        N = w1 * N[:-1] + w2 * N[1:]
        levels.append(N)

    B0 = levels[deg].T  # (len(u), n_basis)

    if deg >= 1:
        N_pm1 = levels[deg - 1]  # (n_basis + 1, len(u))
        d_left = (t[deg : deg + n_basis] - t[:n_basis])[:, None]
        d_right = (t[deg + 1 : deg + 1 + n_basis] - t[1 : 1 + n_basis])[:, None]
        term_l = np.where(d_left > 1.0e-14, N_pm1[:-1] / np.where(d_left > 1.0e-14, d_left, 1.0), 0.0)
        term_r = np.where(d_right > 1.0e-14, N_pm1[1:] / np.where(d_right > 1.0e-14, d_right, 1.0), 0.0)
        B1 = (float(deg) * (term_l - term_r)).T
    else:
        B1 = np.zeros_like(B0)

    if deg >= 2:
        N_pm2 = levels[deg - 2]  # (n_basis + 2, len(u))
        m_pm1 = n_basis + 1
        dl1 = (t[deg - 1 : deg - 1 + m_pm1] - t[:m_pm1])[:, None]
        dr1 = (t[deg : deg + m_pm1] - t[1 : 1 + m_pm1])[:, None]
        tl1 = np.where(dl1 > 1.0e-14, N_pm2[:-1] / np.where(dl1 > 1.0e-14, dl1, 1.0), 0.0)
        tr1 = np.where(dr1 > 1.0e-14, N_pm2[1:] / np.where(dr1 > 1.0e-14, dr1, 1.0), 0.0)
        dN_pm1 = float(deg - 1) * (tl1 - tr1)  # (n_basis + 1, len(u))

        d_left = (t[deg : deg + n_basis] - t[:n_basis])[:, None]
        d_right = (t[deg + 1 : deg + 1 + n_basis] - t[1 : 1 + n_basis])[:, None]
        term2_l = np.where(d_left > 1.0e-14, dN_pm1[:-1] / np.where(d_left > 1.0e-14, d_left, 1.0), 0.0)
        term2_r = np.where(d_right > 1.0e-14, dN_pm1[1:] / np.where(d_right > 1.0e-14, d_right, 1.0), 0.0)
        B2 = (float(deg) * (term2_l - term2_r)).T
    else:
        B2 = np.zeros_like(B0)

    return B0, B1, B2


def bspline_basis_and_derivs_jax(
    u: jnp.ndarray,
    knots: jnp.ndarray,
    degree: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Pure `jax.numpy` (`float64`) evaluation of clamped B-spline basis `(B0, B1, B2)` of shape `(len(u), n_ctrl)`."""
    x = jnp.asarray(u, dtype=jnp.float64).reshape(-1)
    t = jnp.asarray(knots, dtype=jnp.float64).reshape(-1)
    deg = int(degree)
    n_basis = t.shape[0] - deg - 1
    n_spans = t.shape[0] - 1

    first_active = deg
    last_active = n_basis - 1

    t_lo = t[:-1, None]
    t_hi = t[1:, None]
    non_empty = (t_hi - t_lo) > 1.0e-14
    idx = jnp.arange(n_spans)[:, None]

    in_interior = (x[None, :] >= t_lo) & (x[None, :] < t_hi) & non_empty
    is_first = (idx == first_active) & (x[None, :] < t_lo) & non_empty
    is_last = (idx == last_active) & (x[None, :] >= t_hi) & non_empty

    levels: list[jnp.ndarray] = [jnp.where(in_interior | is_first | is_last, 1.0, 0.0).astype(jnp.float64)]
    N = levels[0]
    for p in range(1, deg + 1):
        m_curr = t.shape[0] - p - 1
        d1 = (t[p : p + m_curr] - t[:m_curr])[:, None]
        d2 = (t[p + 1 : p + 1 + m_curr] - t[1 : 1 + m_curr])[:, None]
        ti = t[:m_curr, None]
        tip1 = t[p + 1 : p + 1 + m_curr, None]
        w1 = jnp.where(d1 > 1.0e-14, (x[None, :] - ti) / jnp.where(d1 > 1.0e-14, d1, 1.0), 0.0)
        w2 = jnp.where(d2 > 1.0e-14, (tip1 - x[None, :]) / jnp.where(d2 > 1.0e-14, d2, 1.0), 0.0)
        N = w1 * N[:-1] + w2 * N[1:]
        levels.append(N)

    B0 = levels[deg].T

    if deg >= 1:
        N_pm1 = levels[deg - 1]
        d_left = (t[deg : deg + n_basis] - t[:n_basis])[:, None]
        d_right = (t[deg + 1 : deg + 1 + n_basis] - t[1 : 1 + n_basis])[:, None]
        term_l = jnp.where(d_left > 1.0e-14, N_pm1[:-1] / jnp.where(d_left > 1.0e-14, d_left, 1.0), 0.0)
        term_r = jnp.where(d_right > 1.0e-14, N_pm1[1:] / jnp.where(d_right > 1.0e-14, d_right, 1.0), 0.0)
        B1 = (float(deg) * (term_l - term_r)).T
    else:
        B1 = jnp.zeros_like(B0)

    if deg >= 2:
        N_pm2 = levels[deg - 2]
        m_pm1 = n_basis + 1
        dl1 = (t[deg - 1 : deg - 1 + m_pm1] - t[:m_pm1])[:, None]
        dr1 = (t[deg : deg + m_pm1] - t[1 : 1 + m_pm1])[:, None]
        tl1 = jnp.where(dl1 > 1.0e-14, N_pm2[:-1] / jnp.where(dl1 > 1.0e-14, dl1, 1.0), 0.0)
        tr1 = jnp.where(dr1 > 1.0e-14, N_pm2[1:] / jnp.where(dr1 > 1.0e-14, dr1, 1.0), 0.0)
        dN_pm1 = float(deg - 1) * (tl1 - tr1)

        d_left = (t[deg : deg + n_basis] - t[:n_basis])[:, None]
        d_right = (t[deg + 1 : deg + 1 + n_basis] - t[1 : 1 + n_basis])[:, None]
        term2_l = jnp.where(d_left > 1.0e-14, dN_pm1[:-1] / jnp.where(d_left > 1.0e-14, d_left, 1.0), 0.0)
        term2_r = jnp.where(d_right > 1.0e-14, dN_pm1[1:] / jnp.where(d_right > 1.0e-14, d_right, 1.0), 0.0)
        B2 = (float(deg) * (term2_l - term2_r)).T
    else:
        B2 = jnp.zeros_like(B0)

    return B0, B1, B2


def eval_clamped_nurbs_1d_np(
    ctrl_y: Any,
    u: np.ndarray,
    *,
    degree: int = 3,
    weights: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Permissive drop-in replacement for `eval_splipy_1d(ctrl_y, u, degree=degree, weights=weights)`."""
    cy = np.asarray(ctrl_y, dtype=np.float64).ravel()
    n = len(cy)
    if n < 2:
        cy = np.repeat(cy[0] if n == 1 else 0.0, 2)
        n = 2
    deg = min(int(degree), n - 1)
    uq = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
    knots = make_clamped_knots_np(n, deg)
    B0, B1, B2 = bspline_basis_and_derivs_np(uq, knots, deg)

    if weights is None:
        y = B0 @ cy
        dy = B1 @ cy
        d2y = B2 @ cy
        return y, dy, d2y

    w = np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 1.0e-4)
    if len(w) != n:
        w = np.ones(n, dtype=np.float64)
    grev = clamped_greville_abscissae_np(n, deg, knots)

    W = np.maximum(B0 @ w, 1.0e-12)
    W1 = B1 @ w
    W2 = B2 @ w

    wx = w * grev
    wy = w * cy

    Ax = B0 @ wx
    Ax1 = B1 @ wx
    Ax2 = B2 @ wx
    x_t = Ax / W
    dx_dt = (Ax1 - x_t * W1) / W
    d2x_dt2 = (Ax2 - 2.0 * dx_dt * W1 - x_t * W2) / W

    Ay = B0 @ wy
    Ay1 = B1 @ wy
    Ay2 = B2 @ wy
    y_t = Ay / W
    dy_dt = (Ay1 - y_t * W1) / W
    d2y_dt2 = (Ay2 - 2.0 * dy_dt * W1 - y_t * W2) / W

    du_dt = np.maximum(dx_dt, 1.0e-6)
    dy_du = dy_dt / du_dt
    d2y_du2 = (d2y_dt2 * du_dt - dy_dt * d2x_dt2) / np.maximum(du_dt ** 3, 1.0e-12)
    return y_t, dy_du, d2y_du2


def eval_clamped_nurbs_1d_jax(
    ctrl_y: jnp.ndarray,
    u: jnp.ndarray,
    *,
    degree: int = 3,
    weights: jnp.ndarray | None = None,
    knots: jnp.ndarray | None = None,
    greville: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Pure `@jax.jit`-compatible (`float64`) rational/non-rational 1D clamped NURBS evaluator."""
    cy = jnp.asarray(ctrl_y, dtype=jnp.float64).reshape(-1)
    n = cy.shape[0]
    deg = min(int(degree), max(n - 1, 1))
    uq = jnp.clip(jnp.asarray(u, dtype=jnp.float64).reshape(-1), 0.0, 1.0)
    t_j = jnp.asarray(make_clamped_knots_np(n, deg), dtype=jnp.float64) if knots is None else jnp.asarray(knots, dtype=jnp.float64)
    B0, B1, B2 = bspline_basis_and_derivs_jax(uq, t_j, deg)

    if weights is None:
        return B0 @ cy, B1 @ cy, B2 @ cy

    w = jnp.maximum(jnp.asarray(weights, dtype=jnp.float64).reshape(-1), 1.0e-4)
    grev = (
        jnp.asarray(clamped_greville_abscissae_np(n, deg), dtype=jnp.float64)
        if greville is None
        else jnp.asarray(greville, dtype=jnp.float64)
    )

    W = jnp.maximum(B0 @ w, 1.0e-12)
    W1 = B1 @ w
    W2 = B2 @ w

    wx = w * grev
    wy = w * cy

    Ax = B0 @ wx
    Ax1 = B1 @ wx
    Ax2 = B2 @ wx
    x_t = Ax / W
    dx_dt = (Ax1 - x_t * W1) / W
    d2x_dt2 = (Ax2 - 2.0 * dx_dt * W1 - x_t * W2) / W

    Ay = B0 @ wy
    Ay1 = B1 @ wy
    Ay2 = B2 @ wy
    y_t = Ay / W
    dy_dt = (Ay1 - y_t * W1) / W
    d2y_dt2 = (Ay2 - 2.0 * dy_dt * W1 - y_t * W2) / W

    du_dt = jnp.maximum(dx_dt, 1.0e-6)
    dy_du = dy_dt / du_dt
    d2y_du2 = (d2y_dt2 * du_dt - dy_dt * d2x_dt2) / jnp.maximum(du_dt ** 3, 1.0e-12)
    return y_t, dy_du, d2y_du2

