"""
multifidelity.py — Kennedy & O'Hagan (2000) / Forrester, Sóbester & Keane (2007) Multi-Fidelity
Autoregressive Co-Kriging Surrogate & Bayesian Expected-Constrained-Improvement (``ECI``) Propeller
Optimizer combining dense surface-panel BEM with sparse viscous estimates or explicitly requested CFD.

Mathematical & Hydrodynamic Architecture:
1. **Autoregressive Multi-Fidelity Co-Kriging (``CoKrigingSurrogate``)**:
   Models high-fidelity response ``y_HF(x) = rho * y_LF(x) + delta(x)`` on normalized ``[0, 1]^d`` design space
   with ARD or isotropic **Matérn-5/2** covariance kernels:
   - *Stage A*: Fits Low-Fidelity GP ``(mu_LF, sigma2_LF, lengthscales_LF, nugget_LF)`` on ``(X_lf, y_lf)``
     by maximizing the exact Cholesky-factored Gaussian log-marginal likelihood via multi-start ``L-BFGS-B``.
   - *Stage B*: Evaluates ``y_lf_at_hf`` (exact ``y_lf`` when ``x_hf in X_lf``, otherwise Stage-A LF GP posterior
     mean), forms discrepancy ``d = y_hf - rho * y_lf_at_hf``, and fits ``(rho, mu_d, sigma2_d, lengthscales_d,
     nugget_d)`` by exact Cholesky marginal likelihood maximization.
   - *Stage C*: Assembles the full block Co-Kriging covariance matrix ``C`` with adaptive Cholesky jitter
     stabilization and Universal Co-Kriging two-level GLS mean projection, providing fast vectorized
     ``predict(X_query) -> (mean_hf, std_hf)`` and analytical Dubrule Leave-One-Out Cross-Validation
     ``loocv_r2() -> float``.
2. A study uses exactly one secondary source: a viscous correction to BEM (offline),
   a callback (unverified), or live Fluent evaluations with load and convergence checks.
3. **Bayesian Expected Constrained Improvement Active Infill Optimizer (``run_multifidelity_bem_rans_optimization``)**:
   Parameterizes ``geom_baseline`` via smooth F-Splines, runs a dense quasi-random ``Sobol`` 3D BEM DoE,
   anchors sparse secondary evaluations (Baseline ``Design 000`` + best LF efficiency + best LF low-pulse +
   maximin space-filling farthest point), executes active Bayesian ``ECI`` infill over a 512-point candidate
   pool, selects only feasible evaluated candidates and renders the 4-panel diagnostic figure
   ``propeller_multifidelity_cokriging.png``.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import math
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg, optimize
from scipy.spatial.distance import cdist
from scipy.stats import norm, qmc

from ..progress import StoppedByUser
from . import bem3d, cfd_openwater, fspline, optimizer, strength
from .fspline import FSplineBladeParameters, build_fspline_geometry
from .spec import BladeDesignSpec, BladeGeometry, MultiFidelitySpec, OperatingCondition
from .wake_scaling import WakeField3D


# ============================================================================
# 1. Matérn-5/2 Kernels, Single-Fidelity Kriging & Autoregressive Co-Kriging
# ============================================================================


def matern52_correlation(X1: np.ndarray, X2: np.ndarray, lengthscales: np.ndarray) -> np.ndarray:
    """Evaluate anisotropic (ARD) or isotropic Matérn-5/2 correlation matrix ``R(X1, X2; ell)``.

    .. math::
        R(r) = \\left(1 + \\sqrt{5}\\,r + \\frac{5}{3}\\,r^2\\right) \\exp\\left(-\\sqrt{5}\\,r\\right),
        \\qquad r(x, x') = \\sqrt{\\sum_{k=1}^{d} \\left(\\frac{x_k - x'_k}{\\ell_k}\\right)^2}.
    """
    A = np.atleast_2d(np.asarray(X1, dtype=float))
    B = np.atleast_2d(np.asarray(X2, dtype=float))
    ell = np.maximum(np.broadcast_to(np.asarray(lengthscales, dtype=float).ravel(), (A.shape[1],)), 1e-6)
    r = cdist(A / ell[None, :], B / ell[None, :], metric="euclidean")
    s5r = math.sqrt(5.0) * r
    return (1.0 + s5r + (5.0 / 3.0) * (r * r)) * np.exp(-s5r)


def _robust_cholesky(mat: np.ndarray, base_jitter: float = 0.0) -> Tuple[np.ndarray, bool, float]:
    """Compute lower-triangular Cholesky factor ``L`` of symmetric matrix ``mat`` with escalating diagonal jitter."""
    M = 0.5 * (mat + mat.T)
    n = M.shape[0]
    diag_scale = max(float(np.mean(np.diag(M))), 1.0)
    jit = max(float(base_jitter), 0.0)
    for k in range(10):
        try:
            M_reg = M + (jit * np.eye(n)) if jit > 0.0 else M
            L, low = linalg.cho_factor(M_reg, lower=True, check_finite=False)
            return L, low, jit
        except linalg.LinAlgError:
            jit = (1e-11 * diag_scale) if k == 0 else max(jit * 10.0, 1e-11 * diag_scale * (10.0 ** k))
    # Eigenvalue floor fallback if severely ill-conditioned
    vals, vecs = linalg.eigh(M)
    vals_clamped = np.maximum(vals, 1e-9 * diag_scale)
    M_spd = (vecs * vals_clamped[None, :]) @ vecs.T
    L, low = linalg.cho_factor(0.5 * (M_spd + M_spd.T), lower=True, check_finite=False)
    return L, low, float(1e-9 * diag_scale)


def _infer_normalization_bounds(
    X_all: np.ndarray,
    bounds: Optional[Tuple[Sequence[float], Sequence[float]]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Resolve lower/upper normalization bounds mapping ``X`` onto ``[0, 1]^d``."""
    d = X_all.shape[1]
    if bounds is not None:
        lb = np.asarray(bounds[0], dtype=float).ravel()
        ub = np.asarray(bounds[1], dtype=float).ravel()
        if len(lb) != d or len(ub) != d:
            raise ValueError(f"Expected bounds of dimension {d}, got ({len(lb)}, {len(ub)}).")
        if not np.isfinite([lb, ub]).all() or np.any(ub <= lb):
            raise ValueError("Co-kriging bounds must be finite and increasing.")
        return lb, ub

    xmin = np.min(X_all, axis=0)
    xmax = np.max(X_all, axis=0)
    # Preserve exact [0, 1]^d coordinates when inputs already lie in unit hypercube
    if np.all(xmin >= -1e-9) and np.all(xmax <= 1.0 + 1e-9) and np.all((xmax - xmin) <= 1.0 + 2e-9):
        return np.zeros(d, dtype=float), np.ones(d, dtype=float)
    span = np.where((xmax - xmin) > 1e-12, xmax - xmin, 1.0)
    return xmin, xmin + span


def _fit_single_gp_matern52(
    U: np.ndarray,
    y: np.ndarray,
    *,
    ard: bool = True,
    lengthscale_bounds: Tuple[float, float] = (0.04, 6.0),
    nugget_bounds: Tuple[float, float] = (1e-10, 1e-8),
    n_restarts: int = 8,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Fit a Matérn-5/2 Universal/Ordinary Kriging GP ``(mu, sigma2, lengthscales, nugget)`` on ``U in [0, 1]^d``
    by maximizing exact Cholesky profiled log-marginal likelihood via multi-start ``L-BFGS-B``.
    """
    n, d = U.shape
    yv = np.asarray(y, dtype=float).ravel()
    if len(yv) != n:
        raise ValueError(f"Incompatible shapes: X has {n} rows, y has {len(yv)} entries.")

    y_ptp = float(np.ptp(yv)) if n > 1 else 0.0
    if n <= 1 or y_ptp < 1e-13:
        mu0 = float(np.mean(yv)) if n > 0 else 0.0
        nug0 = float(math.sqrt(nugget_bounds[0] * nugget_bounds[1]))
        ell0 = np.ones(d, dtype=float)
        R0 = matern52_correlation(U, U, ell0) + nug0 * np.eye(max(n, 1))
        L0, low0, _ = _robust_cholesky(R0)
        return {
            "mu": mu0,
            "sigma2": 1e-12,
            "lengthscales": ell0,
            "nugget": nug0,
            "L": L0,
            "lower": low0,
            "alpha": np.zeros(n, dtype=float),
            "ones_Rinv_ones": float(max(n, 1)),
            "log_marginal_likelihood": 0.0,
        }

    use_ard = bool(ard and d > 1 and n >= d + 2)
    n_ell = d if use_ard else 1
    lo_l, hi_l = math.log(max(lengthscale_bounds[0], 1e-4)), math.log(max(lengthscale_bounds[1], 1e-2))
    lo_n, hi_n = math.log(max(nugget_bounds[0], 1e-12)), math.log(max(nugget_bounds[1], 1e-11))
    opt_bounds = [(lo_l, hi_l)] * n_ell + [(lo_n, hi_n)]
    ones = np.ones(n, dtype=float)
    weak_reg = 1e-3 if (use_ard and n < 3 * d) else 0.0

    def _profile_stats(theta: np.ndarray) -> Optional[Tuple[float, float, float, np.ndarray, float, np.ndarray, bool]]:
        log_ell = np.asarray(theta[:n_ell], dtype=float)
        ell_vec = np.broadcast_to(np.exp(log_ell), (d,)).copy()
        nug = float(np.exp(theta[n_ell]))
        R = matern52_correlation(U, U, ell_vec) + nug * np.eye(n)
        try:
            L, low = linalg.cho_factor(R, lower=True, check_finite=False)
        except linalg.LinAlgError:
            return None
        Rinv_y = linalg.cho_solve((L, low), yv, check_finite=False)
        Rinv_1 = linalg.cho_solve((L, low), ones, check_finite=False)
        denom = max(float(ones @ Rinv_1), 1e-15)
        mu_hat = float(ones @ Rinv_y) / denom
        res = yv - mu_hat
        Rinv_res = Rinv_y - mu_hat * Rinv_1
        quad = max(float(res @ Rinv_res), 1e-16 * (y_ptp ** 2))
        sigma2_hat = quad / float(n)
        log_det_half = float(np.sum(np.log(np.maximum(np.diag(L), 1e-18))))
        nll = 0.5 * float(n) * math.log(max(sigma2_hat, 1e-30)) + log_det_half
        if weak_reg > 0.0:
            nll += weak_reg * float(np.sum(log_ell ** 2))
        return nll, mu_hat, sigma2_hat, ell_vec, nug, L, low

    def _obj(theta: np.ndarray) -> float:
        st = _profile_stats(theta)
        return float(st[0]) if st is not None else 1.0e12

    rng = np.random.default_rng(int(seed))
    n_st = max(int(n_restarts), 3)
    mid_nug = 0.5 * (lo_n + hi_n)
    init_points: List[np.ndarray] = []
    for base_ell in (0.18, 0.45, 1.10):
        init_points.append(np.concatenate([np.full(n_ell, np.clip(math.log(base_ell), lo_l, hi_l)), [mid_nug]]))
    while len(init_points) < n_st:
        rand_l = rng.uniform(lo_l + 0.1 * (hi_l - lo_l), hi_l - 0.1 * (hi_l - lo_l), size=n_ell)
        rand_n = rng.uniform(lo_n, hi_n, size=1)
        init_points.append(np.concatenate([rand_l, rand_n]))

    best_theta = init_points[0]
    best_val = _obj(best_theta)
    for x0 in init_points:
        res_opt = optimize.minimize(_obj, x0, method="L-BFGS-B", bounds=opt_bounds, options={"maxiter": 120, "ftol": 1e-9})
        if np.isfinite(res_opt.fun) and float(res_opt.fun) < best_val:
            best_val = float(res_opt.fun)
            best_theta = np.asarray(res_opt.x, dtype=float)

    final_st = _profile_stats(best_theta)
    if final_st is None:
        ell_vec = np.broadcast_to(np.exp(best_theta[:n_ell]), (d,)).copy()
        nug = float(np.exp(best_theta[n_ell]))
        R = matern52_correlation(U, U, ell_vec) + nug * np.eye(n)
        L, low, jit = _robust_cholesky(R)
        nug += jit
        Rinv_y = linalg.cho_solve((L, low), yv, check_finite=False)
        Rinv_1 = linalg.cho_solve((L, low), ones, check_finite=False)
        denom = max(float(ones @ Rinv_1), 1e-15)
        mu_hat = float(ones @ Rinv_y) / denom
        res = yv - mu_hat
        alpha = linalg.cho_solve((L, low), res, check_finite=False)
        sigma2_hat = max(float(res @ alpha) / float(n), 1e-16)
        nll = 0.5 * float(n) * math.log(sigma2_hat) + float(np.sum(np.log(np.maximum(np.diag(L), 1e-18))))
    else:
        nll, mu_hat, sigma2_hat, ell_vec, nug, L, low = final_st
        Rinv_1 = linalg.cho_solve((L, low), ones, check_finite=False)
        denom = max(float(ones @ Rinv_1), 1e-15)
        alpha = linalg.cho_solve((L, low), yv - mu_hat, check_finite=False)

    log_ml = -float(nll) - 0.5 * float(n) * (1.0 + math.log(2.0 * math.pi))
    return {
        "mu": float(mu_hat),
        "sigma2": float(sigma2_hat),
        "lengthscales": ell_vec,
        "nugget": float(nug),
        "L": L,
        "lower": low,
        "alpha": alpha,
        "ones_Rinv_ones": float(denom),
        "log_marginal_likelihood": float(log_ml),
    }


class KrigingSurrogate:
    """Single-fidelity Matérn-5/2 Universal/Ordinary Kriging Gaussian Process surrogate on ``[0, 1]^d``."""

    def __init__(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        *,
        ard: bool = True,
        bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
        lengthscale_bounds: Tuple[float, float] = (0.04, 6.0),
        nugget_bounds: Tuple[float, float] = (1e-10, 1e-8),
        n_restarts: int = 8,
        seed: int = 2026,
    ) -> None:
        self.ard = bool(ard)
        self.bounds = bounds
        self.lengthscale_bounds = lengthscale_bounds
        self.nugget_bounds = nugget_bounds
        self.n_restarts = int(n_restarts)
        self.seed = int(seed)

        self.lb_: Optional[np.ndarray] = None
        self.ub_: Optional[np.ndarray] = None
        self.X_norm: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None
        self.mu: float = 0.0
        self.sigma2: float = 1.0
        self.lengthscales: np.ndarray = np.array([1.0], dtype=float)
        self.nugget: float = 1e-8
        self._L: Optional[np.ndarray] = None
        self._lower: bool = True
        self._alpha: Optional[np.ndarray] = None
        self._ones_Rinv_ones: float = 1.0

        if X is not None and y is not None:
            self.fit(X, y)

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        Xa = np.asarray(X, dtype=float)
        if Xa.ndim == 1:
            d_exp = 1 if self.lb_ is None else len(self.lb_)
            Xa = Xa.reshape(-1, 1) if d_exp == 1 else Xa.reshape(1, -1)
        assert self.lb_ is not None and self.ub_ is not None
        return (Xa - self.lb_[None, :]) / np.maximum(self.ub_[None, :] - self.lb_[None, :], 1e-12)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KrigingSurrogate":
        Xa = np.asarray(X, dtype=float)
        if Xa.ndim == 1:
            Xa = Xa[:, None]
        yv = np.asarray(y, dtype=float).ravel()
        self.lb_, self.ub_ = _infer_normalization_bounds(Xa, self.bounds)
        U = self._normalize(Xa)
        gp = _fit_single_gp_matern52(
            U,
            yv,
            ard=self.ard,
            lengthscale_bounds=self.lengthscale_bounds,
            nugget_bounds=self.nugget_bounds,
            n_restarts=self.n_restarts,
            seed=self.seed,
        )
        self.X_norm = U
        self.y = yv.copy()
        self.mu = gp["mu"]
        self.sigma2 = gp["sigma2"]
        self.lengthscales = gp["lengthscales"]
        self.nugget = gp["nugget"]
        self._L = gp["L"]
        self._lower = gp["lower"]
        self._alpha = gp["alpha"]
        self._ones_Rinv_ones = gp["ones_Rinv_ones"]
        return self

    def predict(self, X_query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.X_norm is None or self._L is None or self._alpha is None:
            raise RuntimeError("KrigingSurrogate must be fitted before calling predict().")
        Uq = self._normalize(X_query)
        r_mat = matern52_correlation(self.X_norm, Uq, self.lengthscales)  # (N, M)
        mean = self.mu + (r_mat.T @ self._alpha)
        v = linalg.solve_triangular(self._L, r_mat, lower=self._lower, check_finite=False)
        r_Rinv_r = np.sum(v * v, axis=0)
        Rinv_1 = linalg.cho_solve((self._L, self._lower), np.ones(len(self.X_norm)), check_finite=False)
        u_uk = (r_mat.T @ Rinv_1) - 1.0
        mse_corr = np.maximum(1.0 + self.nugget - r_Rinv_r + (u_uk ** 2) / max(self._ones_Rinv_ones, 1e-15), 0.0)
        # Subtract observation nugget variance to report latent noiseless function uncertainty
        var = np.maximum(self.sigma2 * np.maximum(mse_corr - self.nugget, 0.0), 0.0)
        # Keep exact small residual variance from interpolation error near nugget
        var_with_nug = np.maximum(self.sigma2 * (1.0 - r_Rinv_r + (u_uk ** 2) / max(self._ones_Rinv_ones, 1e-15)), 0.0)
        std = np.sqrt(np.maximum(var, var_with_nug))
        return mean, std


class CoKrigingSurrogate:
    """Kennedy & O'Hagan (2000) / Forrester, Sóbester & Keane (2007) Autoregressive Multi-Fidelity Co-Kriging.

    Models ``y_HF(x) = rho * y_LF(x) + delta(x)`` on normalized ``[0, 1]^d`` coordinates using Matérn-5/2
    covariance kernels in three coupled stages:
    - **Stage A**: Exact Cholesky marginal-likelihood fit of LF GP ``(mu_LF, sigma2_LF, lengthscales_LF, nugget_LF)``.
    - **Stage B**: Evaluates ``y_lf_at_hf`` (exact ``y_lf`` if ``x_hf in X_lf``, else LF GP posterior mean), forms
      ``d = y_hf - rho * y_lf_at_hf``, and fits ``(rho, mu_d, sigma2_d, lengthscales_d, nugget_d)`` via multi-start
      ``L-BFGS-B`` Cholesky marginal-likelihood maximization.
    - **Stage C**: Assembles the full ``(N_lf + N_hf) x (N_lf + N_hf)`` block Co-Kriging covariance matrix ``C``
      with Cholesky jitter stabilization and Universal Co-Kriging GLS mean projection, supporting vectorized
      ``predict(X_query) -> (mean_hf, std_hf)`` and analytical Dubrule ``loocv_r2() -> float``.
    """

    def __init__(
        self,
        X_lf: Optional[np.ndarray] = None,
        y_lf: Optional[np.ndarray] = None,
        X_hf: Optional[np.ndarray] = None,
        y_hf: Optional[np.ndarray] = None,
        *,
        ard: bool = True,
        ard_discrepancy: Optional[bool] = None,
        bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
        lengthscale_bounds: Tuple[float, float] = (0.04, 8.0),
        nugget_bounds: Tuple[float, float] = (1e-10, 1e-8),
        rho_bounds: Tuple[float, float] = (-5.0, 10.0),
        n_restarts: int = 10,
        seed: int = 2026,
    ) -> None:
        self.ard = bool(ard)
        self.ard_discrepancy = ard_discrepancy
        self.bounds = bounds
        self.lengthscale_bounds = lengthscale_bounds
        self.nugget_bounds = nugget_bounds
        self.rho_bounds = rho_bounds
        self.n_restarts = int(n_restarts)
        self.seed = int(seed)

        # Learned hyperparameters (Stage A & Stage B)
        self.mu_lf: float = 0.0
        self.sigma2_lf: float = 1.0
        self.lengthscales_lf: np.ndarray = np.array([1.0], dtype=float)
        self.nugget_lf: float = 1e-8

        self.rho: float = 1.0
        self.mu_d: float = 0.0
        self.sigma2_d: float = 1.0
        self.lengthscales_d: np.ndarray = np.array([1.0], dtype=float)
        self.nugget_d: float = 1e-8

        # Training arrays & Stage C block matrices
        self.lb_: Optional[np.ndarray] = None
        self.ub_: Optional[np.ndarray] = None
        self.X_lf_norm: Optional[np.ndarray] = None
        self.X_hf_norm: Optional[np.ndarray] = None
        self.y_lf: Optional[np.ndarray] = None
        self.y_hf: Optional[np.ndarray] = None
        self.y_lf_at_hf: Optional[np.ndarray] = None
        self.C_matrix: Optional[np.ndarray] = None
        self.jitter_c_: float = 0.0

        self._lf_gp: Optional[Dict[str, Any]] = None
        self._L_C: Optional[np.ndarray] = None
        self._low_C: bool = True
        self._F_mat: Optional[np.ndarray] = None
        self._Cinv_F: Optional[np.ndarray] = None
        self._Ft_Cinv_F_inv: Optional[np.ndarray] = None
        self._beta_gls: Optional[np.ndarray] = None
        self._alpha_C: Optional[np.ndarray] = None

        if X_lf is not None and y_lf is not None and X_hf is not None and y_hf is not None:
            self.fit(X_lf, y_lf, X_hf, y_hf)

    def _to_2d(self, X: np.ndarray) -> np.ndarray:
        Xa = np.asarray(X, dtype=float)
        if Xa.ndim == 1:
            d_exp = 1 if self.lb_ is None else len(self.lb_)
            Xa = Xa.reshape(-1, 1) if d_exp == 1 else Xa.reshape(1, -1)
        return Xa

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        Xa = self._to_2d(X)
        assert self.lb_ is not None and self.ub_ is not None
        return (Xa - self.lb_[None, :]) / np.maximum(self.ub_[None, :] - self.lb_[None, :], 1e-12)

    def fit(
        self,
        X_lf: np.ndarray,
        y_lf: np.ndarray,
        X_hf: np.ndarray,
        y_hf: np.ndarray,
    ) -> "CoKrigingSurrogate":
        """Fit Stage A (LF GP), Stage B (autoregressive ``rho`` + discrepancy GP), and Stage C (block ``C``)."""
        X_c_raw = np.asarray(X_lf, dtype=float)
        X_e_raw = np.asarray(X_hf, dtype=float)
        if X_c_raw.ndim == 1:
            X_c_raw = X_c_raw[:, None]
        if X_e_raw.ndim == 1:
            X_e_raw = X_e_raw[:, None]
        if X_c_raw.ndim != 2 or X_e_raw.ndim != 2 or not X_c_raw.shape[1]:
            raise ValueError("Expected two matrices of design coordinates.")
        if X_c_raw.shape[1] != X_e_raw.shape[1]:
            raise ValueError(f"Dimension mismatch: X_lf has d={X_c_raw.shape[1]}, X_hf has d={X_e_raw.shape[1]}.")

        y_c = np.asarray(y_lf, dtype=float).ravel()
        y_e = np.asarray(y_hf, dtype=float).ravel()
        if not all(np.isfinite(a).all() for a in (X_c_raw, X_e_raw, y_c, y_e)):
            raise ValueError("Non-finite co-kriging coordinates or observations.")
        n_c, d = X_c_raw.shape
        n_e = X_e_raw.shape[0]
        if len(y_c) != n_c or len(y_e) != n_e:
            raise ValueError("Incompatible sample counts between X_lf/y_lf or X_hf/y_hf.")
        if n_c < 2 or n_e < 2:
            raise ValueError("CoKrigingSurrogate requires at least 2 low-fidelity and 2 high-fidelity samples.")

        self.lb_, self.ub_ = _infer_normalization_bounds(np.vstack([X_c_raw, X_e_raw]), self.bounds)
        U_c = self._normalize(X_c_raw)
        U_e = self._normalize(X_e_raw)
        self.X_lf_norm = U_c
        self.X_hf_norm = U_e
        self.y_lf = y_c.copy()
        self.y_hf = y_e.copy()

        # --- Stage A: Fit Low-Fidelity GP on (U_c, y_c) ---
        lf_gp = _fit_single_gp_matern52(
            U_c,
            y_c,
            ard=self.ard,
            lengthscale_bounds=self.lengthscale_bounds,
            nugget_bounds=self.nugget_bounds,
            n_restarts=self.n_restarts,
            seed=self.seed,
        )
        self._lf_gp = lf_gp
        self.mu_lf = lf_gp["mu"]
        self.sigma2_lf = lf_gp["sigma2"]
        self.lengthscales_lf = lf_gp["lengthscales"]
        self.nugget_lf = lf_gp["nugget"]

        # --- Stage B: Evaluate y_lf_at_hf and fit (rho, mu_d, sigma2_d, lengthscales_d, nugget_d) ---
        dist_ce = cdist(U_e, U_c, metric="euclidean")
        min_idx = np.argmin(dist_ce, axis=1)
        min_dist = dist_ce[np.arange(n_e), min_idx]
        lf_mean_at_hf, _ = self.predict_lf(X_e_raw)
        y_lf_at_hf = np.where(min_dist <= 1e-8, y_c[min_idx], lf_mean_at_hf)
        self.y_lf_at_hf = y_lf_at_hf

        use_ard_d = (
            bool(self.ard_discrepancy)
            if self.ard_discrepancy is not None
            else bool(self.ard and d > 1 and n_e >= d + 3)
        )
        n_ell_d = d if use_ard_d else 1
        lo_l, hi_l = math.log(max(self.lengthscale_bounds[0], 1e-4)), math.log(max(self.lengthscale_bounds[1], 1e-2))
        lo_n, hi_n = math.log(max(self.nugget_bounds[0], 1e-12)), math.log(max(self.nugget_bounds[1], 1e-11))
        rho_lo, rho_hi = float(self.rho_bounds[0]), float(self.rho_bounds[1])
        bounds_b = [(rho_lo, rho_hi)] + [(lo_l, hi_l)] * n_ell_d + [(lo_n, hi_n)]
        ones_e = np.ones(n_e, dtype=float)
        ye_scale = max(float(np.ptp(y_e)), 1e-6)
        weak_reg_d = 1e-3 if (use_ard_d and n_e < 3 * d) else 0.0

        # Empirical OLS regression slope seed rho_ols = Cov(y_lf_at_hf, y_hf) / Var(y_lf_at_hf)
        yc_centered = y_lf_at_hf - float(np.mean(y_lf_at_hf))
        ye_centered = y_e - float(np.mean(y_e))
        denom_ols = float(yc_centered @ yc_centered)
        rho_ols = float(np.clip((yc_centered @ ye_centered) / denom_ols, rho_lo, rho_hi)) if denom_ols > 1e-12 else 1.0

        def _stage_b_stats(
            theta_b: np.ndarray,
        ) -> Optional[Tuple[float, float, float, float, np.ndarray, float]]:
            rho_val = float(theta_b[0])
            log_ell_d = np.asarray(theta_b[1 : 1 + n_ell_d], dtype=float)
            ell_d = np.broadcast_to(np.exp(log_ell_d), (d,)).copy()
            nug_d = float(np.exp(theta_b[1 + n_ell_d]))

            d_vec = y_e - rho_val * y_lf_at_hf
            R_d = matern52_correlation(U_e, U_e, ell_d) + nug_d * np.eye(n_e)
            try:
                L_d, low_d = linalg.cho_factor(R_d, lower=True, check_finite=False)
            except linalg.LinAlgError:
                return None

            Rd_inv_d = linalg.cho_solve((L_d, low_d), d_vec, check_finite=False)
            Rd_inv_1 = linalg.cho_solve((L_d, low_d), ones_e, check_finite=False)
            den_e = max(float(ones_e @ Rd_inv_1), 1e-15)
            mu_d_hat = float(ones_e @ Rd_inv_d) / den_e
            res_d = d_vec - mu_d_hat
            Rd_inv_res = Rd_inv_d - mu_d_hat * Rd_inv_1
            quad_d = max(float(res_d @ Rd_inv_res), 1e-16 * (ye_scale ** 2))
            sig2_d_hat = quad_d / float(n_e)
            log_det_half_d = float(np.sum(np.log(np.maximum(np.diag(L_d), 1e-18))))
            nll_d = 0.5 * float(n_e) * math.log(max(sig2_d_hat, 1e-30)) + log_det_half_d
            if weak_reg_d > 0.0:
                nll_d += weak_reg_d * float(np.sum(log_ell_d ** 2))
            return nll_d, rho_val, mu_d_hat, sig2_d_hat, ell_d, nug_d

        def _obj_b(theta_b: np.ndarray) -> float:
            st = _stage_b_stats(theta_b)
            return float(st[0]) if st is not None else 1.0e12

        rng = np.random.default_rng(self.seed + 101)
        mid_nug = 0.5 * (lo_n + hi_n)
        starts_b: List[np.ndarray] = []
        rho_seeds = sorted({float(np.clip(r, rho_lo, rho_hi)) for r in (rho_ols, 1.0, 0.5, 1.5, 2.0)})
        for r_s in rho_seeds:
            for l_s in (0.30, 1.20, 4.00):
                starts_b.append(
                    np.concatenate([[r_s], np.full(n_ell_d, np.clip(math.log(l_s), lo_l, hi_l)), [mid_nug]])
                )
        while len(starts_b) < max(self.n_restarts, 8):
            r_r = float(rng.uniform(max(rho_lo, -1.0), min(rho_hi, 3.5)))
            l_r = rng.uniform(lo_l + 0.1 * (hi_l - lo_l), hi_l - 0.05 * (hi_l - lo_l), size=n_ell_d)
            n_r = rng.uniform(lo_n, hi_n, size=1)
            starts_b.append(np.concatenate([[r_r], l_r, n_r]))

        best_b_theta = starts_b[0]
        best_b_val = _obj_b(best_b_theta)
        for s0 in starts_b:
            res_b = optimize.minimize(_obj_b, s0, method="L-BFGS-B", bounds=bounds_b, options={"maxiter": 140, "ftol": 1e-10})
            if np.isfinite(res_b.fun) and float(res_b.fun) < best_b_val:
                best_b_val = float(res_b.fun)
                best_b_theta = np.asarray(res_b.x, dtype=float)

        st_b = _stage_b_stats(best_b_theta)
        if st_b is not None:
            _, self.rho, self.mu_d, self.sigma2_d, self.lengthscales_d, self.nugget_d = st_b
        else:
            self.rho = float(rho_ols)
            self.lengthscales_d = np.ones(d, dtype=float)
            self.nugget_d = float(math.exp(mid_nug))
            d_fallback = y_e - self.rho * y_lf_at_hf
            self.mu_d = float(np.mean(d_fallback))
            self.sigma2_d = max(float(np.var(d_fallback)), 1e-12)

        # --- Stage C: Assemble Full Block Co-Kriging Covariance Matrix C ---
        sig2_c = max(self.sigma2_lf, 1e-16)
        sig2_d = max(self.sigma2_d, 1e-16)
        R_cc = matern52_correlation(U_c, U_c, self.lengthscales_lf) + self.nugget_lf * np.eye(n_c)
        R_ce = matern52_correlation(U_c, U_e, self.lengthscales_lf)
        R_ee_lf = matern52_correlation(U_e, U_e, self.lengthscales_lf)
        R_ee_d = matern52_correlation(U_e, U_e, self.lengthscales_d) + self.nugget_d * np.eye(n_e)

        C11 = sig2_c * R_cc
        C12 = self.rho * sig2_c * R_ce
        C22 = (self.rho ** 2) * sig2_c * R_ee_lf + sig2_d * R_ee_d
        C_full = np.block([[C11, C12], [C12.T, C22]])

        L_C, low_C, jit_c = _robust_cholesky(C_full, base_jitter=0.0)
        if jit_c > 0.0:
            C_full = C_full + jit_c * np.eye(n_c + n_e)
        self.C_matrix = C_full
        self.jitter_c_ = float(jit_c)
        self._L_C = L_C
        self._low_C = low_C

        # Exact Kennedy-O'Hagan two-level GLS design matrix: E[y_c] = mu_lf, E[y_e] = rho * mu_lf + mu_d
        F_mat = np.zeros((n_c + n_e, 2), dtype=float)
        F_mat[:n_c, 0] = 1.0
        F_mat[n_c:, 0] = self.rho
        F_mat[n_c:, 1] = 1.0
        y_comb = np.concatenate([y_c, y_e])

        Cinv_F = linalg.cho_solve((L_C, low_C), F_mat, check_finite=False)
        Ft_Cinv_F = F_mat.T @ Cinv_F
        L_F, low_F, _ = _robust_cholesky(Ft_Cinv_F, base_jitter=1e-14)
        Ft_Cinv_F_inv = linalg.cho_solve((L_F, low_F), np.eye(2), check_finite=False)
        beta_gls = Ft_Cinv_F_inv @ (Cinv_F.T @ y_comb)
        res_comb = y_comb - (F_mat @ beta_gls)
        alpha_C = linalg.cho_solve((L_C, low_C), res_comb, check_finite=False)

        self._F_mat = F_mat
        self._Cinv_F = Cinv_F
        self._Ft_Cinv_F_inv = Ft_Cinv_F_inv
        self._beta_gls = beta_gls
        self._alpha_C = alpha_C
        return self

    def _query(self, x: np.ndarray) -> np.ndarray:
        coords = self._to_2d(x)
        if coords.ndim != 2 or coords.shape[1] != len(self.lb_) or not np.isfinite(coords).all():
            raise ValueError("Expected finite queries matching the fitted design dimensions.")
        normalized = self._normalize(coords)
        if np.any(normalized < -1e-10) or np.any(normalized > 1 + 1e-10):
            raise ValueError("Query outside co-kriging design bounds.")
        return normalized

    def predict_lf(self, X_query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate Stage-A Low-Fidelity GP posterior ``(mean_lf, std_lf)`` at ``X_query``."""
        if self.X_lf_norm is None or self._lf_gp is None:
            raise RuntimeError("CoKrigingSurrogate must be fitted before calling predict_lf().")
        Uq = self._query(X_query)
        gp = self._lf_gp
        r_mat = matern52_correlation(self.X_lf_norm, Uq, self.lengthscales_lf)
        mean_lf = self.mu_lf + (r_mat.T @ gp["alpha"])
        v = linalg.solve_triangular(gp["L"], r_mat, lower=gp["lower"], check_finite=False)
        r_Rinv_r = np.sum(v * v, axis=0)
        Rinv_1 = linalg.cho_solve((gp["L"], gp["lower"]), np.ones(len(self.X_lf_norm)), check_finite=False)
        u_uk = (r_mat.T @ Rinv_1) - 1.0
        var_lf = np.maximum(
            self.sigma2_lf * (1.0 - r_Rinv_r + (u_uk ** 2) / max(gp["ones_Rinv_ones"], 1e-15)),
            0.0,
        )
        return mean_lf, np.sqrt(var_lf)

    def predict(self, X_query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized Stage-C Co-Kriging High-Fidelity posterior ``(mean_hf, std_hf)`` at ``X_query``."""
        if (
            self.X_lf_norm is None
            or self.X_hf_norm is None
            or self._L_C is None
            or self._alpha_C is None
            or self._beta_gls is None
            or self._Cinv_F is None
            or self._Ft_Cinv_F_inv is None
        ):
            raise RuntimeError("CoKrigingSurrogate must be fitted before calling predict().")

        Uq = self._query(X_query)
        sig2_c = max(self.sigma2_lf, 1e-16)
        sig2_d = max(self.sigma2_d, 1e-16)

        R_cq = matern52_correlation(self.X_lf_norm, Uq, self.lengthscales_lf)  # (N_lf, M)
        R_eq_lf = matern52_correlation(self.X_hf_norm, Uq, self.lengthscales_lf)  # (N_hf, M)
        R_eq_d = matern52_correlation(self.X_hf_norm, Uq, self.lengthscales_d)  # (N_hf, M)

        c_top = self.rho * sig2_c * R_cq
        c_bot = (self.rho ** 2) * sig2_c * R_eq_lf + sig2_d * R_eq_d
        c_mat = np.vstack([c_top, c_bot])  # (N_lf + N_hf, M)

        f_star = np.array([self.rho, 1.0], dtype=float)
        prior_mean_hf = float(f_star @ self._beta_gls)
        mean_hf = prior_mean_hf + (c_mat.T @ self._alpha_C)

        # Posterior variance: c_** - c^T C^-1 c + u^T (F^T C^-1 F)^-1 u
        c_star_star = (self.rho ** 2) * sig2_c + sig2_d
        v = linalg.solve_triangular(self._L_C, c_mat, lower=self._low_C, check_finite=False)
        quad_red = np.sum(v * v, axis=0)
        u_mat = (self._Cinv_F.T @ c_mat) - f_star[:, None]  # (2, M)
        uk_inflate = np.einsum("km,kl,lm->m", u_mat, self._Ft_Cinv_F_inv, u_mat)
        var_hf = np.maximum(c_star_star - quad_red + uk_inflate, 0.0)
        return mean_hf, np.sqrt(var_hf)

    def loocv_r2(self) -> float:
        """Exact analytical Leave-One-HF-Out Cross-Validation ``R^2`` score (Dubrule saddle-point identity)
        predicting each ``y_hf[k]`` from all ``N_lf`` low-fidelity samples and the remaining ``N_hf - 1`` HF samples.
        """
        if (
            self.y_hf is None
            or self.X_lf_norm is None
            or self._L_C is None
            or self._Cinv_F is None
            or self._Ft_Cinv_F_inv is None
            or self._alpha_C is None
        ):
            raise RuntimeError("CoKrigingSurrogate must be fitted before calling loocv_r2().")

        n_c = len(self.X_lf_norm)
        n_e = len(self.y_hf)
        if n_e < 2:
            return 0.0

        ss_tot = float(np.sum((self.y_hf - float(np.mean(self.y_hf))) ** 2))
        if ss_tot < 1e-14:
            return 1.0

        # Precision sub-block on HF indices: P = C^-1 - C^-1 F (F^T C^-1 F)^-1 F^T C^-1
        n_tot = n_c + n_e
        E_hf = np.zeros((n_tot, n_e), dtype=float)
        E_hf[n_c:, :] = np.eye(n_e)
        Cinv_E = linalg.cho_solve((self._L_C, self._low_C), E_hf, check_finite=False)
        diag_Cinv_hf = np.diag(Cinv_E[n_c:, :])
        CF_hf = self._Cinv_F[n_c:, :]  # (n_e, 2)
        diag_proj_hf = np.einsum("ki,ij,kj->k", CF_hf, self._Ft_Cinv_F_inv, CF_hf)

        p_diag_hf = diag_Cinv_hf - diag_proj_hf
        # Fallback to ordinary C^-1 diagonal if n_e == 2 makes Universal Kriging projection nearly singular on an endpoint
        safe_p_diag = np.where(p_diag_hf > 1e-12 * np.maximum(diag_Cinv_hf, 1.0), p_diag_hf, np.maximum(diag_Cinv_hf, 1e-12))
        alpha_hf = self._alpha_C[n_c:]
        loo_errors = alpha_hf / safe_p_diag
        ss_res = float(np.sum(loo_errors ** 2))
        return float(1.0 - ss_res / ss_tot)

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "mu_lf": round(float(self.mu_lf), 6),
            "sigma2_lf": float(self.sigma2_lf),
            "lengthscales_lf": [round(float(x), 6) for x in self.lengthscales_lf],
            "nugget_lf": float(self.nugget_lf),
            "rho": round(float(self.rho), 6),
            "mu_d": round(float(self.mu_d), 6),
            "sigma2_d": float(self.sigma2_d),
            "lengthscales_d": [round(float(x), 6) for x in self.lengthscales_d],
            "nugget_d": float(self.nugget_d),
            "loocv_r2": round(float(self.loocv_r2()), 5) if self.y_hf is not None and np.ptp(self.y_hf) > 1e-7 else None,
            "n_lf": int(len(self.y_lf)) if self.y_lf is not None else 0,
            "n_hf": int(len(self.y_hf)) if self.y_hf is not None else 0,
        }


def expected_improvement(
    mean: np.ndarray,
    std: np.ndarray,
    y_best: float,
    *,
    xi: float = 0.0,
) -> np.ndarray:
    """Analytical Expected Improvement ``EI(x) = E[max(y_best - xi - Y(x), 0)]`` for minimization."""
    mu = np.asarray(mean, dtype=float)
    sig = np.maximum(np.asarray(std, dtype=float), 0.0)
    imp = (float(y_best) - float(xi)) - mu
    ei = np.zeros_like(mu, dtype=float)
    active = sig > 1e-12
    if np.any(active):
        z = imp[active] / sig[active]
        ei[active] = imp[active] * norm.cdf(z) + sig[active] * norm.pdf(z)
    if np.any(~active):
        ei[~active] = np.maximum(imp[~active], 0.0)
    return np.maximum(ei, 0.0)


def expected_constrained_improvement(
    mean_obj: np.ndarray,
    std_obj: np.ndarray,
    y_best: float,
    constraints: Sequence[Tuple[np.ndarray, np.ndarray, float]],
    *,
    xi: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Bayesian Expected Constrained Improvement (Schonlau, Welch & Jones 1998; Forrester et al. 2007):

    .. math::
        \\mathrm{ECI}(x) = \\mathrm{EI}_{\\mathrm{HF}}(x) \\prod_{m=1}^{M} \\Phi\\!\\left(\\frac{g_{m,\\max} - \\mu_{g,m}(x)}{\\sigma_{g,m}(x)}\\right)

    Parameters
    ----------
    constraints:
        Sequence of ``(mean_g, std_g, upper_limit)`` tuples for each inequality constraint ``g_m(x) <= upper_limit``.

    Returns
    -------
    ``(eci, ei_hf, prob_feasible)`` arrays of identical shape to ``mean_obj``.
    """
    ei_hf = expected_improvement(mean_obj, std_obj, y_best, xi=xi)
    prob_feas = np.ones_like(ei_hf, dtype=float)
    for g_mean, g_std, g_lim in constraints:
        gm = np.asarray(g_mean, dtype=float)
        gs = np.maximum(np.asarray(g_std, dtype=float), 0.0)
        lim = float(g_lim)
        pf_m = np.where(
            gs > 1e-10,
            norm.cdf((lim - gm) / np.maximum(gs, 1e-10)),
            np.where(gm <= lim, 1.0, 0.0),
        )
        prob_feas = prob_feas * np.clip(pf_m, 0.0, 1.0)
    eci = np.maximum(ei_hf * prob_feas, 0.0)
    return eci, ei_hf, prob_feas


# ============================================================================
# 2. Viscous 3D RANS High-Fidelity Propeller Evaluator
# ============================================================================


def extract_fspline_parameters(
    geom: BladeGeometry,
    rpm: float = 115.0,
    base_rake_deg: float = 0.0,
) -> FSplineBladeParameters:
    """Extract F-Spline ``FSplineBladeParameters`` from any 3D ``BladeGeometry``."""
    return fspline.analyze_blade_to_fspline(geom, rpm=rpm, base_rake_deg=base_rake_deg)


def _infer_tip_rake_over_D(geom: BladeGeometry, base_rake_deg: float = 0.0) -> float:
    """Recover normalized Kappel/CLT endplate tip-rake ``i_tip / D`` from ``BladeGeometry``."""
    meta_p = (geom.metadata or {}).get("fspline_params")
    if isinstance(meta_p, dict) and meta_p.get("tip_rake_over_D") is not None:
        return float(meta_p["tip_rake_over_D"])
    if not geom.stations:
        return 0.0
    st_tip = geom.stations[-1]
    x_mid_tip = float(st_tip.rake_gen_m + st_tip.r_m * st_tip.skew_rad * math.tan(st_tip.phi_rad))
    x_lin_tip = (st_tip.r_m - geom.r_hub_m) * math.tan(math.radians(float(base_rake_deg)))
    return float(np.clip((x_mid_tip - x_lin_tip) / max(geom.D_m, 1e-6), -0.05, 0.05))


def _apply_pitch_shift_preserving_xmid(geom: BladeGeometry, delta_phi_rad: float) -> BladeGeometry:
    """Shift pitch angle ``phi_rad`` across all stations while holding axial mid-chord ``x_mid(r)`` fixed."""
    g_out = copy.deepcopy(geom)
    if abs(delta_phi_rad) <= 1e-12:
        return g_out
    for st in g_out.stations:
        x_mid = st.rake_gen_m + st.r_m * st.skew_rad * math.tan(st.phi_rad)
        phi_new = float(np.clip(st.phi_rad + delta_phi_rad, math.radians(4.0), math.radians(78.0)))
        st.phi_rad = phi_new
        st.pitch_m = 2.0 * math.pi * st.r_m * math.tan(phi_new)
        st.pitch_over_D = st.pitch_m / max(g_out.D_m, 1e-12)
        st.rake_gen_m = x_mid - st.r_m * st.skew_rad * math.tan(phi_new)
    return g_out


def _solve_trimmed_bem3d_geom(
    geom: BladeGeometry,
    cond: OperatingCondition,
    wake: WakeField3D,
    *,
    n_rad: int = 8,
    n_chord_half: int = 10,
    pressure_kutta_iters: int = 1,
    roughness_kp_m: float = 30.0e-6,
    tol_rel: float = 0.008,
    max_iters: int = 4,
) -> Tuple[BladeGeometry, bem3d.SteadyBEMSolution, float]:
    """Solve 3D Internal-Dirichlet Morino Surface-Panel BEM with bracketed Regula-Falsi pitch trim ``T == T_req``."""
    rpm = float(cond.shaft_rpm or 120.0)
    n_rps = max(rpm / 60.0, 1e-4)
    D = float(geom.D_m)
    t_req = float(cond.thrust_req_N)
    kt_target = t_req / max(float(cond.rho) * (n_rps ** 2) * (D ** 4), 1e-12)

    def _eval(dphi: float) -> Tuple[BladeGeometry, bem3d.SteadyBEMSolution, float]:
        g_t = _apply_pitch_shift_preserving_xmid(geom, dphi)
        s_t = bem3d.solve_steady_bem3d(
            g_t,
            cond,
            wake=wake,
            n_rad=n_rad,
            n_chord_half=n_chord_half,
            include_hub=True,
            pressure_kutta_iters=pressure_kutta_iters,
            roughness_kp_m=roughness_kp_m,
        )
        return g_t, s_t, float(s_t.KT - kt_target)

    g_best, s_best, f0 = _eval(0.0)
    if t_req <= 0.0:
        return g_best, s_best, 0.0

    best_err = abs(f0) / max(kt_target, 1e-9)
    x_cur, f_cur = 0.0, f0
    lo_pt = (x_cur, f_cur) if f_cur < 0.0 else None
    hi_pt = (x_cur, f_cur) if f_cur > 0.0 else None
    x_prev, f_prev = x_cur, f_cur

    for it in range(max_iters):
        if best_err <= tol_rel:
            break
        if lo_pt is not None and hi_pt is not None:
            x_lo, f_lo = lo_pt
            x_hi, f_hi = hi_pt
            w_rf = -f_lo / max(f_hi - f_lo, 1e-12)
            x_next = 0.72 * (x_lo + w_rf * (x_hi - x_lo)) + 0.28 * 0.5 * (x_lo + x_hi)
        elif it == 0:
            slope0 = 1.65 + 0.22 * float(geom.Z) * float(geom.expanded_area_ratio)
            x_next = float(np.clip(-f_cur / slope0, math.radians(-5.0), math.radians(+5.0)))
        else:
            dx = x_cur - x_prev
            raw_s = (f_cur - f_prev) / dx if abs(dx) > 1e-6 else 2.2
            slope = float(np.clip(raw_s, 0.75, 5.5)) if raw_s > 0.3 else 2.2
            x_next = float(
                np.clip(
                    x_cur + np.clip(-f_cur / slope, math.radians(-4.0), math.radians(+4.0)),
                    math.radians(-12.0),
                    math.radians(+12.0),
                )
            )
        x_prev, f_prev = x_cur, f_cur
        g_try, s_try, f_try = _eval(x_next)
        x_cur, f_cur = x_next, f_try
        if f_cur < 0.0:
            if lo_pt is None or x_cur > lo_pt[0]:
                lo_pt = (x_cur, f_cur)
        else:
            if hi_pt is None or x_cur < hi_pt[0]:
                hi_pt = (x_cur, f_cur)
        err = abs(f_cur) / max(kt_target, 1e-9)
        if err < best_err:
            best_err = err
            g_best, s_best = g_try, s_try

    return g_best, s_best, float(best_err)


def _effective_behind_eta_r(cond: OperatingCondition, wake: Optional[WakeField3D]) -> float:
    """Return ``1.0`` when rotor torque is already evaluated inside a spatially non-uniform 3D behind-hull wake
    ``(w_a(r, theta), w_t(r, theta))`` (avoiding double-counting empirical ``cond.eta_R``), or ``cond.eta_R``
    when evaluating uniform open-water inflow.
    """
    if wake is not None and hasattr(wake, "w_a"):
        wa = np.asarray(wake.w_a, dtype=float)
        wt = np.asarray(getattr(wake, "w_t", 0.0), dtype=float)
        if (wa.size > 1 and float(np.ptp(wa)) > 1.0e-6) or (wt.size > 0 and float(np.max(np.abs(wt))) > 1.0e-6):
            return 1.0
    return max(float(cond.eta_R), 1.0e-6)


def _evaluate_rans_calibrated_viscous_physics(
    geom: BladeGeometry,
    cond: OperatingCondition,
    wake: WakeField3D,
    *,
    bem_res: Optional[Dict[str, Any]] = None,
    roughness_kp_m: float = 30.0e-6,
    max_pulse_limit_kPa: float = 2.5,
) -> Dict[str, Any]:
    """Offline BEM estimate with empirical viscous corrections and pitch re-trim."""
    rpm = float(cond.shaft_rpm or 120.0)
    cond_run = copy.deepcopy(cond)
    cond_run.shaft_rpm = rpm
    n_rps = max(rpm / 60.0, 1e-4)
    omega = 2.0 * math.pi * n_rps
    D = float(geom.D_m)
    R = 0.5 * D
    Z = int(geom.Z)
    rho = float(cond_run.rho)
    nu = max(float(cond_run.nu), 1e-9)
    vs = float(cond_run.ship_speed_ms)
    t_req = float(cond_run.thrust_req_N)
    denom_t = max(rho * (n_rps ** 2) * (D ** 4), 1e-12)
    denom_q = max(rho * (n_rps ** 2) * (D ** 5), 1e-12)
    kt_target = t_req / denom_t

    # Reuse provided SteadyBEMSolution if already solved on this geometry, else run 3D Morino BEM with thrust trim
    bem_sol: Optional[bem3d.SteadyBEMSolution] = None
    g_bem = copy.deepcopy(geom)
    if isinstance(bem_res, dict) and isinstance(bem_res.get("bem_solution"), bem3d.SteadyBEMSolution):
        cand_sol: bem3d.SteadyBEMSolution = bem_res["bem_solution"]
        if t_req <= 0.0 or abs(cand_sol.KT - kt_target) / max(kt_target, 1e-9) <= 0.02:
            bem_sol = cand_sol
    if bem_sol is None:
        g_bem, bem_sol, _ = _solve_trimmed_bem3d_geom(
            geom,
            cond_run,
            wake,
            n_rad=9,
            n_chord_half=11,
            pressure_kutta_iters=2,
            roughness_kp_m=roughness_kp_m,
            tol_rel=0.006,
            max_iters=4,
        )

    arr = g_bem.station_arrays()
    xr = arr["r_over_R"]
    r_m = arr["r_m"]
    c_m = arr["chord_m"]
    toc = arr["t_over_c"]
    foc = arr["f_over_c"]
    phi_r = arr["phi_rad"]

    wa_b, wt_b, _ = wake.circumferential_mean()
    wa_st = np.interp(xr, wake.r_over_R, wa_b)
    wt_st = np.interp(xr, wake.r_over_R, wt_b)
    ua = np.maximum(vs * (1.0 - wa_st), 0.06 * vs)
    ut = np.maximum(omega * r_m - vs * wt_st, 0.06 * omega * R)
    vr = np.hypot(ua, ut)
    beta_in = np.arctan2(ua, ut)
    re_c = np.maximum(vr * c_m / nu, 5.0e4)

    cl_bem = np.interp(xr, bem_sol.r_over_R, bem_sol.cl_radial)
    tip_rk_d = _infer_tip_rake_over_D(g_bem)
    trk_abs = abs(tip_rk_d)
    meta_p = (g_bem.metadata or {}).get("fspline_params") or {}
    rooftop_a = float(meta_p.get("rooftop_a", 0.80))

    # 1. Empirical rough-wall skin friction and 3D form factor
    ks_m = max(2.5 * float(roughness_kp_m), 1.0e-6)
    cf_smooth = np.maximum(0.455 / ((np.log10(re_c)) ** 2.58) - 1700.0 / re_c, 0.0018)
    cf_rough = (1.89 + 1.62 * np.log10(np.maximum(c_m / ks_m, 80.0))) ** (-2.5)
    cf_rans = (cf_smooth ** 3 + (0.90 * cf_rough) ** 3) ** (1.0 / 3.0)
    # BEM baseline already includes thin-plate ITTC skin friction; compute incremental 3D RANS rough/form delta!
    cf_bem_ref = 0.075 / ((np.log10(re_c) - 2.0) ** 2) * (1.0 + 1.5 * toc)
    form_3d = 1.0 + 2.15 * toc + 65.0 * (toc ** 4) + 4.8 * (foc ** 2)
    delta_cd_rough_form = np.maximum(2.0 * (cf_rans * form_3d - cf_bem_ref), 0.00035)

    # 2. Empirical decambering and radial skew-crossflow separation
    sk_tip_abs = abs(float(g_bem.skew_tip_deg))
    outer_w = np.clip((xr - 0.62) / 0.38, 0.0, 1.0)
    skew_crossflow = (max(sk_tip_abs - 27.0, 0.0) / 18.0) ** 1.6 * outer_w
    camber_excess = np.maximum(foc - 0.034, 0.0) / 0.024
    loading_excess = np.maximum(np.abs(cl_bem) - 0.48, 0.0) / 0.35

    # Fractional circulation / KT decambering loss in 3D viscous RANS before viscous pitch re-trim (~1.8% - 4.8%)
    decamb_strip = (
        0.016 * ((5.0e6 / np.maximum(re_c, 2.0e5)) ** 0.14)
        + 0.022 * (camber_excess ** 1.5)
        + 0.018 * skew_crossflow
        + 0.015 * (loading_excess ** 1.6)
    )
    weights_span = r_m * c_m * vr
    decamb_mean = float(np.clip(np.trapezoid(decamb_strip * weights_span, r_m) / max(np.trapezoid(weights_span, r_m), 1e-9), 0.008, 0.085))
    delta_kt_decamb = -decamb_mean * float(bem_sol.KT)

    # Stratford turbulent trailing-edge & crossflow separation profile drag
    cd_sep_3d = (
        0.0014 * (camber_excess ** 2)
        + 0.0022 * (loading_excess ** 2)
        + 0.0020 * skew_crossflow
        + 0.0008 * ((np.gradient(phi_r, np.maximum(xr, 1e-4)) * 0.15) ** 2)
    )

    # 3. Kappel / endplate tip-rake 3D vortex-core suppression vs excessive tip-rake corner/wetted drag
    # Optimal Kappel pressure-side endplate ~ +0.012..+0.018 D reduces tip-vortex core kinetic energy loss in RANS;
    # excessive |i_tip/D| > 0.022 induces blend-corner separation and wetted-area drag.
    kappel_sign_bonus = 1.0 if tip_rk_d >= 0.0 else 0.72
    vortex_relief_frac = (
        -1.35 * kappel_sign_bonus * min(trk_abs, 0.018)
        + 26.0 * (max(trk_abs - 0.019, 0.0) ** 2)
    )
    wetted_kappel_cd = 0.0011 * (trk_abs / 0.015) ** 1.4

    # Integrate incremental viscous RANS strip drag forces & moments
    cd_visc_inc = delta_cd_rough_form + cd_sep_3d + wetted_kappel_cd
    q_dyn = 0.5 * rho * (vr ** 2) * c_m
    sb, cb = np.sin(beta_in), np.cos(beta_in)
    dT_visc_drag = -float(Z) * q_dyn * cd_visc_inc * sb
    dQ_visc_drag = +float(Z) * r_m * q_dyn * cd_visc_inc * cb
    delta_kt_drag = float(np.trapezoid(dT_visc_drag, r_m)) / denom_t
    delta_kq_drag = float(np.trapezoid(dQ_visc_drag, r_m)) / denom_q
    delta_kq_kappel = float(bem_sol.KQ) * vortex_relief_frac

    # 4. Empirical adjustment to quasi-steady cavitation and pulse estimates
    ac_rep = optimizer._quasi_steady_wake_acoustics(
        g_bem,
        cond_run,
        wake,
        cl_mean=cl_bem,
        d_alpha_mean=0.018 * (camber_excess - 0.15),
        rooftop_a=rooftop_a,
        max_pulse_limit_kPa=max_pulse_limit_kPa,
        tip_rake_over_D=tip_rk_d,
    )
    # Schnerr-Sauer bubble-growth amplification in viscous low-pressure separation/vortex cores
    n0_bubbles = 1.0e11
    r_nuc = 1.0e-5
    alpha_nuc = (4.0 / 3.0) * math.pi * (r_nuc ** 3) * n0_bubbles
    schnerr_visc_factor = 1.0 + 0.12 * math.log10(max(1.0 + 1e4 * alpha_nuc, 1.0)) + 0.14 * max(0.0, 0.58 - float(g_bem.expanded_area_ratio)) / 0.10
    kappel_cav_relief = 1.0 - 5.5 * min(trk_abs, 0.020)
    back_cav_hf = float(ac_rep["qs_back_cavitation_max_pct"]) * schnerr_visc_factor * kappel_cav_relief
    back_cav_hf = float(np.clip(back_cav_hf, 0.0, 65.0))

    # Cavitating thrust breakdown when sheet cavity exceeds ~3.2% of blade area (Schnerr-Sauer vapor blanket)
    cav_excess_pct = max(back_cav_hf - 3.2, 0.0)
    cav_breakdown_frac = float(np.clip(0.0022 * (cav_excess_pct ** 1.45), 0.0, 0.18))
    delta_kt_cav = -cav_breakdown_frac * float(bem_sol.KT)

    # Raw untrimmed viscous RANS KT and KQ at BEM pitch
    kt_untrimmed = float(bem_sol.KT) + delta_kt_decamb + delta_kt_drag + delta_kt_cav
    # At fixed pitch, decambering reduces circulation torque slightly (~0.72 * decamb_mean), while drag adds torque
    kq_untrimmed = (
        float(bem_sol.KQ) * (1.0 - 0.72 * decamb_mean - 0.45 * cav_breakdown_frac)
        + delta_kq_drag
        + delta_kq_kappel
    )

    # A bounded change in pitch may leave a thrust mismatch. Keep that residual.
    if t_req > 0.0:
        dkt_dpd = 0.44
        trim_step = cfd_openwater.compute_viscous_pitch_trim_deg(
            KT_cfd=kt_untrimmed,
            KT_target=kt_target,
            J_design=float(bem_sol.J),
            P_D_07=float(g_bem.pitch_07_over_D),
            max_step_deg=4.0,
            dKT_dPD_approx=dkt_dpd,
        )
        visc_trim_deg = float(trim_step["delta_phi_deg"])
        g_visc_trimmed = cfd_openwater.apply_viscous_pitch_trim_to_geometry(g_bem, visc_trim_deg)
        # Re-trimming pitch by +dKT increases KQ along the viscous dKQ/dKT polar slope (~ (P/D)_eff / (2*pi*eta_visc))
        tan_phi07 = float(g_visc_trimmed.pitch_07_over_D) / (0.70 * math.pi)
        dkq_dkt_visc = 0.70 * 0.5 * tan_phi07 * (1.06 + 0.35 * cav_breakdown_frac + 0.18 * float(np.mean(camber_excess)))
        applied_dkt = dkt_dpd * (float(g_visc_trimmed.pitch_07_over_D) - float(g_bem.pitch_07_over_D))
        kt_hf = kt_untrimmed + applied_dkt
        kq_hf = kq_untrimmed + applied_dkt * dkq_dkt_visc
    else:
        visc_trim_deg = 0.0
        g_visc_trimmed = g_bem
        kt_hf = max(kt_untrimmed, 1e-5)
        kq_hf = max(kq_untrimmed, 1e-5)

    # Approximate pulse change due to pitch re-trim and cavitation
    dp_1bpf_base = float(ac_rep["Delta_p_1BPF_kPa"])
    dp_1bpf_hf = dp_1bpf_base * (
        1.0
        + 0.035 * max(visc_trim_deg, 0.0)
        + 0.025 * cav_excess_pct
        - 2.8 * min(trk_abs, 0.018)
    )
    dp_1bpf_hf = max(float(dp_1bpf_hf), 0.05)

    T_hf = kt_hf * denom_t
    Q_hf = kq_hf * denom_q
    va_disk = vs * (1.0 - wake.volumetric_mean_wa())
    J_hf = va_disk / max(n_rps * D, 1e-12)
    eta_0_hf = (J_hf / (2.0 * math.pi)) * kt_hf / max(kq_hf, 1e-12)
    eta_h = (1.0 - float(cond_run.thrust_deduction)) / max(1.0 - wake.volumetric_mean_wa(), 1e-6)
    eta_r_eff = _effective_behind_eta_r(cond_run, wake)
    eta_d_hf = eta_0_hf * eta_h * eta_r_eff
    p_d_hf_kw = (Q_hf * omega) / (1000.0 * eta_r_eff)
    kt_rel_err = abs(kt_hf - kt_target) / max(kt_target, 1e-9) if t_req > 0.0 else 0.0

    ir07 = int(np.argmin(np.abs(xr - 0.70)))
    return {
        "hf_mode": "rans_calibrated_viscous",
        "solver": "Viscous BEM estimate with empirical corrections",
        "Z": Z,
        "D_m": D,
        "rpm": rpm,
        "AE_A0": float(g_visc_trimmed.expanded_area_ratio),
        "P_D_07R": float(g_visc_trimmed.pitch_07_over_D),
        "skew_tip_deg": float(g_visc_trimmed.skew_tip_deg),
        "tip_rake_over_D": float(tip_rk_d),
        "J": float(J_hf),
        "T_N": float(T_hf),
        "Q_Nm": float(Q_hf),
        "KT": float(kt_hf),
        "KQ": float(kq_hf),
        "10KQ": float(10.0 * kq_hf),
        "eta_0": float(eta_0_hf),
        "eta_D": float(eta_d_hf),
        "P_D_kW": float(p_d_hf_kw),
        "P_D_hf_kW": float(p_d_hf_kw),
        "dp_1BPF_kPa": float(dp_1bpf_hf),
        "dp_1BPF_hf_kPa": float(dp_1bpf_hf),
        "back_cavitation_pct": float(back_cav_hf),
        "back_cav_hf_pct": float(back_cav_hf),
        "kt_rel_err": float(kt_rel_err),
        "viscous_breakdown": {
            "Re_07R": float(re_c[ir07]),
            "cf_rough_07R": float(cf_rans[ir07]),
            "Delta_KQ10_skin_roughness": float(
                10.0 * np.trapezoid(float(Z) * r_m * q_dyn * delta_cd_rough_form * cb, r_m) / denom_q
            ),
            "Delta_KT_te_decambering": float(delta_kt_decamb),
            "Delta_KQ10_separation": float(
                10.0 * np.trapezoid(float(Z) * r_m * q_dyn * cd_sep_3d * cb, r_m) / denom_q
            ),
            "Delta_KQ10_kappel_vortex": float(10.0 * delta_kq_kappel),
            "cavitation_thrust_breakdown_pct": round(100.0 * cav_breakdown_frac, 4),
            "viscous_pitch_trim_deg": round(float(visc_trim_deg), 4),
        },
        "trimmed_geometry": g_visc_trimmed,
    }


def _check_live_report(report, J, denom_t, denom_q, omega):
    """Reject unqualified runs, a changed duty or inconsistent units before training."""
    if report.get("converged") is not True or report.get("calibration_eligible") is not True:
        raise ValueError("Open-water RANS did not qualify for calibration")
    thrust = float(report["T_rans_N"])
    torque = float(report["Q_rans_Nm"])
    if not all(math.isfinite(x) and x > 0 for x in (thrust, torque)):
        raise ValueError("Open-water RANS requires positive thrust and torque.")
    kt, kq = thrust / denom_t, torque / denom_q
    eta = J * kt / (2.0 * math.pi * kq)
    if not 0 < eta <= 1:
        raise ValueError("Open-water efficiency outside its physical range.")
    # cfd_openwater rounds outputs for its machine-readable report.
    for name, expected, tolerance in (
        ("J_design", J, 5.1e-6),
        ("KT_rans", kt, 5.1e-6 + 5.1e-5 / denom_t),
        ("10KQ_rans", 10 * kq, 5.1e-6 + 5.1e-5 / denom_q),
        ("P_D_rans_kW", torque * omega / 1000, 5.1e-6 * (1 + omega / 1000)),
        ("eta_0_rans", eta, 5.1e-5 + eta * (5.1e-5 / thrust + 5.1e-6 / torque)),
    ):
        actual = float(report[name])
        if actual <= 0 or not math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance):
            raise ValueError(f"Inconsistent open-water output {name}.")


def _check_observation(power, pulse, cavitation, kt_error):
    if (not np.isfinite([power, pulse, cavitation, kt_error]).all()
            or power <= 0 or pulse < 0 or not 0 <= cavitation <= 100 or kt_error < 0):
        raise ValueError("Invalid power, pulse, cavitation or thrust residual in a multi-fidelity trial.")


def evaluate_viscous_rans_fidelity(
    geom: BladeGeometry,
    cond: OperatingCondition,
    wake: WakeField3D,
    *,
    bem_res: Optional[Dict[str, Any]] = None,
    hf_mode: str = "rans_calibrated_viscous",
    work_dir: Optional[Path] = None,
    custom_hf_fn: Optional[Callable[[BladeGeometry, OperatingCondition], Dict[str, Any]]] = None,
    live_mf_config: Optional[Dict[str, Any]] = None,
    roughness_kp_m: float = 30e-6,
    max_pulse_limit_kPa: float = 2.5,
) -> Dict[str, Any]:
    """Evaluate a single candidate. Failed live CFD never becomes an offline estimate."""
    if hf_mode not in ("rans_calibrated_viscous", "live_fluent"):
        raise ValueError("Unknown multi-fidelity source.")
    if hf_mode == "live_fluent" and (live_mf_config is None or custom_hf_fn is not None):
        raise ValueError("Live Fluent requires explicit runtime configuration and cannot use a callback.")
    rpm = float(cond.shaft_rpm or 0.0)
    mean_wake = float(wake.volumetric_mean_wa())
    if (not all(math.isfinite(x) and x > 0 for x in
                (rpm, geom.D_m, cond.rho, cond.eta_R, cond.thrust_req_N, cond.ship_speed_ms))
            or not -0.45 <= mean_wake <= 0.92):
        raise ValueError("Invalid operating point for open-water multi-fidelity search.")
    cond_eval = copy.deepcopy(cond)
    cond_eval.shaft_rpm = rpm
    cond_eval.wake_fraction_eff = mean_wake
    n_rps = max(rpm / 60.0, 1e-4)
    omega = 2.0 * math.pi * n_rps
    D = float(geom.D_m)
    rho = float(cond_eval.rho)
    denom_t = max(rho * (n_rps ** 2) * (D ** 4), 1e-12)
    denom_q = max(rho * (n_rps ** 2) * (D ** 5), 1e-12)
    va_disk = float(cond_eval.ship_speed_ms) * (1.0 - wake.volumetric_mean_wa())
    J_ref = va_disk / max(n_rps * D, 1e-12)
    eta_h = (1.0 - float(cond_eval.thrust_deduction)) / max(1.0 - wake.volumetric_mean_wa(), 1e-6)

    # --- Mode 1: External CFD / synthetic analytical callback ---
    if custom_hf_fn is not None:
        sig = inspect.signature(custom_hf_fn)
        pos_params = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if len(pos_params) >= 3 and not has_varargs:
            raw_cb = dict(custom_hf_fn(geom, cond_eval, wake))  # type: ignore[call-arg]
        else:
            raw_cb = dict(custom_hf_fn(geom, cond_eval))

        if any(raw_cb.get(key, True) is not True for key in ("converged", "calibration_eligible")):
            raise ValueError("External trial reported unqualified results.")
        # Extract or derive consistent metrics from callback payload
        if "P_D_kW" in raw_cb:
            p_kw = float(raw_cb["P_D_kW"])
        elif "P_D_hf_kW" in raw_cb:
            p_kw = float(raw_cb["P_D_hf_kW"])
        elif "P_D_rans_kW" in raw_cb:
            p_kw = float(raw_cb["P_D_rans_kW"]) / float(cond_eval.eta_R)
        elif "Q_Nm" in raw_cb:
            p_kw = (float(raw_cb["Q_Nm"]) * omega) / (1000.0 * max(float(cond_eval.eta_R), 1e-6))
        else:
            raise ValueError("custom_hf_fn must return 'P_D_kW' (or 'P_D_hf_kW' / 'Q_Nm').")

        q_nm = float(raw_cb.get("Q_Nm", (p_kw * 1000.0 * float(cond_eval.eta_R)) / max(omega, 1e-9)))
        t_n = float(raw_cb.get("T_N", cond_eval.thrust_req_N))
        kt_val = float(raw_cb.get("KT", t_n / denom_t))
        kq_val = float(raw_cb.get("KQ", q_nm / denom_q))
        eta_0 = float(raw_cb.get("eta_0", (J_ref / (2.0 * math.pi)) * kt_val / max(kq_val, 1e-12)))
        eta_d = float(raw_cb.get("eta_D", eta_0 * eta_h * float(cond_eval.eta_R)))

        if any(k in raw_cb for k in ("dp_1BPF_kPa", "dp_1BPF_hf_kPa", "Delta_p_1BPF_kPa")):
            dp_1bpf = float(
                raw_cb.get("dp_1BPF_kPa")
                if raw_cb.get("dp_1BPF_kPa") is not None
                else (raw_cb.get("dp_1BPF_hf_kPa") if raw_cb.get("dp_1BPF_hf_kPa") is not None else raw_cb["Delta_p_1BPF_kPa"])
            )
        elif bem_res is not None and bem_res.get("dp_1BPF_kPa") is not None:
            dp_1bpf = float(bem_res["dp_1BPF_kPa"])
        else:
            cl_st = np.array([s.cl_design if abs(s.cl_design) > 1e-4 else 0.35 for s in geom.stations], dtype=float)
            ac_fb = optimizer._quasi_steady_wake_acoustics(
                geom, cond_eval, wake, cl_mean=cl_st, d_alpha_mean=np.zeros_like(cl_st),
                tip_rake_over_D=_infer_tip_rake_over_D(geom),
            )
            dp_1bpf = float(ac_fb["Delta_p_1BPF_kPa"])

        if any(k in raw_cb for k in ("back_cavitation_pct", "back_cav_hf_pct", "back_cav_pct")):
            back_cav = float(
                raw_cb.get("back_cavitation_pct")
                if raw_cb.get("back_cavitation_pct") is not None
                else (raw_cb.get("back_cav_hf_pct") if raw_cb.get("back_cav_hf_pct") is not None else raw_cb["back_cav_pct"])
            )
        elif bem_res is not None and bem_res.get("back_cavitation_pct") is not None:
            back_cav = float(bem_res["back_cavitation_pct"])
        else:
            raise ValueError("External trial requires a cavitation estimate.")

        kt_target = float(cond_eval.thrust_req_N) / denom_t
        kt_err = float(raw_cb.get("kt_rel_err", abs(kt_val - kt_target) / max(kt_target, 1e-9) if cond_eval.thrust_req_N > 0 else 0.0))

        _check_observation(p_kw, dp_1bpf, back_cav, kt_err)
        if not any(key in raw_cb for key in ("T_N", "KT", "kt_rel_err")):
            raise ValueError("External trial requires a thrust estimate or residual.")
        kt_err = max(kt_err, abs(kt_val / kt_target - 1.0))
        return {
            **raw_cb,
            "hf_mode": "custom_hf_callback",
            "Z": int(geom.Z),
            "D_m": D,
            "rpm": rpm,
            "AE_A0": float(geom.expanded_area_ratio),
            "P_D_07R": float(geom.pitch_07_over_D),
            "skew_tip_deg": float(geom.skew_tip_deg),
            "tip_rake_over_D": _infer_tip_rake_over_D(geom),
            "J": J_ref,
            "T_N": t_n,
            "Q_Nm": q_nm,
            "KT": kt_val,
            "KQ": kq_val,
            "10KQ": 10.0 * kq_val,
            "eta_0": eta_0,
            "eta_D": eta_d,
            "P_D_kW": p_kw,
            "P_D_hf_kW": p_kw,
            "dp_1BPF_kPa": dp_1bpf,
            "dp_1BPF_hf_kPa": dp_1bpf,
            "back_cavitation_pct": back_cav,
            "back_cav_hf_pct": back_cav,
            "kt_rel_err": kt_err,
            "trimmed_geometry": raw_cb.get("trimmed_geometry", copy.deepcopy(geom)),
        }

    if hf_mode == "live_fluent":
        base_wd = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="hullres_mf_rans_"))
        base_wd.mkdir(parents=True, exist_ok=True)
        eval_dir = Path(tempfile.mkdtemp(prefix="mf_rans_eval_", dir=base_wd))

        try:
            from . import cad

            rotor_ocp, _ = cad.build_propeller_rotor_ocp(geom)
            step_path = cad.write_step_file(rotor_ocp, eval_dir / "propeller_running_solid.step")
            fluent_rep = cfd_openwater.run_openwater_rans_signoff(
                geom,
                cond_eval,
                eval_dir,
                cfg=cfd_openwater.OpenWaterCFDConfig(
                    mode="full_mrf", auto_pitch_trim=False, enable_cavitation=False, multi_j_curve=False,
                    product_version=live_mf_config.get("product_version"),
                    processor_count=int(live_mf_config.get("processor_count") or 4),
                    surface_roughness_kp_m=roughness_kp_m,
                ),
                rotor_step_path=step_path,
                bem_steady=bem_res,
            )
            _check_live_report(fluent_rep, J_ref, denom_t, denom_q, omega)
            source_hash = hashlib.sha256(Path(fluent_rep["report_json"]).read_bytes()).hexdigest()
            geometry_hash = hashlib.sha256(Path(step_path).read_bytes()).hexdigest()
            p_kw_f = float(fluent_rep["P_D_rans_kW"]) / max(float(cond_eval.eta_R), 1e-6)
            kt_f = float(fluent_rep["KT_rans"])
            kq_f = 0.1 * float(fluent_rep["10KQ_rans"])
            eta0_f = float(fluent_rep["eta_0_rans"])
            cl_st = np.array([s.cl_design if abs(s.cl_design) > 1e-4 else 0.35 for s in geom.stations], dtype=float)
            ac_f = optimizer._quasi_steady_wake_acoustics(
                geom, cond_eval, wake, cl_mean=cl_st, d_alpha_mean=np.zeros_like(cl_st),
                tip_rake_over_D=_infer_tip_rake_over_D(geom),
            )
            dp_1bpf_f = float(ac_f["Delta_p_1BPF_kPa"])
            back_cav_f = float(ac_f["qs_back_cavitation_max_pct"])
            _check_observation(p_kw_f, dp_1bpf_f, back_cav_f, 0.0)
            kt_target = float(cond_eval.thrust_req_N) / denom_t
            return {
                "hf_mode": "live_fluent",
                "fluent_report": fluent_rep,
                "report_sha256": source_hash,
                "rotor_step_sha256": geometry_hash,
                "auxiliary_source": "Quasi-steady pulse and cavitation estimates",
                "eval_dir": str(eval_dir),
                "Z": int(geom.Z),
                "D_m": D,
                "rpm": rpm,
                "AE_A0": float(geom.expanded_area_ratio),
                "P_D_07R": float(geom.pitch_07_over_D),
                "skew_tip_deg": float(geom.skew_tip_deg),
                "tip_rake_over_D": _infer_tip_rake_over_D(geom),
                "J": float(fluent_rep["J_design"]),
                "T_N": float(fluent_rep["T_rans_N"]),
                "Q_Nm": float(fluent_rep["Q_rans_Nm"]),
                "KT": kt_f,
                "KQ": kq_f,
                "10KQ": 10.0 * kq_f,
                "eta_0": eta0_f,
                "eta_D": eta0_f * eta_h * float(cond_eval.eta_R),
                "P_D_kW": p_kw_f,
                "P_D_hf_kW": p_kw_f,
                "dp_1BPF_kPa": dp_1bpf_f,
                "dp_1BPF_hf_kPa": dp_1bpf_f,
                "back_cavitation_pct": back_cav_f,
                "back_cav_hf_pct": back_cav_f,
                "kt_rel_err": abs(kt_f - kt_target) / max(kt_target, 1e-9) if cond_eval.thrust_req_N > 0 else 0.0,
                "trimmed_geometry": copy.deepcopy(geom),
            }
        except Exception as exc:
            raise RuntimeError(f"Live Fluent trial failed. Inspect {eval_dir}. {exc}") from exc

    return _evaluate_rans_calibrated_viscous_physics(
        geom, cond_eval, wake, bem_res=bem_res,
        roughness_kp_m=roughness_kp_m, max_pulse_limit_kPa=max_pulse_limit_kPa,
    )


# ============================================================================
# 3. End-to-End Multi-Fidelity Co-Kriging + ECI Propeller Optimizer & Plotting
# ============================================================================


def _evaluate_lf_bem_candidate(
    params: FSplineBladeParameters,
    spec: BladeDesignSpec,
    cond: OperatingCondition,
    wake: WakeField3D,
    *,
    design_id: str,
    preset_geom: Optional[BladeGeometry] = None,
) -> Tuple[BladeGeometry, Dict[str, Any]]:
    """Build scantling-compliant 3D F-Spline blade (or start from ``preset_geom``), trim ``(P/D)_0.7R`` on
    3D Internal-Dirichlet Morino BEM for exact ``T == T_req``, verify DNV+ABS scantlings, and evaluate
    low-fidelity ``(P_D_lf_kW, dp_1BPF_lf_kPa, back_cav_lf_pct)``.
    """
    p_work = copy.deepcopy(params)
    cond_run = copy.deepcopy(cond)
    cond_run.shaft_rpm = float(p_work.rpm)

    if preset_geom is not None:
        base_g = copy.deepcopy(preset_geom)
        _, fast_m = optimizer._fast_surrogate_physics_eval(p_work, spec, cond_run, wake, trim_thrust=True)
    else:
        g_init, fast_m = optimizer._fast_surrogate_physics_eval(p_work, spec, cond_run, wake, trim_thrust=True)
        p_work.pd_07 = float(g_init.pitch_07_over_D)
        base_g = build_fspline_geometry(p_work, spec, cond_run, wake)

    g_bem, s_bem, kt_err = _solve_trimmed_bem3d_geom(
        base_g,
        cond_run,
        wake,
        n_rad=7,
        n_chord_half=8,
        pressure_kutta_iters=1,
        roughness_kp_m=spec.surface_roughness_kp_m,
        tol_rel=0.008,
        max_iters=4,
    )
    p_work.pd_07 = float(g_bem.pitch_07_over_D)
    g_bem.metadata["fspline_params"] = p_work.as_dict()

    eta_r_lf = _effective_behind_eta_r(cond_run, wake)
    p_d_lf_kw = (float(s_bem.Q_Nm) * float(s_bem.omega_rad_s)) / (1000.0 * eta_r_lf)

    # Verify and enforce simultaneous DNV + ABS (+ Ice Class) scantlings at actual BEM shaft power
    sc_rep = strength.evaluate_geometry_scantlings(
        g_bem,
        P_kW=max(p_d_lf_kw, 1.0e-5),
        N_rpm=float(p_work.rpm),
        material=spec.material,
        class_society=spec.class_society,
        ice_class=spec.ice_class,
        include_foundry_allowance=True,
    )
    if not sc_rep["scantlings_passed"] and preset_geom is None:
        p_work.scantling_margin = max(float(p_work.scantling_margin) * 1.06, 1.08)
        g_re = build_fspline_geometry(p_work, spec, cond_run, wake)
        g_bem, s_bem, kt_err = _solve_trimmed_bem3d_geom(
            g_re,
            cond_run,
            wake,
            n_rad=7,
            n_chord_half=8,
            pressure_kutta_iters=1,
            roughness_kp_m=spec.surface_roughness_kp_m,
            tol_rel=0.008,
            max_iters=3,
        )
        p_work.pd_07 = float(g_bem.pitch_07_over_D)
        g_bem.metadata["fspline_params"] = p_work.as_dict()
        p_d_lf_kw = (float(s_bem.Q_Nm) * float(s_bem.omega_rad_s)) / (1000.0 * eta_r_lf)
        sc_rep = strength.evaluate_geometry_scantlings(
            g_bem,
            P_kW=max(p_d_lf_kw, 1.0e-5),
            N_rpm=float(p_work.rpm),
            material=spec.material,
            class_society=spec.class_society,
            ice_class=spec.ice_class,
            include_foundry_allowance=True,
        )

    xr_st = np.array([s.r_over_R for s in g_bem.stations], dtype=float)
    cl_st = np.interp(xr_st, s_bem.r_over_R, s_bem.cl_radial)
    ac_rep = optimizer._quasi_steady_wake_acoustics(
        g_bem,
        cond_run,
        wake,
        cl_mean=cl_st,
        d_alpha_mean=np.zeros_like(xr_st),
        rooftop_a=float(p_work.rooftop_a),
        max_pulse_limit_kPa=spec.max_pressure_pulse_kPa,
        tip_rake_over_D=float(p_work.tip_rake_over_D),
    )
    dp_1bpf_lf = float(ac_rep["Delta_p_1BPF_kPa"])
    back_cav_lf = max(float(fast_m["back_cavitation_pct"]), float(ac_rep["qs_back_cavitation_max_pct"]))
    _check_observation(p_d_lf_kw, dp_1bpf_lf, back_cav_lf, kt_err)

    eta_h = (1.0 - float(cond_run.thrust_deduction)) / max(1.0 - wake.volumetric_mean_wa(), 1e-6)
    eta_d_lf = float(s_bem.eta_0) * eta_h * eta_r_lf
    feasible_lf = bool(
        dp_1bpf_lf <= float(spec.max_pressure_pulse_kPa)
        and back_cav_lf <= float(spec.max_back_cavitation_pct)
        and bool(sc_rep["scantlings_passed"])
        and kt_err <= 0.025
    )

    rec = {
        "design_id": design_id,
        "params": p_work.as_dict(),
        "Z": int(g_bem.Z),
        "D_m": float(g_bem.D_m),
        "rpm": float(p_work.rpm),
        "AE_A0": float(g_bem.expanded_area_ratio),
        "P_D_07R": float(g_bem.pitch_07_over_D),
        "skew_tip_deg": float(g_bem.skew_tip_deg),
        "tip_rake_over_D": float(p_work.tip_rake_over_D),
        "J": float(s_bem.J),
        "KT": float(s_bem.KT),
        "KQ": float(s_bem.KQ),
        "10KQ": float(s_bem.KQ10),
        "eta_0": float(s_bem.eta_0),
        "eta_D": float(eta_d_lf),
        "P_D_kW": float(p_d_lf_kw),
        "P_D_lf_kW": float(p_d_lf_kw),
        "dp_1BPF_kPa": float(dp_1bpf_lf),
        "dp_1BPF_lf_kPa": float(dp_1bpf_lf),
        "back_cavitation_pct": float(back_cav_lf),
        "back_cav_lf_pct": float(back_cav_lf),
        "scantlings_passed": bool(sc_rep["scantlings_passed"]),
        "kt_rel_err": float(kt_err),
        "feasible": feasible_lf,
        "fidelity": "bem3d_morino_lf",
        "bem_solution": s_bem,
    }
    return g_bem, rec


def render_multifidelity_diagnostic_sheet(
    report: Dict[str, Any],
    out_path: Union[str, Path],
) -> Optional[str]:
    """Render the 4-panel Multi-Fidelity Co-Kriging Diagnostic Sheet (``propeller_multifidelity_cokriging.png``):
    1. LF 3D BEM vs HF 3D Viscous RANS Parity & Autoregressive ``rho`` Scaling
    2. Co-Kriging Posterior Mean ``+- 2 sigma`` Convergence & Best Feasible HF Trajectory
    3. Bayesian Expected Constrained Improvement (``ECI``) Active Infill Trajectory
    4. Multi-Fidelity LF BEM vs HF RANS Pareto Front (``P_D [kW]`` vs ``1xBPF Hull Pulse [kPa]``)
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    NAVY = "#1B365D"
    TEAL = "#0F766E"
    BRASS = "#B45309"
    CRIMSON = "#B91C1C"
    SLATE = "#64748B"
    GREEN = "#15803D"

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.0), dpi=160)
    ax_par_fit, ax_conv = axes[0, 0], axes[0, 1]
    ax_eci, ax_pareto = axes[1, 0], axes[1, 1]

    source_label = report.get("fidelity_label") or "Secondary model"
    hf_hist = report.get("hf_history") or []
    lf_hist = report.get("lf_history") or []
    infill_hist = report.get("infill_history") or []
    ck_info = report.get("cokriging_model") or {}
    rho_val = float(ck_info.get("rho", 1.0))
    r2_val = ck_info.get("loocv_r2")

    # Panel 1: LF vs HF Parity & Autoregressive rho Scaling
    if hf_hist:
        x_lf_p = np.array([float(h.get("P_D_lf_paired_kW", h["P_D_kW"])) for h in hf_hist], dtype=float)
        y_hf_p = np.array([float(h["P_D_kW"]) for h in hf_hist], dtype=float)
        n_init = int(report.get("n_hf_init", min(3, len(hf_hist))))
        ax_par_fit.scatter(
            x_lf_p[:n_init], y_hf_p[:n_init], s=62, c=NAVY, marker="o", label="Initial anchors", zorder=4
        )
        if len(hf_hist) > n_init:
            ax_par_fit.scatter(
                x_lf_p[n_init:], y_hf_p[n_init:], s=72, c=TEAL, marker="D", label="Bayesian ECI HF infills", zorder=5
            )
        p_min = float(min(np.min(x_lf_p), np.min(y_hf_p))) * 0.992
        p_max = float(max(np.max(x_lf_p), np.max(y_hf_p))) * 1.008
        grid_p = np.linspace(p_min, p_max, 100)
        ax_par_fit.plot(grid_p, grid_p, ":", color=SLATE, lw=1.2, label="1:1 Parity (y_HF = y_LF)")
        if len(x_lf_p) >= 2:
            # Linear autoregressive trend rho * y_LF + intercept_eff
            c_int = float(np.mean(y_hf_p - rho_val * x_lf_p))
            ax_par_fit.plot(
                grid_p,
                rho_val * grid_p + c_int,
                "--",
                color=BRASS,
                lw=2.0,
                label=f"Co-Kriging ρ·y_LF + δ̄ (ρ = {rho_val:.3f})",
            )
        r2_txt = f"{float(r2_val):.3f}" if r2_val is not None else "n/a"
        ax_par_fit.set_title(
            f"BEM vs {source_label}  (ρ = {rho_val:.3f}, conditional LOO R² = {r2_txt})",
            fontsize=9.3,
            fontweight="bold",
            color=NAVY,
        )
        ax_par_fit.set_xlabel("Low-Fidelity 3D Morino BEM Power P_D,LF [kW]")
        ax_par_fit.set_ylabel(f"{source_label} power [kW]")
        ax_par_fit.grid(alpha=0.25)
        ax_par_fit.legend(fontsize=8, frameon=False)

    # Panel 2: Co-Kriging Posterior Mean +- 2*sigma & Best Feasible HF Convergence
    if hf_hist:
        idx_hf = np.arange(len(hf_hist))
        y_actual = np.array([float(h["P_D_kW"]) for h in hf_hist], dtype=float)
        y_pred = np.array([h.get("ck_pred_mean_kW") for h in hf_hist], dtype=float)
        y_std = np.array([h.get("ck_pred_std_kW") for h in hf_hist], dtype=float)

        p0_hf = float(report["baseline_hf"]["P_D_kW"])
        best_feas_curve: List[float] = []
        cur_best = math.inf
        for h in hf_hist:
            if h.get("feasible", True) and float(h["P_D_kW"]) < cur_best:
                cur_best = float(h["P_D_kW"])
            best_feas_curve.append(cur_best if math.isfinite(cur_best) else math.nan)

        ax_conv.fill_between(
            idx_hf,
            y_pred - 1.6448536269514722 * y_std,
            y_pred + 1.6448536269514722 * y_std,
            color="#93C5FD",
            alpha=0.35,
            label="Nominal 90% interval",
        )
        ax_conv.plot(idx_hf, y_pred, "--o", color="#2563EB", lw=1.4, ms=4.5, label="Co-Kriging predicted μ_HF")
        ax_conv.plot(idx_hf, y_actual, "s", color=TEAL, ms=6.0, label=f"Evaluated {source_label}")
        ax_conv.plot(idx_hf, best_feas_curve, "-", color=NAVY, lw=2.3, label="Best feasible HF P_D [kW]")
        ax_conv.axhline(p0_hf, color=CRIMSON, ls=":", lw=1.3, label="Baseline Design 000 (HF)")
        ax_conv.set_title("FORECAST BEFORE EACH INFILL EVALUATION", fontsize=9.3, fontweight="bold", color=NAVY)
        ax_conv.set_xlabel("Secondary evaluation index")
        ax_conv.set_ylabel("Delivered Shaft Power P_D,HF [kW]")
        ax_conv.grid(alpha=0.25)
        ax_conv.legend(fontsize=7.8, frameon=False)

    # Panel 3: ECI Active Infill Trajectory
    if infill_hist:
        steps = np.array([int(it["step"]) for it in infill_hist], dtype=int)
        eci_max = np.array([float(it["max_eci_kW"]) for it in infill_hist], dtype=float)
        ei_at_sel = np.array([float(it["selected_ei_kW"]) for it in infill_hist], dtype=float)
        pf_at_sel = np.array([float(it["selected_prob_feasible"]) for it in infill_hist], dtype=float)

        ax_eci.bar(steps - 0.16, eci_max, width=0.30, color=NAVY, alpha=0.88, label="Max ECI(x) [kW]")
        ax_eci.bar(steps + 0.16, ei_at_sel, width=0.30, color=TEAL, alpha=0.72, label="Unconstrained EI_HF(x*) [kW]")
        ax_eci2 = ax_eci.twinx()
        ax_eci2.plot(steps, 100.0 * pf_at_sel, "-o", color=BRASS, lw=2.0, ms=5.5, label="Prob(Feasible) [%]")
        ax_eci2.set_ylim(0.0, 108.0)
        ax_eci2.set_ylabel("Constraint Feasibility Probability [%]", color=BRASS, fontsize=8.5)
        ax_eci.set_xticks(steps)
        ax_eci.set_title("BAYESIAN EXPECTED CONSTRAINED IMPROVEMENT (ECI) INFILL", fontsize=9.3, fontweight="bold", color=NAVY)
        ax_eci.set_xlabel("Active Infill Iteration")
        ax_eci.set_ylabel("Expected Improvement [kW]")
        ax_eci.grid(alpha=0.25)
        ax_eci.legend(fontsize=8, frameon=False, loc="upper left")
    else:
        ax_eci.text(0.5, 0.5, "No active infill steps requested (n_hf_infill = 0)", ha="center", va="center", transform=ax_eci.transAxes)
        ax_eci.set_title("BAYESIAN EXPECTED CONSTRAINED IMPROVEMENT (ECI)", fontsize=9.3, fontweight="bold", color=NAVY)

    # Panel 4: LF vs HF Pareto Front (Power vs 1xBPF Hull Pressure Pulse)
    if lf_hist:
        ax_pareto.scatter(
            [float(m["P_D_kW"]) for m in lf_hist],
            [float(m["dp_1BPF_kPa"]) for m in lf_hist],
            c="#CBD5E1",
            s=28,
            alpha=0.80,
            label="Dense LF 3D BEM DoE",
            zorder=2,
        )
    par_lf = report.get("pareto_lf") or []
    if par_lf:
        ax_pareto.plot(
            [float(m["P_D_kW"]) for m in par_lf],
            [float(m["dp_1BPF_kPa"]) for m in par_lf],
            "--",
            color=SLATE,
            lw=1.3,
            label="LF BEM Pareto front",
            zorder=3,
        )
    if hf_hist:
        ax_pareto.scatter(
            [float(m["P_D_kW"]) for m in hf_hist],
            [float(m["dp_1BPF_kPa"]) for m in hf_hist],
            c=TEAL,
            s=52,
            alpha=0.90,
            label=f"{source_label} evaluations",
            zorder=4,
        )
    par_hf = report.get("pareto_hf") or []
    if len(par_hf) >= 2:
        ax_pareto.plot(
            [float(m["P_D_kW"]) for m in par_hf],
            [float(m["dp_1BPF_kPa"]) for m in par_hf],
            "-",
            color=TEAL,
            lw=1.8,
            label="Feasible secondary Pareto front",
            zorder=5,
        )
    b0 = report["baseline_hf"]
    bopt = report["optimum_hf"]
    ax_pareto.scatter(
        [float(b0["P_D_kW"])],
        [float(b0["dp_1BPF_kPa"])],
        marker="X",
        s=115,
        c=CRIMSON,
        label="Baseline 000",
        zorder=6,
    )
    ax_pareto.scatter(
        [float(bopt["P_D_kW"])],
        [float(bopt["dp_1BPF_kPa"])],
        marker="*",
        s=185,
        c=GREEN,
        edgecolors="#052E16",
        label="Selected design",
        zorder=7,
    )
    pls_lim = float(report.get("max_pressure_pulse_kPa", 2.5))
    ax_pareto.axhline(pls_lim, color=CRIMSON, ls=":", lw=1.0, alpha=0.7)
    ax_pareto.set_title("MULTI-FIDELITY LF vs HF PARETO FRONT", fontsize=9.3, fontweight="bold", color=NAVY)
    ax_pareto.set_xlabel("Delivered Shaft Power P_D [kW]")
    ax_pareto.set_ylabel("1×BPF Hull Pressure Pulse [kPa]")
    ax_pareto.grid(alpha=0.25)
    ax_pareto.legend(fontsize=7.6, frameon=False)

    dp_kw = float(report.get("power_saved_hf_kW") or 0.0)
    dp_pct = float(report.get("power_saved_hf_pct") or 0.0)
    fig.suptitle(
        f"Co-kriging screening with BEM + {source_label}  ·  "
        f"ΔP_D = {-dp_kw:+.1f} kW ({-dp_pct:+.2f}%)  ·  ρ = {rho_val:.3f}",
        fontsize=11.0,
        fontweight="bold",
        color=NAVY,
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.960))
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    return str(out_p)


def run_multifidelity_bem_rans_optimization(
    geom_baseline: BladeGeometry,
    spec: BladeDesignSpec,
    wake: WakeField3D,
    *,
    mf_spec: Optional[MultiFidelitySpec] = None,
    out_dir: Optional[Path] = None,
    custom_hf_fn: Optional[Callable] = None,
    live_mf_config: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[BladeGeometry, Dict[str, Any]]:
    """Select the lowest-power evaluated candidate meeting all screening constraints.

    The return value is a proposal for independent verification at the duty point.
    Runtime live authorization is deliberately separate from the persisted design spec.
    """

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(msg)
            except StoppedByUser:
                raise
            except Exception:
                pass

    mf = copy.deepcopy(mf_spec) if mf_spec is not None else copy.deepcopy(spec.multifidelity)
    if mf.hf_mode not in ("rans_calibrated_viscous", "live_fluent"):
        raise ValueError("Unknown multi-fidelity source.")
    if mf.hf_mode == "live_fluent" and (live_mf_config is None or custom_hf_fn is not None):
        raise ValueError("Live Fluent requires explicit runtime configuration and cannot use a callback.")
    if (spec.kind != "fpp" or spec.operating_regime != "transit" or spec.nozzle.enabled
            or spec.esd.pbcf_enabled or spec.esd.pss_enabled or spec.rudder.mode == "steerable_nozzle"):
        raise ValueError("Multi-fidelity search requires an open fixed-pitch propeller in transit without ESDs.")
    source = "custom_hf_callback" if custom_hf_fn is not None else mf.hf_mode
    source_label = {
        "custom_hf_callback": "External callback",
        "live_fluent": "Fluent MRF",
        "rans_calibrated_viscous": "Viscous BEM estimate",
    }[source]
    cond = copy.deepcopy(spec.primary_condition)
    rpm_base = float(cond.shaft_rpm or spec.engine.design_rpm(115.0) or 115.0)
    cond.shaft_rpm = rpm_base

    # Reverse-parametrize baseline Design 000 into smooth F-Spline coordinates
    p0 = extract_fspline_parameters(geom_baseline, rpm=rpm_base, base_rake_deg=spec.rake_deg)

    sk_cap = float(spec.max_skew_deg) if spec.optimize_skew else float(p0.skew_tip_deg)
    sk_floor = max(0.0, min(float(p0.skew_tip_deg) - 6.0, 0.60 * sk_cap)) if spec.optimize_skew else sk_cap
    ae_lo = max(0.38, min(0.50, float(p0.ae_a0) - 0.04), float(spec.min_expanded_area_ratio or 0))
    ae_hi = min(0.19 * int(geom_baseline.Z), 0.92, float(spec.max_expanded_area_ratio or 1),
                max(min(float(p0.ae_a0) * 1.08, 0.85), float(p0.ae_a0) + 0.05, 0.68))
    if ae_lo >= ae_hi or sk_cap < sk_floor:
        raise ValueError("No supported interval remains for blade area or skew.")
    tr_lo = min(-0.012, float(p0.tip_rake_over_D) - 0.004) if spec.allow_tip_rake else float(p0.tip_rake_over_D)
    tr_hi = max(+0.022, float(p0.tip_rake_over_D) + 0.004) if spec.allow_tip_rake else float(p0.tip_rake_over_D)

    raw_dv_defs: List[Tuple[str, float, float]] = [
        ("ae_a0", ae_lo, ae_hi),
        ("r_cmax", min(0.59, float(p0.r_cmax) - 0.03), max(0.74, float(p0.r_cmax) + 0.03)),
        ("dpd_root", min(-0.10, float(p0.dpd_root) - 0.04), max(+0.08, float(p0.dpd_root) + 0.04)),
        ("dpd_tip", min(-0.16, float(p0.dpd_tip) - 0.04), max(+0.03, float(p0.dpd_tip) + 0.03)),
        ("skew_tip_deg", sk_floor, sk_cap),
        ("tip_rake_over_D", tr_lo, tr_hi),
        ("camber_scale", min(0.86, float(p0.camber_scale) - 0.05), max(1.14, float(p0.camber_scale) + 0.05)),
    ]
    active_dvs = [(k, float(lo), float(hi)) for (k, lo, hi) in raw_dv_defs if abs(hi - lo) > 1e-6]
    d_dim = len(active_dvs)
    dv_names = [d[0] for d in active_dvs]
    lb_vec = np.array([d[1] for d in active_dvs], dtype=float)
    ub_vec = np.array([d[2] for d in active_dvs], dtype=float)

    def _params_to_x(p: FSplineBladeParameters) -> np.ndarray:
        return np.array([float(getattr(p, k)) for k in dv_names], dtype=float)

    def _u_to_params(u_norm: np.ndarray) -> FSplineBladeParameters:
        p_new = copy.deepcopy(p0)
        for j, (k, lo, hi) in enumerate(active_dvs):
            setattr(p_new, k, float(lo + np.clip(u_norm[j], 0.0, 1.0) * (hi - lo)))
        return p_new

    def _x_to_u(x_phys: np.ndarray) -> np.ndarray:
        return np.clip((x_phys - lb_vec) / np.maximum(ub_vec - lb_vec, 1e-12), 0.0, 1.0)

    # --- Step 1: Dense Low-Fidelity 3D Morino BEM Design of Experiments (Baseline 000 + Sobol DoE) ---
    n_lf_sob = max(int(mf.n_lf_samples), 4)
    _emit(f"Multi-Fidelity [1/3]: Evaluating Baseline Design 000 + {n_lf_sob} Sobol 3D Morino BEM variants...")

    g0_lf, rec0_lf = _evaluate_lf_bem_candidate(
        p0, spec, cond, wake, design_id="Design_000_Baseline", preset_geom=geom_baseline
    )
    lf_geoms: List[BladeGeometry] = [g0_lf]
    lf_records: List[Dict[str, Any]] = [rec0_lf]
    X_lf_list: List[np.ndarray] = [_params_to_x(p0)]

    sobol_eng = qmc.Sobol(d=d_dim, scramble=True, seed=2026)
    m_pow2 = int(math.ceil(math.log2(max(n_lf_sob, 2))))
    U_sobol = sobol_eng.random_base2(m=m_pow2)[:n_lf_sob]

    # Inject one physics-guided Kappel low-area seed at the last Sobol slot when n_lf_sob >= 6 for rich Pareto coverage
    if n_lf_sob >= 6:
        p_seed_kp = copy.deepcopy(p0)
        p_seed_kp.ae_a0 = float(np.clip(0.88 * p0.ae_a0, lb_vec[0], ub_vec[0]))
        if "dpd_tip" in dv_names:
            p_seed_kp.dpd_tip = float(np.clip(-0.08, lb_vec[dv_names.index("dpd_tip")], ub_vec[dv_names.index("dpd_tip")]))
        if "skew_tip_deg" in dv_names:
            p_seed_kp.skew_tip_deg = float(
                np.clip(max(p0.skew_tip_deg + 5.0, 29.0), lb_vec[dv_names.index("skew_tip_deg")], ub_vec[dv_names.index("skew_tip_deg")])
            )
        if "tip_rake_over_D" in dv_names:
            p_seed_kp.tip_rake_over_D = float(
                np.clip(0.015, lb_vec[dv_names.index("tip_rake_over_D")], ub_vec[dv_names.index("tip_rake_over_D")])
            )
        if "camber_scale" in dv_names:
            p_seed_kp.camber_scale = float(
                np.clip(0.96, lb_vec[dv_names.index("camber_scale")], ub_vec[dv_names.index("camber_scale")])
            )
        U_sobol[-1] = _x_to_u(_params_to_x(p_seed_kp))

    for idx_s in range(n_lf_sob):
        _emit(f"Multi-Fidelity [1/3]: BEM design {idx_s + 1}/{n_lf_sob}")
        p_i = _u_to_params(U_sobol[idx_s])
        g_i, rec_i = _evaluate_lf_bem_candidate(p_i, spec, cond, wake, design_id=f"LF_Sobol_{idx_s + 1:03d}")
        lf_geoms.append(g_i)
        lf_records.append(rec_i)
        X_lf_list.append(_params_to_x(FSplineBladeParameters.from_dict(rec_i["params"])))

    U_lf_init = np.array([_x_to_u(x) for x in X_lf_list], dtype=float)

    # --- Step 2: Initial Sparse High-Fidelity RANS Anchor Set (n_hf_init >= 3) ---
    n_hf_init = max(int(mf.n_hf_init), 3)
    pulse_lim = float(spec.max_pressure_pulse_kPa)
    cav_lim = float(spec.max_back_cavitation_pct)

    anchor_indices: List[int] = [0]  # Slot 1: Baseline Design 000

    # Slot 2: Best LF efficiency (minimum P_D_lf_kW among feasible LF variants, else minimum penalty merit)
    feas_lf_idx = [i for i in range(1, len(lf_records)) if lf_records[i]["feasible"]]
    pool_eff = feas_lf_idx if feas_lf_idx else list(range(1, len(lf_records)))
    idx_best_eff = min(
        pool_eff,
        key=lambda i: float(lf_records[i]["P_D_lf_kW"])
        + 120.0 * max(0.0, float(lf_records[i]["dp_1BPF_lf_kPa"]) - pulse_lim)
        + 40.0 * max(0.0, float(lf_records[i]["back_cav_lf_pct"]) - cav_lim),
    )
    if idx_best_eff not in anchor_indices:
        anchor_indices.append(idx_best_eff)

    # Slot 3: Best LF low-pulse (minimum dp_1BPF_lf_kPa among strictly cav-compliant variants, else minimum cav+pulse violation)
    rem_pulse = [i for i in range(1, len(lf_records)) if i not in anchor_indices]
    if rem_pulse:
        cav_ok_pool = [i for i in rem_pulse if float(lf_records[i]["back_cav_lf_pct"]) <= cav_lim]
        if cav_ok_pool:
            idx_low_pls = min(cav_ok_pool, key=lambda i: float(lf_records[i]["dp_1BPF_lf_kPa"]))
        else:
            idx_low_pls = min(
                rem_pulse,
                key=lambda i: float(lf_records[i]["dp_1BPF_lf_kPa"]) + 1.5 * max(0.0, float(lf_records[i]["back_cav_lf_pct"]) - cav_lim),
            )
        anchor_indices.append(idx_low_pls)

    # Slot 4+: Maximin space-filling farthest point(s) in normalized F-Spline space
    while len(anchor_indices) < min(n_hf_init, len(lf_records)):
        cand_rem = [i for i in range(len(lf_records)) if i not in anchor_indices]
        if not cand_rem:
            break
        d_to_sel = cdist(U_lf_init[cand_rem], U_lf_init[anchor_indices], metric="euclidean")
        farthest_local = int(np.argmax(np.min(d_to_sel, axis=1)))
        anchor_indices.append(cand_rem[farthest_local])

    _emit(f"Multi-Fidelity [2/3]: Running {len(anchor_indices)} initial anchors using {source_label}...")
    work_rans_dir = (Path(out_dir) / "mf_rans_work") if out_dir is not None else None

    hf_geoms: List[BladeGeometry] = []
    hf_records: List[Dict[str, Any]] = []
    X_hf_list: List[np.ndarray] = []

    def _run_hf_on_lf_entry(
        g_cand: BladeGeometry,
        lf_rec: Dict[str, Any],
        x_vec: np.ndarray,
        tag: str,
        *,
        ck_pred: Optional[Tuple[float, float]] = None,
    ) -> Tuple[BladeGeometry, Dict[str, Any]]:
        _emit(f"Multi-Fidelity: {source_label} for {tag}")
        hf_raw = evaluate_viscous_rans_fidelity(
            g_cand,
            cond,
            wake,
            bem_res=lf_rec,
            hf_mode=mf.hf_mode,
            work_dir=work_rans_dir,
            custom_hf_fn=custom_hf_fn,
            live_mf_config=live_mf_config,
            roughness_kp_m=float(spec.surface_roughness_kp_m),
            max_pulse_limit_kPa=pulse_lim,
        )
        if hf_raw["hf_mode"] != source:
            raise ValueError("Unexpected source for a paired observation.")
        _check_observation(hf_raw["P_D_kW"], hf_raw["dp_1BPF_kPa"],
                           hf_raw["back_cavitation_pct"], hf_raw["kt_rel_err"])
        g_hf = hf_raw.get("trimmed_geometry")
        if not isinstance(g_hf, BladeGeometry):
            g_hf = copy.deepcopy(g_cand)
        sc_hf = strength.evaluate_geometry_scantlings(
            g_hf,
            P_kW=max(float(hf_raw["P_D_kW"]), 1.0e-5),
            N_rpm=float(cond.shaft_rpm or rpm_base),
            material=spec.material,
            class_society=spec.class_society,
            ice_class=spec.ice_class,
            include_foundry_allowance=True,
        )
        feas_hf = bool(
            float(hf_raw["dp_1BPF_kPa"]) <= pulse_lim
            and float(hf_raw["back_cavitation_pct"]) <= cav_lim
            and bool(sc_hf["scantlings_passed"])
            and float(hf_raw["kt_rel_err"]) <= 0.03
            and (source == "custom_hf_callback" or 0 < float(hf_raw["eta_0"]) <= 1)
            and float(g_hf.expanded_area_ratio) >= float(spec.min_expanded_area_ratio or 0)
            and float(g_hf.expanded_area_ratio) <= float(spec.max_expanded_area_ratio or 1)
            and float(g_hf.skew_tip_deg) <= float(spec.max_skew_deg) + 1e-6
        )
        hf_entry = {
            k: v for k, v in hf_raw.items() if k != "trimmed_geometry"
        }
        hf_entry.update(
            {
                "design_id": tag,
                "params": copy.deepcopy(lf_rec["params"]),
                "P_D_lf_paired_kW": float(lf_rec["P_D_lf_kW"]),
                "dp_1BPF_lf_paired_kPa": float(lf_rec["dp_1BPF_lf_kPa"]),
                "back_cav_lf_paired_pct": float(lf_rec["back_cav_lf_pct"]),
                "scantlings_passed": bool(sc_hf["scantlings_passed"]),
                "min_thickness_margin_ratio": float(sc_hf["min_thickness_margin_ratio"]),
                "feasible": feas_hf,
                "ck_pred_mean_kW": float(ck_pred[0]) if ck_pred is not None else None,
                "ck_pred_std_kW": float(ck_pred[1]) if ck_pred is not None else None,
            }
        )
        hf_geoms.append(g_hf)
        hf_records.append(hf_entry)
        X_hf_list.append(x_vec.copy())
        return g_hf, hf_entry

    for a_rank, lf_idx in enumerate(anchor_indices):
        tag_a = "Design_000_Baseline" if lf_idx == 0 else f"HF_Anchor_{a_rank:02d}"
        _run_hf_on_lf_entry(lf_geoms[lf_idx], lf_records[lf_idx], X_lf_list[lf_idx], tag_a)

    # --- Step 3: Bayesian Co-Kriging + Expected Constrained Improvement (ECI) Active Infill Loop ---
    n_infill = max(int(mf.n_hf_infill), 0)
    infill_history: List[Dict[str, Any]] = []
    ck_power: Optional[CoKrigingSurrogate] = None
    ck_pulse: Optional[CoKrigingSurrogate] = None
    ck_cav: Optional[CoKrigingSurrogate] = None

    def _fit_all_surrogates() -> Tuple[CoKrigingSurrogate, CoKrigingSurrogate, CoKrigingSurrogate]:
        X_lf_arr = np.asarray(X_lf_list, dtype=float)
        X_hf_arr = np.asarray(X_hf_list, dtype=float)
        y_lf_p = np.array([float(r["P_D_lf_kW"]) for r in lf_records], dtype=float)
        y_hf_p = np.array([float(r["P_D_kW"]) for r in hf_records], dtype=float)
        y_lf_pls = np.array([float(r["dp_1BPF_lf_kPa"]) for r in lf_records], dtype=float)
        y_hf_pls = np.array([float(r["dp_1BPF_kPa"]) for r in hf_records], dtype=float)
        y_lf_cav = np.array([float(r["back_cav_lf_pct"]) for r in lf_records], dtype=float)
        y_hf_cav = np.array([float(r["back_cavitation_pct"]) for r in hf_records], dtype=float)

        bnds = (lb_vec, ub_vec)
        s_p = CoKrigingSurrogate(bounds=bnds, ard=True, n_restarts=8, seed=2026).fit(X_lf_arr, y_lf_p, X_hf_arr, y_hf_p)
        s_pls = CoKrigingSurrogate(bounds=bnds, ard=True, n_restarts=6, seed=2036).fit(X_lf_arr, y_lf_pls, X_hf_arr, y_hf_pls)
        s_cav = CoKrigingSurrogate(bounds=bnds, ard=True, n_restarts=6, seed=2046).fit(X_lf_arr, y_lf_cav, X_hf_arr, y_hf_cav)
        return s_p, s_pls, s_cav

    for step in range(1, n_infill + 1):
        _emit(f"Multi-Fidelity [3/3]: Co-Kriging + ECI Bayesian active infill step {step}/{n_infill}...")
        ck_power, ck_pulse, ck_cav = _fit_all_surrogates()

        feas_hf_vals = [float(r["P_D_kW"]) for r in hf_records if r.get("feasible")]
        y_incumbent = min(feas_hf_vals) if feas_hf_vals else min(float(r["P_D_kW"]) for r in hf_records)

        # Generate dense 512-point candidate Sobol + Latin-Hypercube + incumbent trust-region pool
        sob_pool = qmc.Sobol(d=d_dim, scramble=True, seed=3100 + 41 * step).random_base2(m=8)  # 256 points
        lhs_pool = qmc.LatinHypercube(d=d_dim, seed=4100 + 41 * step).random(n=192)  # 192 points
        best_idx_cur = int(
            min(
                range(len(hf_records)),
                key=lambda k: (not hf_records[k]["feasible"], float(hf_records[k]["P_D_kW"])),
            )
        )
        u_inc = _x_to_u(X_hf_list[best_idx_cur])
        rng_tr = np.random.default_rng(5100 + 41 * step)
        local_pool = np.clip(u_inc[None, :] + rng_tr.normal(0.0, 0.12, size=(64, d_dim)), 0.0, 1.0)
        U_cand = np.vstack([sob_pool, lhs_pool, local_pool])  # (512, d_dim)
        X_cand = lb_vec[None, :] + U_cand * (ub_vec - lb_vec)[None, :]

        mu_p, sd_p = ck_power.predict(X_cand)
        mu_pls, sd_pls = ck_pulse.predict(X_cand)
        mu_cav, sd_cav = ck_cav.predict(X_cand)

        eci_vals, ei_vals, pf_vals = expected_constrained_improvement(
            mu_p,
            sd_p,
            y_incumbent,
            constraints=[
                (mu_pls, sd_pls, pulse_lim),
                (mu_cav, sd_cav, cav_lim),
            ],
        )

        # Enforce minimum separation from already-evaluated HF sites to prevent duplicate evaluations
        U_hf_cur = np.array([_x_to_u(x) for x in X_hf_list], dtype=float)
        min_d_hf = np.min(cdist(U_cand, U_hf_cur, metric="euclidean"), axis=1)
        novel_mask = min_d_hf > 0.015
        eci_masked = np.where(novel_mask, eci_vals, -1.0)

        if not novel_mask.any():
            raise ValueError("No distinct infill site remains.")
        if not feas_hf_vals and np.max(pf_vals[novel_mask]) > 1e-10:
            strategy = "Find a feasible design"
            sel_idx = int(np.argmax(np.where(novel_mask, pf_vals, -np.inf)))
        elif feas_hf_vals and float(np.max(eci_masked)) > 1e-12:
            strategy = "Expected constrained improvement"
            sel_idx = int(np.argmax(eci_masked))
        else:
            strategy = "Explore a distinct candidate"
            sel_idx = int(np.argmax(min_d_hf))

        u_star = U_cand[sel_idx]
        p_star = _u_to_params(u_star)
        tag_inf = f"HF_ECI_Infill_{step:02d}"

        # Evaluate LF 3D BEM (thrust-trimmed & scantling-checked) + HF Viscous RANS at x_star
        g_lf_star, rec_lf_star = _evaluate_lf_bem_candidate(p_star, spec, cond, wake, design_id=f"LF_for_{tag_inf}")
        x_star_phys = _params_to_x(FSplineBladeParameters.from_dict(rec_lf_star["params"]))
        lf_geoms.append(g_lf_star)
        lf_records.append(rec_lf_star)
        X_lf_list.append(x_star_phys)

        pred_pair = (float(mu_p[sel_idx]), float(sd_p[sel_idx]))
        _, rec_hf_star = _run_hf_on_lf_entry(g_lf_star, rec_lf_star, x_star_phys, tag_inf, ck_pred=pred_pair)

        half = 1.6448536269514722 * pred_pair[1]
        error = float(rec_hf_star["P_D_kW"]) - pred_pair[0]
        infill_history.append(
            {
                "step": int(step),
                "strategy": strategy,
                "prediction_lower_kW": pred_pair[0] - half,
                "prediction_upper_kW": pred_pair[0] + half,
                "error_kW": error,
                "covered": abs(error) <= half,
                "design_id": tag_inf,
                "max_eci_kW": float(max(eci_vals[sel_idx], 0.0)),
                "selected_ei_kW": float(ei_vals[sel_idx]),
                "selected_prob_feasible": float(pf_vals[sel_idx]),
                "predicted_P_D_hf_kW": float(mu_p[sel_idx]),
                "predicted_std_hf_kW": float(sd_p[sel_idx]),
                "actual_P_D_hf_kW": float(rec_hf_star["P_D_kW"]),
                "actual_dp_1BPF_hf_kPa": float(rec_hf_star["dp_1BPF_kPa"]),
                "actual_back_cav_hf_pct": float(rec_hf_star["back_cavitation_pct"]),
                "feasible": bool(rec_hf_star["feasible"]),
            }
        )

    _emit("Multi-Fidelity: Checking constraints and forecast errors")
    # Final Co-Kriging surrogate fit on complete (LF, HF) dataset
    ck_power, ck_pulse, ck_cav = _fit_all_surrogates()

    baseline_hf = hf_records[0]
    feasible_hf_indices = [i for i, r in enumerate(hf_records) if r["feasible"]]
    if not feasible_hf_indices:
        raise ValueError("No evaluated design met thrust, pressure pulse, cavitation, geometry and strength limits.")
    best_hf_idx = min(feasible_hf_indices, key=lambda i: float(hf_records[i]["P_D_kW"]))

    best_geom = copy.deepcopy(hf_geoms[best_hf_idx])
    optimum_hf = copy.deepcopy(hf_records[best_hf_idx])

    # Strip non-serializable SteadyBEMSolution objects from LF history before building report_dict
    clean_lf_history = [{k: v for k, v in r.items() if k != "bem_solution"} for r in lf_records]
    def _front(records):
        feasible = [r for r in records if r["feasible"]]
        if not feasible:
            return []
        pts = np.array([[r["P_D_kW"], r["dp_1BPF_kPa"]] for r in feasible], dtype=float)
        return [feasible[i] for i in optimizer.pareto_non_dominated_indices(pts)]

    # Every forecast is locked before either solver evaluates the infill site.
    errors = np.array([h["error_kW"] for h in infill_history])
    forecast_check = {
        "count": len(errors),
        "level": 0.90,
        "calibrated": False,
        "rmse_kW": float(np.sqrt(np.mean(errors**2))) if errors.size else None,
        "mae_kW": float(np.mean(np.abs(errors))) if errors.size else None,
        "coverage": float(np.mean([h["covered"] for h in infill_history])) if errors.size else None,
        "scope": "Sequential forecasts at adaptive sites. Independent validation is still required.",
    }

    power_saved_kw = float(baseline_hf["P_D_kW"]) - float(optimum_hf["P_D_kW"])
    power_saved_pct = 100.0 * power_saved_kw / max(float(baseline_hf["P_D_kW"]), 1e-9)
    pulse_saved_kpa = float(baseline_hf["dp_1BPF_kPa"]) - float(optimum_hf["dp_1BPF_kPa"])

    report: Dict[str, Any] = {
        "enabled": True,
        "method": f"Co-kriging (Matérn 5/2) with constrained improvement (3D BEM + {source_label})",
        "fidelity_label": source_label,
        "live_cfd_count": len(hf_records) if source == "live_fluent" else 0,
        "proxy_evaluations": len(hf_records) if source == "rans_calibrated_viscous" else 0,
        "release_qualified": False,
        "forecast_check": forecast_check,
        "validation_scope": "Primary duty only. Pulse and cavitation are screening estimates.",
        "recommendation": "Verify the selected geometry independently across the required duties before use.",
        "hf_mode": str(optimum_hf.get("hf_mode", mf.hf_mode)),
        "design_variables": dv_names,
        "bounds": {k: [round(float(lo), 5), round(float(hi), 5)] for (k, lo, hi) in active_dvs},
        "n_lf_evaluated": len(clean_lf_history),
        "n_hf_evaluated": len(hf_records),
        "n_hf_init": len(anchor_indices),
        "n_hf_infill": n_infill,
        "max_pressure_pulse_kPa": pulse_lim,
        "max_back_cavitation_pct": cav_lim,
        "cokriging_model": ck_power.summary_dict(),
        "cokriging_pulse_model": ck_pulse.summary_dict(),
        "cokriging_cavitation_model": ck_cav.summary_dict(),
        "rho": float(ck_power.rho),
        "loocv_r2": ck_power.summary_dict()["loocv_r2"],
        "baseline_lf": clean_lf_history[0],
        "baseline_hf": baseline_hf,
        "optimum_hf": optimum_hf,
        "best_hf_index": int(best_hf_idx),
        "constraints_satisfied": bool(optimum_hf.get("feasible", False)),
        "power_saved_hf_kW": round(power_saved_kw, 3),
        "power_saved_hf_pct": round(power_saved_pct, 4),
        "pulse_reduction_hf_kPa": round(pulse_saved_kpa, 4),
        "lf_history": clean_lf_history,
        "hf_history": hf_records,
        "infill_history": infill_history,
        "pareto_lf": _front(clean_lf_history),
        "pareto_hf": _front(hf_records),
        "diagnostic_png": None,
    }

    if out_dir is not None:
        png_path = render_multifidelity_diagnostic_sheet(
            report, Path(out_dir) / "propeller_multifidelity_cokriging.png"
        )
        report["diagnostic_png"] = png_path

    return best_geom, report
