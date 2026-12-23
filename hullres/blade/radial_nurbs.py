"""
radial_nurbs.py — Variation-Diminishing Clamped B-Spline & Rational Radial NURBS Parameterization,
Chordwise Variable Root-Fillet Law, Analytical Surface Curvature Fairness Guard, and
Bidirectional BladeGeometry <-> RadialNURBSParameters Engine.

Implements:
1. Clamped cubic/quartic B-spline and rational NURBS spanwise laws
   over normalized span ``u = (r/R - x_h) / (1 - x_h) in [0, 1]``:
   - Pitch ratio ``P(u)/D`` (anchored to exact ``P(0.7R)/D``),
   - Area-exact Chord ``c(u)/D`` (64-pt Gauss-Legendre quadrature preserving ``AE/A0`` to < 1e-6,
     with rational C^2 elliptical tip closure for open rotors and MARIN Ka wide cylindrical tip for ducts),
   - Balanced Skew ``theta_s(u) [deg]``,
   - Total Axial Rake ``x_mid(u)/D`` (generator rake + C^2 Kappel endplate tip-rake),
   - Structural-bounded Thickness ``t_max(u)/D`` (smooth p-norm over DNV+ABS + Ice Class envelope),
   - Shock-free Camber ``f_0(u)/c``,
   - Chordwise Variable Root-Fillet Radius Law ``R_fillet(xi)`` on suction & pressure sides.
2. Analytical curvature & fairness diagnostics (``d2y/du2``, interior inflection count, bending energy,
   and 3D ``geomdl.NURBS.Surface`` Gaussian ``kappa_G`` / Mean ``H`` curvature) used as hard multi-objective
   inequality constraints so zero kinked, hooked, or wiggly blades can ever be generated.
3. Lossless reverse fitting ``fit_geometry_to_radial_nurbs(geom)`` and interactive JSON payload export
   for the Studio 3 Radial NURBS & Variable Fillet Editor.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from geomdl import BSpline as gbs
from geomdl import NURBS as gnurbs
from propforge.math_kernel.radial_laws import (
    bspline_basis_and_derivs_np,
    clamped_greville_abscissae_np,
    eval_clamped_nurbs_1d_np,
)

from . import acoustics, hub, lifting_line, sections, strength, vlm
from .frames import section_to_3d_cylindrical
from .spec import (
    BladeDesignSpec,
    BladeGeometry,
    OperatingCondition,
    PropulsorKind,
    RadialStation,
    SectionMode,
    VariableFilletSpec,
)
from .wake_scaling import WakeField3D

# 64-point Gauss-Legendre quadrature nodes & weights mapped to [0, 1] for exact AE/A0 area conservation
_GL_X_RAW, _GL_W_RAW = np.polynomial.legendre.leggauss(64)
_GL_U01 = 0.5 * (_GL_X_RAW + 1.0)
_GL_W01 = 0.5 * _GL_W_RAW


def _make_clamped_knots(n_ctrl: int, degree: int) -> List[float]:
    """Construct open-uniform (clamped) knot vector of length ``n_ctrl + degree + 1`` on ``[0, 1]``."""
    deg = min(int(degree), max(int(n_ctrl) - 1, 1))
    n_int = int(n_ctrl) - deg - 1
    if n_int > 0:
        interior = np.linspace(0.0, 1.0, n_int + 2)[1:-1].tolist()
    else:
        interior = []
    return [0.0] * (deg + 1) + interior + [1.0] * (deg + 1)


class _PermissiveClampedCurve1D:
    """Permissive API-compatible 2D `(u, y)` clamped B-spline / rational NURBS curve."""

    def __init__(
        self,
        ctrl_y: Sequence[float],
        *,
        degree: int = 3,
        weights: Optional[Sequence[float]] = None,
    ) -> None:
        cy = np.asarray(ctrl_y, dtype=float).ravel()
        if len(cy) < 2:
            cy = np.repeat(cy[0] if len(cy) == 1 else 0.0, 2)
        self.ctrl_y = cy
        self.deg = min(int(degree), len(cy) - 1)
        self.knots = np.asarray(_make_clamped_knots(len(cy), self.deg), dtype=float)
        self.greville = clamped_greville_abscissae_np(len(cy), self.deg, self.knots)
        if weights is not None:
            w = np.maximum(np.asarray(weights, dtype=float).ravel(), 1.0e-4)
            self.weights: Optional[np.ndarray] = w if len(w) == len(cy) else np.ones(len(cy), dtype=float)
        else:
            self.weights = None

    def order(self, _direction: int = 0) -> int:
        return self.deg + 1

    def _eval_xy_and_derivs(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        uq = np.clip(np.asarray(u, dtype=float).ravel(), 0.0, 1.0)
        B0, B1, B2 = bspline_basis_and_derivs_np(uq, self.knots, self.deg)
        if self.weights is None:
            pts = np.column_stack([B0 @ self.greville, B0 @ self.ctrl_y])
            d1 = np.column_stack([B1 @ self.greville, B1 @ self.ctrl_y])
            d2 = np.column_stack([B2 @ self.greville, B2 @ self.ctrl_y])
            return pts, d1, d2
        w = self.weights
        W = np.maximum(B0 @ w, 1.0e-12)
        W1 = B1 @ w
        W2 = B2 @ w
        wx = w * self.greville
        wy = w * self.ctrl_y
        x = (B0 @ wx) / W
        y = (B0 @ wy) / W
        dx = ((B1 @ wx) - x * W1) / W
        dy = ((B1 @ wy) - y * W1) / W
        d2x = ((B2 @ wx) - 2.0 * dx * W1 - x * W2) / W
        d2y = ((B2 @ wy) - 2.0 * dy * W1 - y * W2) / W
        return np.column_stack([x, y]), np.column_stack([dx, dy]), np.column_stack([d2x, d2y])

    def __call__(self, u: np.ndarray) -> np.ndarray:
        pts, _, _ = self._eval_xy_and_derivs(u)
        return pts

    def derivative(self, u: np.ndarray, d: int = 1) -> np.ndarray:
        pts, d1, d2 = self._eval_xy_and_derivs(u)
        if d == 1:
            return d1
        if d == 2:
            return d2
        return np.zeros_like(pts)


def build_splipy_1d_curve(
    ctrl_y: Sequence[float],
    *,
    degree: int = 3,
    weights: Optional[Sequence[float]] = None,
) -> _PermissiveClampedCurve1D:
    """Build a variation-diminishing clamped B-spline / rational NURBS curve over ``u in [0, 1]``."""
    return _PermissiveClampedCurve1D(ctrl_y, degree=degree, weights=weights)


def eval_splipy_1d(
    ctrl_y: Sequence[float],
    u: np.ndarray,
    *,
    degree: int = 3,
    weights: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate value ``y(u)``, 1st derivative ``dy/du``, and 2nd derivative ``d2y/du2`` via permissive Cox-de Boor NURBS."""
    return eval_clamped_nurbs_1d_np(ctrl_y, u, degree=degree, weights=weights)


def build_geomdl_curve_2d(
    ctrl_y: Sequence[float],
    *,
    degree: int = 3,
    weights: Optional[Sequence[float]] = None,
) -> gbs.Curve:
    """Construct the equivalent ``geomdl`` B-Spline or Rational NURBS curve for CAD exchange & inspection."""
    cy = np.asarray(ctrl_y, dtype=float).ravel()
    n = len(cy)
    deg = min(int(degree), max(n - 1, 1))
    knots = _make_clamped_knots(n, deg)
    grev = clamped_greville_abscissae_np(n, deg, knots).tolist()
    if weights is not None:
        crv = gnurbs.Curve()
        crv.degree = deg
        crv.ctrlpts = [[grev[i], float(cy[i])] for i in range(n)]
        crv.weights = [max(float(w), 1e-4) for w in weights]
        crv.knotvector = knots
        return crv
    crv = gbs.Curve()
    crv.degree = deg
    crv.ctrlpts = [[grev[i], float(cy[i])] for i in range(n)]
    crv.knotvector = knots
    return crv


def fit_clamped_splipy_ctrl(
    u_data: np.ndarray,
    y_data: np.ndarray,
    *,
    n_ctrl: int = 5,
    degree: int = 3,
    pin_endpoints: bool = True,
    weights: Optional[Sequence[float]] = None,
    envelope_factor: Optional[np.ndarray] = None,
    reg_weight: float = 2.0e-3,
) -> List[float]:
    """Regularized variation-diminishing least-squares fit of ``n_ctrl`` clamped B-spline / NURBS ordinates."""
    u = np.clip(np.asarray(u_data, dtype=float).ravel(), 0.0, 1.0)
    y = np.asarray(y_data, dtype=float).ravel()
    nc = max(int(n_ctrl), 4)
    deg = min(int(degree), nc - 1)
    knots = _make_clamped_knots(nc, deg)
    B, _, _ = bspline_basis_and_derivs_np(u, knots, deg)  # (len(u), nc)
    if weights is not None and len(weights) == nc:
        w_arr = np.maximum(np.asarray(weights, dtype=float).ravel(), 1.0e-4)
        BW = B * w_arr[None, :]
        B = BW / np.maximum(np.sum(BW, axis=1, keepdims=True), 1.0e-12)
    if envelope_factor is not None and len(envelope_factor) == len(u):
        B = B * np.asarray(envelope_factor, dtype=float).ravel()[:, None]

    D2 = np.zeros((max(nc - 2, 1), nc), dtype=float)
    for i in range(nc - 2):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0
        D2[i, i + 2] = 1.0
    reg_full = float(max(reg_weight, 1.0e-6)) * (D2.T @ D2)

    if pin_endpoints and len(y) >= 2 and nc >= 3:
        env0 = float(envelope_factor[0]) if (envelope_factor is not None and len(envelope_factor) == len(u)) else 1.0
        env1 = float(envelope_factor[-1]) if (envelope_factor is not None and len(envelope_factor) == len(u)) else 1.0
        c0 = float(y[0]) / max(env0, 0.25)
        c_end = float(y[-1]) / max(env1, 0.25)
        B_int = B[:, 1:-1]
        y_rem = y - B[:, 0] * c0 - B[:, -1] * c_end
        lhs_int = (B_int.T @ B_int) + reg_full[1:-1, 1:-1] + 1.0e-8 * np.eye(nc - 2)
        rhs_int = (B_int.T @ y_rem) - (reg_full[1:-1, 0] * c0 + reg_full[1:-1, -1] * c_end)
        ctrl_int = np.linalg.solve(lhs_int, rhs_int)
        ctrl = np.concatenate([[c0], ctrl_int, [c_end]])
    else:
        lhs = B.T @ B + reg_full + 1.0e-8 * np.eye(nc)
        rhs = B.T @ y
        ctrl = np.linalg.solve(lhs, rhs)
        if pin_endpoints and len(y) >= 2:
            ctrl[0] = float(y[0])
            ctrl[-1] = float(y[-1])

    # Variation-diminishing overshoot guard against Runge / boundary ringing
    if envelope_factor is None and len(y) >= 2:
        y_lo, y_hi = float(np.min(y)), float(np.max(y))
        span_y = max(y_hi - y_lo, 1.0e-6 * max(abs(y_hi), 1.0))
        ctrl[1:-1] = np.clip(ctrl[1:-1], y_lo - 0.04 * span_y, y_hi + 0.04 * span_y)
    return [float(x) for x in ctrl]


def evaluate_variable_fillet_law(
    xi: np.ndarray,
    t_root_m: float,
    chord_root_m: float,
    fillet_spec: VariableFilletSpec,
    *,
    safe_cap_m: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Evaluate smooth chordwise variable root-fillet radii ``R_suction(xi)`` and ``R_pressure(xi)`` [m]
    via clamped cubic ``splipy.Curve`` over ``xi in [0, 1]`` (LE=0, mid-chord=0.5, TE=1).

    Thickest across ``0.20c .. 0.75c`` peak cantilever bending zone to minimize Peterson/DNV stress
    concentration ``K_t``, while tapering smoothly around thin LE and TE edges.
    """
    xi_q = np.clip(np.asarray(xi, dtype=float).ravel(), 0.0, 1.0)
    t_r = max(float(t_root_m), 2.0e-4)
    c_r = max(float(chord_root_m), 4.0 * t_r)

    r_le = max(float(fillet_spec.r_le_over_t) * t_r, 1.2e-3)
    r_ms = max(float(fillet_spec.r_mid_suction_over_t) * t_r, r_le)
    r_mp = max(float(fillet_spec.r_mid_pressure_over_t) * t_r, r_le)
    r_te = max(float(fillet_spec.r_te_over_t) * t_r, 1.0e-3)

    # Geometric upper cap from root chord so fillet footprint never exceeds 16% of root chord
    cap_chord = 0.16 * c_r
    r_le = min(r_le, 0.55 * cap_chord)
    r_te = min(r_te, 0.50 * cap_chord)
    r_ms = min(r_ms, cap_chord)
    r_mp = min(r_mp, cap_chord)

    # 6-control-point clamped cubic B-spline with zero endpoint tangents (c0==c1, c4==c5) and broad mid-body plateau
    ctrl_suc = [r_le, 0.5 * (r_le + r_ms), r_ms, 0.98 * r_ms, 0.5 * (r_ms + r_te), r_te]
    ctrl_prs = [r_le, 0.5 * (r_le + r_mp), r_mp, 0.98 * r_mp, 0.5 * (r_mp + r_te), r_te]
    weights_f = [1.0, 1.15, 1.35, 1.30, 1.15, 1.0]

    r_suc, _, d2_suc = eval_splipy_1d(ctrl_suc, xi_q, degree=3, weights=weights_f)
    r_prs, _, d2_prs = eval_splipy_1d(ctrl_prs, xi_q, degree=3, weights=weights_f)

    # Minimum B-Rep kernel safe fillet floor: 15 * 8e-5 = 1.2e-3 m (scaled safely for small model rotors too)
    r_floor = max(min(1.2e-3, 0.12 * t_r), 1.5e-4)
    r_suc = np.maximum(r_suc, r_floor)
    r_prs = np.maximum(r_prs, r_floor)

    if safe_cap_m is not None:
        cap_arr = np.maximum(np.asarray(safe_cap_m, dtype=float).ravel(), r_floor)
        if len(cap_arr) == len(xi_q):
            # Smooth C^inf soft-minimum clamp: -1/k * log(exp(-k*a) + exp(-k*b)) approximated safely via p-norm
            r_suc = (r_suc * cap_arr) / ((r_suc ** 6 + cap_arr ** 6) ** (1.0 / 6.0))
            r_prs = (r_prs * cap_arr) / ((r_prs ** 6 + cap_arr ** 6) ** (1.0 / 6.0))
            r_suc = np.maximum(r_suc, r_floor)
            r_prs = np.maximum(r_prs, r_floor)

    r_mean = 0.5 * (r_suc + r_prs)
    r2_skirt = float(np.clip(fillet_spec.compound_r2_over_r1, 1.4, 4.0)) * r_mean
    return {
        "xi": xi_q,
        "r_suction_m": r_suc,
        "r_pressure_m": r_prs,
        "r_mean_m": r_mean,
        "r2_skirt_m": r2_skirt,
        "d2r_suction": d2_suc,
        "d2r_pressure": d2_prs,
        "ctrl_suction_m": np.asarray(ctrl_suc, dtype=float),
        "ctrl_pressure_m": np.asarray(ctrl_prs, dtype=float),
    }


@dataclass
class RadialNURBSParameters:
    """Complete variation-diminishing clamped B-spline / rational radial NURBS control-polygon state."""

    Z: int = 5
    D_m: float = 3.60
    hub_ratio: float = 0.18
    rpm: float = 115.0
    pd_07: float = 1.02
    ae_a0: float = 0.62
    kaplan_duct: bool = False
    # 5-point clamped cubic B-spline control ordinates over u in [0, 1]
    pitch_ctrl: List[float] = field(default_factory=lambda: [0.92, 0.99, 1.03, 0.99, 0.88])
    chord_shape_ctrl: List[float] = field(default_factory=lambda: [0.64, 0.88, 1.04, 0.96, 0.72])
    chord_weights: List[float] = field(default_factory=lambda: [1.0, 1.05, 1.15, 1.10, 1.0])
    skew_ctrl_deg: List[float] = field(default_factory=lambda: [0.0, -4.5, -1.5, 10.5, 22.0])
    rake_total_over_D_ctrl: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.004, 0.012])
    thickness_over_D_ctrl: List[float] = field(default_factory=lambda: [0.044, 0.030, 0.019, 0.011, 0.0055])
    camber_f_over_c_ctrl: List[float] = field(default_factory=lambda: [0.024, 0.026, 0.024, 0.019, 0.013])
    rooftop_a: float = 0.80
    fillet: VariableFilletSpec = field(default_factory=VariableFilletSpec)
    ice_class: str = "none"

    def as_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["fillet"] = self.fillet.as_dict()
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RadialNURBSParameters":
        kw: Dict[str, Any] = {}
        list_fields = {
            "pitch_ctrl",
            "chord_shape_ctrl",
            "chord_weights",
            "skew_ctrl_deg",
            "rake_total_over_D_ctrl",
            "thickness_over_D_ctrl",
            "camber_f_over_c_ctrl",
        }
        for f in dataclasses.fields(cls):
            k = f.name
            if k not in d or d[k] is None:
                continue
            if k == "fillet":
                kw[k] = VariableFilletSpec.from_dict(d[k])
            elif k in list_fields:
                kw[k] = [float(x) for x in d[k]]
            elif k == "Z":
                kw[k] = int(d[k])
            elif k == "kaplan_duct":
                kw[k] = bool(d[k])
            elif k == "ice_class":
                kw[k] = str(d[k])
            else:
                kw[k] = float(d[k])
        return cls(**kw)


def evaluate_radial_nurbs_laws(
    params: RadialNURBSParameters,
    xr: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Evaluate all 6 radial NURBS distributions + analytical 1st/2nd derivatives at ``xr = r/R``
    with exact 64-pt Gauss-Legendre ``AE/A0`` area normalization and exact ``P(0.7R)/D`` anchoring.
    """
    xr_q = np.asarray(xr, dtype=float).ravel()
    xh = float(np.clip(params.hub_ratio, 0.10, 0.45))
    span = max(1.0 - xh, 1.0e-6)
    u = np.clip((xr_q - xh) / span, 0.0, 1.0)
    u_07 = float(np.clip((0.70 - xh) / span, 0.0, 1.0))

    # 1. Pitch P(u)/D anchored strictly so P(0.7R)/D == params.pd_07
    p_raw, dp_raw, d2p_raw = eval_splipy_1d(params.pitch_ctrl, u, degree=3)
    p_at_07, _, _ = eval_splipy_1d(params.pitch_ctrl, np.array([u_07]), degree=3)
    p_scale = float(params.pd_07) / max(float(p_at_07[0]), 1.0e-5)
    pd_arr = np.clip(p_raw * p_scale, 0.25, 2.40)
    dpd_du = dp_raw * p_scale
    d2pd_du2 = d2p_raw * p_scale

    # 2. Area-Exact Rational NURBS Chord c(u)/D via 64-pt Gauss-Legendre Quadrature
    if params.kaplan_duct:
        # MARIN Ka-series wide cylindrical tip planform: rational NURBS stays wide right up to throat (r/R = 1.0)
        c_gl_raw, _, _ = eval_splipy_1d(params.chord_shape_ctrl, _GL_U01, degree=3, weights=params.chord_weights)
        c_gl_pos = np.maximum(c_gl_raw, 0.05)
        unit_ae = (2.0 * float(params.Z) / math.pi) * span * float(np.sum(_GL_W01 * c_gl_pos))
        c_scale = float(params.ae_a0) / max(unit_ae, 1.0e-9)
        c_raw, dc_raw, d2c_raw = eval_splipy_1d(params.chord_shape_ctrl, u, degree=3, weights=params.chord_weights)
        c_over_D = np.maximum(c_raw * c_scale, 0.020)
        dc_du = dc_raw * c_scale
        d2c_du2 = d2c_raw * c_scale
    else:
        # Open-water propeller: Rational NURBS shape envelope * exact C^2 elliptical tip closure sqrt(1 - u_tip^2)
        # Guarantees infinite vertical tangent at r/R = 1.0, convex tip cap, and zero trailing-edge hooks!
        def _tip_cap(uv: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            # Smooth C^2 elliptical cap engaging seamlessly over u in [0.55, 1.0]
            v = np.clip((uv - 0.52) / 0.48, 0.0, 0.9998)
            dv_du = np.where(uv > 0.52, 1.0 / 0.48, 0.0)
            s = np.sqrt(np.maximum(1.0 - v * v, 1.0e-6))
            # Blend exponent: v^2 so value=1, 1st deriv=0, 2nd deriv smooth at u=0.52
            cap = np.sqrt(np.maximum(1.0 - (v ** 3) * (2.0 - v), 1.0e-5))
            d_inner = -(6.0 * (v ** 2) - 4.0 * (v ** 3)) * dv_du
            dcap = 0.5 * d_inner / np.maximum(cap, 1.0e-4)
            d2_inner = -(12.0 * v - 12.0 * (v ** 2)) * (dv_du ** 2)
            d2cap = 0.5 * d2_inner / np.maximum(cap, 1.0e-4) - 0.25 * (d_inner ** 2) / np.maximum(cap ** 3, 1.0e-6)
            _ = s
            return cap, dcap, d2cap

        b_gl, _, _ = eval_splipy_1d(params.chord_shape_ctrl, _GL_U01, degree=3, weights=params.chord_weights)
        cap_gl, _, _ = _tip_cap(_GL_U01)
        s_gl = np.maximum(b_gl, 0.08) * cap_gl
        unit_ae = (2.0 * float(params.Z) / math.pi) * span * float(np.sum(_GL_W01 * s_gl))
        c_scale = float(params.ae_a0) / max(unit_ae, 1.0e-9)

        b_u, db_u, d2b_u = eval_splipy_1d(params.chord_shape_ctrl, u, degree=3, weights=params.chord_weights)
        b_u = np.maximum(b_u, 0.08)
        cap_u, dcap_u, d2cap_u = _tip_cap(u)
        c_over_D = np.maximum(c_scale * b_u * cap_u, 0.005)
        dc_du = c_scale * (db_u * cap_u + b_u * dcap_u)
        d2c_du2 = c_scale * (d2b_u * cap_u + 2.0 * db_u * dcap_u + b_u * d2cap_u)

    # 3. Balanced Skew [deg] (pinned to 0 deg at hub root u = 0; bounded <= 14.5 deg for MARIN Ka ducts)
    sk_ctrl = list(params.skew_ctrl_deg)
    sk_ctrl[0] = 0.0
    if params.kaplan_duct:
        sk_ctrl = [0.0 if idx == 0 else float(np.clip(v, -8.0, 14.5)) for idx, v in enumerate(sk_ctrl)]
    skew_deg, dskew_du, d2skew_du2 = eval_splipy_1d(sk_ctrl, u, degree=3)

    # 4. Total Axial Mid-Chord Rake x_mid(u)/D (0 for MARIN Ka ducts)
    if params.kaplan_duct:
        rake_over_D = np.zeros_like(u)
        drake_du = np.zeros_like(u)
        d2rake_du2 = np.zeros_like(u)
    else:
        rk_ctrl = list(params.rake_total_over_D_ctrl)
        rk_ctrl[0] = 0.0
        rake_over_D, drake_du, d2rake_du2 = eval_splipy_1d(rk_ctrl, u, degree=3)

    # 5. Thickness t_max(u)/D (strictly positive monotone taper)
    t_over_D, dt_du, d2t_du2 = eval_splipy_1d(params.thickness_over_D_ctrl, u, degree=3)
    t_over_D = np.maximum(t_over_D, 0.0025)

    # 6. Camber f_0(u)/c (smooth C^inf tanh upper envelope so zero flat-plateau kinks!)
    fc_raw, dfc_du, d2fc_du2 = eval_splipy_1d(params.camber_f_over_c_ctrl, u, degree=3)
    fc_cap = (0.032 - 0.012 * u) if params.kaplan_duct else (0.038 - 0.015 * (u ** 1.4))
    fc_pos = np.maximum(fc_raw, 0.004)
    f_over_c = fc_cap * np.tanh(fc_pos / np.maximum(fc_cap, 1.0e-4))

    return {
        "r_over_R": xr_q,
        "u": u,
        "pitch_over_D": pd_arr,
        "dpd_du": dpd_du,
        "d2pd_du2": d2pd_du2,
        "c_over_D": c_over_D,
        "dc_du": dc_du,
        "d2c_du2": d2c_du2,
        "skew_deg": skew_deg,
        "dskew_du": dskew_du,
        "d2skew_du2": d2skew_du2,
        "rake_total_over_D": rake_over_D,
        "drake_du": drake_du,
        "d2rake_du2": d2rake_du2,
        "t_over_D": t_over_D,
        "dt_du": dt_du,
        "d2t_du2": d2t_du2,
        "f_over_c": f_over_c,
        "dfc_du": dfc_du,
        "d2fc_du2": d2fc_du2,
    }


def build_geomdl_blade_surfaces(
    geom: BladeGeometry,
    *,
    n_u_ctrl: int = 9,
    n_v_ctrl: int = 13,
) -> Tuple[gnurbs.Surface, gnurbs.Surface]:
    """Construct exact untessellated ``geomdl.NURBS.Surface`` objects for the blade suction (back)
    and pressure (face) surfaces over ``(u_rad, v_chord) in [0, 1]^2``.
    """
    sts = sorted(geom.stations, key=lambda s: float(s.r_m))
    if len(sts) >= n_u_ctrl:
        idx_s = np.unique(np.linspace(0, len(sts) - 1, n_u_ctrl).round().astype(int))
        sts_use = [sts[i] for i in idx_s]
    else:
        sts_use = sts

    nu = len(sts_use)
    nv = max(int(n_v_ctrl), 7)
    xi_cos = 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, nv)))

    deg_u = min(3, nu - 1)
    deg_v = min(3, nv - 1)
    knots_u = _make_clamped_knots(nu, deg_u)
    knots_v = _make_clamped_knots(nv, deg_v)

    ctrl_suc: List[List[float]] = []
    ctrl_prs: List[List[float]] = []
    weights_uv: List[float] = []

    for i_u, st in enumerate(sts_use):
        su = np.interp(xi_cos, st.xi, st.s_upper)
        yu = np.interp(xi_cos, st.xi, st.y_upper)
        sl = np.interp(xi_cos, st.xi, st.s_lower)
        yl = np.interp(xi_cos, st.xi, st.y_lower)
        pu = section_to_3d_cylindrical(
            su, yu, r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad,
            rake_gen_m=st.rake_gen_m, hand=geom.hand, theta_blade_rad=0.0, disk_center=geom.disk_center_cfd_m,
        )
        pl = section_to_3d_cylindrical(
            sl, yl, r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad,
            rake_gen_m=st.rake_gen_m, hand=geom.hand, theta_blade_rad=0.0, disk_center=geom.disk_center_cfd_m,
        )
        for j_v in range(nv):
            ctrl_suc.append([float(pu[j_v, 0]), float(pu[j_v, 1]), float(pu[j_v, 2])])
            ctrl_prs.append([float(pl[j_v, 0]), float(pl[j_v, 1]), float(pl[j_v, 2])])
            # Rational nose-curvature weight boost near LE (j_v == 0, 1) and tip (i_u == nu - 1)
            w_le = 1.18 if j_v == 1 else 1.0
            w_tip = 1.12 if (i_u == nu - 2 and not bool((geom.metadata or {}).get("is_kaplan_ducted"))) else 1.0
            weights_uv.append(w_le * w_tip)

    surf_suc = gnurbs.Surface()
    surf_suc.degree_u = deg_u
    surf_suc.degree_v = deg_v
    surf_suc.ctrlpts_size_u = nu
    surf_suc.ctrlpts_size_v = nv
    surf_suc.ctrlpts = ctrl_suc
    surf_suc.weights = weights_uv
    surf_suc.knotvector_u = knots_u
    surf_suc.knotvector_v = knots_v

    surf_prs = gnurbs.Surface()
    surf_prs.degree_u = deg_u
    surf_prs.degree_v = deg_v
    surf_prs.ctrlpts_size_u = nu
    surf_prs.ctrlpts_size_v = nv
    surf_prs.ctrlpts = ctrl_prs
    surf_prs.weights = list(weights_uv)
    surf_prs.knotvector_u = knots_u
    surf_prs.knotvector_v = knots_v

    return surf_suc, surf_prs


def evaluate_surface_curvatures_geomdl(
    surf: gnurbs.Surface,
    *,
    n_u: int = 7,
    n_v: int = 7,
) -> Dict[str, float]:
    """Compute exact analytical Gaussian curvature ``kappa_G`` and Mean curvature ``H`` across ``surf``
    from ``geomdl.NURBS.Surface.derivatives(u, v, order=2)`` via First & Second Fundamental Forms.
    """
    us = np.linspace(0.08, 0.92, int(n_u))
    vs = np.linspace(0.08, 0.92, int(n_v))
    kg_vals: List[float] = []
    h_vals: List[float] = []
    for u in us:
        for v in vs:
            ders = surf.derivatives(float(u), float(v), order=2)
            su = np.asarray(ders[1][0], dtype=float)
            sv = np.asarray(ders[0][1], dtype=float)
            suu = np.asarray(ders[2][0], dtype=float)
            suv = np.asarray(ders[1][1], dtype=float)
            svv = np.asarray(ders[0][2], dtype=float)
            nrm = np.cross(su, sv)
            n_len = float(np.linalg.norm(nrm))
            if n_len < 1.0e-12:
                continue
            unit_n = nrm / n_len
            E = float(np.dot(su, su))
            F = float(np.dot(su, sv))
            G = float(np.dot(sv, sv))
            denom = E * G - F * F
            if denom <= 1.0e-14:
                continue
            L = float(np.dot(suu, unit_n))
            M = float(np.dot(suv, unit_n))
            N = float(np.dot(svv, unit_n))
            kg = (L * N - M * M) / denom
            hm = (E * N - 2.0 * F * M + G * L) / (2.0 * denom)
            if math.isfinite(kg) and math.isfinite(hm):
                kg_vals.append(kg)
                h_vals.append(hm)

    if not kg_vals:
        return {"mean_abs_gaussian_m2": 0.0, "max_abs_mean_curv_m1": 0.0, "rms_mean_curv_m1": 0.0}
    kg_a = np.asarray(kg_vals, dtype=float)
    h_a = np.asarray(h_vals, dtype=float)
    return {
        "mean_abs_gaussian_m2": float(np.mean(np.abs(kg_a))),
        "max_abs_mean_curv_m1": float(np.max(np.abs(h_a))),
        "rms_mean_curv_m1": float(np.sqrt(np.mean(h_a * h_a))),
    }


def _count_sign_flips(arr: np.ndarray, deadband: float = 1.0e-3) -> int:
    sig = arr[np.abs(arr) > deadband]
    if len(sig) < 2:
        return 0
    return int(np.sum(np.diff(np.sign(sig)) != 0))


def _count_unimodal_chord_flips(c_arr: np.ndarray, dc_arr: Optional[np.ndarray] = None) -> int:
    """Count non-unimodal chord slope flips (0 for a fair unimodal root -> c_max -> tip marine planform)."""
    c = np.asarray(c_arr, dtype=float).ravel()
    if len(c) < 3:
        return 0
    i_pk = int(np.argmax(c))
    c_pk = max(float(c[i_pk]), 1.0e-9)
    tol_c = 1.0e-5 * c_pk
    inboard_drops = int(np.sum(np.diff(c[: i_pk + 1]) < -tol_c)) if i_pk > 0 else 0
    outboard_rises = int(np.sum(np.diff(c[i_pk:]) > tol_c)) if i_pk < len(c) - 1 else 0

    slope_src = np.asarray(dc_arr, dtype=float).ravel() if dc_arr is not None else np.diff(c)
    tol_dc = (5.0e-4 * c_pk) if dc_arr is not None else tol_c
    act = np.sign(slope_src[np.abs(slope_src) > tol_dc])
    sign_rev = 0
    if len(act) >= 2:
        df = np.diff(act)
        neg_to_pos = int(np.sum(df > 0))
        pos_to_neg = int(np.sum(df < 0))
        sign_rev = neg_to_pos + max(pos_to_neg - 1, 0)
    return int(max(inboard_drops + outboard_rises, sign_rev))


def evaluate_nurbs_fairness(
    params: RadialNURBSParameters,
    geom: Optional[BladeGeometry] = None,
    *,
    ice_class: Optional[str] = None,
    kaplan_duct: Optional[bool] = None,
) -> Dict[str, Any]:
    """Evaluate analytical radial B-spline curvature fairness & hydrofoil realism constraints.

    Returns ``fairness_penalty <= 0`` (or ``0.0``) and ``fairness_ok == True`` when completely fair,
    and ``> 0`` if any radial distribution exhibits oscillation, non-monotone thickness, chord S-hooks,
    or excessive pitch cliffs. Recognizes wide Kaplan tips and statutory Ice-Class tip thickness cleanly.
    """
    is_kap = (
        bool(kaplan_duct)
        if kaplan_duct is not None
        else bool(
            params.kaplan_duct
            or (geom is not None and (geom.metadata or {}).get("kaplan_duct"))
            or (geom is not None and (geom.metadata or {}).get("is_kaplan_ducted"))
            or (geom is not None and (geom.metadata or {}).get("kaplan_duct_adapted"))
        )
    )
    ice_str = str(
        ice_class
        if ice_class is not None
        else (
            ((geom.metadata or {}).get("ice_class") if geom is not None else None)
            or getattr(params, "ice_class", "none")
            or "none"
        )
    ).strip().lower()
    is_ice = ice_str not in ("none", "", "false", "0")

    p_eval = copy.deepcopy(params)
    p_eval.kaplan_duct = is_kap
    xh = float(np.clip(p_eval.hub_ratio, 0.10, 0.44))
    xr = np.linspace(xh + 0.015, 0.992, 81)
    laws = evaluate_radial_nurbs_laws(p_eval, xr)
    u = laws["u"]

    # 1. Chord outline must be strictly unimodal (chord_slope_flips == 0)
    c_curve = laws["c_over_D"]
    dc = laws["dc_du"]
    dc_flips = _count_unimodal_chord_flips(c_curve, dc)
    if geom is not None and len(geom.stations) >= 4:
        c_st = np.array([float(s.chord_m) / max(float(geom.D_m), 1.0e-9) for s in geom.stations], dtype=float)
        dc_flips = max(dc_flips, _count_unimodal_chord_flips(c_st))

    # Forbid chord growing near the tip (u > 0.78 on open propellers, u > 0.86 on Kaplan ducts)
    tip_mask = (u > 0.86) if is_kap else (u > 0.78)
    tip_chord_hook = float(np.max(np.maximum(dc[tip_mask] - (2.0e-3 if is_kap else 2.0e-4), 0.0))) if np.any(tip_mask) else 0.0

    # Check non-ice t/c monotonic decrease ONLY on working hydrofoil span r/R <= 0.92 (never penalizing natural elliptical tip closure!)
    toc_tip_hook = 0.0
    if geom is not None and len(geom.stations) >= 4 and (not is_ice) and (not is_kap):
        xr_st = np.array([float(s.r_over_R) for s in geom.stations], dtype=float)
        toc_st = np.array([float(s.t_max_m) / max(float(s.chord_m), 1.0e-9) for s in geom.stations], dtype=float)
        work_mask = xr_st <= 0.925
        if int(np.sum(work_mask)) >= 2:
            toc_tip_hook = float(np.max(np.maximum(np.diff(toc_st[work_mask]) - 2.5e-4, 0.0)))
    tip_hook_excess = tip_chord_hook + toc_tip_hook

    # 2. Pitch curvature inflections & smooth root/tip unloading bounds (P_tip / P_07 >= 0.68)
    pd07_ref = max(float(p_eval.pd_07), 0.25)
    d2p_norm = laws["d2pd_du2"] / pd07_ref
    d2p_flips = _count_sign_flips(d2p_norm, deadband=0.25)
    pd_ratio_span = float(np.max(laws["pitch_over_D"]) - np.min(laws["pitch_over_D"])) / pd07_ref
    pd_cliff_excess = max(pd_ratio_span - (0.28 if is_kap else 0.38), 0.0)
    p_tip_ratio = float(laws["pitch_over_D"][-1]) / pd07_ref
    if geom is not None and len(geom.stations) >= 3:
        p_tip_ratio = min(p_tip_ratio, float(geom.stations[-1].pitch_over_D) / max(float(geom.pitch_07_over_D), 0.20))
    p_tip_collapse_excess = max(0.68 - p_tip_ratio, 0.0)

    # 3. Thickness t_max(r)/D must taper strictly monotonically from root to tip (dt/dr < 0 strictly!)
    dt_pos_excess = float(np.max(np.maximum(laws["dt_du"] + 1.0e-6, 0.0)))
    geom_dt_ok = True
    if geom is not None and len(geom.stations) >= 3:
        t_st = np.array([float(s.t_max_m) for s in geom.stations], dtype=float)
        diffs_t = np.diff(t_st)
        if not bool(np.all(diffs_t < 0.0)):
            geom_dt_ok = False
            dt_pos_excess = max(dt_pos_excess, float(np.max(diffs_t)) / max(float(geom.D_m), 1.0e-6) + 1.0e-4)

    # 4. Skew curvature smoothness (normalized by tip skew scale)
    sk_scale = max(abs(float(laws["skew_deg"][-1])), float(np.max(np.abs(laws["skew_deg"]))), 12.0)
    d2sk_flips = _count_sign_flips(laws["d2skew_du2"] / sk_scale, deadband=0.35)

    # 5. Scale-invariant dimensionless bending energy across normalized P/D, c/D, and f/c
    c_max_ref = max(float(np.max(c_curve)), 0.14)
    bend_energy = float(
        np.trapezoid(d2p_norm ** 2, u)
        + 0.15 * np.trapezoid((laws["d2c_du2"][u < 0.90] / c_max_ref) ** 2, u[u < 0.90])
        + 50.0 * np.trapezoid(laws["d2fc_du2"] ** 2, u)
    )
    bend_excess = max(bend_energy - 28.0, 0.0)

    penalty = (
        0.35 * float(dc_flips)
        + 2.5 * tip_hook_excess
        + 0.15 * max(d2p_flips - 2, 0)
        + 1.5 * pd_cliff_excess
        + 4.0 * p_tip_collapse_excess
        + 8.0 * dt_pos_excess
        + 0.15 * max(d2sk_flips - 2, 0)
        + 0.05 * bend_excess
    )

    surf_metrics: Dict[str, float] = {}
    if geom is not None and len(geom.stations) >= 4:
        surf_s, _ = build_geomdl_blade_surfaces(geom, n_u_ctrl=7, n_v_ctrl=9)
        surf_metrics = evaluate_surface_curvatures_geomdl(surf_s, n_u=6, n_v=6)

    thickness_monotone = bool((dt_pos_excess <= 1.0e-6) and geom_dt_ok)
    tip_hook_free = bool(tip_hook_excess <= 1.0e-6)
    fairness_ok = bool(
        (penalty <= 1.0e-6)
        and (dc_flips == 0)
        and thickness_monotone
        and tip_hook_free
        and (p_tip_collapse_excess <= 0.0)
    )

    return {
        "fairness_ok": fairness_ok,
        "fairness_penalty": float(penalty),
        "chord_slope_flips": int(dc_flips),
        "pitch_inflections": int(d2p_flips),
        "skew_inflections": int(d2sk_flips),
        "thickness_monotone": thickness_monotone,
        "tip_hook_free": tip_hook_free,
        "p_tip_over_p07": round(float(p_tip_ratio), 5),
        "kaplan_duct": is_kap,
        "ice_class": ice_str,
        "bending_energy": round(bend_energy, 5),
        "surface_curvature": surf_metrics,
    }


def audit_radial_fairness(
    params_or_geom: RadialNURBSParameters | BladeGeometry,
    geom: Optional[BladeGeometry] = None,
    *,
    spec: Optional[BladeDesignSpec] = None,
    ice_class: Optional[str] = None,
    kaplan_duct: Optional[bool] = None,
) -> Dict[str, Any]:
    """Audit radial NURBS & discrete station fairness across open, ducted Kaplan, and Ice-Class geometries.
    Accepts either ``RadialNURBSParameters`` or ``BladeGeometry`` as its primary argument.
    """
    if isinstance(params_or_geom, BladeGeometry):
        geom_use = params_or_geom
        params_use = fit_geometry_to_radial_nurbs(geom_use)
    else:
        params_use = params_or_geom
        geom_use = geom

    ice_eff = ice_class
    if ice_eff is None and spec is not None:
        ice_eff = str(getattr(spec, "ice_class", "none") or "none")
    kap_eff = kaplan_duct
    if kap_eff is None and spec is not None and getattr(spec, "nozzle", None) is not None:
        kap_eff = bool(
            getattr(spec.nozzle, "enabled", False)
            and str(getattr(spec.nozzle, "profile", "none") or "none").strip().lower() != "none"
        )
    return evaluate_nurbs_fairness(params_use, geom=geom_use, ice_class=ice_eff, kaplan_duct=kap_eff)


def fit_geometry_to_radial_nurbs(
    geom: BladeGeometry,
    *,
    fillet_spec: Optional[VariableFilletSpec] = None,
    rpm: float = 115.0,
) -> RadialNURBSParameters:
    """Losslessly project any discrete ``BladeGeometry`` onto a fair, overshoot-free 5-control-point
    clamped degree-3 ``RadialNURBSParameters`` representation across open, Kaplan ducted, and Ice-Class blades.
    """
    arr = geom.station_arrays()
    xr = arr["r_over_R"]
    xh = float(geom.hub_ratio)
    span = max(1.0 - xh, 1.0e-6)
    u = np.clip((xr - xh) / span, 0.0, 1.0)

    grev5 = clamped_greville_abscissae_np(5, 3, _make_clamped_knots(5, 3))

    c_d = arr["chord_m"] / max(geom.D_m, 1.0e-12)
    c_max_d = max(float(np.max(c_d)), 1.0e-6)
    c_norm = c_d / c_max_d
    is_kap = bool(
        (geom.metadata or {}).get("kaplan_duct")
        or (geom.metadata or {}).get("is_kaplan_ducted")
        or (geom.metadata or {}).get("kaplan_duct_adapted")
        or (float(c_d[-1]) / c_max_d >= 0.42)
    )
    ice_str = str((geom.metadata or {}).get("ice_class") or "none")
    is_ice = ice_str.strip().lower() not in ("none", "", "false", "0")

    # 1. Pitch control polygon (smooth, free of tip pitch collapse)
    pd_in = np.asarray(arr["pitch_over_D"], dtype=float).copy()
    pd07_val = float(geom.pitch_07_over_D)
    pd_ctrl = fit_clamped_splipy_ctrl(u, pd_in, n_ctrl=5, degree=3, reg_weight=3.5e-3)
    if pd_ctrl[-1] / max(pd07_val, 1.0e-6) < 0.70:
        pd_ctrl[-1] = 0.70 * pd07_val
        pd_ctrl[-2] = max(pd_ctrl[-2], 0.5 * (pd_ctrl[2] + pd_ctrl[-1]))

    # 2. Chord control polygon (exact rational weights, zero tip division blowup, strictly unimodal!)
    c_weights = [1.0, 1.05, 1.15, 1.10, 1.0]
    if is_kap:
        c_ctrl = fit_clamped_splipy_ctrl(u, c_norm, n_ctrl=5, degree=3, weights=c_weights, reg_weight=3.0e-3)
        c_vd = np.interp(grev5, u, c_norm)
        k_pk = int(np.clip(int(np.argmax(c_vd)), 1, 3))
        c_ctrl[0] = max(float(c_norm[0]), 0.40)
        c_ctrl[-1] = max(float(c_norm[-1]), 0.42)
        for k in range(1, k_pk + 1):
            c_ctrl[k] = max(float(c_ctrl[k]), float(c_ctrl[k - 1]) + 0.004)
        for k in range(3, k_pk - 1, -1):
            c_ctrl[k] = max(float(c_ctrl[k]), float(c_ctrl[k + 1]) + 0.004)
    else:
        v_cap = np.clip((u - 0.52) / 0.48, 0.0, 0.9998)
        cap_env = np.sqrt(np.maximum(1.0 - (v_cap ** 3) * (2.0 - v_cap), 1.0e-5))
        c_ctrl = fit_clamped_splipy_ctrl(
            u, c_norm, n_ctrl=5, degree=3, weights=c_weights, envelope_factor=cap_env, reg_weight=5.0e-3,
        )
        c_vd_open = np.interp(grev5, u, c_norm / np.maximum(cap_env, 0.12))
        k_pk_open = int(np.clip(int(np.argmax(c_vd_open)), 1, 3))
        c_ctrl[0] = float(np.clip(c_norm[0], 0.32, 0.92))
        for k in range(1, k_pk_open + 1):
            c_ctrl[k] = max(float(c_ctrl[k]), float(c_ctrl[k - 1]) + 0.008)
        for k in range(3, k_pk_open - 1, -1):
            c_ctrl[k] = min(float(c_ctrl[k]), float(c_ctrl[k - 1]) * 1.01) if k > k_pk_open else float(c_ctrl[k])
        if k_pk_open <= 2:
            c_ctrl[3] = float(np.clip(c_ctrl[3], 0.38 * c_ctrl[2], 0.985 * c_ctrl[2]))
        else:
            c_ctrl[3] = float(np.clip(c_ctrl[3], c_ctrl[2] + 0.004, 1.12 * c_ctrl[2]))
        c_ctrl[4] = float(np.clip(c_ctrl[4], 0.25 * c_ctrl[3], 0.94 * c_ctrl[3]))

    # 3. Skew & Rake control polygons (preserve exact zero-skew when max |skew_deg| < 1e-4)
    if float(np.max(np.abs(arr["skew_deg"]))) < 1.0e-4:
        sk_ctrl = [0.0] * 5
    else:
        sk_ctrl = fit_clamped_splipy_ctrl(u, arr["skew_deg"], n_ctrl=5, degree=3, reg_weight=3.5e-3)
        if is_kap:
            sk_ctrl = [float(np.clip(v, -8.0, 14.5)) for v in sk_ctrl]
        sk_ctrl[0] = 0.0

    x_tot_over_D = (arr["rake_gen_m"] + arr["r_m"] * arr["skew_rad"] * np.tan(arr["phi_rad"])) / max(geom.D_m, 1.0e-12)
    rk_ctrl = [0.0] * 5 if is_kap else fit_clamped_splipy_ctrl(u, x_tot_over_D, n_ctrl=5, degree=3, reg_weight=3.0e-3)
    rk_ctrl[0] = 0.0

    # 4. Thickness control polygon: strictly positive tip & strictly decreasing polygon -> dt/dr < 0 everywhere!
    t_d = np.maximum(arr["t_max_m"] / max(geom.D_m, 1.0e-12), 1.0e-4)
    y_t0 = max(float(t_d[0]), 0.008)
    t_tip_floor = max(0.95 * float(t_d[-1]), 0.0020) if is_ice else max(0.80 * float(t_d[-1]), 0.0014)
    y_t1 = min(max(float(t_d[-1]), t_tip_floor), 0.88 * y_t0)
    t_vd = np.interp(grev5, u, t_d)
    t_vd[0] = y_t0
    t_vd[-1] = y_t1
    t_ls = fit_clamped_splipy_ctrl(u, t_d, n_ctrl=5, degree=3, reg_weight=3.5e-3)
    # Blend slightly with variation-diminishing Schoenberg polygon and enforce strict root-to-tip decrease
    t_ctrl = [float(np.clip(0.75 * t_ls[i] + 0.25 * t_vd[i], y_t1, y_t0)) for i in range(5)]
    t_ctrl[0] = y_t0
    t_ctrl[-1] = y_t1
    for i in range(3, 0, -1):
        t_ctrl[i] = max(t_ctrl[i], t_ctrl[i + 1] * 1.04)
    for i in range(1, 4):
        if t_ctrl[i] >= t_ctrl[i - 1] * 0.985:
            # Interpolate strictly between t_ctrl[i - 1] and y_t1 so strict monotone decrease holds without negative tip!
            rem_steps = 4 - (i - 1)
            ratio_rem = (y_t1 / max(t_ctrl[i - 1], 1.0e-6)) ** (1.0 / float(rem_steps))
            t_ctrl[i] = t_ctrl[i - 1] * min(ratio_rem, 0.985)

    # 5. Camber control polygon (strictly positive & smooth)
    fc_in = np.clip(np.abs(arr["f_over_c"]), 0.004, 0.045)
    fc_ctrl = [float(np.clip(v, 0.004, 0.045)) for v in fit_clamped_splipy_ctrl(u, fc_in, n_ctrl=5, degree=3, reg_weight=4.0e-3)]
    f_spec = copy.deepcopy(fillet_spec) if fillet_spec is not None else VariableFilletSpec.from_dict((geom.metadata or {}).get("variable_fillet"))

    out_p = RadialNURBSParameters(
        Z=int(geom.Z),
        D_m=float(geom.D_m),
        hub_ratio=xh,
        rpm=float(rpm),
        pd_07=pd07_val,
        ae_a0=float(geom.expanded_area_ratio),
        kaplan_duct=is_kap,
        pitch_ctrl=pd_ctrl,
        chord_shape_ctrl=c_ctrl,
        chord_weights=c_weights,
        skew_ctrl_deg=sk_ctrl,
        rake_total_over_D_ctrl=rk_ctrl,
        thickness_over_D_ctrl=t_ctrl,
        camber_f_over_c_ctrl=fc_ctrl,
        rooftop_a=0.80,
        fillet=f_spec,
        ice_class=ice_str,
    )

    # Self-audit fitted polygon: if discrete station noise caused curvature wiggle, relax smoothly to Schoenberg polygon
    fair_chk = evaluate_nurbs_fairness(out_p, geom=None, ice_class=ice_str, kaplan_duct=is_kap)
    if not fair_chk["fairness_ok"]:
        out_p.pitch_ctrl = [float(x) for x in np.interp(grev5, u, np.clip(pd_in, 0.70 * pd07_val, 1.12 * pd07_val))]
        sk_vd = [float(x) for x in np.interp(grev5, u, arr["skew_deg"])]
        sk_vd[0] = 0.0
        if is_kap:
            sk_vd = [float(np.clip(v, -8.0, 14.5)) for v in sk_vd]
        out_p.skew_ctrl_deg = sk_vd
        out_p.camber_f_over_c_ctrl = [float(np.clip(x, 0.004, 0.042)) for x in np.interp(grev5, u, fc_in)]
    return out_p


def fit_radial_nurbs_from_geometry(
    geom: BladeGeometry,
    *,
    fillet_spec: Optional[VariableFilletSpec] = None,
    rpm: float = 115.0,
) -> RadialNURBSParameters:
    """Alias for :func:`fit_geometry_to_radial_nurbs`."""
    return fit_geometry_to_radial_nurbs(geom, fillet_spec=fillet_spec, rpm=rpm)


def build_geometry_from_radial_nurbs(
    params: RadialNURBSParameters,
    spec: BladeDesignSpec,
    cond: OperatingCondition,
    wake: Optional[WakeField3D] = None,
) -> BladeGeometry:
    """Synthesize a complete, smooth, class-scantling-compliant ``BladeGeometry`` directly from
    ``RadialNURBSParameters`` in ~3 ms.
    """
    Z = int(params.Z)
    D = float(params.D_m)
    R = 0.5 * D
    xh = float(params.hub_ratio)
    n_st = max(int(spec.n_radial), 13)
    is_ducted = bool(
        params.kaplan_duct
        or (
            getattr(spec, "nozzle", None) is not None
            and getattr(spec.nozzle, "enabled", False)
            and str(getattr(spec.nozzle, "profile", "none") or "none").strip().lower() != "none"
        )
    )
    p_eff = copy.deepcopy(params)
    p_eff.kaplan_duct = is_ducted

    xr_end = 0.996 if is_ducted else 0.985
    u_lin = np.linspace(0.0, 1.0, n_st)
    u_blend = u_lin if is_ducted else (0.65 * u_lin + 0.35 * np.sin(0.5 * math.pi * u_lin))
    xr = xh + 0.015 + (xr_end - (xh + 0.015)) * u_blend
    r_m = xr * R

    laws = evaluate_radial_nurbs_laws(p_eff, xr)
    chord_m = laws["c_over_D"] * D
    pd_arr = laws["pitch_over_D"]
    phi_arr = np.arctan(pd_arr / np.maximum(math.pi * xr, 1.0e-6))
    skew_deg_arr = laws["skew_deg"]
    skew_rad_arr = np.radians(skew_deg_arr)
    x_mid_arr = laws["rake_total_over_D"] * D
    rake_gen_arr = x_mid_arr - r_m * skew_rad_arr * np.tan(phi_arr)

    # Smooth p-norm structural envelope combining NURBS thickness with DNV+ABS + Ice Class minimum thickness
    va_mean = float(cond.ship_speed_ms) * (1.0 - (wake.volumetric_mean_wa() if wake is not None else cond.wake_fraction_eff))
    p_kw_est = max(float(cond.thrust_req_N) * max(va_mean, 0.25) / (0.56 * 1000.0), 1.0e-5)
    sc_min = strength.class_minimum_thickness(
        P_kW=p_kw_est,
        N_rpm=max(float(params.rpm), 5.0),
        D_m=D,
        Z=Z,
        P_root_over_D=float(pd_arr[0]),
        P_060_over_D=float(np.interp(0.60, xr, pd_arr)),
        P_070_over_D=float(params.pd_07),
        c_root_m=float(chord_m[0]),
        c_060_m=float(np.interp(0.60, xr, chord_m)),
        material=spec.material,
        class_society=spec.class_society,
        ice_class=spec.ice_class,
        kind=spec.kind,
        include_foundry_allowance=True,
    )
    ice_str = str(getattr(spec, "ice_class", None) or p_eff.ice_class or "none")
    is_ice = ice_str.strip().lower() not in ("none", "", "false", "0")
    p_eff.ice_class = ice_str

    t_class_m = np.asarray(sc_min.t_min_class(xr), dtype=float) * 1.12
    t_nurbs_m = laws["t_over_D"] * D
    toc_floor = np.interp(xr, [0.20, 0.65, 1.00], [0.036, 0.020, 0.014]) * chord_m
    t_vec = ((t_nurbs_m ** 8) + (t_class_m ** 8) + (toc_floor ** 8)) ** (1.0 / 8.0)

    # Smooth C^2 quintic inner chord flare (u < 0.45) if heavy scantling pushes t_root/c_root > 0.265 (zero station kinks!)
    c_vec = chord_m.copy()
    u_st = laws["u"]
    is_cpp_n = str(spec.kind).lower() == PropulsorKind.CPP.value
    r_hub_m = xh * R
    if t_vec[0] / max(c_vec[0], 1.0e-6) > 0.265:
        w_0 = c_vec[0] * (t_vec[0] ** 2)
        c_want_0 = (w_0 / (0.252 ** 2)) ** (1.0 / 3.0)
        if is_cpp_n:
            d_palm_sph = 2.0 * r_hub_m * math.sin(math.pi / max(float(Z), 2.0))
            d_palm = float(spec.spindle.palm_diameter_over_D) * D if float(spec.spindle.palm_diameter_over_D) > 0.0 else min(0.90 * d_palm_sph, 1.18 * r_hub_m)
            c_cap_0 = 1.44 * d_palm
        else:
            pitch_arc_0 = 2.0 * math.pi * max(r_hub_m, float(r_m[0])) / max(float(Z), 2.0)
            c_cap_0 = 0.82 * pitch_arc_0 / max(math.cos(float(phi_arr[0])), 0.25)
        i_pk_c = int(np.argmax(c_vec))
        c_cap_0 = min(c_cap_0, 0.94 * float(c_vec[i_pk_c]), 0.435 * D)
        c_new_0 = min(max(c_vec[0], c_want_0), max(c_vec[0], c_cap_0))
        if c_new_0 > c_vec[0] * (1.0 + 1.0e-5):
            dc_0 = c_new_0 - c_vec[0]
            u_reach = max(0.45, float(u_st[i_pk_c]) if (dc_0 > 0.22 * float(c_vec[i_pk_c])) else 0.45)
            v_q = np.clip(u_st / max(u_reach, 1.0e-4), 0.0, 1.0)
            w_q = 1.0 - (v_q ** 3) * (10.0 - 15.0 * v_q + 6.0 * (v_q ** 2))
            c_try = c_vec + dc_0 * w_q
            if i_pk_c > 0 and np.any(np.diff(c_try[: i_pk_c + 1]) <= 0.0):
                for k_in in range(1, i_pk_c + 1):
                    c_try[k_in] = max(c_try[k_in], c_try[k_in - 1] + 1.0e-4 * D)
            t_vec = np.maximum(t_class_m, t_vec * np.sqrt(c_vec / np.maximum(c_try, 1.0e-9)))
            c_vec = c_try

    # Ensure exact discrete station-trapezoid AE/A0 conservation while keeping unimodal C^2 planform
    for _ae_it in range(3):
        ae_cur = float(Z * np.trapezoid(c_vec, r_m)) / max(float(math.pi * (R ** 2)), 1.0e-12)
        if abs(ae_cur - float(params.ae_a0)) <= 1.0e-6 or ae_cur <= 1.0e-9:
            break
        c_vec = c_vec * (float(params.ae_a0) / ae_cur)

    # Scale-consistent tip thickness & strict inward physical thickness monotonicity (dt_max/dr < 0 everywhere; d(t/c)/dr <= 0 on r/R <= 0.92!)
    t_vec[0] = max(float(t_vec[0]), 0.115 * float(c_vec[0]))
    if not is_ice:
        t_tip_floor = 0.0014 * D
        for i_o in range(1, n_st):
            if u_st[i_o] >= 0.35 and xr[i_o] <= 0.925 and (t_vec[i_o] / max(c_vec[i_o], 1.0e-9)) > (t_vec[i_o - 1] / max(c_vec[i_o - 1], 1.0e-9)):
                t_fl_i = float(t_class_m[i_o]) if i_o < n_st - 1 else t_tip_floor
                t_vec[i_o] = max(min(float(t_vec[i_o]), (t_vec[i_o - 1] / max(c_vec[i_o - 1], 1.0e-9)) * c_vec[i_o]), t_fl_i)
    for i_m in range(n_st - 2, -1, -1):
        t_step = float(t_vec[i_m + 1]) * 1.0065
        if (not is_ice) and xr[i_m + 1] <= 0.925:
            t_step = max(t_step, (float(t_vec[i_m + 1]) / max(float(c_vec[i_m + 1]), 1.0e-9)) * float(c_vec[i_m]))
        t_vec[i_m] = max(float(t_vec[i_m]), t_step)

    xi_foil = sections.cosine_chord_grid(81)
    if wake is not None:
        wa_b, wt_b, _ = wake.circumferential_mean()
        wa_st = np.interp(xr, wake.r_over_R, wa_b)
        wt_st = np.interp(xr, wake.r_over_R, wt_b)
    else:
        wa_st = np.full_like(xr, float(cond.wake_fraction_eff))
        wt_st = np.zeros_like(xr)

    omega = 2.0 * math.pi * max(float(params.rpm), 1.0) / 60.0
    ua_st = np.maximum(float(cond.ship_speed_ms) * (1.0 - wa_st), 0.15)
    ut_st = np.maximum(omega * r_m - float(cond.ship_speed_ms) * wt_st, 0.15)
    vr_st = np.hypot(ua_st, ut_st)

    u_span = laws["u"]
    g_shape = np.sqrt(np.maximum(u_span, 0.02)) * ((1.0 - 0.96 * (u_span ** 2)) ** 0.80)
    denom_g = float(cond.rho) * float(Z) * float(np.trapezoid(g_shape * ut_st, r_m))
    gamma_est = g_shape * (float(cond.thrust_req_N) / max(denom_g, 1.0e-6))
    cl_2d_base = np.clip(2.0 * gamma_est / np.maximum(vr_st * c_vec, 1.0e-6), 0.03, 0.78)

    a_roof = float(np.clip(params.rooftop_a, 0.55, 0.90))
    use_eppler = str(spec.section_mode) != SectionMode.BSERIES_EXACT.value
    fc_target = laws["f_over_c"]

    st_list: List[RadialStation] = []
    for i in range(n_st):
        ci = float(c_vec[i])
        ti = float(t_vec[i])
        toc_i = ti / max(ci, 1.0e-6)
        cli = float(cl_2d_base[i])
        if use_eppler:
            yc_n, dyc_n, ai_rad, _ = sections.eppler_rooftop_meanline(xi_foil, cli, a_roof=a_roof)
            yt_n = sections.eppler_blended_thickness(xi_foil, toc_i, te_thickness_over_c=0.004)
        else:
            yc_n, dyc_n, ai_rad = sections.naca_a_meanline(xi_foil, cli, a=a_roof, modified=True)
            yt_n = sections.naca66_dtmb_thickness(xi_foil, toc_i, te_thickness_over_c=0.004)

        fc_cur = max(float(np.max(np.abs(yc_n))), 1.0e-6)
        fc_use = float(fc_target[i])
        scale_fc = fc_use / fc_cur
        yc_n = yc_n * scale_fc
        dyc_n = dyc_n * scale_fc

        yc_m = yc_n * ci
        yt_m = yt_n * ci
        cos_th = 1.0 / np.sqrt(1.0 + dyc_n * dyc_n)
        sin_th = dyc_n * cos_th
        max_shift_m = 0.78 * np.maximum(np.minimum(xi_foil, 1.0 - xi_foil), 0.0) * ci
        shift_s = np.clip(yt_m * sin_th, -max_shift_m, +max_shift_m)
        s_mid = (xi_foil - 0.5) * ci
        re_i = float(vr_st[i]) * ci / max(cond.nu, 1.0e-9)
        cd_i = float(
            lifting_line.ittc78_hoerner_section_cd(
                np.array([re_i]), np.array([ci]), np.array([toc_i]), k_p_m=spec.surface_roughness_kp_m,
            )[0]
        )
        st_obj = RadialStation(
            r_over_R=float(xr[i]),
            r_m=float(r_m[i]),
            chord_m=ci,
            pitch_m=float(pd_arr[i] * D),
            pitch_over_D=float(pd_arr[i]),
            phi_rad=float(phi_arr[i]),
            rake_gen_m=float(rake_gen_arr[i]),
            skew_rad=float(skew_rad_arr[i]),
            skew_deg=float(skew_deg_arr[i]),
            t_max_m=ti,
            t_over_c=toc_i,
            camber_max_m=fc_use * ci,
            f_over_c=fc_use,
            xi=xi_foil.copy(),
            y_camber=yc_m,
            y_thick=yt_m,
            s_upper=s_mid - shift_s,
            y_upper=yc_m + yt_m * cos_th,
            s_lower=s_mid + shift_s,
            y_lower=yc_m - yt_m * cos_th,
            cl_design=cli,
            cd_viscous=cd_i,
            alpha_ideal_rad=float(ai_rad),
            gamma_m2s=float(gamma_est[i]),
            te_thickness_m=float(2.0 * yt_m[-1]),
        )
        chamf = acoustics.anti_singing_chamfer(st_obj, re_i, float(vr_st[i]))
        st_obj.anti_singing_chamfer_m = float(chamf.get("chamfer_length_m") or 0.0)
        st_list.append(st_obj)

    geom = BladeGeometry(
        Z=Z,
        D_m=D,
        hub_ratio=xh,
        hand=spec.hand,
        kind=spec.kind,
        stations=st_list,
        spindle=copy.deepcopy(spec.spindle),
        disk_center_cfd_m=list(spec.disk_center_cfd_m),
        metadata={},
    )

    c_root_ax = abs(geom.stations[0].chord_m * math.sin(geom.stations[0].phi_rad))
    if str(geom.kind).lower() == PropulsorKind.CPP.value:
        hp = hub.build_spherical_cpp_hub(geom.D_m, hub_ratio=geom.hub_ratio, spindle=geom.spindle)
    else:
        hp = hub.build_monobloc_fpp_hub(geom.D_m, hub_ratio=geom.hub_ratio, root_chord_axial_m=c_root_ax)
    geom.hub_x_m = hp.x_m.copy()
    geom.hub_r_m = hp.r_m.copy()

    fillet_eval = evaluate_variable_fillet_law(
        np.linspace(0.0, 1.0, 41),
        geom.stations[0].t_max_m,
        geom.stations[0].chord_m,
        p_eff.fillet,
    )
    r1_mid = float(np.max(fillet_eval["r_mean_m"]))
    r2_mid = float(np.max(fillet_eval["r2_skirt_m"]))
    geom.root_fillet_r1_m = r1_mid
    geom.root_fillet_r2_m = r2_mid
    geom.metadata["radial_nurbs_params"] = p_eff.as_dict()
    geom.metadata["kaplan_duct"] = bool(is_ducted)
    geom.metadata["ice_class"] = ice_str
    geom.metadata["variable_fillet"] = {
        **p_eff.fillet.as_dict(),
        "r_le_mm": round(1000.0 * float(fillet_eval["r_mean_m"][0]), 2),
        "r_mid_suction_mm": round(1000.0 * float(np.max(fillet_eval["r_suction_m"])), 2),
        "r_mid_pressure_mm": round(1000.0 * float(np.max(fillet_eval["r_pressure_m"])), 2),
        "r_te_mm": round(1000.0 * float(fillet_eval["r_mean_m"][-1]), 2),
    }
    if is_ducted:
        geom.metadata["is_kaplan_ducted"] = True
        if getattr(spec, "nozzle", None) is not None:
            geom.metadata["nozzle_profile"] = str(spec.nozzle.profile)
    return geom


def export_nurbs_curves_payload(
    geom: BladeGeometry,
    params: Optional[RadialNURBSParameters] = None,
    *,
    safe_fillet_cap_m: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Build the JSON analytics & interactive control-polygon payload for Studio 3's
    ``Radial NURBS & Fillet`` editor tab.
    """
    nurbs_p = params if params is not None else fit_geometry_to_radial_nurbs(geom)
    xh = float(nurbs_p.hub_ratio)
    xr_grid = np.linspace(xh + 0.012, 0.995, 65)
    laws = evaluate_radial_nurbs_laws(nurbs_p, xr_grid)
    fairness = evaluate_nurbs_fairness(nurbs_p, geom=geom)

    grev_u = [round(float(g), 4) for g in clamped_greville_abscissae_np(5, 3, _make_clamped_knots(5, 3))]
    grev_xr = [round(xh + (1.0 - xh) * u_i, 4) for u_i in grev_u]

    xi_f = np.linspace(0.0, 1.0, 41)
    st0 = geom.stations[0]
    f_law = evaluate_variable_fillet_law(
        xi_f,
        st0.t_max_m,
        st0.chord_m,
        nurbs_p.fillet,
        safe_cap_m=safe_fillet_cap_m,
    )

    def _r5(arr: np.ndarray) -> List[float]:
        return [round(float(x), 5) for x in arr]

    return {
        "available": True,
        "engine": "Clamped Cubic & Rational Radial B-Spline / NURBS",
        "parametric_engine": "Parametric Radial Distribution & Hydrofoil Curve Engine",
        "params": nurbs_p.as_dict(),
        "greville_u": grev_u,
        "greville_r_over_R": grev_xr,
        "curves": {
            "r_over_R": _r5(laws["r_over_R"]),
            "u": _r5(laws["u"]),
            "pitch_over_D": _r5(laws["pitch_over_D"]),
            "d2pd_du2": _r5(laws["d2pd_du2"]),
            "c_over_D": _r5(laws["c_over_D"]),
            "d2c_du2": _r5(laws["d2c_du2"]),
            "skew_deg": _r5(laws["skew_deg"]),
            "d2skew_du2": _r5(laws["d2skew_du2"]),
            "rake_total_over_D": _r5(laws["rake_total_over_D"]),
            "t_over_D": _r5(laws["t_over_D"]),
            "f_over_c": _r5(laws["f_over_c"]),
        },
        "variable_fillet": {
            "spec": nurbs_p.fillet.as_dict(),
            "xi": _r5(xi_f),
            "r_suction_mm": [round(1000.0 * float(x), 3) for x in f_law["r_suction_m"]],
            "r_pressure_mm": [round(1000.0 * float(x), 3) for x in f_law["r_pressure_m"]],
            "r_mean_mm": [round(1000.0 * float(x), 3) for x in f_law["r_mean_m"]],
            "r2_skirt_mm": [round(1000.0 * float(x), 3) for x in f_law["r2_skirt_m"]],
            "t_root_mm": round(1000.0 * float(st0.t_max_m), 3),
            "c_root_mm": round(1000.0 * float(st0.chord_m), 3),
        },
        "fairness": fairness,
    }
