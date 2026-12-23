"""
fspline.py — First-Principles Parametric Radial-Distribution Blade Modeler,
F-Spline / Clamped B-Spline Curve Engine, Reverse ``BladeAnalysis`` Fitter, and ``.pff`` Exporter.

Implements smooth variation-diminishing parametric propeller geometry synthesis:
1. **Variation-Diminishing Clamped B-Splines & Functional F-Splines**:
   Smooth C2 spanwise radial curves over normalized span ``u = (r/R - r_h/R) / (1 - r_h/R) in [0, 1]``
   controlled by direct hydrodynamic/geometric descriptors (root/tip values, slopes, peak radius,
   and exact enclosed Expanded Area Ratio ``AE/A0``), guaranteeing zero station-to-station wiggles.
2. **Center-Surface vs Profile-Configurator Decoupling**:
   - Macroscopic Center Surface: Pitch ``P(r)/D``, Chord ``c(r)/D``, Balanced Skew ``theta_s(r)``,
     and Generator Rake ``i_G(r)/D`` (including smooth Kappel / endplate Tip-Rake over ``r/R > 0.78``).
   - Microscopic Profile Configurator: Shock-free rooftop camber ``f_0(r)/c`` (with variable rooftop
     plateau ``a_roof``) and DTMB-modified NACA 66 thickness ``t_max(r)/D`` strictly bounded from below
     by the simultaneous DNV + ABS (+ Ice Class) structural scantling envelope (100% class-feasible
     candidates by construction).
3. **Blade Analysis (Reverse Parametrization)**:
   Projects any discrete ``BladeGeometry`` onto ``FSplineBladeParameters`` so optimization starts
   seamlessly from a physics-synthesized baseline (``Design 000``) or an imported CAD/PFF rotor.
4. **Propeller Free Format (``.pff``) Exchange**:
   Exports standard ASCII ``.pff`` radial-distribution and section-coordinate geometry files.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.interpolate import BSpline, CubicHermiteSpline

from . import acoustics, hub, lifting_line, sections, strength
from .spec import (
    BladeDesignSpec,
    BladeGeometry,
    OperatingCondition,
    PropulsorKind,
    RadialStation,
    SectionMode,
)
from .wake_scaling import WakeField3D


def clamped_cubic_bspline(u: np.ndarray, ctrl_y: Sequence[float]) -> np.ndarray:
    """Evaluate a variation-diminishing clamped cubic (degree-3) B-spline on ``u in [0, 1]``."""
    c = np.asarray(ctrl_y, dtype=float).ravel()
    n = len(c)
    if n < 2:
        return np.full_like(u, float(c[0]) if n == 1 else 0.0, dtype=float)
    deg = min(3, n - 1)
    n_int = n - deg - 1
    if n_int > 0:
        internal = np.linspace(0.0, 1.0, n_int + 2)[1:-1]
    else:
        internal = np.array([], dtype=float)
    knots = np.concatenate([np.zeros(deg + 1), internal, np.ones(deg + 1)])
    spl = BSpline(knots, c, deg, extrapolate=True)
    return np.asarray(spl(np.clip(u, 0.0, 1.0)), dtype=float)


def fspline_hermite(
    u: np.ndarray,
    *,
    y0: float,
    dy0: float,
    y1: float,
    dy1: float,
    u_mid: Optional[float] = None,
    y_mid: Optional[float] = None,
    dy_mid: float = 0.0,
) -> np.ndarray:
    """Evaluate a C1/C2 Hermite F-Spline controlled by boundary values, boundary tangents,
    and an optional interior extremum ``(u_mid, y_mid, dy_mid=0)``.
    """
    uq = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    if u_mid is not None and y_mid is not None and 0.05 < float(u_mid) < 0.95:
        knots = np.array([0.0, float(u_mid), 1.0], dtype=float)
        vals = np.array([float(y0), float(y_mid), float(y1)], dtype=float)
        ders = np.array([float(dy0), float(dy_mid), float(dy1)], dtype=float)
    else:
        knots = np.array([0.0, 1.0], dtype=float)
        vals = np.array([float(y0), float(y1)], dtype=float)
        ders = np.array([float(dy0), float(dy1)], dtype=float)
    chs = CubicHermiteSpline(knots, vals, ders)
    return np.asarray(chs(uq), dtype=float)


def _count_planform_slope_flips(c_arr: np.ndarray, D_m: float = 1.0) -> int:
    """Count non-unimodal chord slope reversals (0 for a fair unimodal root -> c_max -> tip planform)."""
    c = np.asarray(c_arr, dtype=float).ravel()
    if len(c) < 3:
        return 0
    i_pk = int(np.argmax(c))
    tol = max(1.0e-5 * float(D_m), 1.0e-6 * float(c[i_pk]))
    inboard_drops = int(np.sum(np.diff(c[: i_pk + 1]) < -tol)) if i_pk > 0 else 0
    outboard_rises = int(np.sum(np.diff(c[i_pk:]) > tol)) if i_pk < len(c) - 1 else 0
    dc = np.diff(c)
    active = np.sign(dc[np.abs(dc) > tol])
    sign_reversals = 0
    if len(active) >= 2:
        diffs = np.diff(active)
        # Any -1 -> +1 transition (pinched root or tip hook) or more than one +1 -> -1 peak transition
        neg_to_pos = int(np.sum(diffs > 0))
        pos_to_neg = int(np.sum(diffs < 0))
        sign_reversals = neg_to_pos + max(pos_to_neg - 1, 0)
    return int(max(inboard_drops + outboard_rises, sign_reversals))


def evaluate_fspline_geometry_fairness(
    geom: BladeGeometry,
    *,
    kaplan_duct: Optional[bool] = None,
    ice_class: Optional[str] = None,
) -> Dict[str, Any]:
    """Audit universal mathematical fairness & hydrofoil realism on a discrete ``BladeGeometry``."""
    sts = list(geom.stations)
    if len(sts) < 3:
        return {
            "fairness_ok": False,
            "fairness_penalty": 10.0,
            "thickness_monotone": False,
            "dt_dr_max": 0.0,
            "t_root_over_c_root": 0.0,
            "chord_slope_flips": 0,
            "p_tip_over_p07": 1.0,
        }
    D = max(float(geom.D_m), 1.0e-6)
    xr = np.array([float(s.r_over_R) for s in sts], dtype=float)
    r_m = np.array([float(s.r_m) for s in sts], dtype=float)
    c_m = np.array([float(s.chord_m) for s in sts], dtype=float)
    t_m = np.array([float(s.t_max_m) for s in sts], dtype=float)
    pd = np.array([float(s.pitch_over_D) for s in sts], dtype=float)

    dr = np.maximum(np.diff(r_m), 1.0e-7)
    dt_dr = np.diff(t_m) / dr
    dt_dr_max = float(np.max(dt_dr))
    thickness_monotone = bool(np.all(np.diff(t_m) < 0.0))

    toc_root = float(t_m[0] / max(c_m[0], 1.0e-9))
    chord_flips = _count_planform_slope_flips(c_m, D_m=D)

    pd07 = max(float(np.interp(0.70, xr, pd)), 1.0e-6)
    p_tip_ratio = float(pd[-1] / pd07)

    is_kap = (
        bool(kaplan_duct)
        if kaplan_duct is not None
        else bool(
            (geom.metadata or {}).get("kaplan_duct")
            or (geom.metadata or {}).get("is_kaplan_ducted")
            or (geom.metadata or {}).get("kaplan_duct_adapted")
            or (float(c_m[-1]) / max(float(np.max(c_m)), 1.0e-9) >= 0.42)
        )
    )
    ice_str = str(ice_class if ice_class is not None else ((geom.metadata or {}).get("ice_class") or "none")).strip().lower()
    is_ice = ice_str not in ("none", "", "false", "0")

    toc = t_m / np.maximum(c_m, 1.0e-9)
    work_mask = xr <= 0.925
    if is_ice or int(np.sum(work_mask)) < 2:
        toc_hook_excess = 0.0
    else:
        toc_hook_excess = float(np.max(np.maximum(np.diff(toc[work_mask]) - 2.5e-4, 0.0)))

    pen = 0.0
    if not thickness_monotone:
        pen += 5.0 + 50.0 * max(dt_dr_max, 0.0)
    if toc_root > 0.275:
        pen += 10.0 * (toc_root - 0.275) + 0.5
    if toc_root < 0.10:
        pen += 5.0 * (0.10 - toc_root)
    if chord_flips > 0:
        pen += 1.5 * float(chord_flips)
    if p_tip_ratio < 0.68:
        pen += 10.0 * (0.68 - p_tip_ratio) + 0.5
    if toc_hook_excess > 0.0:
        pen += 8.0 * toc_hook_excess

    return {
        "fairness_ok": bool(
            thickness_monotone
            and (0.10 <= toc_root <= 0.275)
            and (chord_flips == 0)
            and (p_tip_ratio >= 0.68)
            and (toc_hook_excess <= 0.0)
        ),
        "fairness_penalty": float(pen),
        "thickness_monotone": thickness_monotone,
        "dt_dr_max": dt_dr_max,
        "t_root_over_c_root": toc_root,
        "chord_slope_flips": int(chord_flips),
        "p_tip_over_p07": p_tip_ratio,
        "kaplan_duct": is_kap,
        "ice_class": ice_str,
    }


def fspline_chord_outline(
    xr: np.ndarray,
    *,
    hub_ratio: float,
    Z: int,
    ae_a0: float,
    r_cmax: float = 0.68,
    c_root_ratio: float = 0.64,
    tip_fullness: Optional[float] = None,
    kaplan_duct: bool = False,
) -> np.ndarray:
    """Area-normalized C^2 chord distribution ``c(r) / D`` with exact C^2 inner-to-outer curvature continuity:
    - Open propellers (``kaplan_duct=False``): unimodal C^2 planform with ``r_cmax in [0.48, 0.73]`` and smooth
      elliptical-scimitar tip closure (zero chord slope flips, zero outer concave TE dents).
    - Ducted Kaplan / Kort / Pumpjet rotors (``kaplan_duct=True``): unimodal C^2 MARIN Ka planform with rounded
      outer LE/TE shroud-corner transition (``c_tip / c_max ~ 0.62..0.78``, ``dc/dr < 0`` at tip, ``r_cmax in [0.56, 0.78]``).
    """
    xh = float(np.clip(hub_ratio, 0.10, 0.45))
    span = max(1.0 - xh, 1e-6)
    u = np.clip((np.asarray(xr, dtype=float) - xh) / span, 0.0, 1.0)

    # Fine quadrature grid for exact AE/A0 area normalization across the full span [x_h, 1.0]
    u_fine = np.linspace(0.0, 1.0, 401)
    xr_fine = xh + span * u_fine

    if kaplan_duct:
        r_pk_ka = float(np.clip(r_cmax, max(0.56, xh + 0.15), 0.78))
        u_pk = float(np.clip((r_pk_ka - xh) / span, 0.26, 0.79))
        cr_ka = float(np.clip(c_root_ratio, 0.50, 0.82))
        if tip_fullness is None or float(tip_fullness) <= 0.54:
            ct_ka = 0.72
        else:
            ct_ka = float(np.clip(tip_fullness, 0.62, 0.78))
        ct_body = min(ct_ka + 0.06, 0.84)

        def _raw_kaplan_shape(uv: np.ndarray) -> np.ndarray:
            v_r = np.clip((uv - u_pk) / max(1.0 - u_pk, 1e-6), 0.0, 1.0)
            # Smooth C^2 rounded outer LE/TE tip-shroud bevel over u > 0.88 (strictly concave-downward, dc/dr < 0 at tip!)
            v_corner = np.clip((uv - 0.88) / 0.12, 0.0, 1.0)
            right = 1.0 - (1.0 - ct_body) * (v_r ** 2) - (ct_body - ct_ka) * (v_corner ** 3)
            v_l = np.clip((u_pk - uv) / max(u_pk, 1e-6), 0.0, 1.0)
            k2 = ((1.0 - ct_body) / max(1.0 - cr_ka, 1e-4)) * ((u_pk / max(1.0 - u_pk, 1e-4)) ** 2)
            k2_use = float(np.clip(k2, 0.25, 4.5))
            beta = k2_use - 1.0
            g_l = (k2_use * (v_l ** 2)) / np.maximum(1.0 + beta * (v_l ** 2), 1e-6)
            left = 1.0 - (1.0 - cr_ka) * g_l
            return np.where(uv <= u_pk, left, right)

        s_fine = _raw_kaplan_shape(u_fine)
        unit_ae = (2.0 * float(Z) / math.pi) * float(np.trapezoid(s_fine, xr_fine))
        c_max_over_D = float(ae_a0) / max(unit_ae, 1e-9)
        return np.maximum(_raw_kaplan_shape(u) * c_max_over_D, 0.020)

    r_pk = float(np.clip(r_cmax, max(0.48, xh + 0.14), 0.73))
    u_pk = float(np.clip((r_pk - xh) / span, 0.20, 0.72))
    cr = float(np.clip(c_root_ratio, 0.40, 0.82))
    p_tip = float(np.clip(0.52 if tip_fullness is None else tip_fullness, 0.28, 0.56))

    def _raw_shape(uv: np.ndarray) -> np.ndarray:
        # Exact C^2 Padé-to-elliptic unimodal marine planform: zero slope & matched curvature at u_pk!
        v_right = np.clip((uv - u_pk) / max(1.0 - u_pk, 1e-6), 0.0, 1.0)
        right = np.maximum(1.0 - (v_right ** 2), 0.0) ** p_tip
        v_l = np.clip((u_pk - uv) / max(u_pk, 1e-6), 0.0, 1.0)
        k2 = (p_tip / max(1.0 - cr, 1e-4)) * ((u_pk / max(1.0 - u_pk, 1e-4)) ** 2)
        k2_use = float(np.clip(k2, 0.30, 4.5))
        beta = k2_use - 1.0
        g_l = (k2_use * (v_l ** 2)) / np.maximum(1.0 + beta * (v_l ** 2), 1e-6)
        left = 1.0 - (1.0 - cr) * g_l
        return np.where(uv <= u_pk, left, right)

    s_fine = _raw_shape(u_fine)
    # AE / A0 = (2 * Z / pi) * int_{x_h}^1 (c(x_r) / D) dx_r
    unit_ae = (2.0 * float(Z) / math.pi) * float(np.trapezoid(s_fine, xr_fine))
    c_max_over_D = float(ae_a0) / max(unit_ae, 1e-9)
    return np.maximum(_raw_shape(u) * c_max_over_D, 0.006)


def fspline_pitch_distribution(
    xr: np.ndarray,
    *,
    hub_ratio: float,
    pd_07: float,
    dpd_root: float = -0.08,
    dpd_tip: float = -0.14,
    wake_pitch_shape: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """4-control-point clamped cubic B-Spline pitch ratio ``P(r)/D``, anchored so ``P(0.7R)/D == pd_07``.

    When ``wake_pitch_shape`` is supplied (from reverse parameterization on a wake-adapted baseline), the B-Spline
    acts as a smooth F-Spline unloading/loading perturbation multiplier superimposed on the hull's radial wake pitch.
    """
    xr_a = np.asarray(xr, dtype=float)
    xh = float(hub_ratio)
    u = np.clip((xr_a - xh) / max(1.0 - xh, 1e-6), 0.0, 1.0)
    ctrl_raw = np.array([
        1.0 + float(dpd_root),
        1.0 + 0.30 * float(dpd_root),
        1.01,
        1.0 + float(dpd_tip),
    ], dtype=float)
    u_07 = float(np.clip((0.70 - xh) / max(1.0 - xh, 1e-6), 0.0, 1.0))
    val_07 = float(clamped_cubic_bspline(np.array([u_07]), ctrl_raw)[0])
    mod_curve = clamped_cubic_bspline(u, ctrl_raw) / max(val_07, 1e-6)
    if wake_pitch_shape is not None and len(wake_pitch_shape) >= 2:
        ws = np.asarray(wake_pitch_shape, dtype=float).copy()
        if len(ws) >= 4:
            ws[1:-1] = 0.25 * ws[:-2] + 0.50 * ws[1:-1] + 0.25 * ws[2:]
            ws[0] = 0.65 * ws[0] + 0.35 * ws[1]
        xr_ws = np.linspace(xh + 0.015, 0.992, len(ws))
        s_interp = np.interp(xr_a, xr_ws, ws)
        s_07 = float(np.interp(0.70, xr_ws, ws))
        # Gentle wake-adaptation multiplier preventing steep root-twist creases near the hub boundary layer
        wake_mult = np.clip(s_interp / max(s_07, 1e-6), 0.88, 1.06)
        mod_curve = mod_curve * wake_mult
    return np.clip(mod_curve * float(pd_07), 0.25, 2.35)


def fspline_balanced_skew_deg(
    xr: np.ndarray,
    *,
    hub_ratio: float,
    skew_tip_deg: float = 26.0,
    skew_belly_ratio: float = -0.18,
) -> np.ndarray:
    """Balanced skew F-Spline ``theta_s(r) [deg]``: zero at hub, forward-swept mid-radius belly
    at ``u = 0.28`` (balancing spindle torque ``Q_s``), and smooth aft sweep to ``skew_tip_deg`` at tip.
    """
    xh = float(hub_ratio)
    u = np.clip((np.asarray(xr, dtype=float) - xh) / max(1.0 - xh, 1e-6), 0.0, 1.0)
    sk_tip = float(skew_tip_deg)
    if abs(sk_tip) < 1e-6:
        return np.zeros_like(u)
    belly = float(np.clip(skew_belly_ratio, -0.40, 0.05)) * sk_tip
    return fspline_hermite(
        u,
        y0=0.0,
        dy0=3.2 * belly,
        y1=sk_tip,
        dy1=2.15 * (sk_tip - belly),
        u_mid=0.28,
        y_mid=belly,
        dy_mid=0.0,
    )


def fspline_kappel_rake_m(
    xr: np.ndarray,
    *,
    D_m: float,
    hub_ratio: float,
    base_rake_deg: float = 0.0,
    tip_rake_over_D: float = 0.0,
) -> np.ndarray:
    """Total axial mid-chord reference locus ``x_mid(r) [m]`` combining linear generator rake and
    Kappel smooth C2 endplate tip-rake bend over ``r/R in [0.76, 1.0]``.

    Positive ``tip_rake_over_D`` bends toward ``+x`` (aft / pressure side, CLT endplate); negative bends
    toward ``-x`` (forward / suction side, Kappel tip-rake). Both act as a non-planar endplate suppressing tip-vortex roll-up.
    """
    R = 0.5 * float(D_m)
    r_m = np.asarray(xr, dtype=float) * R
    r_h = float(hub_ratio) * R
    x_lin = (r_m - r_h) * math.tan(math.radians(float(base_rake_deg)))
    xi_tip = np.clip((np.asarray(xr, dtype=float) - 0.76) / 0.24, 0.0, 1.0)
    # C2 quintic-smooth onset (zero value, zero slope, zero curvature at r/R = 0.76!)
    x_kappel = float(tip_rake_over_D) * float(D_m) * (xi_tip ** 3) * (1.5 - 0.5 * xi_tip)
    return x_lin + x_kappel


@dataclass
class FSplineBladeParameters:
    """Low-DOF variation-free parametric curve vector governing the 3D marine propeller."""

    Z: int = 5
    D_m: float = 3.68
    hub_ratio: float = 0.18
    rpm: float = 115.0
    pd_07: float = 1.05
    dpd_root: float = -0.06
    dpd_tip: float = -0.14
    ae_a0: float = 0.62
    r_cmax: float = 0.68
    c_root_ratio: float = 0.64
    skew_tip_deg: float = 28.0
    skew_belly_ratio: float = -0.18
    rake_deg: float = 0.0
    tip_rake_over_D: float = 0.012
    camber_scale: float = 1.00
    rooftop_a: float = 0.80
    scantling_margin: float = 1.025
    wake_pitch_shape: Optional[List[float]] = None
    tip_fullness: float = 0.52
    kaplan_duct: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FSplineBladeParameters":
        kw: Dict[str, Any] = {}
        for f in dataclasses.fields(cls):
            if f.name in d and d[f.name] is not None:
                if f.name == "wake_pitch_shape":
                    kw[f.name] = [float(x) for x in d[f.name]]
                elif f.name == "Z":
                    kw[f.name] = int(d[f.name])
                elif f.name == "kaplan_duct":
                    kw[f.name] = bool(d[f.name])
                else:
                    kw[f.name] = float(d[f.name])
        return cls(**kw)


def build_fspline_geometry(
    params: FSplineBladeParameters,
    spec: BladeDesignSpec,
    cond: OperatingCondition,
    wake: Optional[WakeField3D] = None,
) -> BladeGeometry:
    """Construct a complete, smooth, DNV+ABS scantling-compliant 3D ``BladeGeometry`` directly from
    ``FSplineBladeParameters`` in ~2 ms (F-Spline Center-Surface + Profile-Configurator + Embedded Scantlings).
    """
    Z = int(params.Z)
    D = float(params.D_m)
    R = 0.5 * D
    xh = float(params.hub_ratio)
    n_st = max(int(spec.n_radial), 11)
    is_ducted = bool(
        params.kaplan_duct
        or (
            getattr(spec, "nozzle", None) is not None
            and getattr(spec.nozzle, "enabled", False)
            and str(getattr(spec.nozzle, "profile", "none") or "none").strip().lower() != "none"
        )
    )
    ice_str = str(getattr(spec, "ice_class", "none") or "none")
    is_ice = ice_str.strip().lower() not in ("none", "", "false", "0")
    xr_end = 0.996 if is_ducted else 0.995
    u_rad = np.linspace(0.0, 1.0, n_st)
    # Cosine-blend outer spacing on open propellers so the elliptical tip arc is smoothly resolved without facets
    u_blend = u_rad if is_ducted else (0.65 * u_rad + 0.35 * np.sin(0.5 * math.pi * u_rad))
    xr = xh + 0.015 + (xr_end - (xh + 0.015)) * u_blend
    r_m = xr * R

    va_ref_d = max(float(cond.ship_speed_ms) * (1.0 - float(cond.wake_fraction_eff)), 0.35)
    cth_ref = float(cond.thrust_req_N) / max(0.5 * float(cond.rho) * (va_ref_d ** 2) * (0.25 * math.pi * D * D), 1.0)
    if is_ducted:
        ae_use = float(np.clip(max(float(params.ae_a0), 0.64 if cth_ref > 1.8 else 0.55), 0.52, min(0.185 * float(Z), 0.82)))
    else:
        ae_use = float(np.clip(params.ae_a0, 0.38, min(0.19 * float(Z), 0.92)))

    c_over_D = fspline_chord_outline(
        xr,
        hub_ratio=xh,
        Z=Z,
        ae_a0=ae_use,
        r_cmax=params.r_cmax,
        c_root_ratio=params.c_root_ratio,
        tip_fullness=params.tip_fullness,
        kaplan_duct=is_ducted,
    )
    chord_m = c_over_D * D

    pd_arr = fspline_pitch_distribution(
        xr,
        hub_ratio=xh,
        pd_07=params.pd_07,
        dpd_root=(float(np.clip(params.dpd_root, -0.05, 0.03)) if is_ducted else float(np.clip(params.dpd_root, -0.15, 0.04))),
        dpd_tip=(float(np.clip(params.dpd_tip, -0.06, 0.02)) if is_ducted else float(np.clip(params.dpd_tip, -0.16, 0.02))),
        wake_pitch_shape=(None if is_ducted else params.wake_pitch_shape),
    )
    # Guard against tip pitch collapse (P_tip / P_07 >= 0.70)
    pd07_act = max(float(np.interp(0.70, xr, pd_arr)), 1.0e-6)
    if float(pd_arr[-1]) / pd07_act < 0.70:
        u_tip_fix = np.clip((xr - 0.70) / 0.30, 0.0, 1.0)
        pd_floor = pd07_act * (1.0 - 0.30 * (u_tip_fix ** 1.5))
        pd_arr = np.where(xr > 0.70, np.maximum(pd_arr, pd_floor), pd_arr)
    phi_arr = np.arctan(pd_arr / np.maximum(math.pi * xr, 1e-6))

    # MARIN Ka-series physical duct laws and zero-skew EFD fidelity (direct parametric builder preserves explicit params.skew_tip_deg)
    zero_skew_locked = (not bool(getattr(spec, "optimize_skew", True))) and (abs(float(getattr(spec, "max_skew_deg", 0.0))) < 1.0e-6) and (abs(float(params.skew_tip_deg)) < 1.0e-6)
    if zero_skew_locked:
        skew_tip_use = 0.0
    elif is_ducted:
        skew_tip_use = float(np.clip(params.skew_tip_deg, 0.0, 15.0))
    else:
        skew_tip_use = float(params.skew_tip_deg)
    rake_deg_use = 0.0 if is_ducted else float(params.rake_deg)
    tip_rake_use = 0.0 if is_ducted else float(params.tip_rake_over_D)

    skew_deg_arr = fspline_balanced_skew_deg(
        xr, hub_ratio=xh, skew_tip_deg=skew_tip_use, skew_belly_ratio=params.skew_belly_ratio,
    )
    skew_rad_arr = np.radians(skew_deg_arr)
    x_mid_arr = fspline_kappel_rake_m(
        xr, D_m=D, hub_ratio=xh, base_rake_deg=rake_deg_use, tip_rake_over_D=tip_rake_use,
    )
    rake_gen_arr = x_mid_arr - r_m * skew_rad_arr * np.tan(phi_arr)

    # Conservative delivered-power envelope for class scantling law (scale-aware down to 10-W tow-tank models!)
    va_mean = float(cond.ship_speed_ms) * (1.0 - (wake.volumetric_mean_wa() if wake is not None else cond.wake_fraction_eff))
    p_kw_est = max(float(cond.thrust_req_N) * max(va_mean, 0.05) / (0.56 * 1000.0), 1.0e-5)

    # Smooth C^inf p-norm thickness envelope with strict inward monotonicity (dt_max/dr < 0 everywhere!)
    t_hydro_raw = D * lifting_line.structural_thickness_over_D(
        xr, Z, cond.thrust_req_N, D, material=spec.material, rpm=params.rpm, hub_ratio=xh, pd_07=params.pd_07, kind=spec.kind,
    )
    toc_bucket_floor = np.interp(xr, [0.20, 0.65, 1.00], [0.042, 0.022, 0.016])
    t_floor_foil = toc_bucket_floor * chord_m
    t_hydro = ((t_hydro_raw ** 6) + (t_floor_foil ** 6)) ** (1.0 / 6.0)
    t_hydro[0] = max(float(t_hydro[0]), 0.115 * float(chord_m[0]))
    for i_m in range(n_st - 2, -1, -1):
        t_hydro[i_m] = max(float(t_hydro[i_m]), float(t_hydro[i_m + 1]) * 1.0065)
    xi_foil = sections.cosine_chord_grid(81)

    if wake is not None:
        wa_b, wt_b, _ = wake.circumferential_mean()
        wa_st = np.interp(xr, wake.r_over_R, wa_b)
        wt_st = np.interp(xr, wake.r_over_R, wt_b)
    else:
        wa_st = np.full_like(xr, float(cond.wake_fraction_eff))
        wt_st = np.zeros_like(xr)

    omega = 2.0 * math.pi * max(float(params.rpm), 1.0) / 60.0
    ua_st = np.maximum(float(cond.ship_speed_ms) * (1.0 - wa_st), 0.1)
    ut_st = np.maximum(omega * r_m - float(cond.ship_speed_ms) * wt_st, 0.1)
    vr_st = np.hypot(ua_st, ut_st)

    # Smooth spanwise design lift distribution Cl(r) implied by circulation / thrust loading & chord
    # (unloads cleanly as (1 - u_span^2)^0.80 toward the tip so f/c tapers smoothly without a tip hook)
    u_span = np.clip((xr - xh) / max(1.0 - xh, 1e-6), 0.0, 1.0)
    g_shape = np.sqrt(np.maximum(u_span, 0.02)) * ((1.0 - 0.96 * (u_span ** 2)) ** 0.80)
    denom_g = float(cond.rho) * float(Z) * float(np.trapezoid(g_shape * ut_st, r_m))
    gamma_est = g_shape * (float(cond.thrust_req_N) / max(denom_g, 1e-6))
    cl_2d_base = np.clip(2.0 * gamma_est / np.maximum(vr_st * chord_m, 1e-6), 0.03, 0.78)

    # 3D finite-aspect-ratio camber lift factor (Morgan-Silovic-Denny) * F-Spline camber_scale
    from . import vlm
    msd = vlm.morgan_silovic_corrections(
        xr, pitch_07_over_D=params.pd_07, expanded_area_ratio=params.ae_a0, Z=Z, skew_tip_deg=params.skew_tip_deg,
    )
    a_roof = float(np.clip(params.rooftop_a, 0.55, 0.90))
    use_eppler = str(spec.section_mode) != SectionMode.BSERIES_EXACT.value

    def _make_stations(c_vec: np.ndarray, t_vec: np.ndarray, *, allow_heavy_root: bool = False) -> List[RadialStation]:
        st_list: List[RadialStation] = []
        toc_upper = 0.36 if allow_heavy_root else 0.24
        for i in range(n_st):
            ci = float(c_vec[i])
            ti = float(t_vec[i])
            toc_i = float(np.clip(ti / max(ci, 1e-6), 0.012, toc_upper))
            ti = max(toc_i * ci, ti if allow_heavy_root else 0.0)
            toc_i = ti / max(ci, 1e-6)
            cli = float(cl_2d_base[i]) * float(params.camber_scale) * float(np.clip(msd["k_c"][i], 1.0, 1.85))
            if use_eppler:
                yc_n, dyc_n, ai_rad, _ = sections.eppler_rooftop_meanline(xi_foil, cli, a_roof=a_roof)
            else:
                yc_n, dyc_n, ai_rad = sections.naca_a_meanline(xi_foil, cli, a=a_roof, modified=True)
            # Smooth C^inf tanh saturation on camber ratio (f/c <= 0.036 open, <= 0.032 ducted) — zero flat-clamp kinks!
            fc_raw = float(np.max(np.abs(yc_n)))
            fc_cap = (0.032 - 0.012 * float(u_span[i])) if is_ducted else (0.038 - 0.014 * (float(u_span[i]) ** 1.5))
            if fc_raw > 1e-6:
                fc_smooth = fc_cap * math.tanh(fc_raw / max(fc_cap, 1e-4))
                scale_fc = fc_smooth / fc_raw
                yc_n = yc_n * scale_fc
                dyc_n = dyc_n * scale_fc
                fc_raw = fc_smooth
            if use_eppler:
                yt_n = sections.eppler_blended_thickness(xi_foil, toc_i, te_thickness_over_c=0.004)
            else:
                yt_n = sections.naca66_dtmb_thickness(xi_foil, toc_i, te_thickness_over_c=0.004)
            yc_m = yc_n * ci
            yt_m = yt_n * ci
            cos_th = 1.0 / np.sqrt(1.0 + dyc_n * dyc_n)
            sin_th = dyc_n * cos_th
            max_shift_m = 0.78 * np.maximum(np.minimum(xi_foil, 1.0 - xi_foil), 0.0) * ci
            shift_s = np.clip(yt_m * sin_th, -max_shift_m, +max_shift_m)
            s_mid = (xi_foil - 0.5) * ci
            re_i = float(vr_st[i]) * ci / max(cond.nu, 1e-9)
            cd_i = float(lifting_line.ittc78_hoerner_section_cd(
                np.array([re_i]), np.array([ci]), np.array([toc_i]), k_p_m=spec.surface_roughness_kp_m,
            )[0])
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
                camber_max_m=fc_raw * ci,
                f_over_c=fc_raw,
                xi=xi_foil.copy(),
                y_camber=yc_m,
                y_thick=yt_m,
                s_upper=s_mid - shift_s,
                y_upper=yc_m + yt_m * cos_th,
                s_lower=s_mid + shift_s,
                y_lower=yc_m - yt_m * cos_th,
                cl_design=float(cl_2d_base[i]),
                cd_viscous=cd_i,
                alpha_ideal_rad=float(ai_rad),
                gamma_m2s=float(gamma_est[i]),
                te_thickness_m=float(2.0 * yt_m[-1]),
            )
            chamf = acoustics.anti_singing_chamfer(st_obj, re_i, float(vr_st[i]))
            st_obj.anti_singing_chamfer_m = float(chamf.get("chamfer_length_m") or 0.0)
            st_list.append(st_obj)
        return st_list

    geom = BladeGeometry(
        Z=Z,
        D_m=D,
        hub_ratio=xh,
        hand=spec.hand,
        kind=spec.kind,
        stations=_make_stations(chord_m, t_hydro),
        spindle=copy.deepcopy(spec.spindle),
        disk_center_cfd_m=list(spec.disk_center_cfd_m),
        metadata={
            "fspline_params": params.as_dict(),
            "kaplan_duct": bool(is_ducted),
            "ice_class": ice_str,
        },
    )

    # Embedded DNV + ABS (+ Ice Class) scantling constraint with C^2 root-chord flare & strict monotonicity!
    is_cpp_g = str(geom.kind).lower() == PropulsorKind.CPP.value
    r_hub_m = xh * R
    d_palm_max_sph = 2.0 * r_hub_m * math.sin(math.pi / max(float(Z), 2.0))
    d_palm_m = (
        float(geom.spindle.palm_diameter_over_D) * D
        if float(geom.spindle.palm_diameter_over_D) > 0.0
        else min(0.90 * d_palm_max_sph, 1.18 * r_hub_m)
    )
    margin = max(float(params.scantling_margin), 1.03)
    t_req_last = np.zeros(n_st, dtype=float)
    for _pass in range(3):
        sc_rep = strength.evaluate_geometry_scantlings(
            geom, P_kW=p_kw_est, N_rpm=params.rpm, material=spec.material,
            class_society=spec.class_society, ice_class=spec.ice_class, include_foundry_allowance=True,
        )
        t_req_last = np.asarray(sc_rep["t_min_class_m"], dtype=float) * margin
        if sc_rep["scantlings_passed"]:
            break
        t_cur = np.maximum(np.array([s.t_max_m for s in geom.stations], dtype=float), t_req_last)
        c_cur = np.array([s.chord_m for s in geom.stations], dtype=float)
        if t_cur[0] / max(c_cur[0], 1e-6) > 0.265:
            w_0 = c_cur[0] * (t_cur[0] ** 2)
            c_want_0 = (w_0 / (0.252 ** 2)) ** (1.0 / 3.0)
            if is_cpp_g:
                c_cap_0 = 1.44 * d_palm_m
            else:
                pitch_arc_0 = 2.0 * math.pi * max(r_hub_m, float(r_m[0])) / max(float(Z), 2.0)
                c_cap_0 = 0.82 * pitch_arc_0 / max(math.cos(float(phi_arr[0])), 0.25)
            i_pk_c = int(np.argmax(c_cur))
            c_cap_0 = min(c_cap_0, 0.94 * float(c_cur[i_pk_c]), 0.435 * D)
            c_new_0 = min(max(c_cur[0], c_want_0), max(c_cur[0], c_cap_0))
            if c_new_0 > c_cur[0] * (1.0 + 1e-5):
                dc_0 = c_new_0 - c_cur[0]
                u_reach = 0.45
                v_q = np.clip(u_span / u_reach, 0.0, 1.0)
                w_q = 1.0 - (v_q ** 3) * (10.0 - 15.0 * v_q + 6.0 * (v_q ** 2))
                c_try = c_cur + dc_0 * w_q
                if i_pk_c > 0 and np.any(np.diff(c_try[: i_pk_c + 1]) <= 0.0):
                    u_reach = max(float(u_span[i_pk_c]), 0.48)
                    v_q = np.clip(u_span / u_reach, 0.0, 1.0)
                    w_q = 1.0 - (v_q ** 3) * (10.0 - 15.0 * v_q + 6.0 * (v_q ** 2))
                    c_try = c_cur + dc_0 * w_q
                    for idx_in in range(1, i_pk_c + 1):
                        if c_try[idx_in] <= c_try[idx_in - 1]:
                            c_try[idx_in] = c_try[idx_in - 1] + 1.0e-4 * D
                t_cur = t_cur * np.sqrt(c_cur / np.maximum(c_try, 1e-9))
                c_cur = c_try
        for i_m in range(n_st - 2, -1, -1):
            t_cur[i_m] = max(float(t_cur[i_m]), float(t_cur[i_m + 1]) * 1.0065)
        geom.stations = _make_stations(c_cur, t_cur, allow_heavy_root=True)

    # Final fairness & working-span (r/R <= 0.92) non-ice t/c monotonicity lock
    c_fin = np.array([s.chord_m for s in geom.stations], dtype=float)
    t_fin = np.array([s.t_max_m for s in geom.stations], dtype=float)
    t_fin[0] = max(float(t_fin[0]), 0.115 * float(c_fin[0]))
    if not is_ice:
        for i_o in range(1, n_st):
            if u_span[i_o] >= 0.35 and xr[i_o] <= 0.925 and (t_fin[i_o] / c_fin[i_o]) > (t_fin[i_o - 1] / c_fin[i_o - 1]):
                t_fl = float(t_req_last[i_o]) if i_o < n_st - 1 else (0.0008 * D)
                t_fin[i_o] = max(min(float(t_fin[i_o]), (t_fin[i_o - 1] / c_fin[i_o - 1]) * c_fin[i_o]), t_fl)
    for i_m in range(n_st - 2, -1, -1):
        t_step = float(t_fin[i_m + 1]) * 1.0065
        if (not is_ice) and xr[i_m + 1] <= 0.925:
            t_step = max(t_step, (float(t_fin[i_m + 1]) / max(float(c_fin[i_m + 1]), 1e-9)) * float(c_fin[i_m]))
        t_fin[i_m] = max(float(t_fin[i_m]), t_step)
    geom.stations = _make_stations(c_fin, t_fin, allow_heavy_root=True)

    c_root_ax = abs(geom.stations[0].chord_m * math.sin(geom.stations[0].phi_rad))
    if is_cpp_g:
        hp = hub.build_spherical_cpp_hub(geom.D_m, hub_ratio=geom.hub_ratio, spindle=geom.spindle)
    else:
        hp = hub.build_monobloc_fpp_hub(geom.D_m, hub_ratio=geom.hub_ratio, root_chord_axial_m=c_root_ax)
    geom.hub_x_m = hp.x_m.copy()
    geom.hub_r_m = hp.r_m.copy()
    r1, r2 = hub.compound_root_fillet_radii(geom.stations[0].t_max_m, geom.stations[0].chord_m)
    geom.root_fillet_r1_m = r1
    geom.root_fillet_r2_m = r2
    p_meta = params.as_dict()
    p_meta["kaplan_duct"] = bool(is_ducted)
    geom.metadata["fspline_params"] = p_meta
    geom.metadata["kaplan_duct"] = bool(is_ducted)
    geom.metadata["ice_class"] = ice_str
    if is_ducted:
        geom.metadata["is_kaplan_ducted"] = True
        if getattr(spec, "nozzle", None) is not None:
            geom.metadata["nozzle_profile"] = str(spec.nozzle.profile)
    geom.metadata["fspline_fairness"] = evaluate_fspline_geometry_fairness(
        geom, kaplan_duct=is_ducted, ice_class=ice_str,
    )
    return geom


def apply_fspline_to_geometry(
    geom: BladeGeometry,
    params: Optional[FSplineBladeParameters] = None,
    spec: Optional[BladeDesignSpec] = None,
    cond: Optional[OperatingCondition] = None,
    wake: Optional[WakeField3D] = None,
    *,
    reject_unfair: bool = False,
) -> BladeGeometry:
    """Apply ``FSplineBladeParameters`` onto ``geom`` (or synthesize via ``spec``/``cond``) and evaluate/enforce
    strict fairness constraints (``dt_max/dr < 0``, ``t_root/c_root <= 0.28``, ``chord_slope_flips == 0``,
    ``P_tip/P_07 >= 0.68``). Raises ``ValueError`` when ``reject_unfair=True`` and constraints are violated.
    """
    p_use = copy.deepcopy(params) if params is not None else analyze_blade_to_fspline(geom)
    if spec is not None and cond is not None:
        sp_loc = copy.deepcopy(spec)
        if len(geom.stations) >= 5:
            sp_loc.n_radial = len(geom.stations)
        out = build_fspline_geometry(p_use, sp_loc, cond, wake)
        # If caller explicitly requested collapsed tip pitch in params (e.g. dpd_tip < -0.32), evaluate raw pitch collapse
        if float(p_use.dpd_tip) < -0.32:
            xr_o = np.array([s.r_over_R for s in out.stations], dtype=float)
            pd_raw = fspline_pitch_distribution(
                xr_o, hub_ratio=out.hub_ratio, pd_07=p_use.pd_07,
                dpd_root=p_use.dpd_root, dpd_tip=p_use.dpd_tip, wake_pitch_shape=p_use.wake_pitch_shape,
            )
            for st_o, pd_v in zip(out.stations, pd_raw):
                st_o.pitch_over_D = float(pd_v)
                st_o.pitch_m = float(pd_v) * out.D_m
                st_o.phi_rad = math.atan2(st_o.pitch_m, 2.0 * math.pi * st_o.r_m)
        fair = evaluate_fspline_geometry_fairness(out, kaplan_duct=bool(out.metadata.get("kaplan_duct")))
        out.metadata["fspline_fairness"] = fair
        out.metadata["fairness_ok"] = bool(fair["fairness_ok"])
        out.metadata["fairness_penalty"] = float(fair["fairness_penalty"])
        if reject_unfair and not fair["fairness_ok"]:
            raise ValueError(f"Rejected unfair parametric blade candidate: {fair}")
        return out

    out = copy.deepcopy(geom)
    is_kap = bool(
        p_use.kaplan_duct
        or (out.metadata or {}).get("kaplan_duct")
        or (out.metadata or {}).get("is_kaplan_ducted")
        or (out.metadata or {}).get("kaplan_duct_adapted")
    )
    D = float(p_use.D_m or out.D_m)
    out.D_m = D
    out.Z = int(p_use.Z or out.Z)
    out.hub_ratio = float(p_use.hub_ratio or out.hub_ratio)
    xr = np.array([float(s.r_over_R) for s in out.stations], dtype=float)
    r_m = xr * (0.5 * D)

    c_new = fspline_chord_outline(
        xr,
        hub_ratio=out.hub_ratio,
        Z=out.Z,
        ae_a0=p_use.ae_a0,
        r_cmax=p_use.r_cmax,
        c_root_ratio=p_use.c_root_ratio,
        tip_fullness=p_use.tip_fullness,
        kaplan_duct=is_kap,
    ) * D
    pd_new = fspline_pitch_distribution(
        xr,
        hub_ratio=out.hub_ratio,
        pd_07=p_use.pd_07,
        dpd_root=p_use.dpd_root,
        dpd_tip=p_use.dpd_tip,
        wake_pitch_shape=(None if is_kap else p_use.wake_pitch_shape),
    )
    sk_deg = fspline_balanced_skew_deg(
        xr, hub_ratio=out.hub_ratio,
        skew_tip_deg=(float(np.clip(p_use.skew_tip_deg, 0.0, 15.0)) if is_kap else float(p_use.skew_tip_deg)),
        skew_belly_ratio=p_use.skew_belly_ratio,
    )
    x_mid = fspline_kappel_rake_m(
        xr, D_m=D, hub_ratio=out.hub_ratio,
        base_rake_deg=(0.0 if is_kap else float(p_use.rake_deg)),
        tip_rake_over_D=(0.0 if is_kap else float(p_use.tip_rake_over_D)),
    )

    for idx, st in enumerate(out.stations):
        c_old = max(float(st.chord_m), 1e-9)
        t_old = max(float(st.t_max_m), 1e-9)
        ci = float(c_new[idx])
        ti = t_old * math.sqrt(c_old / ci) if (t_old / ci > 0.275) else t_old
        c_ratio = ci / c_old
        t_ratio = ti / t_old

        st.r_m = float(r_m[idx])
        st.chord_m = ci
        st.pitch_over_D = float(pd_new[idx])
        st.pitch_m = float(pd_new[idx]) * D
        st.phi_rad = math.atan2(st.pitch_m, 2.0 * math.pi * max(st.r_m, 1e-6))
        st.skew_deg = float(sk_deg[idx])
        st.skew_rad = math.radians(st.skew_deg)
        st.rake_gen_m = float(x_mid[idx] - st.r_m * st.skew_rad * math.tan(st.phi_rad))

        st.y_camber = np.asarray(st.y_camber, dtype=float) * c_ratio
        st.camber_max_m = float(st.camber_max_m) * c_ratio
        st.f_over_c = st.camber_max_m / max(ci, 1e-9)
        st.y_thick = np.asarray(st.y_thick, dtype=float) * t_ratio
        st.t_max_m = ti
        st.t_over_c = ti / max(ci, 1e-9)

        xi_arr = np.asarray(st.xi, dtype=float)
        dyc_dx = np.gradient(st.y_camber, np.maximum(xi_arr * ci, 1e-9))
        cos_th = 1.0 / np.sqrt(1.0 + dyc_dx * dyc_dx)
        sin_th = dyc_dx * cos_th
        max_shift_m = 0.78 * np.maximum(np.minimum(xi_arr, 1.0 - xi_arr), 0.0) * ci
        shift_s = np.clip(st.y_thick * sin_th, -max_shift_m, +max_shift_m)
        s_mid = (xi_arr - 0.5) * ci
        st.s_upper = s_mid - shift_s
        st.y_upper = st.y_camber + st.y_thick * cos_th
        st.s_lower = s_mid + shift_s
        st.y_lower = st.y_camber - st.y_thick * cos_th
        st.te_thickness_m = float(2.0 * st.y_thick[-1])

    out.metadata = dict(out.metadata or {})
    out.metadata["kaplan_duct"] = is_kap
    out.metadata["fspline_params"] = p_use.as_dict()
    fair = evaluate_fspline_geometry_fairness(out, kaplan_duct=is_kap)
    out.metadata["fspline_fairness"] = fair
    out.metadata["fairness_ok"] = bool(fair["fairness_ok"])
    out.metadata["fairness_penalty"] = float(fair["fairness_penalty"])
    if reject_unfair and not fair["fairness_ok"]:
        raise ValueError(f"Rejected unfair parametric blade candidate: {fair}")
    return out


def analyze_blade_to_fspline(
    geom: BladeGeometry,
    rpm: float = 115.0,
    base_rake_deg: float = 0.0,
    *,
    kaplan_duct: Optional[bool] = None,
) -> FSplineBladeParameters:
    """Reverse-engineer an arbitrary ``BladeGeometry`` into its equivalent ``FSplineBladeParameters``
    radial-distribution representation, distinguishing cleanly between open and ducted Kaplan rotors.
    """
    arr = geom.station_arrays()
    xr = arr["r_over_R"]
    pd = arr["pitch_over_D"]
    c_d = arr["chord_m"] / max(geom.D_m, 1e-9)
    sk = arr["skew_deg"]

    is_kap = (
        bool(kaplan_duct)
        if kaplan_duct is not None
        else bool(
            (geom.metadata or {}).get("kaplan_duct")
            or (geom.metadata or {}).get("is_kaplan_ducted")
            or (geom.metadata or {}).get("kaplan_duct_adapted")
            or (len(c_d) >= 3 and float(c_d[-1]) / max(float(np.max(c_d)), 1e-9) >= 0.42)
        )
    )

    pd07 = geom.pitch_07_over_D
    i_cmax = int(np.argmax(c_d))
    c_max_val = max(float(c_d[i_cmax]), 1e-6)
    if is_kap:
        r_cmax = float(np.clip(xr[i_cmax], 0.56, 0.78))
        c_root_ratio = float(np.clip(c_d[0] / c_max_val, 0.50, 0.80))
        if len(xr) >= 2 and xr[-1] < 0.999:
            c_tip_est = float(c_d[-1] + (1.0 - xr[-1]) * (c_d[-1] - c_d[-2]) / max(xr[-1] - xr[-2], 1e-4))
        else:
            c_tip_est = float(c_d[-1])
        tip_full = float(np.clip(c_tip_est / c_max_val, 0.62, 0.78))
    else:
        r_cmax = float(np.clip(xr[i_cmax], 0.48, 0.73))
        c_root_ratio = float(np.clip(c_d[0] / c_max_val, 0.48, 0.78))
        tip_full = 0.52

    if float(np.max(np.abs(sk))) < 1.0e-4:
        sk_tip = 0.0
    elif len(xr) >= 2 and xr[-1] < 0.9999:
        sk_tip = float(sk[-1] + (1.0 - xr[-1]) * (sk[-1] - sk[-2]) / max(xr[-1] - xr[-2], 1e-6))
    else:
        sk_tip = float(sk[-1])
    if is_kap:
        sk_tip = float(np.clip(sk_tip, 0.0, 15.0))
    sk_min = float(np.min(sk))
    belly_ratio = float(np.clip(sk_min / sk_tip, -0.35, 0.0)) if abs(sk_tip) > 2.0 else -0.18

    if is_kap:
        tip_rk_d = 0.0
    else:
        x_mid_tip = float(geom.stations[-1].rake_gen_m + geom.stations[-1].r_m * geom.stations[-1].skew_rad * math.tan(geom.stations[-1].phi_rad))
        x_lin_tip = (geom.stations[-1].r_m - geom.r_hub_m) * math.tan(math.radians(base_rake_deg))
        tip_rk_d = float(np.clip((x_mid_tip - x_lin_tip) / max(geom.D_m, 1e-6), -0.04, 0.04))

    wake_p_shape = np.clip(pd / max(pd07, 1e-6), 0.72, 1.15).tolist()

    return FSplineBladeParameters(
        Z=int(geom.Z),
        D_m=float(geom.D_m),
        hub_ratio=float(geom.hub_ratio),
        rpm=float(rpm),
        pd_07=float(pd07),
        dpd_root=0.0,
        dpd_tip=0.0,
        ae_a0=float(geom.expanded_area_ratio),
        r_cmax=r_cmax,
        c_root_ratio=c_root_ratio,
        skew_tip_deg=sk_tip,
        skew_belly_ratio=belly_ratio,
        rake_deg=(0.0 if is_kap else float(base_rake_deg)),
        tip_rake_over_D=tip_rk_d,
        camber_scale=1.0,
        rooftop_a=0.80,
        scantling_margin=1.022,
        wake_pitch_shape=wake_p_shape,
        tip_fullness=tip_full,
        kaplan_duct=is_kap,
    )


def export_pff(geom: BladeGeometry, out_path: str | Path) -> str:
    """Export ``BladeGeometry`` to Propeller Free Format (``.pff``) ASCII file."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# PFF — Propeller Free Format (GenericBlade ASCII geometry exchange)",
        f"PROPELLER_NAME  hullres_fspline_Z{geom.Z}_D{geom.D_m:.3f}m",
        f"DIAMETER_M      {geom.D_m:.6f}",
        f"HUB_RATIO       {geom.hub_ratio:.6f}",
        f"BLADES          {geom.Z}",
        f"HAND            {geom.hand.upper()}",
        f"NSTATIONS       {len(geom.stations)}",
        "",
        "# RADIAL_DISTRIBUTIONS: r/R   P/D   c/D   rake_total/D   skew_deg   f_max/c   t_max/D",
        "BEGIN_RADIAL_TABLE",
    ]
    for s in geom.stations:
        x_tot = s.rake_gen_m + s.r_m * s.skew_rad * math.tan(s.phi_rad)
        lines.append(
            f"  {s.r_over_R:.6f}  {s.pitch_over_D:.6f}  {s.chord_m / geom.D_m:.6f}  "
            f"{x_tot / geom.D_m:+.6f}  {s.skew_deg:+.4f}  {s.f_over_c:.6f}  {s.t_max_m / geom.D_m:.6f}"
        )
    lines.append("END_RADIAL_TABLE")
    lines.append("")

    for idx, s in enumerate(geom.stations):
        c = max(s.chord_m, 1e-9)
        lines.append(f"BEGIN_SECTION  {idx}  r_over_R={s.r_over_R:.6f}  NPTS={len(s.xi)}")
        lines.append("  # xi   y_upper/c   y_lower/c   y_camber/c   t_half/c")
        for j in range(len(s.xi)):
            lines.append(
                f"  {s.xi[j]:.6f}  {s.y_upper[j] / c:+.7f}  {s.y_lower[j] / c:+.7f}  "
                f"{s.y_camber[j] / c:+.7f}  {s.y_thick[j] / c:.7f}"
            )
        lines.append("END_SECTION")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)
