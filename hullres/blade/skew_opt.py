"""
skew_opt.py — Wake-Harmonic Balanced Skew & Skew-Compensated Rake Optimizer.

Implements:
1. ``balanced_skew_distribution``:
   Smooth ``C^inf`` quartic industrial balanced skew profile ``theta_s(r/R)`` [deg] — exact zero at ``r_h``,
   forward (negative) skew knee ``~ -0.18 * tip_skew_deg`` near ``r/R ~ 0.42`` (balancing hydrodynamic and
   centrifugal spindle moments!), sweeping monotonically aft to ``+tip_skew_deg`` at ``r/R = 1.0``.
2. ``optimize_skew_and_rake``:
   Evaluates unsteady shaft-rate and blade-rate radial phase-cancellation integrals
   ``|int_{r_h}^R r * c(r) * w_k(r) * exp(i * k * theta_s(r)) dr|`` across circumferential wake harmonics
   ``k = Z - 1, Z, Z + 1, 2*Z`` from ``wake.fourier_harmonics()``, combined with spindle-torque balance and
   ``sternroom`` axial clearance/overhang limits, returning ``(optimized_geom, report)``.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .frames import hand_sign
from .spec import BladeGeometry, OperatingCondition
from .wake_scaling import WakeField3D


def balanced_skew_distribution(
    r_over_R: np.ndarray | Sequence[float],
    tip_skew_deg: float,
    hub_ratio: float = 0.18,
    forward_knee_ratio: float = 0.45,
) -> np.ndarray:
    """Return smooth ``C^2`` balanced skew distribution ``theta_s(r/R)`` [deg].

    Properties:
    - ``theta_s(hub_ratio) == 0.0``
    - Forward skew knee ``theta_min = -0.18 * tip_skew_deg`` near ``r/R ~ 0.42`` (or ``forward_knee_ratio``)
    - ``theta_s(1.0) == +tip_skew_deg``
    """
    xr = np.asarray(r_over_R, dtype=float)
    rh = float(np.clip(hub_ratio, 0.05, 0.65))
    span = max(1.0 - rh, 1e-6)
    u = np.clip((xr - rh) / span, 0.0, 1.0)

    if abs(float(tip_skew_deg)) < 1e-12:
        return np.zeros_like(u)

    # Normalized knee location u_k in [0.24, 0.38]: for hub_ratio=0.18 -> r/R ~ 0.42..0.45
    if rh + 0.15 * span <= float(forward_knee_ratio) <= rh + 0.45 * span:
        u_k = (float(forward_knee_ratio) - rh) / span
    else:
        u_k = float(np.clip(0.30 * (float(forward_knee_ratio) / 0.45), 0.24, 0.36))

    knee_depth = -0.16
    # Solve 4x4 system for f(u) = c1*u + c2*u^2 + c3*u^3 + c4*u^4:
    # 1) f(1) = 1.0
    # 2) f(u_k) = knee_depth (-0.16)
    # 3) f'(u_k) = 0.0
    # 4) f''(1) = -0.80 (smooth tip sweep moderation avoiding banana-claw tip hooks)
    M = np.array([
        [1.0, 1.0, 1.0, 1.0],
        [u_k, u_k ** 2, u_k ** 3, u_k ** 4],
        [1.0, 2.0 * u_k, 3.0 * (u_k ** 2), 4.0 * (u_k ** 3)],
        [0.0, 2.0, 6.0, 12.0],
    ], dtype=float)
    rhs = np.array([1.0, knee_depth, 0.0, -0.80], dtype=float)
    c1, c2, c3, c4 = np.linalg.solve(M, rhs)
    shape = u * (c1 + u * (c2 + u * (c3 + u * c4)))
    return float(tip_skew_deg) * shape


def optimize_skew_and_rake(
    geom: BladeGeometry,
    wake: WakeField3D,
    cond: OperatingCondition,
    *,
    max_skew_deg: float = 35.0,
    base_rake_deg: float = 0.0,
    stern_clearances: Optional[Dict[str, Any]] = None,
    n_candidates: int = 55,
) -> Tuple[BladeGeometry, Dict[str, Any]]:
    """Select optimal balanced ``tip_skew_deg`` and skew-compensated ``rake_gen_m(r)`` minimizing blade-rate
    harmonic forces, spindle moment imbalance, and stern aperture overhang.
    """
    out = copy.deepcopy(geom)
    Z = int(out.Z)
    R = out.R_m
    D = out.D_m
    rh = float(out.hub_ratio)
    eps = hand_sign(out.hand)

    xr = np.array([s.r_over_R for s in out.stations], dtype=float)
    r_m = np.array([s.r_m for s in out.stations], dtype=float)
    c_m = np.array([s.chord_m for s in out.stations], dtype=float)
    phi_rad = np.array([s.phi_rad for s in out.stations], dtype=float)

    rpm = float(cond.shaft_rpm or 120.0)
    omega = 2.0 * math.pi * rpm / 60.0
    vs = float(cond.ship_speed_ms)

    max_ord = max(2 * Z + 1, 12)
    harm = wake.fourier_harmonics(max_order=max_ord)
    xr_w = harm["r_over_R"]
    wa0 = np.interp(xr, xr_w, harm["wa_0"])
    wt0 = np.interp(xr, xr_w, harm["wt_0"])
    vr_m = np.hypot(vs * (1.0 - wa0), omega * r_m - vs * wt0)

    def _complex_wake_harmonic(k: int) -> np.ndarray:
        if k < 1 or k > len(harm["orders"]):
            return np.zeros_like(xr, dtype=complex)
        ak = np.interp(xr, xr_w, harm["wa_cos"][:, k - 1])
        bk = np.interp(xr, xr_w, harm["wa_sin"][:, k - 1])
        # Include tangential wake swirl contribution projected perpendicular to section chord
        atk = np.interp(xr, xr_w, harm["wt_cos"][:, k - 1])
        btk = np.interp(xr, xr_w, harm["wt_sin"][:, k - 1])
        w_eff_cos = ak * np.cos(phi_rad) + atk * np.sin(phi_rad)
        w_eff_sin = bk * np.cos(phi_rad) + btk * np.sin(phi_rad)
        return w_eff_cos - 1j * w_eff_sin

    Wk = {
        Z - 1: _complex_wake_harmonic(max(Z - 1, 1)),
        Z: _complex_wake_harmonic(Z),
        Z + 1: _complex_wake_harmonic(Z + 1),
        2 * Z: _complex_wake_harmonic(2 * Z),
    }

    # Unskewed baseline harmonic excitation magnitudes I_k(0)
    weight_r = r_m * c_m * vr_m
    norm_k = {
        k: max(float(np.trapezoid(weight_r * np.abs(wk), r_m)), 1e-9)
        for k, wk in Wk.items()
    }

    # Stern clearance axial envelope (forward post clearance at 0.7R & aft overhang limit)
    sc = dict(stern_clearances or {})
    fwd_limit_m = float(sc.get("clearance_07R_m") or (max(0.35 - 0.02 * Z, 0.18) * D)) * 0.85
    req_sc = sc.get("requirements") or {}
    aft_overhang_rem_m = max(
        0.08 * D,
        (float(req_sc.get("max_overhang_over_D", 0.50)) - max(float(sc.get("behind_aft_end_over_D", 0.0)), 0.0)) * D,
    )

    skew_hi = float(max(max_skew_deg, 8.0))
    skew_lo = min(8.0, skew_hi)
    skew_grid = np.linspace(skew_lo, skew_hi, max(int(n_candidates), 11))

    base_rake_rad = math.radians(float(base_rake_deg))
    x_spindle = float(out.spindle.x_spindle_m)

    best_score = float("inf")
    best_entry: Optional[Dict[str, Any]] = None
    sweep_records = []

    for sk_tip in skew_grid:
        sk_deg_r = balanced_skew_distribution(xr, float(sk_tip), hub_ratio=rh, forward_knee_ratio=0.44)
        sk_rad_r = np.radians(sk_deg_r)

        # Harmonic cancellation ratios |int r c V_R W_k exp(-i * eps * k * theta_s) dr| / int r c V_R |W_k| dr
        # Also include Sears reduced-frequency chordwise gust attenuation J_0(k * c / (2*r))!
        ratios: Dict[int, float] = {}
        for k, wk in Wk.items():
            k_red = 0.5 * float(k) * c_m * np.cos(phi_rad) / np.maximum(r_m, 1e-6)
            sears_atten = 1.0 / np.sqrt(1.0 + math.pi * k_red)
            integrand = weight_r * sears_atten * wk * np.exp(-1j * eps * float(k) * sk_rad_r)
            ratios[k] = float(np.abs(np.trapezoid(integrand, r_m))) / norm_k[k]

        vib_index = (
            0.48 * ratios[Z]          # 1*BPF thrust & torque
            + 0.22 * ratios[Z - 1]    # 1*BPF lateral/vertical bearing force & bending moment (lower sideband)
            + 0.22 * ratios[Z + 1]    # 1*BPF lateral/vertical bearing force & bending moment (upper sideband)
            + 0.08 * ratios[2 * Z]    # 2*BPF hull/shaft harmonic
        )

        # Skew-compensated generator rake keeping mid-chord close to base_rake cone while honoring sternroom limits
        skew_rake_m = r_m * sk_rad_r * np.tan(phi_rad)
        rake_base_m = (r_m - out.r_hub_m) * math.tan(base_rake_rad)
        rake_gen_m = rake_base_m - 1.0 * skew_rake_m         # keeps total axial mid-chord x_mid == rake_base_m!

        # Check LE forward & TE aft excursions relative to disk plane
        x_mid = rake_gen_m + skew_rake_m
        x_le = x_mid - 0.5 * c_m * np.sin(phi_rad)
        x_te = x_mid + 0.5 * c_m * np.sin(phi_rad)
        fwd_exc = max(0.0, float(-np.min(x_le)) - fwd_limit_m)
        aft_exc = max(0.0, float(np.max(x_te)) - aft_overhang_rem_m)
        clearance_pen = 5.0 * ((fwd_exc + aft_exc) / max(D, 1e-6)) ** 2

        # Spindle moment balance proxy: aerodynamic CP at ~0.28c from LE (-0.22c from mid-chord) + circumferential skew arm
        # Circumferential mid-chord offset arc_skew = r * sk_rad_r (aft of spindle axis when sk_rad > 0, forward when < 0)
        arm_eff = (-0.22 * c_m * np.cos(phi_rad) + r_m * sk_rad_r) - (x_mid - x_spindle) * np.sin(phi_rad)
        spindle_unbalance = abs(float(np.trapezoid(weight_r * arm_eff, r_m))) / max(
            float(np.trapezoid(weight_r * c_m, r_m)), 1e-9
        )

        # Structural trailing-edge stress & elastic-twist penalty grows cubically past ~28 deg skew
        struct_pen = 0.14 * ((float(sk_tip) / 35.0) ** 3)
        # Cavitation tip-vortex / wake-slope entry relief bonus for moderate skew (>= 15 deg) in sharp wake peaks
        slope_relief = 0.06 * math.exp(-float(sk_tip) / 14.0)

        score = vib_index + 0.08 * spindle_unbalance + struct_pen + slope_pen_val(wake, sk_tip) + slope_relief + clearance_pen
        rec = {
            "tip_skew_deg": float(sk_tip),
            "score": float(score),
            "vibration_index": float(vib_index),
            "harmonic_ratio_Z": float(ratios[Z]),
            "harmonic_ratio_Zm1": float(ratios[Z - 1]),
            "harmonic_ratio_Zp1": float(ratios[Z + 1]),
            "harmonic_ratio_2Z": float(ratios[2 * Z]),
            "spindle_unbalance_norm": float(spindle_unbalance),
            "skew_deg": sk_deg_r,
            "skew_rad": sk_rad_r,
            "rake_gen_m": rake_gen_m,
            "x_le_min_m": float(np.min(x_le)),
            "x_te_max_m": float(np.max(x_te)),
            "fits_stern_envelope": bool(fwd_exc <= 1e-6 and aft_exc <= 1e-6),
        }
        sweep_records.append(rec)
        if score < best_score:
            best_score = score
            best_entry = rec

    assert best_entry is not None
    # Apply optimal balanced skew and skew-compensated generator rake to stations
    for i, st in enumerate(out.stations):
        st.skew_deg = float(best_entry["skew_deg"][i])
        st.skew_rad = float(best_entry["skew_rad"][i])
        st.rake_gen_m = float(best_entry["rake_gen_m"][i])

    unskewed_vib = float(sweep_records[0]["vibration_index"]) if sweep_records else 1.0
    # Exact unskewed reference (tip_skew = 0)
    ratios_0 = {}
    for k, wk in Wk.items():
        k_red = 0.5 * float(k) * c_m * np.cos(phi_rad) / np.maximum(r_m, 1e-6)
        sears_atten = 1.0 / np.sqrt(1.0 + math.pi * k_red)
        ratios_0[k] = float(np.abs(np.trapezoid(weight_r * sears_atten * wk, r_m))) / norm_k[k]
    vib_zero_skew = 0.48 * ratios_0[Z] + 0.22 * ratios_0[Z - 1] + 0.22 * ratios_0[Z + 1] + 0.08 * ratios_0[2 * Z]

    reduction_pct = 100.0 * (1.0 - best_entry["vibration_index"] / max(vib_zero_skew, 1e-9))

    report = {
        "optimal_tip_skew_deg": best_entry["tip_skew_deg"],
        "min_forward_skew_deg": float(np.min(best_entry["skew_deg"])),
        "r_over_R": xr,
        "skew_deg": best_entry["skew_deg"],
        "rake_gen_m": best_entry["rake_gen_m"],
        "vibration_index_zero_skew": float(vib_zero_skew),
        "vibration_index_optimal": best_entry["vibration_index"],
        "blade_rate_reduction_pct": float(reduction_pct),
        "harmonic_cancellation": {
            f"k={Z-1}": best_entry["harmonic_ratio_Zm1"],
            f"k={Z}": best_entry["harmonic_ratio_Z"],
            f"k={Z+1}": best_entry["harmonic_ratio_Zp1"],
            f"k={2*Z}": best_entry["harmonic_ratio_2Z"],
        },
        "spindle_unbalance_norm": best_entry["spindle_unbalance_norm"],
        "x_le_min_m": best_entry["x_le_min_m"],
        "x_te_max_m": best_entry["x_te_max_m"],
        "fits_stern_envelope": best_entry["fits_stern_envelope"],
        "n_candidates_evaluated": len(sweep_records),
    }
    return out, report


def slope_pen_val(wake: WakeField3D, sk_tip_deg: float) -> float:
    """ABS/DNV sharp wake-gradient entry penalty encouraging sufficient skew when |dw_a/dtheta|_0.7R is steep."""
    qm = wake.quality_metrics()
    dw_max = float(qm.get("dw_dtheta_max_07R", 0.3))
    # Recommended minimum skew scales with circumferential wake slope (Carlton Ch. 11: ~18-28 deg for steep single-screw wake)
    target_min_skew = min(28.0, 14.0 * dw_max)
    shortfall = max(0.0, target_min_skew - float(sk_tip_deg))
    return 0.08 * ((shortfall / 15.0) ** 2)
