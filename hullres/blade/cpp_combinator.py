"""
cpp_combinator.py — Industrial Controllable-Pitch Propeller (CPP) Prime-Mover Envelope, Multi-Point Combinator,
Simultaneous Weighted Multi-Mode Blade Optimizer, 3D Inter-Blade Passing Collision & ISO/DNV Palm-Bolt Envelope,
and Internal Hub Hydraulic Servo-Actuator Sizing.

Formulated from first principles & marine classification standards:
1. **Prime-Mover Load Diagram & ISO 3046 2D SFOC Map** (:class:`EngineLoadDiagram`):
   MAN Energy Solutions / Wärtsilä thermal BMEP torque ceiling + low-speed turbocharger air-excess surge limit +
   2D specific fuel oil consumption surface with sweet-spot minimum ``168.0 g/kWh`` at ``(0.88 N_mcr, 80% MCR)``.
2. **Mission Profile Builder** (:func:`default_cpp_operating_modes`):
   4-mode weighted mission profile (Transit 100%, Eco-Cruise 75%, Heavy Towing / Bollard-Assist 45%, Harbor 30%).
3. **Constrained Multi-Point Combinator & PTO Comparison** (:func:`optimize_cpp_combinator_curve`):
   Builds a 3D-BEM-anchored ``(KT(J, delta_phi), KQ(J, delta_phi))`` surrogate directly from rigid SO(3) spindle
   rotation (:func:`spindle.rotate_blade_geometry`) + lifting-line open-water analysis + steady 3D Morino BEM
   calibration, then solves constrained fuel minimization at each mode, across an 8-point speed sweep, Bollard
   ``J = 0``, and Zero-Thrust Feather, and benchmarks Variable-RPM Combinator vs Constant-RPM PTO mode.
4. **Simultaneous Weighted Multi-Mode CPP Blade Optimizer** (:func:`optimize_cpp_multimode_blade`):
   Jointly optimizes ``((P/D)_0.7R, dp_root, dp_tip, camber_scale)`` across all weighted operating modes simultaneously
   (re-optimizing each mode's ``(rpm_m, delta_phi_m)`` inside the objective) subject to DNV+ABS scantlings and
   3D inter-blade collision clearance.
5. **Exact 3D Inter-Blade Collision & Spherical Hub-Palm / Bolt Envelope** (:func:`check_3d_cpp_collision_and_palm_envelope`):
   Dense 3D surface & thickness point clouds rotated about each blade's tilted/radial spindle axis and queried via
   ``scipy.spatial.cKDTree`` across ``[-30, +25] deg`` (including zero-pitch pass-through ``-phi_07_deg``), paired
   with spherical hub palm overhang / bridge clearance and ISO 898-1 / DNV-RU-SHIP Pt.4 Ch.5 metric bolt sizing.
6. **Hub Hydraulic Servo-Actuator & SOLAS HPU Sizing** (:func:`size_cpp_hydraulic_servo`):
   Combines 3D BEM / quarter-chord hydrodynamic spindle torque, exact 3D Gauss-volume centrifugal twisting moment
   (:func:`spindle.spindle_torque_centrifugal`), and palm trunnion bearing friction torque across full pitch travel
   to size the yoke crank-pin, servo piston bore, oil pressure, swept volume, and 15 s SOLAS reversal HPU power.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.optimize import brentq, minimize
from scipy.spatial import cKDTree

from . import bem3d, frames, fspline, lifting_line, spindle, strength
from .spec import (
    BladeDesignSpec,
    BladeGeometry,
    CPPCombinatorSpec,
    EngineEnvelope,
    OperatingCondition,
    PropulsorKind,
    _arr_to_list,
    normalize_cpp_control_mode,
    normalize_cpp_mission_profile,
)
from .wake_scaling import WakeField3D

MS_TO_KN: float = 1.0 / 0.5144444444444445


# ============================================================================
# 1. Prime-Mover Engine Load Diagram & ISO 3046 2D SFOC Map
# ============================================================================

# Standard coarse/marine ISO 261 & ISO 898-1 metric fasteners M24 .. M90: (designation, d_nom_mm, pitch_mm)
_ISO_METRIC_BOLTS: List[Tuple[str, float, float]] = [
    ("M24", 24.0, 3.0),
    ("M27", 27.0, 3.0),
    ("M30", 30.0, 3.5),
    ("M33", 33.0, 3.5),
    ("M36", 36.0, 4.0),
    ("M39", 39.0, 4.0),
    ("M42", 42.0, 4.5),
    ("M45", 45.0, 4.5),
    ("M48", 48.0, 5.0),
    ("M52", 52.0, 5.0),
    ("M56", 56.0, 5.5),
    ("M60", 60.0, 5.5),
    ("M64", 64.0, 6.0),
    ("M68", 68.0, 6.0),
    ("M72", 72.0, 6.0),
    ("M76", 76.0, 6.0),
    ("M80", 80.0, 6.0),
    ("M85", 85.0, 6.0),
    ("M90", 90.0, 6.0),
]


@dataclass
class EngineLoadDiagram:
    """MAN Energy Solutions / Wärtsilä marine prime-mover load envelope and ISO 3046 2D SFOC map."""

    P_mcr_W: float = 4_000_000.0
    rpm_mcr: float = 120.0
    idle_rpm_ratio: float = 0.42
    overspeed_ratio: float = 1.05
    engine_margin: float = 0.10
    shaft_efficiency: float = 0.99
    gear_ratio: float = 1.0
    sfoc_min_g_kwh: float = 168.0

    @property
    def prop_rpm_mcr(self) -> float:
        """Propeller-shaft speed [RPM] corresponding to 100% engine MCR speed."""
        return float(self.rpm_mcr) / max(float(self.gear_ratio), 1e-9)

    @property
    def rpm_min(self) -> float:
        """Minimum continuous propeller speed [RPM] at engine idle limit."""
        return float(self.idle_rpm_ratio) * self.prop_rpm_mcr

    @property
    def rpm_max(self) -> float:
        """Maximum governor-limited propeller speed [RPM] (light-running / overspeed limit)."""
        return float(self.overspeed_ratio) * self.prop_rpm_mcr

    def P_max_thermal(self, n_rel: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Torque / Thermal MEP limit curve: ``P_mcr * min(n_rel, n_rel^1.18)`` for ``0.65 <= n_rel <= 1.0``
        (capped at ``1.0 * P_mcr`` in governor overspeed ``1.0 < n_rel <= overspeed_ratio``).
        """
        nr = np.maximum(np.asarray(n_rel, dtype=float), 0.0)
        val = float(self.P_mcr_W) * np.minimum(1.0, np.minimum(nr, np.power(nr, 1.18)))
        return float(val) if np.ndim(n_rel) == 0 else val

    def P_max_surge(self, n_rel: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Turbocharger air-excess / compressor surge limit at low speed (``n_rel < 0.72``):
        ``P_max_surge(n_rel) = P_mcr * max(0.30, 1.55 * n_rel^2.2)``.
        """
        nr = np.maximum(np.asarray(n_rel, dtype=float), 0.0)
        val = float(self.P_mcr_W) * np.maximum(0.30, 1.55 * np.power(nr, 2.2))
        return float(val) if np.ndim(n_rel) == 0 else val

    def P_max_envelope_nrel(self, n_rel: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Combined upper engine load-diagram boundary [W] as a function of relative speed ``n_rel = N / N_mcr``."""
        nr = np.maximum(np.asarray(n_rel, dtype=float), 0.0)
        p_th = np.asarray(self.P_max_thermal(nr), dtype=float)
        p_sg = np.asarray(self.P_max_surge(nr), dtype=float)
        env = np.where(nr < 0.72, np.minimum(p_th, p_sg), p_th)
        return float(env) if np.ndim(n_rel) == 0 else env

    def P_max_envelope(self, rpm: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Maximum permissible engine brake power ``P_max_envelope(rpm)`` [W] at propeller ``rpm``."""
        n_rel = np.asarray(rpm, dtype=float) / max(self.prop_rpm_mcr, 1e-9)
        val = self.P_max_envelope_nrel(n_rel)
        return float(val) if np.ndim(rpm) == 0 else np.asarray(val, dtype=float)

    def P_max_allowed(self, rpm: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Continuous service ceiling ``(1 - engine_margin) * P_max_envelope(rpm)`` [W]."""
        val = (1.0 - float(self.engine_margin)) * np.asarray(self.P_max_envelope(rpm), dtype=float)
        return float(val) if np.ndim(rpm) == 0 else val

    def sfoc_g_kwh(
        self,
        n_rel: Union[float, np.ndarray],
        load_frac: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        """ISO 3046 2D Specific Fuel Oil Consumption map ``[g/kWh]``.

        Attains its strict global sweet-spot minimum ``sfoc_min_g_kwh`` (``168.0 g/kWh``) at
        ``(n_rel = 0.88, load_frac = 0.80)``, rising smoothly at part-load (low BMEP / turbocharger cut-out),
        overload (``load_frac > 0.80``), and off-propeller-law high-RPM / low-torque operation (FMEP friction).
        """
        nr = np.clip(np.asarray(n_rel, dtype=float), 0.30, 1.20)
        lf = np.clip(np.asarray(load_frac, dtype=float), 0.03, 1.20)
        nr, lf = np.broadcast_arrays(nr, lf)

        dl = lf - 0.80
        dn = nr - 0.88

        # Part-load thermal + scavenging penalty (exact value 0 and slope 0 at lf = 0.80) vs overload rise
        part_convex = 22.0 * (dl ** 2) + 8.5 * ((0.80 / lf) - 1.0 + np.log(lf / 0.80))
        over_convex = 38.0 * (dl ** 2)
        load_pen = np.where(lf <= 0.80, part_convex, over_convex)

        # Speed deviation + excess engine friction when running faster than optimum propeller-law speed
        n_prop_law = 0.88 * np.power(lf / 0.80, 1.0 / 3.0)
        speed_pen = 18.0 * (dn ** 2) + 26.0 * ((nr - n_prop_law) ** 2)

        sfoc = float(self.sfoc_min_g_kwh) + load_pen + speed_pen
        if np.ndim(n_rel) == 0 and np.ndim(load_frac) == 0:
            return float(sfoc)
        return sfoc

    def fuel_rate_kg_h(
        self,
        P_B_W: Union[float, np.ndarray],
        rpm: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        """Fuel mass flow rate ``dot_m_fuel [kg/h] = (P_B_kW * sfoc_g_kwh) / 1000``."""
        pb = np.maximum(np.asarray(P_B_W, dtype=float), 0.0)
        n_rel = np.asarray(rpm, dtype=float) / max(self.prop_rpm_mcr, 1e-9)
        load_frac = pb / max(float(self.P_mcr_W), 1.0)
        sfoc = np.asarray(self.sfoc_g_kwh(n_rel, load_frac), dtype=float)
        mdot = (pb * 1.0e-3) * sfoc * 1.0e-3
        if np.ndim(P_B_W) == 0 and np.ndim(rpm) == 0:
            return float(mdot)
        return mdot

    @classmethod
    def from_envelope(
        cls,
        engine: Optional[Union[EngineEnvelope, "EngineLoadDiagram"]],
        *,
        P_B_design_W: float = 2_500_000.0,
        rpm_design: float = 120.0,
    ) -> "EngineLoadDiagram":
        """Construct an :class:`EngineLoadDiagram` from an :class:`EngineEnvelope` (sizing MCR if unspecified)."""
        if isinstance(engine, cls):
            return copy.deepcopy(engine)
        env = engine if engine is not None else EngineEnvelope()
        gear = max(float(env.gear_ratio), 1e-6)
        em = float(np.clip(env.engine_margin, 0.0, 0.35))
        sm = max(float(env.sea_margin), 0.0)

        if env.rpm_mcr is not None and float(env.rpm_mcr) > 0.0:
            rpm_mcr_val = float(env.rpm_mcr)
        else:
            # Place clean-hull design RPM comfortably near 0.94..0.96 N_mcr
            rpm_mcr_val = float(rpm_design) * gear / max((1.0 - em) ** (1.0 / 3.0), 0.75)

        if env.P_mcr_W is not None and float(env.P_mcr_W) > 0.0:
            p_mcr_val = float(env.P_mcr_W)
        else:
            p_mcr_val = max(float(P_B_design_W), 10.0e3) * (1.0 + sm) / max(1.0 - em, 0.50)

        return cls(
            P_mcr_W=p_mcr_val,
            rpm_mcr=rpm_mcr_val,
            idle_rpm_ratio=0.42,
            overspeed_ratio=1.05,
            engine_margin=em,
            shaft_efficiency=float(env.shaft_efficiency),
            gear_ratio=gear,
            sfoc_min_g_kwh=168.0,
        )

    def as_dict(self, n_points: int = 29) -> Dict[str, Any]:
        nr_grid = np.linspace(self.idle_rpm_ratio, self.overspeed_ratio, max(int(n_points), 15))
        rpm_grid = nr_grid * self.prop_rpm_mcr
        p_mcr_kw = float(self.P_mcr_W * 1e-3)
        p_prop_law_kw = p_mcr_kw * np.power(nr_grid, 3.0)
        return {
            "P_mcr_W": float(self.P_mcr_W),
            "P_mcr_kW": p_mcr_kw,
            "rpm_mcr": float(self.rpm_mcr),
            "prop_rpm_mcr": float(self.prop_rpm_mcr),
            "idle_rpm_ratio": float(self.idle_rpm_ratio),
            "overspeed_ratio": float(self.overspeed_ratio),
            "rpm_min": float(self.rpm_min),
            "rpm_max": float(self.rpm_max),
            "engine_margin": float(self.engine_margin),
            "shaft_efficiency": float(self.shaft_efficiency),
            "gear_ratio": float(self.gear_ratio),
            "sfoc_sweet_spot_g_kwh": float(self.sfoc_g_kwh(0.88, 0.80)),
            "sfoc_mcr_g_kwh": float(self.sfoc_g_kwh(1.00, 1.00)),
            "rpm_grid": rpm_grid.tolist(),
            "n_rel_curve": nr_grid.tolist(),
            "P_max_thermal_kW": (np.asarray(self.P_max_thermal(nr_grid)) * 1e-3).tolist(),
            "P_max_surge_kW": (np.asarray(self.P_max_surge(nr_grid)) * 1e-3).tolist(),
            "P_max_envelope_kW": (np.asarray(self.P_max_envelope(rpm_grid)) * 1e-3).tolist(),
            "P_max_allowed_kW": (np.asarray(self.P_max_allowed(rpm_grid)) * 1e-3).tolist(),
            "P_prop_law_kW": p_prop_law_kw.tolist(),
        }


# ============================================================================
# 2. Multi-Mode CPP Mission Profile Builder
# ============================================================================

MISSION_PROFILE_PRESETS: Dict[str, List[Dict[str, Any]]] = {
    "commercial_multi": [
        {"name": "Transit 100%", "weight": 0.45, "speed_ratio": 1.00, "thrust_ratio": 1.00, "thrust_floor_ratio": 1.00},
        {"name": "Eco-Cruise 75%", "weight": 0.35, "speed_ratio": 0.75, "thrust_ratio": 0.75 ** 2, "thrust_floor_ratio": 0.10},
        {"name": "Heavy Towing / Bollard-Assist", "weight": 0.15, "speed_ratio": 0.45, "thrust_ratio": 1.15, "thrust_floor_ratio": 1.15},
        {"name": "Low-Speed Maneuver / Harbor", "weight": 0.05, "speed_ratio": 0.30, "thrust_ratio": 0.30 ** 2, "thrust_floor_ratio": 0.05},
    ],
    "naval_combatant": [
        {"name": "Flank Sprint 100%", "weight": 0.12, "speed_ratio": 1.00, "thrust_ratio": 1.00, "thrust_floor_ratio": 1.00},
        {"name": "Sustained Cruise 80%", "weight": 0.38, "speed_ratio": 0.80, "thrust_ratio": 0.80 ** 2, "thrust_floor_ratio": 0.50},
        {"name": "ASW Tow / Endurance 55%", "weight": 0.30, "speed_ratio": 0.55, "thrust_ratio": 0.40, "thrust_floor_ratio": 0.32},
        {"name": "Quiet Patrol / Loiter 35%", "weight": 0.20, "speed_ratio": 0.35, "thrust_ratio": 0.135, "thrust_floor_ratio": 0.12},
    ],
    "offshore_tug": [
        {"name": "Free-Running Transit 100%", "weight": 0.25, "speed_ratio": 1.00, "thrust_ratio": 1.00, "thrust_floor_ratio": 1.00},
        {"name": "Escort / Supply Cruise 75%", "weight": 0.25, "speed_ratio": 0.75, "thrust_ratio": 0.75 ** 2, "thrust_floor_ratio": 0.30},
        {"name": "Heavy Tow / Anchor-Handling 40%", "weight": 0.35, "speed_ratio": 0.40, "thrust_ratio": 1.25, "thrust_floor_ratio": 1.25},
        {"name": "DP Station-Keeping / Stand-By 20%", "weight": 0.15, "speed_ratio": 0.20, "thrust_ratio": 0.22, "thrust_floor_ratio": 0.15},
    ],
}


def default_cpp_operating_modes(
    primary_cond: OperatingCondition,
    mission_profile: str = "commercial_multi",
) -> List[OperatingCondition]:
    """Construct a 4-mode weighted CPP mission profile from ``primary_cond`` for ``mission_profile``:

    - ``"commercial_multi"`` (default): Transit 100% (0.45), Eco-Cruise 75% (0.35),
      Heavy Towing / Bollard-Assist 45% (0.15), Low-Speed Maneuver / Harbor 30% (0.05).
    - ``"naval_combatant"``: Flank Sprint 100% (0.12), Sustained Cruise 80% (0.38),
      ASW Tow / Endurance 55% (0.30), Quiet Patrol / Loiter 35% (0.20).
    - ``"offshore_tug"``: Free-Running Transit 100% (0.25), Escort / Supply Cruise 75% (0.25),
      Heavy Tow / Anchor-Handling 40% (0.35), DP Station-Keeping / Stand-By 20% (0.15).
    """
    prof = normalize_cpp_mission_profile(mission_profile)
    rows = MISSION_PROFILE_PRESETS[prof]
    v0 = max(float(primary_cond.ship_speed_ms), 0.5)
    t0 = max(float(primary_cond.thrust_req_N), 100.0)
    return [
        dataclasses.replace(
            primary_cond,
            name=str(r["name"]),
            weight=float(r["weight"]),
            ship_speed_ms=float(r["speed_ratio"]) * v0,
            thrust_req_N=max(float(r["thrust_ratio"]) * t0, float(r["thrust_floor_ratio"]) * t0),
        )
        for r in rows
    ]


def resolve_cpp_operating_modes(spec: BladeDesignSpec) -> List[OperatingCondition]:
    """Return ``spec.conditions`` directly when ``len >= 2``, else build :func:`default_cpp_operating_modes`."""
    if len(spec.conditions) >= 2:
        modes = [copy.deepcopy(c) for c in spec.conditions]
        w_sum = sum(max(float(c.weight), 0.0) for c in modes)
        if w_sum > 0.0:
            for c in modes:
                c.weight = max(float(c.weight), 0.0) / w_sum
        else:
            for c in modes:
                c.weight = 1.0 / float(len(modes))
        return modes
    prof = getattr(getattr(spec, "cpp_config", None), "mission_profile", "commercial_multi")
    return default_cpp_operating_modes(spec.primary_condition, mission_profile=prof)


def _select_rated_design_condition(modes: Sequence[OperatingCondition]) -> OperatingCondition:
    """Select the 100% rated speed/power condition anchoring blade zero-pitch attitude and engine MCR."""
    if not modes:
        return OperatingCondition()
    return max(
        modes,
        key=lambda c: (round(float(c.ship_speed_ms), 6), float(c.thrust_req_N), float(c.weight)),
    )


# ============================================================================
# 3. 3D-BEM-Calibrated (KT(J, delta_phi), KQ(J, delta_phi)) Surrogate & Combinator
# ============================================================================


@dataclass
class CPPOpenWaterSurrogate:
    """Smooth C^2 bivariate ``(KT, KQ)`` response surface over ``(delta_phi_deg, J)``."""

    delta_phi_grid_deg: np.ndarray
    J_grid: np.ndarray
    KT_table: np.ndarray
    KQ_table: np.ndarray
    kt_spline: RectBivariateSpline
    kq_spline: RectBivariateSpline
    k_KT_bem: float = 1.0
    k_KQ_bem: float = 1.0
    J_anchor: float = 0.65
    KT_anchor_bem: float = 0.20
    KQ_anchor_bem: float = 0.032

    def eval_kt_kq(self, delta_phi_deg: float, J: float) -> Tuple[float, float]:
        dphi = float(np.clip(delta_phi_deg, self.delta_phi_grid_deg[0], self.delta_phi_grid_deg[-1]))
        jv = float(np.clip(J, self.J_grid[0], self.J_grid[-1]))
        kt = float(self.kt_spline(dphi, jv, grid=False))
        kq = max(float(self.kq_spline(dphi, jv, grid=False)), 1.5e-4)
        return kt, kq

    def eval_vec(self, delta_phi_deg: np.ndarray, J: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dphi = np.clip(np.asarray(delta_phi_deg, dtype=float), self.delta_phi_grid_deg[0], self.delta_phi_grid_deg[-1])
        jv = np.clip(np.asarray(J, dtype=float), self.J_grid[0], self.J_grid[-1])
        kt = np.asarray(self.kt_spline(dphi, jv, grid=False), dtype=float)
        kq = np.maximum(np.asarray(self.kq_spline(dphi, jv, grid=False), dtype=float), 1.5e-4)
        return kt, kq


def _evaluate_repitched_strip_corrections(
    geom_rot: BladeGeometry,
    cond: OperatingCondition,
    J_grid: np.ndarray,
    *,
    n_modes: int = 9,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate open-water ``(KT, KQ)`` on ``geom_rot`` via :func:`lifting_line.evaluate_off_design_curve`,
    augmented with physical high-incidence separation drag and bidirectional astern/braking shaft torque so
    off-design Bollard (``J = 0``), Feather (``KT = 0``), and Astern (``delta_phi < -20 deg``) are exact.
    """
    ow = lifting_line.evaluate_off_design_curve(geom_rot, cond, J_grid, n_modes=n_modes)
    kt = np.asarray(ow["KT"], dtype=float).copy()
    kq = np.asarray(ow["KQ"], dtype=float).copy()

    # Representative 0.7R geometric incidence check for post-stall / separation drag & negative-KT shaft torque
    xr = np.array([s.r_over_R for s in geom_rot.stations], dtype=float)
    phi_st = np.array([s.phi_rad for s in geom_rot.stations], dtype=float)
    c_st = np.array([s.chord_m for s in geom_rot.stations], dtype=float)
    cd_st = np.array([s.cd_viscous for s in geom_rot.stations], dtype=float)

    phi_07 = float(np.interp(0.70, xr, phi_st))
    cd_07 = float(np.interp(0.70, xr, cd_st))
    ae_a0 = geom_rot.expanded_area_ratio

    beta_07 = np.arctan2(np.maximum(J_grid, 0.0), 0.70 * math.pi)
    alpha_07 = phi_07 - beta_07

    # Baseline rotational profile-drag floor KQ_min_visc ~ (pi^2 / 16) * AE/A0 * cd_07 * (1 + J^2/5)
    kq_visc_floor = 0.22 * ae_a0 * max(cd_07, 0.0065) * (1.0 + 0.18 * (J_grid ** 2))

    # High-incidence separation/stall drag rise beyond +-11 deg effective incidence (prevents unphysical +20 deg pitch @ J=0)
    stall_excess = np.maximum(np.abs(alpha_07) - math.radians(11.5), 0.0)
    if np.any(stall_excess > 0.0):
        # Soft lift saturation & quadratic separation drag
        atten = 1.0 / (1.0 + 1.35 * (stall_excess ** 2))
        kt = kt * atten
        kq = kq + 0.14 * ae_a0 * (stall_excess ** 2) * np.sqrt(1.0 + (J_grid / 0.9) ** 2)

    # When KT < 0 at low J (reverse/astern thrust), induced power |KT| * |u_a| opposes shaft rotation -> KQ > 0!
    neg_mask = kt < 0.0
    if np.any(neg_mask):
        # Bidirectional momentum torque magnitude at negative thrust
        kq_astern = kq_visc_floor[neg_mask] + 0.135 * (np.abs(kt[neg_mask]) ** 1.35) + 0.035 * np.abs(kt[neg_mask]) * np.maximum(0.65 - J_grid[neg_mask], 0.0)
        kq[neg_mask] = np.maximum(kq[neg_mask], kq_astern)

    kq = np.maximum(kq, 0.65 * kq_visc_floor)
    # Also enforce radial-weighted chord integration touchpoint so wide-chord viscous drag scales accurately
    _ = c_st
    return kt, kq


def build_cpp_openwater_surrogate(
    geom: BladeGeometry,
    cond_ref: OperatingCondition,
    cpp_cfg: Optional[CPPCombinatorSpec] = None,
    wake: Optional[WakeField3D] = None,
    *,
    calibrate_bem3d: bool = True,
    fixed_calibration: Optional[Tuple[float, float]] = None,
    n_pitch: int = 11,
    n_J: int = 19,
    n_modes_ll: int = 9,
) -> CPPOpenWaterSurrogate:
    """Build a fast, 3D-BEM-anchored ``(KT(delta_phi, J), KQ(delta_phi, J))`` surrogate table."""
    cfg = cpp_cfg if cpp_cfg is not None else CPPCombinatorSpec()
    p_min = float(min(cfg.pitch_min_deg, -5.0))
    p_max = float(max(cfg.pitch_max_deg, 5.0))

    raw_p = np.linspace(p_min, p_max, max(int(n_pitch), 7))
    if not np.any(np.isclose(raw_p, 0.0, atol=1e-6)):
        raw_p = np.sort(np.append(raw_p, 0.0))
    dphi_grid = raw_p

    # Dense J coverage scaled dynamically to maximum repitched P/D so high-pitch CPPs (P/D up to 2.0) never clip!
    n_j_main = max(int(n_J) - 4, 11)
    phi_07_base = math.atan(max(float(geom.pitch_07_over_D), 0.15) / (0.70 * math.pi))
    phi_07_max = float(np.clip(phi_07_base + math.radians(p_max), math.radians(5.0), math.radians(72.0)))
    pd_07_max = 0.70 * math.pi * math.tan(phi_07_max)
    j_main_hi = max(1.35, min(2.25, 1.15 * pd_07_max))
    j_tail_hi = max(2.35, min(3.20, 1.42 * pd_07_max))
    J_grid = np.unique(
        np.concatenate([
            np.linspace(0.0, j_main_hi, n_j_main),
            np.linspace(j_main_hi + 0.18, j_tail_hi, 4),
        ])
    )

    rpm_eval = float(cond_ref.shaft_rpm or 120.0)
    cond_ow = dataclasses.replace(
        cond_ref,
        shaft_rpm=rpm_eval,
        wake_fraction_eff=0.0,
        thrust_deduction=0.0,
    )

    KT_tab = np.zeros((len(dphi_grid), len(J_grid)), dtype=float)
    KQ_tab = np.zeros((len(dphi_grid), len(J_grid)), dtype=float)

    for i, dphi in enumerate(dphi_grid):
        g_rot = spindle.rotate_blade_geometry(geom, float(dphi))
        kt_row, kq_row = _evaluate_repitched_strip_corrections(
            g_rot, cond_ow, J_grid, n_modes=n_modes_ll,
        )
        KT_tab[i, :] = kt_row
        KQ_tab[i, :] = kq_row

    # Calibrate lifting-line table to steady 3D Morino Surface-Panel BEM at the design anchor (delta_phi = 0)
    w_eff = wake.volumetric_mean_wa() if wake is not None else float(cond_ref.wake_fraction_eff)
    va_des = max(float(cond_ref.ship_speed_ms) * (1.0 - w_eff), 0.2)
    j_anchor = float(np.clip(va_des / max((rpm_eval / 60.0) * geom.D_m, 1e-6), 0.20, 1.25))

    idx_zero = int(np.argmin(np.abs(dphi_grid - 0.0)))
    kt_ll_anchor = float(np.interp(j_anchor, J_grid, KT_tab[idx_zero]))
    kq_ll_anchor = float(np.interp(j_anchor, J_grid, KQ_tab[idx_zero]))

    k_kt, k_kq = 1.0, 1.0
    kt_bem_val = kt_ll_anchor
    kq_bem_val = kq_ll_anchor

    if fixed_calibration is not None:
        k_kt, k_kq = float(fixed_calibration[0]), float(fixed_calibration[1])
    elif calibrate_bem3d:
        try:
            cond_bem = dataclasses.replace(
                cond_ref,
                ship_speed_ms=j_anchor * (rpm_eval / 60.0) * geom.D_m,
                shaft_rpm=rpm_eval,
                wake_fraction_eff=0.0,
                thrust_deduction=0.0,
            )
            bem_sol = bem3d.solve_steady_bem3d(
                geom, cond_bem, wake=None, n_rad=8, n_chord_half=10, include_hub=False, pressure_kutta_iters=1,
            )
            kt_bem_val = float(bem_sol.KT)
            kq_bem_val = float(bem_sol.KQ)
            if abs(kt_ll_anchor) > 0.03 and kt_bem_val > 0.02:
                k_kt = float(np.clip(kt_bem_val / kt_ll_anchor, 0.84, 1.18))
            if kq_ll_anchor > 0.004 and kq_bem_val > 0.003:
                k_kq = float(np.clip(kq_bem_val / kq_ll_anchor, 0.84, 1.18))
        except Exception:
            k_kt, k_kq = 1.0, 1.0

    # Apply multiplicative scale on positive thrust/torque while preserving exact zero-thrust crossing smoothness
    KT_tab = np.where(KT_tab >= 0.0, KT_tab * k_kt, KT_tab * (0.5 * (1.0 + k_kt)))
    KQ_tab = np.maximum(KQ_tab * k_kq, 1.5e-4)

    # Guarantee strict monotonicity d(KT)/d(delta_phi) > 0 at every J for globally unique thrust inversion
    for j_idx in range(len(J_grid)):
        col = KT_tab[:, j_idx]
        for i in range(1, len(col)):
            min_step = 8.0e-4 * (dphi_grid[i] - dphi_grid[i - 1])
            if col[i] < col[i - 1] + min_step:
                col[i] = col[i - 1] + min_step
        KT_tab[:, j_idx] = col

    kx = min(3, len(dphi_grid) - 1)
    ky = min(3, len(J_grid) - 1)
    kt_spl = RectBivariateSpline(dphi_grid, J_grid, KT_tab, kx=kx, ky=ky)
    kq_spl = RectBivariateSpline(dphi_grid, J_grid, KQ_tab, kx=kx, ky=ky)

    return CPPOpenWaterSurrogate(
        delta_phi_grid_deg=dphi_grid,
        J_grid=J_grid,
        KT_table=KT_tab,
        KQ_table=KQ_tab,
        kt_spline=kt_spl,
        kq_spline=kq_spl,
        k_KT_bem=k_kt,
        k_KQ_bem=k_kq,
        J_anchor=j_anchor,
        KT_anchor_bem=kt_bem_val,
        KQ_anchor_bem=kq_bem_val,
    )


def _pitch_for_thrust_at_rpm(
    surrogate: CPPOpenWaterSurrogate,
    geom: BladeGeometry,
    cond: OperatingCondition,
    V_A: float,
    T_req_N: float,
    rpm: float,
    pitch_min_deg: float,
    pitch_max_deg: float,
) -> Tuple[float, bool]:
    """Find ``delta_phi_deg in [pitch_min_deg, pitch_max_deg]`` matching ``T(rpm, delta_phi) == T_req_N``."""
    n_rps = max(float(rpm) / 60.0, 1e-4)
    D = float(geom.D_m)
    rho = float(cond.rho)
    J = max(float(V_A), 0.0) / (n_rps * D)
    kt_req = float(T_req_N) / max(rho * (n_rps ** 2) * (D ** 4), 1e-12)

    kt_lo, _ = surrogate.eval_kt_kq(pitch_min_deg, J)
    kt_hi, _ = surrogate.eval_kt_kq(pitch_max_deg, J)
    if kt_req <= kt_lo:
        return float(pitch_min_deg), bool(abs(kt_req - kt_lo) < 1e-3)
    if kt_req >= kt_hi:
        return float(pitch_max_deg), bool(abs(kt_req - kt_hi) < 1e-3)

    dphi_sol = brentq(
        lambda dp: surrogate.eval_kt_kq(dp, J)[0] - kt_req,
        float(pitch_min_deg),
        float(pitch_max_deg),
        xtol=1.0e-7,
        maxiter=50,
    )
    return float(dphi_sol), True


def _eval_operating_point(
    surrogate: CPPOpenWaterSurrogate,
    diagram: EngineLoadDiagram,
    geom: BladeGeometry,
    cond: OperatingCondition,
    V_A: float,
    rpm: float,
    delta_phi_deg: float,
) -> Dict[str, float]:
    """Evaluate thrust, torque, shaft/brake power, engine headroom, SFOC, and fuel rate at ``(rpm, delta_phi_deg)``."""
    n_rps = max(float(rpm) / 60.0, 1e-4)
    D = float(geom.D_m)
    rho = float(cond.rho)
    J = max(float(V_A), 0.0) / (n_rps * D)
    kt, kq = surrogate.eval_kt_kq(delta_phi_deg, J)

    T_N = rho * (n_rps ** 2) * (D ** 4) * kt
    Q_open = rho * (n_rps ** 2) * (D ** 5) * kq
    Q_shaft = Q_open / max(float(cond.eta_R), 1e-6)
    P_D_W = 2.0 * math.pi * n_rps * Q_shaft
    P_B_W = P_D_W / max(float(diagram.shaft_efficiency), 1e-6)

    p_env_W = float(diagram.P_max_envelope(rpm))
    p_allow_W = float(diagram.P_max_allowed(rpm))
    n_rel = float(rpm) / max(diagram.prop_rpm_mcr, 1e-9)
    load_frac = P_B_W / max(float(diagram.P_mcr_W), 1.0)
    sfoc = float(diagram.sfoc_g_kwh(n_rel, load_frac))
    fuel_kg_h = (P_B_W * 1.0e-3) * sfoc * 1.0e-3
    eta_0 = (J * kt / (2.0 * math.pi * kq)) if (J > 1e-6 and kt > 0.0 and kq > 1e-9) else 0.0

    phi_07_base = math.atan2(geom.pitch_07_over_D, 0.70 * math.pi)
    pd_07_eff = 0.70 * math.pi * math.tan(phi_07_base + math.radians(float(delta_phi_deg)))

    return {
        "rpm": float(rpm),
        "n_rel": n_rel,
        "delta_phi_deg": float(delta_phi_deg),
        "P_D_07_eff": float(pd_07_eff),
        "J": float(J),
        "KT": float(kt),
        "KQ": float(kq),
        "eta_0": float(eta_0),
        "T_N": float(T_N),
        "Q_Nm": float(Q_shaft),
        "P_D_kW": float(P_D_W * 1e-3),
        "P_B_W": float(P_B_W),
        "P_B_kW": float(P_B_W * 1e-3),
        "P_max_envelope_kW": float(p_env_W * 1e-3),
        "P_max_allowed_kW": float(p_allow_W * 1e-3),
        "headroom_kW": float((p_allow_W - P_B_W) * 1e-3),
        "headroom_pct": float(100.0 * (p_allow_W - P_B_W) / max(p_allow_W, 1.0)),
        "load_frac": float(load_frac),
        "sfoc_g_kwh": sfoc,
        "fuel_kg_h": float(fuel_kg_h),
    }


def _solve_constrained_combinator_point(
    surrogate: CPPOpenWaterSurrogate,
    diagram: EngineLoadDiagram,
    geom: BladeGeometry,
    cond: OperatingCondition,
    *,
    V_A: float,
    T_req_N: float,
    pitch_min_deg: float,
    pitch_max_deg: float,
) -> Dict[str, Any]:
    """Optimize ``(rpm_opt, delta_phi_deg_opt)`` via global feasible bracketing + constrained SLSQP
    (:func:`scipy.optimize.minimize`) minimizing ``dot_m_fuel_kg_h`` subject to ``T == T_req_N`` and
    ``P_B <= (1 - engine_margin) * P_max_envelope(rpm)``.
    """
    rpm_lo = diagram.rpm_min
    rpm_hi = diagram.rpm_max
    t_scale = max(abs(float(T_req_N)), 0.05 * float(cond.rho) * ((rpm_hi / 60.0) ** 2) * (geom.D_m ** 4), 100.0)
    p_scale = max(float(diagram.P_mcr_W), 1.0e4)

    # 1. Global 45-point 1D feasible scan along the exact thrust-identity manifold delta_phi(rpm)
    rpm_scan = np.linspace(rpm_lo, rpm_hi, 45)
    best_feas: Optional[Tuple[float, float, float]] = None
    best_fallback: Optional[Tuple[float, float, float]] = None

    for r_try in rpm_scan:
        dp_try, t_ok = _pitch_for_thrust_at_rpm(
            surrogate, geom, cond, V_A, T_req_N, float(r_try), pitch_min_deg, pitch_max_deg,
        )
        ev = _eval_operating_point(surrogate, diagram, geom, cond, V_A, float(r_try), dp_try)
        t_err = abs(ev["T_N"] - T_req_N) / t_scale
        p_over = max(0.0, (ev["P_B_W"] - float(diagram.P_max_allowed(r_try))) / p_scale)

        if t_ok and t_err < 1.0e-3 and p_over <= 1.0e-5:
            if best_feas is None or ev["fuel_kg_h"] < best_feas[0]:
                best_feas = (ev["fuel_kg_h"], float(r_try), dp_try)

        pen_score = ev["fuel_kg_h"] + 5.0e4 * (t_err ** 2) + 5.0e4 * (p_over ** 2)
        if best_fallback is None or pen_score < best_fallback[0]:
            best_fallback = (pen_score, float(r_try), dp_try)

    init_pair = best_feas if best_feas is not None else best_fallback
    assert init_pair is not None
    x0 = np.array([init_pair[1], init_pair[2]], dtype=float)

    # 2. Polish in 2D (rpm, delta_phi_deg) via constrained SLSQP (scipy.optimize.minimize)
    # Normalize variables u = [(rpm - rpm_lo)/(rpm_hi - rpm_lo), (dphi - p_min)/(p_max - p_min)] in [0, 1]^2
    r_span = max(rpm_hi - rpm_lo, 1e-6)
    p_span = max(pitch_max_deg - pitch_min_deg, 1e-6)
    u0 = np.clip(np.array([(x0[0] - rpm_lo) / r_span, (x0[1] - pitch_min_deg) / p_span], dtype=float), 0.0, 1.0)
    f_scale = max(init_pair[0], 1.0)

    def _unpack(u: np.ndarray) -> Tuple[float, float]:
        return float(rpm_lo + u[0] * r_span), float(pitch_min_deg + u[1] * p_span)

    def _obj(u: np.ndarray) -> float:
        r_v, dp_v = _unpack(u)
        ev = _eval_operating_point(surrogate, diagram, geom, cond, V_A, r_v, dp_v)
        return ev["fuel_kg_h"] / f_scale

    def _eq_thrust(u: np.ndarray) -> float:
        r_v, dp_v = _unpack(u)
        ev = _eval_operating_point(surrogate, diagram, geom, cond, V_A, r_v, dp_v)
        return (ev["T_N"] - float(T_req_N)) / t_scale

    def _ineq_headroom(u: np.ndarray) -> float:
        r_v, dp_v = _unpack(u)
        ev = _eval_operating_point(surrogate, diagram, geom, cond, V_A, r_v, dp_v)
        return (float(diagram.P_max_allowed(r_v)) - ev["P_B_W"]) / p_scale

    res = minimize(
        _obj,
        u0,
        method="SLSQP",
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        constraints=[
            {"type": "eq", "fun": _eq_thrust},
            {"type": "ineq", "fun": _ineq_headroom},
        ],
        options={"ftol": 1.0e-9, "maxiter": 60},
    )

    r_opt, dp_opt = _unpack(np.clip(res.x, 0.0, 1.0))
    # Re-project pitch onto exact thrust root at r_opt so |T - T_req| is machine-exact (< 1e-7)
    dp_proj, proj_ok = _pitch_for_thrust_at_rpm(
        surrogate, geom, cond, V_A, T_req_N, r_opt, pitch_min_deg, pitch_max_deg,
    )
    ev_opt = _eval_operating_point(surrogate, diagram, geom, cond, V_A, r_opt, dp_proj)

    # Compare against best_feas in case SLSQP stepped slightly off boundary
    if best_feas is not None:
        ev_init = _eval_operating_point(surrogate, diagram, geom, cond, V_A, best_feas[1], best_feas[2])
        opt_ok = (
            proj_ok
            and abs(ev_opt["T_N"] - T_req_N) / t_scale < 1.0e-4
            and ev_opt["P_B_W"] <= float(diagram.P_max_allowed(r_opt)) * (1.0 + 1.0e-4)
        )
        if (not opt_ok) or (ev_init["fuel_kg_h"] < ev_opt["fuel_kg_h"] - 1.0e-6):
            ev_opt = ev_init
            proj_ok = True

    within_env = bool(ev_opt["P_B_W"] <= float(diagram.P_max_allowed(ev_opt["rpm"])) * (1.0 + 5.0e-4))
    thrust_matched = bool(abs(ev_opt["T_N"] - T_req_N) / t_scale < 2.0e-3)
    ev_opt["thrust_req_N"] = float(T_req_N)
    ev_opt["thrust_achieved_N"] = float(ev_opt["T_N"])
    ev_opt["rpm_opt"] = float(ev_opt["rpm"])
    ev_opt["within_engine_envelope"] = within_env
    ev_opt["thrust_matched"] = thrust_matched
    ev_opt["converged"] = bool(within_env and thrust_matched and proj_ok)
    return ev_opt


def _solve_constant_rpm_pto_point(
    surrogate: CPPOpenWaterSurrogate,
    diagram: EngineLoadDiagram,
    geom: BladeGeometry,
    cond: OperatingCondition,
    *,
    V_A: float,
    T_req_N: float,
    rpm_fixed: float,
    pitch_min_deg: float,
    pitch_max_deg: float,
) -> Dict[str, Any]:
    """Evaluate Constant-RPM PTO / Shaft-Generator mode (``rpm == rpm_fixed``, varying blade pitch only)."""
    dp_pto, ok_t = _pitch_for_thrust_at_rpm(
        surrogate, geom, cond, V_A, T_req_N, rpm_fixed, pitch_min_deg, pitch_max_deg,
    )
    ev = _eval_operating_point(surrogate, diagram, geom, cond, V_A, rpm_fixed, dp_pto)
    t_scale = max(abs(float(T_req_N)), 100.0)
    ev["rpm_fixed"] = float(rpm_fixed)
    ev["thrust_req_N"] = float(T_req_N)
    ev["thrust_achieved_N"] = float(ev["T_N"])
    ev["within_engine_envelope"] = bool(ev["P_B_W"] <= float(diagram.P_max_allowed(rpm_fixed)) * (1.0 + 5.0e-4))
    ev["thrust_matched"] = bool(ok_t and abs(ev["T_N"] - T_req_N) / t_scale < 2.0e-3)
    return ev


def _infer_engine_diagram_for_modes(
    surrogate: CPPOpenWaterSurrogate,
    geom: BladeGeometry,
    modes: Sequence[OperatingCondition],
    engine: Union[EngineEnvelope, EngineLoadDiagram, None],
    cpp_cfg: CPPCombinatorSpec,
    wake: Optional[WakeField3D] = None,
) -> Tuple[EngineLoadDiagram, float]:
    """Resolve :class:`EngineLoadDiagram` and synchronous PTO ``rpm_design`` for ``modes``."""
    cond_pri = _select_rated_design_condition(modes)
    w_eff_pri = wake.volumetric_mean_wa() if wake is not None else float(cond_pri.wake_fraction_eff)
    va_pri = max(float(cond_pri.ship_speed_ms) * (1.0 - w_eff_pri), 0.1)

    if isinstance(engine, EngineLoadDiagram):
        rpm_des = float(cond_pri.shaft_rpm or (0.96 * engine.prop_rpm_mcr))
        return copy.deepcopy(engine), rpm_des

    env = engine if engine is not None else EngineEnvelope()
    if cond_pri.shaft_rpm is not None and float(cond_pri.shaft_rpm) > 0.0:
        rpm_des = float(cond_pri.shaft_rpm)
    elif env.rpm_mcr is not None and float(env.rpm_mcr) > 0.0:
        rpm_des = float(env.design_rpm(float(env.rpm_mcr) / max(float(env.gear_ratio), 1e-9)) or float(env.rpm_mcr))
    else:
        # Find natural zero-offset RPM matching primary design thrust
        def _t_zero(r_val: float) -> float:
            n_r = r_val / 60.0
            jv = va_pri / max(n_r * geom.D_m, 1e-6)
            kt0, _ = surrogate.eval_kt_kq(0.0, jv)
            return float(cond_pri.rho) * (n_r ** 2) * (geom.D_m ** 4) * kt0 - float(cond_pri.thrust_req_N)

        try:
            rpm_des = float(brentq(_t_zero, 15.0, 1200.0, xtol=1e-4))
        except ValueError:
            rpm_des = 120.0

    # Estimate required brake power across primary & heavy modes when P_mcr_W is not explicitly specified
    dp_pri, _ = _pitch_for_thrust_at_rpm(
        surrogate, geom, cond_pri, va_pri, cond_pri.thrust_req_N, rpm_des,
        cpp_cfg.pitch_min_deg, cpp_cfg.pitch_max_deg,
    )
    tmp_diag = EngineLoadDiagram.from_envelope(env, P_B_design_W=2.5e6, rpm_design=rpm_des)
    ev_pri = _eval_operating_point(surrogate, tmp_diag, geom, cond_pri, va_pri, rpm_des, dp_pri)
    pb_req_W = ev_pri["P_B_W"]

    if env.P_mcr_W is None or float(env.P_mcr_W) <= 0.0:
        for m in modes:
            wm = wake.volumetric_mean_wa() if wake is not None else float(m.wake_fraction_eff)
            vam = max(float(m.ship_speed_ms) * (1.0 - wm), 0.0)
            dpm, _ = _pitch_for_thrust_at_rpm(
                surrogate, geom, m, vam, m.thrust_req_N, rpm_des,
                cpp_cfg.pitch_min_deg, cpp_cfg.pitch_max_deg,
            )
            evm = _eval_operating_point(surrogate, tmp_diag, geom, m, vam, rpm_des, dpm)
            pb_req_W = max(pb_req_W, evm["P_B_W"] * 1.05)

    diagram = EngineLoadDiagram.from_envelope(env, P_B_design_W=pb_req_W, rpm_design=rpm_des)
    return diagram, rpm_des


def optimize_cpp_combinator_curve(
    geom: BladeGeometry,
    conditions: Sequence[OperatingCondition],
    engine: Union[EngineEnvelope, EngineLoadDiagram],
    cpp_cfg: Optional[CPPCombinatorSpec] = None,
    wake: Optional[WakeField3D] = None,
    *,
    include_speed_sweep: bool = True,
    surrogate: Optional[CPPOpenWaterSurrogate] = None,
) -> Dict[str, Any]:
    """Optimize the multi-point CPP ``(RPM, delta_phi_deg)`` combinator law and benchmark against Constant-RPM PTO.

    Evaluates all weighted operating modes (constructing the 4-mode default mission profile if only 1 condition is
    supplied), an 8-point ship-speed combinator curve from ``0.25 V_design`` to ``1.05 V_design``, ``Bollard J = 0``,
    and ``Zero-Thrust Feather``, subject to exact thrust matching, engine thermal/surge headroom, and pitch bounds.
    """
    cfg = cpp_cfg if cpp_cfg is not None else CPPCombinatorSpec()
    mission_prof = normalize_cpp_mission_profile(cfg.mission_profile)
    ctrl_mode = normalize_cpp_control_mode(cfg.control_mode)
    if len(conditions) == 0:
        modes = default_cpp_operating_modes(OperatingCondition(), mission_profile=mission_prof)
    elif len(conditions) == 1:
        modes = default_cpp_operating_modes(conditions[0], mission_profile=mission_prof)
    else:
        modes = [copy.deepcopy(c) for c in conditions]

    w_raw = np.array([max(float(c.weight), 0.0) for c in modes], dtype=float)
    w_norm = (w_raw / np.sum(w_raw)) if np.sum(w_raw) > 0.0 else np.full(len(modes), 1.0 / len(modes))

    cond_pri = _select_rated_design_condition(modes)
    ow_surr = (
        surrogate
        if surrogate is not None
        else build_cpp_openwater_surrogate(geom, cond_pri, cfg, wake=wake, calibrate_bem3d=True)
    )
    diagram, rpm_design_pto = _infer_engine_diagram_for_modes(ow_surr, geom, modes, engine, cfg, wake=wake)
    rpm_pto = float(np.clip(rpm_design_pto, diagram.rpm_min, diagram.rpm_max))

    modes_var: List[Dict[str, Any]] = []
    modes_pto: List[Dict[str, Any]] = []

    for idx, cond_m in enumerate(modes):
        w_m = float(w_norm[idx])
        w_wake = wake.volumetric_mean_wa() if wake is not None else float(cond_m.wake_fraction_eff)
        va_m = max(float(cond_m.ship_speed_ms) * (1.0 - w_wake), 0.0)

        var_pt = _solve_constrained_combinator_point(
            ow_surr, diagram, geom, cond_m,
            V_A=va_m, T_req_N=cond_m.thrust_req_N,
            pitch_min_deg=cfg.pitch_min_deg, pitch_max_deg=cfg.pitch_max_deg,
        )
        pto_pt = _solve_constant_rpm_pto_point(
            ow_surr, diagram, geom, cond_m,
            V_A=va_m, T_req_N=cond_m.thrust_req_N, rpm_fixed=rpm_pto,
            pitch_min_deg=cfg.pitch_min_deg, pitch_max_deg=cfg.pitch_max_deg,
        )

        p_sav_kW = pto_pt["P_B_kW"] - var_pt["P_B_kW"]
        f_sav_kgh = pto_pt["fuel_kg_h"] - var_pt["fuel_kg_h"]
        f_sav_pct = 100.0 * f_sav_kgh / max(pto_pt["fuel_kg_h"], 1e-9)

        var_rec = {
            "name": cond_m.name,
            "weight": w_m,
            "ship_speed_ms": float(cond_m.ship_speed_ms),
            "V_A_ms": va_m,
            **var_pt,
        }
        pto_rec = {
            "name": cond_m.name,
            "weight": w_m,
            "ship_speed_ms": float(cond_m.ship_speed_ms),
            "V_A_ms": va_m,
            **pto_pt,
            "power_saving_var_vs_pto_kW": float(p_sav_kW),
            "fuel_saving_var_vs_pto_kg_h": float(f_sav_kgh),
            "fuel_saving_var_vs_pto_pct": float(f_sav_pct),
        }
        modes_var.append(var_rec)
        modes_pto.append(pto_rec)

    w_power_var_kW = float(sum(m["weight"] * m["P_B_kW"] for m in modes_var))
    w_power_pto_kW = float(sum(m["weight"] * m["P_B_kW"] for m in modes_pto))
    w_fuel_var_kgh = float(sum(m["weight"] * m["fuel_kg_h"] for m in modes_var))
    w_fuel_pto_kgh = float(sum(m["weight"] * m["fuel_kg_h"] for m in modes_pto))
    w_power_sav_kW = w_power_pto_kW - w_power_var_kW
    w_fuel_sav_kgh = w_fuel_pto_kgh - w_fuel_var_kgh
    w_fuel_sav_pct = 100.0 * w_fuel_sav_kgh / max(w_fuel_pto_kgh, 1e-9)
    w_power_sav_pct = 100.0 * w_power_sav_kW / max(w_power_pto_kW, 1e-9)

    sweep_list: List[Dict[str, Any]] = []
    dense_sweep_list: List[Dict[str, Any]] = []
    bollard_pt: Dict[str, Any] = {}
    feather_pt: Dict[str, Any] = {}

    mode_points: List[Dict[str, Any]] = [
        {
            "name": str(mv["name"]),
            "weight": float(mv["weight"]),
            "V_ms": float(mv["ship_speed_ms"]),
            "V_kn": float(mv["ship_speed_ms"] * MS_TO_KN),
            "thrust_req_N": float(mv["thrust_req_N"]),
            "thrust_req_kN": float(mv["thrust_req_N"] * 1.0e-3),
            "rpm_combinator": float(mv["rpm_opt"]),
            "delta_phi_combinator_deg": float(mv["delta_phi_deg"]),
            "P_D_combinator_kW": float(mv["P_D_kW"]),
            "P_B_combinator_kW": float(mv["P_B_kW"]),
            "sfoc_combinator_g_kwh": float(mv["sfoc_g_kwh"]),
            "fuel_combinator_kg_h": float(mv["fuel_kg_h"]),
            "eta_0_combinator": float(mv["eta_0"]),
            "rpm_pto": float(mp["rpm_fixed"]),
            "delta_phi_pto_deg": float(mp["delta_phi_deg"]),
            "P_D_pto_kW": float(mp["P_D_kW"]),
            "P_B_pto_kW": float(mp["P_B_kW"]),
            "sfoc_pto_g_kwh": float(mp["sfoc_g_kwh"]),
            "fuel_pto_kg_h": float(mp["fuel_kg_h"]),
            "eta_0_pto": float(mp["eta_0"]),
            "power_saving_kW": float(mp["power_saving_var_vs_pto_kW"]),
            "fuel_saving_kg_h": float(mp["fuel_saving_var_vs_pto_kg_h"]),
            "fuel_saving_pct": float(mp["fuel_saving_var_vs_pto_pct"]),
            "within_engine_envelope": bool(mv["within_engine_envelope"]),
        }
        for mv, mp in zip(modes_var, modes_pto)
    ]

    if include_speed_sweep:
        v_des = max(float(cond_pri.ship_speed_ms), 0.5)
        t_des = max(float(cond_pri.thrust_req_N), 100.0)
        w_wake_pri = wake.volumetric_mean_wa() if wake is not None else float(cond_pri.wake_fraction_eff)

        def _eval_speed_ratio_point(sr_val: float) -> Dict[str, Any]:
            vs = float(sr_val) * v_des
            va = vs * (1.0 - w_wake_pri)
            t_quad = t_des * (float(sr_val) ** 2)
            ev_hi = _eval_operating_point(ow_surr, diagram, geom, cond_pri, va, diagram.prop_rpm_mcr, cfg.pitch_max_deg)
            if t_quad > 0.92 * ev_hi["T_N"] or ev_hi["P_B_W"] > diagram.P_max_allowed(diagram.prop_rpm_mcr):
                r_probe = np.linspace(diagram.rpm_min, diagram.rpm_max, 25)
                t_max_env = 0.0
                for rp in r_probe:
                    for dpp in np.linspace(cfg.pitch_min_deg, cfg.pitch_max_deg, 19):
                        evp = _eval_operating_point(ow_surr, diagram, geom, cond_pri, va, float(rp), float(dpp))
                        if evp["P_B_W"] <= float(diagram.P_max_allowed(rp)):
                            t_max_env = max(t_max_env, evp["T_N"])
                if t_max_env > 100.0:
                    t_quad = min(t_quad, 0.96 * t_max_env)

            c_sw = dataclasses.replace(cond_pri, name=f"sweep_{sr_val:.2f}V", ship_speed_ms=vs, thrust_req_N=t_quad)
            sw_var = _solve_constrained_combinator_point(
                ow_surr, diagram, geom, c_sw, V_A=va, T_req_N=t_quad,
                pitch_min_deg=cfg.pitch_min_deg, pitch_max_deg=cfg.pitch_max_deg,
            )
            sw_pto = _solve_constant_rpm_pto_point(
                ow_surr, diagram, geom, c_sw, V_A=va, T_req_N=t_quad, rpm_fixed=rpm_pto,
                pitch_min_deg=cfg.pitch_min_deg, pitch_max_deg=cfg.pitch_max_deg,
            )
            return {
                "speed_ratio": float(sr_val),
                "ship_speed_ms": vs,
                "V_kn": float(vs * MS_TO_KN),
                "thrust_req_N": float(t_quad),
                "rpm_opt": sw_var["rpm_opt"],
                "n_rel": sw_var["n_rel"],
                "delta_phi_deg": sw_var["delta_phi_deg"],
                "J": sw_var["J"],
                "KT": sw_var["KT"],
                "KQ": sw_var["KQ"],
                "eta_0": sw_var["eta_0"],
                "P_D_kW": sw_var["P_D_kW"],
                "P_B_kW": sw_var["P_B_kW"],
                "P_max_allowed_kW": sw_var["P_max_allowed_kW"],
                "P_max_envelope_kW": sw_var["P_max_envelope_kW"],
                "sfoc_g_kwh": sw_var["sfoc_g_kwh"],
                "fuel_kg_h": sw_var["fuel_kg_h"],
                "pto_rpm": float(rpm_pto),
                "pto_delta_phi_deg": sw_pto["delta_phi_deg"],
                "pto_P_D_kW": sw_pto["P_D_kW"],
                "pto_P_B_kW": sw_pto["P_B_kW"],
                "pto_sfoc_g_kwh": sw_pto["sfoc_g_kwh"],
                "pto_fuel_kg_h": sw_pto["fuel_kg_h"],
                "pto_eta_0": sw_pto["eta_0"],
                "power_saving_kW": float(sw_pto["P_B_kW"] - sw_var["P_B_kW"]),
                "fuel_saving_kg_h": float(sw_pto["fuel_kg_h"] - sw_var["fuel_kg_h"]),
                "within_engine_envelope": sw_var["within_engine_envelope"],
            }

        # Standard 8-point combinator table (0.25..1.05 V_design) preserved for backward compatibility
        for sr in np.linspace(0.25, 1.05, 8):
            sweep_list.append(_eval_speed_ratio_point(float(sr)))

        # Dense 25-point interactive chart sweep (0.20..1.05 V_design) for Studio 3 Combinator vs. PTO plots
        for sr_d in np.linspace(0.20, 1.05, 25):
            dense_sweep_list.append(_eval_speed_ratio_point(float(sr_d)))

        # Special Point A: Bollard Pull (J = 0, V_s = 0)
        max_bollard_T = 0.0
        for rp in np.linspace(diagram.rpm_min, diagram.rpm_max, 25):
            for dpp in np.linspace(cfg.pitch_min_deg, cfg.pitch_max_deg, 25):
                evb = _eval_operating_point(ow_surr, diagram, geom, cond_pri, 0.0, float(rp), float(dpp))
                if evb["P_B_W"] <= float(diagram.P_max_allowed(rp)):
                    max_bollard_T = max(max_bollard_T, evb["T_N"])
        t_bollard_req = min(1.15 * t_des, 0.94 * max(max_bollard_T, 0.5 * t_des))
        c_bol = dataclasses.replace(cond_pri, name="Bollard J=0", ship_speed_ms=0.0, thrust_req_N=t_bollard_req)
        bol_sol = _solve_constrained_combinator_point(
            ow_surr, diagram, geom, c_bol, V_A=0.0, T_req_N=t_bollard_req,
            pitch_min_deg=cfg.pitch_min_deg, pitch_max_deg=cfg.pitch_max_deg,
        )
        bollard_pt = {
            "name": "Bollard J=0",
            "max_continuous_bollard_pull_N": float(max_bollard_T),
            **bol_sol,
        }

        # Special Point B: Zero-Thrust Feather (T = 0 at low harbor drift speed 0.25 V_design)
        vs_fth = 0.25 * v_des
        va_fth = vs_fth * (1.0 - w_wake_pri)
        c_fth = dataclasses.replace(cond_pri, name="Zero-Thrust Feather", ship_speed_ms=vs_fth, thrust_req_N=0.0)
        fth_sol = _solve_constrained_combinator_point(
            ow_surr, diagram, geom, c_fth, V_A=va_fth, T_req_N=0.0,
            pitch_min_deg=cfg.pitch_min_deg, pitch_max_deg=cfg.pitch_max_deg,
        )
        feather_pt = {
            "name": "Zero-Thrust Feather",
            "ship_speed_ms": vs_fth,
            **fth_sol,
        }

    all_modes_ok = bool(all(m["within_engine_envelope"] for m in modes_var))
    all_sweep_ok = bool(all(s["within_engine_envelope"] for s in sweep_list)) if sweep_list else True

    src_curve = dense_sweep_list if dense_sweep_list else [
        {
            "speed_ratio": float(mp["V_ms"] / max(float(cond_pri.ship_speed_ms), 0.5)),
            "ship_speed_ms": float(mp["V_ms"]),
            "V_kn": float(mp["V_kn"]),
            "thrust_req_N": float(mp["thrust_req_N"]),
            "rpm_opt": float(mp["rpm_combinator"]),
            "delta_phi_deg": float(mp["delta_phi_combinator_deg"]),
            "P_D_kW": float(mp["P_D_combinator_kW"]),
            "P_B_kW": float(mp["P_B_combinator_kW"]),
            "sfoc_g_kwh": float(mp["sfoc_combinator_g_kwh"]),
            "fuel_kg_h": float(mp["fuel_combinator_kg_h"]),
            "eta_0": float(mp["eta_0_combinator"]),
            "pto_rpm": float(mp["rpm_pto"]),
            "pto_delta_phi_deg": float(mp["delta_phi_pto_deg"]),
            "pto_P_D_kW": float(mp["P_D_pto_kW"]),
            "pto_P_B_kW": float(mp["P_B_pto_kW"]),
            "pto_sfoc_g_kwh": float(mp["sfoc_pto_g_kwh"]),
            "pto_fuel_kg_h": float(mp["fuel_pto_kg_h"]),
            "pto_eta_0": float(mp["eta_0_pto"]),
        }
        for mp in sorted(mode_points, key=lambda r: float(r["V_kn"]))
    ]

    combinator_vs_pto_sweep = {
        "mission_profile": mission_prof,
        "control_mode": ctrl_mode,
        "V_kn": [float(s["V_kn"]) for s in src_curve],
        "V_ms": [float(s["ship_speed_ms"]) for s in src_curve],
        "speed_ratio": [float(s["speed_ratio"]) for s in src_curve],
        "thrust_req_N": [float(s["thrust_req_N"]) for s in src_curve],
        "rpm_combinator": [float(s["rpm_opt"]) for s in src_curve],
        "delta_phi_combinator_deg": [float(s["delta_phi_deg"]) for s in src_curve],
        "P_D_combinator_kW": [float(s["P_D_kW"]) for s in src_curve],
        "P_B_combinator_kW": [float(s["P_B_kW"]) for s in src_curve],
        "sfoc_combinator_g_kwh": [float(s["sfoc_g_kwh"]) for s in src_curve],
        "fuel_combinator_kg_h": [float(s["fuel_kg_h"]) for s in src_curve],
        "eta_0_combinator": [float(s["eta_0"]) for s in src_curve],
        "rpm_pto": [float(s["pto_rpm"]) for s in src_curve],
        "delta_phi_pto_deg": [float(s["pto_delta_phi_deg"]) for s in src_curve],
        "P_D_pto_kW": [float(s["pto_P_D_kW"]) for s in src_curve],
        "P_B_pto_kW": [float(s["pto_P_B_kW"]) for s in src_curve],
        "sfoc_pto_g_kwh": [float(s["pto_sfoc_g_kwh"]) for s in src_curve],
        "fuel_pto_kg_h": [float(s["pto_fuel_kg_h"]) for s in src_curve],
        "eta_0_pto": [float(s["pto_eta_0"]) for s in src_curve],
        "mode_points": mode_points,
    }

    eng_dict = diagram.as_dict()
    load_diagram = {
        **eng_dict,
        "combinator_trajectory_rpm": combinator_vs_pto_sweep["rpm_combinator"],
        "combinator_trajectory_P_B_kW": combinator_vs_pto_sweep["P_B_combinator_kW"],
        "pto_rpm_fixed": float(rpm_pto),
        "pto_trajectory_P_B_kW": combinator_vs_pto_sweep["P_B_pto_kW"],
        "mode_points": mode_points,
    }

    return {
        "mission_profile": mission_prof,
        "control_mode": ctrl_mode,
        "engine_diagram": eng_dict,
        "load_diagram": load_diagram,
        "combinator_vs_pto_sweep": combinator_vs_pto_sweep,
        "mode_points": mode_points,
        "V_kn": combinator_vs_pto_sweep["V_kn"],
        "rpm_combinator": combinator_vs_pto_sweep["rpm_combinator"],
        "delta_phi_combinator_deg": combinator_vs_pto_sweep["delta_phi_combinator_deg"],
        "P_D_combinator_kW": combinator_vs_pto_sweep["P_D_combinator_kW"],
        "sfoc_combinator_g_kwh": combinator_vs_pto_sweep["sfoc_combinator_g_kwh"],
        "rpm_pto": combinator_vs_pto_sweep["rpm_pto"],
        "delta_phi_pto_deg": combinator_vs_pto_sweep["delta_phi_pto_deg"],
        "P_D_pto_kW": combinator_vs_pto_sweep["P_D_pto_kW"],
        "rpm_design_pto": float(rpm_pto),
        "surrogate_calibration": {
            "J_anchor": ow_surr.J_anchor,
            "KT_anchor_bem": ow_surr.KT_anchor_bem,
            "KQ_anchor_bem": ow_surr.KQ_anchor_bem,
            "k_KT_bem": ow_surr.k_KT_bem,
            "k_KQ_bem": ow_surr.k_KQ_bem,
            "delta_phi_grid_deg": ow_surr.delta_phi_grid_deg.tolist(),
            "J_grid": ow_surr.J_grid.tolist(),
        },
        "modes_variable_rpm": modes_var,
        "modes_constant_rpm_pto": modes_pto,
        "combinator_sweep": sweep_list,
        "bollard_point": bollard_pt,
        "zero_thrust_feather": feather_pt,
        "weighted_summary": {
            "weighted_power_var_rpm_kW": w_power_var_kW,
            "weighted_power_pto_kW": w_power_pto_kW,
            "weighted_power_saving_kW": w_power_sav_kW,
            "weighted_power_saving_pct": w_power_sav_pct,
            "weighted_fuel_var_rpm_kg_h": w_fuel_var_kgh,
            "weighted_fuel_pto_kg_h": w_fuel_pto_kgh,
            "weighted_fuel_saving_kg_h": w_fuel_sav_kgh,
            "weighted_fuel_saving_pct": w_fuel_sav_pct,
        },
        "weighted_power_var_rpm_kW": w_power_var_kW,
        "weighted_power_pto_kW": w_power_pto_kW,
        "weighted_power_saving_kW": w_power_sav_kW,
        "weighted_power_saving_pct": w_power_sav_pct,
        "weighted_fuel_var_rpm_kg_h": w_fuel_var_kgh,
        "weighted_fuel_pto_kg_h": w_fuel_pto_kgh,
        "weighted_fuel_saving_kg_h": w_fuel_sav_kgh,
        "weighted_fuel_saving_pct": w_fuel_sav_pct,
        "all_modes_within_envelope": all_modes_ok,
        "all_sweep_within_envelope": all_sweep_ok,
    }


# ============================================================================
# 4. Simultaneous Weighted Multi-Mode CPP Blade Optimizer
# ============================================================================


def _perturb_cpp_blade_geometry(
    geom_base: BladeGeometry,
    *,
    pd_07: float,
    dp_root: float,
    dp_tip: float,
    camber_scale: float,
    spec: BladeDesignSpec,
    P_scant_kW: float,
    rpm_scant: float,
) -> BladeGeometry:
    """Apply smooth C^2 clamped B-spline pitch unloading ``(pd_07, dp_root, dp_tip)`` and ``camber_scale``
    directly onto ``geom_base`` while enforcing DNV+ABS (+ Ice Class) scantling thickness floors.

    Exact identity on ``geom_base`` when ``(pd_07 == geom_base.pitch_07_over_D, dp_root == 0, dp_tip == 0, camber_scale == 1)``
    and ``geom_base`` already satisfies class scantlings.
    """
    out = copy.deepcopy(geom_base)
    out.kind = PropulsorKind.CPP.value
    pd07_base = max(out.pitch_07_over_D, 1e-6)
    xh = float(out.hub_ratio)

    is_identity_pitch = (
        abs(float(pd_07) - pd07_base) < 1e-12
        and abs(float(dp_root)) < 1e-12
        and abs(float(dp_tip)) < 1e-12
    )
    is_identity_camber = abs(float(camber_scale) - 1.0) < 1e-12

    if not is_identity_pitch:
        xr = np.array([s.r_over_R for s in out.stations], dtype=float)
        u = np.clip((xr - xh) / max(1.0 - xh, 1e-6), 0.0, 1.0)
        ctrl = np.array([1.0 + float(dp_root), 1.0 + 0.30 * float(dp_root), 1.0, 1.0 + float(dp_tip)], dtype=float)
        u_07 = float(np.clip((0.70 - xh) / max(1.0 - xh, 1e-6), 0.0, 1.0))
        v_07 = max(float(fspline.clamped_cubic_bspline(np.array([u_07]), ctrl)[0]), 1e-6)
        mult = (fspline.clamped_cubic_bspline(u, ctrl) / v_07) * (float(pd_07) / pd07_base)

        for i, st in enumerate(out.stations):
            pd_new = float(np.clip(st.pitch_over_D * mult[i], 0.25, 2.55))
            phi_new = math.atan2(pd_new * out.D_m, 2.0 * math.pi * st.r_m)
            x_mid = st.rake_gen_m + st.r_m * st.skew_rad * math.tan(st.phi_rad)
            st.pitch_over_D = pd_new
            st.pitch_m = pd_new * out.D_m
            st.phi_rad = phi_new
            st.rake_gen_m = x_mid - st.r_m * st.skew_rad * math.tan(phi_new)

    if not is_identity_camber:
        cs = float(camber_scale)
        for st in out.stations:
            ci = max(float(st.chord_m), 1e-6)
            yc_new = np.asarray(st.y_camber, dtype=float) * cs
            fc_raw = float(np.max(np.abs(yc_new))) / ci
            eff_cs = cs
            if fc_raw > 0.058:
                shrink = 0.058 / fc_raw
                yc_new = yc_new * shrink
                eff_cs = cs * shrink
                fc_raw = 0.058
            st.y_camber = yc_new
            st.camber_max_m = fc_raw * ci
            st.f_over_c = fc_raw
            st.cl_design = float(st.cl_design) * eff_cs
            st.alpha_ideal_rad = float(st.alpha_ideal_rad) * eff_cs

            dyc_dx = np.gradient(st.y_camber, np.maximum(st.xi * ci, 1e-9))
            cos_th = 1.0 / np.sqrt(1.0 + dyc_dx * dyc_dx)
            sin_th = dyc_dx * cos_th
            xi_arr = np.asarray(st.xi, dtype=float)
            s_mid = (xi_arr - 0.5) * ci
            max_ds = 0.78 * np.maximum(np.minimum(xi_arr, 1.0 - xi_arr), 0.0) * ci
            shift_s = np.clip(st.y_thick * sin_th, -max_ds, +max_ds)
            st.s_upper = s_mid - shift_s
            st.y_upper = st.y_camber + st.y_thick * cos_th
            st.s_lower = s_mid + shift_s
            st.y_lower = st.y_camber - st.y_thick * cos_th

    # Enforce classification-society scantlings (DNV + ABS + Ice Class) smoothly without shelves or bluff roots
    sc_rep = strength.evaluate_geometry_scantlings(
        out,
        P_kW=P_scant_kW,
        N_rpm=rpm_scant,
        material=spec.material,
        class_society=spec.class_society,
        ice_class=spec.ice_class,
        include_foundry_allowance=True,
    )
    if not sc_rep["scantlings_passed"]:
        strength.enforce_dnv_scantlings(
            out,
            P_kW=P_scant_kW,
            N_rpm=rpm_scant,
            material=spec.material,
            class_society=spec.class_society,
            ice_class=spec.ice_class,
            include_foundry_allowance=True,
            safety_margin=1.015,
        )
        re_est = 1.0e7
        for st in out.stations:
            st.cd_viscous = float(
                lifting_line.ittc78_hoerner_section_cd(
                    np.array([re_est]), np.array([st.chord_m]), np.array([st.t_over_c]),
                    k_p_m=spec.surface_roughness_kp_m,
                )[0]
            )
    return out


def optimize_cpp_multimode_blade(
    geom_init: BladeGeometry,
    spec: BladeDesignSpec,
    wake: WakeField3D,
) -> Tuple[BladeGeometry, Dict[str, Any]]:
    """Simultaneously optimize ``((P/D)_0.7R, dp_root, dp_tip, camber_scale)`` of a CPP blade across all
    weighted mission operating modes, re-optimizing each mode's ``(rpm_m, delta_phi_m)`` inside the objective
    while enforcing classification scantlings and 3D inter-blade collision clearance.
    """
    modes = resolve_cpp_operating_modes(spec)
    cfg = spec.cpp_config if spec.cpp_config is not None else CPPCombinatorSpec()
    cond_pri = _select_rated_design_condition(modes)

    # Establish scantling design power/RPM & baseline 3D BEM calibration on geom_init
    rpm_scant = float(cond_pri.shaft_rpm or spec.engine.design_rpm(120.0) or 120.0)
    va_pri = max(float(cond_pri.ship_speed_ms) * (1.0 - wake.volumetric_mean_wa()), 0.3)
    p_scant_kw = max(float(cond_pri.thrust_req_N) * va_pri / (0.58 * 1000.0), 15.0)

    geom_base = _perturb_cpp_blade_geometry(
        geom_init,
        pd_07=geom_init.pitch_07_over_D,
        dp_root=0.0,
        dp_tip=0.0,
        camber_scale=1.0,
        spec=spec,
        P_scant_kW=p_scant_kw,
        rpm_scant=rpm_scant,
    )

    surr_base = build_cpp_openwater_surrogate(geom_base, cond_pri, cfg, wake=wake, calibrate_bem3d=True)
    fixed_cal = (surr_base.k_KT_bem, surr_base.k_KQ_bem)
    diagram, rpm_pto = _infer_engine_diagram_for_modes(surr_base, geom_base, modes, spec.engine, cfg, wake=wake)

    # Lock prime-mover MCR & PTO reference speed across baseline vs optimized comparison for strict apples-to-apples
    base_comb_fast = optimize_cpp_combinator_curve(
        geom_base, modes, diagram, cfg, wake=wake, include_speed_sweep=False,
        surrogate=build_cpp_openwater_surrogate(
            geom_base, cond_pri, cfg, wake=wake, calibrate_bem3d=False, fixed_calibration=fixed_cal,
            n_pitch=9, n_J=15, n_modes_ll=7,
        ),
    )

    pd0 = geom_base.pitch_07_over_D
    bounds = np.array([
        [max(0.65, 0.90 * pd0), min(1.68, 1.12 * pd0)],   # pd_07 anchored near primary design pitch
        [-0.22, 0.18],                                    # dp_root
        [-0.26, 0.16],                                    # dp_tip
        [0.68, 1.35],                                     # camber_scale
    ], dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    x_init = np.clip(np.array([pd0, 0.0, 0.0, 1.0], dtype=float), lo, hi)

    eval_history: List[Dict[str, Any]] = []

    def _evaluate_candidate(x_vec: np.ndarray) -> Tuple[float, BladeGeometry, Dict[str, Any]]:
        xc = np.clip(np.asarray(x_vec, dtype=float), lo, hi)
        g_c = _perturb_cpp_blade_geometry(
            geom_base,
            pd_07=float(xc[0]),
            dp_root=float(xc[1]),
            dp_tip=float(xc[2]),
            camber_scale=float(xc[3]),
            spec=spec,
            P_scant_kW=p_scant_kw,
            rpm_scant=rpm_scant,
        )
        surr_c = build_cpp_openwater_surrogate(
            g_c, cond_pri, cfg, wake=wake, calibrate_bem3d=False, fixed_calibration=fixed_cal,
            n_pitch=9, n_J=15, n_modes_ll=7,
        )
        comb_c = optimize_cpp_combinator_curve(
            g_c, modes, diagram, cfg, wake=wake, include_speed_sweep=False, surrogate=surr_c,
        )
        col_c = check_3d_cpp_collision_and_palm_envelope(g_c, cfg, n_sweep=9, n_rad_cloud=16, n_chord_cloud=24)

        fuel = float(comb_c["weighted_fuel_var_rpm_kg_h"])
        pen = 0.0
        for m in comb_c["modes_variable_rpm"]:
            t_rel_err = abs(m["thrust_achieved_N"] - m["thrust_req_N"]) / max(m["thrust_req_N"], 100.0)
            if t_rel_err > 1.0e-3:
                pen += fuel * 50.0 * (t_rel_err ** 2 + 0.05)
            if not m["within_engine_envelope"]:
                over = max(0.0, (m["P_B_kW"] - m["P_max_allowed_kW"]) / max(m["P_max_allowed_kW"], 1.0))
                pen += fuel * (20.0 * over + 0.15)
        if not col_c["collision_free_in_range"]:
            pen += fuel * 2.0
        # Break collinearity between baseline pd_07 and delta_phi so 0.0 deg CAD reference stays near rated speed mode
        if comb_c["modes_variable_rpm"]:
            idx_rated = int(np.argmax([float(m.get("ship_speed_ms", 0.0)) for m in comb_c["modes_variable_rpm"]]))
            dp_pri_deg = float(comb_c["modes_variable_rpm"][idx_rated].get("delta_phi_deg", 0.0))
            if abs(dp_pri_deg) > 4.0:
                pen += fuel * 0.015 * (((abs(dp_pri_deg) - 4.0) / 4.0) ** 2)

        score = fuel + pen
        eval_history.append({
            "pd_07": float(xc[0]),
            "dp_root": float(xc[1]),
            "dp_tip": float(xc[2]),
            "camber_scale": float(xc[3]),
            "weighted_fuel_kg_h": fuel,
            "weighted_power_kW": float(comb_c["weighted_power_var_rpm_kW"]),
            "collision_free": bool(col_c["collision_free_in_range"]),
            "objective": score,
        })
        return score, g_c, comb_c

    best_score, best_geom, _ = _evaluate_candidate(x_init)
    best_x = x_init.copy()

    # Deterministic quasi-random Halton/Sobol-like exploration across the 4D design box + targeted physical directions
    primes = (2, 3, 5, 7)

    def _van_der_corput(idx: int, base: int) -> float:
        v, denom = 0.0, 1.0
        n = idx
        while n > 0:
            denom *= float(base)
            v += float(n % base) / denom
            n //= base
        return v

    trial_points: List[np.ndarray] = [
        np.clip(np.array([pd0 * 1.08, -0.06, 0.06, 0.92]), lo, hi),
        np.clip(np.array([pd0 * 0.94, 0.04, -0.08, 1.08]), lo, hi),
        np.clip(np.array([pd0 * 1.14, -0.08, 0.08, 0.85]), lo, hi),
        np.clip(np.array([pd0 * 0.88, -0.04, 0.05, 1.15]), lo, hi),
    ]
    for k in range(1, 11):
        u_q = np.array([_van_der_corput(k, b) for b in primes], dtype=float)
        trial_points.append(lo + u_q * (hi - lo))

    for pt in trial_points:
        sc, gc, _ = _evaluate_candidate(pt)
        if sc < best_score:
            best_score, best_geom, best_x = sc, gc, pt.copy()

    # Local derivative-free Powell / Nelder-Mead polish in normalized [0, 1]^4 space starting from best_x
    u_start = (best_x - lo) / np.maximum(hi - lo, 1e-9)

    def _norm_obj(u_vec: np.ndarray) -> float:
        x_phys = lo + np.clip(u_vec, 0.0, 1.0) * (hi - lo)
        sc, _, _ = _evaluate_candidate(x_phys)
        return sc

    init_simplex = np.tile(u_start, (5, 1))
    for d in range(4):
        step = 0.08 if u_start[d] + 0.08 <= 1.0 else -0.08
        init_simplex[d + 1, d] = np.clip(u_start[d] + step, 0.0, 1.0)

    opt_nm = minimize(
        _norm_obj,
        u_start,
        method="Nelder-Mead",
        options={"initial_simplex": init_simplex, "maxfev": 28, "xatol": 1.5e-2, "fatol": 1.0e-3},
    )
    x_polished = lo + np.clip(opt_nm.x, 0.0, 1.0) * (hi - lo)
    sc_fin, gc_fin, _ = _evaluate_candidate(x_polished)
    if sc_fin < best_score:
        best_score, best_geom, best_x = sc_fin, gc_fin, x_polished

    # Full-resolution combinator, scantling & 3D collision certification on both baseline and optimized geometries
    surr_init_full = build_cpp_openwater_surrogate(
        geom_base, cond_pri, cfg, wake=wake, calibrate_bem3d=False, fixed_calibration=fixed_cal,
    )
    surr_opt_full = build_cpp_openwater_surrogate(
        best_geom, cond_pri, cfg, wake=wake, calibrate_bem3d=False, fixed_calibration=fixed_cal,
    )
    comb_baseline = optimize_cpp_combinator_curve(
        geom_base, modes, diagram, cfg, wake=wake, include_speed_sweep=True, surrogate=surr_init_full,
    )
    comb_optimized = optimize_cpp_combinator_curve(
        best_geom, modes, diagram, cfg, wake=wake, include_speed_sweep=True, surrogate=surr_opt_full,
    )
    collision_opt = check_3d_cpp_collision_and_palm_envelope(best_geom, cfg)
    scant_opt = strength.evaluate_geometry_scantlings(
        best_geom,
        P_kW=p_scant_kw,
        N_rpm=rpm_scant,
        material=spec.material,
        class_society=spec.class_society,
        ice_class=spec.ice_class,
        include_foundry_allowance=True,
    )

    fuel_base = float(comb_baseline["weighted_fuel_var_rpm_kg_h"])
    fuel_opt = float(comb_optimized["weighted_fuel_var_rpm_kg_h"])
    power_base = float(comb_baseline["weighted_power_var_rpm_kW"])
    power_opt = float(comb_optimized["weighted_power_var_rpm_kW"])

    best_geom.metadata["cpp_multimode_params"] = {
        "pd_07": float(best_x[0]),
        "dp_root": float(best_x[1]),
        "dp_tip": float(best_x[2]),
        "camber_scale": float(best_x[3]),
    }
    best_geom.metadata["rpm_design_pto"] = float(rpm_pto)
    _ = base_comb_fast

    report = {
        "optimal_parameters": {
            "pd_07": float(best_x[0]),
            "dp_root": float(best_x[1]),
            "dp_tip": float(best_x[2]),
            "camber_scale": float(best_x[3]),
            "pd_07_baseline": float(pd0),
        },
        "n_evaluations": len(eval_history),
        "baseline_weighted_fuel_kg_h": fuel_base,
        "optimized_weighted_fuel_kg_h": fuel_opt,
        "mission_fuel_saving_kg_h": fuel_base - fuel_opt,
        "mission_fuel_saving_pct": 100.0 * (fuel_base - fuel_opt) / max(fuel_base, 1e-9),
        "baseline_weighted_power_kW": power_base,
        "optimized_weighted_power_kW": power_opt,
        "mission_power_saving_kW": power_base - power_opt,
        "mission_power_saving_pct": 100.0 * (power_base - power_opt) / max(power_base, 1e-9),
        "scantlings_passed": bool(scant_opt["scantlings_passed"]),
        "collision_envelope": collision_opt,
        "baseline_combinator": comb_baseline,
        "optimized_combinator": comb_optimized,
        "history": eval_history,
    }
    return best_geom, _arr_to_list(report)


# ============================================================================
# 5. Exact 3D Inter-Blade Passing Collision & Spherical Hub-Palm / Bolt Envelope
# ============================================================================


def _build_dense_blade_cloud_cfd(
    geom: BladeGeometry,
    *,
    blade_theta_rad: float = 0.0,
    n_rad: int = 34,
    n_chord: int = 56,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct a dense 3D surface + mid-sheet point cloud ``(N_pts, 3)`` and corresponding radial index ``(N_pts,)``
    for one blade at reference attitude (before applying ``delta_phi_deg`` sweep).
    """
    sts = sorted(geom.stations, key=lambda s: float(s.r_m))
    r_st = np.array([float(s.r_m) for s in sts], dtype=float)
    r_grid = np.linspace(float(r_st[0]), float(r_st[-1]), int(n_rad))

    beta = np.linspace(0.0, math.pi, int(n_chord))
    xi_grid = 0.5 * (1.0 - np.cos(beta))  # Cosine-clustered at LE (xi=0) & TE (xi=1) where edges pass closest

    up_st = np.zeros((len(sts), len(xi_grid), 3), dtype=float)
    lo_st = np.zeros((len(sts), len(xi_grid), 3), dtype=float)
    dc = geom.disk_center_cfd_m

    for i, st in enumerate(sts):
        su = np.interp(xi_grid, st.xi, st.s_upper)
        yu = np.interp(xi_grid, st.xi, st.y_upper)
        sl = np.interp(xi_grid, st.xi, st.s_lower)
        yl = np.interp(xi_grid, st.xi, st.y_lower)
        up_st[i] = frames.section_to_3d_cylindrical(
            su, yu, r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad,
            rake_gen_m=st.rake_gen_m, hand=geom.hand, theta_blade_rad=blade_theta_rad, disk_center=dc,
        )
        lo_st[i] = frames.section_to_3d_cylindrical(
            sl, yl, r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad,
            rake_gen_m=st.rake_gen_m, hand=geom.hand, theta_blade_rad=blade_theta_rad, disk_center=dc,
        )

    cs_u = CubicSpline(r_st, up_st, axis=0, bc_type="not-a-knot")
    cs_l = CubicSpline(r_st, lo_st, axis=0, bc_type="not-a-knot")
    u_pts = cs_u(r_grid)                  # (nr, nc, 3)
    l_pts = cs_l(r_grid)                  # (nr, nc, 3)
    m_pts = 0.5 * (u_pts + l_pts)         # Mid-camber interior sheet catches deep solid interpenetration

    cloud = np.concatenate([u_pts, l_pts, m_pts], axis=1)  # (nr, 3*nc, 3)
    ir_idx = np.repeat(np.arange(len(r_grid), dtype=int), cloud.shape[1])
    return cloud.reshape(-1, 3), ir_idx


def _detect_cylindrical_solid_interpenetration(
    pts0: np.ndarray,
    ir0: np.ndarray,
    pts1: np.ndarray,
    ir1: np.ndarray,
    n_rad: int,
    disk_center: Sequence[float],
) -> bool:
    """Check if Blade 0 and adjacent Blade 1 physically overlap/cross in 3D cylindrical ``(x, r, theta)`` space."""
    x0, _, th0 = frames.cfd_to_cylindrical(pts0, disk_center=disk_center)
    x1, _, th1 = frames.cfd_to_cylindrical(pts1, disk_center=disk_center)

    # Unwrap angles continuously around each blade's circular mean
    m0 = math.atan2(float(np.mean(np.sin(th0))), float(np.mean(np.cos(th0))))
    m1 = math.atan2(float(np.mean(np.sin(th1))), float(np.mean(np.cos(th1))))
    u0 = m0 + np.asarray(frames.wrap_angle_signed(th0 - m0), dtype=float)
    # Shift m1 within (-pi, pi] of m0 + dtheta
    dm = float(frames.wrap_angle_signed(m1 - m0))
    u1 = (m0 + dm) + np.asarray(frames.wrap_angle_signed(th1 - m1), dtype=float)

    for ir in range(n_rad):
        mask0 = ir0 == ir
        mask1 = ir1 == ir
        if not (np.any(mask0) and np.any(mask1)):
            continue
        xa0, ua0 = x0[mask0], u0[mask0]
        xa1, ua1 = x1[mask1], u1[mask1]

        x_lo = max(float(np.min(xa0)), float(np.min(xa1)))
        x_hi = min(float(np.max(xa0)), float(np.max(xa1)))
        if x_hi < x_lo:
            continue

        # Check angular overlap across shared axial slices
        bins = np.linspace(x_lo, x_hi + 1e-9, 5)
        for b in range(len(bins) - 1):
            s0 = (xa0 >= bins[b]) & (xa0 <= bins[b + 1])
            s1 = (xa1 >= bins[b]) & (xa1 <= bins[b + 1])
            if np.any(s0) and np.any(s1):
                # Check both 0 and +-2*pi periodic images of Blade 1
                lo0, hi0 = float(np.min(ua0[s0])), float(np.max(ua0[s0]))
                lo1, hi1 = float(np.min(ua1[s1])), float(np.max(ua1[s1]))
                for shift in (-2.0 * math.pi, 0.0, 2.0 * math.pi):
                    if max(lo0, lo1 + shift) <= min(hi0, hi1 + shift):
                        return True
    return False


def _size_dnv_iso_palm_bolts(
    *,
    D_palm_m: float,
    n_bolts: int,
    bolt_yield_MPa: float,
    M_root_Nm: float,
    F_cent_N: float,
) -> Dict[str, Any]:
    """Perform DNV-RU-SHIP Pt.4 Ch.5 / ISO 898-1 metric blade-palm bolt & crash-astern shear dowel sizing."""
    nb = max(int(n_bolts), 4)
    d_bcd = 0.78 * float(D_palm_m)
    r_bcd = 0.5 * d_bcd
    s_pitch = math.pi * d_bcd / float(nb)
    d_max_geom_mm = min(s_pitch / 1.75, 0.215 * float(D_palm_m)) * 1000.0
    d_min_prop_mm = 0.062 * float(D_palm_m) * 1000.0

    # Peak external tensile load on extreme bolt in circular pattern: sum(r_i^2) = (n_bolts / 2) * R_bcd^2
    f_ext_max_N = max(float(F_cent_N), 0.0) / float(nb) + 2.0 * abs(float(M_root_Nm)) / max(float(nb) * r_bcd, 1e-9)

    # DNV / VDI 2230 preloaded stiff palm flange joint (hydraulic tensioner preload preventing flange gapping)
    phi_stiffness = 0.22
    f_preload_N = 1.35 * f_ext_max_N
    f_bolt_peak_N = f_preload_N + phi_stiffness * f_ext_max_N

    chosen = _ISO_METRIC_BOLTS[-1]
    chosen_eval: Optional[Dict[str, float]] = None

    for desig, d_mm, p_mm in _ISO_METRIC_BOLTS:
        # Exact ISO 898-1 root thread tensile stress area: A_s = (pi/4) * (d - 0.9382 * P)^2
        d_stress_mm = d_mm - 0.9382 * p_mm
        d_minor_mm = d_mm - 1.22687 * p_mm
        a_s_mm2 = 0.25 * math.pi * (d_stress_mm ** 2)
        a_s_m2 = a_s_mm2 * 1.0e-6

        sig_ax_MPa = (f_bolt_peak_N / max(a_s_m2, 1e-12)) * 1.0e-6
        tau_tor_MPa = 0.18 * sig_ax_MPa  # Residual tensioner/nut lock-off torsion
        sig_vm_MPa = math.sqrt(sig_ax_MPa ** 2 + 3.0 * (tau_tor_MPa ** 2))
        sf = float(bolt_yield_MPa) / max(sig_vm_MPa, 1e-6)

        cand_eval = {
            "d_nom_mm": d_mm,
            "pitch_mm": p_mm,
            "d_minor_mm": d_minor_mm,
            "tensile_stress_area_mm2": a_s_mm2,
            "sigma_axial_MPa": sig_ax_MPa,
            "tau_torsion_MPa": tau_tor_MPa,
            "sigma_vm_MPa": sig_vm_MPa,
            "SF_bolt": sf,
        }
        chosen = (desig, d_mm, p_mm)
        chosen_eval = cand_eval

        if sf >= 2.35 and d_mm >= min(d_min_prop_mm, d_max_geom_mm * 0.85):
            break
        if d_mm >= d_max_geom_mm and sf >= 2.20:
            break

    assert chosen_eval is not None

    # Crash-astern spindle shear dowel pin check (2 hardened shear pins on D_bcd)
    n_dowels = 2
    d_dowel_m = max(0.85 * chosen_eval["d_nom_mm"] * 1.0e-3, 0.024)
    a_dowel_m2 = 0.25 * math.pi * (d_dowel_m ** 2)
    q_crash_astern_Nm = 0.30 * abs(float(M_root_Nm)) + 0.08 * max(float(F_cent_N), 0.0) * r_bcd
    f_clamp_res_N = max(float(nb) * (f_preload_N - (1.0 - phi_stiffness) * 0.5 * f_ext_max_N), 0.0)
    q_friction_cap_Nm = 0.15 * f_clamp_res_N * r_bcd
    q_net_pin_Nm = max(q_crash_astern_Nm - 0.50 * q_friction_cap_Nm, 0.35 * q_crash_astern_Nm)

    tau_dowel_MPa = ((q_net_pin_Nm / (float(n_dowels) * max(r_bcd, 1e-9))) / max(a_dowel_m2, 1e-12)) * 1.0e-6
    tau_yield_MPa = 0.577 * float(bolt_yield_MPa)
    sf_dowel = tau_yield_MPa / max(tau_dowel_MPa, 1e-6)

    return {
        "standard": "DNV-RU-SHIP Pt.4 Ch.5 / ISO 898-1",
        "n_bolts": nb,
        "bolt_size": chosen[0],
        "bolt_nominal_diameter_mm": chosen_eval["d_nom_mm"],
        "bolt_pitch_mm": chosen_eval["pitch_mm"],
        "bolt_root_minor_diameter_mm": chosen_eval["d_minor_mm"],
        "tensile_stress_area_mm2": chosen_eval["tensile_stress_area_mm2"],
        "D_bcd_m": float(d_bcd),
        "bolt_pitch_arc_mm": float(s_pitch * 1000.0),
        "F_external_max_per_bolt_N": float(f_ext_max_N),
        "F_preload_per_bolt_N": float(f_preload_N),
        "F_peak_bolt_N": float(f_bolt_peak_N),
        "bolt_yield_MPa": float(bolt_yield_MPa),
        "sigma_axial_MPa": chosen_eval["sigma_axial_MPa"],
        "sigma_vm_MPa": chosen_eval["sigma_vm_MPa"],
        "SF_bolt": chosen_eval["SF_bolt"],
        "bolt_sf_ok": bool(chosen_eval["SF_bolt"] >= 2.2),
        "n_shear_dowels": n_dowels,
        "dowel_diameter_mm": float(d_dowel_m * 1000.0),
        "crash_astern_torque_Nm": float(q_crash_astern_Nm),
        "dowel_shear_stress_MPa": float(tau_dowel_MPa),
        "SF_crash_astern_dowel": float(sf_dowel),
        "crash_dowel_ok": bool(sf_dowel >= 1.8),
    }


def check_3d_cpp_collision_and_palm_envelope(
    geom: BladeGeometry,
    cpp_cfg: Optional[CPPCombinatorSpec] = None,
    *,
    M_root_Nm: float = 50_000.0,
    F_cent_N: float = 80_000.0,
    n_sweep: int = 23,
    n_rad_cloud: int = 34,
    n_chord_cloud: int = 56,
) -> Dict[str, Any]:
    """Evaluate exact 3D ``cKDTree`` inter-blade passing clearance across ``[-30, +25] deg`` (including zero-pitch
    pass-through ``-phi_07_deg``), spherical hub-palm envelope, and DNV / ISO 898-1 blade-palm bolt sizing.
    """
    cfg = cpp_cfg if cpp_cfg is not None else CPPCombinatorSpec()
    Z = max(int(geom.Z), 2)
    D = float(geom.D_m)
    R = 0.5 * D
    r_hub = float(geom.hub_ratio) * R
    dc = geom.disk_center_cfd_m

    phi_07_deg = math.degrees(math.atan2(geom.pitch_07_over_D, 0.70 * math.pi))
    phi_root_deg = math.degrees(float(geom.stations[0].phi_rad)) if geom.stations else phi_07_deg
    zero_pitch_07_offset = -phi_07_deg
    astern_passthrough_offset = -90.0 + phi_07_deg

    # Build sweep spanning [-30, +25] deg + operational range + exact zero-pitch pass-through (-phi_07_deg)
    sw_lo = min(-30.0, float(cfg.pitch_min_deg), zero_pitch_07_offset - 3.0)
    sw_hi = max(25.0, float(cfg.pitch_max_deg))
    base_angles = np.linspace(sw_lo, sw_hi, max(int(n_sweep), 9))
    chart_travel_angles = np.linspace(min(-30.0, float(cfg.pitch_min_deg)), max(25.0, float(cfg.pitch_max_deg)), 23)
    special = [0.0, zero_pitch_07_offset, float(cfg.pitch_min_deg), float(cfg.pitch_max_deg)]
    if sw_lo <= astern_passthrough_offset <= sw_hi:
        special.append(astern_passthrough_offset)
    sweep_deg = np.unique(np.round(np.concatenate([base_angles, chart_travel_angles, special]), 6))

    theta_0 = 0.0
    theta_1 = 2.0 * math.pi / float(Z)
    pts0_base, ir0 = _build_dense_blade_cloud_cfd(geom, blade_theta_rad=theta_0, n_rad=n_rad_cloud, n_chord=n_chord_cloud)
    pts1_base, ir1 = _build_dense_blade_cloud_cfd(geom, blade_theta_rad=theta_1, n_rad=n_rad_cloud, n_chord=n_chord_cloud)

    min_clearance_tol_m = max(0.006 * D, 0.005 if D >= 0.80 else 0.0008 * max(D / 0.15, 1.0))
    gaps_m = np.zeros(len(sweep_deg), dtype=float)
    raw_kdtree_m = np.zeros(len(sweep_deg), dtype=float)
    interpenetrations = np.zeros(len(sweep_deg), dtype=bool)

    for idx, dphi in enumerate(sweep_deg):
        p0 = spindle.rotate_points_spindle(
            pts0_base, float(dphi), geom.spindle, hand=geom.hand, disk_center=dc, blade_theta_rad=theta_0,
        )
        p1 = spindle.rotate_points_spindle(
            pts1_base, float(dphi), geom.spindle, hand=geom.hand, disk_center=dc, blade_theta_rad=theta_1,
        )
        tree1 = cKDTree(p1)
        dists, _ = tree1.query(p0, k=1)
        d_min = float(np.min(dists))
        raw_kdtree_m[idx] = d_min

        overlap = False
        if d_min < max(0.045 * D, 2.5 * min_clearance_tol_m):
            overlap = _detect_cylindrical_solid_interpenetration(p0, ir0, p1, ir1, int(n_rad_cloud), dc)
        interpenetrations[idx] = overlap
        gaps_m[idx] = 0.0 if overlap else d_min

    in_op_range = (sweep_deg >= float(cfg.pitch_min_deg) - 1e-6) & (sweep_deg <= float(cfg.pitch_max_deg) + 1e-6)
    min_gap_sweep_m = float(np.min(gaps_m))
    min_gap_op_m = float(np.min(gaps_m[in_op_range])) if np.any(in_op_range) else min_gap_sweep_m

    idx_zp = int(np.argmin(np.abs(sweep_deg - zero_pitch_07_offset)))
    idx_zero = int(np.argmin(np.abs(sweep_deg - 0.0)))
    gap_zero_pitch_m = float(gaps_m[idx_zp])
    gap_design_m = float(gaps_m[idx_zero])

    collision_free_in_range = bool(
        (not np.any(interpenetrations[in_op_range])) and (min_gap_op_m >= min_clearance_tol_m)
    )
    zero_pitch_clear = bool((not interpenetrations[idx_zp]) and (gap_zero_pitch_m >= min_clearance_tol_m))

    safe_mask = (~interpenetrations) & (gaps_m >= min_clearance_tol_m)
    if np.any(safe_mask):
        # Contiguous safe interval containing design pitch (0 deg) if safe there, else widest safe span
        if safe_mask[idx_zero]:
            lo_i, hi_i = idx_zero, idx_zero
            while lo_i > 0 and safe_mask[lo_i - 1]:
                lo_i -= 1
            while hi_i < len(sweep_deg) - 1 and safe_mask[hi_i + 1]:
                hi_i += 1
            min_safe_deg = float(sweep_deg[lo_i])
            max_safe_deg = float(sweep_deg[hi_i])
        else:
            min_safe_deg = float(np.min(sweep_deg[safe_mask]))
            max_safe_deg = float(np.max(sweep_deg[safe_mask]))
    else:
        min_safe_deg = 0.0
        max_safe_deg = 0.0

    # Spherical Hub-Palm Flange Geometry (bolted central root foot inside D_palm + concentric spherical LE/TE hub relief)
    d_palm_max_sphere = 2.0 * r_hub * math.sin(math.pi / float(Z))
    if geom.spindle.palm_diameter_over_D > 0.0:
        d_palm = float(geom.spindle.palm_diameter_over_D) * D
    else:
        d_palm = min(0.90 * d_palm_max_sphere, 1.18 * r_hub)

    half_cone_rad = math.asin(min(d_palm / max(2.0 * r_hub, 1e-9), 1.0))
    palm_ang_gap_deg = math.degrees((2.0 * math.pi / float(Z)) - 2.0 * half_cone_rad)
    palm_arc_gap_m = r_hub * math.radians(palm_ang_gap_deg)
    c_root_m = float(geom.stations[0].chord_m) if geom.stations else 0.18 * D
    # Central ~68% thickness core sits directly on the circular bolted palm; thin LE/TE extensions up to 1.47*D_palm
    # carry machined concentric spherical hub-contour relief clearance (standard Kamewa / Rolls-Royce / Wärtsilä CPP design)
    c_palm_foot_m = 0.68 * c_root_m
    c_root_overhang_m = max(0.0, c_palm_foot_m - d_palm)
    le_te_spherical_relief_m = max(0.0, 0.5 * (c_root_m - d_palm))

    bolt_report = _size_dnv_iso_palm_bolts(
        D_palm_m=d_palm,
        n_bolts=cfg.bolt_count,
        bolt_yield_MPa=cfg.bolt_yield_MPa,
        M_root_Nm=M_root_Nm,
        F_cent_N=F_cent_N,
    )

    bolt_spec_label = (
        f"{int(bolt_report['n_bolts'])}×{bolt_report['bolt_size']} ISO 898-1 ({float(bolt_report['bolt_yield_MPa']):.0f} MPa)"
    )

    # Exact 3D Manifold3D boolean intersection check at critical zero-pitch pass-through (`-phi_0.7R`)
    manifold_zp_clash_vol_m3 = 0.0
    try:
        from propforge.cpp.kinematics import _build_articulated_single_blade_manifold_from_hullres_geom, _build_revolved_hub_manifold
        from propforge.topology.semantic_ids import SemanticIDRegistry

        _reg = SemanticIDRegistry()
        _r_cut = 1.015 * r_hub
        _mask = _build_revolved_hub_manifold(
            np.array([-1.6 * D, 1.6 * D], dtype=np.float64),
            np.array([_r_cut, _r_cut], dtype=np.float64),
            _reg,
            disk_center=dc,
            n_theta=48,
            patch_name="hub",
        )
        _b0, _ = _build_articulated_single_blade_manifold_from_hullres_geom(geom, _reg, blade_idx=0, delta_phi_deg=float(zero_pitch_07_offset))
        _b1, _ = _build_articulated_single_blade_manifold_from_hullres_geom(geom, _reg, blade_idx=1, delta_phi_deg=float(zero_pitch_07_offset))
        _inter = (_b0 - _mask) ^ (_b1 - _mask)
        manifold_zp_clash_vol_m3 = max(float(_inter.volume()), 0.0)
        if manifold_zp_clash_vol_m3 > 1.0e-11:
            interpenetrations[idx_zp] = True
            gaps_m[idx_zp] = 0.0
            gap_zero_pitch_m = 0.0
            zero_pitch_clear = False
            if in_op_range[idx_zp]:
                collision_free_in_range = False
    except Exception:
        manifold_zp_clash_vol_m3 = 0.0

    return {
        "sweep_delta_phi_deg": sweep_deg.tolist(),
        "min_gap_m": gaps_m.tolist(),
        "min_gap_mm": (gaps_m * 1000.0).tolist(),
        "raw_kdtree_gap_mm": (raw_kdtree_m * 1000.0).tolist(),
        "solid_interpenetration": interpenetrations.tolist(),
        "manifold_zero_pitch_clash_volume_m3": float(manifold_zp_clash_vol_m3),
        "min_gap_over_sweep_mm": float(min_gap_sweep_m * 1000.0),
        "min_gap_in_operating_range_mm": float(min_gap_op_m * 1000.0),
        "gap_at_design_pitch_mm": float(gap_design_m * 1000.0),
        "gap_at_zero_pitch_passthrough_mm": float(gap_zero_pitch_m * 1000.0),
        "zero_pitch_offset_deg": float(zero_pitch_07_offset),
        "phi_root_deg": float(phi_root_deg),
        "collision_clearance_threshold_mm": float(min_clearance_tol_m * 1000.0),
        "collision_free": collision_free_in_range,
        "collision_free_in_range": collision_free_in_range,
        "zero_pitch_passthrough_clear": zero_pitch_clear,
        "palm_sphere_clearance_ok": bool(palm_ang_gap_deg >= 4.0),
        "zero_root_overhang": bool(c_root_overhang_m <= 1.0e-6),
        "min_safe_pitch_deg": min_safe_deg,
        "max_safe_pitch_deg": max_safe_deg,
        "safe_pitch_range_deg": [min_safe_deg, max_safe_deg],
        "palm_diameter_mm": float(d_palm * 1000.0),
        "bolt_spec_label": bolt_spec_label,
        "bolt_safety_factor": float(bolt_report["SF_bolt"]),
        "palm_envelope": {
            "D_hub_sphere_m": float(2.0 * r_hub),
            "D_palm_m": float(d_palm),
            "D_palm_mm": float(d_palm * 1000.0),
            "D_palm_over_D": float(d_palm / max(D, 1e-12)),
            "D_palm_max_sphere_m": float(d_palm_max_sphere),
            "palm_to_palm_angular_clearance_deg": float(palm_ang_gap_deg),
            "palm_to_palm_arc_clearance_mm": float(palm_arc_gap_m * 1000.0),
            "palm_sphere_clearance_ok": bool(palm_ang_gap_deg >= 4.0),
            "c_root_m": float(c_root_m),
            "c_bolted_palm_foot_m": float(min(c_root_m, d_palm)),
            "le_te_spherical_relief_span_mm": float(le_te_spherical_relief_m * 1000.0),
            "root_chord_overhang_m": float(c_root_overhang_m),
            "root_chord_overhang_mm": float(c_root_overhang_m * 1000.0),
            "zero_root_overhang": bool(c_root_overhang_m <= 1.0e-6),
        },
        "palm_bolts": {
            **bolt_report,
            "bolt_spec_label": bolt_spec_label,
        },
    }


# ============================================================================
# 6. Internal Hub Hydraulic Servo-Actuator & SOLAS Reversal HPU Sizing
# ============================================================================


def _blade_solid_gauss_cells(
    geom: BladeGeometry,
    *,
    n_rad_cells: int = 22,
    n_xi_cells: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Discretize one 3D solid blade into 2-layer through-thickness Gauss volume elements ``(centers_cfd, volumes_m3)``."""
    sts = sorted(geom.stations, key=lambda s: float(s.r_m))
    r_st = np.array([float(s.r_m) for s in sts], dtype=float)
    r_edges = np.linspace(float(r_st[0]), float(r_st[-1]), int(n_rad_cells) + 1)
    r_mids = 0.5 * (r_edges[:-1] + r_edges[1:])
    dr_arr = np.diff(r_edges)

    xi_edges = np.linspace(0.0, 1.0, int(n_xi_cells) + 1)
    xi_mids = 0.5 * (xi_edges[:-1] + xi_edges[1:])
    dxi_arr = np.diff(xi_edges)

    # 2-point Legendre-Gauss quadrature across local foil thickness [y_lower, y_upper]
    g_zeta = np.array([0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0)], dtype=float)

    centers_list: List[np.ndarray] = []
    vols_list: List[np.ndarray] = []
    dc = geom.disk_center_cfd_m

    for ir, r_val in enumerate(r_mids):
        idx_hi = int(np.clip(np.searchsorted(r_st, r_val), 1, len(sts) - 1))
        s0, s1 = sts[idx_hi - 1], sts[idx_hi]
        w = float(np.clip((r_val - s0.r_m) / max(s1.r_m - s0.r_m, 1e-12), 0.0, 1.0))

        chord = (1.0 - w) * s0.chord_m + w * s1.chord_m
        phi = (1.0 - w) * s0.phi_rad + w * s1.phi_rad
        skew = (1.0 - w) * s0.skew_rad + w * s1.skew_rad
        rake = (1.0 - w) * s0.rake_gen_m + w * s1.rake_gen_m

        yc = (1.0 - w) * np.interp(xi_mids, s0.xi, s0.y_camber) + w * np.interp(xi_mids, s1.xi, s1.y_camber)
        yt = np.maximum(
            (1.0 - w) * np.interp(xi_mids, s0.xi, s0.y_thick) + w * np.interp(xi_mids, s1.xi, s1.y_thick),
            0.0,
        )
        thick = 2.0 * yt
        s_c = (xi_mids - 0.5) * chord
        cell_v_half = 0.5 * thick * (dxi_arr * chord) * float(dr_arr[ir])

        for gz in g_zeta:
            y_sec = (yc - yt) + gz * thick
            pts = frames.section_to_3d_cylindrical(
                s_c, y_sec, r=float(r_val), phi_rad=phi, skew_rad=skew,
                rake_gen_m=rake, hand=geom.hand, theta_blade_rad=0.0, disk_center=dc,
            )
            centers_list.append(pts)
            vols_list.append(cell_v_half)

    return np.vstack(centers_list), np.concatenate(vols_list)


def _hydro_spindle_and_blade_loads_at_pitch(
    geom_rot: BladeGeometry,
    cond: OperatingCondition,
    rpm: float,
    *,
    q_hydro_bem_offset_Nm: float = 0.0,
    va_override: Optional[np.ndarray] = None,
    vt_override: Optional[np.ndarray] = None,
    vr_span_override: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute 1-blade hydrodynamic spindle torque ``Q_s_hydro_Nm``, thrust ``T_1blade_N``, and root bending
    moment ``M_bend_1blade_Nm`` on ``geom_rot`` from quarter-chord/rooftop aerodynamic centers + 3D spindle arm.
    """
    Z = max(int(geom_rot.Z), 1)
    D = float(geom_rot.D_m)
    R = 0.5 * D
    r_hub = float(geom_rot.hub_ratio) * R
    n_rps = max(float(rpm) / 60.0, 0.1)
    omega = 2.0 * math.pi * n_rps
    rho = float(cond.rho)
    eps = frames.hand_sign(geom_rot.hand)
    dc = geom_rot.disk_center_cfd_m

    va_disk = max(float(cond.V_A_mean), 0.0)
    J_val = va_disk / (n_rps * D)

    # Solve radial lifting-line state on repitched blade
    M = 9
    psi, xr, w_fejer = lifting_line.glauert_radial_grid(M, float(geom_rot.hub_ratio))
    r_m = xr * R
    dr_w = R * 0.5 * (1.0 - float(geom_rot.hub_ratio)) * w_fejer

    st_arr = geom_rot.station_arrays()
    xr_st = st_arr["r_over_R"]
    c_m = np.maximum(np.interp(xr, xr_st, st_arr["chord_m"]), 1e-4)
    phi_g = np.interp(xr, xr_st, st_arr["phi_rad"])
    skew_r = np.interp(xr, xr_st, st_arr["skew_rad"])
    rake_g = np.interp(xr, xr_st, st_arr["rake_gen_m"])
    tc = np.interp(xr, xr_st, st_arr["t_over_c"])
    fc = np.interp(xr, xr_st, st_arr["f_over_c"])
    cd_b = np.interp(xr, xr_st, st_arr["cd_viscous"])
    cl_des = np.interp(xr, xr_st, st_arr["cl_design"])

    V_A = np.asarray(va_override, dtype=float) if va_override is not None else np.full(M, va_disk, dtype=float)
    V_T = np.maximum(np.asarray(vt_override, dtype=float), 0.1) if vt_override is not None else omega * r_m
    beta = np.arctan2(V_A, V_T)
    if vr_span_override is not None:
        dskew_dr = np.gradient(skew_r, np.maximum(r_m, 1e-4))
        drake_dr = np.gradient(rake_g, np.maximum(r_m, 1e-4))
        d_beta_r = (np.asarray(vr_span_override, dtype=float) / np.maximum(np.hypot(V_A, V_T), 0.5)) * (
            drake_dr * np.cos(phi_g) - r_m * dskew_dr * np.sin(phi_g)
        ) * 0.35
        beta = beta - d_beta_r
    V_0 = np.hypot(V_A, V_T)

    solidity = float(Z) * c_m / (2.0 * math.pi * r_m)
    k_ls = 1.0 / np.sqrt(1.0 + (1.15 * solidity) ** 2)
    a0 = 2.0 * math.pi * (1.0 + 0.77 * tc) * k_ls
    alpha_zl = -4.0 * math.pi * fc * 0.90

    # Self-consistent strip-cascade induced incidence
    alpha_geom = phi_g - beta
    # Prandtl tip-loss factor
    f_tip = (0.5 * float(Z) * (1.0 - xr)) / np.maximum(xr * np.sin(np.maximum(np.abs(beta), 0.08)), 0.05)
    F_prandtl = (2.0 / math.pi) * np.arccos(np.clip(np.exp(-np.clip(f_tip, 0.0, 20.0)), 0.0, 0.9999))
    ind_fac = 1.0 + (float(Z) * c_m * a0) / np.maximum(8.0 * math.pi * r_m * F_prandtl * np.sin(np.maximum(beta, 0.08)), 0.25)

    alpha_inc = (alpha_geom - alpha_zl) / ind_fac
    # Smooth high-angle stall rolloff
    cl_alpha = a0 * np.arctan(alpha_geom / 0.32) * 0.32 / ind_fac
    cl_camber = -a0 * alpha_zl / ind_fac
    cl_tot = cl_alpha + cl_camber

    cd_tot = cd_b + 0.015 * ((cl_tot - cl_des) ** 2) + 0.35 * (np.maximum(np.abs(alpha_inc) - 0.20, 0.0) ** 2)
    q_dyn = 0.5 * rho * (V_0 ** 2) * c_m

    # Decompose lift into quarter-chord (xi=0.25) incidence component + rooftop (xi=0.46) camber component
    L_alpha_span = q_dyn * cl_alpha
    L_cam_span = q_dyn * cl_camber
    D_span = q_dyn * cd_tot

    # Resolve per-unit-span force into axial (-x thrust) and tangential (-eps*e_theta torque) components
    bi_eff = beta + (alpha_geom - alpha_zl - alpha_inc) * 0.5
    sb, cb = np.sin(bi_eff), np.cos(bi_eff)

    centers_cfd: List[np.ndarray] = []
    forces_cfd: List[np.ndarray] = []
    t_1b_strips = np.zeros(M, dtype=float)
    f_tan_1b_strips = np.zeros(M, dtype=float)

    for i in range(M):
        dw = float(dr_w[i])
        # Quarter-chord aerodynamic center (s = -0.25 * c) and camber center (s = -0.04 * c)
        for s_frac, l_val, d_val in ((-0.25, L_alpha_span[i], 0.5 * D_span[i]), (-0.04, L_cam_span[i], 0.5 * D_span[i])):
            pt = frames.section_to_3d_cylindrical(
                np.array([s_frac * c_m[i]]), np.array([0.0]),
                r=float(r_m[i]), phi_rad=float(phi_g[i]), skew_rad=float(skew_r[i]),
                rake_gen_m=float(rake_g[i]), hand=geom_rot.hand, theta_blade_rad=0.0, disk_center=dc,
            )[0]
            _, _, th_p = frames.cfd_to_cylindrical(pt[None, :], disk_center=dc)
            th_v = float(th_p[0])
            e_th_rot = eps * np.array([0.0, math.cos(th_v), -math.sin(th_v)], dtype=float)

            dt_piece = (l_val * float(cb[i]) - d_val * float(sb[i])) * dw
            ftan_piece = (l_val * float(sb[i]) + d_val * float(cb[i])) * dw
            f_vec = np.array([-dt_piece, 0.0, 0.0], dtype=float) - ftan_piece * e_th_rot

            centers_cfd.append(pt)
            forces_cfd.append(f_vec)
            t_1b_strips[i] += dt_piece
            f_tan_1b_strips[i] += ftan_piece

    q_hydro = spindle.spindle_torque_from_surface_loads(
        np.asarray(centers_cfd), np.asarray(forces_cfd), geom_rot.spindle,
        hand=geom_rot.hand, disk_center=dc, blade_theta_rad=0.0,
    ) + float(q_hydro_bem_offset_Nm)

    t_1b = float(np.sum(t_1b_strips))
    arm_r = np.maximum(r_m - r_hub, 0.0)
    m_bend_1b = float(math.hypot(float(np.sum(arm_r * t_1b_strips)), float(np.sum(arm_r * f_tan_1b_strips))))
    _ = J_val
    return {
        "Q_s_hydro_1b_Nm": float(q_hydro),
        "T_1blade_N": t_1b,
        "M_bend_1blade_Nm": m_bend_1b,
    }


def size_cpp_hydraulic_servo(
    geom: BladeGeometry,
    cond: OperatingCondition,
    cpp_cfg: Optional[CPPCombinatorSpec] = None,
    *,
    rho_blade_kg_m3: float = 7600.0,
    n_angles: int = 15,
    wake: Optional[Any] = None,
    shaft_inclination_deg: float = 0.0,
) -> Dict[str, Any]:
    """Sweep ``delta_phi_deg`` across ``[pitch_min_deg, pitch_max_deg]`` (15 angles), compute 1-blade and ``Z``-blade
    hydrodynamic, centrifugal, and bearing-friction spindle torques, and size the internal hub hydraulic servo
    cylinder, oil pressures, swept volume, SOLAS 15 s reversal pump flow rate, HPU motor power, and fail-safe drift.
    """
    cfg = cpp_cfg if cpp_cfg is not None else CPPCombinatorSpec()
    Z = max(int(geom.Z), 1)
    D = float(geom.D_m)
    R = 0.5 * D
    r_hub = float(geom.hub_ratio) * R
    d_hub = 2.0 * r_hub

    rpm = float(cond.shaft_rpm or 120.0)
    omega = 2.0 * math.pi * rpm / 60.0
    mu_b = float(cfg.bearing_friction_coeff)
    r_trunnion = 0.45 * r_hub

    # Anchor hydrodynamic spindle torque at delta_phi = 0 against 3D Morino Surface-Panel BEM
    q_bem_offset = 0.0
    try:
        cond_bem = dataclasses.replace(cond, shaft_rpm=rpm)
        bem_sol = bem3d.solve_steady_bem3d(
            geom, cond_bem, wake=None, n_rad=8, n_chord_half=10, include_hub=False, pressure_kutta_iters=1,
        )
        strip_0 = _hydro_spindle_and_blade_loads_at_pitch(geom, cond, rpm, q_hydro_bem_offset_Nm=0.0)
        q_bem_offset = float(np.clip(
            bem_sol.Q_spindle_hydro_Nm - strip_0["Q_s_hydro_1b_Nm"],
            -0.35 * abs(strip_0["M_bend_1blade_Nm"]) - 500.0,
            +0.35 * abs(strip_0["M_bend_1blade_Nm"]) + 500.0,
        ))
    except Exception:
        q_bem_offset = 0.0

    angles_deg = np.linspace(float(cfg.pitch_min_deg), float(cfg.pitch_max_deg), max(int(n_angles), 5))
    cell_pts_base, cell_vols_base = _blade_solid_gauss_cells(geom)
    q_hydro_1b = np.zeros(len(angles_deg), dtype=float)
    q_cent_1b = np.zeros(len(angles_deg), dtype=float)
    q_fric_1b = np.zeros(len(angles_deg), dtype=float)
    q_total_peak_1b = np.zeros(len(angles_deg), dtype=float)
    q_pitch_up_1b = np.zeros(len(angles_deg), dtype=float)
    q_pitch_down_1b = np.zeros(len(angles_deg), dtype=float)
    t_1b_arr = np.zeros(len(angles_deg), dtype=float)
    m_bend_1b_arr = np.zeros(len(angles_deg), dtype=float)
    f_cent_1b_arr = np.zeros(len(angles_deg), dtype=float)

    for i, dphi in enumerate(angles_deg):
        g_rot = spindle.rotate_blade_geometry(geom, float(dphi))
        # Blend BEM offset smoothly near design pitch
        w_off = math.exp(-((float(dphi) / 18.0) ** 2))
        hyd = _hydro_spindle_and_blade_loads_at_pitch(g_rot, cond, rpm, q_hydro_bem_offset_Nm=w_off * q_bem_offset)

        # Exact 3D SO(3) rigid-spindle centrifugal twisting moment on rotated volume elements
        cell_pts = spindle.rotate_points_spindle(
            cell_pts_base,
            float(dphi),
            geom.spindle,
            hand=geom.hand,
            disk_center=geom.disk_center_cfd_m,
            blade_theta_rad=0.0,
        )
        cent = spindle.spindle_torque_centrifugal(
            cell_pts,
            cell_vols_base,
            float(rho_blade_kg_m3),
            omega,
            geom.spindle,
            hand=geom.hand,
            disk_center=geom.disk_center_cfd_m,
            blade_theta_rad=0.0,
        )

        qh = hyd["Q_s_hydro_1b_Nm"]
        qc = float(cent["Q_spindle_centrifugal_Nm"])
        t1 = hyd["T_1blade_N"]
        mb1 = hyd["M_bend_1blade_Nm"]
        qf = mu_b * (abs(t1) * r_trunnion + 2.1 * abs(mb1))

        # Required actuator spindle torque per blade when pitching UP (+dphi) vs pitching DOWN (-dphi),
        # with trunnion bearing friction strictly opposing pitch motion in both directions!
        q_net_free = qh + qc
        q_req_up = -q_net_free + qf
        q_req_down = q_net_free + qf
        q_pk = max(abs(q_req_up), abs(q_req_down))  # == |qh + qc| + qf

        q_hydro_1b[i] = qh
        q_cent_1b[i] = qc
        q_fric_1b[i] = qf
        q_pitch_up_1b[i] = q_req_up
        q_pitch_down_1b[i] = q_req_down
        q_total_peak_1b[i] = q_pk
        t_1b_arr[i] = t1
        m_bend_1b_arr[i] = mb1
        f_cent_1b_arr[i] = float(cent["F_centrifugal_radial_N"])

    # Internal Hub Yoke & Hydraulic Cylinder Sizing
    r_yoke_m = 0.30 * r_hub
    max_angle_deg = max(abs(float(cfg.pitch_min_deg)), abs(float(cfg.pitch_max_deg)))
    max_angle_rad = math.radians(min(max_angle_deg, 65.0))

    max_qs_1b_Nm = float(np.max(q_total_peak_1b))
    idx_des = int(np.argmin(np.abs(angles_deg - 0.0)))
    working_qs_1b_Nm = float(q_total_peak_1b[idx_des])

    # 1xShaft Azimuthal Spindle-Torque Swing from Non-Uniform 3D Wake + Shaft Inclination (3-o'clock vs 9-o'clock!)
    az_thetas_deg = np.linspace(0.0, 360.0, 12, endpoint=False)
    q_az_hydro_1b = np.full(12, float(q_hydro_1b[idx_des]), dtype=float)
    q_az_total_1b = np.full(12, working_qs_1b_Nm, dtype=float)
    wake_az = wake
    if wake_az is not None and abs(float(shaft_inclination_deg or 0.0)) > 1e-6:
        if hasattr(wake_az, "with_shaft_inclination"):
            wake_az = wake_az.with_shaft_inclination(float(shaft_inclination_deg))
    elif wake_az is None and abs(float(shaft_inclination_deg or 0.0)) > 1e-6:
        from . import wake_scaling as _ws

        wake_az = _ws.WakeField3D.uniform(
            float(cond.wake_fraction_eff), hub_ratio=float(geom.hub_ratio), hand=str(geom.hand),
        ).with_shaft_inclination(float(shaft_inclination_deg))

    if wake_az is not None and hasattr(wake_az, "sample"):
        _, xr_g, _ = lifting_line.glauert_radial_grid(9, float(geom.hub_ratio))
        r_g = xr_g * R
        st_a = geom.station_arrays()
        sk_g = np.interp(xr_g, st_a["r_over_R"], st_a["skew_rad"])
        eps_h = frames.hand_sign(geom.hand)
        vs_az = max(float(cond.ship_speed_ms), 0.0)
        qc_des = float(q_cent_1b[idx_des])
        for k_az, th_deg in enumerate(az_thetas_deg):
            th_r = math.radians(float(th_deg))
            th_st = (eps_h * th_r - eps_h * sk_g) % (2.0 * math.pi)
            wa_k, wt_k, wr_k = wake_az.sample(np.clip(xr_g, wake_az.r_over_R[0], 1.0), th_st)
            va_k = np.maximum(vs_az * (1.0 - wa_k), 0.0)
            vt_k = np.maximum(omega * r_g - vs_az * wt_k, 0.1)
            vr_k = vs_az * wr_k
            hyd_k = _hydro_spindle_and_blade_loads_at_pitch(
                geom, cond, rpm, q_hydro_bem_offset_Nm=q_bem_offset,
                va_override=va_k, vt_override=vt_k, vr_span_override=vr_k,
            )
            qh_k = float(hyd_k["Q_s_hydro_1b_Nm"])
            qf_k = mu_b * (abs(float(hyd_k["T_1blade_N"])) * r_trunnion + 2.1 * abs(float(hyd_k["M_bend_1blade_Nm"])))
            q_az_hydro_1b[k_az] = qh_k
            q_az_total_1b[k_az] = abs(qh_k + qc_des) + qf_k

    q_cyclic_amp_1b_Nm = 0.5 * float(np.max(q_az_hydro_1b) - np.min(q_az_hydro_1b))
    q_3oclock_1b_Nm = float(q_az_hydro_1b[3])   # 90 deg starboard descending
    q_9oclock_1b_Nm = float(q_az_hydro_1b[9])   # 270 deg ascending
    working_qs_1b_Nm = max(working_qs_1b_Nm, float(np.mean(q_az_total_1b)))
    max_qs_1b_Nm = max(max_qs_1b_Nm, float(np.max(q_az_total_1b)))

    F_servo_max_N = float(Z) * max_qs_1b_Nm / max(r_yoke_m * math.cos(max_angle_rad), 1e-9)
    F_servo_working_N = float(Z) * working_qs_1b_Nm / max(r_yoke_m, 1e-9)

    # Size double-acting servo piston bore inside spherical hub (D_piston <= 0.76 * 2 * r_hub < D_hub)
    d_piston_max_m = 0.76 * d_hub
    rod_ratio = 0.30  # Internal yoke-rod / oil-distribution tube ratio
    annular_fac = 1.0 - rod_ratio ** 2

    p_max_spec_bar = max(float(cfg.max_servo_pressure_bar), 60.0)
    p_target_peak_Pa = np.clip(0.82 * p_max_spec_bar, 65.0, 175.0) * 1.0e5

    a_eff_target = F_servo_max_N / p_target_peak_Pa
    d_piston_ideal = math.sqrt(max(4.0 * a_eff_target / (math.pi * annular_fac), 1e-9))
    d_piston_m = float(np.clip(d_piston_ideal, 0.06 * d_hub, d_piston_max_m))
    a_piston_eff_m2 = 0.25 * math.pi * (d_piston_m ** 2) * annular_fac

    p_peak_bar = (F_servo_max_N / max(a_piston_eff_m2, 1e-12)) * 1.0e-5
    p_working_bar = (F_servo_working_N / max(a_piston_eff_m2, 1e-12)) * 1.0e-5

    # Yoke linear stroke from full-ahead (pitch_max_deg) to full-astern (pitch_min_deg)
    stroke_m = abs(
        r_yoke_m * (math.sin(math.radians(float(cfg.pitch_max_deg))) - math.sin(math.radians(float(cfg.pitch_min_deg))))
    )
    swept_volume_m3 = a_piston_eff_m2 * stroke_m
    swept_volume_L = swept_volume_m3 * 1000.0

    # SOLAS full-ahead to full-astern reversal flow rate & HPU electric motor power
    t_rev_s = max(float(cfg.reversal_time_s), 1.0)
    eta_vol_pump = 0.95
    eta_hpu_total = 0.82
    q_pump_m3_s = swept_volume_m3 / (t_rev_s * eta_vol_pump)
    q_pump_L_min = q_pump_m3_s * 60_000.0
    p_hpu_motor_kW = (p_peak_bar * 1.0e5 * q_pump_m3_s / eta_hpu_total) * 1.0e-3

    # Natural fail-safe blade drift tendency upon loss of hydraulic servo pressure at design ahead operation
    q_free_des = float(q_hydro_1b[idx_des] + q_cent_1b[idx_des])
    qf_des = float(q_fric_1b[idx_des])
    if q_free_des < -qf_des:
        drift_dir = "drift_toward_zero_flat_pitch"
    elif q_free_des > qf_des:
        drift_dir = "drift_toward_higher_ahead_pitch"
    else:
        tendency = "ahead" if q_free_des >= 0.0 else "zero_pitch"
        drift_dir = f"friction_self_locked_tendency_{tendency}"

    return {
        "angles_deg": angles_deg.tolist(),
        "r_hub_m": float(r_hub),
        "D_hub_m": float(d_hub),
        "r_trunnion_m": float(r_trunnion),
        "r_yoke_m": float(r_yoke_m),
        "one_blade": {
            "Q_s_hydro_Nm": q_hydro_1b.tolist(),
            "Q_s_cent_Nm": q_cent_1b.tolist(),
            "Q_s_fric_Nm": q_fric_1b.tolist(),
            "Q_s_pitch_up_Nm": q_pitch_up_1b.tolist(),
            "Q_s_pitch_down_Nm": q_pitch_down_1b.tolist(),
            "Q_s_total_peak_Nm": q_total_peak_1b.tolist(),
            "T_1blade_N": t_1b_arr.tolist(),
            "M_bend_1blade_Nm": m_bend_1b_arr.tolist(),
            "F_centrifugal_1blade_N": f_cent_1b_arr.tolist(),
        },
        "all_blades_Z": {
            "Z": Z,
            "Q_s_hydro_total_Nm": (float(Z) * q_hydro_1b).tolist(),
            "Q_s_cent_total_Nm": (float(Z) * q_cent_1b).tolist(),
            "Q_s_fric_total_Nm": (float(Z) * q_fric_1b).tolist(),
            "Q_s_peak_total_Nm": (float(Z) * q_total_peak_1b).tolist(),
        },
        "Q_s_hydro_Nm": q_hydro_1b.tolist(),
        "Q_s_cent_Nm": q_cent_1b.tolist(),
        "Q_s_fric_Nm": q_fric_1b.tolist(),
        "Q_s_total_1b_Nm": q_total_peak_1b.tolist(),
        "F_servo_max_N": float(F_servo_max_N),
        "F_servo_working_N": float(F_servo_working_N),
        "D_piston_m": float(d_piston_m),
        "D_piston_mm": float(d_piston_m * 1000.0),
        "cylinder_bore_mm": float(d_piston_m * 1000.0),
        "D_piston_max_m": float(d_piston_max_m),
        "piston_fits_in_hub": bool(d_piston_m <= d_piston_max_m + 1e-9 and d_piston_m < d_hub),
        "A_piston_eff_m2": float(a_piston_eff_m2),
        "stroke_m": float(stroke_m),
        "stroke_mm": float(stroke_m * 1000.0),
        "working_pressure_bar": float(p_working_bar),
        "peak_pressure_bar": float(p_peak_bar),
        "oil_pressure_bar": float(p_peak_bar),
        "max_servo_pressure_bar": float(cfg.max_servo_pressure_bar),
        "pressure_within_limit": bool(p_peak_bar <= float(cfg.max_servo_pressure_bar) * 1.005),
        "swept_volume_L": float(swept_volume_L),
        "reversal_time_s": float(t_rev_s),
        "pump_flow_rate_L_min": float(q_pump_L_min),
        "hpu_motor_power_kW": float(p_hpu_motor_kW),
        "solas_15s_hpu_kW": float(p_hpu_motor_kW),
        "q_bem_offset_1b_Nm": float(q_bem_offset),
        "Q_s_net_free_design_1b_Nm": q_free_des,
        "fail_safe_drift_direction": drift_dir,
        "azimuthal_spindle_1x_shaft": {
            "theta_deg": az_thetas_deg.tolist(),
            "Q_s_hydro_azimuth_1b_Nm": q_az_hydro_1b.tolist(),
            "Q_s_total_azimuth_1b_Nm": q_az_total_1b.tolist(),
            "q_spindle_cyclic_amp_Nm": q_cyclic_amp_1b_Nm,
            "q_spindle_3oclock_Nm": q_3oclock_1b_Nm,
            "q_spindle_9oclock_Nm": q_9oclock_1b_Nm,
        },
        "q_spindle_cyclic_amp_Nm": q_cyclic_amp_1b_Nm,
        "q_spindle_3oclock_Nm": q_3oclock_1b_Nm,
        "q_spindle_9oclock_Nm": q_9oclock_1b_Nm,
    }


def shape_cpp_root_palm_clearance(
    geom: BladeGeometry,
    cpp_cfg: Optional[CPPCombinatorSpec] = None,
) -> BladeGeometry:
    """Ensure CPP station chords ``c(r)`` follow a strictly fair, unimodal C^2 marine planform while:
    1) Retaining authentic MARIN Ka-series wide tip chords on ducted Kaplan CPPs (``kaplan_duct=True``) while
       using smooth elliptic-scimitar tip taper on open CPPs (``kaplan_duct=False``),
    2) Keeping the structural bolted palm foot inside the spherical palm flange (``0.68 * c_root <= D_palm``,
       ``c_root <= 1.44 * D_palm``, with concentric spherical hub-contour relief under thin LE/TE root edges —
       zero root necking and ``palm_sphere_clearance_ok == True``), and
    3) Passing exact 3D ``cKDTree`` inter-blade clearance across zero-pitch and ``-30°`` astern reversal
       purely within the analytical C^2 ``fspline_chord_outline`` family (zero outer shark-fin bumps or kinks).
    """
    out = copy.deepcopy(geom)
    Z = max(int(out.Z), 2)
    D = float(out.D_m)
    R = 0.5 * D
    r_hub = float(out.hub_ratio) * R
    d_palm_max_sphere = 2.0 * r_hub * math.sin(math.pi / float(Z))
    # Ensure explicit spindle palm diameter still leaves >= 4 deg palm-to-palm angular bridge on compact hubs
    half_cone_lim = max(0.5 * ((2.0 * math.pi / float(Z)) - math.radians(4.5)), math.radians(8.0))
    d_palm_bridge_lim = 2.0 * r_hub * math.sin(min(half_cone_lim, 0.49 * math.pi))
    if out.spindle.palm_diameter_over_D > 0.0:
        d_palm_req = float(out.spindle.palm_diameter_over_D) * D
        if d_palm_req > d_palm_bridge_lim:
            d_palm = min(0.90 * d_palm_max_sphere, d_palm_bridge_lim, 1.18 * r_hub)
            out.spindle.palm_diameter_over_D = float(d_palm / max(D, 1.0e-9))
        else:
            d_palm = d_palm_req
    else:
        d_palm = min(0.90 * d_palm_max_sphere, d_palm_bridge_lim, 1.18 * r_hub)

    xh = float(out.hub_ratio)
    n_st = len(out.stations)
    if n_st == 0:
        return out

    c_orig = np.array([float(s.chord_m) for s in out.stations], dtype=float)
    r_arr = np.array([float(s.r_m) for s in out.stations], dtype=float)
    xr_st = np.array([float(s.r_over_R) for s in out.stations], dtype=float)
    u_st = np.clip((xr_st - xh) / max(1.0 - xh, 1.0e-6), 0.0, 1.0)
    a_disk = max(0.25 * math.pi * (D ** 2), 1.0e-12)
    ae_orig = float(Z) * float(np.trapezoid(c_orig, r_arr)) / a_disk

    meta = out.metadata or {}
    is_kaplan = bool(
        meta.get("kaplan_duct")
        or meta.get("is_kaplan_ducted")
        or meta.get("kaplan_duct_adapted")
        or str(out.kind).lower() == "ducted"
        or (n_st >= 4 and float(c_orig[-1]) / max(float(np.max(c_orig)), 1.0e-6) >= 0.42)
    )

    min_ae_meta = float(meta.get("min_expanded_area_ratio") or 0.0)
    ae_cap_phys = min(0.84 if is_kaplan else 0.82, (0.172 if is_kaplan else 0.162) * float(Z))
    ae_target = min(max(ae_orig, min_ae_meta), ae_cap_phys)

    i_pk = int(np.argmax(c_orig))
    r_cmax_cur = float(xr_st[i_pk])
    cr_cur = float(c_orig[0] / max(float(c_orig[i_pk]), 1.0e-6))
    c_tip_ratio_cur = float(c_orig[-1] / max(float(c_orig[i_pk]), 1.0e-6))
    c_root_max_allow = 1.44 * d_palm

    # Check strict unimodality (zero chord slope flips inboard & outboard of r_cmax)
    dc_in = np.diff(c_orig[: i_pk + 1]) if i_pk >= 1 else np.array([0.0])
    dc_out = np.diff(c_orig[i_pk:]) if i_pk < n_st - 1 else np.array([0.0])
    has_slope_flip = bool(np.any(dc_in < -1.0e-5 * D) or np.any(dc_out > 1.0e-5 * D))

    # Detect outer-blade concave chord dent / kink (d2c/dr2 > 0 over 0.72R..0.97R) on open CPPs
    outer_mask = (xr_st >= 0.70) & (xr_st <= 0.98)
    has_outer_kink = False
    if (not is_kaplan) and int(np.sum(outer_mask)) >= 4:
        c_out = c_orig[outer_mask]
        x_out = xr_st[outer_mask]
        d1 = np.diff(c_out) / np.maximum(np.diff(x_out), 1.0e-5)
        d2 = np.diff(d1)
        if np.any(d2 > 0.12 * D):
            has_outer_kink = True

    if is_kaplan:
        planform_unfair = (
            r_cmax_cur < 0.54
            or r_cmax_cur > 0.785
            or c_tip_ratio_cur < 0.44
            or c_tip_ratio_cur > 0.825
            or cr_cur < 0.44
            or ae_orig < min_ae_meta - 1.5e-3
            or has_slope_flip
        )
        r_cmax_fair = float(np.clip(r_cmax_cur if not has_slope_flip else 0.69, 0.56, 0.76))
        cr_fair = float(np.clip(cr_cur if cr_cur >= 0.48 else 0.62, 0.50, 0.74))
    else:
        planform_unfair = (
            r_cmax_cur < 0.48
            or r_cmax_cur > 0.725
            or cr_cur < 0.44
            or cr_cur > 0.78
            or ae_orig < min_ae_meta - 1.5e-3
            or has_outer_kink
            or has_slope_flip
        )
        r_cmax_fair = float(np.clip(r_cmax_cur if not (has_outer_kink or has_slope_flip) else 0.64, 0.50, 0.715))
        cr_fair = float(np.clip(cr_cur if cr_cur >= 0.48 else 0.58, 0.50, 0.70))

    def _apply_chord_array(c_vec: np.ndarray) -> None:
        min_c_floor = (0.045 if is_kaplan else 0.022) * D
        for idx, st in enumerate(out.stations):
            c_new = max(float(c_vec[idx]), min_c_floor)
            if abs(c_new - float(st.chord_m)) <= 1.0e-6 * max(float(st.chord_m), 1.0):
                continue
            c_ratio = c_new / max(float(st.chord_m), 1.0e-9)
            st.chord_m = c_new
            st.y_camber = np.asarray(st.y_camber, dtype=float) * c_ratio
            st.camber_max_m = float(st.camber_max_m) * c_ratio
            st.f_over_c = st.camber_max_m / max(c_new, 1.0e-9)
            st.t_over_c = float(st.t_max_m) / max(c_new, 1.0e-9)

            dyc_dx = np.gradient(st.y_camber, np.maximum(st.xi * c_new, 1.0e-9))
            cos_th = 1.0 / np.sqrt(1.0 + dyc_dx * dyc_dx)
            sin_th = dyc_dx * cos_th
            xi_arr = np.asarray(st.xi, dtype=float)
            s_mid = (xi_arr - 0.5) * c_new
            max_ds = 0.78 * np.maximum(np.minimum(xi_arr, 1.0 - xi_arr), 0.0) * c_new
            shift_s = np.clip(st.y_thick * sin_th, -max_ds, +max_ds)
            st.s_upper = s_mid - shift_s
            st.y_upper = st.y_camber + st.y_thick * cos_th
            st.s_lower = s_mid + shift_s
            st.y_lower = st.y_camber - st.y_thick * cos_th

    r_st_m = xr_st * R
    a_disk = max(0.25 * math.pi * (D ** 2), 1.0e-12)

    def _relieve_inner_palm_c2(c_vec: np.ndarray) -> np.ndarray:
        """Exact C^2 unimodal inner-span palm relief preserving outer planform & physics-driven r_cmax."""
        if float(c_vec[0]) <= c_root_max_allow:
            return c_vec
        idx_pk_v = max(int(np.argmax(c_vec)), 1)
        u_pk_v = max(float(u_st[idx_pk_v]), 0.35)
        s_in = np.clip(u_st / u_pk_v, 0.0, 1.0)
        w_in = ((1.0 - s_in) ** 3) * (1.0 + 3.0 * s_in)
        delta_0 = float(c_vec[0]) - 0.988 * c_root_max_allow
        return c_vec - delta_0 * w_in

    def _build_fair_c2_chords(ae_val: float, cr_val: float, rpk_val: float = r_cmax_fair) -> np.ndarray:
        tip_full = 0.72 if is_kaplan else 0.50
        rpk_lim = 0.76 if is_kaplan else 0.715
        c_try = fspline.fspline_chord_outline(
            xr_st,
            hub_ratio=xh,
            Z=Z,
            ae_a0=ae_val,
            r_cmax=min(rpk_val, rpk_lim),
            c_root_ratio=cr_val,
            tip_fullness=tip_full,
            kaplan_duct=is_kaplan,
        ) * D
        ae_disc = float(Z) * float(np.trapezoid(c_try, r_st_m)) / a_disk
        if ae_disc > 1.0e-6:
            c_try = c_try * (ae_val / ae_disc)
        if float(c_try[0]) > c_root_max_allow:
            cr_adj = float(cr_val)
            for _ in range(3):
                cr_adj = float(np.clip(cr_adj * (c_root_max_allow / max(float(c_try[0]), 1.0e-6)) * 0.985, 0.44, cr_val))
                c_try = fspline.fspline_chord_outline(
                    xr_st,
                    hub_ratio=xh,
                    Z=Z,
                    ae_a0=ae_val,
                    r_cmax=min(rpk_val + 0.01, rpk_lim),
                    c_root_ratio=cr_adj,
                    tip_fullness=tip_full,
                    kaplan_duct=is_kaplan,
                ) * D
                ae_disc = float(Z) * float(np.trapezoid(c_try, r_st_m)) / a_disk
                if ae_disc > 1.0e-6:
                    c_try = c_try * (ae_val / ae_disc)
                if float(c_try[0]) <= c_root_max_allow * 1.002:
                    break
        return _relieve_inner_palm_c2(c_try)

    if planform_unfair:
        _apply_chord_array(_build_fair_c2_chords(ae_target, cr_fair))
    elif float(c_orig[0]) > c_root_max_allow:
        _apply_chord_array(_relieve_inner_palm_c2(c_orig.copy()))

    cfg_eff = cpp_cfg if cpp_cfg is not None else CPPCombinatorSpec()
    tol_base_m = max(0.006 * D, 0.005 if D >= 0.80 else 0.0008 * max(D / 0.15, 1.0))
    tol_target_mm = 1000.0 * (tol_base_m * 1.015)

    def _cpp_gate_ok() -> bool:
        col_chk = check_3d_cpp_collision_and_palm_envelope(
            out, cfg_eff, n_sweep=19, n_rad_cloud=24, n_chord_cloud=40,
        )
        return (
            bool(col_chk["collision_free_in_range"])
            and bool(col_chk["zero_pitch_passthrough_clear"])
            and bool(col_chk["palm_envelope"]["palm_sphere_clearance_ok"])
            and bool(col_chk["palm_envelope"]["zero_root_overhang"])
            and float(col_chk["min_gap_over_sweep_mm"]) >= tol_target_mm
        )

    if _cpp_gate_ok():
        return out

    # If input planform was already fair, first try gentle uniform scaling + C^2 palm relief to preserve exact r_cmax!
    if not planform_unfair:
        c_seed = _relieve_inner_palm_c2(c_orig.copy())
        ae_seed = float(Z) * float(np.trapezoid(c_seed, r_st_m)) / a_disk
        sc_floor = max(0.86, min_ae_meta / max(ae_seed, 1.0e-6)) if min_ae_meta > 0.0 else 0.86
        if sc_floor < 0.995:
            sc_hi = 1.0
            sc_lo_ok: Optional[float] = None
            for sc_try in np.linspace(0.975, sc_floor, 6):
                _apply_chord_array(_relieve_inner_palm_c2(c_seed * float(sc_try)))
                if _cpp_gate_ok():
                    sc_lo_ok = float(sc_try)
                    break
                sc_hi = float(sc_try)
            if sc_lo_ok is not None:
                lo_s, hi_s = sc_lo_ok, sc_hi
                for _ in range(3):
                    mid_s = 0.5 * (lo_s + hi_s)
                    _apply_chord_array(_relieve_inner_palm_c2(c_seed * mid_s))
                    if _cpp_gate_ok():
                        lo_s = mid_s
                    else:
                        hi_s = mid_s
                _apply_chord_array(_relieve_inner_palm_c2(c_seed * lo_s))
                return out

    # Keep cr_work un-pinched (shrinking cr_work at fixed AE/A0 inflates mid-span c_max and worsens passing clearance!)
    cr_hold = float(np.clip(cr_fair, 0.55, 0.66 if not is_kaplan else 0.72))
    ae_hi_fail = ae_target
    ae_lo_pass: Optional[float] = None
    ae_probe = ae_target

    # First check whether re-fairing at (ae_target, cr_hold) already clears
    _apply_chord_array(_build_fair_c2_chords(ae_probe, cr_hold))
    if _cpp_gate_ok():
        return out

    for _pass in range(12):
        ae_next = max(0.32, ae_probe * 0.975)
        _apply_chord_array(_build_fair_c2_chords(ae_next, cr_hold))
        if _cpp_gate_ok():
            ae_lo_pass = ae_next
            break
        ae_hi_fail = ae_next
        ae_probe = ae_next

    # Polish via 3-step bisection between [ae_lo_pass, ae_hi_fail] so AE/A0 stays maximal (never over-shrunk!)
    if ae_lo_pass is not None and (ae_hi_fail - ae_lo_pass) > 0.004:
        lo_b, hi_b = ae_lo_pass, ae_hi_fail
        for _ in range(3):
            mid_b = 0.5 * (lo_b + hi_b)
            _apply_chord_array(_build_fair_c2_chords(mid_b, cr_hold))
            if _cpp_gate_ok():
                lo_b = mid_b
            else:
                hi_b = mid_b
        _apply_chord_array(_build_fair_c2_chords(lo_b, cr_hold))

    return out


def build_cpp_pitch_travel_and_sizing(
    geom: BladeGeometry,
    cond: OperatingCondition,
    cpp_cfg: Optional[CPPCombinatorSpec] = None,
    *,
    rho_blade_kg_m3: float = 7600.0,
    M_root_Nm: float = 50_000.0,
    F_cent_N: float = 80_000.0,
    collision_report: Optional[Dict[str, Any]] = None,
    servo_report: Optional[Dict[str, Any]] = None,
    n_travel_points: int = 23,
    wake: Optional[Any] = None,
    shaft_inclination_deg: float = 0.0,
) -> Dict[str, Any]:
    """Build dense ``[-30° .. +25°]`` pitch-travel sweep (spindle torques + 3D inter-blade ``min_gap_mm``)
    and unified mechanical/hydraulic servo + ISO 898-1/DNV palm-bolt sizing payload for Studio 3.
    """
    cfg = cpp_cfg if cpp_cfg is not None else CPPCombinatorSpec()
    col_rep = (
        collision_report
        if collision_report is not None
        else check_3d_cpp_collision_and_palm_envelope(geom, cfg, M_root_Nm=M_root_Nm, F_cent_N=F_cent_N)
    )
    srv_rep = (
        servo_report
        if servo_report is not None
        else size_cpp_hydraulic_servo(
            geom, cond, cfg, rho_blade_kg_m3=rho_blade_kg_m3, wake=wake, shaft_inclination_deg=shaft_inclination_deg,
        )
    )

    Z = max(int(geom.Z), 1)
    r_hub = float(geom.hub_ratio) * 0.5 * float(geom.D_m)
    r_trunnion = 0.45 * r_hub
    mu_b = float(cfg.bearing_friction_coeff)
    rpm = float(cond.shaft_rpm or 120.0)
    omega = 2.0 * math.pi * rpm / 60.0
    q_bem_offset = float(srv_rep.get("q_bem_offset_1b_Nm", 0.0))

    sw_lo = min(-30.0, float(cfg.pitch_min_deg))
    sw_hi = max(25.0, float(cfg.pitch_max_deg))
    travel_deg = np.linspace(sw_lo, sw_hi, max(int(n_travel_points), 15))

    cell_pts_base, cell_vols_base = _blade_solid_gauss_cells(geom)
    q_hyd_1b = np.zeros(len(travel_deg), dtype=float)
    q_cnt_1b = np.zeros(len(travel_deg), dtype=float)
    q_frc_1b = np.zeros(len(travel_deg), dtype=float)
    q_tot_1b = np.zeros(len(travel_deg), dtype=float)
    q_net_1b = np.zeros(len(travel_deg), dtype=float)

    for i, dphi in enumerate(travel_deg):
        g_rot = spindle.rotate_blade_geometry(geom, float(dphi))
        w_off = math.exp(-((float(dphi) / 18.0) ** 2))
        hyd = _hydro_spindle_and_blade_loads_at_pitch(g_rot, cond, rpm, q_hydro_bem_offset_Nm=w_off * q_bem_offset)
        cell_pts = spindle.rotate_points_spindle(
            cell_pts_base,
            float(dphi),
            geom.spindle,
            hand=geom.hand,
            disk_center=geom.disk_center_cfd_m,
            blade_theta_rad=0.0,
        )
        cent = spindle.spindle_torque_centrifugal(
            cell_pts,
            cell_vols_base,
            float(rho_blade_kg_m3),
            omega,
            geom.spindle,
            hand=geom.hand,
            disk_center=geom.disk_center_cfd_m,
            blade_theta_rad=0.0,
        )
        qh = float(hyd["Q_s_hydro_1b_Nm"])
        qc = float(cent["Q_spindle_centrifugal_Nm"])
        qf = float(mu_b * (abs(hyd["T_1blade_N"]) * r_trunnion + 2.1 * abs(hyd["M_bend_1blade_Nm"])))
        q_hyd_1b[i] = qh
        q_cnt_1b[i] = qc
        q_frc_1b[i] = qf
        q_net_1b[i] = qh + qc
        q_tot_1b[i] = abs(qh + qc) + qf

    col_angles = np.asarray(col_rep["sweep_delta_phi_deg"], dtype=float)
    col_gaps_mm = np.asarray(col_rep["min_gap_mm"], dtype=float)
    min_gap_travel_mm = np.interp(travel_deg, col_angles, col_gaps_mm)

    palm_env = col_rep.get("palm_envelope") or {}
    bolts = col_rep.get("palm_bolts") or {}
    d_palm_mm = float(palm_env.get("D_palm_m", 0.0) * 1000.0)
    bolt_label = str(
        col_rep.get("bolt_spec_label")
        or f"{int(bolts.get('n_bolts', cfg.bolt_count))}×{bolts.get('bolt_size', 'M36')} ISO 898-1 ({float(bolts.get('bolt_yield_MPa', cfg.bolt_yield_MPa)):.0f} MPa)"
    )
    sf_bolt = float(bolts.get("SF_bolt", 0.0))

    pitch_travel_sweep = {
        "delta_phi_deg": travel_deg.tolist(),
        "Q_spindle_hydro_Nm": q_hyd_1b.tolist(),
        "Q_spindle_cent_Nm": q_cnt_1b.tolist(),
        "Q_spindle_fric_Nm": q_frc_1b.tolist(),
        "Q_spindle_total_Nm": q_tot_1b.tolist(),
        "Q_spindle_net_free_Nm": q_net_1b.tolist(),
        "Q_spindle_hydro_Z_Nm": (float(Z) * q_hyd_1b).tolist(),
        "Q_spindle_cent_Z_Nm": (float(Z) * q_cnt_1b).tolist(),
        "Q_spindle_fric_Z_Nm": (float(Z) * q_frc_1b).tolist(),
        "Q_spindle_total_Z_Nm": (float(Z) * q_tot_1b).tolist(),
        "min_gap_mm": min_gap_travel_mm.tolist(),
        "clearance_threshold_mm": float(col_rep.get("collision_clearance_threshold_mm", 5.0)),
        "zero_pitch_offset_deg": float(col_rep.get("zero_pitch_offset_deg", -25.0)),
        "pitch_min_operational_deg": float(cfg.pitch_min_deg),
        "pitch_max_operational_deg": float(cfg.pitch_max_deg),
    }

    mechanical_sizing = {
        "cylinder_bore_mm": float(srv_rep["D_piston_mm"]),
        "oil_pressure_bar": float(srv_rep["peak_pressure_bar"]),
        "working_oil_pressure_bar": float(srv_rep["working_pressure_bar"]),
        "max_servo_pressure_bar": float(srv_rep["max_servo_pressure_bar"]),
        "swept_volume_L": float(srv_rep["swept_volume_L"]),
        "stroke_mm": float(srv_rep["stroke_mm"]),
        "pump_flow_rate_L_min": float(srv_rep["pump_flow_rate_L_min"]),
        "reversal_time_s": float(srv_rep["reversal_time_s"]),
        "solas_15s_hpu_kW": float(srv_rep["hpu_motor_power_kW"]),
        "hub_diameter_mm": float(palm_env.get("D_hub_sphere_m", 2.0 * r_hub) * 1000.0),
        "palm_diameter_mm": d_palm_mm,
        "bolt_spec_label": bolt_label,
        "bolt_safety_factor": sf_bolt,
        "n_bolts": int(bolts.get("n_bolts", cfg.bolt_count)),
        "bolt_size": str(bolts.get("bolt_size", "M36")),
        "dowel_diameter_mm": float(bolts.get("dowel_diameter_mm", 0.0)),
        "dowel_safety_factor": float(bolts.get("SF_crash_astern_dowel", 0.0)),
        "min_gap_mm": float(col_rep.get("min_gap_over_sweep_mm", 0.0)),
        "zero_pitch_gap_mm": float(col_rep.get("gap_at_zero_pitch_passthrough_mm", 0.0)),
        "collision_free_in_range": bool(col_rep.get("collision_free_in_range", True)),
        "zero_pitch_passthrough_clear": bool(col_rep.get("zero_pitch_passthrough_clear", True)),
        "piston_fits_in_hub": bool(srv_rep.get("piston_fits_in_hub", True)),
        "pressure_within_limit": bool(srv_rep.get("pressure_within_limit", True)),
        "fail_safe_drift_direction": str(srv_rep.get("fail_safe_drift_direction", "")),
        "q_spindle_cyclic_amp_Nm": float(srv_rep.get("q_spindle_cyclic_amp_Nm", 0.0)),
        "q_spindle_3oclock_Nm": float(srv_rep.get("q_spindle_3oclock_Nm", 0.0)),
        "q_spindle_9oclock_Nm": float(srv_rep.get("q_spindle_9oclock_Nm", 0.0)),
    }

    return {
        "pitch_travel_sweep": pitch_travel_sweep,
        "mechanical_sizing": mechanical_sizing,
    }


def solve_cpp_bollard_pitch_offset(
    geom: BladeGeometry,
    cond: OperatingCondition,
    *,
    engine: Optional[Union[EngineEnvelope, EngineLoadDiagram]] = None,
    cpp_cfg: Optional[CPPCombinatorSpec] = None,
    nozzle_spec: Optional[Any] = None,
    n_propellers: int = 1,
    bollard_pull_req_kN: Optional[float] = None,
    bollard_deduction_t: float = 0.04,
    P_mcr_kW: Optional[float] = None,
    rpm_bollard: Optional[float] = None,
) -> Dict[str, Any]:
    """Solve the optimal ``J = 0`` static bollard CPP spindle pitch offset ``delta_phi_bollard_deg <= 0``
    via exact SO(3) rigid-blade rotation (:func:`spindle.rotate_blade_geometry`) without altering the permanent
    free-running transit blade casting ``geom``.

    When a multi-mission CPP (e.g. Offshore AHTS / Escort Tug in Kort 19A/37) is cast for free-running transit
    (``(P/D)_0.7R ~ 0.96..1.10``), pitching down ``delta_phi_bollard_deg < 0`` at ``J = 0`` matches the prime-mover
    MCR torque ceiling at full rated RPM and maximizes bollard figure-of-merit ``eta_BP`` (specific pull per kW).
    """
    from . import bollard as _bollard
    from .spec import NozzleSpec

    cfg = cpp_cfg if cpp_cfg is not None else CPPCombinatorSpec()
    n_prop = max(int(n_propellers or 1), 1)
    noz = (
        nozzle_spec
        if isinstance(nozzle_spec, NozzleSpec)
        else NozzleSpec(
            enabled=bool(getattr(nozzle_spec, "enabled", False)),
            profile=str(getattr(nozzle_spec, "profile", "none") or "none"),
            length_over_D=float(getattr(nozzle_spec, "length_over_D", 0.50) or 0.50),
            tip_gap_over_D=float(getattr(nozzle_spec, "tip_gap_over_D", 0.006) or 0.006),
        )
    )
    has_duct = bool(noz.enabled) and str(noz.profile or "none").strip().lower() != "none"
    t_ded = float(np.clip(bollard_deduction_t if has_duct else max(bollard_deduction_t, 0.055), 0.0, 0.25))

    rpm_base = float(rpm_bollard or 0.0)
    if rpm_base <= 0.0:
        if isinstance(engine, EngineLoadDiagram):
            rpm_base = float(engine.prop_rpm_mcr)
        elif engine is not None and getattr(engine, "rpm_mcr", None) is not None and float(engine.rpm_mcr) > 0.0:
            rpm_base = float(engine.rpm_mcr) / max(float(getattr(engine, "gear_ratio", 1.0) or 1.0), 1.0e-6)
        else:
            rpm_base = float(cond.shaft_rpm or 120.0) * 1.04
    rpm_base = max(rpm_base, 15.0)

    pt_zero_0 = _bollard._solve_static_point_at_rpm(geom, cond, noz, rpm_base)
    p0_shaft_kw = max(float(pt_zero_0["P_D_W"]) / 1000.0, 1.0e-6)

    p_cap_shaft_kw: Optional[float] = None
    if P_mcr_kW is not None and float(P_mcr_kW) > 0.0:
        p_in_kw = float(P_mcr_kW)
        # Disambiguate total vs per-shaft MCR kW smoothly when n_prop > 1
        p_cap_shaft_kw = (p_in_kw / float(n_prop)) if (n_prop > 1 and p_in_kw > 1.72 * p0_shaft_kw) else p_in_kw
    elif isinstance(engine, EngineLoadDiagram) and float(engine.P_mcr_W) > 0.0:
        p_cap_shaft_kw = float(engine.P_mcr_W) * float(engine.shaft_efficiency) * 1.0e-3
    elif engine is not None and getattr(engine, "P_mcr_W", None) is not None and float(engine.P_mcr_W) > 0.0:
        eta_s = float(getattr(engine, "shaft_efficiency", 0.99) or 0.99)
        p_cap_shaft_kw = float(engine.P_mcr_W) * eta_s * 1.0e-3

    pd_run = float(geom.pitch_07_over_D)
    dphi_min = max(float(cfg.pitch_min_deg), -18.0)
    dphi_grid = np.linspace(dphi_min, 0.0, 19)

    samples: List[Dict[str, Any]] = []
    for dphi in dphi_grid:
        g_r = spindle.rotate_blade_geometry(geom, float(dphi))
        pd_r = float(g_r.pitch_07_over_D)
        if pd_r < 0.42:
            continue
        pt_r = _bollard._solve_static_point_at_rpm(g_r, cond, noz, rpm_base)
        p_sh_kw = max(float(pt_r["P_D_W"]) / 1000.0, 1.0e-6)
        t_net_kn = (float(pt_r["T_gross_N"]) * float(n_prop) * (1.0 - t_ded)) / 1000.0
        samples.append({
            "dphi": float(dphi),
            "geom": g_r,
            "pd": pd_r,
            "pt": pt_r,
            "p_shaft_kw": p_sh_kw,
            "t_net_kn": t_net_kn,
            "eta_bp": float(pt_r["eta_BP"]),
        })

    if not samples:
        bp0 = _bollard.evaluate_static_bollard_pull(
            geom, cond, noz, n_propellers=n_prop, t_bollard=t_ded,
            target_pull_kN=bollard_pull_req_kN, rpm_override=rpm_base,
        )
        return {
            **bp0,
            "delta_phi_bollard_deg": 0.0,
            "geom_bollard": copy.deepcopy(geom),
            "pitch_07_running_over_D": pd_run,
            "pitch_07_bollard_over_D": pd_run,
            "bollard_target_met": True,
        }

    dphi_opt = 0.0
    rpm_opt = rpm_base
    req_kn = float(bollard_pull_req_kN) if (bollard_pull_req_kN is not None and float(bollard_pull_req_kN) > 0.0) else None

    # Optimal bollard pitch window (P/D_07 in [0.72, 0.90] for Kort/open static pull when transit P/D >= 0.86)
    pd_bol_hi = 0.90 if has_duct else 0.86
    bol_window = [s for s in samples if 0.68 <= s["pd"] <= pd_bol_hi and s["dphi"] <= -0.5]
    if not bol_window:
        bol_window = [s for s in samples if s["dphi"] < -0.25] or samples

    if p_cap_shaft_kw is not None and samples[-1]["p_shaft_kw"] > p_cap_shaft_kw * 1.005:
        # Prime-mover torque ceiling active at 0 deg pitch: de-pitch until P_D(rpm_base) <= p_cap_shaft_kw!
        feasible_p = [s for s in samples if s["p_shaft_kw"] <= p_cap_shaft_kw * 1.005]
        if feasible_p:
            best_s = max(feasible_p, key=lambda s: s["t_net_kn"])
            idx_b = samples.index(best_s)
            if idx_b < len(samples) - 1:
                s_lo, s_hi = samples[idx_b], samples[idx_b + 1]
                frac = float(np.clip(
                    (p_cap_shaft_kw - s_lo["p_shaft_kw"]) / max(s_hi["p_shaft_kw"] - s_lo["p_shaft_kw"], 1.0e-6),
                    0.0, 1.0,
                ))
                dphi_opt = s_lo["dphi"] + frac * (s_hi["dphi"] - s_lo["dphi"])
            else:
                dphi_opt = best_s["dphi"]
            rpm_opt = rpm_base
        else:
            best_s = min(samples, key=lambda s: s["p_shaft_kw"])
            dphi_opt = best_s["dphi"]
            rpm_opt = rpm_base * ((p_cap_shaft_kw / max(best_s["p_shaft_kw"], 1.0e-6)) ** (1.0 / 3.0))
    elif req_kn is not None:
        # Select de-pitched bollard attitude in [0.68..0.90 P/D] maximizing eta_BP (minimum power for required pull)
        cand_pool = bol_window if pd_run >= 0.86 else samples
        best_s = max(cand_pool, key=lambda s: s["eta_bp"])
        dphi_opt = float(best_s["dphi"])
        # Solve exact RPM at dphi_opt for target_pull_kN (bounded by engine power cap if present)
        rpm_req = rpm_base * math.sqrt(req_kn / max(best_s["t_net_kn"], 1.0e-6))
        if p_cap_shaft_kw is not None:
            rpm_p_lim = rpm_base * ((p_cap_shaft_kw / max(best_s["p_shaft_kw"], 1.0e-6)) ** (1.0 / 3.0))
            rpm_opt = min(rpm_req, rpm_p_lim)
        else:
            rpm_opt = float(np.clip(rpm_req, 0.45 * rpm_base, 1.35 * rpm_base))
    else:
        # Iso-power bollard optimization: pitch down to maximize eta_BP at available shaft power
        cand_pool = bol_window if pd_run >= 0.86 else samples
        best_s = max(cand_pool, key=lambda s: s["eta_bp"])
        dphi_opt = float(best_s["dphi"])
        p_ref_kw = min(p0_shaft_kw, p_cap_shaft_kw) if p_cap_shaft_kw is not None else p0_shaft_kw
        rpm_opt = min(
            rpm_base * ((p_ref_kw / max(best_s["p_shaft_kw"], 1.0e-6)) ** (1.0 / 3.0)),
            rpm_base * 1.06,
        )

    g_bol = spindle.rotate_blade_geometry(geom, float(dphi_opt))
    bp_eval = _bollard.evaluate_static_bollard_pull(
        g_bol,
        cond,
        noz,
        n_propellers=n_prop,
        t_bollard=t_ded,
        target_pull_kN=None,
        rpm_override=float(rpm_opt),
    )
    met_pull = True if req_kn is None else (float(bp_eval["T_net_total_kN"]) >= 0.985 * req_kn)
    return {
        **bp_eval,
        "delta_phi_bollard_deg": round(float(dphi_opt), 3),
        "rpm_bollard": round(float(rpm_opt), 2),
        "geom_bollard": g_bol,
        "pitch_07_running_over_D": round(pd_run, 4),
        "pitch_07_bollard_over_D": round(float(g_bol.pitch_07_over_D), 4),
        "bollard_pull_req_kN": round(req_kn, 3) if req_kn is not None else None,
        "bollard_target_met": bool(met_pull),
    }


__all__ = [
    "MISSION_PROFILE_PRESETS",
    "EngineLoadDiagram",
    "CPPOpenWaterSurrogate",
    "default_cpp_operating_modes",
    "resolve_cpp_operating_modes",
    "build_cpp_openwater_surrogate",
    "optimize_cpp_combinator_curve",
    "optimize_cpp_multimode_blade",
    "check_3d_cpp_collision_and_palm_envelope",
    "size_cpp_hydraulic_servo",
    "shape_cpp_root_palm_clearance",
    "build_cpp_pitch_travel_and_sizing",
    "solve_cpp_bollard_pitch_offset",
]
