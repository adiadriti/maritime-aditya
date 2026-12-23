"""
spec.py — Typed, JSON-serializable specifications, radial stations, and result bundles for ``hullres.blade``.

Designed from Day 1 with clean multi-condition combinator and Controllable-Pitch Propeller (CPP) seams so
Fixed-Pitch Propellers (FPP, v0.21.0) and next-stage CPP share identical core data structures.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


class PropulsorKind(str, Enum):
    FPP = "fpp"
    CPP = "cpp"


class Handedness(str, Enum):
    RIGHT = "right"
    LEFT = "left"


class AccuracyClass(str, Enum):
    S = "S"
    I = "I"  # noqa: E741
    II = "II"
    III = "III"


class ClassSociety(str, Enum):
    DNV = "DNV"
    ABS = "ABS"
    LR = "LR"
    BOTH = "DNV+ABS"
    ALL = "DNV+ABS+LR"


class IceClass(str, Enum):
    NONE = "none"
    IC = "IC"
    IB = "IB"
    IA = "IA"
    IA_SUPER = "IA_Super"


class SectionMode(str, Enum):
    INVERSE_EPPLER = "inverse_eppler"
    NACA66_A08 = "naca66_a08"
    BSERIES_EXACT = "bseries_exact"


def _arr_to_list(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Enum):
        return v.value
    if isinstance(v, dict):
        return {str(k): _arr_to_list(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_arr_to_list(x) for x in v]
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {f.name: _arr_to_list(getattr(v, f.name)) for f in dataclasses.fields(v)}
    return v


@dataclass
class SpindleAxisSpec:
    """Radial/tilted spindle axis definition (identity at pitch_offset_deg=0 for FPP; active servo axis for CPP)."""

    x_spindle_m: float = 0.0
    tilt_deg: float = 0.0
    palm_diameter_over_D: float = 0.0
    pitch_offset_deg: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "SpindleAxisSpec":
        if not d:
            return cls()
        return cls(**{k: float(d[k]) for k in cls.__dataclass_fields__ if k in d and d[k] is not None})


@dataclass
class EngineEnvelope:
    """Prime-mover matching settings (MAN Energy Solutions / Wartsila conventions)."""

    mode: str = "free_rpm"              # "free_rpm" (geared/electric optimum) | "fixed_mcr" (direct-drive layout)
    P_mcr_W: Optional[float] = None
    rpm_mcr: Optional[float] = None
    sea_margin: float = 0.15
    engine_margin: float = 0.10
    light_running_margin: float = 0.04  # 3-7 % clean-hull calm-water trial RPM margin
    shaft_efficiency: float = 0.99
    gear_ratio: float = 1.0

    def design_rpm(self, fallback_rpm: Optional[float] = None) -> Optional[float]:
        if self.mode == "fixed_mcr" and self.rpm_mcr and self.rpm_mcr > 0:
            prop_mcr = float(self.rpm_mcr) / max(float(self.gear_ratio), 1e-9)
            return prop_mcr * (1.0 + float(self.light_running_margin)) * ((1.0 - float(self.engine_margin)) ** (1.0 / 3.0))
        return fallback_rpm

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "EngineEnvelope":
        if not d:
            return cls()
        kw = {}
        for k in cls.__dataclass_fields__:
            if k in d and d[k] is not None:
                kw[k] = str(d[k]) if k == "mode" else float(d[k])
        return cls(**kw)


@dataclass
class OperatingCondition:
    """One operating condition in a single-point (FPP) or multi-point combinator (CPP) design problem."""

    name: str = "design"
    weight: float = 1.0
    ship_speed_ms: float = 8.0
    thrust_req_N: float = 150_000.0
    shaft_rpm: Optional[float] = None
    pitch_offset_deg: float = 0.0
    wake_fraction_eff: float = 0.25
    thrust_deduction: float = 0.18
    eta_R: float = 1.00
    shaft_immersion_m: float = 4.5
    rho: float = 1025.9
    mu: float = 1.22e-3
    p_atm: float = 101_325.0
    p_vapour: float = 1_705.0
    wave_trough_m: float = 0.0

    @property
    def nu(self) -> float:
        return float(self.mu) / float(self.rho)

    @property
    def V_A_mean(self) -> float:
        vs_pos = max(float(self.ship_speed_ms), 0.0)
        w_clamped = float(np.clip(float(self.wake_fraction_eff), -0.45, 0.92))
        return vs_pos * (1.0 - w_clamped)

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "OperatingCondition":
        kw: Dict[str, Any] = {}
        for k in cls.__dataclass_fields__:
            if k in d and d[k] is not None:
                if k == "name":
                    kw[k] = str(d[k])
                elif k == "shaft_rpm":
                    rv = float(d[k])
                    kw[k] = rv if rv > 0.0 else None
                elif k == "ship_speed_ms":
                    kw[k] = max(float(d[k]), 0.0)
                elif k == "wake_fraction_eff":
                    kw[k] = float(np.clip(float(d[k]), -0.45, 0.92))
                else:
                    kw[k] = float(d[k])
        return cls(**kw)


@dataclass
class NozzleSpec:
    """Ducted propeller / Kort nozzle & pumpjet stator shroud configuration (Wageningen 19A, 37, or decelerating 33)."""

    enabled: bool = False
    profile: str = "19A"                    # "none" | "19A" | "37" | "33_decel"
    length_over_D: float = 0.50
    tip_gap_over_D: float = 0.008
    chord_angle_deg: float = 10.2
    n_stator_vanes: Optional[int] = None
    stator_position: str = "post_swirl"     # "post_swirl" | "pre_swirl"
    stator_chord_over_D: float = 0.135

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "NozzleSpec":
        if not d:
            return cls()
        kw: Dict[str, Any] = {}
        if "enabled" in d and d["enabled"] is not None:
            kw["enabled"] = bool(d["enabled"])
        if "profile" in d and d["profile"] is not None:
            kw["profile"] = str(d["profile"])
        if "n_stator_vanes" in d and d["n_stator_vanes"] is not None:
            iv = int(d["n_stator_vanes"])
            kw["n_stator_vanes"] = iv if iv > 0 else None
        if "stator_position" in d and d["stator_position"] is not None:
            sp_val = str(d["stator_position"]).strip().lower()
            kw["stator_position"] = "pre_swirl" if "pre" in sp_val else "post_swirl"
        for k in ("length_over_D", "tip_gap_over_D", "chord_angle_deg", "stator_chord_over_D"):
            if k in d and d[k] is not None:
                kw[k] = float(d[k])
        return cls(**kw)


@dataclass
class ESDSpec:
    """Appended Energy-Saving Devices: Propeller Boss Cap Fins (PBCF) & Upstream Pre-Swirl Stator (PSS)."""

    pbcf_enabled: bool = False
    pbcf_fin_radius_over_R: float = 0.31
    pss_enabled: bool = False
    pss_n_blades: int = 4
    pss_axial_offset_over_D: float = 0.32
    pss_swirl_gain: float = 1.0

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "ESDSpec":
        if not d:
            return cls()
        kw: Dict[str, Any] = {}
        for bk in ("pbcf_enabled", "pss_enabled"):
            if bk in d and d[bk] is not None:
                kw[bk] = bool(d[bk])
        if "pss_n_blades" in d and d["pss_n_blades"] is not None:
            kw["pss_n_blades"] = int(d["pss_n_blades"])
        for fk in ("pbcf_fin_radius_over_R", "pss_axial_offset_over_D", "pss_swirl_gain"):
            if fk in d and d[fk] is not None:
                kw[fk] = float(d[fk])
        return cls(**kw)


def normalize_cpp_mission_profile(val: Optional[str]) -> str:
    """Normalize CPP mission-profile preset key to ``'commercial_multi' | 'naval_combatant' | 'offshore_tug'``."""
    raw = str(val or "commercial_multi").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in ("naval_combatant", "naval", "combatant", "frigate", "destroyer", "dtmb5415"):
        return "naval_combatant"
    if raw in ("offshore_tug", "tug", "offshore", "ahts", "escort", "anchor_handling"):
        return "offshore_tug"
    return "commercial_multi"


def normalize_cpp_control_mode(val: Optional[str]) -> str:
    """Normalize CPP governor control law to ``'combinator' | 'pto_constant_rpm'``."""
    raw = str(val or "combinator").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in ("pto_constant_rpm", "pto", "constant_rpm", "shaft_generator", "fixed_rpm"):
        return "pto_constant_rpm"
    return "combinator"


@dataclass
class CPPCombinatorSpec:
    """Controllable-Pitch Propeller multi-point combinator, collision, palm-bolt & hydraulic servo settings."""

    mission_profile: str = "commercial_multi"  # "commercial_multi" | "naval_combatant" | "offshore_tug"
    control_mode: str = "combinator"           # "combinator" | "pto_constant_rpm"
    optimize_combinator: bool = True
    simultaneous_multimode: bool = True
    pitch_min_deg: float = -26.0
    pitch_max_deg: float = 20.0
    reversal_time_s: float = 15.0           # SOLAS / DNV full-ahead to full-astern servo response [s]
    max_servo_pressure_bar: float = 140.0
    bearing_friction_coeff: float = 0.08
    bolt_count: int = 8
    bolt_yield_MPa: float = 900.0           # ISO 898-1 Class 10.9 / Super-Duplex stainless

    def __post_init__(self) -> None:
        self.mission_profile = normalize_cpp_mission_profile(self.mission_profile)
        self.control_mode = normalize_cpp_control_mode(self.control_mode)

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "CPPCombinatorSpec":
        if not d:
            return cls()
        kw: Dict[str, Any] = {}
        if d.get("mission_profile") is not None:
            kw["mission_profile"] = normalize_cpp_mission_profile(str(d["mission_profile"]))
        if d.get("control_mode") is not None:
            kw["control_mode"] = normalize_cpp_control_mode(str(d["control_mode"]))
        for bk in ("optimize_combinator", "simultaneous_multimode"):
            if bk in d and d[bk] is not None:
                kw[bk] = bool(d[bk])
        if "bolt_count" in d and d["bolt_count"] is not None:
            kw["bolt_count"] = int(d["bolt_count"])
        for fk in ("pitch_min_deg", "pitch_max_deg", "reversal_time_s", "max_servo_pressure_bar", "bearing_friction_coeff", "bolt_yield_MPa"):
            if fk in d and d[fk] is not None:
                kw[fk] = float(d[fk])
        return cls(**kw)


@dataclass
class MultiFidelitySpec:
    """Kennedy-O'Hagan / Forrester Co-Kriging multi-fidelity 3D BEM + sparse RANS optimization settings."""

    enabled: bool = False
    n_lf_samples: int = 24
    n_hf_init: int = 4
    n_hf_infill: int = 3
    hf_mode: str = "rans_calibrated_viscous"  # "rans_calibrated_viscous" | "live_fluent"

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "MultiFidelitySpec":
        if not d:
            return cls()
        kw: Dict[str, Any] = {}
        if "enabled" in d and d["enabled"] is not None:
            kw["enabled"] = bool(d["enabled"])
        if "hf_mode" in d and d["hf_mode"] is not None:
            kw["hf_mode"] = str(d["hf_mode"])
        for ik in ("n_lf_samples", "n_hf_init", "n_hf_infill"):
            if ik in d and d[ik] is not None:
                kw[ik] = int(d[ik])
        return cls(**kw)


@dataclass
class RudderSpec:
    """Rudder-propeller-nozzle interaction & DNV/ABS rudder-stock scantling specification."""

    mode: str = "none"                      # "none" | "spade" | "twisted_costa" | "steerable_nozzle"
    span_over_D: float = 1.05
    chord_over_D: float = 0.62
    taper_ratio: float = 0.80
    t_over_c: float = 0.16
    axial_gap_over_D: float = 0.28
    stock_pos_over_c: float = 0.28
    costa_bulb: bool = True
    material_yield_MPa: float = 355.0       # Forged marine steel / NV-36 upper yield ReH [MPa]
    max_helm_deg: float = 35.0
    helm_preview_deg: float = 0.0

    @property
    def enabled(self) -> bool:
        return str(self.mode or "none").strip().lower() != "none"

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "RudderSpec":
        if not d:
            return cls()
        kw: Dict[str, Any] = {}
        if "mode" in d and d["mode"] is not None:
            kw["mode"] = str(d["mode"])
        if "costa_bulb" in d and d["costa_bulb"] is not None:
            kw["costa_bulb"] = bool(d["costa_bulb"])
        for fk in (
            "span_over_D", "chord_over_D", "taper_ratio", "t_over_c",
            "axial_gap_over_D", "stock_pos_over_c", "material_yield_MPa",
            "max_helm_deg", "helm_preview_deg",
        ):
            if fk in d and d[fk] is not None:
                kw[fk] = float(d[fk])
        return cls(**kw)


@dataclass
class VariableFilletSpec:
    """Chordwise variable-radius blade-hub root fillet specification (Parametric NURBS B-Rep & implicit clearance)."""

    enabled: bool = True
    r_le_over_t: float = 0.24               # Leading-edge root fillet radius / t_root_max (tapered around thin LE)
    r_mid_suction_over_t: float = 0.72      # Suction-side 0.25c-0.75c peak tension fillet radius / t_root_max
    r_mid_pressure_over_t: float = 0.65     # Pressure-side mid-chord fillet radius / t_root_max
    r_te_over_t: float = 0.20               # Trailing-edge root fillet radius / t_root_max (prevents TE overhang)
    compound_r2_over_r1: float = 2.50       # DNV-CG-0039 outer transition skirt ratio r2 / r1

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "VariableFilletSpec":
        if not d:
            return cls()
        kw: Dict[str, Any] = {}
        if "enabled" in d and d["enabled"] is not None:
            kw["enabled"] = bool(d["enabled"])
        for fk in (
            "r_le_over_t",
            "r_mid_suction_over_t",
            "r_mid_pressure_over_t",
            "r_te_over_t",
            "compound_r2_over_r1",
        ):
            if fk in d and d[fk] is not None:
                kw[fk] = float(d[fk])
        return cls(**kw)


@dataclass
class BladeDesignSpec:
    """Complete input specification for first-principles propeller synthesis."""

    kind: str = PropulsorKind.FPP.value
    operating_regime: str = "transit"       # "transit" | "bollard" | "dual_point"
    bollard_mode: bool = False
    bollard_pull_req_kN: Optional[float] = None
    bollard_deduction_t: float = 0.04
    transit_speed_ms: float = 6.5
    transit_thrust_req_kN: Optional[float] = None
    transit_weight: float = 0.25
    Z: Optional[int] = None                 # None -> wake-adapted odd/even exploration over Z_candidates
    Z_candidates: List[int] = field(default_factory=lambda: [3, 4, 5, 6, 7])
    D_m: Optional[float] = None             # None -> explored up to D_max_m
    D_max_m: Optional[float] = None
    hull_LWL_m: Optional[float] = None      # Optional ship waterline length [m] for Froude & appendage regime checks
    hull_BWL_m: Optional[float] = None      # Optional ship waterline beam [m] for twin-screw stern-envelope bounds
    hull_T_m: Optional[float] = None        # Optional ship draught [m] for keel baseline grounding clearance
    hub_ratio: float = 0.18                 # ~0.16-0.20 FPP, ~0.25-0.32 CPP
    hub_shape: str = "conical_tapered"      # "cylindrical" | "conical_tapered" | "spherical_barrel_cpp" | "flared_pod" | "pumpjet_flow_guide"
    boss_cap_shape: str = "ogive_dome"      # "ogive_dome" | "conical_naval" | "truncated_vortex_damping" | "costa_bulb" | "pbcf_finned"
    hand: str = Handedness.RIGHT.value
    n_propellers: int = 1
    twin_hand: str = "outward"              # "outward" (Stbd RH / Port LH) | "inward" (Stbd LH / Port RH) | "auto"
    shaft_inclination_deg: float = 0.0      # Vertical shaft rake angle alpha_s [deg] (nose up / tail down aft)
    shaft_toe_deg: float = 0.0              # Horizontal shaft toe angle [deg]
    twin_synchro_phase_deg: Optional[float] = None  # Port-vs-starboard shaft phase [deg]; None evaluates 0 deg & 180/Z deg
    disk_center_cfd_m: List[float] = field(default_factory=lambda: [0.0, 0.0, -4.5])
    material: str = "Cu3_NAB"
    class_society: str = ClassSociety.BOTH.value
    ice_class: str = IceClass.NONE.value
    iso_class: str = AccuracyClass.S.value
    section_mode: str = SectionMode.INVERSE_EPPLER.value
    max_skew_deg: float = 22.0
    optimize_skew: bool = True
    rake_deg: float = 0.0
    tip_rake_over_D: float = 0.0
    tip_rake_start_r: float = 0.82
    tip_rake_exponent: float = 3.2
    tip_unloading: float = 0.12             # 0.0 = pure Betz-Lerbs, 0.10-0.25 = quiet tip unloading
    optimize_parametric: bool = False       # Enable Parametric Radial Distribution + Sobol DoE + TSearch optimizer
    pymoo_algorithm: str = "none"           # "none" | "nsga2" | "nsga3" | "agemoea"
    sobol_samples: int = 28
    tsearch_iters: int = 8
    allow_tip_rake: bool = True
    parametric_overrides: Optional[Dict[str, Any]] = None
    cavitation_safety_factor: float = 1.15
    face_cavitation_margin_deg: float = 0.50
    max_back_cavitation_pct: float = 5.0
    max_pressure_pulse_kPa: float = 2.5
    surface_roughness_kp_m: float = 30.0e-6
    n_radial: int = 15
    n_chord_panels: int = 40
    natural_frequencies_hz: List[float] = field(default_factory=list)
    enable_rans_bem_coupling: bool = False
    rans_bem_coupling_iters: int = 3
    enable_nonlinear_cavity_urn: bool = True
    auto_mitigate_cavitation_urn: bool = True
    max_eri_limit: float = 0.72
    urn_notation: str = "DNV_SILENT_E"      # "DNV_SILENT_E" | "DNV_SILENT_R" | "ABS_URN" | "IMO_MEPC833"
    # Universal Realistic Propulsion System & Multi-Architecture Tournament controls
    realistic_envelope_mode: str = "auto"   # "auto" | 7 archetype IDs | "manual_strict"
    auto_select_architecture: bool = False  # True: screen shafts (1..4), FPP/CPP, Open/19A/37/33, Z, (RPM,D), & ESDs
    lock_user_diameter: bool = False
    lock_shaft_count: bool = False
    lock_propulsor_kind: bool = False
    lock_nozzle: bool = False
    lock_esd: bool = False
    hull_topology: str = "monohull"         # "monohull" | "catamaran" | "trimaran" | "swath" | "barge" | "planing" | "submerged"
    total_ship_thrust_req_N: Optional[float] = None
    min_expanded_area_ratio: Optional[float] = None
    max_expanded_area_ratio: Optional[float] = None
    toc_outer_floor: Optional[float] = None
    t_tip_over_D_floor: Optional[float] = None
    # Option-3 extensible solver tier seams
    wake_alignment_model: str = "prescribed_helical"   # "prescribed_helical" | "lagrangian_free_wake"
    acoustic_propagator: str = "compact_iso17208"      # "compact_iso17208" | "farassat_1a_fwh"
    fsi_added_mass_model: str = "strip_lumped"         # "strip_lumped" | "dense_bem_m_hydro"
    palm_contact_model: str = "clamped"                # "clamped" | "bolted_contact_gap"
    spindle: SpindleAxisSpec = field(default_factory=SpindleAxisSpec)
    engine: EngineEnvelope = field(default_factory=EngineEnvelope)
    nozzle: NozzleSpec = field(default_factory=NozzleSpec)
    esd: ESDSpec = field(default_factory=ESDSpec)
    rudder: RudderSpec = field(default_factory=RudderSpec)
    cpp_config: CPPCombinatorSpec = field(default_factory=CPPCombinatorSpec)
    multifidelity: MultiFidelitySpec = field(default_factory=MultiFidelitySpec)
    variable_fillet: VariableFilletSpec = field(default_factory=VariableFilletSpec)
    conditions: List[OperatingCondition] = field(default_factory=list)

    @property
    def primary_condition(self) -> OperatingCondition:
        if self.conditions:
            return max(self.conditions, key=lambda c: c.weight)
        return OperatingCondition()

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "BladeDesignSpec":
        if not d:
            return cls()
        kw: Dict[str, Any] = {}
        for k in (
            "kind", "operating_regime", "hand", "twin_hand", "material", "class_society", "ice_class", "iso_class", "section_mode",
            "urn_notation", "pymoo_algorithm", "realistic_envelope_mode", "hull_topology",
            "wake_alignment_model", "acoustic_propagator", "fsi_added_mass_model", "palm_contact_model",
            "hub_shape", "boss_cap_shape",
        ):
            if d.get(k) is not None:
                kw[k] = str(d[k])
        if "hub_shape" in kw:
            hs_norm = kw["hub_shape"].strip().lower()
            kw["hub_shape"] = (
                hs_norm
                if hs_norm in ("cylindrical", "conical_tapered", "spherical_barrel_cpp", "flared_pod", "pumpjet_flow_guide")
                else "conical_tapered"
            )
        if "boss_cap_shape" in kw:
            cs_norm = kw["boss_cap_shape"].strip().lower()
            kw["boss_cap_shape"] = (
                cs_norm
                if cs_norm in ("ogive_dome", "conical_naval", "truncated_vortex_damping", "costa_bulb", "pbcf_finned")
                else "ogive_dome"
            )
        for k in (
            "Z", "n_propellers", "n_radial", "n_chord_panels", "sobol_samples", "tsearch_iters",
            "rans_bem_coupling_iters",
        ):
            if d.get(k) is not None:
                iv = int(d[k])
                if k == "Z" and iv <= 0:
                    kw[k] = None
                elif k == "n_propellers":
                    kw[k] = max(iv, 1)
                else:
                    kw[k] = iv
        for k in (
            "D_m", "D_max_m", "hull_LWL_m", "hull_BWL_m", "hull_T_m", "total_ship_thrust_req_N",
            "bollard_pull_req_kN", "bollard_deduction_t", "transit_speed_ms", "transit_thrust_req_kN", "transit_weight",
            "hub_ratio", "max_skew_deg", "rake_deg", "tip_rake_over_D", "tip_rake_start_r", "tip_rake_exponent", "tip_unloading",
            "shaft_inclination_deg", "shaft_toe_deg", "twin_synchro_phase_deg",
            "cavitation_safety_factor", "face_cavitation_margin_deg", "max_back_cavitation_pct",
            "max_pressure_pulse_kPa", "surface_roughness_kp_m", "max_eri_limit",
            "min_expanded_area_ratio", "max_expanded_area_ratio", "toc_outer_floor", "t_tip_over_D_floor",
        ):
            if d.get(k) is not None:
                fv = float(d[k])
                if k in ("D_m", "D_max_m") and fv <= 0.0:
                    kw[k] = None
                else:
                    kw[k] = fv
        for bk in (
            "bollard_mode", "optimize_skew", "optimize_parametric", "allow_tip_rake",
            "enable_rans_bem_coupling", "enable_nonlinear_cavity_urn", "auto_mitigate_cavitation_urn",
            "lock_user_diameter", "auto_select_architecture",
            "lock_shaft_count", "lock_propulsor_kind", "lock_nozzle", "lock_esd",
        ):
            if d.get(bk) is not None:
                kw[bk] = bool(d[bk])
        if d.get("Z_candidates") is not None:
            kw["Z_candidates"] = [int(x) for x in d["Z_candidates"]]
        if d.get("disk_center_cfd_m") is not None:
            kw["disk_center_cfd_m"] = [float(x) for x in d["disk_center_cfd_m"]]
        if d.get("natural_frequencies_hz") is not None:
            kw["natural_frequencies_hz"] = [float(x) for x in d["natural_frequencies_hz"]]
        kw["spindle"] = SpindleAxisSpec.from_dict(d.get("spindle"))
        kw["engine"] = EngineEnvelope.from_dict(d.get("engine"))
        kw["nozzle"] = NozzleSpec.from_dict(d.get("nozzle"))
        kw["esd"] = ESDSpec.from_dict(d.get("esd"))
        kw["rudder"] = RudderSpec.from_dict(d.get("rudder"))
        cpp_dict = dict(d.get("cpp_config") or {})
        if d.get("mission_profile") is not None and "mission_profile" not in cpp_dict:
            cpp_dict["mission_profile"] = d["mission_profile"]
        if d.get("control_mode") is not None and "control_mode" not in cpp_dict:
            cpp_dict["control_mode"] = d["control_mode"]
        kw["cpp_config"] = CPPCombinatorSpec.from_dict(cpp_dict)
        kw["multifidelity"] = MultiFidelitySpec.from_dict(d.get("multifidelity"))
        kw["variable_fillet"] = VariableFilletSpec.from_dict(d.get("variable_fillet"))
        if isinstance(d.get("parametric_overrides"), dict):
            kw["parametric_overrides"] = copy.deepcopy(d["parametric_overrides"]) if "copy" in globals() else dict(d["parametric_overrides"])
        if d.get("conditions"):
            kw["conditions"] = [OperatingCondition.from_dict(c) for c in d["conditions"]]
        return cls(**kw)


BladeSpec = BladeDesignSpec


@dataclass
class RadialStation:
    """Complete 2D/cylindrical section definition at non-dimensional radius r_over_R."""

    r_over_R: float
    r_m: float
    chord_m: float
    pitch_m: float
    pitch_over_D: float
    phi_rad: float
    rake_gen_m: float
    skew_rad: float
    skew_deg: float
    t_max_m: float
    t_over_c: float
    camber_max_m: float
    f_over_c: float
    xi: np.ndarray                 # (N_s,) in [0, 1] from LE to TE
    y_camber: np.ndarray           # (N_s,) dimensional camber ordinate [m]
    y_thick: np.ndarray            # (N_s,) dimensional half-thickness [m]
    s_upper: np.ndarray            # (N_s,) chordwise coordinate [-c/2 .. +c/2] on suction side (back) [m]
    y_upper: np.ndarray            # (N_s,) normal ordinate on suction side (back) [m]
    s_lower: np.ndarray            # (N_s,) chordwise coordinate [-c/2 .. +c/2] on pressure side (face) [m]
    y_lower: np.ndarray            # (N_s,) normal ordinate on pressure side (face) [m]
    cl_design: float = 0.0
    cd_viscous: float = 0.008
    alpha_ideal_rad: float = 0.0
    gamma_m2s: float = 0.0
    te_thickness_m: float = 0.0
    anti_singing_chamfer_m: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RadialStation":
        arr_keys = {"xi", "y_camber", "y_thick", "s_upper", "y_upper", "s_lower", "y_lower"}
        kw: Dict[str, Any] = {}
        for f in dataclasses.fields(cls):
            k = f.name
            if k not in d:
                continue
            kw[k] = np.asarray(d[k], dtype=float) if k in arr_keys else float(d[k])
        return cls(**kw)


@dataclass
class BladeGeometry:
    """Full 3D propeller geometry (blades + axisymmetric hub profile + spindle kinematics)."""

    Z: int
    D_m: float
    hub_ratio: float
    hand: str
    kind: str
    stations: List[RadialStation]
    spindle: SpindleAxisSpec = field(default_factory=SpindleAxisSpec)
    hub_x_m: np.ndarray = field(default_factory=lambda: np.array([-0.1, 0.1], dtype=float))
    hub_r_m: np.ndarray = field(default_factory=lambda: np.array([0.09, 0.09], dtype=float))
    disk_center_cfd_m: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    root_fillet_r1_m: float = 0.015
    root_fillet_r2_m: float = 0.045
    is_unloaded_manufacturing: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    hub_shape: str = "conical_tapered"
    boss_cap_shape: str = "ogive_dome"

    @property
    def R_m(self) -> float:
        return 0.5 * float(self.D_m)

    @property
    def r_hub_m(self) -> float:
        return float(self.hub_ratio) * self.R_m

    @property
    def expanded_area_m2(self) -> float:
        rs = np.array([s.r_m for s in self.stations], dtype=float)
        cs = np.array([s.chord_m for s in self.stations], dtype=float)
        return float(self.Z * np.trapezoid(cs, rs))

    @property
    def disk_area_m2(self) -> float:
        return float(np.pi * self.R_m ** 2)

    @property
    def expanded_area_ratio(self) -> float:
        return self.expanded_area_m2 / max(self.disk_area_m2, 1e-12)

    @property
    def projected_area_ratio(self) -> float:
        rs = np.array([s.r_m for s in self.stations], dtype=float)
        cp = np.array([s.chord_m * np.cos(s.phi_rad) for s in self.stations], dtype=float)
        return float(self.Z * np.trapezoid(cp, rs)) / max(self.disk_area_m2, 1e-12)

    @property
    def pitch_07_over_D(self) -> float:
        xr = np.array([s.r_over_R for s in self.stations], dtype=float)
        pd = np.array([s.pitch_over_D for s in self.stations], dtype=float)
        return float(np.interp(0.7, xr, pd))

    @property
    def skew_tip_deg(self) -> float:
        return float(self.stations[-1].skew_deg) if self.stations else 0.0

    def station_arrays(self) -> Dict[str, np.ndarray]:
        keys = ("r_over_R", "r_m", "chord_m", "pitch_m", "pitch_over_D", "phi_rad",
                "rake_gen_m", "skew_rad", "skew_deg", "t_max_m", "t_over_c", "camber_max_m", "f_over_c",
                "cl_design", "cd_viscous", "gamma_m2s")
        return {k: np.array([getattr(s, k) for s in self.stations], dtype=float) for k in keys}

    def as_dict(self) -> Dict[str, Any]:
        d = _arr_to_list(self)
        d["summary"] = {
            "Z": self.Z,
            "D_m": self.D_m,
            "R_m": self.R_m,
            "hub_ratio": self.hub_ratio,
            "hub_shape": self.hub_shape,
            "boss_cap_shape": self.boss_cap_shape,
            "AE_A0": self.expanded_area_ratio,
            "AP_A0": self.projected_area_ratio,
            "P_D_07": self.pitch_07_over_D,
            "skew_tip_deg": self.skew_tip_deg,
            "is_unloaded_manufacturing": self.is_unloaded_manufacturing,
        }
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BladeGeometry":
        meta_in = dict(d.get("metadata") or {})
        hub_meta = meta_in.get("hub") if isinstance(meta_in.get("hub"), dict) else {}
        raw_hs = str(
            d.get("hub_shape")
            or hub_meta.get("hub_shape")
            or meta_in.get("hub_shape")
            or "conical_tapered"
        ).strip().lower()
        hs_val = (
            raw_hs
            if raw_hs in ("cylindrical", "conical_tapered", "spherical_barrel_cpp", "flared_pod", "pumpjet_flow_guide")
            else "conical_tapered"
        )
        raw_cs = str(
            d.get("boss_cap_shape")
            or hub_meta.get("boss_cap_shape")
            or meta_in.get("boss_cap_shape")
            or "ogive_dome"
        ).strip().lower()
        cs_val = (
            raw_cs
            if raw_cs in ("ogive_dome", "conical_naval", "truncated_vortex_damping", "costa_bulb", "pbcf_finned")
            else "ogive_dome"
        )
        return cls(
            Z=int(d["Z"]),
            D_m=float(d["D_m"]),
            hub_ratio=float(d["hub_ratio"]),
            hand=str(d.get("hand", "right")),
            kind=str(d.get("kind", "fpp")),
            stations=[RadialStation.from_dict(s) for s in d["stations"]],
            spindle=SpindleAxisSpec.from_dict(d.get("spindle")),
            hub_x_m=np.asarray(d.get("hub_x_m", [-0.1, 0.1]), dtype=float),
            hub_r_m=np.asarray(d.get("hub_r_m", [0.09, 0.09]), dtype=float),
            disk_center_cfd_m=[float(x) for x in d.get("disk_center_cfd_m", [0.0, 0.0, 0.0])],
            root_fillet_r1_m=float(d.get("root_fillet_r1_m", 0.015)),
            root_fillet_r2_m=float(d.get("root_fillet_r2_m", 0.045)),
            is_unloaded_manufacturing=bool(d.get("is_unloaded_manufacturing", False)),
            metadata=meta_in,
            hub_shape=hs_val,
            boss_cap_shape=cs_val,
        )


@dataclass
class BladeDesignResult:
    """Full engineering output dossier from the coupled hydro-structural-elastic-CFD loop."""

    spec: BladeDesignSpec
    geometry_running: BladeGeometry
    geometry_unloaded: Optional[BladeGeometry] = None
    wake_summary: Dict[str, Any] = field(default_factory=dict)
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    lifting_line: Dict[str, Any] = field(default_factory=dict)
    sections_report: Dict[str, Any] = field(default_factory=dict)
    vlm_report: Dict[str, Any] = field(default_factory=dict)
    bem3d_steady: Dict[str, Any] = field(default_factory=dict)
    bem3d_unsteady: Dict[str, Any] = field(default_factory=dict)
    acoustics: Dict[str, Any] = field(default_factory=dict)
    strength: Dict[str, Any] = field(default_factory=dict)
    iso484: Dict[str, Any] = field(default_factory=dict)
    cad_files: Dict[str, str] = field(default_factory=dict)
    cfd_openwater: Dict[str, Any] = field(default_factory=dict)
    cfd_behind: Dict[str, Any] = field(default_factory=dict)
    bseries_benchmark: Dict[str, Any] = field(default_factory=dict)
    parametric_optimization: Dict[str, Any] = field(default_factory=dict)
    twin_summary: Dict[str, Any] = field(default_factory=dict)
    rans_bem_coupling: Dict[str, Any] = field(default_factory=dict)
    cpp_combinator: Dict[str, Any] = field(default_factory=dict)
    cavitation_urn: Dict[str, Any] = field(default_factory=dict)
    multifidelity: Dict[str, Any] = field(default_factory=dict)
    nozzle_esd: Dict[str, Any] = field(default_factory=dict)
    bollard_report: Dict[str, Any] = field(default_factory=dict)
    rudder_report: Dict[str, Any] = field(default_factory=dict)
    radial_nurbs: Dict[str, Any] = field(default_factory=dict)
    sdf_audit: Dict[str, Any] = field(default_factory=dict)
    option3_provisions: Dict[str, Any] = field(default_factory=dict)
    realistic_envelope: Dict[str, Any] = field(default_factory=dict)
    architecture_tournament: Dict[str, Any] = field(default_factory=dict)
    recommended_system_upgrade: Dict[str, Any] = field(default_factory=dict)
    design_checks: Dict[str, Any] = field(default_factory=dict)
    bottleneck_gates: List[str] = field(default_factory=list)
    converged: bool = True
    iterations: int = 1
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return _arr_to_list(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any], base_dir: Optional[str | Any] = None) -> "BladeDesignResult":
        from pathlib import Path as _Path

        bdir = _Path(base_dir) if base_dir is not None else None
        raw_cad = {str(k): str(v) for k, v in (d.get("cad_files") or {}).items() if v is not None}
        if bdir is not None and bdir.is_dir():
            rebased_cad: Dict[str, str] = {}
            for k, v in raw_cad.items():
                vp = _Path(v)
                local_cand = bdir / vp.name
                if local_cand.exists():
                    rebased_cad[k] = str(local_cand.resolve())
                else:
                    rebased_cad[k] = v
            auto_map = {
                "cmm_csv": "propeller_cmm_inspection.csv",
                "pff": "propeller_parametric_genericblade.pff",
                "running_step": "propeller_running_solid.step",
                "manufacturing_unloaded_step": "propeller_manufacturing_unloaded.step",
                "periodic_sector_step": "propeller_periodic_sector.step",
                "running_analytical_igs": "propeller_running_analytical.igs",
                "manufacturing_unloaded_igs": "propeller_manufacturing_unloaded.igs",
                "running_brep_usda": "propeller_running_brep.usda",
                "running_brep_usdc": "propeller_running_brep.usdc",
                "stern_assembly_usda": "propulsion_stern_assembly.usda",
                "stern_assembly_usdc": "propulsion_stern_assembly.usdc",
                "esd_appendages_step": "propeller_esd_appendages.step",
                "rudder_step": "propeller_rudder.step",
                "viscous_trimmed_running_step": "propeller_viscous_trimmed_running.step",
                "viscous_trimmed_unloaded_step": "propeller_viscous_trimmed_unloaded.step",
                "dossier_pdf": "propeller_dossier.pdf",
                "dossier_html": "propeller_dossier.html",
                "mesh_stl": "propeller_mesh.stl",
                "fields_vtp": "propeller_fields.vtp",
            }
            for ak, afn in auto_map.items():
                if ak not in rebased_cad and (bdir / afn).is_file():
                    rebased_cad[ak] = str((bdir / afn).resolve())
            raw_cad = rebased_cad

        res_obj = cls(
            spec=BladeDesignSpec.from_dict(d.get("spec")),
            geometry_running=BladeGeometry.from_dict(d["geometry_running"]),
            geometry_unloaded=BladeGeometry.from_dict(d["geometry_unloaded"]) if d.get("geometry_unloaded") else None,
            wake_summary=dict(d.get("wake_summary") or {}),
            candidates=list(d.get("candidates") or []),
            lifting_line=dict(d.get("lifting_line") or {}),
            sections_report=dict(d.get("sections_report") or {}),
            vlm_report=dict(d.get("vlm_report") or {}),
            bem3d_steady=dict(d.get("bem3d_steady") or {}),
            bem3d_unsteady=dict(d.get("bem3d_unsteady") or {}),
            acoustics=dict(d.get("acoustics") or {}),
            strength=dict(d.get("strength") or {}),
            iso484=dict(d.get("iso484") or {}),
            cad_files=raw_cad,
            cfd_openwater=dict(d.get("cfd_openwater") or {}),
            cfd_behind=dict(d.get("cfd_behind") or {}),
            bseries_benchmark=dict(d.get("bseries_benchmark") or {}),
            parametric_optimization=dict(d.get("parametric_optimization") or {}),
            twin_summary=dict(d.get("twin_summary") or {}),
            rans_bem_coupling=dict(d.get("rans_bem_coupling") or {}),
            cpp_combinator=dict(d.get("cpp_combinator") or {}),
            cavitation_urn=dict(d.get("cavitation_urn") or {}),
            multifidelity=dict(d.get("multifidelity") or {}),
            nozzle_esd=dict(d.get("nozzle_esd") or {}),
            bollard_report=dict(d.get("bollard_report") or {}),
            rudder_report=dict(d.get("rudder_report") or {}),
            radial_nurbs=dict(d.get("radial_nurbs") or {}),
            sdf_audit=dict(d.get("sdf_audit") or {}),
            option3_provisions=dict(d.get("option3_provisions") or {}),
            realistic_envelope=dict(d.get("realistic_envelope") or {}),
            architecture_tournament=dict(d.get("architecture_tournament") or {}),
            recommended_system_upgrade=dict(d.get("recommended_system_upgrade") or {}),
            design_checks=dict(d.get("design_checks") or {}),
            bottleneck_gates=[str(x) for x in (d.get("bottleneck_gates") or [])],
            converged=bool(d.get("converged", True)),
            iterations=int(d.get("iterations", 1)),
            warnings=[str(w) for w in (d.get("warnings") or [])],
            metadata=dict(d.get("metadata") or {}),
        )
        if "parametric_curves" not in res_obj.metadata or "design_procedure_stages" not in res_obj.metadata:
            try:
                from . import parametric_curves as _pc

                _pc.populate_result_parametric_metadata(res_obj)
            except Exception:
                pass
        return res_obj


def build_option3_propulsor_provisions(spec: "BladeDesignSpec") -> Dict[str, Any]:
    """Return structured solver-tier registry for Option-2 defaults and Option-3 pluggable modules."""
    wm = str(spec.wake_alignment_model or "prescribed_helical").strip().lower()
    ap = str(spec.acoustic_propagator or "compact_iso17208").strip().lower()
    am = str(spec.fsi_added_mass_model or "strip_lumped").strip().lower()
    pc = str(spec.palm_contact_model or "clamped").strip().lower()
    return {
        "wake_alignment_model": {
            "active": wm,
            "options": ["prescribed_helical", "lagrangian_free_wake"],
            "tier": "T3_OPTION3" if wm == "lagrangian_free_wake" else "T2_PANEL_BEM",
        },
        "acoustic_propagator": {
            "active": ap,
            "options": ["compact_iso17208", "farassat_1a_fwh"],
            "tier": "T3_OPTION3" if ap == "farassat_1a_fwh" else "T2_PANEL_BEM",
        },
        "fsi_added_mass_model": {
            "active": am,
            "options": ["strip_lumped", "dense_bem_m_hydro"],
            "tier": "T3_OPTION3" if am == "dense_bem_m_hydro" else "T2_PANEL_BEM",
        },
        "palm_contact_model": {
            "active": pc,
            "options": ["clamped", "bolted_contact_gap"],
            "tier": "T3_OPTION3" if pc == "bolted_contact_gap" else "T2_PANEL_BEM",
        },
    }
