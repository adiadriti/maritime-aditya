"""Pydantic v2 JSON/YAML declarative parametric models for PropForge."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence, Tuple, Union

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LAW_NAMES: Tuple[str, ...] = (
    "pitch_over_D",
    "rake_over_D",
    "skew_deg",
    "chord_over_D",
    "thickness_over_c",
    "camber_over_c",
    "tip_rake_over_D",
)

HUB_SHAPE_OPTIONS: Tuple[str, ...] = (
    "cylindrical",
    "conical_tapered",
    "spherical_barrel_cpp",
    "flared_pod",
    "pumpjet_flow_guide",
)

BOSS_CAP_SHAPE_OPTIONS: Tuple[str, ...] = (
    "ogive_dome",
    "conical_naval",
    "truncated_vortex_damping",
    "costa_bulb",
    "pbcf_finned",
)

HubShapeLiteral = Literal[
    "cylindrical",
    "conical_tapered",
    "spherical_barrel_cpp",
    "flared_pod",
    "pumpjet_flow_guide",
]

BossCapShapeLiteral = Literal[
    "ogive_dome",
    "conical_naval",
    "truncated_vortex_damping",
    "costa_bulb",
    "pbcf_finned",
]


def _check_finite(v: float, field_name: str) -> float:
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"{field_name} must be finite (got {v!r})")
    return fv


@dataclass(frozen=True)
class DesignVariableDescriptor:
    """Flat index mapping for an optimization/sensitivity design variable."""

    index: int
    key: str
    law_name: str
    cp_index: int
    value: float
    min_val: float
    max_val: float
    locked: bool


class MaterialSpec(BaseModel):
    """Marine propulsor structural material specification (SI & MPa conventions)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    name: str = Field(default="Cu3_NAB", min_length=1)
    density_kgm3: float = Field(default=7600.0, gt=100.0, le=25000.0)
    youngs_modulus_Pa: float = Field(default=120.0e9, gt=1.0e8, le=1.0e12)
    poissons_ratio: float = Field(default=0.33, gt=0.01, lt=0.499)
    tensile_strength_MPa: float = Field(default=630.0, gt=20.0, le=5000.0)
    allowable_stress_MPa: float = Field(default=155.0, gt=5.0, le=2500.0)
    dnv_f_material: float = Field(
        default=1.00,
        gt=0.2,
        le=3.0,
        description="Classification material factor (1.00 for Cu3 Ni-Al-Bronze per DNV/ABS).",
    )

    @classmethod
    def cu3_nab(cls) -> "MaterialSpec":
        """ISO 3755 / DNV Cu3 Nickel-Aluminium Bronze (NAB)."""
        return cls(
            name="Cu3_NAB",
            density_kgm3=7600.0,
            youngs_modulus_Pa=120.0e9,
            poissons_ratio=0.33,
            tensile_strength_MPa=630.0,
            allowable_stress_MPa=155.0,
            dnv_f_material=1.00,
        )

    @classmethod
    def cfrp(cls) -> "MaterialSpec":
        """Marine autoclave-cured Carbon-Fiber Reinforced Polymer (CFRP) composite."""
        return cls(
            name="CFRP",
            density_kgm3=1580.0,
            youngs_modulus_Pa=95.0e9,
            poissons_ratio=0.28,
            tensile_strength_MPa=980.0,
            allowable_stress_MPa=240.0,
            dnv_f_material=1.18,
        )


class OperatingPointSpec(BaseModel):
    """Hydrodynamic, cavitation, and structural operating point specification."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    V_s_ms: float = Field(default=10.29, gt=0.05, le=60.0, description="Ship speed V_s [m/s]")
    wake_fraction_w: float = Field(default=0.26, ge=-0.35, le=0.85, description="Effective wake fraction w [-]")
    thrust_req_N: float = Field(default=920_000.0, gt=1.0, le=5.0e7, description="Required rotor thrust T [N]")
    shaft_rpm: float = Field(default=105.0, gt=1.0, le=15000.0, description="Shaft rotational speed [RPM]")
    immersion_depth_m: float = Field(default=6.2, gt=0.05, le=2000.0, description="Shaft immersion depth [m]")
    rho_kgm3: float = Field(default=1025.9, gt=800.0, le=1200.0, description="Seawater density [kg/m^3]")
    nu_m2s: float = Field(default=1.189e-6, gt=1.0e-7, le=1.0e-4, description="Kinematic viscosity [m^2/s]")
    p_atm_Pa: float = Field(default=101_325.0, ge=0.0, le=5.0e5, description="Atmospheric pressure [Pa]")
    p_vapor_Pa: float = Field(default=1_705.0, ge=100.0, le=5.0e4, description="Vapor pressure [Pa]")
    material: MaterialSpec = Field(default_factory=MaterialSpec.cu3_nab)

    @property
    def V_A_ms(self) -> float:
        return float(self.V_s_ms) * (1.0 - float(self.wake_fraction_w))

    @property
    def n_rps(self) -> float:
        return float(self.shaft_rpm) / 60.0

    @property
    def omega_rads(self) -> float:
        return 2.0 * math.pi * self.n_rps

    @property
    def static_pressure_shaft_Pa(self) -> float:
        return float(self.p_atm_Pa) + float(self.rho_kgm3) * 9.80665 * float(self.immersion_depth_m)

    def advance_ratio_J(self, D_m: float) -> float:
        return self.V_A_ms / max(self.n_rps * float(D_m), 1.0e-12)

    def cavitation_number_sigma_n(self, D_m: float) -> float:
        dyn = 0.5 * float(self.rho_kgm3) * (self.n_rps * float(D_m)) ** 2
        return (self.static_pressure_shaft_Pa - float(self.p_vapor_Pa)) / max(dyn, 1.0e-9)


class ControlPointSpec(BaseModel):
    """Single radial spline control point with optimizer bounds and lock flag."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    value: float
    min_val: float
    max_val: float
    locked: bool = False

    @model_validator(mode="after")
    def _validate_bounds(self) -> "ControlPointSpec":
        _check_finite(self.value, "value")
        _check_finite(self.min_val, "min_val")
        _check_finite(self.max_val, "max_val")
        if self.min_val > self.max_val:
            raise ValueError(f"min_val ({self.min_val}) cannot exceed max_val ({self.max_val})")
        if self.value < self.min_val - 1.0e-9 or self.value > self.max_val + 1.0e-9:
            raise ValueError(
                f"ControlPoint value ({self.value}) outside bounds [{self.min_val}, {self.max_val}]"
            )
        return self


class RadialLawSpec(BaseModel):
    """Parametric radial distribution law over normalized radius xi = (r - r_h) / (R - r_h)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    name: str
    units: str = "-"
    basis: Literal["bernstein", "cubic_bspline"] = "bernstein"
    control_points: List[ControlPointSpec] = Field(min_length=2)
    internal_knots: List[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_spline_topology(self) -> "RadialLawSpec":
        n_cp = len(self.control_points)
        if self.basis == "cubic_bspline":
            if n_cp < 4:
                raise ValueError(f"cubic_bspline law '{self.name}' requires at least 4 control points (got {n_cp})")
            n_req_internal = n_cp - 4
            if len(self.internal_knots) == 0 and n_req_internal > 0:
                step = 1.0 / float(n_req_internal + 1)
                self.internal_knots = [round(step * (k + 1), 8) for k in range(n_req_internal)]
            elif len(self.internal_knots) != n_req_internal:
                raise ValueError(
                    f"cubic_bspline law '{self.name}' with {n_cp} control points needs "
                    f"{n_req_internal} internal knots (got {len(self.internal_knots)})"
                )
            prev = 0.0
            for kv in self.internal_knots:
                _check_finite(kv, "internal_knot")
                if not (0.0 < kv < 1.0) or kv < prev:
                    raise ValueError(f"internal_knots must be non-decreasing in (0, 1): {self.internal_knots}")
                prev = kv
        return self

    @property
    def coeffs(self) -> List[float]:
        return [float(cp.value) for cp in self.control_points]

    def full_clamped_knots(self) -> List[float]:
        """Return full clamped p=3 knot vector [0,0,0,0, k_1..k_m, 1,1,1,1]."""
        return [0.0, 0.0, 0.0, 0.0, *[float(k) for k in self.internal_knots], 1.0, 1.0, 1.0, 1.0]

    @classmethod
    def from_values(
        cls,
        name: str,
        values: Sequence[float],
        *,
        units: str = "-",
        basis: Literal["bernstein", "cubic_bspline"] = "bernstein",
        min_val: float = -10.0,
        max_val: float = 10.0,
        lock_ends: Tuple[bool, bool] = (False, False),
        all_locked: bool = False,
        internal_knots: Sequence[float] = (),
    ) -> "RadialLawSpec":
        vals = [float(v) for v in values]
        cps: List[ControlPointSpec] = []
        for idx, v in enumerate(vals):
            lo = min(float(min_val), v)
            hi = max(float(max_val), v)
            locked = bool(all_locked)
            if idx == 0 and lock_ends[0]:
                locked = True
            if idx == len(vals) - 1 and lock_ends[1]:
                locked = True
            cps.append(ControlPointSpec(value=v, min_val=lo, max_val=hi, locked=locked))
        return cls(
            name=name,
            units=units,
            basis=basis,
            control_points=cps,
            internal_knots=[float(k) for k in internal_knots],
        )


class RadialLawsBundle(BaseModel):
    """The 7 canonical PropForge radial distribution laws."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    pitch_over_D: RadialLawSpec
    rake_over_D: RadialLawSpec
    skew_deg: RadialLawSpec
    chord_over_D: RadialLawSpec
    thickness_over_c: RadialLawSpec
    camber_over_c: RadialLawSpec
    tip_rake_over_D: RadialLawSpec

    def as_map(self) -> Dict[str, RadialLawSpec]:
        return {name: getattr(self, name) for name in LAW_NAMES}


class FoilFamilySpec(BaseModel):
    """2D cylindrical hydrofoil section family & discretization specification."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    family: Literal["naca66_a08", "cst"] = "naca66_a08"
    cst_thickness_weights: List[float] = Field(
        default_factory=lambda: [0.185, 0.235, 0.215, 0.145],
        min_length=2,
        description="Normalized CST Bernstein shape weights A_i (scaled radially to hit t_max/c).",
    )
    cst_camber_weights: List[float] = Field(
        default_factory=lambda: [0.14, 0.21, 0.19, 0.12],
        min_length=2,
        description="Normalized CST Bernstein camber shape weights C_j (scaled radially to hit f_max/c).",
    )
    t_te_over_c: float = Field(default=0.0085, gt=1.0e-4, le=0.08, description="Finite TE thickness ratio t_TE / c")
    t_te_min_m: float = Field(default=0.0008, gt=1.0e-5, le=0.05, description="Minimum manufacturable TE thickness [m]")
    n_chord: int = Field(default=57, ge=25, le=201, description="Cosine-clustered chordwise grid samples")
    n_radial: int = Field(default=39, ge=17, le=121, description="Spanwise samples across xi in [-0.12, 1.0]")

    @field_validator("cst_thickness_weights")
    @classmethod
    def _validate_positive_cst_thickness(cls, v: List[float]) -> List[float]:
        vals = [_check_finite(x, "cst_thickness_weights") for x in v]
        if vals[0] <= 0.0 or max(vals) <= 0.0:
            raise ValueError("cst_thickness_weights must have positive A0 and positive shape values")
        return vals


class HubSpec(BaseModel):
    """Axisymmetric/cheeked hub & parametric aft boss/fairwater cap specification with clocked Z-sector NURBS seams."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    hub_ratio: float = Field(default=0.18, ge=0.10, le=0.45, description="r_hub / R")
    hub_shape: HubShapeLiteral = Field(
        default="conical_tapered",
        description="Parametric hub barrel shape family.",
    )
    boss_cap_shape: BossCapShapeLiteral = Field(
        default="ogive_dome",
        description="Parametric aft boss / fairwater cap shape family.",
    )
    axial_fwd_over_D: float = Field(default=0.22, gt=0.05, le=0.80)
    axial_aft_over_D: float = Field(default=0.20, gt=0.05, le=0.80)
    boss_cap_length_over_D: float = Field(default=0.18, ge=0.04, le=0.60)
    nose_taper_ratio: float = Field(default=0.94, ge=0.50, le=1.05)
    clocked_seams: bool = Field(default=True, description="Place sector seams strictly at theta_blade + pi/Z")


class DuctSpec(BaseModel):
    """Accelerating Kort nozzle (19A / 37) or decelerating pump-jet shroud specification."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    enabled: bool = False
    profile: Literal["accelerating_19a", "accelerating_37", "decelerating_pumpjet"] = "accelerating_19a"
    length_over_D: float = Field(default=0.50, gt=0.20, le=1.40)
    tip_gap_over_D: float = Field(default=0.008, gt=0.001, le=0.05)
    chord_angle_deg: float = Field(default=10.2, ge=-12.0, le=25.0)
    max_thickness_over_c: float = Field(default=0.15, gt=0.04, le=0.32)
    camber_over_c: float = Field(default=0.065, ge=-0.08, le=0.18)
    axial_center_over_D: float = Field(default=0.01, ge=-0.30, le=0.40)
    te_thickness_over_c: float = Field(default=0.018, gt=0.002, le=0.08)


class StatorSpec(BaseModel):
    """Pre-swirl or post-swirl pump-jet stator vane row specification."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    enabled: bool = False
    position: Literal["post_swirl", "pre_swirl"] = "post_swirl"
    n_vanes: int = Field(default=9, ge=3, le=19)
    axial_offset_over_D: float = Field(default=0.22, gt=0.10, le=0.65)
    chord_over_D: float = Field(default=0.125, gt=0.04, le=0.35)
    thickness_over_c: float = Field(default=0.095, gt=0.03, le=0.24)
    camber_over_c: float = Field(default=0.038, ge=-0.10, le=0.12)
    swirl_angle_root_deg: float = Field(default=16.0, ge=-45.0, le=45.0)
    swirl_angle_tip_deg: float = Field(default=11.0, ge=-45.0, le=45.0)


class FilletSpec(BaseModel):
    """Variable-radius C2 smooth-minimum root junction fillet specification."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    enabled: bool = True
    r_f_mid_over_t_root: float = Field(default=0.58, gt=0.08, le=1.25)
    beta: float = Field(default=1.35, gt=0.25, le=4.0)
    collar_radial_samples: int = Field(default=20, ge=12, le=48)
    collar_theta_samples: int = Field(default=28, ge=16, le=64)
    collar_axial_samples: int = Field(default=34, ge=20, le=80)


class PropellerSpec(BaseModel):
    """Complete declarative PropForge marine propulsor specification (SI metres [m])."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    name: str = Field(default="High-Skew 5-Blade Merchant", min_length=1)
    preset_id: str = Field(default="high_skew_5blade_merchant")
    description: str = Field(default="")
    kind: Literal["fpp", "cpp"] = "fpp"
    Z: int = Field(default=5, ge=2, le=13)
    D_m: float = Field(default=6.20, gt=0.05, le=20.0, description="Propeller diameter D [m]")
    hand: Literal["right", "left"] = "right"
    disk_center_cfd_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    operating_point: OperatingPointSpec = Field(default_factory=OperatingPointSpec)
    radial_laws: RadialLawsBundle
    foil_family: FoilFamilySpec = Field(default_factory=FoilFamilySpec)
    hub: HubSpec = Field(default_factory=HubSpec)
    duct: DuctSpec = Field(default_factory=DuctSpec)
    stator: StatorSpec = Field(default_factory=StatorSpec)
    fillet: FilletSpec = Field(default_factory=FilletSpec)
    include_mrf_domain: bool = False
    mrf_radius_over_D: float = Field(default=0.58, gt=0.51, le=1.20)
    mrf_length_over_D: float = Field(default=0.48, gt=0.25, le=1.50)

    @property
    def R_m(self) -> float:
        return 0.5 * float(self.D_m)

    @property
    def r_hub_m(self) -> float:
        return float(self.hub.hub_ratio) * self.R_m

    def get_design_variables(self, include_locked: bool = False) -> List[DesignVariableDescriptor]:
        """List all radial control point variables in deterministic order."""
        out: List[DesignVariableDescriptor] = []
        idx = 0
        for law_name in LAW_NAMES:
            law: RadialLawSpec = getattr(self.radial_laws, law_name)
            for cp_i, cp in enumerate(law.control_points):
                if not include_locked and cp.locked:
                    continue
                out.append(
                    DesignVariableDescriptor(
                        index=idx,
                        key=f"{law_name}[{cp_i}]",
                        law_name=law_name,
                        cp_index=cp_i,
                        value=float(cp.value),
                        min_val=float(cp.min_val),
                        max_val=float(cp.max_val),
                        locked=bool(cp.locked),
                    )
                )
                idx += 1
        return out

    def pack_design_vector(self, include_locked: bool = False) -> np.ndarray:
        """Pack active radial control points into a 1D float64 design vector."""
        dvs = self.get_design_variables(include_locked=include_locked)
        return np.array([dv.value for dv in dvs], dtype=np.float64)

    def design_bounds(self, include_locked: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Return (lower_bounds, upper_bounds) arrays for active design variables."""
        dvs = self.get_design_variables(include_locked=include_locked)
        lo = np.array([dv.min_val for dv in dvs], dtype=np.float64)
        hi = np.array([dv.max_val for dv in dvs], dtype=np.float64)
        return lo, hi

    def with_design_vector(self, vec: Sequence[float], include_locked: bool = False) -> "PropellerSpec":
        """Return an immutable updated copy of PropellerSpec with new design vector values."""
        dvs = self.get_design_variables(include_locked=include_locked)
        if len(vec) != len(dvs):
            raise ValueError(f"Expected design vector of length {len(dvs)}, got {len(vec)}")
        data = self.model_dump(mode="python")
        for dv, val in zip(dvs, vec):
            cp_dict = data["radial_laws"][dv.law_name]["control_points"][dv.cp_index]
            fv = float(np.clip(float(val), cp_dict["min_val"], cp_dict["max_val"]))
            cp_dict["value"] = fv
        return PropellerSpec.model_validate(data)

    def with_control_point(self, law_name: str, cp_index: int, value: float) -> "PropellerSpec":
        """Return an updated PropellerSpec modifying a single radial law control point."""
        if law_name not in LAW_NAMES:
            raise ValueError(f"Unknown radial law '{law_name}'")
        data = self.model_dump(mode="python")
        cps = data["radial_laws"][law_name]["control_points"]
        if not (0 <= cp_index < len(cps)):
            raise IndexError(f"cp_index {cp_index} out of range for '{law_name}' (len={len(cps)})")
        cp_dict = cps[cp_index]
        fv = float(value)
        cp_dict["min_val"] = min(float(cp_dict["min_val"]), fv)
        cp_dict["max_val"] = max(float(cp_dict["max_val"]), fv)
        cp_dict["value"] = fv
        return PropellerSpec.model_validate(data)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=indent, allow_nan=False)

    @classmethod
    def from_json(cls, payload: Union[str, bytes]) -> "PropellerSpec":
        return cls.model_validate(json.loads(payload))

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)

    @classmethod
    def from_yaml(cls, payload: Union[str, bytes]) -> "PropellerSpec":
        return cls.model_validate(yaml.safe_load(payload))

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() in (".yaml", ".yml"):
            p.write_text(self.to_yaml(), encoding="utf-8")
        else:
            p.write_text(self.to_json(indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "PropellerSpec":
        p = Path(path)
        txt = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            return cls.from_yaml(txt)
        return cls.from_json(txt)
