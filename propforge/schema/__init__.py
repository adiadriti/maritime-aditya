"""Declarative Pydantic v2 parametric schemas, engineering presets, and Maritime Studio adapters."""

from __future__ import annotations

from .maritime_studio import (
    HRBS_MAGIC,
    HRBS_VERSION,
    from_hullres_dict,
    pack_hrbs_bundle,
    sanitize_json_meta,
    to_hullres_dict,
    unpack_hrbs_bundle,
)
from .models import (
    ControlPointSpec,
    DesignVariableDescriptor,
    DuctSpec,
    FilletSpec,
    FoilFamilySpec,
    HubSpec,
    MaterialSpec,
    OperatingPointSpec,
    PropellerSpec,
    RadialLawsBundle,
    RadialLawSpec,
    StatorSpec,
)
from .presets import (
    PRESET_REGISTRY,
    get_preset,
    high_skew_5blade_merchant,
    kort_nozzle_ducted_thruster,
    list_presets,
    low_noise_auv_propulsor,
    rotor_stator_pumpjet,
)

__all__ = [
    "ControlPointSpec",
    "DesignVariableDescriptor",
    "DuctSpec",
    "FilletSpec",
    "FoilFamilySpec",
    "HRBS_MAGIC",
    "HRBS_VERSION",
    "HubSpec",
    "MaterialSpec",
    "OperatingPointSpec",
    "PRESET_REGISTRY",
    "PropellerSpec",
    "RadialLawSpec",
    "RadialLawsBundle",
    "StatorSpec",
    "from_hullres_dict",
    "get_preset",
    "high_skew_5blade_merchant",
    "kort_nozzle_ducted_thruster",
    "list_presets",
    "low_noise_auv_propulsor",
    "pack_hrbs_bundle",
    "rotor_stator_pumpjet",
    "to_hullres_dict",
    "unpack_hrbs_bundle",
]
