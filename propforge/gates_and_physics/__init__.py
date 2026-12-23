"""Classification gates, Lifting-Line/BEMT hydrodynamics, hydroelastic pre-twist, and CFD/CAD mesh I/O."""

from __future__ import annotations

from .class_rules import evaluate_class_rules
from .hydroelastic import (
    build_coupled_bending_torsion_operator,
    map_nodal_fea_deflections_to_uv,
    solve_cold_to_hot_pretwist,
)
from .jax_physics import DifferentiablePropForgePhysics, build_maritime_studio_12d_jax_polisher
from .lifting_line import evaluate_lifting_line, radial_wake_profile
from .mesh_io import (
    compute_patch_areas_m2,
    encode_assembly_hrbs,
    export_audit_json,
    export_named_multisolid_stl,
    export_wavefront_obj,
    parse_multisolid_stl_zones,
)

__all__ = [
    "DifferentiablePropForgePhysics",
    "build_coupled_bending_torsion_operator",
    "build_maritime_studio_12d_jax_polisher",
    "compute_patch_areas_m2",
    "encode_assembly_hrbs",
    "evaluate_class_rules",
    "evaluate_lifting_line",
    "export_audit_json",
    "export_named_multisolid_stl",
    "export_wavefront_obj",
    "map_nodal_fea_deflections_to_uv",
    "parse_multisolid_stl_zones",
    "radial_wake_profile",
    "solve_cold_to_hot_pretwist",
]
