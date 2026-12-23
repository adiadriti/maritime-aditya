"""Dual-track topological solid & CAD engine (Track A: Manifold3D + F-Rep CFD, Track B: Clocked NURBS .3dm CAM)."""

from __future__ import annotations

from .semantic_ids import PATCH_COLORS_RGB, PATCH_INDEX_MAP, SEMANTIC_PATCH_NAMES, SemanticIDRegistry
from .track_cam_brep import (
    BRepKernelAdapter,
    UsdBrepSMLibAdapter,
    build_cam_nurbs_assembly,
    compute_blade_hub_intersection_curve,
    duct_meridian_profile,
    export_nurbs_3dm,
    hub_meridian_profile,
)
from .track_fast_cfd import (
    FastCFDAssemblyResult,
    audit_manifold_watertightness,
    build_analytical_blade_manifold,
    build_fast_cfd_TrackA_assembly,
    build_revolved_profile_manifold,
)

__all__ = [
    "BRepKernelAdapter",
    "FastCFDAssemblyResult",
    "PATCH_COLORS_RGB",
    "PATCH_INDEX_MAP",
    "SEMANTIC_PATCH_NAMES",
    "SemanticIDRegistry",
    "UsdBrepSMLibAdapter",
    "audit_manifold_watertightness",
    "build_analytical_blade_manifold",
    "build_cam_nurbs_assembly",
    "build_fast_cfd_TrackA_assembly",
    "build_revolved_profile_manifold",
    "compute_blade_hub_intersection_curve",
    "duct_meridian_profile",
    "export_nurbs_3dm",
    "hub_meridian_profile",
]
