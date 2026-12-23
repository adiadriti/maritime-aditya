"""Phase 1 Adversarial Audit Suite — Specialist 3 (`topology-stress`):
Watertight 2-Manifold CSG, Semantic CFD Boundary Patch Integrity & Single-Passage (`1/Z`) Periodic Ansys Fluent CFD.

Scope covered:
1. Dynamic Path & Symbol Resolution across:
   - `propforge/topology/semantic_ids.py`
   - `propforge/topology/track_fast_cfd.py`
   - `propforge/topology/esd_pbcf.py`
   - `propforge/cpp/kinematics.py`
   - `propforge/gates_and_physics/mesh_io.py`
   - `propforge/cfd/periodic_domain.py`
   - `hullres/blade/cfd_openwater.py`
2. 30-Case Deterministic Adversarial Fuzz Sweep covering:
   - Tip skew up to `55 deg` (right & left hand, `Z = 3..7`, balanced negative-mid / high-tip skew, wide chord),
   - High generator rake (`+0.14 D` aft and `-0.08 D` forward) and non-zero stern `disk_center_cfd_m`,
   - Thin sub-millimetre leading edges (`R_LE < 1.0 mm` verified analytically),
   - Steep Kappel / CLT tip curl (`tip_rake_over_D` up to `+0.060` and `-0.040`),
   - CPP slewed to `-26 deg` astern (tilted spindle, axial offset, `55 deg` skew, spherical hub + palm flange),
   - Tight Kort nozzle tip clearance (`0.5% D`, i.e., `tip_gap_over_D = 0.005` across `19A`, `37`, `33_decel`),
   - PBCF boss-cap fins across conical / spherical / compact / extended hub+boss combinations,
   - Multi-vane pump-jet & pre-swirl stators (`5, 7, 9, 11, 13` vanes) across hub/boss combinations.
3. 100% 2-Manifold Watertightness & Semantic CFD Patch Integrity:
   - `manifold.status() == NoError`, `0` open boundary edges, `0` non-manifold edges, `0` misoriented half-edges,
     `0` self-intersections (divergence vs exact boolean winding volume parity), `0` collapsed/zero-area degenerate
     triangles, positive enclosed volume, and intact semantic CFD zone labels:
     `blade_suction`, `blade_pressure`, `blade_le`, `blade_te`, `blade_tip`, `root_fillet`,
     `palm_flange`, `hub`, `boss_cap`, `duct`, `stator`, `mrf_fluid` in exported multi-solid `.stl` files.
4. Single-Passage (`1/Z` Wheel) Rotational-Periodic Ansys Fluent 2026 R1 Package:
   - Exact `R_x(+2*pi/Z)` rotational correspondence (`< 1e-6 m` vertex & triangle-centroid Hausdorff error) between
     `periodic_theta_minus` (Side A) and `periodic_theta_plus` (Side B),
   - Positive periodic-wall clearance margin and zero 3D boolean blade/fin clipping even on `55 deg` skewed blades,
     `-26 deg` astern-slewed CPP rotors, and PBCF fins,
   - `ast.parse` + structural validation of generated PyFluent 2026 R1 Watertight Geometry `.py` and Fluent `.jou`
     MRF scripts with zero OpenFOAM artifacts.
"""

from __future__ import annotations

import ast
import inspect
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import manifold3d as m3d
import numpy as np
import pytest
from scipy.spatial import cKDTree

import hullres.blade.cfd_openwater as mod_cfd_openwater
import propforge.cfd.periodic_domain as mod_periodic_domain
import propforge.cpp.kinematics as mod_cpp_kinematics
import propforge.gates_and_physics.mesh_io as mod_mesh_io
import propforge.topology.esd_pbcf as mod_esd_pbcf
import propforge.topology.semantic_ids as mod_semantic_ids
import propforge.topology.track_fast_cfd as mod_track_fast_cfd
from hullres.blade import radial_nurbs
from hullres.blade.cfd_openwater import (
    OpenWaterCFDConfig,
    build_openwater_domain_cad,
    export_fluent_periodic_deck_for_geometry,
)
from hullres.blade.spec import (
    BladeDesignSpec,
    BladeGeometry,
    ESDSpec,
    NozzleSpec,
    OperatingCondition,
    SpindleAxisSpec,
)
from propforge.cfd.periodic_domain import (
    PeriodicCFDConfig,
    _build_helical_center_angle_evaluator,
    _build_interior_guard_wedge,
    build_periodic_1_over_Z_cfd_domain,
    export_fluent_periodic_mrf_deck,
)
from propforge.cpp.kinematics import (
    build_cpp_hub_palm_manifold,
    evaluate_cpp_articulated_blade_and_jacobians,
)
from propforge.gates_and_physics.mesh_io import (
    export_named_multisolid_stl,
    parse_multisolid_stl_zones,
)
from propforge.math_kernel.hydrofoils import synthesize_foil_section
from propforge.math_kernel.radial_laws import evaluate_radial_laws_bundle
from propforge.schema.maritime_studio import to_hullres_dict
from propforge.schema.models import PropellerSpec
from propforge.schema.presets import (
    high_skew_5blade_merchant,
    kort_nozzle_ducted_thruster,
    low_noise_auv_propulsor,
    rotor_stator_pumpjet,
)
from propforge.topology.esd_pbcf import (
    build_esd_and_nozzle_manifolds,
    synthesize_pbcf_fin_grids,
)
from propforge.topology.semantic_ids import (
    PATCH_COLORS_RGB,
    PATCH_INDEX_MAP,
    SEMANTIC_PATCH_NAMES,
    SemanticIDRegistry,
)
from propforge.topology.track_fast_cfd import (
    audit_manifold_watertightness,
    build_analytical_blade_manifold,
    build_fast_cfd_TrackA_assembly,
    build_revolved_profile_manifold,
)

REQUIRED_12_CFD_SEMANTIC_ZONES: Tuple[str, ...] = (
    "blade_suction",
    "blade_pressure",
    "blade_le",
    "blade_te",
    "blade_tip",
    "root_fillet",
    "palm_flange",
    "hub",
    "boss_cap",
    "duct",
    "stator",
    "mrf_fluid",
)

FORBIDDEN_OPENFOAM_PATTERNS: Tuple[str, ...] = (
    "snappyhexmesh",
    "blockmesh",
    "controldict",
    "fvschemes",
    "fvsolution",
    "surfacefeatureextract",
    "simplefoam",
    "pimplefoam",
    "interfoam",
    "openfoam",
    "foamfile",
)


@dataclass(frozen=True)
class AdversarialCaseDef:
    """Deterministic adversarial CSG & semantic CFD zone audit case definition."""

    case_id: int
    slug: str
    category: str
    builder_mode: str  # "track_a" | "cpp_hub_palm" | "esd_nozzle"
    build_spec: Callable[[], PropellerSpec]
    include_mrf: bool = False
    cpp_delta_phi_deg: float = 0.0
    cpp_x_spindle_m: float = 0.0
    cpp_tilt_deg: float = 0.0
    use_hullres_geom_for_cpp: bool = False
    esd_spec: Optional[ESDSpec] = None
    nozzle_spec: Optional[NozzleSpec] = None
    expect_sub_mm_le: bool = False
    expected_zones: Tuple[str, ...] = ()


def _set_law(spec: PropellerSpec, law_name: str, values: List[float]) -> PropellerSpec:
    out = spec.model_copy(deep=True)
    n_cp = len(out.radial_laws.as_map()[law_name].control_points)
    for idx in range(min(n_cp, len(values))):
        out = out.with_control_point(law_name, idx, float(values[idx]))
    return out


def _fast_grid(spec: PropellerSpec, n_chord: int = 49, n_radial: int = 31) -> PropellerSpec:
    out = spec.model_copy(deep=True)
    out.foil_family.n_chord = int(n_chord)
    out.foil_family.n_radial = int(n_radial)
    return out


def _min_radial_le_radius_mm(spec: PropellerSpec) -> float:
    """Compute minimum analytical leading-edge nose radius `R_LE` [mm] across span `xi in [0.05, 0.96]`."""
    xi = np.linspace(0.05, 0.96, 19, dtype=np.float64)
    laws = evaluate_radial_laws_bundle(spec, xi)
    D = float(spec.D_m)
    min_r_le_m = float("inf")
    for idx in range(len(xi)):
        c_m = float(laws["chord_over_D"][idx]) * D
        toc = float(laws["thickness_over_c"][idx])
        foc = float(laws["camber_over_c"][idx])
        t_te_m = max(float(spec.foil_family.t_te_over_c) * c_m, float(spec.foil_family.t_te_min_m))
        sec = synthesize_foil_section(
            chord_m=c_m,
            t_max_over_c=toc,
            f_max_over_c=foc,
            t_te_m=t_te_m,
            foil_spec=spec.foil_family,
        )
        min_r_le_m = min(min_r_le_m, float(sec["r_le_m"]))
    return 1000.0 * min_r_le_m


def _build_30_adversarial_cases() -> List[AdversarialCaseDef]:
    """Construct 30 deterministic adversarial propulsor topology combinations."""
    base_blade_zones = (
        "blade_suction",
        "blade_pressure",
        "blade_le",
        "blade_te",
        "blade_tip",
        "root_fillet",
        "hub",
        "boss_cap",
    )
    cases: List[AdversarialCaseDef] = []

    # --- Group A (Cases 01-05): Extreme 55-deg Skew Across Blade Counts, Handedness & Chord Widths ---
    def _c01() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        return _set_law(s, "skew_deg", [0.0, -8.0, 14.0, 36.0, 55.0])

    cases.append(AdversarialCaseDef(
        1, "skew55_5b_rh_merchant", "skew_55deg", "track_a", _c01,
        include_mrf=False, expected_zones=base_blade_zones,
    ))

    def _c02() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.hand = "left"
        s.Z = 6
        s = _set_law(s, "skew_deg", [0.0, -12.0, 10.0, 34.0, 55.0])
        return _set_law(s, "chord_over_D", [0.20, 0.34, 0.42, 0.35, 0.15])

    cases.append(AdversarialCaseDef(
        2, "skew55_6b_lh_widechord_mrf", "skew_55deg", "track_a", _c02,
        include_mrf=True, expected_zones=(*base_blade_zones, "mrf_fluid"),
    ))

    def _c03() -> PropellerSpec:
        s = _fast_grid(low_noise_auv_propulsor())
        s.Z = 7
        return _set_law(s, "skew_deg", [0.0, -6.0, 15.0, 37.0, 55.0])

    cases.append(AdversarialCaseDef(
        3, "skew55_7b_cst_auv", "skew_55deg", "track_a", _c03,
        include_mrf=False, expect_sub_mm_le=True, expected_zones=base_blade_zones,
    ))

    def _c04() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.Z = 3
        s.hub.hub_ratio = 0.14
        s.hub.nose_taper_ratio = 0.68
        s.hub.boss_cap_length_over_D = 0.28
        s = _set_law(s, "skew_deg", [0.0, 8.0, 24.0, 41.0, 55.0])
        return _set_law(s, "chord_over_D", [0.24, 0.38, 0.46, 0.38, 0.18])

    cases.append(AdversarialCaseDef(
        4, "skew55_3b_slender_hub_ogive", "skew_55deg", "track_a", _c04,
        include_mrf=False, expected_zones=base_blade_zones,
    ))

    # --- Group B (Cases 05-08): High Generator Rake (+0.14D Aft / -0.08D Forward) & Stern Offset ---
    def _c05() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.hub.axial_aft_over_D = 0.28
        s = _set_law(s, "rake_over_D", [0.0, 0.035, 0.075, 0.112, 0.140])
        return _set_law(s, "skew_deg", [0.0, -4.0, 15.0, 35.0, 52.0])

    cases.append(AdversarialCaseDef(
        5, "high_aft_rake_014D_skew52", "high_rake", "track_a", _c05,
        include_mrf=True, expected_zones=(*base_blade_zones, "mrf_fluid"),
    ))

    def _c06() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.hand = "left"
        s.Z = 4
        s.hub.axial_fwd_over_D = 0.28
        s = _set_law(s, "rake_over_D", [0.0, -0.020, -0.045, -0.068, -0.080])
        return _set_law(s, "skew_deg", [0.0, -10.0, 6.0, 24.0, 44.0])

    cases.append(AdversarialCaseDef(
        6, "high_fwd_rake_neg008D_4b_lh", "high_rake", "track_a", _c06,
        include_mrf=False, expected_zones=base_blade_zones,
    ))

    def _c07() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.disk_center_cfd_m = (-4.25, 0.18, -0.52)
        s = _set_law(s, "rake_over_D", [0.0, 0.030, 0.068, 0.105, 0.135])
        return _set_law(s, "skew_deg", [0.0, -5.0, 16.0, 38.0, 55.0])

    cases.append(AdversarialCaseDef(
        7, "stern_offset_rake0135D_skew55", "high_rake", "track_a", _c07,
        include_mrf=False, expected_zones=base_blade_zones,
    ))

    def _c08() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.Z = 6
        s.hub.hub_ratio = 0.31
        s.hub.nose_taper_ratio = 1.03  # flared thruster/pod style fore-to-aft ratio
        s.hub.boss_cap_length_over_D = 0.06  # truncated short cap
        return _set_law(s, "rake_over_D", [0.0, 0.028, 0.062, 0.098, 0.128])

    cases.append(AdversarialCaseDef(
        8, "flared_pod_hub_truncated_cap_rake", "high_rake", "track_a", _c08,
        include_mrf=False, expected_zones=base_blade_zones,
    ))

    # --- Group C (Cases 09-12): Thin Sub-Millimetre Leading Edges (R_LE < 1.0 mm) ---
    def _c09() -> PropellerSpec:
        s = _fast_grid(low_noise_auv_propulsor())  # D = 0.34 m
        s.foil_family.t_te_min_m = 0.00025
        return _set_law(s, "thickness_over_c", [0.145, 0.092, 0.056, 0.034, 0.022])

    cases.append(AdversarialCaseDef(
        9, "submm_le_auv_034m_cst", "sub_mm_le", "track_a", _c09,
        include_mrf=False, expect_sub_mm_le=True, expected_zones=base_blade_zones,
    ))

    def _c10() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.D_m = 0.85
        s.foil_family.t_te_min_m = 0.00035
        s.foil_family.t_te_over_c = 0.0045
        return _set_law(s, "thickness_over_c", [0.135, 0.080, 0.044, 0.025, 0.018])

    cases.append(AdversarialCaseDef(
        10, "submm_le_model_085m_naca66_thin", "sub_mm_le", "track_a", _c10,
        include_mrf=True, expect_sub_mm_le=True, expected_zones=(*base_blade_zones, "mrf_fluid"),
    ))

    def _c11() -> PropellerSpec:
        s = _fast_grid(low_noise_auv_propulsor())
        s.D_m = 1.60
        s.Z = 5
        s.foil_family.cst_thickness_weights = [0.055, 0.245, 0.225, 0.140]  # sharp low-A0 CST nose -> R_LE < 1 mm
        s.foil_family.t_te_min_m = 0.0005
        return _set_law(s, "thickness_over_c", [0.140, 0.085, 0.052, 0.032, 0.022])

    cases.append(AdversarialCaseDef(
        11, "submm_le_160m_sharp_a0_cst", "sub_mm_le", "track_a", _c11,
        include_mrf=False, expect_sub_mm_le=True, expected_zones=base_blade_zones,
    ))

    def _c12() -> PropellerSpec:
        s = _fast_grid(low_noise_auv_propulsor())
        s.D_m = 0.48
        s.hand = "left"
        s = _set_law(s, "skew_deg", [0.0, -5.0, 14.0, 35.0, 54.0])
        return _set_law(s, "thickness_over_c", [0.130, 0.082, 0.048, 0.030, 0.020])

    cases.append(AdversarialCaseDef(
        12, "submm_le_048m_lh_skew54", "sub_mm_le", "track_a", _c12,
        include_mrf=False, expect_sub_mm_le=True, expected_zones=base_blade_zones,
    ))

    # --- Group D (Cases 13-16): Steep Kappel & CLT Tip Curl ---
    def _c13() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        return _set_law(s, "tip_rake_over_D", [0.0, 0.0, 0.004, 0.022, 0.060])

    cases.append(AdversarialCaseDef(
        13, "kappel_suction_curl_pos006D", "kappel_clt_curl", "track_a", _c13,
        include_mrf=False, expected_zones=base_blade_zones,
    ))

    def _c14() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.Z = 4
        return _set_law(s, "tip_rake_over_D", [0.0, 0.0, -0.003, -0.016, -0.040])

    cases.append(AdversarialCaseDef(
        14, "clt_pressure_endplate_neg004D", "kappel_clt_curl", "track_a", _c14,
        include_mrf=True, expected_zones=(*base_blade_zones, "mrf_fluid"),
    ))

    def _c15() -> PropellerSpec:
        s = _fast_grid(low_noise_auv_propulsor())
        s = _set_law(s, "skew_deg", [0.0, -6.0, 13.0, 34.0, 55.0])
        return _set_law(s, "tip_rake_over_D", [0.0, 0.0, 0.005, 0.024, 0.050])

    cases.append(AdversarialCaseDef(
        15, "kappel_curl_005D_plus_skew55_auv", "kappel_clt_curl", "track_a", _c15,
        include_mrf=False, expect_sub_mm_le=True, expected_zones=base_blade_zones,
    ))

    def _c16() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.hand = "left"
        s = _set_law(s, "rake_over_D", [0.0, 0.025, 0.055, 0.088, 0.115])
        s = _set_law(s, "tip_rake_over_D", [0.0, 0.0, -0.004, -0.018, -0.038])
        return _set_law(s, "skew_deg", [0.0, -7.0, 12.0, 32.0, 50.0])

    cases.append(AdversarialCaseDef(
        16, "clt_neg0038D_high_rake_skew50_lh", "kappel_clt_curl", "track_a", _c16,
        include_mrf=False, expected_zones=base_blade_zones,
    ))

    # --- Group E (Cases 17-20): CPP Slewed to -26 deg Astern (Spherical Hub + Palm Flange) ---
    def _c17() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.kind = "cpp"
        s.Z = 4
        s.hub.hub_ratio = 0.28
        s = _set_law(s, "chord_over_D", [0.18, 0.25, 0.29, 0.24, 0.11])
        return _set_law(s, "skew_deg", [0.0, 3.0, 11.0, 21.0, 30.0])

    cases.append(AdversarialCaseDef(
        17, "cpp_astern_neg26_4b_spherical_hub", "cpp_astern_neg26", "cpp_hub_palm", _c17,
        cpp_delta_phi_deg=-26.0, cpp_x_spindle_m=0.02, cpp_tilt_deg=4.5,
        expected_zones=(*base_blade_zones, "palm_flange"),
    ))

    def _c18() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.kind = "cpp"
        s.Z = 5
        s.hub.hub_ratio = 0.30
        s = _set_law(s, "chord_over_D", [0.16, 0.23, 0.27, 0.22, 0.10])
        return _set_law(s, "skew_deg", [0.0, -5.0, 14.0, 35.0, 55.0])

    cases.append(AdversarialCaseDef(
        18, "cpp_astern_neg26_5b_skew55_tilted", "cpp_astern_neg26", "cpp_hub_palm", _c18,
        cpp_delta_phi_deg=-26.0, cpp_x_spindle_m=0.035, cpp_tilt_deg=7.5,
        expected_zones=(*base_blade_zones, "palm_flange"),
    ))

    def _c19() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.kind = "cpp"
        s.hand = "left"
        s.Z = 4
        s.hub.hub_ratio = 0.27
        s = _set_law(s, "tip_rake_over_D", [0.0, 0.0, 0.003, 0.015, 0.042])
        return _set_law(s, "skew_deg", [0.0, -4.0, 12.0, 29.0, 46.0])

    cases.append(AdversarialCaseDef(
        19, "cpp_astern_neg26_4b_lh_kappel", "cpp_astern_neg26", "cpp_hub_palm", _c19,
        cpp_delta_phi_deg=-26.0, cpp_x_spindle_m=-0.015, cpp_tilt_deg=5.0,
        expected_zones=(*base_blade_zones, "palm_flange"),
    ))

    cases.append(AdversarialCaseDef(
        20, "cpp_astern_neg26_hullres_geom_bridge", "cpp_astern_neg26", "cpp_hub_palm", _c17,
        cpp_delta_phi_deg=-26.0, cpp_x_spindle_m=0.02, cpp_tilt_deg=3.5,
        use_hullres_geom_for_cpp=True,
        expected_zones=(*base_blade_zones, "palm_flange"),
    ))

    # --- Group F (Cases 21-24): Tight Kort Nozzle Tip Clearance (0.5% D) ---
    def _c21() -> PropellerSpec:
        s = _fast_grid(kort_nozzle_ducted_thruster())
        s.duct.tip_gap_over_D = 0.005  # 0.5% D tight clearance
        return s

    cases.append(AdversarialCaseDef(
        21, "kort_19a_tight_05pctD_4b", "kort_05pct_D", "track_a", _c21,
        include_mrf=True, expected_zones=(*base_blade_zones, "duct", "mrf_fluid"),
    ))

    def _c22() -> PropellerSpec:
        s = _fast_grid(kort_nozzle_ducted_thruster())
        s.duct.profile = "accelerating_37"
        s.duct.tip_gap_over_D = 0.005
        s.duct.chord_angle_deg = 8.5
        s.hand = "left"
        return _set_law(s, "skew_deg", [0.0, 3.0, 12.0, 25.0, 38.0])

    cases.append(AdversarialCaseDef(
        22, "kort_37_tight_05pctD_lh_skew38", "kort_05pct_D", "track_a", _c22,
        include_mrf=False, expected_zones=(*base_blade_zones, "duct"),
    ))

    def _c23() -> PropellerSpec:
        s = _fast_grid(kort_nozzle_ducted_thruster())
        s.Z = 5
        s.duct.tip_gap_over_D = 0.005
        s.duct.length_over_D = 0.62
        s = _set_law(s, "skew_deg", [0.0, -5.0, 14.0, 35.0, 55.0])
        return _set_law(s, "rake_over_D", [0.0, 0.015, 0.035, 0.055, 0.075])

    cases.append(AdversarialCaseDef(
        23, "kort_19a_tight_05pctD_skew55_rake", "kort_05pct_D", "track_a", _c23,
        include_mrf=False, expected_zones=(*base_blade_zones, "duct"),
    ))

    def _c24() -> PropellerSpec:
        s = _fast_grid(kort_nozzle_ducted_thruster())
        s.D_m = 0.72
        s.foil_family.t_te_min_m = 0.0004
        s.duct.tip_gap_over_D = 0.005
        return _set_law(s, "thickness_over_c", [0.145, 0.088, 0.050, 0.030, 0.020])

    cases.append(AdversarialCaseDef(
        24, "kort_19a_tight_05pctD_submm_le", "kort_05pct_D", "track_a", _c24,
        include_mrf=True, expect_sub_mm_le=True, expected_zones=(*base_blade_zones, "duct", "mrf_fluid"),
    ))

    # --- Group G (Cases 25-27): PBCF Boss-Cap Fins Across Hub / Boss Combinations ---
    def _c25() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.Z = 4
        s.hub.hub_ratio = 0.21
        s.hub.boss_cap_length_over_D = 0.22
        return s

    cases.append(AdversarialCaseDef(
        25, "pbcf_4b_conical_hub_boss", "pbcf_fins", "esd_nozzle", _c25,
        esd_spec=ESDSpec(pbcf_enabled=True, pbcf_fin_radius_over_R=0.31, pss_enabled=False),
        expected_zones=(*base_blade_zones, "pbcf"),
    ))

    def _c26() -> PropellerSpec:
        s = _fast_grid(high_skew_5blade_merchant())
        s.Z = 5
        s.hub.hub_ratio = 0.24
        s.hub.boss_cap_length_over_D = 0.26
        return _set_law(s, "skew_deg", [0.0, -8.0, 14.0, 36.0, 55.0])

    cases.append(AdversarialCaseDef(
        26, "pbcf_plus_pss4_5b_skew55", "pbcf_fins", "esd_nozzle", _c26,
        esd_spec=ESDSpec(
            pbcf_enabled=True, pbcf_fin_radius_over_R=0.34,
            pss_enabled=True, pss_n_blades=4, pss_axial_offset_over_D=0.30,
        ),
        expected_zones=(*base_blade_zones, "pbcf", "stator"),
    ))

    def _c27() -> PropellerSpec:
        s = _fast_grid(kort_nozzle_ducted_thruster())
        s.Z = 5
        s.hub.hub_ratio = 0.23
        s.duct.tip_gap_over_D = 0.005
        return s

    cases.append(AdversarialCaseDef(
        27, "pbcf_kort19a_05pctD_5b", "pbcf_fins", "esd_nozzle", _c27,
        esd_spec=ESDSpec(pbcf_enabled=True, pbcf_fin_radius_over_R=0.32, pss_enabled=False),
        nozzle_spec=NozzleSpec(enabled=True, profile="19A", length_over_D=0.50, tip_gap_over_D=0.005),
        expected_zones=(*base_blade_zones, "pbcf", "duct"),
    ))

    # --- Group H (Cases 28-30): Multi-Vane Pump-Jet Stators Across Hub/Boss Combos + Full 12-Zone Assembly ---
    def _c28() -> PropellerSpec:
        s = _fast_grid(rotor_stator_pumpjet())  # 7-blade rotor + 9-vane post-swirl stator
        s.duct.tip_gap_over_D = 0.005
        return s

    cases.append(AdversarialCaseDef(
        28, "pumpjet_7b_9vane_post_05pctD_trackA", "pumpjet_stator", "track_a", _c28,
        include_mrf=True, expected_zones=(*base_blade_zones, "duct", "stator", "mrf_fluid"),
    ))

    def _c29() -> PropellerSpec:
        s = _fast_grid(rotor_stator_pumpjet())
        s.Z = 5
        s.hand = "left"
        s.hub.hub_ratio = 0.32
        s.hub.boss_cap_length_over_D = 0.36  # extended naval fairwater cone
        s.duct.tip_gap_over_D = 0.005
        s.stator.enabled = True
        s.stator.position = "pre_swirl"
        s.stator.n_vanes = 11
        return _set_law(s, "skew_deg", [0.0, -4.0, 12.0, 28.0, 45.0])

    cases.append(AdversarialCaseDef(
        29, "pumpjet_5b_11vane_preswirl_lh_fairwater", "pumpjet_stator", "track_a", _c29,
        include_mrf=False, expected_zones=(*base_blade_zones, "duct", "stator"),
    ))

    def _c30() -> PropellerSpec:
        # Full-featured CPP Ducted Pump-Jet + 13-Vane Stator + MRF Fluid activating ALL 12 semantic CFD zones!
        s = _fast_grid(rotor_stator_pumpjet())
        s.kind = "cpp"
        s.Z = 5
        s.hub.hub_ratio = 0.28
        s.duct.enabled = True
        s.duct.tip_gap_over_D = 0.005
        s.stator.enabled = True
        s.stator.n_vanes = 13
        s.include_mrf_domain = True
        return _set_law(s, "skew_deg", [0.0, -4.0, 11.0, 26.0, 42.0])

    cases.append(AdversarialCaseDef(
        30, "full_12zone_cpp_ducted_pumpjet_13vane_mrf", "pumpjet_stator", "track_a", _c30,
        include_mrf=True, expected_zones=REQUIRED_12_CFD_SEMANTIC_ZONES,
    ))

    assert len(cases) == 30
    return cases


ADVERSARIAL_30_CASES: List[AdversarialCaseDef] = _build_30_adversarial_cases()


def _execute_case_assembly(case: AdversarialCaseDef) -> Tuple[PropellerSpec, Any]:
    """Run the production CSG assembly builder specified by `case`."""
    spec = case.build_spec()
    if case.builder_mode == "cpp_hub_palm":
        target: Any = spec
        if case.use_hullres_geom_for_cpp:
            target = BladeGeometry.from_dict(to_hullres_dict(spec))
        asm = build_cpp_hub_palm_manifold(
            target,
            delta_phi_deg=case.cpp_delta_phi_deg,
            x_spindle_m=case.cpp_x_spindle_m,
            tilt_deg=case.cpp_tilt_deg,
            n_u=spec.foil_family.n_chord,
            n_v=spec.foil_family.n_radial,
        )
        return spec, asm
    if case.builder_mode == "esd_nozzle":
        asm = build_esd_and_nozzle_manifolds(
            spec,
            nozzle_spec=case.nozzle_spec,
            esd_spec=case.esd_spec,
            include_base_rotor=True,
        )
        return spec, asm
    asm = build_fast_cfd_TrackA_assembly(
        spec,
        include_mrf_fluid=case.include_mrf,
        compute_scalars=False,
    )
    return spec, asm


def _strict_mesh_integrity_metrics(
    mf: m3d.Manifold,
    vertices: np.ndarray,
    triangles: np.ndarray,
) -> Dict[str, Any]:
    """Compute exhaustive kernel + combinatorial half-edge + self-intersection + collapsed-triangle metrics."""
    wt = audit_manifold_watertightness(mf, vertices, triangles)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64)

    finite_verts = bool(len(verts) > 0 and np.all(np.isfinite(verts)))
    dup_idx_tris = int(
        np.sum((tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 2] == tris[:, 0]))
    ) if len(tris) > 0 else 0

    if len(tris) > 0:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas2 = np.linalg.norm(cross, axis=-1)
        zero_area_tris = int(np.sum(areas2 <= 1.0e-18))
        div_vol_m3 = float(np.sum(np.einsum("ij,ij->i", v0, cross)) / 6.0)
    else:
        zero_area_tris = 0
        div_vol_m3 = 0.0

    # Self-intersection check: for any non-self-intersecting closed oriented 2-manifold, the raw divergence volume
    # equals Manifold3D's exact boolean winding-number volume (`mf + Manifold()`) to machine precision.
    mf_resolved = mf + m3d.Manifold()
    resolved_vol_m3 = float(mf_resolved.volume()) if mf_resolved.status() == m3d.Error.NoError else float("nan")
    rel_self_int_vol_diff = abs(resolved_vol_m3 - div_vol_m3) / max(abs(div_vol_m3), 1.0e-12)

    return {
        **wt,
        "finite_vertices": finite_verts,
        "duplicate_index_triangles": dup_idx_tris,
        "zero_area_collapsed_triangles": zero_area_tris,
        "divergence_volume_m3": div_vol_m3,
        "resolved_winding_volume_m3": resolved_vol_m3,
        "rel_self_intersection_vol_diff": rel_self_int_vol_diff,
    }


def _compute_periodic_surface_correspondence(
    verts_m: np.ndarray,
    tris: np.ndarray,
    tri_codes: np.ndarray,
    Z: int,
    disk_center: Tuple[float, float, float],
) -> Dict[str, Any]:
    """Verify `periodic_theta_plus == R_x(+2*pi/Z) * periodic_theta_minus` on both vertices and triangle centroids."""
    code_m = PATCH_INDEX_MAP["periodic_theta_minus"]
    code_p = PATCH_INDEX_MAP["periodic_theta_plus"]
    tris_m = tris[tri_codes == code_m]
    tris_p = tris[tri_codes == code_p]
    if len(tris_m) == 0 or len(tris_p) == 0:
        return {
            "n_tris_minus": int(len(tris_m)),
            "n_tris_plus": int(len(tris_p)),
            "vertex_hausdorff_m": float("inf"),
            "centroid_hausdorff_m": float("inf"),
            "area_diff_m2": float("inf"),
        }

    dth = 2.0 * math.pi / float(Z)
    ca, sa = math.cos(dth), math.sin(dth)
    cx, cy, cz = (float(x) for x in disk_center)

    def _rot_x(pts: np.ndarray) -> np.ndarray:
        dy = pts[:, 1] - cy
        dz = pts[:, 2] - cz
        return np.column_stack([pts[:, 0], cy + ca * dy - sa * dz, cz + sa * dy + ca * dz])

    vm = verts_m[np.unique(tris_m)]
    vp = verts_m[np.unique(tris_p)]
    vm_rot = _rot_x(vm)
    dv_f, _ = cKDTree(vp).query(vm_rot, k=1)
    dv_b, _ = cKDTree(vm_rot).query(vp, k=1)
    v_haus = float(max(np.max(dv_f), np.max(dv_b)))

    cm = np.mean(verts_m[tris_m], axis=1)
    cp = np.mean(verts_m[tris_p], axis=1)
    cm_rot = _rot_x(cm)
    dc_f, _ = cKDTree(cp).query(cm_rot, k=1)
    dc_b, _ = cKDTree(cm_rot).query(cp, k=1)
    c_haus = float(max(np.max(dc_f), np.max(dc_b)))

    am = 0.5 * float(np.sum(np.linalg.norm(
        np.cross(verts_m[tris_m[:, 1]] - verts_m[tris_m[:, 0]], verts_m[tris_m[:, 2]] - verts_m[tris_m[:, 0]]),
        axis=-1,
    )))
    ap = 0.5 * float(np.sum(np.linalg.norm(
        np.cross(verts_m[tris_p[:, 1]] - verts_m[tris_p[:, 0]], verts_m[tris_p[:, 2]] - verts_m[tris_p[:, 0]]),
        axis=-1,
    )))
    return {
        "n_tris_minus": int(len(tris_m)),
        "n_tris_plus": int(len(tris_p)),
        "vertex_hausdorff_m": v_haus,
        "centroid_hausdorff_m": c_haus,
        "area_diff_m2": abs(ap - am),
    }


# ============================================================================
# 1. Dynamic Path & Symbol Resolution Audit
# ============================================================================


def test_dynamic_path_resolution_across_topology_and_periodic_cfd_modules() -> None:
    """Verify all 7 target topology, CPP kinematics, STL export, and 1/Z Fluent periodic modules resolve cleanly."""
    repo_root = Path(__file__).resolve().parents[2]
    expected_module_paths = {
        mod_semantic_ids: repo_root / "propforge" / "topology" / "semantic_ids.py",
        mod_track_fast_cfd: repo_root / "propforge" / "topology" / "track_fast_cfd.py",
        mod_esd_pbcf: repo_root / "propforge" / "topology" / "esd_pbcf.py",
        mod_cpp_kinematics: repo_root / "propforge" / "cpp" / "kinematics.py",
        mod_mesh_io: repo_root / "propforge" / "gates_and_physics" / "mesh_io.py",
        mod_periodic_domain: repo_root / "propforge" / "cfd" / "periodic_domain.py",
        mod_cfd_openwater: repo_root / "hullres" / "blade" / "cfd_openwater.py",
    }
    for mod_obj, expected_path in expected_module_paths.items():
        actual_path = Path(inspect.getfile(mod_obj)).resolve()
        assert actual_path == expected_path.resolve(), (
            f"Module {mod_obj.__name__} resolved to {actual_path}, expected {expected_path.resolve()}"
        )

    for fn in (
        SemanticIDRegistry,
        build_analytical_blade_manifold,
        build_revolved_profile_manifold,
        audit_manifold_watertightness,
        build_fast_cfd_TrackA_assembly,
        build_esd_and_nozzle_manifolds,
        synthesize_pbcf_fin_grids,
        build_cpp_hub_palm_manifold,
        evaluate_cpp_articulated_blade_and_jacobians,
        export_named_multisolid_stl,
        parse_multisolid_stl_zones,
        build_periodic_1_over_Z_cfd_domain,
        export_fluent_periodic_mrf_deck,
        export_fluent_periodic_deck_for_geometry,
        build_openwater_domain_cad,
    ):
        assert callable(fn)


# ============================================================================
# 2 & 3. 30-Case Adversarial Fuzz Sweep: 2-Manifold Watertightness & Semantic STL Zones
# ============================================================================


@pytest.fixture(scope="module")
def evaluated_30_adversarial_assemblies() -> List[Dict[str, Any]]:
    """Build and audit all 30 deterministic adversarial geometry cases once for the module."""
    records: List[Dict[str, Any]] = []
    for case in ADVERSARIAL_30_CASES:
        spec, asm = _execute_case_assembly(case)
        metrics = _strict_mesh_integrity_metrics(asm.manifold, asm.vertices_m, asm.triangles)
        min_le_mm = _min_radial_le_radius_mm(spec)
        records.append({
            "case": case,
            "spec": spec,
            "assembly": asm,
            "metrics": metrics,
            "min_r_le_mm": min_le_mm,
        })
    return records


def test_semantic_patch_registry_has_all_12_required_cfd_labels() -> None:
    """Assert `SEMANTIC_PATCH_NAMES`, `PATCH_INDEX_MAP`, and `PATCH_COLORS_RGB` define all 12 required CFD patches."""
    missing_names = [z for z in REQUIRED_12_CFD_SEMANTIC_ZONES if z not in SEMANTIC_PATCH_NAMES]
    missing_idx = [z for z in REQUIRED_12_CFD_SEMANTIC_ZONES if z not in PATCH_INDEX_MAP]
    missing_colors = [z for z in REQUIRED_12_CFD_SEMANTIC_ZONES if z not in PATCH_COLORS_RGB]

    assert not missing_names and not missing_idx and not missing_colors, (
        f"Semantic CFD Patch Registry gap in propforge/topology/semantic_ids.py: "
        f"missing_from_SEMANTIC_PATCH_NAMES={missing_names}, "
        f"missing_from_PATCH_INDEX_MAP={missing_idx}, "
        f"missing_from_PATCH_COLORS_RGB={missing_colors}; "
        f"current SEMANTIC_PATCH_NAMES={SEMANTIC_PATCH_NAMES}"
    )


def test_30_case_adversarial_2manifold_watertightness_and_zero_degeneracy(
    evaluated_30_adversarial_assemblies: List[Dict[str, Any]],
) -> None:
    """Assert 100% 2-manifold watertightness, positive volume, zero self-intersections & zero collapsed triangles across all 30 cases."""
    assert len(evaluated_30_adversarial_assemblies) == 30
    failures: List[str] = []

    for rec in evaluated_30_adversarial_assemblies:
        case: AdversarialCaseDef = rec["case"]
        asm = rec["assembly"]
        m = rec["metrics"]
        min_le_mm = float(rec["min_r_le_mm"])

        if case.expect_sub_mm_le and not (min_le_mm < 1.0):
            failures.append(f"Case {case.case_id:02d} ({case.slug}): expected sub-mm LE, got min R_LE={min_le_mm:.4f} mm")

        if asm.manifold.status() != m3d.Error.NoError:
            failures.append(f"Case {case.case_id:02d} ({case.slug}): manifold.status()={asm.manifold.status()}")
        if not m["finite_vertices"]:
            failures.append(f"Case {case.case_id:02d} ({case.slug}): non-finite NaN/Inf vertices")
        if m["open_boundary_edges"] != 0:
            failures.append(f"Case {case.case_id:02d} ({case.slug}): open_boundary_edges={m['open_boundary_edges']}")
        if m["non_manifold_edges"] != 0:
            failures.append(f"Case {case.case_id:02d} ({case.slug}): non_manifold_edges={m['non_manifold_edges']}")
        if m["misoriented_edges"] != 0:
            failures.append(f"Case {case.case_id:02d} ({case.slug}): misoriented_edges={m['misoriented_edges']}")
        if m["duplicate_index_triangles"] != 0 or m["degenerate_triangles"] != 0 or m["zero_area_collapsed_triangles"] != 0:
            failures.append(
                f"Case {case.case_id:02d} ({case.slug}): collapsed/degenerate triangles detected "
                f"(dup_idx={m['duplicate_index_triangles']}, min_edge_degen={m['degenerate_triangles']}, "
                f"zero_area_collapsed={m['zero_area_collapsed_triangles']})"
            )
        if not (m["volume_m3"] > 0.0 and m["divergence_volume_m3"] > 0.0):
            failures.append(
                f"Case {case.case_id:02d} ({case.slug}): non-positive enclosed volume "
                f"(mf_vol={m['volume_m3']:.6e}, div_vol={m['divergence_volume_m3']:.6e})"
            )
        if m["rel_self_intersection_vol_diff"] > 1.0e-7:
            failures.append(
                f"Case {case.case_id:02d} ({case.slug}): self-intersection volume mismatch "
                f"rel_diff={m['rel_self_intersection_vol_diff']:.3e}"
            )

    assert not failures, "30-Case 2-Manifold / Degeneracy / Self-Intersection Audit Failures:\n  - " + "\n  - ".join(failures)


def test_30_case_adversarial_multisolid_stl_semantic_cfd_zones(
    evaluated_30_adversarial_assemblies: List[Dict[str, Any]],
    tmp_path: Path,
) -> None:
    """Export all 30 adversarial cases to multi-solid ASCII `.stl` inside `tmp_path` and verify all semantic CFD zone labels."""
    stl_dir = tmp_path / "adversarial_30_multisolid_stls"
    stl_dir.mkdir(parents=True, exist_ok=True)

    zone_failures: List[str] = []
    union_observed_zones: Set[str] = set()

    for rec in evaluated_30_adversarial_assemblies:
        case: AdversarialCaseDef = rec["case"]
        asm = rec["assembly"]
        stl_path = stl_dir / f"case_{case.case_id:02d}_{case.slug}.stl"

        export_info = export_named_multisolid_stl(asm, stl_path)
        assert stl_path.is_file() and stl_path.stat().st_size > 1024
        parsed_zones = parse_multisolid_stl_zones(stl_path)

        total_parsed_facets = sum(parsed_zones.values())
        assert total_parsed_facets == int(len(asm.triangles)) == int(export_info["n_triangles"]), (
            f"Case {case.case_id:02d} ({case.slug}): exported STL facet count {total_parsed_facets} "
            f"!= mesh triangle count {len(asm.triangles)}"
        )

        active_zones = {k for k, cnt in parsed_zones.items() if cnt > 0}
        union_observed_zones |= active_zones

        missing_for_case = [z for z in case.expected_zones if z not in active_zones]
        if missing_for_case:
            zone_failures.append(
                f"Case {case.case_id:02d} ({case.slug}) [mode={case.builder_mode}]: "
                f"missing semantic STL zones {missing_for_case} (present={sorted(active_zones)})"
            )

    missing_globally = [z for z in REQUIRED_12_CFD_SEMANTIC_ZONES if z not in union_observed_zones]
    if missing_globally:
        zone_failures.insert(
            0,
            f"GLOBAL 30-CASE UNION MISSING REQUIRED SEMANTIC ZONES: {missing_globally} "
            f"(observed across all 30 STLs: {sorted(union_observed_zones)})",
        )

    assert not zone_failures, "Semantic Multi-Solid STL CFD Zone Audit Failures:\n  - " + "\n  - ".join(zone_failures)


# ============================================================================
# 4. Single-Passage (1/Z Wheel) Rotational-Periodic Ansys Fluent 2026 R1 Audit
# ============================================================================


def test_periodic_1_over_z_rotational_correspondence_and_55deg_skew_unclipped(tmp_path: Path) -> None:
    """Verify `< 1e-6 m` `R_x(2*pi/Z)` correspondence, positive clearance, and zero wet-blade clipping on `55 deg` skewed & `0.5% D` ducted rotors."""
    cfg = PeriodicCFDConfig(n_axial_wedge=41, n_radial_wedge=29, n_theta_sub_sector=14)

    # Test matrix: (slug, spec_builder)
    test_specs: List[Tuple[str, PropellerSpec]] = []

    # 1. 55-deg skew 5-blade right-hand open merchant
    s1 = _fast_grid(high_skew_5blade_merchant(), 49, 31)
    s1 = _set_law(s1, "skew_deg", [0.0, -8.0, 14.0, 36.0, 55.0])
    test_specs.append(("skew55_5b_rh", s1))

    # 2. 55-deg skew 7-blade left-hand wide-chord + stern disk_center offset
    s2 = _fast_grid(high_skew_5blade_merchant(), 49, 31)
    s2.Z = 7
    s2.hand = "left"
    s2.disk_center_cfd_m = (-3.40, 0.10, -0.42)
    s2 = _set_law(s2, "skew_deg", [0.0, -6.0, 16.0, 37.0, 55.0])
    s2 = _set_law(s2, "chord_over_D", [0.19, 0.32, 0.39, 0.33, 0.16])
    test_specs.append(("skew55_7b_lh_widechord_offset", s2))

    # 3. 55-deg skew + tight 0.5% D Kort 19A nozzle
    s3 = _fast_grid(kort_nozzle_ducted_thruster(), 49, 31)
    s3.duct.tip_gap_over_D = 0.005
    s3 = _set_law(s3, "skew_deg", [0.0, -5.0, 14.0, 35.0, 55.0])
    test_specs.append(("skew55_4b_kort_05pctD", s3))

    failures: List[str] = []
    for slug, spec in test_specs:
        stl_out = tmp_path / f"periodic_{slug}.stl"
        dom = build_periodic_1_over_Z_cfd_domain(spec, cfg, out_stl_path=stl_out)
        wt = dom.watertight_report

        if dom.manifold.status() != m3d.Error.NoError or not wt["is_watertight_2manifold"]:
            failures.append(f"{slug}: periodic manifold not watertight ({wt})")
        if wt["open_boundary_edges"] != 0 or wt["non_manifold_edges"] != 0 or wt["volume_m3"] <= 0.0:
            failures.append(f"{slug}: bad topology open={wt['open_boundary_edges']} nonman={wt['non_manifold_edges']} vol={wt['volume_m3']}")

        corr = _compute_periodic_surface_correspondence(
            dom.vertices_m, dom.triangles, dom.triangle_patch_codes, spec.Z, spec.disk_center_cfd_m
        )
        if corr["n_tris_minus"] == 0 or corr["n_tris_minus"] != corr["n_tris_plus"]:
            failures.append(f"{slug}: mismatched periodic facet counts {corr}")
        if corr["vertex_hausdorff_m"] >= 1.0e-6 or corr["centroid_hausdorff_m"] >= 1.0e-6:
            failures.append(
                f"{slug}: periodic R_x(2*pi/Z) correspondence exceeded 1e-6 m "
                f"(v_err={corr['vertex_hausdorff_m']:.3e} m, c_err={corr['centroid_hausdorff_m']:.3e} m)"
            )

        if dom.blade_crosses_periodic_boundary or dom.min_blade_periodic_angular_clearance_deg <= 0.0:
            failures.append(
                f"{slug}: blade crossed periodic wall (clearance={dom.min_blade_periodic_angular_clearance_deg:.3f} deg)"
            )

        # Direct 3D boolean clipping audit on wet Blade 0 (`xi_min = 0.02`, strictly outside hub) against interior guard wedge
        reg_chk = SemanticIDRegistry()
        eval_tc, th_b0 = _build_helical_center_angle_evaluator(spec)
        mf_wet_loc, _ = build_analytical_blade_manifold(
            spec, reg_chk, theta_clock=th_b0, xi_min=0.02, apply_disk_center=False
        )
        dc = spec.disk_center_cfd_m
        mf_wet = mf_wet_loc.translate([float(dc[0]), float(dc[1]), float(dc[2])])
        guard_cfg = PeriodicCFDConfig(
            upstream_over_D=0.95 * cfg.upstream_over_D,
            downstream_over_D=0.95 * cfg.downstream_over_D,
            outer_radius_over_D=0.85 * cfg.outer_radius_over_D,
            n_axial_wedge=29,
            n_radial_wedge=19,
            n_theta_sub_sector=9,
        )
        mf_guard = _build_interior_guard_wedge(spec, guard_cfg, reg_chk, eval_tc, width_fraction=0.86)
        clipped_vol = float((mf_wet - mf_guard).volume())
        if clipped_vol > 1.0e-11:
            failures.append(
                f"{slug}: wet 55-deg skewed blade silently clipped by interior guard wedge (clipped_vol={clipped_vol:.4e} m^3)"
            )

    assert not failures, "1/Z Periodic 55-deg Skew & Correspondence Failures:\n  - " + "\n  - ".join(failures)


def test_periodic_1_over_z_pbcf_fins_present_and_unclipped(tmp_path: Path) -> None:
    """Verify PBCF fins are carved cleanly inside the `1/Z` periodic Ansys Fluent passage without clipping or periodic mismatch."""
    spec_55 = _fast_grid(high_skew_5blade_merchant(), 49, 31)
    spec_55 = _set_law(spec_55, "skew_deg", [0.0, -8.0, 14.0, 36.0, 55.0])
    geom = BladeGeometry.from_dict(to_hullres_dict(spec_55))
    cond = OperatingCondition(name="Design", ship_speed_ms=9.2, shaft_rpm=112.0, thrust_req_N=640_000.0)
    esd_spec = ESDSpec(pbcf_enabled=True, pbcf_fin_radius_over_R=0.32, pss_enabled=False)
    geom.metadata = dict(geom.metadata or {})
    geom.metadata["esd"] = esd_spec.as_dict()

    deck_dir = tmp_path / "periodic_pbcf_55deg"
    sig = inspect.signature(export_fluent_periodic_deck_for_geometry)
    kwargs: Dict[str, Any] = {}
    if "esd_spec" in sig.parameters:
        kwargs["esd_spec"] = esd_spec

    manifest = export_fluent_periodic_deck_for_geometry(
        geom,
        cond,
        deck_dir,
        OpenWaterCFDConfig(mode="periodic"),
        **kwargs,
    )
    stl_zones = parse_multisolid_stl_zones(manifest["stl_path"])

    assert manifest["watertight_report"]["is_watertight_2manifold"] is True
    assert manifest["watertight_report"]["open_boundary_edges"] == 0
    assert manifest["watertight_report"]["non_manifold_edges"] == 0
    assert manifest["periodic_rotational_correspondence_max_err_m"] < 1.0e-6
    assert manifest["blade_crosses_periodic_boundary"] is False
    assert manifest["min_blade_periodic_angular_clearance_deg"] > 0.0
    assert stl_zones.get("pbcf", 0) > 0, (
        f"PBCF active (ESDSpec.pbcf_enabled=True on 55-deg skewed 5-blade rotor), but 'pbcf' zone is completely "
        f"missing from 1/Z periodic_domain.stl! Present STL zones: {stl_zones}"
    )
    py_src = Path(manifest["pyfluent_script"]).read_text(encoding="utf-8")
    assert "'pbcf'" in py_src or '"pbcf"' in py_src, (
        "PBCF active in 1/Z periodic deck, but 'pbcf' is missing from ROTOR_WALL_LABELS / PRISM_LABELS in fluent_watertight_meshing.py"
    )


def test_periodic_1_over_z_cpp_astern_neg26_unclipped_and_articulated(tmp_path: Path) -> None:
    """Verify `-26 deg` astern-slewed `55 deg`-skewed CPP rotor is articulated & unclipped inside the `1/Z` periodic passage."""
    spec_cpp = _fast_grid(high_skew_5blade_merchant(), 49, 31)
    spec_cpp.kind = "cpp"
    spec_cpp.Z = 4
    spec_cpp.hub.hub_ratio = 0.28
    spec_cpp = _set_law(spec_cpp, "chord_over_D", [0.18, 0.24, 0.28, 0.23, 0.11])
    spec_cpp = _set_law(spec_cpp, "skew_deg", [0.0, -5.0, 14.0, 35.0, 55.0])

    # Convert to BladeGeometry with spindle slewed to -26.0 deg astern and run cfd_openwater periodic generator
    geom_cpp = BladeGeometry.from_dict(to_hullres_dict(spec_cpp))
    geom_cpp.kind = "cpp"
    geom_cpp.spindle = SpindleAxisSpec(
        x_spindle_m=0.02,
        tilt_deg=4.0,
        palm_diameter_over_D=0.17,
        pitch_offset_deg=-26.0,
    )
    cond = OperatingCondition(
        name="Astern_Slew",
        ship_speed_ms=4.0,
        shaft_rpm=105.0,
        thrust_req_N=250_000.0,
        pitch_offset_deg=-26.0,
    )

    deck_dir = tmp_path / "periodic_cpp_neg26_skew55"
    manifest = export_fluent_periodic_deck_for_geometry(
        geom_cpp, cond, deck_dir, OpenWaterCFDConfig(mode="periodic")
    )

    # 1. Check how the true -26 deg articulated blade sits against the generated periodic passage
    ev_astern = evaluate_cpp_articulated_blade_and_jacobians(
        spec_cpp, delta_phi_deg=-26.0, x_spindle_m=0.02, tilt_deg=4.0, blade_idx=0, n_u=49, n_v=31
    )
    pts_true_astern = np.asarray(ev_astern["S"], dtype=np.float64).reshape(-1, 3)
    r_true = np.hypot(pts_true_astern[:, 1], pts_true_astern[:, 2])
    pts_true_tip = pts_true_astern[r_true >= 0.92 * spec_cpp.R_m]

    # Parse actual blade_tip / blade_suction vertices written into periodic_domain.stl
    stl_txt = Path(manifest["stl_path"]).read_text(encoding="utf-8")
    blade_verts_in_stl: List[Tuple[float, float, float]] = []
    in_blade_block = False
    for ln in stl_txt.splitlines():
        s = ln.strip()
        if s.startswith("solid "):
            zname = s[6:].strip()
            in_blade_block = zname.startswith("blade_")
        elif s.startswith("endsolid"):
            in_blade_block = False
        elif in_blade_block and s.startswith("vertex "):
            parts = s.split()
            blade_verts_in_stl.append((float(parts[1]), float(parts[2]), float(parts[3])))

    assert len(blade_verts_in_stl) > 0, "No blade_* vertices found in periodic_domain.stl"
    stl_blade_arr = np.asarray(blade_verts_in_stl, dtype=np.float64)
    d_astern_to_stl, _ = cKDTree(stl_blade_arr).query(pts_true_tip, k=1)
    max_articulation_deviation_m = float(np.max(d_astern_to_stl))

    assert manifest["watertight_report"]["is_watertight_2manifold"] is True
    assert manifest["periodic_rotational_correspondence_max_err_m"] < 1.0e-6
    assert manifest["blade_crosses_periodic_boundary"] is False and manifest["min_blade_periodic_angular_clearance_deg"] > 0.0, (
        f"CPP -26 deg astern periodic clearance failed: "
        f"clearance={manifest['min_blade_periodic_angular_clearance_deg']} deg, "
        f"crosses={manifest['blade_crosses_periodic_boundary']}"
    )
    assert max_articulation_deviation_m < 0.02 * spec_cpp.D_m, (
        f"CPP spindle.pitch_offset_deg=-26.0 deg was NOT articulated in 1/Z periodic_domain.stl! "
        f"Max tip deviation between true -26 deg articulated blade and STL blade surface = "
        f"{max_articulation_deviation_m:.4f} m (D={spec_cpp.D_m:.2f} m)"
    )


def test_periodic_pyfluent_2026r1_and_fluent_jou_mrf_scripts_zero_openfoam(tmp_path: Path) -> None:
    """Validate PyFluent 2026 R1 `.py` (`ast.parse` + periodic workflow) and Fluent `.jou` MRF script (zero OpenFOAM artifacts)."""
    spec = _fast_grid(high_skew_5blade_merchant(), 45, 29)
    spec = _set_law(spec, "skew_deg", [0.0, -8.0, 14.0, 36.0, 55.0])
    deck_dir = tmp_path / "fluent_deck_audit"
    cfg = PeriodicCFDConfig(n_axial_wedge=37, n_radial_wedge=25, n_theta_sub_sector=12)

    manifest = export_fluent_periodic_mrf_deck(spec, deck_dir, cfg, export_step=True)

    py_path = Path(manifest["pyfluent_script"])
    jou_path = Path(manifest["fluent_journal"])
    stl_path = Path(manifest["stl_path"])
    step_path = Path(manifest["step_path"])
    for p in (py_path, jou_path, stl_path, step_path):
        assert p.is_file() and p.stat().st_size > 256, f"Missing or empty Fluent deck artifact: {p}"

    # 1. Zero OpenFOAM artifacts across all generated deck files and scripts
    for fpath in sorted(deck_dir.rglob("*")):
        if not fpath.is_file():
            continue
        fname_l = fpath.name.lower()
        for pat in FORBIDDEN_OPENFOAM_PATTERNS:
            assert pat not in fname_l, f"OpenFOAM filename artifact '{pat}' found in {fpath}"
        if fpath.suffix.lower() in (".py", ".jou", ".json"):
            content_l = fpath.read_text(encoding="utf-8").lower()
            for pat in FORBIDDEN_OPENFOAM_PATTERNS:
                assert pat not in content_l, f"OpenFOAM content artifact '{pat}' found inside {fpath.name}"

    # 2. PyFluent 2026 R1 Watertight Geometry Periodic Meshing + MRF Solver script validation
    py_src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(py_src, filename=str(py_path))
    assert isinstance(tree, ast.Module)
    expected_angle = 360.0 / float(spec.Z)
    assert "ansys.fluent.core" in py_src
    assert "Watertight Geometry" in py_src
    assert "Set Up Periodic Boundaries" in py_src
    assert '"PeriodicityType": "Rotational"' in py_src
    assert "periodic_theta_minus" in py_src and "periodic_theta_plus" in py_src
    assert f"{expected_angle:.8f}" in py_src
    assert "poly-hexcore" in py_src
    assert "frame_motion = True" in py_src
    assert "mrf_omega" in py_src

    # 3. Companion Ansys Fluent `.jou` MRF journal validation (must configure rotational periodicity AND MRF omega!)
    jou_src = jou_path.read_text(encoding="utf-8")
    assert "rotational-periodic-angle" in jou_src
    assert f"{expected_angle:.8f}" in jou_src
    assert "make-periodic periodic_theta_minus periodic_theta_plus" in jou_src

    omega_expected = 2.0 * math.pi * spec.operating_point.n_rps
    has_mrf_in_jou = bool(
        re.search(r"(frame-motion|mrf|cell-zone-conditions|fluid)", jou_src, flags=re.IGNORECASE)
        and (f"{omega_expected:.4f}" in jou_src or f"{omega_expected:.6f}" in jou_src or f"{omega_expected:.8f}" in jou_src)
    )
    assert has_mrf_in_jou, (
        f"Fluent journal '{jou_path.name}' declares itself an MRF journal but omits MRF rotating-frame "
        f"cell-zone commands and angular speed omega={omega_expected:.6f} rad/s!\nJournal contents:\n{jou_src}"
    )
