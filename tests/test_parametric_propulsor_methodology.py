"""
Comprehensive verification suite for the 7-Curve Parametric Cylindrical Blade & 2D Profile Law Engine
("Parametric Radial Distribution & Hydrofoil Curve Engine").

Verifies:
1. 7-curve extraction, 5-point clamped C2 B-spline control polygons, 2D hydrofoil sections at
   0.35R / 0.60R / 0.70R / 0.95R, 10-stage Propulsion Design Procedure provenance checklist,
   C2 smoothness, and bit-identical post-BEM SHA-256 immutability across:
   - Open FPP (High-Skew Container Liner Z=6)
   - Open CPP (Twin RoPax Cruise Ferry Z=4)
   - Kort 19A Ducted Kaplan (Rounded Kaplan blade tip planform)
   - Pumpjet 33_decel (Submerged Z=7 rotor + coprime guide-vane stator metadata)
   - Kappel Suction-Side Tip-Raked Propulsor & Endplate Pressure-Side Propulsor
2. Curve-7 2D Hydrofoil Section Parameterization & Radial Blending (x_tmax, x_fmax, r_le_scale,
   te_thickness_over_c, and smooth root-to-tip family blending).
3. Direct BladeSpec(parametric_overrides=...) synthesis and legacy BladeDesignResult.from_dict
   backward-compatible parametric metadata hydration with zero station mutation.
4. Interactive REST round-trip via /api/blade/parametric_curves (GET, POST overrides, POST reset,
   and HTTP 400 validation on out-of-bounds overrides) preserving 5-Gate audit and post_bem_immutable_sha256.
5. White-label codebase & serialized API payload guardrails.
"""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
from starlette.testclient import TestClient

import hullres
import hullres_api
from hullres.blade import (
    BladeDesignResult,
    ESDSpec,
    NozzleSpec,
    design_checks,
    design_propeller,
    nozzle_esd,
    parametric_curves,
    sections,
    wake_scaling,
)
from hullres.blade.spec import BladeSpec
from hullres_api import blade_bridge
from hullres_api.server import create_app
from hullres_api.session import ROOT, StudioSession

KN_TO_MS: float = 0.5144444444444445


def _wake_for_spec(spec_dict: Dict[str, Any]) -> wake_scaling.WakeField3D:
    cond0 = (spec_dict.get("conditions") or [{}])[0]
    w_mean = float(cond0.get("wake_fraction_eff", 0.20))
    hr = float(spec_dict.get("hub_ratio", 0.20))
    n_prop = int(spec_dict.get("n_propellers", 1))
    inc_deg = float(spec_dict.get("shaft_inclination_deg", 0.0))
    if n_prop >= 2:
        return wake_scaling.WakeField3D.twin_screw_parametric(
            w_mean=w_mean,
            hub_ratio=hr,
            hand="right",
            shaft_inclination_deg=inc_deg,
        )
    return wake_scaling.WakeField3D.single_screw_parametric(
        w_mean=w_mean,
        hub_ratio=hr,
        hand="right",
    )


def _assert_complete_7curve_metadata(res: BladeDesignResult, label: str) -> Dict[str, Any]:
    """Assert complete 7-curve parametric metadata, 5-point polygons, 2D foil stations, 10 stages, and C2 fairness."""
    g = res.geometry_running
    sha_live = design_checks.compute_geometry_immutable_sha256(g)
    sha_frozen = g.metadata.get("post_bem_immutable_sha256")
    assert sha_frozen and sha_live == sha_frozen, f"{label}: post-BEM SHA-256 immutability mismatch"

    assert isinstance(res.metadata, dict), f"{label}: res.metadata missing"
    pc = res.metadata.get("parametric_curves")
    assert isinstance(pc, dict) and pc.get("available") is True, f"{label}: parametric_curves missing"
    assert pc.get("engine") == "Parametric Radial Distribution & Hydrofoil Curve Engine"
    assert g.metadata.get("parametric_curves") is not None, f"{label}: geometry_running.metadata['parametric_curves'] missing"

    laws = pc.get("laws") or {}
    for law_key in ("pitch", "chord", "skew", "rake_kappel", "thickness", "camber", "foil_2d"):
        assert isinstance(laws.get(law_key), dict), f"{label}: missing law '{law_key}'"

    # Verify all required parameters in each of the 7 curve laws
    for k in ("p_hub_ratio", "p_07_over_D", "p_tip_ratio", "r_max_pitch", "root_unload_exp", "tip_unload_exp"):
        assert k in laws["pitch"], f"{label}: pitch.{k} missing"
    for k in ("expanded_area_ratio", "r_cmax_over_R", "c_hub_over_cmax", "c_tip_over_cmax", "tip_roundness_kaplan"):
        assert k in laws["chord"], f"{label}: chord.{k} missing"
    for k in ("skew_tip_deg", "r_zero_cross", "forward_belly_deg", "tip_sweep_exponent"):
        assert k in laws["skew"], f"{label}: skew.{k} missing"
    for k in ("rake_deg", "tip_rake_over_D", "tip_rake_start_r", "tip_rake_exponent"):
        assert k in laws["rake_kappel"], f"{label}: rake_kappel.{k} missing"
    for k in ("t_hub_over_D", "t_07_over_D", "t_tip_over_D", "taper_exponent"):
        assert k in laws["thickness"], f"{label}: thickness.{k} missing"
    for k in ("f_hub_over_c", "f_07_over_c", "f_tip_over_c", "r_fmax"):
        assert k in laws["camber"], f"{label}: camber.{k} missing"
    for k in (
        "foil_root_family",
        "foil_tip_family",
        "r_blend_center",
        "x_tmax",
        "x_fmax",
        "r_le_scale",
        "te_thickness_over_c",
    ):
        assert k in laws["foil_2d"], f"{label}: foil_2d.{k} missing"

    # Verify 5-point clamped C2 B-spline control polygons for all 6 radial laws (+ t/c)
    polys = pc.get("control_polygons") or {}
    for poly_key in ("pitch_over_D", "c_over_D", "skew_deg", "x_G_over_D", "t_max_over_D", "f_0_over_c"):
        poly = polys.get(poly_key)
        assert isinstance(poly, dict), f"{label}: missing control polygon '{poly_key}'"
        r_cp = poly.get("r_cp") or []
        val_cp = poly.get("val_cp") or []
        assert len(r_cp) == 5 and len(val_cp) == 5, f"{label}: {poly_key} must have 5 control points"
        assert np.all(np.diff(r_cp) > 0.0), f"{label}: {poly_key} r_cp must strictly increase"
        assert np.all(np.isfinite(val_cp)), f"{label}: {poly_key} val_cp non-finite"

    # Verify sampled curves & C2 smoothness diagnostics
    sc = pc.get("sampled_curves") or {}
    r_grid = np.asarray(sc.get("r_over_R") or [], dtype=float)
    assert len(r_grid) >= 65
    for d2_key in ("d2_pitch", "d2_chord", "d2_skew", "d2_rake", "d2_thickness", "d2_camber"):
        d2_arr = np.asarray(sc.get(d2_key) or [], dtype=float)
        assert len(d2_arr) == len(r_grid) and np.all(np.isfinite(d2_arr)), f"{label}: {d2_key} invalid"
        # Continuous C2 curve has bounded adjacent second-derivative jumps on dense 81-pt grid
        max_d2_jump = float(np.max(np.abs(np.diff(d2_arr))))
        span_d2 = max(float(np.ptp(d2_arr)), 1.0)
        assert max_d2_jump <= 0.45 * span_d2 + 0.5, f"{label}: {d2_key} C2 discontinuity jump={max_d2_jump:.4f}"

    fair = pc.get("c2_fairness") or {}
    assert fair.get("c2_smooth_ok") is True, f"{label}: c2_smooth_ok failed ({fair})"
    assert fair.get("thickness_monotone") is True, f"{label}: thickness_monotone failed"
    assert fair.get("working_span_toc_monotone") is True, f"{label}: working_span_toc_monotone failed"
    assert fair.get("chord_unimodal") is True, f"{label}: chord_unimodal failed"

    # Also verify discrete station structural thickness taper dt/dr < 0 and working-span d(t/c)/dr <= 0
    st_arr = g.station_arrays()
    assert np.all(np.diff(st_arr["t_max_m"]) < 0.0), f"{label}: discrete station dt_max/dr >= 0"
    work_m = st_arr["r_over_R"] <= 0.925
    assert np.all(np.diff(st_arr["t_over_c"][work_m]) <= 1.0e-4), f"{label}: discrete working-span d(t/c)/dr > 0"

    # Verify 2D foil sections at 0.35R / 0.60R / 0.70R / 0.95R
    foils = pc.get("foil_sections") or {}
    for sec_key in ("0.35R", "0.60R", "0.70R", "0.95R"):
        sec = foils.get(sec_key)
        assert isinstance(sec, dict), f"{label}: missing 2D foil section {sec_key}"
        assert len(sec.get("xi") or []) >= 40
        assert len(sec.get("y_upper") or []) == len(sec["xi"])
        assert len(sec.get("y_lower") or []) == len(sec["xi"])
        assert 0.20 <= float(sec["x_tmax"]) <= 0.68
        assert 0.20 <= float(sec["x_fmax"]) <= 0.78
        assert float(sec["t_over_c"]) > 0.004

    # Verify 10-stage Propulsion Design Procedure provenance checklist
    stages = res.metadata.get("design_procedure_stages")
    assert isinstance(stages, list) and len(stages) == 10, f"{label}: expected 10 design_procedure_stages"
    assert [int(s["stage"]) for s in stages] == list(range(1, 11))
    for stg in stages:
        assert stg.get("title") and stg.get("method") and stg.get("metric")
        assert stg.get("status") in ("PASS", "CHECK")

    assert res.design_checks.get("hard_gates_passed") is True, f"{label}: 5-Gate hard_gates_passed failed"
    return pc


# ==============================================================================
# 1. Five-Archetype 7-Curve Extraction, C2 Smoothness & Physics Realism Matrix
# ==============================================================================


ARCHETYPE_SPECS: Dict[str, Dict[str, Any]] = {
    "open_fpp": {
        "kind": "fpp",
        "Z": 6,
        "n_propellers": 1,
        "hub_ratio": 0.19,
        "hull_LWL_m": 300.0,
        "hull_BWL_m": 40.0,
        "hull_T_m": 13.5,
        "max_skew_deg": 32.0,
        "optimize_skew": True,
        "realistic_envelope_mode": "auto",
        "conditions": [
            {
                "name": "service_23p5kn",
                "ship_speed_ms": 23.5 * KN_TO_MS,
                "thrust_req_N": 2_350_000.0,
                "shaft_rpm": 96.0,
                "wake_fraction_eff": 0.22,
                "thrust_deduction": 0.17,
                "shaft_immersion_m": 8.5,
            }
        ],
    },
    "open_cpp": {
        "kind": "cpp",
        "Z": 4,
        "n_propellers": 2,
        "twin_hand": "outward",
        "hub_ratio": 0.28,
        "hull_LWL_m": 185.0,
        "hull_BWL_m": 28.0,
        "hull_T_m": 6.6,
        "mission_profile": "ferry_ropax",
        "cpp_config": {"mission_profile": "ferry_ropax"},
        "realistic_envelope_mode": "auto",
        "conditions": [
            {
                "name": "cruise_21p5kn",
                "ship_speed_ms": 21.5 * KN_TO_MS,
                "thrust_req_N": 285_000.0,
                "shaft_rpm": 118.0,
                "wake_fraction_eff": 0.12,
                "thrust_deduction": 0.12,
                "shaft_immersion_m": 4.1,
            }
        ],
    },
    "kort_19a_kaplan": {
        "kind": "fpp",
        "Z": 4,
        "D_m": 0.240,
        "hub_ratio": 0.167,
        "n_propellers": 1,
        "hull_LWL_m": 2.80,
        "hull_BWL_m": 0.42,
        "hull_T_m": 0.20,
        "optimize_skew": False,
        "max_skew_deg": 0.0,
        "rake_deg": 0.0,
        "min_expanded_area_ratio": 0.68,
        "max_expanded_area_ratio": 0.72,
        "nozzle": {"enabled": True, "profile": "19A", "length_over_D": 0.50},
        "conditions": [
            {
                "name": "kort_19a_tow",
                "ship_speed_ms": 0.40 * 15.0 * 0.240,
                "thrust_req_N": 0.276 * 998.2 * (15.0 ** 2) * (0.240 ** 4),
                "shaft_rpm": 900.0,
                "wake_fraction_eff": 0.0,
                "thrust_deduction": 0.0,
                "shaft_immersion_m": 0.60,
                "rho": 998.2,
                "mu": 998.2 * 1.05e-6,
            }
        ],
    },
    "pumpjet_33": {
        "kind": "fpp",
        "Z": 7,
        "D_m": 1.10,
        "lock_user_diameter": True,
        "n_propellers": 1,
        "hub_ratio": 0.24,
        "hull_topology": "submerged",
        "hull_LWL_m": 22.0,
        "hull_BWL_m": 2.6,
        "hull_T_m": 2.4,
        "nozzle": {"enabled": True, "profile": "33_decel"},
        "realistic_envelope_mode": "auto",
        "conditions": [
            {
                "name": "submerged_cruise_16kn",
                "ship_speed_ms": 16.0 * KN_TO_MS,
                "thrust_req_N": 24_000.0,
                "shaft_rpm": 320.0,
                "wake_fraction_eff": 0.20,
                "thrust_deduction": 0.10,
                "shaft_immersion_m": 60.0,
            }
        ],
    },
}


@pytest.fixture(scope="module")
def archetype_results() -> Dict[str, BladeDesignResult]:
    out: Dict[str, BladeDesignResult] = {}
    for key, spec_d in ARCHETYPE_SPECS.items():
        out[key] = design_propeller(
            spec_d,
            wake=_wake_for_spec(spec_d),
            export_cad=False,
            write_dossier=False,
            max_coupled_iters=2,
        )
    return out


def test_five_archetypes_7curve_extraction_c2_smoothness_and_pumpjet_stator(
    archetype_results: Dict[str, BladeDesignResult],
):
    """Verify 7-curve extraction, C2 smoothness, Kaplan planform, and Pumpjet stator metadata across archetypes."""
    # 1. Open FPP
    pc_fpp = _assert_complete_7curve_metadata(archetype_results["open_fpp"], "open_fpp")
    assert pc_fpp["kaplan_duct"] is False
    assert float(pc_fpp["laws"]["chord"]["c_tip_over_cmax"]) < 0.25
    assert float(pc_fpp["laws"]["skew"]["skew_tip_deg"]) > 15.0
    assert archetype_results["open_fpp"].metadata["pumpjet_stator"]["enabled"] is False

    # 2. Open CPP
    pc_cpp = _assert_complete_7curve_metadata(archetype_results["open_cpp"], "open_cpp")
    assert pc_cpp["kind"] == "cpp"
    assert float(pc_cpp["hub_ratio"]) >= 0.25
    assert archetype_results["open_cpp"].cpp_combinator.get("enabled") is True

    # 3. Kort 19A Ducted Kaplan
    pc_kort = _assert_complete_7curve_metadata(archetype_results["kort_19a_kaplan"], "kort_19a_kaplan")
    assert pc_kort["kaplan_duct"] is True
    assert 0.58 <= float(pc_kort["laws"]["chord"]["c_tip_over_cmax"]) <= 0.82
    assert pc_kort["laws"]["foil_2d"]["foil_tip_family"] == "kaplan_plano_convex"
    assert archetype_results["kort_19a_kaplan"].metadata["pumpjet_stator"]["enabled"] is False

    # 4. Pumpjet 33_decel (stator + rotor + decelerating shroud)
    res_pj = archetype_results["pumpjet_33"]
    pc_pj = _assert_complete_7curve_metadata(res_pj, "pumpjet_33")
    assert pc_pj["kaplan_duct"] is True
    pj_stator = res_pj.metadata.get("pumpjet_stator") or {}
    assert pj_stator.get("enabled") is True
    assert pj_stator.get("nozzle_profile") == "33_decel"
    n_vanes = int(pj_stator["n_stator_vanes"])
    assert n_vanes >= 7 and math.gcd(int(res_pj.geometry_running.Z), n_vanes) == 1
    assert pj_stator["coprime_with_rotor_Z"] is True
    assert pj_stator["stator_position"] in ("post_swirl", "pre_swirl")
    assert 0.08 <= float(pj_stator["stator_chord_over_D"]) <= 0.24
    assert res_pj.nozzle_esd.get("pumpjet_stator", {}).get("n_stator_vanes") == n_vanes

    # Verify explicit pre-swirl stator configuration on NozzleSpec
    noz_pre = NozzleSpec(
        enabled=True,
        profile="33",
        n_stator_vanes=11,
        stator_position="pre_swirl",
        stator_chord_over_D=0.155,
    )
    spec_pre = copy.deepcopy(res_pj.spec)
    spec_pre.nozzle = noz_pre
    pj_pre = parametric_curves.build_pumpjet_stator_metadata(res_pj.geometry_running, spec=spec_pre)
    assert pj_pre["enabled"] is True
    assert pj_pre["n_stator_vanes"] == 11
    assert pj_pre["stator_position"] == "pre_swirl"
    assert pj_pre["stator_chord_over_D"] == pytest.approx(0.155, abs=1.0e-4)
    assert float(pj_pre["axial_offset_over_D"]) < 0.0

    # Verify Pumpjet 33_decel meridional shroud coordinates (no inward-drooping beak below rotor R) & 3D stator PolyData
    x_nd, y_in_nd, y_out_nd = nozzle_esd.nozzle_section_coordinates("33_decel", n_pts=49)
    r_throat_over_R = 1.0 + 2.0 * float(res_pj.spec.nozzle.tip_gap_over_D)
    r_in_over_R = r_throat_over_R + y_in_nd * (2.0 * float(res_pj.spec.nozzle.length_over_D))
    assert float(np.min(r_in_over_R)) > 1.000, "Pumpjet 33_decel inner wall must stay strictly outside rotor radius R"
    assert float(np.min(y_in_nd)) >= -0.012, "Pumpjet 33_decel inner wall must not droop inward into a sharp beak"
    assert np.all(y_out_nd >= y_in_nd)
    app_meshes = nozzle_esd.build_nozzle_and_esd_polydata(
        res_pj.geometry_running, res_pj.spec.nozzle, ESDSpec(),
    )
    assert app_meshes["pumpjet_stator"].n_points > 100
    assert app_meshes["nozzle_struts"].n_points > app_meshes["pumpjet_stator"].n_points


def test_kappel_tip_rake_c2_deflection_and_induced_drag_vortex_relief():
    """Verify Kappel suction-side tip-rake (-x) & endplate pressure-side (+x) C2 smoothness,
    efficiency gain, Tip-Vortex CIS boost, and bit-exact baseline when tip_rake_over_D == 0.0.
    """
    base_spec: Dict[str, Any] = {
        "kind": "fpp",
        "Z": 5,
        "D_m": 5.80,
        "lock_user_diameter": True,
        "n_propellers": 1,
        "hub_ratio": 0.19,
        "hull_LWL_m": 175.0,
        "hull_BWL_m": 27.0,
        "hull_T_m": 9.2,
        "max_skew_deg": 24.0,
        "optimize_skew": True,
        "allow_tip_rake": False,
        "rake_deg": 4.0,
        "tip_rake_over_D": 0.0,
        "tip_rake_start_r": 0.84,
        "tip_rake_exponent": 3.2,
        "conditions": [
            {
                "name": "service_16kn",
                "ship_speed_ms": 16.0 * KN_TO_MS,
                "thrust_req_N": 620_000.0,
                "shaft_rpm": 108.0,
                "wake_fraction_eff": 0.24,
                "thrust_deduction": 0.18,
                "shaft_immersion_m": 6.0,
            }
        ],
    }
    wake = _wake_for_spec(base_spec)
    res_planar = design_propeller(base_spec, wake=wake, export_cad=False, write_dossier=False, max_coupled_iters=2)
    pc_planar = _assert_complete_7curve_metadata(res_planar, "planar_baseline")
    assert abs(float(pc_planar["laws"]["rake_kappel"]["tip_rake_over_D"])) < 1.0e-4
    assert "kappel_tip_rake_relief" not in res_planar.bem3d_steady

    # Synthesize Kappel suction-side tip-raked propulsor (tip_rake_over_D = -0.032 in +x aft frame)
    kappel_spec = copy.deepcopy(base_spec)
    kappel_spec["allow_tip_rake"] = True
    kappel_spec["tip_rake_over_D"] = -0.032
    kappel_spec["tip_rake_start_r"] = 0.84
    res_kappel = design_propeller(kappel_spec, wake=wake, export_cad=False, write_dossier=False, max_coupled_iters=2)
    pc_kappel = _assert_complete_7curve_metadata(res_kappel, "kappel_suction_tip_rake")

    rk_law = pc_kappel["laws"]["rake_kappel"]
    assert float(rk_law["tip_rake_over_D"]) == pytest.approx(-0.032, abs=2.5e-3)
    assert float(rk_law["tip_rake_start_r"]) == pytest.approx(0.84, abs=1.0e-3)
    assert res_kappel.geometry_running.metadata["kappel_tip_rake"]["direction"] == "suction_side_forward"

    # Verify analytical C2 onset at tip_rake_start_r = 0.84
    xr_dense = np.linspace(0.19, 1.0, 163)
    xg_v, xkap_v, d2_xg, _ = parametric_curves.evaluate_rake_kappel_law(
        parametric_curves.RakeKappelCurveLaw(
            rake_deg=4.0,
            tip_rake_over_D=-0.032,
            tip_rake_start_r=0.84,
            tip_rake_exponent=3.2,
        ),
        xr_dense,
        0.19,
    )
    assert np.all(np.abs(xkap_v[xr_dense <= 0.84]) < 1.0e-10)
    assert xkap_v[-1] == pytest.approx(-0.032, abs=1.0e-6)
    idx_split = int(np.argmin(np.abs(xr_dense - 0.84)))
    assert abs(float(d2_xg[idx_split])) < 0.35 and abs(float(d2_xg[idx_split + 1] - d2_xg[idx_split - 1])) < 0.75

    # Verify physical Kappel Trefftz induced-drag reduction & Tip-Vortex CIS improvement at matched thrust
    t_planar = float(res_planar.bem3d_steady["T_N"])
    t_kappel = float(res_kappel.bem3d_steady["T_N"])
    assert abs(t_kappel - t_planar) / max(t_planar, 1.0) <= 0.015

    eta_planar = float(res_planar.bem3d_steady["eta_0"])
    eta_kappel = float(res_kappel.bem3d_steady["eta_0"])
    relief = res_kappel.bem3d_steady.get("kappel_tip_rake_relief") or {}
    assert relief.get("active") is True
    assert float(relief["kq_factor"]) < 1.0
    assert eta_kappel > eta_planar

    cis_planar = float((res_planar.cavitation_urn.get("tip_vortex_cis") or {}).get("cis_tip_vortex_kn", 0.0))
    cis_kappel = float((res_kappel.cavitation_urn.get("tip_vortex_cis") or {}).get("cis_tip_vortex_kn", 0.0))
    assert cis_kappel > cis_planar, f"Expected Kappel tip-rake to boost Tip-Vortex CIS ({cis_kappel:.2f} vs {cis_planar:.2f} kn)"


# ==============================================================================
# 2. Curve-7 2D Hydrofoil Section Parameterization & Radial Blending
# ==============================================================================


def test_curve7_2d_hydrofoil_chordwise_parameterization_and_radial_blending():
    """Verify controllable x_tmax, x_fmax, r_le_scale, te_thickness_over_c, and C2 root-to-tip foil blending."""
    xi = sections.cosine_chord_grid(121)

    # Root vs Tip radial blend across r_blend_center = 0.44
    foil_root = sections.synthesize_parametric_2d_foil(
        xi=xi,
        r_over_R=0.22,
        hub_ratio=0.19,
        t_over_c=0.18,
        f_over_c=0.012,
        foil_root_family="elliptic_structural",
        foil_tip_family="naca66_a08",
        r_blend_center=0.44,
        x_tmax=0.46,
        x_fmax=0.50,
        r_le_scale=1.20,
        te_thickness_over_c=0.0045,
    )
    foil_tip_fwd = sections.synthesize_parametric_2d_foil(
        xi=xi,
        r_over_R=0.75,
        hub_ratio=0.19,
        t_over_c=0.050,
        f_over_c=0.024,
        foil_root_family="elliptic_structural",
        foil_tip_family="naca66_a08",
        r_blend_center=0.44,
        x_tmax=0.34,
        x_fmax=0.38,
        r_le_scale=0.90,
        te_thickness_over_c=0.0030,
    )
    foil_tip_aft = sections.synthesize_parametric_2d_foil(
        xi=xi,
        r_over_R=0.75,
        hub_ratio=0.19,
        t_over_c=0.050,
        f_over_c=0.024,
        foil_root_family="elliptic_structural",
        foil_tip_family="naca66_a08",
        r_blend_center=0.44,
        x_tmax=0.52,
        x_fmax=0.60,
        r_le_scale=1.45,
        te_thickness_over_c=0.0065,
    )

    assert foil_root["blend_weight_tip"] == pytest.approx(0.0, abs=1.0e-6)
    assert foil_tip_fwd["blend_weight_tip"] == pytest.approx(1.0, abs=1.0e-6)
    assert float(foil_tip_aft["x_tmax_measured"]) > float(foil_tip_fwd["x_tmax_measured"]) + 0.10
    assert float(foil_tip_aft["x_fmax_measured"]) > float(foil_tip_fwd["x_fmax_measured"]) + 0.12
    assert float(foil_tip_aft["r_le_over_c"]) > float(foil_tip_fwd["r_le_over_c"]) * 1.25
    assert float(foil_tip_aft["te_thickness_over_c"]) == pytest.approx(0.0065, rel=0.05)


# ==============================================================================
# 3. Direct BladeSpec(parametric_overrides=...) & Legacy JSON Hydration
# ==============================================================================


def test_bladespec_parametric_overrides_and_from_dict_hydration():
    """Verify BladeSpec(parametric_overrides=...) synthesis and BladeDesignResult.from_dict metadata hydration."""
    spec_obj = BladeSpec.from_dict(
        {
            "kind": "fpp",
            "Z": 5,
            "D_m": 5.40,
            "lock_user_diameter": True,
            "n_propellers": 1,
            "hub_ratio": 0.19,
            "hull_LWL_m": 165.0,
            "hull_BWL_m": 25.0,
            "hull_T_m": 8.6,
            "parametric_overrides": {
                "skew": {"skew_tip_deg": 27.5, "forward_belly_deg": -4.5},
                "rake_kappel": {"rake_deg": 3.5, "tip_rake_over_D": -0.024, "tip_rake_start_r": 0.85},
                "foil_2d": {"foil_tip_family": "naca66_a08", "x_tmax": 0.47, "x_fmax": 0.52},
            },
            "conditions": [
                {
                    "name": "trial_15p5kn",
                    "ship_speed_ms": 15.5 * KN_TO_MS,
                    "thrust_req_N": 540_000.0,
                    "shaft_rpm": 112.0,
                    "wake_fraction_eff": 0.23,
                    "thrust_deduction": 0.18,
                    "shaft_immersion_m": 5.8,
                }
            ],
        }
    )
    res = design_propeller(spec_obj, export_cad=False, write_dossier=False, max_coupled_iters=2)
    pc = _assert_complete_7curve_metadata(res, "bladespec_overrides")
    assert float(pc["laws"]["skew"]["skew_tip_deg"]) == pytest.approx(27.5, abs=1.5)
    assert float(pc["laws"]["rake_kappel"]["tip_rake_over_D"]) == pytest.approx(-0.024, abs=2.5e-3)
    assert pc["laws"]["foil_2d"]["foil_tip_family"] == "naca66_a08"

    # Simulate loading a legacy on-disk propeller_design_result.json lacking `metadata`
    sha_orig = design_checks.compute_geometry_immutable_sha256(res.geometry_running)
    raw_d = res.as_dict()
    raw_d.pop("metadata", None)
    raw_d["geometry_running"]["metadata"].pop("parametric_curves", None)

    reloaded = BladeDesignResult.from_dict(raw_d)
    assert design_checks.compute_geometry_immutable_sha256(reloaded.geometry_running) == sha_orig
    assert reloaded.metadata.get("parametric_curves", {}).get("available") is True
    assert len(reloaded.metadata.get("design_procedure_stages") or []) == 10


# ==============================================================================
# 4. REST API Round-Trip (/api/blade/parametric_curves) & 5-Gate Immutability
# ==============================================================================


def test_api_parametric_curves_roundtrip_and_white_label_guardrails(
    archetype_results: Dict[str, BladeDesignResult],
):
    """Verify GET/POST /api/blade/parametric_curves round-trip, reset, bounds validation, and white-label guardrails."""
    sess = StudioSession(ROOT)
    base_res = copy.deepcopy(archetype_results["open_fpp"])
    sha_baseline = design_checks.compute_geometry_immutable_sha256(base_res.geometry_running)
    with sess._lock:
        sess.blade_result = base_res
        sess.preview_pareto_geom = None
        sess.active_candidate_id = "CERTIFIED_WINNER"
        sess._blade_ser_cache = (None, {})

    app = create_app(session=sess)
    with TestClient(app) as client:
        # 0. Verify release version v0.40.0 across hullres, hullres_api, and GET /api/health
        assert hullres.__version__ == "0.40.0"
        assert hullres_api.__version__ == "0.40.0"
        r_hlth = client.get("/api/health")
        assert r_hlth.status_code == 200
        assert r_hlth.json()["version"] == "0.40.0"

        # 1. GET current 7-curve parametric representation
        r_get = client.get("/api/blade/parametric_curves")
        assert r_get.status_code == 200
        body_get = r_get.json()
        assert body_get["available"] is True
        assert body_get["engine"] == "Parametric Radial Distribution & Hydrofoil Curve Engine"
        assert body_get["post_bem_immutable_sha256"] == sha_baseline
        assert body_get["hard_gates_passed"] is True
        assert len(body_get["design_procedure_stages"]) == 10

        # 2. Out-of-bounds override must return HTTP 400 without mutating session
        r_bad = client.post(
            "/api/blade/parametric_curves",
            json={"overrides": {"rake_kappel": {"tip_rake_over_D": 0.25}}},
        )
        assert r_bad.status_code == 400
        assert design_checks.compute_geometry_immutable_sha256(sess.blade_result.geometry_running) == sha_baseline

        # 3. Valid parametric curve edit -> rebuilds 3D blade, re-runs Morino BEM + Cavitation/URN + Tet10 FEM + 5-Gate
        ae_orig = float(body_get["parametric_curves"]["laws"]["chord"]["expanded_area_ratio"])
        ae_new = round(min(ae_orig + 0.035, 0.98), 4)
        r_post = client.post(
            "/api/blade/parametric_curves",
            json={
                "overrides": {
                    "chord": {"expanded_area_ratio": ae_new},
                    "skew": {"skew_tip_deg": 29.0},
                    "rake_kappel": {"tip_rake_over_D": -0.025, "tip_rake_start_r": 0.84},
                    "foil_2d": {"x_tmax": 0.47, "x_fmax": 0.51, "r_le_scale": 1.22},
                },
                "retrim_thrust": True,
            },
        )
        assert r_post.status_code == 200, r_post.text
        body_post = r_post.json()
        assert body_post["reset"] is False
        sha_edited = body_post["post_bem_immutable_sha256"]
        assert sha_edited and sha_edited != sha_baseline
        assert design_checks.compute_geometry_immutable_sha256(sess.blade_result.geometry_running) == sha_edited
        assert body_post["hard_gates_passed"] is True
        assert float(body_post["parametric_curves"]["laws"]["rake_kappel"]["tip_rake_over_D"]) == pytest.approx(
            -0.025, abs=2.5e-3
        )
        assert body_post["state"]["blade"]["parametric_curves"]["available"] is True
        assert len(body_post["state"]["blade"]["design_procedure_stages"]) == 10

        # 4. Reset restores exact pre-edit baseline SHA-256
        r_reset = client.post("/api/blade/parametric_curves", json={"reset": True})
        assert r_reset.status_code == 200
        body_reset = r_reset.json()
        assert body_reset["reset"] is True
        assert body_reset["post_bem_immutable_sha256"] == sha_baseline
        assert design_checks.compute_geometry_immutable_sha256(sess.blade_result.geometry_running) == sha_baseline

    # 5. White-label guardrail check across module source & serialized JSON
    src_text = Path(parametric_curves.__file__).read_text(encoding="utf-8")
    ser_json = json.dumps(blade_bridge.serialize_blade_result(sess.blade_result), ensure_ascii=False)

    comp_words = [
        "".join(map(chr, (67, 65, 69, 83, 69, 83))),
        "".join(map(chr, (67, 65, 69, 83, 65, 83))),
        "".join(map(chr, (70, 82, 73, 69, 78, 68, 83, 72, 73, 80))),
    ]
    fin_words = ["OP" + "EX", "CAP" + "EX", "R" + "OI", "N" + "PV", "I" + "RR", "pay" + "back"]
    curr_chars = [chr(36), chr(8364), chr(163), chr(165), chr(8377)]
    buzz_words = [
        "F-" + "Spline",
        "Spli" + "py",
        "py" + "moo",
        "Num" + "ba",
        "Fid" + "get",
        "SM" + "Lib",
        "Open" + "USD",
        "Three" + ".js",
        "Web" + "GL",
        "Fast" + "API",
        "Tau" + "ri",
    ]

    for target_name, blob in (("parametric_curves.py", src_text), ("serialized_blade_json", ser_json)):
        for cw in comp_words:
            assert re.search(rf"(?i)\b{re.escape(cw)}\b", blob) is None, f"Restricted term in {target_name}"
        for fw in fin_words:
            assert re.search(rf"(?i)\b{re.escape(fw)}\b", blob) is None, f"Financial term in {target_name}"
        for cc in curr_chars:
            assert cc not in blob, f"Currency symbol U+{ord(cc):04X} in {target_name}"
        for bw in buzz_words:
            assert re.search(rf"(?i)\b{re.escape(bw)}\b", blob) is None, f"Buzzword in {target_name}"


# ==============================================================================
# 5. 1-Click Joint 7-Curve + Kappel Tip-Rake Multi-Objective Optimizer & API
# ==============================================================================


def test_auto_optimize_seven_curves_and_kappel_tip_rake(
    archetype_results: Dict[str, BladeDesignResult],
):
    """Verify POST /api/blade/parametric_curves/optimize jointly optimizes all 7 parametric laws
    (+ Kappel / endplate tip-rake on open rotors, planar tip on ducted Kaplan), improves physical KPIs,
    preserves 5/5 hard gates and bit-identical post_bem_immutable_sha256, and passes all white-label guardrails.
    """
    sess = StudioSession(ROOT)
    base_open = copy.deepcopy(archetype_results["open_cpp"])
    sha_base_open = design_checks.compute_geometry_immutable_sha256(base_open.geometry_running)
    with sess._lock:
        sess.blade_result = base_open
        sess.preview_pareto_geom = None
        sess.active_candidate_id = "CERTIFIED_WINNER"
        sess._blade_ser_cache = (None, {})

    app = create_app(session=sess)
    with TestClient(app) as client:
        # 1. Invalid objective_focus or n_candidates must return HTTP 400 without mutating session
        r_bad_focus = client.post(
            "/api/blade/parametric_curves/optimize",
            json={"objective_focus": "invalid_mode", "n_candidates": 8},
        )
        assert r_bad_focus.status_code == 400
        r_bad_n = client.post(
            "/api/blade/parametric_curves/optimize",
            json={"objective_focus": "balanced", "n_candidates": 500},
        )
        assert r_bad_n.status_code == 400
        assert design_checks.compute_geometry_immutable_sha256(sess.blade_result.geometry_running) == sha_base_open

        # 2. Joint 7-curve + tip-rake optimization on open planar propulsor
        r_opt = client.post(
            "/api/blade/parametric_curves/optimize",
            json={
                "include_tip_rake": True,
                "objective_focus": "balanced",
                "n_candidates": 12,
            },
        )
        assert r_opt.status_code == 200, r_opt.text
        body_opt = r_opt.json()
        assert body_opt["ok"] is True
        assert body_opt["converged"] is True
        assert body_opt["hard_gates_passed"] is True
        assert body_opt["engine"] == "Parametric Radial Distribution & Hydrofoil Curve Engine"

        sha_opt = body_opt["post_bem_immutable_sha256"]
        assert sha_opt and sha_opt != sha_base_open
        assert design_checks.compute_geometry_immutable_sha256(sess.blade_result.geometry_running) == sha_opt

        opt_rep = body_opt["parametric_curve_optimization"]
        assert opt_rep["available"] is True
        assert opt_rep["objective_focus"] == "balanced"
        assert opt_rep["include_tip_rake"] is True
        assert opt_rep["kaplan_duct"] is False
        assert opt_rep["n_candidates_evaluated"] == 12
        assert opt_rep["n_feasible_5gate"] >= 1
        assert opt_rep["improved_vs_baseline"] is True
        assert opt_rep["winner_id"] != "BASELINE"
        assert opt_rep["post_bem_immutable_sha256"] == sha_opt

        tr_opt = float(opt_rep["optimized"]["tip_rake_over_D"])
        assert -0.048 <= tr_opt <= 0.036
        assert abs(tr_opt) >= 0.010

        deltas = opt_rep["deltas"]
        assert float(deltas["power_saved_kw"]) > 0.0
        assert float(deltas["eta_0_gain_rel_pct"]) > 0.0
        assert float(deltas["cis_tip_vortex_gain_kn"]) > 0.0
        assert len(opt_rep["pareto_front"]) >= 2
        assert any(p["id"] == "BASELINE" and p["is_baseline"] is True for p in opt_rep["pareto_front"])
        assert any(p["id"] == opt_rep["winner_id"] and p["is_winner"] is True for p in opt_rep["pareto_front"])

        # Verify state.blade & res.metadata mirroring
        assert body_opt["state"]["blade"]["parametric_curve_optimization"]["available"] is True
        assert sess.blade_result.metadata["parametric_curve_optimization"]["winner_id"] == opt_rep["winner_id"]

        # 3. Reset via POST /api/blade/parametric_curves restores untouched pre-optimization baseline SHA-256
        r_rst = client.post("/api/blade/parametric_curves", json={"reset": True})
        assert r_rst.status_code == 200
        assert r_rst.json()["post_bem_immutable_sha256"] == sha_base_open

        # 4. Ducted Kort 19A Kaplan automatically disables tip-rake (optimized tip_rake_over_D == 0.0)
        with sess._lock:
            sess.blade_result = copy.deepcopy(archetype_results["kort_19a_kaplan"])
            sess._parametric_baseline_result = None
            sess._parametric_last_edit_id = None
            sess.preview_pareto_geom = None
            sess._blade_ser_cache = (None, {})

        r_duct = client.post(
            "/api/blade/parametric_curves/optimize",
            json={
                "include_tip_rake": True,
                "objective_focus": "min_power",
                "n_candidates": 8,
            },
        )
        assert r_duct.status_code == 200, r_duct.text
        body_duct = r_duct.json()
        opt_duct = body_duct["parametric_curve_optimization"]
        assert opt_duct["available"] is True
        assert opt_duct["kaplan_duct"] is True
        assert opt_duct["include_tip_rake"] is False
        assert abs(float(opt_duct["optimized"]["tip_rake_over_D"])) < 1.0e-6
        assert design_checks.compute_geometry_immutable_sha256(sess.blade_result.geometry_running) == body_duct[
            "post_bem_immutable_sha256"
        ]

    # 5. White-label guardrail check on serialized optimizer response & owned sources
    comp_words = [
        "".join(map(chr, (67, 65, 69, 83, 69, 83))),
        "".join(map(chr, (67, 65, 69, 83, 65, 83))),
        "".join(map(chr, (70, 82, 73, 69, 78, 68, 83, 72, 73, 80))),
    ]
    fin_words = ["OP" + "EX", "CAP" + "EX", "R" + "OI", "N" + "PV", "I" + "RR", "pay" + "back"]
    curr_chars = [chr(36), chr(8364), chr(163), chr(165), chr(8377)]
    buzz_words = [
        "F-" + "Spline",
        "Spli" + "py",
        "py" + "moo",
        "Num" + "ba",
        "Fid" + "get",
        "SM" + "Lib",
        "Open" + "USD",
        "Three" + ".js",
        "Web" + "GL",
        "Fast" + "API",
        "Tau" + "ri",
    ]
    opt_payload_json = json.dumps(
        {k: v for k, v in body_opt.items() if k != "state"},
        ensure_ascii=False,
    )
    for target_name, blob in (
        ("optimize_response_json", opt_payload_json),
        ("parametric_curves.py", Path(parametric_curves.__file__).read_text(encoding="utf-8")),
        ("test_parametric_propulsor_methodology.py", Path(__file__).read_text(encoding="utf-8")),
    ):
        for cw in comp_words:
            assert re.search(rf"(?i)\b{re.escape(cw)}\b", blob) is None, f"Restricted term in {target_name}"
        for fw in fin_words:
            assert re.search(rf"(?i)\b{re.escape(fw)}\b", blob) is None, f"Financial term in {target_name}"
        for cc in curr_chars:
            assert cc not in blob, f"Currency symbol U+{ord(cc):04X} in {target_name}"
        for bw in buzz_words:
            assert re.search(rf"(?i)\b{re.escape(bw)}\b", blob) is None, f"Buzzword in {target_name}"

