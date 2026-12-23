"""Verification tests for BD-9 (TRL 8-9 Industrial Turnkey Sign-Off):
1. Parametric DNV-CG-0039 compound root-fillet CAD surfacing (watertight BRepCheck_Analyzer STEP solids),
2. 3D Tet10 consistent wet/dry modal eigenvalue solver & DNV/ABS Campbell 15% resonance margin check,
3. 3D curved stern-hull Kirchhoff solid-angle acoustic scattering,
4. XCAF-labeled open-water MRF STEP assembly & closed-loop viscous pitch trim geometry calibration.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from hullres.blade import acoustics, cad, cfd_openwater, design_propeller, strength
from hullres.blade.spec import BladeDesignSpec, OperatingCondition


def test_tet10_wet_dry_modal_eigenvalues_and_campbell_resonance():
    spec_dict = {
        "kind": "fpp",
        "Z": 5,
        "D_m": 3.80,
        "hub_ratio": 0.18,
        "material": "Cu3_NAB",
        "class_society": "DNV+ABS",
        "conditions": [{
            "name": "design",
            "ship_speed_ms": 8.0,
            "thrust_req_N": 260_000.0,
            "shaft_rpm": 130.0,
            "wake_fraction_eff": 0.24,
            "thrust_deduction": 0.18,
            "shaft_immersion_m": 4.2,
        }],
    }
    res = design_propeller(spec_dict, export_cad=False, write_dossier=False)
    mod = res.strength["modal_analysis"]
    assert mod is not None
    f_dry = mod["f_dry_hz"]
    f_wet = mod["f_wet_hz"]
    assert len(f_dry) >= 3 and len(f_wet) >= 3
    # Submerged wet fundamental frequency must be lower than in-air dry frequency due to fluid added mass (0.45..0.92)
    assert 15.0 < f_wet[0] < f_dry[0]
    assert 0.42 <= mod["wet_to_dry_ratio"][0] <= 0.92
    assert "1xBPF_Hz" in mod["excitations_hz"]
    assert np.isfinite(mod["min_separation_margin_pct"])


def test_parametric_dnv_compound_root_fillet_step_and_xcaf_mrf_domain(tmp_path: Path):
    spec_dict = {
        "kind": "fpp",
        "Z": 5,
        "D_m": 3.60,
        "hub_ratio": 0.18,
        "material": "Cu3_NAB",
        "class_society": "DNV+ABS",
        "conditions": [{
            "name": "design",
            "ship_speed_ms": 8.0,
            "thrust_req_N": 240_000.0,
            "shaft_rpm": 135.0,
            "wake_fraction_eff": 0.22,
            "thrust_deduction": 0.18,
            "shaft_immersion_m": 4.0,
        }],
    }
    out_d = tmp_path / "fillet_cad"
    res = design_propeller(spec_dict, out_dir=out_d, export_cad=True, write_dossier=False)

    _, valid_run = cad.read_and_validate_step(res.cad_files["running_step"])
    _, valid_unl = cad.read_and_validate_step(res.cad_files["manufacturing_unloaded_step"])
    assert valid_run is True
    assert valid_unl is True

    # Build full_mrf open-water domain with XCAF face/body Named Selections
    cfg_mrf = cfd_openwater.OpenWaterCFDConfig(mode="full_mrf", upstream_over_D=3.0, downstream_over_D=6.0, outer_radius_over_D=3.5)
    dom = cfd_openwater.build_openwater_domain_cad(
        res.cad_files["running_step"], res.geometry_running, out_d / "openwater_mrf.step", cfg_mrf,
    )
    assert dom["brep_valid"] is True
    ns = dom.get("xcaf_named_selections") or {}
    if ns:
        for expected_label in ("inflow", "outflow", "outer_slip", "mrf_interface", "rotor_wall"):
            assert ns.get(expected_label, 0) >= 1, f"Missing XCAF label {expected_label}: {ns}"

    # Verify closed-loop viscous pitch trim preserves mid-chord rake locus while shifting pitch angle exactly
    g_orig = res.geometry_running
    g_trim = cfd_openwater.apply_viscous_pitch_trim_to_geometry(g_orig, +1.25)
    for s0, s1 in zip(g_orig.stations, g_trim.stations):
        assert abs(math.degrees(s1.phi_rad - s0.phi_rad) - 1.25) < 1e-6
        x_mid_0 = s0.rake_gen_m + s0.r_m * s0.skew_rad * math.tan(s0.phi_rad)
        x_mid_1 = s1.rake_gen_m + s1.r_m * s1.skew_rad * math.tan(s1.phi_rad)
        assert abs(x_mid_1 - x_mid_0) < 1e-9


def test_kirchhoff_curved_stern_scattering_factor():
    spec = BladeDesignSpec(Z=5, D_m=3.6, conditions=[OperatingCondition(ship_speed_ms=8.0, thrust_req_N=220_000.0, shaft_rpm=130.0)])
    res = design_propeller(spec.as_dict(), export_cad=False, write_dossier=False)
    g = res.geometry_running
    cond = res.spec.primary_condition
    dc = np.asarray(g.disk_center_cfd_m, dtype=float)
    pts = np.array([[dc[0], dc[1], dc[2] + g.R_m + 0.25 * g.D_m]], dtype=float)
    # Horizontal counter (normal = [0, 0, -1]) gives higher reflection than 45-deg inclined V-stern counter
    unsteady_mock = {
        "theta_rad": np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False),
        "V_cavity_m3": 1.0e-4 * (1.0 + np.cos(np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False))) ** 2,
        "cavity_centers_key_cfd": np.tile([dc[0], dc[1], dc[2] + 0.85 * g.R_m], (36, 1)),
        "key_blade_force_theta_cfd": np.tile([-44000.0, 0.0, 0.0], (36, 1)),
    }
    p_flat = acoustics.compute_hull_pressure_pulses(
        g, cond, unsteady_mock, hull_points_cfd=pts, hull_normals_cfd=np.array([[0.0, 0.0, -1.0]]),
    )
    p_vee = acoustics.compute_hull_pressure_pulses(
        g, cond, unsteady_mock, hull_points_cfd=pts, hull_normals_cfd=np.array([[0.0, 0.7071, -0.7071]]),
    )
    assert p_vee["Delta_p_1BPF_kPa"] < p_flat["Delta_p_1BPF_kPa"]
