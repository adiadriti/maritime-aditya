"""
test_swarm_universal_realistic_propulsion.py — Verification suite for the Universal 7-Archetype
Realistic Marine Propulsion System Engine (`hullres/blade/realistic_systems.py`), realistic
Tip-Vortex Cavitation Inception (`CIS`), dual-point 100% MCR structural/area sizing vs.
Service/Cruise optimization, and model-scale benchmark preservation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hullres.blade import (
    BladeDesignSpec,
    NozzleSpec,
    OperatingCondition,
    cavitation_urn,
    design_propeller,
    realistic_systems,
    wake_scaling,
)


def test_all_seven_archetypes_classified_and_bounded():
    """Verify automatic classification and realistic shipyard laws across all 7 hull/mission archetypes."""
    # 1. Naval Combatant (DTMB 5415 142m x 19.06m x 6.15m, oversized D=6.15m auto-capped to ~5.14m)
    spec_nav = BladeDesignSpec.from_dict({
        "kind": "cpp",
        "n_propellers": 2,
        "D_m": 6.15,
        "hull_LWL_m": 142.0,
        "hull_BWL_m": 19.06,
        "hull_T_m": 6.15,
        "realistic_envelope_mode": "auto",
        "urn_notation": "DNV_SILENT_E",
        "cpp_config": {"mission_profile": "naval_combatant"},
        "conditions": [{
            "ship_speed_ms": 10.2889,
            "thrust_req_N": 269_490.0,
            "shaft_rpm": 90.43,
            "wake_fraction_eff": 0.051,
            "thrust_deduction": 0.033,
            "shaft_immersion_m": 4.65,
        }],
    })
    env_nav = realistic_systems.build_realistic_propulsion_envelope(spec_nav, stern_counter_z_m=-1.061)
    assert env_nav["archetype"] == "naval_combatant"
    assert env_nav["enforced"] is True
    assert env_nav["diameter_law"]["diameter_adjusted"] is True
    assert 5.05 <= env_nav["diameter_law"]["D_applied_m"] <= 5.23
    assert 0.78 <= env_nav["diameter_law"]["D_over_T_applied"] <= 0.85
    assert env_nav["clearances"]["tip_clearance_over_D"] >= 0.279
    mcr_nav = env_nav["mcr_structural_point"]
    assert 29.0 <= mcr_nav["speed_kn"] <= 31.5
    assert 28_000.0 <= mcr_nav["P_D_mcr_per_shaft_kW"] <= 40_000.0
    assert 0.72 <= mcr_nav["ae_a0_min"] <= mcr_nav["ae_a0_target"] <= 0.78
    assert mcr_nav["toc_outer_floor"] == pytest.approx(0.040)

    # Verify lock_user_diameter=True preserves user diameter when explicitly requested
    spec_locked = BladeDesignSpec.from_dict({**spec_nav.as_dict(), "lock_user_diameter": True})
    env_locked = realistic_systems.build_realistic_propulsion_envelope(spec_locked)
    assert env_locked["diameter_law"]["D_applied_m"] == pytest.approx(6.15)
    assert env_locked["diameter_law"]["diameter_adjusted"] is False

    # 2. Naval OPV / Quiet Survey (DNV SILENT-R / ICES 209)
    spec_opv = BladeDesignSpec.from_dict({
        "kind": "cpp",
        "n_propellers": 2,
        "hull_LWL_m": 92.0,
        "hull_BWL_m": 15.2,
        "hull_T_m": 4.40,
        "urn_notation": "DNV_SILENT_R",
        "realistic_envelope_mode": "auto",
        "conditions": [{"ship_speed_ms": 6.17, "thrust_req_N": 85_000.0, "shaft_rpm": 135.0, "wake_fraction_eff": 0.11}],
    })
    env_opv = realistic_systems.build_realistic_propulsion_envelope(spec_opv, hull_params={"hydrostatics": {"CB": 0.56}})
    assert env_opv["archetype"] == "naval_opv_survey"
    assert 0.74 <= env_opv["diameter_law"]["D_over_T_applied"] <= 0.82
    assert 0.60 <= env_opv["mcr_structural_point"]["ae_a0_target"] <= 0.70
    assert env_opv["mcr_structural_point"]["toc_outer_floor"] == pytest.approx(0.038)

    # 3. Merchant Slow Full (trial_hulls/full_cargo & cargo_bulb scaled to full-scale Panamax, C_B >= 0.73)
    spec_slow = BladeDesignSpec.from_dict({
        "kind": "fpp",
        "n_propellers": 1,
        "hull_LWL_m": 215.0,
        "hull_BWL_m": 32.2,
        "hull_T_m": 12.5,
        "realistic_envelope_mode": "auto",
        "conditions": [{"ship_speed_ms": 7.45, "thrust_req_N": 920_000.0, "shaft_rpm": 84.0, "wake_fraction_eff": 0.31}],
    })
    env_slow = realistic_systems.build_realistic_propulsion_envelope(spec_slow, hull_params={"hydrostatics": {"CB": 0.81}})
    assert env_slow["archetype"] == "merchant_slow_full"
    assert 0.62 <= env_slow["diameter_law"]["D_over_T_applied"] <= 0.71
    assert env_slow["clearances"]["keel_clearance_over_D_min"] >= 0.04
    assert env_slow["mcr_structural_point"]["toc_outer_floor"] == pytest.approx(0.035)

    # 4. Merchant Fast Fine (trial_hulls/cruiser_stern scaled to container feeder / Ro-Pax, C_B = 0.62, Fn = 0.24)
    spec_fast = BladeDesignSpec.from_dict({
        "kind": "fpp",
        "n_propellers": 1,
        "hull_LWL_m": 185.0,
        "hull_BWL_m": 28.0,
        "hull_T_m": 9.8,
        "realistic_envelope_mode": "auto",
        "conditions": [{"ship_speed_ms": 10.2, "thrust_req_N": 1_150_000.0, "shaft_rpm": 104.0, "wake_fraction_eff": 0.22}],
    })
    env_fast = realistic_systems.build_realistic_propulsion_envelope(spec_fast, hull_params={"hydrostatics": {"CB": 0.62}})
    assert env_fast["archetype"] == "merchant_fast_fine"
    assert 0.65 <= env_fast["diameter_law"]["D_over_T_applied"] <= 0.76
    assert 0.68 <= env_fast["mcr_structural_point"]["ae_a0_target"] <= 0.86
    assert env_fast["service_cruise_point"]["max_pressure_pulse_kPa"] <= 1.8

    # 5. Tug / Offshore Workboat (Kort 19A + Bollard Pull)
    spec_tug = BladeDesignSpec.from_dict({
        "kind": "cpp",
        "n_propellers": 2,
        "bollard_mode": True,
        "bollard_pull_req_kN": 750.0,
        "hull_LWL_m": 34.0,
        "hull_BWL_m": 12.6,
        "hull_T_m": 4.2,
        "nozzle": {"enabled": True, "profile": "19A"},
        "realistic_envelope_mode": "auto",
        "conditions": [{"ship_speed_ms": 0.0, "thrust_req_N": 390_000.0, "shaft_rpm": 210.0}],
    })
    env_tug = realistic_systems.build_realistic_propulsion_envelope(spec_tug)
    assert env_tug["archetype"] == "tug_offshore_workboat"
    assert 0.65 <= env_tug["diameter_law"]["D_over_T_applied"] <= 0.78
    assert env_tug["mcr_structural_point"]["toc_outer_floor"] == pytest.approx(0.045)

    # 6. Ice / Polar Vessel (Finnish-Swedish IA Super)
    spec_ice = BladeDesignSpec.from_dict({
        "kind": "cpp",
        "n_propellers": 1,
        "ice_class": "IA_Super",
        "hull_LWL_m": 128.0,
        "hull_BWL_m": 21.5,
        "hull_T_m": 8.2,
        "max_skew_deg": 28.0,
        "realistic_envelope_mode": "auto",
        "conditions": [{"ship_speed_ms": 8.0, "thrust_req_N": 520_000.0, "shaft_rpm": 125.0, "wake_fraction_eff": 0.24}],
    })
    env_ice = realistic_systems.build_realistic_propulsion_envelope(spec_ice)
    assert env_ice["archetype"] == "ice_polar_vessel"
    assert env_ice["service_cruise_point"]["skew_max_deg"] <= 20.0
    assert env_ice["mcr_structural_point"]["toc_outer_floor"] == pytest.approx(0.052)
    assert env_ice["mcr_structural_point"]["t_tip_over_D_floor"] == pytest.approx(0.009)

    # 7. Subsurface / Pumpjet 33
    spec_pj = BladeDesignSpec.from_dict({
        "kind": "fpp",
        "n_propellers": 1,
        "hull_LWL_m": 78.0,
        "hull_BWL_m": 9.2,
        "hull_T_m": 7.8,
        "nozzle": {"enabled": True, "profile": "33_decel"},
        "realistic_envelope_mode": "auto",
        "conditions": [{"ship_speed_ms": 10.3, "thrust_req_N": 210_000.0, "shaft_rpm": 130.0, "shaft_immersion_m": 45.0}],
    })
    env_pj = realistic_systems.build_realistic_propulsion_envelope(spec_pj)
    assert env_pj["archetype"] == "subsurface_pumpjet"
    assert env_pj["service_cruise_point"]["recommended_Z"] >= 5
    assert 0.72 <= env_pj["mcr_structural_point"]["ae_a0_target"] <= 0.88


def test_model_scale_benchmarks_preserve_exact_diameter():
    """Verify DTMB P4119 (0.305 m), Ka 4-70 (0.24 m), and Wigley (0.13 m) preserve model-scale D_m."""
    for d_mod, lwl_mod in ((0.305, 3.05), (0.240, 2.80), (0.130, 3.014)):
        sp = BladeDesignSpec(
            Z=3,
            D_m=d_mod,
            hull_LWL_m=lwl_mod,
            hull_BWL_m=0.3014,
            hull_T_m=0.1884,
            conditions=[OperatingCondition(ship_speed_ms=1.45, thrust_req_N=28.0, shaft_rpm=540.0, shaft_immersion_m=0.15)],
        )
        env = realistic_systems.build_realistic_propulsion_envelope(sp)
        assert env["scale_regime"] == "model_scale"
        assert env["enforced"] is False
        assert env["diameter_law"]["D_applied_m"] == pytest.approx(d_mod)


def test_naval_combatant_5p14m_vs_legacy_4blade_stock_cis_and_mcr_synthesis(tmp_path: Path):
    """Verify end-to-end DTMB 5415 synthesis auto-caps 6.15m -> 5.14m, sizes scantlings/area at 30-kn Flank MCR,
    passes 20-kn Cruise pulse & DNV SILENT-E URN, and achieves realistic ~20.5-24.5 kn Tip-Vortex CIS
    (vs ~12-17 kn on the unadapted 4-blade legacy stock screw, with zero >60 kn unloaded-tip artifact).
    """
    wake_nav = wake_scaling.WakeField3D.twin_screw_parametric(
        w_mean=0.051, hub_ratio=0.30, hand="right", shaft_inclination_deg=4.0,
    )
    res_stealth = design_propeller(
        {
            "kind": "cpp",
            "Z": 5,
            "D_m": 6.15,  # Oversized input D/T=1.0 -> auto-capped to 0.835*T = 5.135m!
            "n_propellers": 2,
            "twin_hand": "outward",
            "shaft_inclination_deg": 4.0,
            "hull_LWL_m": 142.0,
            "hull_BWL_m": 19.06,
            "hull_T_m": 6.15,
            "disk_center_cfd_m": [65.0, 4.65, -5.05],
            "realistic_envelope_mode": "auto",
            "urn_notation": "DNV_SILENT_E",
            "optimize_skew": True,
            "cpp_config": {"mission_profile": "naval_combatant"},
            "conditions": [{
                "name": "calm_trial",
                "ship_speed_ms": 10.2889,
                "thrust_req_N": 269_490.0,
                "shaft_rpm": 90.43,
                "wake_fraction_eff": 0.051,
                "thrust_deduction": 0.033,
                "shaft_immersion_m": 5.05,
            }],
        },
        wake=wake_nav,
        out_dir=tmp_path / "stealth_514",
        export_cad=False,
        write_dossier=True,
    )

    g_st = res_stealth.geometry_running
    assert res_stealth.converged is True
    assert 5.05 <= g_st.D_m <= 5.23
    assert 0.715 <= g_st.expanded_area_ratio <= 0.79
    toc_090 = float(np.interp(0.90, [s.r_over_R for s in g_st.stations], [s.t_over_c for s in g_st.stations]))
    assert toc_090 >= 0.0395

    # 100% Flank MCR structural verification populated & passing
    mcr_v = res_stealth.strength["mcr_structural_verification"]
    assert mcr_v["P_D_mcr_per_shaft_kW"] >= 28_000.0
    assert mcr_v["yield_safety_factor"] >= 1.25
    assert res_stealth.strength["scantlings_passed"] is True

    # Realistic Tip-Vortex CIS (no 106 kn artifact!) + Cruise stealth compliance
    tvi_st = res_stealth.cavitation_urn["tip_vortex_cis"]
    cis_tv_st = float(tvi_st["cis_tip_vortex_kn"])
    assert 19.5 <= cis_tv_st <= 26.5, f"Expected realistic naval stealth tip-vortex CIS, got {cis_tv_st:.2f} kn"
    assert res_stealth.acoustics["dp_1BPF_kPa"] <= 1.80
    assert res_stealth.cavitation_urn["urn"]["compliant"] is True
    assert float(res_stealth.cavitation_urn["urn"]["margin_to_limit_dB"]) >= 0.0

    # Compare against unadapted 4-blade legacy stock propeller at identical D = 5.14 m & operating point
    res_leg = design_propeller(
        {
            "kind": "fpp",
            "Z": 4,
            "D_m": g_st.D_m,
            "hub_ratio": 0.20,
            "n_propellers": 2,
            "twin_hand": "outward",
            "shaft_inclination_deg": 4.0,
            "section_mode": "naca66_mod",
            "max_skew_deg": 8.5,
            "optimize_skew": False,
            "tip_unloading": 0.02,
            "auto_mitigate_cavitation_urn": False,
            "realistic_envelope_mode": "manual_strict",
            "conditions": [{
                "name": "calm_trial",
                "ship_speed_ms": 10.2889,
                "thrust_req_N": 269_490.0,
                "shaft_rpm": 124.0,
                "wake_fraction_eff": 0.051,
                "thrust_deduction": 0.033,
                "shaft_immersion_m": 5.05,
            }],
        },
        wake=wake_nav,
        export_cad=False,
        write_dossier=False,
    )
    cis_tv_leg = float(res_leg.cavitation_urn["tip_vortex_cis"]["cis_tip_vortex_kn"])
    assert 11.0 <= cis_tv_leg <= 18.0, f"Expected legacy 4-blade stock CIS ~13-16 kn, got {cis_tv_leg:.2f} kn"
    assert cis_tv_st > cis_tv_leg + 3.5


def test_ice_polar_ia_super_enforces_skew_and_tip_thickness():
    """Verify ice_polar_vessel enforces skew <= 20 deg, outer t/c >= 0.052, and t_tip/D >= 0.009."""
    res_ice = design_propeller(
        {
            "kind": "cpp",
            "Z": 4,
            "ice_class": "IA_Super",
            "hull_LWL_m": 125.0,
            "hull_BWL_m": 21.0,
            "hull_T_m": 8.0,
            "max_skew_deg": 32.0,
            "realistic_envelope_mode": "auto",
            "conditions": [{
                "ship_speed_ms": 7.7,
                "thrust_req_N": 480_000.0,
                "shaft_rpm": 128.0,
                "wake_fraction_eff": 0.24,
                "shaft_immersion_m": 5.2,
            }],
        },
        export_cad=False,
        write_dossier=False,
    )
    g = res_ice.geometry_running
    assert res_ice.realistic_envelope["archetype"] == "ice_polar_vessel"
    assert abs(g.skew_tip_deg) <= 20.5
    xr = np.array([s.r_over_R for s in g.stations], dtype=float)
    toc = np.array([s.t_over_c for s in g.stations], dtype=float)
    assert float(np.interp(0.90, xr, toc)) >= 0.0515
    assert g.stations[-1].t_max_m / g.D_m >= 0.0089
    assert res_ice.strength["scantlings_passed"] is True
