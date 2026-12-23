"""BD-16: End-to-End Stage-2 Integration & GUI Suite — Two-Way RANS-BEM Coupling,
Controllable-Pitch Propeller (Combinator + Multi-Mode + 3D Collision + Palm Bolts + Servo),
Non-Linear Coupled Sheet-Cavity BEM + Erosion (ERI) + TVI/CIS + Broadband URN,
Multi-Fidelity Co-Kriging (3D BEM + Viscous RANS), Fillet-Resolved Transient Tet10 FEM,
and Appended Kort Nozzles (19A) + ESDs (PBCF / Pre-Swirl Stator).
"""

from __future__ import annotations

from pathlib import Path

from hullres.blade import cad, design_propeller


def test_stage2_cpp_rans_bem_cokriging_urn_and_esd_pipeline(tmp_path: Path):
    """Verify full end-to-end CPP + Two-Way RANS-BEM + Co-Kriging + Sheet-Cavity/URN + Fillet FEM + ESD synthesis."""
    spec = {
        "kind": "cpp",
        "Z": 4,
        "D_m": 3.80,
        "hub_ratio": 0.27,
        "material": "Cu3_NAB",
        "class_society": "DNV+ABS",
        "max_skew_deg": 24.0,
        "optimize_skew": True,
        "enable_rans_bem_coupling": True,
        "rans_bem_coupling_iters": 3,
        "enable_nonlinear_cavity_urn": True,
        "urn_notation": "DNV_SILENT_E",
        "esd": {
            "pbcf_enabled": True,
            "pss_enabled": True,
            "pss_n_blades": 4,
        },
        "cpp_config": {
            "optimize_combinator": True,
            "simultaneous_multimode": True,
            "pitch_min_deg": -24.0,
            "pitch_max_deg": 18.0,
            "reversal_time_s": 15.0,
        },
        "multifidelity": {
            "enabled": True,
            "n_lf_samples": 8,
            "n_hf_init": 3,
            "n_hf_infill": 1,
            "hf_mode": "rans_calibrated_viscous",
        },
        "conditions": [
            {
                "name": "transit_100",
                "weight": 0.55,
                "ship_speed_ms": 8.5,
                "thrust_req_N": 220_000.0,
                "shaft_rpm": 145.0,
                "wake_fraction_eff": 0.22,
                "thrust_deduction": 0.16,
                "shaft_immersion_m": 4.6,
            },
            {
                "name": "eco_cruise_75",
                "weight": 0.45,
                "ship_speed_ms": 6.4,
                "thrust_req_N": 125_000.0,
                "shaft_rpm": 145.0,
                "wake_fraction_eff": 0.23,
                "thrust_deduction": 0.16,
                "shaft_immersion_m": 4.6,
            },
        ],
    }

    res = design_propeller(spec, out_dir=tmp_path, export_cad=True, write_dossier=True, max_coupled_iters=2)
    assert res.converged is True

    # 1. Multi-Fidelity Co-Kriging
    assert res.multifidelity.get("enabled") is True
    assert res.multifidelity["n_hf_evaluated"] >= 4
    assert "multifidelity_png" in res.cad_files and Path(res.cad_files["multifidelity_png"]).is_file()

    # 2. Two-Way RANS-BEM Coupling
    assert res.rans_bem_coupling.get("enabled") is True
    assert 0.90 <= res.rans_bem_coupling["eta_R"] <= 1.10
    assert res.rans_bem_coupling["eta_D"] > 0.45
    assert "bem_Fx" in res.rans_bem_coupling["fluent_expressions"]

    # 3. CPP Combinator, Multi-Mode, 3D Collision, Palm Bolts & Hydraulic Servo
    assert res.cpp_combinator.get("enabled") is True
    assert res.cpp_combinator["combinator"]["weighted_fuel_saving_kg_h"] >= 0.0
    assert "min_gap_over_sweep_mm" in res.cpp_combinator["collision_palm"]
    assert res.cpp_combinator["collision_palm"]["palm_bolts"]["SF_bolt"] > 1.2
    assert res.cpp_combinator["servo"]["D_piston_m"] > 0.05
    assert res.cpp_combinator["servo"]["hpu_motor_power_kW"] > 0.1

    # 4. Coupled Sheet-Cavity BEM, 3-Zone Erosion (ERI), 4-Mechanism CIS & 29-Band URN
    assert "sheet_cavity_bem" in res.cavitation_urn
    assert res.cavitation_urn["erosion"]["erosion_risk_index"] >= 0.0
    assert res.cavitation_urn["tip_vortex_cis"]["cis_overall_kn"] > 2.0
    assert len(res.cavitation_urn["urn"]["f_center_hz"]) == 29
    assert res.cavitation_urn["urn"]["oaspl_dB_re_1uPa_1m"] > 90.0

    # 5. Fillet-Resolved Transient Tet10 FEM & ESD STEP Export
    ft = res.strength["fillet_transient_fem"]
    assert ft["Kt_fillet"] > 1.05
    assert ft["transient_fatigue_sf"] > 0.5
    assert res.nozzle_esd["esd"]["power_saving_pct"] > 0.5
    assert "esd_appendages_step" in res.cad_files
    _, ok_esd = cad.read_and_validate_step(res.cad_files["esd_appendages_step"])
    assert ok_esd is True
    assert Path(res.cad_files["html"]).is_file()


def test_stage2_ducted_kort_nozzle_19a_pipeline_and_step(tmp_path: Path):
    """Verify coupled Kort Nozzle 19A synthesis, Kaplan tip adaptation, and BRep-valid STEP export."""
    spec = {
        "kind": "fpp",
        "Z": 4,
        "D_m": 2.80,
        "hub_ratio": 0.19,
        "nozzle": {"enabled": True, "profile": "19A", "length_over_D": 0.50, "tip_gap_over_D": 0.008},
        "conditions": [
            {
                "name": "heavy_tow",
                "ship_speed_ms": 4.2,
                "thrust_req_N": 320_000.0,
                "shaft_rpm": 185.0,
                "wake_fraction_eff": 0.20,
                "thrust_deduction": 0.14,
                "shaft_immersion_m": 3.5,
            }
        ],
    }
    res = design_propeller(spec, out_dir=tmp_path, export_cad=True, write_dossier=False, max_coupled_iters=2)
    nz = res.nozzle_esd.get("nozzle") or {}
    assert nz.get("enabled") is True
    assert nz["T_nozzle_N"] > 0.15 * nz["T_total_N"]
    assert "kort_nozzle_step" in res.cad_files
    _, valid_noz = cad.read_and_validate_step(res.cad_files["kort_nozzle_step"])
    assert valid_noz is True


def test_gui_blade_panel_stage2_controls_and_spec_serialization():
    """Verify BladeDesignPanel Stage-2 widgets (CPP, Co-Kriging, RANS-BEM, Nozzle 19A, PBCF/PSS, URN) serialize cleanly."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtWidgets

    from hullres_gui import app as gui
    from hullres_gui.panels.blade_design import BladeDesignPanel
    from hullres_gui.state import _load_default_config

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    root = Path(__file__).resolve().parents[2]
    prj = gui.Project(_load_default_config(root), root)
    panel = BladeDesignPanel(prj)

    panel.kind_combo.setCurrentIndex(panel.kind_combo.findData("cpp"))
    panel.opt_mode_combo.setCurrentIndex(panel.opt_mode_combo.findData("multifidelity_cokriging"))
    panel.nozzle_combo.setCurrentIndex(panel.nozzle_combo.findData("19A"))
    panel.pbcf_cb.setChecked(True)
    panel.pss_cb.setChecked(True)
    panel.rans_bem_cb.setChecked(True)
    panel.urn_combo.setCurrentIndex(panel.urn_combo.findData("DNV_SILENT_R"))
    app.processEvents()

    sd = panel.build_spec_dict()
    assert sd["kind"] == "cpp"
    assert sd["multifidelity"]["enabled"] is True
    assert sd["nozzle"]["enabled"] is True and sd["nozzle"]["profile"] == "19A"
    assert sd["esd"]["pbcf_enabled"] is True and sd["esd"]["pss_enabled"] is True
    assert sd["enable_rans_bem_coupling"] is True
    assert sd["urn_notation"] == "DNV_SILENT_R"
    prj.cleanup()
