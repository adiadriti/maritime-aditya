"""End-to-end integration tests for the complete ``hullres.blade`` v0.21.0 pipeline, CLI, CPP seam, and Qt/PyVista GUI."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from hullres.blade import cfd_openwater, design_propeller
from hullres.blade.__main__ import main as blade_cli_main
from hullres.blade.cad import read_and_validate_step


def test_end_to_end_fpp_wake_adapted_synthesis_cad_cmm_and_dossier(tmp_path: Path):
    spec_dict = {
        "kind": "fpp",
        "Z": 5,
        "D_m": 4.80,
        "hub_ratio": 0.18,
        "hand": "right",
        "material": "Cu3_NAB",
        "class_society": "DNV+ABS",
        "ice_class": "IB",
        "iso_class": "S",
        "section_mode": "inverse_eppler",
        "max_skew_deg": 28.0,
        "optimize_skew": True,
        "tip_unloading": 0.14,
        "max_pressure_pulse_kPa": 3.0,
        "conditions": [{
            "name": "mcr_trial",
            "ship_speed_ms": 9.2,
            "thrust_req_N": 380_000.0,
            "shaft_rpm": 118.0,
            "wake_fraction_eff": 0.26,
            "thrust_deduction": 0.18,
            "shaft_immersion_m": 5.4,
        }],
    }
    out_dir = tmp_path / "fpp_run"
    res = design_propeller(spec_dict, out_dir=out_dir, export_cad=True, write_dossier=True)

    assert res.converged
    assert res.strength["class_compliant"]
    assert res.strength["fatigue_safety_factor"] > 1.2
    assert res.strength["max_von_mises_MPa"] > 5.0
    assert res.geometry_unloaded is not None
    assert res.geometry_unloaded.is_unloaded_manufacturing

    # 3D Morino BEM thrust must match required 380 kN closely after 3D pitch trim!
    assert abs(res.bem3d_steady["T_N"] - 380_000.0) / 380_000.0 < 0.035
    assert 0.50 < res.bem3d_steady["eta_0"] < 0.85

    # Verify all CAD, CMM, and Dossier artifacts exist and STEP files are BRepCheck_Analyzer valid!
    for key in (
        "running_step", "manufacturing_unloaded_step", "periodic_sector_step",
        "mesh_stl", "fields_vtp", "offsets_xlsx", "cmm_csv", "drawing_png", "diagnostics_png", "pdf", "html", "json",
    ):
        assert key in res.cad_files, f"Missing expected output artifact '{key}'"
        assert Path(res.cad_files[key]).is_file(), f"Artifact file missing on disk: {res.cad_files[key]}"

    _, valid_run = read_and_validate_step(res.cad_files["running_step"])
    _, valid_unl = read_and_validate_step(res.cad_files["manufacturing_unloaded_step"])
    assert valid_run is True
    assert valid_unl is True

    # Also verify PyFluent 3D 1/Z periodic domain STEP builds cleanly around the Periodic/Running rotor!
    dom_info = cfd_openwater.build_openwater_domain_cad(
        res.cad_files["running_step"],
        res.geometry_running,
        out_dir / "openwater_periodic_domain.step",
        cfd_openwater.OpenWaterCFDConfig(mode="periodic"),
    )
    assert Path(dom_info["domain_step"]).is_file()
    assert dom_info["brep_valid"] is True


def test_cpp_spherical_hub_spindle_seam_and_cli_entrypoint(tmp_path: Path):
    run_dir = tmp_path / "mock_hull_run"
    (run_dir / "post").mkdir(parents=True)
    (run_dir / "post" / "resistance_results.json").write_text(json.dumps({
        "full_ship": {"speed": 7.5, "R_total": 120000.0, "C_T": 3.5e-3, "C_F_ittc57": 1.8e-3, "one_plus_k": 1.16, "length": 85.0, "wetted_area": 1450.0, "re": 5.5e8},
    }), encoding="utf-8")

    rc = blade_cli_main([str(run_dir), "--kind", "cpp", "--blades", "4", "--diameter", "3.4", "--rpm", "165", "--no-cad"])
    assert rc == 0
    res_json = run_dir / "blade_design" / "propeller_design_result.json"
    assert res_json.is_file()
    data = json.loads(res_json.read_text(encoding="utf-8"))
    assert data["geometry_running"]["kind"] == "cpp"
    assert np.isfinite(data["bem3d_steady"]["Q_spindle_hydro_Nm"])
    assert np.isfinite(data["strength"]["Q_spindle_centrifugal_Nm"])
    ma = data["strength"]["mount_assessment"]
    assert ma["mount_kind"] == "cpp_bolted_palm"
    assert "palm_collision" in ma and "palm_fits_without_overhang" in ma["palm_collision"]
    assert data["bem3d_steady"]["KT"] > 0.10


def test_gui_blade_design_panel_and_3d_viewport_rotor_preview(tmp_path: Path):
    os.environ.setdefault("QT_API", "pyside6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("qtpy.QtWidgets")
    from qtpy import QtWidgets

    from hullres_gui.state import Project, defaults
    from hullres_gui.window import PAGES, MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    prj = Project(defaults._load_default_config(), tmp_path)
    win = MainWindow(prj)
    try:
        win.nav.setCurrentRow(PAGES.index("Blade design"))
        app.processEvents()
        panel = win.p_blade
        panel.z_combo.setCurrentIndex(panel.z_combo.findData(4))
        panel.d_spin.setValue(3.6)
        panel.vs_spin.setValue(8.0)
        panel.thrust_spin.setValue(160.0)
        panel.rpm_spin.setValue(135.0)
        panel.sobol_spin.setValue(10)
        panel.tsearch_spin.setValue(2)
        res = panel.run_design_sync(export_cad=False)
        app.processEvents()

        assert res is not None and res.converged
        assert panel.kpi_table.rowCount() >= 12
        assert panel.rad_table.rowCount() >= 10
        assert len(getattr(win.viewport, "_blade_rotor_actors", [])) >= 2

        # Exercise scalar field switching and live CPP spindle rotation slider in 3D viewport!
        panel.scalar_combo.setCurrentIndex(panel.scalar_combo.findData("von Mises [MPa]"))
        panel.spindle_slider.setValue(120)  # +12.0 deg live SO(3) spindle pitch rotation!
        panel.unloaded_cb.setChecked(True)
        app.processEvents()
        assert len(getattr(win.viewport, "_blade_rotor_actors", [])) >= 2
    finally:
        win.close()
