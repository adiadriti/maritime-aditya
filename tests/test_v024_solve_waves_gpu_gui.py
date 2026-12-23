"""Unit tests for v0.24 SolvePanel GPU toggle, Open-Channel Stokes/JONSWAP wave controls,
and DomainPanel / TowTankPanel synthesized 3D blade self-propulsion integration."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
import yaml

qtw = pytest.importorskip("qtpy.QtWidgets")
pytest.importorskip("trimesh")

ROOT = Path(__file__).resolve().parents[1]
_APP: list = []


def _app():
    if not _APP:
        _APP.append(qtw.QApplication.instance() or qtw.QApplication([]))
    return _APP[0]


def _make_project(tmp_path: Path):
    _app()
    from hullres_gui.state import Project

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["work_dir"] = str(tmp_path / "wigley_v024")
    cfg["database"]["path"] = str(tmp_path / "index.sqlite")
    return Project(cfg, ROOT, None)


def test_solve_panel_gpu_toggle_round_trip(tmp_path, monkeypatch):
    prj = _make_project(tmp_path)
    from hullres_gui.panels import solve as solve_mod
    from hullres_gui.panels.solve import SolvePanel

    class _FakeGpuMod:
        @staticmethod
        def detect_nvidia_gpu():
            return {
                "available": True,
                "count": 1,
                "name": "NVIDIA GeForce RTX 5070",
                "vram_mib": 12288,
                "driver": "572.16",
                "label": "NVIDIA GeForce RTX 5070 · 12 GB",
            }

    monkeypatch.setattr(solve_mod, "gpu_mod", _FakeGpuMod)
    panel = SolvePanel(prj)

    # Default off -> RTX GPU READY
    assert panel.gpu_cb.isChecked() is False
    assert bool(prj.cfg["solver"].get("gpu", False)) is False
    assert "READY" in panel.gpu_pill.text()
    assert "RTX 5070" in panel.gpu_status_lab.text() and "12 GB" in panel.gpu_status_lab.text()

    # Toggle GPU ON via UI -> writes solver.gpu = True without feedback loops
    events = []
    prj.changed.connect(events.append)
    panel.gpu_cb.setChecked(True)
    assert prj.cfg["solver"]["gpu"] is True
    assert panel.gpu_pill.text() == "GPU ON"
    assert events == ["config"]

    # Mutate config externally -> refresh updates checkbox and pill cleanly
    prj.cfg["solver"]["gpu"] = False
    prj.touch("config")
    assert panel.gpu_cb.isChecked() is False
    assert "READY" in panel.gpu_pill.text()

    # Fallback when no NVIDIA GPU is present
    class _NoGpuMod:
        @staticmethod
        def detect_nvidia_gpu():
            return {
                "available": False,
                "count": 0,
                "name": "",
                "vram_mib": 0,
                "driver": "",
                "label": "No NVIDIA GPU detected",
            }

    monkeypatch.setattr(solve_mod, "gpu_mod", _NoGpuMod)
    panel.refresh("config")
    assert panel.gpu_pill.text() == "CPU MPI"


def test_solve_panel_waves_controls_and_stawave2_live_summary(tmp_path):
    prj = _make_project(tmp_path)
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))
    from hullres_gui.panels.solve import SolvePanel

    panel = SolvePanel(prj)
    assert panel.waves_on.isChecked() is False
    assert "Calm water" in panel.wave_summary_lab.text()
    assert not panel.wave_spec.isEnabled()

    # Enable Open-Channel regular Stokes-5 head waves
    panel.waves_on.setChecked(True)
    wcfg = prj.cfg["waves"]
    assert wcfg["enabled"] is True
    assert wcfg["spectrum"] == "regular_stokes5"
    assert panel.wave_spec.isEnabled() is True
    assert panel.wave_gamma.isEnabled() is False
    assert panel.wave_ncomp.isEnabled() is False

    panel.wave_h.setValue(0.08)
    panel.wave_t.setValue(1.40)
    panel.wave_dir.setValue(180.0)
    assert wcfg["wave_height_m"] == pytest.approx(0.08)
    assert wcfg["wave_period_s"] == pytest.approx(1.40)
    assert wcfg["heading_deg"] == pytest.approx(180.0)

    summary_reg = panel.wave_summary_lab.text()
    assert "λ =" in summary_reg
    assert "H/λ =" in summary_reg
    assert "f_e =" in summary_reg
    assert "STAWAVE-2" in summary_reg and "R_AW =" in summary_reg

    # Switch to irregular JONSWAP sea state -> gamma and n_components both enabled
    idx_js = panel.wave_spec.findData("irregular_jonswap")
    assert idx_js >= 0
    panel.wave_spec.setCurrentIndex(idx_js)
    assert wcfg["spectrum"] == "irregular_jonswap"
    assert panel.wave_gamma.isEnabled() is True
    assert panel.wave_ncomp.isEnabled() is True

    panel.wave_gamma.setValue(4.2)
    panel.wave_ncomp.setValue(32)
    idx_ship = panel.wave_scale.findData("ship")
    panel.wave_scale.setCurrentIndex(idx_ship)
    assert wcfg["gamma"] == pytest.approx(4.2)
    assert wcfg["n_components"] == 32
    assert wcfg["at_scale"] == "ship"

    # Switch to Pierson-Moskowitz -> gamma disabled, n_components stays enabled
    idx_pm = panel.wave_spec.findData("irregular_pm")
    panel.wave_spec.setCurrentIndex(idx_pm)
    assert wcfg["spectrum"] == "irregular_pm"
    assert panel.wave_gamma.isEnabled() is False
    assert panel.wave_ncomp.isEnabled() is True

    # Reverse sync from config dict -> widgets update without emitting extra config touches
    touches = []
    prj.changed.connect(touches.append)
    prj.cfg["waves"] = {
        "enabled": True,
        "spectrum": "irregular_jonswap",
        "wave_height_m": 0.12,
        "wave_period_s": 1.65,
        "heading_deg": 165.0,
        "gamma": 3.5,
        "n_components": 28,
        "at_scale": "model",
    }
    panel.refresh("config")
    assert touches == []
    assert panel.waves_on.isChecked() is True
    assert panel.wave_spec.currentData() == "irregular_jonswap"
    assert panel.wave_scale.currentData() == "model"
    assert panel.wave_h.value() == pytest.approx(0.12)
    assert panel.wave_t.value() == pytest.approx(1.65)
    assert panel.wave_dir.value() == pytest.approx(165.0)
    assert panel.wave_gamma.value() == pytest.approx(3.5)
    assert panel.wave_ncomp.value() == 28


def test_domain_and_tow_tank_synthesized_blade_round_trip(tmp_path):
    prj = _make_project(tmp_path)
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))
    from hullres_gui.panels.domain import DomainPanel
    from hullres_gui.panels.tow_tank import TowTankPanel

    dom = DomainPanel(prj)
    tank_panel = TowTankPanel(prj)

    assert dom.sp_mode_combo.currentData() == "none"
    assert "towed bare hull" in dom.synth_status_lab.text().lower()

    # Selecting "synthesized_blade" in DomainPanel sets disk + powering.propeller_update + open_water.source
    idx_sb = dom.sp_mode_combo.findData("synthesized_blade")
    assert idx_sb >= 0
    dom.sp_mode_combo.setCurrentIndex(idx_sb)
    assert prj.cfg["propeller"]["model"] == "disk"
    assert prj.cfg["powering"]["propeller_update"] == "synthesized_blade"
    assert prj.cfg["propeller"]["open_water"]["source"] == "synthesized_blade"

    # Missing file gives clean status message without raising
    prj.cfg["propeller"]["model"] = "none"
    prj.touch("propeller")
    assert dom.sp_mode_combo.currentData() == "none"
    assert dom._load_synthesized_blade_into_vof() is None
    assert "not found" in dom.synth_status_lab.text().lower()

    # Write a realistic propeller_design_result.json into <work_dir>/blade_design/
    blade_dir = Path(prj.cfg["work_dir"]) / "blade_design"
    blade_dir.mkdir(parents=True, exist_ok=True)
    res_json = {
        "spec": {"Z": 5, "D_m": 0.145, "hub_ratio": 0.19, "hand": "right"},
        "geometry_running": {
            "Z": 5,
            "D_m": 0.145,
            "hub_ratio": 0.19,
            "summary": {
                "Z": 5,
                "D_m": 0.145,
                "hub_ratio": 0.19,
                "AE_A0": 0.612,
                "P_D_07": 0.985,
            },
            "stations": [
                {"r_over_R": 0.25, "gamma_m2s": 0.015},
                {"r_over_R": 0.50, "gamma_m2s": 0.032},
                {"r_over_R": 0.70, "gamma_m2s": 0.038},
                {"r_over_R": 0.90, "gamma_m2s": 0.021},
                {"r_over_R": 0.98, "gamma_m2s": 0.005},
            ],
        },
        "bem3d_steady": {
            "eta_0": 0.684,
            "open_water_curve": {
                "J": [0.1, 0.3, 0.5, 0.7, 0.9, 1.05],
                "KT": [0.46, 0.38, 0.29, 0.19, 0.09, -0.01],
                "KQ": [0.066, 0.056, 0.045, 0.033, 0.020, 0.009],
            },
        },
    }
    (blade_dir / "propeller_design_result.json").write_text(json.dumps(res_json), encoding="utf-8")

    # Click Load synthesized 3D blade from run -> injects config and updates status labels + TowTankPanel
    dom.use_synth_btn.click()
    assert prj.cfg["propeller"]["model"] == "disk"
    assert prj.cfg["powering"]["propeller_update"] == "synthesized_blade"
    assert prj.cfg["propeller"]["open_water"]["source"] == "synthesized_blade"
    assert prj.cfg["propeller"]["hub_ratio"] == pytest.approx(0.19)
    assert isinstance(prj.cfg["propeller"]["open_water"].get("synthesized_summary"), dict)
    assert dom.sp_mode_combo.currentData() == "synthesized_blade"

    status_txt = dom.synth_status_lab.text()
    for token in ("Z = 5", "0.145", "0.612", "0.985", "0.684"):
        assert token in status_txt, status_txt

    # Verify TowTankPanel / TowTankTreeMixin synchronization & summary display
    assert "Z = 5" in tank_panel.kind_lab.text() and "0.684" in tank_panel.kind_lab.text()
    kv_keys = [tank_panel.values.item(r, 0).text() for r in range(tank_panel.values.rowCount())]
    assert "Synthesized 3D blade" in kv_keys

    # Verify _prop_set in TowTankTreeMixin keeps propeller.open_water.source synchronized
    prj.cfg["propeller"]["open_water"]["source"] = "bseries"
    tank_panel._prop_set("powering.propeller_update", "synthesized_blade")
    assert prj.cfg["propeller"]["open_water"]["source"] == "synthesized_blade"
