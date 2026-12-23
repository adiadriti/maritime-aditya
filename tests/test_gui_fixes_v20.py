"""Regression tests for v2.0 GUI fixes:
1. Relative-hull project save & reopen preserving draft, KG, LCG, custom BOIs, and manual propeller placement (P0-1).
2. Default startup config_path=None protecting ROOT/config.yaml + OneDrive-safe default_project_root (P0-2).
3. TowTankPanel <-> WaterlinePanel speed round-trip at scale_ratio=25, at_scale="ship" without ÷√λ shrinking (P1-1).
4. RUN ALL / RUN EVERYTHING stage routing through run_hull_resistance.default_stages (P1-2).
5. Viewport scalar-bar registry non-overlap, wake scalar-bar hide, waterline plane gating, and clear_all() (P1-4).
6. 1280×720 High-DPI window layout fit, Nav compact rail + scroll, QSS chevron PNGs, progress/log polish, WheelGuard (P1-5, P1-6, WP-4).
7. cruiser_stern.step multi-shell/seam healing and MainWindow.check_hull passing, plus modular panels_run split & async workers (WP-5, WP-7).
"""

from __future__ import annotations

import math
import shutil
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml

qtw = pytest.importorskip("qtpy.QtWidgets")
pytest.importorskip("trimesh")
from qtpy import QtCore, QtGui  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CRUISER_STEP = ROOT.parent / "trial_hulls" / "cruiser_stern.step"
_APP = []


def _app():
    if not _APP:
        app = qtw.QApplication.instance() or qtw.QApplication([])
        from hullres_gui import theme

        theme.apply(app)
        _APP.append(app)
    return _APP[0]


def _make_project(tmp_path: Path, config_path: Path | None = None):
    _app()
    from hullres_gui.state import Project, _load_default_config

    cfg = _load_default_config(ROOT)
    cfg["work_dir"] = str(tmp_path / "work")
    cfg["database"]["path"] = str(tmp_path / "index.sqlite")
    return Project(cfg, ROOT, config_path)


# ==========================================================================================
# 1. Relative-hull project save & reopen preserving all user settings (P0-1)
# ==========================================================================================
def test_relative_hull_save_and_reopen_preserves_state(tmp_path):
    prj_dir = tmp_path / "vessel_proj"
    hulls_dir = prj_dir / "hulls"
    hulls_dir.mkdir(parents=True)
    hull_copy = hulls_dir / "transom_half.stl"
    shutil.copy2(ROOT / "examples" / "transom" / "transom_half.stl", hull_copy)

    yaml_path = prj_dir / "vessel.yaml"
    prj = _make_project(tmp_path, yaml_path)
    prj.load_hull(hull_copy)
    prj.cfg["hull"]["file"] = "hulls/transom_half.stl"

    # Customize waterline, stability, BOIs, and manual propeller coordinates
    prj.set_draft(0.215)
    prj.cfg["waterline"]["lpp"] = 2.95
    prj.set_stability("kg", 0.145)
    prj.set_stability("lcg", -0.025)
    prj.set_stability("tcg", 0.012)
    prj.set_stability("tow_height", 0.165)
    cyl = prj.add_boi("cylinder")
    cyl.radius = 0.33
    cyl.size_mesh = 0.018
    prj.set_propeller(enabled=True, x=1.35, y=0.0, z=-0.125, diameter=0.11, hub_ratio=0.20)
    saved = prj.save(yaml_path)
    assert saved == yaml_path.resolve()

    # Re-open into a fresh Project (simulating File -> Open project from another working directory)
    prj2 = _make_project(tmp_path / "other", None)
    prj2.open(saved)
    try:
        assert prj2.hull is not None and Path(prj2.hull.path).resolve() == hull_copy.resolve()
        assert prj2.draft == pytest.approx(0.215, abs=1e-4)
        assert prj2.cfg["waterline"]["lpp"] == pytest.approx(2.95)
        st = prj2.cfg["stability"]
        assert st["kg"] == pytest.approx(0.145)
        assert st["lcg"] == pytest.approx(-0.025)
        assert st["tcg"] == pytest.approx(0.012)
        assert st["tow_height"] == pytest.approx(0.165)
        cyl2 = next((b for b in prj2.bois if b.shape == "cylinder"), None)
        assert cyl2 is not None and cyl2.radius == pytest.approx(0.33) and cyl2.size_mesh == pytest.approx(0.018)
        pc = prj2.propeller_cfg()
        assert pc["placement"] == "absolute"
        assert pc["x"] == pytest.approx(1.35) and pc["z"] == pytest.approx(-0.125) and pc["diameter"] == pytest.approx(0.11)
        disk = prj2.propeller_disk()
        assert disk is not None and (disk.x, disk.z, disk.diameter) == pytest.approx((1.35, -0.125, 0.11))
    finally:
        prj.cleanup()
        prj2.cleanup()


def test_displacement_mode_preserved_in_to_cfg(tmp_path):
    prj = _make_project(tmp_path, tmp_path / "disp_proj.yaml")
    try:
        prj.load_hull(ROOT / "examples" / "wigley" / "wigley_half.stl")
        assert prj.set_displacement(0.080) is True
        wl_out = prj.to_cfg()["waterline"]
        assert wl_out["displacement_t"] == pytest.approx(0.080, rel=1e-3)
        assert wl_out["draft"] is None
    finally:
        prj.cleanup()


# ==========================================================================================
# 2. Default startup config_path=None & ROOT/config.yaml protection (P0-2)
# ==========================================================================================
def test_save_protection_against_clobbering_root_config(tmp_path, monkeypatch):
    _app()
    from hullres_gui.app import MainWindow
    from hullres_gui.dialogs import default_project_root

    orig_bytes = (ROOT / "config.yaml").read_bytes()
    prj_none = _make_project(tmp_path, None)
    prj_root = _make_project(tmp_path, ROOT / "config.yaml")
    try:
        with pytest.raises(ValueError, match="No project file set"):
            prj_none.save()
        with pytest.raises(ValueError, match="Refusing to overwrite default configuration"):
            prj_root.save()
        assert (ROOT / "config.yaml").read_bytes() == orig_bytes

        # MainWindow.save_project routes both unsaved and default-config projects to save_project_as()
        win = MainWindow(prj_root)
        win.interactive = False
        target_save = tmp_path / "user_saved.yaml"
        monkeypatch.setattr(qtw.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target_save), "YAML (*.yaml)"))
        out = win.save_project()
        assert out == target_save.resolve() and target_save.is_file()
        assert prj_root.config_path == target_save.resolve()
        assert (ROOT / "config.yaml").read_bytes() == orig_bytes
        win.close()

        # OneDrive detection in default_project_root
        fake_local = tmp_path / "LocalAppData"
        monkeypatch.setenv("LOCALAPPDATA", str(fake_local))
        with patch("hullres_gui.dialogs._settings") as mock_settings, patch(
            "hullres_gui.dialogs.QtCore.QStandardPaths.writableLocation",
            return_value=r"C:\Users\Test\OneDrive\Documents",
        ):
            mock_settings.return_value.value.return_value = ""
            p_root = default_project_root()
            assert "onedrive" not in str(p_root).lower()
            assert p_root == fake_local / "hullres" / "projects"
    finally:
        prj_none.cleanup()
        prj_root.cleanup()


def test_main_startup_config_path_handling(tmp_path, monkeypatch):
    _app()
    from hullres_gui import app as gui_app

    captured = []

    class DummyWin:
        def __init__(self, prj):
            self.prj = prj
            self._report_worker = None
            captured.append(prj)

        def show(self):
            pass

        def load_hull(self, path):
            pass

        def _title(self):
            pass

        def start_dialog(self):
            pass

    monkeypatch.setattr(gui_app, "MainWindow", DummyWin)
    monkeypatch.setattr(qtw.QApplication, "exec", lambda self=None: 0)

    # 1) Default launch without explicit project -> config_path is None
    rc = gui_app.main(["--no-start-dialog", "--no-hull"])
    assert rc == 0 and captured[-1].config_path is None

    # 2) Explicit --config <temp.yaml> -> config_path is set to temp.yaml
    user_yaml = tmp_path / "custom_proj.yaml"
    user_yaml.write_text("project_name: scripted_custom\n", encoding="utf-8")
    rc2 = gui_app.main(["--config", str(user_yaml), "--no-start-dialog", "--no-hull"])
    assert rc2 == 0 and captured[-1].config_path == user_yaml.resolve()


# ==========================================================================================
# 3. Ship-scale speed round-trip without ÷√λ shrinking (P1-1)
# ==========================================================================================
def test_ship_scale_speed_round_trip_never_shrinks(tmp_path):
    prj = _make_project(tmp_path)
    try:
        prj.load_hull(ROOT / "examples" / "wigley" / "wigley_half.stl")
        prj.cfg["hull"]["scale_ratio"] = 25.0
        prj.cfg["speed"] = {"speed_ms": 15.0, "speed_knots": None, "froude": None, "at_scale": "ship"}

        from hullres_gui.panels_quick import QuickStartPanel
        from hullres_gui.panels_setup import WaterlinePanel

        qp = QuickStartPanel(prj)
        wl = WaterlinePanel(prj)

        assert prj.given_speed_ms == pytest.approx(15.0, rel=1e-6)
        assert prj.speed_ms == pytest.approx(3.0, rel=1e-6)  # 15 / sqrt(25)
        assert wl.speed_spin.value() == pytest.approx(15.0, rel=1e-6)
        assert qp.speed.value() == pytest.approx(15.0, rel=1e-6)

        # Simulate repeated panel refreshes and unit conversions (m/s -> kn -> Fn -> m/s)
        for _ in range(3):
            wl.refresh("speed")
            qp.refresh("speed")
            wl.speed_unit.setCurrentText("kn")
            qp.refresh("speed")
            wl.speed_unit.setCurrentText("Fn")
            qp.refresh("speed")
            wl.speed_unit.setCurrentText("m/s")
            qp.refresh("speed")

        assert prj.given_speed_ms == pytest.approx(15.0, rel=1e-4)
        assert prj.speed_ms == pytest.approx(3.0, rel=1e-4)
        assert wl.speed_spin.value() == pytest.approx(15.0, rel=1e-4)

        # Seeding resistance curve on TowTankPanel seeds from given_speed_ms (15 m/s), not model 3 m/s
        qp._curve_toggled(True)
        sw = prj.sweep_cfg()
        assert sw["speed_min"] == pytest.approx(0.6 * 15.0, rel=1e-3)
        assert sw["speed_max"] == pytest.approx(1.1 * 15.0, rel=1e-3)
    finally:
        prj.cleanup()


# ==========================================================================================
# 4. RUN ALL & SolvePanel RUN EVERYTHING stage routing (P1-2)
# ==========================================================================================
def test_run_all_stage_routing_follows_default_stages(tmp_path):
    _app()
    from hullres_gui.app import MainWindow
    from hullres_gui.panels_solve import SolvePanel

    prj = _make_project(tmp_path)
    try:
        prj.load_hull(ROOT / "examples" / "wigley" / "wigley_half.stl")
        win = MainWindow(prj)
        win.interactive = False
        seen = []
        win.run_stages = lambda stages: seen.append(list(stages))

        # Default single run
        win.run_all()
        assert seen[-1] == ["hydro", "check", "geometry", "mesh", "solve", "post", "report"]

        # Sweep enabled
        prj.set_sweep(enabled=True)
        win.run_all()
        assert seen[-1] == ["hydro", "check", "geometry", "mesh", "sweep", "report"]

        # SolvePanel RUN EVERYTHING also routes through default_stages
        sp_seen = []
        sp = SolvePanel(prj)
        sp.requestRun.connect(lambda st: sp_seen.append(list(st)))
        sp._run_everything()
        assert sp_seen[-1] == ["hydro", "check", "geometry", "mesh", "sweep", "report"]

        # Mesh sequence enabled
        prj.cfg["sequence"]["enabled"] = True
        win.run_all()
        assert seen[-1] == ["hydro", "check", "sequence", "report"]

        # Quasi-static motion with sequence.enabled False still routes to sequence stages
        prj.cfg["sequence"]["enabled"] = False
        prj.set_sweep(enabled=False)
        prj.cfg["solver"]["motion"] = "quasi_static"
        win.run_all()
        assert seen[-1] == ["hydro", "check", "sequence", "report"]
        win.close()
    finally:
        prj.cleanup()


# ==========================================================================================
# 5. Viewport scalar-bar registry, wake hide, waterline gating & clear_all (P1-4)
# ==========================================================================================
def test_viewport_scalar_bars_non_overlapping_and_clear_all(tmp_path):
    pytest.importorskip("pyvistaqt")
    import pyvista as pv

    from hullres import wake as wk
    from hullres_gui.viewport import Viewport

    prj = _make_project(tmp_path)
    vp = Viewport()
    try:
        prj.load_hull(ROOT / "examples" / "wigley" / "wigley_half.stl")
        vp.set_hull(prj.hull, prj.trim_matrix(), prj.z_wl, mirror_solid=False)
        vp.set_waterline(prj.z_wl, [prj.full.bounds[0, 0], prj.full.bounds[1, 0], prj.full.bounds[0, 1], prj.full.bounds[1, 1], prj.full.bounds[0, 2], prj.full.bounds[1, 2]])
        vp.set_domain(prj.domain_model(), prj.boundary_types(), show=True, side_names=prj.side_names())
        vp.set_bois(prj.bois, prj.offset, prj.boi_selected, gizmo=False)
        assert len(vp._flow_cue_actors) >= 1

        # Waterline interactive dragging gating
        vp.set_waterline_interactive(False)
        assert not vp._plane_widget.GetEnabled()
        vp.set_waterline_interactive(True)
        assert bool(vp._plane_widget.GetEnabled())

        # Show hull scalar bar AND wake disk scalar bar simultaneously -> no overlap
        poly = vp._hull_whole.copy()
        poly.points = poly.points - prj.offset
        poly.cell_data["y+"] = np.linspace(25.0, 85.0, poly.n_cells)
        y_vtp = tmp_path / "hull_yplus.vtp"
        poly.save(str(y_vtp))
        vp.show_hull_scalars(y_vtp, prj.offset, mirror=True)

        disk = prj.propeller_disk()
        w_poly = pv.Disc(center=(disk.x, disk.y, disk.z), inner=0.01, outer=0.5 * disk.diameter, normal=(1, 0, 0), r_res=4, c_res=16)
        w_poly.cell_data["u/V"] = np.linspace(0.65, 0.98, w_poly.n_cells)
        w_vtp = tmp_path / "wake.vtp"
        w_poly.save(str(w_vtp))
        vp.show_propeller_disk(disk, prj.offset, values_path=w_vtp, visible=True)

        visible_vert = [
            vp.plotter.scalar_bars[title]
            for slot, title in vp._scalar_bars.items()
            if slot != "free_surface" and title in vp.plotter.scalar_bars and vp.plotter.scalar_bars[title].GetVisibility()
        ]
        assert len(visible_vert) == 2
        boxes = []
        for bar in visible_vert:
            pos = bar.GetPosition()
            boxes.append((pos[1], pos[1] + bar.GetHeight()))
        boxes.sort()
        assert boxes[0][1] <= boxes[1][0] + 1e-6, f"Scalar bars overlap vertically: {boxes}"

        # Hiding propeller disk removes/hides its 'u / V' scalar bar too
        vp.set_propeller_visible(False)
        assert "disk" not in vp._scalar_bars and "u / V" not in vp.plotter.scalar_bars

        # Free-surface CSV Delaunay cache
        rng = np.random.default_rng(7)
        xy = rng.uniform(-1.0, 1.0, size=(40, 2))
        pts = np.column_stack([xy[:, 0], xy[:, 1], 0.01 * np.sin(xy[:, 0])])
        csv_path = tmp_path / "free_surface_elevation.csv"
        np.savetxt(csv_path, pts, delimiter=",", header="x,y,z", comments="")
        n1 = vp.show_free_surface_csv(csv_path, prj.offset, mirror=True)
        assert n1 == 40 and len(vp._fs_delaunay_cache) == 1

        # clear_all() wipes hull, domain, BOIs, disk, free surface, gizmos, and scalar bars
        vp.clear_all()
        assert vp.hull_entities == []
        assert vp.domain_entities == {}
        assert vp._boi_actors == {}
        assert vp._disk_actor is None
        assert vp._fs_actor is None
        assert vp._scalar_bars == {}
    finally:
        vp.cleanup()
        prj.cleanup()


# ==========================================================================================
# 6. High-DPI 1280×720 layout fit, QSS chevrons, run buttons, WheelGuard & modular split
# ==========================================================================================
def test_1280x720_layout_qss_chevrons_and_run_controls(tmp_path):
    _app()
    from hullres_gui import panels_mesh, panels_results, panels_run, panels_solve, theme
    from hullres_gui.app import MainWindow
    from hullres_gui.widgets import ScrollPanel, WheelGuard

    # Modular split backwards-compatibility check
    assert panels_run.MeshPanel is panels_mesh.MeshPanel
    assert panels_run.SolvePanel is panels_solve.SolvePanel
    assert panels_run.ResultsPanel is panels_results.ResultsPanel
    assert panels_run.QUALITY is panels_mesh.QUALITY
    assert panels_run.bottom_line is panels_results.bottom_line

    # QSS chevron assets & contrast rules
    sheet = theme.qss()
    for name in ("chevron_up.png", "chevron_down.png", "chevron_up_disabled.png", "chevron_down_disabled.png"):
        p = theme.ASSETS / name
        assert p.is_file() and p.stat().st_size > 80, name
    assert "QPushButton#danger:disabled" in sheet
    assert "QMenu {" in sheet
    assert "QSpinBox::up-arrow" in sheet and "QComboBox::down-arrow" in sheet
    assert theme.body_font(13).pointSizeF() > 0

    prj = _make_project(tmp_path)
    win = MainWindow(prj)
    win.interactive = False
    try:
        win.resize(1280, 720)
        win.show()
        _app().processEvents()
        assert win.minimumSizeHint().width() <= 1280
        assert win.minimumSizeHint().height() < 680

        # Compact navigation rail toggle
        assert not win.nav.is_compact and win.nav.width() == win.nav.EXPANDED_WIDTH
        win.nav.toggle_btn.click()
        _app().processEvents()
        assert win.nav.is_compact and win.nav.width() == win.nav.COMPACT_WIDTH
        win.nav.toggle_btn.click()
        _app().processEvents()
        assert not win.nav.is_compact and win.nav.width() == win.nav.EXPANDED_WIDTH

        # Run button locking & progress bar reset on terminate / finish
        win._set_run_buttons(True)
        win.p_solve.set_running(True, tmp_path / "work")
        assert not win.act_run.isEnabled() and not win.act_hydro.isEnabled()
        assert not win.act_dry.isEnabled() and not win.act_open.isEnabled()
        assert win.act_stop.isEnabled() and win.act_term.isEnabled()
        assert win.p_solve.stop_btn.isEnabled() and win.p_solve.term_btn.isEnabled()

        win.progress.setVisible(True)
        win.progress.setValue(420)
        win._run_finished({"stopped_by_user": "terminate_keep"})
        assert win.stage_lab.text() == "TERMINATED (FILES KEPT)"
        assert win.progress.value() == 0 and not win.progress.isVisible()
        assert win.act_run.isEnabled() and not win.act_stop.isEnabled()
        assert not win.p_solve.stop_btn.isEnabled()

        # Long log lines never blank stage_lab or clobber sticky terminal labels
        win.log("a" * 95)
        assert win.stage_lab.text() == "TERMINATED (FILES KEPT)"
        win.stage_lab.setText("")
        win.log("b" * 95)
        assert len(win.stage_lab.text()) > 60 and win.stage_lab.text().endswith("…")

        # WheelGuard on nested QTableWidget inside ScrollPanel
        guard = WheelGuard()
        page = ScrollPanel()
        tbl = qtw.QTableWidget(5, 2)
        page.add(tbl)
        for _ in range(25):
            page.add(qtw.QLabel("row"))
        page.resize(400, 260)
        guard.install(page)
        bar = page.verticalScrollBar()
        bar.setRange(0, 1000)
        bar.setValue(0)
        pos = QtCore.QPointF(5, 5)
        ev = QtGui.QWheelEvent(pos, pos, QtCore.QPoint(0, 0), QtCore.QPoint(0, -120), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        assert guard.eventFilter(tbl.viewport(), ev) is True and bar.value() == 120
    finally:
        win.close()
        prj.cleanup()


# ==========================================================================================
# 7. cruiser_stern.step GUI check_hull passing + async workers (WP-5)
# ==========================================================================================
@pytest.mark.skipif(not CRUISER_STEP.is_file(), reason="trial_hulls/cruiser_stern.step not present")
def test_cruiser_stern_step_passes_gui_check_hull(tmp_path):
    pytest.importorskip("cadquery")
    _app()
    from hullres_gui.app import MainWindow

    prj = _make_project(tmp_path)
    win = MainWindow(prj)
    win.interactive = False
    try:
        win.load_hull(str(CRUISER_STEP))
        assert prj.hull is not None and prj.full is not None
        assert prj.full.is_watertight
        win.check_hull()
        assert win.p_quick.check_result is not None
        assert win.p_quick.check_result["ok"] is True, win.p_quick.check_result
    finally:
        win.close()
        prj.cleanup()


def test_async_flow_reader_cancel_and_checks_base_dir(tmp_path):
    _app()
    from hullres_gui.flow_browser import FlowReader
    from hullres_gui.panels_extra import ChecksPanel

    # ChecksPanel resolves relative work_dir against prj.base_dir, not prj.root
    ext_dir = tmp_path / "external_project"
    ext_dir.mkdir()
    yaml_file = ext_dir / "ship.yaml"
    yaml_file.write_text("project_name: ext\n", encoding="utf-8")
    prj = _make_project(tmp_path, yaml_file)
    prj.cfg["work_dir"] = "my_runs/case1"
    try:
        cp = ChecksPanel(prj, lambda: "offscreen")
        assert cp._env_work_dir() == (ext_dir / "my_runs" / "case1")

        # FlowReader cancel terminates child process cleanly without hanging QThread
        reader = FlowReader(tmp_path)
        with patch("hullres_gui.flow_browser.subprocess.Popen") as mock_popen:
            class SlowProc:
                pid = 999999

                def __init__(self):
                    self._killed = False

                def communicate(self, timeout=None):
                    for _ in range(50):
                        if self._killed:
                            return ("", "cancelled")
                        time.sleep(0.02)
                    return ("", "timeout")

                def poll(self):
                    return 1 if self._killed else None

                def kill(self):
                    self._killed = True

            sp = SlowProc()
            mock_popen.return_value = sp
            with patch("hullres_gui.flow_browser.subprocess.run", side_effect=lambda *a, **k: setattr(sp, "_killed", True)):
                reader.start()
                time.sleep(0.05)
                reader.cancel()
                assert reader.wait(1500) and not reader.isRunning()
    finally:
        prj.cleanup()
