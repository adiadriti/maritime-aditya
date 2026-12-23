"""Headless GUI smoke test: runs tests/gui_driver.py under Xvfb (Linux) or directly
(Windows with a display) and asserts on its CHECK lines.  Skipped when neither
PySide6/pyvistaqt nor a display is available."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")
pytest.importorskip("cadquery")          # the driver loads examples/wigley/wigley_half.step through OpenCascade


def _parse(out: str) -> dict:
    checks = {}
    for line in out.splitlines():
        if line.startswith("CHECK "):
            _, name, value = line.split(" ", 2)
            checks[name] = value
    return checks


@pytest.mark.timeout(600)
def test_gui_driver(tmp_path):
    # PYTHONFAULTHANDLER: a native fault in Qt / VTK leaves its Python stack in stderr, which the assertions below show
    env = dict(os.environ, HULLRES_GUI_SHOTS=str(tmp_path / "shots"), PYTHONUTF8="1", PYTHONFAULTHANDLER="1")
    cmd = [sys.executable, str(ROOT / "tests" / "gui_driver.py")]
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        if not shutil.which("xvfb-run"):
            pytest.skip("no display and no xvfb-run")
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1600x1000x24"] + cmd
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=ROOT, timeout=580)
    checks = _parse(res.stdout)
    assert checks, f"the GUI driver wrote nothing (exit code {res.returncode}): " + res.stdout[-2000:] + res.stderr[-4000:]
    assert "failures" in checks, (f"the GUI driver ended early (exit code {res.returncode}) after the check {list(checks)[-1]!r}: "
                                  + res.stderr[-4000:])
    assert checks["failures"] == "[]", res.stdout[-3000:] + res.stderr[-3000:]
    assert checks["faces"] == "3" and checks["watertight"] == "True"
    # the panels resize and the help sidebar works
    assert int(checks["min_width"]) < 1300 and int(checks["handle_width"]) >= 5 and checks["header_fits"] == "True"
    # the comments of the first live session: card help, tables, lock, mesh quality; the propeller plane is drawn on the
    # Domain & BOI page and named only when asked for (the name tag on every page was taken out again)
    assert checks["card_help"] == "True" and int(checks["cards_with_help"]) >= 53 and checks["tables_tuned"] == "True"
    assert checks["propeller_where_needed"] == "True" and checks["locked"] == "True" and checks["unlocked"] == "True"
    assert float(checks["quality_coarse"]) == 1.41 and float(checks["quality_medium"]) == 1.0
    # 0.8.0: the Quick start page, a look at the mesh, what a solve can be continued from, the run queue, the report cover
    assert checks["quick_first_page"] == "True" and checks["quick_ready"] == "True" and checks["quick_values"] == "True"
    # 0.10.0: the Tow tank page (the first page): the hull check, the guide's links, templates
    assert checks["tank_hull_check"] == "True" and checks["tank_guide_link"] == "True" and checks["tank_template_saved"] == "True"
    assert checks["mesh_shown"] == "True" and checks["mesh_label"] == "True" and checks["mesh_hidden_on_leaving"] == "True"
    assert checks["continue_none"] == "True" and checks["continue_ready"] == "True"
    assert checks["queue_added"] == "True" and checks["queue_ran"] == "True" and checks["queue_locked_then_open"] == "True"
    assert checks["queue_folders"] == "True" and checks["queue_alert"] == "True" and checks["queue_table"] == "True" and checks["queue_file"] == "True"
    assert checks["cover_field"] == "P-2026-041" and checks["cover_field_cleared"] == "None"
    assert checks["help_visible"] == "True" and checks["help_follows"] == "Waterline" and checks["help_search"] == "True" and checks["help_hidden"] == "True"
    assert abs(float(checks["draft_set"]) - 0.20) < 1e-3
    assert abs(float(checks["disp_set"]) - 0.080) < 2e-3
    assert abs(float(checks["drag_draft"]) - 0.17) < 1e-3
    assert abs(float(checks["wsa"]) - 1.3516) < 0.02          # workshop: 2 x 0.6758 m^2
    # the centre-of-gravity card: GM_T follows KG, an unknown KG gives no GM, an LCG off the LCB warns, "at the LCB" clears it
    assert abs(float(checks["gm_t_kg012"]) - 0.0391) < 2e-3 and checks["gm_t_unknown"] == "needs KG"
    assert checks["cg_kg_cfg"] == "0.1" and checks["cg_trim_warning"] == "True" and checks["cg_warn_label"] == "True" and checks["cg_lcg_auto"] == "None"
    # the Results page: the views picker and the stability card
    assert checks["views_combo"] == "1" and checks["views_caption"] == "test caption" and checks["views_pixmap"] == "True" and int(checks["stab_rows"]) >= 5
    assert checks["boi_count"] == "3" and float(checks["boi_yaw"]) == 10.0
    assert checks["affine_widget"] == "True"
    assert checks["pick_hull"] == "hull" and checks["pick_side"] == "y_max"
    assert checks["side_type"] == "wall" and "transom" in checks["groups"]
    # symmetry, propeller, prism calculator, sweep, advanced settings, checks
    assert checks["symmetry_full"] == "full" and checks["heel_asymmetric"] == "True" and checks["symmetry_half"] == "half"
    assert abs(float(checks["domain_ymin_full"]) + 4.521) < 1e-2 and abs(float(checks["boi_full_width"]) - 2.411) < 1e-2
    assert checks["prop_disk"] == "True" and checks["prop_actor"] == "True"
    assert float(checks["prism_target"]) == 30.0 and 0.5 < float(checks["prism_first_mm"]) < 1.5
    assert checks["adaption_on"] == "True" and checks["refine_levels"] == "['coarse', 'medium', 'fine']"
    assert checks["sweep_speeds"] == "[1.0, 1.3, 1.452, 1.6]" and float(checks["sizing_speed"]) == 1.6 and checks["sweep_rows"] == "4"
    assert checks["adv_turb"] == "k-omega-bsl" and checks["adv_visible"] == "True" and checks["ui_mode_gui"] == "gui"
    assert int(checks["checks_n"]) > 30 and checks["checks_fail"] == "0"
    assert checks["pipeline_done"] == "True" and checks["hull_params"] == "True" and checks["checks_json"] == "True"
    assert checks["results_rows"] != "0" and checks["yplus_pill"] in ("GOOD", "ACCEPTABLE", "POOR") and checks["wake_rows"] != "0"
    assert checks["yplus_actor"] == "True" and checks["wake_disk_scalars"] == "True"
    assert checks["pdf"] == "True" and checks["runs_rows"] == "1"
    # second review: a trim keeps the displacement, the KN curve is named KN, Build reports runs off the GUI thread
    assert checks["trim_keeps_volume"] == "True" and checks["stab_kn_label"] == "True"
    assert checks["report_thread_started"] == "True" and checks["report_thread_done"] == "True"
    # 0.5.0: HTML report, progress card, convergence marks, dialogs, chart export
    assert checks["html"] == "True" and checks["html_data"] == "True" and checks["report_label"] == "True"
    assert checks["report_pptx"] == "True" and checks["tank_deck_button"] == "True"        # 0.10.1: the PowerPoint deck
    assert int(checks["progress_value"]) > 100 and int(checks["progress_bottom"]) > 100 and int(checks["progress_rows"]) >= 8
    assert checks["conv_pill_num"].startswith("NUMERICAL") and "✓" in checks["conv_pill_num"]
    assert checks["conv_pill_eng"].startswith("ENGINEERING") and "✓" in checks["conv_pill_eng"]
    assert "NUM ✓" in checks["conv_num"]
    assert int(checks["residual_curves"]) == 3
    assert checks["stop_dialog_mode"] == "discard" and checks["terminate_dialog_mode"] == "terminate_keep"
    assert checks["run_dialog_cores"] == "6" and checks["run_dialog_iters"] == "1234" and checks["run_dialog_work"] == "True"
    assert checks["stop_policy"] == "either" and checks["start_dialog_preview"] == "True" and checks["stop_buttons_idle"] == "True"
    assert int(checks["series_n"]) == 3 and checks["series_csv"] == "True" and checks["series_json"] == "True"
    assert checks["saved_bois"] == "['box', 'wedge', 'cylinder']"
    assert "'side': 'wall'" in checks["saved_types"]
    assert checks["saved_sweep"] == "[1.0, 1.3, 1.6]" and checks["saved_propeller"] == "True" and checks["dirty_after_save"] == "False"
    assert checks["new_hull_none"] == "True" and checks["reopened_hull"] == "0.1884" and checks["recent"] == "True"
    assert (tmp_path / "shots" / "05_boundaries.png").exists() and (tmp_path / "shots" / "10_results_yplus.png").exists()
    assert (tmp_path / "shots" / "12_quick_start.png").exists() and (tmp_path / "shots" / "13_mesh_view.png").exists()
