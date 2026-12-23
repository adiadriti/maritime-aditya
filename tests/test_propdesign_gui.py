"""0.17.0: the Results page's propeller card fills from a run's design data, 'Make the design data' makes them, 'Use the
recommended propeller' sets the propeller in the project, and a folder without results leaves the card empty; a towed
run's post stage writes the design data."""
import json
from pathlib import Path

import pytest

qtw = pytest.importorskip("qtpy.QtWidgets")
pytest.importorskip("trimesh")

from test_propdesign_chain import _params_results  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _run_folder(tmp_path) -> Path:
    params, res, cfg = _params_results()
    res["nominal_wake"].update(u_mean_over_V=0.70, w_r_weighted=0.31, w_min=0.1, w_max=0.6, n_points=900)   # as post writes it
    w = tmp_path / "run"
    (w / "hydro").mkdir(parents=True)
    (w / "post").mkdir()
    (w / "hydro" / "hull_params.json").write_text(json.dumps(params), encoding="utf-8")
    (w / "post" / "resistance_results.json").write_text(json.dumps(res), encoding="utf-8")
    import yaml

    (w / "config_run.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return w


def test_a_post_stage_writes_the_design_data(tmp_path):
    import run_hull_resistance as rhr

    w = _run_folder(tmp_path)
    params, res, cfg = _params_results()
    out = rhr.attach_propeller_design(cfg, w, res)
    assert (w / "post" / "propeller_design.json").is_file() and (w / "post" / "propeller_design.csv").is_file()
    assert out["propeller_design"]["recommended"]["Z"] in (3, 4, 5, 6) and "Holtrop" in out["propeller_design"]["factors_source"]
    saved = json.loads((w / "post" / "resistance_results.json").read_text(encoding="utf-8"))
    assert saved["propeller_design"]["file"].endswith("propeller_design.json")
    # switched off: nothing is made, the results stay as they were
    w2 = _run_folder(tmp_path / "off")
    assert rhr.attach_propeller_design(dict(cfg, propeller_design={"enabled": False}), w2, res) is res
    assert not (w2 / "post" / "propeller_design.json").exists()


def test_the_results_card_makes_and_uses_the_design_data(tmp_path):
    from test_gui_feedback import _project

    from hullres_gui.panels_run import ResultsPanel

    prj, _msgs = _project(tmp_path)
    page = ResultsPanel(prj)
    w = _run_folder(tmp_path)
    page.set_work_dir(w)
    assert "No design data yet" in page.pd_lab.text() and page.pd_cands.rowCount() == 0
    buttons = {b.text().strip().upper(): b for b in page.findChildren(qtw.QPushButton)}
    buttons["MAKE THE DESIGN DATA"].click()
    qtw.QApplication.processEvents()
    page.refresh_cfd()
    d = json.loads((w / "post" / "propeller_design.json").read_text(encoding="utf-8"))
    r = d["recommended"]
    assert page.pd_lab.text().startswith(f"B{r['Z']}-") and page.pd_cands.rowCount() == 4
    notes = [page.pd_cands.item(i, 8).text() for i in range(4)]
    assert notes.count("recommended") == 1 and all(page.pd_cands.item(i, 8).toolTip() for i in range(4))
    labels = [page.pd_table.item(i, 0).text() for i in range(page.pd_table.rowCount())]
    assert "Designed for" in labels and "Room at the stern" in labels and "Brake power (MCR)" in labels
    buttons["USE THE RECOMMENDED PROPELLER"].click()
    p = prj.cfg["propeller"]
    assert p["open_water"]["Z"] == r["Z"] and p["open_water"]["AE_A0"] == pytest.approx(r["AE_A0"], abs=1e-3)
    assert p["diameter_over_T"] == pytest.approx(r["diameter_over_T"], abs=1e-4) and p["placement"] == "auto"
    assert "Set in the project" in page.pd_msg.text()
    # another folder without results: the card does not keep the first folder's data
    empty = tmp_path / "empty"
    (empty / "post").mkdir(parents=True)
    page.set_work_dir(empty)
    assert page.pd_cands.rowCount() == 0 and "No design data yet" in page.pd_lab.text()
