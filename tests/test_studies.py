"""0.12.0: studies of several designs (speeds, a table of conditions, hull files) on the run queue, and the warm start
of a speed sweep."""
import copy
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

import run_hull_resistance as pipe
from hullres import convergence
from hullres import runqueue as rq
from hullres import studies as st

ROOT = Path(__file__).resolve().parents[1]
STEP = ROOT / "examples" / "transom" / "transom_full.step"


def _cfg(tmp_path):
    cfg = pipe.resolve_config_paths(yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8")), ROOT)
    cfg["work_dir"] = str(tmp_path / "runs" / "ferry")
    cfg["database"]["path"] = str(tmp_path / "index.sqlite")
    cfg["project_name"] = "ferry"
    return cfg


def test_a_study_refuses_what_cannot_run(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(ValueError, match="positive"):
        st.new_study(cfg, "s", "speeds", "single", [{"speed": -1.0}])
    with pytest.raises(ValueError, match="not both"):
        st.new_study(cfg, "s", "table", "single", [{"draft": 0.2, "displacement_t": 0.1}])
    with pytest.raises(ValueError, match="only for a study of speeds"):
        st.new_study(cfg, "s", "table", "sweep", [{"draft": 0.2}])
    with pytest.raises(ValueError, match="not a CAD solid"):
        st.new_study(cfg, "s", "hulls", "single", [{"hull_file": str(ROOT / "examples" / "wigley" / "wigley_full.stl")}])
    with pytest.raises(ValueError, match="needs a speed"):
        st.new_study(cfg, "s", "speeds", "single", [{"draft": 0.2}])
    s = st.new_study(cfg, "Speeds of the ferry", "speeds", "single", st.speed_rows([8, 10, 12]), unit="kn")
    assert [d["label"] for d in s["designs"]] == ["8 kn", "10 kn", "12 kn"] and s["base_cfg"] == cfg and s["base_cfg"] is not cfg


def test_a_design_replaces_what_its_inputs_replace(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["speed"].update({"speed_ms": 1.4, "speed_knots": None, "froude": None, "at_scale": "ship"})
    cfg["waterline"].update({"draft": None, "draft_ap": 0.18, "draft_fp": 0.20, "lpp": 3.0, "trim_deg": 0.0})
    cfg["stability"].update({"kg": 0.1, "lcg": 0.01})
    cfg["domain"]["bois"] = [{"name": "my_box"}]
    cfg["sweep"]["enabled"] = True                                          # the project had a resistance curve ticked
    s = st.new_study(cfg, "t", "table", "single", [{"speed": 12.0, "draft": 0.21}, {"trim_deg": 0.5}, {"hull_file": str(STEP)}], unit="kn")
    d1, d2, d3 = (st.design_cfg(s, d, tmp_path / f"d{d['n']}") for d in s["designs"])
    # a speed in knots replaces the one in m/s; it stays the ship's speed, as the base gives it
    assert d1["speed"]["speed_knots"] == 12.0 and d1["speed"]["speed_ms"] is None and d1["speed"]["at_scale"] == "ship"
    # a draught replaces the draughts at the perpendiculars, which would otherwise decide the waterline
    assert d1["waterline"]["draft"] == 0.21 and d1["waterline"]["draft_ap"] is None and d1["waterline"]["lpp"] is None
    # a trim alone: the perpendiculars would decide the trim, so their mean becomes the draught
    assert d2["waterline"]["trim_deg"] == 0.5 and d2["waterline"]["draft"] == pytest.approx(0.19) and d2["waterline"]["draft_fp"] is None
    # another hull: nothing of the base hull's boxes, CG or surface mesh
    assert d3["hull"]["file"] == str(STEP.resolve()) and d3["hull"]["mesh_file"] is None
    assert "bois" not in d3["domain"] and "kg" not in d3["stability"] and "lcg" not in d3["stability"]
    assert d1["work_dir"] == str(tmp_path / "d1") and d1["project_name"] == "t_01"
    assert d1["sweep"]["enabled"] is False and d3["sweep"]["enabled"] is False     # a design is one condition, never the base's sweep
    assert cfg["domain"]["bois"] == [{"name": "my_box"}]                   # the base is untouched


def _finish(folder: Path, fp_cfg: dict, R=10.0, sink=0.005, trim=-0.1, V=1.2):
    """What a finished run leaves in its folder (the post stage's results)."""
    (folder / "post").mkdir(parents=True, exist_ok=True)
    res = {"full_ship": {"R_total": R, "C_T": 0.005, "C_F": 0.0036, "P_E": R * V, "C_F_ittc57": 0.0035, "fn": 0.3},
           "speed": {"V": V, "Fn": 0.3}, "hydrostatics": {"LWL": 3.0, "T": 0.19}, "attitude_estimate": {"sinkage_m": sink, "trim_deg": trim},
           "mesh": {"cell_count": 1000}, "iterations": 300}
    (folder / "post" / "resistance_results.json").write_text(json.dumps(res), encoding="utf-8")


def test_a_study_runs_on_the_queue_and_reads_its_designs_from_their_folders(tmp_path):
    cfg = _cfg(tmp_path)
    s = st.new_study(cfg, "Ferry speeds", "speeds", "sequence", st.speed_rows([1.0, 1.2, 1.4]))
    sdir = st.study_root(cfg["work_dir"]) / "ferry_speeds"
    st.save(sdir, s)
    q = rq.RunQueue(tmp_path / "queue.json")
    jobs = st.enqueue(sdir, s, q)
    assert [j["kind"] for j in jobs] == ["sequence"] * 3
    assert [Path(j["work_dir"]).name for j in jobs] == ["01_1_m_s", "02_1.2_m_s", "03_1.4_m_s"]
    assert jobs[1]["cfg"]["speed"]["speed_ms"] == 1.2 and jobs[1]["cfg"]["sequence"]["enabled"] is True
    rows = st.collect(sdir, s, q)
    assert [r["state"] for r in rows] == [rq.PENDING] * 3 and st.enqueue(sdir, s, q) == []      # nothing twice
    # design 1 finished, design 2 failed, design 3 still waits
    q.start(jobs[0]["id"])
    q.finish(jobs[0]["id"], rq.DONE)
    _finish(Path(jobs[0]["work_dir"]), jobs[0]["cfg"])
    q.start(jobs[1]["id"])
    q.finish(jobs[1]["id"], rq.FAILED, error="licence")
    rows = st.collect(sdir, s, q)
    assert [r["state"] for r in rows] == [rq.DONE, rq.FAILED, rq.PENDING]
    assert rows[0]["R_T_N"] == 10.0 and rows[0]["sinkage_mm"] == pytest.approx(5.0) and rows[1]["error"] == "licence"
    assert "1 of 3 designs done" in st.describe(rows)
    # the queue list is cleared and its ids are used again: the designs still find their own folders
    q.clear(finished_only=True)
    q.add(_cfg(tmp_path), "single", "something else")
    again = st.enqueue(sdir, s, q)                       # the failed design runs again; the done and the waiting ones do not
    assert [Path(j["work_dir"]).name for j in again] == ["02_1.2_m_s"]
    rows = st.collect(sdir, s, q)
    assert [r["state"] for r in rows] == [rq.DONE, rq.PENDING, rq.PENDING]
    # a design whose inputs changed since its run does not show the old result as its own
    s2 = copy.deepcopy(s)
    s2["designs"][0]["inputs"]["speed"] = 0.9
    assert st.collect(sdir, s2, q)[0]["state"] == st.CHANGED
    # the outputs: CSV and Excel with the folders relative to the study, and the curves
    out = st.write_outputs(sdir, s, st.collect(sdir, s, q))
    lines = Path(out["csv"]).read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("Design,Label,State,Speed [m/s]") and ",01_1_m_s" in lines[1] and str(tmp_path) not in Path(out["csv"]).read_text(encoding="utf-8")
    with zipfile.ZipFile(out["xlsx"]) as z:
        assert "xl/worksheets/sheet1.xml" in z.namelist()
    assert Path(out["png"]).is_file()
    assert st.list_studies(st.study_root(cfg["work_dir"])) == [sdir]
    # ... run again, and that run fails: the old result is still in the folder, but it is not this run's
    import os
    import time as _t

    old = Path(jobs[0]["work_dir"]) / "post" / "resistance_results.json"
    os.utime(old, (_t.time() - 60, _t.time() - 60))
    re_jobs = st.enqueue(sdir, s2, q)
    assert [Path(j["work_dir"]).name for j in re_jobs] == ["01_1_m_s"]
    assert st.collect(sdir, s2, q)[0]["state"] == rq.PENDING
    q.start(re_jobs[0]["id"])
    q.finish(re_jobs[0]["id"], rq.FAILED, error="diverged")
    row = st.collect(sdir, s2, q)[0]
    assert row["state"] == rq.FAILED and row.get("R_T_N") is None
    q.remove(re_jobs[0]["id"])
    assert st.collect(sdir, s2, q)[0]["state"] == st.NOT_RUN


def test_a_study_of_speeds_on_one_mesh_is_one_sweep(tmp_path):
    cfg = _cfg(tmp_path)
    s = st.new_study(cfg, "On one mesh", "speeds", "sweep", st.speed_rows([8.0, 10.0]), unit="kn")
    sdir = tmp_path / "study"
    q = rq.RunQueue(tmp_path / "queue.json")
    jobs = st.enqueue(sdir, s, q)
    assert len(jobs) == 1 and jobs[0]["kind"] == "sweep"
    sw = jobs[0]["cfg"]["sweep"]
    assert sw["speeds"] == [8.0, 10.0] and sw["unit"] == "kn" and sw["include_design_speed"] is False
    # the sweep's points are found by their speed, whatever order and extra points the sweep has
    run = st.sweep_folder(sdir)
    pts = []
    for i, kn in enumerate((10.0, 8.0), start=1):
        f = run / "sweep" / f"v{i:02d}"
        _finish(f, {}, R=5.0 * kn)
        pts.append({"V_kn": kn, "V_ms": kn * 0.514444, "Fn": 0.1 * kn, "folder": str(f)})
    (run / "sweep").mkdir(parents=True, exist_ok=True)
    (run / "sweep" / "sweep_results.json").write_text(json.dumps({"rows": pts}), encoding="utf-8")
    q.start(jobs[0]["id"])
    q.finish(jobs[0]["id"], rq.DONE)
    rows = st.collect(sdir, s, q)
    assert [r["state"] for r in rows] == [rq.DONE, rq.DONE] and [r["R_T_N"] for r in rows] == [40.0, 50.0]
    # the ship's speeds of a model at 1:25: the sweep's points hold the model's speeds
    from hullres.naval_arch import knots_to_ms

    cfg25 = copy.deepcopy(cfg)
    cfg25["hull"]["scale_ratio"] = 25.0
    cfg25["speed"]["at_scale"] = "ship"
    s25 = st.new_study(cfg25, "Ship speeds", "speeds", "sweep", st.speed_rows([12.0, 15.0]), unit="kn")
    sdir25 = tmp_path / "study25"
    run25 = st.sweep_folder(sdir25)
    pts = []
    for i, kn in enumerate((12.0, 15.0), start=1):
        f = run25 / "sweep" / f"v{i:02d}"
        _finish(f, {}, R=float(kn))
        pts.append({"V_ms": knots_to_ms(kn) / 5.0, "V_kn": kn / 5.0, "Fn": 0.01 * kn, "folder": str(f)})
    (run25 / "sweep").mkdir(parents=True, exist_ok=True)
    (run25 / "sweep" / "sweep_results.json").write_text(json.dumps({"rows": pts}), encoding="utf-8")
    assert [r["R_T_N"] for r in st.collect(sdir25, s25, None)] == [12.0, 15.0]


def test_the_queue_puts_a_job_in_the_folder_it_is_given(tmp_path):
    q = rq.RunQueue(tmp_path / "q.json")
    j = q.add({"project_name": "t", "work_dir": str(tmp_path / "w")}, "single", "a", work_dir=tmp_path / "fixed")
    assert j["work_dir"] == str(tmp_path / "fixed") and j["cfg"]["work_dir"] == str(tmp_path / "fixed")


# ------------------------------------------------------------------------------------------------ warm start
def test_a_sweep_starts_each_speed_from_the_one_before(tmp_path, monkeypatch):
    from hullres import post_pyfluent as post
    from hullres import solver_pyfluent as sol
    from hullres import sweep as sw

    calls = {"retarget": [], "seeds": []}

    class _Solver:
        def exit(self):
            pass

    def setup(cfg, p, mesh, out, solver=None):
        Path(out).mkdir(parents=True, exist_ok=True)
        return {"_solver": _Solver(), "report_file": str(Path(out) / "coefficients.out"), "zones": {}, "iterations": 50}

    def retarget(cfg, p, m, out, warm=False):
        calls["retarget"].append(warm)
        return m

    def run(cfg, m, out, n, should_stop=None, seed=None):
        calls["seeds"].append(None if seed is None else seed["before"])
        before = (seed or {}).get("before", 0)
        return dict(m, iterations_run=n, iterations_total=before + n)

    def post_p(cfg, p, case, out, solver=None, report_file=None, study_point=False):
        return {"full_ship": {"C_T": 0.005, "R_total": 10.0, "C_F": 0.003, "C_P": 0.002}, "speed": p["speed"], "holtrop_mennen": {"R_T": 9.0, "C_T": 0.005}}

    monkeypatch.setattr(sol, "setup_case", setup)
    monkeypatch.setattr(sol, "retarget_speed", retarget)
    monkeypatch.setattr(sol, "run_case", run)
    monkeypatch.setattr(post, "post_process", post_p)
    monkeypatch.setattr(sw, "aggregate", lambda rows, d, cfg, params, log=print: {"rows": rows})
    params = {"hydrostatics": {"LWL": 3.0}, "gravity": 9.81, "speed": {"V": 1.2, "Fn": 0.22, "Re": 3e6}, "mesh_sizes": {}}
    monkeypatch.setattr(sw, "params_for_speed", lambda p, c, V: dict(p, speed={"V": V, "Fn": V / 5.4, "Re": 3e6}))
    cfg = {"project_name": "t", "solver": {"iterations": 50}, "sweep": {"enabled": True, "unit": "m/s", "speeds": [1.0, 1.2, 1.4], "include_design_speed": False}}
    s = sw.run_sweep(cfg, params, "mesh.msh.h5", tmp_path, iterations=50)
    assert calls["retarget"] == [True, True] and calls["seeds"] == [None, 50, 100]
    assert [r["started_from"] for r in s["rows"]] == ["initialisation", "previous speed", "previous speed"]
    # a clean start at every speed: as before
    calls.update(retarget=[], seeds=[])
    s = sw.run_sweep(dict(cfg, sweep=dict(cfg["sweep"], warm_start=False)), params, "mesh.msh.h5", tmp_path / "cold", iterations=50)
    assert calls["retarget"] == [False, False] and calls["seeds"] == [None, None, None]
    # with interface adaption the mesh changes as it runs: never warm
    calls.update(retarget=[], seeds=[])
    sw.run_sweep(dict(cfg, solver={"iterations": 50, "interface_adaption": {"enabled": True}}), params, "mesh.msh.h5", tmp_path / "adapt", iterations=50)
    assert calls["retarget"] == [False, False]


def test_the_convergence_marks_hold_on_a_count_that_goes_on():
    """A warm-started speed: Fluent's iterations go on from the speed before (3001, 3002, ...)."""
    mon = convergence.ConvergenceMonitor(convergence.ConvergenceSettings.from_config({"solver": {"convergence": {"stop_on": "engineering", "window": 100,
                                                                                                                  "tolerance_pct": 0.5, "min_iterations": 100}}}))
    stops = None
    for k in range(1, 400):
        it = 3000 + k
        mon.feed({"iteration": it, "residuals": {"continuity": 1e-4}, "monitors": {"cd_drag": 0.005 + 0.002 * np.exp(-k / 30.0)}})
        if mon.should_stop() and stops is None:
            stops = k
    assert stops is not None and stops >= 100            # never before a whole window of this speed's own samples


# ------------------------------------------------------------------------------------------------ the page
def test_the_studies_page_makes_runs_and_loads_a_study(tmp_path):
    pytest.importorskip("qtpy.QtWidgets")
    from test_gui_feedback import _project

    from hullres_gui.panels_study import StudiesPanel

    prj, _msgs = _project(tmp_path)
    page = StudiesPanel(prj)
    q = rq.RunQueue(tmp_path / "queue.json")
    page.queue_getter = lambda: q
    page.work_getter = lambda: tmp_path / "runs" / "ferry"
    page.cfg_getter = lambda: pipe.resolve_config_paths(prj.to_cfg(), prj.base_dir)
    assert page.make() is None and "Load a hull first" in page.make_lab.text()
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))
    page.name.setText("Speeds")
    page.speeds.setText("1.0, 1.2; 1.4")
    page.run_kind.setCurrentIndex(page.run_kind.findData("sequence"))
    d = page.make()
    assert d is not None and d.parent == st.study_root(tmp_path / "runs" / "ferry") and page.table.rowCount() == 3
    assert page.make() is None and "there already" in page.make_lab.text()          # no second study of the same name
    # the table of conditions: only rows with a value are designs; one mesh for all speeds is only for speeds
    page.kind.setCurrentIndex(page.kind.findData("table"))
    assert not page.run_kind.model().item(page.run_kind.findData("sweep")).isEnabled() and page.edit.isVisibleTo(page) and not page.speeds.isVisibleTo(page)
    page.edit.setItem(0, 2, QtWidgets_item("0.2"))
    page.edit.setItem(1, 3, QtWidgets_item("0.4"))
    assert page.rows_from_inputs() == [{"label": None, "speed": None, "draft": "0.2", "trim_deg": None, "displacement_t": None, "hull_file": None},
                                       {"label": None, "speed": None, "draft": None, "trim_deg": "0.4", "displacement_t": None, "hull_file": None}]
    # run: the designs go to the queue and the page asks for the queue to start
    asked = []
    page.requestRun.connect(lambda: asked.append(True))
    page.refresh(select=d)
    page._run()
    assert asked == [True] and [j["kind"] for j in q.jobs] == ["sequence"] * 3 and "3 design(s)" in page.out_lab.text()
    assert [page.table.item(i, 2).text() for i in range(3)] == [rq.PENDING] * 3
    # a finished design: its numbers in the table, its pictures beside the base's
    j1 = q.jobs[0]
    q.start(j1["id"])
    q.finish(j1["id"], rq.DONE)
    _finish(Path(j1["work_dir"]), j1["cfg"], R=12.5)
    (Path(j1["work_dir"]) / "post" / "convergence_cd_cf.png").write_bytes((ROOT / "examples" / "transom" / "transom_parameters.txt").read_bytes()[:0])
    page.refresh()
    assert page.table.item(0, 2).text() == rq.DONE and page.table.item(0, [k for k, _h in __import__("hullres_gui.panels_study", fromlist=["x"]).TABLE_COLS].index("R_T_N")).text() == "12.5"
    page.table.selectRow(0)
    assert page.scene.findData("convergence") >= 0
    loaded = []
    page.requestLoad.connect(loaded.append)
    page._load()
    c = yaml.safe_load(loaded[0])
    assert c["work_dir"] == j1["work_dir"] and c["speed"]["speed_ms"] == 1.0
    out = page._export()
    assert Path(out["csv"]).is_file() and Path(out["xlsx"]).is_file()
    # the design is now the project's: its folder lies in the study, and the page still shows that study
    page.work_getter = lambda: Path(j1["work_dir"])
    page.refresh()
    assert page.pick.currentText() == "Speeds" and page.table.rowCount() == 3


def QtWidgets_item(text):
    from qtpy import QtWidgets

    return QtWidgets.QTableWidgetItem(text)
