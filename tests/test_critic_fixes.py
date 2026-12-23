"""Checks for the critic's findings of the second review (views / stability / moments) and for the
verification of their fixes: the trim advice keeps the displacement and quotes the LCG as the input
means it, the GUI keeps the displacement through a trim and a reload, the mesh
pictures are framed in the CFD frame, the reports do not show a later solve's monitors or outcome
with older results, the KN cross curve has no vanishing angle, every kind of stop is reported as
what it did, a dry run keeps the last real run's outcome, the interactive views follow
post.cfd_views, sweep, refinement and run rows carry sinkage, trim and the CG, a read-only run
database is still listed, and a locked chart file leaves this build's data under a new name that
the GUI log names."""
import json
import math
import os
import sqlite3
import stat
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from hullres import hydrostatics as hydro  # noqa: E402
from hullres import stability as stb  # noqa: E402

RHO, G = 1000.0, 9.81
L, B, T, D = 4.0, 1.0, 0.4, 1.0
ROOT = Path(__file__).resolve().parents[1]
_APP = []


def _box():
    m = trimesh.creation.box(extents=[L, B, D])
    m.apply_translation([0.0, 0.0, D / 2 - T])
    return m


def _trimmed_box(deg):
    """The box trimmed `deg` about its centre and re-floated at the level volume, with the hydro stage's adjustment."""
    level = _box()
    h0 = hydro.hydrostatics_at(level, 0.0, RHO, G).as_dict()
    pivot = 0.5 * (level.bounds[0] + level.bounds[1])
    R = hydro.attitude_matrix(deg, 0.0, 0.0)
    m = level.copy()
    M4 = np.eye(4)
    M4[:3, :3] = R
    m.apply_transform(trimesh.transformations.translation_matrix(pivot) @ M4 @ trimesh.transformations.translation_matrix(-pivot))
    z = hydro.find_waterline(m, volume_m3=h0["VOLM"])
    h = hydro.hydrostatics_at(m, z, RHO, G).as_dict()
    adj = {"attitude_matrix_3x3": R.tolist(), "pivot_rotated_model_frame": pivot.tolist(), "translate": [-h["x_mid"], 0.0, -z],
           "level_keel_z": float(level.bounds[0, 2]), "level_mid_x": 0.0}
    return h, adj


def test_trim_advice_keeps_the_displacement():
    """K1: the advice names the floating trim and the displacement as the only waterline condition."""
    h = dict(hydro.hydrostatics_at(_box(), 0.0, RHO, G).as_dict(), x_mid=0.0, x_bow=-L / 2, x_stern=L / 2)
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": 0.30, "lcg": 0.10}}), h)
    st = stb.static_stability(h, cg, trim_deg_modelled=0.2)
    w = [s for s in st["warnings"] if "trims a further" in s]
    assert len(w) == 1 and st["static_trim_deg"] > 0.0                      # G ahead of B: bow down
    assert "waterline.displacement_t = 1.6 t as the only waterline condition" in w[0] and "draft, volume_m3 and waterline_z: null" in w[0]
    assert f"waterline.trim_deg to {0.2 + st['static_trim_deg']:.3g}" in w[0]
    assert cg["lcg_on_lcb"] == pytest.approx(h["LCB"]) and f"or set stability.lcg to {cg['lcg_on_lcb']:+.4g} m" in w[0]


def test_quoted_lcg_removes_the_trim_at_a_modelled_trim():
    """The LCG the advice quotes is ship-fixed (from the level hull's midship), as the input means it: at a
    modelled trim it puts G above B, which the LCB of the modelled attitude does not."""
    h, adj = _trimmed_box(3.0)
    for kg in (0.10, 0.30, None):
        inp = {"lcg": 0.20} if kg is None else {"lcg": 0.20, "kg": kg}
        cg = stb.centre_of_gravity(stb.inputs({"stability": inp}), h, adj)
        st = stb.static_stability(h, cg, trim_deg_modelled=3.0)
        text = " ".join(st["warnings"])
        lb = cg["lcg_on_lcb"]
        assert "trims a further" in text and f"or set stability.lcg to {lb:+.4g} m" in text
        cg2 = stb.centre_of_gravity(stb.inputs({"stability": dict(inp, lcg=lb)}), h, adj)
        st2 = stb.static_stability(h, cg2, trim_deg_modelled=3.0)
        assert abs(st2["static_trim_deg"]) < 1e-6 and not any("trims a further" in s for s in st2["warnings"])
        if kg == 0.30:
            assert abs(lb - h["LCB"]) > 1e-3                                  # the old advice would have left a trim
            cg3 = stb.centre_of_gravity(stb.inputs({"stability": dict(inp, lcg=h["LCB"])}), h, adj)
            assert abs(stb.static_stability(h, cg3, trim_deg_modelled=3.0)["static_trim_deg"]) > 0.01


def _project():
    qtw = pytest.importorskip("qtpy.QtWidgets")
    if not _APP:
        _APP.append(qtw.QApplication.instance() or qtw.QApplication([]))
    import yaml

    from hullres_gui.state import Project

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    prj = Project(cfg, ROOT, ROOT / "config.yaml")
    prj.load_hull(str(ROOT / "examples" / "wigley" / "wigley_half.stl"))
    return prj


def test_gui_trim_keeps_the_displacement():
    """K1 in the GUI: a trim re-floats at the same displacement."""
    prj = _project()
    v0 = prj.hyd.VOLM
    prj.set_trim(1.0)
    assert prj.hyd.VOLM == pytest.approx(v0, rel=2e-3) and prj.trim_deg == 1.0


def test_gui_trim_round_trips_return_the_waterline_exactly():
    """The re-float aims at the loading condition the user set, never at the previous re-float's volume, so
    the solver's error cannot add up: 40 trim steps out and back give the starting waterline exactly."""
    prj = _project()
    z0, v0, cfg0 = prj.z_wl, prj.hyd.VOLM, prj.to_cfg()["waterline"]
    for _ in range(2):
        for k in list(range(1, 11)) + list(range(9, -1, -1)):
            prj.set_trim(0.05 * k)
            if k == 10:
                assert abs(prj.hyd.VOLM / v0 - 1.0) < 1e-8                  # the trimmed hull holds the same volume
    assert prj.trim_deg == 0.0 and prj.z_wl == z0 and prj.hyd.VOLM == v0 and prj.to_cfg()["waterline"] == cfg0
    prj.set_symmetry("full")
    prj.set_heel_drift(5.0, 0.0)
    assert abs(prj.hyd.VOLM / v0 - 1.0) < 1e-8
    z_heel = prj.z_wl
    prj.set_heel_drift(5.0, 10.0)                                          # a drift changes no height: the waterline stays
    assert prj.z_wl == z_heel
    prj.set_heel_drift(0.0, 0.0)
    assert prj.z_wl == z0 and prj.hyd.VOLM == v0
    prj.set_trim(1.0)
    prj.set_draft(0.17)                                                    # a new loading condition, set at 1 deg of trim
    z1, v1 = prj.z_wl, prj.hyd.VOLM
    prj.set_trim(0.0)
    assert abs(prj.hyd.VOLM / v1 - 1.0) < 1e-8
    prj.set_trim(1.0)
    assert prj.z_wl == z1


def test_gui_reload_keeps_the_displacement():
    """Turn hull around and Reload read the same hull: the displacement on screen is kept."""
    prj = _project()
    prj.set_trim(1.0)
    v1 = prj.hyd.VOLM
    prj.flip_length_axis()
    assert prj.hyd.VOLM == pytest.approx(v1, rel=2e-3)
    prj.flip_length_axis()
    assert prj.hyd.VOLM == pytest.approx(v1, rel=2e-3)
    prj.load_hull(prj.hull.path)
    assert prj.hyd.VOLM == pytest.approx(v1, rel=2e-3)


def test_kn_cross_curve_has_no_vanishing_angle(monkeypatch):
    """K5: without a KG the curve is KN, whose zero is not an angle of vanishing stability; with a KG the
    GZ curve's zero is.  KN = 0.2 sin 3phi crosses zero at 60 deg."""
    m = _box()
    h = hydro.hydrostatics_at(m, 0.0, RHO, G).as_dict()
    keel = float(m.bounds[0, 2])

    def fake(mesh, phi_deg, volume):
        phi = math.radians(phi_deg)
        lever = 0.6 if abs(phi) < 1e-9 else 0.2 * math.sin(3 * phi) / math.sin(phi)
        return 0.0, np.array([0.0, 0.0, keel + lever]), np.array([0.0, -math.sin(phi), math.cos(phi)])

    monkeypatch.setattr(stb, "heeled_buoyancy", fake)
    gz = stb.gz_curve(m, h, stb.centre_of_gravity(stb.inputs({"stability": {}}), h), max_deg=90.0, step_deg=5.0)
    assert gz["uses"] == "KN" and min(gz["KN"]) < 0.0 and gz["vanishing_angle_deg"] is None
    gz2 = stb.gz_curve(m, h, stb.centre_of_gravity(stb.inputs({"stability": {"kg": 0.05}}), h), max_deg=90.0, step_deg=5.0)
    assert gz2["uses"] == "GZ" and 50.0 < gz2["vanishing_angle_deg"] < 60.0


def test_mesh_pictures_are_framed_in_the_cfd_frame(tmp_path):
    """K2: an off-centre model frame (midship at x = 10 m) still frames the hull at the CFD midship."""
    from hullres import post_pyfluent as post

    class Cam:
        def __init__(self):
            object.__setattr__(self, "targets", [])

        def __setattr__(self, k, v):
            if k == "target":
                self.targets.append(list(v))

    solver = MagicMock(name="solver")
    cam = Cam()
    solver.settings.results.graphics.views.camera = cam
    params = {"hydrostatics": {"LWL": 3.0, "T": 0.2, "x_mid": 10.0, "x_bow": 8.5, "x_stern": 11.5}, "symmetry": {"domain": "half"}}
    post.mesh_pictures(solver, {"ship": ["ship"], "symmetry": []}, params, tmp_path, {"post": {}}, lambda msg: None)
    xs = [t[0] for t in cam.targets]
    assert len(xs) == 4 and all(abs(x) <= 0.25 * 3.0 for x in xs), xs
    assert solver.settings.results.surfaces.plane_surface.__getitem__.return_value.x == pytest.approx(0.0)   # the midship cut


def _html_folder(tmp_path):
    from test_report_html import _run_folder         # tests/ is on sys.path (rootless test modules)

    return _run_folder(tmp_path)


HEAD = '"coefficients-rfile"\n("Iteration" "cd_drag" "rt_drag_force" "yplus_avg")\n'


def _rows(n, base=0.0049):
    return HEAD + "\n".join(f"{i} {base + 0.001 / i:.6e} {3.4 + 1 / i:.4f} {28 + 1 / i:.3f}" for i in range(1, n + 1)) + "\n"


def _html(work):
    from hullres.report_html import build_html_report

    return build_html_report({"project_name": "t", "report": {}}, work, plotlyjs="cdn").read_text(encoding="utf-8")


def test_html_does_not_show_a_later_solves_monitors(tmp_path):
    """K3: the solver folder's report file is from a re-solve (400 rows) that was never post-processed (300)."""
    work = _html_folder(tmp_path)
    (work / "solver" / "coefficients.out").write_text(_rows(400), encoding="utf-8")
    html = _html(work)
    assert "later solve (400 rows" in html and 'id="fig_mon_coef"' not in html and 'id="fig_residuals"' not in html
    assert "run the solve and post stages again" in html               # the manifest records no case and data


def test_html_detects_a_later_solve_with_the_same_row_count(tmp_path):
    """K3 by content: a re-solve with as many rows as the post read, but other values, is not drawn either."""
    from hullres.post_pyfluent import parse_report_file

    work = _html_folder(tmp_path)
    rp = work / "post" / "resistance_results.json"
    res = json.loads(rp.read_text(encoding="utf-8"))
    hist = parse_report_file(work / "solver" / "coefficients.out")
    res["monitor_source"] = {"rows": 300, "last": {k: float(v[-1]) for k, v in hist.items()}, "transcript": None}
    rp.write_text(json.dumps(res), encoding="utf-8")
    assert 'id="fig_mon_coef"' in _html(work)                          # the post's own history: drawn
    (work / "solver" / "coefficients.out").write_text(_rows(300, base=0.0052), encoding="utf-8")
    html = _html(work)
    assert "later solve (300 rows" in html and 'id="fig_mon_coef"' not in html
    (work / "solver" / "coefficients.out").write_text(HEAD, encoding="utf-8")   # a later set-up left only the header
    assert "later solve (0 rows" in _html(work)


def test_reports_do_not_call_complete_results_discarded(tmp_path, monkeypatch):
    """A later solve stopped before its first iteration rewrites the manifest with 'discard'; the complete,
    post-processed results it left in post/ are not described as discarded (HTML and PDF)."""
    from hullres import convergence

    work = _html_folder(tmp_path)
    mp = work / "solver" / "solver_manifest.json"
    man = json.loads(mp.read_text(encoding="utf-8"))
    man.update({"stopped": "discard", "stopped_before_first_block": "save", "iterations_run": 0})
    mp.write_text(json.dumps(man), encoding="utf-8")
    assert "state discarded" not in _html(work)
    seen = []
    real = convergence.run_outcome
    monkeypatch.setattr(convergence, "run_outcome", lambda stopped, n_run, n_cfg: (seen.append(stopped), real(stopped, n_run, n_cfg))[1])
    from hullres.report_pdf import build_report

    build_report({"project_name": "t", "report": {}}, work)
    assert seen and "discard" not in seen
    res = json.loads((work / "post" / "resistance_results.json").read_text(encoding="utf-8"))
    assert convergence.results_stopped(res, man, True) is None
    res["convergence"]["stopped"] = "converged"
    assert convergence.results_stopped(res, man, True) == "converged"


def test_html_views_follow_post_cfd_views(tmp_path):
    """K7: results without views (post.cfd_views false) show no interactive views; with them, they do."""
    work = _html_folder(tmp_path)
    rp = work / "post" / "resistance_results.json"
    res = json.loads(rp.read_text(encoding="utf-8"))
    res.pop("cfd_views", None)
    rp.write_text(json.dumps(res), encoding="utf-8")
    assert 'id="fig_view_' not in _html(work)
    res["cfd_views"] = {"wave_plan": {"png": None}}
    rp.write_text(json.dumps(res), encoding="utf-8")
    assert 'id="fig_view_wave_plan"' in _html(work)


def test_locked_chart_files_keep_this_builds_data(tmp_path, capsys):
    """K10: a locked CSV or JSON is not reported as current; this build's data go to a dated file."""
    from hullres.report_html import Fig

    for ext in ("csv", "json"):
        f = Fig(f"fig_{ext}", "t", [{"type": "scatter", "name": "a", "x": [1, 2, 3], "y": [4, 5, 6]}], {})
        (tmp_path / f"fig_{ext}.{ext}").mkdir()            # cannot be opened for writing, as a file open in Excel
        made = f.write_exports(tmp_path)
        alt = [p for p in made if Path(p).name.startswith(f"fig_{ext}_") and p.endswith("." + ext)]
        assert len(alt) == 1 and str(tmp_path / f"fig_{ext}.{ext}") not in made
    assert len(Path([p for p in made if p.endswith(".json")][0]).read_text(encoding="utf-8")) > 10
    assert capsys.readouterr().out.count("still holds the previous build's data") == 2


def test_build_reports_logs_the_builders_notes(tmp_path):
    """Build reports (the GUI button) puts the builders' notes, such as a locked chart CSV, in the GUI log."""
    pytest.importorskip("qtpy")
    from hullres_gui.app import build_reports

    work = _html_folder(tmp_path)
    (work / "report" / "data").mkdir(parents=True)
    (work / "report" / "data" / "fig_yplus_hist.csv").mkdir()
    pdf, html_, msgs = build_reports({"project_name": "t", "report": {"html_plotlyjs": "cdn", "pptx": False}}, work, None, False, True)
    assert html_ is not None and pdf is None
    assert any("fig_yplus_hist.csv is open in another program" in m and "fig_yplus_hist_" in m for m in msgs), msgs
    assert msgs[-1].startswith("interactive HTML report written")


def test_sweep_refine_and_run_rows_carry_sinkage_trim_and_cg(tmp_path):
    """K8: the attitude and the CG of each point reach the sweep CSV rows and the run database."""
    from hullres import rundb, sweep

    res = {"full_ship": {"C_T": 0.0048, "R_total": 6.7}, "attitude_estimate": {"sinkage_m": 0.0056, "trim_deg": 0.0057},
           "attitude_modelled": {"trim_deg": 0.79, "heel_deg": 0.0, "drift_deg": 0.0},
           "stability": {"cg": {"lcg": -0.001, "kg": 0.1}}, "hydrostatics": {"LWL": 3.0, "DISP": 75.9}, "speed": {"V": 1.452}}
    row = sweep.row_from_results(0, 1.452, res, tmp_path, 300)
    assert (row["sinkage_free_m"], row["trim_free_deg"], row["lcg_m"], row["kg_m"]) == (0.0056, 0.0057, -0.001, 0.1)
    assert {"sinkage_free_m", "trim_free_deg", "lcg_m", "kg_m"} <= set(sweep.COLUMNS)
    db = tmp_path / "runs.sqlite"
    rid = rundb.record(db, **rundb.row_from_results({"project_name": "t"}, res, tmp_path))
    got = rundb.get_run(db, rid)
    assert (got["sinkage_free_m"], got["trim_free_deg"], got["lcg"], got["kg"]) == (0.0056, 0.0057, -0.001, 0.1)
    assert (got["trim_modelled_deg"], got["heel_modelled_deg"]) == (0.79, 0.0)        # the attitude the CFD modelled, apart from the estimate
    # results of an older post: the modelled attitude from the configuration
    res.pop("attitude_modelled")
    row = rundb.row_from_results({"project_name": "t", "waterline": {"trim_deg": 0.5}, "hull": {"heel_deg": 0.0}}, res, tmp_path)
    assert row["trim_modelled_deg"] == 0.5


def test_read_only_run_database_from_an_older_version_is_listed(tmp_path):
    """An archived database without the new columns, opened read-only, is listed; writing to it still fails."""
    from hullres import rundb

    db = tmp_path / "old.sqlite"
    old = [(c, t) for c, t in rundb.COLUMNS if c not in ("sinkage_free_m", "trim_free_deg", "trim_modelled_deg", "heel_modelled_deg", "lcg", "kg")]
    con = sqlite3.connect(str(db))
    con.execute("CREATE TABLE runs (" + ", ".join(f"{c} {t}" for c, t in old) + ")")
    con.execute("INSERT INTO runs (project, kind, C_T) VALUES ('t', 'single', 0.0048)")
    con.commit()
    con.close()
    os.chmod(db, stat.S_IREAD)
    try:
        rows = rundb.list_runs(db)
        assert len(rows) == 1 and rows[0]["C_T"] == 0.0048 and rows[0].get("sinkage_free_m") is None
        assert rundb.get_run(db, rows[0]["id"])["project"] == "t"
        assert rundb.export_csv(db, tmp_path / "runs.csv").exists()
        with pytest.raises(sqlite3.OperationalError):
            rundb.record(db, project="t2")
    finally:
        os.chmod(db, stat.S_IREAD | stat.S_IWRITE)


def test_refinement_csv_has_sinkage_and_trim(tmp_path):
    from hullres import refine

    rows = [{"level": n, "factor": f, "cell_count": c, "C_T": ct, "C_F": 0.0036, "C_P": ct - 0.0036, "C_R": ct - 0.0036, "R_T_N": 6.7,
             "yplus_mean": 50.0, "w_nominal": 0.18, "sinkage_free_m": 0.0056, "trim_free_deg": 0.0057, "iterations": 300, "folder": "x"}
            for n, f, c, ct in (("coarse", 1.6, 4e5, 0.00490), ("medium", 1.26, 8e5, 0.00480), ("fine", 1.0, 1.6e6, 0.00476))]
    refine.aggregate(rows, tmp_path, {"project_name": "t"})
    head = (tmp_path / "refinement_results.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "sinkage_free_m" in head and "trim_free_deg" in head


def test_stop_before_the_first_iteration_is_reported_as_such(tmp_path, monkeypatch):
    """K6: a "save" during the set-up keeps nothing; the state says the run stopped before the first iteration."""
    import run_hull_resistance as pipe
    from hullres import progress

    session = MagicMock(name="fluent")
    monkeypatch.setattr(pipe, "_params", lambda state, dry, cfg=None: {"speed": {"V": 1.0}})
    monkeypatch.setattr(pipe.sol, "setup_case", lambda cfg, params, mesh, out: {"case_setup": "c.cas.h5", "report_file": "r.out", "_solver": session})
    monkeypatch.setattr(pipe.sol, "run_case", lambda cfg, m, out, it, should_stop=None: dict(m, stopped="discard", stopped_before_first_block="save", iterations_run=0))
    state = {"mesh_file": "m.msh.h5", "hull_params": "x.json", "case_data_final": "old.dat.h5"}
    with pytest.raises(progress.StoppedByUser) as e:
        pipe.stage_solve({"solver": {}}, tmp_path, state, False, 10, False, should_stop=lambda: "save")
    assert str(e.value) == "discard" and state["stopped_before_first_iteration"] is True and state["solve_discarded"] is True
    assert "case_data_final" not in state and session.exit.called


def test_run_case_marks_a_stop_before_the_first_block(tmp_path):
    from hullres import solver_pyfluent as sol
    from test_progress_convergence import REPORT_NAMES, _solver_for_run_case

    solver, calls = _solver_for_run_case()
    manifest = {"_solver": solver, "iterations": 50, "report_names": REPORT_NAMES, "log": [], "zones": {"ship": ["ship"]}, "adaption": {}}
    m = sol.run_case({"project_name": "t", "solver": {"stop_check_every": 10}}, manifest, tmp_path / "early", should_stop=lambda: "save")
    assert calls == [] and m["stopped"] == "discard" and m["stopped_before_first_block"] == "save"


def test_worker_reports_a_stop_between_stages(tmp_path, monkeypatch):
    """K6 before the solve stage: Save pressed during the meshing ends the run before the solve, reported as
    a stop between stages, not as a saved state."""
    qtw = pytest.importorskip("qtpy.QtWidgets")
    if not _APP:
        _APP.append(qtw.QApplication.instance() or qtw.QApplication([]))
    import run_hull_resistance as pipe
    from hullres_gui.workers import PipelineWorker

    w = PipelineWorker({"work_dir": str(tmp_path / "run")}, ROOT, ["mesh", "solve", "post", "report"], dry_run=False)

    def fake_run_stages(cfg, stages, dry_run=False, iterations=None, setup_only=False, work=None, state=None,
                        on_stage_start=None, on_stage_done=None, should_stop=None):
        on_stage_start("mesh")
        w._stop = "save"                          # the user's Stop -> Save while Fluent Meshing runs
        on_stage_done("mesh")
        on_stage_start("solve")                   # refused: the run ends here
        return state

    monkeypatch.setattr(pipe, "run_stages", fake_run_stages)
    got = {}
    w.stopped.connect(lambda mode: got.setdefault("stopped", mode))
    w.finished_ok.connect(lambda st: got.setdefault("state", st))
    w.run()
    assert got["stopped"] == "stage" and got["state"]["stopped_by_user"] == "stage" and got["state"]["stopped_before_stage"] == "solve"


def test_run_finished_labels_say_what_the_stop_did():
    pytest.importorskip("qtpy")
    from hullres_gui.app import MainWindow

    def label(state):
        win = MagicMock()
        win._close_pending = False
        MainWindow._run_finished(win, state)
        return win.stage_lab.setText.call_args[0][0]

    assert label({"stopped_by_user": "discard", "stopped_before_first_iteration": True}) == "STOPPED BEFORE THE FIRST ITERATION · NOTHING KEPT"
    assert label({"stopped_by_user": "stage", "stopped_before_stage": "solve"}) == "STOPPED BEFORE THE SOLVE STAGE · NOTHING SOLVED, THE FINISHED STAGES ARE KEPT"
    assert label({"stopped_by_user": "discard", "study_stopped": {"stage": "sweep", "kept": 1, "of": 3, "point": 2, "discarded": True}}) \
        == "STOPPED · SWEEP ENDED AFTER 1 OF 3 SPEEDS · SPEED 2 DISCARDED"
    assert label({"stopped_by_user": "save"}) == "STOPPED (SAVE)" and label({}) == "PIPELINE FINISHED"


def test_closing_during_a_report_build_closes_when_it_is_done():
    """Closing the window while Build reports runs neither blocks the GUI nor destroys the running thread."""
    pytest.importorskip("qtpy")
    from hullres_gui.app import MainWindow

    class Win:
        def __init__(self):
            self._report_worker = MagicMock()
            self._report_worker.isRunning.return_value = True
            self.worker, self.logs, self.stage_lab = None, [], MagicMock()

        def log(self, m):
            self.logs.append(m)

    win, ev = Win(), MagicMock()
    MainWindow.closeEvent(win, ev)
    assert ev.ignore.called and not ev.accept.called and win._close_after_reports is True
    assert "closing when the reports are written" in win.logs[0] and not win._report_worker.wait.called


def test_dry_run_leaves_the_last_real_outcome(tmp_path, monkeypatch):
    """A dry run neither shows nor overwrites the outcome markers of the last real run."""
    import run_hull_resistance as pipe

    work = tmp_path / "run"
    work.mkdir()
    pipe.save_state(work, {"stopped_by_user": "discard", "solve_discarded": True, "stopped_before_first_iteration": True, "mesh_file": "m"})
    monkeypatch.setattr(pipe, "stage_report", lambda cfg, work, state, dry: state)
    out = pipe.run_stages({"work_dir": str(work)}, ["report"], dry_run=True, work=work, state=pipe.load_state(work))
    assert not any(k in out for k in pipe.OUTCOME_KEYS) and out["mesh_file"] == "m"
    disk = pipe.load_state(work)
    assert disk["stopped_by_user"] == "discard" and disk["stopped_before_first_iteration"] is True


def test_sweep_stop_before_the_first_block_is_recorded(tmp_path, monkeypatch):
    """K6 in a sweep: a stop while the first speed is set up keeps nothing, and the state says so."""
    import run_hull_resistance as pipe
    from hullres import post_pyfluent as post
    from hullres import solver_pyfluent as sol
    from hullres import sweep as sweep_mod
    from test_progress_convergence import REPORT_NAMES, _point_solver

    solver, calls = _point_solver()
    manifest = {"_solver": solver, "iterations": 200, "report_names": REPORT_NAMES, "log": [], "zones": {"ship": ["ship"]}, "adaption": {},
                "report_file": str(tmp_path / "c.out")}
    monkeypatch.setattr(sol, "setup_case", lambda cfg, p, mesh, out, solver=None: dict(manifest))
    monkeypatch.setattr(sol, "retarget_speed", lambda cfg, p, man, out: None)
    monkeypatch.setattr(post, "post_process", lambda *a, **k: {"full_ship": {"C_T": 0.0049}, "fluent": {}, "holtrop_mennen": {}})
    monkeypatch.setattr(sweep_mod, "aggregate", lambda rows, out, cfg, params: {"rows": rows, "n_speeds": len(rows)})
    params = {"hydrostatics": {"LWL": 3.014, "BWL": 0.3, "T": 0.19, "VOLM": 0.076, "CB": 0.44, "CP": 0.67, "CM": 0.67, "CWP": 0.67, "LCB_pct": 0.0, "WSA": 1.35},
              "fluids": {"water": {"rho": 998.2, "mu": 8.9e-4}}, "gravity": 9.81, "speed": {"V": 1.452}, "reference_values": {"velocity": 1.452}, "holtrop_mennen": {}}
    cfg = {"project_name": "t", "sweep": {"enabled": True, "speeds": [1.0, 1.3]}, "holtrop": {},
           "solver": {"iterations": 200, "stop_check_every": 25, "convergence": {"stop_on": "none"}}}
    summary = sweep_mod.run_sweep(cfg, params, "m.msh.h5", tmp_path, solver=solver, iterations=50, should_stop=lambda: "save")
    stop = summary["stop"]
    assert summary["stopped"] and stop["discarded"] and stop["before_first_iteration"] and stop["kept"] == 0 and stop["point"] == 1
    state = {}
    pipe._record_study_stop(state, summary, "sweep")
    assert state["stopped_before_first_iteration"] is True and state["stopped_by_user"] == "discard" and state["study_stopped"]["stage"] == "sweep"


def test_command_line_redraw_records_the_views(tmp_path, monkeypatch, capsys):
    """With the reports gated on the views the results record, a redraw from the command line records them."""
    from hullres import cfd_views

    work = tmp_path / "run"
    (work / "post").mkdir(parents=True)
    (work / "post" / "resistance_results.json").write_text(json.dumps({"iterations": 300, "surfaces_3d": {"npz": "post/surfaces_3d.npz"}}), encoding="utf-8")
    made = {"hull_cp": {"png": str(work / "post" / "views" / "hull_cp.png"), "title": "C_p"}, "flow_mid": {"skipped": "no plane"}}
    monkeypatch.setattr(cfd_views, "make_all", lambda w: made)
    cfd_views.main([str(work)])
    res = json.loads((work / "post" / "resistance_results.json").read_text(encoding="utf-8"))
    assert res["cfd_views"] == made and res["iterations"] == 300 and "hull_cp" in capsys.readouterr().out


def test_command_line_redraw_refuses_an_npz_the_results_do_not_own(tmp_path, monkeypatch, capsys):
    """Results whose post recorded no 3-D export: the npz on disk is an earlier post's, nothing is drawn or recorded."""
    from hullres import cfd_views

    work = tmp_path / "run"
    (work / "post").mkdir(parents=True)
    rp = work / "post" / "resistance_results.json"
    rp.write_text(json.dumps({"iterations": 300}), encoding="utf-8")
    before = rp.read_text(encoding="utf-8")
    monkeypatch.setattr(cfd_views, "make_all", lambda w: pytest.fail("drawn from an npz the results do not own"))
    with pytest.raises(SystemExit) as e:
        cfd_views.main([str(work)])
    assert e.value.code == 1 and rp.read_text(encoding="utf-8") == before and "not from the latest post-processing" in capsys.readouterr().out
