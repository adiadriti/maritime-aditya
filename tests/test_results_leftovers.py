"""0.14.0: what the earlier versions left out of the results and the mesh sequence — the moving mean, the shear and
pressure shares and the wall time in every report and the live charts, the data behind every picture as CSV, the
scene-and-chart layouts, the hull check of faces that cross each other, the progress bar of a warm-started speed, and
the mesh sequence in the set-up checks."""
import json
from pathlib import Path

import numpy as np
import pytest

from hullres import histories, hullcheck, layouts, progress, scene_data
from hullres import solver_pyfluent as sol
from test_divergence_retry import CFG, _blows_up_at_01, _fake_fluent, _manifest

trimesh = pytest.importorskip("trimesh")


def test_the_moving_mean_and_the_shares_of_the_drag():
    it, mm = histories.moving_mean(np.arange(10.0), 4)
    assert list(it) == [3, 4, 5, 6, 7, 8, 9] and mm[0] == pytest.approx(1.5) and mm[-1] == pytest.approx(7.5)
    assert len(histories.moving_mean([1.0, 2.0], 4)[1]) == 0                    # fewer samples than the window: no line
    y = np.r_[np.full(5, 2.0), np.nan, np.full(5, 2.0)]
    assert np.allclose(histories.moving_mean(y, 4)[1], 2.0)                    # a missing sample does not wipe out the window
    hist = {"iteration": np.array([1, 2, 3]), "cd_drag": np.array([-0.01, 0.008, 0.007]), "cf_friction": np.array([0.004, 0.004, 0.0035])}
    sh = histories.force_shares(hist)
    assert np.isnan(sh["shear_pct"][0]) and sh["shear_pct"][1] == pytest.approx(50.0) and sh["pressure_pct"][2] == pytest.approx(50.0)
    assert histories.force_shares({"iteration": np.array([1]), "cd_drag": np.array([0.01])}) is None


def test_the_solve_writes_its_wall_time_and_a_retry_leaves_no_replaced_row(tmp_path):
    solver, st, tsm = _fake_fluent(_blows_up_at_01)
    sol.run_case(CFG, _manifest(solver), tmp_path / "s")
    w = histories.read_wall_time(tmp_path / "s")
    assert w is not None and list(w["iteration"]) == list(range(1, 201))       # the iterations 61..100 once, from the retry
    assert np.all(np.diff(w["wall_time_s"]) >= 0)
    summ = histories.wall_summary(w)
    assert summ["iterations"] == 200 and summ["total_s"] >= 0
    # a continuation carries on from the time the file holds
    clock = histories.WallClock(tmp_path / "s", before=200)
    assert clock.offset == pytest.approx(w["wall_time_s"][-1]) and max(clock.rows) == 200
    clock.record(201)
    clock.write()
    assert histories.read_wall_time(tmp_path / "s")["iteration"][-1] == 201


def test_the_post_figures_and_the_html_charts(tmp_path):
    from hullres import post_pyfluent as post
    from hullres import report_html

    n = 400
    it = np.arange(1, n + 1)
    hist = {"iteration": it, "cd_drag": 0.007 + 0.001 / it, "cf_friction": 0.0035 + 0.0 * it, "rt_drag_force": 12 + 0 * it}
    wall = {"iteration": it.astype(float), "wall_time_s": 2.0 * it, "s_per_iteration": np.r_[np.nan, np.full(n - 1, 2.0)]}
    made = post.figures(tmp_path, hist, None, None, 4.0, None, lambda *a: None, window=100, wall=wall)
    names = {Path(p).name for p in made}
    assert {"convergence_cd_cf.png", "force_shares.png", "wall_time.png"} <= names
    figs = report_html.fig_monitors(hist, window=100)
    coef = next(f for f in figs if f.id == "fig_mon_coef")
    assert any("mean of the last 100" in tr["name"] for tr in coef.data)
    assert report_html.fig_shares(hist, 100) is not None and report_html.fig_wall_time(wall) is not None
    assert report_html.fig_wall_time(None) is None


def _fake_run(tmp_path):
    """A run folder with the surfaces of the post stage and two pictures."""
    work = tmp_path / "run"
    (work / "post" / "views").mkdir(parents=True)
    (work / "hydro").mkdir()
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, -1.0]])
    np.savez(work / "post" / "surfaces_3d.npz", hull_vertices=v, hull_cp=np.array([0.1, 0.2, 0.3, 0.4]),
             fs_vertices=np.column_stack([np.linspace(-2, 2, 60), np.linspace(0, 1, 60), 0.001 * np.sin(np.linspace(0, 6, 60))]),
             meta=json.dumps({"L": 4.0, "half_model": True}))
    (work / "hydro" / "hull_params.json").write_text(json.dumps({"hydrostatics": {"LWL": 4.0, "T": 0.2}, "speed": {"V": 1.5}}), encoding="utf-8")
    for k in ("hull_cp", "render_hull", "wave_plan"):
        (work / "post" / "views" / f"{k}.png").write_bytes(b"png")
    views = {k: {"png": str(work / "post" / "views" / f"{k}.png"), "title": k} for k in ("hull_cp", "render_hull", "wave_plan")}
    (work / "post" / "views" / "views.json").write_text(json.dumps(views), encoding="utf-8")
    return work


def test_every_picture_gets_the_numbers_it_was_drawn_from(tmp_path):
    work = _fake_run(tmp_path)
    made = scene_data.write_all(work, log=lambda *a: None)
    assert made["hull_cp"] == ["hull_cp.csv"] and made["render_hull"] == ["hull_cp.csv"]          # one file for one data set
    assert made["wave_plan"] == ["wave_plan.csv"]
    a = np.loadtxt(work / "post" / "views" / "hull_cp.csv", delimiter=",", skiprows=1)
    assert a.shape == (4, 4) and a[3, 3] == pytest.approx(0.4)
    head = (work / "post" / "views" / "wave_plan.csv").read_text(encoding="utf-8").splitlines()[0]
    assert head == "x_m,y_m,elevation_m,elevation_over_L"
    v = json.loads((work / "post" / "views" / "views.json").read_text(encoding="utf-8"))
    assert v["render_hull"]["csv"] == ["hull_cp.csv"]


def test_the_layouts_pair_a_scene_with_its_chart(tmp_path):
    work = _fake_run(tmp_path)
    (work / "post" / "wave_profile_hull.png").write_bytes(b"png")
    have = dict(layouts.available(work, json.loads((work / "post" / "views" / "views.json").read_text(encoding="utf-8"))))
    assert "free_surface" in have and "pressure" in have and "wake" not in have
    parts = layouts.resolve(work, "pressure", json.loads((work / "post" / "views" / "views.json").read_text(encoding="utf-8")))
    assert parts[0]["png"] and parts[1]["png"] is None                         # the resistance along the hull is not in this run


def test_faces_that_cross_each_other_are_found():
    a = trimesh.creation.box((1, 1, 1))
    b = trimesh.creation.box((0.5, 0.5, 2))
    b.apply_translation((0.2, 0.1, 0.3))
    x = hullcheck.self_intersections(trimesh.util.concatenate([a, b]))
    assert x["pairs"] > 0 and len(x["points"]) and x["skipped"] is None
    res = hullcheck.check(trimesh.util.concatenate([a, b]))
    assert not res["ok"] and any("cross each other" in p["what"] for p in res["problems"])
    # touching is not crossing: a box inside another, a closed sphere
    assert hullcheck.self_intersections(trimesh.util.concatenate([a, trimesh.creation.box((0.5, 0.5, 0.5))]))["pairs"] == 0
    assert hullcheck.self_intersections(trimesh.creation.icosphere(4))["pairs"] == 0
    # beyond the limits of the quick check it says so instead of taking minutes
    s = hullcheck.self_intersections(trimesh.creation.icosphere(4), max_pairs=10)
    assert s["pairs"] == 0 and "python -m hullres.hullcheck" in s["skipped"]


def test_a_warm_started_speed_counts_its_own_iterations():
    class _T:
        def register_callback(self, cb):
            self.cb = cb
            return 1

        def unregister_callback(self, i):
            pass

    class _S:
        transcript = _T()
    progress.reset(["solve"])
    seen = []
    h = progress.attach_transcript(_S(), iterations=100, report_names=["cd_drag"], on_record=lambda r: seen.append(r["iteration"]), offset=500)
    from test_progress_convergence import HEADER

    _S.transcript.cb(HEADER + "\n  501  1.0e-03  1.0e-06  1.0e-06  1.0e-06  1.0e-05  1.0e-05  1.0e-05  4.0e-01  1.8e+02  2.8e+01  3.5e-03 -3.0e-05  "
                     "5.0e-01  3.4e+00  4.9e-03  0:10:00 99")
    h.detach()
    assert seen == [501] and progress.snapshot()["iteration"] == 1 and progress.snapshot()["iterations"] == 100


def test_the_set_up_checks_name_the_mesh_sequence(tmp_path):
    import yaml

    import run_hull_resistance as pipe
    from hullres import checks

    root = Path(__file__).resolve().parents[1]
    cfg = pipe.resolve_config_paths(yaml.safe_load(open(root / "config.yaml", encoding="utf-8")), root)
    cfg["work_dir"] = str(tmp_path / "run")
    cfg["database"]["path"] = str(tmp_path / "index.sqlite")
    cfg["sequence"] = dict(cfg.get("sequence") or {}, enabled=True)
    state = pipe.stage_hydro(cfg, Path(cfg["work_dir"]), {}, False)
    params = json.loads(Path(state["hull_params"]).read_text(encoding="utf-8"))
    rep = checks.run_setup_checks(cfg, params)
    row = next(c for c in rep.checks if c.name == "Mesh sequence")
    assert row.status == "info" and "5 meshes" in row.detail and "sinkage and trim have settled" in row.detail
