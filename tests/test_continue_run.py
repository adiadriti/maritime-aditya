"""Continuing a solve: what it can start from, the report file and the transcript history across the
two Fluent sessions, and the continuation itself against a mock session (no Fluent needed)."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from hullres import progress
from hullres import solver_pyfluent as sol
from hullres.post_pyfluent import parse_report_file, report_history

ROOT = Path(__file__).resolve().parents[1]
HEADER = "  iter  continuity  x-velocity  y-velocity  z-velocity           k       omega    vf-water   yplus_min   yplus_max   yplus_avg  cf_frictio    cm_pitch  cz_vertica  rt_drag_fo     cd_drag     time/iter"
REPORT_NAMES = ["cd_drag", "rt_drag_force", "cz_vertical", "cm_pitch", "cf_friction", "yplus_avg", "yplus_max", "yplus_min"]


def _line(it: int, left: int = 10) -> str:
    return (f"{it:6d}  5.8639e-03  5.1142e-07  2.1887e-07  4.0016e-07  3.7537e-06  3.2162e-06  7.1114e-06  4.3591e-01  1.8216e+02  2.8171e+01"
            f"  3.5601e-03 -3.5656e-05  4.9958e-01  3.4665e+00  {4.8e-3 + 1e-6 * it:.4e}  0:00:10 {left}")


def _transcript(path: Path, first: int, last: int, mtime: float) -> Path:
    path.write_text("\n".join([HEADER] + [_line(i) for i in range(first, last + 1)]) + "\n", encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path


def _report(path: Path, first: int, last: int) -> Path:
    rows = ['"coefficients-rfile"', '"Iteration" "cd_drag etc.."', '("Iteration" "cd_drag" "cf_friction")']
    rows += [f"{i} {0.005 + 1e-6 * i} 0.0035" for i in range(first, last + 1)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _touch(path: Path, mtime: float, size: int = 8) -> Path:
    path.write_bytes(b"x" * size)
    os.utime(path, (mtime, mtime))
    return path


# ---------------------------------------------------------------------------------------------------
def test_find_restart_takes_the_newest_state_of_the_current_set_up(tmp_path):
    d = tmp_path / "solver"
    assert sol.find_restart(d) is None                               # no folder
    d.mkdir()
    assert sol.find_restart(d) is None                               # nothing in it
    t = time.time() - 5000
    # an earlier solve's final pair, then the case is set up again: the old pair belongs to another case
    _touch(d / "hull_final.cas.h5", t), _touch(d / "hull_final.dat.h5", t)
    _touch(d / "hull_setup.cas.h5", t + 100)
    assert sol.find_restart(d) is None
    # the solve of this set-up ends: its case+data are what a continuation starts from
    _touch(d / "hull_final.cas.h5", t + 900), _touch(d / "hull_final.dat.h5", t + 900)
    (d / "solver_manifest.json").write_text(json.dumps({"iterations_run": 300}), encoding="utf-8")
    rs = sol.find_restart(d)
    assert rs["kind"] == "final" and rs["iteration"] == 300 and rs["blocked"] is None and "iteration 300" in rs["label"]
    # an autosave of the same solve is older and lower: the final state wins
    _touch(d / "hull_autosave-0250.dat.h5", t + 700)
    assert sol.find_restart(d)["kind"] == "final"
    # a continuation was killed after it autosaved at 500: that autosave is newer and further than the final state
    _touch(d / "hull_autosave-0500.dat.h5", t + 2000)
    rs = sol.find_restart(d)
    assert rs["kind"] == "autosave" and rs["iteration"] == 500 and rs["data"].endswith("hull_autosave-0500.dat.h5")
    assert rs["case"].endswith("hull_setup.cas.h5")                  # no case was autosaved: the case of the set-up
    _touch(d / "hull_autosave-0500.cas.h5", t + 2000)
    assert sol.find_restart(d)["case"].endswith("hull_autosave-0500.cas.h5")
    # the mesh was generated again after that state: continuing would silently use the old mesh
    mesh = _touch(tmp_path / "hull.msh.h5", t + 3000)
    assert "mesh was generated again" in sol.find_restart(d, mesh)["blocked"]
    assert sol.find_restart(d, _touch(tmp_path / "old.msh.h5", t))["blocked"] is None


def test_a_solve_that_never_finished_continues_from_its_autosave(tmp_path):
    d = tmp_path / "solver"
    d.mkdir()
    t = time.time() - 1000
    _touch(d / "hull_setup.cas.h5", t)
    _touch(d / "hull_autosave-1000.dat.h5", t + 300), _touch(d / "hull_autosave-0500.dat.h5", t + 200)
    rs = sol.find_restart(d)
    assert rs["kind"] == "autosave" and rs["iteration"] == 1000 and "did not finish" in rs["label"]
    _touch(d / "empty_autosave-1500.dat.h5", t + 400, size=0)        # a file Fluent was still writing when it died
    assert sol.find_restart(d)["iteration"] == 1000


def test_report_file_of_a_continuation_is_merged(tmp_path):
    main, part = _report(tmp_path / "coefficients.out", 1, 300), _report(tmp_path / "coefficients_from_300.out", 301, 320)
    time.sleep(0.02)
    os.utime(part, None)                                             # the continuation is still writing: newer than the report file
    live = report_history(main)
    assert len(live["iteration"]) == 320 and live["iteration"][-1] == 320        # the monitors show the whole history meanwhile
    assert sol.merge_report_part(main, part) == 20
    h = parse_report_file(main)
    assert list(h) == ["iteration", "cd_drag", "cf_friction"] and len(h["iteration"]) == 320
    assert np.array_equal(h["iteration"], np.arange(1, 321))
    assert len(report_history(main)["iteration"]) == 320             # merged: the part is not counted twice
    # a restart from an autosave repeats iterations the killed session had already written: they are replaced
    main, part = _report(tmp_path / "c2.out", 1, 730), _report(tmp_path / "c2_from_500.out", 501, 520)
    assert sol.merge_report_part(main, part) == 20
    assert np.array_equal(parse_report_file(main)["iteration"], np.arange(1, 521))
    # a session that counted from 1 again carries on after the old rows
    main, part = _report(tmp_path / "c3.out", 1, 300), _report(tmp_path / "c3_from_300.out", 1, 10)
    sol.merge_report_part(main, part)
    assert np.array_equal(parse_report_file(main)["iteration"], np.arange(1, 311))
    assert sol.merge_report_part(main, tmp_path / "missing.out") == 0


def test_transcript_history_joins_the_sessions_of_a_continued_solve(tmp_path):
    t = time.time() - 1000
    _transcript(tmp_path / "fluent-1.trn", 1, 300, t)
    (tmp_path / "fluent-2.trn").write_text("a session that only read the case for post-processing\n", encoding="utf-8")
    os.utime(tmp_path / "fluent-2.trn", (t + 100, t + 100))
    new = tmp_path / "fluent-3.trn"
    new.write_text("\n".join([HEADER, _line(300)] + [_line(i) for i in range(301, 321)]) + "\n", encoding="utf-8")   # Fluent prints 300 again
    os.utime(new, (t + 200, t + 200))
    assert progress.latest_transcript(tmp_path) == new
    h = progress.parse_transcript_file(new, REPORT_NAMES)
    assert h["iteration"] == list(range(1, 321)) and len(h["residuals"]["continuity"]) == 320 and len(h["monitors"]["cd_drag"]) == 320
    assert progress.parse_transcript_file(new, REPORT_NAMES, join_earlier=False)["iteration"] == list(range(300, 321))
    # a first solve is not joined to anything
    assert progress.parse_transcript_file(tmp_path / "fluent-1.trn", REPORT_NAMES)["iteration"] == list(range(1, 301))


# ---------------------------------------------------------------------------------------------------
def _writes(solver, content: bytes = b"state"):
    """The mock session writes its case (and data) files, as Fluent does."""
    solver.settings.file.write.side_effect = lambda file_type, file_name: [Path(str(file_name).replace(".cas.h5", ext)).write_bytes(content)
                                                                            for ext in ((".cas.h5", ".dat.h5") if file_type == "case-data" else (".cas.h5",))]
    return solver


@pytest.fixture()
def solved(tmp_path):
    """A solver folder as a ten-iteration solve leaves it (mock session), with its files on disk."""
    stl = ROOT / "examples" / "wigley" / "wigley_half.stl"
    if not stl.exists():
        pytest.skip("run tools/make_wigley_hull.py first")
    from hullres.hydrostatics import compute_parametric_setup
    from test_smoke_mock_sessions import make_solver

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    cfg["solver"]["stop_check_every"] = 5
    params = compute_parametric_setup(cfg, stl, tmp_path / "hydro")
    zones = {"pressure_inlet": ["inflow_1"], "pressure_outlet": ["outflow_1"], "wall": ["ship_1"],
             "symmetry": ["side_1", "midplane", "top", "bottom"], "interior": ["interface", "interior-fluid"], "velocity_inlet": [], "outflow": []}
    d = tmp_path / "solver"
    solver = make_solver(zones)
    name = cfg.get("project_name", "hull")
    _writes(solver)
    m = sol.setup_case(cfg, params, "dummy.msh.h5", d, solver=solver)
    m = sol.run_case(cfg, m, d, iterations=10)
    _report(d / "coefficients.out", 1, 10)
    assert (d / f"{name}_final.dat.h5").exists() and m["iterations_total"] == 10
    return cfg, params, d, name, zones


def test_continue_case_reads_the_state_and_carries_the_history_on(solved):
    from test_smoke_mock_sessions import make_solver

    cfg, _params, d, name, zones = solved
    rs = sol.find_restart(d)
    assert rs["kind"] == "final" and rs["iteration"] == 10
    solver = _writes(make_solver(zones), b"continued")
    rfile = solver.settings.solution.monitor.report_files.__getitem__.return_value
    done = []

    def iterate(iter_count):
        first = 10 + sum(done) + 1                                    # Fluent goes on counting from the saved state
        with open(rfile.file_name, "a", encoding="utf-8") as fh:
            if not done:
                fh.write('"coefficients-rfile"\n("Iteration" "cd_drag" "cf_friction")\n')
            fh.writelines(f"{i} 0.0051 0.0035\n" for i in range(first, first + iter_count))
        done.append(iter_count)

    solver.settings.solution.run_calculation.iterate.side_effect = iterate
    final_before = (d / f"{name}_final.dat.h5").stat().st_mtime_ns
    cfg["solver"]["time_scale_factor"] = 0.05                        # continue more gently than the solve was set up
    progress.reset(["continue"], work_dir=None)
    seen = []
    progress.add_sink(seen.append)
    try:
        m = sol.continue_case(cfg, d, 8, solver=solver)
    finally:
        progress.remove_sink(seen.append)
    solver.settings.file.read_case_data.assert_called_once()
    assert solver.settings.file.read_case_data.call_args.kwargs["file_name"].endswith(f"{name}_final.cas.h5")
    solver.settings.file.read_mesh.assert_not_called()               # nothing is set up or initialised again
    solver.settings.solution.initialization.standard_initialize.assert_not_called()
    assert Path(rfile.file_name).name == "coefficients_from_10.out"
    assert solver.settings.solution.run_calculation.pseudo_time_settings.time_step_method.time_step_size_scale_factor == 0.05
    assert done == [5, 3] and m["iterations_run"] == 8 and m["iterations_total"] == 18 and m["stopped"] is None
    assert m["continued_from"] == {"kind": "final", "data": rs["data"], "iteration": 10, "iterations": 8}
    # the report file of the solve holds the whole history again; the progress counted on from the saved state
    h = parse_report_file(Path(m["report_file"]))
    assert Path(m["report_file"]).name == "coefficients.out" and np.array_equal(h["iteration"], np.arange(1, 19))
    assert any(s.get("iterations") == 18 and s.get("iteration") == 10 for s in seen) and any(s.get("task") == "continuing the solve" for s in seen)
    # the new state replaced the old one, nothing is left set aside, and a second continuation starts where this one ended
    assert (d / f"{name}_final.dat.h5").read_bytes() == b"continued" and (d / f"{name}_final.dat.h5").stat().st_mtime_ns >= final_before
    assert not list(d.glob("*.previous"))
    man = json.loads((d / "solver_manifest.json").read_text(encoding="utf-8"))
    assert man["iterations_total"] == 18 and man["continued_from"]["iteration"] == 10 and "_solver" not in man
    assert sol.find_restart(d)["iteration"] == 18


def test_a_discarded_or_failed_continuation_leaves_the_solve_as_it_was(solved):
    from test_smoke_mock_sessions import make_solver

    cfg, _params, d, name, zones = solved
    before = (d / "solver_manifest.json").read_text(encoding="utf-8")
    rows = (d / "coefficients.out").read_text(encoding="utf-8")
    # stop and discard at the first check: nothing of the continuation is kept
    solver = make_solver(zones)
    m = sol.continue_case(cfg, d, 20, should_stop=lambda: "discard", solver=solver)
    assert m["stopped"] == "discard"
    solver.settings.file.write.assert_not_called()
    assert (d / "solver_manifest.json").read_text(encoding="utf-8") == before and (d / "coefficients.out").read_text(encoding="utf-8") == rows
    assert not list(d.glob("coefficients_from_*.out")) and sol.find_restart(d)["iteration"] == 10
    # the write of the new state fails: the state it started from is on disk again, under its own name
    solver = make_solver(zones)
    solver.settings.file.write.side_effect = OSError("disk full")
    with pytest.raises(OSError):
        sol.continue_case(cfg, d, 5, solver=solver)
    assert (d / f"{name}_final.cas.h5").read_bytes() == b"state" and (d / f"{name}_final.dat.h5").exists() and not list(d.glob("*.previous"))
    assert (d / "solver_manifest.json").read_text(encoding="utf-8") == before
    # nothing to continue, and a count that makes no sense, are said plainly
    with pytest.raises(RuntimeError, match="nothing to continue"):
        sol.continue_case(cfg, d.parent / "nowhere", 5, solver=make_solver(zones))
    with pytest.raises(RuntimeError, match="at least 1"):
        sol.continue_case(cfg, d, 0, solver=make_solver(zones))


def test_continue_stage_dry_run_and_refusals(solved, capsys):
    import run_hull_resistance as pipe

    cfg, params, d, _name, _zones = solved
    work = d.parent
    state = {"hull_params": str(work / "hydro" / "hull_params.json")}
    assert Path(state["hull_params"]).exists()
    pipe.run_stages(cfg, ["continue"], dry_run=True, iterations=250, work=work, state=dict(state))
    out = capsys.readouterr().out
    assert "[dry-run] continue: 250 more iterations from the state the last solve ended with, iteration 10" in out
    empty = work / "other"
    (empty / "hydro").mkdir(parents=True)
    (empty / "hydro" / "hull_params.json").write_text((work / "hydro" / "hull_params.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(SystemExit, match="nothing to continue"):
        pipe.run_stages(cfg, ["continue"], work=empty, state={"hull_params": str(empty / "hydro" / "hull_params.json")})
