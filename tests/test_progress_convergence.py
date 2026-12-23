"""Progress reporting, the Fluent transcript parser, the two convergence marks and the cooperative
stop inside the solve (all without Fluent: the transcript lines are the real ones of a 2026 R1 run)."""
import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from hullres import progress
from hullres.convergence import ConvergenceMonitor, ConvergenceSettings, assess_from_files

HEADER = "  iter  continuity  x-velocity  y-velocity  z-velocity           k       omega    vf-water   yplus_min   yplus_max   yplus_avg  cf_frictio    cm_pitch  cz_vertica  rt_drag_fo     cd_drag     time/iter"
LINE_948 = "   948  5.8639e-03  5.1142e-07  2.1887e-07  4.0016e-07  3.7537e-06  3.2162e-06  7.1114e-06  4.3591e-01  1.8216e+02  2.8171e+01  3.5601e-03 -3.5656e-05  4.9958e-01  3.4665e+00  4.8754e-03  3:48:13 2052"
REPORT_NAMES = ["cd_drag", "rt_drag_force", "cz_vertical", "cm_pitch", "cf_friction", "yplus_avg", "yplus_max", "yplus_min"]


def test_transcript_parser_reads_header_and_iteration_lines():
    p = progress.TranscriptParser(REPORT_NAMES)
    assert p.feed("Writing to report file ...") is None
    assert p.feed(HEADER) is None
    assert p.residual_names == ["continuity", "x-velocity", "y-velocity", "z-velocity", "k", "omega", "vf-water"]
    # Fluent truncates report names to ten characters in the header: they are mapped back
    assert p.monitor_names == ["yplus_min", "yplus_max", "yplus_avg", "cf_friction", "cm_pitch", "cz_vertical", "rt_drag_force", "cd_drag"]
    rec = p.feed(LINE_948)
    assert rec["iteration"] == 948 and rec["iterations_remaining"] == 2052 and rec["fluent_time_remaining"] == "3:48:13"
    assert rec["residuals"]["continuity"] == pytest.approx(5.8639e-3) and rec["residuals"]["vf-water"] == pytest.approx(7.1114e-6)
    assert rec["monitors"]["cd_drag"] == pytest.approx(4.8754e-3) and rec["monitors"]["cm_pitch"] == pytest.approx(-3.5656e-5)
    assert p.feed("     done.") is None


def test_report_state_rate_eta_and_file(tmp_path):
    progress.reset(["hydro", "solve", "post"], work_dir=tmp_path)
    st = progress.report(stage="solve", stage_index=1, task="solving", iterations=100, iteration=0)
    assert st["stage_count"] == 3 and st["fraction"] == pytest.approx(1 / 3)
    progress.report(iteration=10)
    time.sleep(0.05)
    st = progress.report(iteration=20)
    assert st["rate_s_per_iter"] is not None and st["rate_s_per_iter"] > 0
    assert st["eta_s"] == pytest.approx(80 * st["rate_s_per_iter"], rel=1e-6)
    assert st["fraction"] == pytest.approx((1 + 0.2) / 3)
    assert "iteration 20/100" in st["summary"]
    st = progress.report(finished=True, force=True)
    assert st["fraction"] == 1.0
    data = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert data["finished"] is True and data["stage"] == "solve"


def test_report_sweep_points_and_sinks():
    seen = []
    progress.reset(["sweep"], work_dir=None)
    progress.add_sink(seen.append)
    try:
        progress.report(stage="sweep", point=2, points=4, point_label="V = 1.3 m/s", iterations=100, iteration=50)
    finally:
        progress.remove_sink(seen.append)
    st = seen[-1]
    assert st["fraction"] == pytest.approx((1 + 0.5) / 4) and "point 2/4" in st["summary"]
    # a sink that raises never breaks the report
    progress.add_sink(lambda s: 1 / 0)
    try:
        progress.report(iteration=60)
    finally:
        progress._sinks.clear()


def test_convergence_marks_and_policies():
    s = ConvergenceSettings(residual_target=1e-3, quantity="cd_drag", window=20, tolerance_pct=1.0, min_iterations=10, stop_on="none")
    m = ConvergenceMonitor(s)
    for it in range(1, 61):
        res = {"continuity": 0.1 * 0.8 ** it, "x-velocity": 1e-6, "vf-water": 1e-5}
        cd = 0.005 + (0.002 * np.exp(-it / 8.0))                      # settles towards 0.005
        m.feed({"iteration": it, "residuals": res, "monitors": {"cd_drag": cd, "rt_drag": 3.4}})
    st = m.state
    assert st["numerical"]["converged"] and st["numerical"]["iteration"] is not None
    assert st["engineering"]["converged"] and st["engineering"]["quantity"] == "cd_drag"
    assert st["engineering"]["band_pct"] < 1.0 and st["engineering"]["drift_pct"] < 0.5
    assert st["numerical"]["first_reached"] == 21 and st["engineering"]["first_reached"] > 20
    assert st["should_stop"] is False                               # policy none: the full run
    for policy, expect in (("numerical", True), ("engineering", True), ("either", True), ("both", True)):
        m2 = ConvergenceMonitor(ConvergenceSettings(residual_target=1e-3, window=20, tolerance_pct=1.0, min_iterations=10, stop_on=policy))
        m2.feed_history(m.iterations, m.residuals, {"cd_drag": m.quantity})
        assert m2.should_stop() is expect, policy


def test_convergence_not_before_min_iterations_and_drift_blocks_the_mark():
    s = ConvergenceSettings(residual_target=1e-3, window=20, tolerance_pct=1.0, min_iterations=100, stop_on="either")
    m = ConvergenceMonitor(s)
    for it in range(1, 61):
        m.feed({"iteration": it, "residuals": {"continuity": 1e-5}, "monitors": {"cd_drag": 0.005}})
    assert not m.state["numerical"]["converged"] and not m.state["engineering"]["converged"] and not m.should_stop()
    # a level shift inside the band is not "converged": the half-window means differ by more than half the tolerance
    m = ConvergenceMonitor(ConvergenceSettings(window=20, tolerance_pct=1.0, min_iterations=10))
    for it in range(1, 41):
        m.feed({"iteration": it, "residuals": {"continuity": 1e-2}, "monitors": {"cd_drag": 0.005 if it <= 30 else 0.005 * 1.007}})
    assert 0.5 < m.state["engineering"]["band_pct"] < 1.0 and m.state["engineering"]["drift_pct"] > 0.5
    assert not m.state["engineering"]["converged"]
    assert not m.state["numerical"]["converged"] and m.state["numerical"]["worst_equation"] == "continuity"


def test_assess_from_files(tmp_path):
    trn = tmp_path / "fluent-1.trn"
    lines = [HEADER]
    for it in range(1, 301):
        cd = 0.0049 + 0.0001 * np.exp(-it / 30.0)
        lines.append(f"  {it:4d}  {1e-2 * 0.98 ** it:.4e}  1.0000e-06  1.0000e-06  1.0000e-06  1.0000e-05  1.0000e-05  1.0000e-05  "
                     f"4.0000e-01  1.8000e+02  2.8000e+01  3.5000e-03 -3.0000e-05  5.0000e-01  3.4000e+00  {cd:.4e}  0:10:00 {300 - it}")
    trn.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rf = tmp_path / "coefficients.out"
    rf.write_text('"coefficients-rfile"\n("Iteration" "cd_drag" "cf_friction")\n' + "\n".join(f"{it} {0.0049 + 0.0001 * np.exp(-it / 30.0):.6e} 0.0035" for it in range(1, 301)) + "\n", encoding="utf-8")
    st = assess_from_files(rf, trn, ConvergenceSettings(window=100, tolerance_pct=0.5, min_iterations=50, stop_on="both"), REPORT_NAMES)
    assert st["iterations_assessed"] == 300 and st["numerical"]["converged"] and st["engineering"]["converged"]
    assert st["engineering"]["quantity"] == "cd_drag" and st["should_stop"]
    tr = progress.parse_transcript_file(trn, REPORT_NAMES)
    assert len(tr["iteration"]) == 300 and "vf-water" in tr["residuals"] and tr["monitors"]["cd_drag"][-1] == pytest.approx(0.0049, rel=1e-3)


def _solver_for_run_case(lines_per_iterate=None):
    solver = MagicMock(name="solver")
    rc = solver.settings.solution.run_calculation
    calls = []

    def iterate(iter_count):
        calls.append(int(iter_count))
        cb = solver.transcript.register_callback.call_args[0][0]
        start = sum(calls[:-1])
        if lines_per_iterate is not None:
            for it in range(start + 1, start + int(iter_count) + 1):
                cb(lines_per_iterate(it))
    rc.iterate.side_effect = iterate
    return solver, calls


def test_run_case_stops_between_blocks_and_keeps_or_discards(tmp_path):
    from hullres import solver_pyfluent as sol

    cfg = {"project_name": "t", "solver": {"stop_check_every": 10}}
    for mode, written in (("save", True), ("discard", False)):
        solver, calls = _solver_for_run_case()
        manifest = {"_solver": solver, "iterations": 50, "report_names": REPORT_NAMES, "log": [], "zones": {"ship": ["ship"]}, "adaption": {}}
        n = {"calls": 0}

        def should_stop():
            n["calls"] += 1                    # polled once before the first block, then after every block
            return mode if n["calls"] >= 4 else None
        m = sol.run_case(cfg, manifest, tmp_path / mode, should_stop=should_stop)
        assert calls == [10, 10, 10] and m["iterations_run"] == 30 and m["stopped"] == mode
        assert solver.settings.file.write.called is written
        assert (tmp_path / mode / "solver_manifest.json").exists()
        solver.transcript.unregister_callback.assert_called_once()
    # a stop that arrived before the first block (set-up, a sweep point being re-targeted): nothing runs, nothing is kept
    solver, calls = _solver_for_run_case()
    manifest = {"_solver": solver, "iterations": 50, "report_names": REPORT_NAMES, "log": [], "zones": {"ship": ["ship"]}, "adaption": {}}
    m = sol.run_case(cfg, manifest, tmp_path / "early", should_stop=lambda: "save")
    assert calls == [] and m["iterations_run"] == 0 and m["stopped"] == "discard"
    assert not solver.settings.file.write.called


def test_run_case_auto_stops_on_convergence(tmp_path):
    from hullres import solver_pyfluent as sol

    def line(it):
        cd = 0.0049                                                    # perfectly steady from the start
        return (HEADER + "\n" if it == 1 else "") + f"  {it:4d}  1.0000e-04  1.0000e-06  1.0000e-06  1.0000e-06  1.0000e-05  1.0000e-05  1.0000e-05  " \
            f"4.0000e-01  1.8000e+02  2.8000e+01  3.5000e-03 -3.0000e-05  5.0000e-01  3.4000e+00  {cd:.4e}  0:10:00 {500 - it}"
    cfg = {"project_name": "t", "solver": {"stop_check_every": 25, "convergence": {"stop_on": "both", "window": 20, "tolerance_pct": 0.5, "min_iterations": 40, "residual_target": 1e-3}}}
    solver, calls = _solver_for_run_case(line)
    manifest = {"_solver": solver, "iterations": 500, "report_names": REPORT_NAMES, "log": [], "zones": {"ship": ["ship"]}, "adaption": {}}
    m = sol.run_case(cfg, manifest, tmp_path / "conv")
    assert m["stopped"] == "converged" and m["iterations_run"] == 50 and calls == [25, 25]
    assert m["convergence"]["numerical"]["converged"] and m["convergence"]["engineering"]["converged"]
    assert solver.settings.file.write.called
    # with the policy "none" the full count runs
    cfg["solver"]["convergence"]["stop_on"] = "none"
    solver, calls = _solver_for_run_case(line)
    manifest = {"_solver": solver, "iterations": 100, "report_names": REPORT_NAMES, "log": [], "zones": {"ship": ["ship"]}, "adaption": {}}
    m = sol.run_case(cfg, manifest, tmp_path / "full")
    assert m["stopped"] is None and m["iterations_run"] == 100 and sum(calls) == 100


def test_run_case_freezes_adaption_at_the_right_block(tmp_path):
    from hullres import solver_pyfluent as sol

    cfg = {"project_name": "t", "solver": {"stop_check_every": 30}}
    solver, calls = _solver_for_run_case()
    manifest = {"_solver": solver, "iterations": 100, "report_names": [], "log": [], "zones": {}, "adaption": {"enabled": True, "stop_after_iteration": 45}}
    sol.run_case(cfg, manifest, tmp_path / "ad")
    assert calls == [30, 15, 30, 25]
    solver.settings.mesh.adapt.set.dynamic_adaption.assert_called_once_with(enable=False)


def test_attach_transcript_keeps_the_known_total_across_blocks():
    """Block-wise iterate() calls: Fluent prints the iterations left in the block, which must not
    replace the configured total (observed live: a 60-iteration solve shown as 12/20)."""
    progress.reset(["solve"], work_dir=None)
    solver = MagicMock(name="solver")
    handle = progress.attach_transcript(solver, iterations=60, report_names=REPORT_NAMES)
    cb = solver.transcript.register_callback.call_args[0][0]
    cb(HEADER)
    cb("    12  1.0684e-01  1.0000e-06  1.0000e-06  1.0000e-06  1.0000e-05  1.0000e-05  1.0000e-05  "
       "4.0000e-01  1.8000e+02  2.8000e+01  3.5000e-03 -3.0000e-05  5.0000e-01  3.4000e+00  4.9000e-03  0:02:53 8")
    st = progress.snapshot()
    assert st["iterations"] == 60 and st["iteration"] == 12 and "iteration 12/60" in st["summary"]
    handle.detach()
    # without a known total the block count is the best available estimate
    progress.reset(["solve"], work_dir=None)
    handle = progress.attach_transcript(solver, iterations=None, report_names=REPORT_NAMES)
    cb = solver.transcript.register_callback.call_args[0][0]
    cb(HEADER)
    cb("    12  1.0684e-01  1.0000e-06  1.0000e-06  1.0000e-06  1.0000e-05  1.0000e-05  1.0000e-05  "
       "4.0000e-01  1.8000e+02  2.8000e+01  3.5000e-03 -3.0000e-05  5.0000e-01  3.4000e+00  4.9000e-03  0:02:53 8")
    assert progress.snapshot()["iterations"] == 20
    handle.detach()


def test_session_registry_interrupt_and_terminate():
    progress.reset([], work_dir=None)
    s = MagicMock(name="session")
    s._fluent_connection = object()
    progress.register_session(s)
    assert s in progress.sessions()
    assert progress.interrupt_sessions() >= 1
    s.settings.solution.run_calculation.interrupt.assert_called_with(interrupt_at="end of iteration")
    assert progress.terminate_sessions() >= 1
    s.force_exit.assert_called_once()
    assert s not in progress.sessions()
    # a session launched after the Terminate request is killed as soon as it registers
    late = MagicMock(name="late")
    late._fluent_connection = object()
    with pytest.raises(progress.StoppedByUser):
        progress.register_session(late)
    late.force_exit.assert_called_once()
    progress.reset([], work_dir=None)                       # the next run starts clean
    progress.register_session(MagicMock(name="fresh", _fluent_connection=object()))
    assert len(progress.sessions()) == 1


def test_reset_without_work_dir_disables_the_file(tmp_path):
    progress.reset(["solve"], work_dir=tmp_path)
    progress.report(stage="solve", force=True)
    assert (tmp_path / "progress.json").exists()
    stamp = (tmp_path / "progress.json").stat().st_mtime_ns
    progress.reset(["hydro"], work_dir=None)                # a dry run must not overwrite the previous run's file
    progress.report(stage="hydro", finished=True, force=True)
    assert (tmp_path / "progress.json").stat().st_mtime_ns == stamp


def test_parser_exact_names_and_malformed_lines():
    p = progress.TranscriptParser(["cd_drag_2", "cd_drag", "rt_drag_force_2", "rt_drag_force"])
    assert p._full_name("cd_drag") == "cd_drag" and p._full_name("rt_drag_fo") == "rt_drag_force"
    p.feed(HEADER)
    short = "   948  5.8639e-03  5.1142e-07  2.1887e-07  4.0016e-07  3.7537e-06  3.2162e-06  7.1114e-06  4.3591e-01  3:48:13 2052"
    assert p.feed(short) is None                             # fewer values than header columns: never mis-assigned
    assert p.feed(LINE_948)["monitors"]["cd_drag"] == pytest.approx(4.8754e-3)
    m = ConvergenceMonitor(ConvergenceSettings(quantity="cd_drag", window=10, min_iterations=1))
    m.feed({"iteration": 1, "residuals": {}, "monitors": {"cd_drag_2": 1.0, "cd_drag": 0.005}})
    assert m.quantity_name == "cd_drag" and m.quantity[-1] == 0.005


def test_engineering_mark_rejects_a_steady_ramp():
    # a ramp of 0.45 % across the window passes the band and the half-window test; the trend test catches it
    m = ConvergenceMonitor(ConvergenceSettings(window=20, tolerance_pct=0.5, min_iterations=10))
    for it in range(1, 41):
        m.feed({"iteration": it, "residuals": {"continuity": 1e-4}, "monitors": {"cd_drag": 0.005 * (1 + 0.000225 * it)}})
    eng = m.state["engineering"]
    assert eng["band_pct"] < 0.5 and eng["drift_pct"] <= 0.25 and eng["trend_pct"] > 0.125 and not eng["converged"]
    m2 = ConvergenceMonitor(ConvergenceSettings(window=20, tolerance_pct=0.5, min_iterations=10))
    for it in range(1, 41):
        m2.feed({"iteration": it, "residuals": {"continuity": 1e-4}, "monitors": {"cd_drag": 0.005 * (1 + 0.0005 * np.sin(it))}})
    assert m2.state["engineering"]["converged"]


def _point_solver(converge_at=None):
    """A solver mock whose transcript shows a perfectly steady drag from the start (auto-stop fires).
    Like Fluent after a re-initialisation, every new run_case (new transcript callback) restarts the
    iteration numbering at 1 and prints the header again."""
    solver = MagicMock(name="solver")
    calls = []
    cur = {"cb": None, "done": 0}

    def iterate(iter_count):
        calls.append(int(iter_count))
        cb = solver.transcript.register_callback.call_args[0][0]
        if cb is not cur["cb"]:
            cur["cb"], cur["done"] = cb, 0
        start = cur["done"]
        for it in range(start + 1, start + int(iter_count) + 1):
            cb((HEADER + "\n" if it == 1 else "") + f"  {it:4d}  1.0000e-04  1.0000e-06  1.0000e-06  1.0000e-06  1.0000e-05  1.0000e-05  1.0000e-05  "
               f"4.0000e-01  1.8000e+02  2.8000e+01  3.5000e-03 -3.0000e-05  5.0000e-01  3.4000e+00  4.9000e-03  0:10:00 {500 - it}")
        cur["done"] = start + int(iter_count)
    solver.settings.solution.run_calculation.iterate.side_effect = iterate
    return solver, calls


def test_sweep_goes_on_after_a_convergence_auto_stop(tmp_path, monkeypatch):
    """The policy ends a point, never the study (found by the review)."""
    from hullres import sweep as sweep_mod
    from hullres import solver_pyfluent as sol
    from hullres import post_pyfluent as post

    solver, calls = _point_solver()
    manifest = {"_solver": solver, "iterations": 200, "report_names": REPORT_NAMES, "log": [], "zones": {"ship": ["ship"]}, "adaption": {}, "report_file": str(tmp_path / "c.out")}
    monkeypatch.setattr(sol, "setup_case", lambda cfg, p, mesh, out, solver=None: dict(manifest))
    monkeypatch.setattr(sol, "retarget_speed", lambda cfg, p, man, out, warm=False: None)   # 0.12.0: warm start between speeds
    monkeypatch.setattr(post, "post_process", lambda *a, **k: {"full_ship": {"C_T": 0.0049, "fn": 0.27, "re": 4.9e6, "R_total": 7.0, "P_E": 10.0}, "fluent": {}, "holtrop_mennen": {"C_T": 0.0047, "R_T": 6.6, "P_E": 9.6}})
    monkeypatch.setattr(sweep_mod, "aggregate", lambda rows, out, cfg, params: {"rows": rows, "n_speeds": len(rows)})
    params = {"hydrostatics": {"LWL": 3.014, "BWL": 0.3, "T": 0.19, "VOLM": 0.076, "CB": 0.44, "CP": 0.67, "CM": 0.67, "CWP": 0.67, "LCB_pct": 0.0, "WSA": 1.35},
              "fluids": {"water": {"rho": 998.2, "mu": 8.9e-4}}, "gravity": 9.81, "speed": {"V": 1.452}, "reference_values": {"velocity": 1.452}, "holtrop_mennen": {}}
    cfg = {"project_name": "t", "sweep": {"enabled": True, "speeds": [1.0, 1.3, 1.6]}, "holtrop": {},
           "solver": {"iterations": 200, "stop_check_every": 25, "convergence": {"stop_on": "both", "window": 20, "tolerance_pct": 0.5, "min_iterations": 40, "residual_target": 1e-3}}}
    summary = sweep_mod.run_sweep(cfg, params, "m.msh.h5", tmp_path, solver=solver)
    assert summary["n_speeds"] == 4 and not summary["stopped"]           # the three speeds plus the design speed
    assert all(r["stopped"] == "converged" and r["iterations"] == 50 for r in summary["rows"])
    # a user stop (save) after the second point ends the sweep with two points kept
    solver, calls = _point_solver()
    manifest["_solver"] = solver
    asked = {"n": 0}

    def should_stop():
        asked["n"] += 1
        return "save" if asked["n"] >= 4 else None
    cfg["solver"]["convergence"]["stop_on"] = "none"
    summary = sweep_mod.run_sweep(cfg, params, "m.msh.h5", tmp_path, solver=solver, iterations=50, should_stop=should_stop)
    assert summary["stopped"] and 1 <= summary["n_speeds"] <= 2


def test_iteration_printed_again_at_a_block_start_is_not_a_restart(tmp_path):
    """Seen live on a 1.5 M-cell transom hull (Fluent 2026 R1, blocks of 20 iterations): the first line of
    every block repeats the last iteration of the block before.  That is the same record, so the history
    goes on: it used to be taken for a re-initialised run, which emptied the history every 20 iterations
    and left the steady-drag check with never more than a block of values."""
    def line(it, rem):
        cd = 4.75e-3 * (1.0 + 0.5 / it)
        return (f"  {it:4d}  1.0000e-04  1.0000e-06  1.0000e-06  1.0000e-06  1.0000e-05  1.0000e-05  1.0000e-05  "
                f"4.0000e-01  6.8000e+01  2.7000e+01  3.5000e-03 -1.0000e-03  1.0700e+00  6.5000e+00  {cd:.4e}  0:01:00 {rem:4d}")

    lines = []
    for block in range(15):                               # 300 iterations in blocks of 20
        lines.append(HEADER)
        first = 20 * block + 1
        if block:
            lines.append(line(first - 1, 20))             # the last iteration of the block before, printed again
        lines += [line(it, 20 * (block + 1) - it) for it in range(first, first + 20)]
    trn = tmp_path / "fluent-blocks.trn"
    trn.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tr = progress.parse_transcript_file(trn, REPORT_NAMES)
    assert tr["iteration"] == list(range(1, 301))         # every iteration once, none lost

    mon = ConvergenceMonitor(ConvergenceSettings(window=200, tolerance_pct=0.5, min_iterations=200))
    parser = progress.TranscriptParser(REPORT_NAMES)
    for ln in lines:
        rec = parser.feed(ln)
        if rec is not None:
            mon.feed(rec)
    assert mon.iterations == list(range(1, 301))
    eng = mon.state["engineering"]
    assert eng["samples"] == 300 and eng["band_pct"] is not None        # the window of 200 is filled
    assert mon.state["numerical"]["converged"]

    # a run that really starts again (a re-initialised sweep point: the numbering goes back to 1) still does
    mon.feed(parser.feed(line(1, 299)))
    assert mon.iterations == [1] and mon.state["engineering"]["samples"] == 1
    with open(trn, "a", encoding="utf-8") as fh:
        fh.write(HEADER + "\n" + "\n".join(line(it, 30 - it) for it in range(1, 31)) + "\n")
    assert progress.parse_transcript_file(trn, REPORT_NAMES)["iteration"] == list(range(1, 31))
