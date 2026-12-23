"""A solve that blows up goes back to its last healthy state and carries on with the pseudo time-scale factor halved
(solver.divergence_retry).  The fake Fluent below keeps an iteration counter, writes data files that hold it, reads
them back (the counter returns to the saved iteration, as Fluent's does) and blows up after iteration 80 unless the
time-scale factor is below 0.1 - the pattern of the cruiser-stern trial hull, live, 11 November 2026."""
import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from hullres import progress
from hullres import solver_pyfluent as sol
from hullres.convergence import ConvergenceMonitor, ConvergenceSettings
from hullres.post_pyfluent import parse_report_file
from test_progress_convergence import HEADER, REPORT_NAMES


class _Param:
    def __init__(self, v):
        self.v = float(v)

    def __call__(self):
        return self.v


class _TimeStepMethod:
    """time_step_size_scale_factor as PyFluent's settings object: set by assignment, read by calling it."""

    def __init__(self, v):
        object.__setattr__(self, "_p", _Param(v))

    def __getattr__(self, name):
        if name == "time_step_size_scale_factor":
            return object.__getattribute__(self, "_p")
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name == "time_step_size_scale_factor":
            self._p.v = float(value)
        else:
            object.__setattr__(self, name, value)


def _line(it, r, cd):
    return (HEADER + "\n" if it == 1 else "") + (f"  {it:4d}  {r:.4e}  1.0000e-06  1.0000e-06  1.0000e-06  1.0000e-05  1.0000e-05  1.0000e-05  "
                                                f"4.0000e-01  1.8000e+02  2.8000e+01  3.5000e-03 -3.0000e-05  5.0000e-01  3.4000e+00  {cd:.4e}  0:10:00 {900 - it}")


def _fake_fluent(residual, fail_write=False, fail_read=False, factor=0.1):
    solver = MagicMock(name="solver")
    st = {"it": 0, "iterated": 0, "printed": [], "reads": []}
    tsm = _TimeStepMethod(factor)
    solver.settings.solution.run_calculation.pseudo_time_settings.time_step_method = tsm

    def iterate(iter_count):
        cb = solver.transcript.register_callback.call_args[0][0]
        for _ in range(int(iter_count)):
            st["it"] += 1
            st["iterated"] += 1
            st["printed"].append(st["it"])
            r = residual(st["it"], tsm._p.v)
            cb(_line(st["it"], r, 4.9e-3 if not (r >= 1.0) else -0.05 * r))
    solver.settings.solution.run_calculation.iterate.side_effect = iterate

    def write(file_type=None, file_name=None):
        if file_type == "data":
            if fail_write:
                raise RuntimeError("disk full")
            Path(file_name).write_text(str(st["it"]))
    solver.settings.file.write.side_effect = write

    def read_data(file_name=None):
        if fail_read:
            raise RuntimeError("the file cannot be read")
        st["it"] = int(Path(file_name).read_text())
        st["reads"].append(st["it"])
    solver.settings.file.read_data.side_effect = read_data
    return solver, st, tsm


def _blows_up_at_01(it, f):
    return 1e-3 * 2.0 ** (it - 80) if (it > 80 and f >= 0.1 - 1e-12) else 1e-3


def _manifest(solver, n=200, adaption=None):
    return {"_solver": solver, "iterations": n, "report_names": REPORT_NAMES, "log": [], "zones": {"ship": ["ship"]}, "adaption": adaption or {}}


CFG = {"project_name": "t", "solver": {"stop_check_every": 20}}


def test_a_blow_up_goes_back_to_the_older_healthy_state_and_carries_on_more_gently(tmp_path):
    solver, st, tsm = _fake_fluent(_blows_up_at_01)
    m = sol.run_case(CFG, _manifest(solver), tmp_path / "s")
    # blow-up found at the block end of iteration 100; healthy states kept at 60 and 80; back to the older one
    assert st["reads"] == [60] and tsm.time_step_size_scale_factor() == pytest.approx(0.05)
    (r,) = m["divergence_retries"]
    assert r["detected_at"] == 100 and r["restarted_from"] == 60 and r["time_scale_factor"] == pytest.approx(0.05)
    assert r["previous_factor"] == pytest.approx(0.1) and r["superseded"] == 40 and "continuity" in r["said"]
    # the iteration count of the solve stays: 200 in the end, 240 computed
    assert m["iterations_run"] == 200 and st["iterated"] == 240 and st["printed"][-1] == 200
    assert m["stopped"] is None and m["convergence"]["iteration"] == 200
    assert any(c.kwargs.get("file_type") == "case-data" for c in solver.settings.file.write.call_args_list)
    assert not (tmp_path / "s" / "rollback").exists()                       # the kept states are removed
    assert any("Retry 1 of 2" in ln for ln in m["log"]) and any("recovered from 1 blow-up" in ln for ln in m["log"])
    man = json.loads((tmp_path / "s" / "solver_manifest.json").read_text(encoding="utf-8"))
    assert man["divergence_retries"][0]["restarted_from"] == 60


def test_no_value_of_the_replaced_stretch_survives_in_any_history(tmp_path):
    # the transcript of the retried solve: 1..100 (blow-up), then 61..200 (the retry), as one Fluent session prints it
    lines = [_line(it, _blows_up_at_01(it, 0.1), 4.9e-3 if _blows_up_at_01(it, 0.1) < 1 else -0.05 * _blows_up_at_01(it, 0.1)) for it in range(1, 101)]
    lines += [_line(it, 1e-3, 5.0e-3) for it in range(61, 201)]
    trn = tmp_path / "fluent-1.trn"
    trn.write_text("\n".join(lines) + "\n", encoding="utf-8")
    h = progress.parse_transcript_file(trn, REPORT_NAMES)
    assert h["iteration"] == list(range(1, 201))
    assert max(h["residuals"]["continuity"]) == pytest.approx(1e-3) and min(h["monitors"]["cd_drag"]) > 0
    assert h["monitors"]["cd_drag"][59] == pytest.approx(4.9e-3) and h["monitors"]["cd_drag"][60] == pytest.approx(5.0e-3)
    # the report file Fluent appends to: the rows of iterations 61..100 of the first pass are replaced
    rf = tmp_path / "coefficients.out"
    rows = ['"coefficients-rfile"', '"Iteration" "cd_drag"', '("Iteration" "cd_drag")']
    rows += [f"{it} {(-1.0 if it > 90 else 0.0049):.4f}" for it in range(1, 101)] + [f"{it} 0.0050" for it in range(61, 201)]
    rf.write_text("\n".join(rows) + "\n", encoding="utf-8")
    d = parse_report_file(rf)
    assert list(d["iteration"]) == list(range(1, 201)) and d["cd_drag"].min() > 0
    # the live monitor: told of the rollback, and also when Fluent's numbering simply goes back
    for told in (True, False):
        mon = ConvergenceMonitor(ConvergenceSettings())
        for it in range(1, 101):
            r = _blows_up_at_01(it, 0.1)
            mon.feed({"iteration": it, "residuals": {"continuity": r}, "monitors": {"cd_drag": 4.9e-3 if r < 1 else -0.05 * r}})
        assert mon.diverged()
        if told:
            mon.rolled_back(60)
        for it in range(61, 201):
            mon.feed({"iteration": it, "residuals": {"continuity": 1e-3}, "monitors": {"cd_drag": 5.0e-3}})
        assert mon.iterations == list(range(1, 201)) and max(mon.residuals["continuity"]) == pytest.approx(1e-3)
        assert min(mon.quantity) > 0 and mon.diverged() is None


def test_the_retries_are_limited_and_then_the_solve_stops_as_before(tmp_path):
    solver, st, tsm = _fake_fluent(lambda it, f: 1e-3 * 2.0 ** (it - 80) if it > 80 else 1e-3)   # blows up whatever the factor
    with pytest.raises(RuntimeError) as e:
        sol.run_case(CFG, _manifest(solver), tmp_path / "s")
    assert "blew up again after 2 retries" in str(e.value) and "0.025" in str(e.value)
    assert st["reads"] == [60, 60] and tsm.time_step_size_scale_factor() == pytest.approx(0.025)
    man = json.loads((tmp_path / "s" / "solver_manifest.json").read_text(encoding="utf-8"))
    assert man["stopped"] == "diverged" and len(man["divergence_retries"]) == 2
    assert not any(c.kwargs.get("file_type") == "case-data" for c in solver.settings.file.write.call_args_list)
    assert not (tmp_path / "s" / "rollback").exists()


def test_a_state_that_cannot_be_saved_leaves_a_healthy_solve_alone(tmp_path):
    solver, st, _ = _fake_fluent(lambda it, f: 1e-3, fail_write=True)
    m = sol.run_case(CFG, _manifest(solver), tmp_path / "ok")
    assert m["iterations_run"] == 200 and m["stopped"] is None and not m.get("divergence_retries")
    assert sum("could not be saved" in ln for ln in m["log"]) == 1               # said once, then no more attempts
    solver, st, _ = _fake_fluent(_blows_up_at_01, fail_write=True)
    with pytest.raises(RuntimeError) as e:                                       # and a blow-up then ends as before
        sol.run_case(CFG, _manifest(solver), tmp_path / "div")
    assert "diverged" in str(e.value) and st["reads"] == []


def test_a_state_that_cannot_be_read_back_ends_the_solve_as_before(tmp_path):
    solver, st, _ = _fake_fluent(_blows_up_at_01, fail_read=True)
    with pytest.raises(RuntimeError) as e:
        sol.run_case(CFG, _manifest(solver), tmp_path / "s")
    assert "diverged" in str(e.value)
    man = json.loads((tmp_path / "s" / "solver_manifest.json").read_text(encoding="utf-8"))
    assert "cannot be read" in man["retry_failed"] and not man.get("divergence_retries")


def test_no_retry_without_a_healthy_state_with_adaption_or_when_switched_off(tmp_path):
    nan_early = lambda it, f: float("nan") if it >= 15 else 1e-3                # noqa: E731 - blows up before the first block end
    cases = [("early", nan_early, CFG, None),
             ("adapt", _blows_up_at_01, CFG, {"enabled": True}),
             ("off", _blows_up_at_01, {"project_name": "t", "solver": {"stop_check_every": 20, "divergence_retry": {"enabled": False}}}, None)]
    for name, res, cfg, adaption in cases:
        solver, st, _ = _fake_fluent(res)
        with pytest.raises(RuntimeError):
            sol.run_case(cfg, _manifest(solver, adaption=adaption), tmp_path / name)
        assert st["reads"] == [], name
        if name != "early":                                                      # no state is even saved
            assert not any(c.kwargs.get("file_type") == "data" for c in solver.settings.file.write.call_args_list), name


def test_the_recorded_cruiser_stern_pattern_rolls_back_to_iteration_60():
    """The residual history of the live cruiser-stern run (time-scale factor 0.1): a slow rise from iteration 60, a
    blow-up from 85.  Block ends at 20..80 are healthy; the rule fires at the block end of 100; the older kept state
    is 60, before the rise began."""
    pts = {20: 0.105, 40: 0.105, 60: 0.114, 80: 0.157, 85: 0.4, 87: 0.97, 90: 2.88, 95: 4.7, 100: 6.56}
    its = sorted(pts)
    mon, kept, found = ConvergenceMonitor(ConvergenceSettings()), [], None
    for it in range(1, 101):
        r = pts[it] if it in pts else math.exp(float(__import__("numpy").interp(it, its, [math.log(pts[i]) for i in its]))) if it > 20 else 0.105
        mon.feed({"iteration": it, "residuals": {"continuity": r}, "monitors": {"cd_drag": 0.0187 - 1e-4 * it if r < 1 else -0.2 * r}})
        if it % 20 == 0:
            if mon.diverged():
                found = (it, kept[0])
                break
            if mon.healthy():
                kept = (kept + [it])[-2:]
    assert found == (100, 60)
