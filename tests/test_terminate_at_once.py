"""17 November, live: a study's designs ran at once and ending their process trees ended both Fluent sessions in 3.5 s,
but the GUI's Terminate never did that: it acted only on a run of the GUI's own thread ("nothing is running") and its
button stayed greyed out while designs ran at once."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hullres import parallel
from hullres import runqueue as rq
from test_study_report_parallel import _Proc, _study


def _running_pool(tmp_path, n=2):
    _cfg0, s, sdir, q, jobs = _study(tmp_path)
    pool = parallel.Pool(q, n=n, log=lambda *a: None, popen=lambda cmd, **kw: _Proc(cmd, 1, after=10 ** 6))
    pool.add([j["id"] for j in jobs])
    pool.poll()
    return pool, q, jobs


def test_terminate_ends_the_running_designs_and_leaves_the_waiting_ones_in_the_queue(tmp_path, monkeypatch):
    pool, q, jobs = _running_pool(tmp_path)
    assert len(pool.running) == 2 and len(pool.waiting) == 1
    w0, w1 = (Path(jobs[i]["work_dir"]) for i in (0, 1))
    (w0 / "progress.json").write_text(json.dumps({"stage": "solve", "solver_dir": str(w0 / "solver")}), encoding="utf-8")
    (w1 / "progress.json").write_text(json.dumps({"stage": "mesh", "solver_dir": str(w1 / "solver")}), encoding="utf-8")
    designs = pool.terminate()
    # nothing is killed yet (that is kill_trees, in the GUI's helper thread); nothing more starts
    assert pool.stopped and not pool.waiting and len(pool.running) == 2
    assert [d["id"] for d in designs] == [jobs[0]["id"], jobs[1]["id"]]
    assert designs[0]["solver_dir"] == str(w0 / "solver") and designs[1]["solver_dir"] is None   # a mesh stage has no solve to delete
    assert designs[0]["label"] == jobs[0]["label"] and designs[0]["work"] == w0
    killed = []
    monkeypatch.setattr(parallel, "_kill_tree", lambda p: (killed.append(p), setattr(p, "after", 0)))
    assert parallel.kill_trees(designs) == 2 and len(killed) == 2
    assert not pool.poll()                                     # each recorded as stopped; the third one never started
    assert [q.get(j["id"])["state"] for j in jobs] == [rq.STOPPED, rq.STOPPED, rq.PENDING]


def _touch(p: Path, t: float, text="x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    os.utime(p, (t, t))


def test_the_partial_outputs_deleted_are_only_what_the_run_wrote(tmp_path):
    started = time.time() - 100.0
    work = tmp_path / "design"
    solver = work / "solver"
    old_final = solver / "earlier_final.dat.h5"
    _touch(old_final, started - 3600)                        # an earlier run's final solution in the same folder
    _touch(solver / "setup.cas.h5", started + 10)
    _touch(solver / "rollback" / "auto-0050.dat.h5", started + 50)
    (work / "pipeline_state.json").write_text(json.dumps({"case_data_final": str(old_final), "case_setup": str(solver / "setup.cas.h5"),
                                                          "hull": "kept"}), encoding="utf-8")
    line = parallel.discard_partial(work, solver, started)
    # the earlier run's final case is not this run's: it is kept, and this run's files go
    assert line.startswith("partial solver outputs removed: 2 file(s)") and "1 older file(s) kept" in line
    assert old_final.exists() and not (solver / "setup.cas.h5").exists() and not (solver / "rollback" / "auto-0050.dat.h5").exists()
    st = json.loads((work / "pipeline_state.json").read_text(encoding="utf-8"))
    assert "case_setup" not in st and "case_data_final" not in st and st["hull"] == "kept"
    # the solve finished before the kill: its own final case and data are kept, nothing is removed
    new_final = solver / "final.dat.h5"
    _touch(new_final, started + 90)
    (work / "pipeline_state.json").write_text(json.dumps({"case_data_final": str(new_final)}), encoding="utf-8")
    assert "finished before the terminate" in parallel.discard_partial(work, solver, started) and new_final.exists()
    # every file was this run's: the folder goes; no solver folder (killed before the solve): nothing to say
    work2 = tmp_path / "design2"
    _touch(work2 / "solver" / "setup.cas.h5", started + 5)
    assert parallel.discard_partial(work2, work2 / "solver", started).startswith("partial solver outputs removed: 1 file(s)")
    assert not (work2 / "solver").exists()
    assert parallel.discard_partial(work2, None, started) == ""
    assert parallel.discard_partial(work2, tmp_path / "elsewhere", started) == ""   # never outside the run's folder


def test_a_single_runs_terminate_deletes_by_the_same_rule(tmp_path):
    pytest.importorskip("qtpy.QtWidgets")
    from hullres_gui import app as gui

    started = time.time() - 100.0
    work = tmp_path / "run"
    _touch(work / "solver" / "old.dat.h5", started - 3600)
    _touch(work / "solver" / "setup.cas.h5", started + 10)
    logs = []
    win = SimpleNamespace(log=logs.append, _discard_after_terminate=True, _solver_dir_at_terminate=str(work / "solver"),
                          _active_work=work, _run_started_at=started, _work_dir=lambda: tmp_path / "other")
    gui.MainWindow._run_stopped(win, "terminate_discard")
    assert not (work / "solver" / "setup.cas.h5").exists() and (work / "solver" / "old.dat.h5").exists()
    assert logs[-1].startswith("partial solver outputs removed: 1 file(s)") and not win._discard_after_terminate
    win._discard_after_terminate, win._solver_dir_at_terminate = True, None       # killed before the solve: nothing said
    gui.MainWindow._run_stopped(win, "terminate_discard")
    assert logs[-1] == "run ended by the user (terminate_discard)"


class _Lab:
    def __init__(self):
        self.text = ""

    def setText(self, t):  # noqa: N802
        self.text = t


class _Act:
    def __init__(self, on=True):
        self.on = on

    def setEnabled(self, v):  # noqa: N802
        self.on = bool(v)


def test_the_guis_terminate_reaches_the_designs_running_at_once(tmp_path, monkeypatch):
    pytest.importorskip("qtpy.QtWidgets")
    from hullres_gui import app as gui

    pool, q, jobs = _running_pool(tmp_path)
    w0 = Path(jobs[0]["work_dir"])
    (w0 / "progress.json").write_text(json.dumps({"stage": "solve", "solver_dir": str(w0 / "solver")}), encoding="utf-8")
    _touch(w0 / "solver" / "setup.cas.h5", time.time() + 1)
    killed = []
    monkeypatch.setattr(parallel, "_kill_tree", lambda p: (killed.append(p), setattr(p, "after", 0)))
    logs = []
    win = SimpleNamespace(_pool=pool, interactive=False, console=SimpleNamespace(appendPlainText=logs.append), stage_lab=_Lab(), act_stop=_Act(), act_term=_Act(),
                          _pool_timer=SimpleNamespace(stop=lambda: None), p_solve=SimpleNamespace(show_queue=lambda q: None),
                          p_study=SimpleNamespace(isVisible=lambda: False), _lock_setup=lambda v: None, queue=q,
                          p_runs=SimpleNamespace(refresh=lambda: None), worker=None)
    win.log = lambda line: gui.MainWindow.log(win, line)        # the window's own log: it also shows short lines in the label
    win._pool_terminating, win._pool_discard = False, []
    # scripted (no dialog): the files are kept
    gui.MainWindow.terminate_run(win)
    assert win._pool_terminating and win.stage_lab.text == "TERMINATING …" and "2 running design(s)" in logs[-1]
    assert "files on disk are kept" in logs[-1]
    t0 = time.time()
    while len(killed) < 2 and time.time() - t0 < 10:            # the kill runs in a helper thread
        time.sleep(0.02)
    assert len(killed) == 2
    gui.MainWindow.terminate_run(win)                          # a second press while ending
    assert "already requested" in logs[-1] and len(killed) == 2
    gui.MainWindow._pool_tick(win)
    assert win._pool is None and not win.act_term.on and not win.act_stop.on
    assert win.stage_lab.text == "DESIGNS AT ONCE TERMINATED" and not win._pool_terminating
    assert [q.get(j["id"])["state"] for j in jobs] == [rq.STOPPED, rq.STOPPED, rq.PENDING]
    assert (w0 / "solver" / "setup.cas.h5").exists()           # kept
    # "delete the files": what each design wrote in its solver folder goes once every design has ended
    for j in jobs:
        q.requeue(j["id"])
    pool2 = parallel.Pool(q, n=2, log=lambda *a: None, popen=lambda cmd, **kw: _Proc(cmd, 1, after=10 ** 6))
    pool2.add([j["id"] for j in jobs])
    pool2.poll()
    (w0 / "progress.json").write_text(json.dumps({"stage": "solve", "solver_dir": str(w0 / "solver")}), encoding="utf-8")
    _touch(w0 / "solver" / "setup.cas.h5", time.time() + 1)
    win._pool, win.interactive = pool2, True

    class _Dlg:
        def __init__(self, parent, flavour, state):
            assert flavour == "terminate" and "2 running" in state["summary"]

        def exec(self):
            return True

        def mode(self):
            return "terminate_discard"
    monkeypatch.setattr(gui, "StopDialog", _Dlg)
    gui.MainWindow.terminate_run(win)
    assert "deleted when the designs have ended" in logs[-1]
    t0 = time.time()
    while len(killed) < 4 and time.time() - t0 < 10:
        time.sleep(0.02)
    gui.MainWindow._pool_tick(win)
    assert not (w0 / "solver").exists() and any("partial solver outputs removed: 1 file(s)" in m for m in logs)
    assert any("no solver folder yet" in m for m in logs)       # the second design was not in a solve
