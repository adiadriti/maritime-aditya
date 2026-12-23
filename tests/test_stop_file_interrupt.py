"""17 November, a study's designs at once: Stop with the state kept reached both, but each read its stop.request only
between blocks of 20 iterations and ran 18 and 20 more (about four minutes), while the GUI's Stop of its own run asks
Fluent to end the block at the end of the current iteration.  The command line now does the same."""
import time
from pathlib import Path

import yaml

import run_hull_resistance as pipe


def _wait(cond, limit=5.0):
    t0 = time.time()
    while not cond() and time.time() - t0 < limit:
        time.sleep(0.01)
    return cond()


def test_a_stop_that_keeps_or_discards_the_state_interrupts_fluent_once(tmp_path):
    for word in ("save", "discard"):
        work = tmp_path / word
        work.mkdir()
        calls = []
        ev = pipe.watch_stop_file(work, every=0.02, interrupt=lambda: calls.append(1) or 2)
        time.sleep(0.1)
        assert calls == []                                       # no request yet
        (work / pipe.STOP_FILE).write_text(word, encoding="utf-8")
        assert _wait(lambda: calls == [1])
        time.sleep(0.1)
        assert calls == [1]                                      # once: the post-processing that follows is not interrupted
        ev.set()


def test_a_stop_after_the_stage_lets_the_solve_run_and_the_watch_ends(tmp_path):
    calls = []
    (tmp_path / pipe.STOP_FILE).write_text("stage", encoding="utf-8")
    ev = pipe.watch_stop_file(tmp_path, every=0.02, interrupt=lambda: calls.append(1) or 1)
    time.sleep(0.15)
    assert calls == []
    ev.set()
    time.sleep(0.05)
    (tmp_path / pipe.STOP_FILE).write_text("save", encoding="utf-8")   # after the run: nobody is asked
    time.sleep(0.1)
    assert calls == []
    # an interrupt that fails leaves the stop between the blocks to do its work

    def boom():
        raise RuntimeError("busy")
    w2 = tmp_path / "w2"
    w2.mkdir()
    (w2 / pipe.STOP_FILE).write_text("save", encoding="utf-8")
    ev2 = pipe.watch_stop_file(w2, every=0.02, interrupt=boom)
    time.sleep(0.1)
    assert pipe.file_stop(w2)() == "save"
    ev2.set()


def test_the_command_line_watches_its_stop_file_while_the_stages_run(tmp_path, monkeypatch):
    from test_studies import _cfg

    cfg = _cfg(tmp_path)
    cfg["work_dir"] = str(tmp_path / "run")
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / pipe.STOP_FILE).write_text("save", encoding="utf-8")   # an earlier run's request: removed first
    p = tmp_path / "job_config.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    watched, events = [], []

    def watch(work, every=2.0, interrupt=None):
        import threading
        watched.append(Path(work))
        events.append(threading.Event())
        return events[-1]

    def stages(*a, **k):
        assert not (Path(k["work"]) / pipe.STOP_FILE).exists() and not events[-1].is_set()   # watched while running
        return {}
    monkeypatch.setattr(pipe, "watch_stop_file", watch)
    monkeypatch.setattr(pipe, "run_stages", stages)
    monkeypatch.setattr("sys.argv", ["run_hull_resistance.py", str(p), "--stages", "hydro", "--quiet-progress"])
    pipe.main()
    assert watched == [(tmp_path / "run").resolve()] and events[0].is_set()          # and the watch ends with the run
