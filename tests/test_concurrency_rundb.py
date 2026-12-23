"""Concurrency, SQLite WAL, handle safety, process-tree cleanup, RunQueue PID liveness, and study/template edge cases."""

from __future__ import annotations

import copy
import json
import math
import os
import sqlite3
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from hullres import fluent_mpi as fm
from hullres import parallel, progress, rundb
from hullres import runqueue as rq
from hullres import studies as st
from hullres import templates as tpl

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------------------
# SQLite WAL, read-only safety, handle cleanup, and concurrent access
# --------------------------------------------------------------------------------------
def test_rundb_read_nonexistent_creates_no_files(tmp_path):
    missing = tmp_path / "never_created_dir" / "index.sqlite"
    assert rundb.connect(missing, write=False) is None
    assert rundb.list_runs(missing) == []
    assert rundb.get_run(missing, 1) is None
    assert not missing.exists() and not missing.parent.exists()


def test_rundb_wal_and_no_leaked_file_handles(tmp_path):
    db = tmp_path / "runs" / "index.sqlite"
    rid = rundb.record(db, project="alpha", kind="single", C_T=0.0045, R_T_N=12.3)
    rundb.update(db, rid, notes="updated")
    got = rundb.get_run(db, rid)
    assert got is not None and got["project"] == "alpha" and got["notes"] == "updated"

    con = rundb.connect(db, write=False)
    assert con is not None
    try:
        mode = con.execute("PRAGMA journal_mode;").fetchone()[0].lower()
        assert mode in ("wal", "delete", "memory")
    finally:
        con.close()

    rundb.delete_run(db, rid)
    assert rundb.list_runs(db) == []
    # On Windows, unlinking fails with PermissionError if any sqlite3.Connection was leaked!
    for p in db.parent.glob("index.sqlite*"):
        p.unlink()
    assert not db.exists()


def test_rundb_read_only_never_runs_ddl(tmp_path):
    db = tmp_path / "empty.sqlite"
    con = sqlite3.connect(str(db))
    con.execute("CREATE TABLE dummy (x INTEGER)")
    con.commit()
    con.close()
    os.chmod(db, stat.S_IREAD)
    try:
        assert rundb.list_runs(db) == []
        assert rundb.get_run(db, 1) is None
    finally:
        os.chmod(db, stat.S_IREAD | stat.S_IWRITE)


def test_rundb_concurrent_threads_hammering_wal(tmp_path):
    db = tmp_path / "concurrent.sqlite"

    def worker(idx: int) -> int:
        rid = rundb.record(db, project=f"p{idx}", kind="single", V_ms=1.0 + 0.1 * idx, C_T=0.004 + 1e-5 * idx)
        rundb.update(db, rid, notes=f"done-{idx}")
        rows = rundb.list_runs(db, limit=100)
        assert any(r["id"] == rid for r in rows)
        row = rundb.get_run(db, rid)
        assert row is not None and row["notes"] == f"done-{idx}"
        return rid

    with ThreadPoolExecutor(max_workers=8) as ex:
        ids = list(ex.map(worker, range(24)))
    assert len(set(ids)) == 24
    assert len(rundb.list_runs(db, limit=100)) == 24


# --------------------------------------------------------------------------------------
# Atomic writes with PID+thread-unique .tmp and PermissionError backoff
# --------------------------------------------------------------------------------------
def test_atomic_write_text_retries_permission_error_and_leaves_no_tmp(tmp_path, monkeypatch):
    target = tmp_path / "study_state.json"
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] < 4:
            raise PermissionError("simulated OneDrive/AV lock")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    monkeypatch.setattr(progress.time, "sleep", lambda _s: None)
    parallel.atomic_write_text(target, '{"ok": true}')
    assert calls["n"] == 4
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
    assert list(tmp_path.glob("*.tmp")) == []


# --------------------------------------------------------------------------------------
# Session registry (PyFluent + Geometry Modeler) & Win32 Job Object
# --------------------------------------------------------------------------------------
def test_progress_session_registry_handles_pyfluent_and_geometry_modeler(monkeypatch):
    progress.reset()
    closed = []
    killed_pids = []
    monkeypatch.setattr(progress, "_kill_pid_tree", lambda pid: killed_pids.append(pid) or True)

    fluent_sess = SimpleNamespace(
        _fluent_connection=SimpleNamespace(_channel=object()),
        force_exit=lambda: closed.append("fluent"),
    )
    geom_modeler = SimpleNamespace(
        client=SimpleNamespace(_channel=object(), _product_instance=SimpleNamespace(_pid=54321)),
        close=lambda: closed.append("modeler"),
    )
    progress.register_session(fluent_sess)
    progress.register_session(geom_modeler)
    assert len(progress.sessions()) == 2

    # Unregister removes cleanly
    progress.unregister_session(fluent_sess)
    assert progress.sessions() == [geom_modeler]
    progress.register_session(fluent_sess)

    # Closed connection is purged automatically by _alive
    dead_fluent = SimpleNamespace(_fluent_connection=None)
    dead_modeler = SimpleNamespace(client=SimpleNamespace(_channel=None))
    progress.register_session(dead_fluent)
    progress.register_session(dead_modeler)
    assert set(map(id, progress.sessions())) == {id(fluent_sess), id(geom_modeler)}

    # Terminate kills both PyFluent session and Geometry modeler + backend PID
    n = progress.terminate_sessions()
    assert n == 2
    assert set(closed) == {"fluent", "modeler"}
    assert killed_pids == [54321]
    assert progress.sessions() == []
    progress.reset()


@pytest.mark.skipif(os.name != "nt", reason="Win32 Job Object is Windows-specific")
def test_win32_job_object_assigns_real_subprocess():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"],
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        assert progress.assign_to_job_object(proc) is True
    finally:
        proc.kill()
        proc.wait(timeout=5)


# --------------------------------------------------------------------------------------
# Fast scoped MPI cleanup & hung node termination
# --------------------------------------------------------------------------------------
def test_fluent_mpi_skips_immediately_when_transcripts_completed_or_unrelated_fluent_open(tmp_path):
    t0 = datetime(2026, 11, 17, 19, 40, 44)
    # Complete transcript (has Auto-Transcript Stop Time) inside work_dir
    trn = tmp_path / "solver" / f"fluent-{t0:%Y%m%d-%H%M%S}-55684.trn"
    trn.parent.mkdir(parents=True)
    trn.write_text(
        f"Auto-Transcript Start Time:  {t0:%H:%M:%S}, {t0:%d %b %Y}\n"
        "Host waiting for connection from Node 0 at 127.0.0.1:60023 \n"
        "n0*   Host  1/4  Windows-x64  37448  CPU\n"
        "host  Host       Windows-x64  35900  CPU\n"
        "Auto-Transcript Stop Time:  19:43:40\n",
        encoding="utf-8",
    )
    lister_calls = []
    t_start = time.perf_counter()
    res = fm.sweep(tmp_path, wait_s=60.0, lister=lambda: lister_calls.append(1) or [], gate=lambda: True)
    assert res == [] and lister_calls == [] and (time.perf_counter() - t_start) < 0.2

    # Incomplete transcript whose own PIDs are gone while an UNRELATED Fluent session runs elsewhere: 0.0 s wait!
    inc = tmp_path / "mesh" / f"fluent-{t0:%Y%m%d-%H%M%S}-11111.trn"
    inc.parent.mkdir(parents=True)
    inc.write_text(
        "Host waiting for connection from Node 0 at 127.0.0.1:60111 \n"
        "n0*   Host  1/4  Windows-x64  41000  CPU\n"
        "host  Host       Windows-x64  40000  CPU\n",
        encoding="utf-8",
    )
    unrelated_procs = [
        {"pid": 9001, "ppid": 1, "name": "mpiexec.exe", "started": t0 + timedelta(seconds=2),
         "cmd": "mpiexec.exe -mport 127.0.0.1:127.0.0.1:55555:0"},
        {"pid": 9002, "ppid": 9001, "name": "fl_mpi2610.exe", "started": t0 + timedelta(seconds=2),
         "cmd": "fl_mpi2610.exe -mport 127.0.0.1:127.0.0.1:55555:0"},
    ]
    t_start = time.perf_counter()
    res2 = fm.sweep(tmp_path, wait_s=60.0, lister=lambda: unrelated_procs, gate=lambda: True)
    assert res2 == [] and (time.perf_counter() - t_start) < 0.2

    # Forced Terminate (include_hung_nodes=True): kills hung fl_mpi / cx / fluent of target transcript, never unrelated!
    hung_procs = unrelated_procs + [
        {"pid": 11111, "ppid": 1, "name": "cx2610.exe", "started": t0, "cmd": "cx2610.exe"},
        {"pid": 40000, "ppid": 11111, "name": "fl2610.exe", "started": t0 + timedelta(seconds=1), "cmd": "fl2610.exe"},
        {"pid": 41000, "ppid": 40002, "name": "fl_mpi2610.exe", "started": t0 + timedelta(seconds=2),
         "cmd": "fl_mpi2610.exe -mport 127.0.0.1:127.0.0.1:60111:0"},
        {"pid": 40001, "ppid": 11111, "name": "mpiexec.exe", "started": t0 + timedelta(seconds=2),
         "cmd": "mpiexec.exe -mport 127.0.0.1:127.0.0.1:60111:0"},
        {"pid": 40002, "ppid": 40001, "name": "hydra_pmi_proxy.exe", "started": t0 + timedelta(seconds=2),
         "cmd": "hydra_pmi_proxy.exe"},
    ]
    ended = []
    out = fm.sweep(tmp_path / "mesh", wait_s=30.0, include_hung_nodes=True,
                   lister=lambda: hung_procs, ender=lambda pid: ended.append(pid) or True, gate=lambda: False)
    # Unrelated session (started in same second) keeps hydra unsure/safe, while target mpiexec + hung nodes are ended!
    assert {11111, 40000, 40001, 41000}.issubset(set(ended))
    assert 9001 not in ended and 9002 not in ended and len(out) >= 4


# --------------------------------------------------------------------------------------
# RunQueue PID liveness & Studies / Templates fixes
# --------------------------------------------------------------------------------------
def test_runqueue_pid_liveness_keeps_live_external_worker_and_stops_dead_one(tmp_path):
    q_path = tmp_path / "queue.json"
    cfg = {"project_name": "ship", "work_dir": str(tmp_path / "runs" / "ship")}
    q = rq.RunQueue(q_path)
    j1 = q.add(cfg, "single", "live-job")
    j2 = q.add(cfg, "single", "dead-job")
    j3 = q.add(cfg, "single", "legacy-no-pid")

    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        assert rq._pid_alive(sleeper.pid) is True
        q.start(j1["id"], pid=sleeper.pid)
        q.start(j2["id"], pid=999_999_991)
        # Simulate legacy entry with no "pid" key
        raw = json.loads(q_path.read_text(encoding="utf-8"))
        for item in raw["jobs"]:
            if item["id"] == j3["id"]:
                item["state"] = rq.RUNNING
                item.pop("pid", None)
        q_path.write_text(json.dumps(raw), encoding="utf-8")

        q_reloaded = rq.RunQueue(q_path)
        assert q_reloaded.get(j1["id"])["state"] == rq.RUNNING
        assert q_reloaded.get(j2["id"])["state"] == rq.STOPPED
        assert q_reloaded.get(j3["id"])["state"] == rq.STOPPED
    finally:
        sleeper.kill()
        sleeper.wait(timeout=5)
    assert rq._pid_alive(sleeper.pid) is False
    q_after_exit = rq.RunQueue(q_path)
    assert q_after_exit.get(j1["id"])["state"] == rq.STOPPED


def test_studies_preserves_implied_trim_and_fingerprint_ignores_cores_and_cg(tmp_path):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["work_dir"] = str(tmp_path / "runs" / "cargo")
    cfg["waterline"].update({"draft": None, "draft_ap": 0.18, "draft_fp": 0.21, "lpp": 3.0, "trim_deg": 0.0})
    s = st.new_study(cfg, "Draught sweep", "table", "single", [{"draft": 0.22}, {"draft": 0.22, "trim_deg": -0.5}])
    d1 = st.design_cfg(s, s["designs"][0], tmp_path / "d1")
    d2 = st.design_cfg(s, s["designs"][1], tmp_path / "d2")
    expected_trim = math.degrees(math.asin((0.21 - 0.18) / 3.0))
    assert d1["waterline"]["trim_deg"] == pytest.approx(expected_trim)
    assert d1["waterline"]["draft"] == 0.22 and d1["waterline"]["draft_ap"] is None
    assert d2["waterline"]["trim_deg"] == -0.5

    fp0 = st.fingerprint(d1)
    d1_changed = copy.deepcopy(d1)
    d1_changed["solver"]["processor_count"] = 24
    d1_changed["mesh"]["processor_count"] = 16
    d1_changed["stability"].update({"kg": 0.15, "lcg": -0.02, "tcg": 0.001, "tow_height": 0.12})
    assert st.fingerprint(d1_changed) == fp0


def test_templates_save_preserves_dotted_names(tmp_path):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    t = tpl.make(cfg, "My Hull v2")
    saved = tpl.save(t, tmp_path / "my.hull.v2")
    assert saved.name == "my.hull.v2.template.yaml"
    assert tpl.load(saved)["name"] == "My Hull v2"
    saved2 = tpl.save(t, tmp_path / "my.hull.v2.yaml")
    assert saved2.name == "my.hull.v2.template.yaml"
