"""17 November: Fluent sessions whose exit was cut short left their mpiexec and hydra_pmi_proxy running for good (7 of
34 meshing sessions on record; four pairs found running a day or two later).  hullres/fluent_mpi.py ties each such
process to its finished session by the node port and the process ids in the session's transcript, and ends only those."""
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from hullres import fluent_mpi as fm

T0 = datetime(2026, 11, 17, 19, 40, 44)


def _transcript(folder: Path, start: datetime, cortex: int, port: int, host: int, nodes, stopped=False) -> Path:
    """The head of a transcript as Fluent 2026 R1 writes it (the lines this module reads)."""
    rows = "\n".join(f"n{i}{'*' if i == 0 else ''}    Sridhriti  {i + 1}/24  Windows-x64  {pid}  Intel(R) Core(TM) Ultra 9"
                     for i, pid in reversed(list(enumerate(nodes))))
    text = (f"Auto-Transcript Start Time:  {start:%H:%M:%S}, {start:%d %b %Y} India Standard Time \n"
            "Information: The server has started and is running.\n"
            'Host spawning Node 0 on machine "Sridhriti" (win64).\n'
            f"Host waiting for connection from Node 0 at 127.0.0.1:{port} \n\n"
            "-----------------------------------------------------------------------------------\n"
            "ID    Hostname   Core  O.S.         PID    CPU Model Name                         \n"
            "-----------------------------------------------------------------------------------\n"
            f"{rows}\nhost  Sridhriti        Windows-x64  {host}  Intel(R) Core(TM) Ultra 9   \n\n"
            "Shutting down Server...\nShutdown Complete.\n" + ("Auto-Transcript Stop Time:  19:43:40\n" if stopped else ""))
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"fluent-{start:%Y%m%d-%H%M%S}-{cortex}.trn"
    p.write_text(text, encoding="utf-8")
    return p


def _mpiexec(pid, port, at, n=4, ppid=1):
    return {"pid": pid, "ppid": ppid, "name": "mpiexec.exe", "started": at,
            "cmd": rf"C:\PROGRA~1\ANSYSI~1\v261\fluent\fluent26.1.0\multiport\mpi\win64\intel\bin\mpiexec.exe  -n {n}  -localroot "
                   rf"-localonly -genv I_MPI_FABRICS shm   C:\PROGRA~1\ANSYSI~1\v261\fluent\fluent26.1.0\win64\3ddp_node\fl_mpi2610.exe "
                   f"-mport 127.0.0.1:127.0.0.1:{port}:0 node -mpiw intel -pic default"}


def _hydra(pid, at, ppid=2):
    return {"pid": pid, "ppid": ppid, "name": "hydra_pmi_proxy.exe", "started": at,
            "cmd": "hydra_pmi_proxy.exe --usize -1 --auto-cleanup 1 --abort-signal 9"}


def _node(pid, port, at, ppid):
    return {"pid": pid, "ppid": ppid, "name": "fl_mpi2610.exe", "started": at,
            "cmd": f"fl_mpi2610.exe -mport 127.0.0.1:127.0.0.1:{port}:0 node -mpiw intel -pic default"}


def _other(pid, at=None, ppid=1, name="explorer.exe"):
    return {"pid": pid, "ppid": ppid, "name": name, "started": at, "cmd": None}


def test_a_session_is_read_from_its_transcript(tmp_path):
    _transcript(tmp_path / "mesh", T0, 55684, 60023, 35900, [37448, 63716, 37980, 30100])
    (tmp_path / "solver").mkdir()
    (tmp_path / "solver" / "fluent-20261117-194337-54584.trn").write_text("Information: no nodes were started\n", encoding="utf-8")
    (tmp_path / "solver" / "notes-fluent-1.trn").write_text("Host waiting for connection from Node 0 at 127.0.0.1:1 \n", encoding="utf-8")
    s = fm.sessions(tmp_path)
    assert len(s) == 1                                          # no port, or not Fluent's name: left out
    assert s[0]["port"] == 60023 and s[0]["started"] == T0 and s[0]["pids"] == [30100, 35900, 37448, 37980, 63716]
    assert fm._mport_port(_mpiexec(1, 60023, T0)["cmd"]) == 60023 and fm._mport_port("mpiexec.exe -n 4") is None


def test_what_a_finished_session_left_is_ended_and_nothing_else(tmp_path):
    _transcript(tmp_path, T0, 55684, 60023, 35900, [37448, 63716])
    s = fm.sessions(tmp_path)
    at = T0 + timedelta(seconds=2)
    m, h = _mpiexec(10644, 60023, at), _hydra(58584, at)
    unrelated = [_other(4), _mpiexec(777, 50111, at - timedelta(hours=3)), _hydra(778, at - timedelta(hours=3))]
    res = fm.leftovers(s, [m, h] + unrelated)
    assert sorted(p["pid"] for p in res["end"]) == [10644, 58584] and not res["running"] and not res["unsure"]
    # the session still runs (a node of that port, or its host): nothing is touched
    res = fm.leftovers(s, [m, h, _node(37448, 60023, at, ppid=58584)] + unrelated)
    assert not res["end"] and [p["pid"] for p in res["running"]] == [10644]
    res = fm.leftovers(s, [m, h, _other(35900, at - timedelta(seconds=3), name="fl2610.exe")])
    assert not res["end"] and res["running"]
    # the host's id taken later by another program does not keep the leftovers alive
    res = fm.leftovers(s, [m, h, _other(35900, T0 + timedelta(hours=5))])
    assert sorted(p["pid"] for p in res["end"]) == [10644, 58584]
    # the same port in a session started hours later (another folder) is not this session's
    res = fm.leftovers(s, [_mpiexec(10644, 60023, T0 + timedelta(hours=2)), _hydra(58584, T0 + timedelta(hours=2))])
    assert not res["end"] and not res["running"]
    # a proxy with a process of its own running is never ended
    res = fm.leftovers(s, [m, h, _other(9999, at, ppid=58584)])
    assert [p["pid"] for p in res["end"]] == [10644]


def test_two_designs_launched_in_the_same_second(tmp_path):
    a, b = tmp_path / "01" / "mesh", tmp_path / "02" / "mesh"
    _transcript(a, T0, 111, 60023, 35900, [37448])
    _transcript(b, T0, 222, 60100, 45900, [47448])
    at = T0 + timedelta(seconds=2)
    m1, h1, m2, h2 = _mpiexec(10644, 60023, at), _hydra(58584, at), _mpiexec(20644, 60100, at), _hydra(68584, at)
    # design 1 ended uncleanly while design 2 still meshes: its mpiexec goes; the proxies are left alone (one is
    # design 2's, and which one cannot be told when the nodes are not the proxy's children)
    res = fm.leftovers(fm.sessions(a), [m1, h1, m2, h2, _node(47448, 60100, at, ppid=1)])
    assert [p["pid"] for p in res["end"]] == [10644] and sorted(p["pid"] for p in res["unsure"]) == [58584, 68584]
    # with the nodes started by their proxy, design 2's proxy has a process running and design 1's is the only one
    res = fm.leftovers(fm.sessions(a), [m1, h1, m2, h2, _node(47448, 60100, at, ppid=68584)])
    assert sorted(p["pid"] for p in res["end"]) == [10644, 58584] and not res["unsure"]
    # both ended uncleanly: both pairs go
    res = fm.leftovers(fm.sessions(tmp_path), [m1, h1, m2, h2])
    assert sorted(p["pid"] for p in res["end"]) == [10644, 20644, 58584, 68584]
    # another folder's session started in the same second is not seen as this folder's, but keeps the proxies safe
    res = fm.leftovers(fm.sessions(a), [m1, h1, m2, h2])
    assert [p["pid"] for p in res["end"]] == [10644] and res["unsure"]


def test_the_sweep_waits_for_sessions_still_ending_and_never_raises(tmp_path, monkeypatch):
    _transcript(tmp_path, T0, 55684, 60023, 35900, [37448])
    at = T0 + timedelta(seconds=2)
    m, h = _mpiexec(10644, 60023, at), _hydra(58584, at)
    lists = iter([[m, h, _node(37448, 60023, at, ppid=58584)], [m, h, _node(37448, 60023, at, ppid=58584)], [m, h]])
    monkeypatch.setattr(fm.time, "sleep", lambda s: None)
    ended, said = [], []
    out = fm.sweep(tmp_path, wait_s=30.0, log=said.append, lister=lambda: next(lists), ender=lambda pid: ended.append(pid) or True,
                   gate=lambda: True)
    assert ended == [10644, 58584] and len(out) == 2 and "ended mpiexec.exe 10644" in said[0]
    # without waiting, a session still ending is left for the next look
    ended.clear()
    assert fm.sweep(tmp_path, lister=lambda: [m, h, _node(37448, 60023, at, ppid=58584)], ender=ended.append, gate=lambda: True) == []
    assert not ended
    # a dry run says what it would end and ends nothing
    said.clear()
    assert len(fm.sweep(tmp_path, dry_run=True, log=said.append, lister=lambda: [m, h], ender=ended.append, gate=lambda: True)) == 2
    assert not ended and said[0].startswith("[fluent] would end")
    # no mpiexec at all: not even the transcripts are read; a failure is said, never raised

    def boom():
        raise RuntimeError("no WMI")
    assert fm.sweep(tmp_path, lister=boom, gate=lambda: False) == []
    said.clear()
    assert fm.sweep(tmp_path, lister=boom, log=said.append, gate=lambda: True) == [] and "failed" in said[0]


def test_the_pipeline_looks_after_every_stage_that_starts_fluent(tmp_path, monkeypatch):
    import run_hull_resistance as pipe
    from test_studies import _cfg

    calls = []
    monkeypatch.setattr(pipe.fluent_mpi, "sweep", lambda work, wait_s=0.0, **kw: calls.append((Path(work), wait_s)))
    for st in ("hydro", "check", "mesh", "solve"):
        monkeypatch.setattr(pipe, f"stage_{st}", lambda *a, **k: a[2])
    cfg = _cfg(tmp_path)
    work = tmp_path / "run"
    pipe.run_stages(cfg, ["hydro", "check", "mesh", "solve"], work=work)
    assert calls == [(work.resolve(), 0.0), (work.resolve(), 0.0), (work.resolve(), 60.0)]   # mesh, solve, then the end
    calls.clear()

    def fails(*a, **k):
        raise RuntimeError("Fluent died")
    monkeypatch.setattr(pipe, "stage_solve", fails)
    with pytest.raises(RuntimeError):
        pipe.run_stages(cfg, ["mesh", "solve"], work=work)
    assert calls == [(work.resolve(), 0.0), (work.resolve(), 30.0)]           # a failed stage gives its session time to end
    calls.clear()
    pipe.run_stages(cfg, ["hydro", "mesh"], work=work, dry_run=True)
    assert calls == []


def test_a_design_killed_while_running_at_once_is_looked_after(tmp_path, monkeypatch):
    from hullres import parallel
    from test_study_report_parallel import _Proc, _study

    _cfg0, s, sdir, q, jobs = _study(tmp_path)
    seen = []
    monkeypatch.setattr(parallel, "_after_kill", lambda work: seen.append(Path(work)))
    codes = iter([0, 3, 1])
    pool = parallel.Pool(q, n=3, log=lambda *a: None, popen=lambda cmd, **kw: _Proc(cmd, next(codes), after=0))
    pool.add([j["id"] for j in jobs])
    pool.poll()
    pool.poll()
    assert seen == [Path(jobs[2]["work_dir"])]                 # done and stopped runs looked after themselves
