"""Crash recovery exercises the real worker, continuation and HDF5 readers offline."""

import json
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import h5py
import pytest
from fastapi.testclient import TestClient

import run_hull_resistance as pipe
from hullres import ansys_compat, progress, recovery, solver_pyfluent as sol
from hullres_api.job_control import PreflightError
from hullres_api.server import create_app
from test_smoke_mock_sessions import make_solver
import test_studio_backend_integrity as backend

studio = backend.studio

URL = "/api/studio/recovery"


@pytest.fixture
def project(studio, tmp_path):
    work = tmp_path.resolve()
    hull = work / "hull.stl"
    hull.write_bytes(b"hull")
    state = {"mesh_file": str(work / "hull.msh.h5"), "hull_params": str(work / "hull_params.json")}
    for path in state.values():
        Path(path).write_text("{}")
    pipe.save_state(work, state)
    cfg = studio.prj.cfg
    cfg.update(
        hull={"file": str(hull)},
        project_name="sample",
        propeller={"enabled": True, "model": "none"},
        solver={"autosave_every": 5, "stop_check_every": 5, "divergence_retry": {"enabled": False}},
    )
    (work / "solver").mkdir()
    progress.reset(["solve"], work_dir=None)
    yield cfg, work, state
    progress.reset([], work_dir=None)


def _pair(case, n, cells=4, pressure=None):
    with h5py.File(case, "w") as f:
        f["meshes/1/cells/zoneTopology/maxId"] = [cells]
    with h5py.File(case.with_name(case.name[:-7] + ".dat.h5"), "w") as f:
        f["results/1/phase-1/cells/SV_P/1"] = pressure if pressure is not None else [0.5] * 4
        for field in ("SV_U", "SV_V", "SV_W", "SV_K"):
            f[f"results/1/phase-1/cells/{field}/1"] = [0.25] * 4
        f["results/residuals/phase-1/continuity/iterations"] = [n]


def _solver(work, n=0, crash_at=None):
    solver = make_solver({})
    report = solver.settings.solution.monitor.report_files.__getitem__.return_value
    report.file_name = str(work / "solver" / "coefficients.out")

    def iterate(iter_count):
        nonlocal n
        if crash_at is not None and n >= crash_at:
            raise RuntimeError("solver connection lost")
        with Path(report.file_name).open("a", encoding="utf8") as out:
            if out.tell() == 0:
                out.write('"coefficients-rfile"\n("Iteration" "cd_drag" "cf_friction")\n')
            for _ in range(iter_count):
                n += 1
                out.write(f"{n} 0.0051 0.0035\n")

    def save(file_type, file_name):
        assert file_type == "case-data"
        _pair(Path(file_name), n)

    solver.settings.solution.run_calculation.iterate.side_effect = iterate
    solver.settings.file.write.side_effect = save
    return solver


def _job(stage="solve"):
    return dict(id=uuid4().hex, title="Resistance", started_at=time.time(), stages=[stage])


def _solve(project, crash_at=None, stop=lambda: None):
    cfg, work, state = project
    solver = _solver(work, crash_at=crash_at)
    manifest = dict(
        _solver=solver, report_file=str(work / "solver" / "coefficients.out"), log=[], iterations=8
    )
    with recovery.track(cfg, work, state, _job(), None, stop) as journal:
        journal.stage("solve")
        sol.run_case(cfg, manifest, work / "solver", iterations=8)
    status = recovery.inspect(cfg, work)
    return status


def _request(status):
    return dict(job_id=status["job_id"], checkpoint_id=status["checkpoint"]["id"], iterations=7)


def test_process_death_releases_lease_and_detects_interrupted_job(project):
    cfg, work, state = project
    # An abrupt exit bypasses Python cleanup, including Journal.__exit__.
    script = """
import os,sys,json
from hullres import recovery
with recovery.track({},sys.argv[1],{},json.loads(sys.argv[2]),None,lambda:None) as j:
    j.stage('mesh')
    os._exit(11)
"""
    job = _job("mesh")
    p = subprocess.run(
        [sys.executable, "-B", "-c", script, str(work), json.dumps(job)],
        cwd=Path(__file__).resolve().parents[1],
        timeout=30,
    )
    assert p.returncode == 11
    status = recovery.inspect(cfg, work)
    assert (status["status"], status["stage"], status["can_resume"]) == ("interrupted", "mesh", False)
    assert status["job_id"] == job["id"]


def test_live_job_cannot_be_reused_or_replaced(project):
    cfg, work, state = project
    assert recovery.inspect(cfg, work)["status"] == "none"
    with recovery.track(cfg, work, state, _job(), None, lambda: None):
        assert recovery.inspect(cfg, work)["status"] == "running"
        with pytest.raises(recovery.RecoveryError, match="Another Studio"):
            with recovery.track(cfg, work, state, _job(), None, lambda: None):
                pytest.fail("A concurrent writer was admitted.")


def test_crash_and_explicit_continuation_preserve_source_and_history(project):
    cfg, work, state = project
    with pytest.raises(RuntimeError, match="connection lost"):
        _solve(project, crash_at=5)
    status = recovery.inspect(cfg, work)
    assert status["status"] == "failed" and status["can_resume"]
    assert status["checkpoint"]["kind"] == "periodic" and status["checkpoint"]["iteration"] == 5
    req = _request(status)
    original = work / ".studio-recovery" / req["checkpoint_id"] / "field.dat.h5"
    saved = original.read_bytes()
    solver = _solver(work, n=5)
    with recovery.track(cfg, work, state, _job("continue"), req, lambda: None) as journal:
        journal.stage("continue")
        folder, rs = journal.resume_pair(state)
        assert folder.parent == work / "solver" and folder.name.startswith("recovered-")
        assert Path(rs["data"]) != original
        m = sol.continue_case(cfg, folder, req["iterations"], restart=rs, solver=solver)
    assert m["iterations_total"] == 12
    solver.settings.file.read_case_data.assert_called_once_with(file_name=str(folder / "field.cas.h5"))
    assert Path(solver.settings.solution.calculation_activity.auto_save.root_name).parent == folder
    assert original.read_bytes() == saved
    latest = recovery.inspect(cfg, work)
    assert latest["status"] == "completed" and latest["can_resume"]
    assert latest["checkpoint"]["iteration"] == 12 and latest["checkpoint"]["kind"] == "final"
    rows = (
        (work / ".studio-recovery" / latest["checkpoint"]["id"] / "coefficients.out").read_text().splitlines()
    )
    assert [int(s.split()[0]) for s in rows if s[0].isdigit()] == list(range(1, 13))
    with pytest.raises(recovery.RecoveryError):
        recovery.check_request(cfg, work, req)


@pytest.mark.parametrize(
    "changed",
    [
        "field.cas.h5",
        "field.dat.h5",
        "restart.json",
        "coefficients.out",
        "mesh_file",
        "hull_params",
        "hull",
        "settings",
        "project",
        "state",
    ],
)
def test_stale_or_corrupt_checkpoint_refused(project, changed):
    cfg, work, state = project
    req = _request(_solve(project))
    if changed == "settings":
        cfg["solver"]["time_scale_factor"] = 0.3
    elif changed == "project":
        cfg["project_name"] = "other"
    elif changed == "state":
        (work / "pipeline_state.json").unlink()
    else:
        file = (
            Path(state[changed])
            if changed in state
            else work / ".studio-recovery" / req["checkpoint_id"] / changed
        )
        if changed == "hull":
            file = Path(cfg["hull"]["file"])
        data = file.read_bytes()
        file.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    assert not recovery.inspect(cfg, work)["can_resume"]
    with pytest.raises(recovery.RecoveryError):
        recovery.check_request(cfg, work, req)


@pytest.mark.parametrize(
    "params", [dict(n=6), dict(n=5, cells=3), dict(n=5, pressure=[1, 2, float("nan"), 4])]
)
def test_hdf5_pair_must_match_actual_solver_state(tmp_path, params):
    case = tmp_path / "a.cas.h5"
    _pair(case, **params)
    with pytest.raises(recovery.RecoveryError):
        recovery._inspect_fields(case, tmp_path / "a.dat.h5", 5)


def test_rejected_publication_preserves_previous_verified_checkpoint(project, monkeypatch):
    cfg, work, state = project
    pair = _pair

    def broken(case, n):
        pair(case, n, cells=1 if n == 8 else 4)

    monkeypatch.setitem(globals(), "_pair", broken)
    status = _solve(project)
    assert status["can_resume"] and status["checkpoint"]["iteration"] == 5
    assert "could not be verified" in status["message"]


def test_second_interruption_and_version_mismatch_do_not_consume_source(project):
    cfg, work, state = project
    req = _request(_solve(project))
    with pytest.raises(RuntimeError, match="original Fluent version"):
        with recovery.track(cfg, work, state, _job("continue"), req, lambda: None) as journal:
            journal.stage("continue")
            folder, rs = journal.resume_pair(state)
            solver = _solver(work, n=8)
            solver.get_fluent_version.return_value = "27.1.0"
            sol.continue_case(cfg, folder, req["iterations"], restart=rs, solver=solver)
    solver.settings.file.read_case_data.assert_not_called()
    status = recovery.inspect(cfg, work)
    assert status["status"] == "failed" and _request(status) == req


def test_discard_and_dry_run_do_not_offer_superseded_fields(project):
    cfg, work, state = project
    req = _request(_solve(project))
    with recovery.track(cfg, work, state, dict(_job(), dry_run=True), None, lambda: None) as journal:
        assert journal is None
    recovery.check_request(cfg, work, req)
    with recovery.track(cfg, work, state, _job("continue"), req, lambda: "discard"):
        pass
    status = recovery.inspect(cfg, work)
    assert not status["can_resume"] and status["status"] == "stopped"
    with pytest.raises(recovery.RecoveryError):
        recovery.check_request(cfg, work, req)


def test_recovery_api_validates_request_and_dispatches_only_explicit_resume(project, studio, monkeypatch):
    cfg, work, state = project
    client = TestClient(create_app(studio))
    assert client.get(URL).json()["status"] == "none"
    req = _request(_solve(project))
    assert _request(client.get(URL).json()) == req
    with pytest.raises(PreflightError, match="verified checkpoint"):
        studio.start_cfd_pipeline(["continue", "post"], iterations=1)
    launches = []

    def fake_run(cfg, stages, **kw):
        assert stages == ["check", "continue", "post"]
        kw["on_stage_start"]("continue")
        folder, rs = recovery.current().resume_pair(kw["state"])
        launches.append((folder, rs["iteration"], kw["iterations"]))
        return kw["state"]

    monkeypatch.setattr(pipe, "run_stages", fake_run)
    monkeypatch.setattr(ansys_compat, "require_native_fluent", lambda _: True)
    for bad in [
        dict(iterations=True),
        dict(iterations=0),
        dict(iterations=100001),
        dict(path="../../"),
        dict(job_id="../"),
    ]:
        assert client.post(URL + "/resume", json={**req, **bad}).status_code == 422
    for key in ["job_id", "checkpoint_id"]:
        assert client.post(URL + "/resume", json={**req, key: uuid4().hex}).status_code == 409
    assert not launches and studio.active_job is None
    r = client.post(URL + "/resume", json=req)
    assert r.status_code == 200, r.text
    receipt = r.json()
    assert backend.wait_for_job(studio, receipt)["status"] == "completed"
    assert launches == [(work / "solver" / ("recovered-" + receipt["job"]["id"][:12]), 8, 7)]


def test_worker_uses_recovered_solution_for_post_evidence_and_telemetry(project, studio, monkeypatch):
    cfg, work, state = project
    req = _request(_solve(project))
    # A previous project left unrelated self-propulsion and report artifacts.
    post = work / "post"
    post.mkdir()
    (post / "powering.json").write_text('{"rpm":9999}')
    stale = work / "report" / "old.pdf"
    stale.parent.mkdir()
    stale.write_bytes(b"older report")
    from os import utime

    utime(stale, (1, 1))
    studio.prj.full_domain = False
    studio._last_telem_bcast = 0
    seen = []

    def launch(cfg, cwd):
        seen.append(Path(cwd))
        return _solver(work, n=8)

    def fake_post(cfg, params, case, out, solver, report_file):
        assert Path(report_file).parent == seen[0]
        assert recovery.result_dir(work, report_file) == seen[0]
        result = {"R_T_N": 12.3}
        (out / "resistance_results.json").write_text(json.dumps(result))
        return result

    monkeypatch.setattr(ansys_compat, "require_native_fluent", lambda _: True)
    monkeypatch.setattr(pipe, "stage_check", lambda cfg, work, state, dry: state)
    monkeypatch.setattr(pipe, "_record_single", lambda *a: None)
    monkeypatch.setattr(pipe, "_close_session", lambda *a: None)
    monkeypatch.setattr(pipe.fluent_mpi, "sweep", lambda *a, **kw: None)
    monkeypatch.setattr(sol, "launch_solver", launch)
    monkeypatch.setattr(pipe.post, "post_process", fake_post)
    studio.start_cfd_pipeline(["continue", "post"], iterations=req["iterations"], sync=True, recover_from=req)
    assert len(seen) == 1
    assert recovery.result_dir(work) == seen[0]
    assert pipe.load_state(work)["iterations_run"] == 15
    summary = studio._read_cfd_results_summary()
    assert summary["verified"] and summary["headline"]["self_propulsion"] is None
    assert not summary["reports"] and stale.is_file()
    telem = studio._reconstruct_telemetry_from_disk(work)
    assert telem["available"] and telem["iterations"][-1] == 15 and not telem["selfprop"]


def test_reset_iteration_counter_cannot_pass_as_a_successful_continuation(project):
    cfg, work, state = project
    req = _request(_solve(project))
    with pytest.raises(recovery.RecoveryError, match="iteration"):
        with recovery.track(cfg, work, state, _job("continue"), req, lambda: None) as journal:
            journal.stage("continue")
            folder, rs = journal.resume_pair(state)
            sol.continue_case(cfg, folder, req["iterations"], restart=rs, solver=_solver(work, n=0))
    assert _request(recovery.inspect(cfg, work)) == req


def test_rollback_and_discard_retire_only_owned_files(project):
    cfg, work, state = project
    solver = _solver(work)
    manifest = dict(
        _solver=solver, report_file=str(work / "solver" / "coefficients.out"), log=[], iterations=8
    )
    with recovery.track(cfg, work, state, _job(), None, lambda: None) as journal:
        journal.stage("solve")
        sol.run_case(cfg, manifest, work / "solver", iterations=8)
        folder = journal.root / journal.record["checkpoint"]["id"]
        sentinel = folder / "other"
        sentinel.write_text("preserve")
        journal.rollback(5)
        assert sentinel.read_text() == "preserve" and not (folder / "field.cas.h5").exists()
    assert not recovery.inspect(cfg, work)["can_resume"]


@pytest.mark.parametrize("model", ["disk", "mrf_blade", "mrf", "blade_mrf"])
def test_powered_runs_do_not_publish_bare_hull_checkpoints(project, model):
    cfg, work, state = project
    cfg["propeller"]["model"] = model
    with recovery.track(cfg, work, state, _job(), None, lambda: None) as journal:
        journal.stage("solve")
        assert recovery.writer_for(work / "solver", cfg, {}) is None
    assert not recovery.inspect(cfg, work)["can_resume"]
