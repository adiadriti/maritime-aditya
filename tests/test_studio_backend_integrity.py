"""Desktop backend integrity tests. Every external solver entry point is replaced."""
import json
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import run_hull_resistance as pipe
from hullres import ansys_compat, run_provenance, runqueue
from hullres_api import project_archive
from hullres_api.job_control import JobFailed, PreflightError
from hullres_api.server import create_app
from hullres_api.session import StudioSession


@pytest.fixture
def studio(tmp_path):
    """Exercise the real control layer without allocating a GUI or launching Fluent."""
    session = StudioSession.__new__(StudioSession)
    session.root = tmp_path
    session._lock = threading.RLock()
    session._init_jobs()
    session._spiral_state = {}
    session._live_telemetry = {}
    session._append_log = session._append_log_unlocked = lambda _: None
    session.events = []
    session.broadcast = session.events.append
    session.work_dir = lambda: tmp_path
    session.blade_result = None
    config = {"work_dir": str(tmp_path), "domain": {"symmetry": "half"}, "propeller": {"model": "none"}}
    session.prj = SimpleNamespace(base_dir=tmp_path, cfg=config, to_cfg=lambda: config, touch=lambda _: None)
    session.run_setup_checks = lambda: {"ok": True}
    session.snapshot = lambda: {"jobs": {"last": session.last_job, "active": session.active_job}}
    return session


def wait_for_job(session, receipt):
    deadline = time.monotonic() + 5
    while session.active_job and time.monotonic() < deadline:
        time.sleep(0.005)
    assert session.active_job is None
    return session.job_status(receipt["job"]["id"])


def test_fluent_dispatch_preflight_and_stop(studio, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def fake_pipeline(cfg, stages, **kwargs):
        assert cfg["propeller"]["model"] == "disk"
        assert cfg["domain"]["symmetry"] == "full"
        assert stages.index("check") < stages.index("solve")
        entered.set()
        assert release.wait(5)
        return {"stopped_by_user": kwargs["should_stop"]()}

    monkeypatch.setattr(pipe, "run_stages", fake_pipeline)
    monkeypatch.setattr(ansys_compat, "require_native_fluent", lambda _: True)
    client = TestClient(create_app(studio))
    endpoint = "/api/spiral/run_two_pass"
    assert client.post(endpoint, json={"mode": "unknown"}).status_code == 422
    studio.run_setup_checks = lambda: {"ok": False, "summary": "Fix mesh"}
    assert client.post(endpoint, json={"mode": "fluent_cfd"}).status_code == 422
    assert not entered.is_set()
    assert studio.prj.cfg["propeller"]["model"] == "none"
    studio.run_setup_checks = lambda: {"ok": True}
    receipt = client.post(endpoint, json={"mode": "fluent_cfd", "async_cfd": False}).json()
    assert receipt["started"] is True and entered.wait(2)
    assert receipt["job"]["mode"] == "fluent_cfd"
    job_id = receipt["job"]["id"]
    assert client.post("/api/project/new").status_code == 409
    assert client.post("/api/cfd/run", json={"sync": True}).status_code == 409
    assert client.post("/api/cfd/stop", json={"job_id": "old"}).status_code == 409
    assert client.post("/api/cfd/stop", json={"job_id": job_id, "mode": "stage"}).status_code == 200
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "stopping"
    release.set()
    assert wait_for_job(studio, receipt)["status"] == "stopped"
    assert studio.events[-1]["ok"] is False
    assert client.get(f"/api/jobs/{job_id}").json()["stopped"] == "stage"
    assert studio._spiral_state["status"] == "stopped"


def test_failure_and_immediate_completion_keep_ownership(studio, monkeypatch):
    def failed(*args, **kwargs):
        raise SystemExit("invalid configuration")

    monkeypatch.setattr(pipe, "run_stages", failed)
    with pytest.raises(JobFailed, match="invalid configuration"):
        studio.start_cfd_pipeline(["hydro"], sync=True)
    assert studio.last_job["status"] == "failed" and studio.active_job is None
    monkeypatch.setattr(pipe, "run_stages", lambda *args, **kw: {})
    receipt = studio.start_cfd_pipeline(["hydro"], dry_run=True)
    assert wait_for_job(studio, receipt)["status"] == "completed"
    assert receipt["job"]["status"] == "running"
    assert [e["type"] for e in studio.events].count("job_done") == 2


def test_coupled_results_require_fresh_output(studio, tmp_path, monkeypatch):
    monkeypatch.setattr(ansys_compat, "require_native_fluent", lambda _: True)
    monkeypatch.setattr(pipe, "run_stages", lambda *args, **kw: {})
    receipt = studio.run_two_pass_spiral({"mode": "fluent_cfd"})
    assert wait_for_job(studio, receipt)["status"] == "failed"

    def finish(*args, **kwargs):
        (tmp_path / "post").mkdir()
        (tmp_path / "post/powering.json").write_text('{"settled": true, "passes": [{"converged": true}]}')
        return {}

    monkeypatch.setattr(pipe, "run_stages", finish)
    receipt = studio.run_two_pass_spiral({"mode": "fluent_cfd"})
    assert wait_for_job(studio, receipt)["status"] == "completed"
    assert studio._spiral_state["converged"] and studio._spiral_state["mode"] == "fluent_cfd"


def test_queue_view_and_aggregate_failure(studio, tmp_path, monkeypatch):
    rq = studio.get_run_queue()
    rq.add(studio.prj.cfg)
    monkeypatch.setattr(ansys_compat, "require_native_fluent", lambda _: True)

    def broken(*args, **kwargs):
        assert studio.get_run_queue().running()
        raise SystemExit("missing solver")

    monkeypatch.setattr(pipe, "run_stages", broken)
    studio._start_queue_runner_unlocked()
    job = wait_for_job(studio, studio.events[0])
    assert job["failed"] == 1 and job["status"] == "failed"
    assert studio.get_run_queue().jobs[0]["state"] == runqueue.FAILED
    assert studio.get_run_queue().jobs[0]["error"] == "missing solver"


def test_failing_check_prevents_external_work(tmp_path, monkeypatch):
    monkeypatch.setattr(pipe, "stage_check", lambda *args: {"setup_checks_worst": "fail"})
    monkeypatch.setattr(pipe, "stage_geometry", lambda *args: pytest.fail("geometry must not start"))
    with pytest.raises(ValueError, match="Setup checks failed"):
        pipe.run_stages({}, ["check", "geometry"], work=tmp_path, state={})
    assert json.loads((tmp_path / "pipeline_state.json").read_text())["setup_checks_worst"] == "fail"


def test_unsupported_motion_does_not_launch(tmp_path):
    from hullres import solver_pyfluent
    cfg = {"solver": {"motion": "overset_6dof_urans"}}
    with pytest.raises(NotImplementedError, match="6DOF"):
        solver_pyfluent.setup_case(cfg, {}, tmp_path / "mesh", tmp_path)
    with pytest.raises(PreflightError, match="6DOF"):
        StudioSession._validate_solver_capabilities(cfg, ["solve"])


def test_idle_stop_is_a_noop_and_cannot_affect_the_next_job(studio):
    assert not studio.stop_active_job("terminate_discard")["accepted"]
    assert not studio._terminated and not studio._stop_mode
    with pytest.raises(RuntimeError, match="No matching"):
        studio.stop_active_job("save", job_id="expired")


def test_native_2027_capability_is_explicit(monkeypatch):
    spec = ansys_compat.spec_from_code(271)
    install = SimpleNamespace(spec=spec, fluent_ok=True)
    monkeypatch.setattr(ansys_compat, "select_ansys_installation", lambda v: (install, spec))
    monkeypatch.setattr(ansys_compat, "pyfluent_supported_codes", lambda: [261])
    with pytest.raises(ValueError, match="native"):
        ansys_compat.require_native_fluent("27.1")
    monkeypatch.setattr(ansys_compat, "pyfluent_supported_codes", lambda: [261, 271])
    assert ansys_compat.require_native_fluent("27.1") is install


def test_run_evidence_binds_geometry_conditions_and_results(tmp_path):
    post = tmp_path / "post"
    post.mkdir()
    output = post / "resistance_results.json"
    output.write_text('{"R_T_N": 123}')
    hull = tmp_path / "hull.stl"
    hull.write_bytes(b"original")
    cfg = {"hull": {"file": "hull.stl"}, "speed": {"value": 3}}
    status = lambda: run_provenance.evidence_status(tmp_path, cfg, tmp_path)
    assert status() == "unverified"
    digest = run_provenance.input_digest(cfg, tmp_path)
    run_provenance.write_evidence(tmp_path, digest, ["solve", "post"], 100)
    assert status() == "matched"
    cfg["speed"]["value"] = 3.01
    assert status() == "inputs_changed"
    cfg["speed"]["value"] = 3
    hull.write_bytes(b"replaced geometry")
    assert status() == "inputs_changed"
    hull.write_bytes(b"original")
    output.write_text('{"R_T_N": 3210}')
    assert status() == "results_changed"


def test_archive_failure_keeps_old_file_and_rejects_unsafe_names(tmp_path):
    path = tmp_path / "vessel.amsproj"
    path.write_bytes(b"old")
    with pytest.raises(OSError):
        with project_archive._atomic_bundle(path) as zf:
            zf.writestr("manifest.json", "{}")
            raise OSError("interrupted")
    assert path.read_bytes() == b"old"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("../sibling/file", "data")
        with pytest.raises(ValueError, match="archive path"):
            project_archive._archive_members(zf)


def test_fresh_projects_and_failed_load_preserve_user_data(tmp_path, monkeypatch):
    from hullres_api.session import ROOT

    (tmp_path / "config.yaml").write_bytes((ROOT / "config.yaml").read_bytes())
    monkeypatch.setattr(StudioSession, "refresh_hardware_cache", lambda s: {
        "gpu": {}, "ansys_installations": [], "cpu_count": 1,
    })
    session = StudioSession(tmp_path)
    first = session.new_project()
    old_folder = session.work_dir()
    assert first["hydro"]["kg_unknown"]
    assert session.prj.cfg["stability"]["kg"] is None
    old_folder.mkdir(parents=True, exist_ok=True)
    (old_folder / "notes.txt").write_text("keep")
    session.new_project()
    assert session.work_dir() != old_folder
    assert (old_folder / "notes.txt").read_text() == "keep"
    current, telemetry = session.prj, session._live_telemetry
    broken = tmp_path / "broken.amsproj"
    with zipfile.ZipFile(broken, "w") as zf:
        zf.writestr("project_config.yaml", "hull: {}\nwork_dir: ../foreign")
    with pytest.raises(ValueError, match="work directory"):
        project_archive.load_project_bundle(session, broken)
    assert session.prj is current and session._live_telemetry is telemetry
    project_archive.clear_loaded_results(session)
    clean = session.work_dir()
    (clean / "notes.txt").write_text("another note")
    project_archive.clear_loaded_results(session)
    assert session.work_dir() != clean and (clean / "notes.txt").read_text() == "another note"


@pytest.mark.parametrize("version", ("261", "271"))
def test_generated_solver_and_mesh_paths(version):
    from tools import validate_api_paths

    if int(version) not in ansys_compat.pyfluent_supported_codes():
        pytest.skip("The installed PyFluent package does not ship this schema.")
    missing, _ = validate_api_paths.check_solver(version)
    assert not missing
    assert not validate_api_paths.check_meshing(version)


def test_imported_geometry_cannot_be_replaced_by_preview(studio):
    studio.blade_result = SimpleNamespace(vlm_report={"mode": "client_fixed_geometry"})
    with pytest.raises(PreflightError, match="Re-rate"):
        studio.run_two_pass_spiral({"mode": "surrogate_fast"})


def test_import_and_rerate_use_original_measurements(studio, tmp_path):
    from hullres.blade import client_propeller, design_checks

    studio._model_disk_cfd = None
    studio._design_scale = 1.0
    studio.blade_inputs = {"D_m": 3.0, "auto_inject_vof": False}
    studio._build_blade_spec_dict = lambda _: {
        "n_propellers": 2,
        "conditions": [{"thrust_req_N": 120000, "ship_speed_ms": 8.0, "wake_fraction_eff": .25}],
        "engine": {"rpm_mcr": 205.0},
    }
    studio._anchor_provenance_unlocked = lambda **kw: None
    data = tmp_path / "vendor.csv"
    data.write_text("J,KT,KQ\n0,.4,.061\n.3,.34,.052\n.6,.21,.038\n.9,.1,.02\n1.2,-.1,-.01\n")
    client = TestClient(create_app(studio))
    first = client.post("/api/blade/import_client", json={
        "source_mode": "openwater_csv", "file_path": str(data), "D_m": 3,
        "sync": True, "pin_as_baseline": False, "write_dossier": False,
    })
    assert first.status_code == 200, first.text
    rating = studio._blade_rating()
    assert rating["source"] == "measured_table" and rating["estimated_geometry"]
    assert rating["engine"]["status"] == "unavailable"
    original = design_checks.compute_geometry_immutable_sha256(studio.blade_result.geometry_running)
    data.write_text("changed after original import")
    second = client.post("/api/blade/rerate", json={"rpm": 160.0, "sync": True})
    assert second.status_code == 200, second.text
    result = studio.blade_result
    assert design_checks.compute_geometry_immutable_sha256(result.geometry_running) == original
    assert client_propeller.measured_curve_from_result(result).kt(.6) == pytest.approx(.21)
    assert studio._blade_rating()["rpm"] == 160
    assert result.spec.engine.rpm_mcr is None


def test_file_preview_webview2_loopback_security_and_csp(tmp_path, monkeypatch):
    from hullres_api.session import ROOT

    (tmp_path / "config.yaml").write_bytes((ROOT / "config.yaml").read_bytes())
    monkeypatch.setattr(StudioSession, "refresh_hardware_cache", lambda s: {
        "gpu": {}, "ansys_installations": [], "cpu_count": 1,
    })
    sess = StudioSession(tmp_path)
    report_dir = sess.work_dir() / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    html_p = report_dir / "test_preview.html"
    html_p.write_text("<html><body><h1>Preview</h1></body></html>", encoding="utf-8")

    client = TestClient(create_app(sess))

    # WebView2 tauri.localhost embedded iframe/img: Origin: null + Sec-Fetch-Site: cross-site
    headers_wv2 = {
        "Host": "127.0.0.1:8765",
        "Origin": "null",
        "Sec-Fetch-Site": "cross-site",
    }
    r_get = client.get("/api/file_preview", params={"path": str(html_p)}, headers=headers_wv2)
    assert r_get.status_code == 200, r_get.text
    csp = r_get.headers.get("content-security-policy", "")
    assert "sandbox allow-scripts; default-src 'none';" in csp
    assert "img-src data: blob: http://127.0.0.1:* http://localhost:*;" in csp
    assert "style-src 'unsafe-inline' http://127.0.0.1:* http://localhost:*;" in csp
    assert "font-src data: http://127.0.0.1:* http://localhost:*;" in csp

    r_head = client.head("/api/file_preview", params={"path": str(html_p)}, headers=headers_wv2)
    assert r_head.status_code == 200

    r_dl = client.head("/api/files/download", params={"path": str(html_p)}, headers=headers_wv2)
    assert r_dl.status_code == 200

    # Cross-site JSON API & cross-site mutations & untrusted origins & bad hosts stay blocked (403)
    assert client.get("/api/state", headers=headers_wv2).status_code == 403
    assert client.post("/api/project/new", headers=headers_wv2).status_code == 403
    assert client.get(
        "/api/file_preview",
        params={"path": str(html_p)},
        headers={"Host": "127.0.0.1:8765", "Origin": "https://evil.example"},
    ).status_code == 403
    assert client.get(
        "/api/file_preview",
        params={"path": str(html_p)},
        headers={"Host": "evil.example:8765"},
    ).status_code == 403


def test_jobs_history_persistence_and_api_jobs(tmp_path, monkeypatch):
    import shutil
    from hullres_api.session import ROOT

    (tmp_path / "config.yaml").write_bytes((ROOT / "config.yaml").read_bytes())
    hull_p = tmp_path / "wigley_half.stl"
    shutil.copyfile(ROOT / "examples" / "wigley" / "wigley_half.stl", hull_p)
    monkeypatch.setattr(StudioSession, "refresh_hardware_cache", lambda s: {
        "gpu": {}, "ansys_installations": [], "cpu_count": 1,
    })
    sess = StudioSession(tmp_path)
    sess.prj.load_hull(hull_p, preserve_config=True)
    # Run synchronous blade synthesis -> persists completed job in jobs_history.json
    res = sess.start_blade_synthesis({"opt_mode": "direct", "export_cad": False}, sync=True)
    assert res["jobs"]["last"]["status"] == "completed"
    hist_file = sess.work_dir() / "jobs_history.json"
    assert hist_file.is_file()
    hist_disk = json.loads(hist_file.read_text(encoding="utf-8"))
    assert len(hist_disk) >= 1
    assert hist_disk[0]["status"] == "completed"
    assert hist_disk[0]["elapsed_s"] is not None
    assert hist_disk[0]["finished_at"] is not None
    assert "input_snapshot" in hist_disk[0]

    # parametric_optimize creates tracked history item and never fails into solver recovery
    client = TestClient(create_app(sess))
    r_jobs = client.get("/api/jobs")
    assert r_jobs.status_code == 200
    j_body = r_jobs.json()
    assert len(j_body["history"]) >= 1

    from hullres_api import blade_bridge
    monkeypatch.setattr(
        blade_bridge,
        "optimize_session_parametric_curves",
        lambda s, p: {"ok": True, "best": {"eta": 0.68}, "state": s.snapshot()},
    )
    r_opt = client.post("/api/blade/parametric_curves/optimize", json={"objective_focus": "balanced", "n_candidates": 8})
    assert r_opt.status_code == 200, r_opt.text
    j_after = client.get("/api/jobs").json()
    assert any(item["kind"] == "parametric_optimize" and item["status"] == "completed" for item in j_after["history"])


def test_preflight_and_structured_422_validation(tmp_path, monkeypatch):
    from hullres_api.session import ROOT

    (tmp_path / "config.yaml").write_bytes((ROOT / "config.yaml").read_bytes())
    monkeypatch.setattr(StudioSession, "refresh_hardware_cache", lambda s: {
        "gpu": {}, "ansys_installations": [], "cpu_count": 1,
    })
    sess = StudioSession(tmp_path)
    # Without hull loaded: preflight blocks resistance/studies/propulsor/selfprop
    snap_empty = sess.snapshot()
    pf = snap_empty["preflight"]
    assert pf["can_solve_resistance"] is False
    assert pf["can_estimate_empirical"] is False
    assert pf["hull"]["status"] in ("blocked", "ready")
    assert len(pf["cfd"]["blockers"]) >= 1

    client = TestClient(create_app(sess))
    r_res = client.post("/api/studio/resistance", json={"mode": "single"})
    assert r_res.status_code == 422
    b_res = r_res.json()
    assert "detail" in b_res and isinstance(b_res.get("errors"), list) and len(b_res["errors"]) >= 1
    assert b_res["errors"][0]["fix_stage"] == "hull"

    r_exp = client.post(
        "/api/studio/explore",
        json={"kind": "resistance", "method": "factorial", "budget": 16, "seed": 42, "lower": [1.0, 0.1], "upper": [2.0, 0.2]},
    )
    assert r_exp.status_code == 422
    b_exp = r_exp.json()
    assert "detail" in b_exp and isinstance(b_exp.get("errors"), list) and len(b_exp["errors"]) >= 1


def test_hull_hydro_appendages_boundaries_solver_fossen_m1_fixes(tmp_path, monkeypatch):
    import shutil
    from hullres_api import help_catalog
    from hullres_api.session import ROOT
    from hullres_gui.state import hydro_sync

    # R1: help_catalog fixed card references, P8 parametric optimizer topic, and 100% navigation.ts topic match
    topics = {t["id"]: t for t in help_catalog.build_help_catalog_static()["topics"]}
    assert "Hull Card 3" not in json.dumps(topics["s1_domain_bois"])
    assert "Hull Card 3" not in json.dumps(topics["s1_boundaries_prop_plane"])
    assert "Rotor & Coupling" in json.dumps(topics["s1_boundaries_prop_plane"])
    assert "Auto-Optimize Blade Shape" in json.dumps(topics["s3_foil_skew_nozzle_esd"])
    nav_src = (ROOT / "hullres_desktop" / "src" / "navigation.ts").read_text(encoding="utf-8")
    nav_topic_ids = __import__("re").findall(r'helpTopicId:\s*"([^"]+)"', nav_src)
    assert len(nav_topic_ids) >= 24
    missing_topics = [tid for tid in nav_topic_ids if tid not in topics]
    assert not missing_topics, f"Unresolved navigation.ts helpTopicIds: {missing_topics}"

    (tmp_path / "config.yaml").write_bytes((ROOT / "config.yaml").read_bytes())
    hull_p = tmp_path / "wigley_half.stl"
    shutil.copyfile(ROOT / "examples" / "wigley" / "wigley_half.stl", hull_p)
    monkeypatch.setattr(StudioSession, "refresh_hardware_cache", lambda s: {
        "gpu": {}, "ansys_installations": [], "cpu_count": 1,
    })
    sess = StudioSession(tmp_path)
    sess.prj.load_hull(hull_p, preserve_config=True)

    # H4: z_wl waterline_mode persistence
    snap_zwl = sess.update_hydro({"waterline_mode": "z_wl", "waterline_z": 0.145})
    assert snap_zwl["hydro"]["waterline_mode"] == "z_wl"
    assert snap_zwl["hydro"]["z_wl"] == pytest.approx(0.145, abs=1e-4)
    snap_zwl2 = sess.snapshot()
    assert snap_zwl2["hydro"]["waterline_mode"] == "z_wl"

    # H8: appendages wake_shadow_active false when shaft/strut disabled, true + per_component when enabled
    snap_app_off = sess.snapshot()
    assert snap_app_off["appendages"]["wake_shadow_active"] is False
    snap_app_on = sess.update_hydro({"appendages": {"enabled": True, "shafts": True, "shaft_length_m": 0.4, "shaft_diameter_m": 0.03}})
    assert snap_app_on["appendages"]["wake_shadow_active"] is True
    assert len(snap_app_on["appendages"]["per_component"]) >= 1

    # H12: auto_assign_faces_with_summary + repeat call with existing Dict[str, List[int]] + restore_groups undo
    client = TestClient(create_app(sess))
    sess.prj.hull_groups = {"deck": [0]}
    r_af = client.post("/api/hull/auto_faces")
    assert r_af.status_code == 200, r_af.text
    af_body = r_af.json()
    assert af_body["ok"] is True
    assert "group_counts" in af_body["summary"]
    assert "changed_faces" in af_body["summary"]
    assert af_body["summary"]["previous_hull_groups"] == {"deck": [0]}
    assert af_body["state"]["boundaries"]["last_auto_assign"]["total_faces"] > 0
    # Second consecutive call when p.hull_groups holds group->indices mapping must also return 200
    r_af2 = client.post("/api/hull/auto_faces")
    assert r_af2.status_code == 200, r_af2.text
    # Undo restores native Dict[str, List[int]] format cleanly
    sess.prj.hull_groups = {"deck": [0]}
    r_af3 = client.post("/api/hull/auto_faces")
    assert r_af3.status_code == 200
    sess.update_boundaries({"action": "restore_groups"})
    assert sess.prj.hull_groups == {"deck": [0]}
    assert sess.snapshot()["boundaries"]["last_auto_assign"] is None

    # R2: attitude_mode + form_factor_mode persistence & normalization
    snap_r2 = sess.update_cfd_config({"attitude_mode": "quasi_static", "form_factor_mode": "prohaska"})
    assert snap_r2["cfd_extras"]["attitude_mode"] == "quasi_static_fs"
    assert snap_r2["cfd_extras"]["form_factor_mode"] == "prohaska"

    # R3: scale_ratio change must NOT blow up disabled sweep defaults, and invalid >60 m/s sweep rejected
    sess.prj.cfg.setdefault("sweep", {})["enabled"] = False
    sess.prj.cfg["sweep"]["speed_min"] = 0.9
    sess.prj.cfg["sweep"]["speed_max"] = 1.7
    sess.prj.set_scale_ratio(25.0)
    assert sess.prj.cfg["sweep"]["speed_min"] == pytest.approx(0.9)
    assert sess.prj.cfg["sweep"]["speed_max"] == pytest.approx(1.7)
    with pytest.raises(ValueError, match="between 0.01 and 80.0"):
        sess.update_cfd_config({"sweep": {"speed_min": 112.5, "speed_max": 212.5}})
    # Unit-aware sweep limits allow valid full-scale knots (e.g. 85 kn <= 150 kn)
    snap_kn = sess.update_cfd_config({"sweep": {"unit": "kn", "speed_min": 15.0, "speed_max": 85.0}})
    assert snap_kn["project"]["cfg"]["sweep"]["unit"] == "kn"

    # D3: FPP hulls exclude cpp_slew from imo_maneuvers.crash_stop.modes_available
    sess.blade_inputs["kind"] = "fpp"
    sess._fossen_cache = (None, {"available": False})
    snap_fpp = sess.snapshot()
    cs_fpp = (snap_fpp.get("fossen") or {}).get("imo_maneuvers", {}).get("crash_stop", {})
    mode_ids_fpp = [m.get("id") if isinstance(m, dict) else m for m in (cs_fpp.get("modes_available") or [])]
    assert "cpp_slew" not in mode_ids_fpp

    # Reports Hub missing_requirements emitted cleanly matching MissingEvidenceItem contract
    rh = snap_fpp["reports_hub"]
    assert isinstance(rh["cfd"]["missing_requirements"], list)
    assert isinstance(rh["propulsor"]["missing_requirements"], list)
    for item in rh["cfd"]["missing_requirements"] + rh["propulsor"]["missing_requirements"]:
        assert {"key", "label", "reason", "action_stage", "action_subject", "action_label"} <= set(item.keys())


def test_fpp_excludes_cpp_slew_across_session_and_extract(tmp_path, monkeypatch):
    """Regression (D3): FPP hulls must never select or expose cpp_slew in Fossen crash_stop."""
    import shutil
    from hullres import fossen as fos_mod
    from hullres_api.session import ROOT

    (tmp_path / "config.yaml").write_bytes((ROOT / "config.yaml").read_bytes())
    hull_p = tmp_path / "wigley_half.stl"
    shutil.copyfile(ROOT / "examples" / "wigley" / "wigley_half.stl", hull_p)
    monkeypatch.setattr(StudioSession, "refresh_hardware_cache", lambda s: {
        "gpu": {}, "ansys_installations": [], "cpu_count": 1,
    })
    sess = StudioSession(tmp_path)
    sess.prj.load_hull(hull_p, preserve_config=True)
    sess.blade_inputs["kind"] = "fpp"
    sess.prj.cfg.setdefault("propeller", {})["kind"] = "fpp"
    sess._fossen_cache = (None, {"available": False})

    snap_fpp = sess.snapshot()
    cs_snap = ((snap_fpp.get("fossen") or {}).get("imo_maneuvers") or {}).get("crash_stop") or {}
    mode_ids_snap = [m["id"] if isinstance(m, dict) else m for m in (cs_snap.get("modes_available") or [])]
    assert cs_snap.get("machinery_mode") != "cpp_slew"
    assert "cpp_slew" not in mode_ids_snap

    # Even if extract_fossen_model receives default cpp_* kwargs alongside propulsor_kind="fpp",
    # FPP must remain non-CPP and exclude cpp_slew.
    fos_direct = fos_mod.extract_fossen_model(
        sess,
        propulsor_kind="fpp",
        cpp_slew_time_s=15.0,
        cpp_ahead_pitch_deg=22.0,
        cpp_astern_pitch_deg=-26.0,
    )
    cs_direct = ((fos_direct.get("imo_maneuvers") or {}).get("crash_stop")) or {}
    mode_ids_direct = [m["id"] if isinstance(m, dict) else m for m in (cs_direct.get("modes_available") or [])]
    assert cs_direct.get("machinery_mode") != "cpp_slew"
    assert "cpp_slew" not in mode_ids_direct

    client = TestClient(create_app(sess))
    r_cs = client.post("/api/fossen/crash_stop", json={"machinery_mode": "cpp_slew"})
    assert r_cs.status_code == 200
    cs_api = (((r_cs.json().get("fossen") or {}).get("imo_maneuvers") or {}).get("crash_stop")) or {}
    mode_ids_api = [m["id"] if isinstance(m, dict) else m for m in (cs_api.get("modes_available") or [])]
    assert cs_api.get("machinery_mode") != "cpp_slew"
    assert "cpp_slew" not in mode_ids_api


def test_waterline_z_wl_persists_across_to_cfg_and_yaml_roundtrip(tmp_path, monkeypatch):
    """Regression (H4): z_wl waterline_mode and waterline_z must survive Project.to_cfg() and /api/config/yaml."""
    import shutil
    from hullres_api.session import ROOT

    (tmp_path / "config.yaml").write_bytes((ROOT / "config.yaml").read_bytes())
    hull_p = tmp_path / "wigley_half.stl"
    shutil.copyfile(ROOT / "examples" / "wigley" / "wigley_half.stl", hull_p)
    monkeypatch.setattr(StudioSession, "refresh_hardware_cache", lambda s: {
        "gpu": {}, "ansys_installations": [], "cpu_count": 1,
    })
    sess = StudioSession(tmp_path)
    sess.prj.load_hull(hull_p, preserve_config=True)

    client = TestClient(create_app(sess))
    assert client.post("/api/hydro/update", json={"waterline_mode": "z_wl"}).status_code == 200
    r_edit = client.post("/api/hydro/update", json={"waterline_z": 0.142})
    assert r_edit.status_code == 200
    assert r_edit.json()["hydro"]["waterline_mode"] == "z_wl"
    assert r_edit.json()["hydro"]["z_wl"] == pytest.approx(0.142, abs=1e-4)

    exported_cfg = sess.prj.to_cfg()
    assert exported_cfg["waterline"]["mode"] == "z_wl"
    assert exported_cfg["waterline"]["waterline_z"] == pytest.approx(0.142, abs=1e-4)

    yaml_txt = client.get("/api/config/yaml").json()["yaml"]
    r_apply = client.post("/api/config/yaml", json={"yaml": yaml_txt})
    assert r_apply.status_code == 200
    assert r_apply.json()["hydro"]["waterline_mode"] == "z_wl"
    assert r_apply.json()["hydro"]["z_wl"] == pytest.approx(0.142, abs=1e-4)


