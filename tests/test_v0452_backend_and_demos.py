"""Regression tests for v0.45.2 backend, demo provenance, archiver, unified report, security, and concurrency fixes."""

from __future__ import annotations

import copy
import json
import threading
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import numpy as np
import pytest
import trimesh
import yaml

from hullres import studies
from hullres_api import (
    binary_mesh,
    blade_bridge,
    commercial_benchmarks,
    desktop_security,
    project_archive,
    unified_report,
)
from hullres_api.server import create_app
from hullres_api.session import StudioSession

ROOT = Path(__file__).resolve().parents[1]

SOLVED_DEMO_RUNS = (
    "wigley_demo",
    "naval_dtmb5415_demo",
    "commercial_retrofit_demo",
    "wigley_behind_mrf_selfprop",
    "wigley_converged_selfprop",
    "wigley_e2e_bare_vof",
)


@pytest.fixture(scope="module")
def shared_session() -> StudioSession:
    return StudioSession(ROOT)


def test_demo_yaml_assets_and_run_evidence_files_exist() -> None:
    for run_name in SOLVED_DEMO_RUNS:
        ev_path = ROOT / "runs" / run_name / "post" / "run_evidence.json"
        assert ev_path.is_file(), f"Missing run_evidence.json for {run_name}"
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        assert ev.get("schema") == 1
        assert isinstance(ev.get("inputs"), str) and len(ev["inputs"]) == 64
        assert "resistance_results.json" in (ev.get("outputs") or {})

    demo_files = sorted((ROOT / "demos").glob("*.yaml"))
    assert len(demo_files) == 5
    for dp in demo_files:
        cfg = yaml.safe_load(dp.read_text(encoding="utf-8"))
        wd = ROOT / str(cfg["work_dir"])
        assert wd.is_dir(), f"{dp.name} points to missing work_dir {wd}"
        hull_cfg = cfg.get("hull") or {}
        assert (ROOT / str(hull_cfg["file"])).is_file(), f"{dp.name} missing hull.file"
        if hull_cfg.get("mesh_file"):
            assert (ROOT / str(hull_cfg["mesh_file"])).is_file(), f"{dp.name} missing hull.mesh_file"
        ow_cfg = (cfg.get("propeller") or {}).get("open_water") or {}
        if ow_cfg.get("file"):
            assert (ROOT / str(ow_cfg["file"])).is_file(), f"{dp.name} missing open_water.file"


def test_startup_and_all_five_demos_verify_provenance_and_flip_stale_on_mutation() -> None:
    sess = StudioSession(ROOT)
    snap0 = sess.snapshot()
    assert snap0["cfd_results"]["available"] is True
    assert snap0["cfd_results"]["verified"] is True
    assert snap0["cfd_results"]["evidence_status"] == "matched"
    assert snap0["provenance"]["any_stale"] is False
    sec0 = unified_report._collect_sections_data(sess)
    assert sec0["cfd_avail"] is True
    assert len(sec0["cfd_figs"]) > 0

    app = create_app(sess)
    with TestClient(app) as client:
        demos = client.get("/api/project/demos").json()["items"]
        assert len(demos) == 5
        for item in demos:
            resp = client.post("/api/project/load_demo", json={"id": item["id"], "include_results": True})
            assert resp.status_code == 200, f"Failed loading {item['id']}: {resp.text}"
            state = resp.json()
            assert state["cfd_results"]["available"] is True
            assert state["cfd_results"]["verified"] is True, f"{item['id']} not verified: {state['cfd_results']}"
            assert state["provenance"]["any_stale"] is False, f"{item['id']} stale: {state['provenance']}"
            sec = unified_report._collect_sections_data(sess)
            assert sec["cfd_avail"] is True
            if (sess.work_dir() / "post" / "convergence_cd_cf.png").is_file():
                assert len(sec["cfd_figs"]) > 0

        # Mutate speed on the currently loaded demo -> must immediately flip verified=False & STALE
        orig_speed_cfg = copy.deepcopy(sess.prj.cfg.get("speed") or {})
        mut_state = sess.update_cfd_config({"speed": {"value": float(sess.prj.given_speed_ms) * 1.05, "unit": "m/s"}})
        assert mut_state["cfd_results"]["verified"] is False
        assert mut_state["cfd_results"]["evidence_status"] == "inputs_changed"
        assert mut_state["provenance"]["any_stale"] is True
        assert unified_report._collect_sections_data(sess)["cfd_avail"] is False

        # Restore speed, then mutate draft -> must also flip verified=False & STALE
        sess.prj.cfg["speed"] = orig_speed_cfg
        assert sess.snapshot()["cfd_results"]["verified"] is True
        mut_draft = sess.update_hydro({"draft": float(sess.prj.draft) * 1.04})
        assert mut_draft["cfd_results"]["verified"] is False
        assert mut_draft["provenance"]["any_stale"] is True


def test_project_archiver_subdirs_and_yaml_inspect_blade_power(tmp_path: Path) -> None:
    assert "project_reports" in project_archive.RESULT_SUBDIRS
    assert "fossen_python" in project_archive.RESULT_SUBDIRS

    wd = tmp_path / "runs" / "demo_inspect"
    (wd / "blade_design").mkdir(parents=True)
    (wd / "post").mkdir(parents=True)
    (wd / "post" / "resistance_results.json").write_text(
        json.dumps({"R_T_N": 4500.0, "speed": {"V": 6.0}}),
        encoding="utf-8",
    )
    (wd / "blade_design" / "propeller_design_result.json").write_text(
        json.dumps({
            "geometry_running": {"Z": 5, "D_m": 3.2},
            "bem3d_steady": {"P_D_W": 1250450.0},
        }),
        encoding="utf-8",
    )
    yml = tmp_path / "inspect_me.yaml"
    yml.write_text(
        yaml.safe_dump({
            "project_name": "inspect_me",
            "work_dir": "runs/demo_inspect",
            "hull": {"file": "examples/wigley/wigley_half.stl"},
        }),
        encoding="utf-8",
    )
    info = project_archive.inspect_project_file(yml, ROOT)
    assert info["has_blade_results"] is True
    assert info["summary"]["blade_pd_kW"] == pytest.approx(1250.45)

    # Verify save_project_bundle bundles project_reports/ and fossen_python/ inside .amsproj
    shutil = __import__("shutil")
    shutil.copyfile(ROOT / "config.yaml", tmp_path / "config.yaml")
    hull_dst = tmp_path / "examples" / "wigley" / "wigley_half.stl"
    hull_dst.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "examples" / "wigley" / "wigley_half.stl", hull_dst)

    sess = StudioSession(tmp_path)
    sess.prj.load_hull(hull_dst, preserve_config=True)
    cur_wd = sess.work_dir()
    (cur_wd / "project_reports").mkdir(parents=True, exist_ok=True)
    (cur_wd / "project_reports" / "00_Project_Reports.html").write_text("<html>portal</html>", encoding="utf-8")
    (cur_wd / "fossen_python").mkdir(parents=True, exist_ok=True)
    (cur_wd / "fossen_python" / "fossen_6dof.py").write_text("# 6dof sim\n", encoding="utf-8")

    arc_path = tmp_path / "bundled.amsproj"
    project_archive.save_project_bundle(sess, arc_path, include_results=True)
    project_archive.load_project_bundle(sess, arc_path, include_results=True, extract_dir=tmp_path / "extracted")
    assert (sess.work_dir() / "project_reports" / "00_Project_Reports.html").is_file()
    assert (sess.work_dir() / "fossen_python" / "fossen_6dof.py").is_file()


def test_blade_parametric_edit_and_optimize_clear_stale_rans_signoff(monkeypatch: pytest.MonkeyPatch) -> None:
    from hullres.blade import parametric_curves as pc_mod

    fake_geom = SimpleNamespace(metadata={"post_bem_immutable_sha256": "abc123"})
    base_res = SimpleNamespace(
        converged=True,
        cfd_openwater={"KT_rans": 0.21, "converged": True},
        design_checks={"hard_gates_passed": True},
        geometry_running=fake_geom,
        metadata={
            "parametric_curves": {"pitch": {}},
            "parametric_curve_optimization": {"available": True},
            "design_procedure_stages": [],
            "pumpjet_stator": {"enabled": False},
        },
    )
    edited_res = copy.deepcopy(base_res)
    opt_res = copy.deepcopy(base_res)

    monkeypatch.setattr(pc_mod, "evaluate_parametric_blade_result", lambda *a, **kw: copy.deepcopy(edited_res))
    monkeypatch.setattr(pc_mod, "optimize_parametric_curves", lambda *a, **kw: copy.deepcopy(opt_res))
    monkeypatch.setattr(pc_mod, "populate_result_parametric_metadata", lambda r: None)

    sess = SimpleNamespace(
        _lock=threading.RLock(),
        blade_result=copy.deepcopy(base_res),
        blade_rans_report={"KT_rans": 0.21, "converged": True},
        preview_pareto_geom=None,
        active_candidate_id="CERTIFIED_WINNER",
        _blade_ser_cache=(None, {}),
        _fossen_cache=(None, {}),
        work_dir=lambda: ROOT / "runs" / "wigley_demo",
        snapshot=lambda: {"ok": True},
    )

    blade_bridge.update_session_parametric_curves(sess, {"overrides": {"pitch": {"tip_delta": 0.02}}})
    assert sess.blade_rans_report is None
    assert sess.blade_result.cfd_openwater is None

    # Attach RANS report to edited blade, then optimize -> must clear again
    sess.blade_rans_report = {"KT_rans": 0.22, "converged": True}
    sess.blade_result.cfd_openwater = {"KT_rans": 0.22, "converged": True}
    blade_bridge.optimize_session_parametric_curves(sess, {"from_baseline": False, "n_candidates": 4})
    assert sess.blade_rans_report is None
    assert sess.blade_result.cfd_openwater is None


def test_unified_report_bollard_re_zero_fullscale_units_and_ittc_highlights(
    shared_session: StudioSession, tmp_path: Path
) -> None:
    base_d = unified_report._collect_sections_data(shared_session)

    # 1. Model-scale (LWL ~ 3.014 m, lam_u = 1.0): drag/power stay in N and W, and ITTC rows 08/09/11/12 highlighted
    d_mod = copy.deepcopy(base_d)
    html_mod = tmp_path / "model.html"
    unified_report._write_unified_html(d_mod, html_mod)
    txt_mod = html_mod.read_text(encoding="utf-8")
    assert " W (" in txt_mod
    for step_hl in ("08", "09", "11", "12"):
        assert f'<tr class="hl"><td class=\'num\'>{step_hl}</td>' in txt_mod

    # 2. Full-scale + static bollard (Re = 0.0, Fn = 0.0, LWL = 142.0 m): kN/kW units and Re = 0.000e+00 (never 1.000e+08)
    d_full = copy.deepcopy(base_d)
    d_full["cfd_avail"] = True
    d_full["hyd"] = {**d_full["hyd"], "speed_ms": 0.0, "speed_kn": 0.0, "froude": 0.0, "reynolds": 0.0}
    d_full["hyd_sum"] = {**d_full["hyd_sum"], "LWL [m]": 142.0}
    d_full["cfd_h"] = {**d_full["cfd_h"], "R_T_N": 521120.0, "fn": 0.0, "re": 0.0}
    d_full["sp"] = {**d_full["sp"], "rpm": 108.4, "R_T0": 521120.0, "P_D": 8394872.0, "T": 267927.0, "n_propellers": 2}
    d_full["commercial"] = {
        **d_full["commercial"],
        "scale_regime": {
            **(d_full["commercial"].get("scale_regime") or {}),
            "mode": "full_scale",
            "active_scale_ratio": 1.0,
            "ship": {
                **(((d_full["commercial"].get("scale_regime") or {}).get("ship")) or {}),
                "L_m": 142.0,
                "V_kn": 0.0,
                "R_TS_bare_kN": 521.12,
            },
        },
    }
    html_full = tmp_path / "full_bollard.html"
    pdf_full = tmp_path / "full_bollard.pdf"
    unified_report._write_unified_html(d_full, html_full)
    unified_report._write_unified_pdf(d_full, pdf_full)
    txt_full = html_full.read_text(encoding="utf-8")
    assert "521.12 kN" in txt_full
    assert "8,394.87 kW" in txt_full or "8394.87 kW" in txt_full
    assert "T/shaft = 267.93 kN" in txt_full
    assert pdf_full.read_bytes().startswith(b"%PDF")

    # Verify PDF text stream / uncompressed check via PyMuPDF or pypdf if available, or directly check helper logic
    assert unified_report._first_not_none(d_full["cfd_h"].get("re"), d_full["hyd"].get("reynolds"), default=1e8) == 0.0


def test_negative_wake_resilience_and_commercial_settings_sync(shared_session: StudioSession) -> None:
    app = create_app(shared_session)
    with TestClient(app) as client:
        orig_w = shared_session.blade_inputs.get("wake_fraction_eff")
        orig_t = shared_session.blade_inputs.get("thrust_deduction")
        try:
            shared_session.blade_inputs["wake_fraction_eff"] = -0.045
            shared_session.blade_inputs["thrust_deduction"] = -0.015
            r_neg = client.get("/api/state")
            assert r_neg.status_code == 200

            # Extreme out-of-range wake also falls back cleanly instead of wedging /api/state with HTTP 500
            shared_session.blade_inputs["wake_fraction_eff"] = 0.99
            r_oob = client.get("/api/state")
            assert r_oob.status_code == 200

            # Commercial settings persistence & sea_margin_pct sync
            r_comm = client.post(
                "/api/commercial/update",
                json={
                    "co2_factor_t_per_t_fuel": 3.206,
                    "design_scale_ratio": 24.5,
                    "sea_margin_pct": 18.5,
                },
            )
            assert r_comm.status_code == 200
            comm_cfg = shared_session.prj.cfg.get("commercial") or {}
            assert comm_cfg["co2_factor_t_per_t_fuel"] == pytest.approx(3.206)
            assert comm_cfg["design_scale_ratio"] == pytest.approx(24.5)
            assert shared_session.blade_inputs["sea_margin_pct"] == pytest.approx(18.5)
        finally:
            shared_session.blade_inputs["wake_fraction_eff"] = orig_w
            shared_session.blade_inputs["thrust_deduction"] = orig_t


def test_desktop_security_roots_types_open_path_export_single_and_tauri_cors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_dir = tmp_path / "app_root"
    ext_proj_dir = tmp_path / "external_project"
    work_dir = ext_proj_dir / "work_dir"
    study_dir = studies.study_root(work_dir) / "speed_sweep"
    outside_dir = tmp_path / "outside_secret"
    for d in (root_dir, work_dir, study_dir, outside_dir):
        d.mkdir(parents=True, exist_ok=True)

    study_html = study_dir / "study_report.html"
    study_html.write_text("<html>study</html>", encoding="utf-8")
    rhino_file = ext_proj_dir / "propulsor.3dm"
    rhino_file.write_bytes(b"3DM")
    usd_file = work_dir / "scene.usda"
    usd_file.write_text("#usda 1.0\n", encoding="utf-8")
    py_file = work_dir / "fossen_sim.py"
    py_file.write_text("print('sim')\n", encoding="utf-8")
    m_file = work_dir / "fossen_sim.m"
    m_file.write_text("% matlab\n", encoding="utf-8")
    pff_file = work_dir / "blade.pff"
    pff_file.write_text("pff\n", encoding="utf-8")
    secret_csv = outside_dir / "secret.csv"
    secret_csv.write_text("a,b\n1,2\n", encoding="utf-8")

    stub_sess = SimpleNamespace(
        root=root_dir,
        work_dir=lambda: work_dir,
        prj=SimpleNamespace(base_dir=ext_proj_dir),
    )

    for allowed_f in (study_html, rhino_file, usd_file, py_file, m_file, pff_file):
        assert desktop_security.local_file(stub_sess, allowed_f) == allowed_f.resolve()

    with pytest.raises(HTTPException) as exc_out:
        desktop_security.local_file(stub_sess, secret_csv)
    assert exc_out.value.status_code == 403

    # Verify /api/open_path blocks scripts/executables and /api/reports/export_single blocks outside files
    shutil = __import__("shutil")
    shutil.copyfile(ROOT / "config.yaml", root_dir / "config.yaml")
    monkeypatch.setattr(StudioSession, "refresh_hardware_cache", lambda s: {"gpu": {}, "ansys_installations": [], "cpu_count": 2})
    real_sess = StudioSession(root_dir)
    real_sess.prj.config_path = ext_proj_dir / "project_config.yaml"
    real_sess.prj.cfg["work_dir"] = str(work_dir)

    started_paths: list[str] = []
    monkeypatch.setattr("os.startfile", lambda p: started_paths.append(str(p)), raising=False)

    app = create_app(real_sess)
    with TestClient(app) as client:
        # .py is downloadable via /api/files/download, but blocked in /api/open_path!
        dl = client.get("/api/files/download", params={"path": str(py_file)})
        assert dl.status_code == 200

        for blocked_ext in (".py", ".bat", ".cmd", ".ps1", ".exe", ".vbs", ".js", ".msi", ".lnk"):
            f_blk = work_dir / f"test_script{blocked_ext}"
            f_blk.write_text("noop", encoding="utf-8")
            r_open = client.post("/api/open_path", json={"path": str(f_blk)})
            assert r_open.status_code == 403, f"Expected 403 for {blocked_ext}, got {r_open.status_code}"
        assert started_paths == []

        # Sibling *_studies HTML opens and exports cleanly, whereas secret_csv outside roots returns 403!
        r_exp_bad = client.post(
            "/api/reports/export_single",
            json={"source_path": str(secret_csv), "dest_path": str(tmp_path / "leaked.csv")},
        )
        assert r_exp_bad.status_code == 403
        assert not (tmp_path / "leaked.csv").exists()

        r_exp_ok = client.post(
            "/api/reports/export_single",
            json={"source_path": str(study_html), "dest_path": str(tmp_path / "exported_study.html")},
        )
        assert r_exp_ok.status_code == 200
        assert (tmp_path / "exported_study.html").is_file()

        # Verify :5173 origin gating under HULLRES_TAURI=1 vs HULLRES_DEV_CORS=1
        monkeypatch.setenv("HULLRES_TAURI", "1")
        monkeypatch.delenv("HULLRES_DEV_CORS", raising=False)
        assert client.get("/api/health", headers={"origin": "http://localhost:5173"}).status_code == 403
        assert client.get("/api/health", headers={"origin": "http://127.0.0.1:5173"}).status_code == 403
        assert client.get("/api/health", headers={"origin": "http://tauri.localhost"}).status_code == 200

        monkeypatch.setenv("HULLRES_DEV_CORS", "1")
        assert client.get("/api/health", headers={"origin": "http://localhost:5173"}).status_code == 200


def test_thread_safety_rans_lock_auto_synthesize_stop_and_premesh_cache_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. _PREMESH_HULL_CACHE content hash distinguishes distinct geometries independent of id()
    box_a = trimesh.creation.box(extents=(3.0, 0.5, 0.3))
    box_b = trimesh.creation.box(extents=(4.2, 0.7, 0.4))
    box_a_clone = trimesh.creation.box(extents=(3.0, 0.5, 0.3))
    key_a = binary_mesh._premesh_hull_geometry_key(box_a)
    key_b = binary_mesh._premesh_hull_geometry_key(box_b)
    key_a2 = binary_mesh._premesh_hull_geometry_key(box_a_clone)
    assert key_a != key_b
    assert key_a == key_a2

    # 2. auto_synthesize_project registers active_job and stops cleanly when stop_active_job is requested
    shutil = __import__("shutil")
    shutil.copyfile(ROOT / "config.yaml", tmp_path / "config.yaml")
    hull_p = tmp_path / "wigley_half.stl"
    shutil.copyfile(ROOT / "examples" / "wigley" / "wigley_half.stl", hull_p)
    monkeypatch.setattr(StudioSession, "refresh_hardware_cache", lambda s: {"gpu": {}, "ansys_installations": [], "cpu_count": 2})
    sess = StudioSession(tmp_path)
    sess.prj.load_hull(hull_p, preserve_config=True)

    def stop_on_populate(*args, **kwargs):
        assert sess.active_job is not None and sess.active_job["kind"] == "auto_synthesize"
        stop_resp = sess.stop_active_job("stage", job_id=sess.active_job["id"])
        assert stop_resp["accepted"] is True
        return sess.snapshot()

    monkeypatch.setattr(sess, "populate_blade_from_run_or_hull", stop_on_populate)
    res_stop = sess.auto_synthesize_project({"build_unified_dossier": False, "export_cad": False})
    assert res_stop["ok"] is False
    assert res_stop["stopped"] == "stage"
    assert sess.active_job is None
    assert sess.last_job is not None and sess.last_job["status"] == "stopped"

    # 3. _execute_blade_rans_signoff_blocking mutates blade_result under self._lock
    from hullres.blade import cfd_openwater, dossier

    class TrackingLock:
        def __init__(self) -> None:
            self._rlock = threading.RLock()
            self.depth = 0

        def __enter__(self) -> "TrackingLock":
            self._rlock.acquire()
            self.depth += 1
            return self

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:
            self.depth -= 1
            self._rlock.release()

    tlock = TrackingLock()
    sess._lock = tlock  # type: ignore[assignment]

    class GuardedDict(dict):
        def update(self, *args, **kwargs) -> None:  # type: ignore[override]
            assert tlock.depth > 0, "cad_files mutated outside self._lock"
            return super().update(*args, **kwargs)

    class GuardedBladeResult:
        def __init__(self) -> None:
            self.geometry_running = SimpleNamespace()
            self.geometry_unloaded = SimpleNamespace()
            self.bem3d_steady = {}
            self.spec = SimpleNamespace(
                primary_condition=SimpleNamespace(),
                iso_class="S",
                n_propellers=1,
            )
            self.cad_files = GuardedDict()
            self._cfd_ow = None

        @property
        def cfd_openwater(self):
            return self._cfd_ow

        @cfd_openwater.setter
        def cfd_openwater(self, val) -> None:
            assert tlock.depth > 0, "cfd_openwater mutated outside self._lock"
            self._cfd_ow = val

    fake_res = GuardedBladeResult()
    sess.blade_result = fake_res
    monkeypatch.setattr(
        cfd_openwater,
        "run_openwater_rans_signoff",
        lambda *a, **kw: {"converged": True, "KT_rans": 0.215},
    )
    monkeypatch.setattr(dossier, "generate_dossier", lambda *a, **kw: {"dossier_html": "ok.html"})

    rep_out = sess._execute_blade_rans_signoff_blocking(fake_res, tmp_path / "rans_out", auto_inject=False)
    assert rep_out["KT_rans"] == pytest.approx(0.215)
    assert fake_res.cfd_openwater == rep_out
    assert fake_res.cad_files["dossier_html"] == "ok.html"
    assert sess.blade_rans_report == rep_out


def test_rundb_load_cfg_run11_loaded_run_meta_and_post_pictures_reroot():
    """Showcase 3 Run #11 loads into wigley_demo with clear loaded_run_meta provenance and rerooted images."""
    sess = StudioSession(ROOT)
    dbp = sess.db_path()
    if not dbp.is_file():
        pytest.skip("runs/index.sqlite not present")
    from hullres import rundb

    rows = rundb.list_runs(dbp)
    rec11 = next((r for r in rows if int(r["id"]) == 11), None)
    if not rec11:
        pytest.skip("Run #11 not present in runs/index.sqlite")

    snap = sess.studies_action({"action": "rundb_load_cfg", "id": 11})
    assert snap["project"]["name"] == "wigley_demo"
    meta = snap.get("loaded_run_meta")
    assert meta is not None
    assert meta["run_id"] == 11
    assert meta["R_T_N"] == pytest.approx(5.3914, abs=1e-2)
    assert meta["work_dir_R_T_N"] == pytest.approx(5.4228, abs=1e-2)
    assert "5.3914" in meta["note"]
    pics = (snap.get("cfd_extras") or {}).get("post_pictures") or []
    assert pics, "Expected post_pictures from runs/wigley_demo"
    for pic in pics:
        assert "hull_resistance_pyfluent" not in pic["path"]
        assert Path(pic["path"]).is_file(), f"Missing rerooted post picture: {pic['path']}"
    u_rep = (snap.get("reports_hub") or {}).get("unified") or {}
    assert u_rep.get("html") and Path(u_rep["html"]).is_file()
    assert u_rep.get("pdf") and Path(u_rep["pdf"]).is_file()


