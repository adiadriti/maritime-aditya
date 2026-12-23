"""Comprehensive API, Session State Consistency, F1 Help Catalog, and Unified Dossier Audit Suite."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import shutil
import time
from typing import Any, List

from fastapi.testclient import TestClient
import numpy as np
import pytest

from hullres import report_html, report_pdf, report_pptx
from hullres_api import binary_mesh, commercial_benchmarks, help_catalog, project_archive, unified_report
from hullres_api.server import create_app
from hullres_api.session import ROOT, StudioSession

OWNED_FILES: List[str] = [
    "hullres_api/server.py",
    "hullres_api/session.py",
    "hullres_api/help_catalog.py",
    "hullres_api/unified_report.py",
    "hullres_api/commercial_benchmarks.py",
    "hullres_api/blade_bridge.py",
    "hullres_api/binary_mesh.py",
    "hullres_api/project_archive.py",
    "hullres/report_three_layer.py",
    "hullres/report_html.py",
    "hullres/report_pdf.py",
    "hullres/report_pptx.py",
    "hullres/study_report.py",
    "hullres/validation_suite.py",
]

CURRENCY_RE = re.compile(
    r"\b(?:ROI|payback|OPEX|CAPEX|NPV|IRR|\x63\x61\x65\x73\x65\x73|\x66\x72\x69\x65\x6e\x64\x73\x68\x69\x70\s+Systems|Maxsurf|NAPA|Orca3D|Autoship)\b|[\$€£¥₹]",
    re.IGNORECASE,
)


def _parse_strict_json(raw_text: str) -> Any:
    def _reject_nonfinite(tok: str) -> None:
        raise AssertionError(f"Non-finite JSON token emitted: {tok!r}")

    return json.loads(raw_text, parse_constant=_reject_nonfinite)


def _assert_no_nan_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_nan_inf(item, f"{path}[{idx}]")


@pytest.fixture(scope="module")
def studio_client():
    sess = StudioSession(ROOT)
    app = create_app(sess)
    with TestClient(app) as client:
        yield sess, client


def test_favicon_and_strict_nan_inf_json_and_ws_safety(studio_client: tuple[StudioSession, TestClient]) -> None:
    sess, client = studio_client

    fav = client.get("/favicon.ico")
    assert fav.status_code == 200
    assert "svg" in fav.headers.get("content-type", "")
    assert "<svg" in fav.text

    # Inject NaN / Inf into live telemetry and verify SafeJSONResponse + WebSocket scrub them cleanly
    with sess._lock:
        sess._live_telemetry["available"] = True
        sess._live_telemetry["iterations"] = [1, 2, 3]
        sess._live_telemetry["forces"]["R_T_N"] = [4.5, float("nan"), float("inf")]
        sess._live_telemetry["latest"]["R_T_N"] = float("-inf")
    try:
        r_tel = client.get("/api/cfd/live_telemetry")
        assert r_tel.status_code == 200
        parsed_tel = _parse_strict_json(r_tel.text)
        assert parsed_tel["forces"]["R_T_N"] == [4.5, None, None]
        assert parsed_tel["latest"]["R_T_N"] is None

        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        _parse_strict_json(r_state.text)

        with client.websocket_connect("/ws/events") as ws:
            hello = _parse_strict_json(ws.receive_text())
            assert hello["type"] == "connected"
            sess.broadcast({"type": "telemetry", "bad_nan": float("nan"), "bad_inf": float("inf"), "ok_val": 12.5})
            ev = _parse_strict_json(ws.receive_text())
            assert ev["type"] == "telemetry"
            assert ev["bad_nan"] is None
            assert ev["bad_inf"] is None
            assert ev["ok_val"] == 12.5
    finally:
        with sess._lock:
            sess._live_telemetry = sess._empty_live_telemetry()

    # Verify HRBS binary bundle scrubs non-finite floats in both header JSON and float32 buffers
    raw_hrbs = binary_mesh.pack_binary_bundle(
        {"metric_nan": float("nan"), "metric_inf": float("inf"), "ok": 3.14},
        {"positions": np.array([[0.0, float("nan"), 1.0], [float("inf"), -2.0, float("-inf")]], dtype=np.float32)},
    )
    meta_out, bufs_out = binary_mesh.unpack_binary_bundle(raw_hrbs)
    assert meta_out["metric_nan"] is None
    assert meta_out["metric_inf"] is None
    assert np.all(np.isfinite(bufs_out["positions"]))


def test_api_bounds_validation_and_thread_safety(studio_client: tuple[StudioSession, TestClient]) -> None:
    _sess, client = studio_client

    assert client.post("/api/scale/regime", json={"mode": "invalid_mode"}).status_code == 400
    assert client.post("/api/scale/regime", json={"mode": "model", "design_scale_ratio": 0.2}).status_code == 400
    assert client.post("/api/commercial/update", json={"sfoc_g_kwh": -10.0}).status_code == 400
    assert client.post("/api/hydro/update", json={"draft": -0.5}).status_code == 400
    assert client.post("/api/hydro/update", json={"trim_deg": 65.0}).status_code == 400
    assert client.post("/api/domain/update", json={"mesh": {"size_factor": 0.01}}).status_code == 400
    assert client.post("/api/cfd/config", json={"speed": {"value": -2.0, "unit": "m/s"}}).status_code == 400
    assert client.post("/api/cfd/run", json={"iterations": 0}).status_code == 400
    assert client.post("/api/fossen/crash_stop", json={"astern_rpm_ratio": -0.5}).status_code == 400
    assert client.post("/api/fossen/seakeeping", json={"Hs_m": -1.0}).status_code == 400
    assert client.post("/api/hull/face_group", json={"face_index": 999999, "group": "ship"}).status_code == 400
    assert client.post("/api/project/template", json={"id": "nonexistent_template_xyz"}).status_code == 404

    # Concurrent read/write stress check to verify RLock safety
    def _worker(idx: int) -> int:
        if idx % 3 == 0:
            resp = client.post("/api/hydro/update", json={"draft": 0.185 + 0.002 * (idx % 4)})
        elif idx % 3 == 1:
            resp = client.get("/api/mesh/hull")
        else:
            resp = client.get("/api/state")
        return resp.status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        codes = list(pool.map(_worker, range(18)))
    assert all(c == 200 for c in codes)


def test_snapshot_and_premesh_latency_and_queue_isolation(tmp_path: Path) -> None:
    sess = StudioSession(ROOT)
    sess.snapshot()  # warm caches once

    t0 = time.perf_counter()
    for _ in range(5):
        snap = sess.snapshot()
    warm_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    assert warm_ms < 85.0, f"Expected fast cached snapshot(), got {warm_ms:.2f} ms"
    assert snap["mesh_details"]["cell_budget"]["available"] is True
    assert snap["mesh_details"]["cell_budget"]["total"] > 10000

    # Warm pre-mesh preview once, then verify fast in-memory sizing
    sess.binary_fluent_mesh_preview(["hull", "centre", "water"], source_mode="pre_mesh")
    t1 = time.perf_counter()
    raw_pm = sess.binary_fluent_mesh_preview(["hull", "centre", "water"], source_mode="pre_mesh")
    pm_ms = (time.perf_counter() - t1) * 1000.0
    meta_pm, _ = binary_mesh.unpack_binary_bundle(raw_pm)
    assert meta_pm["available"] is True
    assert meta_pm["cell_count"] > 10000
    assert pm_ms < 250.0, f"Expected fast Pre-Mesh preview, got {pm_ms:.2f} ms"

    # Verify external work_dir isolates queue.json away from repo runs/queue.json
    ext_wd = tmp_path / "isolated_ws" / "run_a"
    sess.update_cfd_config({"work_dir": str(ext_wd)})
    qf = sess.queue_file_path()
    assert qf.parent == ext_wd.resolve().parent
    assert qf != (ROOT / "runs" / "queue.json").resolve()


def test_scale_regime_roundtrip_and_cache_invalidation(tmp_path: Path) -> None:
    sess = StudioSession(ROOT)
    app = create_app(sess)
    client = TestClient(app)

    # Start from clean demo project
    st0 = client.post("/api/project/demo").json()
    l_mod_0 = st0["hydro"]["summary"]["LWL [m]"]
    fn_0 = st0["hydro"]["froude"]
    t_0 = st0["hydro"]["draft"]
    assert 2.5 < l_mod_0 < 4.0

    # Enable custom regular tow-tank wave before switching scale regime
    st_w = client.post(
        "/api/cfd/config",
        json={"waves": {"enabled": True, "preset_id": "custom", "wave_height_m": 0.06, "wave_period_s": 1.25, "at_scale": "model"}},
    ).json()
    h_over_l_0 = st_w["waves_preview"]["wave_height_m"] / l_mod_0

    # Switch 1:25 Model -> 1:1 Full-Scale Ship
    st_full = client.post("/api/scale/regime", json={"mode": "full_scale", "design_scale_ratio": 25.0}).json()
    assert st_full["commercial"]["scale_regime"]["mode"] == "full_scale"
    l_full = st_full["hydro"]["summary"]["LWL [m]"]
    assert abs(l_full - 25.0 * l_mod_0) / (25.0 * l_mod_0) < 0.02
    assert abs(st_full["hydro"]["froude"] - fn_0) < 0.005
    assert abs(st_full["hydro"]["draft"] - 25.0 * t_0) / (25.0 * t_0) < 0.02
    assert st_full["hydro"]["rho"] > 1020.0  # seawater
    assert abs(st_full["waves_preview"]["wave_height_m"] / l_full - h_over_l_0) < 0.002

    # Save & reload .amsproj at 1:1 in an external temp folder, then switch back to 1:25 Model-Scale!
    arc_path = tmp_path / "roundtrip_fullscale.amsproj"
    project_archive.save_project_bundle(sess, arc_path, include_results=False)
    project_archive.load_project_bundle(sess, arc_path, include_results=False, extract_dir=tmp_path / "extracted_proj")

    st_back = client.post("/api/scale/regime", json={"mode": "model", "design_scale_ratio": 25.0}).json()
    assert st_back["commercial"]["scale_regime"]["mode"] == "model"
    assert abs(st_back["hydro"]["summary"]["LWL [m]"] - l_mod_0) / l_mod_0 < 0.02
    assert abs(st_back["hydro"]["froude"] - fn_0) < 0.005
    assert st_back["hydro"]["rho"] < 1005.0  # fresh water

    # Verify draft + speed + seakeeping + crash-stop + autopilot updates NEVER serve stale caches
    disp_before = st_back["commercial"]["scale_regime"]["model"]["disp_kg"]
    t_req_before = st_back["blade"]["inputs"]["thrust_req_kN"]
    m_rb_before = st_back["fossen"]["matrices_6dof"]["M_RB"][0][0]

    st_deeper = client.post("/api/hydro/update", json={"draft": round(t_0 * 1.25, 4)}).json()
    assert st_deeper["commercial"]["scale_regime"]["model"]["disp_kg"] > disp_before * 1.15
    assert st_deeper["fossen"]["matrices_6dof"]["M_RB"][0][0] > m_rb_before * 1.15
    assert st_deeper["blade"]["inputs"]["thrust_req_kN"] != t_req_before

    t_req_deeper = st_deeper["blade"]["inputs"]["thrust_req_kN"]
    st_faster = client.post("/api/cfd/config", json={"speed": {"value": 1.85, "unit": "m/s"}}).json()
    assert st_faster["blade"]["inputs"]["thrust_req_kN"] > t_req_deeper * 1.2
    assert st_faster["hydro"]["holtrop_curve"][0]["V_ms"] > 0.0

    # Verify Crash-Stop, Autopilot, and 360 Seakeeping endpoints invalidate Fossen cache cleanly
    tr_2s = client.post("/api/fossen/crash_stop", json={"machinery_mode": "diesel_2stroke", "astern_rpm_ratio": 0.70}).json()[
        "fossen"
    ]["imo_maneuvers"]["crash_stop"]["track_reach_over_L"]
    tr_cpp = client.post("/api/fossen/crash_stop", json={"machinery_mode": "cpp_pitch_slew", "astern_rpm_ratio": 0.85}).json()[
        "fossen"
    ]["imo_maneuvers"]["crash_stop"]["track_reach_over_L"]
    assert tr_cpp != tr_2s

    sk_mild = client.post(
        "/api/fossen/seakeeping",
        json={"criteria_id": "nordforsk_merchant", "Hs_m": 1.0, "Tp_s": 7.5, "active_heading_deg": 120.0},
    ).json()["fossen"]["seakeeping"]["design_point"]
    sk_rough = client.post(
        "/api/fossen/seakeeping",
        json={"criteria_id": "nato_stanag_4154", "Hs_m": 4.5, "Tp_s": 10.5, "active_heading_deg": 120.0},
    ).json()["fossen"]["seakeeping"]["design_point"]
    assert sk_rough["roll_rms_deg"] > sk_mild["roll_rms_deg"]
    assert sk_rough["pitch_rms_deg"] > sk_mild["pitch_rms_deg"]

    ap_mob = client.post("/api/fossen/autopilot", json={"mission_id": "williamson_mob", "current_speed_kn": 1.2}).json()[
        "fossen"
    ]["autopilot"]
    assert ap_mob["mission_id"] == "williamson_mob"

    # Verify vessel archetype aliases (e.g., general_cargo in Showcase 4)
    assert commercial_benchmarks.classify_vessel_archetype(0.65, 0.21, 88.0, "general_cargo")["id"] == "container_cargo"
    assert commercial_benchmarks.classify_vessel_archetype(0.50, 0.32, 45.0, "naval")["id"] == "fast_patrol_ferry"
    assert commercial_benchmarks.classify_vessel_archetype(0.62, 0.18, 38.0, "osv")["id"] == "offshore_workboat"


def test_f1_help_catalog_100pct_ui_coverage_and_authoritative_standards(studio_client: tuple[StudioSession, TestClient]) -> None:
    _sess, client = studio_client
    resp = client.get("/api/help")
    assert resp.status_code == 200
    cat = _parse_strict_json(resp.text)

    topics = cat["topics"]
    tids = {t["id"] for t in topics}
    card_map = {k.upper(): v for k, v in cat["card_topics"].items()}
    assert len(topics) >= 59
    assert len(cat["live_requirements"]) >= 5

    # Every related link and card_topics target must exist
    for k_c, tid_c in cat["card_topics"].items():
        assert tid_c in tids, f"Broken card_topics mapping {k_c!r} -> {tid_c!r}"
    for t in topics:
        assert t["what"].strip() and t["why"].strip() and t["cards"]
        for rel in t["related"]:
            assert rel in tids, f"Broken related topic {rel!r} in {t['id']!r}"

    # Verify 100% of UI explicit help IDs and <Card title=...> headers in hullres_desktop/src resolve
    ui_src = ROOT / "hullres_desktop" / "src"
    if ui_src.is_dir():
        for fp in sorted(ui_src.rglob("*.ts*")):
            txt = fp.read_text(encoding="utf-8", errors="replace")
            for m in re.finditer(
                r'(?:helpTopicId|topicId|data-help-id|syncHelpEvent|syncHelpPanel|onFocusHelp)\s*[=:(]\s*["\']([a-zA-Z0-9_]+)["\']',
                txt,
            ):
                hid = m.group(1)
                assert hid in tids, f"Missing UI help ID {hid!r} referenced in {fp.name}"
            for m in re.finditer(r"<(?:Card|Expander|SectionCard)\b([^>]{1,400})>", txt):
                attrs = m.group(1)
                tm = re.search(r'\btitle=(?:["\']([^"\']+)["\']|\{["\']([^"\']+)["\']\})', attrs)
                hm = re.search(r'\bhelpTopicId=(?:["\']([^"\']+)["\']|\{["\']([^"\']+)["\']\})', attrs)
                if not hm and tm:
                    title_s = (tm.group(1) or tm.group(2)).strip()
                    u = title_s.upper()
                    assert any(k in u or u in k for k in card_map), f"Unmapped UI Card title {title_s!r} in {fp.name}"

    full_blob = json.dumps(topics, ensure_ascii=False)
    for required_ref in (
        "ITTC-1978/2021",
        "IMO MSC.137(76)",
        "NATO STANAG 4154",
        "NORDFORSK",
        "Fossen 2011",
        "Salvesen–Tuck–Faltinsen",
        "ISO 484",
        "ISO 20283-5",
        "DNV SILENT-E",
    ):
        assert required_ref in full_blob, f"Missing authoritative standard citation {required_ref!r} in help_catalog.py"


def test_unified_master_dossier_discipline_reports_and_pure_engineering_compliance(tmp_path: Path) -> None:
    # 1. Load Flagship Showcase into an isolated temp workspace so we never mutate repo runs/wigley_demo
    sess = StudioSession(ROOT)
    demo_yaml = ROOT / "demos" / "01_flagship_selfprop_esd_ow_mrf.yaml"
    if demo_yaml.is_file():
        project_archive.load_project_bundle(sess, demo_yaml, include_results=True, extract_dir=tmp_path / "flagship_ws")

    # Redirect work_dir to a writable copy of key artifacts so unified_report writes cleanly inside tmp_path
    src_wd = sess.work_dir()
    dst_wd = tmp_path / "work_report_audit"
    for sub in ("post", "hydro", "blade_design"):
        if (src_wd / sub).is_dir():
            shutil.copytree(src_wd / sub, dst_wd / sub, ignore=shutil.ignore_patterns("*.h5", "*.cas*", "*.dat*"))
    sess.update_cfd_config({"work_dir": str(dst_wd)})
    sess._restore_blade_from_workdir_unlocked()

    res_u = unified_report.build_unified_report(sess, ensure_subreports=False)
    u_html_p = Path(res_u["html"])
    u_pdf_p = Path(res_u["pdf"])
    portal_p = Path(res_u["exported_dir"]) / "00_Reports_Portal_Index.html"
    assert u_html_p.is_file() and u_html_p.stat().st_size > 8_000
    assert u_pdf_p.is_file() and u_pdf_p.stat().st_size > 3_000
    assert portal_p.is_file()

    u_txt = u_html_p.read_text(encoding="utf-8")
    assert u_txt.count("<svg") >= 4, "Expected inline vector SVG engineering charts in Unified Master HTML"
    assert "360° STF Limiting Wave Height Polar" in u_txt
    assert "IMO MSC.137(76)" in u_txt
    assert "Large-Angle Righting-Arm Curve" in u_txt

    # Ensure zero leaked None / NaN / Inf strings in visible HTML text cells
    visible_text = re.sub(r"<style[\s\S]*?</style>|<script[\s\S]*?</script>", " ", u_txt)
    visible_text = re.sub(r"<[^>]+>", " ", visible_text)
    assert not re.search(r"\b(?:NaN|Infinity|-Infinity|None)\b", visible_text), "Found raw None/NaN/Infinity in Unified HTML!"

    # 2. Verify report_html, report_pdf, and report_pptx handle NaN/Inf/None edge cases cleanly
    assert report_pptx._fmt(float("nan")) == "—"
    assert report_pptx._fmt(float("inf")) == "—"
    assert report_pptx._fmt(-float("inf")) == "—"
    assert report_pdf._fmt(float("nan")) == "—"
    assert report_pdf._fmt(float("inf")) == "—"

    if (dst_wd / "post" / "resistance_results.json").is_file():
        # Inject edge-case NaN/None into holtrop_mennen & attitude_estimate and verify HTML/PDF/PPTX build cleanly
        res_p = dst_wd / "post" / "resistance_results.json"
        raw_r = json.loads(res_p.read_text(encoding="utf-8"))
        raw_r["holtrop_mennen"] = {"C_T": 0.0}
        if isinstance(raw_r.get("attitude_estimate"), dict):
            raw_r["attitude_estimate"]["sinkage_lcf_m"] = None
        res_p.write_text(json.dumps(raw_r), encoding="utf-8")

        cfg = sess.prj.to_cfg()
        out_pdf = dst_wd / "report" / "edge_test.pdf"
        out_html = dst_wd / "report" / "edge_test.html"
        out_pptx = dst_wd / "report" / "edge_test.pptx"
        report_pdf.ReportBuilder(cfg, dst_wd, out_pdf).build()
        report_html.build_html_report(cfg, dst_wd, out_html, plotlyjs="cdn")
        report_pptx.build_deck(cfg, dst_wd, out=out_pptx)

        assert out_pdf.is_file() and out_pdf.stat().st_size > 2_000
        assert out_pptx.is_file() and out_pptx.stat().st_size > 5_000
        h_edge_txt = out_html.read_text(encoding="utf-8")
        vis_edge = re.sub(r"<style[\s\S]*?</style>|<script[\s\S]*?</script>", " ", h_edge_txt)
        vis_edge = re.sub(r"<[^>]+>", " ", vis_edge)
        assert "+nan %" not in vis_edge.lower()
        assert "nan mm" not in vis_edge.lower()

    # 3. Verify 100% pure physics & naval engineering compliance across all 11 owned source files
    forbidden_terms = re.compile(
        r"\b(?:ROI|payback|OPEX|CAPEX|NPV|IRR|\x63\x61\x65\x73\x65\x73|\x66\x72\x69\x65\x6e\x64\x73\x68\x69\x70\s+Systems|Maxsurf|NAPA|Orca3D|Autoship)\b|[€£¥₹]",
        re.IGNORECASE,
    )
    for rel_f in OWNED_FILES:
        src_txt = (ROOT / rel_f).read_text(encoding="utf-8")
        m_bad = forbidden_terms.search(src_txt)
        assert m_bad is None, f"Compliance violation in {rel_f}: matched {m_bad.group(0)!r}"


def test_customer_visible_buzzword_scrub_help_state_and_reports(tmp_path: Path) -> None:
    """Verify zero tech-stack, scene-format, or latency-hype buzzwords leak into F1 Help, API UI rows, or HTML reports."""
    buzzword_rx = re.compile(
        r"60\s*fps|\bfps\b|openusd|\.usda|\.usdc|nvidia\s*usd|usd-brep|usd\s+brep|omnisolid|omniverse|smlib|"
        r"webgl|three\.js|hrbs|\bpbr\b|sqlite|websocket|fastapi|tauri|fidget|numba|pymoo|f-spline|splipy|"
        r"zero-lag|<\s*\d+(?:\.\d+)?\s*ms|zero\s+transient|100%\s+steady-state",
        re.IGNORECASE,
    )

    def _collect_hits(obj: Any, path: str = "root", skip_keys: tuple[str, ...] = ()) -> List[str]:
        hits: List[str] = []
        if isinstance(obj, str):
            m = buzzword_rx.search(obj)
            if m:
                hits.append(f"{path}: {m.group(0)!r} in {obj[:110]!r}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if str(k) in skip_keys:
                    continue
                mk = buzzword_rx.search(str(k))
                if mk:
                    hits.append(f"{path}<key:{k}>: {mk.group(0)!r}")
                hits.extend(_collect_hits(v, f"{path}.{k}", skip_keys))
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                hits.extend(_collect_hits(item, f"{path}[{idx}]", skip_keys))
        return hits

    sess = StudioSession(ROOT)
    sess.prj.cfg.setdefault("output", {})["work_dir"] = str(tmp_path / "work")
    app = create_app(sess)

    with TestClient(app) as client:
        # 1. F1 Help Catalog & Live Workstation Requirements
        r_help = client.get("/api/help")
        assert r_help.status_code == 200
        h_json = r_help.json()
        topic_ids = {t["id"] for t in h_json["topics"]}
        assert {"s3_analytics_cad_openusd", "th_fem_fsi_openusd", "s4_analytics_rundb"}.issubset(topic_ids)

        help_hits: List[str] = []
        help_hits.extend(_collect_hits(h_json["groups"], "help.groups"))
        help_hits.extend(_collect_hits(h_json["studio_groups"], "help.studio_groups"))
        help_hits.extend(_collect_hits(list(h_json["card_topics"].keys()), "help.card_topics.keys"))
        help_hits.extend(_collect_hits(h_json["live_requirements"], "help.live_requirements"))
        for t in h_json["topics"]:
            help_hits.extend(_collect_hits(t, f"help.topics[{t['id']}]", skip_keys=("id", "related")))
        assert not help_hits, f"Customer-visible F1 Help buzzword hits: {help_hits[:10]}"

        # 2. Live State (KPI rows, scorecards, warnings, logs, benchmarks, Fossen, Hydro) + /api/blade/openusd_stern route
        client.post("/api/project/demo")
        dst_wd = tmp_path / "work"
        src_prop = ROOT / "runs" / "commercial_retrofit_demo" / "blade_design"
        if src_prop.is_dir():
            shutil.copytree(src_prop, dst_wd / "blade_design", ignore=shutil.ignore_patterns("*.h5", "*.cas*", "*.dat*", "*.step", "*.igs", "*.usdc", "*.usda"))
        sess.update_cfd_config({"work_dir": str(dst_wd)})
        with sess._lock:
            sess._restore_blade_from_workdir_unlocked()
        if sess.blade_result is None:
            sess.start_blade_synthesis(
                {"kind": "fpp", "Z": 4, "D_m": 0.12, "opt_mode": "direct", "ship_speed_ms": 1.5, "thrust_req_kN": 0.05},
                sync=True,
            )
        r_usd = client.post("/api/blade/openusd_stern", json={"helm_deg": 5.0, "include_hull": False})
        assert r_usd.status_code == 200 and r_usd.json().get("ok") is True

        st = client.get("/api/state").json()
        assert st["blade"]["openusd_stern"] is not None  # internal contract preserved
        state_hits: List[str] = []
        for k_sec in ("kpi_rows", "scorecards", "warnings"):
            state_hits.extend(_collect_hits(st["blade"][k_sec], f"state.blade.{k_sec}"))
        state_hits.extend(_collect_hits(st["jobs"]["logs"], "state.jobs.logs"))
        for k_top in ("commercial", "fossen", "hydro", "mesh_details", "reports_hub", "provenance", "appendages", "spiral"):
            if st.get(k_top) is not None:
                state_hits.extend(_collect_hits(st[k_top], f"state.{k_top}"))
        assert not state_hits, f"Customer-visible /api/state buzzword hits: {state_hits[:10]}"

        # 3. Unified Master Engineering Dossier & Portal Index HTML
        res_uni = unified_report.build_unified_report(sess, ensure_subreports=False)
        for label, fp in (
            ("unified_html", Path(res_uni["html"])),
            ("portal_index", Path(res_uni["exported_dir"]) / "00_Reports_Portal_Index.html"),
        ):
            html_body = fp.read_text(encoding="utf-8")
            vis = re.sub(r"<style[\s\S]*?</style>|<script[\s\S]*?</script>", " ", html_body)
            vis = re.sub(r"<[^>]+>", " ", vis)
            m_vis = buzzword_rx.search(vis)
            assert m_vis is None, f"Customer-visible buzzword in {label}: {m_vis.group(0)!r}"


def test_cpp_workflow_fossen_coupling_and_dtmb5415_showcase(tmp_path: Path) -> None:
    """Verify 1-Click DTMB 5415 Naval Combatant CPP Showcase, cpp_workflow charts/scorecards, Fossen CPP coupling & Unified Dossier."""
    demo_yaml = ROOT / "demos" / "00_naval_dtmb5415_combatant_cpp.yaml"
    assert demo_yaml.is_file(), "Missing demos/00_naval_dtmb5415_combatant_cpp.yaml"

    sess = StudioSession(ROOT)
    app = create_app(sess)
    with TestClient(app) as client:
        # 1. Verify benchmark discovery lists DTMB 5415 Naval Showcase first
        bms = client.get("/api/project/benchmarks").json()
        items = bms.get("items") or []
        assert len(items) >= 4
        assert "00_naval" in items[0]["id"]
        assert items[0]["name"] == "★ Naval Showcase · DTMB 5415 Surface Combatant (142 m · Twin Z=5 Stealth CPP)"

        # 2. Load via 1-click benchmark id ("naval_dtmb5415")
        r_load = client.post("/api/project/load_benchmark", json={"id": "naval_dtmb5415", "include_results": True})
        assert r_load.status_code == 200
        st = _parse_strict_json(r_load.text)
        _assert_no_nan_inf(st)

        # 3. Verify 1:1 142 m DTMB 5415 hydrostatics, pinned Legacy 4-Blade baseline & Twin Z=5 CPP
        lwl = float(st["hydro"]["summary"]["LWL [m]"])
        bwl = float(st["hydro"]["summary"]["BWL [m]"])
        assert 140.0 <= lwl <= 144.0, f"Expected ~142 m LWL, got {lwl}"
        assert 18.5 <= bwl <= 19.6, f"Expected ~19.06 m BWL, got {bwl}"
        assert abs(float(st["hydro"]["draft"]) - 6.15) < 0.02
        assert st["commercial"]["scale_regime"]["mode"] == "full_scale"
        assert st["commercial"]["hull_qualification"]["vessel_class_id"] == "naval_combatant"
        pb_dt = st["commercial"]["propeller_benchmark"]
        assert pb_dt["has_client_comparison"] is True
        assert float(pb_dt["efficiency_gain_rel_pct"]) >= 10.0
        assert float(pb_dt["power_saved_kw"]) >= 800.0
        assert float(pb_dt["pulse_reduction_pct"]) >= 80.0
        assert st["appendages"]["enabled"] is True
        assert st["spiral"]["available"] is True and st["spiral"]["converged"] is True
        assert st["spiral"]["mode"] == "fluent_cfd"
        assert abs(float(st["spiral"]["rpm_pass2"]) - 108.38) < 0.05
        assert abs(float(st["spiral"]["eta_D"]) - 0.6387) < 0.002
        assert abs(float(st["spiral"]["P_D_trial_kW"]) - 8394.87) < 1.0
        assert abs(float(st["blade"]["inputs"]["D_m"]) - 5.14) < 0.01
        assert abs(float(st["blade"]["inputs"]["shaft_rpm"]) - 108.38) < 0.05
        assert abs(float(st["blade"]["inputs"]["thrust_req_kN"]) - 267.93) < 0.2
        env_st = st["blade"].get("realistic_envelope") or {}
        assert env_st.get("available") is True
        assert env_st.get("archetype_id") == "naval_combatant"
        assert abs(float(env_st.get("D_m") or 0.0) - 5.14) < 0.01
        assert 0.82 <= float(env_st.get("d_over_t") or 0.0) <= 0.85
        assert float(env_st.get("v_mcr_kn") or 0.0) >= 29.0
        assert float(env_st.get("p_mcr_per_shaft_mw") or 0.0) >= 28.0
        assert float(env_st.get("dp_1bpf_kpa") or 99.0) <= 1.80
        assert float(env_st.get("urn_margin_db") or -99.0) >= 0.0
        assert 19.5 <= float(env_st.get("cis_tip_vortex_kn") or 0.0) <= 35.0
        assert st["provenance"]["any_stale"] is False
        assert not list((ROOT / "runs" / "naval_dtmb5415_demo" / "exported_reports").glob("03_*Study*"))

        # Verify 3D binary meshes: hull, CPP pitch-articulated rotor, and 4-blade legacy client baseline
        _, h_bufs = binary_mesh.unpack_binary_bundle(client.get("/api/mesh/hull").content)
        assert h_bufs["full_positions"].shape[0] > 10_000
        _, r0_bufs = binary_mesh.unpack_binary_bundle(client.get("/api/mesh/rotor?pitch_deg=0.0").content)
        _, rm_bufs = binary_mesh.unpack_binary_bundle(client.get("/api/mesh/rotor?pitch_deg=-18.0").content)
        _, cb_bufs = binary_mesh.unpack_binary_bundle(client.get("/api/mesh/rotor_baseline").content)
        assert r0_bufs["blades_positions"].shape == rm_bufs["blades_positions"].shape
        assert float(np.max(np.abs(r0_bufs["blades_positions"] - rm_bufs["blades_positions"]))) > 0.05
        assert cb_bufs["blades_positions"].shape[0] > 5_000
        assert cb_bufs["blades_positions"].shape[0] != r0_bufs["blades_positions"].shape[0]

        # 4. Verify Studio 3 CPP Workflow payload (6 scorecards, combinator, engine diagram, spindle torque & clearance)
        cpp_wf = st["blade"].get("cpp_workflow") or {}
        assert cpp_wf.get("available") is True
        assert cpp_wf.get("kind") == "cpp"
        assert cpp_wf.get("mission_profile") == "naval_combatant"
        assert len(cpp_wf.get("scorecards") or []) == 6
        assert len(cpp_wf.get("V_kn") or []) == 25
        assert len(cpp_wf.get("rpm_grid") or []) == 29
        assert len(cpp_wf.get("delta_phi_deg") or []) == 23
        assert len(cpp_wf.get("min_gap_mm") or []) == len(cpp_wf["delta_phi_deg"])
        assert len(cpp_wf.get("mode_schedule_rows") or []) == 4
        mode_labels = [m["label"] for m in cpp_wf["mode_points"]]
        assert any("Quiet Patrol" in lb for lb in mode_labels)
        assert any("Flank Sprint" in lb for lb in mode_labels)
        sb = cpp_wf.get("servo_bolt_sizing") or {}
        assert sb.get("collision_free") is True
        assert float(sb.get("cylinder_bore_mm") or 0.0) > 50.0
        assert float(sb.get("solas_15s_hpu_kW") or 0.0) > 0.5
        assert float(sb.get("bolt_safety_factor") or 0.0) >= 2.0
        urn_st = st["blade"].get("urn") or {}
        assert 120.0 <= float(urn_st.get("oaspl_dB") or 0.0) <= 195.0
        assert float(urn_st.get("margin_dB") or -99.0) >= 0.0
        assert float(urn_st.get("rnl_oaspl_dB") or 0.0) >= float(urn_st.get("sl_oaspl_dB") or 0.0) - 0.1
        assert st["blade"]["status_pill"] == "RANS SIGNED OFF"
        assert len(((st["blade"].get("open_water") or {}).get("rans_point") or {}).get("operating_points") or []) == 3
        assert st["cfd_results"]["available"] is True
        assert st["cfd_results"]["headline"]["self_propulsion"]["settled"] is True
        assert st["provenance"]["overall_tier"] == "T3_RANS_CERTIFIED"
        assert all(s["fidelity_tier"] == "T3_RANS_CERTIFIED" for s in st["provenance"]["stages"].values())

        # Verify live DTMB 5415 CFD & MRF binary 3D endpoints (cfd_post, bare/selfprop flowfield, saved & MRF .msh.h5)
        mp_post, bf_post = binary_mesh.unpack_binary_bundle(client.get("/api/mesh/cfd_post").content)
        assert mp_post.get("available") is True and bf_post["fs_positions"].shape[0] > 10_000
        for ff_mode in ("bare", "selfprop"):
            mp_ff, bf_ff = binary_mesh.unpack_binary_bundle(client.get(f"/api/mesh/cfd_flowfield?mode={ff_mode}").content)
            assert mp_ff.get("available") is True and bf_ff["sl_positions"].shape[0] > 5_000
        mp_saved, bf_saved = binary_mesh.unpack_binary_bundle(
            client.get("/api/mesh/fluent_preview?source_mode=saved&groups=hull,centre,water").content
        )
        assert mp_saved.get("available") is True and int(mp_saved.get("cell_count") or 0) > 500_000
        assert bf_saved["hull_positions"].shape[0] > 10_000
        mp_mrf, bf_mrf = binary_mesh.unpack_binary_bundle(
            client.get("/api/mesh/fluent_preview?source_mode=openwater_mrf&groups=hull,centre,water").content
        )
        assert mp_mrf.get("available") is True and int(mp_mrf.get("cell_count") or 0) > 200_000
        assert bf_mrf["hull_positions"].shape[0] > 10_000

        # 5. Verify Studio 2 propeller_summary CPP linkage + Fossen STANAG 4154 & CPP Crash-Stop
        ps = (st["cfd_extras"] or {}).get("propeller_summary") or {}
        assert ps.get("cpp_linked") is True
        assert "CPP" in str(ps.get("cpp_label") or "")

        fos = st.get("fossen") or {}
        assert fos.get("available") is True
        assert "stanag" in str((fos.get("seakeeping") or {}).get("criteria_id") or "").lower()
        cs = (fos.get("imo_maneuvers") or {}).get("crash_stop") or {}
        assert cs.get("machinery_mode") == "cpp_slew"
        assert len(cs.get("cpp_pitch_deg") or []) >= 10
        assert len(((fos.get("autopilot") or {}).get("cpp_pitch_deg")) or []) >= 10

        # Toggle Operating Law & Mission Profile live and confirm instant cache invalidation
        r_pto = client.post(
            "/api/blade/populate",
            json={"cpp_control_mode": "pto_constant_rpm", "cpp_mission_profile": "offshore_tug", "_live_preview_only": True},
        )
        assert r_pto.status_code == 200
        st_pto = r_pto.json()
        assert st_pto["blade"]["cpp_workflow"]["control_mode"] == "pto_constant_rpm"
        assert st_pto["blade"]["cpp_workflow"]["mission_profile"] == "offshore_tug"
        assert any("Heavy Tow" in m["label"] for m in st_pto["blade"]["cpp_workflow"]["mode_points"])
        assert "PTO" in str(st_pto["cfd_extras"]["propeller_summary"]["cpp_label"])

        # 6. Verify Unified Master Naval Dossier includes CPP Combinator & Hub-Servo section + vector SVGs + 0 buzzwords
        u_path = Path(st["reports_hub"]["unified"]["html"])
        u_pdf = Path(st["reports_hub"]["unified"]["pdf"])
        exp_html = ROOT / "runs" / "naval_dtmb5415_demo" / "exported_reports" / "00_Unified_Ship_Propulsor_Master_Report.html"
        assert u_path.is_file() and u_pdf.is_file() and exp_html.is_file()
        u_html = u_path.read_text(encoding="utf-8")
        assert "Controllable-Pitch Propeller (CPP) Combinator" in u_html
        assert "Flank Sprint" in u_html
        assert u_html.count("<svg") >= 6
        assert 'y="18" font-size="11.5"' in u_html and 'y="34" font-size="9.5"' in u_html
        assert 'y="18.5" font-size="9.5"' not in u_html, "SVG legend must not share title row y=18.5/19"

        # Verify serialize_blade_result handles live in-memory np.ndarray fields without truthiness ValueError
        from hullres_api import blade_bridge

        sess.update_cfd_config({"work_dir": str(tmp_path / "live_cpp_synth")})
        sess.start_blade_synthesis(
            {
                "kind": "cpp",
                "Z": 5,
                "D_m": 6.15,
                "opt_mode": "direct",
                "ship_speed_ms": 10.2889,
                "thrust_req_kN": 210.0,
                "cpp_mission_profile": "naval_combatant",
            },
            sync=True,
        )
        ser_live = blade_bridge.serialize_blade_result(sess.blade_result, inputs_hint=sess.blade_inputs)
        assert ser_live["has_result"] is True
        assert ser_live["cpp_workflow"]["available"] is True
        assert len(ser_live["stations"]) >= 5 and ser_live["stations"][0]["vm_MPa"] > 0.0
        vis_u = re.sub(r"<style[\s\S]*?</style>|<script[\s\S]*?</script>", " ", u_html)
        vis_u = re.sub(r"data:image/[^\"']+", "", vis_u)
        vis_u = re.sub(r"<[^>]+>", " ", vis_u)
        buzz_rx = re.compile(
            r"(?i)(?:60\s*fps|\bfps\b|openusd|\.usda|\.usdc|omniverse|smlib|omnisolid|webgl|three\.js|"
            r"hrbs|\bpbr\b|sqlite|websocket|fastapi|tauri|fidget|numba|pymoo|splipy|f-spline|zero-lag|<\s*\d+\s*ms)"
        )
        buzz_naval = buzz_rx.findall(vis_u)
        assert not buzz_naval, f"Prohibited buzzword in Naval Unified Dossier: {buzz_naval}"
        assert not CURRENCY_RE.findall(vis_u), "Currency/finance token in Naval Unified Dossier"
        assert not re.search(r"\b(?:NaN|Infinity|-Infinity|None)\b", vis_u), "Raw None/NaN/Infinity in Naval Unified Dossier"

        # Also scrub customer-visible DTMB 5415 CPP /api/state sections for buzzwords & currency
        naval_state_blob = json.dumps(
            {
                "cpp_workflow": st["blade"]["cpp_workflow"],
                "kpi_rows": st["blade"]["kpi_rows"],
                "scorecards": st["blade"]["scorecards"],
                "warnings": st["blade"]["warnings"],
                "propeller_summary": st["cfd_extras"]["propeller_summary"],
                "commercial": st["commercial"],
                "fossen_seakeeping": st["fossen"]["seakeeping"],
                "fossen_crash_stop_label": st["fossen"]["imo_maneuvers"]["crash_stop"]["machinery_label"],
            },
            ensure_ascii=False,
        )
        assert not buzz_rx.findall(naval_state_blob), f"Buzzword in Naval /api/state: {buzz_rx.findall(naval_state_blob)}"
        assert not CURRENCY_RE.findall(naval_state_blob), f"Currency/CAE term in Naval /api/state: {CURRENCY_RE.findall(naval_state_blob)}"


def test_ittc_6stage_causal_pipeline_provenance_spiral_appendages_and_shol(tmp_path: Path) -> None:
    """Verify Option-2/3 6-Stage Causal Provenance DAG, Appendages, Calm-Trial/Sea-Margin Split, 2-Pass Spiral, Wave-DFBI Guard & SHOL."""
    sess = StudioSession(ROOT)
    app = create_app(sess)
    with TestClient(app) as client:
        # 1. Check new 6-Stage Help Catalog topics & studio_overview_topic mappings
        h_cat = client.get("/api/help").json()
        t_ids = {t["id"] for t in h_cat["topics"]}
        assert {"s1_naval_appendages", "s3_realistic_system_envelope", "s4_coupled_selfprop_spiral", "s5_stanag_shol_twin_mmg"}.issubset(t_ids)
        assert {"hull", "cfd", "propulsor", "selfprop", "dynamics", "reports"}.issubset(set(h_cat["studio_overview_topic"].keys()))

        # 2. Load DTMB 5415 Showcase and isolate work_dir into tmp_path
        r_load = client.post("/api/project/load_benchmark", json={"id": "naval_dtmb5415", "include_results": True})
        assert r_load.status_code == 200
        st0 = _parse_strict_json(r_load.text)

        # Verify ZERO cross-project Wigley contamination in rundb or studies dossiers
        for rh in st0["studies"].get("run_history") or []:
            assert "wigley" not in str(rh.get("project") or "").lower(), f"Cross-project Wigley bleed in rundb: {rh}"
        for ds in (st0["reports_hub"]["studies"].get("all_dossiers") or []):
            assert "wigley" not in str(ds.get("name") or "").lower()

        src_wd = sess.work_dir()
        iso_wd = tmp_path / "dtmb5415_spiral_audit"
        for sub in ("post", "hydro", "blade_design", "blade_client_baseline"):
            if (src_wd / sub).is_dir():
                shutil.copytree(src_wd / sub, iso_wd / sub, ignore=shutil.ignore_patterns("*.h5", "*.cas*", "*.dat*"))
        sess.update_cfd_config({"work_dir": str(iso_wd)})
        with sess._lock:
            sess._restore_blade_from_workdir_unlocked()

        # 3. Stage 1 Naval Appendage Suite (ITTC 7.5-02-03-01.4)
        r_app = client.post(
            "/api/appendages",
            json={
                "enabled": True,
                "twin_v_struts": True,
                "shafts": True,
                "bilge_keels": True,
                "twin_rudders": True,
                "active_fin_stabilizer": True,
                "beta_scale_factor": 0.75,
            },
        )
        assert r_app.status_code == 200
        st_app = _parse_strict_json(r_app.text)
        app_sum = st_app["appendages"]
        assert app_sum["enabled"] is True
        assert float(app_sum["S_app_ship_m2"]) > 20.0
        assert float(app_sum["R_app_ship_kN"]) > 5.0
        assert float(app_sum["roll_damping_gain_pct"]) > 25.0
        assert len(app_sum["components"]) >= 4

        # 4. Verify Calm-Water Trial (conditions[0]) vs. Sea-Margin Service (conditions[1]) separation & Realistic Envelope selector
        r_env_ov = client.post("/api/blade/populate", json={"realistic_envelope_mode": "merchant_slow_full", "_live_preview_only": True})
        assert r_env_ov.status_code == 200
        assert r_env_ov.json()["blade"]["realistic_envelope"]["archetype_id"] == "merchant_slow_full"
        r_env_auto = client.post("/api/blade/populate", json={"realistic_envelope_mode": "auto", "_live_preview_only": True})
        assert r_env_auto.status_code == 200
        assert r_env_auto.json()["blade"]["realistic_envelope"]["archetype_id"] == "naval_combatant"

        spec_d = sess._build_blade_spec_dict(sess.blade_inputs)
        conds = spec_d["conditions"]
        assert len(conds) == 2
        assert conds[0]["name"] == "calm_trial" and abs(float(conds[0]["weight"]) - 0.70) < 1e-6
        assert conds[1]["name"] == "sea_margin_service" and abs(float(conds[1]["weight"]) - 0.30) < 1e-6
        assert float(conds[1]["thrust_req_N"]) > float(conds[0]["thrust_req_N"]) * 1.10
        sp_pillar = st_app["commercial"]["hull_qualification"]["pillars"]["service_powering"]
        assert float(sp_pillar["P_B_service_kW"]) > float(sp_pillar["P_D_calm_kW"])

        # 5. Execute 1-Click 2-Pass Ship-Propulsor Design Spiral & verify Provenance Staleness DAG
        r_sp = client.post("/api/spiral/run_two_pass", json={"mode": "surrogate_fast"})
        assert r_sp.status_code == 200
        st_sp = _parse_strict_json(r_sp.text)
        _assert_no_nan_inf(st_sp)
        assert st_sp["spiral"]["available"] is True
        assert st_sp["spiral"]["converged"] is True
        assert abs(float(st_sp["spiral"]["delta_t"])) <= 0.015
        prov_clean = st_sp["provenance"]
        assert prov_clean["available"] is True
        assert len(prov_clean["stages"]) == 6
        assert len(prov_clean["option3_provisions"]) >= 4
        assert prov_clean["any_stale"] is False

        # Mutate upstream draught -> downstream stages (propulsor, selfprop) MUST immediately flip to STALE!
        r_dirty = client.post("/api/hydro/update", json={"draft": 6.32})
        assert r_dirty.status_code == 200
        prov_dirty = r_dirty.json()["provenance"]
        assert prov_dirty["any_stale"] is True
        assert "propulsor" in prov_dirty["stale_stage_ids"]
        assert "selfprop" in prov_dirty["stale_stage_ids"]

        # Re-converge via 2-Pass Spiral -> staleness clears back to False!
        r_sp2 = client.post("/api/spiral/run_two_pass", json={"mode": "surrogate_fast"})
        assert r_sp2.status_code == 200
        assert r_sp2.json()["provenance"]["any_stale"] is False

        # 6. Stage 2 Mandatory Wave-DFBI Guard (incident waves auto-upgrade captive -> dfbi_2dof unless overridden)
        client.post("/api/cfd/config", json={"motion": "captive", "waves": {"enabled": False}})
        r_wg = client.post("/api/cfd/config", json={"waves": {"enabled": True, "preset_id": "ss4_moderate"}})
        assert r_wg.status_code == 200
        st_wg = r_wg.json()
        assert st_wg["cfd_extras"]["motion"] == "dfbi_2dof"

        # 7. Stage 5 Twin-Screw Differential RPM, STANAG 4154 & Flight-Deck Helicopter SHOL Polar
        r_sk = client.post(
            "/api/fossen/seakeeping",
            json={
                "criteria_id": "nato_stanag_4154",
                "Hs_m": 3.5,
                "Tp_s": 9.5,
                "polar_mode": "shol_flight_deck",
                "shol_enabled": True,
                "fin_stabilizer_enabled": True,
            },
        )
        assert r_sk.status_code == 200
        st_sk = _parse_strict_json(r_sk.text)
        shol = st_sk["fossen"]["seakeeping"]["shol_polar"]
        assert shol["available"] is True
        assert len(shol["headings_deg"]) >= 12
        assert 0.0 <= float(shol["operability_index_pct"]) <= 100.0

        r_asym = client.post("/api/fossen/evaluate", json={"twin_diff_rpm_pct": 25.0, "rudder_jam_deg": -10.0})
        assert r_asym.status_code == 200
        _assert_no_nan_inf(_parse_strict_json(r_asym.text))

        # 8. Build Unified Master Dossier with Provenance, Appendages, 2-Pass Spiral & SHOL Polar
        res_u = unified_report.build_unified_report(sess, ensure_subreports=False)
        u_txt = Path(res_u["html"]).read_text(encoding="utf-8")
        assert "6-Stage ITTC Causal Provenance" in u_txt
        assert "Realistic Vessel System Envelope" in u_txt
        assert "Closed-Loop 2-Pass Ship–Propulsor Design Spiral" in u_txt
        assert "Naval Appendage Drag" in u_txt
        assert "360° Flight-Deck Helicopter SHOL Polar" in u_txt
        vis_txt = re.sub(r"<style[\s\S]*?</style>|<script[\s\S]*?</script>", " ", u_txt)
        vis_txt = re.sub(r"data:image/[^\"']+", "", vis_txt)
        vis_txt = re.sub(r"<[^>]+>", " ", vis_txt)
        assert not CURRENCY_RE.findall(vis_txt)
        assert not re.search(r"\b(?:NaN|Infinity|-Infinity|None)\b", vis_txt)


def test_three_layer_ste100_s1000d_ittc_vv_reports_and_dossiers(tmp_path: Path) -> None:
    """Verify all owned CFD reports & dossiers are unabridged multi-chapter engineering monographs (zero display:none hiding, >=22-page Unified PDF, zero meta-jargon)."""
    from hullres import study_report

    buzz_rx = re.compile(
        r"(?i)(?:60\s*fps|\bfps\b|openusd|\.usda|\.usdc|omniverse|smlib|omnisolid|webgl|three\.js|"
        r"hrbs|\bpbr\b|sqlite|websocket|fastapi|tauri|fidget|numba|pymoo|splipy|f-spline|zero-lag|<\s*\d+\s*ms)"
    )
    meta_jargon_rx = re.compile(
        r"(?i)(?:Unified\s+Executive\s+Scorecard|Executive\s+Scorecard|Plain-Language|Plain\s+Language|"
        r"3-Layer|Three-Layer|All\s+3\s+Layers|Layer\s+[123]\b|ASD-STE100|AST\s*STE|STE-?100|"
        r"Simplified\s+Technical\s+English|Controlled-English|S1000D|Data\s+Modules?|DMC-ADRITI|"
        r"Info-?Code|PUB-ADRITI)"
    )

    def _visible_text(raw_html: str) -> str:
        v = re.sub(r"<style[\s\S]*?</style>|<script[\s\S]*?</script>", " ", raw_html)
        v = re.sub(r"data:image/[^\"'\s>]+", "", v)
        return re.sub(r"<[^>]+>", " ", v)

    def _pdf_page_count(pdf_path: Path) -> int:
        return len(re.findall(rb"/Type\s*/Page\b", pdf_path.read_bytes()))

    exp_dir = ROOT / "runs" / "naval_dtmb5415_demo" / "exported_reports"
    u_html_p = exp_dir / "00_Unified_Ship_Propulsor_Master_Report.html"
    u_pdf_p = exp_dir / "00_Unified_Ship_Propulsor_Master_Report.pdf"
    c_html_p = exp_dir / "01_TowTank_CFD_Report.html"
    c_pdf_p = exp_dir / "01_TowTank_CFD_Report.pdf"
    c_pptx_p = exp_dir / "01_TowTank_CFD_Slide_Deck.pptx"
    v_html_p = exp_dir / "04_CFD_vs_EFD_Validation_Report.html"
    v_pdf_p = exp_dir / "04_CFD_vs_EFD_Validation_Report.pdf"
    portal_p = exp_dir / "00_Reports_Portal_Index.html"

    for p_req in (u_html_p, u_pdf_p, c_html_p, c_pdf_p, c_pptx_p, v_html_p, v_pdf_p, portal_p):
        assert p_req.is_file() and p_req.stat().st_size > 2_000, f"Missing or empty exported report: {p_req}"

    # Verify comprehensive PDF monograph page counts
    u_pages = _pdf_page_count(u_pdf_p)
    c_pages = _pdf_page_count(c_pdf_p)
    assert u_pages >= 22, f"Expected Unified Master PDF >= 22 pages, got {u_pages} pages"
    assert c_pages >= 15, f"Expected Tow-Tank CFD PDF >= 15 pages, got {c_pages} pages"

    # 1. Verify Unified Master Naval Monograph continuous scroll-only architecture, deep tables/matrices, SVGs & zero hiding
    u_txt = u_html_p.read_text(encoding="utf-8")
    assert "adriti-layer-hidden" not in u_txt, "Chapters must NEVER be hidden with adriti-layer-hidden / display:none"
    for req_token in (
        "Jump to Section:",
        "Full Report (Top)",
        "1 · Executive Summary",
        "2–6 · Technical Analysis",
        "7 · Verification &amp; Compliance",
        'id="exec-summary"',
        'id="technical-analysis"',
        'id="verification-compliance"',
        'data-dossier-layer="1"',
        'data-dossier-layer="2"',
        'data-dossier-layer="3"',
        "adriti_dossier_layer",
        "Key Engineering Findings",
        "2 · Hull Geometry, Appendages &amp; Intact Stability",
        "3 · Towed Resistance, Free-Surface Flow &amp; Nominal Wake",
        "4 · Wake-Adapted Propulsor, Cavitation, Acoustics &amp; Strength",
        "5 · Open-Water RANS MRF &amp; Coupled Self-Propulsion",
        "6 · Maneuvering, Stopping &amp; Seakeeping Performance",
        "7 · ITTC Numerical Verification &amp; Classification Compliance",
        "Standard ITTC / SNAME Symbols, Coordinate Frames &amp; Physical Constants",
        "IMO MSC.267(85)",
        "Step-by-Step ITTC-1978 (7.5-02-03-01.4)",
        "15 Radial Stations",
        "29-Band 1/3-Octave Underwater Radiated Noise Spectrum",
        "6×6 Rigid-Body Generalized Mass",
        "6×6 Zero-Frequency Hydrodynamic Added-Mass",
        "Engineering Note:",
        "window.self !== window.top",
        "Shafts = 2",
        "2×D=5.14m",
        "C_B = 0.506",
        "Peak Midship Area A_M = 96.03 m²",
        "8.39 MW",
        "9.85 MW",
        "989,797 hull + 575,332 MRF cells",
        "min OQ = 0.101",
        "Scalable Wall-Function Regime, Re = 1.23e+09",
        "ITTC 7.5-03-01-01",
        "ITTC 7.5-03-02-03",
        "ITTC 7.5-02-03-01.4",
    ):
        assert req_token in u_txt, f"Missing expected maritime monograph token {req_token!r} in Unified Master HTML"
    assert u_txt.count("<svg") >= 20, f"Expected >= 20 inline SVG visuals in Unified Master HTML, got {u_txt.count('<svg')}"
    assert u_txt.count("<table") >= 25, f"Expected >= 25 engineering tables in Unified Master HTML, got {u_txt.count('<table')}"
    assert u_txt.count("Engineering Note:") >= 15

    u_vis = _visible_text(u_txt)
    assert not meta_jargon_rx.findall(u_vis), f"Forbidden meta-jargon in Unified Master HTML: {meta_jargon_rx.findall(u_vis)}"
    assert not buzz_rx.findall(u_vis), f"Buzzword in Unified Master HTML: {buzz_rx.findall(u_vis)}"
    assert not CURRENCY_RE.findall(u_vis), f"Currency/competitor token in Unified Master HTML: {CURRENCY_RE.findall(u_vis)}"

    # 2. Verify Tow-Tank CFD HTML & Validation HTML & Portal Index unabridged structure & zero meta-jargon/buzzwords/currency
    for label, fp in (
        ("01_TowTank_CFD_Report.html", c_html_p),
        ("04_CFD_vs_EFD_Validation_Report.html", v_html_p),
    ):
        txt = fp.read_text(encoding="utf-8")
        assert "adriti-layer-hidden" not in txt
        assert 'id="exec-summary"' in txt
        assert 'id="technical-analysis"' in txt
        assert 'id="verification-compliance"' in txt
        assert "adriti_dossier_layer" in txt
        assert "Key Engineering Findings" in txt
        assert "Engineering Note:" in txt
        assert "ITTC 7.5-03" in txt
        assert txt.count("<svg") >= 2
        vis = _visible_text(txt)
        assert not meta_jargon_rx.findall(vis), f"Forbidden meta-jargon in {label}: {meta_jargon_rx.findall(vis)}"
        assert not buzz_rx.findall(vis), f"Buzzword in {label}: {buzz_rx.findall(vis)}"
        assert not CURRENCY_RE.findall(vis), f"Currency/competitor token in {label}: {CURRENCY_RE.findall(vis)}"

    portal_txt = portal_p.read_text(encoding="utf-8")
    assert "#exec-summary" in portal_txt and "#technical-analysis" in portal_txt and "#verification-compliance" in portal_txt
    portal_vis = _visible_text(portal_txt)
    assert not meta_jargon_rx.findall(portal_vis), f"Forbidden meta-jargon in Portal Index: {meta_jargon_rx.findall(portal_vis)}"

    # 3. Verify Parametric Study HTML/PDF/PPTX generation in isolated tmp_path with zero hiding & zero meta-jargon
    st_dir = tmp_path / "study_3part"
    st_dir.mkdir(parents=True, exist_ok=True)
    study_meta = {"name": "Speed Sweep Verification", "kind": "speed", "run": "resistance", "unit": "kn", "base_cfg": {"project_name": "patrol_ship"}}
    study_rows = [
        {"n": 1, "label": "14 kn", "state": "done", "speed": 7.20, "Fn": 0.24, "R_T_N": 42000.0, "C_T": 0.0038, "C_F": 0.0024, "P_ES_kW": 302.4},
        {"n": 2, "label": "18 kn", "state": "done", "speed": 9.26, "Fn": 0.31, "R_T_N": 79500.0, "C_T": 0.0043, "C_F": 0.0023, "P_ES_kW": 736.2},
    ]
    st_out = study_report.build(st_dir, study_meta, study_rows, plotlyjs="cdn")
    st_html_txt = Path(st_out["html"]).read_text(encoding="utf-8")
    assert "adriti-layer-hidden" not in st_html_txt
    assert 'id="exec-summary"' in st_html_txt
    assert 'id="technical-analysis"' in st_html_txt
    assert 'id="verification-compliance"' in st_html_txt
    assert "Engineering Note:" in st_html_txt
    st_vis = _visible_text(st_html_txt)
    assert not meta_jargon_rx.findall(st_vis), f"Forbidden meta-jargon in Study HTML: {meta_jargon_rx.findall(st_vis)}"
    assert st_out["pdf"] and Path(st_out["pdf"]).is_file()
    assert st_out["pptx"] and Path(st_out["pptx"]).is_file()

    # 4. Verify F1 /api/help visible fields have ZERO meta-jargon
    sess = StudioSession(ROOT)
    with TestClient(create_app(sess)) as client:
        h_cat = client.get("/api/help").json()
        for t in h_cat["topics"]:
            t_vis = json.dumps({k: v for k, v in t.items() if k not in ("id", "related")}, ensure_ascii=False)
            assert not meta_jargon_rx.findall(t_vis), f"Forbidden meta-jargon in help topic {t.get('id')}: {meta_jargon_rx.findall(t_vis)}"




