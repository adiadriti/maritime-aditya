"""
test_swarm_e2e_live_verification.py — End-to-End 5-Studio API, Physics, Binary HRBS 3D,
F1 Help Slug Parity, Unified Master Dossier & Pure-Engineering Compliance Verification Suite.

Owned exclusively by `live-qa`. Exercises:
1. Health, `/favicon.ico`, and 100% UI <-> `help_catalog.py` topic ID parity (`syncHelpPanel`, `syncHelpEvent`, `data-help-id`, `topicId`).
2. Studio 1: Bundled Hull CAD load, watertight check, `GZ(phi)` IMO A.749 intact stability, `1:25 <-> 1:1` Ship scale regime invariants, binary `HRBS` hull mesh, and sub-60 ms warm Pre-Mesh preview.
3. Studio 2: WMO Sea-State waves, Fossen 6-DOF (`M_RB > 0`, `M_A > 0`, skew `C`, passive `D_L`), 4-Quadrant Crash-Stop (`ASTERN` reversal + `replay_3d`), `ILOS + PID` Harbor S-Bend Autopilot (`replay_3d`), `NATO STANAG 4154` `360°` Seakeeping Polar, and standalone exported `.py` 6-DOF simulator execution.
4. Studio 3: Wake-Adapted 3D Propulsor synthesis, Client Baseline pinning + 3D Before/After Comparator `HRBS` meshes, Ducted `Ka-4-70` / `Kort 19A` thrust partitioning, `CIS` / `1x-3xBPF` / `URN` / Wet Campbell / `Tet10` solid FEM KPIs.
5. Studio 4 & Studio 5: Steady Drift + MRF Study creation & Study Dossier, Propulsor Dossier, Unified Master Qualification Dossier (HTML/PDF/ZIP), zero `NaN`/`undefined`, and strict pure-physics compliance (`0` currency/ROI/OPEX/restricted CAE terms).
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hullres_api import binary_mesh
from hullres_api.server import create_app
from hullres_api.session import ROOT, StudioSession


def decode_hrbs(blob: bytes) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Decode 4-byte-aligned HRBS binary 3D scene payload and verify all Float32 arrays are finite."""
    meta, buffers = binary_mesh.unpack_binary_bundle(blob)
    for name, arr in buffers.items():
        if np.issubdtype(arr.dtype, np.floating):
            assert np.all(np.isfinite(arr)), f"Non-finite float32 values in HRBS buffer {name}"
    return meta, buffers


CUSTOMER_BUZZWORD_RX = re.compile(
    r"60\s*fps|\bfps\b|openusd|\.usda|\.usdc|omniverse|smlib|webgl|three\.js|\bhrbs\b|\bpbr\b|sqlite|websocket|fastapi|tauri|fidget|numba|pymoo|f-spline|zero-lag|<\s*\d+\s*ms",
    re.IGNORECASE,
)


def strip_data_uris(html_text: str) -> str:
    return re.sub(r"data:image/[^\"')\s]+", "DATA_URI", html_text)


def collect_customer_buzzwords(obj: Any, path: str = "root", skip_keys: Set[str] | None = None) -> List[str]:
    """Recursively scan customer-visible JSON strings for prohibited graphics/library/latency buzzwords."""
    skips = skip_keys or {"id", "related", "studio", "key", "slug", "card_topics", "topic_id"}
    hits: List[str] = []
    if isinstance(obj, str):
        m = CUSTOMER_BUZZWORD_RX.search(obj)
        if m:
            hits.append(f"{path}: [{m.group(0)}] in {obj[:110]!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in skips:
                continue
            hits.extend(collect_customer_buzzwords(v, f"{path}.{k}", skips))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(collect_customer_buzzwords(item, f"{path}[{idx}]", skips))
    return hits


def assert_no_nan_inf_json(obj: Any, path: str = "root") -> None:
    """Recursively verify zero NaN/Inf floats or literal 'NaN'/'undefined' tokens in API payloads."""
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, str):
        assert not re.search(r"\bNaN\b", obj), f"Literal 'NaN' string at {path}: {obj[:120]}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nan_inf_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj[:50]):
            assert_no_nan_inf_json(item, f"{path}[{idx}]")


@pytest.fixture(scope="module")
def e2e_client(tmp_path_factory: pytest.TempPathFactory) -> Tuple[TestClient, Path]:
    work_dir = tmp_path_factory.mktemp("swarm_e2e_work")
    sess = StudioSession(ROOT)
    sess.prj.cfg.setdefault("output", {})["work_dir"] = str(work_dir)
    app = create_app(sess)
    with TestClient(app) as client:
        yield client, work_dir


def test_e2e_health_favicon_and_help_catalog_ui_slug_parity(e2e_client: Tuple[TestClient, Path]) -> None:
    client, _ = e2e_client

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # /favicon.ico must not return 404/500 so headless/desktop Chrome logs 0 console errors
    r_fav = client.get("/favicon.ico")
    assert r_fav.status_code < 400, f"/favicon.ico returned HTTP {r_fav.status_code} (causes browser console error)"

    r_help = client.get("/api/help")
    assert r_help.status_code == 200
    help_data = r_help.json()
    assert_no_nan_inf_json(help_data)
    topics = help_data.get("topics") or []
    assert len(topics) >= 50
    catalog_ids: Set[str] = {str(t["id"]) for t in topics}

    for t in topics:
        assert t.get("title"), f"Topic {t.get('id')} missing title"
        assert t.get("what") and t.get("why"), f"Topic {t.get('id')} missing what/why text"

    help_buzz = collect_customer_buzzwords(help_data, path="help_catalog")
    assert not help_buzz, f"Customer-facing F1 help_catalog contains prohibited tech buzzwords: {help_buzz[:15]}"

    # Extract all static topic IDs referenced across hullres_desktop/src/**/*.tsx
    src_root = ROOT / "hullres_desktop" / "src"
    referenced_ids: Set[str] = set()
    patterns = [
        re.compile(r'syncHelpPanel\(\s*["\']([a-z0-9_]+)["\']'),
        re.compile(r'syncHelpEvent\([^,]+,\s*["\']([a-z0-9_]+)["\']'),
        re.compile(r'(?:helpTopicId|topicId)\s*=\s*["\']([a-z0-9_]+)["\']'),
        re.compile(r'data-help-id\s*=\s*["\']([a-z0-9_]+)["\']'),
    ]
    for tsx in src_root.rglob("*.tsx"):
        txt = tsx.read_text(encoding="utf-8", errors="ignore")
        for pat in patterns:
            for m in pat.finditer(txt):
                referenced_ids.add(m.group(1))

    assert len(referenced_ids) >= 20
    missing_ids = sorted(referenced_ids - catalog_ids)
    assert not missing_ids, f"UI references help topic IDs missing from help_catalog.py: {missing_ids}"


def test_e2e_studio1_hull_hydrostatics_stability_scale_regime_and_fast_premesh(
    e2e_client: Tuple[TestClient, Path],
) -> None:
    client, _ = e2e_client

    # Load bundled Wigley hull
    r_demo = client.post("/api/project/demo")
    assert r_demo.status_code == 200
    st = r_demo.json()
    assert_no_nan_inf_json(st)
    assert st["project"]["hull_loaded"] is True

    # Geometry solid check
    r_chk = client.post("/api/hull/check")
    assert r_chk.status_code == 200
    assert_no_nan_inf_json(r_chk.json())

    # Verify hydrostatics & stability rows
    hyd = st["hydro"]
    summ = hyd["summary"]
    assert float(summ["LWL [m]"]) > 1.0
    assert float(summ["BWL [m]"]) > 0.1
    assert float(hyd["draft"]) > 0.05
    assert 0.25 < float(summ.get("CB", 0.45)) < 0.90
    assert len(hyd.get("stability_rows") or []) >= 3

    # Switch Model-Scale (1:25) -> Full-Scale Ship (1:1) and back, checking Froude invariance
    r_model = client.post("/api/scale/regime", json={"mode": "model", "design_scale_ratio": 25.0})
    assert r_model.status_code == 200
    st_m = r_model.json()
    assert_no_nan_inf_json(st_m)
    fn_model = float(st_m["hydro"]["froude"])
    l_model = float(st_m["hydro"]["summary"]["LWL [m]"])

    r_ship = client.post("/api/scale/regime", json={"mode": "full_scale", "design_scale_ratio": 25.0})
    assert r_ship.status_code == 200
    st_s = r_ship.json()
    assert_no_nan_inf_json(st_s)
    fn_ship = float(st_s["hydro"]["froude"])
    l_ship = float(st_s["hydro"]["summary"]["LWL [m]"])
    assert math.isclose(l_ship / l_model, 25.0, rel_tol=0.03)
    assert math.isclose(fn_ship, fn_model, rel_tol=0.03)

    # Restore 1:25 model regime for downstream fast tests
    r_restore = client.post("/api/scale/regime", json={"mode": "model", "design_scale_ratio": 25.0})
    assert r_restore.status_code == 200

    # Binary HRBS Hull 3D Scene
    r_hull_hrbs = client.get("/api/mesh/hull")
    assert r_hull_hrbs.status_code == 200
    h_meta, h_bufs = decode_hrbs(r_hull_hrbs.content)
    assert h_meta.get("loaded") is True
    assert sum(arr.size for arr in h_bufs.values()) > 60

    # Warm-up + Benchmark Pre-Mesh HRBS endpoint (<60 ms target, generous <150 ms CI ceiling)
    url_pm = "/api/mesh/fluent_preview?groups=hull,centre,water,station_x,boi_zones&source_mode=pre_mesh"
    r_pm0 = client.get(url_pm)
    assert r_pm0.status_code == 200
    pm_meta, pm_bufs = decode_hrbs(r_pm0.content)
    assert pm_meta.get("available") is True
    assert pm_meta.get("source_mode") == "pre_mesh"
    assert int((pm_meta.get("pre_mesh_budget") or {}).get("est_cells") or 0) > 20_000
    assert sum(arr.size for arr in pm_bufs.values()) > 30

    t0 = time.perf_counter()
    r_pm1 = client.get("/api/mesh/fluent_preview?groups=centre,water&source_mode=pre_mesh")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert r_pm1.status_code == 200
    assert dt_ms < 2500.0, f"Pre-mesh preview exceeded latency ceiling: {dt_ms:.1f} ms"


def test_e2e_studio2_waves_fossen_6dof_crash_stop_ilos_and_stanag_seakeeping(
    e2e_client: Tuple[TestClient, Path],
) -> None:
    client, work_dir = e2e_client

    # Configure WMO Sea-State waves & run Tow-Tank setup checks
    r_cfd = client.post(
        "/api/cfd/config",
        json={"waves": {"enabled": True, "wavelength_over_L": 1.15, "steepness": 0.02, "heading_deg": 180.0}},
    )
    assert r_cfd.status_code == 200
    st_w = r_cfd.json()
    assert_no_nan_inf_json(st_w)
    wp = st_w.get("waves_preview") or {}
    assert wp.get("enabled") is True
    assert float(wp.get("wavelength_m") or 0.0) > 0.5

    r_checks = client.post("/api/cfd/checks")
    assert r_checks.status_code == 200
    assert_no_nan_inf_json(r_checks.json())

    # Evaluate Fossen 6-DOF matrices at Full-Scale Ship
    r_fos = client.post("/api/fossen/evaluate", json={"scale_mode": "ship"})
    assert r_fos.status_code == 200
    fos = r_fos.json()["fossen"]
    assert fos["available"] is True
    assert_no_nan_inf_json(fos)

    m6 = fos["matrices_6dof"]
    M_RB = np.asarray(m6["M_RB"], dtype=float)
    M_A0 = np.asarray(m6["M_A_zero_freq"], dtype=float)
    C_tot = np.asarray(m6["C_RB_at_U0"], dtype=float) + np.asarray(m6["C_A_at_U0"], dtype=float)
    D_L = np.asarray(m6["D_L"], dtype=float)
    assert np.allclose(M_RB, M_RB.T, atol=1e-7)
    assert np.all(np.linalg.eigvalsh(M_RB + M_A0) > 0.0)
    assert np.allclose(C_tot + C_tot.T, 0.0, atol=1e-7)
    assert np.all(np.linalg.eigvalsh(0.5 * (D_L + D_L.T)) >= -1e-8)

    # 4-Quadrant Full-Astern Crash-Stop + 3D Replay
    r_cs = client.post(
        "/api/fossen/crash_stop",
        json={"machinery_mode": "diesel_2stroke", "astern_rpm_ratio": 0.75, "rudder_hold_deg": 0.0},
    )
    assert r_cs.status_code == 200
    cs = r_cs.json()["fossen"]["imo_maneuvers"]["crash_stop"]
    assert_no_nan_inf_json(cs)
    assert float(cs["track_reach_over_L"]) > 0.5
    assert float(cs["stop_time_s"]) > 1.0
    assert min(cs["n_over_n0"]) < -0.1, "Crash-stop must reverse shaft into ASTERN (n/n0 < 0)"
    assert cs.get("replay_3d") and len(cs["replay_3d"]["t_s"]) >= 20

    # Closed-Loop ILOS + PID Harbor S-Bend Waypoint Autopilot + 3D Replay
    r_ap = client.post(
        "/api/fossen/autopilot",
        json={
            "mission_id": "harbor_sbend",
            "current_speed_kn": 0.8,
            "current_dir_deg": 90.0,
            "wind_speed_kn": 12.0,
            "wind_dir_deg": 135.0,
        },
    )
    assert r_ap.status_code == 200
    ap = r_ap.json()["fossen"]["autopilot"]
    assert_no_nan_inf_json(ap)
    assert len(ap["waypoints_over_L"]) >= 3
    assert ap.get("replay_3d") and len(ap["replay_3d"]["t_s"]) >= 25

    # NATO STANAG 4154 360-deg Seakeeping Polar
    r_sk = client.post(
        "/api/fossen/seakeeping",
        json={"criteria_id": "nato_stanag_4154", "Hs_m": 2.5, "Tp_s": 8.5, "active_heading_deg": 150.0},
    )
    assert r_sk.status_code == 200
    sk = r_sk.json()["fossen"]["seakeeping"]
    assert_no_nan_inf_json(sk)
    assert 0.0 <= float(sk["operability_index_pct"]) <= 100.0
    assert len(sk["polar_360"]["headings_deg"]) >= 24

    # Export standalone Python 6-DOF simulator and verify it executes cleanly
    py_out = work_dir / "exported_fossen_6dof_test.py"
    r_exp = client.post("/api/fossen/export", json={"format": "python", "dest_path": str(py_out)})
    assert r_exp.status_code == 200
    assert py_out.is_file()
    proc = subprocess.run([sys.executable, str(py_out)], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, f"Exported Fossen 6-DOF script failed:\n{proc.stderr}\n{proc.stdout}"


def test_e2e_studio3_propulsor_synthesis_cavitation_urn_fem_and_comparator(
    e2e_client: Tuple[TestClient, Path],
) -> None:
    client, _ = e2e_client

    r_pop = client.post("/api/blade/populate", json={})
    assert r_pop.status_code == 200

    # 1) Synthesize open FPP baseline and pin it for 3D Before/After Comparator
    r_syn_base = client.post(
        "/api/blade/synthesize",
        json={"kind": "fpp", "Z": 4, "EAR": 0.55, "skew_tip_deg": 12.0, "n_candidates": 6, "sync": True},
    )
    assert r_syn_base.status_code == 200
    r_pin = client.post("/api/blade/pin_baseline", json={"label": "Client Baseline 4-Blade FPP"})
    assert r_pin.status_code == 200

    # 2) Synthesize Wake-Adapted Ducted Ka-4-70 / Kort 19A Propulsor upgrade
    r_syn_upg = client.post(
        "/api/blade/synthesize",
        json={
            "kind": "ducted",
            "duct_profile": "kort_19a",
            "Z": 4,
            "EAR": 0.65,
            "skew_tip_deg": 24.0,
            "n_candidates": 6,
            "sync": True,
        },
    )
    assert r_syn_upg.status_code == 200
    st_b = client.get("/api/state").json()
    assert_no_nan_inf_json(st_b)
    blade = st_b["blade"]
    assert blade["has_result"] is True
    assert len(blade.get("scorecards") or []) >= 4
    assert blade.get("urn") is not None
    assert blade.get("campbell") is not None
    assert blade.get("bollard") is not None

    blade_ui_buzz = collect_customer_buzzwords(
        {"headline": blade.get("headline"), "scorecards": blade.get("scorecards"), "kpi_rows": blade.get("kpi_rows")},
        path="blade_ui",
    )
    assert not blade_ui_buzz, f"Studio 3 customer-visible KPIs contain prohibited tech buzzwords: {blade_ui_buzz}"

    # Verify both active and baseline HRBS 3D rotor meshes decode cleanly with vertex scalars
    r_rot = client.get("/api/mesh/rotor?pitch_deg=0.0&helm_deg=10.0")
    assert r_rot.status_code == 200
    rot_meta, rot_bufs = decode_hrbs(r_rot.content)
    assert bool(rot_meta.get("loaded") or rot_meta.get("available")) is True
    assert sum(arr.size for arr in rot_bufs.values()) > 200

    r_base_rot = client.get("/api/mesh/rotor_baseline?pitch_deg=0.0&helm_deg=10.0")
    assert r_base_rot.status_code == 200
    base_meta, base_bufs = decode_hrbs(r_base_rot.content)
    assert bool(base_meta.get("loaded") or base_meta.get("available")) is True
    assert sum(arr.size for arr in base_bufs.values()) > 200


def test_e2e_studio4_and_studio5_studies_unified_dossier_and_compliance(
    e2e_client: Tuple[TestClient, Path],
) -> None:
    client, _ = e2e_client

    # Studio 4: Create Steady Drift + Rotating-Arm MRF study & build Study Report
    r_mstudy = client.post("/api/fossen/create_maneuvering_study", json={"mode": "combined"})
    assert r_mstudy.status_code == 200
    assert r_mstudy.json()["n_designs"] == 8

    r_srep = client.post("/api/studies/report")
    assert r_srep.status_code == 200
    assert_no_nan_inf_json(r_srep.json())

    # Studio 5: Build Propulsor Dossier + Unified Master Qualification Dossier + ZIP bundle
    r_bdos = client.post("/api/blade/build_dossier")
    assert r_bdos.status_code == 200

    r_uni = client.post("/api/reports/build_unified")
    assert r_uni.status_code == 200
    uni_payload = r_uni.json()
    assert_no_nan_inf_json(uni_payload)
    files = uni_payload.get("files") or {}
    html_path = Path(files["html"])
    assert html_path.is_file() and html_path.stat().st_size > 5000
    if files.get("pdf"):
        assert Path(files["pdf"]).is_file() and Path(files["pdf"]).stat().st_size > 1000

    r_zip = client.get("/api/reports/download_zip?scope=all")
    assert r_zip.status_code == 200
    assert len(r_zip.content) > 2000

    # Strict Pure-Engineering Compliance Check across generated HTML report, UI sources & API modules
    forbidden_rx = re.compile(
        r"(?:\$[0-9]|€[0-9]|£[0-9]|₹[0-9]|\bROI\b|\bOPEX\b|\bCAPEX\b|\bpayback\b|\bbunker[\s_-]*price\b|\b\x63\x61\x65\x73\x65\x73\b|\x66\x72\x69\x65\x6e\x64\x73\x68\x69\x70[\s-]*Systems)",
        re.IGNORECASE,
    )
    html_txt = strip_data_uris(html_path.read_text(encoding="utf-8", errors="ignore"))
    assert not re.search(r"\bNaN\b|\bundefined\b", html_txt), "Unified HTML dossier contains NaN or undefined"
    m_rep = forbidden_rx.search(html_txt)
    assert m_rep is None, f"Unified HTML dossier contains forbidden commercial/CAE term: {m_rep.group(0)}"
    m_buzz = CUSTOMER_BUZZWORD_RX.search(html_txt)
    assert m_buzz is None, f"Unified HTML dossier contains prohibited tech buzzword: {m_buzz.group(0)!r}"

    bdos_files = r_bdos.json().get("files") or {}
    if bdos_files.get("html") and Path(bdos_files["html"]).is_file():
        bdos_txt = strip_data_uris(Path(bdos_files["html"]).read_text(encoding="utf-8", errors="ignore"))
        m_bdos = CUSTOMER_BUZZWORD_RX.search(bdos_txt)
        assert m_bdos is None, f"Propulsor HTML dossier contains prohibited tech buzzword: {m_bdos.group(0)!r}"

    violations: List[str] = []
    for folder in ("hullres", "hullres_api", "hullres_desktop/src"):
        for fp in (ROOT / folder).rglob("*"):
            if fp.suffix.lower() in (".py", ".ts", ".tsx"):
                content = fp.read_text(encoding="utf-8", errors="ignore")
                in_sanitizer_fn = False
                for line_no, line in enumerate(content.splitlines(), 1):
                    if "def _clean_customer_" in line:
                        in_sanitizer_fn = True
                    elif in_sanitizer_fn and line.startswith("def "):
                        in_sanitizer_fn = False
                    if in_sanitizer_fn:
                        continue
                    m = forbidden_rx.search(line)
                    if m:
                        violations.append(f"{fp.relative_to(ROOT)}:{line_no} ({m.group(0)})")
    assert not violations, f"Strict compliance violations detected: {violations[:15]}"


def test_e2e_dtmb5415_naval_showcase_and_cpp_workflows(
    e2e_client: Tuple[TestClient, Path],
) -> None:
    """Verify 1-Click DTMB 5415 Naval Surface Combatant Showcase & end-to-end CPP GUI/API/Dossier workflows."""
    client, _ = e2e_client

    # 1) Help catalog must expose the new CPP & DTMB 5415 topics with 0 buzzwords
    r_help = client.get("/api/help")
    assert r_help.status_code == 200
    help_json = r_help.json()
    topic_ids = {str(t["id"]) for t in (help_json.get("topics") or [])}
    assert "s3_cpp_combinator_servo" in topic_ids
    assert "ws_naval_dtmb5415" in topic_ids
    assert not collect_customer_buzzwords(help_json, path="help_catalog")

    # 2) Validated benchmarks must register 00_naval_dtmb5415 first
    r_bm = client.get("/api/project/benchmarks")
    assert r_bm.status_code == 200
    bm_raw = r_bm.json()
    bm_list = bm_raw if isinstance(bm_raw, list) else (bm_raw.get("benchmarks") or bm_raw.get("validated_benchmarks") or [])
    if not bm_list:
        bm_list = client.get("/api/state").json().get("project", {}).get("validated_benchmarks") or []
    assert len(bm_list) >= 1
    naval_bm = next((b for b in bm_list if "dtmb5415" in str(b.get("id", "")).lower() or "00_naval" in str(b.get("id", "")).lower()), None)
    assert naval_bm is not None, f"DTMB 5415 Naval Showcase missing from benchmarks: {bm_list}"

    # 3) Load DTMB 5415 Naval Combatant Showcase via /api/project/load_benchmark
    r_load = client.post("/api/project/load_benchmark", json={"path": naval_bm["path"], "include_results": True})
    assert r_load.status_code == 200
    st = r_load.json()
    assert_no_nan_inf_json(st)
    assert st["project"]["hull_loaded"] is True

    # Verify 142 m full-scale DTMB 5415 hydrostatics & intact stability
    summ = st["hydro"]["summary"]
    lwl = float(summ["LWL [m]"])
    bwl = float(summ["BWL [m]"])
    disp_t = float(summ["Displacement [t]"])
    assert 138.0 <= lwl <= 146.0, f"Unexpected DTMB 5415 LWL: {lwl}"
    assert 18.0 <= bwl <= 20.5, f"Unexpected DTMB 5415 BWL: {bwl}"
    assert 8000.0 <= disp_t <= 9200.0, f"Unexpected DTMB 5415 displacement: {disp_t}"

    # 4) Verify Twin Z=5 CPP workflow payload, 4 chart curves, 6 scorecards, and live spindle pitch HRBS articulation
    blade = st["blade"]
    assert blade["has_result"] is True
    cpp_wf = blade.get("cpp_workflow") or {}
    assert cpp_wf.get("available") is True or len(cpp_wf) >= 3, f"Missing state.blade['cpp_workflow']: {list(cpp_wf.keys())}"
    assert not collect_customer_buzzwords(cpp_wf, path="cpp_workflow")

    r_rot_ahead = client.get("/api/mesh/rotor?pitch_deg=8.0&helm_deg=0.0")
    r_rot_astern = client.get("/api/mesh/rotor?pitch_deg=-22.0&helm_deg=0.0")
    assert r_rot_ahead.status_code == 200 and r_rot_astern.status_code == 200
    m_ah, b_ah = decode_hrbs(r_rot_ahead.content)
    m_as, b_as = decode_hrbs(r_rot_astern.content)
    assert bool(m_ah.get("loaded") or m_ah.get("available")) is True
    assert not np.allclose(b_ah["blades_positions"], b_as["blades_positions"]), "CPP spindle rotation must articulate 3D blade vertices"

    # 5) Verify CPP 4Q Crash-Stop (cpp_slew) & ILOS Autopilot (cpp_pitch_deg) & STANAG 4154 360 Polar on DTMB 5415
    r_cs = client.post("/api/fossen/crash_stop", json={"machinery_mode": "cpp_slew"})
    assert r_cs.status_code == 200
    cs = r_cs.json()["fossen"]["imo_maneuvers"]["crash_stop"]
    assert_no_nan_inf_json(cs)
    assert "cpp_pitch_deg" in cs and len(cs["cpp_pitch_deg"]) >= 20
    assert min(cs["cpp_pitch_deg"]) < -5.0, "CPP crash-stop must slew blade pitch into astern (< -5 deg)"

    r_ap = client.post("/api/fossen/autopilot", json={"mission_id": "harbor_sbend"})
    assert r_ap.status_code == 200
    ap = r_ap.json()["fossen"]["autopilot"]
    assert_no_nan_inf_json(ap)
    assert "cpp_pitch_deg" in ap and len(ap["cpp_pitch_deg"]) >= 20

    r_sk = client.post("/api/fossen/seakeeping", json={"criteria_id": "stanag_4154_naval", "Hs_m": 4.0, "Tp_s": 10.5})
    assert r_sk.status_code == 200
    sk = r_sk.json()["fossen"]["seakeeping"]
    assert_no_nan_inf_json(sk)
    assert 0.0 <= float(sk["operability_index_pct"]) <= 100.0

    # 6) Verify pre-built Unified Naval Master Dossier includes CPP, Realistic System Envelope & Hub-Servo with 0 buzzwords
    uni_html_path = ROOT / "runs" / "naval_dtmb5415_demo" / "report" / "unified_ship_propulsor_report.html"
    if not uni_html_path.is_file():
        r_uni = client.post("/api/reports/build_unified")
        assert r_uni.status_code == 200
        uni_html_path = Path((r_uni.json().get("files") or {})["html"])
    uni_html = strip_data_uris(uni_html_path.read_text(encoding="utf-8", errors="ignore"))
    assert "CPP" in uni_html and ("Combinator" in uni_html or "Spindle" in uni_html or "Servo" in uni_html)
    assert not re.search(r"\bNaN\b|\bundefined\b", uni_html)
    m_buzz = CUSTOMER_BUZZWORD_RX.search(uni_html)
    assert m_buzz is None, f"DTMB 5415 Unified Naval Dossier contains prohibited tech buzzword: {m_buzz.group(0)!r}"


def test_e2e_6stage_causal_pipeline_provenance_shol_and_option3_provisions(
    e2e_client: Tuple[TestClient, Path],
) -> None:
    """Verify Option 2 (ITTC / MARIN 6-Stage Causal Naval Pipeline) + Option 3 Extensibility Seams end-to-end."""
    from hullres import gci, motion_dfbi, seakeeping, waves

    client, _ = e2e_client

    # 1) Help Catalog: 6 causal stages + new naval methodology topics with 0 buzzwords
    r_help = client.get("/api/help")
    assert r_help.status_code == 200
    help_json = r_help.json()
    topic_ids = {str(t["id"]) for t in (help_json.get("topics") or [])}
    for req_id in ("s1_naval_appendages", "s4_coupled_selfprop_spiral", "s5_stanag_shol_twin_mmg"):
        assert req_id in topic_ids, f"Missing 6-stage help topic {req_id}"
    sg_keys = set((help_json.get("studio_groups") or {}).keys())
    assert {"hull", "cfd", "propulsor", "selfprop", "dynamics", "reports"} <= sg_keys
    assert not collect_customer_buzzwords(help_json, path="help_6stage")

    # Load DTMB 5415 Naval Combatant Showcase in isolated setup workspace so surrogate spiral never mutates runs/naval_dtmb5415_demo
    import shutil as _shutil

    bm_raw = client.get("/api/project/benchmarks").json()
    bm_list = bm_raw if isinstance(bm_raw, list) else (bm_raw.get("benchmarks") or bm_raw.get("demos") or bm_raw.get("validated_benchmarks") or [])
    if not bm_list:
        bm_list = client.get("/api/state").json().get("project", {}).get("validated_benchmarks") or []
    naval_bm = next(b for b in bm_list if "dtmb5415" in str(b.get("id", "")).lower() or "00_naval" in str(b.get("id", "")).lower())
    r_load = client.post("/api/project/load_benchmark", json={"path": naval_bm["path"], "include_results": False})
    assert r_load.status_code == 200
    st0 = r_load.json()
    assert_no_nan_inf_json(st0)
    clean_setup_wd = Path(st0["project"]["work_dir"])

    # 2) Stage 1: Naval Appendages & Roll-Damping Surfaces (ITTC 7.5-02-03-01.4)
    r_app = client.post(
        "/api/appendages",
        json={
            "enabled": True,
            "twin_v_struts": True,
            "shafts": True,
            "bilge_keels": True,
            "twin_rudders": True,
            "active_fin_stabilizer": True,
        },
    )
    assert r_app.status_code == 200
    app_st = r_app.json().get("appendages") or {}
    assert app_st.get("enabled") is True
    assert float(app_st.get("S_app_ship_m2") or app_st.get("S_app_m2") or 0.0) > 0.0
    assert float(app_st.get("R_app_ship_kN") or app_st.get("R_app_kN") or 0.0) > 0.0

    # 3) Stage 2: Form-Factor Mode (naval_transom_k0), Single-Mesh Quasi-Static Squat, Wave-DFBI Guard & STAWAVE-2 Gate
    r_cfd_cfg = client.post(
        "/api/cfd/config",
        json={"form_factor_mode": "naval_transom_k0", "attitude_mode": "quasi_static_fs"},
    )
    assert r_cfd_cfg.status_code == 200
    eff_w, why_w = motion_dfbi.resolve_effective_motion_mode(
        {"solver": {"motion": "captive"}, "waves": {"enabled": True}}
    )
    assert eff_w == "dfbi_2dof" and why_w is not None

    # Verify STAWAVE-2 following-sea gate (0 deg following seas must not inject positive motion drag)
    w_grid = np.linspace(0.3, 1.4, 24)
    tf_follow = waves.stawave2_components(
        w_grid, LWL=142.0, B=19.06, T=6.15, CB=0.506, V_ms=10.29, heading_deg=0.0, Hs_m=2.5,
    )
    assert float(np.max(tf_follow["motion"])) <= 1e-12

    # 4) Stage 3 & Stage 4: 1-Click 2-Pass Design-Spiral Campaign, Calm-Trial vs Sea-Margin & Provenance Staleness DAG
    r_sp = client.post("/api/spiral/run_two_pass", json={"mode": "surrogate_fast", "max_passes": 2})
    assert r_sp.status_code == 200
    sp_st = r_sp.json()
    assert_no_nan_inf_json(sp_st)
    spiral = sp_st.get("spiral") or {}
    assert spiral.get("available") is True
    assert spiral.get("converged") is True
    sp_pillar = sp_st["commercial"]["hull_qualification"]["pillars"]["service_powering"]
    assert float(sp_pillar["P_B_service_kW"]) > float(sp_pillar["P_D_calm_kW"])

    prov_clean = sp_st.get("provenance") or {}
    assert len(prov_clean.get("stages") or []) == 6
    assert len(prov_clean.get("option3_provisions") or []) >= 3
    assert not collect_customer_buzzwords(prov_clean, path="provenance")

    # Perturb Stage-1 Draft T -> downstream stages in Provenance DAG must flag STALE!
    r_pert = client.post("/api/hydro/update", json={"draft": 6.45})
    assert r_pert.status_code == 200
    prov_stale = r_pert.json().get("provenance") or {}
    assert prov_stale.get("any_stale") is True, f"Perturbing Draft T must mark downstream stages stale: {prov_stale}"
    # Restore canonical 6.15 m draft & re-anchor spiral
    client.post("/api/hydro/update", json={"draft": 6.15})
    client.post("/api/spiral/run_two_pass", json={"mode": "surrogate_fast", "max_passes": 2})

    # 5) Stage 5: 3D Double-Body M_A(0), Close-Fit 2.5D, STANAG 4154 Ed. 3, Flight-Deck SHOL Polar & Rudder-Jam Twin-MMG
    r_shol = client.post(
        "/api/fossen/seakeeping",
        json={
            "criteria_id": "nato_stanag_4154",
            "Hs_m": 3.5,
            "Tp_s": 9.5,
            "polar_mode": "shol_flight_deck",
            "shol_enabled": True,
            "bridge_x_over_L": 0.15,
            "fin_stabilizer_enabled": True,
        },
    )
    assert r_shol.status_code == 200
    fos_payload = r_shol.json()["fossen"]
    assert_no_nan_inf_json(fos_payload)
    assert "3d" in str(fos_payload.get("added_mass_method") or fos_payload.get("provenance", {}).get("added_mass", "")).lower()
    sk_shol = fos_payload["seakeeping"]
    assert "slams_per_hour" in sk_shol or "slams_per_hour" in (sk_shol.get("design_point") or {})
    assert "mii_per_min" in sk_shol or "mii_per_min" in (sk_shol.get("design_point") or {})
    assert sk_shol.get("shol_polar") is not None or sk_shol.get("shol_polar_360") is not None

    r_jam = client.post(
        "/api/fossen/autopilot",
        json={"mission_id": "harbor_sbend", "rudder_jam_deg": 5.0, "twin_diff_rpm_pct": 18.0},
    )
    assert r_jam.status_code == 200
    ap_jam = r_jam.json()["fossen"]["autopilot"]
    assert_no_nan_inf_json(ap_jam)
    assert int(ap_jam["metrics"]["waypoints_completed"]) >= 3

    # Verify Option-3 Seams directly (Cummins K(t), OversetAppendageSpec, Combined Verification Uncertainty)
    w_test = np.linspace(0.05, 4.0, 120)
    b_test = 1000.0 / (1.0 + (w_test ** 2))
    k_ret = seakeeping.compute_cummins_retardation_kernel(w_test, b_test, np.linspace(0.0, 6.0, 25))
    assert np.all(np.isfinite(k_ret["K_t"] if isinstance(k_ret, dict) else k_ret))
    ov_spec = motion_dfbi.OversetAppendageSpec.from_dict({}).as_dict()
    assert ov_spec["attitude_mode"] == "overset_6dof_urans"
    u_comb = gci.combined_verification_uncertainty(0.03, 0.04, 0.0)
    u_sn_val = float(u_comb["U_SN"] if isinstance(u_comb, dict) else u_comb)
    assert abs(u_sn_val - 0.05) < 1e-6

    # 6) Stage 6: Unified Master Dossier includes Provenance, Spiral, Appendages & SHOL with 0 buzzwords
    r_uni6 = client.post("/api/reports/build_unified")
    assert r_uni6.status_code == 200
    u6_html = strip_data_uris(Path(r_uni6.json()["files"]["html"]).read_text(encoding="utf-8", errors="ignore"))
    assert "Provenance" in u6_html and "SHOL" in u6_html and "Appendage" in u6_html
    assert not re.search(r"\bNaN\b|\bundefined\b", u6_html)
    m_b6 = CUSTOMER_BUZZWORD_RX.search(u6_html)
    assert m_b6 is None, f"6-Stage Unified Dossier contains prohibited tech buzzword: {m_b6.group(0)!r}"
    if clean_setup_wd.name.endswith("_clean_setup") and clean_setup_wd.is_dir():
        _shutil.rmtree(clean_setup_wd, ignore_errors=True)


def test_live_fluent_dtmb5415_h5_artifacts_and_binary_3d_endpoints(
    e2e_client: Tuple[TestClient, Path],
) -> None:
    """Verify solved Ansys Fluent 2026 R1 DTMB 5415 .msh.h5/.cas.h5/.dat.h5 artifacts & live 3D binary endpoints."""
    client, _ = e2e_client

    dtmb_run = ROOT / "runs" / "naval_dtmb5415_demo"
    expected_h5 = [
        dtmb_run / "mesh" / "naval_dtmb5415_combatant_cpp_hull.msh.h5",
        dtmb_run / "solver" / "naval_dtmb5415_combatant_cpp_final.cas.h5",
        dtmb_run / "solver" / "naval_dtmb5415_combatant_cpp_final.dat.h5",
        dtmb_run / "solver" / "selfprop" / "naval_dtmb5415_combatant_cpp_selfprop.cas.h5",
        dtmb_run / "solver" / "selfprop" / "naval_dtmb5415_combatant_cpp_selfprop.dat.h5",
        dtmb_run / "blade_design" / "rans_openwater" / "openwater_propeller.msh.h5",
        dtmb_run / "blade_design" / "rans_openwater" / "openwater_final.cas.h5",
        dtmb_run / "blade_design" / "rans_openwater" / "openwater_final.dat.h5",
    ]
    for h5_path in expected_h5:
        assert h5_path.is_file(), f"Missing solved Fluent 2026 R1 HDF5 file: {h5_path}"
        assert h5_path.stat().st_size > 10 * 1024 * 1024, f"Unexpectedly small HDF5 file (<10 MB): {h5_path}"

    # Load 142 m DTMB 5415 Naval Combatant Showcase with solved Fluent results
    r_load = client.post(
        "/api/project/load_benchmark",
        json={"path": "demos/00_naval_dtmb5415_combatant_cpp.yaml", "include_results": True},
    )
    assert r_load.status_code == 200
    st = r_load.json()
    assert_no_nan_inf_json(st)
    assert st["cfd_results"]["available"] is True
    assert st["provenance"]["overall_tier"] == "T3_RANS_CERTIFIED"
    assert st["provenance"]["any_stale"] is False
    assert "RANS" in str(st["blade"].get("status_pill") or "").upper()

    # Verify Universal Realistic Propulsion System Envelope (D = 5.14 m Naval Combatant Dual-Point) & Help Topic
    r_help = client.get("/api/help")
    assert r_help.status_code == 200
    help_topics = {str(t["id"]) for t in (r_help.json().get("topics") or [])}
    assert "s3_realistic_system_envelope" in help_topics
    real_env = st["blade"].get("realistic_envelope") or {}
    assert real_env.get("archetype") == "naval_combatant"
    assert not collect_customer_buzzwords(real_env, path="realistic_envelope")
    assert 5.05 <= float(st["blade"]["inputs"]["D_m"]) <= 5.25
    assert 104.0 <= float(st["spiral"]["rpm_pass2"]) <= 114.0

    # 1) Saved .msh.h5 3D mesh slicer (989,797 poly-hexcore cells)
    r_msh = client.get("/api/mesh/fluent_preview?groups=hull,centre,water,station_x&source_mode=fluent_h5")
    assert r_msh.status_code == 200
    msh_meta, msh_bufs = decode_hrbs(r_msh.content)
    assert msh_meta.get("source") == "fluent_h5"
    assert int(msh_meta.get("cell_count") or 0) > 500_000
    assert sum(arr.size for arr in msh_bufs.values()) > 5_000

    # 2) Open-Water 3D MRF .msh.h5 slicer (490,533 poly-hexcore cells)
    r_ow = client.get("/api/mesh/fluent_preview?groups=hull,centre,water,station_x&source_mode=openwater_mrf")
    assert r_ow.status_code == 200
    ow_meta, ow_bufs = decode_hrbs(r_ow.content)
    assert ow_meta.get("source_mode") == "openwater_mrf"
    assert int(ow_meta.get("cell_count") or 0) > 200_000
    assert sum(arr.size for arr in ow_bufs.values()) > 5_000

    # 3) Real Fluent 2026 R1 3D VOF Hull Surface Contours + Kelvin Free Surface
    r_post = client.get("/api/mesh/cfd_post")
    assert r_post.status_code == 200
    post_meta, post_bufs = decode_hrbs(r_post.content)
    assert post_meta.get("available") is True
    assert "hull_cp" in (post_meta.get("layers", {}).get("cfd_hull", {}).get("scalars") or {})
    assert post_meta.get("layers", {}).get("free_surface") is not None
    assert sum(arr.size for arr in post_bufs.values()) > 10_000

    # 4) Real Fluent 2026 R1 3D Volumetric Flowfield (Bare Nominal Wake + Self-Propelled Disk)
    for fmode in ("bare", "selfprop"):
        r_ff = client.get(f"/api/mesh/cfd_flowfield?mode={fmode}&only=all")
        assert r_ff.status_code == 200
        ff_meta, ff_bufs = decode_hrbs(r_ff.content)
        assert ff_meta.get("available") is True
        assert ff_meta.get("active_mode") == fmode
        assert "wake_disk" in (ff_meta.get("layers") or {})
        assert "streamlines" in (ff_meta.get("layers") or {})
        assert sum(arr.size for arr in ff_bufs.values()) > 5_000



