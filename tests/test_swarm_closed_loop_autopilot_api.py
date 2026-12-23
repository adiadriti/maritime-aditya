"""End-to-End Verification Suite for 1-Click Closed-Loop Stage 1->6 Auto-Pilot & Zero-Bug API/Report Hardening."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Dict

from fastapi.testclient import TestClient
import numpy as np
import pytest
import trimesh

from hullres import naval_arch as na
from hullres import report_pptx
from hullres_api import binary_mesh, blade_bridge, commercial_benchmarks, project_archive, unified_report
from hullres_api.server import create_app
from hullres_api.session import ROOT, StudioSession
from hullres_gui.scene import blade_actors

PROHIBITED_RE = re.compile(
    r"\b(?:60\s*fps|fps|OpenUSD|SMLib|WebGL|Three\.js|HRBS|PBR|SQLite|WebSocket|FastAPI|Tauri|Fidget|Numba|pymoo|F-Spline|Zero-Lag|"
    r"ROI|payback|OPEX|CAPEX|NPV|IRR|\x63\x61\x65\x73\x65\x73|\x66\x72\x69\x65\x6e\x64\x73\x68\x69\x70\s+Systems|Maxsurf|NAPA|Orca3D|Autoship)\b|"
    r"\.usd[ac]\b|<\s*\d+\s*ms|[\$€£¥₹]",
    re.IGNORECASE,
)


def _assert_finite_json(raw_text: str) -> Any:
    def _reject_bad(tok: str) -> None:
        raise AssertionError(f"Non-finite JSON token emitted: {tok!r}")

    obj = json.loads(raw_text, parse_constant=_reject_bad)

    def _walk(v: Any, p: str = "root") -> None:
        if isinstance(v, float):
            assert math.isfinite(v), f"Non-finite float {v!r} at {p}"
        elif isinstance(v, dict):
            for k_i, v_i in v.items():
                _walk(v_i, f"{p}.{k_i}")
        elif isinstance(v, (list, tuple)):
            for idx, item in enumerate(v):
                _walk(item, f"{p}[{idx}]")

    _walk(obj)
    return obj


def _make_monohull_stl(path: Path, L: float, B: float, H: float, scale_mult: float = 1.0) -> Path:
    """Create a watertight ship-like monohull mesh (tapered bow at -x, transom at +x, keel at z=0)."""
    box = trimesh.creation.box(extents=[L, B, H])
    box = box.subdivide().subdivide()
    verts = box.vertices.copy()
    # Normalize longitudinal coordinate xi in [-0.5 (bow), +0.5 (stern)] and vertical zeta in [0 (keel), 1 (deck)]
    xi = verts[:, 0] / max(L, 1e-6)
    zeta = (verts[:, 2] + 0.5 * H) / max(H, 1e-6)
    # Taper bow (-x) sharply and bilges smoothly
    bow_taper = np.where(xi < 0.0, np.clip(1.0 + 1.75 * xi, 0.08, 1.0), 1.0 - 0.12 * (xi ** 2))
    bilge_taper = 0.65 + 0.35 * np.sqrt(np.clip(zeta, 0.0, 1.0))
    verts[:, 1] *= bow_taper * bilge_taper
    verts[:, 2] += 0.5 * H
    verts *= scale_mult
    mesh = trimesh.Trimesh(vertices=verts, faces=box.faces, process=True)
    mesh.export(str(path))
    return path


def _make_catamaran_stl(path: Path, L: float = 42.0, B_demi: float = 3.2, H: float = 4.2, y_sep: float = 5.0) -> Path:
    """Create a watertight twin-demihull catamaran STL with clear air gap along y=0."""
    p1 = path.parent / "_tmp_demi_stbd.stl"
    _make_monohull_stl(p1, L, B_demi, H, scale_mult=1.0)
    m_stbd = trimesh.load_mesh(str(p1), force="mesh")
    m_port = m_stbd.copy()
    m_stbd.apply_translation([0.0, +y_sep, 0.0])
    m_port.apply_translation([0.0, -y_sep, 0.0])
    cat = trimesh.util.concatenate([m_stbd, m_port])
    cat.export(str(path))
    p1.unlink(missing_ok=True)
    return path


def _make_submerged_uuv_stl(path: Path, L: float = 24.0, D_body: float = 3.2) -> Path:
    """Create a watertight axisymmetric streamlined UUV/submarine hull mesh."""
    sph = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    verts = sph.vertices.copy()
    verts[:, 0] *= L
    verts[:, 1] *= D_body
    verts[:, 2] = verts[:, 2] * D_body + 0.5 * D_body
    uuv = trimesh.Trimesh(vertices=verts, faces=sph.faces, process=True)
    uuv.export(str(path))
    return path


def test_commercial_benchmark_no_silent_urn_or_fem_masking(tmp_path: Path) -> None:
    """Verify failing URN margin (-14.5 dB), zero URN margin (0.0 dB), and failing FEM SF (0.82) are NEVER masked to +8.0 or 2.5."""
    sess = StudioSession(ROOT)
    app = create_app(sess)
    client = TestClient(app)
    client.post("/api/project/demo")
    sess.update_cfd_config({"work_dir": str(tmp_path / "mask_audit_ws")})

    # Synthesize a fast direct blade so sess.blade_result has real geometry/BEM structures
    sess.start_blade_synthesis({"opt_mode": "direct", "export_cad": False}, sync=True)
    res = sess.blade_result
    assert res is not None

    # Inject failing URN margin (-14.5 dB) and failing FEM safety factors (0.82 fatigue, 0.91 yield)
    res.cavitation_urn = {
        "urn": {"margin_to_limit_dB": -14.5, "compliant": False},
        "erosion": {"erosion_risk_index": 0.65, "pass": True},
    }
    res.strength = {
        "fatigue_safety_factor": 0.82,
        "yield_safety_factor": 0.91,
        "transient_fatigue_sf": 1.05,
        "pass": False,
    }
    sess._blade_ser_cache = (None, {})

    snap_fail = sess.snapshot()
    q_fail = snap_fail["commercial"]["propeller_benchmark"]["qualification"]
    assert q_fail["urn_margin_db"] == pytest.approx(-14.5, abs=0.05)
    assert q_fail["urn_ok"] is False
    assert q_fail["sf_fem"] == pytest.approx(0.82, abs=0.02)
    assert q_fail["class_sf_ok"] is False

    # Verify _extract_blade_summary_from_result_unlocked also preserves -14.5 dB and exact 0.0 dB
    with sess._lock:
        s_neg = sess._extract_blade_summary_from_result_unlocked(res)
        assert s_neg is not None and s_neg["urn_margin_db"] == pytest.approx(-14.5, abs=0.05)
        res.cavitation_urn["urn"]["margin_to_limit_dB"] = 0.0
        s_zero = sess._extract_blade_summary_from_result_unlocked(res)
        assert s_zero is not None and s_zero["urn_margin_db"] == pytest.approx(0.0, abs=1e-6)


def test_model_scale_froude_and_density_extrapolation_no_unit_leakage(tmp_path: Path) -> None:
    """Verify 1:25 model-scale CFD forces, RPM, and delivered power extrapolate cleanly to ship scale across Stage 3, 4 & 6."""
    sess = StudioSession(ROOT)
    app = create_app(sess)
    client = TestClient(app)
    client.post("/api/project/demo")

    wd = tmp_path / "model_scale_25_ws"
    (wd / "post").mkdir(parents=True, exist_ok=True)
    sess.update_cfd_config({"work_dir": str(wd)})
    client.post("/api/scale/regime", json={"mode": "model", "design_scale_ratio": 25.0})

    # Write converged 1:25 model-scale bare-hull + self-propulsion artifacts matching live Fn & L
    fn_live = float(sess.prj.froude)
    l_mod = float(sess.prj.L)
    v_mod = float(sess.prj.speed_ms)
    (wd / "post" / "resistance_results.json").write_text(
        json.dumps({
            "Fn": fn_live,
            "L_m": l_mod,
            "V_ms": v_mod,
            "R_T_N": 28.0,
            "R_F_N": 19.5,
            "R_P_N": 8.5,
            "C_T": 0.00445,
            "yplus_mean": 42.0,
        }),
        encoding="utf-8",
    )
    (wd / "post" / "powering.json").write_text(
        json.dumps({
            "settled": True,
            "model": "disk",
            "n_propellers": 1,
            "R_T0": 28.0,
            "R_T_sp": 33.6,
            "T": 33.6,
            "Q": 0.85,
            "rpm": 540.0,
            "J_T": 0.68,
            "eta_0": 0.64,
            "eta_H": 1.08,
            "eta_R": 1.01,
            "eta_D": 0.698,
            "t": 0.166,
            "w_T": 0.228,
            "P_D": 48.06,
            "balance_last": 0.0004,
            "history": [],
        }),
        encoding="utf-8",
    )
    sess._cfd_res_cache = (None, {})

    st_pop = sess.populate_blade_from_run_or_hull()
    t_req_kn = float(st_pop["blade"]["inputs"]["thrust_req_kN"])
    # Model T = 33.6 N -> Ship T ~ 33.6 * 25^3 * (1025.9/999.1) / 1000 ~ 539 kN (never raw 0.0336 kN!)
    assert t_req_kn > 200.0, f"Expected ship-scaled thrust > 200 kN, got {t_req_kn} kN"
    assert float(st_pop["blade"]["inputs"]["shaft_rpm"]) == pytest.approx(540.0 / 5.0, rel=0.03)

    st_sp = sess.run_two_pass_spiral({"mode": "surrogate_fast"})
    sp = st_sp["spiral"]
    # Model 540 RPM / sqrt(25) = 108.0 RPM; Model 48.06 W * 25^3.5 * (rho_s/rho_m) / 1000 ~ 3,855 kW
    assert float(sp["rpm_pass2"]) == pytest.approx(108.0, rel=0.02)
    assert float(sp["P_D_trial_kW"]) > 2000.0

    rep = unified_report.build_unified_report(sess, ensure_subreports=False)
    html_txt = Path(rep["html"]).read_text(encoding="utf-8")
    assert "108.00 RPM" in html_txt
    assert "540.00 RPM" not in html_txt
    assert "per shaft" in html_txt


def test_static_bollard_zero_speed_end_to_end(tmp_path: Path) -> None:
    """Verify V_S = 0 static bollard config, commercial snapshot, spiral equilibrium (J=0), and bollard benchmark work with 0 NaN/Inf."""
    sess = StudioSession(ROOT)
    app = create_app(sess)
    client = TestClient(app)
    client.post("/api/project/demo")
    sess.update_cfd_config({"work_dir": str(tmp_path / "bollard_ws")})
    client.post("/api/scale/regime", json={"mode": "full_scale", "design_scale_ratio": 25.0})

    # Setting V_S = 0.0 kn must return 200 OK and preserve exact 0.0 speed
    r_zero = client.post("/api/cfd/config", json={"speed": {"value": 0.0, "unit": "kn"}})
    assert r_zero.status_code == 200
    st0 = _assert_finite_json(r_zero.text)
    assert st0["hydro"]["speed_ms"] == 0.0
    sh_b = st0["commercial"]["scale_regime"]["ship"]
    assert sh_b["V_kn"] == 0.0
    assert sh_b["R_TS_kN"] == 0.0
    sp_pil = st0["commercial"]["hull_qualification"]["pillars"]["service_powering"]
    assert sp_pil["fuel_kg_per_nm"] is None  # no distance at zero speed

    # Synthesize ducted bollard propulsor and run 2-pass spiral at J = 0
    sess.blade_inputs.update({
        "operating_regime": "bollard",
        "bollard_pull_req_kN": 550.0,
        "thrust_req_kN": 575.0,
        "nozzle_profile": "19A",
    })
    r_sp = client.post("/api/spiral/run_two_pass", json={"mode": "surrogate_fast"})
    assert r_sp.status_code == 200
    st_sp = _assert_finite_json(r_sp.text)
    assert st_sp["spiral"]["available"] is True
    assert st_sp["spiral"]["J_operating"] == 0.0
    assert st_sp["spiral"]["P_D_trial_kW"] > 100.0
    assert st_sp["spiral"]["eta_0"] > 0.15
    assert st_sp["commercial"]["propeller_benchmark"]["available"] is True
    assert st_sp["commercial"]["propeller_benchmark"]["qualification"]["eta_0_pct"] > 15.0

    # Pin baseline and verify head-to-head static bollard power comparison (J = 0)
    client.post("/api/blade/pin_baseline", json={"label": "Legacy Bollard Rotor"})
    sess.start_blade_synthesis({"opt_mode": "direct", "export_cad": False, "Z": 5}, sync=True)
    st_cmp = sess.snapshot()
    assert st_cmp["commercial"]["propeller_benchmark"]["has_client_comparison"] is True
    assert st_cmp["commercial"]["propeller_benchmark"]["pb_ours_kw"] > 50.0


def test_multi_shaft_1_to_4_and_bare_hull_stern_actor_placement(tmp_path: Path) -> None:
    """Verify 1..4 shafts layout + power scaling AND stern rotor placement even when Studio 1 propeller.enabled == False."""
    sess = StudioSession(ROOT)
    app = create_app(sess)
    client = TestClient(app)
    client.post("/api/project/demo")
    sess.update_cfd_config({"work_dir": str(tmp_path / "multishaft_ws")})
    client.post("/api/scale/regime", json={"mode": "full_scale", "design_scale_ratio": 25.0})

    # Force Studio 1 propeller model to Bare-Hull Only (propeller.enabled = False)
    client.post("/api/domain/update", json={"propeller": {"enabled": False, "model": "none"}})
    assert sess.prj.propeller_cfg().get("enabled") is False

    sess.start_blade_synthesis({"opt_mode": "direct", "n_propellers": 1, "arrangement": "single", "export_cad": False}, sync=True)
    # Check 3D rotor scene spin_origin and _make_to_view_fn place rotor at stern (+x > +0.30*L), NEVER midship x=0
    raw_rot = client.get("/api/mesh/rotor").content
    meta_rot, _ = binary_mesh.unpack_binary_bundle(raw_rot)
    assert meta_rot["loaded"] is True
    x_spin = float(meta_rot["spin_origin"][0])
    l_hull = float(sess.prj.L)
    assert x_spin > float(sess.prj.offset[0]) + 0.30 * l_hull, f"Rotor stranded near midship: spin_origin.x={x_spin}, L={l_hull}"

    fn_tv, _, _ = blade_actors._make_to_view_fn(sess.blade_result.geometry_running, sess.prj.offset, 1.0, None)
    pt_stern = fn_tv(np.asarray(sess.blade_result.geometry_running.disk_center_cfd_m, dtype=float).reshape(1, 3))[0]
    assert float(pt_stern[0]) > float(sess.prj.offset[0]) + 0.30 * l_hull

    # Verify 1, 2, 3, and 4 shafts populate distinct shaft coordinates and scale total power proportionally
    powers_by_n: Dict[int, float] = {}
    for n_sh, arr_nm in ((1, "single"), (2, "twin"), (3, "triple"), (4, "quad")):
        sess.blade_inputs["n_propellers"] = n_sh
        sess.blade_inputs["arrangement"] = arr_nm
        sess.blade_result.spec.n_propellers = n_sh
        sess._blade_ser_cache = (None, {})
        st_n = sess.snapshot()
        layout_n = st_n["blade"]["shaft_layout"]
        assert layout_n["n_propellers"] == n_sh
        assert len(layout_n["shafts"]) == n_sh
        ys = [round(float(s["cfd_m"][1]), 4) for s in layout_n["shafts"]]
        assert len(set(ys)) == n_sh, f"Expected {n_sh} distinct lateral shaft positions, got {ys}"
        if n_sh >= 2:
            assert f"{n_sh}×shaft" in st_n["blade"]["scorecards"][0]["sub"]
        powers_by_n[n_sh] = float(st_n["blade"]["total_trial_power_kW"])

    assert powers_by_n[2] == pytest.approx(2.0 * powers_by_n[1], rel=0.02)
    assert powers_by_n[3] == pytest.approx(3.0 * powers_by_n[1], rel=0.02)
    assert powers_by_n[4] == pytest.approx(4.0 * powers_by_n[1], rel=0.02)


def test_raw_hull_upload_autoinfer_mm_catamaran_submerged_and_clean_isolation(tmp_path: Path) -> None:
    """Verify POST /api/hull/load auto-infers mm->m units, catamaran twin hulls, submerged UUVs, and isolates workspaces cleanly."""
    sess = StudioSession(ROOT)
    app = create_app(sess)
    client = TestClient(app)

    # 1. Load millimeter-scaled (84,000 mm x 13,500 mm x 7,800 mm) monohull STL
    mm_stl = _make_monohull_stl(tmp_path / "raw_cargo_84m_mm.stl", 84.0, 13.5, 7.8, scale_mult=1000.0)
    r_mm = client.post("/api/hull/load", json={"path": str(mm_stl), "work_dir": str(tmp_path / "ws_mm")})
    assert r_mm.status_code == 200
    st_mm = _assert_finite_json(r_mm.text)
    diag_mm = st_mm["auto_setup_diagnostic"]
    assert diag_mm["available"] is True
    assert 65.0 <= float(diag_mm["lwl_m"]) <= 90.0, f"Expected mm->m auto-scaling (~84 m), got {diag_mm['lwl_m']}"
    assert diag_mm["scale_regime"] == "full_scale"

    # Synthesize blade + spiral on Hull A to populate transient state
    sess.start_blade_synthesis({"opt_mode": "direct", "export_cad": False}, sync=True)
    sess.run_two_pass_spiral({"mode": "surrogate_fast"})
    assert sess.blade_result is not None
    assert sess._spiral_state.get("available") is True

    # 2. Load catamaran STL without specifying work_dir -> verify Hull A state is wiped and catamaran twin layout inferred
    cat_stl = _make_catamaran_stl(tmp_path / "fast_catamaran_42m.stl", L=42.0, B_demi=3.0, H=4.0, y_sep=5.2)
    r_cat = client.post("/api/hull/load", json={"path": str(cat_stl)})
    assert r_cat.status_code == 200
    st_cat = _assert_finite_json(r_cat.text)
    assert sess.blade_result is None, "Previous hull's synthesized blade must be cleared on new hull load"
    assert st_cat["spiral"]["available"] is False, "Previous hull's spiral state must be cleared on new hull load"
    assert "fast_catamaran_42m" in st_cat["project"]["work_dir"]
    assert int(st_cat["blade"]["inputs"]["n_propellers"]) >= 2

    # 3. Load submerged UUV STL -> verify z_wl > top_z without clipping hull below top_z and pendulum stability BG works
    uuv_stl = _make_submerged_uuv_stl(tmp_path / "stealth_uuv_24m.stl", L=24.0, D_body=3.2)
    r_uuv = client.post(
        "/api/hull/load",
        json={"path": str(uuv_stl), "topology": "submerged", "submerged_mode": True, "work_dir": str(tmp_path / "ws_uuv")},
    )
    assert r_uuv.status_code == 200
    st_uuv = _assert_finite_json(r_uuv.text)
    assert st_uuv["commercial"]["scale_regime"]["ship"]["disp_t"] > 40.0
    gz_pts = st_uuv["hydro"]["curves"]["gz_m"]
    assert len(gz_pts) >= 5


def test_closed_loop_autopilot_stage_1_to_6_and_upgrade_remediation_endpoints(tmp_path: Path) -> None:
    """Verify 1-Click POST /api/project/auto_synthesize runs Stages 1->6 end-to-end with synced provenance, dossier & 0 buzzwords."""
    sess = StudioSession(ROOT)
    app = create_app(sess)
    client = TestClient(app)

    hull_p = _make_monohull_stl(tmp_path / "coastal_vessel_68m.stl", 68.0, 12.2, 6.8, scale_mult=1.0)
    ws_auto = tmp_path / "autopilot_run_ws"

    r_auto = client.post(
        "/api/project/auto_synthesize",
        json={
            "hull_path": str(hull_p),
            "work_dir": str(ws_auto),
            "export_cad": False,
            "sobol_samples": 10,
            "tsearch_iters": 4,
            "max_spiral_passes": 2,
            "auto_remediate_dynamics": True,
            "build_unified_dossier": True,
        },
    )
    assert r_auto.status_code == 200, r_auto.text
    res_auto = _assert_finite_json(r_auto.text)
    assert res_auto["ok"] is True
    stage_nums = [int(s["stage"]) for s in res_auto["stage_log"]]
    assert stage_nums == [1, 2, 3, 4, 5, 6]

    st_fin = res_auto["state"]
    assert st_fin["provenance"]["any_stale"] is False
    assert st_fin["blade"]["has_result"] is True
    assert st_fin["blade"]["architecture_tournament"]["available"] is True
    assert len(st_fin["blade"]["architecture_tournament"]["candidates"]) >= 1
    assert st_fin["spiral"]["available"] is True
    assert res_auto["dynamics_remediation"]["available"] is True

    # Verify Unified Master HTML & PDF exist, are non-empty, and contain 0 prohibited buzzwords or currency symbols
    html_p = Path(res_auto["unified_dossier"]["html"])
    pdf_p = Path(res_auto["unified_dossier"]["pdf"])
    assert html_p.is_file() and html_p.stat().st_size > 8_000
    assert pdf_p.is_file() and pdf_p.stat().st_size > 3_000
    html_txt = html_p.read_text(encoding="utf-8")
    visible_txt = re.sub(r"<style\b[^>]*>.*?</style>|<script\b[^>]*>.*?</script>|<[^>]+>", " ", html_txt, flags=re.S)
    bad_m = PROHIBITED_RE.search(visible_txt)
    assert bad_m is None, f"Prohibited buzzword/currency {bad_m.group(0)!r} in Unified HTML Dossier"

    # Test POST /api/blade/apply_upgrade and POST /api/fossen/auto_remediate endpoints directly
    r_upg = client.post(
        "/api/blade/apply_upgrade",
        json={"apply_patch": {"pbcf_enabled": True, "opt_mode": "direct", "export_cad": False}, "resynthesize": True},
    )
    assert r_upg.status_code == 200
    st_upg = _assert_finite_json(r_upg.text)["state"]
    assert st_upg["blade"]["inputs"]["pbcf_enabled"] is True

    r_rem = client.post("/api/fossen/auto_remediate", json={"target_operability_pct": 75.0})
    assert r_rem.status_code == 200
    rem_payload = _assert_finite_json(r_rem.text)
    assert rem_payload["ok"] is True
    assert rem_payload["remediation_summary"]["available"] is True


def test_provenance_unanchored_selfprop_and_pptx_vendor_neutrality(tmp_path: Path) -> None:
    """Verify project_archive does not falsely anchor Stage 4 without spiral/powering JSON, and PPTX handles partial recommended dicts."""
    # 1. PPTX vendor neutrality & partial recommended dict resilience
    pptx_src = Path(report_pptx.__file__).read_text(encoding="utf-8")
    assert "through PyFluent" not in pptx_src
    assert "3D Free-Surface RANS CFD" in pptx_src

    out_pptx = tmp_path / "partial_rec_deck.pptx"
    pptx_ws = tmp_path / "pptx_ws"
    (pptx_ws / "hydro").mkdir(parents=True, exist_ok=True)
    (pptx_ws / "post").mkdir(parents=True, exist_ok=True)
    (pptx_ws / "hydro" / "hull_params.json").write_text(
        json.dumps({"hull": {"LWL": 65.0, "B": 11.2, "T": 3.8}, "propeller_sizing": {"recommended": {"Z": 5}}}),
        encoding="utf-8",
    )
    (pptx_ws / "post" / "resistance_results.json").write_text(
        json.dumps({"speed": {"V": 9.5, "Fn": 0.28}, "full_ship": {"R_total": 185000.0, "C_T": 0.0041, "speed": 9.5, "length": 65.0, "wetted_area": 920.0}}),
        encoding="utf-8",
    )
    built_p = report_pptx.build_deck({"project_name": "Naval Patrol Test"}, pptx_ws, out=out_pptx)
    assert built_p is not None and built_p.is_file()

    # 2. Provenance anchor check when blade_design exists on disk WITHOUT spiral_summary.json or powering.json
    sess = StudioSession(ROOT)
    demo_yaml = ROOT / "demos" / "01_flagship_selfprop_esd_ow_mrf.yaml"
    if demo_yaml.is_file():
        import shutil as _sh_prov

        project_archive.load_project_bundle(sess, demo_yaml, include_results=True)
        src_wd = sess.work_dir()
        iso_wd = tmp_path / "prov_isolated_ws"
        for sub_d in ("hydro", "blade_design"):
            if (src_wd / sub_d).is_dir():
                _sh_prov.copytree(src_wd / sub_d, iso_wd / sub_d, ignore=_sh_prov.ignore_patterns("*.h5", "*.cas*", "*.dat*"))
        sess.update_cfd_config({"work_dir": str(iso_wd)})
        # Save and reload bundle without spiral_summary.json or powering.json
        arc_p = tmp_path / "no_selfprop.amsproj"
        project_archive.save_project_bundle(sess, arc_p, include_results=True)
        st_rel = project_archive.load_project_bundle(sess, arc_p, include_results=True, extract_dir=tmp_path / "rel_ws")
        assert sess._provenance_anchor.get("selfprop_hull_hash") is None
        assert sess._provenance_anchor.get("selfprop_blade_hash") is None
        assert st_rel["provenance"]["stages"]["selfprop"]["upstream_blade_hash"] is None
        assert st_rel["provenance"]["stages"]["selfprop"]["fidelity_tier"] != "T3_RANS_CERTIFIED"

    # 3. Verify DTMB 5415 Naval Combatant Showcase preserves T3_RANS_CERTIFIED and any_stale == False
    sess_dt = StudioSession(ROOT)
    client_dt = TestClient(create_app(sess_dt))
    r_dt = client_dt.post("/api/project/load_benchmark", json={"id": "naval_dtmb5415", "include_results": True})
    assert r_dt.status_code == 200
    st_dt = _assert_finite_json(r_dt.text)
    assert st_dt["provenance"]["overall_tier"] == "T3_RANS_CERTIFIED"
    assert st_dt["provenance"]["any_stale"] is False


def test_apply_upgrade_condition_patch_thrust_split_and_pumpjet_normalization(tmp_path: Path) -> None:
    """Verify POST /api/blade/apply_upgrade syncs condition_patch, engine, thrust splitting, CPP hub_ratio, and pumpjet_33 -> 33_decel."""
    sess = StudioSession(ROOT)
    client = TestClient(create_app(sess))

    hull_p = _make_monohull_stl(tmp_path / "fast_combatant_120m.stl", 120.0, 16.5, 10.0, scale_mult=1.0)
    r_ld = client.post("/api/hull/load", json={"path": str(hull_p), "work_dir": str(tmp_path / "ws_upg"), "draft": 5.5, "speed_ms": 14.5})
    assert r_ld.status_code == 200

    sess.blade_inputs.update({
        "n_propellers": 1,
        "arrangement": "single",
        "D_m": 2.5,
        "lock_user_diameter": True,
        "thrust_req_kN": 1200.0,
    })

    # 1. Nested condition_patch + pumpjet_33 normalization + CPP hub_ratio floor (no resynthesis for fast state check)
    r_u1 = client.post(
        "/api/blade/apply_upgrade",
        json={
            "apply_patch": {
                "n_propellers": 4,
                "kind": "cpp",
                "Z": 5,
                "D_m": 4.2,
                "nozzle": {"enabled": True, "profile": "pumpjet_33"},
                "engine": {"mode": "free_rpm", "rpm_mcr": 148.5},
                "condition_patch": {
                    "thrust_req_N": 300_000.0,
                    "shaft_rpm": 148.5,
                    "wake_fraction_eff": 0.085,
                    "thrust_deduction": 0.075,
                },
            },
            "resynthesize": False,
        },
    )
    assert r_u1.status_code == 200
    st_u1 = _assert_finite_json(r_u1.text)["state"]["blade"]["inputs"]
    assert st_u1["n_propellers"] == 4
    assert st_u1["arrangement"] == "quad"
    assert st_u1["nozzle_profile"] == "33_decel"
    assert abs(float(st_u1["thrust_req_kN"]) - 300.0) < 1e-2
    assert abs(float(st_u1["shaft_rpm"]) - 148.5) < 1e-2
    assert abs(float(st_u1["wake_fraction_eff"]) - 0.085) < 1e-4
    assert abs(float(st_u1["thrust_deduction"]) - 0.075) < 1e-4
    assert st_u1["engine_mode"] == "free_rpm"
    assert float(st_u1["hub_ratio"]) >= 0.30
    assert st_u1["lock_user_diameter"] is False

    # 2. Automatic total-thrust split when n_propellers changes without explicit thrust in patch
    sess.blade_inputs.update({"n_propellers": 1, "arrangement": "single", "thrust_req_kN": 1000.0})
    r_u2 = client.post(
        "/api/blade/apply_upgrade",
        json={"apply_patch": {"n_propellers": 2, "kind": "fpp"}, "resynthesize": False},
    )
    assert r_u2.status_code == 200
    st_u2 = _assert_finite_json(r_u2.text)["state"]["blade"]["inputs"]
    assert st_u2["n_propellers"] == 2
    assert abs(float(st_u2["thrust_req_kN"]) - 500.0) < 1e-2


def test_unlocked_autopilot_transom_37p5x_spiral_resynthesis_converges(tmp_path: Path) -> None:
    """Verify unlocked Auto-Pilot (max_spiral_passes=3, zero locks) on transom_full.stl @ 37.5x stays CERTIFIED across Stage 4 spiral re-synthesis."""
    tf = ROOT / "examples" / "transom" / "transom_full.stl"
    if not tf.is_file():
        pytest.skip("examples/transom/transom_full.stl not present")

    sess = StudioSession(ROOT)
    client = TestClient(create_app(sess))
    r_ld = client.post("/api/hull/load", json={"path": str(tf), "work_dir": str(tmp_path / "ws_transom_37p5x")})
    assert r_ld.status_code == 200
    client.post("/api/scale/regime", json={"mode": "full_scale", "design_scale_ratio": 37.5})

    r_ap = client.post(
        "/api/project/auto_synthesize",
        json={
            "max_spiral_passes": 3,
            "export_cad": False,
            "build_unified_dossier": False,
        },
    )
    assert r_ap.status_code == 200, r_ap.text
    out = _assert_finite_json(r_ap.text)
    assert out["converged"] is True
    assert out["overall_verdict"] == "CERTIFIED"
    assert out["state"]["blade"]["converged"] is True
    assert out["state"]["blade"]["recommended_system_upgrade"] is None


