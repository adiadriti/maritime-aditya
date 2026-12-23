"""Focused automated contracts for M1-M5 UI/UX overhaul, M5 narrow sync, help parity, and provenance."""

from __future__ import annotations

import copy
import math
import re
import shutil
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from hullres_api import help_catalog, project_archive
from hullres_api.server import create_app
from hullres_api.session import ROOT, StudioSession


def _make_isolated_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StudioSession:
    (tmp_path / "config.yaml").write_bytes((ROOT / "config.yaml").read_bytes())
    monkeypatch.setattr(
        StudioSession,
        "refresh_hardware_cache",
        lambda s: {"gpu": {}, "ansys_installations": [], "cpu_count": 2},
    )
    sess = StudioSession(tmp_path)
    hull_dst = tmp_path / "wigley_half.step"
    shutil.copyfile(ROOT / "examples" / "wigley" / "wigley_half.step", hull_dst)
    sess.prj.load_hull(hull_dst, preserve_config=True)
    return sess


def test_m5_narrow_propeller_inflow_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sess = _make_isolated_session(tmp_path, monkeypatch)
    sess.prj.set_propeller(enabled=True, arrangement="single", model="disk")
    sess._blade_inflows_customized = False

    calls: list[bool] = []
    orig_refresh = sess._fast_refresh_blade_inflows_unlocked

    def spy_refresh(*, geometry_changed: bool = False) -> None:
        calls.append(bool(geometry_changed))
        orig_refresh(geometry_changed=geometry_changed)

    monkeypatch.setattr(sess, "_fast_refresh_blade_inflows_unlocked", spy_refresh)

    # 1. Non-geometry propeller metadata / arrangement passthroughs must NOT overwrite blade inflows
    before_inputs = copy.deepcopy(sess.blade_inputs)
    sess.update_domain_and_mesh({"propeller": {"arrangement": "single"}})
    sess.update_domain_and_mesh({"propeller": {"model": "mrf_blade"}})
    sess.update_domain_and_mesh({"propeller": {"coupling_scheme": "body_force"}})
    sess.update_domain_and_mesh({"propeller": {"open_water": {"source": "custom_table"}}})
    assert calls == []
    assert sess.blade_inputs["wake_fraction_eff"] == before_inputs["wake_fraction_eff"]

    # 2. Disabling propeller must NOT trigger geometry_changed inflow refresh
    sess.update_domain_and_mesh({"propeller": {"enabled": False}})
    assert calls == []

    # Re-enable without changing x/y/z/diameter -> still no geometry_changed refresh
    sess.update_domain_and_mesh({"propeller": {"enabled": True}})
    assert calls == []

    # 3. Real diameter delta DOES trigger geometry_changed=True refresh when uncustomized
    d0 = float(sess.prj.propeller_cfg().get("diameter") or 0.25)
    sess.update_domain_and_mesh({"propeller": {"diameter": d0 * 1.15}})
    assert calls == [True]

    # 4. Real x position delta DOES trigger geometry_changed=True refresh
    x0 = float(sess.prj.propeller_cfg().get("x") or 0.0)
    sess.update_domain_and_mesh({"propeller": {"x": x0 - 0.04}})
    assert calls == [True, True]

    # 5. reset_auto=True DOES trigger geometry_changed=True refresh
    sess.update_domain_and_mesh({"propeller": {"reset_auto": True}})
    assert calls == [True, True, True]

    # 6. Once _blade_inflows_customized=True, even real diameter deltas must NOT overwrite blade inflows
    sess._blade_inflows_customized = True
    sess.blade_inputs["wake_fraction_eff"] = 0.321
    d1 = float(sess.prj.propeller_cfg().get("diameter") or 0.25)
    sess.update_domain_and_mesh({"propeller": {"diameter": d1 * 1.25}})
    assert calls == [True, True, True]
    assert sess.blade_inputs["wake_fraction_eff"] == pytest.approx(0.321)


def test_help_catalog_stage5_alignment_and_topic_parity() -> None:
    cat = help_catalog.build_help_catalog_static()
    topics = {t["id"]: t for t in cat["topics"]}

    assert help_catalog.STUDIO_DEFAULT_GROUPS["dynamics"][0] == "5 · Dynamics & Seakeeping"
    assert help_catalog.STUDIO_OVERVIEW_TOPIC["dynamics"] == "s5_stanag_shol_twin_mmg"

    for tid in (
        "s2_fossen_maneuvering",
        "s2_crash_stop_4q",
        "s2_ilos_autopilot_replay",
        "s2_seakeeping_polar_360",
        "s5_stanag_shol_twin_mmg",
    ):
        assert tid in topics, f"Missing Stage 5 help topic: {tid}"
        t = topics[tid]
        assert t["group"] == "5 · Dynamics & Seakeeping"
        assert "Stage 5" in str(t.get("where") or ""), f"{tid} 'where' must cite Stage 5: {t.get('where')}"
        assert "Stage 2 · Tow Tank" not in str(t.get("where") or "")

    # Parity between frontend navigation.ts helpTopicId entries and backend help_catalog
    nav_text = (ROOT / "hullres_desktop" / "src" / "navigation.ts").read_text(encoding="utf-8")
    nav_topic_ids = set(re.findall(r'helpTopicId:\s*"([^"]+)"', nav_text))
    assert nav_topic_ids, "Expected helpTopicId declarations in navigation.ts"
    missing_nav = sorted(tid for tid in nav_topic_ids if tid not in topics)
    assert missing_nav == [], f"navigation.ts references unknown help topics: {missing_nav}"

    missing_overview = sorted(tid for tid in help_catalog.STUDIO_OVERVIEW_TOPIC.values() if tid not in topics)
    assert missing_overview == []

    # Live /api/help response returns the same Stage 5 alignment
    client = TestClient(create_app(StudioSession(ROOT)))
    resp = client.get("/api/help")
    assert resp.status_code == 200
    payload = resp.json()
    api_ids = {t["id"] for t in payload["topics"]}
    assert nav_topic_ids.issubset(api_ids)


def test_flow_domain_bounds_nonzero_and_update_on_preset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sess = _make_isolated_session(tmp_path, monkeypatch)
    snap0 = sess.snapshot()
    ov0 = snap0["scene_overlays"]
    cfd0 = ov0["domain_cfd"]
    mod0 = ov0["domain_model"]

    for k in ("x_in", "x_out", "y_min", "y_max", "z_bottom", "z_top"):
        assert math.isfinite(float(cfd0[k])), f"Non-finite domain_cfd.{k}"
    assert float(cfd0["x_out"]) > float(cfd0["x_in"])
    assert float(cfd0["x_out"]) - float(cfd0["x_in"]) > 1.0
    assert float(cfd0["z_top"]) > float(cfd0["z_bottom"])
    assert float(mod0["x_max"]) > float(mod0["x_min"])
    assert float(mod0["z_max"]) > float(mod0["z_min"])

    snap_ittc = sess.update_domain_and_mesh({"domain_preset": "ittc"})
    cfd_ittc = snap_ittc["scene_overlays"]["domain_cfd"]
    assert float(cfd_ittc["x_out"]) - float(cfd_ittc["x_in"]) > float(cfd0["x_out"]) - float(cfd0["x_in"])


def test_provenance_and_certified_signoff_preservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Copy lightweight naval demo artifacts into tmp_path so repo runs/ is never mutated
    monkeypatch.setattr(
        StudioSession,
        "refresh_hardware_cache",
        lambda s: {"gpu": {}, "ansys_installations": [], "cpu_count": 2},
    )
    sess = StudioSession(ROOT)
    snap = project_archive.load_project_bundle(
        sess,
        ROOT / "demos" / "00_naval_dtmb5415_combatant_cpp.yaml",
        include_results=True,
    )

    assert snap["cfd_results"]["available"] is True
    assert snap["cfd_results"]["verified"] is True
    assert snap["provenance"]["any_stale"] is False
    assert snap["provenance"]["overall_tier"] == "T3_RANS_CERTIFIED"
    assert snap["blade"]["status_pill"] in ("RANS SIGNED OFF", "CERTIFIED")
    assert snap["blade"]["converged"] is True

    # Non-zero computed bounds on DTMB 5415 (142 m full scale)
    dom_cfd = snap["scene_overlays"]["domain_cfd"]
    assert float(dom_cfd["x_out"]) - float(dom_cfd["x_in"]) > 100.0
    assert float(dom_cfd["y_max"]) - float(dom_cfd["y_min"]) > 100.0

    # Mutate draft -> provenance flips downstream stale while preserving historical signoff metadata cleanly
    stale_snap = sess.update_hydro({"draft": float(sess.prj.draft) + 0.5})
    assert stale_snap["provenance"]["any_stale"] is True
    assert stale_snap["cfd_results"]["verified"] is False
    assert stale_snap["cfd_results"]["evidence_status"] == "inputs_changed"
    assert stale_snap["blade"]["status_pill"] in ("RANS SIGNED OFF", "CERTIFIED")


def test_undo_apply_config_yaml_restores_draft_and_clean_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        StudioSession,
        "refresh_hardware_cache",
        lambda s: {"gpu": {}, "ansys_installations": [], "cpu_count": 2},
    )
    sess = StudioSession(ROOT)
    snap0 = project_archive.load_project_bundle(
        sess,
        ROOT / "demos" / "00_naval_dtmb5415_combatant_cpp.yaml",
        include_results=True,
    )
    assert snap0["hydro"]["draft"] == pytest.approx(6.15, abs=1e-2)
    assert snap0["project"]["dirty"] is False
    assert snap0["provenance"]["any_stale"] is False
    yaml0 = sess.get_config_yaml()
    # Emulate browser V8 JSON.stringify stripping trailing .0 from whole-number floats (20.0 -> 20, 0.0 -> 0)
    json0 = re.sub(r"(-?\d+)\.0(?=[,\}\]])", r"\1", __import__("json").dumps(snap0["project"]["cfg"]))

    snap_edited = sess.update_hydro({"draft": 6.2, "waterline_mode": "draft"})
    assert snap_edited["hydro"]["draft"] == pytest.approx(6.2, abs=1e-3)
    assert snap_edited["project"]["dirty"] is True
    assert snap_edited["provenance"]["any_stale"] is True

    # Test exact React UI JSON snapshot undo payload (scientific floats like 3e-05, 1e-08)
    snap_undone_json = sess.apply_config_yaml(json0, mark_dirty=False)
    assert snap_undone_json["hydro"]["draft"] == pytest.approx(6.15, abs=1e-2)
    assert snap_undone_json["project"]["dirty"] is False
    assert snap_undone_json["provenance"]["any_stale"] is False
    assert snap_undone_json["cfd_results"]["verified"] is True
    assert isinstance(snap_undone_json["project"]["cfg"]["powering"]["blade_roughness"], float)

    # Also test raw YAML undo round-trip
    sess.update_hydro({"draft": 6.25, "waterline_mode": "draft"})
    snap_undone = sess.apply_config_yaml(yaml0, mark_dirty=False)
    assert snap_undone["hydro"]["draft"] == pytest.approx(6.15, abs=1e-2)
    assert snap_undone["project"]["dirty"] is False
    assert snap_undone["provenance"]["any_stale"] is False
    assert snap_undone["cfd_results"]["verified"] is True


def test_unit_only_speed_switch_preserves_provenance_and_setup_check_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        StudioSession,
        "refresh_hardware_cache",
        lambda s: {"gpu": {}, "ansys_installations": [], "cpu_count": 2},
    )
    sess = StudioSession(ROOT)
    snap0 = project_archive.load_project_bundle(
        sess,
        ROOT / "demos" / "00_naval_dtmb5415_combatant_cpp.yaml",
        include_results=True,
    )
    v0 = float(snap0["hydro"]["speed_ms"])

    for unit_code in ("m/s", "fn", "kn"):
        snap_u = sess.update_cfd_config({"speed": {"unit": unit_code}})
        assert float(snap_u["hydro"]["speed_ms"]) == pytest.approx(v0, rel=1e-4)
        assert snap_u["project"]["dirty"] is False
        assert snap_u["provenance"]["any_stale"] is False
        assert snap_u["cfd_results"]["verified"] is True

    checks_res = sess.run_setup_checks()
    depth_checks = [
        c
        for c in checks_res["checks"]
        if "depth" in str(c.get("title", "")).lower() or "depth" in str(c.get("detail", "")).lower()
    ]
    assert any(c.get("field") == "domain.depth_T" and c.get("subject") == "flow_domain" for c in depth_checks)


def test_dossier_html_preview_and_export_scope_screening_verdicts() -> None:
    from hullres_api import unified_report

    demo_dossier = ROOT / "runs" / "naval_dtmb5415_demo" / "blade_design" / "propeller_dossier.html"
    assert demo_dossier.is_file()
    disk_before = demo_dossier.read_bytes()

    exported_html = unified_report.make_html_self_contained(demo_dossier).decode("utf-8")
    assert "5-GATE SCREENING PASS (BEM+FEM)" in exported_html
    assert "Automated BEM/FEM screening status" in exported_html
    assert "Overall classification review status" not in exported_html
    assert ">● CERTIFIED<" not in exported_html
    assert demo_dossier.read_bytes() == disk_before


def test_r1_no_guided_wizard_or_ribbon_triggers() -> None:
    src_root = ROOT / "hullres_desktop" / "src"
    assert not (src_root / "components" / "GuidedWizard.tsx").exists()

    for rel in ("App.tsx", "components/TopBar.tsx", "components/Workbench.tsx"):
        txt = (src_root / rel).read_text(encoding="utf-8")
        for forbidden in (
            "GuidedWizard",
            "wizardOpen",
            "onToggleWizard",
            "Step-by-Step Guide Ribbon",
            "Causal ITTC Pipeline",
            "Guided setup",
            'getItem("adriti_wizard_open")',
            'setItem("adriti_wizard_open"',
        ):
            assert forbidden not in txt, f"Found removed R1 token {forbidden!r} in {rel}"

    for ts_file in src_root.rglob("*.ts*"):
        txt = ts_file.read_text(encoding="utf-8")
        assert "propulsion studio" not in txt.lower(), f"Forbidden branding in {ts_file}"


def test_naval_demo_and_commercial_scale_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    import yaml
    from hullres_api import commercial_benchmarks

    naval_yaml = yaml.safe_load((ROOT / "demos" / "00_naval_dtmb5415_combatant_cpp.yaml").read_text(encoding="utf-8"))
    assert naval_yaml["speed"]["at_scale"] == "ship"

    monkeypatch.setattr(
        StudioSession,
        "refresh_hardware_cache",
        lambda s: {"gpu": {}, "ansys_installations": [], "cpu_count": 2},
    )
    sess = StudioSession(ROOT)
    snap = project_archive.load_project_bundle(
        sess,
        ROOT / "demos" / "00_naval_dtmb5415_combatant_cpp.yaml",
        include_results=True,
    )
    assert snap["commercial"]["scale_regime"]["mode"] == "full_scale"
    assert snap["commercial"]["scale_regime"]["effective_speed_at_scale"] == "ship"
    assert snap["project"]["cfg"]["speed"]["at_scale"] == "ship"

    # Even if cfg.speed.at_scale is temporarily stale ("model") on a 1:1 full-scale ship,
    # build_commercial_and_scale_snapshot aligns it to "ship".
    sess.prj.cfg["speed"]["at_scale"] = "model"
    comm_snap = commercial_benchmarks.build_commercial_and_scale_snapshot(
        sess, snap["cfd_results"], snap["blade"]
    )
    assert comm_snap["scale_regime"]["effective_speed_at_scale"] == "ship"
    assert sess.prj.cfg["speed"]["at_scale"] == "ship"


def test_unit_only_speed_switch_preserves_hashes_and_hydro_modes_undo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        StudioSession,
        "refresh_hardware_cache",
        lambda s: {"gpu": {}, "ansys_installations": [], "cpu_count": 2},
    )
    sess = StudioSession(ROOT)
    snap0 = project_archive.load_project_bundle(
        sess,
        ROOT / "demos" / "00_naval_dtmb5415_combatant_cpp.yaml",
        include_results=True,
    )
    sp0 = copy.deepcopy(snap0["project"]["cfg"]["speed"])
    hashes0 = {k: v["hash"] for k, v in snap0["provenance"]["stages"].items()}
    v0 = float(snap0["hydro"]["speed_ms"])
    fn0 = float(sess.prj.froude)

    for unit_code in ("m/s", "Fn", "kn"):
        snap_u = sess.update_cfd_config({"speed": {"unit": unit_code}})
        assert snap_u["cfd_extras"]["speed_unit"] == unit_code
        assert snap_u["project"]["dirty"] is False
        assert snap_u["provenance"]["any_stale"] is False
        assert float(snap_u["hydro"]["speed_ms"]) == pytest.approx(v0, rel=1e-12)
        assert float(sess.prj.froude) == pytest.approx(fn0, rel=1e-12)
        assert snap_u["project"]["cfg"]["speed"]["speed_knots"] == sp0["speed_knots"]
        assert snap_u["project"]["cfg"]["speed"]["speed_ms"] == sp0["speed_ms"]
        hashes_u = {k: v["hash"] for k, v in snap_u["provenance"]["stages"].items()}
        assert hashes_u == hashes0

    # Unit-only update with explicit {"unit": "m/s", "value": None} must also update unit without invalidation
    snap_u_null = sess.update_cfd_config({"speed": {"unit": "m/s", "value": None}})
    assert snap_u_null["cfd_extras"]["speed_unit"] == "m/s"
    assert snap_u_null["project"]["dirty"] is False
    assert snap_u_null["provenance"]["any_stale"] is False
    assert {k: v["hash"] for k, v in snap_u_null["provenance"]["stages"].items()} == hashes0
    sess.update_cfd_config({"speed": {"unit": "kn", "value": None}})

    # Hydrostatics mode round-trip via apply_config_yaml: draft -> displacement -> Undo to draft
    yaml_draft = sess.get_config_yaml()
    disp_target = (float(sess.prj.hyd.DISP) / 1000.0) * 1.04
    snap_disp = sess.update_hydro({"displacement_t": disp_target})
    assert snap_disp["project"]["cfg"]["waterline"]["mode"] == "displacement"
    assert snap_disp["hydro"]["draft"] > float(snap0["hydro"]["draft"]) + 0.05

    # Also verify displacement -> z_wl clears mutually-exclusive keys and round-trips via get_config_yaml/apply_config_yaml
    yaml_disp = sess.get_config_yaml()
    snap_zwl = sess.update_hydro({"waterline_mode": "z_wl", "waterline_z": float(sess.prj.z_wl) - 0.15})
    assert snap_zwl["project"]["cfg"]["waterline"]["mode"] == "z_wl"
    assert snap_zwl["project"]["cfg"]["waterline"].get("displacement_t") is None
    assert snap_zwl["project"]["cfg"]["waterline"].get("draft_ap") is None
    yaml_zwl = sess.get_config_yaml()
    snap_zwl_rt = sess.apply_config_yaml(yaml_zwl, mark_dirty=False)
    assert snap_zwl_rt["project"]["cfg"]["waterline"]["mode"] == "z_wl"
    assert snap_zwl_rt["hydro"]["draft"] == pytest.approx(float(snap_zwl["hydro"]["draft"]), abs=1e-3)
    snap_disp_rt = sess.apply_config_yaml(yaml_disp, mark_dirty=False)
    assert snap_disp_rt["project"]["cfg"]["waterline"]["mode"] == "displacement"
    assert snap_disp_rt["hydro"]["draft"] == pytest.approx(float(snap_disp["hydro"]["draft"]), abs=1e-2)

    # Verify ap_fp -> draft Undo via apply_config_yaml clears ap_fp cleanly
    snap_apfp = sess.update_hydro({"draft_ap": 6.1, "draft_fp": 6.3, "lpp": 142.0})
    assert sess.prj.ap_fp is not None
    assert snap_apfp["project"]["cfg"]["waterline"]["mode"] == "ap_fp"
    snap_restored = sess.apply_config_yaml(yaml_draft, mark_dirty=False)
    assert sess.prj.ap_fp is None
    assert snap_restored["project"]["cfg"]["waterline"].get("mode") != "ap_fp"
    assert snap_restored["project"]["cfg"]["waterline"].get("draft_ap") is None
    assert snap_restored["project"]["cfg"]["waterline"].get("draft_fp") is None
    assert snap_restored["hydro"]["draft"] == pytest.approx(6.15, abs=1e-2)
    assert snap_restored["project"]["cfg"]["waterline"].get("displacement_t") is None
    assert snap_restored["project"]["dirty"] is False


def test_propulsor_dossier_screening_wording_and_header_strip(tmp_path: Path) -> None:
    from hullres.blade import design_propeller
    from hullres_api import unified_report

    res = design_propeller(
        {
            "auto_select_architecture": False,
            "kind": "cpp",
            "Z": 5,
            "D_m": 5.14,
            "lock_user_diameter": True,
            "n_propellers": 2,
            "hull_LWL_m": 142.0,
            "hull_BWL_m": 19.06,
            "hull_T_m": 6.15,
            "conditions": [{
                "ship_speed_ms": 10.2889,
                "thrust_req_N": 267_930.0,
                "shaft_rpm": 108.4,
                "wake_fraction_eff": 0.06,
                "shaft_immersion_m": 5.07,
            }],
        },
        out_dir=tmp_path / "prop_dossier",
        export_cad=False,
        write_dossier=True,
        max_coupled_iters=2,
    )
    html_txt = Path(res.cad_files["html"]).read_text(encoding="utf-8")
    assert "5-GATE SCREENING PASS (BEM+FEM)" in html_txt or "CHECK REQUIRED" in html_txt
    assert ">● CERTIFIED<" not in html_txt
    assert "Classification Sign-Off Matrix" not in html_txt
    assert "Classification Verification Matrix" not in html_txt
    assert "certification gates" not in html_txt.lower()
    assert "for classification society submittal" not in html_txt
    assert "Automated BEM/FEM Multi-Physics Screening Matrix (Not Formal Class Approval)" in html_txt
    assert "6 · ITTC 7.5-03-03-01, ISO 484 &amp; Automated BEM/FEM Multi-Physics Screening Matrix" in html_txt
    assert 'data-testid="propulsor-dossier-header-strip"' in html_txt
    assert "D = 5.140 m" in html_txt and "Z = 5" in html_txt
    assert "Scale Regime:" in html_txt and "Generated:" in html_txt

    # scope_screening_html must also neutralize legacy CERTIFIED badges and pills
    legacy = (
        '<div class="status-badge certified">● CERTIFIED</div>'
        '<span class="pill pass">CERTIFIED</span>'
        '<p>Overall classification review status: CERTIFIED.</p>'
        '<h3>Table 6.2 — Formal Classification &amp; Multi-Physics Sign-Off Matrix</h3>'
    )
    scoped = unified_report.scope_screening_html(legacy)
    assert "CERTIFIED" not in scoped
    assert "5-GATE SCREENING PASS (BEM+FEM)" in scoped
    assert "Automated BEM/FEM Multi-Physics Screening Matrix (Not Formal Class Approval)" in scoped


def test_study_report_empty_done_r_and_scoping(tmp_path: Path) -> None:
    from hullres import study_report

    sdir_empty = tmp_path / "study_empty"
    sdir_empty.mkdir(parents=True, exist_ok=True)
    study_empty = {
        "id": "st_empty_01",
        "name": "Pending Speed Matrix",
        "kind": "speeds",
        "run": "single",
        "unit": "kn",
        "base_cfg": {"project_name": "naval_dtmb5415_combatant_cpp"},
    }
    rows_empty = [
        {"n": 1, "label": "14 kn", "state": "pending", "speed": 7.202},
        {"n": 2, "label": "20 kn", "state": "pending", "speed": 10.289},
    ]
    out_empty = study_report.html(sdir_empty, study_empty, rows_empty, sdir_empty / "study_report.html", plotlyjs="cdn")
    txt_empty = out_empty.read_text(encoding="utf-8")
    assert 'data-testid="study-empty-runs-notice"' in txt_empty
    assert "st_empty_01" in txt_empty
    assert "Pending Speed Matrix" in txt_empty
    assert "0 of 2" in txt_empty
    assert "Ship Power Transmission" not in txt_empty
    assert "100.00" not in txt_empty

    pdf_empty = study_report.pdf(sdir_empty, study_empty, rows_empty, sdir_empty / "study_report.pdf", None)
    assert pdf_empty is not None and pdf_empty.is_file()


def test_help_catalog_no_guided_setup_references() -> None:
    cat = help_catalog.build_help_catalog_static()
    blob = __import__("json").dumps(cat, ensure_ascii=False)
    for stale in (
        "Guided setup",
        "Guide Ribbon",
        "Guided Onboarding Wizard",
        "Wizard Toggle Button",
        "Guided Wizard Step",
    ):
        assert stale.lower() not in blob.lower(), f"Stale R1 wizard text found in help_catalog: {stale!r}"
