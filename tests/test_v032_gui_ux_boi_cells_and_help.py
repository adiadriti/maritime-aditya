"""
test_v032_gui_ux_boi_cells_and_help.py — Automated Regression Suite for Adriti Maritime Studio v0.32.0:
1. Unified Engineering Help, Card-Item Dictionary & Live Workstation Requirements API (/api/help)
2. Calibrated Poly-Hexcore Cell Budget, RAM, RTX GPU VRAM & 3-Grid GCI Estimation
3. Sectional Area Curve A_x(x/LWL) & Dedicated Displacement [kg / t] Waterline Mode
4. Inline BOI Rename & Model-Space Kelvin Wedge Apex / Z-Range Updates
5. Live 3D Incident Wave Preview Metadata, 2D Cylindrical Foil Section Stack & Recent-Projects Hygiene
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import hullres
import hullres_api
from hullres_api.server import create_app
from hullres_api.session import ROOT, StudioSession


def _make_client() -> TestClient:
    sess = StudioSession(ROOT)
    app = create_app(sess)
    return TestClient(app)


def test_version_bump_032() -> None:
    v_core = tuple(int(x) for x in hullres.__version__.split(".")[:2])
    v_api = tuple(int(x) for x in hullres_api.__version__.split(".")[:2])
    assert v_core >= (0, 39)
    assert v_api >= (0, 39)
    assert hullres.__version__ == "0.40.0"
    assert hullres_api.__version__ == "0.40.0"


def test_help_catalog_and_live_requirements_api() -> None:
    client = _make_client()
    r = client.get("/api/help")
    assert r.status_code == 200
    data = r.json()

    expected_groups = {
        "Workspace & TopBar",
        "Central 3D Viewport & Opacity",
        "1 · Hull & Domain Studio",
        "2 · Tow Tank CFD Studio",
        "3 · Propulsor 3D & CAD",
        "4 · Self-Propulsion & Spiral",
        "5 · Dynamics & Seakeeping",
        "4 · Studies & Run Database",
        "5 · Engineering Reports Hub",
        "System & Requirements",
        "Naval Architecture & CFD Theory",
    }
    assert set(data["groups"]) == expected_groups
    assert len(data["topics"]) >= 28

    topic_ids = {t["id"] for t in data["topics"]}
    for required_id in (
        "ws_overview",
        "ws_topbar_projects",
        "vp_navigation_tools",
        "vp_layers_transparency",
        "s1_hull_cad",
        "s1_waterline_stability",
        "s1_domain_bois",
        "s1_boundaries_prop_plane",
        "s1_mesh_yplus_gci",
        "s1_mesh_advanced_gci",
        "s1_analytics_hydro",
        "s1_analytics_features",
        "s1_analytics_mesh",
        "s2_speed_motion_waves",
        "s2_selfprop_sweep",
        "s2_solver_numerics_queue",
        "s2_solver_advanced_numerics",
        "s2_analytics_results",
        "s2_analytics_interactive",
        "s2_analytics_queue_gallery",
        "s3_operating_point",
        "s3_foil_skew_nozzle_esd",
        "s3_class_ice_optimizer",
        "s3_analytics_plots",
        "s3_analytics_nurbs",
        "s3_analytics_cad_openusd",
        "s3_analytics_stations",
        "s4_active_study",
        "s4_create_study",
        "s4_analytics_matrix",
        "s4_analytics_rundb",
        "req_overview",
        "req_hardware_vram",
        "req_ansys_licensing",
        "req_hull_cad_rules",
        "th_hydro_holtrop",
        "th_vof_ittc_gci",
        "th_propulsor_bem_cav",
        "th_fem_fsi_openusd",
    ):
        assert required_id in topic_ids, f"Missing native 4-Studio help topic {required_id}"

    # Verify zero broken related-topic links and zero legacy Tkinter/Qt GUI page references
    forbidden_legacy_phrases = (
        "the waterline page",
        "the geometry page",
        "geometry page",
        "the action bar",
        "checks page",
        "runs page",
        "blade design page",
        "studies page",
    )
    for t in data["topics"]:
        for rel_id in t.get("related") or []:
            assert rel_id in topic_ids, f"Topic {t['id']} has broken related link {rel_id}"
        combined = " ".join([t["title"], t["what"], t["why"], t["read"], t["where"]]).lower()
        for bad in forbidden_legacy_phrases:
            assert bad not in combined, f"Legacy GUI phrase '{bad}' leaked into topic {t['id']}"

    # Verify panel-level control dictionaries ('Controls & Readouts') are populated across Studios 1-4 & Viewport
    cards_total = sum(len(t.get("cards") or []) for t in data["topics"])
    assert cards_total >= 24

    # Verify every Studio 1-4 Card & Right-Dock Tab header maps to a valid native topic
    for card_hdr, tid in data["card_topics"].items():
        assert tid in topic_ids, f"Panel header {card_hdr} mapped to unknown topic {tid}"

    # Verify live workstation requirements readiness list
    reqs = data["live_requirements"]
    assert len(reqs) >= 6
    req_names = " | ".join(item["name"] for item in reqs)
    assert "Python" in req_names
    assert "Ansys" in req_names
    assert "Disk" in req_names or "Folder" in req_names


def test_cell_budget_sac_displacement_and_boi_updates() -> None:
    client = _make_client()
    st = client.post("/api/project/demo").json()
    assert st["project"]["hull_loaded"] is True

    # 1. Calibrated Cell Budget + RAM + VRAM + 3-Grid GCI
    cb = st["mesh_details"]["cell_budget"]
    assert cb["available"] is True
    assert cb["total"] > 20_000
    assert cb["boi"] + cb["free_surface_prisms"] + cb["hull_prisms"] + cb["core"] == cb["total"]
    assert cb["memory_gb"] > 0.0
    assert cb["vram_dp_gb"] > 0.0
    gci = cb["gci_levels"]
    assert gci["coarse"] < gci["medium"] < gci["fine"]

    # 2. Sectional Area Curve A_x(x/LWL)
    curves = st["hydro"]["curves"]
    assert curves["available"] is True
    assert len(curves["sac_x_norm"]) >= 10
    assert len(curves["sac_x_norm"]) == len(curves["sac_area_m2"])
    assert curves["am_m2"] > 0.0

    # 3. Dedicated Displacement [kg] Waterline Mode
    st2 = client.post("/api/hydro/update", json={"waterline_mode": "displacement", "displacement_kg": 95.0}).json()
    assert st2["hydro"]["waterline_mode"] == "displacement"
    disp_t = float(st2["hydro"]["summary"]["Displacement [t]"])
    assert abs(disp_t - 0.095) < 0.004

    # 4. Add Kelvin Wedge BOI + Inline BOI Rename + Model-Space Apex Update
    st_add = client.post("/api/domain/update", json={"boi_action": "add", "shape": "wedge"}).json()
    bois = st_add["scene_overlays"]["bois"]
    wedge = next((b for b in bois if b["shape"] == "wedge"), None)
    assert wedge is not None
    old_w_name = wedge["name"]
    st3 = client.post(
        "/api/domain/update",
        json={"boi_action": "update", "boi": {"name": old_w_name, "apex_model": [-1.25, 0.05]}},
    ).json()
    wedge_upd = next(b for b in st3["scene_overlays"]["bois"] if b["name"] == old_w_name)
    assert abs(wedge_upd["apex_model"][0] - (-1.25)) < 1e-3
    assert abs(wedge_upd["apex_model"][1] - 0.05) < 1e-3

    st4 = client.post(
        "/api/domain/update",
        json={"boi_action": "rename", "old_name": old_w_name, "new_name": "kelvin_wake_v032"},
    ).json()
    assert any(b["name"] == "boi_kelvin_wake_v032" for b in st4["scene_overlays"]["bois"])


def test_wave_preview_2d_foil_sections_and_recent_hygiene() -> None:
    client = _make_client()
    client.post("/api/project/demo")

    # 1. Wave preview 3D kinematics metadata
    st_w = client.post(
        "/api/cfd/config",
        json={"waves": {"enabled": True, "wave_height_m": 0.05, "wave_period_s": 1.2, "heading_deg": 165.0}},
    ).json()
    wp = st_w["waves_preview"]
    assert wp["enabled"] is True
    assert wp["wave_height_m"] > 0.01
    assert abs(wp["heading_deg"] - 165.0) < 0.1

    # 2. Load certified propulsor benchmark -> verify foil_sections_2d & recent_projects hygiene
    bm_list = st_w["project"].get("validated_benchmarks") or []
    prop_bm = next((b for b in bm_list if "propulsor" in b["id"] or "fpp" in b["id"] or "kort" in b["id"]), None)
    if prop_bm and Path(prop_bm["path"]).is_file():
        st_b = client.post("/api/project/load_benchmark", json={"path": prop_bm["path"], "include_results": True}).json()
        assert st_b["blade"]["has_result"] is True
        fs2d = st_b["blade"]["foil_sections_2d"]
        assert fs2d["available"] is True
        assert len(fs2d["sections"]) >= 5
        assert len(fs2d["planform"]) >= 8
        for rp in st_b["project"]["recent_projects"]:
            low = rp.replace("\\", "/").lower()
            assert not low.endswith("/_workspace/project_config.yaml")

    # 3. Clear recent projects endpoint
    st_clr = client.post("/api/project/clear_recent").json()
    assert st_clr["project"]["recent_projects"] == []

    # 4. Self-Propulsion & Speed Sweep Stern Propeller Position Summary + 3D Disk Overlay
    st_sp = client.post("/api/domain/update", json={"propeller": {"enabled": True, "model": "disk"}}).json()
    ps = st_sp["cfd_extras"]["propeller_summary"]
    assert ps["enabled"] is True
    assert ps["mode"] == "self_propelled"
    assert ps["diameter_m"] > 0.01
    assert ps["immersion_m"] > 0.0
    assert len(st_sp["scene_overlays"]["propeller_disks"]) >= 1
