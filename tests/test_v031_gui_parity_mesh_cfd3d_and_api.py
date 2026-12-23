"""
test_v031_gui_parity_mesh_cfd3d_and_api.py — End-to-End Granular Regression Suite for Adriti Studio v0.31.0.

Verifies every backend, binary HRBS 3D scene, mesh-cut subdivision, half-domain clipping,
3D/2D interactive CFD post-processing, Studio 1-4 state sync, Radial NURBS MARIN Ka skew,
Pareto live scorecard preview, and download/dialog safety fix introduced in v0.31.0.
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Any, Dict, Tuple

from fastapi.testclient import TestClient

import hullres
import hullres_api
from hullres_api.binary_mesh import unpack_binary_bundle as _decode_hrbs
from hullres_api.server import create_app
from hullres_api.session import ROOT, StudioSession


def test_v031_version_doctor_yaml_and_preflight_checks() -> None:
    assert tuple(int(x) for x in hullres.__version__.split(".")[:2]) >= (0, 31)
    assert hullres_api.__version__ == hullres.__version__

    sess = StudioSession(ROOT)
    client = TestClient(create_app(sess))

    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["version"] == hullres_api.__version__

    doc = client.get("/api/doctor").json()
    assert isinstance(doc.get("packages"), list) and len(doc["packages"]) >= 25
    assert "gpu" in doc and "ansys" in doc

    # Preflight checks return structured list
    chk = client.post("/api/cfd/checks").json()
    assert chk["ok"] is True
    assert isinstance(chk["checks"], list) and len(chk["checks"]) >= 3

    # Load Transom hull, then verify YAML roundtrip preserves Transom hull instead of reverting to Wigley
    st_tr = client.post("/api/hull/load", json={"path": "examples/transom/transom_full.step"}).json()
    assert "transom" in (st_tr["project"]["hull_name"] or "").lower()
    yml = client.get("/api/config/yaml").json()["yaml"]
    assert "transom" in yml.lower()
    st_after = client.post("/api/config/yaml", json={"yaml": yml}).json()
    assert "transom" in (st_after["project"]["hull_name"] or "").lower()


def test_v031_half_domain_hull_mesh_cuts_and_quality_refinement() -> None:
    import numpy as np

    sess = StudioSession(ROOT)
    client = TestClient(create_app(sess))
    client.post("/api/project/demo")

    # 1. Half-domain mode: hull surface mesh cut is clipped to y >= y_sym and refines from Coarse -> Fine
    st_half = client.post("/api/domain/update", json={"symmetry": "half", "mesh": {"quality": "coarse"}}).json()
    assert st_half["scene_overlays"]["symmetry_is_half"] is True
    y_sym = float(st_half["scene_overlays"]["y_sym_model"])

    hull_meta, _ = _decode_hrbs(client.get("/api/mesh/hull").content)
    assert hull_meta["symmetry_is_half"] is True

    m_coarse, b_coarse = _decode_hrbs(client.get("/api/mesh/fluent_preview?groups=hull,centre,water,outer").content)
    assert m_coarse["available"] is True
    assert set(m_coarse["groups"].keys()) == {"hull", "centre", "water", "outer"}
    hv_half = b_coarse["hull_positions"]
    assert float(np.min(hv_half[:, 1])) >= y_sym - 2.0e-3
    assert len(b_coarse["hull_edges"]) > 500
    n_coarse = int(m_coarse["groups"]["hull"]["n_faces"])

    client.post("/api/domain/update", json={"mesh": {"quality": "fine"}})
    m_fine, _ = _decode_hrbs(client.get("/api/mesh/fluent_preview?groups=hull").content)
    n_fine = int(m_fine["groups"]["hull"]["n_faces"])
    assert n_fine > n_coarse, f"Expected Fine hull mesh ({n_fine}) > Coarse hull mesh ({n_coarse})"

    # 2. Full-domain mode: hull surface mesh spans both port (y < y_sym) and starboard (y > y_sym)
    st_full = client.post("/api/domain/update", json={"symmetry": "full", "mesh": {"quality": "medium"}}).json()
    assert st_full["scene_overlays"]["symmetry_is_half"] is False
    _, b_full = _decode_hrbs(client.get("/api/mesh/fluent_preview?groups=hull,water").content)
    assert float(np.min(b_full["hull_positions"][:, 1])) < y_sym - 0.05
    assert float(np.max(b_full["hull_positions"][:, 1])) > y_sym + 0.05

    # 3. Recommended y+ sync & clean float formatting (zero IEEE-754 '00000000' noise)
    st_yp = client.post("/api/domain/update", json={"mesh": {"use_recommended_yplus": True}}).json()
    rec_yp = st_yp["mesh_details"]["yplus_recommended"]
    if rec_yp is not None:
        assert abs(float(st_yp["hydro"]["prism"]["target_yplus"]) - float(rec_yp)) < 0.5
    for row in st_yp["mesh_details"]["effective_rows"]:
        assert "0000000" not in row["value"], f"Unrounded float leaked into UI table: {row}"

    # 4. Studio 1 Quad 2x2 hydrostatic & GZ curves present
    assert st_yp["hydro"]["curves"]["available"] is True
    assert len(st_yp["hydro"]["curves"]["draft_m"]) >= 5
    assert len(st_yp["hydro"]["curves"]["gz_m"]) >= 6


def test_v031_wigley_benchmark_3d_cfd_surfaces_and_interactive_charts() -> None:
    sess = StudioSession(ROOT)
    client = TestClient(create_app(sess))

    bm_path = ROOT / "benchmarks" / "wigley_fn0267_vof.amsproj"
    assert bm_path.is_file()
    st = client.post("/api/project/load_benchmark", json={"path": str(bm_path), "include_results": True}).json()

    hl = st["cfd_results"]["headline"]
    assert hl is not None
    assert float(hl["R_T_N"]) > 6.0
    assert float(hl["R_F_N"]) > 4.5, f"Expected viscous R_F ~ 4.81 N, got {hl['R_F_N']}"
    assert float(hl["R_P_N"]) > 1.4, f"Expected pressure R_P ~ 1.55 N, got {hl['R_P_N']}"

    ic = st["cfd_results"]["interactive_charts"]
    for req_chart in ("wave_profile", "wave_cuts", "yplus_hist", "mon_force", "residuals"):
        assert req_chart in ic and len(ic[req_chart]["traces"]) >= 1, f"Missing interactive chart {req_chart}"
    assert len(st["cfd_results"]["theory_groups"]) >= 1

    # 3D CFD Post-Processing HRBS scene must contain Kelvin free surface + 5 hull scalar fields + polyhedral edges!
    cfd_meta, cfd_bufs = _decode_hrbs(client.get("/api/mesh/cfd_post").content)
    assert cfd_meta["available"] is True
    assert "free_surface" in cfd_meta["layers"]
    assert "cfd_hull" in cfd_meta["layers"]
    assert len(cfd_bufs["fs_positions"]) > 20000
    assert len(cfd_bufs["cfd_hull_positions"]) > 20000
    assert len(cfd_bufs["cfd_hull_edges"]) > 30000
    scalars = cfd_meta["layers"]["cfd_hull"]["scalars"]
    for sk in ("hull_cp", "hull_yplus", "hull_pressure", "hull_wall_shear", "hull_vof"):
        assert sk in scalars, f"Missing 3D CFD hull scalar {sk}"
        assert f"cfd_{sk}" in cfd_bufs
        assert scalars[sk]["display_max"] >= scalars[sk]["display_min"]

    # File download endpoint works on generated HTML/PDF report
    html_rep = st["cfd_results"]["reports"].get("html")
    assert html_rep
    dl = client.get("/api/files/download", params={"path": html_rep})
    assert dl.status_code == 200
    assert len(dl.content) > 2000


def test_v031_fast_direct_blade_marin_ka_nurbs_skew_pareto_and_study_delete() -> None:
    sess = StudioSession(ROOT)
    client = TestClient(create_app(sess))

    # Warm Numba JIT once before timing interactive direct synthesis
    import hullres.blade.bem3d  # noqa: F401
    import hullres.blade.strength  # noqa: F401

    # 1. Fast interactive direct synthesis (async mode) with Twin + MARIN Ka + Kort 37 + Rudder
    t0 = time.perf_counter()
    resp = client.post(
        "/api/blade/synthesize",
        json={
            "opt_mode": "direct",
            "arrangement": "twin_outward",
            "nozzle_profile": "37",
            "pss_enabled": True,
            "rudder_mode": "twisted_costa",
            "costa_bulb": True,
            "Z": 4,
        },
    ).json()
    assert resp.get("started") is True
    for _ in range(200):
        st = client.get("/api/state").json()
        if st["jobs"]["active"] is None and st["blade"]["has_result"]:
            break
        time.sleep(0.15)
    dt = time.perf_counter() - t0
    st = client.get("/api/state").json()
    assert st["blade"]["has_result"] is True
    assert dt < 28.0, f"Fast direct interactive synthesis took {dt:.2f}s (including any first-call JIT)"

    # 2. Twin-screw Delivered Power card subtitle matches 2 * per-shaft power
    p_card = st["blade"]["scorecards"][0]
    assert "2×shaft =" in p_card["sub"]

    # 3. MARIN Ka Radial NURBS preserves non-zero balanced skew & allows live skew editing
    rn = st["blade"]["radial_nurbs"]
    assert rn is not None and rn["available"] is True
    assert rn["params"]["kaplan_duct"] is True
    sk_upd = client.post("/api/blade/nurbs_curves", json={"skew_ctrl_deg": [0.0, -2.0, 2.5, 6.5, 11.0]}).json()
    assert abs(float(sk_upd["nurbs"]["curves"]["skew_deg"][-1]) - 11.0) < 1.5

    # 4. Rotor 3D HRBS carries clipped display_min / display_max for Surface Cp and hub scalars
    r_meta, r_bufs = _decode_hrbs(client.get("/api/mesh/rotor?helm_deg=20").content)
    cp_info = r_meta["parts"]["blades"]["scalars"]["surface_cp"]
    assert cp_info["display_min"] >= -6.0
    assert "blades_surface_cp" in r_bufs

    # 5. Pareto candidate preview returns updated state snapshot
    cands = st["blade"]["pareto"]["candidates"]
    if len(cands) >= 2:
        alt = next((c for c in cands if not c.get("is_winner")), cands[0])
        pr = client.post("/api/blade/pareto_preview", json={"candidate_id": alt["id"], "params": alt["params"]}).json()
        assert pr["active_candidate_id"] == alt["id"]
        assert pr["state"]["blade"]["active_candidate_id"] == alt["id"]
        client.post("/api/blade/pareto_preview", json={"candidate_id": "CERTIFIED_WINNER"})

    # 6. Create & Delete parametric study cleanly
    st_c = client.post("/api/studies/create", json={"name": "QA Temp Study", "kind": "speeds", "speeds": "10, 12"}).json()
    created_path = st_c["studies"]["active_path"]
    assert created_path and any(s["path"] == created_path for s in st_c["studies"]["studies"])
    st_del = client.post("/api/studies/action", json={"action": "delete_study", "path": created_path}).json()
    assert not any(s["path"] == created_path for s in st_del["studies"]["studies"])
