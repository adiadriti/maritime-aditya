"""Milestone P2-6 Verification Suite: Turnkey Helical `1/Z` Periodic Ansys Fluent CFD & Unified Desktop Studio.

Verifies:
1. Helically clocked `1/Z` rotational-periodic CFD fluid domain (`build_periodic_1_over_Z_cfd_domain` &
   `export_fluent_periodic_mrf_deck`) on both High-Skew (`42 deg`) 5-blade Merchant and Kort-Nozzle Ducted Thruster:
   - 100% 2-manifold watertight (`status == NoError`, `0` open boundary edges, `0` non-manifold edges, `vol > 0`),
   - Zero blade-to-periodic-wall crossings (`blade_crosses_periodic_boundary is False`, `> 10 deg` clearance),
   - Exact `+2*pi/Z` rotational correspondence (`periodic_rotational_correspondence_max_err_m < 1e-10 m`),
   - Multi-solid named `.stl` + untessellated analytical ISO 10303-242 (`AP242`) STEP (`0` faceted entities, `Euler == 2`),
   - Valid turnkey Ansys PyFluent 2026 R1 workflow script (`fluent_watertight_meshing.py`) & Fluent `.jou` journal.
2. Unified Adriti Maritime Studio FastAPI endpoints (`/api/mesh/rotor` GLSL buffers + `POST /api/blade/cfd_domain`).
3. Gate P2-6A: Non-blocking `< 3.0 s` native Windows `pywebview` (`edgechromium` WebView2) desktop smoke test
   verifying React mount, WebGL2 context, GLSL shader compilation, and clean automatic exit code `0`.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from hullres_api.server import create_app, get_session
from propforge.cad_exchange.step_ap242 import audit_step_ap242_topology
from propforge.cfd.periodic_domain import PeriodicCFDConfig, export_fluent_periodic_mrf_deck
from propforge.gates_and_physics.mesh_io import parse_multisolid_stl_zones
from propforge.schema.maritime_studio import unpack_hrbs_bundle
from propforge.schema.presets import high_skew_5blade_merchant, kort_nozzle_ducted_thruster


def test_helical_1_over_Z_periodic_fluent_domain_high_skew_and_ducted(tmp_path: Path) -> None:
    cfg = PeriodicCFDConfig(n_axial_wedge=41, n_radial_wedge=29, n_theta_sub_sector=14)

    for idx, spec_fn in enumerate((high_skew_5blade_merchant, kort_nozzle_ducted_thruster)):
        spec = spec_fn()
        deck_dir = tmp_path / f"fluent_deck_{idx}_{spec.preset_id}"
        manifest = export_fluent_periodic_mrf_deck(spec, deck_dir, cfg, export_step=True)

        wt = manifest["watertight_report"]
        print(
            f"[P2-6] {spec.preset_id} (Z={spec.Z}): watertight={wt['is_watertight_2manifold']}, "
            f"open_edges={wt['open_boundary_edges']}, clearance={manifest['min_blade_periodic_angular_clearance_deg']:.2f} deg, "
            f"rot_err={manifest['periodic_rotational_correspondence_max_err_m']:.3e} m"
        )

        assert wt["is_watertight_2manifold"] is True
        assert wt["open_boundary_edges"] == 0
        assert wt["non_manifold_edges"] == 0
        assert wt["volume_m3"] > 0.0
        assert manifest["blade_crosses_periodic_boundary"] is False
        assert manifest["min_blade_periodic_angular_clearance_deg"] > 10.0
        assert manifest["periodic_rotational_correspondence_max_err_m"] < 1.0e-10

        # Verify named multi-solid STL zones for Ansys Fluent Watertight Geometry Meshing
        zones = parse_multisolid_stl_zones(manifest["stl_path"])
        for req_zone in (
            "inlet",
            "outlet",
            "outer_farfield",
            "periodic_theta_minus",
            "periodic_theta_plus",
            "hub",
            "blade_suction",
            "blade_pressure",
            "blade_le",
            "blade_te",
            "blade_tip",
            "root_fillet",
        ):
            assert zones.get(req_zone, 0) > 0, f"Missing semantic CFD zone '{req_zone}' in {spec.preset_id}"
        if spec.duct.enabled:
            assert zones.get("duct", 0) > 0

        # Verify untessellated analytical STEP AP242 topology
        step_audit = audit_step_ap242_topology(manifest["step_path"])
        assert step_audit["faceted_entity_count"] == 0
        assert step_audit["open_edges"] == 0
        assert step_audit["non_manifold_edges"] == 0
        assert all(chi == 2 for chi in step_audit["euler_characteristics"])

        # Verify PyFluent 2026 R1 script syntax & Fluent .jou rotational periodic configuration
        py_src = Path(manifest["pyfluent_script"]).read_text(encoding="utf-8")
        ast.parse(py_src)
        assert "Watertight Geometry" in py_src
        assert "Set Up Periodic Boundaries" in py_src
        assert "periodic_theta_minus" in py_src and "periodic_theta_plus" in py_src

        jou_src = Path(manifest["fluent_journal"]).read_text(encoding="utf-8")
        assert "make-periodic periodic_theta_minus periodic_theta_plus" in jou_src


def test_maritime_studio_api_fluent_periodic_domain_and_rotor_glsl_buffers() -> None:
    sess = get_session()
    app = create_app(sess)
    client = TestClient(app)

    r_syn = client.post(
        "/api/blade/synthesize",
        json={
            "sync": True,
            "kind": "fpp",
            "Z": 5,
            "D_m": 4.8,
            "ship_speed_kn": 18.0,
            "thrust_req_kN": 420.0,
            "shaft_rpm": 120.0,
            "opt_mode": "direct",
        },
    )
    assert r_syn.status_code == 200, r_syn.text

    # Verify /api/mesh/rotor streams all 5 GLSL shader buffers (curvatures H & K, JAX sensitivity, semantic patch IDs)
    r_mesh = client.get("/api/mesh/rotor")
    assert r_mesh.status_code == 200
    meta, bufs = unpack_hrbs_bundle(r_mesh.content)
    assert meta["loaded"] is True
    for req_buf in (
        "blades_positions",
        "blades_normals",
        "blades_indices",
        "blades_mean_H",
        "blades_gaussian_K",
        "blades_jax_sensitivity",
        "blades_patch_id",
        "hub_patch_id",
    ):
        assert req_buf in bufs, f"Missing GLSL buffer '{req_buf}' in /api/mesh/rotor"

    # Verify zero-OpenCASCADE POST /api/blade/cfd_domain builds turnkey 1/Z Periodic Ansys Fluent package
    r_dom = client.post("/api/blade/cfd_domain", json={"mode": "periodic"})
    assert r_dom.status_code == 200, r_dom.text
    body = r_dom.json()
    assert body["ok"] is True
    info = body["info"]
    assert info["brep_valid"] is True
    assert info["blade_crosses_periodic_boundary"] is False
    assert info["periodic_rotational_correspondence_max_err_m"] < 1.0e-10
    assert Path(info["domain_step"]).is_file()
    assert Path(info["domain_stl"]).is_file()
    assert Path(info["pyfluent_script"]).is_file()
    assert Path(info["fluent_journal"]).is_file()

    cad_files = body["state"]["blade"]["cad_files"]
    assert "openwater_periodic_step" in cad_files
    assert "openwater_periodic_stl" in cad_files
    assert "pyfluent_periodic_script" in cad_files
    assert "fluent_periodic_journal" in cad_files


def test_native_desktop_webview2_nonblocking_smoke_under_3s(tmp_path: Path) -> None:
    receipt = tmp_path / "webview2_smoke_receipt.json"
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "hullres_api.launcher", "--smoke-test", "--smoke-receipt", str(receipt)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    assert proc.returncode == 0, f"Desktop WebView2 smoke test failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    assert receipt.is_file()
    data = json.loads(receipt.read_text(encoding="utf-8"))
    print(f"[P2-6A] Native Windows WebView2 smoke receipt: {data}")
    assert data["ok"] is True
    assert data["react_mounted"] is True
    assert data["webgl2"] is True
    assert data["glsl_compiled"] is True
    assert float(data["elapsed_s"]) < 3.0
