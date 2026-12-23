"""
test_v030_openusd_stern_assembly_and_smlib_first.py — Comprehensive Verification Suite for
Adriti Maritime Studio v0.30.0 (NVIDIA OpenUSD-First SMLib Full-Stern Digital-Twin Architecture
with OpenCascade Strictly at the STEP/IGES/Ansys Exchange Boundary).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
import usd_brep
from fastapi.testclient import TestClient

from hullres.blade import cad, design_propeller
from hullres.blade.fspline import FSplineBladeParameters, build_fspline_geometry
from hullres.blade.spec import BladeDesignSpec, ESDSpec, NozzleSpec, RudderSpec
from hullres.blade.usd_stern_assembly import (
    build_esd_breps_smlib,
    build_nozzle_brep_smlib,
    build_rudder_breps_smlib,
    export_openusd_stern_assembly,
    tessellate_brep_to_polydata,
    tessellate_rotor_smlib_polydata,
)
from hullres_api import __version__ as api_version
from hullres_api.server import create_app
from hullres_api.session import StudioSession


def _make_sample_geom(*, kind: str = "cpp", is_ducted: bool = True):
    spec = BladeDesignSpec.from_dict({
        "kind": kind,
        "Z_candidates": [4],
        "D_m": 2.80,
        "hub_ratio": 0.24 if kind == "cpp" else 0.19,
        "nozzle": {"enabled": is_ducted, "profile": "37" if is_ducted else "19A"},
        "esd": {"pbcf_enabled": True, "pss_enabled": True},
        "rudder": {"mode": "twisted_costa", "costa_bulb": True, "helm_preview_deg": 20.0},
        "conditions": [{"name": "design", "ship_speed_ms": 7.5, "thrust_req_N": 175000.0, "shaft_rpm": 145.0}],
    })
    params = FSplineBladeParameters(
        Z=4,
        D_m=2.80,
        hub_ratio=spec.hub_ratio,
        pd_07=1.02,
        ae_a0=0.64,
        skew_tip_deg=10.0 if is_ducted else 24.0,
    )
    geom = build_fspline_geometry(params, spec, spec.primary_condition)
    return spec, geom


def test_smlib_appendage_breps_manifold_across_nozzles_esds_and_rudders():
    _, geom = _make_sample_geom(kind="cpp", is_ducted=True)

    # 1. All 3 MARIN Kort shroud profiles produce manifold revolved SMLib Brep solids
    for prof in ("19A", "37", "33_decel"):
        b_noz = build_nozzle_brep_smlib(geom, NozzleSpec(enabled=True, profile=prof))
        assert b_noz is not None
        assert usd_brep.is_manifold_solid(b_noz), f"Nozzle {prof} SMLib Brep must be manifold"

    # 2. PBCF & PSS fins produce manifold SMLib Brep solids
    esd_out = build_esd_breps_smlib(geom, ESDSpec(pbcf_enabled=True, pss_enabled=True, pss_n_blades=4))
    assert len(esd_out["pbcf"]) == geom.Z
    assert len(esd_out["pss"]) == 4
    for b_fin in esd_out["pbcf"] + esd_out["pss"]:
        assert usd_brep.is_manifold_solid(b_fin)

    # 3. Articulated Rudder + Stock + Costa Bulb at -25 deg vs +25 deg helm
    r_neg = build_rudder_breps_smlib(
        geom,
        RudderSpec(mode="twisted_costa", costa_bulb=True),
        nozzle_spec=NozzleSpec(enabled=True, profile="37"),
        helm_deg=-25.0,
    )
    r_pos = build_rudder_breps_smlib(
        geom,
        RudderSpec(mode="twisted_costa", costa_bulb=True),
        nozzle_spec=NozzleSpec(enabled=True, profile="37"),
        helm_deg=+25.0,
    )
    assert r_neg["enabled"] and r_pos["enabled"]
    assert len(r_neg["breps"]) == 3  # RudderBlade, RudderStock, CostaBulb
    for b_r in r_neg["breps"] + r_pos["breps"]:
        assert usd_brep.is_manifold_solid(b_r)

    _, poly_neg = tessellate_brep_to_polydata(r_neg["breps"][0])
    _, poly_pos = tessellate_brep_to_polydata(r_pos["breps"][0])
    # Opposite helm angles deflect the trailing edge to opposite +/-y sides
    y_te_neg = float(poly_neg.points[np.argmax(poly_neg.points[:, 0]), 1])
    y_te_pos = float(poly_pos.points[np.argmax(poly_pos.points[:, 0]), 1])
    assert y_te_neg * y_te_pos < 0.0


def test_smlib_first_polybrep_tessellation_and_physics_fields():
    _, geom = _make_sample_geom(kind="fpp", is_ducted=False)
    r_R = np.linspace(geom.hub_ratio, 0.99, 12)
    cp_grid = (-0.55 - 1.5 * (r_R[:, None] - geom.hub_ratio)) * np.ones((12, 16))
    fnodes = np.column_stack([
        np.zeros(40),
        np.zeros(40),
        float(geom.disk_center_cfd_m[2]) + np.linspace(geom.r_hub_m, geom.R_m, 40),
    ])
    fem_res = {
        "nodes_cfd_m": fnodes,
        "sigma_vm_nodal_MPa": np.linspace(142.0, 18.0, 40),
        "disp_mag_mm": np.linspace(0.02, 4.6, 40),
    }

    poly = tessellate_rotor_smlib_polydata(geom, fem_result=fem_res, bem_result={"r_over_R": r_R, "cp_blade": cp_grid})
    assert poly.n_points > 6000
    assert poly.n_cells > 12000
    assert poly.n_open_edges == 0

    # Verify aft boss cap is 100% solid & closed onto the shaft centerline (zero through-hole!)
    xp, yp, zp = (float(geom.disk_center_cfd_m[0]), float(geom.disk_center_cfd_m[1]), float(geom.disk_center_cfd_m[2]))
    aft_pts = poly.points[poly.points[:, 0] > xp + 0.10 * geom.D_m]
    min_r_aft = float(np.min(np.hypot(aft_pts[:, 1] - yp, aft_pts[:, 2] - zp)))
    assert min_r_aft < 0.005, f"Aft boss cap must close solidly to shaft axis (got min_r_aft={min_r_aft:.4f} m)"

    for key in ("r_over_R", "thickness_mm", "Cp", "von_Mises_MPa", "elastic_disp_mm"):
        assert key in poly.point_data
        arr = np.asarray(poly.point_data[key], dtype=float)
        assert np.all(np.isfinite(arr))

    tip_mask = np.asarray(poly.point_data["r_over_R"]) > 0.88
    root_mask = (np.asarray(poly.point_data["r_over_R"]) > geom.hub_ratio + 0.03) & (
        np.asarray(poly.point_data["r_over_R"]) < geom.hub_ratio + 0.16
    )
    assert float(np.mean(poly.point_data["Cp"][tip_mask])) < -0.5
    assert float(np.mean(poly.point_data["von_Mises_MPa"][root_mask])) > float(np.mean(poly.point_data["von_Mises_MPa"][tip_mask]))
    assert float(np.mean(poly.point_data["elastic_disp_mm"][tip_mask])) > float(np.mean(poly.point_data["elastic_disp_mm"][root_mask]))


def test_unified_openusd_stern_assembly_usda_usdc_roundtrip(tmp_path: Path):
    spec, geom = _make_sample_geom(kind="cpp", is_ducted=True)
    hull_box = trimesh.creation.box(extents=[12.0, 4.0, 3.4])
    hull_box.apply_translation([-7.2, 0.0, -2.5])

    manifest = export_openusd_stern_assembly(
        geom,
        tmp_path,
        stem="propulsion_stern_assembly",
        material_code="Cu3_NAB",
        rpm=145.0,
        fillet_spec=spec.variable_fillet,
        nozzle_spec=spec.nozzle,
        esd_spec=spec.esd,
        rudder_spec=spec.rudder,
        helm_deg=24.0,
        cpp_pitch_offset_deg=4.0,
        hull_trimesh=hull_box,
    )
    assert manifest["version"] == "0.30.0"
    assert manifest["all_breps_manifold"] is True
    # Rotor (1) + Tailshaft/Tube (1) + Kort Headbox & Solepiece (2) + Kort 37 (1) + 4 PBCF + 4 PSS + Rudder/Stock/CostaBulb (3) = 16
    assert manifest["brep_solid_count"] == 16
    assert manifest["breps_roundtrip_count"] == 16
    assert manifest["meshes_roundtrip_count"] == 17
    roles = {c["role"] for c in manifest["components"]}
    assert {"PropellerRotor", "PropellerTailshaftAndTube", "KortHeadboxStrut", "KortSolepieceShoe", "KortNozzle_37", "RudderBlade", "RudderStock", "CostaBulb"}.issubset(roles)
    assert manifest["has_ship_hull_mesh"] is True
    assert set(manifest["primvars_exported"]) == {"Cp", "vonMisesMPa", "elasticDispMm", "thicknessMm", "rOverR"}

    usda_txt = Path(manifest["stern_assembly_usda"]).read_text(encoding="utf-8")
    for token in (
        "PropellerShaftRevolute",
        "CPPSpindlePitchRevolute",
        "RudderStockHelmRevolute",
        "UsdPreviewSurface",
        "primvars:Cp",
        "primvars:vonMisesMPa",
        "ShipHullStern",
    ):
        assert token in usda_txt
    assert Path(manifest["stern_assembly_usdc"]).stat().st_size > 50_000


def test_design_propeller_and_cad_boundary_preserve_step_iges_and_openusd_stern(tmp_path: Path):
    res = design_propeller(
        {
            "kind": "fpp",
            "Z": 4,
            "Z_candidates": [4],
            "D_m": 2.60,
            "hub_ratio": 0.19,
            "nozzle": {"enabled": True, "profile": "19A"},
            "esd": {"pbcf_enabled": True, "pss_enabled": False},
            "rudder": {"mode": "spade", "helm_preview_deg": 15.0},
            "optimize_parametric": False,
            "pymoo_algorithm": "none",
            "conditions": [{"name": "design", "ship_speed_ms": 7.0, "thrust_req_N": 140000.0, "shaft_rpm": 140.0}],
        },
        out_dir=tmp_path,
        export_cad=True,
        write_dossier=False,
    )
    cf = res.cad_files
    # 1. OpenUSD-First stern assembly + rotor B-Rep present
    assert Path(cf["stern_assembly_usda"]).is_file()
    assert Path(cf["stern_assembly_usdc"]).is_file()
    assert Path(cf["running_brep_usdc"]).is_file()
    cad_val = res.iso484["cad_validation"]
    assert str(cad_val["tessellation_kernel"]).startswith("NVIDIA.usd_brep.tessellate")
    assert cad_val["mesh_n_open_edges"] == 0
    assert cad_val["openusd_stern_assembly"]["all_breps_manifold"] is True
    # Rotor (1) + Tailshaft/Tube (1) + Headbox & Solepiece (2) + Kort 19A (1) + 4 PBCF fins (4) + Spade RudderBlade & RudderStock (2) = 11 B-Rep solids
    assert cad_val["openusd_stern_assembly"]["brep_solid_count"] == 11

    # 2. OpenCascade STEP AP242 & IGES 5.3 boundary remains 100% intact for CNC CAM & Ansys meshing
    for step_key in ("running_step", "manufacturing_unloaded_step", "periodic_sector_step"):
        _, is_ok = cad.read_and_validate_step(cf[step_key])
        assert is_ok, f"{step_key} must pass OpenCascade BRepCheck_Analyzer"
    assert Path(cf["running_analytical_igs"]).stat().st_size > 10_000


def test_v030_fastapi_health_and_live_articulated_openusd_endpoint(tmp_path: Path):
    sess = StudioSession()
    sess.prj.cfg["work_dir"] = str(tmp_path / "work")
    client = TestClient(create_app(sess))

    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert r_h.json()["version"] == api_version
    assert tuple(int(x) for x in api_version.split(".")) >= (0, 30, 0)

    # Load bundled Wigley ship hull so Studio 1 hull mesh is included in the unified stern stage
    r_demo = client.post("/api/project/demo")
    assert r_demo.status_code == 200
    sess.prj.cfg["work_dir"] = str(tmp_path / "work")

    sess.start_blade_synthesis(
        {
            "kind": "cpp",
            "Z": 4,
            "D_m": 2.40,
            "hub_ratio": 0.25,
            "nozzle_profile": "37",
            "pbcf_enabled": True,
            "rudder_mode": "twisted_costa",
            "costa_bulb": True,
            "opt_mode": "direct",
            "ship_speed_ms": 7.2,
            "thrust_req_kN": 125.0,
        },
        sync=True,
    )

    r_usd = client.post("/api/blade/openusd_stern", json={"helm_deg": -22.5, "pitch_deg": 2.5, "include_hull": True})
    assert r_usd.status_code == 200
    body = r_usd.json()
    assert body["ok"] is True
    mf = body["manifest"]
    assert mf["has_ship_hull_mesh"] is True
    assert mf["all_breps_manifold"] is True
    assert mf["articulation"]["rudder_helm_deg"] == -22.5
    assert mf["articulation"]["cpp_pitch_offset_deg"] == 2.5
    assert body["state"]["blade"]["openusd_stern"]["brep_solid_count"] == mf["brep_solid_count"]


def test_model_scale_transom_stern_smlib_and_step_synthesis(tmp_path: Path):
    """Verify scale-invariant OpenUSD SMLib + OpenCascade STEP synthesis at tow-tank model scale (D ~ 0.15 m)."""
    sess = StudioSession()
    sess.prj.cfg["work_dir"] = str(tmp_path / "work_model")
    client = TestClient(create_app(sess))
    transom_step = Path(__file__).resolve().parents[1] / "examples" / "transom" / "transom_full.step"
    assert transom_step.is_file()
    r_load = client.post("/api/hull/load", json={"path": str(transom_step)})
    assert r_load.status_code == 200
    sess.prj.cfg["work_dir"] = str(tmp_path / "work_model")
    sess.start_blade_synthesis(
        {
            "kind": "cpp",
            "Z": 4,
            "nozzle_profile": "37",
            "pss_enabled": True,
            "pbcf_enabled": False,
            "rudder_mode": "twisted_costa",
            "costa_bulb": True,
            "opt_mode": "direct",
        },
        sync=True,
    )
    assert sess.blade_result is not None
    geom = sess.blade_result.geometry_running
    assert 0.10 <= float(geom.D_m) <= 0.30
    assert float(geom.stations[-1].skew_deg) >= 8.0, "Ducted MARIN Ka blade must preserve swept convex LE skew"
    r_usd = client.post("/api/blade/openusd_stern", json={"helm_deg": 25.0, "pitch_deg": 0.0, "include_hull": True})
    assert r_usd.status_code == 200
    mf = r_usd.json()["manifest"]
    assert mf["all_breps_manifold"] is True
    assert mf["has_ship_hull_mesh"] is True
    assert Path(mf["stern_assembly_usdc"]).stat().st_size > 20_000
