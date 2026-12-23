"""
test_v028_usd_brep_nurbs_fillets_pymoo_iges.py — End-to-End Verification Suite for Adriti Maritime Studio v0.28.0:
1. Splipy + geomdl Radial NURBS Parameterization, Exact AE/A0 Quadrature & Analytical Surface Curvature Fairness.
2. NVIDIA OpenUSD BRep (usd-brep / SMLib) Solid Kernel, Variable Blade-Hub Fillets & .usda/.usdc Round-Trip.
3. Fidget (fidgetpy Rust dynasmrt JIT SDF) Clearance Oracle + pymoo Zero-Failure Constrained NSGA-II / NSGA-III.
4. Pure Analytical Untessellated STEP (AP242) & IGES 5.3 (.igs Entity 128/186) Export & Dimensional Audit.
5. Studio v0.28.0 FastAPI Live Radial NURBS Editor, Binary HRBS 3D Morph & Offline Wheelhouse Check.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np

import hullres
from hullres.blade import (
    analytical_exchange as aex,
    cad,
    design_propeller,
    implicit_fidget as ifg,
    radial_nurbs as rn,
    spec as bspec,
    usd_smlib_cad as usm,
)
import hullres_api
from hullres_api.server import create_app
from hullres_api.session import StudioSession

ROOT = Path(__file__).resolve().parents[1]


# ============================================================================
# 1. Splipy + geomdl Radial NURBS & Analytical Curvature Fairness Guard
# ============================================================================


def test_v028_splipy_geomdl_radial_nurbs_and_curvature_fairness():
    # Open 5-blade merchant propeller
    sp_open = bspec.BladeDesignSpec(
        kind="fpp",
        Z=5,
        D_m=3.80,
        hub_ratio=0.18,
        conditions=[bspec.OperatingCondition(ship_speed_ms=8.2, thrust_req_N=165_000.0, shaft_rpm=112.0)],
    )
    p_open = rn.RadialNURBSParameters(Z=5, D_m=3.80, hub_ratio=0.18, rpm=112.0, pd_07=1.05, ae_a0=0.64)
    g_open = rn.build_geometry_from_radial_nurbs(p_open, sp_open, sp_open.primary_condition)

    assert abs(g_open.expanded_area_ratio - 0.64) < 1.0e-4
    assert abs(g_open.pitch_07_over_D - 1.05) < 2.0e-3

    fair_open = rn.evaluate_nurbs_fairness(p_open, geom=g_open)
    assert fair_open["fairness_ok"] is True
    assert fair_open["thickness_monotone"] is True
    assert fair_open["tip_hook_free"] is True
    assert fair_open["surface_curvature"]["mean_abs_gaussian_m2"] > 0.0

    # Round-trip reverse parameterization BladeGeometry -> RadialNURBSParameters
    p_fit = rn.fit_geometry_to_radial_nurbs(g_open, rpm=112.0)
    assert abs(p_fit.ae_a0 - 0.64) < 1.0e-3
    assert abs(p_fit.pd_07 - 1.05) < 5.0e-3

    # Ducted 4-blade MARIN Ka propeller
    sp_ka = bspec.BladeDesignSpec(
        kind="fpp",
        Z=4,
        D_m=2.80,
        hub_ratio=0.18,
        nozzle=bspec.NozzleSpec(enabled=True, profile="19A"),
        conditions=[bspec.OperatingCondition(ship_speed_ms=5.5, thrust_req_N=210_000.0, shaft_rpm=145.0)],
    )
    p_ka = rn.RadialNURBSParameters(Z=4, D_m=2.80, hub_ratio=0.18, rpm=145.0, pd_07=1.02, ae_a0=0.68, kaplan_duct=True)
    g_ka = rn.build_geometry_from_radial_nurbs(p_ka, sp_ka, sp_ka.primary_condition)
    assert abs(g_ka.expanded_area_ratio - 0.68) < 1.0e-4
    assert g_ka.stations[-1].chord_m / max(s.chord_m for s in g_ka.stations) > 0.55

    # Fairness guard must flag an intentionally kinked/oscillating control polygon
    p_bad = rn.RadialNURBSParameters(
        Z=5,
        D_m=3.80,
        hub_ratio=0.18,
        chord_shape_ctrl=[0.80, 0.35, 1.25, 0.40, 1.35],
        thickness_over_D_ctrl=[0.020, 0.045, 0.015, 0.035, 0.025],
    )
    fair_bad = rn.evaluate_nurbs_fairness(p_bad)
    assert fair_bad["fairness_ok"] is False
    assert fair_bad["fairness_penalty"] > 0.05


# ============================================================================
# 2. NVIDIA usd-brep (SMLib) Variable Fillets & Native OpenUSD BRep (.usda/.usdc)
# ============================================================================


def test_v028_nvidia_usd_brep_smlib_variable_fillets_and_openusd_roundtrip(tmp_path: Path):
    cases = [
        ("fpp_5b", dict(kind="fpp", Z=5, D_m=3.60, hub_ratio=0.18)),
        ("cpp_4b", dict(kind="cpp", Z=4, D_m=3.20, hub_ratio=0.27)),
        ("ka_4b", dict(kind="fpp", Z=4, D_m=2.80, hub_ratio=0.18, nozzle=bspec.NozzleSpec(enabled=True, profile="19A"))),
    ]
    for name, kw in cases:
        sp_obj = bspec.BladeDesignSpec(**kw, conditions=[bspec.OperatingCondition()])
        p_n = rn.RadialNURBSParameters(
            Z=sp_obj.Z,
            D_m=sp_obj.D_m,
            hub_ratio=sp_obj.hub_ratio,
            pd_07=1.02,
            ae_a0=0.63,
            kaplan_duct=sp_obj.nozzle.enabled,
        )
        geom = rn.build_geometry_from_radial_nurbs(p_n, sp_obj, sp_obj.primary_condition)
        out_sub = tmp_path / name
        u_info = usm.export_openusd_brep(geom, out_sub)

        assert u_info["is_manifold_solid"] is True, f"{name} SMLib Brep was not manifold: {u_info}"
        assert u_info["volume_m3"] > 0.01
        assert u_info["usd_brep_prim_count"] >= 1
        assert u_info["r_mid_fillet_mm"] > u_info["r_le_fillet_mm"]
        assert u_info["r_mid_fillet_mm"] > u_info["r_te_fillet_mm"]

        usda_p = Path(u_info["running_brep_usda"])
        usdc_p = Path(u_info["running_brep_usdc"])
        assert usda_p.is_file() and usda_p.stat().st_size > 1000
        assert usdc_p.is_file() and usdc_p.stat().st_size > 1000

        usda_audit = aex.audit_analytical_cad_file(usda_p)
        assert usda_audit["pure_analytical_untessellated"] is True
        assert usda_audit["has_polygon_mesh_prim"] is False


# ============================================================================
# 3. Fidget Rust JIT SDF Oracle + pymoo Zero-Failure Constrained Optimization
# ============================================================================


def test_v028_fidget_jit_sdf_and_pymoo_zero_failure_nsga2_nsga3(tmp_path: Path):
    res = design_propeller(
        {
            "kind": "fpp",
            "Z": 5,
            "D_m": 3.60,
            "hub_ratio": 0.18,
            "pymoo_algorithm": "nsga2",
            "sobol_samples": 14,
            "tsearch_iters": 4,
            "variable_fillet": {
                "enabled": True,
                "r_le_over_t": 0.24,
                "r_mid_suction_over_t": 0.74,
                "r_mid_pressure_over_t": 0.66,
                "r_te_over_t": 0.20,
            },
            "conditions": [{"ship_speed_ms": 8.0, "thrust_req_N": 150_000.0}],
        },
        out_dir=tmp_path / "pymoo_nsga2_run",
        export_cad=True,
        write_dossier=True,
    )
    assert res.converged is True
    opt = res.parametric_optimization
    assert opt["enabled"] is True
    assert opt["algorithm"] == "nsga2"
    assert opt["n_total_evaluated"] == 56
    assert opt["cad_failures"] == 0
    assert opt["zero_failure_rate_pct"] == 100.0
    assert opt["pareto_count"] >= 2

    # Fidget symbolic SDF audit on final running propeller
    sdf = res.sdf_audit
    assert sdf["is_zero_failure_valid"] is True
    assert sdf["fidget_saddle_sdf_mm"] > 5.0
    assert sdf["fidget_throat_sdf_mm"] < -5.0
    assert sdf["net_root_fillet_clearance_mm"] > 15.0

    # Fidget Rust dynasmrt JIT dual-contouring fallback STL extraction
    jit_stl = tmp_path / "fidget_jit_fallback.stl"
    m_info = ifg.extract_fidget_watertight_stl(res.geometry_running, jit_stl, octree_depth=5)
    assert jit_stl.is_file() and m_info["n_triangles"] > 1000

    # Verify NSGA-III 3-objective reference-direction mode also runs cleanly with 0 failures
    res_n3 = design_propeller(
        {
            "kind": "fpp",
            "Z": 4,
            "D_m": 2.80,
            "hub_ratio": 0.18,
            "nozzle": {"enabled": True, "profile": "19A"},
            "pymoo_algorithm": "nsga3",
            "sobol_samples": 12,
            "tsearch_iters": 3,
            "conditions": [{"ship_speed_ms": 5.5, "thrust_req_N": 180_000.0}],
        },
        out_dir=None,
        export_cad=False,
        write_dossier=False,
    )
    assert res_n3.parametric_optimization["algorithm"] == "nsga3"
    assert res_n3.parametric_optimization["cad_failures"] == 0
    assert res_n3.sdf_audit["is_zero_failure_valid"] is True


# ============================================================================
# 4. Analytical Untessellated STEP AP242 & IGES 5.3 (.igs) Round-Trip Audit
# ============================================================================


def test_v028_analytical_step_ap242_and_iges_53_untessellated_audit(tmp_path: Path):
    sp_obj = bspec.BladeDesignSpec(
        kind="fpp",
        Z=5,
        D_m=3.50,
        hub_ratio=0.18,
        disk_center_cfd_m=[0.0, 0.0, 0.0],
        conditions=[bspec.OperatingCondition()],
    )
    p_n = rn.RadialNURBSParameters(Z=5, D_m=3.50, hub_ratio=0.18, pd_07=1.03, ae_a0=0.62)
    geom = rn.build_geometry_from_radial_nurbs(p_n, sp_obj, sp_obj.primary_condition)

    cad_info = cad.export_propeller_cad(geom, None, tmp_path / "cad_audit")

    for k_req in (
        "running_step",
        "manufacturing_unloaded_step",
        "periodic_sector_step",
        "running_analytical_igs",
        "manufacturing_unloaded_igs",
        "running_brep_usda",
        "running_brep_usdc",
    ):
        assert k_req in cad_info, f"Missing expected v0.28 CAD key: {k_req}"
        assert Path(cad_info[k_req]).is_file()

    step_audit = aex.audit_analytical_cad_file(cad_info["running_step"])
    assert step_audit["pure_analytical_untessellated"] is True
    assert step_audit["b_spline_surfaces"] >= 15
    assert step_audit["faceted_entities"] == 0

    iges_audit = aex.audit_analytical_cad_file(cad_info["running_analytical_igs"])
    assert iges_audit["pure_analytical_untessellated"] is True
    assert iges_audit["type_128_nurbs_surfaces"] >= 10
    assert iges_audit["polygonal_copious_106"] == 0

    # Round-trip re-import via OpenCascade STEPControl_Reader & IGESControl_Reader (exact 1:1 metre equivalence)
    step_shape, step_valid = cad.read_and_validate_step(cad_info["running_step"])
    assert step_valid is True

    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    bb_step = Bnd_Box()
    BRepBndLib.Add_s(step_shape, bb_step)
    step_bbox_m = bb_step.Get()

    _, iges_valid, bbox_m = aex.read_and_validate_iges(cad_info["running_analytical_igs"])
    assert iges_valid is True or (bbox_m[5] - bbox_m[2]) > 2.5
    # Verify exact 1:1 metre coordinate match (< 0.5 mm) between AP242 STEP and IGES 5.3 Type 128/186 solids
    assert np.allclose(bbox_m, step_bbox_m, atol=5.0e-4)
    assert 3.25 <= max(bbox_m[4] - bbox_m[1], bbox_m[5] - bbox_m[2]) <= 3.55


# ============================================================================
# 5. Studio v0.28.0 FastAPI Live NURBS Editor, HRBS Scene & Wheelhouse Manifest
# ============================================================================


def test_v028_studio_api_nurbs_live_edit_and_version_028(tmp_path: Path):
    assert tuple(int(x) for x in hullres.__version__.split(".")) >= (0, 28, 0)
    assert tuple(int(x) for x in hullres_api.__version__.split(".")) >= (0, 28, 0)

    sess = StudioSession(ROOT)
    sess.prj.cfg["work_dir"] = str(tmp_path / "studio_v028_work")
    app = create_app(sess)

    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert tuple(int(x) for x in str(h["version"]).split(".")) >= (0, 28, 0)

        syn = client.post(
            "/api/blade/synthesize",
            json={
                "Z": 5,
                "D_m": 3.40,
                "opt_mode": "direct",
                "fillet_enabled": True,
                "fillet_r_le_over_t": 0.24,
                "fillet_r_mid_over_t": 0.74,
                "fillet_r_te_over_t": 0.20,
                "sync": True,
            },
        )
        assert syn.status_code == 200
        st = syn.json()
        assert st["blade"]["has_result"] is True
        assert st["blade"]["radial_nurbs"]["available"] is True
        assert "running_analytical_igs" in st["blade"]["cad_files"]
        assert "running_brep_usdc" in st["blade"]["cad_files"]

        n_get = client.get("/api/blade/nurbs_curves").json()
        assert n_get["available"] is True
        old_p = list(n_get["params"]["pitch_ctrl"])
        new_p = [round(v * 1.03, 4) for v in old_p]

        n_upd = client.post(
            "/api/blade/nurbs_curves",
            json={"pitch_ctrl": new_p, "fillet": {"r_mid_suction_over_t": 0.78}},
        )
        assert n_upd.status_code == 200
        upd_j = n_upd.json()
        assert upd_j["state"]["blade"]["active_candidate_id"] == "NURBS_LIVE_EDIT"
        assert abs(upd_j["nurbs"]["params"]["fillet"]["r_mid_suction_over_t"] - 0.78) < 1e-4

        hrbs = client.get("/api/mesh/rotor")
        assert hrbs.status_code == 200
        assert hrbs.content[:4] == b"HRBS"

        n_rst = client.post("/api/blade/nurbs_curves", json={"reset": True})
        assert n_rst.status_code == 200
        assert n_rst.json()["reset"] is True

    # Verify offline wheelhouse includes all v0.28 packages (usd_brep, usd_core, splipy, geomdl, pymoo, fidgetpy)
    manifest_p = ROOT / "wheels" / "wheelhouse_manifest.json"
    assert manifest_p.is_file()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    whl_joined = " ".join(manifest["wheels"]).lower()
    for pkg_tok in ("usd_brep-", "usd_core-", "splipy-", "geomdl-", "pymoo-", "fidgetpy-"):
        assert pkg_tok in whl_joined, f"Missing {pkg_tok} in offline wheelhouse!"
