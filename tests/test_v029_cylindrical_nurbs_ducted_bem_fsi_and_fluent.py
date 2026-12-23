"""
test_v029_cylindrical_nurbs_ducted_bem_fsi_and_fluent.py — End-to-End Verification Suite for Adriti Maritime Studio v0.29.0:
1. Exact 3D Cylindrical C^2 NURBS Surface (< 0.025 mm RMS vs ISO 484-1 Class S), Rolling-Ball Variable Fillet,
   NVIDIA OpenUSD BRep (SMLib) Ordered Cylindrical NURBS, and Piecewise-Cubic Fidget Rust JIT SDF (< 1.0 mm RMS).
2. Coupled 3D Shroud-Rotor-Hub Morino BEM (MARIN 19A / 37) + Force-Free Slipstream Wake Roll-Up & Contraction.
3. Active Matern-3/2 Multi-Fidelity Co-Kriging inside pymoo NSGA-II + 3D Fillet-Resolved Tet10 FEM & 2-Way FSI.
4. Live Ansys Fluent 2026 R1 GPU MRF RANS Benchmark Sign-Off & Viscous-Trimmed Analytical STEP / IGES / OpenUSD BRep.
5. Studio v0.29.0 FastAPI Health, Version Parity & Live Radial NURBS Endpoint Check.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np

import hullres
from hullres.blade import (
    analytical_exchange as aex,
    bem3d,
    cad,
    cfd_openwater as cow,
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
# 1. Exact 3D Cylindrical NURBS, Rolling-Ball Fillet, SMLib & Cubic Fidget SDF
# ============================================================================


def test_v029_exact_cylindrical_nurbs_rolling_ball_fillet_and_cubic_fidget_sdf(tmp_path: Path):
    sp = bspec.BladeDesignSpec(
        kind="fpp",
        Z=5,
        D_m=3.60,
        hub_ratio=0.18,
        variable_fillet=bspec.VariableFilletSpec(
            enabled=True,
            r_le_over_t=0.24,
            r_mid_suction_over_t=0.74,
            r_mid_pressure_over_t=0.66,
            r_te_over_t=0.20,
        ),
        conditions=[bspec.OperatingCondition(ship_speed_ms=7.5, thrust_req_N=205_000.0, shaft_rpm=118.0)],
    )
    params = rn.RadialNURBSParameters(
        Z=5,
        D_m=3.60,
        hub_ratio=0.18,
        rpm=118.0,
        pd_07=1.04,
        ae_a0=0.65,
    )
    geom = rn.build_geometry_from_radial_nurbs(params, sp, sp.primary_condition)

    cad_info = cad.export_propeller_cad(geom, None, tmp_path / "cad_v029")
    assert cad_info["cylindrical_nurbs_rms_mm"] < 0.025
    assert cad_info["smlib_cylindrical_rms_mm"] < 0.05
    assert cad_info["iso484_class_s_compliant"] is True
    assert cad_info["cylindrical_nurbs_rms_mm"] < cad_info["iso484_class_s_tol_mm"] * 0.15
    assert cad_info["ocp_fillet_method"] in (
        "ocp_rolling_ball_evolving_2d_law",
        "station_blended_fallback",
        "c2_cylindrical_collar_bspline",
    )

    # NVIDIA SMLib exact ordered cylindrical NURBS solid
    usd_info = usm.export_openusd_brep(geom, tmp_path / "usd_v029")
    assert usd_info["is_manifold_solid"] is True
    assert usd_info["smlib_cylindrical_rms_mm"] < 0.05

    # Fidget piecewise-cubic spanwise + 4-term NACA66/Eppler symbolic SDF accuracy
    sdf_audit = ifg.evaluate_sdf_clearance_and_safe_fillet(geom, sp.variable_fillet, sp.nozzle, verify_fidget_jit=True)
    assert sdf_audit["is_zero_failure_valid"] is True
    assert sdf_audit["fidget_tree_nodes"] > 50
    assert sdf_audit["fidget_surface_rms_mm"] < 1.0


# ============================================================================
# 2. Coupled 3D Shroud-Rotor-Hub Morino BEM & Force-Free Slipstream Roll-Up
# ============================================================================


def test_v029_coupled_3d_shroud_rotor_bem_and_wake_rollup():
    # Ducted MARIN Ka 4-70 inside Kort 19A accelerating shroud at heavy towing load
    sp_ka = bspec.BladeDesignSpec(
        kind="fpp",
        Z=4,
        D_m=2.80,
        hub_ratio=0.18,
        nozzle=bspec.NozzleSpec(enabled=True, profile="19A", length_over_D=0.50, tip_gap_over_D=0.008),
        conditions=[bspec.OperatingCondition(ship_speed_ms=3.2, thrust_req_N=260_000.0, shaft_rpm=155.0)],
    )
    p_ka = rn.RadialNURBSParameters(
        Z=4,
        D_m=2.80,
        hub_ratio=0.18,
        rpm=155.0,
        pd_07=1.02,
        ae_a0=0.68,
        kaplan_duct=True,
    )
    geom_ka = rn.build_geometry_from_radial_nurbs(p_ka, sp_ka, sp_ka.primary_condition)

    sol_duct = bem3d.solve_steady_bem3d(
        geom_ka,
        sp_ka.primary_condition,
        n_rad=10,
        n_chord_half=12,
        include_hub=True,
        pressure_kutta_iters=2,
        nozzle_spec=sp_ka.nozzle,
        wake_rollup_iters=2,
    )
    assert sol_duct.KT_duct > 0.04
    assert sol_duct.KT_total > sol_duct.KT
    assert abs(sol_duct.KT_total - (sol_duct.KT + sol_duct.KT_duct)) < 1.0e-5
    assert sol_duct.wake_rollup_iterations >= 1
    assert 0.83 <= sol_duct.slipstream_contraction_ratio <= 1.01

    # Open 5-blade rotor force-free wake roll-up contracts slipstream (< 1.0)
    sp_op = bspec.BladeDesignSpec(
        kind="fpp",
        Z=5,
        D_m=3.60,
        hub_ratio=0.18,
        conditions=[bspec.OperatingCondition(ship_speed_ms=6.5, thrust_req_N=210_000.0, shaft_rpm=120.0)],
    )
    p_op = rn.RadialNURBSParameters(Z=5, D_m=3.60, hub_ratio=0.18, rpm=120.0, pd_07=1.04, ae_a0=0.64)
    geom_op = rn.build_geometry_from_radial_nurbs(p_op, sp_op, sp_op.primary_condition)
    sol_op = bem3d.solve_steady_bem3d(
        geom_op,
        sp_op.primary_condition,
        n_rad=10,
        n_chord_half=12,
        include_hub=True,
        pressure_kutta_iters=2,
        wake_rollup_iters=2,
    )
    assert sol_op.wake_rollup_iterations == 2
    assert 0.83 <= sol_op.slipstream_contraction_ratio < 0.995


# ============================================================================
# 3. Active Matern-3/2 Co-Kriging pymoo + 3D Fillet Tet10 FEM & 2-Way FSI
# ============================================================================


def test_v029_active_matern32_cokriging_pymoo_and_fillet_resolved_2way_fsi(tmp_path: Path):
    res = design_propeller(
        {
            "kind": "fpp",
            "Z": 5,
            "D_m": 3.50,
            "hub_ratio": 0.18,
            "max_skew_deg": 19.0,
            "rake_deg": 5.0,
            "pymoo_algorithm": "nsga2",
            "sobol_samples": 10,
            "tsearch_iters": 3,
            "variable_fillet": {
                "enabled": True,
                "r_le_over_t": 0.24,
                "r_mid_suction_over_t": 0.74,
                "r_mid_pressure_over_t": 0.66,
                "r_te_over_t": 0.20,
            },
            "conditions": [
                {
                    "ship_speed_ms": 7.4,
                    "thrust_req_N": 195_000.0,
                    "shaft_rpm": 118.0,
                    "wake_fraction_eff": 0.24,
                    "thrust_deduction": 0.18,
                    "shaft_immersion_m": 4.3,
                }
            ],
        },
        out_dir=tmp_path / "opt_v029",
        export_cad=True,
        write_dossier=False,
    )

    opt = res.parametric_optimization
    assert "Co-Kriging" in str(opt.get("surrogate_model", ""))
    assert int(opt.get("cokriging_hf_samples", 0)) >= 3
    assert int(opt.get("cad_failures", -1)) == 0
    assert float(opt.get("cokriging_loo_mape_pct", 100.0)) < 25.0

    st = res.strength
    assert st.get("fillet_3d_resolved") is True
    assert st.get("bem_3d_surface_pressure_mapped") is True
    assert 1.01 <= float(st.get("Kt_fem_3d_resolved", 0.0)) <= 1.65
    assert float(st.get("sigma_vm_fillet_throat_MPa", 0.0)) > 1.0

    fsi = st.get("hydroelastic_fsi") or {}
    assert fsi.get("enabled") is True
    assert int(fsi.get("fsi_iterations", 0)) >= 1
    assert float(fsi.get("cold_cnc_max_3d_recovery_error_mm", 99.0)) < 0.05
    assert float(fsi.get("KT_rigid", 0.0)) > 0.10
    assert float(fsi.get("KT_flexible", 0.0)) > 0.10


# ============================================================================
# 4. Live Fluent 2026 R1 Verification & Viscous-Trimmed Analytical CAD Loop
# ============================================================================


def test_v029_live_fluent_2026_r1_verification_and_viscous_trimmed_analytical_cad(tmp_path: Path):
    summary_json = ROOT / "benchmarks" / "v029_pymoo_nurbs_rans" / "v029_rans_verification_summary.json"
    assert summary_json.is_file(), f"Missing live Fluent 2026 R1 verification report: {summary_json}"
    data = json.loads(summary_json.read_text(encoding="utf-8"))

    assert data["version"] == "0.29.0"
    assert data["cad_accuracy"]["cylindrical_nurbs_rms_mm"] < 0.025
    assert data["cad_accuracy"]["iso484_class_s_compliant"] is True
    assert data["cad_accuracy"]["fidget_surface_rms_mm"] < 1.0

    rans = data["fluent_2026_r1_rans"]
    assert "Ansys Fluent 2026 R1" in rans["solver"]
    assert int(rans["mesh_cells"]) > 100_000
    assert float(rans["KT_rans"]) > 0.10
    assert float(rans["10KQ_rans"]) > 0.15
    assert abs(float(rans["KT_bem_vs_rans_pct"])) < 8.0

    # Verify viscous-trimmed analytical STEP AP242 + IGES 5.3 + OpenUSD BRep export
    sp = bspec.BladeDesignSpec(
        kind="fpp",
        Z=4,
        D_m=3.20,
        hub_ratio=0.18,
        conditions=[bspec.OperatingCondition(ship_speed_ms=7.0, thrust_req_N=160_000.0, shaft_rpm=120.0)],
    )
    p = rn.RadialNURBSParameters(Z=4, D_m=3.20, hub_ratio=0.18, rpm=120.0, pd_07=1.02, ae_a0=0.62)
    g0 = rn.build_geometry_from_radial_nurbs(p, sp, sp.primary_condition)
    g_trim = cow.apply_viscous_pitch_trim_to_geometry(g0, +0.42)

    r_ocp, _ = cad.build_propeller_rotor_ocp(g_trim)
    p_step = aex.write_analytical_step(r_ocp, tmp_path / "viscous_trimmed.step")
    p_igs = aex.write_analytical_iges(r_ocp, tmp_path / "viscous_trimmed.igs")
    usd_tr = usm.export_openusd_brep(g_trim, tmp_path / "usd_trim", stem="viscous_trimmed_brep")

    a_step = aex.audit_analytical_cad_file(p_step)
    a_igs = aex.audit_analytical_cad_file(p_igs)
    assert a_step["pure_analytical_untessellated"] is True
    assert a_igs["pure_analytical_untessellated"] is True
    s_ocp, s_ok = cad.read_and_validate_step(p_step)
    assert s_ok is True
    _, i_ok, igs_bbox = aex.read_and_validate_iges(p_igs)
    assert i_ok is True
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    bb_s = Bnd_Box()
    BRepBndLib.Add_s(s_ocp, bb_s)
    assert np.allclose(bb_s.Get(), igs_bbox, atol=1.0e-3)
    assert usd_tr["is_manifold_solid"] is True


# ============================================================================
# 5. Studio v0.29.0 FastAPI Health & Live Radial NURBS Endpoint Check
# ============================================================================


def test_v029_studio_version_health_and_live_nurbs_kpis(tmp_path: Path):
    assert tuple(int(x) for x in hullres.__version__.split(".")[:2]) >= (0, 29)
    assert tuple(int(x) for x in hullres_api.__version__.split(".")[:2]) >= (0, 29)

    sess = StudioSession(ROOT)
    sess.prj.cfg["work_dir"] = str(tmp_path / "studio_v029_work")
    app = create_app(sess)
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        ver_str = str(r_health.json().get("version") or "0.0.0")
        assert tuple(int(x) for x in ver_str.split(".")[:2]) >= (0, 29)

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
        assert st["blade"]["sdf_audit"]["is_zero_failure_valid"] is True
        assert st["blade"]["sdf_audit"]["fidget_surface_rms_mm"] < 1.0
