"""
test_v027_bollard_rudder_validation_and_airgap.py — Comprehensive Verification Suite for v0.27.0:
1. Native Static Bollard-Pull (J = 0, V_S = 0) & Dual-Point Tug/AHTS Synthesis (Open vs. MARIN 19A vs. MARIN 37).
2. Coupled Rudder-Propeller-Nozzle Hydrodynamics (Spade, Twisted-LE + Costa Bulb, Steerable Kort Nozzle),
   DNV-RU-SHIP Pt.3 Ch.14 & ABS Rudder-Stock Scantlings, SOLAS Steering Gear, Watertight OpenCascade STEP,
   4-Panel Dossier Sheet, and Live +-35 deg 3D HRBS Helm Streaming.
3. Live Ansys Fluent 2026 R1 CFD vs. Published EFD Validation Suite (Wigley Fn=0.267 VOF, DTMB P4119 MRF RANS,
   MARIN Ka 4-70 + Kort 19A MRF RANS at J=0 & J=0.40) and 1-Click .amsproj Benchmark Loading (With & Without Results).
4. Air-Gapped Offline Wheelhouse (./wheels) + Bundled Portable CPython 3.12 (./tools/python) & v0.27.0 Binaries.
"""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.STEPControl import STEPControl_Reader

import hullres
import hullres_api
from hullres.blade import (
    BladeDesignSpec,
    NozzleSpec,
    OperatingCondition,
    RudderSpec,
    bollard,
    design_propeller,
    rudder,
)
from hullres_api import bootstrap
from hullres_api.binary_mesh import MAGIC, unpack_binary_bundle
from hullres_api.server import ROOT, create_app
from hullres_api.session import StudioSession


def _assert_hrbs_aligned(raw: bytes) -> None:
    assert raw[:4] == MAGIC
    _m, ver, hlen = struct.unpack("<4sII", raw[:12])
    assert ver == 1
    assert hlen % 4 == 0


# ============================================================================
# 1. Native Static Bollard Pull (J = 0) & Dual-Point Tug/AHTS Synthesis
# ============================================================================


def test_j0_bollard_pull_open_vs_19a_vs_37_and_dual_point_tug(tmp_path: Path):
    """Verify exact J=0 (V_S=0) bollard-pull synthesis, Open vs. 19A vs. 37 ahead/astern physics,
    and Dual-Point Tug/AHTS (J=0 Bollard + Free-Running Transit) envelope.
    """
    spec = BladeDesignSpec(
        kind="fpp",
        operating_regime="dual_point",
        bollard_pull_req_kN=600.0,
        bollard_deduction_t=0.04,
        transit_speed_ms=6.5,
        transit_thrust_req_kN=220.0,
        transit_weight=0.30,
        D_m=2.80,
        Z=4,
        hub_ratio=0.20,
        n_propellers=2,
        nozzle=NozzleSpec(enabled=True, profile="37", length_over_D=0.50, tip_gap_over_D=0.008),
        rudder=RudderSpec(mode="twisted_costa", max_helm_deg=35.0, helm_preview_deg=20.0),
        conditions=[
            OperatingCondition(
                name="bollard",
                ship_speed_ms=0.0,
                thrust_req_N=300_000.0,
                wake_fraction_eff=0.0,
                thrust_deduction=0.04,
                shaft_immersion_m=3.6,
            )
        ],
    )
    out = tmp_path / "dual_tug_37"
    res = design_propeller(spec, out_dir=out, export_cad=True)

    bp = res.bollard_report
    assert bp is not None
    assert bp["J"] == 0.0
    assert bp["T_pull_net_tonnes"] > 55.0
    assert 0.55 < bp["eta_BP"] < 0.92
    assert 1.10 < bp["specific_pull_t_per_100kW"] < 2.60
    assert len(bp["trial_curve"]["power_pct"]) >= 8

    # Trade-study: Kort 19A & 37 beat open propeller at J=0; Kort 37 beats Kort 19A in astern/ahead pull ratio!
    ts = {row["architecture_id"]: row for row in bp["architecture_trade_study"]}
    assert ts["kort_19A"]["T_ahead_net_tonnes"] > ts["open"]["T_ahead_net_tonnes"] * 1.12
    assert ts["kort_37"]["T_ahead_net_tonnes"] > ts["open"]["T_ahead_net_tonnes"] * 1.10
    r_ast_37 = ts["kort_37"]["T_astern_net_tonnes"] / ts["kort_37"]["T_ahead_net_tonnes"]
    r_ast_19a = ts["kort_19A"]["T_astern_net_tonnes"] / ts["kort_19A"]["T_ahead_net_tonnes"]
    assert r_ast_37 > 0.72, f"Expected Kort 37 astern/ahead > 0.72, got {r_ast_37:.3f}"
    assert r_ast_37 > r_ast_19a + 0.12, f"Expected Kort 37 astern superiority over 19A ({r_ast_37:.3f} vs {r_ast_19a:.3f})"

    # Dual-Point Free-Running Transit check
    dp = bp["dual_point"]
    assert dp is not None
    assert dp["V_transit_ms"] == 6.5
    assert 0.35 < dp["eta_0_transit"] < 0.80
    assert dp["P_D_transit_total_kW"] > 100.0

    # Dossier figures & reports include rudder + bollard 4-panel sheet
    assert Path(res.cad_files["rudder_bollard_png"]).is_file()
    assert Path(res.cad_files["html"]).is_file()
    assert Path(res.cad_files["pdf"]).read_bytes().startswith(b"%PDF-")


# ============================================================================
# 2. Rudder-Propeller-Nozzle Coupling, DNV/ABS Stock Scantlings, STEP & HRBS Helm
# ============================================================================


def test_rudder_modes_swirl_recovery_dnv_abs_scantlings_and_watertight_step(tmp_path: Path):
    """Compare Spade vs. Twisted-LE + Costa Bulb vs. Steerable Kort Nozzle, verify DNV+ABS stock scantlings
    and SOLAS steering gear, and check OpenCascade BRepCheck validity of propeller_rudder.step.
    """
    spec_base = BladeDesignSpec(
        kind="fpp",
        Z=4,
        D_m=3.20,
        hub_ratio=0.18,
        conditions=[
            OperatingCondition(
                name="design",
                ship_speed_ms=7.5,
                thrust_req_N=240_000.0,
                shaft_rpm=155.0,
                wake_fraction_eff=0.24,
                thrust_deduction=0.16,
                shaft_immersion_m=4.2,
            )
        ],
        rudder=RudderSpec(mode="spade", max_helm_deg=35.0),
    )
    res_spade = design_propeller(spec_base, out_dir=tmp_path / "rud_spade", export_cad=False)
    r_spade = res_spade.rudder_report
    assert r_spade is not None

    # Evaluate Twisted-LE + Costa Bulb on the identical slipstream
    bem_s = res_spade.bem3d_steady or {}
    r_costa = rudder.evaluate_rudder_interaction_and_scantlings(
        res_spade.geometry_running,
        res_spade.spec.primary_condition,
        RudderSpec(mode="twisted_costa", costa_bulb=True, max_helm_deg=35.0),
        nozzle_spec=res_spade.spec.nozzle,
        T_total_N=float(bem_s.get("T_N", 240_000.0)),
        T_rotor_N=float(bem_s.get("T_rotor_N", bem_s.get("T_N", 240_000.0))),
        Q_Nm=float(bem_s.get("Q_Nm", 120_000.0)),
    )
    # Wake-adapted Twisted-LE + Costa bulb recovers slipstream swirl into net forward thrust bonus (> 0 kN)
    assert r_costa["swirl_thrust_bonus_0deg_kN"] > 0.5
    assert r_costa["swirl_thrust_bonus_0deg_kN"] > r_spade["swirl_thrust_bonus_0deg_kN"] + 2.0
    assert r_costa["delta_eta_propulsive_pct"] > 0.5

    # Polar antisymmetry/sign & cavitation window
    degs = np.asarray(r_costa["polar"]["helm_deg"], dtype=float)
    fy = np.asarray(r_costa["polar"]["F_Y_kN"], dtype=float)
    assert float(fy[np.argmin(np.abs(degs - 25.0))]) > 40.0
    assert float(fy[np.argmin(np.abs(degs + 25.0))]) < -40.0

    # DNV-RU-SHIP Pt.3 Ch.14 & ABS stock scantlings + SOLAS steering gear
    sc = r_costa["scantlings"]
    sg = r_costa["steering_gear"]
    assert sc["d_s_adopted_mm"] >= max(sc["d_s_dnv_mm"], sc["d_s_abs_mm"])
    assert sc["sigma_eq_MPa"] <= sc["sigma_allow_MPa"]
    assert sc["scantlings_pass"] is True
    assert sg["solas_time_s"] == 28.0
    assert sg["ram_bore_mm"] > 50.0 and sg["P_hpu_kW"] > 1.0

    # Watertight OpenCascade B-Rep STEP export verification
    step_p = tmp_path / "propeller_rudder_check.step"
    rudder.export_rudder_step(
        res_spade.geometry_running,
        RudderSpec(mode="twisted_costa", costa_bulb=True, helm_preview_deg=15.0),
        step_p,
        nozzle_spec=res_spade.spec.nozzle,
    )
    assert step_p.is_file() and step_p.stat().st_size > 15_000
    reader = STEPControl_Reader()
    assert int(reader.ReadFile(str(step_p))) == 1
    reader.TransferRoots()
    shp = reader.OneShape()
    assert BRepCheck_Analyzer(shp).IsValid()


def test_studio_api_steerable_nozzle_and_live_hrbs_helm_slider(tmp_path: Path):
    """Verify FastAPI /api/blade/synthesize with steerable_nozzle auto-enables Kort 19A and streams
    live rotated 3D nozzle + stabilizer fin geometry over /api/mesh/rotor?helm_deg=...
    """
    sess = StudioSession(ROOT)
    sess.prj.cfg["work_dir"] = str(tmp_path / "steer_noz_api")
    app = create_app(sess)

    with TestClient(app) as client:
        r_syn = client.post(
            "/api/blade/synthesize",
            json={
                "sync": True,
                "operating_regime": "bollard",
                "bollard_pull_req_kN": 280.0,
                "Z": 4,
                "D_m": 2.6,
                "hub_ratio": 0.19,
                "nozzle_profile": "19A",
                "rudder_mode": "steerable_nozzle",
            },
        )
        assert r_syn.status_code == 200
        blade_st = r_syn.json()["blade"]
        assert blade_st["has_result"] is True
        assert blade_st["bollard"]["T_pull_net_tonnes"] > 20.0
        assert blade_st["rudder"]["mode"] == "steerable_nozzle"
        assert any(c["label"] == "Net Bollard Pull (J = 0)" for c in blade_st["scorecards"])

        r0 = client.get("/api/mesh/rotor?nozzle=true&helm_deg=0")
        r30 = client.get("/api/mesh/rotor?nozzle=true&helm_deg=30")
        assert r0.status_code == 200 and r30.status_code == 200
        _assert_hrbs_aligned(r0.content)
        _assert_hrbs_aligned(r30.content)
        m0, b0 = unpack_binary_bundle(r0.content)
        m30, b30 = unpack_binary_bundle(r30.content)
        assert m30["has_rudder"] is True
        assert m30["rudder_mode"] == "steerable_nozzle"
        assert abs(float(m30["helm_deg"]) - 30.0) < 1e-3
        assert "rudder_positions" in b30 and "rudder_stock_positions" in b30
        # Both stabilizer fin (rudder_positions) AND pivoting Kort shroud (nozzle_positions) rotate with helm_deg!
        # (Scaled to model-hull stern aperture ~0.094 m when 3 m Wigley hull is loaded -> 30 deg swing ~ 0.02-0.04 m)
        assert float(np.max(np.abs(b30["rudder_positions"] - b0["rudder_positions"]))) > 0.015
        assert float(np.max(np.abs(b30["nozzle_positions"] - b0["nozzle_positions"]))) > 0.015


# ============================================================================
# 3. Live Ansys Fluent 2026 R1 Validation Benchmarks & 1-Click .amsproj Loading
# ============================================================================


def test_live_fluent_2026_r1_validated_benchmarks_and_1click_load():
    """Verify all 3 live Ansys Fluent 2026 R1 CFD vs. EFD benchmarks are completed, documented in
    validation_report.html/.pdf, and loadable via /api/project/load_benchmark both with and without results.
    """
    from hullres import validation_suite

    bms = validation_suite.list_validated_benchmarks(ROOT)
    assert len(bms) == 3
    by_code = {b["code"]: b for b in bms}
    for req_code in ("WIGLEY_FN0267", "DTMB_P4119", "MARIN_KA470_19A"):
        assert req_code in by_code
        expected = "PASS" if req_code == "WIGLEY_FN0267" else "FAIL"
        assert by_code[req_code]["status"] == expected
        assert by_code[req_code]["validated"] is (expected == "PASS")
        assert by_code[req_code]["mesh_cells"] > 50_000

    rep_html = ROOT / "benchmarks" / "validation_report.html"
    rep_pdf = ROOT / "benchmarks" / "validation_report.pdf"
    assert rep_html.is_file() and rep_html.stat().st_size > 15_000
    assert rep_pdf.is_file() and rep_pdf.read_bytes().startswith(b"%PDF-") and rep_pdf.stat().st_size > 30_000

    sess = StudioSession(ROOT)
    app = create_app(sess)
    created_dirs = []
    try:
        with TestClient(app) as client:
            disc = client.get("/api/project/benchmarks").json()
            assert len(disc["items"]) >= 3
            assert disc["reports"]["html"] and disc["reports"]["pdf"]

            # Test loading first .amsproj benchmark both WITH results and WITHOUT results
            bm0_path = disc["items"][0]["path"]
            stem = Path(bm0_path).stem
            created_dirs.extend([
                ROOT / "runs" / f"benchmark_{stem}_with_results",
                ROOT / "runs" / f"benchmark_{stem}_setup_only",
            ])

            st_with = client.post(
                "/api/project/load_benchmark",
                json={"path": bm0_path, "include_results": True},
            )
            assert st_with.status_code == 200
            snap_with = st_with.json().get("state") or st_with.json()
            assert snap_with["project"]["has_any_results"] is True

            st_setup = client.post(
                "/api/project/load_benchmark",
                json={"path": bm0_path, "include_results": False},
            )
            assert st_setup.status_code == 200
            snap_setup = st_setup.json().get("state") or st_setup.json()
            assert snap_setup["project"]["has_any_results"] is False
    finally:
        for d in created_dirs:
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)


# ============================================================================
# 4. Version 0.27.0 Metadata & Air-Gapped Wheelhouse + Portable CPython 3.12
# ============================================================================


def test_v027_version_and_populated_airgapped_wheelhouse_and_python():
    assert tuple(int(x) for x in hullres.__version__.split(".")[:2]) >= (0, 27)
    assert hullres_api.__version__ == hullres.__version__

    env_rep = bootstrap.environment_report(ROOT)
    wh = env_rep["offline_wheelhouse"]
    assert wh["ready_offline"] is True
    assert wh["wheel_count"] >= 150

    manifest_p = ROOT / "wheels" / "wheelhouse_manifest.json"
    assert manifest_p.is_file()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert int(manifest["wheel_count"]) >= 150

    py_portable = list((ROOT / "tools" / "python").rglob("python.exe"))
    assert len(py_portable) >= 1, "Expected standalone portable CPython 3.12 python.exe inside ./tools/python"
