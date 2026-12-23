"""Unit & integration tests for BD-8: Parametric F-Spline Radial Curves, Reverse BladeAnalysis,
Propeller Free Format (``.pff``), Sobol DoE, Multi-Objective Pareto Front, and Hilleary ``TSearch`` 3D BEM Optimization.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from hullres.blade import (
    FSplineBladeParameters,
    analyze_blade_to_fspline,
    build_fspline_geometry,
    design_propeller,
    export_pff,
    fspline,
)
from hullres.blade.spec import BladeDesignSpec, OperatingCondition


def test_fspline_exact_area_pitch_skew_and_kappel_c2():
    xr = np.linspace(0.18, 1.0, 201)
    c_over_d = fspline.fspline_chord_outline(
        xr, hub_ratio=0.18, Z=5, ae_a0=0.665, r_cmax=0.67, c_root_ratio=0.62,
    )
    ae_integrated = (2.0 * 5.0 / math.pi) * float(np.trapezoid(c_over_d, xr))
    assert abs(ae_integrated - 0.665) < 1.5e-3
    assert np.all(c_over_d > 0.0)

    pd_arr = fspline.fspline_pitch_distribution(
        xr, hub_ratio=0.18, pd_07=1.085, dpd_root=-0.12, dpd_tip=-0.18,
    )
    pd_at_07 = float(np.interp(0.70, xr, pd_arr))
    assert abs(pd_at_07 - 1.085) < 1e-4
    assert pd_arr[-1] < pd_at_07

    sk_arr = fspline.fspline_balanced_skew_deg(
        xr, hub_ratio=0.18, skew_tip_deg=32.0, skew_belly_ratio=-0.20,
    )
    assert abs(sk_arr[0]) < 1e-6
    assert np.min(sk_arr) < -3.0  # forward-swept mid-span belly for spindle-torque balance
    assert abs(sk_arr[-1] - 32.0) < 1e-6

    rk_arr = fspline.fspline_kappel_rake_m(
        xr, D_m=4.0, hub_ratio=0.18, base_rake_deg=0.0, tip_rake_over_D=0.020,
    )
    assert np.allclose(rk_arr[xr <= 0.76], 0.0, atol=1e-12)
    assert abs(rk_arr[-1] - 0.020 * 4.0) < 1e-9


def test_fspline_blade_analysis_scantling_embedding_and_pff_export(tmp_path: Path):
    spec = BladeDesignSpec(
        Z=5,
        D_m=4.20,
        hub_ratio=0.18,
        material="Cu3_NAB",
        class_society="DNV+ABS",
        ice_class="IA",
        conditions=[OperatingCondition(
            ship_speed_ms=8.5,
            thrust_req_N=310_000.0,
            shaft_rpm=120.0,
            wake_fraction_eff=0.25,
            thrust_deduction=0.18,
            shaft_immersion_m=4.8,
        )],
    )
    cond = spec.primary_condition
    p_init = FSplineBladeParameters(
        Z=5, D_m=4.20, hub_ratio=0.18, rpm=120.0, pd_07=1.02, ae_a0=0.64,
        skew_tip_deg=29.0, tip_rake_over_D=0.015,
    )
    geom = build_fspline_geometry(p_init, spec, cond, wake=None)
    assert len(geom.stations) == spec.n_radial

    # Embedded scantling floor must satisfy simultaneous DNV + ABS + Ice IA rules by construction!
    from hullres.blade import strength
    sc_rep = strength.evaluate_geometry_scantlings(
        geom, P_kW=3200.0, N_rpm=120.0, material="Cu3_NAB",
        class_society="DNV+ABS", ice_class="IA", include_foundry_allowance=True,
    )
    assert sc_rep["scantlings_passed"] is True

    # Reverse-parametrize via BladeAnalysis and export GenericBlade .pff
    p_rec = analyze_blade_to_fspline(geom, rpm=120.0)
    assert p_rec.Z == 5
    assert abs(p_rec.D_m - 4.20) < 1e-6
    assert abs(p_rec.pd_07 - geom.pitch_07_over_D) < 1e-4
    assert abs(p_rec.skew_tip_deg - 29.0) < 0.5

    pff_path = Path(export_pff(geom, tmp_path / "test_blade.pff"))
    assert pff_path.is_file()
    txt = pff_path.read_text(encoding="utf-8")
    assert "BEGIN_RADIAL_TABLE" in txt and "END_RADIAL_TABLE" in txt
    assert f"NSTATIONS       {len(geom.stations)}" in txt
    assert "BEGIN_SECTION  0" in txt


def test_parametric_multi_stage_sobol_pareto_tsearch_optimization(tmp_path: Path):
    spec_dict = {
        "kind": "fpp",
        "Z": None,
        "Z_candidates": [4, 5, 6],
        "D_m": 3.80,
        "hub_ratio": 0.18,
        "material": "Cu3_NAB",
        "class_society": "DNV+ABS",
        "optimize_parametric": True,
        "sobol_samples": 14,
        "tsearch_iters": 4,
        "allow_tip_rake": True,
        "max_skew_deg": 32.0,
        "optimize_skew": True,
        "max_pressure_pulse_kPa": 3.0,
        "engine": {"mode": "free_rpm"},
        "conditions": [{
            "name": "design",
            "ship_speed_ms": 8.2,
            "thrust_req_N": 290_000.0,
            "shaft_rpm": None,
            "wake_fraction_eff": 0.27,
            "thrust_deduction": 0.19,
            "shaft_immersion_m": 3.6,
        }],
    }
    out_dir = tmp_path / "parametric_opt_run"
    res = design_propeller(spec_dict, out_dir=out_dir, export_cad=False, write_dossier=True)

    assert res.converged
    assert res.strength["class_compliant"] is True
    c_opt = res.parametric_optimization
    assert c_opt.get("enabled") is True
    assert c_opt["n_sobol_evaluated"] == 14
    assert len(c_opt["pareto_designs"]) >= 1
    assert len(c_opt["sensitivities"]) >= 5

    # 3D Morino BEM thrust must match required 290 kN within 3%
    assert abs(res.bem3d_steady["T_N"] - 290_000.0) / 290_000.0 < 0.03

    # Verify GenericBlade .pff and 4-panel Pareto optimization chart were generated
    assert "pff" in res.cad_files and Path(res.cad_files["pff"]).is_file()
    assert "parametric_optimization_png" in res.cad_files and Path(res.cad_files["parametric_optimization_png"]).is_file()
