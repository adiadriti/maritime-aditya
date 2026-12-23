"""
test_bd18_closed_loop_eri_urn_mitigation.py — Automated verification of Closed-Loop Sheet-Cavity Erosion (ERI),
Tip-Vortex Inception (CIS), and Broadband Underwater Radiated Noise (URN) Auto-Mitigation (Milestone BD-18).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from hullres.blade import (
    BladeDesignSpec,
    FSplineBladeParameters,
    OperatingCondition,
    build_fspline_geometry,
    cavitation_urn,
    design_propeller,
    mitigate_cavitation_erosion_and_urn,
    strength,
    wake_scaling,
)


def _steep_cruiser_stern_wake(hub_ratio: float = 0.18) -> wake_scaling.WakeField3D:
    """Construct a realistic single-screw Cruiser-Stern wake with a sharp 12-o'clock sternframe peak (w_max ~ 0.54)."""
    xr = np.linspace(hub_ratio, 1.0, 15)
    th = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    # Narrow Gaussian 12-o'clock wake shadow growing toward outer hull boundary layer
    dth = np.minimum(th, 2.0 * math.pi - th)
    outer_amp = 0.08 + 0.34 * ((xr - hub_ratio) / max(1.0 - hub_ratio, 1e-6)) ** 1.25
    w_a = 0.13 + outer_amp[:, None] * np.exp(-((dth[None, :] / math.radians(24.0)) ** 2))
    w_t = 0.04 * np.sin(th)[None, :] * np.ones_like(xr)[:, None]
    w_r = np.zeros_like(w_a)
    return wake_scaling.WakeField3D(r_over_R=xr, theta_rad=th, w_a=w_a, w_t=w_t, w_r=w_r, hand="right", source="cruiser_test")


def test_bd18_1_direct_closed_loop_eri_and_urn_mitigation_on_heavy_cruiser_wake():
    cond = OperatingCondition(
        name="heavy_cruiser",
        ship_speed_ms=8.15,
        thrust_req_N=326_000.0,
        shaft_rpm=124.0,
        wake_fraction_eff=0.16,
        thrust_deduction=0.18,
        shaft_immersion_m=3.38,
    )
    spec = BladeDesignSpec(
        kind="fpp",
        Z=5,
        D_m=3.68,
        hub_ratio=0.18,
        hand="right",
        material="Cu3_NAB",
        class_society="DNV+ABS",
        optimize_skew=True,
        allow_tip_rake=True,
        urn_notation="DNV_SILENT_E",
        conditions=[cond],
    )
    wake = _steep_cruiser_stern_wake(hub_ratio=0.18)

    # Deliberately narrow, lightly skewed, loaded-tip starting blade -> elevated 12-o'clock ERI & URN excess
    p_narrow = FSplineBladeParameters(
        Z=5,
        D_m=3.68,
        hub_ratio=0.18,
        rpm=124.0,
        pd_07=1.36,
        dpd_root=0.0,
        dpd_tip=0.0,
        ae_a0=0.55,
        r_cmax=0.64,
        c_root_ratio=0.58,
        skew_tip_deg=16.0,
        tip_rake_over_D=0.0,
        rooftop_a=0.75,
    )
    geom_narrow = build_fspline_geometry(p_narrow, spec, cond, wake)
    g_base, b_base, _, _ = cavitation_urn._trim_bem3d_and_enforce_scantlings(
        geom_narrow, spec, cond, wake, n_rad=10, n_chord_half=12, max_trim_iters=5,
    )
    bun_init = cavitation_urn.evaluate_cavitation_urn_bundle(
        g_base, cond, wake=wake, notation="DNV_SILENT_E", n_propellers=1,
        n_rad=10, n_chord_half=14, n_azimuth=24, max_cavity_iters=4,
    )
    eri_init = float(bun_init["erosion"]["erosion_risk_index"])
    assert eri_init >= 0.75, f"Expected elevated unmitigated ERI >= 0.75, got {eri_init:.3f}"

    g_mit, b_mit, bun_mit, rep = mitigate_cavitation_erosion_and_urn(
        g_base,
        spec,
        cond,
        wake=wake,
        bem_sol=b_base,
        baseline_bundle=bun_init,
        target_eri=0.65,
        require_urn_compliance=True,
        allow_rpm_shift=True,
        max_iters=6,
    )

    assert rep["triggered"] is True
    assert rep["improved"] is True
    assert rep["final_eri"] < 0.65, f"Expected mitigated ERI < 0.65, got {rep['final_eri']:.4f}"
    assert rep["eri_reduction_pct"] > 50.0
    assert bun_mit["erosion"]["risk_classification"] in ("minimal", "low", "moderate")
    assert rep["final_urn_margin_dB"] > rep["initial_urn_margin_dB"] + 3.0
    assert rep["final_oaspl_dB"] < rep["initial_oaspl_dB"] - 2.5
    assert rep["final_cis_kn"] > rep["initial_cis_kn"]
    assert g_mit.expanded_area_ratio > g_base.expanded_area_ratio + 0.10

    # Exact thrust preservation & simultaneous DNV+ABS scantling compliance
    rel_t_err = abs(float(b_mit.T_N) - float(cond.thrust_req_N)) / float(cond.thrust_req_N)
    assert rel_t_err <= 0.020, f"Expected thrust error <= 2%, got {100.0 * rel_t_err:.2f}%"
    p_kw = float(b_mit.Q_Nm * b_mit.omega_rad_s) / 1000.0
    sc_rep = strength.evaluate_geometry_scantlings(
        g_mit, P_kW=p_kw, N_rpm=float(cond.shaft_rpm), material="Cu3_NAB", class_society="DNV+ABS",
    )
    assert sc_rep["scantlings_passed"] is True


def test_bd18_2_end_to_end_twin_screw_synthesis_silent_e_and_low_eri(tmp_path: Path):
    spec_dict = {
        "kind": "fpp",
        "Z": 5,
        "D_m": 3.11,
        "hub_ratio": 0.18,
        "n_propellers": 2,
        "twin_hand": "outward",
        "shaft_inclination_deg": 3.5,
        "material": "Cu3_NAB",
        "class_society": "DNV+ABS",
        "optimize_skew": True,
        "allow_tip_rake": True,
        "enable_nonlinear_cavity_urn": True,
        "auto_mitigate_cavitation_urn": True,
        "max_eri_limit": 0.65,
        "urn_notation": "DNV_SILENT_E",
        "engine": {"mode": "free_rpm"},
        "conditions": [{
            "name": "design",
            "ship_speed_ms": 7.26,
            "thrust_req_N": 184_700.0,
            "shaft_rpm": None,
            "wake_fraction_eff": 0.148,
            "thrust_deduction": 0.14,
            "shaft_immersion_m": 4.32,
        }],
    }
    res = design_propeller(spec_dict, out_dir=tmp_path / "twin_mitig", export_cad=False, write_dossier=True)
    assert res.converged is True
    assert res.strength["class_compliant"] is True
    eri_val = float(res.cavitation_urn["erosion"]["erosion_risk_index"])
    assert eri_val < 0.65
    assert not any("Elevated cavitation collapse flux" in w for w in res.warnings)
    assert "mitigation" in res.cavitation_urn
    assert float(res.cavitation_urn["urn"]["margin_to_limit_dB"]) >= -0.5


def test_bd18_3_fixed_rpm_supercavitating_overload_respects_locked_rpm_and_blocks_certification():
    spec_overload = {
        "kind": "fpp",
        "Z": 3,
        "D_m": 1.35,
        "hub_ratio": 0.18,
        "enable_nonlinear_cavity_urn": True,
        "auto_mitigate_cavitation_urn": True,
        "engine": {"mode": "fixed_mcr", "rpm_mcr": 640.0, "light_running_margin": 0.0, "engine_margin": 0.0},
        "conditions": [{
            "name": "extreme_overload",
            "ship_speed_ms": 12.8,
            "thrust_req_N": 95_000.0,
            "shaft_rpm": 640.0,
            "wake_fraction_eff": 0.18,
            "shaft_immersion_m": 1.25,
        }],
    }
    res = design_propeller(spec_overload, export_cad=False, write_dossier=False)
    # Locked 640 RPM (45.2 m/s tip speed at 1.25 m depth) must NOT be altered and must still fail certification!
    assert math.isclose(float(res.spec.primary_condition.shaft_rpm or 0.0), 640.0, rel_tol=1e-6)
    assert res.geometry_running.expanded_area_ratio <= 0.72
    assert float(res.cavitation_urn["erosion"]["erosion_risk_index"]) >= 2.50
    assert res.converged is False
