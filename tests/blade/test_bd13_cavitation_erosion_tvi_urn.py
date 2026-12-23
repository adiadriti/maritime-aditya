"""
test_bd13_cavitation_erosion_tvi_urn.py — Verification of first-principles Non-Linear Coupled Sheet-Cavity BEM,
Multi-Zone Cavitation Erosion Risk Index (ERI), Viscous Vortex-Core Tip-Vortex Inception (TVI / CIS), and
29-Band Underwater Radiated Noise (URN) Source Level & Class Compliance (``hullres.blade.cavitation_urn``).
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np

from hullres.blade import benchmarks, fspline, spec, wake_scaling
from hullres.blade.cavitation_urn import (
    compute_coupled_erosion_risk_index,
    compute_tip_vortex_and_cis,
    compute_underwater_radiated_noise_urn,
    evaluate_cavitation_urn_bundle,
    solve_nonlinear_coupled_sheet_cavity_bem,
)


def _build_full_scale_ship_blade(
    D_m: float = 4.6,
    *,
    pd_07: float = 1.06,
    thrust_design_N: float = 320_000.0,
    tip_rake_over_D: float = 0.0,
    dpd_tip: float = -0.10,
    ae_a0: float = 0.65,
) -> tuple[spec.BladeGeometry, spec.BladeDesignSpec, spec.OperatingCondition]:
    cond = spec.OperatingCondition(
        name="ship_transit",
        ship_speed_ms=8.5,
        thrust_req_N=thrust_design_N,
        shaft_rpm=112.0,
        wake_fraction_eff=0.24,
        shaft_immersion_m=5.2,
    )
    b_spec = spec.BladeDesignSpec(
        Z=5,
        D_m=D_m,
        hub_ratio=0.18,
        hand="right",
        n_radial=15,
        conditions=[cond],
    )
    params = fspline.FSplineBladeParameters(
        Z=5,
        D_m=D_m,
        hub_ratio=0.18,
        rpm=112.0,
        pd_07=pd_07,
        dpd_root=-0.06,
        dpd_tip=dpd_tip,
        ae_a0=ae_a0,
        skew_tip_deg=26.0,
        tip_rake_over_D=tip_rake_over_D,
    )
    geom = fspline.build_fspline_geometry(params, b_spec, cond)
    return geom, b_spec, cond


def test_nonlinear_coupled_sheet_cavity_bem_monotonic_immersion_and_closure():
    geom, _, _ = _build_full_scale_ship_blade(D_m=4.6, dpd_tip=-0.04, ae_a0=0.58)
    wake = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.26, hub_ratio=geom.hub_ratio, hand="right")

    # Sweep shaft_immersion_m downward (lowering cavitation number sigma_n) at vigorous high-load operation
    immersions_m = [9.0, 4.5, 2.35]
    cav_peaks = []
    cav_means = []
    sols = []

    for h_imm in immersions_m:
        cond_h = spec.OperatingCondition(
            name=f"imm_{h_imm:.2f}m",
            ship_speed_ms=8.8,
            thrust_req_N=560_000.0,
            shaft_rpm=162.0,
            wake_fraction_eff=0.26,
            shaft_immersion_m=h_imm,
        )
        sol = solve_nonlinear_coupled_sheet_cavity_bem(
            geom,
            cond_h,
            wake=wake,
            n_rad=10,
            n_chord_half=14,
            n_azimuth=24,
            max_cavity_iters=5,
        )
        sols.append(sol)
        cav_peaks.append(float(np.max(sol["V_cavity_total_m3"])))
        cav_means.append(float(np.mean(sol["V_cavity_total_m3"])))

        # Riabouchinsky closure & physical non-negativity checks
        assert sol["riabouchinsky_closure_max_residual_m"] < 1e-9
        assert np.all(sol["max_delta_cav_mm"] >= 0.0)
        assert np.all(sol["delta_cav_back_m"] >= 0.0)
        assert np.all(sol["delta_cav_face_m"] >= 0.0)
        assert np.all(sol["V_cavity_total_m3"] >= 0.0)
        assert sol["cavitating_thrust_factor"] <= 1.0
        assert len(sol["convergence_history"]) >= 2

    # Cavity volume must increase strictly monotonically as shaft_immersion_m / sigma_n is reduced!
    assert cav_means[0] < cav_means[1] < cav_means[2]
    assert cav_peaks[0] < cav_peaks[1] < cav_peaks[2]

    # Heavy cavitation on the lowest-sigma case must trigger thrust breakdown (cavitating_thrust_factor < 1.0)
    heavy_sol = sols[-1]
    assert float(np.max(heavy_sol["back_cav_area_pct"])) > 15.0
    assert heavy_sol["cavitating_thrust_factor"] < 0.96
    assert heavy_sol["cavitating_thrust_factor"] < sols[0]["cavitating_thrust_factor"]


def test_coupled_erosion_risk_index_minimal_vs_high_cloud_shedding():
    geom, _, _ = _build_full_scale_ship_blade(D_m=4.6, dpd_tip=-0.12, ae_a0=0.66)
    wake = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.24, hub_ratio=geom.hub_ratio, hand="right")

    # 1. Lightly loaded, deeply submerged propeller -> minimal / low erosion risk
    cond_quiet = spec.OperatingCondition(
        name="submerged_light",
        ship_speed_ms=5.5,
        thrust_req_N=95_000.0,
        shaft_rpm=68.0,
        wake_fraction_eff=0.24,
        shaft_immersion_m=9.5,
    )
    cav_quiet = solve_nonlinear_coupled_sheet_cavity_bem(
        geom, cond_quiet, wake=wake, n_rad=10, n_chord_half=14, n_azimuth=24, max_cavity_iters=4,
    )
    eri_quiet = compute_coupled_erosion_risk_index(geom, cond_quiet, cav_quiet)
    assert eri_quiet["risk_classification"] in ("minimal", "low")
    assert eri_quiet["erosion_risk_index"] < 0.30
    assert not eri_quiet["cloud_shedding_detected"]

    # 2. Severely under-submerged high-RPM propeller -> elevated ERI & Callenaere cloud-shedding detection
    cond_severe = spec.OperatingCondition(
        name="undersubmerged_high_rpm",
        ship_speed_ms=8.2,
        thrust_req_N=680_000.0,
        shaft_rpm=188.0,
        wake_fraction_eff=0.28,
        shaft_immersion_m=2.35,
        wave_trough_m=0.45,
    )
    cav_severe = solve_nonlinear_coupled_sheet_cavity_bem(
        geom, cond_severe, wake=wake, n_rad=12, n_chord_half=16, n_azimuth=36, max_cavity_iters=5,
    )
    eri_severe = compute_coupled_erosion_risk_index(geom, cond_severe, cav_severe)

    assert eri_severe["erosion_risk_index"] > eri_quiet["erosion_risk_index"] + 0.35
    assert eri_severe["risk_classification"] in ("moderate", "high_erosion_danger")
    assert eri_severe["cloud_shedding_detected"] is True
    assert eri_severe["f_cloud_dominant_Hz"] > 5.0
    assert eri_severe["u_jet_max_ms"] > 20.0
    assert np.max(eri_severe["radial_erosion_flux_kW_m2"]) > 12.0
    assert math.isclose(eri_severe["face_penalty_factor"], 1.8, rel_tol=1e-9)
    assert len(eri_severe["mitigation_advice"]) >= 1


def test_tip_vortex_and_cis_tip_unloading_kappel_rake_and_pbcf():
    # Baseline loaded-tip blade (no tip rake, heavier tip pitch) vs quiet tip-unloaded Kappel tip-rake blade
    geom_loaded, _, cond = _build_full_scale_ship_blade(D_m=4.6, tip_rake_over_D=0.0, dpd_tip=+0.02, ae_a0=0.64)
    geom_kappel, _, _ = _build_full_scale_ship_blade(D_m=4.6, tip_rake_over_D=0.026, dpd_tip=-0.18, ae_a0=0.64)
    wake = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.24, hub_ratio=geom_loaded.hub_ratio, hand="right")

    tvi_loaded = compute_tip_vortex_and_cis(geom_loaded, cond, wake=wake, pbcf_enabled=False)
    tvi_kappel = compute_tip_vortex_and_cis(geom_kappel, cond, wake=wake, pbcf_enabled=True)

    # Tip-vortex CIS must strictly govern below suction-sheet CIS on marine propellers
    assert tvi_loaded["cis_tip_vortex_kn"] < tvi_loaded["cis_suction_sheet_kn"]
    assert tvi_loaded["governing_mechanism"] == "tip_vortex"

    # Tip unloading + Kappel tip-rake must diffuse vortex core & significantly raise cis_tip_vortex_kn!
    assert tvi_kappel["k_kappel"] < 0.70
    assert tvi_kappel["cis_tip_vortex_kn"] > tvi_loaded["cis_tip_vortex_kn"] * 1.20

    # PBCF must provide exact +25% hub-vortex CIS gain on identical geometry
    tvi_no_pbcf = compute_tip_vortex_and_cis(geom_loaded, cond, wake=wake, pbcf_enabled=False)
    tvi_with_pbcf = compute_tip_vortex_and_cis(geom_loaded, cond, wake=wake, pbcf_enabled=True)
    assert math.isclose(
        tvi_with_pbcf["cis_hub_vortex_kn"],
        1.25 * tvi_no_pbcf["cis_hub_vortex_kn"],
        rel_tol=1e-6,
    )

    # Also cross-check DTMB P4119 benchmark propeller ordering (cis_tip_vortex_kn < cis_suction_sheet_kn)
    bm = benchmarks.get_benchmark("P4119")
    geom_p4119 = bm.geometry_builder(15)
    cond_p4119 = bm.operating_condition()
    tvi_p4119 = compute_tip_vortex_and_cis(geom_p4119, cond_p4119)
    assert tvi_p4119["cis_tip_vortex_kn"] < tvi_p4119["cis_suction_sheet_kn"]


def test_underwater_radiated_noise_urn_29_bands_inception_jump_and_silent_compliance():
    # Quiet SILENT-R fishery/research propeller (lightly cambered, tip unloaded + Kappel tip rake)
    geom_quiet, _, _ = _build_full_scale_ship_blade(
        D_m=4.4, pd_07=0.98, thrust_design_N=135_000.0, tip_rake_over_D=0.028, dpd_tip=-0.16, ae_a0=0.68,
    )
    wake = wake_scaling.WakeField3D.twin_screw_parametric(w_mean=0.14, hub_ratio=geom_quiet.hub_ratio, hand="right")

    # 1. Sub-CIS quiet acoustic survey speed (~6.8 knots < CIS ~10+ knots at shock-free J = 0.78)
    cond_sub_cis = spec.OperatingCondition(
        name="silent_r_survey",
        ship_speed_ms=3.5,
        thrust_req_N=48_000.0,
        shaft_rpm=52.0,
        wake_fraction_eff=0.14,
        shaft_immersion_m=6.8,
    )
    tvi_sub = compute_tip_vortex_and_cis(geom_quiet, cond_sub_cis, wake=wake, pbcf_enabled=True)
    assert tvi_sub["inception_free_at_design"] is True
    cav_sub = solve_nonlinear_coupled_sheet_cavity_bem(
        geom_quiet, cond_sub_cis, wake=wake, n_rad=10, n_chord_half=14, n_azimuth=24, max_cavity_iters=3,
    )
    urn_sub_r = compute_underwater_radiated_noise_urn(
        geom_quiet, cond_sub_cis, cav_sub, tvi_sub, notation="DNV_SILENT_R", n_propellers=1,
    )
    urn_sub_e = compute_underwater_radiated_noise_urn(
        geom_quiet, cond_sub_cis, cav_sub, tvi_sub, notation="DNV_SILENT_E", n_propellers=1,
    )

    # Exact 29 standard ISO/ANSI 1/3-octave bands from 10 Hz to 20,000 Hz
    f_c = urn_sub_r["f_center_hz"]
    assert len(f_c) == 29
    assert math.isclose(float(f_c[0]), 10.0, rel_tol=1e-9)
    assert math.isclose(float(f_c[-1]), 20000.0, rel_tol=1e-9)
    assert np.all(np.diff(f_c) > 0.0)
    assert len(urn_sub_r["spl_third_octave_dB"]) == 29
    assert len(urn_sub_r["spl_1hz_dB"]) == 29
    assert np.isfinite(urn_sub_r["band_63Hz_dB"]) and np.isfinite(urn_sub_r["band_125Hz_dB"])

    # Sub-CIS BPM turbulent TE broadband maintains realistic physical floor (~115–138 dB) & passes SILENT-R / SILENT-E
    assert 112.0 <= urn_sub_r["oaspl_dB_re_1uPa_1m"] <= 138.0
    assert urn_sub_r["compliant"] is True and urn_sub_r["margin_to_limit_dB"] > 0.0
    assert urn_sub_e["compliant"] is True and urn_sub_e["margin_to_limit_dB"] > 0.0

    # 2. Above-CIS cavitating sprint condition -> substantial URN jump (> +8 dB) & non-compliance with strict SILENT-R/E
    cond_cav_sprint = copy.deepcopy(cond_sub_cis)
    cond_cav_sprint.name = "cavitating_sprint"
    cond_cav_sprint.ship_speed_ms = 11.2
    cond_cav_sprint.shaft_rpm = 175.0
    cond_cav_sprint.thrust_req_N = 560_000.0
    cond_cav_sprint.shaft_immersion_m = 3.0

    tvi_sprint = compute_tip_vortex_and_cis(geom_quiet, cond_cav_sprint, wake=wake, pbcf_enabled=False)
    assert tvi_sprint["inception_free_at_design"] is False
    cav_sprint = solve_nonlinear_coupled_sheet_cavity_bem(
        geom_quiet, cond_cav_sprint, wake=wake, n_rad=10, n_chord_half=14, n_azimuth=24, max_cavity_iters=4,
    )
    urn_sprint_r = compute_underwater_radiated_noise_urn(
        geom_quiet, cond_cav_sprint, cav_sprint, tvi_sprint, notation="DNV_SILENT_R", n_propellers=2, include_lloyds_mirror=True,
    )
    urn_sprint_e = compute_underwater_radiated_noise_urn(
        geom_quiet, cond_cav_sprint, cav_sprint, tvi_sprint, notation="DNV_SILENT_E", n_propellers=2,
    )

    assert urn_sprint_e["oaspl_dB_re_1uPa_1m"] - urn_sub_e["oaspl_dB_re_1uPa_1m"] > 15.0
    assert urn_sprint_e["band_63Hz_dB"] - urn_sub_e["band_63Hz_dB"] > 8.0
    assert urn_sprint_r["compliant"] is False and urn_sprint_r["margin_to_limit_dB"] < 0.0
    assert urn_sprint_e["compliant"] is False and urn_sprint_e["margin_to_limit_dB"] < 0.0
    assert set(urn_sprint_e["all_notations"].keys()) == {"DNV_SILENT_E", "DNV_SILENT_R", "ABS_URN", "IMO_MEPC833"}

    # Verify JSON-safe serialization of full bundle for BladeDesignResult.cavitation_urn
    bundle = evaluate_cavitation_urn_bundle(
        geom_quiet, cond_sub_cis, wake=wake, notation="IMO_MEPC833", pbcf_enabled=True, n_rad=8, n_chord_half=12, n_azimuth=18,
    )
    serialized = json.dumps(spec._arr_to_list(bundle))
    assert "oaspl_dB_re_1uPa_1m" in serialized
