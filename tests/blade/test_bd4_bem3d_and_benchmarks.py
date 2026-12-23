"""
test_bd4_bem3d_and_benchmarks.py — First-principles verification of 3D VLM inverse aligner, 3D Morino Surface-Panel BEM
(steady, open-water, disk self-induction, unsteady 3D wake), balanced skew optimizer, acoustics/pressure pulses,
and published experimental open-water benchmarks (DTMB P4119, P4381, P4382, SVA Potsdam PPTC VP1304).
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from hullres.blade import acoustics, bem3d, benchmarks, skew_opt, spec, spindle, vlm, wake_scaling


def test_benchmark_geometries_match_published_particulars():
    p4119 = benchmarks.build_dtmb_p4119()
    assert p4119.Z == 3
    assert math.isclose(p4119.D_m, 0.3048, rel_tol=1e-6)
    assert math.isclose(p4119.pitch_07_over_D, 1.084, rel_tol=2e-3)
    assert math.isclose(p4119.expanded_area_ratio, 0.608, rel_tol=0.02)

    p4381 = benchmarks.build_dtmb_p4381()
    p4382 = benchmarks.build_dtmb_p4382()
    assert p4381.Z == 5 and p4382.Z == 5
    assert math.isclose(p4381.expanded_area_ratio, 0.725, rel_tol=0.02)
    assert math.isclose(p4382.expanded_area_ratio, 0.725, rel_tol=0.02)
    assert abs(p4381.skew_tip_deg) < 1e-6
    assert p4382.skew_tip_deg > 34.5

    vp1304 = benchmarks.build_pptc_vp1304()
    assert vp1304.Z == 5
    assert vp1304.kind == spec.PropulsorKind.CPP.value
    assert math.isclose(vp1304.hub_ratio, 0.300, rel_tol=1e-6)
    assert math.isclose(vp1304.pitch_07_over_D, 1.635, rel_tol=3e-3)
    assert math.isclose(vp1304.expanded_area_ratio, 0.779, rel_tol=0.025)


@pytest.mark.parametrize(
    ("code", "J_eval", "kt_exp", "kq10_exp", "kt_tol", "kq_tol"),
    [
        ("P4119", 0.833, 0.146, 0.280, 0.030, 0.045),
        ("P4381", 0.889, 0.208, 0.446, 0.065, 0.065),
        ("P4382", 0.889, 0.207, 0.449, 0.065, 0.065),
        ("VP1304", 1.019, 0.387, 0.975, 0.065, 0.065),
        ("VP1304", 1.269, 0.245, 0.678, 0.065, 0.065),
    ],
)
def test_morino_bem3d_published_benchmarks_accuracy_and_speed(
    code: str, J_eval: float, kt_exp: float, kq10_exp: float, kt_tol: float, kq_tol: float,
):
    bm = benchmarks.get_benchmark(code)
    geom = bm.geometry_builder(15)
    cond = bm.operating_condition(J=J_eval)

    t0 = time.perf_counter()
    sol = bem3d.solve_steady_bem3d(geom, cond, n_rad=12, n_chord_half=16, include_hub=True)
    elapsed = time.perf_counter() - t0

    err_kt = abs(sol.KT - kt_exp) / kt_exp
    err_kq = abs(sol.KQ10 - kq10_exp) / kq10_exp

    assert elapsed < 1.5, f"{code} steady BEM took {elapsed:.3f}s"
    assert math.isfinite(sol.Q_spindle_hydro_Nm) and abs(sol.Q_spindle_hydro_Nm) > 0.0
    assert float(np.max(np.abs(sol.kutta_residual_cp))) < 0.15
    assert err_kt <= kt_tol, f"{code} @ J={J_eval}: KT_bem={sol.KT:.4f} vs KT_exp={kt_exp:.4f} (err={err_kt:.2%})"
    assert err_kq <= kq_tol, f"{code} @ J={J_eval}: 10KQ_bem={sol.KQ10:.4f} vs 10KQ_exp={kq10_exp:.4f} (err={err_kq:.2%})"


def test_open_water_curve_and_cpp_spindle_pitch_offset():
    bm = benchmarks.get_benchmark("VP1304")
    geom = bm.geometry_builder(15)
    cond = bm.operating_condition()

    ow = bem3d.open_water_curve_bem3d(geom, cond, [0.80, 1.019, 1.269], n_rad=10, n_chord_half=14)
    # KT and KQ must decrease strictly monotonically as advance ratio J increases
    assert ow["KT"][0] > ow["KT"][1] > ow["KT"][2] > 0.0
    assert ow["10KQ"][0] > ow["10KQ"][1] > ow["10KQ"][2] > 0.0

    # Rotating CPP blade +4 deg about spindle axis must increase KT and KQ!
    geom_plus = spindle.rotate_blade_geometry(geom, +4.0)
    sol_0 = bem3d.solve_steady_bem3d(geom, cond, n_rad=10, n_chord_half=14)
    sol_p = bem3d.solve_steady_bem3d(geom_plus, cond, n_rad=10, n_chord_half=14)
    assert sol_p.KT > sol_0.KT * 1.12
    assert sol_p.KQ > sol_0.KQ * 1.12


def test_bem_self_induced_on_disk_two_way_rans_coupling():
    bm = benchmarks.get_benchmark("P4119")
    geom = bm.geometry_builder(15)
    cond = bm.operating_condition()
    sol = bem3d.solve_steady_bem3d(geom, cond, n_rad=10, n_chord_half=14)

    xr = np.linspace(0.25, 0.95, 8)
    th = np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False)
    ind = bem3d.bem_self_induced_on_disk(sol, xr, th)
    assert ind["u_ind_a"].shape == (8, 18)
    # Thrusting propeller accelerates fluid aft (+u_ind_a > 0) over the working mid-span annulus!
    assert float(np.mean(ind["u_ind_a"][2:6])) > 0.02 * cond.V_A_mean

    u_tot_a = np.full((8, 18), cond.V_A_mean) + ind["u_ind_a"]
    u_tot_t = ind["u_ind_t"].copy()
    u_tot_r = ind["u_ind_r"].copy()
    w_eff = wake_scaling.subtract_bem_induction(
        u_tot_a, u_tot_t, u_tot_r,
        ind["u_ind_a"], ind["u_ind_t"], ind["u_ind_r"],
        ship_speed_ms=cond.ship_speed_ms, r_over_R=xr, theta_rad=th, hub_ratio=geom.hub_ratio,
    )
    assert abs(w_eff.volumetric_mean_wa()) < 1e-12


def test_vlm_3d_inverse_camber_and_pitch_aligner():
    bm = benchmarks.get_benchmark("P4119")
    geom = bm.geometry_builder(15)
    cond = bm.operating_condition()
    sol_ref = bem3d.solve_steady_bem3d(geom, cond, n_rad=12, n_chord_half=14)

    # Start from zero camber and flat inflow pitch, then align 3D camber & pitch to reproduce target circulation!
    geom_seed = benchmarks.build_dtmb_p4119(15)
    for st in geom_seed.stations:
        st.f_over_c = 0.005
        st.camber_max_m = 0.005 * st.chord_m
        st.y_camber = np.zeros_like(st.xi)

    gamma_target = np.interp(
        [s.r_over_R for s in geom_seed.stations],
        sol_ref.r_over_R,
        sol_ref.gamma_wake_m2s,
    )
    aligned_geom, vlm_rep = vlm.align_3d_camber_and_pitch(
        geom_seed, cond, gamma_target_m2s=gamma_target, n_rad=14, n_chord=12, n_iter=3,
    )
    assert math.isclose(aligned_geom.pitch_07_over_D, geom.pitch_07_over_D, rel_tol=0.06)
    assert np.all(vlm_rep["morgan_silovic"]["k_c"] > 1.0)
    assert float(np.mean(vlm_rep["f_over_c_3d"][2:-2])) > float(np.mean(vlm_rep["f_over_c_2d_ref"][2:-2]))


def test_skew_optimizer_and_unsteady_bem_and_acoustics_end_to_end():
    # Realistic full-scale 5-bladed single-screw propeller in non-uniform ship wake
    geom_0 = benchmarks.build_dtmb_p4381(15)
    # Scale geometrically to D = 5.6 m full-scale merchant ship propeller
    scale = 5.6 / geom_0.D_m
    geom_ship = spec.BladeGeometry.from_dict(geom_0.as_dict())
    geom_ship.D_m *= scale
    geom_ship.hub_x_m = geom_ship.hub_x_m * scale
    geom_ship.hub_r_m = geom_ship.hub_r_m * scale
    for st in geom_ship.stations:
        st.r_m *= scale
        st.chord_m *= scale
        st.pitch_m *= scale
        st.rake_gen_m *= scale
        st.t_max_m *= scale
        st.camber_max_m *= scale
        st.y_camber = st.y_camber * scale
        st.y_thick = st.y_thick * scale
        st.s_upper = st.s_upper * scale
        st.y_upper = st.y_upper * scale
        st.s_lower = st.s_lower * scale
        st.y_lower = st.y_lower * scale

    cond_ship = spec.OperatingCondition(
        name="full_scale_behind",
        ship_speed_ms=9.5,
        thrust_req_N=950_000.0,
        shaft_rpm=108.0,
        wake_fraction_eff=0.26,
        shaft_immersion_m=5.2,
    )
    wake = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.26, hub_ratio=geom_ship.hub_ratio, hand="right")

    # 1. Balanced skew curve properties
    xr_test = np.linspace(geom_ship.hub_ratio, 1.0, 41)
    sk_curve = skew_opt.balanced_skew_distribution(xr_test, tip_skew_deg=28.0, hub_ratio=geom_ship.hub_ratio)
    assert abs(sk_curve[0]) < 1e-12
    assert math.isclose(sk_curve[-1], 28.0, rel_tol=1e-9)
    assert float(np.min(sk_curve)) < -4.0  # forward skew knee ~ -0.18 * 28 = -5.04 deg

    # 2. Optimize skew & rake in 3D ship wake
    geom_opt, sk_rep = skew_opt.optimize_skew_and_rake(geom_ship, wake, cond_ship, max_skew_deg=32.0)
    assert 12.0 <= sk_rep["optimal_tip_skew_deg"] <= 32.0
    assert sk_rep["blade_rate_reduction_pct"] > 20.0
    assert sk_rep["fits_stern_envelope"]

    # 3. Unsteady 3D BEM in non-uniform wake (< 3.0 s requirement)
    t0 = time.perf_counter()
    uns_unskewed = bem3d.solve_unsteady_bem3d(geom_ship, cond_ship, wake, n_time_steps=36, n_rad=9, n_chord_half=10)
    elapsed_uns = time.perf_counter() - t0
    assert elapsed_uns < 3.0, f"Unsteady 3D BEM took {elapsed_uns:.3f}s (> 3.0s limit)"

    uns_skewed = bem3d.solve_unsteady_bem3d(geom_opt, cond_ship, wake, n_time_steps=36, n_rad=9, n_chord_half=10)
    assert uns_skewed["T_mean_N"] > 100_000.0
    # Balanced skew must reduce 1*BPF thrust & torque fluctuations vs unskewed blade in identical wake!
    assert uns_skewed["harmonics"]["T_N"]["1BPF_amp"] < uns_unskewed["harmonics"]["T_N"]["1BPF_amp"]
    assert math.isfinite(uns_skewed["Q_spindle_hydro_stats_Nm"]["mean"])

    # 4. Hull pressure pulses, Holden cross-check, McCormick tip vortex, erosion risk, and anti-singing chamfer
    pulses = acoustics.compute_hull_pressure_pulses(geom_opt, cond_ship, uns_skewed, wake=wake)
    assert pulses["Delta_p_1BPF_kPa"] > 0.0
    assert pulses["Delta_p_2BPF_kPa"] >= 0.0
    assert pulses["holden_crosscheck"]["holden_total_1BPF_kPa"] > 0.0
    assert "ISO_20283_5_merchant_4kPa" in pulses["compliance"]

    tv = acoustics.tip_vortex_inception(geom_opt, cond_ship)
    assert tv["sigma_tip_inception"] > 0.0
    assert tv["sigma_tip_operating_top"] > 0.0

    er = acoustics.cavitation_erosion_risk(geom_opt, cond_ship, uns_skewed)
    assert er["erosion_risk_index"] >= 0.0
    assert er["risk_level"] in ("low", "moderate", "high")

    ch_root = acoustics.anti_singing_chamfer(geom_opt.stations[0], Re_r=1.5e7)
    ch_tip = acoustics.anti_singing_chamfer(geom_opt.stations[-2], Re_r=2.5e7, V_rel_ms=30.0)
    assert not ch_root["applies_at_radius"]
    assert ch_tip["applies_at_radius"] and ch_tip["chamfer_length_m"] > 0.0
    assert ch_tip["shedding_frequency_hz"] is not None and ch_tip["shedding_frequency_hz"] > 10.0
