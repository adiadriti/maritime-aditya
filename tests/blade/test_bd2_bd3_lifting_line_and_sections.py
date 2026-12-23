"""Verification suite for BD-2 & BD-3: Wrench helical induction, variational wake-adapted lifting-line solver,
direct explorer, inverse Eppler / NACA 66 / B-series hydrofoils, 2D Hess-Smith + BL solver, and Brockett buckets.
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import pytest

from hullres import propeller as pr
from hullres.blade import hub, lifting_line, sections, spec, wake_scaling, wrench


def test_wrench_matches_3d_biot_savart_and_kapteyn_across_blades_and_pitches():
    # 1. Cross-verify Wrench (1957) against direct 3D Biot-Savart helical line integration (< 5e-4)
    for Z in (3, 4, 5, 6):
        for beta_deg in (15.0, 30.0, 45.0):
            tb = math.tan(math.radians(beta_deg))
            for xr, x0 in ((0.38, 0.72), (0.55, 0.75), (0.82, 0.52), (0.90, 0.65)):
                ia_w, it_w = wrench.induction_factors_wrench(xr, x0, Z, tb)
                ia_bs, it_bs = wrench.biot_savart_helical_induction(xr, x0, Z, tb, n_turns=40, pts_per_turn=180)
                norm = math.hypot(ia_bs, it_bs)
                rel_err_a = abs(ia_w - ia_bs) / max(norm, 1e-6)
                rel_err_t = abs(it_w - it_bs) / max(norm, 1e-6)
                assert rel_err_a < 5.0e-4, f"Z={Z}, beta={beta_deg}, ({xr},{x0}): ia_w={ia_w}, ia_bs={ia_bs}"
                assert rel_err_t < 5.0e-4, f"Z={Z}, beta={beta_deg}, ({xr},{x0}): it_w={it_w}, it_bs={it_bs}"

    # 2. Verify < 1e-5 relative accuracy vs exact Kapteyn Bessel series across Z >= 2 and beta_i in [2, 78] deg
    for Z in (2, 3, 5, 6):
        for beta_deg in (2.0, 12.0, 38.0, 78.0):
            tb = math.tan(math.radians(beta_deg))
            for xr, x0 in ((0.32, 0.74), (0.69, 0.70), (0.71, 0.70), (0.88, 0.48)):
                ia_w, it_w = wrench.induction_factors_wrench(xr, x0, Z, tb)
                ia_k, it_k = wrench.induction_factors_kapteyn_exact(xr, x0, Z, tb)
                norm = math.hypot(ia_k, it_k)
                assert abs(ia_w - ia_k) / norm < 1.0e-5
                assert abs(it_w - it_k) / norm < 1.0e-5

    # 3. Verify continuity at x_r -> x_0: (i_a, i_t) -> (cos(beta_i), sin(beta_i)) and thrust/torque velocity signs
    beta_rad = math.radians(27.5)
    tb = math.tan(beta_rad)
    ia_lim, it_lim = wrench.induction_factors_wrench(0.70, 0.70, 5, tb)
    assert math.isclose(ia_lim, math.cos(beta_rad), abs_tol=1e-12)
    assert math.isclose(it_lim, math.sin(beta_rad), abs_tol=1e-12)

    # Tip-shed trailing vortex (gamma_trail = +1 > 0) induces u_a > 0 (aft slipstream) and u_t > 0 (rotation swirl)
    ua_in, ut_in = wrench.biot_savart_helical_velocity(0.55, 0.95, 4, tb, gamma_trail=1.0)
    assert ua_in > 0.5
    assert ut_in > 0.0


def test_hub_image_vortex_accepts_scalar_and_hub_profile():
    tb = math.tan(math.radians(24.0))
    h_fpp = hub.build_monobloc_fpp_hub(D_m=5.0, hub_ratio=0.20)
    dia_s, dit_s = wrench.hub_image_induction_factors(0.30, 0.24, 0.20, 5, tb)
    dia_p, dit_p = wrench.hub_image_induction_factors(0.30, 0.24, h_fpp, 5, tb, R_m=2.5, x_local_m=0.0)
    assert math.isclose(dia_s, dia_p, rel_tol=1e-3)
    assert math.isclose(dit_s, dit_p, rel_tol=1e-3)
    # Near the hub root (x_0 > x_h, x_r > x_0), image vortex has opposite strength -> reduces total induction
    assert dia_s < 0.0
    assert dit_s < 0.0


def test_variational_lifting_line_thrust_precision_betz_bound_and_wake_adaptation():
    cond = spec.OperatingCondition(
        ship_speed_ms=9.2,
        thrust_req_N=285_000.0,
        shaft_rpm=108.0,
        wake_fraction_eff=0.26,
        thrust_deduction=0.18,
        shaft_immersion_m=5.6,
    )
    # 1. Uniform wake: verify exact thrust convergence (< 1e-7) and 0 < eta_viscous < eta_ideal < eta_actuator_disk
    wake_uni = wake_scaling.WakeField3D.axisymmetric(np.linspace(0.18, 1.0, 15), 0.26, hub_ratio=0.18)
    sol_betz = lifting_line.solve_lifting_line(
        Z=5, D_m=5.8, rpm=108.0, hub_ratio=0.18, cond=cond, wake=wake_uni, tip_unloading=0.0,
    )
    assert sol_betz.converged
    assert abs(sol_betz.T_N - cond.thrust_req_N) / cond.thrust_req_N < 1.0e-8
    eta_ad = lifting_line.actuator_disk_efficiency(cond.thrust_req_N, cond.rho, cond.V_A_mean, 5.8)
    assert 0.0 < sol_betz.eta_viscous < sol_betz.eta_ideal < eta_ad

    # 2. Tip unloading softens tip circulation slope while keeping target thrust exact (< 1e-8)
    sol_unloaded = lifting_line.solve_lifting_line(
        Z=5, D_m=5.8, rpm=108.0, hub_ratio=0.18, cond=cond, wake=wake_uni, tip_unloading=0.20,
    )
    assert sol_unloaded.converged
    assert abs(sol_unloaded.T_N - cond.thrust_req_N) / cond.thrust_req_N < 1.0e-8
    # Outer station circulation G_nondim[-1] must be strictly smaller with tip_unloading=0.20 than pure Betz
    assert sol_unloaded.G_nondim[-1] < sol_betz.G_nondim[-1]
    assert np.all(sol_unloaded.u_a > 0.0)
    assert np.all(sol_unloaded.u_t > 0.0)

    # 3. Non-uniform 3D single-screw wake + HubProfile object + serialization
    wake_3d = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.26, hub_ratio=0.19)
    h_prof = hub.build_monobloc_fpp_hub(D_m=5.8, hub_ratio=0.19)
    sol_3d = lifting_line.solve_lifting_line(
        Z=5, D_m=5.8, rpm=108.0, hub_ratio=h_prof, cond=cond, wake=wake_3d, tip_unloading=0.12,
    )
    assert sol_3d.converged
    assert abs(sol_3d.T_N - cond.thrust_req_N) / cond.thrust_req_N < 1.0e-8
    assert 0.0 < sol_3d.eta_viscous < sol_3d.eta_ideal < sol_3d.eta_actuator_disk
    d_ser = sol_3d.as_dict()
    assert math.isclose(d_ser["T_N"], cond.thrust_req_N, rel_tol=1e-8)


def test_explore_candidates_speed_resonance_filter_and_zero_bseries_coupling(monkeypatch):
    cond = spec.OperatingCondition(
        ship_speed_ms=8.5,
        thrust_req_N=210_000.0,
        shaft_rpm=120.0,  # n = 2.0 rps -> Z=4 gives BPF = 8.0 Hz!
        wake_fraction_eff=0.25,
        thrust_deduction=0.18,
        shaft_immersion_m=5.0,
    )
    # Set natural frequency at 8.2 Hz so Z=4 (BPF = 8.0 Hz, 2.4% away < 20%) MUST be filtered out!
    design_spec = spec.BladeDesignSpec(
        Z=None,
        Z_candidates=[4, 5, 6],
        D_max_m=5.4,
        hub_ratio=0.18,
        natural_frequencies_hz=[8.2],
        conditions=[cond],
    )
    wake = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.25, hub_ratio=0.18)

    bseries_before = copy.deepcopy(pr._BSERIES)
    t0 = time.perf_counter()
    res = lifting_line.explore_candidates(design_spec, wake, stern_D_max_m=5.4)
    elapsed = time.perf_counter() - t0

    assert elapsed < 2.0, f"explore_candidates took {elapsed:.3f}s (>= 2.0s)"
    assert res["recommended"] is not None
    assert res["recommended"]["Z"] in (5, 6)  # Z=4 rejected by resonance filter!
    z4_cands = [c for c in res["candidates"] if c["Z"] == 4]
    assert all(not c["resonance_ok"] and not c["feasible"] for c in z4_cands)

    # Prove optimization loop itself has zero B-series dependency even when propdesign_opt is unavailable
    monkeypatch.setattr("hullres.propdesign_opt.optimum_for_rpm", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no bseries")))
    res_no_bs = lifting_line.explore_candidates(design_spec, wake, stern_D_max_m=5.4)
    assert res_no_bs["recommended"]["Z"] == res["recommended"]["Z"]
    assert math.isclose(res_no_bs["recommended"]["P_D_W"], res["recommended"]["P_D_W"], rel_tol=1e-12)
    # Restore / verify global _BSERIES cache was never corrupted
    if bseries_before:
        assert pr._BSERIES == bseries_before


def test_hess_smith_matches_analytical_karman_trefftz_and_naca_slope():
    # 1. Exact conformal Karman-Trefftz airfoil (k = 1.92, finite TE wedge angle 14.4 deg)
    k_kt = 1.92
    a = 0.25
    eps = 0.08
    R_c = a * (1.0 + eps)
    zeta_c = -a * eps + 0j
    phi_ang = np.linspace(2.0 * math.pi, 0.0, 161)
    zeta = zeta_c + R_c * np.exp(1j * phi_ang)
    at_te = np.abs(zeta - a) < 1e-14
    zeta_safe = np.where(at_te, a + 1.0, zeta)
    w_pow = np.where(at_te, 0.0j, np.exp(k_kt * np.log((zeta_safe - a) / (zeta_safe + a))))
    z = k_kt * a * (1.0 + w_pow) / (1.0 - w_pow)
    x_raw, y_raw = z.real, z.imag
    x_le = float(x_raw.min())
    chord = float(x_raw.max() - x_le)
    x_nod = (x_raw - x_le) / chord
    y_nod = y_raw / chord

    alpha = math.radians(4.0)
    cl_exact = 2.0 * math.pi * (4.0 * R_c / chord) * math.sin(alpha)

    phi_mid = 0.5 * (phi_ang[:-1] + phi_ang[1:])
    zeta_m = zeta_c + R_c * np.exp(1j * phi_mid)
    valid = (phi_mid > 0.08) & (phi_mid < 2.0 * math.pi - 0.08)
    gamma_ex = 4.0 * math.pi * R_c * math.sin(alpha)
    dw_dzeta = (
        np.exp(-1j * alpha)
        - (R_c ** 2 * np.exp(1j * alpha)) / ((zeta_m[valid] - zeta_c) ** 2)
        + (1j * gamma_ex / (2.0 * math.pi)) / (zeta_m[valid] - zeta_c)
    )
    wm_pow = np.exp(k_kt * np.log((zeta_m[valid] - a) / (zeta_m[valid] + a)))
    z_m = k_kt * a * (1.0 + wm_pow) / (1.0 - wm_pow)
    dz_dzeta = (z_m ** 2 - (k_kt * a) ** 2) / (zeta_m[valid] ** 2 - a ** 2)
    cp_min_exact = float(np.min(1.0 - np.abs(dw_dzeta / dz_dzeta) ** 2))

    hs = sections.hess_smith_cp((x_nod, y_nod), alpha_rad=alpha, Re_c=6.0e6)
    assert abs(hs["CL_panel"] - cl_exact) / cl_exact <= 0.02
    assert abs(float(np.min(hs["Cp_all"])) - cp_min_exact) / abs(cp_min_exact) <= 0.02

    # 2. Symmetrical NACA 0010 lift-curve slope ~ 2*pi*(1 + 0.77*t/c) within <= 2% & rough-wall CD increase
    xi = sections.cosine_chord_grid(81)
    tc = 0.10
    yt = sections.naca00xx_thickness(xi, tc, sharp_te=True)
    da = math.radians(3.0)
    hs_smooth = sections.hess_smith_cp((xi, yt, -yt), alpha_rad=da, Re_c=1.0e7, k_p_over_c=0.0, n_panels=160)
    hs_rough = sections.hess_smith_cp((xi, yt, -yt), alpha_rad=da, Re_c=1.0e7, k_p_over_c=1.0e-4, n_panels=160)
    slope_num = hs_smooth["CL_panel"] / da
    slope_theory = 2.0 * math.pi * (1.0 + 0.77 * tc)
    assert abs(slope_num - slope_theory) / slope_theory <= 0.02
    assert 0.004 < hs_smooth["CD_viscous"] < hs_rough["CD_viscous"] < 0.03


def test_inverse_eppler_wider_cavitation_bucket_than_bseries_and_full_blade_synthesis():
    # 1. Compare inverse_eppler vs bseries_exact at identical CL_design = 0.28 and t/c = 0.065 over wake swing
    cl_target = 0.28
    tc_target = 0.065
    swing = (math.radians(-2.8), math.radians(+2.8))

    st_eppler = sections.synthesize_station(
        r_over_R=0.75, D_m=5.2, chord_m=1.15, t_over_c=tc_target, cl_design=cl_target,
        beta_i_rad=math.radians(22.0), mode=spec.SectionMode.INVERSE_EPPLER.value,
        alpha_swing_rad=swing, Re_c=1.2e7,
    )
    st_bseries = sections.synthesize_station(
        r_over_R=0.75, D_m=5.2, chord_m=1.15, t_over_c=tc_target, cl_design=cl_target,
        beta_i_rad=math.radians(22.0), mode=spec.SectionMode.BSERIES_EXACT.value,
        alpha_swing_rad=swing, Re_c=1.2e7,
    )
    st_naca66 = sections.synthesize_station(
        r_over_R=0.75, D_m=5.2, chord_m=1.15, t_over_c=tc_target, cl_design=cl_target,
        beta_i_rad=math.radians(22.0), mode=spec.SectionMode.NACA66_A08.value,
        alpha_swing_rad=swing, Re_c=1.2e7,
    )
    assert len(st_eppler.xi) == 81
    assert len(st_naca66.xi) == 81
    assert st_eppler.te_thickness_m > 0.0

    # Verify NACA a=0.8 analytical ideal angle == 1.54 deg at CL_i = 1.0 (Abbott & von Doenhoff)
    _, _, ai_a08 = sections.naca_a_meanline(sections.cosine_chord_grid(81), cl_design=1.0, a=0.80)
    assert math.isclose(math.degrees(ai_a08), 1.54, abs_tol=0.02)

    alpha_sweep = np.radians(np.linspace(-6.0, 8.0, 141))
    bkt_ep = sections.brockett_cavitation_bucket(st_eppler, alpha_sweep)
    bkt_bs = sections.brockett_cavitation_bucket(st_bseries, alpha_sweep)

    # Across realistic operating cavitation numbers and wake incidence swing, inverse_eppler has a strictly wider
    # cavitation-free bucket and lower peak suction than bseries_exact at the same CL and t/c!
    w_ep = sections.bucket_width_rad(bkt_ep, sigma_operating=0.80)
    w_bs = sections.bucket_width_rad(bkt_bs, sigma_operating=0.80)
    assert w_ep > w_bs * 1.25, f"Expected wider Eppler bucket: w_ep={math.degrees(w_ep):.2f} deg vs w_bs={math.degrees(w_bs):.2f} deg"

    swing_ep = sections.brockett_cavitation_bucket(
        st_eppler, st_eppler.alpha_ideal_rad + np.linspace(swing[0], swing[1], 21)
    )
    swing_bs = sections.brockett_cavitation_bucket(
        st_bseries, st_bseries.alpha_ideal_rad + np.linspace(swing[0], swing[1], 21)
    )
    assert float(np.max(swing_ep["sigma_envelope"])) < float(np.max(swing_bs["sigma_envelope"]))

    # Boundary layer at design incidence is separation-free (H_te < 2.4)
    hs_ep = sections.hess_smith_cp(st_eppler, st_eppler.alpha_ideal_rad, Re_c=1.2e7)
    assert hs_ep["H_te_upper"] < 2.4
    assert not hs_ep["separated"]

    # 2. Full 3D BladeGeometry synthesis + fast (< 50 ms) off-design open-water curve evaluation
    cond = spec.OperatingCondition(
        ship_speed_ms=8.4, thrust_req_N=195_000.0, shaft_rpm=115.0,
        wake_fraction_eff=0.25, shaft_immersion_m=5.2,
    )
    bspec = spec.BladeDesignSpec(Z=5, D_m=5.2, hub_ratio=0.18, n_radial=11, conditions=[cond])
    wake = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.25, hub_ratio=0.18)
    ll = lifting_line.solve_lifting_line(5, 5.2, 115.0, 0.18, cond, wake)
    geom, sec_rep = sections.synthesize_blade_geometry(bspec, ll, wake, Z=5, D_m=5.2, rpm=115.0)

    assert len(geom.stations) == 11
    assert 0.35 < geom.expanded_area_ratio < 1.10
    assert 0.55 < geom.pitch_07_over_D < 1.40
    assert sec_rep["AE_A0"] == pytest.approx(geom.expanded_area_ratio)

    J_grid = np.linspace(0.25, 0.95, 12)
    # Warm call + timed call (< 50 ms requirement)
    _ = lifting_line.evaluate_off_design_curve(geom, cond, J_grid[:3])
    t0 = time.perf_counter()
    ow = lifting_line.evaluate_off_design_curve(geom, cond, J_grid)
    dt_ms = 1000.0 * (time.perf_counter() - t0)
    assert dt_ms < 50.0, f"evaluate_off_design_curve took {dt_ms:.2f} ms (>= 50 ms)"
    assert ow["converged"]
    assert np.all(np.diff(ow["KT"]) < 0.0)  # Thrust coefficient monotonically decreases with J
    assert float(np.max(ow["eta_0"])) > 0.55
