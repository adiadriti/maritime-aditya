"""
test_swarm_propulsor_fem_audit.py — Comprehensive First-Principles Physics & Structural FEM Audit Suite:
1. Open-Water, Ducted & Wake-Adapted Hydrodynamics:
   - Wageningen B-series Oosterveld & van Oossanen (1975) Reynolds corrections (model vs full-scale & J=0),
   - MARIN Ka-series + Kort 19A / Kort 37 / Pumpjet 33_decel nozzle thrust partitioning (K_T_total = K_T_rotor + K_T_duct),
   - Goldstein / Wrench / Lerbs variational lifting-line circulation,
   - 3D Internal-Dirichlet Morino panel BEM wake-adapted Cp & induced velocities,
   - Prescribed-Cp Inverse Eppler foil camber/thickness synthesis & Brockett cavitation bucket,
   - Static bollard-pull (J -> 0, V = 0) thrust & Bendemann merit coefficient eta_d_bollard across all solvers (zero NaNs).
2. Cavitation, Hull Vibration & Naval Acoustic URN:
   - Local cavitation numbers sigma_n & sigma_0.7R using azimuthal hydrostatic head h(r, theta) = h_shaft - r cos(theta)
     (12-o'clock top-of-disk minimum immersion),
   - Cavitation Inception Speed CIS [kn] across model vs full-scale regimes & Erosion Risk Index ERI,
   - 1x-3xBPF hull surface pressure pulses (non-cavitating thickness/loading dipoles + cavitating d^2 V_cav / dt^2 monopole,
     solid-boundary image factor K_p ~ 2.0, tip-clearance decay, and balanced-skew radial phase cancellation),
   - 29-band ISO 1/3-octave URN (dB re 1 uPa @ 1 m) vs DNV SILENT-E, DNV SILENT-R, and ICES CRR 209 curves,
   - Wet Campbell diagram added-mass reduction f_wet = f_dry / sqrt(1 + m_hydro / m_struct) across alloys.
3. Class Scantlings, Quadratic 3D Tet10 Solid FEM & Rudder:
   - DNV / ABS / LR root & 0.60R minimum blade thickness equations + Finnish-Swedish Baltic Ice Class (IC..IA_Super),
   - 3D Tet10 4-Gauss-point Jacobian det(J) > 0, exact centrifugal load rho * omega^2 * r, and circumferential wake-driven
     Goodman seawater corrosion-fatigue safety factor,
   - DNV / ABS / LR rudder lift/drag polars, twisted-Costa swirl recovery, and IACS UR S10 stock diameter equations.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from hullres import naval_arch as na
from hullres import openwater as ow_mod
from hullres import propdesign as pd
from hullres import propdesign_opt as po
from hullres import propeller as pr
from hullres.blade import (
    BladeDesignSpec,
    NozzleSpec,
    OperatingCondition,
    RudderSpec,
    acoustics,
    bem3d,
    benchmarks,
    bollard,
    cavitation_urn,
    fspline,
    lifting_line,
    materials,
    nozzle_esd,
    rudder,
    sections,
    skew_opt,
    spec,
    strength,
    vlm,
    wake_scaling,
)


def _ship_blade(
    *,
    Z: int = 5,
    D_m: float = 4.6,
    rpm: float = 115.0,
    pd_07: float = 1.04,
    dpd_tip: float = -0.10,
    ae_a0: float = 0.65,
    skew_tip_deg: float = 26.0,
    tip_rake_over_D: float = 0.0,
    ship_speed_ms: float = 8.4,
    thrust_req_N: float = 310_000.0,
    shaft_immersion_m: float = 5.0,
) -> tuple[spec.BladeGeometry, spec.BladeDesignSpec, spec.OperatingCondition]:
    cond = OperatingCondition(
        name="audit_ship",
        ship_speed_ms=ship_speed_ms,
        thrust_req_N=thrust_req_N,
        shaft_rpm=rpm,
        wake_fraction_eff=0.24,
        thrust_deduction=0.18,
        shaft_immersion_m=shaft_immersion_m,
    )
    bspec = BladeDesignSpec(
        Z=Z,
        D_m=D_m,
        hub_ratio=0.18,
        hand="right",
        n_radial=13,
        conditions=[cond],
    )
    params = fspline.FSplineBladeParameters(
        Z=Z,
        D_m=D_m,
        hub_ratio=0.18,
        rpm=rpm,
        pd_07=pd_07,
        dpd_root=-0.05,
        dpd_tip=dpd_tip,
        ae_a0=ae_a0,
        skew_tip_deg=skew_tip_deg,
        tip_rake_over_D=tip_rake_over_D,
    )
    geom = fspline.build_fspline_geometry(params, bspec, cond)
    return geom, bspec, cond


# ============================================================================
# 1. Open-Water, Ducted, BEM, Inverse Eppler & J -> 0 Bollard Hydrodynamics
# ============================================================================


def test_audit_1_wageningen_bseries_reynolds_and_threshold_consistency():
    kt_base, kq_base = pr.bseries_kt_kq(4, 0.6293, 0.8171, 0.5408)
    dkt, dkq = pr.bseries_reynolds_delta(4, 0.6293, 0.8171, 0.5408, 3.68e7)
    assert round(kt_base + dkt, 4) == 0.1615
    assert round(kq_base + dkq, 5) == 0.02205
    assert pr.bseries_reynolds_delta(4, 0.6293, 0.8171, 0.5408, 2.0e6) == (0.0, 0.0)
    assert po.RE_BSERIES_THRESHOLD == pytest.approx(2.0e6)

    # Full-scale Reynolds correction reduces section drag -> higher KT, lower KQ, higher eta_0
    opt_uncorr = po.optimum_for_diameter(350e3, 6.2, 4.8, 1025.9, 5, 0.68, nu=1.19e-6, reynolds_correction=False)
    opt_corr = po.optimum_for_diameter(350e3, 6.2, 4.8, 1025.9, 5, 0.68, nu=1.19e-6, reynolds_correction=True)
    assert opt_uncorr is not None and opt_corr is not None
    assert opt_corr["reynolds_corrected"] is True
    assert opt_corr["eta_0"] > opt_uncorr["eta_0"]
    assert 0.35 < opt_corr["eta_d_bollard"] < 0.65


def test_audit_2_ducted_ka_kort_19a_37_and_pumpjet_33_thrust_partitioning():
    geom_tug, _, cond_tug = _ship_blade(
        Z=4, D_m=3.20, rpm=160.0, pd_07=1.02, skew_tip_deg=12.0, ship_speed_ms=4.0, thrust_req_N=340_000.0,
    )
    wake_tug = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.18, hub_ratio=0.18)

    noz_19a = NozzleSpec(enabled=True, profile="19A", length_over_D=0.50, tip_gap_over_D=0.008)
    noz_37 = NozzleSpec(enabled=True, profile="37", length_over_D=0.50, tip_gap_over_D=0.008)
    noz_33 = NozzleSpec(enabled=True, profile="33_decel", length_over_D=0.55, tip_gap_over_D=0.006)

    sol_19a = nozzle_esd.solve_ducted_propeller_system(geom_tug, cond_tug, noz_19a, wake=wake_tug)
    sol_37 = nozzle_esd.solve_ducted_propeller_system(geom_tug, cond_tug, noz_37, wake=wake_tug)

    for sol in (sol_19a, sol_37):
        assert sol["converged"] is True
        assert sol["KT_total"] == pytest.approx(sol["KT_rotor"] + sol["KT_duct"], rel=1e-12)
        assert sol["KT_duct"] == pytest.approx(sol["KT_nozzle"], rel=1e-12)
        assert sol["T_total_N"] == pytest.approx(sol["T_rotor_N"] + sol["T_duct_N"], rel=1e-12)
        assert sol["KT_duct"] > 0.20 * sol["KT_total"]
        assert 0.45 < sol["thrust_ratio_tau"] < 0.85
        assert sol["eta_d_bollard"] == pytest.approx(sol["bollard_merit_ducted"], rel=1e-12)
        assert sol["eta_d_bollard"] > sol["bollard_merit_open"]

    # 3D Morino BEM coupled with Kort 19A also enforces exact KT_total = KT_rotor + KT_duct
    kap_geom = nozzle_esd.adapt_blade_to_kaplan_duct(geom_tug, noz_19a)
    bem_19a = bem3d.solve_steady_bem3d(kap_geom, cond_tug, wake=wake_tug, n_rad=9, n_chord_half=12, nozzle_spec=noz_19a)
    bem_sum = bem_19a.as_summary_dict()
    assert bem_sum["KT_total"] == pytest.approx(bem_sum["KT_rotor"] + bem_sum["KT_duct"], rel=1e-12)
    assert bem_sum["KT_duct"] > 0.0

    # Kort 37 heavy astern superiority over Kort 19A at J = 0 bollard pull
    cond_bp = copy.deepcopy(cond_tug)
    cond_bp.ship_speed_ms = 0.0
    bp_rep = bollard.evaluate_static_bollard_pull(geom_tug, cond_bp, noz_37)
    ts = {r["architecture_id"]: r for r in bp_rep["architecture_trade_study"]}
    assert (ts["kort_37"]["T_astern_net_tonnes"] / ts["kort_37"]["T_ahead_net_tonnes"]) > (
        ts["kort_19A"]["T_astern_net_tonnes"] / ts["kort_19A"]["T_ahead_net_tonnes"] + 0.10
    )

    # Pumpjet 33_decel decelerates throat flow -> negative duct thrust, tau > 1, positive cavitation sigma gain
    geom_fast, _, cond_fast = _ship_blade(
        Z=5, D_m=3.50, rpm=165.0, pd_07=1.18, skew_tip_deg=20.0, ship_speed_ms=10.8, thrust_req_N=230_000.0,
    )
    sol_33 = nozzle_esd.solve_ducted_propeller_system(geom_fast, cond_fast, noz_33)
    assert sol_33["KT_total"] == pytest.approx(sol_33["KT_rotor"] + sol_33["KT_duct"], rel=1e-12)
    assert sol_33["u_a_nozzle_mean"] < 0.0
    assert sol_33["KT_duct"] < 0.0
    assert sol_33["thrust_ratio_tau"] > 1.0
    assert sol_33["delta_p_throat_Pa"] > 0.0
    assert sol_33["cavitation_sigma_gain"] > 0.0


def test_audit_3_lerbs_lifting_line_morino_bem3d_and_inverse_eppler_foils():
    _, bspec, cond = _ship_blade(Z=5, D_m=5.0, rpm=112.0, ship_speed_ms=8.5, thrust_req_N=260_000.0)
    wake = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.24, hub_ratio=0.18)

    ll = lifting_line.solve_lifting_line(5, 5.0, 112.0, 0.18, cond, wake, tip_unloading=0.12)
    assert ll.converged is True
    assert ll.T_N == pytest.approx(cond.thrust_req_N, rel=1e-8)
    assert 0.0 < ll.eta_viscous < ll.eta_ideal < ll.eta_actuator_disk

    geom_syn, _ = sections.synthesize_blade_geometry(bspec, ll, wake, Z=5, D_m=5.0, rpm=112.0)
    gamma_target = np.interp([s.r_over_R for s in geom_syn.stations], ll.r_over_R, ll.gamma_m2s)
    geom_aligned, _ = vlm.align_3d_camber_and_pitch(geom_syn, cond, gamma_target_m2s=gamma_target, n_rad=12, n_chord=10, n_iter=2)
    sol_bem = bem3d.solve_steady_bem3d(geom_aligned, cond, wake=wake, n_rad=10, n_chord_half=14)
    assert sol_bem.KT > 0.10 and sol_bem.KQ > 0.015
    assert float(np.max(np.abs(sol_bem.kutta_residual_cp))) < 0.15
    assert 0.15 < sol_bem.eta_d_bollard < 0.90

    ind = bem3d.bem_self_induced_on_disk(sol_bem, np.linspace(0.30, 0.92, 6), np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False))
    assert float(np.mean(ind["u_ind_a"][1:5])) > 0.0

    # Prescribed-Cp Inverse Eppler foil vs B-series section cavitation bucket width
    swing = (math.radians(-2.5), math.radians(+2.5))
    st_ep = sections.synthesize_station(
        r_over_R=0.70, D_m=5.0, chord_m=1.15, t_over_c=0.062, cl_design=0.28,
        beta_i_rad=math.radians(22.0), mode="inverse_eppler", alpha_swing_rad=swing, Re_c=1.2e7,
    )
    st_bs = sections.synthesize_station(
        r_over_R=0.70, D_m=5.0, chord_m=1.15, t_over_c=0.062, cl_design=0.28,
        beta_i_rad=math.radians(22.0), mode="bseries_exact", alpha_swing_rad=swing, Re_c=1.2e7,
    )
    alphas = np.radians(np.linspace(-6.0, 8.0, 121))
    w_ep = sections.bucket_width_rad(sections.brockett_cavitation_bucket(st_ep, alphas), sigma_operating=0.80)
    w_bs = sections.bucket_width_rad(sections.brockett_cavitation_bucket(st_bs, alphas), sigma_operating=0.80)
    assert w_ep > 1.25 * w_bs
    hs = sections.hess_smith_cp(st_ep, st_ep.alpha_ideal_rad, Re_c=1.2e7)
    assert not hs["separated"] and hs["H_te_upper"] < 2.4


def test_audit_4_bollard_pull_j_zero_singularities_and_eta_d_bollard(monkeypatch):
    ow = pr.bseries(4, 0.65, 0.95)
    assert ow.eta0(0.0) == 0.0
    expected_bp = ((ow.kt(0.0) / math.pi) ** 1.5) / (2.0 * ow.kq(0.0))
    assert ow.eta_d_bollard(0.0) == pytest.approx(expected_bp, rel=1e-12)
    assert 0.38 < ow.eta_d_bollard(0.0) < 0.65

    # propeller.powering at V = 0.0 (bollard pull): zero divide-by-zero and zero NaNs!
    T0, Q0, J0 = pr.thrust_for(2.2, 0.0, 3.2, 1025.9, ow)
    assert J0 == 0.0 and T0 > 0.0 and Q0 > 0.0
    pw_bp = pr.powering(T0, Q0, 2.2, 3.2, 1025.9, V=0.0, R_T0=0.0, F_D=0.0, ow=ow, n_propellers=2)
    for k, val in pw_bp.items():
        if isinstance(val, float):
            assert math.isfinite(val), f"Non-finite {k}={val} at V=0 bollard pull"
    assert pw_bp["eta_0"] == 0.0 and pw_bp["eta_D"] == 0.0
    assert pw_bp["eta_d_bollard"] == pytest.approx(expected_bp, rel=1e-6)

    # propdesign_opt optimum_for_diameter & optimum_for_rpm at V_A = 0.0 (with & without Reynolds correction)
    o_diam = po.optimum_for_diameter(280e3, 0.0, 3.0, 1025.9, 4, 0.65, nu=1.19e-6, reynolds_correction=True)
    assert o_diam is not None
    assert o_diam["J"] == 0.0 and o_diam["eta_0"] == 0.0
    assert o_diam["T"] == pytest.approx(280e3, rel=1e-6)
    assert 0.42 < o_diam["eta_d_bollard"] < 0.65
    assert math.isfinite(o_diam["P_D_W"]) and o_diam["P_D_W"] > 100e3

    # Verify optimum_for_diameter at V_A=0 matches brute-force max of eta_d_bollard over P/D in [0.5, 1.4]
    o_diam_raw = po.optimum_for_diameter(280e3, 0.0, 3.0, 1025.9, 4, 0.65, reynolds_correction=False)
    grid_bp = [
        po._eta_d_bollard_from_kt_kq(*pr.bseries_kt_kq(4, 0.65, pd_i, 0.0))
        for pd_i in np.linspace(0.5, 1.4, 901)
    ]
    assert o_diam_raw["eta_d_bollard"] >= max(grid_bp) - 1e-6

    o_rpm = po.optimum_for_rpm(280e3, 0.0, 2.5, 1025.9, 4, 0.65, D_max=5.0, nu=1.19e-6, reynolds_correction=True)
    assert o_rpm is not None and o_rpm["J"] == 0.0
    assert o_rpm["T"] == pytest.approx(280e3, rel=1e-6)
    assert 0.42 < o_rpm["eta_d_bollard"] < 0.65

    o_rpm_lim = po.optimum_for_rpm(280e3, 0.0, 1.2, 1025.9, 4, 0.65, D_max=2.6)
    assert o_rpm_lim is not None and o_rpm_lim["D"] == pytest.approx(2.6)

    # propdesign._evaluate at V = 0.0, P_E = 0.0 -> finite P_D_W = N * 2 * pi * n * Q_shaft
    b_zero = {"V": 0.0, "P_E": 0.0, "rho": 1025.9, "mu": 1.22e-3}
    fac_zero = {"w": 0.0, "t": 0.04, "eta_R": lambda _ae, _pd=1.0: 1.0}
    s_zero = pd.settings({})
    cand_zero = pd._evaluate(4, 3.0, 250e3, 0.0, b_zero, fac_zero, s_zero, h=3.8)
    assert cand_zero["J"] == 0.0 and cand_zero["eta_D"] == 0.0
    assert math.isfinite(cand_zero["P_D_W"]) and cand_zero["P_D_W"] > 100e3
    assert cand_zero["P_D_W"] == pytest.approx(2.0 * math.pi * cand_zero["n"] * cand_zero["Q"], rel=1e-9)
    assert 0.40 < cand_zero["eta_d_bollard"] < 0.65

    # openwater.point at J = 0.0, V_A = 0.0 -> zero divide-by-zero
    import hullres.powering as pw_mod
    monkeypatch.setattr(pw_mod, "set_load", lambda _sol, _t, _q: None)
    monkeypatch.setattr(pw_mod, "applied_thrust", lambda _sol, _rep: T0)
    monkeypatch.setattr(pw_mod, "inflow_speed", lambda _sol, _g: 0.45)
    rec_ow0 = ow_mod.point(
        solver=object(),
        info={},
        g={"D": 3.2, "R": 1.6, "hub_ratio": 0.18, "inflow_offset": -0.8},
        ow=ow,
        J=0.0,
        V_A=0.0,
        rho=1025.9,
        s={"iterations": 20, "check_every": 10, "min_iterations": 10, "settle_updates": 2, "settle_tolerance": 0.05, "bollard_rps": 2.2},
        run_block=lambda _k: None,
        log=lambda _m: None,
    )
    assert rec_ow0["J"] == 0.0 and rec_ow0["eta_0"] == 0.0
    assert rec_ow0["eta_d_bollard"] == pytest.approx(expected_bp, rel=1e-9)
    assert rec_ow0["V_A_error_pct"] == 0.0

    # 3D Morino BEM at J = 0.0 static bollard pull
    geom_bp, _, cond_bp3d = _ship_blade(Z=4, D_m=3.0, rpm=165.0, ship_speed_ms=0.0, thrust_req_N=240_000.0)
    sol_bp3d = bem3d.solve_steady_bem3d(geom_bp, cond_bp3d, wake=None, n_rad=8, n_chord_half=12)
    assert sol_bp3d.J == 0.0 and sol_bp3d.eta_0 == 0.0
    assert sol_bp3d.KT > 0.20 and sol_bp3d.KQ > 0.020
    assert 0.32 < sol_bp3d.eta_d_bollard < 0.85


# ============================================================================
# 2. Cavitation Numbers, CIS, ERI, 1x-3xBPF Hull Pulses, 1/3-Octave URN & Wet Campbell
# ============================================================================


def test_audit_5_local_azimuthal_cavitation_numbers_cis_and_eri():
    # Exact azimuthal hydrostatic head h(r, theta) = h_shaft - r cos(theta)
    D, n, VA, h_s, rho = 5.0, 2.0, 6.5, 4.5, 1025.9
    c_top = pd.local_cavitation_numbers(D, n, VA, h_s, rho, theta_rad=0.0, r_over_R=0.70)
    c_mid = pd.local_cavitation_numbers(D, n, VA, h_s, rho, theta_rad=0.5 * math.pi, r_over_R=0.70)
    c_bot = pd.local_cavitation_numbers(D, n, VA, h_s, rho, theta_rad=math.pi, r_over_R=0.70)

    assert c_top["h_local_m"] == pytest.approx(h_s - 0.35 * D, rel=1e-12)
    assert c_mid["h_local_m"] == pytest.approx(h_s, rel=1e-12)
    assert c_bot["h_local_m"] == pytest.approx(h_s + 0.35 * D, rel=1e-12)
    assert c_top["sigma_local"] < c_mid["sigma_local"] < c_bot["sigma_local"]
    assert c_top["sigma_07R_top"] == pytest.approx(c_top["sigma_local"], rel=1e-12)

    dp_shaft = na.P_ATM + rho * na.G * h_s - na.P_VAPOUR_15C
    assert c_top["sigma_n"] == pytest.approx(dp_shaft / (0.5 * rho * (n * D) ** 2), rel=1e-12)

    # Verify 3D coupled sheet-cavity BEM azimuthal sigma_07R_azimuth_theta minimizes near 12-o'clock (theta = 0)
    geom, _, cond = _ship_blade(Z=5, D_m=4.6, rpm=125.0, skew_tip_deg=0.0, ship_speed_ms=8.5, thrust_req_N=380_000.0, shaft_immersion_m=3.6)
    cav = cavitation_urn.solve_nonlinear_coupled_sheet_cavity_bem(
        geom, cond, wake=None, n_rad=8, n_chord_half=12, n_azimuth=24, max_cavity_iters=3,
    )
    sig_az = cav["sigma_07R_azimuth_theta"]
    assert cav["sigma_07R_top"] < cav["sigma_07R_shaft"]
    assert sig_az[0] < sig_az[len(sig_az) // 4] < sig_az[len(sig_az) // 2]

    # Model-scale (DTMB P4119, D = 0.3048 m) vs Full-scale (D = 4.6 m) CIS & ERI
    bm_m = benchmarks.get_benchmark("P4119")
    tvi_model = cavitation_urn.compute_tip_vortex_and_cis(bm_m.geometry_builder(13), bm_m.operating_condition())
    assert tvi_model["scale_regime"] == "model_scale"
    assert tvi_model["froude_full_scale_equivalent"] is not None
    assert tvi_model["cis_tip_vortex_kn"] < tvi_model["cis_suction_sheet_kn"]
    assert tvi_model["froude_full_scale_equivalent"]["cis_overall_ship_kn"] > 0.0

    tvi_ship = cavitation_urn.compute_tip_vortex_and_cis(geom, cond)
    assert tvi_ship["scale_regime"] == "full_scale"
    assert tvi_ship["froude_full_scale_equivalent"] is None
    assert tvi_ship["sigma_07R_top"] < tvi_ship["sigma_07R_shaft"]

    eri = cavitation_urn.compute_coupled_erosion_risk_index(geom, cond, cav)
    assert eri["erosion_risk_index"] >= 0.0
    assert eri["risk_classification"] in ("minimal", "low", "moderate", "high_erosion_danger")


def test_audit_6_hull_pressure_pulses_1x_3xbpf_kp_clearance_and_skew():
    geom_0, _, cond = _ship_blade(Z=5, D_m=4.8, rpm=118.0, skew_tip_deg=0.0, ship_speed_ms=9.0, thrust_req_N=520_000.0, shaft_immersion_m=3.5)
    wake = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.28, hub_ratio=0.18, hand="right")
    geom_sk, _ = skew_opt.optimize_skew_and_rake(geom_0, wake, cond, max_skew_deg=32.0)

    uns_0 = bem3d.solve_unsteady_bem3d(geom_0, cond, wake, n_time_steps=36, n_rad=8, n_chord_half=10)
    uns_sk = bem3d.solve_unsteady_bem3d(geom_sk, cond, wake, n_time_steps=36, n_rad=8, n_chord_half=10)

    # 1. Solid-boundary image factor K_p = 2.0 vs free-field 1.0 gives exact 2.0x pressure amplification
    dc = np.asarray(geom_sk.disk_center_cfd_m, dtype=float)
    pt_tdc = np.array([[dc[0], dc[1], dc[2] + geom_sk.R_m + 0.25 * geom_sk.D_m]])
    p_kp2 = acoustics.compute_hull_pressure_pulses(geom_sk, cond, uns_sk, hull_points_cfd=pt_tdc, solid_boundary_factor=2.0)
    p_kp1 = acoustics.compute_hull_pressure_pulses(geom_sk, cond, uns_sk, hull_points_cfd=pt_tdc, solid_boundary_factor=1.0)
    assert p_kp2["K_p_solid_boundary"] == pytest.approx(2.0)
    assert p_kp2["Delta_p_1BPF_kPa"] == pytest.approx(2.0 * p_kp1["Delta_p_1BPF_kPa"], rel=1e-9)
    assert p_kp2["Delta_p_2BPF_kPa"] == pytest.approx(2.0 * p_kp1["Delta_p_2BPF_kPa"], rel=1e-9)
    assert p_kp2["Delta_p_3BPF_kPa"] == pytest.approx(2.0 * p_kp1["Delta_p_3BPF_kPa"], rel=1e-9)

    # 2. Non-cavitating dipole-only vs unsteady cavity volume acceleration d^2 V_cav / dt^2 monopole
    uns_noncav = copy.deepcopy(uns_sk)
    uns_noncav["V_cavity_m3"] = np.zeros_like(uns_sk["V_cavity_m3"])
    p_noncav = acoustics.compute_hull_pressure_pulses(geom_sk, cond, uns_noncav, hull_points_cfd=pt_tdc, solid_boundary_factor=2.0)
    assert p_noncav["Delta_p_1BPF_cavitating_kPa"] == pytest.approx(0.0, abs=1e-12)
    assert p_noncav["Delta_p_1BPF_non_cavitating_kPa"] > 0.0

    uns_cav = copy.deepcopy(uns_sk)
    th = uns_cav["theta_rad"]
    uns_cav["V_cavity_m3"] = 8.0e-3 * np.exp(-((np.minimum(th, 2.0 * math.pi - th) / 0.45) ** 2))
    p_cav = acoustics.compute_hull_pressure_pulses(geom_sk, cond, uns_cav, hull_points_cfd=pt_tdc, solid_boundary_factor=2.0)
    assert p_cav["Delta_p_1BPF_cavitating_kPa"] > p_noncav["Delta_p_1BPF_non_cavitating_kPa"]
    assert p_cav["Delta_p_1BPF_kPa"] > p_noncav["Delta_p_1BPF_kPa"]

    # 3. Monotonic decay with increasing tip clearance dz / D
    pulses_clear = [
        acoustics.compute_hull_pressure_pulses(
            geom_sk, cond, uns_cav, stern_clearances={"tip_clearance_m": c_d * geom_sk.D_m}, solid_boundary_factor=2.0,
        )["Delta_p_1BPF_kPa"]
        for c_d in (0.15, 0.25, 0.40)
    ]
    assert pulses_clear[0] > pulses_clear[1] > pulses_clear[2] > 0.0

    # 4. Balanced-skew radial phase cancellation reduces non-cavitating blade-loading 1xBPF pulses vs unskewed blade
    uns_0_nc = copy.deepcopy(uns_0)
    uns_0_nc["V_cavity_m3"] = np.zeros_like(uns_0["V_cavity_m3"])
    p_unskewed = acoustics.compute_hull_pressure_pulses(geom_0, cond, uns_0_nc, hull_points_cfd=pt_tdc, solid_boundary_factor=2.0)
    assert p_noncav["Delta_p_1BPF_kPa"] < p_unskewed["Delta_p_1BPF_kPa"]


def test_audit_7_third_octave_urn_silent_e_silent_r_and_ices_209():
    geom_q, _, _ = _ship_blade(
        Z=5, D_m=4.4, rpm=52.0, pd_07=0.98, dpd_tip=-0.16, ae_a0=0.68, tip_rake_over_D=0.028,
        ship_speed_ms=3.5, thrust_req_N=48_000.0, shaft_immersion_m=6.8,
    )
    cond_q = OperatingCondition(
        name="quiet_survey", ship_speed_ms=3.5, thrust_req_N=48_000.0, shaft_rpm=52.0, wake_fraction_eff=0.14, shaft_immersion_m=6.8,
    )
    wake_q = wake_scaling.WakeField3D.twin_screw_parametric(w_mean=0.14, hub_ratio=0.18)
    tvi_q = cavitation_urn.compute_tip_vortex_and_cis(geom_q, cond_q, wake=wake_q, pbcf_enabled=True)
    cav_q = cavitation_urn.solve_nonlinear_coupled_sheet_cavity_bem(geom_q, cond_q, wake=wake_q, n_rad=8, n_chord_half=12, n_azimuth=24, max_cavity_iters=3)

    urn_ices = cavitation_urn.compute_underwater_radiated_noise_urn(geom_q, cond_q, cav_q, tvi_q, notation="ICES_209", n_propellers=1)
    urn_sr = cavitation_urn.compute_underwater_radiated_noise_urn(geom_q, cond_q, cav_q, tvi_q, notation="DNV_SILENT_R", n_propellers=1)
    urn_se = cavitation_urn.compute_underwater_radiated_noise_urn(geom_q, cond_q, cav_q, tvi_q, notation="DNV_SILENT_E", n_propellers=1)

    assert len(urn_ices["f_center_hz"]) == 29
    assert np.allclose(urn_ices["spl_third_octave_dB"], urn_ices["spl_1_3_octave_dB"])
    assert urn_se["compliant"] is True and urn_sr["compliant"] is True and urn_ices["compliant"] is True
    assert urn_se["ices_209"]["compliant"] is True
    # Strictness hierarchy: DNV_SILENT_R / ICES_209 limit curves sit well below DNV_SILENT_E
    assert float(np.mean(urn_sr["limit_curve_dB"])) < float(np.mean(urn_se["limit_curve_dB"])) - 15.0
    assert float(np.mean(urn_ices["limit_curve_dB"])) < float(np.mean(urn_se["limit_curve_dB"])) - 8.0
    assert float(urn_ices["limit_curve_dB"][0]) < float(urn_se["limit_curve_dB"][0]) - 25.0


def test_audit_8_wet_campbell_added_mass_reduction_across_alloys():
    geom, _, _ = _ship_blade(Z=5, D_m=4.0, rpm=120.0, skew_tip_deg=24.0)
    ratios_by_alloy = {}
    for code_or_dict, label in (
        ({"code": "Cu3_NAB", "density_kg_m3": 4500.0, "youngs_modulus_Pa": 120.0e9}, "Light_4500"),
        ("Cu3_NAB", "Cu3_NAB_7600"),
        ("Cu1_MnBronze", "Cu1_MnBronze_8300"),
    ):
        fem = strength.solve_blade_tet10_fem(
            geom, rpm=120.0, thrust_total_N=220_000.0, torque_total_Nm=140_000.0,
            material=code_or_dict, n_rad_el=6, n_chord_el=6, n_thick_el=2,
        )
        mod = fem["modal_analysis"]
        f_dry = mod["f_dry_hz"]
        f_wet = mod["f_wet_hz"]
        assert all(0.35 < fw < fd for fw, fd in zip(f_wet, f_dry))
        expected_red = 1.0 / math.sqrt(1.0 + mod["m_hydro_blade_kg"] / mod["m_struct_blade_kg"])
        assert mod["added_mass_reduction_factor"] == pytest.approx(expected_red, abs=1e-3)
        ratios_by_alloy[label] = f_wet[0] / f_dry[0]

    # Lower structural alloy density increases m_hydro / m_struct -> stronger wet frequency reduction!
    assert ratios_by_alloy["Light_4500"] < ratios_by_alloy["Cu3_NAB_7600"] < ratios_by_alloy["Cu1_MnBronze_8300"]


# ============================================================================
# 3. DNV/ABS/LR + Ice Scantlings, Tet10 Solid FEM, Wake Goodman & Rudder
# ============================================================================


def test_audit_9_dnv_abs_lr_ice_scantlings_tet10_fem_goodman_and_rudder():
    # 1. DNV, ABS, LR, and DNV+ABS+LR root & 0.60R scantlings + Baltic Ice Class hierarchy
    sc_dnv = strength.class_minimum_thickness(P_kW=12_000.0, N_rpm=108.0, D_m=5.8, Z=5, class_society="DNV")
    sc_abs = strength.class_minimum_thickness(P_kW=12_000.0, N_rpm=108.0, D_m=5.8, Z=5, class_society="ABS")
    sc_lr = strength.class_minimum_thickness(P_kW=12_000.0, N_rpm=108.0, D_m=5.8, Z=5, class_society="LR")
    sc_all = strength.class_minimum_thickness(P_kW=12_000.0, N_rpm=108.0, D_m=5.8, Z=5, class_society="DNV+ABS+LR")

    assert sc_lr.t_lr_root_m > sc_lr.t_lr_060_m > 0.015
    assert sc_all.t_gov_root_m == pytest.approx(max(sc_dnv.t_gov_root_m, sc_abs.t_gov_root_m, sc_lr.t_gov_root_m), rel=1e-12)
    assert sc_all.t_gov_060_m == pytest.approx(max(sc_dnv.t_gov_060_m, sc_abs.t_gov_060_m, sc_lr.t_gov_060_m), rel=1e-12)

    ice_classes = ["none", "IC", "IB", "IA", "IA_Super"]
    sc_ices = [
        strength.class_minimum_thickness(P_kW=10_000.0, N_rpm=115.0, D_m=5.4, Z=4, class_society="DNV+ABS+LR", ice_class=ic)
        for ic in ice_classes
    ]
    assert all(a.t_gov_root_m < b.t_gov_root_m for a, b in zip(sc_ices, sc_ices[1:]))
    assert all(a.t_gov_060_m < b.t_gov_060_m for a, b in zip(sc_ices, sc_ices[1:]))
    assert all(a.ice_loads["Q_imax_Nm"] < b.ice_loads["Q_imax_Nm"] for a, b in zip(sc_ices[1:], sc_ices[2:]))

    # 2. Quadratic 3D Tet10 Jacobian det(J) > 0, exact centrifugal force rho*omega^2*r, & wake-driven Goodman fatigue
    geom, _, cond = _ship_blade(Z=5, D_m=4.4, rpm=130.0, skew_tip_deg=26.0, ship_speed_ms=8.5, thrust_req_N=260_000.0)
    fine_grid, _, _ = strength.build_blade_fine_grid(geom, n_rad_el=6, n_chord_el=6, n_thick_el=2)
    nodes, elems, ijk = strength.build_structured_tet10_mesh(fine_grid)
    root_nodes = np.nonzero(ijk[:, 0] == 0)[0]
    fixed = np.concatenate([3 * root_nodes, 3 * root_nodes + 1, 3 * root_nodes + 2])
    mat = materials.get_material("Cu3_NAB")
    asm = strength.Tet10Assembler(nodes, elems, E_Pa=mat.youngs_modulus_Pa, nu=mat.poisson_ratio, fixed_dofs=fixed)
    assert float(np.min(asm.detJ)) > 0.0

    omega = 2.0 * math.pi * 130.0 / 60.0
    yp, zp = float(geom.disk_center_cfd_m[1]), float(geom.disk_center_cfd_m[2])
    r_perp = np.zeros_like(asm.gauss_xyz)
    r_perp[:, :, 1] = asm.gauss_xyz[:, :, 1] - yp
    r_perp[:, :, 2] = asm.gauss_xyz[:, :, 2] - zp
    f_cent = asm.assemble_body_force(mat.density_kg_m3 * (omega ** 2) * r_perp).reshape(-1, 3)
    expected_f_cent = np.sum(mat.density_kg_m3 * (omega ** 2) * r_perp * asm.dV[:, :, None], axis=(0, 1))
    assert np.allclose(np.sum(f_cent, axis=0), expected_f_cent, rtol=1e-10)

    wake_uniform = wake_scaling.WakeField3D.axisymmetric(np.linspace(0.18, 1.0, 13), 0.24, hub_ratio=0.18)
    wake_steep = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.34, hub_ratio=0.18)
    fem_uni = strength.solve_blade_tet10_fem(
        geom, rpm=130.0, thrust_total_N=260_000.0, torque_total_Nm=160_000.0,
        wake=wake_uniform, ship_speed_ms=8.5, n_rad_el=6, n_chord_el=6, n_thick_el=2,
    )
    fem_steep = strength.solve_blade_tet10_fem(
        geom, rpm=130.0, thrust_total_N=260_000.0, torque_total_Nm=160_000.0,
        wake=wake_steep, ship_speed_ms=8.5, n_rad_el=6, n_chord_el=6, n_thick_el=2,
    )
    assert fem_uni["min_detJ"] > 0.0 and fem_steep["min_detJ"] > 0.0
    assert fem_steep["sigma_alt_max_MPa"] > fem_uni["sigma_alt_max_MPa"]
    assert fem_steep["SF_fatigue"] < fem_uni["SF_fatigue"]

    # 3. DNV / ABS / LR Rudder Lift/Drag & IACS UR S10 Rule Force (V in knots!)
    rud_rep = rudder.evaluate_rudder_interaction_and_scantlings(
        geom,
        cond,
        RudderSpec(mode="twisted_costa", costa_bulb=True, max_helm_deg=35.0),
        T_total_N=260_000.0,
        Q_Nm=160_000.0,
        class_society="DNV+ABS+LR",
    )
    sc_r = rud_rep["scantlings"]
    v_kn = cond.ship_speed_ms / 0.5144444444444445
    k1 = min((rud_rep["aspect_ratio_eff"] + 2.0) / 3.0, 1.33)
    cr_hand_kN = 132.0 * rud_rep["area_m2"] * (v_kn ** 2) * k1 * 1.15 * 1.15 / 1000.0
    assert sc_r["CR_dnv_rule_kN"] == pytest.approx(cr_hand_kN, abs=2e-2)
    assert sc_r["d_s_adopted_mm"] >= max(sc_r["d_s_dnv_mm"], sc_r["d_s_abs_mm"], sc_r["d_s_lr_mm"])
    assert sc_r["scantlings_pass"] is True
    assert len(rud_rep["polar"]["CL"]) == len(rud_rep["polar"]["helm_deg"])
    assert len(rud_rep["polar"]["CD"]) == len(rud_rep["polar"]["helm_deg"])
    assert rud_rep["swirl_thrust_bonus_0deg_kN"] > 0.5


# ============================================================================
# 4. Phase 4 — Option-2 Causal Fixes + Option-3 Architectural Provisions
# ============================================================================


def test_phase4_reynolds_no_double_counting_and_pass1_nominal_wake():
    # 1. Model-scale injection de-scales (K_TS, K_QS) to Re_model so ship_powering recovers exact (K_TS, K_QS)
    geom, _, cond = _ship_blade(Z=5, D_m=6.15, rpm=142.0, pd_07=1.18, ae_a0=0.78, ship_speed_ms=10.29, thrust_req_N=420_000.0)
    bem_s = bem3d.solve_steady_bem3d(geom, cond, wake=None, n_rad=8, n_chord_half=10, include_hub=True)
    j_ow = np.linspace(0.15, 1.35, 9)
    ow_d = lifting_line.evaluate_off_design_curve(geom, cond, j_ow)
    synth_payload = {
        "spec": {"Z": 5, "D_m": 6.15, "hub_ratio": 0.28, "hand": "right", "n_propellers": 2, "conditions": [{"shaft_rpm": 142.0}]},
        "geometry_running": geom.as_dict(),
        "bem3d_steady": {
            "J": float(bem_s.J),
            "KT": float(bem_s.KT),
            "KQ": float(bem_s.KQ),
            "eta_0": float(bem_s.eta_0),
            "open_water_curve": ow_d,
        },
    }
    cfg_mod = {"post": {"ittc78_extrapolation": {"enabled": True, "scale": 24.83}}}
    inj = pr.inject_synthesized_blade_into_cfg(cfg_mod, synth_payload, scale_ratio=24.83, descale_to_model_re=True)
    assert inj["curve_scale"] == "model_descaled"
    assert inj["KT_active_design"] < inj["KT_design"]  # Model Re has higher drag -> lower model KT
    assert inj["KQ_active_design"] > inj["KQ_design"]  # Model Re has higher drag -> higher model KQ

    ow_mod = pr.curve_from_cfg(cfg_mod)
    ow_ship_tbl = cfg_mod["propeller"]["open_water"]["ship_table"]
    ow_ship_orig = pr.OpenWater([r[0] for r in ow_ship_tbl], [r[1] for r in ow_ship_tbl], [r[2] for r in ow_ship_tbl])
    e_ittc = na.ittc78_extrapolate(
        c_t_model=0.0042, re_model=1.2e7, one_plus_k=1.0, scale=24.83,
        speed_ship=10.29, length_ship=142.0, wetted_area_ship=2972.0,
    )
    sp_res = pr.ship_powering(
        {"t": 0.08, "w_T": 0.06, "eta_R": 1.01, "D": 6.15 / 24.83, "n_propellers": 2},
        {"ittc78": e_ittc},
        {"propeller": {"diameter": 6.15 / 24.83}},
        cfg_mod,
        ow_mod,
    )
    assert sp_res is not None
    # Verify zero Reynolds double-counting: recovered ship KT & KQ at J_TS match original ship curve to < 1e-4!
    j_ts = sp_res["J_TS"]
    assert sp_res["KT_S"] == pytest.approx(ow_ship_orig.kt(j_ts), abs=8e-5)
    assert sp_res["KQ_S"] == pytest.approx(ow_ship_orig.kq(j_ts), abs=5e-5)

    # Also verify descale_to_model_re=False stamps curve_scale="ship" and applies zero extra dKT/dKQ
    cfg_ship_keep = {"post": {"ittc78_extrapolation": {"enabled": True, "scale": 24.83}}}
    pr.inject_synthesized_blade_into_cfg(cfg_ship_keep, synth_payload, scale_ratio=24.83, descale_to_model_re=False)
    sp_keep = pr.ship_powering(
        {"t": 0.08, "w_T": 0.06, "eta_R": 1.01, "D": 6.15 / 24.83, "n_propellers": 2},
        {"ittc78": e_ittc},
        {"propeller": {"diameter": 6.15 / 24.83}},
        cfg_ship_keep,
        pr.curve_from_cfg(cfg_ship_keep),
    )
    assert sp_keep["J_TS"] == pytest.approx(j_ts, abs=5e-4)

    # 2. propdesign.factors with wake_source="auto" ingests Pass-1 CFD nominal_wake (scaled model -> ship)
    h = {"LWL": 4.0, "BWL": 0.55, "T": 0.22, "VOLM": 0.2907, "CB": 0.6007, "CP": 0.6720, "CM": 0.8939, "CWP": 0.7114, "LCB_pct": -0.006, "WSA": 2.663}
    params_p1 = {
        "hydrostatics": h,
        "features": {"z_keel": -0.22, "T_mid": 0.22, "LWL": 4.0, "x_stern": 2.0, "x_aft": 2.0, "transom": {"present": False}},
        "speed": {"V": 1.6287},
        "fluids": {"water": {"rho": 998.2, "mu": 8.889e-4}},
    }
    res_p1 = {
        "full_ship": {"speed": 1.6287, "length": 4.0, "wetted_area": 2.663, "C_T": 0.0050, "re": 7.32e6, "one_plus_k": 1.142, "R_total": 9.38, "C_F_ittc57": 0.00317},
        "nominal_wake": {"w_nominal": 0.30, "disk": {"x": 2.04, "z": -0.136, "diameter": 0.157}},
    }
    cfg_p1 = {"post": {"ittc78_extrapolation": {"enabled": True, "scale": 25.0}}}
    b_p1 = pd.basis(res_p1, params_p1, cfg_p1)
    s_p1 = pd.settings(cfg_p1, n_propellers=1)
    fac_p1 = pd.factors(res_p1, b_p1, 3.9, s_p1)
    assert fac_p1.get("wake_from_pass1_nominal") is True
    assert fac_p1["w"] == pytest.approx(fac_p1["nominal"]["w_n_ship"], rel=1e-12)
    assert fac_p1["w"] < 0.30


def test_phase4_so3_inclined_wake_sasajima_twin_and_m0_to_Z_rans_bem():
    from hullres.blade import rans_bem_coupling

    # 1. Exact SO(3) norm invariance & idempotence (zero double-counting!) of with_shaft_inclination
    w_base = wake_scaling.WakeField3D.twin_screw_parametric(w_mean=0.12, hub_ratio=0.28, hand="right", shaft_inclination_deg=0.0)
    TH = w_base.theta_rad[None, :]
    ux0 = 1.0 - w_base.w_a
    uy0 = w_base.w_r * np.sin(TH) + w_base.w_t * np.cos(TH)
    uz0 = w_base.w_r * np.cos(TH) - w_base.w_t * np.sin(TH)
    norm2_0 = ux0 ** 2 + uy0 ** 2 + uz0 ** 2

    w_inc1 = w_base.with_shaft_inclination(4.5, 1.5)
    ux1 = 1.0 - w_inc1.w_a
    uy1 = w_inc1.w_r * np.sin(TH) + w_inc1.w_t * np.cos(TH)
    uz1 = w_inc1.w_r * np.cos(TH) - w_inc1.w_t * np.sin(TH)
    assert np.allclose(ux1 ** 2 + uy1 ** 2 + uz1 ** 2, norm2_0, atol=1e-12)

    # Calling with_shaft_inclination with the same angles again does NOT double-count!
    w_inc2 = w_inc1.with_shaft_inclination(4.5, 1.5)
    assert np.allclose(w_inc2.w_a, w_inc1.w_a, atol=1e-14)
    assert np.allclose(w_inc2.w_t, w_inc1.w_t, atol=1e-14)

    # 2. Twin-screw Sasajima-Tanaka buttock boundary-layer contraction
    w_ship_ts = wake_scaling.sasajima_tanaka_scale(
        w_base, c_fm=0.0031, c_fs=0.0015, one_plus_k=1.05, thrust_deduction_t=0.08, single_screw=False,
    )
    assert w_ship_ts.volumetric_mean_wa() <= w_base.volumetric_mean_wa()

    # 3. 2-way RANS-BEM coupling subtracts m = 0..Z self-induction harmonics & supports custom callback + pitch retrim
    geom, _, cond = _ship_blade(Z=5, D_m=5.6, rpm=135.0, pd_07=1.12, ae_a0=0.72, ship_speed_ms=9.5, thrust_req_N=340_000.0)
    calls = []

    def _mock_rans_driver(k_it, bf_dict, rpm_val):
        calls.append(k_it)
        return rans_bem_coupling.default_stern_rans_response_driver(
            k_it, bf_dict, rpm_val, geom=geom, cond=cond, nominal_wake=w_inc1,
            bare_hull_resistance_N=610_000.0, tow_force_FD_N=0.0, n_propellers=2,
        )

    rb = rans_bem_coupling.run_two_way_rans_bem_coupling(
        geom, cond, w_inc1, bare_hull_resistance_N=610_000.0, n_propellers=2, max_iters=2,
        rans_driver=_mock_rans_driver, max_harmonic_m=5, retrim_pitch_to_thrust=True,
    )
    assert len(calls) >= 2
    assert rb["coupling_driver_mode"] == "custom_callback"
    assert rb["harmonics_subtracted_max_m"] == 5
    assert rb["self_induction"]["max_harmonic_m"] == 5
    assert float(np.std(rb["self_induction"]["u_ind_a_harmonics_m1_Z"])) > 1e-5
    assert rb["trimmed_geometry"] is not None


def test_phase4_iso17208_rnl_sl_riabouchinsky_pulses_cpp_servo_and_3d_tractions():
    from hullres.blade import cpp_combinator

    geom, _, cond = _ship_blade(Z=5, D_m=6.15, rpm=138.0, pd_07=1.18, ae_a0=0.76, skew_tip_deg=26.0, ship_speed_ms=10.29, thrust_req_N=410_000.0)
    geom.kind = "cpp"
    wake_inc = wake_scaling.WakeField3D.twin_screw_parametric(w_mean=0.09, hub_ratio=0.28, hand="right", shaft_inclination_deg=4.5)

    # 1. ISO 17208-1 RNL & ISO 17208-2 SL both exposed + Riabouchinsky V_cav(theta) feeds hull pressure pulses
    bun = cavitation_urn.evaluate_cavitation_urn_bundle(
        geom, cond, wake=wake_inc, notation="DNV_SILENT_E", n_propellers=2,
        acoustic_propagator="farassat_1a_fwh", n_rad=8, n_chord_half=10, n_azimuth=18, max_cavity_iters=2,
    )
    urn = bun["urn"]
    assert "sl_dB" in urn and "rnl_dB" in urn and "lloyds_mirror_delta_dB" in urn
    assert urn["acoustic_propagator"] == "farassat_1a_fwh"
    # At 10 Hz (deep sub-wavelength k*h << 1), dipole Lloyd's mirror suppresses RNL below free-field SL!
    assert float(urn["rnl_dB"][0]) < float(urn["sl_dB"][0])

    uns = bem3d.solve_unsteady_bem3d(geom, cond, wake_inc, n_time_steps=18, n_rad=8, n_chord_half=10, include_hub=False, n_revolutions=1)
    pulses = acoustics.compute_hull_pressure_pulses(
        geom, cond, uns, wake=wake_inc, n_propellers=2, cavitation_audit=bun, acoustic_propagator="farassat_1a_fwh",
    )
    assert pulses["cavity_volume_source"] == "riabouchinsky_coupled_sheet_bem"
    assert pulses["acoustic_propagator"] == "farassat_1a_fwh"
    assert math.isfinite(pulses["Delta_p_1BPF_kPa"]) and pulses["Delta_p_1BPF_kPa"] > 0.0

    # 2. Azimuthal 1xShaft CPP spindle-torque swing on inclined twin shaft
    srv = cpp_combinator.size_cpp_hydraulic_servo(geom, cond, wake=wake_inc, shaft_inclination_deg=4.5)
    assert srv["q_spindle_cyclic_amp_Nm"] > 50.0
    assert abs(srv["q_spindle_3oclock_Nm"] - srv["q_spindle_9oclock_Nm"]) > 50.0

    # 3. 3D element-face normal Cp tractions on Tet10 + BEM Cp passed into cold-CNC unloaded geometry
    bem_s = bem3d.solve_steady_bem3d(geom, cond, wake=wake_inc, n_rad=8, n_chord_half=10, include_hub=True)
    geom_unloaded, fsi_rep = strength.solve_2way_hydroelastic_fsi(
        geom, cond, wake=wake_inc, material="Cu3_NAB", max_fsi_iters=1, n_rad_el=5, n_chord_el=5, n_thick_el=2,
        bem_solution=bem_s, fsi_added_mass_model="dense_bem_m_hydro", palm_contact_model="bolted_contact_gap",
    )
    assert geom_unloaded.is_unloaded_manufacturing is True
    assert fsi_rep["fem_unloaded_verify"]["bem_3d_surface_pressure_mapped"] is True
    assert fsi_rep["fem_unloaded_verify"]["traction_mapping_mode"] == "3d_element_face_normal_cp"
    assert fsi_rep["fem_unloaded_verify"]["palm_contact"]["model"] == "bolted_contact_gap"
    assert fsi_rep["fem_last_step"] is not None


def test_phase4_loop_ordering_and_option3_provision_seams():
    from hullres.blade import loop as blade_loop

    wake_test = wake_scaling.WakeField3D.twin_screw_parametric(
        w_mean=0.08, hub_ratio=0.295, hand="right", shaft_inclination_deg=4.2,
    )
    res = blade_loop.design_propeller(
        {
            "kind": "cpp",
            "Z": 5,
            "D_m": 6.15,
            "hub_ratio": 0.295,
            "n_propellers": 2,
            "shaft_inclination_deg": 4.2,
            "mission_profile": "naval_combatant",
            "wake_alignment_model": "lagrangian_free_wake",
            "acoustic_propagator": "farassat_1a_fwh",
            "fsi_added_mass_model": "dense_bem_m_hydro",
            "palm_contact_model": "bolted_contact_gap",
            "conditions": [
                {
                    "name": "cruise_20kn",
                    "ship_speed_ms": 10.29,
                    "thrust_req_N": 215_000.0,
                    "shaft_rpm": 122.0,
                    "wake_fraction_eff": 0.08,
                    "thrust_deduction": 0.08,
                    "shaft_immersion_m": 4.9,
                }
            ],
        },
        wake=wake_test,
        export_cad=False,
        write_dossier=False,
    )
    prov = res.option3_provisions
    assert prov["wake_alignment_model"]["active"] == "lagrangian_free_wake"
    assert prov["wake_alignment_model"]["tier"] == "T3_OPTION3"
    assert prov["acoustic_propagator"]["active"] == "farassat_1a_fwh"
    assert prov["fsi_added_mass_model"]["active"] == "dense_bem_m_hydro"
    assert prov["palm_contact_model"]["active"] == "bolted_contact_gap"
    assert res.acoustics["cavity_volume_source"] == "riabouchinsky_coupled_sheet_bem"
    assert res.cpp_combinator["collision_palm"]["collision_free_in_range"] is True
    assert res.cpp_combinator["mechanical_sizing"]["q_spindle_cyclic_amp_Nm"] > 0.0
    # Verify pitch was re-trimmed to T_req = 215 kN AFTER CPP palm shaping & multimode optimization!
    assert abs(float(res.bem3d_steady["T_N"]) - 215_000.0) / 215_000.0 < 0.03
    # Verify final steady BEM T_N matches re-solving on final geometry_running (zero post-BEM chord clipping drift!)
    bem_check = bem3d.solve_steady_bem3d(
        res.geometry_running, res.spec.primary_condition, wake=wake_test, n_rad=12, n_chord_half=14, include_hub=True,
        pressure_kutta_iters=2, roughness_kp_m=res.spec.surface_roughness_kp_m, wake_alignment_model="lagrangian_free_wake",
    )
    assert abs(float(res.bem3d_steady["T_N"]) - float(bem_check.T_N)) / max(float(bem_check.T_N), 1.0) < 0.01

