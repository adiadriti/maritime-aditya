"""Unit & integration tests for BD-12: Controllable-Pitch Propeller (CPP) Prime-Mover Load Diagram,
Constrained Multi-Point Combinator vs Constant-RPM PTO, Simultaneous Weighted Multi-Mode Blade Optimization,
3D ``cKDTree`` Inter-Blade Passing Collision & ISO/DNV Palm Bolts, and SOLAS Hub Hydraulic Servo Sizing.
"""

from __future__ import annotations

import math

import numpy as np

from hullres.blade import fspline
from hullres.blade.cpp_combinator import (
    EngineLoadDiagram,
    check_3d_cpp_collision_and_palm_envelope,
    default_cpp_operating_modes,
    optimize_cpp_combinator_curve,
    optimize_cpp_multimode_blade,
    size_cpp_hydraulic_servo,
)
from hullres.blade.spec import (
    BladeDesignSpec,
    CPPCombinatorSpec,
    EngineEnvelope,
    OperatingCondition,
    PropulsorKind,
    SpindleAxisSpec,
)
from hullres.blade.wake_scaling import WakeField3D


def _make_cpp_fixture(
    *,
    Z: int = 4,
    D_m: float = 4.00,
    hub_ratio: float = 0.28,
    ae_a0: float = 0.58,
    pd_07: float = 1.04,
    dpd_root: float = -0.05,
    dpd_tip: float = -0.14,
    rpm: float = 125.0,
) -> tuple[BladeDesignSpec, WakeField3D, object]:
    cond = OperatingCondition(
        name="Transit 100%",
        weight=1.0,
        ship_speed_ms=8.2,
        thrust_req_N=260_000.0,
        shaft_rpm=rpm,
        wake_fraction_eff=0.22,
        thrust_deduction=0.17,
        shaft_immersion_m=4.6,
    )
    spec = BladeDesignSpec(
        kind=PropulsorKind.CPP.value,
        Z=Z,
        D_m=D_m,
        hub_ratio=hub_ratio,
        material="Cu3_NAB",
        class_society="DNV+ABS",
        spindle=SpindleAxisSpec(x_spindle_m=0.0, tilt_deg=0.0, palm_diameter_over_D=0.165),
        engine=EngineEnvelope(
            mode="free_rpm",
            P_mcr_W=3_800_000.0,
            rpm_mcr=130.0,
            sea_margin=0.15,
            engine_margin=0.10,
            shaft_efficiency=0.99,
        ),
        cpp_config=CPPCombinatorSpec(
            optimize_combinator=True,
            simultaneous_multimode=True,
            pitch_min_deg=-26.0,
            pitch_max_deg=20.0,
            reversal_time_s=15.0,
            max_servo_pressure_bar=140.0,
            bearing_friction_coeff=0.08,
            bolt_count=8,
            bolt_yield_MPa=900.0,
        ),
        conditions=[cond],
    )
    wake = WakeField3D.single_screw_parametric(
        w_mean=cond.wake_fraction_eff, hub_ratio=hub_ratio, n_radial=15, hand=spec.hand,
    )
    params = fspline.FSplineBladeParameters(
        Z=Z,
        D_m=D_m,
        hub_ratio=hub_ratio,
        rpm=rpm,
        pd_07=pd_07,
        dpd_root=dpd_root,
        dpd_tip=dpd_tip,
        ae_a0=ae_a0,
        r_cmax=0.66,
        c_root_ratio=0.58,
        skew_tip_deg=24.0,
        skew_belly_ratio=-0.18,
        rake_deg=0.0,
        tip_rake_over_D=0.0,
        camber_scale=1.0,
    )
    geom = fspline.build_fspline_geometry(params, spec, cond, wake=wake)
    return spec, wake, geom


def test_engine_load_diagram_and_combinator_vs_constant_rpm_pto():
    spec, wake, geom = _make_cpp_fixture()
    diag = EngineLoadDiagram(P_mcr_W=3_800_000.0, rpm_mcr=130.0, engine_margin=0.10)

    # 1. Verify MAN / Wärtsilä thermal & surge envelope equations and ISO 3046 SFOC sweet spot
    assert abs(diag.P_max_thermal(0.80) - 3_800_000.0 * (0.80 ** 1.18)) < 1.0
    assert abs(diag.P_max_surge(0.55) - 3_800_000.0 * max(0.30, 1.55 * (0.55 ** 2.2))) < 1.0
    assert abs(diag.sfoc_g_kwh(0.88, 0.80) - 168.0) < 1e-9
    assert diag.sfoc_g_kwh(0.55, 0.25) > 175.0
    assert diag.sfoc_g_kwh(1.00, 1.00) > 168.0
    # Off-combinator high RPM at low load has higher friction SFOC than combinator speed
    assert diag.sfoc_g_kwh(1.00, 0.30) > diag.sfoc_g_kwh(0.64, 0.30)

    # 2. Verify 4-mode mission profile construction & constrained combinator optimization
    modes = default_cpp_operating_modes(spec.primary_condition)
    assert len(modes) == 4
    assert abs(sum(m.weight for m in modes) - 1.0) < 1e-9

    res = optimize_cpp_combinator_curve(geom, modes, spec.engine, spec.cpp_config, wake=wake)
    assert res["all_modes_within_envelope"] is True
    assert res["all_sweep_within_envelope"] is True
    assert len(res["combinator_sweep"]) == 8

    # Every mode & sweep point must satisfy P_B <= (1 - engine_margin) * P_max_envelope(rpm) and match thrust
    for m_var in res["modes_variable_rpm"]:
        assert m_var["P_B_kW"] <= m_var["P_max_allowed_kW"] * 1.001
        assert abs(m_var["thrust_achieved_N"] - m_var["thrust_req_N"]) / m_var["thrust_req_N"] < 2e-3

    for sw in res["combinator_sweep"]:
        assert sw["P_B_kW"] <= sw["P_max_allowed_kW"] * 1.001

    # Part-load Eco-Cruise (75% speed) and Harbor (30% speed) must save significant fuel (kg/h) vs constant-RPM PTO!
    eco_pto = res["modes_constant_rpm_pto"][1]
    harbor_pto = res["modes_constant_rpm_pto"][3]
    assert eco_pto["fuel_saving_var_vs_pto_kg_h"] > 3.0
    assert harbor_pto["fuel_saving_var_vs_pto_kg_h"] > 5.0
    assert res["weighted_fuel_saving_kg_h"] > 2.0
    assert res["weighted_power_saving_kW"] > 10.0

    # Bollard J=0 and Zero-Thrust Feather special points
    assert res["bollard_point"]["J"] == 0.0
    assert res["bollard_point"]["thrust_achieved_N"] > 150_000.0
    assert abs(res["zero_thrust_feather"]["thrust_achieved_N"]) < 1_000.0
    assert res["zero_thrust_feather"]["delta_phi_deg"] < -10.0


def test_simultaneous_multimode_cpp_blade_optimization():
    # Single-point baseline with non-optimal radial pitch unloading & pitch setting across 4-mode mission
    spec, wake, geom_single = _make_cpp_fixture(pd_07=0.86, dpd_root=0.10, dpd_tip=-0.22, rpm=126.0)

    geom_opt, rep = optimize_cpp_multimode_blade(geom_single, spec, wake)

    assert geom_opt.kind == PropulsorKind.CPP.value
    assert rep["scantlings_passed"] is True
    assert rep["collision_envelope"]["collision_free_in_range"] is True

    # Simultaneous multi-mode optimization must reduce weighted mission fuel & power relative to single-point baseline
    assert rep["optimized_weighted_fuel_kg_h"] < rep["baseline_weighted_fuel_kg_h"]
    assert rep["mission_fuel_saving_kg_h"] > 0.0
    assert rep["optimized_weighted_power_kW"] < rep["baseline_weighted_power_kW"]

    # Every weighted operating mode on the optimized blade must match required thrust cleanly
    opt_modes = rep["optimized_combinator"]["modes_variable_rpm"]
    assert len(opt_modes) == 4
    for m in opt_modes:
        rel_t_err = abs(m["thrust_achieved_N"] - m["thrust_req_N"]) / m["thrust_req_N"]
        assert rel_t_err < 2e-3
        assert m["within_engine_envelope"] is True


def test_3d_cpp_collision_kdtree_and_dnv_iso_palm_bolt_envelope():
    # 1. Normal 4-blade CPP (Z=4, hub_ratio=0.28, AE/A0=0.58) passes cleanly through zero-pitch
    spec_ok, wake_ok, geom_ok = _make_cpp_fixture(Z=4, hub_ratio=0.28, ae_a0=0.58)
    col_ok = check_3d_cpp_collision_and_palm_envelope(
        geom_ok, spec_ok.cpp_config, M_root_Nm=85_000.0, F_cent_N=110_000.0,
    )

    assert col_ok["collision_free_in_range"] is True
    assert col_ok["zero_pitch_passthrough_clear"] is True
    # Inter-blade 3D gap must physically decrease near zero-pitch pass-through (-phi_07_deg) vs design ahead (0 deg)
    assert col_ok["gap_at_zero_pitch_passthrough_mm"] < col_ok["gap_at_design_pitch_mm"]
    assert col_ok["min_gap_over_sweep_mm"] > 25.0

    # Verify spherical hub palm & ISO 898-1 / DNV metric bolt sizing
    palm = col_ok["palm_envelope"]
    bolts = col_ok["palm_bolts"]
    assert palm["palm_sphere_clearance_ok"] is True
    assert abs(bolts["D_bcd_m"] - 0.78 * palm["D_palm_m"]) < 1e-6
    assert bolts["bolt_size"].startswith("M")
    assert 24.0 <= bolts["bolt_nominal_diameter_mm"] <= 90.0
    assert bolts["SF_bolt"] >= 2.2  # Exceeds both 1.5 test requirement and 2.2 DNV design rule
    assert bolts["SF_crash_astern_dowel"] > 1.5

    # 2. Synthetic ultra-wide chord propeller (AE/A0 = 1.32 > 1.25) must collide near zero-pitch pass-through!
    spec_wide, _, geom_wide = _make_cpp_fixture(Z=4, hub_ratio=0.28, ae_a0=1.32)
    # Bypass scantling chord-cascade cap by building direct wide stations via fspline_chord_outline
    xr = np.array([s.r_over_R for s in geom_wide.stations], dtype=float)
    c_wide = fspline.fspline_chord_outline(xr, hub_ratio=0.28, Z=4, ae_a0=1.32) * geom_wide.D_m
    for i, st in enumerate(geom_wide.stations):
        scale = float(c_wide[i]) / st.chord_m
        st.chord_m = float(c_wide[i])
        st.s_upper = st.s_upper * scale
        st.s_lower = st.s_lower * scale
    assert geom_wide.expanded_area_ratio > 1.25

    col_wide = check_3d_cpp_collision_and_palm_envelope(geom_wide, spec_wide.cpp_config)
    assert col_wide["collision_free_in_range"] is False
    assert col_wide["zero_pitch_passthrough_clear"] is False
    assert col_wide["gap_at_zero_pitch_passthrough_mm"] < col_wide["collision_clearance_threshold_mm"]


def test_cpp_hydraulic_servo_torques_cylinder_pressure_and_solas_hpu():
    spec, _, geom = _make_cpp_fixture(Z=4, D_m=4.00, hub_ratio=0.28, ae_a0=0.58)
    cond = spec.primary_condition

    servo = size_cpp_hydraulic_servo(geom, cond, spec.cpp_config, rho_blade_kg_m3=7600.0)

    assert len(servo["angles_deg"]) == 15
    q_hyd = np.asarray(servo["Q_s_hydro_Nm"], dtype=float)
    q_cnt = np.asarray(servo["Q_s_cent_Nm"], dtype=float)
    q_frc = np.asarray(servo["Q_s_fric_Nm"], dtype=float)

    # Non-trivial physical hydrodynamic, centrifugal, and bearing-friction spindle torques
    assert np.max(np.abs(q_hyd)) > 100.0
    assert np.max(np.abs(q_cnt)) > 100.0
    assert np.all(q_frc > 0.0)

    # At positive ahead pitch, centrifugal twisting moment flattens blade toward zero pitch (negative Q_s_cent)
    idx_hi = -1  # +20 deg pitch offset
    assert q_cnt[idx_hi] < 0.0

    # Yoke radius, cylinder bore (< D_hub and <= 0.76 * D_hub), oil pressure (30..220 bar), and SOLAS 15s HPU
    assert math.isclose(servo["r_yoke_m"], 0.30 * servo["r_hub_m"], rel_tol=1e-9)
    assert 0.0 < servo["D_piston_m"] < servo["D_hub_m"]
    assert servo["D_piston_m"] <= servo["D_piston_max_m"] + 1e-9
    assert servo["piston_fits_in_hub"] is True

    assert 30.0 <= servo["peak_pressure_bar"] <= 220.0
    assert 20.0 <= servo["working_pressure_bar"] <= 220.0
    assert servo["swept_volume_L"] > 0.5
    assert servo["reversal_time_s"] == 15.0
    assert servo["pump_flow_rate_L_min"] > 1.0
    assert servo["hpu_motor_power_kW"] > 0.2
    assert isinstance(servo["fail_safe_drift_direction"], str) and len(servo["fail_safe_drift_direction"]) > 0
