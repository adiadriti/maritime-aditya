"""Verification tests for BD-15:
1. Fillet-resolved transient 3D Tet10 FEM (`build_fillet_flared_geometry`, `solve_fillet_resolved_transient_fem`):
   root fillet radius r1 sensitivity on Kt_fillet & peak transient stress, wet modal DAF > 1.3 near resonance,
   and DNV-CG-0039 10^8-cycle seawater corrosion-fatigue safety factor consistency.
2. Coupled axisymmetric ring-vortex ducted propellers (`nozzle_section_coordinates`, `adapt_blade_to_kaplan_duct`,
   `solve_ducted_propeller_system`): MARIN 19A heavy-tow nozzle thrust > 0.20 * T_total & efficiency gain over open
   propeller at V_S = 4 m/s, T = 350 kN, vs decelerating 33_decel (u_a_nozzle_mean < 0, positive cavitation sigma gain).
3. Appended Energy-Saving Devices (`evaluate_energy_saving_devices`): PBCF hub-vortex drag elimination & torque recovery
   (power_saving_pct > 0.8%) and PSS counter-swirl injection into WakeField3D improving propulsive efficiency.
4. Watertight OpenCascade STEP CAD & PyVista PolyData (`export_nozzle_and_esd_step`, `build_nozzle_and_esd_polydata`):
   `cad.read_and_validate_step(...) == True` in metre units and non-empty watertight viewport PolyData meshes.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest

from hullres.blade import cad, lifting_line, nozzle_esd, sections, wake_scaling
from hullres.blade.spec import BladeDesignSpec, ESDSpec, NozzleSpec, OperatingCondition


def _build_test_geometry(
    *,
    Z: int = 4,
    D_m: float = 3.60,
    rpm: float = 135.0,
    ship_speed_ms: float = 7.5,
    thrust_req_N: float = 240_000.0,
    wake_fraction_eff: float = 0.24,
):
    cond = OperatingCondition(
        name="design",
        ship_speed_ms=ship_speed_ms,
        thrust_req_N=thrust_req_N,
        shaft_rpm=rpm,
        wake_fraction_eff=wake_fraction_eff,
        thrust_deduction=0.18,
        shaft_immersion_m=4.5,
    )
    spec = BladeDesignSpec(Z=Z, D_m=D_m, hub_ratio=0.18, material="Cu3_NAB", conditions=[cond])
    wake = wake_scaling.WakeField3D.single_screw_parametric(
        w_mean=wake_fraction_eff, hub_ratio=spec.hub_ratio, n_radial=15, hand=spec.hand,
    )
    ll_sol = lifting_line.solve_lifting_line(
        Z=Z, D_m=D_m, rpm=rpm, hub_ratio=spec.hub_ratio, cond=cond, wake=wake,
    )
    geom, _ = sections.synthesize_blade_geometry(spec, ll_sol, wake, Z=Z, D_m=D_m, rpm=rpm)
    return geom, cond, wake


def test_fillet_resolved_transient_fem_notch_kt_modal_daf_and_dnv_fatigue():
    geom, cond, _ = _build_test_geometry(Z=5, D_m=3.80, rpm=130.0, ship_speed_ms=8.0, thrust_req_N=260_000.0)

    # Verify compound root-fillet collar geometry refinement
    flared = nozzle_esd.build_fillet_flared_geometry(geom)
    assert len(flared.stations) >= len(geom.stations) + 2
    assert flared.stations[0].t_max_m > geom.stations[0].t_max_m

    # Compare generous DNV compound fillet vs tight small r1 fillet
    g_generous = copy.deepcopy(geom)
    t0 = g_generous.stations[0].t_max_m
    g_generous.root_fillet_r1_m = 1.15 * t0
    g_generous.root_fillet_r2_m = 3.45 * t0

    g_tight = copy.deepcopy(geom)
    g_tight.root_fillet_r1_m = 0.22 * t0
    g_tight.root_fillet_r2_m = 0.66 * t0

    res_gen = nozzle_esd.solve_fillet_resolved_transient_fem(g_generous, cond, material="Cu3_NAB")
    res_tight = nozzle_esd.solve_fillet_resolved_transient_fem(g_tight, cond, material="Cu3_NAB")

    assert 1.12 <= res_gen["Kt_fillet"] < res_tight["Kt_fillet"] <= 1.55
    assert len(res_gen["sigma_fillet_vm_MPa"]) == 36
    assert res_tight["sigma_peak_transient_MPa"] > res_gen["sigma_peak_transient_MPa"]
    assert res_gen["transient_fatigue_sf"] > res_tight["transient_fatigue_sf"] > 0.0
    assert isinstance(res_gen["dnv_transient_compliant"], bool)
    assert res_gen["sigma_mean_MPa"] > 0.0 and res_gen["sigma_alt_MPa"] > 0.0

    # Near-resonant wet modal frequency (tuned near 1xBPF = Z * n_rps) must amplify max_daf > 1.3 and alternating stress
    f_bpf = float(geom.Z) * (float(cond.shaft_rpm) / 60.0)
    res_resonant = nozzle_esd.solve_fillet_resolved_transient_fem(
        g_generous,
        cond,
        modal_info={"f_wet_hz": [1.04 * f_bpf]},
        material="Cu3_NAB",
    )
    assert res_resonant["max_daf"] > 1.3
    assert res_resonant["sigma_alt_MPa"] > res_gen["sigma_alt_MPa"]
    assert res_resonant["transient_fatigue_sf"] < res_gen["transient_fatigue_sf"]


def test_ducted_propeller_19a_heavy_tug_vs_33_decelerating_cavitation_duct():
    # Validate all three standard MARIN nozzle coordinate profiles
    for prof in ("19A", "37", "33_decel"):
        x_nd, y_in, y_out = nozzle_esd.nozzle_section_coordinates(prof, n_pts=65)
        assert len(x_nd) == 65
        assert abs(float(x_nd[0])) < 1e-12 and abs(float(x_nd[-1]) - 1.0) < 1e-12
        i_mid = int(np.argmin(np.abs(x_nd - 0.50)))
        assert abs(float(y_in[i_mid])) < 1e-6
        assert np.all(y_out[1:-1] > y_in[1:-1])

    # Heavily loaded tug condition: V_S = 4.0 m/s, T = 350 kN
    geom_tug, cond_tug, wake_tug = _build_test_geometry(
        Z=4, D_m=3.30, rpm=155.0, ship_speed_ms=4.0, thrust_req_N=350_000.0, wake_fraction_eff=0.18,
    )
    # Use thrust-matched free-RPM solve at exact T = 350 kN on heavy tug condition
    cond_tow = copy.deepcopy(cond_tug)
    cond_tow.shaft_rpm = None
    noz_19a = NozzleSpec(enabled=True, profile="19A", length_over_D=0.50, tip_gap_over_D=0.008)

    kaplan_geom = nozzle_esd.adapt_blade_to_kaplan_duct(geom_tug, noz_19a)
    assert kaplan_geom.stations[-1].chord_m > 1.35 * geom_tug.stations[-1].chord_m

    sol_19a = nozzle_esd.solve_ducted_propeller_system(geom_tug, cond_tow, noz_19a, wake=wake_tug)
    assert sol_19a["converged"]
    assert abs(sol_19a["kutta_te_gamma"]) < 1e-12
    assert abs(sol_19a["T_total_N"] - 350_000.0) / 350_000.0 < 0.02
    assert sol_19a["T_nozzle_N"] > 0.20 * sol_19a["T_total_N"]
    assert 0.45 < sol_19a["thrust_ratio_tau"] < 0.80
    assert sol_19a["u_a_nozzle_mean"] > 0.0
    assert sol_19a["eta_0_ducted"] > sol_19a["eta_0_open_ref"]
    assert sol_19a["bollard_merit_ducted"] > sol_19a["bollard_merit_open"]

    # Decelerating 33_decel pumpjet duct must slow axial velocity at rotor (u_a_nozzle_mean < 0) & raise cavitation sigma
    geom_fast, cond_fast, wake_fast = _build_test_geometry(
        Z=5, D_m=3.60, rpm=165.0, ship_speed_ms=10.5, thrust_req_N=220_000.0, wake_fraction_eff=0.14,
    )
    noz_33 = NozzleSpec(enabled=True, profile="33_decel", length_over_D=0.55, tip_gap_over_D=0.006)
    sol_33 = nozzle_esd.solve_ducted_propeller_system(geom_fast, cond_fast, noz_33, wake=wake_fast)
    assert sol_33["u_a_nozzle_mean"] < 0.0
    assert sol_33["T_nozzle_N"] < 0.0
    assert sol_33["thrust_ratio_tau"] > 1.0
    assert sol_33["cavitation_sigma_gain"] > 0.0
    assert sol_33["delta_p_throat_Pa"] > 0.0


def test_energy_saving_devices_pbcf_and_pre_swirl_stator():
    geom, cond, wake = _build_test_geometry(
        Z=5, D_m=4.20, rpm=118.0, ship_speed_ms=8.2, thrust_req_N=280_000.0, wake_fraction_eff=0.26,
    )

    # 1. PBCF alone: eliminates Rankine/Batchelor hub-vortex suction drag & recovers fin torque
    esd_pbcf = ESDSpec(pbcf_enabled=True, pbcf_fin_radius_over_R=0.31, pss_enabled=False)
    _, rep_pbcf = nozzle_esd.evaluate_energy_saving_devices(geom, cond, esd_pbcf, wake)
    assert rep_pbcf["Delta_KT_pbcf"] > 0.0
    assert rep_pbcf["Delta_KQ_pbcf"] < 0.0
    assert rep_pbcf["power_saving_pct"] > 0.8
    assert rep_pbcf["eta_0_with_esd"] > rep_pbcf["eta_0_baseline"]

    # 2. Upstream Pre-Swirl Stator (PSS) alone: injects counter-swirl (Delta_w_t < 0) into WakeField3D
    esd_pss = ESDSpec(pbcf_enabled=False, pss_enabled=True, pss_n_blades=4, pss_axial_offset_over_D=0.32, pss_swirl_gain=1.0)
    wake_pss, rep_pss = nozzle_esd.evaluate_energy_saving_devices(geom, cond, esd_pss, wake)
    mean_wt_before = float(np.mean(wake.w_t))
    mean_wt_after = float(np.mean(wake_pss.w_t))
    assert mean_wt_after < mean_wt_before - 0.015
    assert rep_pss["power_saving_pct"] > 1.2
    assert rep_pss["eta_D_with_esd"] > rep_pss["eta_D_baseline"]

    # Verify downstream lifting-line solver directly sees lower shaft power in the PSS-conditioned wake
    ll_open = lifting_line.solve_lifting_line(Z=geom.Z, D_m=geom.D_m, rpm=cond.shaft_rpm, hub_ratio=geom.hub_ratio, cond=cond, wake=wake)
    ll_with_pss = lifting_line.solve_lifting_line(Z=geom.Z, D_m=geom.D_m, rpm=cond.shaft_rpm, hub_ratio=geom.hub_ratio, cond=cond, wake=wake_pss)
    assert ll_with_pss.P_D_W < ll_open.P_D_W

    # 3. Combined PBCF + PSS
    esd_both = ESDSpec(pbcf_enabled=True, pss_enabled=True, pss_n_blades=4)
    _, rep_both = nozzle_esd.evaluate_energy_saving_devices(geom, cond, esd_both, wake)
    assert rep_both["power_saving_pct"] > rep_pbcf["power_saving_pct"]
    assert rep_both["power_saving_pct"] > rep_pss["power_saving_pct"]


def test_export_nozzle_and_esd_step_and_polydata_watertight(tmp_path: Path):
    geom, _, _ = _build_test_geometry(Z=4, D_m=3.40, rpm=140.0, ship_speed_ms=6.5, thrust_req_N=210_000.0)
    noz_spec = NozzleSpec(enabled=True, profile="37", length_over_D=0.50, tip_gap_over_D=0.008)
    esd_spec = ESDSpec(pbcf_enabled=True, pbcf_fin_radius_over_R=0.31, pss_enabled=True, pss_n_blades=4, pss_axial_offset_over_D=0.32)

    meshes = nozzle_esd.build_nozzle_and_esd_polydata(
        geom, noz_spec, esd_spec, offset_cfd_to_model=np.array([1.5, 0.0, -0.2]), view_scale=2.0,
    )
    for key in ("nozzle", "pbcf", "pss"):
        poly = meshes[key]
        assert poly.n_points > 50 and poly.n_cells > 50, f"Empty PolyData for {key}"
        assert poly.n_open_edges == 0, f"Non-watertight PolyData for {key}: {poly.n_open_edges} open edges"

    step_files = nozzle_esd.export_nozzle_and_esd_step(geom, noz_spec, esd_spec, tmp_path)
    assert "kort_nozzle_step" in step_files and "esd_appendages_step" in step_files
    p_noz = Path(step_files["kort_nozzle_step"])
    p_esd = Path(step_files["esd_appendages_step"])
    assert p_noz.name == "propeller_kort_nozzle.step" and p_noz.is_file()
    assert p_esd.name == "propeller_esd_appendages.step" and p_esd.is_file()

    _, valid_noz = cad.read_and_validate_step(p_noz)
    _, valid_esd = cad.read_and_validate_step(p_esd)
    assert valid_noz is True
    assert valid_esd is True

    # Confirm STEP files were written with SI metre units (not millimetres)
    step_text = p_noz.read_text(encoding="utf-8", errors="ignore")
    assert "SI_UNIT($,.METRE.)" in step_text and "MILLI" not in step_text
