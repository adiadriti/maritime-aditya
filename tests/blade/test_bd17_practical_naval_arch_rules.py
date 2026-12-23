"""BD-17: Practical Naval-Architecture Design Rules Verification Suite.

Verifies:
1. Wake-harmonic odd-blade selection (Z = 5 on merchant single-screw, odd Z in {3, 5} on twin V-strut wakes,
   odd Z in {5, 7} on DNV SILENT-R, vs. Z = 4 on standard spherical-hub CPPs & automatic hub expansion on 5-blade CPPs).
2. Burrill / Keller cavitation chord sizing & hard Cavitation Erosion Risk Index (ERI) certification gate
   (blocks false green certification when severe cavitation erosion is unavoidable).
3. Stern hull-beam envelope & keel baseline grounding clearance enforcement for single- and twin-screw arrangements.
4. Vessel-regime (C_Th, V_S, Fn, w_eff) suitability guards for accelerating Kort Nozzles (19A/37) and Pre-Swirl Stators (PSS).
"""

from __future__ import annotations

from pathlib import Path

from hullres.blade import design_propeller, lifting_line, nozzle_esd, spec, wake_scaling


def test_bd17_1_wake_harmonic_odd_blade_selection_vs_cpp_palm_and_silent_r():
    """Verify automatic Z-selection chooses odd blade counts in symmetric wakes and Z=4 only for tight-hub CPPs."""
    # 1. Single-screw commercial cargo ship -> MUST select odd Z = 5 (never Z = 4!)
    cond_cargo = spec.OperatingCondition(
        ship_speed_ms=7.8,
        thrust_req_N=260_000.0,
        shaft_rpm=112.0,
        wake_fraction_eff=0.27,
        thrust_deduction=0.19,
        shaft_immersion_m=5.2,
    )
    sp_cargo = spec.BladeDesignSpec(
        kind="fpp",
        Z=None,
        Z_candidates=[3, 4, 5, 6, 7],
        D_m=5.40,
        hub_ratio=0.18,
        conditions=[cond_cargo],
    )
    wake_cargo = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.27, hub_ratio=0.18)
    exp_cargo = lifting_line.explore_candidates(sp_cargo, wake_cargo)
    rec_cargo = exp_cargo["recommended"]
    assert rec_cargo is not None
    assert rec_cargo["Z"] == 5
    assert rec_cargo["Z"] % 2 == 1
    assert "Odd Z=5" in rec_cargo["selection_rationale"]

    # 2. Lightly loaded twin-screw V-strut craft -> MUST select odd Z in (3, 5), never Z = 4!
    cond_fast = spec.OperatingCondition(
        ship_speed_ms=10.5,
        thrust_req_N=24_000.0,
        shaft_rpm=420.0,
        wake_fraction_eff=0.10,
        thrust_deduction=0.08,
        shaft_immersion_m=1.8,
    )
    sp_fast = spec.BladeDesignSpec(
        kind="fpp",
        Z=None,
        Z_candidates=[3, 4, 5, 6, 7],
        D_m=1.35,
        n_propellers=2,
        hub_ratio=0.17,
        conditions=[cond_fast],
    )
    wake_fast = wake_scaling.WakeField3D.twin_screw_parametric(w_mean=0.10, hub_ratio=0.17)
    exp_fast = lifting_line.explore_candidates(sp_fast, wake_fast)
    assert exp_fast["recommended"]["Z"] in (3, 5)

    # 3. Acoustic research / stealth vessel (DNV_SILENT_R) -> MUST select odd Z in (5, 7)
    sp_silent = spec.BladeDesignSpec(
        kind="fpp",
        Z=None,
        Z_candidates=[3, 4, 5, 6, 7],
        D_m=4.60,
        hub_ratio=0.19,
        urn_notation="DNV_SILENT_R",
        conditions=[cond_cargo],
    )
    exp_silent = lifting_line.explore_candidates(sp_silent, wake_cargo)
    assert exp_silent["recommended"]["Z"] in (5, 7)

    # 4. Standard Controllable-Pitch Propeller (CPP, hub_ratio=0.27) -> selects Z = 4 for bolted palm clearance,
    #    and rejected Z >= 6 due to spherical hub overhang
    sp_cpp = spec.BladeDesignSpec(
        kind="cpp",
        Z=None,
        Z_candidates=[3, 4, 5, 6, 7],
        D_m=3.80,
        hub_ratio=0.27,
        urn_notation="DNV_SILENT_E",
        conditions=[
            spec.OperatingCondition(
                ship_speed_ms=7.5, thrust_req_N=165_000.0, shaft_rpm=145.0, wake_fraction_eff=0.22, shaft_immersion_m=4.4,
            )
        ],
    )
    exp_cpp = lifting_line.explore_candidates(sp_cpp, wake_cargo)
    assert exp_cpp["recommended"]["Z"] == 4
    z6_cpp = [c for c in exp_cpp["candidates"] if c["Z"] >= 6]
    assert all(not c["feasible"] for c in z6_cpp)


def test_bd17_2_burrill_cavitation_sizing_and_hard_eri_certification_gate(tmp_path: Path):
    """Verify severe cavitation erosion overload blocks green certification instead of falsely passing."""
    # Deliberately severe cavitation overload: 95 kN thrust at 640 RPM (45 m/s tip speed) & shallow 1.25 m immersion on Z = 3
    overloaded_spec = {
        "kind": "fpp",
        "Z": 3,
        "D_m": 1.35,
        "hub_ratio": 0.19,
        "enable_nonlinear_cavity_urn": True,
        "conditions": [
            {
                "name": "cavitation_overload",
                "ship_speed_ms": 13.5,
                "thrust_req_N": 95_000.0,
                "shaft_rpm": 640.0,
                "wake_fraction_eff": 0.24,
                "thrust_deduction": 0.12,
                "shaft_immersion_m": 1.25,
            }
        ],
    }
    res_bad = design_propeller(overloaded_spec, out_dir=tmp_path / "bad_cav", export_cad=False, write_dossier=False, max_coupled_iters=2)
    eri_bad = float(res_bad.cavitation_urn["erosion"]["erosion_risk_index"])
    assert eri_bad >= 0.95
    assert res_bad.converged is False
    assert any("Erosion Risk Index" in w or "HIGH_EROSION_DANGER" in w for w in res_bad.warnings)


def test_bd17_3_stern_beam_and_keel_grounding_clearance_guards(tmp_path: Path):
    """Verify twin-screw shafts are clamped inside the hull buttock envelope and blades stay above keel baseline."""
    spec_env = {
        "kind": "fpp",
        "Z": None,
        "D_m": 1.80,
        "n_propellers": 2,
        "twin_hand": "outward",
        "hull_LWL_m": 75.0,
        "hull_BWL_m": 11.0,
        "hull_T_m": 2.90,
        # Intentionally pass excessive lateral offset y = 4.6 m (> 0.36 * BWL) and overly deep shaft z = -2.15 m
        # (which puts bottom blade tip at -2.15 - 0.90 = -3.05 m, 0.15 m BELOW keel baseline -2.90 m!)
        "disk_center_cfd_m": [34.0, 4.60, -2.15],
        "conditions": [
            {
                "name": "cruise",
                "ship_speed_ms": 8.2,
                "thrust_req_N": 65_000.0,
                "shaft_rpm": 215.0,
                "wake_fraction_eff": 0.12,
                "thrust_deduction": 0.10,
                "shaft_immersion_m": 2.15,
            }
        ],
    }
    res_env = design_propeller(spec_env, out_dir=tmp_path / "env_ok", export_cad=False, write_dossier=False, max_coupled_iters=2)
    dc = res_env.geometry_running.disk_center_cfd_m
    R = res_env.geometry_running.R_m
    assert res_env.geometry_running.Z % 2 == 1  # Odd blade count selected automatically!
    assert abs(dc[1]) <= 0.24 * 11.0 + 1e-6     # Clamped from 4.60 m to <= 2.64 m inner-buttock envelope
    assert dc[2] - R >= -2.90 + 0.05 * 2.90 - 1e-6  # Strictly above keel baseline with grounding margin!
    assert any("inner-buttock envelope" in w for w in res_env.warnings)


def test_bd17_4_kort_nozzle_and_pss_vessel_regime_guards(tmp_path: Path):
    """Verify accelerating Kort Nozzle 19A & twin PSS pass on heavy slow tugs but flag high-speed low-CTh misuse."""
    # 1. Heavy bollard/towing tug (V_S = 4.0 m/s = 7.8 kn, T = 290 kN on D = 2.8 m -> C_Th = 4.5) -> SUITABLE!
    cond_tug = spec.OperatingCondition(ship_speed_ms=4.0, thrust_req_N=290_000.0, shaft_rpm=180.0, wake_fraction_eff=0.22)
    reg_tug = nozzle_esd.assess_propulsor_regime_suitability(
        2.80,
        cond_tug,
        spec.NozzleSpec(enabled=True, profile="19A"),
        spec.ESDSpec(pbcf_enabled=True, pss_enabled=False),
        n_propellers=1,
        hull_LWL_m=32.0,
    )
    assert reg_tug["suitable"] is True
    assert reg_tug["C_Th"] > 2.0

    # 2. Fast slender twin-screw vessel (V_S = 10.0 m/s = 19.4 kn, Fn = 0.37, C_Th = 0.36) with Nozzle 19A + PSS -> MISMATCHED!
    mismatch_spec = {
        "kind": "fpp",
        "Z": 5,
        "D_m": 1.80,
        "n_propellers": 2,
        "hull_LWL_m": 74.0,
        "nozzle": {"enabled": True, "profile": "19A"},
        "esd": {"pbcf_enabled": True, "pss_enabled": True},
        "conditions": [
            {
                "name": "fast_cruise",
                "ship_speed_ms": 10.0,
                "thrust_req_N": 42_000.0,
                "shaft_rpm": 310.0,
                "wake_fraction_eff": 0.09,
                "thrust_deduction": 0.08,
                "shaft_immersion_m": 2.20,
            }
        ],
    }
    res_mis = design_propeller(mismatch_spec, out_dir=tmp_path / "mis", export_cad=False, write_dossier=False, max_coupled_iters=2)
    reg_mis = res_mis.nozzle_esd["regime_assessment"]
    assert reg_mis["nozzle_suitable"] is False
    assert reg_mis["pss_suitable"] is False
    assert reg_mis["suitable"] is False
    assert res_mis.converged is False
    assert len(reg_mis["warnings"]) >= 2
