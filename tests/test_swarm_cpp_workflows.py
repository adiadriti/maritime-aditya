"""Swarm Phase 2 Verification Suite: Naval & Commercial Controllable-Pitch Propeller (CPP) Workflows.

Verifies:
1. CPP mission profile presets (``naval_combatant``, ``commercial_multi``, ``offshore_tug``) and governor control modes
   (``combinator`` vs ``pto_constant_rpm``) with full backward compatibility.
2. Studio 3 interactive curve families:
   (a) Dense 25-point Combinator vs. Constant-RPM PTO ship-speed sweep + weighted mode points,
   (b) Dense 29-point MAN/Wärtsilä Prime-Mover Load Diagram (thermal, surge, allowed ceiling, cubic propeller law),
   (c) Dense ``[-30° .. +25°]`` Pitch-Travel Sweep (hydrodynamic, centrifugal, friction, total spindle torques +
       exact 3D ``cKDTree`` inter-blade passing ``min_gap_mm``) and mechanical/HPU/ISO 898-1 palm-bolt sizing dict.
3. End-to-end DTMB 5415 full-scale Twin ``Z = 5, D = 6.15 m`` Naval Surface Combatant CPP synthesis at ``20.0 kn``
   (``10.2889 m/s``), 5-blade spherical hub & waisted palm-neck zero-pitch reversal clearance, DNV SILENT-E URN,
   Tet10 FEM & scantlings, and clean customer-facing HTML/PDF engineering dossier generation.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from hullres.blade import design_propeller, fspline
from hullres.blade.cpp_combinator import (
    MISSION_PROFILE_PRESETS,
    build_cpp_pitch_travel_and_sizing,
    check_3d_cpp_collision_and_palm_envelope,
    default_cpp_operating_modes,
    optimize_cpp_combinator_curve,
    resolve_cpp_operating_modes,
    shape_cpp_root_palm_clearance,
    size_cpp_hydraulic_servo,
)
from hullres.blade.spec import (
    BladeDesignSpec,
    CPPCombinatorSpec,
    EngineEnvelope,
    OperatingCondition,
    PropulsorKind,
)
from hullres.blade.wake_scaling import WakeField3D

CUSTOMER_BUZZWORD_RX = re.compile(
    r"(?i)(?:60\s*fps|\bfps\b|openusd|\.usda|\.usdc|omniverse|smlib|webgl|three\.js|"
    r"hrbs|\bpbr\b|sqlite|websocket|fastapi|tauri|fidget|numba|pymoo|f-spline|zero-lag|<\s*\d+\s*ms)"
)
CURRENCY_OR_FINANCE_RX = re.compile(r"(?i)(?:[$€£₹]|\b(?:roi|opex|capex|payback|bunker_price)\b)")


def test_cpp_mission_profile_presets_and_spec_normalization():
    """Verify commercial_multi, naval_combatant, and offshore_tug mission presets & spec parsing."""
    assert set(MISSION_PROFILE_PRESETS.keys()) == {"commercial_multi", "naval_combatant", "offshore_tug"}

    # Default backward-compatible CPPCombinatorSpec
    cfg_def = CPPCombinatorSpec()
    assert cfg_def.mission_profile == "commercial_multi"
    assert cfg_def.control_mode == "combinator"

    # Top-level and nested dict parsing + alias normalization
    sp_nav = BladeDesignSpec.from_dict({
        "kind": "cpp",
        "mission_profile": "naval",
        "control_mode": "pto",
    })
    assert sp_nav.cpp_config.mission_profile == "naval_combatant"
    assert sp_nav.cpp_config.control_mode == "pto_constant_rpm"

    cond_base = OperatingCondition(
        name="Rated",
        ship_speed_ms=10.2889,
        thrust_req_N=245_000.0,
        shaft_rpm=118.0,
        wake_fraction_eff=0.09,
        thrust_deduction=0.08,
        shaft_immersion_m=4.60,
    )

    # 1. Naval combatant preset: Flank 100%, Sustained Cruise 80%, ASW Tow 55%, Quiet Patrol / Loiter 35%
    modes_nav = default_cpp_operating_modes(cond_base, mission_profile="naval_combatant")
    assert len(modes_nav) == 4
    names_nav = [m.name for m in modes_nav]
    assert "Flank Sprint 100%" in names_nav
    assert "Sustained Cruise 80%" in names_nav
    assert "ASW Tow / Endurance 55%" in names_nav
    assert "Quiet Patrol / Loiter 35%" in names_nav
    assert math.isclose(sum(m.weight for m in modes_nav), 1.0, abs_tol=1e-9)
    speeds_nav = [m.ship_speed_ms for m in modes_nav]
    assert speeds_nav == sorted(speeds_nav, reverse=True)

    # 2. Offshore tug preset: Heavy Tow 40% has elevated thrust > Free-Running Transit 100%
    modes_tug = default_cpp_operating_modes(cond_base, mission_profile="offshore_tug")
    assert len(modes_tug) == 4
    assert math.isclose(sum(m.weight for m in modes_tug), 1.0, abs_tol=1e-9)
    t_transit = modes_tug[0].thrust_req_N
    t_heavy = [m.thrust_req_N for m in modes_tug if "Heavy Tow" in m.name][0]
    assert t_heavy > 1.15 * t_transit

    # 3. resolve_cpp_operating_modes honors spec.cpp_config.mission_profile when len(conditions) == 1
    sp_single = BladeDesignSpec(
        kind=PropulsorKind.CPP.value,
        cpp_config=CPPCombinatorSpec(mission_profile="naval_combatant"),
        conditions=[cond_base],
    )
    resolved = resolve_cpp_operating_modes(sp_single)
    assert [m.name for m in resolved] == names_nav


def test_cpp_dense_chart_curves_and_pitch_travel_mechanical_sizing():
    """Verify dense (a) combinator vs PTO, (b) load diagram, and (c) [-30..+25 deg] pitch-travel & sizing schemas."""
    cond = OperatingCondition(
        name="Naval Flank",
        ship_speed_ms=13.375,
        thrust_req_N=420_000.0,
        shaft_rpm=138.0,
        wake_fraction_eff=0.08,
        thrust_deduction=0.08,
        shaft_immersion_m=4.80,
    )
    spec = BladeDesignSpec(
        kind=PropulsorKind.CPP.value,
        Z=5,
        D_m=6.15,
        hub_ratio=0.30,
        n_propellers=2,
        material="Cu3_NAB",
        engine=EngineEnvelope(mode="free_rpm", engine_margin=0.10, sea_margin=0.15, shaft_efficiency=0.99),
        cpp_config=CPPCombinatorSpec(
            mission_profile="naval_combatant",
            control_mode="combinator",
            pitch_min_deg=-26.0,
            pitch_max_deg=20.0,
            reversal_time_s=15.0,
            max_servo_pressure_bar=145.0,
            bolt_count=8,
            bolt_yield_MPa=900.0,
        ),
        conditions=[cond],
    )
    wake = WakeField3D.twin_screw_parametric(w_mean=0.08, hub_ratio=0.30, n_radial=15, hand="right")
    params = fspline.FSplineBladeParameters(
        Z=5,
        D_m=6.15,
        hub_ratio=0.30,
        rpm=138.0,
        pd_07=1.18,
        dpd_root=-0.06,
        dpd_tip=-0.12,
        ae_a0=0.66,
        r_cmax=0.68,
        c_root_ratio=0.46,
        skew_tip_deg=22.0,
        skew_belly_ratio=-0.18,
    )
    geom_raw = fspline.build_fspline_geometry(params, spec, cond, wake=wake)
    geom = shape_cpp_root_palm_clearance(geom_raw, spec.cpp_config)

    comb = optimize_cpp_combinator_curve(geom, [cond], spec.engine, spec.cpp_config, wake=wake)
    assert comb["mission_profile"] == "naval_combatant"
    assert comb["all_modes_within_envelope"] is True
    assert len(comb["combinator_sweep"]) == 8  # Backward-compatible 8-point table

    # (a) Dense Combinator vs. Constant-RPM PTO sweep
    sw = comb["combinator_vs_pto_sweep"]
    req_a = (
        "V_kn",
        "rpm_combinator",
        "delta_phi_combinator_deg",
        "P_D_combinator_kW",
        "sfoc_combinator_g_kwh",
        "rpm_pto",
        "delta_phi_pto_deg",
        "P_D_pto_kW",
    )
    for k in req_a:
        arr = np.asarray(sw[k], dtype=float)
        assert len(arr) == 25, f"Expected 25 dense points for {k}"
        assert np.all(np.isfinite(arr)), f"Non-finite entry in {k}"
    assert np.all(np.diff(sw["V_kn"]) > 0.0)
    assert np.allclose(sw["rpm_pto"], sw["rpm_pto"][0])
    assert len(sw["mode_points"]) == 4
    assert comb["weighted_fuel_saving_pct"] > 1.0

    # (b) Prime-mover load diagram
    ld = comb["load_diagram"]
    req_b = ("rpm_grid", "P_max_thermal_kW", "P_max_surge_kW", "P_max_allowed_kW", "P_prop_law_kW")
    for k in req_b:
        arr = np.asarray(ld[k], dtype=float)
        assert len(arr) == 29, f"Expected 29 load-diagram points for {k}"
        assert np.all(np.isfinite(arr))
    rpm_g = np.asarray(ld["rpm_grid"], dtype=float)
    assert np.all(np.diff(rpm_g) > 0.0)
    prop_law = np.asarray(ld["P_prop_law_kW"], dtype=float)
    assert np.all(np.diff(prop_law) > 0.0)
    # Cubic propeller-law check: P(n2)/P(n1) == (n2/n1)^3
    ratio_n = rpm_g[-1] / rpm_g[0]
    assert math.isclose(prop_law[-1] / prop_law[0], ratio_n ** 3, rel_tol=1e-6)

    # (c) Pitch-travel sweep [-30..+25 deg] & mechanical/servo/bolt sizing
    col_rep = check_3d_cpp_collision_and_palm_envelope(geom, spec.cpp_config, M_root_Nm=210_000.0, F_cent_N=240_000.0)
    srv_rep = size_cpp_hydraulic_servo(geom, cond, spec.cpp_config, rho_blade_kg_m3=7580.0)
    assert len(srv_rep["angles_deg"]) == 15  # Preserves BD-12 15-point operational sweep

    bundle = build_cpp_pitch_travel_and_sizing(
        geom,
        cond,
        spec.cpp_config,
        rho_blade_kg_m3=7580.0,
        M_root_Nm=210_000.0,
        F_cent_N=240_000.0,
        collision_report=col_rep,
        servo_report=srv_rep,
    )
    pt = bundle["pitch_travel_sweep"]
    dphi = np.asarray(pt["delta_phi_deg"], dtype=float)
    assert len(dphi) == 23
    assert dphi[0] <= -30.0 + 1e-9 and dphi[-1] >= 25.0 - 1e-9
    assert np.any(np.isclose(dphi, 0.0))

    for k in ("Q_spindle_hydro_Nm", "Q_spindle_cent_Nm", "Q_spindle_fric_Nm", "Q_spindle_total_Nm", "min_gap_mm"):
        arr = np.asarray(pt[k], dtype=float)
        assert len(arr) == len(dphi)
        assert np.all(np.isfinite(arr))

    qh = np.asarray(pt["Q_spindle_hydro_Nm"], dtype=float)
    qc = np.asarray(pt["Q_spindle_cent_Nm"], dtype=float)
    qf = np.asarray(pt["Q_spindle_fric_Nm"], dtype=float)
    qt = np.asarray(pt["Q_spindle_total_Nm"], dtype=float)
    assert np.all(qf > 0.0)
    assert np.allclose(qt, np.abs(qh + qc) + qf, rtol=1e-9, atol=1e-6)
    assert np.min(pt["min_gap_mm"]) > pt["clearance_threshold_mm"]

    ms = bundle["mechanical_sizing"]
    for k in (
        "cylinder_bore_mm",
        "oil_pressure_bar",
        "swept_volume_L",
        "solas_15s_hpu_kW",
        "palm_diameter_mm",
        "bolt_spec_label",
        "bolt_safety_factor",
    ):
        assert k in ms, f"Missing mechanical_sizing key: {k}"
    assert 150.0 < ms["cylinder_bore_mm"] < ms["hub_diameter_mm"]
    assert 30.0 <= ms["oil_pressure_bar"] <= 146.0
    assert ms["swept_volume_L"] > 5.0
    assert ms["solas_15s_hpu_kW"] > 5.0
    assert ms["palm_diameter_mm"] > 500.0
    assert "ISO 898-1" in ms["bolt_spec_label"]
    assert ms["bolt_safety_factor"] >= 2.2
    assert ms["collision_free_in_range"] is True


def test_dtmb5415_twin_z5_naval_combatant_cpp_end_to_end_and_clean_dossier(tmp_path: Path):
    """Synthesize a full-scale DTMB 5415 Twin Z=5, D=6.15 m Naval Combatant CPP at 20.0 kn and audit dossier."""
    dtmb_cpp_spec = {
        "kind": "cpp",
        "Z": 5,
        "D_m": 6.15,
        "n_propellers": 2,
        "twin_hand": "outward",
        "shaft_inclination_deg": 4.2,
        "hull_LWL_m": 142.0,
        "hull_BWL_m": 19.06,
        "hull_T_m": 6.15,
        "disk_center_cfd_m": [136.5, 4.60, -4.60],
        "material": "Cu3_NAB",
        "class_society": "DNV+ABS",
        "urn_notation": "DNV_SILENT_E",
        "max_skew_deg": 22.0,
        "optimize_skew": True,
        "enable_nonlinear_cavity_urn": True,
        "cpp_config": {
            "mission_profile": "naval_combatant",
            "control_mode": "combinator",
            "optimize_combinator": True,
            "simultaneous_multimode": False,
            "pitch_min_deg": -26.0,
            "pitch_max_deg": 20.0,
            "reversal_time_s": 15.0,
            "max_servo_pressure_bar": 145.0,
            "bolt_count": 8,
            "bolt_yield_MPa": 900.0,
        },
        "conditions": [
            {
                "name": "Sustained Cruise 20 kn",
                "weight": 1.0,
                "ship_speed_ms": 10.2889,
                "thrust_req_N": 235_000.0,
                "shaft_rpm": 112.0,
                "wake_fraction_eff": 0.085,
                "thrust_deduction": 0.080,
                "shaft_immersion_m": 4.60,
            }
        ],
    }

    out_dir = tmp_path / "dtmb5415_cpp"
    res = design_propeller(
        dtmb_cpp_spec,
        out_dir=out_dir,
        export_cad=False,
        write_dossier=True,
        max_coupled_iters=2,
    )

    assert res.converged is True
    assert res.geometry_running.Z == 5
    assert math.isclose(res.geometry_running.D_m, 6.15, rel_tol=1e-6)
    assert res.geometry_running.hub_ratio >= 0.295
    assert res.strength["scantlings_passed"] is True
    assert res.strength["class_compliant"] is True

    cpp = res.cpp_combinator
    assert cpp["enabled"] is True
    assert cpp["mission_profile"] == "naval_combatant"
    assert cpp["control_mode"] == "combinator"

    # Check all 3 Studio 3 curve payloads + mechanical sizing on BladeDesignResult
    sw = cpp["combinator_vs_pto_sweep"]
    assert len(sw["V_kn"]) == 25
    assert len(sw["mode_points"]) == 4
    assert any("Quiet Patrol" in mp["name"] for mp in sw["mode_points"])
    assert any("Flank Sprint" in mp["name"] for mp in sw["mode_points"])

    ld = cpp["load_diagram"]
    assert len(ld["rpm_grid"]) == 29
    assert len(ld["P_prop_law_kW"]) == 29

    pt = cpp["pitch_travel_sweep"]
    assert len(pt["delta_phi_deg"]) == 23
    assert pt["delta_phi_deg"][0] <= -30.0 + 1e-6
    assert pt["delta_phi_deg"][-1] >= 25.0 - 1e-6
    assert len(pt["min_gap_mm"]) == 23

    ms = cpp["mechanical_sizing"]
    assert ms["collision_free_in_range"] is True
    assert ms["zero_pitch_passthrough_clear"] is True
    assert cpp["collision_palm"]["palm_envelope"]["zero_root_overhang"] is True
    assert ms["min_gap_mm"] > 35.0
    assert ms["bolt_safety_factor"] >= 2.2
    assert ms["piston_fits_in_hub"] is True
    assert ms["pressure_within_limit"] is True

    # Verify HTML & PDF dossiers exist and contain zero prohibited tech buzzwords or financial strings
    html_path = Path(res.cad_files["html"]) if "html" in res.cad_files else (out_dir / "propeller_dossier.html")
    pdf_path = Path(res.cad_files["pdf"]) if "pdf" in res.cad_files else (out_dir / "propeller_dossier.pdf")
    assert html_path.is_file()
    assert pdf_path.is_file() and pdf_path.stat().st_size > 10_000

    html_txt = html_path.read_text(encoding="utf-8")
    assert "Naval Surface Combatant" in html_txt
    assert "Flank Sprint 100%" in html_txt
    # Strip base64 image payloads before scanning visible HTML text
    visible_html = re.sub(r"data:image/[^\"']+", "", html_txt)
    buzz_hits = CUSTOMER_BUZZWORD_RX.findall(visible_html)
    fin_hits = CURRENCY_OR_FINANCE_RX.findall(visible_html)
    assert not buzz_hits, f"Prohibited customer buzzwords found in CPP dossier HTML: {buzz_hits}"
    assert not fin_hits, f"Prohibited currency/finance tokens found in CPP dossier HTML: {fin_hits}"
    for w in res.warnings:
        assert not CUSTOMER_BUZZWORD_RX.search(w), f"Buzzword in warning: {w}"


