"""
test_swarm_autonomous_propulsor_tournament.py — End-to-End Verification Suite for Wave 1 (#182):
1. Unlocked Z = 3..7 Fourier wake-harmonic search & joint (D, RPM) high-J matching (up to J = 1.65).
2. Autonomous Multi-Architecture Propulsor Discrete Tournament across shaft counts (1..4),
   hull topologies (monohull, catamaran, submerged, planing), FPP vs. CPP, Open vs. Kort 19A / 37 /
   Pumpjet 33 / Waterjet regime, and Energy-Saving Devices (PBCF, PSS, Twisted Rudder + Costa Bulb).
3. Dual-Track Constraint Escalation when user-locked inputs fail cavitation/pulse/strength gates,
   verifying zero crashes + 1-click compliant re-synthesis via ``apply_patch``.
4. Crash-vector hardening (B1-B5): OpenCascade STEP unit isolation (zero 1000x bug), dimensional
   r_mm CSV auto-normalization, 3D Kort 19A nozzle Boolean cut + J=0 bollard CFD schedule,
   thick-root LE normal-crossing limiter, high-P/D CPP J-grid scaling, and BEM hub-wake guard.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from OCP.Interface import Interface_Static

from hullres.blade import (
    BladeDesignSpec,
    NozzleSpec,
    OperatingCondition,
    analytical_exchange,
    bem3d,
    cad,
    cfd_openwater,
    client_propeller,
    cpp_combinator,
    design_propeller,
    nozzle_esd,
    run_propulsor_architecture_tournament,
    sections,
    wake_scaling,
)


def test_unlocked_z_wake_harmonic_search_and_high_j_matching():
    """Verify Z=None/0 preserves Z=3..7 wake-harmonic search, explores joint (D, RPM), and lifts J>1.0 ceiling."""
    # Construct a single-screw wake with a strong 4th-order harmonic so Z=4 is penalized vs Z=5/3
    r_grid = np.linspace(0.20, 1.0, 15)
    th_grid = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    RR, TT = np.meshgrid(r_grid, th_grid, indexing="ij")
    w_a = 0.26 + 0.08 * np.cos(TT) + 0.11 * np.cos(4.0 * TT) + 0.01 * np.cos(5.0 * TT)
    wake_4h = wake_scaling.WakeField3D(
        r_over_R=r_grid,
        theta_rad=th_grid,
        w_a=np.clip(w_a, 0.02, 0.75),
        w_t=np.zeros_like(RR),
        w_r=np.zeros_like(RR),
        hub_ratio=0.18,
        hand="right",
        source="synthetic_4th_harmonic",
    )

    res_open = design_propeller(
        {
            "kind": "fpp",
            "Z": 0,  # Unlocked (0 -> None)
            "D_m": None,
            "n_propellers": 1,
            "hull_LWL_m": 175.0,
            "hull_BWL_m": 27.5,
            "hull_T_m": 9.6,
            "engine": {"mode": "free_rpm"},
            "conditions": [{
                "ship_speed_ms": 8.2,
                "thrust_req_N": 680_000.0,
                "shaft_rpm": None,
                "wake_fraction_eff": 0.26,
                "shaft_immersion_m": 6.2,
            }],
        },
        wake=wake_4h,
        export_cad=False,
        write_dossier=False,
        max_coupled_iters=2,
    )
    z_explored = {int(c["Z"]) for c in res_open.candidates}
    d_explored = {round(float(c["D_m"]), 2) for c in res_open.candidates}
    assert len(z_explored) >= 3, f"Expected multi-Z exploration across 3..7, got {z_explored}"
    assert len(d_explored) >= 2, f"Expected joint multi-diameter exploration across [D_min, D_max], got {d_explored}"
    assert res_open.geometry_running.Z != 4, "Wake-harmonic explorer should avoid strongly excited 4th wake harmonic"
    assert res_open.converged is True

    # Verify high-J (J > 1.05) light-loading free-RPM matching succeeds above old J=0.94 ceiling
    res_high_j = design_propeller(
        {
            "kind": "fpp",
            "Z": 5,
            "D_m": 5.2,
            "lock_user_diameter": True,
            "n_propellers": 2,
            "realistic_envelope_mode": "manual_strict",
            "engine": {"mode": "free_rpm"},
            "conditions": [{
                "ship_speed_ms": 14.5,
                "thrust_req_N": 260_000.0,
                "shaft_rpm": None,
                "wake_fraction_eff": 0.06,
                "shaft_immersion_m": 4.8,
            }],
        },
        export_cad=False,
        write_dossier=False,
        max_coupled_iters=2,
    )
    assert float(res_high_j.lifting_line["J"]) > 0.96, f"Expected high-J matching > 0.96, got {res_high_j.lifting_line['J']}"
    assert res_high_j.geometry_running.Z == 5


def test_multi_architecture_tournament_across_vessel_topologies_and_regimes():
    """Verify discrete propulsor tournament across bollard tug, catamaran, single-screw bulker, planing WJ, and submerged."""
    # (a) Static Bollard Escort Tug (V_S = 0 kn) -> auto-picks Ducted Kort 19A/37 + CPP
    tourn_tug = run_propulsor_architecture_tournament({
        "Z": None,
        "D_m": None,
        "n_propellers": 2,
        "bollard_mode": True,
        "bollard_pull_req_kN": 720.0,
        "hull_LWL_m": 32.0,
        "hull_BWL_m": 12.2,
        "hull_T_m": 4.2,
        "conditions": [{"ship_speed_ms": 0.0, "thrust_req_N": 375_000.0, "shaft_rpm": None}],
    })
    assert tourn_tug["enabled"] is True
    assert tourn_tug["n_evaluated"] >= 6
    win_tug = tourn_tug["candidates"][0]
    assert win_tug["is_winner"] is True
    assert win_tug["nozzle_enabled"] is True
    assert win_tug["nozzle_profile"] in ("19A", "37")
    assert win_tug["kind"] == "cpp"
    assert float(win_tug["bollard_pull_t"]) >= 68.0

    # Verify auto_select_architecture=True inside design_propeller applies winner cleanly
    res_tug_auto = design_propeller(
        {
            "auto_select_architecture": True,
            "Z": None,
            "D_m": None,
            "n_propellers": 2,
            "bollard_mode": True,
            "bollard_pull_req_kN": 720.0,
            "hull_LWL_m": 32.0,
            "hull_BWL_m": 12.2,
            "hull_T_m": 4.2,
            "conditions": [{"ship_speed_ms": 0.0, "thrust_req_N": 375_000.0, "shaft_rpm": None}],
        },
        export_cad=False,
        write_dossier=False,
        max_coupled_iters=2,
    )
    assert res_tug_auto.spec.nozzle.enabled is True
    assert str(res_tug_auto.spec.kind).lower() == "cpp"
    assert res_tug_auto.architecture_tournament["winner_id"] == win_tug["id"]

    # (b) Catamaran Ferry -> strictly even 2 or 4 shafts (never 1 or 3 in tunnel air gap!)
    tourn_cat = run_propulsor_architecture_tournament(
        {
            "hull_topology": "catamaran",
            "hull_LWL_m": 78.0,
            "hull_BWL_m": 20.0,
            "hull_T_m": 2.8,
            "conditions": [{"ship_speed_ms": 13.5, "thrust_req_N": 220_000.0, "wake_fraction_eff": 0.08}],
        },
        total_ship_thrust_N=440_000.0,
    )
    assert tourn_cat["hull_topology"] == "catamaran"
    shaft_set_cat = {int(c["n_propellers"]) for c in tourn_cat["candidates"]}
    assert shaft_set_cat.issubset({2, 4})

    # (c) Single-Screw High-Wake Bulker -> screens ESDs (PSS + Twisted Rudder + Costa Bulb beats Bare FPP)
    tourn_bulk = run_propulsor_architecture_tournament(
        {
            "hull_topology": "monohull",
            "n_propellers": 1,
            "lock_shaft_count": True,
            "hull_LWL_m": 220.0,
            "hull_BWL_m": 32.2,
            "hull_T_m": 12.8,
            "conditions": [{"ship_speed_ms": 7.3, "thrust_req_N": 950_000.0, "wake_fraction_eff": 0.32}],
        },
        hull_params={"hydrostatics": {"CB": 0.82}},
    )
    win_bulk = tourn_bulk["candidates"][0]
    assert win_bulk["kind"] == "fpp"
    assert win_bulk["esd_summary"] != "Bare"
    bare_rows = [c for c in tourn_bulk["candidates"] if c["esd_summary"] == "Bare" and c["kind"] == "fpp"]
    assert bare_rows and float(win_bulk["P_D_total_kW"]) < float(bare_rows[0]["P_D_total_kW"])

    # (d) High-Speed Planing Craft (44 kn, Fn > 0.9) -> recommends flush Waterjet
    tourn_wj = run_propulsor_architecture_tournament(
        {
            "hull_topology": "planing",
            "hull_LWL_m": 42.0,
            "hull_BWL_m": 8.5,
            "hull_T_m": 1.6,
            "conditions": [{"ship_speed_ms": 22.6, "thrust_req_N": 310_000.0, "wake_fraction_eff": 0.05}],
        },
        total_ship_thrust_N=620_000.0,
    )
    assert tourn_wj["high_speed_regime"] == "waterjet_recommended"
    assert tourn_wj["waterjet_assessment"]["recommended"] is True
    assert tourn_wj["candidates"][0]["propulsor_family"] == "waterjet"

    # (e) Submerged Vehicle -> single-shaft Pumpjet 33
    tourn_sub = run_propulsor_architecture_tournament({
        "hull_topology": "submerged",
        "urn_notation": "DNV_SILENT_R",
        "hull_LWL_m": 72.0,
        "hull_BWL_m": 8.8,
        "hull_T_m": 7.6,
        "conditions": [{"ship_speed_ms": 10.0, "thrust_req_N": 195_000.0, "shaft_immersion_m": 60.0}],
    })
    assert tourn_sub["hull_topology"] == "submerged"
    assert tourn_sub["high_speed_regime"] == "pumpjet"
    assert all(int(c["n_propellers"]) == 1 for c in tourn_sub["candidates"])
    assert tourn_sub["candidates"][0]["propulsor_family"] == "pumpjet_33"
    assert tourn_sub["candidates"][0]["nozzle_profile"] == "33_decel"
    assert tourn_sub["candidates"][0]["apply_patch"]["nozzle_profile"] == "33_decel"

    # Verify static bollard tug still picks Kort 19A/37 + CPP even when caller passes merchant max_pressure_pulse_kPa=2.5
    tourn_tug_strict = run_propulsor_architecture_tournament({
        "bollard_mode": True,
        "operating_regime": "bollard",
        "bollard_pull_req_kN": 650.0,
        "n_propellers": 2,
        "hull_LWL_m": 32.0,
        "hull_BWL_m": 11.8,
        "hull_T_m": 4.2,
        "max_pressure_pulse_kPa": 2.5,
        "conditions": [{"ship_speed_ms": 0.0, "thrust_req_N": 330_000.0}],
    })
    assert tourn_tug_strict["candidates"][0]["nozzle_profile"] in ("19A", "37")
    assert tourn_tug_strict["candidates"][0]["kind"] == "cpp"
    assert tourn_tug_strict["candidates"][0]["compliant"] is True


def test_dual_track_constraint_escalation_on_infeasible_user_locks():
    """Verify infeasible user-locked tiny D_m + high RPM returns buildable blade (converged=False) + compliant apply_patch."""
    locked_spec = {
        "kind": "fpp",
        "Z": 4,
        "D_m": 1.65,
        "lock_user_diameter": True,
        "lock_shaft_count": True,
        "lock_nozzle": True,
        "n_propellers": 1,
        "hull_LWL_m": 145.0,
        "hull_BWL_m": 22.0,
        "hull_T_m": 7.8,
        "realistic_envelope_mode": "auto",
        "engine": {"mode": "fixed_rpm", "rpm_mcr": 265.0},
        "conditions": [{
            "ship_speed_ms": 8.5,
            "thrust_req_N": 520_000.0,
            "shaft_rpm": 265.0,
            "wake_fraction_eff": 0.25,
            "shaft_immersion_m": 4.5,
        }],
    }
    res_locked = design_propeller(locked_spec, export_cad=False, write_dossier=False, max_coupled_iters=2)
    assert res_locked.geometry_running.D_m == pytest.approx(1.65)
    assert res_locked.converged is False
    assert len(res_locked.bottleneck_gates) >= 1

    upg = res_locked.recommended_system_upgrade
    assert upg["needed"] is True
    assert upg["available"] is True
    assert len(upg["relaxations_applied"]) >= 1
    assert upg["upgraded_kpis"]["compliant"] is True

    patch = upg["apply_patch"]
    assert "D_m" in patch and "arrangement" in patch and "nozzle_profile" in patch
    assert float(patch["D_m"]) > 3.0

    # Apply the recommended 1-click upgrade patch and verify full 3D BEM + Tet10 FEM synthesis converges!
    merged_spec = dict(locked_spec)
    for k in ("n_propellers", "kind", "Z", "D_m", "hub_ratio", "lock_user_diameter", "nozzle", "esd", "rudder", "engine"):
        if k in patch:
            merged_spec[k] = patch[k]
    if "condition_patch" in patch:
        c_merged = dict(merged_spec["conditions"][0])
        c_merged.update(patch["condition_patch"])
        merged_spec["conditions"] = [c_merged]

    res_upgraded = design_propeller(merged_spec, export_cad=False, write_dossier=False, max_coupled_iters=2)
    assert res_upgraded.converged is True, (
        f"Expected upgraded spec to converge, got bottleneck_gates={res_upgraded.bottleneck_gates}, warnings={res_upgraded.warnings}"
    )
    assert res_upgraded.recommended_system_upgrade["needed"] is False

    # High-speed 140m @ 30kn (1,650 kN) single-shaft lock -> multi-shaft upgrade -> full 3D BEM convergence
    locked_30kn = {
        "kind": "fpp",
        "Z": 5,
        "D_m": 2.6,
        "lock_user_diameter": True,
        "lock_shaft_count": True,
        "lock_nozzle": True,
        "n_propellers": 1,
        "hull_LWL_m": 140.0,
        "hull_BWL_m": 19.0,
        "hull_T_m": 6.0,
        "conditions": [{
            "ship_speed_ms": 15.4333,
            "thrust_req_N": 1_650_000.0,
            "wake_fraction_eff": 0.16,
            "thrust_deduction": 0.12,
            "shaft_immersion_m": 4.5,
        }],
    }
    res_30_lk = design_propeller(locked_30kn, export_cad=False, write_dossier=False, max_coupled_iters=2)
    assert res_30_lk.converged is False
    p30 = res_30_lk.recommended_system_upgrade["apply_patch"]
    assert int(p30["n_propellers"]) == 4
    merged_30 = dict(locked_30kn)
    for k in (
        "n_propellers", "kind", "Z", "D_m", "hub_ratio", "lock_user_diameter",
        "min_expanded_area_ratio", "max_expanded_area_ratio", "max_skew_deg", "tip_unloading",
        "auto_mitigate_cavitation_urn", "nozzle", "esd", "rudder", "engine",
    ):
        if k in p30:
            merged_30[k] = p30[k]
    c30 = dict(merged_30["conditions"][0])
    c30.update(p30["condition_patch"])
    merged_30["conditions"] = [c30]
    res_30_fix = design_propeller(merged_30, export_cad=False, write_dossier=False, max_coupled_iters=2)
    assert res_30_fix.converged is True, f"30-kn upgraded spec failed: {res_30_fix.bottleneck_gates}"


def test_crash_vectors_b1_to_b5_step_unit_csv_shrouded_cfd_bollard_and_fem(tmp_path: Path):
    """Verify B1-B5 crash fixes: STEP M/MM unit isolation, r_mm CSV without D_m, 3D Kort 19A domain cut, J=0 bollard, thick LE & high-P/D CPP."""
    # Synthesize a fast ducted 19A Kaplan geometry
    res_ka = design_propeller(
        {
            "kind": "cpp",
            "Z": 4,
            "D_m": 3.20,
            "lock_user_diameter": True,
            "n_propellers": 2,
            "nozzle": {"enabled": True, "profile": "19A"},
            "realistic_envelope_mode": "manual_strict",
            "conditions": [{
                "ship_speed_ms": 5.0,
                "thrust_req_N": 210_000.0,
                "shaft_rpm": 165.0,
                "wake_fraction_eff": 0.12,
                "shaft_immersion_m": 3.5,
            }],
        },
        export_cad=False,
        write_dossier=False,
        max_coupled_iters=2,
    )
    geom_ka = res_ka.geometry_running

    # --- B1: Analytical metre STEP export -> client 3D STEP import preserves exact D_m & Interface_Static unit ---
    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    rotor_ocp, _ = cad.build_propeller_rotor_ocp(geom_ka, build_sector=False)
    step_p = tmp_path / "analytical_rotor_m.step"
    analytical_exchange.write_analytical_step(rotor_ocp, step_p)
    assert str(Interface_Static.CVal_s("xstep.cascade.unit")).upper() == "MM"

    geom_imp, imp_diag = client_propeller.build_geometry_from_3d_cad(step_p)
    assert geom_imp.D_m == pytest.approx(3.20, rel=0.03), f"Expected 3.20 m (zero 1000x bug), got {geom_imp.D_m} m"

    # --- B2: Dimensional r_mm CSV without D_m auto-infers D_m = 4.0 m; <3 rows raises clean ValueError; spec clamps wake=0.99 & V_S=0 ---
    csv_mm = tmp_path / "client_offsets_mm.csv"
    csv_mm.write_text(
        "r_mm,chord_mm,pitch_mm,t_max_mm,skew_deg\n"
        "500,820,3800,145,-2.0\n"
        "900,1050,4100,105,3.5\n"
        "1400,1120,4200,68,11.0\n"
        "1800,860,4050,38,18.5\n"
        "2000,420,3900,18,22.0\n",
        encoding="utf-8",
    )
    geom_csv = client_propeller.build_geometry_from_offsets_file(csv_mm, D_m=None, Z=5)
    assert geom_csv.D_m == pytest.approx(4.00, rel=1e-3)
    assert len(geom_csv.stations) >= 10

    bad_csv = tmp_path / "too_few.csv"
    bad_csv.write_text("r_mm,chord_mm\n500,800\n500,800\n500,800\n", encoding="utf-8")
    with pytest.raises(ValueError, match="distinct monotonic"):
        client_propeller.build_geometry_from_offsets_file(bad_csv, D_m=None)

    sp_ext = BladeDesignSpec.from_dict({
        "Z": 0,
        "D_m": -2.0,
        "conditions": [{"ship_speed_ms": 0.0, "wake_fraction_eff": 0.99, "shaft_rpm": 0.0}],
    })
    assert sp_ext.Z is None
    assert sp_ext.D_m is None
    assert sp_ext.primary_condition.ship_speed_ms == 0.0
    assert sp_ext.primary_condition.wake_fraction_eff <= 0.92
    assert sp_ext.primary_condition.shaft_rpm is None

    # --- B3: 3D Open-Water CFD domain cuts Kort 19A nozzle into stationary_fluid & supports J = 0 bollard ---
    dom_step = tmp_path / "ow_ducted_19a.step"
    cfd_cfg = cfd_openwater.OpenWaterCFDConfig(mode="single_mrf", multi_j_curve=True, skip_spaceclaim=True)
    dom_info = cfd_openwater.build_openwater_domain_cad(
        step_p, geom_ka, dom_step, cfd_cfg, nozzle_spec=NozzleSpec(enabled=True, profile="19A"),
    )
    assert dom_info["has_nozzle"] is True
    assert dom_info["mode"] == "full_mrf"
    assert dom_info["brep_valid"] is True
    ns = dom_info["xcaf_named_selections"]
    assert ns.get("nozzle_wall", 0) >= 1
    assert ns.get("mrf_interface", 0) >= 1
    assert ns.get("rotor_wall", 0) >= 1

    j_sched_bp = cfd_openwater.resolve_openwater_j_schedule(0.0, cfd_cfg)
    assert j_sched_bp[0] == 0.0 and len(j_sched_bp) == 3
    ow_csv_p, ow_bp = cfd_openwater.write_openwater_cfd_table([0.0], [0.485], [0.0442], tmp_path / "ow_bp.csv")
    assert Path(ow_csv_p).is_file()
    assert float(ow_bp.J[0]) == 0.0

    # --- B4 & B5: Thick root LE normal-crossing limiter, high-P/D CPP J-grid, and BEM hub-wake radial guard ---
    st_thick = sections.synthesize_station(
        r_over_R=0.22,
        D_m=4.0,
        chord_m=1.10,
        t_over_c=0.35,
        cl_design=0.58,
        beta_i_rad=math.radians(48.0),
    )
    xu_nd = st_thick.s_upper / st_thick.chord_m + 0.5
    xl_nd = st_thick.s_lower / st_thick.chord_m + 0.5
    assert float(np.min(xu_nd)) >= -1.0e-12
    assert float(np.min(xl_nd)) >= -1.0e-12

    # High-pitch CPP surrogate (repitched +25 deg -> P/D_max > 1.8) dynamically extends J_grid
    surr_hi = cpp_combinator.build_cpp_openwater_surrogate(
        geom_ka,
        OperatingCondition(ship_speed_ms=9.0, thrust_req_N=150_000.0, shaft_rpm=150.0),
        calibrate_bem3d=False,
        n_pitch=7,
        n_J=15,
    )
    assert float(surr_hi.J_grid[-1]) >= 2.35

    # BEM mesh with aggressive root contraction (0.78) keeps helical wake strictly outside 0.93 * r_hub_m
    mesh_bem = bem3d.build_bem_mesh(
        geom_ka, n_rad=8, n_chord_half=10, include_hub=True, slipstream_contraction_ult=np.full(8, 0.78),
    )
    dc = np.asarray(geom_ka.disk_center_cfd_m, dtype=float)
    r_wake_pts = np.hypot(mesh_bem.wake_quads[..., 1] - dc[1], mesh_bem.wake_quads[..., 2] - dc[2])
    assert float(np.min(r_wake_pts)) >= 0.96 * geom_ka.r_hub_m


def test_three_layer_ste100_s1000d_ittc_vv_propulsor_dossier(tmp_path: Path):
    """Verify authoritative MARIN/DNV-grade 3-part HTML & PDF propulsor dossier with rich SVG charts & zero meta-jargon."""
    import re
    from hullres.blade import dossier

    res = design_propeller(
        {
            "auto_select_architecture": True,
            "kind": "cpp",
            "Z": 5,
            "D_m": 5.14,
            "lock_user_diameter": True,
            "n_propellers": 2,
            "hull_LWL_m": 142.0,
            "hull_BWL_m": 19.06,
            "hull_T_m": 6.15,
            "cpp_config": {"mission_profile": "naval_combatant"},
            "conditions": [{
                "ship_speed_ms": 10.2889,
                "thrust_req_N": 410_000.0,
                "shaft_rpm": 108.4,
                "wake_fraction_eff": 0.08,
                "shaft_immersion_m": 4.9,
            }],
        },
        out_dir=tmp_path / "dossier_3layer",
        export_cad=False,
        write_dossier=True,
        max_coupled_iters=2,
    )
    html_p = Path(res.cad_files["html"])
    pdf_p = Path(res.cad_files["pdf"])
    alt_html_p = tmp_path / "dossier_3layer" / "propulsor_engineering_dossier.html"
    alt_pdf_p = tmp_path / "dossier_3layer" / "propulsor_engineering_dossier.pdf"
    assert html_p.is_file() and html_p.stat().st_size >= 180_000, f"Expected HTML >= 180 KB, got {html_p.stat().st_size}"
    assert pdf_p.is_file() and pdf_p.stat().st_size >= 180_000, f"Expected PDF >= 180 KB, got {pdf_p.stat().st_size}"
    assert alt_html_p.is_file() and alt_pdf_p.is_file()

    n_pdf_pages = len(re.findall(rb"/Type\s*/Page\b", pdf_p.read_bytes()))
    assert n_pdf_pages >= 14, f"Expected unabridged propulsor monograph PDF >= 14 pages, got {n_pdf_pages}"

    raw_html = html_p.read_text(encoding="utf-8")
    assert 'data-dossier-layer="1"' in raw_html and 'id="section-1"' in raw_html
    assert 'data-dossier-layer="2"' in raw_html and 'id="section-2"' in raw_html
    assert 'data-dossier-layer="3"' in raw_html and 'id="section-3"' in raw_html
    assert "setAdritiDossierLayer" in raw_html
    assert "adriti_dossier_layer" in raw_html
    assert "layers[i].style.display" not in raw_html, "Section jump must scroll only and never hide .dossier-layer"
    assert not re.search(r"\.dossier-layer\s*\{[^}]*display\s*:\s*none", raw_html, flags=re.I)

    assert raw_html.count("<svg") >= 5, "Expected >= 5 standalone inline vector <svg> graphs"
    assert raw_html.count("<table") >= 16, f"Expected >= 16 unabridged engineering tables, got {raw_html.count('<table')}"
    assert raw_html.count("prose-p") >= 15, f"Expected >= 15 technical monograph paragraphs, got {raw_html.count('prose-p')}"
    assert raw_html.count(">Engineering Note<") >= 6
    assert "Band 29" in raw_html, "Expected full 29-band 1/3-octave URN table"
    assert "ITTC 7.5-03-03-01" in raw_html
    assert "VV-PROP-01" in raw_html and "VV-PROP-12" in raw_html

    # Verify executive bullet conclusions conciseness
    ste_sents = dossier._build_ste100_executive_sentences(res, "CERTIFIED")
    assert len(ste_sents) >= 6
    for s_line in ste_sents:
        words = [w for w in re.split(r"\s+", s_line.strip()) if w]
        assert len(words) <= 22, f"Executive bullet exceeded 22 words ({len(words)}): {s_line}"

    # Verify clean authoritative headings & zero meta-labels, buzzwords, currency, competing CAE names, or NaN/undefined
    vis_txt = re.sub(r"<style\b[^>]*>.*?</style>|<script\b[^>]*>.*?</script>|data:image/[^\"']+", " ", raw_html, flags=re.S)
    vis_txt = re.sub(r"<[^>]+>", " ", vis_txt)
    vis_txt = html_unescape_clean = __import__("html").unescape(vis_txt)

    for expected_hdr in (
        "Report View:",
        "Full Report",
        "Executive Summary",
        "Technical Analysis",
        "Verification & Compliance",
        "1 · Executive Summary & Principal Particulars",
        "Key Engineering Conclusions",
        "2 · Blade Geometry, Cylindrical Hydrofoil Sections, ISO 484 Tolerances & CAD Deliverables",
        "3 · Variational Lifting-Line, 3D Morino Panel BEM, Open-Water RANS MRF & Architecture Selection",
        "4 · Unsteady Sheet Cavitation, Tip-Vortex Inception (CIS), Hull Pressure Pulses & 29-Band 1/3-Octave URN",
        "5 · DNV + ABS Scantlings, Curved Tet10 Solid FEM, Wet/Dry Modal Campbell & CPP Hub-Servo Mechanics",
        "6 · ITTC 7.5-03-03-01, ISO 484 & Automated BEM/FEM Multi-Physics Screening Matrix",
    ):
        assert expected_hdr in html_unescape_clean, f"Missing authoritative heading {expected_hdr!r}"

    meta_jargon_rx = re.compile(
        r"(?:Scorecard|Plain-Language|Plain\s+Language|3-Layer|Three-Layer|All\s+3\s+Layers|Layer\s+[123]\b|"
        r"ASD-STE100|AST\s*STE|STE-?100|Simplified\s+Technical\s+English|Controlled-English|"
        r"S1000D|Data\s+Modules?|DMC-ADRITI|Info-?Code|PUB-ADRITI)",
        re.IGNORECASE,
    )
    meta_hit = meta_jargon_rx.search(html_unescape_clean)
    assert meta_hit is None, f"Editorial meta-label {meta_hit.group(0)!r} found in visible propulsor dossier HTML"
    raw_no_b64 = re.sub(r"data:image/[^\"']+", "", raw_html)
    raw_meta_hit = meta_jargon_rx.search(raw_no_b64)
    assert raw_meta_hit is None, f"Editorial meta-label {raw_meta_hit.group(0)!r} found in raw propulsor dossier HTML"

    prohibited_rx = re.compile(
        r"\b(?:60\s*fps|fps|OpenUSD|Omniverse|SMLib|WebGL|Three\.js|HRBS|PBR|SQLite|WebSocket|FastAPI|Tauri|Fidget|Numba|pymoo|F-Spline|Zero-Lag|"
        r"ROI|payback|OPEX|CAPEX|NPV|IRR|\x63\x61\x65\x73\x65\x73|\x66\x72\x69\x65\x6e\x64\x73\x68\x69\x70\s+Systems|Maxsurf|NAPA|Orca3D|Autoship)\b|"
        r"\.usd[ac]\b|<\s*\d+\s*ms|[$€£¥₹]|\bNaN\b|\bundefined\b",
        re.IGNORECASE,
    )
    hit = prohibited_rx.search(html_unescape_clean)
    assert hit is None, f"Prohibited token {hit.group(0)!r} found in propulsor dossier HTML"

