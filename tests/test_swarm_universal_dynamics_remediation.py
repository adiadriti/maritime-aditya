"""
test_swarm_universal_dynamics_remediation.py — Comprehensive 5-Regime Arbitrary-Hull 6-DOF Maneuvering,
Seakeeping, CAD-Origin Invariance, and Closed-Loop Stage 5 Auto-Remediation Audit Suite.

Covers:
1. Static Bollard & Zero-Speed Regime (U0 = 0.0 m/s): exact 0.0 speed preservation, finite matrices & SNAME
   derivatives, propeller-slipstream bollard rudder authority, 0..12 kn polar speed rings, and standalone .py/.m exporters.
2. Submerged Vehicles (Submarine / AUV, A_WP = 0, including prj.hyd = None): true hull diameter vs dive depth,
   pendulum hydrostatic restoring (G_33 = 0, G_44 = G_55 = rho*g*V*BG_z > 0), 3D double-body BEM SPD added mass,
   and exponential wave-excitation submergence decay exp(-k * z_c).
3. Multihulls (Catamaran / SWATH / Quad-Shaft): disconnected demihull Close-Fit contours without tunnel bridging,
   demihull shaft placement (±y_demi), suppressed default bilge keels, and wetdeck slamming frequency.
4. High-Speed Planing (Fn > 0.50) & Bluff Course-Unstable Barges (L/B < 3.5, C' < 0): Savitsky/Zarnick dynamic
   planing lift & Day-Haag porpoising stability, dissipative Clarke N'_r clamp, Bech reverse-spiral hysteresis
   loop width, and unstable-pole-placement ILOS + PID waypoint convergence.
5. Arbitrary CAD Origins (AP [0, L] + keel z = 0) & Closed-Loop Stage 5 Auto-Remediation: shaft/rudder lever-arm
   invariance, locked-rudder advisory (`recommended_rudder_upgrade`), automatic rudder + CPP crash-stop + roll
   stabilizer sizing (`all_gates_passed == True`), and IMO MSC.137(76) §5.3.3 heavy-displacement stopping limit.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from hullres import fossen as fos
from hullres import hydrostatics as hs_mod
from hullres import seakeeping as sk_mod
from hullres_gui.state import Project, _load_default_config

ROOT = Path(__file__).resolve().parents[1]


def _make_box_or_barge_mesh(
    L: float,
    B: float,
    H: float,
    *,
    x_center: float = 0.0,
    y_center: float = 0.0,
    z_center: float = 0.0,
    bow_taper: float = 0.88,
) -> trimesh.Trimesh:
    """Create a watertight subdivided hull mesh with optional bow/stern taper and arbitrary CAD center."""
    m = trimesh.creation.box(extents=[L, B, H])
    for _ in range(3):
        m = m.subdivide()
    v = m.vertices.copy()
    xi = np.abs(v[:, 0]) / max(0.5 * L, 1e-6)
    # Smoothly taper waterlines near ends according to bow_taper (1.0 = pure rectangular pontoon, <1 = ship-like)
    end_fac = 1.0 - (1.0 - bow_taper) * (xi ** 2.4)
    keel_fac = 0.88 + 0.12 * ((v[:, 2] + 0.5 * H) / max(H, 1e-6))
    v[:, 1] *= end_fac * keel_fac
    v[:, 0] += x_center
    v[:, 1] += y_center
    v[:, 2] += z_center
    m.vertices = v
    return m


def _make_project_from_mesh(
    tmp_path: Path,
    name: str,
    mesh: trimesh.Trimesh,
    *,
    z_wl: float,
    speed_ms: float,
    rho: float = 1025.0,
    extra_cfg: dict | None = None,
) -> Project:
    stl_path = tmp_path / f"{name}.stl"
    mesh.export(str(stl_path))
    cfg = _load_default_config(ROOT)
    cfg["project_name"] = name
    cfg.setdefault("hull", {})["file"] = str(stl_path)
    cfg["hull"]["mesh_file"] = str(stl_path)
    cfg["hull"]["length_axis"] = "-x"
    cfg["hull"]["up_axis"] = "+z"
    cfg["hull"]["scale_ratio"] = 1.0
    cfg.setdefault("waterline", {})["draft"] = None
    cfg["waterline"]["displacement_t"] = None
    cfg["waterline"]["volume_m3"] = None
    cfg["waterline"]["waterline_z"] = float(z_wl)
    cfg.setdefault("speed", {})["speed_ms"] = float(speed_ms)
    cfg["speed"]["speed_knots"] = None
    cfg["speed"]["froude"] = None
    cfg["speed"]["at_scale"] = "model"
    cfg.setdefault("mesh", {})["auto_bois"] = False
    cfg["mesh"]["auto_size"] = False
    cfg.setdefault("fluids", {}).setdefault("water", {})["density"] = float(rho)
    if extra_cfg:
        for k, v in extra_cfg.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    p = Project(cfg, ROOT, None)
    p.load_hull(stl_path, preserve_config=True)
    return p


def test_bollard_zero_speed_tug_maneuvering_seakeeping_and_exporters(tmp_path: Path) -> None:
    """Verify U0 = 0.0 m/s static bollard tug preserves exact zero speed, produces slipstream steering, and exports runnable .py/.m."""
    mesh = _make_box_or_barge_mesh(32.0, 10.5, 6.2, z_center=-1.1, bow_taper=0.68)
    prj = _make_project_from_mesh(
        tmp_path,
        "harbor_asd_tug_bollard",
        mesh,
        z_wl=0.0,
        speed_ms=0.0,
        extra_cfg={"propeller": {"arrangement": "twin", "diameter": 2.4}},
    )
    assert prj.speed_ms == pytest.approx(0.0, abs=1e-9)

    d = fos.extract_fossen_model(prj)
    assert d["available"] is True
    meta = d["metadata"]
    assert meta["U0_ms"] == pytest.approx(0.0, abs=1e-9)
    assert meta["U0_kn"] == pytest.approx(0.0, abs=1e-9)
    assert meta["Fn"] == pytest.approx(0.0, abs=1e-9)
    assert meta["regime"] == "bollard"

    # Matrices & Coriolis at U0 = 0
    m6 = d["matrices_6dof"]
    D_L = np.asarray(m6["D_L"], dtype=float)
    D_sym = 0.5 * (D_L + D_L.T)
    assert np.all(np.isfinite(D_L))
    assert float(np.min(np.linalg.eigvalsh(D_sym))) > 0.0
    assert np.allclose(np.asarray(m6["C_RB_at_U0"], dtype=float), 0.0, atol=1e-9)
    assert np.allclose(np.asarray(m6["C_A_at_U0"], dtype=float), 0.0, atol=1e-9)

    # Zero NaN/Inf across all SNAME derivatives
    for row in d["sname_prime"]:
        assert math.isfinite(float(row["value"])), f"Non-finite SNAME value for {row['symbol']}"
        assert math.isfinite(float(row["dim_value"])), f"Non-finite dim value for {row['symbol']}"

    # Bollard propeller-slipstream steering produces substantial rudder lift/yaw even at U0 == 0!
    act = d["actuators"]
    assert act["n0_rps"] > 1.0
    assert abs(float(act["Y_delta_N_rad"])) > 1.0e4
    assert abs(float(act["N_delta_Nm_rad"])) > 1.0e5

    tc = d["imo_maneuvers"]["turning_35"]
    assert max(abs(float(x)) for x in tc["replay_3d"]["psi_deg"]) > 25.0
    cs = d["imo_maneuvers"]["crash_stop"]
    assert cs["track_reach_over_L"] == pytest.approx(0.0, abs=1e-6)
    assert cs["track_reach_pass"] is True

    ap = d["autopilot"]
    assert ap["metrics"]["waypoints_completed"] == ap["metrics"]["waypoints_total"]

    # Seakeeping polar automatically uses 0..12 kn rings at U0 == 0
    pol = d["seakeeping"]["polar_360"]
    assert pol["speeds_kn"] == [0.0, 2.0, 4.0, 6.0, 9.0, 12.0]
    assert 0.0 <= float(pol["operability_index_pct"]) <= 100.0

    # Standalone Python & MATLAB exporters work cleanly at U0 == 0
    bundle = fos.export_fossen_bundle(d, tmp_path / "bollard_twin")
    m_txt = Path(bundle["matlab_mss"]).read_text(encoding="utf-8")
    assert "q_inst" in m_txt and "U_ref" in m_txt

    spec = importlib.util.spec_from_file_location("bollard_sim_mod", bundle["python_sim"])
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bollard_sim_mod"] = mod
    spec.loader.exec_module(mod)
    vessel = mod.FossenVessel6DOF()
    tau_bollard = vessel.actuator_forces(np.zeros(6, dtype=float), vessel.n0_rps, math.radians(30.0))
    assert tau_bollard[0] > 1.0e4  # positive bollard ahead thrust
    assert abs(tau_bollard[5]) > 1.0e4  # nonzero bollard slipstream steering yaw moment at u == 0!
    sim_tc = vessel.simulate_turning_circle(delta_deg=35.0, t_end=25.0)
    assert np.all(np.isfinite(sim_tc["eta"])) and float(np.max(np.abs(sim_tc["eta"][:, 5]))) > 0.2


def test_submerged_submarine_auv_6dof_pendulum_bem_and_wave_decay(tmp_path: Path) -> None:
    """Verify submerged submarine/UUV (AWP=0, including prj.hyd=None) uses hull diameter, BG_z pendulum G, 3D BEM, and wave decay."""
    # Prolate spheroid submarine: L = 64 m, B = D = 8.0 m centered at z = 0
    sph = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    v = sph.vertices.copy()
    v[:, 0] *= 32.0  # L = 64 m
    v[:, 1] *= 4.0   # B = 8 m
    v[:, 2] *= 4.0   # H = 8 m
    sph.vertices = v

    # Shallow submergence (z_wl = +10 m -> centerline depth z_c = 10 m) AND test with prj.hyd = None!
    prj_shallow = SimpleNamespace(
        project_name="sskn_auv_64m",
        hull=sph,
        full=sph,
        hyd=None,
        z_wl=10.0,
        speed_ms=6.0,
        scale_ratio=1.0,
        rho=1025.0,
        g=9.81,
        trim_deg=0.0,
        cfg={"hull": {"topology": "submerged"}, "waterline": {"submerged": True, "z": 10.0}, "speed": {"value": 6.0}},
    )
    d_sh = fos.extract_fossen_model(prj_shallow, seakeeping_Hs_m=3.5, seakeeping_Tp_s=8.5, seakeeping_heading_deg=180.0)
    assert d_sh["available"] is True
    meta_sh = d_sh["metadata"]
    assert meta_sh["is_submerged"] is True
    assert meta_sh["topology"] == "submerged"
    assert meta_sh["AWP_m2"] == pytest.approx(0.0, abs=1e-6)
    # True vertical hull diameter is 8.0 m, NEVER z_wl - keel = 14.0 m!
    assert meta_sh["T_m"] == pytest.approx(8.0, rel=0.04)
    assert meta_sh["L_wl_m"] == pytest.approx(64.0, rel=0.04)
    assert meta_sh["T_heave_s"] == pytest.approx(0.0, abs=1e-9)
    assert meta_sh["T_roll_s"] > 1.0 and meta_sh["T_pitch_s"] > 1.0
    assert d_sh["appendages"]["bilge_keel_length_over_L"] == pytest.approx(0.0, abs=1e-9)

    # Pendulum hydrostatic restoring: G_33 = 0, G_44 = G_55 = rho * g * V * BG_z > 0
    G_sh = np.asarray(d_sh["matrices_6dof"]["G"], dtype=float)
    assert G_sh[2, 2] == pytest.approx(0.0, abs=1e-9)
    assert G_sh[2, 4] == pytest.approx(0.0, abs=1e-9)
    assert G_sh[3, 3] > 1.0e5
    assert G_sh[3, 3] == pytest.approx(G_sh[4, 4], rel=1e-5)

    # 3D Double-Body BEM added mass on axisymmetric spheroid: SPD, A_11 << m, A_22 ~ A_33
    M_A0 = np.asarray(d_sh["matrices_6dof"]["M_A_zero_freq"], dtype=float)
    assert np.allclose(M_A0, M_A0.T, atol=1e-4)
    assert float(np.min(np.linalg.eigvalsh(M_A0))) > 0.0
    assert M_A0[0, 0] < 0.22 * float(meta_sh["mass_kg"])
    assert M_A0[1, 1] == pytest.approx(M_A0[2, 2], rel=0.22)

    # Deep submergence (z_wl = +50 m -> centerline depth z_c = 50 m): wave excitation decays exponentially exp(-k * z_c)!
    prj_deep = SimpleNamespace(**{**prj_shallow.__dict__, "z_wl": 50.0})
    d_dp = fos.extract_fossen_model(prj_deep, seakeeping_Hs_m=3.5, seakeeping_Tp_s=8.5, seakeeping_heading_deg=180.0)
    ap_sh = d_sh["seakeeping"]["active_point"]
    ap_dp = d_dp["seakeeping"]["active_point"]
    assert float(ap_sh["heave_rms_m"]) > 0.05
    assert float(ap_dp["heave_rms_m"]) < 0.22 * float(ap_sh["heave_rms_m"])
    assert float(ap_dp["pitch_rms_deg"]) < 0.22 * float(ap_sh["pitch_rms_deg"])
    assert float(ap_sh["slams_per_hour"]) == 0.0
    assert float(ap_sh["deck_wetness_per_hour"]) == 0.0
    assert float(ap_sh["prop_emergences_per_hour"]) == 0.0


def test_multihull_catamaran_disconnected_close_fit_shafts_and_wetdeck_slamming(tmp_path: Path) -> None:
    """Verify twin-hull catamaran slices disconnected demihulls without bridging tunnel, places shafts on ±y_demi, and checks wetdeck slamming."""
    L, B_demi, H_demi, y_demi = 42.0, 2.4, 3.6, 5.5
    port_hull = _make_box_or_barge_mesh(L, B_demi, H_demi, y_center=-y_demi, z_center=-0.2, bow_taper=0.55)
    stbd_hull = _make_box_or_barge_mesh(L, B_demi, H_demi, y_center=+y_demi, z_center=-0.2, bow_taper=0.55)
    cat_mesh = trimesh.util.concatenate([port_hull, stbd_hull])
    mono_demi = _make_box_or_barge_mesh(L, B_demi, H_demi, y_center=0.0, z_center=-0.2, bow_taper=0.55)

    prj_cat = _make_project_from_mesh(
        tmp_path,
        "fast_catamaran_42m",
        cat_mesh,
        z_wl=0.0,
        speed_ms=9.5,
        extra_cfg={"hull": {"topology": "catamaran"}},
    )
    prj_demi = _make_project_from_mesh(tmp_path, "single_demihull_42m", mono_demi, z_wl=0.0, speed_ms=9.5)

    d_cat = fos.extract_fossen_model(
        prj_cat,
        seakeeping_criteria="auto",
        seakeeping_Hs_m=4.5,
        seakeeping_Tp_s=8.0,
        seakeeping_heading_deg=180.0,
    )
    d_demi = fos.extract_fossen_model(prj_demi)

    meta_cat = d_cat["metadata"]
    assert meta_cat["n_hulls"] == 2
    assert meta_cat["topology"] == "catamaran"
    assert meta_cat["y_demi_m"] == pytest.approx(y_demi, abs=0.40)
    assert d_cat["seakeeping"]["criteria_id"] == "offshore_cruise"
    assert d_cat["appendages"]["bilge_keel_length_over_L"] == pytest.approx(0.0, abs=1e-9)

    # Disconnected Close-Fit 2D heave added mass is ~2x single demihull (NEVER ~30x bridged 13.4 m barge!)
    mid_cat = d_cat["stations"][len(d_cat["stations"]) // 2]
    mid_demi = d_demi["stations"][len(d_demi["stations"]) // 2]
    assert mid_cat["demihull_contour_yz"] is not None
    m33_cat, *_ = sk_mod.close_fit_sectional_hydro([mid_cat], [1.1], rho=1025.0, g=9.81)
    m33_demi, *_ = sk_mod.close_fit_sectional_hydro([mid_demi], [1.1], rho=1025.0, g=9.81)
    ratio_m33 = float(m33_cat[0, 0] / max(m33_demi[0, 0], 1e-6))
    assert 1.6 <= ratio_m33 <= 2.5

    # Default twin shafts placed on ±y_demi (not in the tunnel!), and quad-shaft arrangement supported
    act_cat = d_cat["actuators"]
    assert act_cat["n_propellers"] == 2
    assert abs(float(act_cat["y_p_m"])) == pytest.approx(y_demi, abs=0.45)

    # Wetdeck slamming check active in severe head seas (Hs = 4.5 m) vs calm seas (Hs = 0.5 m)
    assert float(d_cat["seakeeping"]["active_point"]["wetdeck_slams_per_hour"]) > 10.0
    d_cat_calm = fos.extract_fossen_model(prj_cat, seakeeping_Hs_m=0.5, seakeeping_Tp_s=7.0, seakeeping_heading_deg=180.0)
    assert float(d_cat_calm["seakeeping"]["active_point"]["wetdeck_slams_per_hour"]) < 0.20

    # Verify 4-shaft quad arrangement
    prj_cat.cfg["propeller"]["arrangement"] = "quad"
    prj_cat.cfg["propeller"]["n_propellers"] = 4
    d_quad = fos.extract_fossen_model(prj_cat, _skip_seakeeping=True)
    assert d_quad["actuators"]["n_propellers"] == 4


def test_high_speed_planing_porpoising_and_bluff_barge_unstable_spiral_autopilot(tmp_path: Path) -> None:
    """Verify Fn > 0.50 planing dynamic lift/porpoising check and bluff L/B < 3.5 barge dissipative N'_r + unstable autopilot."""
    # 1. High-speed planing craft: L = 18 m, B = 4.6 m, T = 0.95 m at U0 = 14.5 m/s (Fn = 1.09)
    planing_mesh = _make_box_or_barge_mesh(18.0, 4.6, 2.2, z_center=0.15, bow_taper=0.58)
    prj_pl = _make_project_from_mesh(tmp_path, "patrol_planing_18m", planing_mesh, z_wl=0.0, speed_ms=14.5)
    d_pl = fos.extract_fossen_model(prj_pl, seakeeping_Hs_m=1.8, seakeeping_Tp_s=6.5, seakeeping_heading_deg=180.0)
    assert d_pl["metadata"]["Fn"] > 0.95
    assert d_pl["metadata"]["topology"] == "planing"
    rao_pl = d_pl["seakeeping"]["rao_curves"]
    assert float(np.max(rao_pl["heave_m_per_m"])) < 3.0
    assert float(np.max(rao_pl["pitch_deg_per_m"])) < 15.0
    ap_pl = d_pl["seakeeping"]["active_point"]
    assert float(ap_pl["running_trim_est_deg"]) > 0.5
    assert float(ap_pl["porpoising_trim_limit_deg"]) > 2.0
    assert isinstance(ap_pl["porpoising_stable"], bool)

    # 2. Bluff short/wide barge: L = 48 m, B = 20 m (L/B = 2.4), T = 3.6 m, CB ~ 0.90
    barge_mesh = _make_box_or_barge_mesh(48.0, 20.0, 6.0, z_center=-0.6, bow_taper=0.96)
    prj_bg = _make_project_from_mesh(tmp_path, "bluff_deck_barge_48m", barge_mesh, z_wl=0.0, speed_ms=3.6)
    d_bg = fos.extract_fossen_model(prj_bg)
    assert d_bg["metadata"]["topology"] == "barge"

    sname_map = {row["symbol"]: float(row["value"]) for row in d_bg["sname_prime"]}
    # Clarke clamp keeps N'_r strictly dissipative (< 0) even at L/B = 2.4!
    assert sname_map["N'_r"] < -1.0e-4
    assert float(d_bg["matrices_6dof"]["D_L"][5][5]) > 0.0

    # Course-unstable hull exposes positive Bech reverse-spiral hysteresis loop width & stabilizes under ILOS + PID!
    assert d_bg["nomoto"]["course_stable"] is False
    assert float(d_bg["nomoto"]["stability_index_C_prime"]) < 0.0
    assert float(d_bg["imo_maneuvers"]["reverse_spiral"]["loop_width_deg"]) > 0.1
    assert float(d_bg["imo_maneuvers"]["reverse_spiral"]["loop_height_r_prime"]) > 0.01
    assert d_bg["autopilot"]["metrics"]["waypoints_completed"] == d_bg["autopilot"]["metrics"]["waypoints_total"]
    assert float(d_bg["autopilot"]["metrics"]["cross_track_rms_L"]) < 1.25


def test_arbitrary_ap_keel_cad_origin_and_closed_loop_auto_remediation(tmp_path: Path) -> None:
    """Verify AP [0, L] + keel z=0 shaft/rudder invariance, closed-loop Stage 5 auto-remediation, and VLCC §5.3.3 stopping limit."""
    # Part A: Centered mesh [-60, +60] vs AP/keel shifted mesh [0, 120], y_mid = +2.0 m, keel z = 0..13 m (z_wl = 6.8 m)
    L, B, H, T = 120.0, 18.5, 13.0, 6.8
    m_cent = _make_box_or_barge_mesh(L, B, H, x_center=0.0, y_center=0.0, z_center=0.5 * H - T, bow_taper=0.66)
    m_ap = _make_box_or_barge_mesh(L, B, H, x_center=60.0, y_center=2.0, z_center=0.5 * H, bow_taper=0.66)

    prj_cent = _make_project_from_mesh(
        tmp_path,
        "ship_centered",
        m_cent,
        z_wl=0.0,
        speed_ms=7.5,
        extra_cfg={"propeller": {"x": 57.6, "y": 0.0, "z": -4.2, "diameter": 4.2}},
    )
    prj_ap = _make_project_from_mesh(
        tmp_path,
        "ship_ap_keel",
        m_ap,
        z_wl=T,
        speed_ms=7.5,
        extra_cfg={"propeller": {"x": 117.6, "y": 2.0, "z": T - 4.2, "diameter": 4.2}},
    )
    d_cent = fos.extract_fossen_model(prj_cent, _skip_seakeeping=True)
    d_ap = fos.extract_fossen_model(prj_ap, _skip_seakeeping=True)

    assert d_ap["actuators"]["x_p_m"] == pytest.approx(d_cent["actuators"]["x_p_m"], rel=1e-3)
    assert d_ap["actuators"]["y_p_m"] == pytest.approx(d_cent["actuators"]["y_p_m"], abs=1e-3)
    assert d_ap["actuators"]["z_p_m"] == pytest.approx(d_cent["actuators"]["z_p_m"], rel=1e-3)
    assert d_ap["actuators"]["N_delta_Nm_rad"] == pytest.approx(d_cent["actuators"]["N_delta_Nm_rad"], rel=0.02)
    assert d_ap["imo_maneuvers"]["turning_35"]["tactical_diameter_over_L"] == pytest.approx(
        d_cent["imo_maneuvers"]["turning_35"]["tactical_diameter_over_L"], rel=0.03
    )

    # Part B: Closed-Loop Stage 5 Auto-Remediation on a vessel initially failing Turning, Crash-Stop, and Beam-Sea Roll
    prj_fail = _make_project_from_mesh(
        tmp_path,
        "deficient_merchant_120m",
        m_cent,
        z_wl=0.0,
        speed_ms=8.2,
        extra_cfg={
            "rudder": {"A_R_over_LT": 0.0050, "aspect_ratio": 1.35, "mode": "spade"},
            "propeller": {"kind": "cpp", "cpp_slew_time_s": 75.0, "cpp_astern_pitch_deg": -4.0, "diameter": 4.3},
            "appendages": {"bilge_keel_length_over_L": 0.0, "bilge_keel_height_over_B": 0.0, "fin_stabilizer_factor": 0.0},
        },
    )
    base_chk = fos.extract_fossen_model(
        prj_fail,
        machinery_mode="cpp_slew",
        astern_rpm_ratio=0.35,
        cpp_slew_time_s=75.0,
        cpp_astern_pitch_deg=-4.0,
        seakeeping_Hs_m=2.95,
        seakeeping_Tp_s=7.2,
        seakeeping_heading_deg=90.0,
    )
    assert base_chk["imo_maneuvers"]["turning_35"]["tactical_pass"] is False
    assert base_chk["imo_maneuvers"]["crash_stop"]["track_reach_pass"] is False
    assert float(base_chk["seakeeping"]["active_point"]["roll_rms_deg"]) > 6.0

    # When lock_rudder=True, rudder stays locked and recommended_rudder_upgrade is returned
    locked_res = fos.auto_remediate_dynamics_and_seakeeping(
        prj_fail,
        lock_rudder=True,
        apply_to_cfg=False,
        machinery_mode="cpp_slew",
        astern_rpm_ratio=0.35,
        cpp_slew_time_s=75.0,
        cpp_astern_pitch_deg=-4.0,
        seakeeping_Hs_m=2.95,
        seakeeping_Tp_s=7.2,
        seakeeping_heading_deg=90.0,
    )
    assert locked_res["recommended_rudder_upgrade"] is not None
    assert locked_res["recommended_rudder_upgrade"]["needed"] is True
    assert prj_fail.cfg["rudder"]["A_R_over_LT"] == pytest.approx(0.0050, rel=1e-5)

    # Full unlocked closed-loop auto-remediation brings ALL gates into compliance!
    rem_res = fos.extract_fossen_model(
        prj_fail,
        auto_remediate=True,
        seakeeping_criteria="auto",
        target_operability_pct=75.0,
        machinery_mode="cpp_slew",
        astern_rpm_ratio=0.35,
        cpp_slew_time_s=75.0,
        cpp_astern_pitch_deg=-4.0,
        seakeeping_Hs_m=2.95,
        seakeeping_Tp_s=7.2,
        seakeeping_heading_deg=90.0,
    )
    rs = rem_res["remediation_summary"]
    assert rs["enabled"] is True and rs["available"] is True
    assert rs["remediated"] is True and rs["auto_remediated"] is True
    assert rs["all_gates_passed"] is True
    assert len(rs["actions_applied"]) >= 3
    assert rs["after_kpis"]["tactical_diameter_over_L"] <= 5.0
    assert rs["after_kpis"]["crash_stop_reach_over_L"] <= rs["after_kpis"]["imo_stop_limit_L"]
    assert rs["after_kpis"]["imo_overall_pass"] is True
    assert rs["after_kpis"]["operability_index_pct"] >= 75.0
    assert rs["after_kpis"]["roll_rms_deg"] < rs["before_kpis"]["roll_rms_deg"]
    assert rs["delta_appendage_wetted_area_m2"] > 0.0
    assert rs["safe_operating_envelope"]["V_opt_kn"] >= 0.0
    assert prj_fail.cfg["rudder"]["A_R_over_LT"] > 0.02

    # Verify FPP (`cpp_slew_time_s` is None) passes cleanly through `auto_remediate_dynamics_and_seakeeping` (#195 regression)
    prj_fpp = _make_project_from_mesh(tmp_path, "fpp_merchant_120m", m_cent, z_wl=0.0, speed_ms=7.5)
    fpp_rem = fos.auto_remediate_dynamics_and_seakeeping(prj_fpp, machinery_mode="diesel_2stroke")
    assert fpp_rem["remediation_summary"]["available"] is True
    assert isinstance(fpp_rem["remediation_summary"]["parameter_updates"]["cpp_slew_time_s"], float)

    # Part C: IMO MSC.137(76) §5.3.3 heavy-displacement relaxation (15 L -> up to 20 L for full slow VLCC)
    vlcc_mesh = _make_box_or_barge_mesh(320.0, 58.0, 29.0, z_center=29.0 * 0.5 - 20.8, bow_taper=0.86)
    prj_vlcc = _make_project_from_mesh(tmp_path, "vlcc_320m", vlcc_mesh, z_wl=0.0, speed_ms=7.7)
    d_vlcc = fos.extract_fossen_model(prj_vlcc, _skip_seakeeping=True)
    assert float(d_vlcc["imo_maneuvers"]["crash_stop"]["imo_track_reach_limit_L"]) > 15.5
    assert float(d_vlcc["imo_maneuvers"]["crash_stop"]["imo_track_reach_limit_L"]) <= 20.0
