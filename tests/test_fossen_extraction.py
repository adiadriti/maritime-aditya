"""
test_fossen_extraction.py — Rigorous Physics, Matrix Algebra, Steady-CFD Study & Standalone Python Simulator Tests
for Thor I. Fossen's 6-DOF / 4-DOF / 3-DOF Marine Craft Equations Extractor.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hullres import fossen, hydrostatics, studies, tank
from hullres_gui.state import Project, _load_default_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def wigley_project() -> Project:
    defaults = _load_default_config(ROOT)
    prj = Project(defaults, ROOT, None)
    hull_p = ROOT / "examples" / "wigley" / "wigley_half.stl"
    if not hull_p.is_file():
        hull_p = ROOT / "examples" / "wigley" / "wigley_half.step"
    prj.load_hull(hull_p, preserve_config=True)
    return prj


def test_cfd_to_fossen_proper_orthogonal_transform() -> None:
    """Verify det(T) == +1 and exact mapping of Studio CFD [-x bow, +y stbd, +z up] -> Fossen [+x fwd, +y stbd, +z down]."""
    assert np.allclose(fossen.T_CFD_TO_FOSSEN.T @ fossen.T_CFD_TO_FOSSEN, np.eye(3))
    assert math.isclose(float(np.linalg.det(fossen.T_CFD_TO_FOSSEN)), 1.0, abs_tol=1e-14)

    # Bow point [-1.5, 0, 0] in CFD -> [+1.5, 0, 0] in Fossen
    assert np.allclose(fossen.cfd_vec_to_fossen([-1.5, 0.0, 0.0]), [1.5, 0.0, 0.0])
    # Drag [+12.5 N, 0, 0] in CFD -> [-12.5 N, 0, 0] in Fossen
    assert np.allclose(fossen.cfd_vec_to_fossen([12.5, 0.0, 0.0]), [-12.5, 0.0, 0.0])
    # Starboard +10 deg static drift in CFD tank: inflow [+U, 0, 0] hits port side (+Fy_cfd) -> body sway Y > 0 while v < 0
    R_att = hydrostatics.attitude_matrix(0.0, 0.0, 10.0)
    f_body = fossen.cfd_vec_to_fossen([4.0, 15.0, 0.0], R_att)
    assert f_body[1] > 0.0


def test_fossen_6dof_4dof_3dof_matrix_properties(wigley_project: Project) -> None:
    """Verify M_RB > 0, M_A(0) > 0, M_A(we) > 0, skew-symmetry C(nu) = -C(nu)^T, and dissipative passivity nu^T D_L nu >= 0."""
    res = fossen.extract_fossen_model(wigley_project)
    assert res["available"] is True
    assert len(res["stations"]) == 41

    m6 = res["matrices_6dof"]
    M_RB = np.asarray(m6["M_RB"], dtype=float)
    M_A0 = np.asarray(m6["M_A_zero_freq"], dtype=float)
    M_Awe = np.asarray(m6["M_A_wave_freq"], dtype=float)
    D_L = np.asarray(m6["D_L"], dtype=float)
    G = np.asarray(m6["G"], dtype=float)

    # 1. Exact symmetry & strict positive-definiteness of inertia matrices
    for name, mat in (("M_RB", M_RB), ("M_A0", M_A0), ("M_Awe", M_Awe), ("M_tot", M_RB + M_A0)):
        assert np.allclose(mat, mat.T, atol=1e-9), f"{name} is not symmetric"
        eigs = np.linalg.eigvalsh(mat)
        assert np.all(eigs > 0.0), f"{name} is not strictly positive-definite: min eig={eigs.min()}"

    # Heave-roll-pitch hydrostatic restoring block [2,3,4] must be symmetric positive-definite
    G_hrp = G[np.ix_([2, 3, 4], [2, 3, 4])]
    assert np.allclose(G_hrp, G_hrp.T, atol=1e-9)
    assert np.all(np.linalg.eigvalsh(G_hrp) > 0.0)

    # 2. Exact skew-symmetry & zero work of C_RB(nu) and C_A(nu) across 50 random 6-DOF velocities
    rng = np.random.default_rng(42)
    for _ in range(50):
        nu = rng.normal(scale=[2.0, 0.8, 0.5, 0.4, 0.3, 0.35], size=6)
        C_rb = fossen.m2c(M_RB, nu)
        C_a = fossen.m2c(M_A0, nu)
        assert np.allclose(C_rb + C_rb.T, 0.0, atol=1e-12)
        assert np.allclose(C_a + C_a.T, 0.0, atol=1e-12)
        assert abs(float(nu @ (C_rb + C_a) @ nu)) < 1e-11

        # 3. Strict dissipative passivity of linear damping D_L
        power_diss = float(nu @ D_L @ nu)
        assert power_diss >= -1e-10, f"D_L violated passivity: nu^T D_L nu = {power_diss}"

    # 4. Verify IMO MSC.137(76) Turning Circle & Zig-Zag trajectories are finite and physically plausible
    imo = res["imo_maneuvers"]
    tc = imo["turning_35"]
    assert 1.0 < tc["advance_over_L"] < 8.0
    assert 1.2 < tc["tactical_diameter_over_L"] < 10.0
    assert len(tc["x_over_L"]) >= 25
    assert imo["zigzag_10_10"]["overshoot_1_deg"] >= 0.0
    assert imo["zigzag_20_20"]["overshoot_1_deg"] >= 0.0


def test_steady_drift_and_rotating_arm_study_support(wigley_project: Project, tmp_path: Path) -> None:
    """Verify 100% steady-state Static-Drift (beta) and Rotating-Arm MRF (r') studies enforce Full Domain and calibrate Fossen."""
    cfg = wigley_project.to_cfg()
    rows = [
        {"label": "Drift 4 deg", "speed": 1.452, "drift_deg": 4.0, "yaw_rate_r_prime": 0.0},
        {"label": "Drift 8 deg", "speed": 1.452, "drift_deg": 8.0, "yaw_rate_r_prime": 0.0},
        {"label": "RotArm r'=0.20", "speed": 1.452, "drift_deg": 0.0, "yaw_rate_r_prime": 0.20},
    ]
    st = studies.new_study(cfg, "Steady Maneuvering ID", "table", "single", rows, unit="m/s")
    c_drift = studies.design_cfg(st, st["designs"][0])
    c_rot = studies.design_cfg(st, st["designs"][2])

    assert c_drift["hull"]["drift_deg"] == 4.0
    assert c_drift["domain"]["symmetry"] == "full"
    assert tank.resolve_symmetry(c_drift)[0] == "full"

    assert c_rot["maneuvering"]["yaw_rate_r_prime"] == 0.20
    assert c_rot["domain"]["symmetry"] == "full"
    assert tank.resolve_symmetry(c_rot)[0] == "full"

    # Mock solved steady drift & rotating-arm post results and verify automatic Tier-2 ingestion
    work_dir = tmp_path / "wigley_run"
    st_dir = studies.study_root(work_dir) / "steady_id"
    L_m, U_m, rho_m = float(wigley_project.L), float(wigley_project.speed_ms), float(wigley_project.rho)
    qf = 0.5 * rho_m * (L_m ** 2) * (U_m ** 2)
    qm = 0.5 * rho_m * (L_m ** 3) * (U_m ** 2)

    for idx, beta_deg in enumerate((4.0, 8.0), start=1):
        d_folder = st_dir / f"0{idx}_drift"
        (d_folder / "hydro").mkdir(parents=True)
        (d_folder / "post").mkdir(parents=True)
        R_att = hydrostatics.attitude_matrix(0.0, 0.0, beta_deg)
        (d_folder / "hydro" / "hull_params.json").write_text(
            json.dumps({"baseline_adjustment": {"drift_deg": beta_deg, "attitude_matrix_3x3": R_att.tolist()}}),
            encoding="utf-8",
        )
        vp = -math.sin(math.radians(beta_deg))
        # Target body forces: Y' = -0.018 * v' - 0.09 * v'^3, N' = -0.0085 * v'
        Y_b = (-0.018 * vp - 0.09 * (vp ** 3)) * qf
        N_b = (-0.0085 * vp) * qm
        F_cfd = R_att @ (fossen.T_CFD_TO_FOSSEN @ np.array([-4.2, Y_b, 0.0]))
        M_cfd = R_att @ (fossen.T_CFD_TO_FOSSEN @ np.array([0.0, 0.0, N_b]))
        (d_folder / "post" / "resistance_results.json").write_text(
            json.dumps({
                "symmetry": {"domain": "full", "force_factor": 1.0},
                "hydrostatics": {"LWL": L_m, "VOLM": float(wigley_project.hyd.VOLM)},
                "speed": {"V": U_m},
                "fluids": {"water": {"rho": rho_m}},
                "fluent": {"F_water_6dof_about_co": {"F_cfd_N": F_cfd.tolist(), "M_cfd_Nm": M_cfd.tolist()}},
            }),
            encoding="utf-8",
        )

    drift_pts, _rot_pts = fossen._collect_steady_maneuvering_cfd_points(work_dir)
    assert len(drift_pts) == 2
    assert drift_pts[0]["v_prime"] < 0.0
    assert drift_pts[0]["Y_prime"] > 0.0


def test_python_6dof_simulator_bundle_export_and_execution(wigley_project: Project, tmp_path: Path) -> None:
    """Export standalone Python simulator (.py, .npz, .json, .yaml), run CLI in subprocess, and import FossenVessel6DOF."""
    res = fossen.extract_fossen_model(wigley_project)
    out_d = tmp_path / "fossen_python"
    files = fossen.export_fossen_bundle(res, out_d)

    py_path = Path(files["python_sim"])
    m_path = Path(files["matlab_mss"])
    npz_path = Path(files["npz"])
    json_path = Path(files["json"])
    yaml_path = Path(files["yaml"])

    assert py_path.is_file()
    assert m_path.is_file()
    m_txt = m_path.read_text(encoding="utf-8")
    assert "function [xdot, forces] =" in m_txt
    assert "nu_c_dot" in m_txt and "M_A*nu_c_dot" in m_txt
    assert npz_path.is_file()
    assert json_path.is_file()
    assert yaml_path.is_file()

    # 1. Execute standalone Python script as a subprocess
    proc = subprocess.run([sys.executable, str(py_path)], capture_output=True, text=True, timeout=30, check=True)
    assert "[Fossen 6-DOF Python Simulator]" in proc.stdout
    assert "Tactical Diameter=" in proc.stdout
    assert "Full-Astern Crash-Stop" in proc.stdout
    assert "ILOS + PID Autopilot" in proc.stdout

    # 2. Dynamically import FossenVessel6DOF and verify 6-DOF RK4 stepping, 4Q Crash-Stop & ILOS Waypoint Mission
    spec = importlib.util.spec_from_file_location("exported_fossen_sim", str(py_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    vessel = mod.FossenVessel6DOF(use_wave_freq_added_mass=True)
    sim = vessel.simulate_turning_circle(delta_deg=25.0, t_end=15.0)
    assert np.all(np.isfinite(sim["eta"]))
    assert np.all(np.isfinite(sim["nu"]))
    assert float(np.degrees(sim["eta"][-1, 5])) > 5.0  # Positive starboard heading change for +25 deg helm!

    cs_sim = vessel.simulate_crash_stop(astern_rpm_ratio=0.75)
    assert cs_sim["nu"][-1, 0] <= 0.05
    assert 0.5 < float(cs_sim["track_reach_over_L"]) < 20.0

    ap_sim = vessel.simulate_waypoint_mission()
    assert len(ap_sim["t"]) > 10
    assert float(np.sqrt(np.mean((ap_sim["cross_track_m"] / vessel.L_WL) ** 2))) < 1.2

    # 3. Verify .npz matrix + seakeeping archive round-trip
    with np.load(str(npz_path)) as npz:
        assert npz["M_RB_6x6"].shape == (6, 6)
        assert npz["M_A_zero_6x6"].shape == (6, 6)
        assert npz["M_RB_3x3"].shape == (3, 3)
        assert len(npz["stations_x_b_m"]) == 41
        assert len(npz["seakeeping_lam_over_L"]) >= 20
        assert len(npz["polar_limiting_Hs_m"]) == 24


def test_wageningen_4quadrant_and_crash_stop_modes(wigley_project: Project) -> None:
    """Verify nonsingular 4-quadrant thrust/torque, prime-mover stopping ordering, and single- vs. twin-screw walk."""
    res = fossen.extract_fossen_model(wigley_project)
    act = res["actuators"]

    # Nonsingular at exact dead-stop (u=0, n=0) and locked-shaft (n=0, u>0)
    t_zero, q_zero, _ = fossen.wageningen_4quadrant_thrust_torque(
        0.0, 0.0, act["D_m"], res["metadata"]["rho_kg_m3"], act["w_wake"], act["KT_poly"], act["KQ_poly"]
    )
    assert t_zero == 0.0 and q_zero == 0.0

    t_lock, q_lock, bp_lock = fossen.wageningen_4quadrant_thrust_torque(
        1.2, 0.0, act["D_m"], res["metadata"]["rho_kg_m3"], act["w_wake"], act["KT_poly"], act["KQ_poly"]
    )
    assert t_lock < 0.0  # Locked propeller drags hull aft
    assert q_lock < 0.0  # Windmilling turbine torque tends to spin shaft ahead
    assert math.isclose(bp_lock, 90.0, abs_tol=1e-4)

    # Quadrant 2 (u > 0, n < 0): strong astern braking thrust
    t_q2, _q_q2, bp_q2 = fossen.wageningen_4quadrant_thrust_torque(
        1.2, -0.75 * act["n0_rps"], act["D_m"], res["metadata"]["rho_kg_m3"], act["w_wake"], act["KT_poly"], act["KQ_poly"]
    )
    assert t_q2 < 0.0
    assert 90.0 < bp_q2 < 180.0

    cs_diesel = fossen.simulate_crash_stop(res, machinery_mode="diesel_2stroke")
    cs_elec = fossen.simulate_crash_stop(res, machinery_mode="electric_geared")
    cs_cpp = fossen.simulate_crash_stop(res, machinery_mode="cpp_slew")

    assert cs_diesel["track_reach_over_L"] > cs_elec["track_reach_over_L"] > cs_cpp["track_reach_over_L"] > 0.5
    assert cs_diesel["track_reach_pass"] is True
    assert min(cs_diesel["n_rpm"]) < -1.0
    assert abs(cs_diesel["lateral_deviation_over_L"]) > 1e-3
    assert cs_diesel["final_heading_deg"] > 0.5  # Right-handed single screw backing -> starboard bow sheer!

    # Counter-rotating twin screw cancels paddle-wheel walk
    res_twin = json.loads(json.dumps(res))
    res_twin["actuators"]["n_propellers"] = 2
    cs_twin = fossen.simulate_crash_stop(res_twin, machinery_mode="electric_geared")
    assert abs(cs_twin["lateral_deviation_over_L"]) < 1e-6


def test_ilos_autopilot_and_stf_seakeeping_360(wigley_project: Project) -> None:
    """Verify Fossen ILOS + PID cross-current crab compensation and STF 6-DOF seakeeping RAOs & 360 polars."""
    res = fossen.extract_fossen_model(
        wigley_project,
        seakeeping_criteria="nordforsk_merchant",
        seakeeping_Hs_m=2.5,
        seakeeping_Tp_s=9.0,
        current_speed_kn=1.2,
        current_dir_deg=90.0,
    )
    ap = res["autopilot"]
    assert ap["metrics"]["cross_track_rms_L"] < 1.0
    assert abs(ap["metrics"]["mean_crab_angle_deg"]) > 0.2
    assert len(ap["replay_3d"]["t_s"]) >= 25
    assert len(ap["replay_3d"]["waypoints_m"]) >= 4

    # Custom waypoints mission
    ap_custom = fossen.simulate_autopilot_mission(
        res,
        mission_id="custom",
        waypoints_over_L=[[0.0, 0.0], [5.0, 0.0], [10.0, 2.5]],
        current_speed_kn=0.5,
    )
    assert ap_custom["metrics"]["waypoints_completed"] >= 1

    # STF 6-DOF Seakeeping verification: Beam-sea roll > Head-sea roll; Stricter offshore criteria <= merchant operability
    sk_merch = res["seakeeping"]
    assert sk_merch["available"] is True
    assert 0.0 <= sk_merch["operability_index_pct"] <= 100.0
    assert len(sk_merch["polar_360"]["headings_deg"]) == 24
    assert sk_merch["design_point"]["roll_rms_deg"] == 0.0  # Pure 180 deg head seas -> zero linear roll!
    assert sk_merch["design_point"]["pitch_rms_deg"] > 0.1

    from hullres import seakeeping as sk_mod

    f_ship = fossen._scale_fossen_to_full_ship_for_seakeeping(res)
    sk_beam = sk_mod.evaluate_seakeeping_360(f_ship, criteria_id="nordforsk_merchant", Hs_m=2.5, Tp_s=9.0, active_heading_deg=90.0)
    assert sk_beam["design_point"]["roll_rms_deg"] > 0.5  # Strong beam-sea roll!

    sk_offshore = sk_mod.evaluate_seakeeping_360(f_ship, criteria_id="offshore_cruise", Hs_m=2.5, Tp_s=9.0, active_heading_deg=180.0)
    assert sk_offshore["operability_index_pct"] <= sk_merch["operability_index_pct"]

