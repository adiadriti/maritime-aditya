"""
test_swarm_dynamics_seakeep_audit.py — Comprehensive Naval Hydrodynamics, Matrix Algebra,
Ocean-Current Galilean Invariance, MMG Rudder-Propulsor Interaction, 4-Quadrant Crash-Stop,
ILOS Autopilot, and STF 6-DOF Strip-Theory Seakeeping Audit Suite.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hullres import fossen, hydrostatics, motion_dfbi, seakeeping, studies
from hullres_gui.state import Project, _load_default_config

ROOT = Path(__file__).resolve().parents[1]


def _make_wigley_project() -> Project:
    defaults = _load_default_config(ROOT)
    prj = Project(defaults, ROOT, None)
    hull_p = ROOT / "examples" / "wigley" / "wigley_half.stl"
    if not hull_p.is_file():
        hull_p = ROOT / "examples" / "wigley" / "wigley_half.step"
    prj.load_hull(hull_p, preserve_config=True)
    return prj


@pytest.fixture(scope="module")
def wigley_project() -> Project:
    return _make_wigley_project()


def test_fossen_matrices_symmetry_spd_skew_and_nonlinear_passivity() -> None:
    """Verify M_RB > 0, M_A > 0, skew C_RB & C_A, and unconditional passivity nu_r^T D(nu_r) nu_r > 0 across 6/4/3-DOF."""
    prj = _make_wigley_project()
    prj.cfg.setdefault("hull", {})["scale_ratio"] = 25.0
    for mode in ("active", "ship"):
        res = fossen.extract_fossen_model(prj, scale_mode=mode)
        assert res["available"] is True

        m6 = res["matrices_6dof"]
        M_RB = np.asarray(m6["M_RB"], dtype=float)
        M_A0 = np.asarray(m6["M_A_zero_freq"], dtype=float)
        M_Awe = np.asarray(m6["M_A_wave_freq"], dtype=float)
        D_L = np.asarray(m6["D_L"], dtype=float)

        # 6-DOF, 4-DOF, and 3-DOF strict symmetry & positive-definiteness
        for sub_idx in ([0, 1, 2, 3, 4, 5], [0, 1, 3, 5], [0, 1, 5]):
            for mat in (M_RB, M_A0, M_Awe, M_RB + M_A0):
                m_sub = fossen.reduce_matrix(mat, sub_idx)
                assert np.allclose(m_sub, m_sub.T, atol=1e-8)
                assert np.all(np.linalg.eigvalsh(m_sub) > 0.0)

            d_sub = fossen.reduce_matrix(D_L, sub_idx)
            d_sym = 0.5 * (d_sub + d_sub.T)
            assert np.all(np.linalg.eigvalsh(d_sym) > 0.0), f"Non-passive linear D_L in mode={mode}, idx={sub_idx}"

        # Unconditional nonlinear passivity nu_r^T (D_L @ nu_r + d_NL(nu_r)) > 0 across 200 random extreme 6-DOF states
        nl = res["nonlinear"]
        stations = res["stations"]
        rho = float(res["metadata"]["rho_kg_m3"])
        L = float(res["metadata"]["L_wl_m"])
        T = float(res["metadata"]["T_m"])
        xs = np.array([float(s["x_b_m"]) for s in stations], dtype=float)
        t_cd = np.array([float(s["T_m"]) * float(s["cd_2d"]) * float(nl["crossflow_scale"]) for s in stations], dtype=float)
        dx = np.zeros_like(xs)
        dx[1:-1] = 0.5 * (xs[2:] - xs[:-2])
        dx[0] = 0.5 * (xs[1] - xs[0])
        dx[-1] = 0.5 * (xs[-1] - xs[-2])
        w_strip = 0.5 * rho * t_cd * dx
        xw_strip = xs * w_strip
        z_cf = 0.42 * T
        k_pp = float(nl["roll_quad_K_pp"])
        d1, d2, d3 = -float(nl["surge"]["X_u"]), -float(nl["surge"]["X_uu"]), -float(nl["surge"]["X_uuu"])
        c_xi = 0.045 * rho * L * T

        rng = np.random.default_rng(2026)
        for _ in range(200):
            nu_r = rng.normal(scale=[4.0, 2.5, 1.2, 1.5, 0.8, 1.1], size=6)
            C_rb = fossen.m2c(M_RB, nu_r)
            C_a = fossen.m2c(M_A0, nu_r)
            assert np.allclose(C_rb, -C_rb.T, atol=1e-11)
            assert np.allclose(C_a, -C_a.T, atol=1e-11)

            dl_vec = D_L @ nu_r
            ur = float(nu_r[0])
            dl_vec[0] = d1 * ur + d2 * abs(ur) * ur + d3 * (ur ** 3)
            v_loc = nu_r[1] + xs * nu_r[5] - z_cf * nu_r[3]
            av_v = np.abs(v_loc) * v_loc
            Y_cf = -float(np.dot(w_strip, av_v))
            N_cf = -float(np.dot(xw_strip, av_v))
            K_cf = -z_cf * Y_cf + k_pp * abs(nu_r[3]) * nu_r[3]
            x_cf = c_xi * ur * ((nu_r[1] ** 2 + (0.25 * L * nu_r[5]) ** 2) / math.sqrt(ur * ur + nu_r[1] ** 2 + 1e-6))
            d_nl = np.array([x_cf, -Y_cf, 0.0, -K_cf, 0.0, -N_cf], dtype=float)

            diss_total = float(nu_r @ (dl_vec + d_nl))
            assert diss_total > 0.0, f"Total damping violated passivity: {diss_total}"


def test_ocean_current_kinematics_theorem_8_1_and_galilean_invariance(
    wigley_project: Project, tmp_path: Path
) -> None:
    """Verify Fossen (2011, Ch. 8) relative-velocity current kinematics, Munk-moment zeroing, and 6-DOF Galilean invariance."""
    res = fossen.extract_fossen_model(wigley_project)
    M_RB = np.asarray(res["matrices_6dof"]["M_RB"], dtype=float)
    M_A0 = np.asarray(res["matrices_6dof"]["M_A_zero_freq"], dtype=float)

    # 1. Fossen Property / Theorem 8.1 algebraic equivalence across random 6-DOF states & ocean currents
    rng = np.random.default_rng(99)
    for _ in range(50):
        phi, theta, psi = rng.uniform(-0.35, 0.35, size=3)
        nu = rng.normal(scale=[2.0, 0.9, 0.4, 0.3, 0.25, 0.4], size=6)
        nu_dot = rng.normal(scale=0.5, size=6)
        vc_ned = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), 0.0], dtype=float)

        nu_c, nu_r, nu_c_dot = fossen.ocean_current_kinematics(phi, theta, psi, nu, vc_ned)
        lhs_ground = M_RB @ nu_dot + fossen.m2c(M_RB, nu) @ nu
        rhs_rel = M_RB @ (nu_dot - nu_c_dot) + fossen.m2c(M_RB, nu_r) @ nu_r
        assert np.allclose(lhs_ground, rhs_rel, atol=1e-9, rtol=1e-9)

        # Free-drifting vessel at nu == nu_c must experience strictly ZERO hydrodynamic Munk moment
        _, nu_r_drift, _ = fossen.ocean_current_kinematics(phi, theta, psi, nu_c, vc_ned)
        assert np.allclose(nu_r_drift, 0.0, atol=1e-13)
        assert np.allclose(fossen.m2c(M_A0, nu_r_drift) @ nu_r_drift, 0.0, atol=1e-13)

    # 2. Exact 6-DOF RK4 Galilean invariance in exported FossenVessel6DOF
    py_file = fossen.export_fossen_python_sim(res, tmp_path / "galilean_vessel_6dof.py")
    spec = importlib.util.spec_from_file_location("galilean_vessel_6dof", str(py_file))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    vessel = mod.FossenVessel6DOF()
    vc_ned = np.array([0.45, -0.35, 0.0], dtype=float)
    sim_calm = vessel.simulate_turning_circle(delta_deg=30.0, t_end=8.0)
    sim_curr = vessel.simulate_turning_circle(delta_deg=30.0, t_end=8.0, v_c_ned=vc_ned)

    t_col = sim_calm["t"][:, None]
    expected_pos = sim_calm["eta"][:, :3] + t_col * vc_ned[None, :]
    assert np.allclose(sim_curr["eta"][:, :3], expected_pos, atol=1e-8)
    assert np.allclose(sim_curr["eta"][:, 3:6], sim_calm["eta"][:, 3:6], atol=1e-9)


def test_mmg_interaction_roll_yaw_heel_solas_scaling_and_cfd_regressions(
    wigley_project: Project, tmp_path: Path
) -> None:
    """Verify MMG parameters, SOLAS Froude steering-rate scaling, outward steady turn heel, and 3-pt CFD regressions."""
    prj = _make_wigley_project()
    prj.cfg.setdefault("hull", {})["scale_ratio"] = 36.0  # sqrt(36) = 6.0 exact Froude time ratio

    res_mod = fossen.extract_fossen_model(prj, scale_mode="model")
    res_ship = fossen.extract_fossen_model(prj, scale_mode="ship")

    # SOLAS II-1 Reg. 29.3.2: 65/28 = 2.3214 deg/s at ship scale, multiplied by sqrt(36) = 6 at model scale
    rate_ship = float(res_ship["actuators"]["delta_rate_max_deg_s"])
    rate_mod = float(res_mod["actuators"]["delta_rate_max_deg_s"])
    assert math.isclose(rate_ship, 65.0 / 28.0, rel_tol=2e-3)
    assert math.isclose(rate_mod, 6.0 * (65.0 / 28.0), rel_tol=2e-3)
    assert math.isclose(res_mod["imo_maneuvers"]["L_over_V_ship_s"], res_ship["imo_maneuvers"]["L_over_V_ship_s"], rel_tol=1e-3)

    # MMG interaction parameters & nonlinear SNAME derivatives
    act = res_ship["actuators"]
    for key in ("t_R", "a_H", "x_H_m", "x_H_prime", "w_R", "epsilon_wake", "kappa_slip", "gamma_R"):
        assert key in act and math.isfinite(float(act[key]))
    assert 0.10 <= act["t_R"] <= 0.35
    assert 0.30 <= act["gamma_R"] <= 0.60

    nl = res_ship["nonlinear"]
    for k_nl in ("Y_vv_prime", "Y_vr_prime", "N_vv_prime", "N_vvr_prime", "Y_rr_prime", "N_rr_prime", "K_v_prime", "K_r_prime"):
        assert k_nl in nl and math.isfinite(float(nl[k_nl]))
    assert nl["Y_vv_prime"] < 0.0
    assert nl["Y_vr_prime"] < 0.0
    assert nl["N_vvr_prime"] < 0.0
    assert nl["N_rr_prime"] < 0.0

    # Roll-yaw coupling: raising KG above center of lateral resistance produces outward port heel (phi < 0) in starboard turn
    prj_high_kg = _make_wigley_project()
    prj_high_kg.cfg.setdefault("stability", {})["kg"] = 0.95 * float(prj_high_kg.hyd.T)
    res_hkg = fossen.extract_fossen_model(prj_high_kg)
    assert res_hkg["imo_maneuvers"]["turning_35"]["steady_heel_deg"] < -0.05

    # Multi-point Static-Drift (3 angles) + Rotating-Arm MRF (3 rates) regression test
    work_dir = tmp_path / "mrf_id_ws"
    st_dir = work_dir.parent / f"{work_dir.name}_studies" / "maneuver_id"
    L_m, U_m, rho_m = float(wigley_project.L), float(wigley_project.speed_ms), float(wigley_project.rho)
    vol_m = float(wigley_project.hyd.VOLM)
    qf = 0.5 * rho_m * (L_m ** 2) * (U_m ** 2)
    qm = 0.5 * rho_m * (L_m ** 3) * (U_m ** 2)

    for idx, beta_deg in enumerate((3.0, 6.0, 10.0), start=1):
        df = st_dir / f"drift_{idx}"
        (df / "hydro").mkdir(parents=True)
        (df / "post").mkdir(parents=True)
        R_att = hydrostatics.attitude_matrix(0.0, 0.0, beta_deg)
        (df / "hydro" / "hull_params.json").write_text(
            json.dumps({"baseline_adjustment": {"drift_deg": beta_deg, "attitude_matrix_3x3": R_att.tolist()}}),
            encoding="utf-8",
        )
        vp = -math.sin(math.radians(beta_deg))
        Y_b = (-0.016 * vp - 0.085 * (vp ** 3)) * qf
        N_b = (-0.0072 * vp - 0.025 * (vp ** 3)) * qm
        K_b = (+0.00045 * vp) * qm
        F_cfd = R_att @ (fossen.T_CFD_TO_FOSSEN @ np.array([-3.8, Y_b, 0.0]))
        M_cfd = R_att @ (fossen.T_CFD_TO_FOSSEN @ np.array([K_b, 0.0, N_b]))
        (df / "post" / "resistance_results.json").write_text(
            json.dumps({
                "symmetry": {"domain": "full"},
                "hydrostatics": {"LWL": L_m, "VOLM": vol_m},
                "speed": {"V": U_m},
                "fluids": {"water": {"rho": rho_m}},
                "fluent": {"F_water_6dof_about_co": {"F_cfd_N": F_cfd.tolist(), "M_cfd_Nm": M_cfd.tolist()}},
            }),
            encoding="utf-8",
        )

    for idx, rp in enumerate((0.12, 0.24, 0.36), start=1):
        rf = st_dir / f"rot_{idx}"
        (rf / "solver").mkdir(parents=True)
        (rf / "post").mkdir(parents=True)
        (rf / "solver" / "solver_manifest.json").write_text(
            json.dumps({"rotating_arm_mrf": {"r_prime": rp, "centrifugal_buoyancy_removed": True}}),
            encoding="utf-8",
        )
        Y_b = (0.0032 * rp - 0.012 * abs(rp) * rp) * qf
        N_b = (-0.0024 * rp - 0.0085 * abs(rp) * rp) * qm
        K_b = (-0.00012 * rp) * qm
        F_cfd = fossen.T_CFD_TO_FOSSEN @ np.array([-3.9, Y_b, 0.0])
        M_cfd = fossen.T_CFD_TO_FOSSEN @ np.array([K_b, 0.0, N_b])
        (rf / "post" / "resistance_results.json").write_text(
            json.dumps({
                "symmetry": {"domain": "full"},
                "hydrostatics": {"LWL": L_m, "VOLM": vol_m},
                "speed": {"V": U_m},
                "fluids": {"water": {"rho": rho_m}},
                "fluent": {"F_water_6dof_about_co": {"F_cfd_N": F_cfd.tolist(), "M_cfd_Nm": M_cfd.tolist()}},
            }),
            encoding="utf-8",
        )

    class _MockSession:
        def __init__(self, p: Project, wd: Path) -> None:
            self.prj = p
            self._wd = wd
            self.blade_result = None

        def work_dir(self) -> Path:
            return self._wd

    res_cal = fossen.extract_fossen_model(_MockSession(wigley_project, work_dir))
    assert res_cal["provenance"]["drift_cfd_points"] == 3
    assert res_cal["provenance"]["rotary_cfd_points"] == 3
    assert 0.98 <= float(res_cal["provenance"]["drift_r2"]) <= 1.0
    assert 0.98 <= float(res_cal["provenance"]["rotary_r2"]) <= 1.0
    sn_map = {r["symbol"]: r["value"] for r in res_cal["sname_prime"]}
    assert math.isclose(sn_map["Y'_v"], -0.016, abs_tol=5e-4)
    assert math.isclose(sn_map["N'_v"], -0.0072, abs_tol=5e-4)
    assert math.isclose(sn_map["Y'_r"], 0.0032, abs_tol=5e-4)
    assert math.isclose(sn_map["N'_r"], -0.0024, abs_tol=5e-4)
    assert math.isclose(sn_map["N'_|r|r"], -0.0085, abs_tol=5e-4)


def test_wageningen_4quadrant_smoothness_crash_stop_and_ilos_rate_saturation(wigley_project: Project) -> None:
    """Verify 360-deg 4-quadrant continuity across [-pi, pi], crash-stop n_rpm reversal, and ILOS SOLAS rate bounds."""
    res = fossen.extract_fossen_model(wigley_project, scale_mode="ship")
    act = res["actuators"]
    D = float(act["D_m"])
    rho = float(res["metadata"]["rho_kg_m3"])
    w_w = float(act["w_wake"])
    kt_p = act["KT_poly"]
    kq_p = act["KQ_poly"]

    # Dense 721-point sweep around unit circle in (V_A, 0.7*pi*n*D) space: verify C^0/C^1 smoothness & periodic closure
    thetas = np.linspace(-math.pi, math.pi, 721)
    T_vals = []
    Q_vals = []
    V_char = float(res["metadata"]["U0_ms"])
    for th in thetas:
        u_in = (V_char * math.sin(th)) / max(1.0 - w_w, 0.2)
        n_in = (V_char * math.cos(th)) / max(0.7 * math.pi * D, 1e-6)
        t_i, q_i, _ = fossen.wageningen_4quadrant_thrust_torque(u_in, n_in, D, rho, w_w, kt_p, kq_p)
        T_vals.append(t_i)
        Q_vals.append(q_i)
    T_arr = np.asarray(T_vals)
    Q_arr = np.asarray(Q_vals)
    assert np.all(np.isfinite(T_arr)) and np.all(np.isfinite(Q_arr))
    # Periodic match at -pi and +pi
    assert math.isclose(float(T_arr[0]), float(T_arr[-1]), rel_tol=1e-9, abs_tol=1e-6)
    assert math.isclose(float(Q_arr[0]), float(Q_arr[-1]), rel_tol=1e-9, abs_tol=1e-6)
    # No discontinuous jumps anywhere around the 360-deg advance angle circle
    max_step_T = float(np.max(np.abs(np.diff(T_arr)))) / max(float(np.max(np.abs(T_arr))), 1.0)
    assert max_step_T < 0.035

    # Crash-stop n_rpm / pitch_norm checks
    cs_d = fossen.simulate_crash_stop(res, machinery_mode="diesel_2stroke", astern_rpm_ratio=0.75)
    assert min(cs_d["n_rpm"]) < -1.0
    assert min(cs_d["n_rps"]) < -0.02
    cs_cpp = fossen.simulate_crash_stop(res, machinery_mode="cpp_slew", astern_rpm_ratio=0.75)
    assert min(cs_cpp["pitch_norm"]) < -0.5

    # ILOS + PID autopilot under Harbor S-Bend & Williamson MOB: verify SOLAS rudder-rate saturation & convergence
    ap_sbend = fossen.simulate_autopilot_mission(
        res,
        mission_id="harbor_sbend",
        current_speed_kn=1.5,
        current_dir_deg=90.0,
        wind_speed_kn=18.0,
        wind_dir_deg=120.0,
    )
    assert ap_sbend["metrics"]["cross_track_rms_L"] < 0.85

    ap = fossen.simulate_autopilot_mission(
        res,
        mission_id="williamson_mob",
        current_speed_kn=1.5,
        current_dir_deg=90.0,
        wind_speed_kn=18.0,
        wind_dir_deg=120.0,
    )
    t_ap = np.asarray(ap["t_s"], dtype=float)
    d_ap = np.asarray(ap["delta_deg"], dtype=float)
    assert np.max(np.abs(d_ap)) <= float(act["delta_max_deg"]) + 1e-3
    rates = np.abs(np.diff(d_ap) / np.maximum(np.diff(t_ap), 1e-6))
    assert float(np.max(rates)) <= float(act["delta_rate_max_deg_s"]) * 1.05
    assert ap["metrics"]["waypoints_completed"] >= 5


def test_stf_seakeeping_long_wave_contouring_following_seas_ikeda_and_ochi(wigley_project: Project) -> None:
    """Verify STF (1970) long-wave contouring, following-sea low-omega_e regularization, Ikeda roll, Ochi slamming & aliases."""
    res = fossen.extract_fossen_model(wigley_project, scale_mode="ship")
    f_ship = fossen._scale_fossen_to_full_ship_for_seakeeping(res)
    meta = f_ship["metadata"]
    stations = f_ship["stations"]
    M_RB = np.asarray(f_ship["matrices_6dof"]["M_RB"], dtype=float)
    G_mat = np.asarray(f_ship["matrices_6dof"]["G"], dtype=float)
    L_s, B_s, T_s, cb, gm_t, rho_s, g = (
        float(meta["L_wl_m"]),
        float(meta["B_wl_m"]),
        float(meta["T_m"]),
        float(meta["CB"]),
        float(meta["GM_T_m"]),
        float(meta["rho_kg_m3"]),
        float(meta["g_m_s2"]),
    )
    U_s = float(meta["U0_ms"])

    # 1. Long-wave contouring limit (omega -> 0.02 rad/s, lambda/L >> 50) WITH forward speed U > 0:
    # Must satisfy |eta_3| -> 1.0 m/m and |eta_5| / k -> ~1.0 rad/rad without spurious U/omega_e blow-up!
    w_low = np.array([0.015, 0.025, 0.04], dtype=float)
    for hdg in (180.0, 135.0, 0.0):
        rao_lw = seakeeping.compute_stf_raos_for_heading(
            stations, M_RB, G_mat, w_low, U_s, hdg,
            L_ship=L_s, B_ship=B_s, T_ship=T_s, cb=cb, gm_t_ship=gm_t, rho_ship=rho_s, g=g,
        )
        assert np.allclose(np.abs(rao_lw["eta3_c"]), 1.0, rtol=0.06)
        pitch_slope_ratio = np.abs(rao_lw["eta5_c"]) / np.maximum(rao_lw["k"], 1e-12)
        assert np.all(pitch_slope_ratio < 1.35), f"Spurious low-frequency pitch blow-up at hdg={hdg}: {pitch_slope_ratio}"

    # 2. Following-sea zero-encounter-frequency crossing (omega = g / U where omega_e_signed == 0!)
    w_zero_enc = g / max(U_s, 1.0)
    w_follow = np.linspace(0.5 * w_zero_enc, 1.6 * w_zero_enc, 45)
    rao_fol = seakeeping.compute_stf_raos_for_heading(
        stations, M_RB, G_mat, w_follow, U_s, 0.0,
        L_ship=L_s, B_ship=B_s, T_ship=T_s, cb=cb, gm_t_ship=gm_t, rho_ship=rho_s, g=g,
    )
    assert np.min(rao_fol["omega_e_signed"]) < 0.0 < np.max(rao_fol["omega_e_signed"])
    for key in ("eta1_c", "eta2_c", "eta3_c", "eta4_c", "eta5_c", "eta6_c"):
        vals = np.abs(rao_fol[key])
        assert np.all(np.isfinite(vals))
        assert float(np.max(vals)) < 8.0

    # 3. Ikeda forward-speed roll lift damping reduces resonant beam-sea roll peak at higher speed
    w_beam = np.linspace(0.25, 1.8, 80)
    rao_b_zero = seakeeping.compute_stf_raos_for_heading(
        stations, M_RB, G_mat, w_beam, 0.0, 90.0,
        L_ship=L_s, B_ship=B_s, T_ship=T_s, cb=cb, gm_t_ship=gm_t, rho_ship=rho_s, g=g,
    )
    rao_b_fast = seakeeping.compute_stf_raos_for_heading(
        stations, M_RB, G_mat, w_beam, 1.5 * U_s, 90.0,
        L_ship=L_s, B_ship=B_s, T_ship=T_s, cb=cb, gm_t_ship=gm_t, rho_ship=rho_s, g=g,
    )
    assert float(np.max(np.abs(rao_b_fast["eta4_c"]))) < float(np.max(np.abs(rao_b_zero["eta4_c"])))

    # 4. Ochi (1964) slamming, ISO 2631-1 W_f metrics & NATO STANAG 4154 alias resolution
    sk_mild = seakeeping.evaluate_seakeeping_360(f_ship, criteria_id="nato_stanag_4154", Hs_m=1.5, Tp_s=8.5, active_heading_deg=180.0)
    sk_rough = seakeeping.evaluate_seakeeping_360(f_ship, criteria_id="nato_stanag_4154", Hs_m=5.5, Tp_s=9.5, active_heading_deg=180.0)
    assert sk_mild["criteria_id"] == "stanag_4154_naval"
    assert sk_rough["design_point"]["slamming_prob_pct"] > sk_mild["design_point"]["slamming_prob_pct"]
    assert sk_rough["design_point"]["deck_wetness_prob_pct"] > sk_mild["design_point"]["deck_wetness_prob_pct"]
    assert sk_rough["design_point"]["iso2631_wf_acc_ms2"] > sk_mild["design_point"]["iso2631_wf_acc_ms2"]
    assert sk_rough["operability_index_pct"] <= sk_mild["operability_index_pct"]


def test_dfbi_2dof_distinct_principal_inertias() -> None:
    """Verify motion_dfbi.dfbi_parameters computes distinct physical roll Ixx, pitch Iyy, and yaw Izz inertias."""
    cfg = _load_default_config(ROOT)
    cfg["solver"]["motion"] = "dfbi_2dof"
    params = {
        "hydrostatics": {"LWL": 3.0, "BWL": 0.30, "T": 0.1875, "VOLM": 0.075, "LCB": 0.0},
        "speed": {"V": 1.45},
        "fluids": {"water": {"rho": 998.2}},
        "symmetry": {"force_factor": 2.0},
    }
    dp = motion_dfbi.dfbi_parameters(cfg, params)
    assert dp["ixx_kg_m2"] > 0.0
    assert dp["iyy_kg_m2"] > dp["ixx_kg_m2"]  # LWL >> BWL -> pitch inertia >> roll inertia!
    assert math.isclose(dp["iyy_kg_m2"], dp["izz_kg_m2"], rel_tol=1e-9)


def _build_dtmb5415_combatant_stl(out_stl: Path) -> Path:
    """Build a watertight 142.0 m x 19.06 m x 6.15 m (CB ~ 0.506) DTMB 5415 combatant STL with z=0 waterline."""
    import trimesh

    L, B, T, fb = 142.0, 19.06, 6.15, 6.50
    nx, nz = 65, 29
    xs = np.linspace(-0.5 * L, 0.5 * L, nx)
    zs = np.linspace(-T, fb, nz)

    verts = []
    # Port (-y) and Starboard (+y) hull skins
    for x in xs:
        xi = min(abs(2.0 * x / L), 1.0)
        fx = max(1.0 - (xi ** 2.50), 0.0)
        for z in zs:
            if z <= 0.0:
                zeta = min(max(-z / T, 0.0), 1.0)
                fz = max(1.0 - (zeta ** 2.43), 0.0)
            else:
                # Subtle naval combatant flare above design waterline
                fz = 1.0 + 0.08 * (z / fb) * (xi ** 1.4)
            y_half = 0.5 * B * fx * fz
            verts.append([x, y_half, z])
            verts.append([x, -y_half, z])

    faces = []
    for i in range(nx - 1):
        for j in range(nz - 1):
            p00_s = 2 * (i * nz + j)
            p01_s = 2 * (i * nz + (j + 1))
            p10_s = 2 * ((i + 1) * nz + j)
            p11_s = 2 * ((i + 1) * nz + (j + 1))
            # Starboard skin (+y outward)
            faces.append([p00_s, p10_s, p11_s])
            faces.append([p00_s, p11_s, p01_s])
            # Port skin (-y outward)
            p00_p, p01_p, p10_p, p11_p = p00_s + 1, p01_s + 1, p10_s + 1, p11_s + 1
            faces.append([p00_p, p11_p, p10_p])
            faces.append([p00_p, p01_p, p11_p])

        # Keel seam (j = 0) & Deck cap (j = nz - 1)
        k0_s, k1_s = 2 * (i * nz), 2 * ((i + 1) * nz)
        faces.append([k0_s, k0_s + 1, k1_s + 1])
        faces.append([k0_s, k1_s + 1, k1_s])

        d0_s, d1_s = 2 * (i * nz + (nz - 1)), 2 * ((i + 1) * nz + (nz - 1))
        faces.append([d0_s, d1_s, d1_s + 1])
        faces.append([d0_s, d1_s + 1, d0_s + 1])

    # Close stern (i = 0) and bow (i = nx - 1) endcaps
    for i_end, flip in ((0, True), (nx - 1, False)):
        for j in range(nz - 1):
            a_s = 2 * (i_end * nz + j)
            b_s = 2 * (i_end * nz + (j + 1))
            if flip:
                faces.append([a_s, b_s, b_s + 1])
                faces.append([a_s, b_s + 1, a_s + 1])
            else:
                faces.append([a_s, b_s + 1, b_s])
                faces.append([a_s, a_s + 1, b_s + 1])

    mesh = trimesh.Trimesh(vertices=np.asarray(verts, dtype=float), faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(mesh)
    mesh.export(str(out_stl))
    return out_stl


def test_cpp_crash_stop_solas_servo_slew_and_pitch_reversal(wigley_project: Project) -> None:
    """Verify CPP crash-stop SOLAS hydraulic slew time, ahead/astern pitch reversal, and C^1 pitch_norm continuity."""
    res = fossen.extract_fossen_model(wigley_project, scale_mode="ship")
    act = res["actuators"]
    D = float(act["D_m"])
    rho = float(res["metadata"]["rho_kg_m3"])
    U0 = float(res["metadata"]["U0_ms"])
    n0 = float(act["n0_rps"])

    # Verify C^1 smoothness across pitch_norm = 1.0 (no jump at |pitch_norm - 1.0| = 1e-4)
    p_sweep = np.linspace(0.75, 1.25, 201)
    t_sweep = np.array(
        [
            fossen.wageningen_4quadrant_thrust_torque(
                U0, n0, D, rho, float(act["w_wake"]), act["KT_poly"], act["KQ_poly"], pitch_norm=float(pv)
            )[0]
            for pv in p_sweep
        ]
    )
    assert np.all(np.diff(t_sweep) > 0.0)  # Strictly monotonic thrust vs blade pitch ratio
    max_jump = float(np.max(np.abs(np.diff(t_sweep)))) / max(float(np.ptp(t_sweep)), 1.0)
    assert max_jump < 0.02

    # Faster SOLAS servo reversal (10 s vs 24 s) must reverse thrust sooner and shorten track reach
    cs_fast = fossen.simulate_crash_stop(
        res,
        machinery_mode="cpp_slew",
        cpp_slew_time_s=10.0,
        cpp_ahead_pitch_deg=0.0,
        cpp_astern_pitch_deg=-26.0,
    )
    cs_slow = fossen.simulate_crash_stop(
        res,
        machinery_mode="cpp_slew",
        cpp_slew_time_s=24.0,
        cpp_ahead_pitch_deg=0.0,
        cpp_astern_pitch_deg=-26.0,
    )
    assert cs_fast["shaft_reversal_time_s"] < cs_slow["shaft_reversal_time_s"]
    assert cs_fast["track_reach_over_L"] < cs_slow["track_reach_over_L"]
    assert math.isclose(cs_fast["cpp_pitch_deg"][0], 0.0, abs_tol=1e-3)
    assert math.isclose(min(cs_fast["cpp_pitch_deg"]), -26.0, abs_tol=0.25)
    assert cs_fast["replay_3d"]["cpp_pitch_deg"] == cs_fast["cpp_pitch_deg"]
    assert [f["cpp_pitch_deg"] for f in cs_fast["replay_3d"]["frames"]] == cs_fast["cpp_pitch_deg"]

    # Deeper astern blade pitch (-28 deg vs -15 deg) must produce stronger astern braking & shorter stop distance
    cs_deep = fossen.simulate_crash_stop(
        res,
        machinery_mode="cpp_slew",
        cpp_slew_time_s=15.0,
        cpp_ahead_pitch_deg=0.0,
        cpp_astern_pitch_deg=-28.0,
    )
    cs_mild = fossen.simulate_crash_stop(
        res,
        machinery_mode="cpp_slew",
        cpp_slew_time_s=15.0,
        cpp_ahead_pitch_deg=0.0,
        cpp_astern_pitch_deg=-15.0,
    )
    assert cs_deep["peak_astern_thrust_N"] < cs_mild["peak_astern_thrust_N"] < 0.0
    assert cs_deep["track_reach_over_L"] < cs_mild["track_reach_over_L"]


def test_cpp_ilos_autopilot_combinator_vs_pto_constant_rpm() -> None:
    """Verify simulate_ilos_autopilot CPP pitch scheduling in combinator vs pto_constant_rpm modes."""
    prj = _make_wigley_project()
    prj.cfg.setdefault("hull", {})["scale_ratio"] = 35.0
    res = fossen.extract_fossen_model(prj, scale_mode="ship")
    n0 = float(res["actuators"]["n0_rps"])

    ap_pto = fossen.simulate_ilos_autopilot(
        res,
        mission_id="harbor_sbend",
        current_speed_kn=1.4,
        current_dir_deg=90.0,
        wind_speed_kn=18.0,
        wind_dir_deg=150.0,
        propulsor_kind="cpp",
        cpp_mode="pto_constant_rpm",
    )
    ap_comb = fossen.simulate_ilos_autopilot(
        res,
        mission_id="harbor_sbend",
        current_speed_kn=1.4,
        current_dir_deg=90.0,
        wind_speed_kn=18.0,
        wind_dir_deg=150.0,
        propulsor_kind="cpp",
        cpp_mode="combinator",
    )
    ap_fpp = fossen.simulate_ilos_autopilot(
        res,
        mission_id="harbor_sbend",
        current_speed_kn=1.4,
        current_dir_deg=90.0,
        wind_speed_kn=18.0,
        wind_dir_deg=150.0,
        propulsor_kind="fpp",
    )

    assert ap_pto["cpp_active"] is True and ap_pto["cpp_mode"] == "pto_constant_rpm"
    assert ap_comb["cpp_active"] is True and ap_comb["cpp_mode"] == "combinator"
    assert ap_fpp["cpp_active"] is False

    # PTO mode locks shaft RPM strictly constant at n0 while governing thrust via CPP blade pitch Delta_phi
    assert np.allclose(np.asarray(ap_pto["n_rps"], dtype=float), n0, rtol=1e-4, atol=1e-4)
    assert float(np.ptp(ap_pto["cpp_pitch_deg"])) > 0.40

    # Combinator mode co-modulates BOTH shaft RPM and CPP blade pitch smoothly
    assert float(np.ptp(ap_comb["n_rps"])) > 1e-3
    assert float(np.ptp(ap_comb["cpp_pitch_deg"])) > 0.15
    assert float(np.ptp(ap_pto["cpp_pitch_deg"])) > float(np.ptp(ap_comb["cpp_pitch_deg"]))

    # FPP keeps zero CPP pitch offset
    assert np.allclose(np.asarray(ap_fpp["cpp_pitch_deg"], dtype=float), 0.0, atol=1e-9)

    # Verify trajectory & 3D Sea-Trial Replay frames expose live cpp_pitch_deg
    for ap_res in (ap_pto, ap_comb):
        assert len(ap_res["cpp_pitch_deg"]) == len(ap_res["t_s"])
        assert ap_res["replay_3d"]["cpp_pitch_deg"] == ap_res["cpp_pitch_deg"]
        frames = ap_res["replay_3d"]["frames"]
        assert len(frames) == len(ap_res["t_s"])
        assert [f["cpp_pitch_deg"] for f in frames] == ap_res["cpp_pitch_deg"]
        assert ap_res["metrics"]["cross_track_rms_L"] < 0.85


def test_dtmb5415_twin_cpp_stopping_autopilot_and_stanag4154_seakeeping(tmp_path: Path) -> None:
    """End-to-end 142.0 m DTMB 5415 Naval Surface Combatant Twin-CPP crash-stop, autopilot & NATO STANAG 4154 audit."""
    repo_dtmb = ROOT / "examples" / "dtmb5415" / "dtmb5415_full.stl"
    hull_stl = repo_dtmb if repo_dtmb.is_file() else _build_dtmb5415_combatant_stl(tmp_path / "dtmb5415_combatant.stl")

    cfg = _load_default_config(ROOT)
    cfg.setdefault("hull", {})["scale_ratio"] = 1.0
    cfg.setdefault("waterline", {}).update({"draft": 6.15, "waterline_z": None, "trim_deg": 0.0})
    cfg.setdefault("stability", {})["kg"] = 5.45
    cfg.setdefault("speed", {}).update({"speed_ms": 20.0 * 0.514444, "speed_knots": 20.0, "froude": None, "at_scale": "ship"})
    cfg.setdefault("fluids", {}).setdefault("water", {})["rho"] = 1025.0
    cfg.setdefault("propeller", {}).update(
        {
            "arrangement": "twin",
            "kind": "cpp",
            "diameter": 6.15,
            "cpp_slew_time_s": 15.0,
            "cpp_astern_pitch_deg": -28.0,
            "cpp_mode": "combinator",
            "open_water": {"Z": 5, "AE_A0": 0.72, "P_D": 1.12},
        }
    )

    prj = Project(cfg, ROOT, None)
    prj.load_hull(hull_stl, preserve_config=True)

    res = fossen.extract_fossen_model(
        prj,
        scale_mode="active",
        machinery_mode="auto",
        seakeeping_criteria="stanag_4154_naval",
        seakeeping_Hs_m=4.0,
        seakeeping_Tp_s=9.5,
        seakeeping_heading_deg=180.0,
    )
    assert res["available"] is True
    meta = res["metadata"]
    assert 138.0 <= meta["L_wl_m"] <= 145.0
    assert math.isclose(meta["U0_kn"], 20.0, abs_tol=0.15)

    act = res["actuators"]
    assert act["n_propellers"] == 2
    assert act["is_cpp"] is True
    assert act["propulsor_kind"] == "cpp"
    assert math.isclose(act["D_m"], 6.15, rel_tol=0.02)

    # IMO MSC.137(76) Twin-CPP 15 s SOLAS Full-Astern Crash-Stop
    cs = res["imo_maneuvers"]["crash_stop"]
    assert cs["machinery_mode"] == "cpp_slew"
    assert cs["single_screw_walk_active"] is False
    assert abs(cs["lateral_deviation_over_L"]) < 1e-4  # Symmetric twin-screw cancellation
    assert cs["track_reach_over_L"] <= 15.0
    assert cs["track_reach_pass"] is True
    assert min(cs["cpp_pitch_deg"]) <= -27.5

    # Twin-CPP Combinator ILOS Autopilot
    ap = res["autopilot"]
    assert ap["cpp_active"] is True
    assert ap["cpp_mode"] == "combinator"
    assert ap["metrics"]["cross_track_rms_L"] < 0.85
    assert len(ap["replay_3d"]["frames"]) >= 20

    # NATO STANAG 4154 360-deg Naval Combatant Seakeeping Polar (Sea State 5: Hs = 4.0 m, Tp = 9.5 s)
    sk = res["seakeeping"]
    assert sk["criteria_id"] == "stanag_4154_naval"
    assert 0.0 <= sk["operability_index_pct"] <= 100.0
    p360 = sk["polar_360"]
    assert len(p360["headings_deg"]) == 24
    assert len(p360["cells"]) == 24
    assert np.all(np.isfinite(np.asarray(p360["limiting_Hs_m"], dtype=float)))
    dp_sk = sk["design_point"]
    for k_p in ("roll_rms_deg", "pitch_rms_deg", "msi_2h_pct", "slamming_prob_pct", "deck_wetness_prob_pct"):
        assert math.isfinite(float(dp_sk[k_p])) and float(dp_sk[k_p]) >= 0.0


def test_3d_double_body_bem_added_mass_sphere_and_dtmb5415(tmp_path: Path) -> None:
    """Verify 3D Hess-Smith Double-Body BEM added mass against analytical submerged hemisphere and DTMB 5415."""
    import trimesh

    R = 4.0
    rho = 1025.0
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=R)
    M_A0, bem_meta = fossen.compute_3d_double_body_added_mass(sphere, 0.0, 0.0, rho=rho, target_panels=240)

    assert bem_meta["method"] == "3D Double-Body Hess-Smith Panel BEM"
    assert bem_meta["n_panels"] >= 120
    assert np.allclose(M_A0, M_A0.T, atol=1e-8)
    assert np.all(np.linalg.eigvalsh(M_A0) > 0.0)

    # Exact potential added mass of a submerged hemisphere (V_sub = 2/3 * pi * R^3):
    # Double-body horizontal M_A11 = M_A22 = 0.5 * rho * V_sub; zero-freq heave M_A33 ~ 1.08 * 0.5 * rho * V_sub
    v_sub = (2.0 / 3.0) * math.pi * (R ** 3)
    exact_horiz = 0.5 * rho * v_sub
    assert 0.94 <= M_A0[0, 0] / exact_horiz <= 1.08
    assert 0.94 <= M_A0[1, 1] / exact_horiz <= 1.08
    assert 0.94 <= (M_A0[2, 2] / 1.08) / exact_horiz <= 1.08

    # Verify DTMB 5415 uses true 3D Double-Body BEM M_A(0) with positive surge X_udot & full SPD properties
    repo_dtmb = ROOT / "examples" / "dtmb5415" / "dtmb5415_full.stl"
    hull_stl = repo_dtmb if repo_dtmb.is_file() else _build_dtmb5415_combatant_stl(tmp_path / "dtmb5415_bem.stl")
    cfg = _load_default_config(ROOT)
    cfg.setdefault("hull", {})["scale_ratio"] = 1.0
    cfg.setdefault("waterline", {}).update({"draft": 6.15, "waterline_z": None, "trim_deg": 0.0})
    cfg.setdefault("stability", {})["kg"] = 5.45
    cfg.setdefault("speed", {}).update({"speed_ms": 20.0 * 0.514444, "speed_knots": 20.0, "froude": None, "at_scale": "ship"})
    prj = Project(cfg, ROOT, None)
    prj.load_hull(hull_stl, preserve_config=True)

    res_bem = fossen.extract_fossen_model(prj, scale_mode="active", added_mass_mode="bem_3d_double_body")
    res_lew = fossen.extract_fossen_model(prj, scale_mode="active", added_mass_mode="lewis_strip")
    assert res_bem["provenance"]["added_mass"] == "3D Double-Body Hess-Smith Panel BEM"
    assert res_bem["provenance"]["added_mass_panels"] >= 80
    assert res_bem["double_body_3d"]["enabled"] is True
    ma_bem = np.asarray(res_bem["matrices_6dof"]["M_A_zero_freq"], dtype=float)
    ma_lew = np.asarray(res_lew["matrices_6dof"]["M_A_zero_freq"], dtype=float)
    assert ma_bem[0, 0] > 0.0 and ma_bem[1, 1] > 0.0 and ma_bem[5, 5] > 0.0
    assert not np.allclose(ma_bem, ma_lew, rtol=1e-2)


def test_2d_close_fit_sonar_dome_2p5d_strip_and_stanag_shol_polar(tmp_path: Path) -> None:
    """Verify 2D Frank Close-Fit semi-circle & sonar-dome overhang physics, 2.5D high-speed STF, STANAG Ed. 3 & SHOL polar."""
    rho = 1025.0
    R_sec = 3.0
    ths = np.linspace(0.0, 0.5 * math.pi, 17)
    st_semi = {
        "x_b_m": 0.0,
        "B_m": 2.0 * R_sec,
        "T_m": R_sec,
        "area_m2": 0.5 * math.pi * (R_sec ** 2),
        "sigma_s": math.pi / 4.0,
        "contour_yz": [(float(R_sec * math.sin(th)), float(R_sec * math.cos(th))) for th in ths],
    }
    m33_hi, b33_hi, _, _, _, _, _ = seakeeping.close_fit_sectional_hydro([st_semi], np.array([12.0]), rho=rho)
    _, _, m22_lo, b22_lo, _, _, _ = seakeeping.close_fit_sectional_hydro([st_semi], np.array([0.08]), rho=rho)
    exact_2d = 0.5 * rho * math.pi * (R_sec ** 2)
    assert 0.95 <= float(m33_hi[0, 0]) / exact_2d <= 1.06
    assert 0.95 <= float(m22_lo[0, 0]) / exact_2d <= 1.06
    assert float(b33_hi[0, 0]) >= 0.0 and float(b22_lo[0, 0]) >= 0.0

    # Bulbous bow sonar-dome overhang station (narrow B_WL = 2.4 m at waterline, bulging out to half-beam 2.8 m underwater!)
    T_dome = 6.15
    z_pts = np.linspace(T_dome, 0.0, 13)
    y_pts = [0.0, 1.4, 2.3, 2.8, 2.75, 2.4, 1.9, 1.45, 1.25, 1.18, 1.18, 1.20, 1.20]
    area_dome = 2.0 * float(np.trapezoid(y_pts, -z_pts)) if hasattr(np, "trapezoid") else 2.0 * float(np.trapz(y_pts, -z_pts))
    st_bulb_cf = {
        "x_b_m": 64.0,
        "B_m": 2.40,
        "T_m": T_dome,
        "area_m2": area_dome,
        "sigma_s": area_dome / (2.40 * T_dome),
        "contour_yz": list(zip(y_pts, z_pts)),
    }
    st_bulb_lewis = {k: v for k, v in st_bulb_cf.items() if k != "contour_yz"}
    m33_cf, b33_cf, m22_cf, *_ = seakeeping.close_fit_sectional_hydro([st_bulb_cf], np.array([1.1]), rho=rho)
    m33_lw, b33_lw, m22_lw, *_ = seakeeping.close_fit_sectional_hydro([st_bulb_lewis], np.array([1.1]), rho=rho)
    assert float(m33_cf[0, 0]) > 0.0 and float(m22_cf[0, 0]) > 0.0 and float(b33_cf[0, 0]) >= 0.0
    assert abs(float(m33_cf[0, 0]) - float(m33_lw[0, 0])) / max(float(m33_lw[0, 0]), 1.0) > 0.08

    # DTMB 5415 high-speed Fn ~ 0.386 (28 kn): 2.5D convection + dry transom + STANAG 4154 Ed. 3 + SHOL polar + Fin Stabilizer
    repo_dtmb = ROOT / "examples" / "dtmb5415" / "dtmb5415_full.stl"
    hull_stl = repo_dtmb if repo_dtmb.is_file() else _build_dtmb5415_combatant_stl(tmp_path / "dtmb5415_sk.stl")
    cfg = _load_default_config(ROOT)
    cfg.setdefault("hull", {})["scale_ratio"] = 1.0
    cfg.setdefault("waterline", {}).update({"draft": 6.15, "waterline_z": None, "trim_deg": 0.0})
    cfg.setdefault("stability", {})["kg"] = 5.45
    cfg.setdefault("speed", {}).update({"speed_ms": 28.0 * 0.514444, "speed_knots": 28.0, "froude": None, "at_scale": "ship"})
    cfg.setdefault("propeller", {}).update({"arrangement": "twin", "kind": "cpp", "diameter": 6.15})
    prj = Project(cfg, ROOT, None)
    prj.load_hull(hull_stl, preserve_config=True)

    f_ship = fossen._scale_fossen_to_full_ship_for_seakeeping(fossen.extract_fossen_model(prj, scale_mode="active"))
    sk_passive = seakeeping.evaluate_seakeeping_360(
        f_ship,
        criteria_id="stanag_4154_naval",
        Hs_m=4.0,
        Tp_s=9.5,
        active_heading_deg=90.0,
        fin_stabilizer_enabled=False,
        polar_target="shol",
    )
    sk_fin = seakeeping.evaluate_seakeeping_360(
        f_ship,
        criteria_id="stanag_4154_naval",
        Hs_m=4.0,
        Tp_s=9.5,
        active_heading_deg=90.0,
        fin_stabilizer_enabled=True,
        polar_target="shol",
    )
    assert sk_passive["sea_state"]["Fn_ship"] > 0.35
    assert sk_passive["sea_state"]["transom_dry_factor"] >= 0.0
    assert sk_passive["polar_target"] == "shol"
    assert sk_passive["polar_mode"] == "shol_flight_deck"
    assert sk_fin["design_point"]["roll_rms_deg"] < sk_passive["design_point"]["roll_rms_deg"]

    dp = sk_passive["design_point"]
    assert dp["bridge_xyz_m"][0] > 0.0  # Naval combatant forward bridge (+0.15 L)
    for k_ed3 in ("slams_per_hour", "wetnesses_per_hour", "mii_per_min", "tz_encounter_s"):
        assert math.isfinite(float(dp[k_ed3])) and float(dp[k_ed3]) >= 0.0
    assert sk_passive["slams_per_hour"] == dp["slams_per_hour"]
    assert sk_passive["mii_per_min"] == dp["mii_per_min"]

    shol = sk_passive["shol_polar_360"]
    assert sk_passive["shol_polar"] == shol and sk_passive["polar_shol"] == shol
    assert shol["spot_xyz_m"][0] < 0.0  # Aft flight deck spot
    assert len(shol["headings_deg"]) == 24 and len(shol["cells"]) == 24
    assert 0.0 <= sk_passive["shol_operability_index_pct"] <= 100.0
    for k_sh in ("roll_rms_deg", "pitch_rms_deg", "vert_vel_rms_ms", "lat_acc_rms_g", "mii_flight_deck_per_min"):
        assert math.isfinite(float(shol["design_point"][k_sh])) and float(shol["design_point"][k_sh]) >= 0.0


def test_asymmetric_twin_mmg_differential_thrust_rudder_jam_and_coupled_vr_phi(
    wigley_project: Project, tmp_path: Path
) -> None:
    """Verify studies coupled heel/v-r matrix, coupled CFD derivative calibration, twin MMG asymmetry & rudder-jam steering."""
    # 1. Parametric study matrix with heel_deg and coupled drift + r'
    rows = studies.maneuvering_coupled_rows(drift_deg=(4.0, 8.0), yaw_rate_r_prime=(0.15, 0.30), heel_deg=(5.0, 10.0))
    assert any(r["heel_deg"] > 0.0 and r["drift_deg"] == 0.0 for r in rows)
    assert any(r["drift_deg"] != 0.0 and r["yaw_rate_r_prime"] != 0.0 for r in rows)
    assert any(r["drift_deg"] != 0.0 and r["heel_deg"] != 0.0 for r in rows)
    st_obj = studies.new_study(_load_default_config(ROOT), "coupled_man", "table", "single", rows)
    heel_design = next(d for d in st_obj["designs"] if (d["inputs"].get("heel_deg") or 0.0) > 0.0)
    d_cfg = studies.design_cfg(st_obj, heel_design)
    assert math.isclose(float(d_cfg["hull"]["heel_deg"]), float(heel_design["inputs"]["heel_deg"]))
    assert d_cfg["domain"]["symmetry"] == "full"

    # 2. Coupled oblique-turning (v + r') & static-heel (phi) CFD ingestion in extract_fossen_model
    work_dir = tmp_path / "run_coupled"
    work_dir.mkdir(parents=True)
    st_dir = studies.study_root(work_dir) / "coupled_matrix"
    L_m, U_m, rho_m = float(wigley_project.L), float(wigley_project.speed_ms), float(wigley_project.rho)
    vol_m = float(wigley_project.hyd.VOLM)
    qf = 0.5 * rho_m * (L_m ** 2) * (U_m ** 2)
    qm = 0.5 * rho_m * (L_m ** 3) * (U_m ** 2)

    for idx_h, phi_deg in enumerate((5.0, 10.0), start=1):
        hf = st_dir / f"heel_{idx_h}"
        (hf / "hydro").mkdir(parents=True)
        (hf / "post").mkdir(parents=True)
        R_att = hydrostatics.attitude_matrix(phi_deg, 0.0, 0.0)
        (hf / "hydro" / "hull_params.json").write_text(
            json.dumps({"baseline_adjustment": {"heel_deg": phi_deg, "drift_deg": 0.0, "attitude_matrix_3x3": R_att.tolist()}}),
            encoding="utf-8",
        )
        phi_r = math.radians(phi_deg)
        Y_b = (-0.0022 * phi_r) * qf
        N_b = (-0.0011 * phi_r) * qm
        F_cfd = R_att @ (fossen.T_CFD_TO_FOSSEN @ np.array([-3.8, Y_b, 0.0]))
        M_cfd = R_att @ (fossen.T_CFD_TO_FOSSEN @ np.array([0.0, 0.0, N_b]))
        (hf / "post" / "resistance_results.json").write_text(
            json.dumps({
                "symmetry": {"domain": "full"},
                "hydrostatics": {"LWL": L_m, "VOLM": vol_m},
                "speed": {"V": U_m},
                "fluids": {"water": {"rho": rho_m}},
                "fluent": {"F_water_6dof_about_co": {"F_cfd_N": F_cfd.tolist(), "M_cfd_Nm": M_cfd.tolist()}},
            }),
            encoding="utf-8",
        )

    for idx_c, (b_deg, rp_val) in enumerate(((6.0, 0.20), (-6.0, 0.20), (10.0, 0.30)), start=1):
        cf_dir = st_dir / f"coupled_{idx_c}"
        (cf_dir / "hydro").mkdir(parents=True)
        (cf_dir / "solver").mkdir(parents=True)
        (cf_dir / "post").mkdir(parents=True)
        R_att = hydrostatics.attitude_matrix(0.0, 0.0, b_deg)
        (cf_dir / "hydro" / "hull_params.json").write_text(
            json.dumps({"baseline_adjustment": {"drift_deg": b_deg, "heel_deg": 0.0, "attitude_matrix_3x3": R_att.tolist()}}),
            encoding="utf-8",
        )
        (cf_dir / "solver" / "solver_manifest.json").write_text(
            json.dumps({"rotating_arm_mrf": {"r_prime": rp_val, "centrifugal_buoyancy_removed": True}}),
            encoding="utf-8",
        )
        vp = -math.sin(math.radians(b_deg))
        Y_b = (-0.014 * vp + 0.003 * rp_val - 0.045 * vp * abs(rp_val)) * qf
        N_b = (-0.007 * vp - 0.0025 * rp_val - 0.032 * (vp ** 2) * rp_val) * qm
        F_cfd = R_att @ (fossen.T_CFD_TO_FOSSEN @ np.array([-3.9, Y_b, 0.0]))
        M_cfd = R_att @ (fossen.T_CFD_TO_FOSSEN @ np.array([0.0, 0.0, N_b]))
        (cf_dir / "post" / "resistance_results.json").write_text(
            json.dumps({
                "symmetry": {"domain": "full"},
                "hydrostatics": {"LWL": L_m, "VOLM": vol_m},
                "speed": {"V": U_m},
                "fluids": {"water": {"rho": rho_m}},
                "fluent": {"F_water_6dof_about_co": {"F_cfd_N": F_cfd.tolist(), "M_cfd_Nm": M_cfd.tolist()}},
            }),
            encoding="utf-8",
        )

    class _MockCoupledSession:
        def __init__(self, p: Project, wd: Path) -> None:
            self.prj = p
            self._wd = wd
            self.blade_result = None

        def work_dir(self) -> Path:
            return self._wd

    res_cpl = fossen.extract_fossen_model(_MockCoupledSession(wigley_project, work_dir))
    assert res_cpl["provenance"]["heel_cfd_points"] == 2
    assert res_cpl["provenance"]["coupled_vr_cfd_points"] == 3
    assert math.isclose(float(res_cpl["nonlinear"]["Y_phi_prime"]), -0.0022, abs_tol=6e-4)
    assert math.isclose(float(res_cpl["nonlinear"]["N_phi_prime"]), -0.0011, abs_tol=6e-4)

    # 3. Twin-Screw DTMB 5415 Asymmetric MMG + Differential Thrust Turning + Rudder-Jam Survivability
    repo_dtmb = ROOT / "examples" / "dtmb5415" / "dtmb5415_full.stl"
    hull_stl = repo_dtmb if repo_dtmb.is_file() else _build_dtmb5415_combatant_stl(tmp_path / "dtmb5415_mmg.stl")
    cfg = _load_default_config(ROOT)
    cfg.setdefault("hull", {})["scale_ratio"] = 1.0
    cfg.setdefault("waterline", {}).update({"draft": 6.15, "waterline_z": None, "trim_deg": 0.0})
    cfg.setdefault("stability", {})["kg"] = 5.45
    cfg.setdefault("speed", {}).update({"speed_ms": 20.0 * 0.514444, "speed_knots": 20.0, "froude": None, "at_scale": "ship"})
    cfg.setdefault("propeller", {}).update({"arrangement": "twin", "kind": "cpp", "diameter": 6.15})
    prj_dtmb = Project(cfg, ROOT, None)
    prj_dtmb.load_hull(hull_stl, preserve_config=True)

    m_stbd = fossen.extract_fossen_model(prj_dtmb, scale_mode="active", rudder_jam_deg=0.0, twin_diff_rpm_pct=40.0)
    m_port = fossen.extract_fossen_model(prj_dtmb, scale_mode="active", rudder_jam_deg=0.0, twin_diff_rpm_pct=-40.0)
    act_tw = m_stbd["actuators"]
    assert act_tw["gamma_R_windward"] > act_tw["gamma_R_leeward"] > 0.0
    assert m_stbd["metadata"]["windage"]["A_lateral_m2"] > m_stbd["metadata"]["windage"]["A_frontal_m2"] > 0.0
    assert m_stbd["imo_maneuvers"]["turning_35"]["replay_3d"]["psi_deg"][-1] > 15.0
    assert m_port["imo_maneuvers"]["turning_35"]["replay_3d"]["psi_deg"][-1] < -15.0

    # Emergency rudder-jam survivability along Harbor S-Bend via automatic differential shaft RPM
    ap_jam0 = fossen.simulate_ilos_autopilot(m_stbd, mission_id="harbor_sbend", rudder_jam_deg=0.0, twin_diff_rpm_pct=0.0)
    ap_jam6 = fossen.simulate_ilos_autopilot(m_stbd, mission_id="harbor_sbend", rudder_jam_deg=6.0, twin_diff_rpm_pct=0.0)
    assert ap_jam0["rudder_jam_active"] is True and ap_jam0["metrics"]["waypoints_completed"] == 5
    assert ap_jam6["rudder_jam_active"] is True and ap_jam6["metrics"]["waypoints_completed"] == 5
    diff_shaft = np.asarray(ap_jam6["n_port_rps"], dtype=float) - np.asarray(ap_jam6["n_stbd_rps"], dtype=float)
    assert float(np.ptp(diff_shaft)) > 0.25


def test_option3_cummins_retardation_kernel_and_wetted_fk_hook() -> None:
    """Verify Option-3 SeakeepingSolverTier, analytical Ogilvie Cummins retardation kernel K(t), and Wetted FK Hook."""
    import trimesh

    tiers = [t.value for t in seakeeping.SeakeepingSolverTier]
    assert tiers == ["close_fit_stf_2p5d", "bem3d_capytaine_freq", "cummins_weakly_nonlinear_td"]

    # Exact Lorentzian radiation damping pair:
    # B(w) = 2*alpha*w^2 / ((w0^2 - w^2)^2 + 4*alpha^2*w^2) <-> K(t) = exp(-alpha*t) * (cos(wd*t) - (alpha/wd)*sin(wd*t))
    w0 = 1.25
    alpha = 0.25
    wd = math.sqrt(w0 * w0 - alpha * alpha)
    w_grid = np.linspace(0.01, 14.0, 700)
    B_lor = (2.0 * alpha * (w_grid ** 2)) / (((w0 * w0 - w_grid * w_grid) ** 2) + 4.0 * (alpha * alpha) * (w_grid ** 2))
    t_grid = np.linspace(0.0, 15.0, 61)
    K_num = seakeeping.compute_cummins_retardation_kernel(w_grid, B_lor, t_grid)
    K_exact = np.exp(-alpha * t_grid) * (np.cos(wd * t_grid) - (alpha / wd) * np.sin(wd * t_grid))
    assert float(np.max(np.abs(K_num - K_exact))) < 0.02

    # WeaklyNonlinearFroudeKrylovHook: calm-water Archimedes buoyancy & regular-wave 6-DOF excitation on submerged hemisphere
    R = 3.0
    rho = 1025.0
    g = 9.81
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=R)
    tris = np.asarray(sphere.vertices, dtype=float)[np.asarray(sphere.faces, dtype=np.int64)]
    # In NED (+z downward), centroids with z > 0 are submerged
    ctrs_b = np.mean(tris, axis=1)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    n_vec = 0.5 * np.cross(e1, e2)
    areas = np.linalg.norm(n_vec, axis=1)
    nrms_b = n_vec / np.maximum(areas[:, None], 1e-12)
    # Orient normals outward from origin
    flip = np.sum(nrms_b * ctrs_b, axis=1) < 0.0
    nrms_b[flip] *= -1.0

    fk_hook = seakeeping.WeaklyNonlinearFroudeKrylovHook(rho=rho, g=g)
    tau_calm = fk_hook.evaluate_6dof(ctrs_b, nrms_b, areas, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0, wave_amp_m=0.0)
    v_sub = (2.0 / 3.0) * math.pi * (R ** 3)
    # Upward Archimedes buoyancy in NED (+z down) is negative Z force: F_z = -rho * g * V_sub
    assert math.isclose(float(tau_calm[2]), -rho * g * v_sub, rel_tol=0.03)
    assert abs(float(tau_calm[0])) < 1e-2 * abs(float(tau_calm[2]))

    tau_wave_t0 = fk_hook.evaluate_6dof(
        ctrs_b, nrms_b, areas, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0,
        wave_amp_m=1.0, wave_omega_rad_s=0.9, wave_heading_deg=180.0,
    )
    tau_wave_t1 = fk_hook.evaluate_6dof(
        ctrs_b, nrms_b, areas, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 3.5,
        wave_amp_m=1.0, wave_omega_rad_s=0.9, wave_heading_deg=180.0,
    )
    assert np.all(np.isfinite(tau_wave_t0)) and np.all(np.isfinite(tau_wave_t1))
    assert abs(float(tau_wave_t0[2]) - float(tau_wave_t1[2])) > 0.05 * rho * g * (R ** 2)


