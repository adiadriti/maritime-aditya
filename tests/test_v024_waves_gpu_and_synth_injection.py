"""Unit tests for v0.24:
1. Synthesized 3D propeller auto-injection into self-propelled hull VOF & custom radial body-force loading.
2. Open-Channel Stokes (5th-order Fenton) & JONSWAP head/oblique waves, dispersion, and STAWAVE-2 added resistance.
3. Ansys Fluent 2026 R1 Native GPU / AMG GPGPU fallback backend & live 3D open-water RANS monitor callback.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

from hullres import arrangement as arr_mod
from hullres import gpu as gpu_mod
from hullres import motion_dfbi
from hullres import powering as pw
from hullres import propeller as pr
from hullres import solver_pyfluent as sol
from hullres import templates as tpl
from hullres import waves as waves_mod
from hullres.blade import cfd_openwater as cfd_ow

ROOT = Path(__file__).resolve().parents[1]


def _sample_synthesized_result_dict(*, D_m: float = 3.20, Z: int = 5, n_propellers: int = 1) -> dict:
    xr = np.linspace(0.20, 0.98, 9)
    rs = (xr - 0.18) / (1.0 - 0.18)
    # Tip-unloaded wake-adapted radial loading distinct from generic Hough-Ordway
    dt_dr = 42000.0 * (rs ** 1.25) * ((1.0 - rs) ** 0.85) * xr
    dq_dr = 18500.0 * (rs ** 1.20) * ((1.0 - rs) ** 0.85) * (xr ** 2)
    j_grid = np.linspace(0.15, 1.15, 11)
    kt_ll = 0.48 - 0.41 * j_grid - 0.03 * (j_grid ** 2)
    kq_ll = 0.066 - 0.048 * j_grid - 0.005 * (j_grid ** 2)
    stations = [
        {
            "r_over_R": float(x),
            "r_m": float(0.5 * D_m * x),
            "chord_m": float(0.26 * D_m * np.sin(math.pi * min(x, 0.99))),
            "pitch_over_D": float(1.04 - 0.08 * (x - 0.7) ** 2),
            "t_over_c": float(0.16 * (1.0 - 0.72 * x)),
            "gamma_m2s": float(0.85 * math.sin(math.pi * rs_i)),
        }
        for x, rs_i in zip(xr, rs)
    ]
    return {
        "spec": {
            "Z": Z,
            "D_m": D_m,
            "hub_ratio": 0.19,
            "hand": "right",
            "n_propellers": n_propellers,
            "twin_hand": "outward",
            "conditions": [{"name": "design", "shaft_rpm": 124.0, "ship_speed_ms": 7.5, "thrust_req_N": 140000.0}],
        },
        "geometry_running": {
            "Z": Z,
            "D_m": D_m,
            "hub_ratio": 0.19,
            "hand": "right",
            "stations": stations,
            "summary": {
                "Z": Z,
                "D_m": D_m,
                "hub_ratio": 0.19,
                "AE_A0": 0.682,
                "P_D_07": 1.04,
            },
        },
        "lifting_line": {
            "J": 0.62,
            "rpm": 124.0,
            "KT": 0.215,
            "KQ": 0.0335,
            "eta_viscous": 0.633,
            "open_water_curve": {"J": j_grid.tolist(), "KT": kt_ll.tolist(), "KQ": kq_ll.tolist()},
        },
        "bem3d_steady": {
            "J": 0.62,
            "KT": 0.224,
            "KQ": 0.0348,
            "eta_0": 0.635,
            "r_over_R": xr.tolist(),
            "dT_dr_Nm": dt_dr.tolist(),
            "dQ_dr_N": dq_dr.tolist(),
            "open_water_curve": {"J": j_grid.tolist(), "KT": kt_ll.tolist(), "KQ": kq_ll.tolist()},
        },
    }


# ======================================================================================
# 1. Synthesized 3D Propeller Auto-Injection & Custom Radial Disk Loading
# ======================================================================================
def test_inject_synthesized_blade_and_curve_from_cfg_modes(tmp_path):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["post"]["ittc78_extrapolation"] = {"enabled": True, "scale": 25.0}
    cfg["waterline"]["draft"] = 0.188375

    res_dict = _sample_synthesized_result_dict(D_m=3.20, Z=5, n_propellers=2)
    out_csv_dir = tmp_path / "post"
    summary = pr.inject_synthesized_blade_into_cfg(cfg, res_dict, out_dir=out_csv_dir, enable_self_propulsion=True)

    assert summary["Z"] == 5
    assert summary["D_ship_m"] == pytest.approx(3.20)
    assert summary["D_model_m"] == pytest.approx(3.20 / 25.0)
    assert summary["RPM_ship"] == pytest.approx(124.0)
    assert (out_csv_dir / "synthesized_open_water.csv").is_file()

    assert cfg["propeller"]["model"] == "disk"
    assert cfg["propeller"]["arrangement"] == "twin"
    assert cfg["propeller"]["hub_ratio"] == pytest.approx(0.19)
    assert cfg["powering"]["propeller_update"] == "synthesized_blade"
    assert arr_mod.propeller_update(cfg) == "synthesized_blade"

    ow_cfg = cfg["propeller"]["open_water"]
    assert ow_cfg["source"] == "synthesized_blade"
    assert len(ow_cfg["table"]) >= 5
    assert len(ow_cfg["radial_loading"]["r_over_R"]) == 9

    ow = pr.curve_from_cfg(cfg)
    assert ow.source == "synthesized 3D blade"
    assert ow.KT[0] > 0.0 and ow.KQ[0] > 0.0
    assert np.all(np.diff(ow.J) > 0.0)
    # Calibrated curve hits exact 3D Morino BEM KT and KQ at J_design = 0.62
    assert ow.kt(0.62) == pytest.approx(0.224, rel=1e-4)
    assert ow.kq(0.62) == pytest.approx(0.0348, rel=1e-4)

    # Auto-discovery from <work_dir>/blade_design/propeller_design_result.json when table is absent
    bd_dir = tmp_path / "run_folder" / "blade_design"
    bd_dir.mkdir(parents=True)
    (bd_dir / "propeller_design_result.json").write_text(json.dumps(res_dict), encoding="utf-8")
    cfg_auto = {
        "work_dir": str(tmp_path / "run_folder"),
        "propeller": {"open_water": {"source": "synthesized_blade"}},
    }
    ow_auto = pr.curve_from_cfg(cfg_auto)
    assert ow_auto.source == "synthesized 3D blade"
    assert ow_auto.kt(0.62) == pytest.approx(0.224, rel=1e-4)

    # Clean B-series fallback before Phase 1 when blade_design JSON has not been generated yet
    cfg_pre = {
        "work_dir": str(tmp_path / "empty_run"),
        "propeller": {"open_water": {"source": "synthesized_blade", "Z": 5, "AE_A0": 0.65, "P_D": 1.02}},
    }
    ow_fb = pr.curve_from_cfg(cfg_pre)
    assert ow_fb.KT[0] > 0.0 and len(ow_fb.J) >= 5

    # Verify template input choices include synthesized_blade
    upd_spec = tpl.input_spec("powering.propeller_update")
    ow_spec = tpl.input_spec("propeller.open_water.source")
    assert any(c[0] == "synthesized_blade" for c in upd_spec["choices"])
    assert any(c[0] == "synthesized_blade" for c in ow_spec["choices"])


def test_rans_calibrated_injection_prefers_cfd_openwater(tmp_path):
    res_dict = _sample_synthesized_result_dict(D_m=0.12, Z=4)
    res_dict["cfd_openwater"] = {
        "J_design": 0.62,
        "KT_rans": 0.2185,
        "10KQ_rans": 0.3560,
        "eta_0_rans": 0.6057,
    }
    cfg = {"waterline": {"draft": 0.188}, "post": {"ittc78_extrapolation": {"enabled": True, "scale": 25.0}}}
    s = pr.inject_synthesized_blade_into_cfg(cfg, res_dict, enable_self_propulsion=False)
    # D_m = 0.12 <= 1.5 * draft -> already model scale -> scale_eff == 1.0
    assert s["scale_eff"] == pytest.approx(1.0)
    ow = pr.curve_from_cfg(cfg)
    assert ow.kt(0.62) == pytest.approx(0.2185, rel=1e-4)
    assert ow.kq(0.62) == pytest.approx(0.03560, rel=1e-4)


@pytest.mark.parametrize("hand", ["right", "left"])
def test_setup_and_redefine_disk_use_custom_radial_loading_with_exact_integrals(tmp_path, hand):
    from test_powering import _fake_session

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    res_dict = _sample_synthesized_result_dict(D_m=0.12, Z=5)
    res_dict["spec"]["hand"] = hand
    res_dict["geometry_running"]["hand"] = hand
    pr.inject_synthesized_blade_into_cfg(cfg, res_dict, scale_ratio=1.0, enable_self_propulsion=True)

    params = {
        "propeller": {"x": 1.45, "y": 0.0, "z": -0.11, "diameter": 0.12, "hub_diameter": 0.19 * 0.12},
        "speed": {"V": 1.4},
        "fluids": {"water": {"rho": 998.2}},
        "symmetry": {"force_factor": 1.0},
        "reference_values": {"area": 1.3},
    }
    sess = _fake_session({"fluid_water": True})
    info = pw.setup_disk(sess, cfg, params, {"fluid": ["fluid_water"]}, lambda *a: None)
    assert info["enabled"] is True
    assert info["radial_loading_mode"] == "custom_synthesized"
    assert "radial_loading" in info["geometry"]

    ne = sess.settings.setup.named_expressions
    ex_x = ne["prop_src_x"]["definition"]
    ex_y = ne["prop_src_y"]["definition"]
    ex_z = ne["prop_src_z"]["definition"]
    # Custom polynomial shape carries > 0.05 guard, unlike Hough-Ordway
    assert "0.05" in ex_x

    # Integrate 3D momentum sources over fine Cartesian grid and verify exact thrust & torque
    g = info["geometry"]
    x_p, y_p, z_p, R, th = g["x"], g["y"], g["z"], g["R"], g["thickness"]
    T_set, Q_set = 14.5, 0.32
    n_yz = 220
    xs = x_p + (np.arange(-8, 8) + 0.5) * (th / 8.0)
    ys = y_p + (np.arange(-n_yz // 2, n_yz // 2) + 0.5) * (2.1 * R / n_yz)
    zs = z_p + (np.arange(-n_yz // 2, n_yz // 2) + 0.5) * (2.1 * R / n_yz)
    X, Y, Zg = np.meshgrid(xs, ys, zs, indexing="ij")
    dV = float((xs[1] - xs[0]) * (ys[1] - ys[0]) * (zs[1] - zs[0]))
    vals = {"T_prop": T_set, "Q_prop": Q_set}
    fx = pr.evaluate_expression(ex_x, X, Y, Zg, vals)
    fy = pr.evaluate_expression(ex_y, X, Y, Zg, vals)
    fz = pr.evaluate_expression(ex_z, X, Y, Zg, vals)

    assert float(fx.sum() * dV) == pytest.approx(T_set, rel=0.025)
    torque_x = float(((Y - y_p) * fz - (Zg - z_p) * fy).sum() * dV)
    sgn = -1.0 if hand == "right" else 1.0
    assert torque_x == pytest.approx(sgn * Q_set, rel=0.03)

    # Redefine disk on resized geometry preserves custom radial loading
    resized = pw.resize_disks(info["geoms"], 0.105, None, pw.settings(cfg))
    assert pw.redefine_disk(sess, resized, lambda *a: None) is True
    assert "0.05" in sess.settings.setup.named_expressions["prop_src_x"]["definition"]


def test_powering_run_auto_synthesizes_blade_after_bare_hull(tmp_path, monkeypatch):
    from hullres import blade as blade_mod
    from hullres import post_pyfluent as post

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["work_dir"] = str(tmp_path / "run")
    cfg["propeller"]["model"] = "disk"
    cfg["powering"]["propeller_update"] = "synthesized_blade"
    cfg["powering"]["window"] = 10

    D, V, w, t0, R0, rho = 0.12, 1.3, 0.24, 0.17, 10.0, 998.2
    params = {
        "propeller": {"x": 1.4, "y": 0.0, "z": -0.12, "diameter": D, "hub_diameter": 0.18 * D},
        "speed": {"V": V},
        "fluids": {"water": {"rho": rho, "mu": 1.0e-3}},
        "symmetry": {"force_factor": 1.0},
        "reference_values": {"area": 1.4},
    }
    synth_calls = []

    def fake_design_propeller(spec_d, *, work_dir=None, out_dir=None, export_cad=False, write_dossier=True, **kw):
        synth_calls.append({"spec": spec_d, "work_dir": work_dir, "out_dir": out_dir, "export_cad": export_cad})
        d = _sample_synthesized_result_dict(D_m=0.11, Z=5, n_propellers=1)
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "propeller_design_result.json").write_text(json.dumps(d), encoding="utf-8")
        return SimpleNamespace(as_dict=lambda: d)

    plant = {"T_set": 0.0, "R": R0}

    def fake_run_case(c, m, out, n, should_stop=None, seed=None, between_blocks=None, final_name=None, interpolated_start=False):
        m = dict(m, iterations_run=n, iterations_total=(seed or {}).get("before", 0) + n, zones={"fluid": ["fluid"]},
                 case_data_final=str(Path(out) / (final_name or "w_final.cas.h5")), report_file=str(Path(out) / "c.out"))
        if between_blocks is not None:
            conv = SimpleNamespace(state={"engineering": {"converged": True}})
            for k in range(1, 50):
                plant["R"] = R0 + t0 * plant["T_set"]
                if between_blocks(m["iterations_total"] - n + 20 * k, conv) == "stop":
                    return dict(m, stopped="converged", iterations_run=20 * k)
        return m

    monkeypatch.setattr(blade_mod, "design_propeller", fake_design_propeller)
    monkeypatch.setattr(sol, "run_case", fake_run_case)
    monkeypatch.setattr(post, "post_process", lambda *a, **k: {"full_ship": {"R_total": R0, "C_T": 0.005, "wetted_area": 1.4},
                                                               "nominal_wake": {"w_nominal": w}})
    monkeypatch.setattr(pw, "setup_disk", lambda solver, c, p, z, log, geometry=None: {
        "enabled": True, "where": "mixture of fluid", "messages": [], "applied_report": "T_applied",
        "geoms": [geometry] if isinstance(geometry, dict) else list(geometry),
    })
    monkeypatch.setattr(pw, "set_load", lambda solver, T, Q, suffix="": plant.__setitem__("T_set", T))
    monkeypatch.setattr(pw, "applied_thrust", lambda solver, names=None: plant["T_set"])
    monkeypatch.setattr(pw, "_drag_mean", lambda *a: plant["R"])
    monkeypatch.setattr(pw, "_drag_mean_of", lambda *a: plant["R"])
    V_A = V * (1.0 - w)
    monkeypatch.setattr(pw, "inflow_speed", lambda solver, geo, **k: V_A + pr.induced_annulus_mean(
        plant["T_set"], rho, geo["R"], geo["hub_ratio"], V_A, geo["inflow_offset"],
    ))

    logs = []
    rf = SimpleNamespace(file_name="coefficients.out")
    sess = SimpleNamespace(settings=SimpleNamespace(solution=SimpleNamespace(monitor=SimpleNamespace(report_files={"coefficients-rfile": rf}))))
    run_root = tmp_path / "run"
    out = pw.run(cfg, params, {"_solver": sess}, run_root / "solver", run_root / "post", log=logs.append)

    assert len(synth_calls) == 1
    assert synth_calls[0]["spec"]["optimize_parametric"] is False
    assert synth_calls[0]["export_cad"] is False
    assert any("synthesized 3D wake-adapted blade injected into self-propulsion disk" in ln for ln in logs)
    assert out["powering"] is not None and out["powering"]["settled"] is True
    assert out["powering"]["D"] == pytest.approx(0.11)
    assert out["powering"]["open_water"] == "synthesized 3D blade"


# ======================================================================================
# 2. Open-Channel Stokes & JONSWAP Waves, Dispersion, STAWAVE-2 & Solver Integration
# ======================================================================================
def test_finite_depth_dispersion_stokes5_and_jonswap_normalization():
    g = 9.81
    for T_s in (0.8, 1.5, 4.0, 9.0):
        omega = 2.0 * math.pi / T_s
        for h_m in (0.35, 1.8, 12.0, 200.0):
            k = waves_mod.solve_dispersion(omega, h_m, g=g)
            lhs = omega * omega
            rhs = g * k * (1.0 if k * h_m > 50.0 else math.tanh(k * h_m))
            assert abs(lhs - rhs) / lhs < 1.0e-13

    # Deep-water 5th-order Fenton Stokes phase speed c / c0 = 1 + 0.5*(ka)^2 + 0.125*(ka)^4
    omega_d = 2.0 * math.pi / 1.4
    k_d = waves_mod.solve_dispersion(omega_d, depth_m=50.0, g=g)
    H_d = 0.08
    ka = 0.5 * k_d * H_d
    st5 = waves_mod.fenton_stokes5_phase_speed(k_d, H_d, depth_m=50.0, g=g)
    expected_ratio = 1.0 + 0.5 * (ka ** 2) + 0.125 * (ka ** 4)
    assert st5["amplitude_dispersion_ratio"] == pytest.approx(expected_ratio, rel=1e-4)
    lam_d = 2.0 * math.pi / k_d
    assert waves_mod.miche_breaking_height(lam_d, k_d, 50.0) == pytest.approx(0.142 * lam_d, rel=1e-6)

    # JONSWAP (gamma=3.3) and Pierson-Moskowitz (gamma=1.0) spectral energy: 4 * sqrt(m_0) == Hs within 1 %
    Hs, Tp = 3.5, 9.2
    wp = 2.0 * math.pi / Tp
    omega_vec = np.linspace(0.20 * wp, 8.0 * wp, 4000)
    for gam in (1.0, 3.3, 5.0):
        S_w = waves_mod.jonswap_spectrum(omega_vec, Hs_m=Hs, Tp_s=Tp, gamma=gam, g=g)
        m0 = float(np.trapezoid(S_w, omega_vec))
        hs_recovered = 4.0 * math.sqrt(m0)
        assert hs_recovered == pytest.approx(Hs, rel=0.005)


def test_stawave2_rao_resonance_peak_shortwave_asymptote_and_froude_scaling():
    LWL, B, T, CB = 120.0, 20.0, 7.2, 0.65
    V_ms = 7.5
    rho, g = 1025.0, 9.81
    fn = V_ms / math.sqrt(g * LWL)

    lam_over_L = np.linspace(0.20, 3.0, 500)
    lam = lam_over_L * LWL
    omega = np.sqrt(2.0 * np.pi * g / lam)
    rao = waves_mod.added_resistance_rao(omega, LWL, B, T, CB, V_ms, heading_deg=180.0, rho=rho, g=g)
    assert np.all(rao > 0.0)

    peak_idx = int(np.argmax(rao))
    peak_lam_over_L = float(lam_over_L[peak_idx])
    assert 0.85 <= peak_lam_over_L <= 1.25

    # Short-wavelength blunt-bow diffraction asymptotic limit: 0.5 * rho * g * B * f_bow(Fn, CB)
    omega_short = np.array([math.sqrt(2.0 * math.pi * g / (0.03 * LWL))])
    rao_short = float(waves_mod.added_resistance_rao(omega_short, LWL, B, T, CB, V_ms, heading_deg=180.0, rho=rho, g=g)[0])
    expected_asymp = 0.5 * rho * g * B * waves_mod.bow_diffraction_factor(fn, CB)
    assert rao_short == pytest.approx(expected_asymp, rel=0.01)

    # Froude model/ship scaling in wave_kinematics_and_added_resistance
    scale = 25.0
    hyd_model = {
        "hydrostatics": {"LWL": LWL / scale, "BWL": B / scale, "T": T / scale, "CB": CB},
        "domain": {"z_bottom": -6.0 * T / scale},
        "fluids": {"water": {"rho": 998.2}},
        "speed": {"V": V_ms / math.sqrt(scale)},
        "gravity": g,
    }
    cfg_ship = {
        "waves": {
            "enabled": True,
            "spectrum": "irregular_jonswap",
            "wave_height_m": 2.5,
            "wave_period_s": 8.0,
            "heading_deg": 180.0,
            "gamma": 3.3,
            "n_components": 24,
            "at_scale": "ship",
        }
    }
    kin = waves_mod.wave_kinematics_and_added_resistance(cfg_ship, hyd_model, scale=scale, R_calm_N=18.0)
    assert kin["wave_height_model_m"] == pytest.approx(2.5 / scale)
    assert kin["wave_period_model_s"] == pytest.approx(8.0 / math.sqrt(scale))
    assert kin["f_encounter_hz"] > 1.0 / kin["wave_period_model_s"]
    assert kin["R_AW_mean_N"] > 0.0
    assert kin["R_AW_ship_N"] == pytest.approx(kin["R_AW_mean_N"] * (1025.9 / 998.2) * (scale ** 3), rel=1e-5)
    assert kin["sea_margin_wave_pct"] > 0.0


def test_waves_enable_transient_time_step_and_open_channel_velocity_inlet(tmp_path):
    from test_smoke_mock_sessions import make_solver
    from hullres.hydrostatics import compute_parametric_setup

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["waves"]["enabled"] is False
    assert motion_dfbi.is_transient(cfg) is False

    cfg["waves"].update({
        "enabled": True,
        "spectrum": "regular_stokes5",
        "wave_height_m": 0.05,
        "wave_period_s": 1.20,
        "heading_deg": 180.0,
    })
    assert motion_dfbi.is_transient(cfg) is True

    params = compute_parametric_setup(cfg, ROOT / "examples" / "wigley" / "wigley_half.stl", tmp_path / "hydro", stability_curves=False)
    dfbi_p = motion_dfbi.dfbi_parameters(cfg, params)
    wkin = waves_mod.wave_kinematics_and_added_resistance(cfg, params)
    assert dfbi_p["time_step_s"] <= wkin["T_encounter_s"] / 60.0 + 1e-12

    zones = {
        "pressure_inlet": ["inflow_1"],
        "pressure_outlet": ["outflow_1"],
        "wall": ["ship_1"],
        "symmetry": ["side_1", "midplane", "top", "bottom"],
        "interior": ["interface", "interior-fluid"],
        "velocity_inlet": [],
        "outflow": [],
    }
    solver = make_solver(zones)
    manifest = sol.setup_case(cfg, params, "dummy.msh.h5", tmp_path / "solver_reg", solver=solver)

    assert manifest["transient"] is True
    assert manifest["waves"]["enabled"] is True
    assert manifest["waves"]["inlet_type"] == "velocity-inlet"
    assert manifest["waves"]["wave_direction_cfd"] == [1.0, 0.0]
    assert manifest["waves"]["wave_theory"] == "Fifth Order Stokes"
    assert manifest["zones"]["types"]["inflow_1"] == "velocity-inlet"
    solver.settings.setup.boundary_conditions.set_zone_type.assert_any_call(
        zone_list=["inflow_1"], new_type="velocity-inlet",
    )
    saved_man = json.loads((tmp_path / "solver_reg" / "solver_manifest.json").read_text(encoding="utf-8"))
    assert saved_man["waves"]["enabled"] is True

    # Irregular JONSWAP setup check
    cfg_irreg = copy.deepcopy(cfg)
    cfg_irreg["waves"]["spectrum"] = "irregular_jonswap"
    solver2 = make_solver(zones)
    man2 = sol.setup_case(cfg_irreg, params, "dummy.msh.h5", tmp_path / "solver_irreg", solver=solver2)
    assert man2["waves"]["is_irregular"] is True
    assert man2["waves"]["wave_spectrum_fluent"] == "JONSWAP"


# ======================================================================================
# 3. Fluent 2026 R1 GPU Backend, VOF Fallback Chain & Live Open-Water RANS Monitor
# ======================================================================================
def test_gpu_detection_assessment_and_vof_fallback_chain(monkeypatch):
    # Mock nvidia-smi output
    fake_proc = SimpleNamespace(returncode=0, stdout="NVIDIA RTX A5000, 24564, 551.86\n", stderr="")
    monkeypatch.setattr(gpu_mod.subprocess, "run", lambda *a, **k: fake_proc)
    hw = gpu_mod.detect_nvidia_gpu(refresh=True)
    assert hw["available"] is True
    assert hw["count"] == 1
    assert hw["vram_mib"] == 24564
    assert "RTX A5000" in hw["label"]

    a_mrf = gpu_mod.assess_fluent_gpu_mode(stage="openwater_mrf", gpu_requested=True, hw=hw)
    assert a_mrf["native_gpu_supported"] is True
    assert a_mrf["launch_kwargs"] == {"gpu": True}

    a_vof = gpu_mod.assess_fluent_gpu_mode({"solver": {"gpu": True}}, stage="vof", hw=hw)
    assert a_vof["gpu_requested"] is True
    assert a_vof["native_gpu_supported"] is False
    assert a_vof["amg_gpgpu_supported"] is True

    # Fallback Chain 1: Native GPU raises -> AMG GPGPU (-gpgpu=1) succeeds
    calls_1 = []

    def launch_1(**kw):
        calls_1.append(dict(kw))
        if kw.get("gpu"):
            raise RuntimeError("fluent_gpu license unavailable")
        return MagicMock(name="gpgpu_session")

    pf_1 = SimpleNamespace(launch_fluent=launch_1)
    s1 = gpu_mod.launch_solver_with_gpu_fallback(pf_1, {"mode": "solver", "processor_count": 8}, a_vof, log=lambda *_: None)
    assert len(calls_1) == 2
    assert calls_1[0].get("gpu") is True
    assert "-gpgpu=1" in calls_1[1].get("additional_arguments", "")
    assert s1._hullres_gpu["mode"] == "amg_gpgpu" and s1._hullres_gpu["gpu_active"] is True

    # Fallback Chain 2: Native GPU lacks VOF submodels AND -gpgpu=1 raises -> pure CPU MPI succeeds cleanly
    calls_2 = []

    def launch_2(**kw):
        calls_2.append(dict(kw))
        if kw.get("gpu"):
            # Session without vof_parameters on multiphase
            bad_mp = SimpleNamespace()
            return SimpleNamespace(
                settings=SimpleNamespace(setup=SimpleNamespace(models=SimpleNamespace(multiphase=bad_mp))),
                exit=lambda: None,
            )
        if "additional_arguments" in kw:
            raise RuntimeError("CUDA driver mismatch")
        return MagicMock(name="cpu_session")

    pf_2 = SimpleNamespace(launch_fluent=launch_2)
    s2 = gpu_mod.launch_solver_with_gpu_fallback(pf_2, {"mode": "solver", "processor_count": 8}, a_vof, log=lambda *_: None)
    assert len(calls_2) == 3
    assert "gpu" not in calls_2[2] and "additional_arguments" not in calls_2[2]
    assert s2._hullres_gpu["mode"] == "cpu_fallback" and s2._hullres_gpu["gpu_active"] is False

    # Missing nvidia-smi -> graceful CPU assessment
    def raise_fnf(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(gpu_mod.subprocess, "run", raise_fnf)
    hw_none = gpu_mod.detect_nvidia_gpu(refresh=True)
    assert hw_none["available"] is False and hw_none["count"] == 0


def test_openwater_cfd_gpu_config_and_live_monitor_callback(tmp_path, monkeypatch):
    import sys

    from hullres.blade.spec import BladeGeometry, OperatingCondition, RadialStation

    cfg_ow = cfd_ow.OpenWaterCFDConfig(
        mode="single_mrf",
        gpu=True,
        enable_cavitation=False,
        auto_pitch_trim=False,
        iterations_per_J=12,
        processor_count=4,
    )
    assert cfg_ow.gpu is True

    xi = np.linspace(0.0, 1.0, 11)
    zeros = np.zeros_like(xi)
    stations = [
        RadialStation(
            r_over_R=r, r_m=0.5 * 0.25 * r, chord_m=0.06, pitch_m=0.25, pitch_over_D=1.0,
            phi_rad=math.atan(1.0 / (math.pi * r)), rake_gen_m=0.0, skew_rad=0.0, skew_deg=0.0,
            t_max_m=0.005, t_over_c=0.083, camber_max_m=0.001, f_over_c=0.016,
            xi=xi, y_camber=zeros, y_thick=zeros + 0.002, s_upper=xi - 0.5, y_upper=zeros + 0.002,
            s_lower=xi - 0.5, y_lower=zeros - 0.002,
        )
        for r in (0.25, 0.50, 0.70, 0.95)
    ]
    geom = BladeGeometry(Z=4, D_m=0.25, hub_ratio=0.18, hand="right", kind="fpp", stations=stations)
    cond = OperatingCondition(ship_speed_ms=2.0, thrust_req_N=45.0, shaft_rpm=600.0, wake_fraction_eff=0.1, rho=998.2, mu=1.0e-3)

    rotor_step = tmp_path / "rotor.step"
    rotor_step.write_text("STEP", encoding="utf-8")

    monkeypatch.setattr(cfd_ow, "build_openwater_domain_cad", lambda *a, **k: {
        "domain_step": str(tmp_path / "dom.step"),
        "domain_stl": None,
        "mode": "single_mrf",
    })
    monkeypatch.setattr(gpu_mod, "detect_nvidia_gpu", lambda refresh=False: {
        "available": True, "count": 1, "name": "Fake GPU", "vram_mib": 16384, "driver": "550.0", "label": "Fake GPU", "devices": [],
    })

    launch_calls = []
    tr_callbacks = []

    def make_mock_meshing():
        m = MagicMock(name="meshing")
        m.meshing_utilities.get_all_objects.return_value = ["dom"]
        m.meshing_utilities.get_labels.return_value = ["inflow", "outflow", "outer_slip", "rotor_wall"]
        m.tui.file.write_mesh.side_effect = lambda p: Path(p).write_text("msh", encoding="utf-8")
        return m

    def make_mock_solver():
        s = MagicMock(name="gpu_solver")
        bc = s.settings.setup.boundary_conditions
        bc.wall.get_object_names.return_value = ["rotor_wall"]
        bc.velocity_inlet.get_object_names.return_value = ["inflow"]
        bc.pressure_outlet.get_object_names.return_value = ["outflow"]
        bc.symmetry.get_object_names.return_value = ["outer_slip"]
        s.settings.setup.cell_zone_conditions.fluid.get_object_names.return_value = ["fluid_rotating"]
        s.settings.setup.materials.fluid.get_object_names.return_value = ["water-liquid"]
        rd = s.settings.solution.report_definitions
        rd.force.get_object_names.return_value = ["thrust_prop"]
        rd.moment.get_object_names.return_value = ["torque_prop"]
        rd.compute.side_effect = lambda report_defs: [{report_defs[0]: [44.2 if "thrust" in report_defs[0] else 1.85]}]
        s.transcript.register_callback.side_effect = lambda cb: tr_callbacks.append(cb)

        def _iterate(iter_count=1):
            for cb in tr_callbacks:
                cb("   3   2.50e-04   8.10e-05   7.90e-05   6.20e-05\n")

        s.settings.solution.run_calculation.iterate.side_effect = _iterate
        return s

    def fake_launch_fluent(**kw):
        launch_calls.append(dict(kw))
        if kw.get("mode") == "meshing":
            return make_mock_meshing()
        return make_mock_solver()

    fake_pyfluent = SimpleNamespace(launch_fluent=fake_launch_fluent)
    monkeypatch.setitem(sys.modules, "ansys", SimpleNamespace(fluent=SimpleNamespace(core=fake_pyfluent)))
    monkeypatch.setitem(sys.modules, "ansys.fluent", SimpleNamespace(core=fake_pyfluent))
    monkeypatch.setitem(sys.modules, "ansys.fluent.core", fake_pyfluent)

    live_events = []
    rep = cfd_ow.run_openwater_rans_signoff(
        geom,
        cond,
        tmp_path / "ow_out",
        rotor_step_path=rotor_step,
        cfg=cfg_ow,
        live_monitor_cb=live_events.append,
    )

    solver_launches = [c for c in launch_calls if c.get("mode") == "solver"]
    assert len(solver_launches) == 1 and solver_launches[0].get("gpu") is True
    assert rep["gpu_active"] is True
    assert len(live_events) >= 3
    last_ev = live_events[-1]
    assert last_ev["iteration"] == 12
    assert last_ev["gpu_active"] is True
    assert last_ev["KT"] > 0.0 and last_ev["10KQ"] > 0.0
    assert last_ev["KT_target"] > 0.0
    assert last_ev["continuity"] == pytest.approx(2.50e-4)
    assert last_ev["momentum"] == pytest.approx(8.10e-5)
