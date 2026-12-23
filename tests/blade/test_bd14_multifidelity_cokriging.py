"""Verification suite for BD-14: Kennedy & O'Hagan (2000) / Forrester, Sóbester & Keane (2007)
Multi-Fidelity Autoregressive Co-Kriging Surrogate & Bayesian Expected-Constrained-Improvement (``ECI``)
Propeller Optimizer fusing dense 3D Morino BEM with sparse Viscous 3D RANS.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from hullres.blade import fspline, strength
from hullres.blade.multifidelity import (
    CoKrigingSurrogate,
    KrigingSurrogate,
    evaluate_viscous_rans_fidelity,
    expected_constrained_improvement,
    run_multifidelity_bem_rans_optimization,
)
from hullres.blade.spec import BladeDesignSpec, MultiFidelitySpec, OperatingCondition
from hullres.blade.wake_scaling import WakeField3D


def test_forrester_2007_1d_cokriging_benchmark():
    """Test 1: Classic 1D Forrester, Sóbester & Keane (2007) benchmark:
      f_hf(x) = (6x - 2)^2 * sin(12x - 4)
      f_lf(x) = 0.5 * f_hf(x) + 10*(x - 0.5) - 5   =>  exact rho = 2.0, delta(x) = -20x + 20.
    With 11 LF points + 4 HF points, verify CoKrigingSurrogate:
      - recovers 1.7 < rho < 2.3,
      - achieves global RMSE < 0.35 (vastly beating 4-point HF-only Kriging!),
      - interpolates X_hf to < 1e-3 and collapses std_hf at the 4 HF nodes while growing away from X_hf.
    """
    f_hf = lambda x: ((6.0 * x - 2.0) ** 2) * np.sin(12.0 * x - 4.0)
    f_lf = lambda x: 0.5 * f_hf(x) + 10.0 * (x - 0.5) - 5.0

    X_lf = np.linspace(0.0, 1.0, 11)[:, None]
    X_hf = np.array([0.0, 0.4, 0.6, 1.0], dtype=float)[:, None]
    y_lf = f_lf(X_lf[:, 0])
    y_hf = f_hf(X_hf[:, 0])

    ck = CoKrigingSurrogate(bounds=([0.0], [1.0]), seed=2026).fit(X_lf, y_lf, X_hf, y_hf)
    krig_hf_only = KrigingSurrogate(bounds=([0.0], [1.0]), seed=2026).fit(X_hf, y_hf)

    # 1. Autoregressive scaling factor rho ~ 2.0
    assert 1.7 < ck.rho < 2.3, f"Expected rho ~ 2.0, got {ck.rho:.4f}"
    assert ck.nugget_d < 1e-6

    # 2. Global accuracy on dense 201-point test grid vs HF-only Kriging
    X_test = np.linspace(0.0, 1.0, 201)[:, None]
    y_true = f_hf(X_test[:, 0])
    mean_ck, std_ck = ck.predict(X_test)
    mean_hf_only, _ = krig_hf_only.predict(X_test)

    rmse_ck = float(np.sqrt(np.mean((mean_ck - y_true) ** 2)))
    rmse_hf_only = float(np.sqrt(np.mean((mean_hf_only - y_true) ** 2)))
    assert rmse_ck < 0.35, f"Expected Co-Kriging RMSE < 0.35, got {rmse_ck:.4f}"
    assert rmse_ck < 0.15 * rmse_hf_only, (
        f"Co-Kriging RMSE ({rmse_ck:.4f}) must vastly beat 4-point HF-only Kriging ({rmse_hf_only:.4f})"
    )

    # 3. Exact noiseless interpolation & posterior uncertainty collapse at X_hf vs interior unvisited points
    mean_at_hf, std_at_hf = ck.predict(X_hf)
    assert float(np.max(np.abs(mean_at_hf - y_hf))) < 1.0e-3
    assert float(np.max(std_at_hf)) < 1.0e-2

    X_away = np.array([[0.20], [0.76], [0.85]])
    _, std_away = ck.predict(X_away)
    assert np.all(std_away > 10.0 * float(np.max(std_at_hf)))

    # 4. Analytical Dubrule Leave-One-HF-Out Cross-Validation R^2
    r2_loo = ck.loocv_r2()
    assert np.isfinite(r2_loo) and r2_loo > 0.85


def test_multidimensional_d6_cokriging_and_eci_acquisition():
    """Test 2: Multi-dimensional (d = 6) CoKrigingSurrogate + Expected Constrained Improvement (ECI):
      - Verifies d=6 ARD Matérn-5/2 Co-Kriging exact interpolation & uncertainty structure,
      - Verifies ECI >= 0 everywhere, collapses at already-evaluated HF sites and infeasible regions,
        and peaks in the promising feasible basin with uncertainty.
    """
    d = 6
    lb = np.zeros(d, dtype=float)
    ub = np.ones(d, dtype=float)

    # Smooth 6D multi-fidelity response with:
    # - True feasible minimum near x_feas_opt = [0.22, 0.22, 0.35, 0.50, 0.50, 0.50] (x0 + x1 = 0.44 <= 0.95),
    # - Deeper deceptive infeasible minimum near x_infeas_trap = [0.88, 0.88, 0.35, 0.50, 0.50, 0.50] (x0 + x1 = 1.76 > 0.95).
    x_feas_opt = np.array([0.22, 0.22, 0.35, 0.50, 0.50, 0.50])
    x_infeas_trap = np.array([0.88, 0.88, 0.35, 0.50, 0.50, 0.50])
    weights = np.array([18.0, 18.0, 10.0, 4.0, 3.0, 2.0])

    def _obj_lf(X: np.ndarray) -> np.ndarray:
        q_feas = np.sum(weights[None, :] * ((X - x_feas_opt[None, :]) ** 2), axis=1)
        q_trap = np.sum(weights[None, :] * ((X - x_infeas_trap[None, :]) ** 2), axis=1)
        # Smooth two-basin landscape across all of [0, 1]^6
        return 80.0 + np.minimum(q_feas, q_trap - 6.0)

    def _obj_hf(X: np.ndarray) -> np.ndarray:
        return 1.20 * _obj_lf(X) + 4.0 * (X[:, 0] - 0.5) - 2.0 * X[:, 2] + 6.0

    def _con_lf(X: np.ndarray) -> np.ndarray:
        return X[:, 0] + X[:, 1]  # limit <= 0.95

    def _con_hf(X: np.ndarray) -> np.ndarray:
        return 1.02 * _con_lf(X) + 0.02

    from scipy.stats import qmc

    X_lf = qmc.Sobol(d=d, scramble=True, seed=1402).random_base2(m=6)  # 64 space-filling LF points in [0, 1]^6
    X_lf[0] = x_feas_opt
    X_lf[1] = x_infeas_trap

    # Sparse HF set leaves the feasible optimum region unvisited by HF (nearest HF feasible point is at [0.46, 0.42, ...])
    X_hf = np.array([
        x_infeas_trap,
        [0.46, 0.42, 0.55, 0.60, 0.45, 0.55],
        [0.15, 0.68, 0.70, 0.30, 0.60, 0.40],
        [0.65, 0.20, 0.65, 0.70, 0.35, 0.65],
        [0.50, 0.55, 0.25, 0.40, 0.70, 0.30],
        [0.75, 0.65, 0.80, 0.25, 0.50, 0.75],
    ], dtype=float)
    X_lf = np.vstack([X_lf, X_hf[1:]])

    y_lf = _obj_lf(X_lf)
    y_hf = _obj_hf(X_hf)
    g_lf = _con_lf(X_lf)
    g_hf = _con_hf(X_hf)

    ck_obj = CoKrigingSurrogate(bounds=(lb, ub), ard=True, seed=42).fit(X_lf, y_lf, X_hf, y_hf)
    ck_con = CoKrigingSurrogate(bounds=(lb, ub), ard=True, seed=43).fit(X_lf, g_lf, X_hf, g_hf)

    assert ck_obj.lengthscales_lf.shape == (6,)
    assert ck_obj.C_matrix is not None and ck_obj.C_matrix.shape == (len(X_lf) + len(X_hf), len(X_lf) + len(X_hf))

    mu_hf_train, sd_hf_train = ck_obj.predict(X_hf)
    assert float(np.max(np.abs(mu_hf_train - y_hf))) < 1.0e-3
    assert float(np.max(sd_hf_train)) < 1.0e-2

    rng = np.random.default_rng(1402)
    g_limit = 0.95
    feas_mask_train = g_hf <= g_limit
    y_best_feas = float(np.min(y_hf[feas_mask_train]))

    X_pool = np.vstack([
        x_feas_opt[None, :],                # idx 0: promising unvisited feasible optimum
        x_infeas_trap[None, :],             # idx 1: deeper objective but strictly infeasible trap
        X_hf,                               # idx 2..7: already evaluated HF points
        rng.uniform(0.0, 1.0, size=(200, d)),
    ])
    mu_o, sd_o = ck_obj.predict(X_pool)
    mu_g, sd_g = ck_con.predict(X_pool)
    assert np.all(sd_o[:1] > float(np.max(sd_hf_train)) * 5.0)

    eci, ei, p_feas = expected_constrained_improvement(
        mu_o, sd_o, y_best_feas, constraints=[(mu_g, sd_g, g_limit)]
    )

    assert np.all(eci >= 0.0)
    assert np.all(np.isfinite(eci))
    # Unvisited feasible basin point has high feasibility probability and strong positive ECI
    assert p_feas[0] > 0.85
    assert eci[0] > 0.5
    # Infeasible trap has near-zero feasibility probability -> ECI suppressed!
    assert p_feas[1] < 0.05
    assert eci[1] < 0.05 * eci[0]
    # Already-visited feasible HF nodes have collapsed std -> near-zero ECI
    assert float(np.max(eci[2 : 2 + len(X_hf)])) < 0.05 * float(eci[0])
    # Top ECI point in entire pool lies in the feasible domain (x0 + x1 <= 1.05)
    best_cand = X_pool[int(np.argmax(eci))]
    assert float(best_cand[0] + best_cand[1]) <= 1.05


def _make_baseline_propeller_problem():
    """Construct a realistic single-screw merchant ship baseline propeller + 3D hull wake."""
    spec = BladeDesignSpec(
        kind="fpp",
        Z=5,
        D_m=3.80,
        hub_ratio=0.18,
        material="Cu3_NAB",
        class_society="DNV+ABS",
        ice_class="none",
        max_skew_deg=34.0,
        optimize_skew=True,
        allow_tip_rake=True,
        max_back_cavitation_pct=8.0,
        max_pressure_pulse_kPa=3.2,
        surface_roughness_kp_m=30.0e-6,
        n_radial=13,
        conditions=[
            OperatingCondition(
                name="design",
                ship_speed_ms=8.2,
                thrust_req_N=265_000.0,
                shaft_rpm=122.0,
                wake_fraction_eff=0.25,
                thrust_deduction=0.18,
                shaft_immersion_m=4.6,
            )
        ],
    )
    cond = spec.primary_condition
    wake = WakeField3D.single_screw_parametric(
        w_mean=cond.wake_fraction_eff, hub_ratio=spec.hub_ratio, n_radial=13, hand=spec.hand
    )
    # Baseline Design 000: standard zero-tip-rake, somewhat wide-bladed rotor with room for viscous improvement
    p_base = fspline.FSplineBladeParameters(
        Z=5,
        D_m=3.80,
        hub_ratio=0.18,
        rpm=122.0,
        pd_07=1.02,
        dpd_root=-0.03,
        dpd_tip=-0.06,
        ae_a0=0.72,
        r_cmax=0.68,
        c_root_ratio=0.64,
        skew_tip_deg=22.0,
        tip_rake_over_D=0.0,
        camber_scale=1.06,
    )
    geom_base = fspline.build_fspline_geometry(p_base, spec, cond, wake)
    return geom_base, spec, cond, wake


def test_end_to_end_multifidelity_bem_rans_propeller_optimization(tmp_path: Path):
    """Test 3: End-to-end propeller optimization (`n_lf_samples=12, n_hf_init=3, n_hf_infill=2`):
      - Verifies HF power of optimized blade <= Baseline Design 000 HF power,
      - Verifies pressure-pulse, cavitation, thrust-trim, and DNV+ABS scantling constraints are satisfied,
      - Verifies 4-panel diagnostic PNG `propeller_multifidelity_cokriging.png` is written.
    """
    geom_base, spec, cond, wake = _make_baseline_propeller_problem()
    mf_cfg = MultiFidelitySpec(
        enabled=True,
        n_lf_samples=12,
        n_hf_init=3,
        n_hf_infill=2,
        hf_mode="rans_calibrated_viscous",
    )
    out_dir = tmp_path / "mf_bem_rans_opt"
    logs: List[str] = []

    best_geom, rep = run_multifidelity_bem_rans_optimization(
        geom_base,
        spec,
        wake,
        mf_spec=mf_cfg,
        out_dir=out_dir,
        progress_cb=logs.append,
    )

    assert len(logs) >= 3
    assert rep["enabled"] is True
    assert rep["n_hf_init"] == 3
    assert rep["n_hf_infill"] == 2
    assert rep["n_hf_evaluated"] == 5
    # 1 baseline + 12 Sobol + 2 infill LF evaluations = 15
    assert rep["n_lf_evaluated"] == 15

    p_hf_base = float(rep["baseline_hf"]["P_D_kW"])
    p_hf_opt = float(rep["optimum_hf"]["P_D_kW"])
    assert p_hf_opt <= p_hf_base, f"Optimized HF power {p_hf_opt:.2f} kW exceeded baseline {p_hf_base:.2f} kW!"
    assert p_hf_opt < p_hf_base  # Strictly improves over unoptimized high-AE/A0 zero-tip-rake baseline

    # Constraints satisfied on HF RANS optimum
    assert rep["constraints_satisfied"] is True
    assert float(rep["optimum_hf"]["dp_1BPF_kPa"]) <= spec.max_pressure_pulse_kPa
    assert float(rep["optimum_hf"]["back_cavitation_pct"]) <= spec.max_back_cavitation_pct
    assert float(rep["optimum_hf"]["kt_rel_err"]) <= 0.025

    # Verify DNV+ABS class scantlings directly on returned best_geom
    sc_check = strength.evaluate_geometry_scantlings(
        best_geom,
        P_kW=p_hf_opt,
        N_rpm=float(cond.shaft_rpm or 122.0),
        material=spec.material,
        class_society=spec.class_society,
        ice_class=spec.ice_class,
        include_foundry_allowance=True,
    )
    assert sc_check["scantlings_passed"] is True

    # Diagnostic 4-panel PNG written
    png_file = Path(rep["diagnostic_png"])
    assert png_file.name == "propeller_multifidelity_cokriging.png"
    assert png_file.is_file() and png_file.stat().st_size > 15_000


def test_custom_hf_fn_external_cfd_hook_integration(tmp_path: Path):
    """Test 4: Verify external CFD/RANS callback `custom_hf_fn` integration in both
    `evaluate_viscous_rans_fidelity` and `run_multifidelity_bem_rans_optimization`.
    """
    geom_base, spec, cond, wake = _make_baseline_propeller_problem()
    call_log: List[Dict[str, float]] = []

    def _external_rans_hook(geom, cond_in) -> Dict[str, Any]:
        ae = float(geom.expanded_area_ratio)
        sk = float(geom.skew_tip_deg)
        meta_p = (geom.metadata or {}).get("fspline_params") or {}
        trk = float(meta_p.get("tip_rake_over_D", 0.0))

        # Synthetic external RANS law rewarding lower AE/A0 (~0.56), higher skew (~30 deg), and Kappel tip-rake (~0.015)
        p_rans_kw = (
            2380.0
            + 420.0 * ((ae - 0.56) ** 2) * 10.0
            - 18.0 * min(max(trk, 0.0), 0.020) / 0.015
            - 0.65 * (sk - 22.0)
        )
        dp_pulse = max(0.65, 2.25 - 0.035 * (sk - 20.0) - 8.0 * abs(trk))
        cav_pct = max(0.4, 2.8 + 18.0 * max(0.54 - ae, 0.0))
        call_log.append({"AE_A0": ae, "P_D_kW": p_rans_kw})
        return {
            "P_D_kW": p_rans_kw,
            "dp_1BPF_kPa": dp_pulse,
            "back_cavitation_pct": cav_pct,
            "custom_solver_tag": "External_StarCCM_or_Fluent_Hook",
            "kt_rel_err": 0.001,
        }

    # Direct single-point call check
    single_hf = evaluate_viscous_rans_fidelity(geom_base, cond, wake, custom_hf_fn=_external_rans_hook)
    assert single_hf["hf_mode"] == "custom_hf_callback"
    assert single_hf["custom_solver_tag"] == "External_StarCCM_or_Fluent_Hook"
    assert len(call_log) == 1

    call_log.clear()
    mf_cfg = MultiFidelitySpec(enabled=True, n_lf_samples=8, n_hf_init=3, n_hf_infill=2)
    best_geom, rep = run_multifidelity_bem_rans_optimization(
        geom_base,
        spec,
        wake,
        mf_spec=mf_cfg,
        out_dir=tmp_path / "custom_hook_opt",
        custom_hf_fn=_external_rans_hook,
    )

    assert len(call_log) == 5  # 3 anchors + 2 ECI infills
    assert rep["hf_mode"] == "custom_hf_callback"
    assert rep["optimum_hf"]["custom_solver_tag"] == "External_StarCCM_or_Fluent_Hook"
    assert float(rep["optimum_hf"]["P_D_kW"]) < float(rep["baseline_hf"]["P_D_kW"])
    assert best_geom.Z == geom_base.Z
