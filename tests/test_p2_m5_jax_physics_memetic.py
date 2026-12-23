"""Milestone P2-5 Verification Suite: Differentiable `@jax.jit` Physics & Hybrid Memetic Optimizer.

Verifies:
1. Exact analytical JAX Jacobians (`jax.jacfwd`) vs central finite differences (`< 1e-6` tolerance, `0` NaNs)
   across both `DifferentiablePropForgePhysics` (open-water & Kort-ducted) and `build_maritime_studio_12d_jax_polisher`.
2. 2-Stage Hybrid Memetic Optimization (`NSGA-II` global exploration + JAX-Adjoint `SLSQP` local Pareto polishing):
   - `0%` 3D `manifold3d` geometry crash rate (`0` open boundary edges),
   - `< 0.05%` (`< 5e-4`) relative thrust equality error on Stage-2 polished Pareto designs,
   - Strict Pareto Hypervolume improvement (`stage2_hypervolume > stage1_hypervolume`).
3. End-to-end integration into Adriti Maritime Studio `hullres.blade.pymoo_opt.run_pymoo_zero_failure_optimization`
   (`algorithm_name="memetic_nsga2"`).
"""

from __future__ import annotations

import numpy as np

from hullres.blade.pymoo_opt import run_pymoo_zero_failure_optimization
from hullres.blade.radial_nurbs import RadialNURBSParameters, build_geometry_from_radial_nurbs
from hullres.blade.spec import BladeDesignSpec, OperatingCondition
from hullres.blade.wake_scaling import WakeField3D
from propforge.gates_and_physics.jax_physics import (
    DifferentiablePropForgePhysics,
    build_maritime_studio_12d_jax_polisher,
)
from propforge.optimization.memetic_driver import (
    MemeticOptimizationConfig,
    run_memetic_multiobjective_optimization,
)
from propforge.schema.presets import high_skew_5blade_merchant, kort_nozzle_ducted_thruster


def _assert_jacobian_matches_central_fd(
    eval_fn,
    jacs: dict[str, np.ndarray],
    x0: np.ndarray,
    keys_to_check: tuple[str, ...],
    *,
    eps: float = 1.0e-6,
    tol: float = 1.0e-6,
) -> float:
    fd_jacs = {k: np.zeros_like(x0, dtype=np.float64) for k in keys_to_check}
    for j in range(x0.size):
        xp = x0.copy()
        xm = x0.copy()
        xp[j] += eps
        xm[j] -= eps
        vp = eval_fn(xp)
        vm = eval_fn(xm)
        for k in keys_to_check:
            fd_jacs[k][j] = (float(vp[k]) - float(vm[k])) / (2.0 * eps)

    max_norm_err = 0.0
    for k in keys_to_check:
        g_jax = np.asarray(jacs[k], dtype=np.float64)
        g_fd = fd_jacs[k]
        assert np.all(np.isfinite(g_jax)), f"Non-finite JAX gradient in {k}: {g_jax}"
        denom = np.maximum(1.0, np.abs(g_fd))
        err = float(np.max(np.abs(g_jax - g_fd) / denom))
        max_norm_err = max(max_norm_err, err)
        assert err < tol, f"Jacobian mismatch for '{k}': normalized max error {err:.3e} >= {tol:.1e}"
    return max_norm_err


def test_jax_physics_analytical_jacobian_vs_central_fd() -> None:
    keys = (
        "eta_0",
        "K_T",
        "ten_K_Q",
        "P_D_kW",
        "cavitation_penalty",
        "dp_1BPF_kPa",
        "min_burrill_margin_pct",
        "c2_unfairness",
        "thrust_signed_rel_err",
        "g_dnv_025",
        "g_dnv_060",
        "g_root_stress",
    )
    for spec_fn in (high_skew_5blade_merchant, kort_nozzle_ducted_thruster):
        spec = spec_fn()
        phys = DifferentiablePropForgePhysics(spec)
        p0 = spec.pack_design_vector(include_locked=False)
        vals, jacs = phys.evaluate_with_jacobian(p0)
        for k, v in vals.items():
            assert np.isfinite(v), f"Non-finite scalar '{k}' on {spec.preset_id}"
        max_err = _assert_jacobian_matches_central_fd(
            lambda pv: phys.evaluate(pv),
            jacs,
            p0,
            keys,
            eps=1.0e-6,
            tol=1.0e-6,
        )
        print(f"[P2-5] {spec.preset_id} JAX vs Central-FD max normalized Jacobian error = {max_err:.3e}")

    # Also verify Adriti Maritime Studio 13-D NURBS + explicit pd_07 polisher Jacobian
    cond = OperatingCondition(ship_speed_ms=9.5, thrust_req_N=420_000.0, shaft_rpm=118.0, shaft_immersion_m=5.2)
    ms_spec = BladeDesignSpec(Z=5, D_m=5.4, max_skew_deg=36.0, allow_tip_rake=True)
    wake = WakeField3D.single_screw_parametric(w_mean=0.24)
    base_nurbs = RadialNURBSParameters(Z=5, D_m=5.4, hub_ratio=0.19, rpm=118.0, ae_a0=0.66, pd_07=1.02)
    eval_13, eval_jac_13 = build_maritime_studio_12d_jax_polisher(
        base_nurbs, ms_spec, cond, wake, is_ducted=False, free_rpm=False
    )
    z0 = np.array([0.66, -0.04, -0.06, 1.01, 0.01, 26.0, -0.16, 0.008, 1.00, 0.70, 0.24, 1.0, 1.02], dtype=np.float64)
    v13, j13 = eval_jac_13(z0)
    for k, val in v13.items():
        assert np.isfinite(val)
    max_err_13 = _assert_jacobian_matches_central_fd(
        eval_13,
        j13,
        z0,
        ("P_D_kW", "dp_1BPF_kPa", "f3_cav_fillet", "T_eval_N", "thrust_signed_rel_err", "fairness_energy"),
        eps=1.0e-6,
        tol=1.0e-6,
    )
    print(f"[P2-5] Maritime Studio 13-D polisher JAX vs Central-FD max error = {max_err_13:.3e}")


def test_hybrid_memetic_optimizer_hypervolume_and_strict_thrust() -> None:
    spec = high_skew_5blade_merchant()
    cfg = MemeticOptimizationConfig(
        algorithm="nsga2",
        n_stage1_evaluations=36,
        pop_size=12,
        k_polish_seeds=4,
        slsqp_maxiter=45,
        stage1_thrust_tol_rel=0.10,
        polished_thrust_tol_rel=5.0e-4,
        verify_3d_manifold=True,
        seed=42,
    )
    res = run_memetic_multiobjective_optimization(spec, cfg)
    print(
        f"[P2-5] Memetic result: crashes={res.n_crashes} ({res.crash_rate_pct}%), "
        f"polished={res.n_stage2_polished}, HV_s1={res.stage1_hypervolume:.5f} -> HV_s2={res.stage2_hypervolume:.5f} "
        f"(+{res.hypervolume_gain:.5f}), eta_s1={res.stage1_best_eta_0:.5f} -> eta_s2={res.stage2_best_eta_0:.5f}, "
        f"max_polished_thrust_err={res.max_polished_thrust_rel_error:.3e}"
    )

    assert res.n_crashes == 0
    assert res.crash_rate_pct == 0.0
    assert res.n_stage2_polished >= 3
    assert res.max_polished_thrust_rel_error < 5.0e-4, (
        f"Expected < 0.05% (5e-4) thrust error on polished designs, got {res.max_polished_thrust_rel_error:.3e}"
    )
    assert res.stage2_hypervolume > res.stage1_hypervolume, (
        f"Expected Stage-2 JAX-SLSQP polishing to strictly increase Pareto HV: "
        f"{res.stage1_hypervolume:.6f} -> {res.stage2_hypervolume:.6f}"
    )
    assert res.stage2_best_eta_0 >= res.stage1_best_eta_0 - 1.0e-6
    assert all(bool(r["watertight_2manifold"]) and int(r["open_edges"]) == 0 for r in res.pareto_front)


def test_maritime_studio_pymoo_memetic_integration() -> None:
    cond = OperatingCondition(ship_speed_ms=9.2, thrust_req_N=390_000.0, shaft_rpm=116.0, shaft_immersion_m=5.0)
    ms_spec = BladeDesignSpec(Z=5, D_m=5.2, max_skew_deg=34.0, allow_tip_rake=True)
    wake = WakeField3D.single_screw_parametric(w_mean=0.23)
    base_nurbs = RadialNURBSParameters(Z=5, D_m=5.2, hub_ratio=0.19, rpm=116.0, ae_a0=0.65, pd_07=1.00)
    base_geom = build_geometry_from_radial_nurbs(base_nurbs, ms_spec, cond, wake)

    out = run_pymoo_zero_failure_optimization(
        base_geom,
        ms_spec,
        cond,
        wake,
        algorithm_name="memetic_nsga2",
        pop_size=12,
        n_gen=3,
    )
    print(
        f"[P2-5] Maritime Studio memetic_nsga2: evals={out['n_total_evaluated']}, "
        f"polished={out['memetic_polished_count']}, HV={out['stage1_hypervolume']:.4f}->{out['stage2_hypervolume']:.4f}, "
        f"P_D={out['baseline_P_D_kW']:.1f}->{out['optimized_P_D_kW']:.1f} kW"
    )
    assert out["cad_failures"] == 0
    assert out["zero_failure_rate_pct"] == 100.0
    assert out["algorithm"] == "memetic_nsga2"
    assert out["memetic_polished_count"] >= 1
    assert out["stage2_hypervolume"] >= out["stage1_hypervolume"] - 1.0e-9
    assert out["best_geometry"].Z == 5
