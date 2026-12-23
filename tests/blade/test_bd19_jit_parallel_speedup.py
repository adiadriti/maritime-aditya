"""
test_bd19_jit_parallel_speedup.py — Automated verification of:
1. IEEE-754 double-precision Numba JIT 3D Morino BEM influence & disk-induction kernels (`bem3d.py`),
2. Numba JIT 10-node quadratic tetrahedral (`Tet10`) stiffness, mass, body-force & stress-recovery kernels (`strength.py`),
3. Multi-threaded Sobol DoE, parallel 3D BEM Pareto promotion, Clickable-Pareto `candidates` export,
   2D `(nt, nr)` sheet-cavity thickness maps (`delta_cav_back_2d_mm` / `delta_cav_face_2d_mm`), and
   closed-loop `MITIG` candidate promotion (`optimizer.py`, `cavitation_urn.py`, `loop.py`).
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

from hullres.blade import (
    bem3d,
    benchmarks,
    design_propeller,
    run_parametric_optimization,
    spec,
    strength,
    wake_scaling,
)

REQUIRED_CANDIDATE_KEYS = {
    "id",
    "stage",
    "Z",
    "D_m",
    "rpm",
    "AE_A0",
    "P_D_07R",
    "skew_tip_deg",
    "tip_rake_over_D",
    "P_D_kW",
    "dp_1BPF_kPa",
    "back_cavitation_pct",
    "eta_0",
    "eta_D",
    "feasible",
    "is_pareto",
    "is_winner",
    "params",
}


def test_bd19_1_njit_bem_panel_influence_matrices_exact_equivalence():
    assert bem3d._HAS_NUMBA is True, "Expected Numba to be active in the blade venv"
    bem3d.warmup_bem_jit()

    geom = benchmarks.build_dtmb_p4382(15)
    mesh = bem3d.build_bem_mesh(geom, n_rad=12, n_chord_half=16, include_hub=True)

    eval_pts = np.ascontiguousarray(mesh.interior_pts, dtype=np.float64)
    src_quads = np.ascontiguousarray(mesh.quads, dtype=np.float64)
    src_centers = np.ascontiguousarray(mesh.centers, dtype=np.float64)
    src_normals = np.ascontiguousarray(mesh.normals, dtype=np.float64)
    src_areas = np.ascontiguousarray(mesh.areas, dtype=np.float64)
    src_diags = np.ascontiguousarray(mesh.diags, dtype=np.float64)

    t0 = time.perf_counter()
    D_np, S_np = bem3d._numpy_panel_influence_matrices(
        eval_pts, src_quads, src_centers, src_normals, src_areas, src_diags,
        compute_source=True, far_ratio=3.0,
    )
    t_np = time.perf_counter() - t0

    t1 = time.perf_counter()
    D_jit, S_jit = bem3d._njit_panel_influence_matrices(
        eval_pts, src_quads, src_centers, src_normals, src_areas, src_diags, True, 3.0,
    )
    t_jit = time.perf_counter() - t1

    assert S_np is not None
    d_vec = src_centers[None, :, :] - eval_pts[:, None, :]
    dist2 = np.einsum("mnd,mnd->mn", d_vec, d_vec)
    near_mask = dist2 <= (3.0 * src_diags[None, :]) ** 2
    far_mask = ~near_mask
    assert int(np.sum(near_mask)) > 500
    assert int(np.sum(far_mask)) > 500

    assert float(np.max(np.abs(D_jit[near_mask] - D_np[near_mask]))) < 1.0e-12
    assert float(np.max(np.abs(D_jit[far_mask] - D_np[far_mask]))) < 1.0e-12
    assert float(np.max(np.abs(S_jit[near_mask] - S_np[near_mask]))) < 1.0e-12
    assert float(np.max(np.abs(S_jit[far_mask] - S_np[far_mask]))) < 1.0e-12
    assert t_jit < t_np

    # Verify wake influence (compute_source=False) as well
    wq = np.ascontiguousarray(mesh.wake_quads.reshape(-1, 4, 3), dtype=np.float64)
    wc = np.ascontiguousarray(mesh.wake_centers.reshape(-1, 3), dtype=np.float64)
    wn = np.ascontiguousarray(mesh.wake_normals.reshape(-1, 3), dtype=np.float64)
    wa = np.ascontiguousarray(mesh.wake_areas.reshape(-1), dtype=np.float64)
    wd = np.ascontiguousarray(mesh.wake_diags.reshape(-1), dtype=np.float64)

    Dw_np, Sw_np = bem3d._numpy_panel_influence_matrices(
        eval_pts, wq, wc, wn, wa, wd, compute_source=False, far_ratio=3.0,
    )
    Dw_jit, Sw_jit = bem3d._njit_panel_influence_matrices(
        eval_pts, wq, wc, wn, wa, wd, False, 3.0,
    )
    assert Sw_np is None
    assert Sw_jit.size == 0
    assert float(np.max(np.abs(Dw_jit - Dw_np))) < 1.0e-12


def test_bd19_2_njit_tet10_fem_exact_equivalence_and_speed():
    assert strength._HAS_NUMBA is True
    strength.warmup_fem_jit()

    geom = benchmarks.build_dtmb_p4119(13)

    t0 = time.perf_counter()
    fem_jit = strength.solve_blade_fem_tet10(
        geom,
        rpm=600.0,
        thrust_total_N=52.0,
        torque_total_Nm=2.8,
        material="Cu3_NAB",
        n_rad_el=8,
        n_chord_el=8,
        n_thick_el=2,
        use_numba=True,
    )
    t_jit = time.perf_counter() - t0

    t1 = time.perf_counter()
    fem_ref = strength.solve_blade_fem_tet10(
        geom,
        rpm=600.0,
        thrust_total_N=52.0,
        torque_total_Nm=2.8,
        material="Cu3_NAB",
        n_rad_el=8,
        n_chord_el=8,
        n_thick_el=2,
        use_numba=False,
    )
    t_ref = time.perf_counter() - t1

    disp_diff_mm = float(np.max(np.abs(fem_jit["u_cfd_m"] - fem_ref["u_cfd_m"])) * 1000.0)
    vm_max_diff = abs(float(fem_jit["sigma_vm_max_MPa"]) - float(fem_ref["sigma_vm_max_MPa"]))
    vm_nodal_diff = float(np.max(np.abs(fem_jit["sigma_vm_nodal_MPa"] - fem_ref["sigma_vm_nodal_MPa"])))
    s1_nodal_diff = float(np.max(np.abs(fem_jit["sigma_1_nodal_MPa"] - fem_ref["sigma_1_nodal_MPa"])))

    assert disp_diff_mm < 1.0e-10, f"Displacement diff {disp_diff_mm:.3e} mm >= 1e-10 mm"
    assert vm_max_diff < 1.0e-8, f"Max von Mises diff {vm_max_diff:.3e} MPa >= 1e-8 MPa"
    assert vm_nodal_diff < 1.0e-8, f"Nodal von Mises diff {vm_nodal_diff:.3e} MPa >= 1e-8 MPa"
    assert s1_nodal_diff < 1.0e-8, f"Nodal principal stress diff {s1_nodal_diff:.3e} MPa >= 1e-8 MPa"

    f_dry_jit = np.asarray(fem_jit["modal_analysis"]["f_dry_hz"], dtype=float)
    f_dry_ref = np.asarray(fem_ref["modal_analysis"]["f_dry_hz"], dtype=float)
    f_wet_jit = np.asarray(fem_jit["modal_analysis"]["f_wet_hz"], dtype=float)
    f_wet_ref = np.asarray(fem_ref["modal_analysis"]["f_wet_hz"], dtype=float)
    assert float(np.max(np.abs(f_dry_jit - f_dry_ref))) < 1.0e-8
    assert float(np.max(np.abs(f_wet_jit - f_wet_ref))) < 1.0e-8
    assert t_jit < 0.8 and t_jit < t_ref, f"Expected JIT Tet10 FEM < 0.8 s (got {t_jit:.3f}s vs ref {t_ref:.3f}s)"

    # Also verify Timoshenko analytical cantilever accuracy
    box = strength.solve_cantilever_box_tet10(
        L_m=1.0, b_m=0.10, h_m=0.04, E_Pa=120.0e9, nu=0.33, tip_load_z_N=1200.0, n_x=12, n_y=2, n_z=2,
    )
    assert box["rel_err_deflection"] < 0.02
    assert box["rel_err_stress"] < 0.03


def test_bd19_3_full_pipeline_wall_time_clickable_pareto_and_2d_cavity_maps():
    bem3d.warmup_bem_jit()
    strength.warmup_fem_jit()

    # Steep cruiser-stern wake so Stage 4f cavitation/URN auto-mitigation is also exercised end-to-end
    xr = np.linspace(0.18, 1.0, 15)
    th = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    dth = np.minimum(th, 2.0 * math.pi - th)
    outer_amp = 0.08 + 0.33 * ((xr - 0.18) / 0.82) ** 1.25
    w_a = 0.14 + outer_amp[:, None] * np.exp(-((dth[None, :] / math.radians(24.0)) ** 2))
    w_t = 0.04 * np.sin(th)[None, :] * np.ones_like(xr)[:, None]
    wake = wake_scaling.WakeField3D(
        r_over_R=xr, theta_rad=th, w_a=w_a, w_t=w_t, w_r=np.zeros_like(w_a), hand="right", source="bd19_cruiser",
    )

    spec_dict = {
        "kind": "fpp",
        "Z": 5,
        "D_m": 3.75,
        "hub_ratio": 0.18,
        "material": "Cu3_NAB",
        "class_society": "DNV+ABS",
        "optimize_parametric": True,
        "sobol_samples": 16,
        "tsearch_iters": 4,
        "allow_tip_rake": True,
        "optimize_skew": True,
        "max_skew_deg": 32.0,
        "max_pressure_pulse_kPa": 3.0,
        "enable_nonlinear_cavity_urn": True,
        "auto_mitigate_cavitation_urn": True,
        "max_eri_limit": 0.55,
        "urn_notation": "DNV_SILENT_E",
        "engine": {"mode": "free_rpm"},
        "conditions": [{
            "name": "design",
            "ship_speed_ms": 8.2,
            "thrust_req_N": 315_000.0,
            "shaft_rpm": None,
            "wake_fraction_eff": 0.22,
            "thrust_deduction": 0.18,
            "shaft_immersion_m": 3.45,
        }],
    }

    t0 = time.perf_counter()
    res = design_propeller(spec_dict, wake=wake, export_cad=False, write_dossier=False)
    elapsed = time.perf_counter() - t0

    assert elapsed < 16.0, f"Full numerical synthesis + DoE + BEM + Cav/URN took {elapsed:.2f}s (expected ~5-15s)"
    assert res.strength["class_compliant"] is True

    # 1. Verify Clickable Pareto candidate export & JSON serializability
    cands = res.parametric_optimization.get("candidates")
    assert isinstance(cands, list) and len(cands) >= 18
    encoded = json.dumps(cands)
    assert len(encoded) > 100

    stages_present = {c["stage"] for c in cands}
    assert {"baseline_000", "sobol", "pareto_bem"}.issubset(stages_present)
    for c in cands:
        assert set(c.keys()) == REQUIRED_CANDIDATE_KEYS
        assert isinstance(c["id"], str) and len(c["id"]) > 0
        assert c["stage"] in ("baseline_000", "sobol", "pareto_bem", "tsearch", "mitigated")
        assert isinstance(c["Z"], int)
        assert isinstance(c["feasible"], bool)
        assert isinstance(c["is_pareto"], bool)
        assert isinstance(c["is_winner"], bool)
        assert isinstance(c["params"], dict) and "pd_07" in c["params"]

    winners = [c for c in cands if c["is_winner"]]
    assert len(winners) == 1
    assert any(c["is_pareto"] for c in cands)
    if (res.cavitation_urn.get("mitigation") or {}).get("improved"):
        assert winners[0]["id"] == "MITIG"
        assert winners[0]["stage"] == "mitigated"

    # 2. Verify compact 2D (nt, nr) cavity thickness grids in mm
    sc_bem = res.cavitation_urn.get("sheet_cavity_bem") or {}
    assert "delta_cav_back_2d_mm" in sc_bem
    assert "delta_cav_face_2d_mm" in sc_bem
    assert "delta_cav_back_m" not in sc_bem
    assert "delta_cav_face_m" not in sc_bem
    d_back_2d = np.asarray(sc_bem["delta_cav_back_2d_mm"], dtype=float)
    d_face_2d = np.asarray(sc_bem["delta_cav_face_2d_mm"], dtype=float)
    assert d_back_2d.shape == (24, 10)
    assert d_face_2d.shape == (24, 10)
    assert np.all(np.isfinite(d_back_2d)) and np.all(d_back_2d >= 0.0)
    assert np.all(np.isfinite(d_face_2d)) and np.all(d_face_2d >= 0.0)


def test_bd19_4_parallel_sobol_determinism():
    s = spec.BladeDesignSpec(
        Z=5,
        D_m=3.80,
        hub_ratio=0.18,
        optimize_parametric=True,
        sobol_samples=10,
        tsearch_iters=2,
        conditions=[spec.OperatingCondition(ship_speed_ms=8.0, thrust_req_N=260_000.0, shaft_rpm=118.0)],
    )
    cond = s.primary_condition
    wake = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.25, hub_ratio=0.18, hand="right")
    g_base = benchmarks.build_dtmb_p4382(13)
    scale = 3.80 / g_base.D_m
    g0 = spec.BladeGeometry.from_dict(g_base.as_dict())
    g0.D_m = 3.80
    for st in g0.stations:
        st.r_m *= scale
        st.chord_m *= scale
        st.pitch_m *= scale
        st.rake_gen_m *= scale
        st.t_max_m *= scale
        st.camber_max_m *= scale
        st.y_camber = st.y_camber * scale
        st.y_thick = st.y_thick * scale
        st.s_upper = st.s_upper * scale
        st.y_upper = st.y_upper * scale
        st.s_lower = st.s_lower * scale
        st.y_lower = st.y_lower * scale

    r1 = run_parametric_optimization(g0, s, cond, wake, n_sobol=10, n_tsearch=2)
    r2 = run_parametric_optimization(g0, s, cond, wake, n_sobol=10, n_tsearch=2)
    assert [c["id"] for c in r1["candidates"]] == [c["id"] for c in r2["candidates"]]
    assert np.allclose(
        [c["P_D_kW"] for c in r1["candidates"]],
        [c["P_D_kW"] for c in r2["candidates"]],
        rtol=1e-12,
        atol=1e-12,
    )


def test_bd19_5_stage4f_mitigated_candidate_winner_promotion():
    xr = np.linspace(0.18, 1.0, 15)
    th = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    dth = np.minimum(th, 2.0 * math.pi - th)
    outer_amp = 0.08 + 0.36 * ((xr - 0.18) / 0.82) ** 1.25
    w_a = 0.13 + outer_amp[:, None] * np.exp(-((dth[None, :] / math.radians(22.0)) ** 2))
    w_t = 0.04 * np.sin(th)[None, :] * np.ones_like(xr)[:, None]
    wake = wake_scaling.WakeField3D(
        r_over_R=xr, theta_rad=th, w_a=w_a, w_t=w_t, w_r=np.zeros_like(w_a), hand="right", source="bd19_heavy",
    )
    spec_mitig = {
        "kind": "fpp",
        "Z": 5,
        "D_m": 3.55,
        "hub_ratio": 0.18,
        "material": "Cu3_NAB",
        "class_society": "DNV+ABS",
        "optimize_parametric": True,
        "sobol_samples": 8,
        "tsearch_iters": 1,
        "allow_tip_rake": True,
        "optimize_skew": True,
        "max_skew_deg": 28.0,
        "enable_nonlinear_cavity_urn": True,
        "auto_mitigate_cavitation_urn": True,
        "max_eri_limit": 0.25,
        "urn_notation": "DNV_SILENT_R",
        "engine": {"mode": "free_rpm"},
        "conditions": [{
            "name": "heavy_silent",
            "ship_speed_ms": 8.3,
            "thrust_req_N": 335_000.0,
            "shaft_rpm": None,
            "wake_fraction_eff": 0.18,
            "thrust_deduction": 0.18,
            "shaft_immersion_m": 3.25,
        }],
    }
    res = design_propeller(spec_mitig, wake=wake, export_cad=False, write_dossier=False)
    cands = res.parametric_optimization["candidates"]
    mit_rep = (res.cavitation_urn.get("mitigation") or {})
    if mit_rep.get("improved"):
        assert cands[-1]["id"] == "MITIG"
        assert cands[-1]["stage"] == "mitigated"
        assert cands[-1]["is_winner"] is True
        assert cands[-1]["is_pareto"] is True
        assert sum(1 for c in cands if c["is_winner"]) == 1
        assert json.dumps(cands[-1])

