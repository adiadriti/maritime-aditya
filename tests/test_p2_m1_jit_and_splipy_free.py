"""Gate P2-1 Verification Suite: GPL `splipy` Elimination & `< 50 ms` Persistent `@jax.jit` Dragging."""

from __future__ import annotations

import ast
import importlib.util
import statistics
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hullres.blade import radial_nurbs
from hullres.blade.spec import BladeDesignSpec, OperatingCondition
from hullres_api.server import create_app
from hullres_api.session import StudioSession
from propforge.math_kernel.jit_session import (
    JITRadialNurbsSession,
    PersistentJITBladeKernel,
    get_cached_jit_radial_nurbs_session,
)
from propforge.schema.maritime_studio import unpack_hrbs_bundle
from propforge.schema.presets import get_preset

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_splipy_imports_and_exact_marsden_nurbs_identities() -> None:
    """Assert `splipy` is uninstalled and zero AST imports remain across `hullres`, `hullres_api`, and `propforge`."""
    assert importlib.util.find_spec("splipy") is None, "GPL package `splipy` must not be installed"

    offenders: list[str] = []
    for pkg_dir in ("hullres", "hullres_api", "propforge"):
        base = REPO_ROOT / pkg_dir
        for py_file in base.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "splipy" or alias.name.startswith("splipy."):
                            offenders.append(f"{py_file}:{node.lineno}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "splipy" or mod.startswith("splipy."):
                        offenders.append(f"{py_file}:{node.lineno}")
    assert offenders == [], f"Forbidden GPL `splipy` imports found: {offenders}"

    # Verify Marsden linear reproduction identity: y(u) = greville -> y(u) == u, dy/du == 1, d2y/du2 == 0
    u = np.linspace(0.0, 1.0, 101)
    grev = radial_nurbs.clamped_greville_abscissae_np(5, 3)
    y_lin, dy_lin, d2y_lin = radial_nurbs.eval_splipy_1d(grev, u, degree=3)
    assert np.max(np.abs(y_lin - u)) < 1.0e-13
    assert np.max(np.abs(dy_lin - 1.0)) < 1.0e-12
    assert np.max(np.abs(d2y_lin)) < 1.0e-11

    # Verify Rational NURBS evaluation, AE/A0 Gauss-Legendre conservation, and P(0.7R)/D anchoring
    params = radial_nurbs.RadialNURBSParameters(Z=5, D_m=4.2, hub_ratio=0.18, pd_07=1.08, ae_a0=0.68)
    laws_07 = radial_nurbs.evaluate_radial_nurbs_laws(params, np.array([0.70]))
    assert abs(float(laws_07["pitch_over_D"][0]) - 1.08) < 1.0e-12

    spec = BladeDesignSpec(
        Z=5,
        D_m=4.2,
        hub_ratio=0.18,
        conditions=[
            OperatingCondition(
                ship_speed_ms=9.5,
                wake_fraction_eff=0.22,
                thrust_req_N=420_000.0,
                shaft_rpm=112.0,
            )
        ],
    )
    geom = radial_nurbs.build_geometry_from_radial_nurbs(params, spec, spec.primary_condition)
    assert len(geom.stations) >= 13
    assert abs(geom.expanded_area_ratio - 0.68) < 1.0e-4


def test_persistent_jit_blade_kernel_sub15ms_and_exact_jacobian() -> None:
    """Verify `PersistentJITBladeKernel` achieves < 15 ms warm latency and < 1e-6 FD gradient accuracy."""
    spec = get_preset("high_skew_5blade_merchant")
    kernel = PersistentJITBladeKernel(spec, n_u=49, n_v=29)
    kernel.warmup()

    p0 = spec.pack_design_vector()
    timings_ms: list[float] = []
    for step in range(10):
        p_mod = p0.copy()
        p_mod[4] += 0.01 * step
        frame = kernel.evaluate_drag_frame(p_mod, active_param_idx=4, pitch_offset_deg=2.5)
        timings_ms.append(frame["eval_time_ms"])
        assert np.all(np.isfinite(frame["blades_positions"]))
        assert np.all(np.isfinite(frame["blades_normals"]))
        assert np.all(np.isfinite(frame["blades_jax_sensitivity"]))

    median_ms = statistics.median(timings_ms)
    print(f"[Gate P2-1] PersistentJITBladeKernel median warm eval: {median_ms:.2f} ms")
    assert median_ms < 15.0, f"Expected < 15 ms warm @jax.jit evaluation, got median {median_ms:.2f} ms"

    # Cross-check directional JVP vs full jacfwd AND vs central finite differences
    full_jac = kernel.evaluate_full_jacobian(p0, pitch_offset_deg=3.0)
    h = 1.0e-6
    for k_idx in (0, 4, 11, len(p0) - 1):
        drag_k = kernel.evaluate_drag_frame(p0, active_param_idx=k_idx, pitch_offset_deg=3.0)
        jvp_sens = drag_k["sens_key"]
        jac_sens = full_jac["normal_sensitivities"][:, :, k_idx]
        assert np.max(np.abs(jvp_sens - jac_sens)) < 1.0e-12

        p_plus = p0.copy()
        p_minus = p0.copy()
        p_plus[k_idx] += h
        p_minus[k_idx] -= h
        s_plus = kernel.evaluate_drag_frame(p_plus, active_param_idx=k_idx, pitch_offset_deg=3.0)["S_key"]
        s_minus = kernel.evaluate_drag_frame(p_minus, active_param_idx=k_idx, pitch_offset_deg=3.0)["S_key"]
        dS_fd = (s_plus - s_minus) / (2.0 * h)
        sens_fd = np.sum(drag_k["normals_key"] * dS_fd, axis=-1)

        abs_err = float(np.max(np.abs(jvp_sens - sens_fd)))
        scale = max(float(np.max(np.abs(sens_fd))), 1.0)
        assert abs_err / scale < 1.0e-6, f"Param {k_idx} sensitivity mismatch: rel_err={abs_err / scale:.3e}"


def test_jit_radial_nurbs_session_and_fastapi_sub50ms_hrbs_roundtrip() -> None:
    """Verify `/api/blade/jit_drag` returns valid zero-copy HRBS rotor packets in < 50 ms median round-trip."""
    jit_sess = get_cached_jit_radial_nurbs_session(Z=5, hand="right", kaplan_duct=False)
    base_p = radial_nurbs.RadialNURBSParameters(Z=5, D_m=3.8, hub_ratio=0.19)

    # Exact float64 Central FD accuracy check (< 1e-6) on JITRadialNurbsSession (skew tip control point P4 -> index 14)
    out0 = jit_sess.evaluate_interactive(base_p, active_law="skew", active_cp_idx=4, pitch_preview_deg=-4.0)
    h = 1.0e-6
    p_hi = base_p.as_dict()
    p_lo = base_p.as_dict()
    p_hi["skew_ctrl_deg"] = list(base_p.skew_ctrl_deg)
    p_lo["skew_ctrl_deg"] = list(base_p.skew_ctrl_deg)
    p_hi["skew_ctrl_deg"][4] += h
    p_lo["skew_ctrl_deg"][4] -= h
    s_hi = jit_sess.evaluate_interactive(p_hi, active_law="skew", active_cp_idx=4, pitch_preview_deg=-4.0)["S0_f64"]
    s_lo = jit_sess.evaluate_interactive(p_lo, active_law="skew", active_cp_idx=4, pitch_preview_deg=-4.0)["S0_f64"]
    sens_fd = np.sum(out0["nrm0_f64"] * ((s_hi - s_lo) / (2.0 * h)), axis=-1)
    rel_err = float(np.max(np.abs(out0["sens0_f64"] - sens_fd))) / max(float(np.max(np.abs(sens_fd))), 1.0)
    assert rel_err < 1.0e-6, f"JITRadialNurbsSession JVP vs FD mismatch: {rel_err:.3e}"

    # End-to-end FastAPI HTTP + HRBS binary round-trip benchmark
    studio_sess = StudioSession()
    app = create_app(studio_sess)
    client = TestClient(app)

    # First call primes FastAPI route & JIT cache
    r_warm = client.post(
        "/api/blade/jit_drag",
        json={"Z": 5, "skew_ctrl_deg": [0.0, -4.0, 0.0, 14.0, 28.0], "active_law": "skew", "active_cp_idx": 4},
    )
    assert r_warm.status_code == 200

    roundtrip_ms: list[float] = []
    last_bundle = None
    for idx in range(10):
        tip_skew = 20.0 + 2.5 * idx
        t_start = time.perf_counter()
        resp = client.post(
            "/api/blade/jit_drag",
            json={
                "Z": 5,
                "skew_ctrl_deg": [0.0, -4.5, -1.0, 12.0, tip_skew],
                "active_law": "skew",
                "active_cp_idx": 4,
                "pitch_preview_deg": -5.0 + 1.5 * idx,
            },
        )
        assert resp.status_code == 200
        bundle = unpack_hrbs_bundle(resp.content)
        dt_rt = (time.perf_counter() - t_start) * 1000.0
        roundtrip_ms.append(dt_rt)
        last_bundle = bundle

    med_rt_ms = statistics.median(roundtrip_ms)
    print(f"[Gate P2-1] /api/blade/jit_drag full HTTP + HRBS decode median round-trip: {med_rt_ms:.2f} ms")
    assert med_rt_ms < 50.0, f"Expected < 50 ms full HTTP+HRBS round-trip, got median {med_rt_ms:.2f} ms"

    assert last_bundle is not None
    meta, bufs = last_bundle
    assert meta["loaded"] is True
    assert meta["jit_drag"] is True
    assert meta["Z"] == 5
    assert len(meta["nurbs"]["curves"]["skew_deg"]) == 65
    for req_buf in (
        "blades_positions",
        "blades_normals",
        "blades_indices",
        "blades_mean_H",
        "blades_gaussian_K",
        "blades_jax_sensitivity",
        "blades_patch_id",
        "hub_positions",
        "hub_normals",
        "hub_indices",
    ):
        assert req_buf in bufs, f"Missing HRBS buffer {req_buf}"
        assert bufs[req_buf].size > 0
