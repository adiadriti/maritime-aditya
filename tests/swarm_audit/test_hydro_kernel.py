"""Swarm Phase-1 Audit Suite — Specialist 1 (`hydro-auditor`):
Math Kernel, Leading/Trailing-Edge Curvature, 50-Sample LHS Forward-Mode AD,
Legacy Scan/Offsets Retrofit Fitting, and Hot-to-Cold (`Unloaded CNC`) Pre-Twist.

Guardrails verified:
- Pure permissive stack (`jax`, `numpy`, `scipy`, `manifold3d`, `trimesh`, `geomdl`, `rhino3dm`, `fastapi`).
- Pure functional `jax.numpy` `float64` (`jax_enable_x64 = True`), SI metres `[m]`, zero mocked/skipped passes.
"""

from __future__ import annotations

import ast
import importlib
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from scipy.interpolate import CubicSpline
from scipy.stats import qmc

jax.config.update("jax_enable_x64", True)

from hullres.blade import client_propeller, iso484, parametric_curves, radial_nurbs, sections, strength
from hullres.blade.frames import section_to_3d_cylindrical
from hullres.blade.spec import BladeDesignResult, BladeDesignSpec, OperatingCondition
from hullres_api.binary_mesh import unpack_binary_bundle
from hullres_api.server import create_app
from hullres_api.session import StudioSession
from propforge.cad_exchange.step_ap242 import export_propforge_step_ap242
from propforge.gates_and_physics.hydroelastic import (
    build_coupled_bending_torsion_operator,
    map_nodal_fea_deflections_to_uv,
    solve_cold_to_hot_pretwist,
)
from propforge.math_kernel.hydrofoils import (
    cosine_chord_grid,
    estimate_osculating_le_radius,
    synthesize_cst_explicit_jax,
    synthesize_foil_section_jax,
)
from propforge.math_kernel.jit_session import JITRadialNurbsSession, PersistentJITBladeKernel
from propforge.math_kernel.metasurface import (
    _eval_metasurface_uv_core,
    _extract_static_meta,
    _reconstruct_law_coeffs,
    blade_clocking_angles_math,
    evaluate_metasurface_grid_jax,
    evaluate_surface_and_jacobian,
    g2_tip_cap_factor,
)
from propforge.math_kernel.nurbs_fit import evaluate_nurbs_grid_jax
from propforge.reverse_engineering.fitter import (
    _compute_point_to_metasurface_errors_m,
    reverse_engineer_from_3d_cad,
    reverse_engineer_from_offsets_table,
)
from propforge.schema.maritime_studio import from_hullres_dict, to_hullres_dict
from propforge.schema.models import PropellerSpec
from propforge.schema.presets import PRESET_REGISTRY, get_preset
from propforge.topology.semantic_ids import PATCH_INDEX_MAP, SemanticIDRegistry
from propforge.topology.track_fast_cfd import (
    audit_manifold_watertightness,
    build_analytical_blade_manifold,
    build_fast_cfd_TrackA_assembly,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_tip_curled_spec(base_spec: PropellerSpec, tip_curl_over_D: float) -> PropellerSpec:
    """Construct a `PropellerSpec` with smooth C2 onset Kappel (< 0) or CLT (> 0) tip-rake curl."""
    data = base_spec.model_dump(mode="python")
    profile = [0.0, 0.0, 0.12 * tip_curl_over_D, 0.48 * tip_curl_over_D, float(tip_curl_over_D)]
    for idx, val in enumerate(profile):
        cp = data["radial_laws"]["tip_rake_over_D"]["control_points"][idx]
        cp["min_val"] = min(float(cp["min_val"]), -0.06)
        cp["max_val"] = max(float(cp["max_val"]), 0.06)
        cp["value"] = float(val)
        cp["locked"] = idx == 0
    return PropellerSpec.model_validate(data)


def _check_edge_wrinkle_free(edge_hot: np.ndarray, edge_cold: np.ndarray) -> Tuple[float, float, int]:
    """Verify 3D edge curve remains smooth and wrinkle-free after cold-jig pre-twist.

    Returns `(max_turn_hot_deg, max_turn_cold_deg, n_sawtooth_oscillations)` where a sawtooth wrinkle
    is defined as consecutive alternating first-difference sign reversals `(+,-,+)` or `(-,+,-)` in the
    3D pre-twist displacement vector `delta(v) = edge_cold(v) - edge_hot(v)`.
    """
    def _max_turn(crv: np.ndarray) -> float:
        seg = np.diff(crv, axis=0)
        tang = seg / np.maximum(np.linalg.norm(seg, axis=-1, keepdims=True), 1.0e-14)
        dots = np.clip(np.sum(tang[:-1] * tang[1:], axis=-1), -1.0, 1.0)
        return float(np.max(np.degrees(np.arccos(dots))))

    disp = edge_cold - edge_hot
    d1 = np.diff(disp, axis=0)
    scale = max(float(np.max(np.linalg.norm(disp, axis=-1))), 1.0e-9)
    sawtooth_count = 0
    for ax in range(3):
        col = d1[:, ax]
        sig = np.where(np.abs(col) > 1.0e-3 * scale, np.sign(col), 0.0)
        # Count rapid 2-step alternating reversals (+1, -1, +1) or (-1, +1, -1)
        for k in range(len(sig) - 2):
            if sig[k] != 0.0 and sig[k + 1] == -sig[k] and sig[k + 2] == sig[k]:
                sawtooth_count += 1
    return _max_turn(edge_hot), _max_turn(edge_cold), sawtooth_count


# ==============================================================================
# 1. Dynamic Path Resolution, Float64 Precision & Permissive Guardrails
# ==============================================================================


def test_01_dynamic_module_resolution_float64_and_license_guardrails() -> None:
    """Verify integrated module graph resolution, pure float64 JAX execution, SI metres, and zero GPL/OCC imports."""
    required_modules = (
        "propforge.math_kernel.radial_laws",
        "propforge.math_kernel.hydrofoils",
        "propforge.math_kernel.metasurface",
        "propforge.math_kernel.jit_session",
        "propforge.math_kernel.nurbs_fit",
        "propforge.gates_and_physics.hydroelastic",
        "propforge.reverse_engineering.fitter",
        "hullres.blade.radial_nurbs",
        "hullres.blade.sections",
        "hullres.blade.loop",
        "hullres.blade.client_propeller",
        "hullres.blade.spec",
        "hullres.blade.strength",
        "hullres.blade.iso484",
    )
    resolved_paths: Dict[str, str] = {}
    for mod_name in required_modules:
        mod = importlib.import_module(mod_name)
        mod_file = Path(getattr(mod, "__file__", "")).resolve()
        assert mod_file.is_file(), f"Resolved module {mod_name} missing backing file: {mod_file}"
        resolved_paths[mod_name] = str(mod_file)

    # Confirm JAX float64 mode is strictly active
    probe = jnp.array([1.0, 2.0, 3.0])
    assert probe.dtype == jnp.float64, f"Expected float64 JAX default dtype, got {probe.dtype}"

    # AST scan across propforge/math_kernel/ ensuring zero banned GPL or OpenCASCADE dependencies
    banned_roots = {"splipy", "OCP", "OCC", "cadquery", "pythonocc", "PySide6", "PySide2", "PyQt5", "PyQt6"}
    offenders: List[str] = []
    for py_path in (REPO_ROOT / "propforge" / "math_kernel").rglob("*.py"):
        tree = ast.parse(py_path.read_text(encoding="utf-8-sig"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in banned_roots:
                        offenders.append(f"{py_path.name}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in banned_roots:
                    offenders.append(f"{py_path.name}:{node.lineno}:{node.module}")
    assert offenders == [], f"Banned imports detected in propforge/math_kernel: {offenders}"

    # Verify lossless SI-metre (`[m]`) canonical `PropellerSpec <-> BladeGeometry` adapter parity
    for pid in PRESET_REGISTRY:
        spec = get_preset(pid)
        hr_dict = to_hullres_dict(spec)
        assert 0.05 <= float(hr_dict["D_m"]) <= 20.0, f"Expected SI metres D_m, got {hr_dict['D_m']}"
        assert abs(float(hr_dict["D_m"]) - spec.D_m) < 1.0e-12
        reconstructed = from_hullres_dict(hr_dict)
        assert reconstructed.model_dump() == spec.model_dump()


# ==============================================================================
# 2. Sub-Millimeter Leading-Edge & Finite Trailing-Edge Fidelity (ISO 484 Class S)
# ==============================================================================


def test_02_cosine_le_radius_suction_peak_normal_fidelity_and_iso484_finite_te() -> None:
    """Verify cosine clustering preserves analytical R_LE, < 0.5 deg suction-peak normal accuracy,
    zero chordwise faceting, and manufacturable finite t_TE > 0 (ISO 484 Class S) across all stations.
    """
    tau_std, s_std, _ = cosine_chord_grid(57)
    tau_dense, s_dense, _ = cosine_chord_grid(4097)

    # Sub-millimeter physical LE clustering step check: for c = 1.0 m, first cosine node sits at < 0.8 mm!
    first_le_step_mm_per_m = float(s_std[1] - s_std[0]) * 1000.0
    assert first_le_step_mm_per_m < 0.85, f"Cosine LE step too coarse: {first_le_step_mm_per_m:.4f} mm/m"

    station_cases = (
        ("root_025R", 1.25, 0.165, 0.020, 0.0060),
        ("mid_070R", 1.85, 0.068, 0.026, 0.0045),
        ("tip_095R", 0.72, 0.032, 0.014, 0.0025),
    )

    max_discrete_suction_deg = 0.0
    max_spline_suction_deg = 0.0
    max_r_le_rel_err = 0.0

    for label, chord_m, toc, foc, t_te_m in station_cases:
        for family in ("naca66_a08", "cst"):
            sec_std = synthesize_foil_section_jax(
                chord_m=chord_m,
                t_max_over_c=toc,
                f_max_over_c=foc,
                t_te_m=t_te_m,
                tau=tau_std,
                family=family,
            )
            sec_ref = synthesize_foil_section_jax(
                chord_m=chord_m,
                t_max_over_c=toc,
                f_max_over_c=foc,
                t_te_m=t_te_m,
                tau=tau_dense,
                family=family,
            )

            # 1. Exact analytical leading-edge radius R_LE = 0.5 * c * A0^2 * cos(alpha_c(0)) vs osculating circle
            # (On a cambered meanline with LE slope tan(alpha_0), arc-length stretching dl = dx / cos(alpha_0)
            # scales the geometric nose osculating radius by cos(alpha_0); at foc=0 this equals 0.5 * c * A0^2.)
            r_le_ana_sym = float(sec_ref["r_le_m"])
            alpha_le = float(sec_ref["alpha_c"][0])
            r_le_ana_cam = r_le_ana_sym * math.cos(alpha_le)
            r_le_osc = estimate_osculating_le_radius(
                sec_ref["x_suction"], sec_ref["y_suction"], sec_ref["x_pressure"], sec_ref["y_pressure"]
            )
            rel_r_err = abs(r_le_osc - r_le_ana_cam) / max(r_le_ana_cam, 1.0e-12)
            max_r_le_rel_err = max(max_r_le_rel_err, rel_r_err)
            assert rel_r_err < 2.5e-3, (
                f"[{label}/{family}] Osculating R_LE mismatch: ana={r_le_ana_cam*1e3:.4f} mm vs osc={r_le_osc*1e3:.4f} mm "
                f"(rel_err={rel_r_err:.3e})"
            )

            sec_sym = synthesize_foil_section_jax(
                chord_m=chord_m, t_max_over_c=toc, f_max_over_c=0.0, t_te_m=0.0, tau=tau_dense, family=family
            )
            r_osc_sym = estimate_osculating_le_radius(
                sec_sym["x_suction"], sec_sym["y_suction"], sec_sym["x_pressure"], sec_sym["y_pressure"]
            )
            assert abs(r_osc_sym - float(sec_sym["r_le_m"])) / max(float(sec_sym["r_le_m"]), 1.0e-12) < 1.0e-3

            # 2. Exact analytical suction-surface unit normals via forward-mode AD (jax.jvp wrt tau)
            fn_xs = lambda t_in: synthesize_foil_section_jax(
                chord_m=chord_m, t_max_over_c=toc, f_max_over_c=foc, t_te_m=t_te_m, tau=t_in, family=family
            )["x_suction"]
            fn_ys = lambda t_in: synthesize_foil_section_jax(
                chord_m=chord_m, t_max_over_c=toc, f_max_over_c=foc, t_te_m=t_te_m, tau=t_in, family=family
            )["y_suction"]

            _, dxs_std_ad = jax.jvp(fn_xs, (tau_std,), (jnp.ones_like(tau_std),))
            _, dys_std_ad = jax.jvp(fn_ys, (tau_std,), (jnp.ones_like(tau_std),))
            n_std_exact = np.column_stack([-np.asarray(dys_std_ad), np.asarray(dxs_std_ad)])
            n_std_exact /= np.linalg.norm(n_std_exact, axis=1, keepdims=True)

            # Discrete tau-grid central-difference normal on the n_chord=57 cosine grid
            xy_std = np.column_stack([np.asarray(sec_std["x_suction"]), np.asarray(sec_std["y_suction"])])
            dxy_disc = np.gradient(xy_std, np.asarray(tau_std), axis=0)
            n_std_disc = np.column_stack([-dxy_disc[:, 1], dxy_disc[:, 0]])
            n_std_disc /= np.linalg.norm(n_std_disc, axis=1, keepdims=True)

            suction_peak_std = (np.asarray(s_std) >= 0.005) & (np.asarray(s_std) <= 0.55)
            deg_disc = np.degrees(
                np.arccos(np.clip(np.sum(n_std_exact[suction_peak_std] * n_std_disc[suction_peak_std], axis=1), -1.0, 1.0))
            )
            max_discrete_suction_deg = max(max_discrete_suction_deg, float(np.max(deg_disc)))
            assert float(np.max(deg_disc)) < 0.5, (
                f"[{label}/{family}] Discrete cosine grid suction-peak normal deviation {np.max(deg_disc):.4f} deg >= 0.5 deg"
            )

            # Continuous C2 spline reconstruction from n_chord=57 cosine nodes evaluated on dense 4097 analytical grid
            _, dxs_ref_ad = jax.jvp(fn_xs, (tau_dense,), (jnp.ones_like(tau_dense),))
            _, dys_ref_ad = jax.jvp(fn_ys, (tau_dense,), (jnp.ones_like(tau_dense),))
            n_ref_exact = np.column_stack([-np.asarray(dys_ref_ad), np.asarray(dxs_ref_ad)])
            n_ref_exact /= np.linalg.norm(n_ref_exact, axis=1, keepdims=True)

            cs_x = CubicSpline(np.asarray(tau_std), xy_std[:, 0])
            cs_y = CubicSpline(np.asarray(tau_std), xy_std[:, 1])
            dx_sp = cs_x(np.asarray(tau_dense), 1)
            dy_sp = cs_y(np.asarray(tau_dense), 1)
            n_sp = np.column_stack([-dy_sp, dx_sp])
            n_sp /= np.linalg.norm(n_sp, axis=1, keepdims=True)

            suction_peak_ref = (np.asarray(s_dense) >= 0.005) & (np.asarray(s_dense) <= 0.55)
            deg_sp = np.degrees(
                np.arccos(np.clip(np.sum(n_ref_exact[suction_peak_ref] * n_sp[suction_peak_ref], axis=1), -1.0, 1.0))
            )
            max_spline_suction_deg = max(max_spline_suction_deg, float(np.max(deg_sp)))
            assert float(np.max(deg_sp)) < 0.5, (
                f"[{label}/{family}] Spline suction-peak normal deviation {np.max(deg_sp):.4f} deg >= 0.5 deg"
            )

            # 3. Zero chordwise faceting: strict monotone chordwise x-progression away from nose turn & smooth convex turning
            dx_suct = np.diff(xy_std[2:, 0])
            assert np.all(dx_suct > 0.0), f"[{label}/{family}] Non-monotone suction x_2d progression detected"
            seg = np.diff(xy_std, axis=0)
            ang_seg = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
            d_ang = np.diff(ang_seg)
            # Suction surface of NACA66/CST is strictly convex over the forebody/suction peak (d_ang < 0 everywhere on s in [0.002, 0.70])
            fore_mask = np.asarray(s_std)[1:-1] <= 0.70
            assert np.all(d_ang[fore_mask] < 0.0), f"[{label}/{family}] Chordwise faceting / curvature sign reversal on suction forebody"

            # 4. Exact finite trailing-edge gap
            te_gap = float(
                np.hypot(
                    float(sec_std["x_suction"][-1] - sec_std["x_pressure"][-1]),
                    float(sec_std["y_suction"][-1] - sec_std["y_pressure"][-1]),
                )
            )
            assert abs(te_gap - t_te_m) < 1.0e-13

    # 5. Confirm t_TE > 0 across ALL radial stations on all 4 PropForge presets + Maritime Studio ISO 484 Class S blade
    t_te_summary: Dict[str, Tuple[float, float]] = {}
    for pid in PRESET_REGISTRY:
        sp = get_preset(pid)
        grid = evaluate_metasurface_grid_jax(sp, n_u=57, n_v=39, xi_min=0.0)
        S = np.asarray(grid["S"], dtype=np.float64)
        xi = np.asarray(grid["xi"], dtype=np.float64)
        work_span = xi <= 0.990
        te_gaps_m = np.linalg.norm(S[-1, work_span, :] - S[0, work_span, :], axis=-1)
        assert np.all(te_gaps_m >= sp.foil_family.t_te_min_m - 1.0e-9), (
            f"Preset {pid} violated minimum TE thickness floor: min={np.min(te_gaps_m):.6f} m < {sp.foil_family.t_te_min_m:.6f} m"
        )
        t_te_summary[pid] = (float(np.min(te_gaps_m) * 1000.0), float(np.max(te_gaps_m) * 1000.0))

    nurbs_params = radial_nurbs.RadialNURBSParameters(Z=5, D_m=4.6, hub_ratio=0.18, pd_07=1.04, ae_a0=0.66, rpm=112.0)
    b_spec = BladeDesignSpec(
        Z=5,
        D_m=4.6,
        hub_ratio=0.18,
        iso_class="S",
        conditions=[OperatingCondition(ship_speed_ms=9.4, wake_fraction_eff=0.24, thrust_req_N=420_000.0, shaft_rpm=112.0)],
    )
    studio_geom = radial_nurbs.build_geometry_from_radial_nurbs(nurbs_params, b_spec, b_spec.primary_condition)
    studio_te_mm = np.array([float(st.te_thickness_m) * 1000.0 for st in studio_geom.stations], dtype=np.float64)
    assert np.all(studio_te_mm > 0.5), f"Studio BladeGeometry has degenerate TE thickness: {studio_te_mm}"

    iso_rep = iso484.evaluate_iso484_tolerances(studio_geom, iso_class="S", rpm=112.0)
    assert iso_rep.iso_class == "S"
    assert iso_rep.standard == "ISO 484-1"
    assert iso_rep.Ra_um == 3.0
    cmm_rows = iso484.generate_cmm_inspection_table(studio_geom, iso_class="S")
    assert len(cmm_rows) >= 150
    for row in cmm_rows:
        n_v = np.array([row["nx"], row["ny"], row["nz"]], dtype=np.float64)
        t_xi = np.array([row["tx_xi"], row["ty_xi"], row["tz_xi"]], dtype=np.float64)
        t_r = np.array([row["tx_r"], row["ty_r"], row["tz_r"]], dtype=np.float64)
        assert abs(np.linalg.norm(n_v) - 1.0) < 1.0e-11
        assert abs(float(np.dot(n_v, t_xi))) < 1.0e-11
        assert abs(float(np.dot(n_v, t_r))) < 1.0e-11

    print(
        f"[Audit-2] max_R_LE_rel_err={max_r_le_rel_err:.3e}, "
        f"max_suction_normal_deg(disc={max_discrete_suction_deg:.4f}, spline={max_spline_suction_deg:.5f}), "
        f"studio_t_TE_mm=[{np.min(studio_te_mm):.3f}, {np.max(studio_te_mm):.3f}], presets_t_TE_mm={t_te_summary}"
    )


# ==============================================================================
# 3. Tip Continuity (G2 Cap + Kappel Suction Curl & CLT Pressure Curl)
# ==============================================================================


def test_03_g2_superelliptic_tip_continuity_and_kappel_clt_curl_topology() -> None:
    """Verify G2 super-elliptic tip cap C2 onset, finite curvatures, outward normal continuity across xi -> 1.0,
    and zero degenerate or inverted triangles for planar, CLT (+curl), and Kappel (-curl) endplates.
    """
    # 1. Exact C0 / C1 / C2 continuity of g2_tip_cap_factor across xi = 0.995 onset + finite AD at v = 1.0
    v_onset = (2.0 / math.pi) * math.asin(0.995)
    g_d1 = jax.grad(lambda v_s: g2_tip_cap_factor(v_s, xi_min=0.0))
    g_d2 = jax.grad(g_d1)
    dv = 1.0e-8
    assert abs(float(g2_tip_cap_factor(jnp.array(v_onset - dv)) - g2_tip_cap_factor(jnp.array(v_onset + dv)))) < 1.0e-11
    assert abs(float(g_d1(jnp.array(v_onset - dv)) - g_d1(jnp.array(v_onset + dv)))) < 1.0e-8
    assert abs(float(g_d2(jnp.array(v_onset - dv)) - g_d2(jnp.array(v_onset + dv)))) < 5.0e-3
    assert math.isfinite(float(g_d1(jnp.array(1.0))))

    # Also verify Studio ParametricBladeCurveSet Kappel (< 0) and CLT (> 0) axial tip-rake synthesis
    base_cset = parametric_curves.ParametricBladeCurveSet(Z=5, D_m=5.2, hub_ratio=0.19)
    xr_probe = np.linspace(0.20, 1.00, 41)
    for curl_tag, tr_val in (("kappel_suction", -0.028), ("clt_pressure", +0.028)):
        law_rk = parametric_curves.RakeKappelCurveLaw(rake_deg=0.0, tip_rake_over_D=tr_val, tip_rake_start_r=0.84)
        # Verify axial tip deflection matches sign & magnitude smoothly
        cset_mod = parametric_curves.ParametricBladeCurveSet.from_dict(
            {**base_cset.as_dict(), "laws": {**base_cset.as_dict()["laws"], "rake_kappel": law_rk.as_dict()}}
        )
        assert abs(cset_mod.rake_kappel.tip_rake_over_D - tr_val) < 1.0e-12

    # 2. Full 3D MetaSurface & Analytical Triangulation audit across Planar, CLT (+0.032 D), and Kappel (-0.032 D)
    merchant_base = get_preset("high_skew_5blade_merchant")
    # Zero base generator rake so tip-curl sign purely controls axial tip slope at v -> 1.0
    d0 = merchant_base.model_dump(mode="python")
    for cp in d0["radial_laws"]["rake_over_D"]["control_points"]:
        cp["min_val"] = -0.10
        cp["max_val"] = 0.10
        cp["value"] = 0.0
    planar_base = PropellerSpec.model_validate(d0)

    tip_configs = {
        "planar_g2": _make_tip_curled_spec(planar_base, 0.0),
        "clt_positive_curl": _make_tip_curled_spec(planar_base, +0.032),
        "kappel_negative_curl": _make_tip_curled_spec(planar_base, -0.032),
    }

    failures: List[str] = []
    nu_audit, nv_audit = 65, 49
    M = (nu_audit - 1) // 2

    for cfg_name, sp in tip_configs.items():
        ev = evaluate_surface_and_jacobian(sp, n_u=nu_audit, n_v=nv_audit, xi_min=0.0, theta_clock=0.0)
        S = np.asarray(ev["S"], dtype=np.float64)
        nrm = np.asarray(ev["normals"], dtype=np.float64)
        H = np.asarray(ev["mean_H"], dtype=np.float64)
        K = np.asarray(ev["gaussian_K"], dtype=np.float64)

        assert np.all(np.isfinite(S)), f"[{cfg_name}] NaN/Inf in S"
        assert np.all(np.isfinite(nrm)), f"[{cfg_name}] NaN/Inf in normals"
        assert np.all(np.isfinite(H)), f"[{cfg_name}] NaN/Inf in Mean curvature H"
        assert np.all(np.isfinite(K)), f"[{cfg_name}] NaN/Inf in Gaussian curvature K"
        assert np.allclose(np.linalg.norm(nrm, axis=-1), 1.0, atol=1.0e-11)

        # Check watertightness and zero degenerate triangles on analytical blade manifold & full CSG assembly
        reg = SemanticIDRegistry()
        mf_blade, _ = build_analytical_blade_manifold(sp, reg, n_u=nu_audit, n_v=nv_audit)
        m64 = mf_blade.to_mesh64()
        verts_b = np.asarray(m64.vert_properties, dtype=np.float64)[:, :3]
        tris_b = np.asarray(m64.tri_verts, dtype=np.int64)
        wt_b = audit_manifold_watertightness(mf_blade, verts_b, tris_b)
        assert wt_b["is_watertight_2manifold"] is True, f"[{cfg_name}] Blade manifold not watertight: {wt_b}"
        assert wt_b["open_boundary_edges"] == 0
        assert wt_b["degenerate_triangles"] == 0

        v0_b, v1_b, v2_b = verts_b[tris_b[:, 0]], verts_b[tris_b[:, 1]], verts_b[tris_b[:, 2]]
        tri_areas = 0.5 * np.linalg.norm(np.cross(v1_b - v0_b, v2_b - v0_b), axis=-1)
        assert float(np.min(tri_areas)) > 1.0e-11, f"[{cfg_name}] Degenerate zero-area triangle: min={np.min(tri_areas):.3e}"

        asm = build_fast_cfd_TrackA_assembly(sp, include_mrf_fluid=False, compute_scalars=False)
        assert asm.watertight_report["is_watertight_2manifold"] is True
        assert asm.watertight_report["open_boundary_edges"] == 0

        # Check outward surface normal continuity across xi -> 1.0 (v -> 1.0 tip spine)
        r_spine = np.hypot(S[:, -1, 1], S[:, -1, 2])
        er_spine = np.column_stack([np.zeros(nu_audit), S[:, -1, 1] / r_spine, S[:, -1, 2] / r_spine])
        spine_rad_dots = np.sum(nrm[:, -1, :] * er_spine, axis=-1)
        n_inverted_spine = int(np.sum(spine_rad_dots <= 0.0))

        # Spanwise normal continuity step across final tip-cap ring j = nv-2 -> nv-1
        tip_step_dots = np.clip(np.sum(nrm[:, -2, :] * nrm[:, -1, :], axis=-1), -1.0, 1.0)
        max_tip_step_deg = float(np.max(np.degrees(np.arccos(tip_step_dots))))

        # Check actual semantic `blade_tip` apex-closure triangles (stitching j = nv-2 onto the v = 1.0 tip spine)
        tri_codes_b, _ = reg.decode_mesh64_patches(m64)
        all_tip_patch_tris = tris_b[tri_codes_b == PATCH_INDEX_MAP["blade_tip"]]
        r_verts_b = np.hypot(verts_b[:, 1], verts_b[:, 2])
        r_tip_spine = float(np.max(r_verts_b))
        touches_spine = np.any(np.abs(r_verts_b[all_tip_patch_tris] - r_tip_spine) <= 1.0e-7, axis=1)
        tip_tris = all_tip_patch_tris[touches_spine]
        assert len(tip_tris) == 4 * M, f"[{cfg_name}] Expected {4 * M} tip-cap apex triangles, got {len(tip_tris)}"
        inverted_tip_tris: List[Tuple[str, int, float]] = []
        for t_idx, tri in enumerate(tip_tris):
            pa, pb, pc = verts_b[tri[0]], verts_b[tri[1]], verts_b[tri[2]]
            fn = np.cross(pb - pa, pc - pa)
            fn_len = float(np.linalg.norm(fn))
            if fn_len > 1.0e-16:
                cent = (pa + pb + pc) / 3.0
                er_c = np.array([0.0, cent[1], cent[2]]) / math.hypot(cent[1], cent[2])
                r_dot = float(np.dot(fn / fn_len, er_c))
                if r_dot <= 0.0:
                    inverted_tip_tris.append(("blade_tip_cap", int(t_idx), round(r_dot, 4)))

        print(
            f"[Audit-3/{cfg_name}] inverted_spine_normals={n_inverted_spine}/{nu_audit}, "
            f"min_spine_rad_dot={np.min(spine_rad_dots):+.5f}, max_tip_step_deg={max_tip_step_deg:.2f}, "
            f"inverted_tip_cap_tris={len(inverted_tip_tris)}"
        )
        if n_inverted_spine > 0 or max_tip_step_deg > 90.0 or len(inverted_tip_tris) > 0:
            failures.append(
                f"{cfg_name}: {n_inverted_spine}/{nu_audit} inward-flipped tip-spine normals "
                f"(min n.e_r={np.min(spine_rad_dots):+.5f}, max spanwise jump={max_tip_step_deg:.2f} deg) "
                f"and {len(inverted_tip_tris)} inverted tip-cap triangles (samples={inverted_tip_tris[:6]})"
            )

    # Also check JITRadialNurbsSession tip-spine normal orientation on open-water rotor
    jit_rn = JITRadialNurbsSession(Z=5, hand="right", kaplan_duct=False, n_u=49, n_v=29)
    rn_p = radial_nurbs.RadialNURBSParameters(Z=5, D_m=3.8, hub_ratio=0.19)
    rn_ev = jit_rn.evaluate_interactive(rn_p, active_law="pitch", active_cp_idx=2)
    s0_rn = rn_ev["S0_f64"]
    n0_rn = rn_ev["nrm0_f64"]
    r_rn = np.hypot(s0_rn[:, -1, 1], s0_rn[:, -1, 2])
    er_rn = np.column_stack([np.zeros(49), s0_rn[:, -1, 1] / r_rn, s0_rn[:, -1, 2] / r_rn])
    rn_spine_dots = np.sum(n0_rn[:, -1, :] * er_rn, axis=-1)
    n_inv_rn = int(np.sum(rn_spine_dots <= 0.0))
    if n_inv_rn > 0:
        failures.append(
            f"JITRadialNurbsSession: {n_inv_rn}/49 inward-flipped tip-spine normals (min n.e_r={np.min(rn_spine_dots):+.5f})"
        )

    assert not failures, "G2 Tip Cap & Kappel/CLT Tip-Curl normal/triangle continuity failures:\n  - " + "\n  - ".join(failures)


# ==============================================================================
# 4. 50-Sample Latin Hypercube Float64 AD Sweep & Retrofit Fit Sweep
# ==============================================================================


def test_04_lhs_50_sample_float64_jacfwd_surface_sensitivities() -> None:
    """Run a 50-sample Latin Hypercube sweep across all 7 radial laws (P/D, skew, rake, chord, thickness,
    camber, tip_curl) in float64; assert zero NaN/Inf and < 1e-6 max error vs central finite differences.
    """
    base = get_preset("high_skew_5blade_merchant")
    data = base.model_dump(mode="python")

    law_bounds = {
        "pitch_over_D": (0.60, 1.50),
        "rake_over_D": (-0.06, 0.12),
        "skew_deg": (-12.0, 50.0),
        "chord_over_D": (0.08, 0.45),
        "thickness_over_c": (0.022, 0.24),
        "camber_over_c": (0.002, 0.055),
        "tip_rake_over_D": (-0.035, 0.035),
    }
    for lname, (lo, hi) in law_bounds.items():
        for idx, cp in enumerate(data["radial_laws"][lname]["control_points"]):
            if lname in ("rake_over_D", "skew_deg", "tip_rake_over_D") and idx == 0:
                cp["locked"] = True
                cp["value"] = 0.0
            else:
                cp["locked"] = False
                cp["min_val"] = lo
                cp["max_val"] = hi
                cp["value"] = float(np.clip(cp["value"], lo, hi))

    spec_unlocked = PropellerSpec.model_validate(data)
    lo_vec, hi_vec = spec_unlocked.design_bounds()
    n_dim = len(lo_vec)
    assert n_dim == 32, f"Expected 32 unlocked design variables across all 7 laws, got {n_dim}"

    lhs_unit = qmc.LatinHypercube(d=n_dim, seed=20261210).random(n=50)
    lhs_samples = qmc.scale(lhs_unit, lo_vec, hi_vec)

    kernel = PersistentJITBladeKernel(spec_unlocked, n_u=33, n_v=21)
    kernel.warmup()

    eps_fd = 1.0e-6
    meta = _extract_static_meta(spec_unlocked)
    uu, vv = jnp.meshgrid(kernel.u_grid, kernel.v_grid, indexing="ij")
    th0 = float(blade_clocking_angles_math(spec_unlocked.Z, hand=spec_unlocked.hand, convention="maritime_studio")[0])

    @jax.jit
    def _central_fd_normal_sens(pv: jnp.ndarray, normals: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        eye = jnp.eye(n_dim, dtype=jnp.float64) * eps_fd

        def _eval_s(p_in: jnp.ndarray) -> jnp.ndarray:
            cmap = _reconstruct_law_coeffs(p_in, meta)
            return _eval_metasurface_uv_core(uu, vv, cmap, meta, xi_min=0.0, theta_clock=th0, apply_disk_center=True)

        s_plus = jax.vmap(_eval_s)(pv[None, :] + eye)   # (n_dim, n_u, n_v, 3)
        s_minus = jax.vmap(_eval_s)(pv[None, :] - eye)  # (n_dim, n_u, n_v, 3)
        dS_fd = jnp.transpose((s_plus - s_minus) / (2.0 * eps_fd), (1, 2, 3, 0))  # (n_u, n_v, 3, n_dim)
        nsens_fd = jnp.einsum("ijk,ijkl->ijl", normals, dS_fd)
        return dS_fd, nsens_fd

    max_nsens_abs_err = 0.0
    max_dS_abs_err = 0.0
    worst_sample_idx = -1
    worst_sample_vec: np.ndarray | None = None

    for s_idx in range(50):
        pv = lhs_samples[s_idx]
        jac_out = kernel.evaluate_full_jacobian(pv, pitch_offset_deg=0.0)
        S_ad = jac_out["S"]
        nrm_ad = jac_out["normals"]
        dS_ad = jac_out["dS_dp"]
        nsens_ad = jac_out["normal_sensitivities"]

        assert S_ad.dtype == np.float64 and dS_ad.dtype == np.float64 and nsens_ad.dtype == np.float64
        assert np.all(np.isfinite(S_ad)), f"LHS sample {s_idx}: NaN/Inf in surface S (p={pv.tolist()})"
        assert np.all(np.isfinite(nrm_ad)), f"LHS sample {s_idx}: NaN/Inf in normals (p={pv.tolist()})"
        assert np.all(np.isfinite(jac_out["mean_H"])), f"LHS sample {s_idx}: NaN/Inf in mean_H"
        assert np.all(np.isfinite(jac_out["gaussian_K"])), f"LHS sample {s_idx}: NaN/Inf in gaussian_K"
        assert np.all(np.isfinite(dS_ad)), f"LHS sample {s_idx}: NaN/Inf in jacfwd dS/dp (p={pv.tolist()})"
        assert np.all(np.isfinite(nsens_ad)), f"LHS sample {s_idx}: NaN/Inf in n.(dS/dp) (p={pv.tolist()})"

        dS_fd_j, nsens_fd_j = _central_fd_normal_sens(jnp.asarray(pv, dtype=jnp.float64), jnp.asarray(nrm_ad, dtype=jnp.float64))
        err_nsens = float(np.max(np.abs(nsens_ad - np.asarray(nsens_fd_j))))
        err_dS = float(np.max(np.abs(dS_ad - np.asarray(dS_fd_j))))

        if err_nsens > max_nsens_abs_err:
            max_nsens_abs_err = err_nsens
            worst_sample_idx = s_idx
            worst_sample_vec = pv.copy()
        max_dS_abs_err = max(max_dS_abs_err, err_dS)

        assert err_nsens < 1.0e-6, (
            f"LHS sample {s_idx} failed n.(dS/dp) FD check: max_err={err_nsens:.3e} >= 1e-6, p={pv.tolist()}"
        )
        assert err_dS < 1.0e-6, (
            f"LHS sample {s_idx} failed dS/dp FD check: max_err={err_dS:.3e} >= 1e-6, p={pv.tolist()}"
        )

    print(
        f"[Audit-4A] 50-sample 32-D LHS float64 jacfwd sweep: 0 NaNs/Infs, "
        f"max |n.dS/dp - FD| = {max_nsens_abs_err:.3e} (sample #{worst_sample_idx}), "
        f"max |dS/dp - FD| = {max_dS_abs_err:.3e}"
    )


def test_05a_retrofit_3d_scan_and_step_cad_sub_010mm_rms(tmp_path: Path) -> None:
    """Audit 3D `.stl` scan & zero-OCP `.step` CAD retrofit (`fitter.py` + `client_propeller.py`) < 0.10 mm RMS."""
    base = get_preset("high_skew_5blade_merchant")
    d = base.model_dump(mode="python")
    d["D_m"] = 0.250
    d["Z"] = 5
    d["hand"] = "right"
    d["hub"]["hub_ratio"] = 0.18
    d["foil_family"]["family"] = "cst"
    d["foil_family"]["cst_thickness_weights"] = [0.19, 0.24, 0.21, 0.15]
    d["foil_family"]["cst_camber_weights"] = [0.13, 0.20, 0.18, 0.11]
    d["foil_family"]["t_te_over_c"] = 0.009
    d["foil_family"]["t_te_min_m"] = 0.00015
    d["foil_family"]["n_chord"] = 77
    d["foil_family"]["n_radial"] = 47
    d["operating_point"]["V_s_ms"] = 2.5
    d["operating_point"]["thrust_req_N"] = 95.0
    d["operating_point"]["shaft_rpm"] = 900.0
    gt_spec = PropellerSpec.model_validate(d)

    # 1. Arbitrary clocked (+23.7 deg) unstructured 3D `.stl` scan
    asm = build_fast_cfd_TrackA_assembly(gt_spec, include_mrf_fluid=False, compute_scalars=False)
    verts_rot = asm.vertices_m.copy()
    ang = math.radians(23.7)
    ca, sa = math.cos(ang), math.sin(ang)
    verts_rot[:, 1] = asm.vertices_m[:, 1] * ca - asm.vertices_m[:, 2] * sa
    verts_rot[:, 2] = asm.vertices_m[:, 1] * sa + asm.vertices_m[:, 2] * ca

    stl_path = tmp_path / "client_scan_250mm.stl"
    trimesh.Trimesh(vertices=verts_rot, faces=asm.triangles, process=False).export(str(stl_path))

    re_stl = reverse_engineer_from_3d_cad(stl_path, hand="auto")
    assert re_stl.detected_Z == 5
    assert re_stl.detected_hand == "right"
    assert abs(re_stl.detected_D_m - 0.250) < 1.5e-3
    assert re_stl.rms_error_mm < 0.10, f"3D STL scan retrofit RMS {re_stl.rms_error_mm:.5f} mm >= 0.10 mm"

    # 2. Zero-OCP `.step` import through `client_propeller.build_geometry_from_3d_cad`
    step_path = tmp_path / "client_blade_250mm.step"
    export_propforge_step_ap242(gt_spec, step_path, n_u=65, n_v=37)
    geom_step, meta_step = client_propeller.build_geometry_from_3d_cad(step_path, hand="right")
    assert geom_step.Z == 5
    assert abs(geom_step.D_m - 0.250) < 1.5e-3
    assert float(meta_step["rms_error_mm"]) < 0.10, f"3D STEP retrofit RMS {meta_step['rms_error_mm']:.5f} mm >= 0.10 mm"
    print(
        f"[Audit-4B] 3D CAD retrofit RMS: STL={re_stl.rms_error_mm:.5f} mm (P95={re_stl.p95_error_mm:.5f} mm), "
        f"STEP={meta_step['rms_error_mm']:.5f} mm"
    )


def test_05b_retrofit_offsets_table_csv_and_xlsx_sub_010mm_3d_rms(tmp_path: Path) -> None:
    """Audit ISO 484 / ITTC `.csv` & `.xlsx` offset-table retrofit (`reverse_engineer_from_offsets_table`),
    verifying BOTH reported RMS < 0.10 mm AND true 3D point-to-MetaSurface orthogonal RMS < 0.10 mm.
    """
    csv_std = client_propeller.write_sample_client_offsets_csv(
        tmp_path / "client_offsets_std_250mm.csv", D_m=0.250, Z=4
    )
    re_csv = reverse_engineer_from_offsets_table(csv_std, Z=4, D_m=0.250, hand="right")

    # Also test a moderate-aspect-ratio client offset table (AE/A0 ~ 0.42, c/D ~ 0.15..0.21)
    narrow_csv = tmp_path / "client_offsets_moderate_chord_250mm.csv"
    narrow_csv.write_text(
        "\n".join(
            [
                "r_over_R,c_over_D,P_over_D,skew_deg,rake_over_D,t_over_c,f_over_c",
                "0.20,0.1550,0.9000,-1.5,0.0000,0.1980,0.0220",
                "0.30,0.1780,0.9500,-1.0,0.0030,0.1560,0.0250",
                "0.40,0.1960,0.9900,0.2,0.0060,0.1230,0.0265",
                "0.50,0.2080,1.0150,2.5,0.0090,0.0960,0.0270",
                "0.60,0.2120,1.0250,5.8,0.0120,0.0750,0.0260",
                "0.70,0.2040,1.0150,9.6,0.0150,0.0590,0.0240",
                "0.80,0.1820,0.9850,13.8,0.0180,0.0460,0.0210",
                "0.90,0.1380,0.9450,18.0,0.0210,0.0360,0.0170",
                "0.95,0.0980,0.9200,20.2,0.0225,0.0310,0.0140",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    re_narrow = reverse_engineer_from_offsets_table(narrow_csv, Z=4, D_m=0.250, hand="right")

    # Build OOXML `.xlsx` from standard CSV without requiring openpyxl
    rows_data = [
        ln.split(",")
        for ln in csv_std.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    sheet_rows_xml = []
    for r_idx, row_cells in enumerate(rows_data, start=1):
        c_xml = []
        for c_idx, tok in enumerate(row_cells):
            col_ltr = chr(ord("A") + c_idx)
            s_tok = tok.strip()
            try:
                c_xml.append(f'<c r="{col_ltr}{r_idx}"><v>{float(s_tok)}</v></c>')
            except ValueError:
                c_xml.append(f'<c r="{col_ltr}{r_idx}" t="inlineStr"><is><t>{s_tok}</t></is></c>')
        sheet_rows_xml.append(f'<row r="{r_idx}">{"".join(c_xml)}</row>')

    xlsx_path = tmp_path / "client_offsets_std_250mm.xlsx"
    with zipfile.ZipFile(str(xlsx_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheets><sheet name="Offsets" sheetId="1" r:id="rId1" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/></sheets>'
            "</workbook>",
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(sheet_rows_xml)}</sheetData>'
            "</worksheet>",
        )
    re_xlsx = reverse_engineer_from_offsets_table(xlsx_path, Z=4, D_m=0.250, hand="right")

    # Independent 3D orthogonal point-to-MetaSurface distance check on the offset-table 3D cylindrical station cloud
    pts_3d: List[np.ndarray] = []
    for st in re_csv.hullres_geometry.stations:
        pu = section_to_3d_cylindrical(
            st.s_upper, st.y_upper, r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad,
            rake_gen_m=st.rake_gen_m, hand="right", theta_blade_rad=0.0,
        )
        pl = section_to_3d_cylindrical(
            st.s_lower, st.y_lower, r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad,
            rake_gen_m=st.rake_gen_m, hand="right", theta_blade_rad=0.0,
        )
        pts_3d.extend((pu, pl))
    cloud_3d = np.vstack(pts_3d)
    th0 = float(blade_clocking_angles_math(4, hand="right", convention="maritime_studio")[0])
    errs_3d_mm = 1000.0 * _compute_point_to_metasurface_errors_m(re_csv.propforge_spec, cloud_3d, theta_clock0=th0)
    rms_3d_mm = float(np.sqrt(np.mean(errs_3d_mm * errs_3d_mm)))

    print(
        f"[Audit-4C] Offsets retrofit RMS: std_csv_reported={re_csv.rms_error_mm:.5f} mm, "
        f"narrow_csv_reported={re_narrow.rms_error_mm:.5f} mm, xlsx_reported={re_xlsx.rms_error_mm:.5f} mm, "
        f"std_csv_true_3d_metasurface_rms={rms_3d_mm:.5f} mm"
    )
    assert re_csv.rms_error_mm < 0.10, f"Standard CSV offsets reported RMS {re_csv.rms_error_mm:.5f} mm >= 0.10 mm"
    assert re_xlsx.rms_error_mm < 0.10, f"XLSX offsets reported RMS {re_xlsx.rms_error_mm:.5f} mm >= 0.10 mm"
    assert re_narrow.rms_error_mm < 0.10, (
        f"Moderate-chord CSV offsets reported RMS {re_narrow.rms_error_mm:.5f} mm >= 0.10 mm "
        "(uncompensated sqrt(c^2 + 0.015^2) chord floor inflation in reverse_engineer_from_offsets_table)"
    )
    assert rms_3d_mm < 0.10, (
        f"True 3D point-to-MetaSurface orthogonal RMS of offset-table twin = {rms_3d_mm:.5f} mm >= 0.10 mm "
        "(uncompensated r(xi)=sqrt(r_raw^2+(0.04*D)^2) radial floor + chord/TE mismatch in reverse_engineer_from_offsets_table)"
    )


# ==============================================================================
# 5. Hot-to-Cold (`Unloaded CNC`) Inverse Pre-Twist Convergence & Edge Smoothness
# ==============================================================================


def test_06_hot_to_cold_unloaded_cnc_inverse_pretwist() -> None:
    """Verify hot-to-cold `Unloaded CNC` inverse pre-twist converges (< 1e-4 normalized residual) without
    wrinkling leading or trailing edges across BOTH PropForge hydroelastic solver and Studio FSI + rotor API.
    """
    # Part A: PropForge Aitken fixed-point cold-to-hot inverse pre-twist solver (Cu3 NAB, CFRP, and Kappel-curled)
    pf_cases = (
        ("merchant_cu3_nab", get_preset("high_skew_5blade_merchant"), 0.011, -2.1),
        ("auv_cfrp_flexible", get_preset("low_noise_auv_propulsor"), 0.016, -2.9),
        ("kappel_curled_cu3", _make_tip_curled_spec(get_preset("high_skew_5blade_merchant"), -0.028), 0.012, -2.3),
    )

    for tag, sp, flap_frac, twist_deg in pf_cases:
        op_fn = build_coupled_bending_torsion_operator(
            sp, tip_flap_fraction_of_D=flap_frac, tip_twist_deg=twist_deg
        )
        res = solve_cold_to_hot_pretwist(sp, deflection_fn=op_fn, tol_rel_D=1.0e-5, max_iters=25, n_u=45, n_v=31)
        assert res["converged"] is True, f"[{tag}] PropForge pre-twist failed to converge: {res['history_rel_error']}"
        assert res["final_rel_error_over_D"] < 1.0e-4, (
            f"[{tag}] Normalized pre-twist residual {res['final_rel_error_over_D']:.3e} >= 1e-4"
        )
        assert res["max_pretwist_offset_mm"] > 1.0

        # Independent forward equilibrium check: S_jig + delta_u(S_jig) == S_hot
        s_hot = res["S_hot"]
        s_cold = res["S_jig_cold"]
        indep_rel_err = float(np.max(np.linalg.norm((s_cold + op_fn(s_cold)) - s_hot, axis=-1))) / sp.D_m
        assert indep_rel_err < 1.0e-4

        # Verify cold bicubic C2 NURBS surface refit reproduces S_jig_cold to machine precision (< 1e-11 m)
        u_g = jnp.linspace(0.0, 1.0, 45, dtype=jnp.float64)
        v_g = jnp.linspace(0.0, 1.0, 31, dtype=jnp.float64)
        s_nurbs_eval = np.asarray(evaluate_nurbs_grid_jax(res["cold_nurbs"], u_g, v_g), dtype=np.float64)
        assert float(np.max(np.linalg.norm(s_nurbs_eval - s_cold, axis=-1))) < 1.0e-11

        # Verify zero LE or TE wrinkling across the working span (j = 0 .. nv - 3, before G2 tip cap closure)
        mid_u = s_hot.shape[0] // 2
        le_turn_hot, le_turn_cold, le_saw = _check_edge_wrinkle_free(s_hot[mid_u, :-2, :], s_cold[mid_u, :-2, :])
        te_p_turn_hot, te_p_turn_cold, te_p_saw = _check_edge_wrinkle_free(s_hot[0, :-2, :], s_cold[0, :-2, :])
        te_s_turn_hot, te_s_turn_cold, te_s_saw = _check_edge_wrinkle_free(s_hot[-1, :-2, :], s_cold[-1, :-2, :])

        assert abs(le_turn_cold - le_turn_hot) < 1.5, f"[{tag}] LE wrinkling kink detected: {le_turn_hot:.2f} -> {le_turn_cold:.2f} deg"
        assert abs(te_p_turn_cold - te_p_turn_hot) < 1.5, f"[{tag}] Pressure TE wrinkling detected: {te_p_turn_hot:.2f} -> {te_p_turn_cold:.2f} deg"
        assert abs(te_s_turn_cold - te_s_turn_hot) < 1.5, f"[{tag}] Suction TE wrinkling detected: {te_s_turn_hot:.2f} -> {te_s_turn_cold:.2f} deg"
        assert le_saw == 0, f"[{tag}] Sawtooth wrinkling detected along pre-twisted LE ({le_saw} reversals)"
        assert te_p_saw == 0, f"[{tag}] Sawtooth wrinkling detected along pre-twisted pressure TE ({te_p_saw} reversals)"
        assert te_s_saw == 0, f"[{tag}] Sawtooth wrinkling detected along pre-twisted suction TE ({te_s_saw} reversals)"

        # Verify sparse FEA nodal deflection cloud projection preserves smoothness
        cloud_xyz = s_hot[::2, ::2, :].reshape(-1, 3)
        cloud_uvw = op_fn(s_hot)[::2, ::2, :].reshape(-1, 3)
        mapped = map_nodal_fea_deflections_to_uv(s_hot, cloud_xyz, cloud_uvw, k_neighbors=6)
        assert np.all(np.isfinite(mapped))
        assert float(np.max(np.abs(mapped[::2, ::2, :] - op_fn(s_hot)[::2, ::2, :]))) < 1.0e-10

        print(
            f"[Audit-5A/{tag}] iters={res['iterations']}, rel_err={res['final_rel_error_over_D']:.3e}, "
            f"offset={res['max_pretwist_offset_mm']:.2f} mm, LE_turn={le_turn_hot:.2f}->{le_turn_cold:.2f} deg, "
            f"TE_turn={te_s_turn_hot:.2f}->{te_s_turn_cold:.2f} deg"
        )

    # Part B: Adriti Maritime Studio 2-Way Hydro-Elastic FSI (`geometry_unloaded`) + `/api/mesh/rotor?unloaded=true`
    params = radial_nurbs.RadialNURBSParameters(
        Z=5,
        D_m=4.8,
        hub_ratio=0.19,
        pd_07=1.06,
        ae_a0=0.66,
        rpm=118.0,
        skew_ctrl_deg=[0.0, -4.5, 2.0, 18.0, 34.0],
    )
    b_spec = BladeDesignSpec(
        Z=5,
        D_m=4.8,
        hub_ratio=0.19,
        material="Cu3_NAB",
        conditions=[
            OperatingCondition(
                ship_speed_ms=9.6,
                wake_fraction_eff=0.24,
                thrust_req_N=520_000.0,
                shaft_rpm=118.0,
            )
        ],
    )
    geom_running = radial_nurbs.build_geometry_from_radial_nurbs(params, b_spec, b_spec.primary_condition)
    geom_unloaded, fsi_rep = strength.solve_2way_hydroelastic_fsi(
        geom_running, b_spec.primary_condition, material="Cu3_NAB", max_fsi_iters=2
    )

    assert geom_unloaded.is_unloaded_manufacturing is True
    assert geom_running.is_unloaded_manufacturing is False
    tip_defl_mm = float(fsi_rep["tip_deflection_mm"])
    rec_3d_mm = float(fsi_rep["max_3d_recovery_error_mm"])
    norm_res_over_D = rec_3d_mm / (geom_running.D_m * 1000.0)
    norm_res_over_tip = rec_3d_mm / max(tip_defl_mm, 1.0e-9)

    assert tip_defl_mm > 0.2, f"Expected measurable elastic tip deflection, got {tip_defl_mm:.5f} mm"
    assert norm_res_over_D < 1.0e-4, f"Studio unloaded pre-twist residual/D = {norm_res_over_D:.3e} >= 1e-4"
    assert norm_res_over_tip < 1.0e-4, f"Studio unloaded pre-twist residual/tip_defl = {norm_res_over_tip:.3e} >= 1e-4"

    # Verify zero LE / TE wrinkling across Studio RadialStation 3D curves & preserved section thickness
    le_run, te_run, le_unl, te_unl = [], [], [], []
    for st_r, st_u in zip(geom_running.stations, geom_unloaded.stations):
        assert abs(st_r.t_max_m - st_u.t_max_m) < 1.0e-12
        assert abs(st_r.chord_m - st_u.chord_m) < 1.0e-12
        pu_r = section_to_3d_cylindrical(
            st_r.s_upper, st_r.y_upper, r=st_r.r_m, phi_rad=st_r.phi_rad,
            skew_rad=st_r.skew_rad, rake_gen_m=st_r.rake_gen_m, hand=geom_running.hand,
        )
        pu_u = section_to_3d_cylindrical(
            st_u.s_upper, st_u.y_upper, r=st_u.r_m, phi_rad=st_u.phi_rad,
            skew_rad=st_u.skew_rad, rake_gen_m=st_u.rake_gen_m, hand=geom_unloaded.hand,
        )
        le_run.append(pu_r[0])
        te_run.append(pu_r[-1])
        le_unl.append(pu_u[0])
        te_unl.append(pu_u[-1])

    le_t_r, le_t_u, le_saw_st = _check_edge_wrinkle_free(np.asarray(le_run), np.asarray(le_unl))
    te_t_r, te_t_u, te_saw_st = _check_edge_wrinkle_free(np.asarray(te_run), np.asarray(te_unl))
    assert abs(le_t_u - le_t_r) < 1.5, f"Studio unloaded LE wrinkled: {le_t_r:.2f} -> {le_t_u:.2f} deg"
    assert abs(te_t_u - te_t_r) < 1.5, f"Studio unloaded TE wrinkled: {te_t_r:.2f} -> {te_t_u:.2f} deg"
    assert le_saw_st == 0 and te_saw_st == 0

    # Verify StudioSession & FastAPI `/api/mesh/rotor?unloaded=false` vs `unloaded=true` toggle
    sess = StudioSession()
    sess.blade_result = BladeDesignResult(
        spec=b_spec,
        geometry_running=geom_running,
        geometry_unloaded=geom_unloaded,
    )
    client = TestClient(create_app(sess))
    resp_hot = client.get("/api/mesh/rotor?unloaded=false")
    resp_cold = client.get("/api/mesh/rotor?unloaded=true")
    assert resp_hot.status_code == 200 and resp_cold.status_code == 200

    meta_hot, bufs_hot = unpack_binary_bundle(resp_hot.content)
    meta_cold, bufs_cold = unpack_binary_bundle(resp_cold.content)
    assert meta_hot["loaded"] is True and meta_cold["loaded"] is True
    assert bufs_hot["blades_positions"].shape == bufs_cold["blades_positions"].shape

    view_to_ship_scale = float(meta_hot["D_ship_m"]) / max(float(meta_hot["D_view_m"]), 1.0e-9)
    max_ship_shift_mm = (
        float(np.max(np.linalg.norm(bufs_cold["blades_positions"] - bufs_hot["blades_positions"], axis=-1)))
        * view_to_ship_scale
        * 1000.0
    )
    assert max_ship_shift_mm > 0.15, (
        f"Expected non-zero cold-jig CNC vertex displacement when toggling unloaded=true, got {max_ship_shift_mm:.5f} mm"
    )
    print(
        f"[Audit-5B/Studio] tip_defl={tip_defl_mm:.3f} mm, 3d_rec_err={rec_3d_mm:.5f} mm "
        f"(err/D={norm_res_over_D:.3e}, err/tip={norm_res_over_tip:.3e}), "
        f"HRBS hot->unloaded ship-scale shift={max_ship_shift_mm:.3f} mm"
    )
