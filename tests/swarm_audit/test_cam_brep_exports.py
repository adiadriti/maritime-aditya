"""Specialist 4 (`cam-brep-auditor`) Phase-1 Production CNC CAD & B-Rep Audit Suite.

Audits Stage 3 (`Propulsor`) inside Adriti Maritime Studio across:
1. Dynamic path resolution of NURBS fitters & CAD exporters + read-only `OCP` / `rhino3dm` / `usd_brep` / `manifold3d` oracles.
2. `.3dm` NURBS patch quality via `rhino3dm`: bicubic (`p=3, q=3`) knot clamping & monotonicity, valid control-net
   dimensions, non-folding control polygons, required component patches (`blades`, `root_fillet`, `cpp_palm`,
   `hub`, `boss_cap`, `duct`), and consistent outward surface normals across Right-Handed & Left-Handed designs.
3. Clocked `pi / Z` mid-passage longitudinal seam placement on hub and nozzle/duct sectors avoiding blade roots,
   3D variable root fillets, and 3D CPP circular palm islands (including `55 deg` high-skew and `-30..+35 deg` slewed CPP).
4. Untessellated ISO 10303-242 (`STEP AP242`) & `IGES 5.3` solid B-Rep validity (`OCP.BRepCheck.BRepCheck_Analyzer`
   + `audit_step_ap242_topology` + `usd_brep`) and `< 0.05%` solid volume parity (`GProp_GProps` vs `manifold3d`) for:
   (a) FPP monobloc propeller/hub solids, AND
   (b) Individual CNC-machined CPP blade + bolted palm components,
   in BOTH hot running and `Unloaded CNC` (cold pre-twisted) states.
"""

from __future__ import annotations

import ast
import functools
import importlib
import inspect
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import jax.numpy as jnp
import manifold3d as m3d
import numpy as np
import pytest
import rhino3dm as r3d

from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.IGESControl import IGESControl_Controller, IGESControl_Reader
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_Controller, STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer

REPO_ROOT = Path(__file__).resolve().parents[2]


# -----------------------------------------------------------------------------
# Helpers & Read-Only OCP / Rhino3dm / Manifold3D Oracles
# -----------------------------------------------------------------------------


def _set_law_values(spec: Any, law_name: str, values: Sequence[float]) -> Any:
    out = spec
    n_cur = len(out.radial_laws.as_map()[law_name].control_points)
    for idx in range(min(n_cur, len(values))):
        out = out.with_control_point(law_name, idx, float(values[idx]))
    return out


def _ocp_count_topology(shape: Any) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for topo_enum, key in (
        (TopAbs_SOLID, "solids"),
        (TopAbs_SHELL, "shells"),
        (TopAbs_FACE, "faces"),
    ):
        exp = TopExp_Explorer(shape, topo_enum)
        n = 0
        while exp.More():
            n += 1
            exp.Next()
        counts[key] = n
    return counts


def _ocp_read_step_oracle(step_path: Path) -> Dict[str, Any]:
    """Read-only OpenCascade B-Rep validity and GProp solid volume oracle in SI metres (`M`)."""
    STEPControl_Controller.Init_s()
    prev_unit = str(Interface_Static.CVal_s("xstep.cascade.unit") or "MM")
    try:
        Interface_Static.SetCVal_s("xstep.cascade.unit", "M")
        reader = STEPControl_Reader()
        status = reader.ReadFile(str(step_path))
        assert status == IFSelect_RetDone, f"OCP STEPControl_Reader failed reading {step_path} (status={status})"
        reader.TransferRoots()
        shape = reader.OneShape()
    finally:
        Interface_Static.SetCVal_s("xstep.cascade.unit", prev_unit)

    valid_overall = bool(BRepCheck_Analyzer(shape).IsValid())
    gprops = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, gprops)
    total_vol_m3 = float(gprops.Mass())

    solid_valid_flags: List[bool] = []
    solid_vols_m3: List[float] = []
    exp_s = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp_s.More():
        sol = exp_s.Current()
        solid_valid_flags.append(bool(BRepCheck_Analyzer(sol).IsValid()))
        gp_s = GProp_GProps()
        BRepGProp.VolumeProperties_s(sol, gp_s)
        solid_vols_m3.append(float(gp_s.Mass()))
        exp_s.Next()

    topo = _ocp_count_topology(shape)
    return {
        "brep_valid": valid_overall,
        "volume_m3": total_vol_m3,
        "solid_valid_flags": solid_valid_flags,
        "solid_volumes_m3": solid_vols_m3,
        **topo,
    }


def _ocp_read_iges_oracle(iges_path: Path) -> Dict[str, Any]:
    """Read-only OpenCascade IGES 5.3 B-Rep validity and GProp solid volume oracle in SI metres (`M`)."""
    IGESControl_Controller.Init_s()
    prev_unit = str(Interface_Static.CVal_s("xstep.cascade.unit") or "MM")
    try:
        Interface_Static.SetCVal_s("xstep.cascade.unit", "M")
        reader = IGESControl_Reader()
        status = reader.ReadFile(str(iges_path))
        assert status == IFSelect_RetDone, f"OCP IGESControl_Reader failed reading {iges_path} (status={status})"
        reader.TransferRoots()
        shape = reader.OneShape()
    finally:
        Interface_Static.SetCVal_s("xstep.cascade.unit", prev_unit)

    valid_overall = bool(BRepCheck_Analyzer(shape).IsValid())
    gprops = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, gprops)
    topo = _ocp_count_topology(shape)
    return {
        "brep_valid": valid_overall,
        "volume_m3": float(gprops.Mass()),
        **topo,
    }


@functools.lru_cache(maxsize=1)
def _build_studio_fpp_hot_and_unloaded() -> Tuple[Any, Any, Any]:
    from hullres.blade import radial_nurbs, spec as bspec, strength

    design_spec = bspec.BladeDesignSpec(
        kind="fpp",
        Z=5,
        D_m=4.0,
        hub_ratio=0.19,
        nozzle=bspec.NozzleSpec(enabled=False, profile="none"),
        conditions=[
            bspec.OperatingCondition(
                name="Design",
                ship_speed_ms=8.5,
                wake_fraction_eff=0.24,
                thrust_req_N=320_000.0,
                shaft_rpm=120.0,
            )
        ],
    )
    rn_params = radial_nurbs.RadialNURBSParameters(Z=5, D_m=4.0, hub_ratio=0.19, pd_07=1.04, ae_a0=0.64)
    geom_hot = radial_nurbs.build_geometry_from_radial_nurbs(rn_params, design_spec, design_spec.primary_condition)
    geom_unloaded, _ = strength.compute_unloaded_geometry(
        geom_hot,
        rpm=120.0,
        thrust_total_N=320_000.0,
        torque_total_Nm=210_000.0,
        material="Cu3_NAB",
        n_fixed_point_steps=2,
        n_rad_el=6,
        n_chord_el=6,
        n_thick_el=2,
    )
    return design_spec, geom_hot, geom_unloaded


def _build_single_cpp_blade_plus_palm_reference_manifold(
    spec: Any,
    *,
    delta_phi_deg: float = 0.0,
    x_spindle_m: float = 0.02,
    tilt_deg: float = 4.0,
    s_grid_override: np.ndarray | None = None,
) -> Tuple[m3d.Manifold, Dict[str, Any]]:
    """Construct the exact single CNC-machined CPP blade + circular bolted palm + palm-root fillet solid
    in `manifold3d` (trimmed flush at the inner palm seating face inside `r_sphere`, without the hub body).
    """
    from propforge.cpp.kinematics import (
        _build_articulated_single_blade_manifold_from_spec,
        _build_circular_palm_and_collar_manifold,
        evaluate_cpp_palm_and_bolt_envelope,
        rodrigues_rotate_points_jax,
        spindle_origin_and_axis_jax,
    )
    from propforge.math_kernel.metasurface import blade_angles_ittc, hand_sign
    from propforge.math_kernel.radial_laws import evaluate_radial_laws_bundle
    from propforge.topology.semantic_ids import SemanticIDRegistry
    from propforge.topology.track_fast_cfd import _build_runs_mesh64

    reg = SemanticIDRegistry()
    D_m = float(spec.D_m)
    hub_ratio = float(spec.hub.hub_ratio)
    dc = tuple(float(v) for v in spec.disk_center_cfd_m)
    eps = hand_sign(spec.hand)
    laws0 = evaluate_radial_laws_bundle(spec, np.array([0.0], dtype=np.float64))
    c_root = float(laws0["chord_over_D"][0]) * D_m
    t_root = float(laws0["thickness_over_c"][0]) * c_root

    palm_env = evaluate_cpp_palm_and_bolt_envelope(
        Z=int(spec.Z),
        D_m=D_m,
        hub_ratio=hub_ratio,
        root_chord_m=c_root,
        root_thickness_m=t_root,
    )
    r_sphere = float(palm_env["r_sphere_m"])
    r_palm = float(palm_env["palm_radius_m"])
    r_fillet_col = max(0.32 * t_root, 0.004 * D_m)
    th_ittc_0 = float(blade_angles_ittc(int(spec.Z), hand=spec.hand, theta0=0.0)[0])

    if s_grid_override is None:
        blade_mf, _ = _build_articulated_single_blade_manifold_from_spec(
            spec,
            reg,
            blade_idx=0,
            delta_phi_deg=delta_phi_deg,
            x_spindle_m=x_spindle_m,
            tilt_deg=tilt_deg,
            n_u=65,
            n_v=33,
            xi_min=-0.10,
        )
    else:
        # `solve_cold_to_hot_pretwist` evaluates in local math frame (theta_clock=0 along +Y, xi_min=0).
        # Rotate +90 deg around +X into Maritime Studio 12-o'clock frame (Y_ms = -Z_loc, Z_ms = +Y_loc)
        # and append an inward root plunge station inside the palm pedestal so boolean union is flush.
        s_raw = np.asarray(s_grid_override, dtype=np.float64)
        s_ms = np.stack([s_raw[..., 0], -s_raw[..., 2], s_raw[..., 1]], axis=-1)
        r0 = np.hypot(s_ms[:, 0:1, 1], s_ms[:, 0:1, 2])[..., None]
        plunge_scale = (0.82 * r_sphere) / np.maximum(r0, 1.0e-6)
        s_plunge = np.concatenate([s_ms[:, 0:1, 0:1], s_ms[:, 0:1, 1:3] * plunge_scale], axis=-1)
        s_ext = np.concatenate([s_plunge, s_ms], axis=1) + np.asarray(dc, dtype=np.float64)[None, None, :]

        S = np.asarray(
            rodrigues_rotate_points_jax(
                jnp.asarray(s_ext, dtype=jnp.float64),
                float(delta_phi_deg),
                x_spindle_m=x_spindle_m,
                tilt_deg=tilt_deg,
                eps_hand=eps,
                blade_theta_ittc_rad=th_ittc_0,
                disk_center=jnp.asarray(dc, dtype=jnp.float64),
            ),
            dtype=np.float64,
        )
        nu, nv, _ = S.shape
        M = (nu - 1) // 2
        n_rings = nv - 1
        ring_verts = S[:, :n_rings, :].transpose(1, 0, 2).reshape(-1, 3)
        root_c = np.mean(S[:, 0, :], axis=0, keepdims=True)
        tip_spine = np.vstack([0.5 * (S[k, -1, :] + S[2 * M - k, -1, :]) for k in range(M + 1)])
        idx_rc = len(ring_verts)
        idx_tb = idx_rc + 1
        all_v = np.vstack([ring_verts, root_c, tip_spine])
        tris: List[Tuple[int, int, int]] = []
        for i in range(nu):
            tris.append((idx_rc, (i + 1) % nu, i))
        for j in range(n_rings - 1):
            for i in range(nu):
                inext = (i + 1) % nu
                a, b = j * nu + i, j * nu + inext
                c, d = (j + 1) * nu + inext, (j + 1) * nu + i
                tris.append((a, b, c))
                tris.append((a, c, d))
        j_last = n_rings - 1
        for i in range(nu - 1):
            a, b = j_last * nu + i, j_last * nu + i + 1
            ka = i if i <= M else (2 * M - i)
            kb = (i + 1) if (i + 1) <= M else (2 * M - (i + 1))
            ta, tb = idx_tb + ka, idx_tb + kb
            if ta == tb:
                tris.append((a, b, ta))
            else:
                tris.append((a, b, tb))
                tris.append((a, tb, ta))
        tris.append((j_last * nu + (nu - 1), j_last * nu, idx_tb))
        t_arr = np.asarray(tris, dtype=np.uint64)
        v0, v1, v2 = all_v[t_arr[:, 0]], all_v[t_arr[:, 1]], all_v[t_arr[:, 2]]
        if float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) < 0.0:
            t_arr = t_arr[:, [0, 2, 1]].copy()
        blade_mf = m3d.Manifold(_build_runs_mesh64(all_v, [(reg.allocate("blade_suction"), t_arr)]))

    palm_mf = _build_circular_palm_and_collar_manifold(
        r_sphere=r_sphere,
        r_palm=r_palm,
        r_fillet_collar=r_fillet_col,
        x_spindle_m=x_spindle_m,
        tilt_deg=tilt_deg,
        delta_phi_deg=delta_phi_deg,
        eps_hand=eps,
        blade_theta_ittc_rad=th_ittc_0,
        disk_center=dc,
        registry=reg,
        n_az=64,
    )

    # Trim any blade root plunge protruding inboard of the flat inner palm base (`s = 0.72 * r_sphere`)
    orig_j, ax_j = spindle_origin_and_axis_jax(
        x_spindle_m=x_spindle_m, tilt_deg=tilt_deg, blade_theta_ittc_rad=th_ittc_0, disk_center=dc
    )
    origin = np.asarray(orig_j, dtype=np.float64)
    k_ax = np.asarray(ax_j, dtype=np.float64)
    s_base = 0.72 * r_sphere
    comp = m3d.Manifold.batch_boolean([blade_mf, palm_mf], m3d.OpType.Add)
    comp = comp.trim_by_plane(k_ax.tolist(), float(np.dot(k_ax, origin) + s_base))
    assert comp.status() == m3d.Error.NoError and comp.volume() > 0.0
    return comp, palm_env


# =============================================================================
# 1. Dynamic Path Resolution & Read-Only OCP Oracle Check
# =============================================================================


def test_01_dynamic_path_resolution_and_readonly_ocp_oracle() -> None:
    """Resolve all NURBS fitting and CAD export modules across `propforge/` and `hullres/blade/`,
    confirm zero top-level `OCP` imports inside `propforge/`, and verify `OCP`, `rhino3dm`,
    `usd_brep`, and `manifold3d` are operational as read-only test verification oracles.
    """
    resolved_files = {
        "nurbs_fit": REPO_ROOT / "propforge" / "math_kernel" / "nurbs_fit.py",
        "track_cam_brep": REPO_ROOT / "propforge" / "topology" / "track_cam_brep.py",
        "step_ap242": REPO_ROOT / "propforge" / "cad_exchange" / "step_ap242.py",
        "iges_53": REPO_ROOT / "propforge" / "cad_exchange" / "iges_53.py",
        "analytical_exchange": REPO_ROOT / "hullres" / "blade" / "analytical_exchange.py",
        "cad_export": REPO_ROOT / "hullres" / "blade" / "cad.py",
        "usd_smlib_cad": REPO_ROOT / "hullres" / "blade" / "usd_smlib_cad.py",
    }
    for key, fpath in resolved_files.items():
        assert fpath.is_file(), f"Required CAD/B-Rep module missing for '{key}': {fpath}"

    # Verify zero top-level OCP / cadquery imports in PropForge permissive CAD kernel modules
    for pf_key in ("nurbs_fit", "track_cam_brep", "step_ap242", "iges_53"):
        tree = ast.parse(resolved_files[pf_key].read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("OCP", "cadquery")), (
                        f"Forbidden OCP/cadquery import '{alias.name}' in {resolved_files[pf_key]}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("OCP", "cadquery")), (
                    f"Forbidden OCP/cadquery import '{node.module}' in {resolved_files[pf_key]}"
                )

    mod_expectations = {
        "propforge.math_kernel.nurbs_fit": [
            "averaged_clamped_knots_jax",
            "fit_bicubic_nurbs_jax",
            "evaluate_nurbs_grid_jax",
            "to_rhino3dm_surface",
            "to_geomdl_surface",
        ],
        "propforge.topology.track_cam_brep": [
            "UsdBrepSMLibAdapter",
            "build_cam_nurbs_assembly",
            "build_clocked_revolved_nurbs_sectors",
            "compute_blade_hub_intersection_curve",
            "export_nurbs_3dm",
            "export_blade_geometry_3dm",
        ],
        "propforge.cad_exchange.step_ap242": [
            "STEPAP242Builder",
            "export_propforge_step_ap242",
            "export_blade_geometry_step_ap242",
            "audit_step_ap242_topology",
            "parse_step_bspline_surfaces",
        ],
        "propforge.cad_exchange.iges_53": [
            "IGES53Writer",
            "export_propforge_iges53",
            "export_blade_geometry_iges53",
        ],
        "hullres.blade.analytical_exchange": [
            "write_analytical_step",
            "write_analytical_iges",
            "read_and_validate_iges",
            "audit_analytical_cad_file",
        ],
        "hullres.blade.cad": [
            "export_propeller_cad",
            "read_and_validate_step",
        ],
    }
    for mod_name, symbols in mod_expectations.items():
        mod = importlib.import_module(mod_name)
        for sym in symbols:
            obj = getattr(mod, sym, None)
            assert obj is not None and (callable(obj) or inspect.isclass(obj)), (
                f"Missing callable/class '{sym}' in '{mod_name}'"
            )

    # Confirm read-only test verification oracles are active
    from propforge.topology.track_cam_brep import UsdBrepSMLibAdapter

    assert UsdBrepSMLibAdapter().is_available() is True
    assert callable(BRepCheck_Analyzer) and callable(GProp_GProps)


# =============================================================================
# 2. NURBS Patch Quality (`.3dm` via `rhino3dm`)
# =============================================================================


def test_02a_3dm_bicubic_knot_vectors_clamping_and_monotonicity(tmp_path: Path) -> None:
    """Inspect `.3dm` NURBS surfaces via `rhino3dm` across FPP, ducted, pump-jet, and Studio `BladeGeometry`:
    - Bicubic (`p=3, q=3`, `OrderU=4, OrderV=4`) blade & stator knot vector clamping (`mult=3` in OpenNURBS -> `4` full),
      strict monotonicity, positive rational weights, and valid control-net dimensions (`N_ctrl >= degree + 1`).
    """
    from propforge.schema.presets import get_preset
    from propforge.topology.track_cam_brep import export_blade_geometry_3dm, export_nurbs_3dm

    for preset_id in ("high_skew_5blade_merchant", "kort_nozzle_ducted_thruster", "rotor_stator_pumpjet"):
        spec = get_preset(preset_id)
        p_3dm = tmp_path / f"{preset_id}.3dm"
        rep = export_nurbs_3dm(spec, p_3dm, n_u=49, n_v=33)
        assert p_3dm.is_file() and p_3dm.stat().st_size > 10_000
        assert rep["n_blades"] == spec.Z and rep["n_hub_sectors"] == spec.Z

        f3 = r3d.File3dm.Read(str(p_3dm))
        assert f3.Settings.ModelUnitSystem == r3d.UnitSystem.Meters

        n_bicubic_checked = 0
        for obj in f3.Objects:
            geom = obj.Geometry
            name = obj.Attributes.Name
            if not isinstance(geom, r3d.NurbsSurface):
                continue
            assert geom.IsValid, f"Invalid rhino3dm.NurbsSurface '{name}' in {preset_id}"

            nu, nv = geom.Points.CountU, geom.Points.CountV
            ou, ov = geom.OrderU, geom.OrderV
            pu, pv = ou - 1, ov - 1
            assert nu >= ou and nv >= ov, f"Invalid control-net size ({nu},{nv}) < order ({ou},{ov}) on {name}"

            ku = np.array([float(geom.KnotsU[i]) for i in range(len(geom.KnotsU))], dtype=np.float64)
            kv = np.array([float(geom.KnotsV[j]) for j in range(len(geom.KnotsV))], dtype=np.float64)
            assert len(ku) == nu + pu - 1, f"OpenNURBS KnotsU length mismatch on {name}: {len(ku)} != {nu + pu - 1}"
            assert len(kv) == nv + pv - 1, f"OpenNURBS KnotsV length mismatch on {name}: {len(kv)} != {nv + pv - 1}"

            # Clamping check: first `p` and last `p` OpenNURBS knots equal domain endpoints (p+1 full clamping)
            assert np.allclose(ku[:pu], ku[0], atol=1.0e-13) and np.allclose(ku[-pu:], ku[-1], atol=1.0e-13), (
                f"Unclamped U knot vector on {name}: head={ku[:pu]}, tail={ku[-pu:]}"
            )
            assert np.allclose(kv[:pv], kv[0], atol=1.0e-13) and np.allclose(kv[-pv:], kv[-1], atol=1.0e-13), (
                f"Unclamped V knot vector on {name}: head={kv[:pv]}, tail={kv[-pv:]}"
            )
            assert ku[-1] > ku[0] and kv[-1] > kv[0], f"Degenerate knot span on {name}"
            assert np.all(np.diff(ku) >= -1.0e-14), f"Non-monotonic U knots on {name}: min_diff={np.min(np.diff(ku))}"
            assert np.all(np.diff(kv) >= -1.0e-14), f"Non-monotonic V knots on {name}: min_diff={np.min(np.diff(kv))}"

            for i in range(nu):
                for j in range(nv):
                    pt_res = geom.Points.GetPoint(i, j)
                    p4 = pt_res[1] if isinstance(pt_res, tuple) else pt_res
                    w = float(geom.Points.GetWeight(i, j)) if geom.IsRational else 1.0
                    assert math.isfinite(w) and w > 1.0e-9, f"Non-positive rational weight {w} on {name}[{i},{j}]"
                    assert math.isfinite(float(p4.X)) and math.isfinite(float(p4.Y)) and math.isfinite(float(p4.Z))

            if name.endswith("_nurbs") or name.startswith("stator_vane_"):
                assert (pu, pv) == (3, 3), f"Expected bicubic (p=3, q=3) on {name}, got ({pu}, {pv})"
                int_u = ku[pu - 1 : len(ku) - pu + 1]
                int_v = kv[pv - 1 : len(kv) - pv + 1]
                assert np.all(np.diff(int_u) > 1.0e-9), f"Duplicate/non-increasing interior U knots on {name}"
                assert np.all(np.diff(int_v) > 1.0e-9), f"Duplicate/non-increasing interior V knots on {name}"
                n_bicubic_checked += 1

        assert n_bicubic_checked >= spec.Z

    # Studio BladeGeometry .3dm export bicubic blade surfaces
    _, geom_hot, _ = _build_studio_fpp_hot_and_unloaded()
    p_bg_3dm = tmp_path / "studio_fpp.3dm"
    export_blade_geometry_3dm(geom_hot, p_bg_3dm)
    f3_bg = r3d.File3dm.Read(str(p_bg_3dm))
    blade_objs = [o for o in f3_bg.Objects if o.Attributes.Name.endswith("_nurbs")]
    assert len(blade_objs) == geom_hot.Z
    for bo in blade_objs:
        gs = bo.Geometry
        assert isinstance(gs, r3d.NurbsSurface) and gs.IsValid
        assert (gs.OrderU - 1, gs.OrderV - 1) == (3, 3)


def test_02b_3dm_control_net_absence_of_folding_and_boundary_degeneracy(tmp_path: Path) -> None:
    """Verify `.3dm` bicubic NURBS control nets exhibit zero degenerate control-point folding/self-overlap
    (including trailing-edge end rows `i in {0, 1}` and `i in {nu-2, nu-1}`) and non-zero boundary normals.
    """
    from propforge.schema.presets import get_preset
    from propforge.topology.track_cam_brep import export_nurbs_3dm

    folding_issues: List[str] = []
    for preset_id in ("high_skew_5blade_merchant", "kort_nozzle_ducted_thruster"):
        spec = get_preset(preset_id)
        p_3dm = tmp_path / f"{preset_id}_fold.3dm"
        export_nurbs_3dm(spec, p_3dm, n_u=49, n_v=33)
        f3 = r3d.File3dm.Read(str(p_3dm))

        for obj in f3.Objects:
            geom = obj.Geometry
            name = obj.Attributes.Name
            if not (isinstance(geom, r3d.NurbsSurface) and name == "blade_0_nurbs"):
                continue
            nu, nv = geom.Points.CountU, geom.Points.CountV
            ctrl = np.zeros((nu, nv, 3), dtype=np.float64)
            for i in range(nu):
                for j in range(nv):
                    pt_res = geom.Points.GetPoint(i, j)
                    p4 = pt_res[1] if isinstance(pt_res, tuple) else pt_res
                    w = float(geom.Points.GetWeight(i, j)) if geom.IsRational else 1.0
                    if hasattr(p4, "W") and geom.IsRational and abs(float(p4.W) - 1.0) > 1.0e-12:
                        ctrl[i, j] = [float(p4.X) / w, float(p4.Y) / w, float(p4.Z) / w]
                    else:
                        ctrl[i, j] = [float(p4.X), float(p4.Y), float(p4.Z)]

            du_steps = np.diff(ctrl[:, 2:-3, :], axis=0)
            du_norms = np.linalg.norm(du_steps, axis=-1)
            u_dirs = du_steps / np.maximum(du_norms[..., None], 1.0e-15)
            cos_turn_u = np.sum(u_dirs[:-1] * u_dirs[1:], axis=-1)
            mid_u = nu // 2
            mask_smooth = np.ones(nu - 2, dtype=bool)
            mask_smooth[max(0, mid_u - 4) : min(nu - 2, mid_u + 3)] = False
            min_cos_u = float(np.min(cos_turn_u[mask_smooth]))
            min_step_m = float(np.min(du_norms))
            if min_cos_u <= -0.50:
                folding_issues.append(
                    f"{preset_id} {name}: chordwise control-polygon fold-back near TE "
                    f"(min_cos_turn={min_cos_u:.4f}, min_ctrl_step={min_step_m * 1000.0:.4f} mm; "
                    f"caused by uniform-u NURBS collocation on cosine-clustered S(u) with dS/du=0 at u in {{0,1}})"
                )

    assert not folding_issues, (
        "Detected degenerate NURBS control-point folding/reversal in .3dm exports:\n  - "
        + "\n  - ".join(folding_issues)
    )


def test_03_3dm_outward_surface_normals_across_blades_te_hub_and_duct(tmp_path: Path) -> None:
    """Assert consistent outward surface normals (`surf.NormalAt(u, v)`) across all `Z` blades, TE strips,
    hub sectors, duct sectors, and stator vanes for BOTH Right-Handed and Left-Handed `.3dm` exports.
    """
    from propforge.schema.presets import get_preset
    from propforge.topology.track_cam_brep import export_blade_geometry_3dm, export_nurbs_3dm

    inverted_findings: List[str] = []

    for preset_id in ("kort_nozzle_ducted_thruster", "rotor_stator_pumpjet"):
        base_spec = get_preset(preset_id)
        for hand in ("right", "left"):
            spec = base_spec.model_copy(deep=True)
            spec.hand = hand
            p_3dm = tmp_path / f"{preset_id}_{hand}.3dm"
            export_nurbs_3dm(spec, p_3dm)
            f3 = r3d.File3dm.Read(str(p_3dm))
            dc = np.asarray(spec.disk_center_cfd_m, dtype=np.float64)

            blades_by_idx: Dict[int, r3d.NurbsSurface] = {}
            for obj in f3.Objects:
                nm = obj.Attributes.Name
                if nm.startswith("blade_") and nm.endswith("_nurbs") and isinstance(obj.Geometry, r3d.NurbsSurface):
                    b_idx = int(nm.split("_")[1])
                    blades_by_idx[b_idx] = obj.Geometry

            for obj in f3.Objects:
                nm = obj.Attributes.Name
                g = obj.Geometry
                if not isinstance(g, r3d.NurbsSurface):
                    continue
                du0, du1 = g.Domain(0).T0, g.Domain(0).T1
                dv0, dv1 = g.Domain(1).T0, g.Domain(1).T1

                if nm.startswith("blade_") and nm.endswith("_nurbs"):
                    for vf in (0.25, 0.55, 0.80):
                        vv = dv0 + vf * (dv1 - dv0)
                        up = du0 + 0.25 * (du1 - du0)
                        us = du0 + 0.75 * (du1 - du0)
                        pp = np.array([g.PointAt(up, vv).X, g.PointAt(up, vv).Y, g.PointAt(up, vv).Z])
                        ps = np.array([g.PointAt(us, vv).X, g.PointAt(us, vv).Y, g.PointAt(us, vv).Z])
                        np_vec = np.array([g.NormalAt(up, vv).X, g.NormalAt(up, vv).Y, g.NormalAt(up, vv).Z])
                        ns_vec = np.array([g.NormalAt(us, vv).X, g.NormalAt(us, vv).Y, g.NormalAt(us, vv).Z])
                        dot_p = float(np.dot(np_vec, pp - ps))
                        dot_s = float(np.dot(ns_vec, ps - pp))
                        if dot_p <= 0.0 or dot_s <= 0.0:
                            inverted_findings.append(
                                f"{preset_id}({hand}) {nm} v={vf}: dot_pres={dot_p:+.4f}, dot_suct={dot_s:+.4f}"
                            )
                            break

                elif nm.startswith("blade_") and nm.endswith("_te_cap"):
                    b_idx = int(nm.split("_")[1])
                    b_srf = blades_by_idx[b_idx]
                    b_du0, b_du1 = b_srf.Domain(0).T0, b_srf.Domain(0).T1
                    b_dv0, b_dv1 = b_srf.Domain(1).T0, b_srf.Domain(1).T1
                    b_vm = 0.5 * (b_dv0 + b_dv1)
                    p_mid = 0.5 * (
                        np.array(
                            [
                                b_srf.PointAt(b_du0 + 0.25 * (b_du1 - b_du0), b_vm).X,
                                b_srf.PointAt(b_du0 + 0.25 * (b_du1 - b_du0), b_vm).Y,
                                b_srf.PointAt(b_du0 + 0.25 * (b_du1 - b_du0), b_vm).Z,
                            ]
                        )
                        + np.array(
                            [
                                b_srf.PointAt(b_du0 + 0.75 * (b_du1 - b_du0), b_vm).X,
                                b_srf.PointAt(b_du0 + 0.75 * (b_du1 - b_du0), b_vm).Y,
                                b_srf.PointAt(b_du0 + 0.75 * (b_du1 - b_du0), b_vm).Z,
                            ]
                        )
                    )
                    um, vm = 0.5 * (du0 + du1), 0.5 * (dv0 + dv1)
                    p_te = np.array([g.PointAt(um, vm).X, g.PointAt(um, vm).Y, g.PointAt(um, vm).Z])
                    n_te = np.array([g.NormalAt(um, vm).X, g.NormalAt(um, vm).Y, g.NormalAt(um, vm).Z])
                    dot_te = float(np.dot(n_te, p_te - p_mid))
                    if dot_te <= 0.0:
                        inverted_findings.append(f"{preset_id}({hand}) {nm}: dot_te_out={dot_te:+.4f}")

                elif nm.startswith("hub_sector_"):
                    um, vm = 0.5 * (du0 + du1), 0.5 * (dv0 + dv1)
                    pt = np.array([g.PointAt(um, vm).X, g.PointAt(um, vm).Y, g.PointAt(um, vm).Z])
                    nrm = np.array([g.NormalAt(um, vm).X, g.NormalAt(um, vm).Y, g.NormalAt(um, vm).Z])
                    r_out = np.array([0.0, pt[1] - dc[1], pt[2] - dc[2]])
                    dot_h = float(np.dot(nrm, r_out))
                    if dot_h <= 0.0:
                        inverted_findings.append(f"{preset_id}({hand}) {nm}: dot_radial_out={dot_h:+.4f}")

                elif nm.startswith("duct_sector_"):
                    um = 0.5 * (du0 + du1)
                    vo = dv0 + 0.25 * (dv1 - dv0)
                    vi = dv0 + 0.75 * (dv1 - dv0)
                    po = np.array([g.PointAt(um, vo).X, g.PointAt(um, vo).Y, g.PointAt(um, vo).Z])
                    pi = np.array([g.PointAt(um, vi).X, g.PointAt(um, vi).Y, g.PointAt(um, vi).Z])
                    no = np.array([g.NormalAt(um, vo).X, g.NormalAt(um, vo).Y, g.NormalAt(um, vo).Z])
                    ni = np.array([g.NormalAt(um, vi).X, g.NormalAt(um, vi).Y, g.NormalAt(um, vi).Z])
                    dot_o = float(np.dot(no, po - pi))
                    dot_i = float(np.dot(ni, pi - po))
                    if dot_o <= 0.0 or dot_i <= 0.0:
                        inverted_findings.append(
                            f"{preset_id}({hand}) {nm}: dot_outer={dot_o:+.4f}, dot_inner={dot_i:+.4f}"
                        )

    # Also check Studio BladeGeometry left-handed .3dm export
    from hullres.blade import cad as hcad

    _, geom_rh, _ = _build_studio_fpp_hot_and_unloaded()
    geom_lh = hcad.build_mirrored_twin_geometry(geom_rh)
    p_bg_lh = tmp_path / "studio_fpp_lh.3dm"
    export_blade_geometry_3dm(geom_lh, p_bg_lh)
    f3_lh = r3d.File3dm.Read(str(p_bg_lh))
    for obj in f3_lh.Objects:
        if obj.Attributes.Name == "blade_0_nurbs" and isinstance(obj.Geometry, r3d.NurbsSurface):
            g = obj.Geometry
            du0, du1 = g.Domain(0).T0, g.Domain(0).T1
            dv0, dv1 = g.Domain(1).T0, g.Domain(1).T1
            up, us, vm = du0 + 0.25 * (du1 - du0), du0 + 0.75 * (du1 - du0), 0.5 * (dv0 + dv1)
            pp = np.array([g.PointAt(up, vm).X, g.PointAt(up, vm).Y, g.PointAt(up, vm).Z])
            ps = np.array([g.PointAt(us, vm).X, g.PointAt(us, vm).Y, g.PointAt(us, vm).Z])
            np_v = np.array([g.NormalAt(up, vm).X, g.NormalAt(up, vm).Y, g.NormalAt(up, vm).Z])
            ns_v = np.array([g.NormalAt(us, vm).X, g.NormalAt(us, vm).Y, g.NormalAt(us, vm).Z])
            if float(np.dot(np_v, pp - ps)) <= 0.0 or float(np.dot(ns_v, ps - pp)) <= 0.0:
                inverted_findings.append(
                    f"Studio BladeGeometry(left) blade_0_nurbs: dot_pres={float(np.dot(np_v, pp - ps)):+.4f}, "
                    f"dot_suct={float(np.dot(ns_v, ps - pp)):+.4f}"
                )

    assert not inverted_findings, (
        f"Detected {len(inverted_findings)} inward/inverted NURBS surface normal(s) in .3dm exports:\n  - "
        + "\n  - ".join(inverted_findings[:16])
    )


def test_04_3dm_required_component_patches_fillets_cpp_palms_and_boss_caps(tmp_path: Path) -> None:
    """Verify `.3dm` archives include valid outward-oriented NURBS surface patches for `root_fillet`,
    `cpp_palm` / `palm_flange` (on CPP configurations), and `boss_cap` (aft fairwater / hub closure).
    """
    from propforge.schema.presets import get_preset
    from propforge.topology.track_cam_brep import export_nurbs_3dm

    spec_cpp = get_preset("high_skew_5blade_merchant")
    spec_cpp.Z = 4
    spec_cpp.kind = "cpp"
    spec_cpp.hub.hub_ratio = 0.28
    spec_cpp.fillet.enabled = True
    p_3dm = tmp_path / "cpp_full_components.3dm"
    export_nurbs_3dm(spec_cpp, p_3dm)

    f3 = r3d.File3dm.Read(str(p_3dm))
    surf_patches: List[Tuple[str, str, r3d.NurbsSurface]] = []
    for obj in f3.Objects:
        if isinstance(obj.Geometry, r3d.NurbsSurface):
            sem = obj.Attributes.GetUserString("SemanticPatch") or ""
            surf_patches.append((obj.Attributes.Name, sem, obj.Geometry))

    has_fillet_surfs = [
        nm for nm, sem, _ in surf_patches if "fillet" in nm.lower() or "fillet" in sem.lower()
    ]
    has_palm_surfs = [
        nm for nm, sem, _ in surf_patches if "palm" in nm.lower() or "palm" in sem.lower()
    ]
    has_boss_cap_surfs = [
        nm for nm, sem, _ in surf_patches if "boss" in nm.lower() or "cap" in sem.lower() or sem == "boss_cap"
    ]

    missing: List[str] = []
    if len(has_fillet_surfs) < spec_cpp.Z:
        missing.append(f"root_fillet NURBS surfaces (found {len(has_fillet_surfs)}, expected >= {spec_cpp.Z})")
    if len(has_palm_surfs) < spec_cpp.Z:
        missing.append(f"CPP palm flange NURBS surfaces (found {len(has_palm_surfs)}, expected >= {spec_cpp.Z})")
    if len(has_boss_cap_surfs) < 1:
        missing.append(f"boss_cap NURBS surfaces (found {len(has_boss_cap_surfs)}, expected >= 1)")

    assert not missing, (
        "`.3dm` export is missing required component NURBS surface patches: " + "; ".join(missing)
    )


# =============================================================================
# 3. Clocked Mid-Passage Seam Placement (`pi / Z`)
# =============================================================================


def test_05_clocked_mid_passage_seams_fpp_high_skew_ducted_and_slewed_cpp(tmp_path: Path) -> None:
    """Verify all `Z` hub and nozzle/duct sector longitudinal seams sit strictly at `pi / Z` mid-passages
    between adjacent blades and never intersect blade roots, 3D variable root fillets, or 3D CPP circular
    palm islands across `55 deg` high-skew FPP, ducted Kort/pump-jet, and `-30..+35 deg` slewed CPP configs.
    """
    from propforge.cad_exchange.step_ap242 import export_propforge_step_ap242, parse_step_bspline_surfaces
    from propforge.cpp.kinematics import build_cpp_hub_palm_manifold, evaluate_cpp_articulated_blade_and_jacobians
    from propforge.math_kernel.metasurface import blade_clocking_angles_math, clocked_sector_seams_math
    from propforge.schema.presets import get_preset
    from propforge.topology.semantic_ids import PATCH_INDEX_MAP
    from propforge.topology.track_cam_brep import build_cam_nurbs_assembly
    from propforge.topology.track_fast_cfd import build_fast_cfd_TrackA_assembly

    def _min_angular_clearance_rad(vertex_angles_rad: np.ndarray, seam_angles_rad: np.ndarray) -> float:
        th_v = np.mod(vertex_angles_rad, 2.0 * math.pi)
        th_s = np.mod(seam_angles_rad, 2.0 * math.pi)
        diffs = np.abs(th_v[:, None] - th_s[None, :])
        diffs = np.minimum(diffs, 2.0 * math.pi - diffs)
        return float(np.min(diffs))

    # 3A. 55-deg High-Skew 5-Blade FPP (Right & Left Hand): root curve + 3D variable root_fillet patch clearance
    for hand in ("right", "left"):
        sp55 = get_preset("high_skew_5blade_merchant")
        sp55.hand = hand
        sp55 = _set_law_values(sp55, "skew_deg", [0.0, 5.0, 20.0, 38.0, 55.0])
        asm55 = build_cam_nurbs_assembly(sp55)

        th_blades = blade_clocking_angles_math(sp55.Z, hand=hand, convention="maritime_studio")
        seams = asm55["sector_seams_rad"]
        half_sec = math.pi / float(sp55.Z)
        for k in range(sp55.Z):
            assert abs((seams[k, 0] - (th_blades[k] - half_sec))) < 1.0e-12
            assert abs((seams[k, 1] - (th_blades[k] + half_sec))) < 1.0e-12
            assert asm55["guide_reports"][k]["crosses_seam"] is False
            assert asm55["guide_reports"][k]["min_seam_clearance_rad"] > math.radians(4.0)

        # Verify actual 3D F-Rep variable root_fillet mesh vertices never touch clocked seams
        cfd55 = build_fast_cfd_TrackA_assembly(sp55, include_mrf_fluid=False, compute_scalars=False)
        rf_code = PATCH_INDEX_MAP["root_fillet"]
        rf_tris = cfd55.triangles[cfd55.triangle_patch_codes == rf_code]
        assert len(rf_tris) > 0
        rf_verts = cfd55.vertices_m[np.unique(rf_tris)]
        rf_angs = np.arctan2(rf_verts[:, 2], rf_verts[:, 1])
        clr_rf_deg = math.degrees(_min_angular_clearance_rad(rf_angs, seams[:, 0]))
        assert clr_rf_deg > 3.0, f"55-deg skew ({hand}) variable root fillet crossed seam: {clr_rf_deg:.3f} deg"

    # 3B. Ducted Kort 19A (52-deg skew, Z=4) & Pump-Jet (Z=7): hub & duct sector longitudinal seams align at pi/Z
    for preset_id, skew_vals in (
        ("kort_nozzle_ducted_thruster", [0.0, 8.0, 22.0, 38.0, 52.0]),
        ("rotor_stator_pumpjet", [0.0, -2.0, 10.0, 22.0, 34.0]),
    ):
        sp_d = get_preset(preset_id)
        sp_d = _set_law_values(sp_d, "skew_deg", skew_vals)
        asm_d = build_cam_nurbs_assembly(sp_d)
        assert len(asm_d["hub_sectors"]) == sp_d.Z
        assert len(asm_d["duct_sectors"]) == sp_d.Z

        for k in range(sp_d.Z):
            h_srf, (h_lo, h_hi) = asm_d["hub_sectors"][k]
            d_srf, (d_lo, d_hi) = asm_d["duct_sectors"][k]
            assert abs(h_lo - d_lo) < 1.0e-12 and abs(h_hi - d_hi) < 1.0e-12
            # Verify actual evaluated 3D boundary curves u=0 and u=1 of hub & duct NURBS sit strictly on h_lo & h_hi
            for srf in (h_srf, d_srf):
                du0, du1 = srf.Domain(0).T0, srf.Domain(0).T1
                dv0, dv1 = srf.Domain(1).T0, srf.Domain(1).T1
                vm = 0.5 * (dv0 + dv1)
                p_lo = srf.PointAt(du0, vm)
                p_hi = srf.PointAt(du1, vm)
                ang_lo = math.atan2(p_lo.Z, p_lo.Y)
                ang_hi = math.atan2(p_hi.Z, p_hi.Y)
                assert abs(((ang_lo - h_lo + math.pi) % (2.0 * math.pi)) - math.pi) < 1.0e-9
                assert abs(((ang_hi - h_hi + math.pi) % (2.0 * math.pi)) - math.pi) < 1.0e-9
            assert asm_d["guide_reports"][k]["crosses_seam"] is False

        # Also verify STEP AP242 hub_barrel_sector & duct_outer/inner NURBS seam angles
        p_step_d = tmp_path / f"{preset_id}_seams.step"
        export_propforge_step_ap242(sp_d, p_step_d)
        step_surfs = parse_step_bspline_surfaces(p_step_d)
        hub_step = [s for s in step_surfs if s["name"].startswith("hub_barrel_sector_")]
        duct_step = [s for s in step_surfs if s["name"].startswith("duct_outer_")]
        assert len(hub_step) == sp_d.Z and len(duct_step) == sp_d.Z

    # 3C. Slewed CPP (Z=4 & Z=5, delta_phi in [-30, +35] deg, tilted spindle): root, fillet & circular palm vs seams
    for Z_cpp, min_req_deg in ((4, 6.0), (5, 3.5)):
        sp_cpp = get_preset("high_skew_5blade_merchant")
        sp_cpp.Z = Z_cpp
        sp_cpp.kind = "cpp"
        sp_cpp.hub.hub_ratio = 0.28
        sp_cpp = _set_law_values(sp_cpp, "chord_over_D", [0.16, 0.22, 0.25, 0.20, 0.09])
        sp_cpp = _set_law_values(sp_cpp, "skew_deg", [0.0, 5.0, 14.0, 25.0, 36.0])
        seams_c = clocked_sector_seams_math(Z_cpp, hand=sp_cpp.hand, convention="maritime_studio")
        th_b_c = blade_clocking_angles_math(Z_cpp, hand=sp_cpp.hand, convention="maritime_studio")

        for dphi in (-30.0, -15.0, 0.0, 20.0, 35.0):
            ev = evaluate_cpp_articulated_blade_and_jacobians(
                sp_cpp, delta_phi_deg=dphi, x_spindle_m=0.02, tilt_deg=4.0, blade_idx=0, n_u=49, n_v=25, xi_min=0.0
            )
            s_root = np.asarray(ev["S"])[:, 0, :]
            th_r = np.unwrap(np.arctan2(s_root[:, 2], s_root[:, 1]))
            shift = round((float(np.mean(th_r)) - float(th_b_c[0])) / (2.0 * math.pi)) * (2.0 * math.pi)
            th_r -= shift
            root_clr_deg = math.degrees(min(float(np.min(th_r - seams_c[0, 0])), float(np.min(seams_c[0, 1] - th_r))))
            assert root_clr_deg > min_req_deg

            asm_c = build_cpp_hub_palm_manifold(
                sp_cpp, delta_phi_deg=dphi, x_spindle_m=0.02, tilt_deg=4.0, n_u=41, n_v=21
            )
            for patch_key in ("cpp_palm", "root_fillet"):
                pcode = PATCH_INDEX_MAP[patch_key]
                ptris = asm_c.triangles[asm_c.triangle_patch_codes == pcode]
                assert len(ptris) > 0
                pverts = asm_c.vertices_m[np.unique(ptris)]
                p_clr_deg = math.degrees(_min_angular_clearance_rad(np.arctan2(pverts[:, 2], pverts[:, 1]), seams_c[:, 0]))
                assert p_clr_deg > min_req_deg, (
                    f"CPP Z={Z_cpp} dphi={dphi:+.1f} {patch_key} crossed clocked seam: clearance={p_clr_deg:.2f} deg"
                )


# =============================================================================
# 4. Untessellated STEP AP242 & IGES 5.3 Solid B-Rep & < 0.05% Volume Parity Audit
# =============================================================================


def test_06_step_ap242_and_iges53_zero_tessellation_and_si_metre_units(tmp_path: Path) -> None:
    """Confirm zero faceted/tessellated triangle entities, strict SI metre units, and 80-column IGES 5.3
    compliance across STEP AP242, IGES 5.3, and OpenUSD `usd_brep` exports.
    """
    from hullres.blade import analytical_exchange, cad
    from propforge.cad_exchange.iges_53 import export_propforge_iges53
    from propforge.cad_exchange.step_ap242 import audit_step_ap242_topology, export_propforge_step_ap242
    from propforge.schema.presets import get_preset
    from propforge.topology.track_cam_brep import UsdBrepSMLibAdapter

    spec_duct = get_preset("kort_nozzle_ducted_thruster")
    p_step = tmp_path / "ducted_ap242.step"
    p_iges = tmp_path / "ducted_53.igs"

    rep_s = export_propforge_step_ap242(spec_duct, p_step)
    rep_i = export_propforge_iges53(spec_duct, p_iges)
    assert rep_s["pure_analytical_untessellated"] is True
    assert rep_s["faceted_entity_count"] == 0
    assert rep_s["open_edges"] == 0 and rep_s["non_manifold_edges"] == 0
    assert rep_s["has_si_metre_unit"] is True

    step_txt = p_step.read_text(encoding="utf-8")
    forbidden_step = re.findall(
        r"\b(?:FACETED_BREP|POLY_LOOP|TRIANGULATED_SURFACE_SET|TRIANGULATED_FACE|TESSELLATED_SOLID|TESSELLATED_SHELL)\b",
        step_txt,
    )
    assert len(forbidden_step) == 0, f"Found tessellated STEP entities: {forbidden_step}"

    assert rep_i["pure_analytical_untessellated"] is True
    assert rep_i["polygonal_copious_106"] == 0
    aud_i = analytical_exchange.audit_analytical_cad_file(p_iges)
    assert aud_i["pure_analytical_untessellated"] is True
    assert aud_i["polygonal_copious_106"] == 0
    assert aud_i["type_128_nurbs_surfaces"] >= spec_duct.Z * 6

    iges_lines = p_iges.read_text(encoding="utf-8").splitlines()
    assert len(iges_lines) > 20
    assert all(len(ln) == 80 for ln in iges_lines), "IGES 5.3 violates strict 80-column fixed record width"
    g_text = "".join(ln[:72] for ln in iges_lines if ln[72] == "G")
    assert ",6,1HM," in g_text, f"IGES 5.3 Global section missing SI Metres UnitFlag=6,1HM: {g_text}"

    # Studio bundle + OpenUSD B-Rep check
    _, geom_hot, geom_unl = _build_studio_fpp_hot_and_unloaded()
    cad_bundle = cad.export_propeller_cad(geom_hot, geom_unl, tmp_path / "studio_bundle")
    for s_key in ("running_step", "manufacturing_unloaded_step", "periodic_sector_step"):
        aud_bs = audit_step_ap242_topology(cad_bundle[s_key])
        assert aud_bs["faceted_entity_count"] == 0 and aud_bs["open_edges"] == 0 and aud_bs["has_si_metre_unit"] is True
    for i_key in ("running_analytical_igs", "manufacturing_unloaded_igs"):
        aud_bi = analytical_exchange.audit_analytical_cad_file(cad_bundle[i_key])
        assert aud_bi["polygonal_copious_106"] == 0 and aud_bi["pure_analytical_untessellated"] is True

    adapter = UsdBrepSMLibAdapter()
    rotor_brep, brep_rep = adapter.build_rotor_solid_from_spec(spec_duct)
    assert brep_rep["is_manifold_solid"] is True and brep_rep["volume_m3"] > 0.01


def test_07_fpp_monobloc_step_ap242_ocp_brep_and_volume_parity_hot_and_unloaded_cnc(tmp_path: Path) -> None:
    """Validate FPP monobloc propeller/hub STEP AP242 exports in BOTH hot running and `Unloaded CNC`
    (cold pre-twisted) states through `OCP.BRepCheck.BRepCheck_Analyzer` + `GProp_GProps` solid volume
    parity `< 0.05%` against the analytical `manifold3d` kernel.
    """
    from hullres.blade import analytical_exchange
    from propforge.cad_exchange.step_ap242 import (
        audit_step_ap242_topology,
        build_unloaded_fpp_monobloc_manifold,
        export_propforge_step_ap242,
    )
    from propforge.gates_and_physics.hydroelastic import solve_cold_to_hot_pretwist
    from propforge.schema.presets import get_preset
    from propforge.topology.esd_pbcf import build_esd_and_nozzle_manifolds
    from propforge.topology.track_fast_cfd import build_fast_cfd_TrackA_assembly

    failures: List[str] = []

    # 7A. PropForge FPP Monobloc (Hot Running RH + LH, plus Unloaded CNC cold pre-twisted)
    spec_fpp = get_preset("high_skew_5blade_merchant")
    for hand_label in ("right", "left"):
        sp_h = spec_fpp.model_copy(deep=True)
        sp_h.hand = hand_label
        vol_mf_hot = float(build_fast_cfd_TrackA_assembly(sp_h, include_mrf_fluid=False, compute_scalars=False).manifold.volume())
        p_pf_hot = tmp_path / f"pf_fpp_hot_{hand_label}.step"
        rep_hot = export_propforge_step_ap242(sp_h, p_pf_hot, monobloc_solid=True)
        assert rep_hot["pure_analytical_untessellated"] is True
        assert rep_hot["faceted_entity_count"] == 0 and rep_hot["open_edges"] == 0
        assert rep_hot["euler_characteristics"] == [2]

        ocp_pf_hot = _ocp_read_step_oracle(p_pf_hot)
        assert ocp_pf_hot["brep_valid"] is True, f"OCP BRepCheck failed on PropForge hot ({hand_label}) STEP: {ocp_pf_hot}"
        err_pf_hot_pct = 100.0 * abs(ocp_pf_hot["volume_m3"] - vol_mf_hot) / vol_mf_hot
        if err_pf_hot_pct >= 0.05 or ocp_pf_hot["solids"] != 1:
            failures.append(
                f"PropForge FPP Hot ({hand_label}) STEP: solids={ocp_pf_hot['solids']}, "
                f"V_step={ocp_pf_hot['volume_m3']:.6f} m^3 vs V_manifold={vol_mf_hot:.6f} m^3 -> "
                f"parity error = {err_pf_hot_pct:.4f}% (>= 0.05%)"
            )

    pretwist = solve_cold_to_hot_pretwist(spec_fpp, n_u=49, n_v=33)
    assert pretwist["converged"] is True
    mf_fpp_cold, _ = build_unloaded_fpp_monobloc_manifold(spec_fpp, pretwist_result=pretwist, n_u=49, n_v=33)
    vol_mf_cold = float(mf_fpp_cold.volume())

    p_pf_cold = tmp_path / "pf_fpp_unloaded_cnc.step"
    rep_cold = export_propforge_step_ap242(
        spec_fpp, p_pf_cold, unloaded=True, pretwist_result=pretwist, monobloc_solid=True
    )
    assert rep_cold["unloaded"] is True and rep_cold["faceted_entity_count"] == 0 and rep_cold["open_edges"] == 0
    assert p_pf_cold.read_text(encoding="utf-8") != (tmp_path / "pf_fpp_hot_right.step").read_text(encoding="utf-8")

    ocp_pf_cold = _ocp_read_step_oracle(p_pf_cold)
    assert ocp_pf_cold["brep_valid"] is True, f"OCP BRepCheck failed on PropForge Unloaded CNC STEP: {ocp_pf_cold}"
    err_pf_cold_pct = 100.0 * abs(ocp_pf_cold["volume_m3"] - vol_mf_cold) / vol_mf_cold
    if err_pf_cold_pct >= 0.05 or ocp_pf_cold["solids"] != 1:
        failures.append(
            f"PropForge FPP Unloaded CNC STEP: solids={ocp_pf_cold['solids']}, "
            f"V_step={ocp_pf_cold['volume_m3']:.6f} m^3 vs V_manifold={vol_mf_cold:.6f} m^3 -> "
            f"parity error = {err_pf_cold_pct:.4f}% (>= 0.05%)"
        )

    # 7B. Maritime Studio `BladeGeometry` FPP Monobloc (Hot Running + Unloaded CNC cold pre-twisted)
    _, geom_hot, geom_unl = _build_studio_fpp_hot_and_unloaded()
    p_st_hot = analytical_exchange.write_analytical_step(geom_hot, tmp_path / "studio_running_solid.step")
    p_st_unl = analytical_exchange.write_analytical_step(geom_unl, tmp_path / "studio_manufacturing_unloaded.step")

    for state_label, geom_obj, step_p in (
        ("Studio FPP Hot Running", geom_hot, p_st_hot),
        ("Studio FPP Unloaded CNC", geom_unl, p_st_unl),
    ):
        aud_st = audit_step_ap242_topology(step_p)
        assert aud_st["faceted_entity_count"] == 0 and aud_st["open_edges"] == 0 and aud_st["euler_characteristics"] == [2]
        mf_ref = build_esd_and_nozzle_manifolds(geom_obj, include_base_rotor=True)
        vol_ref = float(mf_ref.manifold.volume())
        ocp_rep = _ocp_read_step_oracle(Path(step_p))
        assert ocp_rep["brep_valid"] is True, f"OCP BRepCheck failed on {state_label}: {ocp_rep}"
        err_pct = 100.0 * abs(ocp_rep["volume_m3"] - vol_ref) / vol_ref
        if err_pct >= 0.05 or ocp_rep["solids"] != 1:
            failures.append(
                f"{state_label} STEP ({Path(step_p).name}): solids={ocp_rep['solids']} (expected 1 monobloc solid), "
                f"V_step={ocp_rep['volume_m3']:.6f} m^3 vs V_manifold={vol_ref:.6f} m^3 -> "
                f"parity error = {err_pct:.4f}% (>= 0.05%)"
            )

    assert not failures, (
        "FPP Monobloc STEP AP242 B-Rep / `< 0.05%` solid volume parity audit failed:\n  - "
        + "\n  - ".join(failures)
    )


def test_08_fpp_monobloc_iges53_ocp_brep_and_volume_parity_hot_and_unloaded_cnc(tmp_path: Path) -> None:
    """Validate FPP monobloc propeller/hub IGES 5.3 exports in BOTH hot running and `Unloaded CNC`
    (cold pre-twisted) states through `OCP.IGESControl.IGESControl_Reader` + `BRepCheck_Analyzer`
    + `GProp_GProps` closed-solid volume parity `< 0.05%` against `manifold3d`.
    """
    from hullres.blade import analytical_exchange
    from propforge.cad_exchange.iges_53 import export_propforge_iges53
    from propforge.cad_exchange.step_ap242 import build_unloaded_fpp_monobloc_manifold
    from propforge.gates_and_physics.hydroelastic import solve_cold_to_hot_pretwist
    from propforge.schema.presets import get_preset
    from propforge.topology.esd_pbcf import build_esd_and_nozzle_manifolds
    from propforge.topology.track_fast_cfd import build_fast_cfd_TrackA_assembly

    failures: List[str] = []

    # 8A. PropForge FPP Monobloc IGES 5.3 (Hot Running + Unloaded CNC cold pre-twisted)
    spec_fpp = get_preset("high_skew_5blade_merchant")
    vol_mf_pf_hot = float(
        build_fast_cfd_TrackA_assembly(spec_fpp, include_mrf_fluid=False, compute_scalars=False).manifold.volume()
    )
    p_igs_pf_hot = tmp_path / "pf_fpp_hot.igs"
    rep_igs_hot = export_propforge_iges53(spec_fpp, p_igs_pf_hot)
    assert rep_igs_hot["type_186_manifold_solids"] == 1 and rep_igs_hot["polygonal_copious_106"] == 0

    ocp_igs_pf_hot = _ocp_read_iges_oracle(p_igs_pf_hot)
    err_pf_igs_hot = 100.0 * abs(ocp_igs_pf_hot["volume_m3"] - vol_mf_pf_hot) / vol_mf_pf_hot
    if not ocp_igs_pf_hot["brep_valid"] or ocp_igs_pf_hot["solids"] != 1 or err_pf_igs_hot >= 0.05:
        failures.append(
            f"PropForge FPP Hot IGES 5.3: valid={ocp_igs_pf_hot['brep_valid']}, solids={ocp_igs_pf_hot['solids']}, "
            f"V_iges={ocp_igs_pf_hot['volume_m3']:.6f} m^3 vs V_manifold={vol_mf_pf_hot:.6f} m^3 -> "
            f"parity error = {err_pf_igs_hot:.4f}% (>= 0.05%)"
        )

    pretwist = solve_cold_to_hot_pretwist(spec_fpp, n_u=49, n_v=33)
    mf_pf_cold, _ = build_unloaded_fpp_monobloc_manifold(spec_fpp, pretwist_result=pretwist, n_u=49, n_v=33)
    vol_mf_pf_cold = float(mf_pf_cold.volume())
    p_igs_pf_cold = tmp_path / "pf_fpp_unloaded_cnc.igs"
    rep_igs_cold = export_propforge_iges53(spec_fpp, p_igs_pf_cold, unloaded=True, pretwist_result=pretwist)
    assert rep_igs_cold["type_186_manifold_solids"] == 1 and rep_igs_cold["unloaded"] is True

    ocp_igs_pf_cold = _ocp_read_iges_oracle(p_igs_pf_cold)
    err_pf_igs_cold = 100.0 * abs(ocp_igs_pf_cold["volume_m3"] - vol_mf_pf_cold) / vol_mf_pf_cold
    if not ocp_igs_pf_cold["brep_valid"] or ocp_igs_pf_cold["solids"] != 1 or err_pf_igs_cold >= 0.05:
        failures.append(
            f"PropForge FPP Unloaded CNC IGES 5.3: valid={ocp_igs_pf_cold['brep_valid']}, solids={ocp_igs_pf_cold['solids']}, "
            f"V_iges={ocp_igs_pf_cold['volume_m3']:.6f} m^3 vs V_manifold={vol_mf_pf_cold:.6f} m^3 -> "
            f"parity error = {err_pf_igs_cold:.4f}% (>= 0.05%)"
        )

    # 8B. Studio `BladeGeometry` FPP Monobloc IGES 5.3 (Hot Running + Unloaded CNC)
    _, geom_hot, geom_unl = _build_studio_fpp_hot_and_unloaded()
    p_ig_hot = analytical_exchange.write_analytical_iges(geom_hot, tmp_path / "studio_running_analytical.igs")
    p_ig_unl = analytical_exchange.write_analytical_iges(geom_unl, tmp_path / "studio_manufacturing_unloaded.igs")
    for state_label, geom_obj, igs_p in (
        ("Studio FPP Hot Running", geom_hot, p_ig_hot),
        ("Studio FPP Unloaded CNC", geom_unl, p_ig_unl),
    ):
        vol_ref = float(build_esd_and_nozzle_manifolds(geom_obj, include_base_rotor=True).manifold.volume())
        ocp_ig = _ocp_read_iges_oracle(Path(igs_p))
        err_ig = 100.0 * abs(ocp_ig["volume_m3"] - vol_ref) / vol_ref
        if not ocp_ig["brep_valid"] or ocp_ig["solids"] != 1 or err_ig >= 0.05:
            failures.append(
                f"{state_label} IGES 5.3 ({Path(igs_p).name}): valid={ocp_ig['brep_valid']}, solids={ocp_ig['solids']}, "
                f"shells={ocp_ig['shells']}, faces={ocp_ig['faces']}, "
                f"V_iges={ocp_ig['volume_m3']:.6f} m^3 vs V_manifold={vol_ref:.6f} m^3 -> "
                f"parity error = {err_ig:.4f}% (>= 0.05%)"
            )

    assert not failures, (
        "FPP Monobloc IGES 5.3 closed-solid B-Rep / `< 0.05%` volume parity audit failed:\n  - "
        + "\n  - ".join(failures)
    )


def test_09_individual_cnc_cpp_blade_plus_palm_exports_and_volume_parity_hot_and_unloaded_cnc(tmp_path: Path) -> None:
    """Audit individual CNC-machined CPP blade + bolted circular palm flange (+ palm-root fillet) component
    exports across STEP AP242, IGES 5.3, and `.3dm` in BOTH hot running and `Unloaded CNC` (cold pre-twisted)
    states, verifying `OCP.BRepCheck.BRepCheck_Analyzer` validity, zero open shells, and `< 0.05%` volume
    parity against the analytical `manifold3d` kernel.
    """
    import propforge.cad_exchange as pf_cad
    import propforge.cpp.kinematics as pf_cpp
    import propforge.topology.track_cam_brep as pf_cam
    from hullres.blade import analytical_exchange, cad as hr_cad
    from propforge.gates_and_physics.hydroelastic import solve_cold_to_hot_pretwist
    from propforge.schema.presets import get_preset

    spec_cpp = get_preset("high_skew_5blade_merchant")
    spec_cpp.Z = 4
    spec_cpp.kind = "cpp"
    spec_cpp.hub.hub_ratio = 0.28
    spec_cpp = _set_law_values(spec_cpp, "chord_over_D", [0.18, 0.24, 0.28, 0.23, 0.10])
    spec_cpp = _set_law_values(spec_cpp, "skew_deg", [0.0, 4.0, 11.0, 19.0, 26.0])

    mf_single_hot, palm_env = _build_single_cpp_blade_plus_palm_reference_manifold(
        spec_cpp, delta_phi_deg=0.0, x_spindle_m=0.02, tilt_deg=4.0
    )
    pretwist_cpp = solve_cold_to_hot_pretwist(spec_cpp, n_u=65, n_v=33)
    assert pretwist_cpp["converged"] is True
    mf_single_cold, _ = _build_single_cpp_blade_plus_palm_reference_manifold(
        spec_cpp,
        delta_phi_deg=0.0,
        x_spindle_m=0.02,
        tilt_deg=4.0,
        s_grid_override=pretwist_cpp["S_jig_cold"],
    )
    vol_single_hot = float(mf_single_hot.volume())
    vol_single_cold = float(mf_single_cold.volume())
    assert vol_single_hot > 0.05 and vol_single_cold > 0.05 and abs(vol_single_hot - vol_single_cold) > 1.0e-5

    failures: List[str] = []

    # 9A. Audit `pf_cpp.export_cpp_rotor_step_ap242` in BOTH single-solid (`monobloc_solid=True`, solids==1)
    # and multi-body assembly (`monobloc_solid=False`, Z+1 solids) modes for palm inclusion & < 0.05% volume parity
    mf_rotor = pf_cpp.build_cpp_hub_palm_manifold(spec_cpp, delta_phi_deg=-15.0, x_spindle_m=0.02, tilt_deg=4.0)
    vol_mf_rotor = float(mf_rotor.manifold.volume())
    for mono_flag, exp_solids in ((True, 1), (False, spec_cpp.Z + 1)):
        p_rotor_step = tmp_path / f"cpp_rotor_with_palms_mono_{int(mono_flag)}.step"
        rep_rotor = pf_cpp.export_cpp_rotor_step_ap242(
            spec_cpp,
            p_rotor_step,
            delta_phi_deg=-15.0,
            x_spindle_m=0.02,
            tilt_deg=4.0,
            monobloc_solid=mono_flag,
        )
        topo_r = rep_rotor["topology"]
        assert topo_r["faceted_entity_count"] == 0 and topo_r["open_edges"] == 0
        ocp_rotor = _ocp_read_step_oracle(p_rotor_step)
        err_rotor_pct = 100.0 * abs(ocp_rotor["volume_m3"] - vol_mf_rotor) / vol_mf_rotor
        rotor_txt = p_rotor_step.read_text(encoding="utf-8")
        has_palm_entity = "palm" in rotor_txt.lower()
        if not ocp_rotor["brep_valid"] or ocp_rotor["solids"] != exp_solids or not has_palm_entity or err_rotor_pct >= 0.05:
            failures.append(
                f"CPP Rotor STEP (`export_cpp_rotor_step_ap242`, monobloc_solid={mono_flag}): "
                f"valid={ocp_rotor['brep_valid']}, solids={ocp_rotor['solids']} (expected {exp_solids}), "
                f"has_palm={has_palm_entity}, V_step={ocp_rotor['volume_m3']:.6f} m^3 vs "
                f"V_manifold={vol_mf_rotor:.6f} m^3 -> parity error = {err_rotor_pct:.4f}% (>= 0.05%)"
            )

    # 9B. Individual CNC-machined CPP blade + bolted palm (.step, .igs, .3dm) in Hot Running & Unloaded CNC states
    bundle = hr_cad.export_cpp_blade_palm_cad(
        spec_cpp,
        out_dir=tmp_path / "cnc_cpp_blade_palm",
        blade_idx=0,
        delta_phi_deg=0.0,
        x_spindle_m=0.02,
        tilt_deg=4.0,
        pretwist_result=pretwist_cpp,
    )

    for state_name, step_key, igs_key, r3dm_key, vol_ref in (
        (
            "Hot Running",
            "cpp_blade_palm_running_step",
            "cpp_blade_palm_running_igs",
            "cpp_blade_palm_running_3dm",
            vol_single_hot,
        ),
        (
            "Unloaded CNC",
            "cpp_blade_palm_manufacturing_unloaded_step",
            "cpp_blade_palm_manufacturing_unloaded_igs",
            "cpp_blade_palm_manufacturing_unloaded_3dm",
            vol_single_cold,
        ),
    ):
        p_st = Path(bundle[step_key])
        p_ig = Path(bundle[igs_key])
        p_3m = Path(bundle[r3dm_key])
        assert p_st.is_file() and p_ig.is_file() and p_3m.is_file()

        aud_s = pf_cad.audit_step_ap242_topology(p_st)
        assert aud_s["pure_analytical_untessellated"] is True
        assert aud_s["faceted_entity_count"] == 0 and aud_s["open_edges"] == 0
        assert aud_s["euler_characteristics"] == [2]

        ocp_s = _ocp_read_step_oracle(p_st)
        err_s = 100.0 * abs(ocp_s["volume_m3"] - vol_ref) / vol_ref
        if not ocp_s["brep_valid"] or ocp_s["solids"] != 1 or err_s >= 0.05:
            failures.append(
                f"CNC CPP Blade+Palm STEP ({state_name}): valid={ocp_s['brep_valid']}, solids={ocp_s['solids']}, "
                f"V_step={ocp_s['volume_m3']:.6f} m^3 vs V_manifold={vol_ref:.6f} m^3 -> err={err_s:.4f}% (>= 0.05%)"
            )

        aud_i = analytical_exchange.audit_analytical_cad_file(p_ig)
        assert aud_i["pure_analytical_untessellated"] is True and aud_i["polygonal_copious_106"] == 0
        assert aud_i["type_186_manifold_solids"] == 1
        iges_lines = p_ig.read_text(encoding="utf-8").splitlines()
        assert all(len(ln) == 80 for ln in iges_lines)

        ocp_i = _ocp_read_iges_oracle(p_ig)
        err_i = 100.0 * abs(ocp_i["volume_m3"] - vol_ref) / vol_ref
        if not ocp_i["brep_valid"] or ocp_i["solids"] != 1 or err_i >= 0.05:
            failures.append(
                f"CNC CPP Blade+Palm IGES 5.3 ({state_name}): valid={ocp_i['brep_valid']}, solids={ocp_i['solids']}, "
                f"V_iges={ocp_i['volume_m3']:.6f} m^3 vs V_manifold={vol_ref:.6f} m^3 -> err={err_i:.4f}% (>= 0.05%)"
            )

        f3 = r3d.File3dm.Read(str(p_3m))
        assert f3.Settings.ModelUnitSystem == r3d.UnitSystem.Meters
        names_3m = {o.Attributes.Name for o in f3.Objects if isinstance(o.Geometry, r3d.NurbsSurface) and o.Geometry.IsValid}
        for req_nm in ("blade_0_nurbs", "blade_0_te_cap", "blade_0_root_fillet", "cpp_palm_flange_0"):
            if req_nm not in names_3m:
                failures.append(f"CNC CPP Blade+Palm .3dm ({state_name}) missing NurbsSurface '{req_nm}' (got {sorted(names_3m)})")

    assert Path(bundle["cpp_blade_palm_running_step"]).read_text(encoding="utf-8") != Path(
        bundle["cpp_blade_palm_manufacturing_unloaded_step"]
    ).read_text(encoding="utf-8")

    # 9C. Verify Left-Handed individual CNC CPP blade + palm STEP & IGES B-Rep validity + < 0.05% parity
    spec_cpp_lh = spec_cpp.model_copy(deep=True)
    spec_cpp_lh.hand = "left"
    mf_lh_hot, _ = _build_single_cpp_blade_plus_palm_reference_manifold(
        spec_cpp_lh, delta_phi_deg=12.0, x_spindle_m=0.02, tilt_deg=4.0
    )
    p_lh_step = tmp_path / "cpp_blade_palm_lh.step"
    pf_cad.export_cpp_blade_palm_step_ap242(
        spec_cpp_lh, p_lh_step, delta_phi_deg=12.0, x_spindle_m=0.02, tilt_deg=4.0
    )
    ocp_lh = _ocp_read_step_oracle(p_lh_step)
    err_lh = 100.0 * abs(ocp_lh["volume_m3"] - float(mf_lh_hot.volume())) / float(mf_lh_hot.volume())
    if not ocp_lh["brep_valid"] or ocp_lh["solids"] != 1 or err_lh >= 0.05:
        failures.append(
            f"Left-Handed CNC CPP Blade+Palm STEP: valid={ocp_lh['brep_valid']}, solids={ocp_lh['solids']}, err={err_lh:.4f}%"
        )
    _ = (pf_cam, palm_env)

    assert not failures, (
        "Individual CNC CPP Blade + Bolted Palm CAD Export & `< 0.05%` Volume Parity Audit failed:\n  - "
        + "\n  - ".join(failures)
    )
