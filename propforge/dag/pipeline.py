"""Canonical 9-Node PropForge CAD/CSG/Physics Dependency Graph Pipeline."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import manifold3d as m3d
import numpy as np

from propforge.gates_and_physics.class_rules import evaluate_class_rules
from propforge.gates_and_physics.lifting_line import evaluate_lifting_line
from propforge.math_kernel.hydrofoils import synthesize_foil_section
from propforge.math_kernel.metasurface import (
    blade_clocking_angles_math,
    evaluate_surface_and_jacobian,
    hand_sign,
)
from propforge.math_kernel.radial_laws import evaluate_radial_laws_bundle
from propforge.topology.semantic_ids import SemanticIDRegistry
from propforge.topology.track_cam_brep import duct_meridian_profile, hub_meridian_profile
from propforge.topology.track_fast_cfd import (
    FastCFDAssemblyResult,
    _build_fidget_collar_manifold,
    _build_jax_fallback_collar_manifold,
    _build_stator_manifolds,
    _compute_safe_fillet_params,
    _interpolate_blade_vertex_scalars,
    audit_manifold_watertightness,
    build_analytical_blade_manifold,
    build_revolved_profile_manifold,
)

from .engine import PropForgeDAG

STATION_PLOT_R_OVER_R = (0.20, 0.40, 0.60, 0.70, 0.80, 0.90, 0.95)


def build_propforge_pipeline_dag(*, compute_scalars: bool = True, prefer_fidget: bool = True) -> PropForgeDAG:
    """Create the 9-node content-addressed PropForge CAD & multi-physics DAG."""
    dag = PropForgeDAG()
    registry = SemanticIDRegistry()

    # Node 1: Operating Point
    dag.register_node(
        "operating_point",
        label="Operating Point",
        parents=(),
        param_extractor=lambda s: (s.D_m, s.operating_point),
        compute_fn=lambda s, _: {
            "J_design": s.operating_point.advance_ratio_J(s.D_m),
            "V_A_ms": s.operating_point.V_A_ms,
            "sigma_n": s.operating_point.cavitation_number_sigma_n(s.D_m),
            "material": s.operating_point.material.name,
        },
        status_fn=lambda v: ("Pass", {"J": round(v["J_design"], 4), "material": v["material"]}),
    )

    # Node 2: 7 Radial Laws
    def _compute_radial_laws(s: Any, _: Dict[str, Any]) -> Dict[str, Any]:
        xi_dense = np.linspace(0.0, 1.0, 61, dtype=np.float64)
        evals = evaluate_radial_laws_bundle(s, xi_dense)
        out: Dict[str, Any] = {
            "xi": xi_dense.tolist(),
            "fairness_total": float(evals["fairness_total"]),
            "laws": {},
        }
        for lname, law_spec in s.radial_laws.as_map().items():
            n_cp = len(law_spec.control_points)
            cp_xi = np.linspace(0.0, 1.0, n_cp).tolist()
            out["laws"][lname] = {
                "basis": law_spec.basis,
                "units": law_spec.units,
                "cp_xi": cp_xi,
                "cp_values": law_spec.coeffs,
                "cp_locked": [bool(cp.locked) for cp in law_spec.control_points],
                "cp_min": [float(cp.min_val) for cp in law_spec.control_points],
                "cp_max": [float(cp.max_val) for cp in law_spec.control_points],
                "values": np.asarray(evals[lname], dtype=float).tolist(),
                "d2": np.asarray(evals[f"{lname}_d2"], dtype=float).tolist(),
                "fairness": float(evals[f"{lname}_fairness"]),
            }
        return out

    dag.register_node(
        "radial_laws",
        label="7 Radial Laws",
        parents=(),
        param_extractor=lambda s: s.radial_laws,
        compute_fn=_compute_radial_laws,
        status_fn=lambda v: ("Pass", {"C2_fairness": round(v["fairness_total"], 4)}),
    )

    # Node 3: 2D Hydrofoil Family (Expanded Cylindrical Hydrofoil Stack at 0.2R..0.95R)
    def _compute_foil_stack(s: Any, _: Dict[str, Any]) -> Dict[str, Any]:
        D = float(s.D_m)
        hub_r = float(s.hub.hub_ratio)
        xr_targets = np.array([max(xr, hub_r + 0.005) for xr in STATION_PLOT_R_OVER_R], dtype=np.float64)
        xi_targets = np.clip((xr_targets - hub_r) / max(1.0 - hub_r, 1.0e-6), 0.0, 0.99)
        laws = evaluate_radial_laws_bundle(s, xi_targets)
        sections = []
        for idx, xr in enumerate(STATION_PLOT_R_OVER_R):
            c_m = float(laws["chord_over_D"][idx]) * D
            toc = float(laws["thickness_over_c"][idx])
            foc = float(laws["camber_over_c"][idx])
            t_te = max(float(s.foil_family.t_te_over_c) * c_m, float(s.foil_family.t_te_min_m))
            sec = synthesize_foil_section(
                chord_m=c_m,
                t_max_over_c=toc,
                f_max_over_c=foc,
                t_te_m=t_te,
                foil_spec=s.foil_family,
            )
            sections.append(
                {
                    "label": f"{xr:.2f}R",
                    "r_over_R": float(xr_targets[idx]),
                    "chord_m": c_m,
                    "t_over_c": toc,
                    "f_over_c": foc,
                    "r_le_m": float(sec["r_le_m"]),
                    "t_te_m": float(sec["t_te_m"]),
                    "x_camber": np.asarray(sec["x_camber"], dtype=float).tolist(),
                    "y_c": np.asarray(sec["y_c"], dtype=float).tolist(),
                    "x_suction": np.asarray(sec["x_suction"], dtype=float).tolist(),
                    "y_suction": np.asarray(sec["y_suction"], dtype=float).tolist(),
                    "x_pressure": np.asarray(sec["x_pressure"], dtype=float).tolist(),
                    "y_pressure": np.asarray(sec["y_pressure"], dtype=float).tolist(),
                }
            )
        return {"family": s.foil_family.family, "sections": sections}

    dag.register_node(
        "hydrofoil_family",
        label="2D Hydrofoil Family",
        parents=("radial_laws",),
        param_extractor=lambda s: (s.D_m, s.hub.hub_ratio, s.foil_family),
        compute_fn=_compute_foil_stack,
        status_fn=lambda v: ("Pass", {"family": v["family"], "stations": len(v["sections"])}),
    )

    # Node 4: MetaSurface Blade (Analytical Wet Blade 0 Manifold + JAX Differential Sensitivity Grid)
    def _compute_metasurface_blade(s: Any, _: Dict[str, Any]) -> Dict[str, Any]:
        th0 = float(blade_clocking_angles_math(s.Z, hand=s.hand, convention="maritime_studio")[0])
        mf_b0, b_meta = build_analytical_blade_manifold(
            s,
            registry,
            theta_clock=th0,
            xi_min=-0.12,
            apply_disk_center=False,
        )
        diff = evaluate_surface_and_jacobian(s, n_u=37, n_v=25, xi_min=-0.06, theta_clock=0.0) if compute_scalars else None
        return {"mf_blade0": mf_b0, "th0": th0, "blade_meta": b_meta, "diff": diff}

    dag.register_node(
        "metasurface_blade",
        label="MetaSurface Blade",
        parents=("hydrofoil_family",),
        param_extractor=lambda s: (s.Z, s.D_m, s.hub.hub_ratio, s.hand),
        compute_fn=_compute_metasurface_blade,
        status_fn=lambda v: ("Pass", {"blade0_tris": v["mf_blade0"].num_tri()}),
    )

    # Node 5: Clocked-Seam Hub & Boss
    def _compute_hub(s: Any, _: Dict[str, Any]) -> Dict[str, Any]:
        th0 = float(blade_clocking_angles_math(s.Z, hand=s.hand, convention="maritime_studio")[0])
        xh, rh = hub_meridian_profile(s, n_axial=37)
        mf_hub = build_revolved_profile_manifold(
            xh,
            rh,
            registry,
            "hub",
            closed_loop=False,
            n_theta=max(16 * int(s.Z), 72),
            theta_offset=th0 + math.pi / float(s.Z),
            disk_center=tuple(float(x) for x in s.disk_center_cfd_m),
        )
        return {"mf_hub": mf_hub, "xh": xh, "rh": rh}

    dag.register_node(
        "clocked_hub_boss",
        label="Clocked-Seam Hub & Boss",
        parents=(),
        param_extractor=lambda s: (s.Z, s.D_m, s.hand, s.hub, s.disk_center_cfd_m),
        compute_fn=_compute_hub,
        status_fn=lambda v: ("Pass", {"hub_tris": v["mf_hub"].num_tri()}),
    )

    # Node 6: Duct / Stator
    def _compute_duct_stator(s: Any, _: Dict[str, Any]) -> Dict[str, Any]:
        if not s.duct.enabled:
            return {"enabled": False, "manifolds": [], "r_duct_outer_max": float(s.R_m)}
        th0 = float(blade_clocking_angles_math(s.Z, hand=s.hand, convention="maritime_studio")[0])
        xd, rd = duct_meridian_profile(s, n_loop=57)
        mf_duct = build_revolved_profile_manifold(
            xd,
            rd,
            registry,
            "duct",
            closed_loop=True,
            n_theta=max(16 * int(s.Z), 72),
            theta_offset=th0 + math.pi / float(s.Z),
            disk_center=tuple(float(x) for x in s.disk_center_cfd_m),
        )
        mfs = [mf_duct, *_build_stator_manifolds(s, registry, convention="maritime_studio")]
        return {"enabled": True, "manifolds": mfs, "r_duct_outer_max": float(np.max(rd))}

    dag.register_node(
        "duct_stator",
        label="Duct / Stator",
        parents=(),
        param_extractor=lambda s: (s.Z, s.D_m, s.hand, s.hub.hub_ratio, s.duct, s.stator, s.disk_center_cfd_m),
        compute_fn=_compute_duct_stator,
        status_fn=lambda v: ("Pass", {"enabled": v["enabled"], "bodies": len(v["manifolds"])}),
    )

    # Node 7: Implicit Variable Root Fillet
    def _compute_fillet(s: Any, _: Dict[str, Any]) -> Dict[str, Any]:
        fparams = _compute_safe_fillet_params(s)
        r_f_max = float(fparams["r_f_mid_m"])
        if not s.fillet.enabled:
            return {"mf_collar0": None, "r_f_max": r_f_max, "backend": "unfilleted"}
        th0 = float(blade_clocking_angles_math(s.Z, hand=s.hand, convention="maritime_studio")[0])
        oid_f = registry.allocate("root_fillet")
        mf_c0 = None
        backend = "unfilleted"
        if prefer_fidget:
            try:
                mf_c0 = _build_fidget_collar_manifold(fparams, theta_clock=th0, oid_fillet=oid_f)
                backend = "fidgetpy"
            except Exception:
                mf_c0 = None
        if mf_c0 is None:
            mf_c0 = _build_jax_fallback_collar_manifold(fparams, theta_clock=th0, oid_fillet=oid_f)
            backend = "jax_level_set"
        return {"mf_collar0": mf_c0, "r_f_max": r_f_max, "backend": backend}

    dag.register_node(
        "implicit_root_fillet",
        label="Implicit Variable Root Fillet",
        parents=("radial_laws", "clocked_hub_boss"),
        param_extractor=lambda s: (s.Z, s.D_m, s.hand, s.foil_family, s.fillet),
        compute_fn=_compute_fillet,
        status_fn=lambda v: ("Pass", {"backend": v["backend"], "r_f_mm": round(v["r_f_max"] * 1000.0, 2)}),
    )

    # Node 8: Manifold3D Solid Assembly
    def _compute_assembly(s: Any, parents: Dict[str, Any]) -> FastCFDAssemblyResult:
        Z = int(s.Z)
        D = float(s.D_m)
        dc = tuple(float(x) for x in s.disk_center_cfd_m)
        eps = hand_sign(s.hand)
        mf_hub = parents["clocked_hub_boss"]["mf_hub"]
        xh = parents["clocked_hub_boss"]["xh"]
        mf_b0 = parents["metasurface_blade"]["mf_blade0"]
        th0 = float(parents["metasurface_blade"]["th0"])
        mf_c0 = parents["implicit_root_fillet"]["mf_collar0"]
        r_f_max = float(parents["implicit_root_fillet"]["r_f_max"])
        backend = str(parents["implicit_root_fillet"]["backend"])

        parts: List[m3d.Manifold] = [mf_hub]
        for k in range(Z):
            deg_x = -eps * (360.0 * float(k) / float(Z))
            parts.append(mf_b0.rotate([deg_x, 0.0, 0.0]).translate([dc[0], dc[1], dc[2]]))
            if mf_c0 is not None:
                parts.append(mf_c0.rotate([deg_x, 0.0, 0.0]).translate([dc[0], dc[1], dc[2]]))
        parts.extend(parents["duct_stator"]["manifolds"])

        mf_solid = m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)
        if s.include_mrf_domain:
            r_mrf = max(float(s.mrf_radius_over_D) * D, 1.16 * float(parents["duct_stator"]["r_duct_outer_max"]))
            half_L = max(0.5 * float(s.mrf_length_over_D) * D, float(np.max(np.abs(xh))) + 0.08 * D)
            mf_mrf_cyl = build_revolved_profile_manifold(
                np.array([-half_L, half_L]),
                np.array([r_mrf, r_mrf]),
                registry,
                "mrf_fluid",
                closed_loop=False,
                n_theta=max(16 * Z, 72),
                theta_offset=th0 + math.pi / float(Z),
                disk_center=dc,
            )
            mf_final = mf_mrf_cyl - mf_solid
        else:
            mf_final = mf_solid

        mesh_out = mf_final.to_mesh64()
        verts = np.asarray(mesh_out.vert_properties, dtype=np.float64)[:, :3].copy()
        tris = np.asarray(mesh_out.tri_verts, dtype=np.uint32).copy()
        codes, counts = registry.decode_mesh64_patches(mesh_out, fallback_patch="hub")
        wt = audit_manifold_watertightness(mf_final, verts, tris)
        wt["fillet_backend"] = backend
        wt["patch_triangle_counts"] = counts

        scalars = _interpolate_blade_vertex_scalars(s, verts, active_param_idx=0) if compute_scalars else {}
        return FastCFDAssemblyResult(
            manifold=mf_final,
            vertices_m=verts,
            triangles=tris,
            triangle_patch_codes=codes,
            patch_triangle_counts=counts,
            vertex_scalars=scalars,
            watertight_report=wt,
            r_fillet_max_m=r_f_max,
            r_wet_analytical_floor_m=float(s.r_hub_m) + 1.5 * r_f_max,
            backend_used=backend,
        )

    dag.register_node(
        "manifold_solid_assembly",
        label="Manifold3D Solid Assembly",
        parents=("metasurface_blade", "clocked_hub_boss", "duct_stator", "implicit_root_fillet"),
        param_extractor=lambda s: (s.Z, s.include_mrf_domain, s.mrf_radius_over_D, s.mrf_length_over_D),
        compute_fn=_compute_assembly,
        status_fn=lambda res: (
            "Pass" if res.watertight_report["is_watertight_2manifold"] else "Rule Violation",
            {
                "tris": res.watertight_report["n_triangles"],
                "open_edges": res.watertight_report["open_boundary_edges"],
                "euler": res.watertight_report["euler_characteristic"],
            },
        ),
    )

    # Node 9: DNV/ABS & Lifting-Line Gates
    def _compute_gates(s: Any, _: Dict[str, Any]) -> Dict[str, Any]:
        hydro = evaluate_lifting_line(s)
        rules = evaluate_class_rules(s, thrust_N=hydro["thrust_N"], torque_Nm=hydro["torque_Nm"])
        return {"hydro": hydro, "class_rules": rules}

    dag.register_node(
        "class_and_hydro_gates",
        label="DNV/ABS & Lifting-Line Gates",
        parents=("operating_point", "radial_laws", "duct_stator", "manifold_solid_assembly"),
        param_extractor=lambda s: (
            s.Z,
            s.D_m,
            s.foil_family.family,
            s.foil_family.t_te_over_c,
            s.foil_family.t_te_min_m,
        ),
        compute_fn=_compute_gates,
        status_fn=lambda v: (
            "Pass" if v["class_rules"]["passed"] else "Rule Violation",
            {
                "eta_0": round(v["hydro"]["eta_0_design"], 4),
                "dnv_margin_pct": round(v["class_rules"]["min_governing_margin_pct"], 1),
            },
        ),
    )

    return dag
