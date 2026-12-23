"""Gate P2-3 Verification Suite: Differentiable JAX CPP Kinematics, Spherical Hub/Palm Clash & Zero-OCP PBCF/PSS/Nozzle Solids."""

from __future__ import annotations

import math
from pathlib import Path

import jax.numpy as jnp
import manifold3d as m3d
import numpy as np

from hullres.blade import radial_nurbs
from hullres.blade.cpp_combinator import check_3d_cpp_collision_and_palm_envelope
from hullres.blade.nozzle_esd import export_nozzle_and_esd_step
from hullres.blade.spec import (
    BladeDesignSpec,
    CPPCombinatorSpec,
    ESDSpec,
    NozzleSpec,
    OperatingCondition,
    SpindleAxisSpec,
)
from hullres.blade.spindle import rotate_points_spindle, rotate_vectors_spindle
from propforge.cad_exchange.step_ap242 import audit_step_ap242_topology
from propforge.cpp.kinematics import (
    build_cpp_hub_palm_manifold,
    evaluate_cpp_articulated_blade_and_jacobians,
    export_cpp_rotor_step_ap242,
    rodrigues_rotate_points_jax,
    rodrigues_rotate_vectors_jax,
    sweep_cpp_astern_passthrough_clash,
)
from propforge.math_kernel.jit_session import rodrigues_spindle_rotate_jax
from propforge.math_kernel.metasurface import hand_sign
from propforge.schema.presets import get_preset
from propforge.topology.esd_pbcf import build_esd_and_nozzle_manifolds


def _set_law_values(spec, law_name: str, values: list[float]):
    out = spec
    n_cur = len(out.radial_laws.as_map()[law_name].control_points)
    for idx in range(min(n_cur, len(values))):
        out = out.with_control_point(law_name, idx, float(values[idx]))
    return out


def test_jax_so3_cpp_spindle_parity_and_exact_jacobians() -> None:
    """Verify IEEE-754 parity with `hullres.blade.spindle` and `< 1e-6` `jax.jacfwd` vs central FD."""
    rng = np.random.default_rng(42)
    pts = rng.uniform(-1.8, 1.8, size=(48, 3))
    vecs = rng.uniform(-1.0, 1.0, size=(48, 3))
    dc = (1.25, -0.35, 0.20)
    sp = SpindleAxisSpec(x_spindle_m=0.045, tilt_deg=7.25, palm_diameter_over_D=0.17)

    for hand in ("right", "left"):
        eps = hand_sign(hand)
        for th_b in (0.0, 2.0 * math.pi / 4.0, 4.0 * math.pi / 5.0):
            for dphi in (-30.0, -18.5, -4.0, 0.0, 11.2, 25.0):
                ref_pts = rotate_points_spindle(pts, dphi, sp, hand=hand, disk_center=dc, blade_theta_rad=th_b)
                jax_pts = np.asarray(
                    rodrigues_rotate_points_jax(
                        jnp.asarray(pts),
                        dphi,
                        x_spindle_m=sp.x_spindle_m,
                        tilt_deg=sp.tilt_deg,
                        eps_hand=eps,
                        blade_theta_ittc_rad=th_b,
                        disk_center=jnp.asarray(dc),
                    )
                )
                jit_pts = np.asarray(
                    rodrigues_spindle_rotate_jax(
                        jnp.asarray(pts),
                        jnp.asarray(dphi, dtype=jnp.float64),
                        x_spindle_m=sp.x_spindle_m,
                        tilt_deg=sp.tilt_deg,
                        eps_hand=eps,
                        theta_blade_ittc_rad=th_b,
                        disk_center=jnp.asarray(dc),
                    )
                )
                assert np.max(np.abs(jax_pts - ref_pts)) < 1.0e-13
                assert np.max(np.abs(jit_pts - ref_pts)) < 1.0e-13

                ref_v = rotate_vectors_spindle(vecs, dphi, sp, hand=hand, disk_center=dc, blade_theta_rad=th_b)
                jax_v = np.asarray(
                    rodrigues_rotate_vectors_jax(
                        jnp.asarray(vecs),
                        dphi,
                        tilt_deg=sp.tilt_deg,
                        eps_hand=eps,
                        blade_theta_ittc_rad=th_b,
                    )
                )
                assert np.max(np.abs(jax_v - ref_v)) < 1.0e-13

    # Exact `jax.jacfwd` verification on articulated high-skew blade (`delta_phi = -18.5 deg`, tilted spindle)
    spec = get_preset("high_skew_5blade_merchant")
    spec.kind = "cpp"
    spec.hub.hub_ratio = 0.27
    dphi0 = -18.5
    xs0 = 0.04
    tilt0 = 6.0

    ev0 = evaluate_cpp_articulated_blade_and_jacobians(
        spec, delta_phi_deg=dphi0, x_spindle_m=xs0, tilt_deg=tilt0, blade_idx=1, n_u=25, n_v=15
    )
    nrm = np.asarray(ev0["normals"])
    assert np.all(np.isfinite(nrm))
    assert np.max(np.abs(np.linalg.norm(nrm, axis=-1) - 1.0)) < 1.0e-11

    # 1. Central FD check on pitch articulation Jacobian dS / d(delta_phi_deg)
    h_phi = 1.0e-5
    ev_p = evaluate_cpp_articulated_blade_and_jacobians(
        spec, delta_phi_deg=dphi0 + h_phi, x_spindle_m=xs0, tilt_deg=tilt0, blade_idx=1, n_u=25, n_v=15
    )
    ev_m = evaluate_cpp_articulated_blade_and_jacobians(
        spec, delta_phi_deg=dphi0 - h_phi, x_spindle_m=xs0, tilt_deg=tilt0, blade_idx=1, n_u=25, n_v=15
    )
    fd_dphi = (np.asarray(ev_p["S"]) - np.asarray(ev_m["S"])) / (2.0 * h_phi)
    ad_dphi = np.asarray(ev0["dS_ddelta_phi"])
    err_dphi = float(np.max(np.abs(ad_dphi - fd_dphi)))
    assert err_dphi < 1.0e-7, f"Pitch Jacobian FD error {err_dphi} >= 1e-7"

    # 2. Central FD check on design parameters p_k under articulated pitch offset
    p0 = np.asarray(ev0["design_vector"], dtype=np.float64)
    ad_dp = np.asarray(ev0["dS_dp"], dtype=np.float64)
    h_p = 1.0e-6
    checked_indices = [0, 2, 6, 11, 16, min(22, len(p0) - 1)]
    for k in checked_indices:
        p_plus = p0.copy()
        p_minus = p0.copy()
        p_plus[k] += h_p
        p_minus[k] -= h_p
        sp_p = spec.with_design_vector(p_plus)
        sp_m = spec.with_design_vector(p_minus)
        s_p = np.asarray(
            evaluate_cpp_articulated_blade_and_jacobians(
                sp_p, delta_phi_deg=dphi0, x_spindle_m=xs0, tilt_deg=tilt0, blade_idx=1, n_u=25, n_v=15
            )["S"]
        )
        s_m = np.asarray(
            evaluate_cpp_articulated_blade_and_jacobians(
                sp_m, delta_phi_deg=dphi0, x_spindle_m=xs0, tilt_deg=tilt0, blade_idx=1, n_u=25, n_v=15
            )["S"]
        )
        fd_k = (s_p - s_m) / (2.0 * h_p)
        err_k = float(np.max(np.abs(ad_dp[..., k] - fd_k)))
        assert err_k < 1.0e-6, f"Articulated dS/dp[{k}] FD error {err_k} >= 1e-6"


def test_cpp_spherical_hub_palm_manifold_step_and_astern_clash_sweep(tmp_path: Path) -> None:
    """Verify watertight spherical CPP hub + circular palm solids, STEP AP242 export, and 3D boolean astern clash detection."""
    spec_cpp = get_preset("high_skew_5blade_merchant")
    spec_cpp.Z = 4
    spec_cpp.kind = "cpp"
    spec_cpp.hub.hub_ratio = 0.28
    # Moderate CPP root/mid chord that passes cleanly through zero-pitch feather
    spec_cpp = _set_law_values(spec_cpp, "chord_over_D", [0.18, 0.24, 0.28, 0.23, 0.10])
    spec_cpp = _set_law_values(spec_cpp, "skew_deg", [0.0, 4.0, 11.0, 19.0, 26.0])

    for dphi in (-26.0, 0.0, 20.0):
        asm = build_cpp_hub_palm_manifold(spec_cpp, delta_phi_deg=dphi, x_spindle_m=0.02, tilt_deg=4.0, n_u=49, n_v=25)
        assert asm.manifold.status() == m3d.Error.NoError
        assert asm.watertight_report["is_watertight"] is True
        assert asm.watertight_report["open_edges"] == 0
        assert asm.watertight_report["volume_m3"] > 0.0
        assert asm.patch_triangle_counts.get("cpp_palm", 0) > 0
        assert asm.patch_triangle_counts.get("root_fillet", 0) > 0
        assert asm.patch_triangle_counts.get("hub", 0) > 0
        assert asm.patch_triangle_counts.get("blade_suction", 0) > 0
        assert asm.palm_envelope["inter_palm_clearance_ok"] is True
        assert asm.palm_envelope["bolt_ring_valid"] is True

    # Export untessellated analytical STEP AP242 of articulated CPP rotor at astern pitch `-24.0 deg`
    step_cpp = tmp_path / "cpp_articulated_astern.step"
    rep_step = export_cpp_rotor_step_ap242(spec_cpp, step_cpp, delta_phi_deg=-24.0, x_spindle_m=0.02, tilt_deg=4.0)
    topo = rep_step["topology"]
    assert step_cpp.exists() and step_cpp.stat().st_size > 10_000
    assert topo["open_edges"] == 0
    assert topo["non_manifold_edges"] == 0
    assert topo["faceted_entity_count"] == 0
    assert topo["euler_characteristics"] == [2] * (spec_cpp.Z + 1)

    # 1. Clash-free 4-blade CPP sweep across [-30, +25] deg (explicitly hitting zero-pitch feather `-phi_0.7R`)
    sweep_ok = sweep_cpp_astern_passthrough_clash(spec_cpp, delta_phi_min_deg=-35.0, delta_phi_max_deg=25.0, n_angles=15)
    assert sweep_ok.clash_free is True
    assert sweep_ok.max_clash_volume_m3 == 0.0
    assert sweep_ok.min_clearance_overall_m > 0.01 * spec_cpp.D_m

    # 2. Intentionally oversized overlapping 6-blade wide-chord rotor MUST trigger 3D Manifold3D boolean clash at zero pitch
    spec_clash = get_preset("high_skew_5blade_merchant")
    spec_clash.Z = 6
    spec_clash.kind = "cpp"
    spec_clash.hub.hub_ratio = 0.25
    spec_clash = _set_law_values(spec_clash, "chord_over_D", [0.46, 0.52, 0.54, 0.48, 0.30])
    spec_clash = _set_law_values(spec_clash, "skew_deg", [0.0, 0.0, 0.0, 0.0, 0.0])
    sweep_bad = sweep_cpp_astern_passthrough_clash(spec_clash, delta_phi_min_deg=-38.0, delta_phi_max_deg=20.0, n_angles=15)
    assert sweep_bad.clash_free is False
    assert sweep_bad.max_clash_volume_m3 > 1.0e-5


def test_zero_opencascade_pbcf_pss_and_kort_nozzle_solids_and_step(tmp_path: Path) -> None:
    """Verify watertight `manifold3d` semantic solids + analytical STEP AP242 export for PBCF, PSS & Kort 19A/33_decel."""
    b_spec = BladeDesignSpec(
        Z=4,
        D_m=4.6,
        hub_ratio=0.28,
        kind="cpp",
        conditions=[OperatingCondition(name="Design", ship_speed_ms=7.8, shaft_rpm=135.0, thrust_req_N=420_000.0)],
    )
    params = radial_nurbs.RadialNURBSParameters(Z=4, D_m=4.6, hub_ratio=0.28, pd_07=1.05, ae_a0=0.48)
    geom = radial_nurbs.build_geometry_from_radial_nurbs(params, b_spec, b_spec.primary_condition)

    # Verify Maritime Studio CPP collision report now embeds `manifold_zero_pitch_clash_volume_m3`
    col_rep = check_3d_cpp_collision_and_palm_envelope(geom, CPPCombinatorSpec())
    assert "manifold_zero_pitch_clash_volume_m3" in col_rep
    assert float(col_rep["manifold_zero_pitch_clash_volume_m3"]) == 0.0

    esd_spec = ESDSpec(pbcf_enabled=True, pbcf_fin_radius_over_R=0.31, pss_enabled=True, pss_n_blades=4, pss_axial_offset_over_D=0.32)
    noz_19a = NozzleSpec(enabled=True, profile="19A", length_over_D=0.50, tip_gap_over_D=0.008)

    esd_mf = build_esd_and_nozzle_manifolds(geom, nozzle_spec=noz_19a, esd_spec=esd_spec, include_base_rotor=True)
    assert esd_mf.manifold.status() == m3d.Error.NoError
    assert esd_mf.watertight_report["is_watertight"] is True
    assert esd_mf.watertight_report["open_edges"] == 0
    assert esd_mf.watertight_report["volume_m3"] > 0.0
    assert esd_mf.patch_triangle_counts.get("pbcf", 0) > 0
    assert esd_mf.patch_triangle_counts.get("stator", 0) > 0
    assert esd_mf.patch_triangle_counts.get("duct", 0) > 0
    assert esd_mf.patch_triangle_counts.get("hub", 0) > 0

    # Export Kort 33_decel pump-jet shroud + coprime stator + PBCF + PSS via `hullres.blade.nozzle_esd.export_nozzle_and_esd_step`
    noz_33 = NozzleSpec(enabled=True, profile="33_decel", length_over_D=0.55, tip_gap_over_D=0.007, n_stator_vanes=7)
    paths = export_nozzle_and_esd_step(geom, noz_33, esd_spec, tmp_path)
    assert "kort_nozzle_step" in paths
    assert "esd_appendages_step" in paths

    p_noz = Path(paths["kort_nozzle_step"])
    p_esd = Path(paths["esd_appendages_step"])
    assert p_noz.exists() and p_esd.exists()

    aud_noz = audit_step_ap242_topology(p_noz)
    assert aud_noz["has_si_metre_unit"] is True
    assert aud_noz["faceted_entity_count"] == 0
    assert aud_noz["open_edges"] == 0
    assert aud_noz["non_manifold_edges"] == 0
    assert aud_noz["euler_characteristics"] == [0]  # Genus-1 torus Kort shroud: V - E + F = 0

    aud_esd = audit_step_ap242_topology(p_esd)
    assert aud_esd["has_si_metre_unit"] is True
    assert aud_esd["faceted_entity_count"] == 0
    assert aud_esd["open_edges"] == 0
    assert aud_esd["non_manifold_edges"] == 0
    # 7 pumpjet stator vanes + 4 PBCF fins + 4 PSS stator blades + 1 stern-tube bossing = 16 genus-0 solids!
    assert len(aud_esd["euler_characteristics"]) == 7 + 4 + 4 + 1
    assert all(ec == 2 for ec in aud_esd["euler_characteristics"])
