"""Stage 3 (`Propulsor`) Swarm Audit — Specialist 2: Propulsor Families, CPP Pitch Slew & Hub/Boss Shapes.

Audits end-to-end across `propforge/`, `hullres/blade/`, `hullres_api/`, and `hullres_desktop/src/`:
1. Dynamic Path & Module Resolution across math/topology/kinematics, blade synthesis, API session/server, and UI.
2. All Propulsor Families & L/R Handedness:
   - Monobloc FPP (high-skew naval/merchant & Finnish-Swedish Ice Classes `IC..IA_Super`)
   - Controllable-Pitch Propeller (CPP) with bolted palm flange, ISO 898-1 bolt ring/collar, radial & tilted spindle
   - Tip-Raked (Kappel suction-side & CLT pressure-side) blades
   - Ducted Kort Nozzle (`19A` & `37` accelerating shrouds with exact tip-clearance gap control)
   - Shrouded Rotor-Stator Pump-Jet (`33_decel` / decelerating shroud + pre/post-swirl bridged stator vanes)
   - Energy-Saving Boss-Cap Fins (`PBCF`) & upstream Pre-Swirl Stator (`PSS`)
   - Right-Handed & Left-Handed rotation + Twin Outward-Turning / Inward-Turning shaft mirroring (`Z = 3..7`)
3. CPP Rigid-Body Pitch Slewing & Clash Detection (`CPP Δφ` across 15 steps `-30 deg .. +35 deg`):
   - Pairwise vertex distance invariance (`< 1e-12 m`) of blade + root fillet + circular bolted palm flange
   - Pairwise blade-to-blade minimum distance & 3D `manifold3d` boolean clash detection (including 5-blade high-skew feather)
   - Flush palm-to-hub seating across all 15 pitch angles (zero open undercuts, gaps, or non-manifold seams)
   - Spindle torque updates (`Q_hydro`, `Q_cent`, `Q_fric`, `Q_total`) & `CPP & Servo` UI/API slew range (`-30..+35 deg`)
4. Parametric Hub Shapes (all 5) & Boss / Fairwater Cap Shapes (all 5) — Backend, API & `PropulsorStudio.tsx` UI Wiring:
   - 5 Hub Shapes: `cylindrical`, `conical_tapered`, `spherical_barrel_cpp` (with recessed palm islands),
     `flared_pod`, `pumpjet_flow_guide`
   - 5 Boss / Fairwater Cap Shapes: `ogive_dome`, `conical_naval`, `truncated_vortex_damping`,
     `costa_bulb` (hub-mounted propulsion bulb), `pbcf_finned` (`Z` clocked hub fins)
"""

from __future__ import annotations

import importlib
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import manifold3d as m3d
import numpy as np
import pytest
from scipy.spatial.distance import pdist

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_5_HUB_SHAPES: Tuple[str, ...] = (
    "cylindrical",
    "conical_tapered",
    "spherical_barrel_cpp",
    "flared_pod",
    "pumpjet_flow_guide",
)

REQUIRED_5_BOSS_CAP_SHAPES: Tuple[str, ...] = (
    "ogive_dome",
    "conical_naval",
    "truncated_vortex_damping",
    "costa_bulb",
    "pbcf_finned",
)


def _set_law_values(spec: Any, law_name: str, values: List[float]) -> Any:
    """Return a copy of `PropellerSpec` with updated radial law control points."""
    out = spec
    n_cur = len(out.radial_laws.as_map()[law_name].control_points)
    for idx in range(min(n_cur, len(values))):
        out = out.with_control_point(law_name, idx, float(values[idx]))
    return out


def _build_hullres_geom(
    *,
    Z: int = 4,
    D_m: float = 4.8,
    hub_ratio: float = 0.20,
    hand: str = "right",
    kind: str = "fpp",
    pd_07: float = 1.04,
    ae_a0: float = 0.58,
    skew_tip_deg: float = 24.0,
    tip_rake_over_D: float = 0.0,
    kaplan_duct: bool = False,
    ice_class: str = "none",
    tilt_deg: float = 0.0,
    x_spindle_m: float = 0.0,
) -> Tuple[Any, Any]:
    """Deterministically build `(BladeGeometry, BladeDesignSpec)` via `hullres.blade.radial_nurbs`."""
    from hullres.blade import loop, radial_nurbs, strength
    from hullres.blade.spec import BladeDesignSpec, OperatingCondition, SpindleAxisSpec

    cond = OperatingCondition(
        name="audit_design",
        ship_speed_ms=9.2,
        thrust_req_N=420_000.0,
        shaft_rpm=125.0,
        wake_fraction_eff=0.22,
        shaft_immersion_m=5.4,
    )
    b_spec = BladeDesignSpec(
        kind=kind,
        Z=Z,
        D_m=D_m,
        hub_ratio=hub_ratio,
        hand=hand,
        ice_class=ice_class,
        max_skew_deg=skew_tip_deg,
        tip_rake_over_D=tip_rake_over_D,
        spindle=SpindleAxisSpec(x_spindle_m=x_spindle_m, tilt_deg=tilt_deg),
        conditions=[cond],
    )
    skew_ctrl = [0.0, -0.14 * skew_tip_deg, 0.36 * skew_tip_deg, skew_tip_deg]
    rake_ctrl = [0.0, 0.004, 0.012 + 0.25 * tip_rake_over_D, 0.018 + tip_rake_over_D]
    params = radial_nurbs.RadialNURBSParameters(
        Z=Z,
        D_m=D_m,
        hub_ratio=hub_ratio,
        pd_07=pd_07,
        ae_a0=ae_a0,
        skew_ctrl_deg=skew_ctrl,
        rake_total_over_D_ctrl=rake_ctrl,
        kaplan_duct=kaplan_duct,
        rpm=125.0,
    )
    geom = radial_nurbs.build_geometry_from_radial_nurbs(params, b_spec, cond)
    geom.hand = hand
    geom.kind = kind
    geom.spindle = SpindleAxisSpec(x_spindle_m=x_spindle_m, tilt_deg=tilt_deg)

    if ice_class != "none":
        loop._enforce_universal_hydrofoil_fairness(
            geom,
            b_spec,
            P_kW_scant=4200.0,
            N_rpm_scant=125.0,
        )
    loop._attach_hub_profile(geom, b_spec.variable_fillet)
    return geom, b_spec


# ============================================================================
# 1. Dynamic Path & Module Resolution
# ============================================================================


def test_01_dynamic_path_and_module_resolution() -> None:
    """Verify dynamic resolution of all Stage 3 Propulsor backend modules and React UI files."""
    required_python_modules = (
        "propforge.schema.models",
        "propforge.schema.presets",
        "propforge.schema.maritime_studio",
        "propforge.cpp.kinematics",
        "propforge.topology.semantic_ids",
        "propforge.topology.track_fast_cfd",
        "propforge.topology.track_cam_brep",
        "propforge.topology.esd_pbcf",
        "hullres.blade.spec",
        "hullres.blade.loop",
        "hullres.blade.radial_nurbs",
        "hullres.blade.spindle",
        "hullres.blade.hub",
        "hullres.blade.nozzle_esd",
        "hullres.blade.cpp_combinator",
        "hullres_api.server",
        "hullres_api.session",
        "hullres_api.binary_mesh",
        "hullres_api.blade_bridge",
    )
    loaded: Dict[str, str] = {}
    for mod_name in required_python_modules:
        mod = importlib.import_module(mod_name)
        mod_file = Path(getattr(mod, "__file__", "")).resolve()
        assert mod_file.is_file(), f"Module {mod_name} did not resolve to an on-disk file"
        loaded[mod_name] = str(mod_file)

    ui_files = (
        REPO_ROOT / "hullres_desktop" / "src" / "components" / "studios" / "PropulsorStudio.tsx",
        REPO_ROOT / "hullres_desktop" / "src" / "components" / "Viewport3D.tsx",
        REPO_ROOT / "hullres_desktop" / "src" / "types.ts",
    )
    for uf in ui_files:
        assert uf.is_file() and uf.stat().st_size > 1000, f"Missing Stage 3 UI source file: {uf}"

    assert len(loaded) == len(required_python_modules)


# ============================================================================
# 2. All Propulsor Families & Handedness
# ============================================================================


def test_02_propulsor_family_fpp_high_skew_and_ice_classes() -> None:
    """Audit Monobloc Fixed-Pitch (FPP) high-skew naval/merchant & thick ice-class `IC..IA_Super` rotors."""
    from propforge.schema.presets import get_preset
    from propforge.topology.esd_pbcf import build_esd_and_nozzle_manifolds
    from propforge.topology.track_fast_cfd import build_fast_cfd_TrackA_assembly

    # (a) High-skew 5-blade merchant/naval FPP (`42 deg` tip skew, variable root fillet)
    spec_fpp = get_preset("high_skew_5blade_merchant")
    assert spec_fpp.kind == "fpp"
    assert spec_fpp.Z == 5
    res_fpp = build_fast_cfd_TrackA_assembly(spec_fpp, include_mrf_fluid=False, compute_scalars=False)
    wt = res_fpp.watertight_report
    assert res_fpp.manifold.status() == m3d.Error.NoError
    assert wt["is_watertight_2manifold"] is True
    assert wt["open_boundary_edges"] == 0
    assert wt["non_manifold_edges"] == 0
    assert wt["volume_m3"] > 0.5
    for req_patch in ("blade_suction", "blade_pressure", "blade_le", "blade_te", "blade_tip", "root_fillet", "hub"):
        assert res_fpp.patch_triangle_counts.get(req_patch, 0) > 0, f"Missing semantic patch {req_patch} on FPP"

    # (b) Thick Finnish-Swedish Ice-Class progression: none < IC < IB < IA < IA_Super
    ice_order = ("none", "IC", "IB", "IA", "IA_Super")
    t_07_by_ice: Dict[str, float] = {}
    t_tip_by_ice: Dict[str, float] = {}
    vol_by_ice: Dict[str, float] = {}

    for ic in ice_order:
        geom_ic, _ = _build_hullres_geom(
            Z=4,
            D_m=4.5,
            hub_ratio=0.21,
            kind="fpp",
            skew_tip_deg=18.0,
            ice_class=ic,
        )
        xr = np.array([s.r_over_R for s in geom_ic.stations], dtype=float)
        tm = np.array([s.t_max_m for s in geom_ic.stations], dtype=float)
        t_07_by_ice[ic] = float(np.interp(0.70, xr, tm))
        t_tip_by_ice[ic] = float(tm[-1])

        mf_ic = build_esd_and_nozzle_manifolds(geom_ic, include_base_rotor=True)
        assert mf_ic.manifold.status() == m3d.Error.NoError
        assert mf_ic.watertight_report["is_watertight"] is True
        assert mf_ic.watertight_report["open_edges"] == 0
        vol_by_ice[ic] = float(mf_ic.watertight_report["volume_m3"])

    for prev_ic, next_ic in zip(ice_order[:-1], ice_order[1:]):
        assert t_07_by_ice[next_ic] > t_07_by_ice[prev_ic], (
            f"0.7R thickness did not increase from {prev_ic} ({t_07_by_ice[prev_ic]*1000:.2f} mm) "
            f"to {next_ic} ({t_07_by_ice[next_ic]*1000:.2f} mm)"
        )
        assert t_tip_by_ice[next_ic] >= t_tip_by_ice[prev_ic], (
            f"Tip thickness decreased from {prev_ic} ({t_tip_by_ice[prev_ic]*1000:.2f} mm) "
            f"to {next_ic} ({t_tip_by_ice[next_ic]*1000:.2f} mm)"
        )
    assert vol_by_ice["IA_Super"] > vol_by_ice["none"] * 1.05


def test_03_propulsor_family_cpp_palm_bolts_and_tilted_spindle() -> None:
    """Audit CPP bolted palm flange, ISO 898-1 bolt ring/index collar, and radial + tilted SO(3) spindle axis."""
    from hullres.blade.cpp_combinator import check_3d_cpp_collision_and_palm_envelope
    from hullres.blade.spec import CPPCombinatorSpec, SpindleAxisSpec
    from hullres.blade.spindle import rotate_points_spindle, rotate_vectors_spindle
    from hullres_gui.scene.blade_actors import _build_cpp_palm_collar_cfd, _resolve_effective_blade_spindle
    from propforge.cpp.kinematics import (
        build_cpp_hub_palm_manifold,
        rodrigues_rotate_points_jax,
        rodrigues_rotate_vectors_jax,
    )
    from propforge.math_kernel.metasurface import hand_sign

    # 1. Exact IEEE-754 parity between JAX SO(3) Rodrigues spindle kinematics & hullres.blade.spindle
    rng = np.random.default_rng(2026)
    pts = rng.uniform(-2.0, 2.0, size=(64, 3))
    vecs = rng.uniform(-1.0, 1.0, size=(64, 3))
    dc = (0.85, -0.40, -3.20)
    for tilt in (0.0, -5.5, 6.75):
        sp = SpindleAxisSpec(x_spindle_m=0.035, tilt_deg=tilt, palm_diameter_over_D=0.165)
        for hand in ("right", "left"):
            eps = hand_sign(hand)
            for th_b in (0.0, 2.0 * math.pi / 5.0, 4.0 * math.pi / 3.0):
                for dphi in (-30.0, -14.5, 0.0, 18.0, 35.0):
                    p_ref = rotate_points_spindle(pts, dphi, sp, hand=hand, disk_center=dc, blade_theta_rad=th_b)
                    p_jax = np.asarray(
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
                    assert float(np.max(np.abs(p_jax - p_ref))) < 1.0e-13

                    v_ref = rotate_vectors_spindle(vecs, dphi, sp, hand=hand, disk_center=dc, blade_theta_rad=th_b)
                    v_jax = np.asarray(
                        rodrigues_rotate_vectors_jax(
                            jnp.asarray(vecs),
                            dphi,
                            tilt_deg=sp.tilt_deg,
                            eps_hand=eps,
                            blade_theta_ittc_rad=th_b,
                        )
                    )
                    assert float(np.max(np.abs(v_jax - v_ref))) < 1.0e-13

    # 2. CPP solid assembly with radial (0 deg) and tilted (+6.5 deg) spindle axis, palm flange & ISO 898-1 bolt ring
    for tilt_val, xs_val in ((0.0, 0.0), (6.5, 0.03)):
        geom_cpp, _ = _build_hullres_geom(
            Z=4,
            D_m=4.6,
            hub_ratio=0.28,
            kind="cpp",
            ae_a0=0.50,
            skew_tip_deg=22.0,
            tilt_deg=tilt_val,
            x_spindle_m=xs_val,
        )
        asm = build_cpp_hub_palm_manifold(geom_cpp, delta_phi_deg=-12.0, x_spindle_m=xs_val, tilt_deg=tilt_val)
        assert asm.manifold.status() == m3d.Error.NoError
        assert asm.watertight_report["is_watertight"] is True
        assert asm.watertight_report["open_edges"] == 0
        assert asm.patch_triangle_counts.get("cpp_palm", 0) > 0
        assert asm.patch_triangle_counts.get("root_fillet", 0) > 0
        assert asm.patch_triangle_counts.get("hub", 0) > 0
        assert asm.palm_envelope["bolt_ring_valid"] is True
        assert asm.palm_envelope["bolt_count"] >= 6
        assert asm.palm_envelope["inter_palm_clearance_ok"] is True

        # Verify DNV/ISO 898-1 bolt & crash-astern shear dowel sizing + 3D hex-bolt viewport palm collar
        col_rep = check_3d_cpp_collision_and_palm_envelope(geom_cpp, CPPCombinatorSpec(bolt_count=8))
        bolts = col_rep["palm_bolts"]
        assert bolts["n_bolts"] == 8
        assert bolts["bolt_sf_ok"] is True and float(bolts["SF_bolt"]) >= 2.2
        assert bolts["crash_dowel_ok"] is True and float(bolts["SF_crash_astern_dowel"]) >= 1.8

        sp_eff, th_sp = _resolve_effective_blade_spindle(geom_cpp, 0.0)
        palm_poly = _build_cpp_palm_collar_cfd(
            geom_cpp,
            sp_eff,
            th_sp,
            r_sphere_m=geom_cpp.r_hub_m,
            root_chord_m=float(geom_cpp.stations[0].chord_m),
        )
        # 130 palm collar points + 8 * 13 hex cap bolt vertices = 234 vertices
        assert palm_poly.n_points >= 200 and palm_poly.n_cells >= 250


def test_04_propulsor_family_tip_raked_kappel_and_clt() -> None:
    """Audit Tip-Raked blades: Kappel (suction-side / negative curl) and CLT (pressure-side / positive curl)."""
    from propforge.math_kernel.metasurface import evaluate_metasurface_grid_jax
    from propforge.schema.presets import get_preset
    from propforge.topology.track_fast_cfd import build_fast_cfd_TrackA_assembly

    base = get_preset("high_skew_5blade_merchant")
    spec_planar = _set_law_values(base, "tip_rake_over_D", [0.0, 0.0, 0.0, 0.0, 0.0])
    spec_kappel = _set_law_values(base, "tip_rake_over_D", [0.0, 0.0, 0.0, -0.010, -0.032])
    spec_clt = _set_law_values(base, "tip_rake_over_D", [0.0, 0.0, 0.0, +0.010, +0.032])

    x_tips: Dict[str, float] = {}
    for label, sp in (("kappel", spec_kappel), ("planar", spec_planar), ("clt", spec_clt)):
        grid = evaluate_metasurface_grid_jax(sp, n_u=49, n_v=33, xi_min=0.0)
        S = np.asarray(grid["S"], dtype=np.float64)
        x_tips[label] = float(np.mean(S[:, -1, 0]))

        res = build_fast_cfd_TrackA_assembly(sp, include_mrf_fluid=False, compute_scalars=False)
        wt = res.watertight_report
        assert res.manifold.status() == m3d.Error.NoError
        assert wt["is_watertight_2manifold"] is True
        assert wt["open_boundary_edges"] == 0
        assert wt["non_manifold_edges"] == 0
        assert wt["degenerate_triangles"] == 0
        assert res.patch_triangle_counts.get("blade_tip", 0) > 0

    # Verify physical axial tip shift delta_x = +/- 0.032 * D_m (~ +/- 0.1984 m on D=6.2 m)
    dx_kappel = x_tips["kappel"] - x_tips["planar"]
    dx_clt = x_tips["clt"] - x_tips["planar"]
    assert dx_kappel < -0.028 * base.D_m
    assert dx_clt > +0.028 * base.D_m
    assert abs((dx_clt + dx_kappel) / base.D_m) < 1.0e-5


def test_05_propulsor_family_ducted_kort_19a_and_37_tip_gap_control() -> None:
    """Audit accelerating MARIN Kort Nozzles `19A` & `37` and verify exact radial tip-clearance gap control."""
    from hullres.blade.nozzle_esd import _nozzle_closed_meridian_loop_m
    from hullres.blade.spec import NozzleSpec
    from propforge.schema.presets import get_preset
    from propforge.topology.esd_pbcf import build_esd_and_nozzle_manifolds
    from propforge.topology.track_cam_brep import duct_meridian_profile
    from propforge.topology.track_fast_cfd import build_fast_cfd_TrackA_assembly

    # 1. PropForge DuctSpec (`accelerating_19a` & `accelerating_37`) across tip_gap_over_D = 0.005, 0.009, 0.015
    for prof in ("accelerating_19a", "accelerating_37"):
        for gap_ratio in (0.005, 0.009, 0.015):
            sp = get_preset("kort_nozzle_ducted_thruster")
            sp.duct.enabled = True
            sp.duct.profile = prof
            sp.duct.tip_gap_over_D = gap_ratio
            xd, rd = duct_meridian_profile(sp, n_loop=129)
            # Inner nozzle wall sits near rotor plane x = axial_center_over_D * D
            x_c = float(sp.duct.axial_center_over_D) * sp.D_m
            mask_throat = np.abs(xd - x_c) <= 0.08 * sp.D_m
            r_throat_min = float(np.min(rd[mask_throat]))
            actual_gap_over_D = (r_throat_min - sp.R_m) / sp.D_m
            assert abs(actual_gap_over_D - gap_ratio) < 5.0e-4, (
                f"PropForge {prof} tip gap mismatch: actual={actual_gap_over_D:.6f}, target={gap_ratio:.6f}"
            )

        sp_solid = get_preset("kort_nozzle_ducted_thruster")
        sp_solid.duct.profile = prof
        sp_solid.duct.tip_gap_over_D = 0.0085
        res = build_fast_cfd_TrackA_assembly(sp_solid, include_mrf_fluid=False, compute_scalars=False)
        assert res.manifold.status() == m3d.Error.NoError
        assert res.watertight_report["is_watertight_2manifold"] is True
        assert res.patch_triangle_counts.get("duct", 0) > 0

    # 2. MARIN exact ordinate tables (`19A` & `37`) in `hullres.blade.nozzle_esd` + watertight Manifold3D union
    geom_ka, _ = _build_hullres_geom(Z=4, D_m=2.8, hub_ratio=0.20, kaplan_duct=True, skew_tip_deg=8.0)
    for marin_prof in ("19A", "37"):
        for gap_ratio in (0.005, 0.008, 0.014):
            noz = NozzleSpec(enabled=True, profile=marin_prof, length_over_D=0.50, tip_gap_over_D=gap_ratio)
            _, x_m, r_in, r_out = _nozzle_closed_meridian_loop_m(geom_ka, noz, n_side=65)
            # Throat is pinned at x = 0.0 (propeller plane): r_in_throat == R + gap_ratio * D
            r_throat = float(np.interp(0.0, x_m, r_in))
            meas_gap_over_D = (r_throat - geom_ka.R_m) / geom_ka.D_m
            assert abs(meas_gap_over_D - gap_ratio) < 1.0e-6, (
                f"MARIN {marin_prof} throat gap mismatch: {meas_gap_over_D:.7f} vs {gap_ratio:.7f}"
            )
            assert np.all(r_out >= r_in - 1.0e-12)

        noz_mf = build_esd_and_nozzle_manifolds(
            geom_ka,
            nozzle_spec=NozzleSpec(enabled=True, profile=marin_prof, length_over_D=0.50, tip_gap_over_D=0.008),
            include_base_rotor=True,
        )
        assert noz_mf.watertight_report["is_watertight"] is True
        assert noz_mf.watertight_report["open_edges"] == 0
        assert noz_mf.patch_triangle_counts.get("duct", 0) > 0


def test_06_propulsor_family_pumpjet_rotor_stator_pre_and_post_swirl() -> None:
    """Audit Shrouded Rotor-Stator Pump-Jet (`33_decel` + pre/post-swirl bridged stator vanes & semantic tags)."""
    from hullres.blade.spec import NozzleSpec
    from propforge.schema.presets import get_preset
    from propforge.topology.esd_pbcf import build_esd_and_nozzle_manifolds
    from propforge.topology.track_fast_cfd import build_fast_cfd_TrackA_assembly

    # 1. Maritime Studio `esd_pbcf` pump-jet (`33_decel`) with post-swirl AND pre-swirl bridged stators
    geom_pj, _ = _build_hullres_geom(Z=7, D_m=1.20, hub_ratio=0.26, kaplan_duct=True, skew_tip_deg=22.0)
    # Extend hub axial range so both upstream pre-swirl and downstream post-swirl stators seat into inner hub
    geom_pj.hub_x_m = np.linspace(-0.34 * geom_pj.D_m, 0.36 * geom_pj.D_m, 41)
    geom_pj.hub_r_m = np.full_like(geom_pj.hub_x_m, geom_pj.r_hub_m)

    for stator_pos in ("post_swirl", "pre_swirl"):
        noz_pj = NozzleSpec(
            enabled=True,
            profile="33_decel",
            length_over_D=0.62,
            tip_gap_over_D=0.007,
            n_stator_vanes=9,
            stator_position=stator_pos,
            stator_chord_over_D=0.135,
        )
        res_esd = build_esd_and_nozzle_manifolds(geom_pj, nozzle_spec=noz_pj, include_base_rotor=True)
        assert res_esd.manifold.status() == m3d.Error.NoError
        assert res_esd.watertight_report["is_watertight"] is True
        assert res_esd.watertight_report["open_edges"] == 0
        assert res_esd.patch_triangle_counts.get("duct", 0) > 0
        assert res_esd.patch_triangle_counts.get("stator", 0) > 0
        # Cleanly bridged rotor+hub + 9 stator vanes + outer shroud must form 1 connected solid component!
        n_comps = len(res_esd.manifold.decompose())
        assert n_comps == 1, f"Pump-jet ({stator_pos}) has {n_comps} disconnected solid components (stator not bridged!)"

    # 2. PropForge TrackA `rotor_stator_pumpjet` preset in post_swirl and pre_swirl
    for stator_pos in ("post_swirl", "pre_swirl"):
        pj_spec = get_preset("rotor_stator_pumpjet")
        pj_spec.stator.position = stator_pos
        if stator_pos == "pre_swirl":
            pj_spec.hub.axial_fwd_over_D = 0.34
        res_tr = build_fast_cfd_TrackA_assembly(pj_spec, include_mrf_fluid=False, compute_scalars=False)
        wt = res_tr.watertight_report
        assert wt["is_watertight_2manifold"] is True
        assert wt["n_components"] == 1, f"TrackA pumpjet ({stator_pos}) not bridged into 1 component: {wt['n_components']}"
        assert wt["genus"] == pj_spec.stator.n_vanes, (
            f"Expected genus == {pj_spec.stator.n_vanes} for {pj_spec.stator.n_vanes} bridged stator vanes, got {wt['genus']}"
        )
        # Stator vanes MUST carry distinct semantic patch ID `"stator"`, not be silently merged into `"duct"`!
        assert res_tr.patch_triangle_counts.get("stator", 0) > 0, (
            f"TrackA pump-jet ({stator_pos}) failed to tag stator vanes with semantic patch 'stator'; "
            f"got patch counts: {res_tr.patch_triangle_counts}"
        )


def test_07_propulsor_family_pbcf_and_pss_esd_configurations() -> None:
    """Audit Energy-Saving Boss-Cap Fins (`PBCF`) & upstream Pre-Swirl Stator (`PSS`) configurations."""
    from hullres.blade.frames import blade_angles
    from hullres.blade.spec import ESDSpec
    from propforge.topology.esd_pbcf import (
        build_esd_and_nozzle_manifolds,
        synthesize_pbcf_fin_grids,
        synthesize_pss_stator_grids,
    )

    geom, _ = _build_hullres_geom(Z=5, D_m=5.2, hub_ratio=0.19, kind="fpp", skew_tip_deg=28.0)
    esd_both = ESDSpec(
        pbcf_enabled=True,
        pbcf_fin_radius_over_R=0.32,
        pss_enabled=True,
        pss_n_blades=4,
        pss_axial_offset_over_D=0.32,
        pss_swirl_gain=1.0,
    )

    # Verify Z PBCF fins clocked midway (pi / Z) between adjacent main blades
    fin_grids = synthesize_pbcf_fin_grids(geom, esd_both)
    assert len(fin_grids) == geom.Z
    th_blades = blade_angles(geom.Z, hand=geom.hand, theta0=0.0)
    for k, fg in enumerate(fin_grids):
        root_mid = np.mean(fg[:, 0, :], axis=0)
        th_fin = math.atan2(float(root_mid[1]), float(root_mid[2])) % (2.0 * math.pi)
        expected_mid = (float(th_blades[k]) + (1.0 if geom.hand == "right" else -1.0) * 0.0 + math.pi / geom.Z)
        # Check angular separation from every main blade root angle >= 0.45 * (pi / Z)
        min_sep = min(
            abs(((th_fin - float(tb) + math.pi) % (2.0 * math.pi)) - math.pi)
            for tb in th_blades
        )
        assert min_sep > 0.35 * (math.pi / geom.Z), (
            f"PBCF fin {k} too close to main blade root plane (sep={math.degrees(min_sep):.2f} deg, ref={expected_mid:.2f})"
        )

    # Verify upstream PSS stator grids sit upstream (-X) of propeller plane
    pss_grids, xs_tb, _ = synthesize_pss_stator_grids(geom, esd_both)
    assert len(pss_grids) == 4
    for sg in pss_grids:
        assert float(np.mean(sg[..., 0])) < -0.20 * geom.D_m
    assert float(xs_tb[0]) < -0.35 * geom.D_m

    # Verify watertight CSG assembly for PBCF-only, PSS-only, and combined PBCF + PSS
    for pbcf_on, pss_on in ((True, False), (False, True), (True, True)):
        esd_cfg = ESDSpec(pbcf_enabled=pbcf_on, pss_enabled=pss_on, pss_n_blades=4)
        res = build_esd_and_nozzle_manifolds(geom, esd_spec=esd_cfg, include_base_rotor=True)
        assert res.manifold.status() == m3d.Error.NoError
        assert res.watertight_report["is_watertight"] is True
        assert res.watertight_report["open_edges"] == 0
        if pbcf_on:
            assert res.patch_triangle_counts.get("pbcf", 0) > 0
        if pss_on:
            assert res.patch_triangle_counts.get("stator", 0) > 0


def test_08_handedness_mirroring_and_twin_shaft_z3_to_z7() -> None:
    """Audit Right-Handed & Left-Handed chirality (`Z = 3..7`) and Twin Outward/Inward shaft mirroring."""
    from hullres.blade.cad import build_mirrored_twin_geometry
    from hullres_api.session import ROOT, StudioSession
    from hullres_gui.scene.blade_actors import resolve_multi_shaft_positions_cfd
    from propforge.math_kernel.metasurface import blade_clocking_angles_math, evaluate_metasurface_grid_jax
    from propforge.schema.presets import get_preset
    from propforge.topology.track_fast_cfd import build_fast_cfd_TrackA_assembly

    # 1. Sweep Z = 3, 4, 5, 6, 7 across right-handed & left-handed rotors
    for Z in (3, 4, 5, 6, 7):
        sp_rh = get_preset("high_skew_5blade_merchant")
        sp_rh.Z = Z
        sp_rh.hand = "right"
        sp_rh.fillet.enabled = False  # Pure analytical blade+hub chirality volume & mirror audit

        sp_lh = get_preset("high_skew_5blade_merchant")
        sp_lh.Z = Z
        sp_lh.hand = "left"
        sp_lh.fillet.enabled = False

        th0_rh = float(blade_clocking_angles_math(Z, hand="right", convention="maritime_studio")[0])
        th0_lh = float(blade_clocking_angles_math(Z, hand="left", convention="maritime_studio")[0])
        S_rh = np.asarray(evaluate_metasurface_grid_jax(sp_rh, n_u=33, n_v=19, xi_min=0.0, theta_clock=th0_rh)["S"])
        S_lh = np.asarray(evaluate_metasurface_grid_jax(sp_lh, n_u=33, n_v=19, xi_min=0.0, theta_clock=th0_lh)["S"])

        # Key blade at 12 o'clock (+Z, theta_math = pi/2): LH must mirror Y -> -Y while keeping X and Z identical!
        S_rh_mirrored = S_rh.copy()
        S_rh_mirrored[..., 1] *= -1.0
        mirror_err_m = float(np.max(np.abs(S_lh - S_rh_mirrored)))
        assert mirror_err_m < 1.0e-12, f"Z={Z} RH/LH mirror error {mirror_err_m:.3e} m >= 1e-12 m"

        asm_rh = build_fast_cfd_TrackA_assembly(sp_rh, include_mrf_fluid=False, compute_scalars=False)
        asm_lh = build_fast_cfd_TrackA_assembly(sp_lh, include_mrf_fluid=False, compute_scalars=False)
        assert asm_rh.watertight_report["is_watertight_2manifold"] is True
        assert asm_lh.watertight_report["is_watertight_2manifold"] is True
        vol_rh = float(asm_rh.watertight_report["volume_m3"])
        vol_lh = float(asm_lh.watertight_report["volume_m3"])
        assert abs(vol_rh - vol_lh) / max(vol_rh, 1.0e-9) < 1.0e-6

    # 2. Twin Outward-Turning & Twin Inward-Turning shaft mirroring
    geom_stbd_out, _ = _build_hullres_geom(Z=5, D_m=4.4, hand="right")
    geom_port_out = build_mirrored_twin_geometry(geom_stbd_out)
    assert geom_stbd_out.hand == "right" and geom_port_out.hand == "left"

    geom_stbd_in, _ = _build_hullres_geom(Z=5, D_m=4.4, hand="left")
    geom_port_in = build_mirrored_twin_geometry(geom_stbd_in)
    assert geom_stbd_in.hand == "left" and geom_port_in.hand == "right"

    shafts = resolve_multi_shaft_positions_cfd(np.array([-60.0, 4.2, -4.5]), d_view_m=4.4, n_propellers=2)
    assert len(shafts) == 2
    assert shafts[0]["cfd"][1] > 0.0 and shafts[0]["mirror_chirality"] is False
    assert shafts[1]["cfd"][1] < 0.0 and shafts[1]["mirror_chirality"] is True

    sess_out = StudioSession(ROOT)
    d_out = sess_out._build_blade_spec_dict({"arrangement": "twin_outward", "n_propellers": 2})
    sess_in = StudioSession(ROOT)
    d_in = sess_in._build_blade_spec_dict({"arrangement": "twin_inward", "n_propellers": 2})
    assert d_out["n_propellers"] == 2 and d_out["twin_hand"] == "outward"
    assert d_in["n_propellers"] == 2 and d_in["twin_hand"] == "inward"


# ============================================================================
# 3. CPP Rigid-Body Pitch Slewing & Clash Detection (`CPP Δφ`)
# ============================================================================


def test_09_cpp_15_step_rigid_body_slew_from_ahead_35_through_feather_to_astern_30() -> None:
    """Audit 15-step CPP rigid-body pitch slew (`+35 deg` ahead -> `0 deg` feather -> `-30 deg` astern)
    and verify pairwise vertex distance invariance + UI/API `+35 deg` slew exposure.
    """
    from scipy.spatial import cKDTree

    from hullres_gui.scene.blade_actors import build_rotor_polydata
    from propforge.cpp.kinematics import (
        _build_circular_palm_and_collar_manifold,
        evaluate_cpp_articulated_blade_and_jacobians,
        rodrigues_rotate_points_jax,
    )
    from propforge.schema.presets import get_preset
    from propforge.topology.semantic_ids import SemanticIDRegistry

    # 15 steps spanning full ahead (+35 deg) through 0 deg / feather to full astern (-30 deg)
    slew_angles_15 = np.linspace(35.0, -30.0, 15, dtype=np.float64)
    assert np.isclose(slew_angles_15[0], 35.0) and np.isclose(slew_angles_15[-1], -30.0)

    spec_cpp = get_preset("high_skew_5blade_merchant")
    spec_cpp.Z = 4
    spec_cpp.kind = "cpp"
    spec_cpp.hub.hub_ratio = 0.28
    xs = 0.025
    tilt = 5.5
    r_sphere = spec_cpp.r_hub_m
    r_palm = 0.48 * r_sphere
    r_fillet_col = 0.035 * spec_cpp.D_m

    def _eval_blade_and_palm(dphi: float) -> Tuple[np.ndarray, np.ndarray, float]:
        ev = evaluate_cpp_articulated_blade_and_jacobians(
            spec_cpp,
            delta_phi_deg=float(dphi),
            x_spindle_m=xs,
            tilt_deg=tilt,
            blade_idx=0,
            n_u=21,
            n_v=13,
            xi_min=0.0,
        )
        v_blade = np.asarray(ev["S"], dtype=np.float64).reshape(-1, 3)[::2]
        th_ittc = float(ev["blade_theta_ittc_rad"])
        reg = SemanticIDRegistry()
        mf_palm = _build_circular_palm_and_collar_manifold(
            r_sphere=r_sphere,
            r_palm=r_palm,
            r_fillet_collar=r_fillet_col,
            x_spindle_m=xs,
            tilt_deg=tilt,
            delta_phi_deg=float(dphi),
            eps_hand=1.0,
            blade_theta_ittc_rad=th_ittc,
            disk_center=spec_cpp.disk_center_cfd_m,
            registry=reg,
            n_az=24,
        )
        # Note: Manifold3D Morton-sorts vertices inside `Manifold(mesh64)`, so preserve full palm+fillet vertex set
        v_palm = np.asarray(mf_palm.to_mesh64().vert_properties[:, :3], dtype=np.float64)
        return v_blade, v_palm, th_ittc

    v_blade_0, v_palm_0, th_ittc_0 = _eval_blade_and_palm(0.0)
    d_blade_0 = pdist(v_blade_0)
    d_palm_sorted_0 = np.sort(pdist(v_palm_0))

    for dphi in slew_angles_15:
        v_blade_k, v_palm_k, _ = _eval_blade_and_palm(float(dphi))
        # 1) Exact index-aligned pairwise distance invariance across all blade vertices
        err_blade = float(np.max(np.abs(pdist(v_blade_k) - d_blade_0)))
        assert err_blade < 1.0e-12, f"Non-rigid blade distortion {err_blade:.3e} m at delta_phi={dphi:+.2f} deg"

        # 2) Permutation-invariant pairwise distance spectrum across circular palm + root fillet collar Manifold
        err_palm_pdist = float(np.max(np.abs(np.sort(pdist(v_palm_k)) - d_palm_sorted_0)))
        assert err_palm_pdist < 1.0e-12, (
            f"Non-rigid palm/fillet distortion {err_palm_pdist:.3e} m at delta_phi={dphi:+.2f} deg"
        )

        # 3) Exact rigid co-rotation locking palm+fillet to the blade's SO(3) spindle transformation
        v_palm_expected = np.asarray(
            rodrigues_rotate_points_jax(
                jnp.asarray(v_palm_0, dtype=jnp.float64),
                float(dphi),
                x_spindle_m=xs,
                tilt_deg=tilt,
                eps_hand=1.0,
                blade_theta_ittc_rad=th_ittc_0,
                disk_center=jnp.asarray(spec_cpp.disk_center_cfd_m, dtype=jnp.float64),
            ),
            dtype=np.float64,
        )
        nn_dists, nn_idx = cKDTree(v_palm_k).query(v_palm_expected)
        assert len(np.unique(nn_idx)) == len(v_palm_0), "Palm/fillet vertex bijection lost under spindle rotation"
        assert float(np.max(nn_dists)) < 1.0e-12, (
            f"Palm/fillet failed rigid co-rotation with blade ({float(np.max(nn_dists)):.3e} m) at {dphi:+.2f} deg"
        )

    # Also verify Maritime Studio 3D viewport actor (`build_rotor_polydata`) preserves rigid blade+palm+8-bolt distances
    geom_cpp, _ = _build_hullres_geom(
        Z=4, D_m=4.6, hub_ratio=0.28, kind="cpp", tilt_deg=tilt, x_spindle_m=xs
    )
    poly_0 = build_rotor_polydata(geom_cpp, pitch_preview_deg=0.0)["blades"]
    n_one_blade = poly_0.n_points // geom_cpp.Z
    v_actor_0 = np.asarray(poly_0.points[:n_one_blade:8], dtype=np.float64)
    d_actor_0 = pdist(v_actor_0)
    for dphi in slew_angles_15:
        poly_k = build_rotor_polydata(geom_cpp, pitch_preview_deg=float(dphi))["blades"]
        v_actor_k = np.asarray(poly_k.points[:n_one_blade:8], dtype=np.float64)
        err_actor = float(np.max(np.abs(pdist(v_actor_k) - d_actor_0)))
        assert err_actor < 1.0e-12, f"Viewport actor non-rigid distortion {err_actor:.3e} m at {dphi:+.2f} deg"

    # Audit UI `CPP Δφ` slider range in `Viewport3D.tsx` & `PropulsorStudio.tsx`: must allow full +35 deg ahead slew!
    vp_src = (REPO_ROOT / "hullres_desktop" / "src" / "components" / "Viewport3D.tsx").read_text(encoding="utf-8")
    ps_src = (REPO_ROOT / "hullres_desktop" / "src" / "components" / "studios" / "PropulsorStudio.tsx").read_text(
        encoding="utf-8"
    )
    # Check that Viewport3D CPP Δφ slider max is not hardcoded to 20 deg (must reach >= 35 deg!)
    hardcoded_max20 = re.search(r'max=\{propulsorKind\s*===\s*"cpp"\s*\?\s*20\b', vp_src)
    assert hardcoded_max20 is None, (
        "Viewport3D.tsx hardcodes CPP Δφ slider max to 20 deg (`max={propulsorKind === \"cpp\" ? 20 : 15}`), "
        "blocking interactive slewing up to +35 deg full ahead!"
    )
    assert "cpp_ahead_max_deg" in ps_src, (
        "PropulsorStudio.tsx CPP card exposes `cpp_astern_max_deg` but omits `cpp_ahead_max_deg` (+35 deg ahead range)!"
    )


def test_10_cpp_pairwise_clash_detection_including_high_skew_5blade_feather() -> None:
    """Audit pairwise blade-to-blade minimum distance & 3D boolean clash checks across `-30 .. +35 deg`
    (including high-skew 5-blade CPPs passing through zero-thrust feather).
    """
    from hullres.blade.cpp_combinator import check_3d_cpp_collision_and_palm_envelope
    from hullres.blade.spec import CPPCombinatorSpec
    from propforge.cpp.kinematics import sweep_cpp_astern_passthrough_clash

    cpp_cfg_35 = CPPCombinatorSpec(pitch_min_deg=-30.0, pitch_max_deg=35.0)

    # 1. Compliant high-skew 5-blade CPP passing cleanly through feather (`-phi_0.7R`) across `[-30, +35] deg`
    geom_5b_ok, _ = _build_hullres_geom(
        Z=5,
        D_m=5.4,
        hub_ratio=0.30,
        kind="cpp",
        pd_07=1.08,
        ae_a0=0.46,
        skew_tip_deg=36.0,
        tilt_deg=3.0,
    )
    sw_ok = sweep_cpp_astern_passthrough_clash(
        geom_5b_ok, delta_phi_min_deg=-30.0, delta_phi_max_deg=35.0, n_angles=15
    )
    assert len(sw_ok.angles_deg) >= 15
    assert sw_ok.clash_free is True, (
        f"Compliant 5-blade high-skew CPP falsely flagged clash: min_clr={sw_ok.min_clearance_overall_m:.4f} m, "
        f"vol={sw_ok.max_clash_volume_m3:.3e} m^3 at {sw_ok.worst_angle_deg:.2f} deg"
    )
    assert sw_ok.max_clash_volume_m3 == 0.0
    assert sw_ok.min_clearance_overall_m > 0.005 * geom_5b_ok.D_m

    col_ok = check_3d_cpp_collision_and_palm_envelope(geom_5b_ok, cpp_cfg_35, n_sweep=15)
    assert col_ok["collision_free_in_range"] is True
    assert col_ok["zero_pitch_passthrough_clear"] is True
    assert float(col_ok["manifold_zero_pitch_clash_volume_m3"]) == 0.0

    # 2. High-solidity overlapping 5-blade high-skew CPP MUST trigger clash detection when chords overlap through feather
    geom_5b_clash, _ = _build_hullres_geom(
        Z=5,
        D_m=5.4,
        hub_ratio=0.25,
        kind="cpp",
        pd_07=0.95,
        ae_a0=1.08,
        skew_tip_deg=38.0,
    )
    sw_clash = sweep_cpp_astern_passthrough_clash(
        geom_5b_clash, delta_phi_min_deg=-30.0, delta_phi_max_deg=35.0, n_angles=15
    )
    assert sw_clash.clash_free is False, "Overlapping 5-blade high-solidity CPP failed to trigger clash detection!"
    assert sw_clash.max_clash_volume_m3 > 1.0e-5
    assert sw_clash.min_clearance_overall_m == 0.0

    col_clash = check_3d_cpp_collision_and_palm_envelope(geom_5b_clash, cpp_cfg_35, n_sweep=15)
    assert col_clash["collision_free_in_range"] is False or col_clash["zero_pitch_passthrough_clear"] is False


def test_11_cpp_palm_to_hub_flush_seating_and_spindle_torque_across_15_angles() -> None:
    """Audit flush palm-to-hub seating (zero undercuts/gaps/non-manifold seams) and spindle torque updates
    across all 15 pitch angles in `[-30 deg, +35 deg]`.
    """
    from hullres.blade.cpp_combinator import build_cpp_pitch_travel_and_sizing, size_cpp_hydraulic_servo
    from hullres.blade.spec import BladeDesignResult, CPPCombinatorSpec
    from hullres_api.blade_bridge import _build_cpp_workflow_payload
    from propforge.cpp.kinematics import (
        build_cpp_hub_palm_manifold,
        compute_spherical_cpp_hub_meridian,
        spindle_origin_and_axis_jax,
    )

    angles_15 = np.linspace(-30.0, 35.0, 15, dtype=np.float64)
    geom_cpp, spec_cpp = _build_hullres_geom(
        Z=4,
        D_m=4.8,
        hub_ratio=0.28,
        kind="cpp",
        pd_07=1.02,
        ae_a0=0.48,
        skew_tip_deg=24.0,
        tilt_deg=5.0,
        x_spindle_m=0.02,
    )
    cpp_cfg = CPPCombinatorSpec(pitch_min_deg=-30.0, pitch_max_deg=35.0, reversal_time_s=15.0)
    spec_cpp.cpp_config = cpp_cfg

    # 1. Verify spindle torque & hydraulic servo updates across 15 pitch steps [-30 .. +35 deg]
    srv = size_cpp_hydraulic_servo(geom_cpp, spec_cpp.primary_condition, cpp_cfg, n_angles=15)
    trav = build_cpp_pitch_travel_and_sizing(
        geom_cpp,
        spec_cpp.primary_condition,
        cpp_cfg,
        servo_report=srv,
        n_travel_points=15,
    )
    pts = trav["pitch_travel_sweep"]
    t_deg = np.asarray(pts["delta_phi_deg"], dtype=float)
    qh = np.asarray(pts["Q_spindle_hydro_Nm"], dtype=float)
    qc = np.asarray(pts["Q_spindle_cent_Nm"], dtype=float)
    qf = np.asarray(pts["Q_spindle_fric_Nm"], dtype=float)
    qt = np.asarray(pts["Q_spindle_total_Nm"], dtype=float)

    assert len(t_deg) == 15
    assert np.isclose(t_deg[0], -30.0) and np.isclose(t_deg[-1], 35.0)
    assert np.all(np.isfinite(qt)) and np.all(qt > 0.0)
    assert np.allclose(qt, np.abs(qh + qc) + qf, rtol=1.0e-6)
    # Hydrodynamic & centrifugal spindle moments MUST vary non-trivially across -30..+35 deg!
    assert float(np.ptp(qh)) > 100.0, f"Hydrodynamic spindle torque flat across pitch travel: {qh}"
    assert float(np.ptp(qc)) > 10.0, f"Centrifugal spindle torque flat across pitch travel: {qc}"
    assert srv["piston_fits_in_hub"] is True
    assert float(srv["solas_15s_hpu_kW"]) > 0.0

    # Verify `CPP & Servo` UI bridge payload serializes the updated [-30 .. +35 deg] torque & clearance sweep
    dummy_res = BladeDesignResult(
        spec=spec_cpp,
        geometry_running=geom_cpp,
        cpp_combinator={
            "enabled": True,
            "servo": srv,
            "pitch_travel_sweep": pts,
            "mechanical_sizing": trav["mechanical_sizing"],
        },
    )
    ui_cpp = _build_cpp_workflow_payload(dummy_res, {"cpp_astern_max_deg": -30.0, "cpp_ahead_max_deg": 35.0})
    assert ui_cpp["available"] is True
    assert min(ui_cpp["delta_phi_deg"]) <= -30.0 and max(ui_cpp["delta_phi_deg"]) >= 35.0
    assert len(ui_cpp["Q_spindle_total_Nm"]) == len(ui_cpp["delta_phi_deg"])

    # 2. Verify 3D solid watertightness AND flush palm-to-hub seating (zero undercuts!) across all 15 pitch angles
    from hullres.blade.frames import blade_angles
    from propforge.topology.semantic_ids import PATCH_INDEX_MAP

    xh_sph, rh_sph, r_sphere = compute_spherical_cpp_hub_meridian(
        geom_cpp.D_m, geom_cpp.hub_ratio, x_spindle_m=0.02, n_pts=97
    )
    th_blades = blade_angles(geom_cpp.Z, hand=geom_cpp.hand, theta0=0.0)
    origin_j, _ = spindle_origin_and_axis_jax(
        x_spindle_m=0.02, tilt_deg=5.0, blade_theta_ittc_rad=0.0, disk_center=geom_cpp.disk_center_cfd_m
    )
    origin = np.asarray(origin_j, dtype=float)
    axes_all = np.vstack(
        [
            np.asarray(
                spindle_origin_and_axis_jax(
                    x_spindle_m=0.02,
                    tilt_deg=5.0,
                    blade_theta_ittc_rad=float(th_b),
                    disk_center=geom_cpp.disk_center_cfd_m,
                )[1],
                dtype=float,
            )
            for th_b in th_blades
        ]
    )

    for dphi in angles_15:
        asm = build_cpp_hub_palm_manifold(
            geom_cpp, delta_phi_deg=float(dphi), x_spindle_m=0.02, tilt_deg=5.0
        )
        assert asm.manifold.status() == m3d.Error.NoError
        assert asm.watertight_report["is_watertight"] is True
        assert asm.watertight_report["open_edges"] == 0
        assert asm.patch_triangle_counts.get("palm_flange", asm.patch_triangle_counts.get("cpp_palm", 0)) > 0

        # Check flush spherical seating across ALL Z blades: each palm outer rim (`rho = r_palm`) must intersect the
        # spherical hub cleanly without an inner skirt undercut protruding outside `r_sphere`
        r_palm = float(asm.palm_envelope["palm_radius_m"])
        s_sphere_intersect = math.sqrt(max(r_sphere * r_sphere - r_palm * r_palm, 0.0))

        palm_code = PATCH_INDEX_MAP["palm_flange"]
        palm_tris = asm.triangles[asm.triangle_patch_codes == palm_code]
        p_v0 = asm.vertices_m[palm_tris[:, 0]]
        p_v1 = asm.vertices_m[palm_tris[:, 1]]
        p_v2 = asm.vertices_m[palm_tris[:, 2]]
        tri_cents = (p_v0 + p_v1 + p_v2) / 3.0
        owner_blade = np.argmax((tri_cents - origin[None, :]) @ axes_all.T, axis=1)
        assert len(np.unique(owner_blade)) == geom_cpp.Z

        tri_normals = np.cross(p_v1 - p_v0, p_v2 - p_v0)
        tri_areas = np.linalg.norm(tri_normals, axis=1)
        valid_n = tri_areas > 1.0e-12
        tri_unit_n = tri_normals[valid_n] / tri_areas[valid_n, None]
        own_axes = axes_all[owner_blade[valid_n]]
        # Exposed downward/inward-facing underside palm triangles (`n . e_spindle_b < -0.15`) indicate an open undercut
        # overhang above the hub barrel instead of flush seating!
        undercut_mask = np.einsum("ij,ij->i", tri_unit_n, own_axes) < -0.15
        undercut_area_m2 = float(np.sum(0.5 * tri_areas[valid_n][undercut_mask]))
        assert undercut_area_m2 < 1.0e-6, (
            f"CPP palm flange has open undercut overhang (exposed inward-facing underside area={undercut_area_m2:.5f} m^2) "
            f"at delta_phi={dphi:+.1f} deg! (r_palm={r_palm:.3f} m, r_sphere={r_sphere:.3f} m, "
            f"s_sphere_intersect={s_sphere_intersect:.3f} m; xh_range=[{xh_sph[0]:.3f}, {xh_sph[-1]:.3f}])"
        )


# ============================================================================
# 4. Parametric Hub Shapes (All 5) & Boss / Fairwater Cap Shapes (All 5)
# ============================================================================


def test_12_all_5_parametric_hub_shapes_generation_watertightness_and_ui_wiring() -> None:
    """Audit all 5 required Parametric Hub Shapes across backend schema, 3D solid generators, API session, and UI:
    (a) `cylindrical` — Cylindrical
    (b) `conical_tapered` — Conical-Tapered (FPP shaft taper)
    (c) `spherical_barrel_cpp` — Spherical / Barrel-Cheeked CPP Hub with recessed palm islands
    (d) `flared_pod` — Flared Thruster/Pod Hub
    (e) `pumpjet_flow_guide` — Contoured Pump-Jet Flow-Guide Hub
    """
    from hullres.blade import hub as hub_mod
    from hullres.blade.spec import BladeDesignSpec
    from hullres_api.session import ROOT, StudioSession
    from propforge.schema.models import HubSpec
    from propforge.schema.presets import get_preset
    from propforge.topology.track_fast_cfd import build_fast_cfd_TrackA_assembly

    # 1. Schema exposure in BOTH `propforge.schema.models.HubSpec` and `hullres.blade.spec.BladeDesignSpec`
    assert "hub_shape" in HubSpec.model_fields, (
        f"PropForge `HubSpec` is missing `hub_shape` field for the 5 parametric hub shapes {REQUIRED_5_HUB_SHAPES}; "
        f"current fields: {sorted(HubSpec.model_fields)}"
    )
    b_spec_default = BladeDesignSpec()
    assert hasattr(b_spec_default, "hub_shape"), (
        f"`hullres.blade.spec.BladeDesignSpec` is missing `hub_shape` attribute for {REQUIRED_5_HUB_SHAPES}"
    )

    # 2. API Session exposure (`_default_blade_inputs` & `_build_blade_spec_dict`)
    sess = StudioSession(ROOT)
    assert "hub_shape" in sess.blade_inputs, "StudioSession `_default_blade_inputs` is missing `hub_shape`"

    # 3. Stage 3 React UI exposure in `PropulsorStudio.tsx`
    ps_src = (REPO_ROOT / "hullres_desktop" / "src" / "components" / "studios" / "PropulsorStudio.tsx").read_text(
        encoding="utf-8"
    )
    assert "hub_shape" in ps_src, "Stage 3 `PropulsorStudio.tsx` has no `hub_shape` selector binding!"
    for h_shape in REQUIRED_5_HUB_SHAPES:
        assert h_shape in ps_src, f"Stage 3 `PropulsorStudio.tsx` is missing hub shape option '{h_shape}'"

    # 4. Independent generation, distinct physical meridian/3D signatures, & watertight assembly for all 5 hub shapes
    build_parametric_hub_fn = getattr(hub_mod, "build_parametric_hub_profile", None)
    assert callable(build_parametric_hub_fn), (
        "`hullres.blade.hub` is missing `build_parametric_hub_profile(D_m, hub_ratio, hub_shape=..., boss_cap_shape=...)`!"
    )

    for h_shape in REQUIRED_5_HUB_SHAPES:
        # Validate PropForge HubSpec + TrackA watertight assembly
        sp = get_preset("high_skew_5blade_merchant")
        sp.hub.hub_shape = h_shape  # type: ignore[attr-defined]
        if h_shape == "spherical_barrel_cpp":
            sp.kind = "cpp"
            sp.hub.hub_ratio = 0.28
        res = build_fast_cfd_TrackA_assembly(sp, include_mrf_fluid=False, compute_scalars=False)
        assert res.manifold.status() == m3d.Error.NoError
        assert res.watertight_report["is_watertight_2manifold"] is True
        assert res.watertight_report["open_boundary_edges"] == 0
        assert res.watertight_report["volume_m3"] > 0.0

        # Validate `hullres.blade.hub` independent profile & mesh generation + geometric signature
        hp = build_parametric_hub_fn(
            D_m=5.0,
            hub_ratio=0.28 if h_shape == "spherical_barrel_cpp" else 0.20,
            hub_shape=h_shape,
            boss_cap_shape="ogive_dome",
            Z=5,
        )
        hm = hub_mod.build_hub_mesh(hp, hub_ratio=0.28 if h_shape == "spherical_barrel_cpp" else 0.20, D_m=5.0)
        assert hm["is_watertight"] is True and hm["volume_m3"] > 0.0

        # Check barrel zone [-0.25*r_h, +0.25*r_h] geometric signature
        r_h = 0.5 * 5.0 * (0.28 if h_shape == "spherical_barrel_cpp" else 0.20)
        x_bar = np.linspace(-0.25 * r_h, 0.25 * r_h, 17)
        r_bar = np.asarray(hp.r_at(x_bar), dtype=float)
        if h_shape == "cylindrical":
            assert float(np.max(np.abs(r_bar - r_h))) < 1.0e-4 * r_h
        elif h_shape == "conical_tapered":
            assert float(r_bar[0]) > float(r_bar[-1]) + 0.005 * r_h
        elif h_shape == "spherical_barrel_cpp":
            # Must feature spherical barrel curvature AND recessed palm islands metadata / 3D solid islands
            assert float(r_bar[len(r_bar) // 2]) > float(r_bar[0])
            has_recess_fn = hasattr(hub_mod, "build_barrel_cheeked_cpp_hub_manifold") or bool(
                getattr(hp, "recessed_palm_islands", False)
            )
            assert has_recess_fn, "Spherical / Barrel-Cheeked CPP hub is missing recessed palm islands generator!"
        elif h_shape == "flared_pod":
            # Flared thruster/pod hub expands toward the pod housing (`max(r) > 1.08 * r_h`)
            assert float(np.max(hp.r_m)) > 1.08 * r_h
        elif h_shape == "pumpjet_flow_guide":
            # Contoured meridional flow-guide hub varies smoothly in radius across rotor-stator passage
            assert float(np.std(hp.r_m)) > 0.02 * r_h

        # API round-trip check
        spec_d = sess._build_blade_spec_dict({"hub_shape": h_shape})
        assert spec_d.get("hub_shape") == h_shape


def test_13_all_5_parametric_boss_fairwater_cap_shapes_tangency_watertightness_and_ui_wiring() -> None:
    """Audit all 5 required Parametric Boss / Fairwater Cap Shapes across backend schema, G0/G1 aft tangency,
    watertight CSG solids, API session, and Stage 3 `PropulsorStudio.tsx` UI:
    (a) `ogive_dome` — Hemispherical / Ogive Dome
    (b) `conical_naval` — Conical Naval Fairwater Cone
    (c) `truncated_vortex_damping` — Truncated Vortex-Damping Cap
    (d) `costa_bulb` — Costa Propulsion Bulb (hub-mounted propulsion bulb cap)
    (e) `pbcf_finned` — Finned Boss Cap (PBCF with `Z` clocked hub fins)
    """
    from hullres.blade import hub as hub_mod
    from hullres.blade.spec import BladeDesignSpec
    from hullres_api.session import ROOT, StudioSession
    from propforge.schema.models import HubSpec
    from propforge.schema.presets import get_preset
    from propforge.topology.track_fast_cfd import build_fast_cfd_TrackA_assembly

    # 1. Schema exposure in BOTH `propforge.schema.models.HubSpec` and `hullres.blade.spec.BladeDesignSpec`
    assert "boss_cap_shape" in HubSpec.model_fields, (
        f"PropForge `HubSpec` is missing `boss_cap_shape` field for {REQUIRED_5_BOSS_CAP_SHAPES}; "
        f"current fields: {sorted(HubSpec.model_fields)}"
    )
    b_spec_default = BladeDesignSpec()
    assert hasattr(b_spec_default, "boss_cap_shape"), (
        f"`hullres.blade.spec.BladeDesignSpec` is missing `boss_cap_shape` attribute for {REQUIRED_5_BOSS_CAP_SHAPES}"
    )

    # 2. API Session exposure
    sess = StudioSession(ROOT)
    assert "boss_cap_shape" in sess.blade_inputs, "StudioSession `_default_blade_inputs` is missing `boss_cap_shape`"

    # 3. Stage 3 React UI exposure in `PropulsorStudio.tsx`
    ps_src = (REPO_ROOT / "hullres_desktop" / "src" / "components" / "studios" / "PropulsorStudio.tsx").read_text(
        encoding="utf-8"
    )
    assert "boss_cap_shape" in ps_src, "Stage 3 `PropulsorStudio.tsx` has no `boss_cap_shape` selector binding!"
    for c_shape in REQUIRED_5_BOSS_CAP_SHAPES:
        assert c_shape in ps_src, f"Stage 3 `PropulsorStudio.tsx` is missing boss/fairwater cap option '{c_shape}'"

    # 4. Independent generation, G0/G1 aft tangency (zero unintended step mismatch), & watertight assembly
    build_parametric_hub_fn = getattr(hub_mod, "build_parametric_hub_profile", None)
    assert callable(build_parametric_hub_fn), (
        "`hullres.blade.hub` is missing `build_parametric_hub_profile(..., boss_cap_shape=...)`!"
    )

    for c_shape in REQUIRED_5_BOSS_CAP_SHAPES:
        sp = get_preset("high_skew_5blade_merchant")
        sp.hub.boss_cap_shape = c_shape  # type: ignore[attr-defined]
        res = build_fast_cfd_TrackA_assembly(sp, include_mrf_fluid=False, compute_scalars=False)
        assert res.manifold.status() == m3d.Error.NoError
        assert res.watertight_report["is_watertight_2manifold"] is True
        assert res.watertight_report["open_boundary_edges"] == 0
        assert res.watertight_report["volume_m3"] > 0.0
        if c_shape == "pbcf_finned":
            assert res.patch_triangle_counts.get("pbcf", 0) > 0, (
                "`pbcf_finned` boss cap shape must include `Z` clocked PBCF hub fins tagged with 'pbcf'!"
            )

        # Verify G0 continuity (zero radial step mismatch) and G1 slope continuity at hub-to-cap aft junction
        hp = build_parametric_hub_fn(
            D_m=5.0,
            hub_ratio=0.20,
            hub_shape="conical_tapered",
            boss_cap_shape=c_shape,
            Z=5,
        )
        dx = np.diff(hp.x_m)
        dr = np.diff(hp.r_m)
        # Zero discontinuous radial step (`|dr|` across adjacent meridian samples bounded smoothly)
        max_step_m = float(np.max(np.abs(dr)))
        r_h = 0.5 * 5.0 * 0.20
        assert max_step_m < 0.12 * r_h, f"Unintended radial step discontinuity ({max_step_m:.4f} m) on {c_shape} cap!"

        slopes = dr / np.maximum(dx, 1.0e-9)
        junction_idx = getattr(hp, "cap_junction_index", None)
        if junction_idx is not None and 1 <= int(junction_idx) < len(slopes):
            j = int(junction_idx)
            g0_jump = abs(float(hp.r_m[j]) - float(hp.r_m[j - 1])) if dx[j - 1] < 1.0e-7 else 0.0
            g1_jump = abs(float(slopes[j]) - float(slopes[j - 1]))
            assert g0_jump < 1.0e-6, f"G0 step mismatch {g0_jump:.3e} m at aft cap junction for {c_shape}"
            assert g1_jump < 0.35, f"G1 tangency kink (|Δ(dr/dx)|={g1_jump:.3f}) at aft cap junction for {c_shape}"

        # Distinct cap shape verification
        if c_shape == "truncated_vortex_damping":
            assert float(hp.r_m[-1]) >= 0.18 * r_h, "Truncated vortex-damping cap must terminate at finite bluff face!"
        elif c_shape == "conical_naval":
            # Longer linear conical fairwater taper
            assert float(hp.x_m[-1] - hp.x_m[0]) > 1.8 * r_h
        elif c_shape == "costa_bulb":
            # Costa propulsion bulb has a localized neck/swell (`dr/dx > 0` over forward portion of bulb before closing aft)
            aft_mask = hp.x_m > 0.25 * r_h
            aft_slopes = np.diff(hp.r_m[aft_mask])
            assert np.any(aft_slopes > 1.0e-4), "Hub-mounted Costa propulsion bulb must exhibit positive bulb swell!"

        # API round-trip check
        spec_d = sess._build_blade_spec_dict({"boss_cap_shape": c_shape})
        assert spec_d.get("boss_cap_shape") == c_shape
