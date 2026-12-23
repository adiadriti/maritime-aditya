"""Gate P2-2 Verification Suite: Zero-OpenCASCADE Analytical Untessellated STEP AP242, IGES 5.3, `.3dm` & `usd-brep`."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import jax.numpy as jnp
import numpy as np

from hullres.blade import analytical_exchange, cad, radial_nurbs
from hullres.blade.spec import BladeDesignSpec, NozzleSpec, OperatingCondition
from propforge.cad_exchange import (
    export_propforge_iges53,
    export_propforge_step_ap242,
    parse_step_bspline_surfaces,
)
from propforge.math_kernel.nurbs_fit import evaluate_nurbs_grid_jax
from propforge.schema.presets import get_preset
from propforge.topology.track_cam_brep import UsdBrepSMLibAdapter, export_nurbs_3dm


def test_propforge_untessellated_step_ap242_euler_topology_and_roundtrip(tmp_path: Path) -> None:
    """Export high-skew 5-blade & Kort-ducted presets to STEP AP242, verify 0 facets, Euler V-E+F, and < 0.02 mm accuracy."""
    # 1. High-Skew 5-Blade Merchant (42 deg skew): 5 genus-0 blades + 1 genus-0 clocked-seam hub -> Euler = [2, 2, 2, 2, 2, 2]
    spec_skew = get_preset("high_skew_5blade_merchant")
    step_skew = tmp_path / "merchant_5b_ap242.step"
    rep_skew = export_propforge_step_ap242(spec_skew, step_skew)

    assert rep_skew["pure_analytical_untessellated"] is True
    assert rep_skew["has_si_metre_unit"] is True
    assert rep_skew["faceted_entities"] == 0
    assert rep_skew["open_or_nonmanifold_edge_count"] == 0
    assert rep_skew["manifold_solids"] == 6  # 5 blades + 1 clocked hub
    assert rep_skew["euler_characteristics"] == [2, 2, 2, 2, 2, 2]
    assert rep_skew["nurbs_fit_rms_mm"] < 0.02

    # Parse back NURBS surfaces directly from STEP AP242 text and verify exact rational circular hub radius!
    parsed_surfs = parse_step_bspline_surfaces(step_skew)
    assert len(parsed_surfs) == 5 * 6 + 5 * 3  # 30 blade quad patches + 15 rational hub patches
    hub_barrels = [s for s in parsed_surfs if s["name"].startswith("hub_barrel_sector_")]
    assert len(hub_barrels) == 5

    u_eval = jnp.linspace(0.0, 1.0, 21, dtype=jnp.float64)
    v_mid = jnp.array([0.45], dtype=jnp.float64)  # cylindrical mid-barrel station where r == r_hub_m
    pts_hub_mid = np.asarray(evaluate_nurbs_grid_jax(hub_barrels[0], u_eval, v_mid))[:, 0, :]
    r_eval = np.hypot(
        pts_hub_mid[:, 1] - spec_skew.disk_center_cfd_m[1],
        pts_hub_mid[:, 2] - spec_skew.disk_center_cfd_m[2],
    )
    # Rational degree-2 NURBS arc reproduces a true circle to machine precision!
    radial_circle_err_mm = float(np.max(np.abs(r_eval - spec_skew.r_hub_m))) * 1000.0
    print(f"[Gate P2-2] STEP AP242 rational hub circularity max error: {radial_circle_err_mm:.3e} mm")
    assert radial_circle_err_mm < 1.0e-4  # < 0.1 micron!

    # 2. Kort-Nozzle Ducted Thruster: 4 genus-0 blades + 1 genus-0 hub + 1 genus-1 torus duct -> Euler = [2, ..., 2, 0]
    spec_duct = get_preset("kort_nozzle_ducted_thruster")
    step_duct = tmp_path / "kort_ducted_ap242.step"
    rep_duct = export_propforge_step_ap242(spec_duct, step_duct)
    assert rep_duct["pure_analytical_untessellated"] is True
    assert rep_duct["faceted_entities"] == 0
    assert rep_duct["open_or_nonmanifold_edge_count"] == 0
    assert rep_duct["euler_characteristics"][:-1] == [2] * (int(spec_duct.Z) + 1)
    assert rep_duct["euler_characteristics"][-1] == 0  # Genus-1 torus Kort nozzle shroud!

    # 3. IGES 5.3 & Rhino .3dm verification
    igs_path = tmp_path / "kort_ducted_53.igs"
    rep_igs = export_propforge_iges53(spec_duct, igs_path)
    assert rep_igs["pure_analytical_untessellated"] is True
    audit_igs = analytical_exchange.audit_analytical_cad_file(igs_path)
    assert audit_igs["pure_analytical_untessellated"] is True
    assert audit_igs["type_128_nurbs_surfaces"] >= int(spec_duct.Z) * 6
    assert audit_igs["polygonal_copious_106"] == 0

    r3dm_path = tmp_path / "kort_ducted.3dm"
    rep_3dm = export_nurbs_3dm(spec_duct, r3dm_path)
    assert rep_3dm["any_seam_crossing"] is False
    assert rep_3dm["min_seam_clearance_rad"] > 0.05


def test_usd_brep_smlib_adapter_and_zero_opencascade_studio_bundle(tmp_path: Path) -> None:
    """Verify `UsdBrepSMLibAdapter` SMLib B-Rep export AND `cad.export_propeller_cad` with `OCP`/`cadquery` blocked."""
    spec = get_preset("high_skew_5blade_merchant")
    adapter = UsdBrepSMLibAdapter()
    assert adapter.is_available() is True

    rotor_brep, brep_rep = adapter.build_rotor_solid_from_spec(spec)
    assert brep_rep["is_manifold_solid"] is True
    assert brep_rep["volume_m3"] > 1.0e-3

    usda_out = adapter.export_brep_usd(rotor_brep, tmp_path / "propforge_smlib.usda")
    usdc_out = adapter.export_brep_usd(rotor_brep, tmp_path / "propforge_smlib.usdc")
    assert usda_out.is_file() and usdc_out.is_file()
    usda_audit = analytical_exchange.audit_analytical_cad_file(usda_out)
    assert usda_audit["pure_analytical_untessellated"] is True

    # Run full Adriti Maritime Studio `cad.export_propeller_cad` while strictly blocking `OCP` and `cadquery`!
    params = radial_nurbs.RadialNURBSParameters(Z=5, D_m=3.8, hub_ratio=0.19, pd_07=1.05, ae_a0=0.66, kaplan_duct=True)
    b_spec = BladeDesignSpec(
        Z=5,
        D_m=3.8,
        hub_ratio=0.19,
        nozzle=NozzleSpec(enabled=True, profile="19A", length_over_D=0.50, tip_gap_over_D=0.008),
        conditions=[OperatingCondition(ship_speed_ms=8.5, wake_fraction_eff=0.24, thrust_req_N=360_000.0, shaft_rpm=120.0)],
    )
    geom_run = radial_nurbs.build_geometry_from_radial_nurbs(params, b_spec, b_spec.primary_condition)
    # Create distinct cold CNC pre-twisted unloaded geometry (+1.2 deg tip pre-twist)
    params_unl = radial_nurbs.RadialNURBSParameters.from_dict(params.as_dict())
    params_unl.pitch_ctrl[-1] *= 1.022
    geom_unl = radial_nurbs.build_geometry_from_radial_nurbs(params_unl, b_spec, b_spec.primary_condition)

    bundle_dir = tmp_path / "studio_cad_bundle"
    with mock.patch.dict("sys.modules", {"OCP": None, "cadquery": None}):
        orig_has_ocp = cad._HAS_OCP
        cad._HAS_OCP = False
        try:
            cad_info = cad.export_propeller_cad(
                geom_run,
                geom_unl,
                bundle_dir,
                nozzle_spec=b_spec.nozzle,
                export_twin_pair=True,
                rpm=120.0,
            )
        finally:
            cad._HAS_OCP = orig_has_ocp

    for key in (
        "running_step",
        "manufacturing_unloaded_step",
        "periodic_sector_step",
        "running_analytical_igs",
        "manufacturing_unloaded_igs",
        "nurbs_3dm",
        "mesh_stl",
        "offsets_xlsx",
        "port_running_step",
    ):
        assert key in cad_info, f"Missing CAD output key: {key}"
        assert Path(cad_info[key]).is_file(), f"CAD deliverable missing on disk: {cad_info[key]}"

    run_step_audit = analytical_exchange.audit_analytical_cad_file(cad_info["running_step"])
    unl_step_audit = analytical_exchange.audit_analytical_cad_file(cad_info["manufacturing_unloaded_step"])
    run_igs_audit = analytical_exchange.audit_analytical_cad_file(cad_info["running_analytical_igs"])
    assert run_step_audit["pure_analytical_untessellated"] is True
    assert unl_step_audit["pure_analytical_untessellated"] is True
    assert run_igs_audit["pure_analytical_untessellated"] is True
    assert Path(cad_info["running_step"]).read_text(encoding="utf-8") != Path(
        cad_info["manufacturing_unloaded_step"]
    ).read_text(encoding="utf-8")
