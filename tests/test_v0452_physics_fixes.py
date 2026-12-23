"""Unit verification suite for Maritime Studio v0.45.2 mathematical physics fixes:
1. Unequal-grid GCI positive-order ceiling `R < ln(r21)/ln(r32)` & Brent root-finding without spurious `abs(...)`
   roots across `hullres.gci`, `hullres.adaptive_grid`, and `hullres.blade.grid_convergence` (`[CRITICAL-02]`).
2. Seakeeping elevated-bridge & flight-deck roll-gravity constructive addition and off-centerline roll vertical
   acceleration sign fixes, plus 2D asymptotic close-fit panel docstring/method precision (`[HIGH-01]`).
3. PropForge conservative `min_burrill_margin_pct` smooth-min (`jax_physics.py`), `metasurface.py` AD vs central-FD
   docstrings, multi-body CPP STEP internal trunnion `s_base` volume reconciliation preserving exact external hub
   radius (`propforge/cpp/kinematics.py`), `ResistanceDecomposition` `C_P` vs ITTC `C_R` notes (`naval_arch.py`),
   and behind-hull 3D wake vs uniform open-water `eta_R` accounting (`hullres/blade/multifidelity.py`).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hullres import adaptive_grid, gci, naval_arch as na, qualification, seakeeping
from hullres.blade import fspline, grid_convergence as blade_gc, multifidelity as mf
from hullres.blade.spec import BladeDesignSpec, OperatingCondition
from hullres.blade.wake_scaling import WakeField3D

ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# 1. Hull & Blade Unequal-Grid GCI Fixes (`[CRITICAL-02]`)
# =============================================================================


@pytest.mark.parametrize("p_true", [0.75, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_hull_gci_accepts_valid_unequal_grid_convergence_above_R_one(p_true: float, sign: float) -> None:
    """When `r21 > r32`, an exact positive-order power law `f(h) = f0 + A * h^p` can have
    `1.0 <= R < ln(r21)/ln(r32)` and must NOT be rejected as divergence.
    """
    # Fine -> Medium -> Coarse: r21 = 1.45, r32 = 1.74 / 1.45 = 1.20 -> ln(r21)/ln(r32) = 2.0382 > 1
    h = [1.0, 1.45, 1.74]
    f_ext_true = 0.00420
    amp = 0.00025 * sign
    f_vals = [f_ext_true + amp * (step ** p_true) for step in h]

    res = gci.gci(f_vals, h=h)
    r_limit = math.log(h[1] / h[0]) / math.log(h[2] / h[1])
    assert res.R is not None and 1.0 < res.R < r_limit
    assert res.condition == "monotonic convergence"
    assert res.p_limited is False
    assert res.safety_factor == pytest.approx(1.25)
    assert res.p == pytest.approx(p_true, abs=1.0e-10)
    if p_true == 2.0:
        assert res.p == 2.0
    assert res.f_ext == pytest.approx(f_ext_true, rel=1.0e-10)
    assert res.gci_fine is not None and res.gci_fine > 0.0


def test_audit_repro_unequal_converging_and_diverging_triplets() -> None:
    """Verify exact live reproduction cases from `[CRITICAL-02]` in the v0.45.1 audit report."""
    # Case A: Exact p = 1.0 convergence on r21 = 1.35, r32 = 1.20 (R = 0.35 / 0.27 = 1.2963 < ln(1.35)/ln(1.20) = 1.646)
    conv = gci.gci([1.00, 1.35, 1.62], h=[1.0, 1.35, 1.62])
    assert conv.condition == "monotonic convergence"
    assert conv.p_limited is False
    assert conv.p == pytest.approx(1.0, abs=1.0e-11)
    assert conv.f_ext == pytest.approx(0.0, abs=1.0e-11)
    assert conv.safety_factor == pytest.approx(1.25)

    # Case B: Diverging grid with r21 = 1.30 < r32 = 1.50 and R = 0.08 / 0.10 = 0.80 > ln(1.30)/ln(1.50) = 0.647685
    div = gci.gci([1.00, 1.08, 1.18], h=[1.0, 1.30, 1.95])
    assert div.condition == "divergence"
    assert div.p is None
    assert div.f_ext is None
    assert div.gci_fine is None
    assert div.uncertainty_fine is None

    # Direct call to observed_order on diverging monotonic triplet must return <= 0, NEVER a spurious positive root!
    p_div = gci.observed_order(e21=0.08, e32=0.10, r21=1.30, r32=1.50)
    assert p_div < 0.0

    # Exact p -> 0+ ceiling R == ln(r21)/ln(r32) must also be classified as divergence
    r21, r32 = 1.30, 1.50
    r_lim = math.log(r21) / math.log(r32)
    div_lim = gci.gci([1.00, 1.00 + 0.10 * r_lim, 1.00 + 0.10 * (r_lim + 1.0)], h=[1.0, r21, r21 * r32])
    assert div_lim.condition == "divergence" and div_lim.gci_fine is None


def test_adaptive_grid_decision_unequal_convergence_vs_unequal_divergence() -> None:
    """Verify `adaptive_grid.decision` accepts unequal-grid monotonic convergence (`1 <= R < ln(r21)/ln(r32)`)
    and rejects unequal-grid divergence (`ln(r21)/ln(r32) <= R < 1`).
    """
    settings = {"auto_extend": True, "target_pct": 2.0, "max_cells": 20_000_000}

    # Coarse -> Medium -> Fine cell counts producing h = [1.74, 1.45, 1.00] -> r21 = 1.45, r32 = 1.20
    h_cmf = [1.74, 1.45, 1.00]
    counts_cmf = [round(1.0e7 / (step ** 3)) for step in h_cmf]
    rows_conv = [
        {
            "level": name,
            "factor": step,
            "settled": True,
            "cell_count": cnt,
            "C_T": 0.0040 + 0.00002 * (step ** 1.5),
        }
        for name, step, cnt in zip(("coarse", "medium", "fine"), h_cmf, counts_cmf)
    ]
    dec_met = adaptive_grid.decision(rows_conv, settings)
    assert dec_met["action"] == "met"
    assert dec_met["gci_pct"] < 2.0

    # Diverging unequal triplet: h_cmf = [1.95, 1.30, 1.00] -> r21 = 1.30, r32 = 1.50, R = 0.80 < 1.0
    h_div = [1.95, 1.30, 1.00]
    counts_div = [round(1.0e7 / (step ** 3)) for step in h_div]
    rows_div = [
        {
            "level": name,
            "factor": step,
            "settled": True,
            "cell_count": cnt,
            "C_T": val,
        }
        for name, step, cnt, val in zip(("coarse", "medium", "fine"), h_div, counts_div, (0.00418, 0.00408, 0.00400))
    ]
    dec_div = adaptive_grid.decision(rows_div, settings)
    assert dec_div["action"] == "review"


def test_blade_grid_convergence_diverging_below_unity_and_historical_qualification_invariance() -> None:
    """Verify `hullres.blade.grid_convergence.triplet` labels `r21 < r32` diverging triplets (`log21/log32 <= ratio < 1`)
    as `trend='Diverging'` while keeping all historical qualification records 100% invariant.
    """
    # Coarse -> Medium -> Fine: a = 1.95, b = 1.30, c = 1.00 => log32 = ln(1.5), log21 = ln(1.3), ratio = 0.80
    out_div = blade_gc.triplet([1.95, 1.30, 1.00], [1.18, 1.08, 1.00])
    assert out_div["ratio"] == pytest.approx(0.80)
    assert out_div["trend"] == "Diverging"
    assert out_div["order"] is None
    assert out_div["gci_pct"] is None

    # Historical qualification & all 25 benchmark GCI rows invariance check
    import json
    from hullres.validation_suite import validation_results

    q_rep = qualification.assess(ROOT)
    assert q_rep["status"] in ("HOLD", "PASS")
    assert len(q_rep["endpoint_sensitivity"]) == 24

    stored = json.loads((ROOT / "benchmarks" / "validation_summary.json").read_bytes())["assessment"]["benchmarks"]
    recomputed = validation_results(ROOT)["benchmarks"]
    gci_row_count = 0
    for st_b, rc_b in zip(stored, recomputed):
        for skey in ("refinement", "structured_refinement", "extended_refinement"):
            if skey in st_b:
                assert skey in rc_b
                for r_old, r_new in zip(st_b[skey]["rows"], rc_b[skey]["rows"]):
                    gci_row_count += 1
                    assert r_new["trend"] == r_old["trend"]
                    assert r_new["order"] == pytest.approx(r_old["order"]) if r_old["order"] is not None else r_new["order"] is None
                    assert r_new["gci_pct"] == pytest.approx(r_old["gci_pct"]) if r_old["gci_pct"] is not None else r_new["gci_pct"] is None
    assert gci_row_count == 25


# =============================================================================
# 2. Seakeeping Bridge Roll-Gravity & Off-Centerline Sign Fixes (`[HIGH-01]`)
# =============================================================================


def _make_single_mode_rao(
    omega_e_val: float,
    *,
    eta2: complex = 0.0j,
    eta3: complex = 0.0j,
    eta4: complex = 0.0j,
    eta5: complex = 0.0j,
    eta6: complex = 0.0j,
    g: float = 9.81,
) -> tuple[dict, np.ndarray]:
    w = np.array([omega_e_val * 0.98, omega_e_val, omega_e_val * 1.02], dtype=float)
    # Unit variance wave spectrum concentrated on middle bin: S * dw sums to 1.0
    dw0 = 0.5 * (w[2] - w[0])
    s_wave = np.array([0.0, 1.0 / dw0, 0.0], dtype=float)
    rao = {
        "omega": w,
        "omega_e": w.copy(),
        "omega_e_signed": w.copy(),
        "phase_sign": np.ones_like(w),
        "k": (w ** 2) / g,
        "eta1_c": np.zeros(3, dtype=complex),
        "eta2_c": np.full(3, eta2, dtype=complex),
        "eta3_c": np.full(3, eta3, dtype=complex),
        "eta4_c": np.full(3, eta4, dtype=complex),
        "eta5_c": np.full(3, eta5, dtype=complex),
        "eta6_c": np.full(3, eta6, dtype=complex),
    }
    return rao, s_wave


def test_seakeeping_bridge_and_shol_roll_gravity_constructive_addition() -> None:
    """In NED (`z_br = -H_br < 0` above WL, `+eta4` starboard-down), gravity and roll whipping
    add constructively: `|a_y,eff| = (g + omega_e^2 * H_br) * |eta4|` (`[HIGH-01]`).
    """
    g = 9.81
    t_roll = 8.0
    we = 2.0 * math.pi / t_roll
    phi_rad = math.radians(10.0)
    h_br = 9.6  # z_br = -9.6 m in NED

    rao, s_wave = _make_single_mode_rao(we, eta4=phi_rad + 0.0j, g=g)
    limits = seakeeping._resolve_criteria_preset("stanag_4154_naval")

    pt = seakeeping._evaluate_point_operability(
        rao,
        s_wave,
        limits,
        L_ship=142.0,
        T_ship=6.0,
        U_ship_ms=8.0,
        bow_draft_fp_m=5.5,
        freeboard_bow_m=6.5,
        prop_tip_submergence_m=3.5,
        heading_deg=90.0,
        bridge_xyz_m=[20.0, 0.0, -h_br],
        g=g,
    )
    expected_ay_ms2 = (g + (we ** 2) * h_br) * phi_rad
    buggy_subtracted_ms2 = abs(g - (we ** 2) * h_br) * phi_rad
    actual_ay_ms2 = pt["bridge_lat_acc_g"] * g

    assert actual_ay_ms2 == pytest.approx(expected_ay_ms2, rel=1.0e-3)
    assert actual_ay_ms2 > 3.5 * buggy_subtracted_ms2

    # Also verify aft flight-deck SHOL spot lateral acceleration at zh = -7.0 m
    h_hel = 7.0
    shol_pt = seakeeping._evaluate_shol_point(
        rao, s_wave, helideck_xyz_m=[-50.0, 0.0, -h_hel], shol_limits=seakeeping.DEFAULT_SHOL_LIMITS, g=g
    )
    assert shol_pt["lat_acc_rms_g"] * g == pytest.approx((g + (we ** 2) * h_hel) * phi_rad, rel=1.0e-3)


def test_seakeeping_off_centerline_bridge_vertical_acceleration_sign_and_method_docs() -> None:
    """With `eta3_c` (+z upward) and `eta4_c` (+roll starboard-down, +y starboard), vertical upward motion
    at `(x_br, y_br)` is `eta3 - x_br * eta5 - y_br * eta4`.
    """
    g = 9.81
    we = 1.0
    # Coupled upward heave (+1.0 m) and starboard-down roll (+0.10 rad):
    # At starboard bridge wing (y_br = +10 m): z_up = 1.0 - 10 * 0.10 = 0.0 m -> 0 vertical acceleration!
    # At port bridge wing (y_br = -10 m): z_up = 1.0 - (-10) * 0.10 = 2.0 m -> 2.0 * we^2 / g!
    rao, s_wave = _make_single_mode_rao(we, eta3=1.0 + 0.0j, eta4=0.10 + 0.0j, g=g)
    limits = seakeeping._resolve_criteria_preset("nordforsk_merchant")

    pt_stbd = seakeeping._evaluate_point_operability(
        rao, s_wave, limits, L_ship=120.0, T_ship=6.0, U_ship_ms=6.0,
        bow_draft_fp_m=5.5, freeboard_bow_m=6.0, prop_tip_submergence_m=3.5,
        heading_deg=90.0, bridge_xyz_m=[0.0, +10.0, -9.6], g=g,
    )
    pt_port = seakeeping._evaluate_point_operability(
        rao, s_wave, limits, L_ship=120.0, T_ship=6.0, U_ship_ms=6.0,
        bow_draft_fp_m=5.5, freeboard_bow_m=6.0, prop_tip_submergence_m=3.5,
        heading_deg=90.0, bridge_xyz_m=[0.0, -10.0, -9.6], g=g,
    )
    assert pt_stbd["bridge_vert_acc_g"] == pytest.approx(0.0, abs=1.0e-4)
    assert pt_port["bridge_vert_acc_g"] == pytest.approx(2.0 * (we ** 2) / g, rel=1.0e-3)

    # Docstring & tier stability check
    assert "asymptotic" in (seakeeping.close_fit_sectional_hydro.__doc__ or "").lower()
    assert seakeeping.SeakeepingSolverTier.CLOSE_FIT_STF_2P5D.value == "close_fit_stf_2p5d"


# =============================================================================
# 3. PropForge & Propulsion Accounting Refinements
# =============================================================================


def test_propforge_jax_min_burrill_margin_is_conservative_lower_bound() -> None:
    """Verify `min_burrill_margin_pct` in `DifferentiablePropForgePhysics` never optimistically exceeds
    the discrete minimum station Burrill margin (`lifting_line.py`) while remaining smooth and exact under `jacfwd`.
    """
    import jax
    import jax.numpy as jnp
    from propforge.gates_and_physics.jax_physics import DifferentiablePropForgePhysics
    from propforge.gates_and_physics.lifting_line import evaluate_lifting_line
    from propforge.schema.presets import high_skew_5blade_merchant, kort_nozzle_ducted_thruster

    # 1. Exact smooth-min conservative lower-bound identity across localized cavitation troughs & flat profiles
    for arr in (
        jnp.array([28.0, 26.5, 25.0, 4.2, 24.0, 27.0], dtype=jnp.float64),
        jnp.full(21, 14.5, dtype=jnp.float64),
    ):
        sm = float(-jax.scipy.special.logsumexp(-2.5 * arr) / 2.5)
        dmin = float(jnp.min(arr))
        assert sm <= dmin + 1.0e-12
        assert sm >= dmin - math.log(len(arr)) / 2.5 - 1.0e-12

    # 2. Live presets: analytical Jacobian parity (< 1e-6) & elimination of the +8.7 pct-pt `+ ln(N)/0.35` inflation
    for preset_fn in (high_skew_5blade_merchant, kort_nozzle_ducted_thruster):
        spec = preset_fn()
        phys = DifferentiablePropForgePhysics(spec, n_stations=23)
        p0 = spec.pack_design_vector(include_locked=False)
        vals, jacs = phys.evaluate_with_jacobian(p0)

        ll = evaluate_lifting_line(spec)
        grad_bm = np.asarray(jacs["min_burrill_margin_pct"], dtype=np.float64)
        assert np.all(np.isfinite(grad_bm))
        eps = 1.0e-6
        for idx in (0, len(p0) // 2, len(p0) - 1):
            pp, pm = p0.copy(), p0.copy()
            pp[idx] += eps
            pm[idx] -= eps
            fd_g = (phys.evaluate(pp)["min_burrill_margin_pct"] - phys.evaluate(pm)["min_burrill_margin_pct"]) / (2.0 * eps)
            assert abs(grad_bm[idx] - fd_g) / max(1.0, abs(fd_g)) < 1.0e-6

        assert abs(vals["min_burrill_margin_pct"] - ll["min_burrill_margin_pct"]) < 1.5


def test_metasurface_docstring_and_cpp_multibody_step_preserves_external_hub_radius(tmp_path: Path) -> None:
    """Verify `metasurface.py` docstring accuracy and confirm `export_cpp_rotor_step_ap242(..., monobloc_solid=False)`
    absorbs palm-hub overlap via internal trunnion `s_base` without scaling external hub radius `rh_base`.
    """
    from propforge.cad_exchange.step_ap242 import parse_step_bspline_surfaces
    from propforge.cpp.kinematics import (
        build_cpp_hub_palm_manifold,
        compute_spherical_cpp_hub_meridian,
        export_cpp_rotor_step_ap242,
    )
    from propforge.math_kernel import metasurface
    from propforge.schema.presets import get_preset

    doc_mod = (metasurface.__doc__ or "").lower()
    doc_fn = (metasurface.evaluate_surface_and_jacobian.__doc__ or "").lower()
    assert "central" in doc_mod and "jacfwd" in doc_mod
    assert "central" in doc_fn and "jacfwd" in doc_fn

    spec_cpp = get_preset("high_skew_5blade_merchant")
    spec_cpp.Z = 4
    spec_cpp.kind = "cpp"
    spec_cpp.hub.hub_ratio = 0.28
    for idx, val in enumerate([0.18, 0.24, 0.28, 0.23, 0.10]):
        spec_cpp = spec_cpp.with_control_point("chord_over_D", idx, val)
    for idx, val in enumerate([0.0, 4.0, 11.0, 19.0, 26.0]):
        spec_cpp = spec_cpp.with_control_point("skew_deg", idx, val)

    _, rh_base, _ = compute_spherical_cpp_hub_meridian(spec_cpp.D_m, 0.28, x_spindle_m=0.02, n_pts=49)
    expected_max_hub_r = float(np.max(rh_base))

    step_p = tmp_path / "cpp_multibody_exact_hub.step"
    rep = export_cpp_rotor_step_ap242(
        spec_cpp, step_p, delta_phi_deg=-15.0, x_spindle_m=0.02, tilt_deg=4.0, monobloc_solid=False
    )
    topo = rep["topology"]
    assert topo["open_edges"] == 0
    assert topo["euler_characteristics"] == [2] * (spec_cpp.Z + 1)

    # Parse `hub_barrel_sector_0` rational NURBS surface and verify exact unscaled (`alpha_h == 1.0`) control net & radius
    from propforge.cad_exchange.step_ap242 import STEPAP242Builder, add_clocked_hub_brep_solid
    from propforge.math_kernel.nurbs_fit import evaluate_nurbs_grid_jax
    import jax.numpy as jnp

    xh_base, rh_base, _ = compute_spherical_cpp_hub_meridian(spec_cpp.D_m, 0.28, x_spindle_m=0.02, n_pts=49)
    expected_max_hub_r = float(np.max(rh_base))
    ref_hb = STEPAP242Builder(product_name="ref_unscaled_hub")
    _, ref_nurbs = add_clocked_hub_brep_solid(
        ref_hb, xh_base, rh_base, Z=spec_cpp.Z, hand=spec_cpp.hand, disk_center=spec_cpp.disk_center_cfd_m
    )

    surfs = parse_step_bspline_surfaces(step_p)
    hub_s0 = next(s for s in surfs if s["name"] == "hub_barrel_sector_0")
    cp = np.asarray(hub_s0["control_points"], dtype=np.float64)
    assert np.allclose(cp, np.asarray(ref_nurbs[0]["control_points"], dtype=np.float64), atol=1.0e-9)

    dc = np.asarray(spec_cpp.disk_center_cfd_m, dtype=np.float64)
    pts_eval = np.asarray(
        evaluate_nurbs_grid_jax(hub_s0, jnp.array([0.0], dtype=jnp.float64), jnp.linspace(0.0, 1.0, 49, dtype=jnp.float64)),
        dtype=np.float64,
    )
    r_meridian_step = np.hypot(pts_eval[0, :, 1] - dc[1], pts_eval[0, :, 2] - dc[2])
    assert float(np.max(r_meridian_step)) == pytest.approx(expected_max_hub_r, abs=1.0e-6)

    # Also confirm total solid volume still matches `build_cpp_hub_palm_manifold` within < 0.05%
    mf_ref = build_cpp_hub_palm_manifold(spec_cpp, delta_phi_deg=-15.0, x_spindle_m=0.02, tilt_deg=4.0)
    vol_ref = float(mf_ref.manifold.volume())
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_Controller, STEPControl_Reader

    STEPControl_Controller.Init_s()
    prev_u = str(Interface_Static.CVal_s("xstep.cascade.unit") or "MM")
    try:
        Interface_Static.SetCVal_s("xstep.cascade.unit", "M")
        rdr = STEPControl_Reader()
        rdr.ReadFile(str(step_p))
        rdr.TransferRoots()
        shp = rdr.OneShape()
    finally:
        Interface_Static.SetCVal_s("xstep.cascade.unit", prev_u)
    assert bool(BRepCheck_Analyzer(shp).IsValid()) is True
    gp = GProp_GProps()
    BRepGProp.VolumeProperties_s(shp, gp)
    assert abs(float(gp.Mass()) - vol_ref) / vol_ref < 5.0e-4


def test_naval_arch_resistance_decomposition_and_multifidelity_wake_eta_r() -> None:
    """Verify `ResistanceDecomposition` notes and confirm `multifidelity` does not double-count `cond.eta_R`
    on 3D non-uniform behind-hull wakes while applying `cond.eta_R` on uniform open-water wakes.
    """
    dec = na.decompose_resistance(
        speed=2.0,
        length=4.0,
        wetted_area=3.2,
        f_pressure_x=4.8,
        f_viscous_x=16.0,
        rho=1000.0,
        mu=1.0e-3,
        one_plus_k=1.12,
    )
    assert dec.C_R == pytest.approx(dec.C_P, rel=1.0e-12)
    assert dec.C_W_estimate == pytest.approx(dec.C_T - 1.12 * dec.C_F_ittc57, rel=1.0e-12)
    assert "C_F_ittc57" in (na.decompose_resistance.__doc__ or "")

    cond = OperatingCondition(
        name="design",
        ship_speed_ms=8.2,
        thrust_req_N=250_000.0,
        shaft_rpm=120.0,
        wake_fraction_eff=0.25,
        thrust_deduction=0.18,
        eta_R=1.04,
        shaft_immersion_m=4.6,
    )
    spec = BladeDesignSpec(Z=5, D_m=3.8, hub_ratio=0.18, n_radial=11, conditions=[cond])
    wake_3d = WakeField3D.single_screw_parametric(w_mean=0.25, hub_ratio=0.18, n_radial=11, hand=spec.hand)
    wake_ow = WakeField3D.axisymmetric(np.linspace(0.18, 1.0, 11), 0.25, hub_ratio=0.18, hand=spec.hand)

    assert mf._effective_behind_eta_r(cond, wake_3d) == 1.0
    assert mf._effective_behind_eta_r(cond, wake_ow) == pytest.approx(1.04)

    p_base = fspline.FSplineBladeParameters(Z=5, D_m=3.8, hub_ratio=0.18, rpm=120.0, pd_07=1.02, ae_a0=0.68)
    geom = fspline.build_fspline_geometry(p_base, spec, cond, wake_3d)
    omega = 2.0 * math.pi * (120.0 / 60.0)

    hf_3d = mf.evaluate_viscous_rans_fidelity(geom, cond, wake_3d, hf_mode="rans_calibrated_viscous")
    assert hf_3d["P_D_kW"] == pytest.approx((hf_3d["Q_Nm"] * omega) / 1000.0, rel=1.0e-9)

    hf_ow = mf.evaluate_viscous_rans_fidelity(geom, cond, wake_ow, hf_mode="rans_calibrated_viscous")
    assert hf_ow["P_D_kW"] == pytest.approx((hf_ow["Q_Nm"] * omega) / (1000.0 * 1.04), rel=1.0e-9)
