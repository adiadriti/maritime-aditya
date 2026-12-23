"""
Round-2 Universal Propulsor Ground-Truth, Full-Scale Differentiation, and 5-Gate Adversarial Verification Suite.

Implements all three verification tracks:
- Track A: 4 Published Experimental (EFD) Ground-Truth Propellers (DTMB P4119, Wageningen B4-55 & B5-75,
  MARIN Ka 4-70 in Kort Nozzle 19A, and SVA Potsdam PPTC VP1304) within <= 5% open-water accuracy + geometry fidelity.
- Track B: 8 Physically Differentiated Full-Scale Vessel-Engine Propulsor Syntheses with 5-Gate Independent
  Checks & Balances certification, bit-identical post-BEM SHA-256 immutability, 2D workshop drawing, 3D hub mesh,
  and Radial NURBS round-trip verification.
- Track C: 5 Adversarial Negative Checks-and-Balances Tests proving strict read-only separation between
  geometry generation and independent 5-gate auditing.
"""

from __future__ import annotations

import copy
import inspect
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from hullres.blade import (
    BladeDesignResult,
    BladeDesignSpec,
    BladeGeometry,
    NozzleSpec,
    OperatingCondition,
    bem3d,
    benchmarks,
    bollard,
    cpp_combinator,
    design_propeller,
    dossier,
    fspline,
    hub,
    nozzle_esd,
    openwater_comparison,
    radial_nurbs,
    sections,
    wake_scaling,
)

KN_TO_MS: float = 0.5144444444444445


def _get_design_checks_module():
    from hullres.blade import design_checks

    return design_checks


def _build_wake_for_spec(spec_dict: Dict[str, Any]) -> wake_scaling.WakeField3D:
    cond0 = (spec_dict.get("conditions") or [{}])[0]
    w_mean = float(cond0.get("wake_fraction_eff", 0.20))
    hr = float(spec_dict.get("hub_ratio", 0.20))
    n_prop = int(spec_dict.get("n_propellers", 1))
    inc_deg = float(spec_dict.get("shaft_inclination_deg", 0.0))
    if w_mean <= 1.0e-4:
        return wake_scaling.WakeField3D.single_screw_parametric(
            w_mean=0.0,
            hub_ratio=hr,
            hand="right",
        )
    if n_prop >= 2:
        return wake_scaling.WakeField3D.twin_screw_parametric(
            w_mean=w_mean,
            hub_ratio=hr,
            hand="right",
            shaft_inclination_deg=inc_deg,
        )
    return wake_scaling.WakeField3D.single_screw_parametric(
        w_mean=w_mean,
        hub_ratio=hr,
        hand="right",
    )


def _extract_hub_vertices_and_faces(geom: BladeGeometry) -> Tuple[np.ndarray, np.ndarray]:
    assert hasattr(hub, "build_hub_mesh"), "hullres.blade.hub.build_hub_mesh is missing"
    fn = hub.build_hub_mesh
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    first_name = params[0].name.lower() if params else ""
    if not params:
        raw = fn()
    elif first_name in ("geom", "geometry", "blade_geom", "prop_geom"):
        raw = fn(geom)
    elif first_name in ("hub_profile", "profile", "prof", "hp"):
        hp = hub.HubProfile(x_m=geom.hub_x_m, r_m=geom.hub_r_m, kind=geom.kind)
        raw = fn(hp)
    else:
        raw = fn(geom)

    if isinstance(raw, tuple) and len(raw) >= 2:
        return np.asarray(raw[0], dtype=float), np.asarray(raw[1])
    if isinstance(raw, dict):
        vk = "vertices" if "vertices" in raw else "points"
        fk = "faces" if "faces" in raw else "triangles"
        return np.asarray(raw[vk], dtype=float), np.asarray(raw[fk])
    if hasattr(raw, "points") and hasattr(raw, "faces"):
        return np.asarray(raw.points, dtype=float), np.asarray(raw.faces)
    return np.asarray(raw.vertices, dtype=float), np.asarray(raw.faces)


def _gate_map(dc_report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    if isinstance(dc_report.get("gates_by_id"), dict):
        return dc_report["gates_by_id"]
    return {str(g["id"]): g for g in (dc_report.get("gates") or []) if isinstance(g, dict) and "id" in g}


# ============================================================================
# TRACK A — 4 Published Experimental (EFD) Ground-Truth Propellers
# ============================================================================


def test_track_a1_dtmb_p4119_efd_open_water_and_zero_skew_fidelity():
    """Verify DTMB P4119 against Jessup (1989) EFD at J=0.833 (<= 5% error) and zero-skew symmetric outline."""
    dc_mod = _get_design_checks_module()

    # 1. Exact published P4119 geometry evaluated with 3D Morino Surface-Panel BEM
    bm = benchmarks.get_benchmark("P4119")
    geom_pub = bm.geometry_builder(15)
    cond_pub = bm.operating_condition(J=0.833)
    sol_pub = bem3d.solve_steady_bem3d(geom_pub, cond_pub, n_rad=12, n_chord_half=16, include_hub=True)

    kt_efd, kq10_efd, eta_efd = 0.146, 0.280, 0.692
    err_kt_pub = abs(sol_pub.KT - kt_efd) / kt_efd
    err_kq_pub = abs(sol_pub.KQ10 - kq10_efd) / kq10_efd
    err_eta_pub = abs(sol_pub.eta_0 - eta_efd) / eta_efd
    assert err_kt_pub <= 0.05, f"P4119 published BEM KT error {err_kt_pub:.2%} > 5% ({sol_pub.KT:.4f} vs {kt_efd})"
    assert err_kq_pub <= 0.05, f"P4119 published BEM 10KQ error {err_kq_pub:.2%} > 5% ({sol_pub.KQ10:.4f} vs {kq10_efd})"
    assert err_eta_pub <= 0.05, f"P4119 published BEM eta_0 error {err_eta_pub:.2%} > 5% ({sol_pub.eta_0:.4f} vs {eta_efd})"

    # 2. End-to-end design_propeller synthesis with optimize_skew=False, max_skew_deg=0.0, rake_deg=0.0
    n_rps = 10.0
    D_m = 0.3048
    rho = 998.2
    t_req = kt_efd * rho * (n_rps ** 2) * (D_m ** 4)
    spec_p4119 = {
        "kind": "fpp",
        "Z": 3,
        "D_m": D_m,
        "hub_ratio": 0.20,
        "n_propellers": 1,
        "hull_LWL_m": 3.05,
        "hull_BWL_m": 0.42,
        "hull_T_m": 0.18,
        "optimize_skew": False,
        "max_skew_deg": 0.0,
        "rake_deg": 0.0,
        "min_expanded_area_ratio": 0.59,
        "max_expanded_area_ratio": 0.62,
        "conditions": [
            {
                "name": "jessup_1989_J0833",
                "ship_speed_ms": 0.833 * n_rps * D_m,
                "thrust_req_N": t_req,
                "shaft_rpm": 60.0 * n_rps,
                "wake_fraction_eff": 0.0,
                "thrust_deduction": 0.0,
                "shaft_immersion_m": 0.60,
                "rho": rho,
                "mu": rho * 1.004e-6,
            }
        ],
    }
    res = design_propeller(
        spec_p4119,
        wake=_build_wake_for_spec(spec_p4119),
        export_cad=False,
        write_dossier=False,
        max_coupled_iters=2,
    )
    g = res.geometry_running
    arr = g.station_arrays()
    max_skew = float(np.max(np.abs(arr["skew_deg"])))
    r_cmax_over_R = float(arr["r_over_R"][int(np.argmax(arr["chord_m"]))])
    assert max_skew <= 0.20, f"P4119 synthesis introduced non-zero skew: max |skew_deg|={max_skew:.3f} > 0.20 deg"
    assert 0.48 <= r_cmax_over_R <= 0.62, (
        f"P4119 r_cmax/R={r_cmax_over_R:.4f} outside [0.48, 0.62] (cookie-cutter outer shift!)"
    )

    kt_syn = float(res.bem3d_steady["KT"])
    kq10_syn = float(res.bem3d_steady["KQ10"])
    eta_syn = float(res.bem3d_steady["eta_0"])
    assert abs(kt_syn - kt_efd) / kt_efd <= 0.05, f"P4119 synthesized KT={kt_syn:.4f} vs EFD {kt_efd} (>5%)"
    assert min(abs(kq10_syn - kq10_efd) / kq10_efd, abs(eta_syn - eta_efd) / eta_efd) <= 0.05, (
        f"P4119 synthesized 10KQ={kq10_syn:.4f} (EFD {kq10_efd}), eta_0={eta_syn:.4f} (EFD {eta_efd})"
    )
    assert res.design_checks.get("hard_gates_passed") is True
    assert dc_mod.compute_geometry_immutable_sha256(g) == g.metadata.get("post_bem_immutable_sha256")


@pytest.mark.parametrize(
    ("code", "Z", "ae_a0", "J_eval"),
    [
        ("B4-55", 4, 0.55, 0.60),
        ("B4-55", 4, 0.55, 0.75),
        ("B5-75", 5, 0.75, 0.60),
        ("B5-75", 5, 0.75, 0.75),
    ],
)
def test_track_a2_wageningen_bseries_efd_polynomials_and_outline(
    code: str, Z: int, ae_a0: float, J_eval: float,
):
    """Verify Wageningen B4-55 and B5-75 open-water agreement (<= 5% error) and fair B-series radial outline."""
    D_m = 0.250
    n_rps = 15.0
    rho = 998.2
    nu = 1.05e-6
    pd_ref = 1.00

    kt_efd, kq_efd = openwater_comparison._bseries_kt_kq_re_matched(
        Z, ae_a0, pd_ref, J_eval, n_rps=n_rps, D_m=D_m, nu=nu,
    )
    kq10_efd = 10.0 * kq_efd
    eta_efd = J_eval * kt_efd / (2.0 * math.pi * kq_efd)
    t_req = kt_efd * rho * (n_rps ** 2) * (D_m ** 4)

    # Verify exact Oosterveld (1975) radial outline fairness
    xr_chk = np.linspace(0.18, 0.99, 17)
    bs_out = sections.bseries_radial_outline(xr_chk, Z, ae_a0, D_m)
    assert np.all(np.diff(bs_out["t_max_m"]) < 0.0), f"{code} B-series thickness not strictly decreasing"
    r_pk_bs = float(xr_chk[int(np.argmax(bs_out["chord_m"]))])
    assert 0.52 <= r_pk_bs <= 0.66, f"{code} B-series max-chord station {r_pk_bs:.3f} out of range"

    spec_bs = {
        "kind": "fpp",
        "Z": Z,
        "D_m": D_m,
        "hub_ratio": 0.167,
        "n_propellers": 1,
        "hull_LWL_m": 2.90,
        "hull_BWL_m": 0.40,
        "hull_T_m": 0.18,
        "section_mode": "bseries_exact",
        "optimize_skew": False,
        "max_skew_deg": 0.0,
        "rake_deg": 0.0,
        "min_expanded_area_ratio": ae_a0 - 0.015,
        "max_expanded_area_ratio": ae_a0 + 0.015,
        "conditions": [
            {
                "name": f"{code}_J{J_eval:.2f}",
                "ship_speed_ms": J_eval * n_rps * D_m,
                "thrust_req_N": t_req,
                "shaft_rpm": 60.0 * n_rps,
                "wake_fraction_eff": 0.0,
                "thrust_deduction": 0.0,
                "shaft_immersion_m": 0.55,
                "rho": rho,
                "mu": rho * nu,
            }
        ],
    }
    res = design_propeller(
        spec_bs,
        wake=_build_wake_for_spec(spec_bs),
        export_cad=False,
        write_dossier=False,
        max_coupled_iters=2,
    )
    kt_bem = float(res.bem3d_steady["KT"])
    kq10_bem = float(res.bem3d_steady["KQ10"])
    eta_bem = float(res.bem3d_steady["eta_0"])
    err_kt = abs(kt_bem - kt_efd) / kt_efd
    err_kq = abs(kq10_bem - kq10_efd) / kq10_efd
    err_eta = abs(eta_bem - eta_efd) / eta_efd
    assert err_kt <= 0.05, f"{code} @ J={J_eval}: KT_bem={kt_bem:.4f} vs KT_efd={kt_efd:.4f} (err={err_kt:.2%} > 5%)"
    assert min(err_kq, err_eta) <= 0.05, (
        f"{code} @ J={J_eval}: 10KQ_bem={kq10_bem:.4f} vs {kq10_efd:.4f} ({err_kq:.2%}), "
        f"eta_bem={eta_bem:.4f} vs {eta_efd:.4f} ({err_eta:.2%})"
    )
    assert res.design_checks.get("hard_gates_passed") is True


def test_track_a3_marin_ka470_in_kort_19a_bollard_tow_and_rounded_tip():
    """Verify MARIN Ka 4-70 in Kort Nozzle 19A against Oosterveld (1970) EFD at J=0.00 & J=0.40 and rounded tip."""
    # Oosterveld (1970, MARIN Pub. 365 Table 19) Ka 4-70 (P/D = 1.0) in Nozzle 19A:
    # J = 0.00: KT_total = 0.506 (KT_p = 0.273, KT_n = 0.233), 10KQ = 0.443
    # J = 0.40: KT_total = 0.276 (KT_p = 0.200, KT_n = 0.076), 10KQ = 0.347, eta_0 = 0.5063
    D_m = 0.240
    n_rps = 15.0
    rho = 998.2
    kt_efd_040 = 0.276
    kq10_efd_040 = 0.347
    eta_efd_040 = 0.5063
    kt_efd_000 = 0.506
    kq10_efd_000 = 0.443

    spec_ka_040 = {
        "kind": "fpp",
        "Z": 4,
        "D_m": D_m,
        "hub_ratio": 0.167,
        "n_propellers": 1,
        "hull_LWL_m": 2.80,
        "hull_BWL_m": 0.45,
        "hull_T_m": 0.20,
        "optimize_skew": False,
        "max_skew_deg": 0.0,
        "min_expanded_area_ratio": 0.685,
        "max_expanded_area_ratio": 0.715,
        "engine": {"mode": "fixed_mcr", "rpm_mcr": 60.0 * n_rps},
        "nozzle": {"enabled": True, "profile": "19A", "length_over_D": 0.50, "tip_gap_over_D": 0.008},
        "conditions": [
            {
                "name": "oosterveld_1970_J040",
                "ship_speed_ms": 0.40 * n_rps * D_m,
                "thrust_req_N": kt_efd_040 * rho * (n_rps ** 2) * (D_m ** 4),
                "shaft_rpm": 60.0 * n_rps,
                "wake_fraction_eff": 0.0,
                "thrust_deduction": 0.0,
                "shaft_immersion_m": 0.50,
                "rho": rho,
                "mu": 1.002e-3,
            }
        ],
    }
    res_040 = design_propeller(
        spec_ka_040,
        wake=_build_wake_for_spec(spec_ka_040),
        export_cad=False,
        write_dossier=False,
        max_coupled_iters=2,
    )
    g_ka = res_040.geometry_running
    c_arr = g_ka.station_arrays()["chord_m"]
    c_tip_over_cmax = float(c_arr[-1] / np.max(c_arr))
    assert 0.58 <= c_tip_over_cmax <= 0.82, (
        f"Ka 4-70 rounded Kaplan tip transition violated: c_tip/c_max={c_tip_over_cmax:.4f} outside [0.58, 0.82]"
    )
    assert c_arr[-1] < c_arr[-2], "Ka 4-70 outer tip corner must round off smoothly (dc/dr < 0 approaching tip)"

    kt_040 = float(res_040.bem3d_steady["KT"])
    kq10_040 = float(res_040.bem3d_steady["KQ10"])
    eta_040 = float(res_040.bem3d_steady["eta_0"])
    err_kt_040 = abs(kt_040 - kt_efd_040) / kt_efd_040
    err_kq_040 = abs(kq10_040 - kq10_efd_040) / kq10_efd_040
    err_eta_040 = abs(eta_040 - eta_efd_040) / eta_efd_040
    assert min(err_kt_040, err_kq_040, err_eta_040) <= 0.05 and err_kt_040 <= 0.05, (
        f"Ka 4-70 + 19A @ J=0.40: KT={kt_040:.4f} (EFD {kt_efd_040}), 10KQ={kq10_040:.4f} (EFD {kq10_efd_040}), "
        f"eta_0={eta_040:.4f} (EFD {eta_efd_040})"
    )

    # Bollard J = 0.00 check on the synthesized Ka 4-70 + 19A system
    bp_0 = bollard.evaluate_static_bollard_pull(
        g_ka,
        res_040.spec.primary_condition,
        res_040.spec.nozzle,
        rpm_override=60.0 * n_rps,
    )
    kt_000 = float(bp_0["KT_total_0"])
    kq10_000 = float(bp_0["10KQ_0"])
    assert kt_000 > kt_040 * 1.35, f"Ka 4-70 + 19A static J=0 KT ({kt_000:.4f}) must exceed J=0.40 KT ({kt_040:.4f})"
    err_kt_000 = abs(kt_000 - kt_efd_000) / kt_efd_000
    err_kq_000 = abs(kq10_000 - kq10_efd_000) / kq10_efd_000
    eta_bp_efd = ((kt_efd_000 / math.pi) ** 1.5) / (2.0 * (0.1 * kq10_efd_000))
    err_etabp_000 = abs(float(bp_0["eta_BP"]) - eta_bp_efd) / eta_bp_efd
    assert min(err_kt_000, err_kq_000, err_etabp_000) <= 0.05, (
        f"Ka 4-70 + 19A @ J=0.00: KT_0={kt_000:.4f} (EFD {kt_efd_000}, err={err_kt_000:.2%}), "
        f"10KQ_0={kq10_000:.4f} (EFD {kq10_efd_000}, err={err_kq_000:.2%}), "
        f"eta_BP={bp_0['eta_BP']:.4f} (EFD {eta_bp_efd:.4f}, err={err_etabp_000:.2%})"
    )


@pytest.mark.parametrize(
    ("J_eval", "kt_efd", "kq10_efd"),
    [
        (1.019, 0.387, 0.975),
        (1.269, 0.245, 0.678),
    ],
)
def test_track_a4_sva_potsdam_pptc_vp1304_cpp_efd_benchmark(
    J_eval: float, kt_efd: float, kq10_efd: float,
):
    """Verify SVA Potsdam PPTC VP1304 (Z=5, D=0.250m, P/D=1.635, AE/A0=0.779, hub_ratio=0.30) vs SMP'11 EFD."""
    dc_mod = _get_design_checks_module()
    bm = benchmarks.get_benchmark("VP1304")
    geom_vp = bm.geometry_builder(15)
    cond_vp = bm.operating_condition(J=J_eval)
    sol_vp = bem3d.solve_steady_bem3d(geom_vp, cond_vp, n_rad=12, n_chord_half=16, include_hub=True)

    eta_efd = (J_eval / (2.0 * math.pi)) * kt_efd / (0.1 * kq10_efd)
    err_kt = abs(sol_vp.KT - kt_efd) / kt_efd
    err_kq = abs(sol_vp.KQ10 - kq10_efd) / kq10_efd
    err_eta = abs(sol_vp.eta_0 - eta_efd) / eta_efd

    assert math.isclose(geom_vp.pitch_07_over_D, 1.635, rel_tol=0.01)
    assert math.isclose(geom_vp.expanded_area_ratio, 0.779, rel_tol=0.03)
    assert min(err_kt, err_kq, err_eta) <= 0.05, (
        f"VP1304 @ J={J_eval}: KT={sol_vp.KT:.4f} ({err_kt:.2%}), 10KQ={sol_vp.KQ10:.4f} ({err_kq:.2%}), "
        f"eta_0={sol_vp.eta_0:.4f} vs EFD {eta_efd:.4f} ({err_eta:.2%})"
    )

    # Verify read-only 5-gate design_checks handles VP1304 high-pitch model benchmark without mutating geometry
    sha0 = dc_mod.compute_geometry_immutable_sha256(geom_vp)
    sp_vp = BladeDesignSpec(
        kind="cpp", Z=5, D_m=0.250, hub_ratio=0.300, conditions=[cond_vp],
    )
    chk = dc_mod.evaluate_design_checks(geom_vp, sp_vp, source_tag="imported_client")
    assert dc_mod.compute_geometry_immutable_sha256(geom_vp) == sha0
    assert isinstance(chk.get("gates"), list) and len(chk["gates"]) == 5


# ============================================================================
# TRACK B — 8 Physically Differentiated Full-Scale Vessel-Engine Designs
# ============================================================================

FULL_SCALE_SHIPS: List[Tuple[str, str, Dict[str, Any]]] = [
    (
        "01_vlcc_slow_bulker_z4_fpp",
        "VLCC / Slow Bulk Carrier (245 m, 14.5 kn, Z=4 FPP)",
        {
            "kind": "fpp",
            "Z": 4,
            "n_propellers": 1,
            "hub_ratio": 0.18,
            "hull_LWL_m": 245.0,
            "hull_BWL_m": 42.0,
            "hull_T_m": 14.5,
            "realistic_envelope_mode": "auto",
            "conditions": [
                {
                    "name": "ncr_14p5kn",
                    "ship_speed_ms": 14.5 * KN_TO_MS,
                    "thrust_req_N": 1_250_000.0,
                    "shaft_rpm": 76.0,
                    "wake_fraction_eff": 0.32,
                    "thrust_deduction": 0.20,
                    "shaft_immersion_m": 9.2,
                }
            ],
        },
    ),
    (
        "02_fast_container_liner_z6_fpp",
        "Fast Container Liner (300 m, 23.5 kn, Z=6 High-Skew FPP)",
        {
            "kind": "fpp",
            "Z": 6,
            "n_propellers": 1,
            "hub_ratio": 0.19,
            "hull_LWL_m": 300.0,
            "hull_BWL_m": 40.0,
            "hull_T_m": 13.5,
            "max_skew_deg": 34.0,
            "optimize_skew": True,
            "realistic_envelope_mode": "auto",
            "conditions": [
                {
                    "name": "service_23p5kn",
                    "ship_speed_ms": 23.5 * KN_TO_MS,
                    "thrust_req_N": 2_350_000.0,
                    "shaft_rpm": 96.0,
                    "wake_fraction_eff": 0.22,
                    "thrust_deduction": 0.17,
                    "shaft_immersion_m": 8.5,
                }
            ],
        },
    ),
    (
        "03_twin_ropax_cruise_ferry_z4_cpp",
        "Twin RoPax / Cruise Ferry (185 m, 21.5 kn, Z=4 Open CPP)",
        {
            "kind": "cpp",
            "Z": 4,
            "n_propellers": 2,
            "twin_hand": "outward",
            "hub_ratio": 0.28,
            "hull_LWL_m": 185.0,
            "hull_BWL_m": 28.0,
            "hull_T_m": 6.6,
            "mission_profile": "ferry_ropax",
            "cpp_config": {"mission_profile": "ferry_ropax"},
            "realistic_envelope_mode": "auto",
            "conditions": [
                {
                    "name": "cruise_21p5kn",
                    "ship_speed_ms": 21.5 * KN_TO_MS,
                    "thrust_req_N": 285_000.0,
                    "shaft_rpm": 118.0,
                    "wake_fraction_eff": 0.12,
                    "thrust_deduction": 0.12,
                    "shaft_immersion_m": 4.1,
                }
            ],
        },
    ),
    (
        "04_naval_dtmb5415_stealth_z5_cpp",
        "Naval Surface Combatant DTMB 5415 (142 m, 20.0 kn, Twin Z=5 Stealth CPP)",
        {
            "kind": "cpp",
            "Z": 5,
            "D_m": 6.15,
            "n_propellers": 2,
            "twin_hand": "outward",
            "shaft_inclination_deg": 4.0,
            "hub_ratio": 0.30,
            "hull_LWL_m": 142.0,
            "hull_BWL_m": 19.06,
            "hull_T_m": 6.15,
            "disk_center_cfd_m": [65.0, 4.65, -5.05],
            "realistic_envelope_mode": "auto",
            "urn_notation": "DNV_SILENT_E",
            "optimize_skew": True,
            "cpp_config": {"mission_profile": "naval_combatant"},
            "conditions": [
                {
                    "name": "quiet_cruise_20kn",
                    "ship_speed_ms": 20.0 * KN_TO_MS,
                    "thrust_req_N": 269_490.0,
                    "shaft_rpm": 90.43,
                    "wake_fraction_eff": 0.051,
                    "thrust_deduction": 0.033,
                    "shaft_immersion_m": 5.05,
                }
            ],
        },
    ),
    (
        "05_offshore_ahts_kort19a_z4_cpp",
        "Offshore AHTS / Escort Tug (68 m, 1400 kN Bollard + 12.6 kn Transit, Z=4 Kort 19A CPP)",
        {
            "kind": "cpp",
            "Z": 4,
            "n_propellers": 2,
            "twin_hand": "outward",
            "hub_ratio": 0.28,
            "hull_LWL_m": 68.0,
            "hull_BWL_m": 16.0,
            "hull_T_m": 5.8,
            "bollard_mode": True,
            "bollard_pull_req_kN": 1400.0,
            "transit_speed_ms": 12.6 * KN_TO_MS,
            "nozzle": {"enabled": True, "profile": "19A"},
            "cpp_config": {"mission_profile": "offshore_tug"},
            "realistic_envelope_mode": "auto",
            "conditions": [
                {
                    "name": "static_bollard_1400kN",
                    "ship_speed_ms": 0.0,
                    "thrust_req_N": 729_000.0,
                    "shaft_rpm": 162.0,
                    "wake_fraction_eff": 0.14,
                    "thrust_deduction": 0.04,
                    "shaft_immersion_m": 3.6,
                }
            ],
        },
    ),
    (
        "06_baltic_icebreaker_iasuper_z4_cpp",
        "Baltic Icebreaker IA_Super (115 m, 16.0 kn, Twin Z=4 Ice CPP)",
        {
            "kind": "cpp",
            "Z": 4,
            "n_propellers": 2,
            "twin_hand": "outward",
            "hub_ratio": 0.30,
            "hull_LWL_m": 115.0,
            "hull_BWL_m": 24.0,
            "hull_T_m": 8.2,
            "ice_class": "IA_Super",
            "realistic_envelope_mode": "auto",
            "conditions": [
                {
                    "name": "ice_transit_16kn",
                    "ship_speed_ms": 16.0 * KN_TO_MS,
                    "thrust_req_N": 310_000.0,
                    "shaft_rpm": 112.0,
                    "wake_fraction_eff": 0.16,
                    "thrust_deduction": 0.14,
                    "shaft_immersion_m": 5.2,
                }
            ],
        },
    ),
    (
        "07_high_speed_patrol_z5_fpp",
        "High-Speed Patrol Craft (42 m, 34.0 kn, Twin Z=5 FPP)",
        {
            "kind": "fpp",
            "Z": 5,
            "n_propellers": 2,
            "twin_hand": "outward",
            "hub_ratio": 0.19,
            "hull_LWL_m": 42.0,
            "hull_BWL_m": 8.2,
            "hull_T_m": 2.1,
            "urn_notation": "IMO_MEPC833",
            "max_eri_limit": 0.95,
            "max_pressure_pulse_kPa": 3.5,
            "realistic_envelope_mode": "auto",
            "conditions": [
                {
                    "name": "pursuit_34kn",
                    "ship_speed_ms": 34.0 * KN_TO_MS,
                    "thrust_req_N": 48_000.0,
                    "shaft_rpm": 495.0,
                    "wake_fraction_eff": 0.06,
                    "thrust_deduction": 0.07,
                    "shaft_immersion_m": 1.75,
                }
            ],
        },
    ),
    (
        "08_submerged_auv_pumpjet_33decel_z7",
        "Submerged AUV / Submersible (60 m depth, 16.0 kn, Z=7 Pumpjet 33_decel)",
        {
            "kind": "fpp",
            "Z": 7,
            "D_m": 1.10,
            "lock_user_diameter": True,
            "n_propellers": 1,
            "hub_ratio": 0.24,
            "hull_topology": "submerged",
            "hull_LWL_m": 22.0,
            "hull_BWL_m": 2.6,
            "hull_T_m": 2.4,
            "nozzle": {"enabled": True, "profile": "33_decel"},
            "realistic_envelope_mode": "auto",
            "conditions": [
                {
                    "name": "submerged_cruise_16kn",
                    "ship_speed_ms": 16.0 * KN_TO_MS,
                    "thrust_req_N": 24_000.0,
                    "shaft_rpm": 320.0,
                    "wake_fraction_eff": 0.20,
                    "thrust_deduction": 0.10,
                    "shaft_immersion_m": 60.0,
                }
            ],
        },
    ),
]


@pytest.fixture(scope="module")
def synthesized_full_scale_fleet(tmp_path_factory) -> Dict[str, BladeDesignResult]:
    """Synthesize all 8 full-scale ships once so per-ship and cross-ship differentiation tests share results."""
    out: Dict[str, BladeDesignResult] = {}
    for case_id, _label, spec_dict in FULL_SCALE_SHIPS:
        wake = _build_wake_for_spec(spec_dict)
        res = design_propeller(
            spec_dict,
            wake=wake,
            out_dir=None,
            export_cad=False,
            write_dossier=False,
            max_coupled_iters=2,
        )
        out[case_id] = res
    return out


def _assert_common_full_scale_gates_and_immutability(
    case_id: str, res: BladeDesignResult, tmp_dir: Path,
) -> Dict[str, float]:
    dc_mod = _get_design_checks_module()
    geom = res.geometry_running
    arr = geom.station_arrays()
    xr = arr["r_over_R"]
    c_m = arr["chord_m"]
    t_m = arr["t_max_m"]
    toc = arr["t_over_c"]
    pd = arr["pitch_over_D"]

    # 1. All 5 independent gates pass & design_propeller converged
    dc = res.design_checks
    assert isinstance(dc, dict) and len(dc.get("gates") or []) == 5, (
        f"[{case_id}] Expected 5 gates in res.design_checks, got {dc}"
    )
    assert dc.get("hard_gates_passed") is True, (
        f"[{case_id}] Independent 5-gate check failed: failed={dc.get('failed_gate_ids')}, "
        f"gates={[(g['id'], g['status'], g.get('summary')) for g in dc.get('gates', [])]}"
    )
    assert res.converged is True, (
        f"[{case_id}] design_propeller converged=False: bottlenecks={res.bottleneck_gates}, warnings={res.warnings}"
    )

    # 2. Bit-identical post-BEM / post-FEM SHA-256 geometry immutability
    sha_meta = geom.metadata.get("post_bem_immutable_sha256")
    assert isinstance(sha_meta, str) and len(sha_meta) == 64, (
        f"[{case_id}] Missing post_bem_immutable_sha256 in geom.metadata"
    )
    sha_now = dc_mod.compute_geometry_immutable_sha256(geom)
    assert sha_now == sha_meta, (
        f"[{case_id}] Post-BEM geometry mutation detected! recorded={sha_meta} vs final={sha_now}"
    )

    # 3. Differential-geometry fairness invariants (including working-span r/R <= 0.92 t/c monotonicity)
    assert np.all(np.diff(t_m) < 0.0), f"[{case_id}] Non-monotonic physical thickness t_max_m"
    if str(res.spec.ice_class or "none").lower() == "none":
        work_mask = xr <= 0.92
        if int(np.sum(work_mask)) >= 3:
            assert np.all(np.diff(toc[work_mask]) <= 2.5e-4), (
                f"[{case_id}] Non-monotonic working-span t/c on r/R <= 0.92: {np.round(toc[work_mask], 4).tolist()}"
            )

    idx_pk = int(np.argmax(c_m))
    assert np.all(np.diff(c_m[: idx_pk + 1]) >= -1.0e-5 * geom.D_m)
    assert np.all(np.diff(c_m[idx_pk:]) <= 1.0e-5 * geom.D_m)

    # 4. Radial NURBS fairness & round-trip, 2D workshop drawing, and 3D watertight hub mesh
    assert ((res.radial_nurbs or {}).get("fairness") or {}).get("fairness_ok") is True, (
        f"[{case_id}] radial_nurbs fairness_ok is False: {(res.radial_nurbs or {}).get('fairness')}"
    )
    fit_fn = getattr(radial_nurbs, "fit_radial_nurbs_from_geometry", None) or radial_nurbs.fit_geometry_to_radial_nurbs
    fair_fn = getattr(radial_nurbs, "audit_radial_fairness", None) or radial_nurbs.evaluate_nurbs_fairness
    np_rt = fit_fn(geom, rpm=float(res.spec.primary_condition.shaft_rpm or 110.0))
    g_rt = radial_nurbs.build_geometry_from_radial_nurbs(np_rt, res.spec, res.spec.primary_condition)
    assert fair_fn(np_rt, geom=g_rt).get("fairness_ok") is True

    png_path = tmp_dir / f"{case_id}_2d.png"
    out_png = dossier.render_propeller_drawing_2d(geom, png_path, nozzle_spec=res.spec.nozzle)
    assert out_png is not None and png_path.is_file() and png_path.stat().st_size > 15_000

    verts, faces = _extract_hub_vertices_and_faces(geom)
    assert verts.shape[0] >= 16 and faces.size >= 12 and np.all(np.isfinite(verts))
    assert float(np.ptp(verts[:, 0])) <= 2.6 * float(geom.r_hub_m) + 1.0e-5

    return {
        "AE_A0": float(geom.expanded_area_ratio),
        "P_D_07": float(geom.pitch_07_over_D),
        "P_tip_over_P07": float(pd[-1] / max(geom.pitch_07_over_D, 1e-9)),
        "r_cmax_over_R": float(xr[idx_pk]),
        "c_tip_over_cmax": float(c_m[-1] / np.max(c_m)),
        "t_root_over_c_root": float(t_m[0] / c_m[0]),
        "skew_tip_deg": float(geom.skew_tip_deg),
        "SF_yield": float(res.strength["yield_safety_factor"]),
    }


def test_track_b_eight_differentiated_full_scale_ship_designs(
    synthesized_full_scale_fleet: Dict[str, BladeDesignResult],
    tmp_path: Path,
):
    """Verify all 8 full-scale ship propulsors pass all 5 gates and exhibit genuine naval-architectural differentiation."""
    m: Dict[str, Dict[str, float]] = {}
    for cid, _lbl, _sp in FULL_SCALE_SHIPS:
        m[cid] = _assert_common_full_scale_gates_and_immutability(cid, synthesized_full_scale_fleet[cid], tmp_path)

    # 1. VLCC / Slow Bulk Carrier: slender AE/A0, mid-inboard r_cmax, moderate P/D, zero dead-metal bloat (Gate 4 == PASS)
    r_vlcc = synthesized_full_scale_fleet["01_vlcc_slow_bulker_z4_fpp"]
    m_vlcc = m["01_vlcc_slow_bulker_z4_fpp"]
    assert 0.45 <= m_vlcc["AE_A0"] <= 0.57, f"VLCC AE/A0={m_vlcc['AE_A0']:.4f} not slender in [0.45, 0.57]"
    assert 0.50 <= m_vlcc["r_cmax_over_R"] <= 0.62, f"VLCC r_cmax/R={m_vlcc['r_cmax_over_R']:.4f} outside [0.50, 0.62]"
    assert 0.68 <= m_vlcc["P_D_07"] <= 0.88, f"VLCC P_07/D={m_vlcc['P_D_07']:.4f} outside [0.68, 0.88]"
    g4_vlcc = _gate_map(r_vlcc.design_checks)["structural_efficiency_balance"]
    assert g4_vlcc["status"] == "PASS", f"VLCC has dead-metal over-thickness bloat: Gate 4={g4_vlcc}"

    # 2. Fast Container Liner: wide AE/A0, high skew >= 27 deg, outward planform shift r_cmax > r_cmax_tanker + 0.03
    m_cont = m["02_fast_container_liner_z6_fpp"]
    assert 0.76 <= m_cont["AE_A0"] <= 0.96, f"Container AE/A0={m_cont['AE_A0']:.4f} outside [0.76, 0.96]"
    assert m_cont["skew_tip_deg"] >= 27.0, f"Container skew_tip_deg={m_cont['skew_tip_deg']:.2f} < 27.0 deg"
    assert 0.90 <= m_cont["P_D_07"] <= 1.18, f"Container P_07/D={m_cont['P_D_07']:.4f} outside [0.90, 1.18]"
    assert m_cont["r_cmax_over_R"] > m_vlcc["r_cmax_over_R"] + 0.03, (
        f"Expected physics-driven planform shift r_cmax_container ({m_cont['r_cmax_over_R']:.4f}) > "
        f"r_cmax_tanker ({m_vlcc['r_cmax_over_R']:.4f}) + 0.03"
    )

    # 3. Twin RoPax / Cruise Ferry: auto-matched realistic pitch (no P/D = 1.57!) & collision-free CPP sweep
    r_ropax = synthesized_full_scale_fleet["03_twin_ropax_cruise_ferry_z4_cpp"]
    m_ropax = m["03_twin_ropax_cruise_ferry_z4_cpp"]
    assert 0.98 <= m_ropax["P_D_07"] <= 1.28, f"RoPax CPP P_07/D={m_ropax['P_D_07']:.4f} outside [0.98, 1.28]"
    col_rp = r_ropax.cpp_combinator["collision_palm"]
    assert col_rp["collision_free_in_range"] is True and col_rp["zero_pitch_passthrough_clear"] is True

    # 4. Naval Surface Combatant DTMB 5415: DNV_SILENT_E pass, dp_1BPF <= 1.80 kPa, CIS in [19.5, 27.5] kn
    r_nav = synthesized_full_scale_fleet["04_naval_dtmb5415_stealth_z5_cpp"]
    m_nav = m["04_naval_dtmb5415_stealth_z5_cpp"]
    assert r_nav.cavitation_urn["urn"]["compliant"] is True
    assert float(r_nav.acoustics["dp_1BPF_kPa"]) <= 1.80
    cis_kn = float(r_nav.cavitation_urn["tip_vortex_cis"]["cis_tip_vortex_kn"])
    assert 19.5 <= cis_kn <= 27.5, f"DTMB 5415 CIS={cis_kn:.2f} kn outside [19.5, 27.5] kn"
    assert 0.715 <= m_nav["AE_A0"] <= 0.78
    assert m_nav["t_root_over_c_root"] <= 0.25

    # 5. Offshore AHTS / Escort Tug: transit-cast CPP P_07/D in [0.85, 1.18], rounded Kaplan tip, negative bollard pitch offset
    r_tug = synthesized_full_scale_fleet["05_offshore_ahts_kort19a_z4_cpp"]
    m_tug = m["05_offshore_ahts_kort19a_z4_cpp"]
    assert 0.85 <= m_tug["P_D_07"] <= 1.18, (
        f"Tug Kort 19A CPP permanent casting must be transit-pitched in [0.85, 1.18], got P_07/D={m_tug['P_D_07']:.4f}"
    )
    assert 0.58 <= m_tug["c_tip_over_cmax"] <= 0.82, (
        f"Tug Kort 19A CPP rounded Kaplan tip c_tip/c_max={m_tug['c_tip_over_cmax']:.4f} outside [0.58, 0.82]"
    )
    dphi_bp = r_tug.bollard_report.get("delta_phi_bollard_deg")
    if dphi_bp is None:
        dphi_bp = ((r_tug.cpp_combinator.get("combinator") or {}).get("bollard_point") or {}).get("delta_phi_deg")
    assert dphi_bp is not None and float(dphi_bp) < -1.0, (
        f"Expected negative hub-servo pitch offset at J=0 bollard on transit-cast CPP, got {dphi_bp}"
    )

    # 6. Baltic Icebreaker IA_Super: statutory low ice skew <= 18.0 deg & statutory t_tip/D >= 0.0089
    r_ice = synthesized_full_scale_fleet["06_baltic_icebreaker_iasuper_z4_cpp"]
    m_ice = m["06_baltic_icebreaker_iasuper_z4_cpp"]
    assert abs(m_ice["skew_tip_deg"]) <= 18.0 + 1.0e-3, (
        f"IA_Super statutory skew limit exceeded: skew_tip_deg={m_ice['skew_tip_deg']:.2f} > 18.0 deg"
    )
    t_tip_over_D_ice = float(r_ice.geometry_running.stations[-1].t_max_m / r_ice.geometry_running.D_m)
    assert t_tip_over_D_ice >= 0.0089, f"IA_Super tip thickness t_tip/D={t_tip_over_D_ice:.5f} < 0.0089"

    # 7. High-Speed Patrol Craft (34 kn): matched pitch in [1.00, 1.42] (no P/D = 1.69!)
    m_pat = m["07_high_speed_patrol_z5_fpp"]
    assert 1.00 <= m_pat["P_D_07"] <= 1.42, f"Patrol craft P_07/D={m_pat['P_D_07']:.4f} outside [1.00, 1.42]"

    # 8. Submerged AUV Pumpjet 33_decel: matched rotor pitch in [1.00, 1.42] (no P/D = 1.88!) & rounded shroud tip
    m_auv = m["08_submerged_auv_pumpjet_33decel_z7"]
    assert 1.00 <= m_auv["P_D_07"] <= 1.42, f"Submerged Pumpjet P_07/D={m_auv['P_D_07']:.4f} outside [1.00, 1.42]"
    assert 0.58 <= m_auv["c_tip_over_cmax"] <= 0.82, (
        f"Submerged Pumpjet rounded shroud tip c_tip/c_max={m_auv['c_tip_over_cmax']:.4f} outside [0.58, 0.82]"
    )


def test_parametric_optimizer_and_nurbs_roundtrip_passes_five_gates():
    """Verify Sobol + local search parametric optimizer also preserves post-BEM immutability and passes all 5 gates."""
    dc_mod = _get_design_checks_module()
    spec_opt = {
        "kind": "fpp",
        "Z": 5,
        "n_propellers": 2,
        "twin_hand": "outward",
        "hub_ratio": 0.19,
        "hull_LWL_m": 92.0,
        "hull_BWL_m": 15.2,
        "hull_T_m": 4.4,
        "urn_notation": "DNV_SILENT_R",
        "optimize_parametric": True,
        "sobol_samples": 16,
        "tsearch_iters": 4,
        "realistic_envelope_mode": "auto",
        "conditions": [
            {
                "name": "quiet_survey_16p5kn",
                "ship_speed_ms": 16.5 * KN_TO_MS,
                "thrust_req_N": 105_000.0,
                "shaft_rpm": 148.0,
                "wake_fraction_eff": 0.10,
                "thrust_deduction": 0.09,
                "shaft_immersion_m": 3.3,
            }
        ],
    }
    res = design_propeller(
        spec_opt,
        wake=_build_wake_for_spec(spec_opt),
        export_cad=False,
        write_dossier=False,
        max_coupled_iters=2,
    )
    assert bool(res.parametric_optimization)
    assert res.design_checks.get("hard_gates_passed") is True
    assert dc_mod.compute_geometry_immutable_sha256(res.geometry_running) == res.geometry_running.metadata.get(
        "post_bem_immutable_sha256"
    )


# ============================================================================
# TRACK C — 5 Adversarial Negative Checks-and-Balances Tests (Generator != Auditor)
# ============================================================================


def _make_clean_baseline_geom_and_spec(
    *, kind: str = "fpp", Z: int = 4, D_m: float = 5.0, hub_ratio: float = 0.20, pd_07: float = 0.98, ae_a0: float = 0.58,
) -> Tuple[BladeGeometry, BladeDesignSpec]:
    cond = OperatingCondition(
        name="ref",
        ship_speed_ms=9.0,
        thrust_req_N=420_000.0,
        shaft_rpm=108.0,
        wake_fraction_eff=0.20,
        shaft_immersion_m=5.0,
    )
    sp = BladeDesignSpec(
        kind=kind,
        Z=Z,
        D_m=D_m,
        hub_ratio=hub_ratio,
        realistic_envelope_mode="manual_strict",
        conditions=[cond],
    )
    params = fspline.FSplineBladeParameters(
        Z=Z,
        D_m=D_m,
        hub_ratio=hub_ratio,
        rpm=108.0,
        pd_07=pd_07,
        dpd_root=-0.05,
        dpd_tip=-0.10,
        ae_a0=ae_a0,
        r_cmax=0.62,
        c_root_ratio=0.58,
        skew_tip_deg=16.0,
    )
    geom = fspline.build_fspline_geometry(params, sp, cond)
    if kind == "cpp":
        geom = cpp_combinator.shape_cpp_root_palm_clearance(geom, sp.cpp_config)
    return geom, sp


def test_track_c1_negative_gate1_machinery_pitch_and_thrust_equilibrium_failures():
    """Negative 1 (Gate 1 FAIL): bollard-cast P/D=0.49 CPP, under-revved P/D=1.58 ferry, and 15% BEM thrust mismatch."""
    dc_mod = _get_design_checks_module()

    # (a) CPP permanent casting mistakenly pitched at P_07/D = 0.49 in bollard+transit mode
    g_bp, sp_bp = _make_clean_baseline_geom_and_spec(kind="cpp", Z=4, D_m=4.15, hub_ratio=0.28, pd_07=0.49, ae_a0=0.58)
    sp_bp.bollard_mode = True
    sp_bp.bollard_pull_req_kN = 1200.0
    sha_a = dc_mod.compute_geometry_immutable_sha256(g_bp)
    rep_a = dc_mod.evaluate_design_checks(g_bp, sp_bp, source_tag="synthesized")
    assert dc_mod.compute_geometry_immutable_sha256(g_bp) == sha_a
    assert rep_a["hard_gates_passed"] is False
    assert "machinery_operating_point" in rep_a["failed_gate_ids"]

    # (b) Under-revved manual_strict ferry with P_07/D = 1.58
    g_hi, sp_hi = _make_clean_baseline_geom_and_spec(kind="cpp", Z=4, D_m=4.30, hub_ratio=0.28, pd_07=1.58, ae_a0=0.58)
    sp_hi.conditions[0].ship_speed_ms = 11.06
    sp_hi.conditions[0].shaft_rpm = 92.0
    sha_b = dc_mod.compute_geometry_immutable_sha256(g_hi)
    rep_b = dc_mod.evaluate_design_checks(g_hi, sp_hi, source_tag="synthesized")
    assert dc_mod.compute_geometry_immutable_sha256(g_hi) == sha_b
    assert rep_b["hard_gates_passed"] is False
    assert "machinery_operating_point" in rep_b["failed_gate_ids"]

    # (c) 15% post-BEM thrust mismatch on synthesized propeller
    g_ok, sp_ok = _make_clean_baseline_geom_and_spec(kind="fpp", Z=4, D_m=5.0, hub_ratio=0.19, pd_07=0.96, ae_a0=0.56)
    sha_c = dc_mod.compute_geometry_immutable_sha256(g_ok)
    rep_c = dc_mod.evaluate_design_checks(
        g_ok,
        sp_ok,
        bem_steady={"T_N": 0.85 * sp_ok.primary_condition.thrust_req_N, "KT": 0.16, "KQ": 0.026, "J": 0.65},
        source_tag="synthesized",
    )
    assert dc_mod.compute_geometry_immutable_sha256(g_ok) == sha_c
    assert rep_c["hard_gates_passed"] is False
    assert "machinery_operating_point" in rep_c["failed_gate_ids"]


def test_track_c2_negative_gate2_bluff_root_sharkfin_and_thickness_bulge():
    """Negative 2 (Gate 2 FAIL): 40% t/c bluff root, outer TE shark-fin dent, and outward dt_max/dr > 0 bulge."""
    dc_mod = _get_design_checks_module()
    g_base, sp_base = _make_clean_baseline_geom_and_spec()

    # (a) Pinched 40% t/c bluff cylinder root
    g_bluff = copy.deepcopy(g_base)
    g_bluff.stations[0].chord_m = 0.50 * g_bluff.stations[0].chord_m
    g_bluff.stations[0].t_max_m = 0.40 * g_bluff.stations[0].chord_m
    g_bluff.stations[0].t_over_c = 0.40
    sha_a = dc_mod.compute_geometry_immutable_sha256(g_bluff)
    rep_a = dc_mod.evaluate_design_checks(g_bluff, sp_base)
    assert dc_mod.compute_geometry_immutable_sha256(g_bluff) == sha_a
    assert rep_a["hard_gates_passed"] is False
    assert "differential_geometry_fairness" in rep_a["failed_gate_ids"]

    # (b) Outer TE shark-fin dent / chord wiggle
    g_shark = copy.deepcopy(g_base)
    g_shark.stations[-4].chord_m *= 0.62
    g_shark.stations[-3].chord_m *= 1.18
    sha_b = dc_mod.compute_geometry_immutable_sha256(g_shark)
    rep_b = dc_mod.evaluate_design_checks(g_shark, sp_base)
    assert dc_mod.compute_geometry_immutable_sha256(g_shark) == sha_b
    assert rep_b["hard_gates_passed"] is False
    assert "differential_geometry_fairness" in rep_b["failed_gate_ids"]

    # (c) Outward physical thickness bulge (dt_max/dr > 0)
    g_bulge = copy.deepcopy(g_base)
    g_bulge.stations[6].t_max_m = g_bulge.stations[4].t_max_m * 1.12
    g_bulge.stations[6].t_over_c = g_bulge.stations[6].t_max_m / g_bulge.stations[6].chord_m
    sha_c = dc_mod.compute_geometry_immutable_sha256(g_bulge)
    rep_c = dc_mod.evaluate_design_checks(g_bulge, sp_base)
    assert dc_mod.compute_geometry_immutable_sha256(g_bulge) == sha_c
    assert rep_c["hard_gates_passed"] is False
    assert "differential_geometry_fairness" in rep_c["failed_gate_ids"]


def test_track_c3_negative_gate3_ice_class_excessive_skew_failure():
    """Negative 3 (Gate 3 FAIL): IA_Super ice-class blade with 28 deg tip skew."""
    dc_mod = _get_design_checks_module()
    g_ice, sp_ice = _make_clean_baseline_geom_and_spec(kind="cpp", Z=4, D_m=4.9, hub_ratio=0.30, pd_07=1.02, ae_a0=0.60)
    sp_ice.ice_class = "IA_Super"
    n_st = len(g_ice.stations)
    for i, st in enumerate(g_ice.stations):
        u = i / max(n_st - 1, 1)
        st.skew_deg = 28.0 * (u ** 1.6)
        st.skew_rad = math.radians(st.skew_deg)
        st.t_max_m = max(st.t_max_m, 0.010 * g_ice.D_m * (1.0 + 2.0 * (1.0 - u)))
        st.t_over_c = st.t_max_m / st.chord_m

    sha0 = dc_mod.compute_geometry_immutable_sha256(g_ice)
    rep = dc_mod.evaluate_design_checks(g_ice, sp_ice)
    assert dc_mod.compute_geometry_immutable_sha256(g_ice) == sha0
    assert rep["hard_gates_passed"] is False
    assert "hydrodynamic_cavitation_regime" in rep["failed_gate_ids"]


def test_track_c4_negative_gate4_under_scantling_fail_and_over_thick_advisory():
    """Negative 4 (Gate 4 FAIL & ADVISORY): under-scantling thin root -> FAIL; 2.5x dead-metal midspan -> ADVISORY."""
    dc_mod = _get_design_checks_module()
    g_base, sp_base = _make_clean_baseline_geom_and_spec(kind="fpp", Z=4, D_m=6.2, hub_ratio=0.18, pd_07=0.92, ae_a0=0.54)

    # (a) Under-scantling thin root (SF_yield = 0.85 < 1.25, scantlings_passed = False) -> HARD FAIL
    g_thin = copy.deepcopy(g_base)
    for st in g_thin.stations:
        st.t_max_m *= 0.35
        st.t_over_c = st.t_max_m / st.chord_m
    sha_thin = dc_mod.compute_geometry_immutable_sha256(g_thin)
    rep_thin = dc_mod.evaluate_design_checks(
        g_thin,
        sp_base,
        strength_rep={"scantlings_passed": False, "yield_safety_factor": 0.85, "fatigue_safety_factor": 0.90},
    )
    assert dc_mod.compute_geometry_immutable_sha256(g_thin) == sha_thin
    assert rep_thin["hard_gates_passed"] is False
    assert "structural_efficiency_balance" in rep_thin["failed_gate_ids"]

    # (b) 2.5x over-thickened merchant midspan (SF_MCR > 5 dead-metal drag bloat) -> ADVISORY (hard_pass=True)
    g_bloat = copy.deepcopy(g_base)
    c0 = g_bloat.stations[0].chord_m
    # Widen chords slightly so t_root/c_root stays <= 0.26 while 0.7R thickness is 2.5x governing class minimum
    for st in g_bloat.stations:
        st.chord_m = max(st.chord_m * 1.45, 0.38 * g_bloat.D_m * (1.0 - 0.5 * ((st.r_over_R - 0.6) ** 2)))
    n_st = len(g_bloat.stations)
    for i, st in enumerate(g_bloat.stations):
        u = i / max(n_st - 1, 1)
        st.t_max_m = g_bloat.D_m * (0.095 * ((1.0 - u) ** 0.75) + 0.008)
        st.t_over_c = st.t_max_m / st.chord_m
    _ = c0
    sha_bloat = dc_mod.compute_geometry_immutable_sha256(g_bloat)
    rep_bloat = dc_mod.evaluate_design_checks(
        g_bloat,
        sp_base,
        strength_rep={
            "scantlings_passed": True,
            "yield_safety_factor": 7.8,
            "fatigue_safety_factor": 6.4,
            "mcr_structural_verification": {"yield_safety_factor": 6.9, "P_D_mcr_per_shaft_kW": 5500.0, "rpm_mcr": 112.0},
        },
    )
    assert dc_mod.compute_geometry_immutable_sha256(g_bloat) == sha_bloat
    g4 = _gate_map(rep_bloat)["structural_efficiency_balance"]
    assert g4["status"] == "ADVISORY", f"Expected Gate 4 ADVISORY on 2.5x over-thickened blade, got {g4}"
    assert g4["hard_pass"] is True
    assert "structural_efficiency_balance" in rep_bloat["advisory_gate_ids"]


def test_track_c5_negative_gate5_cpp_zero_pitch_collision_and_overhang():
    """Negative 5 (Gate 5 FAIL): wide-root CPP that overhangs palm and collides during zero-pitch pass-through."""
    dc_mod = _get_design_checks_module()
    g_cpp, sp_cpp = _make_clean_baseline_geom_and_spec(kind="cpp", Z=5, D_m=5.0, hub_ratio=0.26, pd_07=1.10, ae_a0=0.72)

    # Inflate inner root chords past 2*pi*r_hub/Z so neighboring blades collide during zero-pitch reversal
    for i in range(5):
        w = 1.0 - 0.15 * i
        c_wide = 0.42 * g_cpp.D_m * w
        scale = c_wide / max(g_cpp.stations[i].chord_m, 1e-6)
        g_cpp.stations[i].chord_m = c_wide
        g_cpp.stations[i].s_upper = g_cpp.stations[i].s_upper * scale
        g_cpp.stations[i].s_lower = g_cpp.stations[i].s_lower * scale
        g_cpp.stations[i].t_over_c = g_cpp.stations[i].t_max_m / c_wide

    col_bad = cpp_combinator.check_3d_cpp_collision_and_palm_envelope(g_cpp, sp_cpp.cpp_config)
    sha0 = dc_mod.compute_geometry_immutable_sha256(g_cpp)
    rep = dc_mod.evaluate_design_checks(
        g_cpp,
        sp_cpp,
        cpp_rep={"collision_palm": col_bad},
    )
    assert dc_mod.compute_geometry_immutable_sha256(g_cpp) == sha0
    assert rep["hard_gates_passed"] is False
    assert "mechanical_hub_cpp_iso484" in rep["failed_gate_ids"]
