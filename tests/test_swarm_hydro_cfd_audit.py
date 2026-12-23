"""Comprehensive physics & numerical audit suite for hydrostatics, intact stability,
naval-architecture extrapolation & powering, ocean waves, boundary-layer y+,
Roache 3-grid GCI, wake harmonics, and 3-D vortex invariants (Q, -lambda_2)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml

from hullres import (
    autosize as az,
    bois,
    boundaries as bnd,
    checks,
    flowfield,
    gci as gci_mod,
    hydrostatics as hydro,
    motion_dfbi,
    naval_arch as na,
    post_pyfluent as post,
    powering as pw,
    sanity,
    solver_pyfluent as sol,
    stability as stb,
    tank,
    theory,
    units,
    wake,
    waves,
    yplus as yp,
)

ROOT = Path(__file__).resolve().parents[1]
OWNED_MODULES = (
    "hydrostatics.py",
    "stability.py",
    "powering.py",
    "naval_arch.py",
    "post_pyfluent.py",
    "motion_dfbi.py",
    "waves.py",
    "yplus.py",
    "bois.py",
    "autosize.py",
    "tank.py",
    "boundaries.py",
    "solver_pyfluent.py",
    "meshing_pyfluent.py",
    "flowfield.py",
    "wake.py",
    "gci.py",
    "theory.py",
    "units.py",
    "checks.py",
    "sanity.py",
)


def _triangular_prism_hull(L: float = 6.0, B: float = 1.2, T_keel: float = 0.6, D_top: float = 1.0) -> trimesh.Trimesh:
    """Exact V-wedge prism: y(z) = +/- (B/2) * (z + T_keel) / T_keel at z = -T_keel .. D_top - T_keel."""
    z_keel = -T_keel
    z_deck = D_top - T_keel
    hb_deck = 0.5 * B * (D_top / T_keel)
    x0, x1 = -0.5 * L, 0.5 * L
    verts = np.array(
        [
            [x0, 0.0, z_keel],
            [x0, hb_deck, z_deck],
            [x0, -hb_deck, z_deck],
            [x1, 0.0, z_keel],
            [x1, hb_deck, z_deck],
            [x1, -hb_deck, z_deck],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 1],  # bow cap (-x)
            [3, 4, 5],  # stern cap (+x)
            [0, 1, 4],
            [0, 4, 3],  # starboard side
            [0, 3, 5],
            [0, 5, 2],  # port side
            [1, 2, 5],
            [1, 5, 4],  # flat deck
        ],
        dtype=np.int64,
    )
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    trimesh.repair.fix_normals(m)
    assert m.is_watertight
    return m


# ==============================================================================
# 1. Hydrostatics & Intact Stability Audit
# ==============================================================================
def test_divergence_hydrostatics_vwedge_and_waterplane_inertias():
    L, B, T = 6.0, 1.2, 0.6
    wedge = _triangular_prism_hull(L=L, B=B, T_keel=T, D_top=1.0)
    h = hydro.hydrostatics_at(wedge, 0.0, rho=1025.0, g=9.81)

    # Exact closed-form V-wedge properties at z_wl = 0 (draft T):
    # VOLM = 0.5 * L * B * T, KB = 2/3 T, AWP = L * B, IT = L * B^3 / 12, IL = B * L^3 / 12
    vol_exact = 0.5 * L * B * T
    it_exact = L * (B ** 3) / 12.0
    il_exact = B * (L ** 3) / 12.0
    assert h.VOLM == pytest.approx(vol_exact, rel=1e-10)
    assert h.VCB == pytest.approx((2.0 / 3.0) * T, rel=1e-10)
    assert h.AWP == pytest.approx(L * B, rel=1e-10)
    assert h.IT == pytest.approx(it_exact, rel=1e-10)
    assert h.IL == pytest.approx(il_exact, rel=1e-10)
    assert h.BMT == pytest.approx(it_exact / vol_exact, rel=1e-10)
    assert h.BML == pytest.approx(il_exact / vol_exact, rel=1e-10)
    assert h.KMT == pytest.approx(h.VCB + h.BMT, rel=1e-12)
    assert h.KML == pytest.approx(h.VCB + h.BML, rel=1e-12)
    assert abs(h.LCB) < 1e-12 and abs(h.LCF) < 1e-12 and abs(h.TCF) < 1e-12

    # Vertex-on-waterline coincidence & near-top perturbation safety
    box = trimesh.creation.box(bounds=[[-2.0, -0.5, -0.4], [2.0, 0.5, 0.4]])
    box_sub = box.subdivide().subdivide()  # puts vertices directly at z = 0.0
    assert np.any(np.asarray(box_sub.vertices)[:, 2] == 0.0)
    hb = hydro.hydrostatics_at(box_sub, 0.0, rho=1000.0)
    assert hb.VOLM == pytest.approx(4.0 * 1.0 * 0.4, rel=1e-9)
    hb_near_top = hydro.hydrostatics_at(box_sub, 0.4 - 1e-9, rho=1000.0)
    assert hb_near_top.VOLM == pytest.approx(4.0 * 1.0 * 0.8, rel=1e-6)


def test_fast_inclined_buoyancy_matches_slice_mesh_plane_to_machine_precision():
    wedge = _triangular_prism_hull(L=5.0, B=1.4, T_keel=0.5, D_top=1.1)
    for phi_deg, trim_deg, h_off in ((15.0, 0.0, -0.05), (42.0, 3.5, 0.02), (-65.0, -4.0, -0.08)):
        phi, th = math.radians(phi_deg), math.radians(trim_deg)
        n = np.array([math.sin(th), -math.cos(th) * math.sin(phi), math.cos(th) * math.cos(phi)])
        vol_fast, cob_fast = stb._fast_inclined_buoyancy(wedge, n, h_off)
        sub_ref = stb._below(wedge, n, h_off)
        assert vol_fast == pytest.approx(float(abs(sub_ref.volume)), rel=1e-11)
        assert np.allclose(cob_fast, np.asarray(sub_ref.center_mass, dtype=float), atol=1e-11)


def test_horizontal_cylinder_exact_gz_0_to_90_deg_and_asymmetric_kmt():
    # Horizontal circular cylinder of radius R=1.0 m, length L=8.0 m:
    # For ANY heel phi in [0, 90 deg], buoyancy acts through cylinder axis (0, 0, 0),
    # keel is at z = -R = -1.0 -> KN(phi) = R * sin(phi) and GZ(phi) = (R - KG) * sin(phi)!
    R, L = 1.0, 8.0
    cyl = trimesh.creation.cylinder(
        radius=R,
        height=L,
        sections=180,
        transform=trimesh.transformations.rotation_matrix(math.pi / 2.0, [0.0, 1.0, 0.0]),
    )
    hyd = hydro.hydrostatics_at(cyl, -0.25, rho=1025.0).as_dict()
    kg = 0.65
    cg = stb.centre_of_gravity({"kg": kg, "lcg": 0.0, "tcg": 0.0}, hyd)
    gz = stb.gz_curve(cyl, hyd, cg, max_deg=90.0, step_deg=15.0)
    for phi_d, kn_v, gz_v in zip(gz["angles_deg"], gz["KN"], gz["GZ"]):
        s = math.sin(math.radians(phi_d))
        assert kn_v == pytest.approx(R * s, abs=4e-4)
        assert gz_v == pytest.approx((R - kg) * s, abs=4e-4)

    # Asymmetric hull (shifted in +y by +0.15 m so TCB != 0): KM_T_from_curve matches analytical KM_T
    asym_box = trimesh.creation.box(bounds=[[-2.0, -0.35, -0.3], [2.0, 0.65, 0.5]])
    h_asym = hydro.hydrostatics_at(asym_box, 0.0, rho=1000.0).as_dict()
    assert h_asym["TCB"] == pytest.approx(0.15, abs=1e-6)
    gz_asym = stb.gz_curve(asym_box, h_asym, {"kg": 0.30, "tcg": 0.15, "x_cfd": 0.0}, max_deg=30.0, step_deg=5.0)
    assert gz_asym["KM_T_from_curve"] == pytest.approx(h_asym["KMT"], rel=2e-3)


def test_imo_a749_is_code_loll_secondary_lobe_downflooding_and_all_negative_gz():
    # 1) Secondary post-capsize lobe: GZ > 0 on (0, 26 deg), negative on (26, 70 deg), then huge secondary lobe at 85 deg.
    # Primary vanishing stability MUST be caught at ~26 deg and must NOT allow the 85 deg lobe to pass gz_30_plus!
    ang = np.arange(0.0, 95.0, 5.0)
    rad = np.radians(ang)
    # Construct GZ curve: positive up to 25 deg, crosses 0 between 25 and 30, negative 30..70, rises to +0.45 at 85..90
    gz_lobe = np.array(
        [0.0, 0.06, 0.11, 0.15, 0.16, 0.08, -0.04, -0.12, -0.18, -0.20, -0.18, -0.12, -0.05, 0.05, 0.20, 0.35, 0.44, 0.48, 0.46]
    )
    vanish_expected = 25.0 + (0.08 / (0.08 - (-0.04))) * 5.0  # 28.333 deg
    fake_gz = {
        "angles_deg": ang.tolist(),
        "GZ": gz_lobe.tolist(),
        "vanishing_angle_deg": vanish_expected,
        "max": {"value": 0.16, "angle_deg": 20.0, "at_end": False},
    }
    imo_lobe = stb.imo_is_code_2008(fake_gz, {"GM_T": 0.25}, scale=1.0)
    assert imo_lobe["passed"] is False
    assert "gz_30_plus" in imo_lobe["failed"]
    assert "angle_max_gz" in imo_lobe["failed"]
    assert "area_30_40" in imo_lobe["failed"]

    # 2) Everywhere-negative GZ (e.g. TCG > 0 with high KG, rising from -0.25 m at 0 deg to -0.02 m at 90 deg)
    # angle_max_gz must FAIL even though max(arm) occurs at 90 deg >= 25 deg!
    gz_all_neg = {
        "angles_deg": [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0],
        "GZ": [-0.25, -0.22, -0.18, -0.14, -0.10, -0.05, -0.02],
        "vanishing_angle_deg": 0.0,
        "max": {"value": -0.02, "angle_deg": 90.0, "at_end": True},
    }
    imo_neg = stb.imo_is_code_2008(gz_all_neg, {"GM_T": -0.30}, scale=1.0)
    assert imo_neg["passed"] is False
    assert set(imo_neg["failed"]) == {"area_0_30", "area_0_40", "area_30_40", "gz_30_plus", "angle_max_gz", "gm0"}

    # 3) Downflooding at 24 deg (< 25 deg and < 30 deg) caps intact peak angle, areas, and gz_30_plus
    gz_good_curve = {
        "angles_deg": ang.tolist(),
        "GZ": (0.45 * np.sin(rad)).tolist(),
        "vanishing_angle_deg": None,
        "max": {"value": 0.45, "angle_deg": 90.0, "at_end": True},
    }
    imo_df24 = stb.imo_is_code_2008(gz_good_curve, {"GM_T": 0.45}, scale=1.0, downflooding_deg=24.0)
    assert imo_df24["passed"] is False
    assert "angle_max_gz" in imo_df24["failed"]
    assert "gz_30_plus" in imo_df24["failed"]
    assert imo_df24["criteria"]["area_30_40"]["value"] == pytest.approx(0.0)

    # 4) Angle of loll detection on wall-sided box (B=2.0, T=0.50, phi_bilge=26.6 deg) with GM_0 = -0.0333 m < 0:
    # Exact wall-sided loll angle: tan(phi_loll) = sqrt(2 * |GM_0| / BM_T) = sqrt(0.10) -> phi_loll = 17.55 deg!
    wide_box = trimesh.creation.box(bounds=[[-2.0, -1.0, -0.50], [2.0, 1.0, 0.80]])
    hw = hydro.hydrostatics_at(wide_box, 0.0, rho=1000.0).as_dict()
    cg_loll = stb.centre_of_gravity({"kg": 0.95, "tcg": 0.0}, hw)
    gz_loll = stb.gz_curve(wide_box, hw, cg_loll, max_deg=70.0, step_deg=5.0)
    expected_loll = math.degrees(math.atan(math.sqrt(2.0 * abs(hw["KMT"] - 0.95) / hw["BMT"])))
    assert gz_loll["loll_angle_deg"] is not None
    assert gz_loll["loll_angle_deg"] == pytest.approx(expected_loll, abs=0.4)
    assert gz_loll["vanishing_angle_deg"] is not None and gz_loll["vanishing_angle_deg"] > gz_loll["loll_angle_deg"]


# ==============================================================================
# 2. Extrapolation, Holtrop-Mennen Regimes & Admiralty Grading Audit
# ==============================================================================
def test_holtrop_across_all_fn_regimes_and_extreme_hull_proportions():
    # 1) Pure rectangular box pontoon (CB = 1.0, CP = 1.0, CWP = 1.0) — previously blew up 1+k1 -> 500,000 and w -> 50,000!
    pontoon = na.HoltropInput(L=40.0, B=12.0, T=2.5, vol=40.0 * 12.0 * 2.5, cb=1.0, cp=1.0, cm=1.0, cwp=1.0)
    k82 = na.holtrop_form_factor(pontoon, form_factor_year=1982)
    k84 = na.holtrop_form_factor(pontoon, form_factor_year=1984)
    assert 1.0 <= k82 <= 1.85
    assert 1.0 <= k84 <= 1.85
    r_zero = na.holtrop_resistance(pontoon, 0.0)
    assert r_zero.R_T == 0.0 and r_zero.C_T == 0.0 and r_zero.P_E == 0.0
    prop_p = na.holtrop_propulsion(pontoon, D=1.8, cf=0.002, one_plus_k=k82, c_a=0.0, screws=1)
    assert -0.05 <= prop_p["w"] <= 0.75
    assert 0.02 <= prop_p["t"] <= 0.55
    assert 0.2 < prop_p["eta_H"] < 4.0

    # 2) Ultra-shallow high-L/T inland hull (L/T = 150) — previously turned m1 > 0 and exploded exp(m1 * Fn^-0.9) as Fn -> 0!
    shallow = na.HoltropInput(L=60.0, B=4.0, T=0.40, vol=60.0 * 4.0 * 0.40 * 0.85, cb=0.85, cp=0.86, cm=0.99, cwp=0.90)
    rw_prev = 0.0
    for fn in (0.0, 0.005, 0.02, 0.05, 0.15, 0.35, 0.48, 0.65, 1.20):
        v = na.speed_from_froude(fn, shallow.L, shallow.g)
        res = na.holtrop_resistance(shallow, v)
        assert math.isfinite(res.R_T) and res.R_T >= 0.0
        assert math.isfinite(res.R_W) and res.R_W >= 0.0
        if 0.0 < fn <= 0.05:
            # At creeping speeds, wave resistance is tiny compared to frictional drag!
            assert res.R_W < 0.05 * res.R_F
            assert res.R_W >= rw_prev
            rw_prev = res.R_W

    # 3) Slender high-speed hull (L/B = 18, CB = 0.42)
    slender = na.HoltropInput(L=90.0, B=5.0, T=2.2, vol=90.0 * 5.0 * 2.2 * 0.42, cb=0.42, cp=0.62, cm=0.68, cwp=0.72)
    for fn in (0.10, 0.30, 0.50, 0.90):
        res_s = na.holtrop_resistance(slender, na.speed_from_froude(fn, slender.L, slender.g))
        assert math.isfinite(res_s.R_T) and res_s.R_T > 0.0


def test_ittc57_ittc78_2021_air_drag_and_admiralty_peer_benchmark(tmp_path):
    assert na.ittc57_cf(0.0) == 0.0
    assert na.schoenherr_cf(0.0) == 0.0
    assert na.ittc57_cf(1.0e7) == pytest.approx(0.075 / (7.0 - 2.0) ** 2, rel=1e-15)

    # Smooth ks = 0 and negative ks guard (no complex numbers!)
    e_smooth = na.ittc78_extrapolate(
        c_t_model=0.0040,
        re_model=4.0e6,
        one_plus_k=1.15,
        scale=25.0,
        speed_ship=8.0,
        length_ship=120.0,
        wetted_area_ship=3200.0,
        roughness_ks=-10e-6,
        roughness_method="2021",
    )
    assert isinstance(e_smooth["delta_C_F"], float) and e_smooth["delta_C_F"] == 0.0
    assert na.air_resistance_coefficient(-5.0, 3200.0) == 0.0
    assert na.air_resistance_coefficient(100.0, 0.0) == 0.0

    # Admiralty coefficient & peer-benchmark grading
    adm_sup = na.admiralty_and_peer_benchmark(
        disp_t=12000.0, speed_ship_ms=na.knots_to_ms(15.0), R_TS_N=380e3, P_D_ship_W=4200e3, R_peer_N=430e3
    )
    expected_cadm = ((12000.0 ** (2.0 / 3.0)) * (15.0 ** 3)) / 4200.0
    assert adm_sup["admiralty_coeff"] == pytest.approx(expected_cadm, rel=1e-12)
    assert adm_sup["drag_vs_peer_pct"] < -10.0
    assert adm_sup["grade"] in ("A+", "A")

    adm_poor = na.admiralty_and_peer_benchmark(
        disp_t=12000.0, speed_ship_ms=na.knots_to_ms(15.0), R_TS_N=520e3, R_peer_N=400e3
    )
    assert adm_poor["drag_vs_peer_pct"] > 20.0
    assert adm_poor["grade"] in ("D", "E")

    # Verify theory._ittc78 emits Admiralty coefficient row cleanly
    hyd = {"LWL": 4.0, "BWL": 0.6, "T": 0.25, "VOLM": 0.42, "CB": 0.70, "CP": 0.72, "CM": 0.97, "CWP": 0.82, "LCB_pct": -1.0, "WSA": 3.5}
    params = {"hydrostatics": hyd, "speed": {"V": 1.5}, "fluids": {"water": {"rho": 999.1, "mu": 1.14e-3}}, "gravity": 9.81}
    results = {"ittc78": e_smooth}
    (tmp_path / "post").mkdir()
    groups = {g["id"]: g for g in theory.collect(tmp_path, results, params, {"hull": {"scale_ratio": 25.0}})}
    ittc_rows = {r["quantity"]: r for r in groups["theory-ittc78"]["rows"]}
    assert "Admiralty coefficient C_Adm" in ittc_rows
    assert "Grade" in ittc_rows["Admiralty coefficient C_Adm"]["compare"]


# ==============================================================================
# 3. Waves, Boundary Layer y+, Roache GCI, Wake & Vortex Invariants Audit
# ==============================================================================
def test_waves_dispersion_miche_jonswap_0287_and_stawave2_components():
    g = 9.81
    omega = 2.0 * math.pi / 6.0
    # Deep water via None and inf match omega^2 / g
    k_deep = waves.solve_dispersion(omega, None, g=g)
    assert k_deep == pytest.approx((omega ** 2) / g, rel=1e-15)
    assert waves.solve_dispersion(omega, float("inf"), g=g) == pytest.approx(k_deep, rel=1e-15)

    # Shallow/intermediate finite-depth dispersion & Miche steepness H_max / lambda = 0.142 tanh(k h)
    for h_m in (0.5, 3.0, 15.0):
        k_fin = waves.solve_dispersion(omega, h_m, g=g)
        assert k_fin > k_deep
        assert abs(omega ** 2 - g * k_fin * math.tanh(k_fin * h_m)) / (omega ** 2) < 1e-13
        lam_fin = 2.0 * math.pi / k_fin
        st_max = waves.miche_breaking_steepness(k_fin, h_m)
        assert st_max == pytest.approx(0.142 * math.tanh(k_fin * h_m), rel=1e-12)
        assert waves.miche_breaking_height(lam_fin, k_fin, h_m) == pytest.approx(lam_fin * st_max, rel=1e-12)

    # Canonical JONSWAP normalization factor (1 - 0.287 ln(gamma)) on 1 <= gamma <= 7 and fallback above 7
    for gam in (1.0, 2.5, 3.3, 5.0, 7.0):
        assert waves.jonswap_normalization_factor(gam) == pytest.approx(1.0 - 0.287 * math.log(gam), rel=1e-15)
    assert waves.jonswap_normalization_factor(15.0) > 0.0  # smooth quadrature fallback > 0 even at extreme gamma

    # STAWAVE-2 decomposed motion + reflection components & finite-depth RAO
    w_vec = np.linspace(0.3, 3.5, 80)
    comps = waves.stawave2_components(w_vec, LWL=120.0, B=20.0, T=7.2, CB=0.68, V_ms=7.5, heading_deg=180.0)
    assert np.allclose(comps["total"], comps["motion"] + comps["reflection"], atol=1e-12)
    assert float(comps["reflection"][-1]) > float(comps["motion"][-1])  # high-frequency tail is reflection-dominated

    cfg_w = {"waves": {"enabled": True, "spectrum": "irregular_jonswap", "wave_height_m": 3.0, "wave_period_s": 8.5, "gamma": 3.3, "at_scale": "ship"}}
    kin = waves.wave_kinematics_and_added_resistance(cfg_w, {"hydrostatics": {"LWL": 120.0, "BWL": 20.0, "T": 7.2, "CB": 0.68}}, scale=1.0)
    assert kin["jonswap_norm_factor"] == pytest.approx(1.0 - 0.287 * math.log(3.3), rel=1e-12)
    assert kin["miche_max_steepness"] == pytest.approx(0.142 * math.tanh(kin["kh"]), rel=1e-9)
    assert kin["R_AW_mean_N"] == pytest.approx(kin["R_AW_motion_N"] + kin["R_AW_reflection_N"], rel=1e-12)
    assert kin["R_AW_motion_N"] > 0.0 and kin["R_AW_reflection_N"] > 0.0


def test_yplus_first_centroid_y1_and_nonuniform_roache_gci():
    V, L, rho, mu = 8.0, 120.0, 1026.021, 1.22014e-3
    wq = yp.wall_quantities(V, L, rho, mu)
    y1 = yp.first_cell_centroid_for_yplus(50.0, V, L, rho, mu)
    h1 = yp.first_height_for_yplus(50.0, V, L, rho, mu)
    assert y1 == pytest.approx(50.0 * wq["nu"] / wq["u_tau"], rel=1e-15)
    assert h1 == pytest.approx(2.0 * y1, rel=1e-15)
    assert yp.yplus_for_first_height(h1, V, L, rho, mu) == pytest.approx(50.0, rel=1e-14)
    pd = yp.design_prism_layers(V, L, rho, mu, target_yplus=50.0)
    assert pd.as_dict()["first_centroid_y"] == pytest.approx(y1, rel=1e-14)
    with pytest.raises(ValueError):
        yp.wall_quantities(0.0, L, rho, mu)

    # Roache 3-grid GCI on strongly non-uniform refinement ratios (r21 = 1.5, r32 = 2.6) with exact p = 1.85
    h = [1.0, 1.5, 1.5 * 2.6]
    p_true, f_exact = 1.85, 0.00420
    f_vals = [f_exact + 0.00012 * (hi ** p_true) for hi in h]
    res_gci = gci_mod.gci(f_vals, h=h)
    assert res_gci.condition == "monotonic convergence"
    assert res_gci.safety_factor == pytest.approx(1.25)
    assert res_gci.p == pytest.approx(p_true, rel=1e-6)
    assert res_gci.f_ext == pytest.approx(f_exact, rel=1e-7)
    # Exact Roache identity: gci_medium / (r21^p * gci_fine) == |f_1| / |f_2| -> 1 in asymptotic limit
    assert res_gci.asymptotic_ratio == pytest.approx(f_vals[0] / f_vals[1], rel=1e-6)
    assert 0.95 < res_gci.asymptotic_ratio <= 1.05

    # Overflow guard when e21 is tiny relative to e32
    res_tiny = gci_mod.gci([10.0, 10.0 + 1e-13, 11.0], h=[1.0, 1.05, 1.5])
    assert res_tiny.condition == "monotonic convergence"
    assert res_tiny.p_limited is True and res_tiny.safety_factor == pytest.approx(3.0)


def test_vortex_invariants_q_and_neg_lambda2_analytic_core_vs_shear_and_wake_distortion():
    L, V = 4.0, 2.0
    xs = np.linspace(-0.5, 0.5, 21)
    ys = np.linspace(-0.4, 0.4, 33)
    zs = np.linspace(-0.6, -0.1, 33)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    vof = np.ones_like(X)
    cp = np.zeros_like(X)

    # 1) Pure planar boundary-layer shear (u* = 3.0 * y / L, v* = 0, w* = 0) -> Q == 0 and -lambda_2 == 0 everywhere!
    inv_shear = flowfield.vortex_invariants_3d(xs, ys, zs, 3.0 * Y / L, np.zeros_like(X), np.zeros_like(X), cp, vof, L, sigma_m=0.0)
    assert float(np.max(inv_shear["vol_q"])) < 1e-6
    assert float(np.max(inv_shear["vol_neg_l2"])) < 1e-6

    # 2) Solid-body Rankine vortex core about (y=0, z=-0.35): v* = -om_nd * (z - z0)/L, w* = +om_nd * y/L
    # Exact dimensionless invariants: Q* = om_nd^2 and -lambda_2* = om_nd^2, omega_x* = 2 * om_nd!
    om_nd = 2.5
    z0 = -0.35
    u_vort = np.ones_like(X)
    v_vort = -om_nd * (Z - z0) / L
    w_vort = om_nd * Y / L
    inv_vort = flowfield.vortex_invariants_3d(xs, ys, zs, u_vort, v_vort, w_vort, cp, vof, L, sigma_m=0.0)
    interior_q = inv_vort["vol_q"][2:-2, 2:-2, 2:-2]
    interior_l2 = inv_vort["vol_neg_l2"][2:-2, 2:-2, 2:-2]
    interior_wx = inv_vort["vol_wx"][2:-2, 2:-2, 2:-2]
    assert np.allclose(interior_q, om_nd ** 2, rtol=1e-5)
    assert np.allclose(interior_l2, om_nd ** 2, rtol=1e-5)
    assert np.allclose(interior_wx, 2.0 * om_nd, rtol=1e-5)

    # 3) Wake circumferential distortion delta_w_07R
    yy, zz = np.meshgrid(np.linspace(-0.2, 0.2, 41), np.linspace(-0.4, 0.0, 41))
    pts = np.column_stack([np.zeros(yy.size), yy.ravel(), zz.ravel()])
    th_pts = np.arctan2(pts[:, 1], pts[:, 2] + 0.2)
    u_ax = V * (0.80 - 0.15 * np.cos(th_pts))  # w varies from 0.05 (bottom) to 0.35 (top) -> delta_w = 0.30
    dk = wake.PropellerDisk(x=0.0, y=0.0, z=-0.2, diameter=0.24, hub_diameter=0.04)
    wk = wake.nominal_wake(pts, u_ax, dk, speed=V, half_model=False)
    assert wk["w_mean_07R"] == pytest.approx(0.20, abs=0.01)
    assert wk["delta_w_07R"] == pytest.approx(0.30, abs=0.02)
    with pytest.raises(ValueError):
        wake.nominal_wake(pts, u_ax, dk, speed=0.0)


# ==============================================================================
# 4. Phase-4 Causal Naval Pipeline (ITTC / MARIN Option 2 + Option 3 Seams)
# ==============================================================================
def test_ittc_naval_appendages_beta_scaling_and_wake_shadows():
    # Empty appendages remain 100% backward compatible (zero added drag)
    empty_app = na.compute_appendage_resistance(None, speed=2.0, length=5.72, wetted_area_hull=4.8, scale=24.824)
    assert empty_app["enabled"] is False
    assert empty_app["S_app_m2"] == 0.0 and empty_app["C_AppM"] == 0.0 and empty_app["C_AppS"] == 0.0

    # Combatant appendages via UI/API alias keys and canonical keys
    spec_dict = {
        "twin_v_struts": True,
        "v_strut_area_m2": 0.042,
        "shafts": True,
        "shaft_length_m": 0.48,
        "shaft_diameter_m": 0.022,
        "bilge_keels": True,
        "bilge_keel_length_over_L": 0.30,
        "bilge_keel_span_m": 0.016,
        "twin_rudders": True,
        "rudder_area_m2": 0.050,
        "beta_scale_factor": 0.25,
        "active_fin_stabilizer": True,
    }
    app_res = na.compute_appendage_resistance(
        spec_dict, speed=2.10, length=5.72, wetted_area_hull=4.85, B=0.76, T=0.248, scale=24.824
    )
    assert app_res["enabled"] is True
    assert app_res["S_app_m2"] > 0.15
    assert app_res["S_app_ship_m2"] == pytest.approx(app_res["S_app_m2"] * (24.824 ** 2), rel=1e-12)
    assert 1.8 < app_res["one_plus_k2_eq"] < 2.9
    assert app_res["C_AppS"] == pytest.approx((1.0 - 0.25) * app_res["C_AppM"], rel=1e-12)
    assert app_res["ittc_beta_scale_delta"] == pytest.approx(0.25 * app_res["C_AppM"], rel=1e-12)
    assert app_res["wake_shadow_active"] is True
    assert app_res["roll_damping_gain_pct"] >= 75.0

    # Verify ITTC-1978 extrapolation wiring for bare-CFD + parametric appendages vs appended-CFD
    base_ext = na.ittc78_extrapolate(
        c_t_model=0.00420, re_model=1.05e7, one_plus_k=1.12, scale=24.824,
        speed_ship=10.3, length_ship=142.0, wetted_area_ship=2980.0,
    )
    bare_plus_app = na.ittc78_extrapolate(
        c_t_model=0.00420, re_model=1.05e7, one_plus_k=1.12, scale=24.824,
        speed_ship=10.3, length_ship=142.0, wetted_area_ship=2980.0,
        appendages={**spec_dict, "appended_in_cfd": False},
    )
    assert bare_plus_app["C_R"] == pytest.approx(base_ext["C_R"], rel=1e-12)
    assert bare_plus_app["C_TS"] == pytest.approx(base_ext["C_TS"] + bare_plus_app["C_AppS"], rel=1e-12)

    app_in_cfd = na.ittc78_extrapolate(
        c_t_model=0.00420 + bare_plus_app["C_AppM"], re_model=1.05e7, one_plus_k=1.12, scale=24.824,
        speed_ship=10.3, length_ship=142.0, wetted_area_ship=2980.0,
        appendages={**spec_dict, "appended_in_cfd": True},
    )
    assert app_in_cfd["C_R"] == pytest.approx(base_ext["C_R"], rel=1e-12)
    assert app_in_cfd["C_TS"] == pytest.approx(bare_plus_app["C_TS"], rel=1e-12)

    # Verify HoltropInput receives parametric appendages automatically
    hyd_s = {"LWL": 142.0, "BWL": 19.06, "T": 6.15, "VOLM": 8425.0, "CB": 0.506, "CP": 0.618, "CM": 0.82, "CWP": 0.775, "LCB_pct": -0.68, "WSA": 2975.0}
    hin_app = na.holtrop_input(hyd_s, appendages={"twin_v_struts": True, "twin_rudders": True, "bilge_keels": True})
    assert hin_app.s_app > 80.0 and hin_app.k2_app > 1.5
    assert na.holtrop_resistance(hin_app, 10.3).R_APP > 0.0

    # Verify Gaussian V-strut + shaft shadow superposition in wake.nominal_wake
    yy, zz = np.meshgrid(np.linspace(-0.2, 0.2, 51), np.linspace(-0.4, 0.0, 51))
    pts = np.column_stack([np.zeros(yy.size), yy.ravel(), zz.ravel()])
    u_uniform = np.full(pts.shape[0], 2.0)
    dk = wake.PropellerDisk(x=0.0, y=0.0, z=-0.2, diameter=0.24, hub_diameter=0.04)
    wk_bare = wake.nominal_wake(pts, u_uniform, dk, speed=2.0, half_model=False)
    wk_shad = wake.nominal_wake(
        pts, u_uniform, dk, speed=2.0, half_model=False,
        appendages={"twin_v_struts": True, "shafts": True},
    )
    assert wk_bare["w_mean"] == pytest.approx(0.0, abs=1e-9)
    assert wk_shad["w_mean"] > 0.015
    assert wk_shad["delta_w_07R"] > 0.10
    assert wk_shad["appendage_wake_shadow"]["applied"] is True


def test_form_factor_modes_prohaska_double_body_and_naval_transom_k0():
    # Synthetic Prohaska low-Fn series: C_TM = (1 + k) C_FM + a * Fn^4
    fn = np.array([0.10, 0.13, 0.16, 0.19, 0.21])
    cfm = np.array([0.00340, 0.00325, 0.00313, 0.00304, 0.00298])
    true_1pk, true_a = 1.165, 0.085
    ctm = true_1pk * cfm + true_a * (fn ** 4)

    fit = na.fit_prohaska_form_factor(fn, ctm, cfm)
    assert fit["valid"] is True
    assert fit["one_plus_k"] == pytest.approx(true_1pk, rel=1e-5)
    assert fit["wave_slope_a"] == pytest.approx(true_a, rel=1e-4)
    assert fit["r2"] > 0.99999

    # Resolve all form-factor modes
    k_nt, src_nt = na.resolve_form_factor("naval_transom_k0", holtrop_k1=1.18)
    assert k_nt == pytest.approx(1.0, abs=1e-12) and "naval_transom_k0" in src_nt

    k_db, src_db = na.resolve_form_factor("double_body_cfd", holtrop_k1=1.10, double_body_ct=0.00354, double_body_cf=0.00300)
    assert k_db == pytest.approx(1.18, rel=1e-6)
    assert "double_body_cfd" in src_db

    k_pr, src_pr = na.resolve_form_factor("prohaska", holtrop_k1=1.10, prohaska_data={"fn": fn, "ctm": ctm, "cfm": cfm})
    assert k_pr == pytest.approx(true_1pk, rel=1e-5) and "Prohaska" in src_pr

    k_hl, src_hl = na.resolve_form_factor("holtrop", holtrop_k1=1.14)
    assert k_hl == pytest.approx(1.14, abs=1e-12) and src_hl == "Holtrop"

    # Verify double-body RANS solver helper sets single-phase water-liquid & z=z_wl symmetry lid
    class _AttrObj:
        def __init__(self):
            self.value = None

    class _MockDict(dict):
        def __getitem__(self, k):
            if k not in self:
                self[k] = _MockNode()
            return super().__getitem__(k)

        def get_object_names(self):
            return list(self.keys())

    class _MockNode:
        def __init__(self):
            self.model = "vof"
            self.enable = True
            self.option = "constant"
            self.value = 0.0
            self.velocity = _AttrObj()
            self.density = _AttrObj()
            self.viscosity = _AttrObj()
            self.zone_type_calls = []

        def set_state(self, s):
            self.state = s

        def set_zone_type(self, zone_list, new_type):
            self.zone_type_calls.append((list(zone_list), new_type))

    class _MockSolver:
        def __init__(self):
            self.settings = _MockNode()
            self.settings.setup = _MockNode()
            self.settings.setup.models = _MockNode()
            self.settings.setup.models.multiphase = _MockNode()
            self.settings.setup.general = _MockNode()
            self.settings.setup.general.operating_conditions = _MockNode()
            self.settings.setup.general.operating_conditions.gravity = _MockNode()
            self.settings.setup.general.solver = _MockNode()
            self.settings.setup.general.solver.time = _MockNode()
            self.settings.setup.materials = _MockNode()
            self.settings.setup.materials.fluid = _MockDict({"water-liquid": _MockNode()})
            self.settings.setup.materials.database = _MockNode()
            self.settings.setup.cell_zone_conditions = _MockNode()
            self.settings.setup.cell_zone_conditions.fluid = _MockDict({"fluid-domain": _MockNode()})
            self.settings.setup.boundary_conditions = _MockNode()
            self.settings.setup.boundary_conditions.velocity_inlet = _MockDict()
            self.settings.setup.boundary_conditions.pressure_outlet = _MockDict()

    ms = _MockSolver()
    zones = {"fluid": ["fluid-domain"], "top": ["top_fs_lid"], "symmetry": ["sym"], "inflow": ["inlet"], "outflow": ["outlet"]}
    params = {"fluids": {"water": {"rho": 999.1, "mu": 1.14e-3}}, "speed": {"V": 1.85}}
    db_info = sol.configure_double_body_rans(ms, zones, params, {"solver": {"double_body_z_wl": 0.0}})
    assert db_info["enabled"] is True
    assert ms.settings.setup.models.multiphase.model == "none"
    assert ms.settings.setup.general.operating_conditions.gravity.enable is False
    assert (["top_fs_lid"], "symmetry") in ms.settings.setup.boundary_conditions.zone_type_calls
    assert (["inlet"], "velocity-inlet") in ms.settings.setup.boundary_conditions.zone_type_calls


def test_quasi_static_fs_squat_mandatory_wave_dfbi_guard_and_stawave2_snnm_gate():
    # 1) Single-mesh quasi-static free-surface attitude update (sinkage + trim without remeshing)
    hyd = {"LWL": 142.0, "BWL": 19.0, "T": 6.15, "VOLM": 8425.0, "AWP": 2100.0, "GML": 240.0}
    rho, g = 1026.0, 9.81
    buoy = rho * g * hyd["VOLM"]
    # Net downward hydrodynamic suction (-0.015 * buoy) + bow-down pitch moment
    qs = motion_dfbi.compute_quasi_static_fs_step(
        F_z_net_N=-0.015 * buoy, M_y_net_Nm=-4.5e7, hyd=hyd, rho=rho, g=g,
        current_dz_m=0.0, current_trim_deg=0.0, relax=0.8,
    )
    assert qs["mode"] == "quasi_static_fs"
    assert qs["sinkage_m"] > 0.04  # hull sinks downward -> open-channel free-surface level rises on fixed mesh
    assert qs["free_surface_level_m"] == pytest.approx(qs["sinkage_m"], rel=1e-12)
    assert qs["trim_deg"] > 0.02
    assert np.linalg.norm(qs["inflow_direction"]) == pytest.approx(1.0, rel=1e-12)

    # 2) Mandatory wave-DFBI guard (captive -> dfbi_2dof when waves.enabled == True)
    eff_w, why_w = motion_dfbi.resolve_effective_motion_mode({"solver": {"motion": "captive"}, "waves": {"enabled": True}})
    assert eff_w == "dfbi_2dof" and why_w is not None
    eff_ovr, why_ovr = motion_dfbi.resolve_effective_motion_mode(
        {"solver": {"motion": "captive", "allow_captive_waves": True}, "waves": {"enabled": True}}
    )
    assert eff_ovr == "captive" and why_ovr is None
    assert motion_dfbi.motion_mode({"solver": {"attitude_mode": "quasi_static_fs"}}) == "quasi_static_fs"

    # 3) STAWAVE-2 strict bow-sector (135..225 deg, Hs/L <= 0.03) gate + SNNM oblique/following fallback
    w_arr = np.linspace(0.4, 2.2, 40)
    c_head = waves.stawave2_components(w_arr, LWL=142.0, B=19.0, T=6.15, CB=0.51, V_ms=9.0, heading_deg=180.0, hs_m=2.5)
    assert c_head["stawave2_in_domain"] is True
    assert "STAWAVE2" in c_head["method"]

    c_beam = waves.stawave2_components(w_arr, LWL=142.0, B=19.0, T=6.15, CB=0.51, V_ms=9.0, heading_deg=90.0, Hs_m=2.5)
    assert c_beam["in_stawave2_domain"] is False
    assert c_beam["method"] == "LIU_PAPANIKOLAOU_SNNM_OBLIQUE"

    c_foll = waves.stawave2_components(w_arr, LWL=142.0, B=19.0, T=6.15, CB=0.51, V_ms=9.0, heading_deg=0.0, Hs_m=2.5)
    assert c_foll["in_stawave2_domain"] is False
    assert np.allclose(c_foll["motion"], 0.0, atol=1e-12)
    assert np.allclose(c_foll["total"], 0.0, atol=1e-12)

    c_steep = waves.stawave2_components(w_arr, LWL=142.0, B=19.0, T=6.15, CB=0.51, V_ms=9.0, heading_deg=180.0, Hs_m=6.0)
    assert c_steep["in_stawave2_domain"] is False  # Hs/L = 0.042 > 0.030

    # 4) Raised Kelvin N_LAMBDA >= 45 and incident-wave sizing (lambda/60, H/20)
    assert az.N_LAMBDA >= 45.0
    wsz = az.incident_wave_sizing(wavelength_m=60.0, wave_height_m=2.0)
    assert wsz["dx_wave_m"] == pytest.approx(1.0, rel=1e-12)
    assert wsz["dz_wave_m"] == pytest.approx(0.10, rel=1e-12)


def test_tilted_shaft_plane_3component_wake_port_stbd_antisymmetry_and_option3_seams():
    # Uniform inflow (V, 0, 0) sampled on an inclined shaft plane (alpha_s = 6 deg)
    V = 10.0
    alpha_deg = 6.0
    alpha_rad = math.radians(alpha_deg)
    yy, zz = np.meshgrid(np.linspace(-3.5, 3.5, 61), np.linspace(-8.5, -1.5, 61))
    # Points lie in the tilted disk plane around center (50.0, +4.5, -5.0)
    pts_stbd = np.column_stack([np.full(yy.size, 50.0), yy.ravel() + 4.5, zz.ravel()])
    pts_port = np.column_stack([np.full(yy.size, 50.0), yy.ravel() - 4.5, zz.ravel()])
    ux = np.full(yy.size, V)
    uy = np.zeros(yy.size)
    uz = np.zeros(yy.size)

    dk_stbd = wake.PropellerDisk(x=50.0, y=4.5, z=-5.0, diameter=6.15, hub_diameter=1.10)
    dk_port = wake.PropellerDisk(x=50.0, y=-4.5, z=-5.0, diameter=6.15, hub_diameter=1.10)

    wk_s = wake.extract_tilted_shaft_plane_wake(
        pts_stbd, ux, uy, uz, dk_stbd, speed=V, alpha_shaft_deg=alpha_deg, half_model=False, hand="right",
    )
    wk_p = wake.extract_tilted_shaft_plane_wake(
        pts_port, ux, uy, uz, dk_port, speed=V, alpha_shaft_deg=alpha_deg, half_model=False, hand="left",
    )
    # Normal velocity is V * cos(alpha_s), so w_mean == 1 - cos(alpha_s)
    assert wk_s["w_mean"] == pytest.approx(1.0 - math.cos(alpha_rad), abs=1e-4)
    assert wk_s["tangential_available"] is True and wk_p["tangential_available"] is True
    # Upward in-plane crossflow V * sin(alpha_s) creates strong antisymmetric swirl at 3 vs 9 o'clock!
    th = np.asarray(wk_s["theta_deg"])
    ut_s = np.asarray(wk_s["u_t_over_V_07R"])
    ut_p = np.asarray(wk_p["u_t_over_V_07R"])
    idx_90 = int(np.argmin(np.abs(th - 90.0)))
    idx_270 = int(np.argmin(np.abs(th - 270.0)))
    assert abs(ut_s[idx_90]) == pytest.approx(math.sin(alpha_rad), abs=2e-3)
    assert ut_s[idx_90] == pytest.approx(-ut_s[idx_270], abs=2e-3)
    # Opposite outward-turning shaft hands mirror swirl sign cleanly
    assert ut_s[idx_90] == pytest.approx(ut_p[idx_270], abs=2e-3)

    # Option-3 architectural provision seams: OversetAppendageSpec & ITTC combined verification uncertainty U_SN
    ov = motion_dfbi.OversetAppendageSpec.from_dict({})
    ov_d = ov.as_dict()
    assert ov_d["attitude_mode"] == "overset_6dof_urans"
    assert ov_d["appendage_mesh_mode"] == "explicit_3d_overset"
    assert len(ov_d["dofs"]) == 6

    usn = gci_mod.combined_verification_uncertainty(0.03, 0.04, 0.0, reference_value=2.0)
    assert usn["U_SN"] == pytest.approx(0.05, rel=1e-12)
    assert usn["U_SN_pct"] == pytest.approx(2.5, rel=1e-12)
    assert usn["dominant_source"] == "time"


def test_pure_engineering_compliance_across_owned_modules():
    import re

    forbidden_words = ("roi", "payback", "bunker_price", "opex", "capex", "\x63\x61\x65\x73\x65\x73", "\x66\x72\x69\x65\x6e\x64\x73\x68\x69\x70 systems")
    phase4_buzzwords = (
        "60fps",
        "openusd",
        ".usda",
        ".usdc",
        "smlib",
        "webgl",
        "three.js",
        "hrbs",
        "sqlite",
        "websocket",
        "fastapi",
        "tauri",
        "fidget",
        "numba",
        "pymoo",
        "f-spline",
        "zero-lag",
    )
    phase4_modules = (
        "naval_arch.py",
        "powering.py",
        "post_pyfluent.py",
        "solver_pyfluent.py",
        "motion_dfbi.py",
        "wake.py",
        "waves.py",
        "autosize.py",
        "gci.py",
    )
    for mod_name in OWNED_MODULES:
        txt = (ROOT / "hullres" / mod_name).read_text(encoding="utf-8")
        low = txt.lower()
        for sym in ("€", "£", "₹"):
            assert sym not in txt, f"Currency symbol {sym!r} found in {mod_name}"
        assert not re.search(r"\$\s*\d", txt), f"Dollar currency amount found in {mod_name}"
        for tok in forbidden_words:
            if any(ch in tok for ch in (" ", "_", ".", "-")):
                assert tok not in low, f"Forbidden token {tok!r} found in {mod_name}"
            else:
                assert not re.search(rf"\b{re.escape(tok)}\b", low), f"Forbidden token {tok!r} found in {mod_name}"
    for mod_name in phase4_modules:
        low = (ROOT / "hullres" / mod_name).read_text(encoding="utf-8").lower()
        for tok in phase4_buzzwords:
            if any(ch in tok for ch in (" ", "_", ".", "-")):
                assert tok not in low, f"Forbidden buzzword {tok!r} found in {mod_name}"
            else:
                assert not re.search(rf"\b{re.escape(tok)}\b", low), f"Forbidden buzzword {tok!r} found in {mod_name}"
