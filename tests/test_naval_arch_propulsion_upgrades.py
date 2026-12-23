"""Unit and regression tests for WP-1 & WP-3 naval architecture, hydrostatics,
IMO 2008 intact stability, propulsion, and reporting upgrades."""

from __future__ import annotations

import ast
import inspect
import json
import math
import textwrap
from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml

from hullres import (
    hull_figure,
    hull_maps,
    hydrostatics as hydro,
    naval_arch as na,
    openwater,
    powering,
    propdesign,
    propeller as pr,
    propulsion_report,
    report_cover,
    report_html,
    report_pdf,
    report_pptx,
    stability as stb,
    sternroom,
    study_report,
    tank,
    wake,
)

REPO = Path(__file__).resolve().parents[1]
WIGLEY = REPO / "examples" / "wigley" / "wigley_half.stl"


def _wigley_or_synth(tmp_path: Path) -> Path:
    if WIGLEY.exists():
        return WIGLEY
    stl = tmp_path / "synth_half_hull.stl"
    if not stl.exists():
        b = trimesh.creation.box(bounds=[[-1.5, 0.0, -0.20], [1.5, 0.15, 0.08]])
        b.export(str(stl))
    return stl


def _base_cfg() -> dict:
    return yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# 1. Propulsion: safe AST evaluator, advance_speed clamp, ship_powering & openwater D/disk_propeller
# --------------------------------------------------------------------------------------
def test_evaluate_expression_uses_ast_not_eval_and_blocks_injection():
    src = textwrap.dedent(inspect.getsource(pr.evaluate_expression))
    tree = ast.parse(src)
    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "eval" not in called_names
    assert "exec" not in called_names
    assert "compile" not in called_names
    assert "ast.parse" in src

    ex = pr.source_expressions(0.5, 0.0, -0.1, 0.08, 0.2, 0.01, hand="right")
    pts_x = np.array([0.5, 0.5, 0.7])
    pts_y = np.array([0.0, 0.05, 0.05])
    pts_z = np.array([-0.05, -0.10, -0.10])
    vals = pr.evaluate_expression(ex["x"], pts_x, pts_y, pts_z, {"T_prop": 12.0, "Q_prop": 0.4})
    assert vals.shape == (3,)
    assert vals[0] > 0.0 and vals[1] > 0.0 and vals[2] == 0.0

    # Boolean ops, chained comparisons, unary ops, ternary
    res = pr.evaluate_expression(
        "IF((0.0 < Position.x <= 1.0) and not (Position.y < 0.0), -abs(-2.5) + sqrt(9.0), 0.0)",
        np.array([0.5, -0.5, 0.5]),
        np.array([0.1, 0.1, -0.1]),
        np.array([0.0, 0.0, 0.0]),
        {},
    )
    assert np.allclose(res, [0.5, 0.0, 0.0])

    for bad in (
        "__import__('os').system('echo bad')",
        "open('config.yaml')",
        "(1).__class__",
        "np.ones(3)",
        "IF(1, 2)",
    ):
        with pytest.raises((ValueError, SyntaxError)):
            pr.evaluate_expression(bad, np.array([0.0]), np.array([0.0]), np.array([0.0]), {})


def test_advance_speed_clamps_positive_under_heavy_bollard_thrust():
    v_a = pr.advance_speed(V_plane=0.2, T=5000.0, rho=1000.0, R=0.1, hub_ratio=0.18, x_offset=-0.05)
    assert v_a == pytest.approx(0.01 * 0.2, rel=1e-9)
    assert v_a > 0.0


def test_ship_powering_and_openwater_use_redesigned_disk_propeller_and_diameter(tmp_path):
    lam = 25.0
    D_mesh = 0.20
    D_resized = 0.16  # redesigned smaller diameter on same mesh
    dp = {"Z": 5, "AE_A0": 0.72, "P_D": 0.92, "D_model": D_resized, "D": lam * D_resized}
    ow_redesigned = pr.bseries(dp["Z"], dp["AE_A0"], dp["P_D"])

    # Deliberately different config open-water propeller (4-bladed P/D 1.15) to detect stale reads
    cfg = {
        "propeller": {"enabled": True, "model": "disk", "open_water": {"source": "bseries", "Z": 4, "AE_A0": 0.50, "P_D": 1.15}},
        "powering": {},
    }
    params = {
        "propeller": {"diameter": D_mesh, "hub_diameter": 0.18 * D_mesh, "x": 1.4, "y": 0.0, "z": -0.12},
        "fluids": {"water": {"rho": 999.1026, "mu": 1.1376e-3}},
        "speed": {"V": 1.6},
    }
    res = {
        "ittc78": {
            "scale": lam,
            "one_plus_k": 1.15,
            "speed_ship": 1.6 * math.sqrt(lam),
            "wetted_area_ship": 1.8 * lam**2,
            "rho_ship": na.RHO_SEA_15C,
            "mu_ship": na.MU_SEA_15C,
            "C_FM": 0.0031,
            "C_FS": 0.0016,
            "delta_C_F": 0.00035,
            "C_TS": 0.0024,
        },
        "nominal_wake": {"w_nominal": 0.22},
    }
    p_point = {"t": 0.18, "w_T": 0.25, "eta_R": 1.0, "n_propellers": 1, "D": D_resized, "D_mesh": D_mesh, "disk_propeller": dp}

    pin = pr.propeller_inputs(cfg, saved=dp)
    assert (pin["Z"], pin["AE_A0"], pin["P_D"]) == (5, 0.72, 0.92)

    ship = pr.ship_powering(p_point, res, params, cfg, ow_redesigned)
    assert ship is not None
    assert ship["D_S"] == pytest.approx(lam * D_resized)
    assert "redesigned disk propeller" in ship["curve_correction"]
    assert ship.get("P_DS_bseries_reynolds") is not None

    # Also verify stale ow passed from cfg is upgraded to disk_propeller's curve
    ow_stale = pr.curve_from_cfg(cfg)
    ship2 = pr.ship_powering(p_point, res, params, cfg, ow_stale)
    assert ship2["rpm"] == pytest.approx(ship["rpm"], rel=1e-9)

    # Verify standalone openwater.run(--dry-run) picks up D_resized and disk_propeller from post/powering.json
    (tmp_path / "hydro").mkdir()
    (tmp_path / "post").mkdir()
    (tmp_path / "config_run.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (tmp_path / "hydro" / "hull_params.json").write_text(json.dumps(params), encoding="utf-8")
    (tmp_path / "post" / "resistance_results.json").write_text(json.dumps(res), encoding="utf-8")
    (tmp_path / "post" / "powering.json").write_text(json.dumps(p_point), encoding="utf-8")

    ow_summary = openwater.run(tmp_path, dry=True, log=lambda _m: None)
    assert ow_summary["disk"]["D"] == pytest.approx(D_resized)
    assert ow_summary["open_water"] == ow_redesigned.source
    assert ow_summary["disk_propeller"]["Z"] == 5


# --------------------------------------------------------------------------------------
# 2. Hydrostatics: dual-body half-hull WSA, shallow flat is_cap, open deck, trim draughts, half+disk block
# --------------------------------------------------------------------------------------
def test_make_full_hull_strips_offset_centreplane_cap_without_double_body_wsa():
    # Closed half-box solid of L=4, half-beam=0.5 (full B=1.0), depth=0.6 (-0.4..+0.2)
    # with centreplane cap slightly off y=0 at y=2e-4 (< 1e-3 * L)
    L, hb, z0, z1 = 4.0, 0.5, -0.4, 0.2
    half_box = trimesh.creation.box(bounds=[[-0.5 * L, 2.0e-4, z0], [0.5 * L, hb, z1]])
    assert half_box.is_watertight

    full, info = hydro.make_full_hull(half_box)
    assert full.is_watertight
    assert getattr(full, "body_count", 1) == 1

    T = 0.25
    hyd = hydro.hydrostatics_at(full, z0 + T, rho=1000.0)
    expected_wsa = L * (2.0 * hb) + 2.0 * L * T + 2.0 * (2.0 * hb) * T
    assert hyd.VOLM == pytest.approx(L * (2.0 * hb) * T, rel=1e-3)
    assert hyd.WSA == pytest.approx(expected_wsa, rel=1e-3)


def test_is_cap_excludes_shallow_submerged_flat_and_open_deck_shell_caps_cleanly():
    # Stepped barge with a horizontal submerged flat just 4e-4 * H below z_wl (previously < 1e-3 * H!)
    # Lower hull [-2, 2] x [-0.5, 0.5] x [-0.5, -0.0004], upper [-1, 1] x [-0.5, 0.5] x [-0.0004, +0.5]
    b1 = trimesh.creation.box(bounds=[[-2.0, -0.5, -0.5], [2.0, 0.5, -0.0004]])
    b2 = trimesh.creation.box(bounds=[[-1.0, -0.5, -0.0004], [1.0, 0.5, 0.5]])
    stepped = trimesh.boolean.union([b1, b2])
    assert stepped.is_watertight

    h = hydro.hydrostatics_at(stepped, 0.0, rho=1000.0)
    # At z_wl = 0.0, only the upper box [-1, 1] x [-0.5, 0.5] pierces the waterline -> AWP = 2.0 m^2 (NOT 4.0!)
    assert h.AWP == pytest.approx(2.0, rel=1e-4)
    # Total wetted surface includes the 2.0 m^2 submerged horizontal step at z = -0.0004!
    expected_wsa = (
        4.0 * 1.0                      # bottom
        + 2.0 * 4.0 * 0.4996           # lower sides
        + 2.0 * 1.0 * 0.4996           # lower ends
        + 2.0                          # horizontal submerged step top!
        + 2.0 * 2.0 * 0.0004           # upper sides below WL
        + 2.0 * 1.0 * 0.0004           # upper ends below WL
    )
    assert h.WSA == pytest.approx(expected_wsa, rel=1e-4)

    # Open weather-deck shell: remove top face (z = +0.4) of a box [-2, 2] x [-0.5, 0.5] x [-0.4, +0.4]
    closed_box = trimesh.creation.box(bounds=[[-2.0, -0.5, -0.4], [2.0, 0.5, 0.4]])
    open_box = closed_box.copy()
    top_faces = open_box.face_normals[:, 2] > 0.99
    open_box.update_faces(~top_faces)
    open_box.remove_unreferenced_vertices()
    assert not open_box.is_watertight

    z_wl = hydro.find_waterline(open_box, volume_m3=1.2, rho=1000.0)
    assert z_wl == pytest.approx(-0.1, abs=1e-5)
    ho = hydro.hydrostatics_at(open_box, z_wl, rho=1000.0)
    hc = hydro.hydrostatics_at(closed_box, z_wl, rho=1000.0)
    assert ho.VOLM == pytest.approx(hc.VOLM, rel=1e-6)
    assert ho.WSA == pytest.approx(hc.WSA, rel=1e-6)
    assert ho.AWP == pytest.approx(hc.AWP, rel=1e-6)


def test_static_trim_draughts_correlation_allowance_default_and_half_disk_rejection(tmp_path):
    hull_stl = _wigley_or_synth(tmp_path)
    cfg = _base_cfg()
    cfg["waterline"] = {"draft": None, "displacement_t": 0.050, "volume_m3": None, "waterline_z": None, "trim_deg": 1.5}
    cfg["holtrop"] = {}  # omit include_correlation_allowance -> must default to False!

    params = hydro.compute_parametric_setup(cfg, hull_stl, tmp_path / "hydro_trim", stability_curves=False)
    h = params["hydrostatics"]
    assert h["T_extreme"] > h["T_mid"]
    assert h["T_fwd"] > h["T_aft"]
    assert params["holtrop_mennen"]["R_A"] == 0.0
    assert params["holtrop_mennen"]["notes"]["correlation_allowance_included"] == 0.0

    # Blocking single-screw working disk in half domain
    cfg_bad = _base_cfg()
    cfg_bad["domain"]["symmetry"] = "half"
    cfg_bad["propeller"] = {"enabled": True, "model": "disk", "arrangement": "single"}
    with pytest.raises(ValueError, match="half domain"):
        hydro.compute_parametric_setup(cfg_bad, hull_stl, tmp_path / "hydro_bad", stability_curves=False)

    with pytest.raises(ValueError, match="half domain"):
        powering.run(
            cfg_bad,
            {"symmetry": {"domain": "half"}, "propeller": {"x": 1.4, "y": 0.0, "z": -0.1, "diameter": 0.1}},
            {},
            tmp_path / "solver",
            tmp_path / "post",
        )


# --------------------------------------------------------------------------------------
# 3. Naval Architecture & Tank: Holtrop singularities, 1984 1+k, Prohaska, Townsin 2021, blockage
# --------------------------------------------------------------------------------------
def test_holtrop_extreme_barge_and_high_bulb_singularities_and_1984_form_factor():
    # Extreme full barge with L/B < 2, Cp > 0.95, Cwp = 1.0, and bulb h_b > 2/3 T_fwd
    barge = na.HoltropInput(
        L=30.0,
        B=18.0,  # L/B = 1.667 < 2.0
        T=4.0,
        vol=30.0 * 18.0 * 4.0 * 0.96,
        cb=0.96,
        cp=0.965,
        cm=0.995,
        cwp=1.0,
        lcb=2.0,
        a_bt=4.5,
        h_b=3.4,  # 0.85 * T > 0.6 * T!
        a_t=3.0,
    )
    hb_before = barge.h_b
    for V in (3.0, 9.0):  # Fn ~ 0.175 and Fn ~ 0.525 (> 0.45!)
        res = na.holtrop_resistance(barge, V)
        assert barge.h_b == hb_before  # never mutated!
        assert math.isfinite(res.R_T) and res.R_T > 0.0
        assert math.isfinite(res.R_W) and math.isfinite(res.R_B)
    res_hi = na.holtrop_resistance(barge, 9.0)
    assert res_hi.notes["valid_fn_range"] == 0.0
    assert "warning" in res_hi.notes

    prop = na.holtrop_propulsion(barge, D=2.5, cf=res_hi.cf, one_plus_k=res_hi.one_plus_k1, c_a=0.0, screws=1)
    assert math.isfinite(prop["w"]) and math.isfinite(prop["t"]) and math.isfinite(prop["eta_H"])

    # Burrill clamping at extreme cavitation numbers
    assert na.burrill_limit(-0.5, "10") > 0.0
    bur = na.burrill(thrust=5000.0, D=2.0, n=12.0, V_A=8.0, P_D=1.0, AE_A0=0.6, h_shaft=-15.0, rho=1026.021)
    assert math.isfinite(bur["sigma_07R"]) and bur["sigma_07R"] >= 0.02 and bur["tau_limit"] > 0.0

    # Holtrop 1984 form factor vs 1982 default
    ship = na.HoltropInput(L=120.0, B=20.0, T=7.5, vol=120.0 * 20.0 * 7.5 * 0.70, cb=0.70, cp=0.72, cm=0.972, cwp=0.81)
    k82 = na.holtrop_form_factor(ship, form_factor_year=1982)
    k84 = na.holtrop_form_factor(ship, form_factor_year=1984)
    assert k84 == pytest.approx(na.holtrop_form_factor_1984(ship))
    assert k82 != pytest.approx(k84)
    assert 1.10 < k84 < 1.35
    r84 = na.holtrop_resistance(ship, 7.5, form_factor_year=1984)
    assert r84.one_plus_k1 == pytest.approx(k84)


def test_prohaska_form_factor_and_ittc_2021_roughness_and_tank_blockage():
    # Prohaska exact recovery: C_T = (1 + k) C_F + a Fn^4
    fns = np.array([0.08, 0.11, 0.14, 0.17, 0.20, 0.28])
    cfs = np.array([0.0036, 0.0034, 0.00325, 0.00312, 0.00302, 0.00285])
    true_1pk, true_a = 1.185, 0.42
    cts = true_1pk * cfs + true_a * (fns**4)
    pro = na.prohaska_form_factor(fns, cts, cfs, fn_range=(0.10, 0.22))
    assert pro["n_points"] == 4
    assert pro["one_plus_k"] == pytest.approx(true_1pk, rel=1e-12)
    assert pro["a"] == pytest.approx(true_a, rel=1e-12)
    assert pro["r2"] == pytest.approx(1.0, abs=1e-12)

    # ITTC 2021 Townsin roughness + C_A vs 1978 Bowden-Davison
    kw = dict(c_t_model=0.0042, re_model=5.0e6, one_plus_k=1.18, scale=25.0, speed_ship=8.0, length_ship=150.0, wetted_area_ship=4200.0)
    e78 = na.ittc78_extrapolate(**kw)
    e21 = na.ittc78_extrapolate(**kw, roughness_method="2021")
    assert e78["roughness_method"] == "1978" and e78["C_A"] == 0.0
    assert e21["roughness_method"] == "2021"
    re_s = e21["Re_ship"]
    exp_dcf = 0.044 * ((150e-6 / 150.0) ** (1.0 / 3.0) - 10.0 * re_s ** (-1.0 / 3.0)) + 0.000125
    exp_ca = max(-0.0002, (5.68 - 0.6 * math.log10(re_s)) * 1e-3)
    assert e21["delta_C_F"] == pytest.approx(exp_dcf, rel=1e-12)
    assert e21["C_A"] == pytest.approx(exp_ca, rel=1e-12)

    # Unification of 15 °C water properties with tank.py
    sea15 = tank.properties("sea", 15.0)
    fresh15 = tank.properties("fresh", 15.0)
    assert na.FLUID_PRESETS["ittc_sea_water_15C"]["rho"] == pytest.approx(sea15["density"])
    assert na.FLUID_PRESETS["ittc_sea_water_15C"]["mu"] == pytest.approx(sea15["viscosity"])
    assert na.FLUID_PRESETS["ittc_fresh_water_15C"]["rho"] == pytest.approx(fresh15["density"])
    assert na.FLUID_PRESETS["ittc_fresh_water_15C"]["mu"] == pytest.approx(fresh15["viscosity"])

    # Tank blockage corrections: Schuster, Scott, Tamura
    b_sch = tank.tank_blockage_correction(1.8, 0.16, 8.0, 4.0, 0.287, 0.70, method="schuster")
    m = 0.16 / 32.0
    assert b_sch["dV_over_V"] == pytest.approx(m / (1.0 - m - 0.287**2), rel=1e-12)
    b_sco_lo = tank.tank_blockage_correction(1.8, 0.16, 8.0, 4.0, 0.287, 0.55, method="scott")
    b_sco_hi = tank.tank_blockage_correction(1.8, 0.16, 8.0, 4.0, 0.287, 0.82, method="scott")
    b_tam = tank.tank_blockage_correction(1.8, 0.16, 8.0, 4.0, 0.287, 0.70, method="tamura", L=5.0)
    assert 0.0 < b_sco_lo["dV_over_V"] < b_sco_hi["dV_over_V"]
    assert b_tam["dV_over_V"] == pytest.approx(0.67 * m * (5.0 / 8.0) ** 0.75 / (1.0 - 0.287**2), rel=1e-12)
    with pytest.raises(ValueError):
        tank.tank_blockage_correction(1.8, 0.16, 8.0, 4.0, 1.05, 0.70)


# --------------------------------------------------------------------------------------
# 4. Intact Stability: free-to-trim GZ, area clamping, port TCG, IMO 2008 IS Code, scale units
# --------------------------------------------------------------------------------------
def _fore_aft_asymmetric_hull() -> trimesh.Trimesh:
    """Closed hull with wide flaring stern (+x) and narrow bow (-x) so large heel induces bow-down trim."""
    xs = np.linspace(-2.0, 2.0, 25)
    zs = np.linspace(-0.3, 0.3, 13)
    verts = []
    for x in xs:
        aft_flare = 0.25 + 0.25 * ((x + 2.0) / 4.0)  # half-beam 0.25 at bow, 0.50 at stern
        for z in zs:
            flare = 1.0 + (0.6 * (z + 0.3) / 0.6) * ((x + 2.0) / 4.0)
            hb = aft_flare * flare
            verts.extend([[x, hb, z], [x, -hb, z]])
    return trimesh.PointCloud(np.asarray(verts)).convex_hull


def test_free_to_trim_gz_and_area_clamping_and_port_tcg_and_imo_2008():
    hull = _fore_aft_asymmetric_hull()
    z_wl = hydro.find_waterline(hull, draft=0.28, rho=1000.0)
    hyd_obj = hydro.hydrostatics_at(hull, z_wl, rho=1000.0)
    hull_cfd = hull.copy()
    hull_cfd.apply_translation([-hyd_obj.x_mid, 0.0, -z_wl])
    hyd = hyd_obj.as_dict()

    cg = stb.centre_of_gravity({"lcg": None, "kg": 0.28, "tcg": 0.0}, hyd)
    gz_fixed = stb.gz_curve(hull_cfd, hyd, cg, max_deg=60.0, step_deg=10.0, free_trim=False)
    gz_free = stb.gz_curve(hull_cfd, hyd, cg, max_deg=60.0, step_deg=10.0, free_trim=True)

    assert gz_fixed["fixed_trim"] is True
    assert gz_free["fixed_trim"] is False and gz_free["free_trim"] is True
    trims = [abs(r.get("trim_deg", 0.0)) for r in gz_free["rows"] if r.get("phi", 0) >= 20.0]
    assert max(trims) > 0.1  # asymmetric fore-aft flare trims noticeably when heeled
    # Releasing trim constraint lowers or equals potential energy -> free-trim GZ <= fixed-trim GZ
    assert gz_free["GZ"][3] <= gz_fixed["GZ"][3] + 1e-4

    # Port TCG (< 0) evaluates port heel and matches starboard heel with +|TCG| on a symmetric box
    box = trimesh.creation.box(bounds=[[-2.0, -0.5, -0.25], [2.0, 0.5, 0.25]])
    hb = hydro.hydrostatics_at(box, 0.0, rho=1000.0).as_dict()
    cg_stbd = stb.centre_of_gravity({"kg": 0.26, "tcg": +0.025}, hb)
    cg_port = stb.centre_of_gravity({"kg": 0.26, "tcg": -0.025}, hb)
    gz_stbd = stb.gz_curve(box, hb, cg_stbd, max_deg=45.0, step_deg=5.0)
    gz_port = stb.gz_curve(box, hb, cg_port, max_deg=45.0, step_deg=5.0)
    assert gz_port["heel_direction"] == "port"
    assert np.allclose(gz_port["GZ"], gz_stbd["GZ"], atol=1e-6)

    # Dynamic stability area clamping past angle of vanishing stability (tender low-freeboard high-KG box)
    # Box B=1.0, T=0.25, freeboard=0.08 -> deck immerses at ~9 deg; with KG=0.452 (GM0=+0.0063), phi_v ~ 14.5 deg < 30 deg!
    tender_box = trimesh.creation.box(bounds=[[-2.0, -0.5, -0.25], [2.0, 0.5, 0.08]])
    hb_tender = hydro.hydrostatics_at(tender_box, 0.0, rho=1000.0).as_dict()
    cg_tender = stb.centre_of_gravity({"kg": 0.452, "tcg": 0.0}, hb_tender)
    gz_tender = stb.gz_curve(tender_box, hb_tender, cg_tender, max_deg=50.0, step_deg=5.0)
    assert gz_tender["vanishing_angle_deg"] is not None and gz_tender["vanishing_angle_deg"] < 30.0
    assert gz_tender["GZ"][-1] < 0.0
    assert gz_tender["area_0_30"] > 0.0
    assert gz_tender["area_0_40"] == pytest.approx(gz_tender["area_0_30"], rel=1e-6)
    assert gz_tender["area_30_40"] == 0.0

    # IMO MSC.267(85) 2008 IS Code evaluation at ship scale (lambda = 25)
    cg_good = stb.centre_of_gravity({"kg": 0.28, "tcg": 0.0}, hb)
    stab_good = stb.compute(
        {"hull": {"scale_ratio": 25.0}, "stability": {"kg": 0.28}},
        hb,
        mesh_cfd=box,
        rho=1000.0,
        g=9.81,
        log=lambda _m: None,
    )
    imo = stab_good["imo_criteria"]
    assert imo["scale"] == pytest.approx(25.0)
    assert set(imo["criteria"].keys()) == {"area_0_30", "area_0_40", "area_30_40", "gz_30_plus", "angle_max_gz", "gm0"}
    assert imo["passed"] is True
    assert imo["failed"] == []

    imo_fail = stb.imo_is_code_2008(gz_tender, stb.static_stability(hb_tender, cg_tender), scale=10.0)
    assert imo_fail["passed"] is False
    assert "area_30_40" in imo_fail["failed"]

    # Scale-aware units on hydrostatic curves (>= 10,000 kg uses [t] instead of [kg])
    ship_box = trimesh.creation.box(bounds=[[-30.0, -6.0, -4.0], [30.0, 6.0, 4.0]])
    h_ship = hydro.hydrostatics_at(ship_box, 0.0, rho=1026.021).as_dict()
    stab_ship = stb.compute({"stability": {"kg": 3.5}}, h_ship, mesh_cfd=ship_box, rho=1026.021, log=lambda _m: None)
    pc = stb.plotly_curves(stab_ship, report_html._layout)
    assert pc["data"][0]["name"] == "displacement [t]"
    assert pc["layout"]["xaxis"]["title"]["text"] == "displacement [t]"


# --------------------------------------------------------------------------------------
# 5. Propdesign full-scale Re, sternroom annulus, wake warning, hull_maps & hull_figure
# --------------------------------------------------------------------------------------
def test_propdesign_reynolds_correction_sternroom_annulus_wake_and_maps(tmp_path):
    params = {
        "hydrostatics": {"LWL": 4.0, "BWL": 0.65, "T": 0.26, "VOLM": 0.48, "CB": 0.71, "CP": 0.73, "CM": 0.97, "CWP": 0.82, "LCB_pct": -1.2, "WSA": 3.4},
        "features": {"T_mid": 0.26, "T_max": 0.26},
        "fluids": {"water": {"rho": 999.1026, "mu": 1.1376e-3}},
        "speed": {"V": 1.5},
        "propeller": {"diameter": 0.16, "x": 1.85, "y": 0.0, "z": -0.14},
    }
    cfg_on = {"hull": {"scale_ratio": 30.0}, "propeller_design": {"diameter_rule": "largest", "reynolds_correction": True}}
    cfg_off = {"hull": {"scale_ratio": 30.0}, "propeller_design": {"diameter_rule": "largest", "reynolds_correction": False}}
    d_on = propdesign.design(None, params, cfg_on)
    d_off = propdesign.design(None, params, cfg_off)
    c4_on = next(c for c in d_on["candidates"] if c["Z"] == 4)
    c4_off = next(c for c in d_off["candidates"] if c["Z"] == 4)
    assert c4_on["Re_075R"] > 2.5e6
    assert c4_on["reynolds_corrected"] is True
    assert c4_off["reynolds_corrected"] is False
    assert c4_on["eta_0"] > c4_off["eta_0"]

    # sternroom.Room.disk_inside: shaft bossing inside hub does NOT trigger blade-annulus collision
    boss = trimesh.creation.cylinder(radius=0.012, height=0.4, transform=trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
    rm = sternroom.Room(boss)
    assert rm.disk_inside(0.0, 0.0, 0.0, R=0.10, hub_ratio=0.0) is True
    assert rm.disk_inside(0.0, 0.0, 0.0, R=0.10, hub_ratio=0.20) is False

    # wake.nominal_wake records warning when hull.contains raises
    class _BrokenHull:
        def contains(self, _pts):
            raise RuntimeError("synthetic raycast failure")

    yy, zz = np.meshgrid(np.linspace(0.0, 0.15, 16), np.linspace(-0.25, 0.0, 16))
    pts = np.column_stack([np.zeros(yy.size), yy.ravel(), zz.ravel()])
    u = np.full(yy.size, 0.85)
    wk = wake.nominal_wake(pts, u, wake.PropellerDisk(x=0.0, z=-0.12, diameter=0.14, hub_diameter=0.025), speed=1.0, hull=_BrokenHull())
    assert len(wk["warnings"]) == 1 and "RuntimeError" in wk["warnings"][0]

    # hull_maps.compute_separation counts reversed side faces on BOTH port and starboard in full domain
    d_sep = {
        "L": 4.0,
        "x_bow": -2.0,
        "rho": 1000.0,
        "V": 2.0,
        "hull_face_centroid": np.array([[1.5, 0.4, -0.1], [1.5, -0.4, -0.1], [0.0, 0.4, -0.1], [0.0, -0.4, -0.1]]),
        "hull_face_area_vec": np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]),
        "hull_face_wss": np.array([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        "hull_face_p": np.zeros(4),
    }
    sep = hull_maps.compute_separation(d_sep)
    assert sep["reversed_fraction"] == pytest.approx(0.5)
    assert sep["reversed_side_fraction"] == pytest.approx(0.5)

    # hull_figure on asymmetric full hull writes PNG cleanly
    asym = trimesh.creation.box(bounds=[[-1.5, -0.2, -0.2], [1.5, 0.4, 0.2]])
    stl_p = tmp_path / "asym.stl"
    asym.export(str(stl_p))
    out_fig = hull_figure.figure(stl_p, {"features": {"half_model": False, "LWL": 3.0}}, tmp_path / "understood.png")
    assert out_fig is not None and out_fig.is_file()


# --------------------------------------------------------------------------------------
# 6. Reports: PDF XML escaping + Verdict + portable paths, study_report </script> XSS, HTML & PPTX pagination
# --------------------------------------------------------------------------------------
def test_pdf_html_pptx_and_study_reports_escape_special_chars_resolve_moved_figures_and_paginate(tmp_path):
    from PIL import Image as PILImage

    work = tmp_path / "moved_run"
    (work / "post").mkdir(parents=True)
    (work / "hydro").mkdir(parents=True)
    (work / "sweep").mkdir(parents=True)
    (work / "refine").mkdir(parents=True)

    # Create valid tiny PNGs in work/post, work/hydro, work/sweep, and a relative logo in work/
    for rel in (
        "logo_client.png",
        "post/convergence_cd_cf.png",
        "post/yplus_hist.png",
        "post/sweep_curve.png",
        "hydro/hull_as_understood.png",
    ):
        im = PILImage.new("RGB", (64, 40), color=(27, 54, 93))
        im.save(work / rel)

    cfg = _base_cfg()
    cfg["project_name"] = "R&D_Ship"
    cfg["hull"]["file"] = r"C:\R&D\Smith & Sons\hull_<v2>.step"
    cfg["report"] = {
        "title": "Resistance & Powering <Fn < 0.4>",
        "client": "Smith & Sons <Marine>",
        "author": "A & B Naval <script>alert(1)</script>",
        "date": "25 Nov 2026 <script>bad()</script>",
        "client_logo": "logo_client.png",
        "html_plotlyjs": "cdn",
    }

    params = {
        "hydrostatics": {"LWL": 3.0, "BWL": 0.3, "T": 0.18, "VOLM": 0.08, "DISP": 80.0, "WSA": 1.4, "AWP": 0.6, "AM": 0.04,
                         "LCB": 0.0, "LCB_pct": 0.0, "VCB": 0.1, "BMT": 0.05, "KMT": 0.15, "CB": 0.5, "CP": 0.66, "CM": 0.75, "CWP": 0.67, "freeboard": 0.1},
        "domain": {"symmetry": "half", "x_in": -4.0, "x_out": 8.0, "y_min": 0.0, "y_max": 3.0, "z_bottom": -3.0, "z_top": 1.5,
                   "bois": [{"name": "Domain & BOI <1>", "shape": "box", "size_mesh": 0.02, "enabled": True}]},
        "mesh_sizes": {"min_size": 0.005, "max_size": 0.2, "face_size_ship": 0.015, "growth_rate": 1.2, "prism_layers": 6,
                       "prism_first_height": 0.002, "prism_growth": 1.2, "prism_band_thickness": 0.03},
        "speed": {"V": 1.4, "knots": 2.72, "Fn": 0.258, "Re": 4.0e6},
        "fluids": {"water": {"rho": 999.1, "mu": 1.138e-3}},
        "gravity": 9.81,
        "reference_values": {"area": 0.7, "area_note": "half & wetted <area>"},
    }
    # Record STALE paths from another machine to test portable figure resolution!
    results = {
        "speed": params["speed"],
        "hydrostatics": params["hydrostatics"],
        "fluids": params["fluids"],
        "symmetry": {"domain": "half"},
        "full_ship": {"R_total": 4.2, "C_T": 0.0043, "C_F": 0.0032, "C_F_ittc57": 0.0031, "C_P": 0.0011, "C_R": 0.0011,
                      "C_W_estimate": 0.0007, "one_plus_k": 1.12, "P_E": 5.88, "F_vertical": -1.2, "M_pitch": 0.3},
        "holtrop_mennen": {"R_T": 4.1, "C_T": 0.0042, "cf": 0.0031, "one_plus_k1": 1.12, "R_W": 0.7, "S": 1.4, "P_E": 5.74},
        "fluent": {"cd_drag": 0.0043, "cf_friction": 0.0032, "wetted_area_model": 0.7, "force_source": "pressure & shear"},
        "attitude_estimate": {"sinkage_m": 0.001, "trim_deg": 0.05},
        "figures": [r"Z:\old_server\runs\job1\post\convergence_cd_cf.png"],
        "yplus": {"verdict": "good", "stats": {"area_weighted_mean": 45.0, "min": 12.0, "max": 90.0, "target": 50.0, "band": [30, 300], "fraction_in_band": 0.92},
                  "figure": r"Z:\old_server\runs\job1\post\yplus_hist.png"},
    }
    sweep = {
        "n_speeds": 16,
        "sizing_speed": 2.0,
        "figures": [r"Z:\old_server\runs\job1\post\sweep_curve.png"],
        "rows": [
            {"V_ms": 0.8 + 0.08 * i, "V_kn": 1.55 + 0.15 * i, "Fn": 0.15 + 0.015 * i, "Re": 2.5e6 + 2e5 * i,
             "C_T": 0.0040 + 1e-5 * i, "C_F": 0.0031, "C_P": 0.0009, "R_T_N": 2.0 + 0.3 * i, "P_E_W": (2.0 + 0.3 * i) * (0.8 + 0.08 * i),
             "holtrop_R_T_N": 1.95 + 0.3 * i,
             "yplus_mean": 40.0, "w_nominal": 0.21, "verdict": "plausible" if i % 2 == 0 else "check & verify"}
            for i in range(16)
        ],
    }
    refine = {
        "levels": [
            {"level": "coarse <script>x</script>", "factor": 1.414, "cell_count": 100000, "C_T": 0.0045, "C_F": 0.0032, "C_P": 0.0013, "R_T_N": 4.4, "yplus_mean": 50.0},
            {"level": "medium & base", "factor": 1.0, "cell_count": 280000, "C_T": 0.00435, "C_F": 0.0032, "C_P": 0.00115, "R_T_N": 4.25, "yplus_mean": 45.0},
            {"level": "fine > 1", "factor": 0.707, "cell_count": 790000, "C_T": 0.00430, "C_F": 0.0032, "C_P": 0.00110, "R_T_N": 4.20, "yplus_mean": 42.0},
        ],
        "gci": {},
    }
    checks = [{"status": "warn", "group": "Domain & BOI", "name": "Fn < 0.4 & clearance", "detail": "Check clearance < 0.25 D & wake", "fix": "Use B & T > 0.2"}]

    (work / "hydro" / "hull_params.json").write_text(json.dumps(params), encoding="utf-8")
    (work / "post" / "resistance_results.json").write_text(json.dumps(results), encoding="utf-8")
    (work / "sweep" / "sweep_results.json").write_text(json.dumps(sweep), encoding="utf-8")
    (work / "refine" / "refinement_results.json").write_text(json.dumps(refine), encoding="utf-8")

    # Portable resolver check
    resolved = report_cover.resolve_figure_path(r"Z:\old_server\runs\job1\post\convergence_cd_cf.png", work)
    assert resolved == work / "post" / "convergence_cd_cf.png"

    # PDF build: must not crash on &, <, >, resolves relative logo and moved figures, includes Verdict column
    rb = report_pdf.ReportBuilder(cfg, work, work / "report" / "out.pdf", checks=checks)
    assert rb.cover_info["logo"] == work / "logo_client.png"
    pdf_path = rb.build()
    assert pdf_path.is_file() and pdf_path.stat().st_size > 2000

    # HTML build: escapes date, captions, refine level names, embeds moved figures
    html_path = report_html.build_html_report(cfg, work, work / "report" / "out.html", checks=checks, plotlyjs="cdn")
    html_txt = html_path.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_txt
    assert "<script>bad()</script>" not in html_txt
    assert "<script>x</script>" not in html_txt
    assert "&lt;script&gt;bad()&lt;/script&gt;" in html_txt
    assert "data:image/png;base64," in html_txt

    # PPTX build: 16 sweep rows (> 12) paginated into 2 slides, no table overflows 7.5"
    pptx_path = report_pptx.build_deck(cfg, work, work / "report" / "out.pptx", checks=checks)
    assert pptx_path.is_file()
    from pptx import Presentation

    prs = Presentation(str(pptx_path))
    sweep_slides = [
        s for s in prs.slides
        if any(sh.has_text_frame and sh.text_frame.text.strip() == "Resistance curve" for sh in s.shapes)
    ]
    assert len(sweep_slides) == 2
    for s in sweep_slides:
        for sh in s.shapes:
            if sh.has_table:
                assert len(sh.table.rows) <= 13  # 1 header + at most 12 data rows
                assert (sh.top + sh.height) / 914400.0 <= 7.5 + 1e-3

    # study_report.py: </script> in design label must be escaped in window.HR_COMPARE and DOM
    study_dir = tmp_path / "study_xss"
    d1 = study_dir / "d1" / "post"
    d1.mkdir(parents=True)
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -0.5]], dtype=np.float32)
    t = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int32)
    np.savez(d1 / "surfaces_3d.npz", hull_vertices=v, hull_triangles=t, hull_cp=np.array([0.1, -0.1, 0.05, 0.0], dtype=np.float32), meta=json.dumps({"half_model": True}))

    evil_label = "</script><script>alert('xss')</script> & Design <1>"
    study_obj = {"name": "XSS & Check", "kind": "hull", "run": "single", "unit": "m/s", "base_cfg": {"project_name": "p"}}
    study_rows = [{"n": 1, "label": evil_label, "state": "done", "folder": str(study_dir / "d1"), "R_T_N": 4.2, "C_T": 0.0042, "C_F": 0.0031}]
    st_html = study_report.html(study_dir, study_obj, study_rows, study_dir / "study_report.html", plotlyjs="cdn")
    st_txt = st_html.read_text(encoding="utf-8")
    assert "</script><script>" not in st_txt
    raw_json = st_txt.split("window.HR_COMPARE = ", 1)[1].split(";\n", 1)[0]
    assert "</script>" not in raw_json
    parsed = json.loads(raw_json)
    assert parsed["designs"][0]["label"] == evil_label

    # propulsion_report portable figure resolution
    fig_block = propulsion_report._fig(r"Z:\moved\post\yplus_hist.png", "caption", work=work)
    assert fig_block is not None and Path(fig_block["path"]) == work / "post" / "yplus_hist.png"
