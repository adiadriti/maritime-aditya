"""One or two propellers on any hull (0.18.0): the twin placement lies under the hull (not beside it, not at the end
of the search), a fine stern with no room under it gets the pair behind it with a warning, a single screw is placed
exactly as before, Holtrop's twin-screw factors are the 1982 formulas, the ship's wake of twin screws on open shafts
is the model's (ITTC), and the design-matrix tool's own checks pass on a hull."""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
import yaml  # noqa: E402

from hullres import arrangement as arr_mod  # noqa: E402
from hullres import checks as chk  # noqa: E402
from hullres import hydrostatics as hydro  # noqa: E402
from hullres import naval_arch as na  # noqa: E402
from hullres import propeller as pr  # noqa: E402
from hullres import sternroom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRANSOM = str(ROOT / "examples" / "transom" / "transom_full.stl")
WIGLEY = str(ROOT / "examples" / "wigley" / "wigley_half.stl")


def _setup(tmp_path, stl, arrangement, draft=None, froude=None, name="run", y_over_B=0.0, update="given"):
    c = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    # the placement as the configuration asks (0.19.0: the automatic propeller options start from the largest that fits,
    # which tests/test_propeller_choice.py covers)
    c.setdefault("powering", {})["propeller_update"] = update
    c["hull"].update({"file": stl, "mesh_file": stl, "units_scale": 1.0})
    if draft is not None:
        c["waterline"].update({"draft": draft, "displacement_t": None, "volume_m3": None, "waterline_z": None, "trim_deg": 0.0})
        c["stability"] = {"lcg": None, "kg": None, "tcg": 0.0, "tow_height": None}
    if froude is not None:
        c["speed"] = {"speed_ms": None, "speed_knots": None, "froude": froude}
    c["propeller"].update({"enabled": True, "model": "disk", "placement": "auto", "arrangement": arrangement, "y_over_B": y_over_B})
    p = hydro.compute_parametric_setup(c, stl, tmp_path / name, stability_curves=False)
    hull = trimesh.load(str(tmp_path / name / "hull_cfd_frame_full.stl"), force="mesh")
    return c, p, hull


def _rays_up(hull, x, ys, z, z_to):
    org = np.array([[x, y, z] for y in ys])
    loc, idx, _ = hull.ray.intersects_location(org, np.tile([0.0, 0.0, 1.0], (len(org), 1)), multiple_hits=True)
    hit = [False] * len(org)
    for q, i in zip(loc, idx):
        if z < q[2] <= z_to:
            hit[int(i)] = True
    return hit


# ---------------------------------------------------------------------------------------------- Holtrop's twin set
def test_holtrop_twin_screw_factors_are_the_1982_formulas_with_c_b_in_w_and_t():
    """Holtrop and Mennen (1982), ISP 29 p. 169: w = 0.3095 C_B + 10 C_V C_B - 0.23 D/sqrt(BT), t = 0.325 C_B -
    0.1885 D/sqrt(BT), eta_R = 0.9737 + 0.111 (C_P - 0.0225 lcb) - 0.06325 P/D (C_B in w and t, C_P only in eta_R)."""
    inp = na.HoltropInput(L=150.0, B=25.0, T=7.0, vol=0.60 * 150.0 * 25.0 * 7.0, cb=0.60, cp=0.62, cm=0.97, cwp=0.72, lcb=-1.0,
                          S=4500.0)                                  # vol and cwp do not enter the twin-screw formulas
    cf, one_plus_k, c_a = 0.0015, 1.2, 0.0002                        # C_V = 1.2 x 0.0015 + 0.0002 = 0.0020
    h = na.holtrop_propulsion(inp, 4.0, cf, one_plus_k, c_a, P_D=1.0, screws=2)
    k = 4.0 / math.sqrt(25.0 * 7.0)
    assert h["w"] == pytest.approx(0.3095 * 0.60 + 10 * 0.0020 * 0.60 - 0.23 * k, rel=1e-12)
    assert h["t"] == pytest.approx(0.325 * 0.60 - 0.1885 * k, rel=1e-12)
    assert h["eta_R"] == pytest.approx(0.9737 + 0.111 * (0.62 + 0.0225) - 0.06325, rel=1e-12)
    assert (h["w"], h["t"], h["eta_R"]) == pytest.approx((0.128, 0.138, 0.982), abs=1e-3) and not h["outside_typical"]
    assert "1982" in h["method"] and h["screws"] == 2


def test_the_ship_wake_of_twin_screws_on_open_shafts_is_the_models():
    """ITTC 7.5-02-03-01.4 (2021) 2.4.4: for twin screws on open shafts it is common to take w_TS = w_TM; the
    single-screw scaling is kept as an option (a twin skeg)."""
    ow = pr.bseries(4, 0.70, 1.0)
    D_M, V_M, t, w, lam = 0.2, 1.5, 0.18, 0.28, 25.0
    p = {"t": t, "w_T": w, "eta_R": 1.0, "n_propellers": 2}
    e = {"scale": lam, "one_plus_k": 1.2, "speed_ship": V_M * math.sqrt(lam), "wetted_area_ship": 4.0 * lam ** 2, "rho_ship": 1025.0,
         "mu_ship": 1.2e-3, "C_TS": 0.0030, "C_FS": 0.0015, "C_FM": 0.0035, "delta_C_F": 0.0002}
    cfg = {"propeller": {"open_water": {"source": "bseries", "Z": 4, "AE_A0": 0.70, "P_D": 1.0}}, "powering": {}}
    s2 = pr.ship_powering(p, {"ittc78": e}, {"propeller": {"diameter": D_M}}, cfg, ow)
    assert s2["w_TS"] == pytest.approx(w) and "twin screws" in s2["w_TS_rule"] and s2["n_propellers"] == 2
    assert s2["P_DS"] == pytest.approx(2 * s2["P_DS_per_shaft"])
    cfg_skeg = copy.deepcopy(cfg)
    cfg_skeg["powering"]["twin_wake_scaling"] = True
    s2k = pr.ship_powering(p, {"ittc78": e}, {"propeller": {"diameter": D_M}}, cfg_skeg, ow)
    s1 = pr.ship_powering(dict(p, n_propellers=1), {"ittc78": e}, {"propeller": {"diameter": D_M}}, cfg, ow)
    assert s2k["w_TS"] == pytest.approx(s1["w_TS"]) and s1["w_TS"] < w


# ---------------------------------------------------------------------------------------------- the twin placement
def test_twin_disks_go_under_a_transom_stern_not_beside_it_and_the_search_settings_do_not_move_them(tmp_path):
    c, p, hull = _setup(tmp_path, TRANSOM, "twin", draft=0.25, froude=0.267)
    arr = arr_mod.from_params(p)
    s = max(arr.disks, key=lambda d: d.y)
    D, B = s.diameter, p["hydrostatics"]["BWL"]
    room = p["propeller"]["room"]
    assert arr.n_propellers == 2 and arr.mirrored_pair() and p["domain"]["symmetry"] == "half"
    assert room["under_hull"] is True and not room.get("no_room_under_hull")
    # the hull above the disk across its width, by trimesh's own ray test (not the placement's)
    assert all(_rays_up(hull, s.x, np.linspace(s.y - 0.5 * D, s.y + 0.5 * D, 7), s.z, D))
    assert 0.2 < s.y / B < 0.35 and s.y < max(room["lateral_grid"]) - 1e-9          # not decided by the beam limit
    assert (2 * s.y - D) / D >= 0.25 - 1e-6 and room["tip_clearance_over_D"] >= 0.25 - 1e-3
    f = p["features"]
    assert s.x > f["x_stern"] - 0.35 * f["LWL"] + 0.05 * D                            # not decided by the window
    alt = sternroom.fit(hull, f, room["D_start"], 0.18, room["requirements"], 0.0, n_propellers=2, window_over_L=0.45, n_lateral=25)
    step = (max(room["lateral_grid"]) - min(room["lateral_grid"])) / (len(room["lateral_grid"]) - 1)
    assert abs(alt["x"] - s.x) <= 0.5 * D and abs(alt["y"] - s.y) <= step + 1e-9 and alt["diameter"] == pytest.approx(D)
    rep = chk.run_setup_checks(c, p, hull=hull)
    row = next(x for x in rep.checks if x.name == "Twin propellers: under the hull")
    assert row.status == "ok" and rep.count("fail") == 0


def test_a_fine_stern_has_no_room_under_it_so_the_pair_goes_behind_with_a_warning(tmp_path):
    c, p, hull = _setup(tmp_path, WIGLEY, "twin")
    arr = arr_mod.from_params(p)
    s = max(arr.disks, key=lambda d: d.y)
    room = p["propeller"]["room"]
    f = p["features"]
    assert room["under_hull"] is False and "no disk down to 0.3 T fits under this stern" in room["no_room_under_hull"]
    assert s.x >= float(f.get("x_aft", f["x_stern"])) - 1e-9                          # behind the aft end, never beside the hull
    assert s.diameter == pytest.approx(room["D_start"])                               # the full diameter behind it
    rep = chk.run_setup_checks(c, p, hull=hull)
    row = next(x for x in rep.checks if x.name == "Twin propellers: under the hull")
    assert row.status == "warn" and "single screw" in (row.fix or "") and rep.count("fail") == 0
    assert "behind the hull's aft end" in p["propeller"]["rule"]


def test_a_single_screw_is_placed_exactly_as_in_0_17_0(tmp_path):
    _c, p, _h = _setup(tmp_path, TRANSOM, "single", draft=0.25, froude=0.267, name="t")
    assert (p["propeller"]["x"], p["propeller"]["y"], p["propeller"]["diameter"]) == pytest.approx((1.9271484375, 0.0, 0.125), abs=1e-12)
    assert [b["name"] for b in p["domain"]["bois"] if b["name"].startswith("boi_prop")] == ["boi_propeller", "boi_propdisk"]
    _c, w, _h = _setup(tmp_path, WIGLEY, "single", name="w")
    assert w["propeller"]["x"] == pytest.approx(1.533048699423671, abs=1e-12) and w["domain"]["symmetry"] == "full"


# ---------------------------------------------------------------------------------------------- the tool itself
def test_the_design_matrix_tool_passes_a_twin_cell(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    import validate_designs as vd

    base = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    case = {"name": "transom (example)", "file": Path(TRANSOM), "draft": 0.25, "froude": 0.267}
    r = vd.evaluate(case, "twin", base, tmp_path, 25.0)
    assert r["issues"] == [] and r["verdict"] == "pass" and r["under_hull"] is True and r["n"] == 2
    assert "1982" in r["holtrop"] and r["lam"] == pytest.approx(25.0)
    paths = vd.write([r], tmp_path, 25.0)
    assert "1 pass" in paths["md"].read_text(encoding="utf-8") and paths["html"].is_file()


# ---------------------------------------------------------------------------------------------- the words for N propellers
def _twin_run_folder(tmp_path):
    """A run folder of a twin pair: the design-data fixture's hull marked twin, a twin self-propulsion point (t 0.15)
    and its ship powering, and the design data made from them."""
    import json

    sys.path.insert(0, str(ROOT / "tests"))
    from test_propdesign_chain import _params_results

    from hullres import propdesign

    params, res, cfg = _params_results()
    res["nominal_wake"].update(u_mean_over_V=0.70, w_r_weighted=0.31, w_min=0.1, w_max=0.6, n_points=900)   # as post writes it
    params["arrangement"] = {"kind": "twin", "n_propellers": 2, "twin_hand": "outward"}
    ow = pr.bseries(4, 0.70, 1.0)
    D, V, rho, n = 0.157, 1.6287, 998.2, 14.0
    T, Q, _J = pr.thrust_for(n, V * 0.85, D, rho, ow)
    F_D = 1.0
    pw = pr.powering(T, Q, n, D, rho, V, 2 * T * 0.85 + F_D, F_D, ow, n_propellers=2)
    pw.update(rpm=60 * n, n=n, settled=True, updates=4, disk="fluid zone", renorm=1.0, renorms=[1.0, 1.0], hand="outward-turning")
    e = {"scale": 25.0, "one_plus_k": 1.142, "speed_ship": V * 5, "wetted_area_ship": 2.663 * 625, "rho_ship": 1025.9, "mu_ship": 1.2209e-3,
         "C_TS": 0.0030, "C_FS": 0.0015, "C_FM": 0.0035, "delta_C_F": 0.0002}
    pw["ship"] = pr.ship_powering(pw, {"ittc78": e}, {"propeller": {"diameter": D}},
                                  {"propeller": {"open_water": {"source": "bseries", "Z": 4, "AE_A0": 0.70, "P_D": 1.0}}, "powering": {}}, ow)
    res["powering"] = pw
    w = tmp_path / "twin_run"
    (w / "hydro").mkdir(parents=True)
    (w / "post").mkdir()
    (w / "hydro" / "hull_params.json").write_text(json.dumps(params), encoding="utf-8")
    (w / "post" / "resistance_results.json").write_text(json.dumps(res, default=float), encoding="utf-8")
    (w / "config_run.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    propdesign.run(w, cfg, log=lambda m: None)
    d = json.loads((w / "post" / "propeller_design.json").read_text(encoding="utf-8"))
    return w, pw, d


def test_twin_results_read_per_propeller_per_shaft_and_in_total_in_the_reports_and_on_the_pages(tmp_path):
    from hullres import scene_words as sw

    w, pw, d = _twin_run_folder(tmp_path)
    assert d["n_propellers"] == 2 and d["required"]["T_total"] == pytest.approx(2 * d["required"]["T"])
    rows = dict(sw.powering_rows(pw))
    assert rows["Propellers"].startswith("2, twin screws") and "Thrust T / torque Q (each propeller)" in rows
    assert "per shaft" in rows["Delivered power P_D = 2π n Q × 2"] and "per shaft" in rows["Ship: delivered power P_DS / effective power P_ES"]
    assert "twin screws on open shafts" in rows["Ship: effective wake w_TS / thrust deduction t"]
    full = dict(sw.propeller_design_rows(d))
    assert full["Recommended propeller"].startswith("2 × B") and "Delivered / brake power / engine rating per shaft" in full
    assert "Holtrop 1982 (twin): w / t / η_R" in full and "in total" in full["Thrust asked (each propeller)"]
    short = dict(sw.propeller_design_rows(d, short=True))
    assert short["Recommended"].startswith("2 × B") and "Per shaft" in short
    # the factors' source decides the short label: Holtrop when the CFD point was not used
    assert sw._short_source("Holtrop and Mennen (1982), twin screw: the effective wake (the CFD self-propulsion point was not used)") \
        == "Holtrop 1982 (twin)"
    # the Results card and the Tow tank row
    from test_gui_feedback import _project

    from hullres_gui.panels_quick import TowTankPanel
    from hullres_gui.panels_run import ResultsPanel

    prj, _msgs = _project(tmp_path)
    page = ResultsPanel(prj)
    page.set_work_dir(w)
    assert page.pd_lab.text().startswith("2 × B")
    card = {page.pd_table.item(i, 0).text(): page.pd_table.item(i, 1).text() for i in range(page.pd_table.rowCount())}
    assert card["Propellers"].startswith("2, twin screws") and "Thrust asked (each propeller)" in card
    assert card["Self-propulsion point (CFD)"].startswith("2 propellers") and "in total" in card["Self-propulsion point (CFD)"]
    tank = TowTankPanel(prj)
    tank.work_provider = lambda: w
    tank.refresh_results()
    kp = {tank.kpis.item(i, 0).text(): tank.kpis.item(i, 1).text() for i in range(tank.kpis.rowCount())}
    assert kp["Self-propulsion"].startswith("2 propellers") and kp["Propeller design data"].startswith("2 × B")


def test_the_gui_keeps_the_polar_grid_follows_every_propeller_input_and_drops_a_typed_shaft_on_a_new_hull(tmp_path):
    from test_gui_feedback import _project

    prj, msgs = _project(tmp_path)
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))
    prj.set_propeller(arrangement="twin", n_radial=8, n_circ=48)
    ds = prj.propeller_disks()
    assert len(ds) == 2 and ds[0].y == pytest.approx(-ds[1].y) and (ds[0].n_radial, ds[0].n_circ) == (8, 48)
    assert any("twin propellers: shafts at y" in m for m in msgs)
    # any input of the propeller block moves the disk (here the blade number, which sets the 0.7 R clearance): placed again
    prj.cfg["propeller"].setdefault("open_water", {})["Z"] = 6
    assert prj.propeller_arrangement(compute=False) is None and prj.propeller_disks()
    # a typed shaft position belongs to that hull; y/B is a ratio and stays
    prj.set_propeller(y=0.2, y_over_B=0.3)
    assert prj.propeller_disks()[0].y == pytest.approx(0.2)
    prj.load_hull(str(ROOT / "examples" / "wigley" / "wigley_half.stl"))
    p = prj.propeller_cfg()
    assert p["y"] == 0.0 and p["y_over_B"] == 0.3 and p["arrangement"] == "twin" and p["placement"] == "auto"


def test_a_typed_twin_shaft_position_is_used_although_the_configuration_says_y_0(tmp_path):
    """The configuration's default y is 0.0: it must not hide propeller.y_over_B (it did, so a y/B typed on the Tow tank
    page never reached the placement while the design data used it)."""
    c, p, hull = _setup(tmp_path, TRANSOM, "twin", draft=0.25, froude=0.267, y_over_B=0.3)
    assert c["propeller"]["y"] == 0.0
    s = max(arr_mod.from_params(p).disks, key=lambda d: d.y)
    assert s.y == pytest.approx(0.3 * p["hydrostatics"]["BWL"], rel=1e-9)
    assert p["propeller"]["room"]["lateral_grid"] == [pytest.approx(s.y)]
