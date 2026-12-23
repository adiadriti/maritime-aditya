"""The set-up, the post-processing and the views follow the hull that is loaded: the Wigley demo keeps its
validated values, and a transom-stern hull (examples/transom), a slow and a fast run, and a full-scale
ship get sizes, a propeller disk, refinement boxes, checks and views that suit them, with nothing edited
by hand."""
import copy
import math
from pathlib import Path

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
import yaml  # noqa: E402

from hullres import autosize as az  # noqa: E402
from hullres import cfd_views  # noqa: E402
from hullres import checks as chk  # noqa: E402
from hullres import features as feat  # noqa: E402
from hullres import hydrostatics as hydro  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRANSOM = str(ROOT / "examples" / "transom" / "transom_full.stl")
WIGLEY = str(ROOT / "examples" / "wigley" / "wigley_half.stl")


def _cfg():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def _setup(tmp_path, stl, froude=0.267, draft=0.25, scale=1.0, sweep=None, name="run"):
    c = _cfg()
    c["hull"].update({"file": stl, "mesh_file": stl, "units_scale": scale})
    c["waterline"].update({"draft": draft, "displacement_t": None, "volume_m3": None, "waterline_z": None, "trim_deg": 0.0})
    c["speed"] = {"speed_ms": None, "speed_knots": None, "froude": froude}
    c["stability"] = {"lcg": None, "kg": None, "tcg": 0.0, "tow_height": None}
    c["sweep"] = dict(c.get("sweep") or {}, enabled=bool(sweep), unit="Fn", speeds=sweep or [], include_design_speed=True)
    p = hydro.compute_parametric_setup(c, stl, tmp_path / name, stability_curves=False)
    return c, p


# ---------------------------------------------------------------------------------------------- the Wigley demo is unchanged
def test_wigley_demo_keeps_its_values(tmp_path):
    c = _cfg()
    p = hydro.compute_parametric_setup(c, WIGLEY, tmp_path / "w", stability_curves=False)
    ms, d = p["mesh_sizes"], p["domain"]
    L, T = p["hydrostatics"]["LWL"], p["hydrostatics"]["T"]
    assert L == pytest.approx(3.014, rel=1e-6)
    assert (ms["min_size"], ms["max_size"], ms["face_size_ship"], ms["boi_size"], ms["prism_first_height"]) == pytest.approx((0.010, 0.080, 0.010, 0.040, 0.001), rel=1e-5)
    assert ms["prism_layers"] == 25 and ms["hull_prism_layers"] == 8 and ms["hull_prism_target_yplus"] == pytest.approx(50.0)
    from hullres import autosize as az

    beach = (c.get("solver") or {}).get("numerical_beach") or {}
    # Default config now uses the 'ittc' domain preset (1.5 L upstream, >= 2.5 L downstream, 1.0 L depth, 0.5 L air)
    behind_ittc = max(2.5 * L, az.behind_for_wave_window(L, az.wavelength(p["speed"]["V"]), beach, 1.6))
    assert d["x_in"] == pytest.approx(-2.0 * L, rel=1e-6) and d["x_out"] == pytest.approx(0.5 * L + behind_ittc, rel=1e-6)
    assert d["z_bottom"] == pytest.approx(-1.0 * L) and d["z_top"] == pytest.approx(0.5 * L)
    assert [b["name"] for b in d["bois"]] == ["boi_wake"]                 # a pointed stern asks for no extra box

    # And the 'workshop' preset reproduces the compact Ansys 2023 R2 Wigley workshop domain box verbatim
    c_ws = copy.deepcopy(c)
    c_ws["domain"] = az.apply_domain_preset(c_ws["domain"], "workshop")
    p_ws = hydro.compute_parametric_setup(c_ws, WIGLEY, tmp_path / "w_ws", stability_curves=False)
    d_ws = p_ws["domain"]
    behind_ws = max(1.0 * L, az.behind_for_wave_window(L, az.wavelength(p_ws["speed"]["V"]), beach, 1.6))
    assert d_ws["x_in"] == pytest.approx(-1.0 * L, rel=1e-6) and d_ws["x_out"] == pytest.approx(0.5 * L + behind_ws, rel=1e-6)
    assert d_ws["z_bottom"] == pytest.approx(-5.0 * T) and d_ws["z_top"] == pytest.approx(T)

    pr = p["propeller"]
    # 0.17.0: the disk of any stern keeps the class clearances (placement ratios gives the old stern-end position)
    rm = pr["room"]
    assert pr["diameter"] == pytest.approx(0.5 * T) and pr["x"] > 0.5 * L and "behind the hull's aft end" in pr["rule"]
    assert rm["tip_clearance_over_D"] >= 0.25 - 1e-9 and rm["baseline_clearance_over_D"] == pytest.approx(0.035, abs=1e-9)
    f = p["features"]
    assert f["stern"] == "pointed" and not f["bulb"]["present"] and f["scale"] == "model" and f["parallel_body"] is None
    assert p["holtrop_mennen"].get("R_TR", 0.0) == 0.0
    assert "L-scaled" in ms["derivation"]["boi_size"]


# ---------------------------------------------------------------------------------------------- what is found on a hull
def test_features_of_the_transom_hull():
    m = trimesh.load(TRANSOM)
    m.apply_transform(np.diag([-1.0, -1.0, 1.0, 1.0]))                      # model frame (bow +x) -> CFD frame (bow -x)
    f = feat.hull_features(m, V=1.67)
    tr = f["transom"]
    assert f["stern"] == "transom" and tr["immersed"] and tr["x"] == pytest.approx(2.0, abs=1e-6)
    assert tr["immersion"] == pytest.approx(0.075, rel=0.02) and tr["breadth"] == pytest.approx(0.45, rel=0.02)
    assert tr["Fn_T"] == pytest.approx(1.67 / math.sqrt(9.81 * tr["immersion"]), rel=1e-6) and "wet" in tr["regime"]
    assert f["flat_bottom_fraction"] > 0.3 and f["parallel_body"] is not None and not f["bow_direction_suspect"]
    # the same hull turned round: the flat face is at the bow
    m2 = trimesh.load(TRANSOM)
    assert feat.hull_features(m2, V=1.67)["bow_direction_suspect"] is True
    d = feat.default_propeller(m, f, {"diameter_over_T": 0.5, "z_over_T": -0.6, "hub_ratio": 0.18})
    assert d["x"] < tr["x"] - 0.5 * d["diameter"] and d["z"] + 0.5 * d["diameter"] < -0.2 * d["diameter"]
    ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    ring = np.column_stack([np.full(36, d["x"]), 0.5 * d["diameter"] * np.cos(ang), d["z"] + 0.5 * d["diameter"] * np.sin(ang)])
    assert not m.contains(ring).any()                                       # the whole disk is in the water


def test_propeller_placement_modes():
    assert feat.propeller_placement({"x_over_L_from_fp": 1.0, "z_over_T": -0.6, "diameter_over_T": 0.5}) == "auto"
    assert feat.propeller_placement({"placement": "auto", "x_over_L_from_fp": 0.97}) == "auto"
    assert feat.propeller_placement({"x_over_L_from_fp": 0.97, "z_over_T": -0.6, "diameter_over_T": 0.5}) == "ratios"   # an older project
    assert feat.propeller_placement({"placement": "auto", "x": 1.4, "z": -0.1, "diameter": 0.1}) == "absolute"


# ---------------------------------------------------------------------------------------------- the set-up of other hulls
def test_transom_hull_is_set_up_without_editing(tmp_path):
    c, p = _setup(tmp_path, TRANSOM)
    f, ms, d, pr = p["features"], p["mesh_sizes"], p["domain"], p["propeller"]
    assert f["stern"] == "transom" and pr["placement"] == "auto" and "ahead of the transom" in pr["rule"]
    assert pr["x"] < f["transom"]["x"] - 0.5 * pr["diameter"]
    names = [b["name"] for b in d["bois"]]
    assert names == ["boi_wake", "boi_transom", "boi_propeller"]
    bt = next(b for b in d["bois"] if b["name"] == "boi_transom")
    assert bt["center"][0] - 0.5 * bt["size"][0] < f["transom"]["x"] < bt["center"][0] + 0.5 * bt["size"][0]
    bp = next(b for b in d["bois"] if b["name"] == "boi_propeller")
    assert pr["diameter"] / bp["size_mesh"] >= 15                           # cells over the disk diameter
    assert ms["min_size"] < ms["face_size_ship"] and "transom" in ms["derivation"]["min_size"]
    assert ms["cells_per_wavelength_lowest_speed"] >= 33
    assert p["holtrop_mennen"]["R_TR"] > 0                                  # Holtrop's transom term is switched on
    hull = trimesh.load(str(tmp_path / "run" / "hull_cfd_frame_full.stl"))
    rep = chk.run_setup_checks(c, p, hull=hull)
    assert rep.count("fail") == 0, [(x.name, x.detail) for x in rep.checks if x.status == "fail"]
    assert any(x.name == "Transom stern" for x in rep.checks)
    md = (tmp_path / "run" / "hydrostatics.md").read_text(encoding="utf-8")
    assert "What was found on the hull" in md and "How the set-up was sized" in md and "boi_transom" in md


def test_slow_and_fast_runs_follow_the_waves(tmp_path):
    def _setup_ws(froude, name):
        c = _cfg()
        c["domain"] = az.apply_domain_preset(c["domain"], "workshop")
        c["hull"].update({"file": TRANSOM, "mesh_file": TRANSOM, "units_scale": 1.0})
        c["waterline"].update({"draft": 0.25, "displacement_t": None, "volume_m3": None, "waterline_z": None, "trim_deg": 0.0})
        c["speed"] = {"speed_ms": None, "speed_knots": None, "froude": froude}
        c["stability"] = {"lcg": None, "kg": None, "tcg": 0.0, "tow_height": None}
        return c, hydro.compute_parametric_setup(c, TRANSOM, tmp_path / name, stability_curves=False)

    _c, slow = _setup_ws(0.15, "slow")
    _c, base = _setup_ws(0.267, "base")
    _c, fast = _setup_ws(0.5, "fast")
    L, T = base["hydrostatics"]["LWL"], base["hydrostatics"]["T"]
    # slow: short waves ask for finer wave-zone cells and a finer first cell at the free surface
    assert slow["mesh_sizes"]["boi_size"] < 0.5 * base["mesh_sizes"]["boi_size"]
    assert slow["mesh_sizes"]["prism_first_height"] < 0.5 * base["mesh_sizes"]["prism_first_height"]
    assert slow["mesh_sizes"]["cells_per_wavelength_lowest_speed"] > 2 * (2 * math.pi * 0.15 ** 2 * L / base["mesh_sizes"]["boi_size"])
    # fast: long, high waves ask for a longer and deeper domain, more air and a thicker free-surface band
    df, db = fast["domain"], base["domain"]
    lam = 2 * math.pi * 0.5 ** 2 * L
    beach = (_c.get("solver") or {}).get("numerical_beach") or {}
    behind = max(1.5 * lam, az.behind_for_wave_window(L, lam, beach, 1.6))      # 0.19.0: the wave window before the beach
    assert df["x_out"] == pytest.approx(0.5 * L + behind, rel=1e-3) and df["x_out"] > db["x_out"]
    assert df["z_bottom"] == pytest.approx(-0.5 * lam, rel=1e-3) and df["z_top"] > 1.5 * db["z_top"]
    band = fast["mesh_sizes"]["prism_band_thickness"]
    assert 0.44 * 0.5 ** 2 * L / 2 <= band * 1.001 and band <= 0.8 * df["z_top"] and band <= 0.9 * T + 1e-9
    assert "wavelength" in df["derivation"]["x_out"] and "wavelength" in df["derivation"]["z_bottom"]


def test_sweep_mesh_is_sized_for_the_highest_speed(tmp_path):
    """A sweep runs on one mesh, sized for its highest speed (waves, free-surface band, y+).  The checks state how
    the lowest speed is resolved; 'sweep.waves_sized_for: lowest' asks for the finer mesh that resolves it too."""
    c, p = _setup(tmp_path, TRANSOM, froude=0.25, sweep=[0.15, 0.2, 0.3])
    f, ms = p["features"], p["mesh_sizes"]
    assert f["wavelength_min"] < f["wavelength_max"]
    L = p["hydrostatics"]["LWL"]
    V_top = 0.3 * math.sqrt(9.81 * L)
    assert f["wavelength_min"] == pytest.approx(2 * math.pi * 0.15 ** 2 * L, rel=1e-3)
    assert p["speed"]["sizing_speed"] == pytest.approx(V_top, rel=1e-6) and ms["wave_sizing_speed"] == pytest.approx(V_top, rel=1e-6)
    assert ms["cells_per_wavelength_top_speed"] >= 33 > ms["cells_per_wavelength_lowest_speed"]
    assert ms["prism_band_thickness"] >= 0.44 * 0.3 ** 2 * L / 2 * 0.999    # the band covers the highest speed
    rep = chk.run_setup_checks(c, p)
    by = {x.name: x for x in rep.checks}
    assert by["BOI boi_wake resolves the waves"].status == "ok" and "highest speed" in by["BOI boi_wake resolves the waves"].detail
    low = by["Waves at the lowest sweep speed"]
    assert low.status in ("info", "warn") and "cells per wavelength" in low.detail and rep.worst != "fail"
    # the same sweep with the shortest waves resolved: a finer wave zone
    c2 = copy.deepcopy(c)
    c2["sweep"]["waves_sized_for"] = "lowest"
    p2 = hydro.compute_parametric_setup(c2, TRANSOM, tmp_path / "lowest", stability_curves=False)
    assert p2["mesh_sizes"]["boi_size"] < 0.6 * ms["boi_size"]
    assert p2["mesh_sizes"]["boi_size"] <= f["wavelength_min"] / 26
    assert "Waves at the lowest sweep speed" not in {x.name for x in chk.run_setup_checks(c2, p2).checks}


def test_full_scale_ship_gets_wall_function_layers(tmp_path):
    c, p = _setup(tmp_path, TRANSOM, draft=12.5, scale=50.0)
    ms, pd, f = p["mesh_sizes"], p["prism_design"], p["features"]
    assert f["scale"] == "full" and p["speed"]["Re"] > 1e9
    assert ms["hull_prism_target_yplus"] == pytest.approx(300.0)
    assert ms["hull_prism_layers"] > 20 and 0.3 <= pd["transition_ratio"] <= 1.0
    assert "automatic" in ms["derivation"]["hull_prisms"]
    assert ms["working_unit"] == "m"
    hull = trimesh.load(str(tmp_path / "run" / "hull_cfd_frame_full.stl"))
    rep = chk.run_setup_checks(c, p, hull=hull)
    assert rep.count("fail") == 0
    texts = " ".join(x.detail for x in rep.checks)
    assert "e+03 mm" not in texts and "000 mm" not in texts                # lengths of a ship are in metres


def test_user_values_still_win(tmp_path):
    c = _cfg()
    c["hull"].update({"file": TRANSOM, "mesh_file": TRANSOM})
    c["waterline"].update({"draft": 0.25})
    c["speed"] = {"speed_ms": None, "speed_knots": None, "froude": 0.15}
    c["mesh"]["auto_size"] = False
    c["propeller"].update({"placement": "absolute", "x": 1.7, "z": -0.15, "diameter": 0.1})
    p = hydro.compute_parametric_setup(c, TRANSOM, tmp_path / "u", stability_curves=False)
    k = p["hydrostatics"]["LWL"] / 3.014
    assert p["mesh_sizes"]["boi_size"] == pytest.approx(0.040 * k, rel=1e-5) and p["mesh_sizes"]["auto_size"] is False
    assert (p["propeller"]["x"], p["propeller"]["z"], p["propeller"]["diameter"]) == (1.7, -0.15, 0.1)
    assert [b["name"] for b in p["domain"]["bois"]] == ["boi_wake"]


def test_autosize_rules():
    assert az.boi_size(0.040, 1.452)[0] == 0.040                            # the Wigley: 33.6 cells per wavelength already
    v, why = az.boi_size(0.040, 1.0)
    assert v == pytest.approx(2 * math.pi * 1.0 / 9.81 / 33) and "wavelength" in why
    assert az.boi_size(0.040, 0.3)[0] == pytest.approx(0.016)               # the floor: 0.4 of the L-scaled value
    assert az.face_size(0.010, 0.188, 0.301)[0] == 0.010 and az.face_size(0.010, 0.09, 0.301)[0] == pytest.approx(0.005)
    assert az.yplus_target(50.0, 4.4e6)[0] == 50.0 and az.yplus_target(50.0, 1e9)[0] == pytest.approx(300.0)
    assert az.yplus_target(1.0, 1e9)[0] == 1.0                              # a wall-resolved target is the user's choice
    n, band, why = az.fs_layers(0.001, 25, 1.05, 1.452, 0.188, 0.188)
    assert n == 25 and "configured" in why
    n, band, why = az.fs_layers(0.001, 25, 1.05, 4.0, 0.2, 0.3)
    assert band <= 0.8 * 0.2 and "removed" in why


def test_derived_boxes_are_rebuilt_and_user_boxes_kept(tmp_path):
    from hullres import bois as boi_mod

    c = _cfg()
    dom = c["domain"]
    auto_box = boi_mod.default_box(dom, 3.0, 0.2, -6.0, 4.5, 0.04).to_dict()
    assert auto_box["auto"] is True
    dom["bois"] = [dict(auto_box, size_mesh=0.999)]                          # a stale derived box from another hull
    got = boi_mod.resolve_bois(c, 4.0, 0.25, -8.0, 6.0, 0.053)
    assert len(got) == 1 and got[0].size_mesh == 0.053 and got[0].size[0] == pytest.approx(14.0 + 2 * 0.1 * 4.0)
    dom["bois"] = [dict(auto_box, auto=False, size_mesh=0.02)]               # the user's own box
    got = boi_mod.resolve_bois(c, 4.0, 0.25, -8.0, 6.0, 0.053)
    assert len(got) == 1 and got[0].size_mesh == 0.02


# ---------------------------------------------------------------------------------------------- post-processing
def test_wave_profile_leaves_the_transom_line_out():
    from hullres import post_pyfluent as post

    L, xt = 4.0, 2.0
    x = np.linspace(-2.0, 2.0, 400)
    side = np.column_stack([x, 0.3 * np.ones_like(x), 0.02 * np.cos(3 * x)])
    yt = np.linspace(0.0, 0.225, 40)
    tline = np.column_stack([np.full(40, xt), yt, np.full(40, -0.05)])       # the water line across the transom, 25 mm above its edge
    line = np.vstack([side, tline])
    prof = post.wave_profile_on_hull(line, L, transom_x=xt)
    assert prof[:, 0].max() < xt and prof[-1, 2] == pytest.approx(0.02 * math.cos(3 * prof[-1, 0]), abs=2e-3)
    naive = post.wave_profile_on_hull(line, L)
    assert naive[-1, 2] < prof[-1, 2] - 0.02                                 # the false drop at the stern
    tr = {"present": True, "x": xt, "z_bottom": -0.075, "immersion": 0.075, "Fn_T": 1.9, "regime": "wet (recirculating)"}
    t = post.transom_waterline(line, tr, L)
    assert t["wetted_height"] == pytest.approx(0.025, abs=2e-3) and t["state"] == "partly wet" and "mm above its lower edge" in t["statement"]
    dry = post.transom_waterline(side, tr, L)
    assert dry["state"] == "dry" and "runs dry" in dry["statement"]
    assert post.transom_waterline(line, {"present": False}, L) == {}


def test_period_mean_coefficients():
    from hullres import post_pyfluent as post

    it = np.arange(1, 3001)
    cd = 0.0049 * (1 + 0.004 * np.sin(2 * np.pi * it / 250.0))
    cd[-1] = cd[-1]                                                          # the last iteration sits somewhere on the wave
    hist = {"iteration": it, "cd_drag": cd, "cf_friction": 0.0036 * np.ones_like(cd)}
    fs = {"C_T": 0.0047 * cd[-1] / 0.0049, "C_F": 0.0035, "R_total": 6.7 * cd[-1] / 0.0049}
    pm = post.period_mean_coefficients(hist, fs)
    assert pm["period"] == pytest.approx(250, rel=0.03) and pm["window"] == pytest.approx(500, abs=12)
    assert pm["C_T"] == pytest.approx(0.0047, rel=2e-3) and pm["u_i_pct"] == pytest.approx(0.4, abs=0.03)
    assert pm["C_P"] == pytest.approx(pm["C_T"] - 0.0035) and pm["R_total"] == pytest.approx(6.7, rel=2e-3)
    flat = post.period_mean_coefficients({"cd_drag": np.full(400, 0.0049)}, {"C_T": 0.0047})
    assert flat["period"] is None and flat["C_T"] == pytest.approx(0.0047) and flat["u_i_pct"] == 0.0


def test_wake_is_integrated_over_the_wetted_part_of_the_disk():
    from hullres import wake as wk

    disk = wk.PropellerDisk(x=1.9, y=0.0, z=-0.15, diameter=0.12, hub_diameter=0.02)
    hull = trimesh.creation.box(extents=[1.0, 1.0, 0.2])                     # a block over the upper half of the disk
    hull.apply_translation([1.9, 0.0, -0.05])                                # its bottom at z = -0.15
    yy, zz = np.meshgrid(np.linspace(-0.2, 0.2, 81), np.linspace(-0.3, 0.0, 61))
    keep = zz.ravel() < -0.15                                                # flow samples only below the block
    pts = np.column_stack([np.full(keep.sum(), 1.9), yy.ravel()[keep], zz.ravel()[keep]])
    u = np.full(len(pts), 0.8)
    res = wk.nominal_wake(pts, u, disk, 1.0, half_model=False, hull=hull)
    assert res["blocked_hull_fraction"] == pytest.approx(0.5, abs=0.06)
    assert res["w_nominal"] == pytest.approx(0.2, abs=0.01) and "inside the hull" in res["statement"]
    free = wk.nominal_wake(np.column_stack([np.full(yy.size, 1.9), yy.ravel(), zz.ravel() - 0.2]), np.full(yy.size, 0.8),
                           wk.PropellerDisk(x=1.9, y=0.0, z=-0.35, diameter=0.12, hub_diameter=0.02), 1.0, half_model=False)
    assert free["blocked_fraction"] == pytest.approx(0.0, abs=1e-6) and "whole disk" in free["statement"]


# ---------------------------------------------------------------------------------------------- views on the geometry
def _view_data(half=True):
    """A synthetic export of the transom hull: its starboard faces as the CFD hull, the water line at z = 0."""
    m = trimesh.load(str(ROOT / "examples" / "transom" / ("transom_half.stl" if half else "transom_full.stl")))
    m.apply_transform(np.diag([-1.0, -1.0, 1.0, 1.0]))
    if half:
        m.apply_transform(np.diag([1.0, -1.0, 1.0, 1.0]))                    # the half hull on the +y side
        m.invert()
    full = trimesh.load(TRANSOM)
    full.apply_transform(np.diag([-1.0, -1.0, 1.0, 1.0]))
    f = feat.hull_features(full, V=1.67)
    v, t = np.asarray(m.vertices), np.asarray(m.faces)
    keep = np.abs(v[t][:, :, 1]).max(axis=1) > 1e-9                          # no centre-plane cap: the CFD hull is the wetted wall
    t = t[keep]
    sec = full.section(plane_origin=[0, 0, 0], plane_normal=[0, 0, 1])
    wl = np.vstack([np.asarray(e) for e in sec.discrete])
    if half:
        wl = wl[wl[:, 1] >= -1e-9]
    c = v[t].mean(axis=1)
    A = 0.5 * np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    rho, g, V = 998.2, 9.81, 1.67
    p = rho * g * np.clip(-c[:, 2], 0, None)
    on_tr = (np.abs(A[:, 0]) / np.maximum(np.linalg.norm(A, axis=1), 1e-30) > 0.9) & (c[:, 0] > 1.99)
    p = np.where(on_tr & (c[:, 2] < 0), 0.0, p)                              # a dry transom: no pressure on its face
    return {"hull_vertices": v, "hull_triangles": t, "waterline_vertices": wl, "half": half, "L": 4.0, "T": 0.25, "B": 0.6,
            "x_bow": -2.0, "x_stern": 2.0, "features": f, "V": V, "rho": rho, "g": g, "q": 0.5 * rho * V * V,
            "factor": 2.0 if half else 1.0, "hull_face_centroid": c, "hull_face_area_vec": A, "hull_face_pressure": p,
            "results": {}, "params": {}, "meta": {}, "sac": None}


@pytest.mark.parametrize("half", [True, False])
def test_waterline_outline_keeps_the_transom_breadth(half):
    d = _view_data(half)
    dw = cfd_views.dynamic_waterline(d)
    assert dw is not None
    aft = dw[np.argmax(dw[:, 0])]
    assert aft[1] == pytest.approx(0.225, abs=0.01) and aft[2] == pytest.approx(-0.225, abs=0.01)   # the full transom, not a chamfer
    poly = cfd_views.waterline_polygon(d)
    assert poly[:, 0].max() == pytest.approx(2.0, abs=0.03) and np.abs(poly[:, 1]).max() == pytest.approx(0.3, abs=0.01)


def test_section_in_the_transom_plane_and_cut_offsets():
    d = _view_data(True)
    sec = cfd_views.section_points(d, 0, 2.0)                                # the wake plane in the transom plane
    assert len(sec) > 10 and np.abs(sec[:, 1]).max() == pytest.approx(0.225, abs=0.01)
    assert cfd_views.cut_offsets(d) == (0.12, 0.22, 0.38)                    # B/2L = 0.075: y/L = 0.1 would graze the hull
    slim = dict(d, B=0.3, L=3.0)
    assert cfd_views.cut_offsets(slim) == cfd_views.CUTS                     # a slender hull keeps the tank-standard cuts
    assert cfd_views.length_text(d, 0.0123) == "12.3 mm" and cfd_views.length_text(dict(d, L=200.0), 0.75) == "0.75 m"


def test_resistance_distribution_separates_the_transom():
    d = _view_data(True)
    r = cfd_views.compute_resistance(d)
    t = r["transom"]
    # a dry transom lacks the still-water push on its face: rho g x (first moment of the immersed transom area)
    tr = d["features"]["transom"]
    assert t["F_p"] > 0 and t["faces"] > 0
    assert r["R_p"] == pytest.approx(r["R_p_hull"] + t["F_p"])
    assert abs(r["dp"][-1]) * r["dx"] < 0.2 * t["F_p"]                       # no spike left in the last bin
    assert t["F_p"] == pytest.approx(d["rho"] * d["g"] * tr["area_immersed"] * 0.4 * tr["immersion"], rel=0.35)
    assert "transom adds" in cfd_views._transom_sentence(r)
    w = dict(d, features={"transom": {"present": False}})
    assert "transom" not in cfd_views.compute_resistance(w)


# ---------------------------------------------------------------------------------------------- the solve
def test_divergence_is_detected_and_named():
    from hullres.convergence import ConvergenceMonitor, ConvergenceSettings

    m = ConvergenceMonitor(ConvergenceSettings())
    for it in range(1, 301):
        m.feed({"iteration": it, "residuals": {"continuity": 1e-2 * 0.99 ** it, "k": 1e-4}, "monitors": {"cd_drag": 0.005}})
    assert m.diverged() is None
    for it in range(301, 306):                                               # a jump after a mesh adaption decays: not a divergence
        m.feed({"iteration": it, "residuals": {"continuity": 0.5, "k": 1e-4}, "monitors": {"cd_drag": 0.005}})
    assert m.diverged() is None
    for it in range(306, 340):
        m.feed({"iteration": it, "residuals": {"continuity": 0.5 * 1.3 ** (it - 305), "k": 1e-4}, "monitors": {"cd_drag": 0.005}})
    said = m.diverged()
    assert said and "continuity residual rose" in said and "iteration 339" in said
    m2 = ConvergenceMonitor(ConvergenceSettings())
    for it in range(1, 20):
        m2.feed({"iteration": it, "residuals": {"continuity": 1e-2}, "monitors": {"cd_drag": 0.005 if it < 19 else float("nan")}})
    assert "not a number" in m2.diverged()


def test_run_case_stops_a_diverging_solve(tmp_path):
    from hullres import solver_pyfluent as sol
    from test_progress_convergence import HEADER, REPORT_NAMES, _solver_for_run_case

    def line(it):
        r = 1e-3 if it <= 60 else 1e-3 * 2.0 ** (it - 60)
        return (HEADER + "\n" if it == 1 else "") + (f"  {it:4d}  {r:.4e}  1.0000e-06  1.0000e-06  1.0000e-06  1.0000e-05  1.0000e-05  1.0000e-05  "
                                                    f"4.0000e-01  1.8000e+02  2.8000e+01  3.5000e-03 -3.0000e-05  5.0000e-01  3.4000e+00  4.9000e-03  0:10:00 {500 - it}")

    solver, calls = _solver_for_run_case(line)
    manifest = {"_solver": solver, "iterations": 400, "report_names": REPORT_NAMES, "log": [], "zones": {"ship": ["ship"]}, "adaption": {}}
    with pytest.raises(RuntimeError) as e:
        sol.run_case({"project_name": "t", "solver": {"stop_check_every": 20}}, manifest, tmp_path / "div")
    assert "diverged" in str(e.value) and "time_scale_factor" in str(e.value)
    assert sum(calls) < 200                                               # stopped early
    assert not any(c.kwargs.get("file_type") == "case-data" for c in solver.settings.file.write.call_args_list)   # no result written
    import json

    man = json.loads((tmp_path / "div" / "solver_manifest.json").read_text(encoding="utf-8"))
    assert man["stopped"] == "diverged" and "continuity" in man["diverged"]


def test_half_hull_step_mirrors_into_a_closed_hull():
    """A sewn half solid from CAD: its centre-plane edge follows the fitted side surface, a few micrometres off
    y = 0, and slivers along the keel line collapse onto the plane.  It still mirrors into a closed hull whose
    volume is twice the half's, and the exact path (an STL, the Wigley STEP) is left alone."""
    pytest.importorskip("cadquery")
    from hullres_gui.cad import load_hull

    cfg = _cfg()
    half = load_hull(ROOT / "examples" / "transom" / "transom_half.step", cfg["hull"]).mesh
    assert half.is_watertight
    full, info = hydro.make_full_hull(half.copy())
    assert full.is_watertight and full.is_winding_consistent
    assert full.volume == pytest.approx(2.0 * half.volume, rel=1e-5)
    assert 0.0 < info["centre_plane_snap"] <= 1e-4 * 4.0 + 1e-12
    assert full.bounds[0, 1] == pytest.approx(-full.bounds[1, 1], abs=1e-9)          # symmetric about y = 0
    whole = load_hull(ROOT / "examples" / "transom" / "transom_full.step", cfg["hull"]).mesh
    assert full.volume == pytest.approx(whole.volume, rel=1e-3)                       # the same hull as the full solid
    for rel in (("wigley", "wigley_half.step"), ("wigley", "wigley_half.stl"), ("transom", "transom_half.stl")):
        f2, i2 = hydro.make_full_hull(load_hull(ROOT / "examples" / rel[0] / rel[1], cfg["hull"]).mesh)
        assert f2.is_watertight and "centre_plane_snap" not in i2, rel


def test_half_hull_step_loads_in_the_project():
    pytest.importorskip("cadquery")
    qtw = pytest.importorskip("qtpy.QtWidgets")
    _ = qtw.QApplication.instance() or qtw.QApplication([])
    from hullres_gui.state import Project

    prj = Project(_cfg(), ROOT, ROOT / "config.yaml")
    msgs = []
    prj.message.connect(msgs.append)
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.step"))
    assert not any("could not be formed" in m for m in msgs)
    assert prj.hyd is not None and prj.hyd.VOLM > 0.2
    assert prj.features()["stern"] == "transom"
