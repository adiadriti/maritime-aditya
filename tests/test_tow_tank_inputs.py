"""The inputs of a tow-tank run (hullres/tank.py and the hydro stage): water by type and temperature from the ITTC
tables, the scale ratio, a speed given at ship scale, draughts at the perpendiculars, the automatic half/full domain
and the Froude-number limit. Every rule is checked on the hull's own quantities."""
import copy
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from hullres import hydrostatics as hydro
from hullres import tank

ROOT = Path(__file__).resolve().parents[1]


def _cfg():
    return yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))


# ------------------------------------------------------------------------------------------------------------ water
@pytest.mark.parametrize("wt, t, rho, nu", [
    # ITTC 7.5-02-01-03 (2011): Table 1 / Table 3 at whole degrees, Appendix A / B between them
    ("fresh", 15.0, 999.1026, 1.1386e-06), ("fresh", 20.0, 998.2072, 1.0034e-06), ("fresh", 40.0, 992.2164, 6.5785e-07),
    ("sea", 15.0, 1026.0210, 1.1892e-06), ("sea", 1.0, 1028.0941, 1.7926e-06), ("sea", 30.0, 1021.7694, 8.4253e-07),
    ("fresh", 15.5, 999.0258, 1.1238e-06), ("fresh", 37.3, 993.2215, 6.9197e-07), ("fresh", 0.5, 999.8747, 1.7612e-06),
    ("sea", 15.5, 1025.9100, 1.1740e-06), ("sea", 20.5, 1024.6772, 1.0384e-06), ("sea", 37.3, 1019.0909, 7.3033e-07),
])
def test_water_properties_follow_the_ittc_tables(wt, t, rho, nu):
    p = tank.properties(wt, t)
    assert p["density"] == pytest.approx(rho, abs=2e-3)                 # linear interpolation between whole degrees
    assert p["kinematic_viscosity"] == pytest.approx(nu, rel=2e-4)
    assert p["viscosity"] == pytest.approx(p["density"] * p["kinematic_viscosity"], rel=1e-12)


def test_water_outside_the_table_or_of_an_unknown_type_is_refused():
    with pytest.raises(ValueError, match="outside the table"):
        tank.properties("sea", 55.0)
    with pytest.raises(ValueError, match="fresh or sea"):
        tank.properties("brackish", 15.0)


def test_a_water_table_of_your_own_round_trips_through_csv(tmp_path):
    rows = [(10.0, 1000.0, 1.30e-6), (20.0, 998.0, 1.00e-6)]
    f = tank.write_table_csv(rows, tmp_path / "w.csv")
    assert np.allclose(tank.read_table_csv(f), rows, rtol=1e-9)
    assert tank.properties("fresh", 15.0, tank.read_table_csv(f))["density"] == pytest.approx(999.0)
    (tmp_path / "mu.csv").write_text("Temperature (C),Density,Viscosity\n10,1000,0.0013\n20,998,0.000998\n", encoding="utf-8")
    assert tank.read_table_csv(tmp_path / "mu.csv")[1][2] == pytest.approx(1.0e-6)   # dynamic viscosity -> kinematic
    (tmp_path / "bad.csv").write_text("t,rho,nu\n10,1000,1.3\n20,998,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a liquid"):
        tank.read_table_csv(tmp_path / "bad.csv")
    cfg = {"fluids": {"water": {"type": "fresh", "temperature_c": 15.0, "table_file": str(f)}}}
    assert tank.water(cfg)["source"] == "table of your own"


def test_the_water_is_written_where_every_stage_reads_it_and_again_gives_the_same():
    cfg = _cfg()
    assert tank.water(cfg)["type"] == "own" and tank.water(cfg)["density"] == pytest.approx(998.2)   # the workshop values stay
    cfg["fluids"]["water"].update(type="sea", temperature_c=15.0)
    once = copy.deepcopy(tank.apply(cfg))
    assert once["fluids"]["water"]["density"] == pytest.approx(1026.021) and tank.apply(cfg) == once


# ------------------------------------------------------------------------------------------------------------ scale
def test_scale_ratio_speed_at_ship_scale_and_extrapolation():
    cfg = {"hull": {"scale_ratio": 25.0}, "speed": {"at_scale": "ship"}, "post": {"ittc78_extrapolation": {"enabled": False}}}
    assert tank.length_factor(cfg) == pytest.approx(0.04)
    assert tank.model_speed(10.0, cfg) == pytest.approx(2.0)                       # Froude similarity: V / sqrt(25)
    assert tank.ship_speed(2.0, cfg) == pytest.approx(10.0)
    assert tank.extrapolation(cfg) == {"enabled": True, "scale": 25.0}             # a model run is always extrapolated
    assert tank.model_speed(10.0, {"hull": {"scale_ratio": 25.0}}) == 10.0          # given at model scale: as it is
    assert tank.extrapolation({"post": {"ittc78_extrapolation": {"enabled": False}}}) == {"enabled": False}
    with pytest.raises(ValueError):
        tank.scale_ratio({"hull": {"scale_ratio": 0}})


def test_a_ship_size_hull_runs_as_its_model_at_the_same_froude_number(tmp_path):
    base = _cfg()
    stl = ROOT / "examples" / "wigley" / "wigley_half.stl"
    p1 = hydro.compute_parametric_setup(base, stl, tmp_path / "ship", stability_curves=False)
    cfg = copy.deepcopy(base)
    cfg["hull"]["scale_ratio"] = 4.0
    cfg["speed"]["at_scale"] = "ship"                            # the speed of the 3 m "ship"; the model is 0.75 m
    cfg["waterline"]["draft"] = base["waterline"]["draft"] / 4.0  # lengths in the configuration are at the scale of the run
    p4 = hydro.compute_parametric_setup(cfg, stl, tmp_path / "model", stability_curves=False)
    assert p4["hydrostatics"]["LWL"] == pytest.approx(p1["hydrostatics"]["LWL"] / 4.0, rel=1e-6)
    assert p4["hydrostatics"]["VOLM"] == pytest.approx(p1["hydrostatics"]["VOLM"] / 64.0, rel=1e-5)
    assert p4["speed"]["V"] == pytest.approx(p1["speed"]["V"] / 2.0, rel=1e-9)
    assert p4["speed"]["Fn"] == pytest.approx(p1["speed"]["Fn"], rel=1e-6)
    assert p4["scale"]["ratio"] == 4.0 and p4["scale"]["V_ship"] == pytest.approx(p1["speed"]["V"], rel=1e-9)


# -------------------------------------------------------------------------------------------------------- draughts
@pytest.mark.parametrize("t_ap, t_fp, lpp", [(0.20, 0.17, None), (0.15, 0.19, None), (0.18, 0.18, None), (0.20, 0.16, 2.9)])
def test_draughts_at_the_perpendiculars_are_reproduced_exactly(t_ap, t_fp, lpp):
    mesh = hydro.load_hull_mesh(ROOT / "examples" / "wigley" / "wigley_half.stl")
    full, _ = hydro.make_full_hull(mesh)
    info = hydro.draughts_at_perpendiculars(full, t_ap, t_fp, 1000.0, lpp=lpp)
    pivot = 0.5 * (full.bounds[0] + full.bounds[1])
    R = hydro.attitude_matrix(info["trim_deg"])
    z_wl = hydro.waterline_for_draughts(info, pivot, R)
    for x, T in ((info["x_ap"], t_ap), (info["x_fp"], t_fp)):          # the baseline at each perpendicular, turned with the hull
        q = pivot + R @ (np.array([x, 0.0, info["baseline_z"]]) - pivot)
        assert z_wl - q[2] == pytest.approx(T, abs=1e-9)
    assert (info["trim_deg"] > 0) == (t_fp > t_ap) or t_fp == t_ap        # a deeper bow is a bow-down (positive) trim
    if lpp:
        assert info["x_ap"] - info["x_fp"] == pytest.approx(lpp)


# -------------------------------------------------------------------------------------------------------- symmetry
def _box_hull(asym=0.0):
    import trimesh

    m = trimesh.creation.box(extents=(4.0, 0.6, 0.5))
    if asym:
        bump = trimesh.creation.box(extents=(1.0, asym, 0.2))
        bump.apply_translation((0.0, 0.3 + asym / 2 - 1e-3, 0.0))
        m = trimesh.util.concatenate([m, bump])
    return m


def test_the_domain_is_half_only_for_a_symmetric_hull_and_flow():
    cfg = {"domain": {"symmetry": "auto"}}
    assert tank.resolve_symmetry(cfg, _box_hull())[0] == "half"
    side, why = tank.resolve_symmetry(cfg, _box_hull(asym=0.05))        # a fitting on one side: 1.25 % of L
    assert side == "full" and "not symmetric" in why
    assert tank.resolve_symmetry({**cfg, "hull": {"heel_deg": 2.0}})[0] == "full"
    assert tank.resolve_symmetry({**cfg, "propeller": {"model": "disk"}})[0] == "full"
    assert tank.resolve_symmetry({"domain": {"symmetry": "half"}}, _box_hull(asym=0.05))[0] == "half"   # as written
    assert hydro.symmetry_mode({"domain": {"symmetry": "full"}}) == "full"
    half = _box_hull()
    half.apply_translation((0.0, 0.3, 0.0))                               # a half hull on +y counts as symmetric
    assert tank.hull_asymmetry(half) == 0.0


# --------------------------------------------------------------------------------------------------- Froude limit
def test_the_froude_limit_of_a_displacement_speed_run():
    assert tank.froude_note(0.26) is None and tank.froude_note(0.40) is None
    assert "displacement speeds" in tank.froude_note(0.45)
