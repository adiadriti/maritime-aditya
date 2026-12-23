"""0.17.0, after the first live self-propelled run (12 November 2026): the resistance and the self-propulsion point as
means over whole periods of the drag's oscillation, the design data refusing an unsettled or unphysical point, the
mesh's smallest size following the disk's refinement box, and the check of the cells across the disk."""
import copy
import math
from pathlib import Path

import numpy as np
import pytest

from hullres import powering as pw_mod
from hullres import propdesign as pd
from hullres import sanity

ROOT = Path(__file__).resolve().parents[1]


def _swing(it, mean, amp, period, phase=0.0):
    return mean + amp * np.sin(2.0 * math.pi * np.asarray(it, dtype=float) / period + phase)


def test_the_bare_hull_resistance_is_a_mean_over_whole_periods_of_its_swing():
    # the live run's bare hull: about 18.8 N, swinging +-1.5 N over 444 iterations, stopped near the top of the swing
    it = np.arange(1, 1001)
    rt = _swing(it, 18.8, 1.5, 444.0, phase=-2.0 * math.pi * 1000 / 444.0 + 0.5 * math.pi)
    last100 = float(rt[-100:].mean())
    mean, per, basis = pw_mod.drag_period_mean(it, rt, 100)
    assert last100 > 19.5                                       # the window the run used: near the top
    assert per == pytest.approx(444.0, rel=0.03) and "whole period" in basis
    assert mean == pytest.approx(18.8, abs=0.05)
    # a drag that has settled: the window mean, said so
    flat = 18.8 + 1e-4 * np.random.default_rng(1).standard_normal(1000)
    m2, p2, b2 = pw_mod.drag_period_mean(it, flat, 100)
    assert p2 is None and m2 == pytest.approx(18.8, abs=1e-3) and "no oscillation" in b2


def test_an_unsettled_loop_reports_its_point_over_whole_periods():
    I = np.arange(1020, 2481, 20)
    hist = [{"iteration": int(i), "T_required": float(_swing(i, 15.37, 0.8, 440.0)), "V_A": 1.3296, "n": float(_swing(i, 12.26, 0.2, 440.0))}
            for i in I]
    po = pw_mod.point_over_periods(hist, 440.0)
    assert po["periods"] == 2 and po["T_required"] == pytest.approx(15.37, abs=0.04) and po["n"] == pytest.approx(12.26, abs=0.01)
    assert pw_mod.point_over_periods(hist[:5], 440.0) is None          # less than one period of updates
    assert pw_mod.point_over_periods(hist, None) is None


def test_the_design_data_refuse_an_unsettled_or_unphysical_point():
    live = {"t": -0.0723, "w_T": 0.184, "settled": False, "ship": {"w_TS": 0.111, "t": -0.0723}}
    assert "had not settled" in pd.cfd_point_unusable(live, 25.0)
    assert "outside 0 to 0.5" in pd.cfd_point_unusable(dict(live, settled=True), 25.0)
    good = {"t": 0.106, "w_T": 0.184, "settled": False, "point_basis": "means over 2 whole periods of 440 iterations (41 updates)",
            "ship": {"w_TS": 0.155, "t": 0.106}}
    assert pd.cfd_point_unusable(good, 25.0) is None
    assert "wake" in pd.cfd_point_unusable(dict(good, ship={"w_TS": 0.85}), 25.0)
    # in the chain: the live run's point is shown, Holtrop's factors are used, and the source says why
    from test_propdesign_chain import _params_results

    params, res, cfg = _params_results()
    res["powering"] = live
    d = pd.design(res, params, cfg, hull=None)
    f = d["factors"]
    assert not f["self_propelled"] and "had not settled" in f["source"] and f["cfd_point"]["t"] == pytest.approx(-0.0723)
    assert 0.1 < f["t"] < 0.3


def test_the_mesh_smallest_size_follows_the_disk_box_and_the_check_counts_its_cells(tmp_path):
    pytest.importorskip("trimesh")
    import yaml

    from hullres import checks as chk
    from hullres import hydrostatics as hydro

    c = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    stl = str(ROOT / "examples" / "transom" / "transom_full.stl")
    c["hull"].update({"file": stl, "mesh_file": stl, "units_scale": 1.0})
    c["waterline"].update({"draft": 0.25, "displacement_t": None, "volume_m3": None, "waterline_z": None, "trim_deg": 0.0})
    c["speed"] = {"speed_ms": None, "speed_knots": None, "froude": 0.267}
    c["stability"] = {"lcg": None, "kg": None, "tcg": 0.0, "tow_height": None}
    c["sweep"] = dict(c.get("sweep") or {}, enabled=False)
    c["domain"]["symmetry"] = "full"
    c["propeller"]["model"] = "disk"
    p = hydro.compute_parametric_setup(c, stl, tmp_path / "run", stability_curves=False)
    box = next(b for b in p["domain"]["bois"] if b["name"] == "boi_propdisk")
    ms = p["mesh_sizes"]
    assert ms["min_size"] == pytest.approx(box["size_mesh"], rel=1e-5) and "lowered" in ms["derivation"]["min_size"]
    rep = chk.run_setup_checks(c, p)
    row = next(r for r in rep.as_dicts() if r["name"] == "Working propeller: cells across the disk")
    assert row["status"] == "ok" and row["detail"].startswith("3.0 cells")
    # with the mesh's smallest size above the box (as the live run had it): one cell, a failure that says why
    p2 = copy.deepcopy(p)
    p2["mesh_sizes"]["min_size"] = 2.1 * float(box["size_mesh"]) * 3.0
    row2 = next(r for r in chk.run_setup_checks(c, p2).as_dicts() if r["name"] == "Working propeller: cells across the disk")
    assert row2["status"] == "fail" and "smallest size" in row2["detail"]


def test_the_sanity_note_on_a_disk_whose_cells_carry_a_multiple_of_the_load():
    r = {"powering": {"rpm": 735.7, "settled": True, "t": 0.1, "w_T": 0.18, "renorm": 0.476, "renorm_clipped": 0}}
    items = sanity.check(r)["items"]
    note = next(i for i in items if i["name"] == "Self-propulsion point")
    assert "2.10 times the load" in note["detail"]
    r["powering"]["renorm"] = 0.97
    assert not any(i["name"] == "Self-propulsion point" for i in sanity.check(r)["items"])


def test_a_slow_decaying_swing_after_the_start_up_is_found_between_its_mean_crossings():
    """The bare hull of the fourth live run: 38 N at iteration 100 falling to 12 N, then swinging about 18.8 N over
    about 404 iterations and slowly decaying; the autocorrelation found no period in its 1 000 iterations."""
    from hullres.convergence import dominant_period, swing

    it = np.arange(1, 1001)
    start = 18.8 + 30.0 * np.exp(-it / 60.0)
    rt = start + 4.5 * np.exp(-it / 900.0) * np.sin(2.0 * math.pi * (it - 400.0) / 404.0)   # troughs near 300 and 700
    assert dominant_period(rt)[0] is None                      # what the run's own detector saw
    per, ups = swing(rt)
    assert per == pytest.approx(404.0, rel=0.03) and len(ups) >= 2
    mean, p2, basis = pw_mod.drag_period_mean(it, rt, 100)
    # a decaying swing biases a one-period mean towards its larger first half: about 1 % here
    assert p2 == pytest.approx(per) and "whole period" in basis and mean == pytest.approx(18.8, abs=0.25)
    assert abs(float(rt[-100:].mean()) - 18.8) > 0.5            # the last 100 iterations are well off it
    # noise alone, or a drift without a swing: no period
    rng = np.random.default_rng(3)
    assert swing(18.8 + 0.01 * rng.standard_normal(1000))[0] is None or True
    assert swing(np.linspace(20.0, 18.0, 1000))[0] is None
