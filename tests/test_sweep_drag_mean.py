"""What the warm-started sweep of 17 November showed: about 8 passes of the water past the hull per speed left 1.3 and
1.452 m/s on a rising drag, with only a note in the checks; and the sweep's table took each speed's last iteration
while the ship's extrapolation took the mean over whole swings of the drag."""
import copy

import pytest

from hullres import budget
from hullres import checks as chk
from hullres import powering as pw
from hullres import sweep as sw
from test_disk_modes import _stage_params
from test_powering import _cfg


def _res(period):
    """The first speed of the warm sweep as the post stage left it (the last iteration in full_ship, the mean over its
    one whole swing beside it)."""
    fs = {"fn": 0.1756, "re": 4.94e6, "C_T": 0.00541, "C_F": 0.00362, "C_P": 0.00179, "C_R": 0.00179, "C_F_ittc57": 0.0036,
          "C_W_estimate": 0.0012, "R_total": 11.15, "P_E": 12.26}
    pm = {"period": period, "C_T": 0.00581, "C_F": 0.003657, "C_P": 0.00581 - 0.003657, "R_total": 11.96,
          "basis": "1 whole period of 361 iterations, between the drag's mean crossings" if period else "no oscillation found: the last iterations"}
    return {"full_ship": fs, "coefficients_period_mean": pm, "holtrop_mennen": {"C_T": 0.00571, "R_T": 11.75, "P_E": 12.93}, "fluent": {}}


def test_one_rule_for_the_passes_a_whole_swing_needs():
    assert pw.BARE_PASSES_MIN == budget.SWING_PASSES_MIN == 15.0


def test_a_sweep_row_takes_the_mean_over_a_whole_swing_where_one_was_found(tmp_path):
    r = sw.row_from_results(1, 1.1, _res(361.0), tmp_path, 792)
    assert r["R_T_N"] == pytest.approx(11.96) and r["R_T_last_N"] == pytest.approx(11.15)
    assert r["C_T"] == pytest.approx(0.00581) and r["C_F"] == pytest.approx(0.003657)
    assert r["C_P"] == pytest.approx(r["C_T"] - r["C_F"]) and r["C_R"] == pytest.approx(r["C_T"] - r["C_F"])
    assert r["C_W_estimate"] == pytest.approx(0.0012 + 0.00581 - 0.00541)            # the friction line does not move
    assert r["P_E_W"] == pytest.approx(12.26 * 0.00581 / 0.00541)
    assert r["drag_basis"].startswith("the mean over 1 whole period of 361 iterations")
    q = sw.row_from_results(2, 1.3, _res(None), tmp_path, 671)                      # no whole swing: the last iteration, said so
    assert q["R_T_N"] == pytest.approx(11.15) and q["C_T"] == pytest.approx(0.00541) and q["drag_basis"].startswith("the last iteration")
    notes = sw.drag_notes([q, r])
    assert notes[0].startswith("1.1 m/s: the mean over") and notes[0].endswith("(the last iteration 11.15 N)")
    assert notes[1].startswith("1.3 m/s: the last iteration") and "N)" not in notes[1]
    assert sw.drag_notes([{k: v for k, v in r.items() if k != "drag_basis"}]) == []  # a row from an older sweep: no note


def test_the_sweep_report_says_how_each_speed_was_taken(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["sweep"].update(enabled=True, speeds=[1.1, 1.3], include_design_speed=False)
    state, params = _stage_params(tmp_path, cfg)
    rows = [sw.row_from_results(1, 1.1, _res(361.0), tmp_path / "a", 792), sw.row_from_results(2, 1.3, _res(None), tmp_path / "b", 671)]
    sw.aggregate(rows, tmp_path / "sweep", cfg, params)
    md = (tmp_path / "sweep" / "sweep_report.md").read_text(encoding="utf-8")
    assert "R_T and the coefficients at each speed:" in md and "- 1.1 m/s: the mean over 1 whole period of 361" in md
    assert "| 11.96 |" in md and "- 1.3 m/s: the last iteration (no whole swing of the drag found)" in md
    head = (tmp_path / "sweep" / "sweep_results.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"R_T_last_N", "drag_basis"} <= set(head)


def test_the_checks_warn_when_a_resistance_sweep_gives_a_speed_too_few_passes(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["propeller"].update(enabled=False, model="none")
    cfg["sweep"].update(enabled=True, speeds=[1.0, 1.2], include_design_speed=False)
    state, params = _stage_params(tmp_path, cfg)
    speeds = [float(v) for v in params["sweep"]["speeds"]]

    def passes(c, base):
        return min(budget.hull_flow_throughs(params, c, b, v) for v, b in zip(speeds, budget.sweep_iterations(params, c, speeds, base)))

    for n, status in ((150, "warn"), (20000, "ok")):
        c = copy.deepcopy(cfg)
        c["sweep"]["iterations_per_speed"] = n
        item = {x.name: x for x in chk.run_setup_checks(c, params).checks}["Sweep iteration budget"]
        assert item.status == status, (n, item.detail)
        if status == "warn":
            assert "sweep.iterations_per_speed about" in (item.fix or "") and "passes" in item.detail
            k = int(item.fix.split("about ")[1].split()[0])
            assert passes(c, k) >= budget.SWING_PASSES_MIN - 1e-6 > passes(c, k - 50)  # enough, and not 50 more than needed
    # a self-propelled sweep: its bare hull is judged by "Bare-hull iterations", the budget itself stays a note
    c = copy.deepcopy(cfg)
    c["propeller"].update(enabled=True, model="disk")
    c["sweep"]["iterations_per_speed"] = 150
    item = {x.name: x for x in chk.run_setup_checks(c, params).checks}["Sweep iteration budget"]
    assert item.status == "info"
