"""What the first live self-propelled sweep (16-17 November) showed: the bare hull kept its own 600 iterations at every
speed while the sweep's budget went to the disk; R_T0 at 1.452 m/s was the mean of the last 100 iterations of a drag
still swinging (35.7 N against about 22 N); the sweep's table and reports showed none of the self-propulsion results
or the values to check."""
import copy
import json
from pathlib import Path

import pytest

from hullres import budget
from hullres import powering as pw
from hullres import sanity
from hullres import solver_pyfluent as sol
from hullres import sweep as sw
from test_disk_modes import _stage_params
from test_powering import _cfg, _solver


def _fake_session(monkeypatch, seen):
    session = _solver()
    monkeypatch.setattr(sol, "setup_case", lambda c, p, mesh, out, solver=None: {"_solver": session, "report_file": str(Path(out) / "c.out"),
                                                                                  "iterations": 300, "zones": {"fluid": ["fluid"]}})
    monkeypatch.setattr(sol, "retarget_speed", lambda c, p, m, out, warm=False: None)

    def fake_run(c, p, m, solver_dir, post_dir, n, should_stop=None, seed=None, bare_iterations=None, **k):
        Path(post_dir).mkdir(parents=True, exist_ok=True)
        Vs = p["speed"]["V"]
        seen.append((Vs, n, bare_iterations))
        res = {"full_ship": {"R_total": 10.0 * Vs, "C_T": 0.005, "C_F": 0.0035, "C_P": 0.0015, "C_R": 0.0015, "C_F_ittc57": 0.0034,
                             "P_E": 10.0 * Vs * Vs, "C_W_estimate": 0.0012, "fn": p["speed"].get("Fn", 0.3), "re": 4e6},
               "holtrop_mennen": {"C_T": 0.0049, "R_T": 9.8 * Vs, "P_E": 9.8 * Vs * Vs}, "speed": dict(p["speed"])}
        (Path(post_dir) / "resistance_results.json").write_text(json.dumps(res), encoding="utf-8")
        return {"manifest": dict(m, iterations_total=1000, iterations_run=n), "bare_manifest": dict(m, iterations_run=bare_iterations),
                "results": res, "powering": {"rpm": 600.0 * Vs, "P_D": 5.0, "t": 0.18, "w_T": 0.25, "T": 12.0, "settled": True,
                                             "R_T0": 10.0 * Vs, "R_T0_basis": "the mean over 1 whole period of 300 iterations", "drag_period": 300.0}}
    monkeypatch.setattr(pw, "run", fake_run)


def test_the_bare_hull_of_a_self_propelled_sweep_gets_at_least_the_sweeps_budget(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cfg["sweep"].update(enabled=True, speeds=[1.0, 1.2], include_design_speed=False)
    cfg["powering"]["bare_iterations"] = 250                          # fewer than the sweep gives a speed
    cfg["powering"]["self_propelled_iterations"] = None
    state, params = _stage_params(tmp_path, cfg)
    seen = []
    _fake_session(monkeypatch, seen)
    summ = sw.run_sweep(cfg, params, "mesh.msh.h5", Path(cfg["work_dir"]), iterations=300)
    speeds = [r["V_ms"] for r in summ["rows"]]
    per = budget.sweep_iterations(params, cfg, speeds, 300)
    assert [s[1] for s in seen] == per                                 # the disk: the sweep's budget of each speed
    assert [s[2] for s in seen] == per                                 # the bare hull: no fewer than that (250 asked)
    assert [r["bare_iterations"] for r in summ["rows"]] == per
    # its own setting, when larger, scaled with the speed as the sweep's budget is
    cfg2 = copy.deepcopy(cfg)
    cfg2["powering"].update(bare_iterations=1000, self_propelled_iterations=700)
    ph = pw.sweep_phase_iterations(params, cfg2, speeds, per)
    assert ph["bare"] == [max(a, b) for a, b in zip(budget.sweep_iterations(params, cfg2, speeds, 1000), per)]
    assert min(ph["bare"]) >= 1000 and min(ph["propeller"]) >= 700


def test_r_t0_from_no_whole_swing_of_a_drag_that_has_not_settled_is_a_value_to_check():
    res = {"full_ship": {"C_T": 0.009, "C_F": 0.003, "C_F_ittc57": 0.0032, "R_total": 33.2, "fn": 0.23},
           "convergence": {"engineering": {"converged": False, "window_used": 200, "band_pct": 25.9, "drift_pct": 15.6, "trend_pct": 1.0,
                                           "tolerance_pct": 0.5}},
           "powering": {"rpm": 1331.0, "settled": False, "t": -0.372, "w_T": 0.073, "R_T0": 35.7, "drag_period": None,
                        "R_T0_basis": "the mean of the last 100 iterations (no oscillation found)"}}
    sp = [i for i in sanity.check(res)["items"] if i["name"] == "Self-propulsion point"][0]["detail"]
    assert "no whole swing" in sp and "powering.bare_iterations" in sp
    ok = copy.deepcopy(res)
    ok["powering"].update(drag_period=321.0, R_T0_basis="the mean over 1 whole period of 321 iterations")
    assert "no whole swing" not in [i for i in sanity.check(ok)["items"] if i["name"] == "Self-propulsion point"][0]["detail"]


def test_the_sweep_table_shows_the_self_propulsion_point_and_the_values_to_check(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["sweep"].update(enabled=True, speeds=[1.0, 1.2], include_design_speed=False)
    state, params = _stage_params(tmp_path, cfg)

    def res(V, settled, period):
        return {"full_ship": {"fn": 0.2 * V, "re": 4e6, "C_T": 0.005, "C_F": 0.0035, "C_P": 0.0015, "C_R": 0.0015, "C_F_ittc57": 0.0034,
                              "C_W_estimate": 0.001, "R_total": 10.0 * V * V, "P_E": 10.0 * V ** 3},
                "holtrop_mennen": {"C_T": 0.0051, "R_T": 10.2 * V * V, "P_E": 10.2 * V ** 3}, "fluent": {},
                "convergence": {"engineering": {"converged": settled, "window_used": 200, "band_pct": 20.0, "drift_pct": 10.0,
                                                "trend_pct": 1.0, "tolerance_pct": 0.5}},
                "powering": {"rpm": 900.0 * V, "T": 10.0 * V, "t": 0.15, "w_T": 0.2, "eta_D": 0.6, "P_D": 20.0 * V, "settled": settled,
                             "R_T0": 10.0 * V * V, "drag_period": period, "n_propellers": 1, "ship": {"P_DS": 2.0e6 * V},
                             "R_T0_basis": "the mean over 1 whole period of 321 iterations" if period else
                             "the mean of the last 100 iterations (no oscillation found)"}}

    rows = [sw.row_from_results(1, 1.0, res(1.0, True, 321.0), tmp_path / "a", 900),
            sw.row_from_results(2, 1.2, res(1.2, False, None), tmp_path / "b", 800)]
    assert rows[0]["verdict"] == "plausible" and not rows[0]["warnings"]
    assert rows[1]["verdict"] == "check" and any("no whole swing" in w for w in rows[1]["warnings"])
    sw.aggregate(rows, tmp_path / "sweep", cfg, params)
    md = (tmp_path / "sweep" / "sweep_report.md").read_text(encoding="utf-8")
    assert "## Self-propulsion point at each speed" in md and "| 1.2 | 14.4 | 1080 |" in md and "not settled" in md
    assert "## Values to check" in md and "1.2 m/s (check)" in md and "| check |" in md
    head = (tmp_path / "sweep" / "sweep_results.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"rpm", "t", "w_T", "R_T0_N", "verdict", "warnings", "bare_iterations"} <= set(head)
    assert sw.selfprop_table(rows)[0][-1] == "settled" and sw.flagged(rows[1]) and not sw.flagged(rows[0])
    assert sw.selfprop_table([dict(rows[0], rpm=None)]) == []          # a resistance-only speed has no line there


def test_the_checks_say_when_the_bare_hull_has_too_few_passes_of_the_water(tmp_path):
    from hullres import checks as chk

    cfg = _cfg(tmp_path)
    state, params = _stage_params(tmp_path, cfg)
    for n, status in ((200, "warn"), (20000, "ok")):
        c = copy.deepcopy(cfg)
        c["powering"]["bare_iterations"] = n
        item = {x.name: x for x in chk.run_setup_checks(c, params).checks}["Bare-hull iterations"]
        assert item.status == status, (n, item.detail)
        if status == "warn":
            assert "powering.bare_iterations about" in (item.fix or "")
            k = int(item.fix.split("about ")[1].split()[0])
            assert budget.hull_flow_throughs(params, c, k, float(params["speed"]["V"])) >= pw.BARE_PASSES_MIN - 1e-6
