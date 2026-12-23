"""0.17.0: a finished self-propelled run's point recomputed over whole periods of its resistance's swing
(``hullres.repoint``), on a stand-in run folder shaped like the live runs: the bare hull swinging about its mean, the
self-propelled loop following the swing, the run's own point taken where the swing ended."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from hullres import powering as pw_mod
from hullres import propeller as pr
from hullres import repoint as rp

HDR = ('"coefficients-rfile"\n"Iteration" "cd_drag etc.."\n'
       '("Iteration" "cd_drag" "rt_drag_force" "cz_vertical" "cm_pitch" "cy_side" "cmx_roll" "cmz_yaw" "cf_friction" "yplus_avg" "yplus_max" "yplus_min" "v_max")\n')


def _report(path: Path, it, rt):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "".join(f"{i} {r / 1000:.9g} {r:.9g} 0.75 0.001 0 0 0 0.0034 26 259 0.2 2.2\n" for i, r in zip(it, rt))
    path.write_text(HDR + rows, encoding="utf-8")


def _run(tmp_path) -> Path:
    from test_propdesign_chain import _params_results

    params, res, cfg = _params_results()
    D = 0.1472
    params.update(propeller={"diameter": D, "x": 2.0368, "z": -0.1412, "y": 0.0, "hub_diameter": 0.18 * D},
                  symmetry={"force_factor": 1.0, "domain": "full"})
    cfg["propeller"] = {"model": "disk", "open_water": {"source": "bseries", "Z": 5, "AE_A0": 0.60, "P_D": 1.0831}}
    from hullres import propdesign as pd

    res["ittc78"] = pd._extrapolate(res, cfg, 25.0)
    w = tmp_path / "run"
    (w / "hydro").mkdir(parents=True)
    (w / "post").mkdir()
    (w / "hydro" / "hull_params.json").write_text(json.dumps(params), encoding="utf-8")
    (w / "post" / "resistance_results.json").write_text(json.dumps(res), encoding="utf-8")
    (w / "config_run.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    # the bare hull: a start-up, then 18.8 N swinging +-1.5 N over 404 iterations; stopped near a peak
    it1 = np.arange(1, 1001)
    rt1 = 18.8 + 25.0 * np.exp(-it1 / 60.0) + 1.5 * np.sin(2 * math.pi * (it1 - 400.0) / 404.0)
    _report(w / "solver" / "coefficients.out", it1, rt1)
    # the self-propelled hull: 19.7 N swinging +-1.0 N over 410 iterations, the loop following it every 20 iterations
    it2 = np.arange(1001, 2501)
    rt2 = 19.7 + 1.0 * np.sin(2 * math.pi * (it2 - 1000.0) / 410.0)
    _report(w / "solver" / "selfprop" / "coefficients.out", it2, rt2)
    ow = pr.curve_from_cfg(cfg)
    F_D, VA = 4.315, 1.3296
    hist = []
    for i in range(1020, 2501, 20):
        R_sp = 19.7 + 1.0 * math.sin(2 * math.pi * (i - 1000.0) / 410.0)
        T_req = R_sp - F_D
        n = pr.n_for_thrust(T_req, VA, D, 998.2, ow)
        T, _Q, _J = pr.thrust_for(n, VA, D, 998.2, ow)
        hist.append({"iteration": i, "n": n, "T": T, "T_required": T_req, "R_sp": R_sp, "V_A": VA, "applied": T, "renorm": 1.0})
    last = hist[-1]
    T, Q, _J = pr.thrust_for(last["n"], VA, D, 998.2, ow)
    R0_run = float(rt1[-100:].mean())
    own = pr.powering(T, Q, last["n"], D, 998.2, float(params["speed"]["V"]), R0_run, F_D, ow)
    own.update(settled=False, updates=len(hist), history=hist, renorm=1.0, renorm_clipped=0, point_basis="the last update of the loop")
    (w / "post" / "powering.json").write_text(json.dumps(own), encoding="utf-8")
    (w / "solver" / "selfprop" / "powering_state.json").write_text(json.dumps({"phase1_end": 1000, "F_D": F_D}), encoding="utf-8")
    return w


def test_repoint_takes_whole_periods_keeps_the_run_s_own_point_and_makes_the_design_data_again(tmp_path):
    w = _run(tmp_path)
    own = json.loads((w / "post" / "powering.json").read_text(encoding="utf-8"))
    p = rp.repoint(w, reports=False, log=lambda _m: None)
    assert json.loads((w / "post" / "powering_as_run.json").read_text(encoding="utf-8"))["rpm"] == own["rpm"]
    assert "whole period" in p["point_basis"] and "whole period" in p["R_T0_basis"] and p["recomputed"]
    # the bare hull's mean over whole periods, not where the swing stopped
    it1 = np.arange(1, 1001)
    assert abs(own["R_T0"] - 18.8) > 0.5 and p["R_T0"] == pytest.approx(18.8, abs=0.2)
    # the self-propelled point at the mean of the swing: the thrust the balance asks for is 19.7 - F_D
    assert p["T"] == pytest.approx(19.7 - 4.315, abs=0.15) and 0.0 < p["t"] < 0.5
    assert p["ship"]["rpm"] > 0 and "period" in p["ship"]["resistance_basis"]
    res = json.loads((w / "post" / "resistance_results.json").read_text(encoding="utf-8"))
    assert res["powering"]["point_basis"] == p["point_basis"]
    note = next(i for i in res["sanity"]["items"] if i["name"] == "Self-propulsion point")
    assert "whole period" in note["detail"]
    # the design data now take the point (a mean over whole periods, t and w physical)
    d = json.loads((w / "post" / "propeller_design.json").read_text(encoding="utf-8"))
    assert d["factors"]["self_propelled"] and d["factors"]["t"] == pytest.approx(p["t"])
    # again: the same answer (it always starts from the run's own point)
    p2 = rp.repoint(w, reports=False, log=lambda _m: None)
    assert p2["rpm"] == pytest.approx(p["rpm"]) and p2["as_run"]["rpm"] == pytest.approx(own["rpm"])


def test_repoint_refuses_a_run_without_a_loop_history(tmp_path):
    w = _run(tmp_path)
    (w / "post" / "powering.json").write_text(json.dumps({"not_computed": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="no self-propulsion history"):
        rp.repoint(w, reports=False, log=lambda _m: None)
