"""0.19.0: iteration budgets in passes of the water past the hull (Fluent's automatic pseudo time step, estimated)."""
import math

import pytest

from hullres import budget

DOMAIN = {"x_in": -4.0, "x_out": 6.0, "y_min": 0.0, "y_max": 6.0, "z_bottom": -1.25, "z_top": 0.25}


def _params(V=1.452):
    return {"domain": DOMAIN, "speed": {"V": V}, "hydrostatics": {"LWL": 4.0}, "gravity": 9.81}


def test_the_length_scale_and_the_pseudo_time_step():
    Ls = (10.0 * 6.0 * 1.5) ** (1 / 3)
    assert budget.length_scale(DOMAIN) == pytest.approx(Ls)
    assert budget.length_scale(DOMAIN, "aggressive") == pytest.approx(10.0)
    ts = budget.pseudo_time_step(_params(), {"solver": {"time_scale_factor": 0.1}})
    assert ts["limited_by"] == "gravity" and ts["dt"] == pytest.approx(0.1 * math.sqrt(Ls / 9.81))
    fast = budget.pseudo_time_step(_params(V=20.0), {"solver": {"time_scale_factor": 0.1}})    # past sqrt(g L_s)
    assert fast["limited_by"] == "the speed" and fast["dt"] == pytest.approx(0.1 * Ls / 20.0)
    n = budget.hull_flow_throughs(_params(), {"solver": {"time_scale_factor": 0.1}}, 3000)
    assert n == pytest.approx(3000 * ts["dt"] * 1.452 / 4.0)


def test_a_sweep_gives_the_slower_speeds_more_iterations_capped():
    cfg = {"solver": {"time_scale_factor": 0.1}, "sweep": {}}
    speeds = [0.8, 1.2, 1.6]
    per = budget.sweep_iterations(_params(), cfg, speeds, 1000)
    assert per[-1] == 1000 and per[1] == math.ceil(1000 * 1.6 / 1.2) and per[0] == 2000      # 1.6/0.8 = 2: the cap
    ft = [budget.hull_flow_throughs(_params(), cfg, b, v) for v, b in zip(speeds[1:], per[1:])]
    assert ft[0] == pytest.approx(ft[1], rel=1e-3)                                              # as many passes at each
    assert budget.sweep_iterations(_params(), {"sweep": {"scale_iterations_with_speed": False}}, speeds, 1000) == [1000] * 3
    assert "passes the hull about" in budget.words(_params(), cfg, 3000)
