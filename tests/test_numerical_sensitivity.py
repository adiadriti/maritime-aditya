"""Offline tests for unequal refinement and the fixed four-sample endpoint."""

import json
import math
from pathlib import Path

import pytest

from hullres.blade.grid_convergence import _window_sensitivity, screened_triplet, triplet
from hullres.validation_suite import validation_results

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("order", [1.0, 1.5, 2.0])
@pytest.mark.parametrize("sign", [-1, 1])
def test_positive_order_on_larger_second_spacing_step(order, sign):
    h = [1.45, 1.30, 1.0]
    values = [0.034 + sign * 0.0002 * step**order for step in h]
    result = screened_triplet(h, values, [0.0] * 3, True)
    assert result["ratio"] > 1.0
    assert result["trend"] == "Monotone"
    assert result["order"] == pytest.approx(order, abs=1e-10)
    assert result["extrapolated"] == pytest.approx(0.034)
    assert result["gci_pct"] == pytest.approx(125 * 0.0002 / values[-1])
    assert screened_triplet(h, values, [0.0] * 3, False)["gci_pct"] is None
    assert triplet(h, values, [0.001] * 3)["trend"] == "Within load variation"


def test_order_two_roundoff_does_not_admit_a_higher_order():
    h = [1.5, 1.2, 1.0]

    def fit(order):
        return screened_triplet(h, [0.034 + 0.0002 * step**order for step in h], [0.0] * 3, True)

    exact = fit(2.0)
    assert exact["order"] == 2.0
    assert exact["gci_pct"] is not None
    high = fit(2.0 + 1e-11)
    assert high["trend"] == "High apparent order"
    assert high["gci_pct"] is None
    assert high["provisional_fit"]["gci_pct"] > 0


def test_changes_beyond_log_spacing_limit_are_not_extrapolated():
    assert triplet([1.45, 1.30, 1.0], [1.0, 2.0, 5.0])["trend"] == "Diverging"
    assert triplet([4.0, 2.0, 1.0], [1.0, 2.0, 3.0])["order"] is None
    assert triplet([4.0, 2.0, 1.5], [1.0, 2.0, 2.8])["order"] is None


def test_endpoint_sensitivity_keeps_the_declared_score_and_identifies_a_threshold_crossing():
    _, blade, duct = validation_results(ROOT)["benchmarks"]
    p = blade["extended_refinement"]
    k = duct["structured_refinement"]
    for study in (p, k):
        for row in study["rows"]:
            for n, tail in enumerate(row["sensitivity"]):
                report = tail["rolling_four"]
                windows = report["windows"]
                assert len(windows) == 9
                assert [w["first"] for w in windows] == list(range(tail["first"], tail["last"] - 59, 20))
                assert all(w["last"] - w["first"] == 60 for w in windows)
                assert windows[-1]["value"] == row["values"][n]
                assert windows[-1]["last"] == tail["last"]
                errors = [100 * (w["value"] / row["reference"] - 1) for w in windows]
                assert report["min_error_pct"] == min(errors)
                assert report["max_error_pct"] == max(errors)
                assert report["windows_within_target"] == sum(abs(e) <= 5 for e in errors)
                if n == 2:
                    assert windows[-1]["error_pct"] == pytest.approx(row["fine_error_pct"])
    nozzle = next(r for r in k["rows"] if r["metric"] == "KT_nozzle")["sensitivity"][0]["rolling_four"]
    assert nozzle["windows_within_target"] == 5
    assert nozzle["min_error_pct"] == pytest.approx(-5.06717, abs=1e-5)
    assert nozzle["max_error_pct"] == pytest.approx(-4.92480, abs=1e-5)
    assert [w["last"] for w in nozzle["windows"] if abs(w["error_pct"]) <= 5] == list(range(1840, 1921, 20))
    kt = next(r for r in p["rows"] if r["metric"] == "KT")["sensitivity"][-1]["rolling_four"]
    assert kt["windows_within_target"] == 0
    assert kt["max_error_pct"] < -15.2


def test_efficiencies_use_mean_dimensional_loads_and_require_contiguous_windows():
    record = json.loads((ROOT / "benchmarks/verification/p4119/run-11.json").read_bytes())
    rows = record["history"]["1.100"][-12:]
    rig = record["grid"]["domain"]["rig"]
    scale = 1.1 * rig["diameter"] / (2 * math.pi)
    report = _window_sensitivity(record, 1.1, "eta_0", 0.575)["rolling_four"]
    for start, window in enumerate(report["windows"]):
        samples = rows[start : start + 4]
        thrust = math.fsum(r["loads"]["thrust_blade"] for r in samples)
        torque = math.fsum(r["loads"]["torque_blade"] for r in samples)
        assert window["value"] == pytest.approx(scale * thrust / torque, rel=1e-13)
    rows[1]["solver_iteration"] += 20
    with pytest.raises(ValueError, match="consecutive samples"):
        _window_sensitivity(record, 1.1, "eta_0", 0.575)
