"""Cross-check the packaged verification data without starting a solver."""

from pathlib import Path
import json
import math
import pytest

from hullres.validation_suite import validation_results
from hullres.blade.grid_convergence import refinement

ROOT = Path(__file__).resolve().parents[1]


def _load(case):
    return json.loads((ROOT / case["source"]).read_bytes())


def test_three_grid_coefficients_and_uncertainty_controls():
    case = validation_results(ROOT)["benchmarks"][1]
    study = case["refinement"]
    levels = study["levels"]
    assert [x["cells"] for x in levels] == [270581, 513239, 947166]
    assert len(study["rows"]) == 9
    selected = {run["source"]: run for run in case["comparisons"]}
    grids = []
    for level in levels:
        entry = selected[level["source"]]
        data = _load(entry)
        grids.append((data, entry))
        assert entry["verdict"] != "PASS"
        assert data["sector_multiplier"] == 3
        checkpoint = entry["checkpoint"]
        fields = {checkpoint["j"]: checkpoint, **checkpoint["earlier_points"]}
        assert set(fields) == {"1.100", "0.833", "0.500"}
        assert len({field["data_sha256"] for field in fields.values()}) == 3
        assert all(abs(field["blade_integral"]["torque_difference_Nm"]) < 1e-6 for field in fields.values())
        assert all(abs(field["blade_integral"]["thrust_difference_N"]) < 1e-6 for field in fields.values())
        assert all(
            field["flux"]["inflow"]["mean_normal_over_nD"] == pytest.approx(float(j), abs=1e-5)
            for j, field in fields.items()
        )
    assert refinement(list(reversed(grids))) == study
    h = [level["h_m"] for level in levels]
    for row in study["rows"]:
        a, b, c = row["values"]
        assert row["fine_error_pct"] == pytest.approx(100 * (c - row["reference"]) / row["reference"])
        if row["gci_pct"] is not None:
            p = row["order"]
            assert (b - c) / (a - b) == pytest.approx((h[1] ** p - h[2] ** p) / (h[0] ** p - h[1] ** p))
            assert row["gci_pct"] == pytest.approx(125 * abs((b - c) / c) / ((h[1] / h[2]) ** p - 1))
        elif row["trend"] != "Monotone":
            assert row["extrapolated"] is None
        if row["metric"] == "KT":
            for idx, (data, entry) in enumerate(grids):
                samples = data["history"][f"{row['j']:.3f}"][-4:]
                thrust = 3 * math.fsum(r["local_loads"]["thrust_blade"] for r in samples) / 4
                assert row["values"][idx] == pytest.approx(thrust / (998.2 * 10**2 * 0.3048**4))
    grids[1][0]["grid"]["diagnostic"]["radius_m"] *= 1.1
    with pytest.raises(ValueError, match="Unlike numerical protocols"):
        refinement(grids)


def test_static_rotor_and_duct_are_checked_independently():
    case = validation_results(ROOT)["benchmarks"][2]
    run = case["comparisons"][5]
    data = _load(run)
    assert data["sector_multiplier"] == 4 and data["independent_points"]
    assert data["bollard_initialization"] == "from rest"
    final = run["checkpoint"]
    assert final["j"] == "0.000"
    assert set(final["earlier_points"]) == {"0.400"}
    for field in [final, final["earlier_points"]["0.400"]]:
        assert abs(field["nozzle_integral"]["thrust_difference_N"]) < 1e-5
        assert abs(field["blade_integral"]["torque_difference_Nm"]) < 1e-5
        assert field["radial_geometry"]["max_grid_normal_m_s"] < 1e-6
    for j, mon in run["monitor_summary"].items():
        coef = mon["coefficients"]
        assert coef["KT_total"] == pytest.approx(coef["KT_nozzle"] + coef["KT_rotor"])
        values = data["history"][j][-4:]
        assert coef["KT_nozzle"] == pytest.approx(
            math.fsum(r["local_loads"]["thrust_nozzle"] for r in values) / (998.2 * 15**2 * 0.24**4)
        )
    assert run["verdict"] != "PASS"


def test_sensitivity_fields_preserve_load_and_sign_on_all_variants():
    import hashlib
    from hullres.blade.benchmark_evidence import compare, attach_checkpoint

    case = validation_results(ROOT)["benchmarks"][1]
    for name in ("medium", "layer", "le"):
        path = ROOT / "benchmarks/verification/p4119/sensitivity" / f"p-{name}-quad.json"
        record = json.loads(path.read_bytes())
        assert list(record["history"]) == ["1.100"]
        assert record["history"]["1.100"][-1]["solver_iteration"] == 360
        check = compare(case, record, source=str(path), label=name, archived=False)
        attach_checkpoint(check, path, record)
        state = check["checkpoint"]
        assert state["history_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert abs(state["blade_integral"]["thrust_difference_N"]) < 1.0e-6
        assert state["radial_geometry"]["max_grid_normal_m_s"] < 1.0e-6
        assert check["verdict"] != "PASS"


def test_ka_continuation_uses_only_the_parent_cold_point():
    from hullres.blade.benchmark_evidence import _same_grid_continuation

    case = validation_results(ROOT)["benchmarks"][2]
    parent, child = case["comparisons"][5:7]
    before, after = _load(parent), _load(child)
    assert child["point_sources"] == {"0.000": parent["source"], "0.400": child["source"]}
    assert child["monitor_summary"]["0.000"] == parent["monitor_summary"]["0.000"]
    assert (
        child["monitor_summary"]["0.400"]["solver_last"] > parent["monitor_summary"]["0.400"]["solver_last"]
    )
    assert (
        after["restart_history_sha256"] == parent["checkpoint"]["earlier_points"]["0.400"]["history_sha256"]
    )
    assert not parent["monitor_summary"]["0.400"]["stable"]
    unpaired = {key: val for key, val in child.items() if key != "point_sources"}
    for change in (
        dict(restart_history_sha256="different"),
        dict(transition_model="different"),
        dict(continued_same_point=False),
        dict(radial_boundary="changed"),
    ):
        attempt = _same_grid_continuation(case, {**after, **change}, unpaired, (before, parent))
        assert "point_sources" not in attempt


@pytest.mark.parametrize(
    "rig,baseline,trial,j",
    [
        ("p4119", "sensitivity/p-le-quad", "sensitivity/p-transition", "1.100"),
        ("ka470", "run-05", "sensitivity/k-transition", "0.000"),
    ],
)
def test_transition_is_an_isolated_same_grid_model_check(rig, baseline, trial, j):
    from hullres.blade.benchmark_evidence import compare, attach_checkpoint

    folder = ROOT / "benchmarks/verification" / rig
    old = json.loads((folder / (baseline + ".json")).read_bytes())
    path = folder / (trial + ".json")
    new = json.loads(path.read_bytes())
    assert new["grid"] == old["grid"]
    assert new["numerical_methods"] == old["numerical_methods"]
    assert new["transition_model"] == "gamma-algebraic" and not old.get("transition_model")
    assert not new["restart"] and list(new["history"]) == [j]
    assert new["history"][j][-1]["solver_iteration"] == old["history"][j][-1]["solver_iteration"]
    case = validation_results(ROOT)["benchmarks"][1 if rig == "p4119" else 2]
    control = compare(case, new, source=str(path), label=trial, archived=False)
    attach_checkpoint(control, path, new)
    assert control["checkpoint"]["j"] == j
    assert "gamma-algebraic" in control["solver"]
    assert control["verdict"] != "PASS"
