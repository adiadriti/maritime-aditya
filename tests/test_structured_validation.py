"""Exercise the actual packaged histories without acquiring a Fluent seat."""

import hashlib
import json
import math
from pathlib import Path

import pytest

from hullres.blade.grid_convergence import refinement
from hullres.validation_suite import validation_results

ROOT = Path(__file__).resolve().parents[1]


def _study(rig):
    case = validation_results(ROOT)["benchmarks"][1 if rig == "p4119" else 2]
    field = "structured_refinement" if rig == "p4119" else "refinement"
    study = case[field]
    by_source = {run["source"]: run for run in case["comparisons"]}
    inputs = []
    assert len(study["levels"]) == 3
    for level in study["levels"]:
        key = level["source"]
        case = by_source[key]
        data = (ROOT / key).read_bytes()
        snapshot = case["checkpoint"]
        assert hashlib.sha256(data).hexdigest() == snapshot["history_sha256"]
        record = json.loads(data)
        assert record["grid"]["sha256"] == snapshot["grid_sha256"]
        assert record["transition_model"] == "gamma-algebraic"
        inputs.append((record, case))
    assert refinement(inputs[::-1]) == study
    return study, inputs


@pytest.mark.parametrize("rig,j,steps", [("ka470", "0.000", 960), ("p4119", "1.100", 720)])
def test_grid_estimates_use_measured_loads_once_without_reference_fitting(rig, j, steps):
    study, inputs = _study(rig)
    assert len(study["rows"]) == (5 if rig == "ka470" else 3)
    for index, (record, case) in enumerate(inputs):
        assert record["independent_points"] and not record["restart"]
        d = record["grid"]["diagnostic"]
        rows = record["history"][j]
        assert [row["solver_iteration"] for row in rows] == list(range(20, steps + 1, 20))
        assert math.isclose(study["levels"][index]["h_m"] ** 3, d["volume_m3"] / d["cells"])
        rigdata = d["rig"]
        copies = rigdata["blades"]

        def average(name):
            return copies * math.fsum(row["local_loads"][name] for row in rows[-4:]) / 4

        div = rigdata["rho"] * rigdata["rps"] ** 2 * rigdata["diameter"] ** 4
        kt = average("thrust_blade") / div
        q = average("torque_blade") / div / rigdata["diameter"]
        if rig == "ka470":
            nozzle = average("thrust_nozzle") / div
            expected = dict(
                KT_rotor=kt,
                KT_nozzle=nozzle,
                KT_total=kt + nozzle,
                eta_BP=((kt + nozzle) / math.pi) ** 1.5 / (2 * q),
            )
            assert record["bollard_initialization"] == "from rest"
        else:
            expected = dict(KT=kt, eta_0=float(j) * kt / (2 * math.pi * q))
            assert d["structured"]["quad_area_fraction"] > 0.97
            assert d["structured"]["scaled_corner_jacobian"]["min"] > 0.0
        expected["10KQ"] = 10 * q
        for result in study["rows"]:
            assert result["j"] == float(j)
            assert result["values"][index] == pytest.approx(expected[result["metric"]])
            assert result["fine_error_pct"] == pytest.approx(
                100 * (result["values"][-1] / result["reference"] - 1)
            )
            if not result["iteration_screen"] or result["trend"] != "Monotone":
                assert result["gci_pct"] is None
    inputs[0][0]["transition_model"] = None
    with pytest.raises(ValueError, match="Unlike numerical protocols"):
        refinement(inputs)


def test_duct_convergence_requires_real_nozzle_refinement_and_cold_start():
    study, inputs = _study("ka470")
    first = inputs[0][0]
    first["bollard_initialization"] = "inherited"
    with pytest.raises(ValueError, match="cold"):
        refinement(inputs)
    first["bollard_initialization"] = "from rest"
    first["grid"]["diagnostic"]["nozzle_stations"] = 10000
    with pytest.raises(ValueError, match="refine"):
        refinement(inputs)
    assert study["levels"][-1]["source"].endswith("k-transition.json")


def test_stationary_duct_load_decomposition_and_wall_normal_speed():
    folder = ROOT / "benchmarks/verification/ka470"
    old = json.loads((folder / "sensitivity/transition.bands").read_bytes())
    source = json.loads((folder / "sensitivity/k-transition.walls").read_bytes())
    for key in ("grid_sha256", "history_sha256", "data_sha256", "case_sha256"):
        assert old[key] == source[key]
    new = json.loads((folder / "run-09.walls").read_bytes())
    for summary, field in ((old, source), (new, new)):
        bands = summary["nozzle_bands"]["bands"]
        assert len(bands) == 10
        assert sum(row["thrust_N"] for row in bands) == pytest.approx(
            field["nozzle_integral"]["thrust_N"], abs=1.0e-6
        )
        assert abs(field["nozzle_integral"]["thrust_difference_N"]) < 1.0e-5
    assert old["nozzle_bands"]["rms_grid_normal_m_s"] > 0.01
    assert new["nozzle_bands"]["max_grid_normal_m_s"] < 1.0e-7


def test_stationary_duct_restart_chain_has_identical_protocol_and_thrust_history():
    from hullres.blade.benchmark_evidence import _duct_continuations

    entry = validation_results(ROOT)["benchmarks"][2]
    study = entry["structured_refinement"]
    inputs = {}
    for run in entry["comparisons"]:
        if "checkpoint" in run:
            data = json.loads((ROOT / run["source"]).read_bytes())
            inputs[run["source"]] = (data, run)
    triplet = _duct_continuations(inputs)
    assert len(triplet) == 3
    assert refinement(triplet) == study
    for data, case in triplet:
        parent = case["continuation_of"]
        old, earlier = inputs[parent["source"]]
        assert old["grid"] == data["grid"]
        assert data["restart_history_sha256"] == earlier["checkpoint"]["history_sha256"]
        assert len(data["history"]["0.000"]) == len(old["history"]["0.000"]) == 48
        assert case["checkpoint"]["nozzle_bands"]["max_grid_normal_m_s"] < 1.0e-7
        assert len(case["points"]) == 5
    triplet[0][0]["history"]["0.000"][0]["solver_iteration"] += 20
    with pytest.raises(ValueError, match="Non-contiguous"):
        _duct_continuations(inputs)


def test_structured_studies_report_wider_window_from_dimensional_loads():
    _, p, k = validation_results(ROOT)["benchmarks"]
    for entry in (p, k):
        study = entry["structured_refinement"]
        key, metric = ("1.100", "KT") if entry is p else ("0.000", "KT_nozzle")
        name = "thrust_blade" if entry is p else "thrust_nozzle"
        target = next(r for r in study["rows"] if r["metric"] == metric)
        for level, tail in zip(study["levels"], target["sensitivity"], strict=True):
            case = next(a for a in entry["comparisons"] if a["source"] == level["source"])
            record = json.loads((ROOT / level["source"]).read_bytes())
            rig = record["grid"]["domain"]["rig"]
            div = rig["rho"] * rig["rps"] ** 2 * rig["diameter"] ** 4
            errors = [
                100 * (r["loads"][name] / div / target["reference"] - 1) for r in record["history"][key][-12:]
            ]
            assert tail["error_pct"] == pytest.approx(math.fsum(errors) / 12)
            assert tail["samples_within_target"] == sum(abs(x) <= 5 for x in errors)
            assert tail["last"] - tail["first"] == 220
            if len(record["history"]) == 1:
                assert {r["condition"] for r in case["points"]} == {case["scoped_condition"]}
            else:
                assert case["scoped_condition"] is None


def test_face_moment_uses_a_polygon_centroid():
    import numpy as np
    from hullres.blade.benchmark_checkpoint import _wall_area

    xyz = np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    faces = {"nnodes": np.array([4]), "nodes": np.arange(1, 5)}
    centers, areas, vectors = _wall_area(xyz, faces, 1, 1, vectors=True, moment_centers=True)
    assert areas[0] == pytest.approx(1.5)
    assert vectors[0] == pytest.approx([1.5, 0, 0])
    assert centers[0] == pytest.approx([0.0, 7 / 9, 4 / 9])


def test_archived_assessment_keeps_its_evidence_when_exported_elsewhere(tmp_path):
    from hullres.validation_suite import _report_cases
    from copy import deepcopy

    snapshot = validation_results(ROOT)
    original = deepcopy(snapshot)
    exported = _report_cases({"assessment": snapshot}, tmp_path)
    for code in ("DTMB_P4119", "MARIN_KA470_19A"):
        main = next(case for case in exported["benchmarks"] if case["code"] == code and "label" not in case)
        assert len(main["structured_refinement"]["levels"]) == 3
        assert sum(case["code"] == code for case in exported["benchmarks"]) == len(main["comparisons"]) + 1
    assert snapshot == original


@pytest.mark.parametrize("stem", ["p4119/run-06", "ka470/run-09"])
def test_structured_field_rejects_an_inconsistent_force_band(stem):
    from hullres.blade.benchmark_evidence import _validate_sector_forces

    path = ROOT / "benchmarks/verification" / stem
    data = json.loads(path.with_suffix(".json").read_bytes())
    cp = json.loads(path.with_suffix(".walls").read_bytes())
    _validate_sector_forces(cp, cp["j"], data)
    kind = "blade_bands" if stem.startswith("p4119") else "nozzle_bands"
    cp[kind]["bands"][0]["pressure_N"] += 0.5
    with pytest.raises(ValueError, match="bands disagree"):
        _validate_sector_forces(cp, cp["j"], data)


def test_p4119_same_point_continuations_require_authentic_720_fields():
    from hullres.blade.benchmark_evidence import _structured_continuations

    entry = validation_results(ROOT)["benchmarks"][1]
    parents = entry["structured_refinement"]
    extended = entry["extended_refinement"]
    inputs = {
        run["source"]: (json.loads((ROOT / run["source"]).read_bytes()), run)
        for run in entry["comparisons"]
        if "checkpoint" in run
    }
    triplet = _structured_continuations(inputs, blade=True)
    assert len(triplet) == 3
    assert refinement(triplet) == extended
    assert [r["cells"] for r in parents["levels"]] == [r["cells"] for r in extended["levels"]]
    for data, case in triplet:
        source = case["continuation_of"]["source"]
        original, earlier = inputs[source]
        state = earlier["checkpoint"]
        first = state["earlier_points"].get("1.100", state)
        assert data["grid"] == original["grid"]
        assert first["history_sha256"] == data["restart_history_sha256"]
        assert case["checkpoint"]["solver_iteration"] == 1800
        assert case["checkpoint"]["angular_transport"]["solver_iteration"] == 1800
        assert len(case["points"]) == 3
        assert sum(note.startswith("Verified continuation") for note in case["limitations"]) == 1
        assert case["checkpoint"]["blade_bands"]["torque_difference_Nm"] == pytest.approx(0, abs=1.0e-7)
    fine = inputs[parents["levels"][-1]["source"]][0]
    fine["history"]["1.100"][0]["KT"] += 1.0e-5
    with pytest.raises(ValueError, match="history prefix"):
        _structured_continuations(inputs, blade=True)


def test_interrupted_point_recovery_requires_complete_independent_runs():
    from hullres.blade.benchmark_evidence import joined_history

    base = ROOT / "benchmarks/verification/p4119"
    a, b = [
        json.loads((base / "segments" / f"run-08-{part}.json").read_bytes()) for part in ("first", "last")
    ]
    assert joined_history(a, b) == json.loads((base / "run-08.json").read_bytes())
    with pytest.raises(ValueError, match="Incompatible"):
        joined_history(a, dict(b, independent_points=False))
    with pytest.raises(ValueError, match="Incompatible"):
        joined_history(a, dict(b, transition_model=None))
    b["history"]["0.500"].pop()
    with pytest.raises(ValueError, match="missing iterations"):
        joined_history(a, b)


def test_structured_bollard_acceptance_does_not_imply_grid_independence():
    entry = validation_results(ROOT)["benchmarks"][2]
    study = entry["structured_refinement"]
    for level in study["levels"]:
        case = next(item for item in entry["comparisons"] if item["source"] == level["source"])
        values = case["monitor_summary"]["0.000"]
        assert values["stable"] and values["residual_peak"] < 0.001
        assert all(abs(point["error_pct"]) <= 5.0 and point["verdict"] == "PASS" for point in case["points"])
        assert case["verdict"] == "REVIEW"
    assert all(row["gci_pct"] is None for row in study["rows"])
    nozzle = next(r for r in study["rows"] if r["metric"] == "KT_nozzle")
    assert nozzle["sensitivity"][-1]["samples_within_target"] == 12
    control = next(r for r in entry["comparisons"] if r["label"] == "Rerun 9")
    first = next(q for q in control["points"] if q["metric"] == "KT_nozzle")
    assert -5.05 < first["error_pct"] < -5.0 and first["verdict"] == "REVIEW"


def test_heavy_load_sensitivity_is_distinct_and_paired():
    entry = validation_results(ROOT)["benchmarks"][1]
    (origin,) = [row for row in entry["comparisons"] if "heavy_load_check" in row]
    extra = origin["heavy_load_check"]
    d = json.loads((ROOT / extra["source"]).read_bytes())
    assert d["restart_history_sha256"] == origin["checkpoint"]["segment_sha256"]
    assert origin["monitor_summary"]["0.500"]["solver_last"] == 440
    assert extra["monitor_summary"]["0.500"]["solver_last"] == 720
    assert extra["checkpoint"]["j"] == "0.500"
    assert len(extra["points"]) == 3


def test_openwater_shaft_series_and_sensitivity_checkpoints_are_verified():
    from hullres.blade.benchmark_evidence import _structured_continuations, attach_checkpoint, compare

    entry = validation_results(ROOT)["benchmarks"][1]
    cold = entry["openwater_shaft_refinement"]
    ext = entry["openwater_shaft_extended_refinement"]
    assert [g["cells"] for g in cold["levels"]] == [395746, 702404, 1223716]
    assert [g["cells"] for g in ext["levels"]] == [395746, 702404, 1223716]
    assert all(row["iteration_screen"] for row in ext["rows"])
    inputs = {
        run["source"]: (json.loads((ROOT / run["source"]).read_bytes()), run)
        for run in entry["comparisons"]
        if "checkpoint" in run
    }
    triplet = _structured_continuations(inputs, blade=True, family="p4119-openwater-shaft")
    assert len(triplet) == 3 and refinement(triplet) == ext
    for _, case in triplet:
        cp = case["checkpoint"]
        assert cp["solver_iteration"] == 1800
        assert cp["shaft_geometry"]["max_grid_normal_m_s"] < 1.0e-7
        assert abs(cp["shaft_integral"]["thrust_difference_N"]) < 1.0e-5
    for stem, expected_tm, scoped in (
        ("p-openwater-heavy-720", "gamma-algebraic", True),
        ("p-openwater-sst", None, False),
    ):
        path = ROOT / "benchmarks/verification/p4119/sensitivity" / f"{stem}.json"
        rec = json.loads(path.read_bytes())
        assert rec.get("transition_model") == expected_tm
        chk = compare(entry, rec, source=str(path), label=stem, archived=False, scoped=scoped)
        attach_checkpoint(chk, path, rec)
        assert chk["checkpoint"]["history_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert chk["checkpoint"]["shaft_geometry"]["max_grid_normal_m_s"] < 1.0e-7


def test_extended_duct_2880_continuation_verifies_three_segment_chain():
    from hullres.blade.benchmark_evidence import _extended_duct_continuations

    entry = validation_results(ROOT)["benchmarks"][2]
    study = entry["extended_duct_refinement"]
    assert [g["cells"] for g in study["levels"]] == [367121, 631731, 1135266]
    assert all(row["iteration_screen"] for row in study["rows"])
    nozzle = next(r for r in study["rows"] if r["metric"] == "KT_nozzle")
    assert nozzle["sensitivity"][0]["rolling_four"]["windows_within_target"] == 9
    assert nozzle["sensitivity"][-1]["rolling_four"]["windows_within_target"] == 9
    inputs = {
        run["source"]: (json.loads((ROOT / run["source"]).read_bytes()), run)
        for run in entry["comparisons"]
        if "checkpoint" in run
    }
    triplet = _extended_duct_continuations(inputs)
    assert len(triplet) == 3 and refinement(triplet) == study
    for data, case in triplet:
        parent = case["continuation_of"]
        assert parent["solver_iteration"] == 1920 and parent["initialization"] == "continued"
        assert case["checkpoint"]["solver_iteration"] == 2880
        assert data["restart_history_sha256"] == inputs[parent["source"]][1]["checkpoint"]["history_sha256"]
    triplet[0][0]["history"]["0.000"][0]["solver_iteration"] += 20
    with pytest.raises(ValueError, match="Non-contiguous"):
        _extended_duct_continuations(inputs)


def test_ittc_stepped_shaft_series_gci_and_pde_transition_sensitivity_checkpoints():
    from hullres.blade.benchmark_evidence import _structured_continuations, attach_checkpoint, compare

    entry = validation_results(ROOT)["benchmarks"][1]
    cold = entry["ittc_stepped_shaft_refinement"]
    ext = entry["ittc_stepped_shaft_extended_refinement"]
    assert [g["cells"] for g in cold["levels"]] == [623606, 923601, 1314844]
    assert [g["cells"] for g in ext["levels"]] == [623606, 923601, 1314844]
    assert [g["label"] for g in cold["levels"]] == ["Coarse", "Medium", "Fine"]
    assert all(row["iteration_screen"] for row in cold["rows"])
    by_metric = {row["metric"]: row for row in cold["rows"]}
    for metric in ("10KQ", "eta_0"):
        assert by_metric[metric]["trend"] == "Monotone"
        assert 0.0 < by_metric[metric]["order"] <= 2.0
        assert by_metric[metric]["gci_pct"] is not None and by_metric[metric]["gci_pct"] > 0.0
    for study in (cold, ext):
        for row in study["rows"]:
            for val in row["values"]:
                assert abs(100.0 * (val / row["reference"] - 1.0)) <= 5.0
    inputs = {
        run["source"]: (json.loads((ROOT / run["source"]).read_bytes()), run)
        for run in entry["comparisons"]
        if "checkpoint" in run
    }
    triplet = _structured_continuations(inputs, blade=True, family="p4119-ittc-stepped-shaft")
    assert len(triplet) == 3 and refinement(triplet) == ext
    for _, case in triplet:
        cp = case["checkpoint"]
        assert cp["solver_iteration"] == 1800
        assert cp["shaft_geometry"]["max_grid_normal_m_s"] < 1.0e-7
        assert abs(cp["shaft_integral"]["thrust_difference_N"]) < 1.0e-5
    sens_checks = (
        ("p-collar-controls", "gamma-algebraic", True, False),
        ("p-collar-heavy-720", "gamma-algebraic", True, True),
        ("p-stepped-fine-gpu-alg", "gamma-algebraic", True, False),
        ("p-stepped-fine-cpu-gamma3eq", "gamma-transport-eqn", False, True),
        ("p-stepped-coarse-gpu-alg", "gamma-algebraic", True, True),
        ("p-stepped-coarse-cpu-trans-sst", "transition-sst", False, True),
    )
    loaded = {}
    for stem, expected_tm, expected_gpu, scoped in sens_checks:
        path = ROOT / "benchmarks/verification/p4119/sensitivity" / f"{stem}.json"
        raw_bytes = path.read_bytes()
        rec = json.loads(raw_bytes)
        assert rec.get("transition_model") == expected_tm
        assert bool(rec.get("gpu_requested")) is expected_gpu
        chk = compare(entry, rec, source=str(path), label=stem, archived=False, scoped=scoped)
        attach_checkpoint(chk, path, rec)
        assert chk["checkpoint"]["history_sha256"] == hashlib.sha256(raw_bytes).hexdigest()
        assert chk["checkpoint"]["shaft_geometry"]["max_grid_normal_m_s"] < 1.0e-7
        loaded[stem] = (rec, chk)
    assert loaded["p-collar-heavy-720"][0]["restart_history_sha256"] == loaded["p-collar-controls"][1]["checkpoint"]["history_sha256"]
    assert all(abs(pt["error_pct"]) <= 5.0 for pt in loaded["p-collar-controls"][1]["points"] if pt["cfd"] is not None)
    assert all(abs(pt["error_pct"]) <= 5.0 for pt in loaded["p-collar-heavy-720"][1]["points"])


def test_asymptotic_ka470_superfine_duct_continuations_and_15_of_15_bollard_bounds():
    from hullres.blade.benchmark_evidence import _duct_continuations, _extended_duct_continuations

    entry = validation_results(ROOT)["benchmarks"][2]
    asym_1920 = entry["asymptotic_duct_refinement"]
    asym_2880 = entry["asymptotic_extended_duct_refinement"]
    for study in (asym_1920, asym_2880):
        assert [g["label"] for g in study["levels"]] == ["Medium", "Fine", "Superfine"]
        assert [g["cells"] for g in study["levels"]] == [631731, 1135266, 1726202]
        assert all(row["iteration_screen"] for row in study["rows"])
        for row in study["rows"]:
            for val in row["values"]:
                assert abs(100.0 * (val / row["reference"] - 1.0)) <= 5.0
    inputs = {
        run["source"]: (json.loads((ROOT / run["source"]).read_bytes()), run)
        for run in entry["comparisons"]
        if "checkpoint" in run
    }
    levels = ("medium", "fine", "superfine")
    triplet_1920 = _duct_continuations(inputs, levels=levels)
    triplet_2880 = _extended_duct_continuations(inputs, levels=levels)
    assert len(triplet_1920) == 3 and refinement(triplet_1920) == asym_1920
    assert len(triplet_2880) == 3 and refinement(triplet_2880) == asym_2880
    superfine_2880 = triplet_2880[-1][1]
    superfine_1920 = inputs[superfine_2880["continuation_of"]["source"]][1]
    superfine_960 = inputs[superfine_1920["continuation_of"]["source"]][1]
    assert superfine_960["checkpoint"]["solver_iteration"] == 960
    assert superfine_1920["checkpoint"]["solver_iteration"] == 1920
    assert superfine_2880["checkpoint"]["solver_iteration"] == 2880


def test_structured_422_error_shape_and_preflight_fix_targets(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from hullres_api.server import create_app
    from hullres_api.session import StudioSession

    (tmp_path / "config.yaml").write_bytes((ROOT / "config.yaml").read_bytes())
    monkeypatch.setattr(StudioSession, "refresh_hardware_cache", lambda s: {
        "gpu": {}, "ansys_installations": [], "cpu_count": 1,
    })
    sess = StudioSession(tmp_path)
    client = TestClient(create_app(sess))
    res = client.post("/api/studio/resistance", json={"mode": "single"})
    assert res.status_code == 422
    payload = res.json()
    assert isinstance(payload.get("detail"), str)
    assert isinstance(payload.get("errors"), list) and payload["errors"]
    first = payload["errors"][0]
    assert {"field", "code", "message", "fix_stage", "fix_subject"} <= set(first.keys())

