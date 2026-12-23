"""Validation replay and geometry tests. No solver license is used."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from hullres.blade.benchmark_domain import RIGS, domain
from hullres.blade.benchmark_solver import measurement
from hullres.blade.benchmark_evidence import compare
from hullres.validation_suite import validation_results, _read_evidence

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("code", list(RIGS))
def test_reference_geometry_is_closed_and_scaled(code):
    rig = RIGS[code]
    faces = domain(rig)
    D = rig.diameter
    for kind, bound in (("inflow", -4.0), ("outflow", 8.0)):
        assert np.allclose(faces[kind][:, :, 0], bound * D)
    blade = faces["blade_wall"]
    assert np.hypot(blade[..., 1], blade[..., 2]).max() == pytest.approx(D / 2)
    if code == "ka470":
        nozzle = faces["nozzle_wall"]
        assert np.hypot(nozzle[..., 1], nozzle[..., 2]).min() == pytest.approx(D / 2 + 0.001)
    else:
        assert "nozzle_wall" not in faces
    assert np.isfinite(np.vstack(list(faces.values()))).all()


def test_archive_and_independent_recheck_are_separate():
    result = validation_results(ROOT)
    assert result["thresholds_pct"] == {"pass": 5, "review": 10}
    _, p, k = result["benchmarks"]
    p2, k2 = [case["comparisons"][0] for case in (p, k)]
    assert p["verdict"] == p2["verdict"] == "FAIL"
    assert k["verdict"] == "FAIL"
    assert k2["evidence_status"] == "Geometry differs"
    assert k2["worst_error_pct"] == pytest.approx(2.36425, abs=0.001)
    assert k2["monitor_summary"]["0.000"]["span_pct"] < 0.1
    assert p2["worst_error_pct"] == pytest.approx(28.2928, abs=0.001)
    assert p2["points"][-1]["reference"] == 0.575
    assert k2["points"][2]["reference"] == pytest.approx(0.525678)


def test_monitor_reconstruction_ignores_stored_coefficients_and_fails_on_missing_data():
    _, _, entry = validation_results(ROOT)["benchmarks"]
    raw = deepcopy(_read_evidence(ROOT / "benchmarks")[0][entry["id"]])

    def compare_archive():
        return compare(entry, raw, source="fixture", label="archive", archived=True)

    raw["operating_points"] = []
    bp = raw["convergence_history"]["0.000"]
    bp[-1]["KT_total"] = 1e8
    assert compare_archive()["worst_error_pct"] == pytest.approx(2.36425, abs=0.001)
    bp[-1]["T_rotor_N"] *= 1.03
    assert compare_archive()["verdict"] == "REVIEW"
    bp[-1]["T_rotor_N"] = float("nan")
    assert compare_archive()["verdict"] == "MISSING"
    raw["geometry"]["D_m"] = 240
    with pytest.raises(ValueError):
        compare_archive()


def test_force_direction_and_bollard_merit():
    rig = RIGS["ka470"]
    loads = {"thrust_blade": 100, "thrust_hub": 40, "thrust_nozzle": 50, "torque_blade": 2}
    bollard = measurement(rig, 0, loads)
    assert bollard["eta"] > 0
    assert bollard["KT_rotor"] == pytest.approx(2 * bollard["KT_nozzle"])
    assert bollard["KT_total"] == pytest.approx(150 / (rig.rho * rig.rps**2 * rig.diameter**4))
    loads["torque_blade"] = -2
    assert measurement(rig, 0.4, loads)["10KQ"] < 0
    loads["torque_blade"] = 0
    with pytest.raises(ValueError):
        measurement(rig, 0.4, loads)


def test_mixed_rig_or_missing_point_cannot_pass():
    from dataclasses import asdict

    _, entry, _ = validation_results(ROOT)["benchmarks"]
    rig = RIGS["p4119"]
    d = rig.rho * rig.rps**2 * rig.diameter**4
    loads = dict(
        thrust_blade=0.146 * d,
        torque_blade=0.028 * d * rig.diameter,
        thrust_hub=-1,
        torque_hub=0.02,
        mean_shear_pa_blade=70.0,
    )
    record = dict(
        grid={"domain": {"rig": asdict(rig)}, "cells": 100000, "units_per_m": 1},
        version="synthetic",
        history={
            "0.833": [
                dict(
                    iteration=i,
                    solver_iteration=i + 200,
                    residual_row=[str(i + 200)] + ["1e-05"] * 6,
                    loads=loads,
                )
                for i in (100, 120, 140, 160)
            ]
        },
    )

    def score():
        return compare(entry, record, source="test", label="test", archived=False)

    result = score()
    assert result["verdict"] == "MISSING"
    assert result["evidence_status"] == "Partial run"
    assert sum(x["verdict"] == "MISSING" for x in result["points"]) == 6
    assert result["points"][3]["cfd"] == pytest.approx(0.146)
    assert result["monitor_summary"]["0.833"]["solver_first"] == 300
    last = record["history"]["0.833"][-1]
    for field, value in (
        ("solver_iteration", 359),
        ("residual_row", ["360", "0.1"]),
        ("residual_row", ["360"] + ["NaN"] * 6),
    ):
        previous = last[field]
        last[field] = value
        assert score()["points"][3]["cfd"] is None
        last[field] = previous
    for row in record["history"]["0.833"]:
        del row["solver_iteration"]
    assert score()["points"][3]["cfd"] is None
    record["grid"]["domain"]["rig"]["code"] = "ka470"
    with pytest.raises(ValueError):
        score()


@pytest.mark.parametrize(
    "wall,loose", [("blade_wall:77", True), ("blade_wall:77", False), ("hub_wall:77", True)]
)
def test_point_contact_removal_cannot_open_a_surface(tmp_path, wall, loose):
    import h5py
    from tools.propeller_check import isolated_face_zones

    # A tetrahedral shell with a separate triangle. Removing the fourth face
    # of the shell would create a hole and must always be rejected.
    sides = np.array([[1, 2, 3], [2, 3, 4], [1, 3, 4], [1, 2, 4]])
    with h5py.File(tmp_path / "case.h5", "w") as file:
        faces = file.create_group("meshes/1/faces")
        faces["zoneTopology/id"] = np.array([5, 77])
        faces["zoneTopology/name"] = np.array([("blade_wall;" + wall).encode("ascii")])
        core, extra = (sides, [[4, 5, 6]]) if loose else (sides[:-1], sides[-1:])
        for i, tri in enumerate((core, extra), 1):
            faces[f"nodes/{i}/nodes"] = np.ravel(tri)
            faces[f"nodes/{i}/nnodes"] = np.full(len(tri), 3)
    if loose and wall.startswith("blade_wall"):
        assert isolated_face_zones(tmp_path / "case.h5") == [77]
    else:
        with pytest.raises(ValueError):
            isolated_face_zones(tmp_path / "case.h5")


def test_early_stop_uses_residuals_and_signed_load_stability():
    from hullres.blade.benchmark_solver import settled

    rows = [
        dict(
            iteration=i,
            solver_iteration=i,
            loads={"thrust_blade": 100.0, "torque_blade": 4.0, "thrust_nozzle": 10.0},
            residual_row=[str(i)] + ["1e-06"] * 6,
        )
        for i in range(120, 201, 20)
    ]
    assert settled(rows)
    assert not settled(rows[:-1])
    for key in ("torque_blade", "thrust_blade", "thrust_nozzle"):
        disturbed = deepcopy(rows)
        disturbed[-1]["loads"][key] *= 1.01
        assert not settled(disturbed)
    for row in rows:
        row["loads"]["torque_blade"] = -2.0
    assert not settled(rows)
    for row in rows:
        row["loads"]["torque_blade"] = 4.0
    rows[-1]["solver_iteration"] = 199
    assert not settled(rows)
    rows[-1]["solver_iteration"] = 200
    rows[-1]["residual_row"][1] = "1e-2"
    assert not settled(rows)


def test_studio_does_not_convert_rotor_wall_to_outer_symmetry():
    from hullres.blade.cfd_openwater import _rotor_surface_label

    assert _rotor_surface_label("blade_wall-origin-outer_slip")
    assert _rotor_surface_label("blade_wall-origin-outer_slip_1")
    assert not _rotor_surface_label("origin-outer_slip")


def test_wall_statistics_weight_area_and_detect_degenerate_faces():
    from hullres.blade.benchmark_checkpoint import _wall_area, _wall

    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 2.0, 0.0]])
    faces = {"nnodes": np.array([3, 4]), "nodes": np.array([1, 2, 3, 1, 2, 4, 3])}
    centers, areas = _wall_area(vertices, faces, 1, 2)
    np.testing.assert_allclose(areas, [1.0, 2.0])
    np.testing.assert_allclose(centers[1], [0.5, 1.0, 0.0])
    stats = _wall(np.array([60.0, 0.3]), areas)
    assert stats["area_over_30_pct"] == pytest.approx(100 / 3)
    assert stats["mean"] == pytest.approx(20.2)
    assert stats["p95"] == 60
    with pytest.raises(ValueError):
        _wall_area(vertices * 0, faces, 1, 2)


def test_wall_checkpoint_requires_matching_hash_and_final_condition(tmp_path):
    import json
    from hullres.blade.benchmark_evidence import attach_checkpoint

    file = ROOT / "benchmarks/verification/p4119/run-01.json"
    data = json.loads(file.read_bytes())
    case = {"verdict": "PASS", "limitations": []}
    attach_checkpoint(case, file, data)
    assert case["checkpoint"]["j"] == "0.500"
    assert case["checkpoint"]["walls"]["blade"]["area_over_30_pct"] == pytest.approx(2.795, abs=0.001)
    assert case["checkpoint"]["imbalance_pct"] < 0.0001
    assert case["verdict"] == "REVIEW"
    for j in ("0.500", "1.100"):
        altered = tmp_path / "foo.json"
        altered.write_bytes(file.read_bytes() + (b" " if j == "0.500" else b""))
        altered.with_suffix(".walls").write_text(json.dumps({**case["checkpoint"], "j": j}), encoding="utf-8")
        output = {"verdict": "PASS", "limitations": []}
        attach_checkpoint(output, altered, data)
        assert "checkpoint" not in output
        assert output["verdict"] == "REVIEW"


def test_live_results_are_distinct_from_raw_archive_and_reference_audit():
    _, p, k = validation_results(ROOT)["benchmarks"]
    first = p["comparisons"][1]
    assert first["verdict"] == "FAIL"
    assert first["worst_error_pct"] == pytest.approx(11.32408, abs=0.001)
    assert first["checkpoint"]["walls"]["blade"]["maximum"] > 300
    assert first["monitor_summary"]["1.100"]["stable"]
    assert first["monitor_summary"]["0.500"]["residual_peak"] > 0.001
    k1 = k["comparisons"][1]
    assert k1["verdict"] == "FAIL"
    assert not k1["monitor_summary"]["0.000"]["stable"]
    assert k1["checkpoint"]["j"] == "0.400"


@pytest.mark.parametrize("j,carry,count", [(0, False, 1), (0, True, 0), (0.4, False, 0)])
def test_bollard_drops_inherited_towing_velocity(monkeypatch, j, carry, count):
    from types import SimpleNamespace
    from hullres.blade import benchmark_solver as solver

    events = []
    settings = SimpleNamespace(setup=SimpleNamespace(boundary_conditions=None))
    monkeypatch.setattr(solver, "_inlet", lambda *args: ("pressure-inlet", "inflow"))
    monkeypatch.setattr(solver, "initialize_inlet", lambda *args: events.append(args))
    solver.set_next_point(settings, RIGS["ka470"], j, carry)
    assert events == [(settings, "pressure-inlet", "inflow")] * count


def test_checkpoint_restart_is_bound_to_inspected_solver_files(tmp_path):
    from hullres.blade.benchmark_solver import restart_record
    from hullres.blade.benchmark_checkpoint import digest
    import json

    grid = {"domain": {"rig": {"code": "ka470"}}, "sha256": "test-grid"}
    run = tmp_path / "verification"
    run.with_suffix(".json").write_text(json.dumps({"grid": grid}))
    run.with_suffix(".cas.h5").write_bytes(b"case")
    run.with_suffix(".dat.h5").write_bytes(b"data")
    with pytest.raises(ValueError, match="inspect"):
        restart_record(run, grid)
    hashes = {
        key + "_sha256": digest(run.with_suffix(ext))
        for key, ext in (("history", ".json"), ("case", ".cas.h5"), ("data", ".dat.h5"))
    }
    hashes["grid_sha256"] = grid["sha256"]
    run.with_suffix(".walls").write_text(json.dumps(hashes))
    assert restart_record(run, grid)[1] == hashes
    with pytest.raises(ValueError, match="mesh"):
        restart_record(run, {**grid, "sha256": "other-grid"})
    run.with_suffix(".dat.h5").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="data"):
        restart_record(run, grid)


def test_dossier_packaging_fails_when_a_new_measurement_lacks_a_report(tmp_path):
    import json
    import shutil
    from tools.package_studio import verify_evidence

    base = tmp_path / "benchmarks"
    folder = base / "verification" / "p4119"
    folder.mkdir(parents=True)
    for name in ("run-01.json", "run-01.walls"):
        shutil.copyfile(ROOT / "benchmarks" / "verification" / "p4119" / name, folder / name)
    checkpoint = json.loads((folder / "run-01.walls").read_bytes())
    check = dict(label="Rerun 1", source="benchmarks/verification/p4119/run-01.json", checkpoint=checkpoint)
    (base / "validation_summary.json").write_text(
        json.dumps({"assessment": {"benchmarks": [{"comparisons": [check]}]}})
    )
    for ext in ("html", "pdf"):
        (base / ("validation_report." + ext)).touch()
    verify_evidence(tmp_path)
    (folder / "run-02.json").touch()
    with pytest.raises(ValueError, match="Incomplete"):
        verify_evidence(tmp_path)


def test_restarted_towing_field_is_identified_even_at_a_low_load_span():
    _, _, ka = validation_results(ROOT)["benchmarks"]
    sensitivity = ka["comparisons"][2]
    assert sensitivity["verdict"] == "FAIL"
    assert sensitivity["monitor_summary"]["0.000"]["span_pct"] < 1
    assert sensitivity["checkpoint"]["flux"]["inflow"]["mean_normal_m_s"] == pytest.approx(
        1.34333, abs=0.0001
    )
    assert any("inherited the towing flow" in note for note in sensitivity["limitations"])


def test_independent_integral_preserves_shear_sign_and_moment_axis():
    from hullres.blade.benchmark_checkpoint import blade_integral

    result = blade_integral(
        np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        np.array([5.0, 7.0]),
        np.array([[-1.0, 0.0, -2.0], [-2.0, 0.0, 1.0]]),
        np.array([0, 1]),
        dict(thrust_blade=9.0, torque_blade=3.0),
    )
    assert result["pressure_N"] == 12
    assert result["shear_N"] == -3
    assert result["thrust_by_sector_N"] == [4, 5]
    assert result["thrust_difference_N"] == result["torque_difference_Nm"] == 0


def test_light_load_second_grid_is_reported_even_when_less_accurate():
    _, case, _ = validation_results(ROOT)["benchmarks"]
    first, second = case["comparisons"][1:3]
    assert second["verdict"] == "FAIL"
    assert second["worst_error_pct"] == pytest.approx(22.92, abs=0.01)
    assert first["worst_error_pct"] < second["worst_error_pct"]
    state = second["checkpoint"]
    assert state["j"] == "1.100"
    assert state["flux"]["inflow"]["mean_normal_over_nD"] == pytest.approx(1.1)
    assert state["walls"]["blade"]["maximum"] < 5
    assert abs(state["blade_integral"]["thrust_difference_N"]) < 1e-6


def test_live_bollard_from_rest_must_be_evaluated_independently_of_carryover():
    _, _, case = validation_results(ROOT)["benchmarks"]
    inherited, cold = case["comparisons"][2:4]
    assert inherited["checkpoint"]["grid_sha256"] == cold["checkpoint"]["grid_sha256"]
    assert cold["checkpoint"]["j"] == "0.000"
    assert cold["checkpoint"]["solver_iteration"] >= 200
    assert (
        cold["checkpoint"]["flux"]["inflow"]["mean_normal_m_s"]
        < inherited["checkpoint"]["flux"]["inflow"]["mean_normal_m_s"]
    )
    assert any("fresh absolute-frame initialization" in note for note in cold["limitations"])
    assert {p["metric"] for p in cold["points"] if p["condition"] == "J = 0.00"} == {
        "KT_rotor",
        "KT_nozzle",
        "KT_total",
        "10KQ",
        "eta_BP",
    }
    assert cold["verdict"] != "PASS"
