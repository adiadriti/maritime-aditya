"""Recompute the stored panel screens without running any flow solvers."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest


def test_p4119_panel_study_keeps_failed_grids_and_separates_measurement_error():
    path = Path(__file__).resolve().parents[2] / "benchmarks/verification/p4119/panels.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["model"]["include_hub"] is True
    assert report["model"]["n_rps"] == 10.
    assert report["screen"]["relative_limit"] == .05
    assert report["screen"]["kutta_limit"] == .0015
    measured = {0.5: (.285, .477), .833: (.146, .280), 1.1: (.034, .106)}
    assert [point["J"] for point in report["points"]] == list(measured)
    for point in report["points"]:
        j = point["J"]
        kt_ref, q_ref = measured[j]
        assert point["measured"] == {"KT": kt_ref, "10KQ": q_ref}
        rows = point["grids"]
        assert [(r["n_rad"], r["n_chord_half"]) for r in rows] == [(12, 16), (18, 24), (27, 36)]
        for r in rows:
            assert r["blade_panels"] == 2 * r["n_rad"] * r["n_chord_half"]
            assert r["KT"] == pytest.approx(r["KT_pressure"] + r["KT_viscous"])
            assert r["10KQ"] == pytest.approx(10 * (r["KQ_pressure"] + r["KQ_viscous"]))
            assert r["eta_0"] == pytest.approx(j * r["KT"] * 10 / (2 * math.pi * r["10KQ"]))
            assert r["KT_relative_error"] == pytest.approx(r["KT"] / kt_ref - 1)
            assert r["KQ_relative_error"] == pytest.approx(r["10KQ"] / q_ref - 1)
            assert .2 <= r["max_kutta_r_over_R"] < 1.
            assert 0. <= r["cp_min_x_over_c"] <= 1.
        pairs = point["adjacent_pairs"]
        assert len(pairs) == 2
        for pair, a, b in zip(pairs, rows[:-1], rows[1:], strict=True):
            dt = abs(a["KT"] / b["KT"] - 1)
            dq = abs(a["10KQ"] / b["10KQ"] - 1)
            assert pair["relative_change_KT"] == pytest.approx(dt)
            assert pair["relative_change_KQ"] == pytest.approx(dq)
            mismatch = max(a["max_kutta_cp_mismatch"], b["max_kutta_cp_mismatch"])
            assert pair["within_limits"] is (max(dt, dq) <= .05 and mismatch <= .0015)
        assert point["both_pairs_within_limits"] is all(p["within_limits"] for p in pairs)
        assert point["both_pairs_within_limits"] is (j == .833)
    # At high thrust the worst Kutta residual and the lowest pressure
    # originate in different parts of the blade.
    fine = report["points"][0]["grids"][-1]
    assert fine["max_kutta_cp_mismatch"] > .0015
    assert fine["max_kutta_r_over_R"] > .95
    assert fine["cp_min_r_over_R"] < .25


def test_light_load_extension_preserves_pressure_budget_and_directional_checks():
    path = Path(__file__).resolve().parents[2] / "benchmarks/verification/p4119/panels.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    base = report["points"][-1]
    extra = report["light_load_extension"]
    assert base["J"] == extra["J"] == 1.1
    assert extra["starting_grid"] == [27, 36]
    rows = base["grids"] + extra["grids"]
    assert [(r["n_rad"], r["n_chord_half"]) for r in rows[-2:]] == [(32, 44), (36, 48)]
    for row, loads in zip(rows, extra["pressure_breakdown"], strict=True):
        assert (row["n_rad"], row["n_chord_half"]) == (loads["n_rad"], loads["n_chord_half"])
        assert loads["raw_KT"] + loads["rotation_KT"] + row["KT_viscous"] == pytest.approx(row["KT"])
        assert loads["raw_10KQ"] + loads["rotation_10KQ"] + 10 * row["KQ_viscous"] == pytest.approx(row["10KQ"])
        assert loads["raw_first_2pct_KT"] < 0.
    for pair, a, b in zip(extra["adjacent_pairs"], rows[-3:-1], rows[-2:], strict=True):
        assert pair["relative_change_KT"] == pytest.approx(abs(a["KT"] / b["KT"] - 1))
        assert pair["relative_change_KQ"] == pytest.approx(abs(a["10KQ"] / b["10KQ"] - 1))
        assert max(a["max_kutta_cp_mismatch"], b["max_kutta_cp_mismatch"]) <= .0015
        assert max(pair["relative_change_KT"], pair["relative_change_KQ"]) < .05
        assert pair["within_limits"]
    assert extra["both_pairs_within_limits"] and not base["both_pairs_within_limits"]
    assert min(rows[-1]["KT_relative_error"], rows[-1]["KQ_relative_error"]) > .05
    controls = {(r["n_rad"], r["n_chord_half"]): r for r in extra["single_axis_controls"]}
    for key in ("KT", "10KQ"):
        assert controls[36, 36][key] < rows[-3][key] < rows[-1][key] < controls[27, 48][key]
