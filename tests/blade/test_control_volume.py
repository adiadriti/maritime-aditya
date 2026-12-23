"""Independent momentum diagnostics and immutable archival identity."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from hullres.blade import control_volume as cv

ROOT = Path(__file__).resolve().parents[2]


def test_wall_force_units_and_torque_direction():
    x = np.array([[0.0, 1.0, 2.0]])
    area = np.array([[2.0, 3.0, 4.0]])
    pressure = np.array([5.0])
    shear = np.array([[-1.0, 4.0, 1.0]])
    row = cv._load(x, area, pressure, shear)
    # Full force is three copies of (9,19,21). Shaft points toward -X.
    assert row["pressure_N"] == 30.0
    assert row["shear_N"] == -3.0
    assert row["moment_Nm"] == 51.0


def test_convection_keeps_backflow_and_exposes_continuity_term():
    q = cv._convection(np.array([2.0, -1.0]), np.array([4.0, -1.0]), np.array([0.5, 3.0]))
    assert q["convection_N"] == 27.0
    assert q["angular_Nm"] == -6.0
    assert q["convection_N"] - q["excess_N"] == pytest.approx(cv.SPEED * q["mass_kg_s"])


def seam():
    z = np.sqrt(3.0) / 2
    x = np.array([[0.0, -z, 0.5], [1.0, -z, 0.5]])
    a = np.array([[0.0, 0.5, z], [0.0, 0.5, z]])
    p = np.array([1.0, 3.0])
    u = np.array([2.0, 4.0])
    m = np.array([5.0, 8.0])
    minus = x, a, p, u, m, np.ones(2)
    plus = (
        x[::-1] * [1, -1, 1],
        a[::-1] * [1, -1, 1],
        p[::-1].copy(),
        u[::-1].copy(),
        m[::-1].copy(),
        np.zeros(2),
    )
    return minus, plus


def test_rigid_periodic_pairs_do_not_use_row_order():
    result = cv._periodic(*seam())
    assert result["pairs"] == 2
    assert result["angular_Nm"] == result["convection_N"] == 0.0


@pytest.mark.parametrize("index", range(6))
def test_broken_periodic_mapping_fails(index):
    minus, plus = seam()
    plus[index][0] += 1.0
    with pytest.raises(ValueError):
        cv._periodic(minus, plus)


def test_archived_values_and_distinct_sources():
    rows = cv.load_archive(ROOT)["levels"]
    for key in cv.IDENTITY:
        assert len({r[key] for r in rows}) == 3
    sums = [r["sums"] for r in rows]
    assert [r["axial_difference_N"] for r in sums] == pytest.approx(
        [0.02470903, 0.04879961, 0.00864286], abs=1e-8
    )
    assert [r["angular_difference_Nm"] for r in sums] == pytest.approx(
        [-2.60204561, -1.15289049, -0.20991410], abs=1e-8
    )
    for row in rows:
        assert row["sums"]["wall_N"] == pytest.approx(row["blade_N"] + row["hub_N"])
        assert row["sums"]["excess_difference_N"] - row["sums"]["axial_difference_N"] == pytest.approx(
            row["sums"]["continuity_N"], abs=1e-9
        )
    text = cv.control_volume_markdown(ROOT)
    assert "4.4588" in text and "0.00864" in text and cv.ARCHIVE_SHA256 in text


def test_bad_wall_or_pressure_area_cannot_match_monitors():
    row = cv.load_archive(ROOT)["levels"][0]
    zones = deepcopy(row["zones"])
    zones["hub_wall"]["pressure_N"] += 0.5
    with pytest.raises(ValueError, match="hub thrust"):
        cv._row(ROOT, "coarse", zones, row["periodic"])
    zones["outflow"]["area_x_m2"] += 1.0
    with pytest.raises(ValueError, match="pressure cancellation"):
        cv._sums(zones, row["periodic"])


def test_missing_or_changed_archive_cannot_supply_evidence(tmp_path):
    assert "unavailable" in cv.control_volume_markdown(tmp_path)
    path = tmp_path / "docs/control-volume.json"
    path.parent.mkdir()
    path.write_bytes((ROOT / "docs/control-volume.json").read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        cv.load_archive(tmp_path)
    assert "0.00864" not in cv.control_volume_markdown(tmp_path)
