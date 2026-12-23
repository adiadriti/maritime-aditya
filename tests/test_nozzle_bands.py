"""Offline 19A load and normal grid-velocity checks. No Fluent session."""

import json
import math

import numpy as np
import pytest

from hullres.blade.benchmark_checkpoint import _wall_area, nozzle_bands, nozzle_integral


def test_decile_ownership_includes_endpoints_and_applies_sector_factor_once():
    # D = 2 m and L = 1 m, with faces exactly on the band boundaries.
    x = np.linspace(-0.5, 0.5, 11)
    centers = np.column_stack((x, x * 0.0, x * 0.0 + 1.0))
    vectors = np.zeros_like(centers)
    vectors[:, 0] = np.where(np.arange(11) % 2, 1.0, -1.0) * 0.5
    areas = np.linalg.norm(vectors, axis=1)
    pressure = np.arange(11.0) + 1
    shear = np.zeros_like(centers)
    shear[:, 0] = -0.25
    report = nozzle_bands(centers, areas, vectors, pressure, shear, 2.0, 15.0, 4)
    integral = nozzle_integral(vectors, pressure, shear, {"thrust_nozzle": 0.0}, 4)
    bands = report["bands"]
    assert [b["faces"] for b in bands] == [1] * 9 + [2]
    assert bands[0]["start_x_over_L"] == 0.0 and bands[-1]["end_x_over_L"] == 1.0
    assert bands[0]["pressure_N"] == -2.0 and bands[0]["shear_N"] == -1.0
    assert report["area_m2"] == pytest.approx(4 * areas.sum())
    for key in ("pressure_N", "shear_N", "thrust_N"):
        assert sum(b[key] for b in bands) == pytest.approx(integral[key])
        assert report[key] == pytest.approx(integral[key])
    assert report["rms_grid_normal_m_s"] == 0.0
    assert report["positive_minus_negative_grid_pressure_Pa"] is None
    json.dumps(report, allow_nan=False)


def test_rotating_frame_projection_for_two_triangles_and_a_centered_quad():
    # Same planar patch in both cases. The diagonally split triangles see
    # equal and opposite signed normal speeds at the two face centers.
    coords = np.array([[-0.48, -0.3, 1.0], [-0.48, 0.3, 1.0], [-0.44, 0.3, 1.04], [-0.44, -0.3, 1.04]])

    def evaluate(sizes, nodes, pressures):
        faces = {"nnodes": np.array(sizes), "nodes": np.array(nodes)}
        c, a, v = _wall_area(coords, faces, 1, len(sizes), vectors=True)
        return nozzle_bands(c, a, v, np.array(pressures), np.zeros_like(c), 2.0, 1.0, 1)

    split = evaluate([3, 3], [1, 2, 3, 1, 3, 4], [300.0, 100.0])
    quad = evaluate([4], [1, 2, 3, 4], [200.0])
    assert split["pressure_N"] == pytest.approx(quad["pressure_N"])
    assert split["max_grid_normal_m_s"] == pytest.approx(2 * math.pi * 0.1 / math.sqrt(2))
    assert split["rms_grid_normal_m_s"] == pytest.approx(split["max_grid_normal_m_s"])
    assert split["bands"][0]["positive_minus_negative_grid_pressure_Pa"] == pytest.approx(200.0)
    assert quad["max_grid_normal_m_s"] < 1.0e-12
    assert quad["bands"][0]["positive_minus_negative_grid_pressure_Pa"] is None
    assert quad["bands"][1]["faces"] == 0 and quad["bands"][1]["rms_grid_normal_m_s"] is None


def test_incompatible_nozzle_location_and_missing_pressure_are_rejected():
    point = np.array([[0.07, 0.0, 0.121]])
    vector = np.array([[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="19A nozzle"):
        nozzle_bands(point, np.ones(1), vector, np.ones(1), vector, 0.24, 15.0, 4)
    with pytest.raises(ValueError, match="Invalid nozzle"):
        nozzle_bands(point, np.ones(1), vector, np.array([np.nan]), vector, 0.24, 15.0, 4)
