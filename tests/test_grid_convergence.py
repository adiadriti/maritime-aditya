"""Unlicensed checks for periodic forces, three-grid analysis and restart controls."""

import math
import numpy as np
import pytest
from hullres.blade.grid_convergence import triplet
from hullres.blade.benchmark_domain import RIGS
from hullres.blade.benchmark_solver import periodic_multiplier, annulus_loads
from hullres.blade.benchmark_checkpoint import blade_integral


@pytest.mark.parametrize("p", [0.75, 1.0, 1.5, 2.0, 3.0])
def test_unequal_ratio_richardson_recovery(p):
    h = [1.5, 1.2, 1.0]
    values = [0.034 + 0.0002 * x**p for x in h]
    result = triplet(h, values)
    assert math.isclose(result["order"], p, rel_tol=1e-8)
    assert result["extrapolated"] == pytest.approx(0.034)
    assert result["gci_pct"] == pytest.approx(125 * 0.0002 / 0.0342)


@pytest.mark.parametrize("values", [[1, 2, 1.7], [1, 2, 4], [1, 1, 1], [1, 2, 0], [1, 2, 0.5]])
def test_no_gci_for_unstable_or_constant_data(values):
    assert triplet([1.6, 1.25, 1], values)["gci_pct"] is None


def test_grid_spacing_and_iteration_noise_guards():
    assert triplet([1.2, 1.1, 1.0], [1, 1.5, 1.51])["gci_pct"] is None
    assert triplet([1.6, 1.25, 1.0], [1, 1.5, 1.51], [0, 0.01, 0.01])["trend"] == "Within load variation"
    for h in ([0.8, 1.0, 2.0], [float("nan"), 1.0, 2.0], [3.0, 2.0, 0.0]):
        with pytest.raises(ValueError):
            triplet(h, [1.0, 2.0, 3.0])


def test_sector_pressure_and_shear_expand_once():
    rig = RIGS["p4119"]
    mesh = dict(
        sector_multiplier=3, sector_angle_deg=120, boundary_faces={"periodic_minus": 2, "periodic_plus": 2}
    )
    assert periodic_multiplier({"diagnostic": mesh}, rig) == 3
    for bad in (
        {"sector_multiplier": 2},
        {"sector_angle_deg": 90},
        {"boundary_faces": {"periodic_minus": 2, "periodic_plus": 3}},
    ):
        with pytest.raises(ValueError):
            periodic_multiplier({"diagnostic": {**mesh, **bad}}, rig)
    loads = annulus_loads({"thrust_blade": 6, "torque_blade": 2, "mean_shear_pa_blade": 42}, 3)
    assert loads == {"thrust_blade": 18, "torque_blade": 6, "mean_shear_pa_blade": 42}
    audit = blade_integral(
        np.array([[0.0, 1.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0]]),
        np.array([7.0]),
        np.array([[-1.0, 0.0, -2.0]]),
        np.array([0]),
        loads,
        3,
    )
    assert audit["pressure_N"] == 21 and audit["shear_N"] == -3
    assert audit["torque_difference_Nm"] == audit["thrust_difference_N"] == 0


def test_nozzle_sign_and_cylindrical_normal_velocity():
    from hullres.blade.benchmark_checkpoint import nozzle_integral, radial_diagnostics

    a = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    result = nozzle_integral(a, np.array([3.0, 1.0]), -0.5 * np.abs(a), {"thrust_nozzle": 4.0}, 4)
    assert result == dict(pressure_N=8.0, shear_N=-4.0, thrust_N=4.0, thrust_difference_N=0.0)
    annulus = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    normal = radial_diagnostics(annulus, np.ones(2), annulus, np.array([1.0, -1.0]), 15.0)
    assert normal["max_grid_normal_m_s"] == 0.0
    triangle = annulus.copy()
    triangle[1, 1] = 0.02
    other = radial_diagnostics(triangle, np.ones(2), annulus, np.zeros(2), 15.0)
    assert other["max_grid_normal_m_s"] == pytest.approx(0.6 * math.pi)


def test_sector_checkpoints_reject_inconsistent_secondary_loads():
    import json
    from pathlib import Path
    from hullres.blade.benchmark_evidence import _validate_sector_forces

    stem = Path(__file__).parents[1] / "benchmarks/verification/p4119/run-03"
    data = json.loads(stem.with_suffix(".json").read_bytes())
    details = json.loads(stem.with_suffix(".walls").read_bytes())
    for j in data["history"]:
        point = details if j == details["j"] else details["earlier_points"][j]
        _validate_sector_forces(point, j, data)
        point["blade_integral"]["torque_Nm"] *= 1.1
        with pytest.raises(ValueError, match="torque"):
            _validate_sector_forces(point, j, data)


def test_no_reported_gci_on_unsettled_or_superconvergent_loads():
    from hullres.blade.grid_convergence import screened_triplet

    h = [1.52, 1.23, 1.0]
    for p, passed in [(1.1, False), (9.5, True)]:
        result = screened_triplet(h, [0.01 * x**p + 0.1 for x in h], [0.0] * 3, passed)
        assert result["order"] == pytest.approx(p)
        assert result["gci_pct"] is result["extrapolated"] is None
        assert result["provisional_fit"]["extrapolated"] == pytest.approx(0.1)
    result = screened_triplet(h, [0.01 * x**1.5 + 0.1 for x in h], [0.0] * 3, True)
    assert result["gci_pct"] == pytest.approx(125 / 11)
