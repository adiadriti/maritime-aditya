"""Analytic clipping and offline structured-sector checkpoint tests."""

import json
import math

import h5py
import numpy as np
import pytest

from hullres.blade.blade_bands import BAND_LIMITS, inspect_blade_bands, radial_breakdown


D = 0.3048
R = D / 2
ANGLE = math.pi / 6
SCALE = dict(diameter=D, copies=3, rho=998.2, rps=10.0)
AREA = 0.5 * math.sin(2 * ANGLE) * R**2 * (1 - 0.2**2)
ARM = (2 / 3) * R * math.cos(ANGLE) * (1 - 0.2**3) / (1 - 0.2**2)
PRESSURE = 500.0
SHEAR = np.array([-0.05, 0.0, -0.08])


def _trapezoid():
    # At the four vertices the actual radius varies from .2R to R. The
    # interpolated radial coordinate is exactly y / (R cos(ANGLE)).
    return np.array(
        [
            [0.0, r * R * math.cos(ANGLE), sign * r * R * math.sin(ANGLE)]
            for r, sign in ((0.2, -1), (1.0, -1), (1.0, 1), (0.2, 1))
        ]
    )


@pytest.mark.parametrize("split", [False, True])
def test_area_and_first_moment_are_conserved_across_all_radial_cuts(split):
    points = _trapezoid()
    if split:
        points = points[[0, 1, 2, 0, 2, 3]]
        counts = np.array([3, 3])
        shear = SHEAR * np.array([[5 / 6], [1 / 6]])
    else:
        counts = np.array([4])
        shear = SHEAR[None, :]
    result = radial_breakdown(points, counts, np.full(len(counts), PRESSURE), shear, **SCALE)
    assert result["area_m2"] == pytest.approx(3 * AREA)
    assert result["thrust_N"] == pytest.approx(3 * (PRESSURE * AREA + SHEAR[0]))
    assert result["torque_Nm"] == pytest.approx(-3 * SHEAR[2] * ARM)
    assert len(result["bands"]) == len(BAND_LIMITS) - 1
    for row, a, b in zip(result["bands"], BAND_LIMITS[:-1], BAND_LIMITS[1:], strict=True):
        area_fraction = (b**2 - a**2) / (1 - 0.2**2)
        moment_fraction = (b**3 - a**3) / (1 - 0.2**3)
        assert row["area_m2"] == pytest.approx(3 * AREA * area_fraction)
        assert row["pressure_N"] == pytest.approx(3 * PRESSURE * AREA * area_fraction)
        assert row["shear_N"] == pytest.approx(3 * SHEAR[0] * area_fraction)
        assert row["pressure_Nm"] == pytest.approx(0.0)
        assert row["shear_Nm"] == pytest.approx(-3 * SHEAR[2] * ARM * moment_fraction)
        assert row["KT"] == pytest.approx(row["KT_pressure"] + row["KT_shear"])
        assert row["10KQ"] == pytest.approx(row["10KQ_pressure"] + row["10KQ_shear"])
    for key in (
        "area_m2",
        "pressure_N",
        "shear_N",
        "thrust_N",
        "pressure_Nm",
        "shear_Nm",
        "torque_Nm",
        "KT",
        "10KQ",
    ):
        assert math.fsum(b[key] for b in result["bands"]) == pytest.approx(result[key], abs=1.0e-12)


def test_warped_quad_uses_the_area_weighted_fan_for_the_pressure_moment():
    v = _trapezoid()
    v[2, 0] = 0.02
    mean = v.mean(axis=0)
    area_vector = np.zeros(3)
    first_moment = np.zeros(3)
    surface = 0.0
    for i in range(4):
        a, b = v[i - 1], v[i]
        normal = 0.5 * np.cross(a - mean, b - mean)
        area_vector += normal
        surface += np.linalg.norm(normal)
        first_moment += np.linalg.norm(normal) * (a + b + mean) / 3
    expected = -3 * PRESSURE * np.cross(first_moment / surface, area_vector)[0]
    approximate = -3 * PRESSURE * np.cross(mean, area_vector)[0]
    assert abs(expected - approximate) > 1.0e-4
    row = radial_breakdown(v, np.array([4]), np.array([PRESSURE]), np.zeros((1, 3)), **SCALE)
    assert row["pressure_Nm"] == pytest.approx(expected)
    assert row["torque_Nm"] == pytest.approx(expected)


@pytest.fixture
def checkpoint(tmp_path):
    stem = tmp_path / "structured"
    with h5py.File(stem.with_suffix(".cas.h5"), "w") as case:
        nodes = case.create_dataset("meshes/1/nodes/coords/1", data=_trapezoid())
        nodes.attrs["minId"] = 1
        faces = case.create_group("meshes/1/faces/nodes/1")
        faces.attrs["minId"] = 1
        faces["nnodes"] = [3, 4]
        faces["nodes"] = [1, 2, 3, 1, 2, 3, 4]
        zones = case.create_group("meshes/1/faces/zoneTopology")
        zones["name"] = [b"interior;blade_wall"]
        zones["minId"] = [1, 2]
        zones["maxId"] = [1, 2]
    with h5py.File(stem.with_suffix(".dat.h5"), "w") as data:
        data["results/residuals/phase-1/continuity/iterations"] = [19, 20]
        for name, values, low in (("SV_P", [123.0, PRESSURE], 1), ("SV_WALL_SHEAR", [SHEAR], 2)):
            dataset = data.create_dataset(f"results/1/phase-1/faces/{name}/1", data=values)
            dataset.attrs["minId"], dataset.attrs["maxId"] = low, 2
    rig = dict(code="p4119", diameter=D, rho=SCALE["rho"], rps=SCALE["rps"], blades=3)
    diag = dict(
        study="p4119-structured",
        sector_multiplier=3,
        rotation_axis=[-1, 0, 0],
        sector_angle_deg=120.0,
        origin_m=[0, 0, 0],
        D_m=D,
        sha256="abc",
        structured=dict(triangles=0, quad_panels=1),
        boundary_faces=dict(blade_wall=1),
    )
    t = PRESSURE * AREA + SHEAR[0]
    q = -SHEAR[2] * ARM
    denom = rig["rho"] * rig["rps"] ** 2 * D**4
    sample = dict(
        solver_iteration=20,
        loads=dict(thrust_blade=3 * t, torque_blade=3 * q),
        local_loads=dict(thrust_blade=t, torque_blade=q),
        KT=3 * t / denom,
        **{"10KQ": 30 * q / (denom * D)},
    )
    grid = dict(domain=dict(rig=rig), sha256="abc", diagnostic=diag)
    history = dict(grid=grid, sector_multiplier=3, load_basis="full annulus", history={"1.100": [sample]})
    stem.with_suffix(".json").write_text(json.dumps(history), encoding="utf-8")
    return stem


def test_offline_reader_uses_signed_face_fields_and_rejects_stale_reports(checkpoint):
    before = {p: p.read_bytes() for p in checkpoint.parent.iterdir()}
    record = inspect_blade_bands(checkpoint)
    assert record["sector_multiplier"] == 3
    assert record["j"] == "1.100" and record["solver_iteration"] == 20
    assert abs(record["thrust_difference_N"]) < 1e-12
    assert abs(record["torque_difference_Nm"]) < 1e-12
    assert inspect_blade_bands(checkpoint, checkpoint=record) == record
    json.dumps(record, allow_nan=False)
    with pytest.raises(ValueError, match="Wall report"):
        inspect_blade_bands(checkpoint, checkpoint=dict(record, data_sha256="wrong"))
    with pytest.raises(ValueError, match="Independent blade integral"):
        inspect_blade_bands(checkpoint, checkpoint=dict(record, blade_integral={"pressure_N": 0.0}))
    assert {p: p.read_bytes() for p in checkpoint.parent.iterdir()} == before


@pytest.mark.parametrize("bad", ["sector", "study", "iteration", "thrust", "torque", "KT", "10KQ"])
def test_only_matching_structured_model_and_final_monitors_are_accepted(checkpoint, bad):
    path = checkpoint.with_suffix(".json")
    history = json.loads(path.read_text(encoding="utf-8"))
    sample = history["history"]["1.100"][-1]
    if bad == "sector":
        history["sector_multiplier"] = 1
    elif bad == "study":
        history["grid"]["diagnostic"]["study"] = "p4119-legacy"
    elif bad == "iteration":
        sample["solver_iteration"] += 1
    elif bad in ("KT", "10KQ"):
        sample[bad] *= 10.0
    else:
        sample["local_loads"][bad + "_blade"] *= 3.0
    path.write_text(json.dumps(history), encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_blade_bands(checkpoint)
