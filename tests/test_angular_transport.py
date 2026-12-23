"""Offline checks for the -X, outward-signed convective transport audit."""

import json

import h5py
import numpy as np
import pytest

from hullres.blade.angular_transport import _plane, inspect_transport


@pytest.fixture
def checkpoint(tmp_path):
    stem = tmp_path / "snapshot"
    diameter, rho, rps = 0.3048, 998.2, 10
    radius = 5 * diameter
    speed = 1.1 * rps * diameter
    half_height = np.sqrt(3.0) * radius / 2
    yz = [[0, 0], [half_height, radius / 2], [0, radius], [-half_height, radius / 2]]
    xyz = np.array([[x * diameter, y, z] for x in (-4, 8) for y, z in yz])
    faces = [[1, 2, 3], [1, 3, 4], [5, 7, 6], [5, 8, 7], [2, 6, 7, 3], [3, 7, 8, 4]]
    centers = np.array([xyz[np.array(nodes) - 1].mean(0) for nodes in faces])
    area = half_height * radius / 2
    mass = speed * rho * area
    diagnostic = dict(
        study="p4119-structured",
        D_m=diameter,
        units_per_m=1,
        sha256="a" * 64,
        nodes=len(xyz),
        faces=len(faces),
        sector_multiplier=3,
        sector_angle_deg=120,
        boundary_faces=dict(inflow=2, outflow=2, outer_slip=2),
        rotation_axis=[-1, 0, 0],
        origin_m=[0, 0, 0],
        radius_m=radius,
        x_inlet_m=-4 * diameter,
        x_outlet_m=8 * diameter,
    )
    rig = dict(code="p4119", blades=3, diameter=diameter, rps=rps, rho=rho)
    run = dict(
        grid=dict(sha256="a" * 64, diagnostic=diagnostic, domain=dict(rig=rig)),
        sector_multiplier=3,
        history={"1.100": [{"solver_iteration": 720}]},
        radial_boundary="symmetry",
        load_basis="full annulus",
        numerical_methods=dict(expert=dict(velocity_formulation="absolute")),
    )
    stem.with_suffix(".json").write_text(json.dumps(run), encoding="utf8")
    with h5py.File(stem.with_suffix(".cas.h5"), "w") as h:
        mesh = h.create_group("meshes/1")
        mesh["nodes/coords/1"] = xyz
        mesh["nodes/coords/1"].attrs["minId"] = 1
        mesh["faces/nodes/1/nnodes"] = [len(f) for f in faces]
        mesh["faces/nodes/1/nodes"] = np.concatenate(faces)
        mesh["faces/nodes/1"].attrs["minId"] = 1
        mesh["faces/zoneTopology/name"] = [b"inflow;outflow;outer_slip"]
        mesh["faces/zoneTopology/minId"] = [1, 3, 5]
        mesh["faces/zoneTopology/maxId"] = [2, 4, 6]
    with h5py.File(stem.with_suffix(".dat.h5"), "w") as h:
        h["settings/Data Variables"] = [b"(autosave/solution-points ((720 (unsteady? . #f))))"]
        fields = h.create_group("results/1/phase-1/faces")
        omega = np.array([0.0, 0.0, 2.0, 2.0, -3.0, -3.0])
        for key, values in {
            "SV_FLUX": mass * np.array([-1.0, -1.0, 1.0, 1.0, 0.0, 0.0]),
            "SV_U": np.full(6, speed),
            "SV_V": omega * centers[:, 2],
            "SV_W": -omega * centers[:, 1],
        }.items():
            field = fields.create_dataset(key + "/1", data=values)
            field.attrs.update(minId=1, maxId=len(values))
    return stem, radius, mass


def test_axial_transport_integrates_full_sector_and_preserves_absolute_sign(checkpoint):
    stem, radius, mass = checkpoint
    result = inspect_transport(stem)
    assert result["inflow"]["mass_flow_kg_s"] == pytest.approx(-6 * mass)
    assert result["inflow"]["angular_momentum_flux_Nm"] == 0
    assert result["outflow"]["angular_momentum_flux_Nm"] == pytest.approx(6 * mass * 2 * radius**2 / 3)
    assert result["net_angular_momentum_flux_Nm"] == result["outflow"]["angular_momentum_flux_Nm"]
    annulus = result["outflow"]["outer_annulus"]
    assert annulus["area_mean_tangential_velocity_m_s"] == pytest.approx(2 * radius / np.sqrt(3.0))
    assert result["outer_slip_profile"][0]["area_mean_tangential_velocity_m_s"] < 0
    assert len(result["case_sha256"]) == 64
    json.dumps(result, allow_nan=False)


def test_backflow_keeps_signed_moment_and_distinguishes_speed_from_velocity():
    # Unit diameter. The first face is inside 2D. The final face carries backflow.
    plane = _plane(
        np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 3.0, 0.0]]),
        np.ones(3),
        np.tile([-1.0, 0.0, 0.0], (3, 1)),
        np.array([[4.0, 1.0, 0.0], [2.0, 2.0, 0.0], [-1.0, 0.0, 2.0]]),
        np.array([4.0, 2.0, -1.0]),
        inlet=False,
        rho=1.0,
        diameter=1.0,
        copies=3,
    )
    assert plane["angular_momentum_flux_Nm"] == 3 * (4 + 8 + 6)
    assert plane["outer_annulus"]["angular_momentum_flux_Nm"] == 3 * (8 + 6)
    assert plane["outer_annulus"]["area_mean_tangential_velocity_m_s"] == 0
    assert plane["outer_annulus"]["area_mean_tangential_speed_m_s"] == 2


def test_checkpoint_identity_and_mass_cross_check(checkpoint):
    stem, _, mass = checkpoint
    result = inspect_transport(stem)
    result["flux"] = dict(inflow=dict(net_kg_s=-2 * mass), outflow=dict(net_kg_s=2 * mass))
    inspect_transport(stem, checkpoint=result)
    with pytest.raises(ValueError, match="identity"):
        inspect_transport(stem, checkpoint=dict(result, case_sha256="wrong"))
    result["flux"]["inflow"]["net_kg_s"] *= 3
    with pytest.raises(ValueError, match="Mass flow"):
        inspect_transport(stem, checkpoint=result)


@pytest.mark.parametrize("error", ["relative", "wrong_axis", "wrong_scale", "stale", "nan", "bad_sign"])
def test_invalid_frame_geometry_iteration_or_field_is_rejected(checkpoint, error):
    stem, _, _ = checkpoint
    history = stem.with_suffix(".json")
    run = json.loads(history.read_text(encoding="utf8"))
    if error == "relative":
        run["numerical_methods"]["expert"]["velocity_formulation"] = "relative"
    elif error == "wrong_axis":
        run["grid"]["diagnostic"]["rotation_axis"] = [1, 0, 0]
    elif error == "wrong_scale":
        with h5py.File(stem.with_suffix(".cas.h5"), "r+") as h:
            h["meshes/1/nodes/coords/1"][:] *= 1000
    elif error == "stale":
        run["history"]["1.100"][0]["solver_iteration"] = 100
    else:
        with h5py.File(stem.with_suffix(".dat.h5"), "r+") as h:
            fields = h["results/1/phase-1/faces"]
            if error == "nan":
                fields["SV_V/1"][2] = np.nan
            else:
                fields["SV_FLUX/1"][:] *= -1
    history.write_text(json.dumps(run), encoding="utf8")
    with pytest.raises(ValueError):
        inspect_transport(stem)


def test_restart_uses_last_saved_point_and_actual_residual_counter(checkpoint):
    stem, _, _ = checkpoint
    with h5py.File(stem.with_suffix(".dat.h5"), "r+") as h:
        del h["settings/Data Variables"]
        h["settings/Data Variables"] = [
            b"(autosave/solution-points ((500 (unsteady? . #f)) (720 (unsteady? . #f))))"
        ]
        h["results/residuals/phase-1/continuity/iterations"] = [719, 720]
    assert inspect_transport(stem)["solver_iteration"] == 720
    with h5py.File(stem.with_suffix(".dat.h5"), "r+") as h:
        h["results/residuals/phase-1/continuity/iterations"][-1] = 750
    with pytest.raises(ValueError, match="residual iteration"):
        inspect_transport(stem)
