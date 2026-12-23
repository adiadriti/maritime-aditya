"""Regression tests for imported geometry, measured performance and shaft ratings."""
import math

import numpy as np
import pytest

from hullres import powering, propeller as pr
from hullres.blade import client_propeller as client, design_checks, spec, wake_scaling


def _geometry(source="openwater_csv:vendor.csv"):
    geom = client.build_geometry_from_specs(Z=4, D_m=3.0, P_D_07=1, AE_A0=.58, hub_ratio=.18)
    geom.metadata["import_source"] = source
    return geom


def _spec(rpm=None):
    return spec.BladeDesignSpec(n_propellers=2, conditions=[
        spec.OperatingCondition(thrust_req_N=120_000, ship_speed_ms=8, wake_fraction_eff=.25, shaft_rpm=rpm),
    ])


def _measured():
    return pr.OpenWater(
        [0, .3, .6, .9, 1.2], [.4, .34, .210000098, .1, -.1],
        [.061, .052, .038000002, .02, -.01], source="table vendor.csv",
    )


def _wake():
    return wake_scaling.WakeField3D.twin_screw_parametric(w_mean=.25, hub_ratio=.18, n_radial=14, hand="right")


@pytest.mark.parametrize(("z", "ae", "foil"), [(3, .45, "bseries"), (4, .58, "bseries"), (6, .85, "kaplan")])
def test_drawing_box_geometry_preserves_declared_particulars(z, ae, foil):
    geom = client.build_geometry_from_specs(Z=z, D_m=3, P_D_07=1.08, AE_A0=ae, skew_tip_deg=18, foil_family=foil)
    assert geom.expanded_area_ratio == pytest.approx(ae)
    assert geom.pitch_07_over_D == pytest.approx(1.08)
    assert geom.skew_tip_deg == pytest.approx(18)


def test_twin_shaft_measured_rating_and_failure_of_checks(monkeypatch, tmp_path):
    geom, inputs, curve = _geometry(), _spec(), _measured()
    original_hash = design_checks.compute_geometry_immutable_sha256(geom)
    inputs.primary_condition.eta_R = .96

    def missing_checks(*args, **kwargs):
        raise RuntimeError("simulated unavailable checks")

    monkeypatch.setattr(design_checks, "evaluate_design_checks", missing_checks)
    result = client.evaluate_fixed_blade_geometry(
        geom, inputs, custom_openwater=curve, write_dossier=False, export_cad=False,
    )
    assert inputs.primary_condition.shaft_rpm is None
    assert design_checks.compute_geometry_immutable_sha256(geom) == original_hash
    assert not result.converged and not result.candidates[0]["feasible"]
    assert not result.design_checks["hard_gates_passed"]
    assert "design_checks_unavailable" in result.bottleneck_gates
    assert any("simulated unavailable checks" in w for w in result.warnings)
    rating = result.bem3d_steady["rating"]
    assert rating["matched"] and rating["estimated_geometry"]
    assert rating["source"] == "measured_table"
    assert rating["geometry_source"] == "openwater_csv:vendor.csv"
    assert rating["thrust_N"] == pytest.approx(120_000)
    assert rating["engine"]["status"] == "unavailable"
    n = rating["rpm"] / 60
    q = inputs.primary_condition.rho * n**2 * geom.D_m**5 * curve.kq(rating["J"]) / .96
    assert rating["torque_Nm"] == pytest.approx(q)
    assert rating["delivered_power_W"] == pytest.approx(2 * math.pi * n * q)
    assert result.bem3d_steady["P_D_W"] == pytest.approx(2 * math.pi * n * q)
    assert result.bem3d_steady["geometry_prediction"]["KT"] != pytest.approx(rating["KT"])
    assert result.strength["fem_load_source"] == "bem_geometry"

    archived = spec.BladeDesignResult.from_dict(result.as_dict())
    original = client.measured_curve_from_result(archived)
    assert original.measured and original.source == curve.source
    cfg = {}
    # A CFD comparison must not overwrite measured data, including negative tail
    # coefficients or extra decimal places from the vendor.
    archived.cfd_openwater = {"KT_rans": .4, "KQ_rans": .06}
    pr.inject_synthesized_blade_into_cfg(cfg, archived, out_dir=tmp_path)
    ow = cfg["propeller"]["open_water"]
    assert ow["measured"] and ow["curve_source"] == curve.source
    for recovered in (original, pr.curve_from_cfg(cfg), pr.read_table(ow["file"]), powering.disk_curve(ow, {})):
        np.testing.assert_array_equal(recovered.J, curve.J)
        np.testing.assert_array_equal(recovered.KT, curve.KT)
        np.testing.assert_array_equal(recovered.KQ, curve.KQ)
    archived.lifting_line.pop("open_water_curve")
    archived.bem3d_steady.pop("open_water_curve")
    with pytest.raises(ValueError, match="measured open-water data missing"):
        client.measured_curve_from_result(archived)


def test_fixed_rpm_reports_actual_mismatch_and_engine_speed():
    inputs = _spec(160)
    inputs.engine = spec.EngineEnvelope(P_mcr_W=1e6, rpm_mcr=300, gear_ratio=2)
    _, rating = client._rate_operating_point(_geometry(), inputs, _wake(), _measured())
    assert rating["rpm"] == 160 and rating["fixed_rpm"]
    assert rating["thrust_required_N"] == 120_000
    assert not rating["matched"] and rating["thrust_error_pct"] < -1.5
    assert rating["engine"]["status"] == "outside_envelope"
    assert rating["engine"]["engine_rpm"] == 320
    inputs.engine = spec.EngineEnvelope(P_mcr_W=3e6, rpm_mcr=320, gear_ratio=2)
    assert client._engine_rating(inputs, 160, 1e6)["status"] == "within_envelope"


def test_twin_shaft_bem_equilibrium_uses_the_full_per_shaft_target():
    _, rating = client._rate_operating_point(_geometry("specs"), _spec(), _wake())
    assert rating["source"] == "bem" and rating["matched"]
    assert rating["thrust_N"] == pytest.approx(120_000, rel=.001)
    assert rating["bem_panel_sensitivity"]["fine"]["n_rad"] > rating["bem_panel_sensitivity"]["coarse"]["n_rad"]


def test_measured_domain_and_bollard():
    curve = _measured()
    n = pr.measured_n_for_thrust(120_000, 0, 3, 1025, curve)
    assert pr.thrust_for(n, 0, 3, 1025, curve)[0] == pytest.approx(120_000)
    curve = pr.OpenWater([.2, .4, .6], [.32, .24, .16], [.06, .04, .03], measured=True)
    with pytest.raises(ValueError, match="outside"):
        pr.n_for_thrust(120_000, 0, 3, 1025, curve)
    with pytest.raises(ValueError, match="outside"):
        pr.n_for_thrust(1, 6, 3, 1025, curve)
    with pytest.raises(ValueError, match="outside"):
        client._rate_operating_point(_geometry(), _spec(40), _wake(), curve)
    with pytest.raises(ValueError, match="required"):
        client._rate_operating_point(_geometry(), _spec(), _wake())
    with pytest.raises(ValueError, match="positive"):
        client._rate_operating_point(_geometry(), _spec(-50), _wake(), curve)
    with pytest.raises(ValueError, match="multiple"):
        # KT(J) crosses the target KT = J² on three segments.
        folded = pr.OpenWater([0, .3, .5, .7], [.08, .03, .35, .30], [.05] * 4)
        pr.measured_n_for_thrust(1, 1, 1, 1, folded)


def test_invalid_curve_data_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        pr.OpenWater([.2, .4, np.nan], [.3, .2, .1], [.05, .04, .03])
    with pytest.raises(ValueError, match="matching"):
        pr.OpenWater([.2, .4, .6], [.3, .2], [.05, .04, .03])
    with pytest.raises(ValueError, match="missing"):
        pr.curve_from_cfg({"propeller": {"open_water": {"source": "synthesized_blade", "measured": True}}})
