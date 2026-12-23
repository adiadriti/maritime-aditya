"""Phase 5 screening checks. Solver and CAD entry points are mocked in live-mode tests."""

from __future__ import annotations

import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hullres import exploration as ex
from hullres.blade import multifidelity as mf
from hullres.blade.spec import BladeDesignSpec, MultiFidelitySpec, OperatingCondition
from hullres_api.job_control import PreflightError
from hullres_api.session import StudioSession


def _study(fn, **limits):
    study = ex.run_experiment("rating", "adaptive", 60, 18, [0, 0], [1, 1], fn, **limits)
    study.update(
        request={"kind": "rating", "lower": [0, 0], "upper": [1, 1]},
        fingerprint="local",
        axes=ex.STUDIES["rating"],
    )
    return study


def test_responses_held_out_before_adaptive_trials_and_calibration():
    def evaluate(a, b):
        return (3 + a + b**2, b, {}, [])

    study = _study(evaluate, secondary_min=0.3)
    json.dumps(study, allow_nan=False)
    gp = study["gp"]
    assert (gp["fit"], gp["calibration"], gp["holdout"]) == (42, 10, 8)
    points = study["rows"]
    assert all(r["role"] == "fit" for r in points[40:])
    protected = {(r["a"], r["b"]) for r in points if r["role"] != "fit"}

    def changed(a, b):
        if (a, b) in protected:
            return (1e6, 1e5, {}, [])
        return evaluate(a, b)

    other = _study(changed, secondary_min=0.3)
    assert [(p["a"], p["b"]) for p in points] == [(p["a"], p["b"]) for p in other["rows"]]
    assert study["advice"]["next"] == other["advice"]["next"]
    assert other["gp"]["prediction_enabled"] is False
    with pytest.raises(ValueError, match="Holdout"):
        ex.interpolate(other, 0.5, 0.5)

    def data(role):
        records = [p for p in points if p["role"] == role]
        return np.array([(p["a"], p["b"]) for p in records]), np.array([p["y"] for p in records])

    model = ex.GaussianProcess(*data("fit"))
    x, y = data("calibration")
    mean, sd = model.predict(x)
    factor = max(1.6448536269514722, np.sort(abs(y - mean) / sd)[math.ceil(0.9 * (len(y) + 1)) - 1])
    assert gp["interval_factor"] == pytest.approx(factor)
    x, y = data("holdout")
    mean, sd = model.predict(x)
    assert gp["coverage"] == pytest.approx(np.mean(abs(y - mean) <= factor * sd))
    result = ex.interpolate(study, 0.5, 0.5)
    assert result["calibrated"] and result["level"] == 0.90
    assert result["upper"] - result["lower"] == pytest.approx(2 * factor * result["sigma"])
    with pytest.raises(ValueError, match="convex hull"):
        ex.interpolate(study, 0, 0)
    points[0].pop("role")
    with pytest.raises(ValueError, match="Regenerate"):
        ex.interpolate(study, 0.5, 0.5)


def test_recommendations_use_only_evaluated_eligible_trials():
    def trial(a, b):
        if a < 0.05:
            raise ValueError("no solution")
        return a, b, {}, ["unsupported"] if a < 0.25 else []

    study = _study(trial, secondary_min=0.35, secondary_max=0.65)
    rows = study["rows"]
    expected = [i for i, p in enumerate(rows) if p["a"] >= 0.25 and 0.35 <= p["b"] <= 0.65]
    assert study["advice"]["best_index"] == min(expected, key=lambda i: rows[i]["a"])
    assert study["advice"]["eligible"] == len(expected)
    assert all(i in expected for i, r in enumerate(rows) if r["pareto"])
    assert study["gp"] is None and study["failed"] > 0
    assert _study(trial, secondary_min=2)["advice"]["best_index"] is None
    for lo, hi in ((2, 1), (math.nan, 2), (1, math.inf)):
        with pytest.raises(ValueError, match="Secondary limits"):
            _study(trial, secondary_min=lo, secondary_max=hi)


@pytest.fixture
def desktop():
    session = StudioSession.__new__(StudioSession)
    session._hw_cache = {}
    session.blade_inputs = session._default_blade_inputs()
    session.prj = SimpleNamespace(hull=None, full=None, hyd=None, cfg={})
    session._model_disk_cfd = None
    session._auto_setup_diagnostic = {}
    session._design_scale = 1
    session._hull_realistic_context_unlocked = lambda: {}
    return session


MODE = "multifidelity_cokriging"
LIVE = {"opt_mode": MODE, "mf_hf_mode": "live_fluent"}


def test_confirmation_cannot_come_from_saved_project_or_workflow(desktop):
    spec = desktop._build_blade_spec_dict({"opt_mode": MODE, "sobol_samples": 120, "tsearch_iters": 40})
    assert spec["multifidelity"] == dict(
        enabled=True, hf_mode="rans_calibrated_viscous", n_lf_samples=64, n_hf_init=4, n_hf_infill=8
    )
    with pytest.raises(PreflightError, match="Confirm"):
        desktop._build_blade_spec_dict({**LIVE, "confirm_live_mf": True})
    assert "mf_hf_mode" not in desktop.blade_inputs
    spec = desktop._build_blade_spec_dict(LIVE, confirm_live_mf=True)
    assert spec["multifidelity"]["hf_mode"] == "live_fluent"
    for payload, flag in (({}, False), ({}, True), (LIVE, False)):
        with pytest.raises(PreflightError, match="Confirm"):
            desktop._build_blade_spec_dict(payload, confirm_live_mf=flag)
    from hullres.blade import design_propeller

    with pytest.raises(ValueError, match="authorization"):
        design_propeller(json.loads(json.dumps(spec)))


@pytest.mark.parametrize(
    "field,value",
    [
        ("kind", "cpp"),
        ("operating_regime", "bollard"),
        ("nozzle_profile", "19A"),
        ("rudder_mode", "steerable_nozzle"),
        ("auto_select_architecture", True),
        ("auto_run_mrf", True),
        ("pss_enabled", True),
        ("pbcf_enabled", True),
        ("thrust_req_kN", 0.0),
        ("ship_speed_ms", 0.0),
        ("mf_hf_mode", "unknown"),
        ("sobol_samples", None),
        ("tsearch_iters", 2.5),
    ],
)
def test_unsupported_modes_blocked_before_editing_project(desktop, field, value):
    before = desktop.blade_inputs.copy()
    with pytest.raises(PreflightError):
        desktop._build_blade_spec_dict({"opt_mode": MODE, field: value})
    assert before == desktop.blade_inputs


@pytest.fixture
def rotor():
    cond = OperatingCondition(
        ship_speed_ms=8, shaft_rpm=120, rho=1000, thrust_req_N=12800, wake_fraction_eff=0.25, eta_R=0.98
    )
    geom = SimpleNamespace(
        Z=4,
        D_m=2.0,
        expanded_area_ratio=0.66,
        pitch_07_over_D=1.0,
        skew_tip_deg=18.0,
        stations=[],
        metadata={},
    )
    return geom, cond, SimpleNamespace(volumetric_mean_wa=lambda: 0.5)


def test_fluent_requires_authorization_and_matching_evidence(monkeypatch, tmp_path, rotor):
    from hullres.blade import cad

    geom, cond, wake = rotor
    with pytest.raises(ValueError, match="explicit"):
        mf.evaluate_viscous_rans_fidelity(*rotor, hf_mode="live_fluent")
    monkeypatch.setattr(
        mf, "_evaluate_rans_calibrated_viscous_physics", lambda *a, **kw: pytest.fail("fallback used")
    )
    monkeypatch.setattr(cad, "build_propeller_rotor_ocp", lambda geom: (None, None))

    def step(_, path):
        path.write_bytes(b"rotor")
        return path

    monkeypatch.setattr(cad, "write_step_file", step)
    monkeypatch.setattr(
        mf.optimizer,
        "_quasi_steady_wake_acoustics",
        lambda *a, **kw: dict(Delta_p_1BPF_kPa=0, qs_back_cavitation_max_pct=1),
    )
    evidence = dict(
        converged=True,
        calibration_eligible=True,
        J_design=1.0,
        T_rans_N=12800,
        Q_rans_Nm=6400,
        KT_rans=0.2,
        **{"10KQ_rans": 0.5},
        eta_0_rans=0.6366,
        P_D_rans_kW=80.42477,
    )

    def solver(_, operating, directory, *, cfg, **kw):
        assert operating.V_A_mean == 4 and cfg.product_version == "requested"
        assert not cfg.auto_pitch_trim and not cfg.multi_j_curve and cfg.mode == "full_mrf"
        path = directory / "report.json"
        path.write_bytes(b"report")
        return {**evidence, "report_json": str(path)}

    monkeypatch.setattr(mf.cfd_openwater, "run_openwater_rans_signoff", solver)

    def run():
        return mf.evaluate_viscous_rans_fidelity(
            *rotor, hf_mode="live_fluent", work_dir=tmp_path, live_mf_config={"product_version": "requested"}
        )

    row = run()
    assert row["hf_mode"] == "live_fluent" and row["dp_1BPF_kPa"] == 0
    assert row["P_D_kW"] == pytest.approx(80.42477 / 0.98)
    assert row["report_sha256"] == hashlib.sha256(b"report").hexdigest()
    assert row["rotor_step_sha256"] == hashlib.sha256(b"rotor").hexdigest()
    assert cond.wake_fraction_eff == 0.25
    for key, value in [
        ("converged", False),
        ("calibration_eligible", None),
        ("J_design", 0.7),
        ("T_rans_N", -3.0),
        ("P_D_rans_kW", math.nan),
        ("10KQ_rans", 0.05),
    ]:
        with monkeypatch.context() as change:
            change.setitem(evidence, key, value)
            with pytest.raises(RuntimeError, match="Live Fluent trial failed"):
                run()
    assert len(list(tmp_path.iterdir())) == 7


def test_surrogate_rejects_invalid_training_evidence(rotor):
    with pytest.raises(ValueError, match="Non-finite"):
        mf.CoKrigingSurrogate().fit([0, 1], [0, 1], [0, 1], [math.inf, 1])
    model = mf.CoKrigingSurrogate(n_restarts=1).fit([0, 0.5, 1], [0, 0.7, 1], [0, 1], [1, 3])
    for predict in (model.predict, model.predict_lf):
        for query in ([math.nan], [1.1], [[0, 1]]):
            with pytest.raises(ValueError):
                predict(query)
    with pytest.raises(ValueError, match="unqualified"):
        mf.evaluate_viscous_rans_fidelity(*rotor, custom_hf_fn=lambda *_: {"converged": False})


def test_sequential_forecasts_and_no_infeasible_winner(monkeypatch, rotor):
    geom, cond, wake = rotor
    spec = BladeDesignSpec(
        optimize_skew=False,
        conditions=[cond],
        multifidelity=MultiFidelitySpec(enabled=True, n_lf_samples=4, n_hf_init=3, n_hf_infill=1),
    )
    base = mf.FSplineBladeParameters(Z=4, D_m=2.0, ae_a0=0.66, skew_tip_deg=18.0)
    monkeypatch.setattr(mf, "extract_fspline_parameters", lambda *a, **k: base)

    def synthetic_bem(params, *a, **k):
        p = 100 + params.ae_a0
        return SimpleNamespace(**{**vars(geom), "expanded_area_ratio": params.ae_a0}), dict(
            params=params.as_dict(),
            feasible=True,
            P_D_lf_kW=p,
            P_D_kW=p,
            dp_1BPF_lf_kPa=1,
            dp_1BPF_kPa=1,
            back_cav_lf_pct=1,
        )

    monkeypatch.setattr(mf, "_evaluate_lf_bem_candidate", synthetic_bem)
    monkeypatch.setattr(
        mf.strength,
        "evaluate_geometry_scantlings",
        lambda *a, **k: dict(scantlings_passed=True, min_thickness_margin_ratio=1.1),
    )

    class Model:
        rho = 1.0

        def __init__(self, **kw):
            pass

        def fit(self, x, y, u, t):
            self.mean = float(np.mean(t))
            return self

        def predict(self, x):
            return np.full(len(x), self.mean), np.ones(len(x))

        def summary_dict(self):
            return {"loocv_r2": None}

    monkeypatch.setattr(mf, "CoKrigingSurrogate", Model)

    def callback(g, _):
        return dict(P_D_kW=101 + g.expanded_area_ratio, dp_1BPF_kPa=1, back_cavitation_pct=1, kt_rel_err=0.01)

    def run():
        return mf.run_multifidelity_bem_rans_optimization(geom, spec, wake, custom_hf_fn=callback)

    _, report = run()
    assert report["live_cfd_count"] == report["proxy_evaluations"] == 0
    assert report["release_qualified"] is False and "skew_tip_deg" not in report["design_variables"]
    assert all(row["ck_pred_mean_kW"] is None for row in report["hf_history"][:3])
    prior = np.mean([r["P_D_kW"] for r in report["hf_history"][:3]])
    assert report["infill_history"][0]["predicted_P_D_hf_kW"] == pytest.approx(prior)
    assert report["forecast_check"]["rmse_kW"] == pytest.approx(
        abs(report["hf_history"][3]["P_D_kW"] - prior)
    )
    assert report["forecast_check"]["coverage"] == 1
    assert report["forecast_check"]["count"] == 1

    def stop_at_first_anchor(message):
        if "External callback for" in message:
            raise mf.StoppedByUser("stage")

    with pytest.raises(mf.StoppedByUser):
        mf.run_multifidelity_bem_rans_optimization(
            geom,
            spec,
            wake,
            custom_hf_fn=lambda *_: pytest.fail("secondary solver launched after cancellation"),
            progress_cb=stop_at_first_anchor,
        )
    spec.max_pressure_pulse_kPa = 0.2
    with pytest.raises(ValueError, match="No evaluated design"):
        run()


def test_bounded_viscous_pitch_does_not_claim_unreached_thrust(monkeypatch):
    # Prescribe a deliberately underloaded BEM solution to force the 4° trim bound.
    cond = OperatingCondition(ship_speed_ms=8.0, shaft_rpm=120, rho=1000, thrust_req_N=64000)
    spec = BladeDesignSpec(Z=4, D_m=2.0, conditions=[cond], n_radial=13)
    wake = mf.WakeField3D.single_screw_parametric(
        w_mean=0.25, hub_ratio=spec.hub_ratio, n_radial=13, hand=spec.hand
    )
    params = mf.FSplineBladeParameters(Z=4, D_m=2.0, rpm=120, ae_a0=0.62)
    geom = mf.build_fspline_geometry(params, spec, cond, wake)
    solution = SimpleNamespace(KT=0.1, KQ=0.045, J=1.5, r_over_R=[0.18, 1.0], cl_radial=[0.4, 0.4])
    monkeypatch.setattr(mf, "_solve_trimmed_bem3d_geom", lambda geom, *args, **kw: (geom, solution, 0.9))
    monkeypatch.setattr(
        mf.optimizer,
        "_quasi_steady_wake_acoustics",
        lambda *a, **kw: dict(Delta_p_1BPF_kPa=1, qs_back_cavitation_max_pct=0),
    )
    result = mf.evaluate_viscous_rans_fidelity(geom, cond, wake)
    assert result["viscous_breakdown"]["viscous_pitch_trim_deg"] == pytest.approx(4)
    assert result["T_N"] < 0.5 * cond.thrust_req_N
    assert result["kt_rel_err"] == pytest.approx(1 - result["T_N"] / cond.thrust_req_N)


def test_explorer_persists_limits_and_keeps_nominal_interval(tmp_path):
    import threading
    from hullres_api.studio_router import Experiment, compute, _archive

    project = SimpleNamespace(cfg={}, rho=1025, mu=0.001, g=9.81, speed_ms=8, project_name="Example")
    session = SimpleNamespace(prj=project, _lock=threading.Lock(), work_dir=lambda: tmp_path)
    request = Experiment(
        kind="design", method="adaptive", budget=24, lower=(0.8, 0.5), upper=(1.2, 0.9), secondary_min=0.16
    )
    fresh = compute(session, request)
    study = _archive(tmp_path / "explorer", fresh["study_id"])
    assert study == fresh
    assert 0 < study["advice"]["eligible"] < len(study["rows"])
    assert all(row["eligible"] == (row["z"] >= 0.16) for row in study["rows"])
    pred = ex.interpolate(study, 1.0, 0.7)
    assert not pred["calibrated"] and pred["lower"] < pred["estimate"] < pred["upper"]
