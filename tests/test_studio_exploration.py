import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hullres.exploration import evaluator, run_experiment
from hullres_api.desktop_security import install_local_security, local_file
from hullres_api.studio_router import (
    Controls,
    Experiment,
    compute,
    create_studio_router,
)


@pytest.mark.parametrize("method", ["lhs", "adaptive", "morris", "sobol", "factorial", "sensitivity"])
def test_design_reproducible(method):
    calls = []

    def objective(a, b):
        calls.append((a, b))
        return a + b, a, {}, []

    def run():
        return run_experiment("resistance", method, 32, 5, np.zeros(2), np.ones(2), objective)

    r = run()
    assert len(calls) == len(r["rows"]) <= 32
    assert all(0 <= a <= 1 and 0 <= b <= 1 for a, b in calls)
    assert r == run()
    assert any(p["pareto"] for p in r["rows"])
    if method == "morris":
        assert np.allclose(r["sensitivity"]["mu_star"], 1)
    if method == "adaptive":
        assert r["gp"]["holdout"] > 0


def test_jansen_independent_axis():
    r = run_experiment("design", "sensitivity", 128, 42, np.zeros(2), np.ones(2), lambda x, y: (x, x, {}, []))
    assert r["sensitivity"]["total"][1] == 0
    assert r["sensitivity"]["first"][0] == 1


def test_rejected_points_not_used():
    def fn(a, b):
        if a <= 0.5:
            raise ValueError("out of range")
        return a, b, {}, []

    r = run_experiment("rating", "factorial", 16, 5, np.zeros(2), np.ones(2), fn)
    assert r["failed"] == 8 and r["gp"] is None
    assert sum(v["pareto"] for v in r["rows"]) == 1


def test_physics_identity_and_no_extrapolation():
    rate = evaluator("rating", None, {}, 1025, 0.001, 9.81, 1, 0.1, Controls())
    torque, thrust, details, _ = rate(1, 640)
    assert math.isclose(details["eta0"], thrust / (torque * 2 * math.pi * 640 / 60))
    with pytest.raises(ValueError):
        rate(1, 1)
    waves = evaluator("waves", None, {}, 1025, 0.001, 9.81, 1, 0.1, Controls(gamma=1))
    assert waves(3, 8)[0] == pytest.approx(0.75, rel=0.001)


def test_desktop_boundary(tmp_path):
    session = SimpleNamespace(root=tmp_path, work_dir=lambda: tmp_path)
    app = FastAPI()
    app.include_router(create_studio_router(session))
    install_local_security(app, session)

    @app.get("/test")
    def get():
        return True

    with TestClient(app) as c:
        assert c.get("/test").status_code == 200
        for origin in ["null", "https://example.org", "http://localhost:9999"]:
            assert c.get("/test", headers={"origin": origin}).status_code == 403
        assert c.get("/test", headers={"host": "example.org"}).status_code == 403
        assert c.get("/test", headers={"origin": "http://tauri.localhost"}).status_code == 200
        assert (
            c.post(
                "/api/studio/explore", json=dict(kind="form", lower=[1, 1], upper=[1, 1], method="lhs")
            ).status_code
            == 422
        )
    assert local_file(session, tmp_path / "report.csv").name == "report.csv"
    from fastapi import HTTPException

    for path in [tmp_path / "setup.exe", tmp_path.parent / "private.csv"]:
        with pytest.raises(HTTPException):
            local_file(session, path)


def test_interpolation_rejects_extrapolation_and_invalid_evidence():
    from hullres.exploration import STUDIES, interpolate

    r = run_experiment(
        "design", "factorial", 25, 42, np.zeros(2), np.ones(2), lambda a, b: (a * b, a, {}, [])
    )
    r.update(request={"lower": [0, 0], "upper": [1, 1]}, fingerprint="study", axes=STUDIES["design"])
    assert interpolate(r, 0.5, 0.5)["estimate"] == pytest.approx(0.25, abs=0.0001)
    with pytest.raises(ValueError, match="outside"):
        interpolate(r, -0.1, 0.5)
    r["rows"][0]["warnings"] = ["unsupported"]
    with pytest.raises(ValueError, match="physics validity"):
        interpolate(r, 0.5, 0.5)


def test_archive_rejects_changed_study(tmp_path):
    import threading

    from hullres_api.studio_router import _archive

    p = SimpleNamespace(cfg={}, rho=1025, mu=0.001, g=9.81, speed_ms=1, project_name="test")
    session = SimpleNamespace(prj=p, _lock=threading.Lock(), work_dir=lambda: tmp_path)
    q = Experiment(kind="waves", method="lhs", budget=16, lower=(0.5, 5), upper=(2, 10))
    r = compute(session, q)
    assert _archive(tmp_path / "explorer", r["study_id"]) == r
    path = Path(r["path"])
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError):
        _archive(tmp_path / "explorer", r["study_id"])
