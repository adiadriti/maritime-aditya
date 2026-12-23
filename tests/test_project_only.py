"""Regression checks for the project-only desktop distribution."""

import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from hullres_api import features, unified_report
from hullres_api.server import create_app
from hullres_api.session import StudioSession
from hullres import qualification, validation_suite

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def session():
    return StudioSession(ROOT)


def test_hidden_endpoints_and_preserved_demos(session):
    assert not features.VALIDATION_WORKSPACE
    app = create_app(session)
    with TestClient(app) as client:
        routes = {route.path for route in app.routes if hasattr(route, "path")}
        for url in ("/api/studio/validation", "/api/studio/qualification", "/api/project/benchmarks"):
            assert url not in routes
            assert client.get(url).status_code == 404
        assert "/api/project/load_benchmark" not in routes
        assert (
            client.post("/api/project/load_demo", json={"path": "benchmarks/fake.amsproj"}).status_code == 404
        )
        demos = client.get("/api/project/demos").json()
        assert len(demos["items"]) == 5
        assert all(Path(d["path"]).parent == ROOT / "demos" for d in demos["items"])
        assert not any(demos["reports"].values())
        state = client.get("/api/state").json()
        assert "validation_reports" not in state["project"]
        assert "validation" not in state["reports_hub"]
        assert state["project"]["validated_benchmarks"] == demos["items"]
        help_json = json.dumps(client.get("/api/help").json()).lower()
        for key in ("cfd vs. efd", "p4119", "ka 4-70", "validation report", "release qualification"):
            assert key not in help_json


def test_export_ignores_older_project_snapshots(tmp_path):
    old = tmp_path / "old.html"
    old.write_text("archived evidence")
    hub = {"validation": {"html": str(old)}, "cfd": {"html": str(old)}}
    stub = SimpleNamespace(snapshot=lambda: {"reports_hub": hub}, work_dir=lambda: tmp_path)
    entries = unified_report.collect_project_report_entries(stub)
    assert [ent["tab"] for ent in entries] == ["cfd"]


def test_report_does_not_recompute_or_display_reference_scores(session, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Project report requested internal benchmark evidence")

    monkeypatch.setattr(validation_suite, "validation_results", forbidden)
    monkeypatch.setattr(unified_report, "_benchmark_table", forbidden)
    data = unified_report._collect_sections_data(session)
    assert "efd_val_summary" not in data
    html = tmp_path / "project.html"
    pdf = tmp_path / "project.pdf"
    unified_report._write_unified_html(data, html)
    unified_report._write_unified_pdf(data, pdf)
    doc = html.read_text(encoding="utf8")
    assert "Grid uncertainty" in doc
    assert pdf.read_bytes().startswith(b"%PDF")
    for key in (
        "EFD Validation",
        "Archived reference cases",
        "Archived CFD benchmark",
        "Worst comparison error",
        "P4119",
    ):
        assert key not in doc


def test_internal_qualification_available_without_the_workspace():
    r = qualification.assess(ROOT)
    assert len(r["endpoint_sensitivity"]) == 24
    assert "| P4119 | Fine | KT | -15.251%" in r["report"]
    assert "| Ka 4-70 | Coarse | KT_nozzle | -4.925%" in r["report"]
    assert "0.00864" in r["report"]
    assert r["status"] == "HOLD"
