"""Headless startup, demo restoration and on-demand report contracts."""

import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from hullres.blade.frames import resolve_multi_shaft_positions_cfd
from hullres_api.server import create_app
from hullres_api.session import ROOT, StudioSession


def test_startup_uses_saved_waterline_once_and_defers_snapshot(monkeypatch, tmp_path):
    from hullres_gui.state import Project

    shutil.copyfile(ROOT / "hullres/data/default_config.yaml", tmp_path / "config.yaml")
    mesh = tmp_path / "examples/wigley/wigley_half.stl"
    mesh.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "examples/wigley/wigley_half.stl", mesh)
    run = tmp_path / "runs/wigley_demo"
    (run / "post").mkdir(parents=True)
    (run / "post/resistance_results.json").write_text("{}")
    (run / "config_run.yaml").write_text(
        "hull:\n  file: examples/wigley/wigley_half.stl\nwaterline:\n  draft: 0.155\n"
    )
    loads, snapshots = [], []
    load = Project.load_hull

    def observed_load(self, path, **kwargs):
        loads.append(path)
        return load(self, path, **kwargs)

    def snapshot(self):
        snapshots.append(True)
        return {"ready": True}

    monkeypatch.setattr(Project, "load_hull", observed_load)
    monkeypatch.setattr(StudioSession, "refresh_hardware_cache", lambda self: {})
    monkeypatch.setattr(StudioSession, "snapshot", snapshot)
    session = StudioSession(tmp_path)
    assert loads == [mesh]
    assert session.prj.draft == pytest.approx(0.155)
    assert session.prj.dirty is False
    assert snapshots == []
    assert session.populate_blade_from_run_or_hull() == {"ready": True}
    assert len(snapshots) == 1


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_shaft_layout_is_available_without_viewport(count):
    shafts = resolve_multi_shaft_positions_cfd(np.array([8.0, 1.2, -1.0]), 1.0, count)
    assert len(shafts) == count
    assert len({tuple(s["cfd"]) for s in shafts}) == count
    for shaft in shafts:
        assert shaft["mirror_chirality"] == (shaft["cfd"][1] < 0)


def test_headless_report_route_lists_only_new_outputs(monkeypatch, tmp_path):
    import run_hull_resistance as pipeline

    cfg = {"report": {"html": True, "pdf": False, "pptx": True}}
    session = SimpleNamespace(
        root=tmp_path,
        work_dir=lambda: tmp_path,
        prj=SimpleNamespace(to_cfg=lambda: cfg),
        snapshot=lambda: {"ready": True},
    )
    app = create_app(session)
    reports = next(route.endpoint for route in app.routes if route.path == "/api/cfd/reports")

    def stage(config, work, state, dry):
        assert config is cfg and work == tmp_path and state == {} and dry is False
        return {"report_html": "new.html", "report_pptx": "new.pptx", "theory": "theory.json"}

    monkeypatch.setattr(pipeline, "stage_report", stage)
    assert reports() == {
        "ok": True,
        "reports": {"html": "new.html", "pptx": "new.pptx"},
        "state": {"ready": True},
    }
    monkeypatch.setattr(pipeline, "stage_report", lambda *args, **kwargs: {"report_html": "new.html"})
    with pytest.raises(HTTPException, match="pptx"):
        reports()
