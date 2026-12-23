from pathlib import Path

import numpy as np
import pytest

from hullres_gui.cad import load_hull
from hullres_gui.cad_cache import load_cad

ROOT = Path(__file__).resolve().parents[1]


def test_tessellation_cache_and_invalidation(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    path = ROOT / "examples/wigley/wigley_full.step"
    original = load_hull(path, {})

    def not_called(*args):
        pytest.fail("cache was missed")

    cached = load_cad(not_called, path, {}, 1e-4, 0.05)
    np.testing.assert_array_equal(original.mesh.vertices, cached.mesh.vertices)
    np.testing.assert_array_equal(original.mesh.faces, cached.mesh.faces)
    assert original.mesh.volume == pytest.approx(cached.mesh.volume)
    assert original.mesh.is_watertight == cached.mesh.is_watertight
    assert original.n_faces == cached.n_faces > 0
    for a, b in zip(original.faces, cached.faces):
        assert (a.name, a.index, a.area) == (b.name, b.index, b.area)
        np.testing.assert_array_equal(a.triangles, b.triangles)
        np.testing.assert_array_equal(a.points, b.points)

    def changed(*args):
        raise LookupError

    for cfg, tol in [({"cad_units_scale": 2}, 1e-4), ({}, 2e-4)]:
        with pytest.raises(LookupError):
            load_cad(changed, path, cfg, tol, 0.05)
    next(tmp_path.rglob("*.npz")).write_bytes(b"damaged")
    with pytest.raises(LookupError):
        load_cad(changed, path, {}, 1e-4, 0.05)


def test_iges_box_round_trip(tmp_path, monkeypatch):
    import cadquery as cq
    from OCP.IGESControl import IGESControl_Writer

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    path = tmp_path / "box.igs"
    out = IGESControl_Writer()
    out.AddShape(cq.Workplane().box(3000, 1000, 500).val().wrapped)
    assert out.Write(str(path))
    model = load_hull(path, {})
    assert model.n_faces == 6
    np.testing.assert_allclose(model.mesh.extents, [3.0, 1.0, 0.5], rtol=1e-5)


def test_fluent_history():
    import json

    from tools.verify_fluent import validate_transcript

    log = json.loads((ROOT / "docs/fluent-26.1-smoke.json").read_text())
    text = "\n".join(log["history"])
    assert validate_transcript(text, log["version"], log["utc"])["after"] == 441
    for bad in [text.replace("441 ", "445 "), "", text.splitlines()[0]]:
        with pytest.raises(ValueError):
            validate_transcript(bad, "26.1", None)
