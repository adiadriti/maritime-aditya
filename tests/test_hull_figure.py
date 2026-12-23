"""The 'hull as understood' figure: drawn for a box-like hull with a transom and two disks, and for one with a
pointed stern and no disk; the side outline comes from sections (no gaps inside the hull's length)."""
import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("matplotlib")

from hullres import hull_figure  # noqa: E402


def _hull(tmp_path, transom=True):
    if transom:
        m = trimesh.creation.box(extents=[4.0, 0.6, 0.45])
        m.apply_translation([0.0, 0.0, -0.025])                # keel at -0.25, deck at +0.2
    else:
        m = trimesh.creation.capsule(height=3.4, radius=0.3, count=[24, 24])
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    p = tmp_path / "hull.stl"
    m.export(p)
    return p, m


def test_transom_hull_with_two_disks(tmp_path):
    stl, m = _hull(tmp_path, transom=True)
    xx, lo, hi = hull_figure._silhouette(m)
    assert np.isfinite(lo).all() and np.isfinite(hi).all()
    assert lo.min() == pytest.approx(-0.25, abs=1e-6) and hi.max() == pytest.approx(0.2, abs=1e-6)
    params = {"features": {"x_bow": -2.0, "x_stern": 2.0, "LWL": 4.0, "z_keel": -0.25, "T_max": 0.25, "stern": "transom",
                           "transom": {"present": True, "x": 2.0, "z_bottom": -0.25, "z_top": 0.2, "immersed": True, "immersion": 0.25},
                           "bulb": {"present": False}, "parallel_body": [-1.0, 1.0], "flat_bottom_fraction": 0.4},
              "propellers": [{"x": 1.8, "y": 0.15, "z": -0.15, "diameter": 0.12}, {"x": 1.8, "y": -0.15, "z": -0.15, "diameter": 0.12}]}
    out = hull_figure.figure(stl, params, tmp_path / "out" / "hull_as_understood.png")
    assert out is not None and out.stat().st_size > 10_000


def test_pointed_hull_without_disks_and_without_features(tmp_path):
    stl, _ = _hull(tmp_path, transom=False)
    out = hull_figure.figure(stl, {}, tmp_path / "h.png")              # nothing found: the figure still draws from the mesh
    assert out is not None and out.is_file()
    assert hull_figure.figure(tmp_path / "missing.stl", {}, tmp_path / "x.png") is None
