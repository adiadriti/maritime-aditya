"""Healing a hull: fins of zero thickness, points a rounding step apart, a symmetric whole hull whose two sides touch
(rebuilt from its starboard half), and a STEP whose faces are not sewn (sewn across the gap)."""
import os
from pathlib import Path

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from hullres import hullcheck  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _trial_dir() -> Path:
    if os.environ.get("HULLRES_TRIAL_HULLS"):
        return Path(os.environ["HULLRES_TRIAL_HULLS"])
    cand = ROOT.parent / "trial_hulls"
    if cand.is_dir():
        return cand
    return Path.home() / "OneDrive" / "Desktop" / "wdb_trial" / "trial_hulls"


TRIAL = _trial_dir()


def _box():
    m = trimesh.creation.box(extents=[4.0, 0.6, 0.4])
    m.merge_vertices()
    return m


def test_a_fin_of_zero_thickness_is_dropped():
    m = _box()
    a, b = np.asarray(m.edges_unique[0])
    far = np.asarray(m.vertices).mean(axis=0) + [0.0, 0.0, 0.5]       # a sliver standing on one edge, both sides
    v = np.vstack([m.vertices, far])
    k = len(v) - 1
    f = np.vstack([m.faces, [[a, b, k], [b, a, k]]])
    bad = trimesh.Trimesh(v, f, process=False)
    assert not hullcheck.is_sound(bad)
    fixed, notes = hullcheck.repair(bad)
    assert hullcheck.is_sound(fixed) and abs(fixed.volume - 4.0 * 0.6 * 0.4) < 1e-9
    assert any("fin" in n for n in notes)


def test_points_a_rounding_step_apart_are_merged():
    m = _box()
    v = np.asarray(m.vertices).copy()
    f = np.asarray(m.faces).copy()
    i = int(f[0, 0])                                                    # one face gets its own copy of a point, 1e-8 m off
    v = np.vstack([v, v[i] + 1e-8])
    f[0, 0] = len(v) - 1
    bad = trimesh.Trimesh(v, f, process=False)
    assert not hullcheck.is_sound(bad)
    n = hullcheck.merge_close(bad, 1e-6 * 4.0)
    assert n == 1 and hullcheck.is_sound(bad)


def test_an_asymmetric_hull_is_not_rebuilt_from_a_half():
    m = _box()
    # A translation preserves symmetry. Displace one vertex on one side only.
    m.vertices[np.argmax(m.vertices[:, 1]), 1] += 0.05
    sym, why = hullcheck.rebuild_symmetric(m)
    assert sym is None and "not symmetric" in why[0]


def test_symmetric_hull_preserves_its_offset_after_rebuild():
    m = _box()
    m.apply_translation([0.0, 0.2, 0.0])
    sym, why = hullcheck.rebuild_symmetric(m)
    assert sym is not None, why
    assert np.allclose(sym.bounds, m.bounds)
    assert sym.volume == pytest.approx(m.volume)


def test_unsewn_step_faces_are_sewn(tmp_path):
    cq = pytest.importorskip("cadquery")
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy

    from hullres import cad_tessellate

    solid = cq.Workplane("XY").box(400.0, 60.0, 40.0).val()
    faces = []
    for i, f in enumerate(solid.Faces()):                               # every face on its own, one moved 0.01 mm
        c = cq.Shape.cast(BRepBuilderAPI_Copy(f.wrapped).Shape())
        faces.append(c.translate(cq.Vector(0.0, 0.0, 0.01)) if i == 0 else c)
    step = tmp_path / "unsewn.step"
    cq.exporters.export(cq.Compound.makeCompound(faces), str(step))
    out = cad_tessellate.tessellate_with_cadquery(step, tmp_path / "out.stl")
    m = trimesh.load(out, force="mesh")
    assert hullcheck.is_sound(m)
    assert abs(m.volume - 0.4 * 0.06 * 0.04) < 0.01 * 0.4 * 0.06 * 0.04


@pytest.mark.skipif(
    not ((TRIAL / "cruiser_stern.step").is_file() and (TRIAL / "cruiser_stern_half.step").is_file()),
    reason="the trial hulls (and half solids) are not here",
)
def test_the_whole_cruiser_stern_hull_loads_closed(tmp_path):
    """The whole pointed-stern trial hull: its two sides touch at the foot of the stern (an edge of four faces);
    it comes out closed and manifold, with the volume of its half file mirrored."""
    pytest.importorskip("cadquery")
    from hullres import cad_tessellate

    whole = trimesh.load(cad_tessellate.tessellate_with_cadquery(TRIAL / "cruiser_stern.step", tmp_path / "w.stl"), force="mesh")
    half = trimesh.load(cad_tessellate.tessellate_with_cadquery(TRIAL / "cruiser_stern_half.step", tmp_path / "h.stl"), force="mesh")
    assert hullcheck.is_sound(whole)
    assert abs(whole.volume - 2.0 * half.volume) < 1e-3 * whole.volume


@pytest.mark.skipif(not (TRIAL / "cargo_bulb.step").is_file(), reason="cargo_bulb trial hull is not here")
def test_the_cargo_bulb_trial_hull_loads_closed_and_detects_bulb(tmp_path):
    """The bulbous-bow trial hull tessellates into a closed manifold solid whose bulbous bow is detected."""
    pytest.importorskip("cadquery")
    from hullres import cad_tessellate, features, hydrostatics

    stl = cad_tessellate.tessellate_with_cadquery(
        TRIAL / "cargo_bulb.step", tmp_path / "cargo_bulb.stl", tolerance=2e-4, angular_tolerance=0.08
    )
    m = hydrostatics.load_hull_mesh(stl, length_axis="+x", up_axis="+z")
    full, _ = hydrostatics.make_full_hull(m)
    assert hullcheck.is_sound(full)
    ft = features.hull_features(full, V=1.2)
    assert ft["bulb"]["present"] is True and ft["bulb"]["protrusion"] > 0.005 * ft["LWL"]
