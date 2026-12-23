"""Labelling of the domain faces in the geometry stage.  The 2026 R1 geometry service reports loose bounding boxes
for faces trimmed by free-form hull edges (0.2 mm across the still-water face and 21 mm sideways on the fast transom
trial hull, live, 11 November 2026), so a planar face is labelled from its own plane; the box is the fallback."""
from types import SimpleNamespace

import numpy as np

from hullres import geometry_pygeometry as gp

DOM = {"x_in": -3.5, "x_out": 7.0, "y_max": 5.25, "z_bottom": -1.76, "z_top": 0.42, "symmetry": "half"}
TOL = 3.5e-5                                  # 1e-5 L, as the geometry stage passes it for L = 3.5 m
BAND = (-0.182, 0.14)


class Face:
    def __init__(self, lo, hi, plane=None):
        self.bounding_box = SimpleNamespace(min_corner=np.array(lo, float), max_corner=np.array(hi, float))
        self.surface_type = "SurfaceType.SURFACETYPE_PLANE" if plane else "SurfaceType.SURFACETYPE_NURBS"
        self._plane = plane

    def normal(self, u=0.5, v=0.5):
        return np.array(self._plane[0], float)

    def point(self, u=0.5, v=0.5):
        return np.array(self._plane[1], float)


def _named(faces):
    labels = gp.classify_faces([SimpleNamespace(faces=faces)], DOM, TOL, BAND)
    return {k: [faces.index(f) for f in v] for k, v in labels.items() if v}


def test_trimmed_planar_faces_are_labelled_by_their_plane_not_their_loose_box():
    faces = [
        Face([-3.5, -0.021, -1e-4], [7.0, 5.25, 1e-4], ((0, 0, 1), (1.0, 2.0, 0.0))),              # still water, loose box
        Face([-3.5, -3e-4, -0.182], [7.0, 3e-4, 0.0], ((0, -1, 0), (1.0, 0.0, -0.05))),            # centre plane, the band
        Face([-3.5, 0.0, -1.76], [7.0, 0.0, -0.182], ((0, -1, 0), (1.0, 0.0, -1.0))),              # centre plane below it
        Face([-1.75, -1e-4, -0.14], [1.82, 0.25, 0.05]),                                            # hull side (free-form)
        Face([1.7497, -3e-4, -0.0843], [1.7503, 0.2198, 1e-4], ((1, 0, 0), (1.75, 0.1, -0.04))),   # transom: a plane, no domain plane
        Face([-3.5, 0.0, -1.76], [-3.5, 5.25, 0.0], ((-1, 0, 0), (-3.5, 2.0, -0.5))),              # inflow
    ]
    assert _named(faces) == {"interface": [0], "midplane_finer": [1], "midplane": [2], "ship": [3, 4], "inflow": [5]}


def test_the_bounding_box_still_decides_when_the_face_cannot_be_evaluated():
    class Opaque(Face):
        def normal(self, u=0.5, v=0.5):
            raise RuntimeError("not available from this backend")

    tight = Opaque([-3.5, 0.0, 0.0], [7.0, 5.25, 0.0], ((0, 0, 1), (0, 0, 0)))
    loose = Opaque([-3.5, -0.021, -1e-4], [7.0, 5.25, 1e-4], ((0, 0, 1), (0, 0, 0)))
    assert _named([tight, loose]) == {"interface": [0], "ship": [1]}
    assert gp._on_centre_plane(Face([0, -3e-4, -1], [1, 3e-4, 0], ((0, 1, 0), (0.5, 0.0, -0.5))), 10 * TOL)
    assert not gp._on_centre_plane(Face([0, 0.2, -1], [1, 0.2, 0], ((0, 1, 0), (0.5, 0.2, -0.5))), 10 * TOL)


def test_ending_a_geometry_service_that_is_already_gone_is_quiet():
    gp._end_backend(2 ** 31 - 7, wait_s=0.1)     # no such process: nothing to do, no error


def test_a_whole_hull_in_parts_leaves_out_only_the_bodies_on_the_port_side():
    # boxes (lo, hi) of the bodies of a whole hull, at two very different scales: the rule uses each body's own width
    for s in (1.0, 80.0):
        hull = ([-1.75 * s, -0.25 * s, -0.14 * s], [1.75 * s, 0.25 * s, 0.05 * s])
        stbd_half = ([-1.75 * s, -0.021 * s, -0.14 * s], [1.75 * s, 0.25 * s, 0.05 * s])   # loose box crosses y = 0
        port_half = ([-1.75 * s, -0.25 * s, -0.14 * s], [1.75 * s, 0.021 * s, 0.05 * s])
        skeg = ([-1.6 * s, -0.004 * s, -0.2 * s], [-1.2 * s, 0.004 * s, -0.1 * s])         # thin, on the centre plane
        rudder = ([-1.8 * s, -0.003 * s, -0.25 * s], [-1.7 * s, 0.0025 * s, -0.05 * s])    # slightly loose box
        port_keel = ([-0.5 * s, -0.22 * s, -0.15 * s], [0.5 * s, -0.18 * s, -0.12 * s])
        stbd_keel = ([-0.5 * s, 0.18 * s, -0.15 * s], [0.5 * s, 0.22 * s, -0.12 * s])
        assert gp._port_side_bodies([hull, skeg, rudder]) == []
        assert gp._port_side_bodies([stbd_half, port_half, skeg]) == [1]
        assert gp._port_side_bodies([hull, port_keel, stbd_keel, skeg]) == [1]
        assert gp._port_side_bodies([port_half]) == []                     # never every body
