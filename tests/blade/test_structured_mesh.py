"""Offline mixed-grid checks. No CAD kernel, mesher or solver is needed."""

import numpy as np
import pytest

from tools import tet_layers as layers


def _cube():
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float
    )
    quads = np.array(
        [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], dtype=int
    )
    neighbors = np.tile([0, -1], (6, 1))

    def empty(width):
        return np.empty((0, width), dtype=int)

    return (
        points,
        empty(4),
        empty(3),
        empty(2),
        np.empty(0, dtype=int),
        ["wall"],
        empty(6),
        quads,
        neighbors,
        np.ones(6, dtype=int),
        empty(5),
        np.arange(8)[None, :],
    )


def test_cube_winding_and_face_counts():
    mesh = _cube()
    receipt = layers.verify(mesh)
    assert receipt["hexahedra"] == receipt["cells"] == 1
    assert receipt["boundary_faces"] == {"wall": 6}
    assert receipt["scaled_corner_jacobian"]["min"] == pytest.approx(1.0)
    assert receipt["volume_m3"] == pytest.approx(1.0)
    pts = mesh[0][mesh[7]]
    normal = np.cross(pts[:, 2] - pts[:, 0], pts[:, 3] - pts[:, 1])
    # In the Fluent format the face normal points into the first adjacent cell.
    assert np.all(layers.dot(normal, mesh[0].mean(0) - pts.mean(1)) > 0)


def test_affine_stretched_hex_has_known_volume():
    mesh = _cube()
    transform = np.array([[3.0, 0.1, 0.0], [0.0, 2.0, 0.25], [0.0, 0.0, 2.0e-6]])
    mesh[0][:] = mesh[0] @ transform
    receipt = layers.verify(mesh)
    assert receipt["minimum_volume_m3"] == pytest.approx(np.linalg.det(transform), rel=1.0e-9)
    assert receipt["boundary_volume_m3"] == pytest.approx(receipt["volume_m3"], rel=1.0e-9)


def test_two_hexes_share_one_face_without_double_counting_it():
    mesh = list(_cube())
    mesh[0] = np.vstack((mesh[0], mesh[0][4:] + [0.0, 0.0, 1.0]))
    mesh[11] = np.vstack((mesh[11], mesh[11] + 4))
    mesh[7] = np.vstack((mesh[7], mesh[7][1:] + 4))
    mesh[8][1, 1] = 1
    mesh[8] = np.vstack((mesh[8], np.tile([1, -1], (5, 1))))
    mesh[9] = np.ones(11, dtype=int)
    mesh[9][1] = 0
    receipt = layers.verify(mesh)
    assert receipt["hexahedra"] == 2
    assert receipt["volume_m3"] == pytest.approx(2.0)
    assert receipt["boundary_faces"] == {"wall": 10}


@pytest.mark.parametrize("corner", [[0.45, 0.45, 0.45], [1.0, 1.0, 0.0]])
def test_folded_and_collapsed_corners_rejected_before_export(corner):
    mesh = _cube()
    mesh[0][6] = corner
    with pytest.raises(ValueError, match="corner Jacobian"):
        layers.verify(mesh)


def test_missing_hex_face_rejected():
    mesh = list(_cube())
    for idx in (7, 8, 9):
        mesh[idx] = mesh[idx][:-1]
    with pytest.raises(ValueError, match="face count"):
        layers.verify(mesh)
