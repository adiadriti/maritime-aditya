"""End-to-end tests for Interactive 3D CFD Flow-Field Planes, Nominal/Effective Wake Disk Contours & Streamlines."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hullres import flowfield
from hullres_api.binary_mesh import encode_cfd_flowfield_scene, unpack_binary_bundle
from hullres_api.server import create_app
from hullres_api.session import StudioSession

ROOT = Path(__file__).resolve().parents[1]
CONV_RUN = ROOT / "runs" / "wigley_converged_selfprop"


def _decode_hrbs(payload: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    return unpack_binary_bundle(payload)


def test_flowfield_bilateral_layouts_and_slipstream_seeds() -> None:
    g_full = {
        "L": 3.0,
        "T": 0.165,
        "B": 0.30,
        "keel_z": -0.165,
        "x_bow": -1.5,
        "x_stern": 1.5,
        "half": False,
        "disk": {"x": 1.48, "y": 0.0, "z": -0.10, "D": 0.108, "hub": 0.019},
    }
    lay_full = flowfield.layouts(g_full, scale=1.0)
    assert float(lay_full["sections"]["y"][0]) < -0.15
    assert float(lay_full["sections"]["y"][-1]) > 0.15
    assert float(lay_full["depths"]["y"][0]) < -0.20
    assert float(lay_full["depths"]["y"][-1]) > 0.20

    seeds_full = flowfield.bow_and_bilge_seeds({}, g_full)
    # Must contain both port (y < 0) and starboard (y > 0) seeds AND upstream stern-disk slipstream seeds
    assert np.any(seeds_full[:, 1] < -0.01)
    assert np.any(seeds_full[:, 1] > 0.01)
    assert np.any(seeds_full[:, 0] > 1.30)

    g_half = dict(g_full, half=True)
    lay_half = flowfield.layouts(g_half, scale=1.0)
    assert float(lay_half["sections"]["y"][0]) == pytest.approx(0.0)
    seeds_half = flowfield.bow_and_bilge_seeds({}, g_half)
    assert np.all(seeds_half[:, 1] > 0.0)


@pytest.mark.skipif(not (CONV_RUN / "post" / "flowfield.npz").is_file(), reason="converged run not present")
def test_encode_cfd_flowfield_bare_vs_selfprop_and_partial_slices() -> None:
    off = np.array([0.0, 0.0, 0.1651], dtype=np.float32)

    # 1. Bare-hull nominal wake mode
    meta_b, bufs_b = _decode_hrbs(encode_cfd_flowfield_scene(CONV_RUN, off, mode="bare", section_pos=0.72, depth_idx=1))
    assert meta_b["available"] is True
    assert meta_b["active_mode"] == "bare"
    assert set(meta_b["layers"].keys()) >= {"section_plane", "centre_plane", "depth_plane", "wake_disk", "streamlines"}
    for name, arr in bufs_b.items():
        if arr.dtype == np.float32:
            assert np.isfinite(arr).all(), f"NaN/Inf in buffer {name}"

    wp_b = meta_b["wake_polar_2d"]
    assert 0.10 < float(wp_b["w_mean"]) < 0.30
    assert float(wp_b["ua_mean"]) < 0.92
    assert len(wp_b["harmonics_07R"]) == 5

    # 2. Self-propelled working actuator-disk mode
    if (CONV_RUN / "post" / "flowfield_selfprop.npz").is_file():
        meta_sp, bufs_sp = _decode_hrbs(encode_cfd_flowfield_scene(CONV_RUN, off, mode="selfprop", section_pos=0.72, depth_idx=1))
        assert meta_sp["active_mode"] == "selfprop"
        wp_sp = meta_sp["wake_polar_2d"]
        # Propeller jet accelerates axial velocity across disk and induces strong tangential swirl!
        assert float(wp_sp["ua_mean"]) > float(wp_b["ua_mean"]) + 0.12
        assert float(wp_sp["ut_max"]) > 5.0 * float(wp_b["ut_max"])
        assert "sl_phase" in bufs_sp and len(bufs_sp["sl_phase"]) == len(bufs_sp["sl_u"])

    # 3. Partial section-only and depth-only updates
    meta_sec, bufs_sec = _decode_hrbs(
        encode_cfd_flowfield_scene(CONV_RUN, off, mode="bare", section_pos=0.35, only="section")
    )
    assert list(meta_sec["layers"].keys()) == ["section_plane"]
    assert "sec_positions" in bufs_sec and "sl_positions" not in bufs_sec

    meta_dep, bufs_dep = _decode_hrbs(
        encode_cfd_flowfield_scene(CONV_RUN, off, mode="bare", depth_idx=3, only="depth")
    )
    assert list(meta_dep["layers"].keys()) == ["depth_plane"]
    assert meta_dep["depth_idx"] == 3
    assert "dep_positions" in bufs_dep and "sec_positions" not in bufs_dep


def test_api_cfd_flowfield_endpoint_and_synced_help() -> None:
    sess = StudioSession(ROOT)
    yaml_p = ROOT / "wigley_converged_selfprop_3000.yaml"
    if yaml_p.is_file():
        sess.prj.open(str(yaml_p), load_hull=True)
    app = create_app(sess)
    client = TestClient(app)

    r = client.get("/api/mesh/cfd_flowfield?mode=auto&depth_idx=1&only=all")
    assert r.status_code == 200
    meta, bufs = _decode_hrbs(r.content)
    if (CONV_RUN / "post" / "flowfield.npz").is_file() and yaml_p.is_file():
        assert meta["available"] is True
        assert "wake_disk" in meta["layers"]
        assert "disk_positions" in bufs

    rh = client.get("/api/help")
    assert rh.status_code == 200
    ids = {t["id"] for t in rh.json()["topics"]}
    assert "vp_flowfield_wakedisk" in ids

    vp_tsx = (ROOT / "hullres_desktop" / "src" / "components" / "Viewport3D.tsx").read_text(encoding="utf-8")
    ch_tsx = (ROOT / "hullres_desktop" / "src" / "components" / "charts" / "EngineeringCharts.tsx").read_text(encoding="utf-8")
    assert "CfdFlowFieldActors" in vp_tsx
    assert "vp_flowfield_wakedisk" in vp_tsx
    assert "PolarWakeDiskChart" in ch_tsx
