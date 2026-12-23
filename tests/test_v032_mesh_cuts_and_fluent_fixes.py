"""
test_v032_mesh_cuts_and_fluent_fixes.py — Regression tests for v0.32.0 8-zone 3D volume cross-section
mesh cuts (HDF5 .msh.h5 slicer + parametric hull cutout & BL prism rings) and Fluent 2026 R1 solver fixes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from hullres import gpu as gpu_mod
from hullres import meshview
from hullres import solver_pyfluent as sol_mod
from hullres import waves as waves_mod
from hullres_api import binary_mesh
from hullres_api.server import create_app
from hullres_api.session import StudioSession

ROOT = Path(__file__).resolve().parent.parent


def _write_synthetic_full_domain_msh_h5(path: Path, nx: int = 8, ny: int = 6, nz: int = 6) -> Path:
    """Create a valid Fluent CFF HDF5 (.msh.h5) structured hex volume mesh in mm WITHOUT a 'midplane' zone
    (exact full-domain topology where 'centre' previously returned 0 faces!).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    xs = np.linspace(-2000.0, 2000.0, nx + 1)
    ys = np.linspace(-1500.0, 1500.0, ny + 1)
    zs = np.linspace(-1000.0, 500.0, nz + 1)
    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()]).astype(np.float64)

    def _nid(i: int, j: int, k: int) -> int:
        # 1-based node index
        return i * (ny + 1) * (nz + 1) + j * (nz + 1) + k + 1

    ship_faces = []
    interface_faces = []
    outer_faces = []
    interior_faces = []

    k_wl = int(np.argmin(np.abs(zs - 0.0)))

    # X-normal faces
    for i in range(nx + 1):
        for j in range(ny):
            for k in range(nz):
                q = [_nid(i, j, k), _nid(i, j + 1, k), _nid(i, j + 1, k + 1), _nid(i, j, k + 1)]
                if i in (0, nx):
                    outer_faces.append(q)
                else:
                    interior_faces.append(q)

    # Y-normal faces
    for j in range(ny + 1):
        for i in range(nx):
            for k in range(nz):
                q = [_nid(i, j, k), _nid(i + 1, j, k), _nid(i + 1, j, k + 1), _nid(i, j, k + 1)]
                if j in (0, ny):
                    outer_faces.append(q)
                elif j == ny // 2 and (nx // 4 <= i <= 3 * nx // 4) and (nz // 3 <= k <= 2 * nz // 3):
                    ship_faces.append(q)
                else:
                    interior_faces.append(q)

    # Z-normal faces
    for k in range(nz + 1):
        for i in range(nx):
            for j in range(ny):
                q = [_nid(i, j, k), _nid(i + 1, j, k), _nid(i + 1, j + 1, k), _nid(i, j + 1, k)]
                if k in (0, nz):
                    outer_faces.append(q)
                elif k == k_wl:
                    interface_faces.append(q)
                else:
                    interior_faces.append(q)

    zones = [
        ("ship", ship_faces),
        ("interface", interface_faces),
        ("inflow", outer_faces),
        ("interior--fluid_water", interior_faces),
    ]

    with h5py.File(path, "w") as f:
        m = f.create_group("meshes/1")
        m.attrs["cellCount"] = np.array([nx * ny * nz], dtype=np.int64)
        total_faces = sum(len(zf) for _zn, zf in zones)
        m.attrs["faceCount"] = np.array([total_faces], dtype=np.int64)

        nt = m.create_group("nodes/zoneTopology")
        nt.create_dataset("id", data=np.array([1], dtype=np.int64))
        nc = m.create_group("nodes/coords")
        nc.create_dataset("1", data=coords)

        ft = m.create_group("faces/zoneTopology")
        dt_str = h5py.string_dtype(encoding="utf-8")
        ft.create_dataset("name", data=np.array([";".join(zn for zn, _ in zones)], dtype=dt_str))
        mins, maxs = [], []
        cur = 1
        fn = m.create_group("faces/nodes")
        for idx, (_zn, zf) in enumerate(zones, start=1):
            arr = np.asarray(zf, dtype=np.uint32)
            nn = np.full(len(arr), 4, dtype=np.int16)
            sg = fn.create_group(str(idx))
            sg.create_dataset("nnodes", data=nn)
            sg.create_dataset("nodes", data=arr.ravel())
            mins.append(cur)
            maxs.append(cur + len(arr) - 1)
            cur += len(arr)
        ft.create_dataset("minId", data=np.asarray(mins, dtype=np.int64))
        ft.create_dataset("maxId", data=np.asarray(maxs, dtype=np.int64))

    man = {
        "mesh_file": str(path),
        "working_unit": "mm",
        "cell_count": nx * ny * nz,
    }
    (path.parent / "mesh_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return path


def test_h5_volume_plane_slicer_and_full_domain_8_cuts(tmp_path: Path) -> None:
    """Verify HDF5 X/Y/Z volume slicing and all 8 mesh cuts on a Full-Domain .msh.h5 (no midplane zone)."""
    work = tmp_path / "run_h5"
    h5_path = _write_synthetic_full_domain_msh_h5(work / "mesh" / "demo_full_hull.msh.h5")

    sl_x = meshview.slice_volume_plane(h5_path, "x", 0.15, unit="mm")
    sl_y = meshview.slice_volume_plane(h5_path, "y", 0.0, unit="mm")
    sl_z = meshview.slice_volume_plane(h5_path, "z", -0.25, unit="mm")
    assert sl_x["n_segments"] > 20
    assert sl_y["n_segments"] > 20
    assert sl_z["n_segments"] > 20
    assert np.allclose(sl_x["edges"][:, 0], 0.15, atol=1e-4)
    assert np.allclose(sl_y["edges"][:, 1], 0.0, atol=1e-4)
    assert np.allclose(sl_z["edges"][:, 2], -0.25, atol=1e-4)

    # Clip-box filtering
    sl_clip = meshview.slice_volume_plane(
        h5_path, "x", 0.15, unit="mm", clip_box=([-2.0, -0.5, -0.5], [2.0, 0.5, 0.2])
    )
    assert 0 < sl_clip["n_segments"] < sl_x["n_segments"]

    sess = StudioSession(root=ROOT)
    sess.prj.load_hull(ROOT / "examples" / "wigley" / "wigley_half.step", preserve_config=True)
    sess.prj.set_symmetry("full")

    raw = binary_mesh.encode_fluent_mesh_preview(
        sess.prj,
        work,
        groups=binary_mesh.ALL_MESH_CUT_GROUPS,
        cut_x=0.2,
        cut_y=0.0,
        cut_z=-0.1,
    )
    meta, bufs = binary_mesh.unpack_binary_bundle(raw)
    assert meta["available"] is True
    assert meta["source"] == "fluent_h5"
    assert meta["cell_count"] == 8 * 6 * 6
    for gk in ("hull", "centre", "water", "station_x", "stations_rake", "boi_zones", "prop_disk", "outer"):
        assert gk in meta["groups"], f"Missing cut group {gk}"
        assert f"{gk}_edges" in bufs
        assert len(bufs[f"{gk}_edges"]) >= 2
    assert "cut_bounds" in meta and "cut_presets" in meta


def test_presolve_parametric_8_cuts_and_api_endpoint(tmp_path: Path) -> None:
    """Verify pre-solve 8-group preview (with 2D hull cutout & BL prism rings) and /api/mesh/fluent_preview."""
    sess = StudioSession(root=ROOT)
    demo_hull = ROOT / "examples" / "wigley" / "wigley_half.step"
    sess.prj.load_hull(demo_hull, preserve_config=True)
    sess.prj.cfg["work_dir"] = str(tmp_path / "fresh_presolve")

    app = create_app(sess)
    client = TestClient(app)

    res = client.get(
        "/api/mesh/fluent_preview?groups=hull,centre,water,station_x,stations_rake,boi_zones,prop_disk,outer"
        "&cut_x=0.0&cut_y=0.0&cut_z=-0.05"
    )
    assert res.status_code == 200
    meta, bufs = binary_mesh.unpack_binary_bundle(res.content)
    assert meta["available"] is True
    assert meta["source"] == "parametric_sizing_preview"
    for gk in ("hull", "centre", "water", "station_x", "stations_rake", "boi_zones", "prop_disk", "outer"):
        assert gk in meta["groups"], f"Missing pre-solve group {gk}"
        assert f"{gk}_edges" in bufs
        assert len(bufs[f"{gk}_edges"]) >= 4


def test_gpu_vram_oom_guard_and_amg_gpgpu_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 7.09M-cell mesh triggers cpu_vram_guard on 8 GB GPU while 250k-cell mesh uses capped AMG GPGPU."""
    fake_hw = {
        "available": True,
        "count": 1,
        "name": "NVIDIA GeForce RTX 5070 Laptop GPU",
        "vram_mib": 8151,
        "driver": "621.40",
        "label": "NVIDIA GeForce RTX 5070 Laptop GPU (8151 MiB VRAM, driver 621.40)",
        "devices": [{"name": "NVIDIA GeForce RTX 5070 Laptop GPU", "vram_mib": 8151, "driver": "621.40"}],
    }
    monkeypatch.setattr(gpu_mod, "detect_nvidia_gpu", lambda refresh=False: fake_hw)

    # 7.09M cells in double precision needs ~16.8 GB > 8 GB -> vram_exceeded must be True
    cfg_vof = {
        "solver": {"gpu": True, "processor_count": 16, "precision": "double", "motion": "captive"},
        "waves": {"enabled": False},
        "propeller": {"enabled": True, "model": "disk"},
    }
    plan_big = gpu_mod.assess_fluent_gpu_mode(cfg_vof, stage="vof", estimated_cells=7_087_524)
    assert plan_big["vram_exceeded"] is True
    assert plan_big["native_gpu_supported"] is False
    assert plan_big["recommended_mode"] == "cpu_vram_guard"

    calls = []

    class _DummySession:
        pass

    class _FakePyFluent:
        __package__ = "ansys.fluent.core"

        @staticmethod
        def launch_fluent(**kw: Any) -> Any:
            calls.append(kw)
            return _DummySession()

    sess_out = gpu_mod.launch_solver_with_gpu_fallback(
        _FakePyFluent,
        {"processor_count": 16, "gpu": True},
        gpu_assessment=plan_big,
    )
    assert getattr(sess_out, "_hullres_gpu")["mode"] == "cpu_vram_guard"
    assert calls[0].get("gpu") is not True
    assert "-gpgpu" not in str(calls[0].get("additional_arguments") or "")

    # 250k cells fits easily in 8 GB -> vram_exceeded False, gpgpu_processor_cap = 8, AMG GPGPU active
    plan_small = gpu_mod.assess_fluent_gpu_mode(cfg_vof, stage="vof", estimated_cells=250_000)
    assert plan_small["vram_exceeded"] is False
    assert plan_small["gpgpu_processor_cap"] == 8

    calls.clear()
    sess_small = gpu_mod.launch_solver_with_gpu_fallback(
        _FakePyFluent,
        {"processor_count": 16, "gpu": True},
        gpu_assessment=plan_small,
    )
    assert getattr(sess_small, "_hullres_gpu")["mode"] == "amg_gpgpu"
    assert calls[0]["processor_count"] == 8
    assert "-gpgpu=1" in str(calls[0].get("additional_arguments") or "")


def test_atomic_numerical_beach_and_fluent_261_waves_and_selfprop_symmetry() -> None:
    """Verify atomic beach set_state, Fluent 2026 R1 structured Wave BC, and single-screw full-domain promotion."""
    # 1. Atomic numerical beach state
    captured_states = []

    class _MockGroup:
        numerical_beach = False

        def set_state(self, state: Dict[str, Any]) -> None:
            captured_states.append(state)

    class _MockZone:
        def __init__(self) -> None:
            self.multiphase = _MockGroup()

    class _MockSession:
        class settings:
            class setup:
                class cell_zone_conditions:
                    fluid = {"fluid_water": _MockZone(), "fluid_air": _MockZone()}

    cfg_b = {"solver": {"numerical_beach": {"enabled": True, "wavelengths": 2.0}}}
    params_b = {
        "speed_ms": 1.452,
        "g": 9.81,
        "L": 3.014,
        "hydrostatics": {"x_stern_cfd": 1.507, "LWL": 3.014},
        "domain": {"x_in": -4.5, "x_out": 9.0, "x_min": -4.5, "x_max": 9.0, "z_bottom": -3.0, "z_min": -3.0},
    }
    logs_b = []
    res_b = sol_mod.setup_numerical_beach(
        _MockSession(),
        {"fluid": ["fluid_water", "fluid_air"], "inflow": ["inflow"]},
        params_b,
        cfg_b,
        -3.0,
        logs_b.append,
        speed=1.452,
    )
    assert res_b is not None and res_b.get("enabled") is True
    assert len(captured_states) == 2
    assert captured_states[0]["numerical_beach"] is True
    assert captured_states[0]["beach_inlet_bndr"] == "none"
    assert captured_states[0]["beach_end_point"] > captured_states[0]["beach_start_point"]

    # 2. Fluent 2026 R1 structured Open-Channel Wave BC
    wave_states = []

    class _MockWMO:
        @staticmethod
        def allowed_values():
            return ["Wave Theories", "Wave Spectrum"]

    class _MockWaveMP:
        wave_modeling_option = _MockWMO()

        def set_state(self, st: Dict[str, Any]) -> None:
            wave_states.append(st)

    class _MockMomentum:
        open_channel_wave_bc = False

    class _MockMixture:
        def __init__(self) -> None:
            self.momentum = _MockMomentum()
            self.multiphase = _MockWaveMP()

    class _MockInlet:
        def __init__(self) -> None:
            self.phase = {"mixture": _MockMixture()}

    class _MockVofSub:
        open_channel_flow_wave_bc = False

    class _MockWaveSession:
        def __init__(self) -> None:
            self.vof_sub = _MockVofSub()
            self.inlet = _MockInlet()
            self.settings = type(
                "S",
                (),
                {
                    "setup": type(
                        "Setup",
                        (),
                        {
                            "models": type(
                                "Models",
                                (),
                                {"multiphase": type("MP", (), {"vof_sub_models": self.vof_sub})()},
                            )(),
                            "boundary_conditions": type(
                                "BC",
                                (),
                                {"velocity_inlet": {"inflow": self.inlet}},
                            )(),
                        },
                    )()
                },
            )()

    ws = _MockWaveSession()
    w_logs = []
    rep_w = waves_mod.configure_open_channel_waves(
        ws,
        {"inflow": ["inflow"], "all": {"velocity_inlet": ["inflow"]}},
        {"L": 3.014, "T": 0.165, "g": 9.81, "speed": {"V": 1.452}, "hydrostatics": {"LWL": 3.014, "T": 0.165}, "domain": {"z_bottom": -3.0, "z_min": -3.0}},
        {"waves": {"enabled": True, "spectrum": "regular_stokes5", "wave_height_m": 0.06, "wave_period_s": 1.25}},
        -3.0,
        w_logs.append,
    )
    assert rep_w["enabled"] is True
    assert ws.vof_sub.open_channel_flow_wave_bc is True
    assert ws.inlet.phase["mixture"].momentum.open_channel_wave_bc is True
    assert wave_states and wave_states[0]["wave_modeling_option"] == "Wave Theories"
    wgi = wave_states[0]["wave_group_inputs"]
    first_wg = wgi[0] if isinstance(wgi, list) else wgi["1"]
    assert first_wg["theory"] == "Fifth Order Stokes"

    # 3. Single-screw working actuator disk auto-promotes half -> full symmetry
    sess = StudioSession(root=ROOT)
    sess.prj.load_hull(ROOT / "examples" / "wigley" / "wigley_half.step", preserve_config=True)
    sess.prj.set_symmetry("half")
    assert sess.prj.cfg["domain"]["symmetry"] == "half"
    sess.update_domain_and_mesh({"propeller": {"enabled": True, "model": "disk", "arrangement": "single"}})
    assert sess.prj.cfg["domain"]["symmetry"] == "full"
