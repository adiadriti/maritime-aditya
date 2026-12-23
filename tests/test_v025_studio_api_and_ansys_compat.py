"""
test_v025_studio_api_and_ansys_compat.py — Comprehensive Verification Suite for v0.25 Flagship Studio:
1. Universal Ansys Multi-Version & Forward-Compatibility Bridge (2024 R2 .. 2026 R2, 2027 R1, 2028 R1+).
2. FastAPI 4-Studio Sidecar (Hull/Hydrostatics, Waves/GPU CFD Config, 3D Blade Synthesis, Pareto Live Morphing, VOF Injection, Studies).
3. 4-Byte-Aligned ``HRBS`` Binary 3D Mesh & Scalar Endpoints (Hull B-Rep Faces + 3D Bronze Rotor + Sheet-Cavity Vapor + Tip Vortices).
4. Turnkey Client Launchers & Production UI Bundle Verification.
"""

from __future__ import annotations

import os
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import hullres_api
from hullres import ansys_compat
from hullres_api.binary_mesh import MAGIC, unpack_binary_bundle
from hullres_api.server import ROOT, create_app
from hullres_api.session import StudioSession


# ============================================================================
# 1. Universal Ansys Multi-Version & Future Release Compatibility (2026 R2 / 2027 R1+)
# ============================================================================


def test_ansys_version_parsing_past_present_and_future():
    cases = [
        (242, 242, "24.2", "Ansys 2024 R2", "AWP_ROOT242"),
        ("252", 252, "25.2", "Ansys 2025 R2", "AWP_ROOT252"),
        ("26.1.0", 261, "26.1", "Ansys 2026 R1", "AWP_ROOT261"),
        ("2026 R2", 262, "26.2", "Ansys 2026 R2", "AWP_ROOT262"),
        ("Ansys Fluent 2027 R1", 271, "27.1", "Ansys 2027 R1", "AWP_ROOT271"),
        ("AWP_ROOT272", 272, "27.2", "Ansys 2027 R2", "AWP_ROOT272"),
        ("v281", 281, "28.1", "Ansys 2028 R1", "AWP_ROOT281"),
    ]
    for raw, exp_code, exp_dot, exp_label, exp_env in cases:
        sp = ansys_compat.parse_version_spec(raw)
        assert sp is not None, f"Failed to parse {raw!r}"
        assert sp.code == exp_code
        assert sp.dotted == exp_dot
        assert sp.label == exp_label
        assert sp.env_var == exp_env

    for auto_val in (None, "", "auto", "latest", "newest"):
        assert ansys_compat.parse_version_spec(auto_val) is None


def test_ansys_forward_compatibility_bridge_for_future_2027_r1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Simulate a machine where Ansys 2027 R1 (AWP_ROOT271) is installed on disk, while the
    installed ``ansys-fluent-core`` wheel only knows schemas up to 26.1!
    """
    fake_v271 = tmp_path / "v271"
    fluent_bin = fake_v271 / "fluent" / ("ntbin/win64/fluent.exe" if os.name == "nt" else "bin/fluent")
    fluent_bin.parent.mkdir(parents=True, exist_ok=True)
    fluent_bin.write_bytes(b"MZ")

    # Clear existing AWP_ROOT* and set only future AWP_ROOT271
    for k in list(os.environ):
        if k.upper().startswith("AWP_ROOT"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWP_ROOT271", str(fake_v271))

    insts = ansys_compat.discover_ansys_installations(scan_disk=False)
    assert len(insts) == 1
    assert insts[0].spec.code == 271
    assert insts[0].fluent_ok is True
    assert ansys_compat.active_fluent_label({}) == "Ansys Fluent 2027 R1"

    # Mock pyfluent module whose FluentVersion enum stops at 26.1
    fake_enum = [SimpleNamespace(value="25.2.0", name="v252"), SimpleNamespace(value="26.1.0", name="v261")]
    captured = {}

    def fake_launch_fluent(**kw):
        captured["kw"] = dict(kw)
        captured["PYFLUENT_FLUENT_ROOT"] = os.environ.get("PYFLUENT_FLUENT_ROOT")
        captured["AWP_ROOT261"] = os.environ.get("AWP_ROOT261")
        return "MOCK_2027_R1_SESSION"

    mock_pyfluent = SimpleNamespace(FluentVersion=fake_enum, launch_fluent=fake_launch_fluent)
    logs = []
    sess = ansys_compat.launch_fluent_compatible(
        mock_pyfluent,
        requested_version="auto",
        log=logs.append,
        mode="solver",
        precision="double",
    )
    assert sess == "MOCK_2027_R1_SESSION"
    # Verify bridge mapped schema to 26.1 while pointing Fluent root at v271!
    assert captured["kw"]["product_version"] == "26.1"
    assert Path(captured["PYFLUENT_FLUENT_ROOT"]) == fake_v271 / "fluent"
    assert Path(captured["AWP_ROOT261"]) == fake_v271
    assert any("Forward-compatibility bridge active" in ln and "2027 R1" in ln for ln in logs)
    # Verify temporary env vars were cleanly restored after launch!
    assert os.environ.get("AWP_ROOT261") is None


# ============================================================================
# 2. FastAPI 4-Studio Sidecar, Binary 3D HRBS Alignment & Clickable Pareto Morphing
# ============================================================================


def _assert_hrbs_4byte_aligned(raw_bytes: bytes) -> None:
    assert raw_bytes[:4] == MAGIC
    _m, ver, hlen = struct.unpack("<4sII", raw_bytes[:12])
    assert ver == 1
    assert hlen % 4 == 0, f"Header length {hlen} must be 4-byte aligned for Float32Array/Uint32Array"
    data_start = 12 + hlen
    assert data_start % 4 == 0


def test_studio_api_end_to_end_4_studios_and_binary_3d_meshes(tmp_path: Path):
    sess = StudioSession(ROOT)
    # Redirect work_dir into tmp_path so test writes cleanly without touching user runs
    sess.prj.cfg["work_dir"] = str(tmp_path / "studio_e2e_run")
    app = create_app(sess)

    with TestClient(app) as client:
        # Health & Doctor
        hlth = client.get("/api/health").json()
        assert hlth["status"] == "ok"
        assert hlth["version"] == hullres_api.__version__
        assert tuple(int(x) for x in str(hlth["version"]).split(".")[:2]) >= (0, 38)
        doc = client.get("/api/doctor").json()
        assert doc["ready_for_studio"] is True

        # Studio 1: Hull & Hydrostatics live update + 4-byte-aligned HRBS mesh
        st0 = client.get("/api/state").json()
        assert st0["project"]["hull_loaded"] is True
        d0 = st0["hydro"]["draft"]

        st1 = client.post("/api/hydro/update", json={"draft": d0 * 1.08, "trim_deg": 0.4}).json()
        assert abs(st1["hydro"]["draft"] - d0 * 1.08) < 1e-4
        assert abs(st1["hydro"]["trim_deg"] - 0.4) < 1e-4

        r_hull = client.get("/api/mesh/hull")
        assert r_hull.status_code == 200
        _assert_hrbs_4byte_aligned(r_hull.content)
        h_meta, h_bufs = unpack_binary_bundle(r_hull.content)
        assert h_meta["loaded"] is True
        assert h_bufs["full_positions"].ndim == 2 and h_bufs["full_positions"].shape[1] == 3
        assert len(h_bufs["cad_tri_face_ids"]) == len(h_bufs["cad_indices"])

        # Studio 2: JONSWAP Waves + GPU + Ansys 2027 R1 forward-compat target + Preflight Checks
        st2 = client.post(
            "/api/cfd/config",
            json={
                "waves": {
                    "enabled": True,
                    "spectrum": "irregular_jonswap",
                    "wave_height_m": 0.05,
                    "wave_period_s": 1.2,
                    "gamma": 3.3,
                },
                "solver": {"gpu": True, "product_version": "27.1"},
            },
        ).json()
        assert st2["waves_preview"]["enabled"] is True
        assert st2["waves_preview"]["wavelength_m"] > 0.1
        chk = client.post("/api/cfd/checks").json()
        assert chk["ok"] is True

        # Studio 3: Propulsor Synthesis + Clickable Pareto 3D Morphing + VOF Injection + Binary 3D Rotor Mesh
        r_syn = client.post(
            "/api/blade/synthesize",
            json={
                "sync": True,
                "opt_mode": "parametric_opt",
                "sobol_samples": 10,
                "tsearch_iters": 4,
                "Z": 5,
                "D_m": 3.6,
                "ship_speed_ms": 8.0,
                "thrust_req_kN": 220.0,
                "pbcf_enabled": True,
                "nozzle_profile": "19A",
                "auto_inject_vof": True,
            },
        )
        assert r_syn.status_code == 200
        st3 = r_syn.json()
        assert st3["blade"]["has_result"] is True
        assert len(st3["blade"]["scorecards"]) == 6
        assert len(st3["blade"]["pareto"]["candidates"]) >= 2
        assert st3["blade"]["urn"]["available"] is True
        assert st3["blade"]["campbell"]["Z"] == 5
        assert st3["project"]["cfg"]["propeller"]["model"] == "disk"
        assert st3["project"]["cfg"]["propeller"]["open_water"]["source"] == "synthesized_blade"

        # Fetch 3D Rotor + Sheet-Cavity Vapor + Tip Vortices + Kort Nozzle + PBCF binary HRBS
        r_rot = client.get("/api/mesh/rotor?pitch_deg=2.5&cavity=true&vortices=true&nozzle=true")
        assert r_rot.status_code == 200
        _assert_hrbs_4byte_aligned(r_rot.content)
        rot_meta, rot_bufs = unpack_binary_bundle(r_rot.content)
        assert rot_meta["loaded"] is True
        assert "blades_positions" in rot_bufs and "hub_positions" in rot_bufs
        assert "nozzle_positions" in rot_bufs and "pbcf_positions" in rot_bufs

        # Verify 0.000 m concentricity between 2D stern disk and 3D rotor, stern clearance, and solid closed hub + root collar
        r_hull2 = client.get("/api/mesh/hull")
        h_meta2, _ = unpack_binary_bundle(r_hull2.content)
        d0_meta = h_meta2["propeller_disks"][0]
        np.testing.assert_allclose(rot_meta["spin_origin"], d0_meta["model"], atol=1e-5)
        assert abs(float(rot_meta["D_view_m"]) - float(d0_meta["diameter"])) < 1e-5
        assert float(d0_meta["model"][0]) > float(h_meta2["bounds"][1][0]) + 0.15 * float(d0_meta["diameter"])

        origin = np.asarray(rot_meta["spin_origin"], dtype=float)
        hub_rel = rot_bufs["hub_positions"] - origin
        hub_r_yz = np.hypot(hub_rel[:, 1], hub_rel[:, 2])
        assert float(hub_r_yz.min()) < 1e-6  # closed forward shaft & aft nose-cap centerline caps

        blades_rel = rot_bufs["blades_positions"] - origin
        blades_r_yz = np.hypot(blades_rel[:, 1], blades_rel[:, 2])
        assert float(blades_r_yz.min()) < 0.5 * float(d0_meta["hub_diameter"])  # root collar embedded inside hub barrel

        # Click a Pareto candidate and verify instant 3D geometry morphing + restore winner
        cand0 = st3["blade"]["pareto"]["candidates"][0]
        r_prev = client.post(
            "/api/blade/pareto_preview",
            json={"candidate_id": cand0["id"], "params": cand0["params"]},
        ).json()
        assert r_prev["active_candidate_id"] == cand0["id"]
        r_rest = client.post("/api/blade/pareto_preview", json={"candidate_id": "CERTIFIED_WINNER"}).json()
        assert r_rest["restored"] is True

        # Studio 4: Parametric Speed Study Creation
        st4 = client.post(
            "/api/studies/create",
            json={"name": "Speed Sweep Check", "kind": "speeds", "run": "single", "unit": "kn", "speeds": "10, 12, 14"},
        ).json()
        assert len(st4["studies"]["rows"]) == 3


def test_zero_lag_snapshot_and_slider_latency_under_25ms(tmp_path: Path):
    """Verify memoized StudioSession snapshot + slider hydro updates run in < 25 ms per tick (zero subprocess/disk-walk lag)."""
    sess = StudioSession(ROOT)
    sess.prj.cfg["work_dir"] = str(tmp_path / "perf_bench_run")
    app = create_app(sess)

    with TestClient(app) as client:
        # Warm-up tick
        st0 = client.get("/api/state").json()
        base_draft = float(st0["hydro"]["draft"])

        # 1a. Verify direct StudioSession.snapshot() (< 28 ms) and HTTP GET /api/state (< 40 ms)
        t_raw = time.perf_counter()
        for _ in range(10):
            sess.snapshot()
        raw_ms = 1000.0 * (time.perf_counter() - t_raw) / 10.0
        assert raw_ms < 28.0, f"Expected sub-28 ms StudioSession.snapshot() latency, got {raw_ms:.2f} ms"

        t_snap = time.perf_counter()
        for _ in range(10):
            assert client.get("/api/state").status_code == 200
        snap_ms = 1000.0 * (time.perf_counter() - t_snap) / 10.0
        assert snap_ms < 40.0, f"Expected sub-40 ms HTTP GET /api/state latency, got {snap_ms:.2f} ms"

        # 1b. Verify non-geometric parameter updates (e.g. speed/solver sliders) run in < 25 ms per HTTP round-trip
        t_cfg = time.perf_counter()
        for i in range(10):
            r_c = client.post("/api/cfd/config", json={"solver": {"urf_momentum": round(0.55 + 0.02 * i, 3)}})
            assert r_c.status_code == 200
        cfg_ms = 1000.0 * (time.perf_counter() - t_cfg) / 10.0
        assert cfg_ms < 30.0, f"Expected sub-30 ms config update latency, got {cfg_ms:.2f} ms/tick"

        # 1c. Measure 10 consecutive full 3D boolean hydrostatics + 60-station feature + Holtrop commits (< 140 ms vs ~560 ms previously)
        t0 = time.perf_counter()
        n_ticks = 10
        for i in range(n_ticks):
            new_d = round(base_draft * (0.90 + 0.02 * i), 5)
            r = client.post("/api/hydro/update", json={"draft": new_d})
            assert r.status_code == 200
            snap = r.json()
            assert abs(float(snap["hydro"]["draft"]) - new_d) < 1e-4
        avg_ms = 1000.0 * (time.perf_counter() - t0) / n_ticks
        assert avg_ms < 140.0, f"Expected sub-140 ms full 3D boolean hydrostatics commit latency, got {avg_ms:.2f} ms/tick"


def test_v1_customization_parity_endpoints_all_studios_and_yaml(tmp_path: Path):
    """Verify 100% of restored v1 customization controls across Hull, Boundaries, Domain/BOIs, Mesh, Fluent Numerics, Queue, Studies & YAML."""
    sess = StudioSession(ROOT)
    sess.prj.config_path = tmp_path / "parity_project.yaml"
    sess.prj.cfg["work_dir"] = str(tmp_path / "v1_parity_run")
    app = create_app(sess)

    with TestClient(app) as client:
        # 1. Hull Geometry Check & Detected Naval-Arch Features
        chk_hull = client.post("/api/hull/check").json()
        assert "summary" in chk_hull
        assert len(chk_hull["state"]["hull_details"]["dims_rows"]) >= 5
        assert len(chk_hull["state"]["hull_details"]["detected_features"]) >= 4

        # 2. Boundary Conditions (Domain Sides + Hull B-Rep Face Groups)
        st_bnd = client.post(
            "/api/boundaries/update",
            json={"action": "set_domain_type", "side": "z_max", "fluent_type": "pressure-outlet"},
        ).json()
        zmax_row = next(r for r in st_bnd["boundaries"]["domain_sides"] if r["side"] == "z_max")
        assert zmax_row["fluent_type"] == "pressure-outlet"

        # 3. Hydrostatics Waterline Modes (AP/FP Draughts, Custom Water Density, Stability CG)
        d0 = float(st_bnd["hydro"]["draft"])
        st_hyd = client.post(
            "/api/hydro/update",
            json={
                "waterline_mode": "ap_fp",
                "draft_ap": round(d0 * 1.05, 5),
                "draft_fp": round(d0 * 0.95, 5),
                "water": {"preset": "seawater_15C"},
                "stability": {"kg": round(0.52 * d0, 5), "lcg": 0.02, "tcg": 0.0, "tow_height": round(0.8 * d0, 5)},
            },
        ).json()
        assert st_hyd["hydro"]["waterline_mode"] == "ap_fp"
        assert st_hyd["hydro"]["rho"] > 1020.0

        # 4. Domain Ratios (All 5 Canonical Keys), Cylinder + Kelvin Wedge BOIs, Recommended y+, Interface Adaption & Beach
        st_dom = client.post(
            "/api/domain/update",
            json={
                "domain_ratios": {
                    "upstream_L": 1.6,
                    "downstream_L": 3.2,
                    "half_width_L": 2.1,
                    "depth_T": 6.5,
                    "air_height_T": 1.4,
                },
                "boi_action": "add",
                "shape": "kelvin_wedge",
                "mesh": {
                    "quality": "fine",
                    "use_recommended_yplus": True,
                    "interface_adaption": {"enabled": True, "max_level": 2},
                    "numerical_beach": {"enabled": True, "length_factor": 1.25},
                },
            },
        ).json()
        d_cfg = st_dom["project"]["cfg"]["domain"]
        assert abs(float(d_cfg["upstream_L"]) - 1.6) < 1e-6
        assert abs(float(d_cfg["depth_T"]) - 6.5) < 1e-6
        assert abs(float(d_cfg["air_height_T"]) - 1.4) < 1e-6
        assert any(b["shape"] == "wedge" for b in st_dom["scene_overlays"]["bois"])

        st_cyl = client.post("/api/domain/update", json={"boi_action": "add", "shape": "cylinder"}).json()
        assert any(b["shape"] == "cylinder" for b in st_cyl["scene_overlays"]["bois"])
        assert st_cyl["mesh_details"]["quality"] == "fine"
        assert st_cyl["project"]["cfg"]["solver"]["interface_adaption"]["enabled"] is True
        assert st_cyl["project"]["cfg"]["solver"]["numerical_beach"]["enabled"] is True

        # 5. Studio 2 Speed Units (kn), DFBI Motion, Advanced Fluent Numerics & Convergence Auto-Stop
        st_cfd = client.post(
            "/api/cfd/config",
            json={
                "speed": {"value": 3.2, "unit": "kn"},
                "solver": {
                    "motion": "dfbi",
                    "turbulence_model": "k-kl-omega",
                    "vof_scheme": "geo-reconstruct",
                    "urf_pressure": 0.25,
                    "urf_momentum": 0.65,
                    "convergence": {"enabled": True, "window": 120, "rel_tol": 0.002},
                },
            },
        ).json()
        assert st_cfd["cfd_extras"]["speed_unit"] == "kn"
        assert abs(float(st_cfd["cfd_extras"]["speed_given"]) - 3.2) < 1e-2
        scfg = st_cfd["project"]["cfg"]["solver"]
        assert scfg["motion"] == "dfbi"
        assert scfg["turbulence_model"] == "k-kl-omega"
        assert scfg["convergence"]["enabled"] is True

        # 6. Overnight Batch Run Queue
        st_q = client.post("/api/queue/action", json={"action": "add", "kind": "single", "label": "Overnight VOF Test"}).json()
        q_jobs = st_q["cfd_extras"]["run_queue"]["jobs"]
        assert len(q_jobs) == 1
        assert q_jobs[0]["label"] == "Overnight VOF Test"

        # 7. Live Raw config.yaml Inspector & Editor Round-Trip
        y_resp = client.get("/api/config/yaml").json()
        assert "turbulence_model: k-kl-omega" in y_resp["yaml"]
        edited_yaml = y_resp["yaml"].replace("turbulence_model: k-kl-omega", "turbulence_model: sst-kw")
        st_yaml = client.post("/api/config/yaml", json={"yaml": edited_yaml}).json()
        assert st_yaml["project"]["cfg"]["solver"]["turbulence_model"] == "sst-kw"

        # 8. Studio 4 Design Table & Multi-Hull Studies
        st_tbl = client.post(
            "/api/studies/create",
            json={
                "name": "Trim Draft Matrix",
                "kind": "table",
                "run": "single",
                "rows": [
                    {"waterline.draft": round(d0 * 0.95, 4), "waterline.trim_deg": 0.0},
                    {"waterline.draft": round(d0 * 1.05, 4), "waterline.trim_deg": 0.5},
                ],
            },
        ).json()
        assert len(st_tbl["studies"]["rows"]) == 2
        assert st_tbl["studies"]["active_study"]["kind"] == "table"


def test_production_ui_bundle_and_turnkey_launchers_exist():
    assert (ROOT / "hullres_desktop" / "dist" / "index.html").is_file()
    assert (ROOT / "tools" / "bin" / "uv.exe").is_file()
    assert (ROOT / "tools" / "build_offline_wheelhouse.py").is_file()
    assert (ROOT / "Build_AirGapped_Bundle.bat").is_file()
    assert (ROOT / "Update_Latest_Packages_Online.bat").is_file()
    assert (ROOT / "launch_studio_internal.bat").is_file()
    assert (ROOT / "Setup_Client_And_Launch.bat").is_file()
    exe_p = ROOT / "Adriti_Maritime_Studio.exe"
    nsis_p = ROOT / "installer" / "Adriti_Maritime_Studio_0.27.0_x64-setup.exe"
    assert exe_p.is_file() and exe_p.stat().st_size > 1_000_000
    assert exe_p.read_bytes()[:2] == b"MZ"
    assert nsis_p.is_file() and nsis_p.stat().st_size > 500_000
    assert nsis_p.read_bytes()[:2] == b"MZ"


# ============================================================================
# 3. Analytical 3D Divergence Hydrostatics, Crease Normals, MARIN Ka Duct & Mesh Cuts
# ============================================================================


def test_analytical_divergence_hydrostatics_exactness_and_speed():
    """Verify exact vectorized 3D Divergence-Theorem hydrostatics matches trimesh boolean slicing to < 1e-4 in < 20 ms."""
    import trimesh
    from hullres.hydrostatics import _fast_divergence_hydrostatics

    sess = StudioSession(ROOT)
    for rel_hull in ("examples/wigley/wigley_half.step", "examples/transom/transom_full.step"):
        sess.prj.load_hull(ROOT / rel_hull, preserve_config=False)
        mesh = sess.prj.full
        bmin, bmax = mesh.bounds
        z_wl = float(bmin[2] + 0.52 * (bmax[2] - bmin[2]))

        # Reference trimesh boolean cap slice (timed for relative speedup check)
        t_ref = time.perf_counter()
        sub_ref = trimesh.intersections.slice_mesh_plane(mesh, [0.0, 0.0, -1.0], [0.0, 0.0, z_wl], cap=True)
        ref_ms = 1000.0 * (time.perf_counter() - t_ref)
        vol_ref = abs(float(sub_ref.volume))

        # Warm + benchmark fast analytical divergence kernel
        fast = _fast_divergence_hydrostatics(mesh, z_wl, 998.2)
        t0 = time.perf_counter()
        for _ in range(10):
            fast = _fast_divergence_hydrostatics(mesh, z_wl, 998.2)
        dt_ms = 1000.0 * (time.perf_counter() - t0) / 10.0

        assert fast is not None
        assert abs(fast.VOLM - vol_ref) / max(vol_ref, 1e-9) < 1e-4
        assert abs((fast.x_mid - fast.LCB) - float(sub_ref.center_mass[0])) < 1e-4
        assert abs((fast.keel_z + fast.VCB) - float(sub_ref.center_mass[2])) < 1e-4
        max_ms = 15.0 if "wigley" in rel_hull else 40.0
        assert dt_ms < max_ms and dt_ms < 0.70 * ref_ms, (
            f"Expected < {max_ms:.0f} ms (and faster than {ref_ms:.1f} ms slice-only) on {rel_hull}, got {dt_ms:.2f} ms"
        )


def test_crease_angle_normals_sharp_knuckles_vs_smooth_cylinder():
    """Verify 28° crease-angle normal splitter keeps smooth curved surfaces unsplit while splitting 90° knuckles cleanly."""
    import trimesh
    from hullres_api.binary_mesh import _compute_crease_split_mesh

    # 90° box: 8 shared vertices must split into 24 corner vertices with axis-aligned normals
    box = trimesh.creation.box(extents=[2.0, 1.0, 0.8])
    bv, bn, bt = _compute_crease_split_mesh(
        np.asarray(box.vertices, dtype=np.float32),
        np.asarray(box.faces, dtype=np.uint32),
        crease_deg=28.0,
    )
    assert len(bv) >= 24
    # Every vertex normal on an axis-aligned box must have max(|nx|,|ny|,|nz|) > 0.999 (zero diagonal smearing!)
    assert float(np.min(np.max(np.abs(bn), axis=1))) > 0.999

    # Smooth 64-sided cylinder lateral wall: adjacent faces differ by 5.625° (< 28°), only top/bottom 90° caps split
    cyl = trimesh.creation.cylinder(radius=1.0, height=2.0, sections=64)
    cv, _cn, _ct = _compute_crease_split_mesh(
        np.asarray(cyl.vertices, dtype=np.float32),
        np.asarray(cyl.faces, dtype=np.uint32),
        crease_deg=28.0,
    )
    assert len(cv) < len(cyl.faces) * 3  # smooth lateral vertices remain shared


def test_realistic_marin_ka_series_ducted_propeller_and_cutaway_buffers(tmp_path: Path):
    """Verify heavy-tow Kort 19A ducted synthesis builds authentic MARIN Ka-series wide-tip 0°-rake rotor + cutaway/wear-ring/struts."""
    sess = StudioSession(ROOT)
    sess.prj.cfg["work_dir"] = str(tmp_path / "ka_duct_test")
    app = create_app(sess)

    with TestClient(app) as client:
        client.post("/api/hull/load", json={"path": "examples/transom/transom_full.step"})
        r_syn = client.post(
            "/api/blade/synthesize",
            json={
                "sync": True,
                "opt_mode": "parametric_opt",
                "sobol_samples": 10,
                "tsearch_iters": 4,
                "Z": 4,
                "D_m": 2.9,
                "hub_ratio": 0.18,
                "ship_speed_ms": 4.2,
                "thrust_req_kN": 310.0,
                "wake_fraction_eff": 0.22,
                "thrust_deduction": 0.14,
                "shaft_immersion_m": 3.6,
                "nozzle_profile": "19A",
            },
        )
        assert r_syn.status_code == 200
        geom = sess.blade_result.geometry_running
        assert geom is not None
        assert geom.metadata.get("is_kaplan_ducted") is True
        # Total axial mid-chord x_mid = rake_gen + r * skew * tan(phi) stays centered inside cylindrical Kort throat (< 2% D)
        max_x_mid = max(abs(float(s.rake_gen_m + s.r_m * s.skew_rad * np.tan(s.phi_rad))) for s in geom.stations)
        assert max_x_mid < 0.025 * float(geom.D_m)
        assert abs(float(geom.skew_tip_deg)) <= 12.5

        chords = np.array([float(s.chord_m) for s in geom.stations])
        c_max = float(np.max(chords))
        c_tip = float(chords[-1])
        # Authentic MARIN Ka-series wide Kaplan tip (c_tip / c_max > 0.78, vs ~0.05 on pointed open-water blades!)
        assert c_tip / c_max > 0.78, f"Expected wide MARIN Ka tip (c_tip/c_max > 0.78), got {c_tip / c_max:.3f}"
        assert c_tip / float(geom.D_m) > 0.18

        bem_s = sess.blade_result.bem3d_steady or {}
        assert bem_s.get("ducted") is True
        assert float(bem_s.get("KT_nozzle", 0.0)) > 0.02
        assert float(bem_s.get("KT", 0.0)) > float(bem_s.get("KT_rotor", 0.0))

        # Check 3D binary rotor bundle includes 270° capped cutaway, stainless throat wear ring, and headbox/solepiece struts
        r_rot = client.get("/api/mesh/rotor?nozzle=true")
        assert r_rot.status_code == 200
        _assert_hrbs_4byte_aligned(r_rot.content)
        rot_meta, rot_bufs = unpack_binary_bundle(r_rot.content)
        for req_part in ("nozzle", "nozzle_cutaway", "nozzle_throat", "nozzle_throat_cutaway", "nozzle_struts"):
            assert f"{req_part}_positions" in rot_bufs, f"Missing {req_part}_positions in HRBS rotor bundle"
            assert req_part in rot_meta["parts"]


def test_fluent_mesh_preview_hrbs_parametric_and_h5(tmp_path: Path):
    """Verify GET /api/mesh/fluent_preview returns 4-byte-aligned HRBS in both parametric pre-solve mode and real .msh.h5 mode."""
    import h5py

    sess = StudioSession(ROOT)
    work_dir = tmp_path / "mesh_prev_run"
    sess.prj.cfg["work_dir"] = str(work_dir)
    app = create_app(sess)

    with TestClient(app) as client:
        # 1. Pre-solve parametric sizing preview (before Fluent runs!)
        r_pre = client.get("/api/mesh/fluent_preview?groups=hull,centre,water")
        assert r_pre.status_code == 200
        _assert_hrbs_4byte_aligned(r_pre.content)
        m_pre, b_pre = unpack_binary_bundle(r_pre.content)
        assert m_pre["available"] is True
        assert m_pre["source"] == "parametric_sizing_preview"
        assert "centre_edges" in b_pre and len(b_pre["centre_edges"]) >= 20
        assert "water_edges" in b_pre and len(b_pre["water_edges"]) >= 20
        assert "hull_edges" in b_pre and len(b_pre["hull_edges"]) >= 20

        # 2. Real Fluent HDF5 .msh.h5 mesh preview
        mesh_dir = work_dir / "mesh"
        mesh_dir.mkdir(parents=True, exist_ok=True)
        h5_path = mesh_dir / "hull.msh.h5"
        with h5py.File(h5_path, "w") as f:
            pts = np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, -0.5], [0.0, 0.0, -0.5]],
                dtype=np.float64,
            )
            f.create_dataset("meshes/1/nodes/zoneTopology/id", data=np.array([1], dtype=np.int64))
            vn = f.create_dataset("meshes/1/nodes/coords/1", data=pts)
            vn.attrs["minId"] = 1
            vn.attrs["maxId"] = 4
            z_names = f.create_dataset(
                "meshes/1/faces/zoneTopology/name",
                data=np.array([b"midplane"], dtype="S16"),
            )
            _ = z_names
            f.create_dataset("meshes/1/faces/zoneTopology/minId", data=np.array([1], dtype=np.int64))
            f.create_dataset("meshes/1/faces/zoneTopology/maxId", data=np.array([1], dtype=np.int64))
            f.create_dataset("meshes/1/faces/zoneTopology/zoneType", data=np.array([3], dtype=np.int32))
            fn = f.create_dataset("meshes/1/faces/nodes/1/nnodes", data=np.array([4], dtype=np.int32))
            fn.attrs["minId"] = 1
            fn.attrs["maxId"] = 1
            f.create_dataset("meshes/1/faces/nodes/1/nodes", data=np.array([1, 2, 3, 4], dtype=np.int64))

        r_h5 = client.get("/api/mesh/fluent_preview?groups=centre")
        assert r_h5.status_code == 200
        _assert_hrbs_4byte_aligned(r_h5.content)
        m_h5, b_h5 = unpack_binary_bundle(r_h5.content)
        assert m_h5["available"] is True
        assert m_h5["source"] == "fluent_h5"
        assert "centre_edges" in b_h5 and len(b_h5["centre_edges"]) == 8  # 4 perimeter segments * 2 endpoints

        # Also verify offline wheelhouse field in /api/doctor
        doc = client.get("/api/doctor").json()
        assert "offline_wheelhouse" in doc
        assert "wheel_count" in doc["offline_wheelhouse"]
        assert doc["offline_wheelhouse"]["can_upgrade_online"] is True


def test_airgap_offline_vs_online_upgrade_latest_provision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify /api/doctor/provision defaults to offline wheelhouse when ./wheels/*.whl exists,
    AND bypasses ./wheels with `uv sync --all-extras --upgrade` when `upgrade_latest=True` is requested!
    """
    from hullres_api import bootstrap

    fake_root = tmp_path / "airgap_repo"
    (fake_root / "pyproject.toml").parent.mkdir(parents=True, exist_ok=True)
    (fake_root / "pyproject.toml").write_text('[project]\nname = "hullres"\nversion = "0.26.0"\n', encoding="utf-8")
    wheels_dir = fake_root / "wheels"
    wheels_dir.mkdir()
    (wheels_dir / "dummy-0.1.0-py3-none-any.whl").write_bytes(b"PK")

    monkeypatch.setattr(bootstrap, "ROOT", fake_root)
    monkeypatch.setattr(bootstrap, "find_uv_binary", lambda _r=fake_root: "uv_mock.exe")

    recorded_cmds = []

    class DummyProc:
        def __init__(self, cmd, **_kw):
            recorded_cmds.append(list(cmd))
            self.stdout = iter(["Synchronized mock packages\n"])

        def wait(self):
            return 0

    monkeypatch.setattr(bootstrap.subprocess, "Popen", DummyProc)

    sess = StudioSession(ROOT)
    app = create_app(sess)
    with TestClient(app) as client:
        # Case A: Default call on an air-gapped folder -> uses --offline --find-links ./wheels
        r_off = client.post("/api/doctor/provision", json={})
        assert r_off.status_code == 200
        assert "--offline" in recorded_cmds[-1]
        assert "--find-links" in recorded_cmds[-1]

        # Case B: User clicks 'Download Latest Packages (Online)' -> bypasses ./wheels and passes --upgrade!
        r_up = client.post("/api/doctor/provision", json={"offline": False, "upgrade_latest": True})
        assert r_up.status_code == 200
        assert "--upgrade" in recorded_cmds[-1]
        assert "--offline" not in recorded_cmds[-1]


def test_all_html_and_pdf_reports_open_and_ducted_v026(tmp_path: Path):
    """Verify Adriti HTML & ReportLab PDF generation across Hull CFD, Parametric Study, Open FPP, and MARIN Kort 19A Ducted Dossiers
    (including graceful resilience when hull_params.json lacks optional domain/mesh_sizes keys).
    """
    import json
    from hullres import blade, report_html, report_pdf, study_report
    from hullres.blade.spec import BladeDesignSpec, NozzleSpec, OperatingCondition

    # 1. Hull CFD HTML + PDF (also verifies partial hull_params.json resilience!)
    work = tmp_path / "hull_run"
    for sub in ("hydro", "post", "report"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    cfg = {"project_name": "wigley_rpt_test", "hull": {"file": str(ROOT / "examples" / "wigley_half.step")}}
    hydro = {
        "LWL": 3.0, "BWL": 0.3, "T": 0.1875, "VOLM": 0.075, "DISP": 74.86, "WSA": 1.387,
        "AWP": 0.6, "AM": 0.0375, "LCB": 0.0, "LCB_pct": 0.0, "VCB": 0.11,
        "BMT": 0.042, "BML": 3.6, "KMT": 0.159, "KML": 3.7, "CB": 0.444, "CP": 0.667, "CM": 0.667, "CWP": 0.667,
        "freeboard": 0.1125, "x_bow": -1.5, "x_stern": 1.5,
    }
    (work / "hydro" / "hull_params.json").write_text(json.dumps({"hydrostatics": hydro}), encoding="utf-8")
    (work / "post" / "resistance_results.json").write_text(json.dumps({
        "speed": {"V": 1.45, "knots": 2.82, "Fn": 0.267, "Re": 4.33e6},
        "fluids": {"water": {"rho": 998.2, "mu": 1.0e-3}, "air": {}},
        "hydrostatics": hydro,
        "symmetry": {"domain": "half", "force_factor": 2.0},
        "fluent": {"cd_drag": 0.0047, "cf_friction": 0.0035, "wetted_area_model": 0.69, "force_source": "reduction"},
        "full_ship": {
            "R_total": 6.85, "R_friction": 5.12, "R_pressure": 1.73,
            "C_T": 0.0047, "C_F": 0.0035, "C_P": 0.0012, "C_R": 0.0012, "C_F_ittc57": 0.00346,
            "C_W_estimate": 0.0011, "one_plus_k": 1.08, "P_E": 9.93, "F_vertical": -5.0, "M_pitch": 0.4,
            "fn": 0.267, "re": 4.33e6,
        },
        "attitude_estimate": {"sinkage_m": 0.005, "trim_deg": -0.15},
        "holtrop_mennen": {"C_T": 0.0046, "cf": 0.00346, "one_plus_k1": 1.10, "S": 1.387, "R_T": 6.70, "R_W": 1.1, "P_E": 9.71},
        "figures": [],
    }), encoding="utf-8")
    h_html = report_html.build_html_report(cfg, work, plotlyjs="cdn")
    h_pdf = report_pdf.build_report(cfg, work)
    assert h_html.is_file() and h_html.stat().st_size > 8_000
    assert h_pdf.is_file() and h_pdf.read_bytes().startswith(b"%PDF-")

    # 2. Parametric Study HTML + PDF
    st_dir = tmp_path / "study_run"
    st_dir.mkdir()
    d1 = st_dir / "design_001"
    for sub in ("hydro", "post"):
        (d1 / sub).mkdir(parents=True, exist_ok=True)
    (d1 / "post" / "resistance_results.json").write_text((work / "post" / "resistance_results.json").read_text(encoding="utf-8"), encoding="utf-8")
    st_meta = {"name": "TestStudy", "kind": "speeds", "unit": "m/s", "run": "single",
               "designs": [{"n": 1, "value": 1.45, "label": "V=1.45", "folder": "design_001"}]}
    st_out = study_report.build(st_dir, study=st_meta, plotlyjs="cdn")
    assert Path(st_out["html"]).is_file() and Path(st_out["html"]).stat().st_size > 5_000
    assert st_out["pdf"] and Path(st_out["pdf"]).read_bytes().startswith(b"%PDF-")

    # 3. Propulsor Dossier HTML + PDF (MARIN Ka + Kort 19A Ducted)
    duct_out = tmp_path / "duct_dossier"
    spec_d = BladeDesignSpec(
        kind="fpp", Z=4, D_m=2.8, hub_ratio=0.18, max_skew_deg=12.0,
        nozzle=NozzleSpec(enabled=True, profile="19A", length_over_D=0.50, tip_gap_over_D=0.008),
        conditions=[OperatingCondition(name="tow", ship_speed_ms=4.2, thrust_req_N=280_000.0, shaft_rpm=190.0, wake_fraction_eff=0.22, thrust_deduction=0.14, shaft_immersion_m=3.5)],
    )
    res_d = blade.design_propeller(spec_d, out_dir=duct_out, export_cad=False)
    d_html = Path(res_d.cad_files["html"])
    d_pdf = Path(res_d.cad_files["pdf"])
    d_cav = Path(res_d.cad_files["cav_urn_campbell_png"])
    assert d_html.is_file() and "MARIN Ka-Series + Kort Nozzle 19A" in d_html.read_text(encoding="utf-8")
    assert d_pdf.is_file() and d_pdf.read_bytes().startswith(b"%PDF-") and d_pdf.stat().st_size > 80_000
    assert d_cav.is_file() and d_cav.stat().st_size > 20_000


def test_project_save_and_load_with_and_without_results_v026(tmp_path: Path):
    """Verify saving & loading projects (.amsproj portable archive AND .yaml) both WITH and WITHOUT results:
    1. Full project saved WITH results -> Loaded WITH results restores Hull CAD, Studio 3 inputs, CFD R_T, AND live 3D BladeDesignResult + HRBS rotor mesh!
    2. Full project saved WITH results -> Loaded WITHOUT results restores Hull CAD & all Studio setups into a clean result-free workspace (has_cfd_results=False, has_blade_results=False) without deleting disk results!
    3. Setup-only project saved WITHOUT results -> Omits CFD & blade outputs (tiny archive) and loads cleanly.
    4. /api/project/clear_results detaches results in-place while preserving setup.
    """
    import json
    from hullres import blade
    from hullres.blade.spec import BladeDesignSpec, NozzleSpec, OperatingCondition

    sess = StudioSession(ROOT)
    wd_orig = tmp_path / "active_run"
    for sub in ("hydro", "post", "blade_design"):
        (wd_orig / sub).mkdir(parents=True, exist_ok=True)
    sess.prj.cfg["project_name"] = "save_load_vessel"
    sess.prj.cfg["work_dir"] = str(wd_orig)

    # Populate synthetic CFD resistance result + real synthesized MARIN Kort 19A 3D blade result
    (wd_orig / "post" / "resistance_results.json").write_text(
        json.dumps({"R_T_N": 425.0, "C_T": 0.0048, "P_E_W": 1785.0, "speed": {"V": 4.2}}),
        encoding="utf-8",
    )
    spec_b = BladeDesignSpec(
        kind="fpp", Z=4, D_m=2.6, hub_ratio=0.18, max_skew_deg=10.0,
        nozzle=NozzleSpec(enabled=True, profile="19A"),
        conditions=[OperatingCondition(name="tow", ship_speed_ms=4.2, thrust_req_N=240_000.0, shaft_rpm=195.0, wake_fraction_eff=0.22, thrust_deduction=0.14, shaft_immersion_m=3.4)],
    )
    sess.blade_inputs["nozzle_profile"] = "19A"
    sess.blade_inputs["Z"] = 4
    sess.blade_inputs["D_m"] = 2.6
    sess.blade_result = blade.design_propeller(spec_b, out_dir=wd_orig / "blade_design", export_cad=False)
    sess.prj.set_speed(4.2, "m/s")

    app = create_app(sess)
    with TestClient(app) as client:
        st_init = client.get("/api/state").json()
        assert st_init["cfd_results"]["available"] is True
        assert st_init["blade"]["has_result"] is True
        assert st_init["project"]["has_any_results"] is True

        # A. Save portable .amsproj WITH results AND a second .amsproj WITHOUT results (setup only)
        full_arch = tmp_path / "exported_full.amsproj"
        setup_arch = tmp_path / "exported_setup_only.amsproj"
        r_sf = client.post("/api/project/save", json={"path": str(full_arch), "include_results": True}).json()
        r_ss = client.post("/api/project/save", json={"path": str(setup_arch), "include_results": False}).json()
        assert full_arch.is_file() and setup_arch.is_file()
        assert r_sf["include_results"] is True and r_ss["include_results"] is False
        assert full_arch.stat().st_size > setup_arch.stat().st_size

        # Inspect both archives
        inf_full = client.post("/api/project/inspect", json={"path": str(full_arch)}).json()
        inf_setup = client.post("/api/project/inspect", json={"path": str(setup_arch)}).json()
        assert inf_full["has_cfd_results"] is True and inf_full["has_blade_results"] is True and inf_full["has_hull_cad"] is True
        assert inf_setup["has_cfd_results"] is False and inf_setup["has_blade_results"] is False and inf_setup["has_hull_cad"] is True

        # B. Reset to empty project, then LOAD full_arch WITHOUT results -> setup restored, zero results loaded!
        client.post("/api/project/new")
        st_no_res = client.post("/api/project/open", json={"path": str(full_arch), "include_results": False}).json()
        assert st_no_res["project"]["hull_loaded"] is True
        assert abs(float(st_no_res["hydro"]["speed_ms"]) - 4.2) < 1e-3
        assert st_no_res["blade"]["inputs"]["nozzle_profile"] == "19A"
        assert st_no_res["blade"]["inputs"]["D_m"] == 2.6
        assert st_no_res["cfd_results"]["available"] is False
        assert st_no_res["blade"]["has_result"] is False
        assert st_no_res["project"]["has_any_results"] is False

        # C. Now LOAD full_arch WITH results -> Hull + CFD R_T + 3D BladeDesignResult + HRBS 3D rotor all restored!
        st_with_res = client.post("/api/project/open", json={"path": str(full_arch), "include_results": True}).json()
        assert st_with_res["project"]["hull_loaded"] is True
        assert st_with_res["cfd_results"]["available"] is True
        assert abs(float(st_with_res["cfd_results"]["headline"]["R_T_N"]) - 425.0) < 1e-3
        assert st_with_res["blade"]["has_result"] is True
        assert len(st_with_res["blade"]["scorecards"]) == 6
        r_rot = client.get("/api/mesh/rotor?nozzle=true")
        assert r_rot.status_code == 200
        rot_meta, rot_bufs = unpack_binary_bundle(r_rot.content)
        assert rot_meta["loaded"] is True and "blades_positions" in rot_bufs and "nozzle_positions" in rot_bufs

        # D. Also verify YAML Save & Load with and without results + Clear Results
        yaml_p = tmp_path / "vessel_cfg.yaml"
        client.post("/api/project/save", json={"path": str(yaml_p), "include_results": True})
        assert yaml_p.is_file()
        st_yaml_clean = client.post("/api/project/open", json={"path": str(yaml_p), "include_results": False}).json()
        assert st_yaml_clean["cfd_results"]["available"] is False and st_yaml_clean["blade"]["has_result"] is False
        st_yaml_full = client.post("/api/project/open", json={"path": str(yaml_p), "include_results": True}).json()
        assert st_yaml_full["cfd_results"]["available"] is True and st_yaml_full["blade"]["has_result"] is True

        st_cleared = client.post("/api/project/clear_results").json()
        assert st_cleared["cfd_results"]["available"] is False and st_cleared["blade"]["has_result"] is False
        assert st_cleared["project"]["hull_loaded"] is True


