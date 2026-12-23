"""Automated verification of v0.33 Live Solver Telemetry, 4-Mode Clean Mid-Run Stop,
and 3D Vortex-Core (Q-Criterion / -lambda_2) & Suction-Pocket (-Cp) Iso-Surfaces."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from hullres.flowfield import vortex_invariants_3d
from hullres_api.binary_mesh import unpack_binary_bundle
from hullres_api.server import create_app
from hullres_api.session import StudioSession

ROOT = Path(__file__).resolve().parents[1]
CONV_YAML = ROOT / "wigley_converged_selfprop_3000.yaml"


@pytest.fixture(scope="module")
def archived_run(tmp_path_factory):
    """Exercise the 750 + 800 step recordings even in the demo without restart fields."""
    if CONV_YAML.is_file():
        return CONV_YAML, True
    source = ROOT / "runs" / "wigley_converged_selfprop"
    cfg = yaml.safe_load((source / "config_run.yaml").read_text(encoding="utf-8"))
    work = tmp_path_factory.mktemp("telemetry") / source.name
    for name in ("post", "solver", "hydro"):
        shutil.copytree(source / name, work / name)
    cfg["work_dir"] = str(work)
    cfg["hull"]["file"] = str(ROOT / "examples" / "wigley" / "wigley_half.step")
    project = work.parent / "archived.yaml"
    project.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return project, False


def test_lamb_oseen_vortex_invariants_q_lambda2_helicity_and_vof_mask() -> None:
    """Analytical swirling Lamb–Oseen vortex tube produces positive Q* and -lambda_2* strictly inside the core,
    high normalized helicity |H_n|, positive suction -Cp, and zero spurious sheet above the VOF interface."""
    xs = np.linspace(-0.5, 0.5, 28)
    ys = np.linspace(-0.3, 0.3, 33)
    zs = np.linspace(-0.4, 0.08, 33)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    yc, zc = 0.08, -0.18
    dy = Y - yc
    dz = Z - zc
    r2 = dy * dy + dz * dz
    r = np.sqrt(np.maximum(r2, 1e-12))
    r0 = 0.055
    gamma = 0.38

    # Swirling axial jet vortex: u/V = 1.15 inside core, tangential v_theta = (gamma / (2*pi*r)) * (1 - exp(-r^2/r0^2))
    v_th = (gamma / (2.0 * np.pi * r)) * (1.0 - np.exp(-r2 / (r0 * r0)))
    u_nd = 1.0 + 0.25 * np.exp(-r2 / (r0 * r0))
    v_nd = -v_th * (dz / r)
    w_nd = v_th * (dy / r)
    cp = -0.28 * np.exp(-r2 / (r0 * r0))

    # Put noisy shear in air (z > 0, vof = 0) to verify VOF interface masking suppresses air shear completely
    vof = np.where(Z <= 0.0, 1.0, 0.0)
    u_nd = np.where(Z <= 0.0, u_nd, -2.5 * Z * 10.0)

    inv = vortex_invariants_3d(xs, ys, zs, u_nd, v_nd, w_nd, cp, vof, L=2.0, sigma_m=0.0)
    q = inv["vol_q"]
    nl2 = inv["vol_neg_l2"]
    ncp = inv["vol_neg_cp"]
    hn = inv["vol_hn"]

    # Core center index
    iy = int(np.argmin(np.abs(ys - yc)))
    iz = int(np.argmin(np.abs(zs - zc)))
    ix = len(xs) // 2

    assert float(q[ix, iy, iz]) > 15.0
    assert float(nl2[ix, iy, iz]) > 15.0
    assert abs(float(hn[ix, iy, iz])) > 0.85
    assert float(ncp[ix, iy, iz]) > 0.20

    # Far outside the core (r > 3.2 * r0) Q* and -lambda_2* decay near zero
    far = (r > 3.2 * r0) & (Z <= -0.04)
    assert float(np.max(q[far])) < 0.05 * float(q[ix, iy, iz])
    assert float(np.max(nl2[far])) < 0.05 * float(nl2[ix, iy, iz])

    # Above waterline (vof == 0), zero spurious free-surface shear sheets
    air = Z > 0.02
    assert float(np.max(q[air])) == 0.0
    assert float(np.max(nl2[air])) == 0.0


def test_cfd_flowfield_3d_vortex_and_suction_isosurfaces_api_and_latency(archived_run) -> None:
    sess = StudioSession(ROOT)
    app = create_app(sess)
    client = TestClient(app)

    r_open = client.post("/api/project/open", json={"path": str(archived_run[0]), "include_results": True})
    assert r_open.status_code == 200
    st = r_open.json()
    assert st["cfd_extras"]["continue_available"] is archived_run[1]

    # Full HRBS bundle in self-propelled mode
    r_sp = client.get("/api/mesh/cfd_flowfield?mode=selfprop&only=all")
    assert r_sp.status_code == 200
    meta_sp, bufs_sp = unpack_binary_bundle(r_sp.content)
    assert meta_sp["available"] is True
    assert "vortex_isosurface" in meta_sp["layers"]
    assert "suction_isosurface" in meta_sp["layers"]
    assert meta_sp["layers"]["vortex_isosurface"]["triangleCount"] > 100
    assert meta_sp["layers"]["suction_isosurface"]["triangleCount"] > 100
    assert "vort_positions" in bufs_sp and "vort_hn" in bufs_sp and "vort_u" in bufs_sp
    assert "suct_positions" in bufs_sp and "suct_cp" in bufs_sp

    # Switch to Jeong-Hussain -lambda_2* and benchmark RAM-cached partial 'only=vortex' latency
    _ = client.get("/api/mesh/cfd_flowfield?mode=selfprop&only=vortex&vortex_criterion=lambda2&vortex_level=18.0")
    t0 = time.perf_counter()
    r_l2 = client.get("/api/mesh/cfd_flowfield?mode=selfprop&only=vortex&vortex_criterion=lambda2&vortex_level=24.0")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert r_l2.status_code == 200
    meta_l2, bufs_l2 = unpack_binary_bundle(r_l2.content)
    assert meta_l2["vortex_criterion"] == "lambda2"
    assert meta_l2["layers"]["vortex_isosurface"]["triangleCount"] > 50
    assert "vort_positions" in bufs_l2
    assert "sl_positions" not in bufs_l2  # partial update omits streamlines
    assert dt_ms < 120.0

    # Compare bare-hull peak Q* vs self-propelled peak Q* (propeller slipstream strongly amplifies peak Q*)
    r_bare = client.get("/api/mesh/cfd_flowfield?mode=bare&only=vortex")
    meta_bare, _ = unpack_binary_bundle(r_bare.content)
    assert meta_sp["isosurface_ranges"]["q"]["peak"] > 5.0 * meta_bare["isosurface_ranges"]["q"]["peak"]


def test_live_solver_telemetry_disk_reconstruction_rollback_and_clean_stop_modes(archived_run) -> None:
    sess = StudioSession(ROOT)
    app = create_app(sess)
    client = TestClient(app)

    client.post("/api/project/open", json={"path": str(archived_run[0]), "include_results": True})

    # 1. On-disk reconstruction of 1,550-iteration bare + self-propelled run
    r_tel = client.get("/api/cfd/live_telemetry")
    assert r_tel.status_code == 200
    tel = r_tel.json()
    assert tel["available"] is True
    assert tel["source"] == "solver_files"
    assert tel["phase1_end"] == 750
    assert tel["latest"]["iteration"] == 1550
    assert len(tel["selfprop"]) >= 25
    assert tel["selfprop"][-1]["settled"] is True
    assert abs(float(tel["latest"]["rpm"]) - 811.17) < 2.0
    assert float(tel["latest"]["balance_pct"]) < 0.5

    # 2. Live streaming ingestion + divergence rollback trimming
    sess._live_telemetry = sess._empty_live_telemetry()
    for it in (10, 20, 30, 40, 50, 60):
        sess._ingest_progress_telemetry_unlocked(
            {
                "iteration": it,
                "iterations": 500,
                "stage": "solve",
                "task": "solving",
                "residuals": {"continuity": 1e-2 / it, "vf-water": 5e-4 / it},
                "monitors": {"rt_drag_force": 5.6, "rv_viscous_drag": 4.2, "rp_pressure_drag": 1.4, "yplus_avg": 47.2, "v_max": 2.1},
                "convergence": {"numerical": {"converged": False}, "engineering": {"converged": False, "band": 0.012}},
                "rate_s_per_iter": 0.85,
            },
            force_factor=1.0,
        )
    # Simulate blow-up rollback back to iteration 30, resuming at 35 -> 45
    for it in (35, 45):
        sess._ingest_progress_telemetry_unlocked(
            {
                "iteration": it,
                "iterations": 500,
                "residuals": {"continuity": 2e-4, "vf-water": 1e-5},
                "monitors": {"rt_drag_force": 5.42, "rv_viscous_drag": 4.18, "rp_pressure_drag": 1.24, "yplus_avg": 47.4, "v_max": 1.95},
                "powering_live": {
                    "phase": 2,
                    "update": 1,
                    "iteration": it,
                    "rpm": 805.0,
                    "T_N": 5.88,
                    "T_req_N": 5.90,
                    "Q_Nm": 0.135,
                    "J": 0.85,
                    "V_A": 1.24,
                    "balance_pct": 0.34,
                    "settled": False,
                },
            },
            force_factor=1.0,
        )
    live_res = client.get("/api/cfd/live_telemetry").json()
    assert live_res["source"] == "live_stream"
    assert live_res["iterations"] == [10, 20, 30, 35, 45]
    assert len(live_res["forces"]["R_T_N"]) == 5
    assert len(live_res["residuals"]["continuity"]) == 5
    assert live_res["latest"]["rpm"] == 805.0

    # 3. Clean 4-Mode Mid-Run Stop API + Help catalog integrity
    for mode in ("save", "stage", "discard"):
        r_stop = client.post("/api/cfd/stop", json={"mode": mode})
        assert r_stop.status_code == 200
        assert r_stop.json()["requested"] == mode

    r_help = client.get("/api/help")
    assert r_help.status_code == 200
    h_cat = r_help.json()
    ids = {t["id"] for t in h_cat["topics"]}
    assert "s2_live_telemetry" in ids
    assert "vp_flowfield_wakedisk" in ids
    for t in h_cat["topics"]:
        for rel in t.get("related") or []:
            assert rel in ids, f"Broken related topic link {rel!r} in {t['id']!r}"
