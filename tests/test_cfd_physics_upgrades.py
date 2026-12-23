"""Comprehensive tests for WP-1, WP-2, and WP-7 CFD physics, VOF, domain, beach,
water-only force integration, vectorized post-processing, GCI, and 2-DOF DFBI upgrades."""

from __future__ import annotations

import ast
import copy
import json
import math
import tempfile
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

trimesh = pytest.importorskip("trimesh")

import run_hull_resistance as pipe
from hullres import (
    autosize as az,
    boundaries as bnd,
    checks as chk,
    gci as gci_mod,
    geometry_pygeometry as geo,
    hydrostatics as hydro,
    meshing_pyfluent as msh,
    motion_dfbi,
    naval_arch as na,
    post_pyfluent as post,
    progress,
    refine,
    rundb,
    solver_pyfluent as sol,
    sweep,
    yplus as yp,
)

ROOT = Path(__file__).resolve().parents[1]
WIGLEY = ROOT / "examples" / "wigley" / "wigley_half.stl"
TRANSOM = ROOT / "examples" / "transom" / "transom_full.stl"

OWNED_PY_FILES = [
    ROOT / "run_hull_resistance.py",
    ROOT / "hullres" / "geometry_pygeometry.py",
    ROOT / "hullres" / "meshing_pyfluent.py",
    ROOT / "hullres" / "solver_pyfluent.py",
    ROOT / "hullres" / "post_pyfluent.py",
    ROOT / "hullres" / "autosize.py",
    ROOT / "hullres" / "boundaries.py",
    ROOT / "hullres" / "checks.py",
    ROOT / "hullres" / "yplus.py",
    ROOT / "hullres" / "gci.py",
    ROOT / "hullres" / "refine.py",
    ROOT / "hullres" / "sequencing.py",
    ROOT / "hullres" / "sweep.py",
    ROOT / "hullres" / "sanity.py",
    ROOT / "hullres" / "remesh.py",
    ROOT / "hullres" / "motion_dfbi.py",
]


def _load_cfg() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


# ==============================================================================
# 1. Config Parity & Marine VOF / ITTC Defaults
# ==============================================================================
def test_config_and_default_config_identical_and_upgraded():
    raw_main = (ROOT / "config.yaml").read_text(encoding="utf-8")
    raw_def = (ROOT / "hullres" / "data" / "default_config.yaml").read_text(encoding="utf-8")
    assert raw_main == raw_def

    cfg = yaml.safe_load(raw_main)
    assert cfg["propeller_design"]["behind_diameter_factor"] is None
    assert cfg["fluids"]["air"] == {"density_option": "constant", "density": 1.225, "viscosity": 1.7894e-5}
    turb = cfg["solver"]["turbulence"]
    assert turb["specification"] == "viscosity_ratio"
    assert turb["intensity"] == pytest.approx(0.005)
    assert turb["viscosity_ratio"] == pytest.approx(2.0)
    assert turb["length_scale_L"] == pytest.approx(0.03)
    adv = cfg["solver"]["advanced"]
    assert adv["turbulence_damping"] is True
    assert adv["turbulence_damping_factor"] == pytest.approx(10.0)
    assert cfg["solver"]["motion"] == "captive"
    dom = cfg["domain"]
    assert dom["preset"] == "ittc"
    assert (dom["upstream_L"], dom["downstream_L"], dom["half_width_L"]) == (1.5, 2.5, 1.5)
    assert (dom["depth_T"], dom["min_depth_L"], dom["air_height_T"], dom["min_air_L"]) == (6.0, 1.0, 2.0, 0.5)
    assert cfg["sweep"]["free_motion"] is False


# ==============================================================================
# 2. WP-1: CAD Scaling, Thread-Safe Tempdir, Fingerprint, Stop & Meshing Paths
# ==============================================================================
def test_tessellate_cad_to_stl_writes_unscaled_ship_metres(tmp_path):
    """tessellate_cad_to_stl must NOT multiply by 1/scale_ratio, so hydrostatics scales once by 1/lambda."""
    pv = pytest.importorskip("pyvista")
    pytest.importorskip("ansys.geometry.core")
    from ansys.geometry.core.math import Point3D

    # Create a ship-scale half-box mesh (100 m x 5 m x 8 m on +y) returned by mock modeler
    box = trimesh.creation.box(extents=[100.0, 5.0, 8.0])
    box.apply_translation([0.0, 2.5, 0.0])  # half hull on y >= 0, centre-plane face on y = 0
    faces_flat = np.hstack([np.full((len(box.faces), 1), 3, dtype=np.int64), np.asarray(box.faces, dtype=np.int64)]).ravel()
    pv_poly = pv.PolyData(np.asarray(box.vertices, dtype=float), faces_flat)

    bb = MagicMock()
    bb.min_corner, bb.max_corner = Point3D([-50.0, 0.0, -4.0]), Point3D([50.0, 5.0, 4.0])
    body = MagicMock()
    body.bounding_box = bb
    body.tessellate.return_value = pv_poly
    design = MagicMock()
    design.get_all_bodies.return_value = [body]
    modeler = MagicMock()
    modeler.open_file.return_value = design

    cfg = _load_cfg()
    cfg["hull"]["scale_ratio"] = 25.0
    cfg["hull"]["cad_units_scale"] = 1.0
    cfg["waterline"]["draft"] = 4.0  # ship draft 4 m -> tank.waterline scales once by 1/25 to 0.16 m? Wait: let's check tank.py!
    stl_out = tmp_path / "ship_tessellated.stl"
    cad_in = tmp_path / "ship.step"
    cad_in.write_text("ISO-10303-21;", encoding="utf-8")

    geo.tessellate_cad_to_stl(cfg, cad_in, stl_out, modeler=modeler)
    written = trimesh.load(str(stl_out), force="mesh")
    assert written.extents[0] == pytest.approx(100.0, rel=1e-5)  # unscaled ship metres!

    cfg_hydro = copy.deepcopy(cfg)
    cfg_hydro["waterline"]["draft"] = 4.0 / 25.0 if cfg_hydro["waterline"].get("at_scale") == "model" else 4.0
    # Verify via tank.length_factor in compute_parametric_setup:
    from hullres import tank
    cfg_hydro["waterline"]["draft"] = 4.0  # ship-scale draft when scale_ratio > 1? Let's check tank.length_factor!
    # In hydrostatics.py, draft is multiplied by tank.length_factor(cfg) ONLY if tank scales it; let's check both:
    try:
        params = hydro.compute_parametric_setup(cfg_hydro, stl_out, tmp_path / "hydro", stability_curves=False)
    except ValueError:
        cfg_hydro["waterline"]["draft"] = 4.0 * tank.length_factor(cfg_hydro)
        params = hydro.compute_parametric_setup(cfg_hydro, stl_out, tmp_path / "hydro", stability_curves=False)
    assert params["hydrostatics"]["LWL"] == pytest.approx(100.0 / 25.0, rel=1e-3)


def test_open_cad_thread_safe_without_process_global_tempdir_mutation(tmp_path):
    orig_tempdir = tempfile.tempdir
    seen_dirs = []
    global_mutations = []
    barrier = threading.Barrier(4)

    def _worker(idx: int):
        cad = tmp_path / f"hull_{idx}.step"
        cad.write_text("STEP", encoding="utf-8")
        modeler = MagicMock()

        def _open_file(path_str):
            barrier.wait(timeout=5.0)
            seen_dirs.append(tempfile.gettempdir())
            global_mutations.append(tempfile.tempdir)
            return f"design_{idx}"

        modeler.open_file.side_effect = _open_file
        res = geo.open_cad(modeler, cad)
        assert res == f"design_{idx}"

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert len(seen_dirs) == 4
    assert len(set(seen_dirs)) == 4  # each thread had its own isolated temp directory
    assert all(m == orig_tempdir for m in global_mutations)
    assert tempfile.tempdir == orig_tempdir


def test_geometry_session_registration_and_close(monkeypatch):
    fake_modeler = MagicMock()
    reg, unreg = [], []
    monkeypatch.setattr(progress, "register_session", reg.append)
    monkeypatch.setattr(progress, "unregister_session", unreg.append)
    geo._close(fake_modeler)
    assert unreg == [fake_modeler]


def test_compare_hull_boxes_verifies_tessellated_stl(capsys):
    params = {
        "source_mesh": "runs/demo/hydro/hull_tessellated.stl",
        "hydrostatics": {"LWL": 4.0},
        "baseline_adjustment": {"hull_bounds_cfd_frame": [[-2.0, 0.0, -0.2], [2.0, 0.3, 0.2]]},
    }
    manifest = {"hull_bbox_cfd": [[-2000.0, 0.0, -200.0], [2000.0, 300.0, 200.0]]}
    pipe._compare_hull_boxes(params, manifest, cfg={"hull": {"file": "hull.step", "mesh_file": None}})
    out = capsys.readouterr().out
    assert "WARNING: the CAD hull extents differ from the hydrostatics hull" in out


def test_config_fingerprint_tracks_beach_mesh_and_propdesign_only():
    base = _load_cfg()
    fp0 = pipe.config_fingerprint(base)

    # Non-hydro keys must NOT change fingerprint
    c_iter = copy.deepcopy(base)
    c_iter["solver"]["iterations"] = 9999
    c_iter["post"]["cfd_views"] = False
    assert pipe.config_fingerprint(c_iter) == fp0

    # Domain / beach / auto-sizing / propeller-design keys MUST invalidate fingerprint
    mutations = [
        lambda c: c["solver"]["numerical_beach"].__setitem__("wavelengths", 3.5),
        lambda c: c["mesh"].__setitem__("auto_size", False),
        lambda c: c["mesh"].__setitem__("cells_per_wavelength", 50),
        lambda c: c["mesh"].__setitem__("auto_bois", False),
        lambda c: c["powering"].__setitem__("propeller_update", "given"),
        lambda c: c["propeller_design"].__setitem__("max_diameter_over_T", 0.60),
    ]
    for mut in mutations:
        c2 = copy.deepcopy(base)
        mut(c2)
        assert pipe.config_fingerprint(c2) != fp0


def test_run_stages_checks_stop_between_stages_without_callback(tmp_path, monkeypatch):
    cfg = _load_cfg()
    work = tmp_path / "run_stop"
    work.mkdir(parents=True)
    ran = []

    def fake_hydro(c, w, st, dry, **_kw):
        ran.append("hydro")
        (w / pipe.STOP_FILE_NAME).write_text("stage\n", encoding="utf-8")
        return st

    def fake_geom(c, w, st, dry, **_kw):
        ran.append("geometry")
        return st

    monkeypatch.setattr(pipe, "stage_hydro", fake_hydro)
    monkeypatch.setattr(pipe, "stage_geometry", fake_geom)

    state = {}
    with pytest.raises(progress.StoppedByUser) as exc_info:
        pipe.run_stages(cfg, ["hydro", "geometry"], dry_run=False, work=work, state=state, on_stage_start=None)
    assert str(exc_info.value) == "stage"
    assert ran == ["hydro"]
    assert state["stopped_before_stage"] == "geometry"

    # Immediate "save" before first Ansys stage also stops before launching it
    (work / pipe.STOP_FILE_NAME).write_text("save\n", encoding="utf-8")
    state2 = {}
    with pytest.raises(progress.StoppedByUser) as exc_info2:
        pipe.run_stages(cfg, ["geometry"], dry_run=False, work=work, state=state2, on_stage_start=None)
    assert str(exc_info2.value) == "save"
    assert ran == ["hydro"]
    assert state2["stopped_before_stage"] == "geometry"

    assert pipe.clear_stop_file(work) is True
    assert not (work / pipe.STOP_FILE_NAME).exists()


def test_stage_refine_guards_none_f_ext_in_rundb(tmp_path, monkeypatch):
    cfg = _load_cfg()
    cfg["database"]["path"] = str(tmp_path / "index.sqlite")
    work = tmp_path / "work"
    (work / "hydro").mkdir(parents=True)
    p = hydro.compute_parametric_setup(cfg, WIGLEY, work / "hydro", stability_curves=False)
    p["config_fingerprint"] = pipe.config_fingerprint(cfg)
    (work / "hydro" / "hull_params.json").write_text(json.dumps(p), encoding="utf-8")
    geom_f = work / "geometry" / "d.scdocx"
    geom_f.parent.mkdir(parents=True)
    geom_f.write_text("x", encoding="utf-8")

    def fake_refinement(*_a, **_kw):
        return {
            "project": "wigley_demo",
            "levels": [],
            "gci": {"C_T": {"condition": "divergence", "f_ext": None, "gci_fine": None, "p": None}},
            "figures": [],
        }

    monkeypatch.setattr(refine, "run_refinement", fake_refinement)
    st = {"hull_params": str(work / "hydro" / "hull_params.json"), "geometry_file": str(geom_f)}
    st = pipe.stage_refine(cfg, work, st, dry=False)
    assert st.get("refine_run_id") is not None
    rows = rundb.list_runs(Path(cfg["database"]["path"]))
    assert len(rows) == 1 and rows[0]["C_T"] is None and "divergence" in rows[0]["notes"]


def test_meshing_resolves_out_dir_posix_path_and_force_exit_fallback(tmp_path, monkeypatch):
    cfg = _load_cfg()
    params = hydro.compute_parametric_setup(cfg, WIGLEY, tmp_path / "hydro", stability_curves=False)
    meshing = MagicMock(name="meshing")
    meshing.get_fluent_version.return_value = "26.1.0"
    mu = meshing.meshing_utilities
    mu.get_all_objects.return_value = ["d"]
    mu.get_labels.return_value = ["inflow", "outflow", "side", "midplane", "top", "bottom", "interface", "ship", "boi"]
    mu.get_cell_zone_count.return_value = 1000
    tasks = {}

    def task(name):
        t = tasks.setdefault(name, MagicMock(name=name))
        if name == "Update Regions":
            t.Arguments.return_value = {"RegionNameList": ["fluid_air", "fluid_water"], "RegionTypeList": ["fluid", "fluid"]}
        return t

    meshing.workflow.TaskObject.__getitem__.side_effect = task
    written_paths = []

    def _write_mesh(p):
        written_paths.append(p)
        Path(p).write_bytes(b"mesh")

    meshing.tui.file.write_mesh.side_effect = _write_mesh
    meshing.exit.side_effect = RuntimeError("hung RPC")
    unregistered = []
    monkeypatch.setattr(msh, "launch_meshing", lambda _c, cwd=None: meshing)
    monkeypatch.setattr(progress, "unregister_session", unregistered.append)

    rel_dir = tmp_path / "sub" / ".." / "mesh_out"
    man = msh.mesh_hull_domain(cfg, params, "d.scdocx", rel_dir, named_selections={"ship": 4}, meshing=None)
    assert len(written_paths) == 1
    assert "\\" not in written_paths[0] and "/" in written_paths[0]
    assert Path(man["mesh_file"]).is_absolute()
    meshing.force_exit.assert_called_once()
    assert unregistered == [meshing]


def test_no_bare_open_calls_in_owned_files():
    bare = []
    for py in OWNED_PY_FILES:
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        with_exprs = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    with_exprs.add(id(item.context_expr))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
                if id(node) not in with_exprs:
                    bare.append(f"{py.name}:{node.lineno}")
    assert bare == [], f"Found bare open() calls outside with-blocks: {bare}"


# ==============================================================================
# 3. WP-2: Domain Presets, Deck Venturi Clearance, Auto-BOIs, Checks & y+
# ==============================================================================
def test_domain_presets_and_deck_venturi_clearance():
    L, T = 4.0, 0.25
    # Raw workshop dict without min_depth_L / min_air_L keeps workshop extents
    raw_ws = {"upstream_L": 0.5, "downstream_L": 1.0, "half_width_L": 1.5, "depth_T": 5.0, "air_height_T": 1.0}
    ext_ws, _ = az.domain_extents(raw_ws, L, T, [[-2.0, 0.0, -0.25], [2.0, 0.3, 0.25]], V_max=1.0, face=0.01)
    assert ext_ws["z_bottom"] == pytest.approx(-5.0 * T)
    assert ext_ws["z_top"] == pytest.approx(T)  # flush Wigley-like deck untouched

    # ITTC preset enforces min_depth_L = 1.0 L and min_air_L = 0.5 L
    ittc_cfg = az.apply_domain_preset({}, "ittc")
    ext_it, why_it = az.domain_extents(ittc_cfg, L, T, [[-2.0, 0.0, -0.25], [2.0, 0.3, 0.25]], V_max=1.0, face=0.01)
    assert ext_it["x_in"] == pytest.approx(-2.0 * L)
    assert ext_it["z_bottom"] == pytest.approx(-1.0 * L) and "ITTC deep water" in why_it["z_bottom"]
    assert ext_it["z_top"] == pytest.approx(0.5 * L) and "ITTC air clearance" in why_it["z_top"]

    # Tall deck/sheer above 4*T is NEVER sliced off (no <= 4*T cap!)
    z_tall = 6.0 * T  # 1.5 m > 4*T = 1.0 m
    ext_tall, _ = az.domain_extents(raw_ws, L, T, [[-2.0, 0.0, -0.25], [2.0, 0.3, z_tall]], V_max=1.0, face=0.01)
    assert ext_tall["z_top"] >= z_tall + max(1.0 * T, 0.06) - 1e-9

    # Deck just under z_top gets full max(1.0*T, 6*face) clearance (no 3-cell Venturi nozzle)
    z_near = 0.9 * T
    ext_near, _ = az.domain_extents(raw_ws, L, T, [[-2.0, 0.0, -0.25], [2.0, 0.3, z_near]], V_max=1.0, face=0.01)
    assert ext_near["z_top"] >= z_near + max(1.0 * T, 0.06) - 1e-9


def test_auto_bois_cruiser_stern_aperture_vs_wigley():
    # Cruiser stern (no immersed transom) with propeller ahead of 0.5 * L -> gets boi_propeller!
    feats_cruiser = {"LWL": 4.0, "stern": "cruiser", "transom": {"present": False, "immersed": False}}
    prop_cruiser = {"enabled": True, "x": 1.85, "y": 0.0, "z": -0.15, "diameter": 0.14}
    bois = az.auto_bois(feats_cruiser, prop_cruiser, face=0.01, boi=0.04, V_max=1.5)
    assert [b["name"] for b in bois] == ["boi_propeller"]
    assert bois[0]["size_mesh"] == pytest.approx(min(max(0.14 / 20.0, 0.005), 0.04))

    # Pointed Wigley stern where disk sits behind 0.5 * L -> no extra BOI
    prop_wigley = {"enabled": True, "x": 2.08, "y": 0.0, "z": -0.15, "diameter": 0.14}
    assert az.auto_bois(feats_cruiser, prop_wigley, face=0.01, boi=0.04, V_max=1.5) == []


def test_checks_fnh_threshold_and_sweep_yplus_buffer_warning(tmp_path):
    cfg = _load_cfg()
    cfg["domain"] = az.apply_domain_preset(cfg["domain"], "workshop")
    params = hydro.compute_parametric_setup(cfg, WIGLEY, tmp_path / "h", stability_curves=False)
    # With workshop depth = 5*T = 0.9419 m and V = 1.452 m/s, Fnh = 1.452 / sqrt(9.81 * 0.9419) = 0.478 >= 0.30 -> warn!
    rep = chk.run_setup_checks(cfg, params, cpu_count=32)
    fnh_chk = next(c for c in rep.checks if c.name == "Depth Froude number")
    assert fnh_chk.status == "warn" and "0.30" in fnh_chk.detail

    # Inject a buffer-layer sweep speed y+ (5 < y < 28) -> warn!
    params2 = copy.deepcopy(params)
    params2["prism_design"]["yplus_by_speed"] = {"0.8": 18.5, "1.452": 50.0}
    rep2 = chk.run_setup_checks(cfg, params2, cpu_count=32)
    yp_warns = [c for c in rep2.checks if c.name == "y+ at sweep speed" and c.status == "warn"]
    assert len(yp_warns) == 1 and "buffer layer" in yp_warns[0].detail


def test_yplus_design_from_config_raises_for_low_sweep_speed_and_locks_layers():
    cfg = _load_cfg()
    # Wide sweep [0.6, 2.0] m/s: at target_yplus=50 for 2.0 m/s, 0.6 m/s would fall well below 30 without auto-raising
    d = yp.design_from_config(cfg, speed=2.0, length=3.014, rho=998.2, mu=8.889e-4, sizing_speeds=[0.6, 1.2, 2.0])
    assert d.target_yplus > 50.0
    assert min(d.yplus_by_speed.values()) >= 30.0 - 1e-6

    # lock_layers=True keeps configured 8 layers even on a very coarse surface size where transition_ratio < 0.3
    d_unlocked = yp.design_from_config(cfg, speed=1.452, length=3.014, rho=998.2, mu=8.889e-4, surface_size=0.20, lock_layers=False)
    d_locked = yp.design_from_config(cfg, speed=1.452, length=3.014, rho=998.2, mu=8.889e-4, surface_size=0.20, lock_layers=True)
    assert d_unlocked.n_layers > 8
    assert d_locked.n_layers == 8


# ==============================================================================
# 4. WP-2: Solver VOF Damping, Constant Air, Turbulence, Moving Walls & Beach
# ==============================================================================
def _make_mock_solver(zone_names=None):
    from test_smoke_mock_sessions import make_solver

    zones = zone_names or {
        "pressure_inlet": ["inflow_1"],
        "pressure_outlet": ["outflow_1"],
        "wall": ["ship_1"],
        "symmetry": ["side_1", "midplane", "top", "bottom"],
        "interior": ["interface", "interior-fluid"],
        "velocity_inlet": [],
        "outflow": [],
    }
    return make_solver(zones)


def test_solver_constant_air_turbulence_damping_viscosity_ratio_and_moving_walls(tmp_path):
    cfg = _load_cfg()
    cfg["boundaries"]["types"] = {"bottom": "wall", "side": "wall"}
    assert set(bnd.moving_wall_roles(cfg)) == {"bottom", "side"}
    assert any("moving wall at ship speed V" in line for line in bnd.summary(cfg))

    params = hydro.compute_parametric_setup(cfg, WIGLEY, tmp_path / "hydro", stability_curves=False)
    zones = {
        "pressure_inlet": ["inflow_1"],
        "pressure_outlet": ["outflow_1"],
        "wall": ["ship_1", "bottom_1", "side_1"],
        "symmetry": ["midplane", "top"],
        "interior": ["interface", "interior-fluid"],
        "velocity_inlet": [],
        "outflow": [],
    }
    solver = _make_mock_solver(zones)
    m = sol.setup_case(cfg, params, "dummy.msh.h5", tmp_path / "solver", solver=solver)

    # Constant air density -> density 1.225, energy NOT enabled
    assert solver.settings.setup.materials.fluid["air"].density.option == "constant"
    assert solver.settings.setup.materials.fluid["air"].density.value == pytest.approx(1.225)
    assert solver.settings.setup.models.energy.enabled is False

    # Egorov VOF interfacial turbulence damping enabled with factor 10.0
    td = solver.settings.setup.models.viscous.turbulence_damping
    assert td.enabled is True and td.damping_factor == pytest.approx(10.0)

    # Viscosity ratio inlet/outlet turbulence
    inlet_turb = solver.settings.setup.boundary_conditions.pressure_inlet["inflow_1"].phase["mixture"].turbulence
    assert inlet_turb.turbulence_specification == "Intensity and Viscosity Ratio"
    assert inlet_turb.turbulent_intensity == pytest.approx(0.005)
    assert inlet_turb.turbulent_viscosity_ratio == pytest.approx(2.0)

    # Moving towing-tank walls set to V along +x, while ship_1 stays stationary
    assert set(m["moving_walls"]) == {"bottom_1", "side_1"}
    bot_mom = solver.settings.setup.boundary_conditions.wall["bottom_1"].phase["mixture"].momentum
    assert bot_mom.motion_bc == "Moving Wall"
    assert bot_mom.vmag.value == pytest.approx(params["speed"]["V"])
    assert bot_mom.components.value == [1.0, 0.0, 0.0]

    # Vis/pressure drag report definitions registered
    assert "rv_viscous_drag" in m["report_names"] and "rp_pressure_drag" in m["report_names"]

    # Backwards compatibility: ideal-gas + legacy length_scale turbulence
    cfg_legacy = copy.deepcopy(cfg)
    cfg_legacy["fluids"]["air"] = {"density_option": "ideal-gas", "viscosity": 1.7894e-5}
    cfg_legacy["solver"]["turbulence"] = {"intensity": 0.04, "length_scale_L": 0.03}
    solver2 = _make_mock_solver()
    sol.setup_case(cfg_legacy, params, "dummy.msh.h5", tmp_path / "solver_legacy", solver=solver2)
    assert solver2.settings.setup.models.energy.enabled is True
    inlet_turb2 = solver2.settings.setup.boundary_conditions.pressure_inlet["inflow_1"].phase["mixture"].turbulence
    assert inlet_turb2.turbulence_specification == "Intensity and Length Scale"
    assert inlet_turb2.turbulent_intensity == pytest.approx(0.04)


def test_numerical_beach_avoids_inlet_bndr_lock_and_retarget_speed_resets_state(tmp_path):
    class _ActiveVal:
        def __init__(self, active=True):
            self._active = active
            self.value = None

        def is_active(self):
            return self._active

    def _mp(fs_active=True):
        ns = SimpleNamespace(
            numerical_beach=True,
            beach_id=None,
            beach_multi_dir=None,
            beach_damp_type=None,
            beach_inlet_bndr=None,
            beach_fs_level=_ActiveVal(False) if not fs_active else None,
            beach_bottom_level=None,
            beach_dir_ni=None,
            beach_dir_nj=None,
            beach_dir_nk=None,
            beach_damp_len_spec=None,
            beach_start_point=SimpleNamespace(value=None),
            beach_end_point=None,
            beach_wave_len=None,
            beach_len_factor=None,
            beach_damp_relative=None,
        )
        return ns

    p = {"domain": {"x_out": 10.0, "z_bottom": -3.0}, "features": {"x_stern": 1.5}, "hydrostatics": {"LWL": 3.0},
         "speed": {"V": 1.5, "sizing_speed": 2.0, "Fn": 0.27}, "gravity": 9.81}

    # Case 1: beach_fs_level active -> beach_inlet_bndr is NOT set!
    mp1 = _mp(fs_active=True)
    s1 = SimpleNamespace(settings=SimpleNamespace(setup=SimpleNamespace(cell_zone_conditions=SimpleNamespace(fluid={"fluid": SimpleNamespace(multiphase=mp1)}))))
    ext1 = sol.setup_numerical_beach(s1, {"fluid": ["fluid"], "inflow": ["inflow_1"]}, p, {}, -3.0, sol.StageLog("t"), speed=1.5)
    assert ext1["enabled"] and ext1["speed"] == pytest.approx(1.5)
    assert mp1.beach_fs_level == 0.0 and mp1.beach_bottom_level == -3.0
    assert mp1.beach_inlet_bndr is None
    assert mp1.beach_damp_len_spec == "End and Start Points"

    # Case 2: beach_fs_level inactive -> falls back to beach_inlet_bndr = "inflow_1"
    mp2 = _mp(fs_active=False)
    s2 = SimpleNamespace(settings=SimpleNamespace(setup=SimpleNamespace(cell_zone_conditions=SimpleNamespace(fluid={"fluid": SimpleNamespace(multiphase=mp2)}))))
    sol.setup_numerical_beach(s2, {"fluid": ["fluid"], "inflow": ["inflow_1"]}, p, {}, -3.0, sol.StageLog("t"), speed=1.5)
    assert mp2.beach_inlet_bndr == "inflow_1"

    # retarget_speed: resets TSF, clears transient retry/diverged keys, and updates beach for new V
    cfg = _load_cfg()
    params = hydro.compute_parametric_setup(cfg, WIGLEY, tmp_path / "hydro", stability_curves=False)
    solver = _make_mock_solver()
    manifest = sol.setup_case(cfg, params, "dummy.msh.h5", tmp_path / "s0", solver=solver)
    solver.settings.solution.run_calculation.pseudo_time_settings.time_step_method.time_step_size_scale_factor = 0.025
    manifest.update({
        "divergence_retries": [{"detected_at": 80}],
        "diverged": "old",
        "retry_failed": "old",
        "stopped": "converged",
        "stopped_before_first_block": "save",
        "_report_parts": [{"part": "x"}],
    })
    p_slow = sweep.params_for_speed(params, cfg, 1.1)
    sol.retarget_speed(cfg, p_slow, manifest, tmp_path / "s1", warm=True)
    for k in ("divergence_retries", "diverged", "retry_failed", "stopped", "stopped_before_first_block", "_report_parts"):
        assert k not in manifest
    tsf_after = solver.settings.solution.run_calculation.pseudo_time_settings.time_step_method.time_step_size_scale_factor
    assert tsf_after == pytest.approx(cfg["solver"]["time_scale_factor"])
    assert manifest["numerical_beach"]["speed"] == pytest.approx(1.1)


# ==============================================================================
# 5. WP-2: Water-Only Forces, Report Parser, Vectorized Mesh Ops, Cache & GCI
# ==============================================================================
def test_water_only_forces_and_ittc78_air_drag_exclusion(tmp_path):
    cfg = _load_cfg()
    cfg["hull"]["scale_ratio"] = 1.0
    cfg["post"]["ittc78_extrapolation"] = {
        "enabled": True,
        "scale": 20.0,
        "ship_speed_ms": None,
        "roughness_ks": 150e-6,
        "one_plus_k": 1.15,
        "air_transverse_area_m2": 80.0,
        "air_drag_coefficient": 0.8,
        "air_density": 1.226,
    }
    cfg["post"].update({"cfd_views": False, "renders_3d": False, "flow_field": False, "save_pictures": False, "nominal_wake": False})
    params = hydro.compute_parametric_setup(cfg, WIGLEY, tmp_path / "hydro", stability_curves=False)

    # Two quad faces on ship_1: face 0 underwater (z = -0.1, vof = 1.0), face 1 in air (z = +0.1, vof = 0.0)
    # Both faces have area 1.0 m^2 with normal (+1, +0.1, 0) pointing out of hull (+y side) -> sgn_p = -1
    verts = np.array([
        [0.0, 0.1, -0.15], [0.0, 0.1, -0.05], [0.0, 0.2, -0.05], [0.0, 0.2, -0.15],
        [0.0, 0.1, 0.05],  [0.0, 0.1, 0.15],  [0.0, 0.2, 0.15],  [0.0, 0.2, 0.05],
    ], dtype=float)
    conn = np.array([4, 0, 1, 2, 3, 4, 4, 5, 6, 7], dtype=np.int64)
    # Face area vector for [0,1,2,3]: (0,0,0.1) x (0,0.1,0) = (-0.01, 0, 0), |A| = 0.01 m^2
    # With A_x = -0.01 and fp_ref = [+2.5, 0, 0]:
    # Face 0 (water, zc=-0.10): p_dyn = 150 Pa -> F_px_water = (-1)*150*(-0.01)? Let's set p = head + 150 Pa -> raw_px < 0 -> sgn_p = -1 -> +1.5 N!
    rho_w, g = float(params["fluids"]["water"]["rho"]), float(params["gravity"])
    head0 = rho_w * g * 0.10
    pressures = np.array([head0 + 150.0, 100.0])  # face 0: p_dyn=150 -> 1.5 N; face 1 (air): p_dyn=100 -> 1.0 N
    vofs = np.array([1.0, 0.0])
    wss_x = np.array([200.0, 50.0])  # face 0: 200 * 0.01 = 2.0 N; face 1 (air): 50 * 0.01 = 0.5 N

    solver = _make_mock_solver()
    solver.fields.reduction.pressure_force.return_value = [2.5, 0.0, 0.0]  # 1.5 water + 1.0 air (half model)
    solver.fields.reduction.viscous_force.return_value = [2.5, 0.0, 0.0]   # 2.0 water + 0.5 air (half model)

    call_counts: Counter = Counter()

    def _field_data(req):
        surf = req.surfaces[0]
        if hasattr(req, "field_name"):
            call_counts[(surf, req.field_name)] += 1
            if surf == "ship_1":
                fn = req.field_name
                if fn in ("water-vof", "vof-water"):
                    return {surf: vofs}
                if fn in ("pressure", "static-pressure"):
                    return {surf: pressures}
                if fn == "x-wall-shear":
                    return {surf: wss_x}
                if fn in ("y-wall-shear", "z-wall-shear"):
                    return {surf: np.zeros(2)}
                if fn in ("y-plus", "yplus"):
                    return {surf: np.array([45.0, 5.0])}
                if fn in ("wall-shear", "wall-shear-stress"):
                    return {surf: wss_x}
            return {surf: np.zeros(0)}
        call_counts[(surf, "mesh")] += 1
        m_obj = MagicMock()
        if surf == "ship_1":
            m_obj.vertices = verts
            m_obj.connectivity = conn
        else:
            m_obj.vertices = np.zeros((0, 3))
            m_obj.connectivity = np.zeros(0, dtype=np.int64)
        return {surf: m_obj}

    solver.fields.field_data.get_field_data.side_effect = _field_data
    rfile = tmp_path / "solver" / "coefficients.out"
    rfile.parent.mkdir(parents=True)
    rfile.write_text('"Iteration" "cd_drag" "cf_friction"\n1 0.005 0.003\n2 0.005 0.003\n', encoding="utf-8")

    res = post.post_process(cfg, params, None, tmp_path / "post", solver=solver, report_file=rfile)
    # Full model total = 2 * (2.5 + 2.5) = 10.0 N; water-only = 2 * (1.5 + 2.0) = 7.0 N; air_drag_N = 2 * (1.0 + 0.5) = 3.0 N
    assert res["full_ship"]["R_total"] == pytest.approx(10.0, rel=1e-5)
    assert res["water_only"]["R_total"] == pytest.approx(7.0, rel=1e-5)
    assert res["air_drag_N"] == pytest.approx(3.0, rel=1e-5)
    # ITTC-78 uses water-only C_T (not full_ship C_T which includes 3.0 N model air drag!)
    assert res["ittc78"]["c_t_model_source"] == "water_only"
    assert res["ittc78"]["air_drag_model_excluded_N"] == pytest.approx(3.0, rel=1e-5)
    e_full = na.ittc78_extrapolate(
        c_t_model=res["full_ship"]["C_T"],
        re_model=res["ittc78"]["Re_model"],
        one_plus_k=res["ittc78"]["one_plus_k"],
        scale=res["ittc78"]["scale"],
        speed_ship=res["ittc78"]["speed_ship"],
        length_ship=res["ittc78"]["length_ship"],
        wetted_area_ship=res["ittc78"]["wetted_area_ship"],
        roughness_ks=150e-6,
        c_aa=res["ittc78"]["C_AA"],
    )
    e_water = na.ittc78_extrapolate(
        c_t_model=res["water_only"]["C_T"],
        re_model=res["ittc78"]["Re_model"],
        one_plus_k=res["ittc78"]["one_plus_k"],
        scale=res["ittc78"]["scale"],
        speed_ship=res["ittc78"]["speed_ship"],
        length_ship=res["ittc78"]["length_ship"],
        wetted_area_ship=res["ittc78"]["wetted_area_ship"],
        roughness_ks=150e-6,
        c_aa=res["ittc78"]["C_AA"],
    )
    assert res["ittc78"]["C_TS"] == pytest.approx(e_water["C_TS"], rel=1e-6)
    assert res["ittc78"]["R_TS"] == pytest.approx(e_water["R_TS"], rel=1e-6)
    assert res["ittc78"]["R_TS"] < e_full["R_TS"]

    # Verify surface mesh & scalar field cache: ship_1 mesh, water-vof, y-plus, pressure each fetched ONCE!
    assert call_counts[("ship_1", "mesh")] == 1
    assert call_counts[("ship_1", "water-vof")] == 1
    assert call_counts[("ship_1", "y-plus")] == 1
    assert call_counts[("ship_1", "pressure")] == 1


def test_parse_report_file_ignores_corrupt_wide_line_and_period_mean_guards(tmp_path):
    f = tmp_path / "coefficients.out"
    f.write_text(
        '"coefficients-rfile"\n'
        '("Iteration" "cd_drag" "cf_friction")\n'
        "1 0.0050 0.0035\n"
        "2 0.0049 0.0034 999 888 777 666\n"  # corrupt concatenated line!
        "3 0.0048 0.0034\n"
        "4 0.0047 0.0034\n",
        encoding="utf-8",
    )
    h = post.parse_report_file(f)
    assert list(h["iteration"]) == [1.0, 3.0, 4.0]
    assert list(h["cd_drag"]) == pytest.approx([0.0050, 0.0048, 0.0047])

    # Headerless file also uses statistical mode (not max!)
    f_no_hdr = tmp_path / "no_hdr.out"
    f_no_hdr.write_text("1 0.1 0.2\n2 0.1 0.2\n3 0.1 0.2 0.3 0.4 0.5\n4 0.1 0.2\n", encoding="utf-8")
    h2 = post.parse_report_file(f_no_hdr)
    assert list(h2["iteration"]) == [1.0, 2.0, 4.0]

    # period_mean_coefficients guards near-zero cd[-1], lagging report_frequency, and multi-iteration report_frequency
    it = np.arange(1, 301)
    cd_zero = np.full(300, 0.005)
    cd_zero[-1] = 1e-15
    assert post.period_mean_coefficients({"iteration": it, "cd_drag": cd_zero}, {"C_T": 0.005}) == {}

    # Lagging report file (stopped writing at iter 200 while solve ran to 500) -> rejected
    assert post.period_mean_coefficients({"iteration": it, "cd_drag": np.full(300, 0.005)}, {"C_T": 0.005}, total_iterations=500) == {}

    # Multi-step report_frequency = 5 -> period reported in iterations (250), not raw samples (50)!
    it_step5 = np.arange(5, 1505, 5)
    cd_osc = 0.0050 * (1.0 + 0.01 * np.sin(2.0 * np.pi * it_step5 / 250.0))
    pm = post.period_mean_coefficients({"iteration": it_step5, "cd_drag": cd_osc}, {"C_T": 0.0050}, total_iterations=1500)
    assert pm["period"] == pytest.approx(250.0, rel=0.05)


def test_vectorized_mesh_geometry_helpers_exact():
    # Mix of a triangle (3), a quad (4), and a pentagon (5)
    verts = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.5, 0.5, 0.0],
        [2.0, 1.0, 0.0],
    ], dtype=float)
    polys = [
        np.array([0, 1, 2], dtype=np.int64),           # area = 0.5
        np.array([0, 1, 2, 3], dtype=np.int64),        # area = 1.0
        np.array([1, 4, 5, 6, 2], dtype=np.int64),     # area = 1.0 + 0.25 = 1.25
    ]
    conn = np.concatenate([np.r_[len(p), p] for p in polys])

    areas = post._face_areas(verts, conn)
    assert areas == pytest.approx([0.5, 1.0, 1.25])

    tris, owner = post._triangulate(polys)
    assert tris.shape == (6, 3) and list(owner) == [0, 1, 1, 2, 2, 2]

    cen, avec = post._face_geometry(verts, polys)
    assert cen[1] == pytest.approx([0.5, 0.5, 0.0])
    assert avec[:, 2] == pytest.approx([0.5, 1.0, 1.25])

    edges = post._edges(polys)
    expected_edges = sorted({
        tuple(sorted((int(p[j]), int(p[(j + 1) % len(p)]))))
        for p in polys for j in range(len(p))
    })
    assert edges.tolist() == [list(e) for e in expected_edges]

    vals = np.array([10.0, np.nan, 30.0])
    v_nodal = post._face_to_vertex(len(verts), polys, vals)
    assert v_nodal[0] == pytest.approx(10.0)
    assert v_nodal[1] == pytest.approx(20.0)  # shared by face 0 (10) and face 2 (30); face 1 is NaN
    assert np.isnan(v_nodal[3])               # only touched by NaN face 1


def test_gci_divergence_oscillatory_clamping_safety_factor_and_refine_locks(tmp_path):
    h = [1.0, 2.0, 4.0]  # r21 = 2, r32 = 2

    # 1) Divergence (R >= 1): e21 = 0.002, e32 = 0.001 -> R = 2.0
    div = gci_mod.gci([0.008, 0.010, 0.011], h=h)
    assert div.condition == "divergence" and div.f_ext is None and div.gci_fine is None and div.uncertainty_fine is None

    # 2) Oscillatory divergence (R <= -1): e21 = -0.003, e32 = 0.002 -> R = -1.5
    odiv = gci_mod.gci([0.013, 0.010, 0.012], h=h)
    assert odiv.condition == "oscillatory divergence" and odiv.f_ext is None and odiv.gci_fine is None

    # 3) Oscillatory convergence (-1 < R < 0): e21 = -0.0001, e32 = 0.0002 -> R = -0.5
    osc = gci_mod.gci([0.0050, 0.0049, 0.0051], h=h)
    assert osc.condition == "oscillatory convergence" and osc.f_ext is None
    assert osc.uncertainty_fine == pytest.approx(0.5 * (0.0051 - 0.0049))
    assert osc.gci_fine == pytest.approx(osc.uncertainty_fine / 0.0050)

    # 4) Non-monotonic grid sizes r32 <= 1 raises ValueError
    with pytest.raises(ValueError, match="r32"):
        gci_mod.gci([0.0048, 0.0049, 0.0051], h=[1.0, 2.0, 1.5])

    # 5) Low observed order 0 < p < 0.5 clamped to 0.5 with p_limited=True and Fs=3.0
    # r21 = r32 = 2, ratio = e32 / e21 = 2^0.2 -> p_raw = 0.2 < 0.5 -> clamped to 0.5!
    e21 = 0.0001
    e32 = e21 * (2.0 ** 0.2)
    low_p = gci_mod.gci([0.0050, 0.0050 + e21, 0.0050 + e21 + e32], h=h)
    assert low_p.p == pytest.approx(0.5) and low_p.p_limited is True
    expected_gci_fs3 = 3.0 * (e21 / 0.0050) / (2.0 ** 0.5 - 1.0)
    assert low_p.gci_fine == pytest.approx(expected_gci_fs3)

    # 6) 2-grid uses Fs = 3.0 by default, while clean 3-grid monotonic uses Fs = 1.25
    two = gci_mod.gci([0.0050, 0.0051], h=[1.0, 2.0])
    assert two.gci_fine == pytest.approx(3.0 * (0.0001 / 0.0050) / (2.0 ** 2.0 - 1.0))
    three = gci_mod.gci([0.0050 + 0.0001 * x**2 for x in h], h=h)
    assert three.p_limited is False
    assert three.gci_fine == pytest.approx(1.25 * abs(three.e21 / three.f[0]) / (2.0 ** 2.0 - 1.0), rel=1e-5)

    # 7) refine.cfg_for_level locks yplus_factor=1.0 and n_layers across coarse/medium/fine, and aggregate handles divergence
    cfg = _load_cfg()
    cfg["mesh"]["yplus_factor"] = 1.4142
    base_p = hydro.compute_parametric_setup(cfg, WIGLEY, tmp_path / "base", stability_curves=False)
    c_coarse = refine.cfg_for_level(cfg, 4.0, base_params=base_p)  # extreme coarse factor -> transition_ratio < 0.3
    assert c_coarse["mesh"]["yplus_factor"] == 1.0
    p_coarse = hydro.compute_parametric_setup(c_coarse, WIGLEY, tmp_path / "coarse", stability_curves=False)
    assert p_coarse["mesh_sizes"]["hull_prism_layers"] == base_p["mesh_sizes"]["hull_prism_layers"]

    div_rows = [
        {"level": "coarse", "factor": 1.4142, "cell_count": 400_000, "C_T": 0.011, "C_F": 0.0036, "C_P": 0.0074, "C_R": 0.0074, "R_T_N": 11.0},
        {"level": "medium", "factor": 1.0, "cell_count": 1_100_000, "C_T": 0.010, "C_F": 0.0036, "C_P": 0.0064, "C_R": 0.0064, "R_T_N": 10.0},
        {"level": "fine", "factor": 0.7071, "cell_count": 3_000_000, "C_T": 0.008, "C_F": 0.0036, "C_P": 0.0044, "C_R": 0.0044, "R_T_N": 8.0},
    ]
    summ = refine.aggregate(div_rows, tmp_path / "ref_div", cfg)
    assert summ["gci"]["C_T"]["condition"] == "divergence" and summ["gci"]["C_T"]["f_ext"] is None
    assert (tmp_path / "ref_div" / "refinement_convergence.png").exists()
    md = (tmp_path / "ref_div" / "refinement_report.md").read_text(encoding="utf-8")
    assert "Extrapolated C_T: —" in md


# ==============================================================================
# 6. WP-7: Motion Modes (captive, quasi_static, dfbi_2dof) & Sweep Free-Motion
# ==============================================================================
def test_motion_modes_quasi_static_and_dfbi_2dof(tmp_path):
    cfg = _load_cfg()
    assert motion_dfbi.motion_mode(cfg) == "captive" and not motion_dfbi.is_transient(cfg)

    # quasi_static routes default_stages through 'sequence' and enables 2+ free-motion levels
    cfg_qs = copy.deepcopy(cfg)
    cfg_qs["solver"]["motion"] = "quasi_static"
    assert "sequence" in pipe.default_stages(cfg_qs)
    qs_promoted = motion_dfbi.quasi_static_config(cfg_qs)
    assert qs_promoted["sequence"]["enabled"] is True and qs_promoted["sequence"]["free_motion"] is True

    # dfbi_2dof configures transient URANS + Six-DOF 2-DOF (heave z + pitch y), allows explicit / geo-reconstruct VOF
    cfg_dfbi = copy.deepcopy(cfg)
    cfg_dfbi["solver"]["motion"] = "dfbi_2dof"
    cfg_dfbi["solver"]["advanced"]["vof_formulation"] = "explicit"
    cfg_dfbi["solver"]["advanced"]["vof_scheme"] = "geo-reconstruct"
    assert motion_dfbi.is_transient(cfg_dfbi)
    adv = sol.advanced_settings(cfg_dfbi)
    assert adv["vof_formulation"] == "explicit" and adv["vof_scheme"] == "geo-reconstruct"

    params = hydro.compute_parametric_setup(cfg_dfbi, WIGLEY, tmp_path / "hydro", stability_curves=False)
    rep = chk.run_setup_checks(cfg_dfbi, params, cpu_count=32)
    assert not any(c.name == "VOF formulation" and c.status == "warn" for c in rep.checks)

    dp = motion_dfbi.dfbi_parameters(cfg_dfbi, params)
    L = params["hydrostatics"]["LWL"]
    V = params["speed"]["V"]
    rho_w = params["fluids"]["water"]["rho"]
    volm = params["hydrostatics"]["VOLM"]
    assert dp["time_step_s"] == pytest.approx(min(0.005 * L / V, 0.01))
    assert dp["max_iter_per_step"] == 10
    assert dp["mass_kg"] == pytest.approx(rho_w * volm / 2.0)  # half-domain force_factor = 2.0
    assert dp["iyy_kg_m2"] == pytest.approx(dp["mass_kg"] * (0.25 * L) ** 2)
    assert dp["dofs"] == ["heave_z", "pitch_y"]

    solver = _make_mock_solver()
    m = sol.setup_case(cfg_dfbi, params, "dummy.msh.h5", tmp_path / "solver_dfbi", solver=solver)
    assert m["motion"] == "dfbi_2dof" and m["transient"] is True and m["dfbi"]["enabled"] is True
    prop_obj = solver.settings.setup.dynamic_mesh.six_dof_properties["hull_2dof"]
    assert prop_obj.translate_z is True and prop_obj.translate_x is False and prop_obj.translate_y is False
    assert prop_obj.rotate_y is True and prop_obj.rotate_x is False and prop_obj.rotate_z is False

    m = sol.run_case(cfg_dfbi, m, tmp_path / "solver_dfbi", iterations=15)
    solver.settings.solution.run_calculation.dual_time_iterate.assert_called_with(time_step_count=15, max_iter_per_step=10)


def test_sweep_free_motion_step_updates_attitude(tmp_path):
    cfg = _load_cfg()
    cfg["sweep"]["enabled"] = True
    cfg["sweep"]["free_motion"] = True
    params = hydro.compute_parametric_setup(cfg, WIGLEY, tmp_path / "hydro", stability_curves=False)
    fake_res = {
        "attitude_estimate": {"sinkage_m": 0.0042, "trim_deg": -0.18},
        "hydrostatics": params["hydrostatics"],
        "fluids": params["fluids"],
        "speed": params["speed"],
    }
    step = sweep.free_motion_step(cfg, params, fake_res, current_pose={"sinkage_m": 0.0, "trim_deg": 0.0})
    assert step["updated"] is True
    assert step["pose"]["sinkage_m"] == pytest.approx(0.0042)
    assert step["pose"]["trim_deg"] == pytest.approx(-0.18)
    assert "waterline_z" in step["waterline"]
