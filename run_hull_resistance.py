#!/usr/bin/env python
"""
run_hull_resistance.py — one command from hull geometry to resistance coefficients.

    python run_hull_resistance.py config.yaml                       # hydro, geometry, mesh, solve, post, report
    python run_hull_resistance.py config.yaml --stages hydro,geometry
    python run_hull_resistance.py config.yaml --stages solve,post --iterations 500
    python run_hull_resistance.py config.yaml --stages continue,post,report --iterations 1000   # 1000 more iterations
    python run_hull_resistance.py config.yaml --stages sweep,report # resistance curve on the existing mesh
    python run_hull_resistance.py config.yaml --stages refine       # coarse/medium/fine mesh study (GCI)
    python run_hull_resistance.py config.yaml --check               # set-up checks only (geometry, sizing, solver)
    python run_hull_resistance.py config.yaml --dry-run             # no Ansys needed

Stages (each writes into <work_dir>/<stage>/ and records its outputs in
<work_dir>/pipeline_state.json so any stage can be re-run on its own):

    hydro     hydrostatics + water baseline  (trimesh; CAD is tessellated with cadquery or PyAnsys Geometry)
    check     set-up checks: geometry, domain, BOIs, mesh sizing / y+, solver, propeller plane, sweep
    geometry  PyAnsys Geometry domain builder (half or full domain) -> .scdocx/.pmdb with named selections
    mesh      PyFluent meshing mode, watertight workflow (free-surface and hull prism layers) -> .msh.h5
    solve     PyFluent solver, VOF open channel + SST, coupled pseudo-transient -> .cas.h5/.dat.h5
    continue  more iterations from the saved state of the solve (its final case+data, or the last autosave of a
              solve that did not finish); the report file and the convergence marks carry on
    post      forces, coefficients, y+ report, nominal wake, free surface, report (.md/.json/.csv/.png)
    sweep     every speed of the sweep on the same mesh -> resistance curve
    refine    coarse / medium / fine meshes -> grid convergence index
    report    Adriti-style PDF report and the interactive HTML report (3-D CFD views, hover graphs,
              CSV/JSON export of every chart) of everything found in the work directory

Every finished single run, sweep and refinement study is recorded in the run
database (database.path, default runs/index.sqlite).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from hullres import checks as chk  # noqa: E402
from hullres import fluent_mpi  # noqa: E402
from hullres import geometry_pygeometry as geo  # noqa: E402
from hullres import hydrostatics as hydro  # noqa: E402
from hullres import meshing_pyfluent as msh  # noqa: E402
from hullres import post_pyfluent as post  # noqa: E402
from hullres import progress  # noqa: E402
from hullres import refine as refine_mod  # noqa: E402
from hullres import rundb  # noqa: E402
from hullres import solver_pyfluent as sol  # noqa: E402
from hullres import sweep as sweep_mod  # noqa: E402

MESH_EXT = {".stl", ".obj", ".ply", ".off"}
CAD_EXT = {".step", ".stp", ".iges", ".igs", ".x_t", ".x_b", ".scdocx", ".scdoc", ".dsco", ".pmdb", ".prt", ".sldprt", ".catpart"}
ALL_STAGES = ["hydro", "check", "geometry", "mesh", "solve", "post", "report"]
SEQUENCE_STAGES = ["hydro", "check", "sequence", "report"]
SWEEP_STAGES = ["hydro", "check", "geometry", "mesh", "sweep", "report"]
FLUENT_STAGES = ("mesh", "solve", "continue", "post", "sweep", "refine", "sequence")   # the stages that start Fluent


ANSYS_NEW_WORK_STAGES = ("geometry", "mesh", "solve", "continue", "sweep", "refine", "sequence")


def _close_session(session, tag: str = "solve") -> None:
    if session is None:
        return
    try:
        session.exit()
    except Exception as exc:
        print(f"[{tag}] Fluent session not closed cleanly: {exc}")
        try:
            getattr(session, "force_exit", lambda: None)()
        except Exception:
            pass
    finally:
        try:
            getattr(progress, "unregister_session", lambda _s: None)(session)
        except Exception:
            pass


def default_stages(cfg: dict, setup_only: bool = False) -> list:
    """The configuration's own run when no stages are given: the mesh sequence it enables, else the speed sweep it
    enables (16 November: with sweep.enabled the command line ran one point only), else one solve.  With
    --setup-only the one solve, which writes the case and stops: the sweep stage has no set-up-only mode."""
    if bool((cfg.get("sequence") or {}).get("enabled")):
        return list(SEQUENCE_STAGES)
    if bool((cfg.get("sweep") or {}).get("enabled")) and not setup_only:
        return list(SWEEP_STAGES)
    if str(((cfg.get("solver") or {}).get("motion") or "captive")).strip().lower() in ("quasi_static", "quasi-static") and not setup_only:
        return list(SEQUENCE_STAGES)
    return list(ALL_STAGES)


def utf8_console() -> None:
    """Stage output contains units and symbols; a piped or cp1252 console must never abort a run."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass


# configuration sections whose values the hydro stage bakes into hull_params.json
HYDRO_SECTIONS = ("hull", "waterline", "speed", "sweep", "gravity", "fluids", "holtrop", "domain", "boundaries", "propeller", "propeller_design")
HYDRO_MESH_KEYS = ("reference_length", "scale_with_length", "auto_size", "cells_per_wavelength", "auto_bois",
                   "size_factor", "yplus_factor", "min_size", "max_size", "face_size_ship", "boi_size",
                   "prism_first_height", "prism_layers", "prism_growth", "growth_rate", "curvature_normal_angle",
                   "adapt_prism_band_to_speed", "prism_band_fraction_of_head", "hull_prisms", "midplane_finer")


def config_fingerprint(cfg: dict) -> str:
    """Hash of everything hull_params.json depends on, so a stale file is noticed before Fluent runs."""
    mesh = cfg.get("mesh") or {}
    solver = cfg.get("solver") or {}
    sub = {k: cfg.get(k) for k in HYDRO_SECTIONS}
    sub["mesh"] = {k: mesh.get(k) for k in HYDRO_MESH_KEYS}
    sub["turbulence"] = solver.get("turbulence")
    sub["numerical_beach"] = solver.get("numerical_beach")
    pw = cfg.get("powering") or {}
    if str(((cfg.get("propeller") or {}).get("model")) or "none").lower() in ("disk", "mrf_blade", "mrf", "blade_mrf"):
        # the working disk / MRF rotor's update mode, thickness and inflow plane shape its refinement cylinder
        sub["powering"] = {k: pw.get(k) for k in ("propeller_update", "thickness_over_D", "inflow_offset_over_D")}
    else:
        sub["powering"] = {"propeller_update": pw.get("propeller_update")}
    return hashlib.sha1(json.dumps(sub, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def resolve_config_paths(cfg: dict, base: Path) -> dict:
    """Relative paths in a project file are taken relative to the folder that holds the file
    (the project root for config.yaml, or base.parent when the config sits in demos/), so the
    command line works from any directory."""
    anchor = base.parent if (base.name.lower() == "demos" and (base.parent / "config.yaml").is_file()) else base

    def fix(section: str, key: str) -> None:
        d = cfg.get(section)
        if isinstance(d, dict) and d.get(key):
            p = Path(str(d[key]))
            if not p.is_absolute():
                cand = base / p
                alt = anchor / p
                d[key] = str(cand if cand.exists() else (alt if alt.exists() or not p.exists() else p.resolve()))
    for section, key in (("hull", "file"), ("hull", "mesh_file"), ("report", "client_logo")):
        fix(section, key)
    ow = (cfg.get("propeller") or {}).get("open_water")
    if isinstance(ow, dict) and ow.get("file") and not Path(str(ow["file"])).is_absolute():
        cand = base / str(ow["file"])
        alt = anchor / str(ow["file"])
        ow["file"] = str(cand if cand.exists() else (alt if alt.exists() or not Path(str(ow["file"])).exists() else Path(str(ow["file"])).resolve()))
    if cfg.get("work_dir") and not Path(str(cfg["work_dir"])).is_absolute():
        cand_w = base / str(cfg["work_dir"])
        cfg["work_dir"] = str(cand_w if cand_w.exists() and anchor == base else (anchor / str(cfg["work_dir"])))
    db = cfg.get("database")
    if isinstance(db, dict) and db.get("path") and not Path(str(db["path"])).is_absolute():
        cand_db = base / str(db["path"])
        db["path"] = str(cand_db if cand_db.exists() and anchor == base else (anchor / str(db["path"])))
    return cfg


def load_state(work: Path) -> dict:
    p = work / "pipeline_state.json"
    if not p.exists():
        return {}
    try:
        state = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as exc:                       # a truncated or hand-edited file must not kill the run
        print(f"[state] {p} is not valid JSON ({exc}); starting from an empty state")
        return {}
    return state if isinstance(state, dict) else {}


def save_state(work: Path, state: dict) -> None:
    progress.atomic_write_text(work / "pipeline_state.json", json.dumps(state, indent=2, default=str))
git push -u origin master

def db_path(cfg: dict) -> Path:
    p = Path((cfg.get("database", {}) or {}).get("path") or "runs/index.sqlite")
    return p if p.is_absolute() else ROOT / p


def stage_hydro(cfg: dict, work: Path, state: dict, dry: bool) -> dict:
    cfg_in = cfg                                  # the configuration as given (the copy below only changes units_scale)
    hull = cfg["hull"]
    cad = Path(hull["file"])
    mesh_file = hull.get("mesh_file")
    if mesh_file and Path(mesh_file).exists():
        surf = Path(mesh_file)
        print(f"[hydro] hull surface for the hydrostatics: {surf} (hull.mesh_file; the geometry stage uses {cad})")
    elif cad.suffix.lower() in MESH_EXT:
        surf = cad
        print(f"[hydro] hull surface for the hydrostatics: {surf}")
    else:
        if mesh_file:
            print(f"[hydro] WARN : hull.mesh_file {mesh_file} not found; the CAD file is tessellated instead")
        surf = work / "hydro" / f"{cad.stem}_tessellated.stl"
        try:  # licence-free path first (cadquery/OpenCascade), PyAnsys Geometry otherwise
            from hullres.cad_tessellate import UnsupportedCadFormat, tessellate_with_cadquery
            tessellate_with_cadquery(cad, surf, float(hull.get("cad_units_scale", 1.0)))
            print(f"[hydro] {cad} tessellated with cadquery -> {surf}")
        except ImportError as exc:
            reason = str(exc) if isinstance(exc, UnsupportedCadFormat) else "install cadquery to do it without a licence"
            if dry:
                print(f"[dry-run] would tessellate {cad} -> {surf} with PyAnsys Geometry ({reason})")
                return state
            print(f"[hydro] tessellating {cad} with PyAnsys Geometry ...")
            geo.tessellate_cad_to_stl(cfg, cad, surf)
        cfg = json.loads(json.dumps(cfg))          # the tessellation is already in metres
        cfg["hull"]["units_scale"] = 1.0
    params = hydro.compute_parametric_setup(cfg, surf, work / "hydro")
    params["config_fingerprint"] = config_fingerprint(cfg_in)
    (work / "hydro" / "hull_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    h = params["hydrostatics"]
    print(f"[hydro] LWL {h['LWL']:.4g} m, T {h['T']:.4g} m, disp {h['DISP']/1000:.4g} t, WSA {h['WSA']:.4g} m^2, "
          f"Fn {params['speed']['Fn']:.4f}, Re {params['speed']['Re']:.3g}; {params['domain']['symmetry']} domain x[{params['domain']['x_in']:.3g},{params['domain']['x_out']:.3g}]")
    pd = params.get("prism_design") or {}
    if pd:
        print(f"[hydro] hull prisms: y+ {pd['target_yplus']:g} at {pd['speed']:.4g} m/s -> first height {pd['first_height']*1e3:.3g} mm, "
              f"{pd['n_layers']} layers, growth {pd['growth']}{' (enabled)' if params['mesh_sizes'].get('hull_prisms_enabled') else ' (not meshed: mesh.hull_prisms.enabled false)'}")
    stb = params.get("stability") or {}
    if stb:
        cg, st = stb["cg"], stb["static"]
        gz = stb.get("gz") or {}
        print(f"[hydro] CG: LCG {cg['lcg']:.4g} m fwd ({cg['lcg_source']}), "
              + (f"KG {cg['kg']:.4g} m -> GM_T {st['GM_T']:.4g} m, GM_L {st['GM_L']:.4g} m" if cg.get("kg") is not None else "KG not given (KM_T " f"{st['KM_T']:.4g} m)")
              + (f"; righting-arm curve to {gz['angles_deg'][-1]:g} deg" if gz.get("angles_deg") else ""))
        for w in st.get("warnings") or []:
            print(f"[hydro] WARN : {w}")
    if params.get("sweep", {}).get("enabled"):
        print(f"[hydro] sweep speeds: {', '.join(f'{v:.4g}' for v in params['sweep']['speeds'])} m/s; mesh sized for {params['sweep']['sizing_speed']:.4g} m/s")
    try:                                          # the hull as it floats, with B, F, M (and G) and the main values
        from hullres import hydro_figure

        png = hydro_figure.figure(work / "hydro" / "hull_cfd_frame_full.stl", params, cfg, work / "hydro" / "hydrostatics.png")
        if png:
            print(f"[hydro] hydrostatics picture: {png}")
    except Exception as exc:
        print(f"[hydro] WARN : hydrostatics picture not drawn: {exc}")
    try:                                          # what the tool found on the hull: ends, stern, bulb, flat bottom, disks
        from hullres import hull_figure

        png = hull_figure.figure(work / "hydro" / "hull_cfd_frame_full.stl", params, work / "hydro" / "hull_as_understood.png")
        if png:
            print(f"[hydro] the hull as understood: {png}")
    except Exception as exc:
        print(f"[hydro] WARN : 'hull as understood' picture not drawn: {exc}")
    state["hull_params"] = str(work / "hydro" / "hull_params.json")
    state["hull_surface_mesh"] = str(surf)
    return state


def _params(state: dict, dry: bool, cfg: dict | None = None) -> dict | None:
    if not state.get("hull_params"):
        if dry:
            print("[dry-run] hull_params.json not available (hydro stage skipped) — nothing more to plan")
            return None
        raise SystemExit("run the hydro stage first (hull_params.json missing)")
    with open(state["hull_params"], encoding="utf-8") as fh:
        params = json.load(fh)
    if cfg is not None and params.get("config_fingerprint"):
        # the last level of a mesh sequence: computed at the pose, for the run's own configuration
        own = (params.get("sequence") or {}).get("user_fingerprint")
        if params["config_fingerprint"] != config_fingerprint(cfg) and own != config_fingerprint(cfg):
            msg = ("hull_params.json was computed for a different configuration (hull, waterline, speed, sweep, fluids, domain, "
                   "mesh sizing, propeller or inlet turbulence changed): re-run the hydro stage (and the mesh when sizes changed)")
            if dry:
                print(f"[dry-run] WARNING: {msg}")
            else:
                raise SystemExit(msg)
    return params


def stage_check(cfg: dict, work: Path, state: dict, dry: bool) -> dict:
    params = _params(state, dry, cfg)
    if params is None:
        return state
    hull = None
    p = work / "hydro" / "hull_cfd_frame_full.stl"
    if p.exists():
        try:
            import trimesh

            hull = trimesh.load(str(p), force="mesh")
        except Exception:
            hull = None
    rep = chk.run_setup_checks(cfg, params, hull=hull)
    (work / "checks").mkdir(parents=True, exist_ok=True)
    (work / "checks" / "setup_checks.json").write_text(json.dumps(rep.as_dicts(), indent=2), encoding="utf-8")
    (work / "checks" / "setup_checks.md").write_text("# Set-up checks\n\n" + rep.markdown() + "\n", encoding="utf-8")
    print(rep.text())
    print(f"[check] {rep.summary()}")
    state["setup_checks"] = str(work / "checks" / "setup_checks.json")
    state["setup_checks_worst"] = rep.worst
    return state


def stage_geometry(cfg: dict, work: Path, state: dict, dry: bool) -> dict:
    params = _params(state, dry, cfg)
    if params is None:
        return state
    cad = Path(cfg["hull"]["file"])
    if cad.suffix.lower() not in CAD_EXT:
        msg = (f"geometry stage needs a CAD solid (STEP/IGES/Parasolid/scdocx); got {cad.suffix}. "
               "Export the hull as STEP or IGES from your 3D CAD system.")
        if dry:
            print(f"[dry-run] {msg}")
            return state
        raise SystemExit(msg)
    if dry:
        geo.dry_run(cfg, params)
        return state
    manifest = geo.build_domain(cfg, params, cad, work / "geometry")
    _compare_hull_boxes(params, manifest, cfg)
    state["geometry_file"] = manifest["preferred_file"]
    state["geometry_manifest"] = str(work / "geometry" / "geometry_manifest.json")
    return state


def _compare_hull_boxes(params: dict, manifest: dict, cfg: dict = None) -> None:
    """Verify that the CAD hull built in the geometry stage has the same CFD-frame extents as the hydrostatics hull
    (within 5 % of LWL, allowing for loose CAD face boxes), whether the hydrostatics came from hull.mesh_file or from
    CAD tessellation."""
    try:
        import numpy as np

        a = np.asarray(params["baseline_adjustment"]["hull_bounds_cfd_frame"], dtype=float)
        b = np.asarray(manifest["hull_bbox_cfd"], dtype=float)
        L = float(params["hydrostatics"]["LWL"])
        dev = np.abs(a - b).max(axis=0)                       # per axis
        if (dev[0] > 0.05 * L) or (dev[2] > 0.05 * L):
            print(f"[geometry] WARNING: the CAD hull extents differ from the hydrostatics hull by up to {dev.max():.4g} m "
                  f"(x {dev[0]:.3g}, y {dev[1]:.3g}, z {dev[2]:.3g} m): hull.mesh_file and hull.file may not be the same hull "
                  "or use different units/scaling — the resistance would be referenced to the wrong hydrostatics")
    except Exception:
        pass


def _named_selections(state: dict):
    if state.get("geometry_manifest") and Path(state["geometry_manifest"]).exists():
        with open(state["geometry_manifest"], encoding="utf-8") as fh:
            return json.load(fh).get("named_selections")
    return None


def stage_mesh(cfg: dict, work: Path, state: dict, dry: bool) -> dict:
    params = _params(state, dry, cfg)
    if params is None:
        return state
    geom = state.get("geometry_file")
    if dry:
        s = params["mesh_sizes"]
        print(f"[dry-run] mesh: unit {s['working_unit']}, min {s['min_size']} m, max {s['max_size']} m, face {s['face_size_ship']} m, "
              f"BOI {s['boi_size']} m, prisms {s['prism_layers']} x h1 {s['prism_first_height']} m GR {s['prism_growth']} on 'interface'"
              + (f"; hull prisms {s['hull_prism_layers']} x h1 {s['hull_prism_first_height']} m GR {s['hull_prism_growth']} (y+ {s['hull_prism_target_yplus']})"
                 if s.get("hull_prisms_enabled") else "; no hull prisms"))
        return state
    if not geom:
        raise SystemExit("run the geometry stage first (or set state geometry_file)")
    manifest = msh.mesh_hull_domain(cfg, params, geom, work / "mesh", named_selections=_named_selections(state))
    state["mesh_file"] = manifest["mesh_file"]
    state["cell_count"] = manifest.get("cell_count")
    return state


def attach_propeller_design(cfg: dict, work: Path, res: Optional[dict] = None) -> Optional[dict]:
    """The run's propeller design data (post/propeller_design.*); the results read again with its summary."""
    try:
        from hullres import propdesign

        if propdesign.run(work, cfg) is not None:
            return json.loads((work / "post" / "resistance_results.json").read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[propeller design] not made: {type(exc).__name__}: {exc}")
    return res


def attach_powering(post_dir: Path, out: dict, cfg: Optional[dict] = None) -> Optional[dict]:
    from hullres import powering as pw_mod

    res = pw_mod.attach(post_dir, out)
    if res is not None and cfg is not None:                 # the design data with the self-propulsion point
        res = attach_propeller_design(cfg, Path(post_dir).parent, res)
    return res


def _is_grpc_stream_crash(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        tok in msg
        for tok in (
            "stream removed",
            "connection reset",
            "10054",
            "wsagetoverlappedresult",
            "socket closed",
            "statuscode.unavailable",
            "failed to connect to all addresses",
            "out of memory",
            "cudamalloc",
            "cuda error",
            "gpgpu",
        )
    )


def stage_solve(cfg: dict, work: Path, state: dict, dry: bool, iterations=None, setup_only=False, should_stop=None) -> dict:
    try:
        return _stage_solve_once(cfg, work, state, dry, iterations=iterations, setup_only=setup_only, should_stop=should_stop)
    except Exception as exc:
        if (
            not dry
            and bool(((cfg.get("solver") or {}).get("gpu", False)))
            and _is_grpc_stream_crash(exc)
        ):
            print(f"[solver] WARN : GPU-enabled Fluent session disconnected ({exc}); automatically recovering on pure CPU MPI...")
            cfg_cpu = json.loads(json.dumps(cfg))
            cfg_cpu.setdefault("solver", {})["gpu"] = False
            return _stage_solve_once(cfg_cpu, work, state, dry, iterations=iterations, setup_only=setup_only, should_stop=should_stop)
        raise


def _stage_solve_once(cfg: dict, work: Path, state: dict, dry: bool, iterations=None, setup_only=False, should_stop=None) -> dict:
    params = _params(state, dry, cfg)
    if params is None:
        return state
    if dry:
        sc = cfg["solver"]
        adv = sol.advanced_settings(cfg)
        ia = (sc.get("interface_adaption") or {})
        print(f"[dry-run] solve: VOF open channel ({adv['vof_scheme']}, {adv['interface_type']}), {adv['turbulence_model']}, coupled pseudo-transient TSF {sc.get('time_scale_factor', 0.1)}, "
              f"{iterations or sc.get('iterations', 3000)} iterations, V {params['speed']['V']} m/s, ref area {params['reference_values']['area']:.5g} m^2 "
              f"({params['domain']['symmetry']} domain); interface adaption {'on, every %s it, level %s' % (ia.get('frequency'), ia.get('max_level')) if ia.get('enabled') else 'off'}")
        return state
    if not state.get("mesh_file"):
        raise SystemExit("run the mesh stage first (or set state mesh_file)")
    m = sol.setup_case(cfg, params, state["mesh_file"], work / "solver")
    # the set-up rewrote the solver manifest, the report file and the transcript: an earlier solve's
    # case+data, post report and run row must not survive a terminate, a crash or Ctrl+C of this one
    for key in ("case_data_final", "iterations_run", "solve_elapsed_s", "post_report", "run_id"):
        state.pop(key, None)
    try:                                        # the licensed session is closed whatever happens below
        state["case_setup"] = m["case_setup"]
        state["report_file"] = m["report_file"]
        m.setdefault("cell_count", state.get("cell_count"))
        if setup_only:
            state["_setup_only"] = True              # the post stage must not pick up an older case+data
        else:
            t0 = time.time()
            from hullres import powering as pw_mod

            if pw_mod.disk_model(cfg):                # a self-propelled run: the bare hull, its post-processing, then the disk
                out = pw_mod.run(cfg, params, m, work / "solver", work / "post", iterations, should_stop=should_stop)
                if out.get("needs_remesh"):           # a propeller below the mesh's floor: a new mesh after this session ends
                    state["_remesh_request"] = out["needs_remesh"]
                    out = dict(out, why=out.get("why") or "the chosen propeller needs a new mesh")
                m = out.get("bare_manifest") or out["manifest"]           # the run's solve is the bare hull's
                stop2 = out["manifest"].get("stopped") if out.get("bare_manifest") else None
                if out.get("bare_manifest") and out["manifest"].get("case_data_final") and stop2 != "discard":
                    state["selfprop_case"] = out["manifest"]["case_data_final"]
                if out.get("results") is not None:
                    state["_post_done"] = True
                    state["post_report"] = str(work / "post" / "resistance_report.md")
                    res = attach_powering(work / "post", out, cfg)
                    if res is not None:
                        _record_single(cfg, work, state, res)
                elif not out.get("powering"):
                    print(f"[powering] the self-propulsion point was not computed: {out.get('why')}")
                if stop2 in ("save", "discard"):                # a stop pressed in phase 2 ends the run like any other
                    state["case_data_final"] = m["case_data_final"]
                    state["solve_elapsed_s"] = time.time() - t0
                    state["iterations_run"] = m.get("iterations_run")
                    state["stopped_by_user"] = stop2
                    if stop2 == "discard":                      # the bare hull's result stays; nothing after the solve runs
                        raise progress.StoppedByUser("discard")
            else:
                m = sol.run_case(cfg, m, work / "solver", iterations, should_stop=should_stop)
            if m.get("stopped") == "discard":
                # nothing of this solve is kept: an older case+data must not be post-processed with the new report file
                for key in ("case_setup", "report_file", "case_data_final", "iterations_run", "solve_elapsed_s", "post_report"):
                    state.pop(key, None)
                state["solve_discarded"] = True
                state["_setup_only"] = True
                if m.get("stopped_before_first_block"):
                    state["stopped_before_first_iteration"] = True       # a "save" there keeps nothing either: nothing was computed
                raise progress.StoppedByUser("discard")
            state["case_data_final"] = m["case_data_final"]
            state["solve_elapsed_s"] = time.time() - t0
            state["iterations_run"] = m.get("iterations_run")
            if m.get("stopped") == "converged":
                state["converged_early"] = True
            elif m.get("stopped"):
                state["stopped_by_user"] = m["stopped"]
            if m.get("cell_count"):
                state["cell_count"] = m["cell_count"]
            # post-process in the same session to avoid re-reading the case
            if "post" in state.get("_stages", []) and not state.get("_post_done"):
                progress.report(task="post-processing")
                res = post.post_process(cfg, params, None, work / "post", solver=m["_solver"], report_file=m["report_file"])
                state["post_report"] = str(work / "post" / "resistance_report.md")
                state["_post_done"] = True
                _record_single(cfg, work, state, res)
    finally:
        _close_session(m.get("_solver"), "solve")
    req = state.pop("_remesh_request", None)
    if req:                                         # the first session is closed: the new mesh's own run
        from hullres import remesh

        sub = remesh.run(cfg, work, req, should_stop=should_stop)
        out2 = {"powering": sub.get("powering"), "why": sub.get("why")}
        res = attach_powering(work / "post", out2, cfg)
        if out2["powering"]:
            (work / "post" / "powering.json").write_text(__import__("json").dumps(out2["powering"], indent=1, default=float), encoding="utf-8")
            state["remesh_folder"] = sub.get("folder")
        if res is not None and out2["powering"]:
            print(f"[powering] self-propulsion point from the new mesh ({sub.get('folder')}): {out2['powering'].get('rpm', 0):.4g} rpm")
    return state


def stage_continue(cfg: dict, work: Path, state: dict, dry: bool, iterations=None, should_stop=None) -> dict:
    """More iterations from the saved state of the solve in <work>/solver: the case+data it ended with, or
    the last autosave of a solve that did not finish.  ``--iterations`` (or solver.continue_iterations) is
    the number of iterations to add."""
    params = _params(state, dry, cfg)
    if params is None:
        return state
    n = int(iterations or (cfg.get("solver") or {}).get("continue_iterations") or 500)
    from hullres import powering as pw_mod

    if pw_mod.disk_model(cfg) and not dry:              # the self-propelled phase goes on from its case, data and loop state
        why = pw_mod.cannot_resume(cfg, work / "solver")
        if why:
            raise SystemExit(why)
        print(f"[continue] {n} more iterations of the self-propelled phase")
        t0 = time.time()
        out = pw_mod.resume(cfg, params, work / "solver", work / "post", n, should_stop=should_stop)
        try:
            m = out["manifest"]
            if m.get("stopped") == "discard":
                raise progress.StoppedByUser("discard")
            if out.get("bare_manifest"):
                bm = out["bare_manifest"]
                if bm.get("case_data_final"):
                    state["case_data_final"] = bm["case_data_final"]
                if bm.get("report_file"):
                    state["report_file"] = bm["report_file"]
                state["iterations_run"] = bm.get("iterations_total") or bm.get("iterations_run")
            if m.get("case_data_final"):
                state["selfprop_case"] = m["case_data_final"]
            state["solve_elapsed_s"] = float(state.get("solve_elapsed_s") or 0.0) + time.time() - t0
            if m.get("stopped") and m.get("stopped") != "converged":
                state["stopped_by_user"] = m["stopped"]
            res = attach_powering(work / "post", out, cfg)
            if res is not None:
                _record_single(cfg, work, state, res)
            state["_post_done"] = True
        finally:
            _close_session((out.get("manifest") or {}).get("_solver"), "continue")
        return state
    if pw_mod.disk_model(cfg) and dry:
        print(f"[dry-run] continue: {n} more iterations of the self-propelled phase from solver/selfprop/ (its case, data and loop state)")
        return state
    from hullres import recovery

    journal = recovery.current()
    solver_dir = work / "solver"
    if journal is not None and not dry:
        solver_dir, rs = journal.resume_pair(state)
    else:
        rs = sol.find_restart(solver_dir, state.get("mesh_file"))
    if dry:
        print(f"[dry-run] continue: {n} more iterations from " + (rs["label"] if rs else "nothing: no saved state of a solve in this folder")
              + (f" (not possible: {rs['blocked']})" if rs and rs.get("blocked") else ""))
        return state
    if rs is None:
        raise SystemExit("nothing to continue: no case and data of a solve, and no autosave, in this run folder. Run the solve stage first.")
    if rs.get("blocked"):
        raise SystemExit(f"the solve cannot be continued: {rs['blocked']}")
    t0 = time.time()
    print(f"[continue] {n} more iterations from {rs['label']} ({Path(rs['data']).name})")
    m = sol.continue_case(cfg, solver_dir, n, should_stop=should_stop, restart=rs)
    try:                                        # the licensed session is closed whatever happens below
        if m.get("stopped") == "discard":
            # nothing of the continuation is kept; the state it started from is still the result of this folder
            raise progress.StoppedByUser("discard")
        state["case_data_final"] = m["case_data_final"]
        state["report_file"] = m["report_file"]
        state["solve_elapsed_s"] = float(state.get("solve_elapsed_s") or 0.0) + time.time() - t0
        state["iterations_run"] = m.get("iterations_total") or m.get("iterations_run")
        state["continued_from_iteration"] = (m.get("continued_from") or {}).get("iteration")
        for key in ("post_report", "run_id", "solve_discarded"):      # they describe the state before the continuation
            state.pop(key, None)
        if m.get("stopped") == "converged":
            state["converged_early"] = True
        elif m.get("stopped"):
            state["stopped_by_user"] = m["stopped"]
        if m.get("cell_count"):
            state["cell_count"] = m["cell_count"]
        if "post" in state.get("_stages", []):
            progress.report(task="post-processing")
            res = post.post_process(cfg, params, None, work / "post", solver=m["_solver"], report_file=m["report_file"])
            state["post_report"] = str(work / "post" / "resistance_report.md")
            state["_post_done"] = True
            _record_single(cfg, work, state, res)
    finally:
        _close_session(m.get("_solver"), "continue")
    return state


def _record_single(cfg: dict, work: Path, state: dict, res: dict) -> None:
    try:
        row = rundb.row_from_results(cfg, res, work, kind="single", elapsed_s=state.get("solve_elapsed_s"), cells=state.get("cell_count") or (res.get("mesh") or {}).get("cell_count"))
        state["run_id"] = rundb.record(db_path(cfg), **row)
        print(f"[post] run recorded in {db_path(cfg)} (id {state['run_id']})")
    except Exception as exc:
        print(f"[post] run database not updated: {exc}")


def stage_post(cfg: dict, work: Path, state: dict, dry: bool) -> dict:
    if state.pop("_post_done", False):
        return state
    if state.pop("_setup_only", False):
        print("[post] --setup-only: the case was written but not iterated; nothing to post-process")
        return state
    if state.get("solve_discarded") and not dry:
        raise SystemExit("the last solve was stopped and discarded: run the solve stage again before post-processing")
    params = _params(state, dry, cfg)
    if params is None:
        return state
    if dry:
        pr = params.get("propeller")
        print("[dry-run] post: forces (reduction/report definitions), C_T/C_F/C_P/C_R/C_W, y+ statistics + hull_yplus.vtp, "
              + (f"nominal wake on the disk at x = {pr['x']:.3g} m (D {pr['diameter']:.3g} m), " if pr else "")
              + "free-surface iso-surface, wave profile, report")
        return state
    if not state.get("case_data_final"):
        raise SystemExit("no converged case: run the solve stage first (or set state case_data_final)")
    res = post.post_process(cfg, params, state["case_data_final"], work / "post", report_file=state.get("report_file"))
    res = attach_propeller_design(cfg, work, res)
    state["post_report"] = str(work / "post" / "resistance_report.md")
    _record_single(cfg, work, state, res)
    return state


def stage_sweep(cfg: dict, work: Path, state: dict, dry: bool, iterations=None, should_stop=None) -> dict:
    params = _params(state, dry, cfg)
    if params is None:
        return state
    from hullres import powering as pw_mod

    if pw_mod.disk_model(cfg) and dry:
        print("[dry-run] every speed of the sweep is self-propelled: the bare hull first, then the disk, in the one session")
    L, g = float(params["hydrostatics"]["LWL"]), float(params["gravity"])
    speeds = sweep_mod.speed_list(cfg, L, g, float(params["speed"]["V"]))
    if not speeds:
        msg = "sweep.enabled is false / no speeds defined (set sweep.enabled: true and re-run the hydro stage so the mesh is sized for the top speed)"
        if dry:
            print(f"[dry-run] {msg}")
            return state
        raise SystemExit(msg)
    sizing = float(params["speed"].get("sizing_speed") or params["speed"]["V"])
    if max(speeds) > sizing * (1.0 + 1e-6):
        # the free-surface prism band and the hull prism first height (y+) were sized for `sizing`
        msg = (f"the mesh was sized for V = {sizing:.4g} m/s but the sweep reaches {max(speeds):.4g} m/s: the hull y+ and the "
               "free-surface band would be out of range at the top speed. Set sweep.enabled: true and re-run hydro + mesh.")
        if dry:
            print(f"[dry-run] WARNING: {msg}")
        else:
            raise SystemExit(msg)
    if dry:
        sweep_mod.dry_run(cfg, params)
        return state
    if not state.get("mesh_file"):
        raise SystemExit("run the mesh stage first (or set state mesh_file)")
    t0 = time.time()
    try:
        summary = sweep_mod.run_sweep(cfg, params, state["mesh_file"], work, iterations=iterations, should_stop=should_stop)
    except Exception as exc_sw:
        if bool(((cfg.get("solver") or {}).get("gpu", False))) and _is_grpc_stream_crash(exc_sw):
            print(f"[sweep] WARN : GPU-enabled Fluent session disconnected ({exc_sw}); automatically recovering on pure CPU MPI...")
            cfg_cpu = json.loads(json.dumps(cfg))
            cfg_cpu.setdefault("solver", {})["gpu"] = False
            summary = sweep_mod.run_sweep(cfg_cpu, params, state["mesh_file"], work, iterations=iterations, should_stop=should_stop)
        else:
            raise
    state["sweep_results"] = str(work / "sweep" / "sweep_results.json")
    _record_study_stop(state, summary, "sweep")
    try:
        rows = summary["rows"]
        parent = rundb.record(db_path(cfg), project=cfg.get("project_name"), kind="sweep", work_dir=str(work), hull_file=cfg["hull"]["file"],
                              symmetry=params["symmetry"]["domain"],
                              L=params["hydrostatics"]["LWL"], T=params["hydrostatics"]["T"], displacement_t=params["hydrostatics"]["DISP"] / 1000.0,
                              WSA=params["hydrostatics"]["WSA"], CB=params["hydrostatics"]["CB"], n_points=len(rows), elapsed_s=time.time() - t0,
                              cells=state.get("cell_count"), results_json=state["sweep_results"], config_yaml=yaml.safe_dump(cfg, sort_keys=False))
        for r in rows:
            with open(Path(r["folder"]) / "post" / "resistance_results.json", encoding="utf-8") as fh:
                res = json.load(fh)
            rundb.record(db_path(cfg), **rundb.row_from_results(cfg, res, Path(r["folder"]), kind="sweep-point", parent_id=parent, cells=state.get("cell_count")))
        state["sweep_run_id"] = parent
    except Exception as exc:
        print(f"[sweep] run database not updated: {exc}")
    return state


def stage_refine(cfg: dict, work: Path, state: dict, dry: bool, iterations=None, should_stop=None) -> dict:
    params = _params(state, dry, cfg)
    if params is None:
        return state
    if dry:
        refine_mod.dry_run(cfg, params)
        return state
    if not state.get("geometry_file"):
        raise SystemExit("run the geometry stage first (the refinement study re-meshes the same geometry)")
    t0 = time.time()
    summary = refine_mod.run_refinement(cfg, params, state["geometry_file"], work, named_selections=_named_selections(state), iterations=iterations, should_stop=should_stop)
    state["refinement_results"] = str(work / "refine" / "refinement_results.json")
    _record_study_stop(state, summary, "refine")
    try:
        g = (summary.get("gci") or {}).get("C_T") or {}
        f_ext_raw = g.get("f_ext")
        f_ext_val = float(f_ext_raw) if isinstance(f_ext_raw, (int, float)) and math.isfinite(float(f_ext_raw)) else None
        gci_raw = g.get("gci_fine")
        p_raw = g.get("p")
        gci_str = f"GCI fine {100 * float(gci_raw):.2f} %" if isinstance(gci_raw, (int, float)) and math.isfinite(float(gci_raw)) else "GCI fine n/a"
        p_str = f"p {float(p_raw):.2f}" if isinstance(p_raw, (int, float)) and math.isfinite(float(p_raw)) else "p n/a"
        notes_str = f"{gci_str}, {p_str}, {g.get('condition', '')}".strip(", ")
        parent = rundb.record(db_path(cfg), project=cfg.get("project_name"), kind="refine", work_dir=str(work), hull_file=cfg["hull"]["file"],
                              symmetry=params["symmetry"]["domain"], L=params["hydrostatics"]["LWL"], T=params["hydrostatics"]["T"],
                              V_ms=params["speed"]["V"], Fn=params["speed"]["Fn"], Re=params["speed"]["Re"], n_points=len(summary["levels"]),
                              C_T=f_ext_val, notes=notes_str,
                              elapsed_s=time.time() - t0, results_json=state["refinement_results"], config_yaml=yaml.safe_dump(cfg, sort_keys=False))
        for r in summary["levels"]:
            with open(Path(r["folder"]) / "post" / "resistance_results.json", encoding="utf-8") as fh:
                res = json.load(fh)
            rundb.record(db_path(cfg), **rundb.row_from_results(cfg, res, Path(r["folder"]), kind="refine-level", parent_id=parent, cells=r.get("cell_count"),
                                                                 mesh_factor=r["factor"], notes=r["level"]))
        state["refine_run_id"] = parent
    except Exception as exc:
        print(f"[refine] run database not updated: {exc}")
    return state


def stage_sequence(cfg: dict, work: Path, state: dict, dry: bool, iterations=None, should_stop=None) -> dict:
    """The tow-tank run on a sequence of meshes, coarse to fine, the hull moved to its sinkage and trim between them
    (hullres/sequencing.py).  Replaces the geometry, mesh, solve and post stages: the last level is the run's."""
    from hullres import motion_dfbi
    from hullres import sequencing as seq_mod

    user_fp = config_fingerprint(cfg)
    if not seq_mod.enabled(cfg) and motion_dfbi.motion_mode(cfg) == "quasi_static":
        cfg = motion_dfbi.quasi_static_config(cfg)
    params = _params(state, dry, None) if motion_dfbi.motion_mode(cfg) == "quasi_static" else _params(state, dry, cfg)
    if params is None:
        return state
    if params is not None and params.get("config_fingerprint") and motion_dfbi.motion_mode(cfg) == "quasi_static":
        own = (params.get("sequence") or {}).get("user_fingerprint")
        if params["config_fingerprint"] != user_fp and own != user_fp:
            msg = ("hull_params.json was computed for a different configuration (hull, waterline, speed, sweep, fluids, domain, "
                   "mesh sizing, propeller or inlet turbulence changed): re-run the hydro stage (and the mesh when sizes changed)")
            if dry:
                print(f"[dry-run] WARNING: {msg}")
            else:
                raise SystemExit(msg)
    if params.get("sequence"):                     # hull_params.json holds the last level of an earlier sequence: the rest is kept
        rp = work / "sequence" / "rest_params.json"
        if not rp.exists():
            raise SystemExit("run the hydro stage first (hull_params.json is a level of an earlier mesh sequence)")
        params = json.loads(rp.read_text(encoding="utf-8"))
    if dry:
        seq_mod.dry_run(cfg, params)
        return state
    if Path(cfg["hull"]["file"]).suffix.lower() not in CAD_EXT:
        raise SystemExit("the mesh sequence builds the domain at every pose: hull.file must be a CAD solid (STEP/IGES/Parasolid/scdocx)")
    from hullres import powering as pw_mod

    if pw_mod.disk_model(cfg):
        print("[sequence] self-propelled: the coarse meshes are solved bare; the last mesh bare, then with the disk")
    if (params.get("sweep") or {}).get("enabled"):
        print("[sequence] the speed sweep is not run in a mesh sequence: the design speed only")
    for key in ("case_data_final", "iterations_run", "solve_elapsed_s", "post_report", "run_id", "case_setup", "report_file"):
        state.pop(key, None)
    t0 = time.time()

    def _done(k, n, row):
        att = (f", sinkage {1e3 * row['sinkage_m']:.3g} mm, trim {row['trim_deg']:.3g} deg" if row.get("sinkage_m") is not None else "")
        print(f"[sequence] level {k}/{n} done: {row.get('cell_count') or '?'} cells, {row['iterations']} iterations ({row['ended']}), "
              f"started from {'the previous level' if row['started_from'] == 'interpolated' else 'the initialisation'}, C_T {row.get('C_T') or float('nan'):.5g}{att}")

    summ = seq_mod.run_sequence(cfg, params, work, hydro_fingerprint=params.get("config_fingerprint") or user_fp,
                                user_fingerprint=user_fp, iterations=iterations, should_stop=should_stop, on_level_done=_done)
    final = summ.pop("final", None)
    state["sequence_results"] = str(work / "sequence" / "sequence_results.json")
    stop = summ.get("stop")
    if stop:
        stop = dict(stop, discarded=stop.get("mode") == "discard")
        if stop.get("mode") == "diverged":
            raise SystemExit(f"the mesh sequence ended at level {stop['level']} of {stop['of']}: {stop.get('said')}. The levels before it are in "
                             f"{work / 'sequence'}; lower solver.time_scale_factor and run it again (it goes on from that level)")
        _record_study_stop(state, {"stopped": True, "stop": stop}, "sequence")
    if not final:
        if stop:
            raise progress.StoppedByUser(stop.get("mode") or "stage")
        return state
    m, res = final["manifest"], final["results"]
    state["hull_params"] = str(work / "hydro" / "hull_params.json")
    state["geometry_file"] = final["geometry"].get("file")
    state["geometry_manifest"] = final["geometry"].get("manifest")
    state["mesh_file"] = final["mesh"].get("mesh_file")
    state["cell_count"] = m.get("cell_count") or final["mesh"].get("cell_count")
    state["case_setup"], state["report_file"] = m.get("case_setup"), m.get("report_file")
    if m.get("case_data_final"):
        state["case_data_final"] = m["case_data_final"]
    state["iterations_run"] = m.get("iterations_run")
    state["solve_elapsed_s"] = time.time() - t0
    state["post_report"] = str(work / "post" / "resistance_report.md")
    if m.get("stopped") == "converged":
        state["converged_early"] = True
    elif m.get("stopped"):
        state["stopped_by_user"] = m["stopped"]
    if final.get("powering_out") is not None:             # the last mesh carried the disk
        po = final["powering_out"]
        if po.get("selfprop_case"):
            state["selfprop_case"] = po["selfprop_case"]
        attach_powering(work / "post", po, cfg)
    rp = work / "post" / "resistance_results.json"           # the run's results know the sequence they came from
    try:
        res = json.loads(rp.read_text(encoding="utf-8"))
        res["sequence"] = seq_mod.result_block(summ)
        rp.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    except Exception as exc:
        print(f"[sequence] the sequence was not added to the results: {exc}")
    _record_single(cfg, work, state, res)
    return state


def stage_report(cfg: dict, work: Path, state: dict, dry: bool) -> dict:
    rcfg = cfg.get("report", {}) or {}
    want_pdf, want_html, want_pptx = bool(rcfg.get("pdf", True)), bool(rcfg.get("html", True)), bool(rcfg.get("pptx", True))
    if not dry:                    # theory and CFD side by side (post/theory.json), whichever formats are wanted
        try:
            from hullres import theory

            tp = theory.write(work, cfg=cfg)
            if tp:
                state["theory"] = str(tp)
                print(f"[report] theory and CFD side by side: {tp}")
        except Exception as exc:
            print(f"[report] theory and CFD side by side: not made ({type(exc).__name__}: {exc})")
    if not want_pdf and not want_html and not want_pptx and not dry:
        print("[report] report.pdf, report.html and report.pptx are all false — skipped")
        return state
    if dry:
        kinds = " + ".join(k for k, w in (("PDF", want_pdf), ("interactive HTML", want_html), ("PowerPoint", want_pptx)) if w) or "nothing (every format off)"
        print(f"[dry-run] report: {kinds} from {work} (summary, hull, set-up, results, 3-D CFD views, waves, y+, wake, sweep, refinement, checks, configuration)")
        return state
    checks = None
    p = work / "checks" / "setup_checks.json"
    if p.exists():
        checks = json.loads(p.read_text(encoding="utf-8"))
    written = {}
    errors = []
    if want_pdf:
        progress.report(task="writing the PDF report")
        try:
            from hullres.report_pdf import build_report

            pdf = build_report(cfg, work, checks=checks)
            state["report_pdf"] = written["report_pdf"] = str(pdf)
            print(f"[report] {pdf}")
        except ImportError as exc:
            print(f"[report] reportlab missing ({exc}); run uv sync --all-extras")
        except OSError as exc:
            errors.append(f"PDF: {exc}")
            print(f"[report] the PDF report was not written ({exc}); close it in the other program and rebuild (--stages report / Build reports)")
    if want_html:
        progress.report(task="writing the interactive HTML report")
        try:
            from hullres.report_html import build_html_report

            html = build_html_report(cfg, work, checks=checks)
            state["report_html"] = written["report_html"] = str(html)
            print(f"[report] {html}")
        except OSError as exc:
            errors.append(f"HTML: {exc}")
            print(f"[report] the HTML report was not written ({exc}); close the file in the other program and rebuild")
    if want_pptx:
        progress.report(task="writing the PowerPoint deck")
        try:
            from hullres.report_pptx import build_deck

            deck = build_deck(cfg, work, checks=checks)
            state["report_pptx"] = written["report_pptx"] = str(deck)
            print(f"[report] {deck}")
        except ImportError as exc:
            print(f"[report] python-pptx missing ({exc}); run uv sync")
        except OSError as exc:
            errors.append(f"PowerPoint: {exc}")
            print(f"[report] the PowerPoint deck was not written ({exc}); close it in the other program and rebuild")
    if errors:
        state["report_errors"] = errors
    else:
        state.pop("report_errors", None)
    record_reports(cfg, state, written)
    return state


def record_reports(cfg: dict, state: dict, written: dict) -> None:
    """Store the report paths on the run rows the state knows about (CLI stage and GUI button)."""
    for key in ("run_id", "sweep_run_id", "refine_run_id"):
        if state.get(key) and written:
            try:
                rundb.update(db_path(cfg), int(state[key]), **written)
            except Exception:
                pass


# what one run did: cleared at the start of every run; a dry run leaves the last real run's on disk
OUTCOME_KEYS = ("stopped_by_user", "converged_early", "solve_discarded", "report_errors", "stopped_before_first_iteration",
                "stopped_before_stage", "study_stopped")


def _record_study_stop(state: dict, summary: dict, stage: str) -> None:
    """A sweep or refinement study that a stop ended: what was kept and what was discarded."""
    stop = summary.get("stop") if summary.get("stopped") else None
    if not stop:
        return
    state["study_stopped"] = dict(stop, stage=stage)
    state["stopped_by_user"] = "discard" if stop.get("discarded") else (stop.get("mode") or "stage")
    if not stop.get("kept") and stop.get("before_first_iteration"):
        state["stopped_before_first_iteration"] = True


def run_stages(cfg: dict, stages, dry_run=False, iterations=None, setup_only=False, work: Path | None = None, state: dict | None = None,
               on_stage_start=None, on_stage_done=None, should_stop=None) -> dict:
    """Run the stages in order (used by the command line and by the GUI worker).  ``should_stop``
    is polled between the points of a sweep or refinement study (the GUI's stop button)."""
    work = Path(work or cfg.get("work_dir", "runs/default")).resolve()   # absolute: Fluent runs in its own cwd
    work.mkdir(parents=True, exist_ok=True)
    from hullres import tank, run_provenance, motion_dfbi

    stages = list(stages)
    if not dry_run and any(s in ANSYS_NEW_WORK_STAGES for s in stages):
        if motion_dfbi.motion_mode(cfg) == "overset_6dof_urans":
            raise ValueError("Overset 6DOF is unavailable. Select DFBI 2DOF explicitly for heave and pitch.")
    from hullres import recovery

    journal = recovery.current()
    verified_continuation = "continue" in stages and journal is not None and journal.parent_data is not None
    record_run = not (dry_run or setup_only) and ("solve" in stages or verified_continuation) and "post" in stages
    fingerprint = run_provenance.input_digest(cfg, Path.cwd()) if record_run else None
    result_file = work / "post" / "resistance_results.json"
    previous = result_file.stat().st_mtime_ns if result_file.is_file() else None
    tank.apply(cfg)                               # fresh / sea water by temperature -> the density and viscosity every stage reads
    if not dry_run and any(st in ("hydro", "geometry", "mesh", "solve", "continue", "sweep", "refine", "sequence") for st in stages):
        progress.atomic_write_text(work / "config_run.yaml", yaml.safe_dump(cfg, sort_keys=False))
    state = state if state is not None else load_state(work)
    state["_stages"] = list(stages)
    dispatch = {"hydro": lambda: stage_hydro(cfg, work, state, dry_run), "check": lambda: stage_check(cfg, work, state, dry_run),
                "geometry": lambda: stage_geometry(cfg, work, state, dry_run), "mesh": lambda: stage_mesh(cfg, work, state, dry_run),
                "solve": lambda: stage_solve(cfg, work, state, dry_run, iterations, setup_only, should_stop), "post": lambda: stage_post(cfg, work, state, dry_run),
                "continue": lambda: stage_continue(cfg, work, state, dry_run, iterations, should_stop),
                "sweep": lambda: stage_sweep(cfg, work, state, dry_run, iterations, should_stop),
                "refine": lambda: stage_refine(cfg, work, state, dry_run, iterations, should_stop),
                "sequence": lambda: stage_sequence(cfg, work, state, dry_run, iterations, should_stop),
                "report": lambda: stage_report(cfg, work, state, dry_run)}
    for st in stages:
        if st not in dispatch:
            raise SystemExit(f"unknown stage {st}")
    progress.reset(stages, work_dir=None if dry_run else work)         # <work_dir>/progress.json follows the run
    earlier = {k: state.pop(k) for k in OUTCOME_KEYS if k in state}     # one run's outcome: never a previous run's
    for i, st in enumerate(stages):
        t1 = time.time()
        ok = False
        try:
            if on_stage_start:
                on_stage_start(st)                 # the GUI worker raises StoppedByUser here for a skipped stage
            if not dry_run and st in ANSYS_NEW_WORK_STAGES:
                req = (should_stop() if should_stop is not None else None) or stop_mode(work / STOP_FILE_NAME)
                if req in ("save", "discard") or (req == "stage" and i > 0):
                    state["stopped_before_stage"] = st
                    raise progress.StoppedByUser("stage" if i > 0 else req)
            progress.report(stage=st, stage_index=i)
            print(f"\n===== stage: {st} =====")
            state = dispatch[st]()
            if (st == "check" and not dry_run and state.get("setup_checks_worst") == "fail"
                    and any(s in ANSYS_NEW_WORK_STAGES for s in stages[i + 1:])):
                raise ValueError("Setup checks failed. Resolve blocking issues before starting the solver.")
            ok = True
        except progress.StoppedByUser as exc:
            state["stopped_by_user"] = str(exc)
            progress.report(task=f"stopped by the user ({exc})", finished=True, force=True)
            raise
        except KeyboardInterrupt:
            state["stopped_by_user"] = "interrupt"
            progress.report(task="interrupted by the user (Ctrl+C)", finished=True, force=True)
            raise
        except Exception as exc:
            if progress.terminate_requested():         # the GUI's Terminate killed Fluent: a user stop, not a failure
                state["stopped_by_user"] = state.get("stopped_by_user") or "terminate"
                progress.report(task="terminated by the user", finished=True, force=True)
            else:
                progress.report(failed=f"{st}: {exc}", force=True)
            raise
        finally:                                   # a failed stage keeps what it produced (case files, report file)
            disk = {k: v for k, v in state.items() if not k.startswith("_") and not (dry_run and k in OUTCOME_KEYS)}
            if dry_run:
                disk.update(earlier)               # a dry run does not replace the outcome of the last real run
            save_state(work, disk)
            if not dry_run and st in FLUENT_STAGES:
                # MPI processes a Fluent session of this run left running when its exit was cut short; a stage that
                # was stopped, terminated or failed gives its sessions half a minute to end first
                fluent_mpi.sweep(work, wait_s=0.0 if ok else 30.0)
        print(f"===== {st} done in {time.time() - t1:.0f} s =====")
        if on_stage_done:
            on_stage_done(st)
    if not dry_run and any(st in FLUENT_STAGES for st in stages):
        fluent_mpi.sweep(work, wait_s=60.0)        # the last session may still be ending: a minute at most, only then
    if (fingerprint and result_file.is_file() and result_file.stat().st_mtime_ns != previous
            and not state.get("stopped_by_user") and not state.get("solve_discarded")
            and not state.get("stopped_before_first_iteration")):
        run_provenance.write_evidence(work, fingerprint, stages, iterations)
    progress.report(task=None, finished=True, force=True)
    return state


STOP_FILE = "stop.request"
STOP_FILE_NAME = STOP_FILE


def stop_mode(path: Path) -> Optional[str]:
    """Read the stop mode ('stage', 'save' or 'discard') from ``path``; None when absent."""
    p = Path(path)
    ext_fn = getattr(progress, "stop_mode", None)
    if callable(ext_fn):
        try:
            res = ext_fn(p)
            if res in ("stage", "save", "discard") or res is None:
                return res
        except Exception:
            pass
    try:
        word = p.read_text(encoding="utf-8").strip().lower()
    except OSError:
        return None
    return word if word in ("stage", "save", "discard") else "stage"


def clear_stop_file(work: Path, retries: int = 5, delay_s: float = 0.05) -> bool:
    """Remove an earlier run's ``stop.request`` with brief retries for transient Windows file locks."""
    p = Path(work) / STOP_FILE_NAME
    for attempt in range(max(1, int(retries))):
        try:
            p.unlink()
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if attempt + 1 < retries:
                time.sleep(delay_s * (attempt + 1))
    return not p.exists()


def file_stop(work: Path):
    """``should_stop`` of a run on the command line: the word in ``<work_dir>/stop.request`` (stage, save or discard),
    written by whoever wants the run to stop (the GUI, for the designs of a study that run at once)."""
    p = Path(work) / STOP_FILE_NAME

    def _poll():
        return stop_mode(p)
    return _poll


def watch_stop_file(work: Path, every: float = 2.0, interrupt=None) -> threading.Event:
    """While a run of the command line goes, look at ``<work_dir>/stop.request`` every ``every`` seconds.  At the first
    "save" or "discard", ask Fluent to end the running block at the end of the current iteration, as the GUI's Stop
    does for its own run (``progress.interrupt_sessions``); the solve then stops at once instead of at the end of its
    block (17 November, two designs at once: 18 and 20 more iterations, about four minutes).  "stage" lets the stage
    finish, as before.  Set the returned event to end the watch."""
    poll = file_stop(Path(work))
    done = threading.Event()

    def _run():
        while not done.wait(every):
            word = poll()
            if word in ("save", "discard"):
                try:
                    n = (interrupt or progress.interrupt_sessions)()
                except Exception as exc:                # the stop between the blocks still holds
                    print(f"[stop] Fluent could not be asked to stop at the end of the iteration ({exc}); the solve stops at the end of its block")
                    return
                print(f"[stop] stop requested ({word}): {n} Fluent session(s) asked to stop at the end of the current iteration")
                return
    threading.Thread(target=_run, name="stop-file-watch", daemon=True).start()
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--stages", default=None, help="comma list of " + ",".join(ALL_STAGES + ["sweep", "refine", "continue", "sequence"])
                    + f" (default {','.join(ALL_STAGES)}; with sweep.enabled: {','.join(SWEEP_STAGES)}; with sequence.enabled: {','.join(SEQUENCE_STAGES)})"
                    + " (continue,post,report with --iterations N adds N iterations to the solve of this run folder)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; no Ansys products are launched")
    ap.add_argument("--check", action="store_true", help="only run the hydro stage and the set-up checks")
    ap.add_argument("--iterations", type=int, help="override solver.iterations (also per sweep speed / refinement level)")
    ap.add_argument("--setup-only", action="store_true", help="write the case but do not iterate")
    ap.add_argument("--processors", type=int, help="override solver.processor_count (cores for the Fluent solver)")
    ap.add_argument("--mesh-processors", type=int, help="override mesh.processor_count (cores for Fluent Meshing)")
    ap.add_argument("--work-dir", help="override work_dir: where every output of this run is written")
    ap.add_argument("--stop-on", choices=["none", "numerical", "engineering", "either", "both"],
                    help="override solver.convergence.stop_on: stop the solve when the numerical and/or engineering convergence mark is reached (none = full iteration count)")
    ap.add_argument("--quiet-progress", action="store_true", help="do not print the [progress] lines")
    a = ap.parse_args()
    utf8_console()
    cfg_path = Path(a.config).resolve()
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = resolve_config_paths(yaml.safe_load(fh), cfg_path.parent)
    if a.processors:
        cfg.setdefault("solver", {})["processor_count"] = int(a.processors)
    if a.mesh_processors:
        cfg.setdefault("mesh", {})["processor_count"] = int(a.mesh_processors)
    if a.work_dir:
        cfg["work_dir"] = str(Path(a.work_dir).resolve())
    if a.stop_on:
        cfg.setdefault("solver", {}).setdefault("convergence", {})["stop_on"] = a.stop_on
    work = Path(cfg.get("work_dir", "runs/default"))
    if a.stages is None:                          # the configuration's own run: one solve, the sweep or the mesh sequence it enables
        a.stages = ",".join(default_stages(cfg, setup_only=bool(a.setup_only)))
    stages = ["hydro", "check"] if a.check else [s.strip() for s in a.stages.split(",") if s.strip()]
    if not a.quiet_progress:
        progress.add_sink(progress.console_sink())
    clear_stop_file(Path(work))                    # a request of an earlier run of this folder is not this run's
    t0 = time.time()
    watch = watch_stop_file(Path(work).resolve()) if not a.dry_run else threading.Event()
    try:
        state = run_stages(cfg, stages, dry_run=a.dry_run, iterations=a.iterations, setup_only=a.setup_only, work=work,
                           should_stop=file_stop(Path(work).resolve()))
    except progress.StoppedByUser as exc:
        print(f"\nstopped by the user ({exc}) after {time.time() - t0:.0f} s; state: {work / 'pipeline_state.json'}")
        sys.exit(3)
    finally:
        watch.set()
    print(f"\nall stages finished in {time.time() - t0:.0f} s; state: {work / 'pipeline_state.json'}")
    if a.check and state.get("setup_checks_worst") == "fail":
        sys.exit(2)


if __name__ == "__main__":
    main()
