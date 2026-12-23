"""
studies.py — studies of several designs of the same project: speeds, a table of conditions, or hull files.

A study starts from the project as it is (design 1 is the base) and changes only what each design changes: its
speed, draught, trim, displacement or hull file.  Each design runs as an entry of the run queue in a folder of its
own, ``<output folder>_studies/<study>/<nn>_<label>``, with the run the study chose: one mesh, or a mesh sequence
(hullres/sequencing.py).  A study of speeds may instead run all of them on one mesh (the speed sweep, each speed
started from the one before).  The queue carries the runs out one after the other, survives a restart, and runs
again what failed or was stopped.

What a design gives is read from its folder: the resistance and its coefficients, the effective power, the sinkage
and trim of the free hull, the verdict of the sanity limits, the cells and iterations, and the ship's values when
the run was at a scale.  A design's folder holds the fingerprint of the configuration it ran with, so a row whose
inputs have changed since does not show the old result as its own.

Outputs in the study folder: ``study.json`` (the study), ``study_results.csv`` / ``.xlsx`` (the table, folders
relative to the study), ``study_curves.png`` (the resistance, and the sinkage and trim, against speed or design).
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .progress import atomic_write_text

KINDS = {"speeds": "Speeds", "table": "Table of conditions", "hulls": "Hull files"}
RUNS = {"single": "One mesh per design", "sequence": "Mesh sequence per design", "sweep": "One mesh for all speeds"}
INPUT_KEYS = ("speed", "draft", "trim_deg", "drift_deg", "yaw_rate_r_prime", "heel_deg", "displacement_t", "hull_file")
CAD_EXT = {".step", ".stp", ".iges", ".igs", ".x_t", ".x_b", ".scdocx", ".scdoc", ".dsco", ".pmdb", ".prt", ".sldprt", ".catpart"}
UNITS = ("m/s", "kn", "Fn")
SPEED_KEY = {"m/s": "speed_ms", "kn": "speed_knots", "Fn": "froude"}
COLUMNS = [("n", "Design"), ("label", "Label"), ("state", "State"), ("speed", "Speed"), ("draft", "Draught [m]"), ("trim_deg", "Trim [deg]"),
           ("drift_deg", "Drift β [deg]"), ("yaw_rate_r_prime", "Yaw Rate r'"), ("heel_deg", "Heel φ [deg]"),
           ("displacement_t", "Displacement [t]"), ("hull_file", "Hull file"), ("V_ms", "V [m/s]"), ("Fn", "Fn"), ("R_T_N", "R_T [N]"),
           ("Fy_N", "F_y [N]"), ("Mz_Nm", "M_z [N·m]"), ("Mx_Nm", "M_x [N·m]"),
           ("C_T", "C_T"), ("C_F", "C_F"), ("P_E_W", "P_E [W]"), ("sinkage_mm", "Sinkage [mm]"), ("trim_free_deg", "Trim free [deg]"),
           ("R_TS_N", "Ship R_T [N]"), ("P_ES_kW", "Ship P_E [kW]"), ("rpm", "Self-propelled [rpm]"), ("P_D_W", "P_D [W]"),
           ("rpm_S", "Ship [rpm]"), ("P_DS_kW", "Ship P_D [kW]"), ("verdict", "Verdict"), ("cells", "Cells"), ("iterations", "Iterations"),
           ("folder", "Folder")]
NOT_RUN, CHANGED = "not run", "changed since its run"


# --------------------------------------------------------------------------------------
# where a study lives
# --------------------------------------------------------------------------------------
def study_root(work_dir: str | Path) -> Path:
    """The studies of a project: next to its output folder, never inside it."""
    w = Path(work_dir)
    return w.parent / f"{w.name}_studies"


def safe_name(text: str, limit: int = 40) -> str:
    from .runqueue import safe_name as sn

    return sn(text, limit)


def list_studies(root: str | Path) -> List[Path]:
    root = Path(root)
    return sorted((p.parent for p in root.glob("*/study.json")), key=lambda p: p.stat().st_mtime) if root.is_dir() else []


def save(study_dir: str | Path, study: Dict[str, Any]) -> Path:
    d = Path(study_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "study.json"
    atomic_write_text(p, json.dumps(study, indent=1, default=float))
    return p


def load(study_dir: str | Path) -> Dict[str, Any]:
    return json.loads((Path(study_dir) / "study.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# making a study
# --------------------------------------------------------------------------------------
def _num(v) -> Optional[float]:
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    return float(v)


def new_study(cfg: dict, name: str, kind: str, run: str, rows: Sequence[Dict[str, Any]], unit: str = "m/s") -> Dict[str, Any]:
    """A study of ``rows`` (one dict per design: label and any of speed, draft, trim_deg, displacement_t, hull_file)
    on the project configuration ``cfg`` (its base, kept as it is now).  Raises ValueError for what cannot run."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind of study: {kind}")
    if run not in RUNS:
        raise ValueError(f"unknown run of a study: {run}")
    if run == "sweep" and kind != "speeds":
        raise ValueError("one mesh for all designs is only for a study of speeds")
    if unit not in UNITS:
        raise ValueError(f"unknown speed unit: {unit}")
    if not str(name).strip():
        raise ValueError("give the study a name")
    designs = []
    for i, r in enumerate(rows, start=1):
        inp = {k: (_num(r.get(k)) if k != "hull_file" else (str(r.get(k)).strip() or None if r.get(k) else None)) for k in INPUT_KEYS}
        if inp["speed"] is not None and inp["speed"] <= 0:
            raise ValueError(f"design {i}: the speed must be positive")
        if inp["draft"] is not None and inp["draft"] <= 0:
            raise ValueError(f"design {i}: the draught must be positive")
        if inp["displacement_t"] is not None and inp["displacement_t"] <= 0:
            raise ValueError(f"design {i}: the displacement must be positive")
        if inp["draft"] is not None and inp["displacement_t"] is not None:
            raise ValueError(f"design {i}: give a draught or a displacement, not both")
        if inp["hull_file"]:
            hp = Path(inp["hull_file"])
            if hp.suffix.lower() not in CAD_EXT:
                raise ValueError(f"design {i}: {hp.name} is not a CAD solid (STEP, IGES, Parasolid or scdocx): the domain is built from it")
            if not hp.is_file():
                raise ValueError(f"design {i}: {hp} was not found")
            inp["hull_file"] = str(hp.resolve())
        if kind == "speeds" and inp["speed"] is None:
            raise ValueError(f"design {i}: a study of speeds needs a speed in every row")
        if kind == "hulls" and not inp["hull_file"]:
            raise ValueError(f"design {i}: a study of hull files needs a file in every row")
        label = str(r.get("label") or "").strip() or _auto_label(kind, inp, unit, i)
        designs.append({"n": i, "label": label, "inputs": inp})
    if not designs:
        raise ValueError("a study needs at least one design")
    base = copy.deepcopy(cfg)
    return {"version": 1, "name": str(name).strip(), "kind": kind, "run": run, "unit": unit,
            "at_scale": str(((cfg.get("speed") or {}).get("at_scale")) or "model"), "created": time.time(), "base_cfg": base, "designs": designs}


def _auto_label(kind: str, inp: Dict[str, Any], unit: str, i: int) -> str:
    if kind == "hulls" and inp.get("hull_file"):
        return Path(inp["hull_file"]).stem
    bits = []
    if inp.get("speed") is not None:
        bits.append(f"{inp['speed']:g} {unit}")
    if inp.get("draft") is not None:
        bits.append(f"T {inp['draft']:g} m")
    if inp.get("displacement_t") is not None:
        bits.append(f"{inp['displacement_t']:g} t")
    if inp.get("trim_deg") is not None:
        bits.append(f"trim {inp['trim_deg']:g}")
    if inp.get("drift_deg") is not None:
        bits.append(f"beta {inp['drift_deg']:+g} deg")
    if inp.get("yaw_rate_r_prime") is not None:
        bits.append(f"r' {inp['yaw_rate_r_prime']:+g}")
    if inp.get("heel_deg") is not None:
        bits.append(f"phi {inp['heel_deg']:+g} deg")
    return ", ".join(bits) or f"design {i}"


def speed_rows(values: Sequence[float]) -> List[Dict[str, Any]]:
    return [{"speed": float(v)} for v in values]


def maneuvering_coupled_rows(
    drift_deg: Sequence[float] = (4.0, 8.0, 12.0),
    yaw_rate_r_prime: Sequence[float] = (0.15, 0.30, 0.45),
    heel_deg: Sequence[float] = (5.0, 10.0),
    include_coupled_vr: bool = True,
    include_coupled_vphi: bool = True,
) -> List[Dict[str, Any]]:
    """Build an ITTC 7.5-03-04-01 / SIMMAN steady captive RANS matrix covering pure drift (v),
    pure rotating-arm (r'), static heel (phi), coupled oblique-turning (v + r'), and heeled drift (v + phi).
    """
    rows: List[Dict[str, Any]] = []
    for b in drift_deg:
        rows.append({"drift_deg": float(b), "yaw_rate_r_prime": 0.0, "heel_deg": 0.0})
    for rp in yaw_rate_r_prime:
        rows.append({"drift_deg": 0.0, "yaw_rate_r_prime": float(rp), "heel_deg": 0.0})
    for ph in heel_deg:
        rows.append({"drift_deg": 0.0, "yaw_rate_r_prime": 0.0, "heel_deg": float(ph)})
    if include_coupled_vr and drift_deg and yaw_rate_r_prime:
        for b in drift_deg[:2]:
            for rp in yaw_rate_r_prime[:2]:
                rows.append({"drift_deg": float(b), "yaw_rate_r_prime": float(rp), "heel_deg": 0.0})
                rows.append({"drift_deg": -float(b), "yaw_rate_r_prime": float(rp), "heel_deg": 0.0})
    if include_coupled_vphi and drift_deg and heel_deg:
        rows.append({"drift_deg": float(drift_deg[0]), "yaw_rate_r_prime": 0.0, "heel_deg": float(heel_deg[0])})
    return rows


# --------------------------------------------------------------------------------------
# the configuration of a design
# --------------------------------------------------------------------------------------
def _implied_trim_deg(c: dict, wl: dict) -> Optional[float]:
    """Implied static trim (deg, bow down +) when the base waterline gives draughts at AP and FP."""
    if wl.get("draft_ap") is None or wl.get("draft_fp") is None:
        return None
    t_ap, t_fp = float(wl["draft_ap"]), float(wl["draft_fp"])
    if abs(t_fp - t_ap) <= 1e-12:
        return 0.0
    L = float(wl["lpp"]) if wl.get("lpp") else None
    if not L:
        try:
            from . import hydrostatics as hydro
            from . import tank

            hcfg = c.get("hull") or {}
            mpath = hcfg.get("mesh_file") or hcfg.get("file")
            if mpath and Path(str(mpath)).is_file() and Path(str(mpath)).suffix.lower() in (".stl", ".obj", ".ply", ".off"):
                mesh = hydro.load_hull_mesh(mpath, units_scale=float(hcfg.get("units_scale", 1.0)) * tank.length_factor(c),
                                            length_axis=hcfg.get("length_axis", "+x"), up_axis=hcfg.get("up_axis", "+z"))
                full, _ = hydro.make_full_hull(mesh)
                info = hydro.draughts_at_perpendiculars(full, t_ap, t_fp, float(tank.water(c)["density"]), float(c.get("gravity", 9.81)))
                return float(info["trim_deg"])
        except Exception:
            L = None
    if not L:
        L = float(((c.get("mesh") or {}).get("reference_length")) or 0.0) or None
    if L and L > 0 and abs((t_fp - t_ap) / L) < 0.5:
        return math.degrees(math.asin((t_fp - t_ap) / L))
    return None


def design_cfg(study: Dict[str, Any], design: Dict[str, Any], work_dir: Optional[str | Path] = None) -> dict:
    """The base configuration with this design's inputs; every key an input replaces is cleared, so nothing of the
    base's other way of giving it is left to win (a draught at the perpendiculars over a draught, a speed in m/s over
    one in knots, the base hull's CG and boxes on another hull)."""
    from .templates import HULL_SPECIFIC

    c = copy.deepcopy(study.get("base_cfg") or {})
    inp = design.get("inputs") or {}
    if inp.get("speed") is not None:
        sp = c.setdefault("speed", {})
        for k in SPEED_KEY.values():
            sp[k] = None
        sp[SPEED_KEY[study.get("unit", "m/s")]] = float(inp["speed"])
        sp["at_scale"] = study.get("at_scale") or sp.get("at_scale") or "model"
    wl_inputs = {k: inp.get(k) for k in ("draft", "displacement_t", "trim_deg") if inp.get(k) is not None}
    if wl_inputs:
        wl = c.setdefault("waterline", {})
        if inp.get("draft") is not None or inp.get("displacement_t") is not None:
            if inp.get("trim_deg") is None and not inp.get("hull_file"):
                implied = _implied_trim_deg(c, wl)
                if implied is not None:
                    wl["trim_deg"] = implied
            for k in ("draft", "displacement_t", "volume_m3", "waterline_z", "draft_ap", "draft_fp", "lpp"):
                wl[k] = None
        elif wl.get("draft_ap") is not None or wl.get("draft_fp") is not None:
            # only the trim changes: the draughts at the perpendiculars would decide the trim, so their mean is the draught
            wl["draft"] = 0.5 * (float(wl["draft_ap"]) + float(wl["draft_fp"]))
            for k in ("draft_ap", "draft_fp", "lpp"):
                wl[k] = None
        for k, v in wl_inputs.items():
            wl[k] = float(v)
        if inp.get("trim_deg") is None and (inp.get("draft") is not None or inp.get("displacement_t") is not None):
            wl.setdefault("trim_deg", 0.0)
    if inp.get("hull_file"):
        h = c.setdefault("hull", {})
        h["file"] = inp["hull_file"]
        h["mesh_file"] = None                            # the base hull's surface mesh does not belong to this one
        for sec, keys in HULL_SPECIFIC.items():            # the base hull's boxes, propeller, CG and faces: the stages derive them again
            node = c.get(sec)
            if isinstance(node, dict):
                for k in keys:
                    node.pop(k, None)
    if inp.get("drift_deg") is not None:
        c.setdefault("hull", {})["drift_deg"] = float(inp["drift_deg"])
        if abs(float(inp["drift_deg"])) > 1e-9:
            c.setdefault("domain", {})["symmetry"] = "full"
    if inp.get("yaw_rate_r_prime") is not None:
        c.setdefault("maneuvering", {})["yaw_rate_r_prime"] = float(inp["yaw_rate_r_prime"])
        if abs(float(inp["yaw_rate_r_prime"])) > 1e-9:
            c.setdefault("domain", {})["symmetry"] = "full"
    if inp.get("heel_deg") is not None:
        c.setdefault("hull", {})["heel_deg"] = float(inp["heel_deg"])
        if abs(float(inp["heel_deg"])) > 1e-9:
            c.setdefault("domain", {})["symmetry"] = "full"
    c.setdefault("sweep", {})["enabled"] = False         # a design is one condition: never the base's speed sweep
    c["project_name"] = f"{study_root_name(study)}_{design['n']:02d}"
    if work_dir is not None:
        c["work_dir"] = str(work_dir)
    return c


def study_root_name(study: Dict[str, Any]) -> str:
    return safe_name(study.get("name") or "study", 24)


def design_folder(study_dir: str | Path, design: Dict[str, Any]) -> Path:
    return Path(study_dir) / f"{int(design['n']):02d}_{safe_name(design.get('label') or 'design', 32)}"


def sweep_folder(study_dir: str | Path) -> Path:
    return Path(study_dir) / "all_speeds"


def fingerprint(cfg: dict) -> str:
    """What decides a design's CFD result: its configuration without the output folder, report cover,
    database path, CPU core counts, or post-only centre-of-gravity inputs."""
    c = copy.deepcopy({k: v for k, v in cfg.items() if k not in ("work_dir", "report", "database", "project_name")})
    for sec in ("solver", "mesh"):
        if isinstance(c.get(sec), dict):
            c[sec].pop("processor_count", None)
    if isinstance(c.get("stability"), dict):
        for k in ("kg", "lcg", "tcg", "tow_height"):
            c["stability"].pop(k, None)
    return hashlib.sha1(json.dumps(c, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def sweep_cfg(study: Dict[str, Any], work_dir: str | Path) -> dict:
    """A study of speeds on one mesh: the speed sweep of the base with exactly the study's speeds."""
    c = copy.deepcopy(study["base_cfg"])
    sw = c.setdefault("sweep", {})
    sw.update({"enabled": True, "unit": study.get("unit", "m/s"), "speeds": [float(d["inputs"]["speed"]) for d in study["designs"]],
               "include_design_speed": False})
    c.setdefault("speed", {})["at_scale"] = study.get("at_scale") or "model"
    c["project_name"] = f"{study_root_name(study)}_speeds"
    c["work_dir"] = str(work_dir)
    return c


# --------------------------------------------------------------------------------------
# running
# --------------------------------------------------------------------------------------
def _write_marker(folder: Path, n: Any, fp: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    atomic_write_text(folder / "study_design.json", json.dumps({"design": n, "fingerprint": fp, "queued": time.time()}))


def _marker(folder: Path) -> Dict[str, Any]:
    try:
        return json.loads((folder / "study_design.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def enqueue(study_dir: str | Path, study: Dict[str, Any], queue, only: Optional[Sequence[int]] = None, again: bool = False) -> List[Dict[str, Any]]:
    """Put the designs that have no result yet (or ``only`` those, or with ``again`` also those that ended) in the run
    queue, each with its own folder; a design that is already waiting or running is left alone.  Returns the jobs."""
    from . import runqueue as rq

    study_dir = Path(study_dir)
    states = {r["n"]: r for r in collect(study_dir, study, queue)}
    jobs = []
    if study["run"] == "sweep":
        folder = sweep_folder(study_dir)
        busy = _job_for(queue, folder)
        if busy is not None and busy["state"] in (rq.PENDING, rq.RUNNING):
            return []
        done = all(states[d["n"]]["state"] == rq.DONE for d in study["designs"])
        if done and not again:
            return []
        c = sweep_cfg(study, folder)
        _write_marker(folder, "all", fingerprint(c))
        if busy is not None:
            queue.remove(busy["id"])
        jobs.append(queue.add(c, "sweep", f"{study['name']}: all speeds", work_dir=folder))
        return jobs
    kind = "sequence" if study["run"] == "sequence" else "single"
    for d in study["designs"]:
        if only is not None and d["n"] not in only:
            continue
        st = states[d["n"]]["state"]
        if st in (rq.PENDING, rq.RUNNING) or (st == rq.DONE and not again):
            continue
        folder = design_folder(study_dir, d)
        c = design_cfg(study, d, folder)
        _write_marker(folder, d["n"], fingerprint(c))
        old = _job_for(queue, folder)
        if old is not None:
            queue.remove(old["id"])
        jobs.append(queue.add(c, kind, f"{study['name']}: {d['label']}", work_dir=folder))
    return jobs


def _job_for(queue, folder: Path) -> Optional[Dict[str, Any]]:
    if queue is None:
        return None
    key = str(Path(folder).resolve()).lower()
    hits = [j for j in queue.jobs if str(Path(j.get("work_dir", "")).resolve()).lower() == key]
    return hits[-1] if hits else None


# --------------------------------------------------------------------------------------
# what the designs gave
# --------------------------------------------------------------------------------------
def _load_json(p: Path) -> Optional[dict]:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def kpis(res: Dict[str, Any]) -> Dict[str, Any]:
    """The numbers of a design from its results."""
    from . import sanity

    fs = res.get("full_ship") or {}
    sp = res.get("speed") or {}
    at = res.get("attitude_estimate") or {}
    e = res.get("ittc78") or {}
    credible = sanity.attitude_credible(res) if at else False
    fl = res.get("fluent") or {}
    fw6 = fl.get("F_water_6dof_about_co") or {}
    fy_val = (fw6.get("F_cfd_N") or [None, fl.get("side_force_y"), None])[1]
    mx_val = (fw6.get("M_cfd_Nm") or [fl.get("M_roll_total"), None, None])[0]
    mz_val = (fw6.get("M_cfd_Nm") or [None, None, fl.get("M_yaw_total")])[2]
    out = {"V_ms": sp.get("V"), "Fn": sp.get("Fn"), "R_T_N": fs.get("R_total"),
           "Fy_N": fy_val, "Mz_Nm": mz_val, "Mx_Nm": mx_val,
           "C_T": fs.get("C_T"), "C_F": fs.get("C_F"), "P_E_W": fs.get("P_E"),
           "sinkage_mm": 1e3 * float(at["sinkage_m"]) if credible and at.get("sinkage_m") is not None else None,
           "trim_free_deg": float(at["trim_deg"]) if credible and at.get("trim_deg") is not None else None,
           "R_TS_N": e.get("R_TS"), "P_ES_kW": (float(e["P_E_ship"]) / 1e3) if e.get("P_E_ship") is not None else None,
           "verdict": sanity.of(res).get("verdict"), "cells": (res.get("mesh") or {}).get("cell_count"), "iterations": res.get("iterations"),
           "rpm": (res.get("powering") or {}).get("rpm"), "P_D_W": (res.get("powering") or {}).get("P_D"),
           "P_DS_kW": ((((res.get("powering") or {}).get("ship") or {}).get("P_DS")) or 0.0) / 1e3 or None,
           "rpm_S": (((res.get("powering") or {}).get("ship") or {}).get("rpm"))}
    return out


def collect(study_dir: str | Path, study: Dict[str, Any], queue=None) -> List[Dict[str, Any]]:
    """One row per design: its inputs, its state and its numbers.  The folder decides first (a result whose
    configuration is the design's own is done; a stopped run is stopped); a design whose folder has nothing yet takes
    the state of its queue entry (waiting, running, failed)."""
    from . import runqueue as rq

    study_dir = Path(study_dir)
    rows = []
    sweep_rows = {}
    if study["run"] == "sweep":
        folder = sweep_folder(study_dir)
        sw = _load_json(folder / "sweep" / "sweep_results.json") or {}
        for r in sw.get("rows") or []:
            for d in study["designs"]:
                key, want_v = _point_key(study, float(d["inputs"]["speed"]))
                v = r.get(key)
                if v is not None and abs(float(v) - want_v) <= 1e-4 * max(1.0, abs(want_v)):
                    sweep_rows[d["n"]] = Path(r["folder"]) if r.get("folder") else None
    for d in study["designs"]:
        row: Dict[str, Any] = {"n": d["n"], "label": d["label"]}
        inp = d.get("inputs") or {}
        row.update({k: inp.get(k) for k in INPUT_KEYS})
        if row.get("hull_file"):
            row["hull_file"] = Path(row["hull_file"]).name
        if study["run"] == "sweep":
            run_folder = sweep_folder(study_dir)
            folder = sweep_rows.get(d["n"])
            want = fingerprint(sweep_cfg(study, run_folder))
        else:
            run_folder = folder = design_folder(study_dir, d)
            want = fingerprint(design_cfg(study, d, folder))
        row["folder"] = str(folder) if folder else str(run_folder)
        rfile = folder / "post" / "resistance_results.json" if folder else None
        res = _load_json(rfile) if rfile else None
        mark = _marker(run_folder)
        if res and mark.get("queued") and rfile.stat().st_mtime < float(mark["queued"]) - 1.0:
            res = None                                   # written before the design was last put in the queue: not this run's
        job = _job_for(queue, run_folder)
        state = NOT_RUN
        if res and res.get("full_ship"):
            if mark.get("fingerprint") and mark["fingerprint"] != want:
                state = CHANGED
            else:
                ps = _load_json(run_folder / "pipeline_state.json") or {}
                state = rq.STOPPED if ps.get("stopped_by_user") and ps.get("stopped_by_user") != "converged" else rq.DONE
                row.update(kpis(res))
        if job is not None and job["state"] in (rq.PENDING, rq.RUNNING):
            state = job["state"]
        elif state == NOT_RUN and job is not None and job["state"] in (rq.FAILED, rq.STOPPED):
            state = job["state"]
            row["error"] = job.get("error") or job.get("summary")
        row["state"] = state
        rows.append(row)
    return rows


def _point_key(study: Dict[str, Any], v: float):
    """How a design's speed is found among the points of a sweep: by Froude number, or as the model's speed in m/s
    (a ship's speed runs at V / sqrt(scale ratio))."""
    unit = study.get("unit", "m/s")
    if unit == "Fn":
        return "Fn", float(v)
    from . import tank
    from .naval_arch import knots_to_ms

    v_ms = float(v) if unit == "m/s" else knots_to_ms(float(v))
    cfg = dict(study["base_cfg"], speed=dict(study["base_cfg"].get("speed") or {}, at_scale=study.get("at_scale") or "model"))
    return "V_ms", tank.model_speed(v_ms, cfg)


def describe(rows: Sequence[Dict[str, Any]]) -> str:
    from . import runqueue as rq

    n = len(rows)
    c = {s: sum(1 for r in rows if r["state"] == s) for s in {r["state"] for r in rows}}
    bits = [f"{c.get(rq.DONE, 0)} of {n} designs done"]
    for s in (rq.RUNNING, rq.PENDING, rq.STOPPED, rq.FAILED, CHANGED, NOT_RUN):
        if c.get(s):
            bits.append(f"{c[s]} {rq.STATE_WORDS.get(s, s)}")
    return ", ".join(bits)


def x_axis(study: Dict[str, Any], rows: Sequence[Dict[str, Any]]):
    """What the curves are drawn against: the speed in the study's unit when every design has one, else the design."""
    if all(r.get("speed") is not None for r in rows):
        return [float(r["speed"]) for r in rows], f"speed [{study.get('unit', 'm/s')}]" + (" (ship)" if study.get("at_scale") == "ship" and study.get("unit") != "Fn" else "")
    return [float(r["n"]) for r in rows], "design"


# --------------------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------------------
def _rel(path: Optional[str], study_dir: Path) -> Optional[str]:
    if not path:
        return path
    try:
        return str(Path(path).resolve().relative_to(Path(study_dir).resolve()))
    except ValueError:
        return Path(path).name


def table(rows: Sequence[Dict[str, Any]], study_dir: str | Path, unit: str = "m/s") -> List[List[Any]]:
    """The rows as a table (header first), the folders relative to the study."""
    head = [h if k != "speed" else f"Speed [{unit}]" for k, h in COLUMNS]
    out: List[List[Any]] = [head]
    for r in rows:
        out.append([_rel(r.get(k), Path(study_dir)) if k == "folder" else r.get(k) for k, _h in COLUMNS])
    return out


def export_csv(rows: Sequence[Dict[str, Any]], study_dir: str | Path, path: str | Path, unit: str = "m/s") -> Path:
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(table(rows, study_dir, unit))
    return path


def export_xlsx(rows: Sequence[Dict[str, Any]], study_dir: str | Path, path: str | Path, unit: str = "m/s", title: str = "") -> Path:
    import xlsxwriter

    path = Path(path)
    wb = xlsxwriter.Workbook(str(path))
    try:
        ws = wb.add_worksheet("designs")
        head = wb.add_format({"bold": True, "bg_color": "#1B365D", "font_color": "#FFFFFF", "align": "left"})
        left = wb.add_format({"align": "left"})
        tab = table(rows, study_dir, unit)
        r0 = 0
        if title:
            ws.write(0, 0, title, wb.add_format({"bold": True, "font_size": 13}))
            r0 = 2
        for j, h in enumerate(tab[0]):
            ws.write(r0, j, h, head)
            ws.set_column(j, j, max(10, min(28, len(str(h)) + 4)))
        for i, row in enumerate(tab[1:], start=r0 + 1):
            for j, v in enumerate(row):
                if isinstance(v, (int, float)) and v is not None:
                    ws.write_number(i, j, float(v), left)
                elif v is not None:
                    ws.write_string(i, j, str(v), left)
        ws.freeze_panes(r0 + 1, 2)
    finally:
        wb.close()
    return path


def curves_figure(study: Dict[str, Any], rows: Sequence[Dict[str, Any]], out_png: str | Path) -> Optional[str]:
    """The resistance against speed (or design) and the sinkage (left axis) and trim (right axis) of the free hull."""
    done = [r for r in rows if r.get("R_T_N") is not None]
    if not done:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, xlab = x_axis(study, done)
    o = sorted(range(len(done)), key=lambda i: x[i])
    xs = [x[i] for i in o]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    a1.plot(xs, [done[i]["R_T_N"] for i in o], "o-", color="#1D4ED8")
    a1.set_xlabel(xlab)
    a1.set_ylabel("total resistance R_T [N]")
    a1.grid(alpha=0.3)
    a1.set_title("Resistance", fontsize=10)
    att = [i for i in o if done[i].get("sinkage_mm") is not None]
    if att:
        a2.plot([x[i] for i in att], [done[i]["sinkage_mm"] for i in att], "o-", color="#1D4ED8")
        a2.set_ylabel("sinkage at midship [mm] (down +)", color="#1D4ED8")
        a3 = a2.twinx()
        a3.plot([x[i] for i in att], [done[i]["trim_free_deg"] for i in att], "s--", color="#047857")
        a3.set_ylabel("trim [deg] (bow down +)", color="#047857")
    a2.set_xlabel(xlab)
    a2.grid(alpha=0.3)
    a2.set_title("Sinkage and trim of the free hull", fontsize=10)
    if xlab == "design":
        for a in (a1, a2):
            a.set_xticks(xs)
    fig.suptitle(study.get("name", ""), fontsize=11)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return str(out_png)


def write_outputs(study_dir: str | Path, study: Dict[str, Any], rows: Sequence[Dict[str, Any]]) -> Dict[str, Optional[str]]:
    """The table as CSV (and Excel when XlsxWriter is there) and the curves, in the study folder."""
    d = Path(study_dir)
    out: Dict[str, Optional[str]] = {"csv": str(export_csv(rows, d, d / "study_results.csv", study.get("unit", "m/s")))}
    try:
        out["xlsx"] = str(export_xlsx(rows, d, d / "study_results.xlsx", study.get("unit", "m/s"), title=study.get("name", "")))
    except ImportError:
        out["xlsx"] = None
    out["png"] = curves_figure(study, rows, d / "study_curves.png")
    return out
