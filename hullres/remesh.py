"""
remesh.py — the self-propelled phase on a new mesh, for a propeller smaller than the first mesh can carry,
or for embedding a newly synthesized 3D Blade-Behind-Hull MRF rotating zone (``mrf_selfprop/``) after Phase 1
bare-hull resistance & nominal-wake evaluation.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any, Dict


def sub_config(cfg: dict, work: Path, req: Dict[str, Any]) -> dict:
    """The configuration of the run on the new mesh (or mrf_selfprop/ 3D Blade-Behind-Hull MRF sub-pass)."""
    c = copy.deepcopy(cfg)
    folder_name = "mrf_selfprop" if req.get("mrf_subpass") else "remesh"
    sub = Path(work) / folder_name
    c["work_dir"] = str(sub).replace("\\", "/")
    c["project_name"] = f"{cfg.get('project_name', 'hull')}_{folder_name}"
    p = c.setdefault("propeller", {})
    p.update({
        "placement": "absolute",
        "x": float(req["x"]),
        "y": float(req.get("y") or 0.0),
        "z": float(req["z"]),
        "diameter": float(req["D_model"]),
        "hub_diameter": None,
    })
    if req.get("mrf_subpass"):
        p["model"] = "mrf_blade"
    p.pop("y_over_B", None)
    ow = p.setdefault("open_water", {})
    if req.get("open_water_cfg"):
        ow.update(copy.deepcopy(req["open_water_cfg"]))
    else:
        ow.update({
            "source": "bseries",
            "Z": int(req["curve"]["Z"]),
            "AE_A0": float(req["curve"]["AE_A0"]),
            "P_D": float(req["curve"]["P_D"]),
            "table": None,
            "file": None,
        })
    pw = c.setdefault("powering", {})
    pw["propeller_update"] = "given"                     # the propeller is chosen: no design on the new mesh
    pw.pop("bare_from", None)
    if req.get("R_T0") is not None:                      # after the bare hull: start from it
        pw["bare_from"] = {
            "from": "the bare-hull mesh" if req.get("mrf_subpass") else "the first mesh",
            "interpolation": req.get("interpolation"),
            "results_file": req.get("results_file"),
            "R_T0": req["R_T0"],
            "F_D": req["F_D"],
            "R_T0_basis": req["R_T0_basis"],
            "drag_period": req.get("drag_period"),
            "w_nominal": req.get("w_nominal"),
            "settle_iterations": int(pw.get("settle_iterations") or 200),
        }
    c.setdefault("sequence", {})["enabled"] = False
    (c.setdefault("sweep", {}))["enabled"] = False
    return c


def run(cfg: dict, work: Path, req: Dict[str, Any], should_stop=None, log=print) -> Dict[str, Any]:
    """The hydrostatics, the domain, the mesh and the solve of the run on the new mesh; returns {"powering", "why", "folder"}."""
    import run_hull_resistance as pipe

    work = Path(work)
    folder_name = "mrf_selfprop" if req.get("mrf_subpass") else "remesh"
    sub = work / folder_name
    sub.mkdir(parents=True, exist_ok=True)
    c2 = sub_config(cfg, work, req)
    (sub / f"{c2['project_name']}.yaml").write_text(
        __import__("yaml").safe_dump(c2, sort_keys=False, allow_unicode=True), encoding="utf-8",
    )
    log(
        f"[{folder_name}] building mesh for D {float(req['D_model']):.4g} m ({float(req['ratio']):.2f} of the first mesh's disk), "
        f"{req.get('when')}, in {sub}"
    )
    st: Dict[str, Any] = {"_stages": ["hydro", "geometry", "mesh", "solve"]}
    out: Dict[str, Any] = {"folder": str(sub), "powering": None, "why": None}
    try:
        st = pipe.stage_hydro(c2, sub, st, False)
        st = pipe.stage_geometry(c2, sub, st, False)
        st = pipe.stage_mesh(c2, sub, st, False)
        if req.get("results_file") and Path(req["results_file"]).is_file():
            (sub / "post").mkdir(parents=True, exist_ok=True)
            shutil.copy2(req["results_file"], sub / "post" / "resistance_results.json")
        if (work / "post" / "surfaces_3d.npz").is_file():
            (sub / "post").mkdir(parents=True, exist_ok=True)
            shutil.copy2(work / "post" / "surfaces_3d.npz", sub / "post" / "surfaces_3d.npz")
        st = pipe.stage_solve(c2, sub, st, False, should_stop=should_stop)
    except Exception as exc:
        out["why"] = f"the run on the new mesh failed ({type(exc).__name__}: {exc})"
        log(f"[{folder_name}] {out['why']}")
        return out
    try:
        p = json.loads((sub / "post" / "powering.json").read_text(encoding="utf-8"))
    except Exception:
        p = None
    if (sub / "post" / "flowfield_selfprop.npz").is_file():
        try:
            (work / "post").mkdir(parents=True, exist_ok=True)
            shutil.copy2(sub / "post" / "flowfield_selfprop.npz", work / "post" / "flowfield_selfprop.npz")
        except Exception:
            pass
    if p and not p.get("not_computed"):
        p["computed_on"] = {
            "folder": f"{folder_name}/",
            "D_model": float(req["D_model"]),
            "ratio_to_first_mesh": float(req["ratio"]),
            "mesh_file": st.get("mesh_file"),
            "why": (
                "3D Blade-Behind-Hull MRF domain & mesh embedded after bare-hull resistance & wake synthesis"
                if req.get("mrf_subpass")
                else "the propeller chosen " + str(req.get("when")) + " is below the first mesh's same-mesh floor"
            ),
            "started_from": (
                "the first mesh's bare hull, interpolated"
                if req.get("R_T0") is not None
                else "its own initialisation"
            ),
        }
        steps = list(p.get("propeller_steps") or [])
        if req.get("choice"):
            steps = [req["choice"]] + steps
        p["propeller_steps"] = steps
        p["disk_propeller"] = dict(req.get("choice") or {}, same_mesh=False, D_model=float(req["D_model"]))
        out["powering"] = p
    else:
        out["why"] = (p or {}).get("not_computed") or "the run on the new mesh gave no self-propulsion point"
    return out
