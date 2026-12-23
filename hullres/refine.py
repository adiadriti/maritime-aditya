"""
refine.py — mesh refinement study (coarse / medium / fine) with the grid-convergence index.

One button in the GUI, one stage on the command line: every isotropic mesh size
(surface min/max, hull face size, BOI sizes, free-surface prism first height) is
multiplied by the level factor (default sqrt(2), 1, 1/sqrt(2) — the ITTC
recommended refinement ratio), the hull prism first height is kept constant so
the wall y+ does not drift between the levels, and each level is meshed, solved
and post-processed in its own folder.  :mod:`hullres.gci` then gives the
observed order, the Richardson-extrapolated C_T and the numerical uncertainty
of the fine-grid solution.

Outputs in ``<work_dir>/refine/``: ``refinement_results.json/csv/md`` and
``refinement_convergence.png`` (C_T, C_F, C_P against the representative cell
size with the extrapolated values).
"""

from __future__ import annotations

import copy
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import gci as gci_mod
from .adaptive_grid import decision
from . import progress

DEFAULT_LEVELS = {"coarse": math.sqrt(2.0), "medium": 1.0, "fine": 1.0 / math.sqrt(2.0)}


def levels_from_config(cfg: dict) -> List[tuple]:
    """[(name, factor), ...] ordered coarse -> fine (factor descending)."""
    ref = (cfg.get("mesh", {}) or {}).get("refinement", {}) or {}
    lv = ref.get("levels") or DEFAULT_LEVELS
    run = ref.get("run_levels") or list(lv.keys())
    out = [(name, float(lv[name])) for name in run if name in lv]
    return sorted(out, key=lambda t: -t[1])


def cfg_for_level(cfg: dict, factor: float, base_params: Optional[dict] = None) -> dict:
    """Config copy whose hydro stage will scale every isotropic size by ``factor`` while keeping
    hull prism y+ and layer count constant across refinement levels."""
    c = copy.deepcopy(cfg)
    ms = c.setdefault("mesh", {})
    ms["size_factor"] = float(factor)
    ms["yplus_factor"] = 1.0
    hp = ms.setdefault("hull_prisms", {})
    hp["lock_layers"] = True
    if base_params is not None:
        base_layers = (base_params.get("mesh_sizes") or {}).get("hull_prism_layers")
        if base_layers and not hp.get("layers"):
            hp["layers"] = int(base_layers)
    return c


def estimate_cells(params: dict, factor: float) -> float:
    """Cell budget of a level: the set-up-check estimate of the medium mesh scaled by 1/factor^3
    for the isotropic part (the hull prism stack keeps its first height)."""
    from .checks import estimate_cell_count

    est = estimate_cell_count(params)
    base = float(params["mesh_sizes"].get("size_factor", 1.0))
    f = factor / base
    return (est["total"] - est["hull_prisms"]) / f**3 + est["hull_prisms"] / f**2


def dry_run(cfg: dict, params: dict) -> List[dict]:
    plan = []
    for name, f in levels_from_config(cfg):
        plan.append({"level": name, "factor": f, "cells_estimate": estimate_cells(params, f)})
    desc = ", ".join("{} (x{:.3g}, ~{:.2e} cells)".format(p["level"], p["factor"], p["cells_estimate"]) for p in plan)
    print(f"[dry-run] refinement study: {desc}; hull prism first height constant (y+ unchanged)")
    return plan


def gci_from_rows(rows: List[dict], key: str = "C_T") -> Optional[Dict[str, Any]]:
    """GCI for one coefficient from the level rows (needs >= 2 levels with cell counts or factors)."""
    ok = [r for r in rows if r.get(key) is not None]
    if len(ok) < 2:
        return None
    ok = sorted(ok, key=lambda r: r["factor"])              # fine -> coarse
    f = [r[key] for r in ok]
    N = [r.get("cell_count") for r in ok]
    h = None
    if any(n is None or n <= 0 for n in N):
        N = None
        h = [r["factor"] for r in ok]
    try:
        res = gci_mod.gci(f, N=N, h=h)
    except ValueError as exc:
        return {"error": str(exc)}
    return res.as_dict()


def convergence_figure(rows: List[dict], gcis: Dict[str, dict], out_path: Path, project: str) -> Optional[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    rows = sorted(rows, key=lambda r: r["factor"])
    h = np.array([r["factor"] for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    navy, amber, red = "#1B365D", "#B45309", "#B91C1C"
    for ax, key, col in zip(axes, ("C_T", "C_F", "C_P"), (navy, amber, "#4A6FA5")):
        y = np.array([r.get(key, np.nan) for r in rows], dtype=float)
        ax.plot(h, y, "-o", color=col, lw=2, ms=6, label=f"CFD {key}")
        for hh, yy, r in zip(h, y, rows):
            ax.annotate(f"{r['level']}\n{(r.get('cell_count') or 0) / 1e6:.2f} M" if r.get("cell_count") else r["level"], (hh, yy),
                        textcoords="offset points", xytext=(6, 6), fontsize=8, color="#4B5563")
        g = gcis.get(key) or {}
        f_ext = g.get("f_ext")
        has_f_ext = isinstance(f_ext, (int, float)) and math.isfinite(float(f_ext))
        if has_f_ext and "error" not in g:
            ax.axhline(float(f_ext), color=red, lw=1.2, ls="--", label=f"Richardson {float(f_ext):.5g}")
        u_fine = g.get("uncertainty_fine")
        if "error" not in g and isinstance(u_fine, (int, float)) and math.isfinite(float(u_fine)) and len(h):
            ax.errorbar([h[0]], [y[0]], yerr=[float(u_fine)], fmt="none", ecolor=red, capsize=5, lw=1.2)
        ax.set_xlabel("relative cell size h / h_medium")
        ax.set_ylabel(key)
        if g and "error" not in g:
            p_val = g.get("p")
            gci_val = g.get("gci_fine")
            parts = []
            if isinstance(p_val, (int, float)) and math.isfinite(float(p_val)):
                parts.append(f"p = {float(p_val):.2f}")
            elif g.get("condition"):
                parts.append(str(g["condition"]))
            if isinstance(gci_val, (int, float)) and math.isfinite(float(gci_val)):
                parts.append(f"U/GCI {100 * float(gci_val):.2f} %")
            title_txt = f"{key}: {', '.join(parts)}" if parts else key
        else:
            title_txt = key
        ax.set_title(title_txt, color=navy, fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"Mesh refinement study — {project}", color=navy, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def aggregate(rows: List[dict], out_dir: Path, cfg: dict) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: -r["factor"])
    settings = ((cfg.get("mesh") or {}).get("refinement") or {}).get("adaptive")
    audit = decision(rows,settings)
    selected = rows[-3:] if settings else rows
    gcis = {k: gci_from_rows(selected, k) for k in ("C_T", "C_F", "C_P", "R_T_N")}
    gcis = {k: v for k, v in gcis.items() if v}
    cols = ["level", "factor", "cell_count", "C_T", "C_F", "C_P", "C_R", "R_T_N", "yplus_mean", "w_nominal", "sinkage_free_m", "trim_free_deg", "iterations", "folder"]
    with open(out_dir / "refinement_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    fig = convergence_figure(rows, gcis, out_dir / "refinement_convergence.png", cfg.get("project_name", "hull"))
    summary = {"project": cfg.get("project_name"), "levels": rows, "gci": gcis, "figures": [fig] if fig else []}
    if audit:
        summary["adaptive_decision"]=audit
        summary["adaptive_settings"]=dict(settings)
    (out_dir / "refinement_results.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    (out_dir / "refinement_report.md").write_text(refinement_markdown(cfg, summary), encoding="utf-8")
    return summary


def refinement_markdown(cfg: dict, s: Dict[str, Any]) -> str:
    L = [f"# Mesh refinement study — {cfg.get('project_name', 'hull')}", "",
         "| Level | Size factor | Cells | C_T | C_F | C_P | C_R | R_T [N] | y+ mean |", "|---|---|---|---|---|---|---|---|---|"]
    for r in s["levels"]:
        cells = f"{r['cell_count']:,}" if r.get("cell_count") else "—"
        yp = f"{r['yplus_mean']:.1f}" if r.get("yplus_mean") is not None else "—"
        def fmt(key, spec=".5f"):
            value=r.get(key)
            return format(value,spec) if value is not None and math.isfinite(value) else "—"
        fields=[r["level"],fmt("factor",".3f"),cells,fmt("C_T"),fmt("C_F"),fmt("C_P"),fmt("C_R"),fmt("R_T_N",".4g"),yp]
        L.append("| "+" | ".join(fields)+" |")
    if s.get("adaptive_decision"):
        check=s["adaptive_decision"]
        settings=s["adaptive_settings"]
        L+=["","## Adaptive refinement","",check["reason"],
            f"Requested fine-grid GCI {settings['target_pct']:.3g}%. Maximum {settings['max_cells']:,} cells per solve.",
            "After an extra level, the index uses the finest three grids. It describes spatial discretization only."]
    for key, g in s.get("gci", {}).items():
        if "error" in g:
            L += ["", f"## GCI {key}", "", f"- {g['error']}"]
            continue
        L += ["", f"## Grid convergence — {key}", ""]
        res = gci_mod.GCIResult(**g)
        for k, v in gci_mod.summary_rows(res, key):
            L.append(f"- {k}: {v}")
        for n in g.get("notes", []):
            L.append(f"- note: {n}")
    if s.get("figures"):
        L += ["", "## Figures", ""] + [f"- {p}" for p in s["figures"]]
    return "\n".join(L) + "\n"


def run_refinement(cfg: dict, base_params: dict, geometry_file: str | Path, work: str | Path, named_selections=None,
                   iterations: Optional[int] = None, on_level_done=None, should_stop=None) -> Dict[str, Any]:
    """Mesh, solve and post-process every level; one Fluent Meshing and one solver session per level."""
    from . import hydrostatics as hydro
    from . import meshing_pyfluent as msh
    from . import post_pyfluent as post
    from . import solver_pyfluent as sol

    work = Path(work)
    ref_dir = work / "refine"
    ref_dir.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    stopped, stop = False, None
    t0 = time.time()
    levels = levels_from_config(cfg)
    settings=((cfg.get("mesh") or {}).get("refinement") or {}).get("adaptive")
    if settings:
        if [name for name,_ in levels]!=["coarse","medium","fine"] or not all(.15<=f<=5 for _,f in levels):
            raise ValueError("Preview and apply the adaptive mesh plan again")
        if (type(settings.get("max_cells")) is not int or not 50000<=settings["max_cells"]<=500000000
                or type(settings.get("auto_extend")) is not bool or not .1<=settings["target_pct"]<=10):
            raise ValueError("Invalid adaptive settings")
    for i, (name, factor) in enumerate(levels, start=1):
        if settings and estimate_cells(base_params,factor)>settings["max_cells"]:
            if i==4:
                break
            raise ValueError(f"Recomputed {name} estimate exceeds the per-level cell budget. Replan before solving.")
        folder = ref_dir / f"{i}_{name}"
        folder.mkdir(parents=True, exist_ok=True)
        c_lv = cfg_for_level(cfg, factor, base_params=base_params)
        # the hull surface of the base run is already in metres when it was tessellated from CAD
        c_lv.setdefault("hull", {})["units_scale"] = float(base_params.get("source_mesh_units_scale", c_lv.get("hull", {}).get("units_scale", 1.0)))
        print(f"\n[refine] ===== level {i}/{len(levels)}: {name} (size factor {factor:.4g}) =====")
        progress.report(point=i, points=len(levels), point_label=f"{name} (size factor {factor:.3g})", task="meshing")
        params = hydro.compute_parametric_setup(c_lv, base_params["source_mesh"], folder / "hydro")
        man_m = msh.mesh_hull_domain(c_lv, params, geometry_file, folder / "mesh", named_selections=named_selections)
        req = should_stop() if should_stop is not None else None
        if req in ("save", "discard"):
            print(f"[refine] stop requested during the meshing of level {i}/{len(levels)}: the study ends before its solve")
            stopped = True
            stop = {"mode": "discard", "requested": req, "point": i, "of": len(levels), "kept": len(rows), "discarded": True, "before_first_iteration": True}
            break
        if settings and (not man_m.get("cell_count") or not 0<int(man_m["cell_count"])<=settings["max_cells"]):
            raise ValueError(f"Measured {name} cell count unavailable or above the budget. No solve was started for this level.")
        m = sol.setup_case(c_lv, params, man_m["mesh_file"], folder / "solver")
        res = None
        try:
            m.setdefault("cell_count", man_m.get("cell_count"))
            m = sol.run_case(c_lv, m, folder / "solver", iterations, should_stop=should_stop)
            if m.get("stopped") != "discard":
                progress.report(task="post-processing")
                res = post.post_process(c_lv, params, None, folder / "post", solver=m["_solver"], report_file=m["report_file"],
                                        study_point=True)
        finally:
            sol._close_session(m.get("_solver"), "refine")
        if res is None:
            print(f"[refine] stopped by the user during level {i}/{len(levels)}: this level is discarded")
            stopped = True
            stop = {"mode": "discard", "requested": m.get("stopped_before_first_block") or "discard", "point": i, "of": len(levels), "kept": len(rows),
                    "discarded": True, "before_first_iteration": bool(m.get("stopped_before_first_block"))}
            break
        fs = res.get("full_ship", {})
        cells = man_m.get("cell_count") or m.get("cell_count")
        conv=res.get("convergence") or {}
        settled=all((conv.get(k) or {}).get("converged") is True for k in ("numerical","engineering"))
        rows.append({"level": name, "factor": factor, "settled":settled,"cell_count": int(cells) if cells else None,
                     "C_T": fs.get("C_T"), "C_F": fs.get("C_F"), "C_P": fs.get("C_P"), "C_R": fs.get("C_R"), "R_T_N": fs.get("R_total"),
                     "yplus_mean": ((res.get("yplus") or {}).get("stats") or {}).get("area_weighted_mean"),
                     "w_nominal": (res.get("nominal_wake") or {}).get("w_nominal"),
                     "sinkage_free_m": (res.get("attitude_estimate") or {}).get("sinkage_m"), "trim_free_deg": (res.get("attitude_estimate") or {}).get("trim_deg"),
                     "iterations": int(m.get("iterations_run") or iterations or cfg["solver"].get("iterations", 3000)),
                     "stopped": m.get("stopped"), "folder": str(folder)})
        partial=aggregate(rows, ref_dir, cfg)
        extra=partial.get("adaptive_decision") or {}
        if extra.get("action")=="extend" and i==3 and estimate_cells(base_params,extra["factor"])<=settings["max_cells"]:
            levels.append(("extra",extra["factor"]))
        if on_level_done:
            on_level_done(i, len(levels), rows[-1])
        req = should_stop() if should_stop is not None else None
        if m.get("stopped") in ("save", "discard") or req in ("save", "discard", "stage"):
            print(f"[refine] stop requested: the study ends after level {i}/{len(levels)}")
            stopped = True
            stop = {"mode": m.get("stopped") if m.get("stopped") in ("save", "discard") else req, "point": i, "of": len(levels), "kept": len(rows),
                    "discarded": False, "before_first_iteration": False}
            break
    summary = aggregate(rows, ref_dir, cfg)
    if settings and summary["adaptive_decision"]["action"]=="extend" and not stopped:
        summary["adaptive_decision"]=dict(action="budget",reason="Updated base mesh estimate exceeds the budget for the extra grid.")
        (ref_dir/"refinement_report.md").write_text(refinement_markdown(cfg,summary),encoding="utf-8")
    summary["elapsed_s"] = time.time() - t0
    summary["stopped"] = stopped
    summary["stop"] = stop                                          # what a user stop kept and discarded
    (ref_dir / "refinement_results.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"[refine] finished {len(rows)} levels in {summary['elapsed_s']:.0f} s -> {ref_dir / 'refinement_convergence.png'}")
    return summary
