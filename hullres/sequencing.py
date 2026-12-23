"""
sequencing.py — the tow-tank run on a sequence of meshes, coarse to fine, with the hull moved to its sinkage and
trim between the meshes (quasi-static free sinkage and trim).

Each level is a mesh of the same domain with every isotropic size scaled by a factor (default five levels, the cell
count about doubling from one to the next: size factors 2.52, 2.0, 1.59, 1.26, 1.0).  A level runs until its drag
has settled (the steady-drag check with a looser tolerance and a shorter window on the coarse levels) and, with free
motion, the sinkage and trim its loads give have settled over the same window too, or an iteration cap; its solution is
written for Fluent's interpolation and the next level starts from it.  When the sinkage and trim of the last level
still differ from the level before by more than the tolerance, the last level is solved once more at the sinkage and
trim it pointed to (``repeat_last``, default once); the reports show it as one more mesh of the same size.  With free
motion the hull is moved between the levels to the sinkage and trim its loads give: a Newton step on the total
vertical force and pitch moment about the centre of gravity, against the weight of the hull at rest (pinned from
the given waterline), with the hydrostatic stiffness of the hull as it floats then.  The last level runs in the run
folder itself (hydro/, geometry/, mesh/, solver/, post/), so the reports, the GUI and a later continuation see it as
any run; the coarser levels are kept in ``sequence/<k>_level<k>/``.

What makes the coefficients comparable from level to level: the reference area, length, speed and Holtrop
baseline of the hull at rest are kept (the ITTC static wetted surface), and the centre of gravity is fixed to the
ship (``stability.x_body``) while the waterline, and so its midship, moves.

Every rule is relative to the hull: steps are limited by a fraction of its draught, the sinkage and trim are settled
when they change less than a fraction of its length (or of their own size) between the last two levels.

Outputs in ``<work_dir>/sequence/``: ``sequence_results.json|csv|md``, ``sequence_history.csv`` (the drag and the
loads of every level, one iteration count), ``sequence_history.png``, and ``sequence_state.json``, from which an
interrupted sequence goes on at its next level.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import progress

RATIO = 2.0 ** (1.0 / 3.0)            # mesh size factor between two levels: about twice the cells
DEFAULTS: Dict[str, Any] = {
    "enabled": False, "levels": 5, "ratio": RATIO, "free_motion": True, "level_iterations": 600, "level_tolerance_pct": 2.0,
    "level_window": 100, "step_limit": 0.25, "attitude_tolerance": 1.0e-4, "interpolate": True, "resume": True,
    "level_attitude_stop": True, "repeat_last": 1,
}
LIGHT_POST = {"cfd_views": False, "renders_3d": False, "flow_field": False, "save_pictures": False, "mesh_pictures": False,
              "nominal_wake": False, "surfaces_3d": True, "yplus_report": True}


def settings(cfg: dict) -> Dict[str, Any]:
    s = dict(DEFAULTS)
    s.update({k: v for k, v in ((cfg or {}).get("sequence") or {}).items() if v is not None})
    s["levels"] = max(1, int(s["levels"]))
    s["ratio"] = float(s["ratio"]) if float(s["ratio"]) > 1.0 else RATIO
    return s


def enabled(cfg: dict) -> bool:
    return bool(((cfg or {}).get("sequence") or {}).get("enabled", False))


# --------------------------------------------------------------------------------------
# the levels
# --------------------------------------------------------------------------------------
def plan(cfg: dict, params: Optional[dict] = None) -> List[Dict[str, Any]]:
    """The levels, coarse to fine: size factor (relative to the run's own mesh), steady-drag tolerance, window and
    iteration cap, and the cell estimate when the hydro parameters are given."""
    s = settings(cfg)
    n = s["levels"]
    conv = ((cfg.get("solver") or {}).get("convergence") or {})
    tol_last = float(conv.get("tolerance_pct", 0.5) or 0.5)
    tol_first = max(float(s["level_tolerance_pct"]), tol_last)
    out = []
    for i in range(n):
        last = i == n - 1
        f = s["ratio"] ** (n - 1 - i)
        tol = tol_last if last else tol_first + (tol_last - tol_first) * (i / (n - 1))
        row = {"level": i + 1, "of": n, "factor": float(f), "last": last, "tolerance_pct": float(tol),
               "window": None if last else int(s["level_window"]), "iterations": None if last else int(s["level_iterations"])}
        if params is not None:
            try:
                from .refine import estimate_cells

                base = float(params["mesh_sizes"].get("size_factor", 1.0))
                row["cells_estimate"] = float(estimate_cells(params, base * f))
            except Exception:
                row["cells_estimate"] = None
        out.append(row)
    return out


def dry_run(cfg: dict, params: dict) -> List[Dict[str, Any]]:
    p = plan(cfg, params)
    s = settings(cfg)
    desc = ", ".join(f"{r['level']}: x{r['factor']:.3g}" + (f" ~{r['cells_estimate']:.2e} cells" if r.get("cells_estimate") else "") for r in p)
    print(f"[dry-run] mesh sequence of {len(p)} levels ({desc}); " + ("the hull moved to its sinkage and trim between the levels"
                                                                      if free_motion_possible(cfg, s)[0] else "the hull fixed")
          + "; each level starts from the previous level's solution" * bool(s["interpolate"]))
    return p


def free_motion_possible(cfg: dict, s: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
    s = s or settings(cfg)
    if not s["free_motion"]:
        return False, "sequence.free_motion is false"
    hull = cfg.get("hull") or {}
    if abs(float(hull.get("heel_deg", 0.0) or 0.0)) > 1e-9 or abs(float(hull.get("drift_deg", 0.0) or 0.0)) > 1e-9:
        return False, "the hull is modelled with a heel or a drift: only an upright hull without drift is moved in heave and pitch"
    return True, ""


# --------------------------------------------------------------------------------------
# the hull at rest and its poses
# --------------------------------------------------------------------------------------
def _att(trim_deg: float) -> np.ndarray:
    from .hydrostatics import attitude_matrix

    return attitude_matrix(float(trim_deg), 0.0, 0.0)


def rest_state(params: dict, cfg: dict) -> Dict[str, Any]:
    """What the sequence keeps from the hull at rest: its pose, the body point at its midship waterline, the weight,
    the ship-fixed x of G, and the reference values the coefficients are taken with."""
    from . import stability as stab_mod

    hyd = params["hydrostatics"]
    ba = params["baseline_adjustment"]
    rho, g = float(params["fluids"]["water"]["rho"]), float(params["gravity"])
    pivot = np.asarray(ba.get("pivot_rotated_model_frame") or [0.0, 0.0, 0.0], dtype=float)
    trim0, zwl0, xmid0 = float(ba.get("trim_deg", 0.0) or 0.0), float(ba["waterline_z_in_rotated_model_frame"]), float(hyd["x_mid"])
    R0 = _att(trim0)
    p0 = pivot + R0.T @ (np.array([xmid0, 0.0, zwl0]) - pivot)          # the ship point at the rest midship waterline
    cg = stab_mod.centre_of_gravity(stab_mod.inputs(cfg), hyd, ba)
    # the ship-fixed x of G (the upright hull's frame): from the CFD point of G at rest
    gq = np.array([cg["x_cfd"] + xmid0, cg["y_cfd"], (cg["z_cfd"] if cg.get("z_cfd") is not None else 0.0) + zwl0])
    gb = pivot + R0.T @ (gq - pivot)
    L = float(hyd["LWL"])
    return {"trim_deg": trim0, "waterline_z": zwl0, "x_mid": xmid0, "pivot": pivot.tolist(), "p0": p0.tolist(),
            "x_body_g": float(gb[0]), "lcg": float(cg["lcg"]), "volume": float(hyd["VOLM"]), "weight": rho * g * float(hyd["VOLM"]),
            "rho": rho, "g": g, "L": L, "T": float(hyd["T"]), "x_fp": float(hyd["x_bow"]) - xmid0, "x_ap": float(hyd["x_stern"]) - xmid0,
            "reference_values": params["reference_values"], "speed": params["speed"], "holtrop_mennen": params["holtrop_mennen"],
            "hydrostatics": params["hydrostatics"], "stability": params.get("stability")}


def pose_from_rest(rest: Dict[str, Any], sinkage_m: float, trim_deg: float) -> Dict[str, float]:
    """The waterline input of the hull sunk by ``sinkage_m`` (down +, at the rest midship waterline) and trimmed by
    ``trim_deg`` (bow down +) more than at rest: the trim and the waterline height in the turned hull's frame
    (``waterline.trim_deg`` and ``waterline.waterline_z``)."""
    pivot, p0 = np.asarray(rest["pivot"], dtype=float), np.asarray(rest["p0"], dtype=float)
    th = float(rest["trim_deg"]) + float(trim_deg)
    q = pivot + _att(th) @ (p0 - pivot)
    return {"trim_deg": th, "waterline_z": float(q[2] + float(sinkage_m))}


def pose_relative_to_rest(rest: Dict[str, Any], params: dict) -> Dict[str, float]:
    """The sinkage (down +, at the rest midship waterline) and the trim (bow down +) of a pose against the rest."""
    ba = params["baseline_adjustment"]
    th = float(ba.get("trim_deg", 0.0) or 0.0)
    pivot, p0 = np.asarray(rest["pivot"], dtype=float), np.asarray(rest["p0"], dtype=float)
    q = pivot + _att(th) @ (p0 - pivot)
    return {"sinkage_m": float(ba["waterline_z_in_rotated_model_frame"]) - float(q[2]), "trim_deg": th - float(rest["trim_deg"])}


def cfg_for_level(cfg: dict, rest: Optional[Dict[str, Any]], pose: Optional[Dict[str, float]], factor: float,
                  level: Optional[Dict[str, Any]] = None, light_post: bool = False, base_params: Optional[dict] = None) -> dict:
    """The configuration of one level: the mesh factor, the pose (none: the waterline as given), G fixed to the ship,
    the speed of the hull at rest, and for a level before the last the steady-drag stop with its tolerance."""
    c = copy.deepcopy(cfg)
    ms = c.setdefault("mesh", {})
    ms["size_factor"] = float(ms.get("size_factor", 1.0) or 1.0) * float(factor)
    if base_params is not None:                    # the hull surface of the hydro stage (already in metres when tessellated)
        c.setdefault("hull", {})["units_scale"] = float(base_params.get("source_mesh_units_scale", c.get("hull", {}).get("units_scale", 1.0)))
    if rest is not None:
        c.setdefault("stability", {})["x_body"] = float(rest["x_body_g"])
        sp = c.setdefault("speed", {})
        sp.update({"speed_ms": float(rest["speed"]["V"]), "speed_knots": None, "froude": None, "at_scale": "model"})
    if pose is not None:
        wl = c.setdefault("waterline", {})
        for k in ("draft", "displacement_t", "volume_m3", "draft_ap", "draft_fp", "lpp"):
            wl[k] = None
        wl["trim_deg"], wl["waterline_z"] = float(pose["trim_deg"]), float(pose["waterline_z"])
    if level is not None and not level.get("last"):
        conv = c.setdefault("solver", {}).setdefault("convergence", {})
        conv.update({"stop_on": "engineering", "tolerance_pct": float(level["tolerance_pct"]), "window": int(level["window"]),
                     "min_iterations": int(level["window"])})
    if light_post:
        c.setdefault("post", {}).update(LIGHT_POST)
    return c


def pin_to_rest(params: dict, rest: Dict[str, Any], seq_info: Dict[str, Any]) -> dict:
    """The parameters of a pose with the reference values, speed and Holtrop baseline of the hull at rest, and the
    record of the pose the post stage turns into the free attitude."""
    params["reference_values"] = copy.deepcopy(rest["reference_values"])
    params["speed"] = copy.deepcopy(rest["speed"])
    params["holtrop_mennen"] = copy.deepcopy(rest["holtrop_mennen"])
    params["sequence"] = dict(seq_info, rest={k: rest[k] for k in ("trim_deg", "waterline_z", "volume", "weight", "L", "T", "x_fp", "x_ap", "lcg", "x_body_g")},
                              pose=pose_relative_to_rest(rest, params), L_rest=float(rest["L"]),
                              rest_hydrostatics=rest.get("hydrostatics"), rest_stability=rest.get("stability"))
    return params


# --------------------------------------------------------------------------------------
# the free attitude at a pose
# --------------------------------------------------------------------------------------
def attitude_at_pose(moments: Dict[str, Any], hyd: dict, cg: Dict[str, Any], static: Dict[str, Any], rho: float, g: float,
                     seq: Dict[str, Any]) -> Dict[str, Any]:
    """The sinkage and trim of the free hull against the hull at rest, from a solve at a pose: the pose itself plus
    a Newton step on what is left of the total vertical force and pitch moment about G once the weight (the
    displacement at rest) and the tow force are balanced, with the hydrostatic stiffness of the pose.  ``moments``
    is :func:`stability.cfd_moments` at the pose (its hydrodynamic part is relative to the pose's own still-water
    load, so the discretisation of the hull's faces cancels); the hydrostatic part of the imbalance is taken from
    the hydrostatics of the pose and of the rest."""
    V, awp = float(hyd["VOLM"]), float(hyd["AWP"])
    Fh_z = float(moments["F_hydrodynamic"][2])
    Mh_y = float(moments["M_hydrodynamic_about_cg"][1])
    Mt_y = float((moments.get("M_tow_about_cg") or [0.0, 0.0, 0.0])[1])
    xg = float(cg["x_cfd"])
    xB = -float(hyd["LCB"])
    rest = seq["rest"]
    R_z = Fh_z + rho * g * (V - float(rest["volume"]))                    # up +: buoyancy of the pose and the flow, less the weight
    R_M = Mh_y - (xB - xg) * rho * g * V + Mt_y                           # bow up +: about G, where the weight has no moment
    gm_l = static.get("GM_L") if static.get("GM_L") is not None else float(hyd["BML"])
    x_f = -float(hyd["LCF"])
    is_sub = bool(hyd.get("submerged")) or awp <= 1e-9
    zeta_f = 0.0 if is_sub else (R_z / (rho * g * awp))                   # rise of the LCF still to come (0 for submerged neutral body)
    c_pitch = rho * g * V * gm_l
    th_up = ((R_M if is_sub else (R_M + (x_f - xg) * R_z)) / c_pitch) if abs(c_pitch) > 1e-9 else 0.0

    def res(x: float) -> float:
        return float(-zeta_f + (x - x_f) * th_up)

    pose = seq["pose"]
    s0, t0 = float(pose["sinkage_m"]), float(pose["trim_deg"])
    tan0 = math.tan(math.radians(t0))

    def total(x: float) -> float:                                        # down +; the bow (x < 0) goes down with a bow-down trim
        return s0 - x * tan0 + res(x)

    x_fp, x_ap = float(rest["x_fp"]), float(rest["x_ap"])
    L = float(seq.get("L_rest") or rest["L"])
    trim = t0 - math.degrees(th_up)
    return {"sinkage_m": total(0.0), "sinkage_lcf_m": total(x_f), "sinkage_fp_m": total(x_fp), "sinkage_ap_m": total(x_ap),
            "sinkage_cg_m": total(xg), "trim_deg": trim, "trim_m": total(x_fp) - total(x_ap), "sinkage_over_L": total(0.0) / L,
            "M_trim_about_lcf": float(R_M + (x_f - xg) * R_z),
            "stiffness": "GM_L" if static.get("GM_L") is not None else "BM_L (KG not given)",
            "pose": {"sinkage_m": s0, "trim_deg": t0}, "residual": {"sinkage_m": res(0.0), "trim_deg": -math.degrees(th_up),
                                                                    "vertical_force_N": R_z, "pitch_moment_Nm": R_M},
            "note": ("the hull was solved at the sinkage and trim of the mesh sequence (the 'pose' below) and the rest of the imbalance "
                     "is given by the hydrostatic stiffness; sinkage and trim are against the hull at rest, the trim at rest included")}


def next_pose(rest: Dict[str, Any], current: Dict[str, float], target: Dict[str, float], s: Dict[str, Any]) -> Tuple[Dict[str, float], bool]:
    """The sinkage and trim the next level is solved at: the target (the window mean of the free attitude of this
    level), each move limited to ``step_limit`` times the draught (the trim by its change of the draught over the
    length).  Returns the pose relative to rest and whether a limit acted."""
    lim = float(s["step_limit"]) * float(rest["T"])
    L = float(rest["L"])
    ds = float(target["sinkage_m"]) - float(current["sinkage_m"])
    dt = float(target["trim_deg"]) - float(current["trim_deg"])
    capped = False
    if abs(ds) > lim:
        ds, capped = math.copysign(lim, ds), True
    dz_trim = L * math.sin(math.radians(abs(dt)))
    if dz_trim > lim:
        dt, capped = math.copysign(math.degrees(math.asin(min(1.0, lim / L))), dt), True
    return {"sinkage_m": float(current["sinkage_m"]) + ds, "trim_deg": float(current["trim_deg"]) + dt}, capped


def settled(rest: Dict[str, Any], a: Dict[str, float], b: Dict[str, float], s: Dict[str, Any]) -> Dict[str, Any]:
    """Whether the sinkage and trim changed by less than the tolerance between two levels: ``attitude_tolerance``
    times the length, or 2 % of their own size, whichever is larger (the trim as its change of draught over the length)."""
    L = float(rest["L"])
    tol = float(s["attitude_tolerance"]) * L
    ds = abs(float(a["sinkage_m"]) - float(b["sinkage_m"]))
    dz = L * abs(math.sin(math.radians(float(a["trim_deg"]) - float(b["trim_deg"]))))
    tol_s = max(tol, 0.02 * abs(float(b["sinkage_m"])))
    tol_t = max(tol, 0.02 * L * abs(math.sin(math.radians(float(b["trim_deg"])))))
    return {"settled": bool(ds <= tol_s and dz <= tol_t), "sinkage_change_m": ds, "trim_change_draught_m": dz,
            "trim_change_deg": abs(float(a["trim_deg"]) - float(b["trim_deg"])), "tolerance_sinkage_m": tol_s, "tolerance_trim_draught_m": tol_t}


class AttitudeWatch:
    """The stop of a coarse level: its drag has settled (the steady-drag check of the level) and the sinkage and trim its
    loads give have settled over the same window, or the iteration cap.  Used as ``between_blocks`` of
    :func:`solver_pyfluent.run_case`.

    The sinkage and trim at every iteration come from the vertical force, the pitch moment and the resistance the solver
    monitors, with the linear hydrostatic response of the post stage (:func:`stability.attitude_history`); their band
    over the window is compared with the tolerance between two levels (:func:`settled`: ``attitude_tolerance`` times the
    length, or 2 % of the attitude the level is solved at), loosened in the ratio the level's drag tolerance is to the
    last level's.  When the attitude cannot be computed (no monitors, no hydrostatics) the drag alone decides, as
    before."""

    def __init__(self, cfg: dict, params: dict, report_file, level: Dict[str, Any], s: Dict[str, Any], rest: Dict[str, Any],
                 pose_rel: Dict[str, float], log: Callable[[str], None] = print):
        from . import stability as stab

        self.report_file, self.log, self.window = Path(report_file), log, int(level.get("window") or s["level_window"])
        self.state: Dict[str, Any] = {"drag_settled_at": None, "settled_at": None, "sinkage_band_m": None, "trim_band_draught_m": None}
        self.ok = False
        try:
            hyd = params["hydrostatics"]
            self.cg = stab.centre_of_gravity(stab.inputs(cfg), hyd, params.get("baseline_adjustment"))
            try:
                self.static = stab.static_stability(hyd, self.cg, float((cfg.get("waterline") or {}).get("trim_deg", 0.0) or 0.0))
            except Exception:
                self.static = {}
            self.hyd, self.ref = hyd, params["reference_values"]
            self.rho, self.g = float(params["fluids"]["water"]["rho"]), float(params["gravity"])
            self.factor = float((params.get("symmetry") or {}).get("force_factor", 2.0))
            self.ok = self.cg.get("x_cfd") is not None
        except Exception as exc:
            log(f"the sinkage and trim of the level cannot be followed ({exc}); the drag alone stops it")
        last_tol = float(s.get("_last_tolerance_pct") or 0.5)
        loosen = max(1.0, float(level.get("tolerance_pct") or last_tol) / last_tol)
        L = float(rest["L"])
        base = float(s["attitude_tolerance"]) * L
        self.tol_s = loosen * max(base, 0.02 * abs(float(pose_rel.get("sinkage_m", 0.0))))
        self.tol_t = loosen * max(base, 0.02 * L * abs(math.sin(math.radians(float(pose_rel.get("trim_deg", 0.0))))))
        self.L = L
        self.said = False

    def bands(self) -> Optional[Tuple[float, float]]:
        """The band of the sinkage [m] and of the trim (as its change of draught over the length, m) over the window."""
        from . import stability as stab
        from .post_pyfluent import parse_report_file

        hist = parse_report_file(self.report_file)
        ah = stab.attitude_history(hist, {"sinkage_m": 0.0, "trim_deg": 0.0}, self.hyd, self.cg, self.static, self.rho, self.g,
                                   self.ref, self.factor) if hist else None
        if ah is None or len(ah["sinkage_m"]) < self.window:
            return None
        s_w, t_w = np.asarray(ah["sinkage_m"][-self.window:]), np.asarray(ah["trim_deg"][-self.window:])
        return float(np.ptp(s_w)), float(self.L * abs(math.sin(math.radians(float(np.ptp(t_w))))))

    def __call__(self, iteration: int, conv) -> Optional[str]:
        if not conv.should_stop():
            return None                                   # the drag has not settled yet
        if self.state["drag_settled_at"] is None:
            self.state["drag_settled_at"] = int(iteration)
        if not self.ok:
            return "stop"
        b = self.bands()
        if b is None:
            return "stop"                                 # nothing to judge the attitude by: the drag decides
        self.state.update(sinkage_band_m=b[0], trim_band_draught_m=b[1])
        if b[0] <= self.tol_s and b[1] <= self.tol_t:
            self.state["settled_at"] = int(iteration)
            return "stop"
        if not self.said:
            self.said = True
            self.log(f"[sequence] the drag of the level has settled at iteration {iteration}; the sinkage and trim still move by "
                     f"{1e3 * b[0]:.3g} mm and {1e3 * b[1]:.3g} mm of draught over {self.window} iterations (tolerance "
                     f"{1e3 * self.tol_s:.3g} mm and {1e3 * self.tol_t:.3g} mm): the level goes on until they settle or its cap")
        return None


def level_attitude(res: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """The free attitude a level points to: the mean over the steady-drag window when the history is there, else the
    last iteration's estimate."""
    ah = res.get("attitude_history") or {}
    if ah.get("sinkage_mean_m") is not None and ah.get("trim_mean_deg") is not None:
        return {"sinkage_m": float(ah["sinkage_mean_m"]), "trim_deg": float(ah["trim_mean_deg"])}
    at = res.get("attitude_estimate") or {}
    if at.get("sinkage_m") is None or at.get("trim_deg") is None:
        return None
    return {"sinkage_m": float(at["sinkage_m"]), "trim_deg": float(at["trim_deg"])}


# --------------------------------------------------------------------------------------
# the history across the levels
# --------------------------------------------------------------------------------------
def join_histories(levels: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The report files of the levels on one iteration count: ``{"iteration": [...], <column>: [...], "level": [...],
    "changes": [first iteration of each level after the first]}``; a level without its file is skipped."""
    from .post_pyfluent import parse_report_file

    out: Dict[str, List[float]] = {"iteration": [], "level": []}
    changes: List[int] = []
    offset = 0
    for row in levels:
        f = row.get("report_file")
        h = parse_report_file(Path(f)) if f and Path(f).exists() else None
        if not h or "iteration" not in h or not len(h["iteration"]):
            continue
        it = np.asarray(h["iteration"], dtype=float)
        if out["iteration"]:
            changes.append(int(offset) + 1)
        for k, v in h.items():
            if k == "iteration":
                continue
            out.setdefault(k, [float("nan")] * len(out["iteration"]))
        n_before = len(out["iteration"])
        out["iteration"] += list(offset + it - it[0] + 1)
        out["level"] += [int(row["level"])] * len(it)
        for k in list(out):
            if k in ("iteration", "level"):
                continue
            col = h.get(k)
            out[k] += [float(x) for x in col] if col is not None else [float("nan")] * len(it)
        for k in out:                                                       # columns this level did not have
            if len(out[k]) < n_before + len(it):
                out[k] += [float("nan")] * (n_before + len(it) - len(out[k]))
        offset = out["iteration"][-1]
    out_np: Dict[str, Any] = {k: np.asarray(v, dtype=float) for k, v in out.items()}
    out_np["changes"] = changes
    return out_np


def history_figure(hist: Dict[str, Any], rows: Sequence[Dict[str, Any]], out_png: Path) -> Optional[str]:
    """The drag coefficient over the whole sequence with the level changes marked and each level's cells, and the
    free sinkage and trim each level pointed to."""
    if not len(hist.get("iteration", [])):
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    it = hist["iteration"]
    col = next((k for k in ("cd_drag", "rt_drag_force") if k in hist), None)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    if col:
        ax.plot(it, hist[col], lw=1.0, color="#1D4ED8")
        ax.set_ylabel("C_d (Fluent drag coefficient)" if col == "cd_drag" else "drag force [N]")
        fin = np.asarray(hist[col], dtype=float)
        fin = fin[np.isfinite(fin)]
        if fin.size:                                    # the start-up of the first level would hide the rest
            lo, hi = np.percentile(fin, [2, 98])
            pad = 0.15 * (hi - lo or abs(hi) or 1.0)
            ax.set_ylim(lo - pad, hi + pad)
    starts = [float(it[0])] + [float(c) for c in hist.get("changes", [])]
    for k, x0 in enumerate(starts):
        if k:
            ax.axvline(x0, color="#B45309", lw=1.0, ls="--")
        r = rows[k] if k < len(rows) else {}
        cells = r.get("cell_count")
        ax.text(x0, 1.0, f" L{r.get('level', k + 1)}" + (f"\n {cells / 1e6:.2g} M" if cells else ""), transform=ax.get_xaxis_transform(),
                va="top", ha="left", fontsize=8, color="#B45309")
    ax.set_xlabel("iteration (all levels)")
    ax.grid(alpha=0.3)
    ax.set_title("Drag over the mesh sequence (dashed: a new mesh)", fontsize=10)
    ax2 = axes[1]
    lv = [r for r in rows if r.get("sinkage_m") is not None]
    if lv:
        x = [r["level"] for r in lv]
        ax2.plot(x, [1e3 * r["sinkage_m"] for r in lv], "o-", color="#1D4ED8", label="sinkage at midship [mm]")
        ax2.set_ylabel("sinkage [mm] (down +)", color="#1D4ED8")
        ax3 = ax2.twinx()
        ax3.plot(x, [r["trim_deg"] for r in lv], "s--", color="#047857", label="trim [deg]")
        ax3.set_ylabel("trim [deg] (bow down +)", color="#047857")
        ax2.set_xticks(x)
    ax2.set_xlabel("level")
    ax2.grid(alpha=0.3)
    ax2.set_title("Free sinkage and trim each level points to", fontsize=10)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return str(out_png)


# --------------------------------------------------------------------------------------
# the record of a sequence
# --------------------------------------------------------------------------------------
ROW_KEYS = ("level", "factor", "cell_count", "iterations", "wall_s", "started_from", "ended", "C_T", "R_T_N", "sinkage_m", "trim_deg",
            "pose_sinkage_m", "pose_trim_deg", "sinkage_band_m", "trim_band_deg", "step_limited", "verdict", "folder", "repeat",
            "attitude_settled")


def fingerprint(cfg: dict, hydro_fingerprint: str) -> str:
    """What a resumed sequence must share with the one it goes on from."""
    sub = {"hydro": hydro_fingerprint, "sequence": settings(cfg), "stability": cfg.get("stability"),
           "convergence": (cfg.get("solver") or {}).get("convergence"), "time_scale_factor": (cfg.get("solver") or {}).get("time_scale_factor")}
    return hashlib.sha1(json.dumps(sub, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def load_state(seq_dir: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads((Path(seq_dir) / "sequence_state.json").read_text(encoding="utf-8"))
    except Exception:
        return None


def save_state(seq_dir: Path, state: Dict[str, Any]) -> None:
    p = Path(seq_dir) / "sequence_state.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=1, default=float), encoding="utf-8")
    tmp.replace(p)                                     # never half a file when the machine goes down


def summary(rows: List[Dict[str, Any]], rest: Dict[str, Any], s: Dict[str, Any], free: bool, why_fixed: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"levels": rows, "n_levels": len(rows), "free_motion": free, "why_fixed": why_fixed or None,
                           "interpolated": sum(1 for r in rows if r.get("started_from") == "interpolated"),
                           "repeats": sum(1 for r in rows if r.get("repeat")),
                           "settings": {k: s[k] for k in ("levels", "ratio", "level_iterations", "level_tolerance_pct", "level_window",
                                                          "step_limit", "attitude_tolerance", "interpolate", "level_attitude_stop", "repeat_last")}}
    att = [r for r in rows if r.get("sinkage_m") is not None]
    if free and len(att) >= 2:
        out["final_change"] = settled(rest, att[-1], att[-2], s)
        out["settled"] = out["final_change"]["settled"]
    elif free:
        out["settled"] = None
    return out


def write_outputs(seq_dir: Path, summ: Dict[str, Any], project: str) -> Dict[str, Any]:
    seq_dir.mkdir(parents=True, exist_ok=True)
    rows = summ["levels"]
    with open(seq_dir / "sequence_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(ROW_KEYS)
        for r in rows:
            w.writerow([r.get(k) for k in ROW_KEYS])
    hist = join_histories(rows)
    if len(hist.get("iteration", [])):
        cols = [k for k in hist if k not in ("changes",)]
        with open(seq_dir / "sequence_history.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for i in range(len(hist["iteration"])):
                w.writerow([hist[k][i] for k in cols])
        summ["level_changes"] = hist["changes"]
    try:
        png = history_figure(hist, rows, seq_dir / "sequence_history.png")
        if png:
            summ["figure"] = png
    except Exception as exc:
        print(f"[sequence] history figure not drawn: {exc}")
    (seq_dir / "sequence_results.json").write_text(json.dumps(summ, indent=2, default=float), encoding="utf-8")
    (seq_dir / "sequence_results.md").write_text(markdown(summ, project), encoding="utf-8")
    return summ


def markdown(summ: Dict[str, Any], project: str) -> str:
    L = [f"# Mesh sequence — {project}", "",
         f"{summ['n_levels']} levels, coarse to fine; " + ("the hull moved to its sinkage and trim between the levels" if summ.get("free_motion")
                                                          else "the hull fixed" + (f" ({summ['why_fixed']})" if summ.get("why_fixed") else "")) + ".", "",
         "| Level | Size factor | Cells | Iterations | Wall time | Started from | Ended | C_T | Sinkage [mm] | Trim [deg] |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summ["levels"]:
        def f(v, fmt):
            return fmt.format(v) if v is not None else "—"
        L.append(f"| {r['level']}{' (again)' if r.get('repeat') else ''} | {r['factor']:.3g} | {f(r.get('cell_count'), '{:,}')} | {f(r.get('iterations'), '{}')} | "
                 f"{wall_words(r.get('wall_s'))} | {r.get('started_from', '—')} | "
                 f"{r.get('ended', '—')} | {f(r.get('C_T'), '{:.5f}')} | {f(None if r.get('sinkage_m') is None else 1e3 * r['sinkage_m'], '{:.3g}')} | "
                 f"{f(r.get('trim_deg'), '{:.3g}')} |")
    fc = summ.get("final_change")
    if fc:
        L += ["", f"Between the last two levels the sinkage changed by {1e3 * fc['sinkage_change_m']:.3g} mm (tolerance {1e3 * fc['tolerance_sinkage_m']:.3g} mm) "
                  f"and the trim by {fc['trim_change_deg']:.3g} deg: " + ("settled." if fc["settled"] else "not settled — add a level or continue the last one.")]
    return "\n".join(L) + "\n"


def wall_words(seconds) -> str:
    """'1 h 05 min', '12 min', '40 s' or '—'."""
    if seconds is None:
        return "—"
    t = float(seconds)
    if t < 60:
        return f"{t:.0f} s"
    h, m = int(t // 3600), int(round((t % 3600) / 60.0))
    if m == 60:
        h, m = h + 1, 0
    return f"{h} h {m:02d} min" if h else f"{m} min"


# --------------------------------------------------------------------------------------
# running it
# --------------------------------------------------------------------------------------
def run_sequence(cfg: dict, rest_params: dict, work: str | Path, *, hydro_fingerprint: str, user_fingerprint: str,
                 iterations: Optional[int] = None, should_stop: Optional[Callable[[], Any]] = None,
                 on_level_done: Optional[Callable[[int, int, Dict[str, Any]], None]] = None, dry: bool = False) -> Dict[str, Any]:
    """Run the sequence.  ``rest_params``: the hydro stage's parameters of the hull at rest (the waterline as given).
    ``iterations`` (the run dialog's count) is the last level's.  Returns the summary, with ``final`` = the last level's
    parameters, mesh, solver manifest and results when it ran (the caller records them as the run's)."""
    from . import geometry_pygeometry as geo
    from . import hydrostatics as hydro
    from . import meshing_pyfluent as msh
    from . import post_pyfluent as post
    from . import powering as pw_mod
    from . import sanity
    from . import solver_pyfluent as sol

    work = Path(work)
    seq_dir = work / "sequence"
    s = settings(cfg)
    levels = plan(cfg, rest_params)
    free, why_fixed = free_motion_possible(cfg, s)
    if dry:
        dry_run(cfg, rest_params)
        return {"levels": [], "dry_run": True}
    cad = Path(cfg["hull"]["file"])
    rest = rest_state(rest_params, cfg)
    fp = fingerprint(cfg, hydro_fingerprint)
    st = load_state(seq_dir) if s["resume"] else None
    if st and st.get("fingerprint") == fp and not st.get("finished"):
        rows = list(st.get("rows") or [])
        levels += list(st.get("extra_levels") or [])      # a repeat of the last level that was decided before the stop
        for lv in levels:
            lv["of"] = len(levels)
        pose_rel = st.get("next_pose") or {"sinkage_m": 0.0, "trim_deg": 0.0}
        interp = st.get("interp_file") if st.get("interp_file") and Path(st["interp_file"]).exists() else None
        geom = st.get("geometry") or {}
        print(f"[sequence] going on from level {len(rows) + 1} of {len(levels)} (an interrupted sequence of the same set-up)")
    else:
        if seq_dir.exists():
            shutil.rmtree(seq_dir, ignore_errors=True)  # a finished or different sequence: its levels are not this one's
        rows, pose_rel, interp, geom = [], {"sinkage_m": 0.0, "trim_deg": 0.0}, None, {}
    seq_dir.mkdir(parents=True, exist_ok=True)
    (seq_dir / "rest_params.json").write_text(json.dumps(rest_params, indent=1, default=float), encoding="utf-8")
    if not free:
        print(f"[sequence] the hull is kept at its waterline: {why_fixed}")
    t_all = time.time()
    stop = None
    final: Dict[str, Any] = {}
    state = {"fingerprint": fp, "finished": False, "rows": rows, "next_pose": pose_rel, "interp_file": interp, "geometry": geom,
             "extra_levels": [lv for lv in levels if lv.get("repeat")]}
    s["_last_tolerance_pct"] = next((lv["tolerance_pct"] for lv in levels if lv["last"]), 0.5)
    may_repeat = free and int(s.get("repeat_last") or 0) > 0
    while len(rows) < len(levels):
        lv = levels[len(rows)]
        k, n, last = lv["level"], lv["of"], lv["last"]
        folder = work if last else seq_dir / f"{k}_level{k}"
        folder.mkdir(parents=True, exist_ok=True)
        at_rest = abs(pose_rel["sinkage_m"]) < 1e-12 and abs(pose_rel["trim_deg"]) < 1e-12
        pose = None if at_rest else pose_from_rest(rest, pose_rel["sinkage_m"], pose_rel["trim_deg"])
        c_lv = cfg_for_level(cfg, rest, pose, lv["factor"], level=lv, light_post=not last, base_params=rest_params)
        label = f"level {k}/{n} (size factor {lv['factor']:.3g}" + (f", ~{lv['cells_estimate'] / 1e6:.2g} M cells" if lv.get("cells_estimate") else "") + ")"
        print(f"\n[sequence] ===== {label}" + (f": hull at sinkage {1e3 * pose_rel['sinkage_m']:.3g} mm, trim {pose_rel['trim_deg']:.3g} deg" if not at_rest else "") + " =====")
        progress.report(point=k, points=n, point_label=label, task="hydrostatics of the pose")
        t0 = time.time()
        params = hydro.compute_parametric_setup(c_lv, rest_params["source_mesh"], folder / "hydro")
        params = pin_to_rest(params, rest, {"level": k, "of": n, "factor": lv["factor"], "user_fingerprint": user_fingerprint})
        params["config_fingerprint"] = hydro_fingerprint_of(c_lv)
        (folder / "hydro" / "hull_params.json").write_text(json.dumps(params, indent=2, default=float), encoding="utf-8")
        try:
            from . import hydro_figure

            hydro_figure.figure(folder / "hydro" / "hull_cfd_frame_full.stl", params, c_lv, folder / "hydro" / "hydrostatics.png")
            from . import hull_figure

            hull_figure.figure(folder / "hydro" / "hull_cfd_frame_full.stl", params, folder / "hydro" / "hull_as_understood.png")
        except Exception as exc:
            print(f"[sequence] hydrostatics picture not drawn: {exc}")
        # the domain: built again when the hull moved (or for the run folder), else the first level's
        moved = (geom.get("pose") != [round(pose_rel["sinkage_m"], 12), round(pose_rel["trim_deg"], 12)])
        if not geom.get("file") or (free and moved):
            progress.report(task="geometry of the domain")
            gman = geo.build_domain(c_lv, params, cad, folder / "geometry")
            geom = {"file": gman["preferred_file"], "manifest": str(folder / "geometry" / "geometry_manifest.json"),
                    "pose": [round(pose_rel["sinkage_m"], 12), round(pose_rel["trim_deg"], 12)]}
        ns = None
        try:
            ns = json.loads(Path(geom["manifest"]).read_text(encoding="utf-8")).get("named_selections")
        except Exception:
            pass
        progress.report(task="meshing")
        man_m = msh.mesh_hull_domain(c_lv, params, geom["file"], folder / "mesh", named_selections=ns)
        req = should_stop() if should_stop is not None else None
        if req in ("save", "discard"):
            stop = {"mode": "discard", "requested": req, "level": k, "of": n, "kept": len(rows), "before_first_iteration": True}
            print(f"[sequence] stop requested during the meshing of level {k}: the sequence ends before its solve")
            break
        m = sol.setup_case(c_lv, params, man_m["mesh_file"], folder / "solver")
        res, started, written, failed = None, "initialisation", None, None
        try:
            m.setdefault("cell_count", man_m.get("cell_count"))
            log = sol.StageLog("sequence")
            zones_fluid = list((m.get("zones") or {}).get("fluid") or [])
            if interp and s["interpolate"]:
                progress.report(task="interpolating the previous level's solution")
                if sol.read_interpolation(m["_solver"], interp, zones_fluid, log):
                    started = "interpolated"
            n_it = iterations if last else lv["iterations"]
            watch = (AttitudeWatch(c_lv, params, m["report_file"], lv, s, rest, pose_rel)
                     if (not last and free and s.get("level_attitude_stop", True)) else None)
            po = None
            if last and pw_mod.disk_model(c_lv):           # the last mesh: the bare hull, then the disk (unless it is solved again)
                go_on = (lambda r, _lv=lv: not would_repeat(rows, rest, s, r, _lv)) if may_repeat else None
                po = pw_mod.run(c_lv, params, m, folder / "solver", folder / "post", n_it, should_stop=should_stop,
                                interpolated_start=(started == "interpolated"), go_on=go_on)
                res = po.get("results")
                m = po.get("bare_manifest") or po["manifest"]
                if po.get("bare_manifest") and po["manifest"].get("case_data_final") and po["manifest"].get("stopped") != "discard":
                    po["selfprop_case"] = po["manifest"]["case_data_final"]
                if res is None:
                    m["stopped"] = m.get("stopped") or "discard"
            else:
                try:
                    m = sol.run_case(c_lv, m, folder / "solver", n_it, should_stop=should_stop, interpolated_start=(started == "interpolated"),
                                     between_blocks=watch)
                except RuntimeError as exc:
                    if last:
                        raise
                    failed = str(exc)                     # a coarse level that blew up ends the sequence with what was reached
                    m["stopped"] = "discard"
            if m.get("stopped") != "discard" and po is None:
                progress.report(task="post-processing" if last else "forces and moments of the level")
                res = post.post_process(c_lv, params, None, folder / "post", solver=m["_solver"], report_file=m["report_file"], study_point=not last)
            # the next level starts from this one; the last level may be solved again from its own solution (with a disk, only
            # when it left the disk for that solve: a solution with the propeller working is not the next bare start)
            again = may_repeat and (po is None or bool(po.get("deferred")))
            if res is not None and s["interpolate"] and (not last or again):
                ip_dir = seq_dir if last else folder / "solver"
                written = sol.write_interpolation(m["_solver"], ip_dir / f"{cfg.get('project_name', 'hull')}_level{k}.ip", zones_fluid, log)
        finally:
            sol_s = m.get("_solver")
            if sol_s is not None:
                try:
                    sol_s.exit()
                except Exception as exc:
                    print(f"[sequence] Fluent session not closed cleanly: {exc}")
                    try:
                        getattr(sol_s, "force_exit", lambda: None)()
                    except Exception:
                        pass
                finally:
                    try:
                        getattr(progress, "unregister_session", lambda _s: None)(sol_s)
                    except Exception:
                        pass
        if failed:
            stop = {"mode": "diverged", "level": k, "of": n, "kept": len(rows), "said": failed, "before_first_iteration": False}
            print(f"[sequence] level {k} blew up and the sequence ends there ({failed})")
            break
        if res is None:
            stop = {"mode": "discard", "requested": m.get("stopped_before_first_block") or "discard", "level": k, "of": n, "kept": len(rows),
                    "before_first_iteration": bool(m.get("stopped_before_first_block"))}
            print(f"[sequence] stopped by the user during level {k}: this level is discarded")
            break
        att = level_attitude(res)                     # with the hull fixed it is what the free hull would do
        verdict = sanity.of(res).get("verdict")
        fs = res.get("full_ship") or {}
        ah = res.get("attitude_history") or {}
        row = {"level": k, "factor": lv["factor"], "cell_count": int(man_m.get("cell_count") or m.get("cell_count") or 0) or None,
               "iterations": int(m.get("iterations_run") or 0), "wall_s": time.time() - t0, "started_from": started,
               "ended": m.get("stopped") or "iteration cap", "C_T": fs.get("C_T"), "R_T_N": fs.get("R_total"),
               "sinkage_m": att["sinkage_m"] if att else None, "trim_deg": att["trim_deg"] if att else None,
               "pose_sinkage_m": pose_rel["sinkage_m"], "pose_trim_deg": pose_rel["trim_deg"],
               "sinkage_band_m": ah.get("sinkage_band_m"), "trim_band_deg": ah.get("trim_band_deg"), "step_limited": False,
               "verdict": verdict, "folder": str(folder), "report_file": m.get("report_file"), "interp_file": written,
               "repeat": bool(lv.get("repeat")),
               "attitude_settled": (None if watch is None or watch.state["drag_settled_at"] is None else watch.state["settled_at"] is not None)}
        if watch is not None and m.get("stopped") == "converged":
            row["ended"] = "drag and attitude settled" if watch.state["settled_at"] is not None else "drag settled"
        if free and not last:
            if att is None:
                print(f"[sequence] level {k} gave no sinkage and trim: the next level keeps this pose")
            elif verdict == "invalid":
                print(f"[sequence] level {k}'s result is outside the physical limits: the next level keeps this pose")
            else:
                pose_rel, row["step_limited"] = next_pose(rest, pose_rel, att, s)
                if row["step_limited"]:
                    print(f"[sequence] the move after level {k} was limited to {s['step_limit']:g} x the draught")
        rows.append(row)
        interp = written
        state.update(rows=rows, next_pose=pose_rel, interp_file=interp, geometry=geom)
        save_state(seq_dir, state)
        if last:
            final = {"params": params, "mesh": man_m, "manifest": m, "results": res, "geometry": geom,
                     "powering_out": po if (po is not None and not po.get("deferred")) else None}
        if on_level_done:
            on_level_done(k, n, row)
        req = should_stop() if should_stop is not None else None
        if not last and (m.get("stopped") in ("save", "discard") or req in ("save", "discard", "stage")):
            stop = {"mode": m.get("stopped") if m.get("stopped") in ("save", "discard") else req, "level": k, "of": n, "kept": len(rows),
                    "before_first_iteration": False}
            print(f"[sequence] stop requested: the sequence ends after level {k}")
            break
        if last and may_repeat and req is None and m.get("stopped") not in ("save", "discard") and verdict != "invalid":
            extra = repeat_level(rows, rest, s, lv, levels, work, seq_dir)
            if extra is not None:
                pose_rel, rows[-1]["step_limited"] = next_pose(rest, pose_rel, {"sinkage_m": rows[-1]["sinkage_m"], "trim_deg": rows[-1]["trim_deg"]}, s)
                state.update(rows=rows, next_pose=pose_rel, extra_levels=state["extra_levels"] + [extra])
                save_state(seq_dir, state)
    summ = summary(rows, rest, s, free, why_fixed)
    summ.update(elapsed_s=time.time() - t_all, stopped=stop is not None, stop=stop)
    summ = write_outputs(seq_dir, summ, str(cfg.get("project_name", "hull")))
    state["finished"] = bool(final) and stop is None
    save_state(seq_dir, state)
    if state["finished"] and rows and rows[-1].get("interp_file"):
        ip = Path(rows[-1]["interp_file"])               # the last mesh's own solution, kept only for a repeat
        if ip.parent == seq_dir:
            try:
                ip.unlink()
            except OSError:
                pass
    if final:
        summ["final"] = final
    if summ.get("settled") is False:
        fc = summ["final_change"]
        print(f"[sequence] the sinkage and trim are not settled: between the last two levels they changed by {1e3 * fc['sinkage_change_m']:.3g} mm "
              f"and {fc['trim_change_deg']:.3g} deg")
    return summ


def would_repeat(rows: List[Dict[str, Any]], rest: Dict[str, Any], s: Dict[str, Any], res: Dict[str, Any], lv: Dict[str, Any]) -> bool:
    """Whether a last level with these results will be solved again (its sinkage and trim differ from the level before
    by more than the tolerance, and a repeat is left): a working disk then waits for that solve."""
    att = level_attitude(res)
    prev = next((r for r in reversed(rows) if r.get("sinkage_m") is not None), None)
    done = sum(1 for r in rows if r.get("repeat")) + (1 if lv.get("repeat") else 0)
    if att is None or prev is None or done >= int(s.get("repeat_last") or 0) or sanity_invalid(res):
        return False
    return not settled(rest, att, prev, s)["settled"]


def sanity_invalid(res: Dict[str, Any]) -> bool:
    try:
        from . import sanity

        return sanity.of(res).get("verdict") == "invalid"
    except Exception:
        return False


def repeat_level(rows: List[Dict[str, Any]], rest: Dict[str, Any], s: Dict[str, Any], lv: Dict[str, Any], levels: List[Dict[str, Any]],
                 work: Path, seq_dir: Path) -> Optional[Dict[str, Any]]:
    """After the last level: when its sinkage and trim differ from the level before by more than the tolerance and
    repeats are left, keep its history and results in ``sequence/<k>_level<k>/`` (the run folder is solved again) and add
    one more level of the same size.  Returns the new level, or None."""
    att = [r for r in rows if r.get("sinkage_m") is not None]
    done = sum(1 for r in rows if r.get("repeat"))
    if len(att) < 2 or att[-1] is not rows[-1] or done >= int(s.get("repeat_last") or 0):
        return None
    chk = settled(rest, att[-1], att[-2], s)
    if chk["settled"]:
        return None
    row, k = rows[-1], rows[-1]["level"]
    keep = seq_dir / f"{k}_level{k}"
    for sub, name in (("solver", "coefficients.out"), ("post", "resistance_results.json"), ("post", "attitude_history.csv"),
                      ("solver", "wall_time.csv")):
        src = Path(work) / sub / name
        if src.is_file():
            (keep / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, keep / sub / name)
    if (keep / "solver" / "coefficients.out").is_file():
        row["report_file"] = str(keep / "solver" / "coefficients.out")
    row["folder"] = str(keep)
    extra = dict(lv, level=int(k) + 1, repeat=True, last=True)
    levels.append(extra)
    for x in levels:
        x["of"] = len(levels)
    print(f"[sequence] the sinkage and trim of the last mesh differ from the mesh before by {1e3 * chk['sinkage_change_m']:.3g} mm and "
          f"{chk['trim_change_deg']:.3g} deg (tolerance {1e3 * chk['tolerance_sinkage_m']:.3g} mm): the last mesh is solved again at the "
          "sinkage and trim it pointed to")
    return extra


def hydro_fingerprint_of(c: dict) -> Optional[str]:
    """The pipeline's fingerprint of a level's configuration (None when the pipeline module is not importable)."""
    try:
        import run_hull_resistance as pipe

        return pipe.config_fingerprint(c)
    except Exception:
        return None


def result_block(summ: Dict[str, Any]) -> Dict[str, Any]:
    """What the run's results keep of the sequence (the reports and the sanity limits read it)."""
    keep = ("n_levels", "free_motion", "why_fixed", "interpolated", "settled", "final_change", "elapsed_s", "stopped", "level_changes", "figure",
            "repeats", "settings")
    out = {k: summ.get(k) for k in keep if k in summ}
    out["levels"] = [{k: r.get(k) for k in ROW_KEYS} for r in summ.get("levels", [])]
    return out
