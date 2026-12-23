"""
powering.py — the self-propelled run: the bare hull first, then the body-force disk with the rpm loop.

Phase 1 solves the bare hull until its drag has settled (the steady-drag check, at most
``powering.bare_iterations``); the full post-processing then gives the resistance R_T0 and everything else of a
resistance run (these stay the run's resistance results).  Phase 2 switches the disk on in the same session and goes
on: between the blocks of iterations the inflow plane upstream of the disk gives the speed of advance (less the
disk's own induction), the open-water curve the thrust and torque at the current rate of revolutions, and the rate
moves towards the point where the thrust equals the resistance of the self-propelled hull less F_D.  The phase ends
when the thrust balance has held for two updates and the drag has settled, or at its iterations.  Phase 2 writes into
``solver/selfprop/`` (report file, autosaves, the loop's state after every update, ``<project>_selfprop.cas.h5``).

The set-up calls were checked in a live Fluent 2026 R1 session without iterating (tools/probe_disk.py): the
momentum sources of the mixture phase take the disk's expressions, and a VolumeInt report per fluid zone follows the
load.  A VOF case can have several fluid zones (water and air): the disk is set on every one and the thrust is the sum
of the reports.  The sources acting while Fluent iterates are still unverified.  What Fluent offers is logged when a
call fails, and the run then ends after phase 1 with the resistance and a statement that the powering was not
computed.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import progress
from . import propeller as pr

RENORM_LIMITS = (0.2, 5.0)   # the scale between the load set and what the disk's cells carry (0.17.0: was 0.5 to 2, which a disk with
                             # one cell across its thickness, 2.1 times its load, reached at every update)
DEFAULTS = {"bare_iterations": 1500, "self_propelled_iterations": None, "thickness_over_D": 0.05, "inflow_offset_over_D": 0.5,
            "relax": 0.6, "max_step": 0.15, "tolerance": 0.005, "rpm_start": None, "hand": "right", "window": 100,
            "inflow_to_disk": True}


def settings(cfg: dict) -> Dict[str, Any]:
    s = dict(DEFAULTS)
    s.update({k: v for k, v in ((cfg.get("powering") or {}).items()) if v is not None})
    s["hand"] = str(((cfg.get("propeller") or {}).get("hand")) or s["hand"]).lower()
    return s


# The passes of the water past the hull a mean over a whole swing of the bare hull's drag needs: the same rule as any
# drag's (budget.SWING_PASSES_MIN, with the evidence of the live runs); with fewer, R_T0 was the mean of the last
# iterations of a swing, 10 to 60 % off the long-run value.
BARE_PASSES_MIN = 15.0          # = budget.SWING_PASSES_MIN (a test holds them equal)


def sweep_phase_iterations(params: dict, cfg: dict, speeds: List[float], budgets: List[int]) -> Dict[str, List[int]]:
    """The iteration caps of the two phases at every speed of a self-propelled sweep: each phase at least the sweep's
    budget for that speed (a resistance-only sweep gives the bare hull that much) and at least its own setting
    (powering.bare_iterations, powering.self_propelled_iterations) scaled with the speed as the sweep's budget is.
    16 November: the bare hull kept 600 iterations at every speed while the sweep's 968 and 800 went to the disk.  The
    convergence policy still ends the bare hull once its drag has settled."""
    from . import budget

    s = settings(cfg)

    def own(base: int) -> List[int]:
        try:
            return budget.sweep_iterations(params, cfg, speeds, int(base))
        except Exception:
            return [int(base)] * len(speeds)

    bare = [max(int(b), int(x)) for b, x in zip(own(int(s["bare_iterations"])), budgets)]
    prop = ([max(int(b), int(x)) for b, x in zip(own(int(s["self_propelled_iterations"])), budgets)]
            if s.get("self_propelled_iterations") else [int(x) for x in budgets])
    return {"bare": bare, "propeller": prop}


def mrf_blade_model(cfg: dict) -> bool:
    pc = cfg.get("propeller") or {}
    return bool(pc.get("enabled", True)) and str(pc.get("model") or "none").lower() in ("mrf_blade", "mrf", "blade_mrf")


def disk_model(cfg: dict) -> bool:
    pc = cfg.get("propeller") or {}
    return bool(pc.get("enabled", True)) and str(pc.get("model") or "none").lower() in ("disk", "mrf_blade", "mrf", "blade_mrf")


def disk_geometry(params: dict, cfg: dict) -> Dict[str, float]:
    p = params.get("propeller") or {}
    if not p.get("diameter"):
        raise ValueError("the propeller has no diameter: set the propeller plane (Domain & BOI page or propeller: in the configuration)")
    D = float(p["diameter"])
    hub = float(p.get("hub_diameter") or 0.18 * D)
    s = settings(cfg)
    return {"x": float(p["x"]), "y": float(p.get("y") or 0.0), "z": float(p["z"]), "D": D, "R": 0.5 * D, "hub_ratio": hub / D,
            "thickness": float(s["thickness_over_D"]) * D, "inflow_x": float(p["x"]) - float(s["inflow_offset_over_D"]) * D,
            "inflow_offset": -float(s["inflow_offset_over_D"]) * D}


def disk_geometries(params: dict, cfg: dict, half: bool) -> List[Dict[str, Any]]:
    """The geometry of every disk the domain holds (``arrangement.modelled``): one for a single screw, one for twin
    screws in a half domain (the starboard disk), two for twin screws in a full domain.  Each with its hand and the
    suffix of its names in Fluent ('' for one disk, '_1', '_2' for two)."""
    from . import arrangement as arr_mod

    arr = arr_mod.from_params(params)
    s = settings(cfg)
    if arr is None:
        return [dict(disk_geometry(params, cfg), hand=s["hand"], suffix="", name="propeller")]
    disks = arr.modelled("half" if half else "full") or [arr.first]
    out = []
    for k, d in enumerate(disks):
        D = float(d.diameter)
        out.append({"x": float(d.x), "y": float(d.y), "z": float(d.z), "D": D, "R": 0.5 * D, "hub_ratio": float(d.hub_diameter) / D,
                    "thickness": float(s["thickness_over_D"]) * D, "inflow_x": float(d.x) - float(s["inflow_offset_over_D"]) * D,
                    "inflow_offset": -float(s["inflow_offset_over_D"]) * D,
                    "hand": d.hand if arr.n_propellers >= 2 else s["hand"], "name": d.name,
                    "suffix": "" if len(disks) == 1 else f"_{k + 1}"})
    return out


INFLOW_MAX_BLOCKED = 0.05          # the hull may cover this share of the inflow plane's annulus before the plane moves
INFLOW_MIN_OFFSET_OVER_D = 0.2     # the closest the inflow plane comes to the disk


def load_hull(work_dir: Path):
    """The closed hull of the run in the CFD frame (hydro/hull_cfd_frame_full.stl), or None."""
    stl = Path(work_dir) / "hydro" / "hull_cfd_frame_full.stl"
    if not stl.exists():
        return None
    try:
        import trimesh

        return trimesh.load(str(stl))
    except Exception:
        return None


def blocked_fraction(hull, x: float, g: Dict[str, float]) -> float:
    """The share of the disk's annulus, moved to the plane x, that lies inside the hull (area weighted)."""
    from . import wake as wk

    if hull is None:
        return 0.0
    d = wk.PropellerDisk(x=float(x), y=g["y"], z=g["z"], diameter=g["D"], hub_diameter=g["hub_ratio"] * g["D"])
    _R, _T, Y, Z, dA = wk.polar_grid(d)
    try:
        ins = np.asarray(hull.contains(np.column_stack([np.full(Y.size, d.x), Y.ravel(), Z.ravel()])), dtype=bool).reshape(Y.shape)
    except Exception:
        return 0.0
    return float(dA[ins].sum() / dA.sum())


def place_inflow(g: Dict[str, float], hull) -> Dict[str, float]:
    """The inflow plane where its annulus is clear of the hull: the configured offset upstream, moved towards the disk
    in steps of 0.05 D (not closer than 0.2 D) while the hull covers more than 5 % of the annulus.  Cells that stay
    inside the hull are masked out of the mean.  Returns the geometry with ``inflow_x``, ``inflow_offset``,
    ``inflow_offset_over_D``, ``inflow_blocked`` and ``inflow_moved``."""
    D = g["D"]
    start = -g["inflow_offset"] / D
    k = start
    f = blocked_fraction(hull, g["x"] - k * D, g)
    while f > INFLOW_MAX_BLOCKED and k - 0.05 >= INFLOW_MIN_OFFSET_OVER_D - 1e-9:
        k = round(k - 0.05, 6)
        f = blocked_fraction(hull, g["x"] - k * D, g)
    return dict(g, inflow_x=g["x"] - k * D, inflow_offset=-k * D, inflow_offset_over_D=k, inflow_blocked=f,
                inflow_moved=bool(k < start - 1e-9))


SAME_MESH_FLOOR = 0.6             # a chosen diameter below this share of the mesh's disk needs a new mesh


def resize_disks(geoms: List[Dict[str, Any]], D_new: float, hull, s: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The disks with another diameter on the same shaft centres.  The thickness stays that of the disk the mesh was built
    for (in metres), so its three cells across stay; the inflow plane moves to the configured offset of the new diameter."""
    out = []
    for gk in geoms:
        off = float(s["inflow_offset_over_D"])
        g2 = dict(gk, D=float(D_new), R=0.5 * float(D_new), inflow_offset=-off * float(D_new), inflow_x=float(gk["x"]) - off * float(D_new))
        out.append(place_inflow(g2, hull))
    return _one_plane(out)


def _one_plane(geoms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Two disks share one inflow plane: at the furthest offset either asks."""
    if len(geoms) > 1:
        off = max(float(gk["inflow_offset_over_D"]) for gk in geoms)
        for gk in geoms:
            gk.update(inflow_offset_over_D=off, inflow_offset=-off * gk["D"], inflow_x=gk["x"] - off * gk["D"])
    return geoms


def disk_curve(saved: Optional[Dict[str, Any]], cfg: dict) -> "pr.OpenWater":
    """The open-water curve the disk carried: the one the program chose (saved with the run), else the configuration's."""
    if saved and saved.get("source") == "synthesized_blade" and isinstance(saved.get("table"), (list, tuple)) and len(saved["table"]) >= 3:
        return pr.curve_from_cfg({"propeller": {"open_water": saved}})
    if saved and saved.get("measured"):
        raise ValueError("measured disk curve missing from the saved run")
    if saved and saved.get("Z") and saved.get("P_D") and saved.get("AE_A0") and saved.get("source") != "synthesized_blade":
        return pr.bseries(int(saved["Z"]), float(saved["AE_A0"]), float(saved["P_D"]), strict=False)
    return pr.curve_from_cfg(cfg)


def _design_step(when: str, results: Optional[dict], params: dict, cfg: dict, post_dir: Path, tag: str, log) -> Optional[Dict[str, Any]]:
    """One design of the disk's propeller (``propdesign.design`` around the disk the mesh is built for), written to
    post/propeller_design_<tag>.json; the choice, or None."""
    from . import propdesign as pd

    try:
        d = pd.design(results, params, cfg, None, _room=pd.room_from_disk(params, pd._scale(results, cfg)))
    except Exception as exc:
        log(f"[powering] the propeller could not be designed {when} ({type(exc).__name__}: {exc}); the disk keeps the configuration's")
        return None
    try:
        Path(post_dir).mkdir(parents=True, exist_ok=True)
        (Path(post_dir) / f"propeller_design_{tag}.json").write_text(json.dumps(pd._clean(d), indent=1, default=float), encoding="utf-8")
    except Exception:
        pass
    ch = pd.choice(d)
    if not ch:
        log(f"[powering] no propeller could be designed {when}: {d.get('no_recommendation')}; the disk keeps the configuration's")
        return None
    dc = d.get("diameter_choice") or {}
    ch.update(when=when, tag=tag, rpm_note=d.get("rpm_note") or "", diameter_why=dc.get("why"), diameter_rule=dc.get("rule"))
    log(f"[powering] propeller {when}: B{ch['Z']}-{100 * ch['AE_A0']:.0f}, P/D {ch['P_D']:.4g}, D {ch['D']:.4g} m (model {ch['D_model']:.4g} m: "
        f"{dc.get('why') or 'the largest that fits'}), {ch['rpm']:.4g} rpm, eta_D {ch['eta_D']:.3f}; resistance: {ch['basis']}; "
        f"w and t: {ch['factors']}")
    if ch["rpm_note"]:
        log(f"[powering] {ch['rpm_note']}")
    return ch


def _take(ch: Dict[str, Any], geoms: List[Dict[str, Any]], D_mesh: float, hull, s: Dict[str, Any], cfg: dict):
    """The disks and the curve of a choice on this mesh, or None when the diameter is below the same-mesh floor."""
    floor = float(((cfg.get("powering") or {}).get("same_mesh_floor")) or SAME_MESH_FLOOR)
    ratio = float(ch["D_model"]) / float(D_mesh)
    if ratio < floor - 1e-9:
        return None
    ow = pr.bseries(int(ch["Z"]), float(ch["AE_A0"]), float(ch["P_D"]))
    new = resize_disks(geoms, float(ch["D_model"]), hull, s) if abs(ratio - 1.0) > 1e-9 else geoms
    prop = {k: ch.get(k) for k in ("Z", "AE_A0", "P_D", "D_model", "D", "rpm", "eta_D", "P_D_W", "basis", "factors", "when", "tag",
                                   "rpm_note", "diameter_why", "diameter_rule")}
    prop.update(D_mesh=float(D_mesh), ratio_to_mesh=ratio, same_mesh=True, source="bseries")
    return ow, new, prop


def _close(prev: Optional[Dict[str, Any]], ch: Dict[str, Any], tol: float) -> bool:
    """Two propellers the same within ``tol``: the pitch ratio, the diameter and the delivered power."""
    if not prev:
        return False
    for k in ("P_D", "D", "P_D_W"):
        a, b = prev.get(k), ch.get(k)
        if a is None or b is None or abs(float(b) - float(a)) > tol * max(abs(float(a)), 1e-12):
            return False
    return int(prev.get("Z") or 0) == int(ch.get("Z") or 0)


def _pass_row(k: int, prop: Optional[Dict[str, Any]], p: Dict[str, Any]) -> Dict[str, Any]:
    ship = p.get("ship") or {}
    return {"pass": k, "propeller": (f"B{prop['Z']}-{100 * float(prop['AE_A0']):.0f}, P/D {float(prop['P_D']):.4g}" if prop else "as given"),
            "D": (prop or {}).get("D"), "D_model": (prop or {}).get("D_model"), "rpm": p.get("rpm"), "t": p.get("t"), "w_T": p.get("w_T"),
            "eta_D": p.get("eta_D"), "P_D": p.get("P_D"), "rpm_ship": ship.get("rpm"), "P_DS": ship.get("P_DS"), "settled": p.get("settled"),
            "chosen": (prop or {}).get("when")}


def _valid_radial_loading(rl: Any) -> Optional[Dict[str, List[float]]]:
    """Validate a custom radial loading dictionary (``r_over_R`` >= 4 stations, ``dT_dr``, ``dQ_dr``)."""
    if not isinstance(rl, dict):
        return None
    xr_raw = rl.get("r_over_R")
    dt_raw = rl.get("dT_dr") if rl.get("dT_dr") is not None else rl.get("dT_dr_Nm")
    dq_raw = rl.get("dQ_dr") if rl.get("dQ_dr") is not None else rl.get("dQ_dr_N")
    if xr_raw is None or dt_raw is None or dq_raw is None:
        return None
    try:
        xr = [float(x) for x in xr_raw]
        dt = [float(x) for x in dt_raw]
        dq = [float(x) for x in dq_raw]
    except (TypeError, ValueError):
        return None
    if len(xr) < 4 or len(dt) != len(xr) or len(dq) != len(xr):
        return None
    return {"r_over_R": xr, "dT_dr": dt, "dQ_dr": dq}


def _disk_expressions_for(gk: Dict[str, Any], sfx: str, hand: str) -> Dict[str, str]:
    rl = _valid_radial_loading(gk.get("radial_loading"))
    if rl is not None:
        return pr.custom_radial_source_expressions(
            gk["x"], gk["y"], gk["z"], gk["R"], gk["hub_ratio"], gk["thickness"],
            rl["r_over_R"], rl["dT_dr"], rl["dQ_dr"],
            hand=hand, T_name=f"T_prop{sfx}", Q_name=f"Q_prop{sfx}",
        )
    return pr.source_expressions(
        gk["x"], gk["y"], gk["z"], gk["R"], gk["hub_ratio"], gk["thickness"],
        hand, T_name=f"T_prop{sfx}", Q_name=f"Q_prop{sfx}",
    )


def redefine_disk(solver, geoms: List[Dict[str, Any]], log) -> bool:
    """The disks' source expressions and the inflow plane for a new diameter or curve (the loads, the zones' source
    terms and the reports stay: they refer to the same names)."""
    ne = solver.settings.setup.named_expressions
    try:
        for gk in geoms:
            sfx = gk.get("suffix", "")
            ex = _disk_expressions_for(gk, sfx, gk.get("hand", "right"))
            for c in "xyz":
                ne[f"prop_src_{c}{sfx}"] = {"definition": ex[c]}
        solver.settings.results.surfaces.plane_surface["prop-inflow"].x = float(min(gk["inflow_x"] for gk in geoms))
        log(f"[powering] the disk redefined: D {geoms[0]['D']:.4g} m, the inflow plane at x {min(gk['inflow_x'] for gk in geoms):.4g} m")
        return True
    except Exception as exc:
        log(f"[powering] the disk could not be redefined ({type(exc).__name__}: {exc})")
        return False


def _disk_plane_speed(solver, g: Dict[str, Any], geoms: List[Dict[str, Any]], half: bool, hull) -> Optional[float]:
    """The bare hull's area-mean axial velocity over the disk's annulus at the disk plane itself (the inflow plane moved
    there for the reading and back), for a disk whose diameter differs from the one the nominal wake was taken with."""
    try:
        ps = solver.settings.results.surfaces.plane_surface["prop-inflow"]
    except Exception:
        return None
    try:
        ps.x = float(g["x"])
        return inflow_speed(solver, dict(g, inflow_x=float(g["x"])), half=half, hull=hull)
    except Exception:
        return None
    finally:
        try:
            ps.x = float(min(gk["inflow_x"] for gk in geoms))
        except Exception:
            pass


def _remesh_request(when: str, ch: Dict[str, Any], geoms: List[Dict[str, Any]], D_mesh: float, m: Optional[Dict[str, Any]],
                    state_bits: Dict[str, Any], sp_dir: Path, post_dir: Path, log) -> Dict[str, Any]:
    """What a run on a new mesh needs: the chosen propeller on the same shaft centre, and (after the bare hull) its solution
    to interpolate from, its resistance and F_D.  Written to post/remesh_request.json."""
    from . import solver_pyfluent as sol

    req = {"when": when, "D_model": float(ch["D_model"]), "D_mesh": float(D_mesh), "ratio": float(ch["D_model"]) / float(D_mesh),
           "curve": {"source": "bseries", "Z": int(ch["Z"]), "AE_A0": float(ch["AE_A0"]), "P_D": float(ch["P_D"])},
           "x": float(geoms[0]["x"]), "y": abs(float(geoms[0]["y"])), "z": float(geoms[0]["z"]), "choice": ch}
    req.update(state_bits)
    if m is not None:
        try:
            Path(sp_dir).mkdir(parents=True, exist_ok=True)
            req["interpolation"] = sol.write_interpolation(m["_solver"], Path(sp_dir) / "bare_hull.ip",
                                                           list((m.get("zones") or {}).get("fluid") or []), sol.StageLog("powering"))
        except Exception as exc:
            req["interpolation"] = None
            log(f"[powering] the bare hull's solution could not be written for interpolation ({exc}): the new mesh starts from its own initialisation")
    try:
        (Path(post_dir) / "remesh_request.json").write_text(json.dumps(req, indent=1, default=float), encoding="utf-8")
    except Exception:
        pass
    log(f"[powering] the propeller chosen {when} has D {ch['D_model']:.4g} m, {req['ratio']:.2f} of the disk the mesh was built for "
        f"(below {SAME_MESH_FLOOR:g}): it needs a new mesh, made in remesh/")
    return req


# --------------------------------------------------------------------------------------
# Fluent
# --------------------------------------------------------------------------------------
def setup_disk(solver, cfg: dict, params: dict, zones: dict, log, geometry: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Named expressions of the loads and of the three momentum sources, the sources switched on in every fluid zone
    (the mixture's, the zone's otherwise: a VOF case can split the water and the air into zones, and the disk may
    reach into either), a VolumeInt report of the applied thrust per zone, and the inflow plane."""
    from . import solver_pyfluent as sol

    S = solver.settings
    s = settings(cfg)
    cfg_rl = _valid_radial_loading((((cfg or {}).get("propeller") or {}).get("open_water") or {}).get("radial_loading"))
    geoms = [geometry] if isinstance(geometry, dict) else list(geometry or [disk_geometry(params, cfg)])
    for k, gk in enumerate(geoms):
        gk.setdefault("suffix", "" if len(geoms) == 1 else f"_{k + 1}")
        gk.setdefault("hand", s["hand"])
        rl_gk = _valid_radial_loading(gk.get("radial_loading"))
        if rl_gk is not None:
            gk["radial_loading"] = rl_gk
        elif cfg_rl is not None:
            gk["radial_loading"] = cfg_rl
    g = geoms[0]
    out: Dict[str, Any] = {
        "enabled": False,
        "messages": [],
        "geometry": g,
        "geoms": geoms,
        "suffixes": [gk["suffix"] for gk in geoms],
        "radial_loading_mode": "custom_synthesized" if any(_valid_radial_loading(gk.get("radial_loading")) for gk in geoms) else "hough_ordway",
    }
    ne = S.setup.named_expressions
    for gk in geoms:                                            # each disk: its loads and its three source expressions
        sfx = gk["suffix"]
        for name, d in ((f"T_prop{sfx}", "0 [N]"), (f"Q_prop{sfx}", "0 [N m]")):
            if not sol._create_named_expression(ne, log, name, [d]):
                out["messages"].append(f"named expression {name} not created")
                return out
        ex = _disk_expressions_for(gk, sfx, gk["hand"])
        for c in "xyz":
            try:
                ne[f"prop_src_{c}{sfx}"] = {"definition": ex[c]}
                if f"prop_src_{c}{sfx}" not in list(ne.get_object_names()):
                    raise RuntimeError("Fluent did not keep it")
            except Exception as exc:
                out["messages"].append(f"source expression prop_src_{c}{sfx}: {exc}")
                log(f"the disk's {c}-momentum source expression was refused ({exc})")
                return out
    if len(geoms) > 1:                                          # every disk's sources in the one source term of each zone
        for c in "xyz":
            try:
                ne[f"prop_src_{c}"] = {"definition": " + ".join(f"prop_src_{c}{gk['suffix']}" for gk in geoms)}
                if f"prop_src_{c}" not in list(ne.get_object_names()):
                    raise RuntimeError("Fluent did not keep it")
            except Exception as exc:
                out["messages"].append(f"the sum of the disks' {c}-momentum sources: {exc}")
                log(f"the sum of the disks' {c}-momentum sources was refused ({exc})")
                return out
    fluids = list(zones.get("fluid") or [])
    done: Dict[str, str] = {}
    for zone in fluids:
        fz = S.setup.cell_zone_conditions.fluid[zone]
        targets = []
        try:
            targets.append(("mixture", fz.phase["mixture"].sources))
        except Exception as exc:
            out["messages"].append(f"no mixture phase sources on {zone}: {exc}")
        try:
            targets.append(("zone", fz.sources))
        except Exception as exc:
            out["messages"].append(f"no sources on {zone}: {exc}")
        for where, src in targets:
            names: List[str] = []
            try:
                src.enable = True
                names = [str(n) for n in src.terms.get_object_names()]
                pick = {}
                for c in "xyz":
                    cand = [n for n in names if n.lower().replace("_", "-").startswith(f"{c}-mom") or n.lower() in (f"{c} momentum", f"{c}-momentum")]
                    if not cand:
                        raise RuntimeError(f"no {c}-momentum term")
                    pick[c] = cand[0]
                for c, nm in pick.items():
                    src.terms[nm] = [{"option": "value", "value": f"prop_src_{c}"}]
                done[zone] = where
                out["terms"] = pick
                log(f"the disk's momentum sources are on the {where} of {zone}: {', '.join(pick.values())}")
                break
            except Exception as exc:
                allowed = ""
                try:
                    allowed = f"; options {list(src.terms[names[0]][0].option.allowed_values())}" if names else ""
                except Exception:
                    pass
                out["messages"].append(f"{where} of {zone}: {type(exc).__name__}: {exc}; terms offered: {names}{allowed}")
    missing = [z for z in fluids if z not in done]
    if not fluids or missing:                   # a zone without the sources would cut off the part of the disk in it
        out["messages"].append("no fluid zone found" if not fluids else f"the sources could not be set on {', '.join(missing)}")
        log("the disk's sources could not be set: " + " | ".join(out["messages"]))
        return out
    out.update(enabled=True, where=", ".join(f"{w} of {z}" for z, w in done.items()), zones=fluids)
    rd = S.solution.report_definitions
    per_disk: List[List[str]] = []              # one report per disk and zone: the one-zone form is the one checked live
    for k, gk in enumerate(geoms):
        reps: List[str] = []
        for i, zone in enumerate(fluids):
            name = f"T_applied_{i + 1}" if len(geoms) == 1 else f"T_applied_{k + 1}_{i + 1}"
            if not sol._add_expression_report(rd, log, name, f"VolumeInt(prop_src_x{gk['suffix']}, ['{zone}'])"):
                reps = []
                break
            reps.append(name)
        if not reps:
            per_disk = []
            break
        per_disk.append(reps)
    out["applied_reports"] = per_disk or None
    out["applied_report"] = (per_disk[0] if len(geoms) == 1 else [n for r in per_disk for n in r]) if per_disk else None
    try:
        ps = S.results.surfaces.plane_surface
        if "prop-inflow" not in ps.get_object_names():
            ps.create("prop-inflow")
        ps["prop-inflow"].method = "yz-plane"
        ps["prop-inflow"].x = float(min(gk["inflow_x"] for gk in geoms))        # mirrored disks share their plane
        out["inflow_plane"] = "prop-inflow"
    except Exception as exc:
        out["messages"].append(f"inflow plane: {exc}")
        log(f"the inflow plane of the disk could not be made ({exc})")
        out["enabled"] = False
    return out


def set_load(solver, T: float, Q: float, suffix: str = "") -> None:
    ne = solver.settings.setup.named_expressions
    ne[f"T_prop{suffix}"] = {"definition": f"{float(T):.9g} [N]"}
    ne[f"Q_prop{suffix}"] = {"definition": f"{float(Q):.9g} [N m]"}


def _set_load(solver, T: float, Q: float, suffix: str = "") -> None:
    """One disk's load: a single disk keeps the names (and the call) of 0.17.0."""
    if suffix:
        set_load(solver, T, Q, suffix)
    else:
        set_load(solver, T, Q)


def applied_thrust(solver, names=None) -> Optional[float]:
    """The thrust the disk's sources carry: the sum of the VolumeInt reports (one per fluid zone); None when one of
    them cannot be read."""
    total = 0.0
    for name in (names or ["T_applied_1"]):
        try:
            v = solver.settings.solution.report_definitions.compute(report_defs=[name])
            val = v[0][name] if isinstance(v, list) else v[name]
            total += float(val[0] if isinstance(val, (list, tuple)) else val)
        except Exception:
            return None
    return total


WATER_FRACTION_NAMES = ["water-vof", "vof-water", "water-volume-fraction", "volume-fraction-water", "phase-2-vof"]


def inflow_speed(solver, g: Dict[str, float], half: bool = False, hull=None, details: Optional[dict] = None) -> Optional[float]:
    """The mean axial velocity over the disk's annulus on the inflow plane, area weighted: the plane's values are
    interpolated onto the polar grid of the nominal wake, with the cells inside the hull, without a flow sample near,
    or in air left out (:func:`hullres.wake.nominal_wake`).  A plain mean over the plane's mesh points weights the
    dense cells of the hull's boundary layer, where the flow is slow.  The live probe read 0.69 V that way, 0.5 D
    upstream, where the nominal wake at the disk plane gave 0.84 V; the planes differ, so how much of that gap the
    plain mean caused is not known.  ``details`` gets the wetted share, the masks in words and the plain mean."""
    from . import wake as wk
    from .post_pyfluent import _plane_samples

    pts, vals = _plane_samples(solver, "prop-inflow", {"u": ["x-velocity", "axial-velocity"], "vof": WATER_FRACTION_NAMES})
    if pts is None:
        pts, vals = _plane_samples(solver, "prop-inflow", {"u": ["x-velocity", "axial-velocity"]})
    if pts is None or "u" not in vals:
        return None
    d = wk.PropellerDisk(x=g["inflow_x"], y=g["y"], z=g["z"], diameter=g["D"], hub_diameter=g["hub_ratio"] * g["D"])
    try:
        res = wk.nominal_wake(pts, vals["u"], d, 1.0, water_vof=vals.get("vof"), half_model=bool(half), hull=hull)
    except Exception as exc:
        if details is not None:
            details["error"] = str(exc)
        return None
    if details is not None:
        details.update(wetted_fraction=res.get("wetted_fraction"), statement=res.get("statement"),
                       plain_mean=pr.annulus_mean(pts, vals["u"], g["y"], g["z"], g["R"], g["hub_ratio"]))
    if res.get("u_mean_over_V") is None or float(res.get("wetted_fraction") or 0.0) < 0.5:
        return None                             # less than half the annulus in clear water: no speed of advance to read
    return float(res["u_mean_over_V"])


# --------------------------------------------------------------------------------------
# the two phases
# --------------------------------------------------------------------------------------
def _drag_mean(report_file: str, after: int, window: int, factor: float) -> Optional[float]:
    from .post_pyfluent import parse_report_file

    h = parse_report_file(Path(report_file))
    if not h or "rt_drag_force" not in h:
        return None
    it, rt = np.asarray(h["iteration"], dtype=float), np.asarray(h["rt_drag_force"], dtype=float)
    m = it > after
    if m.sum() < 2:
        return None
    return float(np.mean(rt[m][-int(window):])) * float(factor)


def history_figure(rows: List[Dict[str, Any]], out_png: Path) -> Optional[str]:
    if len(rows) < 2:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def col(key):
        return [r.get(key, float("nan")) for r in rows]
    it = col("iteration")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(it, [60.0 * float(n) for n in col("n")], "o-", ms=3)
    axes[0].set_ylabel("rate of revolutions [rpm]")
    axes[1].plot(it, col("T"), "o-", ms=3, label="thrust T")
    axes[1].plot(it, col("T_required"), "s--", ms=3, label="R_T(SP) - F_D")
    axes[1].set_ylabel("force [N]")
    axes[1].legend(fontsize=8)
    axes[2].plot(it, col("J"), "o-", ms=3)
    axes[2].set_ylabel("advance ratio J")
    for a in axes:
        a.set_xlabel("iteration")
        a.grid(alpha=0.3)
    fig.suptitle("The rpm loop to the self-propulsion point", fontsize=10)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return str(out_png)


def drag_period_mean(it, rt, window: int) -> Tuple[float, Optional[float], str]:
    """The resistance of a run whose drag may still oscillate: the mean over whole periods of its own oscillation (two,
    or one when the history is shorter), else over the last ``window`` iterations.  Returns (mean, period in iterations
    or None, the basis in words).  A window shorter than the period takes the drag wherever the swing happens to be:
    the first live self-propelled run compared its bare hull near the top of a 440-iteration swing with the
    self-propelled hull lower in it, and its thrust deduction came out negative."""
    from .convergence import dominant_period, swing

    it, rt = np.asarray(it, dtype=float), np.asarray(rt, dtype=float)
    if len(rt) == 0:
        return float("nan"), None, "no drag samples"

    def span(w) -> str:                              # the swing's lowest and highest drag beside its mean
        return f"; min {float(np.min(w)):.4g} N, max {float(np.max(w)):.4g} N"
    # a slow swing with only a couple of periods: between its own mean crossings (whole periods exactly)
    per_s, ups = swing(rt)
    if per_s is not None and len(ups) >= 2:
        k = min(2, len(ups) - 1)
        a, b = ups[-1 - k], ups[-1]
        return (float(np.mean(rt[a:b])), float(per_s),
                f"the mean over {k} whole period{'s' if k > 1 else ''} of {per_s:.0f} iterations (iterations {int(it[a])} to {int(it[b - 1])})"
                + span(rt[a:b]))
    per = None
    for span_its in (1000, 600):
        per, _s = dominant_period(rt[-min(len(rt), span_its):])
        if per is not None:
            break
    if per is not None and per <= len(rt):
        k = 2 if 2.0 * per <= len(rt) else 1
        W = int(round(k * per))
        return (float(np.mean(rt[-W:])), float(per),
                f"the mean over {k} whole period{'s' if k > 1 else ''} of {per:.0f} iterations" + span(rt[-W:]))
    W = int(min(len(rt), window))
    return float(np.mean(rt[-W:])), None, f"the mean of the last {W} iterations (no oscillation found)" + span(rt[-W:])


def point_over_periods(history: List[Dict[str, Any]], period: Optional[float]) -> Optional[Dict[str, Any]]:
    """The thrust the balance asks for and the speed of advance as means over the last whole periods (two, or one) of
    the updates, for a loop that did not settle while the resistance it steers by oscillates; None when the updates span
    less than one period."""
    if not history or not period:
        return None
    span = float(history[-1]["iteration"]) - float(history[0]["iteration"])
    k = int(min(2, span // float(period)))
    if k < 1:
        return None
    lo = float(history[-1]["iteration"]) - k * float(period)
    sel = [h for h in history if float(h["iteration"]) > lo]
    return {"T_required": float(np.mean([float(h["T_required"]) for h in sel])), "V_A": float(np.mean([float(h["V_A"]) for h in sel])),
            "n": float(np.mean([float(h["n"]) for h in sel])), "updates": len(sel), "periods": k,
            "basis": f"means over {k} whole period{'s' if k > 1 else ''} of {float(period):.0f} iterations ({len(sel)} updates)"}


def _drag_mean_of(report_file: str, after: int, window: int, factor: float) -> Optional[float]:
    """The window mean of the resistance, with the rows a running continuation has written so far (its part file)."""
    from .post_pyfluent import report_history

    h = report_history(Path(report_file))
    if not h or "rt_drag_force" not in h:
        return None
    it, rt = np.asarray(h["iteration"], dtype=float), np.asarray(h["rt_drag_force"], dtype=float)
    m = it > after
    if m.sum() < 2 and len(it) >= 2 and float(it[-1]) <= float(after):
        m = np.ones_like(it, dtype=bool)
    if m.sum() < 2:
        return None
    return float(np.mean(rt[m][-int(window):])) * float(factor)


def disk_off(solver) -> bool:
    """No load on a disk an earlier point of the same session set up (a speed sweep): its sources stay, at zero."""
    try:
        names = [str(n) for n in solver.settings.setup.named_expressions.get_object_names()]
        loads = [n for n in names if n == "T_prop" or n.startswith("T_prop_")]
        for n in loads:                                         # every disk of the session
            _set_load(solver, 0.0, 0.0, n[len("T_prop"):])
        return bool(loads)
    except Exception:
        pass
    return False


def run(cfg: dict, params: dict, manifest: Dict[str, Any], solver_dir: Path, post_dir: Path, iterations: Optional[int] = None,
        should_stop=None, log=print, seed: Optional[Dict[str, Any]] = None, interpolated_start: bool = False, go_on=None,
        bare_iterations: Optional[int] = None, _bare_continued: bool = False) -> Dict[str, Any]:
    """Phase 1 (bare hull, its post-processing) and phase 2 (the disk, the rpm loop).  Returns
    {"manifest", "results" (the bare hull's), "powering" (or None with "why")}.

    ``seed`` and ``interpolated_start`` are those of :func:`solver_pyfluent.run_case` for phase 1: a speed of a sweep
    started from the one before, a mesh of a sequence started from the mesh before.  ``go_on(results)``, when given,
    is asked after phase 1 whether phase 2 should follow: a last mesh of a sequence that will be solved again at
    another sinkage and trim leaves it for that solve (the result then has ``deferred``).  ``bare_iterations`` caps
    phase 1 instead of powering.bare_iterations (a sweep's speed: :func:`sweep_phase_iterations`)."""
    from . import post_pyfluent as post
    from . import solver_pyfluent as sol

    s = settings(cfg)
    half = ((params.get("symmetry") or {}).get("domain") or (params.get("domain") or {}).get("symmetry") or "full") != "full"
    from . import arrangement as arr_mod
    from .arrangement import n_propellers as _n_prop

    arr_chk = arr_mod.from_params(params)
    if half and ((arr_chk is not None and not arr_chk.allows_half()) or (arr_chk is None and arr_mod.kind(cfg.get("propeller")) == "single")):
        raise ValueError(
            "A single-screw working propeller disk induces asymmetric swirl and cannot run in a half domain; "
            "set domain.symmetry: full (or auto)"
        )
    solver_dir, post_dir = Path(solver_dir).resolve(), Path(post_dir).resolve()     # Fluent and Python see the same files
    solver_dir.mkdir(parents=True, exist_ok=True)
    post_dir.mkdir(parents=True, exist_ok=True)
    try:                                                      # a self-propelled point of an earlier run is not this one's
        (post_dir / "powering.json").unlink()
    except FileNotFoundError:
        pass
    work_dir = solver_dir.parent
    synth_json = work_dir / "blade_design" / "propeller_design_result.json"
    from .arrangement import propeller_update

    mode = propeller_update(cfg)
    ow_cfg_init = ((cfg.get("propeller") or {}).get("open_water") or {})
    is_synth = (mode == "synthesized_blade") or (
        str(ow_cfg_init.get("source") or "").strip().lower() in ("synthesized_blade", "synthesized", "designed_blade")
    )
    if is_synth and synth_json.is_file() and not ow_cfg_init.get("measured"):
        tbl_init = ow_cfg_init.get("table")
        if not (isinstance(tbl_init, (list, tuple)) and len(tbl_init) >= 3):
            sc_param = float(((params.get("scale") or {}).get("ratio")) or 0.0)
            pr.inject_synthesized_blade_into_cfg(
                cfg,
                synth_json,
                out_dir=post_dir,
                scale_ratio=sc_param if sc_param > 1.0 else None,
                enable_self_propulsion=False,
            )
    ow = pr.curve_from_cfg(cfg, base=work_dir)
    hull = load_hull(work_dir)
    n_p = _n_prop(params)
    geoms = [place_inflow(gk, hull) for gk in disk_geometries(params, cfg, half)]
    g = geoms[0]
    geoms = _one_plane(geoms)                                   # one inflow plane for the pair: at the furthest offset either asks
    g = geoms[0]
    D_mesh = float(g["D"])                                      # the disk the mesh was built for
    disk_prop: Optional[Dict[str, Any]] = None                  # the propeller the program chose for the disk
    steps: List[Dict[str, Any]] = []
    pw_cfg = cfg.get("powering") or {}
    bare_from = _normalize_bare_from(pw_cfg.get("bare_from"), cfg)
    pending = None                                              # a propeller too small for this mesh: a new mesh after phase 1
    if mode == "before_run" and not bare_from:
        ch = _design_step("before the run (Holtrop and Mennen's estimate)", None, params, cfg, post_dir, "before_run", log)
        if ch:
            steps.append(ch)
            took = _take(ch, geoms, D_mesh, hull, s, cfg)
            if took is None:
                pending = ("before the run", ch)
                log("[powering] the bare hull runs on this mesh; the disk then needs a new mesh, started from it")
            else:
                ow, geoms, disk_prop = took
                g = geoms[0]
    if n_p > 1:
        log(f"[powering] {n_p} propellers on the ship, {len(geoms)} disk{'s' if len(geoms) > 1 else ''} in the "
            f"{'half' if half else 'full'} domain: " + ", ".join(f"{gk['name']} at y {gk['y']:+.4g} m, {gk['hand']}-handed" for gk in geoms))
    if g["inflow_moved"]:
        log(f"[powering] the hull covers part of the annulus {-(disk_geometry(params, cfg)['inflow_offset']) / g['D']:.2f} D upstream: "
            f"the inflow plane is at {g['inflow_offset_over_D']:.2f} D ({100 * g['inflow_blocked']:.1f} % of it inside the hull, left out)")
    # ---- phase 1: the bare hull, until its drag has settled
    if disk_off(manifest["_solver"]):
        log("[powering] the disk of the point before is left without load for the bare hull")
    if mrf_blade_model(cfg) and (manifest.get("zones") or {}).get("mrf_fluid") and (manifest.get("zones") or {}).get("rotor"):
        try:
            from .blade import cfd_behind as _mrf_bh

            j_zt = max(float(ow.j_zero_thrust()), 0.35)
            n_feather = max(float(params["speed"]["V"]) * 0.82 / (j_zt * max(D_mesh, 1.0e-3)), 0.5)
            _mrf_bh.setup_behind_hull_mrf_solver(manifest["_solver"], cfg, params, manifest["zones"], n_rps_init=n_feather)
            log(f"[powering] 3D MRF rotor feathered near zero-thrust J_0={j_zt:.3f} ({60.0 * n_feather:.1f} rpm) during bare-hull settle")
        except Exception as exc_fth:
            log(f"[powering] MRF feathering note: {exc_fth}")
    c1 = copy.deepcopy(cfg)
    conv = c1.setdefault("solver", {}).setdefault("convergence", {})
    if str(conv.get("stop_on") or "none") == "none":
        conv["stop_on"] = "engineering"
    factor = float((params.get("symmetry") or {}).get("force_factor", 1.0))
    rho, V = float(params["fluids"]["water"]["rho"]), float(params["speed"]["V"])
    if _bare_continued and bare_from:
        m = manifest
        if (post_dir / "resistance_results.json").is_file():
            res = json.loads((post_dir / "resistance_results.json").read_text(encoding="utf-8"))
        else:
            res = json.loads(Path(bare_from["results_file"]).read_text(encoding="utf-8"))
        phase1_end = int(m.get("iterations_total") or m.get("iterations_run") or 0)
        R_T0, F_D, drag_period = float(bare_from["R_T0"]), float(bare_from["F_D"]), bare_from.get("drag_period")
        r0_basis = str(bare_from.get("R_T0_basis") or "") + " (continued from settled bare hull)"
        fs = res.get("full_ship") or {}
    elif bare_from:                                             # the bare hull of another run (a new mesh for a smaller disk or 3D MRF)
        m, res, R_T0, F_D, drag_period, r0_basis, phase1_end = _bare_from(bare_from, c1, manifest, solver_dir, should_stop, log, params=params, post_dir=post_dir)
        if m.get("stopped") in ("save", "discard"):
            return {"manifest": m, "results": None, "powering": None, "why": "stopped by the user while the interpolated bare hull settled"}
        fs = res.get("full_ship") or {}
    elif _bare_continued:
        m = manifest
        if m.get("_skip_bare_post") and (post_dir / "resistance_results.json").is_file():
            res = json.loads((post_dir / "resistance_results.json").read_text(encoding="utf-8"))
        else:
            progress.report(task="post-processing the bare hull")
            res = post.post_process(cfg, params, None, post_dir, solver=m["_solver"], report_file=m["report_file"],
                                    study_point=False)
        phase1_end = int(m.get("iterations_total") or m.get("iterations_run") or 0)
        R_T0, drag_period, r0_basis = None, None, ""
    else:
        n1 = int(bare_iterations or s["bare_iterations"])
        log(f"[powering] phase 1: the bare hull, until its drag has settled (at most {n1} iterations)")
        progress.report(task="bare hull (powering phase 1)")
        m = sol.run_case(c1, manifest, solver_dir, n1, should_stop=should_stop, seed=seed, interpolated_start=interpolated_start)
        if m.get("stopped") in ("save", "discard"):
            return {"manifest": m, "results": None, "powering": None, "why": "stopped by the user in phase 1"}
        progress.report(task="post-processing the bare hull")
        res = post.post_process(cfg, params, None, post_dir, solver=m["_solver"], report_file=m["report_file"],
                                study_point=bool((seed or {}).get("warm")))
        phase1_end = int(m.get("iterations_total") or m.get("iterations_run") or 0)
        R_T0, drag_period, r0_basis = None, None, ""
    try:
        if bare_from:
            raise StopIteration                                 # R_T0 and F_D are the other run's

        from .post_pyfluent import parse_report_file

        h1 = parse_report_file(Path(m["report_file"]))
        if h1 and "rt_drag_force" in h1 and len(h1["rt_drag_force"]) >= 2:
            R_T0, drag_period, r0_basis = drag_period_mean(h1["iteration"], h1["rt_drag_force"], int(s["window"]))
            R_T0 *= factor
    except StopIteration:
        pass
    except Exception:
        R_T0 = None
    if not bare_from:
        if not R_T0:
            R_T0 = _drag_mean(m["report_file"], 0, s["window"], factor) or float((res.get("full_ship") or {}).get("R_total") or 0.0)
            r0_basis = f"the mean of the last {s['window']} iterations"
        fs = res.get("full_ship") or {}
        q, S_wet = 0.5 * rho * V * V, float(fs.get("wetted_area") or params["reference_values"]["area"] * factor)
        F_D = pr.friction_correction(res.get("ittc78"), float(fs.get("C_T") or 0.0), q, S_wet)
    log(f"[powering] bare hull: R_T0 {R_T0:.5g} N ({r0_basis}); F_D {F_D:.4g} N")
    if go_on is not None and not go_on(res):
        log("[powering] the self-propelled phase is left for the next solve of this mesh")
        return {"manifest": m, "results": res, "powering": None, "why": "left for the next solve of the last mesh", "deferred": True}
    if is_synth and not bare_from:
        ow_cfg_post = ((cfg.get("propeller") or {}).get("open_water") or {})
        tbl_post = ow_cfg_post.get("table")
        has_table = isinstance(tbl_post, (list, tuple)) and len(tbl_post) >= 3
        if not synth_json.is_file() and not has_table:
            from . import blade as blade_mod

            ittc_b = (res or {}).get("ittc78") or {}
            sc_b = float(ittc_b.get("scale") or ((params.get("scale") or {}).get("ratio")) or 1.0)
            if sc_b > 1.0 + 1e-9 and (ittc_b.get("R_TS") or ittc_b.get("C_TS")):
                v_des = float(ittc_b.get("speed_ship") or (V * math.sqrt(sc_b)))
                rho_des = float(ittc_b.get("rho_ship") or 1025.9)
                mu_des = float(ittc_b.get("mu_ship") or 1.22e-3)
                s_ship = float(ittc_b.get("wetted_area_ship") or (S_wet * sc_b * sc_b))
                r_des_tot = float(ittc_b.get("R_TS") or (0.5 * rho_des * (v_des ** 2) * s_ship * float(ittc_b["C_TS"])))
                d_max_des = D_mesh * sc_b
                h_imm_des = max(abs(float(g["z"])) * sc_b, 0.20)
            else:
                sc_b = 1.0
                v_des = float(V)
                rho_des = float(rho)
                mu_des = float(((params.get("fluids") or {}).get("water") or {}).get("mu") or 1.0e-3)
                r_des_tot = max(float(R_T0 - F_D), 1.0e-3)
                d_max_des = float(D_mesh)
                h_imm_des = max(abs(float(g["z"])), 0.15)
            t_est_b = 0.16 if n_p == 1 else 0.12
            w_nom_b = float(((res or {}).get("nominal_wake") or {}).get("w_nominal") or (0.25 if n_p == 1 else 0.14))
            if sc_b > 1.0 + 1e-9 and n_p == 1 and all(ittc_b.get(k) is not None for k in ("one_plus_k", "C_FS", "C_FM")):
                w_nom_b = pr.full_scale_wake(
                    w_nom_b,
                    t_est_b,
                    float(ittc_b["one_plus_k"]),
                    float(ittc_b["C_FS"]),
                    float(ittc_b["C_FM"]),
                    float(ittc_b.get("delta_C_F") or 0.0),
                )
            t_shaft_b = max(r_des_tot / max((1.0 - t_est_b) * n_p, 0.2), 1.0e-3)
            s_rpm_cfg = ((cfg.get("propeller_design") or {}).get("shaft_rpm"))
            spec_auto: Dict[str, Any] = {
                "optimize_parametric": False,
                "n_propellers": int(n_p),
                "D_max_m": float(d_max_des),
                "hub_ratio": float(g["hub_ratio"]),
                "hand": str(g.get("hand") or s["hand"]),
                "twin_hand": str((cfg.get("propeller") or {}).get("twin_hand") or "outward"),
                "disk_center_cfd_m": [float(g["x"]) * sc_b, float(g["y"]) * sc_b, float(g["z"]) * sc_b],
                "conditions": [
                    {
                        "name": "cfd_bare_hull",
                        "ship_speed_ms": float(v_des),
                        "thrust_req_N": float(t_shaft_b),
                        "shaft_rpm": float(s_rpm_cfg) if s_rpm_cfg else None,
                        "wake_fraction_eff": float(np.clip(w_nom_b, 0.02, 0.55)),
                        "thrust_deduction": float(t_est_b),
                        "shaft_immersion_m": float(h_imm_des),
                        "rho": float(rho_des),
                        "mu": float(mu_des),
                    }
                ],
            }
            need_blade_cad = bool(
                mrf_blade_model(cfg)
                or pw_cfg.get("auto_openwater_mrf")
                or ow_cfg_post.get("auto_mrf_after_synthesis")
            )
            blade_res = blade_mod.design_propeller(
                spec_auto,
                work_dir=work_dir,
                out_dir=work_dir / "blade_design",
                export_cad=need_blade_cad,
                write_dossier=True,
            )
            if bool(pw_cfg.get("auto_openwater_mrf")) or bool(ow_cfg_post.get("auto_mrf_after_synthesis")):
                try:
                    from .blade import dossier as _dos_mod
                    from .blade.cfd_openwater import OpenWaterCFDConfig, run_openwater_rans_signoff

                    ow_mrf_cfg = OpenWaterCFDConfig(
                        mode=str(ow_cfg_post.get("mrf_mode") or "full_mrf"),
                        multi_j_curve=bool(ow_cfg_post.get("mrf_multi_j", True)),
                        iterations_per_J=int(ow_cfg_post.get("mrf_iterations_per_J") or 180),
                        processor_count=min(int((cfg.get("solver") or {}).get("processor_count", 8) or 8), 8),
                        gpu=bool((cfg.get("solver") or {}).get("gpu", False)),
                    )
                    log(f"[powering] running post-synthesis 3D Open-Water MRF ({ow_mrf_cfg.mode}) on synthesized rotor...")
                    rep_ow = run_openwater_rans_signoff(
                        blade_res.geometry_running,
                        blade_res.spec.primary_condition,
                        work_dir / "blade_design",
                        rotor_step_path=(blade_res.cad_files or {}).get("running_step"),
                        geom_unloaded=blade_res.geometry_unloaded,
                        bem_steady=blade_res.bem3d_steady,
                        cfg=ow_mrf_cfg,
                        progress_cb=lambda msg: log(f"[openwater-mrf] {msg}"),
                    )
                    blade_res.cfd_openwater = rep_ow
                    _dos_mod.generate_dossier(blade_res, work_dir / "blade_design")
                    if synth_json.is_file():
                        raw_sj = json.loads(synth_json.read_text(encoding="utf-8"))
                        raw_sj["cfd_openwater"] = rep_ow
                        synth_json.write_text(json.dumps(raw_sj, indent=2, default=float), encoding="utf-8")
                except Exception as exc_ow:
                    log(f"[powering] post-synthesis Open-Water MRF skipped ({exc_ow}); keeping 3D BEM curve")
            pr.inject_synthesized_blade_into_cfg(
                cfg,
                blade_res,
                out_dir=post_dir,
                scale_ratio=sc_b if sc_b > 1.0 else None,
                enable_self_propulsion=False,
            )
        elif synth_json.is_file() and not has_table:
            sc_param = float((((res or {}).get("ittc78") or {}).get("scale")) or ((params.get("scale") or {}).get("ratio")) or 0.0)
            pr.inject_synthesized_blade_into_cfg(
                cfg,
                synth_json,
                out_dir=post_dir,
                scale_ratio=sc_param if sc_param > 1.0 else None,
                enable_self_propulsion=False,
            )
        ow = pr.curve_from_cfg(cfg, base=work_dir)
        pc_now = cfg.get("propeller") or {}
        ow_now = pc_now.get("open_water") or {}
        ssum = ow_now.get("synthesized_summary") or {}
        d_mod_synth = float(pc_now.get("synthesized_D_model_m") or ssum.get("D_model_m") or D_mesh)
        floor_s = float(pw_cfg.get("same_mesh_floor") or SAME_MESH_FLOOR)
        ratio_s = d_mod_synth / D_mesh
        ch_synth = {
            "Z": int(ow_now.get("Z") or ssum.get("Z") or 5),
            "AE_A0": float(ow_now.get("AE_A0") or ssum.get("AE_A0") or 0.65),
            "P_D": float(ow_now.get("P_D") or ssum.get("P_D_07R") or 1.0),
            "D_model": float(d_mod_synth),
            "D": float(ssum.get("D_ship_m") or d_mod_synth),
            "rpm": float(ssum.get("RPM_ship") or 0.0),
            "eta_D": float(ssum.get("eta_0", 0.65)),
            "when": ow.source,
            "source": "synthesized_blade",
            "measured": ow.measured,
            "curve_source": ow.source,
            "table": ow_now.get("table"),
        }
        if ratio_s < floor_s - 1e-9:
            w_nom = (res.get("nominal_wake") or {}).get("w_nominal")
            req = _remesh_request(
                "after the bare hull (synthesized 3D blade)", ch_synth, geoms, D_mesh, m,
                {"R_T0": R_T0, "F_D": F_D, "R_T0_basis": r0_basis, "drag_period": drag_period, "w_nominal": w_nom,
                 "results_file": str(Path(post_dir) / "resistance_results.json"), "mode": mode},
                solver_dir / "selfprop", post_dir, log,
            )
            return {"manifest": m, "results": res, "powering": None, "needs_remesh": req,
                    "why": "the synthesized 3D propeller has a diameter below the same-mesh floor and needs a new mesh"}
        if abs(ratio_s - 1.0) > 1e-9:
            geoms = resize_disks(geoms, d_mod_synth, hull, s)
        rl_synth = _valid_radial_loading(ow_now.get("radial_loading"))
        hr_synth = float(pc_now.get("hub_ratio") or g["hub_ratio"])
        for gk in geoms:
            gk["hub_ratio"] = hr_synth
            if rl_synth is not None:
                gk["radial_loading"] = rl_synth
        g = geoms[0]
        disk_prop = {**ch_synth, "D_mesh": float(D_mesh), "ratio_to_mesh": ratio_s, "same_mesh": True}
        steps.append(ch_synth)
        log("[powering] synthesized 3D wake-adapted blade injected into self-propulsion disk")
    elif (mode in ("after_bare_hull", "second_pass") or pending) and not bare_from:
        if pending:
            ch = pending[1]
        else:
            ch = _design_step("after the bare hull (its CFD resistance)", res, params, cfg, post_dir, "after_bare_hull", log)
            if ch:
                steps.append(ch)
        if ch:
            took = None if pending else _take(ch, geoms, D_mesh, hull, s, cfg)
            if took is None:
                w_nom = (res.get("nominal_wake") or {}).get("w_nominal")
                req = _remesh_request(pending[0] if pending else "after the bare hull", ch, geoms, D_mesh, m,
                                      {"R_T0": R_T0, "F_D": F_D, "R_T0_basis": r0_basis, "drag_period": drag_period, "w_nominal": w_nom,
                                       "results_file": str(Path(post_dir) / "resistance_results.json"), "mode": mode},
                                      solver_dir / "selfprop", post_dir, log)
                return {"manifest": m, "results": res, "powering": None, "needs_remesh": req,
                        "why": "the propeller chosen after the bare hull needs a new mesh"}
            ow, geoms, disk_prop = took
            g = geoms[0]
    # ---- phase 2: either 3D Rotating Blade MRF ('mrf_blade') or Actuator Disk ('disk')
    if mrf_blade_model(cfg):
        z_cur = m.get("zones") or {}
        has_mrf_zones = bool(z_cur.get("mrf_fluid") and z_cur.get("rotor"))
        if not has_mrf_zones:
            w_nom = (res.get("nominal_wake") or {}).get("w_nominal")
            ch_mrf = disk_prop or {
                "Z": int(((cfg.get("propeller") or {}).get("open_water") or {}).get("Z") or 5),
                "AE_A0": float(((cfg.get("propeller") or {}).get("open_water") or {}).get("AE_A0") or 0.65),
                "P_D": float(((cfg.get("propeller") or {}).get("open_water") or {}).get("P_D") or 1.0),
                "D_model": float(g["D"]),
                "D": float(g["D"]),
                "when": "after the bare hull (3D MRF rotor)",
                "source": str((((cfg.get("propeller") or {}).get("open_water") or {}).get("source")) or "synthesized_blade"),
            }
            req = _remesh_request(
                "after the bare hull (3D Blade-Behind-Hull MRF)", ch_mrf, geoms, D_mesh, m,
                {"R_T0": R_T0, "F_D": F_D, "R_T0_basis": r0_basis, "drag_period": drag_period, "w_nominal": w_nom,
                 "results_file": str(Path(post_dir) / "resistance_results.json"), "mode": mode, "mrf_subpass": True,
                 "open_water_cfg": copy.deepcopy((cfg.get("propeller") or {}).get("open_water") or {})},
                solver_dir / "selfprop", post_dir, log,
            )
            return {
                "manifest": m,
                "results": res,
                "powering": None,
                "needs_remesh": req,
                "why": "building 3D Blade-Behind-Hull MRF domain & mesh in mrf_selfprop/ from bare-hull wake",
            }
        return _run_phase2_mrf_blade(
            cfg, params, m, geoms, g, ow, disk_prop, steps, D_mesh, res,
            R_T0, F_D, r0_basis, drag_period, phase1_end, bare_from,
            solver_dir, post_dir, half, hull, iterations, s, mode, n_p, rho, V, should_stop, log,
        )
    info = setup_disk(m["_solver"], cfg, params, m.get("zones") or {}, log, geometry=geoms if len(geoms) > 1 else g)
    if not info["enabled"]:
        return {"manifest": m, "results": res, "powering": None, "why": "the disk could not be set up in Fluent: " + " | ".join(info["messages"])}
    if not info.get("applied_report"):
        return {"manifest": m, "results": res, "powering": None,
                "why": "the thrust the disk applies cannot be measured (the VolumeInt report was refused), so nothing would show that it acts"}
    bare = dict(m)                                          # the run's solve is the bare hull's: its case, report file and manifest
    # phase 2 writes into a folder of its own: solver/ keeps the bare hull's report file, manifest and case
    sp_dir = solver_dir / "selfprop"
    sp_dir.mkdir(parents=True, exist_ok=True)
    for old in ("coefficients.out", "powering_state.json", "wall_time.csv"):    # an earlier phase 2 of this folder is not this one
        try:
            (sp_dir / old).unlink()
        except FileNotFoundError:
            pass
    try:
        m["_solver"].settings.solution.monitor.report_files["coefficients-rfile"].file_name = str(sp_dir / "coefficients.out")
        m = dict(m, report_file=str(sp_dir / "coefficients.out"))
    except Exception as exc:
        return {"manifest": m, "bare_manifest": bare, "results": res, "powering": None,
                "why": f"the report file of the self-propelled phase could not be set ({exc})"}
    try:                                                    # its autosaves too: solver/ must offer only the bare hull's states
        S = m["_solver"].settings
        auto = S.solution.calculation_activity.auto_save if hasattr(S.solution.calculation_activity, "auto_save") else S.file.auto_save
        auto.root_name = str(sp_dir / f"{cfg.get('project_name', 'hull')}_autosave")
        S.file.write_case(file_name=str(sp_dir / f"{cfg.get('project_name', 'hull')}_selfprop_setup.cas.h5"))
    except Exception as exc:
        log(f"[powering] the autosave root of phase 2 not moved ({exc})")
    w0 = float((res.get("nominal_wake") or {}).get("w_nominal") or 0.2)
    if bare_from and bare_from.get("w_nominal") is not None:
        w0 = float(bare_from["w_nominal"])
    resized = abs(float(g["D"]) - D_mesh) > 1e-9 * D_mesh
    V_disk_bare = _disk_plane_speed(m["_solver"], g, geoms, half, hull) if resized else None
    if V_disk_bare is not None:                                 # the nominal wake was taken over the mesh's disk: read the resized one's
        w_new = 0.0 if abs(V) <= 1e-9 else (1.0 - V_disk_bare / V)
        log(f"[powering] bare hull at the disk plane over the resized disk: {V_disk_bare:.4g} m/s (wake {w_new:.3f}; "
            f"over the mesh's disk {w0:.3f})")
        w0 = w_new
    V_A0 = V * (1.0 - w0)
    n0 = float(s["rpm_start"]) / 60.0 if s.get("rpm_start") else pr.n_for_thrust((R_T0 - F_D) / (1.0 - 0.15) / n_p, V_A0, g["D"], rho, ow)
    sp = pr.SelfPropulsion(D=g["D"], rho=rho, ow=ow, F_D=F_D, relax=float(s["relax"]), max_step=float(s["max_step"]), tolerance=float(s["tolerance"]),
                           n_propellers=n_p)
    sp.start(n0, V_A0)
    # the inflow plane lies upstream of the disk: the bare hull's own difference between the two planes (both area means
    # of the nominal wake, the same masks) takes the speed of advance to the disk plane
    plane_shift = 0.0
    if s.get("inflow_to_disk", True) and (res.get("nominal_wake") or {}).get("w_nominal") is not None:
        det0: Dict[str, Any] = {}
        V_plane_bare = inflow_speed(m["_solver"], g, half=half, hull=hull, details=det0)
        if V_plane_bare is not None:
            plane_shift = float(V_plane_bare) - V * (1.0 - w0)
            log(f"[powering] bare hull: the inflow plane reads {V_plane_bare:.4g} m/s, the disk plane {V * (1 - w0):.4g} m/s: "
                f"{plane_shift:+.4g} m/s taken off the speed of advance")
        else:
            log("[powering] the bare hull's inflow plane gave no reading: the speed of advance is the plane's, not taken to the disk")
    state = {"phase": 2, "R_T0": R_T0, "R_T0_basis": r0_basis, "drag_period": drag_period, "F_D": F_D, "phase1_end": phase1_end,
             "renorm": 1.0, "renorms": [1.0] * len(geoms), "n_propellers": n_p, "history": [], "unread": 0, "no_load": 0, "why": None,
             "w_start": w0, "plane_shift": plane_shift, "renorm_clipped": 0, "propeller_update": mode, "disk_propeller": disk_prop,
             "propeller_steps": steps, "D_mesh": D_mesh, "pass_number": 1}
    for gk in geoms:
        _set_load(m["_solver"], sp.T, sp.Q, gk["suffix"])
    log(f"[powering] phase 2: the disk on, starting at {60 * sp.n:.4g} rpm (thrust {sp.T:.4g} N for a wake of {w0:.3f})")
    n2 = int(iterations or s["self_propelled_iterations"] or (cfg.get("solver") or {}).get("iterations", 1500))
    out = _phase2(cfg, params, m, g, ow, info, sp, state, sp_dir, post_dir, half, hull, n2, phase1_end, should_stop, log,
                  drag_file=m["report_file"])
    if mode == "second_pass" and out.get("powering"):
        out = _more_passes(cfg, params, out, res, geoms, info, ow, state, D_mesh, hull, half, sp_dir, post_dir, n2, rho, should_stop, log)
    out.update(bare_manifest=bare, results=res)
    return out


def _normalize_bare_from(bf: Any, c1: dict) -> Optional[Dict[str, Any]]:
    """Normalize ``powering.bare_from`` (either a dict descriptor or a path to an existing run folder) into a dict."""
    if not bf:
        return None
    if isinstance(bf, dict):
        return dict(bf)
    if isinstance(bf, (str, Path)):
        bf_dir = Path(bf).resolve()
        rf_p = bf_dir / "post" / "resistance_results.json" if (bf_dir / "post" / "resistance_results.json").is_file() else bf_dir
        res_src = json.loads(rf_p.read_text(encoding="utf-8"))
        fs_src = res_src.get("full_ship") or {}
        sp_src = res_src.get("self_propulsion") or res_src.get("powering") or {}
        rt0_val = float(fs_src.get("R_total") or res_src.get("R_T_N") or res_src.get("R_T") or 0.0)
        fd_val = float(sp_src.get("F_D") or 0.0)
        wn_val = (res_src.get("nominal_wake") or {}).get("w_nominal")
        ip_cands = sorted((bf_dir / "solver").glob("*.ip")) if (bf_dir / "solver").is_dir() else []
        return {
            "from": str(bf_dir),
            "results_file": str(rf_p),
            "R_T0": rt0_val,
            "F_D": fd_val,
            "w_nominal": wn_val,
            "settle_iterations": int(((c1.get("powering") or {}).get("settle_iterations")) or 120),
            "interpolation": str(ip_cands[-1]) if ip_cands else None,
            "R_T0_basis": f"converged bare-hull reference ({bf_dir.name})",
        }
    return None


def _bare_from(bf: Any, c1: dict, manifest: Dict[str, Any], solver_dir: Path, should_stop, log, params: Optional[dict] = None, post_dir: Optional[Path] = None):
    """A start from another run's bare hull (a new mesh for a smaller disk or 3D MRF): its solution interpolated onto this mesh and
    settled without the disk, its results, R_T0 and F_D taken as they were.  Accepts either a dict descriptor or a path to an
    existing run directory containing ``post/resistance_results.json``."""
    from . import post_pyfluent as post
    from . import solver_pyfluent as sol

    bf = _normalize_bare_from(bf, c1) or {}

    started = False
    if bf.get("interpolation") and Path(str(bf["interpolation"])).is_file():
        try:
            started = sol.read_interpolation(manifest["_solver"], bf["interpolation"], list((manifest.get("zones") or {}).get("fluid") or []),
                                             sol.StageLog("powering"))
        except Exception as exc:
            log(f"[powering] the first mesh's solution could not be read ({type(exc).__name__}: {exc})")
            started = False
    n_settle = int(bf.get("settle_iterations") or 200)
    log(f"[powering] the bare hull of {bf.get('from') or 'the first mesh'}: {'interpolated' if started else 'NOT interpolated (own initialisation)'}"
        f", {n_settle} iterations to settle without the disk")
    m = sol.run_case(c1, manifest, solver_dir, n_settle, should_stop=should_stop, interpolated_start=bool(started))
    res = json.loads(Path(bf["results_file"]).read_text(encoding="utf-8"))
    if post_dir is not None and params is not None and not (Path(post_dir) / "surfaces_3d.npz").is_file():
        try:
            progress.report(task="post-processing 3D MRF mesh bare-settle surfaces & flow field")
            res_live = post.post_process(c1, params, None, Path(post_dir), solver=m["_solver"], report_file=m["report_file"], study_point=False)
            if isinstance(res_live, dict):
                res_merged = dict(res_live)
                if res.get("nominal_wake") and not res_merged.get("nominal_wake"):
                    res_merged["nominal_wake"] = res["nominal_wake"]
                if res.get("full_ship"):
                    res_merged["bare_reference_full_ship"] = res["full_ship"]
                (Path(post_dir) / "resistance_results.json").write_text(json.dumps(res_merged, indent=2, default=float), encoding="utf-8")
                res = res_merged
        except Exception as exc_pp:
            log(f"[powering] post-process note after bare_from settle: {exc_pp}")
    end = int(m.get("iterations_total") or m.get("iterations_run") or 0)
    return (m, res, float(bf["R_T0"]), float(bf["F_D"]), bf.get("drag_period"),
            str(bf.get("R_T0_basis") or "") + " (the first mesh's bare hull)", end)


def _more_passes(cfg: dict, params: dict, out: Dict[str, Any], res: Dict[str, Any], geoms: List[Dict[str, Any]], info: Dict[str, Any], ow,
                 state: Dict[str, Any], D_mesh: float, hull, half: bool, sp_dir: Path, post_dir: Path, n2: int, rho: float, should_stop,
                 log) -> Dict[str, Any]:
    """The second pass (and more, up to powering.max_passes): the propeller recommended from the CFD resistance and the CFD's
    own w and t, on the same mesh and from the flow of the pass before; ends when the recommendation stays within
    powering.pass_tolerance (pitch ratio, diameter, power) or at the limit.  Each pass's point is kept
    (post/powering_pass<k>.json); the last is the run's."""
    s = settings(cfg)
    pw_cfg = cfg.get("powering") or {}
    max_passes = max(1, min(3, int(pw_cfg.get("max_passes") or 2)))
    tol = float(pw_cfg.get("pass_tolerance") or 0.01)
    prev = state.get("disk_propeller")
    rows = [_pass_row(1, prev, out["powering"])]
    k = 1
    ended = f"the limit of {max_passes} passes"
    while k < max_passes and out.get("powering"):
        p_prev = out["powering"]
        try:
            (Path(post_dir) / f"powering_pass{k}.json").write_text(json.dumps(p_prev, indent=1, default=float), encoding="utf-8")
        except Exception:
            pass
        res_k = dict(res)
        res_k["powering"] = p_prev
        ch = _design_step(f"after pass {k} (the CFD resistance and the CFD's own w and t)", res_k, params, cfg, post_dir, f"pass{k}", log)
        if not ch:
            ended = f"no propeller could be designed after pass {k}"
            break
        state["propeller_steps"] = list(state.get("propeller_steps") or []) + [ch]
        if _close(prev, ch, tol):
            ended = f"the recommendation after pass {k} is within {100 * tol:.1f} % of the propeller it ran with"
            rows[-1]["converged"] = True
            break
        took = _take(ch, geoms, D_mesh, hull, s, cfg)
        if took is None:
            ended = (f"the propeller recommended after pass {k} has D {ch['D_model']:.4g} m, below {SAME_MESH_FLOOR:g} of the mesh's disk: "
                     "a further pass needs a new mesh (Use recommended on the Results page, then a new run)")
            break
        ow, geoms, prop = took
        m = out["manifest"]
        if not redefine_disk(m["_solver"], geoms, log):
            ended = "the disk could not be redefined in Fluent"
            break
        info["geoms"], info["geometry"] = geoms, geoms[0]
        g = geoms[0]
        last = (p_prev.get("history") or [{}])[-1]
        T_req, V_A = float(last.get("T_required") or p_prev["T"]), float(last.get("V_A") or p_prev["V_A"])
        sp = pr.SelfPropulsion(D=g["D"], rho=rho, ow=ow, F_D=float(state["F_D"]), relax=float(s["relax"]), max_step=float(s["max_step"]),
                               tolerance=float(s["tolerance"]), n_propellers=int(state.get("n_propellers") or 1))
        sp.start(pr.n_for_thrust(T_req, V_A, g["D"], rho, ow), V_A)
        before_k = int(m.get("iterations_total") or (last.get("iteration") or 0))
        state.update(history=[], unread=0, no_load=0, why=None, phase1_end=before_k, renorm=1.0, renorms=[1.0] * len(geoms),
                     disk_propeller=prop, pass_number=k + 1)
        for gk in geoms:
            _set_load(m["_solver"], sp.T, sp.Q, gk.get("suffix", ""))
        log(f"[powering] pass {k + 1}: B{prop['Z']}-{100 * prop['AE_A0']:.0f}, P/D {prop['P_D']:.4g}, D {prop['D_model']:.4g} m, "
            f"starting at {60 * sp.n:.4g} rpm")
        out = _phase2(cfg, params, m, g, ow, info, sp, state, sp_dir, post_dir, half, hull, n2, before_k, should_stop, log,
                      drag_file=m["report_file"])
        prev = prop
        k += 1
        if out.get("powering"):
            rows.append(_pass_row(k, prop, out["powering"]))
    if out.get("powering"):
        out["powering"]["passes"] = rows
        out["powering"]["passes_ended"] = ended
        try:
            (Path(post_dir) / "powering.json").write_text(json.dumps(out["powering"], indent=1, default=float), encoding="utf-8")
        except Exception:
            pass
    log(f"[powering] passes: {len(rows)}; ended because {ended}")
    return out


def _phase2(cfg: dict, params: dict, m: Dict[str, Any], g: Dict[str, float], ow, info: Dict[str, Any], sp, state: Dict[str, Any],
            sp_dir: Path, post_dir: Path, half: bool, hull, n2: int, before: int, should_stop, log, drag_file: str) -> Dict[str, Any]:
    """The self-propelled phase: the rpm loop between the blocks of the solve, from ``before`` (Fluent's iteration
    count at its start), for at most ``n2`` iterations; then the self-propulsion point.  Shared by a fresh run and a
    continuation."""
    from . import solver_pyfluent as sol

    s = settings(cfg)
    factor = float((params.get("symmetry") or {}).get("force_factor", 1.0))
    rho, V = float(params["fluids"]["water"]["rho"]), float(params["speed"]["V"])
    state_file = sp_dir / "powering_state.json"
    phase1_end = int(state["phase1_end"])

    # the loop steers by the resistance averaged over a whole period of the bare hull's own oscillation (at least the
    # configured window): a shorter window makes the rate of revolutions follow the swing and never settle
    per = state.get("drag_period")
    win = int(max(int(s["window"]), round(float(per)))) if per else int(s["window"])
    if per:
        win = int(min(win, max(int(s["window"]), int(n2) // 2)))

    geoms = info.get("geoms") or [dict(g, suffix="")]
    reports = info.get("applied_reports") or [info["applied_report"]]
    if len(state.get("renorms") or []) != len(geoms):
        state["renorms"] = [float(state.get("renorm") or 1.0)] * len(geoms)

    def between(done_abs: int, conv_mon) -> Optional[str]:
        R_sp = _drag_mean_of(drag_file, phase1_end, win, factor)
        dets: List[Dict[str, Any]] = [{} for _ in geoms]
        planes = [inflow_speed(m["_solver"], gk, half=half, hull=hull, details=dk) for gk, dk in zip(geoms, dets)]
        det = dets[0]
        V_plane = None if any(v is None for v in planes) else float(np.mean(planes))
        if R_sp is None or V_plane is None:
            state["unread"] += 1
            if state["unread"] >= 3:                            # nothing to steer by: say so instead of running on the first load
                if R_sp is None:
                    state["why"] = "the drag of the hull could not be read in three updates running"
                else:
                    state["why"] = ("the inflow plane of the disk gave no speed of advance in three updates running"
                                    + (f": {det['statement']}" if det.get("statement") else (f" ({det['error']})" if det.get("error") else "")))
                return "stop"
            return None
        state["unread"] = 0
        applied_k = [applied_thrust(m["_solver"], r) for r in reports]
        V_As = []
        for gk, Vp, ak in zip(geoms, planes, applied_k):       # each disk's own thrust induces its own inflow
            T_acting = float(ak) if (ak is not None and ak > 0) else sp.T
            V_As.append(pr.advance_speed(Vp, T_acting, rho, gk["R"], gk["hub_ratio"], gk["inflow_offset"], V_ship=V) - float(state.get("plane_shift") or 0.0))
        V_A = float(np.mean(V_As))
        dead = [gk["name"] for gk, ak in zip(geoms, applied_k) if ak is None or ak <= 0]
        if dead:                                                # every disk's sources must be seen to act
            state["no_load"] += 1
            if state["no_load"] >= 2:
                state["why"] = (f"the applied thrust of {', '.join(dead)} reads {applied_k} after the load was set to "
                                f"{sp.T * state['renorms'][0]:.4g} N: the disk's sources do not act in the solution")
                return "stop"
        elif sp.T > 0:                                          # each discrete disk carries what its cells hold: scale to the target
            state["no_load"] = 0
            for k, ak in enumerate(applied_k):
                want = state["renorms"][k] * sp.T / ak
                state["renorms"][k] = float(np.clip(want, RENORM_LIMITS[0], RENORM_LIMITS[1]))
                if state["renorms"][k] != want:
                    state["renorm_clipped"] = int(state.get("renorm_clipped") or 0) + 1
        state["renorm"] = float(state["renorms"][0])
        st = sp.update(R_sp, V_A)
        for gk, rk in zip(geoms, state["renorms"]):
            _set_load(m["_solver"], st["T"] * rk, st["Q"] * rk, gk["suffix"])
        applied = applied_k[0] if len(applied_k) == 1 else (float(np.mean(applied_k)) if all(a is not None for a in applied_k) else None)
        st.update(iteration=int(done_abs), V_plane=V_plane, applied=applied, renorm=state["renorm"],
                  inflow_wetted=det.get("wetted_fraction"), inflow_plain_mean=det.get("plain_mean"))
        if len(geoms) > 1:
            st.update(applied_disks=applied_k, renorms=list(state["renorms"]), V_A_disks=V_As)
        state["history"].append(st)
        state_file.write_text(json.dumps(state, indent=1, default=float), encoding="utf-8")
        progress.report(
            task=f"self-propulsion: {60 * st['n']:.4g} rpm, T {st['T']:.4g} N vs {st['T_required']:.4g} N",
            powering_live={
                "phase": 2,
                "update": len(state["history"]),
                "iteration": int(done_abs),
                "rpm": round(60.0 * float(st["n"]), 3),
                "T_N": round(float(st["T"]), 5),
                "T_req_N": round(float(st["T_required"]), 5),
                "Q_Nm": round(float(st["Q"]), 6),
                "J": round(float(st["J"]), 5),
                "V_A": round(float(V_A), 5),
                "balance_pct": round(100.0 * abs(float(st.get("balance") or 0.0)), 4),
                "settled": bool(sp.settled()),
            },
        )
        eng = (conv_mon.state.get("engineering") or {}).get("converged") if hasattr(conv_mon, "state") else False
        return "stop" if sp.settled() and eng else None

    c2 = copy.deepcopy(cfg)
    c2.setdefault("solver", {}).setdefault("convergence", {})["stop_on"] = "none"     # the loop decides the end
    c2["solver"].setdefault("divergence_retry", {})["enabled"] = False                 # a rollback would not restore n, T and Q
    n_hist = len(state["history"])
    m = sol.run_case(c2, m, sp_dir, n2, should_stop=should_stop, seed={"before": int(before), "history": {}},
                     between_blocks=between, final_name=f"{cfg.get('project_name', 'hull')}_selfprop.cas.h5")
    if state["why"]:
        return {"manifest": m, "powering": None, "why": state["why"]}
    if m.get("stopped") == "discard":
        return {"manifest": m, "powering": None, "why": "stopped by the user in phase 2 (the bare hull's result is kept)"}
    if len(state["history"]) == n_hist and not n_hist:
        return {"manifest": m, "powering": None, "why": "phase 2 ended before the first update of the rpm loop"}
    # the point at the thrust balance itself: the thrust the last update asked for (the self-propelled hull's resistance
    # less F_D, a window mean) at the rate the curve needs for it at the last speed of advance
    last = state["history"][-1]
    T_bal, V_A_bal, basis = float(last["T_required"]), float(last["V_A"]), "the last update of the loop"
    if not sp.settled():                                      # an oscillating resistance: the point over whole periods
        po = point_over_periods(state["history"], state.get("drag_period"))
        if po:
            T_bal, V_A_bal, basis = po["T_required"], po["V_A"], po["basis"]
    n_bal = pr.n_for_thrust(T_bal, V_A_bal, g["D"], rho, ow)
    T_b, Q_b, _J_b = pr.thrust_for(n_bal, V_A_bal, g["D"], rho, ow)
    noz_prof = ((cfg.get("propeller") or {}).get("nozzle_profile"))
    pd_rat = float((((cfg.get("propeller") or {}).get("open_water") or {}).get("P_D")) or 1.0)
    p = pr.powering(T_b, Q_b, n_bal, g["D"], rho, V, float(state["R_T0"]), float(state["F_D"]), ow,
                    n_propellers=int(state.get("n_propellers") or 1), nozzle_profile=noz_prof, P_D_ratio=pd_rat)
    if str(((cfg.get("propeller") or {}).get("family") or "")).strip().lower() == "waterjet":
        p["waterjet_momentum"] = pr.waterjet_momentum_powering(
            float(state["R_T0"]) - float(state["F_D"]), V, float(g["D"]),
            n_jets=int(state.get("n_propellers") or 2), rho=rho,
        )
    p.update(settled=sp.settled(), updates=len(state["history"]), history=state["history"], disk=info["where"], open_water=ow.source,
             renorm=state["renorm"], renorms=list(state.get("renorms") or [state["renorm"]]), hand=geoms[0].get("hand", s["hand"]),
             disks=[{"name": gk.get("name"), "y": gk["y"], "hand": gk.get("hand")} for gk in geoms], case_data=m.get("case_data_final"),
             inflow_offset_over_D=g["inflow_offset_over_D"], inflow_blocked=g["inflow_blocked"],
             continued=bool(state.get("continued")), balance_last=float(last.get("balance") or 0.0),
             plane_shift=float(state.get("plane_shift") or 0.0), renorm_clipped=int(state.get("renorm_clipped") or 0),
             point_basis=basis, R_T0_basis=state.get("R_T0_basis"), drag_period=state.get("drag_period"), window=win,
             propeller_update=state.get("propeller_update") or "given", disk_propeller=state.get("disk_propeller"),
             propeller_steps=state.get("propeller_steps") or [], D_mesh=state.get("D_mesh"), pass_number=state.get("pass_number") or 1,
             D=float(g["D"]),
             note=("a body-force disk loaded from the open-water curve: eta_R is 1 by construction, w_T follows from the inflow "
                   "model, and the values are at model scale"))
    try:                                                    # the ship's powering, ITTC-78 (when the resistance was extrapolated)
        res0 = json.loads((post_dir / "resistance_results.json").read_text(encoding="utf-8"))
        ship = pr.ship_powering(p, res0, params, cfg, ow)
        if ship:
            p["ship"] = ship
    except Exception as exc:
        p["ship_not_computed"] = f"{type(exc).__name__}: {exc}"
    p["figure"] = history_figure(state["history"], post_dir / "powering_history.png")
    pcfg = cfg.get("post") or {}
    sp_cas = sp_dir / f"{cfg.get('project_name', 'hull')}_selfprop.cas.h5"
    if bool(pcfg.get("flow_field", True)) and sp_cas.is_file() and (post_dir / "surfaces_3d.npz").is_file():
        try:
            from . import flowfield

            p["flow_field_selfprop"] = flowfield.extract_subprocess(
                post_dir.parent,
                log=log,
                timeout=int(pcfg.get("flow_field_timeout_s", 900) or 900),
                scale=float(pcfg.get("flow_field_density", 1.0) or 1.0),
                case_file=sp_cas,
                out_name="flowfield_selfprop.npz",
            )
        except Exception as exc:
            log(f"[powering] self-propelled flow field not read ({exc})")
    (post_dir / "powering.json").write_text(json.dumps(p, indent=1, default=float), encoding="utf-8")
    log(f"[powering] self-propulsion point: {p['rpm']:.4g} rpm, T {p['T']:.4g} N, Q {p['Q']:.4g} N m, P_D {p['P_D']:.4g} W, t {p['t']:.3f}, "
        f"w_T {p['w_T']:.3f}" + ("" if p["settled"] else " (the thrust balance had not settled)"))
    return {"manifest": m, "powering": p}


def _phase2_restart_files(cfg: dict, sp_dir: Path) -> Optional[Dict[str, Any]]:
    from . import solver_pyfluent as sol

    name = f"{cfg.get('project_name', 'hull')}_selfprop"
    st_file = sp_dir / "powering_state.json"
    if not st_file.is_file():
        return None
    try:
        hist = json.loads(st_file.read_text(encoding="utf-8")).get("history") or []
    except Exception:
        return None
    if not hist:
        return None
    rs = sol.find_restart(sp_dir)
    cas_fin, dat_fin = sp_dir / f"{name}.cas.h5", sp_dir / f"{name}.dat.h5"
    if cas_fin.is_file() and dat_fin.is_file():
        t_fin = dat_fin.stat().st_mtime
        if rs and not rs.get("blocked") and float(rs.get("mtime") or 0.0) > t_fin + 1.0:
            return rs
        return {"kind": "final", "case": str(cas_fin), "data": str(dat_fin), "iteration": int(hist[-1].get("iteration") or 0)}
    if rs and not rs.get("blocked"):
        return rs
    return None


def cannot_resume(cfg: dict, solver_dir: Path) -> Optional[str]:
    """Why the self-propelled run in ``solver_dir`` cannot be continued, or None when either Phase 2 or an
    autosaved Phase 1 can be continued."""
    from . import solver_pyfluent as sol

    sp_dir = Path(solver_dir) / "selfprop"
    if _phase2_restart_files(cfg, sp_dir) is not None:
        return None
    rs1 = sol.find_restart(solver_dir)
    if rs1 is not None and not rs1.get("blocked"):
        return None
    name = f"{cfg.get('project_name', 'hull')}_selfprop"
    missing = [f for f in (f"{name}.cas.h5", f"{name}.dat.h5", "powering_state.json") if not (sp_dir / f).is_file()]
    if missing:
        return (f"nothing of a self-propelled phase to continue in {sp_dir} ({', '.join(missing)} missing): run the self-propelled "
                "run first")
    return "the saved self-propelled phase has no update of its rpm loop to go on from: run it again"


def resume(cfg: dict, params: dict, solver_dir: Path, post_dir: Path, iterations: int, should_stop=None, log=print, launch=None) -> Dict[str, Any]:
    """More iterations of the self-propelled phase of a run, from its saved case and data (``solver/selfprop/``) and the
    loop's state (``powering_state.json``) — or, when Phase 1 was interrupted after writing an autosave before Phase 2
    began, finishes Phase 1 from that autosave and runs Phase 2 in the same session."""
    from . import solver_pyfluent as sol

    solver_dir, post_dir = Path(solver_dir).resolve(), Path(post_dir).resolve()
    sp_dir = solver_dir / "selfprop"
    why = cannot_resume(cfg, solver_dir)
    if why:
        raise RuntimeError(why)
    rs2 = _phase2_restart_files(cfg, sp_dir)
    if rs2 is None:
        rs1 = sol.find_restart(solver_dir)
        if rs1 is None or rs1.get("blocked"):
            raise RuntimeError(rs1["blocked"] if rs1 else "no Phase-1 autosave found to continue from")
        s1 = settings(cfg)
        before1 = int(rs1.get("iteration") or 0)
        if rs1.get("kind") == "final" and before1 >= int(s1["bare_iterations"]) and (post_dir / "resistance_results.json").is_file():
            log(f"[powering] phase 1 already completed at iteration {before1}; reading saved bare-hull case+data and starting phase 2")
            try:
                man1 = json.loads((solver_dir / "solver_manifest.json").read_text(encoding="utf-8"))
            except Exception:
                man1 = {}
            msh1 = solver_dir.parent / "mesh" / f"{cfg.get('project_name', 'hull')}_hull.msh.h5"
            solver1 = (launch or sol.launch_solver)(cfg, cwd=solver_dir, mesh_file=msh1 if msh1.is_file() else None)
            progress.register_session(solver1)
            sol.read_restart_pair(solver1, rs1)
            zones1 = sol.discover_zones(solver1, sol.StageLog("powering"), cfg)
            try:
                from . import post_pyfluent as post

                res0_p = post_dir / "resistance_results.json"
                res0_d = json.loads(res0_p.read_text(encoding="utf-8"))
                nw_old_disk = ((res0_d.get("nominal_wake") or {}).get("disk")) or {}
                pr_new = (params or {}).get("propeller") or {}
                if pr_new.get("enabled", True) and pr_new.get("diameter") and (
                    abs(float(nw_old_disk.get("diameter") or 0.0) - float(pr_new.get("diameter") or 0.0)) > 1e-4
                    or abs(float(nw_old_disk.get("z") or 0.0) - float(pr_new.get("z") or 0.0)) > 1e-4
                    or abs(float(nw_old_disk.get("y") or 0.0) - float(pr_new.get("y") or 0.0)) > 1e-4
                ):
                    log(
                        f"[powering] refreshing bare-hull 3-component nominal wake for updated disk "
                        f"D={float(pr_new['diameter']):.4g} m at ({pr_new.get('x')}, {pr_new.get('y')}, {pr_new.get('z')})"
                    )
                    nw_new = post.nominal_wake_report(solver1, zones1, params, post_dir, sol.StageLog("post"), cfg=cfg)
                    if nw_new and not nw_new.get("error"):
                        res0_d["nominal_wake"] = nw_new
                        res0_p.write_text(
                            json.dumps(res0_d, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)),
                            encoding="utf-8",
                        )
            except Exception as exc_nw:
                log(f"[powering] nominal wake refresh note: {exc_nw}")
            m1 = dict(
                man1,
                _solver=solver1,
                _skip_bare_post=True,
                zones=zones1,
                report_file=str(solver_dir / "coefficients.out"),
                iterations_total=before1,
            )
            return run(cfg, params, m1, solver_dir, post_dir, iterations=iterations, should_stop=should_stop, log=log, _bare_continued=True)
        n1_rem = max(25, int(s1["bare_iterations"]) - before1)
        c1 = copy.deepcopy(cfg)
        conv1 = c1.setdefault("solver", {}).setdefault("convergence", {})
        if str(conv1.get("stop_on") or "none") == "none":
            conv1["stop_on"] = "engineering"
        log(f"[powering] resuming interrupted phase 1 from {rs1['label']} ({n1_rem} bare-hull iterations remaining)")
        m1 = sol.continue_case(c1, solver_dir, n1_rem, should_stop=should_stop, restart=rs1)
        if m1.get("stopped") in ("save", "discard"):
            return {"manifest": m1, "results": None, "powering": None, "why": "stopped by the user while continuing phase 1"}
        return run(cfg, params, m1, solver_dir, post_dir, iterations=iterations, should_stop=should_stop, log=log, _bare_continued=True)

    st_file = sp_dir / "powering_state.json"
    state = json.loads(st_file.read_text(encoding="utf-8"))
    hist = state.get("history") or []
    s = settings(cfg)
    saved = state.get("disk_propeller")
    ow = disk_curve(saved, cfg)                                 # the curve the disk carried, not necessarily the configuration's
    hull = load_hull(solver_dir.parent)
    half = ((params.get("symmetry") or {}).get("domain") or (params.get("domain") or {}).get("symmetry") or "full") != "full"
    geoms = _one_plane([place_inflow(gk, hull) for gk in disk_geometries(params, cfg, half)])
    if saved and saved.get("D_model") and abs(float(saved["D_model"]) - float(geoms[0]["D"])) > 1e-9 * float(geoms[0]["D"]):
        geoms = resize_disks(geoms, float(saved["D_model"]), hull, s)
    g = geoms[0]
    rho = float(params["fluids"]["water"]["rho"])
    try:
        man = json.loads((sp_dir / "solver_manifest.json").read_text(encoding="utf-8"))
    except Exception:
        man = {}
    # Disk-load updates are sampled at intervals. A final save may include
    # extra solver iterations after the last load update. An autosave carries
    # its own iteration and can predate both histories.
    final_count = man.get("iterations_total") if rs2.get("kind") == "final" else None
    if man.get("case_data_final") and Path(man["case_data_final"]).name != Path(rs2["case"]).name:
        final_count = None
    before = int(final_count or rs2.get("iteration") or hist[-1].get("iteration") or 0)
    solver = (launch or sol.launch_solver)(cfg, cwd=sp_dir)
    progress.register_session(solver)
    sol.read_restart_pair(solver, rs2)
    scfg_res = cfg.get("solver") or {}
    with contextlib.suppress(Exception):
        tsm = solver.settings.solution.run_calculation.pseudo_time_settings.time_step_method
        if scfg_res.get("time_scale_factor") is not None:
            tsm.time_step_size_scale_factor = float(scfg_res["time_scale_factor"])
        if scfg_res.get("length_scale_method"):
            lsm_pick = sol._pick(tsm.length_scale_methods, [str(scfg_res["length_scale_method"])], None)
            if lsm_pick:
                tsm.length_scale_methods = lsm_pick
    zones = sol.discover_zones(solver, sol.StageLog("powering"), cfg)
    if str(state.get("model") or "").lower() == "mrf_blade" or str((cfg.get("propeller") or {}).get("model") or "").lower() in ("mrf_blade", "mrf", "blade_mrf"):
        last = hist[-1]
        n_resume = float(last.get("n_next") or last.get("n") or 10.0)
        cfg_mrf = copy.deepcopy(cfg)
        cfg_mrf.setdefault("powering", {})["rpm_start"] = 60.0 * n_resume
        s_mrf = settings(cfg_mrf)
        main_rf = sp_dir / "coefficients.out"
        part = sp_dir / f"coefficients_from_{before}.out"
        with contextlib.suppress(FileNotFoundError):
            part.unlink()
        try:
            solver.settings.solution.monitor.report_files["coefficients-rfile"].file_name = str(part)
        except Exception as exc:
            log(f"[powering-mrf] continuation report file note: {exc}")
        m_mrf = {
            "_solver": solver,
            "iterations": int(iterations),
            "report_names": man.get("report_names") or [],
            "zones": zones,
            "log": [],
            "adaption": {},
            "report_file": str(part),
            "cell_count": man.get("cell_count"),
        }
        try:
            res_prev = json.loads((post_dir / "resistance_results.json").read_text(encoding="utf-8"))
        except Exception:
            res_prev = {}
        try:
            return _run_phase2_mrf_blade(
                cfg_mrf, params, m_mrf, geoms, g, ow, saved, state.get("propeller_steps") or [],
                float(state.get("D_mesh") or g["D"]), res_prev, float(state.get("R_T0") or 10.0), float(state.get("F_D") or 0.0),
                str(state.get("R_T0_basis") or "saved"), state.get("drag_period"), int(state.get("phase1_end") or 0),
                None, solver_dir, post_dir, half, hull, int(iterations), s_mrf, str(state.get("propeller_update") or "given"),
                int(state.get("n_propellers") or 1), rho, float(params["speed"]["V"]), should_stop, log,
                _resume_state=state, _resume_before=before, _drag_file_override=str(main_rf),
            )
        finally:
            if part.exists():
                added = sol.merge_report_part(main_rf, part)
                log(f"[powering-mrf] {added} rows of the continuation added to {main_rf.name}")

    info = setup_disk(solver, cfg, params, zones, log, geometry=geoms if len(geoms) > 1 else g)   # the case holds them; set again
    if not info["enabled"] or not info.get("applied_report"):
        try:
            solver.exit()
        except Exception:
            pass
        raise RuntimeError("the disk of the saved case could not be set up again: " + " | ".join(info["messages"]))
    last = hist[-1]
    sp = pr.SelfPropulsion(D=g["D"], rho=rho, ow=ow, F_D=float(state["F_D"]), relax=float(s["relax"]), max_step=float(s["max_step"]),
                           tolerance=float(s["tolerance"]), n_propellers=int(state.get("n_propellers") or 1))
    sp.n, sp.T, sp.Q, sp.J = float(last["n"]), float(last["T"]), float(last["Q"]), float(last["J"])
    renorm = float(state.get("renorm") or 1.0)
    renorms = list(state.get("renorms") or [renorm] * len(geoms))
    for gk, rk in zip(info.get("geoms") or geoms, renorms):
        _set_load(solver, sp.T * rk, sp.Q * rk, gk.get("suffix", ""))
    state.update(unread=0, no_load=0, why=None, continued=True)
    main_rf = sp_dir / "coefficients.out"
    part = sp_dir / f"coefficients_from_{before}.out"
    with contextlib.suppress(FileNotFoundError):
        part.unlink()
    try:
        solver.settings.solution.monitor.report_files["coefficients-rfile"].file_name = str(part)
    except Exception as exc:
        log(f"[powering] the report file of the continuation could not be set ({exc})")
    m = {"_solver": solver, "iterations": int(iterations), "report_names": man.get("report_names") or [], "zones": zones, "log": [],
         "adaption": {}, "report_file": str(part), "cell_count": man.get("cell_count")}
    log(f"[powering] continuing the self-propelled phase from iteration {before}: {60 * sp.n:.4g} rpm, load scale {renorm:.3g}")
    try:
        out = _phase2(cfg, params, m, g, ow, info, sp, state, sp_dir, post_dir, half, hull, int(iterations), before, should_stop, log,
                      drag_file=str(main_rf))
    finally:
        if part.exists():
            added = sol.merge_report_part(main_rf, part)
            log(f"[powering] {added} rows of the continuation added to {main_rf.name}")
    return out
def attach(post_dir: Path, out: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The self-propulsion point (or why there is none) in the run's results, with the sanity limits again; returns the
    results, or None when there are none."""
    rp = Path(post_dir) / "resistance_results.json"
    try:
        res = json.loads(rp.read_text(encoding="utf-8"))
    except Exception:
        return None
    res["powering"] = out.get("powering") or {"not_computed": out.get("why")}
    if not out.get("powering"):                         # a later post-processing gives the same reason
        (Path(post_dir) / "powering.json").write_text(json.dumps(res["powering"], indent=1), encoding="utf-8")
    from . import sanity

    res["sanity"] = sanity.check(res)                    # with the self-propulsion point
    rp.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    if not out.get("powering"):
        print(f"[powering] the self-propulsion point was not computed: {out.get('why')}")
    return res


def _run_phase2_mrf_blade(
    cfg: dict,
    params: dict,
    m: Dict[str, Any],
    geoms: List[Dict[str, Any]],
    g: Dict[str, Any],
    ow: "pr.OpenWater",
    disk_prop: Optional[Dict[str, Any]],
    steps: List[Dict[str, Any]],
    D_mesh: float,
    res: Dict[str, Any],
    R_T0: float,
    F_D: float,
    r0_basis: str,
    drag_period: Optional[float],
    phase1_end: int,
    bare_from: Optional[Dict[str, Any]],
    solver_dir: Path,
    post_dir: Path,
    half: bool,
    hull: Any,
    iterations: Optional[int],
    s: Dict[str, Any],
    mode: str,
    n_p: int,
    rho: float,
    V: float,
    should_stop: Any,
    log: Any,
    *,
    _resume_state: Optional[Dict[str, Any]] = None,
    _resume_before: Optional[int] = None,
    _drag_file_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Phase 2 self-propulsion using actual 3D geometry-resolved rotating MRF blades (``propeller.model: mrf_blade``).

    Integrates viscous + pressure thrust ``T_mrf`` and torque ``Q_mrf`` directly on ``rotor_wall`` at every block update
    and drives MRF shaft angular speed ``omega = 2 * pi * n`` until ``N_p * T_mrf = R_sp - F_D``.
    """
    from . import solver_pyfluent as sol
    from .blade import cfd_behind as mrf_bh

    w0 = float((res.get("nominal_wake") or {}).get("w_nominal") or 0.20)
    if bare_from and bare_from.get("w_nominal") is not None:
        w0 = float(bare_from["w_nominal"])
    V_A0 = V * (1.0 - w0)
    D_eff = float(g["D"])
    t_init_req = max((R_T0 - F_D) / max((1.0 - 0.15) * n_p, 0.2), 1.0e-4)
    n0 = float(s["rpm_start"]) / 60.0 if s.get("rpm_start") else pr.n_for_thrust(t_init_req, V_A0, D_eff, rho, ow)

    mrf_info = mrf_bh.setup_behind_hull_mrf_solver(m["_solver"], cfg, params, m.get("zones") or {}, n_rps_init=n0)
    if not mrf_info.get("enabled"):
        return {
            "manifest": m,
            "results": res,
            "powering": None,
            "why": f"3D Behind-Hull MRF setup failed: {mrf_info.get('why')}",
        }

    bare = dict(m)
    sp_dir = solver_dir / "selfprop"
    sp_dir.mkdir(parents=True, exist_ok=True)
    is_resuming = _resume_state is not None
    if not is_resuming:
        for old in ("coefficients.out", "powering_state.json", "wall_time.csv"):
            try:
                (sp_dir / old).unlink()
            except FileNotFoundError:
                pass
        try:
            m["_solver"].settings.solution.monitor.report_files["coefficients-rfile"].file_name = str(sp_dir / "coefficients.out")
            m = dict(m, report_file=str(sp_dir / "coefficients.out"))
        except Exception as exc:
            return {"manifest": m, "bare_manifest": bare, "results": res, "powering": None,
                    "why": f"the report file of the MRF self-propelled phase could not be set ({exc})"}
        try:
            S = m["_solver"].settings
            auto = S.solution.calculation_activity.auto_save if hasattr(S.solution.calculation_activity, "auto_save") else S.file.auto_save
            auto.root_name = str(sp_dir / f"{cfg.get('project_name', 'hull')}_autosave")
            S.file.write_case(file_name=str(sp_dir / f"{cfg.get('project_name', 'hull')}_selfprop_setup.cas.h5"))
        except Exception as exc:
            log(f"[powering-mrf] autosave root of phase 2 not moved ({exc})")

    drag_rf = _drag_file_override or str(m["report_file"])
    factor = float((params.get("symmetry") or {}).get("force_factor", 1.0))
    n2 = int(iterations or s["self_propelled_iterations"] or (cfg.get("solver") or {}).get("iterations", 1000))
    per = drag_period
    win = int(max(int(s["window"]), round(float(per)))) if per else int(s["window"])
    if per:
        win = int(min(win, max(int(s["window"]), max(int(n2) // 2, 40))))

    relax = float(s["relax"])
    max_step = float(s["max_step"])
    tol = float(s["tolerance"])
    state_file = sp_dir / "powering_state.json"

    if is_resuming:
        state = dict(_resume_state)
        state.update(n_cur=float(n0), unread=0, why=None, continued=True)
    else:
        state = {
            "phase": 2,
            "model": "mrf_blade",
            "R_T0": R_T0,
            "R_T0_basis": r0_basis,
            "drag_period": drag_period,
            "F_D": F_D,
            "phase1_end": phase1_end,
            "n_propellers": n_p,
            "n_cur": float(n0),
            "settled_count": 0,
            "history": [],
            "unread": 0,
            "why": None,
            "w_start": w0,
            "propeller_update": mode,
            "disk_propeller": disk_prop,
            "propeller_steps": steps,
            "D_mesh": D_mesh,
            "pass_number": 1,
        }

    start_before = int(_resume_before if _resume_before is not None else phase1_end)
    log(f"[powering-mrf] phase 2: 3D Rotating Blade MRF active at {60.0 * n0:.4g} rpm (wake {w0:.3f}, D={D_eff:.4g} m)")

    def between_mrf(done_abs: int, conv_mon, *, allow_step: bool = True) -> Optional[str]:
        if state["history"] and int(state["history"][-1].get("iteration", -1)) == int(done_abs):
            return None
        R_sp = _drag_mean_of(drag_rf, phase1_end, win, factor)
        if R_sp is None and is_resuming and m.get("report_file"):
            R_sp = _drag_mean_of(str(m["report_file"]), start_before, max(15, win // 2), factor)
        loads = mrf_bh.read_behind_hull_mrf_loads(m["_solver"], mrf_info)
        valid_t = [lv[0] for lv in loads if lv[0] is not None and math.isfinite(float(lv[0]))]
        valid_q = [lv[1] for lv in loads if lv[1] is not None and math.isfinite(float(lv[1]))]
        if R_sp is None or not valid_t or not valid_q:
            state["unread"] += 1
            if state["unread"] >= 3:
                state["why"] = f"hull drag ({R_sp}) or 3D MRF blade loads ({loads}) could not be read in three updates"
                return "stop"
            return None
        state["unread"] = 0

        T_mrf = float(np.mean(valid_t))
        Q_mrf = float(np.mean(valid_q))
        n_cur = max(float(state["n_cur"]), 1.0e-3)
        T_req = max((float(R_sp) - float(F_D)) / max(int(n_p), 1), 1.0e-5)
        balance = (T_mrf - T_req) / max(abs(T_req), 1.0e-12)

        kt_cur = T_mrf / max(rho * (n_cur ** 2) * (D_eff ** 4), 1.0e-12)
        kq_cur = Q_mrf / max(rho * (n_cur ** 2) * (D_eff ** 5), 1.0e-12)
        try:
            kt_clamped = float(np.clip(kt_cur, float(np.min(ow.KT)) + 1.0e-4, float(np.max(ow.KT)) - 1.0e-4))
            j_eff = float(ow.j_from_kt(kt_clamped))
        except Exception:
            j_eff = V_A0 / max(n_cur * D_eff, 1.0e-6)
        v_a_eff = float(np.clip(j_eff * n_cur * D_eff, 0.15 * V, 1.15 * V))

        # Exact zero-bias secant / local log-slope controller: fixed point is T_mrf == T_req (balance == 0)!
        alpha_exp = 3.2
        if state["history"]:
            prev_row = state["history"][-1]
            n_prev = float(prev_row.get("n") or 0.0)
            t_prev = float(prev_row.get("T") or 0.0)
            if n_prev > 1.0e-3 and t_prev > 1.0e-4 and T_mrf > 1.0e-4:
                dn_log = math.log(n_cur / n_prev)
                if abs(dn_log) >= 0.012:
                    dt_log = math.log(T_mrf / t_prev)
                    if dt_log / dn_log > 0.5:
                        alpha_exp = float(np.clip(dt_log / dn_log, 2.0, 5.2))

        if T_mrf > 0.05 * T_req:
            n_target = n_cur * ((T_req / T_mrf) ** (1.0 / alpha_exp))
        else:
            n_target = n_cur * 1.15

        if allow_step:
            step = relax * (n_target - n_cur)
            cap = max_step * n_cur
            limited = abs(step) > cap
            step = max(-cap, min(cap, step))
            n_next = max(n_cur + step, 0.05)
        else:
            limited = False
            n_next = n_cur

        rsp_stable = True
        if state["history"]:
            rsp_prev = float(state["history"][-1].get("R_sp") or R_sp)
            rsp_stable = abs(float(R_sp) - rsp_prev) / max(abs(float(R_sp)), 1.0e-9) <= max(tol, 0.006)

        settled_cnt = int(state["settled_count"]) + 1 if (abs(balance) <= tol and rsp_stable) else 0
        state["settled_count"] = settled_cnt
        state["n_cur"] = n_next
        if allow_step and abs(n_next - n_cur) > 1.0e-6:
            mrf_bh.set_behind_hull_mrf_rps(m["_solver"], mrf_info, n_next)

        st_row = {
            "iteration": int(done_abs),
            "n": n_cur,
            "rpm": 60.0 * n_cur,
            "n_next": n_next,
            "alpha_slope": round(alpha_exp, 3),
            "T": T_mrf,
            "Q": Q_mrf,
            "J": j_eff,
            "KT_behind": kt_cur,
            "10KQ_behind": 10.0 * kq_cur,
            "T_required": T_req,
            "balance": balance,
            "limited": limited,
            "V_A": v_a_eff,
            "R_sp": float(R_sp),
            "applied": T_mrf,
            "renorm": 1.0,
        }
        state["history"].append(st_row)
        state_file.write_text(json.dumps(state, indent=1, default=float), encoding="utf-8")
        log(
            f"[powering-mrf] iter {done_abs}: n={60.0 * n_cur:.2f} rpm -> {60.0 * n_next:.2f} rpm | "
            f"T_mrf={T_mrf:.4f} N vs T_req={T_req:.4f} N (bal={100.0 * balance:+.2f}%, settled_cnt={settled_cnt})"
        )
        progress.report(
            task=f"3D MRF self-propulsion: {60.0 * n_cur:.4g} rpm, T_mrf {T_mrf:.4g} N vs {T_req:.4g} N ({100.0 * abs(balance):.2f}%)",
            powering_live={
                "phase": 2,
                "model": "mrf_blade",
                "update": len(state["history"]),
                "iteration": int(done_abs),
                "rpm": round(60.0 * n_cur, 3),
                "T_N": round(T_mrf, 5),
                "T_req_N": round(T_req, 5),
                "Q_Nm": round(Q_mrf, 6),
                "J": round(j_eff, 5),
                "V_A": round(v_a_eff, 5),
                "balance_pct": round(100.0 * abs(balance), 4),
                "settled": bool(settled_cnt >= 2),
            },
        )
        return "stop" if settled_cnt >= 2 else None

    c2 = copy.deepcopy(cfg)
    c2.setdefault("solver", {}).setdefault("convergence", {})["stop_on"] = "none"
    c2["solver"]["stop_check_every"] = max(int(c2["solver"].get("stop_check_every") or 50), 50)
    c2["solver"].setdefault("divergence_retry", {})["enabled"] = False
    m = sol.run_case(
        c2, m, sp_dir, n2, should_stop=should_stop,
        seed={"before": start_before, "history": {}},
        between_blocks=between_mrf,
        final_name=f"{cfg.get('project_name', 'hull')}_selfprop.cas.h5",
    )
    if not state["why"] and m.get("stopped") not in ("discard", "converged"):
        with contextlib.suppress(Exception):
            between_mrf(int(m.get("iterations_total") or (start_before + n2)), None, allow_step=False)
    if state["why"]:
        return {"manifest": m, "bare_manifest": bare, "results": res, "powering": None, "why": state["why"]}
    if m.get("stopped") == "discard":
        return {"manifest": m, "bare_manifest": bare, "results": res, "powering": None,
                "why": "stopped by the user in 3D MRF phase 2 (bare-hull result kept)"}
    if not state["history"]:
        return {"manifest": m, "bare_manifest": bare, "results": res, "powering": None,
                "why": "3D MRF phase 2 ended before the first update of the rpm loop"}

    last = state["history"][-1]
    n_fin = float(last["n"])
    T_fin = float(last["T"])
    Q_fin = float(last["Q"])
    is_settled = int(state["settled_count"]) >= 2
    p = pr.powering(T_fin, Q_fin, n_fin, D_eff, rho, V, float(R_T0), float(F_D), ow, n_propellers=n_p)
    p.update(
        model="mrf_blade",
        settled=is_settled,
        updates=len(state["history"]),
        history=state["history"],
        disk=mrf_info["where"],
        open_water=ow.source,
        renorm=1.0,
        renorms=[1.0] * len(geoms),
        hand=geoms[0].get("hand", s["hand"]),
        disks=[{"name": gk.get("name"), "y": gk["y"], "hand": gk.get("hand")} for gk in geoms],
        case_data=m.get("case_data_final"),
        inflow_offset_over_D=g["inflow_offset_over_D"],
        inflow_blocked=g["inflow_blocked"],
        continued=False,
        balance_last=float(last.get("balance") or 0.0),
        point_basis="3D Rotating Blade MRF viscous integration on rotor_wall",
        R_T0_basis=r0_basis,
        drag_period=drag_period,
        window=win,
        propeller_update=mode,
        disk_propeller=disk_prop,
        propeller_steps=steps,
        D_mesh=D_mesh,
        pass_number=1,
        D=D_eff,
        note=(
            "3D geometry-resolved Rotating Blade MRF behind the hull: thrust T and torque Q are integrated directly "
            "from pressure + viscous shear on the 3D propeller blades (rotor_wall), yielding true physical eta_R"
        ),
    )
    try:
        res0 = json.loads((post_dir / "resistance_results.json").read_text(encoding="utf-8"))
        ship = pr.ship_powering(p, res0, params, cfg, ow)
        if ship:
            p["ship"] = ship
    except Exception as exc:
        p["ship_not_computed"] = f"{type(exc).__name__}: {exc}"
    p["figure"] = history_figure(state["history"], post_dir / "powering_history.png")
    pcfg = cfg.get("post") or {}
    sp_cas = sp_dir / f"{cfg.get('project_name', 'hull')}_selfprop.cas.h5"
    if bool(pcfg.get("flow_field", True)) and sp_cas.is_file() and (post_dir / "surfaces_3d.npz").is_file():
        try:
            from . import flowfield

            p["flow_field_selfprop"] = flowfield.extract_subprocess(
                post_dir.parent,
                log=log,
                timeout=int(pcfg.get("flow_field_timeout_s", 900) or 900),
                scale=float(pcfg.get("flow_field_density", 1.0) or 1.0),
                case_file=sp_cas,
                out_name="flowfield_selfprop.npz",
            )
        except Exception as exc:
            log(f"[powering-mrf] self-propelled flow field not read ({exc})")
    (post_dir / "powering.json").write_text(json.dumps(p, indent=1, default=float), encoding="utf-8")
    log(
        f"[powering-mrf] 3D MRF self-propulsion point: {p['rpm']:.4g} rpm, T {p['T']:.4g} N, Q {p['Q']:.5g} N m, "
        f"P_D {p['P_D']:.4g} W, t {p['t']:.3f}, w_T {p['w_T']:.3f}, eta_R {p['eta_R']:.4f}"
        + ("" if p["settled"] else " (thrust balance still converging)")
    )
    return {"manifest": m, "bare_manifest": bare, "results": res, "powering": p}
