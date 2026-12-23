"""
scene_data.py — the numbers behind every picture of a run, as CSV next to it (post/views/<view>.csv).

Each picture of post/views/ is drawn from data the post stage saved (post/surfaces_3d.npz, post/flowfield.npz, the
wave profile).  This module writes those data for each picture that was made, in the CFD frame (midship at x = 0,
the still waterline at z = 0, metres) with the values the picture shows (C_p, u/V, ...), so a picture can be redrawn
or checked in another program.  The samples are the ones the picture was drawn from, not a resampled grid, except
where the picture itself shows a grid (the wave cuts, the flow sections, the planes of the flow field).

    write_all(work, d=None, views=None)  -> {view: [csv names]}   (views.json gets a "csv" entry per view)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

Table = Tuple[List[str], np.ndarray]


def _cols(*arrays) -> np.ndarray:
    return np.column_stack([np.asarray(a, dtype=float).ravel() for a in arrays])


def _grid_rows(axes: List[np.ndarray], fields: List[np.ndarray]) -> np.ndarray:
    """Rows of a regular grid: the axes in the order of the field's dimensions, then the fields."""
    mesh = np.meshgrid(*axes, indexing="ij")
    return _cols(*mesh, *fields)


def _hull_vertices(d: dict, name: str, unit: str) -> Optional[Table]:
    v, f = d.get("hull_vertices"), d.get(name)
    if v is None or f is None or len(f) != len(v):
        return None
    cols = [np.asarray(v)[:, 0], np.asarray(v)[:, 1], np.asarray(v)[:, 2], f]
    head = ["x_m", "y_m", "z_m", unit]
    if d.get("hull_vof") is not None and len(d["hull_vof"]) == len(v):
        cols.append(d["hull_vof"])
        head.append("water_fraction")
    return head, _cols(*cols)


def _hull_cp(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    t = _hull_vertices(d, "hull_cp", "Cp")
    return {"": t} if t else {}


def _hull_yplus(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    t = _hull_vertices(d, "hull_yplus", "y_plus")
    return {"": t} if t else {}


def _hull_friction(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    c, w = d.get("hull_face_centroid"), d.get("hull_face_wss")
    if c is None or w is None or len(c) != len(w):
        return {}
    c, w = np.asarray(c, dtype=float), np.asarray(w, dtype=float)
    q = float(d.get("q") or 1.0)
    cols = [c[:, 0], c[:, 1], c[:, 2], w[:, 0], w[:, 1], w[:, 2], np.linalg.norm(w, axis=1) / q]
    head = ["x_m", "y_m", "z_m", "tau_x_Pa", "tau_y_Pa", "tau_z_Pa", "cf_local"]
    if d.get("hull_face_area_vec") is not None and len(d["hull_face_area_vec"]) == len(c):
        cols.append(np.linalg.norm(np.asarray(d["hull_face_area_vec"], dtype=float), axis=1))
        head.append("face_area_m2")
    return {"": (head, _cols(*cols))}


def _resistance(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    from . import cfd_views as cv

    r = cv.compute_resistance(d)
    if not r:
        return {}
    df = r["df"] if r.get("df") is not None else np.full_like(r["dp"], np.nan)
    cf = r["cum_f"] if r.get("cum_f") is not None else np.full_like(r["dp"], np.nan)
    return {"": (["x_m", "pressure_N_per_m", "friction_N_per_m", "total_N_per_m", "cumulative_pressure_N", "cumulative_friction_N",
                  "cumulative_total_N"], _cols(r["x"], r["dp"], df, r["dt"], r["cum_p"], cf, r["cum_t"]))}


def _free_surface(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    fv = d.get("fs_vertices")
    if fv is None or len(fv) < 3:
        return {}
    fv = np.asarray(fv, dtype=float)
    L = float(d.get("L") or 1.0)
    return {"": (["x_m", "y_m", "elevation_m", "elevation_over_L"], _cols(fv[:, 0], fv[:, 1], fv[:, 2], fv[:, 2] / L))}


def _wave_cuts(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    from . import cfd_views as cv

    wc = cv.compute_wave_cuts(d)
    if not wc:
        return {}
    keys = sorted(wc["cuts"])
    return {"": (["x_m"] + [f"elevation_m_at_y_over_L_{c:g}" for c in keys], _cols(wc["x"], *[wc["cuts"][c] for c in keys]))}


def _plane(d: dict, prefix: str, fields: List[Tuple[str, str]]) -> Dict[str, Table]:
    P = d.get(f"{prefix}_points")
    if P is None or len(P) < 3:
        return {}
    P = np.asarray(P, dtype=float)
    cols, head = [P[:, 0], P[:, 1], P[:, 2]], ["x_m", "y_m", "z_m"]
    for key, name in fields:
        a = d.get(f"{prefix}_{key}")
        if a is not None and len(a) == len(P):
            cols.append(a)
            head.append(name)
    return {"": (head, _cols(*cols))}


def _flow_mid(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    return _plane(d, "hplane", [("u_over_v", "u_over_V"), ("v_over_v", "v_over_V"), ("vof", "water_fraction")])


def _wake_plane(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    return _plane(d, "plane", [("u_over_v", "u_over_V"), ("vof", "water_fraction")])


def _sections(f: Optional[dict], with_vorticity: bool) -> Dict[str, Table]:
    if not f or f.get("sec_u") is None:
        return {}
    names = [("sec_u", "u_over_V"), ("sec_v", "v_over_V"), ("sec_w", "w_over_V"), ("sec_k", "k_over_V2"), ("sec_vof", "water_fraction")]
    if with_vorticity:
        names.append(("sec_wx", "omega_x_L_over_V"))
    names = [(k, n) for k, n in names if f.get(k) is not None]
    return {"": (["x_m", "z_m", "y_m"] + [n for _k, n in names],
                 _grid_rows([f["sec_x"], f["sec_z"], f["sec_y"]], [f[k] for k, _n in names]))}


def _sections_flow(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    return _sections(f, True)                            # the vorticity view shares this file


def _centre_plane(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    if not f or f.get("cen_u") is None:
        return {}
    names = [(k, n) for k, n in (("cen_u", "u_over_V"), ("cen_w", "w_over_V"), ("cen_vof", "water_fraction"), ("cen_cp", "Cp")) if f.get(k) is not None]
    return {"": (["z_m", "x_m"] + [n for _k, n in names], _grid_rows([f["cen_z"], f["cen_x"]], [f[k] for k, _n in names]))}


def _depth_planes(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    if not f or f.get("dep_u") is None:
        return {}
    names = [(k, n) for k, n in (("dep_u", "u_over_V"), ("dep_v", "v_over_V"), ("dep_vof", "water_fraction"), ("dep_cp", "Cp")) if f.get(k) is not None]
    return {"": (["z_m", "y_m", "x_m"] + [n for _k, n in names], _grid_rows([f["dep_z"], f["dep_y"], f["dep_x"]], [f[k] for k, _n in names]))}


def _propeller_flow(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    out: Dict[str, Table] = {}
    if f and f.get("pd_ua") is not None:
        names = [(k, n) for k, n in (("pd_ua", "u_axial_over_V"), ("pd_ur", "u_radial_over_V"), ("pd_ut", "u_tangential_over_V")) if f.get(k) is not None]
        out["disk"] = (["r_m", "theta_rad_from_top_clockwise_looking_forward"] + [n for _k, n in names], _grid_rows([f["pd_r"], f["pd_theta"]], [f[k] for k, _n in names]))
    if f and f.get("pp_u") is not None:
        names = [(k, n) for k, n in (("pp_u", "u_over_V"), ("pp_v", "v_over_V"), ("pp_w", "w_over_V"), ("pp_vof", "water_fraction")) if f.get(k) is not None]
        out["plane"] = (["z_m", "y_m"] + [n for _k, n in names], _grid_rows([f["pp_z"], f["pp_y"]], [f[k] for k, _n in names]))
    return out


def _boundary_layer(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    if not f or f.get("bl_u") is None or f.get("bl_s") is None:
        return {}
    s, u, x = np.asarray(f["bl_s"], dtype=float), np.asarray(f["bl_u"], dtype=float), np.asarray(f["bl_x"], dtype=float)
    st = np.repeat(np.arange(len(x)), s.shape[1])
    return {"": (["station", "x_m", "wall_distance_m", "u_over_V"], _cols(st, x[st], s.ravel(), u.ravel()))}


def _streamlines(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    if not f or f.get("sl_points") is None or f.get("sl_offsets") is None:
        return {}
    P = np.asarray(f["sl_points"], dtype=float)
    off = np.r_[np.asarray(f["sl_offsets"], dtype=int), len(P)]
    line = np.zeros(len(P))
    for i in range(len(off) - 1):
        line[off[i]:off[i + 1]] = i
    cols, head = [line, P[:, 0], P[:, 1], P[:, 2]], ["line", "x_m", "y_m", "z_m"]
    if f.get("sl_u") is not None and len(f["sl_u"]) == len(P):
        cols.append(f["sl_u"])
        head.append("u_over_V")
    return {"": (head, _cols(*cols))}


def _girth_cp(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    from .hull_maps import compute_girth_cp

    g = compute_girth_cp(d)
    if not g:
        return {}
    st = g["stations"]
    rows = [_cols(np.full(len(s["s"]), s["x_over_L"]), np.full(len(s["s"]), s["x"]), s["s"], s["s_over_S"], s["y"], s["z"], s["cp"]) for s in st]
    return {"": (["x_over_L", "x_m", "girth_m", "girth_over_wetted_girth", "y_m", "z_m", "Cp"], np.vstack(rows))}


def _separation(d: dict, f: Optional[dict]) -> Dict[str, Table]:
    from .hull_maps import compute_separation

    s = compute_separation(d)
    if not s:
        return {}
    c, w = s["centroid"], s["wet"]
    return {"": (["x_m", "y_m", "z_m", "Cfx", "side", "bottom", "reversed"],
                 _cols(c[w, 0], c[w, 1], c[w, 2], s["cfx"][w], s["side"][w], s["bottom"][w], s["reversed"][w]))}


SOURCES: Dict[str, Callable[[dict, Optional[dict]], Dict[str, Table]]] = {
    "girth_cp": _girth_cp, "separation_map": _separation, "hull_bottom": _hull_cp,
    "render_above": _free_surface, "render_hull": _hull_cp, "hull_cp": _hull_cp, "hull_friction": _hull_friction,
    "hull_yplus": _hull_yplus, "resistance_x": _resistance, "wave_plan": _free_surface, "wave_cuts": _wave_cuts,
    "flow_mid": _flow_mid, "wake_plane": _wake_plane, "sections_flow": _sections_flow, "centre_plane": _centre_plane, "depth_planes": _depth_planes, "propeller_flow": _propeller_flow,
    "boundary_layer": _boundary_layer, "render_streamlines": _streamlines,
}
# pictures drawn from the same data as another one: they name that picture's file instead of a copy of it
SHARED = {"render_above": "wave_plan", "render_hull": "hull_cp", "sections_vorticity": "sections_flow"}


def write_table(path: Path, table: Table) -> Optional[str]:
    head, rows = table
    if rows is None or not len(rows):
        return None
    tmp = path.with_name(path.name + ".tmp")
    np.savetxt(tmp, rows, delimiter=",", header=",".join(head), comments="", fmt="%.7g")
    tmp.replace(path)
    return path.name


def write_all(work, d: Optional[dict] = None, views: Optional[Dict[str, dict]] = None, log: Callable[[str], None] = print) -> Dict[str, List[str]]:
    """The CSV of every picture in post/views/ that was made; adds them to views.json and returns {view: [csv]}."""
    from . import cfd_views as cv

    work = Path(work)
    out = work / "post" / "views"
    vj = out / "views.json"
    if views is None:
        try:
            views = json.loads(vj.read_text(encoding="utf-8")) if vj.is_file() else {}
        except Exception:
            views = {}
    if d is None:
        d = cv.load(work)
    if d is None or not views:
        return {}
    f = None
    try:
        from . import flowfield

        f, _why = flowfield.load_current(work)
    except Exception:
        f = None
    files: Dict[str, List[str]] = {}                     # data source -> the CSV files written for it
    made: Dict[str, List[str]] = {}

    def written(src: str) -> List[str]:
        if src not in files:
            files[src] = []
            try:
                tables = SOURCES[src](d, f)
            except Exception as exc:
                log(f"the data of view {src} were not written ({type(exc).__name__}: {exc})")
                return files[src]
            for suffix, table in tables.items():
                nm = write_table(out / (f"{src}_{suffix}.csv" if suffix else f"{src}.csv"), table)
                if nm:
                    files[src].append(nm)
        return files[src]

    for key, entry in views.items():
        src = SHARED.get(key, key)
        if not isinstance(entry, dict) or not entry.get("png") or src not in SOURCES:
            continue
        names = written(src)
        if names:
            entry["csv"] = list(names)
            made[key] = list(names)
    try:
        vj.write_text(json.dumps(views, indent=1, default=float), encoding="utf-8")
    except OSError:
        pass
    if made:
        log(f"the data behind {len(made)} pictures written as CSV in post/views/")
    return made
