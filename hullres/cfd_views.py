"""
cfd_views.py — the CFD solution drawn on the geometry.

These are the views a resistance report gains most from: each one superimposes a result on the hull,
its waterline or its sections, so the numbers can be read against the shape that produced them.

    hull_cp         side view of the hull coloured by the pressure coefficient (hydrostatic head
                    removed), with the computed wave profile and the still waterline
    hull_friction   side view coloured by the local skin-friction coefficient tau_w / (1/2 rho V^2),
                    with limiting streamlines drawn from the wall-shear direction
    resistance_x    longitudinal distribution of the resistance (hydrodynamic pressure, friction,
                    total; N per metre and cumulative) over the sectional-area curve; the integrals
                    are checked against the forces Fluent reports
    wave_plan       plan view of the free-surface elevation with the hull waterline, the Kelvin wedge
                    (19.47 deg) and the positions of the wave cuts
    wave_cuts       longitudinal wave cuts z(x) at y/L = 0.1, 0.2, 0.3 with the hull extent and the
                    arrival of the Kelvin wedge
    flow_mid        horizontal plane at half draught: u/V contour, streamlines, hull section
    wake_plane      propeller plane: u/V contour over the plane with the hull section, the free surface
                    and the propeller disk
    render_above,   two 3-D renderings for the PDF (PyVista off screen, in a separate process): the free
    render_hull     surface around the hull seen from the bow quarter, and the hull coloured by C_p with
                    the computed waterline

Everything is read from the files the post stage writes (post/surfaces_3d.npz, wave_profile_hull.csv,
resistance_results.json, hydro/hull_params.json); a view whose data are missing is skipped with a
reason, so older run folders still get what they can.  The PNGs go to post/views/.

    python -m hullres.cfd_views runs/wigley_demo            # every view (PNG) of a run folder
    python -m hullres.cfd_views render runs/wigley_demo     # the two 3-D renderings only
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

KELVIN_DEG = 19.4712206                 # half angle of the Kelvin wedge, deep water
CUTS = (0.1, 0.2, 0.3)                  # wave-cut offsets y / L
NAVY, AMBER, RED, INK, GREY, LIGHT = "#1B365D", "#B45309", "#B91C1C", "#1F2937", "#6B7280", "#D1D5DB"
# blue (low) - white - red (high) for the interactive views (matplotlib's RdBu_r); Plotly's own "RdBu"
# already runs blue -> red and has a grey middle
DIVERGING = [[0.0, "#053061"], [0.1, "#2166AC"], [0.3, "#92C5DE"], [0.5, "#F7F7F7"], [0.7, "#F4A582"], [0.9, "#B2182B"], [1.0, "#67001F"]]
ORDER = ("render_above", "render_hull", "hull_cp", "hull_bottom", "hull_friction", "separation_map", "girth_cp", "hull_yplus", "resistance_x", "wave_plan",
         "wave_cuts", "flow_mid", "wake_plane",
         # the flow read back from the saved case and data (flowfield.py, flow_views.py)
         "sections_flow", "sections_vorticity", "centre_plane", "depth_planes", "propeller_flow", "boundary_layer", "render_streamlines",
         # scenes rendered by Fluent itself in the post stage (post_pyfluent.fluent_scenes)
         "fluent_hull_cp", "fluent_hull_shear", "fluent_centre_plane", "fluent_propeller_plane", "fluent_pathlines")
TITLES = {
    "render_above": "The free surface around the hull (3-D)",
    "render_hull": "Pressure coefficient on the hull (3-D)",
    "hull_cp": "Pressure coefficient on the hull with the computed wave profile",
    "hull_friction": "Skin friction on the hull with limiting streamlines",
    "hull_yplus": "Wall y+ on the hull",
    "resistance_x": "Where the resistance comes from: distribution along the hull",
    "wave_plan": "Wave pattern with the hull waterline, the Kelvin wedge and the wave cuts",
    "wave_cuts": "Longitudinal wave cuts",
    "flow_mid": "Flow around the hull at half draught",
    "wake_plane": "Axial velocity at the propeller plane with the hull section and the disk",
}
try:                                    # the flow views (flow_views.py) carry their own titles
    from .flow_views import TITLES as _FLOW_TITLES

    TITLES.update(_FLOW_TITLES)
except Exception:  # pragma: no cover
    pass
from .hull_maps import TITLES as _MAP_TITLES  # noqa: E402  (the girth Cp and the separation map)

TITLES.update(_MAP_TITLES)
TITLES.update({"fluent_hull_cp": "Pressure coefficient on the hull (rendered by Fluent)",
               "fluent_hull_shear": "Wall shear stress on the hull (rendered by Fluent)",
               "fluent_centre_plane": "Axial velocity on the centre plane (rendered by Fluent)",
               "fluent_propeller_plane": "Axial velocity at the propeller plane (rendered by Fluent)",
               "fluent_pathlines": "Pathlines round the hull (rendered by Fluent)"})


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def _json(p) -> Optional[dict]:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def load(work, results: Optional[dict] = None, params: Optional[dict] = None) -> Optional[dict]:
    """Everything the views need from a run folder (None when there is no surfaces_3d.npz)."""
    work = Path(work)
    post = work / "post"
    npz = post / "surfaces_3d.npz"
    if not npz.exists():
        return None
    with np.load(npz, allow_pickle=False) as z:
        d: Dict[str, Any] = {k: z[k] for k in z.files}
    try:
        d["meta"] = json.loads(str(d.pop("meta")))
    except Exception:
        d["meta"] = {}
    d["results"] = results if results is not None else (_json(post / "resistance_results.json") or {})
    d["params"] = params if params is not None else (_json(work / "hydro" / "hull_params.json") or {})
    prof = post / "wave_profile_hull.csv"
    if prof.exists():
        try:
            a = np.loadtxt(prof, delimiter=",", skiprows=1)
            if a.ndim == 2 and a.shape[1] >= 3 and len(a) > 2:
                d["profile"] = a
        except Exception:
            pass
    hyd = d["params"].get("hydrostatics") or d["results"].get("hydrostatics") or {}
    d["L"] = float(hyd.get("LWL") or d["meta"].get("L") or 1.0)
    d["T"] = float(hyd.get("T") or 0.06 * d["L"])
    x_mid = float(hyd.get("x_mid", 0.0) or 0.0)          # hull_params' hydrostatics are in the model frame: CFD x = model x - x_mid
    d["x_bow"] = float(hyd.get("x_bow", x_mid - 0.5 * d["L"])) - x_mid
    d["x_stern"] = float(hyd.get("x_stern", x_mid + 0.5 * d["L"])) - x_mid
    d["half"] = bool(d["meta"].get("half_model", (d["results"].get("symmetry") or {}).get("domain", "half") != "full"))
    sp = d["params"].get("speed") or d["results"].get("speed") or {}
    d["V"] = float(sp.get("V") or d["meta"].get("V") or 1.0)
    fl = d["params"].get("fluids") or d["results"].get("fluids") or {}
    d["rho"] = float((fl.get("water") or {}).get("rho") or d["meta"].get("rho") or 998.2)
    d["g"] = float(d["params"].get("gravity") or 9.81)
    d["q"] = 0.5 * d["rho"] * d["V"] ** 2
    sac = hyd.get("sac")
    d["sac"] = [[float(a) - x_mid, float(b)] for a, b in sac] if sac else None
    d["factor"] = float((d["results"].get("symmetry") or {}).get("force_factor") or (2.0 if d["half"] else 1.0))
    d["work"] = work
    # what the hull is (transom, bulb, flat bottom, beam): from the hydro stage, the export, or measured here
    feats = d["params"].get("features") or d["results"].get("features") or d["meta"].get("features") or {}
    if not feats:
        try:
            import trimesh

            from . import features as feat_mod

            stl = work / "hydro" / "hull_cfd_frame_full.stl"
            if stl.exists():
                feats = feat_mod.hull_features(trimesh.load(str(stl)), V=d["V"], half_model=d["half"])
        except Exception:
            feats = {}
    d["features"] = feats or {}
    d["B"] = float(hyd.get("BWL") or d["features"].get("B") or 0.1 * d["L"])
    return d


def transom_x(d: dict) -> Optional[float]:
    tr = (d.get("features") or {}).get("transom") or {}
    return float(tr["x"]) if tr.get("present") and tr.get("x") is not None else None


def cut_offsets(d: dict) -> Tuple[float, ...]:
    """Offsets y/L of the longitudinal wave cuts: the tank-standard 0.1, 0.2, 0.3 when they clear the hull,
    otherwise the half beam plus 0.05, 0.15 and 0.30 L (a beamy hull would be cut by y/L = 0.1)."""
    L = d["L"]
    hb = 0.5 * float(d.get("B") or 0.0) / L
    if CUTS[0] >= hb + 0.03:
        return CUTS
    return tuple(round(hb + c, 2) for c in (0.05, 0.15, 0.30))


def _cuts_text(d: dict) -> str:
    return ", ".join(f"{c:g}" for c in cut_offsets(d))


def length_text(d: dict, m: float, sig: int = 3, signed: bool = False) -> str:
    """A length with the unit that suits the hull: millimetres on a model, metres on a ship."""
    from . import units

    t = units.length(m, sig, d.get("L"))
    return ("+" + t) if signed and m is not None and float(m) > 0 else t


def skip(reason: str) -> Dict[str, str]:
    return {"skipped": reason}


# --------------------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------------------
def _tri_normals(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    nn = np.linalg.norm(n, axis=1)
    nn[nn == 0] = 1.0
    return n / nn[:, None]


def side_triangles(d: dict, min_ny: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
    """Hull vertices and the triangles a side view shows (the bottom and the deck are left out;
    a full hull shows its y >= 0 side)."""
    v = np.asarray(d["hull_vertices"], dtype=float)
    t = np.asarray(d["hull_triangles"], dtype=np.int64)
    keep = np.abs(_tri_normals(v, t)[:, 1]) >= min_ny
    if not d["half"]:
        keep &= v[t, 1].mean(axis=1) >= 0.0
    return v, t[keep]


def side_outline(v: np.ndarray, t: np.ndarray, nbins: int = 160) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lowest and highest point of the side view per x bin: the keel line and the top line."""
    used = np.unique(t)
    x, z = v[used, 0], v[used, 2]
    edges = np.linspace(x.min(), x.max(), nbins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, nbins - 1)
    xs, lo, hi = [], [], []
    for i in range(nbins):
        m = idx == i
        if m.any():
            xs.append(x[m].mean())
            lo.append(z[m].min())
            hi.append(z[m].max())
    return np.asarray(xs), np.asarray(lo), np.asarray(hi)


def _edges(d: dict) -> np.ndarray:
    e = d.get("hull_edges")
    if e is not None and len(e):
        return np.asarray(e, dtype=np.int64)
    t = np.asarray(d["hull_triangles"], dtype=np.int64)
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def section_points(d: dict, axis: int, value: float) -> np.ndarray:
    """Points where the hull mesh edges cross the plane coordinate[axis] = value."""
    v = np.asarray(d["hull_vertices"], dtype=float)
    e = _edges(d)
    a, b = v[e[:, 0]], v[e[:, 1]]
    xt = transom_x(d) if axis == 0 else None
    if xt is not None and abs(value - xt) < 2e-3 * d["L"]:
        value = xt - 2e-3 * d["L"]               # the transom face lies in this plane: the section just ahead of it
    da, db = a[:, axis] - value, b[:, axis] - value
    m = (da * db) < 0
    if not m.any():
        return np.zeros((0, 3))
    s = da[m] / (da[m] - db[m])
    return a[m] + s[:, None] * (b[m] - a[m])


def half_breadth(points_xy: np.ndarray, nbins: int = 140) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Largest |y| per x bin of a set of (x, y) points: a waterline or section half-breadth."""
    if points_xy is None or len(points_xy) < 4:
        return None
    x, y = points_xy[:, 0], np.abs(points_xy[:, 1])
    edges = np.linspace(x.min(), x.max(), nbins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, nbins - 1)
    xs, ys = [], []
    for i in range(nbins):
        m = idx == i
        if m.any():
            xs.append(x[m].mean())
            ys.append(y[m].max())
    if len(xs) < 3:
        return None
    return np.asarray(xs), np.asarray(ys)


def side_breadths(points: np.ndarray, nbins: int = 140, both: bool = False) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per bin of the first coordinate: (position, upper, lower) of the second coordinate of a set of
    points.  Half model (both=False): upper is the largest |value| and lower its mirror image; full
    domain (both=True): the largest and the smallest value, so a drifted or heeled hull keeps its
    shape."""
    if points is None or len(points) < 4:
        return None
    a, b = points[:, 0], points[:, 1]
    edges = np.linspace(a.min(), a.max(), nbins + 1)
    idx = np.clip(np.digitize(a, edges) - 1, 0, nbins - 1)
    xs, hi, lo = [], [], []
    for i in range(nbins):
        m = idx == i
        if not m.any():
            continue
        xs.append(a[m].mean())
        if both:
            hi.append(b[m].max())
            lo.append(b[m].min())
        else:
            w = np.abs(b[m]).max()
            hi.append(w)
            lo.append(-w)
    if len(xs) < 3:
        return None
    return np.asarray(xs), np.asarray(hi), np.asarray(lo)


def outline_from_sides(xs: np.ndarray, hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """Closed polygon of an outline given by its upper and lower sides."""
    return np.vstack([np.column_stack([xs, hi]), np.column_stack([xs[::-1], lo[::-1]]), [[xs[0], hi[0]]]])


def outline_polygon(xs: np.ndarray, ys: np.ndarray, both_sides: bool = True) -> np.ndarray:
    """Closed polygon of a half-breadth curve (mirrored to the other side when asked)."""
    if both_sides:
        return np.vstack([np.column_stack([xs, ys]), np.column_stack([xs[::-1], -ys[::-1]]), [[xs[0], ys[0]]]])
    return np.vstack([np.column_stack([xs, ys]), np.column_stack([xs[::-1], np.zeros_like(xs)]), [[xs[0], ys[0]]]])


def dynamic_waterline(d: dict, nbins: int = 160) -> Optional[np.ndarray]:
    """The computed waterline on the hull (iso-line water fraction 0.5), binned along x: rows
    (x, y_upper, y_lower, z); the lower side is the mirror image for a half model."""
    w = d.get("waterline_vertices")
    if w is None or len(w) < 6:
        return None
    w = np.asarray(w, dtype=float)
    edges = np.linspace(w[:, 0].min(), w[:, 0].max(), nbins + 1)
    idx = np.clip(np.digitize(w[:, 0], edges) - 1, 0, nbins - 1)
    rows = []
    for i in range(nbins):
        m = idx == i
        if not m.any():
            continue
        y = w[m, 1]
        # the outer envelope, not the mean: the points of a transom's water line (from the centre plane to the
        # corner) share the last bin with the side's, and their mean would chamfer the stern
        if d["half"]:
            hi = float(np.abs(y).max())
            lo = -hi
        else:
            yp, yn = y[y >= 0.0], y[y < 0.0]
            hi = float(yp.max()) if len(yp) else 0.0
            lo = float(yn.min()) if len(yn) else 0.0
        rows.append((float(w[m, 0].mean()), hi, lo, float(w[m, 2].mean())))
    return np.asarray(rows) if len(rows) > 3 else None


def waterline_polygon(d: dict) -> Optional[np.ndarray]:
    """Closed polygon of the hull at the free surface (both sides): the computed waterline when the
    export has it, else the hull section at z = 0."""
    dw = dynamic_waterline(d)
    if dw is not None:
        return outline_from_sides(dw[:, 0], dw[:, 1], dw[:, 2])
    pts = section_points(d, 2, 0.0)
    sb = side_breadths(pts[:, :2], both=not d["half"]) if len(pts) else None
    return outline_from_sides(*sb) if sb else None


def _inside(poly: Optional[np.ndarray], X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    if poly is None or len(poly) < 4:
        return np.zeros(X.shape, dtype=bool)
    from matplotlib.path import Path as MPath

    return MPath(poly).contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)


def _wet_vertices(d: dict) -> np.ndarray:
    v = np.asarray(d["hull_vertices"], dtype=float)
    vof = d.get("hull_vof")
    if vof is not None and len(vof) == len(v) and np.isfinite(vof).any():
        return np.nan_to_num(np.asarray(vof, dtype=float), nan=0.0) >= 0.5
    return v[:, 2] <= 0.0


def exaggeration(d: dict) -> float:
    """Vertical scale factor that keeps a side view of a slender hull readable."""
    depth = float(np.ptp(np.asarray(d["hull_vertices"])[:, 2])) or d["T"]
    return float(max(1.0, round((d["L"] / depth) / 4.0)))


def _sym_limit(a: np.ndarray, pct: float = 98.0, floor: float = 0.0) -> float:
    a = np.abs(np.asarray(a, dtype=float))
    a = a[np.isfinite(a)]
    return float(max(floor, np.percentile(a, pct))) if a.size else max(floor, 1.0)


def _nice(x: float) -> float:
    """x rounded up to a round number (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6 or 8 times a power of ten)."""
    if not (x > 0 and math.isfinite(x)):
        return 1.0
    e = math.floor(math.log10(x))
    for m in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if m * 10.0 ** e >= x * (1.0 - 1e-9):
            return m * 10.0 ** e
    return 10.0 ** (e + 1)


def _round_ticks(cb, lo: float, hi: float, n: int = 9) -> None:
    """Colour-bar ticks at n evenly spaced round values."""
    from matplotlib.ticker import FuncFormatter

    cb.set_ticks(np.linspace(lo, hi, n))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{round(v, 10) + 0.0:.3g}"))


def _fs_points(d: dict, mirror: bool = True) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    fv = d.get("fs_vertices")
    if fv is None or len(fv) < 50:
        return None
    fv = np.asarray(fv, dtype=float)
    pts, z = fv[:, :2], fv[:, 2]
    if mirror and d["half"]:
        off = np.abs(pts[:, 1]) > 1e-9 * d["L"]
        pts = np.vstack([pts, pts[off] * [1.0, -1.0]])
        z = np.r_[z, z[off]]
    return pts, z


def _interp(points: np.ndarray, values: np.ndarray):
    from scipy.interpolate import LinearNDInterpolator

    return LinearNDInterpolator(points, values)


# --------------------------------------------------------------------------------------
# computed quantities shared by the PNG and the Plotly views
# --------------------------------------------------------------------------------------
def compute_resistance(d: dict, nbins: int = 60) -> Optional[dict]:
    """Longitudinal distribution of the resistance from the face forces of the hull (full ship).

    The pressure part uses the hydrodynamic pressure p - rho g max(-z, 0), the still-water head taken
    off every face below the still waterline (wet or dry): the head pushes the forebody aft and the
    afterbody forward by far more than the resistance and integrates to zero along x over the hull
    below z = 0, so the distribution integrates to Fluent's pressure resistance; a dry face in a wave
    trough keeps its pressure deficit, which is part of the wave resistance.  The orientation of the face normals and the sign of the
    wall shear are taken from the totals Fluent reports, and the static-pressure and friction
    integrals are compared with them."""
    need = ("hull_face_centroid", "hull_face_area_vec", "hull_face_pressure")
    if any(d.get(k) is None for k in need):
        return None
    c = np.asarray(d["hull_face_centroid"], dtype=float)
    A = np.asarray(d["hull_face_area_vec"], dtype=float)
    p = np.nan_to_num(np.asarray(d["hull_face_pressure"], dtype=float), nan=0.0)
    fl = d["results"].get("fluent") or {}
    fp_ref = (fl.get("F_pressure_model") or [None])[0]
    fv_ref = (fl.get("F_viscous_model") or [None])[0]
    raw_p = float(np.sum(p * A[:, 0]))
    sgn = -1.0 if (fp_ref is not None and raw_p * float(fp_ref) < 0) else 1.0
    head = d["rho"] * d["g"] * np.clip(-c[:, 2], 0.0, None)
    fpx = sgn * (p - head) * A[:, 0]
    out: Dict[str, Any] = {"ratio_pressure": (sgn * raw_p / float(fp_ref)) if fp_ref else None}
    ffx = None
    wss = d.get("hull_face_wss")
    if wss is not None and len(wss) == len(c):
        tau = np.nan_to_num(np.asarray(wss, dtype=float), nan=0.0)
        am = np.linalg.norm(A, axis=1)
        raw_f = float(np.sum(tau[:, 0] * am))
        sf = -1.0 if (fv_ref is not None and raw_f * float(fv_ref) < 0) else 1.0
        ffx = sf * tau[:, 0] * am
        out["ratio_friction"] = (sf * raw_f / float(fv_ref)) if fv_ref else None
        out["wss_sign"] = sf
    xt = transom_x(d)
    if xt is not None:
        am0 = np.linalg.norm(A, axis=1)
        am0[am0 == 0] = 1.0
        on_tr = (np.abs(A[:, 0]) / am0 > 0.9) & (c[:, 0] > xt - 5e-3 * d["L"])
        if on_tr.any():
            tr_f = (d.get("features") or {}).get("transom") or {}
            out["transom"] = {"x": xt, "F_p": d["factor"] * float(np.sum(fpx[on_tr])), "faces": int(on_tr.sum()),
                              "regime": tr_f.get("regime"), "Fn_T": tr_f.get("Fn_T")}
            fpx = np.where(on_tr, 0.0, fpx)        # drawn as a bar at the stern; binned it would be a spike of the last bin
    x0, x1 = min(d["x_bow"], float(c[:, 0].min())), max(d["x_stern"], float(c[:, 0].max()))   # a bulb or an overhang has its own bins
    edges = np.linspace(x0, x1, nbins + 1)
    dx = (x1 - x0) / nbins
    idx = np.clip(np.digitize(c[:, 0], edges) - 1, 0, nbins - 1)
    k = d["factor"]
    dp = k * np.bincount(idx, weights=fpx, minlength=nbins) / dx
    df = k * np.bincount(idx, weights=ffx, minlength=nbins) / dx if ffx is not None else None
    xc = 0.5 * (edges[1:] + edges[:-1])
    out.update({"x": xc, "dp": dp, "df": df, "dt": dp + (df if df is not None else 0.0), "dx": dx,
                "cum_p": np.cumsum(dp) * dx, "cum_f": np.cumsum(df) * dx if df is not None else None,
                "R_p": float(np.sum(dp) * dx), "R_f": float(np.sum(df) * dx) if df is not None else None,
                "R_p_fluent": k * float(fp_ref) if fp_ref is not None else None, "R_f_fluent": k * float(fv_ref) if fv_ref is not None else None})
    out["cum_t"] = out["cum_p"] + (out["cum_f"] if out["cum_f"] is not None else 0.0)
    if out.get("transom"):
        out["R_p_hull"] = out["R_p"]               # without the transom; R_p is the whole pressure resistance
        out["R_p"] = out["R_p"] + out["transom"]["F_p"]
        tot = out["R_p"] + (out["R_f"] or 0.0)
        out["transom"]["share"] = out["transom"]["F_p"] / tot if tot else None
    return out


def _transom_sentence(r: dict) -> str:
    from . import units

    t = r.get("transom")
    if not t:
        return ""
    return (f" The transom adds {units.force(t['F_p'])} at the stern"
            + (f" ({100 * t['share']:.0f} % of the resistance)" if t.get("share") is not None else "")
            + ", the pressure deficit on its face, drawn as a bar because it acts at one station"
            + (f"; transom Froude number {t['Fn_T']:.2f}: {t['regime']}" if t.get("Fn_T") else "") + ".")


def compute_friction_lines(d: dict, nx: int = 140, nz: int = 36) -> Optional[dict]:
    """Wall-shear direction (x, z components) of the wetted side faces on a regular grid."""
    need = ("hull_face_centroid", "hull_face_area_vec", "hull_face_wss")
    if any(d.get(k) is None for k in need):
        return None
    c = np.asarray(d["hull_face_centroid"], dtype=float)
    A = np.asarray(d["hull_face_area_vec"], dtype=float)
    tau = np.nan_to_num(np.asarray(d["hull_face_wss"], dtype=float), nan=0.0)
    am = np.linalg.norm(A, axis=1)
    am[am == 0] = 1.0
    side = np.abs(A[:, 1] / am) >= 0.15
    vof = d.get("hull_face_vof")
    wet = (np.nan_to_num(np.asarray(vof, dtype=float), nan=0.0) >= 0.5) if vof is not None and len(vof) == len(c) else (c[:, 2] <= 0.0)
    if not d["half"]:
        side &= c[:, 1] >= 0.0
    sel = side & wet
    if sel.sum() < 20:
        return None
    res = compute_resistance(d) or {}
    sgn = float(res.get("wss_sign", 1.0))
    pts = c[sel][:, [0, 2]]
    gx = np.linspace(pts[:, 0].min(), pts[:, 0].max(), nx)
    gz = np.linspace(pts[:, 1].min(), pts[:, 1].max(), nz)
    GX, GZ = np.meshgrid(gx, gz)
    U = _interp(pts, sgn * tau[sel, 0])(GX, GZ)
    W = _interp(pts, sgn * tau[sel, 2])(GX, GZ)
    prof = d.get("profile")
    if prof is not None and len(prof) > 3:               # nothing above the computed wave profile (the dry hull)
        o = np.argsort(prof[:, 0])
        dry = GZ > np.interp(gx, prof[o, 0], prof[o, 2])[None, :]
        U[dry] = np.nan
        W[dry] = np.nan
    return {"x": gx, "z": gz, "U": U, "W": W}


def _streamline_segments(x: np.ndarray, y: np.ndarray, U: np.ndarray, V: np.ndarray, density=(2.0, 1.0)) -> List[np.ndarray]:
    """Streamlines (matplotlib's integrator) as polylines, for the Plotly views."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        s = ax.streamplot(x, y, U, V, density=density)
        segs = s.lines.get_segments()
    finally:
        plt.close(fig)
    # matplotlib stores each streamline as consecutive two-point segments: join them back up
    lines: List[np.ndarray] = []
    cur: List[np.ndarray] = []
    for sg in segs:
        sg = np.asarray(sg, dtype=float)
        if len(sg) < 2:
            continue
        if cur and np.allclose(cur[-1], sg[0]):
            cur.extend(sg[1:])
        else:
            if len(cur) > 1:
                lines.append(np.asarray(cur))
            cur = list(sg)
    if len(cur) > 1:
        lines.append(np.asarray(cur))
    return lines


def _polyline_xy(lines: List[np.ndarray]) -> Tuple[list, list]:
    xs: list = []
    ys: list = []
    for ln in lines:
        xs += ln[:, 0].tolist() + [None]
        ys += ln[:, 1].tolist() + [None]
    return xs, ys


def compute_wave_grid(d: dict, nx: int = 560) -> Optional[dict]:
    fp = _fs_points(d, mirror=True)
    if fp is None:
        return None
    pts, z = fp
    L = d["L"]
    x0 = max(float(pts[:, 0].min()), d["x_bow"] - 0.6 * L)
    x1 = float(pts[:, 0].max())
    y1 = min(float(np.abs(pts[:, 1]).max()), 0.9 * L)
    ny = int(np.clip(nx * 2 * y1 / max(x1 - x0, 1e-9), 120, 420))
    gx, gy = np.linspace(x0, x1, nx), np.linspace(-y1, y1, ny)
    GX, GY = np.meshgrid(gx, gy)
    it = _interp(pts, z)
    Z = it(GX, GY)
    poly = waterline_polygon(d)
    Z[_inside(poly, GX, GY)] = np.nan
    lim = _nice(_sym_limit(z, 99.5, floor=1e-6))
    return {"x": gx, "y": gy, "Z": Z, "lim": lim, "poly": poly, "interp": it, "x0": x0, "x1": x1, "y1": y1}


def compute_wave_cuts(d: dict, wg: Optional[dict] = None, n: int = 700) -> Optional[dict]:
    wg = wg or compute_wave_grid(d)
    if wg is None:
        return None
    L = d["L"]
    xs = np.linspace(wg["x0"], wg["x1"], n)
    cuts = {}
    for c in cut_offsets(d):
        if c * L > wg["y1"]:
            continue
        cuts[c] = wg["interp"](xs, np.full_like(xs, c * L))
    if not cuts:
        return None
    tk = math.tan(math.radians(KELVIN_DEG))
    return {"x": xs, "cuts": cuts, "kelvin_x": {c: d["x_bow"] + c * L / tk for c in cuts}}


def compute_flow_mid(d: dict, nx: int = 360, ny: int = 110) -> Optional[dict]:
    P = d.get("hplane_points")
    if P is None or d.get("hplane_u_over_v") is None or d.get("hplane_v_over_v") is None or len(P) < 50:
        return None
    P = np.asarray(P, dtype=float)
    u = np.asarray(d["hplane_u_over_v"], dtype=float)
    v = np.asarray(d["hplane_v_over_v"], dtype=float)
    keep = np.isfinite(u) & np.isfinite(v)
    if d.get("hplane_vof") is not None:
        keep &= np.nan_to_num(np.asarray(d["hplane_vof"], dtype=float), nan=1.0) >= 0.5
    P, u, v = P[keep], u[keep], v[keep]
    L = d["L"]
    zc = float(d["meta"].get("hplane_z", float(np.median(P[:, 2]))))
    x0 = max(float(P[:, 0].min()), d["x_bow"] - 0.35 * L)
    x1 = min(float(P[:, 0].max()), d["x_stern"] + 0.9 * L)
    ymax = min(float(np.abs(P[:, 1]).max()), 0.3 * L)
    gx = np.linspace(x0, x1, nx)
    gy = np.linspace(0.0 if d["half"] else -ymax, ymax, ny if d["half"] else 2 * ny)
    GX, GY = np.meshgrid(gx, gy)
    U = _interp(P[:, :2], u)(GX, GY)
    Vv = _interp(P[:, :2], v)(GX, GY)
    sec = section_points(d, 2, zc)
    sb = side_breadths(sec[:, :2], both=not d["half"]) if len(sec) else None
    poly = outline_from_sides(*sb) if sb else None
    if d["half"]:                                   # mirror the half plane about the centre plane
        gy = np.r_[-gy[::-1][:-1], gy]
        U = np.vstack([U[::-1][:-1], U])
        Vv = np.vstack([-Vv[::-1][:-1], Vv])
        GX, GY = np.meshgrid(gx, gy)
    inside = _inside(poly, GX, GY)
    U[inside] = np.nan
    Vv[inside] = np.nan
    a = _nice(_sym_limit(np.asarray(U) - 1.0, 99.0, floor=0.02))
    return {"x": gx, "y": gy, "U": U, "V": Vv, "poly": poly, "z": zc, "a": a}


def _disk(d: dict) -> Optional[dict]:
    dk = ((d["results"].get("nominal_wake") or {}).get("disk")) or (d["params"].get("propeller") or None)
    if not dk or dk.get("diameter") in (None, 0):
        return None
    return {"x": float(dk["x"]), "y": float(dk.get("y", 0.0) or 0.0), "z": float(dk["z"]), "D": float(dk["diameter"]),
            "hub": float(dk.get("hub_diameter") or 0.0)}


def compute_wake_plane(d: dict, n: int = 220) -> Optional[dict]:
    P = d.get("plane_points")
    if P is None or d.get("plane_u_over_v") is None or len(P) < 50:
        return None
    dk = _disk(d)
    if dk is None:
        return None
    P = np.asarray(P, dtype=float)
    u = np.asarray(d["plane_u_over_v"], dtype=float)
    vof = np.asarray(d["plane_vof"], dtype=float) if d.get("plane_vof") is not None and len(d["plane_vof"]) == len(P) else None
    D = dk["D"]
    ymax = min(abs(dk["y"]) + 1.8 * D, float(np.abs(P[:, 1]).max()))     # an off-centre (twin) disk stays in the window
    z0 = max(dk["z"] - 1.4 * D, float(P[:, 2].min()))
    z1 = min(dk["z"] + 1.4 * D, float(P[:, 2].max()))
    gy = np.linspace(0.0 if d["half"] else -ymax, ymax, n // 2 if d["half"] else n)
    gz = np.linspace(z0, z1, n)
    GY, GZ = np.meshgrid(gy, gz)
    U = _interp(P[:, 1:3], u)(GY, GZ)
    F = _interp(P[:, 1:3], vof)(GY, GZ) if vof is not None else None
    if d["half"]:
        gy = np.r_[-gy[::-1][:-1], gy]
        U = np.hstack([U[:, ::-1][:, :-1], U])
        F = np.hstack([F[:, ::-1][:, :-1], F]) if F is not None else None
    if F is not None:
        U = np.where(F >= 0.5, U, np.nan)          # air above the free surface stays blank
    sec = section_points(d, 0, dk["x"])
    poly = None
    if len(sec) > 3 and np.abs(sec[:, 1]).max() > 1e-3 * d["L"]:
        sb = side_breadths(np.column_stack([sec[:, 2], sec[:, 1]]), nbins=60, both=not d["half"])    # per height: the two sides
        if sb:
            zs, yh, yl = sb
            poly = np.vstack([np.column_stack([yh, zs]), np.column_stack([yl[::-1], zs[::-1]]), [[yh[0], zs[0]]]])
    if poly is not None:                           # the interpolation bridges the hull section: blank it
        GYm, GZm = np.meshgrid(gy, gz)
        U = np.where(_inside(poly, GYm, GZm), np.nan, U)
    return {"y": gy, "z": gz, "U": U, "F": F, "disk": dk, "poly": poly}


# --------------------------------------------------------------------------------------
# PNG views (PDF report, post/views/)
# --------------------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _title(ax, text: str) -> None:
    ax.set_title(text, color=NAVY, fontsize=12, loc="left", pad=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _save(fig, path: Path) -> str:
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return str(path)


def _dry_overlay(ax, d: dict, v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Grey for the hull above the computed free surface; returns the mask of the wet triangles."""
    from matplotlib.collections import PolyCollection

    twet = _wet_vertices(d)[t].all(axis=1)
    dry = t[~twet]
    if len(dry):
        ax.add_collection(PolyCollection(v[dry][:, :, [0, 2]], facecolors=LIGHT, edgecolors="none", linewidths=0,
                                         antialiased=False, label="dry hull"))
    return twet if twet.any() else np.ones(len(t), dtype=bool)


def _side_colour(ax, d: dict, v: np.ndarray, t: np.ndarray, xs: np.ndarray, hi: np.ndarray, values: np.ndarray, **kw):
    """Colour the side view by `values`; the hull above the computed free surface is covered grey
    (one polygon above the wave profile when the post stage wrote it, else the dry triangles)."""
    p = d.get("profile")
    if p is not None and len(p) > 3:
        tc = ax.tripcolor(v[:, 0], v[:, 2], t, values, shading="gouraud", zorder=1, **kw)
        used = np.unique(t)
        x0, x1 = float(v[used, 0].min()), float(v[used, 0].max())
        xe = np.r_[x0, xs, x1]
        he = np.r_[hi[0], hi, hi[-1]]
        o = np.argsort(p[:, 0])
        zt = np.minimum(np.interp(xe, p[o, 0], p[o, 2]), he)
        poly = np.vstack([np.column_stack([xe, zt]), np.column_stack([xe[::-1], he[::-1] + 1e-3 * d["T"]])])
        ax.fill(poly[:, 0], poly[:, 1], color=LIGHT, lw=0, zorder=2, label="dry hull")
        return tc
    twet = _dry_overlay(ax, d, v, t)
    return ax.tripcolor(v[:, 0], v[:, 2], t[twet], values, shading="gouraud", **kw)


def _side_frame(ax, d: dict, xs, lo, hi) -> None:
    ax.plot(xs, lo, color=INK, lw=0.9)
    ax.plot(xs, hi, color=INK, lw=0.9)
    ax.plot([xs[0], xs[0]], [lo[0], hi[0]], color=INK, lw=0.9)
    ax.plot([xs[-1], xs[-1]], [lo[-1], hi[-1]], color=INK, lw=0.9)
    ax.plot([d["x_bow"], d["x_stern"]], [0.0, 0.0], color=NAVY, lw=1.0, ls="--", label="still waterline")
    ax.text(xs[0], hi[0], " bow", color=INK, fontsize=8, va="bottom", ha="left")
    ax.text(xs[-1], hi[-1], "stern ", color=INK, fontsize=8, va="bottom", ha="right")


def _wave_line(ax, d: dict, color: str = "black") -> Optional[Tuple[float, float]]:
    p = d.get("profile")
    if p is None:
        return None
    ax.plot(p[:, 0], p[:, 2], color=color, lw=2.0, label="computed wave profile on the hull")
    i = int(np.argmax(p[:, 2]))
    ax.annotate(f"crest {length_text(d, p[i, 2], 3, signed=True)}", (p[i, 0], p[i, 2]), xytext=(14, 12), textcoords="offset points", fontsize=8,
                color=color, arrowprops=dict(arrowstyle="-", lw=0.7, color=color))
    return float(p[i, 0]), float(p[i, 2])


def _where(xl: float) -> str:
    """A position along the hull (x/L, bow -0.5) in words."""
    if xl <= -0.45:
        return "at the stem"
    if xl <= -0.30:
        return f"in the forebody (x/L = {xl:+.2f})"
    if xl >= 0.45:
        return "at the stern"
    if xl >= 0.30:
        return f"in the afterbody (x/L = {xl:+.2f})"
    return f"at x/L = {xl:+.2f}"


def png_hull_cp(d: dict, out: Path) -> dict:
    if d.get("hull_cp") is None:
        return skip("the export has no pressure coefficient on the hull")
    plt = _plt()
    v, t = side_triangles(d)
    if not len(t):
        return skip("no side faces in the hull export")
    xs, lo, hi = side_outline(v, t)
    ex = exaggeration(d)
    cp = np.nan_to_num(np.asarray(d["hull_cp"], dtype=float), nan=0.0)
    wet = _wet_vertices(d)
    m = _sym_limit(cp[wet] if wet.any() else cp, 98.0, floor=0.05)
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    tc = _side_colour(ax, d, v, t, xs, hi, cp, cmap="RdBu_r", vmin=-m, vmax=m)
    _side_frame(ax, d, xs, lo, hi)
    crest = _wave_line(ax, d)
    ax.set_aspect(ex)
    ax.set_xlabel("x [m]  (bow on the left, flow towards +x)")
    ax.set_ylabel("z [m]")
    cb = fig.colorbar(tc, ax=ax, orientation="horizontal", fraction=0.07, pad=0.2, aspect=55)
    cb.set_label("pressure coefficient  C_p = (p − ρ g·depth) / ½ρV²")
    _title(ax, TITLES["hull_cp"])
    ax.legend(loc="upper center", fontsize=8, ncol=4, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    path = _save(fig, out / "hull_cp.png")
    sel = wet if wet.any() else np.ones(len(cp), dtype=bool)
    i_max = int(np.argmax(np.where(sel, cp, -np.inf)))
    i_min = int(np.argmin(np.where(sel, cp, np.inf)))
    L = d["L"]
    cap = (f"Side view of the hull (vertical scale ×{ex:g}) coloured by the pressure coefficient with the hydrostatic head removed, so only the flow's "
           f"own pressure shows: on the wetted hull C_p reaches {cp[i_max]:+.2f} {_where(float(v[i_max, 0]) / L)} and {cp[i_min]:+.2f} "
           f"{_where(float(v[i_min, 0]) / L)}. The hull above the computed free surface is grey; the black line is the free surface on the hull, "
           "the dashed line the still waterline"
           + (f"; its highest crest stands {length_text(d, crest[1])} above it {_where(crest[0] / L)}." if crest else "."))
    return {"png": path, "title": TITLES["hull_cp"], "caption": cap, "cp_max": float(cp[i_max]), "cp_min": float(cp[i_min])}


def png_hull_friction(d: dict, out: Path) -> dict:
    if d.get("hull_wall_shear") is None:
        return skip("the export has no wall shear stress on the hull")
    plt = _plt()
    v, t = side_triangles(d)
    if not len(t):
        return skip("no side faces in the hull export")
    xs, lo, hi = side_outline(v, t)
    ex = exaggeration(d)
    cf = np.nan_to_num(np.asarray(d["hull_wall_shear"], dtype=float), nan=0.0) / d["q"]
    wet = _wet_vertices(d)
    vmax = float(np.percentile(cf[wet], 98)) if wet.any() else float(cf.max() or 1.0)
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    tc = _side_colour(ax, d, v, t, xs, hi, cf, cmap="viridis", vmin=0.0, vmax=max(vmax, 1e-9))
    fl = compute_friction_lines(d)
    if fl is not None:
        try:
            ax.streamplot(fl["x"], fl["z"], fl["U"], fl["W"], color="white", linewidth=0.7, density=(2.4, 0.9), arrowsize=0.7)
        except Exception:
            pass
    _side_frame(ax, d, xs, lo, hi)
    _wave_line(ax, d)
    ax.set_aspect(ex)
    ax.set_xlabel("x [m]  (bow on the left, flow towards +x)")
    ax.set_ylabel("z [m]")
    cb = fig.colorbar(tc, ax=ax, orientation="horizontal", fraction=0.07, pad=0.2, aspect=55)
    cb.set_label("local skin-friction coefficient  C_f = τ_w / ½ρV²")
    _title(ax, TITLES["hull_friction"])
    ax.legend(loc="upper center", fontsize=8, ncol=4, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    path = _save(fig, out / "hull_friction.png")
    sel = wet if wet.any() else np.ones(len(cf), dtype=bool)
    cfw, vw = cf[sel], v[sel]
    top = cfw >= np.percentile(cfw, 99.5)                               # where the highest values are, not one extreme vertex
    xt = vw[top, 0] / d["L"]
    parts = [_where(float(np.median(xt[m]))) for m in (xt < 0.0, xt >= 0.0) if m.any() and m.mean() >= 0.2]
    where_hi = " and ".join(parts) if parts else _where(float(np.median(xt)))
    lines = "The export has no wall-shear vectors, so no limiting streamlines are drawn."
    if fl is not None:
        ang = np.degrees(np.arctan2(fl["W"], fl["U"]))                  # + upwards, the flow running aft (+x)

        def mean_angle(mask) -> float:
            a = ang[:, mask]
            a = a[np.isfinite(a)]
            return float(a.mean()) if a.size else float("nan")

        def word(a: float) -> str:
            if not math.isfinite(a):
                return "not resolved"
            return f"drawn down ({a:+.1f}° on average)" if a < -1.0 else (f"drawn up ({a:+.1f}° on average)" if a > 1.0 else f"nearly level ({a:+.1f}°)")

        lines = (f"White lines follow the wall-shear direction (limiting streamlines): the near-wall flow is {word(mean_angle(fl['x'] < 0.0))} "
                 f"in the forebody and {word(mean_angle(fl['x'] >= 0.0))} in the afterbody.")
    cap = (f"Side view (vertical scale ×{ex:g}) coloured by the local skin-friction coefficient on the wetted hull; the dry hull above the computed free "
           f"surface is grey. C_f is highest {where_hi} ({float(np.percentile(cfw, 99.5)):.4f} at the 99.5th percentile); its median over the wetted "
           f"hull is {float(np.median(cfw)):.4f}. " + lines)
    return {"png": path, "title": TITLES["hull_friction"], "caption": cap}


def png_hull_yplus(d: dict, out: Path) -> dict:
    """The side view coloured by the y+ of the first cell (log scale), its mean printed in the picture."""
    if d.get("hull_yplus") is None:
        return skip("the export has no y+ on the hull")
    plt = _plt()
    from matplotlib.colors import LogNorm

    v, t = side_triangles(d)
    if not len(t):
        return skip("no side faces in the hull export")
    yp_all = np.asarray(d["hull_yplus"], dtype=float)
    good = np.isfinite(yp_all) & (yp_all > 0)
    wet = _wet_vertices(d) & good
    if not wet.any():
        return skip("no y+ on the wetted hull in the export")
    w = yp_all[wet]
    c0 = max(float(np.percentile(w, 1)), 1e-3)
    c1 = max(float(np.percentile(w, 99)), 1.01 * c0)
    yp = np.clip(np.where(good, yp_all, c0), c0, c1)
    st = (d["results"].get("yplus") or {}).get("stats") or {}
    mean = float(st.get("area_weighted_mean") or np.mean(w))
    xs, lo, hi = side_outline(v, t)
    ex = exaggeration(d)
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    tc = _side_colour(ax, d, v, t, xs, hi, yp, cmap="viridis", norm=LogNorm(vmin=c0, vmax=c1))
    _side_frame(ax, d, xs, lo, hi)
    _wave_line(ax, d)
    ax.set_aspect(ex)
    ax.set_xlabel("x [m]  (bow on the left, flow towards +x)")
    ax.set_ylabel("z [m]")
    ax.text(0.995, 0.04, f"mean y+ {mean:.1f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=10, color=INK,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=LIGHT))
    cb = fig.colorbar(tc, ax=ax, orientation="horizontal", fraction=0.07, pad=0.2, aspect=55)
    cb.set_label("y+ of the first cell (log scale)")
    from matplotlib.ticker import FuncFormatter, NullFormatter

    plain = FuncFormatter(lambda val, _pos: f"{val:g}")
    cb.ax.xaxis.set_major_formatter(plain)
    cb.ax.xaxis.set_minor_formatter(plain if c1 / c0 < 20.0 else NullFormatter())   # label the minor ticks inside one decade
    _title(ax, f"{TITLES['hull_yplus']}: mean {mean:.1f}")
    ax.legend(loc="upper center", fontsize=8, ncol=4, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    path = _save(fig, out / "hull_yplus.png")
    buffer = float(((w > 5.0) & (w < 30.0)).mean())
    band = st.get("band")
    cap = (f"Side view (vertical scale ×{ex:g}) coloured by the y+ of the first cell on the wetted hull; the dry hull above the computed "
           f"free surface is grey. The area-weighted mean is {mean:.1f}"
           + (f", {100 * float(st['fraction_in_band']):.0f} % of the wetted area is in the target band {band[0]:g} to {band[1]:g}"
              if band and st.get("fraction_in_band") is not None else "")
           + f"; {100 * buffer:.0f} % of the wetted mesh points lie in the buffer layer (5 < y+ < 30), where the wall treatment is "
           "least exact" + (": the prism layers should move y+ out of it." if buffer > 0.25 else "."))
    return {"png": path, "title": TITLES["hull_yplus"], "caption": cap, "mean": mean, "buffer_fraction": buffer}


def png_resistance(d: dict, out: Path) -> dict:
    r = compute_resistance(d)
    if r is None:
        return skip("the export has no face forces (re-run the post stage with this version)")
    plt = _plt()
    L = d["L"]
    xl = r["x"] / L
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12.5, 7.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.12})
    sac = d.get("sac")
    if sac:
        s = np.asarray(sac, dtype=float)
        if s.ndim == 2 and s.shape[1] == 2 and np.nanmax(s[:, 1]) > 0:
            bg = ax.twinx()
            bg.fill_between(s[:, 0] / L, s[:, 1] / np.nanmax(s[:, 1]), color=LIGHT, alpha=0.55, lw=0, label="sectional area curve")
            bg.set_ylim(0, 3.0)
            bg.axis("off")
            ax.set_zorder(bg.get_zorder() + 1)
            ax.patch.set_visible(False)
    ax.plot(xl, r["dp"], color=NAVY, lw=1.6, label="pressure (hydrodynamic)")
    if r["df"] is not None:
        ax.plot(xl, r["df"], color=AMBER, lw=1.6, label="friction")
    ax.plot(xl, r["dt"], color=RED, lw=2.2, label="total")
    if r.get("transom"):
        from . import units as _u

        t = r["transom"]
        ax2.bar([t["x"] / L], [t["F_p"]], width=0.012, bottom=[r["cum_t"][-1]], color=NAVY, alpha=0.85, label=f"transom {_u.force(t['F_p'])}")
        ax.axvline(t["x"] / L, color=NAVY, lw=1.0, ls=":")
    ax.axhline(0.0, color=GREY, lw=0.8)
    ax.set_ylabel("dR / dx  [N/m]")
    ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=3)
    _title(ax, TITLES["resistance_x"])
    ax2.plot(xl, r["cum_p"], color=NAVY, lw=1.4, ls="--", label=f"pressure {r['R_p']:.3f} N")
    if r["cum_f"] is not None:
        ax2.plot(xl, r["cum_f"], color=AMBER, lw=1.4, ls="--", label=f"friction {r['R_f']:.3f} N")
    ax2.plot(xl, r["cum_t"], color=RED, lw=2.0, label=f"total {r['cum_t'][-1]:.3f} N")
    ax2.axhline(0.0, color=GREY, lw=0.8)
    ax2.set_ylabel("R from the bow  [N]")
    ax2.set_xlabel("x / L  (bow −0.5, stern +0.5)")
    ax2.legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
    for a in (ax, ax2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(alpha=0.2)
    path = _save(fig, out / "resistance_x.png")
    chk = []
    if r.get("ratio_pressure") is not None:
        chk.append(f"the static-pressure integral of the faces reproduces Fluent's pressure force to {100 * abs(r['ratio_pressure'] - 1):.1f} %")
    if r.get("ratio_friction") is not None:
        chk.append(f"the wall-shear integral its viscous force to {100 * abs(r['ratio_friction'] - 1):.1f} %")
    cap = ("Resistance per metre of hull length for the whole ship, from the forces on every hull face: the hydrodynamic pressure (the still-water "
           "head removed), the friction and their sum, over the sectional-area curve (grey); below, the resistance accumulated from the bow. "
           f"The pressure part is {r['R_p']:.3f} N" + (f" and the friction {r['R_f']:.3f} N" if r.get("R_f") is not None else "")
           + (f" (Fluent: {r['R_p_fluent']:.3f} N and {r['R_f_fluent']:.3f} N)" if r.get("R_p_fluent") is not None and r.get("R_f_fluent") is not None else "")
           + ("; " + " and ".join(chk) if chk else "") + "." + _transom_sentence(r))
    return {"png": path, "title": TITLES["resistance_x"], "caption": cap, "R_p": r["R_p"], "R_f": r.get("R_f"), "transom": r.get("transom"),
            "ratio_pressure": r.get("ratio_pressure"), "ratio_friction": r.get("ratio_friction")}


def png_wave_plan(d: dict, out: Path, wg: Optional[dict] = None) -> dict:
    wg = wg or compute_wave_grid(d)
    if wg is None:
        return skip("the export has no free surface")
    plt = _plt()
    L, lim = d["L"], wg["lim"]
    fig, ax = plt.subplots(figsize=(12.5, 6.0))
    cfm = ax.contourf(wg["x"], wg["y"], wg["Z"], levels=np.linspace(-lim, lim, 41), cmap="RdBu_r", extend="both")
    if wg["poly"] is not None:
        ax.fill(wg["poly"][:, 0], wg["poly"][:, 1], color=LIGHT, ec=INK, lw=0.8, zorder=3)
    tk = math.tan(math.radians(KELVIN_DEG))
    xk = np.array([d["x_bow"], wg["x1"]])
    for s in (1.0, -1.0):
        ax.plot(xk, s * tk * (xk - d["x_bow"]), color=INK, lw=1.0, ls="-.", zorder=4, label="Kelvin wedge 19.47°" if s > 0 else None)
    for c in cut_offsets(d):
        if c * L <= wg["y1"]:
            ax.plot([wg["x0"], wg["x1"]], [c * L, c * L], color=INK, lw=0.8, ls=":", zorder=4)
            ax.text(wg["x1"], c * L, f" y/L = {c:g}", fontsize=7, va="center", ha="left", color=INK)
    ax.set_xlim(wg["x0"], wg["x1"])
    ax.set_ylim(-wg["y1"], wg["y1"])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    cb = fig.colorbar(cfm, ax=ax, fraction=0.03, pad=0.08)
    _round_ticks(cb, -lim, lim)
    cb.set_label("free-surface elevation z [m]")
    _title(ax, TITLES["wave_plan"])
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    path = _save(fig, out / "wave_plan.png")
    cap = ("Plan view of the free-surface elevation" + (", mirrored about the centre plane," if d["half"] else "")
           + " with the hull at its computed waterline (grey), the Kelvin wedge of 19.47° from the stem (dash-dot) and the three longitudinal "
           "wave cuts (dotted). Crests are red, troughs blue; the diverging and transverse waves stay inside the wedge.")
    return {"png": path, "title": TITLES["wave_plan"], "caption": cap}


def png_wave_cuts(d: dict, out: Path, wg: Optional[dict] = None) -> dict:
    wc = compute_wave_cuts(d, wg)
    if wc is None:
        return skip("the export has no free surface wide enough for the wave cuts")
    plt = _plt()
    L = d["L"]
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    ax.axvspan(d["x_bow"] / L, d["x_stern"] / L, color=LIGHT, alpha=0.6, lw=0, label="hull")
    cols = [NAVY, AMBER, RED]
    for i, (c, z) in enumerate(wc["cuts"].items()):
        ax.plot(wc["x"] / L, 1e3 * z / L, color=cols[i % 3], lw=1.6, label=f"y/L = {c:g}")
        xk = wc["kelvin_x"][c]
        zk = np.interp(xk, wc["x"], np.nan_to_num(z))
        ax.plot([xk / L], [1e3 * zk / L], marker="v", color=cols[i % 3], ms=7, ls="none")
    ax.axhline(0.0, color=GREY, lw=0.8)
    ax.set_xlabel("x / L  (bow −0.5, stern +0.5)")
    ax.set_ylabel("10³ · z / L")
    ax.grid(alpha=0.2)
    _title(ax, TITLES["wave_cuts"])
    ax.legend(loc="lower left", fontsize=8, frameon=False, ncol=2)
    path = _save(fig, out / "wave_cuts.png")
    cap = (f"Free-surface elevation along three lines parallel to the centre plane (y/L = {_cuts_text(d)}), the wave cuts a towing "
           "tank measures" + ("" if cut_offsets(d) == CUTS else ", placed outside this hull's beam")
           + ". The grey band is the hull; the triangles mark where the Kelvin wedge from the stem reaches each cut.")
    return {"png": path, "title": TITLES["wave_cuts"], "caption": cap}


def png_flow_mid(d: dict, out: Path) -> dict:
    fm = compute_flow_mid(d)
    if fm is None:
        return skip("the export has no mid-draught plane (re-run the post stage with this version)")
    plt = _plt()
    a = fm["a"]
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    cfm = ax.contourf(fm["x"], fm["y"], fm["U"], levels=np.linspace(1 - a, 1 + a, 33), cmap="RdBu_r", extend="both")
    try:
        ax.streamplot(fm["x"], fm["y"], fm["U"], fm["V"], color=INK, linewidth=0.55, density=(3.2, 1.0), arrowstyle="-")
    except Exception:
        pass
    if fm["poly"] is not None:
        ax.fill(fm["poly"][:, 0], fm["poly"][:, 1], color=LIGHT, ec=INK, lw=0.8, zorder=3)
    ax.set_aspect("equal")
    ax.set_xlim(fm["x"][0], fm["x"][-1])
    ax.set_ylim(fm["y"][0], fm["y"][-1])
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    cb = fig.colorbar(cfm, ax=ax, fraction=0.03, pad=0.02)
    _round_ticks(cb, 1 - a, 1 + a)
    cb.set_label("u / V")
    _title(ax, TITLES["flow_mid"])
    path = _save(fig, out / "flow_mid.png")
    X = np.meshgrid(fm["x"], fm["y"])[0]
    U = np.asarray(fm["U"], dtype=float)

    def lowest(mask) -> float:
        u = U[mask]
        u = u[np.isfinite(u)]
        return float(u.min()) if u.size else float("nan")

    stag = lowest(X <= d["x_bow"] + 0.02 * d["L"])                       # ahead of and at the stem
    wake = lowest(X >= d["x_stern"])                                     # behind the stern
    umax = float(np.nanmax(U)) if np.isfinite(U).any() else float("nan")
    bits = []
    if math.isfinite(stag):
        bits.append(f"u/V falls to {stag:.2f} ahead of the stem")
    if math.isfinite(umax):
        bits.append(f"reaches {umax:.2f} beside the hull")
    if math.isfinite(wake):
        bits.append(f"is as low as {wake:.2f} in the wake behind the stern")
    cap = (f"Horizontal plane at z = {fm['z']:+.3f} m (half the draught) coloured by the axial velocity u/V, with streamlines and the hull section "
           "(grey)" + (": " + ", ".join(bits) + "." if bits else "."))
    return {"png": path, "title": TITLES["flow_mid"], "caption": cap}


def png_wake_plane(d: dict, out: Path) -> dict:
    wp = compute_wake_plane(d)
    if wp is None:
        return skip("no propeller plane in this run")
    plt = _plt()
    from matplotlib.patches import Circle

    dk = wp["disk"]
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    cfm = ax.contourf(wp["y"], wp["z"], wp["U"], levels=np.linspace(0.0, 1.1, 23), cmap="viridis", extend="both")
    cs = ax.contour(wp["y"], wp["z"], wp["U"], levels=[0.4, 0.6, 0.8, 0.9, 1.0], colors="white", linewidths=0.6)
    ax.clabel(cs, fmt="%.1f", fontsize=7)
    if wp["F"] is not None:
        ax.contour(wp["y"], wp["z"], wp["F"], levels=[0.5], colors=NAVY, linewidths=1.6)
    if wp["poly"] is not None:
        ax.fill(wp["poly"][:, 0], wp["poly"][:, 1], color=LIGHT, ec=INK, lw=0.8, zorder=3)
    for yc in ([dk["y"], -dk["y"]] if abs(dk["y"]) > 1e-9 else [dk["y"]]):          # a twin pair: both disks
        ax.add_patch(Circle((yc, dk["z"]), dk["D"] / 2, fill=False, ec="white", lw=1.6, ls="--", zorder=4))
        if dk["hub"]:
            ax.add_patch(Circle((yc, dk["z"]), dk["hub"] / 2, fill=False, ec="white", lw=1.0, zorder=4))
    ax.set_aspect("equal")
    ax.set_xlabel("y [m]  (looking forward)")
    ax.set_ylabel("z [m]")
    cb = fig.colorbar(cfm, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("u / V")
    _title(ax, TITLES["wake_plane"])
    path = _save(fig, out / "wake_plane.png")
    cap = (f"Axial velocity ratio u/V on the plane x = {dk['x']:.3f} m, looking forward, with the propeller disk (D = {dk['D']:.3f} m, dashed) and "
           "its hub" + (", the hull section (grey)" if wp["poly"] is not None else "") + " and the free surface (blue line). The contours show how "
           "far the hull's boundary layer reaches into the disk.")
    return {"png": path, "title": TITLES["wake_plane"], "caption": cap}


# --------------------------------------------------------------------------------------
# 3-D renderings (PyVista off screen; run in a separate process)
# --------------------------------------------------------------------------------------
def _poly_mesh(pv, verts: np.ndarray, tris: np.ndarray):
    faces = np.hstack([np.full((len(tris), 1), 3, dtype=np.int64), np.asarray(tris, dtype=np.int64)]).ravel()
    return pv.PolyData(np.asarray(verts, dtype=float), faces, deep=True)


def _outward(verts: np.ndarray, tris: np.ndarray, axis: int) -> np.ndarray:
    """Re-wind the triangles when their normals point the wrong way on average: axis 1 = away from
    the centre plane (hull), axis 2 = up (free surface).  The orientation is taken from the data, not
    assumed: on the Wigley case Fluent's hull faces point out of the hull, into the fluid."""
    n = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    if axis == 1:
        score = float(np.sum(n[:, 1] * np.sign(verts[tris].mean(axis=1)[:, 1])))
    else:
        score = float(np.sum(n[:, 2]))
    return tris[:, ::-1].copy() if score < 0 else tris


def _mirror_y(verts: np.ndarray, tris: np.ndarray, *arrays: np.ndarray):
    """A half model and its mirror image about y = 0; the mirror's triangles are re-wound so that
    the normals stay outward (even lighting on both sides)."""
    n = len(verts)
    v2 = np.vstack([verts, verts * np.array([1.0, -1.0, 1.0])])
    t2 = np.vstack([tris, tris[:, ::-1] + n])
    return v2, t2, [np.concatenate([a, a]) for a in arrays]


def render_3d(work) -> Dict[str, dict]:
    """The two 3-D renderings (needs an OpenGL context; call through render_subprocess)."""
    import pyvista as pv

    pv.OFF_SCREEN = True
    work = Path(work)
    d = load(work)
    if d is None:
        return {"render_above": skip("no surfaces_3d.npz"), "render_hull": skip("no surfaces_3d.npz")}
    out = work / "post" / "views"
    out.mkdir(parents=True, exist_ok=True)
    L, T = d["L"], d["T"]
    views: Dict[str, dict] = {}
    hv = np.asarray(d["hull_vertices"], dtype=float)
    ht = np.asarray(d["hull_triangles"], dtype=np.int64)
    cp = None
    if d.get("hull_cp") is not None:                    # C_p on the wetted hull; the dry hull is drawn grey
        cp = np.where(_wet_vertices(d), np.nan_to_num(np.asarray(d["hull_cp"], dtype=float), nan=0.0), np.nan)
    ht = _outward(hv, ht, 1)
    if d["half"]:
        hv, ht, extra = _mirror_y(hv, ht, *([cp] if cp is not None else []))
        cp = extra[0] if cp is not None else None
    hull = _poly_mesh(pv, hv, ht)
    if cp is not None:
        hull.point_data["Cp"] = cp
    fs = None
    if d.get("fs_vertices") is not None:
        fv = np.asarray(d["fs_vertices"], dtype=float)
        ft = np.asarray(d["fs_triangles"], dtype=np.int64) if d.get("fs_triangles") is not None else None
        if ft is not None and len(ft):
            ft = _outward(fv, ft, 2)
            if d["half"]:
                fv, ft, _ = _mirror_y(fv, ft)
            fs = _poly_mesh(pv, fv, ft)
        else:
            fs = pv.PolyData(np.vstack([fv, fv * [1.0, -1.0, 1.0]]) if d["half"] else fv, deep=True).delaunay_2d()
        fs.point_data["elevation"] = np.asarray(fs.points)[:, 2]
    bar = dict(color="black", vertical=False, position_x=0.3, position_y=0.04, width=0.4, height=0.05, title_font_size=18, label_font_size=14)
    # 1) the free surface around the hull from the bow quarter, about 35 deg above the water (vertical scale exaggerated)
    if fs is not None:
        zs = 3.0
        lim = _nice(_sym_limit(np.asarray(fs.point_data["elevation"]), 99.5, floor=1e-6))
        pl = pv.Plotter(off_screen=True, window_size=(1800, 1000))
        pl.set_background("white")
        pl.add_mesh(fs, scalars="elevation", cmap="RdBu_r", clim=[-lim, lim], smooth_shading=True,
                    scalar_bar_args=dict(bar, title="free-surface elevation [m]", fmt="%.3f"))
        pl.add_mesh(hull, color="#C8D2E0", smooth_shading=True, specular=0.3, ambient=0.3, show_scalar_bar=False)
        pl.set_scale(zscale=zs)
        pl.camera_position = [(-1.13 * L, -1.37 * L, 1.49 * L), (0.5 * L, 0.0, 0.0), (0.0, 0.0, 1.0)]
        pl.camera.zoom(1.05)
        p = out / "render_above.png"
        pl.screenshot(str(p))
        pl.close()
        views["render_above"] = {"png": str(p), "title": TITLES["render_above"],
                                 "caption": f"The free surface around the hull from the bow quarter (vertical scale ×{zs:g}), coloured by its elevation"
                                            + (", the computed half mirrored about the centre plane." if d["half"] else ".")}
    else:
        views["render_above"] = skip("the export has no free surface")
    # 2) the hull coloured by C_p with the computed waterline, from the bow quarter below the free surface
    if cp is not None:
        wet = cp[np.isfinite(cp)]
        m = _sym_limit(wet, 98.0, floor=0.05)
        pl = pv.Plotter(off_screen=True, window_size=(1800, 900))
        pl.set_background("white")
        pl.add_mesh(hull, scalars="Cp", cmap="RdBu_r", clim=[-m, m], smooth_shading=True, nan_color="#D5D9E0", ambient=0.2,
                    scalar_bar_args=dict(bar, title="pressure coefficient Cp", fmt="%.2f"))
        dw = dynamic_waterline(d)
        if dw is not None:                              # the side facing the camera (-y)
            pts = np.column_stack([dw[:, 0], dw[:, 2], dw[:, 3]])     # the lower side (y < 0) faces the camera
            pl.add_mesh(pv.Spline(pts, max(50, 2 * len(pts))).tube(radius=0.0012 * L), color="black")
        pl.set_scale(zscale=2.0)
        pl.camera_position = [(-0.62 * L, -1.3 * L, -0.4 * L), (0.04 * L, 0.0, -0.3 * T), (0.0, 0.0, 1.0)]
        pl.camera.zoom(1.12)
        p = out / "render_hull.png"
        pl.screenshot(str(p))
        pl.close()
        views["render_hull"] = {"png": str(p), "title": TITLES["render_hull"],
                                "caption": "The hull from the bow quarter below the free surface (vertical scale ×2), coloured by the pressure coefficient "
                                           "on the wetted surface (the dry hull is grey)" + (", with the computed waterline (black)" if dw is not None else "")
                                           + "."}
    else:
        views["render_hull"] = skip("the export has no pressure coefficient on the hull")
    # 3) streamlines from the saved flow field (flowfield.npz), when it was read
    try:
        from . import flow_views, flowfield

        ff, why = flowfield.load_current(work)
        views["render_streamlines"] = flow_views.render_streamlines(work, d, ff) if ff is not None else skip(why)
    except Exception as exc:
        views["render_streamlines"] = skip(f"failed: {type(exc).__name__}: {exc}")
    return views


def render_subprocess(work, log: Callable[[str], None] = print, timeout: int = 300) -> Dict[str, dict]:
    """Run render_3d in a separate Python process: an OpenGL problem cannot take the run down, and a
    GUI-launched run does not render from its worker thread."""
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("PYTHONUTF8", "1")
    try:
        res = subprocess.run([sys.executable, "-m", "hullres.cfd_views", "render", str(Path(work).resolve())], cwd=str(root), env=env,
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except Exception as exc:
        log(f"3-D renderings skipped: {exc}")
        return {"render_above": skip(str(exc)), "render_hull": skip(str(exc)), "render_streamlines": skip(str(exc))}
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    msg = (res.stderr or res.stdout or "no output").strip().splitlines()[-1:] or ["no output"]
    log(f"3-D renderings skipped: {msg[0][:200]}")
    return {"render_above": skip(msg[0][:200]), "render_hull": skip(msg[0][:200]), "render_streamlines": skip(msg[0][:200])}


# --------------------------------------------------------------------------------------
# all views of a run folder
# --------------------------------------------------------------------------------------
def make_all(work, results: Optional[dict] = None, params: Optional[dict] = None, log: Callable[[str], None] = print, render: bool = True) -> Dict[str, dict]:
    """Every PNG view of a run folder (post/views/), plus the 3-D renderings when asked; returns
    {view: {png, title, caption, ...} | {skipped: reason}} and writes it to post/views/views.json."""
    d = load(work, results, params)
    if d is None:
        return {}
    out = Path(work) / "post" / "views"
    out.mkdir(parents=True, exist_ok=True)
    views: Dict[str, dict] = {}
    if render:
        views.update(render_subprocess(work, log))
    wg = None
    try:
        wg = compute_wave_grid(d)
    except Exception as exc:
        log(f"wave grid failed: {exc}")
    from . import hull_maps

    jobs = (("hull_cp", lambda: png_hull_cp(d, out)), ("hull_friction", lambda: png_hull_friction(d, out)),
            ("separation_map", lambda: hull_maps.png_separation(d, out)), ("girth_cp", lambda: hull_maps.png_girth_cp(d, out)),
            ("hull_bottom", lambda: hull_maps.png_hull_bottom(d, out)),
            ("hull_yplus", lambda: png_hull_yplus(d, out)),
            ("resistance_x", lambda: png_resistance(d, out)), ("wave_plan", lambda: png_wave_plan(d, out, wg)),
            ("wave_cuts", lambda: png_wave_cuts(d, out, wg)), ("flow_mid", lambda: png_flow_mid(d, out)), ("wake_plane", lambda: png_wake_plane(d, out)))
    for key, job in jobs:
        try:
            views[key] = job()
        except Exception as exc:
            views[key] = skip(f"failed: {type(exc).__name__}: {exc}")
    for key, e in (((d.get("results") or {}).get("fluent_scenes")) or {}).items():   # the scenes Fluent rendered in the post stage
        if isinstance(e, dict) and e.get("png") and Path(e["png"]).is_file():
            views[key] = dict(e)
    try:                                                 # the flow around the hull, from the saved case and data
        from . import flow_views

        views.update(flow_views.make(work, d, out, log))
    except Exception as exc:
        log(f"flow views failed: {exc}")
    made = [k for k in ORDER if (views.get(k) or {}).get("png")]
    skipped = {k: v["skipped"] for k, v in views.items() if v.get("skipped")}
    log(f"views on the geometry: {', '.join(made) or 'none'}" + (f"; skipped {', '.join(f'{k} ({r})' for k, r in skipped.items())}" if skipped else ""))
    (out / "views.json").write_text(json.dumps(views, indent=1, default=float), encoding="utf-8")
    try:                                                 # the numbers behind every picture, as CSV next to it
        from . import scene_data

        scene_data.write_all(work, d, views, log)
    except Exception as exc:
        log(f"the data behind the pictures were not written: {exc}")
    return views


def available(work) -> Dict[str, dict]:
    """The views a run folder already has (post/views/views.json), with the PNGs that exist."""
    v = _json(Path(work) / "post" / "views" / "views.json") or {}
    out = {}
    for k, e in v.items():
        if isinstance(e, dict) and e.get("png"):
            p = Path(e["png"])
            if not p.is_file():
                p = Path(work) / "post" / "views" / Path(e["png"]).name
            if p.is_file():
                out[k] = dict(e, png=str(p))
    return out


# --------------------------------------------------------------------------------------
# Plotly views (interactive HTML report)
# --------------------------------------------------------------------------------------
def _r(a, nd: int = 4) -> list:
    out = []
    for x in np.asarray(a, dtype=float).ravel().tolist():
        out.append(None if (x is None or not math.isfinite(x)) else float(f"{x:.{nd}g}"))
    return out


def _grid(Z: np.ndarray, nd: int = 4) -> list:
    return [_r(row, nd) for row in np.asarray(Z, dtype=float)]


def _line(name, x, y, color, width=1.6, dash=None, hover=None, **kw) -> dict:
    tr = {"type": "scatter", "mode": "lines", "name": name, "x": _r(x, 6), "y": _r(y, 6),
          "line": {"color": color, "width": width, **({"dash": dash} if dash else {})}, "hovertemplate": hover or "%{y:.4g}<extra>" + name + "</extra>"}
    tr.update(kw)
    return tr


def _side_overlays(d: dict, v, t) -> List[dict]:
    xs, lo, hi = side_outline(v, t)
    ol_x = list(xs) + [xs[-1]] + list(xs[::-1]) + [xs[0], xs[0]]
    ol_z = list(hi) + [lo[-1]] + list(lo[::-1]) + [lo[0], hi[0]]
    tr = [_line("hull outline", ol_x, ol_z, INK, 1.0, hover="<extra></extra>", hoverinfo="skip", showlegend=False),
          _line("still waterline", [d["x_bow"], d["x_stern"]], [0, 0], NAVY, 1.2, dash="dash", hoverinfo="skip")]
    p = d.get("profile")
    if p is not None:
        tr.append(_line("computed wave profile", p[:, 0], p[:, 2], "black", 2.4, hover="x %{x:.3f} m<br>wave %{y:+.4f} m<extra>wave on the hull</extra>"))
    return tr


def _dry_polygon(d: dict, v, t) -> Optional[Tuple[list, list]]:
    """Closed outline of the hull side above the computed wave profile (the dry hull), or None."""
    p = d.get("profile")
    if p is None or len(p) < 4:
        return None
    xs, lo, hi = side_outline(v, t)
    used = np.unique(t)
    xe = np.r_[float(v[used, 0].min()), xs, float(v[used, 0].max())]
    he = np.r_[hi[0], hi, hi[-1]] + 1e-3 * d["T"]
    o = np.argsort(p[:, 0])
    zt = np.minimum(np.interp(xe, p[o, 0], p[o, 2]), he)
    return _r(np.r_[xe, xe[::-1], xe[:1]], 6), _r(np.r_[zt, he[::-1], zt[:1]], 6)


def _dry_trace(d: dict, v, t) -> List[dict]:
    poly = _dry_polygon(d, v, t)
    if poly is None:
        return []
    return [{"type": "scatter", "mode": "lines", "name": "dry hull", "x": poly[0], "y": poly[1], "fill": "toself", "fillcolor": LIGHT,
             "line": {"width": 0}, "hoverinfo": "skip"}]


def _side_grid(d: dict, values: np.ndarray, v, t, nx: int = 420, nz: int = 96):
    used = np.unique(t)
    xs, lo, hi = side_outline(v, t)
    gx = np.linspace(v[used, 0].min(), v[used, 0].max(), nx)
    gz = np.linspace(v[used, 2].min(), v[used, 2].max(), nz)
    GX, GZ = np.meshgrid(gx, gz)
    Z = _interp(v[used][:, [0, 2]], np.asarray(values, dtype=float)[used])(GX, GZ)
    out = (GZ > np.interp(GX, xs, hi) + 1e-9) | (GZ < np.interp(GX, xs, lo) - 1e-9)
    Z[out] = np.nan
    return gx, gz, Z


def pl_hull_cp(d: dict, layout) -> Optional[dict]:
    if d.get("hull_cp") is None:
        return None
    v, t = side_triangles(d)
    cp = np.nan_to_num(np.asarray(d["hull_cp"], dtype=float), nan=0.0)
    wet = _wet_vertices(d)
    m = _sym_limit(cp[wet] if wet.any() else cp, 98.0, floor=0.05)
    gx, gz, Z = _side_grid(d, cp, v, t)
    ex = exaggeration(d)
    data = [{"type": "heatmap", "name": "C_p", "x": _r(gx, 6), "y": _r(gz, 6), "z": _grid(Z), "colorscale": DIVERGING, "zmin": -m, "zmax": m,
             "zsmooth": "best", "hoverongaps": False, "colorbar": {"title": {"text": "C_p"}, "thickness": 14},
             "hovertemplate": "x %{x:.3f} m<br>z %{y:.3f} m<br>C_p %{z:.3f}<extra></extra>"}] + _dry_trace(d, v, t) + _side_overlays(d, v, t)
    lay = layout(TITLES["hull_cp"], "x [m]  (bow on the left)", "z [m]", 430, hovermode="closest",
                 yaxis={"scaleanchor": "x", "scaleratio": ex}, legend={"orientation": "h", "y": -0.25, "x": 0.0, "xanchor": "left", "yanchor": "top"})
    return {"id": "fig_view_hull_cp", "key": "hull_cp", "title": TITLES["hull_cp"], "data": data, "layout": lay,
            "caption": f"Hover for C_p anywhere on the hull side (vertical scale ×{ex:g}); the black line is the computed free surface on the hull."}


def pl_hull_friction(d: dict, layout) -> Optional[dict]:
    if d.get("hull_wall_shear") is None:
        return None
    v, t = side_triangles(d)
    cf = np.nan_to_num(np.asarray(d["hull_wall_shear"], dtype=float), nan=0.0) / d["q"]
    wet = _wet_vertices(d)
    vals = cf if d.get("profile") is not None else np.where(wet, cf, np.nan)
    gx, gz, Z = _side_grid(d, vals, v, t)
    vmax = float(np.nanpercentile(cf[wet], 98)) if wet.any() else float(np.nanmax(cf))
    ex = exaggeration(d)
    data = [{"type": "heatmap", "name": "C_f", "x": _r(gx, 6), "y": _r(gz, 6), "z": _grid(Z, 4), "colorscale": "Viridis", "zmin": 0.0, "zmax": vmax,
             "zsmooth": "best", "hoverongaps": False, "colorbar": {"title": {"text": "local C_f"}, "thickness": 14},
             "hovertemplate": "x %{x:.3f} m<br>z %{y:.3f} m<br>C_f %{z:.5f}<extra></extra>"}]
    fl = compute_friction_lines(d)
    if fl is not None:
        try:
            xs, ys = _polyline_xy(_streamline_segments(fl["x"], fl["z"], fl["U"], fl["W"], density=(2.4, 0.9)))
            data.append({"type": "scatter", "mode": "lines", "name": "limiting streamlines", "x": _r(xs, 5), "y": _r(ys, 5),
                         "line": {"color": "white", "width": 1.0}, "hoverinfo": "skip"})
        except Exception:
            pass
    data += _dry_trace(d, v, t) + _side_overlays(d, v, t)
    lay = layout(TITLES["hull_friction"], "x [m]  (bow on the left)", "z [m]", 430, hovermode="closest",
                 yaxis={"scaleanchor": "x", "scaleratio": ex}, legend={"orientation": "h", "y": -0.25, "x": 0.0, "xanchor": "left", "yanchor": "top"})
    return {"id": "fig_view_hull_friction", "key": "hull_friction", "title": TITLES["hull_friction"], "data": data, "layout": lay,
            "caption": "Local skin-friction coefficient on the wetted hull; the white lines follow the wall-shear direction (limiting streamlines)."}


def pl_resistance(d: dict, layout) -> Optional[dict]:
    r = compute_resistance(d)
    if r is None:
        return None
    L = d["L"]
    xl = r["x"] / L
    data = []
    sac = d.get("sac")
    if sac:
        s = np.asarray(sac, dtype=float)
        if s.ndim == 2 and s.shape[1] == 2 and np.nanmax(s[:, 1]) > 0:
            data.append({"type": "scatter", "mode": "lines", "name": "sectional area curve", "x": _r(s[:, 0] / L), "y": _r(s[:, 1] / np.nanmax(s[:, 1])),
                         "fill": "tozeroy", "line": {"color": "#C8CDD5", "width": 0}, "fillcolor": "rgba(209,213,219,0.55)", "yaxis": "y3", "hoverinfo": "skip"})
    hv = "x/L %{x:.3f}<br>%{y:.3f} N/m<extra>%{fullData.name}</extra>"
    data.append(_line("pressure (hydrodynamic)", xl, r["dp"], NAVY, 1.8, hover=hv))
    if r["df"] is not None:
        data.append(_line("friction", xl, r["df"], AMBER, 1.8, hover=hv))
    data.append(_line("total", xl, r["dt"], RED, 2.6, hover=hv))
    hc = "x/L %{x:.3f}<br>%{y:.4f} N<extra>%{fullData.name}</extra>"
    data.append(_line("pressure, from the bow", xl, r["cum_p"], NAVY, 1.4, dash="dash", hover=hc, yaxis="y2"))
    if r["cum_f"] is not None:
        data.append(_line("friction, from the bow", xl, r["cum_f"], AMBER, 1.4, dash="dash", hover=hc, yaxis="y2"))
    data.append(_line("total, from the bow", xl, r["cum_t"], RED, 2.0, hover=hc, yaxis="y2"))
    if r.get("transom"):
        t = r["transom"]
        data.append({"type": "bar", "name": "transom (acts at the stern)", "x": [t["x"] / L], "y": [t["F_p"]], "base": [float(r["cum_t"][-1])],
                     "width": 0.012, "marker": {"color": NAVY}, "yaxis": "y2", "hovertemplate": "transom %{y:.4g} N<extra></extra>"})
    lay = layout(TITLES["resistance_x"], "x / L  (bow −0.5, stern +0.5)", "dR / dx  [N/m]", 560, hovermode="x unified")
    lay["yaxis"]["domain"] = [0.42, 1.0]
    lay["yaxis2"] = {"domain": [0.0, 0.32], "anchor": "x", "title": {"text": "R from the bow [N]"}, "gridcolor": "#E5E7EB", "zerolinecolor": "#D1D5DB"}
    lay["yaxis3"] = {"domain": [0.42, 1.0], "anchor": "x", "overlaying": "y", "range": [0, 3.0], "visible": False}
    return {"id": "fig_view_resistance_x", "key": "resistance_x", "title": TITLES["resistance_x"], "data": data, "layout": lay,
            "caption": (f"Integrals: pressure {r['R_p']:.3f} N" + (f", friction {r['R_f']:.3f} N" if r.get('R_f') is not None else "")
                        + (f" (Fluent: {r['R_p_fluent']:.3f} N, {r['R_f_fluent']:.3f} N)." if r.get('R_p_fluent') is not None and r.get('R_f_fluent') is not None else ".")
                        + _transom_sentence(r))}


def pl_wave_plan(d: dict, layout, wg: Optional[dict] = None) -> Optional[dict]:
    wg = wg or compute_wave_grid(d, nx=420)
    if wg is None:
        return None
    L, lim = d["L"], wg["lim"]
    data = [{"type": "heatmap", "name": "elevation", "x": _r(wg["x"], 6), "y": _r(wg["y"], 6), "z": _grid(wg["Z"], 4), "colorscale": DIVERGING,
             "zmin": -lim, "zmax": lim, "zsmooth": "best", "hoverongaps": False,
             "colorbar": {"title": {"text": "z [m]"}, "thickness": 14}, "hovertemplate": "x %{x:.3f} m<br>y %{y:.3f} m<br>z %{z:+.4f} m<extra></extra>"}]
    if wg["poly"] is not None:
        data.append({"type": "scatter", "mode": "lines", "name": "hull at the computed waterline", "x": _r(wg["poly"][:, 0], 6), "y": _r(wg["poly"][:, 1], 6),
                     "fill": "toself", "fillcolor": LIGHT, "line": {"color": INK, "width": 1}, "hoverinfo": "skip"})
    tk = math.tan(math.radians(KELVIN_DEG))
    xk = [d["x_bow"], wg["x1"]]
    kx, ky = xk + [None] + xk, [0.0, tk * (wg["x1"] - d["x_bow"]), None, 0.0, -tk * (wg["x1"] - d["x_bow"])]
    data.append({"type": "scatter", "mode": "lines", "name": "Kelvin wedge 19.47°", "x": kx, "y": ky, "line": {"color": INK, "width": 1.2, "dash": "dashdot"}, "hoverinfo": "skip"})
    cx, cy = [], []
    for c in cut_offsets(d):
        if c * L <= wg["y1"]:
            cx += [wg["x0"], wg["x1"], None]
            cy += [c * L, c * L, None]
    if cx:
        data.append({"type": "scatter", "mode": "lines", "name": f"wave cuts y/L = {_cuts_text(d)}", "x": cx, "y": cy, "line": {"color": INK, "width": 1, "dash": "dot"}, "hoverinfo": "skip"})
    lay = layout(TITLES["wave_plan"], "x [m]", "y [m]", 560, hovermode="closest",
                 xaxis={"range": [wg["x0"], wg["x1"]], "constrain": "domain"},
                 yaxis={"scaleanchor": "x", "scaleratio": 1, "range": [-wg["y1"], wg["y1"]], "constrain": "domain"},
                 legend={"orientation": "h", "y": -0.18, "x": 0.0, "xanchor": "left", "yanchor": "top"})
    return {"id": "fig_view_wave_plan", "key": "wave_plan", "title": TITLES["wave_plan"], "data": data, "layout": lay,
            "caption": "Hover for the elevation; the hull is drawn at its computed waterline" + (", the half model mirrored." if d["half"] else ".")}


def pl_wave_cuts(d: dict, layout, wg: Optional[dict] = None) -> Optional[dict]:
    wc = compute_wave_cuts(d, wg)
    if wc is None:
        return None
    L = d["L"]
    cols = [NAVY, AMBER, RED]
    data = []
    for i, (c, z) in enumerate(wc["cuts"].items()):
        data.append(_line(f"y/L = {c:g}", wc["x"] / L, 1e3 * np.asarray(z) / L, cols[i % 3], 1.8,
                          hover="x/L %{x:.3f}<br>10³ z/L %{y:+.3f}<extra>%{fullData.name}</extra>"))
        xk = wc["kelvin_x"][c]
        data.append({"type": "scatter", "mode": "markers", "name": f"Kelvin wedge reaches y/L = {c:g}", "x": [xk / L],
                     "y": [float(1e3 * np.interp(xk, wc["x"], np.nan_to_num(z)) / L)], "marker": {"symbol": "triangle-down", "size": 10, "color": cols[i % 3]},
                     "showlegend": False, "hovertemplate": "Kelvin wedge arrives<br>x/L %{x:.3f}<extra></extra>"})
    lay = layout(TITLES["wave_cuts"], "x / L  (bow −0.5, stern +0.5)", "10³ · z / L", 400, hovermode="x unified",
                 shapes=[{"type": "rect", "xref": "x", "yref": "paper", "x0": d["x_bow"] / L, "x1": d["x_stern"] / L, "y0": 0, "y1": 1,
                          "fillcolor": LIGHT, "opacity": 0.5, "line": {"width": 0}, "layer": "below"}])
    return {"id": "fig_view_wave_cuts", "key": "wave_cuts", "title": TITLES["wave_cuts"], "data": data, "layout": lay,
            "caption": "The grey band is the hull; the triangles mark where the Kelvin wedge from the stem reaches each cut."}


def pl_flow_mid(d: dict, layout) -> Optional[dict]:
    fm = compute_flow_mid(d, nx=300, ny=90)
    if fm is None:
        return None
    a = fm["a"]
    data = [{"type": "heatmap", "name": "u/V", "x": _r(fm["x"], 6), "y": _r(fm["y"], 6), "z": _grid(fm["U"], 4), "colorscale": DIVERGING,
             "zmin": 1 - a, "zmax": 1 + a, "zsmooth": "best", "hoverongaps": False, "colorbar": {"title": {"text": "u/V"}, "thickness": 14},
             "hovertemplate": "x %{x:.3f} m<br>y %{y:.3f} m<br>u/V %{z:.3f}<extra></extra>"}]
    try:
        xs, ys = _polyline_xy(_streamline_segments(fm["x"], fm["y"], fm["U"], fm["V"], density=(3.2, 1.0)))
        data.append({"type": "scatter", "mode": "lines", "name": "streamlines", "x": _r(xs, 5), "y": _r(ys, 5), "line": {"color": INK, "width": 0.8}, "hoverinfo": "skip"})
    except Exception:
        pass
    if fm["poly"] is not None:
        data.append({"type": "scatter", "mode": "lines", "name": "hull section", "x": _r(fm["poly"][:, 0], 6), "y": _r(fm["poly"][:, 1], 6),
                     "fill": "toself", "fillcolor": LIGHT, "line": {"color": INK, "width": 1}, "hoverinfo": "skip"})
    lay = layout(TITLES["flow_mid"], "x [m]", "y [m]", 420, hovermode="closest",
                 xaxis={"range": [float(fm["x"][0]), float(fm["x"][-1])], "constrain": "domain"},
                 yaxis={"scaleanchor": "x", "scaleratio": 1, "range": [float(fm["y"][0]), float(fm["y"][-1])], "constrain": "domain"},
                 legend={"orientation": "h", "y": -0.22, "x": 0.0, "xanchor": "left", "yanchor": "top"})
    return {"id": "fig_view_flow_mid", "key": "flow_mid", "title": TITLES["flow_mid"], "data": data, "layout": lay,
            "caption": f"Plane z = {fm['z']:+.3f} m; hover for u/V."}


def pl_wake_plane(d: dict, layout) -> Optional[dict]:
    wp = compute_wake_plane(d, n=160)
    if wp is None:
        return None
    dk = wp["disk"]
    data = [{"type": "contour", "name": "u/V", "x": _r(wp["y"], 6), "y": _r(wp["z"], 6), "z": _grid(wp["U"], 4), "colorscale": "Viridis",
             "zmin": 0.0, "zmax": 1.1, "contours": {"coloring": "heatmap", "showlabels": True, "start": 0.2, "end": 1.0, "size": 0.1,
                                                     "labelfont": {"size": 10, "color": "white"}},
             "line": {"color": "white", "width": 0.6}, "colorbar": {"title": {"text": "u/V"}, "thickness": 14},
             "hovertemplate": "y %{x:.4f} m<br>z %{y:.4f} m<br>u/V %{z:.3f}<extra></extra>"}]
    if wp["F"] is not None:
        data.append({"type": "contour", "name": "free surface", "x": _r(wp["y"], 6), "y": _r(wp["z"], 6), "z": _grid(wp["F"], 3), "showscale": False,
                     "contours": {"coloring": "none", "start": 0.5, "end": 0.5, "size": 1}, "line": {"color": NAVY, "width": 2.4}, "hoverinfo": "skip"})
    if wp["poly"] is not None:
        data.append({"type": "scatter", "mode": "lines", "name": "hull section", "x": _r(wp["poly"][:, 0], 6), "y": _r(wp["poly"][:, 1], 6),
                     "fill": "toself", "fillcolor": LIGHT, "line": {"color": INK, "width": 1}, "hoverinfo": "skip"})
    th = np.linspace(0, 2 * np.pi, 121)
    for rad, nm, dash in ((dk["D"] / 2, "propeller disk", "dash"), (dk["hub"] / 2, "hub", None)):
        if rad > 0:
            data.append({"type": "scatter", "mode": "lines", "name": nm, "x": _r(dk["y"] + rad * np.cos(th), 6), "y": _r(dk["z"] + rad * np.sin(th), 6),
                         "line": {"color": "white", "width": 2, **({"dash": dash} if dash else {})}, "hoverinfo": "skip"})
    lay = layout(TITLES["wake_plane"], "y [m]  (looking forward)", "z [m]", 560, hovermode="closest", yaxis={"scaleanchor": "x", "scaleratio": 1},
                 legend={"orientation": "h", "y": -0.15, "x": 0.0, "xanchor": "left", "yanchor": "top"})
    return {"id": "fig_view_wake_plane", "key": "wake_plane", "title": TITLES["wake_plane"], "data": data, "layout": lay,
            "caption": f"Plane x = {dk['x']:.3f} m; hover for u/V. The dashed circle is the propeller disk, the blue line the free surface."}


def plotly_views(d: dict, layout) -> Dict[str, Optional[dict]]:
    """Interactive versions of the views for the HTML report: {view: figure dict or None}."""
    out: Dict[str, Optional[dict]] = {}
    wg = None
    try:
        wg = compute_wave_grid(d, nx=420)
    except Exception:
        wg = None
    jobs = (("hull_cp", lambda: pl_hull_cp(d, layout)), ("hull_friction", lambda: pl_hull_friction(d, layout)),
            ("resistance_x", lambda: pl_resistance(d, layout)), ("wave_plan", lambda: pl_wave_plan(d, layout, wg)),
            ("wave_cuts", lambda: pl_wave_cuts(d, layout, wg)), ("flow_mid", lambda: pl_flow_mid(d, layout)), ("wake_plane", lambda: pl_wake_plane(d, layout)))
    for key, job in jobs:
        try:
            out[key] = job()
        except Exception as exc:
            out[key] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def main(argv=None) -> None:
    """python -m hullres.cfd_views <work_dir> (all views) | render <work_dir> (the 3-D renderings, for the subprocess)."""
    import argparse

    ap = argparse.ArgumentParser(description="CFD results drawn on the geometry (PNG views of a run folder)")
    ap.add_argument("what", nargs="?", default="all", help="all | render")
    ap.add_argument("work_dir", nargs="?")
    a = ap.parse_args(argv)
    if a.what not in ("all", "render") and a.work_dir is None:          # python -m hullres.cfd_views <work_dir>
        a.work_dir, a.what = a.what, "all"
    if not a.work_dir:
        ap.error("a run folder is needed")
    if a.what == "render":
        try:
            print(json.dumps(render_3d(a.work_dir), default=float))
        except Exception as exc:                                       # the parent process logs the reason
            print(json.dumps({"render_above": skip(f"{type(exc).__name__}: {exc}"), "render_hull": skip(f"{type(exc).__name__}: {exc}")}))
    else:
        rp = Path(a.work_dir) / "post" / "resistance_results.json"
        res = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
        if res is not None and not res.get("surfaces_3d"):
            # the npz on disk is an earlier post's: views drawn from it would show that post's flow as this one's
            print("post/surfaces_3d.npz is not from the latest post-processing (its results record no 3-D export): re-run the post "
                  "stage with post.surfaces_3d: true; nothing was drawn")
            raise SystemExit(1)
        made = make_all(a.work_dir)
        if made and res is not None:
            # the reports and the GUI show the views the results record: a redraw records them
            res["cfd_views"] = made
            rp.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
        print(json.dumps(made, indent=1, default=float))


if __name__ == "__main__":
    main()
