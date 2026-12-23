"""
report_html.py — the interactive HTML report of a run folder (single speed, sweep,
refinement study), the companion of the PDF.

One self-contained file, ``<work_dir>/report/<project>_report.html``: the Adriti design
system in CSS, Plotly.js embedded (``report.html_plotlyjs: cdn`` loads it from the web
instead and keeps the file small), every chart interactive (hover values, zoom, PNG / CSV /
JSON download buttons) and the CFD solution in 3-D: the hull coloured by wall y+, pressure
coefficient, wall shear or water fraction, the free surface coloured by its elevation, the
axial velocity on the propeller plane and the surface mesh as a wireframe — all read from
the files the post stage wrote (``post/surfaces_3d.npz`` first, the CSV / VTP files of older
runs as the fall-back).  The data behind every 2-D chart are also written next to the report as
CSV and JSON (``report/data/``) so they can be used without a browser; the 3-D surfaces stay in
``post/surfaces_3d.npz`` and the ``*.vtp`` files (the page downloads them as CSV / JSON too).

    python -m hullres.report_html runs/wigley_demo            # -> runs/wigley_demo/report/<project>_report.html
"""

from __future__ import annotations

import base64
import csv
import html
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import naval_arch as na
from . import progress
from . import report_three_layer as _rtl
from .report_pdf import AMBER, AMBER_LIGHT, CONTACT, CREAM, GREEN, INK, INK_300, INK_50, INK_500, INK_600, NAVY, NAVY_50, NAVY_200, RED, _fmt, _load, headline_words, swing_rows

OFFLINE_PLOTLY_FALLBACK_JS = (
    "window.Plotly=window.Plotly||{"
    "newPlot:function(el){var n=typeof el==='string'?document.getElementById(el):el;"
    "if(n){n.innerHTML='<div style=\"padding:16px;font:12px sans-serif;color:#475569\">"
    "Air-gapped offline HTML report: install local plotly package to embed interactive chart bundle.</div>';}},"
    "react:function(){},purge:function(){},Plots:{resize:function(){}}};"
)
NAVY_500, GREY = "#4A6FA5", "#9CA3AF"
SERIES = [NAVY, AMBER, NAVY_500, RED, GREY, GREEN, "#92400E", "#3B4B86"]
FIELD_LABELS = {"yplus": "wall y+", "cp": "pressure coefficient C<sub>p</sub>", "pressure": "static pressure [Pa]",
                "wall_shear": "wall shear stress [Pa]", "vof": "water volume fraction"}
FIELD_SCALES = {"yplus": "Jet", "cp": "RdBu", "pressure": "RdBu", "wall_shear": "Viridis", "vof": "Blues"}
MAX_FS_VERTICES = 70_000           # the free surface is decimated beyond this, keeping its triangles
MAX_PLANE_POINTS = 12_000


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _esc(x) -> str:
    return html.escape(str(x), quote=True)


def _esc_caption(x) -> str:
    """Escape HTML in captions while preserving balanced inline <sub>, <sup>, <b>, <i> tags and existing entities."""
    import re

    s = "" if x is None else str(x)
    s = re.sub(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)", "&amp;", s)
    tokens: List[str] = []

    def _stash(val: str) -> str:
        idx = len(tokens)
        tokens.append(val)
        return f"\x00HTAG{idx}\x00"

    pat = re.compile(r"<(sub|sup|b|i)>((?:(?!</?\1>).)*?)</\1>", re.DOTALL)
    for _ in range(6):
        s_new = pat.sub(lambda m: _stash(f"<{m.group(1)}>") + m.group(2) + _stash(f"</{m.group(1)}>"), s)
        if s_new == s:
            break
        s = s_new
    s = s.replace("<", "&lt;").replace(">", "&gt;")
    for idx, val in enumerate(tokens):
        s = s.replace(f"\x00HTAG{idx}\x00", val)
    return s


def _round(a, nd: int = 5) -> list:
    """numpy -> compact JSON-ready list (``nd`` significant digits; NaN -> None)."""
    arr = np.asarray(a, dtype=float).ravel()
    out = []
    for v in arr.tolist():
        if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
            out.append(None)
        else:
            out.append(float(f"{v:.{nd}g}"))
    return out


def _scrub_json_nan(o: Any) -> Any:
    if o is None or isinstance(o, (bool, str, int)):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, (np.floating, np.integer)):
        return _scrub_json_nan(o.item())
    if isinstance(o, np.ndarray):
        return _scrub_json_nan(o.tolist())
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, dict):
        return {str(k): _scrub_json_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_scrub_json_nan(x) for x in o]
    return str(o)


def _json(obj) -> str:
    """JSON for a <script> block: ``<``, ``>`` and ``&`` are unicode-escaped so ``</script>`` or ``<!--`` cannot break out."""
    return (
        json.dumps(_scrub_json_nan(obj), separators=(",", ":"), allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        v = o.item()
        return None if (isinstance(v, float) and not math.isfinite(v)) else v
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _b64_image(path, work: Optional[Path] = None) -> Optional[str]:
    from .report_cover import resolve_figure_path

    p = resolve_figure_path(path, work)
    if not p:
        return None
    mime = "image/png" if p.suffix.lower() == ".png" else ("image/svg+xml" if p.suffix.lower() == ".svg" else "image/jpeg")
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _layout(title: str = "", xlabel: str = "", ylabel: str = "", height: int = 380, hovermode: str = "x unified", **kw) -> dict:
    """The common Plotly layout; ``xaxis`` / ``yaxis`` in ``kw`` are merged into the defaults."""
    lay = {
        "title": {"text": title, "font": {"family": "Cambria, Caladea, Georgia, serif", "size": 16, "color": NAVY}, "x": 0.0, "xanchor": "left"},
        "font": {"family": "Calibri, Carlito, 'Segoe UI', sans-serif", "size": 13, "color": INK},
        "paper_bgcolor": "#FFFFFF", "plot_bgcolor": "#FFFFFF", "height": height,
        "margin": {"l": 64, "r": 24, "t": 54 if title else 24, "b": 54},
        "xaxis": {"title": {"text": xlabel}, "gridcolor": "#E5E7EB", "zerolinecolor": INK_300, "linecolor": INK_300, "ticks": "outside", "tickcolor": INK_300},
        "yaxis": {"title": {"text": ylabel}, "gridcolor": "#E5E7EB", "zerolinecolor": INK_300, "linecolor": INK_300, "ticks": "outside", "tickcolor": INK_300},
        "hovermode": hovermode,
        "hoverlabel": {"bgcolor": "#FFFFFF", "bordercolor": NAVY, "font": {"family": "Calibri, Carlito, sans-serif", "size": 12, "color": INK}},
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "right", "x": 1.0, "bgcolor": "rgba(255,255,255,0)"},
    }
    for axis in ("xaxis", "yaxis"):
        if axis in kw:
            lay[axis].update(kw.pop(axis))
    lay.update(kw)
    return lay


def _line(name: str, x, y, color: str, width: float = 2.0, dash: Optional[str] = None, mode: str = "lines", hover: Optional[str] = None, **kw) -> dict:
    tr = {"type": "scatter", "mode": mode, "name": name, "x": _round(x, 7), "y": _round(y, 7),
          "line": {"color": color, "width": width, **({"dash": dash} if dash else {})}}
    if "markers" in mode:
        tr["marker"] = {"color": color, "size": 7, "line": {"color": "#FFFFFF", "width": 1}}
    tr["hovertemplate"] = hover or "%{y:.5g}<extra>" + name + "</extra>"
    tr.update(kw)
    return tr


def _engineering_note_for_visual(title: str, caption: str = "", kind: str = "xy") -> str:
    t = (str(title or "") + " " + str(caption or "")).lower()
    if kind == "3d" or "3-d" in t or "surface" in t and "profile" not in t:
        return "Colour shading displays solved hull pressure and water surface height. Smooth colour transitions confirm attached hull flow."
    if "y+" in t or "prism" in t:
        return "Values inside the target band confirm accurate near-wall boundary layer resolution. Uniform wall spacing improves friction accuracy."
    if "wake" in t or "disk" in t:
        return "Darker regions indicate slower axial inflow behind the stern hull. Propeller pitch adapts to this wake deficit."
    if "wave" in t or "elevation" in t:
        return "Positive peaks mark bow and stern wave crests along the waterline. Lower wave height reduces wave-making drag."
    if "converg" in t or "residual" in t or "monitor" in t:
        return "Flat curves inside the final window confirm steady hydrodynamic forces. Residual decay verifies numerical convergence."
    if "gz" in t or "righting" in t or "stability" in t:
        return "Positive lever values restore the inclined vessel back to upright equilibrium. Peak lever occurs at moderate heel."
    if "sweep" in t or "speed" in t or "power" in t:
        return "Resistance and effective power rise smoothly as vessel speed increases. CFD points track the physical baseline closely."
    if "refine" in t or "gci" in t or "sequence" in t:
        return "Values approach the dashed asymptote as cell size decreases. Small grid differences confirm low discretization uncertainty."
    if "propul" in t or "rpm" in t or "open-water" in t:
        return "Equilibrium occurs where propeller thrust matches hull drag behind the stern. Efficiency peaks near design advance."
    return "Curves summarize the solved hydrodynamic response across the operating range. Bounded trends confirm physical consistency."


class Fig:
    """One interactive figure: Plotly traces + layout, its HTML, and its CSV / JSON exports."""

    def __init__(self, fig_id: str, title: str, data: List[dict], layout: dict, caption: str = "", kind: str = "xy"):
        self.id, self.title, self.data, self.layout, self.caption, self.kind = fig_id, title, data, layout, caption, kind

    def html(self) -> str:
        guide = _engineering_note_for_visual(self.title, self.caption, self.kind)
        return (f'<figure class="chart" id="wrap-{self.id}"><div class="plot" id="{self.id}"></div>'
                f'<div class="chart-bar"><span class="chart-title">{_esc(self.title)}</span><span class="spacer"></span>'
                f'<button type="button" onclick="hrDownload(\'{self.id}\',\'png\')">PNG</button>'
                f'<button type="button" onclick="hrDownload(\'{self.id}\',\'csv\')">CSV</button>'
                f'<button type="button" onclick="hrDownload(\'{self.id}\',\'json\')">JSON</button></div>'
                + (f'<figcaption>{_esc_caption(self.caption)}</figcaption>' if self.caption else "")
                + f'<div class="eng-reading-note"><strong>Engineering Note:</strong>{_esc(guide)}</div>'
                + "</figure>")

    def script(self) -> str:
        return f"hrPlot({_json(self.id)}, {_json({'title': self.title, 'data': self.data, 'layout': self.layout})});\n"

    # ---- exports written next to the report (the same flattening the browser uses) --------
    def rows(self) -> List[List[Any]]:
        cols: List[List[Any]] = []
        heads: List[str] = []
        for tr in self.data:
            name = tr.get("name") or tr.get("type", "trace")
            t = tr.get("type", "scatter")
            if t in ("scatter", "bar", "scattergl") and tr.get("x") is not None:
                heads += [f"{name}: x", f"{name}: y"]
                cols += [list(tr["x"]), list(tr["y"])]
            elif t in ("heatmap", "contour") and tr.get("z") is not None:
                xs, ys, z = tr["x"], tr["y"], tr["z"]
                heads += [f"{name}: x", f"{name}: y", f"{name}: z"]
                flat = [[xs[j], ys[i], z[i][j]] for i in range(len(ys)) for j in range(len(xs))]
                cols += [[r[0] for r in flat], [r[1] for r in flat], [r[2] for r in flat]]
            elif t in ("mesh3d", "scatter3d") and tr.get("x") is not None:
                heads += [f"{name}: x", f"{name}: y", f"{name}: z"]
                cols += [list(tr["x"]), list(tr["y"]), list(tr["z"])]
                if tr.get("intensity") is not None:
                    heads.append(f"{name}: {tr.get('_field', 'value')}")
                    cols.append(list(tr["intensity"]))
                elif isinstance(tr.get("marker"), dict) and isinstance(tr["marker"].get("color"), list):
                    heads.append(f"{name}: value")
                    cols.append(list(tr["marker"]["color"]))
        n = max((len(c) for c in cols), default=0)
        out = [heads]
        for i in range(n):
            out.append([c[i] if i < len(c) else "" for c in cols])
        return out

    def write_exports(self, folder: Path) -> List[str]:
        if self.kind == "3d":                 # the surfaces are on disk already (surfaces_3d.npz, *.vtp); the page still downloads them
            return []
        folder.mkdir(parents=True, exist_ok=True)
        made = []
        rows = self.rows()
        if rows and rows[0]:
            p = folder / f"{self.id}.csv"
            try:                                   # a CSV open in Excel is locked: skip it, the page still downloads the data
                with open(p, "w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    for r in rows:
                        w.writerow(["" if v is None else v for v in r])
                made.append(str(p))
            except OSError as exc:                 # locked (open in Excel): this build's data under a new name, said so
                alt = folder / f"{self.id}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
                try:
                    with open(alt, "w", newline="", encoding="utf-8") as fh:
                        w = csv.writer(fh)
                        for r in rows:
                            w.writerow(["" if v is None else v for v in r])
                    made.append(str(alt))
                    print(f"[report] {p.name} is open in another program and still holds the previous build's data; this build's data are in {alt.name}")
                except OSError:
                    print(f"[report] {p.name} not written ({exc}); the chart's CSV button still exports it")
        p = folder / f"{self.id}.json"
        clean_export = _scrub_json_nan({
            "title": self.title,
            "traces": [
                {
                    k: v
                    for k, v in tr.items()
                    if not k.startswith("_")
                    and k not in ("hovertemplate", "line", "marker", "colorscale", "colorbar", "lighting", "showscale", "hoverinfo", "text")
                }
                for tr in self.data
            ],
        })
        text = json.dumps(clean_export, allow_nan=False)
        try:
            p.write_text(text, encoding="utf-8")
            made.append(str(p))
        except OSError as exc:                     # locked: this build's data under a new name, said so
            alt = folder / f"{self.id}_{time.strftime('%Y%m%d_%H%M%S')}.json"
            try:
                alt.write_text(text, encoding="utf-8")
                made.append(str(alt))
                print(f"[report] {p.name} is open in another program and still holds the previous build's data; this build's data are in {alt.name}")
            except OSError:
                print(f"[report] {p.name} not written ({exc}); the chart's JSON button still exports it")
        return made


# --------------------------------------------------------------------------------------
# the 3-D CFD surfaces
# --------------------------------------------------------------------------------------
def load_surfaces(work: Path, use_npz: bool = True) -> Dict[str, Any]:
    """The CFD surfaces for the 3-D view: ``post/surfaces_3d.npz`` (written by the post
    stage), else what older runs left behind (hull_yplus.vtp through PyVista, the
    free-surface CSV as a point cloud).  ``use_npz=False`` ignores an npz that the latest
    post-processing did not write."""
    post = work / "post"
    out: Dict[str, Any] = {"meta": {}}
    npz = post / "surfaces_3d.npz"
    if use_npz and npz.exists():
        with np.load(npz, allow_pickle=False) as d:
            for k in d.files:
                out[k] = d[k]
        try:
            out["meta"] = json.loads(str(out.pop("meta")))
        except Exception:
            out["meta"] = {}
        return out
    vtp = post / "hull_yplus.vtp"
    if vtp.exists():
        try:
            import pyvista as pv

            poly = pv.read(str(vtp)).triangulate()
            out["hull_vertices"] = np.asarray(poly.points, dtype=np.float32)
            out["hull_triangles"] = np.asarray(poly.faces).reshape(-1, 4)[:, 1:].astype(np.int32)
            if "y+" in poly.cell_data:
                out["hull_yplus"] = _cell_to_point(len(poly.points), out["hull_triangles"], np.asarray(poly.cell_data["y+"], dtype=float))
        except Exception:
            pass
    csvp = post / "free_surface_elevation.csv"
    if csvp.exists():
        try:
            pts = np.loadtxt(csvp, delimiter=",", skiprows=1)
            if pts.ndim == 2 and pts.shape[1] >= 3:
                out["fs_vertices"] = pts[:, :3].astype(np.float32)
        except Exception:
            pass
    res = _load(post / "resistance_results.json") or {}
    out["meta"] = {"half_model": (res.get("symmetry") or {}).get("domain", "half") != "full"}
    return out


def _cell_to_point(n_points: int, tris: np.ndarray, cell_values: np.ndarray) -> np.ndarray:
    """Average cell values to the vertices (each triangle contributes to its three corners)."""
    acc = np.zeros(n_points)
    cnt = np.zeros(n_points)
    v = np.asarray(cell_values, dtype=float)
    ok = np.isfinite(v)
    for k in range(3):
        idx = tris[ok, k]
        np.add.at(acc, idx, v[ok])
        np.add.at(cnt, idx, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = acc / cnt
    out[cnt == 0] = np.nan
    return out


def _thin(n: int, keep: int, seed: int = 7) -> np.ndarray:
    if n <= keep:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=keep, replace=False))


def _decimate_surface(v: np.ndarray, tri: np.ndarray, target: int):
    """A triangulated surface reduced to about ``target`` vertices with its connectivity (PyVista's
    decimate_pro); the full surface when PyVista is not available."""
    try:
        import pyvista as pv

        faces = np.hstack([np.full((len(tri), 1), 3, dtype=np.int64), np.asarray(tri, dtype=np.int64)]).ravel()
        mesh = pv.PolyData(np.asarray(v, dtype=float), faces, deep=True)
        red = mesh.decimate_pro(max(0.0, min(0.95, 1.0 - target / max(len(v), 1))), preserve_topology=True, boundary_vertex_deletion=False)
        f = np.asarray(red.faces).reshape(-1, 4)
        if not len(f) or not np.all(f[:, 0] == 3):
            return v, tri
        return np.asarray(red.points, dtype=float), f[:, 1:].astype(np.int64)
    except Exception:
        return v, tri


def _triangulate_points(v: np.ndarray) -> Optional[np.ndarray]:
    """Triangles for a free surface known only as points: Delaunay in the xy plane, without the
    triangles that bridge a hole (an edge far longer than the typical spacing), i.e. the hull's
    waterplane."""
    try:
        from scipy.spatial import Delaunay

        p = np.asarray(v, dtype=float)[:, :2]
        if len(p) < 3:
            return None
        tri = Delaunay(p).simplices
        e = np.stack([np.linalg.norm(p[tri[:, a]] - p[tri[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], axis=1).max(axis=1)
        keep = e <= 4.0 * float(np.median(e))
        return tri[keep].astype(np.int64) if keep.any() else None
    except Exception:
        return None


def fig_3d(surf: Dict[str, Any], results: dict, params: dict) -> Optional[Fig]:
    """Hull, free surface, propeller plane and the surface mesh in one scene.  Mirrored copies
    for a half model are built in the browser (see the page script) so the file stays small.
    Trace order is fixed (buttons address traces by index): 0 hull, 1 free surface, 2 wire,
    3 propeller plane; the page appends the mirrored copies 4..7."""
    hv = surf.get("hull_vertices")
    fv = surf.get("fs_vertices")
    if hv is None and fv is None:
        return None
    meta = surf.get("meta") or {}
    half = bool(meta.get("half_model", (results.get("symmetry") or {}).get("domain", "half") != "full"))
    data: List[dict] = []
    buttons_field: List[dict] = []
    # ---- hull -------------------------------------------------------------------------
    fields: Dict[str, np.ndarray] = {}
    if hv is not None:
        tri = np.asarray(surf.get("hull_triangles"), dtype=np.int64).reshape(-1, 3)
        for key in ("yplus", "cp", "pressure", "wall_shear", "vof"):
            arr = surf.get(f"hull_{key}")
            if arr is not None and np.isfinite(np.asarray(arr, dtype=float)).any():
                fields[key] = np.asarray(arr, dtype=float)
        first = next(iter(fields), None)
        tr = {"type": "mesh3d", "name": "hull (CFD surface)", "x": _round(hv[:, 0], 5), "y": _round(hv[:, 1], 5), "z": _round(hv[:, 2], 5),
              "i": tri[:, 0].tolist(), "j": tri[:, 1].tolist(), "k": tri[:, 2].tolist(),
              "color": "#A9B9CF", "flatshading": False, "lighting": {"ambient": 0.55, "diffuse": 0.8, "specular": 0.15, "roughness": 0.6},
              "hovertemplate": "x %{x:.3f} m<br>y %{y:.3f} m<br>z %{z:.4f} m<extra>hull</extra>", "showscale": bool(fields)}
        if first:
            tr.update(_field_style(first, fields[first]))
            tr["meta"] = first
        data.append(tr)
        for key, vals in fields.items():
            st = _field_style(key, vals)
            # every per-trace value is wrapped in a one-element list: Plotly.restyle cycles it over
            # both trace indices (the hull and its mirror); a bare list would be split between them
            buttons_field.append({"label": _plain(FIELD_LABELS[key]), "method": "restyle",
                                  "args": [{"intensity": [st["intensity"]], "customdata": [st["customdata"]], "hovertemplate": [st["hovertemplate"]],
                                            "cmin": [st["cmin"]], "cmax": [st["cmax"]], "colorscale": [st["colorscale"]],
                                            "colorbar.title.text": [st["colorbar"]["title"]["text"]], "reversescale": [st.get("reversescale", False)], "meta": [key]}, [0, 4]]})
    else:
        data.append(_empty3d("hull"))
    # ---- free surface --------------------------------------------------------------------
    if fv is not None and len(fv):
        fv = np.asarray(fv, dtype=float)
        ftri = surf.get("fs_triangles")
        ftri = np.asarray(ftri, dtype=np.int64).reshape(-1, 3) if ftri is not None and len(ftri) else None
        if ftri is not None and len(fv) > MAX_FS_VERTICES:
            fv, ftri = _decimate_surface(fv, ftri, MAX_FS_VERTICES)      # keeps the triangles: no sheet across the hull
        elif ftri is None:
            ftri = _triangulate_points(fv)                                # CSV points: triangles without the bridges over holes
        z = fv[:, 2]
        zc = float(np.nanpercentile(np.abs(z), 99.5)) or 1e-6
        tr = {"type": "mesh3d", "name": "free surface (water fraction 0.5)", "x": _round(fv[:, 0], 6), "y": _round(fv[:, 1], 6), "z": _round(z, 6),
              "intensity": _round(z, 6), "colorscale": "Jet", "cmin": -zc, "cmax": zc, "opacity": 0.92, "flatshading": False,
              "lighting": {"ambient": 0.7, "diffuse": 0.6, "specular": 0.05},
              "colorbar": {"title": {"text": "elevation z [m]"}, "x": 1.02, "len": 0.5, "y": 0.22, "thickness": 14},
              "hovertemplate": "x %{x:.3f} m<br>y %{y:.3f} m<br>elevation %{z:+.4f} m<extra>free surface</extra>", "_field": "elevation_m"}
        if ftri is not None and len(ftri):
            ftri = np.asarray(ftri, dtype=np.int64).reshape(-1, 3)
            tr.update({"i": ftri[:, 0].tolist(), "j": ftri[:, 1].tolist(), "k": ftri[:, 2].tolist()})
        else:
            tr["delaunayaxis"] = "z"
        data.append(tr)
    else:
        data.append(_empty3d("free surface"))
    # ---- surface mesh wireframe: only the edge indices travel in the file, the page builds the lines
    edges = surf.get("hull_edges")
    if hv is not None and edges is not None and len(edges):
        e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        n_edges = len(e)
        if len(e) > 80_000:
            e = e[_thin(len(e), 80_000)]
        label = f"surface mesh ({len(e):,} edges)" if len(e) == n_edges else f"surface mesh ({len(e):,} of {n_edges:,} edges)"
        data.append({"type": "scatter3d", "mode": "lines", "name": label, "x": [], "y": [], "z": [],
                     "line": {"color": NAVY, "width": 1.2}, "hoverinfo": "skip", "visible": "legendonly", "_edges": e.ravel().tolist(), "_from": 0})
    else:
        data.append(_empty3d("surface mesh"))
    # ---- propeller plane -------------------------------------------------------------------
    pp = surf.get("plane_points")
    if pp is not None and len(pp):
        pp = np.asarray(pp, dtype=float)
        u = np.asarray(surf.get("plane_u_over_v"), dtype=float)
        keep = _thin(len(pp), MAX_PLANE_POINTS)
        pp, u = pp[keep], u[keep]
        data.append({"type": "scatter3d", "mode": "markers", "name": "propeller plane u/V", "x": _round(pp[:, 0], 6), "y": _round(pp[:, 1], 6), "z": _round(pp[:, 2], 6),
                     "marker": {"size": 2.5, "color": _round(u, 4), "colorscale": "Viridis", "cmin": 0.0, "cmax": 1.1, "showscale": False},
                     "text": [f"u/V {v:.3f}" for v in u], "hovertemplate": "y %{y:.3f} m<br>z %{z:.3f} m<br>%{text}<extra>propeller plane</extra>", "visible": "legendonly"})
    else:
        data.append(_empty3d("propeller plane"))
    L = float((params.get("hydrostatics") or {}).get("LWL", 1.0) or 1.0)
    menus = []
    if buttons_field:
        menus.append({"type": "dropdown", "direction": "down", "x": 0.0, "xanchor": "left", "y": 1.08, "yanchor": "top", "showactive": True,
                      "buttons": buttons_field, "bgcolor": "#FFFFFF", "bordercolor": INK_300, "font": {"size": 12}})
    menus.append({"type": "buttons", "direction": "right", "x": 1.0, "xanchor": "right", "y": 1.08, "yanchor": "top", "showactive": True, "bgcolor": "#FFFFFF", "bordercolor": INK_300,
                  "font": {"size": 12}, "buttons": [
                      {"label": "whole ship" if half else "as computed", "method": "restyle", "args": [{"visible": [True, True, "legendonly", "legendonly", True, True, "legendonly", "legendonly"]}]},
                      {"label": "computed half" if half else "hull only", "method": "restyle", "args": [{"visible": [True, True, "legendonly", "legendonly", False, False, False, False] if half else [True, False, "legendonly", "legendonly", False, False, False, False]}]},
                      {"label": "hull + mesh", "method": "restyle", "args": [{"visible": [True, False, True, False, True, False, True, False] if half else [True, False, True, False, False, False, False, False]}]}]})
    layout = _layout("", height=640, hovermode="closest", margin={"l": 0, "r": 0, "t": 60, "b": 0}, updatemenus=menus,
                     scene={"aspectmode": "data", "bgcolor": "#FFFFFF",
                            "xaxis": {"title": {"text": "x [m] (flow +x, bow at −L/2)"}, "gridcolor": "#E5E7EB", "backgroundcolor": "#FFFFFF", "showbackground": True},
                            "yaxis": {"title": {"text": "y [m]"}, "gridcolor": "#E5E7EB", "backgroundcolor": "#FFFFFF", "showbackground": True},
                            "zaxis": {"title": {"text": "z [m]"}, "gridcolor": "#E5E7EB", "backgroundcolor": "#FFFFFF", "showbackground": True},
                            "camera": {"eye": {"x": -1.5, "y": -1.6, "z": 0.9}, "center": {"x": 0.0, "y": 0.0, "z": -0.05}}},
                     legend={"orientation": "h", "y": -0.02, "x": 0.0, "xanchor": "left", "yanchor": "top"})
    layout["_half"] = half
    layout["_L"] = L
    cap = ("CFD solution in 3-D: the hull surface coloured by the field chosen in the menu (hover for the local value), the free surface "
           "coloured by its elevation, the surface mesh and the propeller-plane velocity from the legend. Drag to orbit, scroll to zoom, double-click to reset."
           + (" The computed half model is mirrored about the centre plane; the second button shows the half that was solved." if half else ""))
    return Fig("fig3d", "CFD solution — hull, free surface, mesh", data, layout, cap, kind="3d")


def _plain(s: str) -> str:
    return s.replace("<sub>", "").replace("</sub>", "")


def _empty3d(name: str) -> dict:
    return {"type": "scatter3d", "mode": "markers", "name": name, "x": [], "y": [], "z": [], "visible": False, "showlegend": False, "hoverinfo": "skip"}


def _field_style(key: str, vals: np.ndarray) -> dict:
    v = np.asarray(vals, dtype=float)
    ok = np.isfinite(v)
    if key == "yplus":
        lo, hi = (float(np.nanpercentile(v[ok], 1)), float(np.nanpercentile(v[ok], 99))) if ok.any() else (0.0, 1.0)
        lo = max(lo, 0.0)
    elif key in ("cp", "pressure"):
        m = float(np.nanpercentile(np.abs(v[ok]), 99)) if ok.any() else 1.0
        lo, hi = -m, m
    elif key == "vof":
        lo, hi = 0.0, 1.0
    else:
        lo, hi = (0.0, float(np.nanpercentile(v[ok], 99))) if ok.any() else (0.0, 1.0)
    unit = {"yplus": "", "cp": "", "pressure": " Pa", "wall_shear": " Pa", "vof": ""}[key]
    label = _plain(FIELD_LABELS[key])
    scale = FIELD_SCALES[key]
    reverse = key in ("cp", "pressure")
    if (~ok).any() and hi > lo:
        # vertices without a value (the dry hull above the water for y+) get a grey band below the range
        stops = _named_scale(scale, reverse)
        if stops:
            band = 0.06
            scale = [[0.0, "#D1D5DB"], [band, "#D1D5DB"]] + [[band + (1.0 - band) * float(p), c] for p, c in stops]
            reverse = False
            lo = lo - band / (1.0 - band) * (hi - lo)
    fill = lo if key != "vof" else 0.0
    shown = np.where(ok, v, fill)
    if (~ok).any():
        # the fill value must not read as a result: the hover carries the real value or "dry"
        customdata = [f"{x:.4g}{unit}" if o else "dry (above the water)" for x, o in zip(v.tolist(), ok.tolist())]
        hover = "x %{x:.3f} m<br>y %{y:.3f} m<br>z %{z:.4f} m<br>" + label + " %{customdata}<extra>hull</extra>"
    else:
        customdata = None
        hover = "x %{x:.3f} m<br>y %{y:.3f} m<br>z %{z:.4f} m<br>" + label + " %{intensity:.4g}" + unit + "<extra>hull</extra>"
    return {"intensity": _round(shown, 4), "cmin": lo, "cmax": hi, "colorscale": scale, "reversescale": reverse, "customdata": customdata,
            "hovertemplate": hover, "colorbar": {"title": {"text": label}, "x": 1.02, "len": 0.5, "y": 0.78, "thickness": 14}, "_field": key}


def _named_scale(name: str, reverse: bool = False) -> Optional[list]:
    """The stops of a named Plotly colour scale (through the plotly package), or None."""
    try:
        import plotly.colors as pc

        stops = pc.get_colorscale(name)
    except Exception:
        return None
    stops = [[float(p), str(c)] for p, c in stops]
    if reverse:
        stops = [[1.0 - p, c] for p, c in reversed(stops)]
    return stops


# --------------------------------------------------------------------------------------
# 2-D figures
# --------------------------------------------------------------------------------------
def _mark_shapes(marks: Optional[Dict[str, Optional[int]]]) -> dict:
    """Dashed vertical lines (with labels) at the iterations where the convergence marks were reached."""
    shapes, notes = [], []
    for key, color, label in (("numerical", NAVY_500, "numerical"), ("engineering", AMBER, "engineering")):
        it = (marks or {}).get(key)
        if it:
            shapes.append({"type": "line", "xref": "x", "yref": "paper", "x0": it, "x1": it, "y0": 0, "y1": 1, "line": {"color": color, "width": 1.5, "dash": "dash"}})
            notes.append({"xref": "x", "yref": "paper", "x": it, "y": 1.0, "text": f"{label} ✓ {it}", "showarrow": False, "yanchor": "bottom", "font": {"size": 11, "color": color}})
    return {"shapes": shapes, "annotations": notes} if shapes else {}


def fig_monitors(hist: Dict[str, np.ndarray], marks: Optional[Dict[str, Optional[int]]] = None, window: int = 200) -> List[Fig]:
    if not hist:
        return []
    it = hist.get("iteration", np.arange(1, len(next(iter(hist.values()))) + 1))
    groups = {"coef": ("Drag and friction coefficient monitors", "coefficient", []), "force": ("Force and moment monitors", "report value", []), "yplus": ("Wall y+ monitors on the hull", "y+", []),
              "speed": ("Fastest flow in the domain", "velocity [m/s]", [])}
    for k, v in hist.items():
        if k == "iteration":
            continue
        kl = k.lower()
        g = "yplus" if "yplus" in kl else ("speed" if kl.startswith("v_max") else ("force" if ("force" in kl or kl.startswith("rt_") or kl.startswith("cz_") or kl.startswith("cm_")
                                                                                     or kl.startswith("rz_") or kl.startswith("my_")) else "coef"))
        groups[g][2].append((k, v))
    figs = []
    for gid, (title, ylab, series) in groups.items():
        if not series:
            continue
        data = [_line(k, it, v, SERIES[i % len(SERIES)], 1.8, hover="%{y:.6g}<extra>" + k + "</extra>") for i, (k, v) in enumerate(series)]
        if gid == "coef":                                # the mean over the window of the steady-drag check, as in the PDF
            from .histories import moving_mean

            for i, (k, v) in enumerate(series):
                ix, mm = moving_mean(v, window)
                if len(mm):
                    nm = f"{k}, mean of the last {max(2, int(window))}"
                    data.append(_line(nm, np.asarray(it)[ix], mm, SERIES[i % len(SERIES)], 2.4, dash="dot", hover="%{y:.6g}<extra>" + nm + "</extra>"))
        lay = _layout(title, "iteration", ylab, 360, xaxis={"rangeslider": {"visible": True, "thickness": 0.06}}, **_mark_shapes(marks))
        if gid == "yplus":
            lay["yaxis"]["type"] = "log"
        tail = ", ".join(f"{k} = {float(v[-1]):.5g}" for k, v in series[:4])
        figs.append(Fig(f"fig_mon_{gid}", title, data, lay, f"From the Fluent report file (every iteration). Last values: {tail}.", kind="xy"))
    return figs


def fig_shares(hist: Dict[str, np.ndarray], window: int = 200, marks: Optional[Dict[str, Optional[int]]] = None) -> Optional[Fig]:
    """The shear and pressure shares of the drag at every iteration, with their moving means."""
    from . import scene_words
    from .histories import force_shares, moving_mean

    sh = force_shares(hist)
    if sh is None or np.isfinite(sh["shear_pct"]).sum() < 3:
        return None
    data = []
    for key, lab, col in (("shear_pct", "shear (friction)", NAVY), ("pressure_pct", "pressure", AMBER)):
        data.append(_line(f"{lab}, every iteration", sh["iteration"], sh[key], col, 1.0, opacity=0.5, hover="%{y:.1f} %<extra>" + lab + "</extra>"))
        ix, mm = moving_mean(sh[key], window)
        if len(mm):
            data.append(_line(f"{lab}, mean of the last {max(2, int(window))}", sh["iteration"][ix], mm, col, 2.4, hover="%{y:.1f} %<extra>mean</extra>"))
    lay = _layout("Shear and pressure shares of the drag", "iteration", "share of the drag [%]", 340,
                  xaxis={"rangeslider": {"visible": True, "thickness": 0.06}}, yaxis={"range": [0, 100]}, **_mark_shapes(marks))
    return Fig("fig_shares", "Shear and pressure shares of the drag", data, lay, scene_words.SHARES, kind="xy")


def fig_wall_time(wall: Optional[Dict[str, np.ndarray]]) -> Optional[Fig]:
    """The wall time since the solve started and the seconds per iteration (from solver/wall_time.csv)."""
    from . import scene_words

    if not wall or len(wall.get("iteration", [])) < 3:
        return None
    data = [_line("wall time since the start [h]", wall["iteration"], np.asarray(wall["wall_time_s"]) / 3600.0, NAVY, 2.0, hover="%{y:.3f} h<extra>wall time</extra>"),
            _line("seconds per iteration", wall["iteration"], wall["s_per_iteration"], AMBER, 1.2, yaxis="y2", hover="%{y:.3g} s<extra>per iteration</extra>")]
    lay = _layout("Wall time of the solve", "iteration", "wall time [h]", 320)
    lay["yaxis2"] = {"title": {"text": "seconds per iteration"}, "overlaying": "y", "side": "right", "gridcolor": "rgba(0,0,0,0)", "rangemode": "tozero"}
    lay["margin"]["r"] = 64
    return Fig("fig_wall_time", "Wall time of the solve", data, lay, scene_words.WALL_TIME, kind="xy")


def fig_residuals(tr: Dict[str, Any], marks: Optional[Dict[str, Optional[int]]] = None) -> Optional[Fig]:
    if not tr or not tr.get("iteration") or not tr.get("residuals"):
        return None
    it = tr["iteration"]
    data = [_line(k, it, [x if x is not None else float("nan") for x in v], SERIES[i % len(SERIES)], 1.6, hover="%{y:.3e}<extra>" + k + "</extra>")
            for i, (k, v) in enumerate(tr["residuals"].items())]
    lay = _layout("Scaled residuals", "iteration", "residual", 380, xaxis={"rangeslider": {"visible": True, "thickness": 0.06}}, **_mark_shapes(marks))
    lay["yaxis"]["type"] = "log"
    return Fig("fig_residuals", "Scaled residuals", data, lay, "Parsed from the Fluent transcript of the final solver session (continuity, momentum, turbulence, volume fraction).", kind="xy")


def fig_wave_profile(work: Path, L: float) -> Optional[Fig]:
    p = work / "post" / "wave_profile_hull.csv"
    if not p.exists():
        return None
    try:
        d = np.loadtxt(p, delimiter=",", skiprows=1)
    except Exception:
        return None
    if d.ndim != 2 or d.shape[1] < 4:
        return None
    data = [_line("CFD wave profile on the hull", d[:, 1], d[:, 3], NAVY, 2.2, hover="x/L %{x:.3f}<br>z/L %{y:+.5f}<extra>CFD</extra>")]
    lay = _layout("Free-surface elevation along the hull", "x / L  (bow at −0.5, flow towards +x)", "z / L", 360)
    return Fig("fig_wave_profile", "Wave profile on the hull", data, lay, f"Iso-line water fraction 0.5 on the hull, binned along x (L = {L:.4g} m).", kind="xy")


def fig_wave_contour(surf: Dict[str, Any], half: bool) -> Optional[Fig]:
    fv = surf.get("fs_vertices")
    if fv is None or len(fv) < 50:
        return None
    try:
        from scipy.interpolate import griddata
    except Exception:
        return None
    fv = np.asarray(fv, dtype=float)
    x, y, z = fv[:, 0], fv[:, 1], fv[:, 2]
    if half:
        x, y, z = np.concatenate([x, x]), np.concatenate([y, -y]), np.concatenate([z, z])
    nx, ny = 320, 180
    xs = np.linspace(x.min(), x.max(), nx)
    ys = np.linspace(y.min(), y.max(), ny)
    X, Y = np.meshgrid(xs, ys)
    try:
        Z = griddata((x, y), z, (X, Y), method="linear")
    except Exception:
        return None
    lim = float(np.nanpercentile(np.abs(z), 99.5)) or 1e-6
    zr = [[None if (v is None or math.isnan(v)) else float(f"{v:.4g}") for v in row] for row in Z.tolist()]
    data = [{"type": "heatmap", "name": "free-surface elevation", "x": _round(xs, 5), "y": _round(ys, 5), "z": zr, "colorscale": "Jet", "zmin": -lim, "zmax": lim, "zsmooth": "best",
             "colorbar": {"title": {"text": "z [m]"}, "thickness": 14}, "hovertemplate": "x %{x:.3f} m<br>y %{y:.3f} m<br>z %{z:+.4f} m<extra>free surface</extra>", "hoverongaps": False}]
    lay = _layout("Wave pattern (plan view)", "x [m]", "y [m]", 420, hovermode="closest", yaxis={"title": {"text": "y [m]"}, "scaleanchor": "x", "scaleratio": 1, "gridcolor": "#E5E7EB"})
    return Fig("fig_wave_pattern", "Wave pattern", data, lay, "Elevation of the iso-surface water fraction 0.5 interpolated to a regular grid" + (", mirrored about the centre plane." if half else "."), kind="xy")


def fig_yplus_hist(yp: dict) -> Optional[Fig]:
    st = (yp or {}).get("stats") or {}
    h = st.get("histogram")
    if not h or not h.get("edges"):
        return None
    e = np.asarray(h["edges"], dtype=float)
    c = np.asarray(h["counts"], dtype=float)
    centres = np.sqrt(e[:-1] * e[1:])
    widths = (e[1:] - e[:-1])
    data = [{"type": "bar", "name": "wetted hull area", "x": _round(centres, 5), "y": _round(c, 6), "width": _round(widths, 5), "marker": {"color": NAVY_500, "line": {"color": NAVY, "width": 0.5}},
             "hovertemplate": "y+ %{x:.3g}<br>area %{y:.4g} m²<extra></extra>"}]
    band = st.get("band") or [30, 300]
    lay = _layout("Distribution of wall y+ over the wetted hull (area weighted)", "y+", "hull area [m²]", 340, hovermode="closest",
                  xaxis={"title": {"text": "y+"}, "type": "log", "gridcolor": "#E5E7EB"}, bargap=0.0,
                  shapes=[{"type": "rect", "xref": "x", "yref": "paper", "x0": band[0], "x1": band[1], "y0": 0, "y1": 1, "fillcolor": AMBER, "opacity": 0.12, "line": {"width": 0}}]
                  + ([{"type": "line", "xref": "x", "yref": "paper", "x0": st["target"], "x1": st["target"], "y0": 0, "y1": 1, "line": {"color": AMBER, "width": 1.5, "dash": "dash"}}] if st.get("target") else []))
    fib = st.get("fraction_in_band")
    cap = f"Target band {band[0]:g} .. {band[1]:g} shaded" + (f"; {100 * fib:.0f} % of the wetted area inside." if isinstance(fib, (int, float)) and not math.isnan(fib) else ".")
    return Fig("fig_yplus_hist", "Wall y+ distribution", data, lay, cap, kind="xy")


def fig_wake(wk: dict, work: Path) -> List[Fig]:
    if not wk or wk.get("w_nominal") is None:
        return []
    figs = []
    raw_rad = wk.get("radial")
    if isinstance(raw_rad, dict):
        rr_a = np.asarray(raw_rad.get("r_over_R") or [], dtype=float).ravel()
        ww_a = np.asarray(raw_rad.get("w_circ_mean") if raw_rad.get("w_circ_mean") is not None else (raw_rad.get("w") or []), dtype=float).ravel()
        n_rw = min(rr_a.size, ww_a.size)
        rad = np.column_stack([rr_a[:n_rw], ww_a[:n_rw]]) if n_rw > 0 else np.empty((0, 2), dtype=float)
    else:
        rad = np.asarray(raw_rad or [], dtype=float)
    if rad.ndim == 2 and len(rad) and rad.shape[1] >= 2:
        data = [_line("circumferential mean wake w(r)", rad[:, 0], rad[:, 1], NAVY, 2.2, mode="lines+markers", hover="r/R %{x:.3f}<br>w %{y:.4f}<extra></extra>")]
        lay = _layout("Nominal wake against the radius", "r / R", "w = 1 − u/V", 340,
                      shapes=[{"type": "line", "xref": "paper", "yref": "y", "x0": 0, "x1": 1, "y0": wk["w_nominal"], "y1": wk["w_nominal"], "line": {"color": AMBER, "dash": "dash", "width": 1.5}}])
        figs.append(Fig("fig_wake_radial", "Nominal wake w(r)", data, lay, f"Dashed: the nominal wake fraction w<sub>n</sub> = {wk['w_nominal']:.4f}.", kind="xy"))
    p = work / "post" / "nominal_wake_field.csv"
    if p.exists():
        try:
            d = np.loadtxt(p, delimiter=",", skiprows=1)
            if d.ndim == 2 and d.shape[1] >= 5:
                data = [{"type": "scatter", "mode": "markers", "name": "u/V on the propeller disk", "x": _round(d[:, 0], 5), "y": _round(d[:, 1], 5),
                         "marker": {"size": 7, "color": _round(d[:, 4], 4), "colorscale": "Viridis", "cmin": 0.0, "cmax": 1.0, "colorbar": {"title": {"text": "u/V"}, "thickness": 14}, "symbol": "square"},
                         "hovertemplate": "y %{x:.4f} m<br>z %{y:.4f} m<br>u/V %{marker.color:.3f}<extra></extra>"}]
                lay = _layout("Axial velocity ratio on the propeller disk (looking forward)", "y [m]", "z [m]", 420, hovermode="closest",
                              yaxis={"title": {"text": "z [m]"}, "scaleanchor": "x", "scaleratio": 1, "gridcolor": "#E5E7EB"})
                figs.append(Fig("fig_wake_disk", "Wake on the propeller disk", data, lay, "Polar sampling of the CFD axial velocity on the propeller plane (hover for u/V).", kind="xy"))
        except Exception:
            pass
    return figs


def fig_sweep(s: dict, cfg: dict, params: dict) -> List[Fig]:
    rows = sorted((s or {}).get("rows") or [], key=lambda r: r["V_ms"])
    if not rows:
        return []
    h = params["hydrostatics"]
    rho, mu, g = float(params["fluids"]["water"]["rho"]), float(params["fluids"]["water"]["mu"]), float(params["gravity"])
    L = float(h["LWL"])
    V = np.array([r["V_ms"] for r in rows])
    kn = na.ms_to_knots(V)
    hm_in = na.holtrop_input(h, params.get("features"), cfg.get("holtrop"), rho, mu, g)       # with the transom and the bulb
    ca = bool((cfg.get("holtrop") or {}).get("include_correlation_allowance", False))
    vv = np.linspace(0.8 * V.min(), 1.1 * V.max(), 60)
    hm = [na.holtrop_resistance(hm_in, v, include_correlation_allowance=ca) for v in vv]
    fns = na.froude_number(vv, L, g)
    figs = []
    d1 = [_line("Holtrop-Mennen", na.ms_to_knots(vv), [r.R_T for r in hm], GREY, 1.5, hover="%{x:.2f} kn<br>R_T %{y:.4g} N<extra>Holtrop-Mennen</extra>"),
          _line("CFD (Fluent VOF / SST)", kn, [r["R_T_N"] for r in rows], NAVY, 2.2, mode="lines+markers", hover="%{x:.2f} kn<br>R_T %{y:.4g} N<extra>CFD</extra>")]
    figs.append(Fig("fig_sweep_rt", "Total resistance against speed", d1, _layout("Total resistance R<sub>T</sub>", "speed [kn]", "R_T [N]", 360), "", kind="xy"))
    d2 = [_line("Holtrop-Mennen C_T", fns, [r.C_T for r in hm], GREY, 1.5), _line("ITTC-57 C_F", fns, [r.cf for r in hm], GREY, 1.0, dash="dash"),
          _line("CFD C_T", [r["Fn"] for r in rows], [r["C_T"] for r in rows], NAVY, 2.2, mode="lines+markers"),
          _line("CFD C_F", [r["Fn"] for r in rows], [r["C_F"] for r in rows], AMBER, 1.6, mode="lines+markers"),
          _line("CFD C_P", [r["Fn"] for r in rows], [r["C_P"] for r in rows], NAVY_500, 1.6, mode="lines+markers")]
    figs.append(Fig("fig_sweep_coef", "Coefficients against Fn", d2, _layout("Coefficients against the Froude number", "Fn", "coefficient", 380), "", kind="xy"))
    d3 = [_line("Holtrop-Mennen", na.ms_to_knots(vv), [r.P_E for r in hm], GREY, 1.5),
          _line("CFD", kn, [r.get("P_E_W", r["R_T_N"] * r["V_ms"]) for r in rows], NAVY, 2.2, mode="lines+markers")]
    from .sweep import flagged

    fl = [r for r in rows if flagged(r)]
    if fl:                                                          # an open ring round a speed with values to check
        ring = {"symbol": "circle-open", "size": 15, "color": AMBER, "line": {"width": 2}}
        kf = na.ms_to_knots(np.array([r["V_ms"] for r in fl]))
        for dd, ys in ((d1, [r["R_T_N"] for r in fl]), (d3, [r.get("P_E_W", r["R_T_N"] * r["V_ms"]) for r in fl])):
            dd.append({"type": "scatter", "mode": "markers", "name": "values to check", "x": _round(kf, 7), "y": _round(ys, 7), "marker": ring,
                       "hovertemplate": "%{x:.2f} kn: values to check (see the table)<extra></extra>"})
    figs.append(Fig("fig_sweep_pe", "Effective power against speed", d3, _layout("Effective power P<sub>E</sub>", "speed [kn]", "P_E [W]", 340), "", kind="xy"))
    return figs


def fig_refine(s: dict) -> Optional[Fig]:
    lv = sorted((s or {}).get("levels") or [], key=lambda r: -r["factor"])
    if not lv:
        return None
    data = [_line("CFD C_T", [r["factor"] for r in lv], [r.get("C_T", float("nan")) for r in lv], NAVY, 2.0, mode="lines+markers", hover="h/h_medium %{x:.3f}<br>C_T %{y:.5f}<extra>CFD</extra>")]
    g = ((s.get("gci") or {}).get("C_T")) or {}
    shapes = []
    if g and "error" not in g and g.get("f_ext") is not None:
        shapes.append({"type": "line", "xref": "paper", "yref": "y", "x0": 0, "x1": 1, "y0": g["f_ext"], "y1": g["f_ext"], "line": {"color": RED, "dash": "dash", "width": 1.5}})
    lay = _layout("C<sub>T</sub> against the relative cell size", "h / h_medium (size factor)", "C_T", 340, shapes=shapes)
    return Fig("fig_refine", "Mesh refinement study", data, lay, "Dashed: the Richardson-extrapolated value." if shapes else "", kind="xy")


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------
STATUS_FILL = {"OK": GREEN, "GOOD": GREEN, "PASS": GREEN, "WARN": AMBER, "ACCEPTABLE": AMBER, "CHECK": AMBER, "FAIL": RED, "POOR": RED, "INFO": NAVY, "UNKNOWN": INK_500}


def table(rows: List[List[Any]], header: Optional[List[str]] = None, status_col: Optional[int] = None, bold_first: bool = True, cls: str = "") -> str:
    out = [f'<table class="data {cls}">']
    if header:
        out.append("<thead><tr>" + "".join(f"<th>{h}</th>" for h in header) + "</tr></thead>")
    out.append("<tbody>")
    for r in rows:
        cells = []
        for j, v in enumerate(r):
            txt = v if isinstance(v, str) else _fmt(v)
            if status_col is not None and j == status_col:
                key = str(v).upper().split(" ")[0]
                cells.append(f'<td class="status" style="background:{STATUS_FILL.get(key, INK_500)}">{_esc(str(v).upper())}</td>')
            elif j == 0 and bold_first:
                cells.append(f"<th scope=\"row\">{txt}</th>")
            else:
                cells.append(f"<td>{txt}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


# --------------------------------------------------------------------------------------
# the builder
# --------------------------------------------------------------------------------------
class HtmlReportBuilder:
    def __init__(self, cfg: dict, work: Path, out_html: Path, checks: Optional[List[dict]] = None, plotlyjs: Optional[str] = None):
        self.cfg, self.work, self.out, self.checks = cfg, Path(work), Path(out_html), checks
        rcfg = cfg.get("report", {}) or {}
        self.plotlyjs = (plotlyjs or rcfg.get("html_plotlyjs") or "embed").lower()
        self.project = cfg.get("project_name", "hull")
        from .report_cover import cover_details

        self.cover_info = cover_details(cfg, base=self.work)          # the same cover texts and logo as the PDF report
        self.title, self.client, self.author, self.date = (self.cover_info[k] for k in ("title", "client", "author", "date"))
        self.results = _load(self.work / "post" / "resistance_results.json") or {}
        self.sweep = _load(self.work / "sweep" / "sweep_results.json")
        self.refine = _load(self.work / "refine" / "refinement_results.json")
        self.params = _load(self.work / "hydro" / "hull_params.json") or {}
        self.mesh_manifest = _load(self.work / "mesh" / "mesh_manifest.json") or {}
        self.solver_manifest = _load(self.work / "solver" / "solver_manifest.json") or {}
        self.figs: List[Fig] = []
        self.sections: List[tuple] = []        # (anchor, title, html)
        self._pv: Optional[Dict[str, dict]] = None   # interactive views on the geometry, built once
        self._hist: Optional[Dict[str, np.ndarray]] = None
        self._sm: Optional[bool] = None

    # ------------------------------------------------------------------ pieces
    def add_fig(self, fig: Optional[Fig]) -> str:
        if fig is None:
            return ""
        self.figs.append(fig)
        return fig.html()

    def add_section(self, anchor: str, title: str, body: str) -> None:
        if body.strip():
            self.sections.append((anchor, title, body))

    def image(self, path, caption: str) -> str:
        src = _b64_image(path, self.work)
        if not src:
            return ""
        guide = _engineering_note_for_visual(str(path), caption, "img")
        return (
            f'<figure class="image"><img src="{src}" alt="{_esc(caption)}" loading="lazy">'
            f'<figcaption>{_esc_caption(caption)}</figcaption>'
            f'<div class="eng-reading-note"><strong>Engineering Note:</strong>{_esc(guide)}</div>'
            f'</figure>'
        )

    def _fluent_version(self) -> str:
        for line in self.solver_manifest.get("log", []):
            if str(line).startswith("Fluent "):
                return str(line)[len("Fluent "):].strip()
        return "Version not recorded"

    # ------------------------------------------------------------------ sections
    def cover(self) -> str:
        r = self.results
        sp, h = r.get("speed", {}), r.get("hydrostatics", {})
        ci = self.cover_info
        rows = [[_esc(a), _esc(b)] for a, b in ci["rows"] if a not in ("Prepared by", "Checked by", "Approved by", "Date")]
        if h:
            rows += [["Hull", _esc(str((self.cfg.get("hull", {}) or {}).get("file", "")))], ["Waterline length", f"{h.get('LWL', 0):.4g} m"], ["Draft", f"{h.get('T', 0):.4g} m"],
                     ["Displacement", f"{h.get('DISP', 0) / 1000:.4g} t"], ["Wetted surface", f"{h.get('WSA', 0):.4g} m²"]]
        if sp:
            rows.append(["Speed", f"{sp.get('V', 0):.4g} m/s ({sp.get('knots', 0):.3g} kn), Fn {sp.get('Fn', 0):.4f}, Re {sp.get('Re', 0):.3g}"])
        if self.sweep:
            rows.append(["Speed sweep", f"{self.sweep.get('n_speeds')} speeds on one mesh"])
        if self.refine:
            rows.append(["Mesh study", f"{len(self.refine.get('levels', []))} levels (GCI)"])
        rows += [["Solver", _esc(self._fluent_version())],
                 ["Domain", f"{_esc(str((r.get('symmetry') or {}).get('domain') or (self.cfg.get('domain', {}) or {}).get('symmetry', 'half')))} domain"],
                 ]
        rows += [[_esc(a), _esc(b)] for a, b in ci["rows"] if a in ("Prepared by", "Checked by", "Approved by")] + [["Run folder", _esc(str(self.work))]]
        src = _b64_image(ci["logo"]) if ci.get("logo") is not None else ""
        logo = (f'<div class="client-logo" style="text-align:right;margin:10px 0 2px"><img src="{src}" alt="{_esc(ci["client"] or "client")} logo" '
                f'style="max-height:84px;max-width:220px"></div>') if src else ""
        return (f'<section class="cover" id="top"><div class="band"><div class="kicker">ADRITI TECHNO ENGINEERING · CFD REPORT · INTERACTIVE</div>'
                f'<h1>{_esc(self.title)}</h1><div class="sub">{_esc(ci["subline"])}</div></div>' + logo + table(rows) + "</section>")

    def summary(self) -> str:
        r = self.results
        parts = []
        if not r:
            parts.append("<p>No post-processed single-speed result was found in this run folder.</p>")
        else:
            from . import sanity as _sanity

            _sv = _sanity.of(r)
            if _sv["verdict"] != "plausible":
                bad = _sv["verdict"] == "invalid"
                parts.append(f'<div class="callout{" invalid" if bad else ""}"><div class="label">{"NOT VALID" if bad else "CHECK"}</div>'
                             f'<div class="text">{_esc(_sv["summary"])}</div></div>')
            fs, hm, sp = r["full_ship"], r.get("holtrop_mennen") or {}, r["speed"]
            hm_ct = hm.get("C_T")
            hm_ct_ok = isinstance(hm_ct, (int, float)) and math.isfinite(float(hm_ct)) and float(hm_ct) != 0.0
            dev = 100.0 * (float(fs["C_T"]) - float(hm_ct)) / float(hm_ct) if hm_ct_ok else None
            hm_clause = (
                f" Holtrop-Mennen gives C<sub>T</sub> = {float(hm_ct):.5f}; the CFD lies {dev:+.1f} % from it."
                if (hm_ct_ok and dev is not None and math.isfinite(dev))
                else ""
            )
            text = (f"At {_fmt(sp.get('V'), 4)} m/s (Fn {_fmt(sp.get('Fn'), 4)}) the hull has a total resistance of <b>{_fmt(fs.get('R_total'), 4)} N</b> "
                    f"(C<sub>T</sub> = {_fmt(fs.get('C_T'), 5)}, effective power {_fmt(fs.get('P_E'), 4)} W). The frictional part is C<sub>F</sub> = {_fmt(fs.get('C_F'), 5)} "
                    f"(ITTC-57: {_fmt(fs.get('C_F_ittc57'), 5)}), the pressure part C<sub>P</sub> = {_fmt(fs.get('C_P'), 5)}."
                    + hm_clause)
            from .post_pyfluent import headline_note

            sw = headline_note(r)
            if sw:
                text += " " + _esc(sw).replace("R_T", "R<sub>T</sub>")
            yp = (r.get("yplus") or {}).get("stats") or {}
            if yp.get("area_weighted_mean") is not None:
                text += f" Wall y+ on the hull averages {yp['area_weighted_mean']:.0f}"
                fib = yp.get("fraction_in_band")
                if isinstance(fib, (int, float)) and not math.isnan(fib):
                    text += f" with {100 * fib:.0f} % of the wetted area inside the target band"
                text += "."
            wk = r.get("nominal_wake") or {}
            if wk.get("w_nominal") is not None:
                text += f" The nominal wake fraction at the propeller plane is w<sub>n</sub> = {wk['w_nominal']:.3f}."
            if r.get("iterations"):
                from .convergence import run_outcome

                how = run_outcome(self._stopped(), r["iterations"], (self.cfg.get("solver") or {}).get("iterations"))
                text += f" {r['iterations']} iterations" + ("." if how.startswith("the configured") else f" ({_esc(how)}).")
            parts.append(f'<div class="callout"><div class="label">BOTTOM LINE</div><div class="text">{text}</div></div>')
        if self.sweep and self.sweep.get("rows"):
            rows = self.sweep["rows"]
            parts.append(f"<p>The speed sweep covers {len(rows)} speeds from {rows[0]['V_ms']:.3g} to {rows[-1]['V_ms']:.3g} m/s "
                         f"(Fn {rows[0]['Fn']:.3f} .. {rows[-1]['Fn']:.3f}); R<sub>T</sub> rises from {rows[0]['R_T_N']:.4g} N to {rows[-1]['R_T_N']:.4g} N.</p>")
        if self.refine and (self.refine.get("gci") or {}).get("C_T") and "error" not in self.refine["gci"]["C_T"]:
            g = self.refine["gci"]["C_T"]
            if g.get("f_ext") is not None and g.get("gci_fine") is not None:
                parts.append(f"<p>The mesh refinement study shows {_esc(g['condition'])} with an observed order of {g['p']:.2f}; the Richardson-extrapolated "
                             f"C<sub>T</sub> is {g['f_ext']:.5f} and the numerical uncertainty of the fine-grid value is {100 * g['gci_fine']:.2f} % (GCI).</p>")
            elif g.get("gci_fine") is not None:
                parts.append(f"<p>The mesh refinement study shows {_esc(g['condition'])}; the numerical uncertainty of the fine-grid value is "
                             f"{100 * g['gci_fine']:.2f} % (oscillatory range).</p>")
            else:
                parts.append(f"<p>The mesh refinement study shows {_esc(g['condition'])}; Richardson extrapolation does not apply.</p>")
        return "\n".join(parts)

    def hull_section(self) -> str:
        h = self.results.get("hydrostatics") or self.params.get("hydrostatics")
        if not h:
            return "<p>Hydrostatics not available.</p>"
        rows = [["Waterline length L<sub>WL</sub>", f"{h['LWL']:.4g} m"], ["Beam at waterline B<sub>WL</sub>", f"{h['BWL']:.4g} m"], ["Draft T", f"{h['T']:.4g} m"],
                ["Displacement volume", f"{h['VOLM']:.4g} m³"], ["Displacement", f"{h['DISP'] / 1000:.4g} t"], ["Wetted surface", f"{h['WSA']:.4g} m²"],
                ["Waterplane area", f"{h['AWP']:.4g} m²"], ["Midship area", f"{h['AM']:.4g} m²"], ["LCB from midship", f"{h['LCB']:.4g} m ({h['LCB_pct']:+.2f} % L)"],
                ["KB / BM<sub>T</sub> / KM<sub>T</sub>", f"{h['VCB']:.4g} / {h['BMT']:.4g} / {h['KMT']:.4g} m"],
                ["C<sub>B</sub> / C<sub>P</sub> / C<sub>M</sub> / C<sub>WP</sub>", f"{h['CB']:.3f} / {h['CP']:.3f} / {h['CM']:.3f} / {h['CWP']:.3f}"],
                ["Freeboard", f"{h['freeboard']:.4g} m"]]
        adj = self.params.get("baseline_adjustment", {})
        seq_p = self.params.get("sequence") or {}
        if adj:
            trim0 = (seq_p.get("rest") or {}).get("trim_deg", adj.get("trim_deg", 0)) if seq_p else adj.get("trim_deg", 0)
            rows.append(["Static attitude", f"trim {trim0:g} deg, heel {adj.get('heel_deg', 0)} deg, drift {adj.get('drift_deg', 0)} deg"])
        from . import scene_words

        if seq_p.get("pose"):
            rows.append(["Solved at (mesh sequence)", _esc(scene_words.pose_words(seq_p))])
        fl = self.results.get("fluids") or self.params.get("fluids") or {}

        if fl:
            ww = scene_words.water(fl)
            rows.append(["Water", f"rho {fl['water']['rho']} kg/m³, mu {fl['water']['mu']} Pa·s" + (f"; {_esc(ww)}" if ww else "")])
        png = self.work / "hydro" / "hydrostatics.png"
        und = self.work / "hydro" / "hull_as_understood.png"
        return (table(rows, ["Quantity", "Value"]) + '<p class="caption">Hydrostatics computed on the closed hull surface at the design waterline (ITTC / SNAME hydrostatic particulars).</p>'
                + (self.image(und, _esc(scene_words.HULL_AS_UNDERSTOOD)) if und.is_file() else "")
                + (self.image(png, _esc(scene_words.HYDROSTATICS)) if png.is_file() else ""))

    def setup_section(self) -> str:
        from .scene_words import beach_words

        p = self.params
        if not p:
            return "<p>hull_params.json not found.</p>"
        if "domain" not in p or "mesh_sizes" not in p:
            return "<p>Domain and volume-mesh sizing parameters were not recorded in hull_params.json.</p>"
        d, s = p["domain"], p["mesh_sizes"]
        full = d.get("symmetry", "half") == "full"
        rows = [["Domain", f"{'full' if full else 'half'} domain: x {d['x_in']:.3g} .. {d['x_out']:.3g} m, y {d.get('y_min', 0.0):.3g} .. {d['y_max']:.3g} m, z {d['z_bottom']:.3g} .. {d['z_top']:.3g} m"],
                ["Bodies of influence", _esc("; ".join(f"{b['name']} ({b['shape']}, {b['size_mesh'] * 1e3:.3g} mm)" for b in d.get("bois", []) if b.get("enabled", True)))],
                ["Surface mesh", f"min {s['min_size'] * 1e3:.3g} mm, max {s['max_size'] * 1e3:.3g} mm, hull faces {s['face_size_ship'] * 1e3:.3g} mm, growth {s['growth_rate']}"],
                ["Free-surface prisms", f"{s['prism_layers']} layers, first {s['prism_first_height'] * 1e3:.3g} mm, growth {s['prism_growth']} (band {s['prism_band_thickness'] * 1e3:.1f} mm each side)"]]
        if s.get("hull_prisms_enabled"):
            rows.append(["Hull prisms (y+ calculator)", f"target y+ {s['hull_prism_target_yplus']:g} at {p['speed'].get('sizing_speed', p['speed']['V']):.3g} m/s → first height "
                         f"{s['hull_prism_first_height'] * 1e3:.3g} mm, {s['hull_prism_layers']} layers, growth {s['hull_prism_growth']}"])
        else:
            rows.append(["Hull prisms", "none (workshop mesh)"])
        scfg = self.cfg.get("solver", {}) or {}
        adv = {k: _esc(str(v)) for k, v in (scfg.get("advanced", {}) or {}).items()}      # configuration strings are user text
        rows += [["Solver", f"Fluent pressure-based steady, VOF {adv.get('vof_formulation', 'implicit')} ({adv.get('vof_scheme', 'compressive')}, {adv.get('interface_type', 'sharp')}"
                  f"{', anti-diffusion' if (scfg.get('advanced', {}) or {}).get('anti_diffusion', True) else ''}), open channel, {str(adv.get('turbulence_model', 'sst')).upper()}"],
                 ["Numerics", f"coupled pseudo-transient (factor {_esc(str(scfg.get('time_scale_factor', 0.1)))}), {adv.get('gradient_scheme', 'green-gauss-node-based')}, "
                  f"pressure {adv.get('pressure_scheme', 'modified-body-force-weighted')}, momentum {adv.get('momentum_scheme', 'second-order-upwind')}"],
                 ["Iterations", f"{scfg.get('iterations', 3000)} configured" + (f", {self.results['iterations']} run" if self.results.get("iterations") else "")],
                 ["Processes", f"solver {scfg.get('processor_count', '?')}, meshing {(self.cfg.get('mesh') or {}).get('processor_count', '?')}"],
                 ["Interface adaption", "on" if (scfg.get("interface_adaption", {}) or {}).get("enabled") else "off"],
                 ["Numerical beach", _esc(beach_words(self.solver_manifest.get("numerical_beach"), scfg))],
                 ["Reference values", f"area {p['reference_values']['area']:.4g} m² ({_esc(p['reference_values'].get('area_note', ''))}), V {p['speed']['V']:.4g} m/s, L {p['hydrostatics']['LWL']:.4g} m"]]
        if (self.results.get("mesh") or {}).get("cell_count"):
            rows.append(["Cells", f"{self.results['mesh']['cell_count']:,}"])
        return table(rows, ["Item", "Setting"])

    def mesh_section(self) -> str:
        man = self.mesh_manifest
        parts = []
        if man:
            st = man.get("stats") or {}
            rows = [["Mesh file", _esc(str(man.get("mesh_file", "")))], ["Cells", _fmt(man.get("cell_count"))],
                    ["Minimum orthogonal quality", _fmt(st.get("min_orthogonal_quality"), 3)]]
            for k, lab in (("max_skewness", "Maximum skewness"), ("surface_max_skewness", "Surface mesh maximum skewness"), ("min_quality", "Minimum cell quality")):
                if st.get(k) is not None:
                    rows.append([lab, _fmt(st.get(k), 3)])
            hp = man.get("hull_prisms") or {}
            rows.append(["Hull prism layers", f"{hp.get('layers')} × first height {hp.get('first_height_m', 0) * 1e3:.3g} mm (y+ {hp.get('target_yplus')})" if hp.get("enabled") else "none"])
            rows.append(["Working unit / size factor", f"{_esc(str(man.get('working_unit', '?')))} / {_esc(str(man.get('size_factor', 1.0)))}"])
            if man.get("boundaries"):
                rows.append(["Boundary types", _esc(", ".join(f"{k}: {v}" for k, v in man["boundaries"].items()))])
            parts.append(table(rows, ["Quantity", "Value"]))
        pics = (self.results.get("mesh_pictures") or {})
        caps = {"mesh_hull_surface": "Surface mesh on the hull (Fluent, final case).",
                "mesh_midplane_cut": "Volume mesh on the centre plane: free-surface prism band and hull prism layers.",
                "mesh_midship_cut": "Volume mesh on the midship section (x = 0).",
                "mesh_free_surface_cut": "Volume mesh on the still-water plane z = 0."}
        for key, cap in caps.items():                  # recorded path first, then the file next to the results (moved run folders)
            p = Path(pics[key]) if pics.get(key) else self.work / "post" / f"{key}.png"
            if not p.is_file():
                p = self.work / "post" / f"{key}.png"
            if p.is_file():
                parts.append(self.image(p, cap))
        parts.append('<p class="caption">The 3-D view in the results section shows the hull surface mesh as a wireframe (legend entry “surface mesh”).</p>')
        return "\n".join(parts)

    def results_section(self) -> str:
        r = self.results
        if not r:
            return "<p>No single-speed result in this run.</p>"
        fs, hm, fl = r["full_ship"], r.get("holtrop_mennen") or {}, r["fluent"]
        s_hm = float(hm.get("S") or fs.get("wetted_area") or 0.0)
        q_s = 0.5 * r["fluids"]["water"]["rho"] * r["speed"]["V"] ** 2 * s_hm
        hm_cr = (float(hm["C_T"]) - float(hm["cf"]) * float(hm["one_plus_k1"])) if (hm.get("C_T") is not None and hm.get("cf") and hm.get("one_plus_k1") is not None) else None
        hm_cw = (float(hm["R_W"]) / q_s) if (q_s and hm.get("R_W") is not None) else None
        at_est = r.get("attitude_estimate") or {}
        rows = [["C<sub>T</sub>", _fmt(fs.get("C_T")), _fmt(hm.get("C_T")), "Holtrop-Mennen"],
                ["C<sub>F</sub>", _fmt(fs.get("C_F")), _fmt(fs.get("C_F_ittc57")), "ITTC-57 line"],
                ["C<sub>P</sub> (pressure)", _fmt(fs.get("C_P")), "—", ""],
                ["C<sub>R</sub> = C<sub>T</sub> − C<sub>F</sub>", _fmt(fs.get("C_R")), _fmt(hm_cr), "Holtrop C_T − (1+k) C_F"],
                ["C<sub>W</sub> estimate", _fmt(fs.get("C_W_estimate")), _fmt(hm_cw), "Holtrop wave term"],
                ["(1 + k)", _fmt(fs.get("one_plus_k"), 4), _fmt(hm.get("one_plus_k1"), 4),
                 "given form factor (Holtrop's beside it)" if ((r.get("ittc78") or {}).get("one_plus_k_source") == "given") else "Holtrop form factor"],
                ["R<sub>T</sub> [N]", _fmt(fs.get("R_total"), 4), _fmt(hm.get("R_T"), 4), _esc(headline_words(r))],
                *[[a, b, c, _esc(d)] for a, b, c, d in swing_rows(r)],
                ["P<sub>E</sub> [W]", _fmt(fs.get("P_E"), 4), _fmt(hm.get("P_E"), 4), ""],
                ["Vertical force [N, up +] / pitch moment [N·m, bow up +]", f"{_fmt(fs.get('F_vertical'), 4)} / {_fmt(((r.get('moments_cg') or {}).get('M_hydrodynamic_about_cg') or [None, fs.get('M_pitch')])[1], 4)}",
                 "—", ("captive hull, still-water load removed; moment about " + ("the CG" if (r.get("moments_cg") or {}).get("about_cg", True) else "the LCG on the still waterline"))
                 if r.get("moments_cg") else "captive hull, buoyancy removed; moment about midship"],
                ["Sinkage / trim of the free hull [down + / bow down +]", (f"{_fmt(float(at_est['sinkage_m']) * 1e3, 3)} mm / {_fmt(at_est.get('trim_deg'), 3)} deg"
                                                                          if (at_est.get("sinkage_m") is not None and __import__("hullres.sanity", fromlist=["of"]).attitude_credible(r))
                                                                          else "not credible"), "—", "linear hydrostatic response"]]
        mc = fl.get("cm_pitch_centre")
        out = [table(rows, ["Quantity", "CFD", "Empirical", "Reference"]),
               f'<p class="caption">Fluent monitors: C<sub>d</sub> = {_fmt(fl.get("cd_drag"))}, C<sub>f</sub> = {_fmt(fl.get("cf_friction"))}'
               + (f', C<sub>m</sub> = {_fmt(fl.get("cm_pitch"))} about x {mc[0]:+.4g}, y {mc[1]:+.4g}, z {mc[2]:+.4g} m' if mc and fl.get("cm_pitch") is not None else "")
               + f'; reference area in the model {_fmt(fl.get("wetted_area_model"), 4)} m²'
               + (f", dynamic wetted area {_fmt(fl.get('wetted_area_dynamic_model'), 4)} m²" if fl.get("wetted_area_dynamic_model") else "")
               + f"; forces from the {_esc(fl.get('force_source'))}; {_esc((r.get('symmetry') or {}).get('domain', 'half'))} domain"
               + (f"; {_esc(__import__('hullres.scene_words', fromlist=['v_max']).v_max(r))}" if __import__('hullres.scene_words', fromlist=['v_max']).v_max(r) else "")
               + ".</p>"]
        hist = self._history()
        if not self._solver_matches():
            # a later solve rewrote the report file and the transcript: its monitors do not belong to these results
            out.append('<div class="callout"><div class="label">NOTE</div><div class="text">' + _esc(self._later_solve_note(hist)) + "</div></div>")
            return "\n".join(out)
        marks = self._marks()
        from .convergence import ConvergenceSettings
        from .histories import read_wall_time

        win = int(ConvergenceSettings.from_config(self.cfg).window)
        for f in fig_monitors(hist, marks, window=win):
            out.append(self.add_fig(f))
        out.append(self.add_fig(fig_shares(hist, win, marks)))
        out.append(self.add_fig(fig_wall_time(read_wall_time(self.work / "solver"))))
        rn = self.solver_manifest.get("report_names") or []
        trn = progress.latest_transcript(self.work / "solver")
        if trn is not None:
            out.append(self.add_fig(fig_residuals(progress.parse_transcript_file(trn, rn), marks)))
        return "\n".join(out)

    def _marks(self) -> Dict[str, Optional[int]]:
        cv = self.results.get("convergence") or {}
        return {"numerical": (cv.get("numerical") or {}).get("first_reached") or (cv.get("numerical") or {}).get("iteration"),
                "engineering": (cv.get("engineering") or {}).get("first_reached") or (cv.get("engineering") or {}).get("iteration")}

    def convergence_section(self) -> str:
        cv = self.results.get("convergence") or {}
        num, eng = cv.get("numerical") or {}, cv.get("engineering") or {}
        if not num and not eng:
            return ""
        scfg = self.cfg.get("solver", {}) or {}
        n_cfg = scfg.get("iterations")
        n_run = self.results.get("iterations")
        from .convergence import engineering_detail, mark_when, run_outcome

        how = run_outcome(self._stopped(), n_run, n_cfg)
        from .convergence import continued_words

        if continued_words(self.results):               # the solve was carried on from a saved state
            how += "; " + continued_words(self.results)
        from .convergence import retry_words

        if retry_words(self.results):                   # the solve went back to a healthy state after a blow-up
            how += "; " + retry_words(self.results)
        rows = [["Numerical mark", "reached" if num.get("converged") else "not reached", mark_when(num),
                 f"every scaled residual below {num.get('target', 1e-3):g}" + (f"; last maximum {num['residual_max']:.2e} ({_esc(str(num.get('worst_equation')))})" if num.get("residual_max") is not None else "")],
                ["Engineering mark", "reached" if eng.get("converged") else "not reached", _esc(mark_when(eng)),
                 f"{_esc(str(eng.get('quantity')))} within {eng.get('tolerance_pct', 0.5):g} % over {eng.get('window', 200)} iterations" + _esc(engineering_detail(eng))],
                ["Stop policy", _esc(str(cv.get("stop_on", "none"))), "—", {"none": "run the full iteration count", "numerical": "stop at the numerical mark", "engineering": "stop at the engineering mark",
                                                                             "either": "stop at the first mark", "both": "stop when both marks are reached"}.get(str(cv.get("stop_on", "none")), "")],
                ["Run", _esc(how), f"{n_run} iterations" + (f" of {n_cfg} configured" if n_cfg else "") if n_run else "—", ""]]
        html = table(rows, ["Mark", "Status", "Iteration", "Criterion"], status_col=None)
        html = html.replace("<td>reached</td>", f'<td class="status" style="background:{GREEN}">REACHED</td>').replace("<td>not reached</td>", f'<td class="status" style="background:{AMBER}">NOT REACHED</td>')
        from .convergence import ConvergenceSettings, narrative_from_state

        said = narrative_from_state(cv, ConvergenceSettings.from_config(self.cfg))
        if said:
            html += ('<div class="callout"><div class="label">WHAT THE CHECKS SAY</div><div class="text">' + _esc(" ".join(said)) + "</div></div>")
        return html + '<p class="caption">The same two marks are shown live next to the progress bar in the GUI (and in progress.json); the dashed lines in the monitor and residual charts mark the iteration at which each was first reached.</p>'

    def _history(self) -> Dict[str, np.ndarray]:
        if self._hist is None:
            from .post_pyfluent import parse_report_file

            rf = self.work / "solver" / "coefficients.out"
            self._hist = parse_report_file(rf) if rf.exists() else {}
        return self._hist

    def _solver_matches(self) -> bool:
        """Whether solver/ (report file, newest transcript) still belongs to these results."""
        if self._sm is None:
            from .convergence import history_matches

            trn = progress.latest_transcript(self.work / "solver")
            self._sm = history_matches(self.results or {}, self._history(), trn.name if trn is not None else None)
        return self._sm

    def _stopped(self):
        from .convergence import results_stopped

        return results_stopped(self.results, self.solver_manifest, self._solver_matches())

    def _later_solve_note(self, hist: Dict[str, np.ndarray]) -> str:
        n_hist = len(next(iter(hist.values()))) if hist else 0
        n_post = (self.results or {}).get("iterations")
        man = self.solver_manifest or {}
        cdf = man.get("case_data_final")
        head = (f"The solver folder holds a later solve ({n_hist} rows in its report file) than the one these results come from "
                f"({n_post} iterations); its monitor and residual histories are not shown with these results.")
        if man.get("stopped") == "discard":
            return head + " That solve was stopped and discarded: nothing of it is kept."
        if cdf and Path(str(cdf)).exists():
            return head + " Run the post stage to report that solve."
        return head + (" That solve wrote no case and data (stopped, crashed or terminated, or only set up): run the solve and post stages "
                       "again to report a new solve.")

    # ------------------------------------------------------------------ results on the geometry, stability, moments
    def _fresh(self, key: str) -> bool:
        """Whether the latest post-processing wrote this output (its key is in the results); files of
        an earlier post run are not shown as this run's.  A folder without results keeps the files."""
        return bool(self.results.get(key)) or not self.results

    def _views_made(self) -> Dict[str, dict]:
        from . import cfd_views

        return cfd_views.available(self.work) if self._fresh("cfd_views") else {}

    def _plotly_views(self) -> Dict[str, dict]:
        """Interactive versions of the views on the geometry (cfd_views.py), built once."""
        if self._pv is None:
            self._pv = {}
            if not (self._fresh("surfaces_3d") and self._fresh("cfd_views")):    # post.cfd_views false: no views, as in the PDF
                return self._pv
            try:
                from . import cfd_views

                d = cfd_views.load(self.work, self.results or None, self.params or None)
                if d is not None:
                    self._pv = {k: v for k, v in cfd_views.plotly_views(d, _layout).items() if isinstance(v, dict) and v.get("data")}
            except Exception as exc:                     # an older export: the PNG views of the post stage are used
                print(f"[report] interactive views on the geometry skipped: {exc}")
        return self._pv

    def _view_fig(self, key: str) -> str:
        """An interactive view on the geometry, else its PNG from the post stage, else nothing."""
        f = self._plotly_views().get(key)
        if f:
            return self.add_fig(Fig(f["id"], f["title"], f["data"], f["layout"], _esc(f.get("caption", ""))))
        v = self._views_made().get(key)
        return self.image(v["png"], f"{_esc(v.get('title', ''))}. {_esc(v.get('caption', ''))}") if v else ""

    def views_section(self) -> str:
        made = self._views_made()
        out = []
        if "render_above" in made:
            out.append(self.image(made["render_above"]["png"], _esc(made["render_above"]["caption"])))
        for key in ("hull_cp", "hull_friction", "resistance_x", "flow_mid"):
            out.append(self._view_fig(key))
        if "render_hull" in made:
            out.append(self.image(made["render_hull"]["png"], _esc(made["render_hull"]["caption"])))
        body = "\n".join(o for o in out if o)
        if not body:
            return ""
        return ("<p>The solution drawn on the hull, its waterline and its sections; hover over the charts for the values. The wave pattern with the "
                "Kelvin wedge and the wave cuts are in the wave section, the propeller plane with the disk in the wake section.</p>\n" + body)

    def flow_section(self) -> str:
        """The flow around the hull read back from the case and data (flow_views.py): PNG views."""
        from .flow_views import KEYS

        made = self._views_made()
        out = []
        for key in ("render_streamlines",) + tuple(k for k in KEYS if k != "render_streamlines"):
            v = made.get(key)
            if not v:
                continue
            out.append(self.image(v["png"], f"{_esc(v.get('title', ''))}. {_esc(v.get('caption', ''))}"))
            if v.get("png_stern"):
                ps = Path(v["png"]).with_name(Path(v["png_stern"]).name)
                if ps.is_file():
                    out.append(self.image(str(ps), "The same streamlines seen from below the stern quarter."))
        body = "\n".join(o for o in out if o)
        if not body:
            return ""
        return ("<p>" + _esc("The flow around the hull, read back from the saved case and data of the solve: the streamlines past the hull, the flow "
            "through transverse sections with the secondary flow and the axial vorticity of the bilge vortices, the centre plane with "
            "the pressure of the flow, horizontal planes at four depths, the flow into the propeller disk and the boundary layer on "
            "the side. Velocities are divided by the ship speed V. It is the flow of the last iteration saved: read it together "
            "with the convergence marks.") + "</p>\n" + body)

    def stability_section(self) -> str:
        r = self.results or {}
        stab = r.get("stability") or self.params.get("stability")
        hyd = r.get("hydrostatics") or self.params.get("hydrostatics")
        if not stab or not hyd:
            return ""
        from . import stability as stab_mod

        hyd = (stab.get("frame") or {}).get("hydrostatics") or hyd
        out = [table([[_esc(k), _esc(v)] for k, v in stab_mod.rows_particulars(hyd, stab)], ["Quantity", "Value"])]
        if stab.get("inputs") and stab_mod.inputs(self.cfg) != stab["inputs"]:
            out.append('<div class="callout"><div class="label">NOTE</div><div class="text">These values are for the centre of gravity of the '
                       "post-processing run; the project's centre of gravity has changed since. Re-run the post stage for the new one.</div></div>")
        for w in (stab.get("static") or {}).get("warnings") or []:
            out.append(f'<div class="callout"><div class="label">CHECK</div><div class="text">{_esc(w)}</div></div>')
        for fn in (stab_mod.plotly_gz, stab_mod.plotly_curves):
            try:
                f = fn(stab, _layout)
            except Exception as exc:
                f = None
                print(f"[report] stability chart skipped: {exc}")
            if f:
                out.append(self.add_fig(Fig(f["id"], f["title"], f["data"], f["layout"], _esc(f.get("caption", "")))))
        out.append('<p class="caption">LCG and LCB from midship, positive forward; KG and KB above the keel; heel starboard down. The righting arms come '
                   "from the closed hull at fixed trim; the areas under the curve are in m·rad at the scale of the hull (model scale for a model).</p>")
        return "\n".join(out)

    def moments_section(self) -> str:
        r = self.results or {}
        m, at = r.get("moments_cg"), r.get("attitude_estimate") or {}
        if not m:
            return ""
        nan = float("nan")
        rp = m["reference_point_cfd"]
        mt, mb, mh = m["M_total_about_cg"], m["M_buoyancy_about_cg"], m["M_hydrodynamic_about_cg"]
        full = (r.get("symmetry") or {}).get("domain") == "full"
        ref = "the CG" if m.get("about_cg", True) else "the reference point"
        rows = [["Reference point", f"{_esc(m['reference'])}: x {rp[0]:+.4g}, y {rp[1]:+.4g}, z {rp[2]:+.4g} m (CFD frame)"],
                ["Resistance R<sub>T</sub>", f"{m['F_total'][0]:.4g} N"],
                ["Vertical force: total / still water / hydrodynamic", f"{m['F_total'][2]:.4g} / {m['buoyancy_at_rest']:.4g} / {m['F_hydrodynamic'][2]:.4g} N (up +)"],
                ["Still-water load", _esc(m.get("still_water_source") or "rho g V of the hydrostatics")],
                [f"Pitch moment about {ref}: total / still water / hydrodynamic", f"{mt[1]:.4g} / {mb[1]:.4g} / {mh[1]:.4g} N·m (bow up +)"],
                ["Tow or thrust force", f"horizontal, {_esc(m.get('tow_source') or '')}"
                 + (f" ({m['tow_height_above_keel']:.4g} m above the keel)" if m.get("tow_height_above_keel") is not None else "")
                 + f"; its moment about {ref} {m['M_tow_about_cg'][1]:.4g} N·m"],
                [f"Trimming moment about {ref}", f"{m['M_trim_about_cg']:.4g} N·m (bow up +)"]]
        if m.get("C_M_pitch_cg") is not None:
            rows.append([f"C<sub>M</sub> about {ref} = M / (½ρV²SL)", f"{m['C_M_pitch_cg']:.4g}"])
        if full:
            rows += [["Side force", f"{m['F_hydrodynamic'][1]:.4g} N"], [f"Roll / yaw moment about {ref}", f"{mh[0]:.4g} / {mh[2]:.4g} N·m"]]
        if at and not __import__("hullres.sanity", fromlist=["of"]).attitude_credible(r):
            rows += [["Sinkage and trim of the free hull", "not shown: the estimate lies outside the physical sanity limits"]]
        elif at:
            def _fa_h(val: Any, scale: float = 1.0) -> str:
                if val is None:
                    return "—"
                try:
                    fv = float(val) * scale
                    return f"{fv:.3g}" if math.isfinite(fv) else "—"
                except (TypeError, ValueError):
                    return "—"

            rows += [["Sinkage of the free hull: midship / LCF / FP / AP", f"{_fa_h(at.get('sinkage_m'), 1e3)} / {_fa_h(at.get('sinkage_lcf_m'), 1e3)} / "
                      f"{_fa_h(at.get('sinkage_fp_m'), 1e3)} / {_fa_h(at.get('sinkage_ap_m'), 1e3)} mm (down +)"],
                     ["Trim of the free hull", f"{_fa_h(at.get('trim_deg'))} deg (bow down +), {_fa_h(at.get('trim_m'), 1e3)} mm over the length; "
                      f"stiffness {_esc(at.get('stiffness') or '—')}"]]
            if at.get("static_trim_deg") is not None and isinstance(at["static_trim_deg"], (int, float)) and math.isfinite(float(at["static_trim_deg"])) and abs(float(at["static_trim_deg"])) > 1e-6:
                rows.append(["Trim at rest from the CG / total", f"{_fa_h(at.get('static_trim_deg'))} / {_fa_h(at.get('total_trim_deg'))} deg"])
            if at.get("heel_deg") is not None:
                rows.append(["Heel of the free hull", f"{_fa_h(at.get('heel_deg'))} deg (starboard down +)"])
        out = [table(rows, ["Quantity", "Value"])]
        if at.get("note"):
            out.append(f'<p class="caption">{_esc(at["note"])}</p>')
        figs = {Path(f).name: f for f in r.get("figures", [])}
        if "attitude_history.png" in figs and __import__("hullres.sanity", fromlist=["of"]).attitude_credible(r):
            from . import scene_words

            out.append(self.image(figs["attitude_history.png"], _esc(scene_words.attitude_caption(r))))
        return "\n".join(out)

    def sequence_section(self) -> str:
        sq = (self.results or {}).get("sequence") or {}
        if not sq.get("levels"):
            return ""
        from . import scene_words

        rows = [[_esc(scene_words.level_label(r)), f"{r['factor']:.3g}", _fmt(r.get("cell_count")), _fmt(r.get("iterations")), _esc(scene_words.wall(r.get("wall_s"))),
                 _esc(scene_words.started_words(r)), _fmt(r.get("C_T")), scene_words.attitude_pair(r.get("pose_sinkage_m"), r.get("pose_trim_deg")),
                 scene_words.attitude_pair(r.get("sinkage_m"), r.get("trim_deg"))] for r in sq["levels"]]
        out = [f"<p>{_esc(scene_words.sequence_intro(sq))}</p>",
               table(rows, ["Mesh", "Size factor", "Cells", "Iterations", "Wall time", "Started from", "C<sub>T</sub>", "Solved at (mm / deg)", "Free (mm / deg)"],
                     bold_first=False)]
        fc = scene_words.sequence_settled(sq)
        if fc:
            out.append(f'<p class="caption">{_esc(fc)}</p>')
        if sq.get("figure"):
            out.append(self.image(sq["figure"], _esc(scene_words.SEQUENCE_FIGURE)))
        return "\n".join(out)

    def three_d_section(self) -> str:
        surf = load_surfaces(self.work, use_npz=self._fresh("surfaces_3d"))
        fig = fig_3d(surf, self.results, self.params)
        if fig is None:
            return ""
        meta = surf.get("meta") or {}
        bits = []
        if surf.get("hull_vertices") is not None:
            bits.append(f"hull: {len(surf['hull_vertices']):,} vertices, {len(np.asarray(surf.get('hull_triangles', [])).reshape(-1, 3)):,} triangles")
        if surf.get("fs_vertices") is not None:
            bits.append(f"free surface: {len(surf['fs_vertices']):,} vertices")
        if surf.get("plane_points") is not None:
            bits.append(f"propeller plane: {len(surf['plane_points']):,} points")
        src = "post/surfaces_3d.npz" if (self.work / "post" / "surfaces_3d.npz").exists() else "the CSV / VTP files of the post stage"
        note = f'<p class="caption">Source: {src} ({"; ".join(bits)}).' + (" Field values are face averages moved to the vertices." if meta else "") + "</p>"
        return self.add_fig(fig) + note

    def wave_section(self) -> str:
        r = self.results
        if not r:
            return ""
        out = []
        wp = r.get("wave_profile")
        if wp:
            out.append(f"<p>The free surface along the hull rises to {wp['z_max'] * 1e3:.1f} mm at x = {wp['x_max_elevation']:.3g} m and falls to {wp['z_min'] * 1e3:.1f} mm "
                       f"({wp['n_points']} points on the iso-surface water fraction 0.5).</p>")
        L = float((r.get("hydrostatics") or {}).get("LWL", 1.0))
        out.append(self.add_fig(fig_wave_profile(self.work, L)))
        half = (r.get("symmetry") or {}).get("domain", "half") != "full"
        plan = self._view_fig("wave_plan")             # the wave pattern with the hull, the Kelvin wedge and the cuts
        out.append(plan or self.add_fig(fig_wave_contour(load_surfaces(self.work, use_npz=self._fresh("surfaces_3d")), half)))
        out.append(self._view_fig("wave_cuts"))
        figs = {Path(f).name: f for f in r.get("figures", [])}
        if "free_surface_profile.png" in figs:
            from . import scene_words

            out.append(self.image(figs["free_surface_profile.png"], _esc(scene_words.FREE_SURFACE)))
        if "fluent_wave_elevation_contour.png" in figs:
            out.append(self.image(figs["fluent_wave_elevation_contour.png"], "Fluent's own contour of the free-surface elevation (plan view)."))
        return "\n".join(out)

    def propulsion_section(self) -> str:
        """The propulsion chapter (hullres.propulsion_report), its sections as sub-headings."""
        from . import propulsion_report

        try:
            ch = propulsion_report.chapter(self.work, self.results)
        except Exception as exc:
            return f"<p>The propulsion chapter could not be made: {_esc(type(exc).__name__)}: {_esc(str(exc))}</p>"
        return self.chapter_html(ch)

    def theory_section(self) -> str:
        """Every theoretical and empirical result beside its CFD counterpart (hullres.theory)."""
        from . import theory

        try:
            ch = theory.chapter(self.work, self.results, None, self.cfg)
        except Exception as exc:
            return f"<p>The chapter could not be made: {_esc(type(exc).__name__)}: {_esc(str(exc))}</p>"
        if not ch:
            return ""
        return f"<p>{_esc(theory.INTRO)}</p>\n" + self.chapter_html(ch)

    def chapter_html(self, ch: list) -> str:
        """A report chapter's sections, each a sub-heading with its paragraphs, lists, call-outs, tables and figures."""
        out = []
        for sec in ch:
            out.append(f'<h3 id="{_esc(sec["id"])}">{_esc(sec["title"])}</h3>')
            for b in sec["blocks"]:
                k = b["kind"]
                if k == "p":
                    out.append(f"<p>{_esc(b['text'])}</p>")
                elif k == "bullets":
                    tag = "ol" if b.get("numbered") else "ul"
                    out.append(f"<{tag}>" + "".join(f"<li>{_esc(it)}</li>" for it in b["items"]) + f"</{tag}>")
                elif k == "callout":
                    out.append(f'<div class="callout{" invalid" if b.get("tone") == "danger" else ""}"><div class="label">{_esc(b["label"].upper())}</div>'
                               f'<div class="text">{_esc(b["text"])}</div></div>')
                elif k == "table":
                    if b.get("title") and b["title"] != sec["title"]:
                        out.append(f'<p class="table-title"><b>{_esc(b["title"])}</b></p>')
                    out.append('<div class="table-wrap">' + table([[_esc(c) for c in r] for r in b["rows"]], [_esc(h) for h in b["header"]]) + "</div>")
                elif k == "figure":
                    out.append(self.image(b["path"], _esc(b.get("caption") or "")))
        return "\n".join(out)

    def powering_section(self) -> str:
        p = (self.results or {}).get("powering") or {}
        if not p:
            return ""
        from . import scene_words

        out = [table([[_esc(a), _esc(b)] for a, b in scene_words.powering_rows(p)], ["Quantity", "Value"]),
               f'<p class="caption">{_esc(scene_words.POWERING_NOTE)}</p>']
        if p.get("figure"):
            out.append(self.image(p["figure"], "The rpm loop: the rate of revolutions, the thrust against the resistance less F_D, and the advance ratio."))
        return "\n".join(out)

    def propeller_design_section(self) -> str:
        from . import scene_words

        d = scene_words.design_data(self.results or {})
        if not d:
            return ""
        out = [table([[_esc(a), _esc(b)] for a, b in scene_words.propeller_design_rows(d)], ["Quantity", "Value"])]
        cands = scene_words.propeller_candidate_rows(d)
        if cands:
            out.append(table([[_esc(x) for x in row] for row in cands], scene_words.PROPELLER_CANDIDATE_HEADER))
        out.append(f'<p class="caption">{_esc(scene_words.PROPELLER_DESIGN_NOTE)}</p>')
        out.append(f'<p class="caption">{_esc(d.get("blade_number_note") or "")}</p>')
        if d.get("figure"):
            out.append(self.image(d["figure"], "The recommended propeller's open-water curves and operating point; eta_D and P_D per candidate."))
        return "\n".join(out)

    def yplus_section(self) -> str:
        yp = self.results.get("yplus") or {}
        st = yp.get("stats") or {}
        if not st or st.get("area_weighted_mean") is None:
            return ""
        pd = self.results.get("prism_design") or {}
        rows = [["Area-weighted mean y+", _fmt(st.get("area_weighted_mean"), 3)], ["Min / max", f"{_fmt(st.get('min'), 3)} / {_fmt(st.get('max'), 3)}"]]
        if st.get("p5") is not None:
            rows.append(["5 / 50 / 95 percentile", f"{st['p5']:.1f} / {st['p50']:.1f} / {st['p95']:.1f}"])
        rows.append(["Target / band", f"{_fmt(st.get('target'), 3)} / {st['band'][0]:g} .. {st['band'][1]:g}"])
        fib = st.get("fraction_in_band")
        if isinstance(fib, (int, float)) and not math.isnan(fib):
            rows.append(["Wetted area inside the band", f"{100 * fib:.0f} % (below {100 * st.get('fraction_below', 0):.0f} %, above {100 * st.get('fraction_above', 0):.0f} %)"])
        rows.append(["Verdict", _esc(str(yp.get("verdict", "unknown")))])
        if pd:
            rows.append(["Prism design", f"first height {pd['first_height'] * 1e3:.3g} mm for y+ {pd['target_yplus']:g} at {pd['speed']:.3g} m/s, {pd['n_layers']} layers, growth {pd['growth']}"])
        return (table(rows, ["Quantity", "Value"]) + self.add_fig(fig_yplus_hist(yp)) + self._view_fig("hull_yplus")
                + '<p class="caption">The hull coloured by y+ is the default field of the 3-D view above.</p>')

    def wake_section(self) -> str:
        wk = self.results.get("nominal_wake") or {}
        if wk.get("w_nominal") is None:
            return ""
        dk = wk["disk"]
        rows = [["Propeller plane", f"x = {dk['x']:.4g} m (behind midship), y = {dk['y']:.4g} m, z = {dk['z']:.4g} m"],
                ["Disk", f"D = {dk['diameter']:.4g} m, hub {dk['hub_diameter']:.4g} m, {dk['n_radial']} × {dk['n_circ']} polar cells"],
                ["Nominal wake fraction w<sub>n</sub>", f"{wk['w_nominal']:.4f} (mean u/V = {wk['u_mean_over_V']:.4f})"],
                ["r-weighted mean wake", f"{wk['w_r_weighted']:.4f}"], ["Local wake range", f"{wk['w_min']:.3f} .. {wk['w_max']:.3f}"],
                ["Plane points used", f"{wk['n_points']}" + (" (half model mirrored)" if wk.get("half_model_mirrored") else "")]]
        out = [table(rows, ["Quantity", "Value"])]
        for f in fig_wake(wk, self.work):
            out.append(self.add_fig(f))
        if wk.get("figure"):
            out.append(self.image(wk["figure"], "Axial velocity ratio u/V over the propeller disk and the circumferential mean wake (post-stage figure)."))
        out.append(self._view_fig("wake_plane"))
        return "\n".join(o for o in out if o)

    def sweep_section(self) -> str:
        s = self.sweep
        if not s or not s.get("rows"):
            return ""
        from .sweep import SELFPROP_HEADER, drag_notes, r_t0_notes, selfprop_table, values_to_check

        rows = [[f"{r['V_ms']:.4g}", f"{r['V_kn']:.3g}", f"{r['Fn']:.4f}", f"{r['Re']:.3g}", _fmt(r["C_T"]), _fmt(r["C_F"]), _fmt(r["C_P"]), _fmt(r["R_T_N"], 4),
                 _fmt(r["holtrop_R_T_N"], 4), _fmt(r.get("yplus_mean"), 3), _fmt(r.get("w_nominal"), 3), _esc(r.get("verdict") or "—")]
                for r in sorted(s["rows"], key=lambda q: q["V_ms"])]
        out = [table(rows, ["V m/s", "kn", "Fn", "Re", "C_T", "C_F", "C_P", "R_T N", "Holtrop R_T", "y+", "w_n", "Verdict"], bold_first=False, cls="compact"),
               f'<p class="caption">One mesh for all speeds, sized for {_fmt(s.get("sizing_speed"), 4)} m/s' + (" — the sweep was stopped by the user." if s.get("stopped") else ".")
               + (" R<sub>T</sub> and the coefficients: " + "; ".join(_esc(n) for n in drag_notes(s["rows"])) + "." if drag_notes(s["rows"]) else "") + "</p>"]
        sp = selfprop_table(s["rows"])
        if sp:
            out += ["<h3>Self-propulsion point at each speed</h3>",
                    table([[_esc(str(c)) for c in row] for row in sp], [_esc(str(h)) for h in SELFPROP_HEADER], bold_first=False, cls="compact"),
                    '<p class="caption">Model scale; T per propeller; the ship\'s delivered power in total. R<sub>T</sub> is the resistance the '
                    "post stage reads from the final bare-hull solution; R<sub>T0</sub> is the bare-hull resistance the self-propulsion point "
                    "uses: " + "; ".join(_esc(n) for n in r_t0_notes(s["rows"])) + ".</p>"]
        vc = values_to_check(s["rows"])
        if vc:
            out += ["<h3>Values to check</h3>", "<ul>" + "".join(f"<li>{_esc(v)}</li>" for v in vc) + "</ul>"]
        if self.params:
            for f in fig_sweep(s, self.cfg, self.params):
                out.append(self.add_fig(f))
        return "\n".join(out)

    def refine_section(self) -> str:
        s = self.refine
        if not s or not s.get("levels"):
            return ""
        from . import gci as gci_mod

        rows = [[_esc(str(r["level"])), f"{r['factor']:.3f}", _fmt(r.get("cell_count")), _fmt(r.get("C_T")), _fmt(r.get("C_F")), _fmt(r.get("C_P")), _fmt(r.get("R_T_N"), 4), _fmt(r.get("yplus_mean"), 3)]
                for r in s["levels"]]
        out = [table(rows, ["Level", "Size factor", "Cells", "C_T", "C_F", "C_P", "R_T N", "y+"])]
        for key, g in (s.get("gci") or {}).items():
            if "error" in g or key == "R_T_N":
                continue
            res = gci_mod.GCIResult(**g)
            out.append(f"<h3>Grid convergence index — {_esc(key)}</h3>" + table([[_esc(str(k)), _esc(str(v))] for k, v in gci_mod.summary_rows(res, key)]))
        out.append(self.add_fig(fig_refine(s)))
        return "\n".join(out)

    @staticmethod
    def _clean_vis_text(val: str) -> str:
        import re as _re

        s = str(val or "")
        for pat_s, repl_s in (
            (r"(?i)\.sqlite\b", ".db"),
            (r"(?i)\bsqlite\b", "run ledger"),
            (r"(?i)\bopenusd\b", "3D NURBS CAD"),
            (r"(?i)\.(?:usda|usdc)\b", ".step"),
            (r"(?i)\bpymoo\b", "Pareto"),
            (r"(?i)\bfidget\b", "implicit clearance"),
            (r"(?i)\bf-spline\b", "parametric B-spline"),
        ):
            s = _re.sub(pat_s, repl_s, s)
        return s

    def checks_section(self) -> str:
        chk = self.checks
        if chk is None:
            chk = _load(self.work / "checks" / "setup_checks.json")
        if not chk:
            return ""
        rows = [
            [
                c["status"],
                _esc(self._clean_vis_text(c["group"])),
                _esc(self._clean_vis_text(c["name"])),
                _esc(self._clean_vis_text(c["detail"])) + (f" → {_esc(self._clean_vis_text(c['fix']))}" if c.get("fix") else ""),
            ]
            for c in chk
        ]
        return table(rows, ["Status", "Area", "Check", "Detail"], status_col=0, bold_first=False, cls="compact")

    def files_section(self) -> str:
        rows = []
        for sub in ("hydro", "geometry", "mesh", "solver", "post", "sweep", "refine", "checks", "report"):
            d = self.work / sub
            if d.exists():
                files = sorted(p for p in d.rglob("*") if p.is_file())
                size = sum(p.stat().st_size for p in files)
                rows.append([sub, f"{len(files)} files, {size / 1e6:.1f} MB", _esc(str(d))])
        rows.append(["chart data", "CSV and JSON of every 2-D chart in this report (the 3-D surfaces are post/surfaces_3d.npz and the *.vtp files; the page downloads them too)",
                     _esc(str(self.out.parent / "data"))])
        return table(rows, ["Folder", "Content", "Path"])

    def config_appendix(self) -> str:
        import yaml

        txt = self._clean_vis_text(yaml.safe_dump(self.cfg, sort_keys=False, allow_unicode=True))
        return f"<details><summary>configuration that produced this run (YAML)</summary><pre>{_esc(txt)}</pre></details>"

    # ------------------------------------------------------------------ build
    def build(self) -> Path:
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.add_section("summary", "Summary", self.summary())
        self.add_section("hull", "Hull and loading condition", self.hull_section())
        self.add_section("stability", "Centre of gravity and stability", self.stability_section())
        self.add_section("setup", "Computational set-up", self.setup_section())
        self.add_section("mesh", "Mesh", self.mesh_section())
        self.add_section("results", "Resistance at the design speed", self.results_section())
        self.add_section("moments", "Forces and moments about the centre of gravity", self.moments_section())
        self.add_section("convergence", "Convergence marks", self.convergence_section())
        self.add_section("sequence", "Mesh sequence", self.sequence_section())
        self.add_section("cfd3d", "CFD solution in 3-D", self.three_d_section())
        self.add_section("views", "CFD results on the geometry", self.views_section())
        self.add_section("flow", "Flow around the hull", self.flow_section())
        self.add_section("waves", "Wave pattern and hull wave profile", self.wave_section())
        self.add_section("yplus", "Wall y+ on the hull", self.yplus_section())
        self.add_section("propulsion", "Propulsion", self.propulsion_section())
        self.add_section("wake", "Nominal wake at the propeller plane", self.wake_section())
        self.add_section("sweep", "Resistance curve (speed sweep)", self.sweep_section())
        self.add_section("refine", "Mesh refinement study", self.refine_section())
        self.add_section("theory", "Theory and CFD side by side", self.theory_section())
        self.add_section("checks", "Set-up checks", self.checks_section())
        self.add_section("files", "Files of this run", self.files_section())
        self.add_section("config", "Appendix — configuration", self.config_appendix())
        exports = []
        for f in self.figs:
            exports += f.write_exports(self.out.parent / "data")
        # report/data mirrors this report: chart exports of an earlier build that this one no longer
        # has (a chart that disappeared, the old 3-D export) would be read as current data
        keep = {Path(x).name for x in exports}
        for old in (self.out.parent / "data").glob("fig*.*"):
            if old.suffix.lower() in (".csv", ".json") and old.name not in keep:
                try:
                    old.unlink()
                except OSError:
                    pass
        page = self._page()
        try:
            self.out.write_text(page, encoding="utf-8")
        except PermissionError:                    # the previous page is locked by another program: write it under a new name
            alt = self.out.with_name(f"{self.out.stem}_{time.strftime('%Y%m%d_%H%M%S')}{self.out.suffix}")
            print(f"[report] {self.out.name} is locked by another program; this report is written as {alt.name}")
            alt.write_text(page, encoding="utf-8")
            self.out = alt
        return self.out

    def _plotly_tag(self) -> str:
        if self.plotlyjs == "cdn":
            # Explicit opt-in only. Match the installed Plotly version and retain
            # the embedded default for portable, offline reports.
            try:
                from plotly.offline import get_plotlyjs_version
            except ImportError:
                pass
            else:
                version = _esc(get_plotlyjs_version())
                return f'<script src="https://cdn.plot.ly/plotly-{version}.min.js" referrerpolicy="no-referrer"></script>'
        js = _plotlyjs_source()
        if js:
            return "<script>" + js + "</script>"
        print("[report] local plotly bundle not found; embedding air-gapped offline stub (zero external network calls).")
        return "<script>" + OFFLINE_PLOTLY_FALLBACK_JS + "</script>"

    def _page(self) -> str:
        r = self.results or {}
        tl_cards = _rtl.run_summary_metrics(r)
        tl_html = '<div class="status-card-grid">' + "".join(
            f"<div class='status-card {st_c.lower()}'><div class='tl-head'><span>{_esc(lb)}</span><span class='tl-badge'>{st_c}</span></div>"
            f"<div class='tl-val'>{_esc(vl)}</div><div class='tl-note'>{_esc(nt)}</div></div>"
            for lb, st_c, vl, nt in tl_cards
        ) + "</div>"

        l1_sec_html = ""
        l2_sec_html = ""
        l3_sec_html = ""
        for a, t, b in self.sections:
            if a == "summary":
                l1_sec_html += f'<section id="{a}"><div class="rule"></div><h2>{_esc(t)}</h2>{b}</section>'
            elif a in ("refine", "checks", "files", "config"):
                l3_sec_html += f'<section id="{a}"><div class="rule"></div><h2>{_esc(t)}</h2>{b}</section>'
            else:
                l2_sec_html += f'<section id="{a}"><div class="rule"></div><h2>{_esc(t)}</h2>{b}</section>'

        vv_rows_cfd = _rtl.run_screening_rows(r, self.params, self.mesh_manifest)
        vv_html_cfd = _rtl.render_ittc_vv_checklist_html(vv_rows_cfd)

        nav = (
            '<a href="#exec-summary" style="font-weight:700;color:#0f2942">Executive Summary</a>'
            '<a href="#technical-analysis" style="font-weight:700;color:#0284c7">Technical Analysis</a>'
            '<a href="#verification-compliance" style="font-weight:700;color:#059669">Numerical checks</a>'
            + "".join(f'<a href="#{a}">{_esc(t)}</a>' for a, t, _ in self.sections)
        )
        scripts = "".join(f.script() for f in self.figs)
        return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(self.title)}</title>
<style>{CSS}\n{_rtl.THREE_LAYER_CSS}</style>
{self._plotly_tag()}
</head><body>
<div class="spine"></div>
<nav class="toc"><div class="brand">ADRITI</div><div class="toc-title">{_esc(self.project)}</div>{nav}<a href="#top" class="top">↑ top</a></nav>
<main>
{_rtl.render_publication_banner_and_layer_bar()}
{self.cover()}

<div id="exec-summary" class="adriti-layer-container" data-dossier-layer="1">
  <section id="exec-overview">
    <div class="rule"></div>
    <h2>Executive Summary</h2>
    <p class="mono-prose">The run folder supplies these values for <strong>{_esc(self.project)}</strong>.
    Each badge covers only the criterion named below it. Check the convergence history and setup warnings before using the results.</p>
    {tl_html}
  </section>
  {l1_sec_html}
</div>

<div id="technical-analysis" class="adriti-layer-container" data-dossier-layer="2">
  <div class="mono-eq">
    ∂u_i/∂x_i = 0 ,   ρ(∂u_i/∂t + u_j ∂u_i/∂x_j) = −∂p/∂x_i + ∂/∂x_j[(μ + μ_t)2S_ij] + ρg_i ,   ∂α/∂t + u_j ∂α/∂x_j = 0 ,   C_TS = (1+k)C_FS + C_R + ΔC_F + C_AA + C_App
  </div>
  {l2_sec_html}
</div>

<div id="verification-compliance" class="adriti-layer-container" data-dossier-layer="3">
  <section id="ittc-vv-matrix"><div class="rule"></div><h2>Numerical checks and run evidence</h2>{vv_html_cfd}</section>
  {l3_sec_html}
</div>

<footer>{_esc(CONTACT)} · generated {_esc(self.date)} · Adriti Maritime Studio</footer>
</main>
<script>
{JS}
{scripts}
{_rtl.THREE_LAYER_JS}
</script>
</body></html>
"""


CSS = f"""
:root {{ --navy:{NAVY}; --amber:{AMBER}; --amber-light:{AMBER_LIGHT}; --ink:{INK}; --ink600:{INK_600}; --ink500:{INK_500}; --ink300:{INK_300}; --ink50:{INK_50}; --cream:{CREAM}; --navy50:{NAVY_50}; --navy200:{NAVY_200}; }}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{ margin: 0; font-family: Calibri, Carlito, "Segoe UI", sans-serif; font-size: 15px; line-height: 1.45; color: var(--ink); background: #fff; }}
.spine {{ position: fixed; left: 0; top: 0; bottom: 0; width: 10px; background: var(--navy); }}
nav.toc {{ position: fixed; left: 10px; top: 0; bottom: 0; width: 230px; padding: 22px 16px; background: var(--ink50); border-right: 1px solid var(--ink300); overflow-y: auto; font-size: 13px; }}
nav.toc .brand {{ font-weight: 700; letter-spacing: .12em; color: #2B2A29; font-size: 12px; }}
nav.toc .toc-title {{ font-family: Cambria, Caladea, Georgia, serif; font-weight: 700; color: var(--navy); font-size: 16px; margin: 6px 0 14px; word-break: break-word; }}
nav.toc a {{ display: block; color: var(--ink600); text-decoration: none; padding: 5px 8px; border-left: 3px solid transparent; }}
nav.toc a:hover {{ color: var(--navy); border-left-color: var(--amber); background: #fff; }}
nav.toc a.top {{ margin-top: 14px; color: var(--ink500); }}
main {{ margin-left: 240px; padding: 28px 40px 60px 40px; max-width: 1240px; }}
section {{ margin: 0 0 34px 0; }}
.rule {{ width: 48px; height: 4px; background: var(--amber); margin-bottom: 6px; }}
h1 {{ font-family: Cambria, Caladea, Georgia, serif; font-size: 32px; line-height: 1.15; margin: 10px 0 8px; color: #fff; }}
h2 {{ font-family: Cambria, Caladea, Georgia, serif; font-size: 23px; color: var(--navy); margin: 0 0 12px; }}
h3 {{ font-family: Cambria, Caladea, Georgia, serif; font-size: 17px; color: var(--navy); margin: 18px 0 8px; }}
.cover .band {{ background: var(--navy); color: #fff; padding: 22px 26px 20px; border-bottom: 6px solid var(--amber); margin-bottom: 18px; }}
.kicker {{ font-size: 12px; letter-spacing: .12em; font-weight: 700; color: var(--amber-light); }}
.cover .sub {{ font-size: 15px; opacity: .9; }}
.callout {{ display: grid; grid-template-columns: 120px 1fr; background: var(--navy); color: #fff; border-left: 6px solid var(--amber); padding: 14px 18px; margin: 10px 0 14px; }}
.callout .label {{ font-size: 12px; letter-spacing: .1em; font-weight: 700; color: var(--amber-light); padding-top: 3px; }}
.callout .text {{ font-size: 16px; line-height: 1.5; }}
.callout.invalid {{ background: #7f1d1d; border-left-color: #fca5a5; }}
.table-wrap {{ overflow-x: auto; max-width: 100%; }}
.table-title {{ margin: 10px 0 2px; }}
table.data {{ border-collapse: collapse; width: 100%; margin: 6px 0 12px; font-size: 14px; }}
table.data th, table.data td {{ padding: 7px 10px; border-bottom: 1px solid var(--ink300); text-align: left; vertical-align: top; }}
table.data thead th {{ background: var(--navy); color: #fff; font-size: 12px; letter-spacing: .06em; text-transform: uppercase; border-bottom: none; }}
table.data tbody th {{ font-weight: 700; width: 30%; }}
table.data tbody tr:nth-child(even) {{ background: var(--ink50); }}
table.data td.status {{ color: #fff; font-weight: 700; font-size: 12px; letter-spacing: .05em; text-align: center; white-space: nowrap; }}
table.data.compact th, table.data.compact td {{ padding: 5px 7px; font-size: 13px; }}
p.caption, figcaption {{ font-style: italic; color: var(--ink600); font-size: 13px; margin: 4px 0 12px; }}
p.small {{ font-size: 13px; color: var(--ink600); }}
figure {{ margin: 14px 0 18px; }}
figure.chart {{ border: 1px solid var(--ink300); background: #fff; }}
figure.chart .plot {{ width: 100%; }}
.chart-bar {{ display: flex; align-items: center; gap: 6px; padding: 6px 10px; background: var(--ink50); border-top: 1px solid var(--ink300); font-size: 12px; }}
.chart-bar .chart-title {{ color: var(--ink600); letter-spacing: .04em; text-transform: uppercase; font-weight: 700; font-size: 11px; }}
.chart-bar .spacer {{ flex: 1; }}
.chart-bar button {{ font: 700 11px Calibri, Carlito, sans-serif; letter-spacing: .08em; color: var(--navy); background: #fff; border: 1px solid var(--ink300); padding: 4px 10px; cursor: pointer; }}
.chart-bar button:hover {{ background: var(--navy50); }}
figure.image img {{ max-width: 100%; border: 1px solid var(--ink300); }}
details {{ margin: 8px 0; }} details summary {{ cursor: pointer; color: var(--navy); font-weight: 700; }}
pre {{ background: var(--ink50); border: 1px solid var(--ink300); padding: 12px; font: 12px Consolas, "DejaVu Sans Mono", monospace; overflow-x: auto; }}
footer {{ border-top: 1px solid var(--ink300); color: var(--ink500); font-size: 12px; padding-top: 10px; margin-top: 30px; }}
@media (max-width: 900px) {{ nav.toc {{ display: none; }} main {{ margin-left: 10px; padding: 16px; }} }}
@media print {{ nav.toc, .spine, .chart-bar {{ display: none; }} main {{ margin: 0; max-width: none; }} section {{ break-inside: avoid; }} }}
"""

JS = r"""
var HR = {figs: {}};
var HR_CONFIG = {responsive: true, displaylogo: false, modeBarButtonsToRemove: ['select2d', 'lasso2d'],
                 toImageButtonOptions: {format: 'png', scale: 2}};
function hrMirror(tr) {
  var m = JSON.parse(JSON.stringify(tr));
  if (m.y) { m.y = m.y.map(function (v) { return v === null ? null : -v; }); }
  if (m.type === 'mesh3d' && m.i && m.j) { var t = m.i; m.i = m.j; m.j = t; }   // keep the normals outward
  m.showlegend = false; m.name = (m.name || '') + ' (mirrored)';
  if (m.colorbar) { m.showscale = false; }
  return m;
}
function hrWire(tr, src) {                      // surface-mesh wireframe from edge indices into the hull vertices
  if (!tr || !tr._edges || !src || !src.x) { return tr; }
  var e = tr._edges, xs = [], ys = [], zs = [];
  for (var k = 0; k + 1 < e.length; k += 2) {
    var a = e[k], b = e[k + 1];
    xs.push(src.x[a], src.x[b], null); ys.push(src.y[a], src.y[b], null); zs.push(src.z[a], src.z[b], null);
  }
  tr.x = xs; tr.y = ys; tr.z = zs;
  return tr;
}
function hrPlot(id, fig) {
  var el = document.getElementById(id);
  if (!el) { return; }
  var data = fig.data.slice();
  for (var w = 0; w < data.length; w++) {
    if (data[w] && data[w]._edges) { data[w] = hrWire(data[w], data[data[w]._from || 0]); }
  }
  if (fig.layout && fig.layout._half) {
    for (var k = 0; k < 4; k++) {               // 0 hull, 1 free surface, 2 wireframe, 3 propeller plane -> 4..7 mirrored
      var src = data[k];
      var m = src ? hrMirror(src) : {type: 'scatter3d', x: [], y: [], z: [], visible: false, showlegend: false};
      if (src && src.visible === 'legendonly') { m.visible = 'legendonly'; }
      if (src) { src.legendgroup = m.legendgroup = 'pair' + k; }   // one legend click toggles the half and its mirror
      data.push(m);
    }
  }
  var layout = JSON.parse(JSON.stringify(fig.layout || {}));
  delete layout._half; delete layout._L;
  HR.figs[id] = {title: fig.title, data: data, layout: layout};
  Plotly.newPlot(id, data, layout, HR_CONFIG);
}
function hrRows(fig) {
  var heads = [], cols = [];
  fig.data.forEach(function (tr) {
    var name = tr.name || tr.type || 'trace';
    if (/mirrored/.test(name)) { return; }
    if ((tr.type === 'scatter' || tr.type === 'bar' || tr.type === 'scattergl') && tr.x) { heads.push(name + ': x', name + ': y'); cols.push(tr.x, tr.y); }
    else if ((tr.type === 'heatmap' || tr.type === 'contour') && tr.z) {
      var xs = [], ys = [], zs = [];
      for (var i = 0; i < tr.y.length; i++) { for (var j = 0; j < tr.x.length; j++) { xs.push(tr.x[j]); ys.push(tr.y[i]); zs.push(tr.z[i][j]); } }
      heads.push(name + ': x', name + ': y', name + ': z'); cols.push(xs, ys, zs);
    } else if ((tr.type === 'mesh3d' || tr.type === 'scatter3d') && tr.x && tr.x.length) {
      heads.push(name + ': x', name + ': y', name + ': z'); cols.push(tr.x, tr.y, tr.z);
      if (tr.intensity) { heads.push(name + ': ' + (tr.meta || tr._field || 'value')); cols.push(tr.intensity); }
      else if (tr.marker && Array.isArray(tr.marker.color)) { heads.push(name + ': value'); cols.push(tr.marker.color); }
    }
  });
  var n = 0; cols.forEach(function (c) { n = Math.max(n, c.length); });
  var rows = [heads];
  for (var r = 0; r < n; r++) { rows.push(cols.map(function (c) { return r < c.length && c[r] !== null && c[r] !== undefined ? c[r] : ''; })); }
  return rows;
}
function hrSave(name, text, mime) {
  var blob = new Blob([text], {type: mime});
  var a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 500);
}
function hrDownload(id, kind) {
  var fig = HR.figs[id];
  if (!fig) { return; }
  var el = document.getElementById(id);
  if (kind === 'png') { Plotly.downloadImage(el, {format: 'png', scale: 2, filename: id}); return; }
  if (kind === 'csv') {
    var rows = hrRows(fig);
    var csv = rows.map(function (r) { return r.map(function (v) { var s = String(v); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; }).join(','); }).join('\n');
    hrSave(id + '.csv', csv, 'text/csv;charset=utf-8'); return;
  }
  var traces = fig.data.filter(function (tr) { return !/mirrored/.test(tr.name || ''); }).map(function (tr) {
    var o = {}; Object.keys(tr).forEach(function (k) { if (['hovertemplate', 'line', 'marker', 'colorscale', 'colorbar', 'lighting', 'showscale', 'hoverinfo', 'text', 'customdata'].indexOf(k) < 0 && k[0] !== '_') { o[k] = tr[k]; } });
    if (tr.meta || tr._field) { o.field = tr.meta || tr._field; } return o;
  });
  hrSave(id + '.json', JSON.stringify({title: fig.title, traces: traces}, null, 1), 'application/json');
}
"""


def _plotlyjs_source() -> Optional[str]:
    """The minified Plotly.js shipped with the plotly package (the offline helper first, the
    package data file as the fall-back for releases without it), or None."""
    try:
        from plotly.offline import get_plotlyjs

        return get_plotlyjs()
    except Exception:
        pass
    try:
        from importlib import resources

        return resources.files("plotly").joinpath("package_data", "plotly.min.js").read_text(encoding="utf-8")
    except Exception:
        return None


def build_html_report(cfg: dict, work: str | Path, out_html: Optional[str | Path] = None, checks: Optional[List[dict]] = None, plotlyjs: Optional[str] = None) -> Path:
    work = Path(work)
    out = Path(out_html) if out_html else work / "report" / f"{cfg.get('project_name', 'hull')}_report.html"
    return HtmlReportBuilder(cfg, work, out, checks, plotlyjs).build()


if __name__ == "__main__":
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description="Interactive HTML report of a run folder")
    ap.add_argument("work_dir")
    ap.add_argument("--config", help="config YAML (default: <work_dir>/config_run.yaml)")
    ap.add_argument("--out")
    ap.add_argument("--plotlyjs", choices=["embed", "offline", "cdn"], help="embed local Plotly.js by default, or select cdn for a smaller report that needs internet access")
    a = ap.parse_args()
    cfg_path = Path(a.config) if a.config else Path(a.work_dir) / "config_run.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {"project_name": Path(a.work_dir).name}
    print(build_html_report(cfg, a.work_dir, a.out, plotlyjs=a.plotlyjs))
