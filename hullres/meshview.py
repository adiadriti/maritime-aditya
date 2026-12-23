"""
meshview.py — the surfaces and arbitrary 3D volume cross-section cuts of a Fluent HDF5 mesh (``.msh.h5``).

Fluent Meshing writes the volume mesh as an HDF5 file (``.msh.h5``).  Its boundary face zones AND
interior poly-hexcore / prism face zones can be read directly without launching Fluent:
- Boundary face zones: ``ship`` (hull surface), ``midplane`` (half-domain symmetry), ``interface``
  (still-water VOF plane), and ``inflow / outflow / side / top / bottom`` (outer tow-tank box).
- Arbitrary 3D volume cross-section cuts (``slice_volume_plane``): slices all boundary + interior
  3D cell faces straddling any plane ``x = const`` (transverse ship station / propeller plane),
  ``y = const`` (centerline in a full domain where ``midplane`` is absent, or off-center shaft buttock),
  or ``z = const`` (still waterline, shaft immersion, or keel depth).

Layout of the file (Fluent's common file format, checked on 2026 R1 meshes):

    meshes/1/nodes/coords/<k>              node coordinates of node zone k, in the working unit
    meshes/1/faces/zoneTopology/name       the face zone names, ';' separated, in section order
    meshes/1/faces/nodes/<k>/nnodes        nodes per face of face section k
    meshes/1/faces/nodes/<k>/nodes         their node numbers (1-based, over all node zones)
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Classic boundary face-zone groups (preserved for full backward compatibility)
GROUPS = (
    ("hull", "Hull surface", ("ship", "rotor_wall", "blade_wall")),
    ("centre", "Centre plane (cut through the volume mesh)", ("midplane", "mrf_interface")),
    ("water", "Still-water plane (cut through the volume mesh)", ("interface",)),
    ("outer", "Outer boundaries", ("inflow", "outflow", "side", "top", "bottom", "outer_slip")),
)
DEFAULT_GROUPS = ("hull", "centre", "water")

# Extended 8-group naval-architectural 3D mesh cut catalog
EXTENDED_GROUPS = (
    ("hull", "Hull Surface Mesh"),
    ("centre", "Y-Buttock / Centerline Cut"),
    ("water", "Z-Waterplane / Depth Cut"),
    ("station_x", "Transverse X-Station Cut"),
    ("stations_rake", "5-Frame Transverse Station Rake"),
    ("boi_zones", "BOI & Kelvin Wake Mesh Cut"),
    ("prop_disk", "Propeller Disk & Stern Cut"),
    ("outer", "Outer Tow-Tank Boundaries"),
)

UNIT_FACTOR = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254, "ft": 0.3048}

# Single-entry in-memory cache for interactive X/Y/Z slice slider scrubbing (up to 32M faces / ~8.5M cells on >=14 GB RAM workstations)
_SLICE_CACHE_LOCK = threading.Lock()
_SLICE_CACHE: Tuple[Optional[Tuple[str, int, float]], Optional[Dict[str, Any]]] = (None, None)


def _max_cacheable_faces() -> int:
    """Scale in-memory HDF5 face cache cap with physical RAM (32M faces ~ 720 MB on >=14 GB workstations)."""
    try:
        import ctypes

        class _MEMSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MEMSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            total_gb = st.ullTotalPhys / float(1024 ** 3)
            if total_gb >= 14.0:
                return 32_000_000
    except Exception:
        pass
    return 6_000_000


_MAX_CACHEABLE_FACES = _max_cacheable_faces()
_STREAM_CHUNK_FACES = 1_200_000


class MeshFileError(RuntimeError):
    """The mesh file cannot be read as a Fluent HDF5 mesh."""


def base_name(zone: str) -> str:
    """'ship.1' -> 'ship': Fluent numbers the pieces of a zone that the mesher split."""
    return re.sub(r"[.:]\d+$", "", str(zone)).strip().lower()


def group_of(zone: str) -> Optional[str]:
    b = base_name(zone)
    for key, _label, prefixes in GROUPS:
        if any(
            b == p or b.startswith(p + "_") or b.startswith(p + "-") or (p == "ship" and b.startswith("ship"))
            for p in prefixes
        ):
            return key
    return None


def _h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - the package is a dependency
        raise MeshFileError(
            f"the h5py package is needed to read the mesh file ({exc}); run launch.bat once, or Checks -> Install missing"
        ) from exc
    return h5py


def _names(ds) -> List[str]:
    raw = ds[0]
    text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, np.bytes_)) else str(raw)
    return [t for t in text.split(";")]


def list_zones(mesh_file: str | Path) -> List[Dict[str, Any]]:
    """The face zones of the mesh: ``[{"name", "group", "faces", "section"}]`` (the interior cell zones
    are left out here: they are the whole volume)."""
    h5py = _h5py()
    p = Path(mesh_file)
    if not p.is_file():
        raise MeshFileError(f"the mesh file is not there: {p}")
    try:
        with h5py.File(p, "r") as f:
            topo = f["meshes/1/faces/zoneTopology"]
            names = _names(topo["name"])
            lo, hi = np.asarray(topo["minId"][:], dtype=np.int64), np.asarray(topo["maxId"][:], dtype=np.int64)
    except (KeyError, OSError) as exc:
        raise MeshFileError(f"{p.name} is not a Fluent HDF5 mesh file this reader understands ({exc})") from exc
    out = []
    for i, name in enumerate(names):
        if base_name(name).startswith("interior-"):
            continue
        out.append({"name": name, "group": group_of(name), "faces": int(hi[i] - lo[i] + 1), "section": i + 1})
    return out


def read_surfaces(mesh_file: str | Path, groups: Sequence[str] = DEFAULT_GROUPS, unit: str = "m") -> Dict[str, Any]:
    """The boundary face zones of the chosen groups, in metres::

        {"groups": {key: {"label", "zones": [names], "points": (n, 3) float32, "faces": flat int array
                          (n, i0, i1, ..., the layout of a VTK polygon list), "n_faces", "mean_size"}},
         "cell_count", "face_count", "node_count", "unit", "bounds"}

    ``unit`` is the working unit the mesh was written in (the mesh manifest records it)."""
    h5py = _h5py()
    p = Path(mesh_file)
    zones = list_zones(p)
    factor = float(UNIT_FACTOR.get(str(unit).lower(), 1.0))
    wanted = [k for k, _l, _p in GROUPS if k in set(groups)]
    out: Dict[str, Any] = {"groups": {}, "unit": unit}

    # Fast path: reuse cached metres-scaled coordinates & face tables when already loaded!
    cached_vol = None
    with _SLICE_CACHE_LOCK:
        try:
            st_p = p.stat()
            ck = (str(p.resolve()), int(st_p.st_mtime_ns), round(float(factor), 9))
            if _SLICE_CACHE[0] == ck and _SLICE_CACHE[1] is not None:
                cached_vol = _SLICE_CACHE[1]
        except OSError:
            cached_vol = None

    if cached_vol is not None:
        coords_m = cached_vol["coords_m"]
        out["cell_count"] = int(cached_vol["cell_count"])
        out["face_count"] = int(cached_vol["face_count"])
        out["node_count"] = int(cached_vol["node_count"])
        bmin, bmax = cached_vol["bounds_min"], cached_vol["bounds_max"]
        out["domain_bounds"] = [float(v) for pair in zip(bmin, bmax) for v in pair]
        sec_by_idx = {s["section"]: s for s in cached_vol["sections"] if "section" in s}
        for key in wanted:
            label = next(lab for k, lab, _p in GROUPS if k == key)
            mine = [z for z in zones if z["group"] == key and z["section"] in sec_by_idx]
            if not mine:
                continue
            nn = np.concatenate([sec_by_idx[z["section"]]["nn"].astype(np.int64) for z in mine])
            nd = np.concatenate([sec_by_idx[z["section"]]["nd"].astype(np.int64) for z in mine])
            used, local = np.unique(nd, return_inverse=True)
            pts = coords_m[used].astype(np.float32)
            faces = _polygon_list(nn, local)
            out["groups"][key] = {
                "label": label,
                "zones": [z["name"] for z in mine],
                "points": pts,
                "faces": faces,
                "n_faces": int(len(nn)),
                "mean_size": _mean_face_size(pts, nn, local),
            }
        allp = [g["points"] for g in out["groups"].values()]
        if allp:
            a = np.vstack(allp)
            out["bounds"] = [float(v) for pair in zip(a.min(0), a.max(0)) for v in pair]
        else:
            out["bounds"] = list(out["domain_bounds"])
        return out

    try:
        with h5py.File(p, "r") as f:
            m = f["meshes/1"]
            out["cell_count"] = int(np.ravel(m.attrs.get("cellCount", [0]))[0])
            out["face_count"] = int(np.ravel(m.attrs.get("faceCount", [0]))[0])
            ntopo = m["nodes/zoneTopology"]
            n_zones = len(ntopo["id"])
            coords = np.concatenate(
                [np.asarray(m["nodes/coords"][str(k + 1)][:], dtype=np.float64) for k in range(n_zones)]
            )
            out["node_count"] = int(len(coords))
            c_min = (coords.min(axis=0) * factor).tolist() if len(coords) else [0.0, 0.0, 0.0]
            c_max = (coords.max(axis=0) * factor).tolist() if len(coords) else [0.0, 0.0, 0.0]
            out["domain_bounds"] = [float(v) for pair in zip(c_min, c_max) for v in pair]
            for key in wanted:
                label = next(lab for k, lab, _p in GROUPS if k == key)
                mine = [z for z in zones if z["group"] == key]
                if not mine:
                    continue
                nn = np.concatenate(
                    [np.asarray(m["faces/nodes"][str(z["section"])]["nnodes"][:], dtype=np.int64) for z in mine]
                )
                nd = (
                    np.concatenate(
                        [np.asarray(m["faces/nodes"][str(z["section"])]["nodes"][:], dtype=np.int64) for z in mine]
                    )
                    - 1
                )
                used, local = np.unique(nd, return_inverse=True)
                pts = (coords[used] * factor).astype(np.float32)
                faces = _polygon_list(nn, local)
                out["groups"][key] = {
                    "label": label,
                    "zones": [z["name"] for z in mine],
                    "points": pts,
                    "faces": faces,
                    "n_faces": int(len(nn)),
                    "mean_size": _mean_face_size(pts, nn, local),
                }
    except (KeyError, OSError, ValueError) as exc:
        raise MeshFileError(f"{p.name} could not be read ({exc})") from exc
    allp = [g["points"] for g in out["groups"].values()]
    if allp:
        a = np.vstack(allp)
        out["bounds"] = [float(v) for pair in zip(a.min(0), a.max(0)) for v in pair]
    elif "domain_bounds" in out:
        out["bounds"] = list(out["domain_bounds"])
    return out


def _load_or_cache_volume_tables(mesh_file: Path, factor: float) -> Optional[Dict[str, Any]]:
    """Load compact metres-scaled node coordinates & face tables into memory when ``face_count <= _MAX_CACHEABLE_FACES``."""
    global _SLICE_CACHE
    try:
        st = mesh_file.stat()
    except OSError as exc:
        raise MeshFileError(f"the mesh file is not there: {mesh_file}") from exc

    key = (str(mesh_file.resolve()), int(st.st_mtime_ns), round(float(factor), 9))
    with _SLICE_CACHE_LOCK:
        if _SLICE_CACHE[0] == key and _SLICE_CACHE[1] is not None:
            return _SLICE_CACHE[1]

    h5py = _h5py()
    try:
        with h5py.File(mesh_file, "r") as f:
            m = f["meshes/1"]
            cell_count = int(np.ravel(m.attrs.get("cellCount", [0]))[0])
            face_count = int(np.ravel(m.attrs.get("faceCount", [0]))[0])
            if face_count <= 0 or face_count > _MAX_CACHEABLE_FACES:
                return None

            ntopo = m["nodes/zoneTopology"]
            n_zones = len(ntopo["id"])
            coords_m = np.concatenate(
                [np.asarray(m["nodes/coords"][str(k + 1)][:], dtype=np.float32) * np.float32(factor) for k in range(n_zones)]
            )
            topo = m["faces/zoneTopology"]
            names = _names(topo["name"])
            sections: List[Dict[str, Any]] = []
            fn_grp = m["faces/nodes"]
            for idx, zname in enumerate(names):
                sec_key = str(idx + 1)
                if sec_key not in fn_grp:
                    continue
                sec_ds = fn_grp[sec_key]
                nn = np.asarray(sec_ds["nnodes"][:], dtype=np.uint8)
                if len(nn) == 0:
                    continue
                nd = np.asarray(sec_ds["nodes"][:], dtype=np.int32) - np.int32(1)
                st_dtype = np.uint32 if len(nd) < (2 ** 32 - 8) else np.int64
                starts = np.empty(len(nn), dtype=st_dtype)
                starts[0] = 0
                if len(nn) > 1:
                    if st_dtype == np.int64:
                        np.cumsum(nn[:-1], dtype=np.int64, out=starts[1:])
                    else:
                        starts[1:] = np.cumsum(nn[:-1], dtype=np.uint64).astype(np.uint32)
                sections.append({"section": idx + 1, "name": zname, "nn": nn, "nd": nd, "starts": starts})

            bmin = coords_m.min(axis=0).astype(float).tolist() if len(coords_m) else [0.0, 0.0, 0.0]
            bmax = coords_m.max(axis=0).astype(float).tolist() if len(coords_m) else [0.0, 0.0, 0.0]
            cached = {
                "cell_count": cell_count,
                "face_count": face_count,
                "node_count": int(len(coords_m)),
                "coords_m": coords_m,
                "bounds_min": bmin,
                "bounds_max": bmax,
                "sections": sections,
            }
    except (KeyError, OSError, ValueError) as exc:
        raise MeshFileError(f"{mesh_file.name} could not be read ({exc})") from exc

    with _SLICE_CACHE_LOCK:
        _SLICE_CACHE = (key, cached)
    return cached


def _slice_face_arrays(
    coords_m: np.ndarray,
    nn: np.ndarray,
    nd: np.ndarray,
    starts: np.ndarray,
    axis_idx: int,
    c_eff: float,
    c_snap: float,
    clip_box: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
) -> np.ndarray:
    """Vectorized plane-face intersection returning ``(2 * M, 3)`` float32 wireframe line-segment endpoints."""
    if len(nn) == 0 or len(nd) == 0:
        return np.empty((0, 3), dtype=np.float32)

    v_ax = coords_m[nd, axis_idx]
    f_min = np.minimum.reduceat(v_ax, starts)
    f_max = np.maximum.reduceat(v_ax, starts)
    hit = (f_min < c_eff) & (f_max > c_eff)
    if not np.any(hit):
        return np.empty((0, 3), dtype=np.float32)

    h_nn = nn[hit].astype(np.int64)
    h_st = starts[hit].astype(np.int64)
    k_hit = len(h_nn)
    e_tot = int(h_nn.sum())
    if e_tot < 2:
        return np.empty((0, 3), dtype=np.float32)

    loc_st = np.zeros(k_hit, dtype=np.int64)
    if k_hit > 1:
        np.cumsum(h_nn[:-1], out=loc_st[1:])
    f_id = np.repeat(np.arange(k_hit, dtype=np.int64), h_nn)
    off_f = np.arange(e_tot, dtype=np.int64) - loc_st[f_id]
    nxt_f = np.where(off_f + 1 < h_nn[f_id], off_f + 1, 0)

    ia = nd[h_st[f_id] + off_f]
    ib = nd[h_st[f_id] + nxt_f]

    da = coords_m[ia, axis_idx].astype(np.float64) - c_eff
    db = coords_m[ib, axis_idx].astype(np.float64) - c_eff
    cross = (da < 0.0) != (db < 0.0)
    if not np.any(cross):
        return np.empty((0, 3), dtype=np.float32)

    cf_id = f_id[cross]
    ca = coords_m[ia[cross]].astype(np.float64)
    cb = coords_m[ib[cross]].astype(np.float64)
    cda = da[cross]
    cdb = db[cross]
    denom = cdb - cda
    t = np.where(np.abs(denom) > 1e-30, -cda / denom, 0.5)
    pts = ca + t[:, None] * (cb - ca)
    pts[:, axis_idx] = c_snap

    counts = np.bincount(cf_id, minlength=k_hit)
    c_of_pt = counts[cf_id]
    segs_parts: List[np.ndarray] = []

    # 1. Convex / planar faces with exactly 2 edge crossings (~99.98% of all poly-hexcore & prism faces)
    mask2 = c_of_pt == 2
    if np.any(mask2):
        segs_parts.append(pts[mask2].astype(np.float32))

    # 2. Rare non-convex polyhedral faces with 4, 6, ... crossings: sort along principal tangent axis & pair
    multi_faces = np.nonzero((counts >= 4) & (counts % 2 == 0))[0]
    if len(multi_faces) > 0:
        axes_2d = [ax for ax in (0, 1, 2) if ax != axis_idx]
        for mf in multi_faces.tolist():
            f_pts = pts[cf_id == mf]
            span0 = float(np.ptp(f_pts[:, axes_2d[0]]))
            span1 = float(np.ptp(f_pts[:, axes_2d[1]]))
            sort_ax = axes_2d[0] if span0 >= span1 else axes_2d[1]
            order = np.argsort(f_pts[:, sort_ax])
            segs_parts.append(f_pts[order].astype(np.float32))

    if not segs_parts:
        return np.empty((0, 3), dtype=np.float32)

    segs = np.vstack(segs_parts) if len(segs_parts) > 1 else segs_parts[0]
    if clip_box is not None and len(segs) >= 2:
        b_lo = np.asarray(clip_box[0], dtype=np.float32)
        b_hi = np.asarray(clip_box[1], dtype=np.float32)
        mids = 0.5 * (segs[0::2] + segs[1::2])
        keep = np.all((mids >= b_lo) & (mids <= b_hi), axis=1)
        if not np.all(keep):
            segs = segs.reshape(-1, 2, 3)[keep].reshape(-1, 3)
    return segs


def slice_volume_plane(
    mesh_file: str | Path,
    axis: str,
    coord_m: float,
    *,
    unit: str = "m",
    clip_box: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Slice all interior & boundary 3D cells of ``mesh_file`` at ``axis = coord_m`` [metres].

    Returns::

        {"edges": (2 * n_segments, 3) float32,
         "n_segments": int,
         "mean_size": float [m],
         "coord_m": float,
         "axis": "x" | "y" | "z",
         "cell_count": int,
         "domain_bounds": [x0, x1, y0, y1, z0, z1]}
    """
    ax = str(axis).strip().lower()
    if ax not in ("x", "y", "z"):
        raise ValueError(f"slice axis must be 'x', 'y', or 'z' (got {axis!r})")
    axis_idx = {"x": 0, "y": 1, "z": 2}[ax]
    factor = float(UNIT_FACTOR.get(str(unit).lower(), 1.0))
    p = Path(mesh_file)

    cached = _load_or_cache_volume_tables(p, factor)
    seg_chunks: List[np.ndarray] = []

    if cached is not None:
        coords_m = cached["coords_m"]
        bmin, bmax = cached["bounds_min"], cached["bounds_max"]
        lo_ax, hi_ax = float(bmin[axis_idx]), float(bmax[axis_idx])
        span_ax = max(hi_ax - lo_ax, 1e-6)
        c_clamped = float(np.clip(coord_m, lo_ax + 2.0e-5 * span_ax, hi_ax - 2.0e-5 * span_ax))
        c_eff = c_clamped + 1.37e-6 * span_ax
        if c_eff >= hi_ax:
            c_eff = c_clamped - 1.37e-6 * span_ax
        for sec in cached["sections"]:
            sc = _slice_face_arrays(coords_m, sec["nn"], sec["nd"], sec["starts"], axis_idx, c_eff, c_clamped, clip_box)
            if len(sc) > 0:
                seg_chunks.append(sc)
        cell_count = int(cached["cell_count"])
        dom_bounds = [float(v) for pair in zip(bmin, bmax) for v in pair]
    else:
        # Low-memory streaming fallback for very large meshes (> 4.5M faces, e.g. 7M+ poly-hexcore cells)
        h5py = _h5py()
        try:
            with h5py.File(p, "r") as f:
                m = f["meshes/1"]
                cell_count = int(np.ravel(m.attrs.get("cellCount", [0]))[0])
                ntopo = m["nodes/zoneTopology"]
                n_zones = len(ntopo["id"])
                coords_m = np.concatenate(
                    [np.asarray(m["nodes/coords"][str(k + 1)][:], dtype=np.float32) * np.float32(factor) for k in range(n_zones)]
                )
                bmin = coords_m.min(axis=0).astype(float).tolist() if len(coords_m) else [0.0, 0.0, 0.0]
                bmax = coords_m.max(axis=0).astype(float).tolist() if len(coords_m) else [0.0, 0.0, 0.0]
                dom_bounds = [float(v) for pair in zip(bmin, bmax) for v in pair]
                lo_ax, hi_ax = float(bmin[axis_idx]), float(bmax[axis_idx])
                span_ax = max(hi_ax - lo_ax, 1e-6)
                c_clamped = float(np.clip(coord_m, lo_ax + 2.0e-5 * span_ax, hi_ax - 2.0e-5 * span_ax))
                c_eff = c_clamped + 1.37e-6 * span_ax
                if c_eff >= hi_ax:
                    c_eff = c_clamped - 1.37e-6 * span_ax

                names = _names(m["faces/zoneTopology/name"])
                fn_grp = m["faces/nodes"]
                for idx in range(len(names)):
                    sec_key = str(idx + 1)
                    if sec_key not in fn_grp:
                        continue
                    sec_ds = fn_grp[sec_key]
                    nn_all = np.asarray(sec_ds["nnodes"][:], dtype=np.uint8)
                    n_f = len(nn_all)
                    if n_f == 0:
                        continue
                    starts_all = np.empty(n_f, dtype=np.int64)
                    starts_all[0] = 0
                    if n_f > 1:
                        np.cumsum(nn_all[:-1], dtype=np.int64, out=starts_all[1:])
                    nodes_ds = sec_ds["nodes"]
                    for f0 in range(0, n_f, _STREAM_CHUNK_FACES):
                        f1 = min(f0 + _STREAM_CHUNK_FACES, n_f)
                        s0 = int(starts_all[f0])
                        s1 = int(starts_all[f1 - 1]) + int(nn_all[f1 - 1])
                        nd_chk = np.asarray(nodes_ds[s0:s1], dtype=np.int32) - np.int32(1)
                        st_chk = starts_all[f0:f1] - s0
                        sc = _slice_face_arrays(
                            coords_m, nn_all[f0:f1], nd_chk, st_chk, axis_idx, c_eff, c_clamped, clip_box
                        )
                        if len(sc) > 0:
                            seg_chunks.append(sc)
        except (KeyError, OSError, ValueError) as exc:
            raise MeshFileError(f"{p.name} could not be sliced ({exc})") from exc

    edges = np.vstack(seg_chunks) if seg_chunks else np.empty((0, 3), dtype=np.float32)
    n_segs = int(len(edges) // 2)
    mean_sz = 0.0
    if n_segs > 0:
        lens = np.linalg.norm(edges[1::2] - edges[0::2], axis=1)
        pos_lens = lens[lens > 1e-9]
        if len(pos_lens) > 0:
            mean_sz = float(np.median(pos_lens))

    return {
        "axis": ax,
        "coord_m": float(c_clamped),
        "edges": edges,
        "n_segments": n_segs,
        "mean_size": mean_sz,
        "cell_count": cell_count,
        "domain_bounds": dom_bounds,
    }


def _polygon_list(nnodes: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """(count, i0, i1, ...) per face, flat: the polygon layout VTK and PyVista take."""
    n = len(nnodes)
    start = np.concatenate([[0], np.cumsum(nnodes)[:-1]])
    out = np.empty(len(nodes) + n, dtype=np.int64)
    head = start + np.arange(n)
    out[head] = nnodes
    mask = np.ones(len(out), dtype=bool)
    mask[head] = False
    out[mask] = nodes
    return out


def _mean_face_size(points: np.ndarray, nnodes: np.ndarray, nodes: np.ndarray) -> float:
    """sqrt(mean face area) [m]: the typical edge length of the surface mesh (fan triangulation)."""
    try:
        start = np.concatenate([[0], np.cumsum(nnodes)[:-1]])
        p0 = points[nodes[start]].astype(np.float64)
        area = np.zeros(len(nnodes))
        for j in range(1, int(nnodes.max()) - 1):
            ok = nnodes > j + 1
            a = points[nodes[start[ok] + j]].astype(np.float64) - p0[ok]
            b = points[nodes[start[ok] + j + 1]].astype(np.float64) - p0[ok]
            area[ok] += 0.5 * np.linalg.norm(np.cross(a, b), axis=1)
        return float(np.sqrt(area.mean())) if len(area) else 0.0
    except Exception:
        return 0.0


def mesh_file_of(work: str | Path) -> Optional[Dict[str, Any]]:
    """The volume mesh of a run folder: ``{"file", "unit", "cells", "manifest"}`` from ``mesh/mesh_manifest.json``
    (or fallback scan of non-zero ``cellCount`` ``.msh.h5`` files in ``mesh/``), or None."""
    mesh_dir = Path(work) / "mesh"
    mp = mesh_dir / "mesh_manifest.json"
    if mp.is_file():
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
            f = Path(str(man.get("mesh_file") or ""))
            if not f.is_file() and f.name:
                local = mp.parent / f.name  # a run folder that was copied or moved
                if local.is_file():
                    f = local
            if f.is_file():
                return {
                    "file": f,
                    "unit": str(man.get("working_unit") or "m"),
                    "cells": man.get("cell_count"),
                    "manifest": man,
                }
        except Exception:
            pass

    if mesh_dir.is_dir():
        try:
            h5py = _h5py()
            for cand in sorted(mesh_dir.glob("*.msh.h5")):
                if cand.name.lower().startswith("taskobject"):
                    continue
                with h5py.File(cand, "r") as hf:
                    if "meshes/1" not in hf:
                        continue
                    cc = int(np.ravel(hf["meshes/1"].attrs.get("cellCount", [0]))[0])
                    if cc <= 0:
                        continue
                    # Heuristic unit detection if manifest is absent: coords > 250 on model hulls => mm
                    c0 = np.asarray(hf["meshes/1/nodes/coords/1"][: min(64, len(hf["meshes/1/nodes/coords/1"]))])
                    u_guess = "mm" if (len(c0) and float(np.max(np.abs(c0))) > 500.0) else "m"
                    return {"file": cand, "unit": u_guess, "cells": cc, "manifest": {}}
        except Exception:
            pass
    return None


def describe(data: Dict[str, Any]) -> str:
    """One line for the page: what is drawn."""
    bits = []
    for _key, g in (data.get("groups") or {}).items():
        size = g.get("mean_size") or 0.0
        unit_lbl = g.get("count_label") or "faces"
        bits.append(
            f"{g['label'].split(' (')[0].lower()} {g['n_faces']:,} {unit_lbl}"
            + (f" (typical size {1e3 * size:.3g} mm)" if size else "")
        )
    cells = data.get("cell_count")
    return (f"{cells:,} cells · " if cells else "") + " · ".join(bits)
