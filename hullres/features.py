"""
features.py — what the hull is, measured from the closed hull in the CFD frame (bow at -x, flow +x,
still water at z = 0, midship x = 0, starboard +y): the waterline ends, the draughts, the transom
(present, immersed or dry, its breadth and area), the bulb, the stern type, the flat bottom, the
parallel middle body, the scale (model or full), the wavelengths at the lowest and highest speed, and a
propeller disk that fits the stern.

Every size, window, plane, overlay and caption that depends on the shape of the hull reads this one
record (``params["features"]``, written by the hydro stage), so a transom stern, a bulbous bow, a flat
bottom, a full-scale ship or a model of any size is handled without editing anything.

The functions need only trimesh / numpy / shapely; nothing launches Ansys.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

G = 9.81


class _FastTriData:
    """Pre-extracted triangle arrays for sub-millisecond plane slicing without Shapely/R-tree overhead."""

    __slots__ = ("V", "B", "vx", "xmin", "xmax", "span", "bounds")

    def __init__(self, mesh) -> None:
        self.bounds = np.asarray(mesh.bounds, dtype=np.float64)
        self.V = np.asarray(mesh.vertices, dtype=np.float64)[np.asarray(mesh.faces)]
        self.B = np.roll(self.V, -1, axis=1)
        self.vx = self.V[:, :, 0]
        if len(self.V) > 0:
            self.xmin = self.vx.min(axis=1)
            self.xmax = self.vx.max(axis=1)
            self.span = max(float(self.xmax.max() - self.xmin.min()), 1e-9)
        else:
            self.xmin = np.empty(0, dtype=np.float64)
            self.xmax = np.empty(0, dtype=np.float64)
            self.span = 1.0


def _fast_x_segments(td: _FastTriData, x_val: float) -> np.ndarray:
    """Oriented CCW (y, z) boundary segments of closed mesh cross-section at x = x_val, shape (M, 2, 2)."""
    if len(td.V) == 0:
        return np.empty((0, 2, 2), dtype=np.float64)
    x = float(x_val)
    if np.any(td.vx == x):
        x += 1.37e-11 * td.span
        if np.any(td.vx == x):
            x += 2.91e-11 * td.span
    mask = (td.xmin < x) & (td.xmax > x)
    if not np.any(mask):
        return np.empty((0, 2, 2), dtype=np.float64)
    Am = td.V[mask]
    Bm = td.B[mask]
    ax, bx = Am[:, :, 0], Bm[:, :, 0]
    up = (ax < x) & (bx > x)
    dn = (ax > x) & (bx < x)
    valid = up.any(axis=1) & dn.any(axis=1)
    if not np.any(valid):
        return np.empty((0, 2, 2), dtype=np.float64)
    if not np.all(valid):
        Am, Bm, up, dn = Am[valid], Bm[valid], up[valid], dn[valid]
    idx = np.arange(len(Am))
    i_up = np.argmax(up, axis=1)
    i_dn = np.argmax(dn, axis=1)
    a_up, b_up = Am[idx, i_up], Bm[idx, i_up]
    t_up = (x - a_up[:, 0]) / (b_up[:, 0] - a_up[:, 0])
    p_up = a_up[:, 1:3] + t_up[:, None] * (b_up[:, 1:3] - a_up[:, 1:3])

    a_dn, b_dn = Am[idx, i_dn], Bm[idx, i_dn]
    t_dn = (x - a_dn[:, 0]) / (b_dn[:, 0] - a_dn[:, 0])
    p_dn = a_dn[:, 1:3] + t_dn[:, None] * (b_dn[:, 1:3] - a_dn[:, 1:3])
    return np.stack([p_dn, p_up], axis=1)


def _segs_area_and_z_centroid_below(segs: np.ndarray, z_wl: float) -> tuple[float, Optional[float]]:
    """Exact submerged area and vertical centroid below z_wl via Green's theorem ∮ y dz (cap dz=0 vanishes)."""
    if len(segs) == 0:
        return 0.0, None
    p1 = segs[:, 0].copy()
    p2 = segs[:, 1].copy()
    z1, z2 = p1[:, 1], p2[:, 1]
    keep = (z1 < z_wl) | (z2 < z_wl)
    if not np.any(keep):
        return 0.0, None
    p1, p2 = p1[keep], p2[keep]
    z1, z2 = p1[:, 1], p2[:, 1]
    c1 = z1 > z_wl
    if np.any(c1):
        t = (z_wl - z1[c1]) / (z2[c1] - z1[c1])
        p1[c1, 0] = p1[c1, 0] + t * (p2[c1, 0] - p1[c1, 0])
        p1[c1, 1] = z_wl
    c2 = z2 > z_wl
    if np.any(c2):
        t = (z_wl - z1[c2]) / (z2[c2] - z1[c2])
        p2[c2, 0] = p1[c2, 0] + t * (p2[c2, 0] - p1[c2, 0])
        p2[c2, 1] = z_wl
    y1, z1 = p1[:, 0], p1[:, 1]
    y2, z2 = p2[:, 0], p2[:, 1]
    dz = z2 - z1
    signed_area = float(0.5 * np.sum((y1 + y2) * dz))
    if abs(signed_area) <= 1e-15:
        return 0.0, None
    mz = float(np.sum((0.25 * (y1 + y2) * (z1 + z2) + (y2 - y1) * dz / 12.0) * dz))
    return abs(signed_area), mz / signed_area


def _segs_bottom_profile(segs: np.ndarray, ys: np.ndarray, z_wl: float) -> np.ndarray:
    """Vectorized lowest section boundary z <= z_wl at each y in ys."""
    out = np.full(len(ys), np.nan, dtype=np.float64)
    if len(segs) == 0:
        return out
    y1 = segs[:, 0, 0][:, None]
    z1 = segs[:, 0, 1][:, None]
    y2 = segs[:, 1, 0][:, None]
    z2 = segs[:, 1, 1][:, None]
    Y = ys[None, :]
    dy = y2 - y1
    ylo = np.minimum(y1, y2)
    yhi = np.maximum(y1, y2)
    non_vert = np.abs(dy) > 1e-12
    hit = (Y >= ylo) & (Y <= yhi) & non_vert
    t = np.where(hit, (Y - y1) / np.where(non_vert, dy, 1.0), 0.0)
    z_at = z1 + t * (z2 - z1)
    valid = hit & (z_at <= z_wl + 1e-9)
    # Also include near-vertical segments hitting Y
    vert_hit = (~non_vert) & (np.abs(Y - y1) <= 1e-9)
    z_vert = np.minimum(z1, z2)
    valid_v = vert_hit & (z_vert <= z_wl + 1e-9)
    z_all = np.where(valid, z_at, np.where(valid_v, z_vert, np.inf))
    z_min = np.min(z_all, axis=0)
    return np.where(np.isfinite(z_min), z_min, np.nan)


def _fast_waterline_extents(td: _FastTriData, z_wl: float) -> Optional[tuple[float, float, float]]:
    """Fast exact (x_bow, x_stern, B) of mesh intersection with horizontal plane z = z_wl."""
    if len(td.V) == 0:
        return None
    vz = td.V[:, :, 2]
    zmin = vz.min(axis=1)
    zmax = vz.max(axis=1)
    mask = (zmin <= z_wl) & (zmax >= z_wl)
    if not np.any(mask):
        return None
    Am = td.V[mask]
    Bm = td.B[mask]
    az, bz = Am[:, :, 2], Bm[:, :, 2]
    pts_x = []
    pts_y = []
    on_wl = np.abs(az - z_wl) <= 1e-12
    if np.any(on_wl):
        pts_x.append(Am[:, :, 0][on_wl])
        pts_y.append(Am[:, :, 1][on_wl])
    cross = ((az < z_wl) & (bz > z_wl)) | ((az > z_wl) & (bz < z_wl))
    if np.any(cross):
        ac, bc = Am[cross], Bm[cross]
        t = (z_wl - ac[:, 2]) / (bc[:, 2] - ac[:, 2])
        pts_x.append(ac[:, 0] + t * (bc[:, 0] - ac[:, 0]))
        pts_y.append(ac[:, 1] + t * (bc[:, 1] - ac[:, 1]))
    if not pts_x:
        return None
    all_x = np.concatenate(pts_x)
    all_y = np.concatenate(pts_y)
    return float(all_x.min()), float(all_x.max()), float(all_y.max() - all_y.min())


def _fast_min_x_below(td: _FastTriData, z_wl: float, default_x: float) -> float:
    """Minimum x coordinate of mesh in half-space z <= z_wl without full boolean plane slicing."""
    if len(td.V) == 0:
        return default_x
    vz = td.V[:, :, 2]
    cands = []
    below_v = vz <= z_wl
    if np.any(below_v):
        cands.append(float(td.V[:, :, 0][below_v].min()))
    az, bz = vz, td.B[:, :, 2]
    cross = ((az < z_wl) & (bz > z_wl)) | ((az > z_wl) & (bz < z_wl))
    if np.any(cross):
        ac, bc = td.V[cross], td.B[cross]
        t = (z_wl - ac[:, 2]) / (bc[:, 2] - ac[:, 2])
        x_int = ac[:, 0] + t * (bc[:, 0] - ac[:, 0])
        cands.append(float(x_int.min()))
    return min(cands) if cands else default_x


def _section_polys(mesh, x: float):
    """The closed loops of the section of `mesh` at the plane x = const, as shapely polygons in (y, z)."""
    try:
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
    except Exception:  # pragma: no cover
        return []
    sec = mesh.section(plane_origin=[float(x), 0.0, 0.0], plane_normal=[1.0, 0.0, 0.0])
    if sec is None:
        return []
    polys = []
    for ent in sec.discrete:
        pts = np.asarray(ent)
        if len(pts) >= 3:
            p = Polygon(pts[:, [1, 2]])
            if not p.is_valid:
                p = p.buffer(0)
            if p.area > 0:
                polys.append(p)
    if not polys:
        return []
    u = unary_union(polys)
    return list(u.geoms) if hasattr(u, "geoms") else [u]


def section_area_below(mesh, x: float, z_wl: float = 0.0) -> float:
    """Immersed sectional area (both sides) at x."""
    if getattr(mesh, "is_watertight", False):
        td = _FastTriData(mesh)
        return _segs_area_and_z_centroid_below(_fast_x_segments(td, float(x)), float(z_wl))[0]
    try:
        from shapely.geometry import box
    except Exception:  # pragma: no cover
        return 0.0
    polys = _section_polys(mesh, x)
    if not polys:
        return 0.0
    b = mesh.bounds
    clip = box(b[0, 1] - 1.0, b[0, 2] - 1.0, b[1, 1] + 1.0, z_wl)
    return float(sum(p.intersection(clip).area for p in polys))


def _below(mesh, z_wl: float = 0.0):
    import trimesh

    return trimesh.intersections.slice_mesh_plane(mesh, plane_normal=[0.0, 0.0, -1.0], plane_origin=[0.0, 0.0, z_wl], cap=True)


def _bottom_profile(polys, ys: np.ndarray, z_wl: float) -> np.ndarray:
    """The lowest point of the section at each y (NaN where the section has nothing below the water)."""
    from shapely.geometry import LineString

    out = np.full(len(ys), np.nan)
    if not polys:
        return out
    zlo = min(p.bounds[1] for p in polys) - 1.0
    for i, y in enumerate(ys):
        ln = LineString([(float(y), zlo), (float(y), float(z_wl))])
        best = np.nan
        for p in polys:
            g = p.intersection(ln)
            if g.is_empty:
                continue
            z = g.bounds[1]
            best = z if not np.isfinite(best) else min(best, z)
        out[i] = best
    return out


def find_skegs(full, x_bow: float, x_stern: float, B: float, T: float, z_wl: float = 0.0, n: int = 24, _td: Optional[_FastTriData] = None) -> Dict[str, Any]:
    """Two skegs under the stern: at stations over the aft 45 % of the waterline, the section's bottom (its lowest
    point at each y, starboard side) has a low point off the centre plane, at least 0.15 T deeper than the bottom at
    the centre plane, with the bottom between them rising (a tunnel).  Found at three stations or more: present, with
    the skeg's y (the median of its low points), the aftmost station where it is (its aft end) and its bottom there.
    A single centre skeg or a flat bottom is not a twin skeg."""
    L = max(x_stern - x_bow, 1e-9)
    half_b = 0.5 * float(B)
    if half_b <= 0 or T <= 0:
        return {"present": False}
    ys = np.linspace(0.0, 0.98 * half_b, 60)
    td = _td if _td is not None else (_FastTriData(full) if getattr(full, "is_watertight", False) else None)
    hits = []
    for x in np.linspace(x_stern - 0.45 * L, x_stern - 0.01 * L, n):
        try:
            if td is not None:
                prof = _segs_bottom_profile(_fast_x_segments(td, float(x)), ys, float(z_wl))
            else:
                prof = _bottom_profile(_section_polys(full, float(x)), ys, z_wl)
        except Exception:
            continue
        ok = np.isfinite(prof)
        if ok.sum() < 4:
            continue
        k = int(np.nanargmin(np.where(ok, prof, np.inf)))
        if k < 4 or ys[k] < 0.14 * half_b:                       # the lowest point is at (or next to) the centre plane
            continue
        z_s = float(prof[k])
        if not np.isfinite(prof[0]):
            # Dry centerline tunnel (catamaran / trimaran / SWATH demihull keel at ys[k] > 0)
            if z_wl - z_s >= 0.15 * T:
                hits.append((float(x), float(ys[k]), z_s, float(z_wl), 1.0))
            continue
        z_c = float(prof[0])
        between = prof[:k + 1][np.isfinite(prof[:k + 1])]
        if z_c - z_s < 0.15 * T or float(between.max()) < z_s + 0.15 * T:
            continue
        outside = prof[k:][np.isfinite(prof[k:])]                 # the bottom rises again outboard of the skeg
        if len(outside) < 2 or float(outside.max()) < z_s + 0.1 * T:
            continue
        hits.append((float(x), float(ys[k]), z_s, z_c, 0.0))
    if len(hits) < 3:
        return {"present": False}
    h = np.asarray(hits)
    is_demi = bool(np.mean(h[:, 4]) >= 0.5)
    return {"present": True, "y": float(np.median(h[:, 1])), "x_aft_end": float(h[:, 0].max()), "x_fwd_seen": float(h[:, 0].min()),
            "z_bottom": float(h[np.argmax(h[:, 0]), 2]), "tunnel_height": float(np.median(h[:, 3] - h[:, 2])),
            "stations": int(len(h)), "demihull": is_demi}


def hull_features(full, V: Optional[float] = None, V_min: Optional[float] = None, V_max: Optional[float] = None,
                  nu: float = 1.0e-6, g: float = G, z_wl: float = 0.0, half_model: bool = True,
                  *, _watertight: Optional[bool] = None, _centers: Optional[np.ndarray] = None,
                  _normals: Optional[np.ndarray] = None, _areas: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """The geometry record of a closed FULL hull in the CFD frame (waterline at z = z_wl)."""
    V = float(V) if V else None
    V_min = float(V_min) if V_min else V
    V_max = float(V_max) if V_max else V
    use_fast = bool(_watertight if _watertight is not None else getattr(full, "is_watertight", False))
    td = _FastTriData(full) if use_fast else None
    b = td.bounds if td is not None else np.asarray(full.bounds, dtype=float)
    out: Dict[str, Any] = {"frame": "cfd (bow at -x, flow +x, still water z = 0, midship x = 0, starboard +y)",
                           "x_fwd": float(b[0, 0]), "x_aft": float(b[1, 0]), "LOA": float(b[1, 0] - b[0, 0]),
                           "z_keel": float(b[0, 2]), "z_deck": float(b[1, 2]), "y_centre": float(0.5 * (b[0, 1] + b[1, 1])),
                           "half_model": bool(half_model)}
    # ---- the waterline
    wl_ext = _fast_waterline_extents(td, float(z_wl)) if td is not None else None
    if wl_ext is not None:
        x_bow, x_stern, B = wl_ext
    else:
        wl = full.section(plane_origin=[0.0, 0.0, z_wl], plane_normal=[0.0, 0.0, 1.0])
        if wl is not None and len(wl.vertices):
            wv = np.asarray(wl.vertices)
            x_bow, x_stern = float(wv[:, 0].min()), float(wv[:, 0].max())
            B = float(wv[:, 1].max() - wv[:, 1].min())
        else:
            x_bow, x_stern, B = out["x_fwd"], out["x_aft"], float(b[1, 1] - b[0, 1])
    is_submerged = bool(float(z_wl) >= float(b[1, 2]) - 1e-6 * max(float(b[1, 2] - b[0, 2]), 1.0))
    out["submerged"] = is_submerged
    LWL = max(x_stern - x_bow, 1e-9)
    h_body = max(float(b[1, 2] - b[0, 2]), 1e-9)
    out.update({"x_bow": x_bow, "x_stern": x_stern, "LWL": LWL, "B": B,
                "T_max": h_body if is_submerged else float(z_wl - b[0, 2]),
                "depth": h_body, "freeboard": float(b[1, 2] - z_wl)})
    x_mid = 0.5 * (x_bow + x_stern)
    if is_submerged:
        out["T_mid"] = h_body
    elif td is not None:
        segs_mid = _fast_x_segments(td, x_mid)
        zmin_mid = float(segs_mid[:, :, 1].min()) if len(segs_mid) > 0 else float(b[0, 2])
        out["T_mid"] = float(z_wl - zmin_mid)
    else:
        sec_mid = _section_polys(full, x_mid)
        zmin_mid = min((p.bounds[1] for p in sec_mid), default=b[0, 2])
        out["T_mid"] = float(z_wl - zmin_mid)
    T = max(out["T_mid"], 1e-9)
    # ---- the sectional-area curve below the waterline: parallel middle body, midship area
    xs = np.linspace(x_bow, x_stern, 61)[1:-1]
    if td is not None:
        sac = np.array([_segs_area_and_z_centroid_below(_fast_x_segments(td, float(x)), float(z_wl))[0] for x in xs])
    else:
        sac = np.array([section_area_below(full, float(x), z_wl) for x in xs])
    A_M = float(sac.max()) if sac.size else 0.0
    out["A_M"] = A_M
    if A_M > 0:
        par = xs[sac >= 0.999 * A_M]                     # a true parallel body (a parabolic hull has none)
        out["parallel_body"] = [float(par.min()), float(par.max())] if par.size >= 3 and (par.max() - par.min()) > 0.05 * LWL else None
    else:
        out["parallel_body"] = None
    # ---- the transom: hull faces at the aft end whose outward normal points aft (+x)
    c = _centers if _centers is not None else full.triangles_center
    n = _normals if _normals is not None else full.face_normals
    a = _areas if _areas is not None else full.area_faces
    aft = (c[:, 0] > out["x_aft"] - 0.03 * LWL) & (n[:, 0] > 0.9)
    tr: Dict[str, Any] = {"present": False}
    A_tf = float(a[aft].sum())
    if A_tf > 0.002 * max(B * T, 1e-12):
        tv = full.vertices[np.unique(full.faces[aft])]
        z_bot, z_top = float(tv[:, 2].min()), float(tv[:, 2].max())
        sub = full.submesh([np.where(aft)[0]], append=True)
        imm_area = 0.0
        if z_bot < z_wl:
            try:
                import trimesh

                part = trimesh.intersections.slice_mesh_plane(sub, plane_normal=[0.0, 0.0, -1.0], plane_origin=[0.0, 0.0, z_wl], cap=False)
                imm_area = float(part.area) if part is not None else 0.0
            except Exception:
                imm_area = float(a[aft & (c[:, 2] < z_wl)].sum())
        at_wl = tv[np.abs(tv[:, 2] - z_wl) < 0.25 * max(abs(z_top - z_bot), 1e-9)]
        breadth = float(at_wl[:, 1].max() - at_wl[:, 1].min()) if len(at_wl) >= 2 else float(tv[:, 1].max() - tv[:, 1].min())
        immersion = max(0.0, z_wl - z_bot)
        tr = {"present": True, "x": float(np.average(c[aft, 0], weights=a[aft])), "z_bottom": z_bot, "z_top": z_top,
              "immersion": immersion, "immersed": immersion > 1e-3 * T, "breadth": breadth, "area": A_tf, "area_immersed": imm_area}
        if immersion > 0 and V:
            fn_t = V / math.sqrt(g * immersion)
            tr["Fn_T"] = fn_t
            # Fn_T below about 2.5-3 the transom stays wet (recirculating); above about 4-5 it runs dry
            tr["regime"] = "wet (recirculating)" if fn_t < 2.5 else ("dry (the flow separates at the lower edge)" if fn_t > 4.5 else "partly wet")
    out["transom"] = tr
    # ---- the bulb: immersed sectional area at the forward perpendicular (the waterline's bow end)
    bulb: Dict[str, Any] = {"present": False}
    if td is not None:
        segs_fp = _fast_x_segments(td, x_bow + 1e-4 * LWL)
        A_BT, zc_fast = _segs_area_and_z_centroid_below(segs_fp, float(z_wl))
        x_tip = _fast_min_x_below(td, float(z_wl), x_bow)
    else:
        A_BT = section_area_below(full, x_bow + 1e-4 * LWL, z_wl)
        zc_fast = None
        below = None
        try:
            below = _below(full, z_wl)
        except Exception:
            below = None
        x_tip = float(below.bounds[0, 0]) if below is not None and len(below.vertices) else x_bow
    if A_M > 0 and (A_BT > 0.005 * A_M or x_tip < x_bow - 0.005 * LWL):
        if td is not None:
            zc = zc_fast
        else:
            polys = _section_polys(full, x_bow + 1e-4 * LWL)
            zc = None
            if polys:
                from shapely.geometry import box

                clip = box(b[0, 1] - 1.0, b[0, 2] - 1.0, b[1, 1] + 1.0, z_wl)
                parts = [p.intersection(clip) for p in polys]
                tot = sum(q.area for q in parts)
                if tot > 0:
                    zc = float(sum(q.area * q.centroid.y for q in parts if q.area > 0) / tot)
        bulb = {"present": True, "x_tip": x_tip, "protrusion": float(x_bow - x_tip), "area": float(A_BT),
                "z_centre": zc, "h_B": (zc - float(b[0, 2])) if zc is not None else None}
    out["bulb"] = bulb
    out["stern"] = "transom" if tr.get("present") else "pointed"
    try:                                                   # two skegs under the stern (a twin-skeg hull)
        out["skegs"] = find_skegs(full, x_bow, x_stern, B, T, z_wl, _td=td)
    except Exception as exc:
        out["skegs"] = {"present": False, "error": str(exc)}
    # ---- flat bottom: the share of the immersed hull area that faces straight down
    imm = (c[:, 2] < z_wl)
    wet_area = float(a[imm].sum())
    out["wetted_area"] = wet_area
    out["flat_bottom_fraction"] = float(a[imm & (n[:, 2] < -0.95)].sum() / wet_area) if wet_area > 0 else 0.0
    # ---- bow direction: a transom-like face at the FORWARD end and none aft means the hull is turned round
    fwd_flat = float(a[(c[:, 0] < out["x_fwd"] + 0.03 * LWL) & (n[:, 0] < -0.9)].sum())
    out["bow_direction_suspect"] = bool(fwd_flat > 0.002 * max(B * T, 1e-12) and not tr.get("present"))
    # ---- speed, scale and waves
    if V:
        Re = V * LWL / nu
        out.update({"V": V, "Fn": V / math.sqrt(g * LWL), "Re": Re})
    out["scale"] = "full" if (out.get("Re", 0.0) > 1e8 or LWL > 30.0) else "model"
    for key, v in (("min", V_min), ("max", V_max)):
        if v:
            out[f"wavelength_{key}"] = 2.0 * math.pi * v * v / g          # transverse (Kelvin) wavelength
            out[f"wave_head_{key}"] = v * v / (2.0 * g)                    # dynamic head V^2/2g: the bow-wave rise scale
    return out


def propeller_placement(prop_cfg: Optional[dict]) -> str:
    """'absolute' (x, z or diameter given), 'ratios' (the configuration's ratios of L and T) or 'auto' (placed
    from the stern).  ``propeller.placement`` says which; a configuration from before that key keeps its own
    ratios unless they are the defaults."""
    p = prop_cfg or {}
    if any(p.get(k) is not None for k in ("x", "z", "diameter")):
        return "absolute"
    mode = str(p.get("placement") or "").lower()
    if mode in ("ratios", "auto"):
        return mode
    if mode == "absolute":
        return "ratios"                                  # 'absolute' without values: the ratios are all there is
    same = (p.get("x_over_L_from_fp", 1.0), p.get("z_over_T", -0.6), p.get("diameter_over_T", 0.5)) == (1.0, -0.6, 0.5)
    return "auto" if same and p.get("z_over_L") is None and p.get("diameter_over_L") is None else "ratios"


def default_propeller(full, feats: Dict[str, Any], prop_cfg: Optional[dict] = None, z_wl: float = 0.0, n_propellers: int = 1,
                      y_fixed: Optional[float] = None) -> Dict[str, Any]:
    """A propeller disk that fits the stern, in the CFD frame, for any stern (``sternroom.fit``).

    The largest disk from the diameter asked (propeller.diameter, or diameter_over_T x T) down, its shaft as low as the
    baseline clearance allows, at the most forward station where the whole disk is in the water with the class
    clearances to the hull (the tip 0.25 D, 0.7 R (0.35 - 0.02 Z) D), its tip 0.2 D under the still water and at most
    half a diameter behind the hull.  When nothing fits down to 0.3 T: the ratios of the configuration."""
    from . import sternroom

    pc = dict(prop_cfg or {})
    T = float(feats.get("T_mid") or feats.get("T_max") or 1.0)
    D0 = float(pc.get("diameter") or float(pc.get("diameter_over_T", 0.5) or 0.5) * T)
    hub_ratio = float(pc.get("hub_ratio", 0.18) or 0.18)
    z_over_T = float(pc.get("z_over_T", -0.6) if pc.get("z_over_T") is not None else -0.6)
    out: Dict[str, Any] = {"y": 0.0, "source": "auto"}
    req = sternroom.requirements(pc, n_propellers=n_propellers)
    r = sternroom.fit(full, feats, D0, hub_ratio, req, z_wl, n_propellers=n_propellers, y_fixed=y_fixed)
    if r is not None:
        out.update({k: r[k] for k in ("x", "y", "z", "diameter", "hub_diameter")})
        out.update(rule=sternroom.rule_text(r, feats), room={k: v for k, v in r.items() if k not in ("x", "y", "z", "diameter", "hub_diameter")})
        return out
    x_end = float(feats.get("x_aft", feats["x_stern"]))
    if int(n_propellers) >= 2:                          # a twin pair with no room found: a quarter of the beam out
        out["y"] = abs(float(y_fixed)) if y_fixed is not None else 0.25 * float(feats.get("B") or 4.0 * D0)
    out.update({"x": x_end + 0.5 * D0, "z": z_over_T * T, "diameter": D0, "hub_diameter": hub_ratio * D0,
                "rule": "no disk down to 0.3 T meets the clearances at this stern: half a diameter behind the hull, at the "
                        "configuration's height (check the clearances)"})
    return out
