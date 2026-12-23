"""
hull_maps.py — two maps of the flow on the hull, from the surfaces the post stage exported (post/surfaces_3d.npz):

    girth_cp        the pressure coefficient along the girth of the wetted hull at stations from the bow to the
                    stern: from the keel (girth 0) round the bilge to the waterline (girth 1), each station's section
                    beside it, so where the pressure drops round the bilge and recovers is seen station by station
    separation_map  the axial skin friction C_fx = tau_x / (1/2 rho V^2) on the wetted hull, from the side and from
                    below (the bottom of a flat or full hull is seen too), with the faces where the wall shear points
                    forward marked: reversed flow, where the boundary layer has separated or recirculates

Both are made with the other views of the results (cfd_views.make_all) and go into the reports and the GUI's card.
The faces' wall-shear sign follows the resistance's convention (cfd_views.compute_resistance, positive along the
flow), so attached flow is positive whatever Fluent's sign is.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

STATIONS = (0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95)           # x/L from the bow
TITLES = {"girth_cp": "Pressure coefficient along the girth of the hull, station by station",
          "separation_map": "Axial skin friction on the hull, side and bottom, with the reversed flow marked",
          "hull_bottom": "Pressure coefficient on the bottom of the hull, from below"}


def _mesh(d: dict):
    import pyvista as pv

    v = np.asarray(d["hull_vertices"], dtype=float)
    t = np.asarray(d["hull_triangles"], dtype=np.int64)
    m = pv.PolyData(v, np.column_stack([np.full(len(t), 3, dtype=np.int64), t]).ravel(), deep=True)
    m.point_data["cp"] = np.asarray(d["hull_cp"], dtype=float)
    vof = d.get("hull_vof")
    m.point_data["vof"] = np.asarray(vof, dtype=float) if vof is not None and len(vof) == len(v) else (v[:, 2] <= 0.0).astype(float)
    return m


def _walk(P: np.ndarray, lines: np.ndarray, L: float) -> np.ndarray:
    """The points of a section in girth order, by the section's own segments: from the keel (the lowest point of the
    side y >= 0 nearest the centre plane) along the connected segments, on the side y >= 0, until the curve ends."""
    from collections import defaultdict

    adj = defaultdict(list)
    k = 0
    while k < len(lines):
        n = int(lines[k])
        ids = [int(i) for i in lines[k + 1:k + 1 + n]]
        for a, b in zip(ids[:-1], ids[1:]):
            adj[a].append(b)
            adj[b].append(a)
        k += n + 1
    ok = P[:, 1] >= -1e-6 * L
    cand = np.nonzero(ok)[0]
    if cand.size < 2 or not adj:
        return np.zeros(0, dtype=int)
    zmin = P[cand, 2].min()
    low = cand[P[cand, 2] <= zmin + 0.02 * (np.ptp(P[cand, 2]) or 1.0)]
    start = int(low[np.argmin(np.abs(P[low, 1]))])
    out, seen, cur, prev = [start], {start}, start, None
    while True:
        nxt = [j for j in adj[cur] if j not in seen and ok[j]]
        if not nxt:
            break
        if len(nxt) > 1 and prev is not None:                     # a fork: keep going the way it was going
            d0 = P[cur] - P[prev]
            nxt.sort(key=lambda j: -float(np.dot(P[j] - P[cur], d0)))
        prev, cur = cur, nxt[0]
        out.append(cur)
        seen.add(cur)
    return np.asarray(out, dtype=int)


def _nn_chain(yz: np.ndarray) -> np.ndarray:
    """The points of a section in girth order: from the keel (the lowest point nearest the centre plane), each time to
    the nearest point not yet taken, while it is within five times the typical spacing (a gap ends the girth)."""
    from scipy.spatial import cKDTree

    n = len(yz)
    if n < 2:
        return np.arange(n)
    tree = cKDTree(yz)
    dd, _ = tree.query(yz, k=2)
    gap = 5.0 * float(np.median(dd[:, 1])) or 1e-9
    zmin = yz[:, 1].min()
    low = np.nonzero(yz[:, 1] <= zmin + 0.02 * (np.ptp(yz[:, 1]) or 1.0))[0]
    start = int(low[np.argmin(yz[low, 0])])
    taken = np.zeros(n, dtype=bool)
    out = [start]
    taken[start] = True
    cur = start
    for _ in range(n - 1):
        k = min(n, 16)
        dist, idx = tree.query(yz[cur], k=k)
        nxt = next((int(j) for dj, j in zip(np.atleast_1d(dist), np.atleast_1d(idx)) if j < n and not taken[j]), None)
        if nxt is None:                                           # all near ones taken: the nearest free one, if close
            free = np.nonzero(~taken)[0]
            if free.size == 0:
                break
            dj = np.linalg.norm(yz[free] - yz[cur], axis=1)
            nxt, dmin = int(free[np.argmin(dj)]), float(dj.min())
            if dmin > gap:
                break
        elif float(np.linalg.norm(yz[nxt] - yz[cur])) > gap:
            break
        out.append(nxt)
        taken[nxt] = True
        cur = nxt
    return np.asarray(out, dtype=int)


def _chain(points: np.ndarray, lines: np.ndarray) -> List[np.ndarray]:
    """The polylines of a VTK line array as index arrays."""
    out, k = [], 0
    while k < len(lines):
        n = int(lines[k])
        out.append(np.asarray(lines[k + 1:k + 1 + n], dtype=int))
        k += n + 1
    return out


def compute_girth_cp(d: dict, stations=STATIONS) -> Optional[dict]:
    """For each station x/L: the wetted half-girth from the keel to the waterline as (s, s/S, Cp, y, z), S the wetted
    girth.  The half of the hull with y >= 0 (the computed half of a half model; the starboard side of a full one)."""
    if d.get("hull_vertices") is None or d.get("hull_cp") is None:
        return None
    m = _mesh(d)
    L, x0 = float(d["L"]), float(d["x_bow"])
    out = []
    for f in stations:
        x = x0 + f * L
        try:
            sl = m.slice(normal="x", origin=(x, 0.0, 0.0))
        except Exception:
            continue
        if sl.n_points < 4:
            continue
        P = np.asarray(sl.points, dtype=float)
        order = _walk(P, np.asarray(sl.lines), L)
        if len(order) < 4:
            continue
        q = P[order]
        cp = np.asarray(sl.point_data["cp"], dtype=float)[order]
        vf = np.asarray(sl.point_data["vof"], dtype=float)[order]
        ds = np.r_[0.0, np.linalg.norm(np.diff(q, axis=0), axis=1)]
        s = np.cumsum(ds)
        wet = np.nan_to_num(vf, nan=0.0) >= 0.5
        if not wet.any():
            continue
        last = int(np.max(np.nonzero(wet)[0]))                # the waterline: the last wet point going up the side
        q, cp, s = q[: last + 1], cp[: last + 1], s[: last + 1]
        S = float(s[-1]) or 1.0
        out.append({"x_over_L": float(f), "x": float(x), "s": s, "s_over_S": s / S, "cp": cp, "y": q[:, 1], "z": q[:, 2], "girth": S})
    return {"stations": out} if out else None


def compute_separation(d: dict) -> Optional[dict]:
    """C_fx on every wetted face, which faces see the side and which the bottom, and the reversed ones (C_fx < 0)."""
    need = ("hull_face_centroid", "hull_face_area_vec", "hull_face_wss")
    if any(d.get(k) is None for k in need):
        return None
    from .cfd_views import compute_resistance

    c = np.asarray(d["hull_face_centroid"], dtype=float)
    A = np.asarray(d["hull_face_area_vec"], dtype=float)
    tau = np.nan_to_num(np.asarray(d["hull_face_wss"], dtype=float), nan=0.0)
    area = np.linalg.norm(A, axis=1)
    n = A / np.where(area > 0, area, 1.0)[:, None]
    vof = d.get("hull_face_vof")
    wet = (np.nan_to_num(np.asarray(vof, dtype=float), nan=0.0) >= 0.5) if vof is not None and len(vof) == len(c) else (c[:, 2] <= 0.0)
    sgn = float((compute_resistance(d) or {}).get("wss_sign", 1.0))
    q = float(d.get("q") or 0.5 * float(d.get("rho", 998.2)) * float(d.get("V", 1.0)) ** 2)
    cfx = sgn * tau[:, 0] / q
    # the outward normal of a hull face points into the water; the bottom faces it downwards
    side = np.abs(n[:, 1]) >= 0.3
    bottom = n[:, 2] <= -0.3
    if bottom.sum() and np.mean(n[bottom & wet, 2]) > 0:     # the normals point into the hull: flip the test
        bottom = n[:, 2] >= 0.3
    rev = wet & (cfx < 0.0) & (np.linalg.norm(tau, axis=1) > 0)
    wet_area = float(area[wet].sum()) or 1.0
    L, x0 = float(d["L"]), float(d["x_bow"])
    xs = (c[rev, 0] - x0) / L
    transom = np.abs(n[:, 0]) >= 0.7                              # faces looking fore or aft (a transom, a stem face)
    ra = float(area[rev].sum())
    return {"centroid": c, "cfx": cfx, "wet": wet, "side": side, "bottom": bottom, "reversed": rev,
            "reversed_fraction": ra / wet_area,
            "reversed_x_over_L": (float(xs.min()), float(xs.max())) if xs.size else None,
            "reversed_bottom_fraction": float(area[rev & bottom].sum()) / wet_area,
            "reversed_side_fraction": float(area[rev & side].sum()) / wet_area,
            "reversed_on_end_faces": (float(area[rev & transom].sum()) / ra) if ra > 0 else 0.0}


def png_girth_cp(d: dict, out: Path) -> dict:
    from .cfd_views import _plt, _save, _title, skip

    g = compute_girth_cp(d)
    if not g:
        return skip("the hull surface has no pressure coefficient or no wetted section")
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 5.2), gridspec_kw={"width_ratios": [1.7, 1.0]})
    cmap = plt.get_cmap("viridis")
    st = g["stations"]
    for k, s in enumerate(st):
        col = cmap(k / max(len(st) - 1, 1))
        lab = f"x/L {s['x_over_L']:.2f}"
        a1.plot(s["s_over_S"], s["cp"], color=col, lw=1.8, label=lab)
        a2.plot(s["y"], s["z"], color=col, lw=1.6)
    a1.axhline(0.0, color="#9ca3af", lw=0.8)
    a1.set_xlabel("girth from the keel (0) to the waterline (1)")
    a1.set_ylabel("C_p")
    a1.invert_yaxis()                                         # suction up, as pressure plots are read
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8, ncol=2)
    a2.axhline(0.0, color="#2563eb", lw=0.8, ls="--")
    a2.set_aspect("equal")
    a2.set_xlabel("y [m]")
    a2.set_ylabel("z [m]")
    a2.set_title("the wetted half-sections (body plan)", fontsize=9)
    a2.grid(alpha=0.3)
    _title(a1, TITLES["girth_cp"])
    path = _save(fig, Path(out) / "girth_cp.png")
    low = min(st, key=lambda s: float(np.nanmin(s["cp"])))
    i = int(np.nanargmin(low["cp"]))
    cap = (f"The pressure coefficient C_p along the wetted girth of the hull (keel 0, waterline 1) at {len(st)} stations, the "
           f"suction plotted upwards; right, the same sections. The lowest pressure is at x/L {low['x_over_L']:.2f}, "
           f"{low['s_over_S'][i]:.2f} of the girth from the keel (C_p {float(low['cp'][i]):.3f}).")
    return {"png": path, "title": TITLES["girth_cp"], "caption": cap}


def png_separation(d: dict, out: Path) -> dict:
    from .cfd_views import _plt, _save, _title, skip

    s = compute_separation(d)
    if not s or not s["wet"].any():
        return skip("the hull's wall-shear vectors were not exported (post stage)")
    v = np.asarray(d["hull_vertices"], dtype=float)
    t = np.asarray(d["hull_triangles"], dtype=int)
    tf = np.asarray(d["hull_tri_face"], dtype=int) if d.get("hull_tri_face") is not None else np.arange(len(t))   # one face per triangle
    cfx = s["cfx"]
    lim = float(np.percentile(np.abs(cfx[s["wet"]]), 98)) or 1e-4
    plt = _plt()
    import matplotlib.tri as mtri

    yz = np.ptp(v[:, 2]) or 1.0
    yy = 2.0 * (float(np.max(np.abs(v[:, 1]))) or 1.0)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12.0, 1.4 + 9.0 * (yz + yy) / (float(d["L"]) or 1.0)), sharex=True,
                                 gridspec_kw={"height_ratios": [yz, yy]})
    side_stbd = s["side"] & (s["centroid"][:, 1] >= -1e-9)
    for ax, mask_face, (i, j), what in ((a1, side_stbd, (0, 2), "the side (y > 0), looking at the hull"),
                                        (a2, s["bottom"], (0, 1), "the bottom, from below")):
        sel = mask_face[tf] & s["wet"][tf]
        if sel.sum() < 3:
            ax.text(0.5, 0.5, "no faces", transform=ax.transAxes, ha="center")
            continue
        tri = mtri.Triangulation(v[:, i], v[:, j], t[sel])
        pc = ax.tripcolor(tri, facecolors=cfx[tf[sel]], cmap="RdBu_r", vmin=-lim, vmax=lim, shading="flat")
        rv = sel & s["reversed"][tf]
        if rv.any():                                          # the reversed faces: dark dots at their centres
            cc = v[t[rv]].mean(axis=1)
            ax.plot(cc[:, i], cc[:, j], ".", color="black", ms=1.5, alpha=0.6)
        if j == 1 and d.get("half"):                         # the bottom of a half model: its mirror image too
            tri2 = mtri.Triangulation(v[:, i], -v[:, j], t[sel])
            ax.tripcolor(tri2, facecolors=cfx[tf[sel]], cmap="RdBu_r", vmin=-lim, vmax=lim, shading="flat")
        ax.set_aspect("equal")
        ax.set_ylabel("z [m]" if j == 2 else "y [m]")
        ax.set_title(what, fontsize=9)
    a2.set_xlabel("x [m] (bow on the left, flow towards +x)")
    cb = fig.colorbar(pc, ax=[a1, a2], shrink=0.8, pad=0.02)
    cb.set_label("C_fx = τ_x / (½ρV²)  (+: along the flow; black dots: reversed)")
    fig.suptitle(TITLES["separation_map"], x=0.06, ha="left", fontsize=12, color="#1B365D")
    path = _save(fig, Path(out) / "separation_map.png")
    f = s["reversed_fraction"]
    where = s["reversed_x_over_L"]
    if f <= 0.0 or not where:
        place = "No reversed flow on the wetted hull (C_fx > 0 everywhere): the boundary layer stays attached."
    else:
        span = (f"at x/L {where[0]:.2f}" if where[1] - where[0] < 0.02 else f"between x/L {where[0]:.2f} and {where[1]:.2f}")
        end = s["reversed_on_end_faces"]
        place = (f"Reversed flow (black dots, C_fx < 0) covers {100 * f:.2f} % of the wetted surface, {span}"
                 + (f"; {100 * end:.0f} % of it on faces looking fore or aft (the transom)" if end >= 0.05 else "")
                 + (f"; {100 * s['reversed_side_fraction']:.2f} % on the side and {100 * s['reversed_bottom_fraction']:.2f} % on the bottom"
                    if (s["reversed_side_fraction"] + s["reversed_bottom_fraction"]) > 0 else "; none on the side or the bottom") + ".")
    cap = ("The axial skin friction on the wetted hull, from the side and from below; red is the flow going aft, blue against "
           "it. " + place + " Reversed flow on a hull is where its boundary layer has separated or recirculates (behind a "
           "transom, a blunt run, a skeg).")
    return {"png": path, "title": TITLES["separation_map"], "caption": cap, "reversed_fraction": f}


def png_hull_bottom(d: dict, out: Path) -> dict:
    """The pressure coefficient on the hull's bottom, seen from below (the computed half mirrored): the view a flat or
    full bottom needs, where the side views show only its edge."""
    from .cfd_views import _plt, _save, skip

    if d.get("hull_vertices") is None or d.get("hull_cp") is None:
        return skip("the hull surface has no pressure coefficient")
    v = np.asarray(d["hull_vertices"], dtype=float)
    t = np.asarray(d["hull_triangles"], dtype=int)
    cp = np.asarray(d["hull_cp"], dtype=float)
    tri = v[t]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nz = nrm[:, 2] / np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)
    vof = d.get("hull_vof")
    wet_v = (np.nan_to_num(np.asarray(vof, dtype=float), nan=0.0) >= 0.5) if vof is not None and len(vof) == len(v) else (v[:, 2] <= 0.0)
    down = np.abs(nz) >= 0.5                                     # facing down or up: the bottom (the sign of the normals is the export's)
    low = tri[:, :, 2].mean(axis=1) <= (v[:, 2].min() + 0.5 * (0.0 - v[:, 2].min()))     # the lower half of the draught
    sel = down & low & wet_v[t].all(axis=1)
    if sel.sum() < 10:
        return skip("no wetted bottom faces")
    area_frac = float(np.linalg.norm(nrm[sel], axis=1).sum() / max(np.linalg.norm(nrm[wet_v[t].all(axis=1)], axis=1).sum(), 1e-30))
    plt = _plt()
    import matplotlib.tri as mtri

    fig, ax = plt.subplots(figsize=(12.0, 3.6))
    lim = float(np.nanpercentile(np.abs(cp[t[sel]]), 98)) or 0.1
    tr = mtri.Triangulation(v[:, 0], v[:, 1], t[sel])
    pc = ax.tripcolor(tr, cp, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="gouraud")
    if d.get("half"):
        ax.tripcolor(mtri.Triangulation(v[:, 0], -v[:, 1], t[sel]), cp, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="gouraud")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m] (bow on the left)")
    ax.set_ylabel("y [m]")
    fig.colorbar(pc, ax=ax, shrink=0.9, pad=0.01).set_label("C_p")
    fig.suptitle(TITLES["hull_bottom"], x=0.06, ha="left", fontsize=12, color="#1B365D")
    path = _save(fig, Path(out) / "hull_bottom.png")
    flat = (d.get("features") or {}).get("flat_bottom_fraction")
    cap = (f"The pressure coefficient on the bottom of the hull, seen from below; the bottom is {100 * area_frac:.0f} % of the wetted "
           f"surface" + (f" ({100 * float(flat):.0f} % of it faces straight down: a flat bottom)" if flat and float(flat) > 0.25 else "")
           + ". The side views show the bottom only edge-on.")
    return {"png": path, "title": TITLES["hull_bottom"], "caption": cap}
