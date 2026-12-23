"""
hull_figure.py — "the hull as understood": one picture of what the tool found on the loaded hull, before any run.

The profile, the waterplane and the body plan of the hull in the CFD frame (bow at -x, still water z = 0), with
what ``features.hull_features`` and the set-up found marked on them: the ends of the waterline (the length the run
uses), the keel and the still waterline, the stern (transom or pointed; the transom's immersed part), a bulbous
bow, the parallel middle body, the share of a flat bottom, and the propeller disks the run will use.  A wrong
reading (the bow and the stern swapped, a waterline at the wrong height, a transom not found) shows here at once.

    hull_figure.figure(work / "hydro" / "hull_cfd_frame_full.stl", params, work / "hydro" / "hull_as_understood.png")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def _outline(mesh, normal, origin) -> list:
    try:
        sec = mesh.section(plane_origin=list(origin), plane_normal=list(normal))
    except Exception:
        return []
    if sec is None:
        return []
    return [np.asarray(e) for e in sec.discrete]


def _silhouette(mesh, n: int = 160):
    """The hull seen from the side: at n stations along x, the lowest and the highest point of the hull's section
    (NaN where a station misses the hull).  Sections, not vertices, so a coarse mesh still gives a smooth outline."""
    import trimesh

    x0, x1 = float(mesh.bounds[0][0]), float(mesh.bounds[1][0])
    xx = np.linspace(x0, x1, n)
    lo = np.full(n, np.nan)
    hi = np.full(n, np.nan)
    h = xx - x0
    h[0], h[-1] = h[0] + 1e-6 * (x1 - x0), h[-1] - 1e-6 * (x1 - x0)
    try:
        lines, to3d, _ = trimesh.intersections.mesh_multiplane(mesh, [x0, 0.0, 0.0], [1.0, 0.0, 0.0], h)
    except Exception:
        return xx, lo, hi
    for i, seg in enumerate(lines):
        if seg is None or len(seg) == 0:
            continue
        pts2 = np.asarray(seg).reshape(-1, 2)
        pts = trimesh.transform_points(np.column_stack([pts2, np.zeros(len(pts2))]), to3d[i])
        lo[i], hi[i] = float(pts[:, 2].min()), float(pts[:, 2].max())
    return xx, lo, hi


def figure(stl, params: Dict[str, Any], out) -> Optional[Path]:
    """Draw the picture; None when the hull file or matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import trimesh
        from matplotlib.patches import Circle
    except Exception:
        return None
    stl = Path(stl)
    if not stl.is_file():
        return None
    hull = trimesh.load(str(stl), force="mesh")
    f = params.get("features") or {}
    xb, xs = float(f.get("x_bow", hull.bounds[0][0])), float(f.get("x_stern", hull.bounds[1][0]))
    L = float(f.get("LWL") or (xs - xb) or 1.0)
    zk = float(f.get("z_keel", hull.bounds[0][2]))
    zd = float(hull.bounds[1][2])
    B2 = float(np.max(np.abs(hull.vertices[:, 1])))
    fig = plt.figure(figsize=(13.0, 7.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[2.2, 2.2, 1.3], height_ratios=[1.0, 1.0], hspace=0.35, wspace=0.25)
    ap = fig.add_subplot(gs[0, :2])                                  # profile
    aw = fig.add_subplot(gs[1, :2], sharex=ap)                      # waterplane
    ab = fig.add_subplot(gs[:, 2])                                  # body plan
    # profile: the centre-line cut and the silhouette (the outermost z at each x)
    for e in _outline(hull, (0, 1, 0), (0, 1e-6, 0)):
        ap.plot(e[:, 0], e[:, 2], color="#374151", lw=1.2)
    xx, lo, hi = _silhouette(hull)
    ap.fill_between(xx, lo, hi, color="#d1d5db", alpha=0.6, lw=0, label="the hull's side")
    ap.axhline(0.0, color="#2563eb", lw=1.0, ls="--", label="still waterline")
    ap.axhline(zk, color="#6b7280", lw=0.8, ls=":", label="keel / base line")
    for x, lab in ((xb, "bow end of the waterline"), (xs, "stern end")):
        ap.axvline(x, color="#b45309", lw=0.9)
        ap.annotate(lab, (x, zd), textcoords="offset points", xytext=(3, -12), fontsize=8, color="#b45309")
    pb = f.get("parallel_body")
    if pb:
        for a in (ap, aw):
            a.axvspan(float(pb[0]), float(pb[1]), color="#10b981", alpha=0.12, lw=0)
        ap.annotate("parallel middle body", (0.5 * (float(pb[0]) + float(pb[1])), zk), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=8, color="#047857")
    tr = f.get("transom") or {}
    if tr.get("present") and tr.get("x") is not None:
        zt, zb = float(tr.get("z_top", zd)), float(tr.get("z_bottom", zk))
        ap.plot([tr["x"], tr["x"]], [zb, zt], color="#7c3aed", lw=3, solid_capstyle="butt", label="transom")
        if tr.get("immersed"):
            ap.plot([tr["x"], tr["x"]], [zb, 0.0], color="#7c3aed", lw=6, alpha=0.5, solid_capstyle="butt", label="its immersed part")
    bl = f.get("bulb") or {}
    if bl.get("present"):
        ap.annotate("bulbous bow", (xb, 0.5 * zk), textcoords="offset points", xytext=(-6, 0), ha="right", fontsize=8, color="#be185d")
        ap.plot([xb], [0.5 * zk], "o", color="#be185d", ms=6)
    sk = f.get("skegs") or {}
    if sk.get("present"):                                            # twin skegs: their line in the waterplane
        for sgn in (1.0, -1.0):
            aw.plot([sk.get("x_fwd_seen", sk["x_aft_end"]), sk["x_aft_end"]], [sgn * sk["y"]] * 2, color="#0f766e", lw=2.2, ls="-",
                    solid_capstyle="butt", label="skeg" if sgn > 0 else None)
        aw.legend(fontsize=7, loc="lower left")
    disks = params.get("propellers") or ([params["propeller"]] if (params.get("propeller") or {}).get("diameter") else [])
    for dk in disks:
        R = 0.5 * float(dk["diameter"])
        ap.plot([dk["x"], dk["x"]], [dk["z"] - R, dk["z"] + R], color="#b45309", lw=4, solid_capstyle="butt")
        aw.plot([dk["x"], dk["x"]], [float(dk.get("y", 0.0)) - R, float(dk.get("y", 0.0)) + R], color="#b45309", lw=4, solid_capstyle="butt")
    ap.set_ylabel("z [m]")
    ap.set_title("Profile (bow on the left)", fontsize=10)
    ap.legend(fontsize=7, loc="lower left", ncol=3)
    ap.set_aspect("equal", adjustable="datalim")
    # the waterplane: the hull's actual section at the still water (only mirrored when the mesh itself is a half model)
    is_half_mesh = bool(f.get("half_model")) and (
        float(hull.bounds[0][1]) >= -1e-3 * L or float(hull.bounds[1][1]) <= 1e-3 * L
    )
    for e in _outline(hull, (0, 0, 1), (0, 0, 0.0)):
        aw.plot(e[:, 0], e[:, 1], color="#2563eb", lw=1.2)
        if is_half_mesh:
            aw.plot(e[:, 0], -e[:, 1], color="#2563eb", lw=1.2, alpha=0.5)
    aw.axhline(0.0, color="#9ca3af", lw=0.6)
    aw.set_xlabel("x [m]  (CFD frame: bow at -x, the flow towards +x)")
    aw.set_ylabel("y [m]")
    aw.set_title("Waterplane at the still water", fontsize=10)
    aw.set_aspect("equal", adjustable="datalim")
    # the body plan: the fore sections on the right, the aft ones on the left (the naval-architecture convention)
    for k, fr in enumerate(np.linspace(0.05, 0.95, 10)):
        x = xb + fr * L
        for e in _outline(hull, (1, 0, 0), (x, 0, 0)):
            yy = np.abs(e[:, 1]) * (1.0 if fr < 0.5 else -1.0)
            ab.plot(yy, e[:, 2], color="#1d4ed8" if fr < 0.5 else "#047857", lw=0.9)
    ab.axhline(0.0, color="#2563eb", lw=0.8, ls="--")
    ab.axvline(0.0, color="#9ca3af", lw=0.6)
    ab.set_aspect("equal")
    ab.set_title("Body plan: fore (right), aft (left)", fontsize=10)
    ab.set_xlabel("y [m]")
    for dk in disks:
        if float(dk.get("y", 0.0)) >= 0:
            ab.add_patch(Circle((-abs(float(dk.get("y", 0.0))), dk["z"]), 0.5 * float(dk["diameter"]), fill=False, ec="#b45309", lw=1.2))
    lines = [f"L (waterline) {L:.4g} m, B {2 * B2:.4g} m, T {float(f.get('T_max', -zk)):.4g} m",
             f"stern: {f.get('stern', '?')}" + (f", transom immersed {1e3 * float(tr.get('immersion', 0)):.0f} mm" if tr.get("immersed") else ""),
             "bulbous bow: " + ("yes" if bl.get("present") else "no"),
             ("twin skegs at y = ±" + f"{float(sk['y']):.3g} m, ending at x = {float(sk['x_aft_end']):.3g} m" if sk.get("present") else "no twin skegs"),
             f"flat bottom: {100 * float(f.get('flat_bottom_fraction') or 0):.0f} % of the wetted surface",
             "the bow looks forward" if not f.get("bow_direction_suspect") else "CHECK: the bow may be at the wrong end",
             f"{len(disks)} propeller disk(s)" if disks else "no propeller disk"]
    fig.text(0.70, 0.02, "\n".join(lines), fontsize=8.5, va="bottom", family="monospace",
             bbox=dict(boxstyle="round", fc="#f9fafb", ec="#d1d5db"))
    fig.suptitle("The hull as the tool understands it", x=0.02, ha="left", fontsize=13, color="#1B365D")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out
