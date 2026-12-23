"""
flow_views.py — the flow around the hull drawn from ``post/flowfield.npz`` (see flowfield.py).

    sections_flow       transverse sections from the bow to behind the stern: axial velocity u/V with the
                        in-plane (secondary-flow) velocity as arrows, the free surface and the hull section
    sections_vorticity  the same sections coloured by the axial vorticity omega_x L / V
    centre_plane        the plane y = 0: u/V with streamlines in the plane, and the pressure coefficient
    depth_planes        horizontal planes at 25, 50, 75 and 95 % of the draught with streamlines
    propeller_flow      the propeller plane with the in-plane velocity; axial and tangential velocity around
                        the disk at four radii, and the harmonics of the axial wake
    boundary_layer      velocity profiles along the hull normal at four stations, and the thickness against
                        a flat plate
    render_streamlines  3-D streamlines from the bow and the bilge around the hull (PyVista, off screen)

A half domain is drawn whole: the computed side mirrored about the centre plane, with the transverse
velocity and the axial vorticity changing sign.  Everything is read from files; nothing needs Fluent.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

KEYS = ("sections_flow", "sections_vorticity", "centre_plane", "depth_planes", "propeller_flow", "boundary_layer", "render_streamlines")
TITLES = {
    "sections_flow": "Flow through transverse sections along the hull and in the wake",
    "sections_vorticity": "Axial vorticity in the transverse sections",
    "centre_plane": "Flow on the centre plane",
    "depth_planes": "Flow around the hull at four depths",
    "propeller_flow": "Flow into the propeller disk",
    "boundary_layer": "Boundary layer on the hull side",
    "render_streamlines": "Streamlines around the hull (3-D)",
}


def _cv():
    from . import cfd_views

    return cfd_views


def _skip(reason: str) -> dict:
    return {"skipped": reason}


def _mirror(y: np.ndarray, a: np.ndarray, sign: float = 1.0, axis: int = 1) -> tuple:
    """A field on y >= 0 drawn over both sides: (y, a) with the image at -y (times sign)."""
    yf = np.r_[-y[::-1][:-1], y]
    if axis == 1:
        af = np.concatenate([sign * a[..., ::-1][..., :-1], a], axis=-1)
    else:
        af = np.concatenate([sign * a[::-1][:-1], a], axis=0)
    return yf, af


def _section_poly(d: dict, x: float) -> Optional[np.ndarray]:
    """The hull section at x as a closed (y, z) polygon over both sides, or None behind the hull."""
    cv = _cv()
    if x > d["x_stern"] + 1e-3 * d["L"] or x < d["x_bow"] - 1e-3 * d["L"]:
        return None
    sec = cv.section_points(d, 0, x)
    if len(sec) < 4 or np.abs(sec[:, 1]).max() < 1e-4 * d["L"]:
        return None
    sb = cv.side_breadths(np.column_stack([sec[:, 2], sec[:, 1]]), nbins=60, both=not d["half"])
    if not sb:
        return None
    zs, yh, yl = sb
    return np.vstack([np.column_stack([yh, zs]), np.column_stack([yl[::-1], zs[::-1]]), [[yh[0], zs[0]]]])


def _depth_poly(d: dict, z: float) -> Optional[np.ndarray]:
    cv = _cv()
    sec = cv.section_points(d, 2, z)
    sb = cv.side_breadths(sec[:, :2], both=not d["half"]) if len(sec) else None
    return cv.outline_from_sides(*sb) if sb else None


def _water(u: np.ndarray, vof: np.ndarray) -> np.ndarray:
    return np.where(np.nan_to_num(vof, nan=0.0) >= 0.5, u, np.nan)


def _station_text(f: dict, i: int) -> str:
    lab = (f["meta"].get("section_labels") or [""] * len(f["sec_x"]))[i]
    return f"{lab}  (x = {float(f['sec_x'][i]):+.3f} m)"


def _key_arrow(ax, ref: float, length_axes: float, color: str = "#1F2937") -> None:
    """A reference arrow above the right end of a panel: `length_axes` (fraction of the panel width) stands for `ref` V."""
    x1 = 0.98
    x0 = x1 - float(length_axes)
    ax.annotate("", xy=(x1, 1.035), xytext=(x0, 1.035), xycoords="axes fraction", annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=0, shrinkB=0))
    ax.text(x0 - 0.01, 1.035, f"{ref:g} V", transform=ax.transAxes, ha="right", va="center", fontsize=7, color=color)


def _sections_grid(f: dict, d: dict):
    """The section arrays mirrored to both sides when the domain is a half: y, z, and per section u, v, w, wx, vof."""
    y, z = np.asarray(f["sec_y"], dtype=float), np.asarray(f["sec_z"], dtype=float)
    U, Vv, W, WX, F = (np.asarray(f[k], dtype=float) for k in ("sec_u", "sec_v", "sec_w", "sec_wx", "sec_vof"))
    if d["half"]:
        yf, U = _mirror(y, U)
        _, Vv = _mirror(y, Vv, -1.0)
        _, W = _mirror(y, W)
        _, WX = _mirror(y, WX, -1.0)
        _, F = _mirror(y, F)
        y = yf
    return y, z, U, Vv, W, WX, F


def _arrow_ref(speeds: np.ndarray) -> float:
    s = speeds[np.isfinite(speeds)]
    return _cv()._nice(float(np.percentile(s, 95))) if s.size else 0.05


def _sections_figure(f: dict, d: dict, out: Path, kind: str) -> dict:
    cv = _cv()
    plt = cv._plt()
    y, z, U, Vv, W, WX, F = _sections_grid(f, d)
    n = len(f["sec_x"])
    ncol = 3
    nrow = int(math.ceil(n / ncol))
    span_y, span_z = float(y[-1] - y[0]), float(z[-1] - z[0])
    pw = 5.0
    ph = pw * span_z / span_y
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * pw + 1.4, nrow * (ph + 0.55)), squeeze=False)
    water = np.nan_to_num(F, nan=0.0) >= 0.5
    sp = np.hypot(Vv, W)
    ref = _arrow_ref(np.where(water, sp, np.nan))
    scale = ref / (0.07 * span_y)                        # an arrow of `ref` is 7 % of the panel width
    step = max(1, len(y) // 20)
    if kind == "u":
        levels, cmap, label = np.linspace(0.3, 1.1, 17), "viridis", "u / V"
        field = np.where(water, U, np.nan)
    else:
        lim = cv._nice(cv._sym_limit(np.where(water, WX, np.nan), 97.0, floor=0.5))
        levels, cmap, label = np.linspace(-lim, lim, 21), "RdBu_r", "axial vorticity  ωx L / V"
        field = np.where(water, WX, np.nan)
    cf = None
    for i in range(nrow * ncol):
        ax = axes[i // ncol][i % ncol]
        if i >= n:
            ax.axis("off")
            continue
        cf = ax.contourf(y, z, field[i], levels=levels, cmap=cmap, extend="both")
        if kind == "vort":
            ax.contour(y, z, np.where(water[i], U[i], np.nan), levels=[0.6, 0.8, 0.95], colors=cv.INK, linewidths=0.5, alpha=0.6)
        Y, Z = np.meshgrid(y[::step], z[::step])
        vv, ww = np.where(water[i], Vv[i], np.nan)[::step, ::step], np.where(water[i], W[i], np.nan)[::step, ::step]
        q = ax.quiver(Y, Z, vv, ww, angles="xy", scale_units="xy", scale=scale, width=0.0028, color="white" if kind == "u" else cv.INK,
                      alpha=0.95, zorder=4)
        ax.contour(y, z, F[i], levels=[0.5], colors=cv.NAVY, linewidths=1.4)
        poly = _section_poly(d, float(f["sec_x"][i]))
        if poly is not None:
            ax.fill(poly[:, 0], poly[:, 1], color=cv.LIGHT, ec=cv.INK, lw=0.8, zorder=5)
        ax.set_aspect("equal")
        ax.set_xlim(y[0], y[-1])
        ax.set_ylim(z[0], z[-1])
        ax.set_title(_station_text(f, i), fontsize=9, color=cv.NAVY, loc="left")
        ax.tick_params(labelsize=7)
        if i % ncol == 0:
            ax.set_ylabel("z [m]", fontsize=8)
        if i // ncol == nrow - 1:
            ax.set_xlabel("y [m]  (looking forward)", fontsize=8)
        if i == ncol - 1:
            _key_arrow(ax, ref, (ref / scale) / span_y)
    H = fig.get_figheight()
    fig.subplots_adjust(right=0.9, hspace=0.35, wspace=0.12, top=1.0 - 0.75 / H, bottom=0.55 / H)
    cax = fig.add_axes([0.915, 0.15, 0.012, 0.7])
    cb = fig.colorbar(cf, cax=cax)
    cb.set_label(label)
    key = "sections_flow" if kind == "u" else "sections_vorticity"
    fig.suptitle(TITLES[key], x=0.02, ha="left", color=cv.NAVY, fontsize=13)
    path = cv._save(fig, out / f"{key}.png")
    stern = [i for i, lab in enumerate(f["meta"].get("section_labels") or []) if "behind" in lab]
    low = float(np.nanmin(np.where(water[stern[0]], U[stern[0]], np.nan))) if stern else float("nan")
    side = "both sides, the computed half mirrored about the centre plane" if d["half"] else "both sides"
    if kind == "u":
        cap = (f"Sections at {n} stations, looking forward ({side}): the axial velocity u/V in colour and the velocity in the plane of the section "
               f"as arrows (the key gives {ref:g} V); the free surface is the blue line, the hull section grey. "
               + (f"Just behind the stern u/V falls to {low:.2f}. " if math.isfinite(low) else "")
               + "The arrows show the flow going round the bilge and the secondary flow that feeds the wake.")
    else:
        sm = float(f["meta"].get("vorticity_smoothing_m") or 0.0)
        cap = (f"The same sections coloured by the axial vorticity ωx L/V (red anticlockwise, blue clockwise, looking forward; the mirrored side "
               "has the opposite sign), with u/V contours at 0.6, 0.8 and 0.95 and the in-plane velocity as arrows. A concentrated patch at the "
               "bilge that travels aft and down is a bilge vortex. "
               + (f"The velocities are smoothed over {1e3 * sm:.0f} mm (about one cell of the wake zone) before they are differentiated, and the "
                  "band at the free surface is left out." if sm else ""))
    return {"png": path, "title": TITLES[key], "caption": cap}


def png_sections_flow(f: dict, d: dict, out: Path) -> dict:
    return _sections_figure(f, d, out, "u")


def png_sections_vorticity(f: dict, d: dict, out: Path) -> dict:
    return _sections_figure(f, d, out, "vort")


def png_centre_plane(f: dict, d: dict, out: Path) -> dict:
    cv = _cv()
    plt = cv._plt()
    x, z = np.asarray(f["cen_x"], dtype=float), np.asarray(f["cen_z"], dtype=float)
    F = np.asarray(f["cen_vof"], dtype=float)
    U = _water(np.asarray(f["cen_u"], dtype=float), F)
    Wv = _water(np.asarray(f["cen_w"], dtype=float), F)
    CP = np.asarray(f["cen_cp"], dtype=float)
    E = float(np.clip(round((x[-1] - x[0]) / (z[-1] - z[0]) / 3.5), 1, 8))
    fig, axes = plt.subplots(2, 1, figsize=(15, 2 * (15 * (z[-1] - z[0]) * E / (x[-1] - x[0])) + 2.2), sharex=True)
    v, t = cv.side_triangles(d)
    xs, z_lo, z_hi = cv.side_outline(v, t)
    from matplotlib.colors import TwoSlopeNorm

    lo = 1.0 - cv._nice(max(0.1, 1.0 - float(np.nanpercentile(U, 1)))) if np.isfinite(U).any() else 0.5
    # at least ±0.1 about 1, so that the few per cent of speed-up below the hull show pale, not saturated
    hi = 1.0 + cv._nice(max(0.1, float(np.nanpercentile(U, 99.5)) - 1.0)) if np.isfinite(U).any() else 1.2
    c0 = axes[0].contourf(x, z, U, levels=np.linspace(lo, hi, 25), cmap="RdBu_r", norm=TwoSlopeNorm(1.0, lo, hi), extend="both")
    try:
        axes[0].streamplot(x, z, np.ma.masked_invalid(U), np.ma.masked_invalid(Wv), color=cv.INK, linewidth=0.5, density=(3.0, 0.9), arrowstyle="-")
    except Exception:
        pass
    m = cv._nice(cv._sym_limit(CP, 98.0, floor=0.02))
    c1 = axes[1].contourf(x, z, CP, levels=np.linspace(-m, m, 25), cmap="RdBu_r", extend="both")
    for ax, c, lab in ((axes[0], c0, "u / V"), (axes[1], c1, "C_p (still-water head removed)")):
        ax.fill_between(xs, z_lo, z_hi, color=cv.LIGHT, ec=cv.INK, lw=0.7, zorder=5)
        ax.contour(x, z, F, levels=[0.5], colors=cv.NAVY, linewidths=1.2)
        ax.set_aspect(E)
        ax.set_ylim(z[0], z[-1])
        ax.set_ylabel("z [m]")
        cb = fig.colorbar(c, ax=ax, fraction=0.02, pad=0.01)
        cb.set_label(lab)
        if c is c0:                                   # round ticks either side of 1
            cb.set_ticks(np.unique(np.round(np.r_[np.linspace(lo, 1.0, 5), np.linspace(1.0, hi, 3)], 4)))
    axes[1].set_xlim(x[0], x[-1])
    axes[1].set_xlabel(f"x [m]  (bow on the left, flow towards +x; vertical scale ×{E:g})")
    fig.subplots_adjust(hspace=0.12)
    cv._title(axes[0], TITLES["centre_plane"])
    path = cv._save(fig, out / "centre_plane.png")
    cap = (f"The centre plane y = 0 (vertical scale ×{E:g}): top, the axial velocity u/V with streamlines of the flow in the plane; bottom, the "
           "pressure coefficient of the flow (Fluent's static pressure less the still-water head, over ½ρV²). The hull profile is grey, the "
           "free surface the blue line: the bow wave, the stagnation pressure at the stem and the boundary layer thickening along the keel to "
           "the wake behind the stern.")
    return {"png": path, "title": TITLES["centre_plane"], "caption": cap}


def png_depth_planes(f: dict, d: dict, out: Path) -> dict:
    cv = _cv()
    plt = cv._plt()
    x, y = np.asarray(f["dep_x"], dtype=float), np.asarray(f["dep_y"], dtype=float)
    zs, fr = np.asarray(f["dep_z"], dtype=float), np.asarray(f["dep_frac"], dtype=float)
    Us = [_water(np.asarray(u, dtype=float), np.asarray(v, dtype=float)) for u, v in zip(f["dep_u"], f["dep_vof"])]
    Vs = [_water(np.asarray(u, dtype=float), np.asarray(v, dtype=float)) for u, v in zip(f["dep_v"], f["dep_vof"])]
    a = cv._nice(cv._sym_limit(np.concatenate([(u - 1.0).ravel() for u in Us]), 99.0, floor=0.05))
    yy = y
    if d["half"]:                                     # arrays are (y, x): mirror along the first axis
        Us = [_mirror(y, u, axis=0)[1] for u in Us]
        Vs = [_mirror(y, v, -1.0, axis=0)[1] for v in Vs]
        yy = np.r_[-y[::-1][:-1], y]
    h = 15 * (yy[-1] - yy[0]) / (x[-1] - x[0])
    fig, axes = plt.subplots(len(zs), 1, figsize=(15, len(zs) * h + 1.6), sharex=True, squeeze=False)
    cf = None
    for i, (z, u, v) in enumerate(zip(zs, Us, Vs)):
        ax = axes[i][0]
        cf = ax.contourf(x, yy, u, levels=np.linspace(1 - a, 1 + a, 25), cmap="RdBu_r", extend="both")
        try:
            ax.streamplot(x, yy, np.ma.masked_invalid(u), np.ma.masked_invalid(v), color=cv.INK, linewidth=0.45, density=(3.0, 0.8), arrowstyle="-")
        except Exception:
            pass
        poly = _depth_poly(d, float(z))
        if poly is not None:
            ax.fill(poly[:, 0], poly[:, 1], color=cv.LIGHT, ec=cv.INK, lw=0.7, zorder=5)
        ax.set_aspect("equal")
        ax.set_ylim(yy[0], yy[-1])
        ax.set_ylabel("y [m]", fontsize=8)
        ax.set_title(f"{100 * fr[i]:.0f} % of the draught below still water (z = {z:+.3f} m)", fontsize=9, color=cv.NAVY, loc="left")
        ax.tick_params(labelsize=7)
    axes[-1][0].set_xlim(x[0], x[-1])
    axes[-1][0].set_xlabel("x [m]  (bow on the left, flow towards +x)")
    H = fig.get_figheight()
    fig.subplots_adjust(right=0.9, hspace=0.4, top=1.0 - 0.7 / H, bottom=0.55 / H)
    cax = fig.add_axes([0.915, 0.15, 0.012, 0.7])
    cb = fig.colorbar(cf, cax=cax)
    cb.set_label("u / V")
    cb.set_ticks(np.round(np.linspace(1 - a, 1 + a, 11), 4))
    fig.suptitle(TITLES["depth_planes"], x=0.02, ha="left", color=cv.NAVY, fontsize=13)
    path = cv._save(fig, out / "depth_planes.png")
    cap = ("Horizontal planes at four depths, coloured by the axial velocity u/V, with streamlines of the flow in the plane and the hull section "
           "(grey). Near the surface the flow follows the waterline; near the keel it shows how the water passes under and round the bilge, "
           "and the width and depth of the wake behind the stern.")
    return {"png": path, "title": TITLES["depth_planes"], "caption": cap}


def wake_harmonics(theta: np.ndarray, ua: np.ndarray, n: int = 5) -> List[float]:
    """Amplitudes of the first n circumferential harmonics of the axial wake 1 - u/V (theta evenly spaced)."""
    w = 1.0 - np.asarray(ua, dtype=float)
    if not np.isfinite(w).all() or len(w) < 2 * n + 1:
        return []
    c = np.fft.rfft(w) / len(w)
    return [float(2.0 * abs(c[k])) for k in range(1, n + 1)]


def png_propeller_flow(f: dict, d: dict, out: Path) -> dict:
    cv = _cv()
    if "pp_u" not in f or "pd_ua" not in f:
        return _skip("no propeller plane in this run")
    plt = cv._plt()
    from matplotlib.patches import Circle

    y, z = np.asarray(f["pp_y"], dtype=float), np.asarray(f["pp_z"], dtype=float)
    F = np.asarray(f["pp_vof"], dtype=float)
    U, Vv, W = (np.asarray(f[k], dtype=float) for k in ("pp_u", "pp_v", "pp_w"))
    if d["half"]:
        yf, U = _mirror(y, U)
        _, Vv = _mirror(y, Vv, -1.0)
        _, W = _mirror(y, W)
        _, F = _mirror(y, F)
        y = yf
    water = np.nan_to_num(F, nan=0.0) >= 0.5
    U, Vv, W = (np.where(water, a, np.nan) for a in (U, Vv, W))
    dk = f["meta"].get("disk") or {}
    R = float(f["meta"].get("propeller_R") or 0.5 * float(dk.get("D", 1.0)))
    r, th = np.asarray(f["pd_r"], dtype=float), np.asarray(f["pd_theta"], dtype=float)
    UA, UT = np.asarray(f["pd_ua"], dtype=float), np.asarray(f["pd_ut"], dtype=float)
    fig = plt.figure(figsize=(15, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    cf = ax.contourf(y, z, U, levels=np.linspace(0.0, 1.1, 23), cmap="viridis", extend="both")
    step = max(1, len(y) // 22)
    sp = np.hypot(Vv, W)
    ref = _arrow_ref(sp)
    Y, Z = np.meshgrid(y[::step], z[::step])
    q = ax.quiver(Y, Z, Vv[::step, ::step], W[::step, ::step], angles="xy", scale_units="xy", scale=ref / (0.08 * (y[-1] - y[0])),
                  width=0.004, color="white", zorder=4)
    _key_arrow(ax, ref, (ref / (ref / (0.08 * (y[-1] - y[0])))) / (y[-1] - y[0]))
    ax.contour(y, z, F, levels=[0.5], colors=cv.NAVY, linewidths=1.4)
    poly = _section_poly(d, float(dk.get("x", 0.0))) if dk else None
    if poly is not None:
        ax.fill(poly[:, 0], poly[:, 1], color=cv.LIGHT, ec=cv.INK, lw=0.8, zorder=5)
    if dk:
        ax.add_patch(Circle((float(dk.get("y", 0.0)), float(dk["z"])), R, fill=False, ec="white", lw=1.4, ls="--", zorder=6))
    ax.set_aspect("equal")
    ax.set_xlim(y[0], y[-1])
    ax.set_ylim(z[0], z[-1])
    ax.set_xlabel("y [m]  (looking forward)")
    ax.set_ylabel("z [m]")
    cb = fig.colorbar(cf, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("u / V")
    ax.set_title("u/V and the in-plane velocity", fontsize=10, color=cv.NAVY, loc="left")
    deg = np.degrees(th)
    pick = [int(np.argmin(np.abs(r / R - x))) for x in (0.4, 0.6, 0.8, 1.0)]
    colors = [cv.NAVY, "#2E7D32", cv.AMBER, cv.RED]
    a1, a2 = fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    for k, c in zip(pick, colors):
        a1.plot(deg, UA[k], color=c, lw=1.6, label=f"r/R = {r[k] / R:.2f}")
        a2.plot(deg, UT[k], color=c, lw=1.6, label=f"r/R = {r[k] / R:.2f}")
    for a, lab, tt in ((a1, "u / V", "Axial velocity around the disk"), (a2, "u_t / V", "Tangential velocity around the disk")):
        a.set_xlim(0, 360)
        a.set_xticks(range(0, 361, 60))
        a.set_xlabel("angle [deg] from the top, clockwise looking forward")
        a.set_ylabel(lab)
        a.grid(alpha=0.3)
        a.set_title(tt, fontsize=10, color=cv.NAVY, loc="left")
    a1.legend(fontsize=8, loc="lower right")
    a2.axhline(0.0, color=cv.GREY, lw=0.8)
    fig.suptitle(TITLES["propeller_flow"], x=0.02, ha="left", color=cv.NAVY, fontsize=13)
    path = cv._save(fig, out / "propeller_flow.png")
    k7 = int(np.argmin(np.abs(r / R - 0.7)))
    hm = wake_harmonics(th, UA[k7])
    cap = ("The propeller plane looking forward: the axial velocity u/V with the in-plane velocity as arrows, the disk (dashed) and the hull "
           "section; then u/V and the tangential velocity u_t/V around the disk at four radii (tangential positive clockwise looking forward). "
           + (f"Harmonic amplitudes of the axial wake at 0.7 R, orders 1 to {len(hm)}: " + ", ".join(f"{a:.3f}" for a in hm) + ". " if hm else "")
           + "This is the nominal wake: the hull without a working propeller.")
    return {"png": path, "title": TITLES["propeller_flow"], "caption": cap, "harmonics_07R": hm}


def delta99(s: np.ndarray, u: np.ndarray) -> float:
    """Distance from the wall where the velocity first reaches 99 % of its outer value (NaN when it does not)."""
    s, u = np.asarray(s, dtype=float), np.asarray(u, dtype=float)
    ok = np.isfinite(u)
    if ok.sum() < 3:
        return float("nan")
    ue = float(np.nanmax(u[ok][-max(3, ok.sum() // 6):]))
    hit = np.flatnonzero(ok & (u >= 0.99 * ue))
    return float(s[hit[0]]) if hit.size else float("nan")


def png_boundary_layer(f: dict, d: dict, out: Path) -> dict:
    cv = _cv()
    if "bl_s" not in f or not len(f["bl_s"]):
        return _skip("no boundary-layer lines (no wetted side faces at the stations)")
    plt = cv._plt()
    S, Uu, fs = np.asarray(f["bl_s"], dtype=float), np.asarray(f["bl_u"], dtype=float), np.asarray(f["bl_f"], dtype=float)
    dfp = np.asarray(f["bl_delta_flat_plate"], dtype=float)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})
    colors = [cv.NAVY, "#2E7D32", cv.AMBER, cv.RED, cv.GREY]
    d99 = []
    for i in range(len(fs)):
        c = colors[i % len(colors)]
        ok = np.isfinite(S[i]) & np.isfinite(Uu[i])
        a1.plot(S[i][ok] * 1e3, Uu[i][ok], "o-", color=c, lw=1.6, ms=3.2, label=f"x/L = {fs[i]:.2f} from the bow")
        dd = delta99(S[i], Uu[i])
        d99.append(dd)
        if math.isfinite(dd):
            a1.axvline(dd * 1e3, color=c, lw=0.8, ls=":")
    a1.set_xscale("log")
    a1.set_xlabel("distance from the hull along its normal [mm]  (log scale)")
    a1.set_ylabel("velocity along the wall / V")
    a1.grid(alpha=0.3, which="both")
    a1.legend(fontsize=8, loc="upper left")
    a1.set_title("Velocity profiles at mid-draught on the side", fontsize=10, color=cv.NAVY, loc="left")
    L = float(f["meta"].get("L") or d["L"])
    xx = np.linspace(0.02, 1.0, 100)
    nu_ratio = None
    if len(fs) and math.isfinite(dfp[0]) and dfp[0] > 0:          # recover nu / V from the stored flat-plate thickness
        x0 = fs[0] * L
        re0 = (0.37 * x0 / dfp[0]) ** 5
        nu_ratio = x0 / re0
    if nu_ratio:
        a2.plot(xx, 1e3 * 0.37 * xx * L * (xx * L / nu_ratio) ** -0.2, color=cv.GREY, lw=1.4, ls="--", label="flat plate, turbulent (0.37 x Re_x^-0.2)")
    a2.plot(fs, 1e3 * np.asarray(d99), "o-", color=cv.NAVY, lw=1.8, label="CFD, δ₉₉ at mid-draught")
    a2.set_xlim(0, 1)
    a2.set_xlabel("x / L from the bow")
    a2.set_ylabel("boundary-layer thickness δ₉₉ [mm]")
    a2.grid(alpha=0.3)
    a2.legend(fontsize=8, loc="upper left")
    a2.set_title("Thickness along the hull", fontsize=10, color=cv.NAVY, loc="left")
    fig.suptitle(TITLES["boundary_layer"], x=0.02, ha="left", color=cv.NAVY, fontsize=13)
    path = cv._save(fig, out / "boundary_layer.png")
    h = float(f["meta"].get("bl_first_cell_centre") or 0.0)
    cells = bool(f["meta"].get("bl_from_cells"))
    cap = ("Velocity along the wall against the distance from the hull, on the side at mid-draught, at four stations; the dotted lines mark "
           "δ₉₉, where the velocity reaches 99 % of its outer value. "
           + ("Each point is one cell the hull normal passes through, at its centre and its wall distance as Fluent stores them. " if cells else "")
           + "Each profile starts at the centre of the first cell"
           + (f" ({1e3 * h:.2f} mm from the wall)" if h else "")
           + ": below it the wall function of the turbulence model applies, so the profile does not go to zero. Right: the thickness along "
           "the hull against a turbulent flat plate of the same length; a thicker layer towards the stern is the effect of the hull's "
           "afterbody shape.")
    return {"png": path, "title": TITLES["boundary_layer"], "caption": cap, "delta99_m": [float(x) for x in d99]}


def render_streamlines(work, d: dict, f: dict) -> dict:
    """3-D streamlines with the hull, from below the bow quarter and from the stern quarter (PyVista, off screen;
    called from cfd_views.render_3d in its own process)."""
    import pyvista as pv

    cv = _cv()
    P, off, u = np.asarray(f["sl_points"], dtype=float), np.asarray(f["sl_offsets"], dtype=np.int64), np.asarray(f["sl_u"], dtype=float)
    if len(off) < 2:
        return _skip("no streamlines")
    L, T = d["L"], d["T"]
    hv = np.asarray(d["hull_vertices"], dtype=float)
    ht = cv._outward(hv, np.asarray(d["hull_triangles"], dtype=np.int64), 1)
    if d["half"]:
        hv, ht, _ = cv._mirror_y(hv, ht)
    hull = cv._poly_mesh(pv, hv, ht)
    lines = []
    for k in range(len(off) - 1):
        seg = P[off[k]:off[k + 1]]
        uu = u[off[k]:off[k + 1]]
        for sgn in ((1.0, -1.0) if d["half"] else (1.0,)):
            q = seg * np.array([1.0, sgn, 1.0])
            ln = pv.lines_from_points(q)
            ln.point_data["u/V"] = uu
            lines.append(ln.tube(radius=0.0016 * L))
    tubes = lines[0].merge(lines[1:]) if len(lines) > 1 else lines[0]
    out = Path(work) / "post" / "views"
    lo, hi = np.nanpercentile(u, [2, 98])
    xb, xs = float(d.get("x_bow", -0.5 * L)), float(d.get("x_stern", 0.5 * L))

    def shot(position, focal, path):
        # one plotter per picture: an off-screen plotter keeps its first camera for every later screenshot
        pl = pv.Plotter(off_screen=True, window_size=(1800, 1000))
        pl.set_background("white")
        pl.add_mesh(hull, color="#A9B4C2", smooth_shading=True, specular=0.2, ambient=0.15, diffuse=0.85)
        pl.add_mesh(tubes, scalars="u/V", cmap="viridis", clim=[float(lo), float(hi)], smooth_shading=True,
                    scalar_bar_args=dict(title="u / V along the streamline", color="black", vertical=False, position_x=0.3, position_y=0.04,
                                         width=0.4, height=0.05, title_font_size=18, label_font_size=14, fmt="%.2f"))
        pl.set_scale(zscale=2.0)
        pl.camera_position = [position, focal, (0.0, 0.0, 1.0)]
        pl.reset_camera_clipping_range()
        pl.render()
        pl.screenshot(str(path))
        pl.close()

    p1 = out / "render_streamlines.png"
    shot((xb - 0.55 * L, -0.95 * L, -0.75 * L), (xb + 0.45 * L, 0.0, -1.6 * T), p1)        # below the bow quarter
    p2 = out / "render_streamlines_stern.png"
    shot((xs + 0.6 * L, -0.85 * L, -0.55 * L), (xs - 0.35 * L, 0.0, -1.4 * T), p2)         # below the stern quarter
    return {"png": str(p1), "png_stern": str(p2), "title": TITLES["render_streamlines"],
            "caption": f"{len(off) - 1} streamlines from a rake just ahead of the bow and from just off the bilge, around the hull seen from below the "
                       "bow quarter and from below the stern quarter (vertical scale ×2), coloured by the axial velocity along them"
                       + (", the computed half mirrored about the centre plane" if d["half"] else "") + "."}


def make(work, d: dict, out: Path, log: Callable[[str], None] = print) -> Dict[str, dict]:
    """The PNG views of the flow (everything but the 3-D rendering) from post/flowfield.npz."""
    from . import flowfield

    f, reason = flowfield.load_current(work)
    if f is None:
        return {k: _skip(reason) for k in KEYS if k != "render_streamlines"}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    views: Dict[str, dict] = {}
    jobs = (("sections_flow", png_sections_flow), ("sections_vorticity", png_sections_vorticity), ("centre_plane", png_centre_plane),
            ("depth_planes", png_depth_planes), ("propeller_flow", png_propeller_flow), ("boundary_layer", png_boundary_layer))
    for key, job in jobs:
        try:
            views[key] = job(f, d, out)
        except Exception as exc:
            views[key] = _skip(f"failed: {type(exc).__name__}: {exc}")
    return views


def update_views(work, log: Callable[[str], None] = print, render: bool = True) -> Dict[str, dict]:
    """Draw the flow views of a run folder and add them to post/views/views.json, leaving the other views as they are
    (after the flow was read again outside the post stage).  Renders in this process: call it from a subprocess."""
    import json

    from . import cfd_views

    d = cfd_views.load(work)
    if d is None:
        return {}
    out = Path(work) / "post" / "views"
    out.mkdir(parents=True, exist_ok=True)
    views = make(work, d, out, log)
    if render:
        try:
            from . import flowfield

            f, why = flowfield.load_current(work)
            views["render_streamlines"] = render_streamlines(work, d, f) if f is not None else _skip(why)
        except Exception as exc:
            views["render_streamlines"] = _skip(f"failed: {type(exc).__name__}: {exc}")
    vj = out / "views.json"
    try:
        allv = json.loads(vj.read_text(encoding="utf-8")) if vj.is_file() else {}
    except Exception:
        allv = {}
    allv.update(views)
    vj.write_text(json.dumps(allv, indent=1, default=float), encoding="utf-8")
    try:                                                 # the numbers behind the new pictures, as CSV next to them
        from . import scene_data

        scene_data.write_all(work, d, allv, log)
    except Exception as exc:
        log(f"the data behind the pictures were not written: {exc}")
    return views
