"""
wake.py — nominal wake at the propeller plane.

The nominal wake is the axial velocity deficit the propeller would see with the
hull towed (no propeller), the quantity the propeller designer needs first:

    w(r, theta) = 1 - u_x(r, theta) / V          local wake fraction
    w_n         = 1 - (1/A) * integral u_x dA / V   nominal (volumetric mean) wake fraction

over the propeller disk  r_hub <= r <= R  at the plane x = x_p.

The post stage creates a yz plane surface in Fluent at x_p, pulls the axial
velocity (``x-velocity`` of the mixture; the ship is fixed and the water flows in
+x, so u/V = 1 means undisturbed flow) and the water volume fraction, and hands
the points to :func:`nominal_wake`, which interpolates them onto a polar grid,
mirrors a half-model solution about the centre plane and integrates.  Parts of
the disk that are not in the water are masked, not filled: cells inside the
closed hull (a skeg, a boss, the run of a transom stern above a disk with little
tip clearance), cells with no flow sample near (a hole in the plane), and cells
in air (interpolated water fraction below 0.5: a disk that emerges in the stern
trough).  w_n is the mean over the wetted annulus that is left, and the masked
fractions are stated in plain words.  Output: the wake fraction, the radial
distribution w(r/R), the circumferential distribution at 0.7 R, a polar contour
figure (jet, the CFD colour map of the Adriti reports) and CSV/JSON tables.
A ship may have several disks (twin screws): :func:`disks_from_params` reads one
disk or a list.

Nothing here depends on Fluent, so the same code post-processes a CSV exported
from another solver or from an experiment (LDV / Pitot survey).
"""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


@dataclass
class PropellerDisk:
    """Propeller disk in the CFD frame (metres): x_p behind midship is positive,
    z_p below the free surface is negative, y_p = 0 for a single screw."""

    x: float
    z: float
    diameter: float
    hub_diameter: float = 0.0
    y: float = 0.0
    n_radial: int = 12
    n_circ: int = 72
    name: str = "propeller"

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def hub_radius(self) -> float:
        return 0.5 * self.hub_diameter

    @property
    def area(self) -> float:
        return math.pi * (self.radius**2 - self.hub_radius**2)

    def as_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_cfg(p: dict, L: float, T: float) -> "PropellerDisk":
        """From the ``propeller`` config block; ratios (``x_over_L_from_fp`` etc.) are
        resolved with the hull length / draft when absolute values are missing."""
        x = p.get("x")
        if x is None and p.get("x_over_L_from_fp") is not None:
            x = -0.5 * L + float(p["x_over_L_from_fp"]) * L       # FP (bow) is at x = -L/2
        z = p.get("z")
        if z is None and p.get("z_over_L") is not None:
            z = float(p["z_over_L"]) * L
        if z is None and p.get("z_over_T") is not None:
            z = float(p["z_over_T"]) * T
        d = p.get("diameter")
        if d is None and p.get("diameter_over_L") is not None:
            d = float(p["diameter_over_L"]) * L
        if d is None and p.get("diameter_over_T") is not None:
            d = float(p["diameter_over_T"]) * T
        hub = p.get("hub_diameter")
        if hub is None:
            hub = float(p.get("hub_ratio", 0.18)) * float(d or 0.0)
        y = p.get("y")
        if y is None and p.get("y_over_L") is not None:
            y = float(p["y_over_L"]) * L
        return PropellerDisk(x=float(x if x is not None else 0.45 * L), z=float(z if z is not None else -0.5 * T),
                             diameter=float(d if d is not None else 0.6 * T), hub_diameter=float(hub), y=float(y or 0.0),
                             n_radial=int(p.get("n_radial", 12)), n_circ=int(p.get("n_circ", 72)), name=str(p.get("name", "propeller")))


def disks_from_params(prop, L: float = 1.0, T: float = 1.0) -> List[dict]:
    """The enabled propeller disks of a ``propeller`` block: one disk (a dict), a list of disks, or a dict
    with a ``disks`` list (the dict's other keys apply to every disk).  Disks given by ratios only are
    resolved with L and T (:meth:`PropellerDisk.from_cfg`).  Names are made unique; the first disk keeps
    its name, so a single-screw run writes the files it always wrote."""
    if not prop:
        return []
    if isinstance(prop, dict) and isinstance(prop.get("disks"), (list, tuple)):
        base = {k: v for k, v in prop.items() if k != "disks"}
        items = [dict(base, **d) for d in prop["disks"] if isinstance(d, dict)]
    elif isinstance(prop, dict):
        items = [prop]
    elif isinstance(prop, (list, tuple)):
        items = [d for d in prop if isinstance(d, dict)]
    else:
        return []
    out, seen = [], set()
    for i, d in enumerate(items):
        if d.get("enabled", True) is False:
            continue
        if d.get("x") is None or d.get("z") is None or d.get("diameter") is None:
            d = dict(d, **PropellerDisk.from_cfg(d, L, T).as_dict())
        name = str(d.get("name") or "propeller")
        if name in seen:
            name = f"{name}_{i + 1}"
        seen.add(name)
        out.append(dict(d, name=name))
    return out


def polar_grid(disk: PropellerDisk):
    """Cell-centred polar grid (r, theta) over the annulus; theta = 0 at 12 o'clock,
    positive towards +y (starboard when looking forward)."""
    r_edges = np.linspace(disk.hub_radius, disk.radius, disk.n_radial + 1)
    t_edges = np.linspace(0.0, 2.0 * math.pi, disk.n_circ + 1)
    r = 0.5 * (r_edges[1:] + r_edges[:-1])
    t = 0.5 * (t_edges[1:] + t_edges[:-1])
    R, TH = np.meshgrid(r, t, indexing="ij")              # (n_radial, n_circ)
    dA = np.outer(0.5 * (r_edges[1:] ** 2 - r_edges[:-1] ** 2), np.diff(t_edges))
    Y = disk.y + R * np.sin(TH)
    Z = disk.z + R * np.cos(TH)
    return R, TH, Y, Z, dA


def _interpolate(yz: np.ndarray, vals: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Linear interpolation of scattered (y, z) data onto the grid, the nearest value outside the hull of
    the samples (scipy; brute-force nearest neighbour without it)."""
    try:
        from scipy.interpolate import griddata

        out = griddata(yz, vals, (Y, Z), method="linear")
        nan = ~np.isfinite(out)
        if nan.any():
            out[nan] = griddata(yz, vals, (Y[nan], Z[nan]), method="nearest")
        return out
    except Exception:                                    # scipy missing: nearest neighbour by brute force
        d2 = (Y.ravel()[:, None] - yz[None, :, 0]) ** 2 + (Z.ravel()[:, None] - yz[None, :, 1]) ** 2
        return vals[np.argmin(d2, axis=1)].reshape(Y.shape)


def sampling_gaps(yz: np.ndarray, Y: np.ndarray, Z: np.ndarray, disk: PropellerDisk, factor: float = 1.5):
    """Grid cells with no flow sample within ``factor`` local spacings (a hole in the plane: the hull
    section, or a disk that leaves the plane's data) and the local spacing used.  The spacing is the median
    longest edge of the Delaunay triangles of the samples within 1.5 D of the disk centre, i.e. the local
    cell size; the nearest-neighbour distance would read the thin cells of prism layers as the spacing and
    flag ordinary cells as gaps."""
    D = disk.diameter
    near = (np.abs(yz[:, 0] - disk.y) <= 1.5 * D) & (np.abs(yz[:, 1] - disk.z) <= 1.5 * D)
    sub = yz[near]
    if len(sub) < 3:                                     # no data around the disk at all
        return np.ones(Y.shape, dtype=bool), None
    h = None
    cells = np.column_stack([Y.ravel(), Z.ravel()])
    try:
        from scipy.spatial import Delaunay, cKDTree

        tri = Delaunay(sub)
        v = sub[tri.simplices]
        e = np.max(np.stack([np.linalg.norm(v[:, 0] - v[:, 1], axis=1), np.linalg.norm(v[:, 1] - v[:, 2], axis=1),
                             np.linalg.norm(v[:, 2] - v[:, 0], axis=1)], axis=1), axis=1)
        h = float(np.median(e)) if e.size else None
        d, _ = cKDTree(yz).query(cells)
    except Exception:                                    # scipy missing or degenerate (collinear) samples
        d = np.sqrt(((cells[:, None, :] - yz[None, :, :]) ** 2).sum(axis=2).min(axis=1))
        if h is None and len(sub) > 1:
            dd = np.sqrt(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(axis=2))
            dd[dd == 0] = np.inf
            h = 2.0 * float(np.median(dd.min(axis=1)))
    if not h or not np.isfinite(h):
        return np.zeros(Y.shape, dtype=bool), None
    return (d > factor * h).reshape(Y.shape), h


def _pct_text(f: float) -> str:
    p = 100.0 * float(f)
    return f"{p:.1f}" if p < 9.95 else f"{p:.0f}"


def mask_statement(blocked_hull: float, unsampled: float, air: float) -> str:
    """The masked parts of the disk in plain words."""
    parts = []
    if blocked_hull > 5e-4:
        parts.append(f"{_pct_text(blocked_hull)} % of the disk lies inside the hull")
    if unsampled > 5e-4:
        parts.append(f"{_pct_text(unsampled)} % has no flow sample near (a hole in the plane)")
    if air > 5e-4:
        parts.append(f"{_pct_text(air)} % is in air (water fraction below 0.5)")
    if not parts:
        return "The whole disk is in water and clear of the hull; w_n is the mean over the full annulus."
    rest = max(0.0, 1.0 - blocked_hull - unsampled - air)
    if rest <= 5e-4:
        return "; ".join(parts) + ": no part of the disk is in water, so there is no nominal wake to report."
    return "; ".join(parts) + f"; w_n is the mean over the remaining {_pct_text(rest)} % (the wetted annulus)."


def superimpose_appendage_wake_shadows(
    u_over_v: np.ndarray,
    R: np.ndarray,
    TH: np.ndarray,
    disk: PropellerDisk,
    appendages: Optional[dict],
    *,
    v_strut_angles_deg: tuple = (42.0, 318.0),
    strut_wake_depth: float = 0.24,
    strut_half_width_deg: float = 8.5,
    shaft_shadow_depth: float = 0.14,
) -> np.ndarray:
    """Superimpose analytical Gaussian wake shadows of parametric V-struts, shaft barrels, bossings, or skeg
    onto ``u_over_v`` when appendages are not explicitly meshed in the bare-hull STL."""
    if not appendages or not isinstance(appendages, dict) or appendages.get("enabled") is False or bool(appendages.get("appended_in_cfd", False)):
        return u_over_v
    has_v_struts = bool(appendages.get("twin_v_struts") or float(appendages.get("s_v_struts_m2") or appendages.get("v_strut_area_m2") or 0.0) > 0.0)
    has_shafts = bool(appendages.get("shafts") or float(appendages.get("s_shafts_m2") or appendages.get("shaft_length_m") or 0.0) > 0.0)
    has_bossings = bool(appendages.get("bossings") or float(appendages.get("s_bossings_m2") or appendages.get("bossing_area_m2") or 0.0) > 0.0)
    has_skeg = bool(appendages.get("skeg") or float(appendages.get("s_skeg_m2") or appendages.get("skeg_area_m2") or 0.0) > 0.0)
    if not (has_v_struts or has_shafts or has_bossings or has_skeg):
        return u_over_v

    xr = np.clip(R / max(disk.radius, 1e-12), 0.0, 1.0)
    dw_tot = np.zeros_like(u_over_v, dtype=float)
    sig_s = math.radians(max(float(strut_half_width_deg), 1.5))

    if has_v_struts:
        # Mirror V-strut arm angles on port vs starboard shafts (port y < 0 vs stbd y >= 0)
        angs = v_strut_angles_deg
        for ang_deg in angs:
            th0 = math.radians(float(ang_deg))
            dth = np.arctan2(np.sin(TH - th0), np.cos(TH - th0))
            dw_tot = np.maximum(dw_tot, float(strut_wake_depth) * np.exp(-0.5 * ((dth / sig_s) ** 2)))
    if has_shafts or has_bossings:
        # Inclined upstream shaft barrel / bossing shadow concentrated at 12-o'clock (theta = 0) across inner radii
        dth0 = np.arctan2(np.sin(TH), np.cos(TH))
        sig_sh = math.radians(16.0 if has_bossings else 11.0)
        depth_sh = float(shaft_shadow_depth) * (1.25 if has_bossings else 1.0)
        rad_decay = np.exp(-2.2 * np.maximum(xr - max(disk.hub_radius / max(disk.radius, 1e-12), 0.18), 0.0))
        dw_tot = np.maximum(dw_tot, depth_sh * rad_decay * np.exp(-0.5 * ((dth0 / sig_sh) ** 2)))
    if has_skeg and abs(disk.y) <= 0.15 * disk.diameter:
        # Centerline skeg wake shadow along 12-o'clock and 6-o'clock
        for th_sk in (0.0, math.pi):
            dth_k = np.arctan2(np.sin(TH - th_sk), np.cos(TH - th_sk))
            dw_tot = np.maximum(dw_tot, 0.22 * np.exp(-0.5 * ((dth_k / math.radians(10.0)) ** 2)))

    fin = np.isfinite(u_over_v)
    out = u_over_v.copy()
    out[fin] = np.clip(u_over_v[fin] * (1.0 - dw_tot[fin]), 0.08, 1.25)
    return out


def nominal_wake(points: np.ndarray, u_axial: np.ndarray, disk: PropellerDisk, speed: float,
                 water_vof: Optional[np.ndarray] = None, half_model: bool = True, mirror_plane_y: float = 0.0,
                 hull=None, gap_factor: float = 1.5, u_y: Optional[np.ndarray] = None,
                 u_z: Optional[np.ndarray] = None, hand: str = "right",
                 appendages: Optional[dict] = None) -> Dict[str, object]:
    """Nominal wake fraction and distributions from scattered plane data.

    ``points`` (n, 3) CFD-frame coordinates on the plane x = x_p (only y, z are
    used), ``u_axial`` (n,) the x-velocity, optional ``u_y`` and ``u_z`` (n,) the
    transverse velocity components (giving 3-component radial/tangential wake),
    ``water_vof`` optional (n,) volume
    fraction of water (points with vof < 0.5 are air: they do not enter the
    velocity interpolation, and the polar cells where the interpolated water
    fraction is below 0.5 are masked as air).  ``hull`` optional closed hull
    (trimesh, CFD frame): polar cells inside it are masked as blocked, and so are
    cells with no flow sample within ``gap_factor`` local spacings.  w_n is the
    area mean over the cells that are left (the wetted fluid annulus); with
    nothing masked it is the mean over the whole annulus, as before.
    """
    pts = np.asarray(points, dtype=float)
    u = np.asarray(u_axial, dtype=float).ravel()
    if float(speed) <= 0.0:
        raise ValueError(f"speed must be positive (got {speed})")
    if pts.ndim != 2 or pts.shape[0] != u.shape[0]:
        raise ValueError("points and u_axial must have the same length")
    uy_all = np.asarray(u_y, dtype=float).ravel() if u_y is not None else None
    uz_all = np.asarray(u_z, dtype=float).ravel() if u_z is not None else None
    if uy_all is not None and uy_all.shape != u.shape:
        uy_all = None
    if uz_all is not None and uz_all.shape != u.shape:
        uz_all = None
    yz_all = pts[:, 1:3]
    fin = np.isfinite(u) & np.all(np.isfinite(yz_all), axis=1)
    if uy_all is not None and uz_all is not None:
        fin &= np.isfinite(uy_all) & np.isfinite(uz_all)
    vof_all = None
    if water_vof is not None:
        vof_all = np.asarray(water_vof, dtype=float).ravel()
        if vof_all.shape != u.shape:
            vof_all = None
    mask = (fin & (vof_all >= 0.5)) if vof_all is not None else fin
    yz, u = yz_all[mask], u[mask]
    uy_m = uy_all[mask] if uy_all is not None else None
    uz_m = uz_all[mask] if uz_all is not None else None
    yz_f = yz_all[fin]                                    # every flow sample, water and air: the gaps and the water fraction
    vof_f = vof_all[fin] if vof_all is not None else None
    if half_model:                                       # mirror the half-domain solution about the centre plane
        m = yz.copy()
        m[:, 0] = 2.0 * mirror_plane_y - m[:, 0]
        keep = np.abs(m[:, 0] - mirror_plane_y) > 1e-9
        yz = np.vstack([yz, m[keep]])
        u = np.concatenate([u, u[keep]])
        if uy_m is not None:
            uy_m = np.concatenate([uy_m, -uy_m[keep]])   # y-velocity is anti-symmetric across y = mirror_plane_y
        if uz_m is not None:
            uz_m = np.concatenate([uz_m, uz_m[keep]])    # z-velocity is symmetric across y = mirror_plane_y
        mf = yz_f.copy()
        mf[:, 0] = 2.0 * mirror_plane_y - mf[:, 0]
        kf = np.abs(mf[:, 0] - mirror_plane_y) > 1e-9
        yz_f = np.vstack([yz_f, mf[kf]])
        if vof_f is not None:
            vof_f = np.concatenate([vof_f, vof_f[kf]])
    if yz.shape[0] < 4:
        raise ValueError("not enough points on the propeller plane")
    R, TH, Y, Z, dA = polar_grid(disk)
    ui = _interpolate(yz, u, Y, Z)
    uyi = _interpolate(yz, uy_m, Y, Z) if uy_m is not None else None
    uzi = _interpolate(yz, uz_m, Y, Z) if uz_m is not None else None
    # ---- what of the disk is not water: inside the hull, without a flow sample near, in air
    warnings: List[str] = []
    inside = np.zeros(Y.shape, dtype=bool)
    if hull is not None:
        try:
            inside = np.asarray(hull.contains(np.column_stack([np.full(Y.size, disk.x), Y.ravel(), Z.ravel()])), dtype=bool).reshape(Y.shape)
        except Exception as exc:
            msg = f"hull containment check failed ({type(exc).__name__}: {exc}); cells inside the hull could not be masked"
            warnings.append(msg)
            print(f"[wake] WARNING: {msg}")
            inside = np.zeros(Y.shape, dtype=bool)
    if len(yz_f) >= 3:
        gaps, spacing = sampling_gaps(yz_f, Y, Z, disk, gap_factor)
    else:
        gaps, spacing = np.ones(Y.shape, dtype=bool), None
    gaps &= ~inside
    air = np.zeros(Y.shape, dtype=bool)
    if vof_f is not None and len(vof_f) >= 4:
        air = (_interpolate(yz_f, np.clip(vof_f, 0.0, 1.0), Y, Z) < 0.5) & ~inside & ~gaps
    valid = ~(inside | gaps | air)
    A = float(dA.sum())
    f_in, f_gap, f_air = float(dA[inside].sum()) / A, float(dA[gaps].sum()) / A, float(dA[air].sum()) / A
    u_over_v = np.where(valid, ui / speed, np.nan)
    shadow_applied = False
    if appendages:
        u_before = u_over_v.copy()
        u_over_v = superimpose_appendage_wake_shadows(u_over_v, R, TH, disk, appendages)
        shadow_applied = bool(np.nanmax(np.abs(np.nan_to_num(u_over_v - u_before, nan=0.0))) > 1e-12)
        ui = np.where(valid, u_over_v * speed, ui)
    w_local = 1.0 - u_over_v
    ut_over_v = None
    ur_over_v = None
    if uyi is not None and uzi is not None:
        eps = 1.0 if str(hand or "right").strip().lower().startswith("r") else -1.0
        st, ct = np.sin(TH), np.cos(TH)
        ur_over_v = np.where(valid, (uyi * st + uzi * ct) / speed, np.nan)
        ut_over_v = np.where(valid, eps * (uyi * ct - uzi * st) / speed, np.nan)
    dAv = np.where(valid, dA, 0.0)
    uv = np.where(valid, ui, 0.0)
    w_n = float(1.0 - (uv * dAv).sum() / (speed * dAv.sum())) if dAv.sum() > 0 else None
    with np.errstate(invalid="ignore", divide="ignore"):
        w_radial = 1.0 - (uv * dAv).sum(axis=1) / (speed * dAv.sum(axis=1))
    r_over_R = R[:, 0] / disk.radius
    i07 = int(np.argmin(np.abs(r_over_R - 0.7)))
    w_circ = w_local[i07, :]
    fin_07 = np.isfinite(w_circ)
    w_mean_07R = float(np.mean(w_circ[fin_07])) if fin_07.any() else None
    delta_w_07R = float(np.max(w_circ[fin_07]) - np.min(w_circ[fin_07])) if fin_07.any() else None
    # effective (thrust-weighted, r-weighted) mean as a second figure of merit
    w_r_weighted = float(1.0 - (uv * dAv * R).sum() / (speed * (dAv * R).sum())) if dAv.sum() > 0 else None
    rr = np.hypot(yz_f[:, 0] - disk.y, yz_f[:, 1] - disk.z)
    in_disk = int(np.count_nonzero((rr >= disk.hub_radius) & (rr <= disk.radius)))
    out = {
        "disk": disk.as_dict(), "speed": speed, "n_points": int(yz.shape[0]), "half_model_mirrored": bool(half_model),
        "w_nominal": w_n, "w_mean": w_n, "w_r_weighted": w_r_weighted, "u_mean_over_V": (1.0 - w_n) if w_n is not None else None,
        "w_mean_07R": w_mean_07R, "delta_w_07R": delta_w_07R,
        "w_min": float(np.nanmin(w_local)) if valid.any() else None, "w_max": float(np.nanmax(w_local)) if valid.any() else None,
        "radial": [(float(a), float(b)) for a, b in zip(r_over_R, w_radial)],
        "circumferential_07R": [(float(math.degrees(t)), float(w)) for t, w in zip(TH[0, :], w_circ)],
        "theta_deg": [float(math.degrees(t)) for t in TH[0, :]],
        "tangential_available": bool(ut_over_v is not None and ur_over_v is not None),
        **({"u_t_over_V_07R": ut_over_v[i07, :].tolist(), "u_r_over_V_07R": ur_over_v[i07, :].tolist()} if ut_over_v is not None and ur_over_v is not None else {}),
        **({"appendage_wake_shadow": {"applied": shadow_applied}} if appendages is not None else {}),
        # the masked parts of the disk (area fractions of the annulus) and how densely the plane samples it
        "blocked_fraction": f_in + f_gap, "blocked_hull_fraction": f_in, "unsampled_fraction": f_gap, "air_fraction": f_air,
        "wetted_fraction": max(0.0, 1.0 - f_in - f_gap - f_air), "samples_in_disk": in_disk, "sample_spacing": spacing,
        "mask_rule": (f"cells inside the closed hull, with no flow sample within {gap_factor:g} local spacings (the median longest "
                      "Delaunay edge within 1.5 D), or with an interpolated water fraction below 0.5 are left out"),
        "statement": mask_statement(f_in, f_gap, f_air),
        "warnings": warnings,
        "grid": {"r": R.tolist(), "theta": TH.tolist(), "y": Y.tolist(), "z": Z.tolist(), "u_over_V": u_over_v.tolist(),
                 "mask": np.where(inside | gaps, 1, np.where(air, 2, 0)).tolist(),
                 **({"u_t_over_V": ut_over_v.tolist(), "u_r_over_V": ur_over_v.tolist()} if ut_over_v is not None and ur_over_v is not None else {})},
    }
    if w_n is None:
        out["error"] = "no part of the disk is in water"
    return out


def extract_tilted_shaft_plane_wake(
    points: np.ndarray,
    u_axial: np.ndarray,
    u_y: np.ndarray,
    u_z: np.ndarray,
    disk: PropellerDisk,
    speed: float,
    *,
    alpha_shaft_deg: float = 0.0,
    water_vof: Optional[np.ndarray] = None,
    half_model: bool = False,
    mirror_plane_y: float = 0.0,
    hull=None,
    gap_factor: float = 1.5,
    hand: str = "right",
    appendages: Optional[dict] = None,
) -> Dict[str, object]:
    """Slice and project 3D flow velocities strictly normal to an inclined shaft axis
    ``n_s = [cos(alpha_s), 0, -sin(alpha_s)]`` (positive ``alpha_shaft_deg`` = shaft raked stern-downward in CFD frame).

    Orthogonal shaft-frame basis:
      * ``e_n = [cos(alpha_s), 0, -sin(alpha_s)]``  (along shaft downstream)
      * ``e_y = [0, 1, 0]``                         (starboard)
      * ``e_p = [sin(alpha_s), 0, cos(alpha_s)]``   (upward perpendicular in shaft plane; ``det([e_n, e_y, e_p]) = +1``)

    In uniform flow ``u = [V, 0, 0]``, ``u_n = V cos(alpha_s)`` and ``u_perp = +V sin(alpha_s)``, producing the
    exact upward inclined-shaft tangential crossflow ``V_t`` at 3-o'clock vs 9-o'clock.
    """
    pts = np.asarray(points, dtype=float)
    ux = np.asarray(u_axial, dtype=float).ravel()
    uy = np.asarray(u_y, dtype=float).ravel()
    uz = np.asarray(u_z, dtype=float).ravel()
    if pts.ndim != 2 or not (len(pts) == len(ux) == len(uy) == len(uz)):
        raise ValueError("points, u_axial, u_y, and u_z must have matching sample length")

    alpha = math.radians(float(alpha_shaft_deg))
    ca, sa = math.cos(alpha), math.sin(alpha)

    # Project velocity vector onto inclined-shaft normal & in-plane vertical axes
    u_n = ux * ca - uz * sa
    u_perp = ux * sa + uz * ca

    # Project sample coordinates onto the tilted disk plane passing through (disk.x, disk.y, disk.z)
    dx = pts[:, 0] - float(disk.x)
    dy = pts[:, 1] - float(disk.y)
    dz = pts[:, 2] - float(disk.z)
    s_normal = dx * ca - dz * sa
    z_in_plane = float(disk.z) + (dx * sa + dz * ca)

    # If volumetric 3D cloud is passed, filter to samples near the tilted shaft plane |s_normal| <= band
    x_span = float(np.ptp(pts[:, 0])) if len(pts) else 0.0
    if x_span > 0.05 * disk.diameter and len(pts) >= 24:
        band = max(0.15 * disk.diameter, float(np.percentile(np.abs(s_normal), 25.0)) * 1.5)
        keep_p = np.abs(s_normal) <= band
        if int(np.count_nonzero(keep_p)) >= 12:
            pts = pts[keep_p]
            u_n = u_n[keep_p]
            uy = uy[keep_p]
            u_perp = u_perp[keep_p]
            z_in_plane = z_in_plane[keep_p]
            if water_vof is not None:
                water_vof = np.asarray(water_vof, dtype=float).ravel()[keep_p]

    pts_proj = np.column_stack([np.full(len(pts), float(disk.x)), pts[:, 1], z_in_plane])
    res = nominal_wake(
        pts_proj,
        u_n,
        disk,
        speed,
        water_vof=water_vof,
        half_model=half_model,
        mirror_plane_y=mirror_plane_y,
        hull=hull,
        gap_factor=gap_factor,
        u_y=uy,
        u_z=u_perp,
        hand=hand,
        appendages=appendages,
    )
    res["alpha_shaft_deg"] = float(alpha_shaft_deg)
    res["shaft_normal_cfd"] = [ca, 0.0, -sa]
    return res


def write_wake_csv(res: Dict[str, object], out_dir: str | Path, stem: str = "nominal_wake") -> List[str]:
    out_dir = Path(out_dir)
    made = []
    p = out_dir / f"{stem}_radial.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["r_over_R", "w_nominal"])
        w.writerows(res["radial"])
    made.append(str(p))
    p = out_dir / f"{stem}_circumferential_07R.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["theta_deg_from_top", "w_local"])
        w.writerows(res["circumferential_07R"])
    made.append(str(p))
    g = res["grid"]
    p = out_dir / f"{stem}_field.csv"
    has_3d = "u_t_over_V" in g and "u_r_over_V" in g
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        cols = ["y_m", "z_m", "r_m", "theta_rad", "u_over_V", "w_local"]
        if has_3d:
            cols += ["u_t_over_V", "u_r_over_V"]
        w.writerow(cols)
        Y, Z, R, TH, U = (np.asarray(g[k]) for k in ("y", "z", "r", "theta", "u_over_V"))
        if has_3d:
            UT, UR = np.asarray(g["u_t_over_V"]), np.asarray(g["u_r_over_V"])
            for row in zip(Y.ravel(), Z.ravel(), R.ravel(), TH.ravel(), U.ravel(), 1.0 - U.ravel(), UT.ravel(), UR.ravel()):
                w.writerow([f"{x:.7g}" for x in row])
        else:
            for row in zip(Y.ravel(), Z.ravel(), R.ravel(), TH.ravel(), U.ravel(), 1.0 - U.ravel()):
                w.writerow([f"{x:.7g}" for x in row])
    made.append(str(p))
    return made


def wake_figure(res: Dict[str, object], out_path: str | Path, title: str = "Nominal wake at the propeller plane") -> Optional[str]:
    """Polar contour of u/V over the disk (jet) plus the radial wake distribution.  Masked cells (inside
    the hull or without samples: grey; in air: light blue) are drawn over the contour, and the statement
    of what was masked goes under the figure."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except Exception:
        return None
    from . import units

    g = res["grid"]
    R, TH, U = (np.asarray(g[k], dtype=float) for k in ("r", "theta", "u_over_V"))
    disk = res["disk"]
    wn = res.get("w_nominal")
    wn_txt = f"{wn:.3f}" if wn is not None else "—"
    fig = plt.figure(figsize=(10.5, 4.9))
    ax = fig.add_subplot(1, 2, 1, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    # close the ring in theta for a seamless contour
    TH2 = np.concatenate([TH, TH[:, :1] + 2 * math.pi], axis=1)
    R2 = np.concatenate([R, R[:, :1]], axis=1)
    U2 = np.concatenate([U, U[:, :1]], axis=1)
    c = None
    if np.isfinite(U2).any():
        lo, hi = float(np.nanmin(U2)), float(np.nanmax(U2))
        if hi - lo < 1e-3:
            lo, hi = lo - 0.05, hi + 0.05
        lev = np.linspace(max(-0.2, lo), min(1.3, hi), 23)
        c = ax.contourf(TH2, R2, np.ma.masked_invalid(U2), levels=lev, cmap="jet", extend="both")
    mk = np.asarray(g.get("mask", np.zeros_like(U)), dtype=float)
    if mk.shape == U.shape and (mk > 0).any():
        n_r, n_t = U.shape
        r_edges = np.linspace(disk["hub_diameter"] * 0.5, disk["diameter"] * 0.5, n_r + 1)
        t_edges = np.linspace(0.0, 2.0 * math.pi, n_t + 1)
        ax.pcolormesh(t_edges, r_edges, np.ma.masked_where(mk == 0, mk), cmap=ListedColormap(["#9CA3AF", "#BFDBFE"]),
                      vmin=0.5, vmax=2.5, shading="flat")
    ax.set_rlim(0.0, disk["diameter"] * 0.5 * 1.02)
    ax.set_yticks([disk["hub_diameter"] * 0.5, disk["diameter"] * 0.5])
    ax.set_yticklabels(["hub", "R"], fontsize=8)
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["top", "stbd", "bottom", "port"], fontsize=8)
    if c is not None:
        cb = fig.colorbar(c, ax=ax, pad=0.1, shrink=0.85)
        cb.set_label("u / V")
    ax.set_title(f"u/V on the disk  ·  w_n = {wn_txt}", fontsize=10, color="#1B365D")
    ax2 = fig.add_subplot(1, 2, 2)
    rad = np.asarray(res["radial"], dtype=float)
    ax2.plot(rad[:, 0], rad[:, 1], "-o", ms=3, color="#1B365D", label="circumferential mean w(r)")
    if wn is not None:
        ax2.axhline(wn, color="#B45309", lw=1.2, ls="--", label=f"nominal w_n = {wn_txt}")
    ax2.set_xlabel("r / R")
    ax2.set_ylabel("wake fraction 1 - u/V")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, frameon=False)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ref = disk["diameter"] * 20.0                          # the unit (mm or m) follows the size of the disk
    fig.suptitle(f"{title}  (x = {units.length(disk['x'], 4, ref)}, z = {units.length(disk['z'], 3, ref)}, "
                 f"D = {units.length(disk['diameter'], 3, ref)}, V = {res['speed']:.3g} m/s)", fontsize=10, color="#1B365D")
    note = res.get("statement")
    if note:
        fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=8, color="#374151", wrap=True)
    fig.tight_layout(rect=(0, 0.06 if note else 0, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def disk_polydata(disk: PropellerDisk, offset=(0.0, 0.0, 0.0), values: Optional[np.ndarray] = None):
    """PyVista quad surface of the disk (for the 3-D viewport); ``values`` (n_radial, n_circ)
    from :func:`nominal_wake` become the cell scalar ``u/V``."""
    import pyvista as pv

    r_edges = np.linspace(disk.hub_radius, disk.radius, disk.n_radial + 1)
    t_edges = np.linspace(0.0, 2.0 * math.pi, disk.n_circ, endpoint=False)
    nt = disk.n_circ
    pts = []
    for r in r_edges:
        for t in t_edges:
            pts.append([disk.x + offset[0], disk.y + r * math.sin(t) + offset[1], disk.z + r * math.cos(t) + offset[2]])
    faces = []
    for i in range(disk.n_radial):
        for j in range(nt):
            j2 = (j + 1) % nt
            faces += [4, i * nt + j, i * nt + j2, (i + 1) * nt + j2, (i + 1) * nt + j]
    surf = pv.PolyData(np.asarray(pts, dtype=float), np.asarray(faces), deep=True)
    if values is not None:
        vals = np.asarray(values, dtype=float)
        if vals.size == surf.n_cells:
            surf.cell_data["u/V"] = vals.ravel()
    return surf
