"""
sternroom.py — how much room the propeller has at the stern, measured on the hull itself, and where a disk fits.

    requirements(prop_cfg, Z)                       -> the clearances asked for, each over the diameter, with its source
    measure(hull, x, y, z, D, hub_ratio, z_wl)      -> the tip and 0.7 R clearances to the hull, where on the tip circle,
                                                       the gap above the tip, the tip and shaft immersion, the baseline
                                                       clearance; each also over D
    fit(hull, feats, D0, hub_ratio, req, z_wl)      -> the largest disk, from D0 down, that meets the clearances, at the
                                                       most forward station behind the hull where it does (any stern)

The hull is the closed, tessellated hull in the frame of the disk (the CFD frame: the still waterline at z_wl).  The
tip clearance is the shortest distance from the blade-tip circle to the hull surface; the 0.7 R clearance the same from
the circle at 0.7 R (where the class guidance measures the clearance to the propeller post); the gap above the tip is
the vertical distance from the top of the tip circle up to the hull (none when the hull is not above it).

The requirements (each a ratio of the propeller's own diameter, so the same for every hull):
- the tip clearance: 0.25 D, the minimum vertical tip clearance the ABS Guidance Notes on Ship Vibration (2023, 3/5.1)
  call "accepted as the standard" (DNV's single-screw figure, as Schneekluth and Bertram reproduce it, is
  (0.24 - 0.01 Z) D: 0.20 D for four blades);
- the clearance at 0.7 R: (0.35 - 0.02 Z) D, DNV's horizontal clearance to the propeller post (0.27 D for four blades);
- the baseline clearance: 0.035 D, DNV's clearance to the heel (the propeller does not reach below the base line);
- the tip immersion: 0.2 D under the still waterline, and at least half the dynamic head V^2/2g of the run's top speed
  (the stern wave's trough can draw the water down by about that much: the working-propeller check), so the disk stays
  in the water (design practice keeps about 0.5 D in the ballast condition, Schneekluth and Bertram 2.6; the check
  reports it);
- how far behind the hull: at most 0.5 D behind the hull's aftmost point (a propeller on a shaft from the hull).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

SOURCES = {
    "tip_clearance_over_D": "ABS Guidance Notes on Ship Vibration (2023) 3/5.1: a vertical tip clearance of 25 % of D, "
                            "accepted as the standard (DNV single screw: (0.24 - 0.01 Z) D)",
    "clearance_07R_over_D": "DNV single screw (Schneekluth and Bertram 1998, fig. 2.34): (0.35 - 0.02 Z) D to the propeller post, at 0.7 R",
    "baseline_clearance_over_D": "DNV single screw: 0.035 D to the heel; the propeller does not reach below the base line (MAN)",
    "tip_immersion_over_D": "0.2 D under the still waterline for the run (about 0.5 D in design practice, Schneekluth and Bertram 2.6)",
    "max_overhang_over_D": "the disk at most half a diameter behind the hull's aftmost point (a propeller on a shaft from the hull)",
    "transom_gap_over_D": "a transom stern: the disk plane at least a quarter of a diameter from the transom plane, out of its corner flow",
    "tip_clearance_over_D_twin": "ABS Guidance Notes on Ship Vibration (2023) 3/5.1, single and twin-screw strut sterns: a vertical tip "
                                 "clearance not less than 25 % of D (DNV twin screw: (0.30 - 0.01 Z) D)",
    "tip_to_tip_over_D": "a project choice, the tip clearance's figure: no class or industry rule for the distance between the two "
                         "propellers' tips was found",
    "twin_lateral": "a project choice: twin disks under the hull (the hull's section above each across its width); of the "
                    "lateral positions, the one whose disk is nearest the stern end, and of those within 0.5 D of it the one "
                    "farthest out; a fine stern with no room under it: the pair behind the aft end, near the centre plane",
    "beam_margin_over_D": "a project choice: the tips within the waterline beam (no class rule was found; on twin-screw ships the "
                          "tips may reach below the base line (Wartsila), which hullres does not allow)",
}


def sources(n_propellers: int = 1) -> Dict[str, str]:
    """Where each requirement comes from, for one or two propellers."""
    keys = ("tip_clearance_over_D", "clearance_07R_over_D", "baseline_clearance_over_D", "tip_immersion_over_D", "max_overhang_over_D",
            "transom_gap_over_D")
    out = {k: SOURCES[k] for k in keys}
    if int(n_propellers) >= 2:
        out["tip_clearance_over_D"] = SOURCES["tip_clearance_over_D_twin"]
        out["clearance_07R_over_D"] = "twin screws: no propeller post, so the 0.7 R circle keeps the tip clearance's figure"
        out["tip_to_tip_over_D"] = SOURCES["tip_to_tip_over_D"]
        out["lateral_position"] = SOURCES["twin_lateral"]
        out["beam_margin_over_D"] = SOURCES["beam_margin_over_D"]
    return out


def requirements(prop_cfg: Optional[dict] = None, Z: Optional[int] = None, n_propellers: Optional[int] = None) -> Dict[str, float]:
    """The clearances asked for, over D: the configuration's (propeller.<key>) where given, else the class figures.  Twin
    screws: no propeller post, so the 0.7 R circle keeps the tip figure; the tips of the two propellers at least the tip
    clearance apart; the tips within the beam."""
    pc = dict(prop_cfg or {})
    if Z is None:
        Z = int(((pc.get("open_water") or {}).get("Z")) or 4)
    if n_propellers is None:
        from .arrangement import kind

        n_propellers = 2 if kind(pc) == "twin" else 1
    out = {"tip_clearance_over_D": 0.25, "clearance_07R_over_D": 0.35 - 0.02 * Z, "baseline_clearance_over_D": 0.035,
           "tip_immersion_over_D": 0.2, "max_overhang_over_D": 0.5, "transom_gap_over_D": 0.25}
    if int(n_propellers) >= 2:
        out["clearance_07R_over_D"] = out["tip_clearance_over_D"]
        out["tip_to_tip_over_D"] = 0.25
        out["beam_margin_over_D"] = 0.0
    for k in list(out):
        if pc.get(k) is not None:
            out[k] = float(pc[k])
    out["Z"] = int(Z)
    out["n_propellers"] = int(n_propellers)
    return out


def tip_circle(x: float, y: float, z: float, R: float, n: int = 180):
    """Points of a circle of radius R in the disk plane, the angle from the top (12 o'clock) clockwise looking forward."""
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([np.full(n, float(x)), float(y) + R * np.sin(th), float(z) + R * np.cos(th)]), th


class Room:
    """The hull's surface near the stern, for fast distances (a tree of its points, then the exact distance to the
    triangles near each point) and the disk-plane sections (inside or outside the hull)."""

    def __init__(self, hull, x_from: Optional[float] = None, z_to: Optional[float] = None):
        from scipy.spatial import cKDTree

        self.hull = hull
        tri = np.asarray(hull.triangles)
        keep = np.ones(len(tri), dtype=bool)
        if x_from is not None:
            keep &= tri[:, :, 0].max(axis=1) >= x_from
        if z_to is not None:
            keep &= tri[:, :, 2].min(axis=1) <= z_to
        self.tri = tri[keep]
        self.lo, self.hi = self.tri.min(axis=1), self.tri.max(axis=1)
        pts = np.vstack([self.tri.reshape(-1, 3), self.tri.mean(axis=1)]) if len(self.tri) else np.zeros((1, 3)) + 1e9
        self.tree = cKDTree(np.unique(pts, axis=0))             # each vertex once (shared vertices slow the tree down)
        self._sections: Dict[float, list] = {}

    def upper(self, pts: np.ndarray) -> np.ndarray:
        """At least the distance to the surface (the nearest of its points): a fast upper bound."""
        return self.tree.query(pts)[0]

    def distance(self, pts: np.ndarray) -> np.ndarray:
        """The exact distance from each point to the hull surface near the stern."""
        import trimesh

        ub = self.upper(pts)
        out = ub.copy()
        # the triangles that can be nearer than the bound to any of the points: one pass over the stern's triangles
        r = float(ub.max())
        near = np.all(self.hi >= pts.min(axis=0) - r, axis=1) & np.all(self.lo <= pts.max(axis=0) + r, axis=1)
        tri, lo, hi = self.tri[near], self.lo[near], self.hi[near]
        for i, p in enumerate(pts):
            dd = np.maximum(0.0, np.maximum(lo - p, p - hi))
            cand = np.einsum("ij,ij->i", dd, dd) <= ub[i] ** 2 + 1e-18
            if cand.any():
                cp = trimesh.triangles.closest_point(tri[cand], np.repeat(p[None, :], int(cand.sum()), axis=0))
                out[i] = min(float(ub[i]), float(np.linalg.norm(cp - p, axis=1).min()))
        return out

    def sections(self, x: float):
        k = round(float(x), 9)
        if k not in self._sections:
            from .features import _section_polys

            self._sections[k] = _section_polys(self.hull, float(x))
        return self._sections[k]

    def covered(self, x: float, y: float, z: float, R: float, z_to: float, n: int = 5) -> bool:
        """The hull straight above the disk across its width: a vertical segment from the disk's centre height up to
        z_to meets the hull's section at the disk plane at every one of n lateral points from y - R to y + R."""
        from shapely.geometry import LineString

        polys = self.sections(x)
        if not polys:
            return False
        for yy in np.linspace(float(y) - float(R), float(y) + float(R), int(n)):
            seg = LineString([(float(yy), float(z)), (float(yy), float(z_to))])
            if not any(p.intersects(seg) for p in polys):
                return False
        return True

    def disk_inside(self, x: float, y: float, z: float, R: float, hub_ratio: float = 0.0) -> bool:
        """Any part of the blade annulus (plane x, inner radius hub_ratio * R, outer radius R) inside the hull."""
        from shapely.geometry import Point

        d = Point(float(y), float(z)).buffer(float(R), 64)
        if float(hub_ratio) > 0.0:
            d = d.difference(Point(float(y), float(z)).buffer(float(hub_ratio) * float(R), 64))
        return any(p.intersects(d) for p in self.sections(x))


def _clearances(room: Room, x: float, y: float, z: float, D: float, exact: bool = True, n: int = 72):
    R = 0.5 * D
    tip, th = tip_circle(x, y, z, R, n)
    r07, _ = tip_circle(x, y, z, 0.7 * R, n)
    f = room.distance if exact else room.upper
    return f(tip), f(r07), th


def measure(hull, x: float, y: float, z: float, D: float, hub_ratio: float = 0.18, z_wl: float = 0.0, n: int = 180,
            z_keel: Optional[float] = None, room: Optional[Room] = None) -> Dict[str, Any]:
    R = 0.5 * float(D)
    out: Dict[str, Any] = {"D": float(D), "shaft_immersion_m": float(z_wl) - float(z), "tip_immersion_m": float(z_wl) - (float(z) + R)}
    out["shaft_immersion_over_D"] = out["shaft_immersion_m"] / D
    out["tip_immersion_over_D"] = out["tip_immersion_m"] / D
    if z_keel is not None:
        out["baseline_clearance_m"] = float(z) - R - float(z_keel)
        out["baseline_clearance_over_D"] = out["baseline_clearance_m"] / D
    if hull is None:
        return out
    room = room or Room(hull, x_from=float(x) - 3.0 * D, z_to=float(z) + 3.0 * D)
    tip, th = tip_circle(x, y, z, R, n)
    r07, _ = tip_circle(x, y, z, 0.7 * R, n)
    d_tip, d_07 = room.distance(tip), room.distance(r07)
    inside = room.disk_inside(x, y, z, R, hub_ratio)
    k = int(np.argmin(d_tip))
    sign = -1.0 if inside else 1.0                          # a disk that cuts the hull: a negative clearance
    out.update(tip_clearance_m=sign * float(d_tip[k]), tip_clearance_over_D=sign * float(d_tip[k]) / D,
               tip_clearance_at_deg=float(math.degrees(th[k])), clearance_07R_m=sign * float(d_07.min()),
               clearance_07R_over_D=sign * float(d_07.min()) / D, tip_inside_hull=bool(inside), disk_inside_hull=bool(inside))
    # the gap above the tip: up from the top of the tip circle to the hull
    top = np.array([[float(x), float(y), float(z) + R]])
    try:
        loc, _ri, _ti = hull.ray.intersects_location(top, np.array([[0.0, 0.0, 1.0]]))
        gaps = [float(p[2] - top[0, 2]) for p in loc if p[2] > top[0, 2] - 1e-12]
        if gaps:
            out["gap_above_tip_m"] = min(gaps)
            out["gap_above_tip_over_D"] = min(gaps) / D
    except Exception:
        pass
    return out


def fit(hull, feats: Dict[str, Any], D0: float, hub_ratio: float = 0.18, req: Optional[Dict[str, float]] = None,
        z_wl: float = 0.0, shrink: float = 0.95, D_min_over_T: float = 0.3, room: Optional[Room] = None,
        n_propellers: int = 1, y_fixed: Optional[float] = None, stern_wave: bool = True, window_over_L: float = 0.35,
        n_lateral: int = 13, _tier: str = "under", _fallback: bool = True) -> Optional[Dict[str, Any]]:
    """The largest disk, from D0 down (by 5 % steps), that meets the requirements: its shaft as low as the baseline
    clearance allows (the most room above the tip and the deepest tip), at the most forward station (in the aft
    window_over_L of the waterline) where the whole disk is in the water with the tip and 0.7 R clearances.

    A single screw: on the centre plane.  Twin screws: the starboard disk, its lateral position searched too, on
    n_lateral positions from the tips the spacing apart to the tips within the waterline beam (``y_fixed`` gives it
    instead); the port disk is its mirror image, so its clearances are the same on a symmetric hull.  The disk must lie
    UNDER the hull: the hull's section straight above it across its width (``Room.covered``), not beside it.  Of the
    lateral positions, the one whose disk is nearest the stern end, and of those within half a diameter of that the one
    farthest out (both project choices).  When no covered disk fits at any diameter (a fine stern): the pair behind the
    hull's aft end, within the overhang allowed, as near the centre plane as the spacing allows, and the result says so
    (``under_hull`` False).  None when no diameter down to 0.3 T fits."""
    req = dict(req or requirements(n_propellers=n_propellers))
    sk = (feats or {}).get("skegs") or {}
    if int(n_propellers) >= 2 and y_fixed is None and sk.get("present") and sk.get("y"):
        # a twin-skeg hull: each propeller on its skeg's line, behind the skeg's end (the shaft comes out of the skeg)
        r = fit(hull, feats, D0, hub_ratio, req, z_wl, shrink, D_min_over_T, room, n_propellers, float(sk["y"]),
                stern_wave=stern_wave, window_over_L=window_over_L, n_lateral=n_lateral, _tier=_tier, _fallback=_fallback)
        if r is not None:
            r["behind_skegs"] = True
            r["skeg_y"] = float(sk["y"])
            return r
    twin = int(n_propellers) >= 2
    z_keel, LWL = float(feats["z_keel"]), float(feats["LWL"])
    x_stern = float(feats.get("x_stern", feats.get("x_aft")))
    x_aft = float(feats.get("x_aft", x_stern))
    T = float(z_wl) - z_keel
    tr = feats.get("transom") or {}
    x_tr = float(tr["x"]) if tr.get("present") and tr.get("x") is not None else None
    gap_tr = float(req.get("transom_gap_over_D", 0.25))
    e, i_tip = req["baseline_clearance_over_D"], req["tip_immersion_over_D"]
    c_tip, c_07, over = req["tip_clearance_over_D"], req["clearance_07R_over_D"], req["max_overhang_over_D"]
    head = float(feats.get("wave_head_max") or feats.get("wave_head_min") or 0.0)
    imm_min = 0.5 * head if stern_wave else 0.0              # the stern wave's trough: about half the dynamic head
    D_depth = max(0.0, min(T / (1.0 + e + i_tip), (T - imm_min) / (1.0 + e)))     # the largest diameter the depth allows
    D = max(0.0, min(float(D0), D_depth))
    limited = D < float(D0) - 1e-12
    x_from = x_stern - float(window_over_L) * LWL
    room = room or Room(hull, x_from=x_from - D, z_to=float(z_wl) + 2.0 * D)
    behind = twin and _tier == "behind"

    def ok(x: float, y: float, zc: float, D: float, exact: bool) -> bool:
        if x_tr is not None and abs(x - x_tr) < gap_tr * D:
            return False
        if not twin and sk.get("demihull") and abs(y) < 1e-6:
            # Never place a centerline rotor in an empty dry catamaran/SWATH tunnel
            if not room.covered(x, 0.0, zc, 0.5 * D, float(z_wl) + D):
                return False
        if twin and not behind and not room.covered(x, y, zc, 0.5 * D, float(z_wl) + D):   # the hull above, up to a D over the water
            return False
        d_tip, d_07, _ = _clearances(room, x, y, zc, D, exact=exact, n=96 if exact else 48)
        k = 1.01 if exact else 1.0                         # the final measurement samples the circles finer
        if d_tip.min() < k * c_tip * D or d_07.min() < k * c_07 * D:
            return False
        return not room.disk_inside(x, y, zc, 0.5 * D, hub_ratio) if exact else True

    half_beam = 0.5 * float(feats.get("B") or feats.get("BWL") or 0.0)

    def laterals(D: float) -> List[float]:
        if not twin:
            return [0.0]
        if y_fixed is not None:
            return [abs(float(y_fixed))]
        lo = 0.5 * D * (1.0 + float(req.get("tip_to_tip_over_D", 0.25)))        # the tips the spacing apart
        hi = half_beam - 0.5 * D - float(req.get("beam_margin_over_D", 0.0)) * D  # the tips within the beam
        if hi < lo - 1e-12:
            return []
        m = max(int(n_lateral), 2) - 1
        return [lo + (hi - lo) * k / m for k in range(m + 1)] if hi > lo + 1e-9 else [lo]

    def first_x(y: float, zc: float, D: float):
        """The most forward station at the lateral position y where the disk fits, refined to 0.01 D; None.  Behind the
        hull (a twin pair at a fine stern): from the aft end on.  Twin screws: the disk must also fit a quarter diameter
        further aft (the station step), so a sliver of room that only a station happens to hit is not taken and what is
        found does not depend on the stations tried."""
        nonlocal tries
        band = 0.25 * D
        step, x, x_last = band, (x_aft if behind else x_from), x_aft + over * D
        if twin:                                                 # stations on one grid for every diameter: sections reused
            step = base_step * max(1, int(math.floor(band / base_step + 1e-9)))
        x0, k = x, 0
        prev = None
        while x <= x_last + 1e-12:
            tries += 1
            if ok(x, y, zc, D, exact=False) and ok(x, y, zc, D, exact=True):
                a, b = (prev if prev is not None else x), x
                while b - a > max(0.01 * abs(D), 1e-6):
                    m = 0.5 * (a + b)
                    if ok(m, y, zc, D, exact=True):
                        b = m
                    else:
                        a = m
                if not twin:
                    return b
                xe = min(b + band, x_last)
                if xe <= b + 1e-12 or ok(xe, y, zc, D, exact=True):
                    return b
            prev = x
            if twin:
                k += 1
                x = x0 + k * step
            else:
                x += step
        return None

    tries = 0
    base_step = 0.25 * D_min_over_T * T                          # a quarter of the smallest diameter tried
    if twin and not behind and D >= D_min_over_T * T - 1e-12 and D > 0.0:
        # under the hull a smaller disk has only more room (it sits lower, needs less clearance and less width covered):
        # when the smallest diameter tried finds no room under the hull, no larger one will, so the search stops here
        D_small = D
        while D_small * shrink >= D_min_over_T * T - 1e-12:
            D_small *= shrink
        zs = z_keel + (e + 0.5) * D_small
        if not any(first_x(y, zs, D_small) is not None for y in laterals(D_small)):
            D = 0.0
    while D >= D_min_over_T * T - 1e-12 and D > 0.0:
        zc = z_keel + (e + 0.5) * D
        best = None
        if not twin:
            x = first_x(0.0, zc, D)
            best = (x, 0.0) if x is not None else None
        else:
            lat = laterals(D)
            fits = [(x, y) for y in lat for x in [first_x(y, zc, D)] if x is not None]
            if fits and not behind and y_fixed is None and len(lat) > 1:
                # the lateral grid refined around the candidates (quarter steps either side): a position between two grid
                # points can let the disk sit further aft, and what is found must not hang on the grid
                stp = lat[1] - lat[0]
                x0 = max(x for x, _ in fits)
                done = {round(v, 12) for v in lat}
                extra = []
                for ys in sorted({y for x, y in fits if x >= x0 - 0.5 * D}):
                    for fr in (-0.75, -0.5, -0.25, 0.25, 0.5, 0.75):
                        yy = ys + fr * stp
                        if lat[0] - 1e-12 <= yy <= lat[-1] + 1e-12 and round(yy, 12) not in done:
                            done.add(round(yy, 12))
                            extra.append(yy)
                fits += [(x, y) for y in extra for x in [first_x(y, zc, D)] if x is not None]
            if fits:
                if behind:                                       # the nearest the hull, then the nearest the centre plane
                    x0 = min(x for x, _ in fits)
                    best = min(((x, y) for x, y in fits if x <= x0 + 0.5 * D), key=lambda q: q[1])
                else:                                            # the nearest the stern end, then the farthest out
                    x0 = max(x for x, _ in fits)
                    best = max(((x, y) for x, y in fits if x >= x0 - 0.5 * D), key=lambda q: q[1])
        if best is not None:
            x, y = best
            out = measure(hull, x, y, zc, D, hub_ratio, z_wl, z_keel=z_keel, room=room)
            out.update(x=float(x), y=float(y), z=float(zc), diameter=float(D), hub_diameter=float(hub_ratio) * D,
                       requirements=req, depth_limited=bool(limited), D_start=float(D0), D_depth_limit=float(D_depth),
                       behind_aft_end_over_D=(float(x) - x_aft) / D, stations_tried=tries, tip_immersion_min_m=imm_min,
                       shaft_above_base_m=float(zc) - z_keel, x_from_AP_m=float(x) - x_stern, n_propellers=int(n_propellers))
            if twin:
                out.update(tip_to_tip_over_D=(2.0 * float(y) - D) / D, y_over_B=float(y) / (2.0 * half_beam) if half_beam else None,
                           tip_out_of_beam_m=float(y) + 0.5 * D - half_beam, under_hull=not behind,
                           lateral_grid=[float(v) for v in laterals(D)], window_over_L=float(window_over_L))
            return out
        D *= shrink
        limited = True
    kw = dict(window_over_L=window_over_L, n_lateral=n_lateral)
    # the stern-wave rule only enters through the largest diameter the depth allows: when it did not lower that, the
    # search without it is the same search
    sw_limits = (T - imm_min) / (1.0 + e) < min(float(D0), T / (1.0 + e + i_tip)) - 1e-12
    if stern_wave and imm_min > 0.0 and sw_limits:
        # half the dynamic head can be deeper than the hull's draught at speed (a fast hull at Fn 0.4): the propeller
        # cannot be kept below it, so the tip immersion asked falls back to 0.2 D and the result says so
        r = fit(hull, feats, D0, hub_ratio, req, z_wl, shrink, D_min_over_T, room, n_propellers, y_fixed, stern_wave=False, _tier=_tier,
                _fallback=False, **kw)
        if r is not None:
            r["stern_wave_relaxed"] = f"the tip cannot be kept {imm_min:.3g} m under the still water (half V^2/2g) at this draught"
            return r
    if twin and _tier == "under" and _fallback:
        # no covered disk at any diameter (the stern-wave rule kept, then relaxed): the stern is too fine to hold twin propellers under it
        r = fit(hull, feats, D0, hub_ratio, req, z_wl, shrink, D_min_over_T, room, n_propellers, y_fixed, stern_wave=stern_wave,
                _tier="behind", **kw)
        if r is not None:
            r["no_room_under_hull"] = ("no disk down to 0.3 T fits under this stern with the hull above it: the pair is behind the "
                                       "hull's aft end (a fine stern suits a single screw)")
        return r
    return None


def rule_text(r: Dict[str, Any], feats: Dict[str, Any]) -> str:
    """The placement in a sentence: where along the hull, the shaft height, the clearances it meets."""
    D = float(r["diameter"])
    x_aft = float(feats.get("x_aft", feats.get("x_stern", r["x"])))
    tr = feats.get("transom") or {}
    where = (f"{(x_aft - r['x']) / D:.2f} D ahead of the hull's aft end" if r["x"] < x_aft - 1e-9 else
             f"{(r['x'] - x_aft) / D:.2f} D behind the hull's aft end")
    if tr.get("present") and r["x"] < float(tr.get("x", x_aft)) - 1e-9:
        where = f"{(float(tr.get('x', x_aft)) - r['x']):.3g} m ahead of the transom ({where})"
    q = r.get("requirements") or {}
    s = (f"the largest disk that fits the stern: D {D:.4g} m, {where}, the tip {r.get('baseline_clearance_over_D', 0):.3f} D above "
         f"the base line; tip clearance {r.get('tip_clearance_over_D', float('nan')):.2f} D (asked {q.get('tip_clearance_over_D', 0.25):.2f} D), "
         f"0.7 R clearance {r.get('clearance_07R_over_D', float('nan')):.2f} D (asked {q.get('clearance_07R_over_D', 0.27):.2f} D), "
         f"tip immersion {r.get('tip_immersion_over_D', float('nan')):.2f} D")
    if r.get("stern_wave_relaxed"):
        s += f"; {r['stern_wave_relaxed']}, so only 0.2 D is kept: watch the water fraction at the disk"
    if int(r.get("n_propellers") or 1) >= 2:
        s += (f"; twin screws: the starboard shaft {r['y']:.4g} m out from the centre line"
              + (f" ({r['y_over_B']:.3f} B)" if r.get("y_over_B") else "") + f", the tips {r.get('tip_to_tip_over_D', float('nan')):.2f} D "
              "apart, the port shaft its mirror image, "
              + ("on the line of its skeg (twin skegs found on the hull), behind the skeg's end, the shaft coming out of the skeg"
                 if r.get("behind_skegs") else
                 "under the hull (the hull above each disk across its width), the lateral position whose disk is nearest the stern end"
                 if r.get("under_hull", True) else str(r.get("no_room_under_hull") or "behind the hull")))
    if r.get("shaft_above_base_m") is not None and r.get("x_from_AP_m") is not None:
        s += (f"; the shaft centre {r['shaft_above_base_m']:.4g} m above the base line, {abs(r['x_from_AP_m']):.4g} m "
              + ("aft of" if r["x_from_AP_m"] >= 0 else "forward of") + " the aft end of the waterline")
    if r.get("depth_limited") or r.get("D_start", D) > D + 1e-12:
        s += f"; the diameter asked, {r.get('D_start', D):.4g} m, did not fit"
    return s


def from_run(work, params: dict) -> Optional[Dict[str, Any]]:
    """The room of a run folder's propeller (its hydro stage's hull and disk), or None without a disk."""
    from pathlib import Path

    p = (params or {}).get("propeller") or {}
    if not p.get("diameter"):
        return None
    hull = None
    stl = Path(work) / "hydro" / "hull_cfd_frame_full.stl"
    if stl.is_file():
        try:
            import trimesh

            hull = trimesh.load(str(stl), force="mesh")
        except Exception:
            hull = None
    D = float(p["diameter"])
    zk = ((params or {}).get("features") or {}).get("z_keel")
    return measure(hull, float(p["x"]), float(p.get("y") or 0.0), float(p["z"]), D, float(p.get("hub_diameter") or 0.18 * D) / D,
                   z_keel=float(zk) if zk is not None else None)
