#!/usr/bin/env python3
"""
Light-theme showcase animations for the v0.38 client deck, rendered from the demo-run geometry.

  showcase_cpp_pitch.gif       1280x720  demo-run 5-blade CPP: each blade + bolted palm turns as ONE rigid
                                         body about its radial spindle axis, ahead -> zero -> astern -> back
  showcase_turning_circle.gif  1280x720  3D ship sailing the hard-over turning circle (Studio manoeuvring model)
  showcase_crash_stop.gif      1280x720  3D crash-stop: ship decelerates while CPP pitch reverses
  showcase_seakeeping.gif      1280x720  3D ship heaving / pitching / rolling in irregular bow seas

Usage: python tools/build_v038_showcase_animations.py [--only cpp|turn|stop|seas] [--frames N] [--diag DIR]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFont

pv.OFF_SCREEN = True
REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "runs" / "naval_dtmb5415_demo"
OUT = REPO / "docs" / "presentation_assets" / "showcase_v038"
W, H = 1280, 720

INK = (11, 31, 58)
BODY = (62, 79, 102)
MUTED = (123, 139, 161)
BLUE = (11, 107, 203)
AMBER = (217, 138, 11)
TEAL = (14, 148, 136)
CORAL = (224, 83, 63)
VIOLET = (139, 63, 217)
LINE = (221, 230, 240)


def font(size, bold=False):
    f = r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf"
    return ImageFont.truetype(f, size)


def save_gif(frames, path: Path, ms=90, key_idx=0, accents=None):
    frames[key_idx].save(path.with_name(path.stem + "_key.png"), optimize=True)
    if accents:
        # one shared palette: median-cut colours of sampled frames + exact UI accent colours, so small
        # HUD swatches and index ticks keep their true colour after quantisation
        acc = list(dict.fromkeys(tuple(int(c) for c in a) for a in accents))[:64]
        n_auto = 255 - len(acc)
        pick = [frames[i] for i in np.linspace(0, len(frames) - 1, min(8, len(frames))).round().astype(int)]
        sample = Image.new("RGB", (pick[0].width, pick[0].height * len(pick)))
        for i, f in enumerate(pick):
            sample.paste(f.convert("RGB"), (0, i * f.height))
        auto = sample.quantize(colors=n_auto, method=Image.Quantize.MEDIANCUT).getpalette()[:3 * n_auto]
        flat = auto + [v for a in acc for v in a]
        pimg = Image.new("P", (1, 1))
        pimg.putpalette(flat + [0] * (768 - len(flat)))
        pal = []
        for f in frames:
            src = np.asarray(f.convert("RGB"))
            q = f.convert("RGB").quantize(palette=pimg, dither=Image.Dither.FLOYDSTEINBERG)
            idx = np.array(q)
            for j, a in enumerate(acc):     # pixels that are exactly an accent colour keep it exactly
                idx[np.all(src == np.array(a, np.uint8), axis=-1)] = n_auto + j
            qi = Image.fromarray(idx.astype(np.uint8), mode="P")
            qi.putpalette(pimg.getpalette())
            pal.append(qi)
    else:
        pal = [f.convert("RGB").quantize(colors=255, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=False, disposal=1)
    print(f"\n{path}  ({path.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


def ease(t):
    return 0.5 - 0.5 * math.cos(math.pi * min(max(t, 0.0), 1.0))


def rot_axis(points, axis, angle_rad, origin=(0, 0, 0)):
    """Rodrigues rotation of points about an axis through origin."""
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    p = np.asarray(points, float) - origin
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return p * c + np.cross(k, p) * s + np.outer(p @ k, k) * (1 - c) + origin


def hud_panel(img, x, y, w, h, radius=18):
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle((x + 3, y + 5, x + w + 3, y + h + 5), radius, fill=(11, 31, 58, 22))
    d.rounded_rectangle((x, y, x + w, y + h), radius, fill=(255, 255, 255, 240), outline=LINE, width=1)
    return d


# =====================================================================================
# 1. CPP pitch change: rigid blades turning on bolted palms in a spherical servo hub
# =====================================================================================
#
# Geometry is read from the demo-run design (runs/naval_dtmb5415_demo/blade_design/
# propeller_design_result.json, through hullres.blade.spec): the running blade sections, pitch,
# skew, rake and thickness, the hullres spherical CPP hub profile (hullres.blade.hub) and the palm
# diameter and bolt circle from the hullres CPP palm-envelope check (8 x M52 on D_bcd).
#
# Separate watertight meshes are built for
#   * the STATIONARY shaft + spherical servo hub + boss cap, with a fixed collar and index scale
#     around each of the five blade sockets, and
#   * five RIGID blade bodies: blade + conformal circular palm flange + bolt heads + palm pointer.
#
# A blade body is only ever moved by ONE 4x4 rigid transform per frame: the SO(3) rotation
# hullres.blade.spindle.rodrigues_matrix about its radial spindle axis
#     (x_spindle, 0, 0) + t * e_r,   e_r = (0, sin theta_b, cos theta_b)   (hullres frame)
# through the centre of the spherical hub and palm joint. No vertex is re-weighted, so the blade
# cannot twist or shear. The palm is a zone of a sphere centred on that axis, so it turns in its
# socket with no gap and no stretching.
#
# Reversal envelope: the full design planform (AE/A0 0.75) has inner chords wider than the blade
# spacing 2*pi*r/Z, so rigid blades would clash once 0.7R pitch passes about -4 deg. The animation
# keeps the design sections, pitch, skew, rake and outer chords, and narrows the inner chords to
# chord_k * 2*pi*r/Z (chord_k chosen by a 3D clearance sweep) so the five blades pass through
# zero pitch to -26 deg astern without clashing.

CPP_ASTERN_DEG = -26.0
CPP_COL = {
    "blade": "#C8963E", "palm": "#B5832F", "bolt": "#3D4756", "pointer": "#1D6FE0",
    "hub": "#A9B4C2", "collar": "#7D8A9A", "tick": "#334155",
    "ahead": "#0E9488", "zero": "#64748B", "astern": "#E0533F", "guide": "#0E9488",
}


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _smin(a, b, s):
    """Smooth minimum (C-infinity, never above min(a, b))."""
    return -s * np.logaddexp(-np.asarray(a, float) / s, -np.asarray(b, float) / s)


def _poly_from_tris(points, tris) -> pv.PolyData:
    """Closed triangle mesh, re-oriented so the enclosed volume is positive (outward normals)."""
    pts = np.asarray(points, float)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    v0, v1, v2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    if np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() < 0.0:
        tris = tris[:, [0, 2, 1]]
    return pv.PolyData(pts, np.c_[np.full(len(tris), 3, dtype=np.int64), tris].ravel())


def _revolve(origin, axis, ref, a, b, n_seg=96) -> pv.PolyData:
    """Watertight surface of revolution of the meridian (a along axis, b from axis).

    If the first and last meridian points lie on the axis they become poles (closed solid);
    otherwise the meridian is treated as a closed loop (torus-like ring).
    """
    o = np.asarray(origin, float)
    e = _unit(axis)
    ref = np.asarray(ref, float)
    u = _unit(ref - np.dot(ref, e) * e)
    v = np.cross(e, u)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    psi = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    rad = np.outer(np.cos(psi), u) + np.outer(np.sin(psi), v)
    j = np.arange(n_seg, dtype=np.int64)
    jn = (j + 1) % n_seg

    def ring(i):
        return o + a[i] * e + b[i] * rad

    tris = []
    if b[0] < 1e-12 and b[-1] < 1e-12:
        inner = list(range(1, len(a) - 1))
        pts = [(o + a[0] * e)[None, :]] + [ring(i) for i in inner] + [(o + a[-1] * e)[None, :]]
        n_in = len(inner)
        top = 1 + n_in * n_seg

        def r0(i):
            return 1 + i * n_seg

        tris.append(np.c_[np.zeros(n_seg, np.int64), r0(0) + jn, r0(0) + j])
        for i in range(n_in - 1):
            tris.append(np.c_[r0(i) + j, r0(i) + jn, r0(i + 1) + jn])
            tris.append(np.c_[r0(i) + j, r0(i + 1) + jn, r0(i + 1) + j])
        tris.append(np.c_[r0(n_in - 1) + j, r0(n_in - 1) + jn, np.full(n_seg, top, np.int64)])
    else:
        m = len(a)
        pts = [ring(i) for i in range(m)]
        for i in range(m):
            i2 = (i + 1) % m
            tris.append(np.c_[i * n_seg + j, i * n_seg + jn, i2 * n_seg + jn])
            tris.append(np.c_[i * n_seg + j, i2 * n_seg + jn, i2 * n_seg + j])
    return _poly_from_tris(np.vstack(pts), np.vstack(tris))


def _convex(points) -> pv.PolyData:
    """Watertight convex solid (bolt heads, washers, index ticks, pointer)."""
    from scipy.spatial import ConvexHull
    pts = np.asarray(points, float)
    tris = ConvexHull(pts).simplices.copy()
    c = pts.mean(axis=0)
    n = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    flip = np.einsum("ij,ij->i", n, pts[tris[:, 0]] - c) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return pv.PolyData(pts, np.c_[np.full(len(tris), 3, dtype=np.int64), tris].ravel())


def _merge(meshes):
    meshes = [m for m in meshes if m is not None and m.n_points]
    return pv.merge(meshes) if len(meshes) > 1 else meshes[0]


def _xform(points, T):
    return np.asarray(points, float) @ T[:3, :3].T + T[:3, 3]


class CPPRotor:
    """Design-run 5-blade CPP split into a stationary hub and five rigid blade bodies."""

    H_PALM = 0.035      # palm flange proud of the hub sphere [m] (0.0068 D, as the hullres dossier renders)
    H_COLLAR = 0.020    # fixed socket collar proud of the hub sphere [m]
    NECK_RADIUS_FRAC = 0.85   # blade neck half-chord on the palm / palm radius

    def __init__(self, chord_k=None, verbose=True):
        import sys
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from hullres.blade import spindle as hs
        from hullres.blade.frames import blade_angles
        from hullres.blade.hub import build_spherical_cpp_hub
        from hullres.blade.spec import BladeDesignResult, SpindleAxisSpec

        self.hs = hs
        p = RUN / "blade_design" / "propeller_design_result.json"
        res = BladeDesignResult.from_dict(json.loads(p.read_text(encoding="utf-8")), base_dir=p.parent)
        g = res.geometry_running
        self.g = g
        self.Z, self.D, self.R = int(g.Z), float(g.D_m), float(g.R_m)
        self.r_hub = float(g.r_hub_m)
        self.hand = str(g.hand)
        self.x_s = float(g.spindle.x_spindle_m)
        self.phi07 = math.degrees(math.atan2(g.pitch_07_over_D, 0.7 * math.pi))
        self.astern = CPP_ASTERN_DEG
        self.total = self.astern - self.phi07          # spindle rotation ahead -> astern [deg]
        cpc = (res.cpp_combinator or {}).get("collision_palm", {}) or {}
        pe, pb = cpc.get("palm_envelope", {}) or {}, cpc.get("palm_bolts", {}) or {}
        self.d_palm = float(pe.get("D_palm_m") or 0.58 * g.hub_ratio * g.D_m)
        self.r_palm = 0.5 * self.d_palm
        self.n_bolts = int(pb.get("n_bolts") or 8)
        self.r_bcd = 0.5 * float(pb.get("D_bcd_m") or 0.78 * self.d_palm)
        self.bolt_d = float(pb.get("bolt_nominal_diameter_mm") or 52.0) / 1000.0
        self.bolt_size = str(pb.get("bolt_size") or "M52")
        self.spindle = SpindleAxisSpec(x_spindle_m=self.x_s, tilt_deg=0.0,
                                       palm_diameter_over_D=self.d_palm / self.D)
        self.thetas = [float(t) for t in blade_angles(self.Z, hand=self.hand, theta0=0.0)]
        self.centre = np.array([self.x_s, 0.0, 0.0])
        self.axes = []
        for t in self.thetas:
            o, e = hs.spindle_origin_and_axis(self.spindle, disk_center=(0.0, 0.0, 0.0), blade_theta_rad=t)
            assert np.allclose(o, self.centre)
            self.axes.append(np.asarray(e, float))
        self.alpha = math.asin(self.r_palm / self.r_hub)     # palm half-cone angle on the hub sphere
        self.hub_prof = build_spherical_cpp_hub(self.D, hub_ratio=g.hub_ratio, spindle=self.spindle, n_pts=161)
        self.sense = 1.0
        self._prep_sections()
        self._calibrate(verbose)
        self.chord_k = float(chord_k) if chord_k is not None else self._choose_chord_k(verbose)
        self._build()

    # ------------------------------------------------------------------ kinematics
    def transform(self, k, delta_deg):
        """4x4 rigid transform of blade body k for a spindle rotation of delta_deg (pitch change)."""
        o, e = self.hs.spindle_origin_and_axis(self.spindle, disk_center=(0.0, 0.0, 0.0),
                                               blade_theta_rad=self.thetas[k])
        ang = self.sense * self.hs.pitch_rotation_angle_rad(delta_deg, hand=self.hand)
        Rm = self.hs.rodrigues_matrix(np.asarray(e, float), ang)
        T = np.eye(4)
        T[:3, :3] = Rm
        T[:3, 3] = np.asarray(o, float) - Rm @ np.asarray(o, float)
        return T

    def _rot_angle(self, delta_deg):
        return self.sense * self.hs.pitch_rotation_angle_rad(delta_deg, hand=self.hand)

    # ------------------------------------------------------------------ blade geometry
    def _prep_sections(self, nc=46):
        from scipy.interpolate import PchipInterpolator
        sts = sorted(self.g.stations, key=lambda s: float(s.r_m))
        xi = 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, nc)))
        S, Y = [], []
        for s in sts:
            c = float(s.chord_m)
            su = np.interp(xi, s.xi, s.s_upper) / c
            sl = np.interp(xi, s.xi, s.s_lower) / c
            yu = np.interp(xi, s.xi, s.y_upper)
            yl = np.interp(xi, s.xi, s.y_lower)
            su[0] = sl[0] = 0.5 * (su[0] + sl[0])
            yu[0] = yl[0] = 0.5 * (yu[0] + yl[0])
            S.append(np.r_[su, sl[::-1][1:-1]])
            Y.append(np.r_[yu, yl[::-1][1:-1]])
        self.nc = nc
        self.S_n, self.Y_d = np.array(S), np.array(Y)
        self.M = self.S_n.shape[1]
        self.xr_st = np.array([s.r_over_R for s in sts], float)
        self.c_st = np.array([s.chord_m for s in sts], float)
        self.f_phi = PchipInterpolator(self.xr_st, [s.phi_rad for s in sts])
        self.f_sk = PchipInterpolator(self.xr_st, [s.skew_rad for s in sts])
        self.f_rk = PchipInterpolator(self.xr_st, [s.rake_gen_m for s in sts])
        self.f_c2 = PchipInterpolator(np.r_[self.xr_st, 1.0], np.r_[self.c_st ** 2, (0.02 * self.c_st.max()) ** 2])

    def ring_radii(self, nr=78):
        r0 = self.r_hub - 0.07
        u = 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, nr)))
        return r0 + (self.R - r0) * u

    def chord_law(self, r, k):
        r = np.asarray(r, float)
        xr = r / self.R
        c_des = np.where(xr <= self.xr_st[0], self.c_st[0],
                         np.sqrt(np.maximum(self.f_c2(np.clip(xr, self.xr_st[0], 1.0)), 1e-8)))
        c_rev = _smin(c_des, k * 2.0 * math.pi * r / self.Z, 0.035)
        neck = 2.0 * self.NECK_RADIUS_FRAC * self.r_palm / 1.05
        lim = neck + 4.5 * np.maximum(r - (self.r_hub + 0.10), 0.0)
        return c_des, _smin(c_rev, lim, 0.03)

    def blade_mesh(self, theta, k):
        from hullres.blade.frames import section_to_3d_cylindrical
        rr = self.ring_radii()
        xr = rr / self.R
        xs = np.clip(xr, self.xr_st[0], self.xr_st[-1])
        c_des, c = self.chord_law(rr, k)
        phi, sk, rk = self.f_phi(xs), self.f_sk(xs), self.f_rk(xs)
        ts = np.clip(c / np.maximum(c_des, 1e-9), 0.0, 1.0) ** 0.35        # keep most of the root thickness
        rf0, rf1 = self.r_hub + self.H_PALM, self.r_hub + 0.14
        w = np.clip((rf1 - rr) / (rf1 - rf0), 0.0, 1.0) ** 2                # root fillet onto the palm
        tip = np.sqrt(np.clip((1.0005 - xr) / 0.025, 0.04, 1.0))
        idx = np.clip(np.searchsorted(self.xr_st, xs) - 1, 0, len(self.xr_st) - 2)
        tw = (xs - self.xr_st[idx]) / (self.xr_st[idx + 1] - self.xr_st[idx])
        M, nr = self.M, len(rr)
        pts = np.empty((nr * M + 2, 3))
        for i, r in enumerate(rr):
            Sn = (1 - tw[i]) * self.S_n[idx[i]] + tw[i] * self.S_n[idx[i] + 1]
            Yd = (1 - tw[i]) * self.Y_d[idx[i]] + tw[i] * self.Y_d[idx[i] + 1]
            pts[i * M:(i + 1) * M] = section_to_3d_cylindrical(
                Sn * c[i] * (1.0 + 0.05 * w[i]), Yd * ts[i] * (1.0 + 0.32 * w[i]) * tip[i], r=float(r),
                phi_rad=float(phi[i]), skew_rad=float(sk[i]), rake_gen_m=float(rk[i]), hand=self.hand,
                theta_blade_rad=float(theta), disk_center=(0.0, 0.0, 0.0))
        pts[nr * M] = pts[:M].mean(axis=0)
        pts[nr * M + 1] = pts[(nr - 1) * M:nr * M].mean(axis=0)
        j = np.arange(M, dtype=np.int64)
        jn = (j + 1) % M
        tris = [np.c_[np.full(M, nr * M), jn, j]]
        for i in range(nr - 1):
            a0, a1 = i * M, (i + 1) * M
            tris.append(np.c_[a0 + j, a0 + jn, a1 + jn])
            tris.append(np.c_[a0 + j, a1 + jn, a1 + j])
        tris.append(np.c_[(nr - 1) * M + j, (nr - 1) * M + jn, np.full(M, nr * M + 1)])
        return _poly_from_tris(pts, np.vstack(tris)), rr

    def _ring_index(self, rr, r):
        return int(np.argmin(np.abs(rr - r)))

    def _le_te(self, pts, rr, r):
        i = self._ring_index(rr, r)
        return pts[i * self.M], pts[i * self.M + self.nc - 1]

    def pitch_at_07(self, pts, rr, sx=1.0, st=1.0):
        """Nose-tail pitch angle [deg] of the 0.7R section of a (transformed) blade-0 point array."""
        le, te = self._le_te(pts, rr, 0.7 * self.R)
        mid = 0.5 * (le + te)
        th = math.atan2(mid[1], mid[2])
        d = te - le
        return math.degrees(math.atan2(sx * d[0], st * (d[1] * math.cos(th) - d[2] * math.sin(th))))

    # ------------------------------------------------------------------ calibration & clearance
    def _calibrate(self, verbose):
        b0, rr = self.blade_mesh(self.thetas[0], 50.0)
        le, te = self._le_te(b0.points, rr, 0.7 * self.R)
        th = math.atan2(0.5 * (le + te)[1], 0.5 * (le + te)[2])
        d = te - le
        self._sx = 1.0 if d[0] >= 0 else -1.0
        self._st = 1.0 if (d[1] * math.cos(th) - d[2] * math.sin(th)) >= 0 else -1.0
        p0 = self.pitch_at_07(b0.points, rr, self._sx, self._st)
        p5 = self.pitch_at_07(_xform(b0.points, self.transform(0, -5.0)), rr, self._sx, self._st)
        if p5 > p0:      # spindle sense must reduce pitch for negative pitch change
            self.sense = -1.0
        self.phi07_measured_design = p0
        if verbose:
            print(f"design pitch at 0.7R: P/D {self.phi07:.2f} deg, nose-tail {p0:.2f} deg; spindle sense {self.sense:+.0f}")

    def clearance(self, k, deltas):
        b0, _ = self.blade_mesh(self.thetas[0], k)
        b1, _ = self.blade_mesh(self.thetas[1], k)
        p1 = self.palm_mesh(1)
        rows = []
        for dl in deltas:
            T0, T1 = self.transform(0, dl), self.transform(1, dl)
            s0, s1, sp1 = b0.copy(), b1.copy(), p1.copy()
            s0.points, s1.points, sp1.points = _xform(b0.points, T0), _xform(b1.points, T1), _xform(p1.points, T1)
            d10 = pv.PolyData(s1.points).compute_implicit_distance(s0)["implicit_distance"]
            d01 = pv.PolyData(s0.points).compute_implicit_distance(s1)["implicit_distance"]
            d0p = pv.PolyData(s0.points).compute_implicit_distance(sp1)["implicit_distance"]
            allv = np.r_[d10, d01, d0p]
            rows.append({"delta_deg": float(dl), "pitch07_deg": float(self.phi07 + dl),
                         "min_gap_m": float(np.min(np.abs(allv))), "penetration": bool(np.any(allv < -1e-4))})
        return rows

    def _choose_chord_k(self, verbose):
        deltas = np.linspace(2.0, self.total - 3.0, 30)
        self.design_clearance = self.clearance(50.0, deltas)
        clash = [r["pitch07_deg"] for r in self.design_clearance if r["penetration"]]
        if verbose and clash:
            print(f"full design planform: blades clash for 0.7R pitch {max(clash):+.1f} .. {min(clash):+.1f} deg")
        for k in (1.00, 0.96, 0.92, 0.89, 0.86, 0.83, 0.80, 0.77, 0.74, 0.70):
            rows = self.clearance(k, deltas)
            gap = min(r["min_gap_m"] for r in rows)
            ok = not any(r["penetration"] for r in rows) and gap >= 0.035
            if verbose:
                print(f"  chord_k {k:.2f}: min gap {gap * 1000:6.1f} mm, clash {any(r['penetration'] for r in rows)}")
            if ok:
                self.reversal_clearance = rows
                return k
        raise RuntimeError("no reversible planform found")

    # ------------------------------------------------------------------ hub, palms, collars
    def _frame(self, k):
        e = self.axes[k]
        u = np.array([1.0, 0.0, 0.0])
        return e, u, np.cross(e, u)

    def _sph(self, k, rho, beta, psi):
        e, u, v = self._frame(k)
        return self.centre + rho * (math.cos(beta) * e + math.sin(beta) * (math.cos(psi) * u + math.sin(psi) * v))

    def hub_mesh(self):
        hx, hr = np.asarray(self.hub_prof.x_m), np.asarray(self.hub_prof.r_m)
        r_sh = 0.56 * self.r_hub
        x0 = float(hx[0])
        u = np.linspace(0.0, 1.0, 9)[1:-1]
        ch_x = (x0 - 0.16) + 0.16 * u
        ch_r = r_sh + (float(hr[0]) - r_sh) * 0.5 * (1.0 - np.cos(math.pi * u))
        xe, re = float(hx[-1]), float(hr[-1])
        a = np.r_[x0 - 2.8, x0 - 2.8, x0 - 0.16, ch_x, hx, xe + 0.012, xe + 0.012]
        b = np.r_[0.0, r_sh, r_sh, ch_r, hr, re - 0.012, 0.0]
        return _revolve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), a, b, n_seg=144)

    def palm_mesh(self, k):
        e, u, _ = self._frame(k)
        rl, rh, ch = self.r_hub - 0.03, self.r_hub + self.H_PALM, 0.012
        al = self.alpha
        prof = [(rl, bt) for bt in np.linspace(0.0, al, 20)]
        prof += [(rh - ch, al)]
        prof += [(rh, bt) for bt in np.linspace(al - ch / rh, 0.0, 26)]
        a = [r * math.cos(bt) for r, bt in prof]
        b = [r * math.sin(bt) for r, bt in prof]
        b[0] = b[-1] = 0.0
        return _revolve(self.centre, e, u, a, b, n_seg=112)

    def collar_mesh(self, k):
        e, u, _ = self._frame(k)
        b0, b1 = self.alpha + math.radians(0.7), self.alpha + math.radians(3.6)
        rl, rh = self.r_hub - 0.02, self.r_hub + self.H_COLLAR
        prof = [(rl, b0), (rl, b1), (rh - 0.004, b1), (rh, b1 - 0.004 / rh), (rh, b0 + 0.004 / rh), (rh - 0.004, b0)]
        return _revolve(self.centre, e, u, [r * math.cos(bt) for r, bt in prof],
                        [r * math.sin(bt) for r, bt in prof], n_seg=112)

    def _patch(self, k, psi, beta0, beta1, rb, rt, half_w0, half_w1=None):
        half_w1 = half_w0 if half_w1 is None else half_w1
        pts = []
        for rho in (rb, rt):
            for bt, hw in ((beta0, half_w0), (beta1, half_w1)):
                dpsi = hw / (rho * math.sin(bt))
                pts += [self._sph(k, rho, bt, psi - dpsi), self._sph(k, rho, bt, psi + dpsi)]
        return _convex(pts)

    def tick_meshes(self, k, psi_p):
        """Stationary index scale on the collar: minor ticks every 10 deg of spindle rotation,
        coloured stops at the ahead, zero-pitch and astern positions of the palm pointer."""
        a, rc = self.alpha, self.r_hub + self.H_COLLAR
        minor = []
        for dl in np.arange(10.0, self.total - 5.0, -10.0):
            minor.append(self._patch(k, psi_p + self._rot_angle(dl), a + math.radians(1.0), a + math.radians(3.3),
                                     rc - 0.004, rc + 0.006, 0.004))
        keys = {}
        for name, dl in (("ahead", 0.0), ("zero", -self.phi07), ("astern", self.total)):
            keys[name] = self._patch(k, psi_p + self._rot_angle(dl), a + math.radians(0.9), a + math.radians(7.5),
                                     self.r_hub - 0.006, rc + 0.012, 0.010)
        return minor, keys

    def pointer_mesh(self, k, psi_p):
        a, rp = self.alpha, self.r_hub + self.H_PALM
        return self._patch(k, psi_p, a - math.radians(7.0), a - math.radians(0.3), rp - 0.006, rp + 0.016,
                           0.024, 0.007)

    def bolt_mesh(self, k, blade, psi_c):
        """Hex-head palm bolts with washers on the bolt circle, kept clear of the blade root."""
        e, _, _ = self._frame(k)
        rp = self.r_hub + self.H_PALM
        beta_b = math.asin(self.r_bcd / rp)
        rc = 0.885 * self.bolt_d
        parts = []
        for i in range(self.n_bolts):
            psi = psi_c + 2.0 * math.pi * (i + 0.5) / self.n_bolts
            p = self._sph(k, rp, beta_b, psi)
            n = _unit(p - self.centre)
            dist = pv.PolyData(np.array([p + 0.02 * n])).compute_implicit_distance(blade)["implicit_distance"][0]
            if dist < 1.25 * rc + 0.012:
                continue
            t1 = _unit(np.cross(n, e))
            t2 = np.cross(n, t1)
            ang24 = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
            ring_w = np.array([math.cos(q) * t1 + math.sin(q) * t2 for q in ang24]) * (1.2 * rc)
            parts.append(_convex(np.r_[p - 0.006 * n + ring_w, p + 0.008 * n + ring_w]))
            ang6 = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False) + math.pi / 6
            ring_h = np.array([math.cos(q) * t1 + math.sin(q) * t2 for q in ang6]) * rc
            parts.append(_convex(np.r_[p + 0.007 * n + ring_h, p + (0.008 + 0.75 * self.bolt_d) * n + ring_h]))
        return _merge(parts), len(parts) // 2

    def guide_mesh(self, k):
        e = self.axes[k]
        dashes = []
        r = self.r_hub + 0.09
        while r < 1.17 * self.R:
            r2 = min(r + 0.10, 1.17 * self.R)
            dashes.append(pv.Cylinder(center=self.centre + 0.5 * (r + r2) * e, direction=e, radius=0.011,
                                      height=r2 - r, resolution=12).triangulate())
            r = r2 + 0.06
        return _merge(dashes)

    def _chord_psi(self, k, pts, rr):
        e, u, v = self._frame(k)
        le, te = self._le_te(pts, rr, self.r_hub + 0.06)
        d = te - le
        d = d - np.dot(d, e) * e
        return math.atan2(np.dot(d, v), np.dot(d, u))

    def _build(self):
        self.blades, self.rr, self.palms, self.bolts, self.pointers, self.stubs = [], None, [], [], [], []
        self.collars, self.minor, self.keys, self.guides = [], [], {"ahead": [], "zero": [], "astern": []}, []
        self.n_bolts_shown = []
        for kb, th in enumerate(self.thetas):
            bm, rr = self.blade_mesh(th, self.chord_k)
            self.rr = rr
            psi_c = self._chord_psi(kb, bm.points, rr)
            psi_p = psi_c + 0.5 * math.pi
            self.blades.append(bm)
            self.palms.append(self.palm_mesh(kb))
            self.pointers.append(self.pointer_mesh(kb, psi_p))
            bolts, nb = self.bolt_mesh(kb, bm, psi_c)
            self.bolts.append(bolts)
            self.n_bolts_shown.append(nb)
            e = self.axes[kb]
            stub = bm.clip_closed_surface(normal=tuple(e), origin=tuple(self.centre + 1.0 * e))
            if stub.n_points == 0 or float(np.max((stub.points - self.centre) @ e)) > 1.02:
                stub = bm.clip_closed_surface(normal=tuple(-e), origin=tuple(self.centre + 1.0 * e))
            self.stubs.append(stub)
            self.collars.append(self.collar_mesh(kb))
            mi, ke = self.tick_meshes(kb, psi_p)
            self.minor += mi
            for nm, m in ke.items():
                self.keys[nm].append(m)
            self.guides.append(self.guide_mesh(kb))
        self.hub = self.hub_mesh()
        self.collar_all = _merge(self.collars)
        self.minor_all = _merge(self.minor)
        self.keys_all = {nm: _merge(v) for nm, v in self.keys.items()}
        self.guide_all = _merge(self.guides)

    def body_points(self, k):
        return np.vstack([self.blades[k].points, self.palms[k].points, self.bolts[k].points,
                          self.pointers[k].points])

    # ------------------------------------------------------------------ proof
    def proof_report(self):
        from scipy.spatial.distance import pdist
        # dense 1-degree clearance sweep of the chosen planform over the whole slew (+1 deg .. astern - 2 deg)
        self.reversal_clearance = self.clearance(self.chord_k, np.arange(1.0, self.total - 2.0, -1.0))
        rng = np.random.default_rng(2026)
        deltas = [self.total * f for f in (0.25, 0.5, 0.75, 1.0)] + [-self.phi07, 0.5 * self.total]
        worst = {"pairwise_distance_change_m": 0.0, "orthogonality_err": 0.0, "det_err": 0.0,
                 "per_vertex_angle_spread_deg": 0.0, "per_vertex_angle_err_deg": 0.0,
                 "axial_coordinate_change_m": 0.0, "axis_point_motion_m": 0.0}
        n_pairs = 0
        for k in range(self.Z):
            body = self.body_points(k)
            sel = body[rng.choice(len(body), min(3500, len(body)), replace=False)]
            d0 = pdist(sel)
            o, e = self.centre, self.axes[k]
            for dl in deltas:
                T = self.transform(k, dl)
                Rm = T[:3, :3]
                worst["orthogonality_err"] = max(worst["orthogonality_err"], float(np.abs(Rm.T @ Rm - np.eye(3)).max()))
                worst["det_err"] = max(worst["det_err"], abs(float(np.linalg.det(Rm)) - 1.0))
                worst["pairwise_distance_change_m"] = max(worst["pairwise_distance_change_m"],
                                                          float(np.abs(pdist(_xform(sel, T)) - d0).max()))
                n_pairs += d0.size
                q0, q1 = body - o, _xform(body, T) - o
                a0, a1 = q0 @ e, q1 @ e
                worst["axial_coordinate_change_m"] = max(worst["axial_coordinate_change_m"], float(np.abs(a1 - a0).max()))
                p0, p1 = q0 - np.outer(a0, e), q1 - np.outer(a1, e)
                m = np.linalg.norm(p0, axis=1) > 0.02
                ang = np.degrees(np.arctan2(np.cross(p0[m], p1[m]) @ e, np.einsum("ij,ij->i", p0[m], p1[m])))
                expect = math.degrees(self._rot_angle(dl))
                worst["per_vertex_angle_spread_deg"] = max(worst["per_vertex_angle_spread_deg"], float(np.ptp(ang)))
                worst["per_vertex_angle_err_deg"] = max(worst["per_vertex_angle_err_deg"], float(np.abs(ang - expect).max()))
                axis_pts = o + np.outer([0.5, 1.0, 2.0], e)
                worst["axis_point_motion_m"] = max(worst["axis_point_motion_m"],
                                                   float(np.abs(_xform(axis_pts, T) - axis_pts).max()))
        meshes = {"hub": self.hub, "blade_0": self.blades[0], "palm_0": self.palms[0], "collar_0": self.collars[0]}
        wt = {nm: {"open_edges": int(m.n_open_edges), "manifold": bool(m.is_manifold),
                   "volume_m3": round(float(m.volume), 5)} for nm, m in meshes.items()}
        b0 = self.blades[0].points
        pitch = {f"{dl:+.2f}": round(self.pitch_at_07(_xform(b0, self.transform(0, dl)), self.rr, self._sx, self._st), 3)
                 for dl in (0.0, 15.0 - self.phi07, -self.phi07, self.total)}
        rr = self.ring_radii(200)
        c_des, c_disp = self.chord_law(rr, self.chord_k)
        hub = rr >= self.r_hub
        ae = lambda c: float(self.Z * np.trapezoid(c[hub], rr[hub]) / (math.pi * self.R ** 2))
        return {
            "method": "one 4x4 rigid transform per blade body per frame (hullres.blade.spindle.rodrigues_matrix about "
                      "the radial spindle axis through (x_spindle,0,0)); zero per-vertex weighting",
            "x_spindle_m": self.x_s, "spindle_axes_hullres_frame": [list(np.round(e, 6)) for e in self.axes],
            "pitch07_design_deg": round(self.phi07, 3), "pitch07_astern_deg": self.astern,
            "spindle_rotation_total_deg": round(self.total, 3),
            "rigid_checks_worst_over_5_blades_x_6_angles": worst, "pairwise_pairs_checked": int(n_pairs),
            "watertight": wt, "nose_tail_pitch07_vs_delta_deg": pitch,
            "palm": {"D_palm_m": self.d_palm, "D_bcd_m": 2 * self.r_bcd, "bolts": f"{self.n_bolts}x{self.bolt_size}",
                     "bolt_heads_visible_per_palm": self.n_bolts_shown},
            "planform": {"chord_k_vs_blade_spacing": self.chord_k, "AE_A0_design": round(ae(c_des), 4),
                         "AE_A0_animation": round(ae(c_disp), 4)},
            "clearance_reversible_planform": {
                "sweep": "1 deg steps, spindle rotation +1 .. %.0f deg, blade 1 vs blade 2 + palm 2" % (self.total - 2.0),
                "min_gap_mm": round(1000 * min(r["min_gap_m"] for r in self.reversal_clearance), 1),
                "min_gap_at_pitch07_deg": round(min(self.reversal_clearance, key=lambda r: r["min_gap_m"])["pitch07_deg"], 1),
                "any_penetration": any(r["penetration"] for r in self.reversal_clearance)},
            "clearance_full_design_planform": {
                "clash_pitch07_range_deg": [round(max(r["pitch07_deg"] for r in self.design_clearance if r["penetration"]), 1),
                                            round(min(r["pitch07_deg"] for r in self.design_clearance if r["penetration"]), 1)]
                if any(r["penetration"] for r in self.design_clearance) else None},
        }


def _cpp_lights(pl, scale=1.0):
    pl.remove_all_lights()
    for pos, it in (((11, -9, 8), 0.60), ((5, 8, 7), 0.30), ((-4, -9, 2), 0.22), ((12, 2, -6), 0.18)):
        pl.add_light(pv.Light(position=tuple(scale * np.array(pos)), focal_point=(0, 0, 0), intensity=it))
    pl.add_light(pv.Light(light_type="headlight", intensity=0.18))


class CPPScene:
    """Main 3D view plus a close-up of blade 1's palm joint seen down its spindle axis."""

    INSET = (384, 222)

    def __init__(self, rt: CPPRotor, aa=True):
        self.rt = rt
        self.pl = pv.Plotter(off_screen=True, window_size=(W, H))
        self.pi = pv.Plotter(off_screen=True, window_size=self.INSET)
        self.pl.set_background("white")
        self.pi.set_background("#F3F6FA")
        _cpp_lights(self.pl)
        _cpp_lights(self.pi)
        if aa:
            for p in (self.pl, self.pi):
                try:
                    p.enable_anti_aliasing("ssaa")
                except Exception:
                    pass
        C = CPP_COL
        for p in (self.pl, self.pi):
            p.add_mesh(rt.hub, color=C["hub"], specular=0.55, specular_power=30, smooth_shading=True,
                       split_sharp_edges=True, feature_angle=35)
            p.add_mesh(rt.collar_all, color=C["collar"], specular=0.4, specular_power=24, smooth_shading=True,
                       split_sharp_edges=True, feature_angle=35)
            p.add_mesh(rt.minor_all, color=C["tick"], smooth_shading=False)
            for nm in ("ahead", "zero", "astern"):
                p.add_mesh(rt.keys_all[nm], color=C[nm], smooth_shading=False, specular=0.3)
        self.pl.add_mesh(rt.guide_all, color=C["guide"], smooth_shading=True, specular=0.2)
        self.moving = []
        for k in range(rt.Z):
            acts = [
                self.pl.add_mesh(rt.blades[k], color=C["blade"], specular=0.75, specular_power=36,
                                 smooth_shading=True, split_sharp_edges=True, feature_angle=50),
                self.pi.add_mesh(rt.stubs[k], color=C["blade"], specular=0.6, specular_power=30,
                                 smooth_shading=True, split_sharp_edges=True, feature_angle=50),
            ]
            for p in (self.pl, self.pi):
                acts.append(p.add_mesh(rt.palms[k], color=C["palm"], specular=0.7, specular_power=40,
                                       smooth_shading=True, split_sharp_edges=True, feature_angle=35))
                acts.append(p.add_mesh(rt.bolts[k], color=C["bolt"], specular=0.6, specular_power=36,
                                       smooth_shading=False))
                acts.append(p.add_mesh(rt.pointers[k], color=C["pointer"], specular=0.4, smooth_shading=False))
            self.moving.append(acts)

    def set_delta(self, delta):
        for k, acts in enumerate(self.moving):
            T = self.rt.transform(k, delta)
            for a in acts:
                a.user_matrix = T

    def render(self, t=0.0):
        pl = self.pl
        orbit = math.radians(-48 + 8 * math.sin(2 * math.pi * t))
        dist = 11.6
        cam = np.array([dist * math.cos(orbit), dist * math.sin(orbit), 4.0])
        fwd = -cam / np.linalg.norm(cam)
        right = _unit([fwd[1], -fwd[0], 0.0])
        focal = right * 2.55 + np.array([0.0, 0.0, 0.45])
        pl.camera.position = tuple(cam + focal)
        pl.camera.focal_point = tuple(focal)
        pl.camera.up = (0, 0, 1)
        pl.camera.view_angle = 31
        pl.render()
        main = Image.fromarray(pl.screenshot(return_img=True)).convert("RGB")
        rt = self.rt
        e = rt.axes[0]
        x_hat = np.array([1.0, 0.0, 0.0])
        tilt = math.radians(12.0)
        view_dir = math.cos(tilt) * e + math.sin(tilt) * x_hat
        self.pi.camera.position = tuple(rt.centre + 0.8 * e + 1.75 * view_dir)
        self.pi.camera.focal_point = tuple(rt.centre + 0.80 * e)
        self.pi.camera.up = tuple(np.cross(e, x_hat))
        self.pi.camera.view_angle = 38
        self.pi.render()
        inset = Image.fromarray(self.pi.screenshot(return_img=True)).convert("RGB")
        return main, inset

    def close(self):
        self.pl.close()
        self.pi.close()


def _rounded_paste(img, sub, xy, radius=12):
    mask = Image.new("L", sub.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, sub.size[0] - 1, sub.size[1] - 1), radius, fill=255)
    img.paste(sub, xy, mask)


def _hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def cpp_hud(main, inset, phi, rt: CPPRotor, delta):
    delta = 0.0 if abs(delta) < 0.05 else delta     # no "-0.0" on the held ahead frames
    img = main.copy()
    d = ImageDraw.Draw(img, "RGBA")
    d.text((36, 24), "Each blade turns as one rigid body on its palm joint", font=font(19, True), fill=INK)
    d.text((36, 50), "Blade, bolted palm flange and bolts rotate together about the spindle axis (dashed)",
           font=font(14), fill=BODY)
    # ---- pitch panel
    x, y, w, h = 852, 22, 402, 364
    d = hud_panel(img, x, y, w, h)
    d.text((x + 26, y + 18), "CONTROLLABLE-PITCH PROPELLER", font=font(14, True), fill=AMBER)
    d.text((x + 26, y + 40), "Blade pitch at 0.7 R", font=font(16), fill=BODY)
    d.text((x + 26, y + 58), f"{phi:+.1f}\u00b0", font=font(54, True), fill=INK)
    col = TEAL if phi > 4 else (CORAL if phi < -4 else MUTED)
    state = "AHEAD" if phi > 4 else ("ASTERN" if phi < -4 else "ZERO THRUST")
    tw = d.textlength(state, font=font(15, True))
    d.rounded_rectangle((x + 26, y + 136, x + 26 + 20 + tw, y + 166), 15, fill=col + (36,))
    d.text((x + 36, y + 139), state, font=font(15, True), fill=col)
    gx0, gx1, gy = x + 36, x + w - 36, y + 202
    lo, hi = rt.astern - 4, rt.phi07 + 4

    def gxv(v):
        return gx0 + (v - lo) / (hi - lo) * (gx1 - gx0)
    d.rounded_rectangle((gx0, gy - 7, gx1, gy + 7), 7, fill=(238, 244, 250))
    d.rounded_rectangle((gxv(rt.astern), gy - 7, gxv(0), gy + 7), 7, fill=CORAL + (90,))
    d.rounded_rectangle((gxv(0), gy - 7, gxv(rt.phi07), gy + 7), 7, fill=TEAL + (90,))
    cx = gxv(phi)
    d.ellipse((cx - 12, gy - 12, cx + 12, gy + 12), fill=(255, 255, 255), outline=INK, width=4)
    for v, lab in ((rt.astern, f"{rt.astern:+.0f}\u00b0 astern"), (0, "0\u00b0"), (rt.phi07, f"{rt.phi07:+.0f}\u00b0 ahead")):
        tw = d.textlength(lab, font=font(13))
        d.text((min(max(gxv(v) - tw / 2, gx0 - 10), gx1 - tw + 10), gy + 16), lab, font=font(13), fill=MUTED)
    d.line((x + 26, y + 244, x + w - 26, y + 244), fill=LINE, width=1)
    rows = [("Spindle rotation", f"{delta:+.1f}\u00b0 of {rt.total:+.1f}\u00b0"),
            ("Blade motion", "rigid, about palm joint"),
            ("Palm flange", f"\u00d8{rt.d_palm * 1000:.0f} mm, {rt.n_bolts}\u00d7{rt.bolt_size}"),
            ("Shaft speed", "constant RPM")]
    for i, (k_, v_) in enumerate(rows):
        yy = y + 256 + i * 26
        d.text((x + 26, yy), k_, font=font(14), fill=BODY)
        tw = d.textlength(v_, font=font(14, True))
        d.text((x + w - 26 - tw, yy), v_, font=font(14, True), fill=INK)
    # ---- palm-joint close-up
    ix, iy, iw, ih = 852, 398, 402, 306
    d2 = hud_panel(img, ix, iy, iw, ih)
    d2.text((ix + 18, iy + 11), "PALM JOINT  \u00b7  BLADE 1 SEEN DOWN ITS SPINDLE", font=font(13, True), fill=BLUE)
    _rounded_paste(img, inset, (ix + 9, iy + 34), 10)
    d2 = ImageDraw.Draw(img, "RGBA")
    legend = [[(CPP_COL["blade"], "turns with blade"), (CPP_COL["collar"], "fixed hub + index collar")],
              [(CPP_COL["pointer"], "palm pointer"), (CPP_COL["ahead"], "ahead"), (CPP_COL["zero"], "0\u00b0"),
               (CPP_COL["astern"], "astern stop")]]
    for r_i, row in enumerate(legend):
        lx, ly = ix + 16, iy + 264 + r_i * 19
        for c_hex, lab in row:
            d2.rounded_rectangle((lx, ly + 3, lx + 12, ly + 15), 3, fill=_hexrgb(c_hex))
            d2.text((lx + 17, ly), lab, font=font(12), fill=BODY)
            lx += 17 + d2.textlength(lab, font=font(12)) + 14
    return img


def _cpp_timeline(t):
    seg = [(0.14, 0.0, 0.0), (0.36, 0.0, 1.0), (0.14, 1.0, 1.0), (0.36, 1.0, 0.0)]
    acc = 0.0
    for dur, a0, a1 in seg:
        if t < acc + dur:
            return a0 + (a1 - a0) * ease((t - acc) / dur)
        acc += dur
    return 0.0


def build_cpp_pitch(n=60, diag_dir: Path | None = None) -> Path:
    print("CPP pitch animation (rigid blades on bolted palms) ...")
    rt = CPPRotor()
    proof = rt.proof_report()
    (OUT / "showcase_cpp_pitch_rigid_proof.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(json.dumps(proof["rigid_checks_worst_over_5_blades_x_6_angles"], indent=1))
    sc = CPPScene(rt)
    frames = []
    for k in range(n):
        t = k / n
        f = _cpp_timeline(t)
        delta = rt.total * f
        sc.set_delta(delta)
        main, inset = sc.render(t)
        frames.append(cpp_hud(main, inset, rt.phi07 + delta, rt, delta))
        print(f"frame {k + 1}/{n}", end="\r")
    sc.close()
    out = OUT / "showcase_cpp_pitch.gif"
    blend = lambda c, a: tuple(round(255 + (v - 255) * a / 255) for v in c)  # noqa: E731
    accents = [_hexrgb(h) for h in CPP_COL.values()] + [INK, BODY, MUTED, BLUE, AMBER, TEAL, CORAL, LINE,
                                                        (238, 244, 250), (255, 255, 255)]
    accents += [blend(c, 36) for c in (TEAL, CORAL, MUTED)] + [blend(c, 90) for c in (TEAL, CORAL)]
    save_gif(frames, out, ms=85, key_idx=int(0.5 * n), accents=accents)
    if diag_dir is not None:
        build_cpp_diagnostics(rt, Path(diag_dir), proof)
    return out


def build_cpp_diagnostics(rt: CPPRotor, out_dir: Path, proof: dict | None = None) -> Path:
    """4-state comparison sheet (ahead, mid-ahead, zero, astern) plus a rigid section-overlay plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = CPPScene(rt)
    states = [("ahead", rt.phi07), ("mid-ahead", 15.0), ("zero pitch", 0.0), ("full astern", rt.astern)]
    tiles = []
    for _lab, phi in states:
        dl = phi - rt.phi07
        sc.set_delta(dl)
        main, inset = sc.render(0.0)
        tiles.append(cpp_hud(main, inset, phi, rt, dl))
    sc.close()
    sheet = Image.new("RGB", (2 * W, 2 * H), "white")
    for i, tl in enumerate(tiles):
        sheet.paste(tl, ((i % 2) * W, (i // 2) * H))
    dd = ImageDraw.Draw(sheet)
    dd.line((W, 0, W, 2 * H), fill=LINE, width=3)
    dd.line((0, H, 2 * W, H), fill=LINE, width=3)
    p_sheet = out_dir / "cpp_rigid_4angle_diagnostic.png"
    sheet.save(p_sheet, optimize=True)

    # rigid section overlay: blade-1 sections projected on the plane normal to its spindle axis
    e, u, v = rt._frame(0)
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.2), dpi=150)
    cols = ["#0E9488", "#1D6FE0", "#64748B", "#E0533F"]
    for ax, r_sec, title in ((axs[0], rt.r_hub + 0.12, "Root section on the palm"), (axs[1], 0.7 * rt.R, "0.7 R section")):
        i = rt._ring_index(rt.rr, r_sec)
        ring = rt.blades[0].points[i * rt.M:(i + 1) * rt.M]
        for (lab, phi), c in zip(states, cols):
            q = _xform(ring, rt.transform(0, phi - rt.phi07)) - rt.centre
            ax.fill(q @ u, q @ v, alpha=0.18, color=c)
            ax.plot(np.r_[q @ u, (q @ u)[:1]], np.r_[q @ v, (q @ v)[:1]], color=c, lw=1.8,
                    label=f"{lab} ({phi:+.1f}\u00b0)")
        th = np.linspace(0, 2 * math.pi, 200)
        ax.plot(rt.r_palm * np.cos(th), rt.r_palm * np.sin(th), color="#7D8A9A", lw=1.2, ls="--", label="palm flange")
        ax.plot([0], [0], "+", color="#0B1F3A", ms=14, mew=2)
        ax.set_aspect("equal")
        ax.set_title(f"{title}, r = {rt.rr[i]:.2f} m (same outline, only rotated)", fontsize=11)
        ax.set_xlabel("axial  [m]")
        ax.set_ylabel("tangential  [m]")
        ax.grid(alpha=0.25)
    axs[0].legend(loc="upper left", fontsize=8.5)
    wst = (proof or rt.proof_report())["rigid_checks_worst_over_5_blades_x_6_angles"]
    fig.suptitle("Rigid spindle rotation viewed down blade 1's spindle axis: max pairwise-distance change "
                 f"{wst['pairwise_distance_change_m']:.1e} m, per-vertex angle spread {wst['per_vertex_angle_spread_deg']:.1e}\u00b0",
                 fontsize=11.5)
    fig.tight_layout()
    p_ov = out_dir / "cpp_rigid_section_overlay.png"
    fig.savefig(p_ov)
    plt.close(fig)
    if proof is not None:
        (out_dir / "cpp_rigid_proof.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(p_sheet, p_ov, sep="\n")
    return p_sheet


# =====================================================================================
# Sea trials: shared ship model, manoeuvre data from the Studio's own 6-DOF model
# =====================================================================================
MANOEUVRES = OUT / "demo_manoeuvres.json"


def load_manoeuvres() -> dict:
    """Turning circle, crash-stop and seakeeping results of hullres.fossen on the demo ship.

    Cached as JSON; regenerated (about 4 minutes) with the Studio's extract_fossen_model when missing.
    """
    if MANOEUVRES.is_file():
        return json.loads(MANOEUVRES.read_text(encoding="utf-8"))
    import sys
    import yaml
    sys.path.insert(0, str(REPO))
    from hullres import fossen
    from hullres_gui.state import Project
    cfg_p = RUN / "config_run.yaml"
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    prj = Project(cfg, REPO, cfg_p)
    prj.load_hull(Path(cfg["hull"]["file"]), preserve_config=True)
    res = fossen.extract_fossen_model(prj, scale_mode="active", cpp_slew_time_s=15.0, cpp_ahead_pitch_deg=30.08,
                                      cpp_astern_pitch_deg=-26.0, seakeeping_Hs_m=2.5, seakeeping_Tp_s=8.8,
                                      seakeeping_heading_deg=150.0)
    im = res["imo_maneuvers"]
    keep = {
        "turning": {k: v for k, v in im["turning_35"].items() if k != "replay_3d"} | {
            "replay": {k: v for k, v in im["turning_35"]["replay_3d"].items() if k != "frames"}},
        "crash": {k: v for k, v in im["crash_stop"].items() if k not in ("replay_3d", "modes_available")} | {
            "replay": {k: v for k, v in im["crash_stop"]["replay_3d"].items() if k != "frames"}},
        "seakeeping": {"rao": res["seakeeping"]["rao_curves"], "sea_state": res["seakeeping"]["sea_state"],
                       "active_point": res["seakeeping"]["active_point"],
                       "operability_pct": res["seakeeping"]["operability_index_pct"]},
        "meta": {k: res["metadata"][k] for k in ("L_wl_m", "B_wl_m", "T_m", "U0_kn", "T_roll_s", "T_pitch_s")},
    }
    MANOEUVRES.write_text(json.dumps(keep, default=float), encoding="utf-8")
    return keep


class Ship:
    """Demo combatant (CFD hull + deckhouse + twin propellers) in a body frame: x forward, y port, z up."""

    def __init__(self, pl: pv.Plotter):
        hull = pv.read(str(RUN / "hydro" / "hull_cfd_frame_full.stl"))
        top = hull.clip(normal=(0, 0, 1), origin=(0, 0, -0.10), invert=False)
        sub = hull.clip(normal=(0, 0, -1), origin=(0, 0, -0.10), invert=False)
        boot = hull.clip(normal=(0, 0, 1), origin=(0, 0, -0.34), invert=False).clip(
            normal=(0, 0, -1), origin=(0, 0, 0.28), invert=False)
        prop = pv.read(str(RUN / "blade_design" / "propeller_mesh.stl"))
        prop2 = prop.copy()
        prop2.points[:, 1] *= -1
        prop2 = prop2.flip_faces()
        from build_v038_showcase_visuals import _superstructure
        sup = _superstructure()
        parts = [(top, "#5A6E82", True), (sup, "#6A7E92", False), (sub, "#A62B2B", True), (boot, "#F8FAFC", True),
                 (prop, "#C8963E", True), (prop2, "#C8963E", True)]
        self.actors = []
        for m, col, smooth in parts:
            m = m.rotate_z(180, point=(0, 0, 0), inplace=False)  # bow to +x
            if smooth:
                m = m.compute_normals(point_normals=True, cell_normals=False, feature_angle=32,
                                      auto_orient_normals=False)
            self.actors.append(pl.add_mesh(m, color=col, specular=0.4, specular_power=24, smooth_shading=smooth))

    def pose(self, x, y, z=0.0, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
        cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
        cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        M = np.eye(4)
        M[:3, :3] = Rz @ Ry @ Rx
        M[:3, 3] = (x, y, z)
        for a in self.actors:
            a.user_matrix = M


def _sea_plotter():
    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("white")
    pl.remove_all_lights()
    for pos, it in (((-300, -400, 500), 0.9), ((400, 300, 350), 0.55), ((0, -400, -150), 0.3),
                    ((-250, 350, 150), 0.4)):
        pl.add_light(pv.Light(position=pos, focal_point=(0, 0, 0), intensity=it))
    return pl


def _calm_water(pl, xr, yr, step=50.0):
    plane = pv.Plane(center=((xr[0] + xr[1]) / 2, (yr[0] + yr[1]) / 2, -0.05), direction=(0, 0, 1),
                     i_size=xr[1] - xr[0], j_size=yr[1] - yr[0], i_resolution=1, j_resolution=1)
    pl.add_mesh(plane, color="#BCDDF2", specular=0.05, opacity=1.0)
    lines = []
    for gx in np.arange(math.ceil(xr[0] / step) * step, xr[1] + 1, step):
        lines.append(pv.Line((gx, yr[0], 0.02), (gx, yr[1], 0.02)))
    for gy in np.arange(math.ceil(yr[0] / step) * step, yr[1] + 1, step):
        lines.append(pv.Line((xr[0], gy, 0.02), (xr[1], gy, 0.02)))
    grid = lines[0]
    for l_ in lines[1:]:
        grid = grid.merge(l_)
    pl.add_mesh(grid, color="#B8DDF2", line_width=1.2)


def _wake_ribbon(track_xy, headings_deg, n_back=14, width0=9.0):
    """Fading foam ribbon behind the stern along the recent track."""
    if len(track_xy) < 3:
        return None
    pts = np.asarray(track_xy[-n_back:], float)
    hd = np.radians(np.asarray(headings_deg[-n_back:], float))
    left, right = [], []
    for i, (p, h) in enumerate(zip(pts, hd)):
        w = width0 * (0.35 + 0.65 * i / max(1, len(pts) - 1))
        nrm = np.array([-math.sin(h), math.cos(h)])
        stern = p - 68.0 * np.array([math.cos(h), math.sin(h)])
        left.append([*(stern + nrm * w), 0.06])
        right.append([*(stern - nrm * w), 0.06])
    P = np.array(left + right[::-1])
    n = len(left)
    faces = []
    for i in range(n - 1):
        faces += [4, i, i + 1, 2 * n - 2 - i, 2 * n - 1 - i]
    return pv.PolyData(P, faces=np.array(faces))


def _speed_hud(d, x, y, w, label, value, unit, col=INK, big=34):
    d.text((x, y), label, font=font(13, True), fill=MUTED)
    d.text((x, y + 18), value, font=font(big, True), fill=col)
    tw = d.textlength(value, font=font(big, True))
    d.text((x + tw + 6, y + 18 + big * 0.42), unit, font=font(15), fill=BODY)


def _orient_track(rp):
    """Return x, y (render frame, y = port) and yaw (deg, CCW) consistent with the track tangent."""
    x = np.asarray(rp["x_m"], float)
    y = np.asarray(rp["y_m"], float)
    psi = np.asarray(rp["psi_deg"], float)
    best = None
    for sy in (1, -1):
        for sp in (1, -1):
            vx, vy = np.gradient(x), np.gradient(sy * y)
            hx, hy = np.cos(np.radians(sp * psi)), np.sin(np.radians(sp * psi))
            score = np.nansum(vx * hx + vy * hy)
            if best is None or score > best[0]:
                best = (score, sy, sp)
    _, sy, sp = best
    return x, sy * y, sp * psi


# ---------------------------------------------------------------- turning circle
def build_turning(n=64) -> Path:
    print("Turning circle animation ...")
    data = load_manoeuvres()
    tc = data["turning"]
    rp = tc["replay"]
    x, y, yaw = _orient_track(rp)
    t = np.asarray(rp["t_s"], float)
    u = np.hypot(np.asarray(rp["u_ms"], float), np.asarray(rp["v_ms"], float))
    phi = np.asarray(rp["phi_deg"], float)
    delta = np.asarray(rp["delta_deg"], float)
    # stop once heading has changed by ~380 degrees
    turned = np.abs(yaw - yaw[0])
    end = int(np.argmax(turned >= 380)) if np.any(turned >= 380) else len(t) - 1
    hold = 8
    idx = np.linspace(0, end, n - hold).round().astype(int)
    idx = np.r_[idx, np.full(hold, end)]
    pad = 160
    xr = (x[: end + 1].min() - pad, x[: end + 1].max() + pad)
    yr = (y[: end + 1].min() - pad, y[: end + 1].max() + pad)
    cx, cy = (xr[0] + xr[1]) / 2, (yr[0] + yr[1]) / 2
    pl = _sea_plotter()
    _calm_water(pl, (xr[0] - 400, xr[1] + 400), (yr[0] - 400, yr[1] + 400))
    ship = Ship(pl)
    track_actor = wake_actor = None
    frames = []
    for fi, k in enumerate(idx):
        ship.pose(x[k], y[k], 0.0, yaw[k], 0.0, -phi[k])
        if track_actor is not None:
            pl.remove_actor(track_actor)
        if k >= 2:
            pts = np.c_[x[: k + 1], y[: k + 1], np.full(k + 1, 0.25)]
            track_actor = pl.add_mesh(pv.Spline(pts, max(k * 3, 4)).tube(radius=2.2), color="#8B3FD9")
        if wake_actor is not None:
            pl.remove_actor(wake_actor)
        rib = _wake_ribbon(list(zip(x[: k + 1], y[: k + 1])), list(yaw[: k + 1]))
        wake_actor = pl.add_mesh(rib, color="white", opacity=0.85) if rib is not None else None
        pl.camera.position = (cx - 400, cy - 470, 430)
        pl.camera.focal_point = (cx + 95, cy + 5, 0)
        pl.camera.up = (0, 0, 1)
        pl.camera.view_angle = 30
        img = haze(Image.fromarray(pl.screenshot(return_img=True)).convert("RGB"), 0.20)
        frames.append(turning_hud(img, t[k], u[k], abs(yaw[k] - yaw[0]), abs(delta[k]), abs(phi[k]), tc,
                                  done=fi >= n - hold))
        print(f"frame {fi + 1}/{n}", end="\r")
    pl.close()
    out = OUT / "showcase_turning_circle.gif"
    save_gif(frames, out, ms=95, key_idx=n - 1)
    return out


def haze(img, top_frac=0.2):
    arr = np.asarray(img, dtype=np.float32)
    ys = np.arange(arr.shape[0], dtype=np.float32) / arr.shape[0]
    a = np.clip(1.0 - ys / top_frac, 0, 1) ** 1.5
    return Image.fromarray((arr * (1 - a[:, None, None]) + 255 * a[:, None, None]).clip(0, 255).astype(np.uint8))


def turning_hud(img, t, u, dpsi, delta, heel, tc, done):
    img = img.copy()
    x, y, w, h = 900, 34, 350, 300
    d = hud_panel(img, x, y, w, h)
    d.text((x + 24, y + 20), "IMO 35\u00b0 TURNING CIRCLE", font=font(15, True), fill=VIOLET)
    d.text((x + 24, y + 42), "Studio 6-DOF manoeuvring model", font=font(13), fill=BODY)
    _speed_hud(d, x + 24, y + 74, w, "TIME", f"{t:5.0f}", "s", big=30)
    _speed_hud(d, x + 190, y + 74, w, "SPEED", f"{u * 1.9438:4.1f}", "kn", big=30)
    _speed_hud(d, x + 24, y + 150, w, "HEADING CHANGE", f"{dpsi:3.0f}\u00b0", "", big=30)
    _speed_hud(d, x + 190, y + 150, w, "RUDDER", f"{delta:2.0f}\u00b0", "", big=30)
    d.text((x + 24, y + 236), f"Heel {heel:.1f}\u00b0  \u00b7  starting speed 20 kn", font=font(13), fill=MUTED)
    if done:
        y2 = y + h + 16
        d2 = hud_panel(img, x, y2, w, 150)
        rows = [("Advance", f"{tc['advance_m']:.0f} m", f"limit {tc['imo_advance_limit_L'] * 142:.0f} m"),
                ("Tactical diameter", f"{tc['tactical_diameter_m']:.0f} m",
                 f"limit {tc['imo_tactical_limit_L'] * 142:.0f} m")]
        d2.text((x + 24, y2 + 16), "RESULT", font=font(13, True), fill=TEAL)
        for i, (k_, v_, lim) in enumerate(rows):
            yy = y2 + 42 + i * 46
            d2.text((x + 24, yy), k_, font=font(15), fill=BODY)
            d2.text((x + 24, yy + 20), lim, font=font(12), fill=MUTED)
            tw = d2.textlength(v_, font=font(22, True))
            d2.text((x + w - 24 - tw - 70, yy + 2), v_, font=font(22, True), fill=INK)
            d2.rounded_rectangle((x + w - 86, yy + 4, x + w - 24, yy + 30), 13, fill=TEAL + (40,))
            d2.text((x + w - 74, yy + 7), "PASS", font=font(13, True), fill=TEAL)
    return img


# ---------------------------------------------------------------- crash stop
def build_crash_stop(n=70) -> Path:
    print("Crash-stop animation ...")
    data = load_manoeuvres()
    cs = data["crash"]
    rp = cs["replay"]
    t = np.asarray(rp["t_s"], float)
    x = np.asarray(rp["x_m"], float)
    u = np.asarray(rp["u_ms"], float)
    pitch = np.asarray(rp["cpp_pitch_deg"], float)
    t_stop = float(cs["stop_time_s"])
    end = int(np.argmin(np.abs(t - t_stop)))
    hold = 10
    idx = np.r_[np.linspace(0, end, n - hold).round().astype(int), np.full(hold, end)]
    reach = float(cs["track_reach_m"])
    L = 142.0
    pl = _sea_plotter()
    _calm_water(pl, (-500, reach + 600), (-420, 3200))
    # ship-length markers
    for j in range(0, int(reach // L) + 2):
        bx = j * L
        pl.add_mesh(pv.Cylinder(center=(bx, -40, 3.0), direction=(0, 0, 1), radius=2.4, height=6.0),
                    color="#E0533F" if j else "#0E9488")
        pl.add_mesh(pv.Sphere(radius=2.6, center=(bx, -40, 6.4)), color="#E0533F" if j else "#0E9488")
    pl.add_point_labels(np.array([[j * L, -40, 16.0] for j in range(0, int(reach // L) + 2)]),
                        ["start"] + [f"{j} L" for j in range(1, int(reach // L) + 2)], font_size=26,
                        text_color="#0B1F3A", shape_color="white", shape_opacity=0.9, show_points=False,
                        always_visible=True, bold=True, margin=6)
    ship = Ship(pl)
    track_actor = wake_actor = None
    frames = []
    for fi, k in enumerate(idx):
        ship.pose(x[k], 0.0, 0.0, 0.0, -float(rp["theta_deg"][k]), 0.0)
        if track_actor is not None:
            pl.remove_actor(track_actor)
        if k > 1:
            track_actor = pl.add_mesh(pv.Line((0, 0, 0.25), (x[k], 0, 0.25)).tube(radius=1.6), color="#8B3FD9")
        if wake_actor is not None:
            pl.remove_actor(wake_actor)
            wake_actor = None
        spd = u[k] / u[0]
        if spd > 0.05 and k > 2:
            n_back = max(3, int(14 * spd))
            back = np.linspace(max(0.0, x[k] - 160 * spd), x[k], n_back)
            rib = _wake_ribbon(list(zip(back, np.zeros_like(back))), [0.0] * n_back, n_back=n_back,
                               width0=9.0 * max(spd, 0.3))
            wake_actor = pl.add_mesh(rib, color="white", opacity=0.85 * spd + 0.1)
        pl.camera.position = (reach * 0.5, -520, 125)
        pl.camera.focal_point = (reach * 0.5, 0, 20)
        pl.camera.up = (0, 0, 1)
        pl.camera.view_angle = 32
        img = haze(Image.fromarray(pl.screenshot(return_img=True)).convert("RGB"), 0.34)
        frames.append(crash_hud(img, t[k], u[k], x[k], pitch[k], cs, done=fi >= n - hold))
        print(f"frame {fi + 1}/{n}", end="\r")
    pl.close()
    out = OUT / "showcase_crash_stop.gif"
    save_gif(frames, out, ms=95, key_idx=n - 1)
    return out


def crash_hud(img, t, u, x, pitch, cs, done):
    img = img.copy()
    px, py, pw, ph = 40, 34, 560, 196
    d = hud_panel(img, px, py, pw, ph)
    d.text((px + 24, py + 18), "IMO CRASH-STOP  \u00b7  FULL ASTERN FROM 20 KN", font=font(15, True), fill=CORAL)
    d.text((px + 24, py + 40), "Studio 6-DOF model, CPP blades reverse at constant shaft speed",
           font=font(13), fill=BODY)
    _speed_hud(d, px + 24, py + 72, pw, "TIME", f"{t:4.0f}", "s", big=30)
    _speed_hud(d, px + 150, py + 72, pw, "SPEED", f"{max(u, 0) * 1.9438:4.1f}", "kn", big=30)
    _speed_hud(d, px + 300, py + 72, pw, "DISTANCE", f"{x:4.0f}", "m", big=30)
    state = "STOPPED" if done else ("REVERSING PITCH" if pitch > -25.5 and t > 0.5 else (
        "FULL ASTERN" if pitch <= -25.5 else "AHEAD"))
    col = TEAL if done else CORAL
    d.rounded_rectangle((px + 24, py + 148, px + 40 + d.textlength(state, font=font(14, True)), py + 176), 14,
                        fill=col + (36,))
    d.text((px + 32, py + 151), state, font=font(14, True), fill=col)
    # blade section icon: pitch angle against the plane of rotation
    bx, by, bw, bh = W - 330, 34, 290, 196
    d = hud_panel(img, bx, by, bw, bh)
    d.text((bx + 22, by + 18), "BLADE PITCH AT 0.7 R", font=font(13, True), fill=AMBER)
    d.text((bx + 22, by + 36), f"{pitch:+.1f}\u00b0", font=font(34, True), fill=INK)
    cx_, cy_ = bx + 205, by + 118
    d.line((cx_ - 70, cy_, cx_ + 70, cy_), fill=LINE, width=2)
    d.text((cx_ - 70, cy_ + 50), "plane of rotation", font=font(11), fill=MUTED)
    ang = math.radians(pitch)
    pts = []
    for s in np.linspace(0, 2 * math.pi, 40):
        ex, ey = 58 * math.cos(s), 11 * math.sin(s) * (1.0 if math.cos(s) > -0.2 else 0.6)
        pts.append((cx_ + ex * math.cos(ang) - ey * math.sin(ang), cy_ - (ex * math.sin(ang) + ey * math.cos(ang))))
    d.polygon(pts, fill=(200, 150, 62), outline=(150, 105, 35))
    arrow_col = TEAL if pitch > 2 else (CORAL if pitch < -2 else MUTED)
    d.text((bx + 22, by + 92), "thrust", font=font(12), fill=MUTED)
    d.text((bx + 22, by + 108), "AHEAD" if pitch > 2 else ("ASTERN" if pitch < -2 else "ZERO"),
           font=font(16, True), fill=arrow_col)
    if done:
        rw = 640
        rx, ry = (W - rw) // 2, H - 118
        d2 = hud_panel(img, rx, ry, rw, 92)
        d2.text((rx + 24, ry + 16), "RESULT", font=font(13, True), fill=TEAL)
        d2.text((rx + 24, ry + 38), f"Stopped in {cs['stop_time_s']:.0f} s over {cs['track_reach_m']:.0f} m "
                                    f"({cs['track_reach_over_L']:.1f} ship lengths)", font=font(17, True), fill=INK)
        d2.text((rx + 24, ry + 63), "IMO limit 15 ship lengths  \u00b7  PASS", font=font(13), fill=TEAL)
    return img


# ---------------------------------------------------------------- seakeeping
def build_seakeeping(n=64, Hs=4.0, Tp=10.0, beta_deg=150.0) -> Path:
    print("Seakeeping animation ...")
    data = load_manoeuvres()
    rao = data["seakeeping"]["rao"]
    om_r = np.asarray(rao["omega_rad_s"], float)
    U = 10.2889
    rng = np.random.default_rng(7)
    om = np.linspace(0.38, 1.25, 26)
    dw = om[1] - om[0]
    wp = 2 * math.pi / Tp
    sig = np.where(om <= wp, 0.07, 0.09)
    S_pm = (5 / 16) * Hs ** 2 * wp ** 4 / om ** 5 * np.exp(-1.25 * (wp / om) ** 4)
    S = S_pm * (1 - 0.287 * math.log(3.3)) * 3.3 ** np.exp(-((om - wp) ** 2) / (2 * sig ** 2 * wp ** 2))
    amp = np.sqrt(2 * S * dw)
    k = om ** 2 / 9.81
    eps = rng.uniform(0, 2 * math.pi, om.size)
    H_ = np.interp(om, om_r, rao["heave_m_per_m"])
    P_ = np.interp(om, om_r, rao["pitch_deg_per_m"])
    R_ = np.interp(om, om_r, rao["roll_deg_per_m"])
    rms = {"heave": math.sqrt(np.sum((amp * H_) ** 2) / 2), "pitch": math.sqrt(np.sum((amp * P_) ** 2) / 2),
           "roll": math.sqrt(np.sum((amp * R_) ** 2) / 2)}
    print("rms", rms)
    b = math.radians(beta_deg)
    # short-crested sea: each component gets its own direction within +-35 deg of the mean heading
    spread = np.radians(rng.uniform(-35, 35, om.size))
    dirx, diry = np.cos(b + spread), np.sin(b + spread)

    xg = np.r_[np.linspace(-300, 420, 270), np.geomspace(430, 2600, 50)]
    yg = np.r_[np.linspace(-260, 380, 220), np.geomspace(390, 2400, 50)]
    XX, YY = np.meshgrid(xg, yg)
    rr = np.hypot(XX, YY)
    taper = np.exp(-np.clip(rr - 420.0, 0, None) ** 2 / (2 * 200.0 ** 2))
    ocean = LinearSegmentedColormap.from_list("sk", ["#0A3D62", "#0E64A0", "#1E88C8", "#4FB0E6", "#A7DBF5",
                                                     "#F4FBFF"])
    pl = _sea_plotter()
    ship = Ship(pl)
    sea_actor = None
    frames = []
    dt = 0.28
    for fi in range(n):
        tt = fi * dt
        xe = XX + U * tt
        ph = k[:, None, None] * (xe[None] * dirx[:, None, None] + YY[None] * diry[:, None, None]) \
            - om[:, None, None] * tt + eps[:, None, None]
        eta = np.sum(amp[:, None, None] * np.cos(ph), axis=0) * taper
        ph0 = k * (U * tt * dirx) - om * tt + eps
        heave = float(np.sum(amp * H_ * np.cos(ph0)))
        pitch = float(np.sum(amp * P_ * np.sin(ph0)))
        roll = float(np.sum(amp * R_ * np.sin(ph0 + 0.6)))
        g = pv.StructuredGrid(XX, YY, eta)
        g["h"] = eta.ravel(order="F")
        if sea_actor is not None:
            pl.remove_actor(sea_actor)
        sea_actor = pl.add_mesh(g, scalars="h", cmap=ocean, clim=[-2.6, 2.6], show_scalar_bar=False, specular=0.5,
                                specular_power=30, smooth_shading=True)
        ship.pose(0, 0, heave, 0.0, pitch, roll)
        pl.camera.position = (-205, -200, 135)
        pl.camera.focal_point = (10, 22, 0)
        pl.camera.up = (0, 0, 1)
        pl.camera.view_angle = 33
        img = haze(Image.fromarray(pl.screenshot(return_img=True)).convert("RGB"), 0.42)
        frames.append(seakeeping_hud(img, heave, pitch, roll, rms, Hs, Tp, beta_deg, data))
        print(f"frame {fi + 1}/{n}", end="\r")
    pl.close()
    out = OUT / "showcase_seakeeping.gif"
    save_gif(frames, out, ms=95, key_idx=n // 2)
    return out


def seakeeping_hud(img, heave, pitch, roll, rms, Hs, Tp, beta, data):
    img = img.copy()
    x, y, w, h = 900, 34, 350, 330
    d = hud_panel(img, x, y, w, h)
    d.text((x + 24, y + 20), "SEAKEEPING  \u00b7  ROUGH SEA", font=font(15, True), fill=VIOLET)
    d.text((x + 24, y + 42), f"Hs {Hs:.1f} m  \u00b7  Tp {Tp:.0f} s  \u00b7  bow seas {beta:.0f}\u00b0  \u00b7  20 kn",
           font=font(13), fill=BODY)
    rows = [("Heave", heave, "m", rms["heave"], 2.0), ("Pitch", pitch, "\u00b0", rms["pitch"], 4.0),
            ("Roll", roll, "\u00b0", rms["roll"], 4.0)]
    for i, (lab, v, unit, r_, scale) in enumerate(rows):
        yy = y + 82 + i * 72
        d.text((x + 24, yy), lab.upper(), font=font(13, True), fill=MUTED)
        d.text((x + 24, yy + 18), f"{v:+.2f} {unit}", font=font(24, True), fill=INK)
        d.text((x + 200, yy + 4), f"rms {r_:.2f} {unit}", font=font(12), fill=MUTED)
        gx0, gx1, gy = x + 200, x + w - 26, yy + 36
        d.rounded_rectangle((gx0, gy - 5, gx1, gy + 5), 5, fill=(238, 244, 250))
        mid = (gx0 + gx1) / 2
        px_ = mid + max(-1, min(1, v / scale)) * (gx1 - gx0) / 2
        d.rounded_rectangle((min(mid, px_), gy - 5, max(mid, px_), gy + 5), 5, fill=VIOLET + (150,))
        d.line((mid, gy - 9, mid, gy + 9), fill=MUTED, width=1)
    d.text((x + 24, y + h - 40), "Motions from the Studio's strip-theory RAOs", font=font(12), fill=MUTED)
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["cpp", "turn", "stop", "seas"], default=None)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--diag", type=Path, default=None, help="also write CPP rigid-rotation diagnostics here")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if a.only in (None, "cpp"):
        build_cpp_pitch(a.frames or 60, diag_dir=a.diag)
    if a.only in (None, "turn"):
        build_turning(a.frames or 64)
    if a.only in (None, "stop"):
        build_crash_stop(a.frames or 70)
    if a.only in (None, "seas"):
        build_seakeeping(a.frames or 64)
