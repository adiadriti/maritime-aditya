"""
blade_actors.py — 3D PyVista rotor & physics overlay mixin for ``Viewport``: renders the designed 3D skewed/raked
propeller (all Z blades + axisymmetric hub bossing) mounted inside the stern aperture, with live scalar
fields (Solid Bronze, Thickness, Surface Cp, von Mises Stress, Elastic Deflection), live CPP spindle
pitch-angle preview, 3D sheet-cavity vapor cushions, contracting helical tip/hub vortex filaments,
and Kort nozzle / ESD (PBCF, Pre-Swirl Stator) appendages.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyvista as pv

from hullres.blade.frames import (
    blade_angles,
    cfd_to_cylindrical,
    cylindrical_to_cfd,
    hand_sign,
    resolve_multi_shaft_positions_cfd,
    section_to_3d_cylindrical,
)
from hullres.blade.hub import (
    build_parametric_hub_profile,
    build_spherical_cpp_hub,
    normalize_boss_cap_shape,
    normalize_hub_shape,
)
from hullres.blade.spec import BladeGeometry, ESDSpec, NozzleSpec, SpindleAxisSpec
from hullres.blade.spindle import rotate_points_spindle

from .. import theme
from ..panels.blade_plots import extract_azimuthal_cavity_grid_mm
from .scalar_bars import ScalarBarMixin

BRONZE_HEX = "#B68D40"
HUB_HEX = "#8C6B2F"
CAVITY_VAPOR_HEX = "#67E8F9"
VORTEX_TUBE_HEX = "#38BDF8"
NOZZLE_HEX = "#334155"
NOZZLE_EDGE_HEX = "#0F172A"
PSS_HEX = "#1E3A8A"


def _make_to_view_fn(
    geom: BladeGeometry,
    offset_cfd_to_model: np.ndarray,
    view_scale: float,
    model_disk_cfd: Optional[np.ndarray],
):
    off = np.asarray(offset_cfd_to_model, dtype=float).reshape(3)
    s_view = max(float(view_scale or 1.0), 1e-9)
    c_ship = np.asarray(geom.disk_center_cfd_m, dtype=float).reshape(3)
    if model_disk_cfd is not None:
        c_mod = np.asarray(model_disk_cfd, dtype=float).reshape(3).copy()
    else:
        c_mod = (c_ship / s_view).copy()
    # Never leave a hull-mounted preview rotor stranded at midship x = 0 when propeller.enabled == False (Bare-Hull Only)
    g_meta = getattr(geom, "metadata", None) or {}
    x_stern_fb = g_meta.get("x_stern_view_cfd_m")
    if x_stern_fb is None and g_meta.get("x_stern_ship_cfd_m") is not None:
        x_stern_fb = float(g_meta["x_stern_ship_cfd_m"]) / s_view
    if abs(float(c_mod[0])) <= 1e-5 and x_stern_fb is not None and abs(float(x_stern_fb)) > 1e-5:
        d_view_fb = float(geom.D_m) / s_view
        c_mod[0] = float(x_stern_fb) + 0.28 * d_view_fb

    def _to_view(pts_ship_cfd: np.ndarray) -> np.ndarray:
        return (pts_ship_cfd - c_ship[None, :]) / s_view + (c_mod + off)[None, :]

    return _to_view, s_view, c_mod


def _resolve_effective_blade_spindle(
    geom: BladeGeometry,
    theta_blade_rad: float = 0.0,
) -> Tuple[SpindleAxisSpec, float]:
    """Return ``(spindle_spec, theta_spindle_rad)`` anchored strictly at the blade root / circular palm joint center.

    Ensures ``SO(3)`` pitch rotation pivots around the true radial spindle axis passing through the hub-palm
    socket center ``(x_p + x_spindle_m, y_p, z_p)`` along ``e_r(theta_spindle_rad)`` with zero root offset or face skew.
    """
    eps_h = hand_sign(geom.hand)
    sp_in = getattr(geom, "spindle", None) or SpindleAxisSpec()
    if getattr(geom, "stations", None):
        st0 = geom.stations[0]
        x_root_m = float(st0.rake_gen_m) + float(st0.r_m) * float(st0.skew_rad) * math.tan(float(st0.phi_rad))
        sk_root = float(st0.skew_rad)
    else:
        x_root_m = 0.0
        sk_root = 0.0
    x_sp_m = float(sp_in.x_spindle_m) if abs(float(sp_in.x_spindle_m)) > 1.0e-7 else x_root_m
    sp_eff = SpindleAxisSpec(
        x_spindle_m=x_sp_m,
        tilt_deg=float(sp_in.tilt_deg),
        palm_diameter_over_D=float(sp_in.palm_diameter_over_D),
        pitch_offset_deg=float(sp_in.pitch_offset_deg),
    )
    theta_sp_rad = float(theta_blade_rad) - eps_h * sk_root
    return sp_eff, theta_sp_rad


def _build_cpp_palm_collar_cfd(
    geom: BladeGeometry,
    sp_eff: SpindleAxisSpec,
    theta_sp_rad: float,
    r_sphere_m: float,
    root_chord_m: float,
) -> pv.PolyData:
    """Build a closed, conformal circular CPP blade-palm flange + 8 ISO 898-1 hex/cap bolt heads in CFD coordinates
    seated concentrically on the spherical servo hub barrel around the radial spindle axis ``e_r(theta_sp_rad)``.

    Because the inner skirt lies inside the sphere centered at ``(x_p + x_spindle_m, y_p, z_p)`` and the outer face
    is spherical-conformal, rotating the blade + palm collar together via ``SO(3)`` keeps the joint 100% flush and
    gap-free across all ahead, feathered, and full-astern pitch angles.
    """
    xp, yp, zp = (
        float(geom.disk_center_cfd_m[0]),
        float(geom.disk_center_cfd_m[1]),
        float(geom.disk_center_cfd_m[2]),
    )
    center_sp = np.array([xp + float(sp_eff.x_spindle_m), yp, zp], dtype=float)
    tilt = math.radians(float(sp_eff.tilt_deg))
    er0 = np.array([0.0, math.sin(theta_sp_rad), math.cos(theta_sp_rad)], dtype=float)
    ex0 = np.array([1.0, 0.0, 0.0], dtype=float)
    e_axis = math.cos(tilt) * er0 + math.sin(tilt) * ex0
    e_axis /= max(float(np.linalg.norm(e_axis)), 1.0e-15)
    e_tan = np.array([0.0, math.cos(theta_sp_rad), -math.sin(theta_sp_rad)], dtype=float)
    e_tan /= max(float(np.linalg.norm(e_tan)), 1.0e-15)
    e_ax_perp = np.cross(e_tan, e_axis)
    e_ax_perp /= max(float(np.linalg.norm(e_ax_perp)), 1.0e-15)

    z_blades = max(int(geom.Z), 3)
    max_sector_palm_r = 0.84 * r_sphere_m * math.sin(math.pi / float(z_blades))
    if float(sp_eff.palm_diameter_over_D) > 0.02:
        r_palm_req = 0.5 * float(sp_eff.palm_diameter_over_D) * float(geom.D_m)
    else:
        r_palm_req = max(0.36 * root_chord_m, 0.42 * r_sphere_m)
    r_palm = float(np.clip(r_palm_req, 0.24 * r_sphere_m, min(0.56 * r_sphere_m, max_sector_palm_r)))

    # Conformal spherical cap palm flange (inner seat at 0.94 * r_sphere, proud outer collar rim at 1.030 * r_sphere)
    r_in = 0.94 * r_sphere_m
    r_out = 1.030 * r_sphere_m
    r_bevel = 1.020 * r_sphere_m
    n_az = 32
    ang = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)
    ca = np.cos(ang)[:, None]
    sa = np.sin(ang)[:, None]
    u_rad_dir = ca * e_ax_perp[None, :] + sa * e_tan[None, :]  # unit circle orthogonal to e_axis

    def _ring_on_sphere(R_sph: float, rho_cyl: float) -> np.ndarray:
        rho_c = min(float(rho_cyl), 0.96 * R_sph)
        z_ax = math.sqrt(max(R_sph * R_sph - rho_c * rho_c, 1.0e-12))
        return center_sp[None, :] + z_ax * e_axis[None, :] + rho_c * u_rad_dir

    ring_bot = _ring_on_sphere(r_in, r_palm * 0.96)
    ring_rim = _ring_on_sphere(r_bevel, r_palm)
    ring_top = _ring_on_sphere(r_out, r_palm * 0.90)
    ring_core = _ring_on_sphere(r_out * 1.003, r_palm * 0.35)
    pole_top = (center_sp + (r_out * 1.004) * e_axis)[None, :]
    pole_bot = (center_sp + math.sqrt(max(r_in * r_in - (0.15 * r_palm) ** 2, 1.0e-12)) * e_axis)[None, :]

    pts_collar = np.vstack([ring_bot, ring_rim, ring_top, ring_core, pole_top, pole_bot])
    idx_ptop = 4 * n_az
    idx_pbot = 4 * n_az + 1
    faces_list: List[int] = []
    for r_idx in range(3):
        b0 = r_idx * n_az
        b1 = (r_idx + 1) * n_az
        for j in range(n_az):
            jn = (j + 1) % n_az
            faces_list += [4, b0 + j, b0 + jn, b1 + jn, b1 + j]
    b_core = 3 * n_az
    for j in range(n_az):
        jn = (j + 1) % n_az
        faces_list += [3, b_core + j, b_core + jn, idx_ptop]
        faces_list += [3, jn, j, idx_pbot]

    palm_poly = pv.PolyData(pts_collar, np.asarray(faces_list, dtype=np.int64)).triangulate()

    # 8 ISO 898-1 palm fastener cap bolts on bolt-circle radius 0.72 * r_palm (skipping +/- e_ax_perp foil chord line)
    n_bolts = 8
    r_bcd = 0.72 * r_palm
    r_bolt_head = 0.082 * r_palm
    h_bolt = 0.020 * r_sphere_m
    n_hex = 6
    hex_a = np.linspace(0.0, 2.0 * math.pi, n_hex, endpoint=False)
    ch = np.cos(hex_a)[:, None]
    sh = np.sin(hex_a)[:, None]
    bolt_dirs = ch * e_ax_perp[None, :] + sh * e_tan[None, :]

    bolt_polys: List[pv.PolyData] = [palm_poly]
    for kb in range(n_bolts):
        phi_b = (kb + 0.5) * (2.0 * math.pi / float(n_bolts))
        dir_b = math.cos(phi_b) * e_ax_perp + math.sin(phi_b) * e_tan
        z_seat = math.sqrt(max(r_out * r_out - r_bcd * r_bcd, 1.0e-12))
        c_seat = center_sp + (z_seat - 0.25 * h_bolt) * e_axis + r_bcd * dir_b
        c_cap = c_seat + h_bolt * e_axis
        b_bot = c_seat[None, :] + r_bolt_head * bolt_dirs
        b_top = c_cap[None, :] + (0.92 * r_bolt_head) * bolt_dirs
        pts_b = np.vstack([b_bot, b_top, c_cap[None, :]])
        f_b: List[int] = []
        for j in range(n_hex):
            jn = (j + 1) % n_hex
            f_b += [4, j, jn, n_hex + jn, n_hex + j]
            f_b += [3, n_hex + j, n_hex + jn, 2 * n_hex]
        bolt_polys.append(pv.PolyData(pts_b, np.asarray(f_b, dtype=np.int64)).triangulate())

    merged = bolt_polys[0]
    for bp in bolt_polys[1:]:
        merged = merged.merge(bp)
    return merged


def build_rotor_polydata(
    geom: BladeGeometry,
    *,
    offset_cfd_to_model: np.ndarray = np.zeros(3),
    pitch_preview_deg: float = 0.0,
    station_cp: Optional[np.ndarray] = None,
    station_vm_mpa: Optional[np.ndarray] = None,
    station_disp_mm: Optional[np.ndarray] = None,
    view_scale: float = 1.0,
    model_disk_cfd: Optional[np.ndarray] = None,
) -> Dict[str, pv.PolyData]:
    """Construct clean watertight PyVista PolyData meshes for all ``Z`` blades and the axisymmetric hub
    directly from ``geom`` in < 25 ms, carrying radial/chordwise engineering scalar arrays.
    """
    _to_view, _s_view, _c_mod = _make_to_view_fn(geom, offset_cfd_to_model, view_scale, model_disk_cfd)
    ns_stations = len(geom.stations)
    if ns_stations < 2:
        return {"blades": pv.PolyData(), "hub": pv.PolyData()}

    st0 = geom.stations[0]
    st_tip = geom.stations[-1]
    n_xi = len(st0.xi)
    R_full = 0.5 * float(geom.D_m)
    is_cpp = str(geom.kind).lower() == "cpp"
    sp_key_eff, _ = _resolve_effective_blade_spindle(geom, 0.0)
    r_sphere_cpp = float(geom.hub_ratio) * R_full
    # Spherical CPP hubs curve inward toward |x - x_s| = 0.58*r_sphere (r_edge ~ 0.815*r_sphere), so embed cleanly into palm
    embed_fac = 0.88 if is_cpp else 0.86
    r_hub_embed = embed_fac * r_sphere_cpp
    g_meta = geom.metadata or {}
    is_kaplan_tip = (
        bool(g_meta.get("is_kaplan_ducted"))
        or bool(g_meta.get("kaplan_duct_adapted"))
        or (float(st_tip.chord_m) / max(float(geom.D_m), 1e-9)) >= 0.14
    )

    # Build cosine-tip-clustered spanwise loft stations so elliptical tips curve smoothly without polygon kinks
    from scipy.interpolate import PchipInterpolator

    xr_src = np.array([float(s.r_over_R) for s in geom.stations], dtype=float)
    r_src = np.array([float(s.r_m) for s in geom.stations], dtype=float)
    c_src = np.array([float(s.chord_m) for s in geom.stations], dtype=float)
    t_src = np.array([float(s.t_max_m) for s in geom.stations], dtype=float)
    phi_src = np.array([float(s.phi_rad) for s in geom.stations], dtype=float)
    sk_src = np.array([float(s.skew_rad) for s in geom.stations], dtype=float)
    xm_src = np.array([float(s.rake_gen_m) + float(s.r_m) * float(s.skew_rad) * math.tan(float(s.phi_rad)) for s in geom.stations], dtype=float)

    n_loft = 26
    th_loft = np.linspace(0.0, 0.5 * math.pi, n_loft)
    xr_loft = float(xr_src[0]) + (float(xr_src[-1]) - float(xr_src[0])) * np.sin(th_loft)
    r_loft = xr_loft * R_full

    # Interpolate chord in u_tip = sqrt(max(1 - r/R, 0)) so elliptical sqrt(1 - r/R) tip closure is C1 smooth!
    u_src = np.sqrt(np.maximum(1.0 - xr_src, 0.0))[::-1]
    c_u_src = c_src[::-1]
    if not is_kaplan_tip and u_src[0] > 1e-4:
        u_ext = np.r_[0.0, u_src]
        c_ext = np.r_[0.0, c_u_src]
        c_loft = np.maximum(PchipInterpolator(u_ext, c_ext)(np.sqrt(np.maximum(1.0 - xr_loft, 0.0))), 0.004 * float(geom.D_m))
    else:
        c_loft = np.maximum(PchipInterpolator(xr_src, c_src)(xr_loft), 0.004 * float(geom.D_m))

    t_loft = np.maximum(PchipInterpolator(xr_src, t_src)(xr_loft), 0.0005 * float(geom.D_m))
    phi_loft = PchipInterpolator(xr_src, phi_src)(xr_loft)
    sk_loft = PchipInterpolator(xr_src, sk_src)(xr_loft)
    xm_loft = PchipInterpolator(xr_src, xm_src)(xr_loft)

    # Precompute all radial rings (collar + n_loft + 2 tip-closure rings) once in vectorized NumPy (< 2 ms!)
    n_ring = 2 * n_xi - 1
    n_rings_tot = n_loft + 3
    r_collar = min(r_hub_embed, float(r_loft[0]) * 0.96)
    r_tip_mid = float(r_loft[-1]) + 0.62 * max(R_full - float(r_loft[-1]), 0.002 * R_full)
    r_tip_end = R_full if is_kaplan_tip else max(R_full, float(r_loft[-1]) + 0.003 * R_full)
    dr_end = max(float(r_loft[-1] - r_loft[-2]), 1e-6)
    w_tip_ext = (r_tip_end - float(r_loft[-1])) / dr_end
    sk_end = float(sk_loft[-1]) + w_tip_ext * float(sk_loft[-1] - sk_loft[-2])
    phi_end = float(phi_loft[-1]) + w_tip_ext * float(phi_loft[-1] - phi_loft[-2])
    xm_end = float(xm_loft[-1]) + w_tip_ext * float(xm_loft[-1] - xm_loft[-2])

    c_bev = (0.992 if is_kaplan_tip else 0.64) * float(c_loft[-1])
    t_bev_v = (0.82 if is_kaplan_tip else 0.60) * float(t_loft[-1])
    c_seal = (0.975 if is_kaplan_tip else 0.24) * float(c_loft[-1])

    r_all = np.r_[r_collar, r_loft, r_tip_mid, r_tip_end]
    c_all = np.r_[c_loft[0], c_loft, c_bev, c_seal]
    if is_cpp:
        # Pitch-invariant reversible CPP inner-chord envelope so Z blades pass zero-pitch feather cleanly without clashing
        c_rev_cap = 0.94 * (2.0 * math.pi * np.maximum(r_all, r_sphere_cpp) / max(float(geom.Z), 3.0))
        c_all = np.minimum(c_all, c_rev_cap)
    t_all = np.r_[t_loft[0], t_loft, t_bev_v, 0.0]
    phi_all = np.r_[phi_loft[0], phi_loft, 0.5 * (phi_loft[-1] + phi_end), phi_end]
    sk_all = np.r_[sk_loft[0], sk_loft, 0.5 * (sk_loft[-1] + sk_end), sk_end]
    xm_all = np.r_[xm_loft[0], xm_loft, 0.5 * (xm_loft[-1] + xm_end), xm_end]
    xr_all_rings = np.r_[float(geom.hub_ratio), xr_loft, r_tip_mid / max(R_full, 1e-9), 1.0]

    xi_grid = np.asarray(st0.xi, dtype=float)
    yc_norm_src = np.vstack([np.asarray(s.y_camber, dtype=float) / max(float(s.chord_m), 1e-9) for s in geom.stations])
    yt_norm_src = np.vstack([np.asarray(s.y_thick, dtype=float) / max(float(s.t_max_m), 1e-9) for s in geom.stations])

    xr_q = np.clip(r_all / max(R_full, 1e-9), xr_src[0], xr_src[-1])
    idx_hi = np.clip(np.searchsorted(xr_src, xr_q), 1, len(xr_src) - 1)
    idx_lo = idx_hi - 1
    w_s = np.clip((xr_q - xr_src[idx_lo]) / np.maximum(xr_src[idx_hi] - xr_src[idx_lo], 1e-9), 0.0, 1.0)[:, None]
    yc_2d = ((1.0 - w_s) * yc_norm_src[idx_lo] + w_s * yc_norm_src[idx_hi]) * c_all[:, None]
    yt_2d = np.maximum((1.0 - w_s) * yt_norm_src[idx_lo] + w_s * yt_norm_src[idx_hi], 0.0) * t_all[:, None]
    dyc_2d = np.gradient(yc_2d, xi_grid, axis=1) / np.maximum(c_all[:, None], 1e-6)
    cth_2d = 1.0 / np.sqrt(1.0 + dyc_2d * dyc_2d)
    sth_2d = dyc_2d * cth_2d
    smid_2d = (xi_grid[None, :] - 0.5) * c_all[:, None]
    s_up_2d = smid_2d - yt_2d * sth_2d
    y_up_2d = yc_2d + yt_2d * cth_2d
    s_lo_2d = smid_2d + yt_2d * sth_2d
    y_lo_2d = yc_2d - yt_2d * cth_2d
    s_rings_2d = np.hstack([s_lo_2d[:, ::-1], s_up_2d[:, 1:]])
    y_rings_2d = np.hstack([y_lo_2d[:, ::-1], y_up_2d[:, 1:]])

    sp_c = np.sin(phi_all)[:, None]
    cp_c = np.cos(phi_all)[:, None]
    x_loc_2d = xm_all[:, None] + s_rings_2d * sp_c - y_rings_2d * cp_c
    arc_u_2d = s_rings_2d * cp_c + y_rings_2d * sp_c
    eps_h = hand_sign(geom.hand)
    tot_pitch = float(geom.spindle.pitch_offset_deg) + float(pitch_preview_deg)

    ir_idx, jr_idx = np.meshgrid(np.arange(n_rings_tot - 1, dtype=np.int64), np.arange(n_ring - 1, dtype=np.int64), indexing="ij")
    p00_v = (ir_idx * n_ring + jr_idx).ravel()
    faces_arr = np.column_stack([np.full_like(p00_v, 4), p00_v, p00_v + 1, p00_v + n_ring + 1, p00_v + n_ring]).ravel()
    r_vals = np.repeat(xr_all_rings, n_ring)
    t_vals = (2000.0 * np.hstack([yt_2d[:, ::-1], yt_2d[:, 1:]])).ravel()
    cp_vals = np.repeat(np.interp(xr_all_rings, xr_src, np.asarray(station_cp, dtype=float)), n_ring) if (station_cp is not None and len(station_cp) == ns_stations) else None
    if station_vm_mpa is not None and len(station_vm_mpa) == ns_stations:
        vm_r = np.interp(xr_all_rings, xr_src, np.asarray(station_vm_mpa, dtype=float))
        vm_r[-1] = 0.0
        vm_vals = np.repeat(vm_r, n_ring)
    else:
        vm_vals = None
    dp_vals = np.repeat(np.interp(xr_all_rings, xr_src, np.asarray(station_disp_mm, dtype=float)), n_ring) if (station_disp_mm is not None and len(station_disp_mm) == ns_stations) else None

    thetas = blade_angles(geom.Z, hand=geom.hand, theta0=0.0)
    blade_meshes: List[pv.PolyData] = []
    for th_b in thetas:
        sp_eff, th_sp = _resolve_effective_blade_spindle(geom, float(th_b))
        th_2d = float(th_b) - eps_h * (sk_all[:, None] + arc_u_2d / np.maximum(r_all[:, None], 1e-9))
        pts_cfd = cylindrical_to_cfd(x_loc_2d, r_all[:, None], th_2d, disk_center=geom.disk_center_cfd_m).reshape(-1, 3)
        if abs(tot_pitch) > 1e-9:
            pts_cfd = rotate_points_spindle(
                pts_cfd, tot_pitch, sp_eff,
                hand=geom.hand, disk_center=geom.disk_center_cfd_m, blade_theta_rad=th_sp,
            )
        poly_b = pv.PolyData(_to_view(pts_cfd), faces_arr.copy(), deep=False).triangulate()
        poly_b.point_data["r / R"] = r_vals
        poly_b.point_data["Thickness [mm]"] = t_vals
        if cp_vals is not None:
            poly_b.point_data["Surface Cp"] = cp_vals
        if vm_vals is not None:
            poly_b.point_data["von Mises [MPa]"] = vm_vals
        if dp_vals is not None:
            poly_b.point_data["Elastic disp [mm]"] = dp_vals

        if is_cpp:
            palm_cfd = _build_cpp_palm_collar_cfd(
                geom,
                sp_eff,
                th_sp,
                r_sphere_m=r_sphere_cpp,
                root_chord_m=float(st0.chord_m),
            )
            pts_palm = np.asarray(palm_cfd.points, dtype=float)
            if abs(tot_pitch) > 1e-9:
                pts_palm = rotate_points_spindle(
                    pts_palm, tot_pitch, sp_eff,
                    hand=geom.hand, disk_center=geom.disk_center_cfd_m, blade_theta_rad=th_sp,
                )
            palm_view = pv.PolyData(_to_view(pts_palm), palm_cfd.faces.copy(), deep=False)
            np_p = int(palm_view.n_points)
            palm_view.point_data["r / R"] = np.full(np_p, float(geom.hub_ratio), dtype=float)
            palm_view.point_data["Thickness [mm]"] = np.full(np_p, float(st0.t_max_m) * 1000.0, dtype=float)
            if cp_vals is not None:
                palm_view.point_data["Surface Cp"] = np.full(np_p, float(cp_vals[0]), dtype=float)
            if vm_vals is not None:
                palm_view.point_data["von Mises [MPa]"] = np.full(np_p, float(vm_vals[0]) * 0.82, dtype=float)
            if dp_vals is not None:
                palm_view.point_data["Elastic disp [mm]"] = np.zeros(np_p, dtype=float)
            poly_b = poly_b.merge(palm_view)

        blade_meshes.append(poly_b)

    blades_all = blade_meshes[0]
    for bm in blade_meshes[1:]:
        blades_all = blades_all.merge(bm)

    # Closed watertight axisymmetric/cheeked bronze hub bossing + parametric aft fairwater / boss cap
    nt_hub = 64
    th_h = np.linspace(0.0, 2.0 * math.pi, nt_hub, endpoint=False)
    hub_meta = g_meta.get("hub") if isinstance(g_meta.get("hub"), dict) else {}
    raw_hs = str(
        getattr(geom, "hub_shape", None)
        or hub_meta.get("hub_shape")
        or g_meta.get("hub_shape")
        or ""
    ).strip().lower()
    raw_cs = str(
        getattr(geom, "boss_cap_shape", None)
        or hub_meta.get("boss_cap_shape")
        or g_meta.get("boss_cap_shape")
        or ""
    ).strip().lower()
    hs_eff = normalize_hub_shape(
        "spherical_barrel_cpp" if (is_cpp and raw_hs in ("", "conical_tapered")) else raw_hs,
        "spherical_barrel_cpp" if is_cpp else "conical_tapered",
    )
    cs_eff = normalize_boss_cap_shape(
        "truncated_vortex_damping" if (is_cpp and raw_cs in ("", "ogive_dome")) else raw_cs,
        "truncated_vortex_damping" if is_cpp else "ogive_dome",
    )
    has_nondefault_parametric_hub = (
        (not is_cpp and (hs_eff != "conical_tapered" or cs_eff != "ogive_dome"))
        or (is_cpp and (hs_eff != "spherical_barrel_cpp" or cs_eff != "truncated_vortex_damping"))
    )

    if has_nondefault_parametric_hub:
        c_root_ax = abs(float(st0.chord_m) * math.sin(float(st0.phi_rad)))
        p_hp = build_parametric_hub_profile(
            geom.D_m,
            hub_ratio=float(geom.hub_ratio),
            hub_shape=hs_eff,
            boss_cap_shape=cs_eff,
            root_chord_axial_m=c_root_ax,
            spindle=sp_key_eff,
            Z=int(geom.Z),
            n_pts=73,
        )
        hx_core = np.asarray(p_hp.x_m, dtype=float)
        hr_core = np.asarray(p_hp.r_m, dtype=float)
    elif is_cpp:
        cpp_hp = build_spherical_cpp_hub(geom.D_m, hub_ratio=float(geom.hub_ratio), spindle=sp_key_eff, n_pts=73)
        hx_core = np.asarray(cpp_hp.x_m, dtype=float)
        hr_core = np.asarray(cpp_hp.r_m, dtype=float)
    else:
        hx_core = np.asarray(geom.hub_x_m, dtype=float)
        hr_core = np.asarray(geom.hub_r_m, dtype=float)

    hx = np.concatenate([[float(hx_core[0])], hx_core, [float(hx_core[-1])]])
    hr = np.concatenate([[0.0], hr_core, [0.0]])
    XH, THH = np.meshgrid(hx, th_h, indexing="ij")
    RH, _ = np.meshgrid(hr, th_h, indexing="ij")

    # Carve Z smooth recessed circular palm seating islands on spherical / barrel-cheeked CPP hubs
    if hs_eff == "spherical_barrel_cpp":
        x_sp_v = float(sp_key_eff.x_spindle_m)
        r_sph_v = max(float(geom.hub_ratio) * R_full, 1.0e-5)
        r_palm_v = min(0.46 * r_sph_v, 0.84 * r_sph_v * math.sin(math.pi / max(float(geom.Z), 3.0)))
        s_flat = math.sqrt(max(r_sph_v * r_sph_v - r_palm_v * r_palm_v, (0.64 * r_sph_v) ** 2)) - 0.018 * r_sph_v
        interior_rows = slice(1, len(hx) - 1)
        xh_in = XH[interior_rows] - x_sp_v
        rh_in = RH[interior_rows]
        th_in = THH[interior_rows]
        yh_in = rh_in * np.sin(th_in)
        zh_in = rh_in * np.cos(th_in)
        tilt_r = math.radians(float(sp_key_eff.tilt_deg))
        for th_b in thetas:
            _, th_sp_b = _resolve_effective_blade_spindle(geom, float(th_b))
            kx = math.sin(tilt_r)
            ky = math.cos(tilt_r) * math.sin(th_sp_b)
            kz = math.cos(tilt_r) * math.cos(th_sp_b)
            s_proj = xh_in * kx + yh_in * ky + zh_in * kz
            dx_p = xh_in - s_proj * kx
            dy_p = yh_in - s_proj * ky
            dz_p = zh_in - s_proj * kz
            rho_p = np.sqrt(dx_p * dx_p + dy_p * dy_p + dz_p * dz_p)
            in_pocket = (s_proj > s_flat) & (rho_p < 1.03 * r_palm_v)
            if np.any(in_pocket):
                # Smooth bevel rim into machined flat circular palm recess
                w_bevel = np.clip((1.03 * r_palm_v - rho_p) / max(0.08 * r_palm_v, 1.0e-6), 0.0, 1.0)
                w_smooth = w_bevel * w_bevel * (3.0 - 2.0 * w_bevel)
                s_new = np.where(in_pocket, s_proj - w_smooth * np.maximum(s_proj - s_flat, 0.0), s_proj)
                yh_new = dy_p + s_new * ky
                zh_new = dz_p + s_new * kz
                rh_in = np.maximum(np.hypot(yh_new, zh_new), 0.55 * r_sph_v)
                yh_in = rh_in * np.sin(th_in)
                zh_in = rh_in * np.cos(th_in)
        RH[interior_rows] = rh_in

    pts_h_cfd = cylindrical_to_cfd(XH, RH, THH, disk_center=geom.disk_center_cfd_m).reshape(-1, 3)
    pts_h = _to_view(pts_h_cfd)
    h_faces: List[int] = []
    nh = len(hx)
    for i in range(nh - 1):
        for j in range(nt_hub):
            j2 = (j + 1) % nt_hub
            h_faces += [4, i * nt_hub + j, i * nt_hub + j2, (i + 1) * nt_hub + j2, (i + 1) * nt_hub + j]
    hub_poly = pv.PolyData(pts_h, np.asarray(h_faces, dtype=np.int64), deep=True)
    return {"blades": blades_all, "hub": hub_poly}


def _interp_periodic_theta(
    theta_grid: np.ndarray,
    arr_2d: np.ndarray,
    theta_query_rad: float,
) -> np.ndarray:
    """Periodic 1D interpolation along ``theta_grid in [0, 2*pi)`` for ``arr_2d (nt, nr)``."""
    th_q = float(theta_query_rad) % (2.0 * math.pi)
    th_ext = np.r_[theta_grid, 2.0 * math.pi]
    arr_ext = np.vstack([arr_2d, arr_2d[0:1, :]])
    idx_hi = int(np.clip(np.searchsorted(th_ext, th_q), 1, len(th_ext) - 1))
    idx_lo = idx_hi - 1
    span = max(float(th_ext[idx_hi] - th_ext[idx_lo]), 1e-12)
    w = float(np.clip((th_q - float(th_ext[idx_lo])) / span, 0.0, 1.0))
    return (1.0 - w) * arr_ext[idx_lo] + w * arr_ext[idx_hi]


def _build_3d_vapor_cushion_for_blade(
    geom: BladeGeometry,
    theta_b: float,
    pitch_preview_deg: float,
    delta_st_mm: np.ndarray,
    xi_det_st: np.ndarray,
    xi_close_st: np.ndarray,
    to_view_fn,
    *,
    min_delta_mm: float = 0.08,
) -> Optional[pv.PolyData]:
    """Construct smooth 3D lofted vapor cushion ``pv.PolyData`` sitting just above the suction surface
    (``y_upper + delta_cav * sin(pi * u_chord)``) wherever ``delta_cav > min_delta_mm``.
    """
    sts = geom.stations
    n_st = len(sts)
    if n_st < 2 or float(np.max(delta_st_mm)) <= min_delta_mm:
        return None

    active = delta_st_mm > min_delta_mm
    if not np.any(active):
        return None

    # Expand active mask by 1 station inward & outward so vapor patches taper smoothly to zero thickness
    padded = active.copy()
    padded[:-1] |= active[1:]
    padded[1:] |= active[:-1]
    idx_active = np.nonzero(padded)[0]
    if len(idx_active) < 2:
        i0 = int(idx_active[0])
        idx_active = np.array([max(0, i0 - 1), min(n_st - 1, i0 + 1)], dtype=int)
        if idx_active[0] == idx_active[1]:
            return None

    # Split into contiguous radial spans
    splits = np.where(np.diff(idx_active) > 1)[0] + 1
    bands = np.split(idx_active, splits)

    n_u = 18
    u_chord = np.linspace(0.0, 1.0, n_u)
    sin_arch = np.sin(math.pi * u_chord)
    standoff_m = 1.4e-4 * float(geom.D_m)
    tot_pitch = float(geom.spindle.pitch_offset_deg) + float(pitch_preview_deg)
    sp_eff_cav, th_sp_cav = _resolve_effective_blade_spindle(geom, float(theta_b))

    band_meshes: List[pv.PolyData] = []
    for band in bands:
        if len(band) < 2:
            continue
        rings_view: List[np.ndarray] = []
        ring_deltas: List[np.ndarray] = []
        n_ring = 2 * n_u - 2

        for idx_pos, ist in enumerate(band):
            st = sts[int(ist)]
            d_mm = float(delta_st_mm[ist]) if active[ist] else 0.0
            if idx_pos in (0, len(band) - 1) and not active[ist]:
                d_mm = 0.0
            det_i = float(np.clip(xi_det_st[ist], 0.005, 0.85))
            cls_i = float(np.clip(max(xi_close_st[ist], det_i + 0.08), det_i + 0.06, 0.985))
            xi_c = det_i + u_chord * (cls_i - det_i)

            s_up = np.interp(xi_c, st.xi, st.s_upper)
            y_up = np.interp(xi_c, st.xi, st.y_upper)

            # Visual thickness boost floor so thin physical 0.1-1.5 mm vapor sheets remain clearly visible at ship scale
            d_vis_m = (d_mm * 1.0e-3) + (0.0022 * float(geom.D_m) * min(d_mm / 0.8, 1.0) if d_mm > 0.0 else 0.0)
            y_top = y_up + standoff_m + d_vis_m * sin_arch
            y_bot = y_up + 0.35 * standoff_m

            # Closed chordwise cushion loop: bot[::-1] (TE -> LE) + top[1:-1] (LE+1 -> TE-1)
            s_loop = np.concatenate([s_up[::-1], s_up[1:-1]])
            y_loop = np.concatenate([y_bot[::-1], y_top[1:-1]])

            pts_cfd = section_to_3d_cylindrical(
                s_loop, y_loop,
                r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad, rake_gen_m=st.rake_gen_m,
                hand=geom.hand, theta_blade_rad=float(theta_b), disk_center=geom.disk_center_cfd_m,
            )
            if abs(tot_pitch) > 1e-9:
                pts_cfd = rotate_points_spindle(
                    pts_cfd, tot_pitch, sp_eff_cav,
                    hand=geom.hand, disk_center=geom.disk_center_cfd_m, blade_theta_rad=th_sp_cav,
                )
            rings_view.append(to_view_fn(pts_cfd))
            d_loop = np.concatenate([np.zeros(n_u), d_mm * sin_arch[1:-1]])
            ring_deltas.append(d_loop)

        ns_b = len(rings_view)
        in_cap = rings_view[0].mean(axis=0, keepdims=True)
        out_cap = rings_view[-1].mean(axis=0, keepdims=True)
        pts_all = np.vstack(rings_view + [in_cap, out_cap])
        in_idx = ns_b * n_ring
        out_idx = ns_b * n_ring + 1

        faces: List[int] = []
        for i in range(ns_b - 1):
            for j in range(n_ring):
                j2 = (j + 1) % n_ring
                p00 = i * n_ring + j
                p01 = i * n_ring + j2
                p11 = (i + 1) * n_ring + j2
                p10 = (i + 1) * n_ring + j
                faces += [4, p00, p01, p11, p10]
        for j in range(n_ring):
            j2 = (j + 1) % n_ring
            faces += [3, j2, j, in_idx]
            base_o = (ns_b - 1) * n_ring
            faces += [3, base_o + j, base_o + j2, out_idx]

        poly = pv.PolyData(pts_all, np.asarray(faces, dtype=np.int64)).triangulate()
        poly.point_data["Cavity Thickness [mm]"] = np.concatenate(ring_deltas + [np.array([0.0, 0.0])])
        band_meshes.append(poly)

    if not band_meshes:
        return None
    out = band_meshes[0]
    for bm in band_meshes[1:]:
        out = out.merge(bm)
    return out


def build_blade_physics_overlays(
    geom: BladeGeometry,
    *,
    offset_cfd_to_model: np.ndarray = np.zeros(3),
    pitch_preview_deg: float = 0.0,
    view_scale: float = 1.0,
    model_disk_cfd: Optional[np.ndarray] = None,
    cavitation_urn: Optional[Dict[str, Any]] = None,
    bem_steady: Optional[Dict[str, Any]] = None,
    station_cp: Optional[np.ndarray] = None,
    nozzle_spec=None,
    esd_spec=None,
    rudder_spec=None,
    helm_preview_deg: Optional[float] = None,
    show_cavity_3d: bool = True,
    show_vortices_3d: bool = True,
    show_nozzle_esd_3d: bool = True,
    include_wake_peak_envelope: bool = True,
) -> Dict[str, pv.PolyData]:
    """Construct 3D PyVista ``PolyData`` overlays for sheet-cavity vapor cushions, contracting helical tip/hub
    vortex tubes, Kort nozzle + PBCF / Pre-Swirl Stator appendages, and live-steerable Rudder / Kort Nozzle.
    """
    out: Dict[str, pv.PolyData] = {
        "cavity": pv.PolyData(),
        "tip_vortices": pv.PolyData(),
        "hub_vortex": pv.PolyData(),
        "nozzle": pv.PolyData(),
        "nozzle_edges": pv.PolyData(),
        "pbcf": pv.PolyData(),
        "pss": pv.PolyData(),
        "rudder": pv.PolyData(),
        "rudder_stock": pv.PolyData(),
    }
    if geom is None or len(geom.stations) < 2:
        return out

    g_meta_ov = geom.metadata or {}
    hub_meta_ov = g_meta_ov.get("hub") if isinstance(g_meta_ov.get("hub"), dict) else {}
    cap_shape_ov = str(
        getattr(geom, "boss_cap_shape", None)
        or hub_meta_ov.get("boss_cap_shape")
        or g_meta_ov.get("boss_cap_shape")
        or ""
    ).strip().lower()
    if cap_shape_ov == "pbcf_finned":
        if esd_spec is None:
            esd_spec = ESDSpec(pbcf_enabled=True)
        elif not bool(getattr(esd_spec, "pbcf_enabled", False)):
            esd_spec = ESDSpec(
                pbcf_enabled=True,
                pbcf_fin_radius_over_R=float(getattr(esd_spec, "pbcf_fin_radius_over_R", 0.32)),
                pss_enabled=bool(getattr(esd_spec, "pss_enabled", False)),
                pss_n_blades=int(getattr(esd_spec, "pss_n_blades", 4)),
                pss_axial_offset_over_D=float(getattr(esd_spec, "pss_axial_offset_over_D", 0.32)),
                pss_swirl_gain=float(getattr(esd_spec, "pss_swirl_gain", 1.0)),
            )

    _to_view, s_view, c_mod = _make_to_view_fn(geom, offset_cfd_to_model, view_scale, model_disk_cfd)
    D = float(geom.D_m)
    R = 0.5 * D
    eps = hand_sign(geom.hand)
    thetas = blade_angles(geom.Z, hand=geom.hand, theta0=0.0)
    st_xr = np.array([float(s.r_over_R) for s in geom.stations], dtype=float)
    tot_pitch = float(geom.spindle.pitch_offset_deg) + float(pitch_preview_deg)

    # ------------------------------------------------------------------
    # 1. 3D Sheet-Cavity Vapor Cushions (show_cavity_3d)
    # ------------------------------------------------------------------
    if show_cavity_3d:
        has_cav_dict = bool(cavitation_urn and cavitation_urn.get("sheet_cavity_bem"))
        if has_cav_dict:
            th_grid, xr_grid, delta_2d_mm, det_2d, cls_2d = extract_azimuthal_cavity_grid_mm(
                cavitation_urn, None, geom, side="back",
            )
        elif station_cp is not None and len(station_cp) == len(geom.stations):
            th_grid = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
            xr_grid = st_xr.copy()
            cp_arr = np.asarray(station_cp, dtype=float)
            # Only synthesize vapor where -Cp_min exceeds realistic operating cavitation number (~1.35)
            exc_st = np.maximum(-cp_arr - 1.35, 0.0)
            wake_env = np.exp(-0.5 * (np.sin(0.5 * th_grid) / 0.28) ** 2)
            ch_arr = np.array([float(s.chord_m) for s in geom.stations], dtype=float)
            delta_2d_mm = 1000.0 * 0.018 * exc_st[None, :] * ch_arr[None, :] * wake_env[:, None]
            det_2d = np.where(delta_2d_mm > 0.08, 0.02, 0.0)
            cls_2d = np.where(delta_2d_mm > 0.08, np.clip(0.10 + 0.32 * exc_st[None, :], 0.10, 0.68), 0.0)
        else:
            th_grid = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
            xr_grid = st_xr.copy()
            delta_2d_mm = np.zeros((12, len(st_xr)), dtype=float)
            det_2d = np.zeros_like(delta_2d_mm)
            cls_2d = np.zeros_like(delta_2d_mm)

        global_peak_mm = float(np.max(delta_2d_mm)) if delta_2d_mm.size else 0.0
        if global_peak_mm > 0.08:
            it_peak_per_r = np.argmax(delta_2d_mm, axis=0)
            peak_env_r = np.max(delta_2d_mm, axis=0)
            peak_det_r = det_2d[it_peak_per_r, np.arange(len(xr_grid))]
            peak_cls_r = cls_2d[it_peak_per_r, np.arange(len(xr_grid))]

            cav_parts: List[pv.PolyData] = []
            for kb, th_b in enumerate(thetas):
                th_rot_q = (eps * float(th_b)) % (2.0 * math.pi)
                d_r = _interp_periodic_theta(th_grid, delta_2d_mm, th_rot_q)
                det_r = _interp_periodic_theta(th_grid, det_2d, th_rot_q)
                cls_r = _interp_periodic_theta(th_grid, cls_2d, th_rot_q)

                # Showcase peak 12-o'clock wake-shadow vapor envelope on top-most blade (kb == 0) when any blade cavitates
                if include_wake_peak_envelope and kb == 0 and float(np.max(d_r)) < 0.85 * global_peak_mm:
                    use_env = peak_env_r > d_r
                    d_r = np.where(use_env, peak_env_r, d_r)
                    det_r = np.where(use_env, peak_det_r, det_r)
                    cls_r = np.where(use_env, peak_cls_r, cls_r)

                d_st = np.interp(st_xr, xr_grid, d_r)
                det_st = np.interp(st_xr, xr_grid, det_r)
                cls_st = np.interp(st_xr, xr_grid, cls_r)
                c_poly = _build_3d_vapor_cushion_for_blade(
                    geom, float(th_b), pitch_preview_deg, d_st, det_st, cls_st, _to_view, min_delta_mm=0.08,
                )
                if c_poly is not None and c_poly.n_points > 0:
                    cav_parts.append(c_poly)

            if cav_parts:
                cav_merged = cav_parts[0]
                for cp_m in cav_parts[1:]:
                    cav_merged = cav_merged.merge(cp_m)
                out["cavity"] = cav_merged

    # ------------------------------------------------------------------
    # 2. 3D Helical Tip-Vortex & Hub-Vortex Filaments (show_vortices_3d)
    # ------------------------------------------------------------------
    if show_vortices_3d:
        kt_val = float((bem_steady or {}).get("KT") or 0.22)
        j_val = float((bem_steady or {}).get("J") or max(0.68 * geom.pitch_07_over_D, 0.38))
        c_th = float(np.clip((8.0 * max(kt_val, 0.02)) / (math.pi * max(j_val, 0.12) ** 2), 0.05, 8.0))
        a_ind = 0.5 * (math.sqrt(1.0 + c_th) - 1.0)
        has_noz_vort = bool(nozzle_spec is not None and getattr(nozzle_spec, "enabled", False))
        slip_ratio = 0.985 if has_noz_vort else math.sqrt((1.0 + a_ind) / (1.0 + 2.0 * a_ind))

        st_tip = min(geom.stations, key=lambda s: abs(float(s.r_over_R) - 0.992))
        p_wake_m = float(np.clip(0.45 * float(st_tip.pitch_m) + 0.55 * j_val * D * (1.0 + a_ind), 0.52 * D, 1.45 * D))
        # ~1.5 helical turns over 1.4 D downstream (+x)
        x_span_tip = 1.40 * D
        dpsi_tot = 2.0 * math.pi * float(np.clip(x_span_tip / max(p_wake_m, 1e-6), 1.35, 1.75))
        tau = np.linspace(0.0, 1.0, 96)
        dx_arr = x_span_tip * tau
        r_core_tip = max((0.0040 if has_noz_vort else 0.0075) * D, 1.0e-3) / s_view

        tip_tubes: List[pv.PolyData] = []
        s_te = float(st_tip.s_upper[-1])
        y_te = 0.5 * float(st_tip.y_upper[-1] + st_tip.y_lower[-1])
        r_tip_start = min(float(st_tip.r_m), 0.992 * R)

        for th_b in thetas:
            sp_eff_tv, th_sp_tv = _resolve_effective_blade_spindle(geom, float(th_b))
            pt_te = section_to_3d_cylindrical(
                np.array([s_te]), np.array([y_te]),
                r=r_tip_start, phi_rad=st_tip.phi_rad, skew_rad=st_tip.skew_rad, rake_gen_m=st_tip.rake_gen_m,
                hand=geom.hand, theta_blade_rad=float(th_b), disk_center=geom.disk_center_cfd_m,
            )
            if abs(tot_pitch) > 1e-9:
                pt_te = rotate_points_spindle(
                    pt_te, tot_pitch, sp_eff_tv,
                    hand=geom.hand, disk_center=geom.disk_center_cfd_m, blade_theta_rad=th_sp_tv,
                )
            x0_te, r0_te, th0_te = cfd_to_cylindrical(pt_te[0], disk_center=geom.disk_center_cfd_m)
            r_trace = float(r0_te) * (slip_ratio + (1.0 - slip_ratio) * np.exp(-dx_arr / (0.42 * max(D, 1e-6))))
            th_trace = float(th0_te) - eps * dpsi_tot * tau
            pts_helix_cfd = cylindrical_to_cfd(float(x0_te) + dx_arr, r_trace, th_trace, disk_center=geom.disk_center_cfd_m)
            pts_helix_view = _to_view(pts_helix_cfd)
            spline_t = pv.Spline(pts_helix_view, n_points=96)
            tip_tubes.append(spline_t.tube(radius=r_core_tip, n_sides=14).triangulate())

        if tip_tubes:
            tv_merged = tip_tubes[0]
            for tt in tip_tubes[1:]:
                tv_merged = tv_merged.merge(tt)
            out["tip_vortices"] = tv_merged

        # Central Hub-Vortex Filament (shrinking radius & opacity by 65% when PBCF is enabled!)
        pbcf_on = bool(esd_spec is not None and getattr(esd_spec, "pbcf_enabled", False))
        pbcf_scale = 0.35 if pbcf_on else 1.0  # 65% reduction when PBCF is active
        x_hub_aft = float(np.max(geom.hub_x_m)) if len(geom.hub_x_m) else 0.12 * D
        tau_h = np.linspace(0.0, 1.0, 72)
        xh_trace = x_hub_aft + (1.20 * D) * tau_h
        rh_wobble = (0.0075 * D * pbcf_scale) * np.sin(0.5 * math.pi * np.minimum(tau_h * 4.0, 1.0)) * (1.0 - 0.45 * tau_h)
        th_wobble = -eps * (2.0 * math.pi * 2.0) * tau_h
        pts_hv_cfd = cylindrical_to_cfd(xh_trace, rh_wobble, th_wobble, disk_center=geom.disk_center_cfd_m)
        pts_hv_view = _to_view(pts_hv_cfd)

        r_hub_core = (max(0.022 * D, 3.0e-3) / s_view) * pbcf_scale
        hub_opacity = 0.68 * pbcf_scale
        hv_poly = pv.Spline(pts_hv_view, n_points=72).tube(radius=r_hub_core, n_sides=14).triangulate()
        hv_poly.field_data["tube_radius_view"] = np.array([r_hub_core], dtype=float)
        hv_poly.field_data["recommended_opacity"] = np.array([hub_opacity], dtype=float)
        hv_poly.field_data["pbcf_attenuated"] = np.array([1 if pbcf_on else 0], dtype=int)
        out["hub_vortex"] = hv_poly

    # ------------------------------------------------------------------
    # 3. 3D Kort Nozzle Ring, PBCF & Pre-Swirl Stator (show_nozzle_esd_3d)
    # ------------------------------------------------------------------
    has_noz = bool(nozzle_spec is not None and getattr(nozzle_spec, "enabled", False))
    has_esd = bool(
        esd_spec is not None and (getattr(esd_spec, "pbcf_enabled", False) or getattr(esd_spec, "pss_enabled", False))
    )
    if show_nozzle_esd_3d and (has_noz or has_esd):
        try:
            from hullres.blade.nozzle_esd import build_nozzle_and_esd_polydata

            app_m = build_nozzle_and_esd_polydata(
                geom,
                nozzle_spec if nozzle_spec is not None else NozzleSpec(enabled=False),
                esd_spec if esd_spec is not None else ESDSpec(),
                offset_cfd_to_model=offset_cfd_to_model,
                view_scale=s_view,
                model_disk_cfd=c_mod,
            )
            if app_m.get("nozzle") is not None and app_m["nozzle"].n_points > 0:
                out["nozzle"] = app_m["nozzle"]
                try:
                    out["nozzle_edges"] = app_m["nozzle"].extract_feature_edges(
                        boundary_edges=True,
                        feature_edges=True,
                        manifold_edges=False,
                        non_manifold_edges=False,
                        feature_angle=26.0,
                    )
                except Exception:
                    out["nozzle_edges"] = pv.PolyData()
            for nk in ("nozzle_cutaway", "nozzle_throat", "nozzle_throat_cutaway", "nozzle_struts", "pbcf", "pss"):
                if app_m.get(nk) is not None and app_m[nk].n_points > 0:
                    out[nk] = app_m[nk]
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 4. 3D Rudder / Costa Bulb / Steerable Kort Nozzle Helm Rotation
    # ------------------------------------------------------------------
    has_rudder = bool(rudder_spec is not None and getattr(rudder_spec, "enabled", False))
    if show_nozzle_esd_3d and has_rudder:
        try:
            from hullres.blade.rudder import build_rudder_polydata, rotate_polydata_helm_cfd

            eff_helm = (
                float(helm_preview_deg)
                if helm_preview_deg is not None
                else float(getattr(rudder_spec, "helm_preview_deg", 0.0) or 0.0)
            )
            rud_m = build_rudder_polydata(
                geom,
                rudder_spec,
                nozzle_spec=nozzle_spec,
                helm_deg=eff_helm,
                offset_cfd_to_model=offset_cfd_to_model,
                view_scale=s_view,
                model_disk_cfd=c_mod,
            )
            if rud_m.get("rudder") is not None and rud_m["rudder"].n_points > 0:
                out["rudder"] = rud_m["rudder"]
            if rud_m.get("rudder_stock") is not None and rud_m["rudder_stock"].n_points > 0:
                out["rudder_stock"] = rud_m["rudder_stock"]

            # If Steerable Kort Nozzle is active, pivot the entire annular shroud & throat wear-ring by eff_helm!
            if str(getattr(rudder_spec, "mode", "none")).strip().lower() == "steerable_nozzle" and abs(eff_helm) > 1e-6:
                for nk_rot in ("nozzle", "nozzle_cutaway", "nozzle_throat", "nozzle_throat_cutaway", "nozzle_edges"):
                    if out.get(nk_rot) is not None and out[nk_rot].n_points > 0:
                        out[nk_rot] = rotate_polydata_helm_cfd(
                            out[nk_rot],
                            geom,
                            eff_helm,
                            offset_cfd_to_model=offset_cfd_to_model,
                            view_scale=s_view,
                            model_disk_cfd=c_mod,
                        )
        except Exception:
            pass

    return out


class BladeActorsMixin:
    """Viewport mixin rendering the 3D first-principles propeller rotor & hydrodynamic overlays in the stern aperture."""

    def _add_physics_overlay_actors(
        self,
        overlays: Dict[str, pv.PolyData],
        *,
        suffix: str = "",
    ) -> None:
        if overlays["cavity"].n_points > 0:
            ac = self.plotter.add_mesh(
                overlays["cavity"],
                color=CAVITY_VAPOR_HEX,
                opacity=0.78,
                specular=0.85,
                specular_power=36,
                smooth_shading=True,
                name=f"designed_prop_cavity{suffix}",
                render=False,
                pickable=False,
            )
            self._blade_rotor_actors.append(ac)

        if overlays["tip_vortices"].n_points > 0:
            atv = self.plotter.add_mesh(
                overlays["tip_vortices"],
                color=VORTEX_TUBE_HEX,
                opacity=0.68,
                specular=0.60,
                smooth_shading=True,
                name=f"designed_prop_tip_vortices{suffix}",
                render=False,
                pickable=False,
            )
            self._blade_rotor_actors.append(atv)

        if overlays["hub_vortex"].n_points > 0:
            hv_op_arr = overlays["hub_vortex"].field_data.get("recommended_opacity")
            hv_op = float(hv_op_arr[0]) if hv_op_arr is not None and len(hv_op_arr) else 0.68
            ahv = self.plotter.add_mesh(
                overlays["hub_vortex"],
                color=VORTEX_TUBE_HEX,
                opacity=hv_op,
                specular=0.60,
                smooth_shading=True,
                name=f"designed_prop_hub_vortex{suffix}",
                render=False,
                pickable=False,
            )
            self._blade_rotor_actors.append(ahv)

        if overlays["nozzle"].n_points > 0:
            an = self.plotter.add_mesh(
                overlays["nozzle"],
                color=NOZZLE_HEX,
                opacity=0.84,
                metallic=0.38,
                roughness=0.32,
                smooth_shading=True,
                name=f"designed_prop_nozzle{suffix}",
                render=False,
                pickable=False,
            )
            self._blade_rotor_actors.append(an)

        if overlays["nozzle_edges"].n_points > 0:
            ane = self.plotter.add_mesh(
                overlays["nozzle_edges"],
                color=NOZZLE_EDGE_HEX,
                opacity=0.65,
                line_width=1.4,
                name=f"designed_prop_nozzle_edges{suffix}",
                render=False,
                pickable=False,
            )
            self._blade_rotor_actors.append(ane)

        if overlays["pbcf"].n_points > 0:
            apf = self.plotter.add_mesh(
                overlays["pbcf"],
                color=BRONZE_HEX,
                metallic=0.45,
                roughness=0.32,
                smooth_shading=True,
                name=f"designed_prop_pbcf{suffix}",
                render=False,
                pickable=False,
            )
            self._blade_rotor_actors.append(apf)

        if overlays["pss"].n_points > 0:
            aps = self.plotter.add_mesh(
                overlays["pss"],
                color=PSS_HEX,
                metallic=0.30,
                roughness=0.40,
                smooth_shading=True,
                name=f"designed_prop_pss{suffix}",
                render=False,
                pickable=False,
            )
            self._blade_rotor_actors.append(aps)

    def show_designed_propeller(
        self,
        geom: BladeGeometry,
        offset: np.ndarray,
        *,
        scalar_mode: str = "Solid bronze",
        pitch_preview_deg: float = 0.0,
        vtp_path: Optional[Path] = None,
        station_cp: Optional[np.ndarray] = None,
        station_vm_mpa: Optional[np.ndarray] = None,
        station_disp_mm: Optional[np.ndarray] = None,
        twin_mirror_y: bool = False,
        n_propellers: Optional[int] = None,
        shaft_positions_cfd: Optional[List[Any]] = None,
        view_scale: float = 1.0,
        model_disk_cfd: Optional[np.ndarray] = None,
        nozzle_spec=None,
        esd_spec=None,
        cavitation_urn: Optional[Dict[str, Any]] = None,
        bem_steady: Optional[Dict[str, Any]] = None,
        show_cavity_3d: bool = True,
        show_vortices_3d: bool = True,
        show_nozzle_esd_3d: bool = True,
    ) -> None:
        """Display the 3D propeller blades + hub bossing + optional 3D sheet-cavity vapor, helical vortices,
        and Kort nozzle & ESDs in the main viewport across 1..4 shafts.
        """
        self.clear_designed_propeller(render=False)
        if geom is None or not geom.stations:
            return
        _tv0, s_view, c_mod = _make_to_view_fn(geom, offset, view_scale, model_disk_cfd)
        n_eff = int(n_propellers) if n_propellers is not None else (2 if twin_mirror_y else 1)
        shafts = resolve_multi_shaft_positions_cfd(
            c_mod,
            float(geom.D_m) / s_view,
            n_propellers=n_eff,
            explicit_positions_cfd=shaft_positions_cfd,
        )

        self._blade_rotor_actors = []
        geom_mirrored = None
        for idx_sh, sh in enumerate(shafts):
            c_sh = sh["cfd"]
            suf = str(sh["suffix"])
            if sh["mirror_chirality"]:
                if geom_mirrored is None:
                    from hullres.blade.cad import build_mirrored_twin_geometry

                    geom_mirrored = build_mirrored_twin_geometry(geom)
                g_use = geom_mirrored
            else:
                g_use = geom

            meshes_i = build_rotor_polydata(
                g_use,
                offset_cfd_to_model=offset,
                pitch_preview_deg=pitch_preview_deg,
                station_cp=station_cp,
                station_vm_mpa=station_vm_mpa,
                station_disp_mm=station_disp_mm,
                view_scale=s_view,
                model_disk_cfd=c_sh,
            )
            b_poly_i = meshes_i["blades"]
            h_poly_i = meshes_i["hub"]
            use_scalar = scalar_mode != "Solid bronze" and scalar_mode in b_poly_i.array_names
            if use_scalar:
                cmap = "coolwarm" if "Cp" in scalar_mode else ("inferno" if "Mises" in scalar_mode else "viridis")
                if idx_sh == 0:
                    bar_args = ScalarBarMixin._register_scalar_bar(self, "blade3d", scalar_mode)
                    a_b = self.plotter.add_mesh(
                        b_poly_i, scalars=scalar_mode, cmap=cmap, smooth_shading=True,
                        show_scalar_bar=True, scalar_bar_args=bar_args, name=f"designed_prop_blades{suf}", render=False, pickable=False,
                    )
                    ScalarBarMixin._layout_scalar_bars(self)
                else:
                    a_b = self.plotter.add_mesh(
                        b_poly_i, scalars=scalar_mode, cmap=cmap, smooth_shading=True,
                        show_scalar_bar=False, name=f"designed_prop_blades{suf}", render=False, pickable=False,
                    )
            else:
                a_b = self.plotter.add_mesh(
                    b_poly_i, color=BRONZE_HEX, metallic=0.45, roughness=0.32, smooth_shading=True,
                    name=f"designed_prop_blades{suf}", render=False, pickable=False,
                )
            a_h = self.plotter.add_mesh(
                h_poly_i, color=HUB_HEX, smooth_shading=True, name=f"designed_prop_hub{suf}", render=False, pickable=False,
            )
            self._blade_rotor_actors.extend([a_b, a_h])

            overlays_i = build_blade_physics_overlays(
                g_use,
                offset_cfd_to_model=offset,
                pitch_preview_deg=pitch_preview_deg,
                view_scale=s_view,
                model_disk_cfd=c_sh,
                cavitation_urn=cavitation_urn,
                bem_steady=bem_steady,
                station_cp=station_cp,
                nozzle_spec=nozzle_spec,
                esd_spec=esd_spec,
                show_cavity_3d=show_cavity_3d,
                show_vortices_3d=show_vortices_3d,
                show_nozzle_esd_3d=show_nozzle_esd_3d,
            )
            self._add_physics_overlay_actors(overlays_i, suffix=suf)

        max_span_y = max((abs(float(s["cfd"][1])) for s in shafts), default=0.0)
        self._designed_prop_twin_span_y = max_span_y if len(shafts) >= 2 else 0.0
        c = shafts[0]["cfd"] + np.asarray(offset, dtype=float)
        self._designed_prop_center = c
        self._designed_prop_offset_y = float(offset[1])
        self._designed_prop_radius = float(geom.R_m) / s_view
        self.render()

    def focus_designed_propeller(self) -> bool:
        c = getattr(self, "_designed_prop_center", None)
        r = getattr(self, "_designed_prop_radius", None)
        if c is None or not r:
            return False
        k = 2.2 * float(r)
        twin_y = float(getattr(self, "_designed_prop_twin_span_y", 0.0) or 0.0)
        if twin_y > 1e-6:
            y_mid = float(getattr(self, "_designed_prop_offset_y", 0.0))
            ky = twin_y + 1.65 * float(r)
            cam = self.plotter.camera
            cam.focal_point = (float(c[0]), float(y_mid + 0.14 * ky), float(c[2] + 0.12 * r))
            cam.position = (float(c[0] + 2.75 * ky), float(y_mid + 0.42 * ky), float(c[2] + 0.24 * ky))
            cam.up = (0.0, 0.0, 1.0)
            self.plotter.reset_camera_clipping_range()
        else:
            self.plotter.view_isometric()
            self.plotter.reset_camera(bounds=(c[0] - k, c[0] + k, c[1] - k, c[1] + k, c[2] - k, c[2] + k))
        self.render()
        return True

    def clear_designed_propeller(self, render: bool = True) -> None:
        for a in getattr(self, "_blade_rotor_actors", None) or []:
            try:
                self.plotter.remove_actor(a, render=False)
            except Exception:
                pass
        self._blade_rotor_actors = []
        ScalarBarMixin._remove_scalar_bar(self, "blade3d")
        if render:
            self.render()
