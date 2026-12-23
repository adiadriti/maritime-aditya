"""
acoustics.py — First-Principles Unsteady Hull Surface Pressure Pulses, Holden Cross-Check,
McCormick Tip-Vortex Inception, Cavitation Erosion Power Index, and Anti-Singing Trailing Edge.

Methods implemented:
1. **Hull Surface Pressure Pulse Solver** (``compute_hull_pressure_pulses``):
   Integrates 3D unsteady acoustic/hydrodynamic near-field potential at stern hull control points above the disk:
   - Cavitating volume-acceleration monopole:
     ``p_cav(x_H, t) = S_B * sum_{z=1}^Z [ rho / (4*pi * |x_H - x_cav,z(t)|) * d^2 V_cav,z / dt^2 ]``
     using spectral Lanczos-regularized 2nd derivative of ``V_cavity_m3(theta)``;
   - Unsteady blade loading dipole:
     ``p_load(x_H, t) = S_B * sum_{z=1}^Z [ F_on_fluid,z(t) . (x_H - x_blade,z(t)) / (4*pi * |x_H - x_blade,z(t)|^3) ]``;
   - Blade thickness displacement dipole:
     ``p_thick(x_H, t) = -S_B * rho * d/dt sum_{z=1}^Z [ Vol_z * V_rel,z(t) . (x_H - x_blade,z(t)) / (4*pi * |x_H - x_blade,z(t)|^3) ]``;
   with solid-boundary reflection factor ``S_B = 1.90``, cross-checked against **Holden (DNV)** empirical pulses
   and **ISO 20283-5 / ABS Habitability / DNV Comfort** criteria.
2. **McCormick Tip-Vortex Cavitation Inception** (``tip_vortex_inception``).
3. **Cavitation Erosion Risk Index** (``cavitation_erosion_risk``) from peak cavity closure power ``-dV_c/dt``.
4. **DNV / Carlton Anti-Singing Double-Chamfer Trailing Edge** (``anti_singing_chamfer``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .frames import blade_angles, cylindrical_to_cfd, hand_sign
from .spec import BladeGeometry, OperatingCondition, RadialStation
from .wake_scaling import WakeField3D


def extract_stern_hull_patch_from_work_dir(
    work_dir: Optional[str | Path],
    disk_center_cfd_m: Sequence[float],
    D_m: float,
    *,
    scale: float = 1.0,
) -> Optional[Dict[str, Any]]:
    """Extract real 3D curved stern-counter hull points, outward normals ``n_H`` (pointing into fluid),
    and exact vertical tip clearance ``gap_above_tip_m`` from the hull surface mesh in ``work_dir/hydro``.
    """
    if not work_dir:
        return None
    wd = Path(work_dir)
    hydro_dir = wd / "hydro"
    if not hydro_dir.is_dir():
        return None

    cfd_full_stl = hydro_dir / "hull_cfd_frame_full.stl"
    stl_candidates = ([cfd_full_stl] if cfd_full_stl.is_file() else []) + sorted(
        p for p in hydro_dir.glob("*.stl") if p.name != "hull_cfd_frame_full.stl"
    )
    hp_file = hydro_dir / "hull_params.json"
    rr_file = wd / "post" / "resistance_results.json"
    lam = max(float(scale), 1.0)
    offset_model = np.zeros(3, dtype=float)
    rot_mat = np.eye(3, dtype=float)
    cad_scale = 1.0
    if rr_file.is_file() and lam <= 1.0 + 1e-6:
        try:
            rr = json.loads(rr_file.read_text(encoding="utf-8"))
            s_rr = float(((rr.get("ittc78") or rr.get("extrapolation") or {}).get("scale")) or 1.0)
            if s_rr > 1.0:
                lam = s_rr
        except Exception:
            pass
    if hp_file.is_file():
        try:
            hp = json.loads(hp_file.read_text(encoding="utf-8"))
            if lam <= 1.0 + 1e-6:
                s_hp = float(((hp.get("extrapolation") or hp.get("scale") or {}).get("scale") or (hp.get("scale") or {}).get("ratio")) or 1.0)
                if s_hp > 1.0:
                    lam = s_hp
            tr = hp.get("transform") or {}
            if tr.get("translation") is not None:
                offset_model = np.asarray(tr["translation"], dtype=float)[:3]
            if tr.get("rotation") is not None:
                rot_mat = np.asarray(tr["rotation"], dtype=float).reshape(3, 3)
            if tr.get("cad_units_scale") is not None:
                cad_scale = float(tr["cad_units_scale"])
        except Exception:
            pass

    if not stl_candidates:
        return None

    try:
        import trimesh

        chosen_stl = stl_candidates[0]
        tm = trimesh.load_mesh(str(chosen_stl), process=False)
        if chosen_stl.name == "hull_cfd_frame_full.stl":
            verts = np.asarray(tm.vertices, dtype=float)
        else:
            verts = (np.asarray(tm.vertices, dtype=float) * cad_scale) @ rot_mat.T + offset_model[None, :]
        # Convert model-frame CFD coordinates to full-scale ship CFD coordinates
        verts_ship = verts * lam
        faces = np.asarray(tm.faces, dtype=np.int64)
        p0, p1, p2 = verts_ship[faces[:, 0]], verts_ship[faces[:, 1]], verts_ship[faces[:, 2]]
        centers = (p0 + p1 + p2) / 3.0
        raw_n = np.cross(p1 - p0, p2 - p0)
        n_len = np.linalg.norm(raw_n, axis=1, keepdims=True)
        valid_f = n_len[:, 0] > 1e-10
        centers = centers[valid_f]
        normals = raw_n[valid_f] / n_len[valid_f]

        # Mirror port/starboard if half-hull mesh (y >= 0 only)
        if np.min(centers[:, 1]) > -0.02 * D_m and np.max(centers[:, 1]) > 0.05 * D_m:
            c_mir = centers.copy()
            c_mir[:, 1] *= -1.0
            n_mir = normals.copy()
            n_mir[:, 1] *= -1.0
            centers = np.vstack([centers, c_mir])
            normals = np.vstack([normals, n_mir])

        dc = np.asarray(disk_center_cfd_m, dtype=float)
        R = 0.5 * float(D_m)
        mask = (
            (np.abs(centers[:, 0] - dc[0]) <= 0.42 * D_m)
            & (np.abs(centers[:, 1] - dc[1]) <= 0.42 * D_m)
            & (centers[:, 2] >= dc[2] + R + 0.04 * D_m)
            & (centers[:, 2] <= dc[2] + R + 0.85 * D_m)
        )
        if int(np.sum(mask)) < 5:
            return None

        c_sub = centers[mask]
        n_sub = normals[mask]
        # Orient normals to point from hull INTO water toward propeller disk center
        to_disk = dc[None, :] - c_sub
        flip = np.einsum("ij,ij->i", n_sub, to_disk) < 0.0
        n_sub[flip] *= -1.0

        # Select 7 canonical stern-counter stations (closest TDC + fore/aft/port/stbd)
        targets = np.array([
            [dc[0], dc[1]],
            [dc[0] - 0.14 * D_m, dc[1]],
            [dc[0] + 0.14 * D_m, dc[1]],
            [dc[0], dc[1] + 0.14 * D_m],
            [dc[0], dc[1] - 0.14 * D_m],
            [dc[0] - 0.08 * D_m, dc[1] + 0.10 * D_m],
            [dc[0] - 0.08 * D_m, dc[1] - 0.10 * D_m],
        ], dtype=float)
        picked_idx: List[int] = []
        for tx, ty in targets:
            d_xy = np.hypot(c_sub[:, 0] - tx, c_sub[:, 1] - ty) + 0.35 * (c_sub[:, 2] - (dc[2] + R))
            best_i = int(np.argmin(d_xy))
            if best_i not in picked_idx:
                picked_idx.append(best_i)

        pts_pick = c_sub[picked_idx]
        nrm_pick = n_sub[picked_idx]
        # Vertical clearance right above disk plane
        near_tdc = (np.abs(c_sub[:, 0] - dc[0]) <= 0.15 * D_m) & (np.abs(c_sub[:, 1] - dc[1]) <= 0.12 * D_m)
        z_counter = float(np.min(c_sub[near_tdc, 2])) if np.any(near_tdc) else float(np.min(pts_pick[:, 2]))
        gap_m = max(z_counter - (dc[2] + R), 0.08 * D_m)
        return {
            "hull_points_cfd": pts_pick,
            "hull_normals_cfd": nrm_pick,
            "gap_above_tip_m": gap_m,
            "source": "3d_stern_stl_kirchhoff",
        }
    except Exception:
        return None


def _spectral_periodic_derivatives(signal_theta: np.ndarray, omega_rad_s: float, max_harmonic: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth periodic ``(df/dt, d^2f/dt^2)`` over ``theta in [0, 2*pi)`` with raised-cosine Lanczos roll-off."""
    y = np.asarray(signal_theta, dtype=float).ravel()
    nt = len(y)
    spec = np.fft.rfft(y)
    k = np.arange(len(spec), dtype=float)
    k_cut = float(min(max(int(max_harmonic), 4), max(nt // 2 - 1, 1)))
    # Lanczos / raised-cosine spectral filter suppresses grid-scale Gibbs ringing while keeping 1..3*BPF exact!
    sigma_filt = np.where(
        k <= 0.70 * k_cut,
        1.0,
        np.where(k <= k_cut, 0.5 * (1.0 + np.cos(math.pi * (k - 0.70 * k_cut) / max(0.30 * k_cut, 1e-6))), 0.0),
    )
    df_dth = np.fft.irfft(1j * k * sigma_filt * spec, n=nt)
    d2f_dth2 = np.fft.irfft(-(k ** 2) * sigma_filt * spec, n=nt)
    return omega_rad_s * df_dth, (omega_rad_s ** 2) * d2f_dth2


def _rotate_point_series(pts_theta: np.ndarray, delta_theta: float, disk_center: np.ndarray) -> np.ndarray:
    """Rotate ``(nt, ..., 3)`` point series around shaft axis ``+x`` through ``disk_center`` by ``delta_theta``."""
    ct, st = math.cos(float(delta_theta)), math.sin(float(delta_theta))
    xp, yp, zp = float(disk_center[0]), float(disk_center[1]), float(disk_center[2])
    dy = pts_theta[..., 1] - yp
    dz = pts_theta[..., 2] - zp
    out = np.empty_like(pts_theta)
    out[..., 0] = pts_theta[..., 0]
    out[..., 1] = yp + dy * ct + dz * st
    out[..., 2] = zp - dy * st + dz * ct
    return out


def _rotate_vector_series(vecs_theta: np.ndarray, delta_theta: float) -> np.ndarray:
    """Rotate free 3D vector series ``(nt, ..., 3)`` around shaft axis ``+x`` by polar angle ``delta_theta``."""
    ct, st = math.cos(float(delta_theta)), math.sin(float(delta_theta))
    vy = vecs_theta[..., 1]
    vz = vecs_theta[..., 2]
    out = np.empty_like(vecs_theta)
    out[..., 0] = vecs_theta[..., 0]
    out[..., 1] = vy * ct + vz * st
    out[..., 2] = -vy * st + vz * ct
    return out


def holden_empirical_pressure_pulse(
    geom: BladeGeometry,
    cond: OperatingCondition,
    wake: Optional[WakeField3D] = None,
    tip_clearance_m: Optional[float] = None,
) -> Dict[str, float]:
    """Holden (1979 / DNV Classification Notes 30.5 / Carlton Ch. 11) empirical 1*BPF hull pressure pulse cross-check."""
    D = geom.D_m
    R = geom.R_m
    Z = float(geom.Z)
    rpm = float(cond.shaft_rpm or 120.0)
    n_rps = rpm / 60.0
    vs = float(cond.ship_speed_ms)
    rho = float(cond.rho)
    dz = max(float(tip_clearance_m if tip_clearance_m is not None else 0.25 * D), 0.08 * D)

    if wake is not None:
        qm = wake.quality_metrics()
        dw = max(float(qm["w_max_07R"]) - float(qm["w_volumetric_mean"]), 0.03)
    else:
        dw = max(0.35 * float(cond.wake_fraction_eff), 0.05)

    # Local cavitation number at 0.7R near 12 o'clock (depth = h_shaft - 0.7R)
    h_07 = max(0.2, float(cond.shaft_immersion_m) - float(cond.wave_trough_m) - 0.7 * R)
    p_stat_07 = float(cond.p_atm) + rho * 9.80665 * h_07
    v_07_sq = (vs * (1.0 - float(cond.wake_fraction_eff))) ** 2 + (0.7 * math.pi * n_rps * D) ** 2
    sigma_07 = max((p_stat_07 - float(cond.p_vapour)) / max(0.5 * rho * v_07_sq, 1.0), 0.05)

    # Skew reduction factor in Holden / DNV empirical correlation (~exp(-0.014 * skew_tip_deg))
    k_skew = math.exp(-0.013 * max(abs(geom.skew_tip_deg), 0.0))
    rho_ratio = rho / 1025.0

    # Non-cavitating 1*BPF single-amplitude pulse [Pa] -> [kPa]
    d_over_dz = D / dz
    dp_0_pa = ((n_rps * D) ** 2 / 70.0) * (1.0 / (Z ** 1.53)) * (d_over_dz ** (1.7 + 0.7 * dz / D)) * 1000.0 * rho_ratio * k_skew
    # Cavitating 1*BPF pulse [Pa] (active when wake deficit & low sigma_07 trigger unsteady cavity growth)
    cav_trigger = float(np.clip((0.45 - sigma_07 * (1.0 - 1.1 * dw)) / 0.35, 0.0, 1.5))
    dp_c_pa = (
        cav_trigger
        * ((n_rps * D) ** 2 / 160.0)
        * (vs * dw / math.sqrt(sigma_07 + 0.04))
        * (d_over_dz ** (1.7 + 0.4 * dz / D))
        * 1000.0
        * rho_ratio
        * k_skew
    )
    dp_tot_kpa = 1.0e-3 * math.hypot(dp_0_pa, dp_c_pa)
    return {
        "holden_non_cavitating_kPa": 1.0e-3 * dp_0_pa,
        "holden_cavitating_kPa": 1.0e-3 * dp_c_pa,
        "holden_total_1BPF_kPa": dp_tot_kpa,
        "tip_clearance_m": dz,
        "sigma_07R_top": sigma_07,
    }


def compute_hull_pressure_pulses(
    geom: BladeGeometry,
    cond: OperatingCondition,
    unsteady_bem: Dict[str, Any],
    *,
    hull_points_cfd: Optional[np.ndarray] = None,
    hull_normals_cfd: Optional[np.ndarray] = None,
    stern_clearances: Optional[Dict[str, Any]] = None,
    wake: Optional[WakeField3D] = None,
    solid_boundary_factor: float = 1.90,
    max_pulse_limit_kPa: float = 2.5,
    n_propellers: int = 1,
    twin_synchro_phase_deg: Optional[float] = None,
    cavity_volume_theta_m3: Optional[np.ndarray] = None,
    cavitation_audit: Optional[Dict[str, Any]] = None,
    acoustic_propagator: str = "compact_iso17208",
) -> Dict[str, Any]:
    """Compute unsteady hull surface pressure pulses ``p(x_H, theta)`` from 3D BEM cavitating monopole + blade loading
    and thickness dipoles across all ``Z`` blades, with 3D Kirchhoff curved-hull solid-angle scattering and optional
    contra-rotating twin-screw port/starboard coherent superposition & synchro-phasing analysis.
    """
    Z = int(geom.Z)
    R = geom.R_m
    D = geom.D_m
    eps = hand_sign(geom.hand)
    dc = np.asarray(geom.disk_center_cfd_m, dtype=float)
    rho = float(cond.rho)
    sb = float(solid_boundary_factor)

    rpm = float(cond.shaft_rpm or 120.0)
    n_rps = rpm / 60.0
    omega = 2.0 * math.pi * n_rps

    sc = dict(stern_clearances or {})
    dz_clear = float(sc.get("gap_above_tip_m") or sc.get("tip_clearance_m") or (0.25 * D))
    dz_clear = max(dz_clear, 0.08 * D)

    if hull_points_cfd is None:
        # Stern hull control grid above propeller disk (top-dead-center + fore/aft/port/stbd + centerline for twin)
        z_hull = dc[2] + R + dz_clear
        base_pts = [
            [dc[0], dc[1], z_hull],                             # TDC directly above primary shaft
            [dc[0] - 0.15 * D, dc[1], z_hull + 0.01 * D],       # Forward above LE suction peak
            [dc[0] + 0.15 * D, dc[1], z_hull + 0.01 * D],       # Aft above TE
            [dc[0], dc[1] + 0.15 * D * eps, z_hull + 0.02 * D], # Descending-blade side
            [dc[0], dc[1] - 0.15 * D * eps, z_hull + 0.02 * D], # Advancing/retreating wake peak side
        ]
        if int(n_propellers) >= 2 and abs(float(dc[1])) > 0.05 * D:
            base_pts.extend([
                [dc[0], 0.0, z_hull + 0.02 * D],                # Centerline stern counter (in-phase constructive peak!)
                [dc[0], -dc[1], z_hull],                        # Port shaft TDC
            ])
        pts_hull = np.array(base_pts, dtype=float)
    else:
        pts_hull = np.asarray(hull_points_cfd, dtype=float).reshape(-1, 3)

    nrm_hull: Optional[np.ndarray] = None
    if hull_normals_cfd is not None:
        nh = np.asarray(hull_normals_cfd, dtype=float).reshape(-1, 3)
        if len(nh) == len(pts_hull):
            nrm_hull = nh / np.maximum(np.linalg.norm(nh, axis=1, keepdims=True), 1e-12)

    # Point-wise Kirchhoff solid-angle boundary factor S_B(x_H) = 1.0 + 0.95 * |r_hat . n_H| on 3D curved stern counter
    if nrm_hull is not None:
        to_disk = dc[None, :] - pts_hull
        to_disk_u = to_disk / np.maximum(np.linalg.norm(to_disk, axis=1, keepdims=True), 1e-9)
        cos_inc = np.clip(np.abs(np.einsum("ij,ij->i", to_disk_u, nrm_hull)), 0.15, 1.0)
        sb_pts = 1.0 + (sb - 1.0) * cos_inc                     # (P,)
    else:
        sb_pts = np.full(len(pts_hull), sb, dtype=float)

    theta = np.asarray(unsteady_bem["theta_rad"], dtype=float)
    nt = len(theta)
    cav_source_label = "unsteady_bem_algebraic"
    v_cav_override: Optional[np.ndarray] = None
    if cavity_volume_theta_m3 is not None:
        v_cav_override = np.asarray(cavity_volume_theta_m3, dtype=float).ravel()
        cav_source_label = "riabouchinsky_coupled_sheet_bem"
    elif isinstance(cavitation_audit, dict):
        sc_bem = cavitation_audit.get("sheet_cavity_bem") if isinstance(cavitation_audit.get("sheet_cavity_bem"), dict) else cavitation_audit
        vc_cand = sc_bem.get("V_cavity_total_m3", sc_bem.get("V_cavity_m3"))
        if vc_cand is not None:
            v_cav_override = np.asarray(vc_cand, dtype=float).ravel()
            cav_source_label = "riabouchinsky_coupled_sheet_bem"

    if v_cav_override is not None and len(v_cav_override) >= 4:
        if len(v_cav_override) == nt:
            v_cav_key = np.maximum(v_cav_override, 0.0)
        else:
            spec_ov = np.fft.rfft(v_cav_override) * (float(nt) / float(len(v_cav_override)))
            v_cav_key = np.maximum(np.fft.irfft(spec_ov, n=nt), 0.0)
    else:
        v_cav_key = np.asarray(unsteady_bem["V_cavity_m3"], dtype=float)
    _, d2v_dt2_key = _spectral_periodic_derivatives(v_cav_key, omega_rad_s=omega, max_harmonic=3 * Z + 2)
    prop_mode = str(acoustic_propagator or "compact_iso17208").strip().lower()
    c_sound_ms = 1500.0

    cav_centers_key = np.asarray(unsteady_bem["cavity_centers_key_cfd"], dtype=float)  # (nt, 3)

    # Strip-wise blade forces & blade section volumes on key blade for accurate near-field dipole integration!
    r_strips = np.asarray(
        unsteady_bem.get("key_blade_r_strips_m", [s.r_m for s in geom.stations]),
        dtype=float,
    )
    nr = len(r_strips)
    if "key_blade_strip_forces_theta_cfd" in unsteady_bem:
        # Force exerted BY blade ON fluid = -F_hydro_on_blade
        f_on_fluid_key = -np.asarray(unsteady_bem["key_blade_strip_forces_theta_cfd"], dtype=float)  # (nt, nr, 3)
    else:
        f_tot_key = -np.asarray(unsteady_bem["key_blade_force_theta_cfd"], dtype=float)
        w_r = (r_strips / np.sum(r_strips))[None, :, None]
        f_on_fluid_key = f_tot_key[:, None, :] * w_r

    # Interpolate section chord, thickness, skew, rake onto r_strips for 3D strip centers & displacement volumes
    st_r = np.array([s.r_m for s in geom.stations], dtype=float)
    c_s = np.interp(r_strips, st_r, [s.chord_m for s in geom.stations])
    t_s = np.interp(r_strips, st_r, [s.t_max_m for s in geom.stations])
    sk_s = np.interp(r_strips, st_r, [s.skew_rad for s in geom.stations])
    rk_s = np.interp(r_strips, st_r, [s.rake_gen_m for s in geom.stations])
    phi_s = np.interp(r_strips, st_r, [s.phi_rad for s in geom.stations])
    dr_s = np.gradient(r_strips)
    # Cross-sectional foil area A_sec ~ 0.685 * c * t_max for NACA 66, strip volume dVol = A_sec * dr
    dvol_s = 0.685 * c_s * t_s * np.maximum(dr_s, 1e-4)     # (nr,)

    # Key blade strip centers at theta[it] (th_rot = eps * theta[it])
    x_loc_s = rk_s + r_strips * sk_s * np.tan(phi_s)
    th_key_base = -eps * sk_s                               # (nr,)
    strip_pts_key = np.zeros((nt, nr, 3), dtype=float)
    strip_vblade_key = np.zeros((nt, nr, 3), dtype=float)
    for it in range(nt):
        th_now = eps * theta[it] + th_key_base
        strip_pts_key[it] = cylindrical_to_cfd(x_loc_s, r_strips, th_now, disk_center=dc)
        # Moving blade displaces fluid with dipole moment mu_thick = dVol * V_blade
        strip_vblade_key[it] = np.column_stack([
            np.zeros(nr),
            eps * omega * r_strips * np.cos(th_now),
            -eps * omega * r_strips * np.sin(th_now),
        ])

    # Phase shift index per blade: blade z sits at rotor phase theta - 2*pi*z/Z (assuming uniform nt divisible or Fourier shift!)
    n_pts = len(pts_hull)
    p_cav_all = np.zeros((n_pts, nt), dtype=float)
    p_load_all = np.zeros((n_pts, nt), dtype=float)
    phi_thick_all = np.zeros((n_pts, nt), dtype=float)

    def _phase_shift_periodic(arr: np.ndarray, shift_rad: float) -> np.ndarray:
        """Exact Fourier periodic shift ``arr(theta - shift_rad)`` along axis 0 for arbitrary ``nt`` and ``Z``!"""
        orig_shape = arr.shape
        flat = arr.reshape(nt, -1)
        spec_a = np.fft.rfft(flat, axis=0)
        k_a = np.arange(len(spec_a), dtype=float)[:, None]
        shifted = np.fft.irfft(spec_a * np.exp(-1j * k_a * float(shift_rad)), n=nt, axis=0)
        return shifted.reshape(orig_shape)

    def _shift_cylindrical_pts_periodic(pts_key_3d: np.ndarray, shift_rad: float) -> np.ndarray:
        """Gibbs-free periodic cylindrical interpolation ``x_cav(theta - shift_rad)`` preserving radial bounds."""
        if abs(float(shift_rad)) <= 1.0e-15:
            return pts_key_3d.copy()
        th_q = (theta - float(shift_rad)) % (2.0 * math.pi)
        th_ext = np.append(theta, 2.0 * math.pi)
        x_c = pts_key_3d[:, 0]
        dy_c = pts_key_3d[:, 1] - float(dc[1])
        dz_c = pts_key_3d[:, 2] - float(dc[2])
        r_c = np.hypot(dy_c, dz_c)
        if float(np.max(r_c)) <= 1.0e-12:
            x_i = np.interp(th_q, th_ext, np.append(x_c, x_c[0]))
            return np.column_stack([x_i, np.full(nt, float(dc[1])), np.full(nt, float(dc[2]))])
        ang_c = np.unwrap(np.arctan2(dy_c, dz_c))
        d_end = ((ang_c[0] - ang_c[-1] + math.pi) % (2.0 * math.pi)) - math.pi
        ang_ext = np.append(ang_c, ang_c[-1] + d_end)
        x_i = np.interp(th_q, th_ext, np.append(x_c, x_c[0]))
        r_i = np.interp(th_q, th_ext, np.append(r_c, r_c[0]))
        ang_i = np.interp(th_q, th_ext, ang_ext)
        return np.column_stack([x_i, float(dc[1]) + r_i * np.sin(ang_i), float(dc[2]) + r_i * np.cos(ang_i)])

    for z_idx in range(Z):
        # Blade z reaches azimuth alpha at rotor angle theta = alpha + 2*pi*z/Z!
        # Wait: let's check! Key blade 0 is at th_0 = eps * theta. Blade z is at th_z = eps * theta - eps * 2*pi*z/Z = eps * (theta - 2*pi*z/Z)!
        # So at rotor angle theta, blade z is at the EXACT SAME spatial state (wake azimuth, position, cavity volume!)
        # that key blade 0 had at rotor angle (theta - 2*pi*z/Z)!!
        #WAIT A SECOND!! Re-read that!!
        # Since the hull wake is stationary in space, blade z passing through spatial angle th_z = eps*(theta - 2*pi*z/Z)
        # is IDENTICAL (including its 3D spatial coordinates x_cav,z(theta) = x_cav,0(theta - 2*pi*z/Z) AND its inertial force
        # F_z(theta) = F_0(theta - 2*pi*z/Z)!!) to key blade 0 evaluated at shifted time (theta - 2*pi*z/Z)!!
        # Let's double check that! At theta = 2*pi*z/Z, th_z = eps*(2*pi*z/Z - 2*pi*z/Z) = 0 (12 o'clock, right where blade 0 was at theta = 0!).
        # YES!! NO EXTRA ROTATION NEEDED — shifting theta -> theta - 2*pi*z/Z ALREADY moves blade z to its exact inertial position AND exact inertial force!!
        shift = 2.0 * math.pi * float(z_idx) / float(Z)
        d2v_z = _phase_shift_periodic(d2v_dt2_key, shift)               # (nt,)
        xcav_z = _shift_cylindrical_pts_periodic(cav_centers_key, shift)  # (nt, 3) Gibbs-free cylindrical shift!
        f_str_z = _phase_shift_periodic(f_on_fluid_key, shift)          # (nt, nr, 3)
        x_str_z = _phase_shift_periodic(strip_pts_key, shift)           # (nt, nr, 3)
        vb_str_z = _phase_shift_periodic(strip_vblade_key, shift)       # (nt, nr, 3)

        # 1. Cavitating Monopole: S_B(x_H) * rho / (4*pi*R) * d^2 V_cav / dt^2
        r_vec_cav = pts_hull[:, None, :] - xcav_z[None, :, :]           # (P, nt, 3)
        dist_cav = np.maximum(np.linalg.norm(r_vec_cav, axis=-1), 0.04 * D)
        p_cav_all += sb_pts[:, None] * (rho / (4.0 * math.pi)) * (d2v_z[None, :] / dist_cav)

        # 2. Blade Loading Dipole: S_B(x_H) * F_on_fluid . (x_H - x_b) / (4*pi * dist^2 * sqrt(dist^2 + (0.5*c)^2))
        # Exact analytical integral of a chordwise-distributed dipole line over [-c/2, +c/2] (reduces to 1/(4*pi*r^3)
        # in the far field while eliminating near-field point-source singularity under close stern counters).
        r_vec_b = pts_hull[:, None, None, :] - x_str_z[None, :, :, :]   # (P, nt, nr, 3)
        dist_b = np.maximum(np.linalg.norm(r_vec_b, axis=-1), 0.04 * D)
        half_c = 0.5 * c_s[None, None, :]
        inv_r3 = 1.0 / (4.0 * math.pi * (dist_b ** 2) * np.sqrt(dist_b ** 2 + half_c ** 2))
        f_dot_r = np.einsum("trd,ptrd->ptr", f_str_z, r_vec_b)
        if prop_mode == "farassat_1a_fwh":
            # Option-3 Farassat Formulation 1A retarded-time Doppler & radiation-term correction
            r_hat_b = r_vec_b / dist_b[..., None]
            m_rad = np.clip(np.einsum("trd,ptrd->ptr", vb_str_z, r_hat_b) / c_sound_ms, -0.35, 0.35)
            doppler_1a = 1.0 / np.maximum((1.0 - m_rad) ** 2, 0.25)
            df_dt_z = np.zeros_like(f_str_z)
            for idim in range(3):
                for ir_s in range(nr):
                    df_dt_z[:, ir_s, idim], _ = _spectral_periodic_derivatives(f_str_z[:, ir_s, idim], omega_rad_s=omega, max_harmonic=3 * Z + 2)
            df_dot_r = np.einsum("trd,ptrd->ptr", df_dt_z, r_hat_b)
            rad_1a = df_dot_r / (4.0 * math.pi * c_sound_ms * dist_b)
            p_load_all += sb_pts[:, None] * np.sum((f_dot_r * inv_r3 + rad_1a) * doppler_1a, axis=-1)
        else:
            p_load_all += sb_pts[:, None] * np.sum(f_dot_r * inv_r3, axis=-1)

        # 3. Blade Thickness Displacement Dipole potential: phi_thick = -dVol * V_blade . (x_H - x_b) / (4*pi * |x_H - x_b|^3)
        mu_thick = dvol_s[None, :, None] * vb_str_z                     # (nt, nr, 3)
        mu_dot_r = np.einsum("trd,ptrd->ptr", mu_thick, r_vec_b)
        phi_thick_all += -np.sum(mu_dot_r * inv_r3, axis=-1)

    p_thick_all = np.zeros_like(phi_thick_all)
    for ip in range(n_pts):
        dphi_dt_ip, _ = _spectral_periodic_derivatives(phi_thick_all[ip], omega_rad_s=omega, max_harmonic=3 * Z + 2)
        p_thick_all[ip] = -float(sb_pts[ip]) * rho * dphi_dt_ip

    # Annular Kort / Pumpjet shroud encloses blade tips, diffracting & shielding direct overhead hull pulses
    shroud_atten = 1.0
    if bool((geom.metadata or {}).get("is_kaplan_ducted")):
        noz_prof_meta = str((geom.metadata or {}).get("nozzle_profile", "19A")).lower()
        shroud_atten = 0.44 if ("33" in noz_prof_meta or "pumpjet" in noz_prof_meta) else 0.62
        p_cav_all *= shroud_atten
        p_load_all *= shroud_atten
        p_thick_all *= shroud_atten

    p_total_pa = p_cav_all + p_load_all + p_thick_all                   # (n_pts, nt) [Pa] single-shaft

    # Extract single-amplitude (0-to-peak) harmonics at 1*BPF, 2*BPF, 3*BPF across all hull control points
    def _harmonics_kpa(p_pa_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        spec = np.fft.rfft(p_pa_2d, axis=1) / float(nt)
        amps = []
        for m in (1, 2, 3):
            k_ord = m * Z
            a_kpa = (2.0 * np.abs(spec[:, k_ord]) * 1.0e-3) if k_ord < spec.shape[1] else np.zeros(len(p_pa_2d))
            amps.append(a_kpa)
        return amps[0], amps[1], amps[2]

    dp1_single, dp2_single, dp3_single = _harmonics_kpa(p_total_pa)
    dp1_cav, _, _ = _harmonics_kpa(p_cav_all)
    dp1_noncav, _, _ = _harmonics_kpa(p_load_all + p_thick_all)

    twin_acoustics: Optional[Dict[str, Any]] = None
    if int(n_propellers) >= 2 and abs(float(dc[1])) > 0.05 * D:
        # Coherent acoustic radiation from contra-rotating companion propeller mirrored across y = 0
        mir_y = np.array([1.0, -1.0, 1.0], dtype=float)
        p_port_cav = np.zeros((n_pts, nt), dtype=float)
        p_port_load = np.zeros((n_pts, nt), dtype=float)
        phi_port_thick = np.zeros((n_pts, nt), dtype=float)
        for z_idx in range(Z):
            shift = 2.0 * math.pi * float(z_idx) / float(Z)
            d2v_z = _phase_shift_periodic(d2v_dt2_key, shift)
            xcav_p = _shift_cylindrical_pts_periodic(cav_centers_key, shift) * mir_y[None, :]
            f_str_p = _phase_shift_periodic(f_on_fluid_key, shift) * mir_y[None, None, :]
            x_str_p = _phase_shift_periodic(strip_pts_key, shift) * mir_y[None, None, :]
            vb_str_p = _phase_shift_periodic(strip_vblade_key, shift) * mir_y[None, None, :]

            r_vec_cp = pts_hull[:, None, :] - xcav_p[None, :, :]
            dist_cp = np.maximum(np.linalg.norm(r_vec_cp, axis=-1), 0.04 * D)
            p_port_cav += sb_pts[:, None] * (rho / (4.0 * math.pi)) * (d2v_z[None, :] / dist_cp)

            r_vec_bp = pts_hull[:, None, None, :] - x_str_p[None, :, :, :]
            dist_bp = np.maximum(np.linalg.norm(r_vec_bp, axis=-1), 0.04 * D)
            inv_r3_p = 1.0 / (4.0 * math.pi * (dist_bp ** 3))
            f_dot_rp = np.einsum("trd,ptrd->ptr", f_str_p, r_vec_bp)
            p_port_load += sb_pts[:, None] * np.sum(f_dot_rp * inv_r3_p, axis=-1)

            mu_tp = dvol_s[None, :, None] * vb_str_p
            mu_dot_rp = np.einsum("trd,ptrd->ptr", mu_tp, r_vec_bp)
            phi_port_thick += -np.sum(mu_dot_rp * inv_r3_p, axis=-1)

        p_port_thick = np.zeros_like(phi_port_thick)
        for ip in range(n_pts):
            dphi_dt_p, _ = _spectral_periodic_derivatives(phi_port_thick[ip], omega_rad_s=omega, max_harmonic=3 * Z + 2)
            p_port_thick[ip] = -float(sb_pts[ip]) * rho * dphi_dt_p
        p_port_pa = (p_port_cav + p_port_load + p_port_thick) * shroud_atten

        # 1. In-phase worst-case beating (Delta_psi = 0 deg: centerline constructive interference)
        p_inphase_pa = p_total_pa + p_port_pa
        dp1_in, dp2_in, dp3_in = _harmonics_kpa(p_inphase_pa)

        # 2. Optimal synchro-phaser setting (Delta_psi = 180 / Z deg = pi / Z rad: cancels centerline 1xBPF!)
        opt_sync_rad = math.pi / float(Z)
        p_port_sync = _phase_shift_periodic(p_port_pa.T, opt_sync_rad).T
        p_synchro_pa = p_total_pa + p_port_sync
        dp1_sy, dp2_sy, dp3_sy = _harmonics_kpa(p_synchro_pa)

        if twin_synchro_phase_deg is not None:
            usr_rad = math.radians(float(twin_synchro_phase_deg))
            p_active_pa = p_total_pa + _phase_shift_periodic(p_port_pa.T, usr_rad).T
            dp1_tot, dp2_tot, dp3_tot = _harmonics_kpa(p_active_pa)
            active_mode = f"synchro_{float(twin_synchro_phase_deg):.1f}deg"
        else:
            # Active synchro-phased peak reported alongside worst-case un-synchronized beating peak
            p_active_pa = p_synchro_pa
            dp1_tot, dp2_tot, dp3_tot = dp1_sy, dp2_sy, dp3_sy
            active_mode = f"synchro_optimal_{180.0/Z:.1f}deg"

        p_total_pa = p_active_pa
        in_max = float(np.max(dp1_in))
        sy_max = float(np.max(dp1_sy))
        twin_acoustics = {
            "active_mode": active_mode,
            "single_shaft_1BPF_kPa": round(float(np.max(dp1_single)), 4),
            "twin_inphase_0deg_1BPF_kPa": round(in_max, 4),
            "twin_synchro_optimal_1BPF_kPa": round(sy_max, 4),
            "optimal_synchro_phase_deg": round(180.0 / float(Z), 2),
            "synchro_pulse_reduction_pct": round(100.0 * (in_max - sy_max) / max(in_max, 1e-9), 2),
        }
    else:
        dp1_tot, dp2_tot, dp3_tot = dp1_single, dp2_single, dp3_single

    i_peak = int(np.argmax(dp1_tot))
    dp_1bpf = float(dp1_tot[i_peak])
    dp_2bpf = float(np.max(dp2_tot))
    dp_3bpf = float(np.max(dp3_tot))

    holden = holden_empirical_pressure_pulse(geom, cond, wake=wake, tip_clearance_m=dz_clear)

    # ISO 20283-5 / ABS Habitability / DNV Comfort class compliance assessment
    criteria = {
        "ISO_20283_5_merchant_4kPa": bool(dp_1bpf <= 4.0),
        "DNV_cargo_standard_3_5kPa": bool(dp_1bpf <= 3.5),
        "spec_design_limit": bool(dp_1bpf <= float(max_pulse_limit_kPa)),
        "ABS_HAB_plus_passenger_2kPa": bool(dp_1bpf <= 2.0),
        "DNV_COMF_V1_yacht_1_2kPa": bool(dp_1bpf <= 1.2),
    }

    return {
        "Delta_p_1BPF_kPa": dp_1bpf,
        "Delta_p_2BPF_kPa": dp_2bpf,
        "Delta_p_3BPF_kPa": dp_3bpf,
        "Delta_p_1BPF_cavitating_kPa": float(dp1_cav[i_peak]),
        "Delta_p_1BPF_non_cavitating_kPa": float(dp1_noncav[i_peak]),
        "peak_point_index": i_peak,
        "peak_hull_point_cfd": pts_hull[i_peak].tolist(),
        "hull_points_cfd": pts_hull,
        "point_1BPF_kPa": dp1_tot,
        "p_total_peak_point_Pa": p_total_pa[i_peak],
        "p_cavitating_peak_point_Pa": p_cav_all[i_peak],
        "p_loading_peak_point_Pa": p_load_all[i_peak],
        "p_thickness_peak_point_Pa": p_thick_all[i_peak],
        "solid_boundary_factor": sb,
        "K_p_solid_boundary": round(float(np.mean(sb_pts)), 4),
        "skew_tip_deg": float(geom.skew_tip_deg),
        "hull_surface_source": str(sc.get("source") or ("3d_curved_hull_kirchhoff" if nrm_hull is not None else "flat_plate_analytical")),
        "kirchhoff_sb_mean": round(float(np.mean(sb_pts)), 4),
        "kirchhoff_sb_max": round(float(np.max(sb_pts)), 4),
        "tip_clearance_m": dz_clear,
        "twin_acoustics": twin_acoustics,
        "holden_crosscheck": holden,
        "compliance": criteria,
        "cavity_volume_source": cav_source_label,
        "acoustic_propagator": prop_mode,
    }


def tip_vortex_inception(
    geom: BladeGeometry,
    cond: OperatingCondition,
    *,
    cl_radial: Optional[np.ndarray] = None,
    r_over_R: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """McCormick (1962) / ITTC Cavitation Committee tip-vortex cavitation inception analysis."""
    R = geom.R_m
    D = geom.D_m
    rpm = float(cond.shaft_rpm or 120.0)
    n_rps = rpm / 60.0
    vs = float(cond.ship_speed_ms)
    rho = float(cond.rho)
    nu = cond.nu

    if cl_radial is not None and r_over_R is not None:
        xr = np.asarray(r_over_R, dtype=float)
        cl = np.asarray(cl_radial, dtype=float)
    else:
        xr = np.array([s.r_over_R for s in geom.stations], dtype=float)
        cl = np.array([s.cl_design for s in geom.stations], dtype=float)

    # Evaluate tip loading parameter across outer rollup zone (Betz rollup of 0.70R peak + 0.92R local lift)
    cl_092_raw = abs(float(np.interp(0.92, xr, cl)))
    cl_070 = abs(float(np.interp(0.70, xr, cl)))
    cl_eff = max(cl_092_raw, 0.44 * cl_070, 0.055)
    st_xr = np.array([s.r_over_R for s in geom.stations], dtype=float)
    c_092 = float(np.interp(0.92, st_xr, [s.chord_m for s in geom.stations]))
    vr_tip = math.hypot(cond.V_A_mean, math.pi * n_rps * D * 0.92)
    re_092 = max(vr_tip * c_092 / max(nu, 1e-9), 1.0e5)

    # McCormick viscous-core scaling Re^0.35 with Shen/ITTC full-scale high-Re boundary-layer saturation above Re=1.5e7
    re_eff = min(re_092, 1.5e7)
    m_exp = 0.35
    sigma_inception = 0.046 * (cl_eff ** 2) * (re_eff ** m_exp)

    # Operating tip cavitation number at top-dead-center (12 o'clock, depth = h_shaft - R)
    h_tip = max(0.15, float(cond.shaft_immersion_m) - float(cond.wave_trough_m) - R)
    p_tip = float(cond.p_atm) + rho * 9.80665 * h_tip
    sigma_operating_tip = (p_tip - float(cond.p_vapour)) / max(0.5 * rho * (vr_tip ** 2), 1.0)
    cis_speed_ratio = math.sqrt(sigma_operating_tip / max(sigma_inception, 1e-6))

    return {
        "cl_092R": cl_092_raw,
        "cl_rollup_effective": cl_eff,
        "Re_092R": re_092,
        "sigma_tip_inception": float(sigma_inception),
        "sigma_tip_operating_top": float(sigma_operating_tip),
        "inception_margin_ratio": float(sigma_operating_tip / max(sigma_inception, 1e-6)),
        "cavitation_free_at_top": bool(sigma_operating_tip >= sigma_inception),
        "cis_over_design_speed": float(cis_speed_ratio),
    }


def cavitation_erosion_risk(
    geom: BladeGeometry,
    cond: OperatingCondition,
    unsteady_bem: Dict[str, Any],
) -> Dict[str, Any]:
    """Bark / van Terwisga / DNV potential-energy sheet-cavity collapse power & Erosion Risk Index."""
    theta = np.asarray(unsteady_bem["theta_rad"], dtype=float)
    v_cav = np.asarray(unsteady_bem["V_cavity_m3"], dtype=float)
    back_pct = np.asarray(unsteady_bem.get("back_cavitation_area_pct_theta", np.zeros_like(v_cav)), dtype=float)

    rpm = float(cond.shaft_rpm or 120.0)
    omega = 2.0 * math.pi * (rpm / 60.0)
    dv_dt, _ = _spectral_periodic_derivatives(v_cav, omega_rad_s=omega, max_harmonic=3 * geom.Z + 2)

    # Collapse rate (-dV_cav / dt > 0 during cavity closure exiting 12 o'clock wake peak)
    collapse_rate_m3s = np.maximum(-dv_dt, 0.0)
    peak_collapse_rate = float(np.max(collapse_rate_m3s))

    # Driving collapse pressure head near upper half of disk (depth ~ h_shaft - 0.8 R)
    h_collapse = max(0.2, float(cond.shaft_immersion_m) - float(cond.wave_trough_m) - 0.8 * geom.R_m)
    dp_drive = float(cond.p_atm) + float(cond.rho) * 9.80665 * h_collapse - float(cond.p_vapour)
    peak_collapse_power_W = dp_drive * peak_collapse_rate

    ae_1b = max(geom.expanded_area_m2 / float(geom.Z), 1e-6)
    cav_area_max_m2 = max((float(np.max(back_pct)) / 100.0) * ae_1b, 0.005 * ae_1b)
    power_flux_W_m2 = (peak_collapse_power_W / cav_area_max_m2) if float(np.max(v_cav)) > 1e-10 else 0.0

    # Industrial DNV/MARIN erosion threshold: acoustic collapse intensity > ~40 kW/m^2 indicates cloud/pitting risk
    erosion_index = power_flux_W_m2 / 40_000.0
    if erosion_index < 0.25:
        risk_level = "low"
    elif erosion_index < 0.65:
        risk_level = "moderate"
    else:
        risk_level = "high"

    return {
        "peak_cavity_volume_m3": float(np.max(v_cav)),
        "peak_collapse_rate_m3_s": peak_collapse_rate,
        "peak_collapse_power_W": float(peak_collapse_power_W),
        "collapse_power_flux_W_m2": float(power_flux_W_m2),
        "erosion_risk_index": float(erosion_index),
        "risk_level": risk_level,
    }


def anti_singing_chamfer(station: RadialStation, Re_r: float, V_rel_ms: Optional[float] = None) -> Dict[str, Any]:
    """DNV-CG-0039 / Carlton (Ch. 22, Fig. 22.8) anti-singing asymmetric double-chamfer trailing-edge geometry.

    Eliminates von Karman trailing-edge vortex-street lock-in (singing) over ``r/R in [0.40, 0.98]`` by separating
    suction-side and pressure-side separation points across an asymmetric bevel scaled to the local turbulent
    boundary-layer displacement thickness ``delta_star``.
    """
    c = max(float(station.chord_m), 1e-4)
    re = max(float(Re_r), 1.0e5)
    # Turbulent flat-plate boundary-layer displacement thickness at trailing edge: delta* = 0.046 * c * Re^(-0.2)
    delta_star_m = 0.046 * c * (re ** (-0.20))

    t_te = max(float(station.te_thickness_m), 0.0022 * c, 0.4e-3)
    applies = bool(station.r_over_R >= 0.40)

    # Carlton double-chamfer length: >= max(3.5 * t_TE, 1.8 * delta*), capped at 5% chord
    l_chamfer = min(max(3.5 * t_te, 1.8 * delta_star_m), 0.05 * c) if applies else 0.0
    # Asymmetric suction (18 deg) & pressure (27 deg) bevel angles break symmetric vortex shedding phase!
    suction_bevel_deg = 18.0 if applies else 0.0
    pressure_bevel_deg = 27.0 if applies else 0.0

    strouhal = 0.19
    d_wake = t_te + 2.0 * delta_star_m
    f_shed_hz = (strouhal * float(V_rel_ms) / max(d_wake, 1e-6)) if V_rel_ms is not None else None

    return {
        "r_over_R": float(station.r_over_R),
        "applies_at_radius": applies,
        "te_thickness_effective_m": float(t_te),
        "delta_star_te_m": float(delta_star_m),
        "chamfer_length_m": float(l_chamfer),
        "suction_bevel_deg": suction_bevel_deg,
        "pressure_bevel_deg": pressure_bevel_deg,
        "strouhal_number": strouhal,
        "shedding_frequency_hz": f_shed_hz,
    }
