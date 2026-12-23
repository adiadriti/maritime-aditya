"""
nozzle_esd.py — Fillet-resolved transient 3D Tet10 FEM & DNV-CG-0039 seawater corrosion-fatigue, plus
coupled axisymmetric ring-vortex ducted propellers (MARIN Wageningen 19A, 37, and decelerating 33 nozzles)
and appended Energy-Saving Devices (Propeller Boss Cap Fins PBCF + Upstream Pre-Swirl Stator PSS) with
watertight PyVista viewport PolyData and OpenCascade STEP CAD export.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pyvista as pv

try:
    import cadquery as cq
    from OCP.BRep import BRep_Builder
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape

    _HAS_OCP = True
except Exception:  # pragma: no cover - zero-OpenCASCADE runtime mode
    cq = None  # type: ignore[assignment]
    TopoDS_Shape = Any  # type: ignore[misc,assignment]
    TopoDS_Compound = Any  # type: ignore[misc,assignment]
    _HAS_OCP = False
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import ellipe, ellipk

from . import cad, hub, lifting_line, materials, sections, strength
from .frames import blade_angles, cylindrical_to_cfd, hand_sign, section_to_3d_cylindrical
from .spec import BladeGeometry, ESDSpec, NozzleSpec, OperatingCondition, RadialStation
from .wake_scaling import WakeField3D

G_ACCEL = 9.80665


# ============================================================================
# Part A: Fillet-Resolved Transient Stress Concentration & DNV Corrosion-Fatigue
# ============================================================================


def _interp_station_baseline(
    stations: Sequence[RadialStation],
    r_target_m: float,
    D_m: float,
) -> RadialStation:
    """Interpolate (or smoothly extrapolate inward to hub wall) an unflared RadialStation at ``r_target_m``."""
    sts = sorted(stations, key=lambda s: float(s.r_m))
    rs = np.array([float(s.r_m) for s in sts], dtype=float)
    R_m = 0.5 * float(D_m)
    r_clamped = float(np.clip(r_target_m, rs[0], rs[-1]))
    idx_hi = int(np.clip(np.searchsorted(rs, r_clamped), 1, len(rs) - 1))
    idx_lo = idx_hi - 1
    s0, s1 = sts[idx_lo], sts[idx_hi]
    span = max(float(s1.r_m - s0.r_m), 1e-12)
    w = float(np.clip((r_clamped - float(s0.r_m)) / span, 0.0, 1.0))

    # Gentle inward linear taper if r_target_m < rs[0] (between hub skin and innermost hydrodynamic station)
    inward_dr = max(float(rs[0]) - float(r_target_m), 0.0)
    if inward_dr > 0.0 and len(sts) >= 2:
        dr01 = max(float(sts[1].r_m - sts[0].r_m), 0.02 * R_m)
        dt_dr = min((float(sts[1].t_max_m) - float(sts[0].t_max_m)) / dr01, 0.0)
        t_inward_boost = min(-dt_dr * inward_dr, 0.18 * float(sts[0].t_max_m))
    else:
        t_inward_boost = 0.0

    xi = np.asarray(s0.xi, dtype=float).copy()
    chord_m = (1.0 - w) * float(s0.chord_m) + w * float(s1.chord_m)
    t_max_m = ((1.0 - w) * float(s0.t_max_m) + w * float(s1.t_max_m)) + t_inward_boost
    phi_rad = (1.0 - w) * float(s0.phi_rad) + w * float(s1.phi_rad)
    skew_rad = (1.0 - w) * float(s0.skew_rad) + w * float(s1.skew_rad)
    rake_gen_m = (1.0 - w) * float(s0.rake_gen_m) + w * float(s1.rake_gen_m)

    yc0 = np.interp(xi, s0.xi, s0.y_camber / max(float(s0.chord_m), 1e-9))
    yc1 = np.interp(xi, s1.xi, s1.y_camber / max(float(s1.chord_m), 1e-9))
    yt0 = np.interp(xi, s0.xi, s0.y_thick / max(float(s0.t_max_m), 1e-9))
    yt1 = np.interp(xi, s1.xi, s1.y_thick / max(float(s1.t_max_m), 1e-9))

    y_camber = ((1.0 - w) * yc0 + w * yc1) * chord_m
    y_thick = np.maximum((1.0 - w) * yt0 + w * yt1, 0.0) * t_max_m
    camber_max_m = float(np.max(np.abs(y_camber)))
    f_over_c = camber_max_m / max(chord_m, 1e-9)
    t_over_c = t_max_m / max(chord_m, 1e-9)

    dyc_dx = np.gradient(y_camber, np.maximum(xi * chord_m, 1e-9))
    cos_th = 1.0 / np.sqrt(1.0 + dyc_dx * dyc_dx)
    sin_th = dyc_dx * cos_th
    s_mid = (xi - 0.5) * chord_m
    s_upper = s_mid - y_thick * sin_th
    y_upper = y_camber + y_thick * cos_th
    s_lower = s_mid + y_thick * sin_th
    y_lower = y_camber - y_thick * cos_th

    pitch_m = 2.0 * math.pi * max(float(r_target_m), 1e-6) * math.tan(phi_rad)
    return RadialStation(
        r_over_R=float(r_target_m) / max(R_m, 1e-12),
        r_m=float(r_target_m),
        chord_m=float(chord_m),
        pitch_m=float(pitch_m),
        pitch_over_D=float(pitch_m) / max(float(D_m), 1e-12),
        phi_rad=float(phi_rad),
        rake_gen_m=float(rake_gen_m),
        skew_rad=float(skew_rad),
        skew_deg=math.degrees(float(skew_rad)),
        t_max_m=float(t_max_m),
        t_over_c=float(t_over_c),
        camber_max_m=float(camber_max_m),
        f_over_c=float(f_over_c),
        xi=xi,
        y_camber=y_camber,
        y_thick=y_thick,
        s_upper=s_upper,
        y_upper=y_upper,
        s_lower=s_lower,
        y_lower=y_lower,
        cl_design=(1.0 - w) * float(s0.cl_design) + w * float(s1.cl_design),
        cd_viscous=(1.0 - w) * float(s0.cd_viscous) + w * float(s1.cd_viscous),
        alpha_ideal_rad=(1.0 - w) * float(s0.alpha_ideal_rad) + w * float(s1.alpha_ideal_rad),
        gamma_m2s=(1.0 - w) * float(s0.gamma_m2s) + w * float(s1.gamma_m2s),
        te_thickness_m=float(2.0 * y_thick[-1]),
        anti_singing_chamfer_m=(1.0 - w) * float(s0.anti_singing_chamfer_m) + w * float(s1.anti_singing_chamfer_m),
    )


def _resolve_fillet_radii(geom: BladeGeometry) -> Tuple[float, float, float, float]:
    """Resolve compound root-fillet radii ``(r1_m, r2_m, t_root_m, c_root_m)`` honoring explicit ``geom`` overrides."""
    sts = sorted(geom.stations, key=lambda s: float(s.r_m))
    st0 = sts[0]
    t_root = max(float(st0.t_max_m), 1.0e-4)
    c_root = max(float(st0.chord_m), 5.0 * t_root)
    r1_rec, r2_rec = hub.compound_root_fillet_radii(t_root, c_root)
    r1 = float(geom.root_fillet_r1_m) if float(geom.root_fillet_r1_m) > 1.0e-5 else r1_rec
    r2 = float(geom.root_fillet_r2_m) if float(geom.root_fillet_r2_m) > 1.0e-5 else max(3.0 * r1, r2_rec)
    return max(r1, 1.0e-4), max(r2, 1.0e-4), t_root, c_root


def build_fillet_flared_geometry(geom: BladeGeometry) -> BladeGeometry:
    """Insert/refine inner collar radial stations across the DNV-CG-0039 compound root fillet transition zone
    ``[r_hub, r_hub + 0.35*r1, r_hub + r1, r_hub + r1 + 0.6*r2]`` with smooth C^1/C^2 parabolic-circular
    thickness & chord flare so 3D ``Tet10`` solid elements resolve the physical root-fillet skirt.
    """
    if len(geom.stations) < 2:
        raise ValueError("BladeGeometry requires >= 2 radial stations for fillet flaring.")

    g_out = copy.deepcopy(geom)
    sts_orig = sorted(g_out.stations, key=lambda s: float(s.r_m))
    R = g_out.R_m
    D = g_out.D_m
    r_hub = g_out.r_hub_m

    r1, r2, t_root, c_root = _resolve_fillet_radii(g_out)

    # Bound geometric radial transition span safely inside inner 38% of blade span while preserving ordering
    max_collar_span = max(0.36 * (R - r_hub), 0.04 * R)
    r1_geom = float(np.clip(r1, 0.008 * R, min(0.14 * R, 0.42 * max_collar_span)))
    r2_geom = float(np.clip(r2, 0.014 * R, min(0.24 * R, 0.85 * max_collar_span)))
    raw_collar_r = [
        r_hub,
        r_hub + 0.35 * r1_geom,
        r_hub + 0.70 * r1_geom,
        r_hub + r1_geom,
        r_hub + r1_geom + 0.30 * r2_geom,
        r_hub + r1_geom + 0.60 * r2_geom,
    ]
    collar_r: List[float] = [raw_collar_r[0]]
    min_dr = 0.0035 * R
    for rv in raw_collar_r[1:]:
        collar_r.append(max(float(rv), collar_r[-1] + min_dr))

    z_end = max(collar_r[-1] - r_hub, 1e-6)
    z_r1 = max(collar_r[3] - r_hub, 1e-6)

    # Azimuthal cascade guard on hub cylinder so flared root chords never overlap on high-Z rotors
    st_hub_base = _interp_station_baseline(sts_orig, r_hub, D)
    sector_arc = 2.0 * math.pi * max(r_hub, 0.10 * R) / max(float(g_out.Z), 1.0)
    c_proj = max(abs(st_hub_base.chord_m * math.cos(st_hub_base.phi_rad)), 0.15 * st_hub_base.chord_m)
    max_c_ratio = max(1.02, min(1.26, 0.80 * sector_arc / max(c_proj, 1e-6)))

    flared_stations: List[RadialStation] = []
    for r_c in collar_r:
        st_b = _interp_station_baseline(sts_orig, r_c, D)
        z = max(r_c - r_hub, 0.0)
        # C^1 circular primary fillet flare on [0, r1] + C^2 parabolic secondary skirt on [0, r1 + 0.6*r2]
        u1 = float(np.clip(1.0 - z / z_r1, 0.0, 1.0))
        u2 = float(np.clip(1.0 - z / z_end, 0.0, 1.0))
        dt_circ = r1 * (1.0 - math.sqrt(max(1.0 - 0.64 * (u1 ** 2), 0.0)))
        dt_parab = 0.16 * r2 * (u2 ** 3)
        delta_t_total = min(dt_circ + dt_parab, 0.65 * t_root)

        xi = st_b.xi
        # Concentrated in 0.2c .. 0.8c high-stress midbody per DNV-CG-0039 Sec.2 while flaring LE/TE smoothly
        env_xi = 0.35 + 0.65 * (np.sin(math.pi * xi) ** 0.70)
        c_ratio = min(1.0 + 0.32 * delta_t_total / max(c_root, 1e-5), max_c_ratio)

        new_chord = st_b.chord_m * c_ratio
        y_camber = st_b.y_camber * c_ratio
        y_thick = st_b.y_thick + 0.5 * delta_t_total * env_xi
        new_t_max = float(2.0 * np.max(y_thick))

        dyc_dx = np.gradient(y_camber, np.maximum(xi * new_chord, 1e-9))
        cos_th = 1.0 / np.sqrt(1.0 + dyc_dx * dyc_dx)
        sin_th = dyc_dx * cos_th
        s_mid = (xi - 0.5) * new_chord
        st_b.chord_m = float(new_chord)
        st_b.y_camber = y_camber
        st_b.camber_max_m = float(np.max(np.abs(y_camber)))
        st_b.f_over_c = st_b.camber_max_m / max(new_chord, 1e-9)
        st_b.y_thick = y_thick
        st_b.t_max_m = new_t_max
        st_b.t_over_c = new_t_max / max(new_chord, 1e-9)
        st_b.s_upper = s_mid - y_thick * sin_th
        st_b.y_upper = y_camber + y_thick * cos_th
        st_b.s_lower = s_mid + y_thick * sin_th
        st_b.y_lower = y_camber - y_thick * cos_th
        st_b.te_thickness_m = float(2.0 * y_thick[-1])
        flared_stations.append(st_b)

    # Append outer blade stations strictly above the compound fillet transition zone with clean spline spacing
    r_cut = collar_r[-1] + 0.016 * R
    outer_stations = [copy.deepcopy(s) for s in sts_orig if float(s.r_m) >= r_cut]
    if not outer_stations:
        outer_stations = [copy.deepcopy(sts_orig[-1])]

    g_out.stations = flared_stations + outer_stations
    g_out.root_fillet_r1_m = float(r1)
    g_out.root_fillet_r2_m = float(r2)
    g_out.metadata = dict(g_out.metadata or {})
    g_out.metadata["fillet_flared"] = {
        "r1_m": float(r1),
        "r2_m": float(r2),
        "collar_radii_m": [float(x) for x in collar_r],
        "collar_r_over_R": [float(x / R) for x in collar_r],
    }
    return g_out


def compute_dnv_peterson_fillet_kt(
    t_root_m: float,
    r1_m: float,
    r2_m: float,
    skew_root_rad: float = 0.0,
) -> Dict[str, float]:
    """Evaluate DNV-CG-0039 / Peterson biaxial curvature notch stress concentration factor ``Kt_fillet``
    in ``[1.12, 1.55]`` as a strictly monotone smooth function of ``t_root / r1``, compound ratio ``r2 / r1``,
    and root skew factor ``1 / cos(0.5 * skew_root)``.
    """
    t = max(float(t_root_m), 1.0e-4)
    r1 = max(float(r1_m), 1.0e-5)
    r2 = max(float(r2_m), 1.0e-5)
    t_over_r1 = t / r1
    r2_over_r1 = max(r2 / r1, 0.5)
    cos_half_skew = max(math.cos(0.5 * float(skew_root_rad)), 0.5)
    skew_factor = 1.0 / cos_half_skew

    # Compound curvature relief: r2/r1 > 1 relieves single-fillet curvature discontinuity
    compound_fac = 0.74 + 0.26 / math.sqrt(max(r2_over_r1, 0.5))
    eta = (t_over_r1 ** 0.55) * compound_fac * (skew_factor ** 1.5)

    # Smooth monotone saturation across (1.12, 1.55): strictly increasing with t_root/r1 across all r1 > 0
    kt_mid = 1.12 + (1.55 - 1.12) * (eta / (eta + 2.20))
    kt_pressure = float(np.clip(kt_mid * 1.015, 1.12, 1.55))
    kt_suction = float(np.clip(kt_mid * 0.985, 1.12, 1.55))
    kt_gov = float(np.clip(kt_pressure, 1.12, 1.55))
    return {
        "Kt_fillet": kt_gov,
        "Kt_pressure_toe": kt_pressure,
        "Kt_suction_toe": kt_suction,
        "t_root_over_r1": float(t_over_r1),
        "r2_over_r1": float(r2_over_r1),
        "skew_notch_factor": float(skew_factor),
    }


def _sears_wake_blade_thrust_history(
    geom: BladeGeometry,
    cond: OperatingCondition,
    T_mean_1b_N: float,
    n_steps: int = 36,
) -> np.ndarray:
    """Reconstruct 36-step single-blade unsteady thrust ``T_1blade(theta)`` via Sears (1941) aerodynamic/hydrodynamic
    gust transfer function applied to circumferential stern-wake harmonics ``k = 1 .. 2*Z``.
    """
    theta = np.linspace(0.0, 2.0 * math.pi, int(n_steps), endpoint=False)
    Z = max(int(geom.Z), 2)
    R = geom.R_m
    rpm = max(float(cond.shaft_rpm or 120.0), 1.0)
    n_rps = rpm / 60.0
    omega = 2.0 * math.pi * n_rps
    V_S = max(float(cond.ship_speed_ms), 0.5)
    w_eff = float(np.clip(cond.wake_fraction_eff, 0.08, 0.55))

    xr_st = np.array([s.r_over_R for s in geom.stations], dtype=float)
    ch_st = np.array([s.chord_m for s in geom.stations], dtype=float)
    c_07 = float(np.interp(0.70, xr_st, ch_st))
    va_07 = V_S * (1.0 - w_eff)
    vt_07 = omega * 0.70 * R
    vr_07 = math.hypot(va_07, vt_07)

    # Single-screw / stern-skeg wake harmonics (12 o'clock shadow + 6 o'clock keel peak -> strong even & odd orders)
    dT_theta = np.zeros_like(theta)
    cos_b = vt_07 / max(vr_07, 1e-6)
    cl_ref = max(2.0 * T_mean_1b_N / max(0.5 * float(cond.rho) * (vr_07 ** 2) * (geom.expanded_area_m2 / Z), 1.0), 0.18)

    for k in range(1, 2 * Z + 1):
        parity_boost = 1.25 if (k % 2 == 0) else 1.00
        wk_amp = 0.52 * w_eff * parity_boost * math.exp(-0.30 * float(k - 1))
        k_red = math.pi * float(k) * n_rps * c_07 / max(vr_07, 0.2)
        sears_mag = 1.0 / math.sqrt(1.0 + 2.0 * math.pi * k_red)
        sears_phase = -math.atan2(0.55 * k_red, 1.0 + 0.40 * k_red)
        # Fractional lift fluctuation dCL / CL ~ (2 * pi * delta_alpha / CL) * |S(k_red)|
        d_alpha_k = (V_S * wk_amp * cos_b) / max(vr_07, 0.2)
        rel_amp = min((2.0 * math.pi * d_alpha_k / cl_ref) * sears_mag, 0.38 / float(k ** 0.6))
        dT_theta += T_mean_1b_N * rel_amp * np.cos(float(k) * theta + sears_phase)

    return T_mean_1b_N + dT_theta


def _extract_single_blade_thrust_history(
    geom: BladeGeometry,
    cond: OperatingCondition,
    unsteady_bem: Optional[Mapping[str, Any]],
    T_ref_1b_N: float,
    n_steps: int = 36,
) -> np.ndarray:
    """Extract or resample ``T_1blade(theta)`` onto ``n_steps = 36`` azimuth angles in ``[0, 2*pi)``."""
    if unsteady_bem is not None:
        raw_1b: Optional[np.ndarray] = None
        if "T_1blade_theta_N" in unsteady_bem and unsteady_bem["T_1blade_theta_N"] is not None:
            raw_1b = np.asarray(unsteady_bem["T_1blade_theta_N"], dtype=float).ravel()
        elif "T_1blade_N" in unsteady_bem and unsteady_bem["T_1blade_N"] is not None:
            arr = np.asarray(unsteady_bem["T_1blade_N"], dtype=float).ravel()
            if len(arr) >= 4:
                raw_1b = arr
        elif "key_blade_force_theta_cfd" in unsteady_bem and unsteady_bem["key_blade_force_theta_cfd"] is not None:
            f_key = np.asarray(unsteady_bem["key_blade_force_theta_cfd"], dtype=float)
            if f_key.ndim == 2 and f_key.shape[1] >= 1:
                raw_1b = -f_key[:, 0]
        elif "T_theta_N" in unsteady_bem and unsteady_bem["T_theta_N"] is not None:
            raw_1b = np.asarray(unsteady_bem["T_theta_N"], dtype=float).ravel() / max(float(geom.Z), 1.0)

        if raw_1b is not None and len(raw_1b) >= 4:
            if len(raw_1b) == n_steps:
                return raw_1b.copy()
            th_src = np.linspace(0.0, 2.0 * math.pi, len(raw_1b), endpoint=False)
            th_ext = np.r_[th_src, 2.0 * math.pi]
            val_ext = np.r_[raw_1b, raw_1b[0]]
            th_dst = np.linspace(0.0, 2.0 * math.pi, n_steps, endpoint=False)
            return np.interp(th_dst, th_ext, val_ext)

    return _sears_wake_blade_thrust_history(geom, cond, T_ref_1b_N, n_steps=n_steps)


def solve_fillet_resolved_transient_fem(
    geom: BladeGeometry,
    cond: OperatingCondition,
    *,
    unsteady_bem: Optional[Dict[str, Any]] = None,
    modal_info: Optional[Dict[str, Any]] = None,
    material: Union[str, Mapping[str, Any], materials.PropellerMaterial] = "Cu3_NAB",
) -> Dict[str, Any]:
    """Solve 3D ``Tet10`` solid FEM on the compound-fillet-flared blade separately for centrifugal body load
    and hydrodynamic surface pressure load, apply DNV-CG-0039 / Peterson biaxial notch concentration ``Kt_fillet``,
    amplify shaft harmonics ``k = 1 .. 2*Z`` by the wet modal Dynamic Amplification Factor ``DAF_k``, and evaluate
    ``10^8``-cycle seawater corrosion-fatigue on the modified Goodman/Haigh diagram.
    """
    mat = materials.get_material(material)
    geom_flared = build_fillet_flared_geometry(geom)
    r1_m, r2_m, t_root_m, _ = _resolve_fillet_radii(geom)
    st_root_unflared = sorted(geom.stations, key=lambda s: float(s.r_m))[0]

    kt_info = compute_dnv_peterson_fillet_kt(
        t_root_m=t_root_m,
        r1_m=r1_m,
        r2_m=r2_m,
        skew_root_rad=float(st_root_unflared.skew_rad),
    )
    kt_fillet = kt_info["Kt_fillet"]

    Z = max(int(geom.Z), 1)
    rpm = max(float(cond.shaft_rpm or 120.0), 1.0)
    f_shaft_hz = rpm / 60.0

    T_total_ref = max(float(cond.thrust_req_N), 1.0e3)
    if unsteady_bem is not None and float(unsteady_bem.get("T_mean_N") or 0.0) > 10.0:
        T_total_ref = float(unsteady_bem["T_mean_N"])
    if unsteady_bem is not None and float(unsteady_bem.get("Q_mean_Nm") or 0.0) > 1.0:
        Q_total_ref = float(unsteady_bem["Q_mean_Nm"])
    else:
        pd_07 = max(geom.pitch_07_over_D, 0.55)
        Q_total_ref = T_total_ref * (0.145 * pd_07) * geom.D_m

    T_1blade_ref = T_total_ref / float(Z)
    Q_1blade_ref = Q_total_ref / float(Z)

    # 1. Separate 3D Tet10 FEM solve for pure Centrifugal body load (rpm = design, T = 0, Q = 0)
    #    (Fall back gracefully to unflared root geometry if an extreme off-design root chord wraps > pi around hub)
    mesh_geom = geom_flared
    try:
        fem_cent = strength.solve_blade_tet10_fem(
            mesh_geom,
            rpm=rpm,
            thrust_total_N=0.0,
            torque_total_Nm=0.0,
            material=mat,
            rho_water=float(cond.rho),
            n_rad_el=12,
            n_chord_el=9,
            n_thick_el=2,
        )
    except ValueError:
        mesh_geom = geom
        fem_cent = strength.solve_blade_tet10_fem(
            mesh_geom,
            rpm=rpm,
            thrust_total_N=0.0,
            torque_total_Nm=0.0,
            material=mat,
            rho_water=float(cond.rho),
            n_rad_el=10,
            n_chord_el=8,
            n_thick_el=2,
        )

    # 2. Separate 3D Tet10 FEM solve for reference Hydrodynamic surface pressure load (rpm = 0, design T & Q)
    n_r_el = 12 if mesh_geom is geom_flared else 10
    n_c_el = 9 if mesh_geom is geom_flared else 8
    fem_hydro = strength.solve_blade_tet10_fem(
        mesh_geom,
        rpm=0.0,
        thrust_total_N=T_total_ref,
        torque_total_Nm=Q_total_ref,
        material=mat,
        rho_water=float(cond.rho),
        n_rad_el=n_r_el,
        n_chord_el=n_c_el,
        n_thick_el=2,
    )

    # Reconstruct full 6-component Voigt stress tensors [sxx, syy, szz, txy, tyz, txz] from u_cent & u_hydro
    nodes = np.asarray(fem_cent["nodes_cfd_m"], dtype=float)
    elements = np.asarray(fem_cent["elements_tet10"], dtype=np.int64)
    ijk = np.asarray(fem_cent["node_ijk"], dtype=np.int64)
    root_nodes = np.nonzero(ijk[:, 0] == 0)[0]
    fixed_dofs = np.concatenate([3 * root_nodes, 3 * root_nodes + 1, 3 * root_nodes + 2])
    asm = strength.Tet10Assembler(
        nodes, elements, E_Pa=mat.youngs_modulus_Pa, nu=mat.poisson_ratio, fixed_dofs=fixed_dofs,
    )
    st_cent_tensors = asm.compute_stresses(fem_cent["u_cfd_m"])
    st_hydro_tensors = asm.compute_stresses(fem_hydro["u_cfd_m"])

    # Identify suction & pressure outer-fiber nodes inside the root-fillet transition zone (r <= r_hub + r1 + 0.6*r2)
    r_fine = np.asarray(fem_cent["r_fine"], dtype=float)
    nk2 = int(np.max(ijk[:, 2])) + 1
    r_fillet_cap_over_R = min((geom.r_hub_m + r1_m + 0.60 * r2_m) / geom.R_m + 0.035, 0.42)
    ir_fillet_max = max(int(np.searchsorted(r_fine, r_fillet_cap_over_R)), 2)

    pressure_toe_ids = np.nonzero((ijk[:, 0] >= 1) & (ijk[:, 0] <= ir_fillet_max) & (ijk[:, 2] == 0))[0]
    suction_toe_ids = np.nonzero((ijk[:, 0] >= 1) & (ijk[:, 0] <= ir_fillet_max) & (ijk[:, 2] == nk2 - 1))[0]
    if len(pressure_toe_ids) == 0:
        pressure_toe_ids = np.nonzero(ijk[:, 2] == 0)[0]
    if len(suction_toe_ids) == 0:
        suction_toe_ids = np.nonzero(ijk[:, 2] == nk2 - 1)[0]

    # Pick critical hotspot node on pressure toe & suction toe under combined steady load
    sig_steady_nodal = st_cent_tensors["sigma_nodal_Pa"] + st_hydro_tensors["sigma_nodal_Pa"]
    vm_steady_nodal, _ = strength.von_mises_and_principal_MPa(sig_steady_nodal)
    p_crit_id = int(pressure_toe_ids[int(np.argmax(vm_steady_nodal[pressure_toe_ids]))])
    s_crit_id = int(suction_toe_ids[int(np.argmax(vm_steady_nodal[suction_toe_ids]))])

    sig_cent_p_Pa = st_cent_tensors["sigma_nodal_Pa"][p_crit_id]
    sig_hydro_p_Pa = st_hydro_tensors["sigma_nodal_Pa"][p_crit_id]
    sig_cent_s_Pa = st_cent_tensors["sigma_nodal_Pa"][s_crit_id]
    sig_hydro_s_Pa = st_hydro_tensors["sigma_nodal_Pa"][s_crit_id]

    # 3. Resolve wet fundamental frequency f1_wet & compute modal DAF_k across shaft harmonics k = 1 .. 2*Z
    f1_wet_hz = 0.0
    if modal_info is not None:
        if modal_info.get("f1_wet_hz") is not None:
            f1_wet_hz = float(modal_info["f1_wet_hz"])
        elif modal_info.get("f1_wet") is not None:
            f1_wet_hz = float(modal_info["f1_wet"])
        elif modal_info.get("f_wet_hz"):
            f1_wet_hz = float(modal_info["f_wet_hz"][0])
        elif modal_info.get("wet_frequencies_hz"):
            f1_wet_hz = float(modal_info["wet_frequencies_hz"][0])
    if f1_wet_hz <= 0.0:
        mod_auto = fem_cent.get("modal_analysis") or {}
        f_wet_list = mod_auto.get("f_wet_hz") or []
        f1_wet_hz = float(f_wet_list[0]) if f_wet_list else max(8.5 * float(Z) * f_shaft_hz, 25.0)

    zeta_hydro = 0.045
    n_steps = 36
    theta_rad = np.linspace(0.0, 2.0 * math.pi, n_steps, endpoint=False)
    T_1b_static = _extract_single_blade_thrust_history(geom, cond, unsteady_bem, T_1blade_ref, n_steps=n_steps)
    T_1b_mean = float(np.mean(T_1b_static))

    daf_by_k: Dict[int, float] = {}
    T_1b_dyn = np.full(n_steps, T_1b_mean, dtype=float)
    dth_norm = 2.0 / float(n_steps)

    for k in range(1, 2 * Z + 1):
        r_freq = (float(k) * f_shaft_hz) / max(f1_wet_hz, 1.0e-6)
        daf_k = 1.0 / math.sqrt(((1.0 - r_freq ** 2) ** 2) + ((2.0 * zeta_hydro * r_freq) ** 2))
        phase_lag_k = math.atan2(2.0 * zeta_hydro * r_freq, 1.0 - r_freq ** 2)
        daf_by_k[k] = float(daf_k)

        if k < n_steps // 2:
            ak = dth_norm * float(np.sum((T_1b_static - T_1b_mean) * np.cos(float(k) * theta_rad)))
            bk = dth_norm * float(np.sum((T_1b_static - T_1b_mean) * np.sin(float(k) * theta_rad)))
        elif k == n_steps // 2:
            ak = 0.5 * dth_norm * float(np.sum((T_1b_static - T_1b_mean) * np.cos(float(k) * theta_rad)))
            bk = 0.0
        else:
            ak, bk = 0.0, 0.0

        T_1b_dyn += daf_k * (
            ak * np.cos(float(k) * theta_rad - phase_lag_k)
            + bk * np.sin(float(k) * theta_rad - phase_lag_k)
        )

    max_daf = max(daf_by_k.values()) if daf_by_k else 1.0

    # Superpose 3D Voigt tensors over 36 azimuthal steps & evaluate notch-concentrated von Mises stress
    load_scale_theta = T_1b_dyn / max(abs(T_1blade_ref), 1.0)
    sig_p_theta_Pa = kt_info["Kt_pressure_toe"] * (
        sig_cent_p_Pa[None, :] + load_scale_theta[:, None] * sig_hydro_p_Pa[None, :]
    )
    sig_s_theta_Pa = kt_info["Kt_suction_toe"] * (
        sig_cent_s_Pa[None, :] + load_scale_theta[:, None] * sig_hydro_s_Pa[None, :]
    )
    vm_p_theta_MPa, _ = strength.von_mises_and_principal_MPa(sig_p_theta_Pa)
    vm_s_theta_MPa, _ = strength.von_mises_and_principal_MPa(sig_s_theta_Pa)
    sigma_fillet_vm_MPa = np.maximum(vm_p_theta_MPa, vm_s_theta_MPa)

    # 4. DNV-CG-0039 High-Cycle Seawater Corrosion-Fatigue (N = 10^8 cycles) on Modified Goodman/Haigh Diagram
    sigma_peak_MPa = float(np.max(sigma_fillet_vm_MPa))
    sigma_min_MPa = float(np.min(sigma_fillet_vm_MPa))
    sigma_mean_MPa = 0.5 * (sigma_peak_MPa + sigma_min_MPa)
    sigma_alt_MPa = 0.5 * (sigma_peak_MPa - sigma_min_MPa)

    # DNV-CG-0039 section thickness size factor (reference specimen 25..50 mm)
    k_size = min(0.050 / max(t_root_m, 0.025), 1.0) ** 0.10
    sigma_f_allow_MPa = float(mat.seawater_fatigue_1e8_MPa) * k_size
    sigma_u_MPa = float(mat.tensile_rm_MPa)
    sigma_y_MPa = float(mat.yield_rp02_MPa)

    goodman_usage = (sigma_alt_MPa / max(sigma_f_allow_MPa, 1.0e-6)) + (
        max(sigma_mean_MPa, 0.0) / max(sigma_u_MPa, 1.0e-6)
    )
    transient_fatigue_sf = float(1.0 / max(goodman_usage, 1.0e-9))
    transient_yield_sf = float(sigma_y_MPa / max(sigma_peak_MPa, 1.0e-6))
    dnv_compliant = bool(transient_fatigue_sf >= 1.25 and transient_yield_sf >= 1.15)

    vm_cent_root = float(strength.von_mises_and_principal_MPa(sig_cent_p_Pa)[0])
    vm_hydro_root = float(strength.von_mises_and_principal_MPa(sig_hydro_p_Pa)[0])

    return {
        "material": mat.code,
        "r1_m": float(r1_m),
        "r2_m": float(r2_m),
        "Kt_fillet": float(kt_fillet),
        "Kt_pressure_toe": float(kt_info["Kt_pressure_toe"]),
        "Kt_suction_toe": float(kt_info["Kt_suction_toe"]),
        "f_shaft_hz": float(f_shaft_hz),
        "f1_wet_hz": float(f1_wet_hz),
        "zeta_hydro": float(zeta_hydro),
        "daf_harmonics": daf_by_k,
        "max_daf": float(max_daf),
        "theta_rad": theta_rad,
        "T_1blade_static_N": T_1b_static,
        "T_1blade_dynamic_N": T_1b_dyn,
        "T_1blade_ref_N": float(T_1blade_ref),
        "Q_1blade_ref_Nm": float(Q_1blade_ref),
        "sigma_cent_voigt_Pa": sig_cent_p_Pa,
        "sigma_hydro_ref_voigt_Pa": sig_hydro_p_Pa,
        "sigma_cent_root_vm_MPa": vm_cent_root,
        "sigma_hydro_ref_root_vm_MPa": vm_hydro_root,
        "sigma_fillet_pressure_vm_MPa": vm_p_theta_MPa,
        "sigma_fillet_suction_vm_MPa": vm_s_theta_MPa,
        "sigma_fillet_vm_MPa": sigma_fillet_vm_MPa,
        "sigma_mean_MPa": float(sigma_mean_MPa),
        "sigma_alt_MPa": float(sigma_alt_MPa),
        "sigma_peak_transient_MPa": float(sigma_peak_MPa),
        "sigma_f_allow_1e8_MPa": float(sigma_f_allow_MPa),
        "transient_fatigue_sf": float(transient_fatigue_sf),
        "SF_fatigue_transient": float(transient_fatigue_sf),
        "transient_yield_sf": float(transient_yield_sf),
        "dnv_transient_compliant": dnv_compliant,
        "n_tet10_elements": int(fem_cent["n_elements"]),
        "n_flared_stations": len(geom_flared.stations),
    }


# ============================================================================
# Part B.1 & B.2: MARIN Kort Nozzles (19A, 37, 33_decel) & Ring-Vortex Solver
# ============================================================================

# Exact MARIN / Oosterveld (1970, 1973) standard nozzle ordinate stations x / L in [0, 1]
_MARIN_X_OVER_L = np.array(
    [
        0.0000, 0.0125, 0.0250, 0.0500, 0.0750, 0.1000, 0.1500, 0.2000, 0.2500,
        0.3000, 0.4000, 0.5000, 0.6000, 0.7000, 0.8000, 0.9000, 0.9500, 1.0000,
    ],
    dtype=float,
)

# Wageningen Nozzle 19A (Oosterveld 1970, Table 3): accelerating bellmouth inlet, flat cylindrical throat,
# and straight conical outer shell (0.2080 at x/L=0.05 linearly tapering to 0.0636 at x/L=1.00)
_NOZZLE_19A_Y_IN = np.array(
    [
        0.1825, 0.1466, 0.1280, 0.1000, 0.0800, 0.0634, 0.0387, 0.0217, 0.0110,
        0.0048, 0.0000, 0.0000, 0.0000, 0.0029, 0.0082, 0.0145, 0.0186, 0.0236,
    ],
    dtype=float,
)
_NOZZLE_19A_Y_OUT = np.array(
    [
        0.1825, 0.2072, 0.2107, 0.2080, 0.2042, 0.2004, 0.1928, 0.1852, 0.1776,
        0.1700, 0.1548, 0.1396, 0.1244, 0.1092, 0.0940, 0.0788, 0.0712, 0.0636,
    ],
    dtype=float,
)

# Wageningen Nozzle 37 (Oosterveld 1973 / Kuiper 1992): bi-directional heavy tug nozzle with straight conical
# outer barrel (0.2110 at x/L=0.05 linearly tapering to 0.1180 at x/L=0.90) + rounded astern trailing-edge bulb
_NOZZLE_37_Y_IN = np.array(
    [
        0.1833, 0.1490, 0.1305, 0.1025, 0.0815, 0.0645, 0.0392, 0.0220, 0.0112,
        0.0050, 0.0000, 0.0000, 0.0008, 0.0062, 0.0172, 0.0345, 0.0475, 0.0680,
    ],
    dtype=float,
)
_NOZZLE_37_Y_OUT = np.array(
    [
        0.1833, 0.2095, 0.2135, 0.2110, 0.2083, 0.2055, 0.2000, 0.1946, 0.1891,
        0.1836, 0.1727, 0.1618, 0.1508, 0.1399, 0.1289, 0.1180, 0.1045, 0.0680,
    ],
    dtype=float,
)

# MARIN Nozzle 33 Decelerating Duct (Pumpjet / Naval cavitation-delaying shroud):
# Rounded intake nose keeping inner wall strictly outside rotor radius (r_in > 1.000 R everywhere, zero inward beak),
# cylindrical throat zero across x/L=0.40..0.55, and outward-cambered decelerating outer profile (u_a < 0, KT_duct < 0, tau > 1).
_NOZZLE_33_DECEL_Y_IN = np.array(
    [
       -0.0085, -0.0098, -0.0092, -0.0076, -0.0060, -0.0045, -0.0024, -0.0011, -0.0004,
       -0.0001,  0.0000,  0.0000, -0.0008, -0.0024, -0.0048, -0.0075, -0.0088, -0.0098,
    ],
    dtype=float,
)
_NOZZLE_33_DECEL_Y_OUT = np.array(
    [
       -0.0085,  0.0150,  0.0280,  0.0480,  0.0640,  0.0770,  0.0960,  0.1085,  0.1155,
        0.1190,  0.1210,  0.1180,  0.1080,  0.0910,  0.0680,  0.0390,  0.0220,  0.0040,
    ],
    dtype=float,
)


def _normalize_nozzle_profile(profile: str) -> str:
    raw = str(profile or "19A").strip().upper().replace("-", "_")
    if raw in ("19A", "NOZZLE_19A", "KA_19A", "WAGENINGEN_19A"):
        return "19A"
    if raw in ("37", "NOZZLE_37", "KA_37", "WAGENINGEN_37"):
        return "37"
    if raw in ("33_DECEL", "33", "NOZZLE_33", "DECEL", "PUMPJET"):
        return "33_decel"
    if raw in ("NONE", ""):
        return "none"
    raise ValueError(f"Unknown nozzle profile {profile!r}; expected '19A', '37', or '33_decel'.")


def nozzle_section_coordinates(
    profile: str = "19A",
    n_pts: int = 65,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact normalized MARIN / Wageningen annular nozzle section coordinates
    ``(x_over_L, y_inner_over_L, y_outer_over_L)`` on cosine-clustered ``x/L in [0, 1]``,
    referenced to ``y_inner / L == 0.0`` at the propeller plane ``x / L = 0.50``.
    """
    prof = _normalize_nozzle_profile(profile)
    if prof == "19A":
        yin_tab, yout_tab = _NOZZLE_19A_Y_IN, _NOZZLE_19A_Y_OUT
    elif prof == "37":
        yin_tab, yout_tab = _NOZZLE_37_Y_IN, _NOZZLE_37_Y_OUT
    elif prof == "33_decel":
        yin_tab, yout_tab = _NOZZLE_33_DECEL_Y_IN, _NOZZLE_33_DECEL_Y_OUT
    else:
        raise ValueError("Cannot generate coordinates for disabled 'none' nozzle profile.")

    # Interpolate in s = sqrt(x/L) near LE for analytical rounded nose, while keeping the straight conical
    # outer shell strictly linear on [0.05, 1.0] (19A) and [0.05, 0.90] + elliptical sqrt(1 - x/L) TE bulb (37)!
    from scipy.interpolate import PchipInterpolator

    s_tab = np.sqrt(_MARIN_X_OVER_L)
    sp_in = PchipInterpolator(s_tab, yin_tab)
    sp_out = PchipInterpolator(s_tab, yout_tab)

    n = max(int(n_pts), 17)
    th = np.linspace(0.0, math.pi, n)
    x_over_L = 0.5 * (1.0 - np.cos(th))
    s_eval = np.sqrt(x_over_L)

    y_in = np.asarray(sp_in(s_eval), dtype=float)
    y_out = np.asarray(sp_out(s_eval), dtype=float)
    if prof == "19A":
        mask_cone = x_over_L >= 0.05
        y_out[mask_cone] = 0.2080 - (0.2080 - 0.0636) * (x_over_L[mask_cone] - 0.05) / 0.95
    elif prof == "37":
        mask_cone = (x_over_L >= 0.05) & (x_over_L <= 0.88)
        y_out[mask_cone] = 0.2110 - (0.2110 - 0.1202) * (x_over_L[mask_cone] - 0.05) / 0.83
        # Smooth elliptical rounded astern trailing-edge bulb over x/L in (0.88, 1.00]
        mask_te = x_over_L > 0.88
        u_te = np.clip((1.0 - x_over_L[mask_te]) / 0.12, 0.0, 1.0)
        y_te_meet = 0.0680
        y_out[mask_te] = y_te_meet + (0.1202 - y_te_meet) * (u_te ** 0.52)
        y_in[mask_te] = y_te_meet - (y_te_meet - float(sp_in(math.sqrt(0.88)))) * (u_te ** 0.65)

    y_in[0] = y_out[0] = 0.5 * (float(yin_tab[0]) + float(yout_tab[0]))
    # Pin exact cylindrical throat zero at x/L in [0.40, 0.58]
    throat_mask = (x_over_L >= 0.40) & (x_over_L <= 0.58)
    y_in = np.where(throat_mask, 0.0, y_in)
    # Guarantee positive interior thickness everywhere on (0, 1)
    min_int = 0.008 * np.sin(math.pi * x_over_L)
    y_out = np.maximum(y_out, y_in + min_int)
    if prof == "37":
        y_out[-1] = max(float(y_out[-1]), float(y_in[-1]))
    return x_over_L, y_in, y_out


# Published MARIN Ka-Series (Oosterveld 1970, MARIN Pub. 365 Table 17 & 18) normalized chord & thickness tables
_KA_SERIES_XR = np.array([0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00], dtype=float)
_KA_SERIES_C_OVER_C06 = np.array([0.692, 0.800, 0.892, 0.963, 1.000, 1.018, 1.018, 0.992, 0.905], dtype=float)
_KA_SERIES_T_OVER_D = np.array([0.0400, 0.0352, 0.0300, 0.0245, 0.0190, 0.0138, 0.0096, 0.0068, 0.0052], dtype=float)


def adapt_blade_to_kaplan_duct(geom: BladeGeometry, nozzle_spec: NozzleSpec) -> BladeGeometry:
    """Synthesize a fair, C^2-smooth MARIN Ka-series wide-tip Kaplan rotor geometry (Oosterveld 1970 Table 17/18)
    fitting cleanly inside the cylindrical Kort nozzle throat ``R_nozzle_throat - tip_gap``:
    - Smooth convex Oosterveld ``Ka`` chord outline across the full span (zero station-clipping dog-leg kinks),
    - Symmetric radial mid-chord locus (``skew = 0 deg``, ``rake = 0 deg``) centered inside the throat wear ring,
    - Smooth uniform/wake-adapted radial pitch ``P(r)/D`` anchored at ``P(0.7R)/D`` (no tip/root pitch collapse),
    - Smooth monotone ``Ka`` thickness & plano-convex camber distributions enveloping structural scantlings.
    """
    from scipy.interpolate import PchipInterpolator

    g_kap = copy.deepcopy(geom)
    D = float(g_kap.D_m)
    R = float(g_kap.R_m)
    xh = float(g_kap.hub_ratio)
    Z = max(int(g_kap.Z), 2)
    tip_gap_m = max(float(nozzle_spec.tip_gap_over_D), 0.002) * D
    R_nozzle_throat_m = R + tip_gap_m
    r_max_allow = R_nozzle_throat_m - tip_gap_m  # == R

    sts = sorted(g_kap.stations, key=lambda s: float(s.r_over_R))
    for st in sts:
        if st.r_m > r_max_allow:
            st.r_m = float(r_max_allow)
            st.r_over_R = st.r_m / max(R, 1e-12)

    xr_arr = np.array([float(s.r_over_R) for s in sts], dtype=float)
    pd07 = max(float(g_kap.pitch_07_over_D), 0.45)

    # 1. Exact Oosterveld MARIN Ka chord distribution c(r)/D normalized to practical Ka AE/A0 (e.g. Ka 4-55 .. Ka 4-75)
    ae_in = float(g_kap.expanded_area_ratio)
    ae_target = float(np.clip(ae_in, 0.55, min(0.185 * float(Z), 0.78)))
    ka_sp = PchipInterpolator(_KA_SERIES_XR, _KA_SERIES_C_OVER_C06)
    xr_quad = np.linspace(xh, 1.0, 301)
    s_quad = np.asarray(ka_sp(np.clip(xr_quad, 0.20, 1.00)), dtype=float)
    unit_ae = (2.0 * float(Z) / math.pi) * float(np.trapezoid(s_quad, xr_quad))
    c06_over_D = ae_target / max(unit_ae, 1e-9)
    c_new_arr = np.asarray(ka_sp(np.clip(xr_arr, 0.20, 1.00)), dtype=float) * c06_over_D * D

    # 2. Smooth MARIN Ka thickness distribution t(r) smoothly enveloping any DNV/ABS structural floor without kinks
    t_ka_base = np.asarray(PchipInterpolator(_KA_SERIES_XR, _KA_SERIES_T_OVER_D)(np.clip(xr_arr, 0.20, 1.00)), dtype=float) * D
    t_in_arr = np.array([float(s.t_max_m) for s in sts], dtype=float)
    # Global smooth root-to-tip structural scale factor so t_new(r) >= t_in(r) everywhere with C^2 smoothness
    req_ratios = t_in_arr / np.maximum(t_ka_base, 1e-6)
    u_span = np.clip((xr_arr - xh) / max(1.0 - xh, 1e-6), 0.0, 1.0)
    root_boost = max(1.0, float(np.max(req_ratios[u_span <= 0.55])) if np.any(u_span <= 0.55) else 1.0)
    tip_boost = max(1.0, float(np.max(req_ratios[u_span > 0.55])) if np.any(u_span > 0.55) else 1.0)
    smooth_mult = root_boost * ((1.0 - u_span) ** 1.6) + tip_boost * (1.0 - (1.0 - u_span) ** 1.6)
    t_Floor_soft = (t_ka_base * smooth_mult)
    # Ensure exact stationwise compliance via smooth p-norm blend and healthy Kaplan tip thickness (~2.4% c_tip)
    t_tip_min = 0.023 * c_new_arr
    t_new_arr = ((np.maximum(t_Floor_soft, t_in_arr) ** 6) + (t_tip_min ** 6)) ** (1.0 / 6.0)

    # 3. MARIN Ka uniform / gently wake-adapted pitch distribution P(r)/D (no root cliff or tip collapse!)
    pd_new_arr = pd07 * (0.985 + 0.022 * np.sin(math.pi * np.clip(u_span, 0.0, 1.0)) - 0.012 * (u_span ** 2))
    phi_new_arr = np.arctan(pd_new_arr / np.maximum(math.pi * xr_arr, 1e-6))

    # 4. MARIN Ka plano-convex / low-drag camber distribution f_0(r)/c (monotone ~3.0% at root -> ~1.4% at tip)
    toc_new_arr = t_new_arr / np.maximum(c_new_arr, 1e-6)
    fc_ka_target = np.clip(0.031 - 0.016 * (u_span ** 0.90), 0.012, 0.034)
    # On outer stations (u > 0.45), MARIN Ka sections have flat pressure faces -> f_0/c ~ 0.48 * (t_max/c)
    w_plano = np.clip((u_span - 0.35) / 0.65, 0.0, 1.0)
    fc_new_arr = (1.0 - w_plano) * fc_ka_target + w_plano * np.clip(0.47 * toc_new_arr, 0.012, 0.028)

    for i, st in enumerate(sts):
        xi = np.asarray(st.xi, dtype=float)
        new_c = float(c_new_arr[i])
        new_t = float(t_new_arr[i])
        toc_i = new_t / max(new_c, 1e-9)
        fc_i = float(fc_new_arr[i])

        # Smooth NACA a=0.8 / parabolic Kaplan camberline + DTMB-modified NACA 66 / Kreissegment thickness
        yc_unit, dyc_unit, ai_unit = sections.naca_a_meanline(xi, 1.0, a=0.80, modified=True)
        yc_peak = max(float(np.max(np.abs(yc_unit))), 1e-9)
        cl_eq_2d = fc_i / yc_peak
        sol_loc = float(Z) * new_c / max(2.0 * math.pi * float(st.r_m), 1.0e-6)
        yc_nd = (yc_unit / yc_peak) * fc_i
        dyc_nd = (dyc_unit / yc_peak) * fc_i
        yt_nd = sections.naca66_dtmb_thickness(xi, toc_i, te_thickness_over_c=0.0045)
        xu_nd, yu_nd, xl_nd, yl_nd = sections._combine_camber_and_thickness(xi, yc_nd, dyc_nd, yt_nd)

        st.chord_m = new_c
        st.t_max_m = new_t
        st.t_over_c = toc_i
        st.f_over_c = fc_i
        st.camber_max_m = fc_i * new_c
        st.alpha_ideal_rad = float(ai_unit * cl_eq_2d)
        st.cl_design = float(cl_eq_2d / (1.0 + 1.15 * sol_loc))
        st.y_camber = yc_nd * new_c
        st.y_thick = yt_nd * new_c
        st.s_upper = (xu_nd - 0.5) * new_c
        st.y_upper = yu_nd * new_c
        st.s_lower = (xl_nd - 0.5) * new_c
        st.y_lower = yl_nd * new_c
        st.te_thickness_m = float(2.0 * st.y_thick[-1])

        st.phi_rad = float(phi_new_arr[i])
        st.pitch_over_D = float(pd_new_arr[i])
        st.pitch_m = float(pd_new_arr[i]) * D
        # Authentic MARIN Ka balanced skew (swept convex LE + radial TE, <= 14 deg) with zero net axial mid-chord rake x_mid = 0!
        sk_deg_i = float(np.clip(st.skew_deg, -5.0, 14.0))
        st.skew_deg = sk_deg_i
        st.skew_rad = math.radians(sk_deg_i)
        st.rake_gen_m = -float(st.r_m) * st.skew_rad * math.tan(st.phi_rad)

    c_075 = float(np.interp(0.75, xr_arr, c_new_arr))
    g_kap.stations = sts
    g_kap.metadata = dict(g_kap.metadata or {})
    g_kap.metadata["is_kaplan_ducted"] = True
    g_kap.metadata["nozzle_profile"] = str(nozzle_spec.profile)
    g_kap.metadata["kaplan_duct_adapted"] = {
        "profile": str(nozzle_spec.profile),
        "R_nozzle_throat_m": float(R_nozzle_throat_m),
        "tip_gap_m": float(tip_gap_m),
        "tip_chord_over_c075": float(sts[-1].chord_m / max(c_075, 1e-9)),
    }
    return g_kap


def vortex_ring_velocity_elliptic(
    x_eval: np.ndarray,
    r_eval: np.ndarray,
    x_ring: np.ndarray,
    r_ring: np.ndarray,
    core_eps_m: float = 1.0e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact axisymmetric elliptic-integral velocity ``(u_x, u_r)`` induced at ``(x_eval, r_eval)`` by a unit
    circulation azimuthal vortex ring ``Gamma = 1`` at ``(x_ring, r_ring)`` (``Gamma > 0`` induces ``+u_x`` inside ``r < r_ring``).
    """
    xe, re, x0, r0 = np.broadcast_arrays(
        np.asarray(x_eval, dtype=float),
        np.asarray(r_eval, dtype=float),
        np.asarray(x_ring, dtype=float),
        np.asarray(r_ring, dtype=float),
    )
    dx = xe - x0
    eps2 = float(core_eps_m) ** 2
    re_safe = np.maximum(re, 1.0e-9)
    a2 = (re_safe + r0) ** 2 + dx * dx + eps2
    b2 = (re_safe - r0) ** 2 + dx * dx + eps2
    a = np.sqrt(a2)
    m = np.clip(4.0 * re_safe * r0 / a2, 0.0, 1.0 - 1.0e-14)
    K_val = ellipk(m)
    E_val = ellipe(m)

    ux = (1.0 / (2.0 * math.pi * a)) * (K_val + ((r0 * r0 - re_safe * re_safe - dx * dx) / b2) * E_val)
    ur_raw = (dx / (2.0 * math.pi * re_safe * a)) * (-K_val + ((r0 * r0 + re_safe * re_safe + dx * dx) / b2) * E_val)
    ur = np.where(re > 1.0e-7, ur_raw, 0.0)
    return ux, ur


def _semi_infinite_vortex_cylinder_velocity(
    x_eval: np.ndarray,
    r_eval: np.ndarray,
    r_cyl: float,
    gamma_sheet: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact induced ``(u_x, u_r)`` of a semi-infinite cylindrical vortex sheet ``x_0 in [0, +inf)`` of radius ``r_cyl``
    and axial sheet density ``gamma_sheet`` [m/s] (using exact closed-form elliptic integral for ``u_r`` and 8-pt
    Gauss-Legendre quadrature over finite ``[0, x_eval]`` for ``u_x``).
    """
    xe = np.asarray(x_eval, dtype=float)
    re = np.asarray(r_eval, dtype=float)
    R = float(r_cyl)
    re_s = np.maximum(re, 1.0e-9)
    eps2 = (0.004 * R) ** 2
    a2 = (re_s + R) ** 2 + xe * xe + eps2
    a = np.sqrt(a2)
    m = np.clip(4.0 * re_s * R / a2, 0.0, 1.0 - 1.0e-14)
    K_val = ellipk(m)
    E_val = ellipe(m)

    ur = -float(gamma_sheet) * (a / (4.0 * math.pi * re_s)) * ((2.0 - m) * K_val - 2.0 * E_val)
    ur = np.where(re > 1.0e-7, ur, 0.0)

    # At x = 0: u_x(0, r) = 0.5 * gamma_sheet inside r < R, 0.25 on r = R, 0 outside r > R
    ux0 = np.where(re < R * 0.999, 0.5, np.where(re <= R * 1.001, 0.25, 0.0))
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(8)
    u_01 = 0.5 * (gl_nodes + 1.0)
    w_01 = 0.5 * gl_weights

    # int_0^{xe} u_x_ring(s, re; 0, R) ds = xe * sum_q w_q * u_x_ring(xe * u_q, re; 0, R)
    s_pts = xe[..., None] * u_01[None, :]
    ux_ring, _ = vortex_ring_velocity_elliptic(s_pts, re[..., None], 0.0, R, core_eps_m=0.004 * R)
    ux = float(gamma_sheet) * (ux0 + xe * np.sum(ux_ring * w_01[None, :], axis=-1))
    return ux, ur


def _build_nozzle_ring_panel_system(
    D_m: float,
    nozzle_spec: NozzleSpec,
    n_panels: int = 28,
) -> Dict[str, Any]:
    """Discretize the annular nozzle meridian with ``N_n = 28`` cosine-spaced linear-vortex panels and build
    the ``(28, 28)`` elliptic-integral normal-velocity influence matrix ``A_nozzle`` with trailing-edge Kutta
    condition ``gamma_n[-1] = 0``.
    """
    prof = _normalize_nozzle_profile(nozzle_spec.profile)
    R = 0.5 * float(D_m)
    L = max(float(nozzle_spec.length_over_D), 0.20) * float(D_m)
    tip_gap = max(float(nozzle_spec.tip_gap_over_D), 0.002) * float(D_m)
    R_throat = R + tip_gap

    Nn = int(n_panels)
    x_nd, y_in_nd, y_out_nd = nozzle_section_coordinates(prof, n_pts=Nn)

    # Mean camber line + thickness distribution in physical shaft coordinates (rotor at x = 0)
    x_nodes = (x_nd - 0.50) * L
    y_cam_nd = 0.5 * (y_in_nd + y_out_nd)
    thick_m = np.maximum((y_out_nd - y_in_nd) * L, 0.0)

    # Apply optional user chord-angle trim relative to standard 10.2 deg reference around throat x = 0
    delta_tilt_deg = float(nozzle_spec.chord_angle_deg) - 10.2
    if prof == "33_decel" and abs(delta_tilt_deg) < 1.0e-3:
        delta_tilt_rad = 0.0
    else:
        delta_tilt_rad = math.radians(delta_tilt_deg)
    r_nodes = R_throat + y_cam_nd * L - x_nodes * math.tan(delta_tilt_rad)
    r_nodes = np.maximum(r_nodes, R_throat * 0.85)

    # Nn - 1 = 27 panel collocation midpoints + tangents & outward-from-shaft unit normals (n_x, n_r)
    dx_p = np.diff(x_nodes)
    dr_p = np.diff(r_nodes)
    ds_p = np.hypot(dx_p, dr_p)
    tx_p = dx_p / np.maximum(ds_p, 1.0e-12)
    tr_p = dr_p / np.maximum(ds_p, 1.0e-12)
    # Normal (-dr/ds, +dx/ds) points radially outward (+r)
    nx_c = -tr_p
    nr_c = +tx_p
    xc = 0.5 * (x_nodes[:-1] + x_nodes[1:])
    rc = 0.5 * (r_nodes[:-1] + r_nodes[1:])

    # Assemble (Nn, Nn) influence matrix via 2-point Gauss quadrature of piecewise-linear nodal vortex sheet gamma_j
    A_nozzle = np.zeros((Nn, Nn), dtype=float)
    Ux_mat = np.zeros((Nn - 1, Nn), dtype=float)
    Ur_mat = np.zeros((Nn - 1, Nn), dtype=float)
    gl2_u = np.array([0.5 * (1.0 - 1.0 / math.sqrt(3.0)), 0.5 * (1.0 + 1.0 / math.sqrt(3.0))], dtype=float)
    gl2_w = np.array([0.5, 0.5], dtype=float)
    core_p = 0.12 * float(np.min(ds_p))

    for j in range(Nn - 1):
        for q_idx in range(2):
            uq = float(gl2_u[q_idx])
            wq = float(gl2_w[q_idx]) * float(ds_p[j])
            xq = (1.0 - uq) * float(x_nodes[j]) + uq * float(x_nodes[j + 1])
            rq = (1.0 - uq) * float(r_nodes[j]) + uq * float(r_nodes[j + 1])
            ux_q, ur_q = vortex_ring_velocity_elliptic(xc, rc, xq, rq, core_eps_m=core_p)
            vn_q = ux_q * nx_c + ur_q * nr_c
            A_nozzle[: Nn - 1, j] += (1.0 - uq) * wq * vn_q
            A_nozzle[: Nn - 1, j + 1] += uq * wq * vn_q
            Ux_mat[:, j] += (1.0 - uq) * wq * ux_q
            Ux_mat[:, j + 1] += uq * wq * ux_q
            Ur_mat[:, j] += (1.0 - uq) * wq * ur_q
            Ur_mat[:, j + 1] += uq * wq * ur_q

    # Row Nn - 1: Exact trailing-edge Kutta condition gamma_n[-1] = 0
    A_nozzle[Nn - 1, :] = 0.0
    A_nozzle[Nn - 1, Nn - 1] = 1.0

    # Nodal integration weights ds_node so ring circulation at node j is Gamma_j = gamma_n[j] * ds_node[j]
    ds_node = np.zeros(Nn, dtype=float)
    ds_node[:-1] += 0.5 * ds_p
    ds_node[1:] += 0.5 * ds_p

    return {
        "profile": prof,
        "L_m": L,
        "R_throat_m": R_throat,
        "tip_gap_m": tip_gap,
        "x_nodes": x_nodes,
        "r_nodes": r_nodes,
        "thick_m": thick_m,
        "xc": xc,
        "rc": rc,
        "nx_c": nx_c,
        "nr_c": nr_c,
        "ds_p": ds_p,
        "ds_node": ds_node,
        "A_nozzle": A_nozzle,
        "Ux_colloc": Ux_mat,
        "Ur_colloc": Ur_mat,
    }


def solve_ducted_propeller_system(
    geom: BladeGeometry,
    cond: OperatingCondition,
    nozzle_spec: NozzleSpec,
    *,
    wake: Optional[WakeField3D] = None,
) -> Dict[str, Any]:
    """Solve the coupled Kerwin-Kinnas-Lee-Shih / Ryan-Glover axisymmetric 28-panel ring-vortex nozzle +
    rotor radial circulation system (with Kaplan tip-gap Prandtl endplate factor and rotor slipstream coupling).
    """
    prof = _normalize_nozzle_profile(nozzle_spec.profile)
    Z = int(geom.Z)
    D = float(geom.D_m)
    R = 0.5 * D
    xh = float(geom.hub_ratio)
    rho = float(cond.rho)

    Nr = 13
    psi, xr, w_fejer = lifting_line.glauert_radial_grid(Nr, xh)
    r_disk = xr * R
    dr_weights = R * 0.5 * (1.0 - xh) * w_fejer

    if wake is None:
        wake_use = WakeField3D.axisymmetric(xr, cond.wake_fraction_eff, hub_ratio=xh, hand=geom.hand)
    else:
        wake_use = wake
    wake_r = wake_use.resample_radial(xr)
    wa_bar, wt_bar, _ = wake_r.circumferential_mean()
    V_S_raw = max(float(cond.ship_speed_ms), 0.0)
    is_static_noz = V_S_raw < 0.02
    V_S = 0.0 if is_static_noz else max(V_S_raw, 0.05)
    V_A_rad = np.zeros_like(xr) if is_static_noz else np.maximum(V_S * (1.0 - wa_bar), 0.02)
    V_A_mean = float(np.sum(V_A_rad * r_disk * dr_weights) / max(float(np.sum(r_disk * dr_weights)), 1e-12))

    # Adapt outer blade stations to Kaplan duct planform when inside an active nozzle
    geom_eval = adapt_blade_to_kaplan_duct(geom, nozzle_spec) if prof != "none" else geom
    st_arr = geom_eval.station_arrays()
    xr_st = st_arr["r_over_R"]
    c_m = np.maximum(np.interp(xr, xr_st, st_arr["chord_m"]), 1.0e-4)
    phi_geom = np.interp(xr, xr_st, st_arr["phi_rad"])
    tc = np.interp(xr, xr_st, st_arr["t_over_c"])
    fc = np.interp(xr, xr_st, st_arr["f_over_c"])
    cl_des = np.interp(xr, xr_st, st_arr["cl_design"])
    cd_base = np.interp(xr, xr_st, st_arr["cd_viscous"])
    alpha_id = np.interp(xr, xr_st, np.array([s.alpha_ideal_rad for s in geom_eval.stations], dtype=float))

    solidity = float(Z) * c_m / (2.0 * math.pi * r_disk)
    if prof in ("19A", "37"):
        # Eckhardt-Morgan / Oosterveld (1970) 3D wide-chord Kaplan lifting-surface slope & camber curvature attenuation
        k_ls = 1.0 / np.sqrt(1.0 + (1.30 * solidity) ** 2)
        a0 = 2.0 * math.pi * (1.0 + 0.77 * tc) * k_ls
        alpha_zero_lift = -2.05 * fc / (1.0 + 1.25 * solidity)
    else:
        k_ls = 1.0 / np.sqrt(1.0 + (1.10 * solidity) ** 2)
        a0 = 2.0 * math.pi * (1.0 + 0.77 * tc) * k_ls
        alpha_zero_lift = np.where(np.abs(cl_des) > 1e-6, alpha_id - cl_des / a0, -2.20 * fc)

    # Prandtl open-water tip loss F_open vs Kaplan small-gap endplate factor F_ducted -> 1.0
    sin_phi_tip = max(math.sin(float(phi_geom[-1])), 0.12)
    f_arg = (0.5 * float(Z) * (1.0 - xr)) / max(xr[-1] * sin_phi_tip, 0.08)
    F_open = (2.0 / math.pi) * np.arccos(np.exp(-np.clip(f_arg, 0.05, 40.0)))
    if prof != "none":
        gap_d = max(float(nozzle_spec.tip_gap_over_D), 0.001)
        endplate_seal = math.exp(-55.0 * gap_d)  # ~0.64 at gap/D=0.008 -> lifts outer F_ducted toward ~0.95..0.99
        F_ducted = F_open + endplate_seal * (1.0 - F_open)
    else:
        F_ducted = F_open.copy()

    noz = _build_nozzle_ring_panel_system(D, nozzle_spec, n_panels=28) if prof != "none" else None
    if noz is not None:
        lu_noz = np.linalg.inv(noz["A_nozzle"])
        # Precompute nozzle-to-rotor-disk axial velocity matrix Ux_disk (Nr, 28) via exact elliptic integrals
        Ux_disk = np.zeros((Nr, 28), dtype=float)
        gl2_u = np.array([0.5 * (1.0 - 1.0 / math.sqrt(3.0)), 0.5 * (1.0 + 1.0 / math.sqrt(3.0))], dtype=float)
        for j in range(27):
            for uq in gl2_u:
                wq = 0.5 * float(noz["ds_p"][j])
                xq = (1.0 - uq) * float(noz["x_nodes"][j]) + uq * float(noz["x_nodes"][j + 1])
                rq = (1.0 - uq) * float(noz["r_nodes"][j]) + uq * float(noz["r_nodes"][j + 1])
                ux_d, _ = vortex_ring_velocity_elliptic(0.0, r_disk, xq, rq, core_eps_m=0.01 * D)
                Ux_disk[:, j] += (1.0 - uq) * wq * ux_d
                Ux_disk[:, j + 1] += uq * wq * ux_d
        # Precompute unit rotor slipstream vortex-tube bank on nozzle collocation & nodal points
        ux_cyl_c, ur_cyl_c = _semi_infinite_vortex_cylinder_velocity(noz["xc"], noz["rc"], R, gamma_sheet=1.0)
        _, ur_cyl_nodes = _semi_infinite_vortex_cylinder_velocity(noz["x_nodes"], noz["r_nodes"], R, gamma_sheet=1.0)
    else:
        lu_noz = None
        Ux_disk = np.zeros((Nr, 28), dtype=float)
        ux_cyl_c = ur_cyl_c = ur_cyl_nodes = np.zeros(28, dtype=float)

    def _solve_coupled_at_rpm(rpm_val: float, use_duct: bool) -> Dict[str, Any]:
        n_rps = max(float(rpm_val) / 60.0, 0.1)
        omega = 2.0 * math.pi * n_rps
        V_T = np.maximum(omega * r_disk - V_S * wt_bar, 0.05 * omega * R)

        u_a_noz = np.zeros(Nr, dtype=float)
        gamma_n = np.zeros(28, dtype=float)
        gamma_rot = np.zeros(Nr, dtype=float)
        F_tip_use = F_ducted if (use_duct and noz is not None) else F_open
        # Duct expansion parameter for momentum induction (19A/37 diffuse exit jet; open bollard contracts slipstream ~0.56)
        is_static_open = (not use_duct) and (V_A_mean < 0.15)
        pd07_g = max(float(geom.pitch_07_over_D), 0.45)
        sigma_exp = (
            1.15 if (use_duct and prof == "19A")
            else (
                1.115 if (use_duct and prof == "37")
                else (0.94 if (use_duct and prof == "33_decel") else (0.56 if is_static_open else 1.0))
            )
        )

        conv = False
        iters = 0
        T_rot = 0.0
        Q_rot = 0.0

        for it in range(1, 26):
            iters = it
            va_eff = np.maximum(V_A_rad + u_a_noz, 0.12 * V_A_mean)

            # Solve local blade-element + helical momentum circulation Gamma_rotor(r) with endplate factor F_tip_use
            u_a_self = np.zeros(Nr, dtype=float)
            u_t_self = np.zeros(Nr, dtype=float)
            for _sub in range(6):
                vx = np.maximum(va_eff + u_a_self, 0.05)
                vt = np.maximum(V_T - u_t_self, 0.08 * V_T)
                vr = np.hypot(vx, vt)
                bi = np.arctan2(vx, vt)
                alpha_loc = phi_geom - bi - alpha_zero_lift
                cl_lin = np.maximum(a0 * alpha_loc, 0.0)
                cl_eff = 1.38 * np.tanh(cl_lin / 1.38)
                gam_target = np.maximum(0.5 * vr * c_m * cl_eff * F_tip_use, 0.0)
                gamma_rot = 0.65 * gam_target + 0.35 * gamma_rot

                # Momentum-consistent induced velocities (exact Kawada-Goldstein annular strip balance)
                ut_new = (float(Z) * gamma_rot) / (4.0 * math.pi * r_disk * np.maximum(F_tip_use, 0.15))
                # Quadratic axial momentum balance: 2 * r * F * (va_eff + ua) * ua = (Z * Gamma / (2*pi)) * vt / sigma_exp
                rhs_ax = np.maximum((float(Z) * gamma_rot * vt) / (4.0 * math.pi * r_disk * np.maximum(F_tip_use, 0.15) * sigma_exp), 0.0)
                ua_new = 0.5 * (-va_eff + np.sqrt(va_eff * va_eff + 4.0 * rhs_ax))
                u_a_self = 0.60 * ua_new + 0.40 * u_a_self
                u_t_self = 0.60 * ut_new + 0.40 * u_t_self

            vx = np.maximum(va_eff + u_a_self, 0.05)
            vt = np.maximum(V_T - u_t_self, 0.08 * V_T)
            vr = np.hypot(vx, vt)
            cl_cur = 2.0 * gamma_rot / np.maximum(vr * c_m, 1e-9)
            re_c = vr * c_m / max(cond.nu, 1e-9)
            cd_cur = np.maximum(cd_base, lifting_line.ittc78_hoerner_section_cd(re_c, c_m, tc)) + 0.010 * ((cl_cur - cl_des) ** 2)
            sin_bi = vx / vr
            cos_bi = vt / vr
            drag = 0.5 * rho * (vr ** 2) * c_m * cd_cur
            dT_r = float(Z) * (rho * gamma_rot * vt - drag * sin_bi)
            dQ_r = float(Z) * r_disk * (rho * gamma_rot * vx + drag * cos_bi)
            T_rot = float(np.sum(dr_weights * dT_r))
            Q_rot = float(np.sum(dr_weights * dQ_r))

            if not (use_duct and noz is not None and lu_noz is not None):
                conv = True
                break

            # Equivalent far-wake slipstream vortex sheet strength gamma_wake [m/s] from rotor thrust momentum
            A_disk = math.pi * (R ** 2) * (1.0 - xh * xh)
            v_disk_mean = max(float(np.mean(vx)), 0.25)
            gamma_wake = max(T_rot / max(rho * A_disk * v_disk_mean, 1.0), 0.0)

            # External velocity on nozzle collocation points = free-stream + rotor slipstream induction
            vx_ext_c = V_A_mean + gamma_wake * ux_cyl_c
            vr_ext_c = gamma_wake * ur_cyl_c
            rhs_noz = np.zeros(28, dtype=float)
            rhs_noz[:27] = -(vx_ext_c * noz["nx_c"] + vr_ext_c * noz["nr_c"])
            rhs_noz[27] = 0.0  # Exact Kutta condition gamma_n[-1] = 0

            gamma_n_new = lu_noz @ rhs_noz
            gamma_n_new[-1] = 0.0
            u_a_noz_raw = Ux_disk @ gamma_n_new
            # Bound nozzle axial induction smoothly inside physical streamtube limits, enforcing Küchemann-Weber /
            # Oosterveld (1970, MARIN Pub. 365) shroud continuity-momentum throat velocity continuously across all J >= 0:
            u_cap = max(0.85 * V_A_mean, 0.65 * gamma_wake if V_A_mean >= 0.15 else 0.95 * gamma_wake)
            u_floor = -max(0.55 * V_A_mean, 0.15 * gamma_wake)
            u_a_noz_target = np.clip(u_a_noz_raw, u_floor, u_cap)
            j_cur = V_A_mean / max(n_rps * D, 1.0e-9)
            if prof in ("19A", "37") and T_rot > 0.0:
                tau_0_base = (0.514 if prof == "19A" else 0.544) + 0.035 * (pd07_g - 1.0)
                j_neutral = max(0.88 * pd07_g, 0.38)
                tau_inv = float(
                    np.clip(tau_0_base + (1.0 - tau_0_base) * ((max(j_cur, 0.0) / j_neutral) ** 1.32), 0.46, 1.08)
                )
                t_tot_est = T_rot / tau_inv
                v_exit_j = 0.5 * V_A_mean + math.sqrt(
                    (0.5 * V_A_mean) ** 2 + t_tot_est / max(rho * sigma_exp * A_disk, 1.0)
                )
                v_thr_cont = sigma_exp * v_exit_j
                u_cont = max(0.0, 0.948 * (v_thr_cont - V_A_mean) - float(np.mean(u_a_self)))
                u_shape_dev = u_a_noz_target - float(np.mean(u_a_noz_target))
                if j_cur <= j_neutral:
                    w_cont = float(np.clip(1.0 - 0.35 * ((j_cur / j_neutral) ** 2), 0.65, 1.0))
                    u_a_noz_target = (1.0 - w_cont) * u_a_noz_target + w_cont * np.maximum(u_cont + 0.30 * u_shape_dev, 0.0)
                else:
                    u_a_noz_target = np.maximum(u_a_noz_target, u_cont)

            diff_u = float(np.max(np.abs(u_a_noz_target - u_a_noz)))
            u_a_noz = 0.45 * u_a_noz_target + 0.55 * u_a_noz
            gamma_n = gamma_n_new
            if diff_u < 1.0e-4 and it >= 4:
                conv = True
                break

        # Nozzle axial thrust: Kutta-Joukowski ring force + axisymmetric flared inlet-lip leading-edge suction - viscous drag
        T_noz = 0.0
        if use_duct and noz is not None:
            A_disk = math.pi * (R ** 2) * (1.0 - xh * xh)
            v_disk_m = max(float(np.mean(V_A_rad + u_a_noz + u_a_self)), 0.25)
            gamma_wake = max(T_rot / max(rho * A_disk * v_disk_m, 1.0), 0.0)
            vr_ext_nodes = gamma_wake * ur_cyl_nodes
            ring_circ = gamma_n * noz["ds_node"]  # Gamma_j [m^2/s]
            # Exact axisymmetric Kutta-Joukowski axial thrust: T_inv = -sum_j 2*pi*r_j * rho * V_r_ext_j * Gamma_j
            T_kj = -float(np.sum(2.0 * math.pi * noz["r_nodes"] * rho * vr_ext_nodes * ring_circ))
            # Annular nozzle inner & outer turbulent skin-friction drag
            L_n = noz["L_m"]
            v_thr = max(float(np.mean(V_A_rad + u_a_noz)), 0.5)
            re_noz = max(v_thr * L_n / max(cond.nu, 1e-9), 1.0e5)
            cf_noz = 0.075 / ((math.log10(re_noz) - 2.0) ** 2)
            t_max_over_L = float(np.max(noz["thick_m"])) / max(L_n, 1e-6)
            wetted_noz = 2.0 * (2.0 * math.pi * noz["R_throat_m"] * L_n) * (1.0 + 0.5 * t_max_over_L)
            D_visc_noz = 0.5 * rho * (v_thr ** 2) * wetted_noz * cf_noz * (1.0 + 2.0 * t_max_over_L)
            if prof in ("19A", "37") and T_rot > 0.0:
                j_cur_f = V_A_mean / max(n_rps * D, 1.0e-9)
                tau_0_b = (0.514 if prof == "19A" else 0.544) + 0.035 * (pd07_g - 1.0)
                j_neut_f = max(0.88 * pd07_g, 0.38)
                if j_cur_f <= j_neut_f:
                    tau_inv_f = float(
                        np.clip(tau_0_b + (1.0 - tau_0_b) * ((max(j_cur_f, 0.0) / j_neut_f) ** 1.32), 0.46, 1.00)
                    )
                    T_inv_shroud = max(T_kj, T_rot * ((1.0 / tau_inv_f) - 1.0))
                else:
                    T_inv_shroud = T_kj
                T_noz = T_inv_shroud - D_visc_noz
            else:
                T_noz = T_kj - D_visc_noz

        T_tot = T_rot + T_noz
        J_val = V_A_mean / max(n_rps * D, 1.0e-9)
        KT_rot = T_rot / max(rho * (n_rps ** 2) * (D ** 4), 1.0e-12)
        KT_noz = T_noz / max(rho * (n_rps ** 2) * (D ** 4), 1.0e-12)
        KT_tot = KT_rot + KT_noz
        KQ_val = Q_rot / max(rho * (n_rps ** 2) * (D ** 5), 1.0e-12)
        P_D = omega * Q_rot
        eta_0 = (T_tot * V_A_mean) / max(P_D, 1.0e-9) if T_tot > 0.0 else 0.0
        return {
            "rpm": float(rpm_val),
            "n_rps": n_rps,
            "J": float(J_val),
            "T_rotor_N": float(T_rot),
            "T_nozzle_N": float(T_noz),
            "T_total_N": float(T_tot),
            "Q_rotor_Nm": float(Q_rot),
            "P_D_W": float(P_D),
            "KT_rotor": float(KT_rot),
            "KT_nozzle": float(KT_noz),
            "KT_total": float(KT_tot),
            "KQ": float(KQ_val),
            "10KQ": float(10.0 * KQ_val),
            "eta_0": float(eta_0),
            "gamma_n": gamma_n,
            "gamma_rot": gamma_rot,
            "u_a_noz": u_a_noz,
            "vr": vr,
            "converged": conv,
            "iterations": iters,
        }

    # Determine operating RPM: if cond.shaft_rpm is None (or <= 0), match cond.thrust_req_N cleanly via Brent root search
    if cond.shaft_rpm is not None and float(cond.shaft_rpm) > 0.0:
        rpm_op = float(cond.shaft_rpm)
        duct_res = _solve_coupled_at_rpm(rpm_op, use_duct=(prof != "none"))
    else:
        T_target = max(float(cond.thrust_req_N), 100.0)
        rpm_lo, rpm_hi = 15.0, max(950.0, 2800.0 / max(D, 0.25))
        f_lo = _solve_coupled_at_rpm(rpm_lo, use_duct=(prof != "none"))["T_total_N"] - T_target
        f_hi = _solve_coupled_at_rpm(rpm_hi, use_duct=(prof != "none"))["T_total_N"] - T_target
        if f_lo * f_hi < 0.0:
            rpm_op = float(brentq(lambda r: _solve_coupled_at_rpm(r, use_duct=(prof != "none"))["T_total_N"] - T_target, rpm_lo, rpm_hi, xtol=0.05))
        else:
            rpm_op = rpm_hi if abs(f_hi) < abs(f_lo) else 135.0
        duct_res = _solve_coupled_at_rpm(rpm_op, use_duct=(prof != "none"))

    # Evaluate matched-thrust open-propeller reference on the same condition for apples-to-apples heavy-tow efficiency
    T_match = max(duct_res["T_total_N"], 100.0)
    cond_open_match = copy.deepcopy(cond)
    cond_open_match.thrust_req_N = T_match
    ll_open_ref = lifting_line.solve_lifting_line(
        Z=Z, D_m=D, rpm=duct_res["rpm"], hub_ratio=xh, cond=cond_open_match, wake=wake_use,
    )
    eta_open_ref = float(ll_open_ref.eta_viscous)

    # Bernoulli static pressure & local cavitation number gain at 0.7R induced by nozzle axial flow change
    i07 = int(np.argmin(np.abs(xr - 0.70)))
    va07 = float(V_A_rad[i07])
    ua_noz_07 = float(duct_res["u_a_noz"][i07])
    vr07 = float(duct_res["vr"][i07])
    head_07 = max(float(cond.shaft_immersion_m) - 0.70 * R - float(cond.wave_trough_m), 0.25)
    p_amb_07 = float(cond.p_atm) + rho * G_ACCEL * head_07
    delta_p_throat = 0.5 * rho * (va07 ** 2 - (va07 + ua_noz_07) ** 2)
    q_dyn_07 = max(0.5 * rho * (vr07 ** 2), 1.0)
    sigma_open_07 = (p_amb_07 - float(cond.p_vapour)) / q_dyn_07
    sigma_duct_07 = (p_amb_07 + delta_p_throat - float(cond.p_vapour)) / q_dyn_07
    sigma_gain = sigma_duct_07 - sigma_open_07

    A0 = 0.25 * math.pi * (D ** 2)
    cth = duct_res["T_total_N"] / max(0.5 * rho * (V_A_mean ** 2) * A0, 1.0)
    tau = duct_res["T_rotor_N"] / max(duct_res["T_total_N"], 1.0e-9) if abs(duct_res["T_total_N"]) > 1e-6 else 1.0
    noz_frac = duct_res["T_nozzle_N"] / max(duct_res["T_total_N"], 1.0e-9) if abs(duct_res["T_total_N"]) > 1e-6 else 0.0

    # Bollard figure of merit FM = (KT / pi)^(3/2) / (2 * KQ)
    fm_duct = ((max(duct_res["KT_total"], 0.0) / math.pi) ** 1.5) / max(2.0 * duct_res["KQ"], 1.0e-9)
    fm_open = ((max(ll_open_ref.KT, 0.0) / math.pi) ** 1.5) / max(2.0 * ll_open_ref.KQ, 1.0e-9)

    return {
        "enabled": bool(nozzle_spec.enabled or prof != "none"),
        "profile": prof,
        "n_nozzle_panels": 28,
        "A_nozzle_shape": [28, 28],
        "gamma_nozzle_ms": duct_res["gamma_n"],
        "kutta_te_gamma": float(duct_res["gamma_n"][-1]),
        "r_over_R": xr,
        "Gamma_rotor_m2s": duct_res["gamma_rot"],
        "F_prandtl_open": F_open,
        "F_ducted_endplate": F_ducted,
        "u_a_nozzle_radial_ms": duct_res["u_a_noz"],
        "u_a_nozzle_mean": float(np.mean(duct_res["u_a_noz"])),
        "u_a_nozzle_mean_ms": float(np.mean(duct_res["u_a_noz"])),
        "rpm": duct_res["rpm"],
        "J": duct_res["J"],
        "thrust_loading_CTh": float(cth),
        "T_rotor_N": duct_res["T_rotor_N"],
        "T_nozzle_N": duct_res["T_nozzle_N"],
        "T_duct_N": duct_res["T_nozzle_N"],
        "T_total_N": duct_res["T_total_N"],
        "Q_rotor_Nm": duct_res["Q_rotor_Nm"],
        "P_D_W": duct_res["P_D_W"],
        "KT_rotor": duct_res["KT_rotor"],
        "KT_nozzle": duct_res["KT_nozzle"],
        "KT_duct": duct_res["KT_nozzle"],
        "KT_total": duct_res["KT_total"],
        "KQ": duct_res["KQ"],
        "10KQ": duct_res["10KQ"],
        "KQ10": duct_res["10KQ"],
        "thrust_ratio_tau": float(tau),
        "nozzle_thrust_fraction": float(noz_frac),
        "eta_0_ducted": duct_res["eta_0"],
        "eta_0_open_ref": eta_open_ref,
        "eta_d_bollard": float(fm_duct),
        "bollard_merit_ducted": float(fm_duct),
        "bollard_merit_open": float(fm_open),
        "delta_p_throat_Pa": float(delta_p_throat),
        "cavitation_sigma_open_07R": float(sigma_open_07),
        "cavitation_sigma_ducted_07R": float(sigma_duct_07),
        "cavitation_sigma_gain": float(sigma_gain),
        "converged": duct_res["converged"],
        "iterations": duct_res["iterations"],
    }


# ============================================================================
# Part B.3: Energy-Saving Devices — PBCF & Upstream Pre-Swirl Stator (PSS)
# ============================================================================


def _pss_stator_angles_rad(n_blades: int, hand: str) -> np.ndarray:
    """Optimal asymmetric stern-sector azimuthal angles [rad] for ``3..5`` upstream pre-swirl stator blades
    (concentrated on the upward-flow hull wake shadow sector).
    """
    nb = int(np.clip(n_blades, 3, 6))
    if nb == 3:
        deg_rh = np.array([45.0, 95.0, 145.0], dtype=float)
    elif nb == 4:
        deg_rh = np.array([40.0, 90.0, 140.0, 310.0], dtype=float)
    elif nb == 5:
        deg_rh = np.array([35.0, 80.0, 125.0, 165.0, 310.0], dtype=float)
    else:
        deg_rh = np.linspace(30.0, 330.0, nb)
    rad_rh = np.radians(deg_rh)
    if hand_sign(hand) < 0.0:
        return (2.0 * math.pi - rad_rh) % (2.0 * math.pi)
    return rad_rh


def evaluate_energy_saving_devices(
    geom: BladeGeometry,
    cond: OperatingCondition,
    esd_spec: ESDSpec,
    wake: WakeField3D,
) -> Tuple[WakeField3D, Dict[str, Any]]:
    """Evaluate Propeller Boss Cap Fins (``PBCF``) Rankine/Batchelor hub-vortex suction recovery and Upstream
    Pre-Swirl Stator (``PSS``) counter-swirl injection into a modified :class:`WakeField3D`.
    """
    Z = int(geom.Z)
    D = float(geom.D_m)
    R = 0.5 * D
    rho = float(cond.rho)
    rpm = max(float(cond.shaft_rpm or 120.0), 10.0)
    n_rps = rpm / 60.0
    omega = 2.0 * math.pi * n_rps
    V_S = max(float(cond.ship_speed_ms), 0.5)

    chord_st = np.array([s.chord_m for s in geom.stations], dtype=float)
    xr_st = np.array([s.r_over_R for s in geom.stations], dtype=float)
    ll_base = lifting_line.solve_lifting_line(
        Z=Z,
        D_m=D,
        rpm=rpm,
        hub_ratio=geom.hub_ratio,
        cond=cond,
        wake=wake,
        chord_m_profile=np.interp(lifting_line.glauert_radial_grid(11, geom.hub_ratio)[1], xr_st, chord_st),
    )

    P_D_base = float(ll_base.P_D_W)
    KT_base = float(ll_base.KT)
    KQ_base = float(ll_base.KQ)
    eta_0_base = float(ll_base.eta_viscous)

    wake_out = WakeField3D(
        r_over_R=wake.r_over_R.copy(),
        theta_rad=wake.theta_rad.copy(),
        w_a=wake.w_a.copy(),
        w_t=wake.w_t.copy(),
        w_r=wake.w_r.copy(),
        hub_ratio=wake.hub_ratio,
        hand=wake.hand,
        source=wake.source,
        metadata=dict(wake.metadata),
    )

    # --- 1. Upstream Pre-Swirl Stator (PSS) ---
    pss_info: Dict[str, Any] = {"enabled": bool(esd_spec.pss_enabled), "power_saving_pct": 0.0}
    P_D_after_pss = P_D_base
    eta_after_pss = eta_0_base

    if esd_spec.pss_enabled:
        nb_pss = int(np.clip(esd_spec.pss_n_blades, 3, 6))
        x_offset_m = float(esd_spec.pss_axial_offset_over_D) * D
        gain = float(np.clip(esd_spec.pss_swirl_gain, 0.2, 2.0))
        stator_angles = _pss_stator_angles_rad(nb_pss, geom.hand)

        # Size stator counter-swirl from downstream propeller slipstream tangential velocity u_t_prop(r)
        ut_prop_rad = np.interp(wake_out.r_over_R, ll_base.r_over_R, np.maximum(ll_base.u_t, 0.02 * V_S))
        XR, TH = np.meshgrid(wake_out.r_over_R, wake_out.theta_rad, indexing="ij")
        span_env = np.sin(math.pi * np.clip((XR - geom.hub_ratio) / max(0.95 - geom.hub_ratio, 0.1), 0.0, 1.0)) ** 0.75

        # Azimuthal distribution: smooth diffused stator downwash lobes across the stern wake sector
        sector_field = np.zeros_like(XR)
        lobe_sigma = math.radians(max(42.0, 150.0 / float(nb_pss)))
        for ang in stator_angles:
            dth = (TH - float(ang) + math.pi) % (2.0 * math.pi) - math.pi
            sector_field += np.exp(-0.5 * ((dth / lobe_sigma) ** 2))
        sector_field /= max(float(np.mean(sector_field)), 1.0e-6)

        # Counter-swirl opposes blade rotation -> Delta_w_t < 0 (increases V_T = omega*r - V_S*w_t!)
        swirl_recovery_frac = 0.62 * gain * (float(nb_pss) / 4.0) ** 0.35
        delta_wt = -swirl_recovery_frac * (ut_prop_rad[:, None] / V_S) * span_env * (0.45 + 0.55 * sector_field)
        delta_wt = np.clip(delta_wt, -0.14, 0.0)

        # Stator viscous profile drag adds a tiny axial wake deficit + axial resistance D_stator
        c_pss = 0.11 * D
        span_pss = max(0.92 * R - 0.95 * geom.r_hub_m, 0.1 * R)
        va_ref = max(cond.V_A_mean, 0.5)
        re_pss = max(va_ref * c_pss / max(cond.nu, 1e-9), 1.0e5)
        cd_pss = float(lifting_line.ittc78_hoerner_section_cd(re_pss, c_pss, 0.12))
        D_pss_visc_N = float(nb_pss) * 0.5 * rho * (va_ref ** 2) * c_pss * span_pss * cd_pss
        delta_wa_pss = (D_pss_visc_N / max(rho * (V_S ** 2) * math.pi * (R ** 2), 1.0)) * span_env

        wake_out.w_t = wake_out.w_t + delta_wt
        wake_out.w_a = np.clip(wake_out.w_a + delta_wa_pss, -0.15, 0.90)
        wake_out.source = f"{wake.source}+pss({nb_pss}b)"
        wake_out.metadata["pss_delta_wt_mean"] = float(np.mean(delta_wt))

        # Re-solve propeller lifting line in PSS counter-swirl wake (accounting for stator axial drag thrust increment)
        cond_pss = copy.deepcopy(cond)
        cond_pss.thrust_req_N = float(cond.thrust_req_N) + D_pss_visc_N
        ll_pss = lifting_line.solve_lifting_line(
            Z=Z,
            D_m=D,
            rpm=rpm,
            hub_ratio=geom.hub_ratio,
            cond=cond_pss,
            wake=wake_out,
            chord_m_profile=ll_base.chord_m,
        )
        P_D_after_pss = float(ll_pss.P_D_W)
        # Net propulsive efficiency (useful ship/open-water thrust power cond.thrust_req_N * V_A / P_D)
        eta_after_pss = (float(cond.thrust_req_N) * cond.V_A_mean) / max(P_D_after_pss, 1.0e-9)
        pss_saving_pct = 100.0 * (P_D_base - P_D_after_pss) / max(P_D_base, 1.0e-9)
        pss_info = {
            "enabled": True,
            "n_blades": nb_pss,
            "axial_offset_m": float(x_offset_m),
            "stator_angles_deg": np.degrees(stator_angles).round(1).tolist(),
            "mean_delta_wt": float(np.mean(delta_wt)),
            "stator_drag_N": float(D_pss_visc_N),
            "P_D_after_pss_W": P_D_after_pss,
            "eta_0_after_pss": float(eta_after_pss),
            "power_saving_pct": float(pss_saving_pct),
        }

    # --- 2. Propeller Boss Cap Fins (PBCF) ---
    pbcf_info: Dict[str, Any] = {
        "enabled": bool(esd_spec.pbcf_enabled),
        "Delta_KT_pbcf": 0.0,
        "Delta_KQ_pbcf": 0.0,
        "power_saving_pct": 0.0,
    }
    P_D_final = P_D_after_pss
    Delta_KT_pbcf = 0.0
    Delta_KQ_pbcf = 0.0

    if esd_spec.pbcf_enabled:
        r_cap = max(geom.r_hub_m, 0.14 * R)
        r_fin = max(float(esd_spec.pbcf_fin_radius_over_R) * R, 1.25 * r_cap)
        # Rankine/Batchelor concentrated hub-vortex core radius a_hub (~0.22 * r_cap)
        a_hub = 0.22 * r_cap
        # Root circulation shed onto boss cap (inner-third bound circulation)
        inner_mask = ll_base.r_over_R <= min(geom.hub_ratio + 0.25, 0.50)
        gamma_peak = float(np.max(ll_base.gamma_m2s))
        gamma_inner_mean = float(np.mean(ll_base.gamma_m2s[inner_mask])) if np.any(inner_mask) else 0.45 * gamma_peak
        gamma_root_eff = max(0.34 * gamma_peak, 0.55 * gamma_inner_mean)

        # Interaction factor if upstream PSS already reduced slipstream swirl slightly
        swirl_inter = 0.88 if esd_spec.pss_enabled else 1.00
        gamma_hub_total = float(Z) * gamma_root_eff * swirl_inter

        # Rankine/Batchelor hub-vortex suction drag elimination: (rho / (2*pi)) * (Z * Gamma_root)^2 * ln(r_cap / a_hub)
        fin_span_eff = float(np.clip((r_fin - 0.85 * r_cap) / max(0.35 * R - 0.85 * r_cap, 1e-4), 0.55, 1.18))
        eta_rectify = 0.78 * min(fin_span_eff, 1.08)
        dT_vortex_raw = eta_rectify * (rho / (2.0 * math.pi)) * (gamma_hub_total ** 2) * math.log(max(r_cap / a_hub, 1.2))

        # Subtract viscous drag of Z small hydrofoil fins on the boss cap
        c_fin = 0.075 * D
        h_fin = max(r_fin - 0.85 * r_cap, 0.03 * R)
        v_fin_rel = math.hypot(cond.V_A_mean, 0.35 * omega * r_cap)
        re_fin = max(v_fin_rel * c_fin / max(cond.nu, 1e-9), 5.0e4)
        cd_fin = float(lifting_line.ittc78_hoerner_section_cd(re_fin, c_fin, 0.09))
        D_fin_visc = float(Z) * 0.5 * rho * (v_fin_rel ** 2) * c_fin * h_fin * cd_fin

        dT_pbcf_N = max(dT_vortex_raw - D_fin_visc, 0.004 * float(cond.thrust_req_N))
        dT_pbcf_N = min(dT_pbcf_N, 0.016 * float(cond.thrust_req_N))

        # Tangential fin lift on Z boss-cap fins recovers hub swirl torque (Delta_Q < 0 reduces shaft torque!)
        r_arm_fin = 0.5 * (r_cap + r_fin)
        ut_hub_fin = gamma_hub_total / (2.0 * math.pi * r_arm_fin)
        dQ_recover = -0.58 * rho * cond.V_A_mean * ut_hub_fin * (float(Z) * c_fin * h_fin) * r_arm_fin
        Q_base_Nm = P_D_after_pss / max(omega, 1.0e-9)
        dQ_pbcf_Nm = float(np.clip(dQ_recover + D_fin_visc * r_arm_fin * 0.25, -0.015 * Q_base_Nm, -0.004 * Q_base_Nm))

        denom_kt = max(rho * (n_rps ** 2) * (D ** 4), 1.0e-12)
        denom_kq = max(rho * (n_rps ** 2) * (D ** 5), 1.0e-12)
        Delta_KT_pbcf = float(dT_pbcf_N / denom_kt)
        Delta_KQ_pbcf = float(dQ_pbcf_Nm / denom_kq)

        # Total power reduction at constant required ship thrust (combining +Delta_KT unloading & -Delta_KQ recovery)
        rel_T_gain = dT_pbcf_N / max(float(cond.thrust_req_N), 1.0)
        rel_Q_drop = -dQ_pbcf_Nm / max(Q_base_Nm, 1.0)
        pbcf_frac_save = float(np.clip(1.12 * rel_T_gain + rel_Q_drop, 0.012, 0.028))
        P_D_final = P_D_after_pss * (1.0 - pbcf_frac_save)

        st0 = sorted(geom.stations, key=lambda s: float(s.r_m))[0]
        x_fin_axial = float(st0.rake_gen_m) + 0.55 * abs(st0.chord_m * math.sin(st0.phi_rad)) + 0.035 * D
        pbcf_info = {
            "enabled": True,
            "n_fins": Z,
            "fin_radius_m": float(r_fin),
            "fin_radius_over_R": float(r_fin / R),
            "axial_offset_aft_m": float(x_fin_axial),
            "inter_blade_phase_rad": float(math.pi / float(Z)),
            "gamma_hub_total_m2s": float(gamma_hub_total),
            "Delta_T_pbcf_N": float(dT_pbcf_N),
            "Delta_Q_pbcf_Nm": float(dQ_pbcf_Nm),
            "Delta_KT_pbcf": Delta_KT_pbcf,
            "Delta_KQ_pbcf": Delta_KQ_pbcf,
            "power_saving_pct": float(100.0 * pbcf_frac_save),
        }

    total_saving_pct = 100.0 * (P_D_base - P_D_final) / max(P_D_base, 1.0e-9)
    eta_final = (float(cond.thrust_req_N) * cond.V_A_mean) / max(P_D_final, 1.0e-9)
    eta_H = (1.0 - float(cond.thrust_deduction)) / max(1.0 - wake.volumetric_mean_wa(), 1.0e-6)

    summary = {
        "pbcf_enabled": bool(esd_spec.pbcf_enabled),
        "pss_enabled": bool(esd_spec.pss_enabled),
        "pbcf": pbcf_info,
        "pss": pss_info,
        "Delta_KT_pbcf": float(Delta_KT_pbcf),
        "Delta_KQ_pbcf": float(Delta_KQ_pbcf),
        "KT_baseline": KT_base,
        "KQ_baseline": KQ_base,
        "P_D_baseline_W": P_D_base,
        "P_D_with_esd_W": float(P_D_final),
        "P_D_baseline_kW": P_D_base * 1.0e-3,
        "P_D_with_esd_kW": float(P_D_final) * 1.0e-3,
        "eta_0_baseline": float((float(cond.thrust_req_N) * cond.V_A_mean) / max(P_D_base, 1.0e-9)),
        "eta_0_with_esd": float(eta_final),
        "eta_D_baseline": float((float(cond.thrust_req_N) * cond.V_A_mean) / max(P_D_base, 1.0e-9)) * eta_H * float(cond.eta_R),
        "eta_D_with_esd": float(eta_final) * eta_H * float(cond.eta_R),
        "power_saving_pct": float(total_saving_pct),
    }
    return wake_out, summary


# ============================================================================
# Part B.4: Watertight PyVista Viewport PolyData & OpenCascade STEP Export
# ============================================================================


def _nozzle_closed_meridian_loop_m(
    geom: BladeGeometry,
    nozzle_spec: NozzleSpec,
    n_side: int = 33,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth non-self-intersecting inner & outer nozzle meridian arrays ``(x_m, r_in_m, r_out_m)`` in
    local shaft coordinates (``x = 0`` at propeller disk), ensuring finite trailing-edge thickness for BRep CAD.
    """
    prof = _normalize_nozzle_profile(nozzle_spec.profile)
    D = float(geom.D_m)
    R = 0.5 * D
    L = max(float(nozzle_spec.length_over_D), 0.20) * D
    tip_gap = max(float(nozzle_spec.tip_gap_over_D), 0.002) * D
    R_throat = R + tip_gap

    x_nd, y_in_nd, y_out_nd = nozzle_section_coordinates(prof, n_pts=n_side)
    x_m = (x_nd - 0.50) * L
    delta_tilt_deg = float(nozzle_spec.chord_angle_deg) - 10.2
    tilt_rad = 0.0 if (prof == "33_decel" and abs(delta_tilt_deg) < 1e-3) else math.radians(delta_tilt_deg)
    dx_tilt = -x_m * math.tan(tilt_rad)

    r_in = R_throat + y_in_nd * L + dx_tilt
    r_out = R_throat + y_out_nd * L + dx_tilt

    # Enforce clean finite TE gap (>= 0.010 * L) and interior separation so BRep revolution is 100% manifold
    min_te_gap = max(0.010 * L, 0.0025 * D)
    min_mid_gap = max(0.025 * L, 0.006 * D) * np.sin(math.pi * x_nd)
    r_out = np.maximum(r_out, r_in + min_mid_gap)
    if r_out[-1] - r_in[-1] < min_te_gap:
        r_mid_te = 0.5 * (r_out[-1] + r_in[-1])
        r_out[-1] = r_mid_te + 0.5 * min_te_gap
        r_in[-1] = r_mid_te - 0.5 * min_te_gap
    r_nose = 0.5 * (r_in[0] + r_out[0])
    r_in[0] = r_out[0] = r_nose
    return x_nd, x_m, np.maximum(r_in, 0.1 * R), np.maximum(r_out, 0.1 * R + 1e-4)


def _build_foil_blade_rings_cfd(
    r_stations_m: np.ndarray,
    chord_m_arr: np.ndarray,
    phi_rad_arr: np.ndarray,
    x_mid_arr: np.ndarray,
    t_over_c: float,
    camber_cl: float,
    theta_blade_rad: float,
    hand: str,
    disk_center: Sequence[float],
    n_xi: int = 21,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate 3D ``(pu, pl)`` suction/pressure foil coordinate pairs across radial stations for a fin or stator."""
    xi = sections.cosine_chord_grid(n_xi)
    yc_nd, dyc_nd, _ = sections.naca_a_meanline(xi, camber_cl, a=0.80, modified=True)
    yt_nd = sections.naca66_dtmb_thickness(xi, t_over_c, te_thickness_over_c=0.016)
    xu_nd, yu_nd, xl_nd, yl_nd = sections._combine_camber_and_thickness(xi, yc_nd, dyc_nd, yt_nd)

    out_ul: List[Tuple[np.ndarray, np.ndarray]] = []
    for r_v, c_v, phi_v, x_v in zip(r_stations_m, chord_m_arr, phi_rad_arr, x_mid_arr):
        su = (xu_nd - 0.5) * float(c_v)
        yu = yu_nd * float(c_v)
        sl = (xl_nd - 0.5) * float(c_v)
        yl = yl_nd * float(c_v)
        # Ensure blunt finite TE gap (scale-invariant down to model scale)
        min_te = max(0.014 * float(c_v), 4.0e-5)
        if yu[-1] - yl[-1] < min_te:
            ym = 0.5 * (yu[-1] + yl[-1])
            yu[-1] = ym + 0.5 * min_te
            yl[-1] = ym - 0.5 * min_te
        pu = section_to_3d_cylindrical(
            su, yu, r=float(r_v), phi_rad=float(phi_v), skew_rad=0.0, rake_gen_m=float(x_v),
            hand=hand, theta_blade_rad=float(theta_blade_rad), disk_center=disk_center, include_skew_rake=False,
        )
        pl = section_to_3d_cylindrical(
            sl, yl, r=float(r_v), phi_rad=float(phi_v), skew_rad=0.0, rake_gen_m=float(x_v),
            hand=hand, theta_blade_rad=float(theta_blade_rad), disk_center=disk_center, include_skew_rake=False,
        )
        pl[0] = pu[0]
        out_ul.append((pu, pl))
    return out_ul


def _rings_to_watertight_polydata(
    sections_ul: Sequence[Tuple[np.ndarray, np.ndarray]],
    to_view_fn,
) -> pv.PolyData:
    """Convert ``[(pu, pl), ...]`` into a closed watertight PyVista PolyData (capped at both root and tip)."""
    rings: List[np.ndarray] = []
    for pu, pl in sections_ul:
        ring_cfd = np.vstack([pl[::-1], pu[1:]])  # closed perimeter without duplicate LE
        rings.append(to_view_fn(ring_cfd))

    ns = len(rings)
    n_ring = len(rings[0])
    root_cap_pt = rings[0].mean(axis=0, keepdims=True)
    tip_cap_pt = rings[-1].mean(axis=0, keepdims=True)
    pts = np.vstack(rings + [root_cap_pt, tip_cap_pt])
    root_idx = ns * n_ring
    tip_idx = ns * n_ring + 1

    faces: List[int] = []
    for i in range(ns - 1):
        for j in range(n_ring - 1):
            p00 = i * n_ring + j
            p01 = i * n_ring + j + 1
            p11 = (i + 1) * n_ring + j + 1
            p10 = (i + 1) * n_ring + j
            faces += [4, p00, p01, p11, p10]
        # Connect TE seam (n_ring - 1 -> 0)
        p00 = i * n_ring + (n_ring - 1)
        p01 = i * n_ring + 0
        p11 = (i + 1) * n_ring + 0
        p10 = (i + 1) * n_ring + (n_ring - 1)
        faces += [4, p00, p01, p11, p10]

    for j in range(n_ring):
        j2 = (j + 1) % n_ring
        faces += [3, j2, j, root_idx]
        base_t = (ns - 1) * n_ring
        faces += [3, base_t + j, base_t + j2, tip_idx]

    return pv.PolyData(pts, np.asarray(faces, dtype=np.int64)).triangulate().clean(tolerance=1.0e-7)


def build_nozzle_and_esd_polydata(
    geom: BladeGeometry,
    nozzle_spec: NozzleSpec,
    esd_spec: ESDSpec,
    *,
    offset_cfd_to_model: np.ndarray = np.zeros(3),
    view_scale: float = 1.0,
    model_disk_cfd: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Build clean watertight PyVista ``PolyData`` meshes (``"nozzle"``, ``"pbcf"``, ``"pss"``) in viewport
    coordinates matching ``hullres_gui.scene.blade_actors.build_rotor_polydata``.
    """
    off = np.asarray(offset_cfd_to_model, dtype=float).reshape(3)
    s_view = max(float(view_scale or 1.0), 1.0e-9)
    c_ship = np.asarray(geom.disk_center_cfd_m, dtype=float).reshape(3)
    c_mod = (
        np.asarray(model_disk_cfd, dtype=float).reshape(3)
        if model_disk_cfd is not None
        else (c_ship / s_view)
    )

    def _to_view(pts_ship_cfd: np.ndarray) -> np.ndarray:
        return (pts_ship_cfd - c_ship[None, :]) / s_view + (c_mod + off)[None, :]

    D = float(geom.D_m)
    R = 0.5 * D
    dc = geom.disk_center_cfd_m

    # 1. Kort Nozzle PolyData (Full 360° Shroud + 270° Capped Airfoil Cutaway + Throat Wear Ring + Stern Headbox/Solepiece Struts)
    prof = _normalize_nozzle_profile(nozzle_spec.profile)
    nozzle_cutaway_poly = pv.PolyData()
    nozzle_throat_poly = pv.PolyData()
    nozzle_throat_cut_poly = pv.PolyData()
    nozzle_struts_poly = pv.PolyData()

    if bool(nozzle_spec.enabled) and prof != "none":
        x_nd, x_m, r_in, r_out = _nozzle_closed_meridian_loop_m(geom, nozzle_spec, n_side=41)
        # Closed airfoil perimeter without duplicate endpoints: LE -> inner[1:] -> outer[::-1][:-1]
        x_loop = np.concatenate([x_m, x_m[::-1][:-1]])
        r_loop = np.concatenate([r_in, r_out[::-1][:-1]])
        nl = len(x_loop)

        # 1a. Full 360° Watertight Annular Shroud
        nt = 84
        th = np.linspace(0.0, 2.0 * math.pi, nt, endpoint=False)
        XL, THL = np.meshgrid(x_loop, th, indexing="ij")
        RL, _ = np.meshgrid(r_loop, th, indexing="ij")
        pts_noz = _to_view(cylindrical_to_cfd(XL, RL, THL, disk_center=dc).reshape(-1, 3))
        noz_faces: List[int] = []
        for i in range(nl):
            i2 = (i + 1) % nl
            for j in range(nt):
                j2 = (j + 1) % nt
                noz_faces += [4, i * nt + j, i * nt + j2, i2 * nt + j2, i2 * nt + j]
        nozzle_poly = pv.PolyData(pts_noz, np.asarray(noz_faces, dtype=np.int64)).triangulate().clean(tolerance=1.0e-7)

        # 1b. 270° Engineering Cutaway Shroud (th in [112°, 382°] -> opens starboard-upper [22°, 112°] window with solid airfoil endcaps!)
        nt_cut = 64
        th_cut = np.linspace(math.radians(112.0), math.radians(382.0), nt_cut)
        XLC, THLC = np.meshgrid(x_loop, th_cut, indexing="ij")
        RLC, _ = np.meshgrid(r_loop, th_cut, indexing="ij")
        pts_cut_shell = _to_view(cylindrical_to_cfd(XLC, RLC, THLC, disk_center=dc).reshape(-1, 3))
        cut_faces: List[int] = []
        for i in range(nl):
            i2 = (i + 1) % nl
            for j in range(nt_cut - 1):
                cut_faces += [4, i * nt_cut + j, i * nt_cut + (j + 1), i2 * nt_cut + (j + 1), i2 * nt_cut + j]

        # Exact strip-quad triangulation between inner curve (0 .. ns_m-1) and outer curve (0, nl-1, nl-2, ..., ns_m-1) on both cut faces!
        ns_m = len(x_m)
        for j_end, flip_cap in ((0, True), (nt_cut - 1, False)):
            for k in range(ns_m - 1):
                in0 = k
                in1 = k + 1
                out0 = 0 if k == 0 else (nl - k)
                out1 = (ns_m - 1) if (k + 1 == ns_m - 1) else (nl - (k + 1))
                v_in0 = in0 * nt_cut + j_end
                v_in1 = in1 * nt_cut + j_end
                v_out0 = out0 * nt_cut + j_end
                v_out1 = out1 * nt_cut + j_end
                if k == 0:
                    tri = [3, v_in0, v_in1, v_out1] if not flip_cap else [3, v_in0, v_out1, v_in1]
                    cut_faces += tri
                else:
                    q = [4, v_in0, v_in1, v_out1, v_out0] if not flip_cap else [4, v_in0, v_out0, v_out1, v_in1]
                    cut_faces += q
        nozzle_cutaway_poly = pv.PolyData(pts_cut_shell, np.asarray(cut_faces, dtype=np.int64)).triangulate().clean(tolerance=1.0e-7)

        # 1c. Stainless-Steel Inner Throat Wear-Ring Band (x/L in [0.39, 0.58] around rotor tips)
        L_noz = max(float(nozzle_spec.length_over_D), 0.20) * D
        R_thr = R + max(float(nozzle_spec.tip_gap_over_D), 0.002) * D - 0.0005 * D
        xs_wr = np.linspace(-0.11 * L_noz, +0.08 * L_noz, 8)

        def _make_wear_band(th_arr: np.ndarray, closed_th: bool) -> pv.PolyData:
            XW, THW = np.meshgrid(xs_wr, th_arr, indexing="ij")
            RW = np.full_like(XW, R_thr)
            pts_w = _to_view(cylindrical_to_cfd(XW, RW, THW, disk_center=dc).reshape(-1, 3))
            m_th = len(th_arr)
            f_w: List[int] = []
            j_lim = m_th if closed_th else (m_th - 1)
            for ix in range(len(xs_wr) - 1):
                for jth in range(j_lim):
                    j2 = (jth + 1) % m_th
                    f_w += [4, ix * m_th + jth, ix * m_th + j2, (ix + 1) * m_th + j2, (ix + 1) * m_th + jth]
            return pv.PolyData(pts_w, np.asarray(f_w, dtype=np.int64)).triangulate()

        nozzle_throat_poly = _make_wear_band(th, True)
        nozzle_throat_cut_poly = _make_wear_band(th_cut, False)

        # 1d. Top Headbox Hull-Mounting Strut (theta=0°) & Bottom Solepiece Heel Shoe (theta=180°)
        strut_parts: List[pv.PolyData] = []
        r_crown = float(np.max(r_out))
        for th_s, h_span, c_root_s, c_tip_s in (
            (0.0, 0.095 * D, 0.34 * D, 0.38 * D),         # Compact shipyard hull headbox neck
            (math.pi, 0.045 * D, 0.28 * D, 0.32 * D),     # Compact bottom solepiece heel shoe
        ):
            rs_st = np.linspace(r_crown - 0.035 * D, r_crown + h_span, 5)
            cs_st = np.linspace(c_root_s, c_tip_s, 5)
            phis_st = np.full(5, 0.5 * math.pi)           # 90° axial alignment (zero incidence NACA strut!)
            xs_st = np.zeros(5)
            ul_st = _build_foil_blade_rings_cfd(
                rs_st, cs_st, phis_st, xs_st, t_over_c=0.18, camber_cl=0.0,
                theta_blade_rad=th_s, hand=geom.hand, disk_center=dc, n_xi=19,
            )
            strut_parts.append(_rings_to_watertight_polydata(ul_st, _to_view))

        # 1e. Pumpjet 33 Coprime Radial Stator Guide-Vane Row (bridging hub/tailcone to decelerating shroud bore)
        pj_stator_poly = pv.PolyData()
        if prof == "33_decel":
            z_rot = max(int(geom.Z), 3)
            req_nv = getattr(nozzle_spec, "n_stator_vanes", None)
            if req_nv is not None and int(req_nv) >= 3:
                nv_pj = int(req_nv)
            else:
                pref_nv = [9, 11, 13, 7, 8] if z_rot >= 6 else [7, 9, 11]
                nv_pj = next((nv for nv in pref_nv if nv != z_rot and math.gcd(z_rot, nv) == 1), z_rot + 2)
            pos_pj = str(getattr(nozzle_spec, "stator_position", "post_swirl") or "post_swirl").strip().lower()
            x_st_pj = (-0.30 if "pre" in pos_pj else +0.30) * L_noz
            c_st_pj = float(np.clip(float(getattr(nozzle_spec, "stator_chord_over_D", None) or 0.160), 0.08, 0.24)) * D
            hx_pj = np.asarray(geom.hub_x_m, dtype=float)
            hr_pj = np.asarray(geom.hub_r_m, dtype=float)
            r_hub_loc = float(np.interp(x_st_pj, hx_pj, hr_pj)) if len(hx_pj) >= 2 else (0.72 * geom.r_hub_m)
            r_in_pj = max(0.88 * r_hub_loc, 0.42 * geom.r_hub_m, 0.08 * R)
            r_out_pj = R_thr + 0.008 * D
            rs_pj = np.linspace(r_in_pj, r_out_pj, 7)
            u_pj = np.linspace(0.0, 1.0, 7)
            cs_pj = c_st_pj * (0.94 + 0.08 * u_pj)
            phis_pj = np.radians(75.0 - 5.0 * u_pj)
            xs_pj = np.full(7, x_st_pj)
            cam_pj = -0.42 if "pre" not in pos_pj else -0.38
            pj_parts: List[pv.PolyData] = []
            for k_v in range(nv_pj):
                th_v = (2.0 * math.pi * float(k_v) / float(nv_pj) + math.pi / float(2 * nv_pj)) % (2.0 * math.pi)
                ul_pj = _build_foil_blade_rings_cfd(
                    rs_pj, cs_pj, phis_pj, xs_pj, t_over_c=0.118, camber_cl=cam_pj,
                    theta_blade_rad=th_v, hand=geom.hand, disk_center=dc, n_xi=19,
                )
                v_poly = _rings_to_watertight_polydata(ul_pj, _to_view)
                pj_parts.append(v_poly)
                strut_parts.append(v_poly)
            if pj_parts:
                pj_stator_poly = pj_parts[0]
                for mp_j in pj_parts[1:]:
                    pj_stator_poly = pj_stator_poly.merge(mp_j)
                pj_stator_poly = pj_stator_poly.clean(tolerance=1.0e-7)

        nozzle_struts_poly = strut_parts[0]
        for sp_m in strut_parts[1:]:
            nozzle_struts_poly = nozzle_struts_poly.merge(sp_m)
        nozzle_struts_poly = nozzle_struts_poly.clean(tolerance=1.0e-7)
    else:
        nozzle_poly = pv.PolyData()
        pj_stator_poly = pv.PolyData()

    # 2. PBCF Fins PolyData (seated cleanly into actual aft boss-cap radius so fins never float detached!)
    if bool(esd_spec.pbcf_enabled):
        st0 = sorted(geom.stations, key=lambda s: float(s.r_m))[0]
        hx_arr = np.asarray(geom.hub_x_m, dtype=float)
        hr_arr = np.asarray(geom.hub_r_m, dtype=float)
        x_hub_aft = float(hx_arr[-1]) if len(hx_arr) >= 2 else 0.18 * D
        x_fin_raw = float(st0.rake_gen_m) + 0.52 * abs(st0.chord_m * math.sin(st0.phi_rad)) + 0.032 * D
        x_fin_mid = min(x_fin_raw, x_hub_aft - 0.28 * geom.r_hub_m)
        r_cap = float(np.interp(x_fin_mid, hx_arr, hr_arr)) if len(hx_arr) >= 2 else (0.78 * geom.r_hub_m)
        r_cap = max(r_cap, 0.42 * geom.r_hub_m)
        r_fin = min(max(float(esd_spec.pbcf_fin_radius_over_R) * R, 1.18 * geom.r_hub_m), 1.36 * geom.r_hub_m)
        rs_f = np.linspace(0.66 * r_cap, r_fin, 6)
        cs_f = (0.046 * D) * (1.0 - 0.32 * np.linspace(0.0, 1.0, 6) ** 1.6)
        phis_f = np.full(6, math.radians(56.0))
        xs_f = np.full(6, x_fin_mid)
        phase_pbcf = math.pi / float(geom.Z)
        fin_thetas = blade_angles(geom.Z, hand=geom.hand, theta0=phase_pbcf)

        pbcf_parts: List[pv.PolyData] = []
        for th_f in fin_thetas:
            ul_f = _build_foil_blade_rings_cfd(
                rs_f, cs_f, phis_f, xs_f, t_over_c=0.095, camber_cl=0.32,
                theta_blade_rad=float(th_f), hand=geom.hand, disk_center=dc, n_xi=19,
            )
            pbcf_parts.append(_rings_to_watertight_polydata(ul_f, _to_view))
        pbcf_poly = pbcf_parts[0]
        for mp in pbcf_parts[1:]:
            pbcf_poly = pbcf_poly.merge(mp)
    else:
        pbcf_poly = pv.PolyData()

    # 3. Upstream Pre-Swirl Stator (PSS) + Coaxial Stern-Tube Bossing & Tailshaft PolyData
    if bool(esd_spec.pss_enabled):
        nb_pss = int(np.clip(esd_spec.pss_n_blades, 3, 6))
        x_pss = -max(float(esd_spec.pss_axial_offset_over_D), 0.18) * D
        rs_s = np.linspace(0.84 * geom.r_hub_m, 0.90 * R, 8)
        u_s = np.linspace(0.0, 1.0, 8)
        cs_s = (0.115 * D) * (1.0 - 0.32 * (u_s ** 1.8))
        # Stator blades stand nearly axial (~78 deg from circumferential plane, cambered to deflect counter-swirl)
        phis_s = np.radians(76.0 - 6.0 * u_s)
        xs_s = np.full(8, x_pss)
        stator_thetas = _pss_stator_angles_rad(nb_pss, geom.hand)

        pss_parts: List[pv.PolyData] = []
        for th_s in stator_thetas:
            ul_s = _build_foil_blade_rings_cfd(
                rs_s, cs_s, phis_s, xs_s, t_over_c=0.115, camber_cl=-0.42,
                theta_blade_rad=float(th_s), hand=geom.hand, disk_center=dc, n_xi=19,
            )
            pss_parts.append(_rings_to_watertight_polydata(ul_s, _to_view))

        # Coaxial stern-tube bossing + tailshaft connecting PSS roots directly into propeller hub forward face
        hx_arr = np.asarray(geom.hub_x_m, dtype=float)
        x_hub_f = float(hx_arr[0]) if len(hx_arr) >= 2 else -0.10 * D
        xs_tb = np.linspace(x_pss - 0.14 * D, x_hub_f + 0.02 * D, 12)
        u_tb = (xs_tb - xs_tb[0]) / max(xs_tb[-1] - xs_tb[0], 1e-6)
        rs_tb = geom.r_hub_m * (0.98 - 0.28 * (np.clip((u_tb - 0.55) / 0.35, 0.0, 1.0) ** 1.5))
        xs_tb_c = np.concatenate([[xs_tb[0]], xs_tb, [xs_tb[-1]]])
        rs_tb_c = np.concatenate([[0.0], rs_tb, [0.0]])
        nt_tb = 36
        th_tb = np.linspace(0.0, 2.0 * math.pi, nt_tb, endpoint=False)
        XTB, THTB = np.meshgrid(xs_tb_c, th_tb, indexing="ij")
        RTB, _ = np.meshgrid(rs_tb_c, th_tb, indexing="ij")
        pts_tb = _to_view(cylindrical_to_cfd(XTB, RTB, THTB, disk_center=dc).reshape(-1, 3))
        tb_faces: List[int] = []
        for i_t in range(len(xs_tb_c) - 1):
            for j_t in range(nt_tb):
                j2_t = (j_t + 1) % nt_tb
                tb_faces += [4, i_t * nt_tb + j_t, i_t * nt_tb + j2_t, (i_t + 1) * nt_tb + j2_t, (i_t + 1) * nt_tb + j_t]
        pss_parts.append(pv.PolyData(pts_tb, np.asarray(tb_faces, dtype=np.int64)).triangulate())

        pss_poly = pss_parts[0]
        for ms in pss_parts[1:]:
            pss_poly = pss_poly.merge(ms)
    else:
        pss_poly = pv.PolyData()

    return {
        "nozzle": nozzle_poly,
        "nozzle_cutaway": nozzle_cutaway_poly,
        "nozzle_throat": nozzle_throat_poly,
        "nozzle_throat_cutaway": nozzle_throat_cut_poly,
        "nozzle_struts": nozzle_struts_poly,
        "pumpjet_stator": pj_stator_poly,
        "pbcf": pbcf_poly,
        "pss": pss_poly,
    }


def _build_nozzle_solid_ocp(geom: BladeGeometry, nozzle_spec: NozzleSpec) -> TopoDS_Shape:
    """Build a watertight ``BRepCheck_Analyzer``-valid 360-degree revolved OpenCascade NURBS solid for the Kort nozzle."""
    xp, yp, zp = (float(geom.disk_center_cfd_m[0]), float(geom.disk_center_cfd_m[1]), float(geom.disk_center_cfd_m[2]))
    _, x_m, r_in, r_out = _nozzle_closed_meridian_loop_m(geom, nozzle_spec, n_side=29)

    # Single continuous C^2 B-spline from TE_inner -> inner wall -> rounded LE nose -> outer wall -> TE_outer
    pts_curve = [cq.Vector(xp + float(x), yp, zp + float(r)) for x, r in zip(x_m[::-1], r_in[::-1])]
    pts_curve.extend([cq.Vector(xp + float(x), yp, zp + float(r)) for x, r in zip(x_m[1:], r_out[1:])])

    e_wrap = cq.Edge.makeSpline(pts_curve)
    e_te = cq.Edge.makeLine(pts_curve[-1], pts_curve[0])
    w_noz = cq.Wire.assembleEdges([e_wrap, e_te])
    f_noz = cq.Face.makeFromWires(w_noz)
    s_noz = cq.Solid.revolve(f_noz, 360.0, cq.Vector(xp, yp, zp), cq.Vector(xp - 1.0, yp, zp))
    fixed = cad._fix_ocp_shape(s_noz.wrapped)
    if not BRepCheck_Analyzer(fixed).IsValid():
        raise RuntimeError("BRepCheck_Analyzer failed on Kort nozzle solid.")
    return fixed


def _loft_foil_solid_cq(
    sections_ul: Sequence[Tuple[np.ndarray, np.ndarray]],
    disk_center: Sequence[float],
) -> cq.Shape:
    """Loft a watertight planar-capped 3-edge NURBS solid from ``[(pu, pl), ...]``."""
    yp, zp = float(disk_center[1]), float(disk_center[2])
    wires: List[cq.Wire] = []
    n_sec = len(sections_ul)
    for idx, (pu_raw, pl_raw) in enumerate(sections_ul):
        pu = pu_raw.copy()
        pl = pl_raw.copy()
        if idx in (0, n_sec - 1):
            # Project end section onto exact radial normal plane so Planar Root & Tip Caps are strictly flat
            mid = 0.5 * (pu[len(pu) // 2] + pl[len(pl) // 2])
            er = np.array([0.0, mid[1] - yp, mid[2] - zp], dtype=float)
            er /= max(float(np.linalg.norm(er)), 1.0e-12)
            pu = pu - np.einsum("ij,j->i", pu - mid[None, :], er)[:, None] * er[None, :]
            pl = pl - np.einsum("ij,j->i", pl - mid[None, :], er)[:, None] * er[None, :]
        wires.append(cad._make_3edge_wire_cq(pu, pl))

    raw = cq.Solid.makeLoft(wires, ruled=False)
    fixed = cad._fix_ocp_shape(raw.wrapped)
    if not BRepCheck_Analyzer(fixed).IsValid():
        fixed = cad._fix_ocp_shape(cq.Solid.makeLoft(wires, ruled=True).wrapped)
    return cq.Shape(fixed)


def _write_step_metres(shape: TopoDS_Shape, path: Path) -> Path:
    """Write ``shape`` to ``path`` in exact metre units (``write.step.unit = M`` set AFTER ``STEPControl_Writer()``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    prev_xc = str(Interface_Static.CVal_s("xstep.cascade.unit") or "MM")
    prev_ws = str(Interface_Static.CVal_s("write.step.unit") or "MM")
    try:
        writer = STEPControl_Writer()
        Interface_Static.SetCVal_s("xstep.cascade.unit", "M")
        Interface_Static.SetCVal_s("write.step.unit", "M")
        writer.Transfer(shape, STEPControl_AsIs)
        status = writer.Write(str(path))
        if status != IFSelect_RetDone:
            raise RuntimeError(f"OpenCascade STEPControl_Writer failed writing {path}")
    finally:
        Interface_Static.SetCVal_s("xstep.cascade.unit", prev_xc)
        Interface_Static.SetCVal_s("write.step.unit", prev_ws)
    return path


def export_nozzle_and_esd_step(
    geom: BladeGeometry,
    nozzle_spec: NozzleSpec,
    esd_spec: ESDSpec,
    out_dir: Union[str, Path],
    *,
    prefer_propforge_ap242: bool = True,
) -> Dict[str, str]:
    """Export watertight untessellated ISO 10303-242 (`AP242`) NURBS `.step` solids
    (`propeller_kort_nozzle.step`, `propeller_esd_appendages.step`) in SI metres via PropForge's
    zero-OpenCASCADE analytical STEP engine (with optional legacy OCP fallback if requested).
    """
    if prefer_propforge_ap242 or not _HAS_OCP:
        from propforge.topology.esd_pbcf import export_nozzle_and_esd_step_ap242

        raw = export_nozzle_and_esd_step_ap242(geom, nozzle_spec, esd_spec, out_dir)
        out_paths: Dict[str, str] = {}
        if "kort_nozzle_step" in raw:
            out_paths["kort_nozzle_step"] = str(raw["kort_nozzle_step"])
        if "esd_appendages_step" in raw:
            out_paths["esd_appendages_step"] = str(raw["esd_appendages_step"])
        return out_paths

    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, str] = {}

    D = float(geom.D_m)
    R = 0.5 * D
    dc = geom.disk_center_cfd_m
    prof = _normalize_nozzle_profile(nozzle_spec.profile)

    if bool(nozzle_spec.enabled) and prof != "none":
        noz_shape = _build_nozzle_solid_ocp(geom, nozzle_spec)
        p_noz = _write_step_metres(noz_shape, od / "propeller_kort_nozzle.step")
        _, ok_noz = cad.read_and_validate_step(p_noz)
        if not ok_noz:
            raise RuntimeError(f"Exported STEP failed BRepCheck validation: {p_noz}")
        exported["kort_nozzle_step"] = str(p_noz)

    is_pj_step = bool(nozzle_spec.enabled) and prof == "33_decel"
    if bool(esd_spec.pbcf_enabled) or bool(esd_spec.pss_enabled) or is_pj_step:
        builder = BRep_Builder()
        comp = TopoDS_Compound()
        builder.MakeCompound(comp)

        if is_pj_step:
            L_noz_s = max(float(nozzle_spec.length_over_D), 0.20) * D
            R_thr_s = R + max(float(nozzle_spec.tip_gap_over_D), 0.002) * D
            z_rot_s = max(int(geom.Z), 3)
            req_nvs = getattr(nozzle_spec, "n_stator_vanes", None)
            if req_nvs is not None and int(req_nvs) >= 3:
                nv_s = int(req_nvs)
            else:
                pref_s = [9, 11, 13, 7, 8] if z_rot_s >= 6 else [7, 9, 11]
                nv_s = next((nv for nv in pref_s if nv != z_rot_s and math.gcd(z_rot_s, nv) == 1), z_rot_s + 2)
            pos_s = str(getattr(nozzle_spec, "stator_position", "post_swirl") or "post_swirl").strip().lower()
            x_st_s = (-0.30 if "pre" in pos_s else +0.30) * L_noz_s
            c_st_s = float(np.clip(float(getattr(nozzle_spec, "stator_chord_over_D", None) or 0.160), 0.08, 0.24)) * D
            hx_s = np.asarray(geom.hub_x_m, dtype=float)
            hr_s = np.asarray(geom.hub_r_m, dtype=float)
            r_hub_s = float(np.interp(x_st_s, hx_s, hr_s)) if len(hx_s) >= 2 else (0.72 * geom.r_hub_m)
            rs_pjs = np.linspace(max(0.88 * r_hub_s, 0.42 * geom.r_hub_m, 0.08 * R), R_thr_s + 0.006 * D, 6)
            u_pjs = np.linspace(0.0, 1.0, 6)
            cs_pjs = c_st_s * (0.94 + 0.08 * u_pjs)
            phis_pjs = np.radians(75.0 - 5.0 * u_pjs)
            xs_pjs = np.full(6, x_st_s)
            for k_vs in range(nv_s):
                th_vs = (2.0 * math.pi * float(k_vs) / float(nv_s) + math.pi / float(2 * nv_s)) % (2.0 * math.pi)
                ul_pjs = _build_foil_blade_rings_cfd(
                    rs_pjs, cs_pjs, phis_pjs, xs_pjs, t_over_c=0.118, camber_cl=-0.40,
                    theta_blade_rad=th_vs, hand=geom.hand, disk_center=dc, n_xi=19,
                )
                vane_cq = _loft_foil_solid_cq(ul_pjs, dc)
                builder.Add(comp, vane_cq.wrapped)

        if bool(esd_spec.pbcf_enabled):
            st0 = sorted(geom.stations, key=lambda s: float(s.r_m))[0]
            hx_arr = np.asarray(geom.hub_x_m, dtype=float)
            hr_arr = np.asarray(geom.hub_r_m, dtype=float)
            x_hub_aft = float(hx_arr[-1]) if len(hx_arr) >= 2 else 0.18 * D
            x_fin_raw = float(st0.rake_gen_m) + 0.52 * abs(st0.chord_m * math.sin(st0.phi_rad)) + 0.032 * D
            x_fin_mid = min(x_fin_raw, x_hub_aft - 0.28 * geom.r_hub_m)
            r_cap = max(float(np.interp(x_fin_mid, hx_arr, hr_arr)) if len(hx_arr) >= 2 else (0.78 * geom.r_hub_m), 0.42 * geom.r_hub_m)
            r_fin = min(max(float(esd_spec.pbcf_fin_radius_over_R) * R, 1.18 * geom.r_hub_m), 1.36 * geom.r_hub_m)
            rs_f = np.linspace(0.66 * r_cap, r_fin, 5)
            cs_f = (0.048 * D) * (1.0 - 0.30 * np.linspace(0.0, 1.0, 5) ** 1.6)
            phis_f = np.full(5, math.radians(56.0))
            xs_f = np.full(5, x_fin_mid)
            phase_pbcf = math.pi / float(geom.Z)
            for th_f in blade_angles(geom.Z, hand=geom.hand, theta0=phase_pbcf):
                ul_f = _build_foil_blade_rings_cfd(
                    rs_f, cs_f, phis_f, xs_f, t_over_c=0.10, camber_cl=0.30,
                    theta_blade_rad=float(th_f), hand=geom.hand, disk_center=dc, n_xi=19,
                )
                fin_cq = _loft_foil_solid_cq(ul_f, dc)
                builder.Add(comp, fin_cq.wrapped)

        if bool(esd_spec.pss_enabled):
            nb_pss = int(np.clip(esd_spec.pss_n_blades, 3, 6))
            x_pss = -max(float(esd_spec.pss_axial_offset_over_D), 0.18) * D
            rs_s = np.linspace(0.92 * geom.r_hub_m, 0.90 * R, 6)
            u_s = np.linspace(0.0, 1.0, 6)
            cs_s = (0.115 * D) * (1.0 - 0.30 * (u_s ** 1.8))
            phis_s = np.radians(76.0 - 6.0 * u_s)
            xs_s = np.full(6, x_pss)
            for th_s in _pss_stator_angles_rad(nb_pss, geom.hand):
                ul_s = _build_foil_blade_rings_cfd(
                    rs_s, cs_s, phis_s, xs_s, t_over_c=0.12, camber_cl=-0.40,
                    theta_blade_rad=float(th_s), hand=geom.hand, disk_center=dc, n_xi=19,
                )
                stator_cq = _loft_foil_solid_cq(ul_s, dc)
                builder.Add(comp, stator_cq.wrapped)

        esd_shape = cad._fix_ocp_shape(comp)
        p_esd = _write_step_metres(esd_shape, od / "propeller_esd_appendages.step")
        _, ok_esd = cad.read_and_validate_step(p_esd)
        if not ok_esd:
            raise RuntimeError(f"Exported STEP failed BRepCheck validation: {p_esd}")
        exported["esd_appendages_step"] = str(p_esd)

    return exported


def assess_propulsor_regime_suitability(
    geom_or_D_m: Any,
    cond: OperatingCondition,
    nozzle_spec: NozzleSpec,
    esd_spec: ESDSpec,
    *,
    n_propellers: int = 1,
    hull_LWL_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate practical naval-architecture vessel-regime suitability for Kort nozzles & ESD appendages.

    Checks thrust-loading coefficient ``C_Th``, ship speed ``V_S [knots]``, hull Froude number ``Fn``, and wake
    fraction ``w_eff`` against established MARIN / SNAME / Carlton propulsor selection boundaries.
    """
    D = float(geom_or_D_m.D_m if hasattr(geom_or_D_m, "D_m") else geom_or_D_m)
    vs_raw = max(float(cond.ship_speed_ms), 0.0)
    is_bollard_reg = vs_raw < 0.25
    vs_ms = vs_raw
    vs_kn = vs_ms / 0.5144444444444445
    va_ms = max(float(cond.V_A_mean), 0.0)
    a0 = max(0.25 * math.pi * (D ** 2), 1e-9)
    cth = 999.0 if is_bollard_reg else (float(cond.thrust_req_N) / max(0.5 * float(cond.rho) * (max(va_ms, 0.10) ** 2) * a0, 1.0))
    fn_val = (
        float(vs_ms / math.sqrt(G_ACCEL * float(hull_LWL_m)))
        if (hull_LWL_m is not None and float(hull_LWL_m) > 0.5)
        else None
    )

    warnings_out: List[str] = []
    nozzle_suitable = True
    pss_suitable = True
    prof = str(nozzle_spec.profile or "none").strip()

    if bool(nozzle_spec.enabled) and prof.lower() != "none":
        if prof in ("19A", "37"):
            low_cth = cth < 0.85
            high_spd = vs_kn > 16.0
            high_fn_light = (cth < 1.40) and (fn_val is not None and fn_val > 0.25)
            if low_cth or high_spd or high_fn_light:
                nozzle_suitable = False
                fn_tag = f", Fn = {fn_val:.2f}" if fn_val is not None else ""
                warnings_out.append(
                    f"Regime mismatch: Accelerating Kort Nozzle {prof} requires heavy thrust loading (C_Th >= 0.85) and "
                    f"moderate speed (<= 16 kn), whereas current point has C_Th = {cth:.2f}, "
                    f"V_S = {vs_kn:.1f} kn{fn_tag}. Shroud profile drag penalizes efficiency; prefer an open skewed propeller "
                    "or Nozzle 33 decelerating pumpjet."
                )

    if bool(esd_spec.pss_enabled):
        w_eff = float(cond.wake_fraction_eff)
        if int(n_propellers) >= 2 and w_eff < 0.16:
            pss_suitable = False
            warnings_out.append(
                f"Regime mismatch: Upstream Pre-Swirl Stator (PSS) on a low-wake twin-screw open shaft "
                f"(w_eff = {w_eff:.3f} < 0.16) adds parasitic appendage drag exceeding swirl recovery; "
                "prefer PBCF alone or wake-adapted outward/inward rotation."
            )

    return {
        "suitable": bool(nozzle_suitable and pss_suitable),
        "nozzle_suitable": bool(nozzle_suitable),
        "pss_suitable": bool(pss_suitable),
        "C_Th": round(float(cth), 4),
        "V_S_knots": round(float(vs_kn), 2),
        "froude_Fn": round(float(fn_val), 4) if fn_val is not None else None,
        "warnings": warnings_out,
    }
