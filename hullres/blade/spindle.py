"""
spindle.py — Radial/tilted spindle axis SO(3) pitch kinematics and spindle torque integration.

Built as a Day-1 Controllable-Pitch Propeller (CPP) architectural seam:
- For FPP (``pitch_offset_deg == 0.0``), rotation is the exact 3x3 identity matrix, while hydrodynamic
  and centrifugal spindle moments about the blade reference spindle axis are still computed and reported.
- For CPP (next stage), setting ``pitch_offset_deg`` rotates 3D NURBS surfaces, BEM panels, FEM meshes,
  and OpenCascade solids rigidly about the spindle axis in CFD coordinates, preserving exact geometry
  whereas naive cylindrical pitch offsets would distort blade chord and radial extents.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Sequence, Tuple

import numpy as np

from .frames import cylindrical_3d_to_section, hand_sign, section_to_3d_cylindrical
from .spec import BladeGeometry, RadialStation, SpindleAxisSpec


def spindle_origin_and_axis(
    spindle: SpindleAxisSpec,
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
    blade_theta_rad: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(origin_cfd, unit_axis_cfd)`` of a blade's spindle axis at polar angle ``blade_theta_rad``.

    With ``tilt_deg = 0``, the spindle axis points radially outward along ``(0, sin(theta), cos(theta))``
    from ``(x_p + x_spindle_m, y_p, z_p)``. Positive ``tilt_deg`` tilts the axis aft (+x).
    """
    xp, yp, zp = float(disk_center[0]), float(disk_center[1]), float(disk_center[2])
    origin = np.array([xp + float(spindle.x_spindle_m), yp, zp], dtype=float)
    tilt = math.radians(float(spindle.tilt_deg))
    er = np.array([0.0, math.sin(float(blade_theta_rad)), math.cos(float(blade_theta_rad))], dtype=float)
    ex = np.array([1.0, 0.0, 0.0], dtype=float)
    axis = math.cos(tilt) * er + math.sin(tilt) * ex
    axis /= max(float(np.linalg.norm(axis)), 1e-15)
    return origin, axis


def rodrigues_matrix(unit_axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Exact 3x3 proper orthogonal SO(3) rotation matrix around ``unit_axis`` by ``angle_rad``."""
    u = np.asarray(unit_axis, dtype=float)
    u = u / max(float(np.linalg.norm(u)), 1e-15)
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=float)
    I3 = np.eye(3, dtype=float)
    c, s = math.cos(float(angle_rad)), math.sin(float(angle_rad))
    return I3 + s * K + (1.0 - c) * (K @ K)


def pitch_rotation_angle_rad(delta_pitch_deg: float, hand: str = "right") -> float:
    """Signed right-hand-rule rotation angle around the outward radial spindle axis so ``+delta_pitch_deg``
    increases geometric pitch angle ``phi`` (moves leading edge toward -x and trailing edge toward +x).

    Verification at key blade (theta = 0, outward radial axis +z):
    - Right-handed (eps = +1): LE is at +y, TE is at -y. Increasing pitch moves LE toward -x and TE toward +x.
      Right-hand rotation around +z by +alpha maps +y -> (-sin(alpha), cos(alpha), 0), i.e. toward -x!
      Wait: R_z(+alpha) * [0, 1, 0]^T = [-sin(alpha), cos(alpha), 0]^T -> x becomes -sin(alpha) < 0 (upstream)!
      And TE at [0, -1, 0]^T maps to [+sin(alpha), -cos(alpha), 0]^T -> x becomes +sin(alpha) > 0 (downstream)!
    - Left-handed (eps = -1): LE is at -y, TE is at +y, so sign flips: ``+eps * radians(delta_pitch_deg)``.
    """
    return hand_sign(hand) * math.radians(float(delta_pitch_deg))


def rotate_points_spindle(
    pts_cfd: np.ndarray,
    delta_pitch_deg: float,
    spindle: SpindleAxisSpec,
    *,
    hand: str = "right",
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
    blade_theta_rad: float = 0.0,
) -> np.ndarray:
    """Rotate 3D point array ``(..., 3)`` around the blade's spindle axis by ``delta_pitch_deg``."""
    p = np.asarray(pts_cfd, dtype=float)
    if abs(float(delta_pitch_deg)) < 1e-14:
        return p.copy()
    origin, axis = spindle_origin_and_axis(spindle, disk_center=disk_center, blade_theta_rad=blade_theta_rad)
    ang = pitch_rotation_angle_rad(delta_pitch_deg, hand=hand)
    R = rodrigues_matrix(axis, ang)
    return (p - origin) @ R.T + origin


def rotate_vectors_spindle(
    vecs_cfd: np.ndarray,
    delta_pitch_deg: float,
    spindle: SpindleAxisSpec,
    *,
    hand: str = "right",
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
    blade_theta_rad: float = 0.0,
) -> np.ndarray:
    """Rotate free 3D vectors (normals, velocities) around the blade's spindle axis."""
    v = np.asarray(vecs_cfd, dtype=float)
    if abs(float(delta_pitch_deg)) < 1e-14:
        return v.copy()
    _, axis = spindle_origin_and_axis(spindle, disk_center=disk_center, blade_theta_rad=blade_theta_rad)
    ang = pitch_rotation_angle_rad(delta_pitch_deg, hand=hand)
    R = rodrigues_matrix(axis, ang)
    return v @ R.T


def rotate_blade_geometry(geom: BladeGeometry, delta_pitch_deg: float) -> BladeGeometry:
    """Return a re-pitched copy of ``geom`` rotated rigidly around ``geom.spindle`` by ``delta_pitch_deg``.

    Updates both ``spindle.pitch_offset_deg`` and re-projects station curves onto coaxial cylinders for 1D/2D
    solvers while exact 3D CAD/BEM builders can also apply :func:`rotate_points_spindle` directly.
    """
    out = copy.deepcopy(geom)
    if abs(float(delta_pitch_deg)) < 1e-12:
        return out
    out.spindle.pitch_offset_deg = float(geom.spindle.pitch_offset_deg) + float(delta_pitch_deg)
    dphi = math.radians(float(delta_pitch_deg))
    for st in out.stations:
        pts_u = section_to_3d_cylindrical(
            st.s_upper, st.y_upper, r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad,
            rake_gen_m=st.rake_gen_m, hand=out.hand, theta_blade_rad=0.0, disk_center=out.disk_center_cfd_m,
        )
        pts_l = section_to_3d_cylindrical(
            st.s_lower, st.y_lower, r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad,
            rake_gen_m=st.rake_gen_m, hand=out.hand, theta_blade_rad=0.0, disk_center=out.disk_center_cfd_m,
        )
        pts_u_rot = rotate_points_spindle(
            pts_u, delta_pitch_deg, geom.spindle, hand=out.hand, disk_center=out.disk_center_cfd_m, blade_theta_rad=0.0,
        )
        pts_l_rot = rotate_points_spindle(
            pts_l, delta_pitch_deg, geom.spindle, hand=out.hand, disk_center=out.disk_center_cfd_m, blade_theta_rad=0.0,
        )
        phi_new = float(np.clip(st.phi_rad + dphi, math.radians(-45.0), math.radians(82.0)))
        _, su_new, yu_new = cylindrical_3d_to_section(
            pts_u_rot, phi_rad=phi_new, skew_rad=st.skew_rad, rake_gen_m=st.rake_gen_m,
            hand=out.hand, theta_blade_rad=0.0, disk_center=out.disk_center_cfd_m,
        )
        _, sl_new, yl_new = cylindrical_3d_to_section(
            pts_l_rot, phi_rad=phi_new, skew_rad=st.skew_rad, rake_gen_m=st.rake_gen_m,
            hand=out.hand, theta_blade_rad=0.0, disk_center=out.disk_center_cfd_m,
        )
        st.phi_rad = phi_new
        st.pitch_m = 2.0 * math.pi * st.r_m * math.tan(phi_new)
        st.pitch_over_D = st.pitch_m / max(out.D_m, 1e-12)
        st.s_upper, st.y_upper = su_new, yu_new
        st.s_lower, st.y_lower = sl_new, yl_new
    return out


def spindle_torque_from_surface_loads(
    panel_centers_cfd: np.ndarray,
    panel_forces_cfd: np.ndarray,
    spindle: SpindleAxisSpec,
    *,
    hand: str = "right",
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
    blade_theta_rad: float = 0.0,
) -> float:
    """Hydrodynamic spindle torque Q_s,hydro [N m] on one blade (positive tending to *increase* pitch)."""
    pts = np.asarray(panel_centers_cfd, dtype=float).reshape(-1, 3)
    fcs = np.asarray(panel_forces_cfd, dtype=float).reshape(-1, 3)
    origin, axis = spindle_origin_and_axis(spindle, disk_center=disk_center, blade_theta_rad=blade_theta_rad)
    arm = pts - origin[None, :]
    moment_vec = np.cross(arm, fcs).sum(axis=0)
    # Positive pitch direction matches +hand_sign(hand) around outward axis
    return float(hand_sign(hand) * np.dot(moment_vec, axis))


def spindle_torque_centrifugal(
    elem_centers_cfd: np.ndarray,
    elem_volumes_m3: np.ndarray,
    rho_material: float,
    omega_rad_s: float,
    spindle: SpindleAxisSpec,
    *,
    hand: str = "right",
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
    blade_theta_rad: float = 0.0,
) -> Dict[str, float]:
    """Centrifugal twisting moment Q_s,cent [N m] and radial centrifugal pull F_c [N] of one 3D solid blade."""
    pts = np.asarray(elem_centers_cfd, dtype=float).reshape(-1, 3)
    vols = np.asarray(elem_volumes_m3, dtype=float).ravel()
    xp, yp, zp = float(disk_center[0]), float(disk_center[1]), float(disk_center[2])
    # Centrifugal body force density f_c = rho_m * omega^2 * r_perp_vec = rho_m * omega^2 * (0, y - yp, z - zp)
    r_perp = np.column_stack([np.zeros(len(pts)), pts[:, 1] - yp, pts[:, 2] - zp])
    forces = float(rho_material) * (float(omega_rad_s) ** 2) * r_perp * vols[:, None]
    origin, axis = spindle_origin_and_axis(spindle, disk_center=disk_center, blade_theta_rad=blade_theta_rad)
    moment_vec = np.cross(pts - origin[None, :], forces).sum(axis=0)
    q_s = float(hand_sign(hand) * np.dot(moment_vec, axis))
    f_radial = float(np.dot(forces.sum(axis=0), axis))
    return {"Q_spindle_centrifugal_Nm": q_s, "F_centrifugal_radial_N": f_radial}
