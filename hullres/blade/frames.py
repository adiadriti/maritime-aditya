"""
frames.py — Reversible coordinate & velocity transforms between the ``hullres`` CFD frame and the ITTC propeller frame.

Conventions (ITTC 7.5-02-03-02.3 & Carlton Ch. 3, matched to ``hullres.wake`` and ``hullres.propeller``):
- ``hullres`` CFD frame:
    +x aft (direction of undisturbed flow relative to ship), +y starboard, +z vertically up.
    Disk centre at (x_p, y_p, z_p). Polar angle ``theta`` = 0 at 12 o'clock (+z), increasing clockwise when
    looking forward:
        y - y_p = r * sin(theta),    z - z_p = r * cos(theta).
- Handedness ``epsilon``:
    Right-handed screw (``hand='right'``, ``epsilon = +1``) rotates clockwise when looking forward (d(theta)/dt = +Omega).
    Left-handed screw (``hand='left'``, ``epsilon = -1``) rotates counter-clockwise when looking forward (d(theta)/dt = -Omega).
- Cylindrical foil wrapping on cylinder of radius ``r``:
    ``s_c`` [m] along pitch helix from mid-chord (s_c = -c/2 at leading edge, +c/2 at trailing edge).
    ``y_sec`` [m] perpendicular to pitch helix on cylinder (+y_sec toward suction side / upstream back; -y_sec toward pressure face).
    ``phi`` [rad] = atan(P / (2*pi*r)) local geometric pitch angle.
    ``skew_rad`` [rad] positive aft-swept opposite to rotation direction (-epsilon * theta).
    ``rake_gen_m`` [m] generator rake (+x aft); skew-induced rake is ``r * skew_rad * tan(phi)``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def hand_sign(hand: str) -> float:
    """+1.0 for a right-handed propeller, -1.0 for a left-handed propeller."""
    return 1.0 if str(hand or "right").strip().lower().startswith("r") else -1.0


def blade_angles(Z: int, hand: str = "right", theta0: float = 0.0) -> np.ndarray:
    """Reference generator polar angles theta_k [rad] of all Z blades (k = 0 .. Z-1)."""
    eps = hand_sign(hand)
    k = np.arange(int(Z), dtype=float)
    return (float(theta0) - eps * 2.0 * math.pi * k / float(Z)) % (2.0 * math.pi)


def wrap_angle_signed(angle_rad: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) into (-pi, pi]."""
    a = np.asarray(angle_rad, dtype=float)
    w = (a + math.pi) % (2.0 * math.pi) - math.pi
    return float(w) if np.ndim(angle_rad) == 0 else w


def cylindrical_to_cfd(
    x_local: np.ndarray | float,
    r: np.ndarray | float,
    theta: np.ndarray | float,
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Map propeller cylindrical coordinates (x_local, r, theta) to CFD Cartesian (x, y, z)."""
    xl, rr, th = np.broadcast_arrays(
        np.asarray(x_local, dtype=float),
        np.asarray(r, dtype=float),
        np.asarray(theta, dtype=float),
    )
    xp, yp, zp = (float(disk_center[0]), float(disk_center[1]), float(disk_center[2]))
    x = xp + xl
    y = yp + rr * np.sin(th)
    z = zp + rr * np.cos(th)
    return np.stack([x, y, z], axis=-1)


def cfd_to_cylindrical(
    pts_cfd: np.ndarray,
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of :func:`cylindrical_to_cfd`: returns (x_local, r, theta in [0, 2*pi))."""
    p = np.asarray(pts_cfd, dtype=float)
    xp, yp, zp = (float(disk_center[0]), float(disk_center[1]), float(disk_center[2]))
    xl = p[..., 0] - xp
    dy = p[..., 1] - yp
    dz = p[..., 2] - zp
    r = np.hypot(dy, dz)
    theta = np.arctan2(dy, dz) % (2.0 * math.pi)
    return xl, r, theta


def section_to_3d_cylindrical(
    s_c: np.ndarray,
    y_sec: np.ndarray,
    *,
    r: float,
    phi_rad: float,
    skew_rad: float = 0.0,
    rake_gen_m: float = 0.0,
    hand: str = "right",
    theta_blade_rad: float = 0.0,
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
    include_skew_rake: bool = True,
) -> np.ndarray:
    """Wrap 2D foil coordinates (s_c, y_sec) isometrically onto the cylinder of radius ``r``.

    When ``include_skew_rake=True`` (standard ITTC cylindrical definition), mid-chord lies at
    ``x_ref = rake_gen_m + r * skew_rad * tan(phi_rad)`` so pure skew moves along the pitch helix;
    when ``False``, ``rake_gen_m`` is already the total axial rake ``x_ref``.
    """
    rr = max(float(r), 1e-9)
    eps = hand_sign(hand)
    sp, cp = math.sin(float(phi_rad)), math.cos(float(phi_rad))
    s_arr = np.asarray(s_c, dtype=float)
    y_arr = np.asarray(y_sec, dtype=float)
    x_ref = float(rake_gen_m) + (rr * float(skew_rad) * math.tan(float(phi_rad)) if include_skew_rake else 0.0)
    x_loc = x_ref + s_arr * sp - y_arr * cp
    arc_u = s_arr * cp + y_arr * sp
    theta = float(theta_blade_rad) - eps * (float(skew_rad) + arc_u / rr)
    return cylindrical_to_cfd(x_loc, rr, theta, disk_center=disk_center)


def cylindrical_3d_to_section(
    pts_cfd: np.ndarray,
    *,
    phi_rad: float,
    skew_rad: float = 0.0,
    rake_gen_m: float = 0.0,
    hand: str = "right",
    theta_blade_rad: float = 0.0,
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
    include_skew_rake: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact isometric inverse of :func:`section_to_3d_cylindrical`: returns ``(r, s_c, y_sec)``."""
    xl, r, theta = cfd_to_cylindrical(pts_cfd, disk_center=disk_center)
    eps = hand_sign(hand)
    sp, cp = math.sin(float(phi_rad)), math.cos(float(phi_rad))
    x_ref = float(rake_gen_m) + (r * float(skew_rad) * math.tan(float(phi_rad)) if include_skew_rake else 0.0)
    dx = xl - x_ref
    dth_rot = wrap_angle_signed(-eps * (theta - float(theta_blade_rad)) - float(skew_rad))
    du = r * dth_rot
    s_c = dx * sp + du * cp
    y_sec = -dx * cp + du * sp
    return r, s_c, y_sec


def velocity_cfd_to_propeller(
    u_x: np.ndarray,
    u_y: np.ndarray,
    u_z: np.ndarray,
    theta: np.ndarray,
    hand: str = "right",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project CFD Cartesian velocity (u_x, u_y, u_z) onto (u_a, u_r, u_t) at polar angle ``theta``.

    ``u_a``: axial (+x aft).
    ``u_r``: radially outward from shaft axis.
    ``u_t``: circumferential in the direction of blade rotation (+epsilon * e_theta), so relative
             tangential inflow seen by the blade is ``Omega * r - u_t``.
    """
    eps = hand_sign(hand)
    ux = np.asarray(u_x, dtype=float)
    uy = np.asarray(u_y, dtype=float)
    uz = np.asarray(u_z, dtype=float)
    th = np.asarray(theta, dtype=float)
    st, ct = np.sin(th), np.cos(th)
    u_a = ux
    u_r = uy * st + uz * ct
    # Unit vector of +theta (clockwise looking forward, theta from +z toward +y): e_theta = (0, cos(th), -sin(th))
    u_theta_cw = uy * ct - uz * st
    u_t = eps * u_theta_cw
    return u_a, u_r, u_t


def velocity_propeller_to_cfd(
    u_a: np.ndarray,
    u_r: np.ndarray,
    u_t: np.ndarray,
    theta: np.ndarray,
    hand: str = "right",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of :func:`velocity_cfd_to_propeller`: returns Cartesian (u_x, u_y, u_z)."""
    eps = hand_sign(hand)
    ua = np.asarray(u_a, dtype=float)
    ur = np.asarray(u_r, dtype=float)
    ut = np.asarray(u_t, dtype=float)
    th = np.asarray(theta, dtype=float)
    st, ct = np.sin(th), np.cos(th)
    u_theta_cw = eps * ut
    u_x = ua
    u_y = ur * st + u_theta_cw * ct
    u_z = ur * ct - u_theta_cw * st
    return u_x, u_y, u_z


def resolve_multi_shaft_positions_cfd(
    primary_cfd: np.ndarray,
    d_view_m: float,
    n_propellers: int = 1,
    *,
    explicit_positions_cfd: Optional[List[Any]] = None,
    demihull_y_cfd: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Resolve 1..4 propeller shaft centers in CFD coordinates ``(x, y, z)`` and chirality flags."""
    c0 = np.asarray(primary_cfd, dtype=float).reshape(3)
    n_p = max(1, min(int(n_propellers or 1), 4))
    d_v = max(float(d_view_m), 1e-4)
    if explicit_positions_cfd and len(explicit_positions_cfd) == n_p:
        out_exp: List[Dict[str, Any]] = []
        for idx, pos in enumerate(explicit_positions_cfd):
            pv_arr = np.asarray(pos, dtype=float).reshape(3)
            out_exp.append({
                "index": idx,
                "suffix": "" if idx == 0 else f"_shaft{idx + 1}",
                "cfd": pv_arr,
                "mirror_chirality": bool(pv_arr[1] < -1e-5),
            })
        return out_exp

    x0, y0, z0 = float(c0[0]), abs(float(c0[1])), float(c0[2])
    if n_p == 1:
        y_single = float(demihull_y_cfd) if (demihull_y_cfd is not None and abs(float(demihull_y_cfd)) > 1e-5) else 0.0
        return [{"index": 0, "suffix": "", "cfd": np.array([x0, y_single, z0], dtype=float), "mirror_chirality": False}]
    y_wing = float(abs(demihull_y_cfd)) if (demihull_y_cfd is not None and abs(float(demihull_y_cfd)) > 1e-5) else max(y0, 0.72 * d_v)
    if n_p == 2:
        return [
            {"index": 0, "suffix": "", "cfd": np.array([x0, +y_wing, z0], dtype=float), "mirror_chirality": False},
            {"index": 1, "suffix": "_port", "cfd": np.array([x0, -y_wing, z0], dtype=float), "mirror_chirality": True},
        ]
    if n_p == 3:
        y_tri = max(y_wing, 1.15 * d_v)
        return [
            {"index": 0, "suffix": "", "cfd": np.array([x0 - 0.12 * d_v, +y_tri, z0 + 0.04 * d_v], dtype=float), "mirror_chirality": False},
            {"index": 1, "suffix": "_port", "cfd": np.array([x0 - 0.12 * d_v, -y_tri, z0 + 0.04 * d_v], dtype=float), "mirror_chirality": True},
            {"index": 2, "suffix": "_center", "cfd": np.array([x0 + 0.18 * d_v, 0.0, z0 - 0.04 * d_v], dtype=float), "mirror_chirality": False},
        ]
    # n_p == 4 (quadruple-screw inner + outer wing shafts)
    y_in = max(0.70 * d_v, 0.58 * y_wing) if y_wing > 1.8 * d_v else max(0.68 * d_v, 0.72 * y_wing)
    y_out = max(y_in + 1.18 * d_v, y_wing)
    return [
        {"index": 0, "suffix": "", "cfd": np.array([x0, +y_in, z0], dtype=float), "mirror_chirality": False},
        {"index": 1, "suffix": "_port", "cfd": np.array([x0, -y_in, z0], dtype=float), "mirror_chirality": True},
        {"index": 2, "suffix": "_outer_stbd", "cfd": np.array([x0 - 0.22 * d_v, +y_out, z0 + 0.08 * d_v], dtype=float), "mirror_chirality": False},
        {"index": 3, "suffix": "_outer_port", "cfd": np.array([x0 - 0.22 * d_v, -y_out, z0 + 0.08 * d_v], dtype=float), "mirror_chirality": True},
    ]
