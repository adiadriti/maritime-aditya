"""
bem3d.py — 3D Morino Perturbation-Potential Surface-Panel Boundary-Element Solver (Steady, Open-Water & Unsteady Wake).

Formulation from first principles (Morino 1974; Kerwin, Kinnas, Lee & Shih 1987 SNAME Trans.; Hufford, Drela & Kerwin 1994;
Newman 1986; Van Oosterom & Strackee 1983; Polhamus 1966 / Greeley & Kerwin 1982):
1. **Watertight Closed 3D Surface Mesh** (``build_bem_mesh``):
   Wraps ``2 * n_chord_half`` quadrilateral panels around each radial strip (TE lower -> cosine-clustered LE -> TE upper)
   across ``n_rad`` strips on the key blade, closed by watertight root/tip end-caps (solid-angle sum = -4*pi to machine
   precision even on skewed/twisted warped panels!), applying ``spindle.rotate_points_spindle`` when
   ``pitch_offset_deg != 0``, plus a strictly disjoint closed ``1/Z`` axisymmetric hub sector from ``HubProfile``,
   plus a fine-TE transition + ultimate helical wake sheet.
2. **Internal-Dirichlet Morino Green's Identity + Fast Analytical/Multipole Integrals**:
   Enforces ``Phi_internal(x_in) = 0`` at interior collocation points inside the closed blade and hub polyhedra using
   exact Van Oosterom & Strackee (1983) 2-triangle solid-angle doublet integrals and Newman (1986) source integrals
   in the near field (``dist <= 3.0 * diag``) paired with vectorized centroid monopole/dipole acceleration in the far field.
3. **Steady Solver** (``solve_steady_bem3d``):
   Solves with Rankine-Froude self-consistent wake pitch, Morino Kutta + iterative **Nonlinear Pressure Kutta Condition**
   (``Cp_upper_TE - Cp_lower_TE = 0``) with second-order non-uniform Lagrange surface differentiation,
   unfolded leading-edge stencils, Polhamus/Carlson-Mack attainable leading-edge vortex-lift suction
   physics, local boundary-layer skin-friction shear ``tau_w``, and ``Q_spindle_hydro_Nm``.
4. **Disk Self-Induction & Open-Water Curves** (``bem_self_induced_on_disk``, ``open_water_curve_bem3d``).
5. **Unsteady Circumferential Wake Solver** (``solve_unsteady_bem3d``):
   Uses exact block-circulant Fourier diagonalization across all ``Z`` blades (pre-factored ONCE) and convects shed
   wake dipole strengths downstream over 2 full revolutions in a 3-component ``WakeField3D``, computing 6-DOF shaft
   forces/moments & BPF harmonics, unsteady ``Cp``, sheet cavity thickness/volume ``V_cavity_m3(theta)``, and
   unsteady spindle torque ``Q_spindle_hydro_Nm(theta)``.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False
    prange = range

    def njit(*args: Any, **kwargs: Any) -> Any:
        def _dec(fn: Any) -> Any:
            return fn
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return _dec

_INV_4PI: float = 1.0 / (4.0 * math.pi)
_PRESSURE_KUTTA_TOL = 1.5e-3
_BEM_JIT_WARMED: bool = False

from .frames import (
    blade_angles,
    cfd_to_cylindrical,
    cylindrical_to_cfd,
    hand_sign,
    section_to_3d_cylindrical,
    velocity_cfd_to_propeller,
    velocity_propeller_to_cfd,
)
from .hub import HubProfile
from .spec import BladeGeometry, OperatingCondition, RadialStation
from .spindle import rotate_points_spindle, spindle_torque_from_surface_loads
from .wake_scaling import WakeField3D


@dataclass
class BEMMesh3D:
    """Watertight 3D surface-panel mesh for one key blade + closed 1/Z hub sector + helical trailing wake."""

    Z: int
    hand: str
    D_m: float
    R_m: float
    hub_ratio: float
    disk_center_cfd_m: np.ndarray
    n_rad: int
    n_chord_half: int
    n_blade_panels: int             # active wetted upper+lower blade panels = n_rad * (2 * n_chord_half)
    n_cap_panels: int               # watertight root + tip closure panels = 2 * n_chord_half
    n_hub_panels: int               # closed 1/Z axisymmetric hub panels

    n_wake_stream: int

    # All body panels: [blade_wetted (n_blade_panels), caps (n_cap_panels), hub (n_hub_panels)]
    quads: np.ndarray               # (N_total, 4, 3) CCW from fluid side -> outward normal into fluid
    centers: np.ndarray             # (N_total, 3) surface centroids
    interior_pts: np.ndarray        # (N_total, 3) Internal-Dirichlet collocation points strictly inside solid body
    normals: np.ndarray             # (N_total, 3) unit outward into fluid
    areas: np.ndarray               # (N_total,)
    diags: np.ndarray               # (N_total,)

    # Blade structured surface grid (n_rad, 2 * n_chord_half)
    blade_grid_nodes: np.ndarray    # (n_rad + 1, 2 * n_chord_half + 1, 3)
    r_strips_m: np.ndarray          # (n_rad,)
    r_edges_m: np.ndarray           # (n_rad + 1,)
    chord_strips_m: np.ndarray      # (n_rad,)
    t_over_c_strips: np.ndarray     # (n_rad,)
    xi_wrap_centers: np.ndarray     # (2 * n_chord_half,) chord fraction xi in [0, 1]

    # Helical wake panels for key blade (n_rad, n_wake_stream, 4, 3), normal pointing toward upper/suction side
    wake_quads: np.ndarray          # (n_rad, n_wake_stream, 4, 3)
    wake_centers: np.ndarray        # (n_rad, n_wake_stream, 3)
    wake_normals: np.ndarray        # (n_rad, n_wake_stream, 3)
    wake_areas: np.ndarray          # (n_rad, n_wake_stream)
    wake_diags: np.ndarray          # (n_rad, n_wake_stream)
    wake_dtheta_rad: np.ndarray     # (n_wake_stream,) azimuthal step width of each wake column


@dataclass
class SteadyBEMSolution:
    """Complete steady 3D Morino BEM solution."""

    mesh: BEMMesh3D
    geom: BladeGeometry
    cond: OperatingCondition
    J: float
    n_rps: float
    omega_rad_s: float
    T_N: float
    Q_Nm: float
    KT: float
    KQ: float
    KQ10: float
    eta_0: float
    KT_pressure: float
    KT_viscous: float
    KQ_pressure: float
    KQ_viscous: float
    Q_spindle_hydro_Nm: float
    phi_body: np.ndarray                    # (N_total,) surface perturbation potential [m^2/s]
    sigma_body: np.ndarray                  # (N_total,) source strength dphi/dn = -V_in . n [m/s]
    gamma_wake_m2s: np.ndarray              # (n_rad,) shed circulation Delta_phi_TE(r) [m^2/s]
    cp_blade: np.ndarray                    # (n_rad, 2 * n_chord_half) pressure coefficient
    v_tan_blade: np.ndarray                 # (n_rad, 2 * n_chord_half, 3) total relative tangential velocity [m/s]
    panel_forces_blade_cfd: np.ndarray      # (n_blade_panels, 3) force on key blade [N]
    r_over_R: np.ndarray                    # (n_rad,)
    dT_dr_Nm: np.ndarray                    # (n_rad,) total Z-blade thrust loading dT/dr [N/m]
    dQ_dr_N: np.ndarray                     # (n_rad,) total Z-blade torque loading dQ/dr [N]
    cl_radial: np.ndarray                   # (n_rad,) effective 3D lift coefficient from Gamma
    kutta_residual_cp: np.ndarray           # (n_rad,) signed upper - lower TE Cp of returned loads
    kutta_iterations: int = 0
    T_duct_N: float = 0.0
    KT_duct: float = 0.0
    KT_total: float = 0.0
    slipstream_contraction_ratio: float = 0.948
    wake_rollup_iterations: int = 0
    eta_d_bollard: float = 0.0
    wake_alignment_model: str = "prescribed_helical"
    inviscid_kutta_residual_cp: Optional[np.ndarray] = None

    def as_summary_dict(self) -> Dict[str, Any]:
        kt_tot = self.KT_total if (self.KT_total != 0.0 or self.KT_duct != 0.0) else self.KT
        eta_bp = (
            self.eta_d_bollard
            if self.eta_d_bollard > 0.0
            else (float(((max(kt_tot, 0.0) / math.pi) ** 1.5) / (2.0 * self.KQ)) if self.KQ > 0.0 else 0.0)
        )
        return {
            "J": self.J,
            "n_rps": self.n_rps,
            "T_N": self.T_N,
            "T_duct_N": self.T_duct_N,
            "Q_Nm": self.Q_Nm,
            "KT": self.KT,
            "KT_rotor": self.KT,
            "KT_duct": self.KT_duct,
            "KT_nozzle": self.KT_duct,
            "KT_total": kt_tot,
            "KQ": self.KQ,
            "10KQ": self.KQ10,
            "eta_0": self.eta_0,
            "eta_d_bollard": eta_bp,
            "KT_pressure": self.KT_pressure,
            "KT_viscous": self.KT_viscous,
            "KQ_pressure": self.KQ_pressure,
            "KQ_viscous": self.KQ_viscous,
            "Q_spindle_hydro_Nm": self.Q_spindle_hydro_Nm,
            "r_over_R": self.r_over_R,
            "gamma_wake_m2s": self.gamma_wake_m2s,
            "dT_dr_Nm": self.dT_dr_Nm,
            "dQ_dr_N": self.dQ_dr_N,
            "cl_radial": self.cl_radial,
            "cp_min": float(np.min(self.cp_blade)),
            "max_kutta_cp_mismatch": float(np.max(np.abs(self.kutta_residual_cp))),
            "pressure_kutta_within_tolerance": bool(np.max(np.abs(self.kutta_residual_cp)) <= _PRESSURE_KUTTA_TOL),
            "pressure_kutta_tolerance": _PRESSURE_KUTTA_TOL,
            "max_inviscid_kutta_cp_mismatch": (
                float(np.max(np.abs(self.inviscid_kutta_residual_cp)))
                if self.inviscid_kutta_residual_cp is not None else None
            ),
            "section_offsets": self.geom.metadata.get("section_offsets", "camber_normal"),
            "leading_edge_gradient": "adaptive unfolded surface",
            "circulation_model": "pressure Kutta with separate skin-friction forces",
            "trailing_edge_model": (
                "finite edge tapered to sharp over final 22% chord for Kutta condition"
                if any(s.y_thick[-1] > 1e-7 * s.chord_m for s in self.geom.stations)
                else "sharp"
            ),
            "kutta_iterations": self.kutta_iterations,
            "slipstream_contraction_ratio": self.slipstream_contraction_ratio,
            "wake_rollup_iterations": self.wake_rollup_iterations,
            "wake_alignment_model": self.wake_alignment_model,
        }


def panel_sensitivity(coarse: SteadyBEMSolution, fine: SteadyBEMSolution, *,
                      relative_limit: float = 0.05, kutta_limit: float = _PRESSURE_KUTTA_TOL) -> Dict[str, Any]:
    """Two-grid load sensitivity at fixed J and RPM, not a grid-convergence proof.

    The limits are screening settings. Peak suction is reported separately as
    pressure extrema can move substantially even when integrated loads agree.
    """
    if not math.isclose(coarse.J, fine.J, abs_tol=1e-12) or not math.isclose(coarse.n_rps, fine.n_rps):
        raise ValueError("panel sensitivity requires the same J and shaft speed")
    if (coarse.mesh.n_rad > fine.mesh.n_rad or coarse.mesh.n_chord_half > fine.mesh.n_chord_half
            or coarse.mesh.n_blade_panels >= fine.mesh.n_blade_panels
            or bool(coarse.mesh.n_hub_panels) != bool(fine.mesh.n_hub_panels)):
        raise ValueError("panel sensitivity requires a refined mesh with the same hub setting")
    def detail(sol: SteadyBEMSolution) -> Dict[str, Any]:
        return {"n_rad": sol.mesh.n_rad, "n_chord_half": sol.mesh.n_chord_half,
                "KT": float(sol.KT), "KQ": float(sol.KQ), "cp_min": float(np.min(sol.cp_blade)),
                "max_kutta_cp_mismatch": float(np.max(np.abs(sol.kutta_residual_cp)))}

    c, f = detail(coarse), detail(fine)
    dkt = abs(fine.KT - coarse.KT) / max(abs(fine.KT), 1e-12)
    dkq = abs(fine.KQ - coarse.KQ) / max(abs(fine.KQ), 1e-12)
    finite = all(math.isfinite(x) for mesh in (c, f) for x in mesh.values())
    return {
        "coarse": c, "fine": f, "relative_change_KT": float(dkt), "relative_change_KQ": float(dkq),
        "relative_limit": relative_limit, "kutta_limit": kutta_limit,
        "within_limits": bool(finite and max(dkt, dkq) <= relative_limit
                              and max(c["max_kutta_cp_mismatch"], f["max_kutta_cp_mismatch"]) <= kutta_limit),
    }


def _quad_geometry(quads: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 2-triangle area-weighted centroids, unit normals, areas, and diagonals of quads ``(..., 4, 3)``."""
    p0 = quads[..., 0, :]
    p1 = quads[..., 1, :]
    p2 = quads[..., 2, :]
    p3 = quads[..., 3, :]

    n1 = np.cross(p1 - p0, p2 - p0)
    n2 = np.cross(p2 - p0, p3 - p0)
    a1 = 0.5 * np.linalg.norm(n1, axis=-1)
    a2 = 0.5 * np.linalg.norm(n2, axis=-1)
    area = a1 + a2
    c1 = (p0 + p1 + p2) / 3.0
    c2 = (p0 + p2 + p3) / 3.0
    w1 = a1 / np.maximum(area, 1e-18)
    w2 = a2 / np.maximum(area, 1e-18)
    centers = w1[..., None] * c1 + w2[..., None] * c2

    n_sum = n1 + n2
    n_norm = np.maximum(np.linalg.norm(n_sum, axis=-1), 1e-18)
    normals = n_sum / n_norm[..., None]
    d1 = np.linalg.norm(p2 - p0, axis=-1)
    d2 = np.linalg.norm(p3 - p1, axis=-1)
    diags = np.maximum(d1, d2)
    return centers, normals, area, diags


def _interp_station_to_radius(
    stations: Sequence[RadialStation], r_target: float, D_m: float, xi_up: np.ndarray, *, chord_normal: bool = False,
) -> Dict[str, Any]:
    """Interpolate blade foil coordinates smoothly onto ``r_target`` and monotone cosine grid ``xi_up (0 -> 1)``."""
    rs = np.array([s.r_m for s in stations], dtype=float)
    r_clamped = float(np.clip(r_target, rs[0], rs[-1]))
    idx_hi = int(np.clip(np.searchsorted(rs, r_clamped), 1, len(rs) - 1))
    idx_lo = idx_hi - 1
    s0, s1 = stations[idx_lo], stations[idx_hi]
    w = float(np.clip((r_clamped - s0.r_m) / max(s1.r_m - s0.r_m, 1e-12), 0.0, 1.0))

    tip_scale = 1.0
    if r_target > rs[-1]:
        R = 0.5 * D_m
        rem = max((R - r_target) / max(R - rs[-1], 1e-6), 0.08)
        tip_scale = math.sqrt(rem)

    chord = ((1.0 - w) * s0.chord_m + w * s1.chord_m) * tip_scale
    # A constant pitch has a nonlinear angle variation with r. Interpolate
    # the dimensional advance per revolution before resolving the angle.
    pitch = (1.0 - w) * s0.pitch_m + w * s1.pitch_m
    phi = math.atan2(pitch, 2.0 * math.pi * r_target)
    skew = (1.0 - w) * s0.skew_rad + w * s1.skew_rad
    rake = (1.0 - w) * s0.rake_gen_m + w * s1.rake_gen_m
    toc = (1.0 - w) * s0.t_over_c + w * s1.t_over_c

    uq = np.sqrt(np.clip(xi_up, 0.0, 1.0))

    def _eval_st(st: RadialStation) -> Tuple[np.ndarray, np.ndarray]:
        us = np.sqrt(np.clip(st.xi, 0.0, 1.0))
        yc = np.interp(uq, us, st.y_camber / max(st.chord_m, 1e-9))
        yt = np.interp(uq, us, st.y_thick / max(st.chord_m, 1e-9))
        # Smoothly close any finite TE thickness over xi in [0.78, 1.0] for clean Kutta trailing edge
        if yt[-1] > 1e-7:
            ramp = np.clip((xi_up - 0.78) / 0.22, 0.0, 1.0)
            yt = np.maximum(yt - yt[-1] * (ramp ** 1.4), 0.0)
        yt = np.where((xi_up <= 1e-14) | (xi_up >= 1.0 - 1e-14), 0.0, yt)
        yc = np.where((xi_up <= 1e-14) | (xi_up >= 1.0 - 1e-14), 0.0, yc)
        return yc, yt

    yc0, yt0 = _eval_st(s0)
    yc1, yt1 = _eval_st(s1)
    yc_m = ((1.0 - w) * yc0 + w * yc1) * chord
    yt_m = np.maximum(((1.0 - w) * yt0 + w * yt1) * chord, 0.0)
    # Guarantee minimum finite interior thickness (~0.24% chord) away from LE/TE so Internal Dirichlet stays well-conditioned
    min_yt = 0.0012 * chord * np.sin(math.pi * xi_up)
    yt_m = np.maximum(yt_m, min_yt)

    # Some published offsets are measured perpendicular to the chord, at
    # the same x/c on both sides. Rotating those around the camber line
    # again displaces the leading edge and changes the entry angle.
    dyc_ds = np.zeros_like(xi_up)
    if not chord_normal and len(xi_up) >= 3:
        dyc_ds[1:-1] = (yc_m[2:] - yc_m[:-2]) / np.maximum((xi_up[2:] - xi_up[:-2]) * chord, 1e-12)
        dyc_ds[0] = dyc_ds[1]
        dyc_ds[-1] = dyc_ds[-2]
    sin_th = np.clip(dyc_ds / np.sqrt(1.0 + dyc_ds ** 2), -0.45, 0.45)
    cos_th = np.sqrt(1.0 - sin_th ** 2)

    s_mid = (xi_up - 0.5) * chord
    s_up = s_mid - yt_m * sin_th
    y_up = yc_m + yt_m * cos_th
    s_lo = s_mid + yt_m * sin_th
    y_lo = yc_m - yt_m * cos_th

    # Wrap from TE lower (index 0) -> LE nose (index nch) -> TE upper (index 2*nch)
    s_wrap = np.concatenate([s_lo[::-1][:-1], s_up])
    y_wrap = np.concatenate([y_lo[::-1][:-1], y_up])
    s_wrap[0] = s_wrap[-1] = +0.5 * chord
    y_wrap[0] = y_wrap[-1] = 0.0
    s_wrap[len(xi_up) - 1] = -0.5 * chord

    return {
        "r_m": max(r_target, 1e-6),
        "chord_m": chord,
        "phi_rad": phi,
        "skew_rad": skew,
        "rake_gen_m": rake,
        "t_over_c": toc,
        "s_wrap": s_wrap,
        "y_wrap": y_wrap,
    }


def _blade_radii(geom: BladeGeometry, n_rad: int) -> tuple[np.ndarray, np.ndarray]:
    """Panel boundaries and strip centers shared by the body and wake."""
    # Keep blade and recessed-hub polyhedra disjoint.
    lo = float(geom.hub_ratio) + 0.008
    u = np.linspace(0.0, math.pi, int(n_rad) + 1)
    edges = geom.R_m * (lo + 0.5 * (0.994 - lo) * (1.0 - np.cos(u)))
    return edges, 0.5 * (edges[:-1] + edges[1:])


def build_bem_mesh(
    geom: BladeGeometry,
    n_rad: int = 12,
    n_chord_half: int = 16,
    include_hub: bool = True,
    wake_pitch_tan_ult: Optional[np.ndarray] = None,
    n_wake_turns: float = 2.0,
    wake_dtheta_deg: Optional[float] = None,
    slipstream_contraction_ult: Optional[np.ndarray] = None,
) -> BEMMesh3D:
    """Build watertight 3D surface-panel mesh on key blade + closed 1/Z hub sector + helical wake sheet."""
    R = geom.R_m
    D = geom.D_m
    eps = hand_sign(geom.hand)
    dc = np.asarray(geom.disk_center_cfd_m, dtype=float)
    nr = int(n_rad)
    nch = int(n_chord_half)
    nw = 2 * nch

    r_edges, r_strips = _blade_radii(geom, nr)

    beta_half = np.linspace(0.0, math.pi, nch + 1)
    xi_up = 0.5 * (1.0 - np.cos(beta_half))         # 0 -> 1
    wrap_xi = np.concatenate([xi_up[::-1][:-1], xi_up])
    xi_wrap_centers = 0.5 * (wrap_xi[:-1] + wrap_xi[1:])

    blade_nodes = np.zeros((nr + 1, nw + 1, 3), dtype=float)
    edge_meta: List[Dict[str, Any]] = []
    for ir in range(nr + 1):
        st_i = _interp_station_to_radius(
            geom.stations, float(r_edges[ir]), D, xi_up,
            chord_normal=geom.metadata.get("section_offsets") == "chord_normal",
        )
        pts = section_to_3d_cylindrical(
            st_i["s_wrap"], st_i["y_wrap"],
            r=st_i["r_m"], phi_rad=st_i["phi_rad"], skew_rad=st_i["skew_rad"],
            rake_gen_m=st_i["rake_gen_m"], hand=geom.hand, theta_blade_rad=0.0, disk_center=dc,
        )
        if abs(float(geom.spindle.pitch_offset_deg)) > 1e-12:
            pts = rotate_points_spindle(
                pts, geom.spindle.pitch_offset_deg, geom.spindle,
                hand=geom.hand, disk_center=dc, blade_theta_rad=0.0,
            )
        blade_nodes[ir] = pts
        edge_meta.append(st_i)

    # Active blade wetted quads (nr, 2*nch, 4, 3) with outward-into-fluid CCW vertex orientation
    p00 = blade_nodes[:-1, :-1]
    p01 = blade_nodes[:-1, 1:]
    p11 = blade_nodes[1:, 1:]
    p10 = blade_nodes[1:, :-1]
    if eps > 0:
        blade_quads_grid = np.stack([p00, p01, p11, p10], axis=-2)
        root_cap = np.stack(
            [blade_nodes[0, 1 : nch + 1], blade_nodes[0, 0:nch], blade_nodes[0, nw:nch:-1], blade_nodes[0, nw - 1 : nch - 1 : -1]],
            axis=-2,
        )
        tip_cap = np.stack(
            [blade_nodes[nr, 0:nch], blade_nodes[nr, 1 : nch + 1], blade_nodes[nr, nw - 1 : nch - 1 : -1], blade_nodes[nr, nw:nch:-1]],
            axis=-2,
        )
    else:
        blade_quads_grid = np.stack([p00, p10, p11, p01], axis=-2)
        root_cap = np.stack(
            [blade_nodes[0, 0:nch], blade_nodes[0, 1 : nch + 1], blade_nodes[0, nw - 1 : nch - 1 : -1], blade_nodes[0, nw:nch:-1]],
            axis=-2,
        )
        tip_cap = np.stack(
            [blade_nodes[nr, 1 : nch + 1], blade_nodes[nr, 0:nch], blade_nodes[nr, nw:nch:-1], blade_nodes[nr, nw - 1 : nch - 1 : -1]],
            axis=-2,
        )

    blade_quads = blade_quads_grid.reshape(-1, 4, 3)
    cap_quads = np.vstack([root_cap, tip_cap])
    n_blade_panels = len(blade_quads)
    n_cap_panels = len(cap_quads)

    chord_strips = np.array([0.5 * (edge_meta[i]["chord_m"] + edge_meta[i + 1]["chord_m"]) for i in range(nr)], dtype=float)
    toc_strips = np.array([0.5 * (edge_meta[i]["t_over_c"] + edge_meta[i + 1]["t_over_c"]) for i in range(nr)], dtype=float)

    # Strictly disjoint closed 1/Z axisymmetric hub sector (recessed inside 0.93 * r_hub so zero blade-root intersection)
    hub_quads = np.zeros((0, 4, 3), dtype=float)
    if include_hub and len(geom.hub_x_m) >= 2:
        hp = HubProfile(x_m=geom.hub_x_m, r_m=geom.hub_r_m, kind=geom.kind)
        xh = np.linspace(-0.28 * D, 0.28 * D, 7)
        rh_v = np.minimum(np.maximum(hp.r_at(xh), 0.20 * geom.r_hub_m), geom.r_hub_m) * 0.93
        th_h = np.linspace(0.0, 2.0 * math.pi / float(geom.Z), 5)
        XH, THH = np.meshgrid(xh, th_h, indexing="ij")
        RH = np.repeat(rh_v[:, None], len(th_h), axis=1)
        hnodes = cylindrical_to_cfd(XH, RH, THH, disk_center=dc)
        hq_bar = np.stack([hnodes[:-1, :-1], hnodes[1:, :-1], hnodes[1:, 1:], hnodes[:-1, 1:]], axis=-2).reshape(-1, 4, 3)
        hnodes_f0 = cylindrical_to_cfd(np.full(len(th_h), xh[0]), np.full(len(th_h), 0.02 * rh_v[0]), th_h, disk_center=dc)
        hnodes_a0 = cylindrical_to_cfd(np.full(len(th_h), xh[-1]), np.full(len(th_h), 0.02 * rh_v[-1]), th_h, disk_center=dc)
        hq_f = np.stack([hnodes[0, 1:], hnodes[0, :-1], hnodes_f0[:-1], hnodes_f0[1:]], axis=-2)
        hq_a = np.stack([hnodes[-1, :-1], hnodes[-1, 1:], hnodes_a0[1:], hnodes_a0[:-1]], axis=-2)
        hub_quads = np.vstack([hq_bar, hq_f, hq_a])

    all_quads = np.vstack([blade_quads, cap_quads, hub_quads])
    centers, normals, areas, diags = _quad_geometry(all_quads)

    # Internal-Dirichlet collocation points strictly inside the closed blade and closed hub polyhedra
    cb = centers[:n_blade_panels].reshape(nr, nw, 3)
    # The two sides bound the local thickness, but that thickness does not
    # decrease as the mesh is refined. At a thick root, sampling a quarter
    # thickness inboard can put a collocation point several radial panels
    # away from its own face. The resulting nearly dependent influence rows
    # amplify small hub perturbations into oscillatory surface velocities.
    # Keep the interior direction and bound the displacement by a fraction
    # of the local panel width (area / longer diagonal). This scales with
    # refinement in either direction and still respects thin tip sections.
    inward = (cb[:, ::-1, :] - cb).reshape(-1, 3)
    thickness = np.linalg.norm(inward, axis=1)
    width = areas[:n_blade_panels] / np.maximum(diags[:n_blade_panels], 1e-18)
    fraction = np.minimum(0.25, 0.4 * width / np.maximum(thickness, 1e-18))
    x_in_blade = centers[:n_blade_panels] + fraction[:, None] * inward
    n_bc = n_blade_panels + n_cap_panels
    x_in_caps = centers[n_blade_panels:n_bc] - 0.15 * diags[n_blade_panels:n_bc, None] * normals[n_blade_panels:n_bc]
    if len(hub_quads) > 0:
        x_in_hub = centers[n_bc:] - 0.25 * diags[n_bc:, None] * normals[n_bc:]
        interior_pts = np.vstack([x_in_blade, x_in_caps, x_in_hub])
    else:
        interior_pts = np.vstack([x_in_blade, x_in_caps])

    # Helical trailing vortex/dipole wake sheet shed from blade TE line blade_nodes[:, -1, :]
    te_nodes = blade_nodes[:, -1, :]
    x_te, r_te, th_te = cfd_to_cylindrical(te_nodes, disk_center=dc)
    phi_edges = np.array([m["phi_rad"] for m in edge_meta], dtype=float)
    if abs(float(geom.spindle.pitch_offset_deg)) > 1e-12:
        phi_edges = np.clip(phi_edges + math.radians(float(geom.spindle.pitch_offset_deg)), math.radians(-35.0), math.radians(82.0))

    if wake_pitch_tan_ult is not None:
        tan_ult = np.asarray(wake_pitch_tan_ult, dtype=float)
        tan_ult_edges = np.interp(r_edges, r_strips, tan_ult) if len(tan_ult) == nr else tan_ult
    else:
        tan_ult_edges = np.tan(phi_edges) * 0.88

    if wake_dtheta_deg is not None:
        dth_step = math.radians(float(wake_dtheta_deg))
        n_w_steps = max(int(round(2.0 * math.pi * float(n_wake_turns) / dth_step)), 18)
        th_w_nodes = np.arange(n_w_steps + 1, dtype=float) * dth_step
    else:
        # Fine initial wake strip (~0.35 deg) matching cosine TE panel width for clean Kutta velocity continuity!
        th_w_nodes = np.radians(
            np.r_[0.0, 0.35, 1.0, 2.5, np.linspace(5.0, 90.0, 15), np.linspace(108.0, 360.0 * float(n_wake_turns), 20)]
        )

    n_ws = len(th_w_nodes) - 1
    dth_w = np.diff(th_w_nodes)
    blend = 1.0 - np.exp(-th_w_nodes / (0.078 * math.pi))
    tan_w = (1.0 - blend[None, :]) * np.tan(phi_edges)[:, None] + blend[None, :] * tan_ult_edges[:, None]

    xr_span = np.clip((r_edges / R - geom.hub_ratio) / max(1.0 - geom.hub_ratio, 1e-6), 0.0, 1.0)
    if slipstream_contraction_ult is not None:
        c_arr = np.asarray(slipstream_contraction_ult, dtype=float)
        c_edges = np.interp(r_edges, r_strips, c_arr) if len(c_arr) == nr else c_arr
        c_edges = np.clip(c_edges, 0.78, 1.02)
        r_w = r_te[:, None] * ((1.0 - blend[None, :]) + blend[None, :] * c_edges[:, None])
    else:
        r_w = r_te[:, None] * (1.0 - 0.052 * (xr_span[:, None] ** 2) * blend[None, :])
    # Guarantee helical wake sheet never contracts inside the 0.93 * r_hub Internal-Dirichlet hub sector
    r_w = np.maximum(r_w, 0.965 * float(geom.r_hub_m))
    dx_w = r_w * tan_w * np.diff(th_w_nodes, prepend=0.0)[None, :]
    x_w = x_te[:, None] + np.cumsum(dx_w, axis=1)
    th_w_abs = th_te[:, None] - eps * th_w_nodes[None, :]
    wake_nodes = cylindrical_to_cfd(x_w, r_w, th_w_abs, disk_center=dc)

    wp00 = wake_nodes[:-1, :-1]
    wp01 = wake_nodes[:-1, 1:]
    wp11 = wake_nodes[1:, 1:]
    wp10 = wake_nodes[1:, :-1]
    if eps > 0:
        wake_quads = np.stack([wp00, wp01, wp11, wp10], axis=-2)
    else:
        wake_quads = np.stack([wp00, wp10, wp11, wp01], axis=-2)
    w_centers, w_normals, w_areas, w_diags = _quad_geometry(wake_quads)

    return BEMMesh3D(
        Z=int(geom.Z),
        hand=geom.hand,
        D_m=D,
        R_m=R,
        hub_ratio=float(geom.hub_ratio),
        disk_center_cfd_m=dc,
        n_rad=nr,
        n_chord_half=nch,
        n_blade_panels=n_blade_panels,
        n_cap_panels=n_cap_panels,
        n_hub_panels=len(hub_quads),
        n_wake_stream=n_ws,
        quads=all_quads,
        centers=centers,
        interior_pts=interior_pts,
        normals=normals,
        areas=areas,
        diags=diags,
        blade_grid_nodes=blade_nodes,
        r_strips_m=r_strips,
        r_edges_m=r_edges,
        chord_strips_m=chord_strips,
        t_over_c_strips=toc_strips,
        xi_wrap_centers=xi_wrap_centers,
        wake_quads=wake_quads,
        wake_centers=w_centers,
        wake_normals=w_normals,
        wake_areas=w_areas,
        wake_diags=w_diags,
        wake_dtheta_rad=dth_w,
    )


def _triangle_doublet_and_source(
    x_pts: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    pc: np.ndarray,
    compute_source: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Exact analytical Van Oosterom-Strackee (1983) solid-angle doublet ``Omega/(4*pi)`` and Newman (1986) source
    integral ``iint 1/(4*pi*r) dS`` for paired arrays ``x_pts (K, 3)`` and CCW triangles ``(pa, pb, pc) (K, 3)``."""
    Ra = pa - x_pts
    Rb = pb - x_pts
    Rc = pc - x_pts
    ra = np.maximum(np.linalg.norm(Ra, axis=-1), 1e-15)
    rb = np.maximum(np.linalg.norm(Rb, axis=-1), 1e-15)
    rc = np.maximum(np.linalg.norm(Rc, axis=-1), 1e-15)

    cross_bc = np.cross(Rb, Rc)
    num = -np.einsum("kd,kd->k", Ra, cross_bc)
    den = (
        ra * rb * rc
        + np.einsum("kd,kd->k", Ra, Rb) * rc
        + np.einsum("kd,kd->k", Rb, Rc) * ra
        + np.einsum("kd,kd->k", Rc, Ra) * rb
    )
    omega = 2.0 * np.arctan2(num, den)
    doublet = omega / (4.0 * math.pi)

    if not compute_source:
        return doublet, None

    e1 = pb - pa
    e2 = pc - pa
    nt_raw = np.cross(e1, e2)
    nt_len = np.linalg.norm(nt_raw, axis=-1)
    valid = nt_len > 1e-16
    nt = nt_raw / np.maximum(nt_len[:, None], 1e-18)
    z = -np.einsum("kd,kd->k", Ra, nt)

    src_edge_sum = np.zeros(len(x_pts), dtype=float)
    verts = (pa, pb, pc)
    dists = (ra, rb, rc)
    for m in range(3):
        v1 = verts[m]
        v2 = verts[(m + 1) % 3]
        r1 = dists[m]
        r2 = dists[(m + 1) % 3]
        ed = v2 - v1
        de = np.maximum(np.linalg.norm(ed, axis=-1), 1e-15)
        te = ed / de[:, None]
        nu_in = np.cross(nt, te)
        ae = -np.einsum("kd,kd->k", v1 - x_pts, nu_in)
        s_plus = r1 + r2 + de
        s_minus = np.maximum(r1 + r2 - de, 1e-16 * de)
        log_term = np.where(de > 1e-14, np.log(s_plus / s_minus), 0.0)
        src_edge_sum += ae * log_term

    source = np.where(valid, (src_edge_sum - z * omega) / (4.0 * math.pi), 0.0)
    return doublet, np.maximum(source, 0.0)


@njit(nogil=True, cache=True)
def _njit_triangle_doublet_and_source(
    x0: float,
    x1: float,
    x2: float,
    ax: float,
    ay: float,
    az: float,
    bx: float,
    by: float,
    bz: float,
    cx: float,
    cy: float,
    cz: float,
    compute_source: bool,
) -> Tuple[float, float]:
    """Exact scalar Van Oosterom-Strackee solid-angle doublet and Newman 3-edge analytical source integral."""
    rax = ax - x0
    ray = ay - x1
    raz = az - x2
    rbx = bx - x0
    rby = by - x1
    rbz = bz - x2
    rcx = cx - x0
    rcy = cy - x1
    rcz = cz - x2

    ra = math.sqrt(rax * rax + ray * ray + raz * raz)
    if ra < 1.0e-15:
        ra = 1.0e-15
    rb = math.sqrt(rbx * rbx + rby * rby + rbz * rbz)
    if rb < 1.0e-15:
        rb = 1.0e-15
    rc = math.sqrt(rcx * rcx + rcy * rcy + rcz * rcz)
    if rc < 1.0e-15:
        rc = 1.0e-15

    cbx = rby * rcz - rbz * rcy
    cby = rbz * rcx - rbx * rcz
    cbz = rbx * rcy - rby * rcx

    num = -(rax * cbx + ray * cby + raz * cbz)
    den = (
        ra * rb * rc
        + (rax * rbx + ray * rby + raz * rbz) * rc
        + (rbx * rcx + rby * rcy + rbz * rcz) * ra
        + (rcx * rax + rcy * ray + rcz * raz) * rb
    )
    omega = 2.0 * math.atan2(num, den)
    doublet = omega * _INV_4PI
    if not compute_source:
        return doublet, 0.0

    e1x = bx - ax
    e1y = by - ay
    e1z = bz - az
    e2x = cx - ax
    e2y = cy - ay
    e2z = cz - az
    nt_rx = e1y * e2z - e1z * e2y
    nt_ry = e1z * e2x - e1x * e2z
    nt_rz = e1x * e2y - e1y * e2x
    nt_len = math.sqrt(nt_rx * nt_rx + nt_ry * nt_ry + nt_rz * nt_rz)
    if nt_len <= 1.0e-16:
        return doublet, 0.0

    inv_nt = 1.0 / (nt_len if nt_len > 1.0e-18 else 1.0e-18)
    ntx = nt_rx * inv_nt
    nty = nt_ry * inv_nt
    ntz = nt_rz * inv_nt
    z = -(rax * ntx + ray * nty + raz * ntz)

    src_edge_sum = 0.0

    # Edge 0: a -> b
    edx = bx - ax
    edy = by - ay
    edz = bz - az
    de_raw = math.sqrt(edx * edx + edy * edy + edz * edz)
    de = de_raw if de_raw > 1.0e-15 else 1.0e-15
    if de > 1.0e-14:
        inv_de = 1.0 / de
        tex, tey, tez = edx * inv_de, edy * inv_de, edz * inv_de
        nux = nty * tez - ntz * tey
        nuy = ntz * tex - ntx * tez
        nuz = ntx * tey - nty * tex
        ae = -(rax * nux + ray * nuy + raz * nuz)
        s_plus = ra + rb + de
        s_minus = ra + rb - de
        min_sm = 1.0e-16 * de
        if s_minus < min_sm:
            s_minus = min_sm
        src_edge_sum += ae * math.log(s_plus / s_minus)

    # Edge 1: b -> c
    edx = cx - bx
    edy = cy - by
    edz = cz - bz
    de_raw = math.sqrt(edx * edx + edy * edy + edz * edz)
    de = de_raw if de_raw > 1.0e-15 else 1.0e-15
    if de > 1.0e-14:
        inv_de = 1.0 / de
        tex, tey, tez = edx * inv_de, edy * inv_de, edz * inv_de
        nux = nty * tez - ntz * tey
        nuy = ntz * tex - ntx * tez
        nuz = ntx * tey - nty * tex
        ae = -(rbx * nux + rby * nuy + rbz * nuz)
        s_plus = rb + rc + de
        s_minus = rb + rc - de
        min_sm = 1.0e-16 * de
        if s_minus < min_sm:
            s_minus = min_sm
        src_edge_sum += ae * math.log(s_plus / s_minus)

    # Edge 2: c -> a
    edx = ax - cx
    edy = ay - cy
    edz = az - cz
    de_raw = math.sqrt(edx * edx + edy * edy + edz * edz)
    de = de_raw if de_raw > 1.0e-15 else 1.0e-15
    if de > 1.0e-14:
        inv_de = 1.0 / de
        tex, tey, tez = edx * inv_de, edy * inv_de, edz * inv_de
        nux = nty * tez - ntz * tey
        nuy = ntz * tex - ntx * tez
        nuz = ntx * tey - nty * tex
        ae = -(rcx * nux + rcy * nuy + rcz * nuz)
        s_plus = rc + ra + de
        s_minus = rc + ra - de
        min_sm = 1.0e-16 * de
        if s_minus < min_sm:
            s_minus = min_sm
        src_edge_sum += ae * math.log(s_plus / s_minus)

    source = (src_edge_sum - z * omega) * _INV_4PI
    if source < 0.0:
        source = 0.0
    return doublet, source


@njit(parallel=True, nogil=True, cache=True)
def _njit_panel_influence_matrices(
    eval_pts: np.ndarray,
    src_quads: np.ndarray,
    src_centers: np.ndarray,
    src_normals: np.ndarray,
    src_areas: np.ndarray,
    src_diags: np.ndarray,
    compute_source: bool,
    far_ratio: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fused IEEE-754 double-precision parallel Morino 3D BEM panel influence kernel."""
    M = eval_pts.shape[0]
    N = src_quads.shape[0]
    D_mat = np.empty((M, N), dtype=np.float64)
    S_mat = np.empty((M, N), dtype=np.float64) if compute_source else np.empty((0, 0), dtype=np.float64)

    for i in prange(M):
        x0 = eval_pts[i, 0]
        x1 = eval_pts[i, 1]
        x2 = eval_pts[i, 2]
        for j in range(N):
            dx = src_centers[j, 0] - x0
            dy = src_centers[j, 1] - x1
            dz = src_centers[j, 2] - x2
            dist2 = dx * dx + dy * dy + dz * dz
            far_thresh = far_ratio * src_diags[j]
            if dist2 > far_thresh * far_thresh:
                r = math.sqrt(dist2)
                if r < 1.0e-12:
                    r = 1.0e-12
                inv_r = 1.0 / r
                inv_r3 = inv_r * inv_r * inv_r
                area = src_areas[j]
                nx = src_normals[j, 0]
                ny = src_normals[j, 1]
                nz = src_normals[j, 2]
                D_mat[i, j] = -(dx * nx + dy * ny + dz * nz) * area * inv_r3 * _INV_4PI
                if compute_source:
                    S_mat[i, j] = area * inv_r * _INV_4PI
            else:
                q0x, q0y, q0z = src_quads[j, 0, 0], src_quads[j, 0, 1], src_quads[j, 0, 2]
                q1x, q1y, q1z = src_quads[j, 1, 0], src_quads[j, 1, 1], src_quads[j, 1, 2]
                q2x, q2y, q2z = src_quads[j, 2, 0], src_quads[j, 2, 1], src_quads[j, 2, 2]
                q3x, q3y, q3z = src_quads[j, 3, 0], src_quads[j, 3, 1], src_quads[j, 3, 2]
                d1, s1 = _njit_triangle_doublet_and_source(
                    x0, x1, x2, q0x, q0y, q0z, q1x, q1y, q1z, q2x, q2y, q2z, compute_source,
                )
                d2, s2 = _njit_triangle_doublet_and_source(
                    x0, x1, x2, q0x, q0y, q0z, q2x, q2y, q2z, q3x, q3y, q3z, compute_source,
                )
                D_mat[i, j] = d1 + d2
                if compute_source:
                    S_mat[i, j] = s1 + s2

    return D_mat, S_mat


@njit(nogil=True, cache=True)
def _njit_panel_influence_matrices_nogil(
    eval_pts: np.ndarray,
    src_quads: np.ndarray,
    src_centers: np.ndarray,
    src_normals: np.ndarray,
    src_areas: np.ndarray,
    src_diags: np.ndarray,
    compute_source: bool,
    far_ratio: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Thread-reentrant GIL-free Morino 3D BEM panel influence kernel for concurrent ThreadPoolExecutor workers."""
    M = eval_pts.shape[0]
    N = src_quads.shape[0]
    D_mat = np.empty((M, N), dtype=np.float64)
    S_mat = np.empty((M, N), dtype=np.float64) if compute_source else np.empty((0, 0), dtype=np.float64)

    for i in range(M):
        x0 = eval_pts[i, 0]
        x1 = eval_pts[i, 1]
        x2 = eval_pts[i, 2]
        for j in range(N):
            dx = src_centers[j, 0] - x0
            dy = src_centers[j, 1] - x1
            dz = src_centers[j, 2] - x2
            dist2 = dx * dx + dy * dy + dz * dz
            far_thresh = far_ratio * src_diags[j]
            if dist2 > far_thresh * far_thresh:
                r = math.sqrt(dist2)
                if r < 1.0e-12:
                    r = 1.0e-12
                inv_r = 1.0 / r
                inv_r3 = inv_r * inv_r * inv_r
                area = src_areas[j]
                nx = src_normals[j, 0]
                ny = src_normals[j, 1]
                nz = src_normals[j, 2]
                D_mat[i, j] = -(dx * nx + dy * ny + dz * nz) * area * inv_r3 * _INV_4PI
                if compute_source:
                    S_mat[i, j] = area * inv_r * _INV_4PI
            else:
                q0x, q0y, q0z = src_quads[j, 0, 0], src_quads[j, 0, 1], src_quads[j, 0, 2]
                q1x, q1y, q1z = src_quads[j, 1, 0], src_quads[j, 1, 1], src_quads[j, 1, 2]
                q2x, q2y, q2z = src_quads[j, 2, 0], src_quads[j, 2, 1], src_quads[j, 2, 2]
                q3x, q3y, q3z = src_quads[j, 3, 0], src_quads[j, 3, 1], src_quads[j, 3, 2]
                d1, s1 = _njit_triangle_doublet_and_source(
                    x0, x1, x2, q0x, q0y, q0z, q1x, q1y, q1z, q2x, q2y, q2z, compute_source,
                )
                d2, s2 = _njit_triangle_doublet_and_source(
                    x0, x1, x2, q0x, q0y, q0z, q2x, q2y, q2z, q3x, q3y, q3z, compute_source,
                )
                D_mat[i, j] = d1 + d2
                if compute_source:
                    S_mat[i, j] = s1 + s2

    return D_mat, S_mat


def _numpy_panel_influence_matrices(
    eval_pts: np.ndarray,
    src_quads: np.ndarray,
    src_centers: np.ndarray,
    src_normals: np.ndarray,
    src_areas: np.ndarray,
    src_diags: np.ndarray,
    *,
    compute_source: bool = True,
    self_indices: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    far_ratio: float = 3.0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Pure-NumPy reference near-field + vectorized centroid-multipole far-field ``(D_mat, S_mat)`` of shape ``(M, N)``."""
    M = len(eval_pts)
    N = len(src_quads)
    if M == 0 or N == 0:
        return np.zeros((M, N)), (np.zeros((M, N)) if compute_source else None)

    # 1. Fast vectorized centroid monopole/dipole baseline for far-field pairs (dist > far_ratio * diag)
    d_vec = src_centers[None, :, :] - eval_pts[:, None, :]  # (M, N, 3) y - x
    dist2 = np.einsum("mnd,mnd->mn", d_vec, d_vec)
    inv_r = 1.0 / np.maximum(np.sqrt(dist2), 1e-12)
    inv_r3 = inv_r * inv_r * inv_r
    n_area = src_normals * src_areas[:, None]               # (N, 3)
    D_mat = -np.einsum("mnd,nd->mn", d_vec, n_area) * inv_r3 / (4.0 * math.pi)
    S_mat = (src_areas[None, :] * inv_r) / (4.0 * math.pi) if compute_source else None

    # 2. Exact analytical 2-triangle Van Oosterom-Strackee & Newman integrals for all near-field pairs
    near_mask = dist2 <= (far_ratio * src_diags[None, :]) ** 2
    ii, jj = np.nonzero(near_mask)
    if len(ii) > 0:
        x_near = eval_pts[ii]
        q_near = src_quads[jj]
        d1, s1 = _triangle_doublet_and_source(x_near, q_near[:, 0], q_near[:, 1], q_near[:, 2], compute_source=compute_source)
        d2, s2 = _triangle_doublet_and_source(x_near, q_near[:, 0], q_near[:, 2], q_near[:, 3], compute_source=compute_source)
        D_mat[ii, jj] = d1 + d2
        if S_mat is not None and s1 is not None and s2 is not None:
            S_mat[ii, jj] = s1 + s2

    if self_indices is not None:
        D_mat[self_indices[0], self_indices[1]] = 0.0

    return D_mat, S_mat


def warmup_bem_jit() -> None:
    """Eagerly compile/load cached Numba JIT kernels for 3D Morino BEM on tiny dummy arrays."""
    global _BEM_JIT_WARMED
    if _BEM_JIT_WARMED or not _HAS_NUMBA:
        _BEM_JIT_WARMED = True
        return
    ep = np.zeros((2, 3), dtype=np.float64)
    ep[1, 0] = 10.0
    sq = np.array(
        [[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0], [0.0, 0.1, 0.0]]],
        dtype=np.float64,
    )
    sc = np.array([[0.05, 0.05, 0.0]], dtype=np.float64)
    sn = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    sa = np.array([0.01], dtype=np.float64)
    sd = np.array([0.141421356], dtype=np.float64)
    _njit_panel_influence_matrices(ep, sq, sc, sn, sa, sd, True, 3.0)
    _njit_panel_influence_matrices(ep, sq, sc, sn, sa, sd, False, 3.0)
    _njit_panel_influence_matrices_nogil(ep, sq, sc, sn, sa, sd, True, 3.0)
    _njit_panel_influence_matrices_nogil(ep, sq, sc, sn, sa, sd, False, 3.0)
    _BEM_JIT_WARMED = True


def _panel_influence_matrices(
    eval_pts: np.ndarray,
    src_quads: np.ndarray,
    src_centers: np.ndarray,
    src_normals: np.ndarray,
    src_areas: np.ndarray,
    src_diags: np.ndarray,
    *,
    compute_source: bool = True,
    self_indices: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    far_ratio: float = 3.0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute exact near-field + centroid-multipole far-field ``(D_mat, S_mat)`` of shape ``(M, N)``."""
    M = len(eval_pts)
    N = len(src_quads)
    if M == 0 or N == 0:
        return np.zeros((M, N)), (np.zeros((M, N)) if compute_source else None)

    if _HAS_NUMBA:
        ep_c = np.ascontiguousarray(eval_pts, dtype=np.float64)
        sq_c = np.ascontiguousarray(src_quads, dtype=np.float64)
        sc_c = np.ascontiguousarray(src_centers, dtype=np.float64)
        sn_c = np.ascontiguousarray(src_normals, dtype=np.float64)
        sa_c = np.ascontiguousarray(src_areas, dtype=np.float64)
        sd_c = np.ascontiguousarray(src_diags, dtype=np.float64)
        kernel = (
            _njit_panel_influence_matrices
            if threading.current_thread() is threading.main_thread()
            else _njit_panel_influence_matrices_nogil
        )
        D_mat, S_raw = kernel(
            ep_c, sq_c, sc_c, sn_c, sa_c, sd_c, bool(compute_source), float(far_ratio),
        )
        S_mat = S_raw if compute_source else None
        if self_indices is not None:
            D_mat[self_indices[0], self_indices[1]] = 0.0
        return D_mat, S_mat

    return _numpy_panel_influence_matrices(
        eval_pts, src_quads, src_centers, src_normals, src_areas, src_diags,
        compute_source=compute_source, self_indices=self_indices, far_ratio=far_ratio,
    )


def _rotate_quads_by_angle(quads: np.ndarray, theta_rad: float, disk_center: Sequence[float]) -> np.ndarray:
    """Rotate ``(..., 3)`` array around shaft axis ``+x`` through ``disk_center`` by polar angle ``theta_rad``."""
    if abs(float(theta_rad)) < 1e-15:
        return quads.copy()
    ct, st = math.cos(float(theta_rad)), math.sin(float(theta_rad))
    xp, yp, zp = float(disk_center[0]), float(disk_center[1]), float(disk_center[2])
    dy = quads[..., 1] - yp
    dz = quads[..., 2] - zp
    out = np.empty_like(quads)
    out[..., 0] = quads[..., 0]
    out[..., 1] = yp + dy * ct + dz * st
    out[..., 2] = zp - dy * st + dz * ct
    return out


def _assemble_blade_blocks(mesh: BEMMesh3D, include_all_wake_columns: bool = False) -> Dict[str, Any]:
    """Assemble Internal-Dirichlet blade-to-blade AIC blocks ``(A_blocks, S_blocks, W_blocks)`` for k = 0 .. Z-1.

    Inside the watertight solid body, ``Phi_internal(x_in) = 0`` gives:
        ``(-D_body) * phi = S_body * (V_inflow . n) + D_wake * Gamma_wake``.
    """
    N = len(mesh.centers)
    Z = mesh.Z
    dc = mesh.disk_center_cfd_m
    thetas = blade_angles(Z, hand=mesh.hand, theta0=0.0)

    A_blocks = np.zeros((Z, N, N), dtype=float)
    S_blocks = np.zeros((Z, N, N), dtype=float)
    if include_all_wake_columns:
        W_blocks = np.zeros((Z, N, mesh.n_rad, mesh.n_wake_stream), dtype=float)
    else:
        W_strips_sum = np.zeros((N, mesh.n_rad), dtype=float)

    wq_flat = mesh.wake_quads.reshape(-1, 4, 3)
    wc_flat = mesh.wake_centers.reshape(-1, 3)
    wn_flat = mesh.wake_normals.reshape(-1, 3)
    wa_flat = mesh.wake_areas.reshape(-1)
    wd_flat = mesh.wake_diags.reshape(-1)

    for k, th_k in enumerate(thetas):
        q_k = _rotate_quads_by_angle(mesh.quads, float(th_k), dc)
        c_k = _rotate_quads_by_angle(mesh.centers, float(th_k), dc)
        n_k = _rotate_quads_by_angle(mesh.normals + dc, float(th_k), dc) - dc
        D_k, S_k = _panel_influence_matrices(
            mesh.interior_pts, q_k, c_k, n_k, mesh.areas, mesh.diags,
            compute_source=True, self_indices=None, far_ratio=3.0,
        )
        A_blocks[k] = -D_k
        S_blocks[k] = S_k if S_k is not None else np.zeros_like(D_k)

        wq_k = _rotate_quads_by_angle(wq_flat, float(th_k), dc)
        wc_k = _rotate_quads_by_angle(wc_flat, float(th_k), dc)
        wn_k = _rotate_quads_by_angle(wn_flat + dc, float(th_k), dc) - dc
        Dw_k, _ = _panel_influence_matrices(
            mesh.interior_pts, wq_k, wc_k, wn_k, wa_flat, wd_flat,
            compute_source=False, self_indices=None, far_ratio=3.0,
        )
        Dw_reshaped = Dw_k.reshape(N, mesh.n_rad, mesh.n_wake_stream)
        if include_all_wake_columns:
            W_blocks[k] = Dw_reshaped
        else:
            W_strips_sum += Dw_reshaped.sum(axis=-1)

    if include_all_wake_columns:
        return {"A_blocks": A_blocks, "S_blocks": S_blocks, "W_blocks": W_blocks}
    return {
        "A_sym": A_blocks.sum(axis=0),
        "S_sym": S_blocks.sum(axis=0),
        "W_sym": W_strips_sum,
    }


def _relative_inflow_velocity(
    pts_cfd: np.ndarray,
    cond: OperatingCondition,
    omega_rad_s: float,
    hand: str,
    disk_center: np.ndarray,
    wake: Optional[WakeField3D] = None,
    R_m: float = 1.0,
    steady_circumferential_mean: bool = False,
) -> np.ndarray:
    """Undisturbed relative velocity ``V_inflow(x) = V_fluid(x) - Omega x (x - x_disk)`` in CFD coordinates."""
    eps = hand_sign(hand)
    _, r, th = cfd_to_cylindrical(pts_cfd, disk_center=disk_center)
    vs = float(cond.ship_speed_ms)

    if wake is None:
        va = np.full_like(r, cond.V_A_mean)
        ux, uy, uz = va, np.zeros_like(r), np.zeros_like(r)
    elif steady_circumferential_mean:
        wa_b, wt_b, wr_b = wake.circumferential_mean()
        xr = np.clip(r / max(R_m, 1e-9), wake.r_over_R[0], wake.r_over_R[-1])
        wa = np.interp(xr, wake.r_over_R, wa_b)
        wt = np.interp(xr, wake.r_over_R, wt_b)
        wr = np.interp(xr, wake.r_over_R, wr_b)
        ux, uy, uz = velocity_propeller_to_cfd(vs * (1.0 - wa), vs * wr, vs * wt, th, hand=hand)
    else:
        xr = np.clip(r / max(R_m, 1e-9), wake.r_over_R[0], 1.0)
        wa, wt, wr = wake.sample(xr, th)
        ux, uy, uz = velocity_propeller_to_cfd(vs * (1.0 - wa), vs * wr, vs * wt, th, hand=hand)

    v_bx = np.zeros_like(r)
    v_by = eps * omega_rad_s * r * np.cos(th)
    v_bz = -eps * omega_rad_s * r * np.sin(th)
    return np.stack([ux - v_bx, uy - v_by, uz - v_bz], axis=-1)


def _lagrange_deriv_axis1(s_coord: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Exact 2nd-order non-uniform 3-point Lagrange derivative ``df/ds`` along axis 1 (non-periodic across TE cut)."""
    out = np.empty_like(vals)
    hm = np.maximum(s_coord[:, 1:-1] - s_coord[:, :-2], 1e-12)
    hp = np.maximum(s_coord[:, 2:] - s_coord[:, 1:-1], 1e-12)
    wm = -hp / (hm * (hm + hp))
    w0 = (hp - hm) / (hm * hp)
    wp = hm / (hp * (hm + hp))
    if vals.ndim == 3:
        wm, w0, wp = wm[..., None], w0[..., None], wp[..., None]
    out[:, 1:-1] = wm * vals[:, :-2] + w0 * vals[:, 1:-1] + wp * vals[:, 2:]

    h1 = np.maximum(s_coord[:, 1] - s_coord[:, 0], 1e-12)
    h2 = np.maximum(s_coord[:, 2] - s_coord[:, 0], 2.0e-12)
    d12 = np.maximum(h2 - h1, 1e-12)
    c0, c1, c2 = -(h1 + h2) / (h1 * h2), h2 / (h1 * d12), -h1 / (h2 * d12)
    if vals.ndim == 3:
        c0, c1, c2 = c0[..., None], c1[..., None], c2[..., None]
    out[:, 0] = c0 * vals[:, 0] + c1 * vals[:, 1] + c2 * vals[:, 2]

    h1 = np.maximum(s_coord[:, -1] - s_coord[:, -2], 1e-12)
    h2 = np.maximum(s_coord[:, -1] - s_coord[:, -3], 2.0e-12)
    d12 = np.maximum(h2 - h1, 1e-12)
    c0, c1, c2 = (h1 + h2) / (h1 * h2), -h2 / (h1 * d12), h1 / (h2 * d12)
    if vals.ndim == 3:
        c0, c1, c2 = c0[..., None], c1[..., None], c2[..., None]
    out[:, -1] = c0 * vals[:, -1] + c1 * vals[:, -2] + c2 * vals[:, -3]
    return out


def _lagrange_deriv_axis0(s_coord: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Exact 2nd-order non-uniform 3-point Lagrange derivative ``df/ds`` along axis 0 (spanwise)."""
    if vals.ndim == 3:
        return np.swapaxes(_lagrange_deriv_axis1(s_coord.T, np.swapaxes(vals, 0, 1)), 0, 1)
    return _lagrange_deriv_axis1(s_coord.T, vals.T).T


def _leading_edge_stencil(
    nose: np.ndarray, points: np.ndarray, phi: np.ndarray, vin: np.ndarray, steps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the nose step and corrections to the two Lagrange tangents.

    Across a sharply folded pair of panels, the center-to-center chord cuts
    through the solid. Unfold the pair about its shared edge to measure the
    surface distance and tangent in each panel. Use a smooth consistency
    weight so planar or locally resolved stencils retain their original
    metric. No pressure or integrated load enters the weight.
    """
    j = points.shape[1] // 2
    edge = np.diff(nose, axis=0)
    edge /= np.maximum(np.linalg.norm(edge, axis=1, keepdims=True), 1e-15)
    left, right = points[:, j - 1] - nose[:-1], points[:, j] - nose[:-1]
    along_l = np.sum(left * edge, axis=1, keepdims=True)
    along_r = np.sum(right * edge, axis=1, keepdims=True)
    to_edge = along_l * edge - left
    from_edge = right - along_r * edge
    dl = np.linalg.norm(to_edge, axis=1, keepdims=True)
    dr = np.linalg.norm(from_edge, axis=1, keepdims=True)
    axial = (along_r - along_l) * edge
    path = np.maximum(np.hypot(along_r - along_l, dl + dr), 1e-15)
    t_l = (axial + (dl + dr) * to_edge / np.maximum(dl, 1e-15)) / path
    t_r = (axial + (dl + dr) * from_edge / np.maximum(dr, 1e-15)) / path

    # Scale the cross-edge slope discrepancy by the relative distance
    # deficit. Its square and the incident speed squared have the same
    # units. This ratio vanishes for a flat stencil and is invariant to a
    # change in speed units or addition of a constant to the potential.
    local_steps = np.maximum(steps[:, j - 2 : j + 1], 1e-15)
    hm, direct, hp = np.split(local_steps, 3, axis=1)
    slopes = np.diff(phi[:, j - 2 : j + 2], axis=1) / local_steps
    jump = slopes[:, 1:2] - 0.5 * (slopes[:, :1] + slopes[:, 2:])
    mismatch = jump * (path / direct - 1.0)
    speed_sq = np.mean(np.sum(vin[:, j - 1 : j + 1] ** 2, axis=-1), axis=1, keepdims=True)
    weight = mismatch**2 / (mismatch**2 + np.maximum(speed_sq, 1e-12))
    step = direct + weight * (path - direct)
    secant = (right - left) / step
    correction_l = weight * hm / (step + hm) * (t_l - secant)
    correction_r = weight * hp / (step + hp) * (t_r - secant)
    return step[:, 0], correction_l, correction_r


def _surface_tangential_velocity(
    mesh: BEMMesh3D,
    phi_blade_flat: np.ndarray,
    v_inflow_blade_flat: np.ndarray,
    *,
    resolve_nose: bool = False,
) -> np.ndarray:
    """Curvilinear surface gradient ``V_tan = V_in,tan + grad_s(phi)``."""
    nr = mesh.n_rad
    nw = 2 * mesh.n_chord_half
    pts = mesh.centers[: mesh.n_blade_panels].reshape(nr, nw, 3)
    nrm = mesh.normals[: mesh.n_blade_panels].reshape(nr, nw, 3)
    phi = phi_blade_flat.reshape(nr, nw)
    vin = v_inflow_blade_flat.reshape(nr, nw, 3)

    ds1 = np.linalg.norm(np.diff(pts, axis=1), axis=-1)
    j = mesh.n_chord_half
    if resolve_nose:
        ds1[:, j - 1], corr_l, corr_r = _leading_edge_stencil(
            mesh.blade_grid_nodes[:, j], pts, phi, vin, ds1,
        )
    s1 = np.concatenate([np.zeros((nr, 1)), np.cumsum(ds1, axis=1)], axis=1)
    ds2 = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    s2 = np.concatenate([np.zeros((1, nw)), np.cumsum(ds2, axis=0)], axis=0)

    g1_raw = _lagrange_deriv_axis1(s1, pts)
    if resolve_nose:
        g1_raw[:, j - 1] += corr_l
        g1_raw[:, j] += corr_r
    g2_raw = _lagrange_deriv_axis0(s2, pts)
    g1 = g1_raw - np.einsum("ijd,ijd->ij", g1_raw, nrm)[..., None] * nrm
    g2 = g2_raw - np.einsum("ijd,ijd->ij", g2_raw, nrm)[..., None] * nrm

    phi1 = _lagrange_deriv_axis1(s1, phi)
    phi2 = _lagrange_deriv_axis0(s2, phi)

    G11 = np.einsum("ijd,ijd->ij", g1, g1)
    G12 = np.einsum("ijd,ijd->ij", g1, g2)
    G22 = np.einsum("ijd,ijd->ij", g2, g2)
    # Regularize skewed-corner collinearity (sin^2(angle) >= 0.06) while leaving orthogonal panels untouched
    det = np.maximum(G11 * G22 - G12 * G12, 0.06 * G11 * G22 + 1e-12)

    c1 = (G22 * phi1 - G12 * phi2) / det
    c2 = (G11 * phi2 - G12 * phi1) / det
    grad_s_phi = c1[..., None] * g1 + c2[..., None] * g2

    vin_tan = vin - np.einsum("ijd,ijd->ij", vin, nrm)[..., None] * nrm
    return vin_tan + grad_s_phi


def _skin_friction_cf(re_chord: np.ndarray, chord_m: np.ndarray, roughness_kp_m: float = 10.0e-6) -> np.ndarray:
    """Single-side boundary-layer skin-friction coefficient ``C_f(Re_c, k_p)`` (ITTC-1978 mixed laminar-turbulent + roughness)."""
    re = np.maximum(np.asarray(re_chord, dtype=float), 5.0e4)
    cf_turb = 0.075 / ((np.log10(re) - 2.0) ** 2)
    cf_lam = 1.328 / np.sqrt(re)
    lam_frac = np.clip(4.2e5 / re, 0.0, 0.55)
    cf_smooth = (1.0 - lam_frac) * cf_turb + lam_frac * cf_lam
    if roughness_kp_m > 0.0:
        c_over_k = np.maximum(np.asarray(chord_m, dtype=float) / float(roughness_kp_m), 100.0)
        cf_rough = (1.89 + 1.62 * np.log10(c_over_k)) ** (-2.5)
        return np.maximum(cf_smooth, np.minimum(cf_rough, 1.35 * cf_turb))
    return cf_smooth


def _integrate_blade_loads(
    mesh: BEMMesh3D,
    geom: BladeGeometry,
    cond: OperatingCondition,
    v_inflow_blade: np.ndarray,
    v_tan_blade: np.ndarray,
    dphi_dt_blade: Optional[np.ndarray] = None,
    roughness_kp_m: float = 5.0e-6,
    blade_theta_rad: float = 0.0,
) -> Dict[str, Any]:
    """Integrate pressure (with Polhamus/Carlson-Mack attainable LE vortex-suction rotation) + viscous shear stress."""
    nr = mesh.n_rad
    nw = 2 * mesh.n_chord_half
    nch = mesh.n_chord_half
    nb = mesh.n_blade_panels
    rho = float(cond.rho)
    nu = cond.nu
    eps = hand_sign(geom.hand)
    dc = mesh.disk_center_cfd_m

    vin = v_inflow_blade.reshape(nr, nw, 3)
    vtan = v_tan_blade.reshape(nr, nw, 3)
    vin_sq = np.einsum("ijd,ijd->ij", vin, vin)
    vtan_sq = np.einsum("ijd,ijd->ij", vtan, vtan)
    v_ref_sq = np.maximum(np.mean(vin_sq, axis=1, keepdims=True), 1e-6)

    unsteady_p = 0.0 if dphi_dt_blade is None else rho * dphi_dt_blade.reshape(nr, nw)
    dp = 0.5 * rho * (vin_sq - vtan_sq) - unsteady_p
    cp = dp / (0.5 * rho * v_ref_sq)

    nrm = mesh.normals[:nb].reshape(nr, nw, 3)
    areas = mesh.areas[:nb].reshape(nr, nw)
    centers = mesh.centers[:nb].reshape(nr, nw, 3)
    nodes = mesh.blade_grid_nodes
    if abs(float(blade_theta_rad)) > 1e-15:
        nrm = _rotate_quads_by_angle(nrm + dc, blade_theta_rad, dc) - dc
        centers = _rotate_quads_by_angle(centers, blade_theta_rad, dc)
        nodes = _rotate_quads_by_angle(nodes, blade_theta_rad, dc)

    f_press = -dp[..., None] * nrm * areas[..., None]

    # Polhamus (1966) / Greeley & Kerwin (1982) leading-edge vortex-lift suction conservation:
    # At shock-free design entry (-Cp_LE <= cp_crit), flow stays fully attached (eta_le = 1.0, zero change);
    # at off-design high incidence, unattainable sharp-nose LE suction rotates from chordwise t_le onto back normal n_back.
    neg_cp_le = -np.min(cp[:, max(nch - 3, 0) : min(nch + 3, nw)], axis=1)
    le_mid = 0.5 * (nodes[:-1, nch] + nodes[1:, nch])
    te_mid = 0.5 * (nodes[:-1, 0] + nodes[1:, 0])
    t_le = le_mid - te_mid
    t_le /= np.maximum(np.linalg.norm(t_le, axis=-1, keepdims=True), 1e-12)
    span_v = 0.5 * (nodes[1:, nch] + nodes[1:, 0]) - 0.5 * (nodes[:-1, nch] + nodes[:-1, 0])
    span_v /= np.maximum(np.linalg.norm(span_v, axis=-1, keepdims=True), 1e-12)
    n_back = eps * np.cross(-t_le, span_v)
    n_back /= np.maximum(np.linalg.norm(n_back, axis=-1, keepdims=True), 1e-12)

    f_strip_p = f_press.sum(axis=1)
    f_suction = np.maximum(0.0, np.einsum("id,id->i", f_strip_p, t_le))
    cp_crit = 0.55 + 14.0 * mesh.t_over_c_strips
    eta_le = np.clip(cp_crit / np.maximum(neg_cp_le, cp_crit), 0.10, 1.0)
    df_vortex = ((1.0 - eta_le) * f_suction)[:, None] * (0.96 * n_back - t_le)
    f_press = f_press + df_vortex[:, None, :] / float(nw)

    # Viscous boundary-layer shear stress tau_w (including section thickness form factor 1 + 1.5*(t/c))
    v_speed = np.sqrt(np.maximum(vtan_sq, 1e-12))
    v_ref_strip = np.sqrt(v_ref_sq[:, 0])
    re_strip = v_ref_strip * mesh.chord_strips_m / max(nu, 1e-9)
    cf_strip = _skin_friction_cf(re_strip, mesh.chord_strips_m, roughness_kp_m=roughness_kp_m)
    form_fac = 1.0 + 1.5 * mesh.t_over_c_strips
    tau_w = 0.5 * rho * vtan_sq * (cf_strip * form_fac)[:, None]
    t_hat = vtan / v_speed[..., None]
    if abs(float(blade_theta_rad)) > 1e-15:
        t_hat = _rotate_quads_by_angle(t_hat + dc, blade_theta_rad, dc) - dc
    f_visc = tau_w[..., None] * t_hat * areas[..., None]
    f_tot = f_press + f_visc

    arm = centers - dc[None, None, :]
    m_press = np.cross(arm, f_press)
    m_visc = np.cross(arm, f_visc)
    m_tot = m_press + m_visc

    t_strip_1b = -f_tot[:, :, 0].sum(axis=1)
    q_strip_1b = eps * m_tot[:, :, 0].sum(axis=1)
    dr_strips = np.diff(mesh.r_edges_m)

    f_flat = f_tot.reshape(-1, 3)
    c_flat = centers.reshape(-1, 3)
    q_spindle = spindle_torque_from_surface_loads(
        c_flat, f_flat, geom.spindle, hand=geom.hand, disk_center=dc, blade_theta_rad=blade_theta_rad,
    )

    return {
        "cp": cp,
        "dp": dp,
        "f_press_1b": f_press.reshape(-1, 3).sum(axis=0),
        "f_visc_1b": f_visc.reshape(-1, 3).sum(axis=0),
        "f_tot_1b": f_flat.sum(axis=0),
        "m_press_1b": m_press.reshape(-1, 3).sum(axis=0),
        "m_visc_1b": m_visc.reshape(-1, 3).sum(axis=0),
        "m_tot_1b": m_tot.reshape(-1, 3).sum(axis=0),
        "panel_forces_1b": f_flat,
        "t_strip_1b": t_strip_1b,
        "q_strip_1b": q_strip_1b,
        "dr_strips": dr_strips,
        "Q_spindle_hydro_Nm": q_spindle,
    }


def _estimate_wake_pitch_tan(geom: BladeGeometry, cond: OperatingCondition, wake: Optional[WakeField3D], r_strips: np.ndarray) -> np.ndarray:
    """Rankine-Froude / Greeley-Kerwin ultimate wake pitch tangent ``tan(beta_ult(r))`` from actuator slipstream."""
    rpm = float(cond.shaft_rpm or 120.0)
    omega = 2.0 * math.pi * rpm / 60.0
    vs = float(cond.ship_speed_ms)
    if wake is not None:
        wa_b, wt_b, _ = wake.circumferential_mean()
        xr = np.clip(r_strips / geom.R_m, wake.r_over_R[0], wake.r_over_R[-1])
        ua = vs * (1.0 - np.interp(xr, wake.r_over_R, wa_b))
        ut = omega * r_strips - vs * np.interp(xr, wake.r_over_R, wt_b)
    else:
        ua = np.full_like(r_strips, cond.V_A_mean)
        ut = omega * r_strips

    tan_bi = ua / np.maximum(ut, 1e-6)
    st_r = np.array([s.r_m for s in geom.stations], dtype=float)
    pitch = np.interp(r_strips, st_r, [s.pitch_m for s in geom.stations])
    phi = np.arctan2(pitch, 2.0 * math.pi * r_strips)
    tan_geom = np.tan(phi + math.radians(float(geom.spindle.pitch_offset_deg)))

    # Estimate slipstream loading parameter from geometric pitch excess (tan_geom - tan_bi) / tan_geom
    slip_ratio = np.clip((tan_geom - tan_bi) / np.maximum(tan_geom, 0.1), 0.0, 0.75)
    # Lightly loaded wakes stay close to hydrodynamic inflow (~0.30*tan_geom); heavily loaded slipstreams convect faster (~0.55*tan_geom)
    w_geom = 0.22 + 0.42 * slip_ratio
    return np.maximum((1.0 - w_geom) * tan_bi + w_geom * tan_geom, 0.05)


def solve_steady_bem3d(
    geom: BladeGeometry,
    cond: OperatingCondition,
    wake: Optional[WakeField3D] = None,
    *,
    n_rad: int = 12,
    n_chord_half: int = 16,
    include_hub: bool = True,
    pressure_kutta_iters: int = 3,
    roughness_kp_m: float = 5.0e-6,
    nozzle_spec: Optional[Any] = None,
    wake_rollup_iters: int = 1,
    wake_alignment_model: str = "prescribed_helical",
) -> SteadyBEMSolution:
    """Solve steady 3D Internal-Dirichlet Morino surface-panel BEM with:
    1. Nonlinear Pressure Kutta Condition (``Cp_upper_TE - Cp_lower_TE = 0``),
    2. Iterative Force-Free Helical Slipstream Wake Pitch & Momentum Radial Contraction Alignment,
    3. Bidirectional 3D Rotor-Hub <-> 28-Panel Elliptic-Integral MARIN Shroud Coupling (when ``nozzle_spec`` enabled).
    """
    rpm = float(cond.shaft_rpm or 120.0)
    n_rps = rpm / 60.0
    omega = 2.0 * math.pi * n_rps
    D = geom.D_m
    R = geom.R_m
    Z = geom.Z
    eps = hand_sign(geom.hand)
    rho = float(cond.rho)

    va_eff = float(wake.volumetric_mean_wa() if wake is not None else cond.wake_fraction_eff)
    va_disk = float(cond.ship_speed_ms) * (1.0 - va_eff) if wake is not None else cond.V_A_mean

    # Optional coupled 28-panel elliptic-integral MARIN shroud system (19A, 37, 33_decel)
    has_noz = (
        nozzle_spec is not None
        and bool(getattr(nozzle_spec, "enabled", False))
        and str(getattr(nozzle_spec, "profile", "none") or "none").strip().lower() != "none"
    )
    noz_sys: Optional[Dict[str, Any]] = None
    lu_noz: Optional[np.ndarray] = None
    ux_cyl_c: Optional[np.ndarray] = None
    ur_cyl_c: Optional[np.ndarray] = None
    ur_cyl_nodes: Optional[np.ndarray] = None
    noz_prof = "none"
    if has_noz:
        from . import nozzle_esd

        noz_prof = nozzle_esd._normalize_nozzle_profile(str(nozzle_spec.profile))
        if noz_prof != "none":
            noz_sys = nozzle_esd._build_nozzle_ring_panel_system(D, nozzle_spec, n_panels=28)
            lu_noz = np.linalg.inv(noz_sys["A_nozzle"])
            ux_cyl_c, ur_cyl_c = nozzle_esd._semi_infinite_vortex_cylinder_velocity(
                noz_sys["xc"], noz_sys["rc"], R, gamma_sheet=1.0,
            )
            _, ur_cyl_nodes = nozzle_esd._semi_infinite_vortex_cylinder_velocity(
                noz_sys["x_nodes"], noz_sys["r_nodes"], R, gamma_sheet=1.0,
            )

    _, r_probe = _blade_radii(geom, n_rad)
    tan_ult = _estimate_wake_pitch_tan(geom, cond, wake, r_probe)
    contr_ult: Optional[np.ndarray] = np.full(int(n_rad), 0.992 if noz_sys is not None else 0.948, dtype=float)
    gamma_shroud = np.zeros(28, dtype=float)
    if noz_sys is not None and lu_noz is not None:
        rhs0 = np.zeros(28, dtype=float)
        rhs0[:27] = -(max(va_disk, 0.0) * noz_sys["nx_c"])
        gamma_shroud = lu_noz @ rhs0
        gamma_shroud[-1] = 0.0

    wm_norm = str(wake_alignment_model or "prescribed_helical").strip().lower()
    if wm_norm == "lagrangian_free_wake" and wake_rollup_iters < 2:
        wake_rollup_iters = 2
    total_outer_passes = 1 + max(int(wake_rollup_iters), 0)
    rollup_done = 0
    T_duct_N = 0.0

    mesh: Optional[BEMMesh3D] = None
    phi_body = np.zeros(1)
    sigma_body = np.zeros(1)
    gamma_w = np.zeros(int(n_rad))
    v_tan_blade = np.zeros((int(n_rad), 2 * int(n_chord_half), 3))
    loads: Dict[str, Any] = {}
    dcp_te = np.zeros(int(n_rad))
    pk_done = 0
    vref_sq = np.ones((int(n_rad), 1))

    for out_it in range(total_outer_passes):
        mesh = build_bem_mesh(
            geom,
            n_rad=n_rad,
            n_chord_half=n_chord_half,
            include_hub=include_hub,
            wake_pitch_tan_ult=tan_ult,
            slipstream_contraction_ult=contr_ult,
        )
        blocks = _assemble_blade_blocks(mesh, include_all_wake_columns=False)
        A_sym = blocks["A_sym"]
        S_sym = blocks["S_sym"]
        W_sym = blocks["W_sym"]

        v_inflow = _relative_inflow_velocity(
            mesh.centers, cond, omega, geom.hand, mesh.disk_center_cfd_m,
            wake=wake, R_m=R, steady_circumferential_mean=True,
        )

        # Add exact 3D spatially-varying shroud-induced velocity (ux_shroud, ur_shroud) at every 3D rotor+hub panel!
        if noz_sys is not None and np.any(np.abs(gamma_shroud) > 1.0e-9):
            from . import nozzle_esd

            dc_m = mesh.disk_center_cfd_m
            xp_c = mesh.centers[:, 0] - float(dc_m[0])
            dy_c = mesh.centers[:, 1] - float(dc_m[1])
            dz_c = mesh.centers[:, 2] - float(dc_m[2])
            rp_c = np.hypot(dy_c, dz_c)
            ring_circ = gamma_shroud * noz_sys["ds_node"]
            ux_s, ur_s = nozzle_esd.vortex_ring_velocity_elliptic(
                xp_c[:, None], rp_c[:, None], noz_sys["x_nodes"][None, :], noz_sys["r_nodes"][None, :],
                core_eps_m=0.012 * D,
            )
            dux = ux_s @ ring_circ
            dur = ur_s @ ring_circ
            # Bound shroud axial induction smoothly inside Küchemann-Weber streamtube limits
            u_cap_s = max(0.85 * max(va_disk, 0.2), 0.55 * omega * R * 0.25)
            dux = np.clip(dux, -0.45 * u_cap_s, u_cap_s)
            dur = np.clip(dur, -0.35 * u_cap_s, 0.35 * u_cap_s)
            rp_safe = np.maximum(rp_c, 1.0e-6)
            v_inflow[:, 0] += dux
            v_inflow[:, 1] += dur * (dy_c / rp_safe)
            v_inflow[:, 2] += dur * (dz_c / rp_safe)

        v_dot_n = np.einsum("nd,nd->n", v_inflow, mesh.normals)
        sigma_body = -v_dot_n
        b_source = S_sym @ v_dot_n

        rhs_mat = np.column_stack([b_source, W_sym])
        diag_scale = max(float(np.max(np.abs(np.diag(A_sym)))), 1.0)
        A_reg = A_sym + (1.0e-8 * diag_scale) * np.eye(A_sym.shape[0])
        try:
            sol_all = linalg.solve(A_reg, rhs_mat)
        except linalg.LinAlgError:
            A_reg2 = A_sym + (1.0e-5 * diag_scale) * np.eye(A_sym.shape[0])
            sol_all, _, _, _ = np.linalg.lstsq(A_reg2, rhs_mat, rcond=None)
        phi_0 = sol_all[:, 0]
        M_W = sol_all[:, 1:]

        nr = mesh.n_rad
        nw = 2 * mesh.n_chord_half
        nb = mesh.n_blade_panels
        idx_lo_te = np.arange(nr) * nw
        idx_up_te = np.arange(nr) * nw + (nw - 1)

        dphi_0 = phi_0[idx_up_te] - phi_0[idx_lo_te]
        dM_W = M_W[idx_up_te, :] - M_W[idx_lo_te, :]
        kutta_mat = np.eye(nr) - dM_W + 1.0e-8 * np.eye(nr)
        gamma_w = linalg.solve(kutta_mat, dphi_0)

        vin_blade = v_inflow[:nb]
        vin_sq = np.einsum("ijd,ijd->ij", vin_blade.reshape(nr, nw, 3), vin_blade.reshape(nr, nw, 3))
        vref_sq = np.maximum(np.mean(vin_sq, axis=1, keepdims=True), 1e-6)

        def _te_cp_mismatch(gam_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            phi_cur = phi_0 + M_W @ gam_vec
            vtan = _surface_tangential_velocity(mesh, phi_cur[:nb], vin_blade)
            vtan_sq = np.einsum("ijd,ijd->ij", vtan, vtan)
            cp = (vin_sq - vtan_sq) / vref_sq
            return cp[:, -1] - cp[:, 0], phi_cur, vtan

        dcp_te, phi_body, v_tan_blade = _te_cp_mismatch(gamma_w)
        pk_done = 0

        iters_pk_cur = max(1, int(pressure_kutta_iters) - 1) if out_it < total_outer_passes - 1 else int(pressure_kutta_iters)
        for it in range(iters_pk_cur):
            if float(np.max(np.abs(dcp_te))) <= _PRESSURE_KUTTA_TOL:
                break
            J_pk = np.zeros((nr, nr), dtype=float)
            eps_g = max(1e-4 * float(np.max(np.abs(gamma_w)) + 1e-3), 1e-6)
            for m in range(nr):
                g_pert = gamma_w.copy()
                g_pert[m] += eps_g
                dcp_m, _, _ = _te_cp_mismatch(g_pert)
                J_pk[:, m] = (dcp_m - dcp_te) / eps_g
            # Solve for the Newton step directly by SVD. Normal equations
            # square the condition number and a fixed ridge can prevent
            # the small strip system from reaching its pressure tolerance.
            delta_g = -linalg.lstsq(J_pk, dcp_te, cond=math.sqrt(np.finfo(float).eps))[0]
            improved = False
            for step_alpha in (1.0, 0.5, 0.25, 0.125):
                gamma_cand = gamma_w + step_alpha * delta_g
                dcp_cand, phi_cand, vtan_cand = _te_cp_mismatch(gamma_cand)
                if np.linalg.norm(dcp_cand) < np.linalg.norm(dcp_te):
                    gamma_w, dcp_te, phi_body, v_tan_blade = gamma_cand, dcp_cand, phi_cand, vtan_cand
                    pk_done = it + 1
                    improved = True
                    break
            if not improved:
                break

        # Keep the circulation and potential from the pressure Kutta solve.
        # A post-solve reduction of gamma reintroduces a TE pressure jump
        # that grows with chordwise refinement. Skin friction is integrated
        # separately below. Only the final loads need the nose stencil.
        v_tan_blade = _surface_tangential_velocity(mesh, phi_body[:nb], vin_blade, resolve_nose=True)
        loads = _integrate_blade_loads(
            mesh, geom, cond, vin_blade, v_tan_blade, dphi_dt_blade=None, roughness_kp_m=roughness_kp_m,
        )
        T_rot_cur = float(-Z * (loads["f_press_1b"][0] + loads["f_visc_1b"][0]))

        # Update coupled 3D shroud bound circulation & shroud thrust from 3D rotor thrust/slipstream
        if noz_sys is not None and lu_noz is not None and ux_cyl_c is not None and ur_cyl_c is not None and ur_cyl_nodes is not None:
            A_disk = math.pi * (R ** 2) * (1.0 - float(geom.hub_ratio) ** 2)
            v_ax_throat = max(float(np.mean(vin_blade[:, 0])), 0.25)
            gam_jet = max(T_rot_cur / max(rho * A_disk * v_ax_throat, 1.0), 0.0)
            vx_ext_c = max(va_disk, 0.0) + gam_jet * ux_cyl_c
            vr_ext_c = gam_jet * ur_cyl_c
            rhs_n = np.zeros(28, dtype=float)
            rhs_n[:27] = -(vx_ext_c * noz_sys["nx_c"] + vr_ext_c * noz_sys["nr_c"])
            gn_new = lu_noz @ rhs_n
            gn_new[-1] = 0.0
            gamma_shroud = 0.65 * gn_new + 0.35 * gamma_shroud
            ring_circ_f = gamma_shroud * noz_sys["ds_node"]
            T_kj_d = -float(np.sum(2.0 * math.pi * noz_sys["r_nodes"] * rho * (gam_jet * ur_cyl_nodes) * ring_circ_f))
            L_n = float(noz_sys["L_m"])
            re_noz = max(v_ax_throat * L_n / max(cond.nu, 1.0e-9), 1.0e5)
            cf_noz = 0.075 / ((math.log10(re_noz) - 2.0) ** 2)
            tmax_l = float(np.max(noz_sys["thick_m"])) / max(L_n, 1.0e-6)
            wet_noz = 2.0 * (2.0 * math.pi * float(noz_sys["R_throat_m"]) * L_n) * (1.0 + 0.5 * tmax_l)
            D_visc_d = 0.5 * rho * (v_ax_throat ** 2) * wet_noz * cf_noz * (1.0 + 2.0 * tmax_l)
            T_duct_N = T_kj_d - D_visc_d

        # Force-Free Helical Slipstream Wake Pitch & Contraction Update from actual 3D BEM circulation gamma_w
        if out_it < total_outer_passes - 1:
            rollup_done += 1
            r_st_m = mesh.r_strips_m
            # Kawada-Goldstein annular momentum + 3D circulation wake convection velocity
            ut_self = np.clip((float(Z) * np.maximum(gamma_w, 0.0)) / (4.0 * math.pi * np.maximum(r_st_m, 1.0e-4)), 0.0, 0.35 * omega * r_st_m)
            va_loc = np.maximum(np.mean(vin_blade.reshape(nr, nw, 3)[:, :, 0], axis=1), 0.05)
            vt_loc = np.maximum(omega * r_st_m - ut_self, 0.12 * omega * r_st_m)
            rhs_ax_w = np.maximum((float(Z) * np.maximum(gamma_w, 0.0) * vt_loc) / (4.0 * math.pi * np.maximum(r_st_m, 1.0e-4)), 0.0)
            ua_self = 0.5 * (-va_loc + np.sqrt(va_loc * va_loc + 4.0 * rhs_ax_w))
            if wm_norm == "lagrangian_free_wake":
                # Option-3 Lagrangian 3D panel/wake Biot-Savart streamline convection on transition wake stations
                tmp_sol = SteadyBEMSolution(
                    mesh=mesh, geom=geom, cond=cond, J=0.5, n_rps=n_rps, omega_rad_s=omega,
                    T_N=0.0, Q_Nm=0.0, KT=0.0, KQ=0.0, KQ10=0.0, eta_0=0.0,
                    KT_pressure=0.0, KT_viscous=0.0, KQ_pressure=0.0, KQ_viscous=0.0,
                    Q_spindle_hydro_Nm=0.0, phi_body=phi_body, sigma_body=sigma_body,
                    gamma_wake_m2s=gamma_w, cp_blade=loads["cp"], v_tan_blade=v_tan_blade,
                    panel_forces_blade_cfd=loads["panel_forces_1b"], r_over_R=r_st_m / R,
                    dT_dr_Nm=np.zeros(nr), dQ_dr_N=np.zeros(nr), cl_radial=np.zeros(nr),
                    kutta_residual_cp=dcp_te,
                )
                xr_p = np.clip(r_st_m / R, geom.hub_ratio + 0.01, 0.99)
                ind_tr = bem_self_induced_on_disk(tmp_sol, xr_p, np.array([0.0]), x_offset_m=0.28 * R)
                ux_lag = np.clip(ind_tr["u_ind_a"][:, 0], -0.2 * omega * R, 0.85 * omega * R)
                ut_lag = np.clip(ind_tr["u_ind_t"][:, 0], -0.35 * omega * r_st_m, 0.35 * omega * r_st_m)
                ur_lag = np.clip(ind_tr["u_ind_r"][:, 0], -0.25 * omega * R, 0.05 * omega * R)
                ua_blend = 0.65 * np.maximum(ux_lag, 0.0) + 0.35 * ua_self
                ut_blend = 0.65 * np.maximum(ut_lag, 0.0) + 0.35 * ut_self
                tan_aligned = np.clip((va_loc + 1.55 * ua_blend) / np.maximum(omega * r_st_m - ut_blend, 1.0e-4), 0.05, 2.25)
                tan_ult = 0.65 * tan_aligned + 0.35 * tan_ult
                if noz_sys is not None:
                    contr_ult = np.full(nr, 0.992 if noz_prof in ("19A", "37") else 1.012, dtype=float)
                else:
                    dr_lag = ur_lag * (0.45 * R / np.maximum(va_loc + ua_blend, 0.1 * omega * R))
                    c_lag = np.clip((r_st_m + dr_lag) / np.maximum(r_st_m, 1.0e-4), 0.82, 0.99)
                    contr_ult = 0.55 * c_lag + 0.45 * contr_ult
            else:
                tan_aligned = np.clip((va_loc + 1.65 * ua_self) / np.maximum(vt_loc - 0.65 * ut_self, 1.0e-4), 0.05, 2.20)
                tan_ult = 0.60 * tan_aligned + 0.40 * tan_ult
                if noz_sys is not None:
                    contr_ult = np.full(nr, 0.992 if noz_prof in ("19A", "37") else 1.012, dtype=float)
                else:
                    v_jet_disk = np.maximum(va_loc + ua_self, 0.12 * omega * R)
                    v_jet_ult = np.maximum(va_loc + 1.85 * ua_self, v_jet_disk)
                    xr_s = np.clip((r_st_m / R - geom.hub_ratio) / max(1.0 - geom.hub_ratio, 1.0e-6), 0.0, 1.0)
                    c_raw = np.sqrt(v_jet_disk / v_jet_ult)
                    contr_ult = np.clip(1.0 - (1.0 - c_raw) * (0.35 + 0.65 * (xr_s ** 1.5)), 0.83, 0.985)

    assert mesh is not None
    T_press = float(-Z * loads["f_press_1b"][0])
    T_visc = float(-Z * loads["f_visc_1b"][0])
    T_N = T_press + T_visc

    Q_press = float(Z * eps * loads["m_press_1b"][0])
    Q_visc = float(Z * eps * loads["m_visc_1b"][0])
    Q_Nm = Q_press + Q_visc

    denom_t = max(rho * (n_rps ** 2) * (D ** 4), 1e-12)
    denom_q = max(rho * (n_rps ** 2) * (D ** 5), 1e-12)
    KT = T_N / denom_t
    KT_duct = T_duct_N / denom_t
    KT_total = KT + KT_duct
    KQ = Q_Nm / denom_q

    J = va_disk / max(n_rps * D, 1e-12)
    kt_for_eta = KT_total if noz_sys is not None else KT
    eta_0 = (J / (2.0 * math.pi)) * kt_for_eta / max(KQ, 1e-12) if (KQ > 0 and kt_for_eta > 0 and J > 1.0e-12) else 0.0
    eta_d_bp = float(((max(kt_for_eta, 0.0) / math.pi) ** 1.5) / (2.0 * KQ)) if KQ > 0.0 else 0.0

    dT_dr = Z * loads["t_strip_1b"] / np.maximum(loads["dr_strips"], 1e-9)
    dQ_dr = Z * loads["q_strip_1b"] / np.maximum(loads["dr_strips"], 1e-9)
    vr_strips = np.sqrt(vref_sq[:, 0])
    cl_rad = 2.0 * gamma_w / np.maximum(vr_strips * mesh.chord_strips_m, 1e-9)
    mean_contr = float(np.mean(contr_ult)) if contr_ult is not None else 0.948

    return SteadyBEMSolution(
        mesh=mesh,
        geom=geom,
        cond=cond,
        J=J,
        n_rps=n_rps,
        omega_rad_s=omega,
        T_N=T_N,
        Q_Nm=Q_Nm,
        KT=KT,
        KQ=KQ,
        KQ10=10.0 * KQ,
        eta_0=eta_0,
        KT_pressure=T_press / denom_t,
        KT_viscous=T_visc / denom_t,
        KQ_pressure=Q_press / denom_q,
        KQ_viscous=Q_visc / denom_q,
        Q_spindle_hydro_Nm=float(loads["Q_spindle_hydro_Nm"]),
        phi_body=phi_body,
        sigma_body=sigma_body,
        gamma_wake_m2s=gamma_w,
        cp_blade=loads["cp"],
        v_tan_blade=v_tan_blade,
        panel_forces_blade_cfd=loads["panel_forces_1b"],
        r_over_R=mesh.r_strips_m / R,
        dT_dr_Nm=dT_dr,
        dQ_dr_N=dQ_dr,
        cl_radial=cl_rad,
        kutta_residual_cp=loads["cp"][:, -1] - loads["cp"][:, 0],
        inviscid_kutta_residual_cp=dcp_te,
        kutta_iterations=pk_done,
        T_duct_N=float(T_duct_N),
        KT_duct=float(KT_duct),
        KT_total=float(KT_total),
        slipstream_contraction_ratio=round(mean_contr, 4),
        wake_rollup_iterations=int(rollup_done),
        eta_d_bollard=eta_d_bp,
        wake_alignment_model=wm_norm,
    )


def open_water_curve_bem3d(
    geom: BladeGeometry,
    cond: OperatingCondition,
    J_values: Sequence[float],
    *,
    n_rad: int = 12,
    n_chord_half: int = 16,
    include_hub: bool = True,
) -> Dict[str, Any]:
    """Compute full open-water performance curve ``(J, KT, KQ, 10KQ, eta_0, Q_spindle_hydro_Nm)`` via 3D Morino BEM."""
    rpm = float(cond.shaft_rpm or 600.0)
    n_rps = rpm / 60.0
    D = geom.D_m
    js = np.asarray(J_values, dtype=float).ravel()
    kt_list, kq_list, eta_list, qs_list = [], [], [], []

    for j_val in js:
        c_j = OperatingCondition(
            name=f"OW_J{j_val:.3f}",
            ship_speed_ms=float(j_val) * n_rps * D,
            thrust_req_N=cond.thrust_req_N,
            shaft_rpm=rpm,
            wake_fraction_eff=0.0,
            thrust_deduction=0.0,
            shaft_immersion_m=cond.shaft_immersion_m,
            rho=cond.rho,
            mu=cond.mu,
            p_atm=cond.p_atm,
            p_vapour=cond.p_vapour,
        )
        sol = solve_steady_bem3d(geom, c_j, wake=None, n_rad=n_rad, n_chord_half=n_chord_half, include_hub=include_hub)
        kt_list.append(sol.KT)
        kq_list.append(sol.KQ)
        eta_list.append(sol.eta_0)
        qs_list.append(sol.Q_spindle_hydro_Nm)

    kt_arr = np.array(kt_list, dtype=float)
    kq_arr = np.array(kq_list, dtype=float)
    eta_bp_arr = np.where(kq_arr > 0.0, ((np.maximum(kt_arr, 0.0) / math.pi) ** 1.5) / (2.0 * np.maximum(kq_arr, 1e-12)), 0.0)
    return {
        "J": js,
        "KT": kt_arr,
        "KQ": kq_arr,
        "10KQ": 10.0 * kq_arr,
        "eta_0": np.array(eta_list, dtype=float),
        "eta_d_bollard": eta_bp_arr,
        "Q_spindle_hydro_Nm": np.array(qs_list, dtype=float),
    }


@njit(parallel=True, nogil=True, cache=True)
def _njit_disk_biot_savart_and_source(
    pts: np.ndarray,
    e_start: np.ndarray,
    e_end: np.ndarray,
    e_gam: np.ndarray,
    centers: np.ndarray,
    src_q_key: np.ndarray,
    all_thetas: np.ndarray,
    yp: float,
    zp: float,
    core_sq: float,
) -> np.ndarray:
    """Parallel register-fused Biot-Savart vortex-ring + source disk induction kernel."""
    M = pts.shape[0]
    S = e_start.shape[0]
    N_c = centers.shape[0]
    n_ang = all_thetas.shape[0]
    out = np.zeros((M, 3), dtype=np.float64)

    cos_t = np.empty(n_ang, dtype=np.float64)
    sin_t = np.empty(n_ang, dtype=np.float64)
    is_zero = np.empty(n_ang, dtype=np.bool_)
    for k in range(n_ang):
        th = all_thetas[k]
        if abs(th) < 1.0e-15:
            is_zero[k] = True
            cos_t[k] = 1.0
            sin_t[k] = 0.0
        else:
            is_zero[k] = False
            cos_t[k] = math.cos(th)
            sin_t[k] = math.sin(th)

    for m in prange(M):
        px = pts[m, 0]
        py = pts[m, 1]
        pz = pts[m, 2]
        ux = 0.0
        uy = 0.0
        uz = 0.0
        for k in range(n_ang):
            ct = cos_t[k]
            st = sin_t[k]
            z_ang = is_zero[k]

            for s in range(S):
                sx0, sy0, sz0 = e_start[s, 0], e_start[s, 1], e_start[s, 2]
                tx0, ty0, tz0 = e_end[s, 0], e_end[s, 1], e_end[s, 2]
                if z_ang:
                    sx, sy, sz = sx0, sy0, sz0
                    tx, ty, tz = tx0, ty0, tz0
                else:
                    sdy, sdz = sy0 - yp, sz0 - zp
                    tdy, tdz = ty0 - yp, tz0 - zp
                    sx, sy, sz = sx0, yp + sdy * ct + sdz * st, zp - sdy * st + sdz * ct
                    tx, ty, tz = tx0, yp + tdy * ct + tdz * st, zp - tdy * st + tdz * ct

                r1x, r1y, r1z = px - sx, py - sy, pz - sz
                r2x, r2y, r2z = px - tx, py - ty, pz - tz
                r0x, r0y, r0z = tx - sx, ty - sy, tz - sz

                crx = r1y * r2z - r1z * r2y
                cry = r1z * r2x - r1x * r2z
                crz = r1x * r2y - r1y * r2x
                cr_sq = crx * crx + cry * cry + crz * crz

                n1 = math.sqrt(r1x * r1x + r1y * r1y + r1z * r1z + core_sq)
                n2 = math.sqrt(r2x * r2x + r2y * r2y + r2z * r2z + core_sq)
                inv_n1 = 1.0 / n1
                inv_n2 = 1.0 / n2
                l0_sq = r0x * r0x + r0y * r0y + r0z * r0z

                dot_t = (
                    r0x * (r1x * inv_n1 - r2x * inv_n2)
                    + r0y * (r1y * inv_n1 - r2y * inv_n2)
                    + r0z * (r1z * inv_n1 - r2z * inv_n2)
                )
                denom = cr_sq + core_sq * l0_sq
                if denom < 1.0e-20:
                    denom = 1.0e-20
                coef = (e_gam[s] * dot_t) * _INV_4PI / denom
                ux += coef * crx
                uy += coef * cry
                uz += coef * crz

            for c_i in range(N_c):
                cx0, cy0, cz0 = centers[c_i, 0], centers[c_i, 1], centers[c_i, 2]
                if z_ang:
                    cx, cy, cz = cx0, cy0, cz0
                else:
                    cdy, cdz = cy0 - yp, cz0 - zp
                    cx, cy, cz = cx0, yp + cdy * ct + cdz * st, zp - cdy * st + cdz * ct
                drx, dry, drz = px - cx, py - cy, pz - cz
                r_s2 = drx * drx + dry * dry + drz * drz + core_sq
                inv_r3 = 1.0 / (r_s2 * math.sqrt(r_s2))
                w_src = src_q_key[c_i] * _INV_4PI * inv_r3
                ux += w_src * drx
                uy += w_src * dry
                uz += w_src * drz

        out[m, 0] = ux
        out[m, 1] = uy
        out[m, 2] = uz
    return out


def bem_self_induced_on_disk(
    solution: SteadyBEMSolution,
    r_over_R: np.ndarray,
    theta_rad: np.ndarray,
    *,
    x_offset_m: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Evaluate 3D BEM self-induced velocity ``(u_ind_a, u_ind_t, u_ind_r)`` on polar disk grid ``(n_r, n_t)``
    for Stage 0's Two-Way Coupled RANS-BEM effective wake extraction (``subtract_bem_induction``)."""
    mesh = solution.mesh
    xr = np.asarray(r_over_R, dtype=float).ravel()
    th = np.asarray(theta_rad, dtype=float).ravel()
    XR, TH = np.meshgrid(xr, th, indexing="ij")
    pts = cylindrical_to_cfd(
        np.full_like(XR, float(x_offset_m)), XR * mesh.R_m, TH, disk_center=mesh.disk_center_cfd_m,
    ).reshape(-1, 3)

    all_quads_key = np.vstack([mesh.quads, mesh.wake_quads.reshape(-1, 4, 3)])
    mu_wake = np.repeat(solution.gamma_wake_m2s, mesh.n_wake_stream)
    all_mu_key = np.concatenate([solution.phi_body, mu_wake])

    e_start = np.vstack([all_quads_key[:, m, :] for m in range(4)])
    e_end = np.vstack([all_quads_key[:, (m + 1) % 4, :] for m in range(4)])
    e_gam = np.tile(-all_mu_key, 4)

    n_phase = 12
    core = max(0.035 * mesh.D_m, 1.5 * float(np.median(mesh.diags)))
    dc = mesh.disk_center_cfd_m
    base_thetas = blade_angles(mesh.Z, hand=mesh.hand, theta0=0.0)
    src_q_key = solution.sigma_body * mesh.areas

    if _HAS_NUMBA and threading.current_thread() is threading.main_thread():
        all_thetas = np.concatenate(
            [base_thetas + (2.0 * math.pi * ip) / (mesh.Z * n_phase) for ip in range(n_phase)]
        )
        u_cfd_accum = _njit_disk_biot_savart_and_source(
            np.ascontiguousarray(pts, dtype=np.float64),
            np.ascontiguousarray(e_start, dtype=np.float64),
            np.ascontiguousarray(e_end, dtype=np.float64),
            np.ascontiguousarray(e_gam, dtype=np.float64),
            np.ascontiguousarray(mesh.centers, dtype=np.float64),
            np.ascontiguousarray(src_q_key, dtype=np.float64),
            np.ascontiguousarray(all_thetas, dtype=np.float64),
            float(dc[1]),
            float(dc[2]),
            float(core * core),
        )
    else:
        u_cfd_accum = np.zeros_like(pts)
        for ip in range(n_phase):
            th_shift = (2.0 * math.pi * ip) / (mesh.Z * n_phase)
            for th_b in base_thetas + th_shift:
                s_rot = _rotate_quads_by_angle(e_start, float(th_b), dc)
                t_rot = _rotate_quads_by_angle(e_end, float(th_b), dc)
                r1 = pts[:, None, :] - s_rot[None, :, :]
                r2 = pts[:, None, :] - t_rot[None, :, :]
                r0 = t_rot[None, :, :] - s_rot[None, :, :]
                cr = np.cross(r1, r2)
                cr_sq = np.einsum("msd,msd->ms", cr, cr)
                n1 = np.sqrt(np.einsum("msd,msd->ms", r1, r1) + core ** 2)
                n2 = np.sqrt(np.einsum("msd,msd->ms", r2, r2) + core ** 2)
                l0_sq = np.einsum("msd,msd->ms", r0, r0)
                dot_t = np.einsum("msd,msd->ms", r0, r1 / n1[..., None] - r2 / n2[..., None])
                coef = (e_gam[None, :] * dot_t) / (4.0 * math.pi * np.maximum(cr_sq + (core ** 2) * l0_sq, 1e-20))
                u_cfd_accum += np.einsum("ms,msd->md", coef, cr)

                c_rot = _rotate_quads_by_angle(mesh.centers, float(th_b), dc)
                dr_s = pts[:, None, :] - c_rot[None, :, :]
                r_s3 = (np.einsum("mnd,mnd->mn", dr_s, dr_s) + core ** 2) ** 1.5
                u_cfd_accum += np.einsum("mn,mnd->md", src_q_key[None, :] / (4.0 * math.pi * r_s3), dr_s)

    u_cfd = (u_cfd_accum / float(n_phase)).reshape(XR.shape + (3,))
    ua, ur, ut = velocity_cfd_to_propeller(u_cfd[..., 0], u_cfd[..., 1], u_cfd[..., 2], TH, hand=mesh.hand)
    return {
        "r_over_R": xr,
        "theta_rad": th,
        "u_ind_a": ua,
        "u_ind_t": ut,
        "u_ind_r": ur,
    }


def _estimate_sheet_cavitation_on_blade(
    mesh: BEMMesh3D,
    cond: OperatingCondition,
    cp_blade: np.ndarray,
    v_inflow_blade: np.ndarray,
    blade_theta_rad: float,
) -> Dict[str, Any]:
    """Evaluate unsteady sheet cavity extent, thickness ``h_cav(i_r, j_w)``, and volume ``V_cavity_m3`` on key blade."""
    nr = mesh.n_rad
    nw = 2 * mesh.n_chord_half
    nch = mesh.n_chord_half
    nb = mesh.n_blade_panels
    rho = float(cond.rho)
    g_acc = 9.80665
    dc = mesh.disk_center_cfd_m

    centers = _rotate_quads_by_angle(mesh.centers[:nb].reshape(nr, nw, 3), blade_theta_rad, dc)
    dz_above_shaft = centers[:, :, 2] - dc[2]
    local_depth = np.maximum(0.15, float(cond.shaft_immersion_m) - float(cond.wave_trough_m) - dz_above_shaft)
    p_static = float(cond.p_atm) + rho * g_acc * local_depth

    vin_sq = np.einsum("ijd,ijd->ij", v_inflow_blade.reshape(nr, nw, 3), v_inflow_blade.reshape(nr, nw, 3))
    v_ref_sq = np.maximum(np.mean(vin_sq, axis=1, keepdims=True), 1e-6)
    sigma_loc = (p_static - float(cond.p_vapour)) / (0.5 * rho * v_ref_sq)

    suction_excess = np.maximum(-cp_blade - sigma_loc, 0.0)
    areas = mesh.areas[:nb].reshape(nr, nw)
    blade_area_1b = float(areas.sum() * 0.5)

    h_cav = np.zeros((nr, nw), dtype=float)
    xi_c = mesh.xi_wrap_centers

    for side_slice in (slice(nch, nw), slice(nch - 1, None, -1)):
        exc_s = suction_excess[:, side_slice]
        sig_s = np.maximum(sigma_loc[:, side_slice], 0.05)
        xi_s = xi_c[side_slice]
        ds_s = np.abs(np.diff(xi_s, prepend=0.0))[None, :] * mesh.chord_strips_m[:, None]
        dh = 0.42 * (exc_s / np.sqrt(1.0 + sig_s)) * ds_s
        h_raw = np.cumsum(dh, axis=1)
        active = exc_s > 1e-5
        has_cav = np.any(active, axis=1)
        for ir in range(nr):
            if not has_cav[ir]:
                h_raw[ir, :] = 0.0
                continue
            last_idx = int(np.max(np.nonzero(active[ir])[0]))
            l_cav = float(xi_s[last_idx])
            l_close = min(1.0, max(1.22 * l_cav, l_cav + 0.06))
            envelope = np.clip(1.0 - np.maximum(xi_s - 0.55 * l_cav, 0.0) / max(l_close - 0.55 * l_cav, 0.05), 0.0, 1.0)
            h_raw[ir, :] = np.minimum(h_raw[ir, :] * np.sqrt(envelope), 0.065 * mesh.chord_strips_m[ir])
        h_cav[:, side_slice] = h_raw

    vol_m3 = float(np.sum(h_cav * areas))
    back_cav_area = float(np.sum(areas[:, nch:][h_cav[:, nch:] > 1e-6]))
    face_cav_area = float(np.sum(areas[:, :nch][h_cav[:, :nch] > 1e-6]))
    if vol_m3 > 1e-12:
        w_vol = (h_cav * areas).ravel()
        cav_center = np.average(centers.reshape(-1, 3), axis=0, weights=w_vol)
    else:
        ir_85 = int(np.argmin(np.abs(mesh.r_strips_m / mesh.R_m - 0.85)))
        cav_center = centers[ir_85, nch].copy()

    return {
        "V_cavity_m3": vol_m3,
        "back_cav_area_pct": 100.0 * back_cav_area / max(blade_area_1b, 1e-12),
        "face_cav_area_pct": 100.0 * face_cav_area / max(blade_area_1b, 1e-12),
        "cavity_center_cfd": cav_center,
        "h_cav_max_m": float(np.max(h_cav)),
        "sigma_min": float(np.min(sigma_loc)),
    }


def solve_unsteady_bem3d(
    geom: BladeGeometry,
    cond: OperatingCondition,
    wake: WakeField3D,
    *,
    n_time_steps: int = 36,
    n_rad: int = 10,
    n_chord_half: int = 12,
    include_hub: bool = False,
    n_revolutions: int = 2,
    roughness_kp_m: float = 5.0e-6,
) -> Dict[str, Any]:
    """Time-domain unsteady 3D Internal-Dirichlet Morino BEM in spatially non-uniform 3-component ``WakeField3D``."""
    nt = max(int(n_time_steps), 12)
    dtheta = 2.0 * math.pi / float(nt)
    dtheta_deg = 360.0 / float(nt)
    rpm = float(cond.shaft_rpm or 120.0)
    n_rps = rpm / 60.0
    omega = 2.0 * math.pi * n_rps
    dt = dtheta / max(omega, 1e-9)
    Z = geom.Z
    eps = hand_sign(geom.hand)
    R = geom.R_m
    dc = np.asarray(geom.disk_center_cfd_m, dtype=float)

    _, r_probe = _blade_radii(geom, n_rad)
    tan_ult = _estimate_wake_pitch_tan(geom, cond, wake, r_probe)
    mesh = build_bem_mesh(
        geom, n_rad=n_rad, n_chord_half=n_chord_half, include_hub=include_hub,
        wake_pitch_tan_ult=tan_ult, n_wake_turns=1.5, wake_dtheta_deg=dtheta_deg,
    )

    blocks = _assemble_blade_blocks(mesh, include_all_wake_columns=True)
    A_blocks = blocks["A_blocks"]
    S_blocks = blocks["S_blocks"]
    W_blocks = blocks["W_blocks"]

    N = len(mesh.centers)
    nr = mesh.n_rad
    nw = 2 * mesh.n_chord_half
    nws = mesh.n_wake_stream
    idx_lo_te = np.arange(nr) * nw
    idx_up_te = np.arange(nr) * nw + (nw - 1)

    L_blocks = A_blocks.copy()
    for k in range(Z):
        w0_k = W_blocks[k, :, :, 0]                         # (N, nr)
        L_blocks[k][:, idx_up_te] -= w0_k
        L_blocks[k][:, idx_lo_te] += w0_k

    k_idx = np.arange(Z, dtype=float)
    n_unique_modes = Z // 2 + 1
    lu_modes: List[Any] = []
    mode_is_real: List[bool] = []
    S_modes: List[np.ndarray] = []
    W_hist_modes_flat: List[Optional[np.ndarray]] = []

    for m in range(n_unique_modes):
        is_real_m = (m == 0) or (Z % 2 == 0 and m == Z // 2)
        mode_is_real.append(is_real_m)
        if is_real_m:
            sign_vec = np.ones(Z, dtype=float) if m == 0 else ((-1.0) ** k_idx)
            L_m = np.tensordot(sign_vec, L_blocks, axes=(0, 0))
            S_m = np.tensordot(sign_vec, S_blocks, axes=(0, 0))
            W_m = np.ascontiguousarray(np.tensordot(sign_vec, W_blocks[:, :, :, 1:], axes=(0, 0)).reshape(N, -1)) if nws > 1 else None
        else:
            phase = np.exp(+1j * 2.0 * math.pi * m * k_idx / float(Z))
            L_m = np.tensordot(phase, L_blocks, axes=(0, 0))
            S_m = np.tensordot(phase, S_blocks, axes=(0, 0))
            W_m = np.ascontiguousarray(np.tensordot(phase, W_blocks[:, :, :, 1:], axes=(0, 0)).reshape(N, -1)) if nws > 1 else None
        lu_modes.append(linalg.lu_factor(L_m))
        S_modes.append(S_m)
        W_hist_modes_flat.append(W_m)

    v_mean = _relative_inflow_velocity(
        mesh.centers, cond, omega, geom.hand, dc, wake=wake, R_m=R, steady_circumferential_mean=True,
    )
    vn_mean = np.einsum("nd,nd->n", v_mean, mesh.normals)
    w_sum_0 = W_blocks.sum(axis=(0, 3))
    sol_init = linalg.lu_solve(lu_modes[0], np.column_stack([S_modes[0] @ vn_mean, w_sum_0]))
    phi0_init, mw_init = sol_init[:, 0], sol_init[:, 1:]
    gam_init = linalg.solve(np.eye(nr) - (mw_init[idx_up_te] - mw_init[idx_lo_te]), phi0_init[idx_up_te] - phi0_init[idx_lo_te])

    gamma_wake_hist = np.repeat(gam_init[None, :, None], Z, axis=0)
    gamma_wake_hist = np.repeat(gamma_wake_hist, nws, axis=2)

    base_blade_thetas = blade_angles(Z, hand=geom.hand, theta0=0.0)
    nb = mesh.n_blade_panels

    theta_steps = np.arange(nt, dtype=float) * dtheta
    phi_last_rev = np.zeros((nt, Z, N), dtype=float)
    vin_last_rev = np.zeros((nt, Z, nb, 3), dtype=float)
    gamma_key_rev = np.zeros((nt, nr), dtype=float)

    total_steps = max(int(n_revolutions), 2) * nt
    rec_start = total_steps - nt

    for step in range(total_steps):
        th_rot = eps * (step * dtheta)
        if step > 0 and nws > 1:
            gamma_wake_hist[:, :, 1:] = gamma_wake_hist[:, :, :-1]

        vn_blades = np.zeros((Z, N), dtype=float)
        vin_blades_b = np.zeros((Z, nb, 3), dtype=float)
        for b in range(Z):
            th_b = float(th_rot + base_blade_thetas[b])
            pts_b = _rotate_quads_by_angle(mesh.centers, th_b, dc)
            nrm_b = _rotate_quads_by_angle(mesh.normals + dc, th_b, dc) - dc
            vin_inertial = _relative_inflow_velocity(pts_b, cond, omega, geom.hand, dc, wake=wake, R_m=R, steady_circumferential_mean=False)
            vn_blades[b] = np.einsum("nd,nd->n", vin_inertial, nrm_b)
            vin_blades_b[b] = _rotate_quads_by_angle(vin_inertial[:nb] + dc, -th_b, dc) - dc

        vn_hat = np.fft.rfft(vn_blades, axis=0)
        gh_hat = np.fft.rfft(gamma_wake_hist[:, :, 1:], axis=0) if nws > 1 else None

        phi_rhat = np.zeros((n_unique_modes, N), dtype=complex)
        for m in range(n_unique_modes):
            W_m = W_hist_modes_flat[m]
            if mode_is_real[m]:
                rhs_r = S_modes[m] @ vn_hat[m].real
                if W_m is not None and gh_hat is not None:
                    rhs_r = rhs_r + W_m @ gh_hat[m].real.ravel()
                phi_rhat[m] = linalg.lu_solve(lu_modes[m], rhs_r)
            else:
                rhs_m = S_modes[m] @ vn_hat[m]
                if W_m is not None and gh_hat is not None:
                    rhs_m = rhs_m + W_m @ gh_hat[m].ravel()
                phi_rhat[m] = linalg.lu_solve(lu_modes[m], rhs_m)

        phi_cur = np.fft.irfft(phi_rhat, n=Z, axis=0)
        gamma_wake_hist[:, :, 0] = phi_cur[:, idx_up_te] - phi_cur[:, idx_lo_te]

        if step >= rec_start:
            it_rev = step - rec_start
            phi_last_rev[it_rev] = phi_cur
            vin_last_rev[it_rev] = vin_blades_b
            gamma_key_rev[it_rev] = gamma_wake_hist[0, :, 0]

    dphi_dt_rev = (np.roll(phi_last_rev, -1, axis=0) - np.roll(phi_last_rev, 1, axis=0)) / (2.0 * dt)

    forces_shaft = np.zeros((nt, 3), dtype=float)
    moments_shaft = np.zeros((nt, 3), dtype=float)
    cp_key_theta = np.zeros((nt, nr, nw), dtype=float)
    f_key_theta = np.zeros((nt, 3), dtype=float)
    f_strips_key_theta = np.zeros((nt, nr, 3), dtype=float)
    q_spindle_key = np.zeros(nt, dtype=float)
    v_cav_theta = np.zeros(nt, dtype=float)
    back_cav_pct_theta = np.zeros(nt, dtype=float)
    face_cav_pct_theta = np.zeros(nt, dtype=float)
    cav_centers_key = np.zeros((nt, 3), dtype=float)

    for it_rev in range(nt):
        th_rot = eps * theta_steps[it_rev]
        for b in range(Z):
            th_b = float(th_rot + base_blade_thetas[b])
            vin_b = vin_last_rev[it_rev, b]
            phi_b = phi_last_rev[it_rev, b, :nb]
            dpdt_b = dphi_dt_rev[it_rev, b, :nb]
            vtan_b = _surface_tangential_velocity(mesh, phi_b, vin_b)
            ld = _integrate_blade_loads(
                mesh, geom, cond, vin_b, vtan_b,
                dphi_dt_blade=dpdt_b, roughness_kp_m=roughness_kp_m, blade_theta_rad=th_b,
            )
            forces_shaft[it_rev] += ld["f_tot_1b"]
            moments_shaft[it_rev] += ld["m_tot_1b"]

            if b == 0:
                cp_key_theta[it_rev] = ld["cp"]
                f_key_theta[it_rev] = ld["f_tot_1b"]
                f_strips_key_theta[it_rev] = ld["panel_forces_1b"].reshape(nr, nw, 3).sum(axis=1)
                q_spindle_key[it_rev] = ld["Q_spindle_hydro_Nm"]
                cav = _estimate_sheet_cavitation_on_blade(mesh, cond, ld["cp"], vin_b, blade_theta_rad=th_b)
                v_cav_theta[it_rev] = cav["V_cavity_m3"]
                back_cav_pct_theta[it_rev] = cav["back_cav_area_pct"]
                face_cav_pct_theta[it_rev] = cav["face_cav_area_pct"]
                cav_centers_key[it_rev] = cav["cavity_center_cfd"]

    T_theta = -forces_shaft[:, 0]
    Q_theta = eps * moments_shaft[:, 0]
    Fx, Fy, Fz = forces_shaft[:, 0], forces_shaft[:, 1], forces_shaft[:, 2]
    Mx, My, Mz = moments_shaft[:, 0], moments_shaft[:, 1], moments_shaft[:, 2]

    def _bpf_harmonics(sig: np.ndarray) -> Dict[str, float]:
        spec_fft = np.fft.rfft(sig) / float(nt)
        out_h: Dict[str, float] = {"mean": float(np.mean(sig)), "min": float(np.min(sig)), "max": float(np.max(sig))}
        for m_bpf in (1, 2, 3):
            k_ord = m_bpf * Z
            amp = 2.0 * float(np.abs(spec_fft[k_ord])) if k_ord < len(spec_fft) else 0.0
            out_h[f"{m_bpf}BPF_amp"] = amp
        return out_h

    rho = float(cond.rho)
    D = geom.D_m
    denom_t_u = max(rho * (n_rps ** 2) * (D ** 4), 1e-12)
    denom_q_u = max(rho * (n_rps ** 2) * (D ** 5), 1e-12)
    T_mean = float(np.mean(T_theta))
    Q_mean = float(np.mean(Q_theta))
    KT_mean = T_mean / denom_t_u
    KQ_mean = Q_mean / denom_q_u
    harm_T = _bpf_harmonics(T_theta)
    harm_Q = _bpf_harmonics(Q_theta)
    T_1blade_theta = -f_key_theta[:, 0]
    T_1blade_mean = float(np.mean(T_1blade_theta))
    T_1blade_alt = 0.5 * float(np.max(T_1blade_theta) - np.min(T_1blade_theta))
    T_1blade_alt_ratio = T_1blade_alt / max(abs(T_1blade_mean), 1.0)

    return {
        "n_time_steps": nt,
        "theta_rad": theta_steps,
        "bpf_hz": float(Z) * n_rps,
        "T_mean_N": T_mean,
        "Q_mean_Nm": Q_mean,
        "KT_mean": KT_mean,
        "KQ_mean": KQ_mean,
        "10KQ_mean": 10.0 * KQ_mean,
        "KT_amp_1BPF": float(harm_T["1BPF_amp"]) / denom_t_u,
        "KQ_amp_1BPF": float(harm_Q["1BPF_amp"]) / denom_q_u,
        "T_1blade_theta_N": T_1blade_theta,
        "T_1blade_mean_N": T_1blade_mean,
        "T_1blade_alt_N": T_1blade_alt,
        "T_1blade_alt_ratio": T_1blade_alt_ratio,
        "T_theta_N": T_theta,
        "Q_theta_Nm": Q_theta,
        "Fx_N": Fx,
        "Fy_N": Fy,
        "Fz_N": Fz,
        "Mx_Nm": Mx,
        "My_Nm": My,
        "Mz_Nm": Mz,
        "harmonics": {
            "T_N": harm_T,
            "Q_Nm": harm_Q,
            "Fx_N": _bpf_harmonics(Fx),
            "Fy_N": _bpf_harmonics(Fy),
            "Fz_N": _bpf_harmonics(Fz),
            "Mx_Nm": _bpf_harmonics(Mx),
            "My_Nm": _bpf_harmonics(My),
            "Mz_Nm": _bpf_harmonics(Mz),
        },
        "Q_spindle_hydro_theta_Nm": q_spindle_key,
        "Q_spindle_hydro_stats_Nm": {
            "mean": float(np.mean(q_spindle_key)),
            "min": float(np.min(q_spindle_key)),
            "max": float(np.max(q_spindle_key)),
        },
        "V_cavity_m3": v_cav_theta,
        "V_cavity_max_m3": float(np.max(v_cav_theta)),
        "back_cavitation_area_pct_theta": back_cav_pct_theta,
        "back_cavitation_max_pct": float(np.max(back_cav_pct_theta)),
        "face_cavitation_area_pct_theta": face_cav_pct_theta,
        "face_cavitation_max_pct": float(np.max(face_cav_pct_theta)),
        "cavity_centers_key_cfd": cav_centers_key,
        "key_blade_force_theta_cfd": f_key_theta,
        "key_blade_strip_forces_theta_cfd": f_strips_key_theta,
        "key_blade_r_strips_m": mesh.r_strips_m.copy(),
        "gamma_key_theta_m2s": gamma_key_rev,
        "cp_key_theta": cp_key_theta,
        "r_over_R": mesh.r_strips_m / R,
    }
