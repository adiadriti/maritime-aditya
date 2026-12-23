"""
hub.py — General axisymmetric hub meridian profile r_h(x) and modular FPP / CPP HubAssembly protocols.

Decouples the solid hub geometry from constant scalar ``r_hub`` assumptions so:
1. FPP uses ``MonoblocConicalHub`` (ISO 1:15 or 1:20 tapered bossing + streamlined elliptic nose cap + compound root fillets).
2. Next-stage CPP plugs straight into ``SphericalServoHub`` (spherical central barrel zone around the spindle axis,
   circular ``BladePalmFlange`` overhang guard, and inter-blade astern pitch-reversal collision envelope).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .spec import BladeGeometry, PropulsorKind, SpindleAxisSpec

HUB_SHAPE_OPTIONS: Tuple[str, ...] = (
    "cylindrical",
    "conical_tapered",
    "spherical_barrel_cpp",
    "flared_pod",
    "pumpjet_flow_guide",
)

BOSS_CAP_SHAPE_OPTIONS: Tuple[str, ...] = (
    "ogive_dome",
    "conical_naval",
    "truncated_vortex_damping",
    "costa_bulb",
    "pbcf_finned",
)


def normalize_hub_shape(hub_shape: Optional[str], default: str = "conical_tapered") -> str:
    raw = str(hub_shape or "").strip().lower()
    return raw if raw in HUB_SHAPE_OPTIONS else default


def normalize_boss_cap_shape(boss_cap_shape: Optional[str], default: str = "ogive_dome") -> str:
    raw = str(boss_cap_shape or "").strip().lower()
    return raw if raw in BOSS_CAP_SHAPE_OPTIONS else default


@dataclass
class HubProfile:
    """Axisymmetric meridian profile r_h(x) in local shaft coordinates (x = 0 at propeller plane, +x aft)."""

    x_m: np.ndarray
    r_m: np.ndarray
    bore_radius_m: float = 0.0
    taper_slope: float = 1.0 / 15.0  # ISO 3715 standard 1:15 shaft taper
    kind: str = PropulsorKind.FPP.value
    hub_shape: str = "conical_tapered"
    boss_cap_shape: str = "ogive_dome"
    cap_junction_index: Optional[int] = None
    cap_junction_x_m: Optional[float] = None
    recessed_palm_islands: bool = False

    def __post_init__(self) -> None:
        self.x_m = np.asarray(self.x_m, dtype=float).ravel()
        self.r_m = np.asarray(self.r_m, dtype=float).ravel()
        order = np.argsort(self.x_m)
        self.x_m = self.x_m[order]
        self.r_m = np.maximum(self.r_m[order], 0.0)

    def r_at(self, x_local: np.ndarray | float) -> np.ndarray | float:
        xq = np.asarray(x_local, dtype=float)
        rq = np.interp(xq, self.x_m, self.r_m, left=float(self.r_m[0]), right=float(self.r_m[-1]))
        return float(rq) if np.ndim(x_local) == 0 else rq

    def dr_dx(self, x_local: np.ndarray | float) -> np.ndarray | float:
        grad = np.gradient(self.r_m, self.x_m)
        xq = np.asarray(x_local, dtype=float)
        gq = np.interp(xq, self.x_m, grad, left=0.0, right=0.0)
        return float(gq) if np.ndim(x_local) == 0 else gq

    def surface_normal_cfd(self, x_local: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Outward unit normal on the axisymmetric hub surface at (x_local, theta)."""
        xl, th = np.broadcast_arrays(np.asarray(x_local, dtype=float), np.asarray(theta, dtype=float))
        slope = self.dr_dx(xl)
        nx = -slope
        nr = np.ones_like(xl)
        mag = np.hypot(nx, nr)
        nx /= np.maximum(mag, 1e-15)
        nr /= np.maximum(mag, 1e-15)
        return np.stack([nx, nr * np.sin(th), nr * np.cos(th)], axis=-1)


def build_monobloc_fpp_hub(
    D_m: float,
    hub_ratio: float = 0.18,
    root_chord_axial_m: Optional[float] = None,
    with_nose_cap: bool = True,
    pbcf_enabled: bool = False,
    n_pts: int = 65,
) -> HubProfile:
    """Standard FPP tapered cylindrical-conical bossing with compact streamlined or PBCF-compatible aft fairing cap.

    Scales axial bossing & cap length relative to ``r_hub`` so slender hubs (``hub_ratio = 0.14..0.22``) never
    extrude into an oversized torpedo cone (total axial length strictly ``<= 2.45 * r_hub`` across all hub ratios).
    """
    R = 0.5 * float(D_m)
    r_h0 = max(float(hub_ratio) * R, 1.0e-5)
    has_explicit_root_ax = root_chord_axial_m is not None and float(root_chord_axial_m) > 0.0
    c_ax_ref = float(root_chord_axial_m) if has_explicit_root_ax else (1.25 * r_h0)
    L_boss = float(np.clip(1.08 * c_ax_ref, 1.12 * r_h0, 1.60 * r_h0))
    if has_explicit_root_ax and 1.12 * c_ax_ref > L_boss:
        L_boss = 1.12 * c_ax_ref
    x_fwd = -0.50 * L_boss
    x_aft_boss = +0.50 * L_boss
    # Slight aftward taper (larger forward where hull shaft exits stern tube, tapering aft toward cap, exact r_h0 at x=0)
    cone_slope = -0.04
    r_aft = max(0.78 * r_h0, r_h0 + cone_slope * x_aft_boss)
    xs_boss = np.linspace(x_fwd, x_aft_boss, n_pts // 2, endpoint=False)
    rs_boss = r_h0 + cone_slope * xs_boss
    if with_nose_cap:
        if pbcf_enabled:
            L_cap = 0.72 * r_aft
            u = np.linspace(0.0, 1.0, n_pts - len(xs_boss))
            xs_cap = x_aft_boss + L_cap * u
            r_end = 0.22 * r_h0
            rs_cap = r_aft + (cone_slope * L_cap) * u * (1.0 - u) + (r_end - r_aft) * (u ** 1.45)
            rs_cap = np.clip(rs_cap, r_end, r_aft)
        else:
            L_cap = 0.80 * r_aft
            u = np.linspace(0.0, 1.0, n_pts - len(xs_boss))
            xs_cap = x_aft_boss + L_cap * u
            # Smooth compact ogival-elliptic boss cap closing to small finite tip radius (avoids CAD degeneracy)
            rs_cap = np.maximum(0.06 * r_h0, r_aft * np.sqrt(np.clip(1.0 - 0.996 * (u ** 1.85), 0.0, 1.0)))
        xs = np.concatenate([xs_boss, xs_cap])
        rs = np.concatenate([rs_boss, rs_cap])
    else:
        xs = np.append(xs_boss, x_aft_boss)
        rs = np.append(rs_boss, r_aft)
    return HubProfile(x_m=xs, r_m=rs, bore_radius_m=0.48 * r_h0, kind=PropulsorKind.FPP.value)


def build_spherical_cpp_hub(
    D_m: float,
    hub_ratio: float = 0.27,
    spindle: Optional[SpindleAxisSpec] = None,
    n_pts: int = 81,
) -> HubProfile:
    """CPP spherical-barrel servo hub profile with compact naval/commercial truncated vortex-suppressing aft cap."""
    R = 0.5 * float(D_m)
    r_sphere = float(hub_ratio) * R
    x_s = float(spindle.x_spindle_m) if spindle is not None else 0.0
    # Spherical palm barrel zone spans |x - x_s| <= 0.58 * r_sphere so circular blade palm sits flush on sphere
    half_sphere_x = 0.58 * r_sphere
    r_edge = math.sqrt(max(r_sphere ** 2 - half_sphere_x ** 2, 1e-9))
    x_fwd = x_s - 0.92 * r_sphere
    x_aft_end = x_s + 1.18 * r_sphere

    xs_f = np.linspace(x_fwd, x_s - half_sphere_x, n_pts // 4, endpoint=False)
    # Gentle forward stern-tube bossing flare into the spherical barrel shoulder
    u_f = (xs_f - x_fwd) / max((x_s - half_sphere_x) - x_fwd, 1e-9)
    rs_f = r_edge * (0.97 + 0.03 * u_f)

    xs_mid = np.linspace(x_s - half_sphere_x, x_s + half_sphere_x, n_pts // 2, endpoint=False)
    rs_mid = np.sqrt(np.maximum(r_sphere ** 2 - (xs_mid - x_s) ** 2, 1e-9))

    u = np.linspace(0.0, 1.0, n_pts - len(xs_f) - len(xs_mid))
    xs_cap = (x_s + half_sphere_x) + (x_aft_end - (x_s + half_sphere_x)) * u
    # Truncated conical-ogival aft hub cap (Kamewa / PBCF hub-vortex-suppressing profile ending at 0.26 * r_sphere)
    slope_edge = -half_sphere_x / max(r_edge, 1e-6)
    r_end = 0.26 * r_sphere
    L_cap = max(x_aft_end - (x_s + half_sphere_x), 1e-6)
    # C^1 tangent match to sphere at u=0 transitioning smoothly to truncated cap face r_end at u=1
    rs_cap = r_edge + (slope_edge * L_cap) * u * (1.0 - u) + (r_end - r_edge) * (u ** 1.35)
    rs_cap = np.clip(rs_cap, r_end, r_edge)

    return HubProfile(
        x_m=np.concatenate([xs_f, xs_mid, xs_cap]),
        r_m=np.concatenate([rs_f, rs_mid, rs_cap]),
        bore_radius_m=0.42 * r_sphere,
        kind=PropulsorKind.CPP.value,
        hub_shape="spherical_barrel_cpp",
        boss_cap_shape="truncated_vortex_damping",
        cap_junction_index=len(xs_f) + len(xs_mid),
        cap_junction_x_m=float(x_s + half_sphere_x),
        recessed_palm_islands=True,
    )


def build_parametric_hub_profile(
    D_m: float,
    hub_ratio: float = 0.18,
    *,
    hub_shape: str = "conical_tapered",
    boss_cap_shape: str = "ogive_dome",
    root_chord_axial_m: Optional[float] = None,
    spindle: Optional[SpindleAxisSpec] = None,
    Z: int = 5,
    with_nose_cap: bool = True,
    n_pts: int = 81,
) -> HubProfile:
    """Generate any of the 5 parametric Hub Shapes paired independently with any of the 5 Boss / Fairwater Cap Shapes,
    with analytical G0 (zero radial step) and G1 (slope continuity) tangency at the aft hub-to-cap junction.

    Hub Shapes (`hub_shape`):
      - `cylindrical`: Constant-radius cylindrical bossing (`r(x) == r_hub`).
      - `conical_tapered`: ISO 3715 / FPP shaft-tapered bossing (`dr/dx < 0`, `r(0) == r_hub`).
      - `spherical_barrel_cpp`: Spherical/barrel-cheeked CPP servo hub (`x^2 + r^2 == r_sphere^2`) with recessed palm islands.
      - `flared_pod`: Azimuth thruster / podded propulsor flared gondola-transition hub (`r_fwd > 1.08 * r_hub`, `r(0) == r_hub`).
      - `pumpjet_flow_guide`: Contoured shrouded pump-jet meridional contracting-annulus stator flow-guide hub.

    Boss / Fairwater Cap Shapes (`boss_cap_shape`):
      - `ogive_dome`: Streamlined cosine-clustered hemispherical / ogive dome.
      - `conical_naval`: Extended linear-taper naval fairwater cone (`total_span > 1.8 * r_hub`).
      - `truncated_vortex_damping`: Kamewa/naval bluff-base truncated vortex-breakdown cap (`r_end >= 0.18 * r_hub`).
      - `costa_bulb`: Hub-mounted Costa propulsion bulb with smooth waist-to-bulb positive swell and teardrop tail.
      - `pbcf_finned`: PBCF hub-vortex-suppressing fairing cap configured for `Z` clocked energy-saving boss-cap fins.
    """
    _ = Z
    h_shape = normalize_hub_shape(hub_shape)
    c_shape = normalize_boss_cap_shape(boss_cap_shape)

    R = 0.5 * max(float(D_m), 1.0e-3)
    r_h0 = max(float(hub_ratio) * R, 1.0e-5)
    x_s = float(spindle.x_spindle_m) if spindle is not None else 0.0
    has_explicit_root_ax = root_chord_axial_m is not None and float(root_chord_axial_m) > 0.0
    c_ax_ref = float(root_chord_axial_m) if has_explicit_root_ax else (1.24 * r_h0)

    n_total = max(int(n_pts), 65)
    n_boss = max(int(round(0.52 * n_total)), 33)
    n_cap = max(n_total - n_boss + 1, 36)

    kind_out = PropulsorKind.CPP.value if h_shape == "spherical_barrel_cpp" else PropulsorKind.FPP.value
    recessed_islands = bool(h_shape == "spherical_barrel_cpp")

    # ------------------------------------------------------------------
    # 1. Parametric Hub Barrel [x_fwd, x_aft] (strictly increasing x)
    # ------------------------------------------------------------------
    if h_shape == "cylindrical":
        L_boss = float(np.clip(1.06 * c_ax_ref, 1.16 * r_h0, 1.40 * r_h0))
        x_fwd, x_aft = -0.50 * L_boss, +0.50 * L_boss
        xs_boss = np.linspace(x_fwd, x_aft, n_boss, dtype=np.float64)
        rs_boss = np.full_like(xs_boss, r_h0)
        r_aft = r_h0
        slope_aft = 0.0
    elif h_shape == "conical_tapered":
        L_boss = float(np.clip(1.08 * c_ax_ref, 1.12 * r_h0, 1.48 * r_h0))
        x_fwd, x_aft = -0.50 * L_boss, +0.50 * L_boss
        cone_slope = -0.04
        xs_boss = np.linspace(x_fwd, x_aft, n_boss, dtype=np.float64)
        rs_boss = np.maximum(0.76 * r_h0, r_h0 + cone_slope * xs_boss)
        r_aft = float(rs_boss[-1])
        slope_aft = cone_slope
    elif h_shape == "spherical_barrel_cpp":
        half_sph = 0.56 * r_h0
        r_edge = math.sqrt(max(r_h0 * r_h0 - half_sph * half_sph, 1.0e-9))
        slope_fwd_edge = +half_sph / max(r_edge, 1.0e-6)
        x_fwd = x_s - 0.88 * r_h0
        L_fwd = max((x_s - half_sph) - x_fwd, 1.0e-6)
        n_f = max(n_boss // 3, 12)
        n_m = max(n_boss - n_f, 25)
        uf = np.linspace(0.0, 1.0, n_f, endpoint=False, dtype=np.float64)
        xs_f = x_fwd + L_fwd * uf
        r_fwd0 = 0.94 * r_edge
        m_f0 = 0.08 * L_fwd
        m_f1 = slope_fwd_edge * L_fwd
        h00_f = 2.0 * (uf ** 3) - 3.0 * (uf ** 2) + 1.0
        h10_f = (uf ** 3) - 2.0 * (uf ** 2) + uf
        h01_f = -2.0 * (uf ** 3) + 3.0 * (uf ** 2)
        h11_f = (uf ** 3) - (uf ** 2)
        rs_f = h00_f * r_fwd0 + h10_f * m_f0 + h01_f * r_edge + h11_f * m_f1

        xs_mid = np.linspace(x_s - half_sph, x_s + half_sph, n_m, dtype=np.float64)
        rs_mid = np.sqrt(np.maximum(r_h0 * r_h0 - (xs_mid - x_s) ** 2, 1.0e-9))

        xs_boss = np.concatenate([xs_f, xs_mid])
        rs_boss = np.concatenate([rs_f, rs_mid])
        x_aft = float(xs_boss[-1])
        r_aft = float(rs_boss[-1])
        slope_aft = -half_sph / max(r_edge, 1.0e-6)
    elif h_shape == "flared_pod":
        x_fwd, x_aft = -0.70 * r_h0, +0.55 * r_h0
        xs_boss = np.linspace(x_fwd, x_aft, n_boss, dtype=np.float64)
        xi = xs_boss / max(r_h0, 1.0e-9)
        # Flared pod gondola shoulder (1.160 * r_hub at x_fwd > 1.08 * r_hub, exact 1.000 * r_hub at x=0)
        rs_boss = r_h0 * (1.00 - 0.145 * xi + 0.120 * (xi ** 2))
        r_aft = float(rs_boss[-1])
        slope_aft = float(-0.145 + 0.240 * (x_aft / max(r_h0, 1.0e-9)))
    else:  # "pumpjet_flow_guide"
        x_fwd, x_aft = -0.72 * r_h0, +0.66 * r_h0
        xs_boss = np.linspace(x_fwd, x_aft, n_boss, dtype=np.float64)
        xi = xs_boss / max(r_h0, 1.0e-9)
        # Meridional contracting-annulus pump-jet stator flow-guide contour (exact r_hub at x=0, elevated aft guide)
        rs_boss = r_h0 * (1.00 + 0.22 * xi - 0.18 * (xi ** 2) - 0.04 * (xi ** 3))
        r_aft = float(rs_boss[-1])
        xi_aft = x_aft / max(r_h0, 1.0e-9)
        slope_aft = float(0.22 - 0.36 * xi_aft - 0.12 * (xi_aft ** 2))

    if not with_nose_cap:
        return HubProfile(
            x_m=xs_boss,
            r_m=rs_boss,
            bore_radius_m=(0.42 if recessed_islands else 0.48) * r_h0,
            kind=kind_out,
            hub_shape=h_shape,
            boss_cap_shape=c_shape,
            cap_junction_index=None,
            cap_junction_x_m=float(x_aft),
            recessed_palm_islands=recessed_islands,
        )

    # ------------------------------------------------------------------
    # 2. Parametric Aft Boss / Fairwater Cap [x_aft, x_end] (G0 + G1 exact)
    # ------------------------------------------------------------------
    junction_idx = len(xs_boss) - 1
    span_boss = float(x_aft - x_fwd)
    L_cap_ceil = max(2.40 * r_h0 - span_boss, 0.56 * r_h0)

    if c_shape == "ogive_dome":
        L_cap = min(0.80 * r_aft, L_cap_ceil)
        n_c = max(n_cap, 36)
        tau = np.linspace(0.0, 1.0, n_c, dtype=np.float64)[1:]
        u = np.sin(0.5 * math.pi * tau)
        r_tip = 0.06 * r_h0
        m_u = slope_aft * L_cap
        # sqrt(1 - sin^2(pi*tau/2)) == cos(pi*tau/2): eliminates vertical-apex step jump while matching G1 at u=0
        rs_cap = np.maximum(
            r_tip,
            r_tip + (r_aft - r_tip) * np.cos(0.5 * math.pi * tau) + m_u * u * ((1.0 - u) ** 2),
        )
        xs_cap = x_aft + L_cap * u
    elif c_shape == "conical_naval":
        L_cap = float(np.clip(2.22 * r_h0 - span_boss, 0.78 * r_h0, L_cap_ceil))
        n_c = max(n_cap, 36)
        u = np.linspace(0.0, 1.0, n_c, dtype=np.float64)[1:]
        r_tip = 0.05 * r_h0
        m_u = slope_aft * L_cap
        m_cone_cap = r_tip - r_aft
        rs_cap = np.maximum(
            r_tip,
            r_aft + m_cone_cap * u + (m_u - m_cone_cap) * u * ((1.0 - u) ** 3),
        )
        xs_cap = x_aft + L_cap * u
    elif c_shape == "truncated_vortex_damping":
        L_cap = min(0.68 * r_aft, L_cap_ceil)
        n_c = max(n_cap, 32)
        u = np.linspace(0.0, 1.0, n_c, dtype=np.float64)[1:]
        r_end = 0.26 * r_h0
        m_u = slope_aft * L_cap
        m_end = -0.45 * (r_aft - r_end)
        h00 = 2.0 * (u ** 3) - 3.0 * (u ** 2) + 1.0
        h10 = (u ** 3) - 2.0 * (u ** 2) + u
        h01 = -2.0 * (u ** 3) + 3.0 * (u ** 2)
        h11 = (u ** 3) - (u ** 2)
        rs_cap = np.maximum(r_end, h00 * r_aft + h10 * m_u + h01 * r_end + h11 * m_end)
        xs_cap = x_aft + L_cap * u
    elif c_shape == "costa_bulb":
        L_cap = min(0.92 * r_h0, L_cap_ceil)
        n_c = max(n_cap, 42)
        tau = np.linspace(0.0, 1.0, n_c, dtype=np.float64)[1:]
        u = np.sin(0.5 * math.pi * tau)
        r_tip = 0.05 * r_h0
        m_u = slope_aft * L_cap
        r_tear = r_tip + (r_aft - r_tip) * np.cos(0.5 * math.pi * tau)
        swell = (2.65 * r_h0) * (u ** 2) * ((1.0 - u) ** 2) * np.exp(-2.0 * ((u - 0.34) ** 2))
        tang = m_u * u * ((1.0 - u) ** 3)
        rs_cap = np.maximum(r_tip, r_tear + swell + tang)
        xs_cap = x_aft + L_cap * u
    else:  # "pbcf_finned"
        L_cap = min(0.74 * r_aft, L_cap_ceil)
        n_c = max(n_cap, 32)
        u = np.linspace(0.0, 1.0, n_c, dtype=np.float64)[1:]
        r_end = 0.21 * r_h0
        m_u = slope_aft * L_cap
        m_end = -0.38 * (r_aft - r_end)
        h00 = 2.0 * (u ** 3) - 3.0 * (u ** 2) + 1.0
        h10 = (u ** 3) - 2.0 * (u ** 2) + u
        h01 = -2.0 * (u ** 3) + 3.0 * (u ** 2)
        h11 = (u ** 3) - (u ** 2)
        rs_cap = np.maximum(r_end, h00 * r_aft + h10 * m_u + h01 * r_end + h11 * m_end)
        xs_cap = x_aft + L_cap * u

    return HubProfile(
        x_m=np.concatenate([xs_boss, xs_cap]),
        r_m=np.concatenate([rs_boss, rs_cap]),
        bore_radius_m=(0.42 if recessed_islands else 0.48) * r_h0,
        kind=kind_out,
        hub_shape=h_shape,
        boss_cap_shape=c_shape,
        cap_junction_index=junction_idx,
        cap_junction_x_m=float(x_aft),
        recessed_palm_islands=recessed_islands,
    )


def build_barrel_cheeked_cpp_hub_manifold(
    D_m: float,
    hub_ratio: float = 0.28,
    *,
    Z: int = 4,
    hand: str = "right",
    x_spindle_m: float = 0.0,
    tilt_deg: float = 0.0,
    palm_radius_m: Optional[float] = None,
    recess_depth_m: Optional[float] = None,
    boss_cap_shape: str = "truncated_vortex_damping",
    disk_center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    n_theta: int = 72,
    n_axial: int = 65,
) -> Any:
    """Build a watertight 3D `manifold3d.Manifold` for a Spherical / Barrel-Cheeked CPP Hub with `Z` clocked
    machined circular recessed palm seating islands around each blade's spindle axis.
    """
    import manifold3d as m3d

    from .frames import blade_angles

    hp = build_parametric_hub_profile(
        D_m=D_m,
        hub_ratio=hub_ratio,
        hub_shape="spherical_barrel_cpp",
        boss_cap_shape=boss_cap_shape,
        spindle=SpindleAxisSpec(x_spindle_m=x_spindle_m, tilt_deg=tilt_deg),
        Z=Z,
        n_pts=n_axial,
    )
    hm = build_hub_mesh(
        hp,
        hub_ratio=hub_ratio,
        D_m=D_m,
        disk_center=disk_center,
        n_theta=n_theta,
        n_axial=n_axial,
    )
    base_mesh64 = m3d.Mesh64(
        vert_properties=np.ascontiguousarray(hm["vertices"], dtype=np.float64),
        tri_verts=np.ascontiguousarray(hm["faces"], dtype=np.uint64),
    )
    hub_mf = m3d.Manifold(base_mesh64)

    r_sphere = 0.5 * float(D_m) * float(hub_ratio)
    z_cnt = max(int(Z), 2)
    r_palm_max = 0.84 * r_sphere * math.sin(math.pi / float(z_cnt))
    r_palm = float(palm_radius_m) if (palm_radius_m is not None and palm_radius_m > 0.0) else min(0.46 * r_sphere, r_palm_max)
    d_rec = float(recess_depth_m) if (recess_depth_m is not None and recess_depth_m >= 0.0) else (0.024 * r_sphere)
    s_seat = math.sqrt(max(r_sphere * r_sphere - r_palm * r_palm, (0.62 * r_sphere) ** 2)) - d_rec
    s_outer = 1.25 * r_sphere
    r_cut = 1.02 * r_palm

    xp, yp, zp = float(disk_center[0]), float(disk_center[1]), float(disk_center[2])
    center_sp = np.array([xp + float(x_spindle_m), yp, zp], dtype=np.float64)
    tilt_rad = math.radians(float(tilt_deg))
    n_az = 36
    az = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)
    ca = np.cos(az)
    sa = np.sin(az)

    for th_b in blade_angles(z_cnt, hand=hand, theta0=0.0):
        er = np.array([0.0, math.sin(float(th_b)), math.cos(float(th_b))], dtype=np.float64)
        ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        k_ax = math.cos(tilt_rad) * er + math.sin(tilt_rad) * ex
        k_ax /= max(float(np.linalg.norm(k_ax)), 1.0e-15)
        e_tan = np.array([0.0, math.cos(float(th_b)), -math.sin(float(th_b))], dtype=np.float64)
        e_tan /= max(float(np.linalg.norm(e_tan)), 1.0e-15)
        e_perp = np.cross(e_tan, k_ax)
        e_perp /= max(float(np.linalg.norm(e_perp)), 1.0e-15)

        rad_vecs = r_cut * (ca[:, None] * e_perp[None, :] + sa[:, None] * e_tan[None, :])
        ring0 = center_sp[None, :] + s_seat * k_ax[None, :] + rad_vecs
        ring1 = center_sp[None, :] + s_outer * k_ax[None, :] + rad_vecs
        p0 = (center_sp + s_seat * k_ax)[None, :]
        p1 = (center_sp + s_outer * k_ax)[None, :]
        v_cut = np.vstack([ring0, ring1, p0, p1])

        i_p0 = 2 * n_az
        i_p1 = 2 * n_az + 1
        t_cut: List[Tuple[int, int, int]] = []
        for j in range(n_az):
            jn = (j + 1) % n_az
            t_cut.append((i_p0, jn, j))
            t_cut.append((i_p1, n_az + j, n_az + jn))
            t_cut.append((j, jn, n_az + jn))
            t_cut.append((j, n_az + jn, n_az + j))
        # Ensure positive signed volume on cutter
        t_arr = np.asarray(t_cut, dtype=np.uint64)
        cv0, cv1, cv2 = v_cut[t_arr[:, 0]], v_cut[t_arr[:, 1]], v_cut[t_arr[:, 2]]
        c_vol = float(np.sum(np.einsum("ij,ij->i", cv0, np.cross(cv1 - cv0, cv2 - cv0))))
        if c_vol < 0.0:
            t_arr = t_arr[:, [0, 2, 1]]
        cutter_mf = m3d.Manifold(
            m3d.Mesh64(
                vert_properties=np.ascontiguousarray(v_cut, dtype=np.float64),
                tri_verts=np.ascontiguousarray(t_arr, dtype=np.uint64),
            )
        )
        hub_mf = hub_mf - cutter_mf

    return hub_mf


def compound_root_fillet_radii(t_root_m: float, chord_root_m: float) -> Tuple[float, float]:
    """DNV-RU-SHIP Pt.4 Ch.5 / ABS compound parabolic-circular root fillet radii (R1, R2) minimizing K_t < 1.35.

    In the central high-stress zone (0.2 c .. 0.8 c), DNV recommends compound fillet R1 >= t_root, R2 >= 3 * t_root
    (or single radius >= 0.75 * t_root near thin LE/TE).
    """
    t = max(float(t_root_m), 1e-4)
    c = max(float(chord_root_m), 5.0 * t)
    r1 = min(1.0 * t, 0.14 * c)
    r2 = min(3.0 * t, 0.35 * c)
    return float(r1), float(r2)


def check_cpp_palm_and_collision(geom: BladeGeometry, palm_diameter_over_D: float = 0.16) -> Dict[str, object]:
    """Verify CPP root chord overhang on circular palm flange and zero-pitch inter-blade pass-through clearance."""
    if not geom.stations:
        return {"ok": True, "palm_overhang_m": 0.0, "zero_pitch_gap_m": float("inf")}
    st0 = geom.stations[0]
    d_palm = float(palm_diameter_over_D or geom.spindle.palm_diameter_over_D or (0.58 * geom.hub_ratio)) * geom.D_m
    overhang = float(st0.chord_m - d_palm)
    # At zero pitch (phi = 0), circumferential arc spacing between Z blades at r_root is 2*pi*r_root / Z
    arc_pitch = 2.0 * math.pi * st0.r_m / float(geom.Z)
    zero_pitch_gap = float(arc_pitch - st0.chord_m)
    return {
        "palm_diameter_m": d_palm,
        "root_chord_m": float(st0.chord_m),
        "palm_overhang_m": overhang,
        "palm_fits_without_overhang": bool(overhang <= 0.0),
        "zero_pitch_circumferential_gap_m": zero_pitch_gap,
        "blades_pass_through_zero_pitch": bool(zero_pitch_gap > 0.005 * geom.D_m),
    }


class HubMesh(dict):
    """Watertight 3D triangulated hub surface mesh supporting both dictionary and attribute access."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"'HubMesh' object has no attribute {name!r}") from exc

    def to_trimesh(self) -> Any:
        import trimesh

        return trimesh.Trimesh(vertices=self["vertices"], faces=self["faces"], process=False)


def _verify_watertight_manifold(vertices: np.ndarray, faces: np.ndarray) -> Tuple[bool, int, float]:
    """Verify genus-0 closed 2-manifold watertightness (every half-edge paired once, Euler V-E+F=2, positive volume)."""
    if len(vertices) < 4 or len(faces) < 4 or not (np.all(np.isfinite(vertices)) and np.all(faces >= 0)):
        return False, 0, 0.0
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_areas = np.linalg.norm(cross, axis=1)
    if np.any(dbl_areas <= 1.0e-14):
        return False, 0, 0.0
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, cross)) / 6.0)

    n_v = int(len(vertices))
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    dir_edges = np.vstack([e01, e12, e20])
    keys_fwd = dir_edges[:, 0].astype(np.int64) * n_v + dir_edges[:, 1].astype(np.int64)
    keys_rev = dir_edges[:, 1].astype(np.int64) * n_v + dir_edges[:, 0].astype(np.int64)
    if len(np.unique(keys_fwd)) != len(keys_fwd):
        return False, 0, signed_vol
    paired_ok = np.array_equal(np.sort(keys_fwd), np.sort(keys_rev))
    n_e = len(keys_fwd) // 2
    euler = n_v - n_e + int(len(faces))
    is_wt = bool(paired_ok and (len(keys_fwd) % 2 == 0) and euler == 2 and signed_vol > 0.0)
    return is_wt, int(euler), signed_vol


def build_hub_mesh(
    geom_or_D: BladeGeometry | HubProfile | float | None = None,
    hub_ratio: Optional[float] = None,
    kind: Optional[str] = None,
    *,
    D_m: Optional[float] = None,
    geom: Optional[BladeGeometry] = None,
    profile: Optional[HubProfile] = None,
    root_chord_axial_m: Optional[float] = None,
    spindle: Optional[SpindleAxisSpec] = None,
    pbcf_enabled: bool = False,
    disk_center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    n_theta: int = 48,
    n_axial: int = 41,
) -> HubMesh:
    """Build a watertight, outward-oriented 3D triangle mesh for an FPP or CPP propulsor hub.

    Supports:
    - ``kind="fpp"`` (and ``"ducted"``): conical/ogival monobloc bossing + streamlined or PBCF-compatible cap,
      bounded so total axial span ``<= 2.45 * r_hub`` across all ``hub_ratio in [0.14, 0.36]``.
    - ``kind="cpp"``: spherical servo barrel around the spindle axis + compact truncated vortex-suppressing aft cap.

    Can be called as ``build_hub_mesh(geom)``, ``build_hub_mesh(profile)``, or
    ``build_hub_mesh(D_m, hub_ratio, kind="fpp"|"cpp", pbcf_enabled=...)``.
    """
    g_obj: Optional[BladeGeometry] = geom
    hp_obj: Optional[HubProfile] = profile
    if g_obj is None and isinstance(geom_or_D, BladeGeometry):
        g_obj = geom_or_D
    elif g_obj is None and geom_or_D is not None and hasattr(geom_or_D, "D_m") and hasattr(geom_or_D, "hub_ratio"):
        g_obj = geom_or_D  # duck-typed BladeGeometry
    elif hp_obj is None and isinstance(geom_or_D, HubProfile):
        hp_obj = geom_or_D

    if hp_obj is not None:
        kind_use = str(kind or hp_obj.kind or PropulsorKind.FPP.value).strip().lower()
        xh_use = float(hub_ratio) if hub_ratio is not None else 0.20
        if D_m is not None and hub_ratio is not None:
            d_use = max(float(D_m), 1.0e-3)
            r_hub_ref = 0.5 * d_use * xh_use
        else:
            r_at_zero = float(hp_obj.r_at(0.0))
            r_hub_ref = max(r_at_zero if r_at_zero > 1.0e-5 else float(np.max(hp_obj.r_m)), 1.0e-4)
            d_use = float(D_m) if D_m is not None else (2.0 * r_hub_ref / max(xh_use, 1.0e-3))
    elif g_obj is not None:
        d_use = max(float(D_m if D_m is not None else g_obj.D_m), 1.0e-3)
        xh_use = float(np.clip(float(hub_ratio if hub_ratio is not None else g_obj.hub_ratio), 0.08, 0.48))
        kind_use = str(kind if kind is not None else getattr(g_obj, "kind", PropulsorKind.FPP.value)).strip().lower()
        sp_use = spindle if spindle is not None else getattr(g_obj, "spindle", None)
        r_hub_ref = 0.5 * d_use * xh_use
        c_ax_use = root_chord_axial_m
        if c_ax_use is None and getattr(g_obj, "stations", None):
            st0 = g_obj.stations[0]
            c_ax_use = abs(float(st0.chord_m) * math.sin(float(st0.phi_rad)))

        g_hshape = getattr(g_obj, "hub_shape", None)
        g_cshape = getattr(g_obj, "boss_cap_shape", None)
        has_custom_shape = (
            (g_hshape is not None and str(g_hshape).strip().lower() not in ("", "conical_tapered"))
            or (g_cshape is not None and str(g_cshape).strip().lower() not in ("", "ogive_dome"))
        )

        gx = np.asarray(getattr(g_obj, "hub_x_m", ()), dtype=float).ravel()
        gr = np.asarray(getattr(g_obj, "hub_r_m", ()), dtype=float).ravel()
        can_use_attached = (
            kind is None
            and hub_ratio is None
            and not pbcf_enabled
            and len(gx) >= 4
            and len(gx) == len(gr)
            and float(np.max(gx) - np.min(gx)) <= 2.55 * r_hub_ref
            and float(np.max(gr)) >= 0.75 * r_hub_ref
        )
        if can_use_attached:
            hp_obj = HubProfile(
                x_m=gx,
                r_m=gr,
                kind=kind_use,
                hub_shape=normalize_hub_shape(g_hshape, "spherical_barrel_cpp" if kind_use == PropulsorKind.CPP.value else "conical_tapered"),
                boss_cap_shape=normalize_boss_cap_shape(g_cshape, "truncated_vortex_damping" if kind_use == PropulsorKind.CPP.value else "ogive_dome"),
            )
        elif has_custom_shape:
            hp_obj = build_parametric_hub_profile(
                d_use,
                hub_ratio=xh_use,
                hub_shape=normalize_hub_shape(g_hshape, "spherical_barrel_cpp" if kind_use == PropulsorKind.CPP.value else "conical_tapered"),
                boss_cap_shape=normalize_boss_cap_shape(
                    "pbcf_finned" if pbcf_enabled else g_cshape,
                    "truncated_vortex_damping" if kind_use == PropulsorKind.CPP.value else "ogive_dome",
                ),
                root_chord_axial_m=c_ax_use,
                spindle=sp_use,
                Z=int(getattr(g_obj, "Z", 5) or 5),
                n_pts=max(int(n_axial) * 2 - 1, 65),
            )
        elif kind_use == PropulsorKind.CPP.value:
            hp_obj = build_spherical_cpp_hub(d_use, hub_ratio=xh_use, spindle=sp_use, n_pts=max(int(n_axial) * 2 - 1, 65))
        else:
            hp_obj = build_monobloc_fpp_hub(
                d_use,
                hub_ratio=xh_use,
                root_chord_axial_m=c_ax_use,
                with_nose_cap=True,
                pbcf_enabled=bool(pbcf_enabled),
                n_pts=max(int(n_axial) * 2 - 1, 65),
            )
    else:
        d_raw = D_m if D_m is not None else (float(geom_or_D) if geom_or_D is not None else 5.0)
        d_use = max(float(d_raw), 1.0e-3)
        kind_use = str(kind or PropulsorKind.FPP.value).strip().lower()
        xh_default = 0.28 if kind_use == PropulsorKind.CPP.value else 0.18
        xh_use = float(np.clip(float(hub_ratio if hub_ratio is not None else xh_default), 0.08, 0.48))
        r_hub_ref = 0.5 * d_use * xh_use
        if kind_use == PropulsorKind.CPP.value:
            hp_obj = build_spherical_cpp_hub(d_use, hub_ratio=xh_use, spindle=spindle, n_pts=max(int(n_axial) * 2 - 1, 65))
        else:
            hp_obj = build_monobloc_fpp_hub(
                d_use,
                hub_ratio=xh_use,
                root_chord_axial_m=root_chord_axial_m,
                with_nose_cap=True,
                pbcf_enabled=bool(pbcf_enabled),
                n_pts=max(int(n_axial) * 2 - 1, 65),
            )

    x_src = np.asarray(hp_obj.x_m, dtype=float).ravel()
    r_src = np.asarray(hp_obj.r_m, dtype=float).ravel()
    x_lo, x_hi = float(x_src[0]), float(x_src[-1])
    if x_hi - x_lo > 2.55 * r_hub_ref:
        # Enforce compact axial hub proportion universally (<= 2.55 * r_hub)
        x_mid = 0.5 * (x_lo + x_hi) if kind_use != PropulsorKind.CPP.value else float(spindle.x_spindle_m if spindle is not None else 0.0)
        scale_x = (2.45 * r_hub_ref) / max(x_hi - x_lo, 1.0e-9)
        x_src = x_mid + (x_src - x_mid) * scale_x
        x_lo, x_hi = float(x_src[0]), float(x_src[-1])
        hp_obj = HubProfile(x_m=x_src, r_m=r_src, bore_radius_m=hp_obj.bore_radius_m, taper_slope=hp_obj.taper_slope, kind=kind_use)

    m_ax = max(int(n_axial), 9)
    k_th = max(int(n_theta), 16)
    xs = np.linspace(x_lo, x_hi, m_ax)
    r_floor = max(0.03 * r_hub_ref, 1.0e-5)
    rs = np.maximum(np.asarray(hp_obj.r_at(xs), dtype=float), r_floor)

    cx, cy, cz = float(disk_center[0]), float(disk_center[1]), float(disk_center[2])
    thetas = np.linspace(0.0, 2.0 * math.pi, k_th, endpoint=False)
    sin_th = np.sin(thetas)
    cos_th = np.cos(thetas)

    # Vertex layout: [0 .. m_ax*k_th - 1] lateral rings, [m_ax*k_th] fwd axis pole, [m_ax*k_th + 1] aft axis pole
    n_ring_verts = m_ax * k_th
    idx_fwd = n_ring_verts
    idx_aft = n_ring_verts + 1
    verts = np.empty((n_ring_verts + 2, 3), dtype=np.float64)
    v_norms = np.zeros((n_ring_verts + 2, 3), dtype=np.float64)

    slopes = np.gradient(rs, xs)
    for i in range(m_ax):
        row_s = i * k_th
        row_e = row_s + k_th
        verts[row_s:row_e, 0] = cx + xs[i]
        verts[row_s:row_e, 1] = cy + rs[i] * sin_th
        verts[row_s:row_e, 2] = cz + rs[i] * cos_th
        nx_i = -float(slopes[i])
        mag_i = math.hypot(nx_i, 1.0)
        v_norms[row_s:row_e, 0] = nx_i / mag_i
        v_norms[row_s:row_e, 1] = sin_th / mag_i
        v_norms[row_s:row_e, 2] = cos_th / mag_i

    verts[idx_fwd] = (cx + xs[0], cy, cz)
    verts[idx_aft] = (cx + xs[-1], cy, cz)
    v_norms[idx_fwd] = (-1.0, 0.0, 0.0)
    v_norms[idx_aft] = (+1.0, 0.0, 0.0)

    n_faces = 2 * m_ax * k_th
    faces = np.empty((n_faces, 3), dtype=np.int64)
    f_ptr = 0
    j_idx = np.arange(k_th, dtype=np.int64)
    j_next = (j_idx + 1) % k_th

    # Lateral revolution quads -> 2 outward-oriented triangles per quad
    for i in range(m_ax - 1):
        r0 = i * k_th
        r1 = (i + 1) * k_th
        faces[f_ptr : f_ptr + k_th, 0] = r0 + j_idx
        faces[f_ptr : f_ptr + k_th, 1] = r1 + j_idx
        faces[f_ptr : f_ptr + k_th, 2] = r1 + j_next
        f_ptr += k_th

        faces[f_ptr : f_ptr + k_th, 0] = r0 + j_idx
        faces[f_ptr : f_ptr + k_th, 1] = r1 + j_next
        faces[f_ptr : f_ptr + k_th, 2] = r0 + j_next
        f_ptr += k_th

    # Forward planar end-cap (outward normal -x)
    faces[f_ptr : f_ptr + k_th, 0] = idx_fwd
    faces[f_ptr : f_ptr + k_th, 1] = j_idx
    faces[f_ptr : f_ptr + k_th, 2] = j_next
    f_ptr += k_th

    # Aft planar end-cap (outward normal +x)
    last_r = (m_ax - 1) * k_th
    faces[f_ptr : f_ptr + k_th, 0] = idx_aft
    faces[f_ptr : f_ptr + k_th, 1] = last_r + j_next
    faces[f_ptr : f_ptr + k_th, 2] = last_r + j_idx

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn_raw = np.cross(v1 - v0, v2 - v0)
    fn_len = np.maximum(np.linalg.norm(fn_raw, axis=1, keepdims=True), 1.0e-15)
    f_norms = fn_raw / fn_len

    is_wt, euler_num, vol_m3 = _verify_watertight_manifold(verts, faces)
    bounds = np.vstack([np.min(verts, axis=0), np.max(verts, axis=0)])

    return HubMesh(
        vertices=verts,
        faces=faces,
        normals=v_norms,
        vertex_normals=v_norms,
        face_normals=f_norms,
        watertight=is_wt,
        is_watertight=is_wt,
        euler_number=euler_num,
        volume_m3=vol_m3,
        x_min_m=float(xs[0]),
        x_max_m=float(xs[-1]),
        axial_length_m=float(xs[-1] - xs[0]),
        r_hub_m=float(r_hub_ref),
        hub_ratio=float(xh_use),
        D_m=float(d_use),
        kind=kind_use,
        pbcf_enabled=bool(pbcf_enabled),
        n_vertices=int(len(verts)),
        n_faces=int(len(faces)),
        bounds=bounds,
        profile=hp_obj,
    )
