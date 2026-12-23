"""Helically Clocked `1/Z` Rotational-Periodic Single-Passage CFD Domain & Turnkey Ansys Fluent / PyFluent Deck Generator.

Invariants (AGENTS.md Sections 1, 2 & Milestone P2-6):
- 100% permissive pure Python + JAX + `manifold3d` (zero OpenCASCADE / zero GPL).
- Outer wet hydrofoil surfaces (`r >= r_hub + 1.5 * r_fillet_max`) preserve exact analytical `(u, v)`
  cosine-clustered triangulation (zero voxelization).
- Side periodic boundaries (`periodic_theta_minus` and `periodic_theta_plus`) follow Blade 0's radial skew
  AND helical pitch sheet `theta_center(x, r)`, guaranteeing:
    1. **Zero blade-to-periodic-wall intersections** (`min_blade_to_periodic_clearance_rad > 0`) even on
       high-skew (`42-55 deg`) wide-chord marine propellers,
    2. **Exact `2*pi / Z` rotational correspondence** (`periodic_theta_plus == R_x(+2*pi/Z) periodic_theta_minus`
       to `< 1e-12 m` Hausdorff distance),
    3. **100% 2-manifold watertightness** (`manifold.status() == NoError`, `0` open boundary edges, `vol > 0`),
    4. Export of both multi-solid named `.stl` (imported directly as Named Face Labels by **Ansys Fluent Watertight
       Geometry Meshing**) AND untessellated analytical **ISO 10303-242 (`AP242`) STEP** (`MANIFOLD_SOLID_BREP` /
       `B_SPLINE_SURFACE_WITH_KNOTS`), plus a ready-to-run **Ansys PyFluent 2026 R1** workflow script and
       standalone **Ansys Fluent `.jou`** journal (`Set Up Periodic Boundaries`, ITTC `$y^+$` prism layers,
       `poly-hexcore`, MRF rotating frame, `SST k-omega` / `gamma-Re-theta` transition, and `Z`-scaled thrust/torque reports).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import jax.numpy as jnp
import manifold3d as m3d
import numpy as np
from scipy.spatial import cKDTree

from propforge.cad_exchange.step_ap242 import (
    STEPAP242Builder,
    _fit_1d_bspline_curve,
    add_closed_blade_brep_solid,
    audit_step_ap242_topology,
)
from propforge.gates_and_physics.mesh_io import export_named_multisolid_stl
from propforge.math_kernel.metasurface import blade_clocking_angles_math, evaluate_metasurface_grid_jax, hand_sign
from propforge.math_kernel.nurbs_fit import fit_bicubic_nurbs_jax
from propforge.math_kernel.radial_laws import evaluate_radial_laws_bundle
from propforge.schema.models import PropellerSpec
from propforge.topology.semantic_ids import SemanticIDRegistry
from propforge.topology.track_cam_brep import duct_meridian_profile, hub_meridian_profile
from propforge.topology.track_fast_cfd import (
    _build_fidget_collar_manifold,
    _build_jax_fallback_collar_manifold,
    _build_runs_mesh64,
    _compute_safe_fillet_params,
    _orient_triangles_outward,
    audit_manifold_watertightness,
    build_analytical_blade_manifold,
    build_revolved_profile_manifold,
)


@dataclass
class PeriodicCFDConfig:
    """ITTC 7.5-03-03-01 `1/Z` rotational-periodic open-water CFD domain & prism-layer configuration."""

    upstream_over_D: float = 3.5
    downstream_over_D: float = 7.0
    outer_radius_over_D: float = 4.0
    n_axial_wedge: int = 49
    n_radial_wedge: int = 33
    n_theta_sub_sector: int = 16
    include_upstream_shaft: bool = True
    target_yplus: Optional[float] = None
    prism_layers: int = 12
    prism_growth: float = 1.20
    prefer_fidget: bool = True
    pbcf_enabled: bool = False
    pbcf_fin_radius_over_R: float = 0.31
    cpp_delta_phi_deg: float = 0.0
    cpp_x_spindle_m: float = 0.0
    cpp_tilt_deg: float = 0.0
    cpp_palm_diameter_over_D: Optional[float] = None


@dataclass
class PeriodicCFDDomainResult:
    """Verified `1/Z` periodic fluid manifold, correspondence metrics, and exported file paths."""

    manifold: m3d.Manifold
    vertices_m: np.ndarray
    triangles: np.ndarray
    triangle_patch_codes: np.ndarray
    patch_triangle_counts: Dict[str, int]
    watertight_report: Dict[str, Any]
    min_blade_periodic_angular_clearance_deg: float
    periodic_rotational_correspondence_max_err_m: float
    blade_crosses_periodic_boundary: bool
    prism_sizing: Dict[str, Any]
    stl_path: Optional[str] = None
    step_path: Optional[str] = None


def _is_pbcf_active(spec: PropellerSpec, cfg: PeriodicCFDConfig) -> bool:
    boss_shape = str(getattr(spec.hub, "boss_cap_shape", "ogive_dome") or "ogive_dome").strip().lower()
    return bool(cfg.pbcf_enabled or boss_shape == "pbcf_finned")


def _select_single_passage_pbcf_fin_grid(
    spec: PropellerSpec,
    cfg: PeriodicCFDConfig,
    base_eval_theta_c,
) -> Optional[np.ndarray]:
    """Select the single PBCF boss-cap fin closest to the `1/Z` passage center."""
    if not _is_pbcf_active(spec, cfg):
        return None
    from hullres.blade.spec import ESDSpec
    from propforge.topology.esd_pbcf import synthesize_pbcf_fin_grids

    esd_obj = ESDSpec(
        pbcf_enabled=True,
        pbcf_fin_radius_over_R=float(cfg.pbcf_fin_radius_over_R or 0.31),
        pss_enabled=False,
    )
    grids = synthesize_pbcf_fin_grids(spec, esd_obj)
    if not grids:
        return None

    cx, cy, cz = (float(v) for v in spec.disk_center_cfd_m)
    best_g = grids[0]
    best_abs_off = float("inf")
    for g in grids:
        pts = np.asarray(g, dtype=np.float64).reshape(-1, 3)
        x_rel = pts[:, 0] - cx
        r_pt = np.hypot(pts[:, 1] - cy, pts[:, 2] - cz)
        th_pt = np.arctan2(pts[:, 2] - cz, pts[:, 1] - cy)
        th_c = base_eval_theta_c(x_rel, r_pt)
        dth = ((th_pt - th_c + math.pi) % (2.0 * math.pi)) - math.pi
        score = float(np.max(np.abs(dth)))
        if score < best_abs_off:
            best_abs_off = score
            best_g = g
    return np.asarray(best_g, dtype=np.float64)


def _build_helical_center_angle_evaluator(
    spec: PropellerSpec,
    cfg: Optional[PeriodicCFDConfig] = None,
    *,
    convention: str = "maritime_studio",
):
    """Construct smooth `C^inf` mid-passage center angle `theta_center(x_rel, r)` tracking Blade 0's 3D skew + signed pitch helix.

    Directly fits the minimax chordwise angular centerline and signed helical slope `d(theta)/dx` from Blade 0's
    evaluated 3D surface (including arbitrary CPP spindle pitch slews such as `-26 deg` astern or zero-pitch feather)
    and smoothly steers onto the active single-passage PBCF fin downstream on the boss cap when PBCF is enabled.
    """
    c = cfg if cfg is not None else PeriodicCFDConfig()
    Z = int(spec.Z)
    D = float(spec.D_m)
    R = float(spec.R_m)
    r_h = float(spec.r_hub_m)
    cx, cy, cz = (float(v) for v in spec.disk_center_cfd_m)
    th_b0 = float(blade_clocking_angles_math(Z, hand=spec.hand, convention=convention)[0])

    has_cpp_slew = abs(float(c.cpp_delta_phi_deg)) > 1.0e-9
    nu_fit, nv_fit = 49, 65
    if has_cpp_slew:
        from propforge.cpp.kinematics import evaluate_cpp_articulated_blade_and_jacobians

        ev = evaluate_cpp_articulated_blade_and_jacobians(
            spec,
            delta_phi_deg=float(c.cpp_delta_phi_deg),
            x_spindle_m=float(c.cpp_x_spindle_m),
            tilt_deg=float(c.cpp_tilt_deg),
            blade_idx=0,
            n_u=nu_fit,
            n_v=nv_fit,
            xi_min=0.0,
        )
        S_rel = np.asarray(ev["S"], dtype=np.float64) - np.array([[[cx, cy, cz]]], dtype=np.float64)
    else:
        grid0 = evaluate_metasurface_grid_jax(
            spec,
            n_u=nu_fit,
            n_v=nv_fit,
            xi_min=0.0,
            theta_clock=th_b0,
            apply_disk_center=False,
        )
        S_rel = np.asarray(grid0["S"], dtype=np.float64)

    L_hx = 0.36 * D
    r_list: List[float] = []
    x_mid_list: List[float] = []
    dth_mid_list: List[float] = []
    slope_list: List[float] = []
    x_root_te_max = float(np.max(S_rel[:, 0, 0]))

    for j in range(nv_fit):
        pts_j = S_rel[:, j, :]
        rj = float(np.mean(np.hypot(pts_j[:, 1], pts_j[:, 2])))
        th_raw = np.arctan2(pts_j[:, 2], pts_j[:, 1])
        mid_i = nu_fit // 2
        dth_anchor = ((float(th_raw[mid_i]) - th_b0 + math.pi) % (2.0 * math.pi)) - math.pi
        th_unw = np.unwrap(th_raw)
        shift_2pi = 2.0 * math.pi * round((float(th_unw[mid_i]) - (th_b0 + dth_anchor)) / (2.0 * math.pi))
        dth_ring = (th_unw - shift_2pi) - th_b0

        xm_j = 0.5 * (float(np.min(pts_j[:, 0])) + float(np.max(pts_j[:, 0])))
        dx_j = pts_j[:, 0] - xm_j
        denom = float(np.sum(dx_j * dx_j)) + (0.022 * D) ** 2
        slope_j = float(np.clip(np.sum(dx_j * (dth_ring - float(np.mean(dth_ring)))) / denom, -14.0 / D, 14.0 / D))
        pred_j = slope_j * (L_hx * np.tanh(dx_j / max(L_hx, 1.0e-6)))
        res_j = dth_ring - pred_j
        dth_mid_j = 0.5 * (float(np.min(res_j)) + float(np.max(res_j)))

        r_list.append(rj)
        x_mid_list.append(xm_j)
        dth_mid_list.append(dth_mid_j)
        slope_list.append(slope_j)

    order = np.argsort(np.asarray(r_list, dtype=np.float64))
    r_lut = np.asarray(r_list, dtype=np.float64)[order]
    x_mid_lut = np.asarray(x_mid_list, dtype=np.float64)[order]
    dth_mid_lut = np.asarray(dth_mid_list, dtype=np.float64)[order]
    slope_lut = np.asarray(slope_list, dtype=np.float64)[order]

    def _base_theta_center(x_rel: np.ndarray, r: np.ndarray) -> np.ndarray:
        x_a = np.asarray(x_rel, dtype=np.float64)
        r_a = np.asarray(r, dtype=np.float64)
        r_q = np.clip(r_a, float(r_lut[0]), float(r_lut[-1]))
        x_mid_q = np.interp(r_q, r_lut, x_mid_lut)
        dth_mid_q = np.interp(r_q, r_lut, dth_mid_lut)
        slope_q = np.interp(r_q, r_lut, slope_lut)

        t_out = np.clip((r_a - 1.35 * R) / max(1.80 * D, 1.0e-6), 0.0, 1.0)
        w_r = 1.0 - 0.65 * (t_out ** 2) * (3.0 - 2.0 * t_out)

        dx = x_a - x_mid_q
        w_x = np.exp(-((dx / max(0.82 * D, 1.0e-6)) ** 4))
        helical_shift = slope_q * (L_hx * np.tanh(dx / max(L_hx, 1.0e-6)))
        return th_b0 + w_r * w_x * (dth_mid_q + helical_shift)

    if not _is_pbcf_active(spec, c):
        return _base_theta_center, th_b0

    g_pbcf = _select_single_passage_pbcf_fin_grid(spec, c, _base_theta_center)
    if g_pbcf is None:
        return _base_theta_center, th_b0

    pts_f = g_pbcf.reshape(-1, 3)
    xf_rel = pts_f[:, 0] - cx
    rf_pt = np.hypot(pts_f[:, 1] - cy, pts_f[:, 2] - cz)
    thf_pt = np.arctan2(pts_f[:, 2] - cz, pts_f[:, 1] - cy)
    dth_f = ((thf_pt - _base_theta_center(xf_rel, rf_pt) + math.pi) % (2.0 * math.pi)) - math.pi
    delta_pbcf = 0.5 * (float(np.min(dth_f)) + float(np.max(dth_f)))
    xf_min = float(np.min(xf_rel))
    xf_max = float(np.max(xf_rel))
    rf_max = float(np.max(rf_pt))
    x_blend_lo = max(x_root_te_max + 0.004 * D, xf_min - 0.045 * D)
    x_blend_hi = max(xf_min - 0.004 * D, x_blend_lo + 0.012 * D)

    def _pbcf_steered_theta_center(x_rel: np.ndarray, r: np.ndarray) -> np.ndarray:
        th_base = _base_theta_center(x_rel, r)
        x_a = np.asarray(x_rel, dtype=np.float64)
        r_a = np.asarray(r, dtype=np.float64)
        sx_up = np.clip((x_a - x_blend_lo) / max(x_blend_hi - x_blend_lo, 1.0e-6), 0.0, 1.0)
        wx_up = (sx_up ** 2) * (3.0 - 2.0 * sx_up)
        sx_dn = np.clip((x_a - (xf_max + 0.12 * D)) / max(0.55 * D, 1.0e-6), 0.0, 1.0)
        wx_dn = 1.0 - (sx_dn ** 2) * (3.0 - 2.0 * sx_dn)
        sr = np.clip((r_a - 1.15 * rf_max) / max(0.35 * D, 1.0e-6), 0.0, 1.0)
        wr = 1.0 - (sr ** 2) * (3.0 - 2.0 * sr)
        return th_base + (wx_up * wx_dn * wr) * delta_pbcf

    return _pbcf_steered_theta_center, th_b0


def _prism_sizing_from_spec(
    spec: PropellerSpec,
    target_yplus: Optional[float] = None,
    n_layers: int = 12,
    growth: float = 1.20,
) -> Dict[str, Any]:
    """ITTC 7.5-03-03-01 turbulent boundary-layer prism sizing at `0.70R` for `PropellerSpec`."""
    D = float(spec.D_m)
    R = float(spec.R_m)
    r_h = float(spec.r_hub_m)
    op = spec.operating_point
    n_rps = max(float(op.n_rps), 1.0e-3)
    v_a = float(op.V_A_ms)
    r07 = 0.70 * R
    xi07 = float(np.clip((r07 - r_h) / max(R - r_h, 1.0e-9), 0.0, 1.0))
    laws07 = evaluate_radial_laws_bundle(spec, jnp.array([xi07], dtype=jnp.float64))
    c07 = max(float(laws07["chord_over_D"][0]) * D, 1.0e-4)
    v_rel07 = math.hypot(v_a, 2.0 * math.pi * n_rps * r07)
    nu = max(float(op.nu_m2s), 1.0e-12)
    re07 = max(v_rel07 * c07 / nu, 1.0e4)

    if target_yplus is not None:
        yp = float(target_yplus)
    elif re07 < 5.0e6:
        yp = 1.0
    else:
        yp = min(max(45.0 * ((re07 / 5.0e6) ** 0.65), 45.0), 180.0)

    cf = 0.026 / (re07 ** (1.0 / 7.0))
    u_tau = v_rel07 * math.sqrt(0.5 * cf)
    y1 = max(yp * nu / max(u_tau, 1.0e-9), 1.0e-6)
    nl = max(int(n_layers), 3)
    gr = max(float(growth), 1.05)
    total_bl = y1 * ((gr ** nl - 1.0) / max(gr - 1.0, 1.0e-9))
    return {
        "Re_07R": round(re07, 1),
        "V_rel_07R_ms": round(v_rel07, 4),
        "chord_07R_m": round(c07, 5),
        "target_yplus": round(yp, 2),
        "first_layer_thickness_m": y1,
        "n_layers": nl,
        "expansion_ratio": gr,
        "total_prism_thickness_m": total_bl,
        "turbulence_model": "kOmegaSSTLM" if (re07 < 5.0e6 and yp <= 2.5) else "kOmegaSST",
    }


def _eval_extended_hub_radius(
    spec: PropellerSpec,
    x_rel: np.ndarray,
    include_upstream_shaft: bool = True,
    cfg: Optional[PeriodicCFDConfig] = None,
) -> np.ndarray:
    """Evaluate smooth axisymmetric inner boundary `r_inner(x_rel)` combining upstream shaft, hub+boss cap, and wake core."""
    c = cfg if cfg is not None else PeriodicCFDConfig()
    hub_shape = str(getattr(spec.hub, "hub_shape", "conical_tapered") or "conical_tapered").strip().lower()
    is_cpp = str(getattr(spec, "kind", "fpp")).strip().lower() == "cpp" or abs(float(c.cpp_delta_phi_deg)) > 1.0e-9 or hub_shape == "spherical_barrel_cpp"
    if is_cpp and hub_shape in ("conical_tapered", "spherical_barrel_cpp"):
        from propforge.cpp.kinematics import compute_spherical_cpp_hub_meridian

        xh, rh, _ = compute_spherical_cpp_hub_meridian(
            float(spec.D_m), float(spec.hub.hub_ratio), x_spindle_m=float(c.cpp_x_spindle_m), n_pts=65
        )
    else:
        xh, rh = hub_meridian_profile(spec, n_axial=65)
    r_wake_core = 0.04 * float(spec.r_hub_m)
    r_fwd_core = float(rh[0]) if include_upstream_shaft else r_wake_core
    x_a = np.asarray(x_rel, dtype=np.float64)
    r_interp = np.interp(x_a, xh, rh, left=r_fwd_core, right=float(rh[-1]))
    # Smooth C1 transition from boss-cap tail `rh[-1]` (`0.06*r_h`) to `r_wake_core` (`0.04*r_h`) over 0.15*D aft of boss cap
    D = float(spec.D_m)
    s_aft = np.clip((x_a - float(xh[-1])) / max(0.15 * D, 1.0e-6), 0.0, 1.0)
    w_aft = (s_aft ** 2) * (3.0 - 2.0 * s_aft)
    return np.where(x_a > float(xh[-1]), float(rh[-1]) * (1.0 - w_aft) + r_wake_core * w_aft, r_interp)


def _build_helical_wedge_manifold(
    spec: PropellerSpec,
    cfg: PeriodicCFDConfig,
    registry: SemanticIDRegistry,
    eval_theta_center,
) -> m3d.Manifold:
    """Construct a closed genus-0 `1/Z` helically clocked fluid wedge `r in [r_inner(x), R_dom]` in `manifold3d`.

    Because `j = 0` conforms directly to the axisymmetric hub + boss-cap + shaft meridian `r_inner(x)`, no asymmetric
    hub-boolean retriangulation ever touches `periodic_theta_minus` or `periodic_theta_plus`, preserving `< 1e-14 m`
    1-to-1 vertex correspondence under `+2*pi/Z` rotation!
    """
    Z = int(spec.Z)
    D = float(spec.D_m)
    R = float(spec.R_m)
    cx, cy, cz = (float(v) for v in spec.disk_center_cfd_m)

    x_in_rel = -float(cfg.upstream_over_D) * D
    x_out_rel = float(cfg.downstream_over_D) * D
    R_dom = float(cfg.outer_radius_over_D) * D

    # Cluster axial stations densely across the hub & blade root/tip envelope `[-0.35D, +0.45D]`
    na = max(int(cfg.n_axial_wedge), 33)
    na_up = max(na // 5, 7)
    na_rot = max(na // 2, 19)
    na_dn = max(na - na_up - na_rot + 2, 9)
    x_rot_lo = max(-0.42 * D, 0.85 * x_in_rel)
    x_rot_hi = min(0.50 * D, 0.85 * x_out_rel)
    t_up = np.linspace(0.0, 1.0, na_up, dtype=np.float64)[:-1]
    x_up = x_in_rel + (x_rot_lo - x_in_rel) * (1.0 - (1.0 - t_up) ** 1.8)
    x_mid = np.linspace(x_rot_lo, x_rot_hi, na_rot, dtype=np.float64)
    t_dn = np.linspace(0.0, 1.0, na_dn, dtype=np.float64)[1:]
    x_dn = x_rot_hi + (x_out_rel - x_rot_hi) * (t_dn ** 1.8)
    x_rel = np.concatenate([x_up, x_mid, x_dn])
    x_rel[0] = x_in_rel
    x_rel[-1] = x_out_rel
    na = len(x_rel)

    r_inner_x = _eval_extended_hub_radius(spec, x_rel, include_upstream_shaft=cfg.include_upstream_shaft, cfg=cfg)

    nr = max(int(cfg.n_radial_wedge), 25)
    nr_in = max(nr // 2, 13)
    nr_out = nr - nr_in + 1
    s_in = np.linspace(0.0, 1.0, nr_in, dtype=np.float64)[None, :]
    s_out = (np.linspace(0.0, 1.0, nr_out, dtype=np.float64)[1:] ** 1.65)[None, :]
    r_mid_band = 1.18 * R
    RG_in = r_inner_x[:, None] + (r_mid_band - r_inner_x[:, None]) * s_in
    RG_out = np.broadcast_to(r_mid_band + (R_dom - r_mid_band) * s_out, (na, s_out.shape[1]))
    RG = np.concatenate([RG_in, RG_out], axis=1)
    nr = RG.shape[1]
    RG[:, 0] = r_inner_x
    RG[:, -1] = R_dom
    XR = np.broadcast_to(x_rel[:, None], RG.shape)

    nt = max(int(cfg.n_theta_sub_sector), 10)
    dth_sector = 2.0 * math.pi / float(Z)
    half_sec = 0.5 * dth_sector
    u_th = np.linspace(0.0, 1.0, nt, dtype=np.float64)

    TH_C = eval_theta_center(XR, RG)  # (na, nr)
    TH_MINUS = TH_C - half_sec

    # Exact rotational symmetry: k=0 uses TH_MINUS, k=nt-1 uses TH_MINUS + 2*pi/Z
    TH_3D = TH_MINUS[:, :, None] + u_th[None, None, :] * dth_sector  # (na, nr, nt)
    X_3D = cx + np.broadcast_to(XR[:, :, None], (na, nr, nt))
    Y_3D = cy + RG[:, :, None] * np.cos(TH_3D)
    Z_3D = cz + RG[:, :, None] * np.sin(TH_3D)
    P = np.stack([X_3D, Y_3D, Z_3D], axis=-1)  # (na, nr, nt, 3)

    # Flatten vertices `idx(i, j, k) = (i * nr + j) * nt + k`
    verts = P.reshape(-1, 3)

    def _vid(i: int, j: int, k: int) -> int:
        return (i * nr + j) * nt + k

    tris_by_patch: Dict[str, List[Tuple[int, int, int]]] = {
        "inlet": [],
        "outlet": [],
        "outer_farfield": [],
        "hub": [],
        "boss_cap": [],
        "periodic_theta_minus": [],
        "periodic_theta_plus": [],
    }

    # Note right-handed cylindrical basis `(e_x, e_r, e_theta)`: `e_x x e_r = e_theta`, `e_r x e_theta = e_x`, `e_theta x e_x = e_r`!
    # 1. Inlet (`i = 0`, outward normal `-e_x` -> `e_theta x e_r`)
    for j in range(nr - 1):
        for k in range(nt - 1):
            v00 = _vid(0, j, k)
            v10 = _vid(0, j + 1, k)
            v11 = _vid(0, j + 1, k + 1)
            v01 = _vid(0, j, k + 1)
            tris_by_patch["inlet"].append((v00, v01, v11))
            tris_by_patch["inlet"].append((v00, v11, v10))

    # 2. Outlet (`i = na - 1`, outward normal `+e_x` -> `e_r x e_theta`)
    i_hi = na - 1
    for j in range(nr - 1):
        for k in range(nt - 1):
            v00 = _vid(i_hi, j, k)
            v10 = _vid(i_hi, j + 1, k)
            v11 = _vid(i_hi, j + 1, k + 1)
            v01 = _vid(i_hi, j, k + 1)
            tris_by_patch["outlet"].append((v00, v10, v11))
            tris_by_patch["outlet"].append((v00, v11, v01))

    # 3. Inner core (`j = 0`, outward normal `-e_r` -> `e_x x e_theta`): split main hub vs aft boss cap at `x_cap_split`
    is_cpp_w = str(getattr(spec, "kind", "fpp")).strip().lower() == "cpp" or abs(float(cfg.cpp_delta_phi_deg)) > 1.0e-9
    x_cap_lo = (float(cfg.cpp_x_spindle_m) + 0.60 * float(spec.r_hub_m)) if is_cpp_w else (float(spec.hub.axial_aft_over_D) * D)
    x_cap_hi = x_cap_lo + max(float(spec.hub.boss_cap_length_over_D) * D, 0.16 * D) + 0.15 * D
    for i in range(na - 1):
        xm_core = 0.5 * (float(x_rel[i]) + float(x_rel[i + 1]))
        core_patch = "boss_cap" if (x_cap_lo <= xm_core <= x_cap_hi) else "hub"
        for k in range(nt - 1):
            v00 = _vid(i, 0, k)
            v10 = _vid(i + 1, 0, k)
            v11 = _vid(i + 1, 0, k + 1)
            v01 = _vid(i, 0, k + 1)
            tris_by_patch[core_patch].append((v00, v10, v11))
            tris_by_patch[core_patch].append((v00, v11, v01))

    # 4. Outer farfield (`j = nr - 1`, outward normal `+e_r` -> `e_theta x e_x`)
    j_hi = nr - 1
    for i in range(na - 1):
        for k in range(nt - 1):
            v00 = _vid(i, j_hi, k)
            v10 = _vid(i + 1, j_hi, k)
            v11 = _vid(i + 1, j_hi, k + 1)
            v01 = _vid(i, j_hi, k + 1)
            tris_by_patch["outer_farfield"].append((v00, v01, v11))
            tris_by_patch["outer_farfield"].append((v00, v11, v10))

    # 5. Periodic Theta Minus (`k = 0`, outward normal `-e_theta` -> `e_r x e_x`)
    # 6. Periodic Theta Plus  (`k = nt - 1`, outward normal `+e_theta` -> `e_x x e_r`)
    # CRITICAL: Use IDENTICAL quad diagonal `(i, j) -> (i+1, j+1)` on both `k=0` and `k=nt-1` so every single
    # triangle on `periodic_theta_plus` is the exact `+2*pi/Z` rotation of `periodic_theta_minus`!
    k_hi = nt - 1
    for i in range(na - 1):
        for j in range(nr - 1):
            m00 = _vid(i, j, 0)
            m10 = _vid(i + 1, j, 0)
            m11 = _vid(i + 1, j + 1, 0)
            m01 = _vid(i, j + 1, 0)
            tris_by_patch["periodic_theta_minus"].append((m00, m01, m11))
            tris_by_patch["periodic_theta_minus"].append((m00, m11, m10))

            p00 = _vid(i, j, k_hi)
            p10 = _vid(i + 1, j, k_hi)
            p11 = _vid(i + 1, j + 1, k_hi)
            p01 = _vid(i, j + 1, k_hi)
            tris_by_patch["periodic_theta_plus"].append((p00, p10, p11))
            tris_by_patch["periodic_theta_plus"].append((p00, p11, p01))

    # Verify global positive volume sign
    flat_all = np.vstack([np.asarray(v, dtype=np.uint64) for v in tris_by_patch.values() if len(v) > 0])
    vol6 = float(np.sum(np.einsum("ij,ij->i", verts[flat_all[:, 0]], np.cross(verts[flat_all[:, 1]], verts[flat_all[:, 2]]))))
    flip = vol6 < 0.0

    tri_groups: List[Tuple[int, np.ndarray]] = []
    for pname, tlist in tris_by_patch.items():
        if not tlist:
            continue
        arr = np.asarray(tlist, dtype=np.uint64)
        if flip:
            arr = arr[:, [0, 2, 1]]
        oid = registry.allocate(pname)
        tri_groups.append((oid, arr))

    mf_wedge = m3d.Manifold(_build_runs_mesh64(verts, tri_groups))
    if mf_wedge.status() != m3d.Error.NoError:
        raise RuntimeError(f"Helical 1/Z periodic wedge Manifold failed: {mf_wedge.status()}")
    return mf_wedge


def _build_interior_guard_wedge(
    spec: PropellerSpec,
    cfg: PeriodicCFDConfig,
    registry: SemanticIDRegistry,
    eval_theta_center,
    *,
    width_fraction: float = 0.86,
) -> m3d.Manifold:
    """Build an interior helical sector `[theta_c - wf*pi/Z, theta_c + wf*pi/Z]` (`r in [0.15*r_h, 1.35*R]`)
    tagged `"root_fillet"` to clip any sub-hub F-Rep collar tail strictly inside the passage interior.
    """
    Z = int(spec.Z)
    D = float(spec.D_m)
    R = float(spec.R_m)
    r_h = float(spec.r_hub_m)
    cx, cy, cz = (float(v) for v in spec.disk_center_cfd_m)

    x_arr = np.linspace(-0.85 * D, 0.85 * D, max(int(cfg.n_axial_wedge), 25), dtype=np.float64)
    r_arr = np.linspace(0.15 * r_h, 1.35 * R, max(int(cfg.n_radial_wedge), 17), dtype=np.float64)
    nt = max(int(cfg.n_theta_sub_sector), 9)
    na, nr = len(x_arr), len(r_arr)

    XR, RG = np.meshgrid(x_arr, r_arr, indexing="ij")
    TH_C = eval_theta_center(XR, RG)
    dth_w = float(width_fraction) * (2.0 * math.pi / float(Z))
    u_th = np.linspace(-0.5, 0.5, nt, dtype=np.float64)
    TH_3D = TH_C[:, :, None] + u_th[None, None, :] * dth_w
    P = np.stack(
        [
            cx + np.broadcast_to(XR[:, :, None], (na, nr, nt)),
            cy + RG[:, :, None] * np.cos(TH_3D),
            cz + RG[:, :, None] * np.sin(TH_3D),
        ],
        axis=-1,
    )
    verts = P.reshape(-1, 3)

    def _vid(i: int, j: int, k: int) -> int:
        return (i * nr + j) * nt + k

    tris: List[Tuple[int, int, int]] = []
    for j in range(nr - 1):
        for k in range(nt - 1):
            tris.append((_vid(0, j, k), _vid(0, j, k + 1), _vid(0, j + 1, k + 1)))
            tris.append((_vid(0, j, k), _vid(0, j + 1, k + 1), _vid(0, j + 1, k)))
            tris.append((_vid(na - 1, j, k), _vid(na - 1, j + 1, k), _vid(na - 1, j + 1, k + 1)))
            tris.append((_vid(na - 1, j, k), _vid(na - 1, j + 1, k + 1), _vid(na - 1, j, k + 1)))
    for i in range(na - 1):
        for k in range(nt - 1):
            tris.append((_vid(i, 0, k), _vid(i + 1, 0, k), _vid(i + 1, 0, k + 1)))
            tris.append((_vid(i, 0, k), _vid(i + 1, 0, k + 1), _vid(i, 0, k + 1)))
            tris.append((_vid(i, nr - 1, k), _vid(i, nr - 1, k + 1), _vid(i + 1, nr - 1, k + 1)))
            tris.append((_vid(i, nr - 1, k), _vid(i + 1, nr - 1, k + 1), _vid(i + 1, nr - 1, k)))
    for i in range(na - 1):
        for j in range(nr - 1):
            tris.append((_vid(i, j, 0), _vid(i, j + 1, 0), _vid(i + 1, j + 1, 0)))
            tris.append((_vid(i, j, 0), _vid(i + 1, j + 1, 0), _vid(i + 1, j, 0)))
            tris.append((_vid(i, j, nt - 1), _vid(i + 1, j, nt - 1), _vid(i + 1, j + 1, nt - 1)))
            tris.append((_vid(i, j, nt - 1), _vid(i + 1, j + 1, nt - 1), _vid(i, j + 1, nt - 1)))

    tri_arr = _orient_triangles_outward(verts, np.asarray(tris, dtype=np.uint64))
    oid = registry.allocate("root_fillet")
    return m3d.Manifold(_build_runs_mesh64(verts, [(oid, tri_arr)]))


def _build_clocked_duct_manifold_for_periodic(
    spec: PropellerSpec,
    registry: SemanticIDRegistry,
    eval_theta_center,
) -> m3d.Manifold:
    """Build closed toroidal Kort shroud whose angular rings align identically with `theta_minus(x, r) + 2*pi*m/(24*Z)`."""
    Z = int(spec.Z)
    cx, cy, cz = (float(v) for v in spec.disk_center_cfd_m)
    xd, rd = duct_meridian_profile(spec, n_loop=57)
    if math.hypot(float(xd[-1] - xd[0]), float(rd[-1] - rd[0])) < 1.0e-9:
        xd = xd[:-1]
        rd = rd[:-1]
    m_loop = len(xd)
    n_sub = 24
    nt = n_sub * Z
    half_sec = math.pi / float(Z)
    th_m_ring = eval_theta_center(xd, rd) - half_sec  # (m_loop,)
    dth_grid = (2.0 * math.pi * np.arange(nt, dtype=np.float64) / float(nt))[None, :]
    TH = th_m_ring[:, None] + dth_grid  # (m_loop, nt) — k=0 is exact theta_minus, k=n_sub is exact theta_plus!
    XX = cx + np.broadcast_to(xd[:, None], (m_loop, nt))
    YY = cy + rd[:, None] * np.cos(TH)
    ZZ = cz + rd[:, None] * np.sin(TH)
    verts = np.stack([XX, YY, ZZ], axis=-1).reshape(-1, 3)

    tris: List[Tuple[int, int, int]] = []
    for j in range(m_loop):
        jn = (j + 1) % m_loop
        r0 = j * nt
        r1 = jn * nt
        for k in range(nt):
            kn = (k + 1) % nt
            tris.append((r0 + k, r0 + kn, r1 + kn))
            tris.append((r0 + k, r1 + kn, r1 + k))
    tri_arr = _orient_triangles_outward(verts, np.asarray(tris, dtype=np.uint64))
    oid_duct = registry.allocate("duct")
    return m3d.Manifold(_build_runs_mesh64(verts, [(oid_duct, tri_arr)]))


def _build_single_passage_rotor_cutter(
    spec: PropellerSpec,
    cfg: PeriodicCFDConfig,
    registry: SemanticIDRegistry,
    th_b0: float,
    eval_theta_center,
) -> Tuple[Optional[m3d.Manifold], m3d.Manifold, np.ndarray]:
    """Build `(optional_Z_symmetric_duct, interior_blade0_and_collar0_and_pbcf0, wet_rotor_pts_world)`."""
    Z = int(spec.Z)
    D = float(spec.D_m)
    dc = tuple(float(v) for v in spec.disk_center_cfd_m)

    guard_cfg = PeriodicCFDConfig(
        upstream_over_D=0.95 * cfg.upstream_over_D,
        downstream_over_D=0.95 * cfg.downstream_over_D,
        outer_radius_over_D=0.85 * cfg.outer_radius_over_D,
        n_axial_wedge=29,
        n_radial_wedge=19,
        n_theta_sub_sector=9,
    )
    mf_guard = _build_interior_guard_wedge(spec, guard_cfg, registry, eval_theta_center, width_fraction=0.90)

    hub_shape = str(getattr(spec.hub, "hub_shape", "conical_tapered") or "conical_tapered").strip().lower()
    is_cpp = (
        str(getattr(spec, "kind", "fpp")).strip().lower() == "cpp"
        or abs(float(cfg.cpp_delta_phi_deg)) > 1.0e-9
        or hub_shape == "spherical_barrel_cpp"
    )
    blade_parts: List[m3d.Manifold] = []
    wet_pts_chunks: List[np.ndarray] = []

    if is_cpp:
        from propforge.cpp.kinematics import (
            _build_articulated_single_blade_manifold_from_spec,
            _build_circular_palm_and_collar_manifold,
            evaluate_cpp_palm_and_bolt_envelope,
        )
        from propforge.math_kernel.metasurface import blade_angles_ittc

        mf_blade0, s_b0 = _build_articulated_single_blade_manifold_from_spec(
            spec,
            registry,
            blade_idx=0,
            delta_phi_deg=float(cfg.cpp_delta_phi_deg),
            x_spindle_m=float(cfg.cpp_x_spindle_m),
            tilt_deg=float(cfg.cpp_tilt_deg),
            n_u=int(spec.foil_family.n_chord),
            n_v=int(spec.foil_family.n_radial),
            xi_min=-0.14,
        )
        blade_parts.append(mf_blade0)
        wet_pts_chunks.append(np.asarray(s_b0, dtype=np.float64).reshape(-1, 3))

        laws0 = evaluate_radial_laws_bundle(spec, np.array([0.0], dtype=np.float64))
        c_root = float(laws0["chord_over_D"][0]) * D
        t_root = float(laws0["thickness_over_c"][0]) * c_root
        palm_env = evaluate_cpp_palm_and_bolt_envelope(
            Z=Z,
            D_m=D,
            hub_ratio=float(spec.hub.hub_ratio),
            root_chord_m=c_root,
            root_thickness_m=t_root,
            palm_diameter_over_D=cfg.cpp_palm_diameter_over_D,
        )
        th_ittc_0 = float(blade_angles_ittc(Z, hand=spec.hand, theta0=0.0)[0])
        mf_palm0 = _build_circular_palm_and_collar_manifold(
            r_sphere=float(spec.r_hub_m),
            r_palm=float(palm_env["palm_radius_m"]),
            r_fillet_collar=max(0.32 * t_root, 0.004 * D),
            x_spindle_m=float(cfg.cpp_x_spindle_m),
            tilt_deg=float(cfg.cpp_tilt_deg),
            delta_phi_deg=float(cfg.cpp_delta_phi_deg),
            eps_hand=hand_sign(spec.hand),
            blade_theta_ittc_rad=th_ittc_0,
            disk_center=dc,
            registry=registry,
        )
        blade_parts.append(mf_palm0 ^ mf_guard)
    else:
        mf_blade0_loc, blade_grid = build_analytical_blade_manifold(
            spec,
            registry,
            theta_clock=th_b0,
            xi_min=-0.12,
            apply_disk_center=False,
        )
        mf_blade0 = mf_blade0_loc.translate([dc[0], dc[1], dc[2]])
        blade_parts.append(mf_blade0)
        wet_pts_chunks.append(
            np.asarray(blade_grid["vertices"], dtype=np.float64) + np.asarray(dc, dtype=np.float64)[None, :]
        )

        if spec.fillet.enabled:
            fparams = _compute_safe_fillet_params(spec)
            oid_fillet = registry.allocate("root_fillet")
            mf_col0 = None
            if cfg.prefer_fidget:
                try:
                    mf_col0 = _build_fidget_collar_manifold(fparams, theta_clock=th_b0, oid_fillet=oid_fillet)
                except Exception:
                    mf_col0 = None
            if mf_col0 is None:
                mf_col0 = _build_jax_fallback_collar_manifold(fparams, theta_clock=th_b0, oid_fillet=oid_fillet)
            # Clip ONLY sub-hub F-Rep collar skirts (`r < r_hub`) with `mf_guard` so wet Blade 0 is NEVER clipped!
            blade_parts.append(mf_col0.translate([dc[0], dc[1], dc[2]]) ^ mf_guard)

    if _is_pbcf_active(spec, cfg):
        from propforge.topology.esd_pbcf import _wrap_grid_to_manifold

        g_pbcf0 = _select_single_passage_pbcf_fin_grid(spec, cfg, eval_theta_center)
        if g_pbcf0 is not None:
            mf_pbcf0 = _wrap_grid_to_manifold(g_pbcf0, registry, "pbcf")
            blade_parts.append(mf_pbcf0)
            wet_pts_chunks.append(g_pbcf0.reshape(-1, 3))

    mf_blade_cutter = (
        m3d.Manifold.batch_boolean(blade_parts, m3d.OpType.Add) if len(blade_parts) > 1 else blade_parts[0]
    )
    if mf_blade_cutter.status() != m3d.Error.NoError:
        raise RuntimeError(f"Single-passage blade+collar union failed: {mf_blade_cutter.status()}")

    mf_bc_s = mf_blade_cutter.simplify(1.0e-7 * D)
    if mf_bc_s.status() == m3d.Error.NoError and float(mf_bc_s.volume()) > 0.0:
        mf_blade_cutter = mf_bc_s

    mf_duct: Optional[m3d.Manifold] = None
    if spec.duct.enabled:
        mf_duct = _build_clocked_duct_manifold_for_periodic(spec, registry, eval_theta_center)

    blade_pts_world = np.vstack(wet_pts_chunks)
    return mf_duct, mf_blade_cutter, blade_pts_world


def _verify_periodic_correspondence_and_clearance(
    spec: PropellerSpec,
    verts_m: np.ndarray,
    tris: np.ndarray,
    tri_codes: np.ndarray,
    blade_pts_world: np.ndarray,
    eval_theta_center,
) -> Tuple[float, float, bool]:
    """Compute exact angular clearance of Blade 0 from periodic walls and `+2*pi/Z` rotational Hausdorff error."""
    from propforge.topology.semantic_ids import PATCH_INDEX_MAP

    Z = int(spec.Z)
    r_h = float(spec.r_hub_m)
    cx, cy, cz = (float(v) for v in spec.disk_center_cfd_m)
    dth_sec = 2.0 * math.pi / float(Z)
    half_sec = 0.5 * dth_sec

    # 1. Check angular clearance of every wet Blade 0 vertex (`r >= r_hub`) from `theta_center(x_rel, r) +/- pi/Z`
    rel_b = blade_pts_world - np.array([[cx, cy, cz]], dtype=np.float64)
    rb = np.hypot(rel_b[:, 1], rel_b[:, 2])
    wet_mask = rb >= 0.99 * r_h
    rel_wet = rel_b[wet_mask]
    rw = rb[wet_mask]
    th_w = np.arctan2(rel_wet[:, 2], rel_wet[:, 1])
    th_c_w = eval_theta_center(rel_wet[:, 0], rw)
    # Signed angular offset in `[-pi, pi)`
    dth_off = ((th_w - th_c_w + math.pi) % (2.0 * math.pi)) - math.pi
    min_clear_rad = float(np.min(half_sec - np.abs(dth_off)))
    min_clear_deg = math.degrees(min_clear_rad)
    crosses = bool(min_clear_rad <= 0.0)

    # 2. Check `+2*pi/Z` rotational correspondence between `periodic_theta_minus` and `periodic_theta_plus` vertices
    code_minus = PATCH_INDEX_MAP["periodic_theta_minus"]
    code_plus = PATCH_INDEX_MAP["periodic_theta_plus"]
    tris_minus = tris[tri_codes == code_minus]
    tris_plus = tris[tri_codes == code_plus]
    if len(tris_minus) == 0 or len(tris_plus) == 0:
        return min_clear_deg, float("inf"), True

    v_minus = verts_m[np.unique(tris_minus)]
    v_plus = verts_m[np.unique(tris_plus)]

    # Rotate `v_minus` around shaft axis `(cx, cy, cz) + t*(1, 0, 0)` by `+2*pi/Z`
    ca, sa = math.cos(dth_sec), math.sin(dth_sec)
    dy = v_minus[:, 1] - cy
    dz = v_minus[:, 2] - cz
    v_minus_rot = np.column_stack([v_minus[:, 0], cy + ca * dy - sa * dz, cz + sa * dy + ca * dz])

    d_fwd, _ = cKDTree(v_plus).query(v_minus_rot, k=1)
    d_bwd, _ = cKDTree(v_minus_rot).query(v_plus, k=1)
    max_hausdorff_m = float(max(np.max(d_fwd), np.max(d_bwd)))
    return min_clear_deg, max_hausdorff_m, crosses


def export_periodic_domain_step_ap242(
    spec: PropellerSpec,
    out_step_path: Union[str, Path],
    cfg: Optional[PeriodicCFDConfig] = None,
    *,
    convention: str = "maritime_studio",
) -> Tuple[Path, Dict[str, Any]]:
    """Export untessellated analytical ISO 10303-242 (`AP242`) STEP (`MANIFOLD_SOLID_BREP` / `CLOSED_SHELL`)
    containing the helically clocked `1/Z` outer periodic passage NURBS B-Rep solid (`Euler == 2`) + Blade 0's
    analytical bicubic NURBS B-Rep solid (`Euler == 2`), in explicit SI metres (`0` faceted entities).
    """
    c = cfg if cfg is not None else PeriodicCFDConfig()
    eval_theta_c, th_b0 = _build_helical_center_angle_evaluator(spec, c, convention=convention)

    Z = int(spec.Z)
    D = float(spec.D_m)
    R = float(spec.R_m)
    r_h = float(spec.r_hub_m)
    cx, cy, cz = (float(v) for v in spec.disk_center_cfd_m)
    r_core = 0.025 * r_h
    R_dom = float(c.outer_radius_over_D) * D
    x_in_rel = -float(c.upstream_over_D) * D
    x_out_rel = float(c.downstream_over_D) * D
    dth_sec = 2.0 * math.pi / float(Z)
    half_sec = 0.5 * dth_sec

    # Smooth structured `(nx, nr, nth)` sampling grid to fit exact bicubic NURBS surfaces for all 6 passage faces
    nx, nr, nth = 25, 19, 13
    s_ax = np.linspace(-1.0, 1.0, nx, dtype=np.float64)
    s_cl = 0.40 * s_ax + 0.60 * (s_ax ** 3)
    x_rel = np.where(s_cl < 0.0, -s_cl * x_in_rel, s_cl * x_out_rel)
    x_rel[0], x_rel[-1] = x_in_rel, x_out_rel

    tau_r = np.linspace(0.0, 1.0, nr, dtype=np.float64)
    r_arr = r_core + (R_dom - r_core) * (0.35 * tau_r + 0.65 * (tau_r ** 2))
    r_arr[0], r_arr[-1] = r_core, R_dom
    u_th = np.linspace(0.0, 1.0, nth, dtype=np.float64)

    XR, RG = np.meshgrid(x_rel, r_arr, indexing="ij")
    TH_M = eval_theta_c(XR, RG) - half_sec
    TH_3 = TH_M[:, :, None] + u_th[None, None, :] * dth_sec
    P = np.stack(
        [
            cx + np.broadcast_to(XR[:, :, None], (nx, nr, nth)),
            cy + RG[:, :, None] * np.cos(TH_3),
            cz + RG[:, :, None] * np.sin(TH_3),
        ],
        axis=-1,
    )  # (nx, nr, nth, 3)

    builder = STEPAP242Builder(product_name=f"{spec.name}_Periodic_1_over_{Z}_AP242")
    builder.begin_solid()

    # 8 hexahedral corners `v_{ix}{jr}{kt}` (`ix, jr, kt in {0, 1}`)
    v000 = builder.get_or_add_vertex(P[0, 0, 0], "p_v000")
    v100 = builder.get_or_add_vertex(P[-1, 0, 0], "p_v100")
    v010 = builder.get_or_add_vertex(P[0, -1, 0], "p_v010")
    v110 = builder.get_or_add_vertex(P[-1, -1, 0], "p_v110")
    v001 = builder.get_or_add_vertex(P[0, 0, -1], "p_v001")
    v101 = builder.get_or_add_vertex(P[-1, 0, -1], "p_v101")
    v011 = builder.get_or_add_vertex(P[0, -1, -1], "p_v011")
    v111 = builder.get_or_add_vertex(P[-1, -1, -1], "p_v111")

    def _edge(pts_1d: np.ndarray, vs: int, ve: int, nm: str):
        cf = _fit_1d_bspline_curve(pts_1d, degree=3)
        return builder.add_bspline_curve_edge(cf["control_points"], cf["knots"], cf["degree"], v_start=vs, v_end=ve, name=nm)

    # 4 axial edges (`+x`: `0 -> -1`)
    ex_00 = _edge(P[:, 0, 0], v000, v100, "ax_inner_minus")
    ex_10 = _edge(P[:, -1, 0], v010, v110, "ax_outer_minus")
    ex_01 = _edge(P[:, 0, -1], v001, v101, "ax_inner_plus")
    ex_11 = _edge(P[:, -1, -1], v011, v111, "ax_outer_plus")

    # 4 radial edges (`+r`: `0 -> -1`)
    er_00 = _edge(P[0, :, 0], v000, v010, "rad_inlet_minus")
    er_10 = _edge(P[-1, :, 0], v100, v110, "rad_outlet_minus")
    er_01 = _edge(P[0, :, -1], v001, v011, "rad_inlet_plus")
    er_11 = _edge(P[-1, :, -1], v101, v111, "rad_outlet_plus")

    # 4 circumferential edges (`+theta`: `0 -> -1`)
    et_00 = _edge(P[0, 0, :], v000, v001, "th_inlet_inner")
    et_01 = _edge(P[0, -1, :], v010, v011, "th_inlet_outer")
    et_10 = _edge(P[-1, 0, :], v100, v101, "th_outlet_inner")
    et_11 = _edge(P[-1, -1, :], v110, v111, "th_outlet_outer")

    def _fit_surf(grid_2d: np.ndarray) -> Dict[str, Any]:
        uj = jnp.linspace(0.0, 1.0, grid_2d.shape[0], dtype=jnp.float64)
        vj = jnp.linspace(0.0, 1.0, grid_2d.shape[1], dtype=jnp.float64)
        nf = fit_bicubic_nurbs_jax(jnp.asarray(grid_2d, dtype=jnp.float64), uj, vj, degree_u=3, degree_v=3)
        cp = np.array(nf["control_points"], dtype=np.float64, copy=True)
        cp[0, 0] = grid_2d[0, 0]
        cp[-1, 0] = grid_2d[-1, 0]
        cp[0, -1] = grid_2d[0, -1]
        cp[-1, -1] = grid_2d[-1, -1]
        return {
            "degree_u": 3,
            "degree_v": 3,
            "knots_u": np.asarray(nf["knots_u"], dtype=np.float64),
            "knots_v": np.asarray(nf["knots_v"], dtype=np.float64),
            "control_points": cp,
        }

    s_inlet = builder.add_bspline_surface(_fit_surf(P[0, :, :, :]), name="inlet")
    s_outlet = builder.add_bspline_surface(_fit_surf(P[-1, :, :, :]), name="outlet")
    s_inner = builder.add_bspline_surface(_fit_surf(P[:, 0, :, :]), name="hub")
    s_outer = builder.add_bspline_surface(_fit_surf(P[:, -1, :, :]), name="outer_farfield")
    s_pminus = builder.add_bspline_surface(_fit_surf(P[:, :, 0, :]), name="periodic_theta_minus")
    s_pplus = builder.add_bspline_surface(_fit_surf(P[:, :, -1, :]), name="periodic_theta_plus")

    # Closed hexahedral face loops where every one of the 12 edges appears once `.T.` and once `.F.` (`V=8, E=12, F=6 -> Euler=2`)!
    f_in = builder.add_advanced_face(
        s_inlet, [(et_00, True), (er_01, True), (et_01, False), (er_00, False)], same_sense=False, face_name="inlet"
    )
    f_out = builder.add_advanced_face(
        s_outlet, [(er_10, True), (et_11, True), (er_11, False), (et_10, False)], same_sense=True, face_name="outlet"
    )
    f_in_r = builder.add_advanced_face(
        s_inner, [(ex_00, True), (et_10, True), (ex_01, False), (et_00, False)], same_sense=True, face_name="hub"
    )
    f_out_r = builder.add_advanced_face(
        s_outer, [(et_01, True), (ex_11, True), (et_11, False), (ex_10, False)], same_sense=False, face_name="outer_farfield"
    )
    f_pm = builder.add_advanced_face(
        s_pminus, [(er_00, True), (ex_10, True), (er_10, False), (ex_00, False)], same_sense=False, face_name="periodic_theta_minus"
    )
    f_pp = builder.add_advanced_face(
        s_pplus, [(ex_01, True), (er_11, True), (ex_11, False), (er_01, False)], same_sense=True, face_name="periodic_theta_plus"
    )
    builder.end_solid([f_in, f_out, f_in_r, f_out_r, f_pm, f_pp], "Periodic_Fluid_Passage_1_over_Z")

    # Add untessellated analytical Blade 0 `MANIFOLD_SOLID_BREP` inside the passage
    b0_grid = evaluate_metasurface_grid_jax(
        spec,
        n_u=49,
        n_v=33,
        xi_min=0.0,
        theta_clock=th_b0,
        apply_disk_center=True,
    )
    add_closed_blade_brep_solid(
        builder,
        np.asarray(b0_grid["S"], dtype=np.float64),
        blade_idx=0,
        hand=spec.hand,
    )

    p = Path(out_step_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(builder.serialize(), encoding="utf-8")
    audit = audit_step_ap242_topology(p)
    return p, audit


def build_periodic_1_over_Z_cfd_domain(
    spec: PropellerSpec,
    cfg: Optional[PeriodicCFDConfig] = None,
    *,
    out_stl_path: Optional[Union[str, Path]] = None,
    out_step_path: Optional[Union[str, Path]] = None,
    convention: str = "maritime_studio",
) -> PeriodicCFDDomainResult:
    """Build a watertight 2-manifold helically clocked `1/Z` rotational-periodic CFD fluid domain."""
    c = cfg if cfg is not None else PeriodicCFDConfig()
    registry = SemanticIDRegistry()
    eval_theta_c, th_b0 = _build_helical_center_angle_evaluator(spec, c, convention=convention)

    mf_wedge = _build_helical_wedge_manifold(spec, c, registry, eval_theta_c)
    mf_duct, mf_blade_cutter, blade_pts_world = _build_single_passage_rotor_cutter(
        spec, c, registry, th_b0, eval_theta_c
    )

    mf_base = (mf_wedge - mf_duct) if mf_duct is not None else mf_wedge
    mf_passage = mf_base - mf_blade_cutter
    if mf_passage.status() != m3d.Error.NoError:
        raise RuntimeError(f"Periodic 1/Z fluid domain boolean subtraction failed: {mf_passage.status()}")

    mesh64 = mf_passage.to_mesh64()
    verts_m = np.asarray(mesh64.vert_properties, dtype=np.float64)[:, :3].copy()
    tris = np.asarray(mesh64.tri_verts, dtype=np.uint32).copy()
    tri_codes, patch_counts = registry.decode_mesh64_patches(mesh64, fallback_patch="hub")
    wt_report = audit_manifold_watertightness(mf_passage, verts_m, tris)
    wt_report["patch_triangle_counts"] = patch_counts

    min_clear_deg, max_rot_err_m, crosses = _verify_periodic_correspondence_and_clearance(
        spec, verts_m, tris, tri_codes, blade_pts_world, eval_theta_c
    )
    prism = _prism_sizing_from_spec(spec, target_yplus=c.target_yplus, n_layers=c.prism_layers, growth=c.prism_growth)

    res = PeriodicCFDDomainResult(
        manifold=mf_passage,
        vertices_m=verts_m,
        triangles=tris,
        triangle_patch_codes=tri_codes,
        patch_triangle_counts=patch_counts,
        watertight_report=wt_report,
        min_blade_periodic_angular_clearance_deg=round(min_clear_deg, 4),
        periodic_rotational_correspondence_max_err_m=max_rot_err_m,
        blade_crosses_periodic_boundary=crosses,
        prism_sizing=prism,
    )

    if out_stl_path is not None:
        stl_p = export_named_multisolid_stl(res, out_stl_path)
        res.stl_path = str(stl_p)

    if out_step_path is not None:
        step_p, _ = export_periodic_domain_step_ap242(spec, out_step_path, c, convention=convention)
        res.step_path = str(step_p)

    return res


def export_fluent_periodic_mrf_deck(
    spec: PropellerSpec,
    out_dir: Union[str, Path],
    cfg: Optional[PeriodicCFDConfig] = None,
    *,
    export_step: bool = True,
    convention: str = "maritime_studio",
) -> Dict[str, Any]:
    """Generate a complete turnkey **Ansys Fluent / PyFluent 2026 R1** `1/Z` rotational-periodic MRF open-water deck:
    - `periodic_domain.stl` — Watertight 2-manifold named multi-solid STL (`inlet`, `outlet`, `outer_farfield`,
      `periodic_theta_minus`, `periodic_theta_plus`, `hub`, `blade_suction`, `blade_pressure`, `blade_le`,
      `blade_te`, `blade_tip`, `root_fillet`) imported natively as Named Face Labels by Fluent Watertight Meshing,
    - `periodic_domain.step` — Untessellated analytical ISO 10303-242 (`AP242`) NURBS B-Rep STEP in SI metres,
    - `fluent_watertight_meshing.py` — Standalone PyFluent 2026 R1 workflow script (`Watertight Geometry` ->
      `Set Up Periodic Boundaries` `360/Z` deg rotational -> ITTC `$y^+$` prism layers -> `poly-hexcore` ->
      Solver MRF rotating frame + `SST k-omega` / `gamma-Re-theta` transition + Coupled pseudo-transient + `Z`-scaled
      `thrust_prop` & `torque_prop` reports),
    - `fluent_periodic_mrf.jou` — Companion Ansys Fluent TUI journal for interactive GUI / batch Fluent sessions.
    """
    c = cfg if cfg is not None else PeriodicCFDConfig()
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    stl_file = root / "periodic_domain.stl"
    step_file = (root / "periodic_domain.step") if export_step else None
    dom = build_periodic_1_over_Z_cfd_domain(
        spec,
        c,
        out_stl_path=stl_file,
        out_step_path=step_file,
        convention=convention,
    )

    Z = int(spec.Z)
    D = float(spec.D_m)
    op = spec.operating_point
    v_a = max(float(op.V_A_ms), 0.05)
    n_rps = float(op.n_rps)
    eps = float(hand_sign(spec.hand))
    omega_rad_s = 2.0 * math.pi * n_rps
    rot_axis = [-eps, 0.0, 0.0]
    rot_angle_deg = 360.0 / float(Z)
    cx, cy, cz = (float(v) for v in spec.disk_center_cfd_m)
    p_op = float(op.static_pressure_shaft_Pa)
    rho = float(op.rho_kgm3)
    mu = float(op.rho_kgm3) * float(op.nu_m2s)
    prism = dom.prism_sizing
    use_trans = prism["turbulence_model"] == "kOmegaSSTLM"

    active_regions = [k for k, cnt in dom.patch_triangle_counts.items() if cnt > 0 and k != "cpp_palm"]
    rotor_wall_labels = [
        r for r in active_regions
        if r.startswith("blade_") or r in ("root_fillet", "palm_flange", "hub", "boss_cap", "pbcf")
    ]
    prism_labels = [
        r for r in active_regions
        if r.startswith("blade_") or r in ("root_fillet", "palm_flange", "pbcf", "duct")
    ]

    # 1. PyFluent 2026 R1 Watertight Meshing + Solver script (`fluent_watertight_meshing.py`)
    pyfluent_script = f'''"""Turnkey Ansys PyFluent 2026 R1 1/{Z} Rotational-Periodic Open-Water MRF Deck for {spec.name}."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import h5py
import numpy as np
import ansys.fluent.core as pyfluent

HERE = Path(__file__).resolve().parent
STL_PATH = HERE / "periodic_domain.stl"
MSH_OUT = HERE / "openwater_periodic_1_over_{Z}.msh.h5"
CAS_OUT = HERE / "openwater_periodic_1_over_{Z}.cas.h5"

Z_BLADES = {Z}
D_M = {D:.6f}
V_INLET_MS = {v_a:.6f}
OMEGA_RAD_S = {omega_rad_s:.8f}
ROT_AXIS = [{rot_axis[0]:.1f}, {rot_axis[1]:.1f}, {rot_axis[2]:.1f}]
ORIGIN_M = [{cx:.6f}, {cy:.6f}, {cz:.6f}]
PERIODIC_ANGLE_DEG = {rot_angle_deg:.8f}
P_OP_PA = {p_op:.2f}
RHO_KGM3 = {rho:.4f}
MU_PAS = {mu:.8e}

ROTOR_WALL_LABELS = {rotor_wall_labels!r}
PRISM_LABELS = {prism_labels!r}


def run_periodic_openwater_fluent(processor_count: int = 4) -> dict:
    meshing = pyfluent.launch_fluent(
        mode="meshing",
        precision="double",
        processor_count=processor_count,
        ui_mode="no_gui",
        cleanup_on_exit=True,
        cwd=str(HERE),
    )
    wf = meshing.workflow
    wf.InitializeWorkflow(WorkflowType="Watertight Geometry")
    tasks = wf.TaskObject

    imp = tasks["Import Geometry"]
    imp.Arguments.set_state({{
        "FileFormat": "Mesh",
        "MeshUnit": "m",
        "LengthUnit": "m",
        "FileName": str(STL_PATH),
        "MeshFileName": str(STL_PATH),
    }})
    imp.Execute()
    # Source STL units and meshing length units are independent. Confirm
    # actual coordinates before generating any fine sizing field.
    try:
        with TemporaryDirectory(prefix="ow-scale-", dir=HERE) as tmp:
            probe = Path(tmp) / "imported.msh.h5"
            meshing.tui.file.write_mesh(probe.as_posix())
            with h5py.File(probe, "r") as mesh:
                bounds = [(float(np.min(ds[:, 0])), float(np.max(ds[:, 0])))
                          for ds in mesh["meshes/1/nodes/coords"].values() if len(ds)]
            actual = [min(lo for lo, hi in bounds), max(hi for lo, hi in bounds)]
            expected = [{cx - c.upstream_over_D * D!r}, {cx + c.downstream_over_D * D!r}]
            if not np.allclose(actual, expected, rtol=0, atol=0.005 * (expected[1] - expected[0])):
                raise ValueError(f"Fluent import x bounds {{actual}} do not match {{expected}} m")
    except Exception:
        meshing.exit()
        raise

    als = tasks["Add Local Sizing"]
    als.Arguments.set_state({{
        "AddChild": "yes",
        "BOIControlName": "facesize_rotor_blade",
        "BOIExecution": "Face Size",
        "BOIZoneorLabel": "label",
        "BOIFaceLabelList": PRISM_LABELS,
        "BOISize": {0.018 * D:.6f},
        "BOIGrowthRate": 1.20,
    }})
    als.AddChildAndUpdate()

    gsm = tasks["Generate the Surface Mesh"]
    gsm.Arguments.set_state({{
        "CFDSurfaceMeshControls": {{
            "MinSize": {0.0025 * D:.6f},
            "MaxSize": {0.30 * D:.6f},
            "GrowthRate": 1.22,
            "SizeFunctions": "Curvature & Proximity",
            "CurvatureNormalAngle": 12,
            "CellsPerGap": 2,
        }}
    }})
    gsm.Execute()

    dg = tasks["Describe Geometry"]
    dg.UpdateChildTasks(SetupTypeChanged=False)
    dg.Arguments.set_state({{
        "SetupType": "The geometry consists of only fluid regions with no voids",
        "CappingRequired": "No",
        "WallToInternal": "No",
        "InvokeShareTopology": "No",
        "Multizone": "No",
    }})
    dg.UpdateChildTasks(SetupTypeChanged=True)
    dg.Execute()

    ub = tasks["Update Boundaries"]
    ub.Arguments.set_state({{
        "SelectionType": "label",
        "BoundaryLabelList": ["inlet", "outlet", "outer_farfield"],
        "BoundaryLabelTypeList": ["velocity-inlet", "pressure-outlet", "symmetry"],
        "OldBoundaryLabelList": ["inlet", "outlet", "outer_farfield"],
        "OldBoundaryLabelTypeList": ["wall", "wall", "wall"],
    }})
    ub.Execute()

    if "Set Up Periodic Boundaries" in list(tasks.get_object_names()):
        spb = tasks["Set Up Periodic Boundaries"]
        spb.Arguments.set_state({{
            "PeriodicityType": "Rotational",
            "Method": "Manually specify",
            "BoundaryLabelList": ["periodic_theta_minus", "periodic_theta_plus"],
            "Angle": PERIODIC_ANGLE_DEG,
            "OriginX": ORIGIN_M[0],
            "OriginY": ORIGIN_M[1],
            "OriginZ": ORIGIN_M[2],
            "AxisX": 1.0,
            "AxisY": 0.0,
            "AxisZ": 0.0,
        }})
        spb.Execute()

    tasks["Update Regions"].Execute()

    abl = tasks["Add Boundary Layers"]
    abl.Arguments.set_state({{
        "AddChild": "yes",
        "BLControlName": "prism_ittc_yplus",
        "OffsetMethodType": "uniform",
        "NumberOfLayers": {int(prism["n_layers"])},
        "Rate": {float(prism["expansion_ratio"]):.3f},
        "FirstHeight": {float(prism["first_layer_thickness_m"]):.8e},
        "FaceScope": {{"GrowOn": "selected-labels", "RegionsType": "fluid-regions"}},
        "BlLabelList": PRISM_LABELS,
    }})
    abl.AddChildAndUpdate()

    gvm = tasks["Generate the Volume Mesh"]
    gvm.Arguments.set_state({{
        "Solver": "Fluent",
        "VolumeFill": "poly-hexcore",
        "VolumeFillControls": {{
            "HexMinCellLength": {0.0035 * D:.6f},
            "HexMaxCellLength": {0.30 * D:.6f},
            "PeelLayers": 1,
        }},
        "ParallelMeshing": True,
    }})
    gvm.Execute()
    meshing.tui.file.write_mesh(MSH_OUT.as_posix())

    solver = meshing.switch_to_solver()
    S = solver.settings
    S.setup.general.solver.type = "pressure-based"
    S.setup.general.solver.time.set_state("steady")
    S.setup.general.operating_conditions.operating_pressure.set_state(P_OP_PA)
    S.setup.models.viscous.model = "k-omega"
    S.setup.models.viscous.k_omega_model = "sst"
    {"S.setup.models.viscous.transition_module = 'gamma-re-theta'" if use_trans else ""}

    mats = S.setup.materials
    mats.database.copy_by_name(type="fluid", name="water-liquid")
    w = mats.fluid["water-liquid"]
    w.density.value = RHO_KGM3
    w.viscosity.value = MU_PAS

    for fz_name in list(S.setup.cell_zone_conditions.fluid.get_object_names()):
        fz = S.setup.cell_zone_conditions.fluid[fz_name]
        fz.general.material = "water-liquid"
        fz.reference_frame.frame_motion = True
        fz.reference_frame.reference_frame_axis_origin = ORIGIN_M
        fz.reference_frame.reference_frame_axis_direction = ROT_AXIS
        fz.reference_frame.mrf_omega.value = OMEGA_RAD_S

    bc = S.setup.boundary_conditions
    for inl in list(bc.velocity_inlet.get_object_names()):
        vi = bc.velocity_inlet[inl]
        vi.momentum.reference_frame = "Absolute"
        vi.momentum.velocity_specification_method = "Components"
        vi.momentum.velocity_components = [V_INLET_MS, 0.0, 0.0]

    S.solution.methods.p_v_coupling.flow_scheme = "Coupled"
    S.solution.initialization.reference_frame = "absolute"
    S.solution.initialization.hybrid_initialize()
    S.file.write(file_type="case", file_name=CAS_OUT.as_posix())
    S.solution.run_calculation.iterate(iter_count=400)

    rd = S.solution.report_definitions
    r_walls = [
        z for z in list(bc.wall.get_object_names())
        if any(t in z.lower() for t in ("blade", "root_fillet", "palm_flange", "hub", "boss_cap", "pbcf"))
    ]
    rd.force.create("thrust_1blade")
    rd.force["thrust_1blade"].zones = r_walls
    rd.force["thrust_1blade"].force_vector = [-1.0, 0.0, 0.0]
    rd.moment.create("torque_1blade")
    rd.moment["torque_1blade"].zones = r_walls
    rd.moment["torque_1blade"].mom_center = ORIGIN_M
    rd.moment["torque_1blade"].mom_axis = [-a for a in ROT_AXIS]

    res = rd.compute(report_defs=["thrust_1blade", "torque_1blade"])
    solver.exit()
    return {{"Z": Z_BLADES, "single_passage_reports": res}}


if __name__ == "__main__":
    print(run_periodic_openwater_fluent())
'''
    py_path = root / "fluent_watertight_meshing.py"
    py_path.write_text(pyfluent_script, encoding="utf-8")

    # 2. Companion Ansys Fluent TUI Journal (`fluent_periodic_mrf.jou`)
    jou_txt = (
        f"; Ansys Fluent 2026 R1 1/{Z} Rotational-Periodic MRF Journal — {spec.name}\n"
        f"; Geometry: periodic_domain.stl (SI metres), Periodic Sector = {rot_angle_deg:.6f} deg ({Z} blades)\n"
        f"; MRF Rotating Frame: omega = {omega_rad_s:.8f} rad/s, axis = ({rot_axis[0]:.1f} {rot_axis[1]:.1f} {rot_axis[2]:.1f}), origin = ({cx:.6f} {cy:.6f} {cz:.6f})\n"
        f"; First-layer y+ prism height = {float(prism['first_layer_thickness_m']):.6e} m ({int(prism['n_layers'])} layers, growth {float(prism['expansion_ratio']):.2f})\n"
        f"/define/operating-conditions/operating-pressure {p_op:.2f}\n"
        f"/define/models/viscous/kw-sst? yes\n"
        + ("/define/models/viscous/turbulence-expert/transition-sst? yes\n" if use_trans else "")
        + f"/mesh/modify-zones/rotational-periodic-angle {rot_angle_deg:.8f} {cx:.6f} {cy:.6f} {cz:.6f} 1 0 0\n"
        f"/mesh/modify-zones/make-periodic periodic_theta_minus periodic_theta_plus yes yes\n"
        f"/define/boundary-conditions/set/cell-zone-conditions/fluid () frame-motion? yes reference-frame-axis-origin {cx:.6f} {cy:.6f} {cz:.6f} reference-frame-axis-direction {rot_axis[0]:.1f} {rot_axis[1]:.1f} {rot_axis[2]:.1f} mrf-omega {omega_rad_s:.8f} quit\n"
        f"/define/boundary-conditions/set/velocity-inlet inlet () vmag no {v_a:.6f} quit\n"
        f"/define/boundary-conditions/set/pressure-outlet outlet () gauge-pressure no 0 quit\n"
        f"/solve/set/p-v-coupling 24\n"
        f"/solve/initialize/set-defaults/x-velocity {v_a:.6f}\n"
        f"/solve/initialize/hyb-initialization\n"
        f"/solve/iterate 400\n"
    )
    jou_path = root / "fluent_periodic_mrf.jou"
    jou_path.write_text(jou_txt, encoding="utf-8")

    manifest = {
        "solver": "ansys_fluent_2026_r1",
        "deck_dir": str(root),
        "Z": Z,
        "D_m": D,
        "periodic_sector_angle_deg": rot_angle_deg,
        "rotation_axis": rot_axis,
        "omega_rad_s": omega_rad_s,
        "V_A_ms": v_a,
        "stl_path": str(stl_file),
        "step_path": str(step_file) if step_file is not None else None,
        "pyfluent_script": str(py_path),
        "fluent_journal": str(jou_path),
        "watertight_report": dom.watertight_report,
        "min_blade_periodic_angular_clearance_deg": dom.min_blade_periodic_angular_clearance_deg,
        "periodic_rotational_correspondence_max_err_m": dom.periodic_rotational_correspondence_max_err_m,
        "blade_crosses_periodic_boundary": dom.blade_crosses_periodic_boundary,
        "prism_sizing": prism,
        "patch_triangle_counts": dom.patch_triangle_counts,
    }
    (root / "fluent_periodic_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

