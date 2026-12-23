"""Differentiable JAX + Coaxial Cylindrical Slicing Reverse-Engineering Fitter for Legacy Marine Propellers.

Converts legacy unstructured 3D meshes/scans (`.stl`, `.obj`), analytical NURBS B-Rep files (`.step`, `.stp`, `.3dm`),
or ISO 484 / ITTC radial offset tables (`.csv`, `.xlsx`, `.pff`) into live, JIT-draggable parametric twins:
1. `propforge.schema.PropellerSpec` (clamped cubic B-spline radial laws + CST foil weights `A_0..A_3`, `C_0..C_3`).
2. `hullres.blade.radial_nurbs.RadialNURBSParameters` + `hullres.blade.spec.BladeGeometry` ready for `< 50 ms`
   interactive dragging (`POST /api/blade/jit_drag`) and hybrid memetic optimization.

Target accuracy: `< 0.10 mm` 3D orthogonal point-to-surface RMS deviation on `D = 0.25 m` model-scale propellers
(`< 0.04% D` full scale), with 100% permissive pure-Python/JAX/SciPy/Trimesh dependencies and zero OpenCASCADE required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from propforge.cad_exchange.step_ap242 import parse_step_bspline_surfaces
from propforge.math_kernel.metasurface import (
    _eval_metasurface_uv_core,
    _extract_static_meta,
    blade_clocking_angles_math,
    evaluate_metasurface_grid_jax,
    hand_sign,
)
from propforge.math_kernel.nurbs_fit import averaged_clamped_knots_jax, evaluate_nurbs_grid_jax
from propforge.math_kernel.radial_laws import (
    _bspline_basis_matrix,
    radial_fairness_energy_bspline,
)
from propforge.schema.models import (
    ControlPointSpec,
    FoilFamilySpec,
    HubSpec,
    PropellerSpec,
    RadialLawsBundle,
    RadialLawSpec,
)

jax.config.update("jax_enable_x64", True)


@dataclass
class ReverseEngineeringResult:
    """Complete parametric reconstruction + 3D metrological RMS audit from a legacy propeller scan/CAD/table."""

    propforge_spec: PropellerSpec
    hullres_geometry: Any
    radial_nurbs_params: Any
    rms_error_m: float
    rms_error_mm: float
    max_error_mm: float
    p95_error_mm: float
    rms_over_D: float
    detected_Z: int
    detected_D_m: float
    detected_hub_ratio: float
    detected_hand: str
    extracted_stations: List[Dict[str, Any]]
    source_format: str


def _bernstein_matrix_np(t: np.ndarray, degree: int) -> np.ndarray:
    t_c = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    cols = [
        math.comb(degree, i) * (t_c ** i) * ((1.0 - t_c) ** (degree - i))
        for i in range(degree + 1)
    ]
    return np.column_stack(cols)


def _uniform_internal_knots(n_cp: int, degree: int = 3) -> List[float]:
    n_int = max(int(n_cp) - int(degree) - 1, 0)
    if n_int == 0:
        return []
    step = 1.0 / float(n_int + 1)
    return [round(step * (k + 1), 8) for k in range(n_int)]


def _fit_regularized_cubic_bspline(
    xi_samples: np.ndarray,
    y_samples: np.ndarray,
    *,
    n_cp: int = 6,
    reg_lambda: float = 1.0e-5,
    internal_knots: Optional[Sequence[float]] = None,
) -> Tuple[List[float], List[float]]:
    """Fit smooth clamped cubic (`p=3`) B-spline control points + internal knots with 1st/2nd-difference fairness."""
    xi_np = np.clip(np.asarray(xi_samples, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_samples, dtype=np.float64)

    if internal_knots is not None:
        int_knots = [float(k) for k in internal_knots]
        m = len(int_knots) + 4
    elif int(n_cp) == len(xi_np) and len(xi_np) >= 4:
        full_av = np.asarray(averaged_clamped_knots_jax(jnp.asarray(xi_np), degree=3), dtype=np.float64)
        int_knots = [float(k) for k in full_av[4:-4]]
        m = len(xi_np)
    else:
        m = max(int(n_cp), 5)
        x_lo = float(np.min(xi_np))
        x_hi = float(np.max(xi_np))
        n_int = m - 4
        if n_int > 0:
            int_knots = [
                round(float(v), 8)
                for v in np.linspace(x_lo + 0.22 * (x_hi - x_lo), x_hi - 0.18 * (x_hi - x_lo), n_int)
            ]
        else:
            int_knots = []

    full_knots = jnp.asarray([0.0, 0.0, 0.0, 0.0, *int_knots, 1.0, 1.0, 1.0, 1.0], dtype=jnp.float64)
    B = np.asarray(_bspline_basis_matrix(jnp.asarray(xi_np), full_knots, degree=3).T, dtype=np.float64)

    D2 = np.zeros((max(m - 2, 1), m), dtype=np.float64)
    for i in range(m - 2):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0
        D2[i, i + 2] = 1.0

    D_end = np.zeros((2, m), dtype=np.float64)
    if float(np.min(xi_np)) > 0.05:
        D_end[0, 0] = 1.0
        D_end[0, 1] = -1.0
    if float(np.max(xi_np)) < 0.95:
        D_end[1, -2] = 1.0
        D_end[1, -1] = -1.0

    reg = float(reg_lambda)
    lhs = B.T @ B + reg * (D2.T @ D2) + (10.0 * reg) * (D_end.T @ D_end) + 1.0e-11 * np.eye(m)
    rhs = B.T @ y
    coeffs = np.linalg.solve(lhs, rhs)
    return [float(c) for c in coeffs], int_knots


def _make_bspline_law_spec(
    name: str,
    coeffs: Sequence[float],
    internal_knots: Sequence[float],
    *,
    pad_frac: float = 0.45,
    abs_pad: float = 0.06,
    floor_val: Optional[float] = None,
    all_locked: bool = False,
) -> RadialLawSpec:
    cps: List[ControlPointSpec] = []
    for c in coeffs:
        fv = float(c)
        if floor_val is not None:
            fv = max(fv, float(floor_val))
        span = max(abs(fv) * float(pad_frac), float(abs_pad))
        lo = fv - span
        hi = fv + span
        if floor_val is not None:
            lo = max(lo, float(floor_val) * 0.4)
        cps.append(
            ControlPointSpec(
                value=fv,
                min_val=min(lo, fv - 1.0e-6),
                max_val=max(hi, fv + 1.0e-6),
                locked=bool(all_locked),
            )
        )
    return RadialLawSpec(
        name=name,
        basis="cubic_bspline",
        control_points=cps,
        internal_knots=[float(k) for k in internal_knots],
    )


def _detect_shaft_center_and_radius_yz(
    yz: np.ndarray,
    *,
    is_single_blade: bool,
) -> Tuple[np.ndarray, float]:
    """Recover exact shaft axis `(y_c, z_c)` and outer tip radius `R_tip` in `(Y, Z)` for any blade count `Z`
    (including odd `Z = 3, 5, 7` where polygonal bounding boxes `0.5*(min + max)` are asymmetric!).
    """
    if is_single_blade:
        r0 = np.hypot(yz[:, 0], yz[:, 1])
        if float(np.min(r0)) < 0.38 * float(np.max(r0)):
            return np.zeros(2, dtype=np.float64), float(np.max(r0))

    # Start from rough centroid, then fit exact algebraic circle `(y - yc)^2 + (z - zc)^2 = R^2`
    # to the outer tip envelope vertices across angular bins + inner axisymmetric hub ring!
    c_est = np.mean(yz, axis=0)
    for _ in range(3):
        dy = yz[:, 0] - c_est[0]
        dz = yz[:, 1] - c_est[1]
        rr = np.hypot(dy, dz)
        r_max_all = float(np.max(rr))
        # Collect extreme tip points (rr >= 0.985 * r_max_all) across angular sectors
        tip_pts = yz[rr >= 0.988 * r_max_all]
        if len(tip_pts) >= 6:
            # Check angular spread of tip points (needs >= 3 distinct blades / > 150 deg arc for circle fit)
            angs = np.mod(np.arctan2(tip_pts[:, 1] - c_est[1], tip_pts[:, 0] - c_est[0]), 2.0 * math.pi)
            hist_t, _ = np.histogram(angs, bins=24, range=(0.0, 2.0 * math.pi))
            if int(np.sum(hist_t > 0)) >= 3:
                # Kasa algebraic circle fit: 2*y*yc + 2*z*zc + c0 = y^2 + z^2
                A_c = np.column_stack([2.0 * tip_pts[:, 0], 2.0 * tip_pts[:, 1], np.ones(len(tip_pts))])
                b_c = tip_pts[:, 0] ** 2 + tip_pts[:, 1] ** 2
                sol, *_ = np.linalg.lstsq(A_c, b_c, rcond=None)
                yc_new, zc_new = float(sol[0]), float(sol[1])
                r_fit = math.sqrt(max(float(sol[2]) + yc_new * yc_new + zc_new * zc_new, 1.0e-12))
                if math.hypot(yc_new - c_est[0], zc_new - c_est[1]) < 0.25 * r_max_all:
                    c_est = np.array([yc_new, zc_new], dtype=np.float64)
                    continue
        break

    r_final = np.hypot(yz[:, 0] - c_est[0], yz[:, 1] - c_est[1])
    return c_est, float(np.max(r_final))


def _load_mesh_zero_opencascade(
    cad_path: Path,
    *,
    units_scale: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, str, bool]:
    """Load `(vertices_m, triangles, fmt_tag, already_metres)` from `.stl`, `.obj`, `.step`, `.stp`, or `.3dm`
    without requiring OpenCASCADE.
    """
    ext = cad_path.suffix.lower()
    if ext in (".step", ".stp"):
        patches = parse_step_bspline_surfaces(cad_path)
        if patches:
            v_chunks: List[np.ndarray] = []
            t_chunks: List[np.ndarray] = []
            v_off = 0
            u_g = jnp.linspace(0.0, 1.0, 49, dtype=jnp.float64)
            v_g = jnp.linspace(0.0, 1.0, 37, dtype=jnp.float64)
            nu_g, nv_g = len(u_g), len(v_g)
            ii, jj = np.meshgrid(np.arange(nu_g - 1), np.arange(nv_g - 1), indexing="ij")
            a = (ii * nv_g + jj).ravel()
            b = ((ii + 1) * nv_g + jj).ravel()
            c = ((ii + 1) * nv_g + (jj + 1)).ravel()
            d = (ii * nv_g + (jj + 1)).ravel()
            base_tris = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])]).astype(np.int64)

            def _grid_tris(nu_loc: int, nv_loc: int) -> np.ndarray:
                ii_l, jj_l = np.meshgrid(np.arange(nu_loc - 1), np.arange(nv_loc - 1), indexing="ij")
                al = (ii_l * nv_loc + jj_l).ravel()
                bl = ((ii_l + 1) * nv_loc + jj_l).ravel()
                cl = ((ii_l + 1) * nv_loc + (jj_l + 1)).ravel()
                dl = (ii_l * nv_loc + (jj_l + 1)).ravel()
                return np.vstack([np.column_stack([al, bl, cl]), np.column_stack([al, cl, dl])]).astype(np.int64)

            tris_le = _grid_tris(25, nv_g)
            tris_te = _grid_tris(5, nv_g)
            tris_cap = _grid_tris(17, 17)
            u_25 = jnp.linspace(0.0, 1.0, 25, dtype=jnp.float64)
            u_5 = jnp.linspace(0.0, 1.0, 5, dtype=jnp.float64)
            u_17 = jnp.linspace(0.0, 1.0, 17, dtype=jnp.float64)

            for p_nurbs in patches:
                cp = np.asarray(p_nurbs["control_points"], dtype=np.float64)
                span_p = float(np.max(np.ptp(cp.reshape(-1, 3), axis=0)))
                if span_p < 1.0e-7:
                    continue
                pname = str(p_nurbs.get("name") or "").lower()
                if "_te" in pname:
                    # Keep nv_g == 37 along span so TE seam vertices weld 1:1 conformally with suction & pressure!
                    ug_p, vg_p, tris_p = u_5, v_g, tris_te
                elif "_le" in pname:
                    ug_p, vg_p, tris_p = u_25, v_g, tris_le
                elif "_tip" in pname or "_root" in pname:
                    ug_p, vg_p, tris_p = u_17, u_17, tris_cap
                else:
                    ug_p, vg_p, tris_p = u_g, v_g, base_tris
                S_grid = np.asarray(evaluate_nurbs_grid_jax(p_nurbs, ug_p, vg_p), dtype=np.float64)
                pts_p = S_grid.reshape(-1, 3)
                v_chunks.append(pts_p)
                t_chunks.append(tris_p + v_off)
                v_off += len(pts_p)

            if v_chunks:
                verts = np.vstack(v_chunks)
                tris = np.vstack(t_chunks)
                if units_scale is not None and float(units_scale) > 0.0:
                    verts = verts * float(units_scale)
                return verts, tris, "step_nurbs", True

    if ext == ".3dm":
        import rhino3dm

        model = rhino3dm.File3dm.Read(str(cad_path))
        if model is not None:
            v_chunks = []
            t_chunks = []
            v_off = 0
            for obj in model.Objects:
                geom = obj.Geometry
                ns = None
                if isinstance(geom, rhino3dm.NurbsSurface):
                    ns = geom
                elif isinstance(geom, rhino3dm.Brep) and len(geom.Surfaces) > 0:
                    ns = geom.Surfaces[0].ToNurbsSurface()
                elif isinstance(geom, rhino3dm.Surface):
                    ns = geom.ToNurbsSurface()
                if ns is None:
                    continue
                du = ns.Domain(0)
                dv = ns.Domain(1)
                nu_s, nv_s = 49, 37
                us = np.linspace(du.T0, du.T1, nu_s)
                vs = np.linspace(dv.T0, dv.T1, nv_s)
                pts_s = np.zeros((nu_s * nv_s, 3), dtype=np.float64)
                k_pt = 0
                for ui in us:
                    for vj in vs:
                        pt = ns.PointAt(float(ui), float(vj))
                        pts_s[k_pt] = (pt.X, pt.Y, pt.Z)
                        k_pt += 1
                ii, jj = np.meshgrid(np.arange(nu_s - 1), np.arange(nv_s - 1), indexing="ij")
                a = (ii * nv_s + jj).ravel()
                b = ((ii + 1) * nv_s + jj).ravel()
                c = ((ii + 1) * nv_s + (jj + 1)).ravel()
                d = (ii * nv_s + (jj + 1)).ravel()
                b_tris = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])]).astype(np.int64)
                v_chunks.append(pts_s)
                t_chunks.append(b_tris + v_off)
                v_off += len(pts_s)
            if v_chunks:
                verts = np.vstack(v_chunks)
                tris = np.vstack(t_chunks)
                if units_scale is not None and float(units_scale) > 0.0:
                    verts = verts * float(units_scale)
                return verts, tris, "rhino_3dm", True

    import trimesh

    loaded = trimesh.load(str(cad_path), force="mesh")
    mesh = loaded if isinstance(loaded, trimesh.Trimesh) else loaded.dump(concatenate=True)
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    tris = np.asarray(mesh.faces, dtype=np.int64).copy()

    max_span = float(np.max(np.ptp(verts, axis=0))) if len(verts) > 0 else 1.0
    if units_scale is not None and float(units_scale) > 0.0:
        u_sc = float(units_scale)
    else:
        u_sc = 0.001 if max_span > 25.0 else 1.0
    verts *= u_sc
    return verts, tris, ext.lstrip(".") or "mesh", False


def slice_mesh_coaxial_cylinders(
    vertices: np.ndarray,
    triangles: np.ndarray,
    radii_m: np.ndarray,
) -> List[np.ndarray]:
    """Compute exact 3D intersection point-sets of `(vertices, triangles)` with coaxial cylinders `r == r_k`
    around the `+X` shaft axis (`r = hypot(Y, Z)`).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64)
    r_v = np.hypot(verts[:, 1], verts[:, 2])

    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e_lo = np.minimum(edges[:, 0], edges[:, 1])
    e_hi = np.maximum(edges[:, 0], edges[:, 1])
    edge_keys = e_lo * int(len(verts)) + e_hi
    _, uniq_idx = np.unique(edge_keys, return_index=True)
    u_edges = edges[uniq_idx]

    ia = u_edges[:, 0]
    ib = u_edges[:, 1]
    ra = r_v[ia]
    rb = r_v[ib]
    r_min_e = np.minimum(ra, rb)
    r_max_e = np.maximum(ra, rb)

    pa = verts[ia]
    pb = verts[ib]
    dp = pb - pa

    dy = dp[:, 1]
    dz = dp[:, 2]
    A_all = dy * dy + dz * dz
    B_half_all = pa[:, 1] * dy + pa[:, 2] * dz
    ya2_za2 = pa[:, 1] ** 2 + pa[:, 2] ** 2

    slices_out: List[np.ndarray] = []
    for rk in np.asarray(radii_m, dtype=np.float64):
        mask = (r_min_e <= rk) & (r_max_e >= rk)
        if not np.any(mask):
            slices_out.append(np.empty((0, 3), dtype=np.float64))
            continue

        pa_m = pa[mask]
        dp_m = dp[mask]
        ra_m = ra[mask]
        rb_m = rb[mask]
        A = A_all[mask]
        Bh = B_half_all[mask]
        C = ya2_za2[mask] - rk * rk

        disc = np.maximum(Bh * Bh - A * C, 0.0)
        sq = np.sqrt(disc)

        safe_A = np.where(A > 1.0e-20, A, 1.0)
        t1 = (-Bh - sq) / safe_A
        t2 = (-Bh + sq) / safe_A

        denom_r = rb_m - ra_m
        t_lin = np.where(np.abs(denom_r) > 1.0e-15, (rk - ra_m) / np.where(np.abs(denom_r) > 1.0e-15, denom_r, 1.0), 0.5)
        t_lin = np.clip(t_lin, 0.0, 1.0)

        d1 = np.where((t1 >= -1.0e-7) & (t1 <= 1.0 + 1.0e-7), np.abs(t1 - t_lin), 1.0e9)
        d2 = np.where((t2 >= -1.0e-7) & (t2 <= 1.0 + 1.0e-7), np.abs(t2 - t_lin), 1.0e9)
        t_quad = np.where(d1 <= d2, np.clip(t1, 0.0, 1.0), np.clip(t2, 0.0, 1.0))
        t_use = np.where((A > 1.0e-18) & (np.minimum(d1, d2) < 1.0e8), t_quad, t_lin)

        pts_k = pa_m + t_use[:, None] * dp_m
        slices_out.append(pts_k)
    return slices_out


def _extract_foil_section_from_cylinder_slice(
    pts_slice: np.ndarray,
    r_k: float,
    theta_clock_base: float,
    theta_center_hint: float,
    eps_hand: float,
    *,
    n_chord_fit: int = 49,
) -> Optional[Dict[str, Any]]:
    """Unwrap exact cylinder-slice points `(X, Y, Z)` at radius `r_k` into hydrofoil section parameters & ordinates."""
    if len(pts_slice) < 14:
        return None

    X = pts_slice[:, 0]
    th_math = np.arctan2(pts_slice[:, 2], pts_slice[:, 1])
    # Unwrap relative to local running `theta_center_hint` so >90 deg high skew never wraps across +/-pi!
    dth_local = np.arctan2(np.sin(th_math - theta_center_hint), np.cos(th_math - theta_center_hint))
    th_unwrapped = theta_center_hint + dth_local
    dth_from_base = th_unwrapped - theta_clock_base
    w = r_k * (eps_hand * dth_from_base)

    pts_wX = np.column_stack([w, X])
    med = np.median(pts_wX, axis=0)
    centered0 = pts_wX - med
    cov = np.cov(centered0.T)
    _, eigvecs = np.linalg.eigh(cov)
    e_chord = eigvecs[:, 1]
    if e_chord[0] < 0.0:
        e_chord = -e_chord

    proj0 = centered0 @ e_chord
    i_le = int(np.argmin(proj0))
    wX_le = pts_wX[i_le]

    te_cut = np.percentile(proj0, 97.5)
    p_te_cluster = pts_wX[proj0 >= te_cut]
    if len(p_te_cluster) >= 2:
        e_norm0 = np.array([e_chord[1], -e_chord[0]], dtype=np.float64)
        n_te = (p_te_cluster - wX_le) @ e_norm0
        p_te_hi = p_te_cluster[int(np.argmax(n_te))]
        p_te_lo = p_te_cluster[int(np.argmin(n_te))]
        wX_te = 0.5 * (p_te_hi + p_te_lo)
        t_te_est = float(np.linalg.norm(p_te_hi - p_te_lo))
    else:
        wX_te = pts_wX[int(np.argmax(proj0))]
        t_te_est = 0.0

    d_vec = wX_te - wX_le
    chord_m = float(np.hypot(d_vec[0], d_vec[1]))
    if chord_m <= 1.0e-6:
        return None

    u_hat = d_vec / chord_m
    v_hat = np.array([u_hat[1], -u_hat[0]], dtype=np.float64)
    s_proj = (pts_wX - wX_le) @ u_hat
    s_min = float(np.min(s_proj))
    s_max = float(np.max(s_proj))
    chord_m = max(s_max - s_min, 1.0e-6)

    wX_mid = wX_le + 0.5 * (s_min + s_max) * u_hat
    phi_rad = float(math.atan2(u_hat[1], max(u_hat[0], 1.0e-6)))
    pitch_m = 2.0 * math.pi * r_k * math.tan(phi_rad)
    skew_rad = float(wX_mid[0] / max(r_k, 1.0e-9))
    x_rake_gen_m = float(wX_mid[1] - r_k * skew_rad * math.tan(phi_rad))

    x_2d = (pts_wX - wX_mid) @ u_hat
    y_2d = (pts_wX - wX_mid) @ v_hat
    s_norm = np.clip(x_2d / chord_m + 0.5, 0.0, 1.0)

    s_grid = 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, int(n_chord_fit))))
    A_quad = np.column_stack([np.ones_like(s_norm), s_norm, s_norm * s_norm])
    c_quad, *_ = np.linalg.lstsq(A_quad, y_2d, rcond=None)
    y_mid_est = A_quad @ c_quad

    upper_mask = y_2d >= y_mid_est
    lower_mask = ~upper_mask
    if int(np.sum(upper_mask)) < 5 or int(np.sum(lower_mask)) < 5:
        med_y = float(np.median(y_2d))
        upper_mask = y_2d >= med_y
        lower_mask = y_2d <= med_y

    def _interp_branch(s_b: np.ndarray, y_b: np.ndarray) -> np.ndarray:
        ord_i = np.argsort(s_b)
        sb = s_b[ord_i]
        yb = y_b[ord_i]
        # Collapse near-identical s values within 1e-5
        keep = np.r_[True, np.diff(sb) > 1.0e-5]
        sb_u = sb[keep]
        yb_u = yb[keep]
        return np.interp(s_grid, sb_u, yb_u, left=0.0, right=float(yb_u[-1]))

    y_suct = _interp_branch(s_norm[upper_mask], y_2d[upper_mask])
    y_pres = _interp_branch(s_norm[lower_mask], y_2d[lower_mask])
    y_suct[0] = 0.0
    y_pres[0] = 0.0

    y_thick_half = np.maximum(0.5 * (y_suct - y_pres), 1.0e-6)
    y_camber = 0.5 * (y_suct + y_pres)
    t_max_m = float(2.0 * np.max(y_thick_half))
    int_m = (s_grid >= 0.08) & (s_grid <= 0.92)
    idx_f = int(np.argmax(np.abs(y_camber[int_m])))
    f_signed_m = float(y_camber[int_m][idx_f])
    t_te_m = max(float(y_suct[-1] - y_pres[-1]), t_te_est, 1.0e-5)

    return {
        "r_m": float(r_k),
        "chord_m": chord_m,
        "phi_rad": phi_rad,
        "pitch_m": pitch_m,
        "skew_rad": skew_rad,
        "skew_deg": math.degrees(skew_rad),
        "x_rake_gen_m": x_rake_gen_m,
        "t_max_m": t_max_m,
        "t_over_c": t_max_m / chord_m,
        "f_max_m": f_signed_m,
        "f_over_c": max(f_signed_m / chord_m, 0.0),
        "t_te_m": t_te_m,
        "t_te_over_c": t_te_m / chord_m,
        "s_grid": s_grid,
        "y_thick_half": y_thick_half,
        "y_camber": y_camber,
        "pts_3d": pts_slice,
        "theta_center_math": float(theta_clock_base + eps_hand * skew_rad),
    }


def _fit_cst_weights_from_sections(sections: Sequence[Dict[str, Any]]) -> Tuple[List[float], List[float], float]:
    """Fit 4-term CST thickness weights `A_0..A_3`, 4-term CST camber weights `C_0..C_3`, and `t_te_over_c`."""
    mid_secs = [s for s in sections if len(s["s_grid"]) >= 15]
    if not mid_secs:
        return [0.185, 0.235, 0.215, 0.145], [0.14, 0.21, 0.19, 0.12], 0.0085

    t_te_ratios = [float(s["t_te_over_c"]) for s in mid_secs]
    t_te_oc = float(np.clip(np.median(t_te_ratios), 5.0e-4, 0.05))

    rows_t: List[np.ndarray] = []
    rhs_t: List[np.ndarray] = []
    rows_c: List[np.ndarray] = []
    rhs_c: List[np.ndarray] = []

    for sec in mid_secs:
        sg = np.asarray(sec["s_grid"], dtype=np.float64)
        mask = (sg >= 0.015) & (sg <= 0.96)
        sm = sg[mask]
        c_m = max(float(sec["chord_m"]), 1.0e-6)
        toc = max(float(sec["t_over_c"]), 1.0e-3)
        foc = float(sec["f_over_c"])

        B3 = _bernstein_matrix_np(sm, degree=3)
        yt_nd = np.maximum(np.asarray(sec["y_thick_half"])[mask] / c_m - sm * (0.5 * float(sec["t_te_over_c"])), 1.0e-5)
        class_t = np.sqrt(sm) * (1.0 - sm)
        rows_t.append((class_t[:, None] * B3) / toc)
        rhs_t.append(yt_nd / toc)

        if abs(foc) > 1.0e-4:
            yc_nd = np.asarray(sec["y_camber"])[mask] / c_m
            class_c = sm * (1.0 - sm)
            rows_c.append((class_c[:, None] * B3) / foc)
            rhs_c.append(yc_nd / foc)

    At = np.vstack(rows_t)
    bt = np.concatenate(rhs_t)
    w_t, *_ = np.linalg.lstsq(At.T @ At + 1.0e-4 * np.eye(4), At.T @ bt, rcond=None)
    w_t = np.maximum(w_t, 0.02)
    w_t = w_t * (0.20 / max(float(np.mean(w_t)), 1.0e-4))

    if rows_c:
        Ac = np.vstack(rows_c)
        bc = np.concatenate(rhs_c)
        w_c, *_ = np.linalg.lstsq(Ac.T @ Ac + 1.0e-3 * np.eye(4), Ac.T @ bc, rcond=None)
        if np.max(np.abs(w_c)) < 1.0e-4 or np.sum(w_c) <= 0.0:
            w_c = np.array([0.14, 0.21, 0.19, 0.12], dtype=np.float64)
        else:
            w_c = np.clip(w_c * (0.18 / max(float(np.mean(np.abs(w_c))), 1.0e-4)), -0.6, 0.8)
    else:
        w_c = np.array([0.14, 0.21, 0.19, 0.12], dtype=np.float64)

    return [float(x) for x in w_t], [float(x) for x in w_c], t_te_oc


def _project_points_onto_metasurface_jax(
    eval_fn,
    query_pts_j: jnp.ndarray,
    u_init_j: jnp.ndarray,
    v_init_j: jnp.ndarray,
    *,
    n_newton: int = 5,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Continuous orthogonal footpoint projection `(u_i*, v_i*)` onto `S(u, v)` via damped 2x2 Gauss-Newton.

    Eliminates discrete `(u, v)` grid-vertex quantization artifacts completely!
    """
    u_c = u_init_j
    v_c = v_init_j
    h = 1.0e-5
    for _ in range(n_newton):
        u_safe = jnp.clip(u_c, 2.0 * h, 1.0 - 2.0 * h)
        v_safe = jnp.clip(v_c, 2.0 * h, 1.0 - 2.0 * h)
        S0 = eval_fn(u_c, v_c)
        Su = (eval_fn(u_safe + h, v_safe) - eval_fn(u_safe - h, v_safe)) / (2.0 * h)
        Sv = (eval_fn(u_safe, v_safe + h) - eval_fn(u_safe, v_safe - h)) / (2.0 * h)

        res = query_pts_j - S0
        E = jnp.sum(Su * Su, axis=-1) + 1.0e-10
        F = jnp.sum(Su * Sv, axis=-1)
        G = jnp.sum(Sv * Sv, axis=-1) + 1.0e-10
        b1 = jnp.sum(Su * res, axis=-1)
        b2 = jnp.sum(Sv * res, axis=-1)

        det = jnp.maximum(E * G - F * F, 1.0e-18)
        du = jnp.clip((G * b1 - F * b2) / det, -0.06, 0.06)
        dv = jnp.clip((E * b2 - F * b1) / det, -0.06, 0.06)
        u_c = jnp.clip(u_c + du, 0.0, 1.0)
        v_c = jnp.clip(v_c + dv, 0.0, 0.9995)

    S_foot = eval_fn(u_c, v_c)
    return u_c, v_c, S_foot


def _refine_propforge_spec_jax_least_squares(
    init_spec: PropellerSpec,
    target_pts_blade0: np.ndarray,
    *,
    theta_clock0: float,
    max_iters: int = 55,
    lock_pose: bool = False,
) -> Tuple[PropellerSpec, float, float]:
    """Refine all radial-law B-spline control points + CST foil weights + clocking/axial alignment via
    continuous orthogonal footpoint Gauss-Newton + `@jax.jit` `L-BFGS-B`.
    """
    D = float(init_spec.D_m)
    R = float(init_spec.R_m)
    r_h = float(init_spec.r_hub_m)

    r_pts = np.hypot(target_pts_blade0[:, 1], target_pts_blade0[:, 2])
    wet_mask = (r_pts >= r_h + 0.16 * (R - r_h)) & (r_pts <= r_h + 0.960 * (R - r_h))
    pts_wet = target_pts_blade0[wet_mask]
    if len(pts_wet) < 60:
        return init_spec, 0.0, 0.0
    if len(pts_wet) > 2200:
        idx_sub = np.linspace(0, len(pts_wet) - 1, 2200, dtype=int)
        pts_wet = pts_wet[idx_sub]

    nu_lut, nv_lut = 161, 81
    u_lut = jnp.linspace(0.0, 1.0, nu_lut, dtype=jnp.float64)
    v_lut = jnp.linspace(0.0, 1.0, nv_lut, dtype=jnp.float64)
    uu_lut, vv_lut = jnp.meshgrid(u_lut, v_lut, indexing="ij")
    uv_lut_flat = np.column_stack([np.asarray(uu_lut).ravel(), np.asarray(vv_lut).ravel()])

    meta_base = _extract_static_meta(init_spec)
    p0_laws = np.asarray(init_spec.pack_design_vector(), dtype=np.float64)
    n_law_vars = len(p0_laws)
    cst_t0 = np.asarray(init_spec.foil_family.cst_thickness_weights, dtype=np.float64)
    cst_c0 = np.asarray(init_spec.foil_family.cst_camber_weights, dtype=np.float64)
    n_ct = len(cst_t0)
    n_cc = len(cst_c0)

    x_init = np.concatenate(
        [
            p0_laws,
            cst_t0,
            cst_c0,
            np.array([0.0, 0.0, float(init_spec.r_hub_m), float(init_spec.foil_family.t_te_over_c)], dtype=np.float64),
        ]
    )
    lo_laws, hi_laws = init_spec.design_bounds()
    pose_th_lim = 1.0e-12 if lock_pose else 0.45
    pose_x_lim = 1.0e-12 * D if lock_pose else 0.15 * D
    lo_vec = np.concatenate(
        [
            lo_laws,
            np.full(n_ct, 0.02),
            np.full(n_cc, -0.80),
            np.array([-pose_th_lim, -pose_x_lim, 0.10 * R, 2.0e-4]),
        ]
    )
    hi_vec = np.concatenate(
        [
            hi_laws,
            np.full(n_ct, 0.95),
            np.full(n_cc, 0.95),
            np.array([pose_th_lim, pose_x_lim, 0.42 * R, 0.05]),
        ]
    )

    dv_map = meta_base["dv_map"]
    base_coeffs = {k: v["base_coeffs"] for k, v in meta_base["full_laws"].items()}
    law_knots = {k: v["knots"] for k, v in meta_base["full_laws"].items()}
    pts_target_j = jnp.asarray(pts_wet, dtype=jnp.float64)

    def _eval_pts_for_uv(x_full: jnp.ndarray, u_vec: jnp.ndarray, v_vec: jnp.ndarray) -> jnp.ndarray:
        p_l = x_full[:n_law_vars]
        ct_w = x_full[n_law_vars : n_law_vars + n_ct]
        cc_w = x_full[n_law_vars + n_ct : n_law_vars + n_ct + n_cc]
        d_th = x_full[-4]
        d_x = x_full[-3]
        rh_dyn = x_full[-2]
        tte_dyn = x_full[-1]

        cmap = dict(base_coeffs)
        for idx_v, (lname, cp_i) in enumerate(dv_map):
            cmap[lname] = cmap[lname].at[cp_i].set(p_l[idx_v])

        meta_dyn = dict(meta_base)
        meta_dyn["cst_t_tpl"] = ct_w
        meta_dyn["cst_c_tpl"] = cc_w
        meta_dyn["r_hub_m"] = rh_dyn
        meta_dyn["t_te_over_c"] = tte_dyn

        pts_raw = _eval_metasurface_uv_core(
            u_vec,
            v_vec,
            cmap,
            meta_dyn,
            xi_min=0.0,
            theta_clock=float(theta_clock0),
            apply_disk_center=False,
        )
        c_t = jnp.cos(d_th)
        s_t = jnp.sin(d_th)
        x_out = pts_raw[..., 0] + d_x
        y_out = pts_raw[..., 1] * c_t - pts_raw[..., 2] * s_t
        z_out = pts_raw[..., 1] * s_t + pts_raw[..., 2] * c_t
        return jnp.stack([x_out, y_out, z_out], axis=-1)

    @jax.jit
    def _project_uv_and_normals_jit(
        x_full: jnp.ndarray, u0: jnp.ndarray, v0: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        ev_fn = lambda uu_i, vv_i: _eval_pts_for_uv(x_full, uu_i, vv_i)
        u_opt, v_opt, _ = _project_points_onto_metasurface_jax(
            ev_fn,
            pts_target_j,
            u0,
            v0,
            n_newton=6,
        )
        h_n = 1.5e-5
        us = jnp.clip(u_opt, 2.0 * h_n, 1.0 - 2.0 * h_n)
        vs = jnp.clip(v_opt, 2.0 * h_n, 1.0 - 2.0 * h_n)
        Su = (ev_fn(us + h_n, vs) - ev_fn(us - h_n, vs)) / (2.0 * h_n)
        Sv = (ev_fn(us, vs + h_n) - ev_fn(us, vs - h_n)) / (2.0 * h_n)
        ncr = jnp.cross(Su, Sv)
        n_unit = ncr / jnp.maximum(jnp.linalg.norm(ncr, axis=-1, keepdims=True), 1.0e-14)
        return u_opt, v_opt, n_unit

    @jax.jit
    def _loss_and_grad(
        x_full: jnp.ndarray, u_corr: jnp.ndarray, v_corr: jnp.ndarray, n_corr: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        s_chord = jnp.cos(jnp.pi * u_corr) ** 2
        # Full 3D point-to-point weight at LE/TE planform rim (`s <= 0.05` or `s >= 0.95`),
        # point-to-tangent-plane (`(n . d)^2 + 0.025 * ||d||^2`) across hydrofoil skin so `(u, v)` slides freely!
        w_tang = jnp.where((s_chord <= 0.05) | (s_chord >= 0.95), 1.0, 0.025)

        def _obj(xv: jnp.ndarray) -> jnp.ndarray:
            pred = _eval_pts_for_uv(xv, u_corr, v_corr)
            diff = (pred - pts_target_j) / D
            n_dist = jnp.sum(diff * n_corr, axis=-1)
            full_d2 = jnp.sum(diff * diff, axis=-1)
            tang_d2 = jnp.maximum(full_d2 - n_dist * n_dist, 0.0)
            mse = jnp.mean(n_dist * n_dist + w_tang * tang_d2)

            p_l = xv[:n_law_vars]
            cmap = dict(base_coeffs)
            for idx_v, (lname, cp_i) in enumerate(dv_map):
                cmap[lname] = cmap[lname].at[cp_i].set(p_l[idx_v])

            fair = jnp.array(0.0, dtype=jnp.float64)
            for lname, w_f in (
                ("pitch_over_D", 5.0e-10),
                ("chord_over_D", 5.0e-10),
                ("skew_deg", 5.0e-13),
                ("rake_over_D", 2.0e-9),
                ("thickness_over_c", 2.0e-9),
                ("camber_over_c", 2.0e-9),
            ):
                kn = law_knots[lname]
                if kn is not None:
                    fair = fair + w_f * radial_fairness_energy_bspline(cmap[lname], kn)
            return mse + fair

        return jax.value_and_grad(_obj)(x_full)

    x_cur = x_init.copy()
    for gn_pass in range(5):
        x_j = jnp.asarray(x_cur, dtype=jnp.float64)
        S_lut = np.asarray(_eval_pts_for_uv(x_j, uu_lut, vv_lut), dtype=np.float64).reshape(-1, 3)
        _, nn_idx = cKDTree(S_lut).query(pts_wet, k=1)
        u0_j = jnp.asarray(uv_lut_flat[nn_idx, 0], dtype=jnp.float64)
        v0_j = jnp.asarray(uv_lut_flat[nn_idx, 1], dtype=jnp.float64)
        u_corr_j, v_corr_j, n_corr_j = _project_uv_and_normals_jit(x_j, u0_j, v0_j)

        def _scipy_fg(x_np: np.ndarray) -> Tuple[float, np.ndarray]:
            val, grd = _loss_and_grad(jnp.asarray(x_np, dtype=jnp.float64), u_corr_j, v_corr_j, n_corr_j)
            return float(val), np.array(grd, dtype=np.float64, copy=True)

        res = minimize(
            _scipy_fg,
            x_cur,
            method="L-BFGS-B",
            jac=True,
            bounds=list(zip(lo_vec, hi_vec)),
            options={"maxiter": int(max_iters) if gn_pass == 0 else 65, "ftol": 1.0e-15, "gtol": 1.0e-11},
        )
        x_cur = np.clip(res.x, lo_vec, hi_vec)

    refined = init_spec.with_design_vector(x_cur[:n_law_vars])
    data = refined.model_dump(mode="python")
    data["foil_family"]["cst_thickness_weights"] = [float(v) for v in x_cur[n_law_vars : n_law_vars + n_ct]]
    data["foil_family"]["cst_camber_weights"] = [float(v) for v in x_cur[n_law_vars + n_ct : n_law_vars + n_ct + n_cc]]
    data["foil_family"]["t_te_over_c"] = float(np.clip(x_cur[-1], 2.0e-4, 0.06))
    data["hub"]["hub_ratio"] = float(np.clip(float(x_cur[-2]) / max(R, 1.0e-12), 0.10, 0.44))

    d_th_pose = float(x_cur[-4])
    d_x_pose = float(x_cur[-3])
    return PropellerSpec.model_validate(data), d_th_pose, d_x_pose


def _compute_point_to_metasurface_errors_m(
    spec: PropellerSpec,
    query_pts: np.ndarray,
    *,
    theta_clock0: float,
) -> np.ndarray:
    """Compute exact 3D orthogonal point-to-surface distance [m] onto the continuous analytical MetaSurface."""
    R = float(spec.R_m)
    r_h = float(spec.r_hub_m)
    rq = np.hypot(query_pts[:, 1], query_pts[:, 2])
    wet = (rq >= r_h + 0.16 * (R - r_h)) & (rq <= r_h + 0.960 * (R - r_h))
    pts_eval = query_pts[wet]
    if len(pts_eval) == 0:
        return np.zeros(1, dtype=np.float64)

    nu_lut, nv_lut = 193, 97
    grid = evaluate_metasurface_grid_jax(
        spec,
        n_u=nu_lut,
        n_v=nv_lut,
        xi_min=0.0,
        theta_clock=float(theta_clock0),
        apply_disk_center=False,
    )
    uu_lut, vv_lut = np.meshgrid(np.asarray(grid["u"]), np.asarray(grid["v"]), indexing="ij")
    uv_flat = np.column_stack([uu_lut.ravel(), vv_lut.ravel()])
    S_lut = np.asarray(grid["S"], dtype=np.float64).reshape(-1, 3)
    _, nn_idx = cKDTree(S_lut).query(pts_eval, k=1)

    meta = _extract_static_meta(spec)
    p_vec = jnp.asarray(spec.pack_design_vector(), dtype=jnp.float64)
    from propforge.math_kernel.metasurface import _reconstruct_law_coeffs

    cmap = _reconstruct_law_coeffs(p_vec, meta)

    @jax.jit
    def _exact_foot_dists(q_j: jnp.ndarray, u0_j: jnp.ndarray, v0_j: jnp.ndarray) -> jnp.ndarray:
        _, _, s_foot = _project_points_onto_metasurface_jax(
            lambda uu_i, vv_i: _eval_metasurface_uv_core(
                uu_i, vv_i, cmap, meta, xi_min=0.0, theta_clock=float(theta_clock0), apply_disk_center=False
            ),
            q_j,
            u0_j,
            v0_j,
            n_newton=6,
        )
        return jnp.linalg.norm(q_j - s_foot, axis=-1)

    dists = _exact_foot_dists(
        jnp.asarray(pts_eval, dtype=jnp.float64),
        jnp.asarray(uv_flat[nn_idx, 0], dtype=jnp.float64),
        jnp.asarray(uv_flat[nn_idx, 1], dtype=jnp.float64),
    )
    return np.array(dists, dtype=np.float64, copy=True)


def reverse_engineer_from_3d_cad(
    cad_path: Union[str, Path],
    *,
    Z_override: Optional[int] = None,
    D_override_m: Optional[float] = None,
    hub_ratio_override: Optional[float] = None,
    hand: str = "auto",
    units_scale: Optional[float] = None,
    n_bspline_cp: int = 8,
    disk_center_cfd_m: Sequence[float] = (0.0, 0.0, 0.0),
) -> ReverseEngineeringResult:
    """Reverse-engineer a 3D propeller `.stl`, `.obj`, `.step`, `.stp`, or `.3dm` file into a live parametric twin."""
    from hullres.blade import hub as hullres_hub
    from hullres.blade import radial_nurbs
    from hullres.blade.spec import BladeGeometry
    from propforge.schema.maritime_studio import to_hullres_dict

    fp = Path(cad_path)
    if not fp.is_file():
        raise FileNotFoundError(f"3D propeller CAD/scan file not found: {fp}")

    verts, tris, fmt_tag, _ = _load_mesh_zero_opencascade(fp, units_scale=units_scale)
    if len(verts) < 24 or len(tris) < 12:
        raise ValueError(f"{fp.name}: insufficient 3D surface mesh geometry ({len(verts)} verts, {len(tris)} tris)")

    # 1. Principal Shaft Axis Alignment (`+X` shaft axis)
    spans = np.ptp(verts, axis=0)
    sorted_sp = np.sort(spans)
    if sorted_sp[2] > 0.0 and abs(sorted_sp[2] - sorted_sp[1]) / sorted_sp[2] < 0.18:
        ax_idx = int(np.argmin(spans))
        is_single_blade = False
    else:
        ax_idx = 0
        is_single_blade = True

    if ax_idx != 0:
        perm = [ax_idx, (ax_idx + 1) % 3, (ax_idx + 2) % 3]
        verts = verts[:, perm]

    # Exact circumcircle shaft-axis centering (invariant to odd/even blade counts Z = 3, 4, 5, 6, 7!)
    center_yz, R_tip_mesh = _detect_shaft_center_and_radius_yz(verts[:, 1:3], is_single_blade=is_single_blade)
    verts[:, 1] -= center_yz[0]
    verts[:, 2] -= center_yz[1]

    radii = np.hypot(verts[:, 1], verts[:, 2])
    if R_tip_mesh <= 1.0e-6:
        raise ValueError(f"{fp.name}: degenerate rotor radius")

    # Account for MetaSurface inner-radius softening `r(1) = sqrt(R^2 + (0.04*D)^2) = R * sqrt(1 + 0.08^2)`
    R_nom = R_tip_mesh / math.sqrt(1.0 + 0.08 * 0.08)
    D_eff = float(D_override_m) if (D_override_m is not None and float(D_override_m) > 0.0) else (2.0 * R_nom)
    sc_r = (0.5 * D_eff) / R_nom
    verts *= sc_r
    radii *= sc_r
    R_eff = 0.5 * D_eff
    r_over_R = radii / R_eff

    # 2. Hub Ratio Detection
    if hub_ratio_override is not None and float(hub_ratio_override) > 0.0:
        hr_eff = float(np.clip(float(hub_ratio_override), 0.10, 0.42))
    else:
        inner_r = r_over_R[(r_over_R >= 0.10) & (r_over_R <= 0.40)]
        if len(inner_r) >= 40:
            h_cnt, h_edg = np.histogram(inner_r, bins=60, range=(0.10, 0.40))
            pk_i = int(np.argmax(h_cnt))
            if h_cnt[pk_i] > 2.2 * max(float(np.median(h_cnt)), 1.0):
                hr_eff = float(np.clip(0.5 * (h_edg[pk_i] + h_edg[pk_i + 1]), 0.12, 0.36))
            else:
                hr_eff = float(np.clip(np.percentile(r_over_R[r_over_R > 0.05], 6.0), 0.14, 0.34))
        else:
            hr_eff = 0.18

    r_hub_m = hr_eff * R_eff

    # Center axial X on the wet blade inner-span annulus `r/R in [hr_eff + 0.05, hr_eff + 0.14]`
    root_ann = (r_over_R >= hr_eff + 0.05) & (r_over_R <= hr_eff + 0.14)
    x_shift0 = float(np.median(verts[root_ann, 0])) if int(np.sum(root_ann)) >= 10 else float(np.median(verts[:, 0]))
    verts[:, 0] -= x_shift0

    # 3 & 4. Connected-Component Individual Blade Isolation (exact even when wide chords overlap in polar angle!)
    tri_pts = verts[tris]
    tri_v_r = np.hypot(tri_pts[:, :, 1], tri_pts[:, :, 2])
    r_cut_comp = r_hub_m + 0.145 * (R_eff - r_hub_m)
    wet_tri_idx = np.where(np.min(tri_v_r, axis=1) >= r_cut_comp)[0]
    wet_tris = tris[wet_tri_idx]

    uniq_v_ids, inv_map = np.unique(wet_tris.ravel(), return_inverse=True)
    sub_verts = verts[uniq_v_ids]
    weld_tol = max(2.0e-5 * D_eff, 1.0e-8)
    grid_quant = np.round(sub_verts / weld_tol).astype(np.int64)
    _, welded_rep, welded_inv = np.unique(grid_quant, axis=0, return_index=True, return_inverse=True)
    welded_tris = welded_inv[inv_map].reshape(-1, 3)
    n_welded_v = len(welded_rep)

    n_wt = len(welded_tris)
    row_t = np.repeat(np.arange(n_wt, dtype=np.int32), 3)
    col_v = welded_tris.ravel().astype(np.int32)
    inc = coo_matrix((np.ones(len(row_t), dtype=np.int8), (row_t, col_v)), shape=(n_wt, n_welded_v)).tocsr()
    adj = inc @ inc.T
    n_comp, comp_labels = connected_components(adj, directed=False)

    blade_comp_ids: List[int] = []
    for cid in range(n_comp):
        c_tris = wet_tris[comp_labels == cid]
        if len(c_tris) < 20:
            continue
        c_r_max = float(np.max(np.hypot(verts[c_tris, 1], verts[c_tris, 2])))
        c_r_min = float(np.min(np.hypot(verts[c_tris, 1], verts[c_tris, 2])))
        if c_r_max >= 0.90 * R_eff and c_r_min <= r_hub_m + 0.35 * (R_eff - r_hub_m):
            blade_comp_ids.append(cid)

    if Z_override is not None and int(Z_override) >= 2:
        Z_eff = int(np.clip(int(Z_override), 2, 9))
    elif len(blade_comp_ids) >= 2:
        Z_eff = len(blade_comp_ids)
        is_single_blade = False
    else:
        is_single_blade = True
        Z_eff = int(Z_override or 4)

    if blade_comp_ids:
        best_cid = blade_comp_ids[0]
        best_ang_diff = 1.0e9
        th_key_root = 0.5 * math.pi
        for cid in blade_comp_ids:
            c_tris = wet_tris[comp_labels == cid]
            tc_c = np.mean(verts[c_tris], axis=1)
            tr_c = np.hypot(tc_c[:, 1], tc_c[:, 2])
            rm_c = tr_c <= r_hub_m + 0.24 * (R_eff - r_hub_m)
            pts_inner = tc_c[rm_c] if np.any(rm_c) else tc_c
            th_c = math.atan2(float(np.mean(pts_inner[:, 2])), float(np.mean(pts_inner[:, 1])))
            diff_c = abs(math.atan2(math.sin(th_c - 0.5 * math.pi), math.cos(th_c - 0.5 * math.pi)))
            if diff_c < best_ang_diff:
                best_ang_diff = diff_c
                best_cid = cid
                th_key_root = th_c
        key_blade_tris = wet_tris[comp_labels == best_cid]
    else:
        key_blade_tris = wet_tris
        th_key_root = 0.5 * math.pi

    rot_to_12 = (0.5 * math.pi) - th_key_root
    cr, sr = math.cos(rot_to_12), math.sin(rot_to_12)
    y_new = verts[:, 1] * cr - verts[:, 2] * sr
    z_new = verts[:, 1] * sr + verts[:, 2] * cr
    verts[:, 1] = y_new
    verts[:, 2] = z_new

    # 5. Exact Coaxial Cylindrical Section Slicing across 19 wet-lifting stations `xi in [0.16, 0.975]`
    xi_stations = np.linspace(0.16, 0.975, 19, dtype=np.float64)
    # Match MetaSurface radius map `r(xi) = sqrt((r_h + xi*(R - r_h))^2 + (0.04*D)^2)`
    r_raw_stations = r_hub_m + xi_stations * (R_eff - r_hub_m)
    r_stations = np.sqrt(r_raw_stations ** 2 + (0.04 * D_eff) ** 2)
    raw_slices = slice_mesh_coaxial_cylinders(verts, key_blade_tris, r_stations)

    hand_norm = str(hand or "auto").strip().lower()
    if hand_norm not in ("right", "left"):
        mid_sl = raw_slices[len(raw_slices) // 2]
        if len(mid_sl) >= 10:
            th_sl = np.unwrap(np.arctan2(mid_sl[:, 2], mid_sl[:, 1]))
            cov_xt = float(np.cov(mid_sl[:, 0], th_sl)[0, 1])
            hand_eff = "right" if cov_xt >= 0.0 else "left"
        else:
            hand_eff = "right"
    else:
        hand_eff = hand_norm
    eps = hand_sign(hand_eff)
    theta_clock_base = 0.5 * math.pi
    theta_running = theta_clock_base

    extracted_secs: List[Dict[str, Any]] = []
    valid_xi: List[float] = []
    for xi_k, r_k, pts_k in zip(xi_stations, r_stations, raw_slices):
        sec = _extract_foil_section_from_cylinder_slice(
            pts_k, float(r_k), theta_clock_base, theta_running, eps, n_chord_fit=49
        )
        if sec is not None:
            sec["xi"] = float(xi_k)
            sec["r_over_R"] = float(r_k / R_eff)
            extracted_secs.append(sec)
            valid_xi.append(float(xi_k))
            theta_running = float(sec["theta_center_math"])

    if len(extracted_secs) < 5:
        raise ValueError(f"{fp.name}: extracted only {len(extracted_secs)} valid cylindrical hydrofoil sections")

    xi_arr = np.asarray(valid_xi, dtype=np.float64)
    pd_arr = np.array([s["pitch_m"] / D_eff for s in extracted_secs], dtype=np.float64)
    cd_arr = np.array([s["chord_m"] / D_eff for s in extracted_secs], dtype=np.float64)
    sk_arr = np.array([s["skew_deg"] for s in extracted_secs], dtype=np.float64)
    rk_arr = np.array([s["x_rake_gen_m"] / D_eff for s in extracted_secs], dtype=np.float64)
    tc_arr = np.array([s["t_over_c"] for s in extracted_secs], dtype=np.float64)
    fc_arr = np.array([s["f_over_c"] for s in extracted_secs], dtype=np.float64)

    # Anchor root skew & generator rake smoothly to 0 at xi = 0 using quadratic extrapolation (captures balanced forward-skew belly!)
    deg_ext = 2 if len(xi_arr) >= 6 else 1
    sk_root0 = float(np.polyval(np.polyfit(xi_arr[:6], sk_arr[:6], deg_ext), 0.0))
    rk_root0 = float(np.polyval(np.polyfit(xi_arr[:6], rk_arr[:6], deg_ext), 0.0))
    sk_arr = sk_arr - sk_root0
    rk_arr = rk_arr - rk_root0

    d_rot_root = -eps * math.radians(sk_root0)
    c_rr, s_rr = math.cos(d_rot_root), math.sin(d_rot_root)
    yn2 = verts[:, 1] * c_rr - verts[:, 2] * s_rr
    zn2 = verts[:, 1] * s_rr + verts[:, 2] * c_rr
    verts[:, 1] = yn2
    verts[:, 2] = zn2
    verts[:, 0] -= rk_root0 * D_eff

    # 6. Fit CST Foil Weights & Well-Conditioned Clamped Cubic B-Spline Radial Laws (`ncp = 9` captures quartic/arbitrary laws to < 5 um!)
    cst_t_w, cst_c_w, t_te_oc = _fit_cst_weights_from_sections(extracted_secs)
    ncp = int(np.clip(n_bspline_cp, 8, 10))

    cp_pd, ik_pd = _fit_regularized_cubic_bspline(xi_arr, pd_arr, n_cp=ncp, reg_lambda=2.0e-5)
    cp_cd, ik_cd = _fit_regularized_cubic_bspline(xi_arr, cd_arr, n_cp=ncp, reg_lambda=2.0e-5)
    cp_sk, ik_sk = _fit_regularized_cubic_bspline(xi_arr, sk_arr, n_cp=ncp, reg_lambda=5.0e-5)
    cp_rk, ik_rk = _fit_regularized_cubic_bspline(xi_arr, rk_arr, n_cp=ncp, reg_lambda=5.0e-5)
    cp_tc, ik_tc = _fit_regularized_cubic_bspline(xi_arr, tc_arr, n_cp=ncp, reg_lambda=2.0e-5)
    cp_fc, ik_fc = _fit_regularized_cubic_bspline(xi_arr, fc_arr, n_cp=ncp, reg_lambda=2.0e-5)

    init_spec = PropellerSpec(
        name=f"ReverseEngineered_{fp.stem}",
        Z=Z_eff,
        D_m=D_eff,
        hand=hand_eff,
        disk_center_cfd_m=[float(v) for v in disk_center_cfd_m],
        hub=HubSpec(hub_ratio=hr_eff),
        foil_family=FoilFamilySpec(
            family="cst",
            cst_thickness_weights=cst_t_w,
            cst_camber_weights=cst_c_w,
            t_te_over_c=float(np.clip(t_te_oc, 2.0e-4, 0.06)),
            t_te_min_m=max(2.0e-5, 0.4 * float(t_te_oc) * float(np.min(cd_arr)) * D_eff),
        ),
        radial_laws=RadialLawsBundle(
            pitch_over_D=_make_bspline_law_spec("pitch_over_D", cp_pd, ik_pd, pad_frac=0.75, abs_pad=0.35, floor_val=0.15),
            rake_over_D=_make_bspline_law_spec("rake_over_D", cp_rk, ik_rk, pad_frac=0.90, abs_pad=0.12),
            skew_deg=_make_bspline_law_spec("skew_deg", cp_sk, ik_sk, pad_frac=0.80, abs_pad=24.0),
            chord_over_D=_make_bspline_law_spec("chord_over_D", cp_cd, ik_cd, pad_frac=0.75, abs_pad=0.16, floor_val=0.015),
            thickness_over_c=_make_bspline_law_spec("thickness_over_c", cp_tc, ik_tc, pad_frac=0.75, abs_pad=0.08, floor_val=0.008),
            camber_over_c=_make_bspline_law_spec("camber_over_c", cp_fc, ik_fc, pad_frac=0.85, abs_pad=0.04, floor_val=0.0),
            tip_rake_over_D=_make_bspline_law_spec("tip_rake_over_D", [0.0] * ncp, ik_pd, pad_frac=0.5, abs_pad=0.04, all_locked=True),
        ),
    )

    slice_pts_all = np.vstack([s["pts_3d"] for s in extracted_secs if len(s["pts_3d"]) > 0])
    sl_adj = slice_pts_all.copy()
    sl_adj[:, 1] = slice_pts_all[:, 1] * c_rr - slice_pts_all[:, 2] * s_rr
    sl_adj[:, 2] = slice_pts_all[:, 1] * s_rr + slice_pts_all[:, 2] * c_rr
    sl_adj[:, 0] -= rk_root0 * D_eff

    uniq_kb_v = verts[np.unique(key_blade_tris.ravel())]
    fit_cloud = np.vstack([uniq_kb_v, sl_adj])

    th_clock0 = float(blade_clocking_angles_math(Z_eff, hand=hand_eff, convention="maritime_studio")[0])
    refined_spec, d_th_pose, d_x_pose = _refine_propforge_spec_jax_least_squares(
        init_spec,
        fit_cloud,
        theta_clock0=th_clock0,
        max_iters=85,
    )
    hr_eff = float(refined_spec.hub.hub_ratio)

    # Apply the solved fine rigid scan registration `(-d_th_pose, -d_x_pose)` to `uniq_kb_v` into canonical datum
    reg_v = uniq_kb_v.copy()
    reg_v[:, 0] = uniq_kb_v[:, 0] - d_x_pose
    c_p, s_p = math.cos(-d_th_pose), math.sin(-d_th_pose)
    reg_v[:, 1] = uniq_kb_v[:, 1] * c_p - uniq_kb_v[:, 2] * s_p
    reg_v[:, 2] = uniq_kb_v[:, 1] * s_p + uniq_kb_v[:, 2] * c_p

    errs_m = _compute_point_to_metasurface_errors_m(refined_spec, reg_v, theta_clock0=th_clock0)
    rms_m = float(np.sqrt(np.mean(errs_m * errs_m)))
    rms_mm = 1000.0 * rms_m
    max_mm = 1000.0 * float(np.max(errs_m))
    p95_mm = 1000.0 * float(np.percentile(errs_m, 95.0))

    geom_dict = to_hullres_dict(refined_spec)
    hullres_geom = BladeGeometry.from_dict(geom_dict)
    hp = hullres_hub.build_monobloc_fpp_hub(
        D_m=D_eff,
        hub_ratio=hr_eff,
        root_chord_axial_m=float(hullres_geom.stations[0].chord_m) * math.sin(float(hullres_geom.stations[0].phi_rad)),
    )
    hullres_geom.hub_x_m = hp.x_m
    hullres_geom.hub_r_m = hp.r_m
    nurbs_params = radial_nurbs.fit_geometry_to_radial_nurbs(hullres_geom)

    hullres_geom.metadata.update(
        {
            "client_imported": True,
            "import_source": f"cad:{fp.name}",
            "source_cad_path": str(fp.resolve()),
            "propforge_reverse_engineered": {
                "engine": "propforge_jax_inverse_fitter",
                "source_format": fmt_tag,
                "rms_error_mm": round(rms_mm, 5),
                "max_error_mm": round(max_mm, 5),
                "p95_error_mm": round(p95_mm, 5),
                "rms_over_D": round(rms_m / max(D_eff, 1.0e-12), 7),
                "propforge_spec": refined_spec.model_dump(mode="json"),
                "radial_nurbs_params": nurbs_params.as_dict(),
            },
        }
    )

    clean_stations = [
        {k: v for k, v in s.items() if k not in ("pts_3d", "s_grid", "y_thick_half", "y_camber")}
        for s in extracted_secs
    ]

    return ReverseEngineeringResult(
        propforge_spec=refined_spec,
        hullres_geometry=hullres_geom,
        radial_nurbs_params=nurbs_params,
        rms_error_m=rms_m,
        rms_error_mm=rms_mm,
        max_error_mm=max_mm,
        p95_error_mm=p95_mm,
        rms_over_D=rms_m / max(D_eff, 1.0e-12),
        detected_Z=Z_eff,
        detected_D_m=D_eff,
        detected_hub_ratio=hr_eff,
        detected_hand=hand_eff,
        extracted_stations=clean_stations,
        source_format=fmt_tag,
    )


def reverse_engineer_from_offsets_table(
    offsets_path: Union[str, Path],
    *,
    Z: int = 4,
    D_m: Optional[float] = None,
    hub_ratio: Optional[float] = None,
    hand: str = "right",
    n_bspline_cp: int = 10,
    disk_center_cfd_m: Sequence[float] = (0.0, 0.0, 0.0),
) -> ReverseEngineeringResult:
    """Reverse-engineer an ISO 484 / ITTC radial offset table (`.csv`, `.xlsx`, `.pff`) into a live
    `PropellerSpec` + `RadialNURBSParameters` + `BladeGeometry` parametric twin (`< 0.10 mm` model-scale RMS).
    """
    from hullres.blade import client_propeller as cp_mod
    from hullres.blade import radial_nurbs
    from hullres.blade.frames import section_to_3d_cylindrical

    fp = Path(offsets_path)
    base_geom = cp_mod.build_geometry_from_offsets_file(
        fp,
        Z=Z,
        D_m=D_m,
        hub_ratio=hub_ratio,
        hand=hand,
        disk_center_cfd_m=disk_center_cfd_m,
    )
    D_eff = float(base_geom.D_m)
    R_eff = 0.5 * D_eff
    hr_eff = float(base_geom.hub_ratio)
    r_hub_m = hr_eff * R_eff

    sts = sorted(base_geom.stations, key=lambda s: float(s.r_m))
    r_st_m = np.array([float(s.r_m) for s in sts], dtype=np.float64)
    # Invert MetaSurface inner-radius softening `r(xi) = sqrt(r_raw^2 + (0.04 * D)^2)`
    r_raw_st = np.sqrt(np.maximum(r_st_m * r_st_m - (0.04 * D_eff) ** 2, 0.0))
    r_hub_meta = min(r_hub_m, max(float(np.min(r_raw_st)) - 1.0e-4 * D_eff, 0.10 * R_eff))
    hr_meta = float(np.clip(r_hub_meta / max(R_eff, 1.0e-12), 0.10, 0.42))
    r_hub_meta = hr_meta * R_eff

    xi_st = np.clip((r_raw_st - r_hub_meta) / max(R_eff - r_hub_meta, 1.0e-9), 0.0, 1.0)
    pd_st = np.array([float(s.pitch_over_D) for s in sts], dtype=np.float64)
    cd_st = np.array([float(s.chord_m) / D_eff for s in sts], dtype=np.float64)
    sk_st = np.array([float(s.skew_deg) for s in sts], dtype=np.float64)
    rk_st = np.array([float(s.rake_gen_m) / D_eff for s in sts], dtype=np.float64)
    tc_st = np.array([float(s.t_over_c) for s in sts], dtype=np.float64)
    fc_st = np.array([float(s.f_over_c) for s in sts], dtype=np.float64)

    # Invert chord & thickness positive soft-floors (`sqrt(raw^2 + 0.015^2)` and `sqrt(raw^2 + 0.008^2)`)
    cd_raw_st = np.sqrt(np.maximum(cd_st * cd_st - 0.015 * 0.015, 1.0e-8))
    tc_raw_st = np.sqrt(np.maximum(tc_st * tc_st - 0.008 * 0.008, 1.0e-8))

    # Match finite trailing-edge ratios & fit CST section weights directly to station profiles
    sec_dicts_for_cst = []
    te_m_list = []
    for s in sts:
        c_m = max(float(s.chord_m), 1.0e-6)
        te_m = max(float(s.te_thickness_m), float(s.y_upper[-1] - s.y_lower[-1]), 1.0e-6)
        te_m_list.append(te_m)
        sec_dicts_for_cst.append(
            {
                "s_grid": np.asarray(s.xi, dtype=np.float64),
                "chord_m": c_m,
                "t_over_c": float(s.t_over_c),
                "f_over_c": float(s.f_over_c),
                "t_te_over_c": te_m / c_m,
                "y_thick_half": np.asarray(s.y_thick, dtype=np.float64),
                "y_camber": np.asarray(s.y_camber, dtype=np.float64),
            }
        )
    cst_t_w, cst_c_w, t_te_oc = _fit_cst_weights_from_sections(sec_dicts_for_cst)
    t_te_min = float(np.clip(0.35 * float(np.min(te_m_list)), 2.0e-5, 0.045))

    ncp = int(np.clip(n_bspline_cp, 8, min(len(sts), 11)))
    cp_pd, ik_pd = _fit_regularized_cubic_bspline(xi_st, pd_st, n_cp=ncp, reg_lambda=1.0e-6)
    cp_cd, ik_cd = _fit_regularized_cubic_bspline(xi_st, cd_raw_st, n_cp=ncp, reg_lambda=1.0e-6)
    cp_sk, ik_sk = _fit_regularized_cubic_bspline(xi_st, sk_st, n_cp=ncp, reg_lambda=2.0e-6)
    cp_rk, ik_rk = _fit_regularized_cubic_bspline(xi_st, rk_st, n_cp=ncp, reg_lambda=2.0e-6)
    cp_tc, ik_tc = _fit_regularized_cubic_bspline(xi_st, tc_raw_st, n_cp=ncp, reg_lambda=1.0e-6)
    cp_fc, ik_fc = _fit_regularized_cubic_bspline(xi_st, fc_st, n_cp=ncp, reg_lambda=1.0e-6)

    init_spec = PropellerSpec(
        name=f"OffsetsTwin_{fp.stem}",
        Z=int(base_geom.Z),
        D_m=D_eff,
        hand=str(base_geom.hand),
        disk_center_cfd_m=[float(v) for v in disk_center_cfd_m],
        hub=HubSpec(hub_ratio=hr_meta),
        foil_family=FoilFamilySpec(
            family="cst",
            cst_thickness_weights=cst_t_w,
            cst_camber_weights=cst_c_w,
            t_te_over_c=float(np.clip(t_te_oc, 2.0e-4, 0.06)),
            t_te_min_m=t_te_min,
        ),
        radial_laws=RadialLawsBundle(
            pitch_over_D=_make_bspline_law_spec("pitch_over_D", cp_pd, ik_pd, pad_frac=0.45, abs_pad=0.18, floor_val=0.15),
            rake_over_D=_make_bspline_law_spec("rake_over_D", cp_rk, ik_rk, pad_frac=0.65, abs_pad=0.06),
            skew_deg=_make_bspline_law_spec("skew_deg", cp_sk, ik_sk, pad_frac=0.55, abs_pad=10.0),
            chord_over_D=_make_bspline_law_spec("chord_over_D", cp_cd, ik_cd, pad_frac=0.55, abs_pad=0.08, floor_val=1.0e-4),
            thickness_over_c=_make_bspline_law_spec("thickness_over_c", cp_tc, ik_tc, pad_frac=0.55, abs_pad=0.04, floor_val=1.0e-4),
            camber_over_c=_make_bspline_law_spec("camber_over_c", cp_fc, ik_fc, pad_frac=0.65, abs_pad=0.025, floor_val=0.0),
            tip_rake_over_D=_make_bspline_law_spec("tip_rake_over_D", [0.0] * ncp, ik_pd, pad_frac=0.5, abs_pad=0.02, all_locked=True),
        ),
    )

    # Assemble canonical disk-centered 3D cylindrical station cloud for exact JAX footpoint L-BFGS-B refinement
    cloud_parts: List[np.ndarray] = []
    for s in sts:
        pu = section_to_3d_cylindrical(
            s.s_upper,
            s.y_upper,
            r=float(s.r_m),
            phi_rad=float(s.phi_rad),
            skew_rad=float(s.skew_rad),
            rake_gen_m=float(s.rake_gen_m),
            hand=str(base_geom.hand),
            theta_blade_rad=0.0,
            disk_center=(0.0, 0.0, 0.0),
        )
        pl = section_to_3d_cylindrical(
            s.s_lower,
            s.y_lower,
            r=float(s.r_m),
            phi_rad=float(s.phi_rad),
            skew_rad=float(s.skew_rad),
            rake_gen_m=float(s.rake_gen_m),
            hand=str(base_geom.hand),
            theta_blade_rad=0.0,
            disk_center=(0.0, 0.0, 0.0),
        )
        cloud_parts.extend((pu, pl))
    cloud_3d = np.vstack(cloud_parts)

    th_clock0 = float(blade_clocking_angles_math(int(base_geom.Z), hand=str(base_geom.hand), convention="maritime_studio")[0])
    pf_spec, _, _ = _refine_propforge_spec_jax_least_squares(
        init_spec,
        cloud_3d,
        theta_clock0=th_clock0,
        max_iters=65,
        lock_pose=True,
    )

    errs_m = _compute_point_to_metasurface_errors_m(pf_spec, cloud_3d, theta_clock0=th_clock0)
    rms_m = float(np.sqrt(np.mean(errs_m * errs_m)))
    rms_mm = 1000.0 * rms_m
    max_mm = 1000.0 * float(np.max(errs_m))
    p95_mm = 1000.0 * float(np.percentile(errs_m, 95.0))

    nurbs_params = radial_nurbs.fit_geometry_to_radial_nurbs(base_geom)
    base_geom.metadata["propforge_reverse_engineered"] = {
        "engine": "propforge_offsets_twin_fitter",
        "source_format": fp.suffix.lower().lstrip("."),
        "rms_error_mm": round(rms_mm, 5),
        "max_error_mm": round(max_mm, 5),
        "p95_error_mm": round(p95_mm, 5),
        "rms_over_D": round(rms_m / max(D_eff, 1.0e-12), 7),
        "propforge_spec": pf_spec.model_dump(mode="json"),
        "radial_nurbs_params": nurbs_params.as_dict(),
    }

    st_summary = [
        {
            "r_over_R": float(s.r_over_R),
            "r_m": float(s.r_m),
            "chord_m": float(s.chord_m),
            "pitch_over_D": float(s.pitch_over_D),
            "skew_deg": float(s.skew_deg),
            "t_over_c": float(s.t_over_c),
            "f_over_c": float(s.f_over_c),
        }
        for s in sts
    ]

    return ReverseEngineeringResult(
        propforge_spec=pf_spec,
        hullres_geometry=base_geom,
        radial_nurbs_params=nurbs_params,
        rms_error_m=rms_m,
        rms_error_mm=rms_mm,
        max_error_mm=max_mm,
        p95_error_mm=p95_mm,
        rms_over_D=rms_m / max(D_eff, 1.0e-12),
        detected_Z=int(base_geom.Z),
        detected_D_m=D_eff,
        detected_hub_ratio=hr_eff,
        detected_hand=str(base_geom.hand),
        extracted_stations=st_summary,
        source_format=fp.suffix.lower().lstrip("."),
    )
