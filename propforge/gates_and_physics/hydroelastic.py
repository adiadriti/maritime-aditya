"""Cold-to-Hot Inverse Manufacturing Pre-Twist Solver (`S_jig^(k+1) = S_hot - delta_u_load(S_jig^(k))`).

Maps 3D structural FEA / beam-shell deflections back onto the `(u, v)` MetaSurface grid and solves the nonlinear
fixed-point inverse jig problem via Aitken Delta^2 dynamic relaxation, refitting cold-mold `C2` bicubic NURBS.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional

import jax.numpy as jnp
import numpy as np

from propforge.math_kernel.metasurface import evaluate_metasurface_grid_jax
from propforge.math_kernel.nurbs_fit import fit_bicubic_nurbs_jax


def map_nodal_fea_deflections_to_uv(
    s_uv_grid: np.ndarray,
    fea_nodes_xyz: np.ndarray,
    fea_disp_uvw: np.ndarray,
    *,
    k_neighbors: int = 8,
) -> np.ndarray:
    """Map arbitrary 3D structural FEA nodal displacements `(N_fea, 3)` onto a `(N_u, N_v, 3)` MetaSurface grid."""
    from scipy.spatial import cKDTree

    pts_uv = np.asarray(s_uv_grid, dtype=np.float64)
    nodes = np.asarray(fea_nodes_xyz, dtype=np.float64)
    disps = np.asarray(fea_disp_uvw, dtype=np.float64)

    k_eff = min(int(k_neighbors), len(nodes))
    tree = cKDTree(nodes)
    dists, idx = tree.query(pts_uv.reshape(-1, 3), k=k_eff)
    if k_eff == 1:
        return disps[idx].reshape(pts_uv.shape)

    weights = 1.0 / np.maximum(dists**2, 1.0e-16)
    weights /= np.sum(weights, axis=-1, keepdims=True)
    interp = np.einsum("nk,nkd->nd", weights, disps[idx])
    return interp.reshape(pts_uv.shape)


def build_coupled_bending_torsion_operator(
    spec: Any,
    *,
    tip_flap_fraction_of_D: float = 0.0085,
    tip_twist_deg: float = -1.65,
) -> Callable[[np.ndarray], np.ndarray]:
    """Construct a nonlinear coupled cantilever bending + elastic pitch-twist deflection operator `delta_u(S)`.

    Models flexible marine blades (especially high-skew Cu3 NAB & CFRP composite blades) where elastic flapwise
    bending couples nonlinearly with section pitch orientation and torsional pitch-washout twist around the elastic axis.
    """
    D = float(spec.D_m)
    R = float(spec.R_m)
    r_h = float(spec.r_hub_m)
    e_ratio = 120.0e9 / float(spec.operating_point.material.youngs_modulus_Pa)
    w_tip_m = float(tip_flap_fraction_of_D) * D * min(e_ratio, 2.5)
    th_tip_rad = math.radians(float(tip_twist_deg)) * min(e_ratio, 2.5)

    def _deflection_op(s_current: np.ndarray) -> np.ndarray:
        pts = np.asarray(s_current, dtype=np.float64)
        r_cyl = np.hypot(pts[..., 1], pts[..., 2])
        xi = np.clip((r_cyl - r_h) / max(R - r_h, 1.0e-9), 0.0, 1.0)

        # Cantilever Euler-Bernoulli quartic flap mode + quadratic St. Venant torsion mode
        flap_mode = (xi**2) * (6.0 - 4.0 * xi + xi**2) / 3.0
        twist_angle = th_tip_rad * xi * (2.0 - xi)

        # Elastic axis at mid-chord average across u at each span column j
        elastic_axis = np.mean(pts, axis=0, keepdims=True)
        rel = pts - elastic_axis

        # Local torsional rotation around radial axis e_r + axial thrust bending (+X upstream = -w_tip)
        er_y = pts[..., 1] / np.maximum(r_cyl, 1.0e-9)
        er_z = pts[..., 2] / np.maximum(r_cyl, 1.0e-9)
        er = np.stack([np.zeros_like(er_y), er_y, er_z], axis=-1)

        # Rodrigues small/moderate rotation displacement: (cos(a)-1)*(v - (e.v)e) + sin(a)*(e x v)
        ca = np.cos(twist_angle)[..., None]
        sa = np.sin(twist_angle)[..., None]
        edot = np.sum(er * rel, axis=-1, keepdims=True)
        perp = rel - edot * er
        ecross = np.cross(er, rel)
        u_torsion = (ca - 1.0) * perp + sa * ecross

        # Nonlinear geometric stiffening coupling depending slightly on current axial rake position
        rake_coupling = 1.0 + 0.12 * (pts[..., 0] / max(D, 1.0e-6))
        u_flap_x = -w_tip_m * flap_mode * rake_coupling
        u_flap = np.stack([u_flap_x, np.zeros_like(u_flap_x), np.zeros_like(u_flap_x)], axis=-1)

        return u_flap + u_torsion

    return _deflection_op


def solve_cold_to_hot_pretwist(
    spec: Any,
    deflection_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    *,
    tol_rel_D: float = 1.0e-5,
    max_iters: int = 25,
    n_u: int = 45,
    n_v: int = 31,
) -> Dict[str, Any]:
    """Solve `S_jig + delta_u_load(S_jig) == S_hot` via Aitken-accelerated fixed-point iteration."""
    D = float(spec.D_m)
    hot_grid = evaluate_metasurface_grid_jax(spec, n_u=n_u, n_v=n_v, xi_min=0.0)
    s_hot = np.asarray(hot_grid["S"], dtype=np.float64)
    u_g = hot_grid["u"]
    v_g = hot_grid["v"]

    op_fn = deflection_fn if deflection_fn is not None else build_coupled_bending_torsion_operator(spec)

    s_jig = s_hot.copy()
    omega_relax = 0.85
    prev_res: Optional[np.ndarray] = None
    history_rel_err: list[float] = []
    converged = False

    for it in range(1, int(max_iters) + 1):
        du = np.asarray(op_fn(s_jig), dtype=np.float64)
        # Residual of forward loaded equilibrium: R_k = (S_jig + du(S_jig)) - S_hot
        res = (s_jig + du) - s_hot
        rel_err = float(np.max(np.linalg.norm(res, axis=-1))) / max(D, 1.0e-9)
        history_rel_err.append(rel_err)

        if rel_err < float(tol_rel_D):
            converged = True
            break

        if prev_res is not None:
            d_res = res - prev_res
            denom = float(np.sum(d_res * d_res))
            if denom > 1.0e-24:
                aitken = -omega_relax * float(np.sum(prev_res * d_res)) / denom
                omega_relax = float(np.clip(aitken, 0.25, 1.15))

        prev_res = res.copy()
        target_next = s_hot - du
        s_jig = (1.0 - omega_relax) * s_jig + omega_relax * target_next

    # Final verification & bicubic C2 NURBS refit of cold manufacturing mold surface
    du_final = np.asarray(op_fn(s_jig), dtype=np.float64)
    s_loaded_hot = s_jig + du_final
    final_max_err_m = float(np.max(np.linalg.norm(s_loaded_hot - s_hot, axis=-1)))
    final_rel_err = final_max_err_m / max(D, 1.0e-9)
    if final_rel_err < float(tol_rel_D):
        converged = True

    max_pretwist_disp_m = float(np.max(np.linalg.norm(s_jig - s_hot, axis=-1)))
    cold_nurbs = fit_bicubic_nurbs_jax(jnp.asarray(s_jig), u_g, v_g)

    return {
        "converged": converged,
        "iterations": len(history_rel_err),
        "final_rel_error_over_D": final_rel_err,
        "final_max_error_m": final_max_err_m,
        "max_pretwist_offset_mm": max_pretwist_disp_m * 1000.0,
        "history_rel_error": history_rel_err,
        "S_hot": s_hot,
        "S_jig_cold": s_jig,
        "S_loaded_recovered": s_loaded_hot,
        "cold_nurbs": cold_nurbs,
    }
