"""Global Bicubic (`p=3, q=3`) `C2` Tensor-Product NURBS Surface Fitter in pure JAX `float64`.

Core interpolation `fit_bicubic_nurbs_jax` runs in pure functional `jax.numpy` (`float64`) with cosine-adapted
Piegl-Tiller averaged clamped knot vectors (differentiable via `jax.jacfwd`, zero top-level CAD imports).
Lazy exporters `to_geomdl_surface` and `to_rhino3dm_surface` materialize `geomdl` and `rhino3dm` NURBS objects.
"""

from __future__ import annotations

from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np

from .radial_laws import _bspline_basis_matrix

jax.config.update("jax_enable_x64", True)


def averaged_clamped_knots_jax(params_1d: jnp.ndarray, degree: int = 3) -> jnp.ndarray:
    """Construct Piegl-Tiller (`The NURBS Book` Eq. 9.8) cosine-adapted clamped knot vector of degree `p`.

    Guarantees the Schoenberg-Whitney condition `N_{i,p}(t_i) > 0` so global B-spline collocation is nonsingular.
    """
    t = jnp.asarray(params_1d, dtype=jnp.float64)
    n_pts = t.shape[0]
    if n_pts < degree + 1:
        raise ValueError(f"Need at least {degree + 1} grid points for degree-{degree} NURBS fit (got {n_pts})")

    n_internal = n_pts - degree - 1
    zeros = jnp.zeros(degree + 1, dtype=jnp.float64)
    ones = jnp.ones(degree + 1, dtype=jnp.float64)
    if n_internal == 0:
        return jnp.concatenate([zeros, ones])

    # Internal knot j (1..n_internal) = (1/degree) * sum_{r=j}^{j+degree-1} t[r]
    acc = jnp.zeros(n_internal, dtype=jnp.float64)
    for offset in range(1, degree + 1):
        acc = acc + t[offset : offset + n_internal]
    internal = acc / float(degree)
    return jnp.concatenate([zeros, internal, ones])


def fit_bicubic_nurbs_jax(
    surface_grid: jnp.ndarray,
    u_grid: jnp.ndarray,
    v_grid: jnp.ndarray,
    *,
    degree_u: int = 3,
    degree_v: int = 3,
) -> Dict[str, Any]:
    """Solve global `(p=3, q=3)` `C2` tensor-product B-spline/NURBS surface interpolation in `float64`.

    Solves `B_u @ P @ B_v^T = S` for control net `P` of shape `(N_u, N_v, 3)`.
    """
    S = jnp.asarray(surface_grid, dtype=jnp.float64)
    u = jnp.asarray(u_grid, dtype=jnp.float64)
    v = jnp.asarray(v_grid, dtype=jnp.float64)
    nu, nv, dim = S.shape

    knots_u = averaged_clamped_knots_jax(u, degree=degree_u)
    knots_v = averaged_clamped_knots_jax(v, degree=degree_v)

    # Collocation basis matrices: _bspline_basis_matrix returns (n_basis, n_eval) -> transpose to (n_eval, n_basis)
    B_u = _bspline_basis_matrix(u, knots_u, degree=degree_u).T  # (nu, nu)
    B_v = _bspline_basis_matrix(v, knots_v, degree=degree_v).T  # (nv, nv)

    # Step 1: Solve B_u @ Q = S_flat -> Q of shape (nu, nv * dim)
    Q = jnp.linalg.solve(B_u, S.reshape(nu, nv * dim)).reshape(nu, nv, dim)

    # Step 2: Solve B_v @ P^T = Q^T along axis 1 -> P of shape (nu, nv, dim)
    Q_perm = jnp.transpose(Q, (1, 0, 2)).reshape(nv, nu * dim)
    P_perm = jnp.linalg.solve(B_v, Q_perm).reshape(nv, nu, dim)
    control_points = jnp.transpose(P_perm, (1, 0, 2))

    return {
        "degree_u": int(degree_u),
        "degree_v": int(degree_v),
        "knots_u": knots_u,
        "knots_v": knots_v,
        "control_points": control_points,
        "weights": jnp.ones((nu, nv), dtype=jnp.float64),
    }


def evaluate_nurbs_grid_jax(nurbs_data: Dict[str, Any], u_eval: jnp.ndarray, v_eval: jnp.ndarray) -> jnp.ndarray:
    """Evaluate a tensor-product NURBS surface dict on `(u_eval, v_eval)` in pure `jax.numpy`."""
    pu = int(nurbs_data["degree_u"])
    pv = int(nurbs_data["degree_v"])
    ku = jnp.asarray(nurbs_data["knots_u"], dtype=jnp.float64)
    kv = jnp.asarray(nurbs_data["knots_v"], dtype=jnp.float64)
    P = jnp.asarray(nurbs_data["control_points"], dtype=jnp.float64)
    W = jnp.asarray(nurbs_data["weights"], dtype=jnp.float64)

    Bu = _bspline_basis_matrix(jnp.asarray(u_eval, dtype=jnp.float64), ku, degree=pu).T  # (mu, nu)
    Bv = _bspline_basis_matrix(jnp.asarray(v_eval, dtype=jnp.float64), kv, degree=pv).T  # (mv, nv)

    PW = P * W[..., None]
    num = jnp.einsum("ai,ijc,bj->abc", Bu, PW, Bv)
    den = jnp.einsum("ai,ij,bj->ab", Bu, W, Bv)[..., None]
    return num / jnp.maximum(den, 1.0e-15)


def to_geomdl_surface(nurbs_data: Dict[str, Any]) -> Any:
    """Materialize a `geomdl.BSpline.Surface` / `geomdl.NURBS.Surface` from `fit_bicubic_nurbs_jax` output."""
    from geomdl import NURBS

    P = np.asarray(nurbs_data["control_points"], dtype=float)
    W = np.asarray(nurbs_data["weights"], dtype=float)
    nu, nv, _ = P.shape

    surf = NURBS.Surface()
    surf.degree_u = int(nurbs_data["degree_u"])
    surf.degree_v = int(nurbs_data["degree_v"])

    # geomdl set_ctrlpts(..., size_u, size_v) expects v-fastest flat ordering of [x, y, z] + separate weights
    ctrlpts_2d = []
    for i in range(nu):
        row = []
        for j in range(nv):
            w = float(W[i, j])
            row.append([float(P[i, j, 0]) * w, float(P[i, j, 1]) * w, float(P[i, j, 2]) * w, w])
        ctrlpts_2d.append(row)
    surf.ctrlpts2d = ctrlpts_2d
    surf.knotvector_u = np.asarray(nurbs_data["knots_u"], dtype=float).tolist()
    surf.knotvector_v = np.asarray(nurbs_data["knots_v"], dtype=float).tolist()
    return surf


def to_rhino3dm_surface(nurbs_data: Dict[str, Any]) -> Any:
    """Materialize a valid OpenNURBS `rhino3dm.NurbsSurface` from `fit_bicubic_nurbs_jax` output.

    OpenNURBS stores `nu + degree_u - 1` knots (stripping the single outer superfluous knot at each end)
    and homogeneous control points `Point4d(w*x, w*y, w*z, w)` when `isRational=True`.
    """
    import rhino3dm as r3d

    P = np.asarray(nurbs_data["control_points"], dtype=float)
    W = np.asarray(nurbs_data["weights"], dtype=float)
    nu, nv, _ = P.shape
    pu = int(nurbs_data["degree_u"])
    pv = int(nurbs_data["degree_v"])
    is_rat = not bool(np.allclose(W, 1.0, atol=1.0e-14))

    surf = r3d.NurbsSurface.Create(3, is_rat, pu + 1, pv + 1, nu, nv)
    ku = np.asarray(nurbs_data["knots_u"], dtype=float)[1:-1]
    kv = np.asarray(nurbs_data["knots_v"], dtype=float)[1:-1]

    for idx, val in enumerate(ku):
        surf.KnotsU[idx] = float(val)
    for idx, val in enumerate(kv):
        surf.KnotsV[idx] = float(val)

    for i in range(nu):
        for j in range(nv):
            x, y, z = float(P[i, j, 0]), float(P[i, j, 1]), float(P[i, j, 2])
            if is_rat:
                w = float(W[i, j])
                surf.Points.SetPoint(i, j, r3d.Point4d(w * x, w * y, w * z, w))
            else:
                surf.Points.SetPoint(i, j, r3d.Point3d(x, y, z))
    return surf
