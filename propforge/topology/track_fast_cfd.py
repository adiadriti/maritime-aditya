"""Track A (Zero-Crash Optimization & CFD Meshing Track): Analytical Wet Skins + Implicit F-Rep Fillet + Manifold3D CSG.

Non-Negotiable Invariants (AGENTS.md Section 2 & Section 4.5):
1. NO VOXELIZATION ON WET LIFTING SURFACES: Outer hydrofoil blade surfaces (`r >= r_hub + 1.5 * r_fillet_max`)
   come strictly from analytical `(u, v)` cosine-clustered evaluation (`s -> 0` LE, `s -> 1` finite TE, `G2` tip cap).
2. NARROW-BAND TOROIDAL F-REP ROOT FILLET COLLAR: Constructed strictly inside `r < r_hub + 1.42 * r_fillet_max`
   using `fidgetpy` symbolic F-Rep (with pure vectorized JAX SDF + `Manifold.level_set` fallback). Variable chordwise
   fillet radius follows `r_f(s) = r_f_mid * (0.25 + 0.75 * sin(pi * s)^beta)` blended via a `C2` cubic polynomial
   smooth-minimum `smin_cubic(d_hub, d_blade, r_f(s))` with inward non-coplanar tangent tucking.
3. PERSISTENT SEMANTIC BOUNDARY IDS: Every output triangle carries an `OriginalID` mapped to
   `blade_suction`, `blade_pressure`, `blade_le`, `blade_te`, `blade_tip`, `root_fillet`, `hub`, `duct`, `mrf_fluid`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import manifold3d as m3d
import numpy as np

from propforge.math_kernel.hydrofoils import _NACA66_MOD_UNIT_SHAPE, _NACA66_PEAK_S, _NACA66_PEAK_VAL, _S_DENSE, _SQRT_S_DENSE
from propforge.math_kernel.metasurface import (
    blade_clocking_angles_math,
    evaluate_metasurface_grid_jax,
    evaluate_surface_and_jacobian,
    hand_sign,
)
from propforge.math_kernel.radial_laws import eval_bernstein, evaluate_radial_laws_bundle

from .semantic_ids import PATCH_INDEX_MAP, SEMANTIC_PATCH_NAMES, SemanticIDRegistry
from .track_cam_brep import duct_meridian_profile, hub_meridian_profile

jax.config.update("jax_enable_x64", True)


@dataclass
class FastCFDAssemblyResult:
    """Complete verified 2-manifold solid/fluid output from Track A."""

    manifold: m3d.Manifold
    vertices_m: np.ndarray           # (N_v, 3) float64
    triangles: np.ndarray            # (N_t, 3) uint32
    triangle_patch_codes: np.ndarray # (N_t,) int32 indexing SEMANTIC_PATCH_NAMES
    patch_triangle_counts: Dict[str, int]
    vertex_scalars: Dict[str, np.ndarray]
    watertight_report: Dict[str, Any]
    r_fillet_max_m: float
    r_wet_analytical_floor_m: float
    backend_used: str                # "fidgetpy" | "jax_level_set" | "unfilleted"


def _build_runs_mesh64(
    vertices: np.ndarray,
    tri_groups: List[Tuple[int, np.ndarray]],
) -> m3d.Mesh64:
    """Pack multiple `(original_id, tris_array)` runs sharing `vertices` into a `manifold3d.Mesh64`."""
    non_empty = [(int(oid), np.asarray(t, dtype=np.uint64)) for oid, t in tri_groups if len(t) > 0]
    all_tris = np.ascontiguousarray(np.vstack([t for _, t in non_empty]), dtype=np.uint64)
    run_index = [0]
    run_oid = []
    acc = 0
    for oid, t in non_empty:
        acc += 3 * int(len(t))
        run_index.append(acc)
        run_oid.append(oid)

    vp = np.ascontiguousarray(vertices, dtype=np.float64)
    if not vp.flags.writeable:
        vp = vp.copy()
    tv = np.ascontiguousarray(all_tris, dtype=np.uint64)
    if not tv.flags.writeable:
        tv = tv.copy()

    return m3d.Mesh64(
        vert_properties=vp,
        tri_verts=tv,
        run_index=np.array(run_index, dtype=np.uint64, copy=True),
        run_original_id=np.array(run_oid, dtype=np.uint32, copy=True),
    )


def _orient_triangles_outward(vertices: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Verify positive signed divergence volume of a closed triangle mesh; flip winding if negative."""
    v0 = vertices[tris[:, 0]]
    v1 = vertices[tris[:, 1]]
    v2 = vertices[tris[:, 2]]
    vol6 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))))
    if vol6 < 0.0:
        return tris[:, [0, 2, 1]].copy()
    return tris


def build_analytical_blade_manifold(
    spec: Any,
    registry: SemanticIDRegistry,
    *,
    theta_clock: float = 0.0,
    n_u: Optional[int] = None,
    n_v: Optional[int] = None,
    xi_min: float = -0.12,
    apply_disk_center: bool = False,
) -> Tuple[m3d.Manifold, Dict[str, Any]]:
    """Triangulate one closed genus-0 blade directly on its analytical cosine-clustered `(u, v)` grid.

    Zero voxelization anywhere on the blade:
    - `u in [0, 1]` wraps Pressure TE (`0`) -> LE (`0.5`) -> Suction TE (`1`) with cosine LE & TE clustering.
    - `v in [0, 1]` spans `xi in [-0.12, 1.0]` closing watertightly onto the `M + 1` unique G2 tip-spine vertices.
    - Every triangle is tagged with its exact semantic `OriginalID`:
      `blade_pressure`, `blade_le`, `blade_suction`, `blade_te`, `blade_tip` (and `hub` on the embedded root cap).
    """
    nu_raw = int(n_u if n_u is not None else spec.foil_family.n_chord)
    nu = nu_raw if (nu_raw % 2 == 1) else (nu_raw + 1)  # enforce odd N_u so u=0.5 hits exact LE vertex M
    nv = int(n_v if n_v is not None else spec.foil_family.n_radial)
    M = (nu - 1) // 2

    grid = evaluate_metasurface_grid_jax(
        spec,
        n_u=nu,
        n_v=nv,
        xi_min=xi_min,
        theta_clock=theta_clock,
        apply_disk_center=apply_disk_center,
    )
    S = np.asarray(grid["S"], dtype=np.float64)        # (nu, nv, 3)
    u_arr = np.asarray(grid["u"], dtype=np.float64)    # (nu,)
    xi_arr = np.asarray(grid["xi"], dtype=np.float64)  # (nv,)

    n_rings = nv - 1  # rings j = 0 .. nv - 2 have nu distinct vertices each
    ring_verts = S[:, :n_rings, :].transpose(1, 0, 2).reshape(-1, 3)  # (n_rings * nu, 3), index: j * nu + i
    root_center = np.mean(S[:, 0, :], axis=0, keepdims=True)          # index: idx_root_c
    # Unique tip spine vertices k = 0 .. M at j = nv - 1 (where S[k, -1] == S[2M - k, -1])
    tip_spine_verts = 0.5 * (S[: M + 1, -1, :] + S[2 * M : M - 1 : -1, -1, :] if M > 0 else S[:1, -1, :])
    # Note: S[2*M : M-1 : -1] when M > 0 slices indices 2M, 2M-1, ..., M -> exact length M+1!
    tip_spine_verts = np.vstack([0.5 * (S[k, -1, :] + S[2 * M - k, -1, :]) for k in range(M + 1)])

    idx_root_c = len(ring_verts)
    idx_tip_base = idx_root_c + 1
    all_verts = np.vstack([ring_verts, root_center, tip_spine_verts])

    # Chordwise LE band indices: s(u) = cos^2(pi * u) <= 0.045 around u = 0.5
    s_u = np.cos(math.pi * u_arr) ** 2
    le_mask = s_u <= 0.045

    tris_by_patch: Dict[str, List[Tuple[int, int, int]]] = {
        "blade_pressure": [],
        "blade_le": [],
        "blade_suction": [],
        "blade_te": [],
        "blade_tip": [],
        "hub": [],
    }

    # Determine if handedness reverses (u, v) surface winding; we check total volume sign below as well
    flip = hand_sign(spec.hand) < 0.0

    def _add_tri(patch: str, a: int, b: int, c: int) -> None:
        tris_by_patch[patch].append((a, c, b) if flip else (a, b, c))

    # 1. Embedded root cap fan at j = 0 (xi = -0.12, inside hub core)
    for i in range(nu):
        i_next = (i + 1) % nu
        _add_tri("hub", idx_root_c, i_next, i)

    # 2. Regular spanwise quad bands j = 0 .. n_rings - 2
    for j in range(n_rings - 1):
        xi_mid = 0.5 * (float(xi_arr[j]) + float(xi_arr[j + 1]))
        is_tip_band = xi_mid >= 0.982
        row0 = j * nu
        row1 = (j + 1) * nu

        for i in range(nu - 1):
            p00 = row0 + i
            p10 = row0 + i + 1
            p01 = row1 + i
            p11 = row1 + i + 1

            if is_tip_band:
                patch = "blade_tip"
            elif le_mask[i] and le_mask[i + 1]:
                patch = "blade_le"
            elif i < M:
                patch = "blade_pressure"
            else:
                patch = "blade_suction"

            _add_tri(patch, p00, p10, p11)
            _add_tri(patch, p00, p11, p01)

        # Blunt finite trailing-edge quad bridging Suction TE (i = 2M) -> Pressure TE (i = 0)
        te_s0 = row0 + (nu - 1)
        te_p0 = row0 + 0
        te_s1 = row1 + (nu - 1)
        te_p1 = row1 + 0
        _add_tri("blade_te", te_s0, te_p0, te_p1)
        _add_tri("blade_te", te_s0, te_p1, te_s1)

    # 3. G2 super-elliptic tip closure stitching ring `j_last = n_rings - 1` onto unique spine `t_0 .. t_M`
    row_last = (n_rings - 1) * nu
    # 3a. Blunt TE tip triangle closing `(2M -> 0 -> t_0)`
    _add_tri("blade_te", row_last + (nu - 1), row_last + 0, idx_tip_base + 0)
    # 3b. Pressure tip triangles `k = 0 .. M - 1`
    for k in range(M):
        pk = row_last + k
        pk1 = row_last + k + 1
        tk = idx_tip_base + k
        tk1 = idx_tip_base + k + 1
        _add_tri("blade_tip", pk, pk1, tk1)
        _add_tri("blade_tip", pk, tk1, tk)
    # 3c. Suction tip triangles `i = M .. 2M - 1` (spine index `k_hi = 2M - i`, `k_lo = 2M - (i + 1)`)
    for i in range(M, 2 * M):
        pi = row_last + i
        pi1 = row_last + i + 1
        k_hi = 2 * M - i
        k_lo = k_hi - 1
        t_hi = idx_tip_base + k_hi
        t_lo = idx_tip_base + k_lo
        _add_tri("blade_tip", pi, pi1, t_hi)
        _add_tri("blade_tip", pi1, t_lo, t_hi)

    # Verify global positive volume orientation across all runs jointly
    flat_all = np.vstack([np.asarray(v, dtype=np.uint64) for v in tris_by_patch.values() if len(v) > 0])
    v0 = all_verts[flat_all[:, 0]]
    v1 = all_verts[flat_all[:, 1]]
    v2 = all_verts[flat_all[:, 2]]
    need_global_flip = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) < 0.0

    tri_groups: List[Tuple[int, np.ndarray]] = []
    for pname, tlist in tris_by_patch.items():
        if not tlist:
            continue
        arr = np.asarray(tlist, dtype=np.uint64)
        if need_global_flip:
            arr = arr[:, [0, 2, 1]]
        oid = registry.allocate(pname)
        tri_groups.append((oid, arr))

    mesh64 = _build_runs_mesh64(all_verts, tri_groups)
    mf = m3d.Manifold(mesh64)
    if mf.status() != m3d.Error.NoError:
        if nu < 53 or nv < 37:
            return build_analytical_blade_manifold(
                spec,
                registry,
                theta_clock=theta_clock,
                n_u=max(nu + 16, 53),
                n_v=max(nv + 14, 37),
                xi_min=xi_min,
                apply_disk_center=apply_disk_center,
            )
        raise RuntimeError(f"Analytical blade Manifold construction failed with status: {mf.status()}")

    return mf, {"S": S, "u": u_arr, "xi": xi_arr, "vertices": all_verts}


def build_revolved_profile_manifold(
    x_prof: np.ndarray,
    r_prof: np.ndarray,
    registry: SemanticIDRegistry,
    patch_name: str,
    *,
    closed_loop: bool,
    n_theta: int = 96,
    theta_offset: float = 0.0,
    disk_center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    boss_cap_x_start: Optional[float] = None,
) -> m3d.Manifold:
    """Build a watertight 2-manifold solid of revolution around `+X` (either capped axis-solid or closed torus)."""
    xp, yp, zp = float(disk_center[0]), float(disk_center[1]), float(disk_center[2])
    xm = np.asarray(x_prof, dtype=np.float64)
    rm = np.asarray(r_prof, dtype=np.float64)
    nt = int(n_theta)
    thetas = float(theta_offset) + (2.0 * math.pi * np.arange(nt, dtype=np.float64) / float(nt))
    ct = np.cos(thetas)
    st = np.sin(thetas)

    if not closed_loop:
        # Axisymmetric hub+boss solid capped on the +X axis at both ends (xm[0] and xm[-1])
        m = len(xm)
        rings = []
        for j in range(m):
            xj = np.full(nt, xp + float(xm[j]), dtype=np.float64)
            yj = yp + float(rm[j]) * ct
            zj = zp + float(rm[j]) * st
            rings.append(np.column_stack([xj, yj, zj]))
        ring_verts = np.vstack(rings)
        c_fwd = np.array([[xp + float(xm[0]), yp, zp]], dtype=np.float64)
        c_aft = np.array([[xp + float(xm[-1]), yp, zp]], dtype=np.float64)
        idx_fwd = len(ring_verts)
        idx_aft = idx_fwd + 1
        verts = np.vstack([ring_verts, c_fwd, c_aft])

        split_cap = (
            boss_cap_x_start is not None
            and patch_name == "hub"
            and m >= 3
            and float(xm[0]) < float(boss_cap_x_start) < float(xm[-1])
        )
        tris_main: List[Tuple[int, int, int]] = []
        tris_cap: List[Tuple[int, int, int]] = []
        for k in range(nt):
            kn = (k + 1) % nt
            tris_main.append((idx_fwd, kn, k))
        for j in range(m - 1):
            r0 = j * nt
            r1 = (j + 1) * nt
            x_mid = 0.5 * (float(xm[j]) + float(xm[j + 1]))
            tgt = tris_cap if (split_cap and x_mid >= float(boss_cap_x_start) - 1.0e-9) else tris_main
            for k in range(nt):
                kn = (k + 1) % nt
                tgt.append((r0 + k, r0 + kn, r1 + kn))
                tgt.append((r0 + k, r1 + kn, r1 + k))
        last_r = (m - 1) * nt
        aft_tgt = tris_cap if split_cap else tris_main
        for k in range(nt):
            kn = (k + 1) % nt
            aft_tgt.append((idx_aft, last_r + k, last_r + kn))

        all_t = np.asarray(tris_main + tris_cap, dtype=np.uint64)
        v0, v1, v2 = verts[all_t[:, 0]], verts[all_t[:, 1]], verts[all_t[:, 2]]
        flip = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) < 0.0
        groups_rev: List[Tuple[int, np.ndarray]] = []
        arr_main = np.asarray(tris_main, dtype=np.uint64)
        if flip:
            arr_main = arr_main[:, [0, 2, 1]].copy()
        groups_rev.append((registry.allocate(patch_name), arr_main))
        if tris_cap:
            arr_cap = np.asarray(tris_cap, dtype=np.uint64)
            if flip:
                arr_cap = arr_cap[:, [0, 2, 1]].copy()
            groups_rev.append((registry.allocate("boss_cap"), arr_cap))
        mesh64 = _build_runs_mesh64(verts, groups_rev)
        mf = m3d.Manifold(mesh64)
        if mf.status() != m3d.Error.NoError:
            raise RuntimeError(f"Revolved '{patch_name}' Manifold failed with status: {mf.status()}")
        return mf
    else:
        # Toroidal duct shroud loop: strip duplicate endpoint if xm[0] == xm[-1] & rm[0] == rm[-1]
        if math.hypot(float(xm[-1] - xm[0]), float(rm[-1] - rm[0])) < 1.0e-9:
            xm = xm[:-1]
            rm = rm[:-1]
        m = len(xm)
        rings = []
        for j in range(m):
            xj = np.full(nt, xp + float(xm[j]), dtype=np.float64)
            yj = yp + float(rm[j]) * ct
            zj = zp + float(rm[j]) * st
            rings.append(np.column_stack([xj, yj, zj]))
        verts = np.vstack(rings)
        tris = []
        for j in range(m):
            jn = (j + 1) % m
            r0 = j * nt
            r1 = jn * nt
            for k in range(nt):
                kn = (k + 1) % nt
                tris.append((r0 + k, r0 + kn, r1 + kn))
                tris.append((r0 + k, r1 + kn, r1 + k))
        tri_arr = _orient_triangles_outward(verts, np.asarray(tris, dtype=np.uint64))

    oid = registry.allocate(patch_name)
    mesh64 = _build_runs_mesh64(verts, [(oid, tri_arr)])
    mf = m3d.Manifold(mesh64)
    if mf.status() != m3d.Error.NoError:
        raise RuntimeError(f"Revolved '{patch_name}' Manifold failed with status: {mf.status()}")
    return mf


def _compute_safe_fillet_params(spec: Any) -> Dict[str, Any]:
    """Compute root section polynomials and safe chordwise mid-fillet radius `r_f_mid_m`."""
    D = float(spec.D_m)
    R = float(spec.R_m)
    r_h = float(spec.r_hub_m)
    Z = int(spec.Z)

    xi_band = np.array([-0.04, 0.02, 0.08], dtype=np.float64)
    laws = evaluate_radial_laws_bundle(spec, xi_band)
    r_band = r_h + xi_band * (R - r_h)

    c_band = np.asarray(laws["chord_over_D"], dtype=np.float64) * D
    p_band = np.asarray(laws["pitch_over_D"], dtype=np.float64) * D
    phi_band = np.arctan2(p_band, 2.0 * math.pi * r_band)
    xg_band = (np.asarray(laws["rake_over_D"], dtype=np.float64) + np.asarray(laws["tip_rake_over_D"], dtype=np.float64)) * D
    sk_band = np.asarray(laws["skew_rad"], dtype=np.float64)
    toc_band = np.asarray(laws["thickness_over_c"], dtype=np.float64)
    foc_band = np.asarray(laws["camber_over_c"], dtype=np.float64)

    x_ref_band = xg_band + r_band * sk_band * np.tan(phi_band)

    # Root values at xi = 0
    laws0 = evaluate_radial_laws_bundle(spec, np.array([0.0], dtype=np.float64))
    c_root = float(laws0["chord_over_D"][0]) * D
    toc_root = float(laws0["thickness_over_c"][0])
    t_root_m = toc_root * c_root
    phi_root = math.atan2(float(laws0["pitch_over_D"][0]) * D, 2.0 * math.pi * r_h)

    # Inter-blade normal cascade throat clearance at hub so adjacent root fillets never bridge
    pitch_circ = (2.0 * math.pi * r_h) / float(Z)
    normal_passage = pitch_circ * math.sin(phi_root) - t_root_m
    safe_cap = max(0.34 * normal_passage, 0.003 * D)
    r_f_req = float(spec.fillet.r_f_mid_over_t_root) * t_root_m
    r_f_mid_m = float(np.clip(min(r_f_req, safe_cap), 0.002 * D, 0.14 * r_h))

    # Local linear radial Taylor coefficients around r_h over the narrow root collar [r_h - 0.5*r_f, r_h + 1.4*r_f]
    dr = r_band[2] - r_band[0]

    def _lin(arr: np.ndarray) -> Tuple[float, float]:
        return float(arr[1]), float((arr[2] - arr[0]) / max(dr, 1.0e-9))

    # Fit simple quadratic polynomial y_t_half(s) ~= c_root * (k1 * sqrt(s)*(1-s) + k2 * s*(1-s)^2) + 0.5 * t_te * s
    t_te_root = max(float(spec.foil_family.t_te_over_c) * c_root, float(spec.foil_family.t_te_min_m))
    if spec.foil_family.family == "cst":
        a_tpl = jnp.asarray(spec.foil_family.cst_thickness_weights, dtype=jnp.float64)
        tpl_half = _SQRT_S_DENSE * (1.0 - _S_DENSE) * eval_bernstein(a_tpl, _S_DENSE)
        p_idx = int(jnp.argmax(tpl_half))
        scale_t = max(toc_root - float(_S_DENSE[p_idx]) * (t_te_root / c_root), 1.0e-3) / (2.0 * float(tpl_half[p_idx]))
        a_s_0 = float(a_tpl[0]) * scale_t
        a_s_mid = float(jnp.mean(a_tpl)) * scale_t
    else:
        scale_t = max(toc_root - _NACA66_PEAK_S * (t_te_root / c_root), 1.0e-3) / (2.0 * _NACA66_PEAK_VAL)
        a_s_0 = float(_NACA66_MOD_UNIT_SHAPE[0]) * scale_t
        a_s_mid = float(jnp.mean(_NACA66_MOD_UNIT_SHAPE[1:4])) * scale_t

    xh, rh = hub_meridian_profile(spec, n_axial=41)
    # Quadratic hub boss fit over the blade root axial extent
    x_root_min = float(np.min(x_ref_band)) - 0.65 * c_root
    x_root_max = float(np.max(x_ref_band)) + 0.65 * c_root
    x_fit = np.linspace(x_root_min, x_root_max, 17)
    r_fit = np.interp(x_fit, xh, rh)
    hub_poly = np.polyfit(x_fit, r_fit, deg=2)  # [p2, p1, p0]

    # Fit cubic polynomial p3*u^3 + p2*u^2 + p1*u + p0 to sin(pi*s)^beta via u = 4*s*(1-s) in [0, 1] (zero ln/exp!)
    s_fit = np.linspace(0.0, 1.0, 65, dtype=np.float64)
    u_fit = 4.0 * s_fit * (1.0 - s_fit)
    target_pow = np.power(np.maximum(np.sin(math.pi * s_fit), 0.0), float(spec.fillet.beta))
    sin_beta_poly = tuple(float(c) for c in np.polyfit(u_fit, target_pow, deg=3))  # [c3, c2, c1, c0]

    return {
        "D": D,
        "R": R,
        "r_h": r_h,
        "r_mid_band": float(r_band[1]),
        "eps_hand": float(hand_sign(spec.hand)),
        "c0_slope": _lin(c_band),
        "phi0_slope": _lin(phi_band),
        "xref0_slope": _lin(x_ref_band),
        "sk0_slope": _lin(sk_band),
        "foc0_slope": _lin(foc_band),
        "a_s_0": a_s_0,
        "a_s_mid": a_s_mid,
        "t_te_root": t_te_root,
        "r_f_mid_m": r_f_mid_m,
        "beta": float(spec.fillet.beta),
        "sin_beta_poly": sin_beta_poly,
        "hub_poly": tuple(float(v) for v in hub_poly),
        "bbox_x": (x_root_min - 1.5 * r_f_mid_m, x_root_max + 1.5 * r_f_mid_m),
        "bbox_r": (max(0.55 * r_h, r_h - 0.65 * r_f_mid_m), r_h + 1.38 * r_f_mid_m),
    }


def _collar_local_cartesian_bounds(fparams: Dict[str, Any], theta_center: float) -> Tuple[float, float, float, float, float, float]:
    """Compute tight Cartesian `[xmin, ymin, zmin, xmax, ymax, zmax]` around Blade 0's skewed root junction."""
    x_lo, x_hi = fparams["bbox_x"]
    r_hi = float(fparams["bbox_r"][1])
    # Angular half-span of root chord + fillet margin (capped at pi/2 so box tightly hugs Blade 0's half-cylinder)
    c_max = abs(fparams["c0_slope"][0]) + 0.12 * fparams["D"]
    dth_half = min(0.65 * c_max / max(fparams["r_h"], 1.0e-4) + 0.35, 1.48)
    angs = np.linspace(theta_center - dth_half, theta_center + dth_half, 25)
    r_lo_box = max(0.25 * fparams["r_h"], fparams["bbox_r"][0] - 0.15 * fparams["r_h"])

    ys = np.concatenate([r_lo_box * np.cos(angs), r_hi * np.cos(angs)])
    zs = np.concatenate([r_lo_box * np.sin(angs), r_hi * np.sin(angs)])
    pad = 1.5 * fparams["r_f_mid_m"]
    return (
        float(x_lo),
        float(np.min(ys) - pad),
        float(np.min(zs) - pad),
        float(x_hi),
        float(np.max(ys) + pad),
        float(np.max(zs) + pad),
    )


def _build_fidget_collar_manifold(
    fparams: Dict[str, Any],
    theta_clock: float,
    oid_fillet: int,
) -> m3d.Manifold:
    """Construct the narrow-band root-fillet collar via `fidgetpy` symbolic F-Rep expression tree."""
    from fidgetpy import math as fpm
    from fidgetpy.types import Tree

    x_t = Tree.x()
    y_t = Tree.y()
    z_t = Tree.z()

    def _c(val: float) -> Tree:
        return Tree.constant(float(val))

    def _clamp(expr: Tree, lo: float, hi: float) -> Tree:
        return fpm.min_(fpm.max_(expr, _c(lo)), _c(hi))

    r_cyl = (y_t.square() + z_t.square() + (1.0e-4 * fparams["D"]) ** 2).sqrt()
    p2, p1, p0 = fparams["hub_poly"]
    r_hub_x = _c(p0) + x_t * float(p1) + x_t.square() * float(p2)
    d_hub = r_cyl - r_hub_x

    dr = _clamp(r_cyl - fparams["r_mid_band"], -0.15 * fparams["D"], 0.15 * fparams["D"])
    c_r = _c(fparams["c0_slope"][0]) + dr * fparams["c0_slope"][1]
    phi_r = _c(fparams["phi0_slope"][0]) + dr * fparams["phi0_slope"][1]
    xref_r = _c(fparams["xref0_slope"][0]) + dr * fparams["xref0_slope"][1]
    sk_r = _c(fparams["sk0_slope"][0]) + dr * fparams["sk0_slope"][1]
    foc_r = _c(fparams["foc0_slope"][0]) + dr * fparams["foc0_slope"][1]

    # Center angular frame on the skewed root mid-chord meridian so y_rot > 0 everywhere on Blade 0's root!
    sk_center = float(fparams["sk0_slope"][0])
    th_center = float(theta_clock) + fparams["eps_hand"] * sk_center
    ct0, st0 = math.cos(th_center), math.sin(th_center)
    y_rot = y_t * ct0 + z_t * st0
    z_rot = z_t * ct0 - y_t * st0

    # Strictly positive y_rot_safe >= 0.12 * r_h eliminates atan2(0, 0) & +/-pi branch-cut NaNs in QEF gradients!
    y_rot_safe = fpm.max_(y_rot, _c(0.12 * fparams["r_h"]))
    dtheta_from_center = fpm.atan(z_rot / y_rot_safe)
    dtheta = dtheta_from_center * fparams["eps_hand"] - (sk_r - _c(sk_center))
    du = r_cyl * dtheta
    dx = x_t - xref_r

    sp = fpm.sin(phi_r)
    cp = fpm.cos(phi_r)
    x_2d = dx * sp + du * cp
    y_2d = du * sp - dx * cp

    s = _clamp(x_2d / fpm.max_(c_r, _c(1.0e-4)) + 0.5, 0.0, 1.0)
    sqrt_s = (s + 1.0e-6).sqrt()
    shape_s = _c(fparams["a_s_0"]) * (1.0 - s) + _c(fparams["a_s_mid"]) * s
    yt_s = fpm.max_(c_r * (sqrt_s * (1.0 - s) * shape_s) + s * (0.5 * fparams["t_te_root"]), _c(1.0e-4))
    yc_s = c_r * (foc_r * 4.0 * s * (1.0 - s))

    d_norm = (y_2d - yc_s).abs() - yt_s
    d_end = fpm.max_(x_2d.abs() - c_r * 0.5, _c(0.0))
    eps_box = 1.0e-4 * fparams["D"]
    d_blade = (
        fpm.min_(fpm.max_(d_norm, d_end), _c(0.0))
        + (fpm.max_(d_norm, _c(0.0)).square() + d_end.square() + eps_box * eps_box).sqrt()
        - eps_box
    )

    # Polynomial evaluation of r_f(s) = r_f_mid * (0.25 + 0.75 * sin(pi * s)^beta) via u_s = 4*s*(1-s) (100% NaN-free)
    u_s = s * (1.0 - s) * 4.0
    sb3, sb2, sb1, sb0 = fparams["sin_beta_poly"]
    sin_pow = _clamp(_c(sb0) + u_s * (_c(sb1) + u_s * (_c(sb2) + u_s * _c(sb3))), 0.0, 1.0)
    r_f = _c(fparams["r_f_mid_m"]) * (_c(0.25) + _c(0.75) * sin_pow)

    # Inward non-coplanar tangent tucking outside the active [0, r_f] blend zone
    over_hub = fpm.max_(d_hub - r_f, _c(0.0)) / (r_f * 0.30)
    over_blade = fpm.max_(d_blade - r_f, _c(0.0)) / (r_f * 0.30)
    a_tilde = d_hub + r_f * 0.28 * over_blade.square()
    b_tilde = d_blade + yt_s * 0.48 * over_hub.square()

    # Exact C2 cubic polynomial smooth-minimum: smin_cubic(a, b, r_f) = min(a, b) - (1/6) * r_f * h^3
    h = fpm.max_(r_f - (a_tilde - b_tilde).abs(), _c(0.0)) / r_f
    d_smin = fpm.min_(a_tilde, b_tilde) - (r_f * (1.0 / 6.0)) * (h * h * h)

    # Smooth toroidal + forward half-space shell strictly inside r < r_hub + 1.28 * r_f_mid (< r_hub + 1.5 * r_f_max!)
    r_cap_hi = fparams["r_f_mid_m"] * 1.28
    r_cap_lo = -fparams["r_f_mid_m"] * 0.38
    d_shell_hi = d_hub - _c(r_cap_hi)
    d_shell_lo = _c(r_cap_lo) - d_hub
    d_halfspace = _c(0.16 * fparams["r_h"]) - y_rot
    d_collar = fpm.max_(fpm.max_(fpm.max_(d_smin, d_shell_hi), d_shell_lo), d_halfspace)

    bx0, by0, bz0, bx1, by1, bz1 = _collar_local_cartesian_bounds(fparams, th_center)
    cx = 0.5 * (bx0 + bx1)
    cy = 0.5 * (by0 + by1)
    cz = 0.5 * (bz0 + bz1)
    half_scale = 0.54 * max(bx1 - bx0, by1 - by0, bz1 - bz0)

    fm = d_collar.mesh(6, float(cx), float(cy), float(cz), float(half_scale))
    verts = np.asarray(fm.vertices, dtype=np.float64)
    tris = np.asarray(fm.triangles, dtype=np.uint64)
    if len(verts) < 4 or len(tris) < 4 or not np.all(np.isfinite(verts)):
        raise RuntimeError("fidgetpy root collar mesh invalid or empty")

    mesh64 = _build_runs_mesh64(verts, [(oid_fillet, tris)])
    mesh64.merge()
    mf = m3d.Manifold(mesh64)
    if mf.status() != m3d.Error.NoError or mf.volume() <= 0.0:
        raise RuntimeError(f"fidgetpy collar Manifold status={mf.status()} vol={mf.volume()}")
    comps = mf.decompose()
    if len(comps) > 1:
        mf = max(comps, key=lambda c: float(c.volume()))
    mf_s = mf.simplify(2.0e-5 * float(fparams["D"]))
    if mf_s.status() == m3d.Error.NoError and float(mf_s.volume()) > 0.0:
        mf = mf_s
    return mf


def _build_jax_fallback_collar_manifold(
    fparams: Dict[str, Any],
    theta_clock: float,
    oid_fillet: int,
) -> m3d.Manifold:
    """Pure JAX narrow-band SDF + fast flat-list trilinear `Manifold.level_set` fallback (< 0.15s)."""
    sk_center = float(fparams["sk0_slope"][0])
    th_center = float(theta_clock) + fparams["eps_hand"] * sk_center
    ct0, st0 = math.cos(th_center), math.sin(th_center)
    p2, p1, p0 = fparams["hub_poly"]
    sb3, sb2, sb1, sb0 = fparams["sin_beta_poly"]

    def _collar_sdf_batch(pts_xyz: jnp.ndarray) -> jnp.ndarray:
        x_t = pts_xyz[:, 0]
        y_t = pts_xyz[:, 1]
        z_t = pts_xyz[:, 2]
        r_cyl = jnp.sqrt(y_t * y_t + z_t * z_t + (1.0e-4 * fparams["D"]) ** 2)
        r_hub_x = p0 + p1 * x_t + p2 * (x_t * x_t)
        d_hub = r_cyl - r_hub_x

        dr = jnp.clip(r_cyl - fparams["r_mid_band"], -0.15 * fparams["D"], 0.15 * fparams["D"])
        c_r = fparams["c0_slope"][0] + fparams["c0_slope"][1] * dr
        phi_r = fparams["phi0_slope"][0] + fparams["phi0_slope"][1] * dr
        xref_r = fparams["xref0_slope"][0] + fparams["xref0_slope"][1] * dr
        sk_r = fparams["sk0_slope"][0] + fparams["sk0_slope"][1] * dr
        foc_r = fparams["foc0_slope"][0] + fparams["foc0_slope"][1] * dr

        y_rot = y_t * ct0 + z_t * st0
        z_rot = z_t * ct0 - y_t * st0
        y_rot_safe = jnp.maximum(y_rot, 0.12 * fparams["r_h"])
        dtheta = jnp.arctan(z_rot / y_rot_safe) * fparams["eps_hand"] - (sk_r - sk_center)
        du = r_cyl * dtheta
        dx = x_t - xref_r

        sp, cp = jnp.sin(phi_r), jnp.cos(phi_r)
        x_2d = dx * sp + du * cp
        y_2d = du * sp - dx * cp

        s = jnp.clip(x_2d / jnp.maximum(c_r, 1.0e-4) + 0.5, 0.0, 1.0)
        sqrt_s = jnp.sqrt(s + 1.0e-6)
        shape_s = fparams["a_s_0"] * (1.0 - s) + fparams["a_s_mid"] * s
        yt_s = jnp.maximum(c_r * (sqrt_s * (1.0 - s) * shape_s) + s * (0.5 * fparams["t_te_root"]), 1.0e-4)
        yc_s = c_r * (foc_r * 4.0 * s * (1.0 - s))

        d_norm = jnp.abs(y_2d - yc_s) - yt_s
        d_end = jnp.maximum(jnp.abs(x_2d) - 0.5 * c_r, 0.0)
        eps_box = 1.0e-4 * fparams["D"]
        d_blade = (
            jnp.minimum(jnp.maximum(d_norm, d_end), 0.0)
            + jnp.sqrt(jnp.maximum(d_norm, 0.0) ** 2 + d_end**2 + eps_box**2)
            - eps_box
        )

        u_s = 4.0 * s * (1.0 - s)
        sin_pow = jnp.clip(sb0 + u_s * (sb1 + u_s * (sb2 + u_s * sb3)), 0.0, 1.0)
        r_f = fparams["r_f_mid_m"] * (0.25 + 0.75 * sin_pow)

        over_hub = jnp.maximum(d_hub - r_f, 0.0) / (0.30 * r_f)
        over_blade = jnp.maximum(d_blade - r_f, 0.0) / (0.30 * r_f)
        a_tilde = d_hub + 0.28 * r_f * (over_blade**2)
        b_tilde = d_blade + 0.48 * yt_s * (over_hub**2)

        h = jnp.maximum(r_f - jnp.abs(a_tilde - b_tilde), 0.0) / r_f
        d_smin = jnp.minimum(a_tilde, b_tilde) - (1.0 / 6.0) * r_f * (h**3)
        d_half = 0.16 * fparams["r_h"] - y_rot
        return jnp.maximum(
            jnp.maximum(jnp.maximum(d_smin, d_hub - 1.28 * fparams["r_f_mid_m"]), -0.38 * fparams["r_f_mid_m"] - d_hub),
            d_half,
        )

    bounds = _collar_local_cartesian_bounds(fparams, th_center)
    bx0, by0, bz0, bx1, by1, bz1 = bounds
    edge_len = float(max(0.32 * fparams["r_f_mid_m"], 0.0045 * fparams["D"]))

    nx_g = max(int(math.ceil((bx1 - bx0) / edge_len)) + 3, 18)
    ny_g = max(int(math.ceil((by1 - by0) / edge_len)) + 3, 18)
    nz_g = max(int(math.ceil((bz1 - bz0) / edge_len)) + 3, 18)

    gx = jnp.linspace(bx0, bx1, nx_g, dtype=jnp.float64)
    gy = jnp.linspace(by0, by1, ny_g, dtype=jnp.float64)
    gz = jnp.linspace(bz0, bz1, nz_g, dtype=jnp.float64)
    XX, YY, ZZ = jnp.meshgrid(gx, gy, gz, indexing="ij")
    pts = jnp.stack([XX.reshape(-1), YY.reshape(-1), ZZ.reshape(-1)], axis=-1)
    flat_vals = (-np.asarray(_collar_sdf_batch(pts), dtype=np.float64)).ravel().tolist()

    inv_dx = (nx_g - 1) / max(bx1 - bx0, 1.0e-9)
    inv_dy = (ny_g - 1) / max(by1 - by0, 1.0e-9)
    inv_dz = (nz_g - 1) / max(bz1 - bz0, 1.0e-9)
    stride_x = ny_g * nz_g
    stride_y = nz_g
    mx, my, mz = nx_g - 2, ny_g - 2, nz_g - 2

    def _fast_trilinear(x: float, y: float, z: float) -> float:
        fx = (x - bx0) * inv_dx
        fy = (y - by0) * inv_dy
        fz = (z - bz0) * inv_dz
        ix = 0 if fx < 0.0 else (mx if fx > mx else int(fx))
        iy = 0 if fy < 0.0 else (my if fy > my else int(fy))
        iz = 0 if fz < 0.0 else (mz if fz > mz else int(fz))
        tx = fx - ix
        ty = fy - iy
        tz = fz - iz
        otx, oty, otz = 1.0 - tx, 1.0 - ty, 1.0 - tz
        base = ix * stride_x + iy * stride_y + iz
        c00 = flat_vals[base] * otx + flat_vals[base + stride_x] * tx
        c01 = flat_vals[base + 1] * otx + flat_vals[base + stride_x + 1] * tx
        c10 = flat_vals[base + stride_y] * otx + flat_vals[base + stride_x + stride_y] * tx
        c11 = flat_vals[base + stride_y + 1] * otx + flat_vals[base + stride_x + stride_y + 1] * tx
        return (c00 * oty + c10 * ty) * otz + (c01 * oty + c11 * ty) * tz

    raw_mf = m3d.Manifold.level_set(_fast_trilinear, bounds, edge_len)
    m64 = raw_mf.to_mesh64()
    tagged = _build_runs_mesh64(np.asarray(m64.vert_properties)[:, :3], [(oid_fillet, np.asarray(m64.tri_verts))])
    return m3d.Manifold(tagged)


def _build_stator_manifolds(spec: Any, registry: SemanticIDRegistry, convention: str) -> List[m3d.Manifold]:
    """Build closed analytical 2-manifold stator vanes embedded into hub & duct when `spec.stator.enabled`."""
    if not spec.stator.enabled or not spec.duct.enabled:
        return []
    D = float(spec.D_m)
    R = float(spec.R_m)
    r_h = float(spec.r_hub_m)
    r_inner = 0.88 * r_h
    r_outer = R + float(spec.duct.tip_gap_over_D) * D + 0.35 * float(spec.duct.max_thickness_over_c) * float(spec.duct.length_over_D) * D
    n_vanes = int(spec.stator.n_vanes)
    sign_ax = 1.0 if spec.stator.position == "post_swirl" else -1.0
    x_stator = sign_ax * float(spec.stator.axial_offset_over_D) * D
    c_vane = float(spec.stator.chord_over_D) * D
    toc = float(spec.stator.thickness_over_c)
    foc = float(spec.stator.camber_over_c)
    dc = np.asarray(spec.disk_center_cfd_m, dtype=np.float64)

    nu, nv = 29, 13
    u_g = np.linspace(0.0, 1.0, nu, dtype=np.float64)
    v_g = np.linspace(0.0, 1.0, nv, dtype=np.float64)
    sigma = -np.cos(math.pi * u_g)[:, None]
    s = sigma * sigma
    yt = sigma * (c_vane * 1.9 * toc * (1.0 - s) * (0.55 + 0.45 * (1.0 - s)) + s * (0.008 * c_vane))
    yc = (foc * c_vane) * 4.0 * s * (1.0 - s)
    r_span = (r_inner + (r_outer - r_inner) * v_g)[None, :]
    swirl = np.deg2rad(
        float(spec.stator.swirl_angle_root_deg)
        + (float(spec.stator.swirl_angle_tip_deg) - float(spec.stator.swirl_angle_root_deg)) * v_g
    )[None, :]

    x_2d = (s - 0.5) * c_vane
    y_2d = yc + yt
    X_loc = x_stator + x_2d * np.cos(swirl) - y_2d * np.sin(swirl)
    arc_u = x_2d * np.sin(swirl) + y_2d * np.cos(swirl)

    th0 = (0.5 * math.pi if convention == "maritime_studio" else 0.0) + math.pi / float(n_vanes)
    th = th0 + arc_u / np.maximum(r_span, 1.0e-6)
    S = np.stack([X_loc, r_span * np.cos(th), r_span * np.sin(th)], axis=-1)  # (nu, nv, 3)

    ring_verts = S.transpose(1, 0, 2).reshape(-1, 3)
    c0 = np.mean(S[:, 0, :], axis=0, keepdims=True)
    c1 = np.mean(S[:, -1, :], axis=0, keepdims=True)
    i_c0 = len(ring_verts)
    i_c1 = i_c0 + 1
    verts = np.vstack([ring_verts, c0, c1])

    tris: List[Tuple[int, int, int]] = []
    for i in range(nu):
        inext = (i + 1) % nu
        tris.append((i_c0, inext, i))
    for j in range(nv - 1):
        r0, r1 = j * nu, (j + 1) * nu
        for i in range(nu):
            inext = (i + 1) % nu
            tris.append((r0 + i, r0 + inext, r1 + inext))
            tris.append((r0 + i, r1 + inext, r1 + i))
    rlast = (nv - 1) * nu
    for i in range(nu):
        inext = (i + 1) % nu
        tris.append((i_c1, rlast + i, rlast + inext))

    tri_arr = _orient_triangles_outward(verts, np.asarray(tris, dtype=np.uint64))
    oid_stator = registry.allocate("stator")
    mf0 = m3d.Manifold(_build_runs_mesh64(verts, [(oid_stator, tri_arr)]))

    vanes: List[m3d.Manifold] = []
    for k in range(n_vanes):
        deg_x = 360.0 * float(k) / float(n_vanes)
        vk = mf0.rotate([deg_x, 0.0, 0.0]).translate([float(dc[0]), float(dc[1]), float(dc[2])])
        vanes.append(vk)
    return vanes


def audit_manifold_watertightness(manifold: m3d.Manifold, vertices: np.ndarray, triangles: np.ndarray) -> Dict[str, Any]:
    """Perform exact kernel + combinatorial half-edge 2-manifold watertightness & volume verification."""
    status = manifold.status()
    status_ok = status == m3d.Error.NoError
    vol = float(manifold.volume())
    area = float(manifold.surface_area())
    genus = int(manifold.genus())
    n_components = len(manifold.decompose()) if status_ok and len(triangles) > 0 else 0

    n_verts = int(len(vertices))
    n_tris = int(len(triangles))
    if n_tris == 0:
        return {
            "status": str(status),
            "is_no_error": False,
            "is_watertight_2manifold": False,
            "open_boundary_edges": -1,
            "non_manifold_edges": -1,
            "degenerate_triangles": 0,
            "volume_m3": 0.0,
            "surface_area_m2": 0.0,
            "euler_characteristic": 0,
        }

    tris = np.asarray(triangles, dtype=np.int64)
    # Directed half-edges: (a -> b) encoded as a * V + b; undirected edges: min(a, b) * V + max(a, b)
    ea = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    eb = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    umin = np.minimum(ea, eb)
    umax = np.maximum(ea, eb)
    undir_keys = umin * max(n_verts, 1) + umax
    uniq_edges, counts = np.unique(undir_keys, return_counts=True)

    open_edges = int(np.sum(counts == 1))
    non_manifold_edges = int(np.sum(counts != 2))
    n_edges = int(len(uniq_edges))

    # Also verify opposite half-edge orientation consistency (sum of +1 for u<v and -1 for u>v == 0 on every edge)
    signs = np.where(ea < eb, 1, -1)
    orient_balance = np.bincount(np.searchsorted(uniq_edges, undir_keys), weights=signs, minlength=n_edges)
    misoriented_edges = int(np.sum(orient_balance != 0))

    v0 = vertices[tris[:, 0]]
    v1 = vertices[tris[:, 1]]
    v2 = vertices[tris[:, 2]]
    areas2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    e01_sq = np.sum((v1 - v0) ** 2, axis=-1)
    e12_sq = np.sum((v2 - v1) ** 2, axis=-1)
    e20_sq = np.sum((v0 - v2) ** 2, axis=-1)
    min_edge_sq = np.minimum(np.minimum(e01_sq, e12_sq), e20_sq)
    # Flag collapsed-edge / duplicate-vertex knife triangles (`min_edge <= 1e-11 m`).
    # Exact collinear CSG ear-bridge triangles (`min_edge > 1e-11 m`) emitted by `manifold3d` to eliminate
    # T-junctions across `OriginalID` patch seams preserve exact 2-manifold conformal topology (`open_edges == 0`).
    degen_tris = int(np.sum(min_edge_sq <= 1.0e-22))
    collinear_seam_tris = int(np.sum((min_edge_sq > 1.0e-22) & (areas2 <= 1.0e-17)))

    active_verts = int(len(np.unique(tris)))
    euler_chi = active_verts - n_edges + n_tris

    is_valid = bool(
        status_ok
        and open_edges == 0
        and non_manifold_edges == 0
        and misoriented_edges == 0
        and degen_tris == 0
        and vol > 0.0
    )
    return {
        "status": "NoError" if status_ok else str(status),
        "is_no_error": status_ok,
        "is_watertight_2manifold": is_valid,
        "n_vertices": active_verts,
        "n_edges": n_edges,
        "n_triangles": n_tris,
        "n_components": n_components,
        "genus": genus,
        "euler_characteristic": int(euler_chi),
        "open_boundary_edges": open_edges,
        "non_manifold_edges": non_manifold_edges,
        "misoriented_edges": misoriented_edges,
        "degenerate_triangles": degen_tris,
        "collinear_csg_seam_triangles": collinear_seam_tris,
        "volume_m3": vol,
        "surface_area_m2": area,
    }


def _interpolate_blade_vertex_scalars(
    spec: Any,
    vertices_m: np.ndarray,
    active_param_idx: int = 0,
    convention: str = "maritime_studio",
) -> Dict[str, np.ndarray]:
    """Project analytical JAX Mean/Gaussian curvature and normal design sensitivity `n . dS/dp_k` onto mesh vertices."""
    dc = np.asarray(spec.disk_center_cfd_m, dtype=np.float64)
    rel = vertices_m - dc[None, :]
    r_cyl = np.hypot(rel[:, 1], rel[:, 2])
    r_over_R = (r_cyl / max(float(spec.R_m), 1.0e-9)).astype(np.float32)

    # Evaluate analytical curvatures & Jacobian on Blade 0 reference grid and map radially/axially via KDTree
    diff_res = evaluate_surface_and_jacobian(spec, n_u=41, n_v=27, xi_min=-0.06, theta_clock=0.0, apply_disk_center=False)
    S0 = np.asarray(diff_res["S"], dtype=np.float64)             # (nu, nv, 3)
    H0 = np.asarray(diff_res["mean_H"], dtype=np.float64).ravel()
    K0 = np.asarray(diff_res["gaussian_K"], dtype=np.float64).ravel()
    nsens0 = np.asarray(diff_res["normal_sensitivities"], dtype=np.float64)  # (nu, nv, n_p)
    n_p = nsens0.shape[-1]

    # Fold every vertex into Blade 0's local angular sector for exact Z-periodic scalar lookup
    Z = int(spec.Z)
    th_b0 = float(blade_clocking_angles_math(Z, hand=spec.hand, convention=convention)[0])
    th_v = np.arctan2(rel[:, 2], rel[:, 1])
    sector = 2.0 * math.pi / float(Z)
    dth_folded = ((th_v - th_b0 + 0.5 * sector) % sector) - 0.5 * sector
    # Note: Blade 0 in evaluate_surface_and_jacobian had theta_clock=0.0, so dth_folded maps directly to theta_local!
    pts_folded = np.column_stack([rel[:, 0], r_cyl * np.cos(dth_folded), r_cyl * np.sin(dth_folded)])

    from scipy.spatial import cKDTree

    tree = cKDTree(S0.reshape(-1, 3))
    dists, nn_idx = tree.query(pts_folded, k=1)
    # Attenuate blade curvature/sensitivity smoothly to 0 on distant hub/duct/MRF surfaces (`dists > 1.5 * r_f_max`)
    blade_proximity = np.exp(-((dists / max(0.03 * float(spec.D_m), 1.0e-4)) ** 2))

    # Clamp extreme LE curvature outliers to 99th percentile for clean scientific visualization
    h_cap = max(float(np.percentile(np.abs(H0), 98)), 1.0)
    k_cap = max(float(np.percentile(np.abs(K0), 98)), 1.0)
    H_vert = (np.clip(H0[nn_idx], -h_cap, h_cap) * blade_proximity).astype(np.float32)
    K_vert = (np.clip(K0[nn_idx], -k_cap, k_cap) * blade_proximity).astype(np.float32)

    p_idx = int(np.clip(active_param_idx, 0, max(n_p - 1, 0)))
    sens_flat = nsens0.reshape(-1, n_p)[:, p_idx] if n_p > 0 else np.zeros(len(H0))
    sens_vert = (sens_flat[nn_idx] * blade_proximity).astype(np.float32)

    # Also pack all n_p parameter sensitivity channels `(N_v, n_p)` float32 for instant Studio CP switching!
    all_sens = (nsens0.reshape(-1, n_p)[nn_idx, :] * blade_proximity[:, None]).astype(np.float32) if n_p > 0 else np.zeros((len(vertices_m), 1), dtype=np.float32)

    return {
        "r_over_R": r_over_R,
        "mean_H": H_vert,
        "gaussian_K": K_vert,
        "sensitivity_active": sens_vert,
        "sensitivity_matrix": all_sens,
    }


def _eliminate_zero_area_seam_triangles(
    vertices: np.ndarray,
    triangles: np.ndarray,
    tri_codes: np.ndarray,
    *,
    area2_tol: float = 1.0e-18,
) -> Tuple[np.ndarray, np.ndarray]:
    """Eliminate exact collinear zero-area CSG T-junction ear triangles via conformal half-edge Steiner splitting.

    Preserves 100% 2-manifold edge pairing (`open_edges == 0`, `non_manifold_edges == 0`), exact enclosed volume,
    and per-triangle semantic patch IDs (`tri_codes`).
    """
    if len(triangles) == 0:
        return triangles, tri_codes
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    init_areas2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    n_degen_init = int(np.sum(init_areas2 <= area2_tol))
    if n_degen_init == 0:
        return triangles, tri_codes

    tris_list: List[Tuple[int, int, int]] = [
        (int(row[0]), int(row[1]), int(row[2])) for row in triangles
    ]
    codes_list: List[int] = [int(c) for c in tri_codes]
    alive: List[bool] = [True] * len(tris_list)

    he_to_tri: Dict[Tuple[int, int], int] = {}
    undir_edges: set[Tuple[int, int]] = set()
    for tid, (a, b, c) in enumerate(tris_list):
        he_to_tri[(a, b)] = tid
        he_to_tri[(b, c)] = tid
        he_to_tri[(c, a)] = tid
        undir_edges.add((a, b) if a < b else (b, a))
        undir_edges.add((b, c) if b < c else (c, b))
        undir_edges.add((c, a) if c < a else (a, c))

    def _tri_area2(a: int, b: int, c: int) -> float:
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        cx_v = (pb[1] - pa[1]) * (pc[2] - pa[2]) - (pb[2] - pa[2]) * (pc[1] - pa[1])
        cy_v = (pb[2] - pa[2]) * (pc[0] - pa[0]) - (pb[0] - pa[0]) * (pc[2] - pa[2])
        cz_v = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        return math.sqrt(cx_v * cx_v + cy_v * cy_v + cz_v * cz_v)

    max_passes = max(4 * n_degen_init, 8)
    for _ in range(max_passes):
        progressed = False
        n_cur = len(tris_list)
        for tid in range(n_cur):
            if not alive[tid]:
                continue
            a, b, c = tris_list[tid]
            if _tri_area2(a, b, c) > area2_tol:
                continue

            pa, pb, pc = vertices[a], vertices[b], vertices[c]
            dab = float(np.sum((pb - pa) ** 2))
            dbc = float(np.sum((pc - pb) ** 2))
            dca = float(np.sum((pa - pc) ** 2))
            if dab >= dbc and dab >= dca:
                u_long, w_long, b_mid = a, b, c
            elif dbc >= dab and dbc >= dca:
                u_long, w_long, b_mid = b, c, a
            else:
                u_long, w_long, b_mid = c, a, b

            t_adj = he_to_tri.get((w_long, u_long))
            if t_adj is None or t_adj == tid or not alive[t_adj]:
                continue

            ta0, ta1, ta2 = tris_list[t_adj]
            if ta0 == w_long and ta1 == u_long:
                d_opp = ta2
            elif ta1 == w_long and ta2 == u_long:
                d_opp = ta0
            elif ta2 == w_long and ta0 == u_long:
                d_opp = ta1
            else:
                continue

            if d_opp == b_mid:
                # Paired opposite-winding 2-triangle degenerate flap sharing all 3 half-edges
                if (
                    he_to_tri.get((b_mid, w_long)) == t_adj
                    and he_to_tri.get((u_long, b_mid)) == t_adj
                ):
                    alive[tid] = False
                    alive[t_adj] = False
                    for x_e, y_e in ((u_long, w_long), (w_long, b_mid), (b_mid, u_long)):
                        he_to_tri.pop((x_e, y_e), None)
                        he_to_tri.pop((y_e, x_e), None)
                        undir_edges.discard((x_e, y_e) if x_e < y_e else (y_e, x_e))
                    progressed = True
                continue

            new_key = (b_mid, d_opp) if b_mid < d_opp else (d_opp, b_mid)
            if new_key in undir_edges:
                continue

            # Split t_adj = (w_long, u_long, d_opp) across b_mid into T1=(w_long, b_mid, d_opp) and T2=(b_mid, u_long, d_opp)
            if _tri_area2(w_long, b_mid, d_opp) <= area2_tol or _tri_area2(b_mid, u_long, d_opp) <= area2_tol:
                continue

            alive[tid] = False
            alive[t_adj] = False
            for x_e, y_e in ((u_long, w_long), (w_long, b_mid), (b_mid, u_long)):
                he_to_tri.pop((x_e, y_e), None)
            for x_e, y_e in ((w_long, u_long), (u_long, d_opp), (d_opp, w_long)):
                he_to_tri.pop((x_e, y_e), None)
            undir_edges.discard((u_long, w_long) if u_long < w_long else (w_long, u_long))
            undir_edges.add(new_key)

            adj_code = codes_list[t_adj]
            id1 = len(tris_list)
            t1 = (w_long, b_mid, d_opp)
            tris_list.append(t1)
            codes_list.append(adj_code)
            alive.append(True)
            he_to_tri[(w_long, b_mid)] = id1
            he_to_tri[(b_mid, d_opp)] = id1
            he_to_tri[(d_opp, w_long)] = id1

            id2 = len(tris_list)
            t2 = (b_mid, u_long, d_opp)
            tris_list.append(t2)
            codes_list.append(adj_code)
            alive.append(True)
            he_to_tri[(b_mid, u_long)] = id2
            he_to_tri[(u_long, d_opp)] = id2
            he_to_tri[(d_opp, b_mid)] = id2
            progressed = True

        if not progressed:
            break

    clean_tris = np.array([t for t, ok in zip(tris_list, alive) if ok], dtype=np.uint32)
    clean_codes = np.array([c for c, ok in zip(codes_list, alive) if ok], dtype=np.int32)

    # Pass 2: Link-Condition 2-manifold shortest-edge collapse for any remaining thin needle slivers (area2 <= area2_tol)
    if len(clean_tris) > 0:
        v0c, v1c, v2c = vertices[clean_tris[:, 0]], vertices[clean_tris[:, 1]], vertices[clean_tris[:, 2]]
        rem_degen = int(np.sum(np.linalg.norm(np.cross(v1c - v0c, v2c - v0c), axis=-1) <= area2_tol))
    else:
        rem_degen = 0

    if rem_degen > 0:
        t_arr = clean_tris.astype(np.int64).copy()
        c_arr = clean_codes.copy()
        t_alive = np.ones(len(t_arr), dtype=bool)
        v_to_tris: Dict[int, set[int]] = {}
        for idx_t, (va, vb, vc) in enumerate(t_arr):
            v_to_tris.setdefault(int(va), set()).add(idx_t)
            v_to_tris.setdefault(int(vb), set()).add(idx_t)
            v_to_tris.setdefault(int(vc), set()).add(idx_t)

        def _v_neighbors(vid: int) -> set[int]:
            nbrs: set[int] = set()
            for ti in v_to_tris.get(vid, ()):
                if not t_alive[ti]:
                    continue
                ra, rb, rc = int(t_arr[ti, 0]), int(t_arr[ti, 1]), int(t_arr[ti, 2])
                if ra != vid:
                    nbrs.add(ra)
                if rb != vid:
                    nbrs.add(rb)
                if rc != vid:
                    nbrs.add(rc)
            return nbrs

        for _ in range(max(4 * rem_degen, 8)):
            collapsed_any = False
            for ti in range(len(t_arr)):
                if not t_alive[ti]:
                    continue
                va, vb, vc = int(t_arr[ti, 0]), int(t_arr[ti, 1]), int(t_arr[ti, 2])
                if _tri_area2(va, vb, vc) > area2_tol:
                    continue
                # Order candidate directed collapses (u_keep, b_drop) from shortest edge to longest edge
                cand_edges = sorted(
                    [(va, vb), (vb, vc), (vc, va), (vb, va), (vc, vb), (va, vc)],
                    key=lambda e: float(np.sum((vertices[e[1]] - vertices[e[0]]) ** 2)),
                )
                for u_keep, b_drop in cand_edges:
                    if u_keep == b_drop:
                        continue
                    shared_tris = [
                        tk for tk in (v_to_tris.get(u_keep, set()) & v_to_tris.get(b_drop, set())) if t_alive[tk]
                    ]
                    if len(shared_tris) != 2:
                        continue
                    opp_verts: set[int] = set()
                    for tk in shared_tris:
                        for vx in (int(t_arr[tk, 0]), int(t_arr[tk, 1]), int(t_arr[tk, 2])):
                            if vx != u_keep and vx != b_drop:
                                opp_verts.add(vx)
                    if len(opp_verts) != 2:
                        continue
                    # Exact Dey-Edelsbrunner-Guha Link Condition guaranteeing 2-manifold preservation:
                    if (_v_neighbors(u_keep) & _v_neighbors(b_drop)) != opp_verts:
                        continue
                    moved_tris = [tk for tk in v_to_tris.get(b_drop, set()) if t_alive[tk] and tk not in shared_tris]
                    valid_move = True
                    for tk in moved_tris:
                        old_v = [int(t_arr[tk, 0]), int(t_arr[tk, 1]), int(t_arr[tk, 2])]
                        new_v = [u_keep if vx == b_drop else vx for vx in old_v]
                        if len(set(new_v)) < 3 or _tri_area2(new_v[0], new_v[1], new_v[2]) <= area2_tol:
                            valid_move = False
                            break
                        n_old = np.cross(vertices[old_v[1]] - vertices[old_v[0]], vertices[old_v[2]] - vertices[old_v[0]])
                        n_new = np.cross(vertices[new_v[1]] - vertices[new_v[0]], vertices[new_v[2]] - vertices[new_v[0]])
                        if float(np.linalg.norm(n_old)) > area2_tol and float(np.dot(n_old, n_new)) <= 0.0:
                            valid_move = False
                            break
                    if not valid_move:
                        continue
                    for tk in shared_tris:
                        t_alive[tk] = False
                    for tk in moved_tris:
                        for col_k in range(3):
                            if int(t_arr[tk, col_k]) == b_drop:
                                t_arr[tk, col_k] = u_keep
                        v_to_tris.setdefault(u_keep, set()).add(tk)
                    v_to_tris[b_drop] = set()
                    collapsed_any = True
                    break
            if not collapsed_any:
                break

        clean_tris = t_arr[t_alive].astype(np.uint32)
        clean_codes = c_arr[t_alive]

    return clean_tris, clean_codes


def build_fast_cfd_TrackA_assembly(
    spec: Any,
    *,
    include_mrf_fluid: Optional[bool] = None,
    active_param_idx: int = 0,
    prefer_fidget: bool = True,
    convention: str = "maritime_studio",
    compute_scalars: bool = True,
) -> FastCFDAssemblyResult:
    """Execute Track A: Analytical Wet Blades + Implicit F-Rep Variable Root Fillet + Manifold3D Named-Zone CSG."""
    registry = SemanticIDRegistry()
    Z = int(spec.Z)
    D = float(spec.D_m)
    dc = tuple(float(v) for v in spec.disk_center_cfd_m)
    th_blades = blade_clocking_angles_math(Z, hand=spec.hand, convention=convention)
    th0 = float(th_blades[0])

    hub_shape = str(getattr(spec.hub, "hub_shape", "conical_tapered") or "conical_tapered").strip().lower()
    boss_cap_shape = str(getattr(spec.hub, "boss_cap_shape", "ogive_dome") or "ogive_dome").strip().lower()
    is_cpp = str(getattr(spec, "kind", "fpp")).strip().lower() == "cpp" or hub_shape == "spherical_barrel_cpp"

    # 1. Clocked-angle axisymmetric Hub (`"hub"`) + Aft Boss/Fairwater Cap (`"boss_cap"`)
    if is_cpp and hub_shape in ("conical_tapered", "spherical_barrel_cpp"):
        from propforge.cpp.kinematics import compute_spherical_cpp_hub_meridian

        xh, rh, r_sphere_cpp = compute_spherical_cpp_hub_meridian(
            D, float(spec.hub.hub_ratio), x_spindle_m=0.0, n_pts=65
        )
        x_cap_raw = 0.60 * r_sphere_cpp
    else:
        xh, rh = hub_meridian_profile(spec, n_axial=45)
        r_sphere_cpp = float(spec.r_hub_m)
        x_cap_raw = float(spec.hub.axial_aft_over_D) * D

    x_span_hub = max(float(xh[-1] - xh[0]), 1.0e-6)
    x_cap_split = float(
        np.clip(x_cap_raw, float(xh[0]) + 0.52 * x_span_hub, float(xh[0]) + 0.88 * x_span_hub)
    )

    # Clock hub longitudinal mesh vertices at `th0 + pi/Z` so hub edges align with clocked NURBS seams
    mf_hub = build_revolved_profile_manifold(
        xh,
        rh,
        registry,
        "hub",
        closed_loop=False,
        n_theta=max(16 * Z, 72),
        theta_offset=th0 + math.pi / float(Z),
        disk_center=dc,
        boss_cap_x_start=x_cap_split,
    )

    # 2. Analytical `(u, v)` Cosine-Clustered Blade 0 Solid + Exact Rotational Copies `k = 0 .. Z-1`
    mf_blade0_local, _ = build_analytical_blade_manifold(
        spec,
        registry,
        theta_clock=th0,
        xi_min=-0.16 if is_cpp else -0.12,
        apply_disk_center=False,
    )

    # 3. Narrow-Band Toroidal Implicit F-Rep Root-Fillet Collar (`"root_fillet"`) or CPP Circular Palm (`"palm_flange"`)
    fparams = _compute_safe_fillet_params(spec)
    r_f_max = float(fparams["r_f_mid_m"])
    r_wet_floor = float(spec.r_hub_m) + 1.5 * r_f_max
    backend_used = "unfilleted"
    mf_collar0_local: Optional[m3d.Manifold] = None

    parts_to_union: List[m3d.Manifold] = []
    eps = hand_sign(spec.hand)

    if is_cpp:
        from propforge.cpp.kinematics import (
            _build_circular_palm_and_collar_manifold,
            evaluate_cpp_palm_and_bolt_envelope,
            spindle_origin_and_axis_jax,
        )
        from propforge.math_kernel.metasurface import blade_angles_ittc

        laws0 = evaluate_radial_laws_bundle(spec, np.array([0.0], dtype=np.float64))
        c_root = float(laws0["chord_over_D"][0]) * D
        t_root = float(laws0["thickness_over_c"][0]) * c_root
        palm_env = evaluate_cpp_palm_and_bolt_envelope(
            Z=Z,
            D_m=D,
            hub_ratio=float(spec.hub.hub_ratio),
            root_chord_m=c_root,
            root_thickness_m=t_root,
        )
        r_palm = float(palm_env["palm_radius_m"])
        r_fillet_col = max(0.32 * t_root, 0.004 * D)
        th_ittc_all = blade_angles_ittc(Z, hand=spec.hand, theta0=0.0)

        # Carve recessed barrel-cheeked palm islands into spherical CPP hub barrel so circular palms seat flush
        s_seat = math.sqrt(max(r_sphere_cpp * r_sphere_cpp - r_palm * r_palm, (0.35 * r_sphere_cpp) ** 2))
        recess_cutters: List[m3d.Manifold] = []
        oid_hub_recess = registry.allocate("hub")
        nt_rec = 36
        az_rec = np.linspace(0.0, 2.0 * math.pi, nt_rec, endpoint=False)
        rho_rec = 1.035 * r_palm
        s_rec_lo = s_seat + 0.008 * r_palm
        s_rec_hi = r_sphere_cpp + 0.12 * r_sphere_cpp
        for b in range(Z):
            orig_j, ax_j = spindle_origin_and_axis_jax(
                x_spindle_m=0.0, tilt_deg=0.0, blade_theta_ittc_rad=float(th_ittc_all[b]), disk_center=dc
            )
            orig_np = np.asarray(orig_j, dtype=np.float64)
            k_np = np.asarray(ax_j, dtype=np.float64)
            ref_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            e1 = np.cross(k_np, ref_v)
            e1 /= max(float(np.linalg.norm(e1)), 1.0e-15)
            e2 = np.cross(k_np, e1)
            ring_lo = np.array(
                [orig_np + s_rec_lo * k_np + rho_rec * (math.cos(a) * e1 + math.sin(a) * e2) for a in az_rec],
                dtype=np.float64,
            )
            ring_hi = np.array(
                [orig_np + s_rec_hi * k_np + rho_rec * (math.cos(a) * e1 + math.sin(a) * e2) for a in az_rec],
                dtype=np.float64,
            )
            v_rec = np.vstack([ring_lo, ring_hi, (orig_np + s_rec_lo * k_np)[None, :], (orig_np + s_rec_hi * k_np)[None, :]])
            i_blo = 2 * nt_rec
            i_bhi = i_blo + 1
            t_rec: List[Tuple[int, int, int]] = []
            for j in range(nt_rec):
                jn = (j + 1) % nt_rec
                t_rec.append((i_blo, jn, j))
                t_rec.append((i_bhi, nt_rec + j, nt_rec + jn))
                t_rec.append((j, jn, nt_rec + jn))
                t_rec.append((j, nt_rec + jn, nt_rec + j))
            t_rec_arr = _orient_triangles_outward(v_rec, np.asarray(t_rec, dtype=np.uint64))
            recess_cutters.append(m3d.Manifold(_build_runs_mesh64(v_rec, [(oid_hub_recess, t_rec_arr)])))

        mf_hub = mf_hub - m3d.Manifold.batch_boolean(recess_cutters, m3d.OpType.Add)
        parts_to_union.append(mf_hub)
        backend_used = "cpp_palm_collar"

        for k in range(Z):
            deg_x = -eps * (360.0 * float(k) / float(Z))
            bk = mf_blade0_local.rotate([deg_x, 0.0, 0.0]).translate([dc[0], dc[1], dc[2]])
            parts_to_union.append(bk)
            palm_k = _build_circular_palm_and_collar_manifold(
                r_sphere=r_sphere_cpp,
                r_palm=r_palm,
                r_fillet_collar=r_fillet_col,
                x_spindle_m=0.0,
                tilt_deg=0.0,
                delta_phi_deg=0.0,
                eps_hand=eps,
                blade_theta_ittc_rad=float(th_ittc_all[k]),
                disk_center=dc,
                registry=registry,
            )
            parts_to_union.append(palm_k)
    else:
        if spec.fillet.enabled:
            oid_fillet = registry.allocate("root_fillet")
            if prefer_fidget:
                try:
                    mf_collar0_local = _build_fidget_collar_manifold(fparams, theta_clock=th0, oid_fillet=oid_fillet)
                    backend_used = "fidgetpy"
                except Exception:
                    mf_collar0_local = None
            if mf_collar0_local is None:
                mf_collar0_local = _build_jax_fallback_collar_manifold(fparams, theta_clock=th0, oid_fillet=oid_fillet)
                backend_used = "jax_level_set"

        parts_to_union.append(mf_hub)
        for k in range(Z):
            # Blade clocking angle `th_blades[k] = th0 - eps * 2*pi*k / Z` -> right-hand rotation around +X by `-eps * 360*k/Z`
            deg_x = -eps * (360.0 * float(k) / float(Z))
            bk = mf_blade0_local.rotate([deg_x, 0.0, 0.0]).translate([dc[0], dc[1], dc[2]])
            parts_to_union.append(bk)
            if mf_collar0_local is not None:
                ck = mf_collar0_local.rotate([deg_x, 0.0, 0.0]).translate([dc[0], dc[1], dc[2]])
                parts_to_union.append(ck)

    # 3b. Finned Boss Cap (`boss_cap_shape == "pbcf_finned"`): union Z mid-passage PBCF vortex-cancelling fins (`"pbcf"`)
    if boss_cap_shape == "pbcf_finned":
        from hullres.blade.spec import ESDSpec
        from propforge.topology.esd_pbcf import _wrap_grid_to_manifold, synthesize_pbcf_fin_grids

        for g_fin in synthesize_pbcf_fin_grids(spec, ESDSpec(pbcf_enabled=True, pbcf_fin_radius_over_R=0.31)):
            parts_to_union.append(_wrap_grid_to_manifold(g_fin, registry, "pbcf"))

    # 4. Optional Accelerating Kort Nozzle / Decelerating Pump-Jet Shroud + Optional Stator Row
    r_duct_outer_max = float(spec.R_m)
    if spec.duct.enabled:
        xd, rd = duct_meridian_profile(spec, n_loop=57)
        r_duct_outer_max = float(np.max(rd))
        mf_duct = build_revolved_profile_manifold(
            xd,
            rd,
            registry,
            "duct",
            closed_loop=True,
            n_theta=max(16 * Z, 72),
            theta_offset=th0 + math.pi / float(Z),
            disk_center=dc,
        )
        parts_to_union.append(mf_duct)
        parts_to_union.extend(_build_stator_manifolds(spec, registry, convention=convention))

    mf_solid = m3d.Manifold.batch_boolean(parts_to_union, m3d.OpType.Add)
    if mf_solid.status() != m3d.Error.NoError:
        raise RuntimeError(f"Manifold3D solid union failed with status: {mf_solid.status()}")

    # 5. Optional Cylindrical MRF Fluid Domain (`M_mrf = M_mrf_cyl - M_solid`)
    use_mrf = bool(spec.include_mrf_domain if include_mrf_fluid is None else include_mrf_fluid)
    if use_mrf:
        r_mrf = max(float(spec.mrf_radius_over_D) * D, 1.16 * r_duct_outer_max)
        half_L_mrf = max(0.5 * float(spec.mrf_length_over_D) * D, float(np.max(np.abs(xh))) + 0.08 * D)
        x_mrf = np.array([-half_L_mrf, half_L_mrf], dtype=np.float64)
        r_mrf_arr = np.array([r_mrf, r_mrf], dtype=np.float64)
        mf_mrf_cyl = build_revolved_profile_manifold(
            x_mrf,
            r_mrf_arr,
            registry,
            "mrf_fluid",
            closed_loop=False,
            n_theta=max(16 * Z, 72),
            theta_offset=th0 + math.pi / float(Z),
            disk_center=dc,
        )
        mf_final = mf_mrf_cyl - mf_solid
    else:
        mf_final = mf_solid

    mesh_out = mf_final.to_mesh64()
    verts_out = np.asarray(mesh_out.vert_properties, dtype=np.float64)[:, :3].copy()
    tris_out = np.asarray(mesh_out.tri_verts, dtype=np.uint32).copy()
    tri_codes, patch_counts = registry.decode_mesh64_patches(mesh_out, fallback_patch="hub")

    wt_report = audit_manifold_watertightness(mf_final, verts_out, tris_out)
    if wt_report["degenerate_triangles"] > 0:
        mf_simpl = mf_final.simplify(1.0e-8 * D)
        if mf_simpl.status() == m3d.Error.NoError:
            mesh_s = mf_simpl.to_mesh64()
            verts_s = np.asarray(mesh_s.vert_properties, dtype=np.float64)[:, :3].copy()
            tris_s = np.asarray(mesh_s.tri_verts, dtype=np.uint32).copy()
            wt_s = audit_manifold_watertightness(mf_simpl, verts_s, tris_s)
            if wt_s["open_boundary_edges"] == 0 and wt_s["non_manifold_edges"] == 0:
                mf_final = mf_simpl
                mesh_out = mesh_s
                verts_out = verts_s
                tris_out = tris_s
                tri_codes, patch_counts = registry.decode_mesh64_patches(mesh_out, fallback_patch="hub")
                wt_report = wt_s

    if wt_report["collinear_csg_seam_triangles"] > 0:
        tris_clean, codes_clean = _eliminate_zero_area_seam_triangles(
            verts_out, tris_out, tri_codes, area2_tol=1.0e-17
        )
        wt_clean = audit_manifold_watertightness(mf_final, verts_out, tris_clean)
        if (
            wt_clean["open_boundary_edges"] == 0
            and wt_clean["non_manifold_edges"] == 0
            and wt_clean["misoriented_edges"] == 0
            and wt_clean["collinear_csg_seam_triangles"] < wt_report["collinear_csg_seam_triangles"]
        ):
            tris_out = tris_clean
            tri_codes = codes_clean
            patch_counts = {
                name: int(np.sum(tri_codes == PATCH_INDEX_MAP[name]))
                for name in SEMANTIC_PATCH_NAMES
                if np.any(tri_codes == PATCH_INDEX_MAP[name])
            }
            if "palm_flange" in patch_counts:
                patch_counts["cpp_palm"] = patch_counts["palm_flange"]
            wt_report = wt_clean

    wt_report["fillet_backend"] = backend_used
    wt_report["patch_triangle_counts"] = patch_counts

    scalars = (
        _interpolate_blade_vertex_scalars(spec, verts_out, active_param_idx=active_param_idx, convention=convention)
        if compute_scalars and len(verts_out) > 0
        else {}
    )

    return FastCFDAssemblyResult(
        manifold=mf_final,
        vertices_m=verts_out,
        triangles=tris_out,
        triangle_patch_codes=tri_codes,
        patch_triangle_counts=patch_counts,
        vertex_scalars=scalars,
        watertight_report=wt_report,
        r_fillet_max_m=r_f_max,
        r_wet_analytical_floor_m=r_wet_floor,
        backend_used=backend_used,
    )
