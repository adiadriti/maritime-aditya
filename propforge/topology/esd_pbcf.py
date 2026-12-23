"""Zero-OpenCASCADE Watertight `manifold3d` & Analytical STEP AP242 Solids for PBCF, Pre-Swirl Stator (PSS) & Kort Nozzles.

Implements Milestone P2-3 ESD & Ducted Propulsor Topology:
- Propeller Boss Cap Fins (`PBCF`): `Z` mid-passage boss-cap vortex-cancelling hydrofoil fins (`theta_0 = pi / Z`)
  tagged with persistent `OriginalID` -> `"pbcf"`.
- Upstream Pre-Swirl Stator (`PSS`): `Z_s in [3..6]` counter-swirl upstream stator blades + coaxial stern-tube
  bossing tagged with persistent `OriginalID` -> `"stator"` / `"hub"`.
- MARIN Wageningen Kort Nozzles (`19A`, `37`, and decelerating `33_decel` pump-jet shroud + coprime radial stator
  guide vanes) tagged with persistent `OriginalID` -> `"duct"` / `"stator"`.
- 100% pure-Python untessellated ISO 10303-242 (`AP242`) STEP NURBS B-Rep export (`0` OpenCASCADE dependencies,
  `0` faceted entities, strict SI metres, closed Euler-Poincare `CLOSED_SHELL` verification).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import manifold3d as m3d
import numpy as np

from propforge.cad_exchange.step_ap242 import (
    STEPAP242Builder,
    add_clocked_duct_brep_solid,
    add_clocked_hub_brep_solid,
    add_closed_blade_brep_solid,
    audit_step_ap242_topology,
)
from propforge.cpp.kinematics import _build_revolved_hub_manifold
from propforge.math_kernel.metasurface import hand_sign
from propforge.topology.semantic_ids import SemanticIDRegistry
from propforge.topology.track_fast_cfd import (
    _build_runs_mesh64,
    _orient_triangles_outward,
    build_fast_cfd_TrackA_assembly,
)


@dataclass
class ESDManifoldAssemblyResult:
    """Watertight 2-manifold assembly of main rotor + optional PBCF, PSS, and Kort nozzle/pump-jet stator."""

    manifold: m3d.Manifold
    vertices_m: np.ndarray
    triangles: np.ndarray
    triangle_patch_codes: np.ndarray
    patch_triangle_counts: Dict[str, int]
    components_present: List[str]
    watertight_report: Dict[str, Any]


def _ensure_hullres_geom(geom_or_spec: Any) -> Any:
    """Accept either a `hullres.blade.spec.BladeGeometry` or a `propforge.schema.PropellerSpec`."""
    if hasattr(geom_or_spec, "stations") and hasattr(geom_or_spec, "hub_ratio"):
        return geom_or_spec
    from hullres.blade.spec import BladeGeometry
    from propforge.schema.maritime_studio import to_hullres_dict

    return BladeGeometry.from_dict(to_hullres_dict(geom_or_spec))


def _rings_ul_to_wrap_grid(sections_ul: Sequence[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Convert `[(pu, pl), ...]` foil rings into a `(2 * n_xi - 1, n_radial, 3)` wrap-around surface grid."""
    rings: List[np.ndarray] = []
    for pu_raw, pl_raw in sections_ul:
        pu = np.asarray(pu_raw, dtype=np.float64).copy()
        pl = np.asarray(pl_raw, dtype=np.float64).copy()
        le_mid = 0.5 * (pu[0] + pl[0])
        pu[0] = le_mid
        pl[0] = le_mid
        # Wrap order: Pressure TE (pl[-1]) -> LE (pl[0]==pu[0]) -> Suction TE (pu[-1])
        rings.append(np.vstack([pl[::-1], pu[1:]]))
    return np.stack(rings, axis=1)


def _wrap_grid_to_manifold(
    S_wrap: np.ndarray,
    registry: SemanticIDRegistry,
    patch_name: str,
) -> m3d.Manifold:
    """Triangulate a closed `(nu, nv, 3)` hydrofoil fin/vane wrap grid into a genus-0 `manifold3d.Manifold`."""
    nu, nv, _ = S_wrap.shape
    ring_verts = S_wrap.transpose(1, 0, 2).reshape(-1, 3)
    root_c = np.mean(S_wrap[:, 0, :], axis=0, keepdims=True)
    tip_c = np.mean(S_wrap[:, -1, :], axis=0, keepdims=True)
    idx_rc = len(ring_verts)
    idx_tc = idx_rc + 1
    verts = np.vstack([ring_verts, root_c, tip_c])

    tris: List[Tuple[int, int, int]] = []
    for i in range(nu):
        inext = (i + 1) % nu
        tris.append((idx_rc, inext, i))
        base_t = (nv - 1) * nu
        tris.append((idx_tc, base_t + i, base_t + inext))

    for j in range(nv - 1):
        for i in range(nu):
            inext = (i + 1) % nu
            a = j * nu + i
            b = j * nu + inext
            c = (j + 1) * nu + inext
            d = (j + 1) * nu + i
            tris.append((a, b, c))
            tris.append((a, c, d))

    tri_arr = _orient_triangles_outward(verts, np.asarray(tris, dtype=np.uint64))
    oid = registry.allocate(patch_name)
    mf = m3d.Manifold(_build_runs_mesh64(verts, [(oid, tri_arr)]))
    if mf.status() != m3d.Error.NoError:
        raise RuntimeError(f"Hydrofoil vane Manifold ({patch_name}) failed: {mf.status()}")
    return mf


def _closed_torus_loop_to_manifold(
    x_loop: np.ndarray,
    r_loop: np.ndarray,
    registry: SemanticIDRegistry,
    *,
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
    n_theta: int = 84,
    patch_name: str = "duct",
) -> m3d.Manifold:
    """Revolve a non-intersecting closed meridian loop `(x_loop, r_loop)` without duplicate endpoints into a genus-1 Manifold."""
    xp, yp, zp = float(disk_center[0]), float(disk_center[1]), float(disk_center[2])
    xl = np.asarray(x_loop, dtype=np.float64)
    rl = np.asarray(r_loop, dtype=np.float64)
    nl = len(xl)
    nt = int(n_theta)
    th = np.linspace(0.0, 2.0 * math.pi, nt, endpoint=False)

    verts_grid = np.zeros((nl, nt, 3), dtype=np.float64)
    for i in range(nl):
        verts_grid[i, :, 0] = xp + xl[i]
        verts_grid[i, :, 1] = yp + rl[i] * np.sin(th)
        verts_grid[i, :, 2] = zp + rl[i] * np.cos(th)
    verts = verts_grid.reshape(-1, 3)

    tris: List[Tuple[int, int, int]] = []
    for i in range(nl):
        i2 = (i + 1) % nl
        for j in range(nt):
            j2 = (j + 1) % nt
            a = i * nt + j
            b = i * nt + j2
            c = i2 * nt + j2
            d = i2 * nt + j
            tris.append((a, b, c))
            tris.append((a, c, d))

    tri_arr = _orient_triangles_outward(verts, np.asarray(tris, dtype=np.uint64))
    oid = registry.allocate(patch_name)
    mf = m3d.Manifold(_build_runs_mesh64(verts, [(oid, tri_arr)]))
    if mf.status() != m3d.Error.NoError:
        raise RuntimeError(f"Torus Kort shroud Manifold ({patch_name}) failed: {mf.status()}")
    return mf


def synthesize_pbcf_fin_grids(geom_or_spec: Any, esd_spec: Any, *, n_radial: int = 9, n_xi: int = 21) -> List[np.ndarray]:
    """Synthesize `Z` mid-passage PBCF boss-cap fin wrap grids `(2*n_xi - 1, n_radial, 3)` in SI metres."""
    from hullres.blade.frames import blade_angles
    from hullres.blade.nozzle_esd import _build_foil_blade_rings_cfd

    geom = _ensure_hullres_geom(geom_or_spec)
    D = float(geom.D_m)
    R = 0.5 * D
    dc = tuple(float(x) for x in geom.disk_center_cfd_m)
    st0 = sorted(geom.stations, key=lambda s: float(s.r_m))[0]

    if hasattr(geom_or_spec, "radial_laws") and hasattr(geom_or_spec, "hub"):
        from propforge.topology.track_cam_brep import hub_meridian_profile

        hx_arr, hr_arr = hub_meridian_profile(geom_or_spec, n_axial=49)
    else:
        hx_arr = np.asarray(geom.hub_x_m, dtype=float)
        hr_arr = np.asarray(geom.hub_r_m, dtype=float)
    x_hub_aft = float(hx_arr[-1]) if len(hx_arr) >= 2 else 0.18 * D
    x_fin_raw = float(st0.rake_gen_m) + 0.52 * abs(float(st0.chord_m) * math.sin(float(st0.phi_rad))) + 0.032 * D
    x_fin_mid = min(x_fin_raw, x_hub_aft - 0.28 * float(geom.r_hub_m))
    r_cap = max(
        float(np.interp(x_fin_mid, hx_arr, hr_arr)) if len(hx_arr) >= 2 else (0.78 * float(geom.r_hub_m)),
        0.42 * float(geom.r_hub_m),
    )
    fin_rad_ratio = float(getattr(esd_spec, "pbcf_fin_radius_over_R", 0.31) or 0.31)
    r_fin = min(max(fin_rad_ratio * R, 1.18 * float(geom.r_hub_m)), 1.36 * float(geom.r_hub_m))

    u_f = np.linspace(0.0, 1.0, int(n_radial))
    rs_f = np.linspace(0.64 * r_cap, r_fin, int(n_radial))
    cs_f = (0.048 * D) * (1.0 - 0.32 * (u_f ** 1.6))
    phis_f = np.full(int(n_radial), math.radians(56.0))
    xs_f = np.full(int(n_radial), x_fin_mid)

    phase_pbcf = math.pi / float(geom.Z)
    grids: List[np.ndarray] = []
    for th_f in blade_angles(int(geom.Z), hand=geom.hand, theta0=phase_pbcf):
        ul_f = _build_foil_blade_rings_cfd(
            rs_f,
            cs_f,
            phis_f,
            xs_f,
            t_over_c=0.10,
            camber_cl=0.32,
            theta_blade_rad=float(th_f),
            hand=geom.hand,
            disk_center=dc,
            n_xi=int(n_xi),
        )
        grids.append(_rings_ul_to_wrap_grid(ul_f))
    return grids


def synthesize_pss_stator_grids(
    geom_or_spec: Any,
    esd_spec: Any,
    *,
    n_radial: int = 10,
    n_xi: int = 21,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Synthesize `Z_s` upstream Pre-Swirl Stator (`PSS`) wrap grids + coaxial stern-tube bossing meridian."""
    from hullres.blade.nozzle_esd import _build_foil_blade_rings_cfd, _pss_stator_angles_rad

    geom = _ensure_hullres_geom(geom_or_spec)
    D = float(geom.D_m)
    R = 0.5 * D
    dc = tuple(float(x) for x in geom.disk_center_cfd_m)

    nb_pss = int(np.clip(int(getattr(esd_spec, "pss_n_blades", 4) or 4), 3, 6))
    ax_off = max(float(getattr(esd_spec, "pss_axial_offset_over_D", 0.32) or 0.32), 0.18)
    x_pss = -ax_off * D

    u_s = np.linspace(0.0, 1.0, int(n_radial))
    rs_s = np.linspace(0.76 * float(geom.r_hub_m), 0.90 * R, int(n_radial))
    cs_s = (0.115 * D) * (1.0 - 0.30 * (u_s ** 1.8))
    phis_s = np.radians(76.0 - 6.0 * u_s)
    xs_s = np.full(int(n_radial), x_pss)

    grids: List[np.ndarray] = []
    for th_s in _pss_stator_angles_rad(nb_pss, geom.hand):
        ul_s = _build_foil_blade_rings_cfd(
            rs_s,
            cs_s,
            phis_s,
            xs_s,
            t_over_c=0.12,
            camber_cl=-0.40 * float(getattr(esd_spec, "pss_swirl_gain", 1.0) or 1.0),
            theta_blade_rad=float(th_s),
            hand=geom.hand,
            disk_center=dc,
            n_xi=int(n_xi),
        )
        grids.append(_rings_ul_to_wrap_grid(ul_s))

    hx_arr = np.asarray(geom.hub_x_m, dtype=float)
    x_hub_f = float(hx_arr[0]) if len(hx_arr) >= 2 else -0.10 * D
    xs_tb = np.linspace(x_pss - 0.14 * D, x_hub_f + 0.03 * D, 19)
    u_tb = (xs_tb - xs_tb[0]) / max(xs_tb[-1] - xs_tb[0], 1.0e-6)
    rs_tb = float(geom.r_hub_m) * (0.98 - 0.12 * (np.clip((u_tb - 0.55) / 0.45, 0.0, 1.0) ** 1.5))
    return grids, xs_tb, rs_tb


def synthesize_kort_nozzle_and_pumpjet_stator(
    geom_or_spec: Any,
    nozzle_spec: Any,
    *,
    n_side: int = 37,
    n_xi: int = 21,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    """Synthesize Kort `19A`/`37`/`33_decel` shroud loops (for Manifold3D & STEP AP242) + optional pump-jet stator grids."""
    from hullres.blade.nozzle_esd import (
        _build_foil_blade_rings_cfd,
        _normalize_nozzle_profile,
        _nozzle_closed_meridian_loop_m,
    )

    geom = _ensure_hullres_geom(geom_or_spec)
    D = float(geom.D_m)
    R = 0.5 * D
    dc = tuple(float(x) for x in geom.disk_center_cfd_m)
    prof = _normalize_nozzle_profile(getattr(nozzle_spec, "profile", "19A"))

    _, x_m, r_in, r_out = _nozzle_closed_meridian_loop_m(geom, nozzle_spec, n_side=int(n_side))
    # 1. Closed perimeter without duplicate endpoints for Manifold3D torus triangulation
    x_torus = np.concatenate([x_m, x_m[::-1][:-1]])
    r_torus = np.concatenate([r_in, r_out[::-1][:-1]])

    # 2. Symmetric `(2*m - 1)` loop for `add_clocked_duct_brep_solid`:
    #    Outer curve `0 .. mid` runs TE_mid -> outer[::-1] -> LE_nose (`r_in[0] == r_out[0]`);
    #    Inner curve `mid .. end` runs LE_nose -> inner -> TE_mid!
    x_te_apex = float(x_m[-1]) + 0.0025 * D
    r_te_apex = 0.5 * (float(r_out[-1]) + float(r_in[-1]))
    xo_step = np.concatenate([[x_te_apex], x_m[::-1]])
    ro_step = np.concatenate([[r_te_apex], r_out[::-1]])
    xi_step = np.concatenate([x_m, [x_te_apex]])
    ri_step = np.concatenate([r_in, [r_te_apex]])
    x_step_loop = np.concatenate([xo_step, xi_step[1:]])
    r_step_loop = np.concatenate([ro_step, ri_step[1:]])

    pj_vane_grids: List[np.ndarray] = []
    if prof == "33_decel" or (getattr(nozzle_spec, "n_stator_vanes", None) or 0) >= 3:
        L_noz = max(float(getattr(nozzle_spec, "length_over_D", 0.50)), 0.20) * D
        R_thr = R + max(float(getattr(nozzle_spec, "tip_gap_over_D", 0.008)), 0.002) * D
        z_rot = max(int(geom.Z), 3)
        req_nv = getattr(nozzle_spec, "n_stator_vanes", None)
        if req_nv is not None and int(req_nv) >= 3:
            nv_s = int(req_nv)
        else:
            pref_s = [9, 11, 13, 7, 8] if z_rot >= 6 else [7, 9, 11]
            nv_s = next((nv for nv in pref_s if nv != z_rot and math.gcd(z_rot, nv) == 1), z_rot + 2)
        pos_s = str(getattr(nozzle_spec, "stator_position", "post_swirl") or "post_swirl").strip().lower()
        x_st = (-0.30 if "pre" in pos_s else +0.30) * L_noz
        c_st = float(np.clip(float(getattr(nozzle_spec, "stator_chord_over_D", None) or 0.160), 0.08, 0.24)) * D
        hx_s = np.asarray(geom.hub_x_m, dtype=float)
        hr_s = np.asarray(geom.hub_r_m, dtype=float)
        r_hub_s = float(np.interp(x_st, hx_s, hr_s)) if len(hx_s) >= 2 else (0.72 * float(geom.r_hub_m))
        rs_pj = np.linspace(max(0.82 * r_hub_s, 0.40 * float(geom.r_hub_m), 0.08 * R), R_thr + 0.008 * D, 9)
        u_pj = np.linspace(0.0, 1.0, 9)
        cs_pj = c_st * (0.94 + 0.08 * u_pj)
        phis_pj = np.radians(75.0 - 5.0 * u_pj)
        xs_pj = np.full(9, x_st)
        for k_vs in range(nv_s):
            th_vs = (2.0 * math.pi * float(k_vs) / float(nv_s) + math.pi / float(2 * nv_s)) % (2.0 * math.pi)
            ul_pj = _build_foil_blade_rings_cfd(
                rs_pj,
                cs_pj,
                phis_pj,
                xs_pj,
                t_over_c=0.118,
                camber_cl=-0.40,
                theta_blade_rad=th_vs,
                hand=geom.hand,
                disk_center=dc,
                n_xi=int(n_xi),
            )
            pj_vane_grids.append(_rings_ul_to_wrap_grid(ul_pj))

    return x_torus, r_torus, x_step_loop, r_step_loop, pj_vane_grids


def build_esd_and_nozzle_manifolds(
    geom_or_spec: Any,
    *,
    nozzle_spec: Optional[Any] = None,
    esd_spec: Optional[Any] = None,
    include_base_rotor: bool = True,
) -> ESDManifoldAssemblyResult:
    """Build a watertight `manifold3d` assembly combining rotor/hub + PBCF + PSS + Kort `19A`/`37`/`33` nozzle."""
    from hullres.blade.nozzle_esd import _normalize_nozzle_profile

    geom = _ensure_hullres_geom(geom_or_spec)
    dc = tuple(float(x) for x in geom.disk_center_cfd_m)
    registry = SemanticIDRegistry()
    parts: List[m3d.Manifold] = []
    components: List[str] = []

    if include_base_rotor:
        if hasattr(geom_or_spec, "radial_laws") and hasattr(geom_or_spec, "foil_family"):
            base_res = build_fast_cfd_TrackA_assembly(geom_or_spec, include_mrf_fluid=False, compute_scalars=False)
            # Re-import base rotor mesh preserving its decoded semantic patch codes!
            m_base = base_res.manifold.to_mesh64()
            v_base = np.asarray(m_base.vert_properties[:, :3], dtype=np.float64)
            t_base = np.asarray(m_base.tri_verts, dtype=np.uint64)
            from propforge.topology.semantic_ids import SEMANTIC_PATCH_NAMES

            groups_base: List[Tuple[int, np.ndarray]] = []
            for p_code in np.unique(base_res.triangle_patch_codes):
                p_name = SEMANTIC_PATCH_NAMES[int(p_code)]
                mask = base_res.triangle_patch_codes == p_code
                groups_base.append((registry.allocate(p_name), t_base[mask]))
            parts.append(m3d.Manifold(_build_runs_mesh64(v_base, groups_base)))
        else:
            from propforge.cpp.kinematics import _build_articulated_single_blade_manifold_from_hullres_geom

            hx = np.asarray(geom.hub_x_m, dtype=np.float64)
            hr = np.asarray(geom.hub_r_m, dtype=np.float64)
            x_cap_split = float(hx[0] + 0.68 * (hx[-1] - hx[0])) if len(hx) >= 3 else None
            parts.append(
                _build_revolved_hub_manifold(
                    hx,
                    hr,
                    registry,
                    disk_center=dc,
                    n_theta=72,
                    patch_name="hub",
                    boss_cap_x_start=x_cap_split,
                )
            )
            dphi = float(getattr(getattr(geom, "spindle", None), "pitch_offset_deg", 0.0) or 0.0)
            for b in range(int(geom.Z)):
                b_mf, _ = _build_articulated_single_blade_manifold_from_hullres_geom(
                    geom, registry, blade_idx=b, delta_phi_deg=dphi
                )
                parts.append(b_mf)
        components.append("rotor_and_hub")

    if esd_spec is not None and bool(getattr(esd_spec, "pbcf_enabled", False)):
        for g_fin in synthesize_pbcf_fin_grids(geom, esd_spec):
            parts.append(_wrap_grid_to_manifold(g_fin, registry, "pbcf"))
        components.append("pbcf")

    if esd_spec is not None and bool(getattr(esd_spec, "pss_enabled", False)):
        pss_grids, xs_tb, rs_tb = synthesize_pss_stator_grids(geom, esd_spec)
        parts.append(_build_revolved_hub_manifold(xs_tb, rs_tb, registry, disk_center=dc, n_theta=60, patch_name="hub"))
        for g_st in pss_grids:
            parts.append(_wrap_grid_to_manifold(g_st, registry, "stator"))
        components.append("pss")

    if nozzle_spec is not None and bool(getattr(nozzle_spec, "enabled", False)):
        prof = _normalize_nozzle_profile(getattr(nozzle_spec, "profile", "19A"))
        if prof != "none":
            x_tor, r_tor, _, _, pj_grids = synthesize_kort_nozzle_and_pumpjet_stator(geom, nozzle_spec)
            parts.append(_closed_torus_loop_to_manifold(x_tor, r_tor, registry, disk_center=dc, n_theta=84, patch_name="duct"))
            components.append(f"kort_nozzle_{prof}")
            if pj_grids:
                for g_pj in pj_grids:
                    parts.append(_wrap_grid_to_manifold(g_pj, registry, "stator"))
                components.append("pumpjet_stator")

    if not parts:
        raise ValueError("No propulsor or ESD components enabled for Manifold3D assembly.")

    combined = parts[0] if len(parts) == 1 else m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)
    if combined.status() != m3d.Error.NoError:
        raise RuntimeError(f"ESD + Propulsor Manifold union failed: {combined.status()}")

    from propforge.topology.semantic_ids import PATCH_ALIASES, PATCH_INDEX_MAP, SEMANTIC_PATCH_NAMES
    from propforge.topology.track_fast_cfd import _eliminate_zero_area_seam_triangles

    mesh64 = combined.to_mesh64()
    verts = np.asarray(mesh64.vert_properties[:, :3], dtype=np.float64)
    tris = np.asarray(mesh64.tri_verts, dtype=np.uint32)
    tri_codes, patch_counts = registry.decode_mesh64_patches(mesh64, fallback_patch="hub")
    tris, tri_codes = _eliminate_zero_area_seam_triangles(verts, tris, tri_codes)
    patch_counts = {
        name: int(np.sum(tri_codes == PATCH_INDEX_MAP[name]))
        for name in SEMANTIC_PATCH_NAMES
        if np.any(tri_codes == PATCH_INDEX_MAP[name])
    }
    for _al, _cn in PATCH_ALIASES.items():
        if _cn in patch_counts:
            patch_counts[_al] = patch_counts[_cn]

    nv_cnt = int(len(verts))
    dir_e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]).astype(np.int64)
    k_fwd = np.sort(dir_e[:, 0] * nv_cnt + dir_e[:, 1])
    k_rev = np.sort(dir_e[:, 1] * nv_cnt + dir_e[:, 0])
    open_edges = int(np.sum(k_fwd != k_rev)) if len(k_fwd) == len(k_rev) else abs(len(k_fwd) - len(k_rev))
    vol = float(combined.volume())

    wt_report = {
        "status": str(combined.status()),
        "is_watertight": bool(combined.status() == m3d.Error.NoError and open_edges == 0 and vol > 0.0),
        "open_edges": open_edges,
        "volume_m3": vol,
        "surface_area_m2": float(combined.surface_area()),
        "n_vertices": nv_cnt,
        "n_triangles": int(len(tris)),
    }

    return ESDManifoldAssemblyResult(
        manifold=combined,
        vertices_m=verts,
        triangles=tris,
        triangle_patch_codes=tri_codes,
        patch_triangle_counts=patch_counts,
        components_present=components,
        watertight_report=wt_report,
    )


def export_nozzle_and_esd_step_ap242(
    geom_or_spec: Any,
    nozzle_spec: Optional[Any],
    esd_spec: Optional[Any],
    out_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Pure-Python zero-OpenCASCADE ISO 10303-242 (`AP242`) STEP exporter for Kort Nozzles, PBCF & PSS.

    Writes:
    - `propeller_kort_nozzle.step` when `nozzle_spec.enabled` (`19A`, `37`, or `33_decel` rational NURBS shroud).
    - `propeller_esd_appendages.step` when `pbcf_enabled`, `pss_enabled`, or `33_decel` pump-jet stator vanes are active.
    Every emitted solid is an untessellated `MANIFOLD_SOLID_BREP` (`CLOSED_SHELL`) in SI metres verified by
    `audit_step_ap242_topology` (`0` open edges, `0` faceted entities, exact Euler-Poincare `V - E + F = 2 - 2g`).
    """
    from hullres.blade.nozzle_esd import _normalize_nozzle_profile

    geom = _ensure_hullres_geom(geom_or_spec)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    dc = tuple(float(x) for x in geom.disk_center_cfd_m)
    Z = max(int(geom.Z), 3)

    exported: Dict[str, Any] = {}
    pj_grids_cached: List[np.ndarray] = []

    prof = _normalize_nozzle_profile(getattr(nozzle_spec, "profile", "none")) if nozzle_spec is not None else "none"
    noz_on = bool(nozzle_spec is not None and getattr(nozzle_spec, "enabled", False) and prof != "none")

    if noz_on:
        _, _, x_step_loop, r_step_loop, pj_grids_cached = synthesize_kort_nozzle_and_pumpjet_stator(geom, nozzle_spec)
        b_noz = STEPAP242Builder(product_name=f"PropForge_Kort_Nozzle_{prof}")
        add_clocked_duct_brep_solid(
            b_noz,
            x_step_loop,
            r_step_loop,
            Z=Z,
            hand=geom.hand,
            disk_center=dc,
            convention="maritime_studio",
        )
        p_noz = od / "propeller_kort_nozzle.step"
        p_noz.write_text(b_noz.serialize(), encoding="utf-8")
        audit_noz = audit_step_ap242_topology(p_noz, builder=b_noz)
        if not (audit_noz["open_edges"] == 0 and audit_noz["non_manifold_edges"] == 0 and audit_noz["faceted_entity_count"] == 0):
            raise RuntimeError(f"Kort nozzle STEP AP242 failed topological audit: {audit_noz}")
        exported["kort_nozzle_step"] = str(p_noz)
        exported["kort_nozzle_audit"] = audit_noz

    pbcf_on = bool(esd_spec is not None and getattr(esd_spec, "pbcf_enabled", False))
    pss_on = bool(esd_spec is not None and getattr(esd_spec, "pss_enabled", False))
    pj_stator_on = bool(noz_on and len(pj_grids_cached) > 0)

    if pbcf_on or pss_on or pj_stator_on:
        b_esd = STEPAP242Builder(product_name="PropForge_ESD_Appendages")
        vane_counter = 0

        if pj_stator_on:
            for g_pj in pj_grids_cached:
                add_closed_blade_brep_solid(b_esd, g_pj, blade_idx=vane_counter, hand=geom.hand)
                vane_counter += 1

        if pbcf_on:
            for g_fin in synthesize_pbcf_fin_grids(geom, esd_spec):
                add_closed_blade_brep_solid(b_esd, g_fin, blade_idx=vane_counter, hand=geom.hand)
                vane_counter += 1

        if pss_on:
            pss_grids, xs_tb, rs_tb = synthesize_pss_stator_grids(geom, esd_spec)
            for g_st in pss_grids:
                add_closed_blade_brep_solid(b_esd, g_st, blade_idx=vane_counter, hand=geom.hand)
                vane_counter += 1
            add_clocked_hub_brep_solid(
                b_esd,
                xs_tb,
                rs_tb,
                Z=len(pss_grids),
                hand=geom.hand,
                disk_center=dc,
                convention="maritime_studio",
            )

        p_esd = od / "propeller_esd_appendages.step"
        p_esd.write_text(b_esd.serialize(), encoding="utf-8")
        audit_esd = audit_step_ap242_topology(p_esd, builder=b_esd)
        if not (audit_esd["open_edges"] == 0 and audit_esd["non_manifold_edges"] == 0 and audit_esd["faceted_entity_count"] == 0):
            raise RuntimeError(f"ESD appendages STEP AP242 failed topological audit: {audit_esd}")
        exported["esd_appendages_step"] = str(p_esd)
        exported["esd_appendages_audit"] = audit_esd

    return exported
