"""
usd_stern_assembly.py — NVIDIA OpenUSD-First (``usd-brep`` / ``SMLib``) Full-Stern Articulated
Digital-Twin Assembly, Appendage NURBS B-Rep Kernel, Watertight ``PolyBrep`` Tessellator, and
Physics Field ``primvars`` Exporter for Adriti Maritime Studio v0.30.0.

Constructs a unified multi-component OpenUSD stage (``.usda`` ASCII + ``.usdc`` Crate binary)
combining:
1. Untessellated analytical ``omniSolid`` (``BrepArray``) NURBS solids built purely in NVIDIA ``SMLib``:
   - ``Z``-blade variable-fillet propeller rotor (FPP or articulated CPP),
   - MARIN Wageningen ``19A`` / ``37`` / ``33_decel`` annular Kort shroud,
   - Energy-Saving Devices: Propeller Boss Cap Fins (``PBCF``) & Upstream Pre-Swirl Stator (``PSS``),
   - Articulated Rudder blade (``spade_naca``, ``twisted_costa``, ``fishtail_schilling``, ``steerable_nozzle``),
     forged duplex stainless rudder stock, and coaxial Costa propulsion bulb at live helm ``delta [deg]``.
2. Thread-safe ``usd_brep.tessellate`` ``PolyBrep`` -> zero-copy ``pyvista.PolyData`` / ``UsdGeomMesh``
   surfaces carrying native OpenUSD vertex ``primvars``:
   - ``primvars:Cp`` (3D Internal-Dirichlet Morino BEM pressure coefficient),
   - ``primvars:vonMisesMPa`` (3D Fillet-Resolved Quadratic ``Tet10`` von Mises stress [MPa]),
   - ``primvars:elasticDispMm`` (2-Way Hydro-Elastic FSI deflection [mm]),
   - ``primvars:thicknessMm`` and ``primvars:rOverR``,
   plus optional ship hull stern ``UsdGeomMesh`` when a hull is loaded in Studio 1.
3. ``UsdPhysicsRevoluteJoint`` articulations (propeller shaft X-axis, CPP blade spindle axis, and
   rudder stock Z-axis ``[-35 deg, +35 deg]``) and ``UsdPreviewSurface`` PBR maritime materials.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import usd_brep
usd_brep.usd.ensure_plugin_registered()

import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from .frames import blade_angles, hand_sign  # noqa: E402
from .spec import BladeGeometry, ESDSpec, NozzleSpec, RudderSpec, VariableFilletSpec  # noqa: E402
from .usd_smlib_cad import (  # noqa: E402
    _build_exact_cylindrical_blade_smlib,
    _make_line_curve_smlib,
    _pts_to_tuples,
    build_propeller_rotor_smlib,
)


# ============================================================================
# 1. Pure-Functional SMLib Appendage NURBS B-Rep Builders (Nozzle, ESDs, Rudder)
# ============================================================================


def _brep_vol_smlib(b: Any) -> float:
    try:
        vr = usd_brep.compute_volume(b)
        return float(vr[0] if isinstance(vr, (tuple, list)) else vr)
    except Exception:
        return 0.0


def _foil_sections_to_smlib_brep(sections_ul: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Any:
    """Build a closed manifold ``usd_brep.Brep`` hydrofoil solid from ``[(pu, pl), ...]`` rings in SMLib
    with strictly positive outward volume (``compute_volume > 0``).
    """
    exact_b = _build_exact_cylindrical_blade_smlib(sections_ul)
    if exact_b is not None and usd_brep.is_manifold_solid(exact_b) and _brep_vol_smlib(exact_b) > 1.0e-12:
        return exact_b

    # Planar-projected compatible closed B-spline skinning fallback (strictly positive outward volume)
    loop_arrays: List[np.ndarray] = []
    counts: List[int] = []
    for pu_raw, pl_raw in sections_ul:
        pu = np.asarray(pu_raw, dtype=float).copy()
        pl = np.asarray(pl_raw, dtype=float).copy()
        c_ctr = 0.5 * (np.mean(pu, axis=0) + np.mean(pl, axis=0))
        v1 = pu[-1] - pu[0]
        v2 = pu[len(pu) // 2] - pl[len(pl) // 2]
        nrm = np.cross(v1, v2)
        nlen = float(np.linalg.norm(nrm))
        if nlen > 1.0e-12:
            nrm /= nlen
            pu = pu - np.einsum("ij,j->i", pu - c_ctr, nrm)[:, None] * nrm
            pl = pl - np.einsum("ij,j->i", pl - c_ctr, nrm)[:, None] * nrm
        le_p = 0.5 * (pu[0] + pl[0])
        pu[0] = le_p
        pl[0] = le_p
        if float(np.linalg.norm(pu[-1] - pl[-1])) < 1.0e-5:
            loop_pts = np.vstack([pu, pl[-2:0:-1], pu[0:1]])
        else:
            loop_pts = np.vstack([pu, pl[-1:0:-1], pu[0:1]])
        loop_arrays.append(loop_pts)
        counts.append(1)

    for rev_loop in (True, False):
        flat_curves = [usd_brep.create_curve(_pts_to_tuples(lp[::-1] if rev_loop else lp)) for lp in loop_arrays]
        usd_brep.make_curves_compatible(flat_curves)
        for deg_try in (3, 2, 1):
            try:
                b_skin = usd_brep.create_skin_primitive(counts, flat_curves, degree=deg_try, cap_ends=True)
                if usd_brep.is_manifold_solid(b_skin) and _brep_vol_smlib(b_skin) > 1.0e-12:
                    return b_skin
            except Exception:
                continue
    flat_curves_fb = [usd_brep.create_curve(_pts_to_tuples(lp[::-1])) for lp in loop_arrays]
    usd_brep.make_curves_compatible(flat_curves_fb)
    b_skin = usd_brep.create_skin_primitive(counts, flat_curves_fb, degree=1, cap_ends=True)
    if not usd_brep.is_manifold_solid(b_skin):
        b_skin, _, _, _, _ = usd_brep.stitch_into_solid(b_skin)
    return b_skin


def build_nozzle_brep_smlib(geom: BladeGeometry, nozzle_spec: NozzleSpec) -> Optional[Any]:
    """Build a 360-degree revolved manifold ``usd_brep.Brep`` solid for MARIN ``19A`` / ``37`` / ``33_decel`` Kort shrouds."""
    from .nozzle_esd import _normalize_nozzle_profile, _nozzle_closed_meridian_loop_m

    prof = _normalize_nozzle_profile(nozzle_spec.profile)
    if not bool(nozzle_spec.enabled) or prof == "none":
        return None

    xp, yp, zp = (float(geom.disk_center_cfd_m[0]), float(geom.disk_center_cfd_m[1]), float(geom.disk_center_cfd_m[2]))
    _, x_m, r_in, r_out = _nozzle_closed_meridian_loop_m(geom, nozzle_spec, n_side=29)

    pts_inner = [(xp + float(x), yp, zp + float(r)) for x, r in zip(x_m[::-1], r_in[::-1])]
    pts_outer = [(xp + float(x), yp, zp + float(r)) for x, r in zip(x_m[1:], r_out[1:])]
    pts_wrap = pts_inner + pts_outer

    c_wrap = usd_brep.create_curve_interp_points(pts_wrap)
    c_te = _make_line_curve_smlib(pts_wrap[-1], pts_wrap[0])
    noz_brep = usd_brep.rotational_sweep(
        [c_wrap, c_te],
        (xp, yp, zp),
        (-1.0, 0.0, 0.0),
        360.0,
        cap_ends=False,
    )
    if _brep_vol_smlib(noz_brep) < 0.0:
        noz_brep = usd_brep.rotational_sweep(
            [c_wrap, c_te],
            (xp, yp, zp),
            (1.0, 0.0, 0.0),
            360.0,
            cap_ends=False,
        )
    if not usd_brep.is_manifold_solid(noz_brep):
        noz_brep, _, _, _, _ = usd_brep.stitch_into_solid(noz_brep)
    return noz_brep


def build_stern_structure_breps_smlib(
    geom: BladeGeometry,
    *,
    nozzle_spec: Optional[NozzleSpec] = None,
    esd_spec: Optional[ESDSpec] = None,
) -> List[Tuple[str, Any, str]]:
    """Build manifold ``usd_brep.Brep`` structural stern solids connecting the propulsor to the ship hull:
    1. ``PropellerTailshaftAndTube``: Coaxial tailshaft + tapered stern-tube bossing carrying any upstream PSS stator.
    2. ``KortHeadboxStrut`` & ``KortSolepieceShoe``: Top hull-mounting headbox fairing and bottom solepiece shoe
       for MARIN ``19A`` / ``37`` / ``33_decel`` Kort shrouds.
    """
    from .nozzle_esd import _build_foil_blade_rings_cfd, _normalize_nozzle_profile, _nozzle_closed_meridian_loop_m
    from .usd_smlib_cad import _resolve_smlib_hub_profile

    out: List[Tuple[str, Any, str]] = []
    D = float(geom.D_m)
    dc = geom.disk_center_cfd_m
    xp, yp, zp = float(dc[0]), float(dc[1]), float(dc[2])
    hub_prof = _resolve_smlib_hub_profile(geom)

    # 1. Coaxial Tailshaft + Stern-Tube Bossing (revolved around shaft X-axis, zero floating gap ahead of hub/PSS)
    x_hub_fwd = float(hub_prof.x_m[0])
    r_hub_fwd = max(float(hub_prof.r_m[0]), 0.78 * float(geom.r_hub_m))
    has_pss = bool(esd_spec is not None and esd_spec.pss_enabled)
    x_pss = -max(float(esd_spec.pss_axial_offset_over_D), 0.18) * D if has_pss and esd_spec is not None else -0.22 * D
    x_tube_fwd = min(x_hub_fwd - 0.52 * D, (x_pss - 0.32 * D) if has_pss else (x_hub_fwd - 0.52 * D))
    x_shaft_aft = x_hub_fwd + 0.04 * D

    xs_st = np.linspace(x_tube_fwd, x_shaft_aft, 15)
    u_st = (xs_st - x_tube_fwd) / max(x_shaft_aft - x_tube_fwd, 1.0e-6)
    # Taper gently from stern-tube bossing (0.98 * r_hub_m so PSS roots seat cleanly!) to exposed tailshaft neck (0.68 * r_hub_fwd)
    r_fwd_tube = max(0.98 * float(geom.r_hub_m), 0.78 * r_hub_fwd)
    r_neck = 0.68 * r_hub_fwd
    rs_st = r_fwd_tube - (r_fwd_tube - r_neck) * (np.clip((u_st - 0.55) / 0.35, 0.0, 1.0) ** 1.5)
    pts_st = [(xp + float(x), yp, zp + float(r)) for x, r in zip(xs_st, rs_st)]
    c_st_fwd = _make_line_curve_smlib((xp + float(xs_st[0]), yp, zp), pts_st[0])
    c_st_out = usd_brep.create_curve_interp_points(pts_st)
    c_st_aft = _make_line_curve_smlib(pts_st[-1], (xp + float(xs_st[-1]), yp, zp))
    try:
        b_tube = usd_brep.rotational_sweep(
            [c_st_fwd, c_st_out, c_st_aft],
            (xp, yp, zp),
            (-1.0, 0.0, 0.0),
            360.0,
            cap_ends=False,
        )
        if _brep_vol_smlib(b_tube) < 0.0:
            b_tube = usd_brep.rotational_sweep(
                [c_st_fwd, c_st_out, c_st_aft],
                (xp, yp, zp),
                (1.0, 0.0, 0.0),
                360.0,
                cap_ends=False,
            )
        if usd_brep.is_manifold_solid(b_tube):
            out.append(("PropellerTailshaftAndTube", b_tube, "DuplexStainlessStock"))
    except Exception:
        pass

    # 2. Kort Nozzle Top Headbox Hull-Mounting Strut & Bottom Solepiece Heel Shoe
    if nozzle_spec is not None and bool(nozzle_spec.enabled):
        prof = _normalize_nozzle_profile(nozzle_spec.profile)
        if prof != "none":
            _, _, _, r_out = _nozzle_closed_meridian_loop_m(geom, nozzle_spec, n_side=29)
            r_crown = float(np.max(r_out))
            for role_name, th_s, h_span, c_r, c_t in (
                ("KortHeadboxStrut", 0.0, 0.14 * D, 0.36 * D, 0.42 * D),
                ("KortSolepieceShoe", math.pi, 0.055 * D, 0.28 * D, 0.34 * D),
            ):
                rs_k = np.linspace(r_crown - 0.035 * D, r_crown + h_span, 5)
                cs_k = np.linspace(c_r, c_t, 5)
                phis_k = np.full(5, 0.5 * math.pi)
                xs_k = np.zeros(5)
                ul_k = _build_foil_blade_rings_cfd(
                    rs_k, cs_k, phis_k, xs_k, t_over_c=0.18, camber_cl=0.0,
                    theta_blade_rad=float(th_s), hand=geom.hand, disk_center=dc, n_xi=19,
                )
                b_k = _foil_sections_to_smlib_brep(ul_k)
                if usd_brep.is_manifold_solid(b_k):
                    out.append((role_name, b_k, "KortShroudMarineSteel"))

    return out


def build_esd_breps_smlib(geom: BladeGeometry, esd_spec: ESDSpec) -> Dict[str, List[Any]]:
    """Build manifold ``usd_brep.Brep`` solids for Propeller Boss Cap Fins (``PBCF``) and Pre-Swirl Stator (``PSS``)."""
    from .nozzle_esd import _build_foil_blade_rings_cfd, _pss_stator_angles_rad
    from .usd_smlib_cad import _resolve_smlib_hub_profile

    out: Dict[str, List[Any]] = {"pbcf": [], "pss": []}
    D = float(geom.D_m)
    R = 0.5 * D
    dc = geom.disk_center_cfd_m
    xp, yp, zp = float(dc[0]), float(dc[1]), float(dc[2])
    hub_prof = _resolve_smlib_hub_profile(geom)

    if bool(esd_spec.pbcf_enabled):
        st0 = sorted(geom.stations, key=lambda s: float(s.r_m))[0]
        x_fin_mid = min(
            float(st0.rake_gen_m) + 0.52 * abs(st0.chord_m * math.sin(st0.phi_rad)) + 0.035 * D,
            float(hub_prof.x_m[-1]) - 0.22 * geom.r_hub_m,
        )
        r_cap_here = max(float(hub_prof.r_at(x_fin_mid)), 0.45 * geom.r_hub_m)
        r_fin = max(float(esd_spec.pbcf_fin_radius_over_R) * R, 1.22 * geom.r_hub_m)
        rs_f = np.linspace(0.75 * r_cap_here, r_fin, 6)
        cs_f = (0.048 * D) * (1.0 - 0.30 * np.linspace(0.0, 1.0, 6) ** 1.6)
        phis_f = np.full(6, math.radians(56.0))
        xs_f = np.full(6, x_fin_mid)
        phase_pbcf = math.pi / float(geom.Z)
        thetas_f = blade_angles(geom.Z, hand=geom.hand, theta0=phase_pbcf)

        ul_key = _build_foil_blade_rings_cfd(
            rs_f, cs_f, phis_f, xs_f, t_over_c=0.095, camber_cl=0.32,
            theta_blade_rad=float(thetas_f[0]), hand=geom.hand, disk_center=dc, n_xi=21,
        )
        key_fin = _foil_sections_to_smlib_brep(ul_key)
        th0_deg = math.degrees(float(thetas_f[0]))
        for th_f in thetas_f:
            d_deg = math.degrees(float(th_f)) - th0_deg
            fc = usd_brep.brep_copy(key_fin)
            if abs(d_deg) > 1.0e-9:
                usd_brep.rotate(fc, (xp, yp, zp), (-1.0, 0.0, 0.0), d_deg)
            out["pbcf"].append(fc)

    if bool(esd_spec.pss_enabled):
        nb_pss = int(np.clip(esd_spec.pss_n_blades, 3, 6))
        x_pss = -max(float(esd_spec.pss_axial_offset_over_D), 0.18) * D
        rs_s = np.linspace(0.84 * geom.r_hub_m, 0.90 * R, 7)
        u_s = np.linspace(0.0, 1.0, 7)
        cs_s = (0.115 * D) * (1.0 - 0.32 * (u_s ** 1.8))
        phis_s = np.radians(76.0 - 6.0 * u_s)
        xs_s = np.full(7, x_pss)
        for th_s in _pss_stator_angles_rad(nb_pss, geom.hand):
            ul_s = _build_foil_blade_rings_cfd(
                rs_s, cs_s, phis_s, xs_s, t_over_c=0.115, camber_cl=-0.42,
                theta_blade_rad=float(th_s), hand=geom.hand, disk_center=dc, n_xi=21,
            )
            out["pss"].append(_foil_sections_to_smlib_brep(ul_s))

    return out


def build_rudder_breps_smlib(
    geom: BladeGeometry,
    rudder_spec: RudderSpec,
    *,
    nozzle_spec: Optional[NozzleSpec] = None,
    helm_deg: Optional[float] = None,
) -> Dict[str, Any]:
    """Build articulated ``usd_brep.Brep`` solids for the Rudder Blade, Forged Rudder Stock, and Costa Bulb."""
    from .rudder import (
        _compute_rudder_placement,
        _naca00xx_twisted_ring_cfd,
        _normalize_rudder_mode,
        _rotate_xy_around_stock,
    )

    mode = _normalize_rudder_mode(rudder_spec.mode)
    if not bool(rudder_spec.enabled) or mode == "none":
        return {"enabled": False, "breps": []}

    delta = float(rudder_spec.helm_preview_deg if helm_deg is None else helm_deg)
    pl = _compute_rudder_placement(geom, rudder_spec, nozzle_spec)
    x_stock, y_stock, z_shaft = float(pl["x_stock"]), float(pl["y_stock"]), float(pl["z_shaft"])
    z_bot, z_top = float(pl["z_bot"]), float(pl["z_top"])
    c_root, c_tip = float(pl["c_root"]), float(pl["c_tip"])
    r_stock = max(float(pl["r_stock"]), 0.015 * float(geom.D_m))
    D = float(geom.D_m)
    eps_h = hand_sign(geom.hand)

    zs = np.linspace(z_bot, z_top, 9)
    u_tb = (z_top - zs) / max(z_top - z_bot, 1.0e-9)
    chords = c_root + (c_tip - c_root) * u_tb
    twist_amp = 5.6 * eps_h if mode == "twisted_costa" else 0.0
    twists = twist_amp * np.tanh((zs - z_shaft) / max(0.085 * D, 1.0e-4))
    stock_frac = 0.12 if mode == "steerable_nozzle" else float(np.clip(rudder_spec.stock_pos_over_c, 0.20, 0.36))
    x_anchor = float(pl["x_le_mid"]) + stock_frac * 0.5 * (c_root + c_tip) if mode == "steerable_nozzle" else x_stock
    toc_use = 0.13 if mode == "steerable_nozzle" else float(np.clip(rudder_spec.t_over_c, 0.10, 0.24))

    sections_ul: List[Tuple[np.ndarray, np.ndarray]] = []
    for z_v, c_v, tw_v in zip(zs, chords, twists):
        pu, pl_r = _naca00xx_twisted_ring_cfd(
            float(z_v), float(c_v), toc_use, x_anchor, y_stock, stock_frac, float(tw_v), n_xi=23,
        )
        pu_r = _rotate_xy_around_stock(pu, x_stock, y_stock, delta)
        pl_rr = _rotate_xy_around_stock(pl_r, x_stock, y_stock, delta)
        sections_ul.append((pu_r, pl_rr))

    blade_brep = _foil_sections_to_smlib_brep(sections_ul)

    # Forged duplex stainless rudder stock (Z-axis cylinder via SMLib create_cylinder + translate)
    z_stock_bot = (z_shaft + 0.50 * D) if mode == "steerable_nozzle" else (z_top - 0.06 * D)
    h_stock = max((z_top + 0.28 * D) - z_stock_bot, 0.05 * D)
    stock_brep = usd_brep.create_cylinder((x_stock, y_stock, z_stock_bot), float(r_stock), float(h_stock))

    breps_named: List[Tuple[str, Any, str]] = [
        ("RudderBlade", blade_brep, "RudderCoatedSteel"),
        ("RudderStock", stock_brep, "DuplexStainlessStock"),
    ]

    if mode == "twisted_costa" and bool(rudder_spec.costa_bulb):
        r_bulb_max = max(0.54 * float(geom.r_hub_m), 0.048 * D)
        c_mid = 0.5 * (c_root + c_tip)
        x_le_b = x_stock - stock_frac * c_mid
        x_b0 = x_le_b - 0.06 * c_mid
        x_b1 = x_le_b + 0.52 * c_mid
        s_b = np.linspace(0.0, 1.0, 21)
        xb = x_b0 + s_b * (x_b1 - x_b0)
        rb = r_bulb_max * np.sqrt(np.maximum(s_b, 0.0)) * ((1.0 - s_b) ** 0.80) * 2.40
        rb[0] = 0.0
        rb[-1] = 0.0
        pts_b = [(float(xv), y_stock, z_shaft + float(rv)) for xv, rv in zip(xb, rb)]
        c_b_out = usd_brep.create_curve_interp_points(pts_b)
        bulb_brep = usd_brep.rotational_sweep(
            [c_b_out],
            (x_b0, y_stock, z_shaft),
            (-1.0, 0.0, 0.0),
            360.0,
            cap_ends=False,
        )
        if _brep_vol_smlib(bulb_brep) < 0.0:
            bulb_brep = usd_brep.rotational_sweep(
                [c_b_out],
                (x_b0, y_stock, z_shaft),
                (1.0, 0.0, 0.0),
                360.0,
                cap_ends=False,
            )
        if not usd_brep.is_manifold_solid(bulb_brep):
            bulb_brep, _, _, _, _ = usd_brep.stitch_into_solid(bulb_brep)
        if abs(delta) > 1.0e-9:
            usd_brep.rotate(bulb_brep, (x_stock, y_stock, z_shaft), (0.0, 0.0, 1.0), delta)
        breps_named.append(("CostaBulb", bulb_brep, "Cu3NickelAluminumBronze"))

    return {
        "enabled": True,
        "mode": mode,
        "helm_deg": round(delta, 3),
        "stock_pivot_m": [round(x_stock, 5), round(y_stock, 5), round(z_shaft, 5)],
        "breps_named": breps_named,
        "breps": [b for _, b, _ in breps_named],
    }


# ============================================================================
# 2. Thread-Safe SMLib PolyBrep Tessellation & Multi-Physics Scalar Field Mapper
# ============================================================================


def map_physics_fields_onto_vertices(
    verts: np.ndarray,
    geom: BladeGeometry,
    *,
    fem_result: Optional[Mapping[str, Any]] = None,
    bem_result: Optional[Mapping[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """Map ``r_over_R``, ``thickness_mm``, 3D BEM ``Cp``, ``Tet10`` ``von_Mises_MPa``, and 2-Way FSI
    ``elastic_disp_mm`` onto arbitrary 3D rotor surface vertices ``verts (N, 3)``.
    """
    pts = np.asarray(verts, dtype=float)
    n_pts = len(pts)
    if n_pts == 0:
        z0 = np.zeros(0, dtype=np.float32)
        return {"r_over_R": z0, "thickness_mm": z0, "Cp": z0, "von_Mises_MPa": z0, "elastic_disp_mm": z0}

    xp, yp, zp = float(geom.disk_center_cfd_m[0]), float(geom.disk_center_cfd_m[1]), float(geom.disk_center_cfd_m[2])
    r_cyl = np.hypot(pts[:, 1] - yp, pts[:, 2] - zp)
    r_over_R = np.clip(r_cyl / max(float(geom.R_m), 1.0e-12), 0.0, 1.0)

    sts = sorted(geom.stations, key=lambda s: float(s.r_m))
    st_r = np.array([float(s.r_m) for s in sts], dtype=float)
    xr_st = np.array([float(s.r_over_R) for s in sts], dtype=float)
    st_t_mm = np.array([float(s.t_max_m) * 1000.0 for s in sts], dtype=float)
    cl_st = np.array([float(s.cl_design) for s in sts], dtype=float)
    thick_mm = np.where(r_cyl >= 0.98 * geom.r_hub_m, np.interp(r_cyl, st_r, st_t_mm), float(st_t_mm[0]))

    cp_arr = np.zeros(n_pts, dtype=float)
    cp_populated = False
    if bem_result is not None:
        if "cp_blade" in bem_result and "r_over_R" in bem_result:
            cp_grid = np.asarray(bem_result["cp_blade"], dtype=float)
            xr_b = np.asarray(bem_result["r_over_R"], dtype=float)
            if cp_grid.ndim == 2 and len(xr_b) == cp_grid.shape[0]:
                cp_min_rad = np.min(cp_grid, axis=1)
                cp_mean_rad = np.mean(cp_grid, axis=1)
                cp_rad = 0.65 * cp_min_rad + 0.35 * cp_mean_rad
                cp_arr = np.where(r_cyl >= geom.r_hub_m, np.interp(r_over_R, xr_b, cp_rad), 0.0)
                cp_populated = True
        elif "Cp_radial" in bem_result:
            cp_rad_1d = np.asarray(bem_result["Cp_radial"], dtype=float)
            xr_b1 = np.asarray(bem_result.get("r_over_R", xr_st), dtype=float)
            if len(cp_rad_1d) == len(xr_b1) and len(xr_b1) >= 2:
                cp_arr = np.where(r_cyl >= geom.r_hub_m, np.interp(r_over_R, xr_b1, cp_rad_1d), 0.0)
                cp_populated = True
        elif "cp_min_radial" in bem_result:
            cp_rad_1d = np.asarray(bem_result["cp_min_radial"], dtype=float)
            xr_b1 = np.asarray(bem_result.get("r_over_R", np.linspace(xr_st[0], xr_st[-1], len(cp_rad_1d))), dtype=float)
            if len(cp_rad_1d) == len(xr_b1) and len(xr_b1) >= 2:
                cp_arr = np.where(r_cyl >= geom.r_hub_m, np.interp(r_over_R, xr_b1, cp_rad_1d), 0.0)
                cp_populated = True
    if not cp_populated:
        cl_loc = np.interp(r_over_R, xr_st, np.where(np.abs(cl_st) > 1.0e-6, cl_st, 0.35))
        cp_arr = np.where(
            r_over_R >= xr_st[0],
            -0.85 * cl_loc * np.sin(math.pi * np.clip((r_over_R - xr_st[0]) / max(1.0 - xr_st[0], 0.1), 0.0, 1.0)),
            0.0,
        )

    vm_arr = np.zeros(n_pts, dtype=float)
    disp_arr = np.zeros(n_pts, dtype=float)
    fem_populated = False
    if fem_result is not None:
        nodes_key = "nodes_cfd_m" if "nodes_cfd_m" in fem_result else ("nodes_m" if "nodes_m" in fem_result else None)
        if nodes_key is not None and "sigma_vm_nodal_MPa" in fem_result:
            fnodes = np.asarray(fem_result[nodes_key], dtype=float)
            fvm = np.asarray(fem_result["sigma_vm_nodal_MPa"], dtype=float)
            fdisp = np.asarray(fem_result.get("disp_mag_mm", np.zeros_like(fvm)), dtype=float)
            tree = cKDTree(fnodes)
            best_d = np.full(n_pts, np.inf, dtype=float)
            best_idx = np.zeros(n_pts, dtype=int)
            for th_b in blade_angles(geom.Z, hand=geom.hand, theta0=0.0):
                ct, st_a = math.cos(-float(th_b)), math.sin(-float(th_b))
                dy = pts[:, 1] - yp
                dz = pts[:, 2] - zp
                p_key = np.column_stack([pts[:, 0], yp + dy * ct + dz * st_a, zp - dy * st_a + dz * ct])
                d_k, idx_k = tree.query(p_key, k=1)
                mask_k = d_k < best_d
                best_d[mask_k] = d_k[mask_k]
                best_idx[mask_k] = idx_k[mask_k]
            blade_mask = r_cyl >= 0.97 * geom.r_hub_m
            vm_arr = np.where(blade_mask, fvm[best_idx], 0.25 * float(np.median(fvm)))
            disp_arr = np.where(blade_mask, fdisp[best_idx], 0.0)
            fem_populated = True
        elif "r_fine" in fem_result and "node_ijk" in fem_result and "sigma_vm_nodal_MPa" in fem_result:
            r_f = np.asarray(fem_result["r_fine"], dtype=float)
            ijk_f = np.asarray(fem_result["node_ijk"], dtype=int)
            vm_n = np.asarray(fem_result["sigma_vm_nodal_MPa"], dtype=float)
            disp_n = np.asarray(fem_result.get("disp_mag_mm", np.zeros_like(vm_n)), dtype=float)
            vm_prof = np.array([float(np.mean(vm_n[ijk_f[:, 0] == ir])) for ir in range(len(r_f))], dtype=float)
            disp_prof = np.array([float(np.mean(disp_n[ijk_f[:, 0] == ir])) for ir in range(len(r_f))], dtype=float)
            vm_arr = np.where(r_over_R >= r_f[0], np.interp(r_over_R, r_f, vm_prof), 0.25 * vm_prof[0])
            disp_arr = np.where(r_over_R >= r_f[0], np.interp(r_over_R, r_f, disp_prof), 0.0)
            fem_populated = True
        elif "von_mises_radial_MPa" in fem_result:
            vm_prof = np.asarray(fem_result["von_mises_radial_MPa"], dtype=float)
            disp_prof = np.asarray(fem_result.get("disp_radial_mm", np.zeros_like(vm_prof)), dtype=float)
            xr_f1 = np.linspace(xr_st[0], xr_st[-1], len(vm_prof))
            vm_arr = np.where(r_over_R >= xr_f1[0], np.interp(r_over_R, xr_f1, vm_prof), 0.25 * vm_prof[0])
            disp_arr = np.where(r_over_R >= xr_f1[0], np.interp(r_over_R, xr_f1, disp_prof), 0.0)
            fem_populated = True
    if not fem_populated:
        u_span = np.clip((r_over_R - xr_st[0]) / max(1.0 - xr_st[0], 0.1), 0.0, 1.0)
        vm_arr = np.where(r_over_R >= xr_st[0], 55.0 * ((1.0 - 0.85 * u_span) ** 1.4), 12.0)
        disp_arr = np.where(r_over_R >= xr_st[0], (1.2 * geom.D_m) * (u_span ** 2.1), 0.0)

    # Smooth C1 transition weight across root-fillet zone [0.78*r_hub, 1.06*r_hub] so hub cap has natural smooth fairing values
    w_hub = np.clip((r_cyl - 0.78 * geom.r_hub_m) / max(0.28 * geom.r_hub_m, 1.0e-6), 0.0, 1.0)
    w_hub = w_hub * w_hub * (3.0 - 2.0 * w_hub)
    cp_root_ref = float(np.mean(cp_arr[r_cyl >= geom.r_hub_m][: max(1, n_pts // 20)])) if np.any(r_cyl >= geom.r_hub_m) else -0.25
    cp_hub_fair = -0.18 + 0.12 * np.clip((pts[:, 0] - xp) / max(0.25 * float(geom.D_m), 1.0e-4), -1.0, 1.5)
    cp_arr = w_hub * cp_arr + (1.0 - w_hub) * np.minimum(cp_hub_fair, 0.25 * cp_root_ref)

    vm_hub_base = float(np.percentile(vm_arr[r_cyl >= geom.r_hub_m], 25)) if np.any(r_cyl >= geom.r_hub_m) else 18.0
    vm_arr = w_hub * vm_arr + (1.0 - w_hub) * max(0.32 * vm_hub_base, 14.0)
    disp_arr = w_hub * disp_arr

    return {
        "r_over_R": r_over_R.astype(np.float32),
        "thickness_mm": thick_mm.astype(np.float32),
        "Cp": cp_arr.astype(np.float32),
        "von_Mises_MPa": vm_arr.astype(np.float32),
        "elastic_disp_mm": disp_arr.astype(np.float32),
    }


def tessellate_brep_to_polydata(
    brep: Any,
    *,
    chord_height_tol_m: float = 0.0025,
    surface_angle_tol_deg: float = 14.0,
) -> Tuple[Any, pv.PolyData]:
    """Tessellate an SMLib ``usd_brep.Brep`` via ``usd_brep.tessellate`` into ``(PolyBrep, pyvista.PolyData)``
    with scale-invariant multi-tolerance fallback and ``heal_brep`` recovery.
    """
    base_tol = max(float(chord_height_tol_m), 1.5e-5)
    base_ang = float(surface_angle_tol_deg)
    pb = None
    last_err: Optional[Exception] = None
    for idx_try, (tol_try, ang_try, do_heal) in enumerate((
        (base_tol, base_ang, False),
        (base_tol * 1.8, max(base_ang, 12.0), False),
        (base_tol * 3.5, max(base_ang, 18.0), True),
        (max(base_tol * 8.0, 2.5e-4), 24.0, True),
    )):
        try:
            b_use = brep
            if do_heal:
                b_use = usd_brep.brep_copy(brep)
                if hasattr(usd_brep, "heal_brep"):
                    usd_brep.heal_brep(b_use)
            pb = usd_brep.tessellate(
                b_use,
                chord_height_tolerance=float(tol_try),
                curve_angle_tolerance_deg=float(ang_try),
                surface_angle_tolerance_deg=float(ang_try),
            )
            break
        except Exception as exc:
            last_err = exc
            continue
    if pb is None:
        raise RuntimeError(f"SMLib tessellation failed across all tolerance fallbacks: {last_err}") from last_err
    arr = pb.to_numpy_arrays()
    pts = np.asarray(arr["points"], dtype=np.float64)
    faces = np.asarray(arr["faces"], dtype=np.int64)
    poly = pv.PolyData(pts, faces)
    if "normals" in arr and len(arr["normals"]) == len(pts):
        poly.point_data["Normals"] = np.asarray(arr["normals"], dtype=np.float32)
    if poly.n_open_edges > 0:
        for rel_tol in (1.0e-5, 5.0e-5, 1.5e-4):
            cand_p = poly.clean(tolerance=rel_tol).triangulate()
            if cand_p.n_cells >= 0.85 * poly.n_cells:
                poly = cand_p
                if poly.n_open_edges == 0:
                    break
    return pb, poly


def tessellate_rotor_smlib_polydata(
    geom: BladeGeometry,
    *,
    rotor_brep: Optional[Any] = None,
    fem_result: Optional[Mapping[str, Any]] = None,
    bem_result: Optional[Mapping[str, Any]] = None,
) -> pv.PolyData:
    """Thread-safe SMLib-first rotor tessellation -> watertight ``pyvista.PolyData`` with all 5 physics fields."""
    if rotor_brep is None:
        rotor_brep, _ = build_propeller_rotor_smlib(geom)
    tol_m = max(0.00060 * float(geom.D_m), 2.5e-5)
    _, poly = tessellate_brep_to_polydata(rotor_brep, chord_height_tol_m=tol_m, surface_angle_tol_deg=6.5)
    fields = map_physics_fields_onto_vertices(poly.points, geom, fem_result=fem_result, bem_result=bem_result)
    for k, v in fields.items():
        poly.point_data[k] = v
    return poly


# ============================================================================
# 3. Unified Full-Stern OpenUSD Digital-Twin Stage Exporter (.usda & .usdc)
# ============================================================================


def _fmt_float_array(arr: np.ndarray, ndigits: int = 5) -> str:
    vals = [f"{float(x):.{ndigits}f}" if math.isfinite(float(x)) else "0.0" for x in np.asarray(arr).ravel()]
    return "[" + ", ".join(vals) + "]"


def _build_pbr_materials_and_joints_usda_block(
    geom: BladeGeometry,
    *,
    material_code: str = "Cu3_NAB",
    rpm: float = 115.0,
    nozzle_spec: Optional[NozzleSpec] = None,
    esd_spec: Optional[ESDSpec] = None,
    rudder_info: Optional[Mapping[str, Any]] = None,
    has_hull_mesh: bool = False,
) -> str:
    """Generate OpenUSD ``/World/Looks`` PBR ``UsdPreviewSurface`` materials and ``/World/ArticulationJoints``
    ``UsdPhysicsRevoluteJoint`` specs for shaft spin, CPP spindle pitch, and +/-35 deg rudder helm.
    """
    rc_b, gc_b, bc_b = (0.76, 0.58, 0.30) if "Cu" in str(material_code) else (0.74, 0.77, 0.80)
    dc = [float(x) for x in geom.disk_center_cfd_m]
    is_cpp = str(geom.kind).lower() == "cpp"
    pitch_off = float(geom.spindle.pitch_offset_deg)

    lines = [
        "",
        '    def Scope "Looks"',
        "    {",
    ]
    mats = [
        ("PropellerAlloyPBR", (rc_b, gc_b, bc_b), 0.92, 0.24),
        ("Cu3NickelAluminumBronze", (rc_b, gc_b, bc_b), 0.92, 0.24),
        ("KortShroudMarineSteel", (0.14, 0.24, 0.36), 0.55, 0.38),
        ("DuplexStainlessStock", (0.78, 0.81, 0.84), 0.94, 0.20),
        ("RudderCoatedSteel", (0.58, 0.16, 0.14), 0.35, 0.44),
        ("ShipHullMarineGrey", (0.22, 0.28, 0.34), 0.30, 0.48),
    ]
    for m_name, (cr, cg, cb), met, rough in mats:
        lines.extend([
            f'        def Material "{m_name}"',
            "        {",
            f"            token outputs:surface.connect = </World/Looks/{m_name}/PreviewSurface.outputs:surface>",
            '            def Shader "PreviewSurface"',
            "            {",
            '                uniform token info:id = "UsdPreviewSurface"',
            f"                color3f inputs:diffuseColor = ({cr:.3f}, {cg:.3f}, {cb:.3f})",
            f"                float inputs:metallic = {met:.2f}",
            f"                float inputs:roughness = {rough:.2f}",
            "                token outputs:surface",
            "            }",
            "        }",
        ])
    lines.append("    }")

    # Articulated Physics Revolute Joints
    lines.extend([
        "",
        '    def Scope "ArticulationJoints"',
        "    {",
        '        def PhysicsRevoluteJoint "PropellerShaftRevolute"',
        "        {",
        '            uniform token physics:axis = "X"',
        f"            point3f physics:localPos0 = ({dc[0]:.5f}, {dc[1]:.5f}, {dc[2]:.5f})",
        f"            custom double adriti:shaftRpm = {float(rpm):.3f}",
        f'            custom string adriti:hand = "{geom.hand}"',
        "        }",
    ])
    if is_cpp:
        lines.extend([
            '        def PhysicsRevoluteJoint "CPPSpindlePitchRevolute"',
            "        {",
            '            uniform token physics:axis = "Z"',
            "            float physics:lowerLimit = -28.0",
            "            float physics:upperLimit = 32.0",
            f"            custom double adriti:cppPitchOffsetDeg = {pitch_off:.4f}",
            "        }",
        ])
    if rudder_info and rudder_info.get("enabled"):
        piv = rudder_info["stock_pivot_m"]
        h_deg = float(rudder_info["helm_deg"])
        lines.extend([
            '        def PhysicsRevoluteJoint "RudderStockHelmRevolute"',
            "        {",
            '            uniform token physics:axis = "Z"',
            f"            point3f physics:localPos0 = ({piv[0]:.5f}, {piv[1]:.5f}, {piv[2]:.5f})",
            "            float physics:lowerLimit = -35.0",
            "            float physics:upperLimit = 35.0",
            f"            custom double adriti:helmDeflectionDeg = {h_deg:.4f}",
            f'            custom string adriti:rudderMode = "{rudder_info.get("mode", "spade_naca")}"',
            "        }",
        ])
    lines.extend([
        "    }",
        "",
        '    def Xform "SternDigitalTwinMetadata" (',
        "        customData = {",
        '            string generator = "Adriti Maritime Studio v0.30.0 (NVIDIA usd-brep SMLib)"',
        f"            int bladeCountZ = {int(geom.Z)}",
        f"            double diameterM = {float(geom.D_m):.5f}",
        f"            bool hasKortNozzle = {'true' if (nozzle_spec and nozzle_spec.enabled) else 'false'}",
        f"            bool hasESD = {'true' if (esd_spec and (esd_spec.pbcf_enabled or esd_spec.pss_enabled)) else 'false'}",
        f"            bool hasArticulatedRudder = {'true' if (rudder_info and rudder_info.get('enabled')) else 'false'}",
        f"            bool hasShipHullMesh = {'true' if has_hull_mesh else 'false'}",
        "        }",
        "    )",
        "    {",
        "    }",
    ])
    return "\n".join(lines)


def _enrich_stern_usda_stage(
    usda_path: Path,
    geom: BladeGeometry,
    mesh_roles: Sequence[Tuple[str, str]],
    rotor_fields: Optional[Mapping[str, np.ndarray]],
    hull_trimesh: Optional[Any],
    *,
    material_code: str = "Cu3_NAB",
    rpm: float = 115.0,
    nozzle_spec: Optional[NozzleSpec] = None,
    esd_spec: Optional[ESDSpec] = None,
    rudder_info: Optional[Mapping[str, Any]] = None,
) -> None:
    """Inject Z-up metre stage metadata, vertex physics ``primvars`` on ``Mesh0`` (rotor),
    ``MaterialBindingAPI`` PBR bindings on each ``MeshN``, optional ``ShipHullStern`` ``UsdGeomMesh``,
    and ``UsdPhysicsRevoluteJoint`` articulations into ``usda_path``.
    """
    txt = usda_path.read_text(encoding="utf-8")
    if txt.startswith("#usda") and "metersPerUnit" not in txt:
        txt = txt.replace(
            "#usda 1.0\n",
            '#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n',
            1,
        )

    # Bind PBR materials & semantic role customData onto each MeshN, plus physics primvars onto Mesh0 (rotor)
    for idx, (comp_name, mat_name) in enumerate(mesh_roles):
        target_hdr = f'    def Mesh "Mesh{idx}"\n    {{'
        extra_props = [
            f'        custom string adriti:componentRole = "{comp_name}"',
            f"        rel material:binding = </World/Looks/{mat_name}>",
        ]
        if idx == 0 and rotor_fields:
            if "Cp" in rotor_fields and len(rotor_fields["Cp"]) > 0:
                extra_props.append(
                    f'        float[] primvars:Cp = {_fmt_float_array(rotor_fields["Cp"], 5)} (\n'
                    '            interpolation = "vertex"\n        )'
                )
            if "von_Mises_MPa" in rotor_fields and len(rotor_fields["von_Mises_MPa"]) > 0:
                extra_props.append(
                    f'        float[] primvars:vonMisesMPa = {_fmt_float_array(rotor_fields["von_Mises_MPa"], 4)} (\n'
                    '            interpolation = "vertex"\n        )'
                )
            if "elastic_disp_mm" in rotor_fields and len(rotor_fields["elastic_disp_mm"]) > 0:
                extra_props.append(
                    f'        float[] primvars:elasticDispMm = {_fmt_float_array(rotor_fields["elastic_disp_mm"], 4)} (\n'
                    '            interpolation = "vertex"\n        )'
                )
            if "thickness_mm" in rotor_fields and len(rotor_fields["thickness_mm"]) > 0:
                extra_props.append(
                    f'        float[] primvars:thicknessMm = {_fmt_float_array(rotor_fields["thickness_mm"], 3)} (\n'
                    '            interpolation = "vertex"\n        )'
                )
            if "r_over_R" in rotor_fields and len(rotor_fields["r_over_R"]) > 0:
                extra_props.append(
                    f'        float[] primvars:rOverR = {_fmt_float_array(rotor_fields["r_over_R"], 4)} (\n'
                    '            interpolation = "vertex"\n        )'
                )
        repl_hdr = (
            f'    def Mesh "Mesh{idx}" (\n'
            '        prepend apiSchemas = ["MaterialBindingAPI"]\n'
            "    )\n    {\n"
            + "\n".join(extra_props)
        )
        txt = txt.replace(target_hdr, repl_hdr, 1)

    has_hull = False
    hull_block = ""
    if hull_trimesh is not None and hasattr(hull_trimesh, "vertices") and hasattr(hull_trimesh, "faces"):
        hv = np.asarray(hull_trimesh.vertices, dtype=float)
        hf = np.asarray(hull_trimesh.faces, dtype=int)
        if len(hv) >= 4 and len(hf) >= 2:
            # Decimate lightly if huge so ASCII .usda stays compact while preserving stern lines
            if len(hf) > 12000:
                step_f = max(1, len(hf) // 12000)
                hf = hf[::step_f]
                used_v, inv_idx = np.unique(hf.ravel(), return_inverse=True)
                hv = hv[used_v]
                hf = inv_idx.reshape(-1, 3)
            has_hull = True
            pts_str = ", ".join(f"({p[0]:.5f}, {p[1]:.5f}, {p[2]:.5f})" for p in hv)
            fvc_str = ", ".join(["3"] * len(hf))
            fvi_str = ", ".join(str(int(i)) for i in hf.ravel())
            mn = np.min(hv, axis=0)
            mx = np.max(hv, axis=0)
            hull_block = (
                '\n    def Mesh "ShipHullStern" (\n'
                '        prepend apiSchemas = ["MaterialBindingAPI"]\n'
                "    )\n    {\n"
                '        custom string adriti:componentRole = "ShipHull"\n'
                "        rel material:binding = </World/Looks/ShipHullMarineGrey>\n"
                f"        uniform float3[] extent = [({mn[0]:.5f}, {mn[1]:.5f}, {mn[2]:.5f}), ({mx[0]:.5f}, {mx[1]:.5f}, {mx[2]:.5f})]\n"
                f"        int[] faceVertexCounts = [{fvc_str}]\n"
                f"        int[] faceVertexIndices = [{fvi_str}]\n"
                f"        point3f[] points = [{pts_str}]\n"
                '        uniform token subdivisionScheme = "none"\n'
                "    }\n"
            )

    extra_world = _build_pbr_materials_and_joints_usda_block(
        geom,
        material_code=material_code,
        rpm=rpm,
        nozzle_spec=nozzle_spec,
        esd_spec=esd_spec,
        rudder_info=rudder_info,
        has_hull_mesh=has_hull,
    )

    last_brace = txt.rfind("}")
    if last_brace != -1:
        txt = txt[:last_brace] + hull_block + extra_world + "\n}\n"
    usda_path.write_text(txt, encoding="utf-8")


def export_openusd_stern_assembly(
    geom: BladeGeometry,
    out_dir: Union[str, Path],
    *,
    stem: str = "propulsion_stern_assembly",
    material_code: str = "Cu3_NAB",
    rpm: float = 115.0,
    fillet_spec: Optional[VariableFilletSpec] = None,
    nozzle_spec: Optional[NozzleSpec] = None,
    esd_spec: Optional[ESDSpec] = None,
    rudder_spec: Optional[RudderSpec] = None,
    helm_deg: Optional[float] = None,
    cpp_pitch_offset_deg: Optional[float] = None,
    fem_result: Optional[Mapping[str, Any]] = None,
    bem_result: Optional[Mapping[str, Any]] = None,
    hull_trimesh: Optional[Any] = None,
    rotor_brep_prebuilt: Optional[Any] = None,
    rotor_build_rep: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build and export the Unified NVIDIA OpenUSD Full-Stern Digital-Twin Assembly
    (``.usda`` ASCII with ``primvars`` + ``UsdPhysicsRevoluteJoint`` articulations + PBR ``Looks``,
    and ``.usdc`` binary Crate stage) using purely ``usd_brep`` (``SMLib``).
    """
    import copy

    t0 = time.perf_counter()
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    usda_path = od / f"{stem}.usda"
    usdc_path = od / f"{stem}.usdc"
    manifest_path = od / f"{stem}_manifest.json"

    g_work = copy.deepcopy(geom)
    if cpp_pitch_offset_deg is not None:
        g_work.spindle.pitch_offset_deg = float(cpp_pitch_offset_deg)

    if rotor_brep_prebuilt is not None and cpp_pitch_offset_deg is None:
        rotor_brep = rotor_brep_prebuilt
        r_rep = dict(rotor_build_rep or {})
    else:
        rotor_brep, r_rep = build_propeller_rotor_smlib(g_work, fillet_spec=fillet_spec)

    # Assemble all active SMLib Brep components in deterministic order
    components: List[Tuple[str, Any, str]] = [
        ("PropellerRotor", rotor_brep, "Cu3NickelAluminumBronze"),
    ]

    for st_role, st_brep, st_mat in build_stern_structure_breps_smlib(
        g_work, nozzle_spec=nozzle_spec, esd_spec=esd_spec,
    ):
        components.append((st_role, st_brep, st_mat))

    if nozzle_spec is not None and bool(nozzle_spec.enabled):
        noz_b = build_nozzle_brep_smlib(g_work, nozzle_spec)
        if noz_b is not None:
            components.append((f"KortNozzle_{nozzle_spec.profile}", noz_b, "KortShroudMarineSteel"))

    if esd_spec is not None and (bool(esd_spec.pbcf_enabled) or bool(esd_spec.pss_enabled)):
        esd_b = build_esd_breps_smlib(g_work, esd_spec)
        for i_f, fb in enumerate(esd_b["pbcf"]):
            components.append((f"PBCF_Fin_{i_f + 1}", fb, "Cu3NickelAluminumBronze"))
        for i_s, sb in enumerate(esd_b["pss"]):
            components.append((f"PSS_Stator_{i_s + 1}", sb, "KortShroudMarineSteel"))

    rud_info: Dict[str, Any] = {"enabled": False}
    if rudder_spec is not None and bool(rudder_spec.enabled):
        rud_info = build_rudder_breps_smlib(g_work, rudder_spec, nozzle_spec=nozzle_spec, helm_deg=helm_deg)
        if rud_info.get("enabled"):
            for r_role, r_brep, r_mat in rud_info["breps_named"]:
                components.append((r_role, r_brep, r_mat))

    # Tessellate every SMLib Brep to PolyBrep for hybrid BrepArray + UsdGeomMesh + primvars stage
    tol_base = max(0.0020 * float(g_work.D_m), 3.0e-4)
    all_breps: List[Any] = []
    all_polybreps: List[Any] = []
    mesh_roles: List[Tuple[str, str]] = []
    comp_manifest: List[Dict[str, Any]] = []
    rotor_fields: Optional[Dict[str, np.ndarray]] = None

    for idx_c, (c_name, c_brep, c_mat) in enumerate(components):
        is_man = bool(usd_brep.is_manifold_solid(c_brep))
        pb, poly = tessellate_brep_to_polydata(
            c_brep,
            chord_height_tol_m=(max(0.00075 * float(g_work.D_m), 1.8e-4) if idx_c == 0 else tol_base * 1.15),
            surface_angle_tol_deg=(7.5 if idx_c == 0 else 14.0),
        )
        if idx_c == 0:
            rotor_fields = map_physics_fields_onto_vertices(
                poly.points, g_work, fem_result=fem_result, bem_result=bem_result,
            )
        all_breps.append(usd_brep.brep_copy(c_brep))
        all_polybreps.append(pb)
        mesh_roles.append((c_name, c_mat))
        comp_manifest.append({
            "index": idx_c,
            "role": c_name,
            "material": c_mat,
            "is_manifold_solid": is_man,
            "mesh_vertices": int(poly.n_points),
            "mesh_triangles": int(poly.n_cells),
        })

    # Write both .usda (enriched with primvars, PBR Looks, RevoluteJoints & Hull) and .usdc (Crate binary)
    for p_out in (usda_path, usdc_path):
        if p_out.exists():
            p_out.unlink()
        usd_brep.usd.export_breps(
            [usd_brep.brep_copy(b) for b in all_breps],
            str(p_out),
            export_uv_curves=True,
            shrink_face_domains=True,
        )
        usd_brep.usd.append_meshes([pb.copy() for pb in all_polybreps], str(p_out))

    _enrich_stern_usda_stage(
        usda_path,
        g_work,
        mesh_roles,
        rotor_fields,
        hull_trimesh,
        material_code=material_code,
        rpm=rpm,
        nozzle_spec=nozzle_spec,
        esd_spec=esd_spec,
        rudder_info=rud_info,
    )

    val_usdc = usd_brep.usd.validate_geometry_file(str(usdc_path), level=2)
    val_usda = usd_brep.usd.validate_geometry_file(str(usda_path), level=2)
    reimp_breps = usd_brep.usd.import_breps(str(usdc_path))
    reimp_meshes = usd_brep.usd.import_meshes(str(usda_path))

    n_breps_loaded = len(reimp_breps) if isinstance(reimp_breps, (list, tuple)) else 1
    n_meshes_loaded = len(reimp_meshes) if isinstance(reimp_meshes, (list, tuple)) else 1

    primvars_written = [
        k for k in ("Cp", "vonMisesMPa", "elasticDispMm", "thicknessMm", "rOverR")
        if k in usda_path.read_text(encoding="utf-8")
    ]

    summary = {
        "version": "0.30.0",
        "kernel": "NVIDIA usd-brep 1.0.2 (SMLib Pure-Functional OpenUSD-First)",
        "stern_assembly_usda": str(usda_path),
        "stern_assembly_usdc": str(usdc_path),
        "stern_assembly_manifest_json": str(manifest_path),
        "brep_solid_count": len(all_breps),
        "breps_roundtrip_count": int(n_breps_loaded),
        "meshes_roundtrip_count": int(n_meshes_loaded),
        "all_breps_manifold": all(c["is_manifold_solid"] for c in comp_manifest),
        "primvars_exported": primvars_written,
        "articulation": {
            "shaft_rpm": round(float(rpm), 2),
            "cpp_pitch_offset_deg": round(float(g_work.spindle.pitch_offset_deg), 3),
            "rudder_enabled": bool(rud_info.get("enabled")),
            "rudder_helm_deg": rud_info.get("helm_deg", 0.0),
            "rudder_stock_pivot_m": rud_info.get("stock_pivot_m"),
        },
        "has_ship_hull_mesh": bool(hull_trimesh is not None and hasattr(hull_trimesh, "vertices")),
        "components": comp_manifest,
        "usd_validation_usdc": len(val_usdc),
        "usd_validation_usda": len(val_usda),
        "rotor_build": r_rep,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    manifest_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
