"""
loop.py — Coupled Industrial Direct-Inverse Hydro-Cavitation-Structural-Elastic Propeller Orchestrator.

Executes the complete first-principles design & certification chain without any standard-series geometry dependency:
1. 3D Vector Effective Wake & Prime-Mover MCR / Light-Running Matching (``wake_scaling``, ``spec``).
2. Direct Wake-Adapted Variational Lifting-Line Sizing & Circulation Optimization (``lifting_line``).
3. Inverse Eppler / Prescribed-Cp 2D Hydrofoil & Minimum-Drag Cavitation-Bucket Synthesis (``sections``).
4. Wake-Harmonic Balanced Skew/Rake + 3D Greeley–Kerwin VLM Inverse Alignment (``skew_opt``, ``vlm``).
5. Coupled DNV + ABS (+ Ice Class) Scantling Enforcement & Anti-Singing Chamfer Sizing (``strength``, ``acoustics``).
6. 3D Internal-Dirichlet Morino Surface-Panel BEM Steady Thrust Calibration & Unsteady Wake Analysis (``bem3d``).
7. Unsteady Hull Surface Pressure Pulses, Tip-Vortex Inception & Cavitation Erosion Check (``acoustics``).
8. 3D ``Tet10`` Isoparametric Solid FEM, Seawater Goodman Fatigue & Unloaded Workshop Jig Pre-Deformation (``strength``).
9. ISO 484-1/2 Tolerances, CMM Point-Normal Table, Watertight OpenCascade STEP Solids & Dossier (``iso484``, ``cad``, ``dossier``).
"""

from __future__ import annotations

import copy
import dataclasses
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Union

import numpy as np

from . import (
    acoustics,
    architecture_tournament,
    bem3d,
    benchmarks,
    cfd_openwater,
    design_checks,
    dossier,
    fspline,
    hub,
    iso484,
    lifting_line,
    materials,
    optimizer,
    parametric_curves,
    realistic_systems,
    sections,
    skew_opt,
    strength,
    vlm,
    wake_scaling,
)
from .spec import (
    BladeDesignResult,
    BladeDesignSpec,
    BladeGeometry,
    OperatingCondition,
    PropulsorKind,
    build_option3_propulsor_provisions,
)


def _rebuild_bseries_exact_station(st, new_chord_m: float, new_t_max_m: float, D_m: float) -> None:
    """Construct smooth, Kutta-clean Wageningen B-series 2D foil coordinates matching Oosterveld & van Oossanen (1975)
    radial chord/thickness and effective flat-face LE-bevel camber without blunt model-scale tip trailing-edge wedges.
    """
    xi = np.asarray(st.xi, dtype=float)
    c_val = max(float(new_chord_m), 1.0e-6)
    t_val = max(float(new_t_max_m), 1.0e-7)
    tc = t_val / c_val
    xr = float(st.r_over_R)
    w_outer = float(np.clip((xr - 0.35) / 0.40, 0.0, 1.0))
    fc_bs = (1.0 - w_outer) * min(0.16 * tc, 0.022) + w_outer * (0.25 * tc)

    yc_unit = 4.0 * xi * (1.0 - xi)
    dyc_unit = 4.0 * (1.0 - 2.0 * xi)
    y_camber = (fc_bs * c_val) * yc_unit
    dyc_ds = fc_bs * dyc_unit
    cos_th = 1.0 / np.sqrt(1.0 + dyc_ds * dyc_ds)
    sin_th = dyc_ds * cos_th

    te_min_m = 0.00055 if float(D_m) >= 0.80 else 0.00014
    te_t_m = min(max(te_min_m, 0.0025 * c_val), 0.16 * t_val)
    te_ratio = te_t_m / max(t_val, 1.0e-9)
    y_thick = t_val * benchmarks.naca66_mod_half_thickness(xi, te_ratio=te_ratio)

    max_shift_m = 0.78 * np.maximum(np.minimum(xi, 1.0 - xi), 0.0) * c_val
    shift_s = np.clip(y_thick * sin_th, -max_shift_m, +max_shift_m)
    s_mid = (xi - 0.5) * c_val

    st.chord_m = c_val
    st.t_max_m = t_val
    st.t_over_c = tc
    st.f_over_c = fc_bs
    st.camber_max_m = fc_bs * c_val
    st.y_camber = y_camber
    st.y_thick = y_thick
    st.s_upper = s_mid - shift_s
    st.y_upper = y_camber + y_thick * cos_th
    st.s_lower = s_mid + shift_s
    st.y_lower = y_camber - y_thick * cos_th
    st.te_thickness_m = float(2.0 * y_thick[-1])
    st.cl_design = 4.0 * math.pi * fc_bs
    st.alpha_ideal_rad = 0.0


def _scale_station_chord_and_thickness(st, new_chord_m: float, new_t_max_m: float) -> None:
    """Update a station's chord and thickness simultaneously while preserving normalized foil camber/thickness shapes."""
    old_c = max(float(st.chord_m), 1e-9)
    old_t = max(float(st.t_max_m), 1e-9)
    c_ratio = float(new_chord_m) / old_c

    yt_arr = np.asarray(st.y_thick, dtype=float)
    yt_two_max = 2.0 * float(np.max(yt_arr)) if len(yt_arr) > 0 else 0.0
    t_ref = yt_two_max if yt_two_max > 1e-9 else old_t
    t_ratio = float(new_t_max_m) / max(t_ref, 1e-9)

    st.chord_m = float(new_chord_m)
    st.y_camber = np.asarray(st.y_camber, dtype=float) * c_ratio
    yc_peak = float(np.max(np.abs(st.y_camber))) if len(st.y_camber) > 0 else abs(float(st.camber_max_m) * c_ratio)
    st.camber_max_m = yc_peak
    sgn_fc = -1.0 if float(getattr(st, "f_over_c", 0.0)) < -1e-9 else 1.0
    st.f_over_c = sgn_fc * yc_peak / max(st.chord_m, 1e-9)

    st.y_thick = yt_arr * t_ratio
    st.t_max_m = float(new_t_max_m)
    st.t_over_c = float(new_t_max_m) / max(st.chord_m, 1e-9)

    xi_arr = np.asarray(st.xi, dtype=float)
    dyc_dx = np.gradient(st.y_camber, np.maximum(xi_arr * st.chord_m, 1e-9))
    cos_th = 1.0 / np.sqrt(1.0 + dyc_dx * dyc_dx)
    sin_th = dyc_dx * cos_th
    # Prevent LE/TE normal-offset swallowtail folding on thick cambered root sections (keeps Tet10 det(J) > 0!)
    max_shift_m = 0.78 * np.maximum(np.minimum(xi_arr, 1.0 - xi_arr), 0.0) * st.chord_m
    shift_s = np.clip(st.y_thick * sin_th, -max_shift_m, +max_shift_m)
    s_mid = (xi_arr - 0.5) * st.chord_m
    st.s_upper = s_mid - shift_s
    st.y_upper = st.y_camber + st.y_thick * cos_th
    st.s_lower = s_mid + shift_s
    st.y_lower = st.y_camber - st.y_thick * cos_th
    st.te_thickness_m = float(2.0 * st.y_thick[-1])


def _bounded_scantling_power_kw(
    bem_sol_cur: Any,
    cond_cur: OperatingCondition,
    p_kw_mcr_ref: float = 0.0,
    ll_sol_ref: Optional[Any] = None,
) -> float:
    """Bound raw 3D BEM shaft power against a physical hydrodynamic ceiling so singular stall torque spikes
    on intentionally infeasible user-locked tiny rotors cannot inflate blade thickness to unbuildable levels.
    """
    va_phys = max(float(cond_cur.V_A_mean), 2.5)
    p_thrust_ceil = 4.0 * max(float(cond_cur.thrust_req_N), 1.0) * va_phys / 1000.0
    p_ll_ceil = (3.0 * float(ll_sol_ref.P_D_W) / 1000.0) if (ll_sol_ref is not None and hasattr(ll_sol_ref, "P_D_W")) else 0.0
    p_ceil_kw = max(2.5 * float(p_kw_mcr_ref), p_thrust_ceil, p_ll_ceil, 1.0e-3)
    p_bem_raw = float(bem_sol_cur.Q_Nm * bem_sol_cur.omega_rad_s) / 1000.0
    p_bem_safe = min(max(p_bem_raw, 0.0), p_ceil_kw) if math.isfinite(p_bem_raw) else p_ceil_kw
    return max(p_bem_safe, float(p_kw_mcr_ref), 1.0e-5)


def _stamp_propulsor_regime_metadata(geom: BladeGeometry, spec: BladeDesignSpec) -> bool:
    """Stamp ``kaplan_duct``, ``ice_class``, ``hub_shape``, and ``boss_cap_shape`` on ``geom`` early for all downstream shapers."""
    is_kaplan = bool(
        getattr(spec, "nozzle", None) is not None
        and bool(getattr(spec.nozzle, "enabled", False))
        and str(getattr(spec.nozzle, "profile", "19A") or "19A").strip().lower() != "none"
    )
    if geom.metadata is None:
        geom.metadata = {}
    geom.metadata["kaplan_duct"] = is_kaplan
    if is_kaplan:
        geom.metadata["is_kaplan_ducted"] = True
    geom.metadata["ice_class"] = str(getattr(spec, "ice_class", "none") or "none")

    is_cpp_kind = str(getattr(spec, "kind", geom.kind) or "fpp").strip().lower() == PropulsorKind.CPP.value
    hs_raw = str(getattr(spec, "hub_shape", "conical_tapered") or "conical_tapered").strip().lower()
    cs_raw = str(getattr(spec, "boss_cap_shape", "ogive_dome") or "ogive_dome").strip().lower()
    pbcf_on = bool(getattr(getattr(spec, "esd", None), "pbcf_enabled", False))

    hs_eff = hub.normalize_hub_shape(
        "spherical_barrel_cpp" if (is_cpp_kind and hs_raw == "conical_tapered") else hs_raw,
        "spherical_barrel_cpp" if is_cpp_kind else "conical_tapered",
    )
    if pbcf_on and cs_raw == "ogive_dome":
        cs_eff = "pbcf_finned"
    elif is_cpp_kind and cs_raw == "ogive_dome":
        cs_eff = "truncated_vortex_damping"
    else:
        cs_eff = hub.normalize_boss_cap_shape(cs_raw, "ogive_dome")

    geom.hub_shape = hs_eff
    geom.boss_cap_shape = cs_eff
    geom.metadata["hub_shape"] = hs_eff
    geom.metadata["boss_cap_shape"] = cs_eff
    if cs_eff == "pbcf_finned":
        esd_m = geom.metadata.get("esd") if isinstance(geom.metadata.get("esd"), dict) else {}
        esd_m["pbcf_enabled"] = True
        geom.metadata["esd"] = esd_m
    return is_kaplan


def _enforce_scantlings_with_hydrofoil_toc(geom: BladeGeometry, t_req_arr: np.ndarray) -> None:
    """Enforce class section modulus W ~ c * t^2 while capping maximum hydrofoil thickness-to-chord ratio
    (t/c <= 0.255 at hub tapering smoothly outward) by flaring inner chord c(r) via C^2 quintic blend where needed.
    Prevents unphysical bluff root cylinders (t/c > 0.28) and station-to-station chord kinks.
    """
    n_st = len(geom.stations)
    if n_st == 0:
        return
    D = float(geom.D_m)
    R = 0.5 * D
    xh = float(geom.hub_ratio)
    r_hub_g = xh * R
    Z = max(int(geom.Z), 2)
    xr = np.array([float(s.r_over_R) for s in geom.stations], dtype=float)
    u = np.clip((xr - xh) / max(1.0 - xh, 1e-6), 0.0, 1.0)
    old_c = np.array([float(s.chord_m) for s in geom.stations], dtype=float)
    old_t = np.array([float(s.t_max_m) for s in geom.stations], dtype=float)
    new_c = old_c.copy()
    new_t = np.maximum(old_t, np.asarray(t_req_arr, dtype=float))

    is_cpp_geom = str(geom.kind).lower() == PropulsorKind.CPP.value
    d_palm_sph = 2.0 * r_hub_g * math.sin(math.pi / float(Z))
    d_palm_g = (
        float(geom.spindle.palm_diameter_over_D) * D
        if float(geom.spindle.palm_diameter_over_D) > 0.0
        else min(0.90 * d_palm_sph, 1.18 * r_hub_g)
    )

    toc_root_cap = 0.255 if is_cpp_geom else 0.235
    if new_t[0] / max(new_c[0], 1e-6) > toc_root_cap:
        w_req_0 = old_c[0] * (new_t[0] ** 2)
        c_opt_0 = (w_req_0 / (toc_root_cap ** 2)) ** (1.0 / 3.0)
        if is_cpp_geom:
            c_bound_0 = 1.44 * d_palm_g
        else:
            pitch_arc_0 = 2.0 * math.pi * max(r_hub_g, float(geom.stations[0].r_m)) / float(Z)
            c_bound_0 = max(
                0.82 * pitch_arc_0 / max(math.cos(float(geom.stations[0].phi_rad)), 0.25),
                min(0.165 * D, 1.45 * r_hub_g / max(math.cos(float(geom.stations[0].phi_rad)), 0.30)),
            )
        i_pk = int(np.argmax(new_c))
        c_bound_0 = min(c_bound_0, 0.94 * float(new_c[i_pk]), 0.435 * D)
        c_target_0 = min(max(new_c[0], c_opt_0), max(new_c[0], c_bound_0))
        if c_target_0 > new_c[0] * (1.0 + 1e-5):
            dc_0 = c_target_0 - new_c[0]
            u_reach = 0.45
            v_q = np.clip(u / u_reach, 0.0, 1.0)
            w_q = 1.0 - (v_q ** 3) * (10.0 - 15.0 * v_q + 6.0 * (v_q ** 2))
            c_try = new_c + dc_0 * w_q
            if i_pk > 0 and np.any(np.diff(c_try[: i_pk + 1]) <= 0.0):
                u_reach = max(float(u[i_pk]), 0.48)
                v_q = np.clip(u / u_reach, 0.0, 1.0)
                w_q = 1.0 - (v_q ** 3) * (10.0 - 15.0 * v_q + 6.0 * (v_q ** 2))
                c_try = new_c + dc_0 * w_q
                for k_in in range(1, i_pk + 1):
                    c_try[k_in] = max(c_try[k_in], c_try[k_in - 1] + 5.0e-5 * D)
            new_t = np.maximum(old_t, new_t * np.sqrt(new_c / np.maximum(c_try, 1e-9)))
            new_c = c_try

    for i_m in range(n_st - 2, -1, -1):
        new_t[i_m] = max(float(new_t[i_m]), float(new_t[i_m + 1]) * 1.0065)

    for i, st in enumerate(geom.stations):
        if abs(new_c[i] - st.chord_m) > 1e-7 * D or abs(new_t[i] - st.t_max_m) > 1e-7 * D:
            _scale_station_chord_and_thickness(st, float(new_c[i]), float(new_t[i]))


def _apply_rounded_kaplan_planform(geom: BladeGeometry, spec: BladeDesignSpec) -> None:
    """Round outer MARIN Ka / Kort / Pumpjet shroud tip corners into c_tip/c_max in [0.62, 0.78] with dc/dr < 0
    while preserving exact expanded area ratio AE/A0, section modulus W ~ c * t^2, and zero-skew fidelity.
    """
    n_st = len(geom.stations)
    if n_st < 3:
        return
    D = max(float(geom.D_m), 1.0e-4)
    xh = float(geom.hub_ratio)
    Z = max(int(geom.Z), 2)
    xr = np.array([float(s.r_over_R) for s in geom.stations], dtype=float)
    r_m = np.array([float(s.r_m) for s in geom.stations], dtype=float)
    c_cur = np.array([max(float(s.chord_m), 1.0e-6) for s in geom.stations], dtype=float)
    t_cur = np.array([max(float(s.t_max_m), 1.0e-7) for s in geom.stations], dtype=float)
    w_sec = c_cur * (t_cur ** 2)

    a_disk = max(0.25 * math.pi * (D ** 2), 1.0e-12)
    ae_cur = float(Z) * float(np.trapezoid(c_cur, r_m)) / a_disk
    if spec.min_expanded_area_ratio is not None:
        ae_cur = max(ae_cur, float(spec.min_expanded_area_ratio))
    if spec.max_expanded_area_ratio is not None:
        ae_cur = min(ae_cur, float(spec.max_expanded_area_ratio))

    i_pk = int(np.argmax(c_cur))
    ct_cur = float(c_cur[-1]) / max(float(c_cur[i_pk]), 1.0e-9)
    flips = fspline._count_planform_slope_flips(c_cur, D_m=D)
    if flips > 0 or ct_cur > 0.815 or ct_cur < 0.58 or float(c_cur[-1]) >= float(c_cur[-2]) - 1.0e-6 * D:
        r_pk_ka = float(np.clip(xr[i_pk], 0.62, 0.75))
        cr_ka = float(np.clip(c_cur[0] / max(float(c_cur[i_pk]), 1.0e-9), 0.58, 0.76))
        tf_ka = float(np.clip(ct_cur if (0.62 <= ct_cur <= 0.78) else 0.74, 0.64, 0.78))
        c_ka = fspline.fspline_chord_outline(
            xr, hub_ratio=xh, Z=Z, ae_a0=ae_cur, r_cmax=r_pk_ka,
            c_root_ratio=cr_ka, tip_fullness=tf_ka, kaplan_duct=True,
        ) * D
        t_ka = t_cur.copy()
        high_toc = (t_cur / c_cur) > 0.215
        t_ka = np.where(high_toc, np.sqrt(w_sec / np.maximum(c_ka, 1.0e-9)), np.maximum(t_cur, np.sqrt(w_sec / np.maximum(c_ka, 1.0e-9)) * 0.98))
        for i_m in range(n_st - 2, -1, -1):
            t_ka[i_m] = max(float(t_ka[i_m]), float(t_ka[i_m + 1]) * 1.0065)
        for idx_k, st_k in enumerate(geom.stations):
            _scale_station_chord_and_thickness(st_k, float(c_ka[idx_k]), float(t_ka[idx_k]))

    zero_skew_req = (not bool(getattr(spec, "optimize_skew", True))) and (abs(float(getattr(spec, "max_skew_deg", 0.0))) < 1.0e-6)
    if zero_skew_req:
        base_rk = math.radians(float(getattr(spec, "rake_deg", 0.0)))
        for st_z in geom.stations:
            st_z.skew_deg = 0.0
            st_z.skew_rad = 0.0
            st_z.rake_gen_m = (float(st_z.r_m) - float(geom.r_hub_m)) * math.tan(base_rk)


def _enforce_iso484_trailing_edge_floor(st, D_m: float) -> None:
    """Ensure finite foundry/CNC trailing-edge thickness (ISO 484 anti-singing manufacturing edge floor)
    without folding 2D suction/pressure coordinates, while capping model-scale (D < 0.80 m) TE wedge ratios.
    """
    is_model = float(D_m) < 0.80
    te_min_m = 0.00014 if is_model else 0.00055
    te_min_m = min(te_min_m, 0.36 * max(float(st.t_max_m), 1.0e-6))
    cur_te = float(2.0 * st.y_thick[-1]) if len(st.y_thick) > 0 else float(st.te_thickness_m)
    te_cap_m = (0.0085 * max(float(st.chord_m), 1.0e-6)) if is_model else float("inf")
    if te_min_m <= cur_te <= te_cap_m:
        st.te_thickness_m = cur_te
        return
    target_te_m = te_min_m if cur_te < te_min_m else max(te_min_m, 0.0045 * max(float(st.chord_m), 1.0e-6))
    xi_arr = np.asarray(st.xi, dtype=float)
    w_te = np.clip((xi_arr - 0.65) / 0.35, 0.0, 1.0)
    w_te_s = (w_te ** 2) * (3.0 - 2.0 * w_te)
    add_half = 0.5 * (target_te_m - cur_te) * w_te_s
    st.y_thick = np.maximum(np.asarray(st.y_thick, dtype=float) + add_half, 0.0)
    st.t_max_m = max(float(st.t_max_m), float(2.0 * np.max(st.y_thick)))
    st.t_over_c = float(st.t_max_m) / max(float(st.chord_m), 1.0e-9)
    dyc_dx = np.gradient(st.y_camber, np.maximum(xi_arr * st.chord_m, 1.0e-9))
    cos_th = 1.0 / np.sqrt(1.0 + dyc_dx * dyc_dx)
    sin_th = dyc_dx * cos_th
    max_shift_m = 0.78 * np.maximum(np.minimum(xi_arr, 1.0 - xi_arr), 0.0) * st.chord_m
    shift_s = np.clip(st.y_thick * sin_th, -max_shift_m, +max_shift_m)
    s_mid = (xi_arr - 0.5) * st.chord_m
    st.s_upper = s_mid - shift_s
    st.y_upper = st.y_camber + st.y_thick * cos_th
    st.s_lower = s_mid + shift_s
    st.y_lower = st.y_camber - st.y_thick * cos_th
    st.te_thickness_m = float(2.0 * st.y_thick[-1])


def _enforce_universal_hydrofoil_fairness(
    geom: BladeGeometry,
    spec: BladeDesignSpec,
    *,
    P_kW_scant: float = 0.0,
    N_rpm_scant: float = 0.0,
) -> bool:
    """Universal, physics-preserving C^2 fairness & root-hydrofoil guard executed across ALL designs:
    a) Stamps ``kaplan_duct`` and ``ice_class`` metadata.
    b) Repairs any non-unimodal chord wiggles or outer TE kinks, rounds Kaplan shroud corners into ``[0.60, 0.80]``,
       and if ``t_root / c_root > 0.270``, smoothly flares inner chords (``u < 0.45`` via C^2 quintic blend) while
       scaling ``t_max`` along ``t_new = t_old * sqrt(c_old / c_new)`` so exact class section modulus ``c * t^2`` is preserved.
    c) Enforces strict inward physical thickness monotonicity (``dt_max/dr < 0`` at every station, >= 0.65% step)
       and, when ``ice_class == "none"``, non-increasing ``t/c(r)`` across working hydrofoil span ``r/R <= 0.92``.
    d) Enforces smooth pitch bounds (``P_tip / P_07 >= 0.70``, zero sawtooth kinks) and re-synchronizes all 2D foil arrays.
    """
    is_kaplan = _stamp_propulsor_regime_metadata(geom, spec)
    ice_str = str(getattr(spec, "ice_class", "none") or "none")
    is_ice = ice_str.strip().lower() not in ("none", "", "false", "0")
    is_cpp = str(geom.kind).lower() == PropulsorKind.CPP.value
    is_bseries_exact = str(getattr(spec, "section_mode", "") or "").strip().lower() == "bseries_exact"

    n_st = len(geom.stations)
    if n_st < 3:
        return False

    D = max(float(geom.D_m), 1.0e-4)
    R = 0.5 * D
    xh = float(geom.hub_ratio)
    r_hub = xh * R
    Z = max(int(geom.Z), 2)

    xr = np.array([float(s.r_over_R) for s in geom.stations], dtype=float)
    r_m = np.array([float(s.r_m) for s in geom.stations], dtype=float)
    u = np.clip((xr - xh) / max(1.0 - xh, 1.0e-6), 0.0, 1.0)
    c_orig = np.array([max(float(s.chord_m), 1.0e-6) for s in geom.stations], dtype=float)
    t_orig = np.array([max(float(s.t_max_m), 1.0e-6) for s in geom.stations], dtype=float)
    pd_orig = np.array([float(s.pitch_over_D) for s in geom.stations], dtype=float)

    c_new = c_orig.copy()
    t_new = t_orig.copy()
    w_sec_orig = c_orig * (t_orig ** 2)

    # --- 1. Unimodal C^2 planform & outer TE shark-fin kink check ---
    chord_flips = fspline._count_planform_slope_flips(c_new, D_m=D)
    i_pk0 = int(np.argmax(c_new))
    r_pk0 = float(xr[i_pk0])
    outer_mask = (xr >= 0.72) & (xr <= 0.97)
    has_outer_kink = False
    if int(np.sum(outer_mask)) >= 4:
        c_out = c_new[outer_mask] / D
        x_out = xr[outer_mask]
        d1_out = np.diff(c_out) / np.maximum(np.diff(x_out), 1.0e-5)
        dx_mid = 0.5 * (x_out[2:] - x_out[:-2])
        d2_out = np.diff(d1_out) / np.maximum(dx_mid, 1.0e-5)
        if np.any(d2_out > 1.25):
            has_outer_kink = True

    ct_cur0 = float(c_new[-1]) / max(float(c_new[i_pk0]), 1.0e-9)
    kaplan_tip_bad = is_kaplan and (
        (ct_cur0 < 0.42) or (ct_cur0 > 0.835) or (float(c_new[-1]) >= float(c_new[-2]) - 1.0e-6 * D)
    )
    r_pk_out_of_range = (r_pk0 < (0.55 if is_kaplan else 0.465)) or (r_pk0 > (0.785 if is_kaplan else 0.732))
    if chord_flips > 0 or has_outer_kink or kaplan_tip_bad or r_pk_out_of_range:
        a_disk = max(0.25 * math.pi * (D ** 2), 1.0e-12)
        ae_cur = float(Z) * float(np.trapezoid(c_new, r_m)) / a_disk
        r_pk_fair = float(np.clip(r_pk0, 0.56 if is_kaplan else 0.48, 0.77 if is_kaplan else 0.725))
        cr_fair = float(np.clip(c_new[0] / max(float(c_new[i_pk0]), 1.0e-9), 0.54 if is_kaplan else 0.46, 0.78))
        if is_kaplan:
            tf_fair = float(np.clip(ct_cur0 if (0.60 <= ct_cur0 <= 0.80) else 0.74, 0.60, 0.80))
        else:
            is_stock_plan = (
                not bool(getattr(spec, "optimize_skew", True))
                and not bool(getattr(spec, "auto_mitigate_cavitation_urn", True))
                and float(getattr(spec, "tip_unloading", 0.12)) < 0.08
            )
            tf_fair = 0.30 if is_stock_plan else 0.52
        c_proj = fspline.fspline_chord_outline(
            xr, hub_ratio=xh, Z=Z, ae_a0=ae_cur, r_cmax=r_pk_fair,
            c_root_ratio=cr_fair, tip_fullness=tf_fair, kaplan_duct=is_kaplan,
        ) * D
        t_new = np.maximum(t_new, np.sqrt(w_sec_orig / np.maximum(c_proj, 1.0e-9)))
        c_new = c_proj

    # --- 2. Hub/palm root chord bound ---
    d_palm_sph = 2.0 * r_hub * math.sin(math.pi / float(Z))
    d_palm = (
        float(geom.spindle.palm_diameter_over_D) * D
        if float(geom.spindle.palm_diameter_over_D) > 0.0
        else min(0.90 * d_palm_sph, 1.18 * r_hub)
    )
    if is_cpp:
        c_bound_hub = 1.44 * d_palm
    else:
        phi_0 = float(geom.stations[0].phi_rad)
        pitch_arc_0 = 2.0 * math.pi * max(r_hub, float(r_m[0])) / float(Z)
        c_bound_hub = max(
            0.82 * pitch_arc_0 / max(math.cos(phi_0), 0.25),
            min(0.165 * D, 1.45 * r_hub / max(math.cos(phi_0), 0.30)),
        )

    def _eval_class_t_req(c_cand: np.ndarray) -> Optional[np.ndarray]:
        if P_kW_scant <= 0.0 or N_rpm_scant <= 0.0:
            return None
        g_tmp = copy.deepcopy(geom)
        for idx_t, st_t in enumerate(g_tmp.stations):
            st_t.chord_m = float(c_cand[idx_t])
        sc_tmp = strength.evaluate_geometry_scantlings(
            g_tmp,
            P_kW=P_kW_scant,
            N_rpm=N_rpm_scant,
            material=spec.material,
            class_society=spec.class_society,
            ice_class=spec.ice_class,
            include_foundry_allowance=True,
        )
        return np.asarray(sc_tmp["t_min_class_m"], dtype=float)

    from . import cpp_combinator as _cpp_comb_mod

    # --- 3. Coupled Root Hydrofoil Flare (t_root/c_root <= 0.270, W = c * t^2 preserved) & Thickness Monotonicity ---
    for _guard_it in range(2):
        t_req_cur = _eval_class_t_req(c_new)
        if t_req_cur is not None:
            t_new[:-1] = np.maximum(t_new[:-1], t_req_cur[:-1] * 1.006)
            if is_ice:
                t_new[-1] = max(float(t_new[-1]), float(t_req_cur[-1]) * 1.006)

        need_flare = (float(t_new[0]) / max(float(c_new[0]), 1.0e-9) > 0.268)
        if need_flare:
            w_cur = np.maximum(w_sec_orig, c_new * (t_new ** 2))
            i_pk_c = int(np.argmax(c_new))
            c_root_ceil = min(c_bound_hub, 0.94 * float(c_new[i_pk_c]), 0.435 * D)
            c_from_toc = (float(w_cur[0]) / (0.245 ** 2)) ** (1.0 / 3.0)
            c_goal_0 = min(max(float(c_new[0]), c_from_toc), max(float(c_new[0]), c_root_ceil))

            if c_goal_0 > float(c_new[0]) * (1.0 + 1.0e-5):
                dc_full = c_goal_0 - float(c_new[0])
                u_reach = 0.45
                v_q = np.clip(u / u_reach, 0.0, 1.0)
                w_q = 1.0 - (v_q ** 3) * (10.0 - 15.0 * v_q + 6.0 * (v_q ** 2))
                if i_pk_c > 0 and np.any(np.diff((c_new + dc_full * w_q)[: i_pk_c + 1]) <= 0.0):
                    u_reach = max(float(u[i_pk_c]), 0.48)
                    v_q = np.clip(u / u_reach, 0.0, 1.0)
                    w_q = 1.0 - (v_q ** 3) * (10.0 - 15.0 * v_q + 6.0 * (v_q ** 2))

                def _make_flared_c(alpha_f: float) -> np.ndarray:
                    cf = c_new + float(alpha_f) * dc_full * w_q
                    for k_in in range(1, i_pk_c + 1):
                        if cf[k_in] <= cf[k_in - 1] + 2.0e-5 * D:
                            cf[k_in] = cf[k_in - 1] + 2.0e-5 * D
                    return cf

                alpha_use = 1.0
                if is_cpp:
                    def _cpp_flare_clear(alpha_t: float) -> bool:
                        cf_t = _make_flared_c(alpha_t)
                        tf_t = np.sqrt(w_cur / np.maximum(cf_t, 1.0e-9))
                        g_chk = copy.deepcopy(geom)
                        for idx_c, st_c in enumerate(g_chk.stations):
                            _scale_station_chord_and_thickness(st_c, float(cf_t[idx_c]), float(tf_t[idx_c]))
                        rep_c = _cpp_comb_mod.check_3d_cpp_collision_and_palm_envelope(
                            g_chk, spec.cpp_config, n_sweep=15, n_rad_cloud=18, n_chord_cloud=30,
                        )
                        return bool(
                            rep_c["collision_free_in_range"]
                            and rep_c["zero_pitch_passthrough_clear"]
                            and rep_c["palm_envelope"]["zero_root_overhang"]
                        )

                    if not _cpp_flare_clear(1.0):
                        lo_a, hi_a = 0.0, 1.0
                        for _ in range(5):
                            mid_a = 0.5 * (lo_a + hi_a)
                            if _cpp_flare_clear(mid_a):
                                lo_a = mid_a
                            else:
                                hi_a = mid_a
                        alpha_use = lo_a

                if alpha_use > 1.0e-4:
                    c_flared = _make_flared_c(alpha_use)
                    t_mod_keep = np.sqrt(w_cur / np.maximum(c_flared, 1.0e-9))
                    t_new = np.where((t_new / np.maximum(c_new, 1.0e-9)) > 0.19, t_mod_keep, np.minimum(t_new, t_mod_keep))
                    c_new = c_flared
                    t_req_cur = _eval_class_t_req(c_new)
                    if t_req_cur is not None:
                        t_new[:-1] = np.maximum(t_new[:-1], t_req_cur[:-1] * 1.006)
                        if is_ice:
                            t_new[-1] = max(float(t_new[-1]), float(t_req_cur[-1]) * 1.006)

        # Ensure realistic minimum root hydrofoil thickness ratio (and scaled model-propeller taper when D < 0.65 m)
        if D < 0.65 and (not is_bseries_exact) and (float(t_new[0]) / max(float(c_new[0]), 1.0e-9) < 0.145):
            toc_mod_env = 0.172 * ((1.0 - u) ** 1.65) + 0.024
            t_new = np.maximum(t_new, toc_mod_env * c_new)
        elif float(t_new[0]) / max(float(c_new[0]), 1.0e-9) < 0.112:
            dt_floor_0 = 0.116 * float(c_new[0]) - float(t_new[0])
            vq_f = np.clip(u / 0.45, 0.0, 1.0)
            wq_f = 1.0 - (vq_f ** 3) * (10.0 - 15.0 * vq_f + 6.0 * (vq_f ** 2))
            t_new = t_new + dt_floor_0 * wq_f

        # Ensure ISO 484 / Ice-Class minimum tip edge floor
        t_tip_floor_iso = (0.00295 * D) if D >= 0.80 else (0.0016 * D)
        if float(t_new[-1]) < t_tip_floor_iso:
            t_new[-1] = t_tip_floor_iso

        # Non-ice working-span t/c hook elimination (d(t/c)/dr <= 0 ONLY on r/R <= 0.925!)
        if not is_ice:
            for i_o in range(1, n_st):
                if float(xr[i_o]) > 0.925:
                    break
                toc_prev = float(t_new[i_o - 1]) / max(float(c_new[i_o - 1]), 1.0e-9)
                toc_cur = float(t_new[i_o]) / max(float(c_new[i_o]), 1.0e-9)
                if u[i_o] >= 0.30 and toc_cur > toc_prev:
                    t_fl_i = (float(t_req_cur[i_o]) * 1.005) if (t_req_cur is not None and i_o < n_st - 1) else (0.0008 * D)
                    t_new[i_o] = max(min(float(t_new[i_o]), toc_prev * float(c_new[i_o])), t_fl_i)

        # Strict inward physical thickness monotonicity (dt_max/dr < 0 across ALL stations) + working-span d(t/c)/dr <= 0
        for i_m in range(n_st - 2, -1, -1):
            t_step = float(t_new[i_m + 1]) * 1.0065
            if (not is_ice) and float(xr[i_m + 1]) <= 0.925:
                t_step = max(t_step, (float(t_new[i_m + 1]) / max(float(c_new[i_m + 1]), 1.0e-9)) * float(c_new[i_m]))
            t_new[i_m] = max(float(t_new[i_m]), t_step)

        if float(t_new[0]) / max(float(c_new[0]), 1.0e-9) <= 0.273:
            break

    # Solid-mesh buildability ceiling when infeasible user-locked small D_m hits cascade chord bounds:
    # Cap t_new <= 0.34 * c_new while preserving strict dt_max/dr < 0 so Tet10 FEM det(J) stays strictly positive!
    toc_mesh_cap = 0.34
    if np.any(t_new > toc_mesh_cap * c_new):
        t_new = np.minimum(t_new, toc_mesh_cap * c_new)
        for i_f in range(1, n_st):
            t_new[i_f] = min(float(t_new[i_f]), float(t_new[i_f - 1]) / 1.0065)

    # --- 4. Smooth Pitch Distribution Guard (P_tip / P_07 >= 0.70, zero sawtooth kinks) ---
    pd_new = pd_orig.copy()
    pd07 = max(float(np.interp(0.70, xr, pd_new)), 0.20)
    dp1 = np.diff(pd_new)
    dp1_act = dp1[np.abs(dp1) > 0.004 * pd07]
    pd_slope_flips = int(np.sum(np.diff(np.sign(dp1_act)) != 0)) if len(dp1_act) >= 2 else 0
    p_tip_ratio = float(pd_new[-1]) / pd07
    if p_tip_ratio < 0.684 or p_tip_ratio > 1.11 or pd_slope_flips > 1:
        pd_clamped = np.clip(pd_new, 0.690 * pd07, 1.09 * pd07)
        ctrl_u = np.linspace(0.0, 1.0, 4)
        ctrl_pd = np.interp(ctrl_u, u, pd_clamped)
        ctrl_pd[0] = float(pd_clamped[0])
        ctrl_pd[-1] = max(float(pd_clamped[-1]), 0.690 * pd07)
        pd_bs = fspline.clamped_cubic_bspline(u, ctrl_pd)
        pd_at_07 = max(float(np.interp(0.70, xr, pd_bs)), 1.0e-6)
        pd_new = pd_bs * (pd07 / pd_at_07)
        if float(pd_new[-1]) / pd07 < 0.685:
            u_tf = np.clip((xr - 0.70) / 0.30, 0.0, 1.0)
            pd_new = np.where(xr > 0.70, np.maximum(pd_new, pd07 * (1.0 - 0.312 * (u_tf ** 1.5))), pd_new)

    zero_skew_req = (not bool(getattr(spec, "optimize_skew", True))) and (abs(float(getattr(spec, "max_skew_deg", 0.0))) < 1.0e-6)
    base_rk_rad = math.radians(float(getattr(spec, "rake_deg", 0.0)))

    # --- 5. Apply updates & re-synchronize every station's 2D foil arrays ---
    changed = False
    for i, st in enumerate(geom.stations):
        c_i = float(c_new[i])
        t_i = float(t_new[i])
        pd_i = float(pd_new[i])
        if (
            abs(c_i - float(c_orig[i])) > 1.0e-6 * D
            or abs(t_i - float(t_orig[i])) > 1.0e-6 * D
            or abs(pd_i - float(pd_orig[i])) > 1.0e-5
        ):
            changed = True
        _scale_station_chord_and_thickness(st, c_i, t_i)
        _enforce_iso484_trailing_edge_floor(st, D)
        if zero_skew_req and abs(float(st.skew_deg)) > 1.0e-6:
            st.skew_deg = 0.0
            st.skew_rad = 0.0
            st.rake_gen_m = (float(st.r_m) - float(geom.r_hub_m)) * math.tan(base_rk_rad)
            changed = True
        if abs(pd_i - float(st.pitch_over_D)) > 1.0e-7:
            x_mid_keep = float(st.rake_gen_m) + float(st.r_m) * float(st.skew_rad) * math.tan(float(st.phi_rad))
            phi_i = math.atan2(pd_i * D, 2.0 * math.pi * max(float(st.r_m), 1.0e-6))
            st.pitch_over_D = pd_i
            st.pitch_m = pd_i * D
            st.phi_rad = phi_i
            st.rake_gen_m = x_mid_keep - float(st.r_m) * float(st.skew_rad) * math.tan(phi_i)

    geom.metadata["universal_fairness"] = fspline.evaluate_fspline_geometry_fairness(
        geom, kaplan_duct=is_kaplan, ice_class=ice_str,
    )
    return changed


def _apply_uniform_pitch_trim(geom: BladeGeometry, delta_phi_rad: float) -> None:
    """Trim geometric pitch angle ``phi_rad`` across all radial stations by ``delta_phi_rad``."""
    for st in geom.stations:
        phi_new = float(np.clip(st.phi_rad + float(delta_phi_rad), math.radians(4.0), math.radians(78.0)))
        # Preserve total axial mid-chord position x_mid = rake_gen + r * skew * tan(phi)
        x_mid_old = st.rake_gen_m + st.r_m * st.skew_rad * math.tan(st.phi_rad)
        st.phi_rad = phi_new
        st.pitch_m = 2.0 * math.pi * st.r_m * math.tan(phi_new)
        st.pitch_over_D = st.pitch_m / max(geom.D_m, 1e-12)
        st.rake_gen_m = x_mid_old - st.r_m * st.skew_rad * math.tan(phi_new)


def _attach_hub_profile(
    geom: BladeGeometry,
    variable_fillet: Optional[Any] = None,
    *,
    hub_shape: Optional[str] = None,
    boss_cap_shape: Optional[str] = None,
) -> hub.HubProfile:
    """Attach the active parametric / FPP conical / CPP spherical hub meridian profile and chordwise variable-fillet law to ``geom``."""
    from .radial_nurbs import evaluate_variable_fillet_law
    from .spec import VariableFilletSpec

    if geom.metadata is None:
        geom.metadata = {}
    c_root_ax = abs(geom.stations[0].chord_m * math.sin(geom.stations[0].phi_rad)) if geom.stations else 0.18 * geom.D_m
    is_cpp = str(geom.kind).lower() == PropulsorKind.CPP.value

    hub_meta = geom.metadata.get("hub") if isinstance(geom.metadata.get("hub"), dict) else {}
    raw_hs = str(
        hub_shape
        or getattr(geom, "hub_shape", None)
        or hub_meta.get("hub_shape")
        or geom.metadata.get("hub_shape")
        or ""
    ).strip().lower()
    raw_cs = str(
        boss_cap_shape
        or getattr(geom, "boss_cap_shape", None)
        or hub_meta.get("boss_cap_shape")
        or geom.metadata.get("boss_cap_shape")
        or ""
    ).strip().lower()
    esd_meta = geom.metadata.get("esd") if isinstance(geom.metadata.get("esd"), dict) else {}
    pbcf_meta = bool(esd_meta.get("pbcf_enabled", False))

    hs_eff = hub.normalize_hub_shape(
        "spherical_barrel_cpp" if (is_cpp and raw_hs in ("", "conical_tapered") and hub_shape is None) else raw_hs,
        "spherical_barrel_cpp" if is_cpp else "conical_tapered",
    )
    if raw_cs in ("", "ogive_dome") and boss_cap_shape is None:
        if pbcf_meta:
            cs_eff = "pbcf_finned"
        elif is_cpp:
            cs_eff = "truncated_vortex_damping"
        else:
            cs_eff = "ogive_dome"
    else:
        cs_eff = hub.normalize_boss_cap_shape(raw_cs, "truncated_vortex_damping" if is_cpp else "ogive_dome")

    use_default_fpp = (not is_cpp) and hs_eff == "conical_tapered" and cs_eff == "ogive_dome"
    use_default_cpp = is_cpp and hs_eff == "spherical_barrel_cpp" and cs_eff == "truncated_vortex_damping"

    if use_default_cpp:
        hp = hub.build_spherical_cpp_hub(geom.D_m, hub_ratio=geom.hub_ratio, spindle=geom.spindle)
    elif use_default_fpp:
        hp = hub.build_monobloc_fpp_hub(geom.D_m, hub_ratio=geom.hub_ratio, root_chord_axial_m=c_root_ax)
    else:
        hp = hub.build_parametric_hub_profile(
            geom.D_m,
            hub_ratio=geom.hub_ratio,
            hub_shape=hs_eff,
            boss_cap_shape=cs_eff,
            root_chord_axial_m=c_root_ax,
            spindle=geom.spindle,
            Z=int(geom.Z),
        )

    geom.hub_shape = hs_eff
    geom.boss_cap_shape = cs_eff
    geom.hub_x_m = hp.x_m.copy()
    geom.hub_r_m = hp.r_m.copy()
    geom.metadata["hub_shape"] = hs_eff
    geom.metadata["boss_cap_shape"] = cs_eff
    geom.metadata["hub"] = {
        "hub_shape": hs_eff,
        "boss_cap_shape": cs_eff,
        "recessed_palm_islands": bool(getattr(hp, "recessed_palm_islands", False)),
        "cap_junction_x_m": getattr(hp, "cap_junction_x_m", None),
    }
    if geom.stations:
        vf_spec = (
            variable_fillet
            if isinstance(variable_fillet, VariableFilletSpec)
            else VariableFilletSpec.from_dict((geom.metadata or {}).get("variable_fillet"))
        )
        if vf_spec.enabled:
            flaw = evaluate_variable_fillet_law(
                np.linspace(0.0, 1.0, 41), geom.stations[0].t_max_m, geom.stations[0].chord_m, vf_spec,
            )
            r1 = float(np.max(flaw["r_mean_m"]))
            r2 = float(np.max(flaw["r2_skirt_m"]))
            geom.root_fillet_r1_m = r1
            geom.root_fillet_r2_m = r2
            geom.metadata["variable_fillet"] = {
                **vf_spec.as_dict(),
                "r_le_mm": round(1000.0 * float(flaw["r_mean_m"][0]), 2),
                "r_mid_suction_mm": round(1000.0 * float(np.max(flaw["r_suction_m"])), 2),
                "r_mid_pressure_mm": round(1000.0 * float(np.max(flaw["r_pressure_m"])), 2),
                "r_te_mm": round(1000.0 * float(flaw["r_mean_m"][-1]), 2),
            }
        else:
            r1, r2 = hub.compound_root_fillet_radii(geom.stations[0].t_max_m, geom.stations[0].chord_m)
            geom.root_fillet_r1_m = r1
            geom.root_fillet_r2_m = r2
        geom.metadata["root_fillet"] = {
            "standard": "Parametric B-Rep Variable Fillet + DNV-CG-0039 Skirt",
            "r1_mm": round(float(geom.root_fillet_r1_m) * 1000.0, 2),
            "r2_mm": round(float(geom.root_fillet_r2_m) * 1000.0, 2),
            "collar_stations": 2,
        }
    return hp


def design_propeller(
    spec_or_dict: Union[BladeDesignSpec, Mapping[str, Any], None] = None,
    *,
    work_dir: Optional[Union[str, Path]] = None,
    wake: Optional[wake_scaling.WakeField3D] = None,
    out_dir: Optional[Union[str, Path]] = None,
    export_cad: bool = True,
    write_dossier: bool = True,
    max_coupled_iters: int = 3,
    bem_thrust_trim: bool = True,
    progress_cb: Optional[Callable[[str], None]] = None,
    solver: Optional[Any] = None,
    rans_driver: Optional[Callable[..., Any]] = None,
    live_mf_config: Optional[Dict[str, Any]] = None,
) -> BladeDesignResult:
    """Execute the full end-to-end first-principles propeller synthesis, certification, CAD & dossier pipeline."""
    if isinstance(spec_or_dict, BladeDesignSpec):
        spec = copy.deepcopy(spec_or_dict)
    else:
        spec = BladeDesignSpec.from_dict(dict(spec_or_dict) if spec_or_dict is not None else None)

    if spec.multifidelity.enabled and spec.multifidelity.hf_mode == "live_fluent" and live_mf_config is None:
        raise ValueError("Live multi-fidelity runs require explicit authorization for this synthesis.")
    spec_entry_snapshot = copy.deepcopy(spec)
    orig_z_spec = spec.Z
    orig_d_spec = spec.D_m
    orig_max_ae_spec = spec.max_expanded_area_ratio
    urn_explicit_spec = bool(
        (isinstance(spec_or_dict, Mapping) and "urn_notation" in spec_or_dict)
        or (isinstance(spec_or_dict, BladeDesignSpec) and str(spec_or_dict.urn_notation or "").strip().upper().replace("-", "_") != "DNV_SILENT_E")
    )
    if not spec.conditions:
        spec.conditions = [OperatingCondition()]
    cond = spec.primary_condition
    orig_shaft_rpm_spec = cond.shaft_rpm
    if (
        spec.D_m is not None
        and float(spec.D_m) < 0.80
        and str(spec.kind).lower() == PropulsorKind.FPP.value
        and not bool(getattr(spec.nozzle, "enabled", False))
        and str(getattr(spec, "section_mode", "") or "").strip().lower() != "bseries_exact"
        and abs(float(spec.surface_roughness_kp_m) - 30.0e-6) < 1.0e-9
    ):
        # ITTC 7.5-02-03-02.1 CNC-machined polished brass open-FPP tow-tank model finish (~2 um)
        spec.surface_roughness_kp_m = 2.0e-6
    warnings: List[str] = []

    arch_tournament_summary: Dict[str, Any] = {}
    if bool(spec.auto_select_architecture):
        arch_tournament_summary = architecture_tournament.run_propulsor_architecture_tournament(
            spec_entry_snapshot, work_dir=work_dir, wake=wake,
        )
        win_patch_init = arch_tournament_summary.get("winner_patch") or {}
        if win_patch_init:
            architecture_tournament.apply_architecture_patch_to_spec(
                spec, win_patch_init, preserve_explicit_z=(orig_z_spec is not None),
            )
            if orig_z_spec is None:
                # Keep Z unlocked so Step 2 lifting-line explorer still evaluates full 3D wake harmonics & shaft resonance
                spec.Z = None
            cond = spec.primary_condition

    # 0a. Universal Realistic Propulsion System Engine (7-Archetype Vessel & Dual-Point MCR/Cruise Classifier)
    stern_counter_z_init: Optional[float] = None
    if work_dir is not None and Path(work_dir).is_dir():
        _sp_init = acoustics.extract_stern_hull_patch_from_work_dir(
            work_dir, spec.disk_center_cfd_m, float(spec.D_m or spec.D_max_m or 5.0),
        )
        if _sp_init and _sp_init.get("hull_points_cfd") is not None and len(_sp_init["hull_points_cfd"]) > 0:
            stern_counter_z_init = float(_sp_init["hull_points_cfd"][0, 2])

    real_env = realistic_systems.build_realistic_propulsion_envelope(
        spec, work_dir=work_dir, stern_counter_z_m=stern_counter_z_init,
    )
    allow_auto_d_cap = bool(
        (spec.D_m is None)
        or (work_dir is not None and Path(work_dir).is_dir())
        or (isinstance(spec_or_dict, Mapping) and "realistic_envelope_mode" in spec_or_dict)
        or isinstance(spec_or_dict, BladeDesignSpec)
        or (real_env["mode"] != "auto")
    )
    if real_env["enforced"]:
        inv_r = real_env["invariants"]
        if spec.hull_LWL_m is None:
            spec.hull_LWL_m = float(inv_r["L_WL_m"])
        if spec.hull_BWL_m is None:
            spec.hull_BWL_m = float(inv_r["B_WL_m"])
        if spec.hull_T_m is None:
            spec.hull_T_m = float(inv_r["T_m"])

        dlaw = real_env["diameter_law"]
        srv_pt = real_env["service_cruise_point"]
        mcr_pt = real_env["mcr_structural_point"]
        stern_d_min_explore: Optional[float] = None
        stern_d_max_explore: Optional[float] = spec.D_max_m
        if allow_auto_d_cap and (orig_d_spec is None or spec.D_m is None or bool(dlaw["diameter_adjusted"])):
            t_ship_dlaw = max(float(spec.hull_T_m or inv_r.get("T_m") or 5.0), 0.10)
            stern_d_min_explore = float(dlaw["D_over_T_min"]) * t_ship_dlaw
            stern_d_max_explore = float(dlaw["D_over_T_max"]) * t_ship_dlaw
            if spec.D_max_m is not None and float(spec.D_max_m) > 0.0:
                stern_d_max_explore = min(stern_d_max_explore, float(spec.D_max_m))
                stern_d_min_explore = min(stern_d_min_explore, stern_d_max_explore)
            if orig_d_spec is not None and not bool(spec.lock_user_diameter):
                old_d_val = spec.D_m
                spec.D_m = float(dlaw["D_applied_m"])
                if old_d_val is not None and abs(float(old_d_val) - float(spec.D_m)) > 1e-3:
                    warnings.append(
                        f"Realistic {real_env['archetype_label']} D/T envelope adjusted diameter from {float(old_d_val):.2f} m "
                        f"(D/T = {float(old_d_val)/max(float(spec.hull_T_m), 0.1):.3f}) to {float(spec.D_m):.2f} m "
                        f"(D/T = {float(dlaw['D_over_T_applied']):.3f})."
                    )
            elif not bool(spec.lock_user_diameter):
                # Keep D_m open across [D_min_m, D_max_m] anchored near D_applied_m so (D, RPM) matching stays consistent
                if bool(srv_pt.get("rpm_auto_matched")) and stern_d_min_explore is not None:
                    stern_d_min_explore = min(
                        max(stern_d_min_explore, 0.96 * float(dlaw["D_applied_m"])),
                        float(stern_d_max_explore or dlaw["D_applied_m"]),
                    )
                spec.D_m = None
                if spec.D_max_m is None:
                    spec.D_max_m = stern_d_max_explore
        else:
            dlaw["D_applied_m"] = round(float(spec.D_m or dlaw["D_applied_m"]), 4)
            dlaw["D_over_T_applied"] = round(float(dlaw["D_applied_m"]) / max(float(spec.hull_T_m or 1.0), 0.05), 4)
            dlaw["diameter_adjusted"] = False

        if allow_auto_d_cap and bool(srv_pt.get("rpm_auto_matched")) and orig_shaft_rpm_spec is not None:
            rpm_new_v = float(srv_pt["rpm_service"])
            vs_kn_0a = float(cond.ship_speed_ms) * 1.9438445
            d_ref_0a = max(float(dlaw["D_applied_m"]), 0.10)
            is_decel33_0a = (
                bool(getattr(spec.nozzle, "enabled", False))
                and "33" in str(getattr(spec.nozzle, "profile", "") or "").lower()
            )
            if vs_kn_0a >= 28.0 and not is_decel33_0a:
                # High-speed pursuit (>= 28 kn): allow up to 52 m/s tip speed so advance ratio J and P_07/D stay in [1.00, 1.38]
                va_hs = max(float(cond.V_A_mean), 1.0)
                b_hs = 1.04 * va_hs / d_ref_0a
                a_hs = 2.15 * max(float(cond.thrust_req_N), 1.0) / max(float(cond.rho) * (d_ref_0a ** 4), 1.0e-6)
                inv_n_hs = (-b_hs + math.sqrt(max(b_hs * b_hs + 4.0 * a_hs * 1.18, 1.0e-9))) / max(2.0 * a_hs, 1.0e-9)
                rpm_tip_hs = 60.0 * 52.0 / (math.pi * d_ref_0a)
                rpm_new_v = float(np.clip(min(60.0 / max(inv_n_hs, 1.0e-4), rpm_tip_hs), 60.0, 2400.0))
            elif is_decel33_0a:
                # Decelerating Pumpjet 33 diffuser slows throat inflow (~0.74 V_A); match rotor RPM to throat advance ratio
                rpm_new_v = float(np.clip(0.76 * rpm_new_v, 45.0, 2400.0))

            if cond.shaft_rpm is not None and float(cond.shaft_rpm) > 0.0:
                rpm_old_v = max(float(cond.shaft_rpm), 1.0)
                if abs(rpm_new_v - rpm_old_v) > 0.25:
                    rpm_scale = rpm_new_v / rpm_old_v
                    for c_it in spec.conditions:
                        if c_it.shaft_rpm is not None and float(c_it.shaft_rpm) > 0.0:
                            c_it.shaft_rpm = float(c_it.shaft_rpm) * rpm_scale
                    if spec.engine.rpm_mcr is not None and float(spec.engine.rpm_mcr) > 0.0:
                        spec.engine.rpm_mcr = float(spec.engine.rpm_mcr) * rpm_scale
                    srv_pt["rpm_service"] = round(rpm_new_v, 2)
                    warnings.append(
                        f"Auto-matched shaft speed from {rpm_old_v:.1f} RPM to {rpm_new_v:.1f} RPM for realistic advance ratio and pitch loading."
                    )

        if spec.Z is None:
            # Preserve Z_candidates across [3..7] (bounded by CPP palm / archetype solidity) for wake-harmonic search
            cand_z_raw = [int(z) for z in (spec.Z_candidates or [3, 4, 5, 6, 7]) if 3 <= int(z) <= 7]
            if str(spec.kind).lower() == PropulsorKind.CPP.value:
                cand_z_filt = [z for z in cand_z_raw if z <= (6 if float(spec.hub_ratio) >= 0.33 else 5)]
                if real_env["archetype"] in ("naval_combatant", "ice_polar_vessel", "subsurface_pumpjet"):
                    cand_z_filt = [z for z in cand_z_filt if z >= 4]
                spec.Z_candidates = cand_z_filt or [int(srv_pt["recommended_Z"])]
            else:
                if real_env["archetype"] in ("subsurface_pumpjet",):
                    cand_z_filt = [z for z in cand_z_raw if z >= 5]
                elif real_env["archetype"] in ("naval_combatant", "ice_polar_vessel"):
                    cand_z_filt = [z for z in cand_z_raw if z >= 4]
                else:
                    cand_z_filt = cand_z_raw
                spec.Z_candidates = cand_z_filt or [3, 4, 5, 6, 7]

        is_submerged_env = (
            real_env.get("archetype") == "subsurface_pumpjet"
            or str(getattr(spec, "hull_topology", "")).lower() in ("submerged", "subsurface", "auv", "submarine")
            or float(cond.shaft_immersion_m) > 1.15 * max(float(spec.hull_T_m or 0.0), 0.10)
        )
        if allow_auto_d_cap and stern_counter_z_init is not None:
            z_rec_s = float(real_env["clearances"]["z_shaft_recommended_m"])
            if abs(z_rec_s - float(spec.disk_center_cfd_m[2])) > 1e-3:
                spec.disk_center_cfd_m[2] = z_rec_s
                for c_it in spec.conditions:
                    if is_submerged_env:
                        c_it.shaft_immersion_m = max(float(c_it.shaft_immersion_m), 0.25, -z_rec_s)
                    else:
                        c_it.shaft_immersion_m = max(0.25, -z_rec_s)

        if allow_auto_d_cap:
            if spec.min_expanded_area_ratio is None:
                spec.min_expanded_area_ratio = float(mcr_pt["ae_a0_target"] if real_env["archetype"] == "naval_combatant" else mcr_pt["ae_a0_min"])
            if spec.max_expanded_area_ratio is None:
                ae_max_env = float(mcr_pt["ae_a0_max"])
                if str(spec.kind).lower() != PropulsorKind.CPP.value and float(cond.ship_speed_ms) * 1.9438445 >= 25.0:
                    ae_max_env = max(ae_max_env, 0.95)
                spec.max_expanded_area_ratio = max(ae_max_env, float(spec.min_expanded_area_ratio or 0.0))
            if spec.toc_outer_floor is None:
                spec.toc_outer_floor = float(mcr_pt["toc_outer_floor"])
            if spec.t_tip_over_D_floor is None:
                spec.t_tip_over_D_floor = float(mcr_pt["t_tip_over_D_floor"])

        ice_raw_0a = str(getattr(spec, "ice_class", "none") or "none").strip()
        if ice_raw_0a.lower() not in ("none", "", "false", "0"):
            ice_up_0a = ice_raw_0a.upper().replace("-", "_").replace(" ", "_")
            ice_cap_0a = 18.0 if ice_up_0a in ("IA_SUPER", "1A_SUPER", "PC1", "PC2", "PC3", "PC4", "PC5") else 20.0
            spec.max_skew_deg = min(float(spec.max_skew_deg), ice_cap_0a, float(srv_pt["skew_max_deg"]))
        elif real_env["archetype"] == "ice_polar_vessel":
            spec.max_skew_deg = min(float(spec.max_skew_deg), float(srv_pt["skew_max_deg"]))
        elif bool(spec.optimize_skew) and allow_auto_d_cap:
            spec.max_skew_deg = float(np.clip(max(float(spec.max_skew_deg), float(srv_pt["skew_min_deg"]) + 2.5), float(srv_pt["skew_min_deg"]), float(srv_pt["skew_max_deg"])))
        if real_env["archetype"] in ("naval_combatant", "naval_opv_survey") and allow_auto_d_cap:
            spec.tip_unloading = max(float(spec.tip_unloading), 0.20)
            if str(spec.kind).lower() == PropulsorKind.CPP.value and not (isinstance(spec_or_dict, Mapping) and "simultaneous_multimode" in dict(spec_or_dict.get("cpp_config") or {})):
                spec.cpp_config.simultaneous_multimode = False
        if allow_auto_d_cap:
            if bool(spec.bollard_mode) or float(cond.ship_speed_ms) < 0.25:
                spec.max_pressure_pulse_kPa = max(float(spec.max_pressure_pulse_kPa), 5.5)
            elif float(cond.ship_speed_ms) * 1.9438445 >= 26.0:
                spec.max_pressure_pulse_kPa = max(min(float(spec.max_pressure_pulse_kPa), 3.8), 3.2)
            elif real_env["archetype"] in ("naval_combatant", "naval_opv_survey") or str(spec.urn_notation or "").strip().upper().replace("-", "_") in ("DNV_SILENT_R", "ICES_209"):
                spec.max_pressure_pulse_kPa = min(float(spec.max_pressure_pulse_kPa), float(srv_pt["max_pressure_pulse_kPa"]))
            else:
                spec.max_pressure_pulse_kPa = min(float(spec.max_pressure_pulse_kPa), max(float(srv_pt["max_pressure_pulse_kPa"]), 2.50))
                if float(srv_pt["max_pressure_pulse_kPa"]) <= 1.90 and bool(spec.optimize_skew) and ice_raw_0a.lower() in ("none", "", "false", "0"):
                    spec.tip_unloading = max(float(spec.tip_unloading), 0.18)

    else:
        stern_d_min_explore = None
        stern_d_max_explore = spec.D_max_m

    p_kw_mcr_scant = float(real_env["mcr_structural_point"]["P_D_mcr_per_shaft_kW"]) if (real_env["enforced"] and allow_auto_d_cap) else 0.0
    rpm_mcr_scant = float(real_env["mcr_structural_point"]["rpm_mcr"]) if (real_env["enforced"] and allow_auto_d_cap) else 0.0
    real_env["mcr_scantlings_enforced"] = bool(real_env["enforced"] and allow_auto_d_cap)
    real_env["urn_explicit_spec"] = bool(urn_explicit_spec)
    real_env["rpm_unlocked"] = bool(orig_shaft_rpm_spec is None and str(spec.engine.mode).lower() == "free_rpm")
    is_manual_strict_env = str(getattr(spec, "realistic_envelope_mode", "") or "").strip().lower() == "manual_strict"

    # 0. Operating Regime Normalization (Transit vs. J=0 Static Bollard Pull vs. Dual-Point Tug/AHTS) & Steerable Nozzle Sync
    if str(spec.kind).lower() == PropulsorKind.CPP.value:
        z_hint_cpp = int(spec.Z or 4)
        if float(spec.hub_ratio) <= 0.215:
            spec.hub_ratio = 0.300 if z_hint_cpp >= 5 else 0.275
        elif z_hint_cpp >= 5 and float(spec.hub_ratio) < 0.295:
            spec.hub_ratio = 0.295

    if str(getattr(spec.rudder, "mode", "none") or "none").strip().lower() == "steerable_nozzle":
        if not bool(spec.nozzle.enabled) or str(spec.nozzle.profile or "none").strip().lower() == "none":
            spec.nozzle.enabled = True
            spec.nozzle.profile = "19A"
        spec.rake_deg = 0.0
        spec.allow_tip_rake = False
        spec.max_skew_deg = min(float(spec.max_skew_deg), 10.0)

    op_regime = str(getattr(spec, "operating_regime", "transit") or "transit").strip().lower()
    if bool(getattr(spec, "bollard_mode", False)) and op_regime == "transit":
        op_regime = "bollard"
    if float(cond.ship_speed_ms) < 0.05 and op_regime == "transit":
        op_regime = "bollard"
    spec.operating_regime = op_regime
    is_bollard_design = op_regime in ("bollard", "dual_point")
    bollard_gross_shaft_N: Optional[float] = None
    bollard_rpm_req: Optional[float] = None
    cpp_transit_cast_bollard = bool(
        is_bollard_design
        and str(spec.kind).lower() == PropulsorKind.CPP.value
        and float(cond.ship_speed_ms) < 0.5
    )
    if is_bollard_design:
        spec.bollard_mode = True
        bollard_rpm_req = float(cond.shaft_rpm or rpm_mcr_scant or 150.0)
        if spec.bollard_pull_req_kN is not None and float(spec.bollard_pull_req_kN) > 0.0:
            n_p_bp = max(int(spec.n_propellers or 1), 1)
            t_bp_ded = float(np.clip(spec.bollard_deduction_t, 0.0, 0.30))
            bollard_gross_shaft_N = (1000.0 * float(spec.bollard_pull_req_kN)) / (n_p_bp * max(1.0 - t_bp_ded, 0.5))
        else:
            bollard_gross_shaft_N = float(cond.thrust_req_N)

        if cpp_transit_cast_bollard:
            # Synthesize the permanent CPP blade casting at its free-running transit operating condition
            # (P_07/D ~ 0.98..1.10), then solve J = 0 static bollard pull via hub-servo negative pitch offset delta_phi < -1 deg!
            tr_pt = dict((real_env or {}).get("transit_design_point") or {})
            cond.ship_speed_ms = float(tr_pt.get("speed_ms") or max(float(getattr(spec, "transit_speed_ms", 6.5) or 6.5), 6.0))
            cond.wake_fraction_eff = float(tr_pt.get("wake_fraction_eff", 0.12 if int(spec.n_propellers) >= 2 else 0.18))
            cond.thrust_deduction = float(tr_pt.get("thrust_deduction", 0.10 if int(spec.n_propellers) >= 2 else 0.15))
            cond.thrust_req_N = float(tr_pt.get("thrust_per_shaft_N") or max(0.28 * bollard_gross_shaft_N, 25_000.0))
            rpm_tr_base = float(tr_pt.get("rpm_transit") or cond.shaft_rpm or 145.0)
            cond.shaft_rpm = rpm_tr_base
        else:
            cond.ship_speed_ms = 0.0
            cond.wake_fraction_eff = 0.0
            cond.thrust_deduction = float(spec.bollard_deduction_t)
            cond.thrust_req_N = float(bollard_gross_shaft_N)

            # Effective self-induced throat/actuator onset velocity into the rotor disk at V_S = 0:
            # In a MARIN 19A/37 Kort nozzle at J = 0, the shroud carries (1 - tau_0) ~ 44-46% of total static thrust
            # and induces forward throat velocity u_noz_0 ~ 0.56 * sqrt(T_tot / (rho * A_0)) into the rotor plane.
            has_duct_bp = bool(spec.nozzle.enabled) and str(spec.nozzle.profile or "none").strip().lower() != "none"
            disk_load_ref = 55_000.0 if has_duct_bp else 40_000.0
            d_est_bp = float(
                spec.D_m
                or spec.D_max_m
                or (0.65 * float(spec.hull_T_m) if (spec.hull_T_m and float(spec.hull_T_m) > 0.1) else math.sqrt(max(4.0 * bollard_gross_shaft_N / (math.pi * disk_load_ref), 0.04)))
            )
            a0_bp = max(0.25 * math.pi * (d_est_bp ** 2), 1.0e-4)
            w_tr_bp = float(np.clip(spec.transit_weight, 0.0, 1.0)) if op_regime == "dual_point" else 0.0
            if has_duct_bp:
                prof_bp = str(spec.nozzle.profile).strip().upper()
                tau_0_bp = 0.535 if prof_bp == "19A" else (0.560 if prof_bp == "37" else 0.65)
                v_jet_0 = math.sqrt(bollard_gross_shaft_N / max(float(cond.rho) * a0_bp, 1.0))
                v_onset_0 = 0.56 * v_jet_0
                if w_tr_bp > 0.0:
                    v_onset_0 += 0.30 * w_tr_bp * max(float(spec.transit_speed_ms) - v_onset_0, 0.0)
                cond.ship_speed_ms = float(v_onset_0)
                cond.thrust_req_N = float(tau_0_bp * bollard_gross_shaft_N)
            else:
                v_sink_0 = 0.55 * math.sqrt(bollard_gross_shaft_N / max(2.0 * float(cond.rho) * a0_bp, 1.0))
                if w_tr_bp > 0.0:
                    v_sink_0 += 0.30 * w_tr_bp * max(float(spec.transit_speed_ms) - v_sink_0, 0.0)
                cond.ship_speed_ms = float(v_sink_0)

    # 1. Resolve twin-screw handedness & load or construct 3D effective ship wake
    is_twin = int(spec.n_propellers) >= 2
    twin_hand_req = str(getattr(spec, "twin_hand", "outward") or "outward").strip().lower()
    if is_twin:
        if twin_hand_req == "inward":
            spec.hand = "left"   # Starboard shaft inward-turning = left-handed; Port = right-handed
        elif twin_hand_req == "outward":
            spec.hand = "right"  # Starboard shaft outward-turning = right-handed; Port = left-handed
        else:
            spec.hand = "right"  # Start on outward-turning, then compare vs inward-turning below
        d_est_y = float(spec.D_m or spec.D_max_m or 3.2)
        if abs(float(spec.disk_center_cfd_m[1])) < 0.55 * d_est_y:
            spec.disk_center_cfd_m = [
                float(spec.disk_center_cfd_m[0]),
                0.85 * d_est_y,
                float(spec.disk_center_cfd_m[2]),
            ]

    cth_est = 8.0 * cond.thrust_req_N / max(math.pi * cond.rho * (cond.V_A_mean ** 2) * ((spec.D_m or 4.0) ** 2), 1e-6)
    if wake is None:
        if work_dir is not None and Path(work_dir).is_dir():
            wake = wake_scaling.load_wake_from_run(
                work_dir,
                hand=spec.hand,
                hub_ratio=spec.hub_ratio,
                n_propellers=spec.n_propellers,
                scale_to_ship=True,
                target_w_eff=cond.wake_fraction_eff,
                thrust_loading_cth=cth_est,
            )
            if abs(float(spec.shaft_inclination_deg)) > 1e-6 or abs(float(spec.shaft_toe_deg)) > 1e-6:
                wake = wake.with_shaft_inclination(spec.shaft_inclination_deg, spec.shaft_toe_deg)
        elif is_twin:
            inc_eff = float(spec.shaft_inclination_deg) if abs(float(spec.shaft_inclination_deg)) > 1e-6 else 3.5
            wake = wake_scaling.WakeField3D.twin_screw_parametric(
                w_mean=cond.wake_fraction_eff,
                hub_ratio=spec.hub_ratio,
                n_radial=max(spec.n_radial, 12),
                hand=spec.hand,
                shaft_inclination_deg=inc_eff,
            )
        else:
            wake = wake_scaling.WakeField3D.single_screw_parametric(
                w_mean=cond.wake_fraction_eff, hub_ratio=spec.hub_ratio, n_radial=max(spec.n_radial, 12), hand=spec.hand,
            )
            if abs(float(spec.shaft_inclination_deg)) > 1e-6 or abs(float(spec.shaft_toe_deg)) > 1e-6:
                wake = wake.with_shaft_inclination(spec.shaft_inclination_deg, spec.shaft_toe_deg)
    elif abs(float(spec.shaft_inclination_deg)) > 1e-6 or abs(float(spec.shaft_toe_deg)) > 1e-6:
        wake = wake.with_shaft_inclination(spec.shaft_inclination_deg, spec.shaft_toe_deg)

    # 2. Direct Variational Lifting-Line Parametric Exploration (when Z, D_m, or free_rpm is open)
    need_explore = (spec.Z is None) or (spec.D_m is None) or (spec.engine.mode == "free_rpm" and cond.shaft_rpm is None)
    explore_out: Dict[str, Any] = {}
    candidates_list: List[Dict[str, Any]] = []
    bseries_bench: Dict[str, Any] = {}
    if need_explore or True:
        # Always run explorer (~0.4 s) so candidate ranking & passive B-series power-saving comparison are populated!
        spec_exp = copy.deepcopy(spec)
        if spec.Z is not None:
            spec_exp.Z_candidates = [int(spec.Z)]
        if cond.shaft_rpm is not None and (orig_shaft_rpm_spec is not None or cpp_transit_cast_bollard):
            spec_exp.engine.mode = "fixed_rpm"
        explore_out = lifting_line.explore_candidates(
            spec_exp,
            wake,
            stern_D_max_m=stern_d_max_explore or spec.D_max_m or spec.D_m,
            stern_D_min_m=stern_d_min_explore,
        )
        candidates_list = explore_out.get("candidates") or []
        bseries_bench = explore_out.get("bseries_reference") or {}
        rec = explore_out.get("recommended")
        if rec is not None:
            if spec.Z is None:
                spec.Z = int(rec["Z"])
            if spec.D_m is None:
                spec.D_m = float(rec["D_m"])
            if cond.shaft_rpm is None or (spec.engine.mode == "free_rpm" and orig_shaft_rpm_spec is None and not cpp_transit_cast_bollard):
                cond.shaft_rpm = float(rec["rpm"])

    Z = int(spec.Z or (5 if not (str(spec.kind).lower() == PropulsorKind.CPP.value) else 4))
    D_m = float(spec.D_m or (real_env["diameter_law"]["D_applied_m"] if real_env.get("enforced") else 4.0))
    rpm = float(spec.engine.design_rpm(cond.shaft_rpm) or cond.shaft_rpm or 115.0)
    cond.shaft_rpm = rpm
    spec.Z = Z
    spec.D_m = D_m
    if real_env.get("enforced"):
        real_env["diameter_law"]["D_applied_m"] = round(float(D_m), 4)
        real_env["diameter_law"]["D_over_T_applied"] = round(float(D_m) / max(float(spec.hull_T_m or 1.0), 0.05), 4)

    if not arch_tournament_summary:
        arch_tournament_summary = architecture_tournament.run_propulsor_architecture_tournament(
            spec_entry_snapshot, work_dir=work_dir, wake=wake,
        )

    # 2a. Practical Naval-Architecture Hull-Envelope, Keel-Grounding & CPP Hub-Palm Guards
    if str(spec.kind).lower() == PropulsorKind.CPP.value and Z >= 5 and float(spec.hub_ratio) < 0.295:
        spec.hub_ratio = 0.295
        warnings.append(
            f"Expanded CPP spherical hub ratio d_h/D to 0.295 so {Z} bolted blade palms fit with safe reversal clearance."
        )

    has_duct = bool(spec.nozzle.enabled) and str(spec.nozzle.profile).lower() != "none"
    r_outer_fac = 0.57 if has_duct else 0.50
    if spec.hull_T_m is not None and float(spec.hull_T_m) > 0.05:
        t_ship = float(spec.hull_T_m)
        is_submerged_hull = (
            real_env.get("archetype") == "subsurface_pumpjet"
            or str(getattr(spec, "hull_topology", "")).lower() in ("submerged", "subsurface", "auv", "submarine")
            or float(cond.shaft_immersion_m) > 1.15 * t_ship
        )
        fn_ship_chk = float(cond.ship_speed_ms) / math.sqrt(9.80665 * max(float(spec.hull_LWL_m or 100.0), 1.0))
        is_naval_below_keel_strut = (
            is_twin
            and (not has_duct)
            and (
                (D_m / max(t_ship, 0.1) >= 0.80)
                or (str(getattr(spec, "realistic_envelope_mode", "") or "").strip().lower() == "naval_combatant")
                or (str(spec.kind).lower() == PropulsorKind.CPP.value and spec.cpp_config.mission_profile == "naval_combatant")
            )
        )
        # Ensure shaft immersion stays physically submerged when diameter D_m was widened relative to an earlier small-D stern line
        if (not is_submerged_hull) and D_m >= 0.80 and float(cond.shaft_immersion_m) < 0.64 * D_m and float(spec.hull_T_m) > 0.68 * D_m:
            h_sub_safe = min(max(0.75 * D_m, float(cond.shaft_immersion_m)), 0.85 * float(spec.hull_T_m))
            spec.disk_center_cfd_m[2] = -float(h_sub_safe)
            for c_it in spec.conditions:
                c_it.shaft_immersion_m = max(float(c_it.shaft_immersion_m), float(h_sub_safe))
        if (not is_naval_below_keel_strut) and (not is_submerged_hull):
            z_keel = -t_ship
            keel_margin = max(0.05 * t_ship, 0.06 * D_m)
            z_shaft = float(spec.disk_center_cfd_m[2])
            if z_shaft - r_outer_fac * D_m < z_keel + keel_margin - 1e-6:
                z_new = min(-0.20 * D_m - r_outer_fac * D_m, z_keel + keel_margin + r_outer_fac * D_m)
                if z_new - r_outer_fac * D_m < z_keel + 0.02 * t_ship and spec.D_m is not None:
                    warnings.append(
                        f"Propeller/nozzle outer tip reaches within {max(0.0, (z_shaft - r_outer_fac * D_m) - z_keel):.2f} m of keel "
                        f"baseline (T = {t_ship:.2f} m); reduce diameter D or raise shaft line for drydock/grounding clearance."
                    )
                else:
                    spec.disk_center_cfd_m[2] = float(z_new)
                    cond.shaft_immersion_m = max(0.25, -float(z_new))

    if is_twin and spec.hull_BWL_m is not None and float(spec.hull_BWL_m) > 0.1:
        bwl = float(spec.hull_BWL_m)
        y_cur = abs(float(spec.disk_center_cfd_m[1]))
        y_min_clear = (0.68 if has_duct else 0.62) * D_m
        y_max_buttock = max(y_min_clear, 0.24 * bwl)
        if y_cur > 0.36 * bwl:
            spec.disk_center_cfd_m[1] = float(y_max_buttock)
            warnings.append(
                f"Clamped twin-screw lateral shaft offset y from ±{y_cur:.2f} m into practical inner-buttock envelope "
                f"±{y_max_buttock:.2f} m (<= 0.24 B_WL) to prevent chine overhang."
            )

    if (not (str(spec.kind).lower() == PropulsorKind.CPP.value)) and (not has_duct) and orig_z_spec in (4, 6):
        hw_chk = wake.fourier_harmonics(max_order=8)
        wa_c = np.asarray(hw_chk["wa_amp"], dtype=float)
        if wa_c.shape[1] >= 5:
            e_ev = float(np.mean(np.hypot(wa_c[:, 1], wa_c[:, 3])))
            e_od = float(np.mean(np.hypot(wa_c[:, 2], wa_c[:, 4])))
            if e_ev > 1.12 * e_od and e_ev > 0.012:
                warnings.append(
                    f"Advisory: Manual even blade count Z = {orig_z_spec} on an FPP in a symmetric stern wake "
                    "excites synchronous 12/6-o'clock thrust/torque pulses; odd Z = 5 (or Z = 3) is recommended unless "
                    "required by shaft torsional resonance or ultra-high blade area."
                )

    # 2b. Twin-Screw Outward-Turning vs Inward-Turning Wake-Swirl Comparison & Auto-Selection
    twin_rotation_eval: Dict[str, Any] = {}
    if is_twin:
        w_out = wake.with_hand("right")
        w_in = wake.with_hand("left")
        ll_out = lifting_line.solve_lifting_line(
            Z=Z, D_m=D_m, rpm=rpm, hub_ratio=spec.hub_ratio, cond=cond, wake=w_out,
            tip_unloading=spec.tip_unloading, k_p_m=spec.surface_roughness_kp_m,
        )
        ll_in = lifting_line.solve_lifting_line(
            Z=Z, D_m=D_m, rpm=rpm, hub_ratio=spec.hub_ratio, cond=cond, wake=w_in,
            tip_unloading=spec.tip_unloading, k_p_m=spec.surface_roughness_kp_m,
        )
        pd_out_tot_kw = 2.0 * float(ll_out.P_D_W) / 1000.0
        pd_in_tot_kw = 2.0 * float(ll_in.P_D_W) / 1000.0
        if twin_hand_req == "auto":
            choose_outward = pd_out_tot_kw <= pd_in_tot_kw
            spec.hand = "right" if choose_outward else "left"
            chosen_sense = "outward" if choose_outward else "inward"
        else:
            chosen_sense = "inward" if spec.hand == "left" else "outward"
        wake = w_out if spec.hand == "right" else w_in
        twin_rotation_eval = {
            "enabled": True,
            "n_propellers": int(spec.n_propellers),
            "requested_twin_hand": twin_hand_req,
            "selected_twin_hand": chosen_sense,
            "starboard_hand": spec.hand,
            "port_hand": "left" if spec.hand == "right" else "right",
            "P_D_outward_total_kW": round(pd_out_tot_kw, 2),
            "P_D_inward_total_kW": round(pd_in_tot_kw, 2),
            "outward_vs_inward_delta_kW": round(pd_in_tot_kw - pd_out_tot_kw, 2),
            "shaft_inclination_deg": round(float(wake.metadata.get("shaft_inclination_deg", spec.shaft_inclination_deg)), 2),
        }

    # 3. Coupled Hydro-Cavitation-Scantling Outer Fixed-Point Loop
    chord_prof: Optional[np.ndarray] = None
    cd_prof: Optional[np.ndarray] = None
    t_floor_xr: Optional[np.ndarray] = None
    t_floor_m: Optional[np.ndarray] = None
    prev_pd07 = -1.0
    converged_loop = False
    iters_done = 0

    ll_sol = None
    geom: Optional[BladeGeometry] = None
    sec_report: Dict[str, Any] = {}
    skew_report: Dict[str, Any] = {}
    vlm_report: Dict[str, Any] = {}
    scantling_report: Dict[str, Any] = {}

    if (
        bool(spec.optimize_skew)
        and D_m >= 0.80
        and (not has_duct)
        and (not is_manual_strict_env)
        and abs(float(spec.shaft_inclination_deg)) >= 2.5
        and float(cond.shaft_immersion_m) <= 1.05 * D_m
    ):
        spec.tip_unloading = max(float(spec.tip_unloading), 0.34)

    for outer in range(1, max(int(max_coupled_iters), 1) + 1):
        iters_done = outer
        ll_sol = lifting_line.solve_lifting_line(
            Z=Z,
            D_m=D_m,
            rpm=rpm,
            hub_ratio=spec.hub_ratio,
            cond=cond,
            wake=wake,
            chord_m_profile=chord_prof,
            cd_profile=cd_prof,
            tip_unloading=spec.tip_unloading,
            k_p_m=spec.surface_roughness_kp_m,
        )
        geom_2d, sec_report = sections.synthesize_blade_geometry(spec, ll_sol, wake, Z=Z, D_m=D_m, rpm=rpm)
        geom_2d.disk_center_cfd_m = list(spec.disk_center_cfd_m)
        geom_2d.spindle = copy.deepcopy(spec.spindle)
        _stamp_propulsor_regime_metadata(geom_2d, spec)
        if spec.min_expanded_area_ratio is not None:
            geom_2d.metadata["min_expanded_area_ratio"] = float(spec.min_expanded_area_ratio)

        # Override fixed template outline from sections.py with exact B-series outline (bseries_exact) or physics C^2 B-spline solver
        st_xr_2d = np.array([float(s.r_over_R) for s in geom_2d.stations], dtype=float)
        is_bseries_exact = str(getattr(spec, "section_mode", "") or "").strip().lower() == "bseries_exact"
        zero_skew_lock = (not bool(spec.optimize_skew)) and (abs(float(spec.max_skew_deg)) < 1.0e-6)
        if is_bseries_exact:
            ae_bs_tgt = float(geom_2d.expanded_area_ratio)
            if spec.min_expanded_area_ratio is not None and spec.max_expanded_area_ratio is not None:
                ae_bs_tgt = 0.5 * (float(spec.min_expanded_area_ratio) + float(spec.max_expanded_area_ratio))
            elif spec.min_expanded_area_ratio is not None:
                ae_bs_tgt = max(ae_bs_tgt, float(spec.min_expanded_area_ratio))
            bs_prof = sections.bseries_radial_outline(st_xr_2d, Z, ae_bs_tgt, D_m)
            for idx_bs, st_bs in enumerate(geom_2d.stations):
                _rebuild_bseries_exact_station(st_bs, float(bs_prof["chord_m"][idx_bs]), float(bs_prof["t_max_m"][idx_bs]), D_m)
        else:
            gamma_2d = np.interp(st_xr_2d, ll_sol.r_over_R, ll_sol.gamma_m2s)
            c_phys_m = lifting_line.estimate_cavitation_chord_profile(
                st_xr_2d,
                Z,
                D_m,
                rpm,
                cond,
                wake,
                gamma_m2s=gamma_2d,
                safety_factor=spec.cavitation_safety_factor,
                max_back_cav_pct=spec.max_back_cavitation_pct,
                spec=spec,
            )
            t_phys_m = (
                lifting_line.structural_thickness_over_D(
                    st_xr_2d,
                    Z,
                    cond.thrust_req_N,
                    D_m,
                    spec.material,
                    rpm=rpm,
                    chord_over_D=c_phys_m / max(D_m, 1.0e-6),
                    hub_ratio=spec.hub_ratio,
                    kind=spec.kind,
                )
                * D_m
            )
            if D_m < 0.65:
                u_2d = np.clip((st_xr_2d - float(spec.hub_ratio)) / max(1.0 - float(spec.hub_ratio), 1.0e-6), 0.0, 1.0)
                toc_mod_2d = 0.172 * ((1.0 - u_2d) ** 1.65) + 0.024
                t_phys_m = np.maximum(t_phys_m, toc_mod_2d * c_phys_m)
            elif is_manual_strict_env and spec.toc_outer_floor is None:
                u_2d = np.clip((st_xr_2d - float(spec.hub_ratio)) / max(1.0 - float(spec.hub_ratio), 1.0e-6), 0.0, 1.0)
                toc_stock_2d = 0.135 * ((1.0 - u_2d) ** 1.75) + 0.052
                t_phys_m = np.maximum(t_phys_m, np.maximum(toc_stock_2d * c_phys_m, 0.0042 * D_m * (1.0 + 0.8 * (1.0 - u_2d))))
            for idx_2d, st_2d in enumerate(geom_2d.stations):
                _scale_station_chord_and_thickness(st_2d, float(c_phys_m[idx_2d]), float(t_phys_m[idx_2d]))

        if str(spec.kind).lower() == PropulsorKind.CPP.value:
            from . import cpp_combinator as _cpp_neck_mod

            geom_2d = _cpp_neck_mod.shape_cpp_root_palm_clearance(geom_2d, spec.cpp_config)
        if (not is_bseries_exact) and (spec.toc_outer_floor is not None or spec.t_tip_over_D_floor is not None):
            realistic_systems.enforce_outer_foil_thickness_floor(
                geom_2d,
                toc_outer_floor=float(spec.toc_outer_floor or 0.0),
                t_tip_over_D_floor=float(spec.t_tip_over_D_floor or 0.0),
            )

        # Enforce structural thickness & root-chord floor from previous scantling check if active
        if t_floor_xr is not None and t_floor_m is not None:
            st_xr_cur = np.array([s.r_over_R for s in geom_2d.stations], dtype=float)
            _enforce_scantlings_with_hydrofoil_toc(geom_2d, np.interp(st_xr_cur, t_floor_xr, t_floor_m))

        # Optimize balanced skew & skew-compensated rake against wake harmonics
        # (On MARIN Ka ducts: swept LE / radial TE balanced skew <= 13.5 deg with zero net axial mid-chord rake x_mid = 0!)
        if zero_skew_lock:
            geom_sk = geom_2d
            base_rk_0 = math.radians(float(spec.rake_deg))
            for st in geom_sk.stations:
                st.skew_deg = 0.0
                st.skew_rad = 0.0
                st.rake_gen_m = (float(st.r_m) - float(geom_sk.r_hub_m)) * math.tan(base_rk_0)
        elif has_duct:
            geom_sk = geom_2d
            sk_tip_ka = float(np.clip(spec.max_skew_deg if spec.optimize_skew else 0.0, 0.0, 13.5))
            xr_ka = np.array([float(s.r_over_R) for s in geom_sk.stations], dtype=float)
            sk_ka_deg = fspline.fspline_balanced_skew_deg(
                xr_ka, hub_ratio=float(geom_sk.hub_ratio), skew_tip_deg=sk_tip_ka, skew_belly_ratio=-0.18,
            )
            for st, sk_d in zip(geom_sk.stations, sk_ka_deg):
                st.skew_deg = float(sk_d)
                st.skew_rad = math.radians(float(sk_d))
                st.rake_gen_m = -float(st.r_m) * float(st.skew_rad) * math.tan(float(st.phi_rad))
        elif spec.optimize_skew and spec.max_skew_deg > 1.0:
            geom_sk, skew_report = skew_opt.optimize_skew_and_rake(
                geom_2d, wake, cond, max_skew_deg=spec.max_skew_deg, base_rake_deg=spec.rake_deg,
            )
            is_ice_sk = str(getattr(spec, "ice_class", "none") or "none").strip().lower() not in ("none", "", "false", "0")
            if real_env.get("enforced") and not is_ice_sk:
                sk_min_env = float((real_env.get("service_cruise_point") or {}).get("skew_min_deg", 0.0))
                if Z >= 6 and float(spec.max_skew_deg) >= 30.0:
                    sk_min_env = max(sk_min_env, 28.5)
                elif real_env.get("archetype") == "naval_combatant" and float(cond.ship_speed_ms) * 1.9438445 <= 25.0:
                    sk_min_env = max(sk_min_env, 29.5)
                sk_min_env = min(sk_min_env, float(spec.max_skew_deg))
                if float(geom_sk.skew_tip_deg) < sk_min_env - 0.25:
                    sk_deg_fl = skew_opt.balanced_skew_distribution(
                        np.array([s.r_over_R for s in geom_sk.stations]), sk_min_env, spec.hub_ratio,
                    )
                    base_rk_fl = math.radians(spec.rake_deg)
                    for idx_fl, st_fl in enumerate(geom_sk.stations):
                        st_fl.skew_deg = float(sk_deg_fl[idx_fl])
                        st_fl.skew_rad = math.radians(float(sk_deg_fl[idx_fl]))
                        st_fl.rake_gen_m = (st_fl.r_m - geom_sk.r_hub_m) * math.tan(base_rk_fl) - st_fl.r_m * st_fl.skew_rad * math.tan(st_fl.phi_rad)
        else:
            geom_sk = geom_2d
            sk_deg = skew_opt.balanced_skew_distribution(
                np.array([s.r_over_R for s in geom_sk.stations]), spec.max_skew_deg, spec.hub_ratio,
            )
            base_rk = math.radians(spec.rake_deg)
            for i, st in enumerate(geom_sk.stations):
                st.skew_deg = float(sk_deg[i])
                st.skew_rad = math.radians(float(sk_deg[i]))
                st.rake_gen_m = (st.r_m - geom_sk.r_hub_m) * math.tan(base_rk) - st.r_m * st.skew_rad * math.tan(st.phi_rad)

        # 3D Greeley-Kerwin VLM + Morgan-Silovic-Denny lifting-surface camber & pitch correction
        st_xr = np.array([s.r_over_R for s in geom_sk.stations], dtype=float)
        u_st_span = np.clip((st_xr - float(spec.hub_ratio)) / max(1.0 - float(spec.hub_ratio), 1e-6), 0.0, 1.0)
        gamma_st = np.interp(st_xr, ll_sol.r_over_R, ll_sol.gamma_m2s)
        _, vlm_report = vlm.align_3d_camber_and_pitch(
            geom_sk, cond, gamma_target_m2s=gamma_st, wake=wake, n_rad=12, n_chord=10, n_iter=2,
        )
        msd = vlm_report["morgan_silovic"]
        vlm_xr = np.asarray(vlm_report["r_over_R"], dtype=float)
        kc_blend = np.clip(
            0.5 * np.interp(st_xr, vlm_xr, np.clip(vlm_report["k_c_vlm"], 0.85, 1.85))
            + 0.5 * np.interp(st_xr, vlm_xr, msd["k_c"]),
            0.95,
            1.75,
        )
        ka_msd = np.interp(st_xr, vlm_xr, msd["k_alpha"])
        kt_msd_rad = np.interp(st_xr, vlm_xr, msd["k_t"]) * np.array([s.t_over_c for s in geom_sk.stations])
        bi_st = np.interp(st_xr, ll_sol.r_over_R, ll_sol.beta_i_rad)
        ai_st = np.array([s.alpha_ideal_rad for s in geom_sk.stations], dtype=float)
        phi_raw_3d = np.clip(bi_st + ka_msd * ai_st + kt_msd_rad, math.radians(5.0), math.radians(76.0))

        # Project 3D pitch onto a smooth C^2 B-spline bounded to realistic marine radial unloading (no root/tip cliffs!)
        pd_raw_3d = (2.0 * math.pi * (0.5 * D_m * st_xr) * np.tan(phi_raw_3d)) / max(D_m, 1e-12)
        pd07_3d = float(np.interp(0.70, st_xr, pd_raw_3d))
        if has_duct:
            pd_fair_3d = pd07_3d * (0.985 + 0.022 * np.sin(math.pi * u_st_span) - 0.012 * (u_st_span ** 2))
        elif is_bseries_exact:
            if Z == 4:
                frac_b4 = np.clip((st_xr - float(spec.hub_ratio)) / max(0.60 - float(spec.hub_ratio), 0.05), 0.0, 1.0)
                pd_fair_3d = np.where(st_xr < 0.60, pd07_3d * (0.80 + 0.20 * frac_b4), pd07_3d)
            else:
                pd_fair_3d = np.full_like(st_xr, pd07_3d)
        else:
            dp_r3 = float(np.clip(pd_raw_3d[0] / max(pd07_3d, 1e-6) - 1.0, -0.13, 0.02))
            if (
                abs(float(spec.shaft_inclination_deg)) >= 2.5
                and float(cond.shaft_immersion_m) <= 1.05 * D_m
                and float(spec.tip_unloading) >= 0.18
                and float(cond.ship_speed_ms) * 1.9438445 <= 25.0
            ):
                dp_t3_lo, dp_t3_hi = -0.285, -0.255
            elif (
                real_env.get("archetype") == "naval_combatant"
                and float(spec.tip_unloading) >= 0.18
                and float(cond.ship_speed_ms) * 1.9438445 <= 25.0
            ):
                dp_t3_lo, dp_t3_hi = -0.215, -0.185
            elif float(spec.tip_unloading) >= 0.18:
                dp_t3_lo, dp_t3_hi = -0.17, -0.115
            else:
                dp_t3_lo = -0.14
                dp_t3_hi = 0.02 if (float(spec.tip_unloading) < 0.08 and not bool(spec.optimize_skew)) else -0.02
            dp_t3 = float(np.clip(pd_raw_3d[-1] / max(pd07_3d, 1e-6) - 1.0, dp_t3_lo, dp_t3_hi))
            pd_fair_3d = fspline.fspline_pitch_distribution(
                st_xr, hub_ratio=float(spec.hub_ratio), pd_07=pd07_3d, dpd_root=dp_r3, dpd_tip=dp_t3,
            )
        phi_3d_arr = np.arctan(pd_fair_3d / np.maximum(math.pi * st_xr, 1e-6))

        # Smooth C^inf tanh camber bounding + spanwise B-spline fairing (eliminates flat 0.065 camber plateaus & kinks!)
        fc_target_arr = np.zeros(len(geom_sk.stations), dtype=float)
        for i, st_i in enumerate(geom_sk.stations):
            fc_try = abs(float(st_i.f_over_c)) * float(kc_blend[i])
            fc_cap = (0.032 - 0.014 * float(u_st_span[i])) if has_duct else (0.036 - 0.018 * (float(u_st_span[i]) ** 1.4))
            fc_target_arr[i] = fc_cap * math.tanh(fc_try / max(fc_cap, 1e-4))
        if len(fc_target_arr) >= 5:
            ctrl_fc = np.interp(np.linspace(0.0, 1.0, 4), u_st_span, fc_target_arr)
            fc_target_arr = np.maximum(fspline.clamped_cubic_bspline(u_st_span, ctrl_fc), 0.008)

        geom_3d = copy.deepcopy(geom_sk)
        for i, st in enumerate(geom_3d.stations):
            if not is_bseries_exact:
                fc_old = max(abs(float(st.f_over_c)), 1e-5)
                kc_i = float(fc_target_arr[i]) / fc_old
                st.y_camber = st.y_camber * kc_i
                st.f_over_c = float(fc_target_arr[i]) * (1.0 if float(st.cl_design) >= 0.0 else -1.0)
                st.camber_max_m = abs(float(st.f_over_c)) * st.chord_m
                xi_arr_3d = np.asarray(st.xi, dtype=float)
                dyc_dx = np.gradient(st.y_camber, np.maximum(xi_arr_3d * st.chord_m, 1e-9))
                cos_th = 1.0 / np.sqrt(1.0 + dyc_dx * dyc_dx)
                sin_th = dyc_dx * cos_th
                max_sh_3d = 0.78 * np.maximum(np.minimum(xi_arr_3d, 1.0 - xi_arr_3d), 0.0) * st.chord_m
                sh_3d = np.clip(st.y_thick * sin_th, -max_sh_3d, +max_sh_3d)
                s_mid = (xi_arr_3d - 0.5) * st.chord_m
                st.s_upper = s_mid - sh_3d
                st.y_upper = st.y_camber + st.y_thick * cos_th
                st.s_lower = s_mid + sh_3d
                st.y_lower = st.y_camber - st.y_thick * cos_th

            phi_3d = float(phi_3d_arr[i])
            x_mid_keep = st.rake_gen_m + st.r_m * st.skew_rad * math.tan(st.phi_rad)
            st.phi_rad = phi_3d
            st.pitch_m = 2.0 * math.pi * st.r_m * math.tan(phi_3d)
            st.pitch_over_D = st.pitch_m / max(D_m, 1e-12)
            st.rake_gen_m = x_mid_keep - st.r_m * st.skew_rad * math.tan(phi_3d)
        _attach_hub_profile(geom_3d)

        # Enforce mandatory DNV + ABS (+ Ice Class) scantlings with dual-sided dead-metal thinning on full-scale rotors
        P_kW_design = max(ll_sol.P_D_W / 1000.0, p_kw_mcr_scant, 1.0e-5)
        rpm_scant_eval = max(float(rpm), rpm_mcr_scant)
        allow_thin_s3 = bool(D_m >= 0.80 and (not is_bseries_exact) and (not is_manual_strict_env))
        geom = geom_3d
        scantling_report = strength.enforce_dnv_scantlings(
            geom,
            P_kW=P_kW_design,
            N_rpm=rpm_scant_eval,
            material=spec.material,
            class_society=spec.class_society,
            ice_class=spec.ice_class,
            include_foundry_allowance=True,
            safety_margin=1.16 if allow_thin_s3 else 1.015,
            allow_thinning=allow_thin_s3,
            toc_outer_floor=float(spec.toc_outer_floor or 0.0),
            t_tip_over_D_floor=float(spec.t_tip_over_D_floor or 0.0),
        )
        t_floor_xr = st_xr.copy()
        t_floor_m = np.array([s.t_max_m for s in geom.stations], dtype=float)

        # Update anti-singing chamfer on outer stations (0.4R .. 1.0R)
        for st in geom.stations:
            vr_loc = math.hypot(cond.V_A_mean, 2.0 * math.pi * (rpm / 60.0) * st.r_m)
            re_loc = vr_loc * st.chord_m / max(cond.nu, 1e-9)
            chamf = acoustics.anti_singing_chamfer(st, re_loc, vr_loc)
            st.anti_singing_chamfer_m = float(chamf.get("chamfer_length_m") or 0.0)

        pd07_cur = geom.pitch_07_over_D

        # Feed updated station chords & viscous drag back to lifting line
        chord_prof = np.interp(ll_sol.r_over_R, st_xr, [s.chord_m for s in geom.stations])
        cd_prof = np.interp(ll_sol.r_over_R, st_xr, [s.cd_viscous for s in geom.stations])

        pd07_tol = 5.0e-2 if bool(spec.optimize_parametric) else 5.0e-4
        if outer >= 2 and abs(pd07_cur - prev_pd07) < pd07_tol and scantling_report["scantlings_passed"]:
            converged_loop = True
            break
        prev_pd07 = pd07_cur
    else:
        converged_loop = bool(scantling_report.get("scantlings_passed", True))

    assert geom is not None and ll_sol is not None

    # 4. 3D Internal-Dirichlet Morino Surface-Panel BEM Steady Verification & Exact Thrust Calibration
    bem_sol = bem3d.solve_steady_bem3d(
        geom, cond, wake=wake, n_rad=12, n_chord_half=14, include_hub=True,
        pressure_kutta_iters=2, roughness_kp_m=spec.surface_roughness_kp_m,
    )
    if bem_thrust_trim and cond.thrust_req_N > 0:
        n_rps = rpm / 60.0
        kt_target = cond.thrust_req_N / max(cond.rho * (n_rps ** 2) * (D_m ** 4), 1e-12)
        base_geom = copy.deepcopy(geom)

        def _eval_trim(total_dphi_rad: float):
            g_try = copy.deepcopy(base_geom)
            if abs(total_dphi_rad) > 1e-12:
                _apply_uniform_pitch_trim(g_try, total_dphi_rad)
            s_try = bem3d.solve_steady_bem3d(
                g_try, cond, wake=wake, n_rad=12, n_chord_half=14, include_hub=True,
                pressure_kutta_iters=2, roughness_kp_m=spec.surface_roughness_kp_m,
            )
            return g_try, s_try, float(s_try.KT - kt_target)

        x_cur = 0.0
        f_cur = float(bem_sol.KT - kt_target)
        best_err = abs(f_cur) / max(kt_target, 1e-9)
        best_geom = copy.deepcopy(geom)
        best_bem = bem_sol

        lo_pt: Optional[tuple[float, float]] = (x_cur, f_cur) if f_cur < 0.0 else None
        hi_pt: Optional[tuple[float, float]] = (x_cur, f_cur) if f_cur > 0.0 else None
        x_prev, f_prev = x_cur, f_cur

        for _trim_it in range(6):
            if best_err <= 0.006:
                break
            if lo_pt is not None and hi_pt is not None:
                # Bracketed Regula-Falsi / Bisection hybrid (guaranteed monotone superlinear convergence)
                x_lo, f_lo = lo_pt
                x_hi, f_hi = hi_pt
                w_rf = -f_lo / max(f_hi - f_lo, 1e-12)
                x_rf = x_lo + w_rf * (x_hi - x_lo)
                x_mid = 0.5 * (x_lo + x_hi)
                x_next = 0.72 * x_rf + 0.28 * x_mid
            elif _trim_it == 0:
                # Analytical cascade lift-slope initial step (~2.4 rad^-1 for multi-blade marine rotors)
                slope0 = 1.6 + 0.22 * float(Z) * float(geom.expanded_area_ratio)
                x_next = float(np.clip(-f_cur / slope0, math.radians(-5.0), math.radians(+5.0)))
            else:
                dx = x_cur - x_prev
                raw_slope = (f_cur - f_prev) / dx if abs(dx) > 1e-6 else 2.2
                slope = float(np.clip(raw_slope, 0.75, 5.50)) if raw_slope > 0.3 else 2.2
                step = float(np.clip(-f_cur / slope, math.radians(-4.0), math.radians(+4.0)))
                x_next = float(np.clip(x_cur + step, math.radians(-12.0), math.radians(+12.0)))

            x_prev, f_prev = x_cur, f_cur
            g_try, s_try, f_try = _eval_trim(x_next)
            x_cur, f_cur = x_next, f_try
            if f_cur < 0.0:
                if lo_pt is None or x_cur > lo_pt[0]:
                    lo_pt = (x_cur, f_cur)
            else:
                if hi_pt is None or x_cur < hi_pt[0]:
                    hi_pt = (x_cur, f_cur)

            cur_err = abs(f_cur) / max(kt_target, 1e-9)
            if cur_err < best_err:
                best_err = cur_err
                best_geom = g_try
                best_bem = s_try

        geom = best_geom
        bem_sol = best_bem

    # 4b. Optional Optimization: Multi-Fidelity Co-Kriging, Zero-Failure pymoo (NSGA-II/NSGA-III/AGEMOEA), OR Parametric F-Spline
    from . import cavitation_urn, cpp_combinator, implicit_fidget, multifidelity, nozzle_esd, pymoo_opt, radial_nurbs, rans_bem_coupling

    baseline_geom_000 = copy.deepcopy(geom)
    _attach_hub_profile(baseline_geom_000, spec.variable_fillet)
    parametric_opt_summary: Dict[str, Any] = {}
    mf_summary: Dict[str, Any] = {}
    opt_raw: Optional[Dict[str, Any]] = None
    pymoo_alg = str(getattr(spec, "pymoo_algorithm", "none") or "none").strip().lower()

    if bool(spec.multifidelity.enabled):
        geom, mf_summary = multifidelity.run_multifidelity_bem_rans_optimization(
            baseline_geom_000,
            spec,
            wake,
            mf_spec=spec.multifidelity,
            live_mf_config=live_mf_config,
            out_dir=Path(out_dir) if out_dir is not None else None,
            progress_cb=progress_cb,
        )
        spec.Z = int(geom.Z)
        spec.D_m = float(geom.D_m)
        Z = int(geom.Z)
        D_m = float(geom.D_m)
        bem_sol = bem3d.solve_steady_bem3d(
            geom, cond, wake=wake, n_rad=12, n_chord_half=14, include_hub=True,
            pressure_kutta_iters=2, roughness_kp_m=spec.surface_roughness_kp_m,
        )
        p_kw_mf = _bounded_scantling_power_kw(bem_sol, cond, p_kw_mcr_scant, ll_sol)
        scantling_report = strength.evaluate_geometry_scantlings(
            geom, P_kW=p_kw_mf, N_rpm=rpm, material=spec.material,
            class_society=spec.class_society, ice_class=spec.ice_class, include_foundry_allowance=True,
        )
        converged_loop = bool(scantling_report.get("scantlings_passed", True))
    elif pymoo_alg not in ("none", "", "false"):
        cond_pym = copy.deepcopy(cond)
        if bool(spec.nozzle.enabled) and str(spec.nozzle.profile).strip().upper() in ("19A", "37"):
            cond_pym.thrust_req_N = 0.74 * float(cond.thrust_req_N)
        pop_sz = max(int(spec.sobol_samples), 12)
        n_gen_pym = max(min(int(spec.tsearch_iters), 12), 3)
        opt_raw = pymoo_opt.run_pymoo_zero_failure_optimization(
            baseline_geom_000,
            spec,
            cond_pym,
            wake,
            algorithm_name=pymoo_alg,
            pop_size=pop_sz,
            n_gen=n_gen_pym,
            baseline_bem_sol=bem_sol if cond_pym.thrust_req_N == cond.thrust_req_N else None,
            progress_cb=progress_cb,
        )
        geom = opt_raw["best_geometry"]
        bem_sol = opt_raw["best_bem_solution"]
        rpm = float(opt_raw["best_params"]["rpm"])
        cond.shaft_rpm = rpm
        spec.Z = int(geom.Z)
        spec.D_m = float(geom.D_m)
        Z = int(geom.Z)
        D_m = float(geom.D_m)
        p_kw_pym = _bounded_scantling_power_kw(bem_sol, cond, p_kw_mcr_scant, ll_sol)
        scantling_report = strength.evaluate_geometry_scantlings(
            geom, P_kW=p_kw_pym, N_rpm=rpm, material=spec.material,
            class_society=spec.class_society, ice_class=spec.ice_class, include_foundry_allowance=True,
        )
        converged_loop = bool(scantling_report.get("scantlings_passed", True))
        parametric_opt_summary = {
            k: v for k, v in opt_raw.items()
            if k not in ("best_geometry", "best_bem_solution", "best_unsteady_bem")
        }
    elif bool(spec.optimize_parametric):
        spec_opt = copy.deepcopy(spec)
        spec_opt.Z = orig_z_spec
        cond_opt = copy.deepcopy(cond)
        if bool(spec.nozzle.enabled) and str(spec.nozzle.profile).strip().upper() in ("19A", "37"):
            # Accelerating Kort 19A/37 shroud carries ~26-30% of total thrust; size rotor for its physical share
            cond_opt.thrust_req_N = 0.74 * float(cond.thrust_req_N)
            spec_opt.max_skew_deg = min(float(spec_opt.max_skew_deg), 12.0)
        opt_raw = optimizer.run_parametric_optimization(
            baseline_geom_000,
            spec_opt,
            cond_opt,
            wake,
            baseline_bem_sol=bem_sol if cond_opt.thrust_req_N == cond.thrust_req_N else None,
            n_sobol=int(spec.sobol_samples),
            n_tsearch=int(spec.tsearch_iters),
            allow_tip_rake=bool(spec.allow_tip_rake) and not bool(spec.nozzle.enabled),
            progress_cb=progress_cb,
        )
        geom = opt_raw["best_geometry"]
        bem_sol = opt_raw["best_bem_solution"]
        rpm = float(opt_raw["best_params"]["rpm"])
        cond.shaft_rpm = rpm
        spec.Z = int(geom.Z)
        spec.D_m = float(geom.D_m)
        Z = int(geom.Z)
        D_m = float(geom.D_m)
        p_kw_bem = _bounded_scantling_power_kw(bem_sol, cond, p_kw_mcr_scant, ll_sol)
        scantling_report = strength.evaluate_geometry_scantlings(
            geom,
            P_kW=p_kw_bem,
            N_rpm=rpm,
            material=spec.material,
            class_society=spec.class_society,
            ice_class=spec.ice_class,
            include_foundry_allowance=True,
        )
        if not scantling_report["scantlings_passed"]:
            t_req_arr = np.asarray(scantling_report["t_min_class_m"], dtype=float) * 1.015
            _enforce_scantlings_with_hydrofoil_toc(geom, t_req_arr)
            for i_s, st_s in enumerate(geom.stations):
                if st_s.t_max_m < t_req_arr[i_s]:
                    _scale_station_chord_and_thickness(st_s, st_s.chord_m, float(t_req_arr[i_s]))
            scantling_report = strength.evaluate_geometry_scantlings(
                geom, P_kW=p_kw_bem, N_rpm=rpm, material=spec.material,
                class_society=spec.class_society, ice_class=spec.ice_class, include_foundry_allowance=True,
            )
        converged_loop = bool(scantling_report.get("scantlings_passed", True))
        parametric_opt_summary = {
            k: v for k, v in opt_raw.items()
            if k not in ("best_geometry", "best_bem_solution", "best_unsteady_bem")
        }

    # 4c. Appended Propulsors: Energy-Saving Devices (PBCF / Pre-Swirl Stator) & Coupled Kort Nozzle (19A / 37 / 33)
    nozzle_esd_summary: Dict[str, Any] = {}
    if bool(spec.esd.pbcf_enabled or spec.esd.pss_enabled):
        wake_esd, esd_rep = nozzle_esd.evaluate_energy_saving_devices(geom, cond, spec.esd, wake)
        wake = wake_esd
        nozzle_esd_summary["esd"] = {
            "enabled": True,
            "pbcf_enabled": bool(spec.esd.pbcf_enabled),
            "pss_enabled": bool(spec.esd.pss_enabled),
            **esd_rep,
        }
        bem_sol = bem3d.solve_steady_bem3d(
            geom, cond, wake=wake, n_rad=12, n_chord_half=14, include_hub=True,
            pressure_kutta_iters=2, roughness_kp_m=spec.surface_roughness_kp_m,
        )

    if bool(spec.nozzle.enabled) and str(spec.nozzle.profile).lower() != "none":
        geom = nozzle_esd.adapt_blade_to_kaplan_duct(geom, spec.nozzle)
        _apply_rounded_kaplan_planform(geom, spec)
        _attach_hub_profile(geom)
        cond_duct_eval = copy.deepcopy(cond)
        if is_bollard_design and (not cpp_transit_cast_bollard) and bollard_gross_shaft_N is not None:
            cond_duct_eval.ship_speed_ms = 0.0
            cond_duct_eval.thrust_req_N = float(bollard_gross_shaft_N)
        if spec.engine.mode == "free_rpm" and orig_shaft_rpm_spec is None and not cpp_transit_cast_bollard:
            cond_noz = dataclasses.replace(cond_duct_eval, shaft_rpm=None)
            noz_rep = nozzle_esd.solve_ducted_propeller_system(geom, cond_noz, spec.nozzle, wake=wake)
            rpm = float(noz_rep["rpm"])
            cond.shaft_rpm = rpm
        else:
            noz_rep = nozzle_esd.solve_ducted_propeller_system(geom, cond_duct_eval, spec.nozzle, wake=wake)
            t_req_noz = max(float(cond_duct_eval.thrust_req_N), 1.0)
            for _nt in range(7):
                err_n = (float(noz_rep["T_total_N"]) - t_req_noz) / t_req_noz
                if abs(err_n) <= 0.008:
                    break
                dphi_n = float(np.clip(-0.18 * err_n, math.radians(-5.0), math.radians(+6.0)))
                _apply_uniform_pitch_trim(geom, dphi_n)
                noz_rep = nozzle_esd.solve_ducted_propeller_system(geom, cond_duct_eval, spec.nozzle, wake=wake)
            _attach_hub_profile(geom)
        nozzle_esd_summary["nozzle"] = {"enabled": True, **noz_rep}
        bem_sol = bem3d.solve_steady_bem3d(
            geom, cond, wake=wake, n_rad=12, n_chord_half=14, include_hub=True,
            pressure_kutta_iters=2, roughness_kp_m=spec.surface_roughness_kp_m,
        )

    # 4d. Controllable-Pitch Propeller (CPP): Simultaneous Multi-Mode Blade & Combinator Optimization
    cpp_mm_rep: Dict[str, Any] = {}
    cpp_comb_rep: Dict[str, Any] = {}
    def _retrim_geom_to_treq_bem(g_target: BladeGeometry, max_it: int = 5) -> bem3d.SteadyBEMSolution:
        sol_t = bem3d.solve_steady_bem3d(
            g_target, cond, wake=wake, n_rad=12, n_chord_half=14, include_hub=True,
            pressure_kutta_iters=2, roughness_kp_m=spec.surface_roughness_kp_m,
            wake_alignment_model=spec.wake_alignment_model,
        )
        if not bem_thrust_trim or float(cond.thrust_req_N) <= 0.0:
            return sol_t
        t_req_t = float(cond.thrust_req_N)
        n_rps_t = max(float(cond.shaft_rpm or rpm) / 60.0, 1e-4)
        denom_kt_t = max(float(cond.rho) * (n_rps_t ** 2) * (float(g_target.D_m) ** 4), 1e-12)
        kt_req_t = t_req_t / denom_kt_t
        slope_kt = 1.6 + 0.22 * float(g_target.Z) * float(g_target.expanded_area_ratio)
        prev_dphi, prev_f = 0.0, float(sol_t.KT) - kt_req_t
        cur_dphi = 0.0
        best_g_snap = copy.deepcopy(g_target)
        best_sol_t = sol_t
        best_err_t = abs(float(sol_t.KT) - kt_req_t) / max(kt_req_t, 1e-9)
        for _it_t in range(max_it):
            f_now = float(sol_t.KT) - kt_req_t
            if abs(f_now) / max(kt_req_t, 1e-9) <= 0.006:
                break
            if _it_t == 0:
                step_dphi = float(np.clip(-f_now / max(slope_kt, 0.8), math.radians(-5.0), math.radians(5.0)))
            else:
                dd = cur_dphi - prev_dphi
                sl = (f_now - prev_f) / dd if abs(dd) > 1e-5 else slope_kt
                sl = float(np.clip(sl, 0.65, 6.0)) if sl > 0.25 else slope_kt
                step_dphi = float(np.clip(-f_now / sl, math.radians(-4.5), math.radians(4.5)))
            prev_dphi, prev_f = cur_dphi, f_now
            cur_dphi += step_dphi
            _apply_uniform_pitch_trim(g_target, step_dphi)
            if not (0.30 <= float(g_target.pitch_07_over_D) <= 2.15):
                g_target.stations = copy.deepcopy(best_g_snap.stations)
                sol_t = best_sol_t
                break
            sol_try_t = bem3d.solve_steady_bem3d(
                g_target, cond, wake=wake, n_rad=12, n_chord_half=14, include_hub=True,
                pressure_kutta_iters=2, roughness_kp_m=spec.surface_roughness_kp_m,
                wake_alignment_model=spec.wake_alignment_model,
            )
            err_try_t = abs(float(sol_try_t.KT) - kt_req_t) / max(kt_req_t, 1e-9)
            p_try_kw = float(sol_try_t.Q_Nm * sol_try_t.omega_rad_s) / 1000.0
            va_chk = max(float(cond.V_A_mean), 2.5)
            p_max_phys = max(3.5 * p_kw_mcr_scant, 6.0 * max(t_req_t, 1.0) * va_chk / 1000.0, 50.0)
            if (not math.isfinite(p_try_kw)) or p_try_kw > p_max_phys or p_try_kw <= 0.0:
                g_target.stations = copy.deepcopy(best_g_snap.stations)
                sol_t = best_sol_t
                break
            sol_t = sol_try_t
            if err_try_t < best_err_t:
                best_err_t = err_try_t
                best_sol_t = sol_try_t
                best_g_snap = copy.deepcopy(g_target)
        g_target.stations = copy.deepcopy(best_g_snap.stations)
        return best_sol_t

    is_cpp = str(spec.kind).lower() == PropulsorKind.CPP.value
    _stamp_propulsor_regime_metadata(geom, spec)
    if spec.min_expanded_area_ratio is not None:
        geom.metadata["min_expanded_area_ratio"] = float(spec.min_expanded_area_ratio)
    if spec.toc_outer_floor is not None or spec.t_tip_over_D_floor is not None:
        realistic_systems.enforce_outer_foil_thickness_floor(
            geom,
            toc_outer_floor=float(spec.toc_outer_floor or 0.0),
            t_tip_over_D_floor=float(spec.t_tip_over_D_floor or 0.0),
        )
    if is_cpp:
        geom = cpp_combinator.shape_cpp_root_palm_clearance(geom, spec.cpp_config)
        if spec.toc_outer_floor is not None or spec.t_tip_over_D_floor is not None:
            realistic_systems.enforce_outer_foil_thickness_floor(
                geom,
                toc_outer_floor=float(spec.toc_outer_floor or 0.0),
                t_tip_over_D_floor=float(spec.t_tip_over_D_floor or 0.0),
            )
        _attach_hub_profile(geom)
        if bool(spec.cpp_config.simultaneous_multimode):
            geom, cpp_mm_rep = cpp_combinator.optimize_cpp_multimode_blade(geom, spec, wake)
            if spec.min_expanded_area_ratio is not None:
                geom.metadata["min_expanded_area_ratio"] = float(spec.min_expanded_area_ratio)
            geom = cpp_combinator.shape_cpp_root_palm_clearance(geom, spec.cpp_config)
            _attach_hub_profile(geom)
            bem_sol = _retrim_geom_to_treq_bem(geom, max_it=5)
            p_kw_cpp = _bounded_scantling_power_kw(bem_sol, cond, p_kw_mcr_scant, ll_sol)
            rpm_cpp_sc = max(float(rpm), rpm_mcr_scant)
            scantling_report = strength.evaluate_geometry_scantlings(
                geom, P_kW=p_kw_cpp, N_rpm=rpm_cpp_sc, material=spec.material,
                class_society=spec.class_society, ice_class=spec.ice_class, include_foundry_allowance=True,
            )
            if not scantling_report["scantlings_passed"]:
                t_req_cpp = np.asarray(scantling_report["t_min_class_m"], dtype=float) * 1.015
                _enforce_scantlings_with_hydrofoil_toc(geom, t_req_cpp)
                geom = cpp_combinator.shape_cpp_root_palm_clearance(geom, spec.cpp_config)
                bem_sol = _retrim_geom_to_treq_bem(geom, max_it=3)
                p_kw_cpp = _bounded_scantling_power_kw(bem_sol, cond, p_kw_mcr_scant, ll_sol)
                scantling_report = strength.evaluate_geometry_scantlings(
                    geom, P_kW=p_kw_cpp, N_rpm=rpm_cpp_sc, material=spec.material,
                    class_society=spec.class_society, ice_class=spec.ice_class, include_foundry_allowance=True,
                )
            cpp_comb_rep = cpp_combinator.optimize_cpp_combinator_curve(
                geom, spec.conditions, spec.engine, spec.cpp_config, wake=wake,
            )
            converged_loop = bool(scantling_report.get("scantlings_passed", True))
        elif bool(spec.cpp_config.optimize_combinator) or True:
            p_kw_cpp0 = _bounded_scantling_power_kw(bem_sol, cond, p_kw_mcr_scant, ll_sol)
            rpm_cpp_sc0 = max(float(rpm), rpm_mcr_scant)
            scantling_report = strength.evaluate_geometry_scantlings(
                geom, P_kW=p_kw_cpp0, N_rpm=rpm_cpp_sc0, material=spec.material,
                class_society=spec.class_society, ice_class=spec.ice_class, include_foundry_allowance=True,
            )
            if not scantling_report["scantlings_passed"]:
                t_req_cpp0 = np.asarray(scantling_report["t_min_class_m"], dtype=float) * 1.015
                _enforce_scantlings_with_hydrofoil_toc(geom, t_req_cpp0)
                if spec.min_expanded_area_ratio is not None:
                    geom.metadata["min_expanded_area_ratio"] = float(spec.min_expanded_area_ratio)
                geom = cpp_combinator.shape_cpp_root_palm_clearance(geom, spec.cpp_config)
                if not strength.evaluate_geometry_scantlings(
                    geom, P_kW=p_kw_cpp0, N_rpm=rpm_cpp_sc0, material=spec.material,
                    class_society=spec.class_society, ice_class=spec.ice_class, include_foundry_allowance=True,
                )["scantlings_passed"]:
                    t_req_dir0 = np.asarray(scantling_report["t_min_class_m"], dtype=float) * 1.01
                    for i_st, st_o in enumerate(geom.stations):
                        if st_o.t_max_m < t_req_dir0[i_st]:
                            _scale_station_chord_and_thickness(st_o, st_o.chord_m, float(t_req_dir0[i_st]))
                scantling_report = strength.evaluate_geometry_scantlings(
                    geom, P_kW=p_kw_cpp0, N_rpm=rpm_cpp_sc0, material=spec.material,
                    class_society=spec.class_society, ice_class=spec.ice_class, include_foundry_allowance=True,
                )
            bem_sol = _retrim_geom_to_treq_bem(geom, max_it=4)
            cpp_comb_rep = cpp_combinator.optimize_cpp_combinator_curve(
                geom, spec.conditions, spec.engine, spec.cpp_config, wake=wake,
            )
            converged_loop = bool(scantling_report.get("scantlings_passed", True))

    # 4e. Optional Two-Way Iterative RANS–BEM Self-Propulsion & Effective-Wake Body-Force Coupling
    rans_bem_summary: Dict[str, Any] = {}
    if bool(spec.enable_rans_bem_coupling):
        rb_raw = rans_bem_coupling.run_two_way_rans_bem_coupling(
            geom,
            cond,
            wake,
            n_propellers=int(spec.n_propellers),
            max_iters=max(int(spec.rans_bem_coupling_iters), 2),
            solver=solver,
            rans_driver=rans_driver,
            max_harmonic_m=int(geom.Z),
            retrim_pitch_to_thrust=bool(bem_thrust_trim and spec.engine.mode != "free_rpm"),
        )
        if rb_raw.get("trimmed_geometry") is not None:
            geom = rb_raw["trimmed_geometry"]
        wake = rb_raw["effective_wake"]
        rpm = float(rb_raw["rpm"])
        cond.shaft_rpm = rpm
        cond.eta_R = float(rb_raw["eta_R"])
        cond.wake_fraction_eff = float(rb_raw["w_T"])
        cond.thrust_deduction = float(rb_raw["t"])
        fluent_bf_exprs = rans_bem_coupling.build_fluent_3d_body_force_expressions(
            rb_raw["body_force_field"], geom, twin_mirror=is_twin,
        )
        rans_bem_summary = {
            "enabled": True,
            "converged": bool(rb_raw["converged"]),
            "iterations": int(rb_raw["iterations"]),
            "rpm": round(float(rb_raw["rpm"]), 3),
            "T_BEM_N": float(rb_raw["T_BEM_N"]),
            "Q_BEM_Nm": float(rb_raw["Q_BEM_Nm"]),
            "P_D_W": float(rb_raw["P_D_W"]),
            "R_T_bare_N": float(rb_raw["R_T_bare_N"]),
            "R_T_sp_N": float(rb_raw["R_T_sp_N"]),
            "thrust_balance_rel": float(rb_raw["thrust_balance_rel"]),
            "KT_behind": float(rb_raw["KT_behind"]),
            "KQ_behind": float(rb_raw["KQ_behind"]),
            "J_behind": float(rb_raw["J_behind"]),
            "J_T": float(rb_raw["J_T"]),
            "w_nominal_mean": float(rb_raw["w_nominal_mean"]),
            "w_eff_volumetric_mean": float(rb_raw["w_eff_volumetric_mean"]),
            "w_T": float(rb_raw["w_T"]),
            "t": float(rb_raw["t"]),
            "eta_R": float(rb_raw["eta_R"]),
            "eta_0": float(rb_raw["eta_0"]),
            "eta_H": float(rb_raw["eta_H"]),
            "eta_D": float(rb_raw["eta_D"]),
            "fluent_expressions": fluent_bf_exprs,
            "harmonics_subtracted_max_m": int(rb_raw.get("harmonics_subtracted_max_m", geom.Z)),
            "coupling_driver_mode": str(rb_raw.get("coupling_driver_mode", "analytical_beveridge_huang_groves")),
            "delta_phi_trim_deg": float(rb_raw.get("delta_phi_trim_deg", 0.0)),
            "history": rb_raw["history"],
        }
        bem_sol = bem3d.solve_steady_bem3d(
            geom, cond, wake=wake, n_rad=12, n_chord_half=14, include_hub=True,
            pressure_kutta_iters=2, roughness_kp_m=spec.surface_roughness_kp_m,
            wake_alignment_model=spec.wake_alignment_model,
        )

    # 4f. Closed-Loop Non-Linear Sheet-Cavity Erosion (ERI), Tip-Vortex (CIS) & URN Auto-Mitigation
    cav_urn_summary: Dict[str, Any] = {}
    if bool(spec.enable_nonlinear_cavity_urn):
        # For a ducted propeller, the rotor carries tau_duct = T_rotor / T_total of the total thrust; an accelerating
        # MARIN 19A/37 shroud speeds up throat inflow, whereas a decelerating Pumpjet 33 diffuser slows throat inflow
        # (u_throat ~ 0.74 * V_A) and recovers Bernoulli static pressure +0.5 * rho * (V_A^2 - u_throat^2) at the blades!
        cond_cav = copy.deepcopy(cond)
        wake_cav = wake
        if has_duct and "nozzle" in nozzle_esd_summary:
            noz_d = nozzle_esd_summary["nozzle"]
            prof_cav = str(getattr(spec.nozzle, "profile", "19A") or "19A").strip().lower()
            is_decel_33 = any(t in prof_cav for t in ("33", "pumpjet", "decel"))
            tau_noz = float(np.clip(noz_d.get("tau_thrust_ratio", 0.88 if is_decel_33 else 0.78), 0.52, 1.08))
            cond_cav.thrust_req_N = float(cond.thrust_req_N) * tau_noz
            ux_noz_arr = noz_d.get("u_x_nozzle_disk")
            va_base_noz = 0.0 if (is_bollard_design and not cpp_transit_cast_bollard) else float(cond.V_A_mean)
            if is_decel_33 and not (is_bollard_design and not cpp_transit_cast_bollard) and va_base_noz > 0.2:
                du_decel = float(np.mean(ux_noz_arr)) if (ux_noz_arr is not None and len(ux_noz_arr) > 0) else (-0.26 * va_base_noz)
                v_throat_eff = float(np.clip(va_base_noz + min(du_decel, -0.18 * va_base_noz), 0.65 * va_base_noz, 0.85 * va_base_noz))
                dp_bernoulli = 0.5 * float(cond.rho) * max(va_base_noz ** 2 - v_throat_eff ** 2, 0.0)
                cond_cav.wake_fraction_eff = 0.0
                cond_cav.ship_speed_ms = v_throat_eff
                cond_cav.p_atm = float(cond.p_atm) + dp_bernoulli
                # Upstream stator/diffuser equalizes circumferential wake harmonics entering the rotor throat
                wm_a, wm_t, wm_r = wake.circumferential_mean()
                wake_cav = wake_scaling.WakeField3D(
                    r_over_R=wake.r_over_R.copy(),
                    theta_rad=wake.theta_rad.copy(),
                    w_a=0.55 * wm_a[:, None] + 0.45 * wake.w_a,
                    w_t=0.55 * wm_t[:, None] + 0.45 * wake.w_t,
                    w_r=0.55 * wm_r[:, None] + 0.45 * wake.w_r,
                    hub_ratio=wake.hub_ratio,
                    hand=wake.hand,
                    source=f"{wake.source}_pumpjet33_throat",
                )
            elif ux_noz_arr is not None and len(ux_noz_arr) > 0:
                v_throat_eff = va_base_noz + max(float(np.mean(ux_noz_arr)), 0.0)
                if v_throat_eff > float(cond_cav.V_A_mean):
                    cond_cav.wake_fraction_eff = 0.0
                    cond_cav.ship_speed_ms = float(v_throat_eff)

        is_fast_direct_eval = (
            not bool(spec.optimize_parametric)
            and pymoo_alg in ("none", "", "false")
            and not bool(spec.multifidelity.enabled)
            and not bool(export_cad)
        )
        cav_urn_summary = cavitation_urn.evaluate_cavitation_urn_bundle(
            geom,
            cond_cav,
            wake=wake_cav,
            notation=spec.urn_notation,
            n_propellers=int(spec.n_propellers),
            pbcf_enabled=bool(spec.esd.pbcf_enabled),
            acoustic_propagator=spec.acoustic_propagator,
            n_rad=9 if is_fast_direct_eval else 10,
            n_chord_half=12 if is_fast_direct_eval else 14,
            n_azimuth=12 if is_fast_direct_eval else 24,
            max_cavity_iters=2 if is_fast_direct_eval else 4,
        )
        allow_rpm_mitig = (
            str(spec.engine.mode).lower() == "free_rpm"
            and (orig_shaft_rpm_spec is None)
            and (not cpp_transit_cast_bollard)
            and (not bool(spec.enable_rans_bem_coupling))
        )
        is_silent_r_req = str(spec.urn_notation or "").strip().upper().replace("-", "_") in ("DNV_SILENT_R", "ICES_209")
        eri_base = float((cav_urn_summary.get("erosion") or {}).get("erosion_risk_index", 0.0))
        urn_ok_base = bool((cav_urn_summary.get("urn") or {}).get("compliant", True))
        is_naval_silent = (
            (real_env.get("archetype") in ("naval_combatant", "naval_opv_survey") and bool(real_env.get("mcr_scantlings_enforced", False)))
            or str(getattr(spec.cpp_config, "mission_profile", "")).strip().lower() == "naval_combatant"
            or is_silent_r_req
            or bool(urn_explicit_spec)
        )
        eri_lim_mit = float(getattr(spec, "max_eri_limit", 0.72) or 0.72)
        if float(cond.ship_speed_ms) * 1.9438445 >= 27.0 and eri_lim_mit <= 0.75:
            eri_lim_mit = 0.95
        cis_base_kn = float(((cav_urn_summary.get("tip_vortex_cis") or {}).get("cis_tip_vortex_kn")) or 99.0)
        is_bseries_cav = str(getattr(spec, "section_mode", "") or "").strip().lower() == "bseries_exact"
        allow_fixed_rpm_geom_mitig = (
            (not is_bseries_cav)
            and (float(geom.D_m) >= 0.65)
            and (
                (orig_shaft_rpm_spec is None and str(spec.engine.mode).lower() == "free_rpm")
                or eri_base >= eri_lim_mit
                or (is_naval_silent and (not urn_ok_base or (real_env.get("archetype") == "naval_combatant" and cis_base_kn < 20.0)))
            )
        )
        if bool(getattr(spec, "auto_mitigate_cavitation_urn", True)) and allow_fixed_rpm_geom_mitig:
            geom_mit, bem_mit, cav_urn_mit, mitig_rep = cavitation_urn.mitigate_cavitation_erosion_and_urn(
                geom,
                spec,
                cond_cav,
                wake=wake_cav,
                bem_sol=bem_sol,
                baseline_bundle=cav_urn_summary,
                target_eri=eri_lim_mit,
                require_urn_compliance=bool(allow_rpm_mitig or is_naval_silent),
                allow_rpm_shift=allow_rpm_mitig,
                max_iters=6,
                progress_cb=progress_cb,
            )
            cav_urn_summary = cav_urn_mit
            if mitig_rep.get("improved"):
                geom = geom_mit
                _stamp_propulsor_regime_metadata(geom, spec)
                bem_sol = bem_mit
                if cond_cav.shaft_rpm:
                    cond.shaft_rpm = float(cond_cav.shaft_rpm)
                rpm = float(cond.shaft_rpm or rpm)
                if is_cpp:
                    if spec.min_expanded_area_ratio is not None:
                        geom.metadata["min_expanded_area_ratio"] = float(spec.min_expanded_area_ratio)
                    # Enforce CPP palm & zero-pitch reversal clearance BEFORE final BEM, cavitation, acoustics, and FEM!
                    geom = cpp_combinator.shape_cpp_root_palm_clearance(geom, spec.cpp_config)
                    if spec.toc_outer_floor is not None or spec.t_tip_over_D_floor is not None:
                        realistic_systems.enforce_outer_foil_thickness_floor(
                            geom,
                            toc_outer_floor=float(spec.toc_outer_floor or 0.0),
                            t_tip_over_D_floor=float(spec.t_tip_over_D_floor or 0.0),
                        )
                    _attach_hub_profile(geom, spec.variable_fillet)
                    bem_sol = _retrim_geom_to_treq_bem(geom, max_it=4)
                    cpp_comb_rep = cpp_combinator.optimize_cpp_combinator_curve(
                        geom, spec.conditions, spec.engine, spec.cpp_config, wake=wake,
                    )
                    cav_urn_summary = cavitation_urn.evaluate_cavitation_urn_bundle(
                        geom, cond_cav, wake=wake_cav, notation=spec.urn_notation,
                        n_propellers=int(spec.n_propellers), pbcf_enabled=bool(spec.esd.pbcf_enabled),
                        acoustic_propagator=spec.acoustic_propagator,
                        n_rad=9 if is_fast_direct_eval else 10, n_chord_half=12 if is_fast_direct_eval else 14,
                        n_azimuth=12 if is_fast_direct_eval else 24, max_cavity_iters=2 if is_fast_direct_eval else 4,
                    )
                    cav_urn_summary["mitigation"] = mitig_rep
                elif spec.toc_outer_floor is not None or spec.t_tip_over_D_floor is not None:
                    realistic_systems.enforce_outer_foil_thickness_floor(
                        geom,
                        toc_outer_floor=float(spec.toc_outer_floor or 0.0),
                        t_tip_over_D_floor=float(spec.t_tip_over_D_floor or 0.0),
                    )
                if has_duct:
                    geom = nozzle_esd.adapt_blade_to_kaplan_duct(geom, spec.nozzle)
                    _apply_rounded_kaplan_planform(geom, spec)
                    _attach_hub_profile(geom)
                    noz_rep_m = nozzle_esd.solve_ducted_propeller_system(geom, cond, spec.nozzle, wake=wake)
                    nozzle_esd_summary["nozzle"] = {"enabled": True, **noz_rep_m}
                p_kw_mit = _bounded_scantling_power_kw(bem_sol, cond, p_kw_mcr_scant, ll_sol)
                rpm_mit_sc = max(float(rpm), rpm_mcr_scant)
                scantling_report = strength.evaluate_geometry_scantlings(
                    geom,
                    P_kW=p_kw_mit,
                    N_rpm=rpm_mit_sc,
                    material=spec.material,
                    class_society=spec.class_society,
                    ice_class=spec.ice_class,
                    include_foundry_allowance=True,
                )
                if not scantling_report["scantlings_passed"]:
                    t_req_m2 = np.asarray(scantling_report["t_min_class_m"], dtype=float) * 1.012
                    for i_sm, st_sm in enumerate(geom.stations):
                        if st_sm.t_max_m < t_req_m2[i_sm]:
                            _scale_station_chord_and_thickness(st_sm, st_sm.chord_m, float(t_req_m2[i_sm]))
                    scantling_report = strength.evaluate_geometry_scantlings(
                        geom, P_kW=p_kw_mit, N_rpm=rpm_mit_sc, material=spec.material,
                        class_society=spec.class_society, ice_class=spec.ice_class, include_foundry_allowance=True,
                    )
                converged_loop = bool(scantling_report.get("scantlings_passed", True))
                opt_raw_invalidated = True
                mitig_improved = True
            else:
                opt_raw_invalidated = False
                mitig_improved = False
        else:
            opt_raw_invalidated = False
            mitig_improved = False
    else:
        opt_raw_invalidated = False
        mitig_improved = False

    sha_pre_4g = design_checks.compute_geometry_immutable_sha256(geom)

    # 4g. Causal Pre-BEM Geometry Finalization, Dual-Sided Scantling Sizing, Exact Thrust Retrim & Cryptographic Freeze
    is_bseries_final = str(getattr(spec, "section_mode", "") or "").strip().lower() == "bseries_exact"
    is_slow_slender_bulker = bool(
        real_env.get("archetype") == "merchant_slow_full"
        and int(geom.Z) <= 4
        and float(cond.ship_speed_ms) * 1.9438445 <= 15.2
    )
    ae_cap_final = spec.max_expanded_area_ratio
    if ae_cap_final is not None and mitig_improved and orig_max_ae_spec is None and (not is_slow_slender_bulker):
        if float(ae_cap_final) < 0.85:
            ae_cap_final = max(float(ae_cap_final), min(1.02, 0.210 * float(geom.Z)))
    if (
        (not is_bseries_final)
        and (not is_cpp)
        and ae_cap_final is not None
        and float(geom.expanded_area_ratio) > float(ae_cap_final) * 1.003
    ):
        ae_scale_cap = float(ae_cap_final) / max(float(geom.expanded_area_ratio), 1.0e-6)
        for st_ae in geom.stations:
            c_cap_i = float(st_ae.chord_m) * ae_scale_cap
            t_cap_i = float(st_ae.t_max_m) * math.sqrt(1.0 / max(ae_scale_cap, 0.25)) if float(st_ae.t_over_c) > 0.19 else float(st_ae.t_max_m)
            _scale_station_chord_and_thickness(st_ae, c_cap_i, t_cap_i)
    allow_thin_final = bool(
        float(geom.D_m) >= 0.80
        and (not is_bseries_final)
        and (not is_manual_strict_env)
    )
    p_kw_fair_gov = _bounded_scantling_power_kw(bem_sol, cond, p_kw_mcr_scant, ll_sol)
    rpm_fair_gov = max(float(rpm), rpm_mcr_scant)
    toc_floor_4g = float(spec.toc_outer_floor or 0.0)

    scantling_report = strength.enforce_dnv_scantlings(
        geom,
        P_kW=p_kw_fair_gov,
        N_rpm=rpm_fair_gov,
        material=spec.material,
        class_society=spec.class_society,
        ice_class=spec.ice_class,
        include_foundry_allowance=True,
        safety_margin=1.16 if allow_thin_final else 1.015,
        allow_thinning=allow_thin_final,
        toc_outer_floor=toc_floor_4g,
        t_tip_over_D_floor=float(spec.t_tip_over_D_floor or 0.0),
    )

    if is_cpp:
        if spec.min_expanded_area_ratio is not None:
            geom.metadata["min_expanded_area_ratio"] = float(spec.min_expanded_area_ratio)
        geom = cpp_combinator.shape_cpp_root_palm_clearance(geom, spec.cpp_config)

    if has_duct:
        _apply_rounded_kaplan_planform(geom, spec)

    if (not is_bseries_final) and (toc_floor_4g > 0.0 or spec.t_tip_over_D_floor is not None):
        realistic_systems.enforce_outer_foil_thickness_floor(
            geom,
            toc_outer_floor=toc_floor_4g,
            t_tip_over_D_floor=float(spec.t_tip_over_D_floor or 0.0),
        )

    _enforce_universal_hydrofoil_fairness(
        geom, spec, P_kW_scant=p_kw_fair_gov, N_rpm_scant=rpm_fair_gov,
    )

    if (not is_cpp) and (not has_duct) and (not getattr(spec, "parametric_overrides", None)):
        _ae_now_4g = float(geom.expanded_area_ratio)
        _ae_lo_4g = float(spec.min_expanded_area_ratio) if spec.min_expanded_area_ratio is not None else None
        _ae_hi_4g = float(spec.max_expanded_area_ratio) if spec.max_expanded_area_ratio is not None else None
        _ae_tgt_4g = _ae_now_4g
        if _ae_lo_4g is not None and _ae_now_4g < _ae_lo_4g * 0.998:
            _ae_tgt_4g = _ae_lo_4g
        elif _ae_hi_4g is not None and _ae_now_4g > _ae_hi_4g * 1.002 and float(geom.D_m) < 0.80:
            _ae_tgt_4g = _ae_hi_4g
        if abs(_ae_tgt_4g - _ae_now_4g) > 1.0e-4 and _ae_now_4g > 1.0e-6:
            _cs_4g = _ae_tgt_4g / _ae_now_4g
            _t_iso_fl_4g = (0.00295 if float(geom.D_m) >= 0.80 else 0.0016) * float(geom.D_m)
            for _st_4g in geom.stations:
                _cn_4g = float(_st_4g.chord_m) * _cs_4g
                if _cs_4g > 1.0 and float(geom.D_m) < 0.80:
                    # Preserve exact section modulus W = c * t^2 on model-scale rotors so form drag stays calibrated
                    _tn_4g = max(float(_st_4g.t_max_m) / math.sqrt(_cs_4g), _t_iso_fl_4g)
                elif _cs_4g < 1.0 and float(_st_4g.t_over_c) > 0.19:
                    _tn_4g = float(_st_4g.t_max_m) * math.sqrt(1.0 / max(_cs_4g, 0.25))
                else:
                    _tn_4g = float(_st_4g.t_max_m)
                _scale_station_chord_and_thickness(_st_4g, _cn_4g, _tn_4g)
            for _im4 in range(len(geom.stations) - 2, -1, -1):
                if geom.stations[_im4].t_max_m <= geom.stations[_im4 + 1].t_max_m * 1.0065:
                    _scale_station_chord_and_thickness(
                        geom.stations[_im4],
                        float(geom.stations[_im4].chord_m),
                        float(geom.stations[_im4 + 1].t_max_m) * 1.0066,
                    )
            geom.metadata["universal_fairness"] = fspline.evaluate_fspline_geometry_fairness(
                geom, kaplan_duct=has_duct, ice_class=str(getattr(spec, "ice_class", "none") or "none"),
            )

    # Pre-freeze 7-curve parametric override reconstruction or Kappel / endplate tip-rake deflection
    _eff_tip_rake_d = float(getattr(spec, "tip_rake_over_D", 0.0) or 0.0)
    _eff_tip_rake_start = float(getattr(spec, "tip_rake_start_r", 0.82) or 0.82)
    _eff_tip_rake_exp = float(getattr(spec, "tip_rake_exponent", 3.2) or 3.2)
    _eff_rake_deg = float(getattr(spec, "rake_deg", 0.0) or 0.0)
    if getattr(spec, "parametric_overrides", None):
        _base_cset = parametric_curves.fit_parametric_curve_set_from_geometry(geom, spec=spec)
        _merged_cset = parametric_curves.merge_parametric_overrides(_base_cset, spec.parametric_overrides)
        _eff_tip_rake_d = float(_merged_cset.rake_kappel.tip_rake_over_D)
        _eff_tip_rake_start = float(_merged_cset.rake_kappel.tip_rake_start_r)
        _eff_tip_rake_exp = float(_merged_cset.rake_kappel.tip_rake_exponent)
        _eff_rake_deg = float(_merged_cset.rake_kappel.rake_deg)
        geom = parametric_curves.build_geometry_from_parametric_curves(
            _merged_cset, spec, cond, wake=wake, reference_geom=geom,
        )
        spec.max_skew_deg = max(float(spec.max_skew_deg), abs(float(_merged_cset.skew.skew_tip_deg)))
        if is_cpp:
            if spec.min_expanded_area_ratio is not None:
                geom.metadata["min_expanded_area_ratio"] = float(spec.min_expanded_area_ratio)
            geom = cpp_combinator.shape_cpp_root_palm_clearance(geom, spec.cpp_config)
        if has_duct:
            _apply_rounded_kaplan_planform(geom, spec)
        if (not is_bseries_final) and (toc_floor_4g > 0.0 or spec.t_tip_over_D_floor is not None):
            realistic_systems.enforce_outer_foil_thickness_floor(
                geom,
                toc_outer_floor=toc_floor_4g,
                t_tip_over_D_floor=float(spec.t_tip_over_D_floor or 0.0),
            )
        _enforce_universal_hydrofoil_fairness(
            geom, spec, P_kW_scant=p_kw_fair_gov, N_rpm_scant=rpm_fair_gov,
        )
    elif (not has_duct) and abs(_eff_tip_rake_d) > 1.0e-7:
        parametric_curves.apply_kappel_tip_rake_to_geometry(
            geom,
            tip_rake_over_D=_eff_tip_rake_d,
            tip_rake_start_r=_eff_tip_rake_start,
            tip_rake_exponent=_eff_tip_rake_exp,
            base_rake_deg=_eff_rake_deg,
            adapt_tip_pitch=True,
        )

    # Final pre-freeze pitch-to-thrust calibration (<= 0.8% equilibrium error) so ZERO post-BEM geometry mutation ever occurs
    if has_duct:
        cond_duct_f = copy.deepcopy(cond)
        if is_bollard_design and (not cpp_transit_cast_bollard) and bollard_gross_shaft_N is not None:
            cond_duct_f.ship_speed_ms = 0.0
            cond_duct_f.thrust_req_N = float(bollard_gross_shaft_N)
        if spec.engine.mode == "free_rpm" and orig_shaft_rpm_spec is None and not cpp_transit_cast_bollard:
            noz_rep_f = nozzle_esd.solve_ducted_propeller_system(
                geom, dataclasses.replace(cond_duct_f, shaft_rpm=None), spec.nozzle, wake=wake,
            )
            rpm = float(noz_rep_f["rpm"])
            cond.shaft_rpm = rpm
        else:
            noz_rep_f = nozzle_esd.solve_ducted_propeller_system(geom, cond_duct_f, spec.nozzle, wake=wake)
            t_req_nf = max(float(cond_duct_f.thrust_req_N), 1.0)
            prev_dp_n, prev_err_n = 0.0, (float(noz_rep_f["T_total_N"]) - t_req_nf) / t_req_nf
            cur_dp_n = 0.0
            for _ntf in range(7):
                err_nf = (float(noz_rep_f["T_total_N"]) - t_req_nf) / t_req_nf
                if abs(err_nf) <= 0.008:
                    break
                if _ntf == 0:
                    step_dp_n = float(np.clip(-0.18 * err_nf, math.radians(-4.0), math.radians(+4.0)))
                else:
                    dd_n = cur_dp_n - prev_dp_n
                    sl_n = (err_nf - prev_err_n) / dd_n if abs(dd_n) > 1.0e-5 else 5.0
                    sl_n = float(np.clip(sl_n, 1.2, 14.0)) if sl_n > 0.3 else 5.0
                    step_dp_n = float(np.clip(-err_nf / sl_n, math.radians(-3.5), math.radians(+3.5)))
                prev_dp_n, prev_err_n = cur_dp_n, err_nf
                cur_dp_n += step_dp_n
                _apply_uniform_pitch_trim(geom, step_dp_n)
                noz_rep_f = nozzle_esd.solve_ducted_propeller_system(geom, cond_duct_f, spec.nozzle, wake=wake)
        nozzle_esd_summary["nozzle"] = {"enabled": True, **noz_rep_f}
    else:
        bem_sol = _retrim_geom_to_treq_bem(geom, max_it=5)

    # Re-lock tip pitch ratio >= 0.684 in case negative pitch trim steepened relative tip unloading
    pd07_post = max(float(geom.pitch_07_over_D), 0.20)
    if float(geom.stations[-1].pitch_over_D) / pd07_post < 0.684:
        _enforce_universal_hydrofoil_fairness(geom, spec, P_kW_scant=p_kw_fair_gov, N_rpm_scant=rpm_fair_gov)
        if not has_duct:
            bem_sol = _retrim_geom_to_treq_bem(geom, max_it=2)

    for st_f in geom.stations:
        vr_loc_f = math.hypot(cond.V_A_mean, 2.0 * math.pi * (float(rpm) / 60.0) * float(st_f.r_m))
        re_loc_f = vr_loc_f * float(st_f.chord_m) / max(float(cond.nu), 1.0e-9)
        chamf_f = acoustics.anti_singing_chamfer(st_f, re_loc_f, vr_loc_f)
        st_f.anti_singing_chamfer_m = float(chamf_f.get("chamfer_length_m") or 0.0)
        _enforce_iso484_trailing_edge_floor(st_f, float(geom.D_m))

    geom.metadata["material"] = str(spec.material)
    geom.metadata["rpm_design"] = round(float(rpm), 4)
    if cpp_transit_cast_bollard:
        geom.metadata["transit_thrust_req_N"] = round(float(cond.thrust_req_N), 2)
    if (not has_duct) and abs(_eff_tip_rake_d) > 1.0e-7:
        parametric_curves.apply_kappel_tip_rake_to_geometry(
            geom,
            tip_rake_over_D=_eff_tip_rake_d,
            tip_rake_start_r=_eff_tip_rake_start,
            tip_rake_exponent=_eff_tip_rake_exp,
            base_rake_deg=_eff_rake_deg,
        )
    _stamp_propulsor_regime_metadata(geom, spec)
    _attach_hub_profile(geom, spec.variable_fillet)
    geom.metadata["parametric_curves"] = parametric_curves.extract_parametric_curves_from_geometry(geom, spec=spec)
    _pj_stator_meta = parametric_curves.build_pumpjet_stator_metadata(geom, spec=spec)
    geom.metadata["pumpjet_stator"] = _pj_stator_meta
    if _pj_stator_meta.get("enabled"):
        nozzle_esd_summary["pumpjet_stator"] = _pj_stator_meta

    # CRYPTOGRAPHIC GEOMETRY FREEZE — Zero mutations to `geom` permitted beyond this point!
    frozen_sha256 = design_checks.compute_geometry_immutable_sha256(geom)
    geom.metadata["post_bem_immutable_sha256"] = frozen_sha256
    opt_raw_invalidated = True

    # Final Read-Only Steady 3D BEM, Duct Coupling, Scantling Audit, CPP Combinator & Cavitation/URN Verification
    bem_sol = bem3d.solve_steady_bem3d(
        geom, cond, wake=wake, n_rad=12, n_chord_half=14, include_hub=True,
        pressure_kutta_iters=2, roughness_kp_m=spec.surface_roughness_kp_m,
        wake_alignment_model=spec.wake_alignment_model,
    )
    if has_duct:
        cond_duct_ro = copy.deepcopy(cond)
        if is_bollard_design and (not cpp_transit_cast_bollard) and bollard_gross_shaft_N is not None:
            cond_duct_ro.ship_speed_ms = 0.0
            cond_duct_ro.thrust_req_N = float(bollard_gross_shaft_N)
        noz_rep_ro = nozzle_esd.solve_ducted_propeller_system(copy.deepcopy(geom), cond_duct_ro, spec.nozzle, wake=wake)
        nozzle_esd_summary["nozzle"] = {"enabled": True, **noz_rep_ro}

    p_kw_fair_gov = _bounded_scantling_power_kw(bem_sol, cond, p_kw_mcr_scant, ll_sol)
    rpm_fair_gov = max(float(rpm), rpm_mcr_scant)
    scantling_report = strength.evaluate_geometry_scantlings(
        geom,
        P_kW=p_kw_fair_gov,
        N_rpm=rpm_fair_gov,
        material=spec.material,
        class_society=spec.class_society,
        ice_class=spec.ice_class,
        include_foundry_allowance=True,
    )
    converged_loop = bool(scantling_report.get("scantlings_passed", False))

    if is_cpp:
        cpp_comb_rep = cpp_combinator.optimize_cpp_combinator_curve(
            copy.deepcopy(geom), spec.conditions, spec.engine, spec.cpp_config, wake=wake,
        )

    if spec.enable_nonlinear_cavity_urn and (
        not (cav_urn_summary.get("sheet_cavity_bem") or {}).get("converged") or frozen_sha256 != sha_pre_4g
    ):
        _fast_cav_ro = (
            not bool(spec.optimize_parametric)
            and pymoo_alg in ("none", "", "false")
            and not bool(spec.multifidelity.enabled)
            and not bool(export_cad)
        )
        cav_urn_ro = cavitation_urn.evaluate_cavitation_urn_bundle(
            geom,
            cond_cav,
            wake=wake_cav,
            notation=spec.urn_notation,
            n_propellers=int(spec.n_propellers),
            pbcf_enabled=bool(spec.esd.pbcf_enabled),
            acoustic_propagator=spec.acoustic_propagator,
            n_rad=9 if _fast_cav_ro else 10,
            n_chord_half=12 if _fast_cav_ro else 14,
            n_azimuth=12 if _fast_cav_ro else 24,
            max_cavity_iters=12,
        )
        if "mitigation" in cav_urn_summary:
            cav_urn_ro["mitigation"] = cav_urn_summary["mitigation"]
        cav_urn_summary = cav_urn_ro

    # Refresh passive Wageningen B-series baseline at final class/cavitation-compliant AE/A0 & thrust so power delta is 1:1
    if bseries_bench.get("available"):
        pd_bem_w = float(bem_sol.Q_Nm) * float(bem_sol.omega_rad_s)
        bseries_bench = lifting_line._passive_bseries_benchmark(
            {
                "Z": geom.Z,
                "AE_A0": geom.expanded_area_ratio,
                "D_m": geom.D_m,
                "eta_D": float(bem_sol.eta_0) * (1.0 - float(cond.thrust_deduction)) / max(1.0 - wake.volumetric_mean_wa(), 1e-6) * float(cond.eta_R),
                "P_D_total_W": pd_bem_w * float(spec.n_propellers) / max(float(cond.eta_R), 1e-6),
            },
            cond,
            int(spec.n_propellers),
            geom.D_m,
            rpm if spec.engine.mode != "free_rpm" else None,
        )

    # Open-water curve across J (always anchored at J = 0.0 static bollard point!)
    j_max_est = max(1.15 * geom.pitch_07_over_D, bem_sol.J + 0.25)
    j_grid = np.linspace(0.0, j_max_est, 12)
    ow_ll = lifting_line.evaluate_off_design_curve(geom, cond, j_grid)
    # Extract physical interior hydrofoil suction peak Cp per radial strip (excluding TE wake-cut corner cells
    # and applying Lighthill nose-radius regularization at the LE cell so 3D viewport contours stay physical)
    cp_b = np.asarray(bem_sol.cp_blade, dtype=float)
    nw_b = cp_b.shape[1]
    nch_b = nw_b // 2
    j_b = np.arange(nw_b, dtype=float)
    xi_b = 0.5 * (1.0 - np.cos(math.pi * np.abs(j_b + 0.5 - float(nch_b)) / max(float(nch_b), 1.0)))
    toc_strips = np.interp(bem_sol.r_over_R, [s.r_over_R for s in geom.stations], [s.t_over_c for s in geom.stations])
    r_le_b = np.maximum(0.85 * (toc_strips ** 2), 0.004)[:, None]
    lh_b = xi_b[None, :] / (xi_b[None, :] + 0.5 * r_le_b)
    cp_reg_b = cp_b * lh_b
    cp_interior = cp_reg_b[:, 2:-2] if nw_b > 6 else cp_reg_b
    cp_min_strips = np.min(cp_interior, axis=1).copy()
    if len(cp_min_strips) >= 3:
        cp_min_strips[-1] = max(float(cp_min_strips[-1]), 1.15 * float(cp_min_strips[-2]))
    st_xr_final = np.array([s.r_over_R for s in geom.stations], dtype=float)
    cp_min_stations = np.interp(st_xr_final, bem_sol.r_over_R, cp_min_strips)

    bem_steady_dict = {
        "cp_min_raw": float(np.min(cp_b)),
        "cp_min_radial_raw": np.min(cp_b, axis=1),
        "max_kutta_cp_mismatch": float(np.max(np.abs(bem_sol.kutta_residual_cp))),
        "n_rad": bem_sol.mesh.n_rad,
        "n_chord_half": bem_sol.mesh.n_chord_half,
        "J": float(bem_sol.J),
        "T_N": float(bem_sol.T_N),
        "Q_Nm": float(bem_sol.Q_Nm),
        "P_D_W": float(bem_sol.omega_rad_s * bem_sol.Q_Nm),
        "KT": float(bem_sol.KT),
        "KQ": float(bem_sol.KQ),
        "KQ10": float(bem_sol.KQ10),
        "eta_0": float(bem_sol.eta_0),
        "Q_spindle_hydro_Nm": float(bem_sol.Q_spindle_hydro_Nm),
        "r_over_R": bem_sol.r_over_R,
        "dT_dr_Nm": bem_sol.dT_dr_Nm,
        "dQ_dr_N": bem_sol.dQ_dr_N,
        "cl_radial": bem_sol.cl_radial,
        "cp_min_radial": cp_min_stations,
        "open_water_curve": ow_ll,
    }
    nz_coupled = nozzle_esd_summary.get("nozzle") or {}
    if nz_coupled.get("enabled"):
        j_nz = float(nz_coupled.get("J", bem_sol.J))
        kt_tot_nz = float(nz_coupled.get("KT_total", bem_sol.KT))
        kt_rot_nz = float(nz_coupled.get("KT_rotor", bem_sol.KT))
        kt_shroud_nz = float(nz_coupled.get("KT_nozzle", 0.0))
        kq_nz = float(nz_coupled.get("KQ", bem_sol.KQ))
        pd_nz = float(nz_coupled.get("P_D_W", bem_sol.omega_rad_s * bem_sol.Q_Nm))
        eta0_nz = float(nz_coupled.get("eta_0_ducted", nz_coupled.get("eta_0", bem_sol.eta_0)))
        if isinstance(ow_ll, dict) and ow_ll.get("J") is not None and ow_ll.get("KT") is not None:
            j_ow = np.asarray(ow_ll["J"], dtype=float)
            kt_ow = np.asarray(ow_ll["KT"], dtype=float)
            kq_ow = np.asarray(ow_ll["KQ"], dtype=float)
            # Couple annular nozzle thrust K_Tn(J) smoothly across J so Hull VOF & Open-Water plots reflect total ducted thrust
            j_zero_n = max(float(j_ow[-1]), j_nz + 0.25)
            noz_env = np.clip((j_zero_n - j_ow) / max(j_zero_n - j_nz, 0.15), -0.15, 1.45)
            kt_ow_duct = np.maximum(kt_ow * (kt_rot_nz / max(float(np.interp(j_nz, j_ow, kt_ow)), 1e-4)) + kt_shroud_nz * noz_env, 0.0)
            kq_ow_duct = np.maximum(kq_ow * (kq_nz / max(float(np.interp(j_nz, j_ow, kq_ow)), 1e-5)), 1e-5)
            eta_ow_duct = np.where(kq_ow_duct > 1e-9, j_ow * kt_ow_duct / (2.0 * math.pi * kq_ow_duct), 0.0)
            ow_ll = {
                **ow_ll,
                "KT_rotor_only": ow_ll["KT"],
                "KT": kt_ow_duct,
                "KQ": kq_ow_duct,
                "10KQ": 10.0 * kq_ow_duct,
                "eta_0": np.clip(eta_ow_duct, 0.0, 0.92),
            }
        bem_steady_dict.update({
            "ducted": True,
            "nozzle_profile": str(nz_coupled.get("profile", spec.nozzle.profile)),
            "J": j_nz,
            "T_N": float(nz_coupled.get("T_total_N", bem_sol.T_N)),
            "T_rotor_N": float(nz_coupled.get("T_rotor_N", bem_sol.T_N)),
            "T_nozzle_N": float(nz_coupled.get("T_nozzle_N", 0.0)),
            "Q_Nm": float(nz_coupled.get("Q_rotor_Nm", bem_sol.Q_Nm)),
            "P_D_W": pd_nz,
            "KT": kt_tot_nz,
            "KT_rotor": kt_rot_nz,
            "KT_nozzle": kt_shroud_nz,
            "KQ": kq_nz,
            "KQ10": 10.0 * kq_nz,
            "eta_0": eta0_nz,
            "open_water_curve": ow_ll,
        })
    elif abs(_eff_tip_rake_d) > 1.0e-6:
        parametric_curves.evaluate_kappel_tip_rake_physics(
            geom,
            bem_steady_dict,
            tip_rake_over_D=_eff_tip_rake_d,
            tip_rake_start_r=_eff_tip_rake_start,
        )

    bem_steady_dict["T_eval_N"] = float(bem_steady_dict["T_N"])
    bem_steady_dict["T_req_eval_N"] = float(cond.thrust_req_N)

    # 5. Unsteady 3D BEM in Non-Uniform Wake, Hull Surface Pulses, TVI/CIS & Regime Suitability
    _fast_direct = (
        not bool(spec.optimize_parametric)
        and pymoo_alg in ("none", "", "false")
        and not bool(spec.multifidelity.enabled)
        and not bool(export_cad)
    )
    bem_unsteady = (opt_raw or {}).get("best_unsteady_bem")
    if bem_unsteady is None or bool(spec.enable_rans_bem_coupling) or is_cpp or bool(nozzle_esd_summary) or opt_raw_invalidated:
        bem_unsteady = bem3d.solve_unsteady_bem3d(
            geom, cond, wake,
            n_time_steps=18 if _fast_direct else 36,
            n_rad=8 if _fast_direct else 10,
            n_chord_half=10 if _fast_direct else 12,
            include_hub=False,
            n_revolutions=1 if _fast_direct else 2,
            roughness_kp_m=spec.surface_roughness_kp_m,
        )
    stern_patch = acoustics.extract_stern_hull_patch_from_work_dir(
        work_dir, geom.disk_center_cfd_m, geom.D_m,
    )
    stern_clear_eff = (
        stern_patch
        if stern_patch is not None
        else (
            {"tip_clearance_m": float(real_env["clearances"]["tip_clearance_m"])}
            if real_env.get("enforced")
            else None
        )
    )
    pulses = acoustics.compute_hull_pressure_pulses(
        geom,
        cond,
        bem_unsteady,
        hull_points_cfd=(stern_patch or {}).get("hull_points_cfd"),
        hull_normals_cfd=(stern_patch or {}).get("hull_normals_cfd"),
        stern_clearances=stern_clear_eff,
        wake=wake,
        max_pulse_limit_kPa=spec.max_pressure_pulse_kPa,
        n_propellers=int(spec.n_propellers),
        twin_synchro_phase_deg=spec.twin_synchro_phase_deg,
        cavitation_audit=cav_urn_summary if cav_urn_summary else None,
        acoustic_propagator=spec.acoustic_propagator,
    )
    tv_inc = acoustics.tip_vortex_inception(geom, cond, cl_radial=bem_sol.cl_radial, r_over_R=bem_sol.r_over_R)
    erosion = acoustics.cavitation_erosion_risk(geom, cond, bem_unsteady)

    cond_regime_eval = copy.deepcopy(cond)
    if is_bollard_design and bollard_gross_shaft_N is not None:
        cond_regime_eval.ship_speed_ms = 0.0
        cond_regime_eval.thrust_req_N = float(bollard_gross_shaft_N)
    regime_rep = nozzle_esd.assess_propulsor_regime_suitability(
        geom,
        cond_regime_eval,
        spec.nozzle,
        spec.esd,
        n_propellers=int(spec.n_propellers),
        hull_LWL_m=spec.hull_LWL_m,
    )
    nozzle_esd_summary["regime_assessment"] = regime_rep
    for w_reg in regime_rep.get("warnings") or []:
        warnings.append(str(w_reg))

    acoustics_dict = {
        **{k: v for k, v in pulses.items() if not str(k).startswith("p_")},
        "dp_1BPF_kPa": float(pulses["Delta_p_1BPF_kPa"]),
        "dp_2BPF_kPa": float(pulses["Delta_p_2BPF_kPa"]),
        "dp_3BPF_kPa": float(pulses["Delta_p_3BPF_kPa"]),
        "hull_scattering_model": (stern_patch or {}).get("source", "flat_plate_analytical"),
        "tip_vortex": tv_inc,
        "erosion": erosion,
        "coupled_erosion": cav_urn_summary.get("erosion"),
        "coupled_tvi_cis": cav_urn_summary.get("tip_vortex_cis"),
        "urn_summary": {
            k: cav_urn_summary["urn"][k]
            for k in (
                "notation", "iso_standard", "acoustic_propagator",
                "oaspl_dB_re_1uPa_1m", "oasl_dB_re_1uPa_1m", "oarnl_dB_re_1uPa_1m",
                "band_63Hz_dB", "band_125Hz_dB", "margin_to_limit_dB", "compliant",
            )
            if cav_urn_summary.get("urn") and k in cav_urn_summary["urn"]
        },
    }
    if not pulses["compliance"]["spec_design_limit"]:
        warnings.append(
            f"1xBPF hull pressure pulse ({pulses['Delta_p_1BPF_kPa']:.2f} kPa) exceeds limit ({spec.max_pressure_pulse_kPa:.2f} kPa); "
            "consider higher tip skew, increased tip unloading, or larger stern tip clearance."
        )

    if mitig_improved and isinstance(parametric_opt_summary.get("candidates"), list):
        for c_item in parametric_opt_summary["candidates"]:
            c_item["is_winner"] = False
        p_mitig_raw = fspline.analyze_blade_to_fspline(geom, rpm=rpm, base_rake_deg=spec.rake_deg).as_dict()
        fsp_meta_mit = (geom.metadata or {}).get("fspline_params") or {}
        if "rooftop_a" in fsp_meta_mit:
            p_mitig_raw["rooftop_a"] = float(fsp_meta_mit["rooftop_a"])
        if "tip_rake_over_D" in fsp_meta_mit:
            p_mitig_raw["tip_rake_over_D"] = float(fsp_meta_mit["tip_rake_over_D"])
        p_mitig_clean = optimizer._clean_params_dict(p_mitig_raw)
        eta_h_mit = (1.0 - float(cond.thrust_deduction)) / max(1.0 - wake.volumetric_mean_wa(), 1e-6)
        eta_d_mit = float(bem_sol.eta_0) * eta_h_mit * float(cond.eta_R)
        pd_kw_mit = (float(bem_sol.Q_Nm) * float(bem_sol.omega_rad_s)) / (1000.0 * max(float(cond.eta_R), 1e-6))
        dp_1bpf_mit = float(pulses["Delta_p_1BPF_kPa"])
        sc_bem_mit = cav_urn_summary.get("sheet_cavity_bem") or {}
        back_cav_mit = (
            float(np.max(sc_bem_mit["back_cav_area_pct"]))
            if "back_cav_area_pct" in sc_bem_mit
            else float(bem_unsteady.get("back_cavitation_max_pct") or 0.0)
        )
        parametric_opt_summary["candidates"].append(
            {
                "id": "MITIG",
                "stage": "mitigated",
                "Z": int(geom.Z),
                "D_m": float(geom.D_m),
                "rpm": float(rpm),
                "AE_A0": float(geom.expanded_area_ratio),
                "P_D_07R": float(geom.pitch_07_over_D),
                "skew_tip_deg": float(geom.skew_tip_deg),
                "tip_rake_over_D": float(p_mitig_clean.get("tip_rake_over_D", 0.0)),
                "P_D_kW": float(pd_kw_mit),
                "dp_1BPF_kPa": float(dp_1bpf_mit),
                "back_cavitation_pct": float(back_cav_mit),
                "eta_0": float(bem_sol.eta_0),
                "eta_D": float(eta_d_mit),
                "feasible": bool(
                    back_cav_mit <= float(spec.max_back_cavitation_pct)
                    and dp_1bpf_mit <= float(spec.max_pressure_pulse_kPa)
                ),
                "is_pareto": True,
                "is_winner": True,
                "params": p_mitig_clean,
            }
        )

    # 6. 3D Variable-Fillet-Resolved Tet10 Quadratic Solid FEM (with exact 3D BEM Cp(r, xi) tractions)
    t_1b_alt_ratio = float(bem_unsteady.get("T_1blade_alt_ratio", 0.0))
    kq_1bpf_ratio = float(bem_unsteady.get("KQ_amp_1BPF", 0.0) / max(abs(bem_sol.KQ), 1e-6))
    q_amp_ratio = float(np.clip(max(t_1b_alt_ratio, kq_1bpf_ratio, 0.08), 0.05, 0.48))

    fem_raw = strength.solve_blade_tet10_fem(
        geom,
        rpm=rpm,
        thrust_total_N=bem_sol.T_N,
        torque_total_Nm=bem_sol.Q_Nm,
        r_load_m=bem_sol.r_over_R * geom.R_m,
        dT_dr_N_m=bem_sol.dT_dr_Nm,
        dQ_dr_Nm_m=bem_sol.dQ_dr_N,
        wake_torque_amp_ratio=q_amp_ratio,
        wake=wake,
        ship_speed_ms=cond.ship_speed_ms,
        material=spec.material,
        rho_water=cond.rho,
        n_rad_el=7 if _fast_direct else 10,
        n_chord_el=7 if _fast_direct else 9,
        n_thick_el=2,
        bem_solution=bem_sol,
        include_variable_fillet_root=True,
        fsi_added_mass_model=spec.fsi_added_mass_model,
        palm_contact_model=spec.palm_contact_model,
    )
    fillet_transient_rep = nozzle_esd.solve_fillet_resolved_transient_fem(
        geom,
        cond,
        unsteady_bem=bem_unsteady,
        modal_info=fem_raw.get("modal_analysis"),
        material=spec.material,
    )

    fem_mcr_summary: Dict[str, Any] = {}
    if real_env["enforced"] and p_kw_mcr_scant > 1.05 * max(float(bem_sol.Q_Nm * bem_sol.omega_rad_s) / 1000.0, 1.0):
        mcr_pt_fem = real_env["mcr_structural_point"]
        t_mcr_fem = float(mcr_pt_fem["thrust_per_shaft_N"])
        omega_mcr_fem = max(2.0 * math.pi * (rpm_mcr_scant / 60.0), 1e-3)
        q_mcr_fem = (1000.0 * p_kw_mcr_scant) / omega_mcr_fem
        t_scale_mcr = t_mcr_fem / max(abs(float(bem_sol.T_N)), 1.0)
        q_scale_mcr = q_mcr_fem / max(abs(float(bem_sol.Q_Nm)), 1.0)
        fem_mcr_raw = strength.solve_blade_tet10_fem(
            geom,
            rpm=rpm_mcr_scant,
            thrust_total_N=t_mcr_fem,
            torque_total_Nm=q_mcr_fem,
            r_load_m=bem_sol.r_over_R * geom.R_m,
            dT_dr_N_m=bem_sol.dT_dr_Nm * t_scale_mcr,
            dQ_dr_Nm_m=bem_sol.dQ_dr_N * q_scale_mcr,
            wake_torque_amp_ratio=q_amp_ratio,
            wake=wake,
            ship_speed_ms=float(mcr_pt_fem["speed_ms"]),
            material=spec.material,
            rho_water=cond.rho,
            n_rad_el=7 if _fast_direct else 10,
            n_chord_el=7 if _fast_direct else 9,
            n_thick_el=2,
            include_variable_fillet_root=True,
            fsi_added_mass_model=spec.fsi_added_mass_model,
            palm_contact_model=spec.palm_contact_model,
        )
        fem_mcr_summary = {
            "load_source": "service_bem_radial_loads_scaled_to_mcr",
            "min_det_J": float(fem_mcr_raw["min_detJ"]),
            "label": mcr_pt_fem["label"],
            "speed_kn": mcr_pt_fem["speed_kn"],
            "rpm_mcr": rpm_mcr_scant,
            "P_D_mcr_per_shaft_kW": round(p_kw_mcr_scant, 2),
            "thrust_mcr_kN": round(t_mcr_fem / 1000.0, 2),
            "max_von_mises_MPa": round(float(fem_mcr_raw["sigma_vm_max_MPa"]), 2),
            "yield_safety_factor": round(float(fem_mcr_raw["SF_yield"]), 3),
            "fatigue_safety_factor": round(float(fem_mcr_raw["SF_fatigue"]), 3),
            "tip_deflection_mm": round(float(fem_mcr_raw["delta_tip_mm"]), 2),
            "mount_assessment": fem_mcr_raw.get("mount_assessment"),
        }

    cpp_combinator_summary: Dict[str, Any] = {}
    cpp_collision_ok = True
    if is_cpp:
        mnt_a = (fem_mcr_summary.get("mount_assessment") or fem_raw.get("mount_assessment")) or {}
        m_root_actual = float(mnt_a.get("M_root_Nm") or (0.38 * float(bem_sol.T_N) * float(geom.R_m) / max(geom.Z, 1)))
        f_cent_actual = float(mnt_a.get("F_centrifugal_N") or 50_000.0)
        cond_servo = copy.deepcopy(cond)
        if real_env["enforced"] and p_kw_mcr_scant > 0.0:
            cond_servo.ship_speed_ms = max(float(cond.ship_speed_ms), float(real_env["mcr_structural_point"]["speed_ms"]))
            cond_servo.thrust_req_N = max(float(cond.thrust_req_N), float(real_env["mcr_structural_point"]["thrust_per_shaft_N"]))
            cond_servo.shaft_rpm = max(float(cond.shaft_rpm or rpm), rpm_mcr_scant)
        mat_obj = materials.get_material(spec.material)
        col_palm_rep = cpp_combinator.check_3d_cpp_collision_and_palm_envelope(
            geom, spec.cpp_config, M_root_Nm=m_root_actual, F_cent_N=f_cent_actual,
        )
        servo_rep = cpp_combinator.size_cpp_hydraulic_servo(
            geom, cond_servo, spec.cpp_config, rho_blade_kg_m3=float(mat_obj.density_kg_m3),
            wake=wake, shaft_inclination_deg=spec.shaft_inclination_deg,
        )
        travel_sizing = cpp_combinator.build_cpp_pitch_travel_and_sizing(
            geom,
            cond,
            spec.cpp_config,
            rho_blade_kg_m3=float(mat_obj.density_kg_m3),
            M_root_Nm=m_root_actual,
            F_cent_N=f_cent_actual,
            collision_report=col_palm_rep,
            servo_report=servo_rep,
            wake=wake,
            shaft_inclination_deg=spec.shaft_inclination_deg,
        )
        cpp_collision_ok = bool(col_palm_rep.get("collision_free_in_range", col_palm_rep.get("collision_free", True)))
        if not cpp_collision_ok:
            warnings.append(
                f"CPP 3D inter-blade collision detected across astern pitch reversal "
                f"(min gap = {float(col_palm_rep.get('min_gap_over_sweep_mm', 0.0)):.2f} mm)."
            )
        servo_for_summary = {
            **servo_rep,
            "angles_operational_deg": servo_rep["angles_deg"],
            "angles_deg": travel_sizing["pitch_travel_sweep"]["delta_phi_deg"],
            "Q_s_hydro_Nm": travel_sizing["pitch_travel_sweep"]["Q_spindle_hydro_Nm"],
            "Q_s_cent_Nm": travel_sizing["pitch_travel_sweep"]["Q_spindle_cent_Nm"],
            "Q_s_fric_Nm": travel_sizing["pitch_travel_sweep"]["Q_spindle_fric_Nm"],
            "Q_s_total_1b_Nm": travel_sizing["pitch_travel_sweep"]["Q_spindle_total_Nm"],
            "palm_diameter_mm": travel_sizing["mechanical_sizing"]["palm_diameter_mm"],
        }
        cpp_combinator_summary = {
            "enabled": True,
            "mission_profile": spec.cpp_config.mission_profile,
            "control_mode": spec.cpp_config.control_mode,
            "multimode_optimization": {
                k: v for k, v in cpp_mm_rep.items() if k not in ("baseline_combinator", "optimized_combinator")
            } if cpp_mm_rep else {},
            "combinator": cpp_comb_rep,
            "combinator_vs_pto_sweep": cpp_comb_rep.get("combinator_vs_pto_sweep", {}),
            "load_diagram": cpp_comb_rep.get("load_diagram", cpp_comb_rep.get("engine_diagram", {})),
            "pitch_travel_sweep": travel_sizing["pitch_travel_sweep"],
            "mechanical_sizing": travel_sizing["mechanical_sizing"],
            "collision_palm": col_palm_rep,
            "servo": servo_for_summary,
        }

    # 5b. Zero-Speed (J = 0) Bollard-Pull Certification, Dual-Point Tug Envelope & Rudder-Propeller-Nozzle Interaction
    from . import bollard as bollard_mod
    from . import rudder as rudder_mod

    if cpp_transit_cast_bollard:
        cond_bp_zero = copy.deepcopy(cond)
        cond_bp_zero.ship_speed_ms = 0.0
        cond_bp_zero.wake_fraction_eff = 0.0
        cond_bp_zero.thrust_deduction = float(spec.bollard_deduction_t)
        if bollard_gross_shaft_N is not None:
            cond_bp_zero.thrust_req_N = float(bollard_gross_shaft_N)
        bp_cpp_raw = cpp_combinator.solve_cpp_bollard_pitch_offset(
            geom,
            cond_bp_zero,
            engine=spec.engine,
            cpp_cfg=spec.cpp_config,
            nozzle_spec=spec.nozzle,
            n_propellers=int(spec.n_propellers),
            bollard_pull_req_kN=spec.bollard_pull_req_kN,
            bollard_deduction_t=float(spec.bollard_deduction_t),
            P_mcr_kW=p_kw_mcr_scant if p_kw_mcr_scant > 0.0 else None,
            rpm_bollard=bollard_rpm_req,
        )
        bollard_summary = {k: v for k, v in bp_cpp_raw.items() if k != "geom_bollard"}
    else:
        if is_bollard_design and bollard_gross_shaft_N is not None:
            cond.ship_speed_ms = 0.0
            cond.thrust_req_N = float(bollard_gross_shaft_N)
            bem_steady_dict["J"] = 0.0
            bem_steady_dict["eta_0"] = 0.0

        bollard_summary = bollard_mod.evaluate_static_bollard_pull(
            geom,
            cond,
            spec.nozzle,
            n_propellers=int(spec.n_propellers),
            t_bollard=float(spec.bollard_deduction_t),
            target_pull_kN=spec.bollard_pull_req_kN if is_bollard_design else None,
            rpm_override=rpm if spec.engine.mode != "free_rpm" else None,
        )
        if is_bollard_design:
            rpm = float(bollard_summary["rpm_bollard"])
            cond.shaft_rpm = rpm
            bem_steady_dict["KT"] = float(bollard_summary["KT_total_0"])
            bem_steady_dict["KT_rotor"] = float(bollard_summary["KT_rotor_0"])
            bem_steady_dict["KT_nozzle"] = float(bollard_summary["KT_nozzle_0"])
            bem_steady_dict["KQ"] = float(bollard_summary["KQ_0"])
            bem_steady_dict["KQ10"] = float(bollard_summary["10KQ_0"])
            bem_steady_dict["T_N"] = float(bollard_summary["T_gross_per_shaft_kN"]) * 1000.0
            bem_steady_dict["T_eval_N"] = bem_steady_dict["T_N"]
            bem_steady_dict["T_req_eval_N"] = float(cond.thrust_req_N)
            bem_steady_dict["P_D_W"] = float(bollard_summary["P_D_per_shaft_kW"]) * 1000.0
            bem_steady_dict["Q_Nm"] = bem_steady_dict["P_D_W"] / max(2.0 * math.pi * (rpm / 60.0), 1e-6)
            if "nozzle" in nozzle_esd_summary:
                nozzle_esd_summary["nozzle"].update({
                    "J": 0.0,
                    "rpm": rpm,
                    "KT_total": float(bollard_summary["KT_total_0"]),
                    "KT_rotor": float(bollard_summary["KT_rotor_0"]),
                    "KT_nozzle": float(bollard_summary["KT_nozzle_0"]),
                    "KQ": float(bollard_summary["KQ_0"]),
                    "10KQ": float(bollard_summary["10KQ_0"]),
                    "KQ10": float(bollard_summary["10KQ_0"]),
                    "T_total_N": bem_steady_dict["T_N"],
                    "P_D_W": bem_steady_dict["P_D_W"],
                    "bollard_merit_ducted": float(bollard_summary["eta_BP"]),
                })
    bollard_summary["operating_regime"] = op_regime
    bollard_summary["bollard_mode"] = bool(is_bollard_design)
    if op_regime == "dual_point":
        bollard_summary["dual_point"] = bollard_mod.evaluate_dual_point_tug_envelope(
            geom, spec, bollard_rep=bollard_summary,
        )
        if not bool(bollard_summary["dual_point"].get("engine_envelope_ok", True)):
            warnings.append(
                "Dual-Point Tug Envelope Advisory: Free-running transit RPM/torque approaches prime-mover limit; "
                "consider CPP combinator pitch coarsening or a 2-speed reduction gearbox."
            )

    t_tot_for_rudder = float(bem_steady_dict.get("T_N", bem_sol.T_N))
    t_rot_for_rudder = float(bem_steady_dict.get("T_rotor_N", bem_sol.T_N))
    q_for_rudder = float(bem_steady_dict.get("Q_Nm", bem_sol.Q_Nm))
    rudder_summary = rudder_mod.evaluate_rudder_interaction_and_scantlings(
        geom,
        cond,
        spec.rudder,
        nozzle_spec=spec.nozzle,
        T_total_N=t_tot_for_rudder,
        T_rotor_N=t_rot_for_rudder,
        Q_Nm=q_for_rudder,
        class_society=spec.class_society,
        n_propellers=int(spec.n_propellers),
    )
    rud_scant_ok = True
    if rudder_summary.get("enabled"):
        rud_scant_ok = bool((rudder_summary.get("scantlings") or {}).get("scantlings_passed", False))
        if not rud_scant_ok:
            warnings.append("Rudder-stock scantling check failed equivalent von Mises stress limit; increase stock yield ReH.")

    # Enforce hard industrial certification gates on destructive cavitation breakdown, appendage regime & CPP collision
    eri_raw = (cav_urn_summary.get("erosion") or {}).get("erosion_risk_index")
    eri_available = eri_raw is not None and math.isfinite(float(eri_raw)) and float(eri_raw) >= 0
    eri_final = float(eri_raw) if eri_available else 0.0
    sc_bem = cav_urn_summary.get("sheet_cavity_bem") or {}
    max_back_cav_pct = float(np.max(sc_bem["back_cav_area_pct"])) if "back_cav_area_pct" in sc_bem else 0.0
    cav_thrust_fac = float(sc_bem.get("cavitating_thrust_factor", 1.0))
    u_tip_final = math.pi * (float(rpm) / 60.0) * float(geom.D_m)
    cavity_verified = bool(eri_available and sc_bem.get("converged"))
    cav_certified = not spec.enable_nonlinear_cavity_urn or (
        cavity_verified and eri_final < 1.0 and not (eri_final >= 0.85 and max_back_cav_pct > 15.0)
    )
    fem_strength_ok = float(fem_raw.get("SF_yield", 0.0)) >= 1.15
    if spec.enable_nonlinear_cavity_urn and not cavity_verified:
        warnings.append("Sheet cavity convergence or erosion evidence is missing. Noise and erosion estimates are provisional.")
    elif not cav_certified:
        warnings.append(
            f"Certification blocked: Cavitation Erosion Risk Index (ERI = {eri_final:.2f}, HIGH_EROSION_DANGER, "
            f"back cavitation = {max_back_cav_pct:.1f}%, tip speed = {u_tip_final:.1f} m/s). "
            "Increase propeller diameter D, use 5+ blades with wider AE/A0, or reduce shaft RPM."
        )
    elif eri_final >= 0.75:
        warnings.append(
            f"Advisory: Elevated cavitation collapse flux (ERI = {eri_final:.2f}); consider wider blade area AE/A0 or lower RPM."
        )
    if not fem_strength_ok:
        warnings.append(
            f"Certification blocked: 3D Tet10 FEM yield safety factor ({float(fem_raw.get('SF_yield', 0.0)):.2f}) < 1.15."
        )
    eta_hydro_ok = (
        float(bollard_summary.get("eta_BP", 0.0)) > 0.18
        if (is_bollard_design and not cpp_transit_cast_bollard)
        else (0.05 < float(bem_steady_dict.get("eta_0", 0.0)) < 0.92)
    )
    bem_hydro_ok = (
        float(bem_steady_dict.get("KT", 0.0)) > 0.01
        and float(bem_steady_dict.get("KQ", 0.0)) > 1.0e-5
        and eta_hydro_ok
    )
    regime_ok = bool(regime_rep.get("suitable", True))
    pulse_locked_ok = True
    if bool(spec.lock_user_diameter) and float(acoustics_dict.get("dp_1BPF_kPa", 0.0)) > 1.05 * float(spec.max_pressure_pulse_kPa):
        pulse_locked_ok = False
    converged_loop = bool(
        converged_loop and bem_hydro_ok and cav_certified and fem_strength_ok and regime_ok and cpp_collision_ok and rud_scant_ok and pulse_locked_ok
    )

    geom_unloaded, predef_info = strength.solve_2way_hydroelastic_fsi(
        copy.deepcopy(geom),
        cond,
        wake=wake,
        material=spec.material,
        nozzle_spec=spec.nozzle,
        roughness_kp_m=spec.surface_roughness_kp_m,
        max_fsi_iters=4 if _fast_direct else 6,
        n_rad_el=7 if _fast_direct else 8,
        n_chord_el=7 if _fast_direct else 8,
        n_thick_el=2,
        bem_solution=bem_sol,
        fsi_added_mass_model=spec.fsi_added_mass_model,
        palm_contact_model=spec.palm_contact_model,
    )
    if not predef_info.get("converged"):
        warnings.append("Hydroelastic twist did not converge. Unloaded geometry is provisional.")
    geom_unloaded.metadata["material"] = str(spec.material)
    _stamp_propulsor_regime_metadata(geom_unloaded, spec)
    _attach_hub_profile(geom_unloaded, spec.variable_fillet)

    # Extract radial von Mises and displacement profiles for 3D viewport & JSON summary
    ijk_f = fem_raw["node_ijk"]
    r_f = fem_raw["r_fine"]
    vm_nodal = fem_raw["sigma_vm_nodal_MPa"]
    dp_nodal = fem_raw["disp_mag_mm"]
    vm_fine = np.array([float(np.max(vm_nodal[ijk_f[:, 0] == ir])) for ir in range(len(r_f))], dtype=float)
    dp_fine = np.array([float(np.mean(dp_nodal[ijk_f[:, 0] == ir])) for ir in range(len(r_f))], dtype=float)
    vm_stations = np.interp(st_xr_final, r_f, vm_fine)
    dp_stations = np.interp(st_xr_final, r_f, dp_fine)

    strength_summary = {
        "r_over_R": st_xr_final,
        "t_min_dnv_m": scantling_report.get("t_min_class_m"),
        "t_min_abs_m": scantling_report.get("t_min_class_m"),
        "t_min_required_m": scantling_report.get("t_min_class_m"),
        "scantlings_passed": bool(scantling_report.get("scantlings_passed", False)),
        "class_compliant": bool(scantling_report.get("scantlings_passed", False)),
        "min_det_J": float(fem_raw["min_detJ"]),
        "min_thickness_margin_ratio": scantling_report.get("min_thickness_margin_ratio"),
        "max_von_mises_MPa": float(fem_raw["sigma_vm_max_MPa"]),
        "max_principal_MPa": float(fem_raw["sigma_1_max_MPa"]),
        "sigma_vm_fillet_throat_MPa": float(fem_raw.get("sigma_vm_fillet_throat_MPa", fem_raw["sigma_vm_max_MPa"])),
        "Kt_fem_3d_resolved": float(fem_raw.get("Kt_fem_3d_resolved", 1.15)),
        "fillet_3d_resolved": bool(fem_raw.get("fillet_3d_resolved", False)),
        "bem_3d_surface_pressure_mapped": bool(fem_raw.get("bem_3d_surface_pressure_mapped", False)),
        "hydroelastic_fsi": {
            k: v for k, v in predef_info.items() if k not in ("fem_unloaded_verify", "fem_last_step")
        },
        "yield_safety_factor": float(fem_raw["SF_yield"]),
        "fatigue_safety_factor": float(fem_raw["SF_fatigue"]),
        "fillet_transient_fem": fillet_transient_rep,
        "crash_astern": fem_raw["crash_astern"],
        "tip_deflection_mm": float(fem_raw["delta_tip_mm"]),
        "tip_pitch_twist_deg": float(fem_raw["delta_phi_elastic_deg"][-1]),
        "delta_phi_elastic_deg": fem_raw["delta_phi_elastic_deg"],
        "von_mises_radial_MPa": vm_stations,
        "disp_radial_mm": dp_stations,
        "Q_spindle_centrifugal_Nm": float(fem_raw["Q_spindle_centrifugal_Nm"]),
        "Q_spindle_total_Nm": float(fem_raw["Q_spindle_centrifugal_Nm"] + bem_sol.Q_spindle_hydro_Nm),
        "blade_mass_kg": float(fem_raw["mass_one_blade_kg"]),
        "rotor_dry_mass_kg": float(fem_raw["mass_dry_total_kg"]),
        "J_dry_kgm2": float(fem_raw["J_dry_kgm2"]),
        "J_water_kgm2": float(fem_raw["J_water_kgm2"]),
        "m_water_kg": float(fem_raw["m_water_kg"]),
        "modal_analysis": fem_raw.get("modal_analysis"),
        "engine_layout_check": {
            "mode": str(spec.engine.mode),
            "light_running_margin_pct": round(100.0 * float(spec.engine.light_running_margin), 2),
            "sea_margin_pct": round(100.0 * float(spec.engine.sea_margin), 2),
            "rpm_operating": round(float(rpm), 2),
            "P_B_mcr_required_kW": round(
                (float(bem_sol.Q_Nm * bem_sol.omega_rad_s) / 1000.0)
                / max(float(spec.engine.shaft_efficiency) * (1.0 - float(spec.engine.engine_margin)), 0.5),
                2,
            ),
        },
        "mount_assessment": fem_raw["mount_assessment"],
        "mcr_structural_verification": fem_mcr_summary,
        "realistic_envelope": real_env,
        "unloaded_predeformation": {
            k: v for k, v in predef_info.items() if k not in ("fem_final",)
        },
    }

    # 7. ISO 484-1/2 Manufacturing Tolerances & CMM Point-Normal Table
    iso_rep = iso484.evaluate_iso484_tolerances(
        geom_unloaded, spec.iso_class, rpm=rpm, mass_kg=fem_raw["mass_dry_total_kg"], material=spec.material,
    )
    iso_dict = iso_rep.as_dict() if hasattr(iso_rep, "as_dict") else vars(iso_rep)

    cad_files: Dict[str, str] = {}
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        cmm_csv = od / "propeller_cmm_inspection.csv"
        iso484.generate_cmm_inspection_table(geom_unloaded, spec.iso_class, csv_path=cmm_csv)
        cad_files["cmm_csv"] = str(cmm_csv)

        pff_file = fspline.export_pff(geom, od / "propeller_parametric_genericblade.pff")
        cad_files["pff"] = pff_file

        if is_twin:
            from .cad import build_mirrored_twin_geometry

            geom_port = build_mirrored_twin_geometry(geom)
            geom_port_unl = build_mirrored_twin_geometry(geom_unloaded)
            cmm_port = od / "propeller_port_cmm_inspection.csv"
            iso484.generate_cmm_inspection_table(geom_port_unl, spec.iso_class, csv_path=cmm_port)
            cad_files["port_cmm_csv"] = str(cmm_port)
            pff_port = fspline.export_pff(geom_port, od / "propeller_port_parametric_genericblade.pff")
            cad_files["port_pff"] = pff_port

        if mf_summary.get("diagnostic_png") and Path(str(mf_summary["diagnostic_png"])).is_file():
            cad_files["multifidelity_png"] = str(mf_summary["diagnostic_png"])

        if opt_raw is not None:
            opt_png = optimizer.render_parametric_optimization_sheet(
                opt_raw, baseline_geom_000, geom, od / "propeller_parametric_optimization.png",
            )
            if opt_png:
                cad_files["parametric_optimization_png"] = opt_png

        if export_cad:
            from . import cad

            bem_for_cad = {"r_over_R": bem_sol.r_over_R, "cp_blade": bem_sol.cp_blade}
            cad_info = cad.export_propeller_cad(
                geom,
                geom_unloaded,
                od,
                fem_result=fem_raw,
                bem_result=bem_for_cad,
                export_twin_pair=is_twin,
                nozzle_spec=spec.nozzle,
                esd_spec=spec.esd,
                rudder_spec=spec.rudder,
                helm_deg=spec.rudder.helm_preview_deg,
                rpm=float(spec.primary_condition.shaft_rpm or 115.0),
            )
            _non_path_str_keys = {"ocp_fillet_method", "tessellation_kernel"}
            for k, v in cad_info.items():
                if isinstance(v, str) and k not in _non_path_str_keys:
                    cad_files[k] = v
            iso_dict["cad_validation"] = {
                k: v for k, v in cad_info.items() if (not isinstance(v, str) or k in _non_path_str_keys)
            }
            if "openusd_stern_assembly" in cad_info:
                iso_dict["openusd_stern_assembly"] = cad_info["openusd_stern_assembly"]
            if bool(spec.nozzle.enabled) or bool(spec.esd.pbcf_enabled) or bool(spec.esd.pss_enabled):
                ne_steps = nozzle_esd.export_nozzle_and_esd_step(geom, spec.nozzle, spec.esd, od)
                cad_files.update(ne_steps)
            if bool(spec.rudder.enabled):
                rud_step = rudder_mod.export_rudder_step(
                    geom, spec.rudder, od, nozzle_spec=spec.nozzle, helm_deg=spec.rudder.helm_preview_deg,
                )
                if rud_step:
                    cad_files["rudder_step"] = rud_step

    # Summarize unsteady BEM compactly for JSON serialization
    unsteady_summary = {
        k: v for k, v in bem_unsteady.items()
        if k not in ("cp_key_theta", "key_blade_strip_forces_theta_cfd", "cavity_thickness_m")
    }
    ll_dict = ll_sol.as_dict()
    ll_dict["open_water_curve"] = ow_ll
    ll_dict["engine_layout_check"] = strength_summary["engine_layout_check"]

    twin_summary_dict: Dict[str, Any] = {}
    if is_twin:
        pd_shaft_kw = float(bem_sol.omega_rad_s * bem_sol.Q_Nm) / 1000.0
        twin_summary_dict = {
            **twin_rotation_eval,
            "lateral_offset_y_m": round(abs(float(geom.disk_center_cfd_m[1])), 4),
            "tip_to_tip_clearance_m": round(max(0.0, 2.0 * abs(float(geom.disk_center_cfd_m[1])) - float(geom.D_m)), 4),
            "P_D_per_shaft_kW": round(pd_shaft_kw, 2),
            "P_D_total_ship_kW": round(float(spec.n_propellers) * pd_shaft_kw, 2),
            "T_per_shaft_kN": round(float(bem_sol.T_N) / 1000.0, 2),
            "T_total_ship_kN": round(float(spec.n_propellers) * float(bem_sol.T_N) / 1000.0, 2),
            "twin_acoustics": acoustics_dict.get("twin_acoustics"),
        }

    sdf_final_raw = implicit_fidget.evaluate_sdf_clearance_and_safe_fillet(
        geom, spec.variable_fillet, spec.nozzle, verify_fidget_jit=True,
    )
    radial_nurbs_payload = radial_nurbs.export_nurbs_curves_payload(
        geom, safe_fillet_cap_m=sdf_final_raw["safe_cap_m"],
    )
    sdf_audit_summary = {k: v for k, v in sdf_final_raw.items() if not hasattr(v, "shape")}

    # Refresh final applied AE/A0 & clearance telemetry on real_env
    real_env["mcr_structural_point"]["ae_a0_applied"] = round(float(geom.expanded_area_ratio), 4)
    real_env["mcr_structural_point"]["toc_outer_090R_applied"] = round(
        float(np.interp(0.90, [s.r_over_R for s in geom.stations], [s.t_over_c for s in geom.stations])), 4
    )
    if stern_patch and stern_patch.get("gap_above_tip_m") is not None:
        real_env["clearances"]["tip_clearance_m"] = round(float(stern_patch["gap_above_tip_m"]), 4)
        real_env["clearances"]["tip_clearance_over_D"] = round(float(stern_patch["gap_above_tip_m"]) / max(float(geom.D_m), 1e-6), 4)
    real_env["badge_summary"] = (
        f"{real_env['archetype_label'].split(' (')[0]} · "
        f"{real_env['mcr_structural_point']['label'].split(' (')[0]} ({real_env['mcr_structural_point']['P_D_mcr_per_shaft_kW'] / 1000.0:.1f} MW/shaft) + "
        f"{real_env['service_cruise_point']['label'].split(' (')[0]} · "
        f"D/T = {real_env['diameter_law']['D_over_T_applied']:.3f} · AE/A0 = {geom.expanded_area_ratio:.2f}"
    )

    # Verify bit-identical post-BEM / post-FEM SHA-256 geometry immutability
    sha_exit_verify = design_checks.compute_geometry_immutable_sha256(geom)
    if sha_exit_verify != frozen_sha256:
        raise RuntimeError(
            f"Post-BEM geometry immutability violated inside design_propeller: frozen={frozen_sha256} vs exit={sha_exit_verify}"
        )

    # Independent Read-Only 5-Gate Engineering Checks & Balances Sign-Off
    dc_report = design_checks.evaluate_design_checks(
        geom,
        spec,
        bem_steady=bem_steady_dict,
        lifting_line_sol=ll_sol,
        strength_rep=strength_summary,
        cavitation_urn_rep=cav_urn_summary,
        acoustics_rep=acoustics_dict,
        cpp_rep=cpp_combinator_summary,
        realistic_env=real_env,
        bollard_rep=bollard_summary,
        source_tag="synthesized",
    )

    urn_sub = (cav_urn_summary.get("urn") or {}) if isinstance(cav_urn_summary, Mapping) else {}
    bottleneck_gates = architecture_tournament.collect_bottleneck_gates(
        eri=eri_final,
        max_back_cav_pct=max_back_cav_pct,
        dp_1BPF_kPa=float(acoustics_dict.get("dp_1BPF_kPa", 0.0)),
        max_pulse_limit_kPa=float(spec.max_pressure_pulse_kPa),
        urn_compliant=bool(urn_sub.get("compliant", True)),
        urn_margin_dB=float(urn_sub.get("margin_to_limit_dB", 5.0)),
        scantlings_passed=bool(strength_summary["class_compliant"]),
        sf_yield=float(fem_raw.get("SF_yield", 0.0)),
        cpp_collision_ok=bool(cpp_collision_ok),
        rud_scant_ok=bool(rud_scant_ok),
        regime_ok=bool(regime_ok),
        bem_hydro_ok=bool(bem_hydro_ok),
    )
    for fg_id in dc_report.get("failed_gate_ids") or []:
        if fg_id not in bottleneck_gates:
            bottleneck_gates.append(str(fg_id))
    if spec.enable_nonlinear_cavity_urn and not cavity_verified:
        bottleneck_gates.append("cavity_convergence")
    if not predef_info.get("converged"):
        bottleneck_gates.append("hydroelastic_convergence")

    final_converged = bool(
        dc_report.get("hard_gates_passed", False)
        and converged_loop
        and predef_info.get("converged")
        and strength_summary["class_compliant"]
        and rud_scant_ok
        and regime_ok
    )
    pd_per_shaft_final_kw = float(bem_steady_dict.get("P_D_W", bem_sol.omega_rad_s * bem_sol.Q_Nm)) / 1000.0
    eta_h_final = (1.0 - float(cond.thrust_deduction)) / max(1.0 - wake.volumetric_mean_wa(), 0.15)
    eta_d_final = (
        float(bollard_summary.get("eta_BP", 0.0))
        if (is_bollard_design and not cpp_transit_cast_bollard)
        else float(bem_steady_dict.get("eta_0", bem_sol.eta_0)) * eta_h_final * float(cond.eta_R)
    )
    locked_kpis_snap = {
        "n_propellers": int(spec.n_propellers),
        "kind": str(spec.kind),
        "Z": int(geom.Z),
        "D_m": round(float(geom.D_m), 4),
        "rpm": round(float(rpm), 2),
        "eta_0": round(float(bem_steady_dict.get("eta_0", bem_sol.eta_0)), 4),
        "eta_D": round(float(eta_d_final), 4),
        "P_D_total_kW": round(float(spec.n_propellers) * pd_per_shaft_final_kw, 2),
        "dp_1BPF_kPa": round(float(acoustics_dict.get("dp_1BPF_kPa", 0.0)), 3),
        "eri": round(float(eri_final), 3) if eri_available else None,
        "urn_margin_dB": round(float(urn_sub.get("margin_to_limit_dB", 0.0)), 2),
        "sf_min": round(float(fem_raw.get("SF_yield", 1.5)), 3),
        "compliant": bool(final_converged),
    }
    if not final_converged:
        rec_sys_upgrade = architecture_tournament.evaluate_dual_track_system_upgrade(
            spec_entry_snapshot,
            converged=final_converged,
            bottleneck_gates=bottleneck_gates,
            locked_kpis=locked_kpis_snap,
            work_dir=work_dir,
            wake=wake,
        )
    else:
        rec_sys_upgrade = {
            "needed": False,
            "available": False,
            "bottleneck_gates": [],
        }

    result = BladeDesignResult(
        spec=spec,
        geometry_running=geom,
        geometry_unloaded=geom_unloaded,
        wake_summary=wake.summary(),
        candidates=[{k: v for k, v in c.items() if k != "solution"} for c in candidates_list[:12]],
        lifting_line=ll_dict,
        sections_report=sec_report,
        vlm_report={**vlm_report, "skew_optimization": skew_report},
        bem3d_steady=bem_steady_dict,
        bem3d_unsteady=unsteady_summary,
        acoustics=acoustics_dict,
        strength=strength_summary,
        iso484=iso_dict,
        cad_files=cad_files,
        bseries_benchmark=bseries_bench,
        parametric_optimization=parametric_opt_summary,
        twin_summary=twin_summary_dict,
        rans_bem_coupling=rans_bem_summary,
        cpp_combinator=cpp_combinator_summary,
        cavitation_urn=cav_urn_summary,
        multifidelity=mf_summary,
        nozzle_esd=nozzle_esd_summary,
        bollard_report=bollard_summary,
        rudder_report=rudder_summary,
        radial_nurbs=radial_nurbs_payload,
        sdf_audit=sdf_audit_summary,
        option3_provisions=build_option3_propulsor_provisions(spec),
        realistic_envelope=real_env,
        architecture_tournament=arch_tournament_summary,
        recommended_system_upgrade=rec_sys_upgrade,
        bottleneck_gates=bottleneck_gates if not final_converged else [],
        design_checks=dc_report,
        converged=final_converged,
        iterations=iters_done,
        warnings=warnings,
    )
    parametric_curves.populate_result_parametric_metadata(result)
    if design_checks.compute_geometry_immutable_sha256(result.geometry_running) != frozen_sha256:
        raise RuntimeError("Post-metadata geometry immutability violated inside design_propeller!")

    if write_dossier and out_dir is not None:
        dos_files = dossier.generate_dossier(result, out_dir)
        result.cad_files.update(dos_files)

    return result
