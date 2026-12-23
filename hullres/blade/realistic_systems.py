"""
realistic_systems.py — Universal First-Principles Marine Propulsion System Envelope Engine.

Inspects any hull's dimensionless hydrostatics/features and mission regime to classify the vessel into
one of 7 canonical marine propulsion archetypes and enforce shipyard / propulsor-house engineering laws:
1. ``naval_combatant``       — Destroyer / Frigate / Corvette (Dual-Point Flank MCR Scantlings + Quiet Cruise)
2. ``naval_opv_survey``      — OPV / Coast Guard / Survey & Research (Pursuit MCR + Quiet Patrol/Survey)
3. ``merchant_slow_full``    — Tanker / Bulk Carrier / General Cargo (100% SMCR + Keel Grounding Clearance)
4. ``merchant_fast_fine``    — Container / LNG / Ro-Pax / Cruise (High-Area SMCR + Low Hull Pulse)
5. ``tug_offshore_workboat`` — Escort Tug / AHTS / Trawler (Dual-Point J=0 MCR Bollard + Free-Running Transit)
6. ``ice_polar_vessel``      — Finnish-Swedish Baltic Ice IC..IA Super / Polar (Ice-Torque + Tip Thickness)
7. ``subsurface_pumpjet``    — Decelerating Pumpjet 33 / Subsurface Propulsor (High-Solidity Rotor-Stator)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

G_ACC = 9.80665
KNOTS_PER_MS = 1.9438444924406

ARCHETYPE_IDS: Tuple[str, ...] = (
    "naval_combatant",
    "naval_opv_survey",
    "merchant_slow_full",
    "merchant_fast_fine",
    "tug_offshore_workboat",
    "ice_polar_vessel",
    "subsurface_pumpjet",
)

ARCHETYPE_LABELS: Dict[str, str] = {
    "naval_combatant": "Naval Surface Combatant (Destroyer / Frigate / Corvette)",
    "naval_opv_survey": "Naval OPV / Coast Guard / Quiet Survey & Research",
    "merchant_slow_full": "Full-Form Merchant (Tanker / Bulk Carrier / General Cargo)",
    "merchant_fast_fine": "Fine-Form Fast Merchant (Container / LNG / Ro-Pax / Cruise)",
    "tug_offshore_workboat": "Tug / AHTS / Offshore Workboat (Bollard + Transit)",
    "ice_polar_vessel": "Ice-Class / Polar Vessel (Finnish-Swedish IC..IA Super)",
    "subsurface_pumpjet": "Subsurface / Decelerating Pumpjet Propulsor",
}


def normalize_realistic_envelope_mode(val: Optional[str]) -> str:
    """Normalize ``realistic_envelope_mode`` selector string."""
    raw = str(val or "auto").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in ("", "auto", "automatic", "default"):
        return "auto"
    if raw in ("manual_strict", "manual", "off", "none", "disabled", "strict"):
        return "manual_strict"
    aliases = {
        "naval": "naval_combatant",
        "combatant": "naval_combatant",
        "destroyer": "naval_combatant",
        "frigate": "naval_combatant",
        "opv": "naval_opv_survey",
        "survey": "naval_opv_survey",
        "research": "naval_opv_survey",
        "high_speed_craft": "naval_opv_survey",
        "hsc": "naval_opv_survey",
        "patrol": "naval_opv_survey",
        "fast_patrol": "naval_opv_survey",
        "tanker": "merchant_slow_full",
        "bulker": "merchant_slow_full",
        "cargo_full": "merchant_slow_full",
        "container": "merchant_fast_fine",
        "container_fast_cargo": "merchant_fast_fine",
        "lng": "merchant_fast_fine",
        "ropax": "merchant_fast_fine",
        "ferry_ropax": "merchant_fast_fine",
        "ferry_cruise": "merchant_fast_fine",
        "twin_screw_ferry_cruise": "merchant_fast_fine",
        "cruise": "merchant_fast_fine",
        "tug": "tug_offshore_workboat",
        "offshore_tug": "tug_offshore_workboat",
        "offshore_tug_workboat": "tug_offshore_workboat",
        "ahts": "tug_offshore_workboat",
        "workboat": "tug_offshore_workboat",
        "ice": "ice_polar_vessel",
        "ice_polar": "ice_polar_vessel",
        "icebreaker": "ice_polar_vessel",
        "polar": "ice_polar_vessel",
        "pumpjet": "subsurface_pumpjet",
        "subsurface": "subsurface_pumpjet",
    }
    if raw in ARCHETYPE_IDS:
        return raw
    return aliases.get(raw, "auto")


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if val is None:
            return default
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def extract_hull_and_regime_invariants(
    spec: Any,
    *,
    work_dir: Optional[str | Path] = None,
    hull_params: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract dimensionless hull form coefficients and operating invariants from ``spec``, ``work_dir``, or ``hull_params``."""
    hp: Dict[str, Any] = dict(hull_params or {})
    rr: Dict[str, Any] = {}
    if work_dir is not None:
        wd = Path(work_dir)
        hp_path = wd / "hydro" / "hull_params.json"
        rr_path = wd / "post" / "resistance_results.json"
        if not hp and hp_path.is_file():
            try:
                hp = json.loads(hp_path.read_text(encoding="utf-8"))
            except Exception:
                hp = {}
        if rr_path.is_file():
            try:
                rr = json.loads(rr_path.read_text(encoding="utf-8"))
            except Exception:
                rr = {}

    hyd = dict((rr.get("hydrostatics") or hp.get("hydrostatics")) or {})
    feat = dict((rr.get("features") or hp.get("features")) or {})
    lam = 1.0
    for cand_s in (
        ((rr.get("ittc78") or {}).get("scale")),
        ((hp.get("extrapolation") or {}).get("scale")),
        ((hp.get("scale") or {}).get("ratio") if isinstance(hp.get("scale"), Mapping) else hp.get("scale")),
    ):
        sv = _safe_float(cand_s)
        if sv is not None and sv > 1.0:
            lam = sv
            break

    lwl = _safe_float(getattr(spec, "hull_LWL_m", None))
    bwl = _safe_float(getattr(spec, "hull_BWL_m", None))
    t_m = _safe_float(getattr(spec, "hull_T_m", None))

    if lwl is None:
        l_raw = _safe_float(hyd.get("LWL") or hyd.get("LPP") or feat.get("LWL") or feat.get("L"))
        if l_raw is not None:
            lwl = l_raw * lam
    if bwl is None:
        b_raw = _safe_float(hyd.get("BWL") or hyd.get("B") or feat.get("BWL") or feat.get("B"))
        if b_raw is not None:
            bwl = b_raw * lam
    if t_m is None:
        t_raw = _safe_float(hyd.get("T") or feat.get("T_mid") or feat.get("T_max") or feat.get("T"))
        if t_raw is not None:
            t_m = t_raw * lam

    d_user = _safe_float(getattr(spec, "D_m", None))
    d_max_user = _safe_float(getattr(spec, "D_max_m", None))
    cond = spec.primary_condition
    vs = max(float(getattr(cond, "ship_speed_ms", 8.0) or 0.0), 0.0)
    n_prop = max(int(getattr(spec, "n_propellers", 1) or 1), 1)
    kind = str(getattr(spec, "kind", "fpp") or "fpp").strip().lower()
    ice_cls = str(getattr(spec, "ice_class", "none") or "none").strip().lower()
    urn_not = str(getattr(spec, "urn_notation", "DNV_SILENT_E") or "DNV_SILENT_E").strip().upper().replace("-", "_")
    noz = getattr(spec, "nozzle", None)
    noz_on = bool(getattr(noz, "enabled", False)) and str(getattr(noz, "profile", "none") or "none").strip().lower() != "none"
    noz_prof = str(getattr(noz, "profile", "none") or "none").strip() if noz_on else "none"
    bollard = bool(getattr(spec, "bollard_mode", False)) or str(getattr(spec, "operating_regime", "transit")).strip().lower() in ("bollard", "dual_point")
    cpp_prof = str(getattr(getattr(spec, "cpp_config", None), "mission_profile", "") or "").strip().lower()

    # Determine scale regime (preserve small model-scale benchmarks like P4119 D=0.305m, Ka 4-70 D=0.24m, Wigley D=0.13m)
    is_model = bool(
        (d_user is not None and 0.0 < d_user < 0.50)
        or (lwl is not None and 0.0 < lwl < 12.0 and (d_user is None or d_user < 0.80))
    )
    scale_regime = "model_scale" if is_model else "full_scale"

    # Estimate missing LWL / BWL / T cleanly when only partial hull specs were supplied
    d_ref = d_user or d_max_user or 4.0
    if t_m is None or t_m <= 0.05:
        if cpp_prof == "naval_combatant":
            t_m = d_ref / 0.835
        elif n_prop >= 2:
            t_m = d_ref / 0.76
        else:
            t_m = d_ref / 0.68
    if lwl is None or lwl <= 0.2:
        lwl = (23.0 * t_m) if (cpp_prof == "naval_combatant" or n_prop >= 2) else (18.5 * t_m)
    if bwl is None or bwl <= 0.1:
        bwl = (lwl / 7.45) if cpp_prof == "naval_combatant" else (lwl / 6.3)

    l_over_b = lwl / max(bwl, 1e-6)
    b_over_t = bwl / max(t_m, 1e-6)
    fn = vs / math.sqrt(max(G_ACC * lwl, 1e-6)) if vs > 0.01 else 0.0

    cb = _safe_float(hyd.get("CB") or hyd.get("Cb") or feat.get("CB") or feat.get("Cb"))
    cp = _safe_float(hyd.get("CP") or hyd.get("Cp") or feat.get("CP") or feat.get("Cp"))
    if cb is None:
        # Alexander / Ayre empirical block-coefficient relation from Froude number & L/B when hydrostatics unavailable
        w_eff = float(getattr(cond, "wake_fraction_eff", 0.20) or 0.20)
        if cpp_prof == "naval_combatant" or (l_over_b >= 7.0 and n_prop >= 2 and w_eff <= 0.12):
            cb = 0.506
        elif fn > 0.05:
            cb = float(np.clip(1.06 - 1.68 * fn - 0.015 * max(l_over_b - 6.0, 0.0), 0.44, 0.84))
        else:
            cb = float(np.clip(0.54 + 0.65 * w_eff, 0.48, 0.83))
    if cp is None:
        cm_est = float(np.clip(0.80 + 0.18 * cb, 0.78, 0.995))
        cp = float(np.clip(cb / cm_est, 0.52, 0.86))

    transom_imm = bool(
        (_safe_float(feat.get("transom_area_ratio") or feat.get("transom_immersion_m") or feat.get("transom_immersion_over_T"), 0.0) or 0.0) > 0.02
        or (cb <= 0.56 and fn >= 0.25)
    )
    bulb_or_dome = bool(
        feat.get("has_bulb")
        or feat.get("has_sonar_dome")
        or (_safe_float(feat.get("bulb_area_ratio") or feat.get("sonar_dome_protrusion_m"), 0.0) or 0.0) > 0.01
        or cpp_prof == "naval_combatant"
    )

    return {
        "L_WL_m": float(lwl),
        "B_WL_m": float(bwl),
        "T_m": float(t_m),
        "C_B": float(cb),
        "C_P": float(cp),
        "L_over_B": float(l_over_b),
        "B_over_T": float(b_over_t),
        "Fn": float(fn),
        "V_S_ms": float(vs),
        "V_S_kn": float(vs * KNOTS_PER_MS),
        "n_propellers": int(n_prop),
        "kind": kind,
        "ice_class": ice_cls,
        "urn_notation": urn_not,
        "nozzle_enabled": noz_on,
        "nozzle_profile": noz_prof,
        "bollard_mode": bollard,
        "cpp_mission_profile": cpp_prof,
        "transom_immersed": transom_imm,
        "bulb_or_sonar_dome": bulb_or_dome,
        "scale_regime": scale_regime,
    }


def classify_vessel_archetype(
    invariants: Mapping[str, Any],
    *,
    requested_mode: str = "auto",
    shaft_immersion_m: float = 4.5,
) -> Tuple[str, str]:
    """Classify any hull + mission into one of the 7 canonical archetypes and explain the physical trigger."""
    mode = normalize_realistic_envelope_mode(requested_mode)
    if mode in ARCHETYPE_IDS:
        return mode, f"Explicit archetype selection ({mode})"

    noz_prof = str(invariants.get("nozzle_profile", "none")).lower()
    ice_cls = str(invariants.get("ice_class", "none")).lower()
    bollard = bool(invariants.get("bollard_mode", False))
    urn_not = str(invariants.get("urn_notation", "DNV_SILENT_E")).upper()
    cpp_prof = str(invariants.get("cpp_mission_profile", "")).lower()
    cb = float(invariants.get("C_B", 0.65))
    lb = float(invariants.get("L_over_B", 6.2))
    fn = float(invariants.get("Fn", 0.20))
    t_m = max(float(invariants.get("T_m", 6.0)), 0.1)
    n_prop = int(invariants.get("n_propellers", 1))
    transom = bool(invariants.get("transom_immersed", False))
    dome = bool(invariants.get("bulb_or_sonar_dome", False))

    lwl_m = float(invariants.get("L_WL_m", 100.0))

    # 1. Subsurface / Pumpjet 33
    if (
        noz_prof in ("33", "33_decel", "pumpjet", "pumpjet_33")
        and not (urn_not in ("DNV_SILENT_R", "ICES_209") and shaft_immersion_m <= 1.8 * t_m)
    ) or (shaft_immersion_m > 2.25 * t_m and t_m > 1.0):
        return "subsurface_pumpjet", f"Decelerating shroud / deep submergence (profile={noz_prof}, h/T={shaft_immersion_m/t_m:.2f})"

    # 2. Ice / Polar Vessel
    if ice_cls not in ("none", "", "false", "0"):
        return "ice_polar_vessel", f"Active ice class ({ice_cls.upper()}) requiring ice-torque pyramid & reinforced outer t/c"

    # 3. Naval OPV / Survey & Research (ultra-quiet ICES 209 / SILENT-R evaluated before workboat nozzle check)
    if urn_not in ("DNV_SILENT_R", "ICES_209") and not bollard:
        return "naval_opv_survey", f"Ultra-quiet underwater radiated noise notation ({urn_not})"

    # 4. Tug / Offshore / Workboat (excluding >125 m ocean-going tankers/bulkers unless static bollard / offshore_tug)
    if bollard or cpp_prof == "offshore_tug" or (noz_prof in ("19a", "37") and lwl_m <= 125.0):
        return "tug_offshore_workboat", f"High-thrust towing / Kort nozzle regime (bollard={bollard}, nozzle={noz_prof})"

    # 5. Naval Combatant (slender L/B >= 6.8, fine C_B <= 0.56, twin-screw / Fn >= 0.25 / sonar dome / transom, or naval_combatant profile)
    if (
        cpp_prof == "naval_combatant"
        or (lb >= 6.8 and cb <= 0.56 and (n_prop >= 2 or fn >= 0.25 or dome or transom))
        or (cb <= 0.53 and fn >= 0.26 and (n_prop >= 2 or transom))
    ):
        return "naval_combatant", f"Slender high-Fn naval combatant form (L/B={lb:.2f}, C_B={cb:.3f}, Fn={fn:.3f}, twin={n_prop >= 2})"

    # 6. Naval OPV / Coast Guard / Survey (0.48 <= C_B <= 0.62 moderate patrol form, L_WL <= 135 m)
    if 0.48 <= cb <= 0.62 and lwl_m <= 135.0 and ((n_prop >= 2 and lb >= 5.4) or (cb <= 0.57 and fn >= 0.23)):
        return "naval_opv_survey", f"Medium-slenderness patrol / OPV hull (L/B={lb:.2f}, C_B={cb:.3f}, Fn={fn:.3f})"

    # 7. Slow Full-Form Merchant vs. Fast Fine-Form Merchant
    if cb >= 0.72 or (fn <= 0.20 and cb >= 0.66):
        return "merchant_slow_full", f"Full-form displacement cargo/tanker/bulker (C_B={cb:.3f}, Fn={fn:.3f})"

    return "merchant_fast_fine", f"Fine-to-medium fast merchant hull (C_B={cb:.3f}, Fn={fn:.3f}, L/B={lb:.2f})"


def _burrill_keller_mcr_area_ratio(
    *,
    Z: int,
    D_m: float,
    T_shaft_N: float,
    rpm_mcr: float,
    V_A_mcr_ms: float,
    h_shaft_m: float,
    rho: float = 1025.9,
    p_atm: float = 101_325.0,
    p_vap: float = 1_705.0,
    n_propellers: int = 1,
    tau_burrill_cap: float = 0.28,
) -> Tuple[float, float]:
    """Evaluate first-principles Keller + Burrill upper-limit cavitation ceiling ``AE/A0`` at 100% MCR."""
    dp_stat = max(p_atm + rho * G_ACC * max(h_shaft_m - 0.35 * D_m, 0.25) - p_vap, 5_000.0)
    k_keller = 0.05 if n_propellers >= 2 else 0.20
    ae_keller = ((1.3 + 0.3 * float(Z)) * max(T_shaft_N, 1.0)) / max(dp_stat * (D_m ** 2), 1.0) + k_keller

    n_rps = max(rpm_mcr / 60.0, 0.05)
    vr_07 = math.hypot(max(V_A_mcr_ms, 0.2), 0.70 * math.pi * n_rps * D_m)
    q_07 = max(0.5 * rho * (vr_07 ** 2), 10.0)
    sigma_07_mcr = dp_stat / q_07
    # Burrill 5%-10% back-cavitation ceiling tau_c <= 0.30 * sigma_07^0.62 for shock-free Eppler/NACA66 sections
    tau_allow = max(tau_burrill_cap * (max(sigma_07_mcr, 0.08) ** 0.60), 0.055)
    ap_req = max(T_shaft_N, 1.0) / max(q_07 * tau_allow, 1.0)
    a0 = max(0.25 * math.pi * (D_m ** 2), 1e-6)
    ae_burrill = (ap_req / a0) / 0.84
    return float(max(0.55 * ae_keller + 0.45 * ae_burrill, 0.42)), float(sigma_07_mcr)


def build_realistic_propulsion_envelope(
    spec: Any,
    *,
    work_dir: Optional[str | Path] = None,
    hull_params: Optional[Mapping[str, Any]] = None,
    stern_counter_z_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute the complete 7-archetype realistic propulsion envelope (D/T, stern/keel clearances,
    100% MCR structural/area sizing point, Service/Cruise optimization point, and outer t/c floor).
    """
    req_mode = normalize_realistic_envelope_mode(getattr(spec, "realistic_envelope_mode", "auto"))
    cond = spec.primary_condition
    h_shaft_in = float(getattr(cond, "shaft_immersion_m", 4.5) or 4.5)
    inv = extract_hull_and_regime_invariants(spec, work_dir=work_dir, hull_params=hull_params)
    archetype, reason = classify_vessel_archetype(inv, requested_mode=req_mode, shaft_immersion_m=h_shaft_in)

    t_ship = max(float(inv["T_m"]), 0.05)
    lwl = max(float(inv["L_WL_m"]), 0.5)
    vs_cruise = max(float(inv["V_S_ms"]), 0.0)
    n_prop = int(inv["n_propellers"])
    is_cpp = str(inv["kind"]) == "cpp"
    has_duct = bool(inv["nozzle_enabled"])
    rho = float(getattr(cond, "rho", 1025.9) or 1025.9)
    p_atm = float(getattr(cond, "p_atm", 101_325.0) or 101_325.0)
    p_vap = float(getattr(cond, "p_vapour", 1_705.0) or 1_705.0)
    w_eff = float(getattr(cond, "wake_fraction_eff", 0.20) or 0.0)
    t_ded = float(getattr(cond, "thrust_deduction", 0.15) or 0.0)
    t_cruise_N = max(float(getattr(cond, "thrust_req_N", 150_000.0) or 150_000.0), 10.0)

    # Archetype-specific shipyard laws
    if archetype == "naval_combatant":
        dt_min, dt_target, dt_max = 0.78, 0.8358, 0.85
        c_tip_min = 0.28
        keel_clear_min = -0.32  # Twin open-strut shafting protected by deeper bow sonar dome
        z_rec = 5
        ae_bounds = (0.72, 0.78)
        toc_outer_floor = 0.040
        t_tip_over_d_floor = 0.0042
        dp_limit_kpa = 1.8
        skew_bounds = (23.0, 28.0) if is_cpp else (30.0, 36.0)
    elif archetype == "naval_opv_survey":
        dt_min, dt_target, dt_max = 0.74, 0.78, 0.82
        c_tip_min = 0.26
        keel_clear_min = +0.04
        z_rec = 5
        ae_bounds = (0.60, 0.70)
        toc_outer_floor = 0.038
        t_tip_over_d_floor = 0.0040
        dp_limit_kpa = 1.5
        skew_bounds = (22.0, 27.0) if is_cpp else (28.0, 34.0)
    elif archetype == "merchant_slow_full":
        dt_min, dt_target, dt_max = 0.62, 0.665, 0.71
        c_tip_min = 0.22
        keel_clear_min = +0.04
        z_rec = 4
        ae_bounds = (0.45, 0.56)
        toc_outer_floor = 0.035
        t_tip_over_d_floor = 0.0032
        dp_limit_kpa = 2.5
        skew_bounds = (18.0, 25.0) if is_cpp else (20.0, 28.0)
    elif archetype == "merchant_fast_fine":
        dt_min, dt_target, dt_max = 0.65, 0.71, 0.76
        c_tip_min = 0.24
        keel_clear_min = +0.04
        z_rec = 5
        z_hint_m = int(getattr(spec, "Z", None) or z_rec)
        ae_bounds = (0.74, 0.94) if z_hint_m >= 6 else (0.68, 0.86)
        toc_outer_floor = 0.036
        t_tip_over_d_floor = 0.0035
        dp_limit_kpa = 1.8
        skew_bounds = (22.0, 27.0) if is_cpp else (28.0, 36.0)
    elif archetype == "tug_offshore_workboat":
        dt_min, dt_target, dt_max = 0.65, 0.72, 0.78
        c_tip_min = 0.24 if has_duct else 0.20
        keel_clear_min = +0.04
        z_rec = 4
        ae_bounds = (0.65, 0.80)
        toc_outer_floor = 0.045
        t_tip_over_d_floor = 0.0050
        dp_limit_kpa = 3.0
        skew_bounds = (8.0, 13.5) if has_duct else (16.0, 24.0)
    elif archetype == "ice_polar_vessel":
        dt_min, dt_target, dt_max = 0.60, 0.66, 0.72
        c_tip_min = 0.24
        keel_clear_min = +0.05
        z_rec = 4
        ae_bounds = (0.55, 0.72)
        ice_norm = str(inv.get("ice_class", "ia_super") or "ia_super").strip().lower().replace("-", "_").replace(" ", "_")
        _ice_floor_map = {
            "ic": (0.046, 0.0065),
            "1c": (0.046, 0.0065),
            "ib": (0.048, 0.0074),
            "1b": (0.048, 0.0074),
            "ia": (0.050, 0.0082),
            "1a": (0.050, 0.0082),
            "ia_super": (0.052, 0.0090),
            "iasuper": (0.052, 0.0090),
            "1a_super": (0.052, 0.0090),
            "pc7": (0.049, 0.0078),
            "pc_7": (0.049, 0.0078),
            "pc6": (0.052, 0.0088),
            "pc_6": (0.052, 0.0088),
            "pc5": (0.054, 0.0095),
            "pc_5": (0.054, 0.0095),
            "pc4": (0.056, 0.0102),
            "pc_4": (0.056, 0.0102),
            "pc3": (0.058, 0.0108),
            "pc_3": (0.058, 0.0108),
            "pc2": (0.060, 0.0114),
            "pc_2": (0.060, 0.0114),
            "pc1": (0.062, 0.0120),
            "pc_1": (0.062, 0.0120),
        }
        toc_outer_floor, t_tip_over_d_floor = _ice_floor_map.get(ice_norm, (0.052, 0.0090))
        dp_limit_kpa = 3.0
        _high_ice_skew_18 = {"ia_super", "iasuper", "1a_super", "pc1", "pc_1", "pc2", "pc_2", "pc3", "pc_3", "pc4", "pc_4", "pc5", "pc_5"}
        skew_bounds = (8.0, 18.0) if ice_norm in _high_ice_skew_18 else (8.0, 20.0)
    else:  # subsurface_pumpjet
        dt_min, dt_target, dt_max = 0.52, 0.62, 0.72
        c_tip_min = 0.35
        keel_clear_min = +0.08
        z_rec = 7 if not is_cpp else 5
        ae_bounds = (0.72, 0.88)
        toc_outer_floor = 0.042
        t_tip_over_d_floor = 0.0048
        dp_limit_kpa = 1.2
        skew_bounds = (12.0, 22.0)

    is_model = inv["scale_regime"] == "model_scale"
    lock_d = bool(getattr(spec, "lock_user_diameter", False)) or (req_mode == "manual_strict") or is_model

    d_user = _safe_float(getattr(spec, "D_m", None))
    d_rec = round(dt_target * t_ship, 2) if not is_model else (d_user or round(dt_target * t_ship, 4))
    if lock_d and d_user is not None and d_user > 0.0:
        d_applied = float(d_user)
        diameter_adjusted = False
    elif d_user is None or d_user <= 0.0:
        d_applied = float(d_rec)
        diameter_adjusted = True
    else:
        dt_user = d_user / t_ship
        if dt_user > dt_max + 1e-4 or dt_user < dt_min - 1e-4:
            # Cap oversized D/T > dt_max to realistic shipyard target (e.g. 0.835*T = 5.14 m on T = 6.15 m)
            d_applied = float(d_rec if dt_user > dt_max else max(d_user, dt_min * t_ship))
            diameter_adjusted = abs(d_applied - d_user) > 1.0e-3
        else:
            d_applied = float(d_user)
            diameter_adjusted = False

    Z_use = int(getattr(spec, "Z", None) or z_rec)
    if not lock_d and archetype == "naval_combatant" and getattr(spec, "Z", None) is None:
        Z_use = 5

    # Resolve vertical shaft position & stern-counter tip clearance c_tip / D >= c_tip_min
    hull_topo = str(getattr(spec, "hull_topology", "") or "").strip().lower()
    is_submerged = (
        archetype == "subsurface_pumpjet"
        or hull_topo in ("submerged", "submarine", "auv", "uuv", "subsurface")
        or h_shaft_in > 1.15 * t_ship
    )
    dc_in = list(getattr(spec, "disk_center_cfd_m", [0.0, 0.0, -h_shaft_in]))
    z_shaft = float(dc_in[2]) if len(dc_in) >= 3 else -h_shaft_in
    if is_submerged and abs(z_shaft - (-4.5)) < 1.0e-6 and h_shaft_in > 4.6:
        z_shaft = -h_shaft_in
    z_keel = -t_ship
    r_outer_fac = 0.57 if has_duct else 0.50

    if (not is_model) and req_mode != "manual_strict" and (not is_submerged):
        if keel_clear_min > 0.0:
            z_min_keel = z_keel + keel_clear_min * d_applied + r_outer_fac * d_applied
            if z_shaft < z_min_keel:
                z_shaft = z_min_keel
        else:
            z_min_dome = z_keel + keel_clear_min * d_applied + r_outer_fac * d_applied
            if z_shaft < z_min_dome:
                z_shaft = z_min_dome

        if stern_counter_z_m is not None and not has_duct:
            z_max_counter = float(stern_counter_z_m) - (0.50 + c_tip_min) * d_applied
            if keel_clear_min <= 0.0:
                z_shaft = max(min(z_shaft, z_max_counter), z_keel + keel_clear_min * d_applied + 0.50 * d_applied)
            elif z_max_counter >= z_keel + (keel_clear_min + r_outer_fac) * d_applied:
                z_shaft = min(z_shaft, z_max_counter)

    if is_submerged:
        h_shaft_eff = max(0.15, h_shaft_in, -z_shaft if z_shaft < 0.0 else 0.0)
    else:
        h_shaft_eff = max(0.15, -z_shaft if z_shaft < 0.0 else h_shaft_in)
    if stern_counter_z_m is not None and not is_submerged:
        tip_clear_m = max(float(stern_counter_z_m) - (z_shaft + 0.50 * d_applied), 0.08 * d_applied)
    else:
        tip_clear_m = c_tip_min * d_applied

    # Resolve Service / Cruise RPM & Machinery (D, RPM, V_S) Compatibility in 'auto' mode
    rpm_in = _safe_float(getattr(cond, "shaft_rpm", None))
    va_cruise = max(vs_cruise * (1.0 - w_eff), 0.25)
    eng_mode = str(getattr(getattr(spec, "engine", None), "mode", "free_rpm") or "free_rpm").strip().lower()
    rpm_strictly_locked = (
        is_model
        or req_mode == "manual_strict"
        or (lock_d and eng_mode in ("fixed_mcr", "locked", "fixed_rpm"))
    )

    def _solve_optimal_rpm(va_ms: float, t_shaft_n: float, pd_tgt: float, v_tip_ceil: float) -> float:
        # From KT ~ 0.465 * (P/D - 1.04 * J) => a * (1/n)^2 + b * (1/n) - pd_tgt = 0
        b_q = 1.04 * max(va_ms, 0.20) / max(d_applied, 0.05)
        a_q = 2.15 * max(t_shaft_n, 1.0) / max(rho * (d_applied ** 4), 1.0e-6)
        disc = max(b_q * b_q + 4.0 * a_q * pd_tgt, 1.0e-9)
        inv_n = (-b_q + math.sqrt(disc)) / max(2.0 * a_q, 1.0e-9)
        rpm_q = 60.0 / max(inv_n, 1.0e-4)
        rpm_tip_lim = 60.0 * v_tip_ceil / (math.pi * max(d_applied, 0.05))
        return float(np.clip(min(rpm_q, rpm_tip_lim), 45.0, 2400.0))

    if archetype == "merchant_slow_full":
        pd_win_lo, pd_win_tgt, pd_win_hi, v_tip_max_srv = 0.68, 0.80, 1.08, 34.0
    elif archetype in ("naval_combatant", "naval_opv_survey"):
        pd_win_lo, pd_win_tgt, pd_win_hi, v_tip_max_srv = 0.84, 1.16, 1.36, 36.0
    elif archetype == "subsurface_pumpjet":
        pd_win_lo, pd_win_tgt, pd_win_hi, v_tip_max_srv = 0.92, 1.18, 1.35, 36.0
    elif float(inv["V_S_kn"]) >= 28.0:
        pd_win_lo, pd_win_tgt, pd_win_hi, v_tip_max_srv = 0.95, 1.25, 1.40, 46.5
    elif archetype == "tug_offshore_workboat":
        pd_win_lo, pd_win_tgt, pd_win_hi, v_tip_max_srv = 0.78, 1.00, 1.20, 36.0
    else:
        pd_win_lo, pd_win_tgt, pd_win_hi, v_tip_max_srv = 0.78, 1.08, 1.28, 38.5

    rpm_auto_matched = False
    is_static_bollard_cond = bool(inv["bollard_mode"]) and vs_cruise < 0.5
    if rpm_in is not None and rpm_in > 0.0:
        if diameter_adjusted and d_user is not None and d_user > 0.1 and not lock_d:
            # Preserve advance-ratio / thrust-loading similarity when D changes from D_user to D_applied (e.g. DTMB 5415 6.15 -> 5.14 m)
            rpm_cand = float(rpm_in * ((d_user / d_applied) ** 1.15))
            rpm_auto_matched = abs(rpm_cand - rpm_in) > 0.25
        else:
            rpm_cand = float(rpm_in)

        if (not rpm_strictly_locked) and (not is_static_bollard_cond):
            n_c = max(rpm_cand / 60.0, 1.0e-3)
            j_c = va_cruise / max(n_c * d_applied, 1.0e-4)
            kt_c = t_cruise_N / max(rho * (n_c ** 2) * (d_applied ** 4), 1.0e-6)
            pd_est_c = 1.04 * j_c + 2.15 * kt_c
            v_tip_c = math.pi * n_c * d_applied
            j_hi_win = 1.24 if float(inv["V_S_kn"]) >= 28.0 else 1.15
            if pd_est_c > pd_win_hi or pd_est_c < pd_win_lo or j_c > j_hi_win or j_c < 0.28 or v_tip_c > v_tip_max_srv * 1.03:
                rpm_service = _solve_optimal_rpm(va_cruise, t_cruise_N, pd_win_tgt, v_tip_max_srv)
                rpm_auto_matched = abs(rpm_service - float(rpm_in)) > 0.5
            else:
                rpm_service = rpm_cand
        else:
            rpm_service = rpm_cand
    else:
        if is_static_bollard_cond:
            rpm_service = float(np.clip(60.0 * math.sqrt(t_cruise_N / max(0.36 * rho * (d_applied ** 4), 1.0e-6)), 55.0, 1800.0))
        else:
            rpm_service = _solve_optimal_rpm(va_cruise, t_cruise_N, pd_win_tgt, v_tip_max_srv)
        rpm_auto_matched = True

    eta_0_est = 0.70 if not has_duct else 0.62
    pd_service_kw = (t_cruise_N * va_cruise / max(eta_0_est, 0.35)) / 1000.0

    # Construct 100% MCR Structural & Blade-Area Sizing Point across all 7 archetypes
    sea_mrg = float(getattr(getattr(spec, "engine", None), "sea_margin", 0.15) or 0.15)
    eng_mrg = float(getattr(getattr(spec, "engine", None), "engine_margin", 0.10) or 0.10)
    eta_s = float(getattr(getattr(spec, "engine", None), "shaft_efficiency", 0.99) or 0.99)

    if archetype == "naval_combatant" and not is_model:
        v_flank_ms = max(vs_cruise, 0.41 * math.sqrt(G_ACC * lwl))
        fn_mcr = v_flank_ms / math.sqrt(G_ACC * lwl)
        rv = v_flank_ms / max(vs_cruise, 1.0)
        # Havelock/Taylor high-Fn primary wave-making hump (Fn ~ 0.28 -> 0.41) + full-load combat sea margin
        fn_c = max(float(inv["Fn"]), 0.15)
        k_wave_hump = (1.0 + 21.5 * (max(fn_mcr - 0.25, 0.0) ** 1.45)) / max(1.0 + 21.5 * (max(fn_c - 0.25, 0.0) ** 1.45), 1.0)
        k_wave_hump = float(np.clip(k_wave_hump * 1.15, 1.0, 2.55))
        t_mcr_N = t_cruise_N * (rv ** 2) * k_wave_hump
        va_mcr = v_flank_ms * (1.0 - 0.85 * w_eff)
        rpm_mcr = rpm_service * max(rv * (k_wave_hump ** 0.36), 1.0)
        u_tip_cap_rpm = 60.0 * 50.0 / (math.pi * max(d_applied, 0.5))
        rpm_mcr = min(rpm_mcr, u_tip_cap_rpm)
        pd_mcr_kw = (t_mcr_N * va_mcr / 0.685) / 1000.0
        mcr_label = f"100% Flank Sprint MCR ({v_flank_ms * KNOTS_PER_MS:.1f} kn, Fn={fn_mcr:.3f})"
        srv_label = f"Quiet Acoustic Cruise ({vs_cruise * KNOTS_PER_MS:.1f} kn, DNV SILENT-E)"
    elif archetype == "naval_opv_survey" and not is_model:
        v_pursuit_ms = max(vs_cruise, 0.33 * math.sqrt(G_ACC * lwl))
        fn_mcr = v_pursuit_ms / math.sqrt(G_ACC * lwl)
        rv = v_pursuit_ms / max(vs_cruise, 1.0)
        k_wave = float(np.clip(1.0 + 3.2 * (max(fn_mcr - max(float(inv["Fn"]), 0.18), 0.0) ** 1.3), 1.0, 1.85)) * 1.12
        t_mcr_N = t_cruise_N * (rv ** 2) * k_wave
        va_mcr = v_pursuit_ms * (1.0 - 0.90 * w_eff)
        rpm_mcr = rpm_service * max(rv * (k_wave ** 0.34), 1.0)
        v_flank_ms = v_pursuit_ms
        pd_mcr_kw = (t_mcr_N * va_mcr / 0.68) / 1000.0
        mcr_label = f"100% Pursuit Sprint MCR ({v_pursuit_ms * KNOTS_PER_MS:.1f} kn)"
        srv_label = f"Quiet Patrol / Survey Cruise ({vs_cruise * KNOTS_PER_MS:.1f} kn)"
    elif archetype == "tug_offshore_workboat":
        v_flank_ms = float(getattr(spec, "transit_speed_ms", 6.5) or 6.5)
        fn_mcr = v_flank_ms / math.sqrt(max(G_ACC * lwl, 1e-6))
        bp_req = _safe_float(getattr(spec, "bollard_pull_req_kN", None))
        if bp_req is not None and bp_req > 0.0:
            t_mcr_N = (1000.0 * bp_req) / (n_prop * max(1.0 - float(getattr(spec, "bollard_deduction_t", 0.04)), 0.5))
        else:
            t_mcr_N = max(t_cruise_N * 1.35, t_cruise_N)
        a0_d = max(0.25 * math.pi * (d_applied ** 2), 1e-4)
        va_mcr = 0.55 * math.sqrt(t_mcr_N / max(rho * a0_d, 1.0))
        rpm_mcr = max(rpm_service * 1.04, 60.0 * math.sqrt(t_mcr_N / max(0.38 * rho * (d_applied ** 4), 1e-6)))
        pd_mcr_kw = (t_mcr_N ** 1.5) / max(math.sqrt(2.0 * rho * a0_d) * (0.74 if has_duct else 0.58) * 1000.0, 1.0)
        mcr_label = "100% MCR Static Bollard Pull (J = 0)"
        srv_label = f"Free-Running Transit ({v_flank_ms * KNOTS_PER_MS:.1f} kn)"
    else:
        # Merchant Slow Full / Merchant Fast Fine / Ice Polar / Subsurface Pumpjet: 100% SMCR (+Sea + Engine + Light-Running)
        smcr_fac = (1.0 + sea_mrg) / max(1.0 - eng_mrg, 0.65)
        v_flank_ms = vs_cruise * (smcr_fac ** (1.0 / 3.0))
        fn_mcr = v_flank_ms / math.sqrt(max(G_ACC * lwl, 1e-6))
        t_mcr_N = t_cruise_N * smcr_fac
        va_mcr = max(va_cruise * 1.03, 0.3)
        lr_mrg = float(getattr(getattr(spec, "engine", None), "light_running_margin", 0.035) or 0.035)
        rpm_mcr = rpm_service * (1.0 + lr_mrg) * (smcr_fac ** 0.22)
        pd_mcr_kw = pd_service_kw * smcr_fac
        mcr_label = (
            f"100% MCR + Baltic Ice ({inv['ice_class'].upper()})"
            if archetype == "ice_polar_vessel"
            else "100% SMCR (+Sea Margin + Engine Margin)"
        )
        srv_label = f"NCR Service Speed ({vs_cruise * KNOTS_PER_MS:.1f} kn)"

    pb_mcr_kw = pd_mcr_kw / max(eta_s, 0.85)
    ae_bk_mcr, sigma_07_mcr = _burrill_keller_mcr_area_ratio(
        Z=Z_use,
        D_m=d_applied,
        T_shaft_N=t_mcr_N,
        rpm_mcr=rpm_mcr,
        V_A_mcr_ms=va_mcr,
        h_shaft_m=h_shaft_eff,
        rho=rho,
        p_atm=p_atm,
        p_vap=p_vap,
        n_propellers=n_prop,
    )
    if is_model or req_mode == "manual_strict":
        ae_min_req, ae_max_req = 0.42, 0.95
        ae_target = float(np.clip(ae_bk_mcr, ae_min_req, ae_max_req))
    elif archetype == "merchant_slow_full":
        # Preserve slender, high-efficiency AE/A0 ~ 0.46..0.56 on slow deep-draft tankers/bulkers without +0.02 inflation
        ae_min_req, ae_max_req = ae_bounds
        ae_target = float(np.clip(ae_bk_mcr, ae_min_req, ae_max_req))
        ae_min_req = float(np.clip(min(ae_bk_mcr, ae_target), ae_bounds[0], ae_bounds[1] - 0.02))
    else:
        ae_min_req, ae_max_req = ae_bounds
        # CPP spherical palm zero-pitch clearance naturally bounds practical AE/A0 by Z
        if is_cpp:
            cpp_geom_cap = min(0.76, 0.152 * float(Z_use))
            ae_max_req = min(ae_max_req, max(cpp_geom_cap, ae_min_req + 0.02))
        ae_target = float(np.clip(max(ae_bk_mcr, ae_min_req + 0.02), ae_min_req, ae_max_req))

    # Explicit free-running Transit Design Point (essential for bollard+transit CPP permanent blade casting!)
    if archetype == "tug_offshore_workboat" or is_static_bollard_cond:
        v_tr_ms = max(float(getattr(spec, "transit_speed_ms", 6.5) or 6.5), vs_cruise if vs_cruise >= 2.5 else 6.5)
        w_tr_eff = float(w_eff if (vs_cruise >= 2.5 and w_eff > 0.01) else (0.12 if n_prop >= 2 else 0.18))
        t_ded_tr = float(t_ded if (vs_cruise >= 2.5 and t_ded > 0.01) else (0.10 if n_prop >= 2 else 0.15))
        va_tr_ms = max(v_tr_ms * (1.0 - w_tr_eff), 0.5)
        tr_kn_spec = _safe_float(getattr(spec, "transit_thrust_req_kN", None))
        if tr_kn_spec is not None and tr_kn_spec > 0.0:
            t_tr_shaft_N = (1000.0 * float(tr_kn_spec)) / float(n_prop)
        elif vs_cruise >= 2.5:
            t_tr_shaft_N = float(t_cruise_N)
        else:
            # Typical tug/AHTS 12.5-kn free-running resistance per shaft is ~26-30% of full static bollard pull
            t_tr_shaft_N = max(0.28 * float(t_mcr_N), 25_000.0)
        rpm_tr = _solve_optimal_rpm(va_tr_ms, t_tr_shaft_N, 1.02, 35.5)
        # Keep transit RPM within practical combinator band of bollard MCR RPM
        rpm_tr = float(np.clip(rpm_tr, 0.68 * rpm_mcr, 0.98 * rpm_mcr))
        j_tr = va_tr_ms / max((rpm_tr / 60.0) * d_applied, 1.0e-4)
        transit_design_point = {
            "label": f"Free-Running Transit Casting ({v_tr_ms * KNOTS_PER_MS:.1f} kn)",
            "speed_ms": round(v_tr_ms, 4),
            "speed_kn": round(v_tr_ms * KNOTS_PER_MS, 2),
            "V_A_ms": round(va_tr_ms, 4),
            "thrust_per_shaft_N": round(t_tr_shaft_N, 2),
            "thrust_per_shaft_kN": round(t_tr_shaft_N / 1000.0, 2),
            "rpm_transit": round(rpm_tr, 2),
            "wake_fraction_eff": round(w_tr_eff, 4),
            "thrust_deduction": round(t_ded_tr, 4),
            "J_target": round(j_tr, 4),
        }
    else:
        j_srv = va_cruise / max((rpm_service / 60.0) * d_applied, 1.0e-4)
        transit_design_point = {
            "label": srv_label,
            "speed_ms": round(vs_cruise, 4),
            "speed_kn": round(vs_cruise * KNOTS_PER_MS, 2),
            "V_A_ms": round(va_cruise, 4),
            "thrust_per_shaft_N": round(t_cruise_N, 2),
            "thrust_per_shaft_kN": round(t_cruise_N / 1000.0, 2),
            "rpm_transit": round(rpm_service, 2),
            "wake_fraction_eff": round(w_eff, 4),
            "thrust_deduction": round(t_ded, 4),
            "J_target": round(j_srv, 4),
        }

    dt_applied = d_applied / t_ship
    badge = (
        f"{ARCHETYPE_LABELS[archetype].split(' (')[0]} · "
        f"{mcr_label.split(' (')[0]} ({pd_mcr_kw / 1000.0:.1f} MW/shaft) + "
        f"{srv_label.split(' (')[0]} · D/T = {dt_applied:.3f} · AE/A0 = {ae_target:.2f}"
    )

    return {
        "archetype": archetype,
        "archetype_label": ARCHETYPE_LABELS[archetype],
        "classification_reason": reason,
        "mode": req_mode,
        "scale_regime": inv["scale_regime"],
        "enforced": bool((not is_model) and req_mode != "manual_strict"),
        "badge_summary": badge,
        "invariants": inv,
        "diameter_law": {
            "D_over_T_min": round(dt_min, 4),
            "D_over_T_target": round(dt_target, 4),
            "D_over_T_max": round(dt_max, 4),
            "D_user_m": d_user,
            "D_recommended_m": round(d_rec, 4),
            "D_applied_m": round(d_applied, 4),
            "D_over_T_applied": round(dt_applied, 4),
            "diameter_adjusted": bool(diameter_adjusted),
            "lock_user_diameter": bool(lock_d),
        },
        "clearances": {
            "tip_clearance_over_D_min": round(c_tip_min, 4),
            "keel_clearance_over_D_min": round(keel_clear_min, 4),
            "z_shaft_recommended_m": round(z_shaft, 4),
            "shaft_immersion_m": round(h_shaft_eff, 4),
            "tip_clearance_m": round(tip_clear_m, 4),
            "tip_clearance_over_D": round(tip_clear_m / max(d_applied, 1e-6), 4),
        },
        "mcr_structural_point": {
            "label": mcr_label,
            "speed_ms": round(v_flank_ms, 4),
            "speed_kn": round(v_flank_ms * KNOTS_PER_MS, 2),
            "Fn_mcr": round(fn_mcr, 4),
            "thrust_per_shaft_N": round(t_mcr_N, 2),
            "thrust_per_shaft_kN": round(t_mcr_N / 1000.0, 2),
            "V_A_mcr_ms": round(va_mcr, 4),
            "rpm_mcr": round(rpm_mcr, 2),
            "P_D_mcr_per_shaft_kW": round(pd_mcr_kw, 2),
            "P_B_mcr_per_shaft_kW": round(pb_mcr_kw, 2),
            "P_D_mcr_total_MW": round(n_prop * pd_mcr_kw / 1000.0, 3),
            "sigma_07R_mcr": round(sigma_07_mcr, 4),
            "ae_a0_burrill_keller_mcr": round(ae_bk_mcr, 4),
            "ae_a0_min": round(ae_min_req, 4),
            "ae_a0_max": round(ae_max_req, 4),
            "ae_a0_target": round(ae_target, 4),
            "toc_outer_floor": round(toc_outer_floor, 4),
            "t_tip_over_D_floor": round(t_tip_over_d_floor, 5),
        },
        "service_cruise_point": {
            "label": srv_label,
            "speed_ms": round(vs_cruise, 4),
            "speed_kn": round(vs_cruise * KNOTS_PER_MS, 2),
            "Fn_service": round(float(inv["Fn"]), 4),
            "thrust_per_shaft_N": round(t_cruise_N, 2),
            "thrust_per_shaft_kN": round(t_cruise_N / 1000.0, 2),
            "rpm_input": round(rpm_in, 3) if rpm_in is not None else None,
            "rpm_service": round(rpm_service, 3),
            "rpm_auto_matched": bool(rpm_auto_matched),
            "P_D_service_per_shaft_kW": round(pd_service_kw, 2),
            "max_pressure_pulse_kPa": round(dp_limit_kpa, 2),
            "skew_min_deg": round(skew_bounds[0], 2),
            "skew_max_deg": round(skew_bounds[1], 2),
            "recommended_Z": int(Z_use),
        },
        "transit_design_point": transit_design_point,
    }


def enforce_outer_foil_thickness_floor(
    geom: Any,
    *,
    toc_outer_floor: Optional[float] = None,
    t_tip_over_D_floor: float = 0.0,
    ice_class: Optional[str] = None,
) -> bool:
    """Enforce realistic foundry / naval shock / ice outer-blade thickness floor while guaranteeing
    strict spanwise physical thickness monotonicity (``dt_max / dr < 0``), C^2 fairness from root to tip
    without mid-outer bumps, statutory FSICR / IACS Polar tip thickness on ice-class rotors, and
    monotone non-increasing ``t/c`` (``d(t/c) / dr <= 0``, zero upward tip hook) on all non-ice propellers.
    """
    sts = getattr(geom, "stations", None)
    if not sts:
        return False

    meta_dict = dict(getattr(geom, "metadata", None) or {})
    ice_eff = str(ice_class if ice_class is not None else (meta_dict.get("ice_class") or "none")).strip().lower().replace("-", "_").replace(" ", "_")
    if ice_class is not None and ice_eff not in ("none", "", "false", "0"):
        meta_dict["ice_class"] = ice_eff
        geom.metadata = meta_dict

    _ice_defaults = {
        "ic": (0.046, 0.0065),
        "1c": (0.046, 0.0065),
        "ib": (0.048, 0.0074),
        "1b": (0.048, 0.0074),
        "ia": (0.050, 0.0082),
        "1a": (0.050, 0.0082),
        "ia_super": (0.052, 0.0090),
        "iasuper": (0.052, 0.0090),
        "1a_super": (0.052, 0.0090),
        "pc7": (0.049, 0.0078),
        "pc_7": (0.049, 0.0078),
        "pc6": (0.052, 0.0088),
        "pc_6": (0.052, 0.0088),
        "pc5": (0.054, 0.0095),
        "pc_5": (0.054, 0.0095),
        "pc4": (0.056, 0.0102),
        "pc_4": (0.056, 0.0102),
        "pc3": (0.058, 0.0110),
        "pc_3": (0.058, 0.0110),
        "pc2": (0.060, 0.0118),
        "pc_2": (0.060, 0.0118),
        "pc1": (0.062, 0.0125),
        "pc_1": (0.062, 0.0125),
    }
    if ice_eff not in ("none", "", "false", "0"):
        def_toc, def_tip = _ice_defaults.get(ice_eff, (0.052, 0.0090))
        toc_fl = max(float(toc_outer_floor or 0.0), def_toc)
        tip_d_fl = max(float(t_tip_over_D_floor or 0.0), def_tip)
    else:
        toc_fl = float(toc_outer_floor if toc_outer_floor is not None else 0.036)
        tip_d_fl = float(t_tip_over_D_floor or 0.0)

    D = max(float(geom.D_m), 1.0e-4)
    xh = float(getattr(geom, "hub_ratio", sts[0].r_over_R))
    n_st = len(sts)
    xr = np.array([float(s.r_over_R) for s in sts], dtype=float)
    u = np.clip((xr - xh) / max(1.0 - xh, 1.0e-6), 0.0, 1.0)
    c_arr = np.array([max(float(s.chord_m), 1.0e-6) for s in sts], dtype=float)
    t_orig = np.array([max(float(s.t_max_m), 1.0e-9) for s in sts], dtype=float)

    is_ice_tip = (
        ice_eff not in ("none", "", "false", "0")
        or tip_d_fl >= 0.0060
        or toc_fl >= 0.046
    )

    if toc_fl <= 0.0 and tip_d_fl <= 0.0:
        # Still guarantee strict dt_max/dr < 0 and non-ice d(t/c)/dr <= 0 if any station violates fairness
        t_target = t_orig.copy()
    elif is_ice_tip:
        # 1A. Ice-Class (FSICR IC..IA_Super & IACS Polar PC7..PC1):
        # Construct a smooth C^inf full-span convex thickness envelope anchored to statutory t_tip/D at u=1
        # so t_tip/D >= tip_d_fl (e.g. >= 0.009 on IA_Super) with ZERO 0.85R step or mid-outer bump!
        w_out = np.clip((u - 0.15) / 0.55, 0.0, 1.0)
        w_s = (w_out ** 3) * (10.0 - 15.0 * w_out + 6.0 * w_out * w_out)
        t_tip_req = max(1.006 * tip_d_fl * D, toc_fl * float(c_arr[-1]))
        t_root_env = max(float(t_orig[0]), 1.45 * t_tip_req)
        t_conv_ice = t_tip_req + (t_root_env - t_tip_req) * ((1.0 - u) ** 1.70)
        t_toc_ice = (w_s * toc_fl) * c_arr if toc_fl > 0.0 else np.zeros_like(t_orig)
        t_ice_floor = np.maximum(t_conv_ice, t_toc_ice)

        delta_sm = np.maximum(0.022 * np.minimum(t_orig, np.maximum(t_ice_floor, 1.0e-6)), 1.0e-6)
        t_target = np.maximum(t_orig, t_ice_floor) + delta_sm * np.log1p(
            np.exp(-np.abs(t_orig - t_ice_floor) / delta_sm)
        )
        # Keep exact tip floor clean without unnecessary log-sum-exp excess at u=1
        t_target[-1] = max(float(t_orig[-1]), t_tip_req)
    else:
        # 1B. Non-Ice Open & Ducted Propellers:
        # Smoothly lift working outer hydrofoil t/c (r/R <= 0.92) to >= toc_fl while respecting ISO 484 minimum
        # casting/CNC tip edge t_tip >= max(0.003 * D, 0.003) (full scale) without propagating tip t/c inward!
        w_out = np.clip((u - 0.25) / 0.50, 0.0, 1.0)
        w_s = (w_out ** 3) * (10.0 - 15.0 * w_out + 6.0 * w_out * w_out)
        toc_orig = t_orig / c_arr
        toc_floor_vec = w_s * toc_fl
        if tip_d_fl > 0.0 and toc_fl <= 0.0:
            toc_cap = max(float(toc_orig[-2]) if n_st >= 2 else 0.036, 0.035)
            toc_floor_vec = np.minimum((w_s * tip_d_fl * D) / c_arr, toc_cap)
        delta_toc = 0.0008
        toc_sm = np.maximum(toc_orig, toc_floor_vec) + delta_toc * np.log1p(
            np.exp(-np.abs(toc_orig - toc_floor_vec) / delta_toc)
        )
        if toc_fl > 0.0:
            toc_sm[-1] = max(float(toc_orig[-1]), toc_fl)
        t_edge_iso = max(0.0030 * D, 0.0030) if D >= 0.60 else max(0.0035 * D, 0.0008)
        t_tip_phys = max(t_edge_iso, tip_d_fl * D if tip_d_fl > 0.0 else 0.0)
        # Smooth physical tip-edge taper over outer span so t_tip >= t_tip_phys with strict dt_max/dr < 0
        t_edge_env = t_tip_phys * (1.0 + 0.40 * ((1.0 - u) ** 1.35))
        t_target = np.maximum(t_orig, np.maximum(toc_sm * c_arr, t_edge_env))

    # 2. Gentle interior fairing before final exact backward monotone lock
    if n_st >= 5:
        t_sm = t_target.copy()
        t_sm[1:-1] = 0.18 * t_target[:-2] + 0.64 * t_target[1:-1] + 0.18 * t_target[2:]
        t_target = np.maximum(t_orig, np.maximum(t_target, t_sm))

    # 3. Exact single-pass backward induction guaranteeing simultaneously:
    #    (a) strict inward physical thickness monotonicity dt_max/dr < 0 at EVERY station up to r/R = 1.0, and
    #    (b) monotone non-increasing t/c (d(t/c)/dr <= 0) across the working hydrofoil span r/R <= 0.92
    #        (never propagating natural elliptical tip closure t_tip / c_tip -> inf inward across midspan!)
    min_step_m = max(0.00028 * D, 1.0e-6)
    for i in range(n_st - 2, -1, -1):
        dr_norm = max((xr[i + 1] - xr[i]) / max(1.0 - xh, 0.2), 0.02)
        step_i = max(min_step_m * (1.0 + 2.2 * (1.0 - u[i])) * dr_norm * 10.0, 0.006 * t_target[i + 1])
        t_from_abs = t_target[i + 1] + step_i
        if (not is_ice_tip) and float(xr[i + 1]) <= 0.925:
            t_from_toc = (t_target[i + 1] / c_arr[i + 1]) * c_arr[i]
            t_target[i] = max(t_target[i], t_from_abs, t_from_toc)
        else:
            t_target[i] = max(t_target[i], t_from_abs)

    changed = False
    for i, st in enumerate(sts):
        c_m = c_arr[i]
        t_cur = t_orig[i]
        t_need = float(t_target[i])
        if t_need > t_cur * (1.0 + 1.0e-6):
            ratio = t_need / t_cur
            st.y_thick = np.asarray(st.y_thick, dtype=float) * ratio
            st.t_max_m = float(t_need)
            st.t_over_c = float(t_need) / c_m
            dyc_dx = np.gradient(st.y_camber, np.maximum(st.xi * c_m, 1.0e-9))
            cos_th = 1.0 / np.sqrt(1.0 + dyc_dx * dyc_dx)
            sin_th = dyc_dx * cos_th
            xi_arr = np.asarray(st.xi, dtype=float)
            s_mid = (xi_arr - 0.5) * c_m
            max_ds = 0.78 * np.maximum(np.minimum(xi_arr, 1.0 - xi_arr), 0.0) * c_m
            shift_s = np.clip(st.y_thick * sin_th, -max_ds, +max_ds)
            st.s_upper = s_mid - shift_s
            st.y_upper = st.y_camber + st.y_thick * cos_th
            st.s_lower = s_mid + shift_s
            st.y_lower = st.y_camber - st.y_thick * cos_th
            st.te_thickness_m = float(2.0 * st.y_thick[-1])
            changed = True
    return changed
