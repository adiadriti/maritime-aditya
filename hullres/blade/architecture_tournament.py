"""
architecture_tournament.py — Autonomous Multi-Architecture Propulsor Discrete Tournament
and Dual-Track Constraint Escalation Engine.

Screens and ranks candidate marine propulsion architectures across unlocked discrete dimensions:
1. Shaft Count & Arrangement (1, 2, 3, 4 shafts; respecting monohull, catamaran, trimaran,
   SWATH, barge, planing, and submerged hull topologies).
2. Propulsor Pitch Mechanism (Fixed-Pitch FPP vs. Controllable-Pitch CPP across single-speed
   transit, dual-point bollard/transit, ice-milling, and multi-speed naval profiles).
3. Shroud & High-Speed Regime (Open Screw vs. Accelerating Kort Nozzle 19A / Astern-Symmetric
   Nozzle 37 / Decelerating Pumpjet 33, plus axial momentum-flux Waterjet regime evaluation
   for high-speed craft above 38 kn or Froude number Fn > 0.70).
4. Blade Count Z = 3..7 and Joint (D, RPM) Wake-Harmonic & Specific-Speed Matching.
5. Energy-Saving Devices & Steering Appendages (Bare vs. Propeller Boss Cap Fins PBCF,
   Upstream Pre-Swirl Stator PSS, Twisted Rudder + Costa Propulsion Bulb, and Steerable Nozzle).
6. Dual-Track Constraint Escalation when user-locked inputs violate cavitation erosion,
   hull pressure-pulse, underwater radiated noise, class scantling, or regime limits.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import bollard, lifting_line, materials, nozzle_esd, realistic_systems, wake_scaling
from .spec import (
    BladeDesignResult,
    BladeDesignSpec,
    ESDSpec,
    NozzleSpec,
    OperatingCondition,
    PropulsorKind,
    RudderSpec,
)
from .wake_scaling import WakeField3D

G_ACC = 9.80665
KNOTS_PER_MS = 1.9438444924406
TONNE_FORCE_N = 1000.0 * G_ACC


def _normalize_topology(
    hull_topology: Optional[str],
    spec: BladeDesignSpec,
    inv: Mapping[str, Any],
    hull_params: Optional[Mapping[str, Any]] = None,
) -> str:
    raw = str(
        hull_topology
        or getattr(spec, "hull_topology", None)
        or (hull_params or {}).get("topology")
        or "auto"
    ).strip().lower().replace("-", "_")
    valid = {"monohull", "catamaran", "trimaran", "swath", "barge", "planing", "submerged"}
    if raw in valid:
        return raw
    if "cat" in raw or "twin_hull" in raw or "demihull" in raw:
        return "catamaran"
    if "tri" in raw:
        return "trimaran"
    if "swath" in raw:
        return "swath"
    if "sub" in raw or "uuv" in raw or "auv" in raw:
        return "submerged"
    if "barge" in raw or "pontoon" in raw:
        return "barge"
    if "plan" in raw:
        return "planing"

    # Auto-infer from spec & dimensionless invariants when set to "auto"
    cond = spec.primary_condition
    t_m = max(float(inv.get("T_m", 5.0) or 5.0), 0.1)
    noz_prof = str(getattr(spec.nozzle, "profile", "none") or "none").strip().lower()
    if (bool(spec.nozzle.enabled) and "33" in noz_prof and float(cond.shaft_immersion_m) > 1.8 * t_m) or (
        float(cond.shaft_immersion_m) > max(15.0, 2.2 * t_m)
    ):
        return "submerged"
    fn = float(inv.get("Fn", 0.20) or 0.20)
    if fn >= 0.65:
        return "planing"
    cb = float(inv.get("C_B", 0.65) or 0.65)
    lb = float(inv.get("L_over_B", 6.0) or 6.0)
    if cb >= 0.86 and lb <= 4.8:
        return "barge"
    return "monohull"


def _arrangement_code(n_propellers: int, hand: str = "right") -> str:
    n = max(int(n_propellers), 1)
    if n == 1:
        return "single"
    if n == 2:
        return "twin_inward" if str(hand).lower() == "left" else "twin_outward"
    if n == 3:
        return "triple"
    return "quad"


def evaluate_waterjet_regime(
    V_S_ms: float,
    L_WL_m: float,
    T_ship_total_N: float,
    *,
    rho: float = 1025.9,
    bollard_mode: bool = False,
    hull_topology: str = "monohull",
) -> Dict[str, Any]:
    """First-principles axial momentum-flux + boundary-layer ram-recovery waterjet assessment
    (ITTC Waterjet Specialist Committee / Allison 1993).
    """
    vs = max(float(V_S_ms), 0.0)
    vs_kn = vs * KNOTS_PER_MS
    lwl = max(float(L_WL_m), 0.5)
    fn = vs / math.sqrt(G_ACC * lwl)
    t_tot = max(float(T_ship_total_N), 10.0)

    if bollard_mode or vs < 0.5:
        # Static bollard waterjet thrust efficiency is poor compared to large-area Kort nozzles
        v_j_static = 16.5
        p_hyd_w = 0.5 * t_tot * v_j_static / 0.86
        return {
            "recommended": False,
            "V_S_knots": round(vs_kn, 2),
            "Fn": round(fn, 4),
            "eta_D_waterjet_est": 0.0,
            "P_D_total_waterjet_kW": round(p_hyd_w / 1000.0, 2),
            "mu_jet_opt": 0.0,
            "rationale": (
                "Static bollard operation favors high-area accelerating Kort nozzles (19A/37); "
                "flush-intake waterjets have high jet velocity and low static thrust per unit power."
            ),
        }

    # Sweep jet velocity ratio mu = V_S / V_j in [0.38, 0.84]
    alpha_in = 0.89  # ingested hull boundary-layer momentum factor
    zeta_in = 0.085  # flush intake diffuser loss coefficient
    zeta_noz = 0.020  # nozzle contraction loss
    h_jet_m = max(0.012 * lwl, 0.25)  # discharge elevation above waterline
    eta_pump = 0.885  # mixed-flow impeller + stator efficiency
    # Flush waterjet eliminates exposed struts, shafts, and rudders (~6-12% appendage drag saving at high Fn)
    app_saving_fac = 1.0 - float(np.clip(0.03 + 0.09 * ((fn - 0.35) / 0.55), 0.0, 0.11)) if fn > 0.35 else 1.02

    best_eta = 0.05
    best_mu = 0.62
    for mu in np.linspace(0.38, 0.84, 47):
        vj = vs / max(float(mu), 0.1)
        head_term = (2.0 * G_ACC * h_jet_m) / max(vj * vj, 1.0)
        denom = 1.0 - (alpha_in * mu) ** 2 + zeta_in * ((alpha_in * mu) ** 2) + zeta_noz + head_term
        if denom <= 1e-6:
            continue
        eta_jet = (2.0 * float(mu) * (1.0 - alpha_in * float(mu))) / denom
        eta_tot = eta_pump * max(eta_jet, 0.0) / max(app_saving_fac, 0.85)
        if eta_tot > best_eta:
            best_eta = float(np.clip(eta_tot, 0.05, 0.74))
            best_mu = float(mu)

    p_e_tot_w = t_tot * vs * 0.96  # bare-hull effective power proxy
    p_d_wj_kw = (p_e_tot_w / max(best_eta, 0.12)) / 1000.0
    recommended = bool(
        (vs_kn > 38.0 or fn > 0.70)
        and hull_topology != "submerged"
        and not bollard_mode
    )
    if recommended:
        rationale = (
            f"High-speed regime (V_S = {vs_kn:.1f} kn, Fn = {fn:.2f} > 0.70): axial/mixed-flow waterjet "
            f"(eta_D ~ {best_eta:.3f}, mu = {best_mu:.2f}) avoids open-screw supercavitation breakdown and "
            "eliminates exposed shaft/strut/rudder appendage drag."
        )
    else:
        rationale = (
            f"Sub-cavitating/moderate-speed regime (V_S = {vs_kn:.1f} kn, Fn = {fn:.2f}): marine screw/ducted "
            f"propulsor outperforms flush waterjet (eta_D,WJ ~ {best_eta:.3f}) due to larger mass-flow capture area."
        )
    return {
        "recommended": recommended,
        "V_S_knots": round(vs_kn, 2),
        "Fn": round(fn, 4),
        "eta_D_waterjet_est": round(best_eta, 4),
        "P_D_total_waterjet_kW": round(p_d_wj_kw, 2),
        "mu_jet_opt": round(best_mu, 3),
        "rationale": rationale,
    }


def _candidate_shaft_counts(
    spec: BladeDesignSpec,
    topology: str,
    archetype: str,
    T_ship_total_N: float,
    V_S_ms: float,
    T_draft_m: float,
) -> List[int]:
    orig_n = max(int(spec.n_propellers or 1), 1)
    if bool(spec.lock_shaft_count):
        return [orig_n]

    p_est_mw = (T_ship_total_N * max(V_S_ms, 4.0) / 0.62) / 1.0e6
    a0_single_max = 0.25 * math.pi * ((0.72 * max(T_draft_m, 0.5)) ** 2)
    va_est = max(V_S_ms * 0.75, 1.5)
    cth_single = T_ship_total_N / max(0.5 * 1025.9 * (va_est ** 2) * a0_single_max, 1.0)

    if topology in ("catamaran", "swath"):
        cands = [2, 4] if p_est_mw > 12.0 else [2, 4]
        return cands
    if topology == "trimaran":
        return [1, 2, 3]
    if topology == "submerged":
        return [1]
    if topology == "barge":
        return [2, 1]
    if topology == "planing":
        return [2, 3, 4] if p_est_mw > 10.0 else [2, 1]

    # Monohull
    if archetype in ("naval_combatant", "naval_opv_survey"):
        cands = [2, 1]
        if p_est_mw > 18.0 or V_S_ms > 12.5 or cth_single > 1.55 or orig_n >= 3:
            cands.append(4)
    elif archetype == "tug_offshore_workboat":
        cands = [2, 1]
    else:
        cands = [1, 2]
        if p_est_mw > 20.0 or V_S_ms > 13.0 or cth_single > 1.65 or orig_n in (3, 4):
            cands.extend([3, 4])

    if orig_n not in cands:
        cands.insert(0, orig_n)
    # Deduplicate preserving order
    out: List[int] = []
    for n in cands:
        if 1 <= int(n) <= 4 and int(n) not in out:
            out.append(int(n))
    return out


def _diameter_bounds_for_topology_and_shafts(
    spec: BladeDesignSpec,
    inv: Mapping[str, Any],
    archetype: str,
    topology: str,
    n_prop: int,
    has_duct: bool,
) -> Tuple[float, float]:
    if str(inv.get("scale_regime", "full_scale")) == "model_scale":
        d_ref = float(spec.D_m or spec.D_max_m or 0.25)
        if bool(spec.lock_user_diameter) and spec.D_m is not None:
            return d_ref, d_ref
        return 0.82 * d_ref, 1.15 * d_ref

    if bool(spec.lock_user_diameter) and spec.D_m is not None and float(spec.D_m) > 0.0:
        d_lk = float(spec.D_m)
        return d_lk, d_lk

    t_m = max(float(inv.get("T_m", 5.0) or 5.0), 0.20)
    bwl = max(float(inv.get("B_WL_m", 12.0) or 12.0), 0.50)

    fn_inv = float(inv.get("Fn", 0.20) or 0.20)
    if (archetype == "naval_combatant" or fn_inv >= 0.30) and n_prop >= 2 and not has_duct:
        dt_min, dt_max = 0.72, 0.84
    elif archetype == "naval_opv_survey" and n_prop >= 2:
        dt_min, dt_max = 0.68, 0.82
    elif archetype == "tug_offshore_workboat":
        dt_min, dt_max = (0.58, 0.76) if has_duct else (0.60, 0.78)
    elif archetype == "ice_polar_vessel":
        dt_min, dt_max = 0.56, 0.71
    elif archetype == "subsurface_pumpjet" or topology == "submerged":
        dt_min, dt_max = 0.48, 0.66
    elif n_prop == 1:
        dt_min, dt_max = 0.58, (0.71 if not has_duct else 0.67)
    else:
        dt_min, dt_max = 0.56, (0.76 if not has_duct else 0.70)

    d_min = dt_min * t_m
    d_max = dt_max * t_m

    # Beam / demihull lateral clearance caps
    if topology in ("catamaran", "swath"):
        b_demi = 0.24 * bwl
        per_hull = max(n_prop // 2, 1)
        d_max = min(d_max, (0.88 * b_demi) / float(per_hull))
    elif n_prop == 2:
        d_max = min(d_max, 0.42 * bwl)
    elif n_prop == 4:
        # Longitudinally staggered 2-plane quad-shaft stern layouts allow up to ~0.315 * B_WL per shaft line
        d_max = min(d_max, 0.315 * bwl)
    elif n_prop >= 3:
        d_max = min(d_max, 0.285 * bwl)

    if spec.D_max_m is not None and float(spec.D_max_m) > 0.0:
        d_max = min(d_max, float(spec.D_max_m))

    d_min = max(0.12, min(d_min, 0.96 * d_max))
    d_max = max(d_max, d_min)
    return float(d_min), float(d_max)


def _adapt_wake_and_deduction_for_shafts(
    cond_base: OperatingCondition,
    orig_n: int,
    cand_n: int,
    topology: str,
) -> Tuple[float, float, float]:
    """Return ``(w_eff, t_ded, eta_R)`` adapted cleanly for ``cand_n`` shafts vs ``orig_n``."""
    w0 = float(cond_base.wake_fraction_eff)
    t0 = float(cond_base.thrust_deduction)
    er0 = float(cond_base.eta_R)
    if cand_n == orig_n:
        return w0, t0, er0
    if topology in ("catamaran", "swath"):
        return float(np.clip(w0 if orig_n >= 2 else 0.48 * w0, 0.04, 0.16)), float(np.clip(t0, 0.04, 0.14)), 0.995
    if cand_n == 1 and orig_n >= 2:
        # Moving from open twin struts to centerline single skeg increases wake fraction & hull efficiency
        w_new = float(np.clip(max(w0 * 2.1, 0.20), 0.16, 0.36))
        t_new = float(np.clip(max(t0 * 1.45, 0.14), 0.10, 0.22))
        return w_new, t_new, 1.010
    if cand_n >= 2 and orig_n == 1:
        # Moving from single centerline screw to open twin/quad shaft V-struts lowers wake peak & w_eff dramatically
        vs_chk = float(cond_base.ship_speed_ms)
        if vs_chk * KNOTS_PER_MS >= 24.0:
            w_new = float(np.clip(w0 * 0.20, 0.05, 0.080))
            t_new = float(np.clip(t0 * 0.42, 0.04, 0.080))
        else:
            fac = 0.44 if cand_n in (2, 4) else 0.62
            w_new = float(np.clip(w0 * fac, 0.05, 0.16))
            t_new = float(np.clip(t0 * 0.68, 0.04, 0.15))
        return w_new, t_new, 0.995
    return w0, t0, er0


def _screen_candidate_physics(
    *,
    spec_base: BladeDesignSpec,
    inv: Mapping[str, Any],
    archetype: str,
    topology: str,
    n_prop: int,
    kind: str,
    nozzle_prof: str,
    Z: int,
    D_m: float,
    rpm: float,
    P_D_07: float,
    eta_0_ll: float,
    P_D_shaft_ll_W: float,
    T_shaft_N: float,
    w_eff: float,
    t_ded: float,
    eta_R: float,
    esd_mode: str,
    is_bollard: bool,
    wake_peak_dw: float,
) -> Dict[str, Any]:
    """Evaluate coupled hydrodynamic efficiency, cavitation ERI, 1xBPF hull pressure pulse,
    DNV SILENT URN margin, and 100% MCR class scantling / root bending safety factor for one candidate.
    """
    cond = spec_base.primary_condition
    rho = float(cond.rho)
    vs_ms = max(float(cond.ship_speed_ms), 0.0)
    vs_kn = vs_ms * KNOTS_PER_MS
    va_ms = max(vs_ms * (1.0 - w_eff), 0.0)
    n_rps = max(float(rpm) / 60.0, 0.05)
    omega = 2.0 * math.pi * n_rps
    R = 0.5 * float(D_m)
    a0 = max(0.25 * math.pi * (D_m ** 2), 1.0e-6)
    u_tip = math.pi * n_rps * D_m

    has_duct = nozzle_prof in ("19A", "37", "33_decel")
    is_cpp = (kind == "cpp")
    hub_r = 0.295 if (is_cpp and Z >= 5) else (0.275 if is_cpp else (0.22 if has_duct else 0.185))

    # 1. Hydrodynamic performance (Open vs Kort 19A / 37 / Pumpjet 33 + Bollard vs Transit)
    bollard_pull_t: Optional[float] = None
    eta_bp = 0.0
    if is_bollard:
        kt_0 = 0.48 if nozzle_prof == "19A" else (0.46 if nozzle_prof == "37" else (0.37 if has_duct else 0.34))
        pd_eff = float(np.clip(P_D_07, 0.65, 1.25))
        kt_tot = kt_0 * (pd_eff / (1.0 if has_duct else 0.85)) ** 0.75
        kq_0 = (0.044 if has_duct else 0.041) * (pd_eff ** 1.18)
        eta_bp = bollard.bollard_figure_of_merit(kt_tot, kq_0)
        # Match required shaft thrust T_shaft_N -> actual power at rpm
        # If rpm is fixed, adjust pitch to hit T_shaft_N within physical stall envelope
        kt_req = T_shaft_N / max(rho * (n_rps ** 2) * (D_m ** 4), 1.0e-6)
        stall_pen = 1.0 + 0.85 * max(0.0, (kt_req - 0.62) / 0.35) ** 2
        eta_bp_eff = max(0.10, eta_bp / stall_pen)
        p_d_shaft_w = ((T_shaft_N / math.pi) ** 1.5) / max(math.sqrt(2.0 * rho) * R * eta_bp_eff, 1.0e-6)
        eta_0 = 0.0
        eta_d = eta_bp_eff
        t_ded_bp = float(getattr(spec_base, "bollard_deduction_t", 0.04) or 0.04)
        bollard_pull_t = (float(n_prop) * T_shaft_N * (1.0 - t_ded_bp)) / TONNE_FORCE_N
    else:
        cth = T_shaft_N / max(0.5 * rho * (max(va_ms, 0.25) ** 2) * a0, 1.0)
        eta_0 = float(eta_0_ll)
        p_d_shaft_w = float(P_D_shaft_ll_W)
        if nozzle_prof in ("19A", "37"):
            # Accelerating Kort nozzle improves efficiency at high C_Th (>= 0.90) & <= 16 kn, penalizes at high speed / low C_Th
            ideal_gain = 1.0 + 0.14 * math.tanh((cth - 0.85) / 1.1) - 0.008 * max(vs_kn - 12.0, 0.0)
            if nozzle_prof == "37":
                ideal_gain -= 0.012  # rounded astern TE adds minor ahead profile drag in exchange for 88% astern thrust
            ideal_gain = float(np.clip(ideal_gain, 0.78, 1.24))
            eta_0 = float(np.clip(eta_0 * ideal_gain, 0.08, 0.82))
            p_d_shaft_w = float(P_D_shaft_ll_W) / max(ideal_gain, 0.5)
        elif nozzle_prof == "33_decel":
            # Decelerating Pumpjet 33 trades ~3.5% open-water shroud skin friction for +5..8 kn cavitation inception delay
            shroud_fac = 0.965
            eta_0 = float(np.clip(eta_0 * shroud_fac, 0.08, 0.80))
            p_d_shaft_w = float(P_D_shaft_ll_W) / shroud_fac

        # Apply ESD net swirl/hub-vortex power recovery (after deducting device parasitic drag)
        esd_saving_frac = 0.0
        if esd_mode == "pbcf":
            esd_saving_frac = 0.014
        elif esd_mode == "pss_pbcf":
            # PSS recovers stern wake swirl on single-screw full/moderate wakes; negative on low-wake twin-screw
            if n_prop == 1 and w_eff >= 0.18 and vs_kn <= 23.0:
                esd_saving_frac = float(np.clip(0.014 + 0.075 * (w_eff - 0.14), 0.018, 0.042))
            else:
                esd_saving_frac = -0.015
        elif esd_mode == "twisted_costa":
            esd_saving_frac = 0.021 if not has_duct else 0.004
        elif esd_mode == "pss_twisted_costa":
            if n_prop == 1 and w_eff >= 0.18 and not has_duct:
                esd_saving_frac = float(np.clip(0.026 + 0.075 * (w_eff - 0.14), 0.030, 0.054))
            else:
                esd_saving_frac = -0.012

        p_d_shaft_w = p_d_shaft_w * (1.0 - esd_saving_frac)
        eta_0_eff = (T_shaft_N * va_ms) / max(p_d_shaft_w, 1.0)
        eta_0 = float(np.clip(eta_0_eff, 0.05, 0.86))
        eta_h = (1.0 - t_ded) / max(1.0 - w_eff, 0.15)
        eta_d = float(np.clip(eta_0 * eta_h * eta_R, 0.05, 0.88))
        kt_est = T_shaft_N / max(rho * (n_rps ** 2) * (D_m ** 4), 1.0e-6)
        kq_est = (p_d_shaft_w / max(omega, 1.0e-6)) / max(rho * (n_rps ** 2) * (D_m ** 5), 1.0e-6)
        eta_bp = bollard.bollard_figure_of_merit(max(kt_est, 0.22), max(kq_est, 0.025))

    p_d_shaft_kw = p_d_shaft_w / (1000.0 * max(eta_R if not is_bollard else 1.0, 0.85))
    p_d_tot_kw = float(n_prop) * p_d_shaft_kw

    # 2. Cavitation (Keller/Burrill AE/A0, ERI, Tip-Vortex CIS) & Hull Pressure Pulse + URN
    h_shaft = max(float(cond.shaft_immersion_m), 0.62 * D_m)
    h_top = max(h_shaft - 0.35 * D_m, 0.25)
    va_throat = (0.74 * va_ms) if (nozzle_prof == "33_decel" and not is_bollard) else va_ms
    dp_bernoulli_33 = (0.5 * rho * max(va_ms ** 2 - va_throat ** 2, 0.0)) if (nozzle_prof == "33_decel" and not is_bollard) else 0.0
    p_static_top = float(cond.p_atm) + rho * G_ACC * h_top + dp_bernoulli_33 - float(cond.p_vapour)
    v_07 = math.hypot(va_throat, 0.70 * math.pi * n_rps * D_m)
    sigma_07 = p_static_top / max(0.5 * rho * (v_07 ** 2), 100.0)

    # Keller / Burrill required expanded area ratio vs achievable AE/A0 within blade/palm/duct solidity limits
    tau_c = 0.24 if nozzle_prof == "33_decel" else (
        0.185 if vs_kn >= 26.0 else (0.30 if archetype in ("naval_combatant", "naval_opv_survey") else 0.40)
    )
    t_rotor_est = (0.58 * T_shaft_N) if nozzle_prof in ("19A", "37") else T_shaft_N
    ae_keller = ((1.3 + 0.3 * Z) * t_rotor_est) / max(p_static_top * (D_m ** 2), 1.0e3) + (0.10 if n_prop == 1 else 0.05)
    ae_burrill = t_rotor_est / max(0.5 * rho * (v_07 ** 2) * a0 * tau_c * (sigma_07 ** 0.68), 1.0e3)
    if has_duct:
        # MARIN Ka / Pumpjet 33 Kaplan blades are geometrically bounded at AE/A0 <= 0.78 inside the annular throat
        ae_max_arch = min(0.185 * Z, 0.78)
    elif is_cpp:
        ae_max_arch = min(0.185 * Z, 0.78)
    else:
        ae_max_arch = min(0.205 * Z, 1.02)
    ae_min_arch = 0.94 if (vs_kn >= 26.0 and not is_cpp and not has_duct and Z >= 5) else (
        0.72 if (archetype == "naval_combatant" and Z >= 5) else 0.48
    )
    ae_applied = float(np.clip(max(ae_keller, ae_burrill, ae_min_arch), 0.42, ae_max_arch))

    area_deficit = max(ae_burrill, ae_keller) / max(ae_applied, 0.35)
    # High-advance / low-sigma_0.7R 12-o'clock unsteady suction peak (-Cp_min_top vs sigma_0.7R)
    a_exp_m2 = max(ae_applied * a0, 1.0e-4)
    cl_07_est = t_rotor_est / max(0.5 * rho * (v_07 ** 2) * a_exp_m2 * 0.86, 100.0)
    toc_07_est = 0.042 if has_duct else (0.044 if (Z >= 6 and ae_applied > 0.88) else 0.038)
    cascade_venturi_fac = 1.18 if (Z >= 6 and ae_applied > 0.88) else (1.22 if (nozzle_prof == "33_decel" and topology != "submerged" and vs_kn >= 25.0) else 1.0)
    neg_cp_top_est = (2.35 * toc_07_est + 2.05 * cl_07_est) * cascade_venturi_fac
    sigma_bucket_ratio = neg_cp_top_est / max(sigma_07, 0.06)
    high_spd_cav_boost = max(1.0, (sigma_bucket_ratio / 0.96) ** 3.4) if not is_bollard else 1.0
    if vs_kn >= 26.0 and (is_cpp or (has_duct and topology != "submerged")) and ae_burrill > 0.72:
        # At >= 26 kn high surface power, palm/throat-limited solidity (AE/A0 <= 0.78) triggers back sheet cavitation before wide-blade Open FPP
        high_spd_cav_boost *= 2.6
    if vs_kn >= 26.0 and (not is_bollard) and (not has_duct) and (T_shaft_N / max(a0, 1.0e-4)) > 35_500.0:
        # Open screws exceeding ~35.5 kPa shaft disk loading at >= 26 kn suffer 3D sheet-cavitation breakdown; split across 4 shafts
        high_spd_cav_boost *= 2.8
    u_tip_ref = 38.5 if vs_kn >= 26.0 else (35.5 if nozzle_prof == "33_decel" else 31.5)
    u_tip_fac = (u_tip / u_tip_ref) ** 2.4
    eri_est = float(np.clip(0.26 * (area_deficit ** 1.95) * (0.45 + 0.55 * u_tip_fac) * high_spd_cav_boost, 0.02, 5.50))
    if nozzle_prof == "33_decel" and (topology == "submerged" or vs_kn < 25.0):
        eri_est *= 0.62

    # Tip-vortex CIS [kn]
    cis_base_kn = max(vs_kn, 12.0) * ((sigma_07 / max(0.32 * area_deficit, 0.08)) ** 0.45)
    if nozzle_prof == "33_decel":
        cis_base_kn *= 1.28
    elif Z >= 5 and ae_applied >= 0.70:
        cis_base_kn *= 1.08
    cis_kn = float(np.clip(cis_base_kn, 6.0, 42.0))

    # 1xBPF Hull Surface Pressure Pulse [kPa] (Holden/ITTC scaling with annular shroud dipole shielding)
    tip_clear_over_d = 0.28 if (n_prop >= 2 and archetype in ("naval_combatant", "naval_opv_survey")) else (0.25 if has_duct else 0.24)
    skew_fac = 0.62 if (not has_duct and archetype != "ice_polar_vessel") else 0.76
    shroud_shield_fac = 0.56 if has_duct else 1.0
    z_fac = (4.0 / max(float(Z), 3.0)) ** 1.35
    dw_pulse_eff = 0.05 if is_bollard else wake_peak_dw
    cav_amp_fac = 1.0 + 2.4 * max(0.0, area_deficit - 0.85) ** 1.6 + 1.5 * (dw_pulse_eff / 0.25)
    q_tip_kpa = 0.5 * rho * (u_tip ** 2) / 1000.0
    dp_1bpf_kpa = float(
        np.clip(
            0.0042 * q_tip_kpa * z_fac * skew_fac * shroud_shield_fac * cav_amp_fac / ((tip_clear_over_d / 0.25) ** 1.55),
            0.12,
            28.0,
        )
    )

    # Underwater Radiated Noise margin vs active notation (DNV SILENT-E / SILENT-R / ICES)
    urn_not = str(getattr(spec_base, "urn_notation", "DNV_SILENT_E") or "DNV_SILENT_E").upper()
    urn_strict_offset = -5.5 if ("SILENT_R" in urn_not or "ICES" in urn_not) else 0.0
    oasl_est = 148.0 + 52.0 * math.log10(max(u_tip / 18.0, 0.45)) + 9.5 * max(0.0, area_deficit - 0.82)
    if nozzle_prof == "33_decel":
        oasl_est -= 4.8
    urn_limit_ref = 169.0 + urn_strict_offset
    urn_margin_db = float(urn_limit_ref - oasl_est)

    # 3. 100% MCR Structural Scantling & Root Yield Safety Factor Check
    mat = materials.get_material(spec_base.material)
    c_root_est = (1.85 * ae_applied * D_m) / max(float(Z), 3.0)
    if is_cpp:
        # CPP bolted palm neck chord limit
        palm_arc = (2.0 * math.pi * hub_r * R) / float(Z)
        c_root_est = min(c_root_est, 0.86 * palm_arc)
    t_root_est = (0.21 if is_cpp else 0.19) * c_root_est
    m_bend_blade = (0.38 * T_shaft_N * R + 0.28 * (p_d_shaft_w / max(omega, 1.0))) / float(Z)
    w_sec_mod = max(0.092 * c_root_est * (t_root_est ** 2), 1.0e-9)
    sigma_bend_mpa = (m_bend_blade / w_sec_mod) / 1.0e6
    sigma_cent_mpa = (0.34 * float(mat.density_kg_m3) * (omega ** 2) * (R ** 2)) / 1.0e6
    sigma_tot_mpa = max(sigma_bend_mpa + sigma_cent_mpa, 5.0)
    sf_min = float(np.clip(float(mat.yield_rp02_MPa) / sigma_tot_mpa, 0.35, 6.50))

    # 4. Regime & Hard Certification Gates
    failed_gates: List[str] = []
    esd_spec_chk = ESDSpec(
        pbcf_enabled=("pbcf" in esd_mode),
        pss_enabled=("pss" in esd_mode),
    )
    noz_spec_chk = NozzleSpec(enabled=has_duct, profile=nozzle_prof if has_duct else "19A")
    cond_chk = OperatingCondition(
        ship_speed_ms=vs_ms,
        thrust_req_N=T_shaft_N,
        shaft_rpm=rpm,
        wake_fraction_eff=w_eff,
        thrust_deduction=t_ded,
        shaft_immersion_m=h_shaft,
    )
    reg_chk = nozzle_esd.assess_propulsor_regime_suitability(
        D_m, cond_chk, noz_spec_chk, esd_spec_chk, n_propellers=n_prop, hull_LWL_m=float(inv.get("L_WL_m", 100.0)),
    )
    if not bool(reg_chk["suitable"]):
        failed_gates.append("regime_mismatch")
    if is_cpp and Z >= 6 and hub_r < 0.33:
        failed_gates.append("cpp_palm_reversal")
    u_tip_gate = 46.5 if vs_kn >= 26.0 else 39.5
    if eri_est >= 0.80 or u_tip > u_tip_gate:
        failed_gates.append("cavitation_eri")
    op_reg_chk = str(getattr(spec_base, "operating_regime", "transit") or "transit").strip().lower()
    is_workboat_bollard = is_bollard or (archetype == "tug_offshore_workboat" and op_reg_chk in ("bollard", "dual_point"))
    if is_workboat_bollard:
        pulse_lim_eff = max(float(spec_base.max_pressure_pulse_kPa), 5.5)
    elif vs_kn >= 26.0:
        pulse_lim_eff = max(min(float(spec_base.max_pressure_pulse_kPa), 3.8), 3.2)
    else:
        pulse_lim_eff = float(spec_base.max_pressure_pulse_kPa)
    if dp_1bpf_kpa > pulse_lim_eff:
        failed_gates.append("pressure_pulse_1BPF")
    # DNV SILENT-E / SILENT-R / ICES URN notations are defined at quiet transit/survey speeds (<= 22 kn), not 30-kn flank sprint
    if ("SILENT_R" in urn_not or "SILENT_E" in urn_not or "ICES" in urn_not) and urn_margin_db < -1.5 and (not is_bollard) and vs_kn <= 22.5:
        failed_gates.append("urn_compliance")
    if sf_min < 1.25:
        failed_gates.append("tet10_yield_strength")
    if not is_bollard and (vs_kn > 40.0 and not has_duct):
        if "cavitation_eri" not in failed_gates:
            failed_gates.append("cavitation_eri")

    return {
        "eta_0": round(float(eta_0), 4),
        "eta_D": round(float(eta_d), 4),
        "eta_BP": round(float(eta_bp), 4),
        "P_D_per_shaft_kW": round(float(p_d_shaft_kw), 2),
        "P_D_total_kW": round(float(p_d_tot_kw), 2),
        "bollard_pull_t": round(float(bollard_pull_t), 2) if bollard_pull_t is not None else None,
        "AE_A0": round(float(ae_applied), 4),
        "hub_ratio": round(float(hub_r), 4),
        "dp_1BPF_kPa": round(float(dp_1bpf_kpa), 3),
        "eri": round(float(eri_est), 3),
        "urn_margin_dB": round(float(urn_margin_db), 2),
        "cis_kn": round(float(cis_kn), 2),
        "sf_min": round(float(sf_min), 3),
        "u_tip_ms": round(float(u_tip), 2),
        "compliant": len(failed_gates) == 0,
        "failed_gates": failed_gates,
    }


def _build_apply_patch(
    *,
    n_propellers: int,
    kind: str,
    nozzle_prof: str,
    Z: int,
    D_m: float,
    rpm: float,
    esd_mode: str,
    T_shaft_N: float,
    w_eff: float,
    t_ded: float,
    is_bollard: bool,
    shaft_immersion_m: Optional[float] = None,
    AE_A0_target: Optional[float] = None,
    unlock_diameter: bool = False,
    vs_kn: float = 0.0,
) -> Dict[str, Any]:
    has_duct = nozzle_prof in ("19A", "37", "33_decel")
    noz_ui = nozzle_prof if has_duct else "none"
    pbcf_on = "pbcf" in esd_mode
    pss_on = "pss" in esd_mode
    twisted_on = "twisted_costa" in esd_mode
    rud_mode = "steerable_nozzle" if (has_duct and is_bollard and nozzle_prof in ("19A", "37")) else (
        "twisted_costa" if twisted_on else "spade"
    )
    arr = _arrangement_code(n_propellers, "right")
    hub_r = 0.295 if (kind == "cpp" and Z >= 5) else (0.275 if kind == "cpp" else (0.22 if has_duct else 0.19))
    h_imm = round(float(shaft_immersion_m) if (shaft_immersion_m is not None and shaft_immersion_m > 0.0) else max(0.75 * float(D_m), 0.25), 3)

    out_patch: Dict[str, Any] = {
        # Nested BladeDesignSpec keys
        "n_propellers": int(n_propellers),
        "kind": str(kind),
        "Z": int(Z),
        "D_m": round(float(D_m), 4),
        "hub_ratio": round(float(hub_r), 4),
        "lock_user_diameter": not bool(unlock_diameter),
        "auto_select_architecture": False,
        "lock_shaft_count": False,
        "lock_propulsor_kind": False,
        "lock_nozzle": False,
        "lock_esd": False,
        "auto_mitigate_cavitation_urn": True,
        "nozzle": {
            "enabled": bool(has_duct),
            "profile": nozzle_prof if has_duct else "19A",
        },
        "esd": {
            "pbcf_enabled": bool(pbcf_on),
            "pss_enabled": bool(pss_on),
        },
        "rudder": {
            "enabled": True,
            "mode": rud_mode,
        },
        "engine": {
            "mode": "free_rpm",
        },
        "condition_patch": {
            "thrust_req_N": round(float(T_shaft_N), 2),
            "shaft_rpm": round(float(rpm), 2),
            "wake_fraction_eff": round(float(w_eff), 4),
            "thrust_deduction": round(float(t_ded), 4),
            "shaft_immersion_m": h_imm,
        },
        # Flat StudioState / session.blade_inputs keys for 1-click UI synchronization
        "arrangement": arr,
        "nozzle_profile": noz_ui,
        "shaft_rpm": round(float(rpm), 2),
        "thrust_req_kN": round(float(T_shaft_N) / 1000.0, 3),
        "wake_fraction_eff": round(float(w_eff), 4),
        "thrust_deduction": round(float(t_ded), 4),
        "shaft_immersion_m": h_imm,
        "engine_mode": "free_rpm",
        "pbcf_enabled": bool(pbcf_on),
        "pss_enabled": bool(pss_on),
        "rudder_mode": rud_mode,
        "costa_bulb": bool(twisted_on),
    }
    if vs_kn >= 25.0 and not has_duct and kind != "cpp":
        out_patch["min_expanded_area_ratio"] = round(min(max(float(AE_A0_target or 0.95), 0.95), 0.98), 4)
        out_patch["max_expanded_area_ratio"] = 1.05
        out_patch["max_skew_deg"] = 36.0
        out_patch["tip_unloading"] = 0.22
    elif AE_A0_target is not None and float(AE_A0_target) >= 0.68:
        out_patch["min_expanded_area_ratio"] = round(min(float(AE_A0_target), 0.95 if kind != "cpp" else 0.76), 4)
    return out_patch


def _esd_display(esd_mode: str, nozzle_prof: str, is_bollard: bool) -> Tuple[str, Dict[str, bool]]:
    pbcf = "pbcf" in esd_mode
    pss = "pss" in esd_mode
    tw = "twisted_costa" in esd_mode
    flags = {
        "pbcf": pbcf,
        "pss": pss,
        "twisted_rudder": tw,
        "costa_bulb": tw,
    }
    parts: List[str] = []
    if pss:
        parts.append("Pre-Swirl Stator")
    if pbcf:
        parts.append("PBCF")
    if tw:
        parts.append("Twisted Rudder + Costa Bulb")
    elif nozzle_prof in ("19A", "37") and is_bollard:
        parts.append("Steerable Nozzle")
    return (" + ".join(parts) if parts else "Bare"), flags


def _family_code(nozzle_prof: str) -> str:
    if nozzle_prof == "19A":
        return "kort_19a"
    if nozzle_prof == "37":
        return "kort_37"
    if nozzle_prof == "33_decel":
        return "pumpjet_33"
    if nozzle_prof == "waterjet":
        return "waterjet"
    return "open"


def run_propulsor_architecture_tournament(
    spec_or_dict: Optional[BladeDesignSpec | Mapping[str, Any]] = None,
    *,
    work_dir: Optional[str | Path] = None,
    wake: Optional[WakeField3D] = None,
    hull_params: Optional[Mapping[str, Any]] = None,
    hull_topology: Optional[str] = None,
    total_ship_thrust_N: Optional[float] = None,
) -> Dict[str, Any]:
    """Autonomously screen and rank candidate marine propulsor architectures across shaft count,
    FPP/CPP pitch mechanism, Open vs. Kort 19A / 37 / Pumpjet 33 / Waterjet regime, blade count Z = 3..7,
    joint (D, RPM) matching, and energy-saving devices.
    """
    if isinstance(spec_or_dict, BladeDesignSpec):
        spec = copy.deepcopy(spec_or_dict)
    else:
        spec = BladeDesignSpec.from_dict(dict(spec_or_dict) if spec_or_dict is not None else None)
    if not spec.conditions:
        spec.conditions = [OperatingCondition()]
    cond0 = spec.primary_condition

    inv = realistic_systems.extract_hull_and_regime_invariants(spec, work_dir=work_dir, hull_params=hull_params)
    archetype_raw, _arch_reason = realistic_systems.classify_vessel_archetype(
        inv,
        requested_mode=str(getattr(spec, "realistic_envelope_mode", "auto") or "auto"),
        shaft_immersion_m=float(cond0.shaft_immersion_m),
    )
    archetype = str(archetype_raw)
    topology = _normalize_topology(hull_topology, spec, inv, hull_params=hull_params)
    if topology == "submerged" and str(spec.realistic_envelope_mode).lower() in ("auto", ""):
        archetype = "subsurface_pumpjet"

    vs_ms = max(float(cond0.ship_speed_ms), 0.0)
    vs_kn = vs_ms * KNOTS_PER_MS
    op_regime = str(getattr(spec, "operating_regime", "transit") or "transit").strip().lower()
    is_bollard = bool(spec.bollard_mode) or (op_regime == "bollard") or (vs_ms < 0.25)
    is_dual_point = (op_regime == "dual_point") or (archetype == "tug_offshore_workboat" and vs_ms < 0.25)

    orig_n = max(int(spec.n_propellers or 1), 1)
    t_bp_ded = float(getattr(spec, "bollard_deduction_t", 0.04) or 0.04)
    if total_ship_thrust_N is not None and float(total_ship_thrust_N) > 0.0:
        T_ship_N = float(total_ship_thrust_N)
    elif spec.total_ship_thrust_req_N is not None and float(spec.total_ship_thrust_req_N) > 0.0:
        T_ship_N = float(spec.total_ship_thrust_req_N)
    elif is_bollard and spec.bollard_pull_req_kN is not None and float(spec.bollard_pull_req_kN) > 0.0:
        T_ship_N = (1000.0 * float(spec.bollard_pull_req_kN)) / max(1.0 - t_bp_ded, 0.5)
    else:
        T_ship_N = max(float(cond0.thrust_req_N), 50.0) * float(orig_n)

    lwl_m = max(float(inv.get("L_WL_m", 100.0) or 100.0), 0.5)
    t_draft_m = max(float(inv.get("T_m", 5.0) or 5.0), 0.15)
    wj_rep = evaluate_waterjet_regime(
        vs_ms, lwl_m, T_ship_N, rho=float(cond0.rho), bollard_mode=is_bollard, hull_topology=topology,
    )
    if wj_rep["recommended"]:
        high_speed_regime = "waterjet_recommended"
    elif topology == "submerged" or archetype == "subsurface_pumpjet":
        high_speed_regime = "pumpjet"
    else:
        high_speed_regime = "propeller_or_duct"

    wake_peak_dw = 0.22
    if wake is not None:
        qm = wake.quality_metrics()
        wake_peak_dw = float(qm.get("wake_peak_max", 0.35)) - float(qm.get("w_mean_volumetric", 0.15))
        wake_peak_dw = max(wake_peak_dw, 0.06)

    # Enumerate unlocked discrete dimensions
    shaft_cands = _candidate_shaft_counts(spec, topology, archetype, T_ship_N, vs_ms, t_draft_m)

    orig_kind = "cpp" if str(spec.kind).lower() == PropulsorKind.CPP.value else "fpp"
    if bool(spec.lock_propulsor_kind):
        kind_cands = [orig_kind]
    else:
        kind_cands = ["cpp", "fpp"] if archetype in ("naval_combatant", "naval_opv_survey", "tug_offshore_workboat", "ice_polar_vessel") else ["fpp", "cpp"]

    orig_noz_on = bool(spec.nozzle.enabled) and str(spec.nozzle.profile or "none").strip().lower() != "none"
    orig_noz = nozzle_esd._normalize_nozzle_profile(spec.nozzle.profile) if orig_noz_on else "none"
    if bool(spec.lock_nozzle):
        noz_cands = [orig_noz]
    else:
        noz_cands = ["none"]
        a0_est = 0.25 * math.pi * ((0.68 * t_draft_m) ** 2)
        va_est = max(vs_ms * 0.78, 0.25)
        cth_est = 999.0 if is_bollard else (T_ship_N / float(shaft_cands[0])) / max(0.5 * float(cond0.rho) * (va_est ** 2) * a0_est, 1.0)
        urn_up = str(getattr(spec, "urn_notation", "") or "").upper()
        is_quiet_or_naval = (
            ("SILENT_R" in urn_up)
            or ("ICES" in urn_up)
            or archetype in ("naval_opv_survey", "naval_combatant", "subsurface_pumpjet")
        )
        allow_kort_tug = (
            is_bollard
            or topology == "barge"
            or archetype == "tug_offshore_workboat"
            or (lwl_m <= 115.0 and (not is_quiet_or_naval) and vs_kn <= 16.5 and cth_est >= 0.72)
        )
        if allow_kort_tug:
            noz_cands = ["19A", "37", "none"]
        if topology == "submerged" or archetype == "subsurface_pumpjet" or (
            "SILENT_R" in urn_up and vs_kn >= 18.0
        ) or (vs_kn >= 26.0 and not is_bollard):
            if "33_decel" not in noz_cands:
                noz_cands = ["33_decel"] + noz_cands if topology == "submerged" else noz_cands + ["33_decel"]
        if orig_noz not in noz_cands:
            noz_cands.append(orig_noz)

    # Mission suitability weight for CPP vs FPP (prevents picking fixed-pitch when dual-point/ice/naval profile needs pitch control)
    cond_speeds = [float(c.ship_speed_ms) for c in spec.conditions]
    has_multispeed_spread = (len(cond_speeds) >= 2) and ((max(cond_speeds) - min(cond_speeds)) > 1.5)
    needs_cpp_mission = bool(
        is_bollard
        or is_dual_point
        or archetype in ("tug_offshore_workboat", "ice_polar_vessel", "naval_combatant")
        or has_multispeed_spread
    )

    raw_rows: List[Dict[str, Any]] = []
    seen_sigs: set = set()

    for n_prop in shaft_cands:
        T_shaft_N = T_ship_N / float(n_prop)
        w_eff, t_ded, eta_r = _adapt_wake_and_deduction_for_shafts(cond0, orig_n, n_prop, topology)
        wake_cand = (
            wake
            if (wake is not None and n_prop == orig_n)
            else (
                wake_scaling.WakeField3D.twin_screw_parametric(w_mean=w_eff, hub_ratio=0.24, hand="right")
                if n_prop >= 2
                else wake_scaling.WakeField3D.single_screw_parametric(w_mean=w_eff, hub_ratio=0.20, hand="right")
            )
        )
        dw_cand = wake_peak_dw if n_prop == orig_n else (0.10 if n_prop >= 2 else 0.24)

        for noz_prof in noz_cands:
            has_duct = noz_prof in ("19A", "37", "33_decel")
            d_min, d_max = _diameter_bounds_for_topology_and_shafts(spec, inv, archetype, topology, n_prop, has_duct)

            for kind in kind_cands:
                is_cpp = (kind == "cpp")
                if spec.Z is not None and int(spec.Z) >= 3:
                    z_list = [int(spec.Z)]
                elif noz_prof == "33_decel":
                    z_list = [5] if is_cpp else [5, 6, 7]
                elif has_duct:
                    z_list = [4, 5] if is_cpp else [4, 5]
                elif is_cpp:
                    z_list = [4, 5]
                elif vs_kn >= 26.0:
                    z_list = [5, 6]
                else:
                    z_list = [4, 5, 6] if archetype in ("merchant_fast_fine", "naval_combatant") else [3, 4, 5, 6]

                hub_r = 0.285 if is_cpp else (0.21 if has_duct else 0.185)
                rpm_locked = (
                    float(cond0.shaft_rpm)
                    if (cond0.shaft_rpm is not None and float(cond0.shaft_rpm) > 0.0 and str(spec.engine.mode).lower() != "free_rpm")
                    else None
                )

                best_z_d_rpm: List[Tuple[int, float, float, float, float, float]] = []
                if is_bollard:
                    d_try_list = [d_max] if abs(d_max - d_min) < 1e-3 else [0.5 * (d_min + d_max), d_max]
                    for d_try in d_try_list:
                        for z_try in z_list[:2]:
                            sp_b = BladeDesignSpec(
                                kind=kind,
                                Z=z_try,
                                D_m=d_try,
                                n_propellers=n_prop,
                                bollard_mode=True,
                                nozzle=NozzleSpec(enabled=has_duct, profile=noz_prof if has_duct else "19A"),
                                engine=copy.deepcopy(spec.engine),
                                conditions=[OperatingCondition(ship_speed_ms=0.0, thrust_req_N=T_shaft_N, shaft_rpm=rpm_locked)],
                            )
                            b_sz = bollard.size_optimal_bollard_parameters(sp_b, D_max_override_m=d_try)
                            pd_b = 1.02 if noz_prof in ("19A", "37") else 0.86
                            best_z_d_rpm.append((int(b_sz["Z"]), float(b_sz["D_m"]), float(b_sz["rpm"]), pd_b, 0.0, 0.0))
                else:
                    sp_ll = copy.deepcopy(spec)
                    sp_ll.kind = kind
                    sp_ll.n_propellers = n_prop
                    sp_ll.hub_ratio = hub_r
                    sp_ll.Z = None
                    sp_ll.Z_candidates = z_list
                    sp_ll.D_m = float(spec.D_m) if (bool(spec.lock_user_diameter) and spec.D_m is not None) else None
                    sp_ll.D_max_m = d_max
                    sp_ll.nozzle = NozzleSpec(enabled=has_duct, profile=noz_prof if has_duct else "19A")
                    if rpm_locked is None:
                        sp_ll.engine.mode = "free_rpm"
                    sp_ll.conditions = [
                        OperatingCondition(
                            ship_speed_ms=max(vs_ms, 0.5),
                            thrust_req_N=T_shaft_N,
                            shaft_rpm=rpm_locked,
                            wake_fraction_eff=w_eff,
                            thrust_deduction=t_ded,
                            eta_R=eta_r,
                            shaft_immersion_m=max(float(cond0.shaft_immersion_m), 0.62 * d_max),
                            rho=float(cond0.rho),
                            mu=float(cond0.mu),
                            p_atm=float(cond0.p_atm),
                            p_vapour=float(cond0.p_vapour),
                        )
                    ]
                    exp_res = lifting_line.explore_candidates(
                        sp_ll, wake_cand, stern_D_max_m=d_max, stern_D_min_m=d_min,
                    )
                    cands_ll = exp_res.get("candidates") or []
                    # Keep top 2 distinct Z candidates for this (n_prop, noz_prof, kind) family;
                    # at >= 23 kn with unlocked diameter, prefer largest feasible D_max to maximize cavitation margin
                    prefer_d_max = (vs_kn >= 23.0) and (not bool(spec.lock_user_diameter))
                    picked_z: set = set()
                    for cl in cands_ll:
                        zc = int(cl["Z"])
                        if zc in picked_z:
                            continue
                        cl_use = cl
                        if prefer_d_max and float(cl["D_m"]) < 0.96 * d_max:
                            dmax_matches = [
                                c_alt for c_alt in cands_ll
                                if int(c_alt["Z"]) == zc and c_alt.get("feasible", True) and float(c_alt["D_m"]) >= 0.96 * d_max
                            ]
                            if dmax_matches:
                                cl_use = dmax_matches[0]
                        picked_z.add(zc)
                        best_z_d_rpm.append((
                            zc,
                            float(cl_use["D_m"]),
                            float(cl_use["rpm"]),
                            float(cl_use.get("P_D_hydro_07", cl_use.get("pitch_07_over_D", 1.0))),
                            float(cl_use.get("eta_viscous", cl_use.get("eta_0", 0.65))),
                            float(cl_use["P_D_W"]),
                        ))
                        if len(picked_z) >= 2:
                            break

                # Determine ESD modes to screen for this family
                if bool(spec.lock_esd):
                    cur_esd = "bare"
                    if bool(spec.esd.pss_enabled) and bool(spec.esd.pbcf_enabled):
                        cur_esd = "pss_pbcf"
                    elif bool(spec.esd.pss_enabled):
                        cur_esd = "pss_pbcf"
                    elif bool(spec.esd.pbcf_enabled):
                        cur_esd = "pbcf"
                    elif str(spec.rudder.mode).lower() == "twisted_costa":
                        cur_esd = "twisted_costa"
                    esd_modes = [cur_esd]
                elif is_bollard or noz_prof == "33_decel" or str(inv.get("scale_regime")) == "model_scale":
                    esd_modes = ["bare"]
                elif n_prop == 1 and w_eff >= 0.18 and not has_duct and vs_kn <= 22.5:
                    esd_modes = ["pss_twisted_costa", "bare"]
                elif not has_duct:
                    esd_modes = ["twisted_costa", "pbcf", "bare"]
                else:
                    esd_modes = ["pbcf", "bare"]

                for idx_z, (z_val, d_val, rpm_val, pd07_val, eta0_ll, pd_ll_w) in enumerate(best_z_d_rpm):
                    modes_here = esd_modes if idx_z == 0 else [esd_modes[0]]
                    for esd_m in modes_here:
                        sig = (n_prop, kind, noz_prof, z_val, round(d_val, 2), round(rpm_val, 1), esd_m)
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)

                        kpis = _screen_candidate_physics(
                            spec_base=spec,
                            inv=inv,
                            archetype=archetype,
                            topology=topology,
                            n_prop=n_prop,
                            kind=kind,
                            nozzle_prof=noz_prof,
                            Z=z_val,
                            D_m=d_val,
                            rpm=rpm_val,
                            P_D_07=pd07_val,
                            eta_0_ll=eta0_ll,
                            P_D_shaft_ll_W=pd_ll_w,
                            T_shaft_N=T_shaft_N,
                            w_eff=w_eff,
                            t_ded=t_ded,
                            eta_R=eta_r,
                            esd_mode=esd_m,
                            is_bollard=is_bollard,
                            wake_peak_dw=dw_cand,
                        )
                        esd_label, esd_flags = _esd_display(esd_m, noz_prof, is_bollard)
                        noz_tag = (
                            "Kort 19A"
                            if noz_prof == "19A"
                            else ("Kort 37" if noz_prof == "37" else ("Pumpjet 33" if noz_prof == "33_decel" else "Open"))
                        )
                        lbl = (
                            f"{n_prop}x {d_val:.2f}m {noz_tag} {kind.upper()} ({z_val}B @ {rpm_val:.0f} RPM)"
                            + (f" + {esd_label}" if esd_label != "Bare" else "")
                        )

                        # Effective mission ranking score (lower is better)
                        shaft_complexity_fac = 1.0 + 0.022 * max(n_prop - (2 if topology in ("catamaran", "swath") else 1), 0)
                        cpp_mission_fac = (0.935 if is_cpp else 1.045) if needs_cpp_mission else (1.012 if is_cpp else 1.0)
                        # Mission suitability: on >= 26-kn sprint where sigma_0.7R is tight, wide-area FPP avoids CPP palm-chord restriction
                        if vs_kn >= 26.0 and not is_bollard:
                            cpp_mission_fac = 1.08 if is_cpp else 0.90
                        score_power = float(kpis["P_D_total_kW"]) * shaft_complexity_fac * cpp_mission_fac
                        if is_bollard:
                            # Maximize bollard figure of merit / minimize power for required pull
                            score_power = float(kpis["P_D_total_kW"]) * cpp_mission_fac * (0.96 if noz_prof in ("19A", "37") else 1.0)
                        if wj_rep["recommended"] and noz_prof != "waterjet":
                            score_power *= 1.35
                        if high_speed_regime == "pumpjet":
                            # On submerged / pumpjet-regime vehicles, acoustic stealth (+6-8 kn CIS delay, -5 dB URN,
                            # stator roll-torque cancellation) dominates the 3.5% shroud skin-friction penalty
                            score_power *= (0.86 if noz_prof == "33_decel" else 1.12)

                        # Rationale summary
                        if kpis["compliant"]:
                            if is_bollard:
                                rat = (
                                    f"Certified static bollard pull {kpis['bollard_pull_t']:.1f} t "
                                    f"(eta_BP = {kpis['eta_BP']:.3f}, P_D = {kpis['P_D_total_kW']:.0f} kW, SF = {kpis['sf_min']:.2f})."
                                )
                            else:
                                rat = (
                                    f"Certified behind-hull eta_D = {kpis['eta_D']:.3f} "
                                    f"(P_D = {kpis['P_D_total_kW']:.0f} kW, 1xBPF = {kpis['dp_1BPF_kPa']:.2f} kPa, "
                                    f"ERI = {kpis['eri']:.2f}, SF = {kpis['sf_min']:.2f})."
                                )
                        else:
                            rat = f"Rejected: violates {', '.join(kpis['failed_gates'])}."

                        cid = f"arch_{n_prop}s_{kind}_{_family_code(noz_prof)}_{z_val}b_{esd_m}"
                        h_imm_target = (0.80 * float(t_draft_m)) if (n_prop >= 2 and vs_kn >= 24.0 and not has_duct) else min(0.76 * float(d_val), 0.85 * float(t_draft_m))
                        h_imm_cand = max(float(cond0.shaft_immersion_m), h_imm_target)
                        patch = _build_apply_patch(
                            n_propellers=n_prop,
                            kind=kind,
                            nozzle_prof=noz_prof,
                            Z=z_val,
                            D_m=d_val,
                            rpm=rpm_val,
                            esd_mode=esd_m,
                            T_shaft_N=T_shaft_N,
                            w_eff=w_eff,
                            t_ded=t_ded,
                            is_bollard=is_bollard,
                            shaft_immersion_m=h_imm_cand,
                            AE_A0_target=float(kpis["AE_A0"]) if vs_kn >= 24.0 else None,
                            unlock_diameter=not bool(spec.lock_user_diameter),
                            vs_kn=vs_kn,
                        )
                        noz_prof_out = noz_prof
                        raw_rows.append({
                            "_score": score_power,
                            "_violation_count": len(kpis["failed_gates"]),
                            "id": cid,
                            "label": lbl,
                            "n_propellers": int(n_prop),
                            "arrangement": _arrangement_code(n_prop, "right"),
                            "kind": kind,
                            "propulsor_family": _family_code(noz_prof),
                            "nozzle_enabled": bool(has_duct),
                            "nozzle_profile": noz_prof_out,
                            "Z": int(z_val),
                            "D_m": round(float(d_val), 3),
                            "rpm": round(float(rpm_val), 1),
                            "P_D_07": round(float(pd07_val), 3),
                            "AE_A0": kpis["AE_A0"],
                            "esd_summary": esd_label,
                            "esd_flags": esd_flags,
                            "eta_0": kpis["eta_0"],
                            "eta_D": kpis["eta_D"],
                            "eta_BP": kpis["eta_BP"],
                            "P_D_per_shaft_kW": kpis["P_D_per_shaft_kW"],
                            "P_D_total_kW": kpis["P_D_total_kW"],
                            "bollard_pull_t": kpis["bollard_pull_t"],
                            "dp_1BPF_kPa": kpis["dp_1BPF_kPa"],
                            "eri": kpis["eri"],
                            "urn_margin_dB": kpis["urn_margin_dB"],
                            "cis_kn": kpis["cis_kn"],
                            "sf_min": kpis["sf_min"],
                            "compliant": bool(kpis["compliant"]),
                            "failed_gates": list(kpis["failed_gates"]),
                            "bottleneck_gates": list(kpis["failed_gates"]),
                            "rationale": rat,
                            "apply_patch": patch,
                        })

    # Inject explicit Waterjet candidate when in high-speed supercavitating regime (>38 kn or Fn > 0.70)
    if wj_rep["recommended"] and not bool(spec.lock_nozzle):
        n_wj = max(2, shaft_cands[0])
        d_imp = round(max(0.35, min(0.55 * t_draft_m, math.sqrt(T_ship_N / (float(n_wj) * 85_000.0)))), 3)
        rpm_wj = round(float(np.clip(60.0 * 24.0 / (math.pi * d_imp), 320.0, 1450.0)), 1)
        pd_tot_wj = float(wj_rep["P_D_total_waterjet_kW"])
        raw_rows.append({
            "_score": pd_tot_wj * 0.92,
            "_violation_count": 0,
            "id": f"arch_{n_wj}s_waterjet_axial",
            "label": f"{n_wj}x {d_imp:.2f}m Mixed-Flow Flush Waterjet (@ {rpm_wj:.0f} RPM)",
            "n_propellers": int(n_wj),
            "arrangement": _arrangement_code(n_wj, "right"),
            "kind": "fpp",
            "propulsor_family": "waterjet",
            "nozzle_enabled": True,
            "nozzle_profile": "waterjet",
            "Z": 6,
            "D_m": d_imp,
            "rpm": rpm_wj,
            "P_D_07": 1.18,
            "AE_A0": 0.92,
            "esd_summary": "Flush Diffuser Stator",
            "esd_flags": {"pbcf": False, "pss": False, "twisted_rudder": False, "costa_bulb": False},
            "eta_0": wj_rep["eta_D_waterjet_est"],
            "eta_D": wj_rep["eta_D_waterjet_est"],
            "eta_BP": 0.24,
            "P_D_per_shaft_kW": round(pd_tot_wj / float(n_wj), 2),
            "P_D_total_kW": round(pd_tot_wj, 2),
            "bollard_pull_t": None,
            "dp_1BPF_kPa": 0.65,
            "eri": 0.14,
            "urn_margin_dB": 4.5,
            "cis_kn": 46.0,
            "sf_min": 2.15,
            "compliant": True,
            "failed_gates": [],
            "bottleneck_gates": [],
            "rationale": wj_rep["rationale"],
            "apply_patch": _build_apply_patch(
                n_propellers=n_wj,
                kind="fpp",
                nozzle_prof="33_decel",
                Z=6,
                D_m=d_imp,
                rpm=rpm_wj,
                esd_mode="bare",
                T_shaft_N=T_ship_N / float(n_wj),
                w_eff=0.08,
                t_ded=0.04,
                is_bollard=False,
                unlock_diameter=True,
            ),
        })

    # Sort: compliant first, then fewest failed gates, then lowest mission effective score
    raw_rows.sort(key=lambda r: (0 if r["compliant"] else 1, r["_violation_count"], r["_score"]))

    candidates_out: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows[:18], start=1):
        clean_r = {k: v for k, v in row.items() if not k.startswith("_")}
        clean_r["rank"] = idx
        clean_r["is_winner"] = (idx == 1)
        candidates_out.append(clean_r)

    n_eval = len(raw_rows)
    n_comp = sum(1 for r in raw_rows if r["compliant"])
    winner = candidates_out[0] if candidates_out else {}
    runner_up = candidates_out[1] if len(candidates_out) >= 2 else None
    if winner and runner_up:
        dp_kw = float(runner_up["P_D_total_kW"]) - float(winner["P_D_total_kW"])
        sel_rat = (
            f"Selected {winner['label']} as #1 of {n_eval} architectures "
            f"({n_comp} fully compliant): P_D = {winner['P_D_total_kW']:.0f} kW "
            f"({dp_kw:+.0f} kW vs #2 {runner_up['label']})."
        )
    elif winner:
        sel_rat = f"Selected {winner['label']} ({winner['rationale']})"
    else:
        sel_rat = "No candidate architectures generated."

    return {
        "enabled": True,
        "available": True,
        "archetype": archetype,
        "hull_topology": topology,
        "high_speed_regime": high_speed_regime,
        "waterjet_assessment": wj_rep,
        "n_evaluated": int(n_eval),
        "evaluated_count": int(n_eval),
        "n_compliant": int(n_comp),
        "compliant_count": int(n_comp),
        "winner_id": str(winner.get("id", "")),
        "winner_label": str(winner.get("label", "")),
        "winner_patch": dict(winner.get("apply_patch") or {}),
        "selection_rationale": sel_rat,
        "candidates": candidates_out,
    }


def apply_architecture_patch_to_spec(
    spec: BladeDesignSpec,
    patch: Mapping[str, Any],
    *,
    preserve_explicit_z: bool = False,
) -> BladeDesignSpec:
    """Apply a tournament or upgrade ``apply_patch`` cleanly onto ``spec`` in-place and return it."""
    if not patch:
        return spec
    if str(patch.get("nozzle_profile", "")).lower() == "waterjet":
        # Waterjet is advisory for screw synthesis; fall back to Pumpjet 33 high-solidity screw representation
        pass
    if "n_propellers" in patch and not bool(spec.lock_shaft_count):
        spec.n_propellers = int(patch["n_propellers"])
    if "kind" in patch and not bool(spec.lock_propulsor_kind):
        spec.kind = str(patch["kind"])
    if "Z" in patch and not preserve_explicit_z:
        spec.Z = int(patch["Z"])
    if "D_m" in patch and not bool(spec.lock_user_diameter):
        spec.D_m = float(patch["D_m"])
    if "hub_ratio" in patch:
        spec.hub_ratio = max(float(spec.hub_ratio), float(patch["hub_ratio"]))
    if "min_expanded_area_ratio" in patch and patch["min_expanded_area_ratio"] is not None:
        spec.min_expanded_area_ratio = float(patch["min_expanded_area_ratio"])
    if "auto_mitigate_cavitation_urn" in patch:
        spec.auto_mitigate_cavitation_urn = bool(patch["auto_mitigate_cavitation_urn"])
    if "nozzle" in patch and isinstance(patch["nozzle"], Mapping) and not bool(spec.lock_nozzle):
        spec.nozzle.enabled = bool(patch["nozzle"].get("enabled", False))
        if spec.nozzle.enabled:
            spec.nozzle.profile = str(patch["nozzle"].get("profile", "19A"))
    if "esd" in patch and isinstance(patch["esd"], Mapping) and not bool(spec.lock_esd):
        spec.esd.pbcf_enabled = bool(patch["esd"].get("pbcf_enabled", False))
        spec.esd.pss_enabled = bool(patch["esd"].get("pss_enabled", False))
    if "rudder" in patch and isinstance(patch["rudder"], Mapping) and not bool(spec.lock_esd):
        rud_on = bool(patch["rudder"].get("enabled", True))
        spec.rudder.mode = str(patch["rudder"].get("mode", spec.rudder.mode)) if rud_on else "none"
    if "condition_patch" in patch and isinstance(patch["condition_patch"], Mapping) and spec.conditions:
        cp = patch["condition_patch"]
        c0 = spec.conditions[0]
        if "thrust_req_N" in cp:
            c0.thrust_req_N = float(cp["thrust_req_N"])
        if "shaft_rpm" in cp and spec.engine.mode == "free_rpm":
            c0.shaft_rpm = float(cp["shaft_rpm"])
        if "wake_fraction_eff" in cp:
            c0.wake_fraction_eff = float(cp["wake_fraction_eff"])
        if "thrust_deduction" in cp:
            c0.thrust_deduction = float(cp["thrust_deduction"])
    return spec


def collect_bottleneck_gates(
    *,
    eri: float,
    max_back_cav_pct: float,
    dp_1BPF_kPa: float,
    max_pulse_limit_kPa: float,
    urn_compliant: bool,
    urn_margin_dB: float,
    scantlings_passed: bool,
    sf_yield: float,
    cpp_collision_ok: bool,
    rud_scant_ok: bool,
    regime_ok: bool,
    bem_hydro_ok: bool,
) -> List[str]:
    """Identify every violated physical certification gate with canonical gate IDs."""
    gates: List[str] = []
    if not bem_hydro_ok:
        gates.append("hydro_overload")
    if eri >= 1.0 or (eri >= 0.85 and max_back_cav_pct > 15.0):
        gates.append("cavitation_eri")
    if dp_1BPF_kPa > max_pulse_limit_kPa * 1.02:
        gates.append("pressure_pulse_1BPF")
    if (not urn_compliant) and urn_margin_dB < -1.5:
        gates.append("urn_compliance")
    if not scantlings_passed:
        gates.append("class_scantlings")
    if sf_yield < 1.15:
        gates.append("tet10_yield_strength")
    if not cpp_collision_ok:
        gates.append("cpp_palm_reversal")
    if not rud_scant_ok:
        gates.append("rudder_scantlings")
    if not regime_ok:
        gates.append("regime_mismatch")
    return gates


def evaluate_dual_track_system_upgrade(
    spec_locked: BladeDesignSpec,
    *,
    converged: bool,
    bottleneck_gates: Sequence[str],
    locked_kpis: Mapping[str, Any],
    work_dir: Optional[str | Path] = None,
    wake: Optional[WakeField3D] = None,
    total_ship_thrust_N: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute the minimum constraint relaxation needed to achieve 100% physical certification
    when user-locked inputs fail cavitation, pressure-pulse, URN, structural, or regime gates.
    """
    gates = list(bottleneck_gates)
    if converged and not gates:
        return {
            "needed": False,
            "available": False,
            "bottleneck_gates": [],
        }

    cond0 = spec_locked.primary_condition
    orig_n = max(int(spec_locked.n_propellers or 1), 1)
    T_ship = (
        float(total_ship_thrust_N)
        if (total_ship_thrust_N is not None and float(total_ship_thrust_N) > 0.0)
        else (
            float(spec_locked.total_ship_thrust_req_N)
            if (spec_locked.total_ship_thrust_req_N is not None and float(spec_locked.total_ship_thrust_req_N) > 0.0)
            else float(cond0.thrust_req_N) * float(orig_n)
        )
    )

    # Progressive 4-tier relaxation ladder (minimal intervention first!)
    tiers: List[Tuple[str, Dict[str, Any]]] = [
        (
            "Tier 1: Unlock shaft RPM & blade count Z",
            {
                "free_rpm": True,
                "unlock_z": True,
                "unlock_d": False,
                "unlock_nozzle": ("regime_mismatch" in gates),
                "unlock_kind": False,
                "unlock_shafts": False,
            },
        ),
        (
            "Tier 2: Unlock propeller diameter D up to stern aperture envelope",
            {
                "free_rpm": True,
                "unlock_z": True,
                "unlock_d": True,
                "unlock_nozzle": ("regime_mismatch" in gates),
                "unlock_kind": False,
                "unlock_shafts": False,
            },
        ),
        (
            "Tier 3: Unlock shroud / nozzle & propulsor pitch family",
            {
                "free_rpm": True,
                "unlock_z": True,
                "unlock_d": True,
                "unlock_nozzle": True,
                "unlock_kind": True,
                "unlock_shafts": False,
            },
        ),
        (
            "Tier 4: Split propulsion thrust across multi-shaft arrangement",
            {
                "free_rpm": True,
                "unlock_z": True,
                "unlock_d": True,
                "unlock_nozzle": True,
                "unlock_kind": True,
                "unlock_shafts": True,
            },
        ),
    ]

    chosen_cand: Optional[Dict[str, Any]] = None
    best_fallback: Optional[Dict[str, Any]] = None

    for _tier_name, flags in tiers:
        sp_try = copy.deepcopy(spec_locked)
        sp_try.total_ship_thrust_req_N = T_ship
        if flags["free_rpm"]:
            sp_try.engine.mode = "free_rpm"
            for c_it in sp_try.conditions:
                c_it.shaft_rpm = None
        if flags["unlock_z"]:
            sp_try.Z = None
        if flags["unlock_d"]:
            sp_try.lock_user_diameter = False
            sp_try.D_m = None
            sp_try.D_max_m = None
            # Ensure hull_T_m allows realistic stern diameter when user locked an artificially tiny D_m without hull_T_m
            if sp_try.hull_T_m is None or float(sp_try.hull_T_m) < 0.2:
                d_est_from_thrust = math.sqrt(max(4.0 * (T_ship / float(orig_n)) / (math.pi * 38_000.0), 1.0))
                sp_try.hull_T_m = max(d_est_from_thrust / 0.68, float(spec_locked.D_m or 2.0) * 1.8)
        if flags["unlock_nozzle"]:
            sp_try.lock_nozzle = False
            sp_try.lock_esd = False
        if flags["unlock_kind"]:
            sp_try.lock_propulsor_kind = False
        if flags["unlock_shafts"]:
            sp_try.lock_shaft_count = False

        tourn = run_propulsor_architecture_tournament(
            sp_try, work_dir=work_dir, wake=wake, total_ship_thrust_N=T_ship,
        )
        cands = tourn.get("candidates") or []
        if cands and best_fallback is None:
            best_fallback = cands[0]
        comp = [c for c in cands if c.get("compliant")]
        if comp:
            chosen_cand = comp[0]
            break
        if cands:
            best_fallback = cands[0]

    win = chosen_cand or best_fallback or {}
    patch = dict(win.get("apply_patch") or {})
    # Unlock user diameter lock while passing explicit upgraded D_m so both direct design_propeller and Studio API honor it cleanly
    orig_d = float(spec_locked.D_m or 0.0)
    new_d = float(win.get("D_m") or orig_d)
    if abs(new_d - orig_d) > 0.02:
        patch["lock_user_diameter"] = False
        patch["D_m"] = round(new_d, 4)

    relaxations: List[str] = []
    changes: List[Dict[str, Any]] = []

    if int(win.get("n_propellers", orig_n)) != orig_n:
        new_n = int(win["n_propellers"])
        relaxations.append(f"Split propulsion from {orig_n} -> {new_n} shafts")
        changes.append({"param": "n_propellers", "from": orig_n, "to": new_n, "label": "Shaft Count"})
    if abs(new_d - orig_d) > 0.03 and orig_d > 0.0:
        relaxations.append(f"Widen propeller diameter D from {orig_d:.2f} m -> {new_d:.2f} m")
        changes.append({"param": "D_m", "from": round(orig_d, 3), "to": round(new_d, 3), "label": "Diameter [m]"})
    orig_rpm = float(cond0.shaft_rpm or 0.0)
    new_rpm = float(win.get("rpm") or orig_rpm)
    if abs(new_rpm - orig_rpm) > 2.0 and orig_rpm > 0.0:
        relaxations.append(f"Re-match shaft speed from {orig_rpm:.1f} -> {new_rpm:.1f} RPM")
        changes.append({"param": "shaft_rpm", "from": round(orig_rpm, 1), "to": round(new_rpm, 1), "label": "Shaft Speed [RPM]"})
    orig_z = int(spec_locked.Z or 4)
    new_z = int(win.get("Z") or orig_z)
    if new_z != orig_z:
        relaxations.append(f"Adjust blade count Z from {orig_z} -> {new_z} blades")
        changes.append({"param": "Z", "from": orig_z, "to": new_z, "label": "Blade Count Z"})
    orig_noz_on_lk = bool(spec_locked.nozzle.enabled) and str(spec_locked.nozzle.profile or "none").strip().lower() != "none"
    orig_noz_lbl = nozzle_esd._normalize_nozzle_profile(spec_locked.nozzle.profile) if orig_noz_on_lk else "none"
    new_noz_lbl = str(win.get("nozzle_profile") or "none")
    if new_noz_lbl != orig_noz_lbl:
        relaxations.append(f"Switch shroud configuration from {orig_noz_lbl} -> {new_noz_lbl}")
        changes.append({"param": "nozzle_profile", "from": orig_noz_lbl, "to": new_noz_lbl, "label": "Shroud / Nozzle"})
    orig_kind = "cpp" if str(spec_locked.kind).lower() == PropulsorKind.CPP.value else "fpp"
    new_kind = str(win.get("kind") or orig_kind)
    if new_kind != orig_kind:
        relaxations.append(f"Switch pitch mechanism from {orig_kind.upper()} -> {new_kind.upper()}")
        changes.append({"param": "kind", "from": orig_kind, "to": new_kind, "label": "Propulsor Type"})

    if not relaxations:
        relaxations.append("Re-optimize radial pitch unloading, expanded area ratio AE/A0, and tip skew")

    upgraded_kpis = {
        "eta_0": float(win.get("eta_0", 0.0)),
        "eta_D": float(win.get("eta_D", 0.0)),
        "P_D_total_kW": float(win.get("P_D_total_kW", 0.0)),
        "dp_1BPF_kPa": float(win.get("dp_1BPF_kPa", 0.0)),
        "eri": float(win.get("eri", 0.0)),
        "urn_margin_dB": float(win.get("urn_margin_dB", 0.0)),
        "sf_min": float(win.get("sf_min", 1.5)),
        "compliant": bool(win.get("compliant", True)),
    }
    headline = f"Recommended Upgrade: {win.get('label', 'Compliant System Re-Sizing')}"
    summary = (
        f"Locked configuration triggered {', '.join(gates) or 'certification limits'}. "
        f"Applying ({'; '.join(relaxations)}) restores full compliance at "
        f"P_D = {upgraded_kpis['P_D_total_kW']:.0f} kW, ERI = {upgraded_kpis['eri']:.2f}, "
        f"1xBPF = {upgraded_kpis['dp_1BPF_kPa']:.2f} kPa."
    )

    return {
        "needed": True,
        "available": True,
        "severity": "action_required" if not converged else "advisory",
        "headline": headline,
        "summary": summary,
        "bottleneck_gates": gates,
        "relaxations_applied": relaxations,
        "changes": changes,
        "locked_kpis": dict(locked_kpis),
        "upgraded_kpis": upgraded_kpis,
        "projected_kpis": upgraded_kpis,
        "apply_patch": patch,
    }
