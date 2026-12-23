"""
propdesign.py — recommended data for the design of the propeller, from a run's resistance and wake.

    design(results, params, cfg, hull=None) -> the basis, the propulsion factors, the room at the stern, the candidates
                                               (Wageningen B-series, Z = 3 to 6) and the recommendation
    run(work_dir)                           -> the same from a run folder: post/propeller_design.json, .csv and .png, and
                                               a summary in post/resistance_results.json
    python -m hullres.propdesign <run folder>

At the ship's scale when the run has one (the resistance's ITTC-78 extrapolation), else at the hull's own scale.

The chain, each step a published method:
1. The resistance R_T and speed: the ITTC-78 extrapolation of the CFD resistance (R_TS at V_S), or the CFD resistance
   itself; before a run, the empirical estimate selected for the hull and speed.
2. The wake w, thrust deduction t and relative rotative efficiency eta_R: the CFD self-propulsion point when the run has
   one (taken to the ship by ITTC-78); otherwise Holtrop's 1984 single-screw formulas (Holtrop and Mennen's 1982 for twin screws).  The CFD nominal wake at the disk
   is given beside them (taken to the ship by the ITTC-78 wake scaling): the nominal wake is the towed hull's, the
   effective wake the propeller works in is usually lower.
3. The room: the largest disk that meets the class clearances at this stern (``sternroom.fit``, from
   propeller_design.max_diameter_over_T x T down), and its shaft immersion.
4. For each blade number: the blade area from Keller's criterion (rounded up to 0.05, within the series' tested range),
   the pitch ratio and rate of revolutions of the best open-water efficiency for the thrust T = R_T / (1 - t) at
   V_A = V (1 - w) at that diameter, Burrill's back-cavitation check at 0.7 R (the blade area raised until it passes),
   then eta_D = eta_0 eta_H eta_R, P_D = P_E / eta_D and the brake power with the shaft efficiency and the margins.
   With a shaft speed given: also the optimum diameter at that speed, taken to 0.95 of the open-water optimum for the
   behind condition (Carlton, single screw), at most the room.
5. The recommendation: the best eta_D that passes the cavitation check within the series; among candidates within
   0.5 % of it (equal for a preliminary design), the preferred blade number (five for a conventional single-screw
   stern, ABS); the others with the reason.

Out of scope here (the later propeller-design subsystem): twin screws, ducted, controllable-pitch and highly skewed
propellers, the blade's section design, strength and the hull-excitation analysis.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import naval_arch as na
from . import propdesign_opt as po
from . import propeller as pr

DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "blades": [3, 4, 5, 6],
    "shaft_rpm": None,                 # an engine or shaft speed (the ship's): also the optimum diameter at that speed
    "max_diameter_over_T": 0.75,       # MAN table 2.01: d/T_design up to 0.65 bulkers and tankers, 0.75 container ships
    "wake_source": "auto",             # auto: the CFD self-propulsion point, else Holtrop; holtrop; cfd_nominal
    "cavitation_line": "5",            # Burrill's back-cavitation line, %: 5 (the merchant limit) or 10 (ABS, modern sections)
    "keller_K": None,                  # 0.2 single screw (Keller)
    "shaft_efficiency": 0.99,          # MAN: 0.99 direct drive and a short shaft, 0.98 a long shaft, 0.95-0.96 a gearbox
    "sea_margin": 0.15,                # MAN: 15 % as a first estimate (10-30 %)
    "engine_margin": 0.10,             # MAN: 10 % (10-30 %)
    "vapour_pressure_Pa": na.P_VAPOUR_15C,
    "atmospheric_pressure_Pa": na.P_ATM,
    "behind_diameter_factor": None,    # Carlton: the behind-hull diameter 0.95 (single screw) or 0.97 (twin) of the open-water optimum
    "prefer_blades": "auto",           # ABS: five blades favoured for a conventional single-screw stern; none for twin (null: none)
    "tie_tolerance": 0.005,            # candidates within this share of the best eta_D count as equal: the preferred Z wins
    # the diameter when no shaft speed is given: "efficiency" the smallest whose best eta_D is within diameter_tolerance of
    # the best over every diameter that fits (a lightly loaded propeller gets smaller for almost no power, a heavily loaded
    # one stays near the largest); "largest" the largest that fits the stern
    "diameter_rule": "efficiency",
    "diameter_tolerance": 0.01,
    "diameter_floor": 0.5,             # the smallest diameter tried, over the largest that fits
    "diameter_step": 0.02,             # the step of the diameters tried, over the largest that fits
    "reynolds_correction": True,       # Oosterveld & van Oossanen (1975) dKT, dKQ when full-scale Re_075R > 2.5e6
}

# the Wageningen B-series as tested (Oosterveld and van Oossanen 1975; Helma 2019, table 2): blade-area ratios per Z
AE_RANGE = {2: (0.30, 0.38), 3: (0.35, 0.80), 4: (0.40, 1.00), 5: (0.45, 1.05), 6: (0.50, 0.95), 7: (0.55, 0.85)}

OUT_OF_SCOPE = ("more than two propellers, ducted, controllable-pitch and highly skewed propellers, the blade sections, strength, and "
                "the hull-excitation analysis: the later propeller-design subsystem")

Z_NOTE = ("Blade number: in a single-screw wake an odd number gives less alternating thrust (opposite blades of an even "
          "number pass the centre-plane wake peak together), and ABS favours five blades for a conventional stern unless "
          "a resonance is expected; four is the most common on merchant ships (MAN), fewer blades are slightly more "
          "efficient, six turn about 10 % slower at the same diameter. Keep the blade-rate frequency Z n at least 20 % "
          "from the hull's and the shafting's natural frequencies (ABS).")


Z_NOTE_TWIN = ("Blade number: twin screws on open shafts or struts show no preference between odd and even numbers (ABS); four is "
               "the most common on merchant ships (MAN), fewer blades are slightly more efficient, six turn about 10 % slower at "
               "the same diameter. Keep the blade-rate frequency Z n at least 20 % from the hull's and the shafting's natural "
               "frequencies (ABS).")


def settings(cfg: Optional[dict], n_propellers: Optional[int] = None) -> Dict[str, Any]:
    """The design settings; those that differ between one and two screws follow the number of propellers unless given:
    Keller's K (0.2 / 0.1), the behind-hull diameter factor (0.95 / 0.97, Carlton), the preferred blade number (5 / none)."""
    s = dict(DEFAULTS)
    given = {k: v for k, v in (((cfg or {}).get("propeller_design")) or {}).items() if v is not None or k == "shaft_rpm"}
    s.update(given)
    if n_propellers is None:
        from .arrangement import n_propellers as _n

        n_propellers = _n(cfg or {})
    N = int(n_propellers)
    s["n_propellers"] = N
    if s.get("behind_diameter_factor") in (None, "", "auto"):
        s["behind_diameter_factor"] = 0.95 if N == 1 else 0.97
    if s.get("prefer_blades") == "auto":
        s["prefer_blades"] = 5 if N == 1 else None
    return s


def _f(x, default=None):
    try:
        v = float(x)
        return v if v == v else default
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------------------------------------------- the basis
def _scale(results: Optional[dict], cfg: dict) -> float:
    e = (results or {}).get("ittc78") or {}
    if e.get("scale"):
        return float(e["scale"])
    from . import tank

    x = tank.extrapolation(cfg)
    return float(x.get("scale") or 1.0) if x.get("enabled") else 1.0


def _hull_input(params: dict, results: Optional[dict], cfg: dict, lam: float, rho: float, mu: float) -> na.HoltropInput:
    h = (results or {}).get("hydrostatics") or params.get("hydrostatics") or {}
    f = (results or {}).get("features") or params.get("features") or {}
    return na.holtrop_input(h, f, cfg.get("holtrop"), rho=rho, mu=mu, g=na.G, lam=lam)


def _extrapolate(results: dict, cfg: dict, lam: float) -> Dict[str, Any]:
    """The ITTC-78 extrapolation of the CFD resistance, for a run post-processed without it (the same settings as the
    post stage's)."""
    from . import tank

    fs = results["full_ship"]
    e = tank.extrapolation(cfg)
    V_S = float(e.get("ship_speed_ms") or float(fs["speed"]) * math.sqrt(lam))
    S_S = float(fs["wetted_area"]) * lam ** 2
    c_aa = na.air_resistance_coefficient(e.get("air_transverse_area_m2"), S_S, cd_air=float(e.get("air_drag_coefficient") or 0.8),
                                         rho_air=float(e.get("air_density") or 1.226))
    out = na.ittc78_extrapolate(c_t_model=float(fs["C_T"]), re_model=float(fs["re"]), one_plus_k=float(fs["one_plus_k"]), scale=lam,
                                speed_ship=V_S, length_ship=float(fs["length"]) * lam, wetted_area_ship=S_S,
                                roughness_ks=float(e.get("roughness_ks", 150e-6)), c_a=_f(e.get("c_a")), c_aa=c_aa,
                                roughness_method=str(e.get("roughness_method") or "1978"))
    out["computed_here"] = True
    return out


def basis(results: Optional[dict], params: dict, cfg: dict) -> Dict[str, Any]:
    """The speed, the water and the resistance the propeller is designed for, at the design scale."""
    lam = _scale(results, cfg)
    e = (results or {}).get("ittc78") or {}
    fs = (results or {}).get("full_ship") or {}
    if lam > 1.0 + 1e-12 and not e and fs.get("C_T") and fs.get("re") and fs.get("one_plus_k"):
        e = _extrapolate(results, cfg, lam)
    water = (params.get("fluids") or {}).get("water") or {}
    V_m = _f(fs.get("speed")) or _f((params.get("speed") or {}).get("V"))
    if lam > 1.0 + 1e-12:
        V = _f(e.get("speed_ship")) or V_m * math.sqrt(lam)
        rho, mu = _f(e.get("rho_ship"), na.RHO_SEA_15C), _f(e.get("mu_ship"), na.MU_SEA_15C)
    else:
        V, rho, mu = V_m, _f(water.get("rho"), 998.2), _f(water.get("mu"), 1.0016e-3)
    hin = _hull_input(params, results, cfg, lam, rho, mu)
    h_dict = (results or {}).get("hydrostatics") or params.get("hydrostatics") or {}
    f_dict = (results or {}).get("features") or params.get("features") or {}
    hm = na.empirical_resistance(hin, V, hyd=h_dict, feats=f_dict, cfg=cfg, include_correlation_allowance=True)
    out = {"scale": lam, "at": "the ship" if lam > 1.0 + 1e-12 else "the hull's own scale", "V": V, "knots": V / 0.5144444,
           "rho": rho, "mu": mu, "L": hin.L, "B": hin.B, "T": hin.T, "S": hin.S,
           "holtrop": {"R_T": hm.R_T, "C_F": hm.cf, "one_plus_k1": hm.one_plus_k1, "C_A": hm.notes.get("c_a", 0.0), "P_E": hm.P_E,
                       "regime": hm.notes.get("regime", "displacement_holtrop")}}
    if lam > 1.0 + 1e-12 and _f(e.get("R_TS")):
        out.update(R_T=float(e["R_TS"]), R_T_source="the CFD resistance extrapolated to the ship (ITTC-78)",
                   C_F=_f(e.get("C_FS")), one_plus_k=_f(e.get("one_plus_k")), ittc78=e)
    elif lam <= 1.0 + 1e-12 and _f(fs.get("R_total")):
        out.update(R_T=float(fs["R_total"]), R_T_source="the CFD resistance", C_F=_f(fs.get("C_F_ittc57")), one_plus_k=_f(fs.get("one_plus_k")))
    else:
        regime = out["holtrop"]["regime"]
        method = {
            "displacement_holtrop": "Holtrop and Mennen",
            "semi_displacement_holtrop_savitsky_blend": "Holtrop and Savitsky blend",
            "savitsky_planing": "Savitsky planing",
            "submerged_hoerner": "Hoerner submerged body",
            "multihull_molland_insel": "Molland and Insel multihull",
            "swath_molland": "Molland SWATH",
            "barge_hoerner_bluff": "Hoerner bluff barge",
            "bollard_static": "Static bollard",
        }.get(regime, regime.replace("_", " "))
        out.update(R_T=hm.R_T, R_T_source=f"{method} estimate for {out['at']} (no CFD resistance yet)",
                   C_F=hm.cf, one_plus_k=hm.one_plus_k1)
    out["P_E"] = out["R_T"] * V
    out["_hin"] = hin
    return out


# ------------------------------------------------------------------------------------------------------ the factors
def _nominal_ship(results: dict, t: float, e: Optional[dict] = None, b: Optional[dict] = None) -> Optional[Dict[str, float]]:
    nw = (results or {}).get("nominal_wake") or {}
    e = e or (results or {}).get("ittc78") or {}
    w_n = _f(nw.get("w_nominal"))
    if w_n is None:
        return None
    out = {"w_n_model": w_n, "disk": nw.get("disk")}
    if e.get("C_FS") and e.get("C_FM") and e.get("one_plus_k"):
        out["w_n_ship"] = pr.full_scale_wake(w_n, t, float(e["one_plus_k"]), float(e["C_FS"]), float(e["C_FM"]), float(e.get("delta_C_F") or 0.0))
    elif b and float(b.get("scale") or 1.0) > 1.0 + 1e-12:
        fs = (results or {}).get("full_ship") or {}
        c_fs = _f(b.get("C_F")) or _f((b.get("holtrop") or {}).get("C_F"))
        c_fm = _f(fs.get("C_F_ittc57")) or _f(fs.get("C_F"))
        opk = _f(b.get("one_plus_k")) or _f(fs.get("one_plus_k")) or _f((b.get("holtrop") or {}).get("one_plus_k1"))
        if c_fs and c_fm and opk:
            out["w_n_ship"] = pr.full_scale_wake(w_n, t, float(opk), float(c_fs), float(c_fm), 0.0)
    return out


def cfd_point_unusable(pw: Dict[str, Any], scale: float = 1.0) -> Optional[str]:
    """Why the CFD self-propulsion point must not set the design's w, t and eta_R, or None when it may: a loop that did
    not settle (unless its point is a mean over whole periods of the resistance's oscillation), or factors outside
    the design range. Direct, native-scale results allow small negative transom factors. For extrapolation to
    the ship use the narrower design bounds on t and wake to avoid carrying anomalous model results to full scale."""
    if not pw or _f(pw.get("t")) is None:
        return "there is no self-propulsion point"
    if not pw.get("settled") and "period" not in str(pw.get("point_basis") or ""):
        return "its thrust balance had not settled"
    t = float(pw["t"])
    ship = pw.get("ship") or {}
    if float(scale) > 1.0 + 1e-12:
        if not 0.0 <= t <= 0.5:
            return f"its thrust deduction t = {t:.3f} is outside 0 to 0.5"
        w = _f(ship.get("w_TS")) if ship else _f(pw.get("w_T"))
        if w is None or not 0.0 <= w <= 0.7:
            return f"its wake fraction {w} is outside 0 to 0.7"
        if ship:
            t_ship = _f(ship.get("t"))
            if t_ship is None or not 0.0 <= t_ship <= 0.5:
                return f"its ship thrust deduction t = {t_ship} is missing or outside 0 to 0.5"
        return None
    if not -0.08 <= t < 0.55:
        return f"its thrust deduction t = {t:.3f} is outside -0.08 to 0.55"
    w = _f(pw.get("w_T"))
    if w is None or not -0.12 <= w < 0.75:
        return f"its wake fraction {w} is outside -0.12 to 0.75"
    return None


def factors(results: Optional[dict], b: Dict[str, Any], D: float, s: Dict[str, Any], *, prefer_pass1_nominal: bool = True) -> Dict[str, Any]:
    """w, t and eta_R (eta_R a function of the blade area for Holtrop's single-screw form), with where they came from."""
    hin = b["_hin"]
    N = int(s.get("n_propellers") or 1)
    hp = na.holtrop_propulsion(hin, D, b["holtrop"]["C_F"], b["holtrop"]["one_plus_k1"], b["holtrop"]["C_A"], screws=N)
    out: Dict[str, Any] = {"holtrop": {k: v for k, v in hp.items() if not isinstance(v, dict)}
                           | {"typical_ranges": {k: list(v) for k, v in (hp.get("typical_ranges") or {}).items()}}}
    pw = (results or {}).get("powering") or {}
    ship = pw.get("ship") or {}
    src = str(s.get("wake_source") or "auto").lower()
    nominal = _nominal_ship(results or {}, hp["t"], b.get("ittc78"), b=b)
    if nominal:
        out["nominal"] = nominal

    def eta_R_holtrop(AE: float, PD: float = 1.0) -> float:
        return na.holtrop_propulsion(hin, D, b["holtrop"]["C_F"], b["holtrop"]["one_plus_k1"], b["holtrop"]["C_A"], AE_A0=AE, P_D=PD,
                                     screws=N)["eta_R"]

    unusable = cfd_point_unusable(pw, b["scale"])
    if unusable and _f(pw.get("t")) is not None:
        out["cfd_point_not_used"] = unusable
        out["cfd_point"] = {"t": _f(pw.get("t")), "w_T": _f(pw.get("w_T")), "w_TS": _f(ship.get("w_TS")), "settled": pw.get("settled"),
                            "basis": pw.get("point_basis")}
    if src == "auto" and not unusable and _f(pw.get("t")) is not None and _f(pw.get("w_T")) is not None:
        if b["scale"] > 1.0 + 1e-12 and ship:
            w, t, eR = float(ship["w_TS"]), float(ship["t"]), _f(ship.get("eta_R"), 1.0)
            how = "the CFD self-propulsion point taken to the ship (ITTC-78: t and eta_R the model's, w_TS from w_TM)"
        else:
            w, t, eR = float(pw["w_T"]), float(pw["t"]), _f(pw.get("eta_R"), 1.0)
            how = "the CFD self-propulsion point"
        out.update(w=w, t=t, eta_R_fixed=eR, source=how, tested_D=_f(((results or {}).get("powering") or {}).get("D")))
        out["eta_R"] = lambda AE, PD=1.0, _e=eR: _e
        out["self_propelled"] = True
        return out
    use_pass1_nom = nominal and (
        src in ("cfd_nominal", "auto_pass1", "pass1_nominal")
        or (src == "auto" and prefer_pass1_nominal and not out.get("cfd_point_not_used"))
    )
    if use_pass1_nom:
        w = float(nominal.get("w_n_ship", nominal["w_n_model"]))
        out.update(
            w=w,
            t=hp["t"],
            wake_from_pass1_nominal=True,
            source="the CFD nominal wake at the disk"
            + (" taken to the ship (ITTC-78)" if "w_n_ship" in nominal else "")
            + " (an upper estimate of the effective wake), Holtrop's t and eta_R",
        )
    else:
        out.update(w=hp["w"], t=hp["t"], source=hp["method"] + ": the effective wake, the thrust deduction and eta_R"
                   + (f" (the CFD self-propulsion point was not used: {out['cfd_point_not_used']})" if out.get("cfd_point_not_used") else ""))
    out["eta_R"] = eta_R_holtrop
    out["self_propelled"] = False
    return out


# ---------------------------------------------------------------------------------------------------------- the room
def room(params: dict, cfg: dict, hull, s: Dict[str, Any], lam: float) -> Dict[str, Any]:
    """The largest disk that fits this stern with the class clearances, at the design scale (D, the shaft immersion)."""
    from . import sternroom

    f = params.get("features") or {}
    h = params.get("hydrostatics") or {}
    T_m = float(h.get("T") or f.get("T_mid") or f.get("T_max"))
    pc = (cfg.get("propeller") or {})
    hub = float(pc.get("hub_ratio") or 0.18)
    D0 = float(s["max_diameter_over_T"]) * T_m
    out: Dict[str, Any] = {"D0_model": D0, "max_diameter_over_T": float(s["max_diameter_over_T"])}
    r = None
    if hull is not None and f.get("z_keel") is not None:
        try:
            N = int(s.get("n_propellers") or 1)
            yf = None
            yb = pc.get("y_over_B")
            if N >= 2 and yb not in (None, "", "auto") and abs(float(yb)) > 0 and (params.get("hydrostatics") or {}).get("BWL"):
                yf = abs(float(yb)) * float(params["hydrostatics"]["BWL"])          # 0: searched
            r = sternroom.fit(hull, f, D0, hub, sternroom.requirements(pc, n_propellers=N), 0.0, n_propellers=N, y_fixed=yf)
        except Exception as exc:
            out["note"] = f"the stern's room was not measured ({type(exc).__name__}: {exc})"
    if r is not None:
        out["sources"] = sternroom.sources(N)
        out.update(D_model=r["diameter"], x_model=r["x"], y_model=r.get("y", 0.0), z_model=r["z"], rule=sternroom.rule_text(r, f),
                   clearances={k: r.get(k) for k in ("tip_clearance_over_D", "clearance_07R_over_D", "tip_immersion_over_D",
                                                     "baseline_clearance_over_D", "gap_above_tip_over_D")},
                   requirements=r.get("requirements"), measured=True)
    else:
        z_c = -T_m + (0.035 + 0.5) * D0
        out.update(D_model=D0, x_model=None, z_model=z_c, measured=False,
                   rule=out.get("note") or "the stern's room was not measured (no hull): the largest diameter asked")
    out["D"] = lam * float(out["D_model"])
    out["h_shaft"] = lam * (0.0 - float(out["z_model"]))           # the still waterline at z = 0 in the CFD frame
    out["D_over_T"] = float(out["D_model"]) / T_m
    return out


# ------------------------------------------------------------------------------------------------------ candidates
def _round_up(x: float, step: float = 0.05) -> float:
    return round(math.ceil(x / step - 1e-9) * step, 4)


def local_cavitation_numbers(
    D: float,
    n: float,
    V_A: float,
    h_shaft: float,
    rho: float,
    *,
    theta_rad: float = 0.0,
    r_over_R: float = 0.70,
    p_atm: float = na.P_ATM,
    p_v: float = na.P_VAPOUR_15C,
    g: float = na.G,
) -> Dict[str, float]:
    """Local azimuthal cavitation numbers ``sigma_n`` and ``sigma_0.7R`` using ``h(r, theta) = h_shaft - r cos(theta)``.

    ``theta_rad = 0.0`` corresponds to 12-o'clock top-of-disk minimum hydrostatic immersion ``h_shaft - r``.
    """
    R = 0.5 * float(D)
    r_loc = float(r_over_R) * R
    h_loc = max(float(h_shaft) - r_loc * math.cos(float(theta_rad)), 0.05)
    h_top_07 = max(float(h_shaft) - 0.70 * R, 0.05)
    dp_shaft = max(float(p_atm) + float(rho) * float(g) * float(h_shaft) - float(p_v), 1.0e-3)
    dp_loc = max(float(p_atm) + float(rho) * float(g) * h_loc - float(p_v), 1.0e-3)
    dp_top_07 = max(float(p_atm) + float(rho) * float(g) * h_top_07 - float(p_v), 1.0e-3)

    q_nd = max(0.5 * float(rho) * ((float(n) * float(D)) ** 2), 1.0e-9)
    va_pos = max(float(V_A), 0.0)
    q_07 = max(0.5 * float(rho) * (va_pos * va_pos + (0.70 * math.pi * float(n) * float(D)) ** 2), 1.0e-9)
    q_loc = max(0.5 * float(rho) * (va_pos * va_pos + (float(r_over_R) * math.pi * float(n) * float(D)) ** 2), 1.0e-9)
    return {
        "h_local_m": h_loc,
        "h_top_07R_m": h_top_07,
        "sigma_n": dp_shaft / q_nd,
        "sigma_n_local": dp_loc / q_nd,
        "sigma_07R_shaft": dp_shaft / q_07,
        "sigma_07R_top": dp_top_07 / q_07,
        "sigma_local": dp_loc / q_loc,
    }


def _pitch_for_thrust(
    T: float,
    V_A: float,
    n: float,
    D: float,
    Z: int,
    AE: float,
    rho: float,
    nu: Optional[float] = None,
    reynolds_correction: bool = False,
) -> Optional[float]:
    J = max(float(V_A), 0.0) / (n * D)
    need = T / (rho * n * n * D ** 4)
    lo, hi = po.PD_RANGE

    def kt(PD):
        return po._kt_kq(Z, AE, PD, J, V_A=V_A, D=D, nu=nu, reynolds_correction=reynolds_correction, n=n)[0]
    if kt(lo) > need or kt(hi) < need:
        return None
    for _ in range(80):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if kt(m) < need else (lo, m)
    return 0.5 * (lo + hi)


def _evaluate(Z: int, D: float, T_req: float, V_A: float, b: Dict[str, Any], fac: Dict[str, Any], s: Dict[str, Any], h: float,
              n_given: Optional[float] = None) -> Dict[str, Any]:
    rho = b["rho"]
    nu = float(b["mu"]) / float(rho) if b.get("mu") and rho else None
    re_corr = bool(s.get("reynolds_correction", True))
    pv, pa = float(s["vapour_pressure_Pa"]), float(s["atmospheric_pressure_Pa"])
    lo, hi = AE_RANGE.get(Z, (0.30, 1.05))
    N = int(s.get("n_propellers") or 1)                         # T_req is each propeller's thrust
    AE_k = na.keller_area_ratio(T_req, D, h, Z, rho, K=s.get("keller_K"), screws=N, p_atm=pa, p_v=pv)
    AE = min(max(lo, _round_up(AE_k)), hi)
    c: Dict[str, Any] = {"Z": Z, "D": D, "AE_keller": AE_k, "mode": "the shaft speed given" if n_given else "the largest diameter the stern allows",
                         "AE_series": [lo, hi], "AE_start": AE}
    reasons: List[str] = []
    trail: List[Dict[str, Any]] = []                            # each blade area tried: its pitch, speed, efficiency and Burrill
    if AE_k > hi + 1e-9:
        reasons.append(f"Keller asks for A_E/A_0 {AE_k:.2f}, more than the series' {hi:.2f} for {Z} blades")
    while True:
        if n_given:
            PD = _pitch_for_thrust(T_req, V_A, n_given, D, Z, AE, rho, nu=nu, reynolds_correction=re_corr)
            if PD is None:
                c.update(AE_A0=AE, passes=False, reasons=reasons + ["no pitch ratio of the series gives the thrust at this speed and diameter"])
                return c
            J = max(float(V_A), 0.0) / (n_given * D)
            o = po._point(Z, AE, PD, J, V_A, D, rho, nu=nu, reynolds_correction=re_corr, n_override=n_given)
        else:
            o = po.optimum_for_diameter(T_req, V_A, D, rho, Z, AE, nu=nu, reynolds_correction=re_corr)
            if o is None:
                c.update(AE_A0=AE, passes=False, reasons=reasons + ["the thrust is beyond the series at this diameter"])
                return c
        bur = na.burrill(T_req, D, o["n"], V_A, o["P_D"], AE, h, rho, str(s["cavitation_line"]), p_atm=pa, p_v=pv)
        trail.append({"AE_A0": AE, "P_D": o["P_D"], "rpm": 60.0 * float(o["n"]), "eta_0": o["eta_0"], "tau_c": bur["tau_c"],
                      "tau_limit": bur["tau_limit"], "margin": bur["margin"], "sigma_07R": bur["sigma_07R"]})
        if bur["margin"] >= 0.0 or AE >= hi - 1e-9:
            break
        AE = min(hi, round(AE + 0.05, 2))
    if bur["margin"] < 0.0:
        reasons.append(f"above Burrill's {s['cavitation_line']} % back-cavitation line even at A_E/A_0 {AE:.2f} "
                       f"(tau_c {bur['tau_c']:.3f} against {bur['tau_limit']:.3f})")
    eta_R = float(fac["eta_R"](AE, o["P_D"]))
    w, t = float(fac["w"]), float(fac["t"])
    eta_H = (1.0 - t) / max(1.0 - w, 1.0e-9)
    eta_D = o["eta_0"] * eta_H * eta_R
    n = float(o["n"])
    Q_shaft = o["KQ"] * rho * n * n * D ** 5 / max(eta_R, 1.0e-9)
    if eta_D > 1.0e-12 and float(b.get("V") or 0.0) > 1.0e-9:
        P_D = b["P_E"] / eta_D                                  # in total: every shaft together
    else:
        P_D = N * 2.0 * math.pi * n * Q_shaft                   # exact shaft power down to V == 0 bollard pull!
    P_B = P_D / float(s["shaft_efficiency"])
    P_serv = P_B * (1.0 + float(s["sea_margin"]))
    P_mcr = P_serv / (1.0 - float(s["engine_margin"]))
    cav_nums = local_cavitation_numbers(D, n, V_A, h, rho, theta_rad=0.0, r_over_R=0.70, p_atm=pa, p_v=pv)
    eta_bp = float(o.get("eta_d_bollard", po._eta_d_bollard_from_kt_kq(o["KT"], o["KQ"])))
    at_edge = o["P_D"] <= po.PD_RANGE[0] + 1e-3 or o["P_D"] >= po.PD_RANGE[1] - 1e-3
    if at_edge:
        reasons.append(f"the pitch ratio {o['P_D']:.3f} is at the edge of the series (0.5 to 1.4)")
    c.update(AE_A0=AE, P_D=o["P_D"], J=o["J"], KT=o["KT"], KQ=o["KQ"], eta_0=o["eta_0"], eta_d_bollard=eta_bp,
             n=n, rpm=60.0 * n, T=T_req,
             Q=Q_shaft, eta_R=eta_R, eta_H=eta_H, eta_D=eta_D, P_D_W=P_D, P_B_W=P_B,
             P_service_W=P_serv, P_MCR_W=P_mcr, n_propellers=N, P_D_shaft_W=P_D / N, P_B_shaft_W=P_B / N, P_MCR_shaft_W=P_mcr / N,
             tip_speed=math.pi * n * D, blade_rate_Hz=Z * n,
             sigma_n=cav_nums["sigma_n"], sigma_07R_top=cav_nums["sigma_07R_top"],
             Re_075R=o.get("Re_075R"), reynolds_corrected=bool(o.get("reynolds_corrected")),
             burrill=bur, cavitation_ok=bur["margin"] >= 0.0, passes=bur["margin"] >= 0.0 and AE_k <= hi + 1e-9, at_series_edge=bool(at_edge),
             reasons=reasons, area_trail=trail)
    return c


def room_from_disk(params: dict, lam: float) -> Optional[Dict[str, Any]]:
    """The room of a run that already has its disk: the disk the mesh was built for (the largest that fits the stern, placed
    by ``sternroom.fit``), at the design scale.  A smaller disk on the same shaft centre keeps every clearance, so the
    design may choose any diameter up to this one.  None without a placed disk."""
    p = params.get("propeller") or {}
    if not p.get("diameter") or p.get("x") is None or p.get("z") is None:
        return None
    D_m = float(p.get("mesh_diameter") or p["diameter"])
    f = params.get("features") or {}
    T_m = float((params.get("hydrostatics") or {}).get("T") or f.get("T_mid") or f.get("T_max") or 1.0)
    return {"D_model": D_m, "x_model": float(p["x"]), "y_model": abs(float(p.get("y") or 0.0)), "z_model": float(p["z"]),
            "D": lam * D_m, "h_shaft": lam * (0.0 - float(p["z"])), "D_over_T": D_m / T_m, "measured": True,
            "rule": "the disk the mesh is built for: the largest that fits the stern (any smaller one on its shaft centre keeps every "
                    "clearance)", "from_disk": True}


def _scaled_room(rm: Dict[str, Any], f: float) -> Dict[str, Any]:
    """The room with a disk f times the largest, on the same shaft centre (the shaft's immersion unchanged)."""
    out = dict(rm)
    out.update(D=f * float(rm["D"]), D_model=f * float(rm["D_model"]), D_over_T=f * float(rm.get("D_over_T") or 0.0), scaled_from=float(rm["D"]),
               factor=f)
    return out


def rpm_note(d: Dict[str, Any]) -> str:
    """'No shaft speed given: the recommended is about 190 rpm for the ship (950 rpm for the model) at D 3.11 m.' or ''."""
    r = (d or {}).get("recommended") or {}
    s = (d or {}).get("settings") or {}
    if not r or s.get("shaft_rpm"):
        return ""
    lam = float(((d or {}).get("basis") or {}).get("scale") or 1.0)
    rpm = float(r["rpm"])
    if lam > 1.0 + 1e-12:
        return (f"No shaft speed given: the recommended is about {rpm:.0f} rpm for the ship ({rpm * math.sqrt(lam):.0f} rpm for the model) "
                f"at D {float(r['D']):.3g} m; give propeller_design.shaft_rpm for a chosen engine and gearbox.")
    return (f"No shaft speed given: the recommended is about {rpm:.0f} rpm at D {float(r['D']):.3g} m; give propeller_design.shaft_rpm for a "
            "chosen engine and gearbox.")


def choice(d: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The disk's propeller from a design: the B-series curve and the model-scale diameter (None without a recommendation)."""
    r = (d or {}).get("recommended")
    if not r:
        return None
    return {"Z": int(r["Z"]), "AE_A0": float(r["AE_A0"]), "P_D": float(r["P_D"]), "D_model": float(r["D_model"]), "D": float(r["D"]),
            "rpm": float(r["rpm"]), "eta_D": float(r["eta_D"]), "P_D_W": float(r["P_D_W"]),
            "basis": ((d.get("basis") or {}).get("R_T_source")), "factors": ((d.get("factors") or {}).get("source"))}


def design(results: Optional[dict], params: dict, cfg: dict, hull=None, _room: Optional[Dict[str, Any]] = None,
           _rule: bool = True) -> Dict[str, Any]:
    """The design data (see the module).  Without a shaft speed and with ``diameter_rule`` "efficiency", the design is made
    at diameters from the largest that fits down to ``diameter_floor`` of it, and the smallest whose best eta_D is within
    ``diameter_tolerance`` of the best is kept (``diameter_choice`` says how)."""
    from .arrangement import n_propellers as _n

    if _rule:
        N0 = _n(params) if params.get("arrangement") else _n(cfg)
        s0 = settings(cfg, N0)
        if not _f(s0.get("shaft_rpm")) and str(s0.get("diameter_rule") or "efficiency").lower().startswith("eff"):
            lam0 = basis(results, params, cfg)["scale"]
            rm0 = _room if _room is not None else room(params, cfg, hull, s0, lam0)
            step, floor = float(s0.get("diameter_step") or 0.02), float(s0.get("diameter_floor") or 0.5)
            fs, k = [], 0
            while True:
                f = round(1.0 - k * step, 6)
                if f < floor - 1e-9:
                    break
                fs.append(f)
                k += 1
            table = []
            designs = {}
            tol0 = float(s0.get("diameter_tolerance") or 0.01)
            top = None
            for f in fs:                                    # down from the largest; stop once clearly below the best so far
                dd = design(results, params, cfg, hull, _room=_scaled_room(rm0, f), _rule=False)
                r = dd.get("recommended")
                designs[f] = dd
                table.append({"factor": f, "D": f * float(rm0["D"]), "Z": int(r["Z"]) if r else None, "eta_D": float(r["eta_D"]) if r else None,
                              "rpm": float(r["rpm"]) if r else None, "P_D_W": float(r["P_D_W"]) if r else None})
                if r:
                    top = max(top or 0.0, float(r["eta_D"]))
                    if float(r["eta_D"]) < top * (1.0 - 3.0 * tol0):
                        break
            ok = [t for t in table if t["eta_D"] is not None]
            if ok:
                best = max(t["eta_D"] for t in ok)
                tol = float(s0.get("diameter_tolerance") or 0.01)
                keep = min((t for t in ok if t["eta_D"] >= best * (1.0 - tol)), key=lambda t: t["factor"])
                out = designs[keep["factor"]]
                out["room"] = dict(rm0) | {"chosen_factor": keep["factor"]}
                out["diameter_choice"] = {
                    "rule": "efficiency", "tolerance": tol, "D_largest": float(rm0["D"]), "D_chosen": keep["D"], "factor": keep["factor"],
                    "eta_D_best": best, "eta_D_chosen": keep["eta_D"], "table": table,
                    "why": (f"the smallest diameter whose best eta_D ({keep['eta_D']:.3f}) is within {100 * tol:.1f} % of the best over the "
                            f"diameters that fit ({best:.3f}): {keep['D']:.3g} m, {keep['factor']:.2f} of the largest that fits "
                            f"({float(rm0['D']):.3g} m)")}
                out["rpm_note"] = rpm_note(out)
                return out
        d_full = design(results, params, cfg, hull, _room=_room, _rule=False)
        rm_used = d_full.get("room") or {}
        d_full["diameter_choice"] = {"rule": "shaft speed" if _f(s0.get("shaft_rpm")) else "largest",
                                     "D_largest": rm_used.get("D"),
                                     "D_chosen": ((d_full.get("recommended") or {}).get("D")),
                                     "why": ("the best diameter at the shaft speed given, at most the largest that fits"
                                             if _f(s0.get("shaft_rpm")) else "the largest diameter that fits the stern")}
        if d_full.get("recommended") and rm_used.get("D"):
            d_full["diameter_choice"]["factor"] = float(d_full["recommended"]["D"]) / float(rm_used["D"])
        d_full["rpm_note"] = rpm_note(d_full)
        return d_full

    N = _n(params) if params.get("arrangement") else _n(cfg)
    s = settings(cfg, N)
    b = basis(results, params, cfg)
    lam = b["scale"]
    rm = _room if _room is not None else room(params, cfg, hull, s, lam)
    D = rm["D"]
    explicit_pd_cfg = (cfg or {}).get("propeller_design") or {}
    use_p1_in_design = bool(
        explicit_pd_cfg.get("ingest_pass1_nominal")
        or str(explicit_pd_cfg.get("wake_source") or "").lower() in ("cfd_nominal", "auto_pass1", "pass1_nominal")
    )
    fac = factors(results, b, D, s, prefer_pass1_nominal=use_p1_in_design)
    w, t = float(fac["w"]), float(fac["t"])
    T_total = b["R_T"] / (1.0 - t)
    T_req = T_total / N                                         # each propeller's share
    V_A = b["V"] * (1.0 - w)
    h = rm["h_shaft"]
    cands = [_evaluate(int(Z), D, T_req, V_A, b, fac, s, h) for Z in s["blades"]]
    rpm_cands: List[Dict[str, Any]] = []
    rpm = _f(s.get("shaft_rpm"))
    if rpm:
        n = rpm / 60.0
        nu_b = float(b["mu"]) / float(b["rho"]) if b.get("mu") and b.get("rho") else None
        re_corr_b = bool(s.get("reynolds_correction", True))
        for Z in s["blades"]:
            Z = int(Z)
            AE0 = min(max(AE_RANGE.get(Z, (0.3, 1.05))[0], _round_up(na.keller_area_ratio(T_req, D, h, Z, b["rho"], K=s.get("keller_K"),
                                                                                           screws=N))),
                      AE_RANGE.get(Z, (0.3, 1.05))[1])
            o = po.optimum_for_rpm(T_req, V_A, n, b["rho"], Z, AE0, D_max=None, nu=nu_b, reynolds_correction=re_corr_b)
            if o is None:
                rpm_cands.append({"Z": Z, "mode": "the shaft speed given", "passes": False, "reasons": ["no B-series optimum at this speed"]})
                continue
            D_b = min(float(s["behind_diameter_factor"]) * o["D"], D)
            c = _evaluate(Z, D_b, T_req, V_A, b, fac, s, h, n_given=n)
            c["D_open_water_optimum"] = o["D"]
            if D_b < float(s["behind_diameter_factor"]) * o["D"] - 1e-9:
                c.setdefault("reasons", []).append("the diameter is limited by the room at the stern")
            rpm_cands.append(c)
    pool = rpm_cands if rpm else cands
    ok = [c for c in pool if c.get("passes")]
    inside = [c for c in ok if not c.get("at_series_edge")]   # an optimum at the series' edge lies outside it: last resort
    if inside:
        ok = inside
    best = max(ok, key=lambda c: c["eta_D"]) if ok else None
    tie_note = ""
    pref = s.get("prefer_blades")
    near: List[Dict[str, Any]] = []
    if best is not None:
        near = [c for c in ok if c["eta_D"] >= best["eta_D"] * (1.0 - float(s.get("tie_tolerance") or 0.0))]
    decision = {"feasible": [int(c["Z"]) for c in pool if c.get("passes")], "inside_series": [int(c["Z"]) for c in ok],
                "edge_only": bool(ok) and not inside, "best_eta_D": int(best["Z"]) if best else None,
                "within_tolerance": [int(c["Z"]) for c in near], "prefer_blades": pref, "decided_by": "eta_D" if best else None}
    if best is not None and pref is not None:
        pc = next((c for c in near if int(c["Z"]) == int(pref)), None)
        if pc is not None and pc is not best:
            decision["decided_by"] = "blade number (within the tolerance)"
            tie_note = (f"; {len(near)} candidates are within {100 * float(s['tie_tolerance']):.1f} % of the best eta_D, and {int(pref)} blades are "
                        + ("favoured for a conventional single-screw stern (ABS)" if N == 1 else "the blade number asked (propeller_design.prefer_blades)"))
            best = pc
    for c in pool:
        if best is not None and c is not best and c.get("passes"):
            dd = 100 * (best["eta_D"] - c["eta_D"]) / best["eta_D"]
            c.setdefault("reasons", []).append(f"eta_D {c['eta_D']:.3f}, {abs(dd):.1f} % " + ("below" if dd >= 0 else "above")
                                               + " the recommended" + (" (within the tolerance: the blade number decided)" if dd < 0 else ""))
    rec = None
    if best is not None:
        rec = {k: best[k] for k in ("Z", "D", "AE_A0", "P_D", "rpm", "eta_0", "eta_D", "P_D_W", "P_B_W", "P_MCR_W", "mode",
                                     "P_D_shaft_W", "P_B_shaft_W", "P_MCR_shaft_W")}
        rec["n_propellers"] = N
        if N >= 2 and rm.get("y_model") is not None and (params.get("hydrostatics") or {}).get("BWL"):
            rec["y_over_B"] = abs(float(rm["y_model"])) / float(params["hydrostatics"]["BWL"])
        rec["why"] = (f"the best quasi-propulsive efficiency eta_D {best['eta_D']:.3f} among the B-series candidates that stay "
                      f"below Burrill's {s['cavitation_line']} % line within the series, at {best['mode']}" + tie_note)
        rec["D_model"] = best["D"] / lam
        ft = params.get("features") or {}                       # over the draught the automatic placement uses
        T_place = float(ft.get("T_mid") or ft.get("T_max") or (params.get("hydrostatics") or {}).get("T") or b["T"] / lam)
        rec["diameter_over_T"] = rec["D_model"] / T_place
    # Attach universal 7-archetype realistic propulsion system envelope diagnostic
    realistic_env: Dict[str, Any] = {}
    try:
        from .blade.realistic_systems import build_realistic_propulsion_envelope
        from .blade.spec import BladeDesignSpec

        spec_pd = BladeDesignSpec.from_dict({
            "D_m": rec["D"] if rec else rm["D"],
            "Z": rec["Z"] if rec else None,
            "n_propellers": N,
            "hull_LWL_m": b.get("L"),
            "hull_BWL_m": b.get("B"),
            "hull_T_m": b.get("T"),
            "conditions": [{
                "ship_speed_ms": b["V"],
                "thrust_req_N": T_req,
                "shaft_rpm": rec["rpm"] if rec else s.get("shaft_rpm"),
                "wake_fraction_eff": w,
                "thrust_deduction": t,
                "shaft_immersion_m": h,
                "rho": b["rho"],
                "mu": b["mu"],
            }],
        })
        realistic_env = build_realistic_propulsion_envelope(
            spec_pd, hull_params={"hydrostatics": (results or {}).get("hydrostatics") or params.get("hydrostatics") or {}, "features": (results or {}).get("features") or params.get("features") or {}},
        )
    except Exception:
        realistic_env = {}

    out = {
        "basis": {k: v for k, v in b.items() if not k.startswith("_")},
        "factors": {k: v for k, v in fac.items() if k != "eta_R"} | {"w": w, "t": t, "eta_H": (1.0 - t) / (1.0 - w)},
        "room": rm, "required": {"T": T_req, "T_total": T_total, "n_propellers": N, "V_A": V_A, "h_shaft": h},
        "n_propellers": N,
        "settings": {k: v for k, v in s.items()},
        "candidates": cands, "candidates_at_shaft_speed": rpm_cands, "recommended": rec, "decision": decision,
        "realistic_envelope": realistic_env,
        "blade_number_note": Z_NOTE if N == 1 else Z_NOTE_TWIN, "out_of_scope": OUT_OF_SCOPE,
        "units": "SI (N, W, m, m/s) at " + b["at"] + (f" (lambda {lam:g})" if lam > 1 else ""),
    }
    if best is None:
        out["no_recommendation"] = "no candidate passes the cavitation check within the B-series: " + "; ".join(
            f"{c['Z']} blades: " + ", ".join(c.get("reasons") or []) for c in pool)
    return out


def alternative_summary(d: Dict[str, Any]) -> Dict[str, Any]:
    """The few numbers of a design made on another basis (Holtrop's factors): w, t, the recommendation and each candidate."""
    keep = ("Z", "AE_A0", "P_D", "rpm", "eta_0", "eta_H", "eta_D", "P_D_W", "P_MCR_shaft_W", "passes", "at_series_edge")
    return {"w": d["factors"]["w"], "t": d["factors"]["t"], "source": d["factors"]["source"], "recommended": d.get("recommended"),
            "decision": d.get("decision"), "no_recommendation": d.get("no_recommendation"),
            "candidates": [{k: c.get(k) for k in keep} | {"margin": (c.get("burrill") or {}).get("margin")} for c in d.get("candidates") or []],
            "required": d.get("required")}


def check_propeller(results: Optional[dict], params: dict, cfg: dict, Z: int, AE: float, PD: float, D_model: float,
                    z_model: float) -> Dict[str, Any]:
    """A given B-series propeller at the thrust the resistance asks for: Keller's minimum blade area, and Burrill's check
    at its operating point (the curve's advance ratio for the loading).  At the design scale."""
    from .arrangement import n_propellers as _n

    N = _n(params) if params.get("arrangement") else _n(cfg)
    s = settings(cfg, N)
    b = basis(results, params, cfg)
    lam = b["scale"]
    D, h = lam * D_model, lam * (0.0 - z_model)
    explicit_pd_cfg = (cfg or {}).get("propeller_design") or {}
    use_p1_in_design = bool(
        explicit_pd_cfg.get("ingest_pass1_nominal")
        or str(explicit_pd_cfg.get("wake_source") or "").lower() in ("cfd_nominal", "auto_pass1", "pass1_nominal")
    )
    fac = factors(results, b, D, s, prefer_pass1_nominal=use_p1_in_design)
    T_req = b["R_T"] / (1.0 - float(fac["t"])) / N            # each propeller's thrust
    V_A = b["V"] * (1.0 - float(fac["w"]))
    out: Dict[str, Any] = {"T": T_req, "V_A": V_A, "D": D, "h_shaft": h, "basis": b["R_T_source"],
                           "n_propellers": N,
                           "keller": na.keller_area_ratio(T_req, D, h, Z, b["rho"], K=s.get("keller_K"), screws=N, p_atm=float(s["atmospheric_pressure_Pa"]),
                                                          p_v=float(s["vapour_pressure_Pa"]))}
    nu_chk = float(b["mu"]) / float(b["rho"]) if b.get("mu") and b.get("rho") else None
    J = po.j_for_load(Z, AE, PD, T_req / (b["rho"] * V_A * V_A * D * D), V_A=V_A, D=D, nu=nu_chk,
                      reynolds_correction=bool(s.get("reynolds_correction", True)))
    if J is not None:
        n = V_A / (J * D)
        out.update(J=J, n=n, burrill=na.burrill(T_req, D, n, V_A, PD, AE, h, b["rho"], str(s["cavitation_line"]),
                                                p_atm=float(s["atmospheric_pressure_Pa"]), p_v=float(s["vapour_pressure_Pa"])))
    return out


# ------------------------------------------------------------------------------------------------------- the outputs
def summary(d: Dict[str, Any]) -> Dict[str, Any]:
    """The few numbers the results and the reports show."""
    r = d.get("recommended") or {}
    return {"recommended": r, "w": d["factors"]["w"], "t": d["factors"]["t"], "factors_source": d["factors"]["source"],
            "R_T": d["basis"]["R_T"], "R_T_source": d["basis"]["R_T_source"], "V": d["basis"]["V"], "scale": d["basis"]["scale"],
            "D_room": d["room"]["D"], "room_rule": d["room"].get("rule"), "no_recommendation": d.get("no_recommendation"),
            "self_propelled": bool(d["factors"].get("self_propelled")),
            "nominal": d["factors"].get("nominal"), "holtrop_w": d["factors"]["holtrop"]["w"], "holtrop_t": d["factors"]["holtrop"]["t"],
            "n_propellers": int(d.get("n_propellers") or 1)}


def write_csv(d: Dict[str, Any], path: Path) -> Path:
    cols = ["mode", "n_propellers", "Z", "D", "AE_keller", "AE_A0", "P_D", "rpm", "J", "KT", "KQ", "eta_0", "eta_H", "eta_R", "eta_D", "P_D_W",
            "P_D_shaft_W", "P_B_W", "P_MCR_W", "P_MCR_shaft_W", "tip_speed", "blade_rate_Hz", "cavitation_ok", "passes", "reasons"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(cols)
        for c in d["candidates"] + d["candidates_at_shaft_speed"]:
            wr.writerow([("; ".join(c.get(k) or []) if k == "reasons" else c.get(k, "")) for k in cols])
    return path


def figure(d: Dict[str, Any], path: Path) -> Optional[Path]:
    """The recommended propeller's open-water curves with its operating point, and eta_D and P_D per candidate."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return None
    pool = d["candidates_at_shaft_speed"] or d["candidates"]
    r = d.get("recommended")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    if r:
        J = np.linspace(0.05, 1.5, 200)
        kk = [pr.bseries_kt_kq(int(r["Z"]), float(r["AE_A0"]), float(r["P_D"]), j) for j in J]
        kt = np.array([k[0] for k in kk])
        kq = np.array([k[1] for k in kk])
        m = kt > 0
        ax[0].plot(J[m], kt[m], label="K_T")
        ax[0].plot(J[m], 10 * kq[m], label="10 K_Q")
        ax[0].plot(J[m], J[m] * kt[m] / (2 * math.pi * kq[m]), label="eta_0")
        best = next(c for c in pool if c.get("Z") == r["Z"] and c.get("passes") and abs(c.get("eta_D", 0) - r["eta_D"]) < 1e-12)
        ax[0].axvline(best["J"], color="0.4", lw=0.8, ls="--")
        ax[0].plot([best["J"]], [best["KT"]], "o", color="0.2")
        ax[0].set_title(f"B{r['Z']}-{100 * r['AE_A0']:.0f}, P/D {r['P_D']:.3f}: the operating point J {best['J']:.3f}")
        ax[0].set_xlabel("J")
        ax[0].legend(loc="upper right", fontsize=8)
        ax[0].set_ylim(bottom=0)
        ax[0].grid(alpha=0.3)
    zs = [c["Z"] for c in pool if c.get("eta_D")]
    eds = [c["eta_D"] for c in pool if c.get("eta_D")]
    cols = ["#2a7" if c.get("passes") else "#c55" for c in pool if c.get("eta_D")]
    ax[1].bar([str(z) for z in zs], eds, color=cols)
    for i, c in enumerate([c for c in pool if c.get("eta_D")]):
        ax[1].text(i, c["eta_D"], f"{c['P_D_W'] / (1e3 if c['P_D_W'] > 1e4 else 1):.4g} {'kW' if c['P_D_W'] > 1e4 else 'W'}\nA_E/A_0 {c['AE_A0']:.2f}",
                   ha="center", va="bottom", fontsize=8)
    ax[1].set_xlabel("blades Z")
    ax[1].set_ylabel("eta_D")
    ax[1].set_title("eta_D and P_D per candidate (green: passes Burrill)")
    if eds:
        ax[1].set_ylim(0, max(eds) * 1.25)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not callable(v)}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o


def run(work, cfg: Optional[dict] = None, log=print) -> Optional[Dict[str, Any]]:
    """The propeller design data of a run folder, written to post/; the summary added to the results."""
    work = Path(work)
    if cfg is None:
        import yaml

        cfgp = work / "config_run.yaml"
        cfg = yaml.safe_load(cfgp.read_text(encoding="utf-8")) if cfgp.is_file() else {}
    if not settings(cfg).get("enabled", True):
        return None
    params = json.loads((work / "hydro" / "hull_params.json").read_text(encoding="utf-8"))
    rp = work / "post" / "resistance_results.json"
    results = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else None
    hull = None
    stl = work / "hydro" / "hull_cfd_frame_full.stl"
    if stl.is_file():
        try:
            import trimesh

            hull = trimesh.load(str(stl), force="mesh")
        except Exception:
            hull = None
    d = design(results, params, cfg, hull)
    if not str(d["factors"].get("source") or "").startswith("Holtrop"):
        try:
            alt_cfg = json.loads(json.dumps(cfg, default=str))
            alt_cfg.setdefault("propeller_design", {})["wake_source"] = "holtrop"
            d["alternatives"] = {"holtrop": alternative_summary(design(results, params, alt_cfg, hull, _room=d["room"]))}
        except Exception as exc:
            d["alternatives"] = {"holtrop": {"error": f"{type(exc).__name__}: {exc}"}}
    d = _clean(d)
    post = work / "post"
    post.mkdir(parents=True, exist_ok=True)
    d["csv"] = str(write_csv(d, post / "propeller_design.csv"))
    fig = figure(d, post / "propeller_design.png")
    d["figure"] = str(fig) if fig else None
    (post / "propeller_design.json").write_text(json.dumps(d, indent=1, default=float), encoding="utf-8")
    if results is not None:
        results["propeller_design"] = _clean(summary(d)) | {"file": str(post / "propeller_design.json"), "figure": d["figure"]}
        rp.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    r = d.get("recommended")
    log("[propeller design] " + (f"recommended B{r['Z']}-{100 * r['AE_A0']:.0f}, D {r['D']:.4g} m, P/D {r['P_D']:.3f}, "
                                 f"{r['rpm']:.4g} rpm, eta_D {r['eta_D']:.3f}, P_D {r['P_D_W'] / 1e3:.4g} kW" if r else
                                 (d.get("no_recommendation") or "no recommendation")))
    return d


def use_recommended(cfg: dict, d: Dict[str, Any]) -> dict:
    """The configuration with the recommended propeller for the next self-propelled run: the B-series curve and the
    diameter (as a ratio of the draught, placed automatically), at model scale."""
    r = (d or {}).get("recommended")
    if not r:
        raise ValueError("there is no recommended propeller")
    p = cfg.setdefault("propeller", {})
    for k in ("diameter", "x", "z", "y"):
        p.pop(k, None)
    p["placement"] = "auto"
    p["diameter_over_T"] = round(float(r["diameter_over_T"]), 4)
    if int(r.get("n_propellers") or 1) >= 2:
        p["arrangement"] = "twin"
        if r.get("y_over_B"):
            p["y_over_B"] = round(float(r["y_over_B"]), 4)
    ow = p.setdefault("open_water", {})
    ow.update({"source": "bseries", "Z": int(r["Z"]), "AE_A0": round(float(r["AE_A0"]), 3), "P_D": round(float(r["P_D"]), 4)})
    return cfg


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: python -m hullres.propdesign <run folder>")
        return 2
    d = run(argv[0])
    return 0 if d is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
