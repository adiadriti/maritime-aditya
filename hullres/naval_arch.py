"""
naval_arch.py — classical resistance & powering relations used alongside the CFD.

Everything here is pure Python/NumPy (no Ansys dependency) so it can run in the
hydrostatics stage, in post-processing, or inside a WDB front-end.

Contents
--------
* Fluid property presets (ITTC fresh water 15 °C / 25 °C, sea water 15 °C, air).
* Non-dimensional numbers: Froude, Reynolds, Kelvin half-angle, fundamental
  transverse wavelength.
* ITTC-1957 model-ship correlation line  Cf = 0.075 / (log10 Re - 2)^2
* Holtrop & Mennen (1982) with the Holtrop (1984) wave-resistance update —
  the classical statistical empirical prediction for ship hydrodynamics and
  powering.  Used here as the "empirical baseline"
  column next to the CFD values.
* ITTC-1978 performance prediction (model -> full-scale extrapolation).
* Helpers for the free-surface prism-layer band and the wave-field length scales
  that size the mesh.

Sign/axis convention used throughout the suite
----------------------------------------------
x : along the ship, flow in +x (inflow boundary at -x, bow faces -x, i.e. the
    hull "moves" toward -x).  Midship at x = 0.
y : transverse, midplane (symmetry) at y = 0, computational half-domain y >= 0.
z : vertical, upward.  Undisturbed free surface at z = 0, gravity -z.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

G = 9.80665  # m/s^2 (Fluent workshop uses 9.81; set in config)

# ITTC 7.5-02-01-03 rev. 02 (2011) standard water properties at 15 °C (matches hullres.tank)
RHO_FRESH_15C = 999.1026
NU_FRESH_15C = 1.1386e-6
MU_FRESH_15C = RHO_FRESH_15C * NU_FRESH_15C  # 1.13757822036e-3 Pa·s

RHO_SEA_15C = 1026.021
NU_SEA_15C = 1.1892e-6
MU_SEA_15C = RHO_SEA_15C * NU_SEA_15C        # 1.2201441732e-3 Pa·s

# --------------------------------------------------------------------------------------
# Fluid property presets
# --------------------------------------------------------------------------------------
FLUID_PRESETS: Dict[str, Dict[str, float]] = {
    # Values used in the Ansys Wigley workshop (fresh water ~25 °C, air ideal gas)
    "workshop_fresh_water": {"rho": 998.2, "mu": 8.889e-4},
    # ITTC recommended procedure 7.5-02-01-03 rev. 02 (2011), fresh water 15 °C
    "ittc_fresh_water_15C": {"rho": RHO_FRESH_15C, "mu": MU_FRESH_15C},
    # ITTC recommended procedure 7.5-02-01-03 rev. 02 (2011), sea water 15 °C
    "ittc_sea_water_15C": {"rho": RHO_SEA_15C, "mu": MU_SEA_15C},
    # Air at 15 °C (reference only; the solver uses ideal gas for air)
    "air_15C": {"rho": 1.225, "mu": 1.7894e-5},
}


# --------------------------------------------------------------------------------------
# Non-dimensional numbers
# --------------------------------------------------------------------------------------
def froude_number(speed: float, length: float, g: float = G) -> float:
    """Length Froude number Fn = V / sqrt(g L)."""
    return speed / math.sqrt(g * length)


def reynolds_number(speed: float, length: float, rho: float, mu: float) -> float:
    """Reynolds number Re = rho V L / mu."""
    return rho * speed * length / mu


def speed_from_froude(fn: float, length: float, g: float = G) -> float:
    return fn * math.sqrt(g * length)


def knots_to_ms(v_kn: float) -> float:
    return v_kn * 1852.0 / 3600.0


def ms_to_knots(v_ms: float) -> float:
    return v_ms * 3600.0 / 1852.0


KELVIN_HALF_ANGLE_DEG = math.degrees(math.asin(1.0 / 3.0))  # 19.47 deg


def transverse_wavelength(speed: float, g: float = G) -> float:
    """Fundamental transverse Kelvin wavelength  lambda = 2 pi V^2 / g."""
    return 2.0 * math.pi * speed**2 / g


def dynamic_head_height(speed: float, g: float = G) -> float:
    """V^2 / (2 g): the stagnation rise of the bow wave — a good scale for the
    free-surface prism band thickness."""
    return speed**2 / (2.0 * g)


# --------------------------------------------------------------------------------------
# ITTC-57 friction line
# --------------------------------------------------------------------------------------
def ittc57_cf(re: float) -> float:
    """ITTC-1957 model-ship correlation line."""
    r = float(re)
    if r <= 0.0:
        return 0.0
    r_eff = max(r, 1000.0)
    return 0.075 / (math.log10(r_eff) - 2.0) ** 2


def schoenherr_cf(re: float, tol: float = 1e-12) -> float:
    """Schoenherr (ATTC-1947) friction line  0.242/sqrt(Cf) = log10(Re Cf)."""
    r = float(re)
    if r <= 0.0:
        return 0.0
    r_eff = max(r, 1000.0)
    cf = ittc57_cf(r_eff)
    for _ in range(100):
        cf_new = (0.242 / math.log10(r_eff * cf)) ** 2
        if abs(cf_new - cf) < tol:
            break
        cf = cf_new
    return cf


# --------------------------------------------------------------------------------------
# Holtrop & Mennen 1982 / Holtrop 1984
# --------------------------------------------------------------------------------------
@dataclass
class HoltropInput:
    """Inputs for the Holtrop-Mennen method (SI units, full-scale or model-scale).

    Parameters follow the paper's nomenclature:
    L  : waterline length  [m]
    B  : moulded beam at waterline [m]
    T  : draft (mean) [m];  T_fwd / T_aft optional for trim
    vol: displacement volume [m^3]
    cb, cp, cm, cwp : block, prismatic, midship, waterplane coefficients
    lcb: longitudinal centre of buoyancy as a percentage of L forward (+) of midship
    S  : wetted surface [m^2] (if None, Holtrop's regression is used)
    c_stern : afterbody form factor  (-25 pram with gondola, -10 V-sections,
              0 normal, +10 U-sections with Hogner stern)
    a_bt : transverse bulb area [m^2], h_b : bulb centre height above keel [m]
    a_t  : immersed transom area [m^2]
    s_app, k2_app : appendage wetted surface & (1+k2) equivalent
    """

    L: float
    B: float
    T: float
    vol: float
    cb: float
    cp: float
    cm: float
    cwp: float
    lcb: float = 0.0
    S: Optional[float] = None
    T_fwd: Optional[float] = None
    T_aft: Optional[float] = None
    c_stern: float = 0.0
    a_bt: float = 0.0
    h_b: float = 0.0
    a_t: float = 0.0
    s_app: float = 0.0
    k2_app: float = 1.5
    rho: float = RHO_SEA_15C
    mu: float = MU_SEA_15C
    g: float = G
    form_factor_year: int = 1982


@dataclass
class AppendageSpec:
    """ITTC 7.5-02-03-01.4 & Holtrop (1982) naval/merchant hull appendage specification."""

    enabled: Optional[bool] = None
    twin_v_struts: bool = False
    s_v_struts_m2: float = 0.0
    k2_v_struts: float = 2.90
    shafts: bool = False
    s_shafts_m2: float = 0.0
    shaft_length_m: float = 0.0
    shaft_diameter_m: float = 0.0
    k2_shafts: float = 2.00
    bossings: bool = False
    s_bossings_m2: float = 0.0
    k2_bossings: float = 2.00
    bilge_keels: bool = False
    s_bilge_keels_m2: float = 0.0
    k2_bilge_keels: float = 1.40
    bilge_keel_length_m: float = 0.0
    bilge_keel_length_over_L: float = 0.0
    bilge_keel_span_m: float = 0.0
    skeg: bool = False
    s_skeg_m2: float = 0.0
    k2_skeg: float = 1.75
    twin_rudders: bool = False
    single_rudder: bool = False
    s_rudders_m2: float = 0.0
    k2_rudders: float = 2.80
    beta: float = 0.25
    appended_in_cfd: bool = False
    active_fin_stabilizer: bool = False
    fin_damping_factor: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Any]) -> "AppendageSpec":
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            return cls()
        aliases = {
            "v_strut_area_m2": "s_v_struts_m2",
            "bossing_area_m2": "s_bossings_m2",
            "skeg_area_m2": "s_skeg_m2",
            "rudder_area_m2": "s_rudders_m2",
            "beta_scale_factor": "beta",
        }
        known = {f.name for f in cls.__dataclass_fields__.values()}
        kw: Dict[str, Any] = {}
        for raw_k, v in data.items():
            if v is None:
                continue
            k = aliases.get(raw_k, raw_k)
            if k not in known:
                continue
            if k == "enabled":
                kw[k] = bool(v)
                continue
            default_val = getattr(cls, k)
            if isinstance(default_val, bool):
                kw[k] = bool(v)
            else:
                kw[k] = float(v)
        return cls(**kw)

    def resolve_surfaces(
        self,
        *,
        L: float,
        B: float,
        T: float,
        D_prop: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Resolve individual appendage wetted areas [m^2] and area-weighted ``(1 + k2)_eq``."""
        Lm = max(float(L), 1e-6)
        Bm = max(float(B), 1e-6)
        Tm = max(float(T), 1e-6)
        Dp = float(D_prop) if (D_prop is not None and float(D_prop) > 0.0) else (0.75 * Tm)
        items = []

        if self.enabled is not False:
            if self.twin_v_struts or self.s_v_struts_m2 > 0.0:
                s_v = float(self.s_v_struts_m2) if self.s_v_struts_m2 > 0.0 else (2.0 * 4.0 * 0.85 * Dp * 0.16 * Dp)
                items.append({"name": "twin_v_struts", "S_m2": s_v, "one_plus_k2": float(self.k2_v_struts)})
            if self.shafts or self.s_shafts_m2 > 0.0 or (self.shaft_length_m > 0.0 and self.shaft_diameter_m > 0.0):
                n_sh = 2.0 if (self.twin_v_struts or self.twin_rudders) else 1.0
                if self.s_shafts_m2 > 0.0:
                    s_sh = float(self.s_shafts_m2)
                elif self.shaft_length_m > 0.0 and self.shaft_diameter_m > 0.0:
                    s_sh = n_sh * math.pi * float(self.shaft_diameter_m) * float(self.shaft_length_m)
                else:
                    s_sh = n_sh * math.pi * (0.075 * Dp) * (0.085 * Lm)
                items.append({"name": "shafts", "S_m2": s_sh, "one_plus_k2": float(self.k2_shafts)})
            if self.bossings or self.s_bossings_m2 > 0.0:
                n_bs = 2.0 if (self.twin_v_struts or self.twin_rudders) else 1.0
                s_bs = float(self.s_bossings_m2) if self.s_bossings_m2 > 0.0 else (n_bs * 0.45 * Dp * Dp)
                items.append({"name": "bossings", "S_m2": s_bs, "one_plus_k2": float(self.k2_bossings)})
            bk_len = float(self.bilge_keel_length_m) if self.bilge_keel_length_m > 0.0 else (
                float(self.bilge_keel_length_over_L) * Lm if self.bilge_keel_length_over_L > 0.0 else 0.0
            )
            if self.bilge_keels or self.s_bilge_keels_m2 > 0.0 or (bk_len > 0.0 and self.bilge_keel_span_m > 0.0):
                if self.s_bilge_keels_m2 > 0.0:
                    s_bk = float(self.s_bilge_keels_m2)
                elif bk_len > 0.0 and self.bilge_keel_span_m > 0.0:
                    s_bk = 4.0 * bk_len * float(self.bilge_keel_span_m)
                else:
                    s_bk = 4.0 * (0.32 * Lm) * (0.020 * Bm)
                items.append({"name": "bilge_keels", "S_m2": s_bk, "one_plus_k2": float(self.k2_bilge_keels)})
            if self.skeg or self.s_skeg_m2 > 0.0:
                s_sk = float(self.s_skeg_m2) if self.s_skeg_m2 > 0.0 else (2.0 * 0.10 * Lm * 0.24 * Tm)
                items.append({"name": "skeg", "S_m2": s_sk, "one_plus_k2": float(self.k2_skeg)})
            if self.twin_rudders or self.single_rudder or self.s_rudders_m2 > 0.0:
                if self.s_rudders_m2 > 0.0:
                    s_rd = float(self.s_rudders_m2)
                elif self.twin_rudders:
                    s_rd = 4.0 * (0.017 * Lm * Tm)
                else:
                    s_rd = 2.0 * (0.018 * Lm * Tm)
                k2_r = float(self.k2_rudders) if self.twin_rudders or self.s_rudders_m2 > 0.0 else min(float(self.k2_rudders), 1.60)
                items.append({"name": "twin_rudders" if self.twin_rudders else "rudder", "S_m2": s_rd, "one_plus_k2": k2_r})

        s_tot = float(sum(it["S_m2"] for it in items))
        k2_eq = float(sum(it["S_m2"] * it["one_plus_k2"] for it in items) / s_tot) if s_tot > 0.0 else 1.50
        beta_clamped = float(min(max(self.beta, 0.0), 0.60))
        item_names = {it["name"] for it in items}
        wake_shadow_active = bool(item_names & {"twin_v_struts", "shafts", "bossings"})
        roll_gain_pct = 0.0
        if "bilge_keels" in item_names:
            roll_gain_pct += 35.0
        if self.active_fin_stabilizer and self.enabled is not False:
            roll_gain_pct += max(float(self.fin_damping_factor) * 100.0, 40.0)
        return {
            "enabled": s_tot > 0.0,
            "items": items,
            "S_app_m2": s_tot,
            "one_plus_k2_eq": k2_eq,
            "beta": beta_clamped,
            "one_minus_beta": 1.0 - beta_clamped,
            "appended_in_cfd": bool(self.appended_in_cfd),
            "wake_shadow_active": wake_shadow_active,
            "roll_damping_gain_pct": float(roll_gain_pct),
        }


def compute_appendage_resistance(
    spec: Any,
    *,
    speed: float,
    length: float,
    wetted_area_hull: float,
    rho: float = RHO_SEA_15C,
    mu: float = MU_SEA_15C,
    B: Optional[float] = None,
    T: Optional[float] = None,
    D_prop: Optional[float] = None,
    scale: float = 1.0,
    speed_ship: Optional[float] = None,
    rho_ship: float = RHO_SEA_15C,
    mu_ship: float = MU_SEA_15C,
) -> Dict[str, Any]:
    """Compute appendage wetted surface, ``(1+k2)_eq``, drag ``R_app``, and ITTC 7.5-02-03-01.4 ``(1 - beta) * C_AppM`` scaling."""
    app = AppendageSpec.from_dict(spec)
    Lm = max(float(length), 1e-6)
    Bm = float(B) if (B is not None and float(B) > 0.0) else (0.14 * Lm)
    Tm = float(T) if (T is not None and float(T) > 0.0) else (0.05 * Lm)
    surf = app.resolve_surfaces(L=Lm, B=Bm, T=Tm, D_prop=D_prop)
    s_hull = max(float(wetted_area_hull), 1e-9)
    v_m = max(float(speed), 0.0)
    re_m = reynolds_number(v_m, Lm, rho, mu) if v_m > 0.0 else 0.0
    cf_m = ittc57_cf(re_m)
    q_m = 0.5 * float(rho) * (v_m ** 2)
    r_app_m = q_m * surf["S_app_m2"] * surf["one_plus_k2_eq"] * cf_m if surf["enabled"] else 0.0
    c_app_m = (surf["S_app_m2"] / s_hull) * surf["one_plus_k2_eq"] * cf_m if surf["enabled"] else 0.0

    lam = max(float(scale or 1.0), 1.0)
    vs = float(speed_ship) if speed_ship is not None else (v_m * math.sqrt(lam))
    re_s = reynolds_number(vs, Lm * lam, rho_ship, mu_ship) if vs > 0.0 else 0.0
    cf_s = ittc57_cf(re_s)
    # ITTC 7.5-02-03-01.4 §2.2.3 fixed-fraction scaling: C_AppS = (1 - beta) * C_AppM (at lam == 1, viscous Re_S applies directly)
    c_app_s = ((1.0 - surf["beta"]) * c_app_m) if lam > 1.0 + 1e-9 else c_app_m
    c_app_s_viscous = (surf["S_app_m2"] / s_hull) * surf["one_plus_k2_eq"] * cf_s if surf["enabled"] else 0.0
    s_hull_ship = s_hull * (lam ** 2)
    r_app_s = 0.5 * float(rho_ship) * (vs ** 2) * s_hull_ship * c_app_s
    return {
        **surf,
        "S_app_ship_m2": float(surf["S_app_m2"] * (lam ** 2)),
        "Re_model": re_m,
        "C_FM": cf_m,
        "R_app_N": float(r_app_m),
        "R_app_kN": float(r_app_m) * 1e-3,
        "C_AppM": float(c_app_m),
        "scale": lam,
        "Re_ship": re_s,
        "C_FS": cf_s,
        "C_AppS": float(c_app_s),
        "C_AppS_viscous": float(c_app_s_viscous),
        "delta_C_App_ittc": float(c_app_m - c_app_s),
        "ittc_beta_scale_delta": float(c_app_m - c_app_s),
        "R_AppS_N": float(r_app_s),
        "R_AppS_kN": float(r_app_s) * 1e-3,
    }


def holtrop_input(hyd, features: Optional[dict] = None, holtrop_cfg: Optional[dict] = None, rho: float = RHO_SEA_15C,
                  mu: float = MU_SEA_15C, g: float = G, lam: float = 1.0,
                  appendages: Optional[Any] = None) -> "HoltropInput":
    """The Holtrop-Mennen input of a hull: its hydrostatics (a dict or an object with LWL, BWL, T, VOLM, CB, CP, CM, CWP,
    LCB_pct, WSA), the immersed transom and the bulb found on it (hullres.features: transom.area_immersed, bulb.area and
    bulb.h_B) and the configuration's holtrop block, scaled by lam (lengths x lam, areas x lam², the volume x lam³).
    Every Holtrop estimate of a run is made from it, so the set-up's, the sweep's, the reports' and the GUI's agree."""

    def v(k):
        return hyd.get(k) if isinstance(hyd, dict) else getattr(hyd, k, None)

    hc = holtrop_cfg or {}
    S = v("WSA")
    t_mid = v("T_mid") if v("T_mid") is not None else v("T")
    t_fwd = v("T_fwd")
    t_aft = v("T_aft")
    hin = HoltropInput(
        L=lam * float(v("LWL")),
        B=lam * float(v("BWL")),
        T=lam * float(t_mid),
        vol=lam ** 3 * float(v("VOLM")),
        cb=float(v("CB")),
        cp=float(v("CP")),
        cm=float(v("CM")),
        cwp=float(v("CWP")),
        lcb=float(v("LCB_pct") or 0.0),
        S=(lam ** 2 * float(S)) if S else None,
        T_fwd=(lam * float(t_fwd)) if t_fwd is not None else None,
        T_aft=(lam * float(t_aft)) if t_aft is not None else None,
        rho=rho,
        mu=mu,
        g=g,
        c_stern=float(hc.get("c_stern", 0.0) or 0.0),
        form_factor_year=int(hc.get("form_factor_year", 1982) or 1982),
    )
    f = features or {}
    tr, bulb = f.get("transom") or {}, f.get("bulb") or {}
    if tr.get("immersed") and tr.get("area_immersed"):
        hin.a_t = lam ** 2 * float(tr["area_immersed"])
    if bulb.get("present") and bulb.get("area") and bulb.get("h_B") is not None:
        hin.a_bt, hin.h_b = lam ** 2 * float(bulb["area"]), lam * float(bulb["h_B"])
    app_raw = appendages if appendages is not None else hc.get("appendages")
    if app_raw is not None:
        app_surf = AppendageSpec.from_dict(app_raw).resolve_surfaces(L=hin.L, B=hin.B, T=hin.T)
        if app_surf["enabled"]:
            hin.s_app = float(app_surf["S_app_m2"])
            hin.k2_app = float(app_surf["one_plus_k2_eq"])
    elif hc.get("s_app"):
        hin.s_app = (lam ** 2) * float(hc["s_app"])
        if hc.get("k2_app") is not None:
            hin.k2_app = float(hc["k2_app"])
    return hin


@dataclass
class HoltropResult:
    speed: float
    fn: float
    re: float
    cf: float
    one_plus_k1: float
    S: float
    R_F: float
    R_APP: float
    R_W: float
    R_B: float
    R_TR: float
    R_A: float
    R_T: float
    C_T: float
    P_E: float
    notes: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def holtrop_wetted_surface(inp: HoltropInput) -> float:
    """Holtrop & Mennen (1982) wetted-surface regression (bare hull + bulb term)."""
    L, B, T, cb, cm, cwp = inp.L, inp.B, inp.T, inp.cb, inp.cm, inp.cwp
    s = L * (2.0 * T + B) * math.sqrt(max(cm, 1e-6)) * (
        0.453 + 0.4425 * cb - 0.2862 * cm - 0.003467 * B / max(T, 1e-6) + 0.3696 * cwp
    )
    if inp.a_bt > 0.0:
        s += 2.38 * inp.a_bt / max(cb, 1e-6)
    return max(s, 1e-9)


def _holtrop_run_length(L: float, cp: float, lcb: float) -> float:
    denom = 4.0 * cp - 1.0
    if abs(denom) < 1e-6:
        denom = 1e-6 if denom >= 0.0 else -1e-6
    return max(L * (1.0 - cp + 0.06 * cp * lcb / denom), 1e-6)


def holtrop_form_factor_1984(inp: HoltropInput) -> float:
    """(1 + k1) hull form factor from Holtrop (1984), ISP 31 (363)."""
    L, B, T, vol, cp, lcb = inp.L, inp.B, inp.T, inp.vol, inp.cp, inp.lcb
    l_r = max(_holtrop_run_length(L, cp, lcb), 0.05 * max(L, 1e-6))
    c14 = max(1.0 + 0.011 * inp.c_stern, 0.5)
    raw = 0.93 + (
        0.487118
        * c14
        * max(B / max(L, 1e-6), 1e-6) ** 1.06806
        * max(T / max(L, 1e-6), 1e-6) ** 0.46106
        * max(L / l_r, 1e-6) ** 0.121563
        * max(L**3 / max(vol, 1e-12), 1e-6) ** 0.36486
        * max(1.0 - cp, 0.08) ** (-0.604247)
    )
    return float(min(max(raw, 1.0), 1.85))


def holtrop_form_factor(inp: HoltropInput, form_factor_year: Optional[int] = None) -> float:
    """(1 + k1) hull form factor: Holtrop & Mennen (1982) by default, or Holtrop (1984) when ``form_factor_year=1984``."""
    yr = int(form_factor_year if form_factor_year is not None else getattr(inp, "form_factor_year", 1982))
    if yr == 1984:
        return holtrop_form_factor_1984(inp)
    if yr != 1982:
        raise ValueError(f"form_factor_year must be 1982 or 1984 (got {yr})")
    L, B, T, cp, lcb = inp.L, inp.B, inp.T, inp.cp, inp.lcb
    t_over_l = T / max(L, 1e-6)
    if t_over_l > 0.05:
        c12 = t_over_l**0.2228446
    elif t_over_l > 0.02:
        c12 = 48.20 * (t_over_l - 0.02) ** 2.078 + 0.479948
    else:
        c12 = 0.479948
    c13 = max(1.0 + 0.003 * inp.c_stern, 0.7)
    l_r = max(_holtrop_run_length(L, cp, lcb), 0.05 * max(L, 1e-6))
    one_plus_k1 = c13 * (
        0.93
        + c12
        * min(max(B / l_r, 1e-6), 8.0) ** 0.92497
        * max(0.95 - cp, 0.05) ** (-0.521448)
        * max(1.0 - cp + 0.0225 * lcb, 0.05) ** 0.6906
    )
    return float(min(max(one_plus_k1, 1.0), 1.85))


def prohaska_form_factor(
    froudes: Sequence[float],
    cts: Sequence[float],
    cfs: Sequence[float],
    fn_range: Tuple[float, float] = (0.10, 0.22),
) -> Dict[str, Any]:
    """Low-speed Prohaska (1966) linear regression: C_T / C_F = (1 + k) + a * Fn^4 / C_F."""
    fn = np.asarray(froudes, dtype=float).ravel()
    ct = np.asarray(cts, dtype=float).ravel()
    cf = np.asarray(cfs, dtype=float).ravel()
    if not (len(fn) == len(ct) == len(cf)):
        raise ValueError("froudes, cts and cfs must have the same length")
    lo, hi = float(fn_range[0]), float(fn_range[1])
    mask = np.isfinite(fn) & np.isfinite(ct) & np.isfinite(cf) & (cf > 0.0) & (fn >= lo - 1e-9) & (fn <= hi + 1e-9)
    if int(mask.sum()) < 2:
        raise ValueError(f"Prohaska regression requires at least 2 speeds inside Fn {lo:g}..{hi:g} (got {int(mask.sum())})")
    x = (fn[mask] ** 4) / cf[mask]
    y = ct[mask] / cf[mask]
    A = np.column_stack([np.ones_like(x), x])
    (one_plus_k, slope), *_ = np.linalg.lstsq(A, y, rcond=None)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_res = float(np.sum((y - (one_plus_k + slope * x)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 1.0
    return {
        "one_plus_k": float(one_plus_k),
        "k": float(one_plus_k - 1.0),
        "a": float(slope),
        "wave_slope_a": float(slope),
        "slope": float(slope),
        "r2": float(r2),
        "n_points": int(len(x)),
        "fn_range": (lo, hi),
        "x": x.tolist(),
        "y": y.tolist(),
    }


FORM_FACTOR_MODES = ("auto", "prohaska", "double_body_cfd", "naval_transom_k0", "holtrop", "given")


def fit_prohaska_form_factor(
    fn_arr: Sequence[float],
    ctm_arr: Sequence[float],
    cfm_arr: Sequence[float],
    *,
    fn_range: Tuple[float, float] = (0.10, 0.22),
    exponent: float = 4.0,
) -> Dict[str, Any]:
    """ITTC 7.5-02-03-01.4 §2.2.2 low-speed Prohaska form-factor fit ``C_TM / C_FM = (1 + k) + a * Fn^n / C_FM``."""
    fn = np.asarray(fn_arr, dtype=float).ravel()
    ct = np.asarray(ctm_arr, dtype=float).ravel()
    cf = np.asarray(cfm_arr, dtype=float).ravel()
    if not (len(fn) == len(ct) == len(cf)):
        raise ValueError("fn_arr, ctm_arr and cfm_arr must have the same length")
    lo, hi = float(fn_range[0]), float(fn_range[1])
    exp_n = max(float(exponent), 1.0)
    mask = np.isfinite(fn) & np.isfinite(ct) & np.isfinite(cf) & (cf > 0.0) & (fn >= lo - 1e-9) & (fn <= hi + 1e-9)
    if int(mask.sum()) < 2:
        raise ValueError(f"Prohaska regression requires at least 2 speeds inside Fn {lo:g}..{hi:g} (got {int(mask.sum())})")
    x = (fn[mask] ** exp_n) / cf[mask]
    y = ct[mask] / cf[mask]
    A = np.column_stack([np.ones_like(x), x])
    (raw_k1, slope), *_ = np.linalg.lstsq(A, y, rcond=None)
    clamped = bool(raw_k1 < 1.0 or raw_k1 > 1.85)
    one_plus_k = float(min(max(raw_k1, 1.0), 1.85))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_res = float(np.sum((y - (raw_k1 + slope * x)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 1.0
    return {
        "one_plus_k": one_plus_k,
        "one_plus_k_raw": float(raw_k1),
        "k": float(one_plus_k - 1.0),
        "a": float(slope),
        "wave_slope_a": float(slope),
        "slope": float(slope),
        "exponent": exp_n,
        "r2": float(r2),
        "n_points": int(len(x)),
        "fn_range": (lo, hi),
        "clamped": clamped,
        "valid": bool(r2 >= 0.50 and slope >= -1e-6 and not clamped),
        "x": x.tolist(),
        "y": y.tolist(),
    }


def resolve_form_factor(
    mode: str = "auto",
    *,
    holtrop_k1: float = 1.15,
    given_k: Optional[float] = None,
    prohaska_data: Optional[Dict[str, Sequence[float]]] = None,
    double_body_ct: Optional[float] = None,
    double_body_cf: Optional[float] = None,
    transom_immersed: bool = False,
) -> Tuple[float, str]:
    """Resolve ``(1 + k, source_label)`` across ``auto | prohaska | double_body_cfd | naval_transom_k0 | holtrop | given``."""
    m = str(mode or "auto").strip().lower().replace("-", "_")
    if m not in FORM_FACTOR_MODES:
        raise ValueError(f"form_factor_mode must be one of {FORM_FACTOR_MODES}, got {mode!r}")

    if given_k is not None and float(given_k) > 0.0 and m in ("auto", "given"):
        return float(given_k), "given"

    if m == "naval_transom_k0":
        return 1.0, "naval_transom_k0 (NSWCCD / ITTC k=0)"

    if m in ("double_body_cfd", "auto") and double_body_ct is not None and double_body_cf is not None and float(double_body_cf) > 0.0:
        k1_db = float(min(max(float(double_body_ct) / float(double_body_cf), 1.0), 1.85))
        return k1_db, "double_body_cfd (ITTC 7.5-03-02-04)"
    if m == "double_body_cfd":
        return float(holtrop_k1), "Holtrop (double_body_cfd fallback: no double-body CFD result available)"

    if m in ("prohaska", "auto") and isinstance(prohaska_data, dict):
        fns = prohaska_data.get("fn") if prohaska_data.get("fn") is not None else prohaska_data.get("froudes")
        cts = prohaska_data.get("ct") if prohaska_data.get("ct") is not None else (prohaska_data.get("ctm") if prohaska_data.get("ctm") is not None else prohaska_data.get("cts"))
        cfs = prohaska_data.get("cf") if prohaska_data.get("cf") is not None else (prohaska_data.get("cfm") if prohaska_data.get("cfm") is not None else prohaska_data.get("cfs"))
        if fns is not None and cts is not None and cfs is not None:
            try:
                fit = fit_prohaska_form_factor(fns, cts, cfs)
                if m == "prohaska" or (fit["valid"] and not transom_immersed):
                    return float(fit["one_plus_k"]), f"Prohaska (n={fit['n_points']}, R2={fit['r2']:.3f})"
            except ValueError:
                pass
    if m == "prohaska":
        if transom_immersed:
            return 1.0, "naval_transom_k0 (Prohaska invalid on immersed transom; ITTC k=0 fallback)"
        return float(holtrop_k1), "Holtrop (Prohaska fallback: insufficient low-Fn points)"

    return float(holtrop_k1), "Holtrop"


def holtrop_resistance(
    inp: HoltropInput,
    speed: float,
    include_correlation_allowance: bool = True,
    form_factor_year: Optional[int] = None,
) -> HoltropResult:
    """Total resistance by Holtrop & Mennen (1982) with Holtrop (1984) wave term.

    Returns forces in N, effective power in W.  The method is statistical and
    was derived for 0.55 < Cp < 0.85, 3.9 < L/B < 14.9, 2.1 < B/T < 4.0 and
    Fn < ~0.45; outside that range (e.g. the Wigley hull) treat the output as a
    rough indication only — a note is attached to the result.
    """
    L, B, T, vol = inp.L, inp.B, inp.T, inp.vol
    cb, cp, cm, cwp, lcb = inp.cb, inp.cp, inp.cm, inp.cwp, inp.lcb
    rho, mu, g = inp.rho, inp.mu, inp.g
    V = max(float(speed), 0.0)
    t_fwd = inp.T_fwd if inp.T_fwd is not None else T
    yr = int(form_factor_year if form_factor_year is not None else getattr(inp, "form_factor_year", 1982))

    S = inp.S if inp.S is not None else holtrop_wetted_surface(inp)
    one_plus_k1 = holtrop_form_factor(inp, form_factor_year=yr)
    if V <= 0.0:
        return HoltropResult(
            speed=0.0, fn=0.0, re=0.0, cf=0.0, one_plus_k1=one_plus_k1, S=S,
            R_F=0.0, R_APP=0.0, R_W=0.0, R_B=0.0, R_TR=0.0, R_A=0.0, R_T=0.0,
            C_T=0.0, P_E=0.0,
            notes={"form_factor_year": float(yr), "valid_fn_range": 1.0, "correlation_allowance_included": float(include_correlation_allowance)},
        )

    fn = froude_number(V, max(L, 1e-6), g)
    re = reynolds_number(V, max(L, 1e-6), rho, mu)
    cf = ittc57_cf(re)
    q = 0.5 * rho * V**2

    R_F = q * S * cf
    R_APP = q * inp.s_app * inp.k2_app * cf if inp.s_app > 0 else 0.0

    # ---- wave resistance -------------------------------------------------------------
    l_r = _holtrop_run_length(L, cp, lcb)
    b_over_l = B / L
    if b_over_l < 0.11:
        c7 = 0.229577 * max(b_over_l, 1e-6) ** (1.0 / 3.0)
    elif b_over_l < 0.25:
        c7 = b_over_l
    else:
        c7 = max(0.5 - 0.0625 * L / B, 1e-6)

    i_e_raw = 1.0 + 89.0 * math.exp(
        -max(L / B, 1e-6) ** 0.80856
        * max(1.0 - cwp, 1e-6) ** 0.30484
        * max(1.0 - cp - 0.0225 * lcb, 1e-6) ** 0.6367
        * max(l_r / B, 1e-6) ** 0.34574
        * max(100.0 * vol / L**3, 1e-12) ** 0.16302
    )
    i_e = min(max(i_e_raw, 1.0), 89.0)
    c1 = 2223105.0 * c7**3.78613 * max(T / B, 1e-6) ** 1.07961 * (90.0 - i_e) ** (-1.37565)

    # Local bulb centre height clamp (never mutates inp.h_b)
    h_b_eff = min(max(float(inp.h_b), 0.0), 0.6 * t_fwd)
    if inp.a_bt > 0.0:
        denom_c3 = max(B * T * max(0.31 * math.sqrt(inp.a_bt) + t_fwd - h_b_eff, 1e-6), 1e-12)
        c3 = 0.56 * inp.a_bt**1.5 / denom_c3
    else:
        c3 = 0.0
    c2 = math.exp(-1.89 * math.sqrt(max(c3, 0.0)))
    c5 = max(1.0 - 0.8 * inp.a_t / max(B * T * cm, 1e-9), 0.0)

    l_over_b = L / B
    lam = 1.446 * cp - 0.03 * l_over_b if l_over_b < 12.0 else 1.446 * cp - 0.36

    if cp < 0.80:
        c16 = 8.07981 * cp - 13.8673 * cp**2 + 6.984388 * cp**3
    else:
        c16 = 1.73014 - 0.7067 * cp
    # Enforce L/T <= 45 and m1 <= -0.80 in wave decay exponent (Holtrop dataset has L/T <= 60 where m1 ~ -1.5..-2.8;
    # without this guard, ultra-shallow hulls with L/T > 100 turn m1 > 0 or near 0 and overpredict/overflow R_W as Fn -> 0!)
    l_over_t_eff = min(L / max(T, 1e-6), 45.0)
    m1_raw = 0.0140407 * l_over_t_eff - 1.75254 * max(vol, 1e-12) ** (1.0 / 3.0) / max(L, 1e-6) - 4.79323 * B / max(L, 1e-6) - c16
    m1 = min(m1_raw, -0.80)

    l3_vol = L**3 / max(vol, 1e-12)
    if l3_vol < 512.0:
        c15 = -1.69385
    elif l3_vol > 1727.0:
        c15 = 0.0
    else:
        c15 = -1.69385 + (L / max(vol, 1e-12) ** (1.0 / 3.0) - 8.0) / 2.36

    d_exp = -0.9

    def m4(fn_):
        f_s = max(fn_, 1e-6)
        arg = -0.034 * (f_s ** (-3.29))
        return 0.0 if arg < -700.0 else c15 * 0.4 * math.exp(arg)

    def r_w_a(fn_):  # Holtrop 1984, Fn <= 0.4
        f_ = max(fn_, 1e-6)
        arg = m1 * (f_ ** d_exp) + m4(f_) * math.cos(lam * (f_ ** (-2)))
        if arg < -700.0:
            return 0.0
        return c1 * c2 * c5 * vol * rho * g * math.exp(min(arg, 12.0))

    if fn <= 0.4:
        R_W = r_w_a(fn) if fn > 1e-5 else 0.0
    else:
        c17 = 6919.3 * max(cm, 0.25) ** (-1.3346) * max(vol / max(L, 1e-6) ** 3, 1e-12) ** 2.00977 * max(L / max(B, 1e-6) - 2.0, 0.25) ** 1.40692
        m3 = -7.2035 * max(B / max(L, 1e-6), 1e-6) ** 0.326869 * max(T / max(B, 1e-6), 1e-6) ** 0.605375

        def r_w_b(fn_):  # Holtrop 1984, Fn >= 0.55
            f_ = max(fn_, 1e-6)
            arg = m3 * (f_ ** d_exp) + m4(f_) * math.cos(lam * (f_ ** (-2)))
            if arg < -700.0:
                return 0.0
            return c17 * c2 * c5 * vol * rho * g * math.exp(min(arg, 12.0))

        if fn >= 0.55:
            R_W = r_w_b(fn)
        else:
            R_W = r_w_a(0.4) + (10.0 * fn - 4.0) * (r_w_b(0.55) - r_w_a(0.4)) / 1.5

    # ---- bulbous bow -----------------------------------------------------------------
    if inp.a_bt > 0.0:
        p_b = max(0.56 * math.sqrt(inp.a_bt) / max(t_fwd - 1.5 * h_b_eff, 1e-6), 1e-6)
        fn_i = V / math.sqrt(max(g * (t_fwd - h_b_eff - 0.25 * math.sqrt(inp.a_bt)) + 0.15 * V**2, 1e-9))
        R_B = 0.11 * math.exp(-3.0 * p_b ** (-2)) * fn_i**3 * inp.a_bt**1.5 * rho * g / (1.0 + fn_i**2)
    else:
        R_B = 0.0

    # ---- transom ---------------------------------------------------------------------
    if inp.a_t > 0.0:
        fn_t = V / math.sqrt(max(2.0 * g * inp.a_t / max(B + B * cwp, 1e-6), 1e-12))
        c6 = 0.2 * (1.0 - 0.2 * fn_t) if fn_t < 5.0 else 0.0
        R_TR = q * inp.a_t * c6
    else:
        R_TR = 0.0

    # ---- model-ship correlation allowance -------------------------------------------
    c4 = t_fwd / L if t_fwd / L <= 0.04 else 0.04
    c_a = 0.006 * (L + 100.0) ** (-0.16) - 0.00205 + 0.003 * math.sqrt(L / 7.5) * cb**4 * c2 * (0.04 - c4)
    R_A = q * S * c_a if include_correlation_allowance else 0.0

    R_T = R_F * one_plus_k1 + R_APP + R_W + R_B + R_TR + R_A
    C_T = R_T / (q * S) if q * S > 0 else 0.0
    P_E = R_T * V

    valid_fn = float(fn <= 0.45)
    notes: Dict[str, Any] = {
        "c_a": c_a,
        "correlation_allowance_included": float(include_correlation_allowance),
        "form_factor_year": float(yr),
        "i_e_half_entrance_angle_deg": i_e,
        "lambda": lam,
        "L_R": l_r,
        "valid_cp_range": float(0.55 <= cp <= 0.85),
        "valid_L_over_B": float(3.9 <= l_over_b <= 14.9),
        "valid_B_over_T": float(2.1 <= B / T <= 4.0),
        "valid_fn_range": valid_fn,
    }
    if not valid_fn:
        notes["warning"] = f"Fn = {fn:.3f} exceeds the Holtrop regression range (Fn <= 0.45); treat the wave term as indicative only"
    return HoltropResult(
        speed=V, fn=fn, re=re, cf=cf, one_plus_k1=one_plus_k1, S=S,
        R_F=R_F, R_APP=R_APP, R_W=R_W, R_B=R_B, R_TR=R_TR, R_A=R_A, R_T=R_T,
        C_T=C_T, P_E=P_E, notes=notes,
    )


# --------------------------------------------------------------------------------------
# Multi-Regime Universal Empirical Resistance (Submerged, Multihull, Planing, Barge, Bollard)
# --------------------------------------------------------------------------------------
def hoerner_submerged_resistance(
    inp: HoltropInput,
    speed: float,
    *,
    submergence_depth_m: Optional[float] = None,
    include_correlation_allowance: bool = True,
) -> HoltropResult:
    """Hoerner (1965, Fluid-Dynamic Drag, Ch. 6) 3D body-of-revolution drag + Havelock near-surface wave decay."""
    L = max(float(inp.L), 1e-6)
    B = max(float(inp.B), 1e-6)
    H = max(float(inp.T), 1e-6)
    vol = max(float(inp.vol), 1e-12)
    rho, mu, g = float(inp.rho), float(inp.mu), float(inp.g)
    V = max(float(speed), 0.0)
    S = float(inp.S) if (inp.S is not None and float(inp.S) > 0.0) else (math.pi * L * 0.5 * (B + H) * 0.78)
    d_eq = math.sqrt(max(B * H, 4.0 * vol / (math.pi * L), 1e-12))
    dl = min(d_eq / L, 0.45)
    one_plus_k = float(min(max(1.0 + 1.5 * (dl ** 1.5) + 7.0 * (dl ** 3), 1.02), 1.85))
    if V <= 1e-9:
        return HoltropResult(
            speed=0.0, fn=0.0, re=0.0, cf=0.0, one_plus_k1=one_plus_k, S=S,
            R_F=0.0, R_APP=0.0, R_W=0.0, R_B=0.0, R_TR=0.0, R_A=0.0, R_T=0.0, C_T=0.0, P_E=0.0,
            notes={"regime": "submerged_hoerner", "bollard_mode": True, "D_eq_m": d_eq, "fineness_L_D": L / d_eq},
        )
    fn = froude_number(V, L, g)
    re = reynolds_number(V, L, rho, mu)
    cf = ittc57_cf(re)
    q = 0.5 * rho * V * V
    R_F = q * S * cf
    R_APP = q * float(inp.s_app) * float(inp.k2_app) * cf if inp.s_app > 0 else 0.0
    # Havelock near-surface wave-making decay exp(-2 * k_0 * h_center)
    h_c = float(submergence_depth_m) if (submergence_depth_m is not None and float(submergence_depth_m) > 0.0) else (3.5 * H)
    if h_c < 4.5 * d_eq and fn > 0.08:
        k0 = g / max(V * V, 1e-6)
        decay = math.exp(-min(2.0 * k0 * h_c, 60.0))
        R_W = 0.24 * rho * g * (vol ** (2.0 / 3.0)) * (fn ** 2) * decay
    else:
        R_W = 0.0
    c_a = max(0.00025, 0.0004 * (L / 100.0) ** (-0.12)) if include_correlation_allowance else 0.0
    R_A = q * S * c_a
    R_T = R_F * one_plus_k + R_APP + R_W + R_A
    return HoltropResult(
        speed=V, fn=fn, re=re, cf=cf, one_plus_k1=one_plus_k, S=S,
        R_F=R_F, R_APP=R_APP, R_W=R_W, R_B=0.0, R_TR=0.0, R_A=R_A, R_T=R_T,
        C_T=R_T / max(q * S, 1e-18), P_E=R_T * V,
        notes={
            "regime": "submerged_hoerner",
            "c_a": c_a,
            "D_eq_m": d_eq,
            "fineness_L_D": L / d_eq,
            "submergence_center_m": h_c,
            "valid_fn_range": 1.0,
        },
    )


def molland_multihull_resistance(
    inp: HoltropInput,
    speed: float,
    *,
    n_hulls: int = 2,
    b_wl_demi: Optional[float] = None,
    y_demi_offsets_m: Optional[Sequence[float]] = None,
    is_swath: bool = False,
    include_correlation_allowance: bool = True,
) -> HoltropResult:
    """Insel & Molland (1992) / Molland et al. (2011) multihull demihull + viscous/wave interference resistance."""
    nh = max(int(n_hulls), 2)
    L = max(float(inp.L), 1e-6)
    T = max(float(inp.T), 1e-6)
    b_demi = max(float(b_wl_demi) if (b_wl_demi and float(b_wl_demi) > 0.0) else (float(inp.B) / (2.4 * nh)), 1e-4)
    vol_tot = max(float(inp.vol), 1e-12)
    vol_demi = vol_tot / nh
    S_tot = float(inp.S) if (inp.S is not None and float(inp.S) > 0.0) else holtrop_wetted_surface(inp)
    S_demi = S_tot / nh
    cb_demi = float(np.clip(vol_demi / max(L * b_demi * T, 1e-12), 0.32, 0.85))
    cm_demi = float(np.clip(inp.cm if 0.45 <= inp.cm <= 0.98 else 0.78, 0.45, 0.98))
    cp_demi = float(np.clip(cb_demi / max(cm_demi, 0.35), 0.50, 0.85))

    # Demihull separation s (centreline-to-centreline)
    if y_demi_offsets_m and len(y_demi_offsets_m) >= 2:
        ys = sorted(float(v) for v in y_demi_offsets_m)
        sep_m = max((ys[-1] - ys[0]) / max(nh - 1, 1), 1.2 * b_demi)
    else:
        sep_m = max(float(inp.B) - b_demi, 1.5 * b_demi)
    s_over_L = sep_m / L

    demi_inp = HoltropInput(
        L=L, B=b_demi, T=T, vol=vol_demi,
        cb=cb_demi, cp=cp_demi, cm=cm_demi, cwp=float(np.clip(inp.cwp if inp.cwp > 0.4 else 0.76, 0.55, 0.90)),
        lcb=inp.lcb, S=S_demi, c_stern=inp.c_stern,
        a_bt=inp.a_bt / nh, h_b=inp.h_b, a_t=inp.a_t / nh,
        s_app=0.0, k2_app=inp.k2_app, rho=inp.rho, mu=inp.mu, g=inp.g,
    )
    hm_d = holtrop_resistance(demi_inp, speed, include_correlation_allowance=include_correlation_allowance)

    # Molland slender-demihull form factor & viscous interference (1 + beta * k)
    slender = L / max(vol_demi ** (1.0 / 3.0), 1e-6)
    k_molland = float(np.clip(2.76 * (max(slender, 4.0) ** (-2.0)), 0.04, 0.38))
    if is_swath:
        k_molland = float(np.clip(1.25 * k_molland, 0.08, 0.42))
    beta_visc = 1.0 + 0.42 * math.exp(-1.8 * s_over_L)
    one_plus_beta_k = 1.0 + beta_visc * k_molland

    V = max(float(speed), 0.0)
    if V <= 1e-9:
        return HoltropResult(
            speed=0.0, fn=0.0, re=0.0, cf=0.0, one_plus_k1=one_plus_beta_k, S=S_tot,
            R_F=0.0, R_APP=0.0, R_W=0.0, R_B=0.0, R_TR=0.0, R_A=0.0, R_T=0.0, C_T=0.0, P_E=0.0,
            notes={"regime": "multihull_molland_insel", "n_hulls": nh, "s_over_L": s_over_L, "bollard_mode": True},
        )

    fn = hm_d.fn
    # Insel-Molland wave interference factor tau_W(s/L, Fn)
    tau_w = (
        1.0
        + 0.45 * math.exp(-2.8 * s_over_L) * math.exp(-(((fn - 0.38) / 0.14) ** 2))
        - 0.12 * math.exp(-2.2 * s_over_L) * math.exp(-(((fn - 0.58) / 0.16) ** 2))
    )
    if is_swath:
        tau_w *= 0.72  # SWATH submerged lower hulls experience reduced surface Kelvin wave interference
    tau_w = float(np.clip(tau_w, 0.75, 1.65))

    q = 0.5 * inp.rho * V * V
    R_F = nh * hm_d.R_F
    R_W = nh * tau_w * hm_d.R_W
    R_B = nh * hm_d.R_B
    R_TR = nh * hm_d.R_TR
    R_A = nh * hm_d.R_A
    R_APP = q * float(inp.s_app) * float(inp.k2_app) * hm_d.cf if inp.s_app > 0 else 0.0
    R_T = R_F * one_plus_beta_k + R_APP + R_W + R_B + R_TR + R_A
    return HoltropResult(
        speed=V, fn=fn, re=hm_d.re, cf=hm_d.cf, one_plus_k1=one_plus_beta_k, S=S_tot,
        R_F=R_F, R_APP=R_APP, R_W=R_W, R_B=R_B, R_TR=R_TR, R_A=R_A, R_T=R_T,
        C_T=R_T / max(q * S_tot, 1e-18), P_E=R_T * V,
        notes={
            **hm_d.notes,
            "regime": "swath_molland" if is_swath else "multihull_molland_insel",
            "n_hulls": nh,
            "B_WL_demi_m": b_demi,
            "CB_demi": cb_demi,
            "s_over_L": s_over_L,
            "viscous_interference_beta": beta_visc,
            "wave_interference_tau": tau_w,
            "valid_fn_range": float(fn <= 0.95),
        },
    )


def savitsky_planing_resistance(
    inp: HoltropInput,
    speed: float,
    *,
    deadrise_deg: float = 16.0,
    lcg_from_transom_m: Optional[float] = None,
    include_correlation_allowance: bool = True,
) -> HoltropResult:
    """Savitsky (1964, SNAME Marine Technology) prismatic planing equilibrium (running trim, wetted length, lift & drag)
    with Savitsky et al. (2007) whisker-spray resistance."""
    L = max(float(inp.L), 1e-6)
    B = max(float(inp.B), 1e-6)
    vol = max(float(inp.vol), 1e-12)
    rho, mu, g = float(inp.rho), float(inp.mu), float(inp.g)
    V = max(float(speed), 0.0)
    S_stat = float(inp.S) if (inp.S is not None and float(inp.S) > 0.0) else holtrop_wetted_surface(inp)
    beta = float(np.clip(deadrise_deg if deadrise_deg and float(deadrise_deg) > 0.5 else 15.0, 2.0, 38.0))
    beta_rad = math.radians(beta)

    if V <= 1e-9:
        return HoltropResult(
            speed=0.0, fn=0.0, re=0.0, cf=0.0, one_plus_k1=1.0, S=S_stat,
            R_F=0.0, R_APP=0.0, R_W=0.0, R_B=0.0, R_TR=0.0, R_A=0.0, R_T=0.0, C_T=0.0, P_E=0.0,
            notes={"regime": "savitsky_planing", "bollard_mode": True, "deadrise_deg": beta},
        )

    fn = froude_number(V, L, g)
    fn_vol = V / math.sqrt(g * max(vol ** (1.0 / 3.0), 1e-6))
    cv = max(V / math.sqrt(g * B), 0.15)
    delta_N = rho * g * vol
    q = 0.5 * rho * V * V
    cl_beta_req = float(np.clip(delta_N / max(q * B * B, 1e-9), 0.005, 0.85))

    # Invert C_L,beta = C_L0 - 0.0065 * beta * C_L0^0.60 via Newton/bisection
    lo_c, hi_c = cl_beta_req, max(2.5 * cl_beta_req + 0.25, 1.2)
    for _ in range(40):
        mid_c = 0.5 * (lo_c + hi_c)
        val_c = mid_c - 0.0065 * beta * (max(mid_c, 1e-9) ** 0.60)
        if val_c < cl_beta_req:
            lo_c = mid_c
        else:
            hi_c = mid_c
    cl0_req = 0.5 * (lo_c + hi_c)

    # LCG measured forward of transom (default ~0.42 L when LCB near midship)
    lcg_tr = (
        float(lcg_from_transom_m)
        if (lcg_from_transom_m is not None and float(lcg_from_transom_m) > 0.0)
        else float(np.clip((0.5 + 0.01 * float(inp.lcb)) * L, 0.28 * L, 0.58 * L))
    )
    lam_max = min(max(L / B, 1.5), 6.5)

    def _lambda_for_tau(tau_deg: float) -> Tuple[float, float]:
        t11 = max(tau_deg, 0.4) ** 1.1
        # Solve t11 * (0.0120 * lam^0.5 + 0.0055 * lam^2.5 / cv^2) = cl0_req
        a_l, b_l = 0.35, lam_max
        for _ in range(40):
            m_l = 0.5 * (a_l + b_l)
            cl0_m = t11 * (0.0120 * math.sqrt(m_l) + 0.0055 * (m_l ** 2.5) / (cv * cv))
            if cl0_m < cl0_req:
                a_l = m_l
            else:
                b_l = m_l
        lw = 0.5 * (a_l + b_l)
        cp_frac = 0.75 - 1.0 / (5.21 * ((cv / max(lw, 0.2)) ** 2) + 2.39)
        lp_m = cp_frac * lw * B
        return lw, lp_m - lcg_tr

    # Solve longitudinal pitch moment equilibrium lp(tau) == lcg_from_transom across tau in [1.4, 9.5] deg
    tau_grid = np.linspace(1.4, 9.5, 25)
    res_grid = [_lambda_for_tau(float(td)) for td in tau_grid]
    tau_eq = 3.8
    found_br = False
    for k in range(len(tau_grid) - 1):
        r0, r1 = res_grid[k][1], res_grid[k + 1][1]
        if r0 * r1 <= 0.0:
            t_lo, t_hi = float(tau_grid[k]), float(tau_grid[k + 1])
            for _ in range(30):
                t_m = 0.5 * (t_lo + t_hi)
                rm = _lambda_for_tau(t_m)[1]
                if r0 * rm <= 0.0:
                    t_hi = t_m
                else:
                    t_lo = t_m
                    r0 = rm
            tau_eq = 0.5 * (t_lo + t_hi)
            found_br = True
            break
    if not found_br:
        k_best = int(np.argmin([abs(r[1]) for r in res_grid]))
        tau_eq = float(tau_grid[k_best])

    tau_eq = float(np.clip(tau_eq, 1.5, 8.5))
    tau_rad = math.radians(tau_eq)
    lam_w, _ = _lambda_for_tau(tau_eq)
    d_lk = B * math.tan(beta_rad) / max(math.pi * math.tan(tau_rad), 1e-4)
    lk_over_B = lam_w + 0.5 * min(d_lk / B, 1.5)
    lc_over_B = max(lam_w - 0.5 * min(d_lk / B, 1.5), 0.1)

    # Dynamic wetted surface & mean bottom velocity V_m
    s_plan = max((lam_w * B * B) / max(math.cos(beta_rad), 0.5), 0.22 * S_stat)
    vm_ratio = math.sqrt(max(1.0 - cl_beta_req / max(lam_w * math.cos(tau_rad), 0.25), 0.72))
    v_m = V * vm_ratio
    re_plan = reynolds_number(v_m, max(lam_w * B, 0.2 * L), rho, mu)
    cf_plan = ittc57_cf(re_plan)
    d_cf = 0.0004 if include_correlation_allowance else 0.0

    D_f = 0.5 * rho * (v_m ** 2) * s_plan * (cf_plan + d_cf)
    R_F_horiz = D_f / max(math.cos(tau_rad), 0.85)
    R_P_lift = delta_N * math.tan(tau_rad)
    # Savitsky (2007) whisker-spray drag increment
    s_spray = 0.12 * (B * B) / max(math.sin(2.0 * max(tau_rad, 0.03)) * math.cos(beta_rad), 0.08)
    R_spray = 0.5 * rho * (V ** 2) * min(s_spray, 0.25 * s_plan) * cf_plan
    R_APP = q * float(inp.s_app) * float(inp.k2_app) * cf_plan if inp.s_app > 0 else 0.0
    R_T = R_F_horiz + R_P_lift + R_spray + R_APP

    re_ref = reynolds_number(V, L, rho, mu)
    cf_ref = ittc57_cf(re_ref)
    return HoltropResult(
        speed=V, fn=fn, re=re_ref, cf=cf_ref, one_plus_k1=1.0, S=S_stat,
        R_F=R_F_horiz, R_APP=R_APP, R_W=R_P_lift + R_spray, R_B=0.0, R_TR=0.0, R_A=0.0, R_T=R_T,
        C_T=R_T / max(q * S_stat, 1e-18), P_E=R_T * V,
        notes={
            "regime": "savitsky_planing",
            "fn_volumetric": fn_vol,
            "beam_froude_Cv": cv,
            "deadrise_deg": beta,
            "running_trim_deg": tau_eq,
            "lambda_wetted": lam_w,
            "lk_over_B": lk_over_B,
            "lc_over_B": lc_over_B,
            "S_dynamic_m2": s_plan,
            "R_pressure_lift_N": R_P_lift,
            "R_whisker_spray_N": R_spray,
            "valid_fn_range": 1.0,
        },
    )


def barge_bluff_resistance(
    inp: HoltropInput,
    speed: float,
    *,
    include_correlation_allowance: bool = True,
) -> HoltropResult:
    """Hoerner (1965, Ch. 11) / SNAME T&R 1-23 bluff-bow & raked pontoon/barge resistance (`C_B > 0.84` or `L/B < 3.8`)."""
    L = max(float(inp.L), 1e-6)
    B = max(float(inp.B), 1e-6)
    T = max(float(inp.T), 1e-6)
    cb = float(np.clip(inp.cb, 0.70, 0.98))
    cm = float(np.clip(inp.cm if inp.cm > 0.5 else 0.98, 0.75, 1.0))
    rho, mu, g = float(inp.rho), float(inp.mu), float(inp.g)
    V = max(float(speed), 0.0)
    S = float(inp.S) if (inp.S is not None and float(inp.S) > 0.0) else (L * B + 2.0 * T * (L + B))
    one_plus_k = float(np.clip(1.15 + 0.55 * (B / L) * (cb ** 2), 1.18, 1.78))

    if V <= 1e-9:
        return HoltropResult(
            speed=0.0, fn=0.0, re=0.0, cf=0.0, one_plus_k1=one_plus_k, S=S,
            R_F=0.0, R_APP=0.0, R_W=0.0, R_B=0.0, R_TR=0.0, R_A=0.0, R_T=0.0, C_T=0.0, P_E=0.0,
            notes={"regime": "barge_hoerner_bluff", "bollard_mode": True},
        )

    fn = froude_number(V, L, g)
    re = reynolds_number(V, L, rho, mu)
    cf = ittc57_cf(re)
    q = 0.5 * rho * V * V
    R_F = q * S * cf
    R_APP = q * float(inp.s_app) * float(inp.k2_app) * cf if inp.s_app > 0 else 0.0

    # Bluff-bow / rake pressure & eddy separation drag + low-Fn wave-making
    a_mid = B * T * cm
    cd_bluff = (0.06 + 0.35 * max(cb - 0.80, 0.0) + 0.18 * max(B / L - 0.22, 0.0)) * (1.0 + 2.2 * (fn ** 2))
    R_bluff = q * a_mid * cd_bluff
    R_TR = q * float(inp.a_t) * 0.14 if inp.a_t > 0 else 0.04 * q * a_mid
    c_a = 0.0005 if include_correlation_allowance else 0.0
    R_A = q * S * c_a
    R_T = R_F * one_plus_k + R_APP + R_bluff + R_TR + R_A
    return HoltropResult(
        speed=V, fn=fn, re=re, cf=cf, one_plus_k1=one_plus_k, S=S,
        R_F=R_F, R_APP=R_APP, R_W=R_bluff, R_B=0.0, R_TR=R_TR, R_A=R_A, R_T=R_T,
        C_T=R_T / max(q * S, 1e-18), P_E=R_T * V,
        notes={
            "regime": "barge_hoerner_bluff",
            "c_a": c_a,
            "cd_bluff_midship": cd_bluff,
            "valid_fn_range": float(fn <= 0.30),
        },
    )


def empirical_resistance(
    inp: HoltropInput,
    speed: float,
    *,
    hyd: Optional[Dict[str, Any]] = None,
    feats: Optional[Dict[str, Any]] = None,
    cfg: Optional[Dict[str, Any]] = None,
    include_correlation_allowance: bool = True,
    form_factor_year: Optional[int] = None,
) -> HoltropResult:
    """Universal 5-regime empirical resistance dispatcher (100% drop-in compatible with ``holtrop_resistance``):

    1. ``submerged`` : Hoerner 3D body-of-revolution + Havelock near-surface wave decay
    2. ``multihull`` : Insel-Molland demihull + viscous & wave interference (catamaran / trimaran / SWATH)
    3. ``barge``     : Hoerner / SNAME bluff-bow & pontoon separation drag (``C_B >= 0.85`` and ``L/B <= 3.8``)
    4. ``planing``   : Smooth Fung/Mercier–Holtrop–Savitsky transition (``0.45 < Fn <= 0.70``) -> Savitsky (1964) (``Fn > 0.70``)
    5. ``monohull``  : Classical Holtrop & Mennen (1982/1984), including ``V == 0`` static bollard guard
    """
    h = hyd or {}
    hull_cfg = (cfg or {}).get("hull") or {}
    topo = str(hull_cfg.get("topology") or h.get("topology") or "").strip().lower()
    is_sub = bool(h.get("submerged")) or topo in ("submerged", "submarine", "uuv", "auv")
    n_hulls = int(h.get("n_hulls") or (3 if topo == "trimaran" else (2 if topo in ("catamaran", "swath") else 1)))

    V = max(float(speed), 0.0)
    fn = froude_number(V, max(inp.L, 1e-6), inp.g) if V > 0.0 else 0.0

    # 1. Submerged body
    if is_sub:
        sub_d = None
        if h.get("z_wl") is not None and h.get("keel_z") is not None and h.get("top_z") is not None:
            sub_d = float(h["z_wl"]) - 0.5 * (float(h["keel_z"]) + float(h["top_z"]))
        return hoerner_submerged_resistance(
            inp, V, submergence_depth_m=sub_d, include_correlation_allowance=include_correlation_allowance
        )

    # 2. Multihulls (catamaran / trimaran / SWATH)
    if n_hulls >= 2 or topo in ("catamaran", "trimaran", "swath"):
        return molland_multihull_resistance(
            inp,
            V,
            n_hulls=max(n_hulls, 2),
            b_wl_demi=h.get("B_WL_demi"),
            y_demi_offsets_m=h.get("y_demi_m"),
            is_swath=(topo == "swath"),
            include_correlation_allowance=include_correlation_allowance,
        )

    # 3. Ultra-full bluff barges / pontoons
    l_over_b = inp.L / max(inp.B, 1e-6)
    if topo == "barge" or (inp.cb >= 0.85 and l_over_b <= 3.8):
        return barge_bluff_resistance(inp, V, include_correlation_allowance=include_correlation_allowance)

    # 4. High-speed semi-displacement (0.45 < Fn <= 0.70) & Savitsky planing (Fn > 0.70)
    beta_deg = float((h.get("deadrise_mid_deg") or ((feats or {}).get("deadrise_deg")) or 16.0))
    if fn > 0.70 or (topo == "planing" and fn >= 0.55):
        return savitsky_planing_resistance(
            inp, V, deadrise_deg=beta_deg, include_correlation_allowance=include_correlation_allowance
        )
    if fn > 0.45:
        hm_res = holtrop_resistance(
            inp, V, include_correlation_allowance=include_correlation_allowance, form_factor_year=form_factor_year
        )
        sav_res = savitsky_planing_resistance(
            inp, V, deadrise_deg=beta_deg, include_correlation_allowance=include_correlation_allowance
        )
        # Smooth cubic Hermite blend w in [0, 1] across Fn in [0.45, 0.70] (semi-displacement transition)
        u = float(np.clip((fn - 0.45) / 0.25, 0.0, 1.0))
        w_s = u * u * (3.0 - 2.0 * u)
        q = 0.5 * inp.rho * V * V
        S = hm_res.S
        rt_blend = (1.0 - w_s) * hm_res.R_T + w_s * sav_res.R_T
        rf_blend = (1.0 - w_s) * hm_res.R_F + w_s * sav_res.R_F
        rw_blend = (1.0 - w_s) * hm_res.R_W + w_s * sav_res.R_W
        k1_blend = (1.0 - w_s) * hm_res.one_plus_k1 + w_s * 1.0
        notes_b = dict(hm_res.notes)
        notes_b.update(
            regime="semi_displacement_holtrop_savitsky_blend",
            savitsky_weight=round(w_s, 4),
            savitsky_running_trim_deg=sav_res.notes.get("running_trim_deg"),
            valid_fn_range=1.0,
        )
        notes_b.pop("warning", None)
        return HoltropResult(
            speed=V, fn=fn, re=hm_res.re, cf=hm_res.cf, one_plus_k1=k1_blend, S=S,
            R_F=rf_blend, R_APP=hm_res.R_APP, R_W=rw_blend,
            R_B=(1.0 - w_s) * hm_res.R_B, R_TR=(1.0 - w_s) * hm_res.R_TR, R_A=(1.0 - w_s) * hm_res.R_A,
            R_T=rt_blend, C_T=rt_blend / max(q * S, 1e-18), P_E=rt_blend * V,
            notes=notes_b,
        )

    # 5. Standard displacement monohull (including V == 0 bollard)
    hm_std = holtrop_resistance(
        inp, V, include_correlation_allowance=include_correlation_allowance, form_factor_year=form_factor_year
    )
    hm_std.notes.setdefault("regime", "bollard_static" if V <= 1e-9 else "displacement_holtrop")
    return hm_std


# --------------------------------------------------------------------------------------
# Coefficient decomposition of CFD forces and ITTC-78 extrapolation
# --------------------------------------------------------------------------------------
@dataclass
class ResistanceDecomposition:
    speed: float
    length: float
    wetted_area: float
    rho: float
    mu: float
    g: float
    fn: float
    re: float
    R_total: float
    R_pressure: float
    R_viscous: float
    C_T: float
    C_P: float  # total pressure resistance coefficient R_pressure / (0.5 rho V^2 S) from 3D CFD normal stresses
    C_F: float  # frictional shear resistance coefficient R_viscous / (0.5 rho V^2 S) from 3D CFD wall shear
    C_F_ittc57: float  # ITTC-1957 2D flat-plate frictional correlation line
    C_R: float  # C_T - C_F (= total pressure resistance C_P when C_F comes from 3D CFD shear; distinct from ITTC 2D residuary C_T - C_F_ittc57)
    one_plus_k: float
    C_W_estimate: float  # 3D ITTC-1978 wave-making resistance estimate C_T - (1+k) C_F_ittc57
    P_E: float
    F_vertical: float
    M_pitch: float

    def as_dict(self) -> dict:
        return asdict(self)


def decompose_resistance(
    *,
    speed: float,
    length: float,
    wetted_area: float,
    f_pressure_x: float,
    f_viscous_x: float,
    rho: float,
    mu: float,
    g: float = G,
    one_plus_k: float = 1.0,
    f_vertical: float = 0.0,
    m_pitch: float = 0.0,
) -> ResistanceDecomposition:
    """Turn integrated hull forces (half-model forces must already be doubled) into
    the resistance coefficients a naval architect expects.

    Note on ``C_R`` vs ``C_P`` and ITTC-1957 residuary resistance:
    When ``f_viscous_x`` is integrated 3D CFD wall shear, ``C_R = C_T - C_F`` equals total pressure
    resistance ``C_P`` (viscous pressure / form drag plus wave-making drag), whereas the classical
    2D ITTC-1957 residuary resistance coefficient is ``C_T - C_F_ittc57`` and the 3D ITTC-1978
    wave-making estimate is ``C_W_estimate = C_T - (1 + k) * C_F_ittc57``.
    """
    q = 0.5 * rho * speed**2
    R_p, R_v = f_pressure_x, f_viscous_x
    R_T = R_p + R_v
    if abs(float(speed)) <= 1e-9 or q * wetted_area <= 1e-18:
        return ResistanceDecomposition(
            speed=float(speed), length=length, wetted_area=wetted_area, rho=rho, mu=mu, g=g,
            fn=0.0, re=0.0, R_total=R_T, R_pressure=R_p, R_viscous=R_v,
            C_T=0.0, C_P=0.0, C_F=0.0, C_F_ittc57=0.0, C_R=0.0, one_plus_k=one_plus_k,
            C_W_estimate=0.0, P_E=0.0, F_vertical=f_vertical, M_pitch=m_pitch,
        )
    fn = froude_number(speed, length, g)
    re = reynolds_number(speed, length, rho, mu)
    cf57 = ittc57_cf(re)
    C_T = R_T / (q * wetted_area)
    C_P = R_p / (q * wetted_area)
    C_F = R_v / (q * wetted_area)
    C_R = C_T - C_F  # Equals C_P when C_F is 3D CFD shear (vs ITTC 2D residuary C_T - C_F_ittc57)
    C_W = C_T - one_plus_k * cf57
    return ResistanceDecomposition(
        speed=speed, length=length, wetted_area=wetted_area, rho=rho, mu=mu, g=g,
        fn=fn, re=re, R_total=R_T, R_pressure=R_p, R_viscous=R_v,
        C_T=C_T, C_P=C_P, C_F=C_F, C_F_ittc57=cf57, C_R=C_R, one_plus_k=one_plus_k,
        C_W_estimate=C_W, P_E=R_T * speed, F_vertical=f_vertical, M_pitch=m_pitch,
    )


def air_resistance_coefficient(transverse_area_ship, wetted_area_ship: float, cd_air: float = 0.8, rho_air: float = 1.226,
                               rho_ship: float = RHO_SEA_15C) -> float:
    """C_AAS = C_DA (rho_A A_VS) / (rho_S S_S): the air resistance of the ship's hull and superstructure (ITTC-78,
    7.5-02-03-01.4, 2021; C_DA 0.5 to 1.0, 0.8 by default).  ``transverse_area_ship``: the projected area above the
    water seen from ahead [m^2]; nothing (0) when it is not given."""
    if not transverse_area_ship or float(transverse_area_ship) <= 0.0 or float(wetted_area_ship) <= 0.0 or float(rho_ship) <= 0.0:
        return 0.0
    return float(cd_air) * float(rho_air) * float(transverse_area_ship) / (float(rho_ship) * float(wetted_area_ship))


def ittc78_extrapolate(
    *,
    c_t_model: float,
    re_model: float,
    one_plus_k: float,
    scale: float,
    speed_ship: float,
    length_ship: float,
    wetted_area_ship: float,
    rho_ship: float = RHO_SEA_15C,
    mu_ship: float = MU_SEA_15C,
    roughness_ks: float = 150e-6,
    c_a: Optional[float] = None,
    c_aa: float = 0.0,
    roughness_method: str = "1978",
    c_app_model: float = 0.0,
    beta_app: float = 0.25,
    appended_in_cfd: bool = True,
    appendages: Optional[Any] = None,
) -> dict:
    """ITTC-1978 performance prediction from a model-scale total resistance coefficient.

    C_TS = (1+k) C_FS + C_R + C_AppS + ΔC_F + C_A + C_AA,  C_AppS = (1 - beta) C_AppM (ITTC 7.5-02-03-01.4 §2.2.3).
    ``roughness_method="1978"`` uses the Bowden-Davison formula ΔC_F = [105 (ks/L)^(1/3) - 0.64] 1e-3
    (which includes correlation, so C_A defaults to 0). ``roughness_method="2021"`` uses the ITTC 2021
    Townsin split ΔC_F = 0.044[(ks/L)^(1/3) - 10 Re_S^(-1/3)] + 0.000125 with
    C_A = max(-0.0002, (5.68 - 0.6 log10 Re_S) 1e-3) unless ``c_a`` is given explicitly.
    """
    L_s = max(float(length_ship), 1e-6)
    lam_eff = max(float(scale), 1e-6)
    ks_eff = max(float(roughness_ks), 0.0)
    cf_m = ittc57_cf(re_model)
    c_app_m = max(float(c_app_model or 0.0), 0.0)
    beta_eff = float(min(max(float(beta_app), 0.0), 0.60))
    app_in_cfd = bool(appended_in_cfd)
    if appendages is not None and c_app_m <= 0.0:
        spec_a = AppendageSpec.from_dict(appendages)
        v_m_est = float(speed_ship) / math.sqrt(max(lam_eff, 1.0))
        s_m_est = float(wetted_area_ship) / (max(lam_eff, 1.0) ** 2)
        L_m_est = L_s / max(lam_eff, 1.0)
        mu_m_est = float(rho_ship) * float(v_m_est) * L_m_est / max(float(re_model), 1.0)
        app_res = compute_appendage_resistance(
            spec_a,
            speed=v_m_est,
            length=L_m_est,
            wetted_area_hull=max(s_m_est, 1e-9),
            rho=float(rho_ship),
            mu=max(mu_m_est, 1e-9),
            scale=lam_eff,
            speed_ship=float(speed_ship),
            rho_ship=float(rho_ship),
            mu_ship=float(mu_ship),
        )
        c_app_m = float(app_res["C_AppM"])
        beta_eff = float(app_res["beta"])
        app_in_cfd = bool(spec_a.appended_in_cfd)

    c_app_s = ((1.0 - beta_eff) * c_app_m) if lam_eff > 1.0 + 1e-9 else c_app_m
    c_r = (c_t_model - c_app_m - one_plus_k * cf_m) if (c_app_m > 0.0 and app_in_cfd) else (c_t_model - one_plus_k * cf_m)
    re_s = reynolds_number(speed_ship, L_s, rho_ship, mu_ship)
    cf_s = ittc57_cf(re_s)
    rm = str(roughness_method or "1978").strip().lower()
    if rm in ("1978", "bowden-davison", "bowden_davison"):
        d_cf = (105.0 * (ks_eff / L_s) ** (1.0 / 3.0) - 0.64) * 1e-3 if ks_eff > 0.0 else 0.0
        c_a_val = float(c_a) if c_a is not None else 0.0
        rm_tag = "1978"
    elif rm in ("2021", "2017", "townsin", "ittc2021"):
        re_s_safe = max(re_s, 1000.0)
        d_cf = (0.044 * ((ks_eff / L_s) ** (1.0 / 3.0) - 10.0 * re_s_safe ** (-1.0 / 3.0)) + 0.000125) if ks_eff > 0.0 else 0.0
        c_a_val = float(c_a) if c_a is not None else max(-0.0002, (5.68 - 0.6 * math.log10(re_s_safe)) * 1e-3)
        rm_tag = "2021"
    else:
        raise ValueError(f"roughness_method must be '1978' or '2021' (got {roughness_method!r})")
    c_ts = one_plus_k * cf_s + c_r + c_app_s + d_cf + c_a_val + c_aa
    q = 0.5 * rho_ship * speed_ship**2
    r_ts = c_ts * q * wetted_area_ship
    out_ext = {
        "scale": scale,
        "one_plus_k": one_plus_k,
        "Re_model": re_model,
        "speed_ship": speed_ship,
        "length_ship": length_ship,
        "wetted_area_ship": wetted_area_ship,
        "rho_ship": rho_ship,
        "mu_ship": mu_ship,
        "C_FM": cf_m,
        "C_R": c_r,
        "Re_ship": re_s,
        "C_FS": cf_s,
        "delta_C_F": d_cf,
        "C_A": c_a_val,
        "C_AA": c_aa,
        "roughness_method": rm_tag,
        "C_TS": c_ts,
        "R_TS": r_ts,
        "P_E_ship": r_ts * speed_ship,
    }
    if c_app_m > 0.0 or appendages is not None:
        out_ext.update(
            C_AppM=float(c_app_m),
            C_AppS=float(c_app_s),
            beta_app=float(beta_eff),
            appended_in_cfd=app_in_cfd,
        )
    return out_ext


def admiralty_and_peer_benchmark(
    *,
    disp_t: float,
    speed_ship_ms: float,
    R_TS_N: float,
    P_D_ship_W: Optional[float] = None,
    eta_D_assumed: float = 0.65,
    R_peer_N: Optional[float] = None,
    eta_D_peer: float = 0.62,
) -> Dict[str, Any]:
    """Pure naval-architecture Admiralty Coefficient & Statistical Peer-Fleet Hydrodynamic Grading.

    * ``C_Adm``   = Delta_t^(2/3) * V_kn^3 / P_D_kW     (delivered Admiralty coefficient)
    * ``C_Adm_E`` = Delta_t^(2/3) * V_kn^3 / P_E_kW     (naked-hull effective Admiralty coefficient)

    When ``R_peer_N`` (e.g. Holtrop-Mennen statistical baseline at identical displacement and speed) is given,
    grades hydrodynamic performance strictly from resistance & power efficiency ratios (`A+`..`E`).
    """
    dt = max(float(disp_t), 1e-6)
    vs = max(float(speed_ship_ms), 1e-6)
    v_kn = ms_to_knots(vs)
    rt_n = max(float(R_TS_N), 1e-6)
    pe_kw = (rt_n * vs) / 1000.0
    eta_eff = float(eta_D_assumed) if eta_D_assumed and float(eta_D_assumed) > 0.05 else 0.65
    pd_kw = (float(P_D_ship_W) / 1000.0) if (P_D_ship_W is not None and float(P_D_ship_W) > 0.0) else (pe_kw / eta_eff)
    pd_source = "delivered" if (P_D_ship_W is not None and float(P_D_ship_W) > 0.0) else f"estimated (P_E / {eta_eff:.2f})"

    num = (dt ** (2.0 / 3.0)) * (v_kn ** 3)
    c_adm_e = num / max(pe_kw, 1e-9)
    c_adm = num / max(pd_kw, 1e-9)

    out: Dict[str, Any] = {
        "disp_t": float(disp_t),
        "speed_ship_ms": float(speed_ship_ms),
        "speed_ship_kn": float(v_kn),
        "P_E_kW": float(pe_kw),
        "P_D_kW": float(pd_kw),
        "P_D_source": pd_source,
        "admiralty_coeff": float(c_adm),
        "admiralty_coeff_effective": float(c_adm_e),
    }

    if R_peer_N is not None and float(R_peer_N) > 0.0:
        rp_n = float(R_peer_N)
        pe_peer_kw = (rp_n * vs) / 1000.0
        pd_peer_kw = pe_peer_kw / max(float(eta_D_peer), 0.05)
        c_adm_peer = num / max(pd_peer_kw, 1e-9)
        drag_delta_pct = 100.0 * (rt_n - rp_n) / rp_n
        cadm_ratio = c_adm / max(c_adm_peer, 1e-9)
        score = float(min(max(75.0 - 2.2 * drag_delta_pct + 15.0 * (cadm_ratio - 1.0), 15.0), 99.0))
        if score >= 88.0:
            grade, label = "A+", "Superior low-drag hull form"
        elif score >= 80.0:
            grade, label = "A", "High hydrodynamic efficiency"
        elif score >= 70.0:
            grade, label = "B", "Above-average fleet benchmark"
        elif score >= 60.0:
            grade, label = "C", "On par with statistical peer baseline"
        elif score >= 48.0:
            grade, label = "D", "Elevated resistance vs peer baseline"
        else:
            grade, label = "E", "High resistance — hull form refinement advised"
        out.update(
            R_peer_N=rp_n,
            P_E_peer_kW=pe_peer_kw,
            P_D_peer_kW=pd_peer_kw,
            admiralty_peer_ref=float(c_adm_peer),
            admiralty_ratio=float(cadm_ratio),
            drag_vs_peer_pct=float(drag_delta_pct),
            hydro_score=score,
            grade=grade,
            grade_label=label,
        )
    return out


# --------------------------------------------------------------------------------------
# Mesh sizing helpers (free-surface prism band)
# --------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------- propulsion factors
def holtrop_propulsion(inp: HoltropInput, D: float, cf: float, one_plus_k: float, c_a: float, AE_A0: float = 0.55,
                       P_D: float = 1.0, screws: int = 1) -> Dict[str, Any]:
    """Holtrop's wake fraction w, thrust deduction t and relative rotative efficiency eta_R.

    Single screw, conventional stern: Holtrop (1984), "A statistical re-analysis of resistance and propulsion data",
    ISP 31 (363), the 1984 re-analysis (with c11's cube, which makes it continuous at T_A/D = 2).  Twin screw: the
    1982 formulas, which the 1984 paper keeps for multiple-screw ships.  C_V = (1+k) C_F + C_A, the viscous resistance
    coefficient, at the scale the inputs are at (the method is for the ship).  lcb is % of L forward of 0.5 L; T_A the
    draught at the aft perpendicular (the mean draught when not given)."""
    L, B, T, S = inp.L, inp.B, inp.T, (inp.S if inp.S is not None else holtrop_wetted_surface(inp))
    T_A = max(inp.T_aft if inp.T_aft is not None else T, 1e-6)
    D_eff = max(float(D), 1e-6)
    cb, cp, cm, lcb, c_stern = inp.cb, inp.cp, inp.cm, inp.lcb, inp.c_stern
    C_V = one_plus_k * cf + c_a
    out: Dict[str, Any] = {"screws": int(screws), "C_V": C_V, "D": float(D), "T_A": T_A}
    if int(screws) == 1:
        c8 = B * S / max(L * D_eff * T_A, 1e-9) if B / T_A < 5.0 else S * (7.0 * B / T_A - 25.0) / max(L * D_eff * max(B / T_A - 3.0, 1e-6), 1e-9)
        c9 = c8 if c8 < 28.0 else 32.0 - 16.0 / max(c8 - 24.0, 1e-6)
        c11 = T_A / D_eff if T_A / D_eff < 2.0 else 0.0833333 * min(T_A / D_eff, 6.0) ** 3 + 1.33333
        c19 = (0.12997 / max(0.95 - cb, 0.05) - 0.11056 / max(0.95 - cp, 0.05) if cp < 0.7 else
               0.18567 / max(1.3571 - cm, 0.15) - 0.71276 + 0.38648 * cp)
        c20 = max(1.0 + 0.015 * c_stern, 0.5)
        c_p1 = 1.45 * cp - 0.315 - 0.0225 * lcb
        one_minus_cp1 = max(1.0 - c_p1, 0.06)
        w_raw = (c9 * c20 * C_V * L / T_A * (0.050776 + 0.93405 * c11 * C_V / one_minus_cp1)
                 + 0.27915 * c20 * math.sqrt(max(B / max(L * one_minus_cp1, 1e-9), 0.0)) + c19 * c20)
        t_raw = (0.25014 * max(B / max(L, 1e-6), 1e-6) ** 0.28956 * (math.sqrt(max(B * T, 1e-12)) / D_eff) ** 0.2624 / max(1.0 - cp + 0.0225 * lcb, 0.05) ** 0.01762
                 + 0.0015 * c_stern)
        eta_R = 0.9922 - 0.05908 * AE_A0 + 0.07424 * (cp - 0.0225 * lcb)
        out.update(c8=c8, c9=c9, c11=c11, c19=c19, c20=c20, C_P1=c_p1,
                   method="Holtrop (1984), single screw, conventional stern")
        ranges = {"w": (0.20, 0.45), "t": (0.10, 0.30), "eta_R": (1.00, 1.07)}
    else:
        w_raw = 0.3095 * cb + 10.0 * C_V * cb - 0.23 * D_eff / math.sqrt(max(B * T, 1e-12))
        t_raw = 0.325 * cb - 0.1885 * D_eff / math.sqrt(max(B * T, 1e-12))
        eta_R = 0.9737 + 0.111 * (cp - 0.0225 * lcb) - 0.06325 * P_D
        out["method"] = "Holtrop and Mennen (1982), twin screw"
        ranges = {"w": (0.10, 0.35), "t": (0.05, 0.25), "eta_R": (0.95, 1.02)}
    w = float(min(max(w_raw, -0.05), 0.75))
    t = float(min(max(t_raw, 0.02), 0.55))
    eta_R = float(min(max(eta_R, 0.85), 1.12))
    if abs(w - w_raw) > 1e-12 or abs(t - t_raw) > 1e-12:
        out["clamped"] = True
    out.update(w=w, t=t, eta_R=eta_R, eta_H=(1.0 - t) / max(1.0 - w, 1e-6))
    # MAN's typical ranges (Basic principles of ship propulsion, 2018, table 2.02): a value outside them is flagged
    out["outside_typical"] = [k for k, (lo, hi) in ranges.items() if not lo <= out[k] <= hi]
    out["typical_ranges"] = ranges
    return out


P_ATM = 101325.0            # Pa, the standard atmosphere
P_VAPOUR_15C = 1705.0       # Pa, the vapour pressure of water at 15 C (the ITTC standard sea temperature)


def keller_area_ratio(thrust: float, D: float, h_shaft: float, Z: int, rho: float, K: Optional[float] = None, screws: int = 1,
                      p_atm: float = P_ATM, p_v: float = P_VAPOUR_15C, g: float = G) -> float:
    """Keller's minimum expanded blade-area ratio (auf'm Keller 1966, as Holtrop and Mennen 1982 give it):
    A_E/A_0 = K + (1.3 + 0.3 Z) T / (D^2 (p_0 + rho g h - p_v)), with h the immersion of the shaft centre line and p_0
    the atmospheric pressure (so the static pressure at the shaft centre less the vapour pressure).  K is 0.2 for a
    single screw and 0 to 0.1 for twin screws (0.1 here)."""
    if K is None:
        K = 0.2 if int(screws) == 1 else 0.1
    dp = max(p_atm + rho * g * float(h_shaft) - p_v, 1e-3)
    return float(K) + (1.3 + 0.3 * int(Z)) * float(thrust) / (max(float(D), 1e-6) ** 2 * dp)


def burrill_limit(sigma: float, line: str = "5") -> float:
    """The thrust loading coefficient tau_c of Burrill's chart at the cavitation number sigma_0.7R, from the fitted
    equations of Birk (2019): the 2.5, 5, 10, 20 and 30 % back-cavitation lines, and the merchant-ship upper limit
    ("merchant").  ABS (Guidance Notes on Ship Vibration 2023, 3/7.1) reads its worked example, sigma 0.35, at about
    0.16 on the 5 % line and 0.2 on the 10 % line."""
    fits = {"2.5": (0.611, 0.189, -0.372), "5": (0.715, 0.184, -0.437), "10": (1.267, 0.126, -0.912),
            "20": (1.147, 0.195, -0.672), "30": (0.910, 0.335, -0.346), "merchant": (0.304, 0.497, -0.034)}
    a, b, c = fits[str(line)]
    s_clamped = min(max(float(sigma), 0.02), 10.0)
    return max(a * s_clamped ** b + c, 1e-4)


def burrill(thrust: float, D: float, n: float, V_A: float, P_D: float, AE_A0: float, h_shaft: float, rho: float,
            line: str = "5", p_atm: float = P_ATM, p_v: float = P_VAPOUR_15C, g: float = G) -> Dict[str, float]:
    """Burrill's back-cavitation check at 0.7 R.  V_R^2 = V_A^2 + (0.7 pi n D)^2, q = rho V_R^2 / 2,
    sigma = (p_0 + rho g h - p_v) / q, the projected area A_P = A_D (1.067 - 0.229 P/D) (Taylor; A_D taken as A_E),
    tau_c = T / (A_P q).  The margin is tau_limit / tau_c - 1 (positive: below the line); AE_min the blade-area ratio
    that would put the propeller on the line."""
    VR2 = max(V_A * V_A + (0.7 * math.pi * n * D) ** 2, 1e-12)
    q = max(0.5 * rho * VR2, 1e-9)
    dp = max(p_atm + rho * g * h_shaft - p_v, 1e-3)
    sigma = min(max(dp / q, 0.02), 10.0)
    A0 = math.pi * D * D / 4.0
    proj = max(1.067 - 0.229 * P_D, 0.1)
    A_P = max(AE_A0 * A0 * proj, 1e-12)
    tau = thrust / (A_P * q)
    lim = burrill_limit(sigma, line)
    return {"V_R": math.sqrt(VR2), "q_07R": q, "sigma_07R": sigma, "A_P": A_P, "tau_c": tau, "tau_limit": lim, "line_pct": str(line),
            "margin": lim / tau - 1.0 if tau > 0 else float("inf"), "AE_min": thrust / (lim * q) / (proj * A0) if lim > 0 else float("inf")}


def prism_band_thickness(first_height: float, n_layers: int, growth: float) -> float:
    """Total thickness of a geometric prism stack."""
    if abs(growth - 1.0) < 1e-12:
        return first_height * n_layers
    return first_height * (growth**n_layers - 1.0) / (growth - 1.0)


def layers_for_thickness(thickness: float, first_height: float, growth: float) -> int:
    """Smallest N with prism_band_thickness(h1, N, r) >= thickness."""
    if abs(growth - 1.0) < 1e-12:
        return int(math.ceil(thickness / first_height))
    n = math.log(1.0 + thickness * (growth - 1.0) / first_height) / math.log(growth)
    return int(math.ceil(n))
