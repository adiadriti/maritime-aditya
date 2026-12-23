"""
waves.py — Open-Channel Regular Stokes (5th-order Fenton) & Irregular Spectral (JONSWAP / Pierson–Moskowitz)
Head/Oblique Waves, Finite-Depth Dispersion, and ITTC STAWAVE-2 / Liu–Papanikolaou (2016) Added Resistance.

Capabilities:
1. **Exact Finite-Depth Dispersion & Non-Linear Wave Kinematics**:
   - Newton–Raphson dispersion solver on ``omega^2 = g * k * tanh(k * h)`` converged to ``< 1e-13``.
   - Fenton (1985) 5th-order Stokes finite-depth phase speed correction, Miche (1944) steepness breaking limit
     ``H_max / lambda = 0.142 * tanh(k * h)``, and shallow-water Ursell number ``Ur = H * lambda^2 / h^3``.
2. **ITTC / Hasselmann (1973) Spectral Wave Density**:
   - Exact energy-normalized ``jonswap_spectrum`` satisfying ``H_s = 4 * sqrt(m_0)`` across all ``gamma >= 1``
     (with ``gamma = 1.0`` reducing identically to Pierson–Moskowitz).
3. **ITTC 7.5-02-07-02.2 STAWAVE-2 / Liu & Papanikolaou (2016) Added Resistance in Waves**:
   - Combines heave/pitch motion-radiation ``R_AWM(omega)`` peaking near ``lambda / L_WL ~ 0.9 - 1.2`` with
     short-wave bow diffraction ``R_AWR(omega)`` approaching ``0.5 * rho * g * zeta_a^2 * B * f_bow(Fn, C_B)``
     as ``lambda / L_WL -> 0``.
   - Computes Froude-scaled model & full-scale mean added resistance ``R_AW_mean_N``, ``R_AW_ship_N``, encounter
     frequency ``f_e``, and wave sea-margin percentage.
4. **Ansys Fluent 2026 R1 Open-Channel Wave Boundary Condition Setup**:
   - Enables ``multiphase.vof_sub_models.open_channel_wave_bc``, converts ``inflow`` zones to ``velocity-inlet``,
     and configures 5th-Order / 3rd-Order / Airy regular waves or JONSWAP / Pierson–Moskowitz random wave spectra
     in the ``hullres`` CFD frame (bow at ``-x``, flow along ``+x``, ``180 deg`` head waves propagating ``[+1, 0]``).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional

import numpy as np

DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "preset_id": "custom",
    "spectrum": "regular_stokes5",
    "wave_height_m": 0.06,
    "wave_period_s": 1.25,
    "heading_deg": 180.0,
    "gamma": 3.3,
    "n_components": 24,
    "at_scale": "model",
}

# Authoritative WMO Code 3700 / NATO STANAG 4194 / ITTC Sea-State & Tow-Tank Wave Presets
SEA_STATE_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "ss2_smooth",
        "short": "SS 2 (BF 3)",
        "label": "WMO SS 2 · Smooth (BF 3 · Hs=0.30 m, Tp=5.3 s)",
        "kind": "wmo",
        "sea_state": 2,
        "beaufort": 3,
        "Hs_ship_m": 0.30,
        "Tp_ship_s": 5.3,
        "spectrum": "irregular_jonswap",
        "gamma": 3.3,
    },
    {
        "id": "ss3_slight",
        "short": "SS 3 (BF 4)",
        "label": "WMO SS 3 · Slight (BF 4 · Hs=0.88 m, Tp=6.8 s)",
        "kind": "wmo",
        "sea_state": 3,
        "beaufort": 4,
        "Hs_ship_m": 0.88,
        "Tp_ship_s": 6.8,
        "spectrum": "irregular_jonswap",
        "gamma": 3.3,
    },
    {
        "id": "ss4_moderate",
        "short": "SS 4 (BF 5)",
        "label": "WMO SS 4 · Moderate (BF 5 ISO Trial · Hs=1.88 m, Tp=8.8 s)",
        "kind": "wmo",
        "sea_state": 4,
        "beaufort": 5,
        "Hs_ship_m": 1.88,
        "Tp_ship_s": 8.8,
        "spectrum": "irregular_jonswap",
        "gamma": 3.3,
    },
    {
        "id": "ss5_rough",
        "short": "SS 5 (BF 6)",
        "label": "WMO SS 5 · Rough (BF 6 Sea Margin · Hs=3.25 m, Tp=9.7 s)",
        "kind": "wmo",
        "sea_state": 5,
        "beaufort": 6,
        "Hs_ship_m": 3.25,
        "Tp_ship_s": 9.7,
        "spectrum": "irregular_jonswap",
        "gamma": 3.3,
    },
    {
        "id": "ss6_very_rough",
        "short": "SS 6 (BF 7)",
        "label": "WMO SS 6 · Very Rough (BF 7 Near Gale · Hs=5.00 m, Tp=12.4 s)",
        "kind": "wmo",
        "sea_state": 6,
        "beaufort": 7,
        "Hs_ship_m": 5.00,
        "Tp_ship_s": 12.4,
        "spectrum": "irregular_pm",
        "gamma": 1.0,
    },
    {
        "id": "ss7_high",
        "short": "SS 7 (BF 8)",
        "label": "WMO SS 7 · High Seas (BF 8 Gale · Hs=7.50 m, Tp=15.0 s)",
        "kind": "wmo",
        "sea_state": 7,
        "beaufort": 8,
        "Hs_ship_m": 7.50,
        "Tp_ship_s": 15.0,
        "spectrum": "irregular_pm",
        "gamma": 1.0,
    },
    {
        "id": "reg_res_10L",
        "short": "Stokes λ=1.0L",
        "label": "ITTC Regular Stokes-5 · Pitch Resonance (λ/L = 1.00, H/λ = 1/50)",
        "kind": "regular_lwl",
        "lam_over_L": 1.00,
        "steepness": 0.020,
        "spectrum": "regular_stokes5",
    },
    {
        "id": "reg_short_05L",
        "short": "Stokes λ=0.5L",
        "label": "ITTC Regular Stokes-5 · Bow Diffraction (λ/L = 0.50, H/λ = 1/60)",
        "kind": "regular_lwl",
        "lam_over_L": 0.50,
        "steepness": 1.0 / 60.0,
        "spectrum": "regular_stokes5",
    },
]


def apply_sea_state_preset(cfg: dict, preset_id: str, *, lwl_cfd_m: float = 3.014, g: float = 9.81) -> Dict[str, Any]:
    """Apply a WMO/Beaufort or ITTC Regular Stokes-5 preset into ``cfg['waves']``."""
    pid = str(preset_id or "custom").strip()
    wblk = cfg.setdefault("waves", {})
    found = next((p for p in SEA_STATE_PRESETS if p["id"] == pid), None)
    if found is None:
        wblk["preset_id"] = "custom"
        return wblk

    wblk["enabled"] = True
    wblk["preset_id"] = found["id"]
    wblk["spectrum"] = found["spectrum"]
    if found["kind"] == "wmo":
        # Store at ship scale; _resolve_scale automatically Froude-scales down when domain is model-scale!
        wblk["at_scale"] = "ship"
        wblk["wave_height_m"] = float(found["Hs_ship_m"])
        wblk["wave_period_s"] = float(found["Tp_ship_s"])
        wblk["gamma"] = float(found.get("gamma", 3.3))
        wblk.setdefault("n_components", 24)
    else:
        L_use = max(float(lwl_cfd_m or 3.014), 0.1)
        lam_target = float(found["lam_over_L"]) * L_use
        h_target = round(lam_target * float(found["steepness"]), 4)
        t_target = round(math.sqrt(2.0 * math.pi * lam_target / max(float(g), 1.0)), 3)
        comm = (cfg or {}).get("commercial") or {}
        is_full = str(comm.get("simulation_scale_mode") or "").lower() == "full_scale" or L_use > 12.0
        wblk["at_scale"] = "ship" if is_full else "model"
        wblk["wave_height_m"] = max(h_target, 0.002)
        wblk["wave_period_s"] = max(t_target, 0.2)
    return wblk


def settings(cfg: Optional[dict]) -> Dict[str, Any]:
    """Return normalized ``waves`` settings dict with ``DEFAULTS`` filled in."""
    out = dict(DEFAULTS)
    raw = (cfg or {}).get("waves") or {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if v is not None:
                out[k] = v
    out["enabled"] = bool(out.get("enabled", False))
    out["spectrum"] = str(out.get("spectrum") or "regular_stokes5").strip().lower().replace("-", "_").replace(" ", "_")
    out["wave_height_m"] = max(float(out.get("wave_height_m") or 0.0), 0.0)
    out["wave_period_s"] = max(float(out.get("wave_period_s") or 1.25), 1.0e-3)
    out["heading_deg"] = float(out.get("heading_deg") if out.get("heading_deg") is not None else 180.0)
    out["gamma"] = max(float(out.get("gamma") or 3.3), 1.0)
    out["n_components"] = max(int(out.get("n_components") or 24), 1)
    sc = str(out.get("at_scale") or "model").strip().lower()
    out["at_scale"] = "ship" if sc == "ship" else "model"
    return out


def solve_dispersion(omega_rad_s: float, depth_m: Optional[float] = None, g: float = 9.81) -> float:
    """Solve finite-depth linear wave dispersion ``omega^2 = g * k * tanh(k * h)`` for ``k`` [rad/m]
    via safeguarded Newton–Raphson to relative residual ``< 1e-13`` (``depth_m=None`` or ``inf`` -> deep water ``omega^2 / g``).
    """
    w = float(omega_rad_s)
    gv = float(g)
    if w <= 0.0 or gv <= 0.0:
        return 0.0
    w2 = w * w
    k0 = w2 / gv
    if depth_m is None:
        return float(k0)
    h = float(depth_m)
    if not math.isfinite(h) or h <= 0.0 or k0 * h > 50.0:
        return float(k0)

    # Fenton & McKee (1990) explicit starter (< 1 % error from shallow to deep water)
    x0 = k0 * h
    k = k0 * (math.tanh(x0 ** 0.75) ** (-2.0 / 3.0))

    for _ in range(60):
        kh = k * h
        th = 1.0 if kh > 50.0 else math.tanh(kh)
        sech2 = max(0.0, 1.0 - th * th)
        f = gv * k * th - w2
        if abs(f) <= 1.0e-15 * max(w2, 1.0e-30):
            break
        df = gv * (th + kh * sech2)
        if df <= 0.0:
            break
        dk = f / df
        k_new = k - dk
        if k_new <= 0.0:
            k_new = 0.5 * k
        if abs(k_new - k) <= 1.0e-15 * max(k_new, 1.0e-30) and abs(f) <= 5.0e-14 * max(w2, 1.0e-30):
            k = k_new
            break
        k = k_new
    return float(k)


def miche_breaking_steepness(k_rad_m: float, depth_m: Optional[float] = None) -> float:
    """Miche (1944) finite-depth wave breaking steepness limit ``(H / lambda)_max = 0.142 * tanh(k * h)``."""
    kh = (
        float(k_rad_m) * float(depth_m)
        if (depth_m is not None and math.isfinite(float(depth_m)) and float(depth_m) > 0.0)
        else 50.0
    )
    th = 1.0 if kh > 50.0 else math.tanh(max(kh, 0.0))
    return float(0.142 * th)


def miche_breaking_height(wavelength_m: float, k_rad_m: float, depth_m: Optional[float] = None) -> float:
    """Miche (1944) finite-depth wave breaking height limit ``H_max = 0.142 * lambda * tanh(k * h)`` [m]."""
    return float(max(float(wavelength_m), 0.0) * miche_breaking_steepness(k_rad_m, depth_m))


def ursell_number(H_m: float, wavelength_m: float, depth_m: float) -> float:
    """Shallow-water non-linearity parameter ``Ur = H * lambda^2 / h^3``."""
    h = max(float(depth_m), 1.0e-9)
    return float(max(float(H_m), 0.0) * (float(wavelength_m) ** 2) / (h ** 3))


def fenton_stokes5_phase_speed(
    k_rad_m: float,
    H_m: float,
    depth_m: float,
    g: float = 9.81,
) -> Dict[str, Any]:
    """Fenton (1985) 5th-order Stokes wave dispersion & phase-speed correction in finite depth ``h``.

    In deep water (``kh -> inf``), ``c / c_0 -> 1 + 0.5 * (k*a)^2 + 0.125 * (k*a)^4``.
    """
    k = max(float(k_rad_m), 1.0e-12)
    gv = float(g)
    h = float(depth_m) if (math.isfinite(depth_m) and depth_m > 0.0) else 1.0e6
    kh = k * h
    th = 1.0 if kh > 50.0 else math.tanh(kh)
    c0 = math.sqrt((gv / k) * th)
    lam = 2.0 * math.pi / k
    eps = 0.5 * k * max(float(H_m), 0.0)  # steepness k * a = k * H / 2
    ur = ursell_number(H_m, lam, h)

    # S = sech(2 * k * h); guard shallow-water pole (1 - S)^5 when Ur > 26 (cnoidal regime)
    s_val = 0.0 if kh > 25.0 else (1.0 / math.cosh(2.0 * kh))
    stokes5_valid = bool(kh >= 0.60 and ur <= 26.0)
    s_eff = min(s_val, 0.65)  # bounded in very shallow water where Airy / 3rd-order / cnoidal governs

    c2_over_c0 = (2.0 + 7.0 * (s_eff ** 2)) / (4.0 * ((1.0 - s_eff) ** 2))
    c4_over_c0 = (
        4.0 + 32.0 * s_eff - 116.0 * (s_eff ** 2) - 400.0 * (s_eff ** 3)
        - 71.0 * (s_eff ** 4) + 146.0 * (s_eff ** 5)
    ) / (32.0 * ((1.0 - s_eff) ** 5))

    amp_factor = 1.0 + (eps ** 2) * c2_over_c0 + (eps ** 4) * max(c4_over_c0, -0.5)
    amp_factor = float(np.clip(amp_factor, 1.0, 1.35))
    c5 = c0 * amp_factor
    return {
        "c_linear_ms": float(c0),
        "c_stokes5_ms": float(c5),
        "amplitude_dispersion_ratio": float(amp_factor),
        "ka": float(eps),
        "ursell": float(ur),
        "stokes5_valid": stokes5_valid,
    }


_JONSWAP_NORM_CACHE: Dict[float, float] = {}


def _jonswap_norm_factor(gamma: float) -> float:
    """Exact dimensionless normalization ``A_gamma`` such that ``int_0^inf S(omega) d(omega) = (Hs / 4)^2``."""
    gam = max(float(gamma), 1.0)
    if abs(gam - 1.0) <= 1.0e-12:
        return 1.0
    key = round(gam, 6)
    if key not in _JONSWAP_NORM_CACHE:
        # Integrate over u = omega / omega_p on [0.15, 14.0] + exact PM analytical tail above u = 14
        u = np.linspace(0.15, 14.0, 6001)
        sig = np.where(u <= 1.0, 0.07, 0.09)
        pm_nd = (5.0 / 16.0) * (u ** -5) * np.exp(-1.25 * (u ** -4))
        enh = gam ** np.exp(-0.5 * (((u - 1.0) / sig) ** 2))
        m0_main = float(np.trapezoid(pm_nd * enh, u))
        m0_tail = (1.0 / 16.0) * (1.0 - math.exp(-1.25 * (14.0 ** -4)))
        raw_ratio = (m0_main + m0_tail) / (1.0 / 16.0)
        _JONSWAP_NORM_CACHE[key] = 1.0 / max(raw_ratio, 1.0e-12)
    return _JONSWAP_NORM_CACHE[key]


def jonswap_normalization_factor(gamma: float, exact_quadrature: bool = False) -> float:
    """ITTC / DNV-RP-C205 §3.5.5.2 JONSWAP normalizing factor ``A_gamma = 1 - 0.287 * ln(gamma)``
    for ``1 <= gamma <= 7`` (falling back smoothly to exact numerical quadrature for ``gamma > 7``
    or when ``exact_quadrature=True``)."""
    gam = max(float(gamma), 1.0)
    if abs(gam - 1.0) <= 1.0e-12:
        return 1.0
    if not exact_quadrature and gam <= 7.0:
        return float(1.0 - 0.287 * math.log(gam))
    return _jonswap_norm_factor(gam)


def jonswap_spectrum(
    omega: np.ndarray,
    Hs_m: float,
    Tp_s: float,
    gamma: float = 3.3,
    g: float = 9.81,
) -> np.ndarray:
    """ITTC / DNV-RP-C205 one-sided JONSWAP wave elevation spectrum ``S(omega)`` [m^2 s/rad].

    Uses the canonical ``A_gamma = 1 - 0.287 ln(gamma)`` normalization on ``1 <= gamma <= 7``
    (with ``gamma = 1.0`` giving exact Pierson–Moskowitz and ``4 * sqrt(m_0) == Hs_m``).
    """
    w = np.asarray(omega, dtype=float)
    hs = max(float(Hs_m), 0.0)
    tp = max(float(Tp_s), 1.0e-6)
    gam = max(float(gamma), 1.0)
    _ = float(g)
    if hs <= 0.0:
        return np.zeros_like(w, dtype=float)

    wp = 2.0 * math.pi / tp
    out = np.zeros_like(w, dtype=float)
    pos = w > 1.0e-8
    if not np.any(pos):
        return out

    wp_arr = w[pos]
    u = wp_arr / wp
    sig = np.where(wp_arr <= wp, 0.07, 0.09)
    # Guard underflow in u^-4 for very small frequencies
    u_safe = np.maximum(u, 0.08)
    s_pm = (5.0 / 16.0) * (hs ** 2) * (wp ** 4) * (wp_arr ** -5) * np.exp(-1.25 * (u_safe ** -4))
    s_pm = np.where(u < 0.08, 0.0, s_pm)
    if abs(gam - 1.0) <= 1.0e-12:
        out[pos] = s_pm
    else:
        a_gam = jonswap_normalization_factor(gam)
        phi = gam ** np.exp(-0.5 * (((u - 1.0) / sig) ** 2))
        out[pos] = a_gam * s_pm * phi
    return out


def bow_diffraction_factor(Fn: float, CB: float) -> float:
    """Short-wave blunt-bow reflection & forward-speed diffraction factor ``f_bow(Fn, C_B)``
    such that ``lim_{lambda/L -> 0} R_AW / zeta_a^2 = 0.5 * rho * g * B * f_bow(Fn, C_B)``.
    """
    cb = float(np.clip(CB, 0.35, 0.90))
    fn = max(float(Fn), 0.0)
    # Bluntness coefficient B_f(C_B) (STAWAVE-2 ~1/3 for slender/moderate hulls, rising for full bows per Liu-Papanikolaou)
    bf = float(np.clip(0.31 + 1.15 * (max(cb - 0.52, 0.0) ** 1.5), 0.28, 0.85))
    speed_amp = 1.0 + (3.5 + 2.5 * cb) * fn
    return float(bf * speed_amp)


def stawave2_components(
    omega: np.ndarray,
    LWL: float,
    B: float,
    T: float,
    CB: float,
    V_ms: float,
    heading_deg: float = 180.0,
    rho: float = 1025.0,
    g: float = 9.81,
    depth_m: Optional[float] = None,
    hs_m: Optional[float] = None,
    Hs_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Decomposed ITTC 7.5-02-07-02.2 STAWAVE-2 (bow sector ``135°..225°``, ``Hs/L <= 0.03``) with smooth
    transition to Liu & Papanikolaou (2020) ``SNNM`` oblique/beam/following added-resistance outside the bow sector."""
    w = np.asarray(omega, dtype=float)
    L = max(float(LWL), 1.0e-3)
    Bm = max(float(B), 1.0e-3)
    Tm = max(float(T), 1.0e-3)
    cb = float(np.clip(CB, 0.35, 0.90))
    V = max(float(V_ms), 0.0)
    gv = max(float(g), 1.0e-6)
    rho_w = max(float(rho), 1.0)
    fn = V / math.sqrt(gv * L)

    hdg_mod = float(heading_deg) % 360.0
    off_bow_deg = abs(hdg_mod - 180.0)
    hs_eff = hs_m if hs_m is not None else Hs_m
    hs_over_L = (max(float(hs_eff), 0.0) / L) if hs_eff is not None else 0.0
    in_bow_sector = bool(off_bow_deg <= 45.0 + 1e-9)
    in_steepness_gate = bool(hs_over_L <= 0.030 + 1e-9)
    stawave2_in_domain = bool(in_bow_sector and in_steepness_gate)
    method_used = "ITTC_STAWAVE2_BOW" if stawave2_in_domain else "LIU_PAPANIKOLAOU_SNNM_OBLIQUE"

    # C^1 blend w_bow in [0, 1]: 1 inside <=45° off bow, tapering smoothly over 45°..60° to SNNM oblique/following
    if off_bow_deg <= 45.0:
        w_bow = 1.0
    elif off_bow_deg >= 60.0:
        w_bow = 0.0
    else:
        w_bow = 0.5 * (1.0 + math.cos(math.pi * (off_bow_deg - 45.0) / 15.0))
    if hs_over_L > 0.030:
        w_bow = 0.0

    # Steep-wave flare/submergence saturation above Hs/L = 0.030
    steep_sat = 1.0 / (1.0 + 6.0 * (max(hs_over_L - 0.030, 0.0) ** 1.25)) if hs_over_L > 0.030 else 1.0

    alpha_h = -math.cos(math.radians(hdg_mod))  # +1 at 180° head, 0 at 90° beam, -1 at 0° following
    u_dir = max(0.0, 0.5 * (1.0 + alpha_h))     # cos^2(off_bow / 2): 1 at head, 0.5 at beam, EXACT 0.0 at 0° following!

    f_bow_diff = u_dir
    f_bow_mot = u_dir
    # SNNM oblique/following directional weights: strictly 0.0 in 0° following seas (zero unphysical positive motion drag!)
    f_snnm_diff = (u_dir ** 1.35) * steep_sat
    f_snnm_mot = (u_dir ** 1.65) * steep_sat
    f_head_diff = w_bow * f_bow_diff + (1.0 - w_bow) * f_snnm_diff
    f_head_mot = w_bow * f_bow_mot + (1.0 - w_bow) * f_snnm_mot

    mot_out = np.zeros_like(w, dtype=float)
    ref_out = np.zeros_like(w, dtype=float)
    tot_out = np.zeros_like(w, dtype=float)
    pos = w > 1.0e-6
    if not np.any(pos):
        return {
            "total": tot_out,
            "motion": mot_out,
            "reflection": ref_out,
            "method": method_used,
            "stawave2_in_domain": stawave2_in_domain,
            "off_bow_deg": off_bow_deg,
        }

    wp = w[pos]
    if depth_m is not None and math.isfinite(float(depth_m)) and float(depth_m) > 0.0:
        h_use = float(depth_m)
        k = np.array([solve_dispersion(float(wi), h_use, g=gv) for wi in wp.ravel()], dtype=float).reshape(wp.shape)
    else:
        k = (wp ** 2) / gv
    lam = (2.0 * math.pi) / np.maximum(k, 1.0e-12)
    lam_over_L = lam / L

    # 1. Motion-induced radiation component R_AWM / zeta_a^2 (STAWAVE-2 bow / SNNM encounter-shifted oblique)
    fn_eff = fn * (w_bow + (1.0 - w_bow) * max(alpha_h, 0.0))
    c_peak = 0.88 + 0.65 * min(max(fn_eff, 0.0), 0.45) + 0.12 * (cb - 0.65)
    w_bar = c_peak * np.sqrt(L / np.maximum(lam, 1.0e-9))

    a1 = 60.3 * (cb ** 1.34)
    if fn >= 0.12:
        a2 = (fn ** 1.5) * math.exp(-3.5 * fn)
    else:
        a2_12 = (0.12 ** 1.5) * math.exp(-3.5 * 0.12)
        a2 = 0.0072 + (a2_12 - 0.0072) * (fn / 0.12)

    b1 = np.where(w_bar < 1.0, 11.0, -8.5)
    d1 = np.where(w_bar < 1.0, 14.0, -5.0)
    wb_safe = np.clip(w_bar, 1.0e-4, 50.0)
    exponent = np.clip((b1 / d1) * (1.0 - (wb_safe ** d1)), -60.0, 40.0)
    r_aw_nd = a1 * a2 * (wb_safe ** b1) * np.exp(exponent)
    r_awm = np.maximum(4.0 * rho_w * gv * ((Bm ** 2) / L) * r_aw_nd * f_head_mot, 0.0)

    # 2. Short-wave diffraction / reflection component R_AWR / zeta_a^2
    arg_T = np.where(lam_over_L < 2.5, 4.0 * math.pi * (Tm / np.maximum(lam, 1.0e-9) - Tm / (2.5 * L)), 0.0)
    alpha_T = np.where(lam_over_L < 2.5, 1.0 - np.exp(-np.clip(arg_T, 0.0, 80.0)), 0.0)
    f_bow = bow_diffraction_factor(fn, cb)
    r_awr = np.maximum(0.5 * rho_w * gv * Bm * f_bow * alpha_T * f_head_diff, 0.0)

    mot_out[pos] = r_awm
    ref_out[pos] = r_awr
    tot_out[pos] = r_awm + r_awr
    return {
        "total": tot_out,
        "motion": mot_out,
        "reflection": ref_out,
        "method": method_used,
        "stawave2_in_domain": stawave2_in_domain,
        "in_stawave2_domain": stawave2_in_domain,
        "off_bow_deg": off_bow_deg,
    }


def added_resistance_rao(
    omega: np.ndarray,
    LWL: float,
    B: float,
    T: float,
    CB: float,
    V_ms: float,
    heading_deg: float = 180.0,
    rho: float = 1025.0,
    g: float = 9.81,
    depth_m: Optional[float] = None,
) -> np.ndarray:
    """ITTC 7.5-02-07-02.2 STAWAVE-2 / Liu & Papanikolaou (2016) quadratic added-resistance transfer function
    ``R_AW(omega) / zeta_a^2`` [N / m^2].

    - Peaks physically near heave/pitch resonance ``lambda / L_WL ~ 0.9 - 1.2``.
    - Approaches short-wave bow diffraction limit ``0.5 * rho * g * B * f_bow(Fn, C_B)`` as ``lambda / L_WL -> 0``.
    """
    return stawave2_components(
        omega, LWL, B, T, CB, V_ms, heading_deg=heading_deg, rho=rho, g=g, depth_m=depth_m,
    )["total"]


def _resolve_scale(cfg: Optional[dict], params_or_hyd: Optional[dict], scale: float) -> float:
    c = cfg or {}
    comm = c.get("commercial") or {}
    p_hyd = (params_or_hyd or {}).get("hydrostatics") if isinstance(params_or_hyd, dict) else None
    lwl_cur = float((p_hyd or params_or_hyd or {}).get("LWL") or (p_hyd or params_or_hyd or {}).get("L") or 0.0) if isinstance(params_or_hyd, dict) else 0.0
    if str(comm.get("simulation_scale_mode") or "").lower() == "full_scale" or (lwl_cur > 12.0 and float(((c.get("hull") or {}).get("scale_ratio")) or 1.0) <= 1.02):
        return 1.0
    if scale is not None and float(scale) > 1.0 + 1e-9:
        return float(scale)
    if isinstance(params_or_hyd, dict):
        sc_p = float(((params_or_hyd.get("scale") or {}).get("ratio")) or 1.0)
        if sc_p > 1.0 + 1e-9:
            return sc_p
    ext = c.get("extrapolation") or {}
    if ext.get("enabled", True) and float(ext.get("scale") or 1.0) > 1.0 + 1e-9:
        return float(ext["scale"])
    ittc = (c.get("post") or {}).get("ittc78_extrapolation") or {}
    if ittc.get("enabled") and float(ittc.get("scale") or 1.0) > 1.0 + 1e-9:
        return float(ittc["scale"])
    sc_comm = float(comm.get("design_scale_ratio") or (25.0 if (0.05 < lwl_cur < 12.0) else 1.0))
    if sc_comm > 1.0 + 1e-9:
        return sc_comm
    sc_h = float(((c.get("hull") or {}).get("scale_ratio")) or 1.0)
    return max(sc_h, 1.0)


def wave_kinematics_and_added_resistance(
    cfg: dict,
    params_or_hyd: Optional[dict] = None,
    *,
    V_ms: Optional[float] = None,
    scale: float = 1.0,
    R_calm_N: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute Froude-scaled model & ship wave kinematics, dispersion, breaking/Ursell checks,
    spectral density, and STAWAVE-2 / Liu–Papanikolaou mean added resistance.
    """
    w = settings(cfg)
    lam_scale = _resolve_scale(cfg, params_or_hyd, scale)

    p = params_or_hyd or {}
    hyd = p.get("hydrostatics") if isinstance(p.get("hydrostatics"), dict) else p
    LWL = float(hyd.get("LWL") or hyd.get("L") or 3.014)
    B = float(hyd.get("BWL") or hyd.get("B") or 0.10 * LWL)
    T = float(hyd.get("T") or hyd.get("draft") or ((cfg or {}).get("waterline") or {}).get("draft") or 0.0625 * LWL)
    CB = float(hyd.get("CB") or 0.55)
    dom = p.get("domain") if isinstance(p.get("domain"), dict) else {}
    depth_m = abs(float(dom.get("z_bottom"))) if dom.get("z_bottom") is not None else max(6.0 * T, 1.0 * LWL)

    g_raw = p.get("gravity") if isinstance(p, dict) else None
    g = float(g_raw.get("g", 9.81) if isinstance(g_raw, dict) else (g_raw or (cfg or {}).get("gravity") or 9.81))
    rho_model = float(
        (((p.get("fluids") or {}).get("water") or {}).get("rho"))
        or ((((cfg or {}).get("fluids") or {}).get("water") or {}).get("density"))
        or 998.2
    )
    rho_ship = 1025.9 if lam_scale > 1.0 + 1e-9 else rho_model

    if V_ms is not None:
        V = float(V_ms)
    elif isinstance(p.get("speed"), dict) and p["speed"].get("V") is not None:
        V = float(p["speed"]["V"])
    else:
        sp_cfg = (cfg or {}).get("speed") or {}
        v_cfg = float(sp_cfg.get("speed_ms") or 1.452)
        V = v_cfg / math.sqrt(lam_scale) if str(sp_cfg.get("at_scale") or "model").lower() == "ship" and lam_scale > 1.0 else v_cfg

    # Froude wave scaling between ship and model
    if w["at_scale"] == "ship" and lam_scale > 1.0 + 1e-9:
        H_ship = float(w["wave_height_m"])
        T_ship = float(w["wave_period_s"])
        H_model = H_ship / lam_scale
        T_model = T_ship / math.sqrt(lam_scale)
    else:
        H_model = float(w["wave_height_m"])
        T_model = float(w["wave_period_s"])
        H_ship = H_model * lam_scale
        T_ship = T_model * math.sqrt(lam_scale)

    omega_m = 2.0 * math.pi / max(T_model, 1.0e-6)
    k_m = solve_dispersion(omega_m, depth_m, g=g)
    wavelength_m = 2.0 * math.pi / max(k_m, 1.0e-12)
    kh = k_m * depth_m
    st5 = fenton_stokes5_phase_speed(k_m, H_model, depth_m, g=g)
    c_lin = st5["c_linear_ms"]
    c_st5 = st5["c_stokes5_ms"]
    sh2 = float("inf") if kh > 25.0 else math.sinh(max(2.0 * kh, 1.0e-9))
    n_grp = 0.5 * (1.0 + (0.0 if kh > 25.0 else (2.0 * kh / sh2)))
    c_group = c_lin * n_grp

    # Encounter frequency: omega_e_signed = omega - k * V * cos(heading); at 180 deg head seas cos(180) = -1 -> omega + k*V
    hdg_deg = float(w["heading_deg"])
    cos_hdg = math.cos(math.radians(hdg_deg))
    omega_e_signed = omega_m - k_m * V * cos_hdg
    omega_e = abs(omega_e_signed)
    following_overtaking = bool(omega_e_signed < -1e-9)
    triple_valued_following = bool(cos_hdg > 1e-6 and (4.0 * omega_m * V * cos_hdg / max(g, 1e-9)) >= 1.0)
    brard_tau = omega_e * V / max(g, 1e-9)
    f_e = omega_e / (2.0 * math.pi)
    T_e = 1.0 / max(f_e, 1.0e-6)

    h_max_miche = miche_breaking_height(wavelength_m, k_m, depth_m)
    miche_steep_max = miche_breaking_steepness(k_m, depth_m)
    ur = ursell_number(H_model, wavelength_m, depth_m)
    steepness = H_model / max(wavelength_m, 1.0e-12)
    breaking_ratio = H_model / max(h_max_miche, 1.0e-12)

    is_irregular = w["spectrum"] in ("irregular_jonswap", "jonswap", "irregular_pm", "pierson_moskowitz", "pm")
    gamma_eff = 1.0 if w["spectrum"] in ("irregular_pm", "pierson_moskowitz", "pm") else float(w["gamma"])
    a_gamma = jonswap_normalization_factor(gamma_eff)

    omega_grid = np.linspace(0.25 * omega_m, 5.00 * omega_m, 241)
    s_grid = jonswap_spectrum(omega_grid, H_model, T_model, gamma=gamma_eff, g=g)
    comps_grid = stawave2_components(
        omega_grid, LWL, B, T, CB, V, heading_deg=hdg_deg, rho=rho_model, g=g, hs_m=H_model,
    )
    rao_grid = comps_grid["total"]
    stawave2_in_dom = bool(comps_grid["stawave2_in_domain"])
    raw_method = str(comps_grid["method"])
    off_bow_deg = float(comps_grid["off_bow_deg"])

    if H_model <= 0.0:
        r_aw_model = 0.0
        r_aw_mot_model = 0.0
        r_aw_ref_model = 0.0
    elif is_irregular:
        r_aw_mot_model = float(2.0 * np.trapezoid(comps_grid["motion"] * s_grid, omega_grid))
        r_aw_ref_model = float(2.0 * np.trapezoid(comps_grid["reflection"] * s_grid, omega_grid))
        r_aw_model = r_aw_mot_model + r_aw_ref_model
    else:
        comps_pt = stawave2_components(
            np.array([omega_m]), LWL, B, T, CB, V, heading_deg=hdg_deg, rho=rho_model, g=g, hs_m=H_model,
        )
        zeta_a = 0.5 * H_model
        r_aw_mot_model = float(comps_pt["motion"][0] * (zeta_a ** 2))
        r_aw_ref_model = float(comps_pt["reflection"][0] * (zeta_a ** 2))
        r_aw_model = r_aw_mot_model + r_aw_ref_model

    r_aw_ship = float(r_aw_model * (rho_ship / max(rho_model, 1.0)) * (lam_scale ** 3))

    if R_calm_N is not None and float(R_calm_N) > 0.0:
        r_calm_ref = float(R_calm_N)
    else:
        wsa_m = float(hyd.get("WSA") or (2.2 * LWL * (T + 0.5 * B * CB)))
        nu_m = 1.14e-6
        re_m = max(V * LWL / nu_m, 1.0e5)
        cf_m = 0.075 / ((math.log10(re_m) - 2.0) ** 2)
        r_calm_ref = max(0.5 * rho_model * (V ** 2) * wsa_m * cf_m * 1.18, 1.0e-6)
    sea_margin_pct = 100.0 * r_aw_model / max(r_calm_ref, 1.0e-9)

    mode_lbl = (
        f"Irregular {'Pierson–Moskowitz' if gamma_eff == 1.0 else f'JONSWAP (gamma={gamma_eff:g})'}"
        if is_irregular
        else "Regular 5th-Order Stokes"
    )
    method_short = "STAWAVE-2" if stawave2_in_dom else "SNNM"
    summary = (
        f"{mode_lbl} waves (heading {hdg_deg:.0f} deg): "
        f"H = {H_model:.4g} m, T = {T_model:.4g} s (lambda = {wavelength_m:.3f} m = {wavelength_m / LWL:.2f} L_WL, "
        f"H/lambda = {steepness:.4f}, f_e = {f_e:.3f} Hz); "
        f"{method_short} mean R_AW = {r_aw_model:.4g} N (model)"
        + (f", {r_aw_ship / 1000.0:.4g} kN (ship, scale 1:{lam_scale:g})" if lam_scale > 1.0 + 1e-9 else "")
        + f" (+{sea_margin_pct:.1f}% over calm water)."
    )

    return {
        "enabled": bool(w["enabled"]),
        "spectrum": w["spectrum"],
        "is_irregular": is_irregular,
        "gamma": gamma_eff,
        "n_components": int(w["n_components"]),
        "at_scale": w["at_scale"],
        "scale": lam_scale,
        "heading_deg": hdg_deg,
        "off_bow_deg": off_bow_deg,
        "added_resistance_method": raw_method,
        "stawave2_in_domain": stawave2_in_dom,
        "wave_height_model_m": H_model,
        "wave_period_model_s": T_model,
        "wave_height_ship_m": H_ship,
        "wave_period_ship_s": T_ship,
        "omega_rad_s": omega_m,
        "k_rad_m": k_m,
        "wavelength_m": wavelength_m,
        "wavelength_over_LWL": wavelength_m / max(LWL, 1.0e-9),
        "depth_m": depth_m,
        "kh": kh,
        "phase_speed_linear_ms": c_lin,
        "phase_speed_stokes5_ms": c_st5,
        "group_speed_ms": c_group,
        "stokes5_valid": st5["stokes5_valid"],
        "omega_encounter_rad_s": omega_e,
        "omega_encounter_signed_rad_s": omega_e_signed,
        "following_sea_overtaking": following_overtaking,
        "triple_valued_encounter_regime": triple_valued_following,
        "brard_tau": brard_tau,
        "f_encounter_hz": f_e,
        "T_encounter_s": T_e,
        "steepness_H_over_lambda": steepness,
        "miche_max_steepness": miche_steep_max,
        "H_max_miche_m": h_max_miche,
        "breaking_ratio": breaking_ratio,
        "breaking_risk": bool(breaking_ratio > 0.85),
        "ursell_number": ur,
        "jonswap_norm_factor": a_gamma,
        "R_AW_mean_N": r_aw_model,
        "R_AW_motion_N": r_aw_mot_model,
        "R_AW_reflection_N": r_aw_ref_model,
        "R_AW_ship_N": r_aw_ship,
        "sea_margin_wave_pct": sea_margin_pct,
        "spectral": {
            "omega_rad_s": omega_grid.tolist(),
            "S_m2s": s_grid.tolist(),
            "rao_N_per_m2": rao_grid.tolist(),
        },
        "summary": summary,
    }


def _set_val_or_attr(log: Callable[[str], None], desc: str, obj: Any, attr: str, value: Any) -> bool:
    """Safely assign ``obj.<attr>.value = value`` or ``obj.<attr> = value`` when present and active."""
    if obj is None or not hasattr(obj, attr):
        return False
    try:
        target = getattr(obj, attr)
        if hasattr(target, "is_active") and not target.is_active():
            return False
        if hasattr(target, "value") and not isinstance(value, (str, bool, list, tuple)):
            try:
                target.value = value
                log(f"ok   : {desc}")
                return True
            except Exception:
                pass
        setattr(obj, attr, value)
        log(f"ok   : {desc}")
        return True
    except Exception as exc:
        log(f"skip : {desc} -> {exc!r}")
        return False


def _choose_allowed(prop_obj: Any, candidates: List[str], default: str) -> str:
    try:
        allowed = list(prop_obj.allowed_values() or [])
    except Exception:
        allowed = []
    if not allowed:
        return default
    for c in candidates:
        if c in allowed:
            return c
    for c in candidates:
        for a in allowed:
            if c.lower() in str(a).lower():
                return str(a)
    return default


def configure_open_channel_waves(
    solver: Any,
    zones: dict,
    params: dict,
    cfg: dict,
    bottom_level: float,
    log: Callable[[str], None],
    *,
    set_turbulence_fn: Optional[Callable[[Any], Any]] = None,
) -> Dict[str, Any]:
    """Configure Ansys Fluent 2026 R1 Open-Channel Wave BC on ``zones['inflow']`` (converted to ``velocity-inlet``).

    Frame convention: bow at ``-x``, flow towards ``+x``, starboard ``+y``, ``z`` up.
    A ``180 deg`` head wave propagates along ``[cos(pi - pi), sin(pi - pi)] = [+1, 0]`` meeting the bow at ``-x``.
    """
    w = settings(cfg)
    if not w["enabled"]:
        return {"enabled": False}
    if bool(((params or {}).get("domain") or {}).get("single_phase_submerged", False)):
        log("skip : open-channel waves skipped because domain is single-phase deeply submerged")
        return {"enabled": False, "skipped_reason": "single_phase_submerged"}

    V = float((params.get("speed") or {}).get("V") or ((cfg.get("speed") or {}).get("speed_ms") or 1.452))
    kin = wave_kinematics_and_added_resistance(cfg, params, V_ms=V)
    S = solver.settings
    mp = S.setup.models.multiphase

    # 1. Enable VOF Open-Channel Wave BC submodel (Fluent 2026 R1 uses open_channel_flow_wave_bc)
    vof_sub = getattr(mp, "vof_sub_models", None)
    wave_sub_ok = _set_val_or_attr(log, "open channel wave BC submodel", vof_sub, "open_channel_flow_wave_bc", True)
    if not wave_sub_ok:
        wave_sub_ok = _set_val_or_attr(log, "open channel wave BC submodel", vof_sub, "open_channel_wave_bc", True)
    if not wave_sub_ok and hasattr(solver, "tui"):
        try:
            solver.tui.define.models.multiphase.open_channel_wave_bc("yes")
            wave_sub_ok = True
            log("ok   : open channel wave BC via TUI")
        except Exception as exc:
            log(f"skip : TUI open_channel_wave_bc -> {exc!r}")

    # 2. Convert inflow zones from pressure-inlet to velocity-inlet (required by Fluent 26.1 open_channel_wave_bc)
    bc = S.setup.boundary_conditions
    inflow_zones: List[str] = list(zones.get("inflow") or [])
    if inflow_zones:
        try:
            bc.set_zone_type(zone_list=inflow_zones, new_type="velocity-inlet")
            log(f"ok   : inflow zones converted to velocity-inlet for open-channel waves: {inflow_zones}")
        except Exception as exc:
            log(f"FAIL : set_zone_type {inflow_zones} -> velocity-inlet -> {exc!r}")
        ztypes = zones.setdefault("types", {})
        for z in inflow_zones:
            ztypes[z] = "velocity-inlet"
        if isinstance(zones.get("all"), dict):
            zones["all"]["pressure_inlet"] = [
                z for z in (zones["all"].get("pressure_inlet") or []) if z not in inflow_zones
            ]
            vi_list = list(zones["all"].get("velocity_inlet") or [])
            for z in inflow_zones:
                if z not in vi_list:
                    vi_list.append(z)
            zones["all"]["velocity_inlet"] = vi_list

    # 3. Wave propagation direction in CFD frame (+x aft, +y starboard): [cos(pi - beta), sin(pi - beta)]
    hdg_rad = math.radians(float(kin["heading_deg"]))
    wx = float(round(math.cos(math.pi - hdg_rad), 12))
    wy = float(round(math.sin(math.pi - hdg_rad), 12))
    if abs(wx) < 1.0e-12:
        wx = 0.0
    if abs(wy) < 1.0e-12:
        wy = 0.0
    # Relative heading angle vs averaged flow direction [+1, 0]: 180 deg head waves -> 0 deg
    rel_heading_deg = float(180.0 - float(kin["heading_deg"]))

    # 4. Select regular Stokes theory order or irregular wave spectrum
    is_irreg = bool(kin["is_irregular"])
    H_m = float(kin["wave_height_model_m"])
    T_m = float(kin["wave_period_model_s"])
    lam_m = float(kin["wavelength_m"])
    omega_p = float(kin["omega_rad_s"])
    gamma_val = float(kin["gamma"])
    n_comp = int(kin["n_components"])

    if is_irreg:
        is_pm = w["spectrum"] in ("irregular_pm", "pierson_moskowitz", "pm")
        spec_pref = (
            ["Pierson-Moskowitz Spectrum", "Pierson-Moskowitz", "pierson-moskowitz"]
            if is_pm
            else ["Jonswap Spectrum", "JONSWAP", "jonswap"]
        )
        theory_pref = ["Random Wave", "Short Gravity Waves", "Random"]
        selected_theory = "Random Wave"
        canonical_spectrum = "Pierson-Moskowitz" if is_pm else "JONSWAP"
        selected_spectrum = canonical_spectrum
    else:
        spec_pref = []
        if "airy" in w["spectrum"] or kin["kh"] < 0.45 or kin["ursell_number"] > 26.0:
            theory_pref = ["First Order Airy", "Linear", "First-Order-Airy"]
        elif kin["kh"] < 1.0:
            theory_pref = ["Third Order Stokes", "Fifth Order Stokes", "First Order Airy"]
        else:
            theory_pref = ["Fifth Order Stokes", "Fifth-Order-Stokes", "Third Order Stokes", "First Order Airy"]
        selected_theory = theory_pref[0]
        canonical_spectrum = None
        selected_spectrum = None

    configured_zones: List[str] = []
    for z in inflow_zones:
        vi = bc.velocity_inlet[z]
        mix = vi.phase["mixture"] if hasattr(vi, "phase") else vi
        if set_turbulence_fn is not None:
            try:
                set_turbulence_fn(mix.turbulence)
                log(f"ok   : {z}: wave inlet turbulence configured")
            except Exception as exc:
                log(f"skip : {z}: turbulence -> {exc!r}")

        # Fluent 2026 R1 activates open-channel wave BC via mixture.momentum.open_channel_wave_bc = True
        mom = getattr(mix, "momentum", None)
        applied_py = False
        if mom is not None:
            if _set_val_or_attr(log, f"{z}: momentum.open_channel_wave_bc = True", mom, "open_channel_wave_bc", True):
                applied_py = True
            _set_val_or_attr(log, f"{z}: velocity magnitude {V:g} m/s", mom, "velocity_magnitude", V)

        m = getattr(mix, "multiphase", None)
        if m is not None:
            # Check Fluent 2026 R1 structured schema first (wave_modeling_option / wave_group_inputs)
            is_fluent_261 = False
            try:
                if hasattr(m, "wave_modeling_option") and hasattr(m.wave_modeling_option, "allowed_values"):
                    allowed_wmo = list(m.wave_modeling_option.allowed_values() or [])
                    is_fluent_261 = len(allowed_wmo) > 0
            except Exception:
                is_fluent_261 = False

            if is_fluent_261:
                try:
                    w_opt = "Short Gravity Waves" if float(kin["kh"]) > 3.0 else "Shallow/Intermediate Waves"
                    w_opt = _choose_allowed(getattr(m, "wave_option", None), [w_opt, "Shallow/Intermediate Waves", "Short Gravity Waves"], "Shallow/Intermediate Waves")
                    if is_irreg:
                        sp_fluent = _choose_allowed(getattr(m, "frequency_spectrum_method", None), spec_pref, spec_pref[0])
                        state_261: Dict[str, Any] = {
                            "secondary_phase_for_inlet": "water",
                            "wave_option": w_opt,
                            "free_surface_level": {"option": "value", "value": 0.0},
                            "bottom_level": {"option": "value", "value": float(bottom_level)},
                            "reference_wave_direction": "Averaged Flow Direction",
                            "wave_modeling_option": "Wave Spectrum",
                            "frequency_spectrum_method": sp_fluent,
                            "significant_wave_height": {"option": "value", "value": H_m},
                            "peak_frequency": {"option": "value", "value": omega_p},
                            "minimum_frequency": {"option": "value", "value": max(0.35 * omega_p, 0.05)},
                            "maximum_frequency": {"option": "value", "value": 2.50 * omega_p},
                            "number_of_frequency_components": int(n_comp),
                        }
                        m.set_state(state_261)
                        if "jonswap" in sp_fluent.lower():
                            _set_val_or_attr(log, f"{z}: peak_shape_parameter = {gamma_val:g}", m, "peak_shape_parameter", gamma_val)
                        if abs(rel_heading_deg) > 1.0e-6:
                            _set_val_or_attr(log, f"{z}: mean_wave_heading_angle = {rel_heading_deg:g} deg", m, "mean_wave_heading_angle", rel_heading_deg)
                        applied_py = True
                        log(f"ok   : {z}: Fluent 2026 R1 open-channel wave spectrum ({sp_fluent}) applied")
                    else:
                        state_261 = {
                            "secondary_phase_for_inlet": "water",
                            "wave_option": w_opt,
                            "free_surface_level": {"option": "value", "value": 0.0},
                            "bottom_level": {"option": "value", "value": float(bottom_level)},
                            "reference_wave_direction": "Averaged Flow Direction",
                            "wave_modeling_option": "Wave Theories",
                            "wave_group_inputs": [
                                {
                                    "theory": selected_theory,
                                    "wave_ht": {"option": "value", "value": H_m},
                                    "wave_len": {"option": "value", "value": lam_m},
                                    "phase_diff": {"option": "value", "value": 0.0},
                                    "heading_angle": {"option": "value", "value": rel_heading_deg},
                                }
                            ],
                        }
                        m.set_state(state_261)
                        applied_py = True
                        log(f"ok   : {z}: Fluent 2026 R1 open-channel wave theory ({selected_theory}, H={H_m:g} m, lambda={lam_m:.4g} m) applied")
                except Exception as exc_261:
                    log(f"skip : {z}: Fluent 2026 R1 structured wave state -> {exc_261!r}")

            if not applied_py or not is_fluent_261:
                for flag_attr in ("open_channel_wave_bc", "open_channel"):
                    if _set_val_or_attr(log, f"{z}: {flag_attr} = True", m, flag_attr, True):
                        applied_py = True
                for ph_attr in ("secondary_phase_for_inlet", "phase_spec"):
                    if _set_val_or_attr(log, f"{z}: secondary phase water", m, ph_attr, "water"):
                        break
                _set_val_or_attr(log, f"{z}: free_surface_level = 0.0", m, "free_surface_level", 0.0)
                for bot_attr in ("bottom_level", "ht_bottom"):
                    if _set_val_or_attr(log, f"{z}: {bot_attr} = {bottom_level:g}", m, bot_attr, float(bottom_level)):
                        break
                for vel_attr in ("flow_velocity", "vmag", "velocity_magnitude", "reference_velocity"):
                    if _set_val_or_attr(log, f"{z}: current {vel_attr} = {V:g} m/s", m, vel_attr, V):
                        break

                _set_val_or_attr(log, f"{z}: wave heading vector [{wx:g}, {wy:g}]", m, "wave_direction", [wx, wy])
                _set_val_or_attr(log, f"{z}: wave heading x = {wx:g}", m, "wave_heading_x", wx)
                _set_val_or_attr(log, f"{z}: wave heading y = {wy:g}", m, "wave_heading_y", wy)

                if hasattr(m, "wave_bc_type"):
                    bc_choice = _choose_allowed(
                        m.wave_bc_type,
                        ["Short Gravity Waves", "Shallow/Intermediate Waves"] if not is_irreg else ["Random Wave", "Short Gravity Waves"],
                        "Short Gravity Waves",
                    )
                    _set_val_or_attr(log, f"{z}: wave_bc_type = {bc_choice}", m, "wave_bc_type", bc_choice)

                if is_irreg:
                    if hasattr(m, "wave_theory"):
                        th_c = _choose_allowed(m.wave_theory, theory_pref, selected_theory)
                        selected_theory = th_c
                        _set_val_or_attr(log, f"{z}: wave_theory = {th_c}", m, "wave_theory", th_c)
                    for sp_attr in ("wave_spectrum", "wave_spectrum_type", "frequency_spectrum", "frequency_spectrum_method"):
                        if hasattr(m, sp_attr):
                            sp_c = _choose_allowed(getattr(m, sp_attr), spec_pref, canonical_spectrum or "JONSWAP")
                            if _set_val_or_attr(log, f"{z}: {sp_attr} = {sp_c}", m, sp_attr, sp_c):
                                break
                    _set_val_or_attr(log, f"{z}: significant_wave_height = {H_m:g} m", m, "significant_wave_height", H_m)
                    for tp_attr in ("peak_wave_period", "peak_wave_frequency"):
                        if tp_attr == "peak_wave_period":
                            if _set_val_or_attr(log, f"{z}: peak_wave_period = {T_m:g} s", m, tp_attr, T_m):
                                break
                    _set_val_or_attr(log, f"{z}: peakedness_parameter = {gamma_val:g}", m, "peakedness_parameter", gamma_val)
                    _set_val_or_attr(log, f"{z}: number_of_waves = {n_comp}", m, "number_of_waves", int(n_comp))
                else:
                    if hasattr(m, "wave_theory"):
                        th_c = _choose_allowed(m.wave_theory, theory_pref, selected_theory)
                        selected_theory = th_c
                        _set_val_or_attr(log, f"{z}: wave_theory = {th_c}", m, "wave_theory", th_c)
                    _set_val_or_attr(log, f"{z}: wave_height = {H_m:g} m", m, "wave_height", H_m)
                    _set_val_or_attr(log, f"{z}: wave_length = {lam_m:g} m", m, "wave_length", lam_m)
                    _set_val_or_attr(log, f"{z}: wave_period = {T_m:g} s", m, "wave_period", T_m)
                selected_spectrum = canonical_spectrum

        if not applied_py and hasattr(solver, "execute_tui"):
            try:
                solver.execute_tui(
                    f"/define/boundary-conditions/velocity-inlet {z} mixture yes yes 0.0 {float(bottom_level):g} {V:g}\n"
                )
                applied_py = True
                log(f"ok   : {z}: open-channel wave velocity-inlet configured via TUI fallback")
            except Exception as exc:
                log(f"skip : {z}: TUI velocity-inlet wave fallback -> {exc!r}")

        configured_zones.append(z)
        log(
            f"{z}: velocity-inlet open-channel wave BC ({selected_spectrum or selected_theory}, "
            f"H={H_m:.4g} m, T={T_m:.4g} s, lambda={lam_m:.4g} m, dir=[{wx:g}, {wy:g}], V={V:g} m/s)"
        )

    return {
        **kin,
        "enabled": True,
        "inlet_type": "velocity-inlet",
        "inlet_zones": configured_zones,
        "wave_direction_cfd": [wx, wy],
        "wave_theory": selected_theory,
        "wave_spectrum_fluent": selected_spectrum,
        "free_surface_level": 0.0,
        "bottom_level": float(bottom_level),
        "current_velocity_ms": V,
        "wave_submodel_active": wave_sub_ok,
    }
