"""Model/ship scaling, resistance and power estimates, and optional propeller comparisons.

Historical JSON keys remain available to existing clients. No operational CII,
statutory rating or measured peer population is inferred from design data.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np

from hullres import naval_arch as na

if TYPE_CHECKING:
    from .session import StudioSession


VESSEL_ARCHETYPES: Dict[str, Dict[str, Any]] = {
    "bulk_tanker": {
        "id": "bulk_tanker",
        "label": "Bulk Carrier / Tanker",
        "cadm_good": 520.0,
        "eedi_a": 961.79,
        "eedi_c": 0.477,
        "phase_red_pct": 20.0,
        "dwt_disp_ratio": 0.82,
        "cii_a": 4745.0,
        "cii_c": 0.622,
    },
    "container_cargo": {
        "id": "container_cargo",
        "label": "Container / General Cargo",
        "cadm_good": 430.0,
        "eedi_a": 174.22,
        "eedi_c": 0.201,
        "phase_red_pct": 25.0,
        "dwt_disp_ratio": 0.72,
        "cii_a": 1984.0,
        "cii_c": 0.489,
    },
    "offshore_workboat": {
        "id": "offshore_workboat",
        "label": "Offshore / Tug / Workboat",
        "cadm_good": 240.0,
        "eedi_a": 107.48,
        "eedi_c": 0.216,
        "phase_red_pct": 20.0,
        "dwt_disp_ratio": 0.58,
        "cii_a": 1350.0,
        "cii_c": 0.420,
    },
    "fast_patrol_ferry": {
        "id": "fast_patrol_ferry",
        "label": "Fast Patrol / RoPax / Ferry",
        "cadm_good": 210.0,
        "eedi_a": 225.0,
        "eedi_c": 0.240,
        "phase_red_pct": 20.0,
        "dwt_disp_ratio": 0.45,
        "cii_a": 1620.0,
        "cii_c": 0.390,
    },
    "research_coastal": {
        "id": "research_coastal",
        "label": "Research / Coastal / Fine Vessel",
        "cadm_good": 285.0,
        "eedi_a": 140.0,
        "eedi_c": 0.215,
        "phase_red_pct": 20.0,
        "dwt_disp_ratio": 0.62,
        "cii_a": 1480.0,
        "cii_c": 0.440,
    },
    "naval_combatant": {
        "id": "naval_combatant",
        "label": "Naval Surface Combatant / Frigate",
        "cadm_good": 265.0,
        "eedi_a": 285.0,
        "eedi_c": 0.230,
        "phase_red_pct": 15.0,
        "dwt_disp_ratio": 0.42,
        "cii_a": 2450.0,
        "cii_c": 0.380,
    },
}


VESSEL_CLASS_ALIASES: Dict[str, str] = {
    "general_cargo": "container_cargo",
    "cargo": "container_cargo",
    "container": "container_cargo",
    "container_ship": "container_cargo",
    "tanker": "bulk_tanker",
    "bulk": "bulk_tanker",
    "bulk_carrier": "bulk_tanker",
    "offshore": "offshore_workboat",
    "tug": "offshore_workboat",
    "workboat": "offshore_workboat",
    "naval_patrol": "naval_combatant",
    "naval": "naval_combatant",
    "destroyer": "naval_combatant",
    "frigate": "naval_combatant",
    "osv": "offshore_workboat",
    "patrol": "fast_patrol_ferry",
    "combatant": "naval_combatant",
    "ferry": "fast_patrol_ferry",
    "ropax": "fast_patrol_ferry",
    "research": "research_coastal",
    "coastal": "research_coastal",
    "coaster": "research_coastal",
}


def _finite_float(val: Any, default: float) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _optional(value: Any) -> Optional[float]:
    number = _finite_float(value, math.nan)
    return number if math.isfinite(number) else None


def _rounded(value, digits):
    return round(value, digits) if value is not None else None


def _initial_stability(cfg, hyd, scale):
    """Use the active model's actual KG including negative GM and incomplete loading."""
    from hullres import stability

    inp = stability.inputs(cfg)
    kg = inp.get("kg")
    awp = _optional(getattr(hyd, "AWP", None))
    submerged = bool(getattr(hyd, "submerged", False)) or (awp is not None and awp <= 1e-9)
    reference = _optional(getattr(hyd, "VCB" if submerged else "KMT", None))
    displacement_t = (_optional(getattr(hyd, "DISP", None)) or 0.0) / 1000
    mass = inp.get("loading_mass_t")
    matches = mass is None or math.isclose(mass, displacement_t, rel_tol=0.005)
    fsc = (stability.free_surface_correction(inp, displacement_t)
           if displacement_t > 0 or not inp.get("free_surface_moment_tm") else None)
    gm = (reference - kg - fsc) * scale if None not in (reference, kg, fsc) and matches else None
    return {
        "gm_ship_m": _rounded(gm, 4),
        "kg_ship_m": _rounded(kg * scale if kg is not None else None, 4),
        "free_surface_correction_ship_m": _rounded(fsc * scale if fsc is not None else None, 4),
        "loading_matches_displacement": matches,
        "submerged": submerged,
        "imo_gm_compliant": gm >= 0.15 if gm is not None and not submerged else None,
        "status": ("Resolve loading" if not matches else "Unknown" if gm is None else
                   ("Positive margin" if gm > 0 else "Nonpositive margin") if submerged else
                   "Meets 0.15 m" if gm >= 0.15 else "Below 0.15 m"),
    }


def classify_vessel_archetype(cb: float, fn: float, l_ship_m: float, override: Optional[str] = None) -> Dict[str, Any]:
    if override:
        ov_key = str(override).strip().lower()
        ov_key = VESSEL_CLASS_ALIASES.get(ov_key, ov_key)
        if ov_key in VESSEL_ARCHETYPES:
            return VESSEL_ARCHETYPES[ov_key]
    if cb >= 0.74 and fn <= 0.21:
        return VESSEL_ARCHETYPES["bulk_tanker"]
    if fn >= 0.30:
        return VESSEL_ARCHETYPES["fast_patrol_ferry"]
    if l_ship_m < 55.0 and cb >= 0.55:
        return VESSEL_ARCHETYPES["offshore_workboat"]
    if cb >= 0.56 and l_ship_m >= 55.0:
        return VESSEL_ARCHETYPES["container_cargo"]
    return VESSEL_ARCHETYPES["research_coastal"]


def get_commercial_settings(cfg: Dict[str, Any]) -> Dict[str, Any]:
    c_root = cfg or {}
    blk = dict(c_root.get("commercial") or {})
    prop = c_root.get("propeller_design") or {}
    sea_pct = 100 * _finite_float(prop.get("sea_margin"), 0.15)
    shaft = _finite_float(prop.get("shaft_efficiency"), 0.98)
    sc_cfg = _finite_float(c_root.get("scale_ratio") or ((c_root.get("hull") or {}).get("scale_ratio")), 1.0)
    ext_cfg = c_root.get("extrapolation") or {}
    ext_en = bool(ext_cfg.get("enabled", True))
    ext_sc = _finite_float(ext_cfg.get("scale"), 1.0) if ext_en else 1.0
    default_mode = "full_scale" if (sc_cfg <= 1.02 and not ext_en) else "model"
    raw_mode = str(blk.get("simulation_scale_mode") or default_mode).strip().lower()
    sim_mode = "full_scale" if raw_mode == "full_scale" else "model"
    default_lam = max(sc_cfg, ext_sc, 25.0 if sim_mode == "model" and max(sc_cfg, ext_sc) <= 1.02 else 1.0)
    return {
        "vessel_class": str(blk.get("vessel_class") or "auto"),
        "sfoc_g_kwh": float(np.clip(_finite_float(blk.get("sfoc_g_kwh"), 185.0), 110.0, 400.0)),
        "sea_margin_pct": float(np.clip(_finite_float(blk.get("sea_margin_pct"), sea_pct), 0.0, 60.0)),
        "shaft_efficiency": shaft if 0 < shaft <= 1 else 0.98,
        "sea_days_per_year": float(np.clip(_finite_float(blk.get("sea_days_per_year"), 250.0), 1.0, 365.25)),
        "co2_factor_t_per_t_fuel": float(np.clip(_finite_float(blk.get("co2_factor_t_per_t_fuel"), 3.114), 0.0, 5.0)),  # IMO MDO/VLSFO C_F
        "cad_drawn_at": str(blk.get("cad_drawn_at") or "auto"),  # "auto" | "model" | "ship"
        "simulation_scale_mode": sim_mode,
        "design_scale_ratio": max(_finite_float(blk.get("design_scale_ratio"), default_lam), 1.0),
    }


def _is_cad_solid_hull(p: Any) -> bool:
    hp = getattr(getattr(p, "hull", None), "path", None)
    s = str(hp or ((p.cfg.get("hull") or {}).get("file")) or "").lower()
    return s.endswith((".step", ".stp", ".iges", ".igs", ".brep"))


def detect_cad_native_scale(session: "StudioSession") -> Dict[str, Any]:
    """Detect native unscaled CAD hull length L_raw [m] before scale-regime factor."""
    from pathlib import Path

    p = session.prj
    hull_cfg = p.cfg.get("hull") or {}
    comm_blk = p.cfg.setdefault("commercial", {})
    is_step = _is_cad_solid_hull(p)
    scale_key = "cad_units_scale" if is_step else "units_scale"
    u_cur = max(_finite_float(hull_cfg.get(scale_key), 1.0), 1e-9)
    lam_cur = max(_finite_float(getattr(p, "scale_ratio", 1.0), 1.0), 1.0)

    # Reset cached native hull metadata whenever the underlying hull file changes,
    # while preserving archived base_scale_factor across .amsproj directory relocations of the same hull file!
    hp_id = str(getattr(getattr(p, "hull", None), "path", None) or hull_cfg.get("file") or "")
    old_id = str(comm_blk.get("_cached_hull_id") or "")
    same_basename = bool(hp_id and old_id and Path(hp_id).name.lower() == Path(old_id).name.lower())
    has_saved_meta = (
        _finite_float(comm_blk.get("base_scale_factor"), 0.0) > 1e-9
        and _finite_float(comm_blk.get("native_hull_length_m"), 0.0) > 1e-6
    )
    if old_id != hp_id:
        comm_blk["_cached_hull_id"] = hp_id
        if not (same_basename and has_saved_meta):
            comm_blk["base_scale_factor"] = u_cur
            comm_blk["native_hull_length_m"] = max(_finite_float(p.L, 3.0) * lam_cur, 1e-6)

    base_s = max(_finite_float(comm_blk.get("base_scale_factor"), u_cur), 1e-9)
    l_native = _finite_float(
        comm_blk.get("native_hull_length_m"),
        max(_finite_float(p.L, 3.0) * lam_cur, 1e-6) * (base_s / u_cur),
    )
    comm = get_commercial_settings(p.cfg)
    pref = comm["cad_drawn_at"]
    if pref in ("model", "ship"):
        cad_origin = pref
    else:
        cad_origin = "model" if l_native <= 12.0 else "ship"
    return {
        "l_native_m": round(l_native, 4),
        "is_step_cad": is_step,
        "scale_key": scale_key,
        "base_scale_factor": base_s,
        "cad_origin": cad_origin,
    }


def _scale_project_geometry_dependents_in_place(p: Any, s_fac: float) -> None:
    """Scale dimensional waterline, CG, propeller, custom BOIs, and model-scale sweep speeds by ``s_fac``
    when CAD unit scaling ``units_scale`` / ``cad_units_scale`` is changed directly (model-origin CAD).
    """
    if abs(s_fac - 1.0) <= 1e-6:
        return
    wl = p.cfg.setdefault("waterline", {})
    if p.hull is not None:
        wl["draft"] = float(p.draft) * s_fac
        wl["waterline_z"] = None
        wl["volume_m3"] = None
        wl["displacement_t"] = None
    for sec, keys in (
        (wl, ("draft_ap", "draft_fp", "lpp")),
        (p.cfg.setdefault("stability", {}), ("lcg", "kg", "tcg", "tow_height")),
        (p.cfg.setdefault("propeller", {}), ("x", "y", "z", "diameter", "hub_diameter")),
    ):
        for k in keys:
            if sec.get(k) is not None:
                sec[k] = round(float(sec[k]) * s_fac, 6)
    st = p.cfg["stability"]
    if st.get("free_surface_moment_tm") is not None:
        st["free_surface_moment_tm"] *= s_fac ** 4
    for row in st.get("loading_items") or []:
        for key, exponent in (("mass_t", 3), ("kg_m", 1), ("lcg_m", 1), ("tcg_m", 1), ("free_surface_moment_tm", 4)):
            if key in row:
                row[key] = float(row[key]) * s_fac ** exponent
    sw = p.cfg.setdefault("sweep", {})
    if str(sw.get("unit", "m/s")).lower() in ("m/s", "ms", "kn", "knots"):
        sq = math.sqrt(max(s_fac, 1e-9))
        for k in ("speed_min", "speed_max"):
            if sw.get(k) is not None:
                sw[k] = round(float(sw[k]) * sq, 5)
        if sw.get("speeds"):
            sw["speeds"] = [round(float(v) * sq, 5) for v in sw["speeds"]]
    for b in p.bois:
        if not getattr(b, "auto", False):
            if getattr(b, "center", None) is not None:
                b.center = [float(c) * s_fac for c in b.center]
            if getattr(b, "size", None) is not None:
                b.size = [float(c) * s_fac for c in b.size]
            if getattr(b, "size_mesh", None) is not None:
                b.size_mesh = max(1e-4, float(b.size_mesh) * s_fac)
            if getattr(b, "radius", None) is not None:
                b.radius = max(1e-4, float(b.radius) * s_fac)
            if getattr(b, "height", None) is not None:
                b.height = max(1e-4, float(b.height) * s_fac)
            if getattr(b, "apex", None) is not None:
                b.apex = [float(c) * s_fac for c in b.apex]
            if getattr(b, "length", None) is not None:
                b.length = max(1e-3, float(b.length) * s_fac)
            if getattr(b, "z_range", None) is not None:
                b.z_range = [float(c) * s_fac for c in b.z_range]


def apply_simulation_scale_regime(
    session: "StudioSession",
    *,
    mode: str,
    design_scale_ratio: Optional[float] = None,
    cad_drawn_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Switch cleanly between ``model`` (Tow-Tank Model CFD + ITTC-78 Ship Extrapolation) and
    ``full_scale`` (1:1 Full-Scale Sea-Trial Ship CFD), automatically adapting CAD geometry scaling,
    Froude-matched speed, draft, stability CG, waves, water properties, y+ target, BOIs, and 3D propulsor sizing!
    """
    p = session.prj
    comm_blk = p.cfg.setdefault("commercial", {})
    hull_cfg = p.cfg.setdefault("hull", {})
    nat0 = detect_cad_native_scale(session)

    # Capture pre-transition active CFD wave height/period so non-WMO waves stay strictly Froude-similar
    wblk = p.cfg.get("waves")
    old_comm = get_commercial_settings(p.cfg)
    old_is_full = (old_comm["simulation_scale_mode"] == "full_scale") or (
        float(p.scale_ratio or 1.0) <= 1.02 and float(p.L or 3.0) > 12.0
    )
    old_ext = p.cfg.get("extrapolation") or {}
    old_ext_lam = _finite_float(old_ext.get("scale"), 1.0) if old_ext.get("enabled", True) else 1.0
    old_lam_wave = 1.0 if old_is_full else max(float(p.scale_ratio or 1.0), old_ext_lam, float(old_comm["design_scale_ratio"]), 1.0)
    w_cfd_old_h: Optional[float] = None
    w_cfd_old_t: Optional[float] = None
    if isinstance(wblk, dict) and not str(wblk.get("preset_id") or "custom").lower().startswith("ss"):
        wh_raw = _finite_float(wblk.get("wave_height_m"), 0.06)
        wt_raw = _finite_float(wblk.get("wave_period_s"), 1.25)
        if str(wblk.get("at_scale") or "model").lower() == "ship" and old_lam_wave > 1.01:
            w_cfd_old_h = wh_raw / old_lam_wave
            w_cfd_old_t = wt_raw / math.sqrt(old_lam_wave)
        else:
            w_cfd_old_h = wh_raw
            w_cfd_old_t = wt_raw

    if cad_drawn_at in ("auto", "model", "ship"):
        comm_blk["cad_drawn_at"] = cad_drawn_at
        nat0 = detect_cad_native_scale(session)

    cur_lam = _finite_float(comm_blk.get("design_scale_ratio"), p.scale_ratio if p.scale_ratio > 1.05 else 25.0)
    if design_scale_ratio is not None and _finite_float(design_scale_ratio, 0.0) >= 1.0:
        cur_lam = max(_finite_float(design_scale_ratio, 1.0), 1.0)
    if mode == "model" and cur_lam <= 1.01:
        cur_lam = 25.0
    comm_blk["design_scale_ratio"] = cur_lam
    comm_blk["simulation_scale_mode"] = "full_scale" if mode == "full_scale" else "model"

    scale_key = str(nat0["scale_key"])
    base_s = float(nat0["base_scale_factor"])
    cad_origin = str(nat0["cad_origin"])

    # Preserve dimensionless Froude number Fn, draft/L ratio, and KG/T ratio across the geometry scale transition!
    old_L = max(float(p.L or 3.0), 1e-4)
    old_T = max(float(p.draft or 0.188), 1e-5)
    old_draft_ratio = old_T / old_L if p.hyd is not None else 0.062
    old_kg = (p.cfg.get("stability") or {}).get("kg")
    old_kg_over_T = (float(old_kg) / old_T) if (old_kg is not None and _finite_float(old_kg, -1.0) > 0.0) else None
    old_v_raw = float(p.speed_ms) if p.speed_ms is not None else 1.45
    old_is_bollard = old_v_raw <= 1e-5
    old_fn = 0.0 if old_is_bollard else float(na.froude_number(max(old_v_raw, 0.05), old_L, float(p.g)))

    ittc_blk = p.cfg.setdefault("post", {}).setdefault("ittc78_extrapolation", {})
    if comm_blk["simulation_scale_mode"] == "full_scale":
        water_type = "sea"
        target_yplus = 150.0
        speed_unit = "kn"
        p.cfg.setdefault("extrapolation", {})["enabled"] = False
        p.cfg["extrapolation"]["scale"] = 1.0
        ittc_blk["enabled"] = False
        ittc_blk["scale"] = 1.0
        if cad_origin == "ship":
            p.set_scale_ratio(1.0)
            target_s = base_s
        else:
            p.set_scale_ratio(1.0)
            target_s = base_s * cur_lam
    else:
        water_type = "fresh"
        target_yplus = 45.0
        speed_unit = "m/s"
        p.cfg.setdefault("extrapolation", {})["enabled"] = True
        p.cfg["extrapolation"]["scale"] = cur_lam
        ittc_blk["enabled"] = True
        ittc_blk["scale"] = cur_lam
        if cad_origin == "ship":
            p.set_scale_ratio(cur_lam)
            target_s = base_s
        else:
            p.set_scale_ratio(1.0)
            target_s = base_s

    cur_s = max(_finite_float(hull_cfg.get(scale_key), 1.0), 1e-9)
    hull_fp = getattr(p.hull, "path", None) if p.hull is not None else None
    if hull_fp is None and hull_cfg.get("file"):
        hull_fp = session._reroot_portable_path(str(hull_cfg["file"]), want_dir=False)
    if abs(target_s - cur_s) / cur_s > 1e-4 and hull_fp is not None and hull_fp.is_file():
        s_fac = target_s / cur_s
        _scale_project_geometry_dependents_in_place(p, s_fac)
        hull_cfg[scale_key] = target_s
        p.load_hull(hull_fp, preserve_config=True)
        new_L = max(float(p.L or 3.0), 1e-4)
        if p.ap_fp is None:
            p.set_draft(max(old_draft_ratio * new_L, 0.005))
        if old_kg_over_T is not None:
            p.cfg.setdefault("stability", {})["kg"] = round(old_kg_over_T * float(p.T), 5)

    p.set_water(type=water_type, temperature_c=15.0)
    p.cfg.setdefault("mesh", {}).setdefault("hull_prisms", {})["target_yplus"] = target_yplus

    new_L_final = max(float(p.L or 3.0), 1e-4)
    geom_ratio = new_L_final / old_L
    if isinstance(wblk, dict) and w_cfd_old_h is not None and w_cfd_old_t is not None:
        wblk["at_scale"] = "ship" if comm_blk["simulation_scale_mode"] == "full_scale" else "model"
        wblk["wave_height_m"] = round(max(w_cfd_old_h * geom_ratio, 0.001), 5)
        wblk["wave_period_s"] = round(max(w_cfd_old_t * math.sqrt(max(geom_ratio, 1e-9)), 0.15), 4)

    new_v_ms = 0.0 if old_is_bollard else float(na.speed_from_froude(max(old_fn, 0.05), new_L_final, float(p.g)))
    sp_cfg = p.cfg.setdefault("speed", {})
    sp_cfg["at_scale"] = "ship" if comm_blk["simulation_scale_mode"] == "full_scale" else "model"
    val_spd = 0.0 if old_is_bollard else round(float(na.ms_to_knots(new_v_ms)) if speed_unit == "kn" else new_v_ms, 4)
    p.set_speed(val_spd, speed_unit)
    sp_cfg["unit"] = speed_unit

    p.refresh_auto_bois()
    session._model_disk_cfd = None
    session.populate_blade_from_run_or_hull()
    return session.snapshot()


def compute_appendages_summary(
    cfg: Dict[str, Any],
    *,
    L_ship: float,
    B_ship: float,
    T_ship: float,
    v_ship_ms: float,
    wsa_ship: float,
    rt_bare_ship_n: float = 0.0,
    lam_extrap: float = 1.0,
) -> Dict[str, Any]:
    """Compute ITTC 7.5-02-03-01.4 §2.2.3 & Holtrop–Mennen (1982) naval/commercial appendage resistance & roll damping."""
    raw = dict((cfg or {}).get("appendages") or {})
    enabled = bool(raw.get("enabled", False))
    beta = float(np.clip(_finite_float(raw.get("beta_scale_factor"), 0.75), 0.50, 1.0))
    fin_en = bool(raw.get("active_fin_stabilizer", False))
    fin_fac = float(np.clip(_finite_float(raw.get("fin_damping_factor"), 1.85), 1.0, 4.0))

    d_ref = max(0.65 * T_ship, 0.25)
    p_cfg = (cfg or {}).get("propeller") or {}
    if p_cfg.get("diameter"):
        d_ref = float(p_cfg["diameter"]) * (lam_extrap if float(p_cfg["diameter"]) < 0.85 and L_ship > 15.0 else 1.0)

    specs = [
        ("twin_v_struts", "Twin V-Strut Brackets", bool(raw.get("twin_v_struts", False)), _finite_float(raw.get("v_strut_area_m2"), 0.0), max(0.011 * L_ship * T_ship, 0.2), 3.0),
        ("shafts", "Exposed Propeller Shafts", bool(raw.get("shafts", False)), 0.0, max(2.0 * math.pi * (0.088 * d_ref) * (0.095 * L_ship), 0.2), 2.0),
        ("bossings", "Hull Shaft Bossings", bool(raw.get("bossings", False)), _finite_float(raw.get("bossing_area_m2"), 0.0), max(0.008 * L_ship * T_ship, 0.1), 3.0),
        ("bilge_keels", "Bilge Keels (Port & Stbd)", bool(raw.get("bilge_keels", False)), 0.0, 4.0 * float(np.clip(_finite_float(raw.get("bilge_keel_length_over_L"), 0.28), 0.05, 0.65)) * L_ship * (
            _finite_float(raw.get("bilge_keel_span_m"), 0.0) if _finite_float(raw.get("bilge_keel_span_m"), 0.0) > 1e-4 else 0.068 * T_ship
        ), 1.4),
        ("skeg", "Centerline Skeg", bool(raw.get("skeg", False)), _finite_float(raw.get("skeg_area_m2"), 0.0), max(0.012 * L_ship * T_ship, 0.1), 1.75),
        ("twin_rudders", "Twin Spade / Twisted Rudders", bool(raw.get("twin_rudders", False)), _finite_float(raw.get("rudder_area_m2"), 0.0), max(0.022 * L_ship * T_ship, 0.2), 2.8),
    ]
    if _finite_float(raw.get("shaft_length_m"), 0.0) > 1e-4 and _finite_float(raw.get("shaft_diameter_m"), 0.0) > 1e-4:
        s_len = _finite_float(raw.get("shaft_length_m"), 0.0)
        s_dia = _finite_float(raw.get("shaft_diameter_m"), 0.0)
        specs[1] = ("shafts", "Exposed Propeller Shafts", bool(raw.get("shafts", False)), 2.0 * math.pi * s_dia * s_len, 2.0 * math.pi * s_dia * s_len, 2.0)

    is_static_v = float(v_ship_ms) <= 1e-4
    re_s = max(float(na.reynolds_number(max(v_ship_ms, 0.1), max(L_ship, 0.5), na.RHO_SEA_15C, na.MU_SEA_15C)), 1.0e5)
    cf_s = 0.0 if is_static_v else (0.075 / ((math.log10(re_s) - 2.0) ** 2))
    lam_use = max(float(lam_extrap), 1.0)
    re_m = max(float(na.reynolds_number(max(v_ship_ms / math.sqrt(lam_use), 0.05), max(L_ship / lam_use, 0.1), 999.1, 1.139e-3)), 1.0e4)
    cf_m = 0.0 if is_static_v else (0.075 / ((math.log10(re_m) - 2.0) ** 2))
    q_s = 0.0 if is_static_v else (0.5 * na.RHO_SEA_15C * (max(v_ship_ms, 0.05) ** 2))

    items: List[Dict[str, Any]] = []
    s_tot_ship = 0.0
    weighted_k2 = 0.0
    for app_id, lbl, is_on, area_ov, area_auto, k2_val in specs:
        area_s = area_ov if area_ov > 1e-4 else area_auto
        if enabled and is_on and area_s > 1e-5:
            r_item_n = q_s * area_s * k2_val * cf_s
            s_tot_ship += area_s
            weighted_k2 += area_s * k2_val
            items.append({
                "id": app_id,
                "label": lbl,
                "area_ship_m2": round(area_s, 2),
                "S_ship_m2": round(area_s, 2),
                "one_plus_k2": round(k2_val, 2),
                "R_kN": round(r_item_n / 1000.0, 3),
                "R_ship_kN": round(r_item_n / 1000.0, 3),
            })

    # Delegate to hullres.naval_arch.compute_appendage_resistance when available for strict backend parity
    one_plus_k2_eq = (weighted_k2 / s_tot_ship) if s_tot_ship > 1e-6 else 1.0
    r_app_ship_n = q_s * s_tot_ship * one_plus_k2_eq * cf_s if enabled else 0.0
    if enabled and hasattr(na, "compute_appendage_resistance"):
        try:
            na_res = na.compute_appendage_resistance(
                raw,
                L_m=L_ship,
                B_m=B_ship,
                T_m=T_ship,
                V_ms=v_ship_ms,
                S_bare_m2=wsa_ship,
                rho=na.RHO_SEA_15C,
                mu=na.MU_SEA_15C,
            )
            if isinstance(na_res, dict) and _finite_float(na_res.get("R_app_N"), -1.0) >= 0.0:
                r_app_ship_n = float(na_res["R_app_N"])
                if _finite_float(na_res.get("S_app_m2"), 0.0) > 0.0:
                    s_tot_ship = float(na_res["S_app_m2"])
                if _finite_float(na_res.get("one_plus_k2_eq"), 0.0) > 0.0:
                    one_plus_k2_eq = float(na_res["one_plus_k2_eq"])
        except Exception:
            pass

    wsa_safe = max(float(wsa_ship), 1e-3)
    c_app_m = (s_tot_ship / wsa_safe) * one_plus_k2_eq * cf_m if enabled else 0.0
    c_app_s = (s_tot_ship / wsa_safe) * one_plus_k2_eq * cf_s if enabled else 0.0
    ittc_beta_delta = (1.0 - beta) * c_app_m if (enabled and lam_use > 1.02) else 0.0
    roll_gain_pct = (
        (38.0 if bool(raw.get("bilge_keels", False)) else 0.0)
        + (round(45.0 * (fin_fac - 1.0), 1) if fin_en else 0.0)
    ) if enabled else 0.0

    return {
        "enabled": enabled,
        "twin_v_struts": bool(raw.get("twin_v_struts", False)),
        "v_strut_area_m2": round(_finite_float(raw.get("v_strut_area_m2"), 0.0), 3),
        "shafts": bool(raw.get("shafts", False)),
        "shaft_length_m": round(_finite_float(raw.get("shaft_length_m"), 0.0), 3),
        "shaft_diameter_m": round(_finite_float(raw.get("shaft_diameter_m"), 0.0), 3),
        "bossings": bool(raw.get("bossings", False)),
        "bossing_area_m2": round(_finite_float(raw.get("bossing_area_m2"), 0.0), 3),
        "bilge_keels": bool(raw.get("bilge_keels", False)),
        "bilge_keel_length_over_L": round(float(np.clip(_finite_float(raw.get("bilge_keel_length_over_L"), 0.28), 0.05, 0.65)), 3),
        "bilge_keel_span_m": round(_finite_float(raw.get("bilge_keel_span_m"), 0.0), 3),
        "skeg": bool(raw.get("skeg", False)),
        "skeg_area_m2": round(_finite_float(raw.get("skeg_area_m2"), 0.0), 3),
        "twin_rudders": bool(raw.get("twin_rudders", False)),
        "rudder_area_m2": round(_finite_float(raw.get("rudder_area_m2"), 0.0), 3),
        "beta_scale_factor": round(beta, 3),
        "active_fin_stabilizer": fin_en,
        "fin_damping_factor": round(fin_fac, 2),
        "S_app_m2": round(s_tot_ship / (lam_use ** 2), 4),
        "S_app_ship_m2": round(s_tot_ship, 2),
        "one_plus_k2_eq": round(one_plus_k2_eq, 3),
        "equiv_one_plus_k2": round(one_plus_k2_eq, 3),
        "R_app_N": round(r_app_ship_n, 2),
        "R_app_kN": round(r_app_ship_n / 1000.0, 3),
        "R_app_ship_kN": round(r_app_ship_n / 1000.0, 3),
        "R_app_pct_of_bare": round(100.0 * r_app_ship_n / max(rt_bare_ship_n, 1.0), 2) if rt_bare_ship_n > 0 else 0.0,
        "pct_of_bare_hull": round(100.0 * r_app_ship_n / max(rt_bare_ship_n, 1.0), 2) if rt_bare_ship_n > 0 else 0.0,
        "C_app_model": round(c_app_m, 6),
        "C_app_ship": round(c_app_s, 6),
        "ittc_beta_scale_delta": round(ittc_beta_delta, 6),
        "roll_damping_gain_pct": round(roll_gain_pct, 1),
        "wake_shadow_active": bool(enabled and any(bool(raw.get(k, False)) for k in ("twin_v_struts", "shafts", "bossings", "skeg"))),
        "items": items,
        "components": items,
    }


def build_commercial_and_scale_snapshot(
    session: "StudioSession",
    cfd_res: Dict[str, Any],
    blade_snap: Dict[str, Any],
) -> Dict[str, Any]:
    """Build complete ``scale_regime``, ``hull_qualification``, and ``propeller_benchmark`` JSON snapshot (< 1.5 ms)."""
    p = session.prj
    cfg = p.cfg or {}
    comm = get_commercial_settings(cfg)
    nat = detect_cad_native_scale(session)

    is_full_cfd = (comm["simulation_scale_mode"] == "full_scale") or (
        float(p.scale_ratio or 1.0) <= 1.02 and float(p.L or 3.0) > 12.0
    )
    raw_speed_at_scale = str((cfg.get("speed") or {}).get("at_scale") or "model").strip().lower()
    if is_full_cfd and float(p.scale_ratio or 1.0) <= 1.02:
        effective_speed_at_scale = "ship"
        if isinstance(cfg.get("speed"), dict) and raw_speed_at_scale != "ship":
            cfg["speed"]["at_scale"] = "ship"
    else:
        effective_speed_at_scale = "ship" if raw_speed_at_scale == "ship" else "model"
    ext_cfg = cfg.get("extrapolation") or {}
    ext_lam = float(ext_cfg.get("scale") or 1.0) if ext_cfg.get("enabled", True) else 1.0
    lam_extrap = 1.0 if is_full_cfd else max(float(p.scale_ratio or 1.0), ext_lam, float(comm["design_scale_ratio"]), 1.0)

    L_cfd = max(float(p.L or 3.014), 0.05)
    hyd = p.hyd
    B_cfd = max(float(getattr(hyd, "BWL", 0.0) or getattr(p, "B", 0.0) or (0.12 * L_cfd)), 0.01)
    T_cfd = max(float(p.T or 0.188), 0.005)
    wsa_cfd = max(float(getattr(hyd, "WSA", 0.0) or (1.7 * L_cfd * T_cfd + 0.5 * L_cfd * B_cfd)), 1e-4)
    vol_cfd = max(float(getattr(hyd, "VOLM", 0.0) or (0.5 * L_cfd * B_cfd * T_cfd)), 1e-5)
    cb = float(np.clip(float(getattr(hyd, "CB", 0.48) or 0.48), 0.32, 0.90))
    cp = float(np.clip(float(getattr(hyd, "CP", max(cb / 0.92, 0.52)) or 0.62), 0.45, 0.90))
    cm = float(np.clip(float(getattr(hyd, "CM", cb / max(cp, 0.5)) or 0.85), 0.60, 0.995))
    cwp = float(np.clip(float(getattr(hyd, "CWP", min(cb + 0.18, 0.92)) or 0.72), 0.48, 0.95))
    lcb_pct = 100.0 * float(getattr(hyd, "LCB", 0.0) or 0.0) / L_cfd

    raw_v_cfd = float(p.speed_ms) if p.speed_ms is not None else 1.45
    b_inp_top = (blade_snap.get("inputs") or {}) if isinstance(blade_snap, dict) else {}
    is_bollard_snap = (raw_v_cfd <= 1e-4) or (str(b_inp_top.get("operating_regime") or "").strip().lower() == "bollard" and raw_v_cfd <= 0.05)
    v_cfd_ms = 0.0 if is_bollard_snap else max(raw_v_cfd, 1e-4)
    fn = 0.0 if is_bollard_snap else float(na.froude_number(v_cfd_ms, L_cfd, float(p.g)))
    re_cfd = 0.0 if is_bollard_snap else float(na.reynolds_number(v_cfd_ms, L_cfd, float(p.rho), float(p.mu)))

    # Ship-scale principal particulars (1:1 if already Full-Scale CFD, else scaled by lam_extrap via Froude/ITTC-78)
    L_ship = L_cfd * lam_extrap
    B_ship = B_cfd * lam_extrap
    T_ship = T_cfd * lam_extrap
    wsa_ship = wsa_cfd * (lam_extrap ** 2)
    vol_ship = vol_cfd * (lam_extrap ** 3)
    disp_ship_t = vol_ship * na.RHO_SEA_15C / 1000.0
    v_ship_ms = 0.0 if is_bollard_snap else (v_cfd_ms * math.sqrt(lam_extrap))
    v_ship_kn = 0.0 if is_bollard_snap else float(na.ms_to_knots(v_ship_ms))
    re_ship = 0.0 if is_bollard_snap else float(na.reynolds_number(v_ship_ms, L_ship, na.RHO_SEA_15C, na.MU_SEA_15C))

    arch_override = None if comm["vessel_class"] == "auto" else comm["vessel_class"]
    if is_bollard_snap and arch_override is None:
        arch_override = "offshore_workboat"
    arch = classify_vessel_archetype(cb, fn, L_ship, arch_override)

    # Holtrop-Mennen Commercial Statistical Peer Ship at exact Full-Scale Ship dimensions
    # Clamp statistical regression inputs to Holtrop's published validity envelope (0.55 <= Cp <= 0.85, B/T >= 2.1)
    b_holt = max(B_ship, 2.1 * T_ship) if (B_ship / max(T_ship, 1e-4)) < 2.1 else B_ship
    h_inp_ship = na.HoltropInput(
        L=L_ship, B=b_holt, T=T_ship, vol=vol_ship,
        cb=float(np.clip(cb, 0.45, 0.85)),
        cp=float(np.clip(cp, 0.55, 0.85)),
        cm=float(np.clip(cm, 0.75, 0.995)),
        cwp=float(np.clip(cwp, 0.60, 0.92)),
        lcb=float(np.clip(lcb_pct, -4.5, 4.5)),
        S=wsa_ship,
        rho=na.RHO_SEA_15C,
        mu=na.MU_SEA_15C,
    )
    holt_ship = na.holtrop_resistance(h_inp_ship, max(v_ship_ms, 0.25))
    one_plus_k = float(np.clip(holt_ship.one_plus_k1, 1.05, 1.38))

    # Extract BARE-HULL CFD resistance (in self-propelled runs hl['R_T_N'] includes propeller suction; sp['R_T0'] is bare-hull R_T0!)
    hl = cfd_res.get("headline") or {}
    sp_hl = hl.get("self_propulsion") or {}
    cfd_has_res = bool(cfd_res.get("available") and (sp_hl.get("R_T0") is not None or hl.get("R_T_N") is not None))
    q_cfd_area = max(0.5 * float(p.rho) * (v_cfd_ms ** 2) * wsa_cfd, 1e-6)

    cfd_matches_scale = bool(cfd_has_res and hyd is not None and session._cfd_summary_matches_live(cfd_res))

    rt_cfd_n: Optional[float] = None
    ct_cfd: Optional[float] = None
    if cfd_has_res and cfd_matches_scale:
        if sp_hl.get("R_T0") is not None and float(sp_hl["R_T0"]) > 0:
            rt_cfd_n = float(sp_hl["R_T0"])
            ct_cfd = rt_cfd_n / q_cfd_area
        elif hl.get("R_T_N") is not None:
            rt_cfd_n = float(hl["R_T_N"])
            ct_cfd = float(hl.get("C_T") or (rt_cfd_n / q_cfd_area))

    if is_bollard_snap:
        rt_bare_ship_n = 0.0
        ct_ship = 0.0
        extrap_source = "Static Bollard Condition (V_S = 0 kn, J = 0)"
    elif cfd_has_res and ct_cfd and ct_cfd > 1e-6:
        if is_full_cfd or lam_extrap <= 1.02:
            rt_bare_ship_n = float(rt_cfd_n or (0.5 * na.RHO_SEA_15C * (v_ship_ms ** 2) * wsa_ship * ct_cfd))
            ct_ship = ct_cfd
            extrap_source = "Direct Full-Scale 3D VOF RANS"
        else:
            ff_mode = str(((cfg.get("post") or {}).get("ittc78_extrapolation") or {}).get("form_factor_mode") or "auto").lower()
            k_use = 1.0 if ff_mode == "naval_transom_k0" else float(hl.get("one_plus_k") or one_plus_k)
            ex = na.ittc78_extrapolate(
                c_t_model=ct_cfd,
                re_model=re_cfd,
                one_plus_k=k_use,
                scale=lam_extrap,
                speed_ship=v_ship_ms,
                length_ship=L_ship,
                wetted_area_ship=wsa_ship,
                roughness_method="2021",
            )
            rt_bare_ship_n = float(ex["R_TS"])
            ct_ship = float(ex["C_TS"])
            extrap_source = f"CFD + ITTC-1978/2021 Extrapolation (λ = {lam_extrap:g}, 1+k = {k_use:.3f})"
    else:
        rt_bare_ship_n = float(holt_ship.R_T)
        ct_ship = float(holt_ship.C_T)
        extrap_source = "Holtrop–Mennen screening estimate"

    app_sum = compute_appendages_summary(
        cfg,
        L_ship=L_ship,
        B_ship=B_ship,
        T_ship=T_ship,
        v_ship_ms=v_ship_ms,
        wsa_ship=wsa_ship,
        rt_bare_ship_n=rt_bare_ship_n,
        lam_extrap=lam_extrap,
    )
    rt_ship_n = rt_bare_ship_n + float(app_sum["R_app_N"])
    pe_ship_w = rt_ship_n * v_ship_ms
    if app_sum["enabled"] and app_sum["R_app_N"] > 0.0:
        ct_ship = rt_ship_n / max(0.5 * na.RHO_SEA_15C * (v_ship_ms ** 2) * wsa_ship, 1.0)

    # Retain supplied efficiencies and report the estimate source. A stale
    # self-propulsion result must not change the duty point or power estimate.
    sp_live = sp_hl if cfd_matches_scale and sp_hl.get("settled") else {}
    eta_d_raw = _optional(sp_live.get("eta_D"))
    power_w = _optional(sp_live.get("P_D", sp_live.get("P_D_W")))
    ow = (blade_snap.get("open_water") or {}) if blade_snap.get("has_result") else {}
    eta_0_blade = _optional((ow.get("rans_point") or {}).get("eta_0"))
    j_des = _optional(ow.get("design_J"))
    if eta_0_blade is None and j_des is not None and ow.get("J") and ow.get("eta_0"):
        j_vals, eta_vals = np.asarray(ow["J"], dtype=float), np.asarray(ow["eta_0"], dtype=float)
        if (j_vals.shape == eta_vals.shape and j_vals.ndim == 1 and np.all(np.diff(j_vals) > 0)
                and j_vals[0] <= j_des <= j_vals[-1]):
            eta_0_blade = _optional(np.interp(j_des, j_vals, eta_vals))
    if eta_d_raw is not None and eta_d_raw > 0:
        eta_d_ship = eta_d_raw
        eta_d_source = "Settled self-propulsion estimate"
    elif eta_0_blade is not None and 0 < eta_0_blade <= 1:
        b_inp = blade_snap.get("inputs") or {}
        w_b = _finite_float(b_inp.get("wake_fraction_eff"), 0.18)
        t_b = _finite_float(b_inp.get("thrust_deduction"), 0.14)
        eta_r = _finite_float(sp_live.get("eta_R"), 1.01)
        if -0.5 <= w_b < 0.95 and -0.5 <= t_b < 0.95 and eta_r > 0:
            eta_d_cand = eta_0_blade * (1 - t_b) / (1 - w_b) * eta_r
        else:
            eta_d_cand = math.nan
        if math.isfinite(eta_d_cand) and eta_d_cand > 0:
            eta_d_ship = eta_d_cand
            eta_d_source = f"Open-water estimate (w={w_b:.3g}, t={t_b:.3g}, ηR={eta_r:.3g})"
        else:
            eta_d_ship = 0.66
            eta_d_source = "Assumed propulsive efficiency of 66%"
    else:
        eta_d_ship = 0.66
        eta_d_source = "Assumed propulsive efficiency of 66%"

    sea_margin_fac = 1.0 + 0.01 * comm["sea_margin_pct"]
    shaft_eff = comm["shaft_efficiency"]
    if is_bollard_snap:
        bp = blade_snap.get("bollard") or {}
        pd_calm_kw = _optional(bp.get("P_D_total_kW"))
        pd_sea_margin_kw = pd_calm_kw
    elif power_w is not None and power_w > 0:
        power_scale = (lam_extrap ** 3.5) * na.RHO_SEA_15C / float(p.rho) if lam_extrap > 1 else 1.0
        pd_calm_kw = power_w * power_scale / 1000
        pd_sea_margin_kw = pd_calm_kw * sea_margin_fac
        eta_d_source = "Settled shaft power" if lam_extrap == 1 else "Scaled settled shaft power"
        eta_d_ship = pe_ship_w / (pd_calm_kw * 1000)
    else:
        pd_calm_kw = (pe_ship_w / 1000.0) / eta_d_ship
        pd_sea_margin_kw = pd_calm_kw * sea_margin_fac
    pb_service_kw = pd_sea_margin_kw / shaft_eff if pd_sea_margin_kw is not None else None
    sfoc = comm["sfoc_g_kwh"]
    fuel_day = pb_service_kw * sfoc * 24 / 1e6 if pb_service_kw is not None else None
    fuel_year = fuel_day * comm["sea_days_per_year"] if fuel_day is not None else None
    annual_co2 = fuel_year * comm["co2_factor_t_per_t_fuel"] if fuel_year is not None else None
    dwt_est_t = disp_ship_t * float(arch["dwt_disp_ratio"])
    c_adm = disp_ship_t ** (2 / 3) * v_ship_kn ** 3 / pd_calm_kw if pd_calm_kw and v_ship_kn else None
    rt_ref = _optional(holt_ship.R_T) if not is_bollard_snap else None
    cfd_used = bool(rt_cfd_n and rt_cfd_n > 0 and ct_cfd and ct_cfd > 1e-6 and not is_bollard_snap)
    # Compare bare-hull resistance on both sides and never grade Holtrop against itself.
    drag_delta = 100 * (rt_bare_ship_n / rt_ref - 1) if cfd_used and rt_ref and rt_ref > 0 else None
    quality = _initial_stability(cfg, hyd, lam_extrap)
    yp_mean = _optional(hl.get("yplus_mean")) if cfd_used else None
    quality.update(yplus_mean=_rounded(yp_mean, 1), yplus_ok=None,
                   cfd_settled=sp_hl.get("settled") if cfd_used else None)

    scale_regime = {
        "mode": "full_scale" if is_full_cfd else "model",
        "mode_label": "Full-Scale Sea Trial (1:1)" if is_full_cfd else f"Model-Scale Tow Tank (1:{lam_extrap:g})",
        "design_scale_ratio": round(float(comm["design_scale_ratio"]), 3),
        "active_scale_ratio": round(lam_extrap, 3),
        "cad_origin": nat["cad_origin"],
        "cad_drawn_at": comm["cad_drawn_at"],
        "l_native_m": nat["l_native_m"],
        "effective_speed_at_scale": effective_speed_at_scale,
        "extrapolation_method": extrap_source,
        "model": {
            "L_m": round(L_cfd if not is_full_cfd else L_ship / max(comm["design_scale_ratio"], 1.0), 4),
            "T_m": round(T_cfd if not is_full_cfd else T_ship / max(comm["design_scale_ratio"], 1.0), 4),
            "disp_kg": round(vol_cfd * float(p.rho), 2) if not is_full_cfd else round(disp_ship_t * 1000.0 / (max(comm["design_scale_ratio"], 1.0) ** 3), 2),
            "V_ms": round(v_cfd_ms if not is_full_cfd else v_ship_ms / math.sqrt(max(comm["design_scale_ratio"], 1.0)), 4),
            "Fn": round(fn, 4),
            "Re": round(re_cfd, 0),
            "R_T_N": round(float(rt_cfd_n), 3) if (rt_cfd_n is not None and not is_full_cfd) else None,
        },
        "ship": {
            "L_m": round(L_ship, 2),
            "B_m": round(B_ship, 2),
            "T_m": round(T_ship, 2),
            "disp_t": round(disp_ship_t, 1),
            "dwt_est_t": round(dwt_est_t, 1),
            "V_kn": round(v_ship_kn, 2),
            "V_ms": round(v_ship_ms, 3),
            "Fn": round(fn, 4),
            "Re": round(re_ship, 0),
            "R_TS_bare_kN": round(rt_bare_ship_n / 1000.0, 2),
            "R_app_kN": round(float(app_sum["R_app_kN"]), 2),
            "R_TS_kN": round(rt_ship_n / 1000.0, 2),
            "P_E_kW": round(pe_ship_w / 1000.0, 1),
            "P_D_kW": _rounded(pd_calm_kw, 1),
            "P_D_calm_trial_kW": _rounded(pd_calm_kw, 1),
            "P_D_sea_margin_kW": _rounded(pd_sea_margin_kw, 1),
            "P_B_service_kW": _rounded(pb_service_kw, 1),
            "eta_D_source": eta_d_source,
            "C_TS": round(ct_ship, 6),
        },
    }

    hull_qualification = {
        "cfd_verified": bool(cfd_used and cfd_res.get("verified")),
        "cfd_used": cfd_used,
        "source_label": extrap_source,
        "vessel_class_id": arch["id"],
        "vessel_class_label": arch["label"],
        "overall_score": None,
        "grade": "CFD" if cfd_used else ("BP" if is_bollard_snap else "EST"),
        "grade_label": "CFD estimate" if cfd_used else ("Static pull" if is_bollard_snap else "Empirical estimate"),
        "grade_tone": "info",
        "plain_verdict": f"{extrap_source} · {v_ship_kn:.1f} kn · {disp_ship_t:,.1f} t displacement",
        "commercial_settings": comm,
        "pillars": {
            "hydro_fleet": {
                "R_TS_kN": round(rt_ship_n / 1000.0, 2),
                "R_bare_kN": round(rt_bare_ship_n / 1000.0, 2),
                "R_fleet_kN": _rounded(rt_ref / 1000 if rt_ref is not None else None, 2),
                "drag_vs_fleet_pct": _rounded(drag_delta, 2),
                "reference": "Holtrop–Mennen regression at ship speed with bounded geometry inputs",
                "admiralty_coeff": _rounded(c_adm, 1),
                "admiralty_ref": None,
                "eta_D": round(eta_d_ship, 4) if not is_bollard_snap else None,
                "status": "Compared" if drag_delta is not None else "No comparison",
                "tone": "info",
            },
            "imo_regulatory": {
                "status": "not_applicable" if is_bollard_snap else "not_assessed",
                "reason": ("At zero speed there is no transport distance." if is_bollard_snap else
                           "Design power cannot establish EEDI or an operational CII rating. "
                           "Vessel particulars, applicable rules and annual operating records are required."),
                "eedi_attained": None, "eedi_required": None, "eedi_margin_pct": None,
                "eedi_compliant": None, "cii_rating": None, "cii_tone": "info",
            },
            "service_powering": {
                "P_D_calm_kW": _rounded(pd_calm_kw, 1),
                "P_D_sea_margin_kW": _rounded(pd_sea_margin_kw, 1),
                "P_B_service_kW": _rounded(pb_service_kw, 1),
                "eta_D_source": eta_d_source if not is_bollard_snap else "Bollard report",
                "power_saved_vs_fleet_kW": None,
                "fuel_t_per_day": _rounded(fuel_day, 2),
                "fuel_kg_per_nm": _rounded(pb_service_kw * sfoc / 1000 / v_ship_kn if v_ship_kn else None, 2),
                "fuel_t_per_year": _rounded(fuel_year, 1),
                "annual_co2_t": _rounded(annual_co2, 1),
                "annual_co2_saved_t": None,
                "basis": "Constant service power at configured SFOC for the selected operating days.",
            },
            "quality_gate": quality,
        },
    }

    prop_benchmark = _compute_propeller_head_to_head(
        session=session,
        blade_snap=blade_snap,
        scale_regime=scale_regime,
        comm=comm,
    )

    return {
        "scale_regime": scale_regime,
        "hull_qualification": hull_qualification,
        "propeller_benchmark": prop_benchmark,
        "appendages": app_sum,
        "vessel_classes": [{"id": "auto", "label": f"Auto ({arch['label']})"}]
        + [{"id": k, "label": v["label"]} for k, v in VESSEL_ARCHETYPES.items()],
    }


def _compute_propeller_head_to_head(
    *,
    session: "StudioSession",
    blade_snap: Dict[str, Any],
    scale_regime: Dict[str, Any],
    comm: Dict[str, Any],
) -> Dict[str, Any]:
    """Report available checks and, only with a pinned comparison, a constant-duty power estimate."""
    ship_info = scale_regime["ship"]
    lam = max(float(scale_regime["active_scale_ratio"]), 1.0)
    b_res = session.blade_result
    pinned = getattr(session, "pinned_client_blade", None)

    if b_res is None or not blade_snap.get("has_result"):
        return {"available": False, "has_pinned_client": pinned is not None}

    geom = b_res.geometry_running
    cond = b_res.spec.primary_condition
    bem = b_res.bem3d_steady or {}
    is_client_current = bool(geom.metadata.get("client_imported"))

    # Ship-scale geometry & thrust scaling (if blade was synthesized at model scale D < 0.6 m with ship L > 20 m, scale power to full ship!)
    blade_to_ship_lam = lam if (float(geom.D_m) < 0.65 and float(ship_info["L_m"]) > 15.0) else 1.0
    D_ship_m = float(geom.D_m) * blade_to_ship_lam
    v_ship_ms = float(ship_info["V_ms"])
    bp_rep_h = getattr(b_res, "bollard_report", None) or {}
    is_bollard_prop = bool(getattr(b_res.spec, "bollard_mode", False) or bp_rep_h.get("bollard_mode") or v_ship_ms <= 0.05)
    w_eff = float(np.clip(cond.wake_fraction_eff, 0.0, 0.55))
    t_ded = float(np.clip(cond.thrust_deduction, 0.0, 0.40))
    n_props = max(int(getattr(b_res.spec, "n_propellers", 1) or 1), 1)
    if is_bollard_prop:
        va_ship = 0.0
        eta_ideal = 1.0
        eta0_cur_eff = _optional(bp_rep_h.get("eta_BP"))
    else:
        va_ship = max(v_ship_ms * (1.0 - w_eff), 0.15)
        t_req_ship_n = max(float(ship_info["R_TS_kN"]) * 1000.0 / max(1.0 - t_ded, 0.5), 50.0)
        t_per_shaft_ship_n = t_req_ship_n / float(n_props)

        # Actuator-Disk Ideal Momentum Upper Ceiling: eta_ideal = 2 / (1 + sqrt(1 + C_Th))
        a0_ship = 0.25 * math.pi * (D_ship_m ** 2)
        c_th = t_per_shaft_ship_n / max(0.5 * na.RHO_SEA_15C * (va_ship ** 2) * a0_ship, 1.0)
        eta_ideal = 2.0 / (1.0 + math.sqrt(1.0 + max(c_th, 0.01)))
        eta0_cur_eff = _optional(bem.get("eta_0"))
    esd_spec = b_res.spec.esd
    ac_d = b_res.acoustics or {}
    pulse_cur_kpa = _optional(ac_d.get("dp_1BPF_kPa"))
    if pulse_cur_kpa is None:
        pulse_cur_kpa = _optional((ac_d.get("hull_pulses") or {}).get("Delta_p_1BPF_kPa"))
    urn_d_cur = (b_res.cavitation_urn or {}).get("urn") or {}
    urn_cur_margin = _optional(urn_d_cur.get("margin_to_limit_dB"))
    if urn_cur_margin is None:
        urn_cur_margin = _optional(urn_d_cur.get("min_margin_dB"))
    eri_cur = _optional(((b_res.cavitation_urn or {}).get("erosion") or {}).get("erosion_risk_index"))

    # Use the lowest reported structural margin without inventing absent factors.
    st_d = b_res.strength or {}
    mcr_v_d = st_d.get("mcr_structural_verification") or {}
    fem_3d_d = st_d.get("fem_3d") or {}
    ft_fem_d = st_d.get("fillet_transient_fem") or {}
    sf_cands: List[float] = []
    for raw_sf in (
        ft_fem_d.get("transient_fatigue_sf"),
        mcr_v_d.get("fatigue_safety_factor"),
        st_d.get("fatigue_safety_factor"),
        fem_3d_d.get("safety_factor_goodman_fatigue"),
        st_d.get("safety_factor_goodman"),
        mcr_v_d.get("yield_safety_factor"),
        st_d.get("yield_safety_factor"),
        fem_3d_d.get("safety_factor_yield"),
        st_d.get("safety_factor_yield"),
        st_d.get("min_safety_factor"),
        st_d.get("safety_factor"),
    ):
        if raw_sf is not None:
            try:
                sf_f = float(raw_sf)
                if math.isfinite(sf_f) and sf_f >= 0.0:
                    sf_cands.append(sf_f)
            except (TypeError, ValueError):
                pass
    sf_fem = min(sf_cands) if sf_cands else None
    pulse_lim_kpa = _optional(getattr(b_res.spec, "max_pressure_pulse_kPa", None))
    iso_pulse_ok = pulse_cur_kpa <= pulse_lim_kpa if None not in (pulse_cur_kpa, pulse_lim_kpa) else None
    class_sf_ok = sf_fem >= 1.50 if sf_fem is not None else None
    urn_ok = urn_cur_margin >= 0 if urn_cur_margin is not None else None
    eri_ok = eri_cur <= 0.20 if eri_cur is not None else None
    checks = [iso_pulse_ok, class_sf_ok, urn_ok, eri_ok]
    if False in checks:
        grade, label, tone = "!", "Review thresholds", "warn"
    elif None in checks:
        grade, label, tone = "—", "Missing evidence", "info"
    else:
        grade, label, tone = "✓", "Within screening limits", "good"

    bs = b_res.bseries_benchmark or {}
    eta_bs = None if is_bollard_prop or bs.get("available") is False else _optional(bs.get("eta_0", bs.get("eta_0_bseries")))
    bs_label = "Wageningen B-series"
    if eta_bs is not None and all(_optional(bs.get(k)) is not None for k in ("Z", "AE_A0", "P_D_ratio")):
        bs_label = f"Wageningen B{int(bs['Z'])}-{round(100 * bs['AE_A0'])} (P/D={bs['P_D_ratio']:.2f})"

    esd_tags = []
    if getattr(esd_spec, "pbcf_enabled", False):
        esd_tags.append("PBCF")
    if getattr(esd_spec, "pss_enabled", False):
        esd_tags.append("PSS")
    esd_suffix = f" + {'+'.join(esd_tags)}" if esd_tags else ""
    cur_specs_str = (
        f"Z={geom.Z} · D={D_ship_m:.2f} m · P/D={geom.pitch_07_over_D:.3f} · "
        f"AE/A0={geom.expanded_area_ratio:.3f} · Skew={geom.skew_tip_deg:.1f}°{esd_suffix}"
    )

    qualification = {
        "overall_score": None, "grade": grade, "grade_label": label, "grade_tone": tone,
        "specs": cur_specs_str,
        "efficiency_metric": "eta_BP" if is_bollard_prop else "eta_0",
        "eta_0_pct": _rounded(100 * eta0_cur_eff if eta0_cur_eff is not None else None, 2),
        "eta_bseries_ref_pct": _rounded(100 * eta_bs if eta_bs is not None else None, 2),
        "bseries_ref_label": bs_label,
        "eta_ideal_ceiling_pct": round(100.0 * eta_ideal, 2),
        "pct_of_physics_ceiling": _rounded(100 * eta0_cur_eff / eta_ideal if eta0_cur_eff is not None else None, 1),
        "pulse_kpa": _rounded(pulse_cur_kpa, 3),
        "pulse_limit_kpa": _rounded(pulse_lim_kpa, 2),
        "iso_pulse_ok": iso_pulse_ok,
        "urn_margin_db": _rounded(urn_cur_margin, 1),
        "urn_ok": urn_ok, "eri": _rounded(eri_cur, 4), "eri_ok": eri_ok,
        "sf_fem": _rounded(sf_fem, 2), "class_sf_ok": class_sf_ok,
    }

    # IMPORTANT: Before vs. After comparison ONLY comes into the picture when a client blade is imported/pinned!
    if pinned is None:
        return {
            "available": True,
            "is_client_currently_loaded": is_client_current,
            "has_pinned_client": False,
            "has_client_comparison": False,
            "pinned_client_summary": None,
            "D_ship_m": round(D_ship_m, 3),
            "qualification": qualification,
        }

    # Client blade WAS imported:
    baseline_label = f"Client Propeller ({pinned['label']})"
    baseline_kind = "client_pinned"
    eta0_base = _optional(pinned.get("eta_BP" if is_bollard_prop else "eta_0"))
    pulse_base_kpa = _optional(pinned.get("pulse_kpa"))
    eri_base = _optional(pinned.get("eri"))
    base_specs_str = f"Z={pinned['Z']} · D={pinned['D_ship_m']:.2f} m · P/D={pinned['P_D']:.3f} · AE/A0={pinned['AE_A0']:.3f}"

    if (is_client_current or not eta0_base or eta0_base <= 0 or not eta0_cur_eff or eta0_cur_eff <= 0
            or (is_bollard_prop and not _optional(bp_rep_h.get("P_D_total_kW")))):
        return {
            "available": True,
            "is_client_currently_loaded": is_client_current,
            "has_pinned_client": True,
            "has_client_comparison": False,
            "pinned_client_summary": pinned,
            "their_label": baseline_label,
            "their_specs": base_specs_str,
            "D_ship_m": round(D_ship_m, 3),
            "qualification": qualification,
        }

    # Both Imported Client Blade (Before) AND Adriti Redesign (After) exist -> active Before vs. After comparison!
    their_label = baseline_label
    eta_theirs = eta0_base
    eta_adriti = eta0_cur_eff
    our_label = f"Adriti Wake-Adapted {geom.Z}-Blade Propulsor (D={D_ship_m:.2f} m)"
    pulse_theirs, pulse_ours = pulse_base_kpa, _rounded(pulse_cur_kpa, 2)
    eri_theirs, eri_ours = eri_base, _rounded(eri_cur, 3)

    if is_bollard_prop:
        # At equal thrust, diameter, shaft count and density, eta_BP scales inversely with power.
        pd_ours_kw = float(bp_rep_h["P_D_total_kW"])
        pd_theirs_kw = pd_ours_kw * eta_adriti / eta_theirs
        pe_thrust_kw = pd_ours_kw * eta_adriti
        sea_fac = 1.0 / comm["shaft_efficiency"]
    else:
        pe_thrust_kw = (t_req_ship_n * va_ship) / 1000.0
        pd_theirs_kw = pe_thrust_kw / eta_theirs
        pd_ours_kw = pe_thrust_kw / eta_adriti
        sea_fac = (1.0 + 0.01 * comm["sea_margin_pct"]) / comm["shaft_efficiency"]
    pb_theirs_kw = pd_theirs_kw * sea_fac
    pb_ours_kw = pd_ours_kw * sea_fac

    kw_saved = pb_theirs_kw - pb_ours_kw
    eff_rel_gain_pct = 100.0 * (eta_adriti - eta_theirs) / max(eta_theirs, 1e-4)
    fuel_saved_t_d = (kw_saved * comm["sfoc_g_kwh"] * 24.0) / 1.0e6
    fuel_saved_t_yr = fuel_saved_t_d * comm["sea_days_per_year"]
    co2_saved_t_yr = fuel_saved_t_yr * comm["co2_factor_t_per_t_fuel"]

    pct_of_physics_limit = 100.0 * eta_adriti / max(eta_ideal, 1e-4)

    return {
        "available": True,
        "is_client_currently_loaded": False,
        "has_pinned_client": True,
        "has_client_comparison": True,
        "pinned_client_summary": pinned,
        "baseline_kind": baseline_kind,
        "their_label": their_label,
        "their_specs": base_specs_str,
        "our_label": our_label,
        "our_specs": cur_specs_str,
        "D_ship_m": round(D_ship_m, 3),
        "qualification": qualification,
        "eta_theirs_pct": round(100.0 * eta_theirs, 2),
        "eta_ours_pct": round(100.0 * eta_adriti, 2),
        "eta_with_upgrades_pct": None,
        "comparison_basis": ("Equal thrust, diameter, shaft count and density assumed for bollard scaling."
                             if is_bollard_prop else "Equivalent thrust and advance speed assumed for both designs."),
        "eta_ideal_ceiling_pct": round(100.0 * eta_ideal, 2),
        "pct_of_physics_ceiling": round(pct_of_physics_limit, 1),
        "efficiency_gain_rel_pct": round(eff_rel_gain_pct, 2),
        "pd_theirs_kw": round(pd_theirs_kw, 1),
        "pd_ours_kw": round(pd_ours_kw, 1),
        "pb_theirs_kw": round(pb_theirs_kw, 1),
        "pb_ours_kw": round(pb_ours_kw, 1),
        "power_saved_kw": round(kw_saved, 1),
        "fuel_saved_t_d": round(fuel_saved_t_d, 3),
        "fuel_saved_t_yr": round(fuel_saved_t_yr, 1),
        "co2_saved_t_yr": round(co2_saved_t_yr, 1),
        "pulse_theirs_kpa": pulse_theirs,
        "pulse_ours_kpa": pulse_ours,
        "pulse_reduction_pct": (round(100.0 * (pulse_theirs - pulse_ours) / pulse_theirs, 1)
                                if pulse_theirs and pulse_ours is not None else None),
        "urn_cur_margin_db": _rounded(urn_cur_margin, 1),
        "eri_theirs": eri_theirs,
        "eri_ours": eri_ours,
        "ladder": [
            {
                "rung": 1,
                "label": their_label,
                "eta_pct": round(100.0 * eta_theirs, 1),
                "power_kw": round(pb_theirs_kw, 1),
                "tag": "Imported Client Blade (Before)",
            },
            {
                "rung": 2,
                "label": our_label,
                "eta_pct": round(100.0 * eta_adriti, 1),
                "power_kw": round(pb_ours_kw, 1),
                "tag": f"Candidate efficiency {eff_rel_gain_pct:+.1f}% · Power change {-kw_saved:+.1f} kW",
            },
            {
                "rung": 3,
                "label": "Actuator-Disk Physics Ceiling (η_ideal)",
                "eta_pct": round(100.0 * eta_ideal, 1),
                "power_kw": round((pe_thrust_kw / max(eta_ideal, 0.25)) * sea_fac, 1),
                "tag": f"Achieving {pct_of_physics_limit:.0f}% of Ideal Limit",
            },
        ],
    }
