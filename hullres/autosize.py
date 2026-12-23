"""
autosize.py — the domain, the mesh sizes, the prism layers and the refinement boxes derived from the hull
and the speed range, so that any hull (a transom stern, a full form, a fast boat, a full-scale ship) gets
settings that suit it without editing the configuration.

Every rule takes the length-scaled workshop value as its starting point and tightens it where the
physics of this hull and speed asks for it.  The constants are calibrated so that the Wigley demo
(L 3.014 m, Fn 0.267), checked against a finished Fluent run, keeps its values exactly:

- wave zone (BOI) cell size:   min(L-scaled, wavelength at the speed the waves are sized for / N), N = 33
                               (the highest speed of the run by default, sweep.waves_sized_for)
- hull face size:              min(L-scaled, T / 18, B / 30)
- smallest surface size:       a few cells on the immersed transom edge and on a bulb
- free-surface first height:   min(L-scaled, V_min^2/2g / 100)
- free-surface band:           0.44 V_max^2/2g, never thicker than 0.8 of the air height or 0.9 T
- hull prism layers:           y+ target 50 up to Re 1e7, rising to 300 at Re 1e9 (wall functions);
                               the layer count goes automatic when a fixed count would end below 0.3 of the face size
- domain:                      user ratios, but downstream >= 1.5 wavelengths, depth >= half a wavelength,
                               top >= 1.5 V_max^2/2g and clear of the deck, extents from the real hull ends
- automatic refinement boxes:  behind an immersed transom, around a propeller disk under the run

Each function returns the value and the rule that set it; the hydro stage stores the rules in
``params["mesh_sizes"]["derivation"]`` and ``params["domain"]["derivation"]``.  Pure functions: no Ansys.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

G = 9.81
N_LAMBDA = 45.0          # ITTC 7.5-03-02-03 / 04 minimum Kelvin wave resolution (>= 40-45 cells per wavelength)
N_LAMBDA_WAVE = 60.0     # ITTC 7.5-03-03-01 incident-wave streamwise resolution (lambda / 60)
N_HEIGHT_WAVE = 20.0     # ITTC 7.5-03-03-01 incident-wave vertical free-surface resolution (H / 20)
N_T, N_B = 18.0, 30.0    # hull faces over the draught and the beam (the Wigley demo has 18.8 and 30.1)
N_HEAD = 100.0           # free-surface first cells over the dynamic head V^2/2g (the Wigley demo has 107)


def wavelength(V: float, g: float = G) -> float:
    return 2.0 * math.pi * V * V / g


def head(V: float, g: float = G) -> float:
    return V * V / (2.0 * g)


def boi_size(boi_L: float, V_min: float, g: float = G, n_lambda: float = 33.0, floor_fraction: float = 0.4) -> Tuple[float, str]:
    """Cell size of the wave zone: the L-scaled value, or finer when the waves at the speed the mesh is sized for
    (``V_min``: the caller passes the highest speed of the run by default, the lowest on request) are short."""
    lam = wavelength(V_min, g)
    want = lam / n_lambda
    if want >= boi_L:
        return boi_L, f"L-scaled workshop value ({lam / boi_L:.0f} cells per wavelength at the speed the mesh is sized for)"
    floor = floor_fraction * boi_L
    if want >= floor:
        return want, f"wavelength at the speed the mesh is sized for / {n_lambda:g} (the L-scaled value would give {lam / boi_L:.0f} cells per wavelength)"
    return floor, (f"{floor_fraction:g} x the L-scaled value: {lam / floor:.0f} cells per wavelength at the speed the mesh is sized for "
                   f"(the {n_lambda:g} asked for would need {boi_L / want:.1f}x finer cells: narrow the speed range or accept it)")


def face_size(face_L: float, T: float, B: float, n_T: float = N_T, n_B: float = N_B, floor_fraction: float = 0.5) -> Tuple[float, str]:
    """Hull face size: the L-scaled value, or finer for a shallow or narrow hull."""
    cands = [(face_L, "L-scaled workshop value"), (T / n_T, f"draught / {n_T:g}"), (B / n_B, f"beam / {n_B:g}")]
    v, why = min(cands, key=lambda c: c[0])
    if v < floor_fraction * face_L:
        return floor_fraction * face_L, f"{floor_fraction:g} x the L-scaled value (limit; {why} would be finer)"
    return v, why


def min_size(min_L: float, face: float, feats: Optional[dict]) -> Tuple[float, str]:
    """Smallest surface size for the curvature / proximity functions: the face size, or a few cells on the
    immersed transom and the bulb."""
    base = min(min_L, face)
    cands = [(base, "L-scaled workshop value" if min_L <= face else "the hull face size")]
    tr = (feats or {}).get("transom") or {}
    if tr.get("present") and tr.get("immersed") and tr.get("immersion"):
        cands.append((float(tr["immersion"]) / 6.0, "transom immersion / 6"))
    bulb = (feats or {}).get("bulb") or {}
    if bulb.get("present") and bulb.get("area"):
        cands.append((math.sqrt(float(bulb["area"])) / 8.0, "bulb section size / 8"))
    v, why = min(cands, key=lambda c: c[0])
    lo = 0.25 * face
    return (lo, f"0.25 x the hull face size (limit; {why} would be finer)") if v < lo else (v, why)


def fs_first_height(h1_L: float, V_min: float, g: float = G, n_head: float = N_HEAD, *,
                    feats: Optional[dict] = None, n_layers: int = 25, growth: float = 1.05) -> Tuple[float, str]:
    """First cell height at the free surface: the L-scaled value, or finer when the waves are low,
    nudged slightly when an interface prism plane would graze an immersed transom or bulb edge (< 0.14 h_local)."""
    want = head(V_min, g) / n_head
    h1, why = (h1_L, "L-scaled workshop value") if want >= h1_L else (want, f"V_min^2/2g / {n_head:g} (low waves at the lowest speed)")
    if feats and h1 > 0.0 and int(n_layers) >= 3:
        z_targets: List[float] = []
        tr = feats.get("transom") or {}
        if tr.get("present") and tr.get("immersed") and float(tr.get("immersion") or 0.0) > 0.0:
            z_targets.append(abs(float(tr["immersion"])))
        bulb = feats.get("bulb") or {}
        if bulb.get("present") and bulb.get("z_centre") is not None and float(bulb["z_centre"]) < 0.0:
            z_targets.append(abs(float(bulb["z_centre"])))
        if z_targets:
            gr = max(float(growth), 1.0)
            nl = int(n_layers)

            def _min_clearance_frac(cand_h1: float) -> float:
                worst = 1.0
                z_cum = 0.0
                hk = cand_h1
                for _ in range(nl):
                    z_prev = z_cum
                    z_cum += hk
                    for zt in z_targets:
                        if z_prev - 0.2 * hk <= zt <= z_cum + 0.2 * hk:
                            worst = min(worst, abs(zt - z_prev) / hk, abs(z_cum - zt) / hk)
                    hk *= gr
                return worst

            if _min_clearance_frac(h1) < 0.14:
                best_h, best_c = h1, _min_clearance_frac(h1)
                for idx_f in range(29):
                    fac = 0.84 + 0.005 * idx_f
                    c_val = _min_clearance_frac(fac * h1)
                    if c_val > best_c:
                        best_h, best_c = fac * h1, c_val
                        if best_c >= 0.32:
                            break
                if best_h != h1:
                    h1 = best_h
                    why += " (nudged to avoid transom/bulb prism-layer sliver collision)"
    return h1, why


def fs_layers(h1: float, layers_cfg: int, growth: float, V_max: float, z_top: float, T: float, g: float = G,
              fraction: float = 0.44, adapt: bool = True) -> Tuple[int, float, str]:
    """Layer count and thickness of the free-surface prism band: at least fraction x V_max^2/2g, at most 0.8 of
    the air height and 0.9 of the draught."""
    def band(n: int) -> float:
        return h1 * n if abs(growth - 1.0) < 1e-12 else h1 * (growth ** n - 1.0) / (growth - 1.0)

    def layers_for(t: float) -> int:
        if abs(growth - 1.0) < 1e-12:
            return int(math.ceil(t / h1))
        return int(math.ceil(math.log(1.0 + t * (growth - 1.0) / h1) / math.log(growth)))

    n, why = int(layers_cfg), "configured layer count"
    target = fraction * head(V_max, g)
    if adapt and band(n) < target:
        n, why = layers_for(target), f"layers added to reach {fraction:g} x V_max^2/2g"
    limit = min(0.8 * z_top, 0.9 * T)
    if band(n) > limit:
        while n > 3 and band(n) > limit:
            n -= 1
        why = "layers removed: the band must fit in 0.8 of the air height and 0.9 of the draught"
    return n, band(n), why


def yplus_target(cfg_target: float, Re: float) -> Tuple[float, str]:
    """Target y+ of the hull's first cell: the configured value up to Re 1e7, rising to 300 at Re 1e9 (wall
    functions; a first cell of y+ 50 at full scale would cost a prism stack of 40 and more layers)."""
    if Re <= 1.0e7 or cfg_target < 5.0:                 # model scale, or a wall-resolved target the user asked for
        return float(cfg_target), "configured value"
    y = float(cfg_target) * (Re / 1.0e7) ** (math.log(6.0) / math.log(100.0))
    y = min(max(y, cfg_target), max(300.0, cfg_target))
    return y, f"scaled with the Reynolds number ({Re:.2g}): a wall-function first cell that the prism stack can still reach"


WAVE_WINDOW_START_L = 0.25        # the waves behind the hull are measured from 0.25 L behind the stern (past the near wake)
WAVE_WINDOW_MIN_WAVELENGTHS = 1.5  # ... over at least 1.5 wavelengths of undamped water (hullres.theory)

DOMAIN_PRESETS: Dict[str, Dict[str, float]] = {
    "ittc": {
        "upstream_L": 1.5,
        "downstream_L": 2.5,
        "half_width_L": 1.5,
        "depth_T": 6.0,
        "min_depth_L": 1.0,
        "air_height_T": 2.0,
        "min_air_L": 0.5,
    },
    "workshop": {
        "upstream_L": 0.5,
        "downstream_L": 1.0,
        "half_width_L": 1.5,
        "depth_T": 5.0,
        "min_depth_L": 0.0,
        "air_height_T": 1.0,
        "min_air_L": 0.0,
    },
}


def apply_domain_preset(dom_cfg: dict, preset: Optional[str] = None) -> dict:
    """Return a copy of ``dom_cfg`` with ``preset`` ('ittc' | 'workshop' | 'custom') applied."""
    out = dict(dom_cfg or {})
    name = str(preset if preset is not None else out.get("preset") or "custom").strip().lower()
    out["preset"] = name
    if name in DOMAIN_PRESETS:
        out.update(DOMAIN_PRESETS[name])
    return out


def effective_domain_cfg(dom_cfg: dict) -> dict:
    """Resolve missing or switched-preset keys of ``dom_cfg`` while preserving explicit user overrides."""
    eff = dict(dom_cfg or {})
    preset = str(eff.get("preset") or "").strip().lower()
    if preset in DOMAIN_PRESETS:
        target = DOMAIN_PRESETS[preset]
        other = DOMAIN_PRESETS["ittc" if preset == "workshop" else "workshop"]
        for k, v in target.items():
            if eff.get(k) is None:
                eff[k] = v
            elif preset != "ittc" and abs(float(eff[k]) - float(other[k])) <= 1e-12:
                eff[k] = v
    return eff


def behind_for_wave_window(L: float, lam: float, beach: dict, wavelengths: float) -> float:
    """The water behind the stern that leaves ``wavelengths`` Kelvin wavelengths of undamped waves between
    WAVE_WINDOW_START_L behind the stern and the start of the numerical beach, the beach included.  The beach
    (solver.numerical_beach) is min(beach wavelengths x lam, max_share_behind_stern x the water behind) long, so:
    the beach at its full length when that is at most its share, else the beach at its share."""
    nw = float(beach.get("wavelengths", 2.0))
    share = min(max(float(beach.get("max_share_behind_stern", 0.5)), 0.0), 0.95)
    need = WAVE_WINDOW_START_L * L + float(wavelengths) * lam
    full = need + nw * lam
    if share * full >= nw * lam:
        return full
    return need / (1.0 - share)


def domain_extents(dom_cfg: dict, L: float, T: float, bounds, V_max: float, g: float = G, face: Optional[float] = None,
                   symmetry: str = "half", auto: bool = True, beach: Optional[dict] = None) -> Tuple[Dict[str, float], Dict[str, str]]:
    """The domain box in the CFD frame.  ``bounds`` = [[x_fwd, y_min, z_keel], [x_aft, y_max, z_deck]] of the hull.
    beach: solver.numerical_beach; when it is on, the water behind the stern also holds domain.wave_window_wavelengths
    of undamped waves before the beach (so the wavelength can be measured), unless that is 0."""
    eff = effective_domain_cfg(dom_cfg)
    x_fwd, x_aft = min(-0.5 * L, float(bounds[0][0])), max(0.5 * L, float(bounds[1][0]))
    z_deck = float(bounds[1][2])
    why: Dict[str, str] = {}
    x_in = x_fwd - float(eff["upstream_L"]) * L
    why["x_in"] = f"{float(eff['upstream_L']):g} L ahead of the hull"
    down = float(eff["downstream_L"]) * L
    why["x_out"] = f"{float(eff['downstream_L']):g} L behind the hull"
    depth = float(eff["depth_T"]) * T
    why["z_bottom"] = f"{float(eff['depth_T']):g} T below the free surface"
    z_top = float(eff["air_height_T"]) * T
    why["z_top"] = f"{float(eff['air_height_T']):g} T above the free surface"
    if auto:
        min_depth_L = float(eff.get("min_depth_L", 0.0) or 0.0)
        if min_depth_L * L > depth:
            depth, why["z_bottom"] = min_depth_L * L, f"{min_depth_L:g} L below the free surface (ITTC deep water)"
        min_air_L = float(eff.get("min_air_L", 0.0) or 0.0)
        if min_air_L * L > z_top:
            z_top, why["z_top"] = min_air_L * L, f"{min_air_L:g} L above the free surface (ITTC air clearance)"
        lam, hd = wavelength(V_max, g), head(V_max, g)
        fn_max = V_max / math.sqrt(max(g * L, 1e-9)) if L > 0 else 0.0
        if fn_max > 0.58:
            # High-speed planing / semi-displacement cap: prevent Kelvin 2*pi*Fn^2*L from exploding domain > 10 L
            lam = min(lam, 2.0 * math.pi * (0.58 ** 2) * L)
            hd = min(hd, 0.5 * (0.65 ** 2) * L)
        if 1.5 * lam > down:
            down, why["x_out"] = 1.5 * lam, "1.5 wavelengths at the highest speed behind the hull"
        ww = float(eff.get("wave_window_wavelengths", 1.6) or 0.0)
        if beach is not None and beach.get("enabled", True) and ww > 0.0:
            b = behind_for_wave_window(L, lam, beach, ww)
            if b > down * (1.0 + 1e-9):
                down = b
                why["x_out"] = (f"{ww:g} wavelengths of undamped waves from {WAVE_WINDOW_START_L:g} L behind the stern to the numerical "
                                f"beach, then the beach ({b / L:.3g} L behind the hull at the highest speed)")
        if 0.5 * lam > depth:
            depth, why["z_bottom"] = 0.5 * lam, "half a wavelength at the highest speed (deep water)"
        if 1.5 * hd > z_top:
            z_top, why["z_top"] = 1.5 * hd, "1.5 x V_max^2/2g (room for the bow wave)"
        f_sz = float(face or 0.0)
        flush = abs(z_deck - z_top) <= 1e-5 * max(z_deck - float(bounds[0][2]), 1e-9)
        if not flush and (face is not None or z_deck > z_top) and z_deck > z_top - max(0.5 * T, 3.0 * f_sz):
            # never slice tall decks/sheer and never leave a 3-cell Venturi nozzle between the deck and the lid
            clear = max(1.0 * T, 6.0 * f_sz)
            z_top = max(z_top, z_deck + clear)
            why["z_top"] = f"{clear / T:.3g} T ({clear:.3g} m) above the deck (air clearance)" if T > 0 else "above the deck (air clearance)"
    y_max = float(eff["half_width_L"]) * L
    out = {"x_in": x_in, "x_out": x_aft + down, "y_min": -y_max if symmetry == "full" else 0.0, "y_max": y_max,
           "z_bottom": -depth, "z_top": z_top}
    return out, why


def auto_bois(feats: Optional[dict], propeller: Optional[dict], face: float, boi: float, V_max: float, g: float = G,
              full: bool = False, growth: float = 1.2) -> List[Dict[str, Any]]:
    """Refinement boxes the hull itself asks for (BOI dicts, CFD frame): the wake of an immersed transom, and a
    propeller disk that sits ahead of the stern end (under a transom run or inside a cruiser-stern aperture).
    A pointed stern whose disk sits behind the stern needs neither: its disk lies in the open wake, inside the wave-zone box."""
    out: List[Dict[str, Any]] = []
    tr = (feats or {}).get("transom") or {}
    L = float((feats or {}).get("LWL") or 1.0)
    has_immersed_transom = bool(tr.get("present") and tr.get("immersed"))
    if has_immersed_transom:
        lam, hd = wavelength(V_max, g), head(V_max, g)
        fn_max = V_max / math.sqrt(max(g * L, 1e-9)) if L > 0 else 0.0
        if fn_max > 0.58:
            # High-speed planing / semi-displacement cap: prevent Kelvin 2*pi*Fn^2*L from exploding domain > 10 L
            lam = min(lam, 2.0 * math.pi * (0.58 ** 2) * L)
            hd = min(hd, 0.5 * (0.65 ** 2) * L)
        x0, t_imm, half_b = float(tr["x"]), float(tr["immersion"]), 0.5 * float(tr.get("breadth") or 0.0)
        length = min(max(0.5 * lam, 4.0 * t_imm), 0.5 * L)
        y1 = half_b + 0.03 * L
        y0 = -y1 if full else -0.01 * L                          # past the centre plane, as the wave-zone box
        z0, z1 = -1.5 * t_imm, 0.5 * hd
        size = min(max(2.0 * face, t_imm / 6.0), boi)
        out.append({"name": "boi_transom", "shape": "box", "auto": True,
                    "center": [x0 + 0.5 * length - 0.25 * t_imm, 0.5 * (y0 + y1), 0.5 * (z0 + z1)],
                    "size": [length + 0.5 * t_imm, y1 - y0, z1 - z0], "size_mesh": size, "growth_rate": growth,
                    "rule": "behind the immersed transom: the hollow and the rooster tail"})
    x_aft = float(tr["x"]) if has_immersed_transom else 0.5 * L
    disks = propeller if isinstance(propeller, list) else ([propeller] if propeller else [])
    twin = len(disks) >= 2 or any(abs(float(d.get("y") or 0.0)) > 1e-9 for d in disks if d)
    for dk in disks:
        if not (dk and dk.get("diameter") and float(dk.get("x", x_aft + 1.0)) < x_aft):
            continue
        D, xp, yp, zp = float(dk["diameter"]), float(dk["x"]), float(dk.get("y") or 0.0), float(dk["z"])
        r = 0.65 * D
        py1 = yp + r
        py0 = (yp - r) if (full or yp - r > 0.0) else -0.01 * L
        name = "boi_propeller" if not twin else ("boi_propwake_stbd" if yp >= 0 else "boi_propwake_port")
        out.append({"name": name, "shape": "box", "auto": True,
                    "center": [xp, 0.5 * (py0 + py1), zp], "size": [1.0 * D, py1 - py0, 2.0 * r],
                    "size_mesh": min(max(D / 20.0, 0.5 * face), boi), "growth_rate": growth,
                    "rule": "around the propeller disk under the run: the nominal wake needs about 20 cells over the diameter"})
    return out


def incident_wave_sizing(
    boi_base: float = 1.0e9,
    h1_base: float = 1.0e9,
    wavelength_m: float = 1.0,
    wave_height_m: float = 0.0,
    *,
    cells_per_lambda: float = N_LAMBDA_WAVE,
    cells_per_height: float = N_HEIGHT_WAVE,
) -> Dict[str, Any]:
    """ITTC 7.5-03-03-01 Open-Channel incident-wave mesh sizing (``dx <= lambda / 60``, ``dz <= H / 20``)."""
    lam = max(float(wavelength_m), 1e-6)
    H = max(float(wave_height_m), 0.0)
    dx_wave = lam / max(float(cells_per_lambda), 1.0)
    boi_eff = min(float(boi_base), dx_wave)
    if H > 1e-9:
        dz_wave = H / max(float(cells_per_height), 1.0)
        h1_eff = min(float(h1_base), dz_wave)
        band_min = max(1.4 * H, 4.0 * h1_eff)
    else:
        dz_wave = float(h1_base)
        h1_eff = float(h1_base)
        band_min = 4.0 * h1_eff
    return {
        "boi_size": float(boi_eff),
        "prism_first_height": float(h1_eff),
        "min_band_thickness": float(band_min),
        "dx_wave_limit": float(dx_wave),
        "dz_wave_limit": float(dz_wave),
        "dx_wave_m": float(dx_wave),
        "dz_wave_m": float(dz_wave),
        "cells_per_lambda": float(lam / max(boi_eff, 1e-12)),
        "cells_per_height": float(H / max(h1_eff, 1e-12)) if H > 1e-9 else None,
        "rule": f"ITTC 7.5-03-03-01 incident wave sizing (lambda/{cells_per_lambda:g} = {dx_wave:.4g} m, H/{cells_per_height:g} = {dz_wave:.4g} m)",
    }
