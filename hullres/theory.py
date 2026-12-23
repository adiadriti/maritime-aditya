"""
theory.py — every theoretical and empirical result of a run beside its CFD counterpart.

The program computes many results from published methods besides the CFD: Holtrop and Mennen's resistance and its
components, the ITTC-57 friction line, the ITTC-78 extrapolation, the hydrostatics and stability, the Kelvin wave and
the bow-wave rise, the flat-plate boundary layer and the first cell for a y+, the set-up's estimates (cells, passes of
the water, blockage, depth), Holtrop's propulsion factors, actuator-disk (momentum) theory and the propeller designed
before the run.  This module collects them, each with the CFD value it can be compared with (when there is one), the
comparison and the source, in groups:

    collect(work, results, params, cfg) -> [{"id", "title", "intro", "rows": [{quantity, theory, cfd, compare, source}]}]
    write(work, ...)                    -> post/theory.json
    chapter(work, ...)                  -> the report chapter (the blocks of hullres.propulsion_report)

The comparisons are what the methods allow and say so: Holtrop's components are a regression over model tests and the
CFD splits the resistance into pressure and shear, which are not the same split; the actuator disk's ideal efficiency is
the upper limit an open propeller tends to; the set-up's estimates are estimates.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

G = 9.81


def _f(v) -> Optional[float]:
    try:
        x = float(v)
        return x if x == x and not isinstance(v, bool) else None
    except (TypeError, ValueError):
        return None


def _fmt(v, unit: str = "", fmt: str = "{:.4g}") -> str:
    x = _f(v)
    if x is None:
        return "—"
    return fmt.format(x) + (f" {unit}" if unit else "")


def _force(v) -> str:
    x = _f(v)
    if x is None:
        return "—"
    return f"{x / 1e3:.4g} kN" if abs(x) >= 1e4 else f"{x:.4g} N"


def _power(v) -> str:
    x = _f(v)
    if x is None:
        return "—"
    return f"{x / 1e6:.4g} MW" if abs(x) >= 1e7 else (f"{x / 1e3:.4g} kW" if abs(x) >= 1e3 else f"{x:.4g} W")


def _len(v) -> str:
    """A length in mm below a metre, else in m (a model's boundary layer and a ship's alike)."""
    x = _f(v)
    if x is None:
        return "—"
    return f"{x * 1e3:.4g} mm" if abs(x) < 1.0 else f"{x:.4g} m"


def _flag_false(v) -> bool:
    """A validity flag that says no (False, 0, 'no'); a missing flag is not a no."""
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("false", "no", "0")
    return not bool(v)


def _diff(cfd, theory) -> str:
    """'CFD 3.6 % below' / 'CFD 2.1 % above' / ''."""
    a, b = _f(cfd), _f(theory)
    if a is None or b is None or b == 0:
        return ""
    d = 100.0 * (a - b) / abs(b)
    return "the same" if abs(d) < 0.05 else f"CFD {abs(d):.1f} % {'above' if d > 0 else 'below'}"


def _ratio(cfd, theory, label: str = "CFD / theory") -> str:
    a, b = _f(cfd), _f(theory)
    if a is None or b is None or b == 0:
        return ""
    return f"{label} {a / b:.3f}"


def _row(quantity: str, theory: str, cfd: str = "—", compare: str = "", source: str = "") -> Dict[str, str]:
    return {"quantity": quantity, "theory": theory, "cfd": cfd, "compare": compare, "source": source}


def _read_json(p: Path) -> Optional[dict]:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


class _Run:
    """What a run folder holds (or what is given)."""

    def __init__(self, work, results=None, params=None, cfg=None):
        self.work = Path(work)
        self.results = results if results is not None else (_read_json(self.work / "post" / "resistance_results.json") or {})
        self.params = params if params is not None else (_read_json(self.work / "hydro" / "hull_params.json") or {})
        if cfg is None:
            try:
                import yaml

                cp = self.work / "config_run.yaml"
                cfg = yaml.safe_load(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
            except Exception:
                cfg = {}
        self.cfg = cfg or {}
        pw = self.results.get("powering") or {}
        if not pw.get("rpm"):
            pw = _read_json(self.work / "post" / "powering.json") or pw
        self.pw = pw if pw.get("rpm") is not None else {}
        self.design = self.results.get("propeller_design") or _read_json(self.work / "post" / "propeller_design.json") or {}
        if not (self.design or {}).get("factors"):
            self.design = _read_json(self.work / "post" / "propeller_design.json") or {}
        self.pre = (_read_json(self.work / "pre_run_propeller_design.json") or _read_json(self.work / "post" / "propeller_design_before_run.json")
                    or {})


# --------------------------------------------------------------------------------------------------------- measurements
def wavelength_behind(work: Path, L: float, guess: Optional[float] = None, end_xl: Optional[float] = None) -> Optional[Dict[str, float]]:
    """The wavelength of the CFD's wave cut along the centre line behind the hull (post/wave_profile_centreline_xl.csv, x/L
    from the stern towards the bow, negative behind it), from 0.25 L behind the stern to the end of the cut or to end_xl
    (where the numerical beach starts damping the waves), whichever comes first: the wavelength
    of the sine (with a mean and a linear trend) that fits the cut best, searched from 0.3 to 3 times the guess (else 0.05 L
    to 1.5 L).  Not measured, {"why": ...}, when there is no cut, when the free water in the window is shorter than 1.5
    wavelengths, or when the best fit explains less than half the cut's variance."""
    p = Path(work) / "post" / "wave_profile_centreline_xl.csv"
    if not p.is_file() or not L:
        return {"why": "this run has no centre-line cut"}
    try:
        import numpy as np

        r = np.array(sorted((float(a), float(b)) for a, b in list(csv.reader(p.open(encoding="utf-8")))[1:]))
    except Exception as exc:
        return {"why": f"the centre-line cut could not be read ({type(exc).__name__})"}
    if r.ndim != 2 or len(r) < 8:
        return {"why": "the centre-line cut has too few points"}
    x, z = r[:, 0], r[:, 1]
    from .autosize import WAVE_WINDOW_MIN_WAVELENGTHS as N_MIN, WAVE_WINDOW_START_L as START

    lo = x.min() + 0.02 if end_xl is None else max(x.min() + 0.02, float(end_xl))
    m = (x <= -START) & (x >= lo)
    xs, zs = x[m], z[m]
    where = "before the numerical beach" if end_xl is not None else "behind the stern"
    free = max(0.0, -START - lo) * L
    if guess and free < N_MIN * guess:
        return {"why": f"the free water {where} from {START:g} L is {free:.3g} m, {free / guess:.2g} wavelength; {N_MIN:g} are needed "
                       "(domain.wave_window_wavelengths lengthens the domain for it)"}
    if len(xs) < 12:
        return {"why": f"too few points of the cut {where}"}
    g = (guess / L) if guess else None
    lams = np.linspace(0.3 * g, 3.0 * g, 1200) if g else np.linspace(0.05, 1.5, 1200)
    var = float(np.sum((zs - zs.mean()) ** 2)) or 1.0
    best = None
    for lam in lams:
        k = 2.0 * np.pi / lam
        A = np.c_[np.cos(k * xs), np.sin(k * xs), np.ones_like(xs), xs]
        c, *_ = np.linalg.lstsq(A, zs, rcond=None)
        res = float(np.sum((A @ c - zs) ** 2))
        if best is None or res < best[0]:
            best = (res, float(lam), float(np.hypot(c[0], c[1])))
    span = float(xs.max() - xs.min())
    r2 = 1.0 - best[0] / var
    if span < N_MIN * best[1]:
        return {"why": f"the cut {where} is {span * L:.3g} m, shorter than {N_MIN:g} of its best-fitting wavelength"}
    if r2 < 0.5:
        return {"why": f"the cut {where} is not wave-like (the best sine explains {100 * r2:.0f} % of it)"}
    return {"wavelength_m": best[1] * L, "amplitude_m": best[2] * L, "fit_r2": r2, "from_xl": float(xs.min()), "to_xl": float(xs.max()),
            "beach": end_xl is not None}


def beach_start_xl(work: Path, L: float) -> Optional[float]:
    """Where the run's numerical beach starts, in the wave cut's x/L from the stern (negative behind it), when Fluent took
    the beach (solver/solver_manifest.json); None without one."""
    m = _read_json(Path(work) / "solver" / "solver_manifest.json") or {}
    b = m.get("numerical_beach") or {}
    x0 = _f(b.get("x_start_effective"))
    x0 = x0 if x0 is not None else _f(b.get("x_start"))
    if not b.get("enabled") or x0 is None or not L:
        return None
    return (0.5 * L - x0) / L                 # the cut's x/L: (L/2 - x) / L, midship at x = 0


def boundary_layer(work: Path) -> List[Dict[str, float]]:
    """The CFD's boundary-layer thickness delta99 at the stations of the flow field against the flat-plate value there."""
    p = Path(work) / "post" / "flowfield.npz"
    if not p.is_file():
        return []
    try:
        import numpy as np

        from .flow_views import delta99

        f = np.load(p, allow_pickle=True)
        S, U, fr, dfp = (np.asarray(f[k], dtype=float) for k in ("bl_s", "bl_u", "bl_f", "bl_delta_flat_plate"))
        return [{"x_over_L": float(fr[i]), "flat_plate_m": float(dfp[i]), "delta99_m": float(delta99(S[i], U[i]))} for i in range(len(fr))]
    except Exception:
        return []


# ---------------------------------------------------------------------------------------------------------------- groups
def _resistance(run: _Run) -> Optional[Dict[str, Any]]:
    hm = run.results.get("holtrop_mennen") or run.params.get("holtrop_mennen") or {}
    fs = run.results.get("full_ship") or {}
    if not hm:
        return None
    V = _f(hm.get("speed")) or _f((run.params.get("speed") or {}).get("V"))
    rho = _f(fs.get("rho")) or _f(((run.params.get("fluids") or {}).get("water") or {}).get("rho")) or 998.2
    S = _f(fs.get("wetted_area")) or _f(hm.get("S"))
    q = 0.5 * rho * V * V if V else None
    n = hm.get("notes") or {}
    RT, RA = _f(hm.get("R_T")), (_f(hm.get("R_A")) or 0.0)
    # the CFD of a smooth hull has no correlation allowance: compare it with Holtrop's total without R_A (at model scale
    # R_A is normally 0 in the total; at full scale it is the ship's roughness and correlation allowance)
    f0 = ((RT - RA) / RT) if (RT and RA) else 1.0
    no_ra = " (without R_A)" if RA else ""
    RT0, CT0, PE0 = (RT * f0 if RT else None), ((_f(hm.get("C_T")) or 0.0) * f0 or None), ((_f(hm.get("P_E")) or 0.0) * f0 or None)
    rows = [_row("Total resistance R_T" + no_ra, _force(RT0), _force(fs.get("R_total")), _diff(fs.get("R_total"), RT0),
                 "Holtrop and Mennen (1984)" + (", less the correlation allowance" if RA else "") + "; CFD: the force on the hull"),
            _row("Total resistance coefficient C_T" + no_ra, _fmt(CT0, fmt="{:.5f}"), _fmt(fs.get("C_T"), fmt="{:.5f}"),
                 _diff(fs.get("C_T"), CT0), "C_T = R_T / (½ ρ V² S)"),
            _row("Effective power P_E" + no_ra, _power(PE0), _power(fs.get("P_E")), _diff(fs.get("P_E"), PE0), "R_T V"),
            _row("Friction of the flat plate R_F (ITTC-57)", _force(hm.get("R_F")), "shear on the hull " + _force(fs.get("R_viscous")),
                 _ratio(fs.get("R_viscous"), hm.get("R_F"), "shear / R_F"),
                 "the CFD's shear includes the hull form's effect on the friction (part of 1 + k)"),
            _row("Form factor 1 + k₁", _fmt(hm.get("one_plus_k1"), fmt="{:.4f}"), "used: " + _fmt(fs.get("one_plus_k"), fmt="{:.4f}"),
                 "", "Holtrop's regression; the value the run's extrapolation used: " + str(((run.results.get("ittc78") or {}).get("one_plus_k_source")) or "Holtrop")),
            _row("Wave-making R_W", _force(hm.get("R_W")), "in the pressure", "", "Holtrop and Mennen"),
            _row("Immersed transom R_TR", _force(hm.get("R_TR")), "in the pressure", "", "Holtrop and Mennen"),
            _row("Bulbous bow R_B", _force(hm.get("R_B")), "in the pressure", "", "Holtrop and Mennen"),
            _row("Appendages R_APP", _force(hm.get("R_APP")), "—", "", "Holtrop and Mennen (none modelled)"),
            _row("Correlation allowance R_A", _force(hm.get("R_A")), "—", "",
                 ("Holtrop and Mennen, in its total R_T " + _force(RT) + "; the CFD of a smooth hull has none, so the rows above leave it out")
                 if RA else "not in Holtrop's total (holtrop.include_correlation_allowance, normally off for a model)")]
    cw = _f(fs.get("C_W_estimate"))
    k_used = _f(fs.get("one_plus_k"))
    if q and S and cw is not None and k_used is not None and _f(hm.get("R_F")) is not None and _f(hm.get("R_T")) is not None:
        resid = float(hm["R_T"]) - k_used * float(hm["R_F"]) - float(_f(hm.get("R_A")) or 0.0)
        src = str(((run.results.get("ittc78") or {}).get("one_plus_k_source")) or "Holtrop")
        rows.append(_row("Residuary resistance (wave, transom, bulb, appendages)", _force(resid), _force(cw * q * S),
                         _diff(cw * q * S, resid), f"both less (1 + k) R_F with the 1 + k the run used ({k_used:.4f}, {src}): theory "
                         "R_T − (1 + k) R_F − R_A (with Holtrop's own 1 + k₁ this is R_W + R_TR + R_B + R_APP); CFD (C_T − (1 + k) C_F,ITTC-57) ½ ρ V² S"))
    if _f(hm.get("R_T")) is not None and _f(hm.get("R_F")) is not None:
        non_fric = float(hm["R_T"]) - float(hm["R_F"]) - float(_f(hm.get("R_A")) or 0.0)
        rows.append(_row("Everything but the flat-plate friction", _force(non_fric), "pressure " + _force(fs.get("R_pressure")),
                         _diff(fs.get("R_pressure"), non_fric), "Holtrop: k₁ R_F + R_W + R_B + R_TR + R_APP; CFD: the pressure force "
                         "(not the same split: the form's friction increase is in the CFD's shear)"))
    flags = [k for k in ("valid_cp_range", "valid_L_over_B", "valid_B_over_T", "valid_fn_range") if k in n]
    if flags:
        bad = [k.replace("valid_", "").replace("_", " ") for k in flags if _flag_false(n.get(k))]
        rows.append(_row("Inside Holtrop's data", "yes" if not bad else "no: " + ", ".join(bad), "—", "",
                         "C_P, L/B, B/T and Fn against the ranges of the regression"))
    cv = (run.results.get("convergence") or {}).get("engineering") or {}
    unsettled = (not run.pw.get("settled")) if run.pw else (bool(cv) and not cv.get("converged"))
    L = _f((run.params.get("hydrostatics") or {}).get("LWL"))
    return {"id": "theory-resistance", "title": "Resistance at the speed of the run",
            "intro": f"Holtrop and Mennen's statistical method against the CFD for the hull as run (L {_len(L)}), at {_fmt(V, 'm/s')}, "
                     f"Fn {_fmt(hm.get('fn'), fmt='{:.4f}')}, "
                     f"Re {_fmt(hm.get('re'), fmt='{:.3g}')}."
                     + (" The CFD drag is not physical (zero or negative): the run diverged or stopped too early, so its "
                        "comparisons mean nothing." if (_f(fs.get("R_total")) is not None and float(fs["R_total"]) <= 0.0)
                        else (" The run's drag had not settled by its criterion: the CFD column is not final." if unsettled else "")),
            "rows": rows}


def _friction(run: _Run) -> Optional[Dict[str, Any]]:
    fs = run.results.get("full_ship") or {}
    if _f(fs.get("C_F_ittc57")) is None:
        return None
    rows = [_row("Friction coefficient C_F", _fmt(fs.get("C_F_ittc57"), fmt="{:.5f}"), _fmt(fs.get("C_F"), fmt="{:.5f}"),
                 _ratio(fs.get("C_F"), fs.get("C_F_ittc57")), "ITTC-57 line 0.075 / (log₁₀ Re − 2)²; CFD: the shear force over ½ ρ V² S")]
    return {"id": "theory-friction", "title": "Friction", "intro": "The friction line the extrapolation uses against the shear the CFD computes.",
            "rows": rows}


def _ittc78(run: _Run) -> Optional[Dict[str, Any]]:
    e = run.results.get("ittc78") or {}
    if not e or not _f(e.get("scale")):
        return None
    rm = str(e.get("roughness_method") or "1978")
    rm_src = "ITTC 2021 (Townsin form, k_s and Re_S)" if rm == "2021" else "ITTC-78 (Bowden-Davison form, k_s given)"
    rows = [_row("Scale λ", _fmt(e.get("scale"), fmt="{:g}")),
            _row("Ship speed V_S", _fmt(e.get("speed_ship"), "m/s"), source="V_M √λ (the same Froude number)"),
            _row("Model friction C_FM (ITTC-57)", _fmt(e.get("C_FM"), fmt="{:.5f}"), source=f"Re_M {_fmt(e.get('Re_model'), fmt='{:.3g}')}"),
            _row("Residuary C_R = C_TM − (1 + k) C_FM", "—", _fmt(e.get("C_R"), fmt="{:.5f}"), source="from the CFD's C_TM"),
            _row("Ship friction C_FS (ITTC-57)", _fmt(e.get("C_FS"), fmt="{:.5f}"), source=f"Re_S {_fmt(e.get('Re_ship'), fmt='{:.3g}')}"),
            _row("Roughness allowance ΔC_F", _fmt(e.get("delta_C_F"), fmt="{:.5f}"), source=rm_src),
            _row("Correlation allowance C_A", _fmt(e.get("C_A"), fmt="{:.5f}"), source="ITTC 2021 correlation" if rm == "2021" else "ITTC-78 as configured"),
            _row("Air resistance C_AA", _fmt(e.get("C_AA"), fmt="{:.5f}"), source=str(e.get("air_note") or "")[:120]),
            _row("Ship's total C_TS", "—", _fmt(e.get("C_TS"), fmt="{:.5f}"), source="(1 + k) C_FS + ΔC_F + C_A + C_R + C_AA")]
    try:
        from . import naval_arch as na
        from . import propdesign

        b = propdesign.basis(None, run.params, run.cfg)
        h = b.get("holtrop") or {}
        rows.append(_row("Ship's resistance R_TS", _force(h.get("R_T")), _force(e.get("R_TS")), _diff(e.get("R_TS"), h.get("R_T")),
                         "theory: Holtrop and Mennen at the ship; CFD: ITTC-78 from the model's CFD"))
        rows.append(_row("Ship's effective power P_ES", _power(h.get("P_E")), _power(e.get("P_E_ship")), _diff(e.get("P_E_ship"), h.get("P_E")),
                         "R_TS V_S"))
        hyd_p = run.params.get("hydrostatics") or {}
        vol_m = _f(hyd_p.get("VOLM"))
        lam_s = _f(e.get("scale")) or 1.0
        rho_s = _f(e.get("rho_ship")) or 1026.021
        vs = _f(e.get("speed_ship"))
        rts = _f(e.get("R_TS"))
        if vol_m and vs and rts:
            disp_s_t = (vol_m * (lam_s ** 3) * rho_s) / 1000.0
            p_ds = _f((run.pw.get("ship") or {}).get("P_DS"))
            adm = na.admiralty_and_peer_benchmark(
                disp_t=disp_s_t,
                speed_ship_ms=vs,
                R_TS_N=rts,
                P_D_ship_W=p_ds,
                R_peer_N=_f(h.get("R_T")),
            )
            rows.append(
                _row(
                    "Admiralty coefficient C_Adm",
                    _fmt(adm.get("admiralty_peer_ref"), fmt="{:.1f}"),
                    _fmt(adm.get("admiralty_coeff"), fmt="{:.1f}"),
                    (f"Grade {adm['grade']} ({adm['grade_label']})" if adm.get("grade") else ""),
                    f"Δ^(2/3) V_kn³ / P_D,kW ({adm['P_D_source']})",
                )
            )
    except Exception:
        rows.append(_row("Ship's resistance R_TS", "—", _force(e.get("R_TS")), "", "ITTC-78 from the model's CFD"))
    return {"id": "theory-ittc78", "title": "From the model to the ship (ITTC-78)",
            "intro": "The ITTC-78 extrapolation of the CFD resistance, term by term; Holtrop and Mennen's ship estimate beside it.",
            "rows": rows}


def _waves(run: _Run) -> Optional[Dict[str, Any]]:
    sp = run.params.get("speed") or {}
    V = _f(sp.get("V"))
    L = _f((run.params.get("hydrostatics") or {}).get("LWL"))
    if not V or not L:
        return None
    g = _f(run.params.get("gravity")) or G
    lam = 2.0 * math.pi * V * V / g
    beach = beach_start_xl(run.work, L)
    meas = wavelength_behind(run.work, L, lam, beach)
    if not (meas or {}).get("wavelength_m"):
        meas_why, meas = (meas or {}).get("why"), None
    else:
        meas_why = None
    head = V * V / (2.0 * g)
    wp = run.results.get("wave_profile") or {}
    rows = [_row("Froude number Fn", _fmt(V / math.sqrt(g * L), fmt="{:.4f}"), source="V / √(g L)"),
            _row("Transverse wavelength", _fmt(lam, "m"), _fmt((meas or {}).get("wavelength_m"), "m"), _diff((meas or {}).get("wavelength_m"), lam),
                 "Kelvin: 2π V² / g; CFD: the sine fitting the centre-line cut best"
                 + (f", {-meas['to_xl']:.2f} to {-meas['from_xl']:.2f} L behind the stern"
                    + (" (up to the numerical beach)" if meas.get("beach") else "") + f", fit R² {meas['fit_r2']:.2f}" if meas
                    else f" (not measured: {meas_why or 'no cut'})")),
            _row("Kelvin wedge half-angle", "19.47°", "the wave plan", "", "arcsin(1/3), any speed in deep water"),
            _row("Bow-wave rise", _fmt(head, "m"), _fmt(wp.get("z_max"), "m") + " (highest on the hull)", _ratio(wp.get("z_max"), head, "CFD / (V²/2g)"),
                 "the stagnation head V² / 2g, an upper estimate of the rise at the stem")]
    tr = run.results.get("transom") or {}
    if tr.get("present"):
        rows.append(_row("Transom Froude number Fn_T", _fmt(tr.get("Fn_T"), fmt="{:.3g}"), "", "",
                         "V / √(g T_transom) with the transom's immersion at rest"))
        wet = _f(tr.get("wetted_height"))
        rows.append(_row("Transom flow", str(tr.get("regime_expected") or "—"),
                         (f"wetted height {_len(wet)} of {_len(_f(tr.get('immersion_at_rest')) or 0)} immersed" if wet is not None else "—"),
                         "", "expected from Fn_T (hullres.features): wet below 2.5, dry above 4.5, partly wet between"))
    depth = None
    d = run.params.get("domain") or {}
    if _f(d.get("z_bottom")) is not None:
        depth = -float(d["z_bottom"])
        rows.append(_row("Depth Froude number Fn_h", _fmt(V / math.sqrt(g * depth), fmt="{:.3f}"), "", "",
                         "V / √(g h) of the domain's depth: below about 0.5 the water is deep for the waves"))
    return {"id": "theory-waves", "title": "Waves", "intro": "Linear (Kelvin) wave theory against the CFD's free surface.", "rows": rows}


def _boundary(run: _Run) -> Optional[Dict[str, Any]]:
    rows = []
    for b in boundary_layer(run.work):
        rows.append(_row(f"Boundary layer at {b['x_over_L']:.2f} L from the bow", _len(b["flat_plate_m"]),
                         _len(b["delta99_m"]) + " (δ99)", _ratio(b["delta99_m"], b["flat_plate_m"]),
                         "flat plate: 0.37 x Re_x^-0.2"))
    pd = run.results.get("prism_design") or {}
    yp = ((run.results.get("yplus") or {}).get("stats")) or {}
    h1 = _f(pd.get("first_height"))
    wq = None
    if pd and all(_f(pd.get(k)) for k in ("speed", "length", "rho", "mu")):
        from . import yplus as yp_mod

        wq = (float(pd["speed"]), float(pd["length"]), float(pd["rho"]), float(pd["mu"]))
        if _f(pd.get("target_yplus")):
            th1 = yp_mod.first_height_for_yplus(float(pd["target_yplus"]), *wq)
            rows.append(_row("First cell height on the hull", _len(th1), "mesh: " + _len(h1), _diff(h1, th1),
                             f"flat plate (hullres.yplus): u_τ = V √(C_F,ITTC-57 / 2), h₁ = 2 y+ ν / u_τ for y+ {_fmt(pd.get('target_yplus'), fmt='{:g}')}"))
    if yp:
        pred = None
        if wq and h1:
            from . import yplus as yp_mod

            pred = yp_mod.yplus_for_first_height(h1, *wq)
        rows.append(_row("Wall y+ (area-weighted mean)", _fmt(pred if pred is not None else yp.get("target"), fmt="{:.3g}"),
                         _fmt(yp.get("area_weighted_mean"), fmt="{:.3g}"),
                         _diff(yp.get("area_weighted_mean"), pred if pred is not None else yp.get("target"))
                         + f"; {100 * (_f(yp.get('fraction_in_band')) or 0):.0f} % of the hull in the band",
                         "theory: the flat plate's y+ at the mesh's first cell (target " + _fmt(yp.get("target"), fmt="{:g}") + "); CFD: on the hull"))
    if not rows:
        return None
    return {"id": "theory-boundary", "title": "Boundary layer and wall",
            "intro": "The flat-plate estimates the mesh was sized with against what the CFD computed.", "rows": rows}


def _setup(run: _Run) -> Optional[Dict[str, Any]]:
    rows = []
    p = run.params
    actual = _f((run.results.get("mesh") or {}).get("cell_count"))
    try:
        from .checks import estimate_cell_count

        est = estimate_cell_count(p)
        rows.append(_row("Cell count", f"{est['total'] / 1e6:.3g} M (estimate)", f"{actual / 1e6:.3g} M" if actual else "—",
                         _diff(actual, est["total"]), "the set-up's estimate from the BOIs, the core and the prism stacks"))
    except Exception:
        pass
    it = _f(run.results.get("iterations"))
    try:
        from . import budget

        if it and (p.get("domain") or {}).get("x_in") is not None:
            ts = budget.pseudo_time_step(p, run.cfg)
            n = budget.hull_flow_throughs(p, run.cfg, int(it))
            cv = (run.results.get("convergence") or {}).get("engineering") or {}
            if run.pw:                                        # a self-propelled run: its drag history holds the disk's loads too
                said = "the self-propulsion point settled" if run.pw.get("settled") else "the self-propulsion point had not settled"
            elif cv.get("converged") and cv.get("iteration") is not None:
                said = f"the drag settled by iteration {int(cv['iteration'])}"
            elif cv:
                said = "the drag had not settled by the criterion"
            else:
                said = "—"
            rows.append(_row("Passes of the water past the hull", f"{n:.0f} in {int(it)} iterations (estimate)", said, "",
                             f"pseudo time step about {ts['dt']:.3g} s (Fluent's automatic rule, limited by {ts['limited_by']})"))
    except Exception:
        pass
    hyd, d = p.get("hydrostatics") or {}, p.get("domain") or {}
    try:
        y0, y1 = float(d.get("y_min", 0.0) or 0.0), float(d["y_max"])
        width = y1 - y0
        half = y0 >= -1e-6 * width                            # a half domain starts at the centre plane
        A_w = (2.0 if half else 1.0) * width * (-float(d["z_bottom"]))
        rows.append(_row("Blockage (midship area / water section)", f"{100 * float(hyd['AM']) / A_w:.2f} %", "", "",
                         "below about 1 % the domain's sides and bottom do not speed the flow up"))
    except Exception:
        pass
    if not rows:
        return None
    return {"id": "theory-setup", "title": "The set-up's estimates against the run", "intro": "What the set-up estimated before the run, "
            "and what the run did.", "rows": rows}


def _propulsion(run: _Run) -> Optional[Dict[str, Any]]:
    pw = run.pw
    fac = (run.design.get("factors") or {}).get("holtrop") or (run.pre.get("factors") or {}).get("holtrop") or {}
    if not pw and not fac:
        return None
    rows = []
    nom = _f((run.results.get("nominal_wake") or {}).get("w_nominal"))
    if fac:
        rows.append(_row("Effective wake w", _fmt(fac.get("w"), fmt="{:.4f}"), _fmt(pw.get("w_T"), fmt="{:.4f}") if pw else "—",
                         _diff(pw.get("w_T"), fac.get("w")) if pw else "", str(fac.get("method") or "Holtrop") + "; CFD: thrust identity"))
        if nom is not None:
            rows.append(_row("Nominal wake (towed hull, at the disk)", "—", _fmt(nom, fmt="{:.4f}"), "", "CFD: the axial velocity over the disk"))
        rows.append(_row("Thrust deduction t", _fmt(fac.get("t"), fmt="{:.4f}"), _fmt(pw.get("t"), fmt="{:.4f}") if pw else "—",
                         _diff(pw.get("t"), fac.get("t")) if pw else "", str(fac.get("method") or "Holtrop")))
        rows.append(_row("Relative rotative efficiency η_R", _fmt(fac.get("eta_R"), fmt="{:.4f}"), _fmt(pw.get("eta_R"), fmt="{:.4f}") if pw else "—",
                         "", "CFD: 1 by construction (a disk loaded from the open-water curve)"))
        if _f(fac.get("t")) is not None and _f(fac.get("w")) is not None:
            eh = (1 - float(fac["t"])) / (1 - float(fac["w"]))
            rows.append(_row("Hull efficiency η_H", _fmt(eh, fmt="{:.4f}"), _fmt(pw.get("eta_H"), fmt="{:.4f}") if pw else "—",
                             _diff(pw.get("eta_H"), eh) if pw else "", "(1 − t) / (1 − w)"))
    if pw and _f(pw.get("T")) and _f(pw.get("V_A")):
        from . import propeller as pr

        rho = _f(((run.params.get("fluids") or {}).get("water") or {}).get("rho")) or 998.2
        D = _f(pw.get("D")) or _f((run.params.get("propeller") or {}).get("diameter"))
        hub = _f((run.params.get("propeller") or {}).get("hub_diameter"))
        hr = (hub / D) if (hub and D) else 0.18
        T, VA = float(pw["T"]), float(pw["V_A"])
        A0 = math.pi * D * D / 4.0
        CT = T / (0.5 * rho * VA * VA * A0)
        eta_i = 2.0 / (1.0 + math.sqrt(1.0 + CT))
        rows.append(_row("Thrust loading C_Th = T / (½ ρ V_A² A₀)", _fmt(CT, fmt="{:.3f}"), "", "", "each propeller, at the self-propulsion point"))
        rows.append(_row("Ideal (actuator-disk) efficiency η_i", _fmt(eta_i, fmt="{:.4f}"), "η₀ " + _fmt(pw.get("eta_0"), fmt="{:.4f}"),
                         _ratio(pw.get("eta_0"), eta_i, "η₀ / η_i"), "momentum theory 2 / (1 + √(1 + C_Th)): the limit no real propeller reaches"))
        A = A0 * (1.0 - hr * hr)
        w0 = 0.5 * (-VA + math.sqrt(VA * VA + 2.0 * T / (rho * A)))
        rows.append(_row("Induced axial velocity at the disk", _fmt(w0, "m/s") + f" ({100 * w0 / VA:.1f} % of V_A)", "", "",
                         "momentum theory: T = 2 ρ A w (V_A + w)"))
        try:
            off = -float(pw.get("inflow_offset_over_D") or 0.5) * D
            wi = pr.induced_annulus_mean(T, rho, 0.5 * D, hr, VA, off)
            rows.append(_row("Induced velocity at the inflow plane", _fmt(wi, "m/s"), "taken off the plane's reading", "",
                             f"vortex cylinders, {abs(off) / D:.2f} D ahead: what the run subtracts to get V_A"))
        except Exception:
            pass
    pre = run.pre.get("recommended") or {}
    ship = pw.get("ship") or {}
    if pre and ship:
        rows.append(_row("Ship's rate of revolutions", _fmt(pre.get("rpm"), "rpm"), _fmt(ship.get("rpm"), "rpm"), _diff(ship.get("rpm"), pre.get("rpm")),
                         "theory: the propeller designed before the run (Holtrop); CFD: ITTC-78 from the self-propulsion point"))
        rows.append(_row("Ship's delivered power P_DS (total)", _power(pre.get("P_D_W")), _power(ship.get("P_DS")), _diff(ship.get("P_DS"), pre.get("P_D_W")),
                         "the same two bases"))
    if not rows:
        return None
    return {"id": "theory-propulsion", "title": "Propulsion", "intro": "Holtrop's propulsion factors and momentum (actuator-disk) theory "
            "against the CFD's self-propulsion point.", "rows": rows}


def _hydrostatics(run: _Run) -> Optional[Dict[str, Any]]:
    h = run.params.get("hydrostatics") or run.results.get("hydrostatics") or {}
    if not h:
        return None
    st = (run.results.get("stability") or (run.params.get("stability") or {})).get("static") or {}
    rows = [_row("Displacement Δ", _fmt((_f(h.get("DISP")) or 0) / 1e3, "t")), _row("Displaced volume", _fmt(h.get("VOLM"), "m³")),
            _row("Block coefficient C_B", _fmt(h.get("CB"), fmt="{:.4f}")), _row("Prismatic C_P", _fmt(h.get("CP"), fmt="{:.4f}")),
            _row("Midship C_M", _fmt(h.get("CM"), fmt="{:.4f}")), _row("Waterplane C_WP", _fmt(h.get("CWP"), fmt="{:.4f}")),
            _row("LCB", _fmt(h.get("LCB_pct"), "% L", "{:.3g}")), _row("KB", _fmt(h.get("VCB"), "m")),
            _row("BM_T / BM_L", f"{_fmt(h.get('BMT'), 'm')} / {_fmt(h.get('BML'), 'm')}"),
            _row("KM_T", _fmt(h.get("KMT"), "m")), _row("Wetted surface S", _fmt(h.get("WSA"), "m²"))]
    if st and (_f(st.get("GM_T")) is not None or _f(st.get("GM_L")) is not None):
        rows.append(_row("GM_T / GM_L", f"{_fmt(st.get('GM_T'), 'm')} / {_fmt(st.get('GM_L'), 'm')}", source="KG as given (else not computed)"))
    att = run.results.get("attitude_estimate") or {}
    if att:
        rows.append(_row("Sinkage and trim at speed", "0 (captive)", f"sinkage {_fmt((_f(att.get('sinkage_m')) or 0) * 1e3, 'mm')}, trim "
                         f"{_fmt(att.get('trim_deg'), '°', '{:.3g}')}", "", "the linear hydrostatic response to the CFD's force and moment"))
    return {"id": "theory-hydrostatics", "title": "Hydrostatics and stability", "intro": "The hydrostatics at the design waterline (the closed hull integrated); "
            "the CFD's counterpart is only the attitude its forces imply.", "rows": rows}


def _sweep(run: _Run) -> Optional[Dict[str, Any]]:
    s = _read_json(run.work / "sweep" / "sweep_results.json") or {}
    rows_s = sorted(s.get("rows") or [], key=lambda r: r.get("V_ms") or 0)
    if not rows_s:
        return None
    p = run.params
    h = p.get("hydrostatics") or {}
    rows = []
    try:
        from . import naval_arch as na

        w = (p.get("fluids") or {}).get("water") or {}
        gr = p.get("gravity")
        g = float(gr.get("g", G) if isinstance(gr, dict) else (gr or G))
        hc = (run.cfg.get("holtrop") or {})
        hin = na.holtrop_input(h, p.get("features"), hc, float(w["rho"]), float(w["mu"]), g)
        ca = bool(hc.get("include_correlation_allowance", False))
    except Exception:
        hin = None
    for r in rows_s:
        V = _f(r.get("V_ms"))
        th = na.holtrop_resistance(hin, V, include_correlation_allowance=ca).R_T if (hin is not None and V) else r.get("holtrop_R_T_N")
        rows.append(_row(f"R_T at {V:.4g} m/s (Fn {_fmt(r.get('Fn'), fmt='{:.3f}')})", _force(th), _force(r.get("R_T_N")), _diff(r.get("R_T_N"), th),
                         "Holtrop and Mennen with the transom and bulb found on the hull"))
    return {"id": "theory-sweep", "title": "Resistance curve (speed sweep)",
            "intro": "Holtrop and Mennen's resistance at every speed of the sweep beside the CFD's.", "rows": rows}


INTRO = ("Every result the program computes from published methods, beside the CFD value it can be compared with. The "
         "comparisons are what the methods allow: Holtrop and Mennen's components come from a regression over model tests, and "
         "the CFD splits the resistance into pressure and shear, which is not the same split; the actuator disk's ideal "
         "efficiency is a limit no real propeller reaches; the set-up's figures are estimates. A large difference is a "
         "finding to look at, not by itself an error of either.")


GROUPS = (_resistance, _friction, _ittc78, _waves, _boundary, _setup, _propulsion, _hydrostatics, _sweep)


def collect(work, results: Optional[dict] = None, params: Optional[dict] = None, cfg: Optional[dict] = None) -> List[Dict[str, Any]]:
    run = _Run(work, results, params, cfg)
    out = []
    for fn in GROUPS:
        try:
            g = fn(run)
        except Exception as exc:                              # a group that fails says so; the others stay
            g = {"id": f"theory-{fn.__name__.strip('_')}", "title": fn.__name__.strip("_").capitalize(), "intro": f"Not made: {type(exc).__name__}: {exc}",
                 "rows": []}
        if g:
            out.append(g)
    return out


def write(work, results: Optional[dict] = None, params: Optional[dict] = None, cfg: Optional[dict] = None) -> Optional[Path]:
    groups = collect(work, results, params, cfg)
    if not groups:
        return None
    p = Path(work) / "post" / "theory.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"groups": groups}, indent=1, ensure_ascii=False), encoding="utf-8")
    return p


def chapter(work, results: Optional[dict] = None, params: Optional[dict] = None, cfg: Optional[dict] = None,
            deck: bool = False) -> List[Dict[str, Any]]:
    """The report chapter: one section per group, its table (quantity, theory, CFD, comparison, source).  For the deck
    (deck=True) a group's introduction is the table's title, so it is the slide's subtitle, not a slide of its own."""
    out = []
    for g in collect(work, results, params, cfg):
        blocks: List[Dict[str, Any]] = []
        if g.get("intro") and not (deck and g.get("rows")):
            blocks.append({"kind": "p", "text": g["intro"]})
        if g.get("rows"):
            blocks.append({"kind": "table", "title": g.get("intro", "") if deck else "", "header": ["Quantity", "Theory", "CFD", "Comparison", "Method / note"],
                           "rows": [[r["quantity"], r["theory"], r["cfd"], r["compare"], r["source"]] for r in g["rows"]],
                           "widths": [1.5, 1.1, 1.2, 1.0, 2.2]})
        out.append({"id": g["id"], "title": g["title"], "blocks": blocks})
    return out
