"""
sweep.py — speed sweep: one mesh, several speeds, one resistance curve.

The sweep is the WDB deliverable: R_T(V), C_T(Fn), P_E(V) with the Holtrop-Mennen
baseline drawn through the same points.  Mechanics:

* ``speed_list`` turns the ``sweep`` config block (list or range, in m/s / kn /
  Fn) into ascending speeds in m/s.  The hydrostatics stage sizes the free-surface
  band and the hull prism layers (y+) for the *highest* of them.
* ``run_sweep`` launches one Fluent session, sets the case up at the first speed
  with :func:`solver_pyfluent.setup_case`, iterates, post-processes, then for
  every further speed only changes what depends on the speed (inlet velocity,
  ``u_ship`` expression, reference velocity, report file) through
  :func:`solver_pyfluent.retarget_speed`, re-initialises and iterates again.
  Each speed gets its own ``sweep/v01_...`` folder with the full post output;
  ``sweep_results.json/csv`` and ``resistance_curve.png`` aggregate them.
* ``dry_run`` prints the plan without Fluent.

Starting the next speed from the converged solution of the previous one would
be faster, but the open-channel initialisation puts the free surface back where
it belongs and makes every point of the curve independent of its neighbours,
which is what a resistance curve to rely on needs.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import naval_arch as na
from . import progress


# --------------------------------------------------------------------------------------
# speed list
# --------------------------------------------------------------------------------------
def to_ms(value: float, unit: str, L: float, g: float) -> float:
    unit = (unit or "m/s").lower()
    if unit in ("kn", "knots", "knot"):
        return na.knots_to_ms(float(value))
    if unit in ("fn", "froude"):
        return na.speed_from_froude(float(value), L, g)
    return float(value)


def speed_list(cfg: dict, L: float, g: float = 9.81, design_speed: Optional[float] = None) -> List[float]:
    """Ascending sweep speeds in m/s (empty list when the sweep is disabled)."""
    sw = cfg.get("sweep", {}) or {}
    if not sw.get("enabled", False):
        return []
    unit = sw.get("unit", "m/s")
    raw = sw.get("speeds") or []
    from . import tank

    def ms(v):                                  # a ship-scale speed in m/s or knots runs at V / sqrt(lambda); Fn is the same
        v_ms = to_ms(v, unit, L, g)
        return v_ms if str(unit).lower() in ("fn", "froude") else tank.model_speed(v_ms, cfg)
    speeds = [ms(v) for v in raw]
    if not speeds:
        n = int(sw.get("n_speeds", 5))
        lo, hi = ms(sw.get("speed_min", 0.5)), ms(sw.get("speed_max", 2.0))
        speeds = list(np.linspace(lo, hi, max(n, 2)))
    if sw.get("include_design_speed", True) and design_speed is not None and design_speed > 0:
        if not any(abs(s - design_speed) < 1e-6 * max(design_speed, 1.0) for s in speeds):
            speeds.append(float(design_speed))
    speeds = sorted({round(float(s), 9) for s in speeds if s > 0})
    return speeds


def sizing_speed(cfg: dict, L: float, g: float, design_speed: float) -> float:
    """Speed every speed-dependent mesh size is computed for (max of the sweep, or the design speed)."""
    sw = cfg.get("sweep", {}) or {}
    speeds = speed_list(cfg, L, g, design_speed)
    if speeds and sw.get("size_mesh_for_max_speed", True):
        return max(speeds + [design_speed])
    return design_speed


def wave_speed(cfg: dict, v_lo: float, v_hi: float) -> float:
    """Speed whose waves set the cell size of the wave zone and the first cell at the free surface.

    ``sweep.waves_sized_for: top`` (the default): the highest speed that runs on the mesh, like every other
    speed-dependent size.  The lower speeds of a sweep then have fewer cells per wavelength (their waves are
    shorter), which the set-up checks state.  ``lowest``: the lowest speed, so that the shortest waves of the
    sweep are resolved too, at the price of a finer and larger mesh."""
    sw = cfg.get("sweep", {}) or {}
    return float(v_lo) if str(sw.get("waves_sized_for", "top")).lower() == "lowest" else float(v_hi)


# --------------------------------------------------------------------------------------
# per-speed parameter set
# --------------------------------------------------------------------------------------
def params_for_speed(params: dict, cfg: dict, V: float) -> dict:
    """Copy of hull_params with every speed-dependent entry recomputed for V."""
    p = copy.deepcopy(params)
    L = float(p["hydrostatics"]["LWL"])
    rho, mu = float(p["fluids"]["water"]["rho"]), float(p["fluids"]["water"]["mu"])
    g = float(p["gravity"])
    p["speed"].update({"V": V, "knots": na.ms_to_knots(V), "Fn": na.froude_number(V, L, g), "Re": na.reynolds_number(V, L, rho, mu),
                       "Cf_ittc57": na.ittc57_cf(na.reynolds_number(V, L, rho, mu)), "transverse_wavelength": na.transverse_wavelength(V, g),
                       "dynamic_head": na.dynamic_head_height(V, g)})
    p["reference_values"]["velocity"] = V
    h = p["hydrostatics"]
    hm_in = na.holtrop_input(h, p.get("features"), cfg.get("holtrop"), rho, mu, g)       # with the transom and the bulb
    p["holtrop_mennen"] = na.holtrop_resistance(hm_in, V, include_correlation_allowance=bool(cfg.get("holtrop", {}).get("include_correlation_allowance", True))).as_dict()
    return p


# --------------------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------------------
COLUMNS = ["index", "V_ms", "V_kn", "Fn", "Re", "C_T", "C_F", "C_P", "C_R", "C_F_ittc57", "C_W_estimate", "R_T_N", "P_E_W",
           "R_T_last_N", "drag_basis", "R_T_min_N", "R_T_mean_N", "R_T_max_N", "C_T_min", "C_T_mean", "C_T_max", "swing_over", "holtrop_C_T", "holtrop_R_T_N", "holtrop_P_E_W", "cd_drag", "cf_friction", "yplus_mean", "yplus_in_band", "w_nominal",
           "sinkage_free_m", "trim_free_deg", "lcg_m", "kg_m", "R_T0_N", "rpm", "T_N", "t", "w_T", "eta_D", "P_D_W", "P_DS_kW",
           "selfprop_settled", "bare_iterations", "verdict", "warnings", "iterations", "folder"]

# the self-propulsion point at each speed of a self-propelled sweep (thrust per propeller; the ship's delivered power in total)
SELFPROP_HEADER = ["V m/s", "R_T0 N", "rpm", "T N", "t", "w_T", "eta_D", "P_D W", "Ship P_D kW", "Balance"]


def _g(x, fmt: str) -> str:
    return "—" if x is None else format(float(x), fmt)


def selfprop_table(rows: List[dict]) -> List[List[str]]:
    """One line per speed that carries a self-propulsion point (none in a resistance-only sweep)."""
    out = []
    for r in sorted(rows, key=lambda q: q["V_ms"]):
        if r.get("rpm") is None:
            continue
        bal = r.get("selfprop_settled")
        out.append([f"{r['V_ms']:.4g}", _g(r.get("R_T0_N"), ".4g"), _g(r.get("rpm"), ".4g"), _g(r.get("T_N"), ".4g"), _g(r.get("t"), ".3f"),
                    _g(r.get("w_T"), ".3f"), _g(r.get("eta_D"), ".3f"), _g(r.get("P_D_W"), ".4g"), _g(r.get("P_DS_kW"), ".4g"),
                    "settled" if bal else ("not settled" if bal is False else "—")])
    return out


def r_t0_notes(rows: List[dict]) -> List[str]:
    """What each speed's R_T0 is (a mean over whole swings of the bare hull's drag, or the last iterations)."""
    return [f"{r['V_ms']:.4g} m/s: {r['R_T0_basis']}" for r in sorted(rows, key=lambda q: q["V_ms"]) if r.get("R_T0_basis")]


def drag_notes(rows: List[dict]) -> List[str]:
    """How each speed's R_T and coefficients were taken, with the last iteration's R_T where they are a mean: the note
    under the sweep's table (none for the rows of a sweep from before 17 November)."""
    out = []
    for r in sorted(rows, key=lambda q: q["V_ms"]):
        b = r.get("drag_basis")
        if not b:
            continue
        last = r.get("R_T_last_N")
        s = f"{r['V_ms']:.4g} m/s: {b}"
        rng = (f"R_T min {r['R_T_min_N']:.4g} N, mean {r['R_T_mean_N']:.4g} N, max {r['R_T_max_N']:.4g} N"
               if r.get("R_T_min_N") is not None and r.get("R_T_mean_N") is not None and r.get("swing_over") else "")
        if b.startswith("the mean"):                 # the swing's min, mean and max, and where the last iteration stopped
            s += (f" (iterations {r['swing_over'].split('(iterations ')[1]}" if "(iterations " in (r.get("swing_over") or "") and rng else "")
            s += (f": {rng}" if rng else "") + (f" (the last iteration {last:.4g} N)" if last is not None else "")
        elif rng:                                    # no whole swing: the spread over the last iterations, for what it shows
            over = str(r["swing_over"]).replace("; no whole swing of the drag found)", ")").replace(" (no whole swing of the drag found)", "")
            s += f"; over {over}: {rng}"
        out.append(s)
    return out


def values_to_check(rows: List[dict]) -> List[str]:
    """One line per speed whose results carry values to check (the sanity limits of a single run)."""
    out = []
    for r in sorted(rows, key=lambda q: q["V_ms"]):
        if r.get("warnings"):
            out.append(f"{r['V_ms']:.4g} m/s ({r.get('verdict') or 'check'}): " + "; ".join(str(w) for w in r["warnings"]))
    return out


def flagged(r: dict) -> bool:
    """A speed whose results carry values to check (an open ring on the curves)."""
    return (r.get("verdict") or "plausible") != "plausible"


def aggregate(rows: List[dict], out_dir: Path, cfg: dict, params: dict, log=print) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["V_ms"])
    with open(out_dir / "sweep_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else ("; ".join(str(x) for x in v) if isinstance(v, list) else v))
                        for k, v in r.items()})
    summary = {"project": cfg.get("project_name"), "n_speeds": len(rows), "rows": rows,
               "free_motion": bool((cfg.get("sweep") or {}).get("free_motion", False)),
               "hydrostatics": params["hydrostatics"], "fluids": params["fluids"], "symmetry": params.get("symmetry"),
               "sizing_speed": params["speed"].get("sizing_speed"), "prism_design": params.get("prism_design")}
    fig = resistance_curve_figure(rows, out_dir / "resistance_curve.png", cfg, params, log)
    summary["figures"] = [fig] if fig else []
    (out_dir / "sweep_results.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    (out_dir / "sweep_report.md").write_text(sweep_markdown(cfg, summary), encoding="utf-8")
    return summary


def resistance_curve_figure(rows: List[dict], out_path: Path, cfg: dict, params: dict, log=print) -> Optional[str]:
    """R_T, C_T and P_E against speed with the Holtrop-Mennen curve."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        log(f"matplotlib unavailable: {exc}")
        return None
    if not rows:
        return None
    V = np.array([r["V_ms"] for r in rows])
    kn = na.ms_to_knots(V)
    h = params["hydrostatics"]
    rho, mu, g = float(params["fluids"]["water"]["rho"]), float(params["fluids"]["water"]["mu"]), float(params["gravity"])
    L = float(h["LWL"])
    hm_in = na.holtrop_input(h, params.get("features"), cfg.get("holtrop"), rho, mu, g)
    ca = bool(cfg.get("holtrop", {}).get("include_correlation_allowance", True))
    vv = np.linspace(0.8 * V.min(), 1.1 * V.max(), 60)
    hm = [na.holtrop_resistance(hm_in, v, include_correlation_allowance=ca) for v in vv]
    fns = na.froude_number(vv, L, g)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    navy, amber, red, grey = "#1B365D", "#B45309", "#B91C1C", "#9CA3AF"
    ax = axes[0]
    ax.plot(na.ms_to_knots(vv), [r.R_T for r in hm], color=grey, lw=1.5, label="Holtrop-Mennen")
    ax.plot(kn, [r["R_T_N"] for r in rows], "-o", color=navy, lw=2, ms=5, label="CFD (Fluent VOF/SST)")
    ax.set_xlabel("speed [kn]"); ax.set_ylabel("R_T [N]"); ax.set_title("Total resistance", color=navy, fontsize=11)
    ax = axes[1]
    ax.plot(fns, [r.C_T for r in hm], color=grey, lw=1.5, label="Holtrop-Mennen C_T")
    ax.plot(fns, [r.cf for r in hm], color=grey, lw=1.0, ls="--", label="ITTC-57 C_F")
    ax.plot([r["Fn"] for r in rows], [r["C_T"] for r in rows], "-o", color=navy, lw=2, ms=5, label="CFD C_T")
    ax.plot([r["Fn"] for r in rows], [r["C_F"] for r in rows], "-s", color=amber, lw=1.5, ms=4, label="CFD C_F")
    ax.plot([r["Fn"] for r in rows], [r["C_P"] for r in rows], "-^", color="#4A6FA5", lw=1.5, ms=4, label="CFD C_P")
    ax.set_xlabel("Fn"); ax.set_ylabel("coefficient"); ax.set_title("Coefficients", color=navy, fontsize=11)
    ax = axes[2]
    ax.plot(na.ms_to_knots(vv), [r.P_E / 1000 for r in hm], color=grey, lw=1.5, label="Holtrop-Mennen")
    ax.plot(kn, [r["P_E_W"] / 1000 for r in rows], "-o", color=navy, lw=2, ms=5, label="CFD")
    ax.set_xlabel("speed [kn]"); ax.set_ylabel("P_E [kW]"); ax.set_title("Effective power", color=navy, fontsize=11)
    sw = [r for r in rows if r.get("R_T_min_N") is not None and r.get("C_T_min") is not None]
    if sw:                                                          # how far the drag swings at each speed: min to max
        bar = dict(fmt="none", ecolor=navy, elinewidth=1.2, capsize=4, alpha=0.75)
        kv = na.ms_to_knots(np.array([r["V_ms"] for r in sw]))
        axes[0].errorbar(kv, [r["R_T_N"] for r in sw], yerr=[[max(0.0, r["R_T_N"] - r["R_T_min_N"]) for r in sw],
                                                            [max(0.0, r["R_T_max_N"] - r["R_T_N"]) for r in sw]],
                         label="the drag's swing: min to max", **bar)
        axes[1].errorbar([r["Fn"] for r in sw], [r["C_T"] for r in sw], yerr=[[max(0.0, r["C_T"] - r["C_T_min"]) for r in sw],
                                                                            [max(0.0, r["C_T_max"] - r["C_T"]) for r in sw]], **bar)
    fl = [r for r in rows if flagged(r)]
    if fl:                                                          # a speed with values to check: an open ring round its point
        ring = dict(ls="none", marker="o", ms=11, mfc="none", mec=amber, mew=1.8)
        axes[0].plot(na.ms_to_knots(np.array([r["V_ms"] for r in fl])), [r["R_T_N"] for r in fl], label="values to check (see the table)", **ring)
        axes[1].plot([r["Fn"] for r in fl], [r["C_T"] for r in fl], **ring)
        axes[2].plot(na.ms_to_knots(np.array([r["V_ms"] for r in fl])), [r["P_E_W"] / 1000 for r in fl], **ring)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"Resistance curve — {cfg.get('project_name', 'hull')}  (LWL {L:.3f} m, T {h['T']:.4f} m, {len(rows)} speeds)", color=navy, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def sweep_markdown(cfg: dict, s: Dict[str, Any]) -> str:
    L = [f"# Speed sweep — {cfg.get('project_name', 'hull')}", "",
         f"{s['n_speeds']} speeds on one mesh sized for V = {s.get('sizing_speed') or 'design'} m/s; full-ship coefficients referenced to the wetted surface.", "",
         "| V [m/s] | V [kn] | Fn | Re | C_T | C_F | C_P | C_R | C_W est. | R_T [N] | P_E [W] | Holtrop C_T | Holtrop R_T [N] | y+ mean | w_n | Verdict |",
         "|" + "---|" * 16]
    for r in s["rows"]:
        yp = "—" if r.get("yplus_mean") is None else f"{r['yplus_mean']:.1f}"
        wn = "—" if r.get("w_nominal") is None else f"{r['w_nominal']:.3f}"
        L.append(f"| {r['V_ms']:.4g} | {r['V_kn']:.3g} | {r['Fn']:.4f} | {r['Re']:.3g} | {r['C_T']:.5f} | {r['C_F']:.5f} | {r['C_P']:.5f} | {r['C_R']:.5f} | "
                 f"{r['C_W_estimate']:.5f} | {r['R_T_N']:.4g} | {r['P_E_W']:.4g} | {r['holtrop_C_T']:.5f} | {r['holtrop_R_T_N']:.4g} | {yp} | {wn} | "
                 f"{r.get('verdict') or '—'} |")
    dn = drag_notes(s["rows"])
    if dn:
        L += ["", "R_T and the coefficients at each speed:", ""] + [f"- {n}" for n in dn]
    sp = selfprop_table(s["rows"])
    if sp:
        L += ["", "## Self-propulsion point at each speed", "",
              "Model scale; T per propeller; the ship's delivered power in total. R_T is the resistance the post stage reads from "
              "the final bare-hull solution; R_T0 is the bare-hull resistance the self-propulsion point uses.", "",
              "| " + " | ".join(SELFPROP_HEADER) + " |", "|" + "---|" * len(SELFPROP_HEADER)]
        L += ["| " + " | ".join(row) + " |" for row in sp]
        L += ["", "R_T0 at each speed:", ""] + [f"- {n}" for n in r_t0_notes(s["rows"])]
    vc = values_to_check(s["rows"])
    if vc:
        L += ["", "## Values to check", ""] + [f"- {v}" for v in vc]
    if s.get("figures"):
        L += ["", "## Figures", ""] + [f"- {p}" for p in s["figures"]]
    return "\n".join(L) + "\n"


def _drag(res: dict) -> dict:
    """A speed's resistance and coefficients: the mean over whole swings of its drag where the post stage found one (as
    the ship's ITTC-78 extrapolation takes it), else the last iteration's; the basis in words and the last iteration's
    R_T beside it.  The first speed of the warm sweep of 17 November ended 6.8 % below the mean over its whole swing."""
    fs = res.get("full_ship_last") or res.get("full_ship") or {}     # the last iteration's (a run since 17 November keeps them apart)
    out = {"C_T": fs.get("C_T"), "C_F": fs.get("C_F"), "C_P": fs.get("C_P"), "C_R": fs.get("C_R"), "C_F_ittc57": fs.get("C_F_ittc57"),
           "C_W_estimate": fs.get("C_W_estimate"), "R_T_N": fs.get("R_total"), "P_E_W": fs.get("P_E"),
           "R_T_last_N": fs.get("R_total"), "drag_basis": "the last iteration (no whole swing of the drag found)" if fs.get("C_T") is not None else None}
    pm = res.get("coefficients_period_mean") or {}
    from .post_pyfluent import swing_range

    sr = swing_range(pm)
    if sr is not None:                                               # the drag over its swing: min, mean, max
        out.update(R_T_min_N=sr["R_T"][0], R_T_mean_N=sr["R_T"][1], R_T_max_N=sr["R_T"][2],
                   C_T_min=sr["C_T"][0], C_T_mean=sr["C_T"][1], C_T_max=sr["C_T"][2], swing_over=sr["over"])
    if not pm.get("period") or pm.get("C_T") is None or not fs.get("C_T"):
        return out
    ratio = float(pm["C_T"]) / float(fs["C_T"])                    # the mean over the last iteration (all forces alike)
    out["C_T"] = float(pm["C_T"])
    if pm.get("C_F") is not None:
        out["C_F"] = float(pm["C_F"])
    if out["C_F"] is not None:
        out["C_P"] = out["C_R"] = out["C_T"] - float(out["C_F"])
    if fs.get("C_W_estimate") is not None:                          # C_T - (1+k) C_F,ITTC-57: the friction line stays
        out["C_W_estimate"] = float(fs["C_W_estimate"]) + out["C_T"] - float(fs["C_T"])
    if fs.get("R_total") is not None:
        out["R_T_N"] = float(pm.get("R_total") or float(fs["R_total"]) * ratio)
    if fs.get("P_E") is not None:
        out["P_E_W"] = float(fs["P_E"]) * ratio                    # R_T V
    out["drag_basis"] = f"the mean over {pm['basis']}"
    return out


def row_from_results(i: int, V: float, res: dict, folder: Path, iterations: int) -> dict:
    fs, hm, fl = res.get("full_ship", {}), res.get("holtrop_mennen", {}), res.get("fluent", {})
    yp = (res.get("yplus") or {}).get("stats") or {}
    wk = res.get("nominal_wake") or {}
    return {"index": i, "V_ms": V, "V_kn": na.ms_to_knots(V), "Fn": fs.get("fn"), "Re": fs.get("re"),
            **_drag(res),
            "holtrop_C_T": hm.get("C_T"), "holtrop_R_T_N": hm.get("R_T"), "holtrop_P_E_W": hm.get("P_E"),
            "cd_drag": fl.get("cd_drag"), "cf_friction": fl.get("cf_friction"),
            "yplus_mean": yp.get("area_weighted_mean"), "yplus_in_band": yp.get("fraction_in_band"), "w_nominal": wk.get("w_nominal"),
            "sinkage_free_m": (res.get("attitude_estimate") or {}).get("sinkage_m"), "trim_free_deg": (res.get("attitude_estimate") or {}).get("trim_deg"),
            "lcg_m": ((res.get("stability") or {}).get("cg") or {}).get("lcg"), "kg_m": ((res.get("stability") or {}).get("cg") or {}).get("kg"),
            "rpm": (res.get("powering") or {}).get("rpm"), "P_D_W": (res.get("powering") or {}).get("P_D"),
            "t": (res.get("powering") or {}).get("t"), "w_T": (res.get("powering") or {}).get("w_T"),
            "P_DS_kW": (((res.get("powering") or {}).get("ship") or {}).get("P_DS") or 0.0) / 1e3 or None,
            **_selfprop_and_verdict(res),
            "iterations": iterations, "folder": str(folder)}


def _selfprop_and_verdict(res: dict) -> dict:
    """The rest of a speed's self-propulsion point, and the verdict of its results with the values to check (both for a
    resistance-only sweep too)."""
    pw = res.get("powering") or {}
    out = {"T_N": pw.get("T"), "eta_D": pw.get("eta_D"), "R_T0_N": pw.get("R_T0"), "R_T0_basis": pw.get("R_T0_basis"),
           "n_propellers": pw.get("n_propellers"), "selfprop_settled": (bool(pw["settled"]) if "settled" in pw else None) if pw.get("rpm") is not None else None,
           "verdict": None, "warnings": []}
    if res.get("full_ship"):
        try:
            from . import sanity

            sv = sanity.of(res)
            out["verdict"] = sv.get("verdict")
            out["warnings"] = [f"{i['name']}: {i['detail']}" for i in (sv.get("items") or []) if i.get("status") != "ok"]
        except Exception:
            pass
    return out


def free_motion_step(cfg: dict, rest_params: dict, res: dict,
                     current_pose: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Compute a quasi-static free-sinkage/trim step (``stability.cfd_moments`` -> hydrostatic re-pose) for one sweep speed."""
    from . import sequencing as seq_mod
    from . import stability as stab_mod

    rest = seq_mod.rest_state(rest_params, cfg)
    cur = dict(current_pose or {"sinkage_m": 0.0, "trim_deg": 0.0})
    att = seq_mod.level_attitude(res)
    if att is None and res.get("moments_cg"):
        hyd = res.get("hydrostatics") or rest_params["hydrostatics"]
        rho = float((res.get("fluids") or rest_params["fluids"])["water"]["rho"])
        g = float(rest_params.get("gravity", 9.81))
        cg = stab_mod.centre_of_gravity(stab_mod.inputs(cfg), hyd, rest_params.get("baseline_adjustment"))
        st = (res.get("stability") or {}).get("static") or stab_mod.static_stability(hyd, cg)
        seq_info = {"rest": rest, "pose": cur, "L_rest": float(rest["L"])}
        est = seq_mod.attitude_at_pose(res["moments_cg"], hyd, cg, st, rho, g, seq_info)
        att = {"sinkage_m": float(est["sinkage_m"]), "trim_deg": float(est["trim_deg"])}
    elif att is None and res.get("fluent") and res.get("full_ship"):
        fl, fs = res["fluent"], res["full_ship"]
        hyd = res.get("hydrostatics") or rest_params["hydrostatics"]
        rho = float((res.get("fluids") or rest_params["fluids"])["water"]["rho"])
        g = float(rest_params.get("gravity", 9.81))
        V = float((res.get("speed") or rest_params["speed"])["V"])
        S_full = float(fs.get("wetted_area") or rest["reference_values"]["area"] * float((rest_params.get("symmetry") or {}).get("force_factor", 2.0)))
        factor = float((rest_params.get("symmetry") or {}).get("force_factor", 2.0))
        fp = fl.get("F_pressure_model") or [0.0, 0.0, 0.0]
        fv = fl.get("F_viscous_model") or [0.0, 0.0, 0.0]
        F_full = [factor * float(fp[0] + fv[0]), 0.0, factor * float(fl.get("F_vertical_model_total", fp[2] + fv[2]))]
        M_full = [0.0, factor * float(fl.get("M_pitch_model_total", 0.0)), 0.0]
        cg = stab_mod.centre_of_gravity(stab_mod.inputs(cfg), hyd, rest_params.get("baseline_adjustment"))
        st = stab_mod.static_stability(hyd, cg)
        mom = stab_mod.cfd_moments(F_full, M_full, hyd, cg, st, rho, g, V, S_full, factor <= 1.5)
        est = mom["attitude"]
        att = {"sinkage_m": float(est["sinkage_m"]), "trim_deg": float(est["trim_deg"])}
    if att is None:
        return {"updated": False, "pose": cur, "waterline": seq_mod.pose_from_rest(rest, cur["sinkage_m"], cur["trim_deg"])}
    s_cfg = seq_mod.settings(cfg)
    nxt, capped = seq_mod.next_pose(rest, cur, att, s_cfg)
    wl = seq_mod.pose_from_rest(rest, nxt["sinkage_m"], nxt["trim_deg"])
    return {
        "updated": True,
        "previous_pose": cur,
        "target_attitude": att,
        "pose": nxt,
        "step_limited": capped,
        "waterline": wl,
    }


def _apply_free_surface_shift(solver, zones: dict, z_fs: float) -> None:
    """Shift the open-channel free-surface level on inlet/outlet/beach for quasi-static sinkage on a fixed mesh."""
    if solver is None:
        return
    S = solver.settings
    for z in zones.get("inflow") or []:
        try:
            inlet = S.setup.boundary_conditions.pressure_inlet[z]
            mix = inlet.phase["mixture"] if hasattr(inlet, "phase") else inlet
            mix.multiphase.free_surface_level.value = float(z_fs)
        except Exception:
            pass
    for z in zones.get("outflow") or []:
        try:
            outlet = S.setup.boundary_conditions.pressure_outlet[z]
            mix = outlet.phase["mixture"] if hasattr(outlet, "phase") else outlet
            mix.multiphase.free_surface_level.value = float(z_fs)
        except Exception:
            pass
def dry_run(cfg: dict, params: dict) -> List[dict]:
    L = float(params["hydrostatics"]["LWL"])
    g = float(params["gravity"])
    speeds = speed_list(cfg, L, g, float(params["speed"]["V"]))
    rho, mu = float(params["fluids"]["water"]["rho"]), float(params["fluids"]["water"]["mu"])
    plan = []
    pd = params.get("prism_design") or {}
    for i, V in enumerate(speeds, start=1):
        re = na.reynolds_number(V, L, rho, mu)
        row = {"index": i, "V_ms": V, "V_kn": na.ms_to_knots(V), "Fn": na.froude_number(V, L, g), "Re": re}
        if pd.get("first_height"):
            from . import yplus as yp

            row["yplus_estimate"] = yp.yplus_for_first_height(float(pd["first_height"]), V, L, rho, mu)
        plan.append(row)
    print(f"[dry-run] sweep: {len(speeds)} speeds, mesh sized for V = {params['speed'].get('sizing_speed', params['speed']['V'])} m/s")
    phases = None
    try:
        from . import budget
        from . import powering as pw

        base = int((cfg.get("sweep", {}) or {}).get("iterations_per_speed") or (cfg.get("solver") or {}).get("iterations", 3000))
        per = budget.sweep_iterations(params, cfg, speeds, base)
        phases = pw.sweep_phase_iterations(params, cfg, speeds, per) if pw.disk_model(cfg) else {"bare": per, "propeller": None}
    except Exception as exc:
        print(f"[dry-run] iterations per speed not worked out: {exc}")
    for k, r in enumerate(plan):
        its = ""
        if phases:
            its = (f"; at most {phases['bare'][k]} iterations bare, then {phases['propeller'][k]} with the disk" if phases["propeller"]
                   else f"; at most {phases['bare'][k]} iterations")
        print(f"[dry-run]   {r['index']:2d}: V {r['V_ms']:.4g} m/s ({r['V_kn']:.3g} kn), Fn {r['Fn']:.4f}, Re {r['Re']:.3g}"
              + (f", hull y+ ~ {r['yplus_estimate']:.0f}" if "yplus_estimate" in r else "") + its)
    return plan


def run_sweep(cfg: dict, params: dict, mesh_file: str | Path, work: str | Path, iterations: Optional[int] = None, solver=None,
              on_speed_done=None, should_stop=None) -> Dict[str, Any]:
    """Run every sweep speed in one Fluent session.  Returns the aggregated summary."""
    from . import post_pyfluent as post
    from . import solver_pyfluent as sol

    work = Path(work)
    sweep_dir = work / "sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    L = float(params["hydrostatics"]["LWL"])
    g = float(params["gravity"])
    speeds = speed_list(cfg, L, g, float(params["speed"]["V"]))
    if not speeds:
        raise RuntimeError("sweep.enabled is false or no speeds are defined")
    n_iter = int(iterations or (cfg.get("sweep", {}) or {}).get("iterations_per_speed") or cfg["solver"].get("iterations", 3000))
    from . import budget

    try:                                                            # a slower speed: more iterations for as many passes of the water
        budgets = budget.sweep_iterations(params, cfg, speeds, n_iter)
    except Exception as exc:
        print(f"[sweep] budgets not scaled with the speed: {exc}")
        budgets = [n_iter] * len(speeds)
    if len(set(budgets)) > 1:
        print("[sweep] iterations per speed (more at the slower speeds, as many passes of the water past the hull): "
              + ", ".join(f"{v:.4g} m/s {b}" for v, b in zip(speeds, budgets)))
    rows: List[dict] = []
    manifest = None
    own = solver is None
    # each speed from the solution of the one before (the speeds rise), unless the mesh adapts to the free surface as
    # it runs (the mesh of the speed before would be the start) or the sweep asks for a clean start at every speed
    adaption = bool((((cfg.get("solver") or {}).get("interface_adaption")) or {}).get("enabled"))
    warm = bool((cfg.get("sweep", {}) or {}).get("warm_start", True)) and not adaption
    free_motion = bool((cfg.get("sweep", {}) or {}).get("free_motion", False))
    current_pose: Dict[str, float] = {"sinkage_m": 0.0, "trim_deg": 0.0}
    from . import powering as pw

    disk = pw.disk_model(cfg)                                       # every speed self-propelled
    phases = pw.sweep_phase_iterations(params, cfg, speeds, budgets) if disk else None
    if phases:
        print("[sweep] iterations per speed at most, the bare hull then the disk: "
              + ", ".join(f"{v:.4g} m/s {b} + {p}" for v, b, p in zip(speeds, phases["bare"], phases["propeller"])))
    session_iterations = 0                                          # Fluent's count goes on while no initialisation resets it
    stopped, stop = False, None
    t0 = time.time()
    try:
        for i, V in enumerate(speeds, start=1):
            n_iter = budgets[i - 1]
            folder = sweep_dir / f"v{i:02d}_{V:.3f}ms".replace(".", "p")
            folder.mkdir(parents=True, exist_ok=True)
            p_i = params_for_speed(params, cfg, V)
            (folder / "hull_params.json").write_text(json.dumps(p_i, indent=2), encoding="utf-8")
            print(f"\n[sweep] ===== speed {i}/{len(speeds)}: V = {V:.4g} m/s, Fn = {p_i['speed']['Fn']:.4f} =====")
            progress.report(point=i, points=len(speeds), point_label=f"V = {V:.4g} m/s", task="setting up the case")
            started = "initialisation"
            if manifest is None:
                manifest = sol.setup_case(cfg, p_i, mesh_file, folder / "solver", solver=solver)
                solver = manifest["_solver"]
            else:
                sol.retarget_speed(cfg, p_i, manifest, folder / "solver", warm=warm)
                started = "previous speed" if warm else "initialisation"
            seed = {"before": session_iterations, "history": {}, "warm": True} if started == "previous speed" else None
            if disk:                                                # self-propelled: the bare hull, then the disk
                out = pw.run(cfg, p_i, manifest, folder / "solver", folder / "post", phases["propeller"][i - 1], should_stop=should_stop,
                             seed=seed, bare_iterations=phases["bare"][i - 1])
                manifest = out["manifest"]
                if out.get("results") is None:                      # stopped in the bare phase
                    manifest["stopped"] = manifest.get("stopped") or "discard"
            else:
                manifest = sol.run_case(cfg, manifest, folder / "solver", n_iter, should_stop=should_stop, seed=seed)
            session_iterations = int(manifest.get("iterations_total") or manifest.get("iterations_run") or 0)
            if manifest.get("stopped") == "discard":
                print(f"[sweep] stopped by the user during speed {i}/{len(speeds)}: this point is discarded")
                stopped = True
                stop = {"mode": "discard", "requested": manifest.get("stopped_before_first_block") or "discard", "point": i, "of": len(speeds),
                        "kept": len(rows), "discarded": True, "before_first_iteration": bool(manifest.get("stopped_before_first_block"))}
                break
            if disk:
                res = pw.attach(folder / "post", out) or out["results"]
            else:
                progress.report(task="post-processing")
                res = post.post_process(cfg, p_i, None, folder / "post", solver=solver, report_file=manifest["report_file"], study_point=True)
            rows.append(row_from_results(i, V, res, folder, manifest.get("iterations_run") or n_iter))
            rows[-1]["stopped"] = manifest.get("stopped")                # "converged": the point ended by the convergence policy
            rows[-1]["started_from"] = started
            if free_motion:
                try:
                    fm = free_motion_step(cfg, params, res, current_pose=current_pose)
                    current_pose = dict(fm["pose"])
                    rows[-1]["free_motion"] = fm
                    if rows[-1].get("sinkage_free_m") is None and fm.get("updated"):
                        rows[-1]["sinkage_free_m"] = fm["pose"]["sinkage_m"]
                    if rows[-1].get("trim_free_deg") is None and fm.get("updated"):
                        rows[-1]["trim_free_deg"] = fm["pose"]["trim_deg"]
                    if fm.get("updated") and solver is not None and manifest.get("zones"):
                        _apply_free_surface_shift(solver, manifest["zones"], fm["pose"]["sinkage_m"])
                except Exception as exc:
                    print(f"[sweep] free-motion attitude update skipped at V = {V:.4g} m/s: {exc}")
            if disk:                                                     # the bare hull's own count (iterations: the disk's)
                rows[-1]["bare_iterations"] = int(((out.get("bare_manifest") or {}).get("iterations_run")) or 0) or None
            aggregate(rows, sweep_dir, cfg, params)                      # partial curve after every speed
            if on_speed_done:
                on_speed_done(i, len(speeds), rows[-1])
            # only a user stop ends the sweep; a convergence auto-stop finishes the point and goes on
            req = should_stop() if should_stop is not None else None
            if manifest.get("stopped") in ("save", "discard") or req in ("save", "discard", "stage"):
                print(f"[sweep] stop requested: the sweep ends after speed {i}/{len(speeds)}")
                stopped = True
                stop = {"mode": manifest.get("stopped") if manifest.get("stopped") in ("save", "discard") else req, "point": i, "of": len(speeds),
                        "kept": len(rows), "discarded": False, "before_first_iteration": False}
                break
    finally:
        if own and solver is not None:                               # one licensed session for the whole sweep
            sol._close_session(solver, "sweep")
    summary = aggregate(rows, sweep_dir, cfg, params)
    summary["elapsed_s"] = time.time() - t0
    summary["stopped"] = stopped
    summary["stop"] = stop                                          # what a user stop kept and discarded
    (sweep_dir / "sweep_results.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"[sweep] finished {len(rows)} speeds in {summary['elapsed_s']:.0f} s -> {sweep_dir / 'resistance_curve.png'}")
    return summary
