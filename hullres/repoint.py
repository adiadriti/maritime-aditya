"""
repoint.py — a finished self-propelled run's point recomputed over whole periods of its resistance's swing.

    repoint(work, cfg=None, reports=True) -> the new point; post/powering.json rewritten (the run's own point kept as
                                             post/powering_as_run.json), the results, the propeller design data and the
                                             reports made again
    python -m hullres.repoint <run folder> [--no-reports]

A free-surface drag often swings slowly (in the first live self-propelled runs, ±6 to 8 % over 400 to 440 iterations).
A loop steered by a shorter window then ends wherever the swing happens to be, and the point it reports moves with it
(the thrust deduction even came out negative).  This takes the run's own record, without Fluent:
- the bare hull's resistance R_T0: the mean over whole periods of its swing (``powering.drag_period_mean``);
- the self-propelled hull: the means of the loop's updates over its last whole periods (``powering.point_over_periods``,
  the period found in the self-propelled phase's own drag);
- the point at that thrust and speed of advance on the open-water curve, the ship's powering by ITTC-78 from the
  period-mean resistance, the sanity limits, the design data and the reports.
The number of propellers does not enter: the loop's thrust, rate of revolutions and speed of advance are those of each
propeller, as the run recorded them.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

KEEP = ("updates", "history", "disk", "open_water", "renorm", "renorms", "disks", "hand", "case_data", "inflow_offset_over_D",
        "inflow_blocked", "continued", "balance_last", "plane_shift", "renorm_clipped", "note", "figure", "window", "settled")


def _series(path: Path):
    from .post_pyfluent import parse_report_file

    h = parse_report_file(Path(path))
    if not h or "rt_drag_force" not in h:
        return None, None
    return np.asarray(h["iteration"], dtype=float), np.asarray(h["rt_drag_force"], dtype=float)


def repoint(work, cfg: Optional[dict] = None, reports: bool = True, log=print) -> Dict[str, Any]:
    from . import naval_arch as na
    from . import powering as pw_mod
    from . import propdesign
    from . import propeller as pr
    from . import sanity, tank
    from .convergence import swing

    work = Path(work)
    if cfg is None:
        import yaml

        cfg = yaml.safe_load((work / "config_run.yaml").read_text(encoding="utf-8")) or {}
    post = work / "post"
    params = json.loads((work / "hydro" / "hull_params.json").read_text(encoding="utf-8"))
    as_run_file = post / "powering_as_run.json"
    if not as_run_file.is_file():
        shutil.copyfile(post / "powering.json", as_run_file)          # the run's own point, kept once
    base = json.loads(as_run_file.read_text(encoding="utf-8"))
    hist: List[Dict[str, Any]] = list(base.get("history") or [])
    if not hist:
        raise ValueError("the run has no self-propulsion history to recompute (no rpm-loop updates)")
    sp_dir = work / "solver" / "selfprop"
    state = {}
    if (sp_dir / "powering_state.json").is_file():
        state = json.loads((sp_dir / "powering_state.json").read_text(encoding="utf-8"))
    factor = float((params.get("symmetry") or {}).get("force_factor", 1.0))
    phase1_end = int(state.get("phase1_end") or (float(hist[0]["iteration"]) - 20))
    window = int(pw_mod.settings(cfg)["window"])
    it1, rt1 = _series(work / "solver" / "coefficients.out")
    if it1 is None:
        raise ValueError("the bare hull's report file (solver/coefficients.out) has no resistance column")
    m = it1 <= phase1_end
    R0, P1, b0 = pw_mod.drag_period_mean(it1[m], rt1[m], window)
    R0 *= factor
    it2, rt2 = _series(sp_dir / "coefficients.out")
    P2 = swing(rt2)[0] if rt2 is not None else None
    po = pw_mod.point_over_periods(hist, P2 or P1)
    if po is None:
        raise ValueError("the loop's updates span less than one period of the swing: there is nothing whole to average over")
    ow = pw_mod.disk_curve(base.get("disk_propeller") or state.get("disk_propeller"), cfg)   # the curve the disk carried
    D = float(base.get("D") or pw_mod.disk_geometry(params, cfg)["D"])
    rho, V = float(params["fluids"]["water"]["rho"]), float(params["speed"]["V"])
    F_D = float(base.get("F_D") or state.get("F_D") or 0.0)
    n = pr.n_for_thrust(po["T_required"], po["V_A"], D, rho, ow)
    T, Q, _J = pr.thrust_for(n, po["V_A"], D, rho, ow)
    p = pr.powering(T, Q, n, D, rho, V, R0, F_D, ow, n_propellers=int(base.get("n_propellers") or state.get("n_propellers") or 1))
    p.update({k: base[k] for k in KEEP if k in base})
    p.update(point_basis=po["basis"], R_T0_basis=b0, drag_period=float(P2 or P1), drag_period_bare=P1, recomputed=True,
             as_run={k: base.get(k) for k in ("rpm", "T", "Q", "P_D", "t", "w_T", "eta_D", "R_T0", "point_basis")})
    rp = post / "resistance_results.json"
    res = json.loads(rp.read_text(encoding="utf-8"))
    # the bare hull's coefficients over whole periods (the 0.17.0 swing detector), and the ship's resistance from them
    from .post_pyfluent import headline_from_period_mean, ittc78_from_period_mean, parse_report_file, period_mean_coefficients

    h1 = parse_report_file(work / "solver" / "coefficients.out")
    if h1:
        k1 = np.asarray(h1["iteration"], dtype=float) <= phase1_end
        # from the last iteration's values (a run since 17 November keeps them in full_ship_last)
        pm = period_mean_coefficients({k: np.asarray(v)[k1] for k, v in h1.items()}, res.get("full_ship_last") or res.get("full_ship") or {})
        if pm:
            res.setdefault("coefficients_period_mean_as_run", res.get("coefficients_period_mean"))
            res["coefficients_period_mean"] = pm
            if res.get("ittc78_final_iteration"):            # a repeat: from the last iteration's again
                res["ittc78"] = res["ittc78_final_iteration"]
            ittc78_from_period_mean(res, cfg)
            headline_from_period_mean(res)
    e = res.get("ittc78") or {}
    if e.get("scale") and float(e["scale"]) > 1.0 + 1e-12:              # the ship's powering from the period-mean resistance
        try:
            ship = pr.ship_powering(p, res, params, cfg, ow)
            if ship:
                ship["resistance_basis"] = e.get("C_TM_basis") or "the model's C_T at the last iteration"
                p["ship"] = ship
        except Exception as exc:
            p["ship_not_computed"] = f"{type(exc).__name__}: {exc}"
    (post / "powering.json").write_text(json.dumps(p, indent=1, default=float), encoding="utf-8")
    res["powering"] = p
    res["sanity"] = sanity.check(res)
    rp.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    log(f"[repoint] {po['basis']}: {p['rpm']:.4g} rpm, T {p['T']:.4g} N, t {p['t']:.3f}, w_T {p['w_T']:.3f}"
        + (f"; ship {p['ship']['rpm']:.4g} rpm, P_DS {p['ship']['P_DS'] / 1e3:.4g} kW" if p.get("ship") else "")
        + f" (the run's own: {base.get('rpm', float('nan')):.4g} rpm, t {base.get('t', float('nan')):.3f})")
    try:
        propdesign.run(work, cfg, log=log)
    except Exception as exc:
        log(f"[repoint] the propeller design data were not made again: {type(exc).__name__}: {exc}")
    if reports:
        _reports(cfg, work, log)
    return p


def _reports(cfg: dict, work: Path, log) -> None:
    checks = None
    cp = work / "checks" / "setup_checks.json"
    if cp.is_file():
        checks = json.loads(cp.read_text(encoding="utf-8"))
    for name, build in (("PDF", "report_pdf:build_report"), ("HTML", "report_html:build_html_report"), ("PowerPoint", "report_pptx:build_deck")):
        mod, fn = build.split(":")
        try:
            m = __import__(f"hullres.{mod}", fromlist=[fn])
            out = getattr(m, fn)(cfg, work, checks=checks)
            log(f"[repoint] {name}: {out}")
        except Exception as exc:
            log(f"[repoint] the {name} report was not written: {type(exc).__name__}: {exc}")


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-"):
        print("usage: python -m hullres.repoint <run folder> [--no-reports]")
        return 2
    repoint(argv[0], reports="--no-reports" not in argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
