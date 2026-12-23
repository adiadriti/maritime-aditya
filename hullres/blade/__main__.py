"""
CLI entrypoint for first-principles marine propeller design from a ``hullres`` run folder:

    python -m hullres.blade <run_folder> [--blades 5] [--iso-class S] [--no-cad]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .. import propdesign as pd_mod
from .loop import design_propeller


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Synthesize a first-principles marine propeller from a hullres run folder.")
    ap.add_argument("run_dir", type=Path, help="Path to the hullres run folder (or output directory)")
    ap.add_argument("--kind", choices=["fpp", "cpp"], default="fpp", help="Propulsor architecture (default: fpp)")
    ap.add_argument("--blades", type=int, default=None, help="Fixed blade count Z (default: auto-explore 4, 5, 6)")
    ap.add_argument("--diameter", type=float, default=None, help="Fixed propeller diameter [m] (default: fit stern room)")
    ap.add_argument("--rpm", type=float, default=None, help="Target shaft speed [RPM] (default: free-RPM efficiency optimum)")
    ap.add_argument("--material", default="Cu3_NAB", help="Certified alloy code (default: Cu3_NAB)")
    ap.add_argument("--class-society", default="DNV+ABS", choices=["DNV+ABS", "DNV", "ABS"])
    ap.add_argument("--ice-class", default="none", choices=["none", "IC", "IB", "IA", "IA_Super"])
    ap.add_argument("--iso-class", default="S", choices=["S", "I", "II", "III"])
    ap.add_argument("--section-mode", default="inverse_eppler", choices=["inverse_eppler", "naca66_a08", "bseries_exact"])
    ap.add_argument("--max-skew", type=float, default=28.0, help="Maximum balanced tip skew [deg]")
    ap.add_argument("--no-cad", action="store_true", help="Skip OpenCascade STEP/VTP solid export")
    args = ap.parse_args(argv)

    wd = args.run_dir.resolve()
    res_json = wd / "post" / "resistance_results.json"
    par_json = wd / "hydro" / "hull_params.json"
    cfg_json = wd / "config_used.json"

    results = json.loads(res_json.read_text(encoding="utf-8")) if res_json.is_file() else None
    params = json.loads(par_json.read_text(encoding="utf-8")) if par_json.is_file() else {}
    cfg = json.loads(cfg_json.read_text(encoding="utf-8")) if cfg_json.is_file() else {}

    spec_dict = {
        "kind": args.kind,
        "Z": args.blades,
        "D_m": args.diameter,
        "hub_ratio": 0.27 if args.kind == "cpp" else 0.18,
        "material": args.material,
        "class_society": args.class_society,
        "ice_class": args.ice_class,
        "iso_class": args.iso_class,
        "section_mode": args.section_mode,
        "max_skew_deg": args.max_skew,
    }

    if results or params:
        try:
            b = pd_mod.basis(results, params, cfg)
            s = pd_mod.settings(cfg)
            hull = pd_mod._load_hull(wd) if hasattr(pd_mod, "_load_hull") else None
            rm = pd_mod.room(params, cfg, hull, s, b["scale"]) if params else {"D": args.diameter or 4.0, "h_shaft": 4.5}
            fac = pd_mod.factors(results, b, rm["D"], s)
            n_prop = int(s.get("n_propellers") or 1)
            sm = float(s.get("sea_margin") or 0.15)
            t_req = float(b["R_T"]) * (1.0 + sm) / (n_prop * max(1.0 - float(fac["t"]), 0.1))
            v_ship = float(b["V"])
            w_eff = float(fac["w"])
            t_ded = float(fac["t"])
            eta_r = float(fac.get("eta_R_fixed") or 1.0)
            h_sh = max(0.3, float(rm.get("h_shaft") or 4.5))
            rho_v, mu_v = float(b["rho"]), float(b["mu"])
            d_max = float(rm["D"])
        except Exception:
            fs = (results or {}).get("full_ship") or {}
            ittc = (results or {}).get("ittc78") or {}
            v_ship = float(ittc.get("speed_ship") or fs.get("speed") or 8.0)
            r_tot = float(ittc.get("R_TS") or fs.get("R_total") or 120_000.0)
            n_prop = 1
            t_ded, w_eff, eta_r = 0.18, 0.25, 1.0
            t_req = r_tot * 1.15 / (n_prop * (1.0 - t_ded))
            d_max = float(args.diameter or 4.0)
            h_sh, rho_v, mu_v = 4.5, 1025.9, 1.22e-3
        spec_dict["D_max_m"] = d_max
        spec_dict["n_propellers"] = n_prop
        spec_dict["conditions"] = [{
            "name": "design",
            "ship_speed_ms": v_ship,
            "thrust_req_N": t_req,
            "shaft_rpm": args.rpm,
            "wake_fraction_eff": w_eff,
            "thrust_deduction": t_ded,
            "eta_R": eta_r,
            "shaft_immersion_m": h_sh,
            "rho": rho_v,
            "mu": mu_v,
        }]
    elif args.rpm is not None:
        spec_dict["conditions"] = [{"name": "design", "shaft_rpm": args.rpm}]

    out_dir = wd / "blade_design"
    res = design_propeller(spec_dict, work_dir=wd if wd.is_dir() else None, out_dir=out_dir, export_cad=not args.no_cad, write_dossier=True)
    g = res.geometry_running
    bem = res.bem3d_steady
    st = res.strength
    ac = res.acoustics
    print(
        f"[hullres.blade] Certified {g.kind.upper()} Z={g.Z}, D={g.D_m:.3f} m, P/D(0.7R)={g.pitch_07_over_D:.4f}, "
        f"AE/A0={g.expanded_area_ratio:.4f}, Skew={g.skew_tip_deg:.1f} deg | "
        f"KT={bem['KT']:.4f}, 10KQ={bem['KQ10']:.4f}, eta_0={bem['eta_0']:.4f}, P_D={bem['P_D_W']/1000:.1f} kW | "
        f"von Mises={st['max_von_mises_MPa']:.1f} MPa, Fatigue SF={st['fatigue_safety_factor']:.2f}, "
        f"1xBPF={ac['dp_1BPF_kPa']:.2f} kPa -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
