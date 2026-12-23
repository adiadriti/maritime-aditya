"""Probe what a Fluent session offers for the body-force propeller disk, without iterating: the momentum source terms
of the fluid zone (mixture phase and zone), the options a term takes, whether the disk's named expressions
(Position.x/y/z, IF, sqrt) are kept, what the VolumeInt report of the x-source gives for a test load of 1 N, the
disk's volume as the cells carry it against the exact one, and the inflow speed (area mean and plain mean).

    python tools/probe_disk.py <run folder with solver/*_final.cas.h5 and hydro/hull_params.json> [config.yaml]

Writes <run folder>/probe_disk/probe_disk.json (Fluent runs in that folder, not in the run's solver/).  Needs Ansys Fluent and a licence (one short session)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    import argparse

    import yaml

    from hullres import powering, solver_pyfluent as sol

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work_dir", help="Run folder containing solver/*_final.cas.h5 and hydro/hull_params.json")
    ap.add_argument("config", nargs="?", default=None, help="Optional config YAML path (defaults to <work_dir>/config_run.yaml)")
    ap.add_argument("--case", default=None, help="Explicit .cas.h5 path (defaults to newest solver/*_final.cas.h5)")
    ap.add_argument("--out", default=None, help="Output folder for probe_disk.json (defaults to <work_dir>/probe_disk)")
    args = ap.parse_args(argv)

    work = Path(args.work_dir).resolve()
    cfg_path = Path(args.config) if args.config else work / "config_run.yaml"
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg.setdefault("propeller", {})["model"] = "disk"
    params = json.loads((work / "hydro" / "hull_params.json").read_text(encoding="utf-8"))
    case = Path(args.case).resolve() if args.case else next(iter(sorted((work / "solver").glob("*_final.cas.h5"))), None)
    if case is None or not case.is_file():
        print("no *_final.cas.h5 in", work / "solver")
        return 2
    out: dict = {"case": case.name}
    lines: list = []
    probe_dir = Path(args.out).resolve() if args.out else work / "probe_disk"   # its own folder: keeps solver/ clean
    probe_dir.mkdir(parents=True, exist_ok=True)
    solver = sol.launch_solver(cfg, cwd=probe_dir)
    try:
        solver.settings.file.read_case_data(file_name=str(case))
        zones = sol.discover_zones(solver, lines.append, cfg)
        S = solver.settings
        for zone in zones.get("fluid") or []:
            fz = S.setup.cell_zone_conditions.fluid[zone]
            for where, get in (("mixture", lambda: fz.phase["mixture"].sources), ("zone", lambda: fz.sources)):
                try:
                    src = get()
                    names = [str(n) for n in src.terms.get_object_names()]
                    info = {"terms": names}
                    if names:
                        try:
                            info["options"] = list(src.terms[names[0]][0].option.allowed_values())
                        except Exception as exc:
                            info["options_error"] = str(exc)
                    out[f"{where}:{zone}"] = info
                except Exception as exc:
                    out[f"{where}:{zone}"] = {"error": f"{type(exc).__name__}: {exc}"}
        hull = powering.load_hull(work)
        geo = powering.place_inflow(powering.disk_geometry(params, cfg), hull)
        out["inflow_plane"] = {k: geo[k] for k in ("inflow_x", "inflow_offset_over_D", "inflow_blocked", "inflow_moved")}
        info = powering.setup_disk(solver, cfg, params, zones, lines.append, geometry=geo)
        out["setup_disk"] = {k: v for k, v in info.items() if k != "geometry"}
        out["domain"] = (params.get("domain") or {}).get("symmetry")      # a half domain carries half the disk
        ne = S.setup.named_expressions
        names = [str(n) for n in ne.get_object_names()]
        out["expressions"] = {}
        # get_value is inactive for a position-dependent expression (prop_src_*): "valid" false there is normal
        for name in ("T_prop", "Q_prop", "prop_src_x", "prop_src_y", "prop_src_z"):
            e = {"kept": name in names}
            if e["kept"]:
                try:
                    gv = ne[name].get_value
                    e["valid"] = (not hasattr(gv, "is_active")) or bool(gv.is_active())
                except Exception as exc:
                    e["valid_error"] = str(exc)
            out["expressions"][name] = e
        out["terms_after"] = {}                                 # what the source terms of every zone hold after they were set
        for part in (info.get("where") or "").split(", "):
            if " of " not in part or not info.get("terms"):
                continue
            where, zone = part.split(" of ", 1)
            fz = S.setup.cell_zone_conditions.fluid[zone]
            src = fz.phase["mixture"].sources if where == "mixture" else fz.sources
            row = {}
            for c, nm in info["terms"].items():
                try:
                    row[nm] = src.terms[nm]()
                except Exception as exc:
                    row[nm] = f"{type(exc).__name__}: {exc}"
            try:
                row["enabled"] = src.enable()
            except Exception as exc:
                row["enabled"] = f"{type(exc).__name__}: {exc}"
            out["terms_after"][zone] = row
        if info.get("enabled"):
            names = info.get("applied_report")
            out["T_applied_for_0N"] = powering.applied_thrust(solver, names)
            powering.set_load(solver, 1.0, 0.0)
            out["T_applied_for_1N"] = powering.applied_thrust(solver, names)
            out["T_applied_per_zone_for_1N"] = {n: powering.applied_thrust(solver, [n]) for n in (names or [])}
            half = (params.get("domain") or {}).get("symmetry") != "full"
            # the disk's volume as the cells carry it (cells whose centre is in the disk), against the exact volume:
            # a ratio far from 1 explains a thrust share far from 1
            dy, dz = f"(Position.y - ({geo['y']:.9g} [m]))", f"(Position.z - ({geo['z']:.9g} [m]))"
            r = f"sqrt({dy}*{dy} + {dz}*{dz})"
            ne["prop_ind"] = {"definition": (f"IF(abs(Position.x - ({geo['x']:.9g} [m])) <= {0.5 * geo['thickness']:.9g} [m], "
                                             f"IF({r} >= {geo['hub_ratio'] * geo['R']:.9g} [m], IF({r} <= {geo['R']:.9g} [m], 1, 0), 0), 0)")}
            vols = {}
            for i, zone in enumerate(info.get("zones") or []):
                nm = f"disk_volume_{i + 1}"
                if sol._add_expression_report(S.solution.report_definitions, lines.append, nm, f"VolumeInt(prop_ind, ['{zone}'])"):
                    vols[zone] = powering.applied_thrust(solver, [nm])        # reads any single-valued report
            exact = math.pi * (geo["R"] ** 2 - (geo["hub_ratio"] * geo["R"]) ** 2) * geo["thickness"] * (0.5 if half else 1.0)
            got = [v for v in vols.values() if v is not None]
            out["disk_volume"] = {"per_zone_m3": vols, "exact_m3": exact, "ratio": (sum(got) / exact) if got else None}
            det: dict = {}
            out["inflow_speed"] = powering.inflow_speed(solver, geo, half=half, hull=hull, details=det)
            out["inflow_details"] = det
            out["speed"] = params["speed"]["V"]
    finally:
        out["log"] = lines
        (probe_dir / "probe_disk.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        try:
            solver.exit()
        except Exception:
            pass
    print(json.dumps(out, indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
