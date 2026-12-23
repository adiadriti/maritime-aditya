"""PropForge Headless-First Command-Line Interface (`propforge {build, verify, optimize, serve, studio}`).

Invariant (AGENTS.md Section 5):
Headless subcommands (`build`, `verify`, `optimize`) NEVER import `webview` or initialize any GUI toolkit.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from propforge.schema import PRESET_REGISTRY, PropellerSpec, get_preset


def _load_spec_from_args(args: argparse.Namespace) -> PropellerSpec:
    if getattr(args, "spec", None):
        return PropellerSpec.load(Path(args.spec))
    preset_id = getattr(args, "preset", None) or "high_skew_5blade_merchant"
    return get_preset(preset_id)


def _cmd_build(args: argparse.Namespace) -> int:
    from propforge.gates_and_physics import (
        encode_assembly_hrbs,
        evaluate_class_rules,
        evaluate_lifting_line,
        export_audit_json,
        export_named_multisolid_stl,
        export_wavefront_obj,
    )
    from propforge.topology import build_fast_cfd_TrackA_assembly, export_nurbs_3dm

    spec = _load_spec_from_args(args)
    if args.mrf:
        spec.include_mrf_domain = True
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = spec.preset_id or "propforge_design"

    assembly = build_fast_cfd_TrackA_assembly(spec, compute_scalars=True)
    stl_rep = export_named_multisolid_stl(assembly, out_dir / f"{stem}_named_cfd.stl")
    obj_rep = export_wavefront_obj(assembly, out_dir / f"{stem}.obj")
    hrbs_path = out_dir / f"{stem}.hrbs"
    hrbs_path.write_bytes(encode_assembly_hrbs(spec, assembly))
    nurbs_rep = export_nurbs_3dm(spec, out_dir / f"{stem}_clocked_nurbs.3dm")

    ll = evaluate_lifting_line(spec)
    cr = evaluate_class_rules(spec, thrust_N=ll["thrust_N"], torque_Nm=ll["torque_Nm"])
    audit = export_audit_json(
        spec,
        assembly,
        out_dir / f"{stem}_audit.json",
        extra_reports={"lifting_line": ll, "class_rules": cr, "nurbs_3dm": nurbs_rep},
    )
    spec.save(out_dir / f"{stem}.propforge.json")

    print(
        json.dumps(
            {
                "status": "ok",
                "out_dir": str(out_dir.resolve()),
                "stl": stl_rep["path"],
                "obj": obj_rep["obj_path"],
                "hrbs": str(hrbs_path),
                "nurbs_3dm": nurbs_rep["path"],
                "watertight_2manifold": audit["watertight_audit"]["is_watertight_2manifold"],
                "eta_0": round(ll["eta_0_design"], 4),
                "dnv_abs_passed": cr["passed"],
            },
            indent=2,
        )
    )
    return 0 if audit["watertight_audit"]["is_watertight_2manifold"] else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    from propforge.gates_and_physics import evaluate_class_rules, evaluate_lifting_line
    from propforge.topology import build_cam_nurbs_assembly, build_fast_cfd_TrackA_assembly

    spec = _load_spec_from_args(args)
    assembly = build_fast_cfd_TrackA_assembly(spec, compute_scalars=False)
    cam = build_cam_nurbs_assembly(spec, n_u=37, n_v=25)
    ll = evaluate_lifting_line(spec)
    cr = evaluate_class_rules(spec, thrust_N=ll["thrust_N"], torque_Nm=ll["torque_Nm"])

    wt_ok = bool(assembly.watertight_report["is_watertight_2manifold"])
    seams_ok = not any(g["crosses_seam"] for g in cam["guide_reports"])
    rules_ok = bool(cr["passed"])
    all_ok = wt_ok and seams_ok and rules_ok

    print(
        json.dumps(
            {
                "passed": all_ok,
                "watertight_2manifold": wt_ok,
                "open_boundary_edges": assembly.watertight_report["open_boundary_edges"],
                "clocked_seams_clear": seams_ok,
                "dnv_abs_passed": rules_ok,
                "eta_0": round(ll["eta_0_design"], 4),
                "thrust_kN": round(ll["thrust_kN"], 2),
                "min_dnv_abs_margin_pct": round(cr["min_governing_margin_pct"], 2),
                "violations": cr["violations"],
            },
            indent=2,
        )
    )
    return 0 if all_ok else 1


def _cmd_optimize(args: argparse.Namespace) -> int:
    from propforge.optimization import OptimizationConfig, run_multiobjective_optimization

    spec = _load_spec_from_args(args)
    cfg = OptimizationConfig(
        algorithm="nsga3" if str(args.algo).lower() == "nsga3" else "nsga2",
        n_evaluations=int(args.evals),
        pop_size=int(args.pop_size),
        thrust_tol_rel=float(args.thrust_tol),
        verify_3d_manifold=not bool(args.skip_3d_check),
        seed=int(args.seed),
    )
    res = run_multiobjective_optimization(spec, cfg)
    out_p = Path(args.out)
    res.save(out_p)

    if res.best_efficiency_spec:
        best_p = out_p.with_name(f"{out_p.stem}_best_eta.propforge.json")
        PropellerSpec.model_validate(res.best_efficiency_spec).save(best_p)

    print(
        json.dumps(
            {
                "algorithm": res.algorithm,
                "n_evaluations": res.n_evaluations,
                "n_crashes": res.n_crashes,
                "crash_rate_pct": res.crash_rate_pct,
                "n_pareto": len(res.pareto_front),
                "best_eta_0": res.pareto_front[0]["eta_0"] if res.pareto_front else None,
                "elapsed_s": round(res.elapsed_s, 3),
                "out_file": str(out_p.resolve()),
            },
            indent=2,
        )
    )
    return 0 if (res.n_crashes == 0 and len(res.pareto_front) > 0) else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    from propforge.studio.server import run_studio_server

    run_studio_server(host=str(args.host), port=int(args.port), initial_preset=str(args.preset))
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    from propforge.studio.desktop import launch_studio_desktop

    return launch_studio_desktop(
        smoke_test=bool(args.smoke_test),
        receipt_path=Path(args.receipt) if args.receipt else None,
        initial_preset=str(args.preset),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="propforge",
        description="PropForge — Differentiable Parametric Marine Propulsion CAD, Meshing & Optimization Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    preset_choices = sorted(PRESET_REGISTRY.keys())

    # propforge build
    p_build = sub.add_parser("build", help="Headless dual-track CAD (.3dm) + watertight CFD mesh (.stl/.obj/.hrbs) build")
    p_build.add_argument("--preset", choices=preset_choices, default="high_skew_5blade_merchant")
    p_build.add_argument("--spec", type=str, default=None, help="Path to *.propforge.json or *.propforge.yaml")
    p_build.add_argument("--out-dir", type=str, default="build_out")
    p_build.add_argument("--mrf", action="store_true", help="Include boolean-subtracted cylindrical MRF fluid domain")
    p_build.set_defaults(func=_cmd_build)

    # propforge verify
    p_ver = sub.add_parser("verify", help="Headless 2-manifold watertightness, clocked-seam, and DNV/ABS gate verification")
    p_ver.add_argument("--preset", choices=preset_choices, default="high_skew_5blade_merchant")
    p_ver.add_argument("--spec", type=str, default=None)
    p_ver.set_defaults(func=_cmd_verify)

    # propforge optimize
    p_opt = sub.add_parser("optimize", help="Headless multi-objective pymoo (NSGA-II / NSGA-III) Pareto optimization")
    p_opt.add_argument("--preset", choices=preset_choices, default="high_skew_5blade_merchant")
    p_opt.add_argument("--spec", type=str, default=None)
    p_opt.add_argument("--algo", choices=["nsga2", "nsga3"], default="nsga2")
    p_opt.add_argument("--evals", type=int, default=24)
    p_opt.add_argument("--pop-size", type=int, default=8)
    p_opt.add_argument("--thrust-tol", type=float, default=0.12)
    p_opt.add_argument("--seed", type=int, default=42)
    p_opt.add_argument("--skip-3d-check", action="store_true")
    p_opt.add_argument("--out", type=str, default="pareto_front.json")
    p_opt.set_defaults(func=_cmd_optimize)

    # propforge serve
    p_srv = sub.add_parser("serve", help="Serve PropForge Studio workbench offline on http://127.0.0.1:8050")
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8050)
    p_srv.add_argument("--preset", choices=preset_choices, default="high_skew_5blade_merchant")
    p_srv.set_defaults(func=_cmd_serve)

    # propforge studio
    p_stu = sub.add_parser("studio", help="Launch standalone dark-mode Windows desktop PropForge Studio (pywebview)")
    p_stu.add_argument("--smoke-test", action="store_true", help="Verify bridge + WebGL2 shaders and auto-exit <3s")
    p_stu.add_argument("--receipt", type=str, default=None, help="Optional JSON health receipt path for --smoke-test")
    p_stu.add_argument("--preset", choices=preset_choices, default="high_skew_5blade_merchant")
    p_stu.set_defaults(func=_cmd_studio)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
