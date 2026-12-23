"""Reproduce the isolated, single-thread P4119 steady BEM grid study.

Run from MaritimeStudio with python tools/p4119_panel_study.py.
Use --output to preserve the existing evidence when repeating the study.
The default adds two finer meshes and two single-axis controls at light load.
No CFD software is required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "benchmarks" / "verification" / "p4119" / "panels.json"
GRIDS = ((12, 16), (18, 24), (27, 36))
EXTRA_GRIDS = ((32, 44), (36, 48))
# Complete the 2 × 2 grid of endpoints from 27 × 36 to 36 × 48.
CONTROLS = ((27, 48), (36, 36))
POINTS = (.500, .833, 1.100)
OPTIONS = dict(include_hub=True, pressure_kutta_iters=3, roughness_kp_m=5e-6,
               wake_rollup_iters=1, wake_alignment_model="prescribed_helical")


def windows_limits(limit_gb):
    """Enforce process commit limits and keep interactive work responsive."""
    import win32api
    import win32job
    import win32process

    process = win32api.GetCurrentProcess()
    win32process.SetPriorityClass(process, win32process.BELOW_NORMAL_PRIORITY_CLASS)
    job = win32job.CreateJobObject(None, f"p4119_panels_{os.getpid()}")
    key = win32job.JobObjectExtendedLimitInformation
    limits = win32job.QueryInformationJobObject(job, key)
    limits["ProcessMemoryLimit"] = limit_gb * 1_000_000_000
    limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY
    win32job.SetInformationJobObject(job, key, limits)
    win32job.AssignProcessToJobObject(job, process)
    return job


def pressure_breakdown(sol):
    """Integrate unmodified Cp for the right-hand rotor in uniform flow.

    Cp is based on the mean squared incident speed per radial strip. Split
    panels crossing the 2% chord cut by their fractional chordwise overlap.
    The difference from the reported pressure force isolates the solver's
    leading-edge suction rotation. No flow or load inputs are changed.
    """
    import numpy as np

    m = sol.mesh
    nb, nr, nc = m.n_blade_panels, m.n_rad, m.n_chord_half
    arm = m.centers[:nb] - m.disk_center_cfd_m
    speed_sq = sol.cond.V_A_mean**2 + sol.omega_rad_s**2 * np.sum(arm[:, 1:]**2, axis=1)
    dynamic = .5 * sol.cond.rho * speed_sq.reshape(nr, -1).mean(axis=1, keepdims=True)
    force = -(dynamic * sol.cp_blade).reshape(nb, 1) * m.normals[:nb] * m.areas[:nb, None]
    scale = m.Z / (sol.cond.rho * sol.n_rps**2 * m.D_m**4)
    kt = -force[:, 0].reshape(nr, -1) * scale
    q10 = np.cross(arm, force)[:, 0].reshape(nr, -1) * (10 * scale / m.D_m)
    xi = .5 * (1 - np.cos(np.linspace(0., np.pi, nc + 1)))
    wrap = np.r_[xi[:0:-1], xi]
    fraction = np.diff(np.minimum(wrap, .02)) / np.diff(wrap)
    return {
        "n_rad": nr, "n_chord_half": nc,
        "raw_KT": kt.sum(), "raw_10KQ": q10.sum(),
        "raw_first_2pct_KT": (kt @ fraction).sum(), "raw_first_2pct_10KQ": (q10 @ fraction).sum(),
        "rotation_KT": sol.KT_pressure - kt.sum(),
        "rotation_10KQ": 10 * sol.KQ_pressure - q10.sum(),
    }


def summarize(sol, ref):
    import numpy as np

    s = sol.as_summary_dict()
    nr, nc = sol.mesh.n_rad, sol.mesh.n_chord_half
    row = {k: s[k] for k in ("KT", "10KQ", "eta_0", "KT_pressure", "KT_viscous",
                            "cp_min", "max_kutta_cp_mismatch", "kutta_iterations")}
    i, k = np.unravel_index(np.argmin(sol.cp_blade), sol.cp_blade.shape)
    worst = np.argmax(np.abs(sol.kutta_residual_cp))
    row.update(n_rad=nr, n_chord_half=nc, blade_panels=sol.mesh.n_blade_panels,
               KQ_pressure=sol.KQ_pressure, KQ_viscous=sol.KQ_viscous,
               max_kutta_r_over_R=float(sol.r_over_R[worst]),
               cp_min_r_over_R=float(sol.r_over_R[i]),
               cp_min_x_over_c=float(sol.mesh.xi_wrap_centers[k]),
               cp_min_side="pressure" if k < nc else "suction",
               KT_relative_error=sol.KT / ref[1] - 1,
               KQ_relative_error=sol.KQ10 / ref[2] - 1)
    print(f"J={sol.J:.3f}  {nr:2d} x {nc:2d}  KT={sol.KT:.7f}  "
          f"10KQ={sol.KQ10:.7f}  min Cp={s['cp_min']:.4f}  "
          f"max |dCp|={s['max_kutta_cp_mismatch']:.7f}", flush=True)
    return row


def study(extended):
    import numpy as np
    import scipy
    from hullres.blade import bem3d, benchmarks, p4119_reference

    case = benchmarks.get_benchmark("P4119")
    geom = case.geometry_builder(15)
    results = []
    extension = {}
    for j in POINTS:
        cond = case.operating_condition(J=j)
        ref, = p4119_reference.OPEN_WATER[p4119_reference.OPEN_WATER[:, 0] == j]
        rows, changes = [], []
        previous = None
        light_load = extended and j == 1.1
        breakdown = []
        for nr, nc in GRIDS + (EXTRA_GRIDS if light_load else ()):
            sol = bem3d.solve_steady_bem3d(geom, cond, n_rad=nr, n_chord_half=nc, **OPTIONS)
            rows.append(summarize(sol, ref))
            if light_load:
                breakdown.append(pressure_breakdown(sol))
            if previous is not None:
                comparison = bem3d.panel_sensitivity(previous, sol)
                changes.append({key: comparison[key] for key in
                                ("relative_change_KT", "relative_change_KQ", "within_limits")})
            previous = sol
        if light_load:
            controls = []
            for nr, nc in CONTROLS:
                sol = bem3d.solve_steady_bem3d(geom, cond, n_rad=nr, n_chord_half=nc, **OPTIONS)
                controls.append(summarize(sol, ref))
            extra_pairs = changes[len(GRIDS) - 1:]
            extension = dict(J=j, starting_grid=GRIDS[-1], grids=rows[len(GRIDS):],
                             adjacent_pairs=extra_pairs, pressure_breakdown=breakdown,
                             single_axis_controls=controls,
                             both_pairs_within_limits=all(c["within_limits"] for c in extra_pairs))
        base_pairs = changes[:len(GRIDS) - 1]
        results.append(dict(J=j, measured={"KT": ref[1], "10KQ": ref[2]},
                            grids=rows[:len(GRIDS)], adjacent_pairs=base_pairs,
                            both_pairs_within_limits=all(c["within_limits"] for c in base_pairs)))
    return {
        "method": "P4119 steady BEM, blade loads only, hub included in flow",
        "reference": p4119_reference.REFERENCE,
        "reference_url": p4119_reference.SOURCE_URL + "#page=69",
        "model": dict(D_m=geom.D_m, n_rps=case.shaft_rps, rho_kg_m3=case.rho_test,
                      nu_m2_s=case.nu_test, geometry_stations=len(geom.stations),
                      section_samples=len(geom.stations[0].xi), **OPTIONS),
        "screen": dict(relative_limit=comparison["relative_limit"], kutta_limit=comparison["kutta_limit"],
                       basis="Absolute adjacent load change divided by finer magnitude. "
                             "Kutta residual checked on both grids."),
        "versions": dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         numba=sys.modules["numba"].__version__ if bem3d._HAS_NUMBA else None),
        "sha256": {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                   for m in (bem3d, benchmarks, p4119_reference)},
        "points": results,
        "light_load_extension": extension,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--three-grids-only", action="store_true",
                        help="Omit supplemental grids and use a 1 GB Windows commit limit.")
    args = parser.parse_args()
    if args.three_grids_only and args.output.resolve() == DEFAULT_OUTPUT:
        parser.error("Use a separate --output for the shorter study to preserve the complete evidence.")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    sys.path.insert(0, str(ROOT))
    job = windows_limits(1 if args.three_grids_only else 2) if sys.platform == "win32" else None
    report = study(extended=not args.three_grids_only)
    if job is not None:
        import win32job
        usage = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        print(f"Peak process commit {usage['PeakProcessMemoryUsed'] / 1e6:.1f} MB")
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    target = args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    # Replace only after the complete study serializes with finite results.
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp) / target.name
        path.write_text(payload, encoding="utf-8", newline="\n")
        path.replace(target)
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
