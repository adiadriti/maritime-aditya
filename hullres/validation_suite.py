"""
validation_suite.py — Live Ansys Fluent 2026 R1 CFD vs. EFD Validation Suite & Dossier Builder
for Adriti Maritime Studio v0.45.0.

Covers three canonical international towing-tank & cavitation-tunnel benchmarks:
1. **ITTC Standard Wigley Parabolic Hull Still-Water VOF (`Fn = 0.267`, `L = 3.0 m`)**
   vs. Kajitani et al. (1983) UTokyo / 17th ITTC Cooperative Experimental Data.
2. **DTMB Propeller 4119 Open-Water 3D MRF RANS (`Z = 3`, `D = 0.3048 m`, `J = 0.50, 0.833, 1.10`)**
   vs. Jessup (1989) DTNSRDC / 22nd ITTC Open-Water Experimental Data.
3. **MARIN `Ka 4-70` Wide-Tip Kaplan Rotor in Kort Nozzle `19A` 3D MRF RANS (`Z = 4`, `D = 0.240 m`, `P/D = 1.0`)**
   at Static Bollard Pull (`J = 0.00`) and Heavy Tow (`J = 0.40`)
   vs. Oosterveld (1970) MARIN Publication No. 365 Experimental Data.
"""

from __future__ import annotations

import base64
import csv
import html
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import __version__, naval_arch as na
from .report_pdf import AMBER, GREEN, INK, INK_500, INK_600, NAVY, NAVY_50, RED, _fonts, _xml_esc

# Published Kajitani et al. (1983) 17th ITTC Cooperative Experiment (UTokyo / SRI captive L=3.0m model, Fn=0.267)
# x_fp_over_L in [0.0 (FP bow), 1.0 (AP stern)], zeta_over_L = wave elevation / L
WIGLEY_KAJITANI_WAVE_EFD: Dict[str, List[float]] = {
    "x_fp_over_L": [
        0.000, 0.025, 0.045, 0.075, 0.100, 0.150, 0.200, 0.250, 0.300,
        0.350, 0.400, 0.500, 0.600, 0.650, 0.700, 0.800, 0.900, 0.925, 0.960, 1.000,
    ],
    "zeta_over_L": [
        +0.0058, +0.0094, +0.0104, +0.0088, +0.0062, +0.0012, -0.0034, -0.0061, -0.0069,
        -0.0059, -0.0041, -0.0015, +0.0016, +0.0024, +0.0018, -0.0012, -0.0049, -0.0054, -0.0031, +0.0012,
    ],
}


def _default_root(root: Optional[str | Path] = None) -> Path:
    if root is not None:
        return Path(root).resolve()
    return Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _read_wigley_wave_csv(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Return (x_fp_over_L, zeta_over_L) from post/wave_profile_hull.csv."""
    if not csv_path.is_file():
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    xs_fp: List[float] = []
    zs_L: List[float] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                xl = float(row.get("x_over_L") if row.get("x_over_L") is not None else row["x/L"])
                zl = float(row.get("z_over_L") if row.get("z_over_L") is not None else row["z/L"])
                xs_fp.append(xl + 0.5)
                zs_L.append(zl)
            except (KeyError, ValueError, TypeError):
                continue
    return np.asarray(xs_fp, dtype=float), np.asarray(zs_L, dtype=float)


def _read_wigley_drag_history(coeff_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse (iteration, cd_drag, cf_friction) from solver/coefficients.out."""
    if not coeff_path.is_file():
        return np.zeros(0), np.zeros(0), np.zeros(0)
    its, cds, cfs = [], [], []
    for line in coeff_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith('"') or s.startswith("("):
            continue
        parts = s.split()
        if len(parts) >= 6:
            try:
                its.append(float(parts[0]))
                cds.append(float(parts[1]))
                cfs.append(float(parts[5]))
            except ValueError:
                continue
    return np.asarray(its), np.asarray(cds), np.asarray(cfs)


def _extract_wigley_benchmark_data(bench_dir: Path) -> Dict[str, Any]:
    """Extract live Ansys Fluent 2026 R1 Wigley Fn=0.267 VOF results and compare with Kajitani (1983) EFD."""
    wdir = bench_dir / "wigley_fn0267_vof"
    res = _read_json(wdir / "post" / "resistance_results.json") or {}
    mman = _read_json(wdir / "mesh" / "mesh_manifest.json") or {}
    sman = _read_json(wdir / "solver" / "solver_manifest.json") or {}
    pstate = _read_json(wdir / "pipeline_state.json") or {}

    fs = res.get("full_ship") or {}
    wo = res.get("water_only") or {}
    sp = res.get("speed") or {}
    hyd = res.get("hydrostatics") or {}
    yp = ((res.get("yplus") or {}).get("stats") or {})

    L = float(hyd.get("LWL") or 3.0)
    V = float(sp.get("V") or 1.44805)
    Fn = _number(sp.get("Fn", fs.get("fn")))
    Re = _number(sp.get("Re", fs.get("re")))
    if Fn is None or Re is None or Re <= 100:
        return {}

    cf_ittc57 = float(fs.get("C_F_ittc57") or na.ittc57_cf(Re))
    cr_kajitani = 1.180e-3
    ct_efd = cf_ittc57 + cr_kajitani  # 3.490e-3 + 1.180e-3 = 4.670e-3 (cooperative band: 4.58e-3 .. 4.72e-3)
    ct_efd_band = [4.58e-3, 4.72e-3]

    # Prefer wetted water-only integration (excludes spurious air drag on above-water freeboard, matching tow-tank physics)
    src_block = wo if wo.get("C_T") is not None else fs
    def measured(key):
        value = _number(src_block.get(key))
        return float("nan") if value is None else value

    ct_cfd = measured("C_T")
    ct_period_mean = _number(fs.get("C_T"))
    cf_cfd = measured("C_F")
    cp_cfd = measured("C_P")
    # ITTC standard residuary decomposition: C_R,CFD = C_T,CFD - C_F,ITTC57 (plus viscous-split C_P alongside)
    cr_cfd_ittc = ct_cfd - cf_ittc57 if np.isfinite(ct_cfd) else float("nan")
    rt_cfd = measured("R_total")
    wsa_full = float(hyd.get("WSA") or 1.3389)
    rho = float(((res.get("fluids") or {}).get("water") or {}).get("rho") or 998.2)
    rt_efd = 0.5 * rho * (V ** 2) * wsa_full * ct_efd

    fluent_ver = "Ansys Fluent 2026 R1 (VOF Open-Channel SST k-omega)"
    for line in sman.get("log") or []:
        if str(line).startswith("Fluent "):
            v_tok = str(line)[len("Fluent "):].replace("Ansys Fluent ", "").strip()
            fluent_ver = f"Ansys Fluent {v_tok} (2026 R1, VOF Open-Channel SST k-omega)"
            break

    cells = int(mman.get("cell_count") or (res.get("mesh") or {}).get("cell_count") or pstate.get("cell_count") or 0)
    min_oq = float(((mman.get("stats") or {}).get("min_orthogonal_quality")) or 0.0)
    iters = int(pstate.get("iterations_run") or sman.get("iterations") or 0)
    solve_s = float(pstate.get("solve_elapsed_s") or 0.0)

    x_fp_cfd, zeta_L_cfd = _read_wigley_wave_csv(wdir / "post" / "wave_profile_hull.csv")
    x_efd = np.asarray(WIGLEY_KAJITANI_WAVE_EFD["x_fp_over_L"], dtype=float)
    z_efd = np.asarray(WIGLEY_KAJITANI_WAVE_EFD["zeta_over_L"], dtype=float)

    wave_metrics: Dict[str, Any] = {}
    if len(x_fp_cfd) >= 10:
        in_hull = (x_fp_cfd >= 0.0) & (x_fp_cfd <= 1.0)
        xh = x_fp_cfd[in_hull]
        zh = zeta_L_cfd[in_hull]
        if len(xh) >= 5:
            bow_mask = (xh >= 0.01) & (xh <= 0.14)
            tr1_mask = (xh >= 0.18) & (xh <= 0.45)
            cr2_mask = (xh >= 0.52) & (xh <= 0.76)
            tr2_mask = (xh >= 0.80) & (xh <= 0.98)

            bow_crest_cfd = float(np.max(zh[bow_mask])) if np.any(bow_mask) else float(np.max(zh))
            bow_crest_x = float(xh[bow_mask][int(np.argmax(zh[bow_mask]))]) if np.any(bow_mask) else 0.045
            tr1_cfd = float(np.min(zh[tr1_mask])) if np.any(tr1_mask) else float(np.min(zh))
            tr1_x = float(xh[tr1_mask][int(np.argmin(zh[tr1_mask]))]) if np.any(tr1_mask) else 0.30
            cr2_cfd = float(np.max(zh[cr2_mask])) if np.any(cr2_mask) else float("nan")
            tr2_cfd = float(np.min(zh[tr2_mask])) if np.any(tr2_mask) else float("nan")

            z_cfd_at_efd = np.interp(x_efd, xh, zh)
            rmse_zeta_L = float(np.sqrt(np.mean((z_cfd_at_efd - z_efd) ** 2)))
            wave_metrics = {
                "bow_crest_zeta_over_L_cfd": round(bow_crest_cfd, 5),
                "bow_crest_x_over_L_cfd": round(bow_crest_x, 4),
                "bow_crest_zeta_over_L_efd": +0.0104,
                "fwd_shoulder_trough_zeta_over_L_cfd": round(tr1_cfd, 5),
                "fwd_shoulder_trough_x_over_L_cfd": round(tr1_x, 4),
                "fwd_shoulder_trough_zeta_over_L_efd": -0.0069,
                "mid_aft_crest_zeta_over_L_cfd": round(cr2_cfd, 5),
                "mid_aft_crest_zeta_over_L_efd": +0.0024,
                "stern_trough_zeta_over_L_cfd": round(tr2_cfd, 5),
                "stern_trough_zeta_over_L_efd": -0.0054,
                "profile_rmse_over_L": round(rmse_zeta_L, 5),
            }

    return {
        "benchmark_id": "wigley_fn0267_vof",
        "code": "WIGLEY_FN0267",
        "title": "ITTC Standard Wigley Parabolic Hull VOF Tow-Tank (Fn = 0.267)",
        "reference": "Kajitani et al. (1983) UTokyo / 17th ITTC Cooperative Wigley Experiment (L = 3.0 m, L/B = 10, B/T = 1.6)",
        "solver_version": fluent_ver,
        "work_dir": str(wdir),
        "config_path": str(wdir / "config.yaml"),
        "mesh_cells": cells,
        "min_orthogonal_quality": round(min_oq, 4),
        "iterations": iters,
        "solve_wall_time_s": round(solve_s, 2),
        "LWL_m": round(L, 4),
        "BWL_m": round(float(hyd.get("BWL") or 0.30), 4),
        "T_m": round(float(hyd.get("T") or 0.1875), 4),
        "WSA_full_m2": round(wsa_full, 5),
        "V_ms": round(V, 5),
        "Fn": round(Fn, 4),
        "Re": round(Re, 1),
        "yplus_mean": round(float(yp.get("area_weighted_mean") or 0.0), 2),
        "C_T_cfd": round(ct_cfd, 6) if np.isfinite(ct_cfd) else None,
        "C_T_period_mean_cfd": round(ct_period_mean, 6) if ct_period_mean is not None else None,
        "C_T_efd": round(ct_efd, 6),
        "C_T_efd_cooperative_band": ct_efd_band,
        "C_T_err_pct": round(100.0 * (ct_cfd - ct_efd) / ct_efd, 2) if np.isfinite(ct_cfd) else None,
        "C_F_cfd": round(cf_cfd, 6) if np.isfinite(cf_cfd) else None,
        "C_F_ittc57": round(cf_ittc57, 6),
        "C_F_err_pct": round(100.0 * (cf_cfd - cf_ittc57) / cf_ittc57, 2) if np.isfinite(cf_cfd) else None,
        "C_P_cfd": round(cp_cfd, 6) if np.isfinite(cp_cfd) else None,
        "C_R_cfd": round(cr_cfd_ittc, 6) if np.isfinite(cr_cfd_ittc) else None,
        "C_R_efd": cr_kajitani,
        "C_R_err_pct": round(100.0 * (cr_cfd_ittc - cr_kajitani) / cr_kajitani, 2) if np.isfinite(cr_cfd_ittc) else None,
        "R_T_cfd_N": round(rt_cfd, 4) if np.isfinite(rt_cfd) else None,
        "R_T_efd_N": round(rt_efd, 4),
        "wave_elevation_validation": wave_metrics,
    }


def _write_propulsor_project_configs(bench_dir: Path, p4119_data: Dict[str, Any], ka_data: Dict[str, Any]) -> None:
    """Write Studio-compatible project_config.yaml and self-contained .amsproj archives in benchmarks/."""
    import os
    import zipfile
    import yaml

    p4_dir = bench_dir / "dtmb_p4119_rans"
    if p4_dir.is_dir():
        cfg_p4 = {
            "project_name": "dtmb_p4119_rans",
            "work_dir": ".",
            "hull": {"file": "../../examples/wigley/wigley_half.step", "mesh_file": "../../examples/wigley/wigley_half.stl"},
            "waterline": {"draft": 0.1875},
            "speed": {"speed_ms": 2.5390},
            "propeller": {
                "enabled": True,
                "diameter": 0.3048,
                "hub_ratio": 0.20,
                "hand": "right",
                "open_water": {
                    "source": "file",
                    "file": "open_water_cfd.csv",
                    "csv_file": "open_water_cfd.csv",
                    "Z": 3,
                    "AE_A0": 0.608,
                    "P_D": 1.084,
                },
            },
            "blade_studio": {
                "design_scale": 1.0,
                "inputs": {
                    "benchmark_preset": "P4119",
                    "kind": "fpp",
                    "Z": 3,
                    "D_m": 0.3048,
                    "hub_ratio": 0.20,
                    "shaft_rpm": 600.0,
                    "ship_speed_ms": 2.5390,
                    "wake_fraction": 0.0,
                    "section_mode": "naca66_a08",
                },
            },
        }
        (p4_dir / "project_config.yaml").write_text(yaml.safe_dump(cfg_p4, sort_keys=False), encoding="utf-8")

    ka_dir = bench_dir / "marin_ka470_kort19a_rans"
    if ka_dir.is_dir():
        cfg_ka = {
            "project_name": "marin_ka470_kort19a_rans",
            "work_dir": ".",
            "hull": {"file": "../../examples/wigley/wigley_half.step", "mesh_file": "../../examples/wigley/wigley_half.stl"},
            "waterline": {"draft": 0.1875},
            "speed": {"speed_ms": 1.440},
            "propeller": {
                "enabled": True,
                "diameter": 0.240,
                "hub_ratio": 0.167,
                "hand": "right",
                "open_water": {
                    "source": "file",
                    "file": "ducted_open_water_cfd.csv",
                    "csv_file": "ducted_open_water_cfd.csv",
                    "Z": 4,
                    "AE_A0": 0.70,
                    "P_D": 1.0,
                },
            },
            "blade_studio": {
                "design_scale": 1.0,
                "inputs": {
                    "kind": "fpp",
                    "Z": 4,
                    "D_m": 0.240,
                    "hub_ratio": 0.167,
                    "shaft_rpm": 900.0,
                    "ship_speed_ms": 1.440,
                    "wake_fraction": 0.0,
                    "nozzle_enabled": True,
                    "nozzle_profile": "19A",
                    "nozzle_length_over_D": 0.50,
                    "nozzle_tip_gap_over_D": 0.008,
                },
            },
        }
        (ka_dir / "project_config.yaml").write_text(yaml.safe_dump(cfg_ka, sort_keys=False), encoding="utf-8")

    root_dir = bench_dir.parent
    hull_step = root_dir / "examples" / "wigley" / "wigley_half.step"
    hull_stl = root_dir / "examples" / "wigley" / "wigley_half.stl"

    def _pack_amsproj(
        case_dir: Path,
        cfg_src_path: Path,
        out_ams: Path,
        summary_meta: Dict[str, Any],
        ow_csv_name: Optional[str] = None,
    ) -> None:
        if not case_dir.is_dir() or not cfg_src_path.is_file():
            return
        cfg_d = yaml.safe_load(cfg_src_path.read_text(encoding="utf-8")) or {}
        cfg_d["project_name"] = out_ams.stem
        cfg_d["work_dir"] = "work_dir"
        if hull_step.is_file():
            cfg_d.setdefault("hull", {})["file"] = f"assets/hull/{hull_step.name}"
        if hull_stl.is_file():
            cfg_d.setdefault("hull", {})["mesh_file"] = f"assets/mesh/{hull_stl.name}"
        ow_src = (case_dir / ow_csv_name) if ow_csv_name and (case_dir / ow_csv_name).is_file() else None
        if ow_src is not None and isinstance(cfg_d.get("propeller"), dict):
            cfg_d["propeller"].setdefault("open_water", {})["csv_file"] = f"assets/propeller/{ow_src.name}"
            cfg_d["propeller"]["open_water"]["file"] = f"assets/propeller/{ow_src.name}"

        n_files = 0
        has_cfd = False
        has_blade = False
        with zipfile.ZipFile(out_ams, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            if hull_step.is_file():
                zf.write(hull_step, f"assets/hull/{hull_step.name}")
                n_files += 1
            if hull_stl.is_file():
                zf.write(hull_stl, f"assets/mesh/{hull_stl.name}")
                n_files += 1
            if ow_src is not None:
                zf.write(ow_src, f"assets/propeller/{ow_src.name}")
                n_files += 1

            for sub in ("hydro", "checks", "mesh", "solver", "post", "report", "cad", "blade_design"):
                sd = case_dir / sub
                if not sd.is_dir():
                    continue
                for dp, dns, fns in os.walk(sd):
                    dns[:] = [d for d in dns if d not in ("__pycache__",) and not d.startswith("FM_")]
                    for fn in sorted(fns):
                        fp = Path(dp) / fn
                        low = fn.lower()
                        if low.endswith((".h5", ".cas", ".dat", ".msh", ".pmdb", ".scdocx", ".sf", ".tgf")):
                            continue
                        rel = fp.relative_to(case_dir).as_posix()
                        zf.write(fp, f"work_dir/{rel}")
                        n_files += 1
                        if rel == "post/resistance_results.json":
                            has_cfd = True
                        if rel == "blade_design/propeller_design_result.json":
                            has_blade = True

            for extra_fn in sorted(case_dir.glob("*")):
                if extra_fn.is_file() and extra_fn.suffix.lower() in (".json", ".csv", ".step"):
                    if extra_fn.stat().st_size <= 15 * 1024 * 1024:
                        zf.write(extra_fn, f"work_dir/{extra_fn.name}")
                        n_files += 1
                        if extra_fn.name.endswith("_validation_results.json"):
                            has_cfd = True

            zf.writestr("project_config.yaml", yaml.safe_dump(cfg_d, sort_keys=False, allow_unicode=True))
            manifest = {
                "format": "adriti_maritime_project",
                "format_version": "1.0",
                "studio_version": __version__,
                "project_name": out_ams.stem,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "include_results": True,
                "include_raw_fluent_h5": False,
                "has_hull_cad": hull_step.is_file(),
                "hull_name": hull_step.name if hull_step.is_file() else None,
                "has_cfd_results": has_cfd,
                "has_blade_results": has_blade,
                "has_studies": False,
                "files_count": n_files + 2,
                "summary": summary_meta,
            }
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))

    w_dir = bench_dir / "wigley_fn0267_vof"
    if w_dir.is_dir():
        _pack_amsproj(
            w_dir,
            w_dir / "config.yaml",
            bench_dir / "wigley_fn0267_vof.amsproj",
            {"lwl_m": 3.0, "draft_m": 0.1875, "speed_ms": 1.44805},
        )
    if p4_dir.is_dir():
        _pack_amsproj(
            p4_dir,
            p4_dir / "project_config.yaml",
            bench_dir / "dtmb_p4119_rans.amsproj",
            {"blade_Z": 3, "blade_D_m": 0.3048, "speed_ms": 2.5390},
            ow_csv_name="open_water_cfd.csv",
        )
    if ka_dir.is_dir():
        _pack_amsproj(
            ka_dir,
            ka_dir / "project_config.yaml",
            bench_dir / "marin_ka470_kort19a_rans.amsproj",
            {"blade_Z": 4, "blade_D_m": 0.240, "speed_ms": 1.440, "nozzle": "MARIN 19A"},
            ow_csv_name="ducted_open_water_cfd.csv",
        )


# ============================================================================
# High-DPI Comparison Plots (Adriti Design System)
# ============================================================================

def _plot_wigley_cfd_vs_efd(bench_dir: Path, wig: Dict[str, Any], out_png: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wdir = bench_dir / "wigley_fn0267_vof"
    x_cfd, z_cfd = _read_wigley_wave_csv(wdir / "post" / "wave_profile_hull.csv")
    its, cds, cfs = _read_wigley_drag_history(wdir / "solver" / "coefficients.out")

    x_efd = np.asarray(WIGLEY_KAJITANI_WAVE_EFD["x_fp_over_L"], dtype=float)
    z_efd = np.asarray(WIGLEY_KAJITANI_WAVE_EFD["zeta_over_L"], dtype=float) * 1000.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Hull Wave Elevation Profile 10^3 * zeta / L
    if len(x_cfd) > 0:
        mask = (x_cfd >= -0.05) & (x_cfd <= 1.08)
        ax1.plot(
            x_cfd[mask],
            z_cfd[mask] * 1000.0,
            color=NAVY,
            linewidth=2.3,
            label=f"Ansys Fluent 2026 R1 VOF ({wig['mesh_cells']:,} cells)",
            zorder=4,
        )
    ax1.scatter(
        x_efd,
        z_efd,
        color=AMBER,
        s=42,
        marker="o",
        edgecolors="#FFFFFF",
        linewidths=0.7,
        label="Kajitani et al. (1983) UTokyo EFD",
        zorder=5,
    )
    ax1.axhline(0.0, color="#9CA3AF", linewidth=0.9, linestyle="--")
    ax1.axvline(0.0, color="#E5E7EB", linewidth=0.8)
    ax1.axvline(1.0, color="#E5E7EB", linewidth=0.8)
    ax1.set_xlim(-0.04, 1.05)
    ax1.set_xlabel("Hull Station from Bow FP  x / L  [0 = FP, 1 = AP]", fontsize=10, color=INK, fontweight="bold")
    ax1.set_ylabel("Wave Elevation  10³ · ζ / L  [—]", fontsize=10, color=INK, fontweight="bold")
    ax1.set_title("A. Wigley Hull Wave Profile (Fn = 0.267, L = 3.0 m)", fontsize=11.5, color=NAVY, fontweight="bold", loc="left")
    ax1.grid(True, color="#E5E7EB", linewidth=0.6)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", fontsize=8.8, loc="upper right")

    # Panel B: Resistance Coefficient Decomposition (10^3 * C) + Convergence Inset
    labels = ["10³ C_T\n(Total)", "10³ C_F\n(Friction / ITTC-57)", "10³ C_R\n(Residuary)"]
    cfd_vals = [
        1000.0 * float(wig["C_T_cfd"] or 0.0),
        1000.0 * float(wig["C_F_cfd"] or 0.0),
        1000.0 * float(wig["C_R_cfd"] or 0.0),
    ]
    efd_vals = [
        1000.0 * float(wig["C_T_efd"]),
        1000.0 * float(wig["C_F_ittc57"]),
        1000.0 * float(wig["C_R_efd"]),
    ]
    xpos = np.arange(len(labels))
    w_bar = 0.34
    b1 = ax2.bar(xpos - 0.5 * w_bar, cfd_vals, width=w_bar, color=NAVY, label="Fluent 2026 R1 VOF SST")
    b2 = ax2.bar(xpos + 0.5 * w_bar, efd_vals, width=w_bar, color=AMBER, label="Kajitani (1983) EFD / ITTC-57")
    # Cooperative EFD scatter bar on C_T (4.58 .. 4.72)
    ax2.errorbar(
        [xpos[0] + 0.5 * w_bar],
        [efd_vals[0]],
        yerr=[[efd_vals[0] - 4.58], [4.72 - efd_vals[0]]],
        fmt="none",
        ecolor="#78350F",
        elinewidth=1.6,
        capsize=5,
        zorder=6,
    )
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax2.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2.0, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=INK,
        )
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels, fontsize=9.5, color=INK)
    ax2.set_ylabel("Coefficient × 10³  [—]", fontsize=10, color=INK, fontweight="bold")
    ax2.set_ylim(0.0, max(max(cfd_vals), max(efd_vals)) * 1.56)
    ax2.set_title(
        f"B. Resistance Breakdown (ΔC_T = {wig['C_T_err_pct']:+.2f}%, Re = {wig['Re']:.2e})",
        fontsize=11.5,
        color=NAVY,
        fontweight="bold",
        loc="left",
    )
    ax2.grid(True, axis="y", color="#E5E7EB", linewidth=0.6)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", fontsize=8.5, loc="upper left")

    if len(its) > 25:
        ins = ax2.inset_axes([0.48, 0.57, 0.49, 0.34])
        k_scale = float(wig["C_T_cfd"]) / float(cds[-1]) if (wig.get("C_T_cfd") and abs(cds[-1]) > 1e-12) else 1.0
        ins.plot(its[10:], 1000.0 * cds[10:] * k_scale, color=NAVY, linewidth=1.4, label="CFD 10³C_T")
        ins.axhline(1000.0 * float(wig["C_T_efd"]), color=AMBER, linewidth=1.1, linestyle="--", label="EFD")
        ins.set_title("Pseudo-Transient Convergence", fontsize=7.5, color=INK_600)
        ins.tick_params(labelsize=7)
        ins.grid(True, color="#E5E7EB", linewidth=0.4)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=240)
    plt.close(fig)
    return out_png


def _plot_p4119_cfd_vs_efd(p4: Dict[str, Any], out_png: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Plot exactly the reference columns that were scored on the original page.
    # The revised Koyama comparison has separate tables and measured efficiencies.
    pts = sorted(p4.get("operating_points") or [], key=lambda r: float(r["J"]))
    j_cfd = np.array([float(r["J"]) for r in pts])
    j_efd_curve = j_cfd
    kt_efd_curve, kq10_efd_curve, eta_efd_curve = (
        np.array([float(r[key]) for r in pts]) for key in ("KT_efd","10KQ_efd","eta_0_efd"))
    kt_cfd = np.array([float(r["KT_cfd"]) for r in pts])
    kq10_cfd = np.array([float(r["10KQ_cfd"]) for r in pts])
    eta_cfd = np.array([float(r["eta_0_cfd"]) for r in pts])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Open-water curves
    ax1.plot(j_efd_curve, kt_efd_curve, "o--", color=NAVY, alpha=0.55, linewidth=1.4, markersize=6, label="K_T archived reference")
    ax1.plot(j_cfd, kt_cfd, "s-", color=NAVY, linewidth=2.2, markersize=7, label="K_T Fluent 2026 R1 RANS")

    ax1.plot(j_efd_curve, kq10_efd_curve, "o--", color=AMBER, alpha=0.55, linewidth=1.4, markersize=6, label="10K_Q archived reference")
    ax1.plot(j_cfd, kq10_cfd, "s-", color=AMBER, linewidth=2.2, markersize=7, label="10K_Q Fluent 2026 R1 RANS")

    ax1.plot(j_efd_curve, eta_efd_curve, "o--", color=GREEN, alpha=0.55, linewidth=1.4, markersize=6, label="η_0 archived reference")
    ax1.plot(j_cfd, eta_cfd, "s-", color=GREEN, linewidth=2.2, markersize=7, label="η_0 Fluent 2026 R1 RANS")

    ax1.axvline(0.833, color="#9CA3AF", linewidth=0.9, linestyle=":")
    ax1.annotate("Design J = 0.833", xy=(0.833, 0.70), xytext=(0.50, 0.74), fontsize=8.5, color=INK_600, fontweight="bold")
    ax1.set_xlim(0.44, 1.16)
    ax1.set_ylim(0.0, 0.96)
    ax1.set_xlabel("Advance Coefficient  J = V_A / (n · D)  [—]", fontsize=10, color=INK, fontweight="bold")
    ax1.set_ylabel("K_T ,  10 K_Q ,  η_0  [—]", fontsize=10, color=INK, fontweight="bold")
    ax1.set_title(
        f"A. DTMB P4119 Open-Water Curves ({p4['mesh']['cell_count']:,} Poly-Hexcore Cells)",
        fontsize=11.5,
        color=NAVY,
        fontweight="bold",
        loc="left",
    )
    ax1.grid(True, color="#E5E7EB", linewidth=0.6)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", fontsize=8.0, ncol=2, loc="upper right")

    # Panel B: MRF Solver Iteration Convergence across J = 0.50, 0.833, 1.10
    hist = p4.get("convergence_history") or {}
    palette = [("0.500", NAVY, 0.285), ("0.833", AMBER, 0.146), ("1.100", GREEN, 0.034)]
    offset_it = 0
    for j_key, col, kt_target in palette:
        rows_h = hist.get(j_key) or []
        if not rows_h:
            continue
        it_arr = np.array([float(h["iter"]) + offset_it for h in rows_h])
        kt_arr = np.array([float(h["KT"]) for h in rows_h])
        kq_arr = np.array([float(h["10KQ"]) for h in rows_h])
        ax2.plot(it_arr, kt_arr, "-", color=col, linewidth=2.0, label=f"J={float(j_key):.3f} K_T (CFD)")
        ax2.plot(it_arr, kq_arr, ":", color=col, linewidth=1.7, label=f"J={float(j_key):.3f} 10K_Q (CFD)")
        ax2.hlines(kt_target, it_arr[0], it_arr[-1], colors=col, linestyles="--", linewidth=1.1, alpha=0.65)
        if offset_it > 0:
            ax2.axvline(offset_it, color="#D1D5DB", linewidth=1.0, linestyle="--")
        offset_it = int(it_arr[-1])

    ax2.set_xlabel("Cumulative Coupled MRF Iterations (Single Poly-Hexcore Mesh)", fontsize=10, color=INK, fontweight="bold")
    ax2.set_ylabel("K_T  (solid)  &  10 K_Q  (dotted)  [—]", fontsize=10, color=INK, fontweight="bold")
    ax2.set_title("B. MRF force histories and archived thrust targets", fontsize=11.5, color=NAVY, fontweight="bold", loc="left")
    ax2.grid(True, color="#E5E7EB", linewidth=0.6)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", fontsize=7.8, ncol=2, loc="upper right")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=240)
    plt.close(fig)
    return out_png


def _plot_ka470_19a_cfd_vs_efd(ka: Dict[str, Any], out_png: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = sorted(ka.get("operating_points") or [], key=lambda r: float(r["J"]))
    bp = pts[0]
    tow = pts[-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Grouped CFD vs EFD Thrust Split & Torque at J = 0.00 (Bollard)
    cats_bp = ["K_T,rotor", "K_T,nozzle", "K_T,total", "10 K_Q", "η_BP (Merit)"]
    cfd_bp = [bp["KT_rotor_cfd"], bp["KT_nozzle_cfd"], bp["KT_total_cfd"], bp["10KQ_cfd"], bp["eta_cfd"]]
    efd_bp = [bp["KT_rotor_efd"], bp["KT_nozzle_efd"], bp["KT_total_efd"], bp["10KQ_efd"], bp["eta_efd"]]

    xp = np.arange(len(cats_bp))
    wb = 0.35
    r1 = ax1.bar(xp - 0.5 * wb, cfd_bp, width=wb, color=NAVY, label="Fluent 2026 R1 3D MRF")
    r2 = ax1.bar(xp + 0.5 * wb, efd_bp, width=wb, color=AMBER, label="Archived reference")
    for rect in list(r1) + list(r2):
        h = rect.get_height()
        ax1.annotate(
            f"{h:.3f}",
            xy=(rect.get_x() + rect.get_width() / 2.0, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=INK,
        )
    ax1.set_xticks(xp)
    ax1.set_xticklabels(cats_bp, fontsize=9.2, color=INK)
    ax1.set_ylim(0.0, max(max(cfd_bp), max(efd_bp)) * 1.22)
    ax1.set_ylabel("Non-Dimensional Coefficient / Merit  [—]", fontsize=10, color=INK, fontweight="bold")
    ax1.set_title(
        f"A. J = 0.00 Static Bollard Pull — Ka 4-70 in Nozzle 19A ({ka['mesh']['cell_count']:,} Cells)",
        fontsize=11.2,
        color=NAVY,
        fontweight="bold",
        loc="left",
    )
    ax1.grid(True, axis="y", color="#E5E7EB", linewidth=0.6)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", fontsize=8.5, loc="upper left")

    # Panel B: Grouped CFD vs EFD at J = 0.40 (Heavy Tow)
    cats_tw = ["K_T,rotor", "K_T,nozzle", "K_T,total", "10 K_Q", "η_0 (Tow)"]
    cfd_tw = [tow["KT_rotor_cfd"], tow["KT_nozzle_cfd"], tow["KT_total_cfd"], tow["10KQ_cfd"], tow["eta_cfd"]]
    efd_tw = [tow["KT_rotor_efd"], tow["KT_nozzle_efd"], tow["KT_total_efd"], tow["10KQ_efd"], tow["eta_efd"]]

    r3 = ax2.bar(xp - 0.5 * wb, cfd_tw, width=wb, color=NAVY, label="Fluent 2026 R1 3D MRF")
    r4 = ax2.bar(xp + 0.5 * wb, efd_tw, width=wb, color=AMBER, label="Archived reference")
    for rect in list(r3) + list(r4):
        h = rect.get_height()
        ax2.annotate(
            f"{h:.3f}",
            xy=(rect.get_x() + rect.get_width() / 2.0, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=INK,
        )
    ax2.set_xticks(xp)
    ax2.set_xticklabels(cats_tw, fontsize=9.2, color=INK)
    ax2.set_ylim(0.0, max(max(cfd_tw), max(efd_tw)) * 1.22)
    ax2.set_ylabel("Non-Dimensional Coefficient / Efficiency  [—]", fontsize=10, color=INK, fontweight="bold")
    ax2.set_title(
        "B. J = 0.40 Heavy Tow — Rotor vs. Kort 19A Shroud Thrust Split",
        fontsize=11.2,
        color=NAVY,
        fontweight="bold",
        loc="left",
    )
    ax2.grid(True, axis="y", color="#E5E7EB", linewidth=0.6)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", fontsize=8.5, loc="upper left")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=240)
    plt.close(fig)
    return out_png


# ============================================================================
# Adriti Design System Self-Contained HTML Validation Report
# ============================================================================

def _b64_png(path: Path) -> str:
    if not path.is_file():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


_BENCHMARKS = {
    "wigley_fn0267_vof": ("WIGLEY_FN0267", "Wigley hull", "post/resistance_results.json"),
    "dtmb_p4119_rans": ("DTMB_P4119", "DTMB 4119 propeller", "p4119_validation_results.json"),
    "marin_ka470_kort19a_rans": ("MARIN_KA470_19A", "Ka 4-70 in nozzle 19A", "ka470_19a_validation_results.json"),
}
_LIMITS = {"pass": 5.0, "review": 10.0}
_COLORS = {"PASS": GREEN, "REVIEW": AMBER, "FAIL": RED, "MISSING": INK_500}


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _status_badge_label(err_pct: Optional[float]) -> str:
    if err_pct is None or not math.isfinite(err_pct):
        return "MISSING"
    if abs(err_pct) <= _LIMITS["pass"] + 1e-10:
        return "PASS"
    return "REVIEW" if abs(err_pct) <= _LIMITS["review"] + 1e-10 else "FAIL"


def _verdict(rows: List[dict]) -> str:
    statuses = {r["verdict"] for r in rows}
    return next((s for s in ("FAIL", "MISSING", "REVIEW", "PASS") if s in statuses), "MISSING")


def _error(cfd, ref):
    cfd, ref = _number(cfd), _number(ref)
    if cfd is None or not ref:
        return None
    return _number(100 * ((cfd - ref) / abs(ref)))


def _point_at(data, j):
    # Duplicates are ambiguous. Never substitute a different operating point.
    rows = data.get("operating_points")
    if not isinstance(rows, list):
        return {}
    matches = [r for r in rows if isinstance(r, dict) and _number(r.get("J")) is not None
               and math.isclose(float(r["J"]), j, abs_tol=1e-5)]
    return matches[0] if len(matches) == 1 else {}


def _assess(bmap: dict, sources: Optional[dict] = None) -> dict:
    """Score the specified conditions. Do not trust stored grades or rounded error columns."""
    results = []
    for key, (code, title, _) in _BENCHMARKS.items():
        data = bmap.get(key) if isinstance(bmap.get(key), dict) else {}
        mesh = data.get("mesh") if isinstance(data.get("mesh"), dict) else {}
        cells = _number(data.get("mesh_cells", mesh.get("cell_count")))
        points, notes = [], []

        def append(row, condition, metric, label=None, ref_suffix="_efd"):
            cfd = _number(row.get(metric + "_cfd"))
            ref = _number(row.get(metric + ref_suffix))
            err = _error(cfd, ref)
            points.append(dict(condition=condition, metric=label or metric, unit="1", cfd=cfd,
                               reference=ref, error_pct=err, verdict=_status_badge_label(err)))

        if code == "WIGLEY_FN0267":
            row = data if abs((_number(data.get("Fn")) or 0) - 0.267) <= 0.0005 else {}
            append(row, "Fn = 0.267", "C_T")
            append(row, "Fn = 0.267", "C_F", ref_suffix="_ittc57")
            append(row, "Fn = 0.267", "C_R")
            notes.append("Resistance only. C_F uses the ITTC-57 line. The C_T reference combines "
                         "this line with the archived C_R, so these checks are correlated.")
            waves = data.get("wave_elevation_validation")
            if isinstance(waves, dict) and _number(waves.get("profile_rmse_over_L")) is not None:
                notes.append(f"Wave profile RMSE/L = {float(waves['profile_rmse_over_L']):.5g}. "
                             "Wave elevations are excluded from the resistance verdict.")
        elif code == "DTMB_P4119":
            for j in (0.50, 0.833, 1.10):
                for metric in ("KT", "10KQ", "eta_0"):
                    append(_point_at(data, j), f"J = {j:.3f}", metric)
            notes.append("Open-water MRF results cover three advance ratios. Behind-hull wake effects are untested.")
        else:
            for j in (0.0, 0.40):
                for metric in ("KT_total", "KT_rotor", "KT_nozzle", "10KQ", "eta"):
                    label = ("eta_BP" if j == 0 else "eta_0") if metric == "eta" else metric
                    append(_point_at(data, j), f"J = {j:.2f}", metric, label)
            notes.append("The bollard figure of merit (eta_BP) differs from open-water efficiency (eta_0). "
                         "Rotor and nozzle errors can cancel in total thrust.")
        if any(p["verdict"] == "MISSING" for p in points):
            notes.append("A condition is absent or ambiguous, a measurement is missing, or a reference is zero.")
        results.append(dict(
            id=key, code=code, title=str(data.get("title") or title),
            reference=str(data.get("reference") or "No reference supplied"),
            source=(sources or {}).get(key, "benchmarks/validation_summary.json"),
            solver=str(data.get("solver_version") or "Unreported"),
            mesh_cells=int(cells) if cells and cells > 0 else None,
            verdict=_verdict(points), points=points, limitations=notes,
            worst_error_pct=max((abs(p["error_pct"]) for p in points if p["error_pct"] is not None), default=None),
        ))
    return dict(verdict=_verdict(results), thresholds_pct=dict(_LIMITS), benchmarks=results, limitations=[
        "These archived cases cannot establish the accuracy of the active vessel or a new operating condition.",
        "Studio screening limits apply to absolute percentage errors. PASS up to 5%, REVIEW above 5% "
        "through 10%, FAIL above 10%. Missing evidence blocks a pass.",
        "Signed error is 100 × (CFD − reference) / |reference|. No grid or experimental uncertainty is included.",
    ])


def _read_evidence(bdir: Path):
    saved = (_read_json(bdir / "validation_summary.json") or {}).get("benchmarks")
    saved = saved if isinstance(saved, dict) else {}
    bmap, sources = {}, {}
    for key, (_, _, filename) in _BENCHMARKS.items():
        path = bdir / key / filename
        if path.is_file():
            sources[key] = path.relative_to(bdir.parent).as_posix()
            try:
                raw = _extract_wigley_benchmark_data(bdir) if key == "wigley_fn0267_vof" else _read_json(path)
            except (OSError, ValueError, TypeError, AttributeError, OverflowError):
                raw = None
        else:
            raw = saved.get(key)
        bmap[key] = raw if isinstance(raw, dict) else {}
    return bmap, sources


def validation_results(root: Optional[str | Path] = None) -> dict:
    """Read-only assessment of stored cases, safe to call without a solver or project."""
    from .blade.benchmark_evidence import add_comparisons

    directory = _default_root(root) / "benchmarks"
    raw, sources = _read_evidence(directory)
    return add_comparisons(_assess(raw, sources), raw, directory)


_HEADERS = ["Condition", "Metric", "CFD", "Reference", "Error", "Verdict"]


def _rows(case):
    def fmt(x):
        return f"{x:.6g}" if x is not None else "—"

    return [[p["condition"], p["metric"], fmt(p["cfd"]), fmt(p["reference"]),
             f"{p['error_pct']:+.2f}%" if p["error_pct"] is not None else "—", p["verdict"]]
            for p in case["points"]]


def _figure(summary, case, folder):
    key = dict(zip(_BENCHMARKS, ("wigley", "dtmb_p4119", "marin_ka470_19a")))[case["id"]]
    name = (summary.get("figures") or {}).get(key)
    if not name:
        return None
    path = folder / Path(name).name
    return path if path.is_file() and path.suffix.lower() == ".png" else None


def _grid_studies(entry):
    """Keep distinct grid families separate even at the same operating point."""
    if entry.get("refinement"):
        yield "Grid convergence", "", entry["refinement"]
    if entry.get("structured_refinement"):
        study = entry["structured_refinement"]
        family = "Structured duct" if any(row["metric"] == "KT_nozzle" for row in study["rows"]) else "Structured blade"
        yield f"Grid convergence · {family}", f"{family} · ", study
    if entry["code"] == "DTMB_P4119" and entry.get("extended_refinement"):
        yield "Grid convergence · Extended blade", "Extended blade · ", entry["extended_refinement"]
    if entry["code"] == "DTMB_P4119" and entry.get("openwater_shaft_refinement"):
        yield (
            "Grid convergence · Open-water shaft blade",
            "Open-water shaft blade · ",
            entry["openwater_shaft_refinement"],
        )
    if entry["code"] == "DTMB_P4119" and entry.get("openwater_shaft_extended_refinement"):
        yield (
            "Grid convergence · Extended open-water shaft blade",
            "Extended open-water shaft blade · ",
            entry["openwater_shaft_extended_refinement"],
        )
    if entry["code"] == "DTMB_P4119" and entry.get("ittc_stepped_shaft_refinement"):
        yield (
            "Grid convergence · ITTC stepped-shaft blade",
            "ITTC stepped-shaft blade · ",
            entry["ittc_stepped_shaft_refinement"],
        )
    if entry["code"] == "DTMB_P4119" and entry.get("ittc_stepped_shaft_extended_refinement"):
        yield (
            "Grid convergence · Extended ITTC stepped-shaft blade",
            "Extended ITTC stepped-shaft blade · ",
            entry["ittc_stepped_shaft_extended_refinement"],
        )
    if entry["code"] == "MARIN_KA470_19A" and entry.get("extended_duct_refinement"):
        yield (
            "Grid convergence · Extended structured duct",
            "Extended structured duct · ",
            entry["extended_duct_refinement"],
        )
    if entry["code"] == "MARIN_KA470_19A" and entry.get("asymptotic_duct_refinement"):
        yield (
            "Grid convergence · Asymptotic structured duct",
            "Asymptotic structured duct · ",
            entry["asymptotic_duct_refinement"],
        )
    if entry["code"] == "MARIN_KA470_19A" and entry.get("asymptotic_extended_duct_refinement"):
        yield (
            "Grid convergence · Asymptotic extended structured duct",
            "Asymptotic extended structured duct · ",
            entry["asymptotic_extended_duct_refinement"],
        )


def _report_studies(result):
    for entry in result["benchmarks"]:
        if "label" not in entry:
            iterations = {
                run["source"]: (run.get("checkpoint") or {}).get("solver_iteration")
                for run in entry.get("comparisons", []) if run.get("source")
            }
            for title, family, study in _grid_studies(entry):
                counts = {iterations.get(level.get("source")) for level in study["levels"]}
                common = counts.pop() if family and len(counts) == 1 else None
                yield entry["code"], title, study, common


def _report_cases(summary, directory):
    from .blade.benchmark_evidence import add_comparisons

    # A report written outside the project must use the same evidence as
    # the source snapshot. Older summaries carry only the unprocessed cases.
    if "assessment" in summary:
        from copy import deepcopy
        result = deepcopy(summary["assessment"])
    else:
        result = _assess(summary["benchmarks"], summary.get("sources"))
        add_comparisons(result, summary["benchmarks"], directory)
    cases = []
    for original in result["benchmarks"]:
        cases.append({**original, "title": "Original · " + original["title"]})
        grids = {}
        for _, prefix, study in _grid_studies(original):
            for g in study["levels"]:
                if g.get("source"):
                    grids.setdefault(g["source"], prefix + g["label"])
        for check in original.get("comparisons", []):
            heading = f"{check['label']} · {check['evidence_status']} · {check['title']}"
            cases.append({**check, "title": heading, "grid_level": grids.get(check["source"])})
    result["benchmarks"] = cases
    result["limitations"].append("The headline applies to the original archive. Later comparisons have separate scores. Geometry differences, missing points and grid sensitivity preclude release approval.")
    return result


def _recorded_scope(case, *, compact=False):
    """Count sampled advance ratios only. An unmeasured target can still have a placeholder row."""
    ratios = sorted({j for key in (case.get("monitor_summary") or {}) if (j := _number(key)) is not None})
    if ratios:
        if compact and len(ratios) > 1:
            return f"{len(ratios)} conditions"
        return "J = " + ", ".join(f"{j:.3f}" for j in ratios)
    conditions = {p["condition"] for p in case["points"] if _number(p.get("cfd")) is not None}
    if len(conditions) == 1:
        return next(iter(conditions))
    return f"{len(conditions)} conditions" if conditions else "—"


def _mesh_summary(case):
    parts = [f"Mesh cells {case['mesh_cells'] or 'unreported'}"]
    if case.get("grid_level"):
        parts.append(f"{case['grid_level']} grid")
    copies = case.get("sector_multiplier") or (case.get("checkpoint") or {}).get("sector_multiplier")
    if copies:
        parts.append("Full annulus" if copies == 1 else f"Sector multiplier ×{copies}")
    if case.get("monitor_summary"):
        parts.append("Recorded " + _recorded_scope(case))
    return " · ".join(parts)


def _verification_overview(result):
    """One row per recorded dataset. Do not pool errors across different load definitions."""
    names={"DTMB_P4119":"DTMB 4119","MARIN_KA470_19A":"Ka 4-70 / 19A","WIGLEY_FN0267":"Wigley"}
    yield ["Case", "Dataset", "Recorded", "Peak error", "Controlling point", "Status"]
    for case in result["benchmarks"]:
        errors=[p for p in case["points"] if p["error_pct"] is not None]
        peak=max(errors,key=lambda p:abs(p["error_pct"]),default=None)
        yield [
            names.get(case["code"],case["code"]),
            case.get("label","Original"),
            _recorded_scope(case, compact=True),
            f"{abs(peak['error_pct']):.2f}%" if peak else "—",
            f"{peak['condition']}  ·  {peak['metric']}" if peak else "Missing",
            case["verdict"],
        ]


_OVERVIEW_NOTES=(
    "Compare reruns at matching advance ratios. A single recorded J covers only that condition. The reference audit recomputes coefficients from archived loads against revised targets.",
    "Peak error is the largest absolute relative error across available quantities. Up to 5% passes the error check, above 5% through 10% requires review and above 10% fails. A missing measurement cannot pass.",
    "The run status also considers the monitor records and grid limitations. Always check the individual loads, residuals and wall resolution. A comparison to a series fit does not establish experimental uncertainty.",
)


def _grid_tables(study):
    """Use the same printable evidence in both formats, without rescoring a run."""
    def number(value, spec=".6g", suffix=""):
        x = _number(value)
        return format(x, spec) + suffix if x is not None else "—"

    def three(row, field, spec):
        data = row.get(field) or []
        return [number(data[i] if i < len(data) else None, spec) for i in range(3)]

    levels = [
        [level["label"], number(level["cells"], ",.0f"), number(level["copies"], ".0f"),
         number(level.get("h_m")), str(level.get("source") or "—")]
        for level in study["levels"]
    ]
    physical, numerical = [], []
    for row in study["rows"]:
        point = [number(row["j"], ".3f"), row["metric"]]
        error = _number(row.get("fine_error_pct"))
        physical.append([
            *point, *three(row, "values", ".6g"), number(row.get("reference")),
            number(error, "+.2f", "%"), _status_badge_label(error),
        ])
        screen = row.get("iteration_screen")
        numerical.append([
            *point, *three(row, "sampled_span", ".3g"), row["trend"],
            number(row.get("order"), ".4g"), number(row.get("gci_pct"), ".4g", "%"),
            "Met" if screen is True else "Missed" if screen is False else "Unknown",
        ])
    names = (
        [str(level["label"]) for level in study["levels"]]
        if len(study.get("levels") or ()) == 3 and all(level.get("label") for level in study["levels"])
        else ["Coarse", "Medium", "Fine"]
    )
    return [
        ("Grid definitions", "Cell counts and effective spacing h refer to the modeled sector.",
         ["Grid", "Cells", "Copies", "h (m)", "Source"], levels),
        ("Physical comparison", "Fine error compares the computed fine-grid value with the reference. "
         "Status uses the absolute error bands.",
         ["J", "Metric", *names, "Reference", "Fine error", "Status"], physical),
        ("Numerical convergence", "Noise is the range of each coefficient over the last four samples. "
         "All grids must meet both limits for iterations to pass (load span ≤ 1%, peak residual < 0.001).",
         ["J", "Metric", *(f"{name} noise" for name in names), "Trend", "Order p", "GCI", "Iterations"],
         numerical),
    ]


def _grid_scope(study, iterations=None):
    """A small estimated discretization error is not a physical validation verdict."""
    rows = study["rows"]
    fitted = sum(_number(row.get("gci_pct")) is not None for row in rows)
    met = sum(row.get("iteration_screen") is True for row in rows)
    ratios = sorted({j for row in rows if (j := _number(row["j"])) is not None})
    if ratios == [0] and any(row["metric"] == "eta_BP" for row in rows):
        scope = "Bollard only · J = 0.000. eta_BP is the bollard figure of merit. Open-water efficiency is zero. "
    else:
        scope = "J = " + ", ".join(f"{j:.3f}" for j in ratios) + ". " if ratios else ""
    if isinstance(iterations, int) and iterations > 0:
        scope += f"{iterations:,} iterations per grid. "
    return (f"{scope}Fine-grid GCI reported for {fitted} of {len(rows)} comparisons. "
            f"{met} of {len(rows)} met the iteration screen. "
            "A fitted index alone cannot establish grid independence or physical accuracy.")


_GRID_COLORS = {**_COLORS, "Met": INK_600, "Missed": AMBER, "Unknown": INK_500}


def build_validation_html_report(summary: Dict[str, Any], out_html: Path) -> Path:
    result = _report_cases(summary, out_html.parent)
    esc = html.escape
    blocks = ["""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<title>Maritime Studio | Benchmark evidence</title><style>
body{background:#edf2f7;color:#18334d;font:15px/1.55 system-ui,sans-serif;max-width:980px;margin:30px auto;padding:0 20px}
header,article{background:white;padding:22px 32px;margin:0 0 22px;border:1px solid #d4dfe9;border-radius:9px}
header{background:#142d48;color:white}p{margin:7px 0}article p{color:#435d74}h1,h2{margin:8px 0;line-height:1.3}
b{float:right;color:white;padding:3px 10px;border-radius:4px;letter-spacing:.05em}small{letter-spacing:.1em}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:8px;border-bottom:1px solid #dae4ed}th{background:#eaf1f8}
td:first-child,td:nth-child(2),th:first-child,th:nth-child(2){text-align:left}
div{overflow:auto;margin:18px 0}img{display:block;width:100%}footer{margin:18px 0;overflow-wrap:anywhere}
.grid-study{font-size:14px}.grid-study h3{margin:16px 0 0;color:#1b365d}
.grid-study div{margin:6px 0 12px}.grid-study td,.grid-study th{padding:5px 7px}
.grid-study tbody tr:nth-child(even){background:#f1f5f9}
.grid-study tr.group{border-top:2px solid #c8d2e0}
.grid-study .scope{border-left:3px solid #b45309;padding-left:10px}
.grid-study table[aria-label="Grid definitions"] :is(td,th):nth-child(2){text-align:right}
.grid-study table[aria-label="Grid definitions"] :is(td,th):last-child,
.grid-study table[aria-label="Numerical convergence"] :is(td,th):nth-child(6){text-align:left;overflow-wrap:anywhere}
@media print{body{background:white;font-size:10pt}article{break-before:page}b{print-color-adjust:exact}
.history{padding:0;border:0;font-size:9pt;line-height:1.24}.history div{overflow:visible;margin:10px 0}
.history td,.history th{padding:3px 4px}
.history tr{break-inside:avoid}
.grid-study{padding:0;border:0;font-size:9pt;line-height:1.28}
.grid-study div{overflow:visible;break-inside:avoid}.grid-study tr{break-inside:avoid}
.grid-study td,.grid-study th{padding:3px 4px;font-size:8pt}.grid-study h3{margin-top:10px}}
</style><header><small>MARITIME STUDIO &nbsp; / &nbsp; VALIDATION</small>"""]
    blocks.append(f"<h1>Original comparison · {result['verdict']}</h1>")
    blocks.extend(f"<p>{esc(text)}</p>" for text in result["limitations"])
    blocks.append("</header>")
    if any("label" in c for c in result["benchmarks"]):
        blocks.append('<article class="history"><small>ENGINEERING REVIEW</small><h2>Benchmark history</h2>')
        overview = iter(_verification_overview(result))
        blocks.append("<div><table><thead><tr>"+"".join(f"<th>{esc(cell)}</th>" for cell in next(overview))+"</tr></thead><tbody>")
        for row in overview:
            blocks.append("<tr>"+"".join(f"<td>{esc(cell)}</td>" for cell in row[:-1])
                          +f'<td style="color:{_COLORS[row[-1]]}"><strong>{row[-1]}</strong></td></tr>')
        blocks.append("</tbody></table></div>")
        blocks.extend(f"<p>{esc(note)}</p>" for note in _OVERVIEW_NOTES)
        blocks.append("</article>")
    for code, title, study, iterations in _report_studies(result):
        blocks.append(f'<article class="grid-study"><small>GRID STUDY &nbsp; / &nbsp; {esc(code)}</small>'
                      f'<h2>{esc(title)}</h2><p class="scope">{esc(_grid_scope(study, iterations))}</p>')
        for heading, description, headers, records in _grid_tables(study):
            blocks.append(f"<h3>{esc(heading)}</h3><p>{esc(description)}</p>"
                          f'<div><table aria-label="{esc(heading)}"><thead><tr>')
            blocks.extend(f'<th scope="col">{esc(value)}</th>' for value in headers)
            blocks.append("</tr></thead><tbody>")
            for i, row in enumerate(records):
                group = headers[0] == "J" and i and row[0] != records[i - 1][0]
                blocks.append('<tr class="group">' if group else "<tr>")
                blocks.extend(f"<td>{esc(value)}</td>" for value in row[:-1])
                if headers[-1] == "Source":
                    blocks.append(f'<td>{esc(row[-1])}</td>')
                else:
                    blocks.append(f'<td style="color:{_GRID_COLORS[row[-1]]}"><strong>{esc(row[-1])}</strong></td>')
                blocks.append("</tr>")
            blocks.append("</tbody></table></div>")
        blocks.append("<h3>Interpretation and limits</h3>")
        blocks.extend(f"<p>{esc(note)}</p>" for note in study["notes"])
        blocks.append("</article>")
    for case in result["benchmarks"]:
        status = case["verdict"]
        blocks.append(f'<article><b style="background:{_COLORS[status]}">{status}</b>'
                      f'<small>{case["code"]}</small><h2>{esc(case["title"])}</h2>'
                      f'<p>{esc(case["reference"])}</p><p>{esc(case["solver"])}</p>'
                      f'<p>{esc(_mesh_summary(case))}</p>')
        blocks.append("<div><table><thead><tr>" + "".join(f"<th>{h}</th>" for h in _HEADERS) + "</tr></thead><tbody>")
        for row in _rows(case):
            blocks.append("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row[:-1])
                          + f'<td style="color:{_COLORS[row[-1]]}"><strong>{row[-1]}</strong></td></tr>')
        blocks.append("</tbody></table></div>")
        blocks.extend(f"<p>{esc(t)}</p>" for t in case["limitations"])
        figure = None if "label" in case else _figure(summary, case, out_html.parent)
        if figure:
            blocks.append(f'<img alt="CFD and reference comparison" src="{_b64_png(figure)}">')
        blocks.append(f"<footer>Source · {esc(case['source'])}</footer></article>")
    out_html.write_text("".join(blocks) + "</html>", encoding="utf-8")
    return out_html


def build_validation_pdf_report(summary: Dict[str, Any], out_pdf: Path) -> Path:
    from reportlab.lib.colors import HexColor, white
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    result = _report_cases(summary, out_pdf.parent)
    _, body, bold, _ = _fonts()
    doc = SimpleDocTemplate(str(out_pdf), pagesize=A4, leftMargin=37, rightMargin=37,
                            topMargin=32, bottomMargin=32, title="Maritime Studio | Benchmark evidence")
    story = []

    def line(txt, size=10, strong=False, color=INK_600, after=6):
        style = ParagraphStyle("line", fontName=bold if strong else body, textColor=HexColor(color),
                               fontSize=size, leading=size * 1.25, spaceAfter=after)
        story.append(Paragraph(_xml_esc(txt), style))

    has_overview=any("label" in c for c in result["benchmarks"])
    if has_overview:
        line("MARITIME STUDIO    /    ENGINEERING REVIEW",10,True,NAVY)
        line("Benchmark history",23,True,NAVY)
        line("Production qualification pending",13,True,_COLORS["REVIEW"])
        story.append(Spacer(1,4))
        overview=list(_verification_overview(result))
        tbl=Table(overview,colWidths=[77,83,72,62,149,60],repeatRows=1,
                  rowHeights=max(14, min(23, 420/len(overview))))
        style=TableStyle([
            ("FONTNAME",(0,0),(-1,-1),body), ("FONTNAME",(0,0),(-1,0),bold),
            ("FONTSIZE",(0,0),(-1,-1),8.5), ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
            ("TOPPADDING",(0,0),(-1,-1),1), ("BOTTOMPADDING",(0,0),(-1,-1),1),
            ("BACKGROUND",(0,0),(-1,0),HexColor(NAVY)), ("TEXTCOLOR",(0,0),(-1,0),white),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[white,HexColor(NAVY_50)]),
            ("ALIGN",(3,0),(3,-1),"RIGHT"), ("FONTNAME",(-1,1),(-1,-1),bold)])
        for k,row in enumerate(overview[1:],1):
            style.add("TEXTCOLOR",(-1,k),(-1,k),HexColor(_COLORS[row[-1]]))
        tbl.setStyle(style)
        story.extend([tbl,Spacer(1,12)])
        line("How to read these results",12,True,NAVY,after=4)
        for note in _OVERVIEW_NOTES:
            line(note,9,after=4)
        story.append(Spacer(1,4))
        line("Scope",12,True,NAVY,after=4)
        for note in result["limitations"]:
            line(note,9,after=4)
        story.append(PageBreak())

    for code, title, study, iterations in _report_studies(result):
        line(f"MARITIME STUDIO    /    GRID STUDY    /    {code}", 10, True, NAVY)
        line(title, 20, True, NAVY)
        line(_grid_scope(study, iterations), 10, True, AMBER)
        widths = ([58, 65, 46, 69, 265], [35, 57, 66, 66, 66, 73, 73, 67],
                  [32, 54, 57, 62, 52, 98, 40, 54, 54])
        for (heading, description, headers, records), sizes in zip(_grid_tables(study), widths, strict=True):
            line(heading, 12, True, NAVY)
            line(description, 9)
            cells = []
            for i, row in enumerate([headers, *records]):
                rendered = []
                for j, value in enumerate(row):
                    status = j == len(headers) - 1 and headers[j] != "Source"
                    align = 0 if headers[j] in ("Grid", "Source", "J", "Metric", "Trend") else 2
                    color = _GRID_COLORS[value] if i and status else INK
                    style = ParagraphStyle("cell", fontName=bold if not i or status else body,
                                           fontSize=8.5, leading=10.2, alignment=align,
                                           textColor=HexColor(color) if i else white)
                    rendered.append(Paragraph(html.escape(value), style))
                cells.append(rendered)
            table = Table(cells, colWidths=sizes, repeatRows=1)
            padding = 1.9 if len(study["rows"]) > 5 else 2.5
            style = TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), HexColor(NAVY)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor(NAVY_50)]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), padding), ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
            ])
            if headers[0] == "J":
                for i in range(1, len(records)):
                    if records[i][0] != records[i - 1][0]:
                        style.add("LINEABOVE", (0, i + 1), (-1, i + 1), 0.65, HexColor("#C8D2E0"))
            table.setStyle(style)
            story.extend([table, Spacer(1, 9)])
        line("Interpretation and limits", 12, True, NAVY)
        for note in study["notes"]:
            line(note, 9, after=4)
        story.append(PageBreak())

    for i, case in enumerate(result["benchmarks"], 1):
        if i > 1:
            story.append(PageBreak())
        line(f"MARITIME STUDIO    /    BENCHMARK EVIDENCE      {i:02}    /    {case['code']}", 10, True, NAVY)
        line(case["title"], 18, True, NAVY)
        line(case["verdict"], 13, True, _COLORS[case["verdict"]])
        line(case["reference"])
        line(f"{case['solver']}   ·   {_mesh_summary(case)}")
        rows = [_HEADERS, *_rows(case)]
        tbl = Table(rows, colWidths=[93, 85, 80, 88, 80, 77], repeatRows=1)
        style = TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), body), ("FONTNAME", (0, 0), (-1, 0), bold),
            ("BACKGROUND", (0, 0), (-1, 0), HexColor(NAVY)), ("TEXTCOLOR", (0, 0), (-1, 0), white),
            ("ALIGN", (2, 0), (-1, -1), "RIGHT"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor(NAVY_50)]),
            ("FONTNAME", (-1, 1), (-1, -1), bold),
        ])
        for k, row in enumerate(rows[1:], 1):
            style.add("TEXTCOLOR", (-1, k), (-1, k), HexColor(_COLORS[row[-1]]))
        tbl.setStyle(style)
        story.extend([tbl, Spacer(1, 10)])
        for note in case["limitations"]:
            line(note,9 if "label" in case else 10)
        figure = None if "label" in case else _figure(summary, case, out_pdf.parent)
        if figure:
            story.append(Image(str(figure), width=485, height=210, kind="proportional"))
        line("Source · " + case["source"], 9, True, NAVY)
        if not has_overview:
            for note in result["limitations"]:
                line(note, 9)
    doc.build(story)
    return out_pdf


def compile_validation_suite(root: Optional[str | Path] = None, *, rebuild_projects: bool = False) -> Dict[str, Any]:
    """Compile live Ansys Fluent 2026 R1 outputs across all 3 benchmarks into ``benchmarks/validation_summary.json``,
    comparison figures, ``validation_report.html``, and ``validation_report.pdf``.
    """
    rdir = _default_root(root)
    bdir = rdir / "benchmarks"
    bdir.mkdir(parents=True, exist_ok=True)

    wig = _extract_wigley_benchmark_data(bdir)
    p4 = _read_json(bdir / "dtmb_p4119_rans" / "p4119_validation_results.json") or {}
    ka = _read_json(bdir / "marin_ka470_kort19a_rans" / "ka470_19a_validation_results.json") or {}

    if not p4 or not ka or wig.get("C_T_cfd") is None:
        raise RuntimeError(
            "One or more live Fluent 2026 R1 benchmark results are missing in benchmarks/. "
            "Ensure wigley_fn0267_vof, dtmb_p4119_rans, and marin_ka470_kort19a_rans have completed."
        )

    if rebuild_projects:
        _write_propulsor_project_configs(bdir, p4, ka)

    fig_wig = _plot_wigley_cfd_vs_efd(bdir, wig, bdir / "fig_wigley_cfd_vs_efd.png")
    fig_p4 = _plot_p4119_cfd_vs_efd(p4, bdir / "fig_p4119_cfd_vs_efd.png")
    fig_ka = _plot_ka470_19a_cfd_vs_efd(ka, bdir / "fig_ka470_19a_cfd_vs_efd.png")

    summary: Dict[str, Any] = {
        "studio_version": __version__,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "solver_release": "Ansys Fluent 2026 R1 (v26.1.0, Double Precision)",
        "total_poly_hexcore_cells": int(wig["mesh_cells"]) + int(p4["mesh"]["cell_count"]) + int(ka["mesh"]["cell_count"]),
        "total_wall_time_s": round(
            float(wig["solve_wall_time_s"]) + float(p4["total_wall_time_s"]) + float(ka["total_wall_time_s"]),
            2,
        ),
        "figures": {
            "wigley": str(fig_wig),
            "dtmb_p4119": str(fig_p4),
            "marin_ka470_19a": str(fig_ka),
        },
        "benchmarks": {
            "wigley_fn0267_vof": wig,
            "dtmb_p4119_rans": p4,
            "marin_ka470_kort19a_rans": ka,
        },
    }

    summary["sources"] = {k: f"benchmarks/{k}/{filename}" for k, (_, _, filename) in _BENCHMARKS.items()}
    summary["assessment"] = validation_results(rdir)
    sum_json = bdir / "validation_summary.json"
    html_p = build_validation_html_report(summary, bdir / "validation_report.html")
    pdf_p = build_validation_pdf_report(summary, bdir / "validation_report.pdf")
    summary["reports"] = {"summary_json": str(sum_json), "html": str(html_p), "pdf": str(pdf_p)}
    # Checkouts and customer archives have different roots. Store portable
    # report paths and strip original workstation prefixes from the summary.
    def portable(value):
        if isinstance(value, str):
            normalized = value.replace(chr(92), "/")
            if "/benchmarks/" in normalized:
                return "benchmarks/" + normalized.split("/benchmarks/", 1)[1]
        if isinstance(value, list):
            return [portable(x) for x in value]
        if isinstance(value, dict):
            return {k: portable(v) for k,v in value.items()}
        return value

    sum_json.write_text(json.dumps(portable(summary), indent=2, allow_nan=False), encoding="utf-8")
    return summary


def list_validated_benchmarks(root: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """List all discoverable cases, including those outside the comparison limits."""
    rdir = _default_root(root)
    bdir = rdir / "benchmarks"
    bmap, sources = _read_evidence(bdir)
    wig, p4, ka = (bmap[k] for k in _BENCHMARKS)
    assessments = _assess(bmap, sources)["benchmarks"]

    rep_html = str(bdir / "validation_report.html") if (bdir / "validation_report.html").is_file() else None
    rep_pdf = str(bdir / "validation_report.pdf") if (bdir / "validation_report.pdf").is_file() else None

    items: List[Dict[str, Any]] = []

    # 1. Wigley Hull VOF
    w_dir = bdir / "wigley_fn0267_vof"
    w_ams = bdir / "wigley_fn0267_vof.amsproj"
    items.append({
        "id": "wigley_fn0267_vof",
        "benchmark_id": "wigley_fn0267_vof",
        "code": "WIGLEY_FN0267",
        "title": "ITTC Wigley Parabolic Hull VOF (Fn = 0.267)",
        "name": "ITTC Wigley Parabolic Hull VOF (Fn = 0.267)",
        "category": "hull_vof",
        "studio_target": "tow_tank",
        "reference": "Kajitani et al. (1983) UTokyo / 17th ITTC Cooperative Experiment",
        "folder": str(w_dir),
        "work_dir": str(w_dir),
        "config_path": str(w_dir / "config.yaml"),
        "amsproj_path": str(w_ams),
        "has_amsproj": w_ams.is_file(),
        "figure_path": str(bdir / "fig_wigley_cfd_vs_efd.png"),
        "report_html": rep_html,
        "report_pdf": rep_pdf,
        "solver": wig.get("solver_version", "Ansys Fluent 2026 R1"),
        "mesh_cells": int(wig.get("mesh_cells") or 0),
        "iterations": int(wig.get("iterations") or 0),
        "wall_time_s": float(wig.get("solve_wall_time_s") or 0.0),
        "headline_metrics": {
            "Fn": 0.267,
            "LWL_m": 3.0,
            "C_T_cfd": wig.get("C_T_cfd"),
            "C_T_efd": wig.get("C_T_efd"),
            "C_T_err_pct": _error(wig.get("C_T_cfd"), wig.get("C_T_efd")),
            "C_R_cfd": wig.get("C_R_cfd"),
            "C_R_efd": wig.get("C_R_efd"),
        },
    })

    # 2. DTMB P4119 Open-Water Propeller
    p4_dir = bdir / "dtmb_p4119_rans"
    p4_ams = bdir / "dtmb_p4119_rans.amsproj"
    p4_pts = p4.get("operating_points") or []
    p4_des = _point_at(p4, 0.833)
    items.append({
        "id": "dtmb_p4119_rans",
        "benchmark_id": "dtmb_p4119_rans",
        "code": "DTMB_P4119",
        "title": "DTMB P4119 Open-Water Propeller 3D MRF RANS (Z = 3)",
        "name": "DTMB P4119 Open-Water Propeller 3D MRF RANS (Z = 3)",
        "category": "openwater_propeller",
        "studio_target": "blade_studio",
        "reference": "Archived comparison. See the 20th ITTC reference audit for corrected efficiencies.",
        "folder": str(p4_dir),
        "work_dir": str(p4_dir),
        "config_path": str(p4_dir / "project_config.yaml"),
        "amsproj_path": str(p4_ams),
        "has_amsproj": p4_ams.is_file(),
        "figure_path": str(bdir / "fig_p4119_cfd_vs_efd.png"),
        "report_html": rep_html,
        "report_pdf": rep_pdf,
        "solver": p4.get("solver_version", "Ansys Fluent 2026 R1"),
        "mesh_cells": None,
        "iterations": int(p4.get("total_iterations") or 0),
        "wall_time_s": float(p4.get("total_wall_time_s") or 0.0),
        "headline_metrics": {
            "J_design": 0.833,
            "KT_cfd": p4_des.get("KT_cfd"),
            "KT_efd": p4_des.get("KT_efd"),
            "KT_err_pct": _error(p4_des.get("KT_cfd"), p4_des.get("KT_efd")),
            "10KQ_cfd": p4_des.get("10KQ_cfd"),
            "10KQ_efd": p4_des.get("10KQ_efd"),
            "eta_0_cfd": p4_des.get("eta_0_cfd"),
            "eta_0_efd": p4_des.get("eta_0_efd"),
        },
        "operating_points": p4_pts,
    })

    # 3. MARIN Ka 4-70 in Kort Nozzle 19A
    ka_dir = bdir / "marin_ka470_kort19a_rans"
    ka_ams = bdir / "marin_ka470_kort19a_rans.amsproj"
    ka_pts = ka.get("operating_points") or []
    ka_bp, ka_tw = _point_at(ka, 0.0), _point_at(ka, 0.4)
    items.append({
        "id": "marin_ka470_kort19a_rans",
        "benchmark_id": "marin_ka470_kort19a_rans",
        "code": "MARIN_KA470_19A",
        "title": "MARIN Ka 4-70 in Kort Nozzle 19A 3D MRF RANS (Z = 4)",
        "name": "MARIN Ka 4-70 in Kort Nozzle 19A 3D MRF RANS (Z = 4)",
        "category": "ducted_propeller",
        "studio_target": "blade_studio",
        "reference": "Oosterveld (1970) MARIN Publication No. 365",
        "folder": str(ka_dir),
        "work_dir": str(ka_dir),
        "config_path": str(ka_dir / "project_config.yaml"),
        "amsproj_path": str(ka_ams),
        "has_amsproj": ka_ams.is_file(),
        "figure_path": str(bdir / "fig_ka470_19a_cfd_vs_efd.png"),
        "report_html": rep_html,
        "report_pdf": rep_pdf,
        "solver": ka.get("solver_version", "Ansys Fluent 2026 R1"),
        "mesh_cells": None,
        "iterations": int(ka.get("total_iterations") or 0),
        "wall_time_s": float(ka.get("total_wall_time_s") or 0.0),
        "headline_metrics": {
            "J_bollard": 0.00,
            "KT_total_bollard_cfd": ka_bp.get("KT_total_cfd"),
            "KT_total_bollard_efd": ka_bp.get("KT_total_efd"),
            "KT_total_bollard_err_pct": _error(ka_bp.get("KT_total_cfd"), ka_bp.get("KT_total_efd")),
            "eta_BP_cfd": ka_bp.get("eta_cfd"),
            "eta_BP_efd": ka_bp.get("eta_efd"),
            "J_tow": 0.40,
            "KT_total_tow_cfd": ka_tw.get("KT_total_cfd"),
            "KT_total_tow_efd": ka_tw.get("KT_total_efd"),
            "eta_0_tow_cfd": ka_tw.get("eta_cfd"),
            "eta_0_tow_efd": ka_tw.get("eta_efd"),
        },
        "operating_points": ka_pts,
    })

    for item, case in zip(items, assessments):
        item.update(status=case["verdict"], validated=case["verdict"] == "PASS",
                    worst_error_pct=case["worst_error_pct"], limitations=case["limitations"],
                    solver=case["solver"], reference=case["reference"], mesh_cells=case["mesh_cells"])
    return items


if __name__ == "__main__":
    res_summary = compile_validation_suite()
    print(json.dumps(res_summary["reports"], indent=2))
