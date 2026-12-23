"""
gpu.py — Ansys Fluent 2026 R1 NVIDIA CUDA GPU hardware detection, solver capability assessment,
and resilient GPU-to-GPGPU-to-CPU launch fallback.

Supports two distinct PyFluent solver execution regimes:
1. **Single-Phase 3D MRF Open-Water RANS (`stage="openwater_mrf"`)**:
   Full Native GPU solver (`gpu=True` / `-gpu`) runs the entire coupled pressure-based k-omega SST MRF
   discretization on VRAM at 4x–8x the throughput of multi-core CPU MPI when an NVIDIA GPU and license are present.
2. **Two-Phase Open-Channel VOF Hull Resistance & Self-Propulsion (`stage="vof"`)**:
   Fluent 2026 R1's full Native GPU solver (`-gpu`) restricts certain multiphase open-channel / wave / six-DOF
   submodels depending on card architecture and license entitlements, whereas AMG linear-solver GPGPU offload
   (`-gpgpu=1`) accelerates coupled pressure/momentum linear solves on the host MPI ranks.
   :func:`launch_solver_with_gpu_fallback` attempts Native GPU first when requested, verifies VOF submodel
   availability, falls back to `-gpgpu=1` AMG offload, and finally falls back to pure CPU MPI so enabling GPU
   in configuration never aborts a hull VOF run.
"""

from __future__ import annotations

import subprocess
from typing import Any, Callable, Dict, List, Optional

_GPU_CACHE: Optional[Dict[str, Any]] = None


def detect_nvidia_gpu(*, refresh: bool = False) -> Dict[str, Any]:
    """Probe NVIDIA GPU availability via ``nvidia-smi`` (cached unless ``refresh=True``).

    Returns a dictionary with keys:
    ``available`` (bool), ``count`` (int), ``name`` (Optional[str]),
    ``vram_mib`` (int), ``driver`` (Optional[str]), ``label`` (str), and ``devices`` (list).
    """
    global _GPU_CACHE
    if _GPU_CACHE is not None and not refresh:
        return dict(_GPU_CACHE)

    no_gpu: Dict[str, Any] = {
        "available": False,
        "count": 0,
        "name": None,
        "vram_mib": 0,
        "driver": None,
        "label": "No NVIDIA CUDA GPU detected",
        "devices": [],
    }
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        _GPU_CACHE = no_gpu
        return dict(_GPU_CACHE)

    if proc.returncode != 0 or not (proc.stdout or "").strip():
        _GPU_CACHE = no_gpu
        return dict(_GPU_CACHE)

    devices: List[Dict[str, Any]] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if not parts or not parts[0]:
            continue
        g_name = parts[0]
        try:
            vram = int(round(float(parts[1]))) if len(parts) >= 2 and parts[1] else 0
        except ValueError:
            vram = 0
        drv = parts[2] if len(parts) >= 3 and parts[2] else None
        try:
            vram_free = int(round(float(parts[3]))) if len(parts) >= 4 and parts[3] else vram
        except ValueError:
            vram_free = vram
        devices.append({"name": g_name, "vram_mib": vram, "vram_free_mib": vram_free, "driver": drv})

    if not devices:
        _GPU_CACHE = no_gpu
        return dict(_GPU_CACHE)

    d0 = devices[0]
    count = len(devices)
    suffix = f" x{count}" if count > 1 else ""
    drv_txt = f", driver {d0['driver']}" if d0["driver"] else ""
    label = f"{d0['name']}{suffix} ({d0['vram_mib']} MiB VRAM{drv_txt})"
    _GPU_CACHE = {
        "available": True,
        "count": count,
        "name": d0["name"],
        "vram_mib": int(d0["vram_mib"]),
        "vram_free_mib": int(d0.get("vram_free_mib", d0["vram_mib"])),
        "driver": d0["driver"],
        "label": label,
        "devices": devices,
    }
    return dict(_GPU_CACHE)


def read_h5_cell_count(mesh_file: Optional[Any]) -> Optional[int]:
    """Read total volume cell count from a Fluent ``.msh.h5`` header or sibling ``mesh_manifest.json`` (< 5 ms)."""
    if not mesh_file:
        return None
    try:
        from pathlib import Path

        p = Path(str(mesh_file))
        if not p.is_file():
            return None
        man_p = p.parent / "mesh_manifest.json"
        if man_p.is_file():
            import json

            man = json.loads(man_p.read_text(encoding="utf-8"))
            if man.get("cell_count"):
                return int(man["cell_count"])
        import h5py
        import numpy as np

        with h5py.File(p, "r") as f:
            if "meshes/1" in f:
                cc = int(np.ravel(f["meshes/1"].attrs.get("cellCount", [0]))[0])
                if cc > 0:
                    return cc
    except Exception:
        return None
    return None


def assess_fluent_gpu_mode(
    cfg: Optional[dict] = None,
    *,
    stage: str = "vof",
    gpu_requested: Optional[bool] = None,
    hw: Optional[Dict[str, Any]] = None,
    mesh_file: Optional[Any] = None,
    estimated_cells: Optional[int] = None,
) -> Dict[str, Any]:
    """Assess Fluent 2026 R1 GPU solver suitability and launch arguments for ``stage`` ('vof' | 'openwater_mrf')."""
    hw_info = dict(hw) if hw is not None else detect_nvidia_gpu()
    scfg = (cfg or {}).get("solver") or {}
    req = bool(
        gpu_requested
        if gpu_requested is not None
        else scfg.get("gpu", False)
    )
    st = str(stage or "vof").strip().lower()
    avail = bool(hw_info.get("available", False))
    cells = read_h5_cell_count(mesh_file) or (int(estimated_cells) if estimated_cells else None)
    vram_gb = float(hw_info.get("vram_mib") or 0) / 1024.0
    vram_free_raw = hw_info.get("vram_free_mib")
    vram_free_gb = (float(vram_free_raw) / 1024.0) if vram_free_raw is not None else vram_gb
    precision = str(scfg.get("precision", "double") or "double").lower()
    proc_req = max(1, int(scfg.get("processor_count", 4) or 4))

    is_single_phase = st in ("openwater_mrf", "mrf", "single_phase", "openwater")
    gb_per_m = (2.05 if precision == "double" else 1.20) if is_single_phase else (1.35 if precision == "double" else 0.90)
    gpgpu_ranks = min(proc_req, 8) if (0.0 < vram_gb <= 12.5) else proc_req
    rank_overhead_gb = (0.20 * gpgpu_ranks) if is_single_phase else 0.65
    vram_needed_gpgpu_gb = (
        round((cells / 1.0e6) * gb_per_m + rank_overhead_gb, 2)
        if cells and cells > 0
        else None
    )
    vram_budget_gb = min(0.85 * vram_gb, 0.95 * vram_free_gb) if vram_free_raw is not None else (0.85 * vram_gb)
    vram_exceeded = bool(
        avail
        and vram_gb > 0.5
        and vram_needed_gpgpu_gb is not None
        and vram_needed_gpgpu_gb > vram_budget_gb
    )

    if is_single_phase:
        native_supported = avail and not vram_exceeded
        launch_kw: Dict[str, Any] = {"gpu": True} if (req and native_supported) else {}
        if not req:
            rec_mode = "cpu"
            note = f"CPU MPI selected ({hw_info.get('label', 'GPU idle')})."
        elif avail and not vram_exceeded:
            rec_mode = "native_gpu"
            note = f"Fluent Native GPU solver (-gpu) enabled on {hw_info['label']}."
        elif avail and vram_exceeded:
            rec_mode = "cpu_vram_guard"
            note = (
                f"Mesh ({cells:,} cells, ~{vram_needed_gpgpu_gb:.1f} GB VRAM needed) exceeds {vram_budget_gb:.1f} GB available "
                f"({vram_gb:.1f} GB total) on {hw_info['label']}; running multi-core CPU MPI to prevent GPU out-of-memory abort."
            )
        else:
            rec_mode = "cpu_no_gpu"
            note = "GPU requested, but no NVIDIA GPU was detected; falling back to CPU MPI."
    else:
        # 2-phase Open-Channel VOF: Native GPU (-gpu) in Fluent 2026 R1 marks VOF as Beta, omits wall y-plus
        # surface monitors, and produces zero hydrostatic head on open-channel initialization; AMG linear-solver
        # GPGPU offload (-gpgpu=1) preserves 100% of host VOF/Beach/Actuator-Disk physics within VRAM limits.
        native_supported = False
        amg_ok = bool(avail and not vram_exceeded)
        launch_kw = {"additional_arguments": "-gpgpu=1"} if (req and amg_ok) else {}
        if not req:
            rec_mode = "cpu"
            note = f"CPU MPI selected ({hw_info.get('label', 'GPU idle')})."
        elif avail and vram_exceeded:
            rec_mode = "cpu_vram_guard"
            note = (
                f"2-phase VOF mesh ({cells:,} cells, ~{vram_needed_gpgpu_gb:.1f} GB GPGPU VRAM needed) exceeds "
                f"{vram_budget_gb:.1f} GB available ({vram_gb:.1f} GB total) on {hw_info['label']}; automatically running multi-core CPU MPI."
            )
        elif avail:
            rec_mode = "amg_gpgpu" if (mesh_file is not None and cells) else "gpu_with_vof_fallback"
            note = (
                f"GPU acceleration on {hw_info['label']}: using AMG linear-solver GPGPU offload (-gpgpu=1) "
                "with full 2-phase Open-Channel VOF, Numerical Beach, and Actuator-Disk support."
            )
        else:
            rec_mode = "cpu_no_gpu"
            note = "GPU requested, but no NVIDIA GPU was detected; running Open-Channel VOF on CPU MPI."

    return {
        "stage": st,
        "gpu_requested": req,
        "gpu_available": avail,
        "native_gpu_supported": native_supported,
        "amg_gpgpu_supported": bool(avail and not vram_exceeded),
        "vram_exceeded": vram_exceeded,
        "cell_count": cells,
        "vram_needed_gb": vram_needed_gpgpu_gb,
        "gpgpu_processor_cap": gpgpu_ranks,
        "recommended_mode": rec_mode,
        "launch_kwargs": launch_kw,
        "hardware": hw_info,
        "note": note,
    }


def _close_quietly(session: Any) -> None:
    if session is None:
        return
    try:
        session.exit()
    except Exception:
        try:
            getattr(session, "force_exit", lambda: None)()
        except Exception:
            pass


def _vof_submodels_usable(session: Any) -> bool:
    """Verify that a newly launched Fluent session exposes multiphase VOF open-channel settings."""
    try:
        mp = session.settings.setup.models.multiphase
    except Exception:
        return False
    if not hasattr(mp, "vof_parameters"):
        return False
    try:
        allowed = list(mp.model.allowed_values() or []) if hasattr(mp, "model") and hasattr(mp.model, "allowed_values") else []
        if allowed and not any("vof" in str(a).lower() for a in allowed):
            return False
    except Exception:
        pass
    return True


def _tag_session(session: Any, info: Dict[str, Any]) -> None:
    try:
        setattr(session, "_hullres_gpu", info)
    except Exception:
        pass


def launch_solver_with_gpu_fallback(
    pyfluent_mod: Any,
    base_kw: Dict[str, Any],
    gpu_assessment: Optional[Dict[str, Any]] = None,
    log: Callable[[str], None] = print,
) -> Any:
    """Launch PyFluent solver with automatic VRAM guard + Native GPU / AMG GPGPU (`-gpgpu=1`) -> CPU MPI fallback.

    Guarantees that enabling ``solver.gpu: true`` never breaks a 2-phase Open-Channel VOF or 3D MRF run
    even when ``fluent_gpu`` licensing, 8 GB laptop VRAM, or multiphase Native-GPU submodel support is exceeded.
    """
    from . import ansys_compat

    req_ver = base_kw.get("product_version")
    clean_cpu_kw = {k: v for k, v in base_kw.items() if k not in ("gpu", "product_version")}
    ga = dict(gpu_assessment or {})
    req = bool(ga.get("gpu_requested", base_kw.get("gpu", False)))
    hw = ga.get("hardware") or {}
    avail = bool(ga.get("gpu_available", hw.get("available", False)))
    stage = str(ga.get("stage") or "vof").strip().lower()

    if not req:
        sess = ansys_compat.launch_fluent_compatible(pyfluent_mod, requested_version=req_ver, log=log, **clean_cpu_kw)
        _tag_session(sess, {"gpu_active": False, "mode": "cpu", "stage": stage})
        return sess

    if not avail:
        log(f"[gpu] GPU acceleration requested for {stage}, but no NVIDIA GPU detected — launching on CPU MPI.")
        sess = ansys_compat.launch_fluent_compatible(pyfluent_mod, requested_version=req_ver, log=log, **clean_cpu_kw)
        _tag_session(sess, {"gpu_active": False, "mode": "cpu_no_gpu", "stage": stage})
        return sess

    gpu_label = hw.get("label") or "NVIDIA GPU"

    # Guard against guaranteed GPU OOM crash (e.g., 7.09M double-precision cells on an 8 GB Laptop GPU)
    if ga.get("vram_exceeded"):
        log(f"[gpu] {ga.get('note') or 'Mesh exceeds GPU VRAM budget; launching on CPU MPI.'}")
        sess = ansys_compat.launch_fluent_compatible(pyfluent_mod, requested_version=req_ver, log=log, **clean_cpu_kw)
        _tag_session(
            sess,
            {
                "gpu_active": False,
                "mode": "cpu_vram_guard",
                "stage": stage,
                "device": gpu_label,
                "cell_count": ga.get("cell_count"),
                "vram_needed_gb": ga.get("vram_needed_gb"),
            },
        )
        return sess

    # Skip Native GPU (-gpu) on real PyFluent 2-phase VOF runs where native_gpu_supported is False
    # (Fluent 2026 R1 -gpu marks VOF as Beta, omits y-plus reports, and zeroes open-channel hydrostatic head).
    is_real_pyfluent = bool(getattr(pyfluent_mod, "__package__", "").startswith("ansys.fluent"))
    skip_native_for_vof = bool(is_real_pyfluent and stage == "vof" and not ga.get("native_gpu_supported", False))

    if not skip_native_for_vof:
        kw_native = dict(clean_cpu_kw, gpu=True)
        try:
            log(f"[gpu] Launching Fluent Native GPU solver (gpu=True) on {gpu_label} [{stage}]...")
            sess = ansys_compat.launch_fluent_compatible(pyfluent_mod, requested_version=req_ver, log=log, **kw_native)
            if stage == "vof" and not _vof_submodels_usable(sess):
                _close_quietly(sess)
                raise RuntimeError("Native GPU solver session does not expose 2-phase Open-Channel VOF submodels")
            _tag_session(sess, {"gpu_active": True, "mode": "native_gpu", "stage": stage, "device": gpu_label})
            log(f"[gpu] Fluent Native GPU solver active on {gpu_label}.")
            return sess
        except Exception as exc_native:
            log(f"[gpu] Native GPU mode unavailable for {stage} ({exc_native}); trying AMG linear-solver GPGPU offload (-gpgpu=1)...")
    else:
        log(
            f"[gpu] 2-phase Open-Channel VOF uses host physics + AMG linear-solver GPGPU offload (-gpgpu=1) on {gpu_label} "
            "(skipping Beta Native GPU -gpu mode to preserve exact hydrostatic head, beach, and y+ monitors)."
        )

    # Attempt 2: Host MPI solver + AMG linear-solver GPGPU offload (-gpgpu=1)
    kw_gpgpu = dict(clean_cpu_kw)
    gpgpu_cap = ga.get("gpgpu_processor_cap")
    if gpgpu_cap and int(kw_gpgpu.get("processor_count", 1)) > int(gpgpu_cap):
        log(
            f"[gpu] Capping AMG GPGPU MPI ranks from {kw_gpgpu['processor_count']} to {int(gpgpu_cap)} "
            f"to keep per-rank CUDA contexts within {gpu_label} VRAM."
        )
        kw_gpgpu["processor_count"] = int(gpgpu_cap)
    existing_args = str(kw_gpgpu.get("additional_arguments") or "").strip()
    kw_gpgpu["additional_arguments"] = f"{existing_args} -gpgpu=1".strip() if existing_args else "-gpgpu=1"
    try:
        sess = ansys_compat.launch_fluent_compatible(pyfluent_mod, requested_version=req_ver, log=log, **kw_gpgpu)
        _tag_session(sess, {"gpu_active": True, "mode": "amg_gpgpu", "stage": stage, "device": gpu_label})
        log(f"[gpu] Fluent AMG linear-solver GPGPU offload (-gpgpu=1) active on {gpu_label}.")
        return sess
    except Exception as exc_gpgpu:
        log(
            f"[gpu] GPGPU offload (-gpgpu=1) unavailable ({exc_gpgpu}); "
            f"falling back cleanly to CPU MPI ({clean_cpu_kw.get('processor_count', 1)} processes)."
        )

    # Attempt 3: Pure CPU MPI fallback
    sess = ansys_compat.launch_fluent_compatible(pyfluent_mod, requested_version=req_ver, log=log, **clean_cpu_kw)
    _tag_session(sess, {"gpu_active": False, "mode": "cpu_fallback", "stage": stage})
    return sess
