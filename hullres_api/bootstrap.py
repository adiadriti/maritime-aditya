"""
bootstrap.py — Self-Healing First-Run Workstation Provisioner & Multi-Version Ansys Inspector.

Used both by the FastAPI sidecar's Environment Doctor and by client first-launch scripts to
guarantee that opening the Studio on a brand-new Windows machine verifies every package,
provisions any missing dependency automatically (offline wheelhouse first, online uv.lock second),
warms Numba JIT kernels, and discovers any installed Ansys release (2024 R2 .. 2026 R2, 2027 R1+).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from hullres import ansys_compat
from hullres.gpu import detect_nvidia_gpu

ROOT = Path(__file__).resolve().parents[1]
STAMP_NAME = ".hullres_studio_v040_ready"

STUDIO_PACKAGES = [
    ("numpy", "numpy", "core"),
    ("scipy", "scipy", "core"),
    ("numba", "numba", "core"),
    ("trimesh", "trimesh", "core"),
    ("shapely", "shapely", "core"),
    ("rtree", "rtree", "core"),
    ("manifold3d", "manifold3d", "core"),
    ("networkx", "networkx", "core"),
    ("mapbox-earcut", "mapbox_earcut", "core"),
    ("PyYAML", "yaml", "core"),
    ("matplotlib", "matplotlib", "core"),
    ("reportlab", "reportlab", "core"),
    ("pillow", "PIL", "core"),
    ("plotly", "plotly", "core"),
    ("python-pptx", "pptx", "core"),
    ("XlsxWriter", "xlsxwriter", "core"),
    ("h5py", "h5py", "core"),
    ("fastapi", "fastapi", "studio"),
    ("uvicorn", "uvicorn", "studio"),
    ("websockets", "websockets", "studio"),
    ("python-multipart", "multipart", "studio"),
    ("pywebview", "webview", "studio"),
    ("jax", "jax", "core"),
    ("jaxlib", "jaxlib", "core"),
    ("pydantic", "pydantic", "core"),
    ("pymoo", "pymoo", "core"),
    ("openpyxl", "openpyxl", "core"),
    ("psutil", "psutil", "core"),
    ("fidgetpy", "fidgetpy", "cad"),
    ("usd-brep", "usd_brep", "cad"),
    ("cadquery", "cadquery", "cad"),
    ("rhino3dm", "rhino3dm", "cad"),
    ("geomdl", "geomdl", "cad"),
    ("pyvista", "pyvista", "cad"),
    ("vtk", "vtk", "cad"),
    ("ansys-fluent-core", "ansys.fluent.core", "ansys"),
    ("ansys-geometry-core", "ansys.geometry.core", "ansys"),
    ("ansys-fluent-visualization", "ansys.fluent.visualization", "ansys"),
    ("ansys-units", "ansys.units", "ansys"),
]


_PKG_VER_CACHE: Dict[str, Optional[str]] = {}
_STATIC_PROBE_CACHE: Dict[str, Any] = {}
_ENV_REPORT_CACHE: Dict[str, Any] = {"ts": 0.0, "key": None, "data": None}
_ENV_REPORT_LOCK = threading.Lock()


def invalidate_environment_cache() -> None:
    """Clear cached package, wheelhouse, and hardware probe results after provisioning."""
    _PKG_VER_CACHE.clear()
    _STATIC_PROBE_CACHE.clear()
    _ENV_REPORT_CACHE["ts"] = 0.0
    _ENV_REPORT_CACHE["key"] = None
    _ENV_REPORT_CACHE["data"] = None


def _pkg_ver(dist: str, mod: str) -> Optional[str]:
    if dist in _PKG_VER_CACHE:
        return _PKG_VER_CACHE[dist]
    ver: Optional[str] = None
    try:
        ver = metadata.version(dist)
    except metadata.PackageNotFoundError:
        try:
            if mod in sys.modules:
                ver = str(getattr(sys.modules[mod], "__version__", "present"))
            elif importlib.util.find_spec(mod) is not None:
                ver = "present"
        except Exception:
            ver = None
    _PKG_VER_CACHE[dist] = ver
    return ver


def find_bundled_python_exe(repo_root: Path = ROOT) -> Optional[str]:
    """Locate a real (non-junction) portable CPython 3.12 executable under ``tools/python``."""
    py_root = repo_root / "tools" / "python"
    if not py_root.is_dir():
        return None
    for entry in sorted(py_root.iterdir()):
        is_junc = hasattr(entry, "is_junction") and entry.is_junction()
        if entry.is_symlink() or is_junc or not entry.is_dir():
            continue
        cand = entry / ("python.exe" if platform.system() == "Windows" else "bin/python3")
        if cand.is_file():
            return str(cand)
    return None


def check_windows_system_prereqs(repo_root: Path = ROOT) -> Dict[str, Any]:
    """Inspect Windows VC++ 2015-2022 x64 CRT DLLs and Edge WebView2 Runtime without network calls."""
    if platform.system() != "Windows":
        return {"vc_runtime_ok": True, "webview2_ok": True, "bundled_installers_present": True}

    sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    py_dir = Path(sys.executable).resolve().parent
    needed_dlls = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "vcomp140.dll")
    missing_dlls = [
        d for d in needed_dlls
        if not (sys32 / d).is_file() and not (py_dir / d).is_file()
    ]

    wv2_ok = False
    wv2_version: Optional[str] = None
    try:
        import winreg

        guid = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
        subkeys = [
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{guid}"),
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{guid}"),
            (winreg.HKEY_CURRENT_USER, rf"Software\Microsoft\EdgeUpdate\Clients\{guid}"),
        ]
        for hive, sk in subkeys:
            try:
                with winreg.OpenKey(hive, sk) as k:
                    pv, _ = winreg.QueryValueEx(k, "pv")
                    pv_s = str(pv).strip()
                    if pv_s and pv_s != "0.0.0.0":
                        wv2_ok = True
                        wv2_version = pv_s
                        break
            except OSError:
                continue
    except Exception:
        pass

    prereqs_dir = repo_root / "tools" / "prereqs"
    return {
        "vc_runtime_ok": len(missing_dlls) == 0,
        "missing_crt_dlls": missing_dlls,
        "webview2_ok": wv2_ok,
        "webview2_version": wv2_version,
        "bundled_vc_redist": (prereqs_dir / "vc_redist.x64.exe").is_file(),
        "bundled_webview2_setup": (prereqs_dir / "MicrosoftEdgeWebview2Setup.exe").is_file()
        or (prereqs_dir / "MicrosoftEdgeWebView2RuntimeInstallerX64.exe").is_file(),
        "bundled_crt_dlls": (prereqs_dir / "crt_x64" / "msvcp140.dll").is_file(),
    }


def find_uv_binary(repo_root: Path = ROOT) -> Optional[str]:
    """Locate bundled ``tools/bin/uv.exe`` first, then user/system ``uv``."""
    candidates = [
        repo_root / "tools" / "bin" / ("uv.exe" if platform.system() == "Windows" else "uv"),
        Path.home() / ".local" / "bin" / ("uv.exe" if platform.system() == "Windows" else "uv"),
        Path.home() / ".cargo" / "bin" / ("uv.exe" if platform.system() == "Windows" else "uv"),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return shutil.which("uv")


def environment_report(
    work_dir: Optional[Path] = None,
    *,
    requested_ansys_version: Any = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Return structured JSON diagnostics for Python, packages, NVIDIA GPU, and Ansys releases (<5 ms warm)."""
    wd = Path(work_dir) if work_dir else ROOT
    cache_key = (str(wd), str(requested_ansys_version))
    now = time.monotonic()
    if (
        not force_refresh
        and _ENV_REPORT_CACHE["data"] is not None
        and _ENV_REPORT_CACHE["key"] == cache_key
        and (now - float(_ENV_REPORT_CACHE["ts"])) < 120.0
    ):
        return dict(_ENV_REPORT_CACHE["data"])

    with _ENV_REPORT_LOCK:
        now2 = time.monotonic()
        if (
            not force_refresh
            and _ENV_REPORT_CACHE["data"] is not None
            and _ENV_REPORT_CACHE["key"] == cache_key
            and (now2 - float(_ENV_REPORT_CACHE["ts"])) < 120.0
        ):
            return dict(_ENV_REPORT_CACHE["data"])
        if force_refresh:
            invalidate_environment_cache()
        return _compute_environment_report_locked(wd, cache_key, requested_ansys_version)


def _compute_environment_report_locked(
    wd: Path,
    cache_key: Any,
    requested_ansys_version: Any,
) -> Dict[str, Any]:
    now = time.monotonic()

    pkgs: List[Dict[str, Any]] = []
    missing_critical: List[str] = []
    missing_optional: List[str] = []

    for dist, mod, group in STUDIO_PACKAGES:
        v = _pkg_ver(dist, mod)
        ok = v is not None
        pkgs.append({
            "name": dist,
            "group": group,
            "installed": ok,
            "version": v or "missing",
        })
        if not ok:
            if group in ("core", "studio", "cad"):
                missing_critical.append(dist)
            else:
                missing_optional.append(dist)

    if "gpu_info" not in _STATIC_PROBE_CACHE:
        _STATIC_PROBE_CACHE["gpu_info"] = detect_nvidia_gpu()
    if "ansys_insts" not in _STATIC_PROBE_CACHE:
        _STATIC_PROBE_CACHE["ansys_insts"] = ansys_compat.discover_ansys_installations()
    if "pyfluent_codes" not in _STATIC_PROBE_CACHE:
        _STATIC_PROBE_CACHE["pyfluent_codes"] = ansys_compat.pyfluent_supported_codes()

    gpu_info = _STATIC_PROBE_CACHE["gpu_info"]
    ansys_insts = _STATIC_PROBE_CACHE["ansys_insts"]
    selected_inst, selected_spec = ansys_compat.select_ansys_installation(
        requested_ansys_version,
        installations=ansys_insts,
    )
    pyfluent_codes = _STATIC_PROBE_CACHE["pyfluent_codes"]

    compat_mode = "no_ansys_installed"
    if selected_inst is not None:
        if not pyfluent_codes or selected_inst.spec.code in pyfluent_codes:
            compat_mode = "native_schema"
        else:
            compat_mode = f"forward_bridge_v{max(pyfluent_codes)}"

    try:
        free_gb = round(shutil.disk_usage(wd).free / 1e9, 1)
    except Exception:
        free_gb = None

    lic = os.environ.get("ANSYSLMD_LICENSE_FILE") or os.environ.get("ANSYSLI_SERVERS") or "Default Ansys Licensing"

    overall = "ok"
    if missing_critical:
        overall = "Action Required"
    elif not ansys_insts:
        overall = "Hydro + Blade Ready (No Ansys Solver Found)"

    wheels_dir = ROOT / "wheels"
    if "n_wheels" not in _STATIC_PROBE_CACHE:
        manifest_fp = wheels_dir / "wheelhouse_manifest.json"
        n_wh = 0
        if manifest_fp.is_file():
            try:
                n_wh = int(json.loads(manifest_fp.read_text(encoding="utf-8")).get("wheel_count") or 0)
            except Exception:
                n_wh = 0
        if n_wh <= 0 and wheels_dir.is_dir():
            n_wh = len([p for p in wheels_dir.glob("*.whl") if p.stat().st_size > 100])
        _STATIC_PROBE_CACHE["n_wheels"] = n_wh
    n_wheels = int(_STATIC_PROBE_CACHE["n_wheels"])
    full_airgap_ready = n_wheels >= 80
    if "bundled_py_exe" not in _STATIC_PROBE_CACHE:
        _STATIC_PROBE_CACHE["bundled_py_exe"] = find_bundled_python_exe(ROOT)
    bundled_py_exe = _STATIC_PROBE_CACHE["bundled_py_exe"]
    has_bundled_py = bundled_py_exe is not None
    if "sys_prereqs" not in _STATIC_PROBE_CACHE:
        _STATIC_PROBE_CACHE["sys_prereqs"] = check_windows_system_prereqs(ROOT)
    sys_prereqs = _STATIC_PROBE_CACHE["sys_prereqs"]

    result = {
        "status": overall,
        "ready_for_studio": len(missing_critical) == 0 and sys_prereqs["vc_runtime_ok"],
        "ready_for_cfd": len(missing_critical) == 0 and any(i.fluent_ok for i in ansys_insts),
        "system_prereqs": sys_prereqs,
        "offline_wheelhouse": {
            "ready": full_airgap_ready,
            "ready_offline": full_airgap_ready and has_bundled_py,
            "available": full_airgap_ready,
            "wheel_count": n_wheels,
            "bundled_python": has_bundled_py,
            "bundled_python_exe": bundled_py_exe,
            "portable_python_bundled": has_bundled_py,
            "wheels_dir": str(wheels_dir),
            "can_upgrade_online": True,
        },
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "uv_binary": find_uv_binary(ROOT),
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_count": os.cpu_count() or 4,
        "free_disk_gb": free_gb,
        "gpu": gpu_info,
        "ansys": {
            "active_label": selected_inst.spec.fluent_label if selected_inst else (selected_spec.fluent_label if selected_spec else "None detected"),
            "active_code": selected_inst.spec.code if selected_inst else (selected_spec.code if selected_spec else None),
            "compatibility_mode": compat_mode,
            "pyfluent_wheel_schemas": [ansys_compat.spec_from_code(c).dotted for c in pyfluent_codes],
            "license_server": lic,
            "installations": [i.to_dict() for i in ansys_insts],
        },
        "packages": pkgs,
        "missing_critical": missing_critical,
        "missing_optional": missing_optional,
    }
    _ENV_REPORT_CACHE["ts"] = now
    _ENV_REPORT_CACHE["key"] = cache_key
    _ENV_REPORT_CACHE["data"] = result
    return dict(result)


def provision_environment(
    progress_cb: Optional[Callable[[str], None]] = None,
    *,
    offline: Optional[bool] = None,
    upgrade_latest: bool = False,
    refresh_wheelhouse: bool = False,
) -> Dict[str, Any]:
    """Install/repair packages via bundled ``uv`` (offline wheelhouse by default when present,
    or online ``--upgrade`` when ``upgrade_latest=True`` to pull the newest PyPI & PyAnsys releases) & warm Numba.
    """
    def _emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    uv = find_uv_binary(ROOT)
    wheels_dir = ROOT / "wheels"
    vendor_wheels_dir = ROOT / "tools" / "vendor_wheels"
    n_wheels = len([p for p in wheels_dir.glob("*.whl") if p.stat().st_size > 100]) if wheels_dir.is_dir() else 0
    if upgrade_latest:
        use_offline = False
    elif offline is not None:
        use_offline = bool(offline)
    else:
        use_offline = n_wheels >= 80

    # Ensure app-local MSVC CRT DLLs exist beside the active Python executable (zero-admin fallback)
    crt_dir = ROOT / "tools" / "prereqs" / "crt_x64"
    py_parent = Path(sys.executable).resolve().parent
    if crt_dir.is_dir() and py_parent.is_dir():
        for dll in crt_dir.glob("*.dll"):
            dst = py_parent / dll.name
            if not dst.is_file():
                try:
                    shutil.copy2(dll, dst)
                except OSError:
                    pass

    if uv and (ROOT / "pyproject.toml").is_file():
        bundled_py = find_bundled_python_exe(ROOT)
        if use_offline and not upgrade_latest:
            _emit("Synchronizing Studio environment 100% offline from local air-gapped wheelhouse (./wheels)...")
            subprocess.call(
                [
                    uv,
                    "pip",
                    "install",
                    "--python",
                    sys.executable,
                    "--offline",
                    "--no-index",
                    "--find-links",
                    str(wheels_dir),
                    "setuptools",
                    "wheel",
                ],
                cwd=str(ROOT),
            )
            cmd = [
                uv,
                "pip",
                "install",
                "--python",
                sys.executable,
                "--offline",
                "--no-index",
                "--no-build-isolation",
                "--find-links",
                str(wheels_dir),
            ]
            if vendor_wheels_dir.is_dir():
                cmd += ["--find-links", str(vendor_wheels_dir)]
            cmd += ["-e", ".[gui,studio,ansys,cad,test]"]
        else:
            cmd = [uv, "sync", "--all-extras", "--directory", str(ROOT)]
            if bundled_py:
                cmd += ["--python", bundled_py]
            if vendor_wheels_dir.is_dir():
                cmd += ["--find-links", str(vendor_wheels_dir)]
            if upgrade_latest:
                cmd.append("--upgrade")
                _emit("Connecting online to PyPI to download & upgrade to the latest compatible Studio & PyAnsys packages...")
            else:
                if n_wheels > 0:
                    cmd += ["--find-links", str(wheels_dir)]
                _emit("Synchronizing Studio environment online from uv.lock...")
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if s:
                _emit(s)
        rc = proc.wait()
        if rc != 0 and use_offline and offline is None and not upgrade_latest:
            _emit("Offline wheelhouse incomplete — retrying online sync...")
            online_cmd = [uv, "sync", "--all-extras", "--directory", str(ROOT)]
            if bundled_py:
                online_cmd += ["--python", bundled_py]
            if vendor_wheels_dir.is_dir():
                online_cmd += ["--find-links", str(vendor_wheels_dir)]
            rc = subprocess.call(online_cmd)
        if rc != 0:
            raise RuntimeError(f"Environment synchronization exited with code {rc}")
    else:
        if upgrade_latest:
            req_f = ROOT / "requirements.txt"
            _emit("Upgrading all Studio & PyAnsys packages online via pip...")
            if req_f.is_file():
                subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "-r", str(req_f)])
            else:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", *[d for d, _, _ in STUDIO_PACKAGES]])
        else:
            rep0 = environment_report()
            missing = rep0["missing_critical"] + rep0["missing_optional"]
            if missing:
                _emit(f"Installing missing packages via pip: {', '.join(missing)}...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])

    if refresh_wheelhouse and not use_offline:
        wh_script = ROOT / "tools" / "build_offline_wheelhouse.py"
        if wh_script.is_file():
            _emit("Refreshing local ./wheels air-gapped cache with newly downloaded packages...")
            subprocess.call([sys.executable, str(wh_script), "--cache-only"])

    _emit("Warming Numba JIT 3D Morino BEM & Tet10 FEM kernels...")
    try:
        import hullres.blade.bem3d  # noqa: F401
        import hullres.blade.strength  # noqa: F401
    except Exception as exc:
        _emit(f"Numba warm-up note: {exc}")

    stamp = Path(sys.prefix) / STAMP_NAME
    try:
        stamp.write_text("ok\n", encoding="utf-8")
    except OSError:
        pass

    _emit("Workstation environment verified and ready.")
    invalidate_environment_cache()
    return environment_report(force_refresh=True)
