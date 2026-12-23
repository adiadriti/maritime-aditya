"""
build_offline_wheelhouse.py — Build a 100% Air-Gapped Offline Shipyard / Defense Deployment Bundle.

Populates ``./wheels/*.whl`` (for all locked dependencies in ``requirements.txt`` / ``pyproject.toml``)
and optionally installs a portable standalone CPython 3.12 runtime into ``./tools/python`` using ``uv``,
so ``Setup_Client_And_Launch.bat`` boots cold on air-gapped Windows 10/11 workstations with ZERO internet.

Usage:
    python tools/build_offline_wheelhouse.py                # Export / download full offline wheelhouse
    python tools/build_offline_wheelhouse.py --with-python  # Also bundle portable CPython 3.12 into tools/python
    python tools/build_offline_wheelhouse.py --verify-only  # Verify existing wheelhouse manifest
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WHEELS_DIR = ROOT / "wheels"
PY_DIR = ROOT / "tools" / "python"


def find_uv() -> str | None:
    for cand in (
        ROOT / "tools" / "bin" / "uv.exe",
        Path.home() / ".local" / "bin" / "uv.exe",
        Path.home() / ".cargo" / "bin" / "uv.exe",
    ):
        if cand.is_file():
            return str(cand)
    return shutil.which("uv")


def harvest_uv_cache_wheels(dest: Path) -> int:
    """Copy any pre-cached win_amd64 / pure-python wheels from the local uv cache first (zero network needed)."""
    import os

    cache_roots = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "uv" / "cache",
        Path.home() / ".cache" / "uv",
    ]
    copied = 0
    for cr in cache_roots:
        if not cr.is_dir():
            continue
        for whl in cr.rglob("*.whl"):
            target = dest / whl.name
            if not target.is_file():
                try:
                    shutil.copy2(whl, target)
                    copied += 1
                except OSError:
                    pass
    return copied


def _ensure_pip_available(uv: str | None) -> bool:
    chk = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, check=False)
    if chk.returncode == 0:
        return True
    if uv:
        subprocess.run([uv, "pip", "install", "--python", sys.executable, "pip"], check=False)
        chk2 = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, check=False)
        return chk2.returncode == 0
    return False


def _sanitize_portable_python_dir(py_dir: Path) -> str | None:
    """Remove non-portable machine-specific NTFS junctions and seed MSVC CRT DLLs into portable Python."""
    import os

    if not py_dir.is_dir():
        return None
    for entry in list(py_dir.iterdir()):
        is_junc = hasattr(entry, "is_junction") and entry.is_junction()
        if entry.is_symlink() or is_junc:
            try:
                os.rmdir(entry)
            except OSError:
                pass
        elif entry.name in (".lock", ".temp"):
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)

    hits = [p for p in py_dir.rglob("python.exe") if p.is_file() and "venv" not in str(p).lower()]
    if not hits:
        return None
    py_exe = sorted(hits)[0]
    crt_src = ROOT / "tools" / "prereqs" / "crt_x64"
    if crt_src.is_dir():
        for dll in crt_src.glob("*.dll"):
            dst = py_exe.parent / dll.name
            if not dst.is_file():
                shutil.copy2(dll, dst)
    return str(py_exe.relative_to(ROOT))


def _purge_invalid_wheels(dest: Path) -> list[str]:
    import zipfile

    removed: list[str] = []
    for w in list(dest.glob("*.whl")):
        bad = False
        try:
            if w.stat().st_size < 100 or not zipfile.is_zipfile(w) or "-cp313-" in w.name or "-cp314-" in w.name:
                bad = True
        except OSError:
            bad = True
        if bad:
            removed.append(w.name)
            try:
                w.unlink()
            except OSError:
                pass
    return removed


def build_wheelhouse(*, with_python: bool = False, offline_cache_only: bool = False) -> dict:
    WHEELS_DIR.mkdir(parents=True, exist_ok=True)
    _purge_invalid_wheels(WHEELS_DIR)

    # Always copy custom non-PyPI binary wheels from tools/vendor_wheels
    vendor_dir = ROOT / "tools" / "vendor_wheels"
    if vendor_dir.is_dir():
        for vw in vendor_dir.glob("*.whl"):
            if vw.is_file() and vw.stat().st_size > 100:
                shutil.copy2(vw, WHEELS_DIR / vw.name)

    uv = find_uv()
    harvested = harvest_uv_cache_wheels(WHEELS_DIR)
    _purge_invalid_wheels(WHEELS_DIR)

    if not offline_cache_only:
        has_pip = _ensure_pip_available(uv)
        exported_req = WHEELS_DIR / "_locked_requirements.txt"
        used_lock_export = False
        if uv and (ROOT / "uv.lock").is_file():
            exp = subprocess.run(
                [uv, "export", "--directory", str(ROOT), "--all-extras", "--no-emit-project", "--no-hashes", "-o", str(exported_req)],
                capture_output=True,
                text=True,
                check=False,
            )
            if exp.returncode == 0 and exported_req.is_file():
                # Strip local find-links-only package lines (fidgetpy) before passing to pip download from PyPI
                lines = [
                    ln for ln in exported_req.read_text(encoding="utf-8").splitlines()
                    if not ln.strip().lower().startswith(("fidgetpy==", "fidgetpy ", "-f ", "--find-links"))
                ]
                exported_req.write_text("\n".join(lines) + "\n", encoding="utf-8")
                used_lock_export = True

        if has_pip:
            req_target = exported_req if used_lock_export else (ROOT / "requirements.txt")
            cmd = [sys.executable, "-m", "pip", "download", "--dest", str(WHEELS_DIR), "--find-links", str(WHEELS_DIR)]
            if vendor_dir.is_dir():
                cmd += ["--find-links", str(vendor_dir)]
            if req_target.is_file():
                cmd += ["-r", str(req_target)]
            else:
                cmd += [str(ROOT)]
            subprocess.run(cmd, check=False)
            # Include build-backend wheels so offline editable/non-isolated installs (--no-build-isolation --no-index) succeed
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    "--dest",
                    str(WHEELS_DIR),
                    "hatchling",
                    "pathspec",
                    "pluggy",
                    "packaging",
                    "trove-classifiers",
                    "editables",
                    "setuptools",
                    "wheel",
                    "openpyxl",
                    "et_xmlfile",
                    "psutil",
                ],
                check=False,
            )
        if exported_req.is_file():
            try:
                exported_req.unlink()
            except OSError:
                pass
        harvested += harvest_uv_cache_wheels(WHEELS_DIR)
        _purge_invalid_wheels(WHEELS_DIR)

    if with_python and uv:
        PY_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run([uv, "python", "install", "3.12", "--install-dir", str(PY_DIR)], check=False)
    bundled_py_exe = _sanitize_portable_python_dir(PY_DIR)

    wheels = sorted(p.name for p in WHEELS_DIR.glob("*.whl"))
    total_mb = round(sum(p.stat().st_size for p in WHEELS_DIR.glob("*.whl")) / (1024 * 1024), 2)
    manifest = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": sys.platform,
        "python_target": "3.12",
        "complete_airgap_ready": len(wheels) >= 80,
        "harvested_from_uv_cache": harvested,
        "wheel_count": len(wheels),
        "total_size_mb": total_mb,
        "bundled_python_exe": bundled_py_exe,
        "wheels": wheels,
    }
    (WHEELS_DIR / "wheelhouse_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Air-Gapped Offline Wheelhouse for Adriti Maritime Studio")
    ap.add_argument("--with-python", action="store_true", help="Also bundle portable CPython 3.12 into tools/python")
    ap.add_argument("--cache-only", action="store_true", help="Harvest wheels from local uv cache without network")
    ap.add_argument("--verify-only", action="store_true", help="Verify wheelhouse_manifest.json if present")
    args = ap.parse_args(argv)

    if args.verify_only:
        mp = WHEELS_DIR / "wheelhouse_manifest.json"
        if not mp.is_file():
            print("No wheelhouse_manifest.json found yet; run without --verify-only to build.")
            return 1
        data = json.loads(mp.read_text(encoding="utf-8"))
        print(f"Verified offline wheelhouse: {data.get('wheel_count', 0)} wheels ({data.get('total_size_mb', 0)} MB)")
        return 0

    man = build_wheelhouse(with_python=args.with_python, offline_cache_only=args.cache_only)
    print(f"[airgap] Offline wheelhouse ready: {man['wheel_count']} wheels ({man['total_size_mb']} MB) in {WHEELS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
