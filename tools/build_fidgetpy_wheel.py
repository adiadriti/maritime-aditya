"""
build_fidgetpy_wheel.py — Compile a self-contained ``cp312-win_amd64`` wheel for ``fidgetpy``
(Python PyO3 bindings to Matt Keeter's ``mkeeter/fidget`` Rust JIT implicit surface / SDF library,
modern successor to ``libfive``) into ``./wheels/`` so air-gapped client workstations require zero
Rust/C++ compilers at runtime.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WHEELS_DIR = ROOT / "wheels"
FIDGETPY_REPO = "https://github.com/alexneufeld/fidgetpy.git"


def configure_local_rust_msvc_env() -> dict[str, str]:
    """Configure Cargo + LLVM ``lld-link`` + ``xwin`` MSVC splat if full Visual Studio is not on PATH."""
    env = dict(os.environ)
    lad = Path(env.get("LOCALAPPDATA", ""))
    up = Path(env.get("USERPROFILE", str(Path.home())))

    cargo_bin = up / ".cargo" / "bin"
    tc_root = lad / "hullres" / "toolchains"
    llvm_bin = tc_root / "llvm" / "bin"
    splat = tc_root / "msvc" / "splat"

    path_parts = []
    if cargo_bin.is_dir():
        path_parts.append(str(cargo_bin))
    if llvm_bin.is_dir():
        path_parts.append(str(llvm_bin))
    path_parts.append(env.get("PATH", ""))
    env["PATH"] = os.pathsep.join(p for p in path_parts if p)

    # Use lld-link + xwin MSVC splat when link.exe is not natively on PATH
    if shutil.which("link.exe") is None and splat.is_dir():
        lld_candidates = [
            llvm_bin / "lld-link.exe",
            up / ".rustup" / "toolchains" / "stable-x86_64-pc-windows-msvc" / "lib" / "rustlib" / "x86_64-pc-windows-msvc" / "bin" / "gcc-ld" / "lld-link.exe",
        ]
        for lld in lld_candidates:
            if lld.is_file():
                env["CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER"] = str(lld)
                break

        inc_dirs = [
            splat / "crt" / "include",
            splat / "sdk" / "include" / "ucrt",
            splat / "sdk" / "include" / "um",
            splat / "sdk" / "include" / "shared",
        ]
        lib_dirs = [
            splat / "crt" / "lib" / "x86_64",
            splat / "sdk" / "lib" / "ucrt" / "x86_64",
            splat / "sdk" / "lib" / "um" / "x86_64",
        ]
        # Also check x64 naming just in case
        for alt in ("x64",):
            for base in (splat / "crt" / "lib" / alt, splat / "sdk" / "lib" / "ucrt" / alt, splat / "sdk" / "lib" / "um" / alt):
                if base.is_dir():
                    lib_dirs.append(base)

        env["INCLUDE"] = ";".join(str(d) for d in inc_dirs if d.is_dir())
        env["LIB"] = ";".join(str(d) for d in lib_dirs if d.is_dir())
        if (llvm_bin / "clang-cl.exe").is_file():
            env.setdefault("CC_x86_64_pc_windows_msvc", str(llvm_bin / "clang-cl.exe"))
            env.setdefault("CXX_x86_64_pc_windows_msvc", str(llvm_bin / "clang-cl.exe"))
        if (llvm_bin / "llvm-lib.exe").is_file():
            env.setdefault("AR_x86_64_pc_windows_msvc", str(llvm_bin / "llvm-lib.exe"))

    return env


def build_and_install_fidgetpy(src_dir: Path, *, install: bool = True) -> Path:
    WHEELS_DIR.mkdir(parents=True, exist_ok=True)
    if not (src_dir / "Cargo.toml").is_file():
        src_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", FIDGETPY_REPO, str(src_dir)], check=True)

    env = configure_local_rust_msvc_env()
    # Keep Cargo target outside OneDrive to avoid file-sync lock contention
    target_dir = Path(env.get("LOCALAPPDATA", str(src_dir.parent))) / "hullres" / "fidgetpy_target"
    env["CARGO_TARGET_DIR"] = str(target_dir)

    maturin_exe = Path(sys.executable).parent / ("maturin.exe" if os.name == "nt" else "maturin")
    cmd = [
        str(maturin_exe) if maturin_exe.is_file() else sys.executable,
    ]
    if not maturin_exe.is_file():
        cmd += ["-m", "maturin"]
    cmd += [
        "build",
        "--release",
        "--interpreter",
        sys.executable,
        "--out",
        str(WHEELS_DIR),
    ]
    print(f"[fidgetpy] Building Rust JIT SDF wheel from {src_dir} -> {WHEELS_DIR} ...")
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(src_dir), env=env, check=True)
    wheels = sorted(WHEELS_DIR.glob("fidgetpy-*.whl"), key=lambda p: p.stat().st_mtime)
    if not wheels:
        raise RuntimeError("maturin completed without producing fidgetpy-*.whl")
    whl = wheels[-1]
    print(f"[fidgetpy] Built {whl.name} ({whl.stat().st_size / (1024*1024):.2f} MB) in {time.perf_counter() - t0:.1f}s")

    if install:
        uv_exe = ROOT / "tools" / "bin" / ("uv.exe" if os.name == "nt" else "uv")
        if uv_exe.is_file():
            subprocess.run([str(uv_exe), "pip", "install", "--python", sys.executable, "--reinstall", str(whl)], check=True)
        else:
            subprocess.run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", str(whl)], check=True)
    return whl


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & install fidgetpy Rust JIT implicit SDF wheel")
    ap.add_argument(
        "--src",
        default=str(Path(os.environ.get("LOCALAPPDATA", ".")) / "hullres" / "fidgetpy_src"),
        help="Path to cloned alexneufeld/fidgetpy source directory",
    )
    ap.add_argument("--no-install", action="store_true")
    args = ap.parse_args()
    whl = build_and_install_fidgetpy(Path(args.src), install=not args.no_install)
    print(f"[fidgetpy] Ready: {whl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
