"""Build and CRC-32 / SHA-256 certify Adriti Maritime Studio v0.40.0 release ZIP distributions.

Produces two verified client distributions in WDB root without modifying any .h5 file timestamps:
1. ``--mode airgap`` -> ``Adriti_Maritime_Studio_v0.40.0_AirGapped_Full_Release.zip``
   Complete zero-internet defense/shipyard USB release including all 183 offline Python wheels,
   junction-free portable CPython 3.12, Windows VC++ x64 & WebView2 installers, zero-admin CRT DLLs,
   and all 50 pre-solved .h5 showcases.
2. ``--mode online`` -> ``Adriti_Maritime_Studio_v0.40.0_Online_Installer.zip``
   Compact cloud/email distribution excluding ``wheels/``, ``tools/python/``, large offline OS
   installers, and raw multi-GB ``.h5`` checkpoints while preserving ``tools/bin/uv.exe``,
   ``tools/vendor_wheels/`` (``fidgetpy``, ``usd_brep``), ``tools/prereqs/crt_x64/*.dll``, and all
   pre-solved 3D post-processed showcase results & dossiers so first launch auto-downloads Python 3.12
   and PyPI packages seamlessly.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import time
import zipfile

WDB_ROOT = Path(r"C:\Users\Santhan\OneDrive\Desktop\WDB")
REPO = WDB_ROOT / "hull_resistance_pyfluent"
DEMO_PACK = WDB_ROOT / "Adriti_Maritime_Studio_v0.40.0_Client_Demo_Pack"
CLOUD_MASK = 0x1000 | 0x00040000 | 0x00400000

AIRGAP_ZIP = WDB_ROOT / "Adriti_Maritime_Studio_v0.40.0_AirGapped_Full_Release.zip"
ONLINE_ZIP = WDB_ROOT / "Adriti_Maritime_Studio_v0.40.0_Online_Installer.zip"

SKIP_DIRS = {
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    "target",
    ".git",
    ".venv",
    "venv",
    "hullres.egg-info",
    "cpython-3.12-windows-x86_64-none",
}
ALREADY_COMPRESSED_EXTS = {".whl", ".zip", ".png", ".jpg", ".jpeg", ".gif", ".mp4", ".pptx", ".xlsx", ".pdf"}


def compute_sha256(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def build_release_zip(mode: str) -> dict:
    assert mode in ("airgap", "online"), f"Invalid mode: {mode}"
    assert DEMO_PACK.is_dir(), f"Missing DEMO_PACK: {DEMO_PACK}"

    t0 = time.time()
    target_zip = AIRGAP_ZIP if mode == "airgap" else ONLINE_ZIP
    tmp_zip = target_zip.with_suffix(".zip.tmp")
    arc_root = (
        "Adriti_Maritime_Studio_v0.40.0_Client_Demo_Pack"
        if mode == "airgap"
        else "Adriti_Maritime_Studio_v0.40.0_Online"
    )

    h5_before = {p: p.stat().st_mtime_ns for p in sorted(DEMO_PACK.rglob("*.h5"))}
    assert len(h5_before) == 50, f"Expected 50 .h5 files in DEMO_PACK, found {len(h5_before)}"

    if tmp_zip.exists():
        tmp_zip.unlink()

    total_added = 0
    print(f"[v0.40.0-{mode}] Building {target_zip.name} ...", flush=True)
    with zipfile.ZipFile(
        tmp_zip,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=1,
        allowZip64=True,
    ) as zf:
        for root, dirs, files in os.walk(DEMO_PACK):
            rel_dir = Path(root).relative_to(DEMO_PACK)
            rel_parts = rel_dir.parts

            if mode == "online":
                # Omit offline wheelhouse (732 MB) and offline portable CPython (110 MB) — pulled online automatically
                if rel_parts and rel_parts[0] == "wheels":
                    dirs[:] = []
                    continue
                if len(rel_parts) >= 2 and rel_parts[0] == "tools" and rel_parts[1] == "python":
                    dirs[:] = []
                    continue

            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for fn in sorted(files):
                if fn.endswith((".pyc", ".pyo")):
                    continue
                fp = Path(root) / fn
                ext = fp.suffix.lower()

                if mode == "online":
                    if ext == ".h5":
                        continue
                    if (
                        len(rel_parts) == 2
                        and rel_parts[0] == "tools"
                        and rel_parts[1] == "prereqs"
                        and fn.lower() in {"vc_redist.x64.exe", "microsoftedgewebview2setup.exe", "microsoftedgewebview2runtimeinstallerx64.exe"}
                    ):
                        continue

                rel_file = fp.relative_to(DEMO_PACK).as_posix()
                arcname = f"{arc_root}/{rel_file}"
                read_fp = fp
                if (os.lstat(fp).st_file_attributes & CLOUD_MASK) != 0:
                    repo_fp = REPO / rel_file
                    if repo_fp.is_file() and (os.lstat(repo_fp).st_file_attributes & CLOUD_MASK) == 0:
                        read_fp = repo_fp
                comp = zipfile.ZIP_STORED if ext in ALREADY_COMPRESSED_EXTS else zipfile.ZIP_DEFLATED
                zf.write(read_fp, arcname=arcname, compress_type=comp)
                total_added += 1
                if total_added % 2000 == 0:
                    print(f"  ... archived {total_added} files ({time.time() - t0:.1f}s)", flush=True)

    os.replace(tmp_zip, target_zip)

    # Verify all on-disk .h5 timestamps remained 100% untouched
    h5_after = {p: p.stat().st_mtime_ns for p in sorted(DEMO_PACK.rglob("*.h5"))}
    assert h5_after == h5_before, "On-disk .h5 timestamps changed unexpectedly!"

    # Full CRC-32 & member audit
    print(f"[v0.40.0-{mode}] Running zf.testzip() CRC-32 audit & SHA-256 ...", flush=True)
    with zipfile.ZipFile(target_zip, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt ZIP entry: {bad}"
        names = zf.namelist()
        name_set = set(names)
        assert len(names) == total_added

        required_common = [
            f"{arc_root}/Adriti_Maritime_Studio.exe",
            f"{arc_root}/Launch_Client_Demo.bat",
            f"{arc_root}/Setup_Client_And_Launch.bat",
            f"{arc_root}/launch.bat",
            f"{arc_root}/Update_Latest_Packages_Online.bat",
            f"{arc_root}/pyproject.toml",
            f"{arc_root}/requirements.txt",
            f"{arc_root}/uv.lock",
            f"{arc_root}/CLIENT_DEMO_PLAYBOOK.md",
            f"{arc_root}/Adriti_Maritime_Studio_v0.40.0_Client_Showcase.pptx",
            f"{arc_root}/Adriti_Maritime_Studio_v0.40.0_Client_Showcase.pdf",
            f"{arc_root}/tools/bin/uv.exe",
            f"{arc_root}/tools/prereqs/crt_x64/msvcp140.dll",
            f"{arc_root}/tools/prereqs/crt_x64/vcomp140.dll",
            f"{arc_root}/hullres/__init__.py",
            f"{arc_root}/hullres_api/__init__.py",
            f"{arc_root}/hullres_api/bootstrap.py",
            f"{arc_root}/propforge/__init__.py",
            f"{arc_root}/hullres_desktop/dist/index.html",
            f"{arc_root}/hullres_desktop/dist/assets/app-propforge.js",
            f"{arc_root}/hullres_desktop/src/components/studios/ReportsStudio.tsx",
            f"{arc_root}/runs/naval_dtmb5415_demo/exported_reports/00_Unified_Ship_Propulsor_Master_Report.html",
            f"{arc_root}/runs/naval_dtmb5415_demo/exported_reports/00_Unified_Ship_Propulsor_Master_Report.pdf",
        ]
        for req in required_common:
            assert req in name_set, f"Missing required entry in {target_zip.name}: {req}"

        vendor_whls = [n for n in names if n.startswith(f"{arc_root}/tools/vendor_wheels/") and n.endswith(".whl")]
        assert len(vendor_whls) >= 2, f"Expected >=2 vendor wheels in {target_zip.name}, got {vendor_whls}"

        assert b'__version__ = "0.40.0"' in zf.read(f"{arc_root}/hullres/__init__.py")
        assert b'__version__ = "0.40.0"' in zf.read(f"{arc_root}/propforge/__init__.py")
        assert b"v0.40.0" in zf.read(f"{arc_root}/hullres_desktop/dist/assets/app-propforge.js")

        whls_in_zip = [n for n in names if n.startswith(f"{arc_root}/wheels/") and n.endswith(".whl")]
        h5_in_zip = [n for n in names if n.lower().endswith(".h5")]

        if mode == "airgap":
            assert len(whls_in_zip) == 183, f"Expected 183 wheels in airgap ZIP, got {len(whls_in_zip)}"
            assert len(h5_in_zip) == 50, f"Expected 50 .h5 files in airgap ZIP, got {len(h5_in_zip)}"
            assert f"{arc_root}/tools/prereqs/vc_redist.x64.exe" in name_set
            assert f"{arc_root}/tools/prereqs/MicrosoftEdgeWebview2Setup.exe" in name_set
            assert f"{arc_root}/tools/python/cpython-3.12.13-windows-x86_64-none/python.exe" in name_set
            assert f"{arc_root}/tools/python/cpython-3.12.13-windows-x86_64-none/msvcp140.dll" in name_set
        else:
            assert len(whls_in_zip) == 0, f"Expected 0 offline wheels in online ZIP, got {len(whls_in_zip)}"
            assert len(h5_in_zip) == 0, f"Expected 0 .h5 files in online ZIP, got {len(h5_in_zip)}"

    sha256 = compute_sha256(target_zip)
    sz = target_zip.stat().st_size
    summary = {
        "mode": mode,
        "path": str(target_zip),
        "size_bytes": sz,
        "size_mib": round(sz / (1024 * 1024), 2),
        "size_gib": round(sz / (1024 ** 3), 3),
        "file_count": total_added,
        "sha256": sha256,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"[v0.40.0-{mode}] CERTIFIED: {target_zip.name} | {summary['size_mib']} MiB ({summary['size_gib']} GiB) | "
        f"{total_added:,} files | SHA-256={sha256} | {summary['elapsed_s']}s",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build v0.40.0 Air-Gapped & Online Release ZIPs")
    ap.add_argument("--mode", choices=("airgap", "online", "both"), default="both")
    args = ap.parse_args()
    if args.mode in ("airgap", "both"):
        build_release_zip("airgap")
    if args.mode in ("online", "both"):
        build_release_zip("online")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
