"""Sync v0.39.0 Swarm-Certified Studio upgrades, PropForge kernel, dist, EXE, and 24-slide Light-Studio Showcase into Client Demo Pack and atomically build Final Release ZIPs."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import time
import zipfile

WDB_ROOT = Path(r"C:\Users\Santhan\OneDrive\Desktop\WDB")
REPO = Path(r"C:\Users\Santhan\OneDrive\Desktop\WDB\hull_resistance_pyfluent")
DEMO_PACK = Path(r"C:\Users\Santhan\OneDrive\Desktop\WDB\Adriti_Maritime_Studio_v0.39.0_Client_Demo_Pack")
SHOWCASE_DIR = Path(r"C:\Users\Santhan\OneDrive\Desktop\WDB\Adriti_Maritime_Studio_v0.39.0_Client_Showcase")
FINAL_ZIP = Path(r"C:\Users\Santhan\OneDrive\Desktop\WDB\Adriti_Maritime_Studio_v0.39.0_Final_Release.zip")
TMP_ZIP = Path(r"C:\Users\Santhan\OneDrive\Desktop\WDB\Adriti_Maritime_Studio_v0.39.0_Final_Release.zip.tmp")
NO_DTMB_H5_ZIP = Path(
    r"C:\Users\Santhan\OneDrive\Desktop\WDB\Adriti_Maritime_Studio_v0.39.0_Final_Release_No_DTMB5415_H5.zip"
)
NO_DTMB_H5_TMP_ZIP = Path(
    r"C:\Users\Santhan\OneDrive\Desktop\WDB\Adriti_Maritime_Studio_v0.39.0_Final_Release_No_DTMB5415_H5.zip.tmp"
)
ARCHIVED_PREV_ZIP = (
    WDB_ROOT
    / "Old_Archived_Versions"
    / "v0.38.0_Packages"
    / "Adriti_Maritime_Studio_v0.38.0_Final_Release.zip"
)

SKIP_DIR_NAMES = {"__pycache__", ".pytest_cache", "node_modules", "target", ".git"}
REQUIRED_WDB_ENTRIES = {
    "hull_resistance_pyfluent",
    "Adriti_Maritime_Studio_v0.39.0_Client_Demo_Pack",
    "Adriti_Maritime_Studio_v0.39.0_Client_Showcase",
    "Adriti_Maritime_Studio_v0.39.0_Final_Release.zip",
    "Old_Archived_Versions",
}
OPTIONAL_WDB_ENTRIES = {
    "Adriti_Maritime_Studio_v0.39.0_Final_Release_No_DTMB5415_H5.zip",
    "experiment",
}


def copy_if_changed(src: Path, dst: Path) -> bool:
    """Copy src to dst with metadata only when dst is missing or bytes differ."""
    if dst.is_file():
        src_st = src.stat()
        dst_st = dst.stat()
        if src_st.st_size == dst_st.st_size:
            try:
                if src.read_bytes() == dst.read_bytes():
                    return False
            except PermissionError:
                if src_st.st_mtime_ns == dst_st.st_mtime_ns:
                    return False
                raise
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _collect_non_h5_relpaths(base_dir: Path) -> set[Path]:
    rels: set[Path] = set()
    if not base_dir.is_dir():
        return rels
    for root, dirs, files in os.walk(base_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIR_NAMES]
        rel_root = Path(root).relative_to(base_dir)
        for fn in files:
            if fn.endswith((".pyc", ".pyo")) or fn.lower().endswith(".h5"):
                continue
            rels.add(rel_root / fn)
    return rels


def copy_tree_additive(src_dir: Path, dst_dir: Path, *, clean_dst_first: bool = False) -> int:
    """Copy non-.h5, non-bytecode files from src_dir to dst_dir; never touches .h5 files."""
    if clean_dst_first and dst_dir.is_dir():
        if any(dst_dir.rglob("*.h5")):
            raise RuntimeError(f"Refusing to clean directory containing .h5 files: {dst_dir}")
        src_rels = _collect_non_h5_relpaths(src_dir)
        dst_rels = _collect_non_h5_relpaths(dst_dir)
        if dst_rels - src_rels:
            shutil.rmtree(dst_dir)
    copied = 0
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIR_NAMES]
        rel_root = Path(root).relative_to(src_dir)
        target_root = dst_dir / rel_root
        target_root.mkdir(parents=True, exist_ok=True)
        for fn in files:
            if fn.endswith((".pyc", ".pyo")) or fn.lower().endswith(".h5"):
                continue
            sp = Path(root) / fn
            dp = target_root / fn
            copy_if_changed(sp, dp)
            copied += 1
    return copied


def pdf_pages(path: Path) -> int:
    return len(re.findall(rb"/Type\s*/Page\b(?!s)", path.read_bytes()))


def compute_sha256(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sync v0.39.0 Studio upgrades into Client Demo Pack and atomically build "
            "either the full Final Release ZIP or the No-DTMB5415-H5 Final Release ZIP."
        )
    )
    parser.add_argument(
        "--no-dtmb5415-h5",
        action="store_true",
        help=(
            "Build Adriti_Maritime_Studio_v0.39.0_Final_Release_No_DTMB5415_H5.zip alongside the full ZIP, "
            "excluding ONLY the 24 .h5 files under runs/naval_dtmb5415_demo/ while keeping all .h5 files untouched on disk."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    no_dtmb5415_h5: bool = bool(args.no_dtmb5415_h5)
    target_zip = NO_DTMB_H5_ZIP if no_dtmb5415_h5 else FINAL_ZIP
    tmp_zip = NO_DTMB_H5_TMP_ZIP if no_dtmb5415_h5 else TMP_ZIP

    t0 = time.time()
    assert REPO.is_dir(), f"Missing REPO: {REPO}"
    assert DEMO_PACK.is_dir(), f"Missing DEMO_PACK: {DEMO_PACK}"
    assert SHOWCASE_DIR.is_dir(), f"Missing SHOWCASE_DIR: {SHOWCASE_DIR}"
    assert ARCHIVED_PREV_ZIP.is_file() and ARCHIVED_PREV_ZIP.stat().st_size > 0, (
        f"Archived previous v0.38.0 build missing before rebuild: {ARCHIVED_PREV_ZIP}"
    )

    full_zip_mtime_before: int | None = None
    full_zip_size_before: int | None = None
    if no_dtmb5415_h5:
        assert FINAL_ZIP.is_file() and FINAL_ZIP.stat().st_size > 0, (
            f"Full release ZIP must exist untouched before building {target_zip.name}: {FINAL_ZIP}"
        )
        full_zip_mtime_before = FINAL_ZIP.stat().st_mtime_ns
        full_zip_size_before = FINAL_ZIP.stat().st_size

    # Record .h5 mtimes before sync in both REPO and DEMO_PACK (must remain 100% untouched)
    repo_dtmb = REPO / "runs" / "naval_dtmb5415_demo"
    pack_dtmb = DEMO_PACK / "runs" / "naval_dtmb5415_demo"
    repo_h5_before = sorted(repo_dtmb.rglob("*.h5"))
    pack_dtmb_h5_before = sorted(pack_dtmb.rglob("*.h5"))
    pack_all_h5_before = sorted(DEMO_PACK.rglob("*.h5"))
    assert len(repo_h5_before) == 24, f"Expected 24 repo DTMB 5415 .h5 files, got {len(repo_h5_before)}"
    assert len(pack_dtmb_h5_before) == 24, f"Expected 24 demo_pack DTMB 5415 .h5 files, got {len(pack_dtmb_h5_before)}"
    repo_h5_mtimes_before = {p: p.stat().st_mtime_ns for p in repo_h5_before}
    pack_dtmb_h5_mtimes_before = {p: p.stat().st_mtime_ns for p in pack_dtmb_h5_before}
    pack_all_h5_mtimes_before = {p: p.stat().st_mtime_ns for p in pack_all_h5_before}

    # 1. Sync Adriti_Maritime_Studio.exe + top-level entrypoints + 24-slide v0.39.0 Client Showcase PPTX & PDF
    copy_if_changed(REPO / "Adriti_Maritime_Studio.exe", DEMO_PACK / "Adriti_Maritime_Studio.exe")
    for top_fn in ("pyproject.toml", "requirements.txt", "uv.lock", "run_hull_resistance.py"):
        if (REPO / top_fn).is_file():
            copy_if_changed(REPO / top_fn, DEMO_PACK / top_fn)
    # Bundle custom pre-compiled fidgetpy Rust SDF wheel (not on PyPI)
    for fwhl in sorted((REPO / "wheels").glob("fidgetpy-*.whl")):
        copy_if_changed(fwhl, DEMO_PACK / "wheels" / fwhl.name)
    showcase_files = (
        "Adriti_Maritime_Studio_v0.39.0_Client_Showcase.pptx",
        "Adriti_Maritime_Studio_v0.39.0_Client_Showcase.pdf",
    )
    for sfn in showcase_files:
        src_sf = SHOWCASE_DIR / sfn
        assert src_sf.is_file(), f"Missing showcase deliverable: {src_sf}"
        copy_if_changed(src_sf, DEMO_PACK / sfn)

    playbook_text = (DEMO_PACK / "CLIENT_DEMO_PLAYBOOK.md").read_text(encoding="utf-8")
    for sfn in showcase_files:
        assert sfn in playbook_text, f"CLIENT_DEMO_PLAYBOOK.md does not reference {sfn}"
    print(
        f"[1/5] Synced Adriti_Maritime_Studio.exe ({(DEMO_PACK / 'Adriti_Maritime_Studio.exe').stat().st_size:,} B) "
        f"and Showcase PPTX ({(DEMO_PACK / showcase_files[0]).stat().st_size:,} B) + PDF ({(DEMO_PACK / showcase_files[1]).stat().st_size:,} B)"
    )

    # 2. Sync Python packages, tests (incl. swarm_audit), tools/*.py & *.ps1, React dist (clean_dst_first=True) + src, and benchmarks
    n_py = 0
    if (REPO / "propforge").is_dir():
        n_py += copy_tree_additive(REPO / "propforge", DEMO_PACK / "propforge", clean_dst_first=True)
    n_py += copy_tree_additive(REPO / "hullres", DEMO_PACK / "hullres")
    n_py += copy_tree_additive(REPO / "hullres_api", DEMO_PACK / "hullres_api")
    n_py += copy_tree_additive(REPO / "hullres_gui", DEMO_PACK / "hullres_gui")
    n_py += copy_tree_additive(REPO / "tests", DEMO_PACK / "tests")
    n_py += copy_tree_additive(
        REPO / "hullres_desktop" / "dist",
        DEMO_PACK / "hullres_desktop" / "dist",
        clean_dst_first=True,
    )
    n_py += copy_tree_additive(REPO / "hullres_desktop" / "src", DEMO_PACK / "hullres_desktop" / "src")
    for tauri_rel in ("Cargo.toml", "tauri.conf.json", "src/main.rs"):
        sp_t = REPO / "hullres_desktop" / "src-tauri" / tauri_rel
        if sp_t.is_file():
            copy_if_changed(sp_t, DEMO_PACK / "hullres_desktop" / "src-tauri" / tauri_rel)
            n_py += 1
    if (REPO / "hullres_desktop" / "package.json").is_file():
        copy_if_changed(REPO / "hullres_desktop" / "package.json", DEMO_PACK / "hullres_desktop" / "package.json")
        n_py += 1
    (DEMO_PACK / "tools").mkdir(parents=True, exist_ok=True)
    for pattern in ("*.py", "*.ps1"):
        for tool_file in sorted((REPO / "tools").glob(pattern)):
            copy_if_changed(tool_file, DEMO_PACK / "tools" / tool_file.name)
            n_py += 1
    (DEMO_PACK / "benchmarks").mkdir(parents=True, exist_ok=True)
    for bf in sorted((REPO / "benchmarks").iterdir()):
        if bf.is_file() and not bf.name.lower().endswith(".h5"):
            copy_if_changed(bf, DEMO_PACK / "benchmarks" / bf.name)
            n_py += 1
    print(f"[2/5] Synced {n_py} code/frontend/tool/benchmark files into DEMO_PACK")

    # 3. Sync DTMB 5415 exported_reports/, report/, fossen_python/, post/propulsion/, blade_design/ (non-.h5)
    n_rep = 0
    n_rep += copy_tree_additive(repo_dtmb / "exported_reports", pack_dtmb / "exported_reports")
    n_rep += copy_tree_additive(repo_dtmb / "report", pack_dtmb / "report")
    n_rep += copy_tree_additive(repo_dtmb / "fossen_python", pack_dtmb / "fossen_python")
    n_rep += copy_tree_additive(repo_dtmb / "post" / "propulsion", pack_dtmb / "post" / "propulsion")
    for sp in sorted((repo_dtmb / "blade_design").iterdir()):
        if sp.is_file() and not sp.name.lower().endswith(".h5"):
            copy_if_changed(sp, pack_dtmb / "blade_design" / sp.name)
            n_rep += 1
    print(f"[3/5] Synced {n_rep} DTMB 5415 report & dossier files into DEMO_PACK")

    # Verify PDF page counts and confirm all .h5 files + mtimes remain completely untouched
    u_pages = pdf_pages(pack_dtmb / "exported_reports" / "00_Unified_Ship_Propulsor_Master_Report.pdf")
    c_pages = pdf_pages(pack_dtmb / "exported_reports" / "01_TowTank_CFD_Report.pdf")
    p_pages = pdf_pages(pack_dtmb / "exported_reports" / "02_Propulsor_3D_Engineering_Dossier.pdf")
    v_pages = pdf_pages(pack_dtmb / "exported_reports" / "04_CFD_vs_EFD_Validation_Report.pdf")
    s_pages = pdf_pages(DEMO_PACK / "Adriti_Maritime_Studio_v0.39.0_Client_Showcase.pdf")

    repo_h5_after = sorted(repo_dtmb.rglob("*.h5"))
    dtmb_h5_after = sorted(pack_dtmb.rglob("*.h5"))
    all_h5_after = sorted(DEMO_PACK.rglob("*.h5"))
    print(
        f"      DEMO_PACK verified: Showcase={s_pages}p, Unified={u_pages}p, CFD={c_pages}p, "
        f"Propulsor={p_pages}p, Validation={v_pages}p, DTMB5415 .h5={len(dtmb_h5_after)}, Total .h5={len(all_h5_after)}"
    )
    assert s_pages == 24, f"Expected 24-page Showcase PDF, got {s_pages}"
    assert u_pages >= 30 and c_pages >= 40 and p_pages >= 20
    assert repo_h5_after == repo_h5_before
    assert dtmb_h5_after == pack_dtmb_h5_before and len(dtmb_h5_after) == 24
    assert all_h5_after == pack_all_h5_before
    for p in repo_h5_after:
        assert p.stat().st_mtime_ns == repo_h5_mtimes_before[p], f"REPO .h5 timestamp changed: {p}"
    for p in dtmb_h5_after:
        assert p.stat().st_mtime_ns == pack_dtmb_h5_mtimes_before[p], f"DEMO_PACK DTMB .h5 timestamp changed: {p}"
    for p in all_h5_after:
        assert p.stat().st_mtime_ns == pack_all_h5_mtimes_before[p], f"DEMO_PACK .h5 timestamp changed: {p}"
    print("      All 24 DTMB 5415 .h5 files (and all 50 DEMO_PACK .h5 files) confirmed untouched (identical st_mtime_ns).")

    # 4. Build target release ZIP atomically with ZIP64
    if tmp_zip.exists():
        tmp_zip.unlink()
    pack_parent = DEMO_PACK.parent
    pack_root_name = DEMO_PACK.name
    dtmb_prefix = f"{pack_root_name}/runs/naval_dtmb5415_demo/"
    total_added = 0
    skipped_dtmb_h5 = 0
    skipped_dtmb_h5_bytes = 0
    print(f"[4/5] Building {target_zip.name} via {tmp_zip.name} (no_dtmb5415_h5={no_dtmb5415_h5}) ...")
    with zipfile.ZipFile(
        tmp_zip,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=1,
        allowZip64=True,
    ) as zf:
        for root, dirs, files in os.walk(DEMO_PACK):
            dirs[:] = sorted(d for d in dirs if d not in {"__pycache__", ".pytest_cache", "node_modules", "target", ".git"})
            for fn in sorted(files):
                if fn.endswith((".pyc", ".pyo")):
                    continue
                fp = Path(root) / fn
                arcname = fp.relative_to(pack_parent).as_posix()
                if no_dtmb5415_h5 and arcname.startswith(dtmb_prefix) and arcname.lower().endswith(".h5"):
                    skipped_dtmb_h5 += 1
                    skipped_dtmb_h5_bytes += fp.stat().st_size
                    continue
                zf.write(fp, arcname=arcname)
                total_added += 1
                if total_added % 1500 == 0:
                    print(f"      ... added {total_added} files ({time.time() - t0:.1f}s)")

    if no_dtmb5415_h5:
        assert skipped_dtmb_h5 == 24, (
            f"Expected to skip exactly 24 DTMB 5415 .h5 files, skipped {skipped_dtmb_h5}"
        )
    else:
        assert skipped_dtmb_h5 == 0

    assert ARCHIVED_PREV_ZIP.is_file() and ARCHIVED_PREV_ZIP.stat().st_size > 0, (
        f"Refusing os.replace without intact archived build at {ARCHIVED_PREV_ZIP}"
    )
    os.replace(tmp_zip, target_zip)
    final_size = target_zip.stat().st_size
    print(
        f"      Wrote {target_zip} ({final_size:,} bytes, {total_added} files, "
        f"skipped_dtmb_h5={skipped_dtmb_h5} [{skipped_dtmb_h5_bytes:,} B raw]) in {time.time() - t0:.1f}s"
    )

    # Re-verify on-disk .h5 files after ZIP creation (must remain 100% untouched on disk)
    assert sorted(repo_dtmb.rglob("*.h5")) == repo_h5_before
    assert sorted(pack_dtmb.rglob("*.h5")) == pack_dtmb_h5_before
    assert sorted(DEMO_PACK.rglob("*.h5")) == pack_all_h5_before
    for p in pack_all_h5_before:
        assert p.stat().st_mtime_ns == pack_all_h5_mtimes_before[p], f"DEMO_PACK .h5 modified during zip: {p}"

    # 5. Full zf.testzip() CRC-32 audit + member verification + SHA-256 + WDB top-level check
    print("[5/5] Running zf.testzip() CRC-32 integrity audit and SHA-256 computation ...")
    t_chk = time.time()
    with zipfile.ZipFile(target_zip, "r") as zf:
        bad_file = zf.testzip()
        assert bad_file is None, f"Corrupt entry in ZIP: {bad_file}"
        names = zf.namelist()
        assert len(names) == total_added, f"Entry count mismatch: {len(names)} vs {total_added}"
        assert all(n.startswith(f"{pack_root_name}/") for n in names), "Unexpected root prefix in ZIP"

        dtmb_h5_zip = [
            n for n in names if n.startswith(dtmb_prefix) and n.lower().endswith(".h5")
        ]
        dtmb_non_h5_zip = [
            n for n in names if n.startswith(dtmb_prefix) and not n.lower().endswith(".h5")
        ]
        all_h5_zip = [n for n in names if n.lower().endswith(".h5")]
        dist_assets_zip = [n for n in names if n.startswith(f"{pack_root_name}/hullres_desktop/dist/assets/")]

        required_entries = [
            f"{pack_root_name}/Adriti_Maritime_Studio.exe",
            f"{pack_root_name}/Launch_Client_Demo.bat",
            f"{pack_root_name}/Setup_Client_And_Launch.bat",
            f"{pack_root_name}/CLIENT_DEMO_PLAYBOOK.md",
            f"{pack_root_name}/Adriti_Maritime_Studio_v0.39.0_Client_Showcase.pptx",
            f"{pack_root_name}/Adriti_Maritime_Studio_v0.39.0_Client_Showcase.pdf",
            f"{pack_root_name}/propforge/__init__.py",
            f"{pack_root_name}/propforge/math_kernel/metasurface.py",
            f"{pack_root_name}/propforge/topology/track_fast_cfd.py",
            f"{pack_root_name}/propforge/topology/track_cam_brep.py",
            f"{pack_root_name}/propforge/cfd/periodic_domain.py",
            f"{pack_root_name}/propforge/cad_exchange/step_ap242.py",
            f"{pack_root_name}/propforge/cad_exchange/iges_53.py",
            f"{pack_root_name}/hullres/__init__.py",
            f"{pack_root_name}/hullres/fossen.py",
            f"{pack_root_name}/hullres/seakeeping.py",
            f"{pack_root_name}/hullres_gui/scene/blade_actors.py",
            f"{pack_root_name}/hullres_desktop/src/components/TopBar.tsx",
            f"{pack_root_name}/hullres_desktop/src/components/Viewport3D.tsx",
            f"{pack_root_name}/hullres_desktop/src/components/studios/FossenDynamicsPanel.tsx",
            f"{pack_root_name}/hullres_desktop/dist/index.html",
            f"{pack_root_name}/hullres_desktop/dist/assets/app-propforge.js",
            f"{pack_root_name}/tests/swarm_audit/test_hydro_kernel.py",
            f"{pack_root_name}/tests/swarm_audit/test_propulsor_families_cpp.py",
            f"{pack_root_name}/tests/swarm_audit/test_topology_and_cfd_passage.py",
            f"{pack_root_name}/tests/swarm_audit/test_cam_brep_exports.py",
            f"{pack_root_name}/tests/swarm_audit/test_maritime_ui_integration.py",
            f"{pack_root_name}/tools/sync_and_build_v039_final_release.py",
            f"{pack_root_name}/runs/naval_dtmb5415_demo/exported_reports/00_Unified_Ship_Propulsor_Master_Report.pdf",
            f"{pack_root_name}/runs/naval_dtmb5415_demo/exported_reports/01_TowTank_CFD_Report.pdf",
            f"{pack_root_name}/runs/naval_dtmb5415_demo/exported_reports/02_Propulsor_3D_Engineering_Dossier.pdf",
            f"{pack_root_name}/runs/naval_dtmb5415_demo/exported_reports/04_CFD_vs_EFD_Validation_Report.pdf",
        ]
        name_set = set(names)
        for req in required_entries:
            assert req in name_set, f"Missing required ZIP entry: {req}"

        # Confirm v0.39.0 version & upgraded code symbols directly from packaged ZIP bytes
        assert b'__version__ = "0.39.0"' in zf.read(f"{pack_root_name}/hullres/__init__.py")
        assert b'__version__ = "0.39.0"' in zf.read(f"{pack_root_name}/propforge/__init__.py")
        assert b"v0.39.0" in zf.read(f"{pack_root_name}/hullres_desktop/dist/assets/app-propforge.js")
        assert b"_build_seakeeping_3d_replay" in zf.read(f"{pack_root_name}/hullres/seakeeping.py")
        blade_actors_bytes = zf.read(f"{pack_root_name}/hullres_gui/scene/blade_actors.py")
        assert b"_build_cpp_palm_collar_cfd" in blade_actors_bytes
        assert b"_resolve_effective_blade_spindle" in blade_actors_bytes
        assert b"--no-dtmb5415-h5" in zf.read(f"{pack_root_name}/tools/sync_and_build_v039_final_release.py")

        exe_info = zf.getinfo(f"{pack_root_name}/Adriti_Maritime_Studio.exe")
        pptx_info = zf.getinfo(f"{pack_root_name}/Adriti_Maritime_Studio_v0.39.0_Client_Showcase.pptx")
        pdf_info = zf.getinfo(f"{pack_root_name}/Adriti_Maritime_Studio_v0.39.0_Client_Showcase.pdf")

        expected_dtmb_h5 = 0 if no_dtmb5415_h5 else 24
        expected_total_h5 = 26 if no_dtmb5415_h5 else 50
        assert len(dtmb_h5_zip) == expected_dtmb_h5, (
            f"Expected {expected_dtmb_h5} DTMB 5415 .h5 files in ZIP, got {len(dtmb_h5_zip)}"
        )
        assert len(all_h5_zip) == expected_total_h5, (
            f"Expected {expected_total_h5} total .h5 files in ZIP, got {len(all_h5_zip)}"
        )
        assert len(dtmb_non_h5_zip) > 100, (
            f"Expected non-.h5 DTMB 5415 demo assets preserved, got {len(dtmb_non_h5_zip)}"
        )
        assert exe_info.file_size == (REPO / "Adriti_Maritime_Studio.exe").stat().st_size
        prod_js = [
            n for n in dist_assets_zip
            if (Path(n).name.startswith("index-") or Path(n).name == "app-propforge.js") and n.endswith(".js")
        ]
        index_css = [n for n in dist_assets_zip if Path(n).name.startswith("index-") and n.endswith(".css")]
        assert len(prod_js) >= 1 and len(index_css) >= 1, f"Unexpected dist bundles: {dist_assets_zip}"

    if no_dtmb5415_h5:
        assert FINAL_ZIP.stat().st_mtime_ns == full_zip_mtime_before, "Full FINAL_ZIP mtime changed unexpectedly!"
        assert FINAL_ZIP.stat().st_size == full_zip_size_before, "Full FINAL_ZIP size changed unexpectedly!"
        with zipfile.ZipFile(FINAL_ZIP, "r") as full_zf:
            full_name_set = set(full_zf.namelist())
        only_in_full = sorted(full_name_set - name_set)
        only_in_lite = sorted(name_set - full_name_set)
        assert len(only_in_full) == 24 and all(
            n.startswith(dtmb_prefix) and n.lower().endswith(".h5") for n in only_in_full
        ), f"Unexpected diff (full - lite): {only_in_full}"
        assert not only_in_lite, f"Unexpected extra entries in lite ZIP (lite - full): {only_in_lite}"

    sha256_hex = compute_sha256(target_zip)
    assert not tmp_zip.exists(), f"Leftover temporary file exists: {tmp_zip}"
    wdb_entries = {p.name for p in WDB_ROOT.iterdir()}
    tmp_leftovers = [n for n in wdb_entries if n.lower().endswith(".tmp")]
    assert not tmp_leftovers, f"Leftover .tmp entries in WDB: {tmp_leftovers}"
    assert REQUIRED_WDB_ENTRIES.issubset(wdb_entries), f"Missing required WDB entries: {REQUIRED_WDB_ENTRIES - wdb_entries}"
    assert wdb_entries.issubset(REQUIRED_WDB_ENTRIES | OPTIONAL_WDB_ENTRIES), (
        f"Unexpected WDB root entries: {sorted(wdb_entries)}"
    )
    assert target_zip.name in wdb_entries

    print(f"      zf.testzip() == {bad_file!r} (CRC-32 PASS in {time.time() - t_chk:.1f}s)")
    print(f"      Total files in ZIP: {len(names):,}")
    print(
        f"      DTMB 5415 .h5 files in ZIP: {len(dtmb_h5_zip)} | DTMB 5415 non-.h5 files in ZIP: {len(dtmb_non_h5_zip):,} "
        f"| Total .h5 in ZIP: {len(all_h5_zip)}"
    )
    print(f"      Vite dist/assets files in ZIP: {len(dist_assets_zip)} ({[Path(n).name for n in dist_assets_zip]})")
    print(
        f"      EXE={exe_info.file_size:,} B | Showcase PPTX={pptx_info.file_size:,} B | Showcase PDF={pdf_info.file_size:,} B"
    )
    print(f"      {target_zip.name} Size: {final_size:,} bytes ({final_size / (1024 ** 3):.3f} GiB)")
    if no_dtmb5415_h5 and full_zip_size_before is not None:
        saved_bytes = full_zip_size_before - final_size
        saved_pct = 100.0 * saved_bytes / full_zip_size_before
        print(
            f"      Comparison vs Full ZIP ({full_zip_size_before:,} B / {full_zip_size_before / (1024 ** 3):.3f} GiB): "
            f"saved {saved_bytes:,} bytes ({saved_bytes / (1024 ** 3):.3f} GiB, -{saved_pct:.2f}%)"
        )
    print(f"      {target_zip.name} SHA-256: {sha256_hex}")
    print(f"      WDB Root Cleanliness: {len(wdb_entries)} exact entries verified ({sorted(wdb_entries)})")


if __name__ == "__main__":
    main()
