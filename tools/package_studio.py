"""Create local, unsigned Windows preview archives from the current built tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEMO_RUNS = {
    "commercial_retrofit_demo",
    "naval_dtmb5415_demo",
    "wigley_behind_mrf_selfprop",
    "wigley_converged_selfprop",
    "wigley_demo",
    "wigley_demo_studies",
    "wigley_e2e_bare_vof",
}
BINARY = {".zip", ".whl", ".h5", ".mp4", ".png", ".jpg", ".pdf", ".npz", ".xlsx", ".pptx", ".gif"}
EXCLUDE = {
    ".studio-recovery",
    "project_reports",
    "__pycache__",
    ".pytest_cache",
    ".git",
    "node_modules",
    "target",
    "explorer",
    ".venv",
}
CODE = {"hullres", "hullres_api", "hullres_gui", "propforge", "demos", "examples", "animations", "benchmarks"}
ROOT_FILES = {
    "Adriti_Maritime_Studio.exe",
    "Launch_Client_Demo.bat",
    "README.md",
    "pyproject.toml",
    ".python-version",
    "uv.lock",
    "config.yaml",
    "run_hull_resistance.py",
    "START_HERE.md",
}
DOCUMENTS = {
    "PROPELLER_VALIDATION.md",
    "P4119_BEM.md",
    "P4119_PHYSICS.md",
    "P4119_LIGHT_LOAD_INVESTIGATION.md",
    "OPENWATER_SHAFT_AND_KA470_STUDY.md",
    "ASYMPTOTIC_GCI_AND_STEPPED_SHAFT_STUDY.md",
    "CONTROL_VOLUME.md",
    "control-volume.json",
    "NOZZLE_19A.md",
    "GRID_STUDY.md",
    "STRUCTURED_VALIDATION.md",
    "ENGINEERING_EVIDENCE.md",
    "fluent-26.1-smoke.json",
    "IMPLEMENTATION.md",
    "device-261.json",
    "RECOVERY.md",
    "OPTIMISATION.md",
    "QUALIFICATION.md",
}


def collect(mode):
    features = ROOT / "hullres_desktop/src/features.json"
    include_studies = json.loads(features.read_bytes()).get("validationWorkspace") is True
    yield features
    for name in sorted(ROOT_FILES):
        yield ROOT / name
    if include_studies:
        for name in (
            "control_volume",
            "device_check",
            "qualify_studio",
            "propeller_check",
            "tet_check",
            "tet_layers",
            "refine_mesh",
            "structured_blade",
            "duct_mesh",
            "p4119_panel_study",
            "p4119_surface_audit",
        ):
            yield ROOT / "tools" / (name + ".py")
    for item in sorted(DOCUMENTS if include_studies else {"RECOVERY.md", "OPTIMISATION.md"}):
        yield ROOT / "docs" / item
    folders = [ROOT / name for name in sorted(CODE if include_studies else CODE - {"benchmarks"})]
    folders.extend([ROOT / "runs" / name for name in sorted(DEMO_RUNS)])
    folders.extend(ROOT / "tools" / name for name in ("bin", "vendor_wheels", "prereqs"))
    folders.append(ROOT / "hullres_desktop" / "dist")
    if mode == "offline":
        folders.extend([ROOT / "wheels", ROOT / "tools" / "python"])
    for folder in folders:
        for base, dirs, files in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if d not in EXCLUDE and not d.startswith("."))
            for name in sorted(files):
                path = Path(base, name)
                if not include_studies and path.relative_to(ROOT).as_posix() in {
                    "hullres/qualification.py",
                    "hullres/validation_suite.py",
                    "hullres/device_check.py",
                    "hullres/blade/control_volume.py",
                    "hullres/blade/benchmark_evidence.py",
                }:
                    continue
                if path.suffix.lower() in {".log", ".trn", ".pyc", ".tmp"} or name.startswith(
                    ("~$", "cleanup-fluent")
                ):
                    continue
                if not include_studies and path.is_relative_to(ROOT / "runs"):
                    # Old portals, master reports and ZIPs include the benchmark chapter.
                    if (
                        "exported_reports" in path.parts
                        or name.startswith(("unified_ship_propulsor_report.", "unified_project_report."))
                        or name.endswith("_all_reports_export.zip")
                    ):
                        continue
                if mode == "online" and path.suffix.lower() == ".h5":
                    continue
                if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
                    raise ValueError(f"External link in release: {path}")
                yield path


def verify_evidence(root):
    """Catch absent, stale or mismatched validation reports before publishing a build."""
    base = root / "benchmarks"
    summary = base / "validation_summary.json"
    dossiers = [summary, base / "validation_report.pdf", base / "validation_report.html"]
    current = json.loads(summary.read_text(encoding="utf-8"))["assessment"]["benchmarks"]
    candidates = {p for p in (base / "verification").glob("*/run-*.json")}
    verified = set()
    manifest = base / "verification" / "ka470" / "duct-study.json"
    if manifest.is_file():
        candidates.add(manifest.parent / "sensitivity" / "k-transition.json")
        if not {"DTMB_P4119", "MARIN_KA470_19A"}.issubset({case.get("code") for case in current}):
            raise ValueError("Missing propeller evidence")
    for case in current:
        expected = {}
        if case.get("code") == "DTMB_P4119" and len(case.get("comparisons", [])) >= 6:
            expected["refinement"] = 9
        if manifest.is_file():
            if case.get("code") == "DTMB_P4119":
                expected.update(refinement=9, structured_refinement=3, extended_refinement=3)
                if (base / "verification" / "p4119" / "run-17.json").is_file():
                    expected.update(openwater_shaft_refinement=3, openwater_shaft_extended_refinement=3)
                if (base / "verification" / "p4119" / "run-23.json").is_file():
                    expected.update(
                        ittc_stepped_shaft_refinement=3,
                        ittc_stepped_shaft_extended_refinement=3,
                    )
            if case.get("code") == "MARIN_KA470_19A":
                expected.update(refinement=5, structured_refinement=5)
                if (base / "verification" / "ka470" / "run-17.json").is_file():
                    expected.update(extended_duct_refinement=5)
                if (base / "verification" / "ka470" / "run-20.json").is_file():
                    expected.update(
                        asymptotic_duct_refinement=5,
                        asymptotic_extended_duct_refinement=5,
                    )
        for field, count in expected.items():
            study = case.get(field, {})
            by_source = {check["source"]: check for check in case["comparisons"] if "checkpoint" in check}
            levels = study.get("levels", [])
            if (
                len(levels) != 3
                or len({g["source"] for g in levels}) != 3
                or len(study.get("rows", [])) != count
            ):
                raise ValueError(f"Incomplete or unmatched three-grid verification in {field}.")
            for n, g in enumerate(levels):
                record = by_source.get(g["source"])
                if not record or record["mesh_cells"] != g["cells"]:
                    raise ValueError("Mismatched grid level and field")
                for row in study["rows"]:
                    metric = row["metric"]
                    key = "eta" if metric == "eta_BP" else metric
                    if row["values"][n] != record["monitor_summary"][f"{row['j']:.3f}"]["coefficients"][key]:
                        raise ValueError("Report differs from the corresponding load history")
        for check in case.get("comparisons", []):
            if not check["label"].startswith("Rerun ") and check["label"] != "Fine grid · 0.43":
                continue
            path = root / check["source"]
            if path not in candidates or path in verified:
                raise ValueError(f"Invalid verification path for {check['label']}")
            hashes = json.loads(path.with_suffix(".walls").read_text(encoding="utf-8"))
            if (
                hashes != check.get("checkpoint")
                or hashes["history_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
            ):
                raise ValueError(f"Unmatched checkpoint for {path.name}")
            if "segment_sha256" in hashes:
                for suffix, expected_hash in (
                    ("first", hashes["earlier_points"]["0.833"]["history_sha256"]),
                    ("last", hashes["segment_sha256"]),
                ):
                    segment = path.parent / "segments" / f"{path.stem}-{suffix}.json"
                    if (
                        not segment.is_file()
                        or hashlib.sha256(segment.read_bytes()).hexdigest() != expected_hash
                    ):
                        raise ValueError(f"Unmatched independent solve in {path.name}")
            verified.add(path)
    if candidates != verified or not verified:
        raise ValueError("Incomplete verification dossier. Rebuild the validation suite before packaging.")
    sensitivity_inputs = []
    for path in (base / "verification").glob("*/sensitivity/*.json"):
        walls_path = path.with_suffix(".walls")
        field = json.loads(walls_path.read_bytes())
        if field["history_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Mismatched sensitivity field for {path.name}")
        sensitivity_inputs.extend([path, walls_path])
    inputs = list(verified) + [p.with_suffix(".walls") for p in verified] + sensitivity_inputs
    if manifest.is_file():
        inputs.append(manifest)
        inputs.extend((base / "verification").glob("*/segments/*.json"))
        bands = manifest.parent / "sensitivity" / "transition.bands"
        audit = json.loads(bands.read_bytes())
        state = json.loads((bands.parent / "k-transition.walls").read_bytes())
        if any(
            audit[key] != state[key]
            for key in ("grid_sha256", "history_sha256", "case_sha256", "data_sha256")
        ):
            raise ValueError("Nozzle load breakdown does not match the original field")
        inputs.append(bands)
        study = next(case for case in current if case["code"] == "DTMB_P4119")
        (heavy,) = [run["heavy_load_check"] for run in study["comparisons"] if "heavy_load_check" in run]
        extra = base / "verification" / "p4119" / "sensitivity" / "p-heavy-720.json"
        if heavy["checkpoint"] != json.loads(extra.with_suffix(".walls").read_bytes()):
            raise ValueError("Unmatched heavy load sensitivity")
        inputs.extend([extra, extra.with_suffix(".walls")])
    if min(p.stat().st_mtime_ns for p in dossiers) < max(p.stat().st_mtime_ns for p in inputs):
        raise ValueError("Regenerate the reports after updating benchmark evidence.")


def package(mode):
    verify_evidence(ROOT)
    version = json.loads((ROOT / "hullres_desktop/package.json").read_text())["version"]
    import sys

    sys.path.insert(0, str(ROOT))
    from hullres import __version__
    from hullres.device_check import compare_devices

    dossier = json.loads((ROOT / "benchmarks/validation_summary.json").read_bytes())
    if not __version__ == version == dossier["studio_version"]:
        raise ValueError("Rebuild the engineering dossier for the current version.")
    compare_devices(json.loads((ROOT / "docs/device-261.json").read_bytes()), 261)
    if mode == "offline":
        from hullres.device_check import CASE, verify_pair

        verify_pair(ROOT / CASE)
    name = f"MaritimeStudio-{version}-{mode}-preview"
    output = ROOT.parent / "Windows-builds"
    output.mkdir(exist_ok=True)
    dest = output / f"{name}.zip"
    temp = dest.with_suffix(".zip.partial")
    files = list(collect(mode))
    h5 = sum(p.suffix == ".h5" for p in files)
    if mode == "offline" and (h5 != 50 or len(list((ROOT / "wheels").glob("*.whl"))) < 180):
        raise ValueError("Offline demo archive or package collection incomplete.")
    ui = ROOT / "hullres_desktop/dist/index.html"
    for ref in re.findall(r'(?:href|src)="/([^"]+)"', ui.read_text()):
        if ui.parent / ref not in files:
            raise ValueError(f"Missing web asset {ref}")
    if (ROOT / "Adriti_Maritime_Studio.exe").stat().st_mtime < ui.stat().st_mtime:
        raise ValueError("Rebuild the desktop executable after the web bundle.")
    # Prevent packaging an old web build with a different workspace configuration.
    features = ROOT / "hullres_desktop/src/features.json"
    if not json.loads(features.read_bytes())["validationWorkspace"]:
        if ui.stat().st_mtime_ns < features.stat().st_mtime_ns:
            raise ValueError("Rebuild the project-only desktop after the feature change.")
        js = [p for p in files if p.is_relative_to(ui.parent) and p.suffix == ".js"]
        bundle = "\n".join(p.read_text(encoding="utf-8") for p in js)
        if "/api/project/load_demo" not in bundle or any(
            token in bundle
            for token in (
                "/studio/validation",
                "/studio/qualification",
                "Release qualification",
                "Original benchmarks",
                "/api/project/load_benchmark",
            )
        ):
            raise ValueError("Rebuild the web bundle without the internal workspace.")
        if any(p.is_relative_to(ROOT / "benchmarks") or "04_CFD_vs_EFD" in p.name for p in files):
            raise ValueError("Internal evidence leaked into the project-only archive.")
    started = time.monotonic()
    with zipfile.ZipFile(temp, "w", allowZip64=True, compresslevel=2) as z:
        for p in files:
            z.write(
                p,
                "MaritimeStudio/" + p.relative_to(ROOT).as_posix(),
                compress_type=zipfile.ZIP_STORED if p.suffix.lower() in BINARY else zipfile.ZIP_DEFLATED,
            )
    with zipfile.ZipFile(temp) as z:
        fail = z.testzip()
        if fail or len(files) != len(set(z.namelist())):
            raise ValueError(f"Verification failure {fail}")
    with temp.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    os.replace(temp, dest)
    dest.with_suffix(".sha256").write_text(checksum + "  " + dest.name + "\n", encoding="ascii")
    result = dict(
        archive=dest.name,
        files=len(files),
        h5=h5,
        bytes=dest.stat().st_size,
        sha256=checksum,
        crc_verified=True,
        elapsed_s=round(time.monotonic() - started, 2),
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["online", "offline", "both"], default="both", nargs="?")
    args = parser.parse_args()
    for mode in ["online", "offline"] if args.mode == "both" else [args.mode]:
        package(mode)
