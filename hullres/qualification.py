"""Recompute project-independent release checks without starting a solver.

Reference cases are fixed by study and operating condition. A new arbitrary file,
an old PASS label or the existence of a result cannot promote a release.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .device_check import compare_devices

PASS, FAIL, MISSING, REVIEW = "PASS", "FAIL", "MISSING", "REVIEW"
THRESHOLD = 5.0


def file_digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _measurement(case, j, metrics):
    if not case.get("checkpoint"):
        raise ValueError("Missing field verification")
    points = [pt for pt in case["points"] if float(pt["condition"].split("=")[1]) == j]
    if len(points) != len(metrics) or {pt["metric"] for pt in points} != set(metrics):
        raise ValueError("Missing or repeated load metric")
    monitor = case["monitor_summary"][f"{j:.3f}"]
    settled = (
        monitor["stable"] is True and 0 <= monitor["span_pct"] <= 1 and 0 <= monitor["residual_peak"] < 0.001
    )
    errors = []
    for pt in points:
        name = pt["metric"]
        value = monitor["coefficients"]["eta" if name == "eta_BP" else name]
        if (
            not math.isfinite(value)
            or value != pt["cfd"]
            or not math.isfinite(pt["reference"])
            or pt["reference"] <= 0
        ):
            raise ValueError("Invalid load evidence")
        errors.append((100 * abs(value / pt["reference"] - 1), name))
    return max(errors), settled


def operating_points(entry, study_key, *, duct=False):
    study = entry[study_key]
    by_source = {c["source"]: c for c in entry["comparisons"]}
    if len(study["levels"]) != 3 or len({r["source"] for r in study["levels"]}) != 3:
        raise ValueError("Three different meshes are required")
    if duct:
        names = ["KT_rotor", "KT_nozzle", "KT_total", "10KQ", "eta_BP"]
        j = 0.0
    else:
        names = ["KT", "10KQ", "eta_0"]
        j = 1.1
    if len(study["rows"]) != len(names) or {row["metric"] for row in study["rows"]} != set(names):
        raise ValueError("Missing study metrics")
    limits = []
    seen = set()
    for n, level in enumerate(study["levels"]):
        case = by_source[level["source"]]
        grid = case["checkpoint"]["grid_sha256"]
        if not grid or grid in seen or level["cells"] != case["mesh_cells"] or level["cells"] <= 0:
            raise ValueError("Grid identity mismatch")
        seen.add(grid)
        for row in study["rows"]:
            key = "eta" if row["metric"] == "eta_BP" else row["metric"]
            if row["j"] != j or row["values"][n] != case["monitor_summary"][f"{j:.3f}"]["coefficients"][key]:
                raise ValueError("Grid history mismatch")
        (err, key), settled = _measurement(case, j, names)
        limits.append((err, key, settled, level["label"]))
    return limits


def _item(checks, code, title, status, detail, action):
    checks.append(dict(id=code, title=title, status=status, detail=detail, action=action))


def simulation_checks(assessment):
    cases = {c["code"]: c for c in assessment["benchmarks"]}
    rows = []
    for code, title, study, duct in (
        ("DTMB_P4119", "P4119 · light load", "extended_refinement", False),
        ("MARIN_KA470_19A", "Ka 4-70 · bollard", "structured_refinement", True),
    ):
        try:
            case = cases[code]
            limits = operating_points(case, study, duct=duct)
            (err, metric, _, level) = max(limits)
            status = FAIL if err > THRESHOLD else PASS if all(v[2] for v in limits) else REVIEW
            detail = (
                f"Worst of three grids {err:.3f}% ({level.lower()} {metric}). Fine grid {limits[-1][0]:.3f}%."
            )
            _item(
                rows,
                code,
                title,
                status,
                detail,
                "Inspect pressure loading and matched inflow conditions."
                if status == FAIL
                else "Check numerical uncertainty separately."
                if status == PASS
                else "Review the load and residual monitors.",
            )
            required = case[study]["rows"]
            count = sum(
                r["iteration_screen"]
                and r["trend"] == "Monotone"
                and r["gci_pct"] is not None
                and math.isfinite(r["gci_pct"])
                and r["gci_pct"] >= 0
                for r in required
            )
            _item(
                rows,
                code + "-gci",
                ("19A" if duct else "P4119") + " · grid uncertainty",
                PASS if count == len(required) else REVIEW,
                f"Supported fine-grid indices for {count} of {len(required)} metrics.",
                "Review spacing ratios, observed order and iteration stability."
                if count < len(required)
                else "Include model and experimental uncertainty in the engineering review.",
            )
        except (IndexError, KeyError, TypeError, ValueError, ArithmeticError):
            _item(
                rows,
                code,
                title,
                MISSING,
                "Unmatched series or incomplete checkpoints.",
                "Restore the signed-off study histories and field records.",
            )
    try:
        p = cases["DTMB_P4119"]
        parent = p["structured_refinement"]["levels"][-1]["source"]
        original = next(c for c in p["comparisons"] if c["source"] == parent)
        controls = [
            _measurement(c, j, ["KT", "10KQ", "eta_0"])
            for c, j in [(original["heavy_load_check"], 0.5), (original, 0.833)]
        ]
        status = (
            FAIL
            if any(r[0][0] > THRESHOLD for r in controls)
            else PASS
            if all(r[1] for r in controls)
            else REVIEW
        )
        _item(
            rows,
            "controls",
            "P4119 · other loads",
            status,
            f"Peak errors at J = 0.500 and 0.833 are {controls[0][0][0]:.3f}% and {controls[1][0][0]:.3f}%.",
            "Keep the extended heavy-load and independent design-point histories separate.",
        )
    except (StopIteration, KeyError, IndexError, TypeError, ValueError, ArithmeticError):
        _item(
            rows,
            "controls",
            "P4119 · other loads",
            MISSING,
            "Independent controls unavailable.",
            "Restore runs 08 and the 720-iteration extension.",
        )
    try:
        data = cases["WIGLEY_FN0267"]["points"]
        if (
            len(data) != 3
            or {pt["metric"] for pt in data} != {"C_T", "C_F", "C_R"}
            or any(
                not math.isfinite(pt["cfd"]) or not math.isfinite(pt["reference"]) or pt["reference"] <= 0
                for pt in data
            )
        ):
            raise ValueError()
        worst = max(abs(pt["cfd"] / pt["reference"] - 1) * 100 for pt in data)
        _item(
            rows,
            "wigley",
            "Wigley · resistance",
            PASS if worst <= THRESHOLD else FAIL,
            f"Maximum archived resistance coefficient error {worst:.3f}% at Fn = 0.267.",
            "Wave shape is outside this check.",
        )
    except (KeyError, TypeError, ValueError):
        _item(
            rows,
            "wigley",
            "Wigley · resistance",
            MISSING,
            "Incomplete resistance evidence.",
            "Rebuild the benchmark dossier.",
        )
    return rows


def _trial(root, sha):
    """Separate clean-machine installation receipt, bound to this binary."""
    path = root / "docs" / "clean-machine.json"
    data = json.loads(path.read_bytes())
    if not sha or data["exe_sha256"] != sha or data["version"] != __version__ or not data["operator"].strip():
        raise ValueError("Different build or missing operator")
    return all(
        data[key] is True
        for key in ("fresh_machine", "empty_cache", "offline", "demo_open", "csv_export", "restart")
    )


def publisher(path):
    """Return the thumbprint of a trusted timestamped signer, or None."""
    if os.name != "nt" or not path.is_file():
        return None
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = (
        "$s=Get-AuthenticodeSignature -LiteralPath $env:STUDIO_CHECK_FILE; "
        "if($s.Status -eq 'Valid' -and $s.TimeStamperCertificate){$s.SignerCertificate.Thumbprint}"
    )
    try:
        result = subprocess.run(
            [str(shell), "-NoProfile", "-NonInteractive", "-Command", script],
            env={**os.environ, "STUDIO_CHECK_FILE": str(path.resolve())},
            capture_output=True,
            timeout=12,
            creationflags=subprocess.CREATE_NO_WINDOW,
            check=True,
        )
        value = result.stdout.decode("ascii").strip().upper()
        return value if len(value) == 40 and all(c in "0123456789ABCDEF" for c in value) else None
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def _endpoint_sensitivity(assessment):
    """Compare trailing windows while preserving each fixed endpoint."""
    diagnostics = []
    for case in assessment.get("benchmarks", []):
        code = case.get("code")
        if code not in ("DTMB_P4119", "MARIN_KA470_19A"):
            continue
        blade = code == "DTMB_P4119"
        family = "extended_refinement" if blade else "structured_refinement"
        try:
            study = case[family]
            operating_points(case, family, duct=not blade)
            batch = []
            for row in study["rows"]:
                for index, level in enumerate(study["levels"]):
                    series = row["sensitivity"][index]["rolling_four"]["windows"]
                    if len(series) != 9 or any(w["last"] - w["first"] != 60 for w in series):
                        raise ValueError("Incomplete averaging windows")
                    errors = [w["error_pct"] for w in series]
                    if not all(math.isfinite(e) for e in errors) or not math.isclose(
                        series[-1]["value"], row["values"][index], rel_tol=1e-10, abs_tol=1e-13
                    ):
                        raise ValueError("Window and verification evidence disagree")
                    batch.append(
                        dict(
                            code=code,
                            grid=level["label"],
                            metric=row["metric"],
                            min_pct=min(errors),
                            max_pct=max(errors),
                            final_pct=errors[-1],
                            inside=sum(abs(e) <= THRESHOLD for e in errors),
                            first=series[0]["last"],
                            last=series[-1]["last"],
                        )
                    )
            diagnostics.extend(batch)
        except (ArithmeticError, LookupError, TypeError, ValueError):
            continue
    return diagnostics


def _sensitivity_markdown(rows):
    lines = [
        "## Sensitivity to the averaging endpoint",
        "",
        "Each row compares nine overlapping four-sample averages from the final twelve readings. "
        "The signed error uses the reference for that metric. Only the designated final four readings "
        "determine the score. These windows are correlated and provide no confidence interval.",
        "",
    ]
    if len(rows) != 24:
        return lines + ["Complete matched histories unavailable.", ""]
    lines += [
        "| Case | Grid | Metric | Final error | Error range | Inside 5% |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in rows:
        case = "P4119" if r["code"] == "DTMB_P4119" else "Ka 4-70"
        lines.append(
            f"| {case} | {r['grid']} | {r['metric']} | {r['final_pct']:+.3f}% | "
            f"{r['min_pct']:+.3f}% to {r['max_pct']:+.3f}% | {r['inside']}/9 |"
        )
    lines.append("")
    for r in rows:
        if 0 < r["inside"] < 9:
            lines.append(
                f"- {r['code']} · {r['grid']} {r['metric']} crossed the 5% boundary "
                f"between endpoints {r['first']} and {r['last']}. "
                "Check a longer independent continuation before relying on the margin."
            )
    return lines + [""]


def assess(root):
    from .ansys_compat import discover_ansys_installations, pyfluent_supported_codes
    from .validation_suite import validation_results

    root = Path(root)
    try:
        assessment = validation_results(root)
        checks = simulation_checks(assessment)
    except (ValueError, KeyError, TypeError, ArithmeticError, OSError):
        assessment = {}
        checks = [
            dict(
                id="benchmarks",
                title="Hydrodynamic verification",
                status=MISSING,
                detail="Benchmark data could not be verified.",
                action="Rebuild the dossier from the original histories.",
            )
        ]
    installs = {v.spec.code for v in discover_ansys_installations() if v.fluent_ok}
    schemas = set(pyfluent_supported_codes())
    for code, label in [(261, "2026 R1"), (271, "2027 R1")]:
        native = code in installs and code in schemas
        summary = (
            ("Executable found" if code in installs else "No executable")
            + " · "
            + ("PyFluent schema found" if code in schemas else "no native schema")
        )
        path = root / "docs" / f"device-{code}.json"
        try:
            r = compare_devices(json.loads(path.read_bytes()), code)
            detail = f"{summary}. Peak CPU/GPU difference {r['worst_pct']:.4f}% over five steps."
            status = r["status"] if native or r["status"] == FAIL else MISSING
        except (OSError, KeyError, TypeError, IndexError, ArithmeticError, ValueError):
            status, detail = MISSING, summary + ". No verified paired test."
        _item(
            checks,
            f"fluent-{code}",
            "Fluent " + label,
            status,
            detail,
            "Verify both devices on the target workstation using the same checkpoint."
            if status != PASS
            else "This short restart tests device consistency only.",
        )
    binary = root / "Adriti_Maritime_Studio.exe"
    sha = file_digest(binary) if binary.is_file() else None
    try:
        clean = PASS if _trial(root, sha) else FAIL
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        clean = MISSING
    _item(
        checks,
        "clean",
        "Clean Windows installation",
        clean,
        "Recorded on a separate machine."
        if clean == PASS
        else "A same-workstation test cannot qualify a clean machine.",
        "Record installation, offline demo, CSV export and restart on a separate Windows image.",
    )
    signer = publisher(binary)
    _item(
        checks,
        "publisher",
        "Application signature",
        PASS if signer else MISSING,
        f"Valid timestamped signature from {signer}."
        if signer
        else "No trusted timestamped application signature verified.",
        "Check the matching installer and payload separately before distribution.",
    )
    status = "READY" if checks and all(row["status"] == PASS for row in checks) else "HOLD"
    utc = datetime.now(timezone.utc).isoformat()
    lines = [
        f"# Adriti Maritime Studio {__version__} · {status}",
        "",
        f"Checked {utc}",
        f"Executable SHA-256 `{sha or 'unavailable'}`",
        "",
        "The load-error target is 5% per metric. The short device check uses a separate 1% tolerance. Neither establishes prediction uncertainty.",
        "",
        "| Check | Result | Evidence | Engineering action |",
        "|---|---|---|---|",
    ]
    lines.extend(
        "| " + " | ".join(c[k] for k in ("title", "status", "detail", "action")) + " |" for c in checks
    )
    from .blade.control_volume import control_volume_markdown

    sensitivity = _endpoint_sensitivity(assessment)
    lines += ["", *_sensitivity_markdown(sensitivity), control_volume_markdown(root)]
    lines += [
        "",
        "## Traceability",
        "",
        "See benchmarks/validation_summary.json for signed errors, sampling windows, checkpoint hashes, mesh identifiers and grid-index limitations.",
    ]
    for path in sorted((root / "benchmarks" / "verification").glob("*/run-*.walls")):
        try:
            proof = json.loads(path.read_bytes())
            if (
                path.with_suffix(".json").is_file()
                and file_digest(path.with_suffix(".json")) == proof["history_sha256"]
            ):
                lines.append(
                    f"- {path.parent.name}/{path.stem} · iteration {proof['solver_iteration']} · mesh `{proof['grid_sha256']}` · history `{proof['history_sha256']}`"
                )
        except (ValueError, KeyError, TypeError, OSError):
            continue
    for code in (261, 271):
        path = root / "docs" / f"device-{code}.json"
        if path.is_file():
            lines.append(f"- {path.name} · SHA-256 `{file_digest(path)}`")
    for name in ("validation_summary.json", "validation_report.pdf"):
        path = root / "benchmarks" / name
        if path.is_file():
            lines.append(f"- {name} · SHA-256 `{file_digest(path)}`")
    return dict(
        status=status,
        version=__version__,
        checks=checks,
        report="\n".join(lines) + "\n",
        utc=utc,
        exe_sha256=sha,
        endpoint_sensitivity=sensitivity,
    )
