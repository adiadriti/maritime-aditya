"""Read-only, matched-iteration validation of a single archived open-water case."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

CASE = Path("runs/naval_dtmb5415_demo/blade_design/rans_openwater/openwater_final")
HASHES = {
    "cas": "caaa504f26750848547d421b94c2042d3bc8b7eb511747d2b7e4ba918f93ac1e",
    "dat": "6b9ef5c84ac526c24c9c86df3ae64afe629b81b09c0bc0ae7833a985e801ce25",
}
START = 440
STEPS = 5
PARITY_LIMIT_PCT = 1.0


def verify_pair(stem):
    for key, expected in HASHES.items():
        with Path(stem).with_suffix(f".{key}.h5").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected open-water {key} file. Use the original 0.45 offline case.")


def compare_devices(record, code):
    """Recompute all comparisons. Do not trust status labels or precomputed errors."""
    if record["sha256"] != HASHES or record["code"] != code or record["precision"] != "double":
        raise ValueError("Unmatched model, release or precision")
    runs = record["runs"]
    if len(runs) != 2 or [r["device"] for r in runs] != ["cpu", "gpu"]:
        raise ValueError("One CPU run followed by one GPU run required")
    if runs[0]["version"] != runs[1]["version"] or runs[0]["cells"] != runs[1]["cells"]:
        raise ValueError("Different Fluent builds or meshes")
    from .ansys_compat import parse_version_spec

    version = parse_version_spec(runs[0]["version"])
    if version is None or version.code != code:
        raise ValueError("Unverified solver release")
    for run in runs:
        if (
            run["cells"] != 575_332
            or run["verified_device"] is not True
            or type(run["ranks"]) is not int
            or run["ranks"] != 1
            or run["sha256"] != HASHES
        ):
            raise ValueError("Unverified device, field or processor count")
        if [row["iteration"] for row in run["samples"]] != list(range(START, START + STEPS + 1)):
            raise ValueError("Incomplete iteration history")
    differences = []
    for cpu, gpu in zip(*(run["samples"] for run in runs), strict=True):
        row = dict(iteration=cpu["iteration"])
        for key in ("thrust_N", "torque_Nm"):
            a, b = cpu[key], gpu[key]
            if not all(type(v) in (float, int) and math.isfinite(v) and abs(v) > 1e-9 for v in (a, b)):
                raise ValueError("Invalid dimensional load")
            row[key] = 100 * abs((b - a) / a)
            if cpu["iteration"] == START and row[key] > 0.01:
                raise ValueError("Initial loads differ between devices")
        differences.append(row)
    worst = max(max(row["thrust_N"], row["torque_Nm"]) for row in differences[1:])
    return dict(
        differences_pct=differences,
        limit_pct=PARITY_LIMIT_PCT,
        worst_pct=worst,
        status="PASS" if worst <= PARITY_LIMIT_PCT else "FAIL",
    )
