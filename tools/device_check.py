"""With --live, compare a CPU and GPU restart. Neither alters the source fields."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hullres.ansys_compat import (
    launch_fluent_compatible,
    parse_version_spec,
    require_native_fluent,
)
from hullres.device_check import (
    CASE,
    HASHES,
    START,
    STEPS,
    compare_devices,
    verify_pair,
)


def measure(inst, directory, gpu):
    import ansys.fluent.core as fluent

    from hullres.solver_pyfluent import _first_number, cell_count

    dev = "gpu" if gpu else "cpu"
    stem = directory / "openwater_final"
    directory.mkdir()
    for ext in (".cas.h5", ".dat.h5"):
        shutil.copyfile((ROOT / CASE).with_suffix(ext), stem.with_suffix(ext))
    verify_pair(stem)
    options = dict(gpu=True) if gpu else {}
    session = launch_fluent_compatible(
        fluent,
        requested_version=inst.spec.dotted,
        mode="solver",
        precision="double",
        processor_count=1,
        ui_mode="no_gui",
        cleanup_on_exit=True,
        cwd=str(directory),
        start_timeout=150,
        **options,
    )
    try:
        settings = session.settings
        version = str(session.get_fluent_version())
        if parse_version_spec(version).code != inst.spec.code:
            raise ValueError("Fluent launched a different version")
        transcript = []
        session.transcript.register_callback(transcript.append, keep_new_lines=True)
        settings.file.read_case_data(file_name=str(stem.with_suffix(".cas.h5")))
        cells = cell_count(session, {}, print)

        def loads(iteration):
            reports = settings.solution.report_definitions

            def value(name):
                return float(_first_number(reports.compute(report_defs=[name])))

            return dict(iteration=iteration, thrust_N=value("thrust_prop"), torque_Nm=value("torque_prop"))

        samples = [loads(START)]
        for it in range(START + 1, START + STEPS + 1):
            start = len(transcript)
            settings.solution.run_calculation.iterate(iter_count=1)
            samples.append(loads(it))
            if not re.search(rf"(?m)^\s*{it}\s+[-+.0-9]+[eE][+-]\d+\s+", "".join(transcript[start:])):
                raise ValueError(f"Could not verify iteration {it} on {dev}")
            print("SAMPLE", dev, samples[-1], flush=True)
        stream = "".join(transcript)
        gpu_banner = bool(
            re.search(
                r"(?i)NVIDIA\s+(?:GeForce|RTX|Tesla|Quadro|A\d|L\d|H\d)|GPU\s+Solver\s+(?:enabled|activated)",
                stream,
            )
        )
        if gpu_banner != gpu:
            raise RuntimeError("Requested device could not be confirmed in the Fluent transcript")
        return dict(
            version=version,
            cells=cells,
            device=dev,
            ranks=1,
            samples=samples,
            verified_device=True,
            sha256=HASHES,
        )
    finally:
        session.exit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=["26.1", "27.1"], required=True)
    parser.add_argument("--live", action="store_true", help="Acquire a Fluent license and run twice")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    code = parse_version_spec(args.version).code
    if not args.live:
        if not args.output:
            parser.error("Supply an existing --output record for offline verification")
        record = json.loads(args.output.read_bytes())
    else:
        if not args.output or args.output.exists():
            parser.error("Use a new --output JSON path")
        inst = require_native_fluent(args.version)
        verify_pair(ROOT / CASE)
        record = dict(
            code=code,
            precision="double",
            sha256=HASHES,
            runs=[],
            utc=datetime.now(timezone.utc).isoformat(),
            scope="Same checkpoint, five steps per device. Numerical repeatability only.",
        )
        with tempfile.TemporaryDirectory(prefix="studio-parity-", ignore_cleanup_errors=True) as work:
            for device in ("cpu", "gpu"):
                record["runs"].append(measure(inst, Path(work) / device, device == "gpu"))
        verify_pair(ROOT / CASE)
    result = compare_devices(record, code)
    if args.live:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8") as f:
            json.dump(dict(record, comparison=result), f, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
