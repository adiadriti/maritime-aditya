"""Opt-in live smoke. Occupies one Fluent CPU license, reads a copied case, never saves a new solution."""

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def validate_transcript(text, version, utc):
    # The RP variable number-of-iterations is the requested batch size.
    # Only the actual solution history establishes how far this case advanced.
    lines = text.splitlines()
    headers = [i for i, v in enumerate(lines) if "iter" in v and "continuity" in v and "time/iter" in v]
    if not headers:
        raise ValueError("No Fluent residual history")
    records = [
        line.strip()
        for line in lines[headers[-1] + 1 :]
        if re.match(r"^\s*\d+\s+[-+0-9.]+[eE][+-]\d+", line) and re.search(r"\d+:\d+:\d+\s+\d+\s*$", line)
    ]
    if len(records) != 2:
        raise ValueError("Expected the starting and final residuals")
    before, after = [int(r.split()[0]) for r in records]
    if after != before + 1 or int(records[-1].split()[-1]) != 0:
        raise ValueError("Expected one completed iteration")
    return dict(
        version=version,
        case="naval_dtmb5415_demo/openwater_final",
        processors=1,
        before=before,
        after=after,
        utc=utc,
        history=[lines[headers[-1]].strip(), *records],
        scope="Native launch, read archived case/data and iterate. No accuracy claim.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import ansys.fluent.core as pyfluent

    from hullres.ansys_compat import (
        launch_fluent_compatible,
        parse_version_spec,
        require_native_fluent,
    )

    installation = require_native_fluent(args.version)
    if installation.spec.code != parse_version_spec(args.version).code:
        raise RuntimeError("Only the requested native release can be used in verification")
    src = ROOT / "runs/naval_dtmb5415_demo/blade_design/rans_openwater"
    with tempfile.TemporaryDirectory(prefix="maritime-smoke-", ignore_cleanup_errors=True) as temp:
        for ext in ("cas", "dat"):
            shutil.copy2(src / f"openwater_final.{ext}.h5", temp)
        print("Starting", installation.spec.fluent_label, "in an isolated directory")
        solver = launch_fluent_compatible(
            pyfluent,
            requested_version=args.version,
            mode="solver",
            precision="double",
            processor_count=1,
            ui_mode="no_gui",
            cwd=temp,
            start_timeout=90,
            cleanup_on_exit=True,
        )
        try:
            version = str(solver.get_fluent_version())
            print("Connected", version)
            if parse_version_spec(version).code != installation.spec.code:
                raise RuntimeError("Unexpected running version")
            solver.settings.file.read_case_data(file_name=str(Path(temp) / "openwater_final.cas.h5"))
            history = []
            solver.transcript.register_callback(history.append, keep_new_lines=True)
            solver.settings.solution.run_calculation.iterate(iter_count=1)
            for retry in range(51):
                try:
                    result = validate_transcript(
                        "".join(history), version, datetime.now(timezone.utc).isoformat()
                    )
                    break
                except ValueError:
                    if retry == 50:
                        raise
                    time.sleep(0.1)
        finally:
            solver.exit()
        print(json.dumps(result))
        if args.output:
            args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
