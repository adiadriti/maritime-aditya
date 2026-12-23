"""Verify or independently recompute the structured P4119 momentum diagnostics offline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from hullres.blade.control_volume import build_archive, control_volume_markdown, load_archive

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--saved", type=Path, help="Directory containing p-structured-{coarse,medium,fine}/transport files"
    )
    parser.add_argument("--output", type=Path, help="Write new JSON from --saved to an unused path")
    args = parser.parse_args()
    if args.output and not args.saved:
        parser.error("--output needs --saved")
    current = load_archive(ROOT)
    if args.saved:
        result = build_archive(ROOT, args.saved)
        for new, old in zip(result["levels"], current["levels"], strict=True):
            for key, value in old["sums"].items():
                if not np.isclose(new["sums"][key], value, atol=1e-9, rtol=1e-10):
                    raise ValueError(f"Unexpected difference in {key} on {new['level']} grid")
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("All three original field pairs reproduce the archived surface sums.")
    print(control_volume_markdown(ROOT))


if __name__ == "__main__":
    # Redirected Windows stdout can inherit a legacy code page.
    sys.stdout.reconfigure(encoding="utf-8")
    main()
