"""Recompute the engineering and workstation release decision without acquiring a solver license."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hullres.qualification import assess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Write the complete traceable Markdown report.")
    parser.add_argument(
        "--check", action="store_true", help="Return exit code 1 for HOLD, including missing evidence."
    )
    args = parser.parse_args()
    result = assess(ROOT)
    print(f"Maritime Studio {result['version']} | {result['status']}")
    for c in result["checks"]:
        print(f"{c['status']:7}  {c['title']}  {c['detail']}")
    if args.report:
        args.report.write_text(result["report"], encoding="utf-8")
    return int(args.check and result["status"] != "READY")


if __name__ == "__main__":
    sys.exit(main())
