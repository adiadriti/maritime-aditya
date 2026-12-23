"""Distribution features shared with the compiled desktop. Rebuild after changing features.json."""
from __future__ import annotations

import json
from pathlib import Path


def _workspace_enabled() -> bool:
    path = Path(__file__).resolve().parents[1] / "hullres_desktop" / "src" / "features.json"
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("validationWorkspace") is True


VALIDATION_WORKSPACE = _workspace_enabled()

# Older reports can contain attached benchmark chapters. Preserve them when
# generating project-only reports, and never advertise a stale portal.
UNIFIED_STEM = "unified_ship_propulsor_report" if VALIDATION_WORKSPACE else "unified_project_report"
PORTAL_FILE = "00_Reports_Portal_Index.html" if VALIDATION_WORKSPACE else "00_Project_Reports.html"
EXPORT_DIR = "exported_reports" if VALIDATION_WORKSPACE else "project_reports"
