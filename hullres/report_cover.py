"""
report_cover.py — what the cover of the PDF and the HTML report says about the document.

Both reports read the same keys of the ``report:`` section, so they always agree:

    title           the document title (default: "Still-water resistance — <project>")
    client          who the report is for
    project_number  the job / document number
    revision        the issue of the document ("A", "0", "Rev 2")
    author          the company (or person) that prepared it
    checked_by      who checked it
    approved_by     who approved it
    date            the date printed on the cover (default: today)
    client_logo     a PNG or JPEG drawn on the cover (the client's mark)

Empty entries are left out: a report without a project number has no such line.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

FIELDS = (
    ("title", "Title"), ("client", "Client"), ("project_number", "Project number"), ("revision", "Revision"),
    ("author", "Prepared by"), ("checked_by", "Checked by"), ("approved_by", "Approved by"), ("date", "Date"), ("client_logo", "Client logo"),
)
LOGO_TYPES = (".png", ".jpg", ".jpeg")


def _text(v) -> str:
    return "" if v is None else str(v).strip()


def logo_path(cfg: dict, base: Optional[str | Path] = None) -> Optional[Path]:
    """The client logo file when it is set, exists and is a picture the reports can draw."""
    raw = _text((cfg.get("report") or {}).get("client_logo"))
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute() and base is not None and (Path(base) / p).is_file():
        p = Path(base) / p
    return p if p.is_file() and p.suffix.lower() in LOGO_TYPES else None


def resolve_figure_path(path, work: Optional[str | Path] = None) -> Optional[Path]:
    """Resolve a recorded figure path portably: direct path first, then relative to ``work``'s stage subfolders
    (``post``, ``post/views``, ``post/propulsion``, ``hydro``, ``sweep``, ``refine``, ``sequence``) when a run folder
    has been moved or shared across machines."""
    if not path:
        return None
    try:
        p = Path(str(path))
    except Exception:
        return None
    try:
        if p.is_file():
            return p
    except OSError:
        pass
    if work is None:
        return None
    w = Path(work)
    cands: List[Path] = []
    if not p.is_absolute():
        cands.append(w / p)
    name = p.name
    if name:
        parent_name = p.parent.name if p.parent != p else ""
        if parent_name and parent_name not in (".", ""):
            cands.extend([w / parent_name / name, w / "post" / parent_name / name])
        cands.extend([
            w / "post" / name,
            w / "post" / "views" / name,
            w / "post" / "propulsion" / name,
            w / "hydro" / name,
            w / "sweep" / name,
            w / "refine" / name,
            w / "sequence" / name,
            w / name,
        ])
    for cand in cands:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def cover_details(cfg: dict, base: Optional[str | Path] = None) -> Dict[str, Any]:
    """The cover of both reports: the texts, the logo and the rows of the document table."""
    r = cfg.get("report") or {}
    project = cfg.get("project_name", "hull")
    d: Dict[str, Any] = {
        "title": _text(r.get("title")) or f"Still-water resistance — {project}",
        "client": _text(r.get("client")),
        "project_number": _text(r.get("project_number")),
        "revision": _text(r.get("revision")),
        "author": _text(r.get("author")) or "Adriti Techno Engineering",
        "checked_by": _text(r.get("checked_by")),
        "approved_by": _text(r.get("approved_by")),
        "date": _text(r.get("date")) or time.strftime("%d %B %Y"),
        "logo": logo_path(cfg, base),
    }
    # the line under the title: who it is for, its number and issue, the date
    d["subline"] = " · ".join(t for t in (d["client"], d["project_number"], (f"Revision {d['revision']}" if d["revision"] else ""), d["date"]) if t)
    rows: List[List[str]] = []
    for key, label in (("client", "Client"), ("project_number", "Project number"), ("revision", "Revision"), ("date", "Date"),
                       ("author", "Prepared by"), ("checked_by", "Checked by"), ("approved_by", "Approved by")):
        if d[key]:
            rows.append([label, d[key]])
    if cfg.get("propeller") is not None:                  # what the run computed
        from .tank import run_kind_words

        rows.append(["The run computes", run_kind_words(cfg)])
    d["rows"] = rows
    return d
