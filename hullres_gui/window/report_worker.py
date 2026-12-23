"""Background report generation worker, queue file helper, and environment helpers."""

from __future__ import annotations

import contextlib
import io
import os
import sys
from pathlib import Path
from typing import List

os.environ.setdefault("QT_API", "pyside6")
from qtpy import QtCore  # noqa: E402
from qtpy.QtCore import Signal  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def build_reports(cfg: dict, work: Path, checks, want_pdf: bool, want_html: bool):
    """The PDF and the HTML report of a run folder: (pdf, html, messages)."""
    msgs, pdf, html_ = [], None, None

    def notes(buf: io.StringIO) -> List[str]:
        lines = [ln.rstrip() for ln in buf.getvalue().splitlines() if ln.strip()]
        if lines and sys.__stdout__ is not None:
            try:
                print("\n".join(lines), file=sys.__stdout__)
            except Exception:
                pass
        return lines

    if want_pdf:
        buf = io.StringIO()
        try:
            from hullres.report_pdf import build_report

            with contextlib.redirect_stdout(buf):
                pdf = build_report(cfg, work, checks=checks)
            done = f"PDF report written: {pdf}"
        except ImportError as exc:
            done = f"reportlab missing: {exc}"
        except Exception as exc:
            done = f"PDF report failed: {exc}"
        msgs += notes(buf) + [done]
    if want_html:
        buf = io.StringIO()
        try:
            from hullres.report_html import build_html_report

            with contextlib.redirect_stdout(buf):
                html_ = build_html_report(cfg, work, checks=checks)
            done = f"interactive HTML report written: {html_}"
        except Exception as exc:
            done = f"HTML report failed: {exc}"
        msgs += notes(buf) + [done]
    if bool((cfg.get("report") or {}).get("pptx", True)):
        buf = io.StringIO()
        try:
            from hullres.report_pptx import build_deck

            with contextlib.redirect_stdout(buf):
                deck = build_deck(cfg, work, checks=checks)
            done = f"PowerPoint deck written: {deck}"
        except ImportError as exc:
            done = f"python-pptx missing: {exc}"
        except Exception as exc:
            done = f"PowerPoint deck failed: {exc}"
        msgs += notes(buf) + [done]
    return pdf, html_, msgs


class ReportWorker(QtCore.QThread):
    """Builds the reports off the GUI thread; ``done(pdf, html, messages)`` on the GUI thread."""

    done = Signal(object, object, object)

    def __init__(self, cfg: dict, work: Path, checks, want_pdf: bool, want_html: bool, parent=None):
        super().__init__(parent)
        self._args = (cfg, work, checks, want_pdf, want_html)

    def run(self) -> None:  # noqa: D401
        from .. import app as _app_mod

        self.done.emit(*_app_mod.build_reports(*self._args))


def queue_file() -> Path:
    """The run queue of this user (HULLRES_QUEUE_FILE overrides the place, for scripted runs)."""
    env = os.environ.get("HULLRES_QUEUE_FILE")
    return Path(env) if env else Path.home() / ".hullres" / "run_queue.json"


def _ansys_available() -> bool:
    return any(k.startswith("AWP_ROOT") for k in os.environ) or bool(os.environ.get("PYFLUENT_FLUENT_ROOT"))
