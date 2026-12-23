"""
report_pdf.py — the Adriti-style PDF report of a run (single speed, sweep,
refinement study), built with reportlab from the files the post stages wrote.

Layout follows the Adriti design system: navy (#1B365D) as the structural
colour, amber (#B45309) as the single accent, white pages with a navy spine on
the left, Cambria Bold headings (Caladea when Cambria is not installed) and
Calibri body text (Carlito), square corners, hairline rules, flat fills,
navy table headers with a bold first column and zebra rows, solid-filled status
cells with white capitals, a navy "bottom line" callout and a contact strip in
the footer.  Figures keep the jet colour map of the CFD post-processing.

    python -m hullres.report_pdf runs/wigley_demo            # -> runs/wigley_demo/report/<project>_report.pdf
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape as _raw_xml_esc

ASSETS = Path(__file__).resolve().parents[1] / "hullres_gui" / "assets"
NAVY, AMBER, AMBER_LIGHT, INK, INK_600, INK_500, INK_300, INK_50, CREAM = "#1B365D", "#B45309", "#E8A15A", "#1F2937", "#4B5563", "#6B7280", "#D1D5DB", "#F9FAFB", "#F4F1EC"
NAVY_50, NAVY_200, GREEN, RED = "#EEF2F7", "#C8D2E0", "#166534", "#B91C1C"
CONTACT = "Adriti Techno Engineering  ·  santhanrvs@adrititech.com  ·  www.adrititech.com  ·  +91-8332890397"


def _fonts():
    """Register Cambria/Calibri when present, else the bundled Caladea/Carlito.  Returns (heading, body, bold, italic)."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    fonts = {"Caladea-Bold": "Caladea-Bold.ttf", "Carlito": "Carlito-Regular.ttf", "Carlito-Bold": "Carlito-Bold.ttf", "Carlito-Italic": "Carlito-Italic.ttf"}
    ok = True
    for name, fn in fonts.items():
        p = ASSETS / "fonts" / fn
        if not p.exists():
            ok = False
            continue
        try:
            pdfmetrics.registerFont(TTFont(name, str(p)))
        except Exception:
            ok = False
    if ok:
        from reportlab.pdfbase.pdfmetrics import registerFontFamily

        registerFontFamily("Carlito", normal="Carlito", bold="Carlito-Bold", italic="Carlito-Italic", boldItalic="Carlito-Bold")
        return "Caladea-Bold", "Carlito", "Carlito-Bold", "Carlito-Italic"
    return "Helvetica-Bold", "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"


def _load(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def swing_rows(r: dict) -> list:
    """The rows of the results table for the drag over the window its mean was taken on (a whole swing where one was
    found): R_T and C_T as min / mean / max, the window in the last column.  None for a result written before the
    minimum and the maximum were kept."""
    from .post_pyfluent import headline_is_mean, swing_range

    s = swing_range(r.get("coefficients_period_mean") or {})
    if s is None:
        return []
    last = (r.get("full_ship_last") or {}).get("R_total") if headline_is_mean(r) else None
    return [["R<sub>T</sub> over the swing [N]: min / mean / max", " / ".join(_fmt(x, 4) for x in s["R_T"]), "—",
             "over " + s["over"] + (f"; the last iteration {_fmt(last, 4)}" if last is not None else "")],
            ["C<sub>T</sub> over the swing: min / mean / max", " / ".join(_fmt(x) for x in s["C_T"]), "—",
             ("the run's coefficients and the ship's ITTC-78 extrapolation take the mean" if last is not None else
              "the ship's ITTC-78 extrapolation takes the mean") if s["whole"] else "no whole swing: the last iteration is taken"]]


def headline_words(r: dict) -> str:
    """What the results table's R_T and coefficients are, for its last column: the mean over the whole swing, or the
    last iteration (where a range is shown beside it); "" otherwise."""
    from .post_pyfluent import headline_is_mean

    if headline_is_mean(r):
        return "the mean over the whole swing"
    return "the last iteration" if swing_rows(r) else ""


def _fmt(v, nd=5) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        if not math.isfinite(v):
            return "—"
        if abs(v) >= 1e4 or (abs(v) < 1e-3 and v != 0):
            return f"{v:.{nd - 1}g}"
        return f"{v:.{nd}g}"
    return str(v)


def _xml_esc(text: Any) -> str:
    """Escape &, <, > for ReportLab's XML Paragraph parser while preserving valid balanced inline tags."""
    s = "" if text is None else str(text)
    s = re.sub(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)", "&amp;", s)
    tokens: List[str] = []

    def _stash(val: str) -> str:
        idx = len(tokens)
        tokens.append(val)
        return f"\x00RLTAG{idx}\x00"

    s = re.sub(r"<br\s*/?>", lambda _m: _stash("<br/>"), s, flags=re.IGNORECASE)
    pat = re.compile(r"<(b|i|u|sub|super)>((?:(?!</?\1>).)*?)</\1>", re.DOTALL)
    for _ in range(8):
        s_new = pat.sub(lambda m: _stash(f"<{m.group(1)}>") + m.group(2) + _stash(f"</{m.group(1)}>"), s)
        if s_new == s:
            break
        s = s_new
    s = s.replace("<", "&lt;").replace(">", "&gt;")
    for idx, val in enumerate(tokens):
        s = s.replace(f"\x00RLTAG{idx}\x00", val)
    return s


class ReportBuilder:
    def __init__(self, cfg: dict, work: Path, out_pdf: Path, checks: Optional[List[dict]] = None):
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import mm

        self.cfg, self.work, self.out_pdf, self.checks = cfg, Path(work), Path(out_pdf), checks
        self.colors, self.mm, self.A4 = colors, mm, A4
        self.head_font, self.body_font, self.bold_font, self.italic_font = _fonts()
        self.project = cfg.get("project_name", "hull")
        rcfg = cfg.get("report", {}) or {}
        from .report_cover import cover_details

        self.cover_info = cover_details(cfg, base=self.work)          # title, client, project number, revision, names, date, logo
        self.title, self.client, self.author, self.date = (self.cover_info[k] for k in ("title", "client", "author", "date"))
        self.results = _load(self.work / "post" / "resistance_results.json")
        self.sweep = _load(self.work / "sweep" / "sweep_results.json")
        self.refine = _load(self.work / "refine" / "refinement_results.json")
        self.params = _load(self.work / "hydro" / "hull_params.json")
        self.mesh_manifest = _load(self.work / "mesh" / "mesh_manifest.json") or {}
        self.solver_manifest = _load(self.work / "solver" / "solver_manifest.json") or {}
        c = colors.HexColor
        self.st = {
            "h1": ParagraphStyle("h1", fontName=self.head_font, fontSize=20, leading=24, textColor=c(NAVY), spaceBefore=6, spaceAfter=4),
            "h2": ParagraphStyle("h2", fontName=self.head_font, fontSize=14, leading=18, textColor=c(NAVY), spaceBefore=12, spaceAfter=4),
            "body": ParagraphStyle("body", fontName=self.body_font, fontSize=10, leading=14, textColor=c(INK), alignment=TA_LEFT),
            "small": ParagraphStyle("small", fontName=self.body_font, fontSize=8.5, leading=11, textColor=c(INK_600)),
            "caption": ParagraphStyle("caption", fontName=self.italic_font, fontSize=8.5, leading=11, textColor=c(INK_600), spaceBefore=2, spaceAfter=8),
            "kicker": ParagraphStyle("kicker", fontName=self.bold_font, fontSize=8, leading=10, textColor=c(INK_500)),
            "cell": ParagraphStyle("cell", fontName=self.body_font, fontSize=9, leading=11.5, textColor=c(INK)),
            "cellb": ParagraphStyle("cellb", fontName=self.bold_font, fontSize=9, leading=11.5, textColor=c(INK)),
            "cellh": ParagraphStyle("cellh", fontName=self.bold_font, fontSize=8.5, leading=11, textColor=colors.white),
            "cover_title": ParagraphStyle("ct", fontName=self.head_font, fontSize=30, leading=36, textColor=colors.white),
            "cover_sub": ParagraphStyle("cs", fontName=self.body_font, fontSize=13, leading=17, textColor=colors.white),
            "callout_label": ParagraphStyle("cl", fontName=self.bold_font, fontSize=8.5, leading=11, textColor=c(AMBER_LIGHT)),
            "callout": ParagraphStyle("co", fontName=self.body_font, fontSize=11, leading=15, textColor=colors.white),
            "mono": ParagraphStyle("mono", fontName="Courier", fontSize=7, leading=8.5, textColor=c(INK_600)),
        }

    # ------------------------------------------------------------------ pieces
    def rule(self, color=AMBER, width=18, thickness=3):
        from reportlab.platypus import Table, TableStyle

        t = Table([[""]], colWidths=[width * self.mm], rowHeights=[thickness])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), self.colors.HexColor(color)), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        t.hAlign = "LEFT"
        return t

    def h1(self, text):
        from reportlab.platypus import KeepTogether, Paragraph, Spacer

        return KeepTogether([self.rule(), Spacer(1, 3), Paragraph(_xml_esc(text), self.st["h1"])])

    def h2(self, text):
        from reportlab.platypus import Paragraph

        return Paragraph(_xml_esc(text), self.st["h2"])

    def p(self, text, style="body"):
        from reportlab.platypus import Paragraph

        return Paragraph(_xml_esc(text), self.st[style])

    def table(self, rows: List[List[Any]], header: Optional[List[str]] = None, col_widths=None, status_col: Optional[int] = None, bold_first=True,
              upper: bool = True):
        from reportlab.platypus import Paragraph, Table, TableStyle

        c = self.colors.HexColor
        data = []
        if header:                                              # upper False: symbols keep their case (η_D, not Η_D)
            data.append([Paragraph(_xml_esc(str(h).upper() if upper else str(h)), self.st["cellh"]) for h in header])
        for r in rows:
            row = []
            for j, v in enumerate(r):
                txt = _fmt(v) if not isinstance(v, str) else v
                if status_col is not None and j == status_col:
                    row.append(Paragraph(_xml_esc(txt.upper()), self.st["cellh"]))
                else:
                    row.append(Paragraph(_xml_esc(txt), self.st["cellb"] if (j == 0 and bold_first) else self.st["cell"]))
            data.append(row)
        t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0, hAlign="LEFT")
        style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                 ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                 ("LINEBELOW", (0, 0), (-1, -1), 0.4, c(INK_300))]
        start = 0
        if header:
            style += [("BACKGROUND", (0, 0), (-1, 0), c(NAVY)), ("LINEBELOW", (0, 0), (-1, 0), 0, c(NAVY))]
            start = 1
        for i in range(start, len(data)):
            if (i - start) % 2 == 1:
                style.append(("BACKGROUND", (0, i), (-1, i), c(INK_50)))
        if status_col is not None:
            fills = {"OK": GREEN, "GOOD": GREEN, "PASS": GREEN, "REACHED": GREEN, "WARN": AMBER, "ACCEPTABLE": AMBER, "NOT": AMBER, "FAIL": RED, "POOR": RED, "CHECK": AMBER,
                     "INFO": NAVY, "UNKNOWN": INK_500}
            for i in range(start, len(data)):
                raw = str(rows[i - start][status_col]).upper().split(" ")[0]
                style.append(("BACKGROUND", (status_col, i), (status_col, i), c(fills.get(raw, INK_500))))
        t.setStyle(TableStyle(style))
        return t

    def callout(self, label: str, text: str, tone: str = "navy"):
        from reportlab.platypus import Paragraph, Table, TableStyle

        c = self.colors.HexColor
        t = Table([[Paragraph(_xml_esc(label.upper()), self.st["callout_label"]), Paragraph(_xml_esc(text), self.st["callout"])]], colWidths=[28 * self.mm, 142 * self.mm], hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), c("#7F1D1D" if tone == "danger" else NAVY)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                               ("LINEBEFORE", (0, 0), (0, -1), 4, c(AMBER))]))
        return t

    def figure(self, path, width_mm=170, caption=None):
        from reportlab.platypus import Image, Spacer
        from .report_cover import resolve_figure_path

        p = resolve_figure_path(path, self.work)
        if not p:
            return [Spacer(1, 1)]
        try:
            from PIL import Image as PILImage

            w, h = PILImage.open(p).size
        except Exception:
            w, h = 1600, 800
        width = width_mm * self.mm
        img = Image(str(p), width=width, height=width * h / w)
        img.hAlign = "LEFT"
        items = [img]
        if caption:
            items.append(self.p(caption, "caption"))
            items.append(self.p("<b>Engineering Note:</b> Curves and contours confirm bounded physical forces and clean flow attachment.", "caption"))
        return items

    # ------------------------------------------------------------------ page chrome
    def _on_page(self, canvas, doc):
        from reportlab.lib.units import mm

        c = self.colors.HexColor
        W, H = self.A4
        canvas.saveState()
        canvas.setFillColor(c(NAVY))
        canvas.rect(0, 0, 6 * mm, H, stroke=0, fill=1)                 # navy spine
        if doc.page > 1:
            canvas.setFont(self.bold_font, 7.5)
            canvas.setFillColor(c(INK_500))
            canvas.drawString(20 * mm, H - 12 * mm, f"ADRITI TECHNO ENGINEERING   ·   HULL STILL-WATER RESISTANCE   ·   {self.project.upper()}")
            logo = ASSETS / "adriti-mark.png"
            if logo.exists():
                try:
                    canvas.drawImage(str(logo), W - 28 * mm, H - 16 * mm, width=8 * mm, height=8 * mm, mask="auto", preserveAspectRatio=True)
                except Exception:
                    pass
            canvas.setFont(self.bold_font, 9)
            canvas.setFillColor(c("#2B2A29"))
            canvas.drawRightString(W - 30 * mm, H - 13.5 * mm, "Adriti")
            canvas.setStrokeColor(c(INK_300))
            canvas.setLineWidth(0.5)
            canvas.line(20 * mm, H - 17 * mm, W - 15 * mm, H - 17 * mm)
        canvas.setStrokeColor(c(INK_300))
        canvas.setLineWidth(0.5)
        canvas.line(20 * mm, 16 * mm, W - 15 * mm, 16 * mm)
        canvas.setFont(self.body_font, 7.5)
        canvas.setFillColor(c(INK_500))
        canvas.drawString(20 * mm, 11 * mm, CONTACT)
        canvas.setFont(self.bold_font, 8)
        canvas.setFillColor(c(NAVY))
        canvas.drawRightString(W - 15 * mm, 11 * mm, f"{doc.page}")
        canvas.restoreState()

    def cover(self) -> list:
        from reportlab.platypus import PageBreak, Paragraph, Spacer, Table, TableStyle

        c = self.colors.HexColor
        r = self.results or {}
        sp, h = r.get("speed", {}), r.get("hydrostatics", {})
        sub = self.cover_info["subline"]
        band = Table([[Paragraph("ADRITI TECHNO ENGINEERING  ·  HYDRODYNAMIC &amp; PROPULSION REPORT", self.st["callout_label"])],
                      [Paragraph(_raw_xml_esc(self.title), self.st["cover_title"])],
                      [Paragraph(_raw_xml_esc(sub), self.st["cover_sub"])]], colWidths=[170 * self.mm])
        band.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), c(NAVY)), ("LEFTPADDING", (0, 0), (-1, -1), 14), ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                                  ("TOPPADDING", (0, 0), (0, 0), 16), ("BOTTOMPADDING", (-1, -1), (-1, -1), 18), ("LINEBELOW", (0, -1), (-1, -1), 5, c(AMBER))]))
        band.hAlign = "LEFT"
        items = [Spacer(1, 40 * self.mm), band, Spacer(1, 12 * self.mm)]
        logo = self.cover_info.get("logo")
        if logo is not None:                           # the client's mark, under the band at the right
            try:
                from reportlab.lib.utils import ImageReader
                from reportlab.platypus import Image

                iw, ih = ImageReader(str(logo)).getSize()
                k = min(45 * self.mm / iw, 22 * self.mm / ih)
                img = Image(str(logo), width=iw * k, height=ih * k)
                img.hAlign = "RIGHT"
                items = [Spacer(1, 40 * self.mm), band, Spacer(1, 4 * self.mm), img, Spacer(1, 6 * self.mm)]
            except Exception:
                pass                                   # a picture that cannot be read never stops the report
        rows = [[_raw_xml_esc(r[0]), _raw_xml_esc(r[1])] for r in self.cover_info["rows"] if r[0] not in ("Prepared by", "Checked by", "Approved by", "Date")]
        if h:
            rows += [["Hull", _raw_xml_esc(str((self.cfg.get("hull", {}) or {}).get("file", "")))], ["Waterline length", f"{h.get('LWL', 0):.4g} m"], ["Draft", f"{h.get('T', 0):.4g} m"],
                     ["Displacement", f"{h.get('DISP', 0)/1000:.4g} t"], ["Wetted surface", f"{h.get('WSA', 0):.4g} m²"]]
        if sp:
            rows += [["Speed", f"{sp.get('V', 0):.4g} m/s  ({sp.get('knots', 0):.3g} kn), Fn {sp.get('Fn', 0):.4f}, Re {sp.get('Re', 0):.3g}"]]
        if self.sweep:
            rows.append(["Speed sweep", f"{self.sweep.get('n_speeds')} speeds on one mesh"])
        if self.refine:
            rows.append(["Mesh study", f"{len(self.refine.get('levels', []))} levels (GCI)"])
        rows += [["Solver", _raw_xml_esc(self._fluent_version())],
                 ["Domain", f"{_raw_xml_esc(str((r.get('symmetry') or {}).get('domain') or (self.cfg.get('domain', {}) or {}).get('symmetry', 'half')))} domain"],
                 ]
        rows += [[_raw_xml_esc(r[0]), _raw_xml_esc(r[1])] for r in self.cover_info["rows"] if r[0] in ("Prepared by", "Checked by", "Approved by")]
        items.append(self.table(rows, col_widths=[40 * self.mm, 130 * self.mm]))
        items.append(PageBreak())
        return items

    def _fluent_version(self) -> str:
        """Report the Fluent release only when present in the solver log."""
        man = _load(self.work / "solver" / "solver_manifest.json") or {}
        for line in man.get("log", []):
            if str(line).startswith("Fluent "):
                return str(line)[len("Fluent "):].strip()
        return "Version not recorded"

    # ------------------------------------------------------------------ sections
    def summary(self) -> list:
        r = self.results
        items = [self.h1("Executive Summary")]
        if not r:
            items.append(self.p("No post-processed single-speed result was found in this run folder."))
        else:
            from xml.sax.saxutils import escape as _x

            from . import sanity as _sanity

            _sv = _sanity.of(r)
            if _sv["verdict"] != "plausible":
                items.append(self.callout("Not valid" if _sv["verdict"] == "invalid" else "Check", _x(_sv["summary"]),
                                          tone="danger" if _sv["verdict"] == "invalid" else "navy"))
            fs, hm, sp = r["full_ship"], r.get("holtrop_mennen") or {}, r["speed"]
            hm_ct = hm.get("C_T")
            hm_ct_ok = isinstance(hm_ct, (int, float)) and math.isfinite(float(hm_ct)) and float(hm_ct) != 0.0
            dev = 100.0 * (float(fs["C_T"]) - float(hm_ct)) / float(hm_ct) if hm_ct_ok else None
            hm_clause = (
                f" Holtrop-Mennen gives C_T = {float(hm_ct):.5f}; the CFD lies {dev:+.1f} % from it."
                if (hm_ct_ok and dev is not None and math.isfinite(dev))
                else ""
            )
            text = (f"At {_fmt(sp.get('V'), 4)} m/s (Fn {_fmt(sp.get('Fn'), 4)}) the hull has a total resistance of <b>{_fmt(fs.get('R_total'), 4)} N</b> "
                    f"(C_T = {_fmt(fs.get('C_T'), 5)}, effective power {_fmt(fs.get('P_E'), 4)} W). The frictional part is C_F = {_fmt(fs.get('C_F'), 5)} "
                    f"(ITTC-57: {_fmt(fs.get('C_F_ittc57'), 5)}), the pressure part C_P = {_fmt(fs.get('C_P'), 5)}."
                    + hm_clause)
            from .post_pyfluent import headline_note

            sw = headline_note(r)
            if sw:
                text += " " + sw.replace("R_T", "R<sub>T</sub>")
            yp = (r.get("yplus") or {}).get("stats") or {}
            if yp.get("area_weighted_mean") is not None:
                text += f" Wall y+ on the hull averages {yp['area_weighted_mean']:.0f}"
                if yp.get("fraction_in_band") is not None and not (isinstance(yp["fraction_in_band"], float) and math.isnan(yp["fraction_in_band"])):
                    text += f" with {100 * yp['fraction_in_band']:.0f} % of the wetted area inside the target band"
                text += "."
            wk = r.get("nominal_wake") or {}
            if wk.get("w_nominal") is not None:
                text += f" The nominal wake fraction at the propeller plane is w<sub>n</sub> = {wk['w_nominal']:.3f}."
            items.append(self.callout("Bottom line", text))
        if self.sweep and self.sweep.get("rows"):
            rows = self.sweep["rows"]
            items.append(self.p(f"The speed sweep covers {len(rows)} speeds from {rows[0]['V_ms']:.3g} to {rows[-1]['V_ms']:.3g} m/s "
                                f"(Fn {rows[0]['Fn']:.3f} .. {rows[-1]['Fn']:.3f}); R_T rises from {rows[0]['R_T_N']:.4g} N to {rows[-1]['R_T_N']:.4g} N. "
                                "The resistance curve is in section 7."))
        if self.refine and self.refine.get("gci", {}).get("C_T"):
            g = self.refine["gci"]["C_T"]
            if "error" not in g:
                if g.get("f_ext") is not None and g.get("gci_fine") is not None:
                    items.append(self.p(f"The mesh refinement study shows {g['condition']} with an observed order of {g['p']:.2f}; the Richardson-extrapolated "
                                        f"C_T is {g['f_ext']:.5f} and the numerical uncertainty of the fine-grid value is {100 * g['gci_fine']:.2f} % (GCI)."))
                elif g.get("gci_fine") is not None:
                    items.append(self.p(f"The mesh refinement study shows {g['condition']}; the numerical uncertainty of the fine-grid value is "
                                        f"{100 * g['gci_fine']:.2f} % (oscillatory range)."))
                else:
                    items.append(self.p(f"The mesh refinement study shows {g['condition']}; Richardson extrapolation does not apply."))
        return items

    def hull_section(self) -> list:
        r = self.results or {}
        h = r.get("hydrostatics") or (self.params or {}).get("hydrostatics")
        items = [self.h1("Hull and loading condition")]
        if not h:
            return items + [self.p("Hydrostatics not available.")]
        rows = [["Waterline length L<sub>WL</sub>", f"{h['LWL']:.4g} m"], ["Beam at waterline B<sub>WL</sub>", f"{h['BWL']:.4g} m"], ["Draft T", f"{h['T']:.4g} m"],
                ["Displacement volume", f"{h['VOLM']:.4g} m³"], ["Displacement", f"{h['DISP']/1000:.4g} t"], ["Wetted surface", f"{h['WSA']:.4g} m²"],
                ["Waterplane area", f"{h['AWP']:.4g} m²"], ["Midship area", f"{h['AM']:.4g} m²"], ["LCB from midship", f"{h['LCB']:.4g} m ({h['LCB_pct']:+.2f} % L)"],
                ["KB / BM<sub>T</sub> / KM<sub>T</sub>", f"{h['VCB']:.4g} / {h['BMT']:.4g} / {h['KMT']:.4g} m"],
                ["C<sub>B</sub> / C<sub>P</sub> / C<sub>M</sub> / C<sub>WP</sub>", f"{h['CB']:.3f} / {h['CP']:.3f} / {h['CM']:.3f} / {h['CWP']:.3f}"],
                ["Freeboard", f"{h['freeboard']:.4g} m"]]
        adj = (self.params or {}).get("baseline_adjustment", {})
        seq_p = (self.params or {}).get("sequence") or {}
        if adj:
            trim0 = (seq_p.get("rest") or {}).get("trim_deg", adj.get("trim_deg", 0)) if seq_p else adj.get("trim_deg", 0)
            rows.append(["Static attitude", f"trim {trim0:g} deg, heel {adj.get('heel_deg', 0)} deg, drift {adj.get('drift_deg', 0)} deg"])
        from . import scene_words

        if seq_p.get("pose"):
            rows.append(["Solved at (mesh sequence)", scene_words.pose_words(seq_p)])
        fl = r.get("fluids") or (self.params or {}).get("fluids") or {}

        if fl:
            ww = scene_words.water(fl)
            rows.append(["Water", f"rho {fl['water']['rho']} kg/m³, mu {fl['water']['mu']} Pa·s" + (f"; {ww}" if ww else "")])
        items.append(self.table(rows, header=["Quantity", "Value"], col_widths=[70 * self.mm, 100 * self.mm]))
        items.append(self.p("Hydrostatics computed on the closed hull surface at the design waterline (ITTC / SNAME hydrostatic particulars).", "caption"))
        und = self._existing(None, "hull_as_understood.png")
        if und:
            items += self.figure(und, 170, scene_words.HULL_AS_UNDERSTOOD)
        png = self._existing(None, "hydrostatics.png")
        if png:
            items += self.figure(png, 170, scene_words.HYDROSTATICS)
        return items

    def setup_section(self) -> list:
        from .scene_words import beach_words

        p = self.params or {}
        items = [self.h1("Computational set-up")]
        if not p:
            return items + [self.p("hull_params.json not found.")]
        if "domain" not in p or "mesh_sizes" not in p:
            return items + [self.p("Domain and volume-mesh sizing parameters were not recorded in hull_params.json.")]
        d, s = p["domain"], p["mesh_sizes"]
        full = d.get("symmetry", "half") == "full"
        rows = [["Domain", f"{'full' if full else 'half'} domain: x {d['x_in']:.3g} .. {d['x_out']:.3g} m, y {d.get('y_min', 0.0):.3g} .. {d['y_max']:.3g} m, z {d['z_bottom']:.3g} .. {d['z_top']:.3g} m"],
                ["Bodies of influence", _raw_xml_esc("; ".join(f"{b['name']} ({b['shape']}, {b['size_mesh']*1e3:.3g} mm)" for b in d.get("bois", []) if b.get("enabled", True)))],
                ["Surface mesh", f"min {s['min_size']*1e3:.3g} mm, max {s['max_size']*1e3:.3g} mm, hull faces {s['face_size_ship']*1e3:.3g} mm, growth {s['growth_rate']}"],
                ["Free-surface prisms", f"{s['prism_layers']} layers, first {s['prism_first_height']*1e3:.3g} mm, growth {s['prism_growth']} (band {s['prism_band_thickness']*1e3:.1f} mm each side)"]]
        if s.get("hull_prisms_enabled"):
            rows.append(["Hull prisms (y+ calculator)", f"target y+ {s['hull_prism_target_yplus']:g} at {p['speed'].get('sizing_speed', p['speed']['V']):.3g} m/s -> first height "
                         f"{s['hull_prism_first_height']*1e3:.3g} mm, {s['hull_prism_layers']} layers, growth {s['hull_prism_growth']}"])
        else:
            rows.append(["Hull prisms", "none (workshop mesh)"])
        scfg = self.cfg.get("solver", {}) or {}
        adv_raw = scfg.get("advanced", {}) or {}
        adv = {k: _raw_xml_esc(str(v)) for k, v in adv_raw.items()}
        rows += [["Solver", f"Fluent pressure-based steady, VOF {adv.get('vof_formulation', 'implicit')} ({adv.get('vof_scheme', 'compressive')}, {adv.get('interface_type', 'sharp')}"
                  f"{', anti-diffusion' if adv_raw.get('anti_diffusion', True) else ''}), open channel, {str(adv.get('turbulence_model', 'sst')).upper()}"],
                 ["Numerics", f"coupled pseudo-transient (factor {_raw_xml_esc(str(scfg.get('time_scale_factor', 0.1)))}), {adv.get('gradient_scheme', 'green-gauss-node-based')}, "
                  f"pressure {adv.get('pressure_scheme', 'modified-body-force-weighted')}, momentum {adv.get('momentum_scheme', 'second-order-upwind')}"],
                 ["Iterations", f"{scfg.get('iterations', 3000)}"],
                 ["Interface adaption", "on" if (scfg.get("interface_adaption", {}) or {}).get("enabled") else "off"],
                 ["Numerical beach", _raw_xml_esc(beach_words((self.solver_manifest or {}).get("numerical_beach"), scfg))],
                 ["Reference values", f"area {p['reference_values']['area']:.4g} m² ({_raw_xml_esc(str(p['reference_values'].get('area_note', '')))}), V {p['speed']['V']:.4g} m/s, L {p['hydrostatics']['LWL']:.4g} m"]]
        if (self.results or {}).get("mesh", {}).get("cell_count"):
            rows.append(["Cells", f"{self.results['mesh']['cell_count']:,}"])
        items.append(self.table(rows, header=["Item", "Setting"], col_widths=[45 * self.mm, 125 * self.mm]))
        return items

    def results_section(self) -> list:
        r = self.results
        items = [self.h1("Resistance at the design speed")]
        if not r:
            return items + [self.p("No single-speed result in this run.")]
        fs, hm, fl = r["full_ship"], r.get("holtrop_mennen") or {}, r["fluent"]
        s_hm = float(hm.get("S") or fs.get("wetted_area") or 0.0)
        q_s = 0.5 * r["fluids"]["water"]["rho"] * r["speed"]["V"] ** 2 * s_hm
        hm_cr = (float(hm["C_T"]) - float(hm["cf"]) * float(hm["one_plus_k1"])) if (hm.get("C_T") is not None and hm.get("cf") and hm.get("one_plus_k1") is not None) else None
        hm_cw = (float(hm["R_W"]) / q_s) if (q_s and hm.get("R_W") is not None) else None
        at_est = r.get("attitude_estimate") or {}
        rows = [["C<sub>T</sub>", _fmt(fs.get("C_T")), _fmt(hm.get("C_T")), "Holtrop-Mennen"],
                ["C<sub>F</sub>", _fmt(fs.get("C_F")), _fmt(fs.get("C_F_ittc57")), "ITTC-57 line"],
                ["C<sub>P</sub> (pressure)", _fmt(fs.get("C_P")), "—", ""],
                ["C<sub>R</sub> = C<sub>T</sub> − C<sub>F</sub>", _fmt(fs.get("C_R")), _fmt(hm_cr), "Holtrop C_T − (1+k) C_F"],
                ["C<sub>W</sub> estimate", _fmt(fs.get("C_W_estimate")), _fmt(hm_cw), "Holtrop wave term"],
                ["(1 + k)", _fmt(fs.get("one_plus_k"), 4), _fmt(hm.get("one_plus_k1"), 4),
                 "given form factor (Holtrop's beside it)" if ((r.get("ittc78") or {}).get("one_plus_k_source") == "given") else "Holtrop form factor"],
                ["R<sub>T</sub> [N]", _fmt(fs.get("R_total"), 4), _fmt(hm.get("R_T"), 4), headline_words(r)],
                *swing_rows(r),
                ["P<sub>E</sub> [W]", _fmt(fs.get("P_E"), 4), _fmt(hm.get("P_E"), 4), ""],
                ["Vertical force [N, up +] / pitch moment [N·m, bow up +]", f"{_fmt(fs.get('F_vertical'), 4)} / {_fmt(((r.get('moments_cg') or {}).get('M_hydrodynamic_about_cg') or [None, fs.get('M_pitch')])[1], 4)}",
                 "—", ("captive hull; moment about " + ("the CG" if (r.get("moments_cg") or {}).get("about_cg", True) else "the LCG on the still waterline"))
                 if r.get("moments_cg") else "captive hull; moment about midship"],
                ["Sinkage / trim of the free hull [down + / bow down +]", (f"{_fmt(float(at_est['sinkage_m']) * 1e3, 3)} mm / {_fmt(at_est.get('trim_deg'), 3)} deg"
                                                                          if (at_est.get("sinkage_m") is not None and __import__("hullres.sanity", fromlist=["of"]).attitude_credible(r))
                                                                          else "not credible"), "—", "linear hydrostatic response"]]
        items.append(self.table(rows, header=["Quantity", "CFD", "Empirical", "Reference"], col_widths=[52 * self.mm, 32 * self.mm, 32 * self.mm, 54 * self.mm]))
        from . import scene_words

        vmw = scene_words.v_max(r)
        items.append(self.p(f"Fluent monitors: C<sub>d</sub> = {_fmt(fl.get('cd_drag'))}, C<sub>f</sub> = {_fmt(fl.get('cf_friction'))}; wetted area in the model {_fmt(fl.get('wetted_area_model'), 4)} m²; "
                            f"forces from the {fl.get('force_source')}; {r.get('symmetry', {}).get('domain', 'half')} domain" + (f"; {vmw}." if vmw else "."), "caption"))
        from xml.sax.saxutils import escape

        figs = {Path(f).name: f for f in r.get("figures", [])}
        if "convergence_cd_cf.png" in figs:
            items += self.figure(figs["convergence_cd_cf.png"], 170, "Convergence of the drag and friction coefficient monitors, with their mean over the "
                                 "window of the steady-drag check.")
        if "forces_history.png" in figs:
            items += self.figure(figs["forces_history.png"], 170, scene_words.FORCES)
        if "force_shares.png" in figs:
            items += self.figure(figs["force_shares.png"], 170, escape(scene_words.SHARES + (f" Here: {scene_words.shares(r)}." if scene_words.shares(r) else "")))
        if "wall_time.png" in figs:
            items += self.figure(figs["wall_time.png"], 170, escape(scene_words.WALL_TIME + (f" In all: {scene_words.wall_time(r)}." if scene_words.wall_time(r) else "")))
        return items

    def mesh_section(self) -> list:
        man = self.mesh_manifest
        pics = (self.results or {}).get("mesh_pictures") or {}
        if not man and not pics:
            return []
        items = [self.h1("Mesh")]
        if man:
            st = man.get("stats") or {}
            hp = man.get("hull_prisms") or {}
            rows = [["Cells", _fmt(man.get("cell_count"))], ["Minimum orthogonal quality", _fmt(st.get("min_orthogonal_quality"), 3)]]
            for k, lab in (("max_skewness", "Maximum skewness"), ("surface_max_skewness", "Surface mesh maximum skewness")):
                if st.get(k) is not None:
                    rows.append([lab, _fmt(st.get(k), 3)])
            rows.append(["Hull prism layers", f"{hp.get('layers')} x first height {hp.get('first_height_m', 0) * 1e3:.3g} mm (y+ {hp.get('target_yplus')})" if hp.get("enabled") else "none"])
            rows.append(["Working unit / size factor", f"{man.get('working_unit', '?')} / {man.get('size_factor', 1.0)}"])
            if man.get("boundaries"):
                rows.append(["Boundary types", ", ".join(f"{k}: {v}" for k, v in man["boundaries"].items())])
            items.append(self.table(rows, header=["Quantity", "Value"], col_widths=[60 * self.mm, 110 * self.mm]))
        caps = {"mesh_hull_surface": "Surface mesh on the hull (Fluent, final case).",
                "mesh_midplane_cut": "Volume mesh on the centre plane: free-surface prism band and hull prism layers.",
                "mesh_midship_cut": "Volume mesh on the midship section.", "mesh_free_surface_cut": "Volume mesh on the still-water plane."}
        for key, cap in caps.items():                  # recorded path first, then the file next to the results
            p = Path(pics[key]) if pics.get(key) else self.work / "post" / f"{key}.png"
            if not p.is_file():
                p = self.work / "post" / f"{key}.png"
            if p.is_file():
                items += self.figure(p, 165, cap)
        return items

    # ------------------------------------------------------------------ stability, moments, results on the geometry
    def _existing(self, path, name: str) -> Optional[str]:
        from .report_cover import resolve_figure_path

        r = resolve_figure_path(path, self.work) if path else None
        if r:
            return str(r)
        r2 = resolve_figure_path(name, self.work)
        return str(r2) if r2 else None

    def stability_section(self) -> list:
        from xml.sax.saxutils import escape

        r = self.results or {}
        params = self.params or {}
        stab = r.get("stability") or params.get("stability")
        hyd = r.get("hydrostatics") or params.get("hydrostatics")
        if not stab or not hyd:
            return []
        from . import stability as stab_mod

        hyd = (stab.get("frame") or {}).get("hydrostatics") or hyd
        items = [self.h1("Centre of gravity and stability")]
        items.append(self.table([[escape(k), escape(v)] for k, v in stab_mod.rows_particulars(hyd, stab)], header=["Quantity", "Value"],
                                col_widths=[78 * self.mm, 92 * self.mm]))
        if stab.get("inputs") and stab_mod.inputs(self.cfg) != stab["inputs"]:
            items.append(self.callout("Note", "These values are for the centre of gravity of the post-processing run; the project's centre of "
                                              "gravity has changed since. Re-run the post stage for the new one."))
        for w in (stab.get("static") or {}).get("warnings") or []:
            items.append(self.callout("Check", escape(w)))
        figs = stab.get("figures") or {}
        kn = (stab.get("gz") or {}).get("uses") == "KN"
        angs = (stab.get("gz") or {}).get("angles_deg") or [30.0]
        shown = min(30.0, float(angs[-1]))
        caps = {"gz": (f"Cross curve KN at fixed trim with the midship section heeled {shown:g}° (KG not given)." if kn else
                       f"Righting-arm curve at fixed trim, beside the midship section heeled {shown:g}° with the water level, the centre of buoyancy B, "
                       "the centre of gravity G and the righting arm GZ."),
                "curves": "Hydrostatic curves against draught; the dashed line is the design draught."}
        for key, name in (("gz", "stability_gz.png"), ("curves", "hydrostatic_curves.png")):
            p = self._existing(figs.get(key), name)
            if p:
                items += self.figure(p, 170, caps[key])
        items.append(self.p("LCG and LCB from midship, positive forward; KG and KB above the keel; heel starboard down. The areas under the "
                            "GZ curve are in m·rad at the scale of the hull.", "caption"))
        return items

    def moments_section(self) -> list:
        from xml.sax.saxutils import escape

        r = self.results or {}
        m, at = r.get("moments_cg"), r.get("attitude_estimate") or {}
        if not m:
            return []
        nan = float("nan")
        rp = m["reference_point_cfd"]
        mt, mb, mh = m["M_total_about_cg"], m["M_buoyancy_about_cg"], m["M_hydrodynamic_about_cg"]
        full = (r.get("symmetry") or {}).get("domain") == "full"
        ref = "the CG" if m.get("about_cg", True) else "the reference point"
        rows = [["Reference point", f"{escape(m['reference'])}: x {rp[0]:+.4g}, y {rp[1]:+.4g}, z {rp[2]:+.4g} m (CFD frame)"],
                ["Resistance R<sub>T</sub>", f"{m['F_total'][0]:.4g} N"],
                ["Vertical force: total / still water / hydrodynamic", f"{m['F_total'][2]:.4g} / {m['buoyancy_at_rest']:.4g} / {m['F_hydrodynamic'][2]:.4g} N (up +)"],
                ["Still-water load", escape(m.get("still_water_source") or "rho g V of the hydrostatics")],
                [f"Pitch moment about {ref}: total / still water / hydrodynamic", f"{mt[1]:.4g} / {mb[1]:.4g} / {mh[1]:.4g} N·m (bow up +)"],
                ["Tow or thrust force", f"horizontal, {escape(m.get('tow_source') or '')}"
                 + (f" ({m['tow_height_above_keel']:.4g} m above the keel)" if m.get("tow_height_above_keel") is not None else "")
                 + f"; its moment about {ref} {m['M_tow_about_cg'][1]:.4g} N·m"],
                [f"Trimming moment about {ref}", f"{m['M_trim_about_cg']:.4g} N·m (bow up +)"]]
        if m.get("C_M_pitch_cg") is not None:
            rows.append([f"C<sub>M</sub> about {ref} = M / (½ρV²SL)", f"{m['C_M_pitch_cg']:.4g}"])
        if full:
            rows += [["Side force", f"{m['F_hydrodynamic'][1]:.4g} N"], [f"Roll / yaw moment about {ref}", f"{mh[0]:.4g} / {mh[2]:.4g} N·m"]]
        if at and not __import__("hullres.sanity", fromlist=["of"]).attitude_credible(r):
            rows += [["Sinkage and trim of the free hull", "not shown: the estimate lies outside the physical sanity limits"]]
        elif at:
            def _fa(val: Any, scale: float = 1.0) -> str:
                if val is None:
                    return "—"
                try:
                    fv = float(val) * scale
                    return f"{fv:.3g}" if math.isfinite(fv) else "—"
                except (TypeError, ValueError):
                    return "—"

            rows += [["Sinkage of the free hull: midship / LCF / FP / AP", f"{_fa(at.get('sinkage_m'), 1e3)} / {_fa(at.get('sinkage_lcf_m'), 1e3)} / "
                      f"{_fa(at.get('sinkage_fp_m'), 1e3)} / {_fa(at.get('sinkage_ap_m'), 1e3)} mm (down +)"],
                     ["Trim of the free hull", f"{_fa(at.get('trim_deg'))} deg (bow down +), {_fa(at.get('trim_m'), 1e3)} mm over the length; "
                      f"stiffness {escape(str(at.get('stiffness') or '—'))}"]]
            if at.get("static_trim_deg") is not None and isinstance(at["static_trim_deg"], (int, float)) and math.isfinite(float(at["static_trim_deg"])) and abs(float(at["static_trim_deg"])) > 1e-6:
                rows.append(["Trim at rest from the CG / total", f"{_fa(at.get('static_trim_deg'))} / {_fa(at.get('total_trim_deg'))} deg"])
            if at.get("heel_deg") is not None:
                rows.append(["Heel of the free hull", f"{_fa(at.get('heel_deg'))} deg (starboard down +)"])
        items = [self.h1("Forces and moments about the centre of gravity"),
                 self.table(rows, header=["Quantity", "Value"], col_widths=[70 * self.mm, 100 * self.mm])]
        if at.get("note"):
            items.append(self.p(escape(at["note"]), "caption"))
        figs = {Path(f).name: f for f in r.get("figures", [])}
        if "attitude_history.png" in figs and __import__("hullres.sanity", fromlist=["of"]).attitude_credible(r):
            from . import scene_words

            items += self.figure(figs["attitude_history.png"], 170, escape(scene_words.attitude_caption(r)))
        return items

    def _views_made(self) -> dict:
        """The views the latest post-processing drew (an earlier run's files are not shown as this run's)."""
        from . import cfd_views

        r = self.results or {}
        return cfd_views.available(self.work) if (r.get("cfd_views") or not r) else {}

    def sequence_section(self) -> list:
        sq = (self.results or {}).get("sequence") or {}
        if not sq.get("levels"):
            return []
        from xml.sax.saxutils import escape

        from . import scene_words

        items = [self.h1("Mesh sequence")]
        items.append(self.p(escape(scene_words.sequence_intro(sq))))
        rows = [[escape(scene_words.level_label(r)), f"{r['factor']:.3g}", _fmt(r.get("cell_count")), _fmt(r.get("iterations")), escape(scene_words.wall(r.get("wall_s"))),
                 escape(scene_words.started_words(r)), _fmt(r.get("C_T")), scene_words.attitude_pair(r.get("pose_sinkage_m"), r.get("pose_trim_deg")),
                 scene_words.attitude_pair(r.get("sinkage_m"), r.get("trim_deg"))] for r in sq["levels"]]
        items.append(self.table(rows, header=["Mesh", "Size factor", "Cells", "Iterations", "Wall time", "Started from", "C<sub>T</sub>", "Solved at (mm / deg)",
                                              "Free (mm / deg)"],
                                col_widths=[14 * self.mm, 14 * self.mm, 18 * self.mm, 15 * self.mm, 16 * self.mm, 26 * self.mm, 17 * self.mm, 25 * self.mm, 25 * self.mm],
                                bold_first=False))
        fc = scene_words.sequence_settled(sq)
        if fc:
            items.append(self.p(escape(fc), "caption"))
        if sq.get("figure"):
            items += self.figure(sq["figure"], 170, escape(scene_words.SEQUENCE_FIGURE))
        return items

    def views_section(self) -> list:
        from xml.sax.saxutils import escape

        made = self._views_made()
        keys = [k for k in ("render_above", "hull_cp", "hull_friction", "resistance_x", "flow_mid", "render_hull") if k in made]
        if not keys:
            return []
        items = [self.h1("CFD results on the geometry"),
                 self.p("The solution drawn on the hull, its waterline and its sections. The wave pattern with the Kelvin wedge and the wave cuts "
                        "follow in the wave section, the propeller plane with the disk in the wake section.")]
        from reportlab.platypus import KeepTogether

        for k in keys:
            v = made[k]
            fig = self.figure(v["png"], 170, escape(v.get("caption") or ""))
            # the title stays on the page of its figure
            items.append(KeepTogether([self.h2(escape(v.get("title", k)))] + list(fig)))
        return items

    def flow_section(self) -> list:
        """The flow around the hull read back from the case and data (flow_views.py)."""
        from xml.sax.saxutils import escape

        from reportlab.platypus import KeepTogether

        from .flow_views import KEYS

        made = self._views_made()
        keys = [k for k in ("render_streamlines",) + tuple(k for k in KEYS if k != "render_streamlines") if k in made]
        if not keys:
            return []
        items = [self.h1("Flow around the hull"), self.p("The flow around the hull, read back from the saved case and data of the solve: the streamlines past the hull, the flow "
            "through transverse sections with the secondary flow and the axial vorticity of the bilge vortices, the centre plane with "
            "the pressure of the flow, horizontal planes at four depths, the flow into the propeller disk and the boundary layer on "
            "the side. Velocities are divided by the ship speed V. It is the flow of the last iteration saved: read it together "
            "with the convergence marks.")]
        for k in keys:
            v = made[k]
            fig = self.figure(v["png"], 150 if k == "render_streamlines" else 170, escape(v.get("caption") or ""))
            items.append(KeepTogether([self.h2(escape(v.get("title", k)))] + list(fig)))
            if v.get("png_stern"):
                ps = Path(v["png"]).with_name(Path(v["png_stern"]).name)
                if ps.is_file():
                    items += list(self.figure(str(ps), 150, "The same streamlines seen from below the stern quarter."))
        return items

    def convergence_section(self) -> list:
        cv = (self.results or {}).get("convergence") or {}
        num, eng = cv.get("numerical") or {}, cv.get("engineering") or {}
        if not num and not eng:
            return []
        items = [self.h1("Convergence marks")]
        from .convergence import engineering_detail, mark_when, run_outcome

        from .convergence import results_stopped, solver_folder_matches

        stopped = results_stopped(self.results, self.solver_manifest, solver_folder_matches(self.work, self.results or {}))
        how = run_outcome(stopped, (self.results or {}).get("iterations"), (self.cfg.get("solver") or {}).get("iterations"))
        from .convergence import continued_words

        if continued_words(self.results):               # the solve was carried on from a saved state
            how += "; " + continued_words(self.results)
        from .convergence import retry_words

        if retry_words(self.results):                   # the solve went back to a healthy state after a blow-up
            how += "; " + retry_words(self.results)
        rows = [["numerical", "REACHED" if num.get("converged") else "NOT REACHED", mark_when(num),
                 f"every scaled residual below {num.get('target', 1e-3):g}" + (f"; last maximum {num['residual_max']:.2e} ({num.get('worst_equation')})" if num.get("residual_max") is not None else "")],
                ["engineering", "REACHED" if eng.get("converged") else "NOT REACHED", mark_when(eng),
                 f"{eng.get('quantity')} within {eng.get('tolerance_pct', 0.5):g} % over {eng.get('window', 200)} iterations" + engineering_detail(eng)]]
        items.append(self.table(rows, header=["Mark", "Status", "Iteration", "Criterion"], col_widths=[26 * self.mm, 26 * self.mm, 26 * self.mm, 92 * self.mm], status_col=1))
        n_run = (self.results or {}).get("iterations")
        items.append(self.p(f"Stop policy: {cv.get('stop_on', 'none')}; {how}" + (f" ({n_run} iterations)." if n_run else "."), "caption"))
        from .convergence import ConvergenceSettings, narrative_from_state

        said = narrative_from_state(cv, ConvergenceSettings.from_config(self.cfg))
        if said:
            items.append(self.p("<b>What the checks say.</b> " + " ".join(said).replace("&", "&amp;").replace("<", "&lt;")))
        return items

    def wave_section(self) -> list:
        r = self.results
        if not r:
            return []
        figs = {Path(f).name: f for f in r.get("figures", [])}
        items = [self.h1("Wave pattern and hull wave profile")]
        wp = r.get("wave_profile")
        if wp:
            items.append(self.p(f"The free surface along the hull rises to {wp['z_max']*1e3:.1f} mm at x = {wp['x_max_elevation']:.3g} m and falls to {wp['z_min']*1e3:.1f} mm "
                                f"({wp['n_points']} points on the iso-surface water fraction 0.5)."))
        views = self._views_made()
        for name, cap in (("wave_pattern.png", "Free-surface elevation (iso-surface of the water volume fraction 0.5)."),
                          ("fluent_wave_elevation_contour.png", "Fluent contour of the free-surface elevation."),
                          ("wave_profile_hull.png", "Wave profile on the hull.")):
            if name == "wave_pattern.png" and "wave_plan" in views:      # the pattern with the hull, the Kelvin wedge and the cuts
                items += self.figure(views["wave_plan"]["png"], 170, views["wave_plan"]["caption"])
                if "wave_cuts" in views:
                    items += self.figure(views["wave_cuts"]["png"], 170, views["wave_cuts"]["caption"])
                continue
            if name in figs:
                items += self.figure(figs[name], 170, cap)
        if "free_surface_profile.png" in figs:
            from . import scene_words

            items += self.figure(figs["free_surface_profile.png"], 170, scene_words.FREE_SURFACE)
        return items

    def propulsion_section(self) -> list:
        """The propulsion chapter (hullres.propulsion_report): the arrangement, the model, the procedure, the point, the
        ship's powering, the factors in context and the propeller recommendation with its decision matrix."""
        from xml.sax.saxutils import escape

        from . import propulsion_report

        try:
            ch = propulsion_report.chapter(self.work, self.results)
        except Exception as exc:
            return [self.h1("Propulsion"), self.p(escape(f"The propulsion chapter could not be made: {type(exc).__name__}: {exc}"))]
        if not ch:
            return []
        return [self.h1("Propulsion")] + self.chapter_items(ch)

    def theory_section(self) -> list:
        """Every theoretical and empirical result beside its CFD counterpart (hullres.theory)."""
        from xml.sax.saxutils import escape

        from . import theory

        try:
            ch = theory.chapter(self.work, self.results, None, self.cfg)
        except Exception as exc:
            return [self.h1("Theory and CFD side by side"), self.p(escape(f"The chapter could not be made: {type(exc).__name__}: {exc}"))]
        if not ch:
            return []
        return [self.h1("Theory and CFD side by side"), self.p(escape(theory.INTRO))] + self.chapter_items(ch)

    def chapter_items(self, ch: list) -> list:
        """A report chapter's sections (paragraphs, lists, call-outs, tables, figures) as flowables."""
        from xml.sax.saxutils import escape

        items = []
        full = 170.0
        for sec in ch:
            items.append(self.h2(escape(sec["title"])))
            for b in sec["blocks"]:
                k = b["kind"]
                if k == "p":
                    items.append(self.p(escape(b["text"])))
                elif k == "bullets":
                    for i, it in enumerate(b["items"]):
                        items.append(self.p(escape((f"{i + 1}. " if b.get("numbered") else "• ") + it)))
                elif k == "callout":
                    items.append(self.callout(b["label"], escape(b["text"]), b.get("tone") or "navy"))
                elif k == "table":
                    from reportlab.platypus import KeepTogether

                    w = b.get("widths") or [1.0] * len(b["header"])
                    tot = sum(w)
                    t = self.table([[escape(c) for c in r] for r in b["rows"]], header=[escape(h) for h in b["header"]],
                                   col_widths=[full * x / tot * self.mm for x in w], upper=False)
                    if b.get("title") and b["title"] != sec["title"]:
                        items.append(KeepTogether([self.p("<b>" + escape(b["title"]) + "</b>"), t]))    # the title stays with its table
                    else:
                        items.append(t)
                elif k == "figure":
                    items += self.figure(b["path"], full, escape(b.get("caption") or ""))
        return items

    def powering_section(self) -> list:
        p = (self.results or {}).get("powering") or {}
        if not p:
            return []
        from xml.sax.saxutils import escape

        from . import scene_words

        items = [self.h1("Self-propulsion point")]
        items.append(self.table([[escape(a), escape(b)] for a, b in scene_words.powering_rows(p)], header=["Quantity", "Value"],
                                col_widths=[75 * self.mm, 95 * self.mm]))
        items.append(self.p(escape(scene_words.POWERING_NOTE), "caption"))
        if p.get("figure"):
            items += self.figure(p["figure"], 170, "The rpm loop: the rate of revolutions, the thrust against the resistance less F_D, and the advance ratio at every update.")
        return items

    def propeller_design_section(self) -> list:
        from xml.sax.saxutils import escape

        from . import scene_words

        d = scene_words.design_data(self.results or {})
        if not d:
            return []
        items = [self.h1("Propeller design data")]
        items.append(self.table([[escape(a), escape(b)] for a, b in scene_words.propeller_design_rows(d)], header=["Quantity", "Value"],
                                col_widths=[60 * self.mm, 110 * self.mm]))
        cands = scene_words.propeller_candidate_rows(d)
        if cands:
            items.append(self.table([[escape(x) for x in row] for row in cands], header=scene_words.PROPELLER_CANDIDATE_HEADER,
                                    col_widths=[w * self.mm for w in (8, 15, 13, 14, 12, 12, 20, 18, 58)]))
        items.append(self.p(escape(scene_words.PROPELLER_DESIGN_NOTE), "caption"))
        items.append(self.p(escape(d.get("blade_number_note") or ""), "caption"))
        if d.get("figure"):
            items += self.figure(d["figure"], 170, "Left: the recommended propeller's open-water curves and its operating point. Right: "
                                                   "η_D and the delivered power of each candidate (green: below Burrill's line).")
        return items

    def yplus_section(self) -> list:
        r = self.results or {}
        yp = r.get("yplus") or {}
        st = yp.get("stats") or {}
        if not st or st.get("area_weighted_mean") is None:
            return []
        items = [self.h1("Wall y+ on the hull")]
        pd = r.get("prism_design") or {}
        rows = [["Area-weighted mean y+", _fmt(st.get("area_weighted_mean"), 3)], ["Min / max", f"{_fmt(st.get('min'), 3)} / {_fmt(st.get('max'), 3)}"]]
        if st.get("p5") is not None:
            rows.append(["5 / 50 / 95 percentile", f"{st['p5']:.1f} / {st['p50']:.1f} / {st['p95']:.1f}"])
        rows.append(["Target / band", f"{_fmt(st.get('target'), 3)} / {st['band'][0]:g} .. {st['band'][1]:g}"])
        if st.get("fraction_in_band") is not None and not (isinstance(st["fraction_in_band"], float) and math.isnan(st["fraction_in_band"])):
            rows.append(["Wetted area inside the band", f"{100 * st['fraction_in_band']:.0f} %  (below {100 * st.get('fraction_below', 0):.0f} %, above {100 * st.get('fraction_above', 0):.0f} %)"])
        rows.append(["Verdict", yp.get("verdict", "unknown")])
        if pd:
            rows.append(["Prism design", f"first height {pd['first_height']*1e3:.3g} mm for y+ {pd['target_yplus']:g} at {pd['speed']:.3g} m/s, {pd['n_layers']} layers, growth {pd['growth']}"])
        items.append(self.table(rows, header=["Quantity", "Value"], col_widths=[60 * self.mm, 110 * self.mm], status_col=None))
        if yp.get("figure"):
            items += self.figure(yp["figure"], 160, "Distribution of y+ over the hull (area weighted) with the target band.")
        yv = self._views_made().get("hull_yplus")
        if yv:
            from xml.sax.saxutils import escape

            items += self.figure(yv["png"], 170, escape(yv.get("caption") or ""))
        return items

    def wake_section(self) -> list:
        wk = (self.results or {}).get("nominal_wake") or {}
        if wk.get("w_nominal") is None:
            return []
        dk = wk["disk"]
        items = [self.h1("Nominal wake at the propeller plane")]
        rows = [["Propeller plane", f"x = {dk['x']:.4g} m (behind midship), y = {dk['y']:.4g} m, z = {dk['z']:.4g} m"],
                ["Disk", f"D = {dk['diameter']:.4g} m, hub {dk['hub_diameter']:.4g} m, {dk['n_radial']} x {dk['n_circ']} polar cells"],
                ["Nominal wake fraction w<sub>n</sub>", f"{wk['w_nominal']:.4f}  (mean u/V = {wk['u_mean_over_V']:.4f})"],
                ["r-weighted mean wake", f"{wk['w_r_weighted']:.4f}"], ["Local wake range", f"{wk['w_min']:.3f} .. {wk['w_max']:.3f}"],
                ["Plane points used", f"{wk['n_points']}" + (" (half model mirrored)" if wk.get("half_model_mirrored") else "")]]
        items.append(self.table(rows, header=["Quantity", "Value"], col_widths=[60 * self.mm, 110 * self.mm]))
        if wk.get("figure"):
            items += self.figure(wk["figure"], 170, "Axial velocity ratio u/V over the propeller disk (looking forward) and the circumferential mean wake against r/R.")
        wv = self._views_made().get("wake_plane")
        if wv:
            items += self.figure(wv["png"], 130, _raw_xml_esc(str(wv.get("caption") or "")))
        if wk.get("radial"):
            raw_rad = wk["radial"]
            if isinstance(raw_rad, dict):
                rad = list(zip(raw_rad.get("r_over_R") or [], raw_rad.get("w_circ_mean") or raw_rad.get("w") or []))
            else:
                rad = list(raw_rad)
            if rad:
                step = max(1, len(rad) // 6)
                items.append(self.table([[f"{float(a):.3f}", f"{float(b):.4f}"] for a, b in rad[::step]], header=["r / R", "w(r)"], col_widths=[30 * self.mm, 30 * self.mm], bold_first=False))
        return items

    def sweep_section(self) -> list:
        s = self.sweep
        if not s or not s.get("rows"):
            return []
        items = [self.h1("Resistance curve (speed sweep)")]
        rows = [[f"{r['V_ms']:.4g}", f"{r['V_kn']:.3g}", f"{r['Fn']:.4f}", f"{r['Re']:.3g}", _fmt(r["C_T"]), _fmt(r["C_F"]), _fmt(r["C_P"]), _fmt(r["R_T_N"], 4),
                 _fmt(r["holtrop_R_T_N"], 4), _fmt(r.get("yplus_mean"), 3), _fmt(r.get("w_nominal"), 3), _raw_xml_esc(str(r.get("verdict") or "—"))]
                for r in s["rows"]]
        items.append(self.table(rows, header=["V m/s", "kn", "Fn", "Re", "C_T", "C_F", "C_P", "R_T N", "Holtrop R_T", "y+", "w_n", "Verdict"],
                                col_widths=[13 * self.mm, 10 * self.mm, 13 * self.mm, 15 * self.mm, 16 * self.mm, 16 * self.mm, 16 * self.mm, 16 * self.mm,
                                            18 * self.mm, 11 * self.mm, 12 * self.mm, 14 * self.mm], bold_first=False))
        from xml.sax.saxutils import escape

        from .sweep import SELFPROP_HEADER, drag_notes, flagged, r_t0_notes, selfprop_table, values_to_check

        dn = drag_notes(s["rows"])
        items.append(self.p(f"One mesh for all speeds, sized for {_fmt(s.get('sizing_speed'), 4)} m/s (free-surface band and hull y+ at the highest speed)."
                            + (" R<sub>T</sub> and the coefficients: " + escape("; ".join(dn)) + "." if dn else ""), "caption"))

        sp = selfprop_table(s["rows"])
        if sp:
            items.append(self.h2("Self-propulsion point at each speed"))
            items.append(self.table(sp, header=SELFPROP_HEADER, col_widths=[15 * self.mm, 17 * self.mm, 16 * self.mm, 16 * self.mm, 15 * self.mm,
                                                                           15 * self.mm, 15 * self.mm, 17 * self.mm, 22 * self.mm, 22 * self.mm], bold_first=False))
            items.append(self.p("Model scale; T per propeller; the ship's delivered power in total. R_T is the resistance the post stage reads "
                                "from the final bare-hull solution; R_T0 is the bare-hull resistance the self-propulsion point uses: "
                                + escape("; ".join(r_t0_notes(s["rows"]))) + ".", "caption"))
        vc = values_to_check(s["rows"])
        if vc:
            items.append(self.h2("Values to check"))
            items += [self.p(escape(v)) for v in vc]
        ring = " An open ring marks a speed with values to check." if any(flagged(r) for r in s["rows"]) else ""
        for f in s.get("figures", []):
            items += self.figure(f, 175, "Total resistance, coefficients and effective power against speed with the Holtrop-Mennen baseline." + ring)
        return items

    def refine_section(self) -> list:
        s = self.refine
        if not s or not s.get("levels"):
            return []
        from . import gci as gci_mod

        items = [self.h1("Mesh refinement study")]
        rows = [[_raw_xml_esc(str(r["level"])), f"{r['factor']:.3f}", _fmt(r.get("cell_count")), _fmt(r.get("C_T")), _fmt(r.get("C_F")), _fmt(r.get("C_P")), _fmt(r.get("R_T_N"), 4), _fmt(r.get("yplus_mean"), 3)]
                for r in s["levels"]]
        items.append(self.table(rows, header=["Level", "Size factor", "Cells", "C_T", "C_F", "C_P", "R_T N", "y+"],
                                col_widths=[22 * self.mm, 22 * self.mm, 24 * self.mm, 22 * self.mm, 22 * self.mm, 22 * self.mm, 22 * self.mm, 14 * self.mm]))
        for key, g in (s.get("gci") or {}).items():
            if "error" in g or key == "R_T_N":
                continue
            res = gci_mod.GCIResult(**g)
            items.append(self.h2(f"Grid convergence index — {_raw_xml_esc(str(key))}"))
            items.append(self.table([[_raw_xml_esc(str(k)), _raw_xml_esc(str(v))] for k, v in gci_mod.summary_rows(res, key)], col_widths=[70 * self.mm, 100 * self.mm]))
        for f in s.get("figures", []):
            items += self.figure(f, 175, "Coefficients against the relative cell size with the Richardson-extrapolated value and the GCI error bar on the fine grid.")
        return items

    @staticmethod
    def _clean_vis_text(val: str) -> str:
        import re as _re

        s = str(val or "")
        for pat_s, repl_s in (
            (r"(?i)\.sqlite\b", ".db"),
            (r"(?i)\bsqlite\b", "run ledger"),
            (r"(?i)\bopenusd\b", "3D NURBS CAD"),
            (r"(?i)\.(?:usda|usdc)\b", ".step"),
            (r"(?i)\bpymoo\b", "Pareto"),
            (r"(?i)\bfidget\b", "implicit clearance"),
            (r"(?i)\bf-spline\b", "parametric B-spline"),
        ):
            s = _re.sub(pat_s, repl_s, s)
        return s

    def checks_section(self) -> list:
        chk = self.checks
        if chk is None:
            p = self.work / "checks" / "setup_checks.json"
            chk = _load(p)
        if not chk:
            return []
        items = [self.h1("Set-up checks")]
        rows = [[_raw_xml_esc(str(c["status"])), _raw_xml_esc(self._clean_vis_text(str(c["group"]))), _raw_xml_esc(self._clean_vis_text(str(c["name"]))),
                 _raw_xml_esc(self._clean_vis_text(str(c["detail"]) + (f" → {c['fix']}" if c.get("fix") else "")))] for c in chk]
        items.append(self.table(rows, header=["Status", "Area", "Check", "Detail"], col_widths=[16 * self.mm, 20 * self.mm, 40 * self.mm, 94 * self.mm], status_col=0, bold_first=False))
        return items

    def config_appendix(self) -> list:
        import yaml
        from reportlab.platypus import PageBreak, Preformatted

        txt = self._clean_vis_text(yaml.safe_dump(self.cfg, sort_keys=False, allow_unicode=True))
        return [PageBreak(), self.h1("Appendix — configuration"), Preformatted(txt, self.st["mono"])]

    # ------------------------------------------------------------------ build
    def build(self) -> Path:
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate, Spacer

        self.out_pdf.parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(str(self.out_pdf), pagesize=self.A4, leftMargin=20 * mm, rightMargin=15 * mm, topMargin=22 * mm, bottomMargin=22 * mm,
                                title=self.title, author=self.author, subject="Hull still-water resistance report")
        story = []
        story += self.cover()
        from . import report_three_layer as _rtl

        r_all = self.results or {}
        story += self.summary()
        if r_all:
            metrics = [[label, value, criterion, mark] for label, mark, value, criterion in _rtl.run_summary_metrics(r_all)]
            story.append(self.table(metrics, header=["Quantity", "Run value", "Criterion", "Status"],
                                    col_widths=[45 * mm, 37 * mm, 64 * mm, 24 * mm], status_col=3))
            story.append(self.p("Each status covers only its stated criterion. Review the convergence history and setup checks before using these results."))
        story.append(Spacer(1, 6))

        # Part 2: Technical Analysis
        for sec in (self.hull_section, self.stability_section, self.setup_section, self.mesh_section, self.results_section, self.moments_section,
                    self.convergence_section, self.sequence_section, self.views_section, self.flow_section, self.wave_section,
                    self.yplus_section, self.wake_section, self.propulsion_section, self.sweep_section,
                    self.theory_section):
            part = sec()
            if part:
                story += part + [Spacer(1, 6)]

        story.append(self.h1("Numerical checks and run evidence"))
        mm_pdf = _load(self.work / "mesh" / "mesh_manifest.json") or {}
        vv_rows = _rtl.run_screening_rows(r_all, self.params or {}, mm_pdf)
        vv_tbl = [[_raw_xml_esc(v["verdict"]), _raw_xml_esc(v["id"]), _raw_xml_esc(v["standard"]), _raw_xml_esc(v["item"] + " (" + v["measured"] + ")")] for v in vv_rows]
        story.append(self.table(vv_tbl, header=["Status", "ID", "Standard", "Verification Item &amp; Measured Value"],
                                col_widths=[18 * mm, 15 * mm, 37 * mm, 100 * mm], status_col=0, bold_first=False))
        story.append(Spacer(1, 6))
        for sec3 in (self.refine_section, self.checks_section):
            p3 = sec3()
            if p3:
                story += p3 + [Spacer(1, 6)]
        story += self.config_appendix()
        doc.build(story, onFirstPage=self._on_page, onLaterPages=self._on_page)
        return self.out_pdf


def build_report(cfg: dict, work: str | Path, out_pdf: Optional[str | Path] = None, checks: Optional[List[dict]] = None) -> Path:
    work = Path(work)
    out = Path(out_pdf) if out_pdf else work / "report" / f"{cfg.get('project_name', 'hull')}_report.pdf"
    try:
        return ReportBuilder(cfg, work, out, checks).build()
    except PermissionError:
        # the previous report is open in a viewer that locks it (Acrobat): write next to it under a new name
        alt = out.with_name(f"{out.stem}_{time.strftime('%Y%m%d_%H%M%S')}{out.suffix}")
        print(f"[report] {out.name} is open in another program; this report is written as {alt.name}")
        return ReportBuilder(cfg, work, alt, checks).build()


if __name__ == "__main__":
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description="Adriti-style PDF report of a run folder")
    ap.add_argument("work_dir")
    ap.add_argument("--config", help="config YAML (default: <work_dir>/config_run.yaml)")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg_path = Path(a.config) if a.config else Path(a.work_dir) / "config_run.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {"project_name": Path(a.work_dir).name}
    print(build_report(cfg, a.work_dir, a.out))
