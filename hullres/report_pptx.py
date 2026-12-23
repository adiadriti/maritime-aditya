"""The PowerPoint deck of a run (python-pptx, MIT licence).

Written at the end of every run by the report stage (``report.pptx: true``, the default) and on demand (GUI *Build
reports*, ``python -m hullres.report_pptx <run folder>``). It holds what a towing-tank report puts in front of people:
a title slide, the conditions, the key results with the verdict, then one picture per slide: the hydrostatics, the
convergence, the forces, the sinkage and trim, the scenes drawn on the geometry, the free surface over the wave
profile, the wall y+, a speed sweep when there is one, and the checks. Each picture's full caption is in the slide's
notes. Everything is read from the run folder; nothing is computed again except the sanity verdict (as the PDF does).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

NAVY, AMBER, INK, GREY, LIGHT = "1B365D", "B45309", "1F2937", "6B7280", "E5E7EB"
STATUS_COLOUR = {"ok": "047857", "plausible": "047857", "info": "1D4ED8", "warn": "B45309", "check": "B45309", "fail": "B91C1C", "invalid": "B91C1C"}
W_IN, H_IN = 13.333, 7.5                     # 16:9


def _load(p: Path) -> Optional[dict]:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def _fmt(v: Any, sig: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return "—"
    return f"{f:.{sig}g}"


class Deck:
    """A thin layer over python-pptx: slides with a title bar, pictures fitted to a box, tables, notes."""

    def __init__(self, work: Optional[Path] = None):
        from pptx import Presentation
        from pptx.util import Inches

        self.work = Path(work) if work is not None else None
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W_IN), Inches(H_IN)
        self.blank = self.prs.slide_layouts[6]

    # ---- pieces -------------------------------------------------------------------------------------------------
    @staticmethod
    def _rgb(hex6: str):
        from pptx.dml.color import RGBColor

        return RGBColor.from_string(hex6)

    def _text(self, slide, text: str, left: float, top: float, width: float, height: float, size: float = 14, bold: bool = False,
              colour: str = INK, wrap: bool = True):
        from pptx.util import Inches, Pt

        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = tb.text_frame
        tf.word_wrap = wrap
        lines = text.split("\n")
        for i, line in enumerate(lines):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            run = para.add_run()
            run.text = line
            run.font.size, run.font.bold = Pt(size), bold
            run.font.color.rgb = self._rgb(colour)
        return tb

    def slide(self, title: str, subtitle: str = ""):
        from pptx.enum.shapes import MSO_SHAPE
        from pptx.util import Inches

        s = self.prs.slides.add_slide(self.blank)
        self._text(s, title, 0.5, 0.25, W_IN - 1.0, 0.6, size=24, bold=True, colour=NAVY)
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(0.9), Inches(1.6), Inches(0.05))
        bar.fill.solid()
        bar.fill.fore_color.rgb = self._rgb(AMBER)
        bar.line.fill.background()
        if subtitle:
            self._text(s, subtitle, 0.5, 0.98, W_IN - 1.0, 0.4, size=12, colour=GREY)
        return s

    def notes(self, s, text: str) -> None:
        if text:
            s.notes_slide.notes_text_frame.text = text

    def picture(self, s, path, box: Tuple[float, float, float, float]) -> bool:
        """Place an image as large as fits in the box (left, top, width, height in inches), centred."""
        from pptx.util import Inches
        from .report_cover import resolve_figure_path

        p = resolve_figure_path(path, self.work)
        if not p:
            return False
        try:
            from PIL import Image

            with Image.open(p) as im:
                w_px, h_px = im.size
        except Exception:
            w_px, h_px = 4, 3
        left, top, bw, bh = box
        k = min(bw / w_px, bh / h_px)
        w, h = w_px * k, h_px * k
        s.shapes.add_picture(str(p), Inches(left + 0.5 * (bw - w)), Inches(top + 0.5 * (bh - h)), Inches(w), Inches(h))
        return True

    def table(self, s, rows: Sequence[Sequence[str]], box: Tuple[float, float, float, float], header: Optional[Sequence[str]] = None,
              widths: Optional[Sequence[float]] = None, size: float = 12, status_col: Optional[int] = None) -> None:
        """A left-aligned table; ``status_col`` colours that column's words by their status."""
        from pptx.enum.text import PP_ALIGN
        from pptx.util import Inches, Pt

        data = ([list(header)] if header else []) + [list(r) for r in rows]
        if not data:
            return
        n_r, n_c = len(data), max(len(r) for r in data)
        left, top, bw, bh = box
        row_h = min(bh / max(n_r, 1), 0.42)
        shape = s.shapes.add_table(n_r, n_c, Inches(left), Inches(top), Inches(bw), Inches(row_h * n_r))
        tbl = shape.table
        ws = widths or [bw / n_c] * n_c
        for j, w in enumerate(ws[:n_c]):
            tbl.columns[j].width = Inches(w)
        for i, r in enumerate(data):
            for j in range(n_c):
                cell = tbl.cell(i, j)
                cell.text = str(r[j]) if j < len(r) else ""
                cell.margin_left = cell.margin_right = Inches(0.08)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                is_head = bool(header) and i == 0
                cell.fill.solid()
                cell.fill.fore_color.rgb = self._rgb(NAVY if is_head else ("FFFFFF" if i % 2 else "F3F4F6"))
                for para in cell.text_frame.paragraphs:
                    para.alignment = PP_ALIGN.LEFT
                    for run in para.runs:
                        run.font.size = Pt(size)
                        run.font.bold = is_head
                        colour = "FFFFFF" if is_head else INK
                        if not is_head and status_col is not None and j == status_col:
                            colour = STATUS_COLOUR.get(str(r[j]).strip().lower(), INK)
                            run.font.bold = True
                        run.font.color.rgb = self._rgb(colour)

    def text_slide(self, title: str, lines: Sequence[str], subtitle: str = "", size: float = 13) -> None:
        """A slide of paragraphs and list items, left-aligned."""
        s = self.slide(title, subtitle)
        top = 1.45 if subtitle else 1.15
        self._text(s, "\n".join(lines), 0.5, top, W_IN - 1.0, H_IN - top - 0.3, size=size)
        self.notes(s, "\n".join(lines))

    def chapter_slides(self, chapter: Sequence[dict]) -> int:
        """The slides of a report chapter (hullres.propulsion_report): text on slides of its own, tables split over as many
        slides as their rows need, every figure on its own slide.  Everything is on the slides; the notes repeat it."""
        n = 0
        for sec in chapter:
            title = str(sec["title"])
            text: List[str] = []

            def flush():
                nonlocal text, n
                budget, cur, used, part = 2400, [], 0, 0
                for line in text:
                    if used + len(line) > budget and cur:
                        self.text_slide(title, cur, "continued" if part else "")
                        n, part = n + 1, part + 1
                        cur, used = [], 0
                    cur.append(line)
                    used += len(line) + 60
                if cur:
                    self.text_slide(title, cur, "continued" if part else "")
                    n += 1
                text = []
            for b in sec["blocks"]:
                k = b["kind"]
                if k == "p":
                    text.append(b["text"])
                elif k == "bullets":
                    text += [(f"{i + 1}. " if b.get("numbered") else "• ") + it for i, it in enumerate(b["items"])]
                elif k == "callout":
                    text.append(f"{b['label'].upper()}: {b['text']}")
                elif k == "table":
                    flush()
                    w = b.get("widths") or [1.0] * len(b["header"])
                    tot = sum(w)
                    widths = [(W_IN - 1.0) * x / tot for x in w]
                    # rows per slide from the text each row has to wrap in its narrowest-fitting column
                    chunks, cur, h = [], [], 0.0
                    for r in b["rows"]:
                        lines = max(1, max(math.ceil(len(str(c)) / max(1.0, 13.0 * wd)) for c, wd in zip(r, widths)))
                        rh = 0.12 + 0.19 * lines
                        if cur and h + rh > 5.2:
                            chunks.append(cur)
                            cur, h = [], 0.0
                        cur.append(r)
                        h += rh
                    if cur:
                        chunks.append(cur)
                    for i, rows in enumerate(chunks):
                        sub = (str(b.get("title") or "") if b.get("title") != title else "") + (f" ({i + 1} of {len(chunks)})" if len(chunks) > 1 else "")
                        s = self.slide(title, sub)
                        self.table(s, rows, (0.5, 1.5, W_IN - 1.0, 5.6), header=b["header"], widths=widths, size=10)
                        self.notes(s, "\n".join(" | ".join(r) for r in rows))
                        n += 1
                elif k == "figure":
                    flush()
                    if self.picture_slide(title, b["path"], b.get("caption") or ""):
                        n += 1
            flush()
        return n

    def picture_slide(self, title: str, path, caption: str = "", subtitle: str = "") -> bool:
        from .report_cover import resolve_figure_path

        resolved = resolve_figure_path(path, self.work)
        if not resolved:
            return False
        s = self.slide(title, subtitle)
        short = caption if len(caption) <= 380 else caption[:377].rsplit(" ", 1)[0] + " …"      # three lines at 11 pt; all of it in the notes
        top = 1.45 if subtitle else 1.15
        self.picture(s, resolved, (0.5, top, W_IN - 1.0, H_IN - top - (0.85 if short else 0.3)))
        if short:
            self._text(s, short, 0.5, H_IN - 0.8, W_IN - 1.0, 0.7, size=11, colour=GREY)
        self.notes(s, caption)
        return True

    def properties(self, title: str, author: str = "", subject: str = "") -> None:
        """The document's own properties (File > Info): the blank template's are replaced."""
        import datetime as _dt

        cp = self.prs.core_properties
        now = _dt.datetime.now().replace(microsecond=0)
        cp.title, cp.subject, cp.author, cp.last_modified_by = title, subject, author, author
        cp.comments, cp.keywords, cp.category = "", "", ""
        cp.created, cp.modified, cp.revision = now, now, 1

    def save(self, out: Path) -> Path:
        out.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(out))
        return out


# ---- what goes on the slides ------------------------------------------------------------------------------------------
def condition_rows(cfg: dict, params: dict, results: dict) -> List[List[str]]:
    from . import scene_words

    h = results.get("hydrostatics") or params.get("hydrostatics") or {}
    sp = results.get("speed") or params.get("speed") or {}
    sc = params.get("scale") or {}
    fl = results.get("fluids") or params.get("fluids") or {}
    w = fl.get("water") or {}
    ba = params.get("baseline_adjustment") or {}
    sym = params.get("symmetry") or {}
    rows = [["Hull file", Path(str((cfg.get("hull") or {}).get("file", "—"))).name]]
    lam = sc.get("ratio")
    if lam and float(lam) > 1.0:
        rows.append(["Scale ratio λ (ship / model)", f"{float(lam):g}"])
    ww = scene_words.water(fl)
    rows.append(["Water", (ww + "; " if ww else "") + f"ρ {_fmt(w.get('rho'), 6)} kg/m³, μ {_fmt(w.get('mu'), 4)} Pa·s"])
    if h:
        trim0 = ((params.get("sequence") or {}).get("rest") or {}).get("trim_deg", ba.get("trim_deg", 0.0))
        rows += [["Waterline length / beam / draught", f"{_fmt(h.get('LWL'))} / {_fmt(h.get('BWL'))} / {_fmt(h.get('T'))} m"],
                 ["Trim at rest (bow down +)", f"{_fmt(trim0, 3)} deg"],
                 ["Displacement (volume)", f"{_fmt(h.get('VOLM'))} m³"]]
    if sp:
        rows.append(["Speed of the model", f"{_fmt(sp.get('V'))} m/s ({_fmt(sp.get('knots'), 3)} kn)"])
        if lam and float(lam) > 1.0 and sc.get("V_ship"):
            rows.append(["Speed of the ship", f"{_fmt(sc.get('V_ship'))} m/s"])
        rows.append(["Froude / Reynolds number", f"{_fmt(sp.get('Fn'), 4)} / {_fmt(sp.get('Re'), 3)}"])
    dom = (results.get("symmetry") or {}).get("domain") or params.get("domain", {}).get("symmetry") or sym.get("domain")
    if dom:
        rows.append(["Domain", f"{dom}" + (f" ({sym['why']})" if sym.get("why") else "")])
    cells = (results.get("mesh") or {}).get("cell_count")
    if cells:
        rows.append(["Mesh cells", f"{int(cells):,}"])
    if results.get("iterations"):
        rows.append(["Iterations", f"{int(results['iterations']):,}"])
    seq_p = params.get("sequence") or {}
    if seq_p.get("pose"):
        rows.append(["Solved at (mesh sequence)", scene_words.pose_words(seq_p).split(" from the waterline")[0]])
    tpl = cfg.get("template") or {}
    if tpl.get("name"):
        rows.append(["Template", str(tpl["name"])])
    return rows


def result_rows(results: dict) -> List[List[str]]:
    from . import sanity, scene_words

    fs = results.get("full_ship") or {}
    at = results.get("attitude_estimate") or {}
    from .post_pyfluent import headline_is_mean, swing_range

    pm = results.get("coefficients_period_mean") or {}
    sr = swing_range(pm)
    mean = headline_is_mean(results)
    rows = [["Total resistance R_T" + (" (the mean over the whole swing)" if mean else (" (the last iteration)" if sr else "")),
             f"{_fmt(fs.get('R_total'))} N" + (f" (the last iteration {_fmt((results.get('full_ship_last') or {}).get('R_total'))} N)" if mean else "")]]
    if sr:                                           # the window in full is in the PDF and the HTML
        rows.append(["R_T over " + ("the whole swing" if sr["whole"] else f"the last {pm.get('window')} iterations") + ": min / mean / max",
                     " / ".join(_fmt(x) for x in sr["R_T"]) + " N"])
    rows += [["C_T / C_F / C_P", f"{_fmt(fs.get('C_T'), 5)} / {_fmt(fs.get('C_F'), 5)} / {_fmt(fs.get('C_P'), 5)}"],
            ["ITTC-57 C_F / form factor (1+k)", f"{_fmt(fs.get('C_F_ittc57'), 5)} / {_fmt(fs.get('one_plus_k'), 4)}"],
            ["Effective power P_E", f"{_fmt(fs.get('P_E'))} W"]]
    if at.get("sinkage_m") is not None:
        rows.append(["Sinkage / trim of the free hull", f"{_fmt(1e3 * float(at['sinkage_m']), 3)} mm / {_fmt(at.get('trim_deg'), 3)} deg"
                     if sanity.attitude_credible(results) else "not credible (outside the sanity limits)"])
    yp = ((results.get("yplus") or {}).get("stats") or {}).get("area_weighted_mean")
    if yp is not None:
        rows.append(["Mean wall y+ on the hull", _fmt(yp, 3)])
    vm = scene_words.v_max(results)
    if vm:
        rows.append(["Fastest flow in the domain", vm.replace("fastest flow in the domain ", "")])
    e = results.get("ittc78") or {}
    if e.get("R_TS") is not None:
        rows += [[f"Ship (ITTC-78, scale {_fmt(e.get('scale'), 4)}): C_TS / R_TS", f"{_fmt(e.get('C_TS'), 5)} / {_fmt(e.get('R_TS'))} N"],
                 ["Ship effective power P_E", f"{_fmt(float(e.get('P_E_ship', 0.0)) / 1000.0)} kW"]]
    return rows


def deck_path(cfg: dict, work) -> Optional[Path]:
    """The newest deck of a run folder (a deck written under a new name while the old one was open counts), or None."""
    rep = Path(work) / "report"
    if not rep.is_dir():
        return None
    name = str(cfg.get("project_name") or Path(work).name)
    files = sorted(rep.glob(f"{name}_results*.pptx"), key=lambda p: p.stat().st_mtime) or sorted(rep.glob("*.pptx"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def build_deck(cfg: dict, work, out: Optional[Path] = None, checks: Optional[List[dict]] = None) -> Path:
    """Write the deck of a run folder; returns its path."""
    from . import __version__, cfd_views, sanity, scene_words

    work = Path(work)
    results = _load(work / "post" / "resistance_results.json") or {}
    params = _load(work / "hydro" / "hull_params.json") or {}
    sweep = _load(work / "sweep" / "sweep_results.json") or {}
    name = str(cfg.get("project_name") or work.name)
    out = Path(out) if out else work / "report" / f"{name}_results.pptx"
    d = Deck(work=work)

    # 1 title
    s = d.prs.slides.add_slide(d.blank)
    rcfg = cfg.get("report") or {}
    d.properties(f"{name}: " + str(rcfg.get("title") or "Calm-water resistance in the tow tank"), str(rcfg.get("author") or ""),
                 str(rcfg.get("client") or ""))
    d._text(s, name, 0.8, 2.2, W_IN - 1.6, 1.0, size=40, bold=True, colour=NAVY)
    d._text(s, str(rcfg.get("title") or "Calm-water resistance in the tow tank"), 0.8, 3.2, W_IN - 1.6, 0.6, size=22, colour=INK)
    sp = results.get("speed") or params.get("speed") or {}
    line = []
    if sp:
        line.append(f"V {_fmt(sp.get('V'))} m/s, Fn {_fmt(sp.get('Fn'), 3)}")
    lam = (params.get("scale") or {}).get("ratio")
    if lam and float(lam) > 1.0:
        line.append(f"model scale 1:{float(lam):g}")
    ww = scene_words.water(results.get("fluids") or params.get("fluids"))
    if ww:
        line.append(ww)
    d._text(s, "; ".join(line), 0.8, 3.9, W_IN - 1.6, 0.5, size=16, colour=GREY)
    who = " · ".join(str(x) for x in (rcfg.get("author") and f"prepared by {rcfg['author']}", rcfg.get("client") and f"for {rcfg['client']}",
                                       rcfg.get("project_number"), rcfg.get("revision") and f"revision {rcfg['revision']}") if x)
    if who:
        d._text(s, who, 0.8, 6.05, W_IN - 1.6, 0.4, size=12, colour=GREY)
    d._text(s, f"{time.strftime('%d %B %Y')} · Adriti Maritime Studio · 3D Free-Surface RANS CFD & Propulsion Analysis", 0.8, 6.5, W_IN - 1.6, 0.4, size=11.5, colour=GREY)

    # Run conditions precede the results and evidence-based sanity checks.
    s = d.slide("Conditions", "Hull particulars, fluid properties and simulation setup")
    rows = condition_rows(cfg, params, results)
    d.table(s, rows, (0.5, 1.3, 9.5, 5.6), header=["Input", "Value"], widths=[3.6, 5.9], size=13)

    # 3 key results and the verdict
    if results.get("full_ship"):
        verdict = sanity.of(results)
        s = d.slide("Key results", f"verdict: {verdict.get('verdict', '—')}")
        d.table(s, result_rows(results), (0.5, 1.5, 8.2, 5.4), header=["Result", "Value"], widths=[3.6, 4.6], size=13)
        cv = results.get("convergence") or {}
        marks = [f"numerical mark: {'reached' if (cv.get('numerical') or {}).get('converged') else 'not reached'}",
                 f"engineering mark: {'reached' if (cv.get('engineering') or {}).get('converged') else 'not reached'}"]
        side = (verdict.get("summary") or "") + "\n\n" + "\n".join(marks)
        d._text(s, side.strip(), 9.0, 1.5, 3.85, 5.4, size=12, colour=STATUS_COLOUR.get(str(verdict.get("verdict")), INK))
        d.notes(s, "\n".join(f"{i['name']} ({i['status']}): {i['detail']}" for i in verdict.get("items") or []))

    # 4 the pictures
    figs = {Path(f).name: f for f in results.get("figures", [])}
    d.picture_slide("The hull as understood", work / "hydro" / "hull_as_understood.png", scene_words.HULL_AS_UNDERSTOOD)
    d.picture_slide("Hydrostatics", work / "hydro" / "hydrostatics.png", scene_words.HYDROSTATICS)
    d.picture_slide("Convergence", figs.get("convergence_cd_cf.png"),
                    "The drag and friction coefficient monitors at every iteration, with their mean over the window of the steady-drag check.")
    d.picture_slide("Forces and moments", figs.get("forces_history.png"), scene_words.FORCES)
    d.picture_slide("Shear and pressure", figs.get("force_shares.png"),
                    scene_words.SHARES + (f" Here: {scene_words.shares(results)}." if scene_words.shares(results) else ""))
    d.picture_slide("Wall time", figs.get("wall_time.png"),
                    scene_words.WALL_TIME + (f" In all: {scene_words.wall_time(results)}." if scene_words.wall_time(results) else ""))
    if sanity.attitude_credible(results):
        d.picture_slide("Sinkage and trim", figs.get("attitude_history.png"), scene_words.attitude_caption(results))
    views = cfd_views.available(work) if results.get("cfd_views") else {}
    for key in cfd_views.ORDER:
        v = views.get(key)
        if v:
            d.picture_slide(v.get("title") or key, v.get("png"), v.get("caption") or "")
    d.picture_slide("Free surface and wave profile", figs.get("free_surface_profile.png"), scene_words.FREE_SURFACE)
    yp = results.get("yplus") or {}
    st = yp.get("stats") or {}
    if yp.get("figure"):
        d.picture_slide("Wall y+ distribution", yp["figure"],
                        f"Distribution of y+ over the hull (area weighted) with the target band; mean {_fmt(st.get('area_weighted_mean'), 3)}.")

    # the propulsion chapter: the arrangement, the model, the procedure, the point, the ship, the factors, the
    # recommendation with its decision matrix (the same content as the PDF and the HTML report)
    from . import propulsion_report

    try:
        prop_chapter = propulsion_report.chapter(work, results, params, cfg)
    except Exception:
        prop_chapter = []
    if prop_chapter:
        d.chapter_slides(prop_chapter)
    # theory and CFD side by side (hullres.theory): one slide of what the comparisons are, then a table per group
    from . import theory

    try:
        th_chapter = theory.chapter(work, results, params, cfg, deck=True)
    except Exception:
        th_chapter = []
    if th_chapter:
        d.text_slide("Theory and CFD side by side", [theory.INTRO])
        d.chapter_slides(th_chapter)
    pw_res = {} if prop_chapter else (results.get("powering") or {})
    if pw_res:
        s = d.slide("Self-propulsion point", "a body-force disk loaded from the open-water curve")
        d.table(s, [[a, b] for a, b in scene_words.powering_rows(pw_res)], (0.5, 1.5, 7.4 if pw_res.get("figure") else 12.3, 5.4),
                header=["Quantity", "Value"], size=11, widths=[3.4, 4.0] if pw_res.get("figure") else [5.0, 7.3])
        if pw_res.get("figure"):
            d.picture(s, pw_res["figure"], (8.1, 1.5, 4.8, 5.4))
        d.notes(s, scene_words.POWERING_NOTE)

    # the propeller design data (only when the chapter above could not be made)
    pdd = {} if prop_chapter else scene_words.design_data(results)
    if pdd:
        r = pdd.get("recommended") or {}
        has_rec = all(r.get(k) is not None for k in ("Z", "AE_A0", "D", "P_D", "rpm")) if isinstance(r, dict) else False
        s = d.slide(
            "Propeller design data",
            (
                f"recommended B{r.get('Z')}-{100 * float(r.get('AE_A0', 0.0)):.0f}, "
                f"D {float(r.get('D', 0.0)):.4g} m, P/D {float(r.get('P_D', 0.0)):.3f}, "
                f"{float(r.get('rpm', 0.0)):.4g} rpm"
                if has_rec
                else "no recommendation"
            ),
        )
        d.table(s, [[a, b] for a, b in scene_words.propeller_design_rows(pdd, short=True)], (0.5, 1.5, 7.4 if pdd.get("figure") else 12.3, 5.0),
                header=["Quantity", "Value"], size=11, widths=[2.6, 4.8] if pdd.get("figure") else [4.0, 8.3])
        if pdd.get("figure"):
            d.picture(s, pdd["figure"], (8.1, 1.5, 4.8, 5.4))
        d.notes(s, "\n".join(f"{a}: {b}" for a, b in scene_words.propeller_design_rows(pdd)) + "\n\n" + scene_words.PROPELLER_DESIGN_NOTE)
        cands = scene_words.propeller_candidate_rows(pdd)
        if cands:
            s2 = d.slide("Propeller candidates", "Wageningen B-series, one per blade number")
            d.table(s2, [row[:-1] + [row[-1][:90] + ("…" if len(row[-1]) > 90 else "")] for row in cands], (0.5, 1.5, 12.3, 5.0),
                    header=scene_words.PROPELLER_CANDIDATE_HEADER, size=10, widths=[0.6, 1.0, 0.9, 1.0, 0.9, 0.9, 1.3, 1.3, 4.4])
            d.notes(s2, pdd.get("blade_number_note") or "")

    # a mesh sequence
    sq = results.get("sequence") or {}
    if sq.get("levels"):
        s = d.slide("Mesh sequence", scene_words.sequence_settled(sq) or f"{sq.get('n_levels')} meshes, coarse to fine")
        rows = [[scene_words.level_label(r), f"{r['factor']:.3g}", f"{int(r['cell_count']):,}" if r.get("cell_count") else "—", str(r.get("iterations") or "—"),
                 scene_words.wall(r.get("wall_s")), scene_words.started_words(r), _fmt(r.get("C_T"), 5),
                 scene_words.attitude_pair(r.get("sinkage_m"), r.get("trim_deg"))] for r in sq["levels"]]
        d.table(s, rows, (0.5, 1.5, 6.6, 5.4), header=["Mesh", "Size", "Cells", "Its", "Time", "From", "C_T", "Free mm/deg"], size=10,
                widths=[0.7, 0.5, 0.9, 0.5, 0.8, 1.2, 0.8, 1.2])
        if sq.get("figure"):
            d.picture(s, sq["figure"], (7.3, 1.5, 5.6, 5.4))
        d.notes(s, scene_words.sequence_intro(sq) + " " + scene_words.SEQUENCE_FIGURE)

    # 5 a speed sweep
    if sweep.get("rows"):
        from .sweep import SELFPROP_HEADER, drag_notes, selfprop_table

        rows = [[_fmt(r.get("V_ms")), _fmt(r.get("Fn"), 3), _fmt(r.get("C_T"), 5), _fmt(r.get("R_T_N")), _fmt(r.get("holtrop_R_T_N")),
                 str(r.get("verdict") or "—")] for r in sweep["rows"]]
        dnotes = drag_notes(sweep["rows"])
        for k in range(0, len(rows), 12):
            chunk = rows[k:k + 12]
            sub = f"{len(sweep['rows'])} speeds on one mesh" + (f" ({k + 1}–{min(k + 12, len(rows))} of {len(rows)})" if len(rows) > 12 else "")
            s = d.slide("Resistance curve", sub)
            d.table(s, chunk, (0.5, 1.5, 5.6, 5.4), header=["V m/s", "Fn", "C_T", "R_T N", "Holtrop R_T N", "Verdict"],
                    size=11 if len(chunk) <= 10 else 10)
            if dnotes:
                d.notes(s, "R_T and the coefficients at each speed: " + "; ".join(dnotes) + ".")
            for f in (sweep.get("figures") or [])[:1]:
                d.picture(s, f, (6.4, 1.5, 6.4, 5.4))

        sp = selfprop_table(sweep["rows"])
        if sp:
            vc = [[f"{r['V_ms']:.4g} m/s ({r.get('verdict') or 'check'}): " + "; ".join(str(w).split(":")[0] for w in r["warnings"])]
                  for r in sorted(sweep["rows"], key=lambda q: q["V_ms"]) if r.get("warnings")]
            for k in range(0, len(sp), 12):
                chunk = sp[k:k + 12]
                sub = "model scale; T per propeller; the ship's delivered power in total" + (f" ({k + 1}–{min(k + 12, len(sp))} of {len(sp)})" if len(sp) > 12 else "")
                s = d.slide("Self-propulsion point at each speed", sub)
                d.table(s, chunk, (0.5, 1.5, 12.3, min(5.4, 0.32 * (len(chunk) + 1))), header=SELFPROP_HEADER, size=11 if len(chunk) <= 8 else 9)
            if vc:                                                  # the names only: the PDF and HTML reports give each in full
                last_n = len(sp) % 12 or 12
                top_vc = 1.5 + 0.32 * (last_n + 1) + 0.3
                if len(vc) <= 6 and top_vc + 0.28 * (len(vc) + 1) <= H_IN - 0.3:
                    d.table(s, vc, (0.5, top_vc, 12.3, 0.28 * (len(vc) + 1)),
                            header=["Values to check (in full in the PDF and HTML reports)"], size=10)
                else:
                    for kv in range(0, len(vc), 12):
                        vchunk = vc[kv:kv + 12]
                        s_vc = d.slide("Speed sweep — values to check",
                                       f"{kv + 1}–{min(kv + 12, len(vc))} of {len(vc)}" if len(vc) > 12 else "in full in the PDF and HTML reports")
                        d.table(s_vc, vchunk, (0.5, 1.5, 12.3, min(5.4, 0.32 * (len(vchunk) + 1))),
                                header=["Values to check (in full in the PDF and HTML reports)"], size=10 if len(vchunk) <= 8 else 9)

    # 6 Run evidence and setup checks
    from . import report_three_layer as _rtl

    mm_dk = _load(work / "mesh" / "mesh_manifest.json") or {}
    vv_deck_rows = _rtl.run_screening_rows(results, params, mm_dk)
    if vv_deck_rows:
        s_vv = d.slide("Numerical checks", "Run evidence and preliminary engineering screens")
        vv_short = [[v["id"], v["standard"], v["verdict"], (v["item"] + " — " + v["measured"])[:92]] for v in vv_deck_rows[:10]]
        d.table(s_vv, vv_short, (0.5, 1.45, W_IN - 1.0, 5.5), header=["ID", "Standard", "Status", "Verification Item & Measured Value"],
                widths=[0.9, 2.6, 1.1, W_IN - 1.0 - 4.6], size=10, status_col=2)

    items = (sanity.of(results).get("items") or []) if results.get("full_ship") else []
    rows = [[i["name"], i["status"], i["detail"]] for i in items]
    rows += [[c.get("name", ""), c.get("status", ""), c.get("detail", "")] for c in (checks or []) if c.get("status") in ("warn", "fail")]
    if rows:
        for k in range(0, len(rows), 12):
            chunk = rows[k:k + 12]
            sub = "result sanity limits, then the set-up warnings" + (f" ({k + 1}–{min(k + 12, len(rows))} of {len(rows)})" if len(rows) > 12 else "")
            s = d.slide("Checks", sub)
            short = [[a, b, (c if len(c) <= 150 else c[:147].rsplit(" ", 1)[0] + " …")] for a, b, c in chunk]
            d.table(s, short, (0.5, 1.5, W_IN - 1.0, 5.6), header=["Check", "Status", "What it says"], widths=[2.6, 1.1, W_IN - 1.0 - 3.7], size=10, status_col=1)
            d.notes(s, "\n".join(f"{a} ({b}): {c}" for a, b, c in chunk))
    try:
        return d.save(out)
    except PermissionError:                       # open in PowerPoint: written next to it under a new name
        alt = out.with_name(f"{out.stem}_{time.strftime('%Y%m%d_%H%M%S')}{out.suffix}")
        print(f"[report] {out.name} is open in another program; the deck is written as {alt.name}")
        return d.save(alt)


if __name__ == "__main__":
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description="PowerPoint deck of a run folder")
    ap.add_argument("work_dir")
    ap.add_argument("--config", help="config YAML (default: <work_dir>/config_run.yaml)")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg_path = Path(a.config) if a.config else Path(a.work_dir) / "config_run.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {"project_name": Path(a.work_dir).name}
    chk = _load(Path(a.work_dir) / "checks" / "setup_checks.json")
    print(build_deck(cfg, a.work_dir, Path(a.out) if a.out else None, checks=chk if isinstance(chk, list) else None))
