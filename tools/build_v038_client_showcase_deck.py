#!/usr/bin/env python3
"""
Adriti Maritime Studio v0.39.0 - Client Showcase Pitch Deck (light theme).

A 24-slide, image-led, non-technical pitch deck that explains the idea behind
the Studio, walks through the six-step workflow in plain language and shows
what the tool delivers. Every picture comes from the v0.39.0 software itself
(light-theme UI screenshots, solver renders, 3D propulsor renders and animations).

Output (native, fully editable PowerPoint with speaker notes and animated GIFs):
    <out>/Adriti_Maritime_Studio_v0.39.0_Client_Showcase.pptx

Usage:
    python tools/build_v039_client_showcase_deck.py [--out DIR]
PDF / PNG export is done by tools/export_pptx_via_powerpoint.ps1 (PowerPoint COM).
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from lxml import etree
from PIL import Image, ImageChops
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[1]
WDB = REPO.parent
RUN = REPO / "runs" / "naval_dtmb5415_demo"
BENCH = REPO / "benchmarks"
BRAIN = Path(r"C:\Users\Santhan\.gemini\antigravity\brain\634c887a-d697-48fb-8b75-2cad0b1d9b42")
PA = BRAIN / "presentation_assets"
CV = PA / "client_visuals"
VP = PA / "indian_navy_visuals_pure"
GP = PA / "indian_navy_gifs_pure"

IMG = {
    # live v0.38 UI screenshots
    "ui1": PA / "ui_stage1_hull_stability_1600x960.png",
    "ui2": PA / "ui_stage2_resistance_wake_1600x960.png",
    "ui3": PA / "ui_stage3_propulsor_3d_1600x960.png",
    "ui3cpp": PA / "ui_stage3_cpp_servo_1600x960.png",
    "ui4": PA / "ui_stage4_selfprop_spiral_1600x960.png",
    "ui5": PA / "ui_stage5_dynamics_maneuvering_1600x960.png",
    "ui6": PA / "ui_stage6_dossiers_hub_1600x960.png",
    "ui_ws": VP / "pure_ui_workspace_3d.png",
    # solver renders from the demo run (142 m combatant)
    "above": RUN / "post" / "views" / "render_above.png",
    "rhull": RUN / "post" / "views" / "render_hull.png",
    "stream": RUN / "post" / "views" / "render_streamlines.png",
    "stream_stern": RUN / "post" / "views" / "render_streamlines_stern.png",
    "fl_cp": RUN / "post" / "views" / "fluent_hull_cp.png",
    "fl_wave": RUN / "post" / "fluent_wave_elevation_contour.png",
    "mesh": RUN / "post" / "mesh_hull_surface.png",
    "drawing": RUN / "blade_design" / "propeller_drawing_2d.png",
    "p3d": RUN / "blade_design" / "propeller_3d_views.png",
    "wigley_wave": BENCH / "wigley_fn0267_vof" / "post" / "views" / "wave_plan.png",
    # 3D propulsor & flow renders
    "cpp": CV / "hero_3d_cpp_rotor_stern.png",
    "kappel": CV / "hero_3d_kappel_tip.png",
    "pbcf": CV / "hero_3d_pbcf_fins.png",
    "pumpjet": CV / "hero_3d_pumpjet_stator.png",
    "palms": CV / "hero_3d_cpp_palms.png",
    "stress": CV / "hero_3d_tet10_stress.png",
    "before_after": CV / "hero_3d_before_vs_after_pair.png",
    "kelvin": CV / "hero_cfd_kelvin_waves.png",
    "wake": CV / "hero_cfd_stern_wake.png",
    "fleet1": VP / "pure_fleet_01_combatant_hull.png",
    "fleet2": VP / "pure_fleet_02_corvette_cpp.png",
    "fleet3": VP / "pure_fleet_03_fast_attack.png",
    "fleet4": VP / "pure_fleet_04_sub_pumpjet.png",
    "fleet5": VP / "pure_fleet_05_auxiliary_pbcf.png",
    "fleet6": VP / "pure_fleet_06_dockyard_tug.png",
    "gz": VP / "pure_plot_gz_stability.png",
    # key frames (static) and animations (GIF)
    "k_hull": GP / "pure_anim_01_combatant_3d_hull_keyframe.png",
    "k_tank": GP / "pure_anim_02_kelvin_wave_tank_keyframe.png",
    "k_noise": GP / "pure_anim_04_asw_acoustic_spectrum_keyframe.png",
    "k_turn": GP / "pure_anim_06_tactical_turning_circle_keyframe.png",
    "g_hull": GP / "pure_anim_01_combatant_3d_hull.gif",
    "g_tank": GP / "pure_anim_02_kelvin_wave_tank.gif",
    "g_wake": GP / "pure_anim_03_stern_wake_flow.gif",
    "g_prop": GP / "pure_anim_05_cpp_and_pumpjet_3d.gif",
    "g_turn": GP / "pure_anim_06_tactical_turning_circle.gif",
    "g_stop": GP / "pure_anim_07_crash_stop_and_seakeeping.gif",
    # wide hero renders made by tools/build_v038_showcase_visuals.py from the demo-run geometry
    "hero": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_cover_hero.png",
    "g_tank_wide": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_towtank_wide.gif",
    "k_tank_wide": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_towtank_wide_key.png",
    # 3D CPP pitch-slew & sea-trial animations (tools/build_v038_showcase_animations.py)
    "g_cpp_pitch": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_cpp_pitch.gif",
    "g_turn_3d": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_turning_circle.gif",
    "g_stop_3d": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_crash_stop.gif",
    "g_seas_3d": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_seakeeping.gif",
    # Customer-benefit propeller shaping, inspection, retrofit & single-passage Fluent visuals
    "g_jit_morph": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_live_blade_shaping.gif",
    "k_jit_morph": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_live_blade_shaping_key.png",
    "glsl_quad": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_surface_inspection_quad.png",
    "periodic_fluent": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_single_passage_fluent.png",
    "re_memetic": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_retrofit_and_optimiser.png",
    "ui3_unified": REPO / "docs" / "presentation_assets" / "showcase_v038" / "showcase_ui3_propforge_light.png",
}

# ---------------------------------------------------------------------------
# Design system (light theme)
# ---------------------------------------------------------------------------
FONT = "Segoe UI"
FONT_SEMI = "Segoe UI Semibold"
FONT_LIGHT = "Segoe UI Light"

C = {
    "white": "FFFFFF",
    "canvas": "F6F9FC",
    "soft": "EEF4FA",
    "line": "DDE6F0",
    "ink": "0B1F3A",
    "body": "3E4F66",
    "muted": "7B8BA1",
    "blue": "0B6BCB",
    "blue_t": "E7F1FC",
    "teal": "0E9488",
    "teal_t": "E3F6F3",
    "amber": "D98A0B",
    "amber_t": "FDF3E1",
    "indigo": "4F46E5",
    "indigo_t": "ECEBFD",
    "violet": "8B3FD9",
    "violet_t": "F3EAFD",
    "emerald": "15985A",
    "emerald_t": "E4F6EC",
    "coral": "E0533F",
    "coral_t": "FDEDEA",
}
STAGES = [  # (title, accent, tint)
    ("Hull & Stability", "blue", "blue_t"),
    ("Virtual Tow Tank", "indigo", "indigo_t"),
    ("Propeller Studio", "amber", "amber_t"),
    ("Powering", "teal", "teal_t"),
    ("Virtual Sea Trials", "violet", "violet_t"),
    ("Reports & Delivery", "emerald", "emerald_t"),
]
SW, SH = 13.333, 7.5
MX = 0.6  # side margin (in)
TOTAL = 24
CUR = [0]


def rgb(key_or_hex: str) -> RGBColor:
    h = C.get(key_or_hex, key_or_hex)
    return RGBColor.from_string(h)


def hexof(key_or_hex: str) -> str:
    return C.get(key_or_hex, key_or_hex)


# ---------------------------------------------------------------------------
# Image preparation
# ---------------------------------------------------------------------------
class Assets:
    def __init__(self, cache: Path):
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.missing: list[str] = []

    def src(self, key: str) -> Path:
        p = IMG[key]
        if not p.exists():
            self.missing.append(f"{key}: {p}")
            raise FileNotFoundError(p)
        return p

    def trimmed(self, key: str, pad: int = 12, bg=(255, 255, 255), tol: int = 18) -> Path:
        """Copy with uniform background trimmed away (keeps a small pad)."""
        p = self.src(key)
        out = self.cache / f"{key}_trim.png"
        if out.exists() and out.stat().st_mtime > p.stat().st_mtime:
            return out
        im = Image.open(p).convert("RGB")
        diff = ImageChops.difference(im, Image.new("RGB", im.size, bg)).convert("L")
        diff = diff.point(lambda v: 255 if v > tol else 0)
        bbox = diff.getbbox()
        if bbox:
            l, t, r, b = bbox
            l, t = max(0, l - pad), max(0, t - pad)
            r, b = min(im.width, r + pad), min(im.height, b + pad)
            im = im.crop((l, t, r, b))
        im.save(out, optimize=True)
        return out

    def bg(self, key: str) -> str:
        """Background colour of an image (top-left pixel of the trimmed copy) as hex."""
        im = Image.open(self.trimmed(key)).convert("RGB")
        r, g, b = im.getpixel((2, 2))
        return f"{r:02X}{g:02X}{b:02X}"

    def gif_end_first(self, key: str) -> Path:
        """Re-order an animated GIF so frame 0 is the finished state (for PDF/print)."""
        p = self.src(key)
        out = self.cache / f"{key}_endfirst.gif"
        if out.exists() and out.stat().st_mtime > p.stat().st_mtime:
            return out
        im = Image.open(p)
        frames, durs = [], []
        for i in range(im.n_frames):
            im.seek(i)
            frames.append(im.convert("RGB").copy())
            durs.append(im.info.get("duration", 80))
        frames = frames[-1:] + frames[:-1]
        durs = durs[-1:] + durs[:-1]
        durs[0] = 1200  # hold the finished picture briefly before redrawing
        pal = [f.quantize(colors=255, method=Image.Quantize.MEDIANCUT) for f in frames]
        pal[0].save(out, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=False, disposal=1)
        return out


# ---------------------------------------------------------------------------
# Low-level drawing helpers
# ---------------------------------------------------------------------------
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


def _sppr(shape):
    return shape._element.spPr


def add_shadow(shape, blur=0.22, dist=0.05, alpha=16, color="0B1F3A"):
    sp = _sppr(shape)
    for e in sp.findall(qn("a:effectLst")):
        sp.remove(e)
    eff = etree.SubElement(sp, qn("a:effectLst"))
    sh = etree.SubElement(eff, qn("a:outerShdw"))
    sh.set("blurRad", str(int(blur * 914400)))
    sh.set("dist", str(int(dist * 914400)))
    sh.set("dir", "5400000")
    sh.set("algn", "t")
    sh.set("rotWithShape", "0")
    clr = etree.SubElement(sh, qn("a:srgbClr"))
    clr.set("val", color)
    a = etree.SubElement(clr, qn("a:alpha"))
    a.set("val", str(alpha * 1000))


def box(slide, x, y, w, h, fill="white", line="line", radius=0.14, lw=0.75,
        shadow=False, shape=MSO_SHAPE.ROUNDED_RECTANGLE, fill_alpha=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = min(0.5, radius / max(0.01, min(w, h)))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
        if fill_alpha is not None:
            sf = _sppr(s).find(qn("a:solidFill"))
            clr = sf[0]
            a = etree.SubElement(clr, qn("a:alpha"))
            a.set("val", str(int(fill_alpha * 1000)))
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(lw)
    style = s._element.find(qn("p:style"))
    if style is not None:
        s._element.remove(style)
    if shadow:
        add_shadow(s)
    else:
        sp = _sppr(s)
        etree.SubElement(sp, qn("a:effectLst"))
    s.text_frame.text = ""
    return s


def gradient_rect(slide, x, y, w, h, stops, angle=0):
    """stops: list of (pos 0..100, hex, alpha 0..100)."""
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.line.fill.background()
    style = s._element.find(qn("p:style"))
    if style is not None:
        s._element.remove(style)
    sp = _sppr(s)
    for tag in ("a:solidFill", "a:noFill", "a:gradFill"):
        for e in sp.findall(qn(tag)):
            sp.remove(e)
    grad = etree.Element(qn("a:gradFill"))
    grad.set("rotWithShape", "1")
    gs_lst = etree.SubElement(grad, qn("a:gsLst"))
    for pos, hx, alpha in stops:
        gs = etree.SubElement(gs_lst, qn("a:gs"))
        gs.set("pos", str(int(pos * 1000)))
        clr = etree.SubElement(gs, qn("a:srgbClr"))
        clr.set("val", hexof(hx))
        al = etree.SubElement(clr, qn("a:alpha"))
        al.set("val", str(int(alpha * 1000)))
    lin = etree.SubElement(grad, qn("a:lin"))
    lin.set("ang", str(int(angle * 60000)))
    lin.set("scaled", "0")
    geom = sp.find(qn("a:prstGeom"))
    geom.addnext(grad)
    etree.SubElement(sp, qn("a:effectLst"))
    return s


def pic(slide, path: Path, x, y, w, h, mode="cover", radius=0.14, focus=(0.5, 0.5),
        shadow=False, border=None, ellipse=False, zoom=1.0):
    """Place an image. mode='cover' crops to fill the box, 'contain' fits inside it."""
    iw, ih = Image.open(path).size
    ia, ba = iw / ih, w / h
    if mode == "contain":
        if ia > ba:
            nw, nh = w, w / ia
        else:
            nw, nh = h * ia, h
        x, y, w, h = x + (w - nw) / 2, y + (h - nh) / 2, nw, nh
        crop = (0, 0, 0, 0)
    else:
        if ia > ba:
            vis = ba / ia / zoom
            cx = 1 - vis
            vy = 1 - 1 / zoom
            crop = (cx * focus[0], vy * focus[1], cx * (1 - focus[0]), vy * (1 - focus[1]))
        else:
            vis = ia / ba / zoom
            cy = 1 - vis
            vx = 1 - 1 / zoom
            crop = (vx * focus[0], cy * focus[1], vx * (1 - focus[0]), cy * (1 - focus[1]))
    p = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    p.crop_left, p.crop_top, p.crop_right, p.crop_bottom = crop
    geom = _sppr(p).find(qn("a:prstGeom"))
    if ellipse:
        geom.set("prst", "ellipse")
    elif radius and radius > 0:
        geom.set("prst", "roundRect")
        av = geom.find(qn("a:avLst"))
        if av is None:
            av = etree.SubElement(geom, qn("a:avLst"))
        gd = etree.SubElement(av, qn("a:gd"))
        gd.set("name", "adj")
        gd.set("fmla", f"val {int(min(50000, radius / min(w, h) * 100000))}")
    if border:
        p.line.color.rgb = rgb(border[0])
        p.line.width = Pt(border[1])
    if shadow:
        add_shadow(p)
    return p


def text(slide, x, y, w, h, paras, anchor="t", inset=0.0, autofit=False):
    """paras: list of paragraphs; each paragraph is a dict or a list of run dicts.

    Paragraph dict keys: runs (list) or t (str), size, color, bold, font, align,
    after (pt), before (pt), line (multiple), spc (letter spacing, pt), bullet.
    """
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(inset)
    tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if isinstance(paras, (str, dict)):
        paras = [paras]
    for i, para in enumerate(paras):
        if isinstance(para, str):
            para = {"t": para}
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[para.get("align", "l")]
        if "after" in para:
            p.space_after = Pt(para["after"])
        if "before" in para:
            p.space_before = Pt(para["before"])
        p.line_spacing = para.get("line", 1.08)
        runs = para.get("runs") or [{"t": para.get("t", "")}]
        for rd in runs:
            r = p.add_run()
            r.text = rd["t"]
            f = r.font
            f.name = rd.get("font", para.get("font", FONT))
            f.size = Pt(rd.get("size", para.get("size", 14)))
            f.bold = rd.get("bold", para.get("bold", False))
            f.italic = rd.get("italic", para.get("italic", False))
            f.color.rgb = rgb(rd.get("color", para.get("color", "body")))
            spc = rd.get("spc", para.get("spc"))
            if spc is not None:
                r._r.get_or_add_rPr().set("spc", str(int(spc * 100)))
    return tb


_FONT_CACHE: dict = {}


def measure(label: str, size: float, bold: bool = False) -> float:
    """Rendered width of a single line of Segoe UI text, in inches."""
    from PIL import ImageFont
    key = (bold, int(size * 10))
    if key not in _FONT_CACHE:
        fname = "segoeuib.ttf" if bold else "segoeui.ttf"
        _FONT_CACHE[key] = ImageFont.truetype(str(Path(r"C:\Windows\Fonts") / fname), size=int(size * 10))
    return _FONT_CACHE[key].getlength(label) / 10 / 72


def pill(slide, x, y, label, fill="blue_t", color="blue", size=11, h=0.34, pad=0.16, bold=True, w=None, line=None):
    est = w if w is not None else measure(label, size, bold) + 2 * pad + 0.06
    b = box(slide, x, y, est, h, fill=fill, line=line, radius=h / 2)
    text(slide, x, y, est, h, {"t": label, "size": size, "bold": bold, "color": color, "align": "c",
                                "font": FONT}, anchor="m")
    return est


def badge(slide, x, y, d, label, fill="blue", color="white", size=13):
    s = box(slide, x, y, d, d, fill=fill, line=None, shape=MSO_SHAPE.OVAL)
    text(slide, x, y, d, d, {"t": label, "size": size, "bold": True, "color": color, "align": "c"}, anchor="m")
    return s


def logo(slide, x, y, scale=1.0, dark=False):
    d = 0.46 * scale
    box(slide, x, y, d, d, fill="amber", line=None, radius=0.1 * scale)
    text(slide, x, y - 0.01, d, d, {"t": "\u2693", "size": 17 * scale, "color": "white", "align": "c",
                                     "font": "Segoe UI Symbol"}, anchor="m")
    text(slide, x + d + 0.12 * scale, y - 0.02 * scale, 3.6 * scale, d * 0.55,
         {"t": "ADRITI", "size": 12.5 * scale, "bold": True, "color": "ink", "spc": 2.5}, anchor="m")
    text(slide, x + d + 0.12 * scale, y + d * 0.5, 3.6 * scale, d * 0.5,
         {"t": "MARITIME STUDIO", "size": 8.5 * scale, "color": "muted", "spc": 2.2, "font": FONT_SEMI}, anchor="m")


def chrome(slide, n, kicker, title, subtitle=None, accent="blue", title_size=30):
    # kicker with accent tick
    box(slide, MX, 0.52, 0.32, 0.06, fill=accent, line=None, radius=0.03)
    text(slide, MX + 0.44, 0.40, 9, 0.3, {"t": kicker.upper(), "size": 11, "bold": True, "color": accent,
                                          "spc": 2.4, "font": FONT_SEMI}, anchor="m")
    text(slide, MX, 0.74, SW - 2 * MX, 0.62, {"t": title, "size": title_size, "bold": True, "color": "ink",
                                              "line": 0.95}, anchor="t")
    if subtitle:
        text(slide, MX, 1.38, SW - 2 * MX - 0.5, 0.42, {"t": subtitle, "size": 15, "color": "body"}, anchor="t")
    footer(slide, n)


def footer(slide, n, light_bg=True):
    n = CUR[0]  # live slide number, so slides can be re-ordered freely
    text(slide, MX, 7.08, 6, 0.24, {"runs": [
        {"t": "ADRITI MARITIME STUDIO", "bold": True, "color": "ink", "spc": 1.6},
        {"t": "   \u00b7   Version 0.39   \u00b7   Client Showcase", "color": "muted"}], "size": 8.5}, anchor="m")
    text(slide, SW - MX - 1.5, 7.08, 1.5, 0.24, {"runs": [
        {"t": f"{n:02d}", "bold": True, "color": "ink"}, {"t": f" / {TOTAL}", "color": "muted"}],
        "size": 9, "align": "r"}, anchor="m")


def notes(slide, txt):
    slide.notes_slide.notes_text_frame.text = txt


def caption_chip(slide, x, y, label, w=None, size=10.5, right=None):
    est = w if w is not None else measure(label, size, True) + 0.42
    if right is not None:
        x = right - est
    box(slide, x, y, est, 0.32, fill="white", line=None, radius=0.16, shadow=True)
    text(slide, x, y, est, 0.32, {"t": label, "size": size, "color": "ink", "bold": True, "align": "c",
                                   "font": FONT}, anchor="m")
    return est


def check_item(slide, x, y, w, head, body, accent="blue", tint="blue_t", size=13):
    badge(slide, x, y + 0.02, 0.3, "\u2713", fill=tint, color=accent, size=11)
    text(slide, x + 0.44, y - 0.02, w - 0.44, 0.62, [
        {"runs": [{"t": head, "bold": True, "color": "ink"}, {"t": ("  " + body) if body else "", "color": "body"}],
         "size": size, "line": 1.05}])


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------
def s01_cover(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    # full-bleed wide render of the demo ship and its CFD Kelvin wake, faded into white on the left
    pic(s, A.src("hero"), 0, 0, SW, SH, mode="cover", radius=0, focus=(0.0, 0.4), zoom=1.12)
    gradient_rect(s, 0, 0, 8.4, SH, [(0, "white", 100), (52, "white", 92), (100, "white", 0)], angle=0)
    logo(s, 0.75, 0.7, 1.15)
    text(s, 0.75, 1.75, 6.0, 0.3, {"t": "CLIENT SHOWCASE  \u00b7  VERSION 0.39", "size": 11.5, "bold": True,
                                   "color": "blue", "spc": 2.6, "font": FONT_SEMI})
    text(s, 0.75, 2.1, 6.2, 2.2, [
        {"t": "Design it.", "size": 50, "bold": True, "color": "ink", "line": 0.92},
        {"t": "Test it.", "size": 50, "bold": True, "color": "ink", "line": 0.92},
        {"runs": [{"t": "Prove it.", "color": "blue"}], "size": 50, "bold": True, "line": 0.92},
    ])
    text(s, 0.75, 4.55, 5.1, 1.0, {"t": "The digital shipyard that takes a vessel from hull lines to virtual "
                                        "sea trials \u2014 before the first steel is cut.",
                                   "size": 17, "color": "body", "line": 1.12})
    x = 0.75
    for lbl, acc, tint in [("Hull", "blue", "blue_t"), ("Tow Tank", "indigo", "indigo_t"),
                           ("Propeller", "amber", "amber_t"), ("Power", "teal", "teal_t"),
                           ("Sea Trials", "violet", "violet_t"), ("Sign-off", "emerald", "emerald_t")]:
        x += pill(s, x, 5.75, lbl, fill=tint, color=acc, size=10.5, h=0.34, pad=0.14) + 0.09
    text(s, 0.75, 6.75, 5, 0.3, {"t": "December 2026", "size": 11, "color": "muted"})
    # floating spec card for the vessel in the picture
    cx, cy, cw_, ch_ = SW - 3.55, 0.5, 3.1, 1.32
    box(s, cx, cy, cw_, ch_, fill="white", line=None, radius=0.16, shadow=True, fill_alpha=94)
    text(s, cx + 0.22, cy + 0.14, cw_ - 0.4, 0.25, {"t": "IN THE PICTURE", "size": 8.5, "bold": True,
                                                   "color": "blue", "spc": 1.8})
    text(s, cx + 0.22, cy + 0.38, cw_ - 0.4, 0.9, [
        {"t": "142 m naval combatant at 20 knots", "size": 11.5, "bold": True, "color": "ink"},
        {"t": "Kelvin wake from the Studio's own two-phase CFD wave field, twin 5-blade propellers",
         "size": 9.5, "color": "body", "line": 1.05}])
    notes(s, "Welcome. Adriti Maritime Studio is a single desktop application that lets a design team take a "
             "ship from its hull lines all the way to virtual sea trials and a signed-off engineering dossier. "
             "The picture is built from the Studio's own results: our 142-metre demonstration combatant at 20 "
             "knots, sitting in the Kelvin wave pattern computed by the Studio's free-surface CFD. In the next few "
             "minutes we'll cover the idea, the workflow and what it delivers, and then go straight into the live "
             "software.")


def s02_questions(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 2, "The challenge", "Every ship is judged on four questions",
           "Get them right early and you save years of fuel, noise and redesign. Get them wrong and you live with it.")
    cards = [
        ("k_tank_wide", "How fast \u2014 and at what cost?", "Resistance and power decide engine size, fuel bill and range.",
         "blue", (0.35, 0.5), "cover"),
        ("cpp", "Which propeller fits this hull?", "The wrong choice costs efficiency and adds noise and vibration for decades.",
         "amber", (0.5, 0.5), "contain"),
        ("k_turn", "Is she safe and agile at sea?", "Stability, turning and stopping must meet strict international rules.",
         "violet", (0.5, 0.5), "contain"),
        ("ui6", "Can we prove it before we build?", "Owners, navies and class societies need evidence, not estimates.",
         "emerald", (0.0, 0.0), "cover"),
    ]
    cw, gap, y0 = 2.91, 0.163, 2.05
    for i, (key, q, line, acc, foc, mode) in enumerate(cards):
        x = MX + i * (cw + gap)
        box(s, x, y0, cw, 4.05, fill="white", line="line", radius=0.18, shadow=True)
        path = A.trimmed(key) if mode == "contain" else A.src(key)
        box(s, x + 0.12, y0 + 0.12, cw - 0.24, 2.0, fill=A.bg(key) if mode == "contain" else "canvas", line=None,
            radius=0.12)
        pic(s, path, x + 0.12, y0 + 0.12, cw - 0.24, 2.0, mode=mode, radius=0.12, focus=foc,
            zoom=1.0)
        badge(s, x + 0.22, y0 + 2.27, 0.4, str(i + 1), fill=acc, size=13)
        text(s, x + 0.22, y0 + 2.78, cw - 0.4, 0.62, {"t": q, "size": 15, "bold": True, "color": "ink", "line": 0.98})
        text(s, x + 0.22, y0 + 3.36, cw - 0.4, 0.66, {"t": line, "size": 11.5, "color": "body", "line": 1.05})
    box(s, MX, 6.28, SW - 2 * MX, 0.56, fill="coral_t", line=None, radius=0.28)
    text(s, MX, 6.28, SW - 2 * MX, 0.56, {"runs": [
        {"t": "Today, ", "color": "coral", "bold": True},
        {"t": "answering them takes months, several vendors and expensive model tests \u2014 and the answers rarely talk to each other.",
         "color": "ink"}], "size": 13.5, "align": "c"}, anchor="m")
    notes(s, "Whatever the vessel, four questions decide whether it is a success: how fast it goes and what it "
             "costs to run, which propeller suits the hull, whether it is safe and agile at sea, and whether all of "
             "that can be proven before steel is cut. Today these questions are answered by different tools and "
             "vendors, often months apart.")


def s03_problem(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 3, "The problem", "One design loop, two very different journeys",
           "Same six questions. Traditionally they are answered in a chain of disconnected tools; in the Studio, "
           "on one live model.", accent="coral")
    lab_w, fx, fw = 1.85, MX + 2.0, 7.95
    mx_ = fx + fw + 0.2
    mw = SW - MX - mx_

    # ---------------- lane 1: traditional ----------------
    y1 = 2.05
    box(s, MX, y1, SW - 2 * MX, 2.1, fill="coral_t", line=None, radius=0.18, fill_alpha=55)
    text(s, MX + 0.25, y1 + 0.25, lab_w, 0.3, {"t": "TRADITIONAL", "size": 10.5, "bold": True, "color": "coral",
                                               "spc": 2})
    text(s, MX + 0.25, y1 + 0.56, lab_w - 0.1, 1.2, {"t": "Sequential, siloed, manual hand-offs", "size": 12.5,
                                                     "bold": True, "color": "ink", "line": 1.05})
    tools = [("Hull CAD", "CAD tool"), ("Hydrostatics", "spreadsheet"), ("Tank test", "scale model"),
             ("Propeller", "outside vendor"), ("Noise", "specialist"), ("Sea trials", "the real ship")]
    bw, gap = 1.12, (fw - 6 * 1.12) / 5
    by = y1 + 0.28
    for i, (t1, t2) in enumerate(tools):
        x = fx + i * (bw + gap)
        box(s, x, by, bw, 1.05, fill="white", line="line", radius=0.12)
        text(s, x + 0.06, by + 0.18, bw - 0.12, 0.3, {"t": t1, "size": 11, "bold": True, "color": "ink",
                                                      "align": "c"})
        text(s, x + 0.06, by + 0.52, bw - 0.12, 0.3, {"t": t2, "size": 9.5, "color": "coral", "align": "c"})
        if i < 5:
            gx = x + bw
            ln = s.shapes.add_connector(1, Inches(gx + 0.04), Inches(by + 0.52), Inches(gx + gap - 0.04),
                                        Inches(by + 0.52))
            ln.line.color.rgb = rgb("coral")
            ln.line.width = Pt(1.5)
            ln.line.dash_style = 4
    # loop-back: every change restarts the chain
    ly = by + 1.32
    for (x1, y1_, x2, y2_) in [(fx + bw / 2, by + 1.07, fx + bw / 2, ly),
                               (fx + bw / 2, ly, fx + 5 * (bw + gap) + bw / 2, ly),
                               (fx + 5 * (bw + gap) + bw / 2, ly, fx + 5 * (bw + gap) + bw / 2, by + 1.07)]:
        ln = s.shapes.add_connector(1, Inches(x1), Inches(y1_), Inches(x2), Inches(y2_))
        ln.line.color.rgb = rgb("coral")
        ln.line.width = Pt(1.25)
        ln.line.dash_style = 4
    lbl = "a late finding sends the design back to the start"
    lw_ = measure(lbl, 9.5, True) + 0.4
    box(s, fx + fw / 2 - lw_ / 2, ly - 0.15, lw_, 0.3, fill="white", line="coral", radius=0.15, lw=0.75)
    text(s, fx + fw / 2 - lw_ / 2, ly - 0.15, lw_, 0.3, {"t": "\u21ba  " + lbl, "size": 9.5, "bold": True,
                                                         "color": "coral", "align": "c"}, anchor="m")
    box(s, mx_, y1 + 0.2, mw, 1.8, fill="white", line=None, radius=0.14, shadow=True)
    text(s, mx_, y1 + 0.32, mw, 1.6, [
        {"t": "Weeks", "size": 28, "bold": True, "color": "coral", "align": "c"},
        {"t": "per design loop", "size": 11.5, "bold": True, "color": "ink", "align": "c"},
        {"t": "5+ tools and vendors, every hand-off manual", "size": 9.5, "color": "body", "align": "c"}])

    # ---------------- lane 2: Adriti Studio ----------------
    y2 = 4.5
    box(s, MX, y2, SW - 2 * MX, 2.35, fill="blue_t", line=None, radius=0.18, fill_alpha=70)
    text(s, MX + 0.25, y2 + 0.25, lab_w, 0.3, {"t": "ADRITI STUDIO", "size": 10.5, "bold": True, "color": "blue",
                                               "spc": 2})
    text(s, MX + 0.25, y2 + 0.56, lab_w - 0.1, 1.2, {"t": "Connected, automatic, one live model", "size": 12.5,
                                                     "bold": True, "color": "ink", "line": 1.05})
    cwid = fw / 6 + 0.13
    for i, (name, acc, _t) in enumerate(STAGES):
        x = fx + i * (fw / 6)
        shp = MSO_SHAPE.PENTAGON if i == 0 else MSO_SHAPE.CHEVRON
        ch = box(s, x, y2 + 0.28, cwid, 0.82, fill=acc, line=None, shape=shp)
        ch.adjustments[0] = 0.28
        text(s, x + (0.12 if i == 0 else 0.3), y2 + 0.28, cwid - 0.42, 0.82,
             {"t": name.replace(" & ", " &\n").replace("Virtual ", "Virtual\n"), "size": 10, "bold": True,
              "color": "white", "line": 0.95}, anchor="m")
    # the shared model bar underneath
    box(s, fx, y2 + 1.28, fw, 0.42, fill="white", line="blue", radius=0.21, lw=1.0)
    text(s, fx, y2 + 1.28, fw, 0.42, {"runs": [
        {"t": "ONE SHARED SHIP MODEL  ", "bold": True, "color": "blue", "spc": 1.2},
        {"t": "geometry \u00b7 loading \u00b7 propulsor \u00b7 mission \u2014 read by every stage", "color": "ink"}],
        "size": 10.5, "align": "c"}, anchor="m")
    text(s, fx, y2 + 1.8, fw, 0.3, {"t": "\u21bb  A change anywhere re-runs only what it affects \u2014 "
                                         "out-of-date results are flagged automatically",
                                    "size": 9.5, "bold": True, "color": "blue", "align": "c"})
    box(s, mx_, y2 + 0.2, mw, 1.95, fill="white", line=None, radius=0.14, shadow=True)
    text(s, mx_, y2 + 0.36, mw, 1.7, [
        {"t": "Hours", "size": 28, "bold": True, "color": "blue", "align": "c"},
        {"t": "per design loop", "size": 11.5, "bold": True, "color": "ink", "align": "c"},
        {"t": "one workstation, zero re-typing", "size": 9.5, "color": "body", "align": "c"}])
    notes(s, "Here is the same design loop told two ways. Traditionally the hull is drawn in a CAD tool, exported, "
             "re-typed into a hydrostatics spreadsheet, sent as a scale model to a towing tank, passed to an outside "
             "propeller vendor and a noise specialist, and only fully proven on the real ship. Each arrow is a manual "
             "hand-off, and a late finding sends the design back to the start, so a loop takes weeks. In the Studio "
             "the six stages read one shared ship model; a change re-runs only what it affects and anything out of "
             "date is flagged automatically, so a loop takes hours on one workstation.")


def s04_idea(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 4, "Our idea", "One digital thread \u2014 how data flows through the Studio",
           "Every stage hands its results straight to the next, all sitting on one traceable ship model.")
    meds = [("k_hull", "cover", (0.5, 0.55), 1.45), ("above", "cover", (0.55, 0.3), 1.2),
            ("cpp", "contain", (0.5, 0.5), 1.0), ("stream_stern", "cover", (0.55, 0.4), 1.25),
            ("k_tank_wide", "cover", (0.3, 0.5), 1.5), ("ui6", "cover", (0.15, 0.3), 1.0)]
    computes = ["Hydrostatics & IMO stability", "Free-surface CFD resistance", "Live blade shaping, noise & strength",
                "Coupled self-propulsion", "Manoeuvring & seakeeping", "Audit, dossiers, CNC CAD & Fluent"]
    flows = ["Geometry, draught, trim, wetted area", "Resistance curve + wake field at the propeller",
             "Exact 3D blade CAD + performance", "Shaft speed, thrust, delivered power",
             "Manoeuvring & seakeeping verdicts"]
    d = 1.12
    pitch = (SW - 2 * MX - d) / 5
    yc = 3.08  # medallion top
    # data-flow cards above the connectors
    for i, f in enumerate(flows):
        cx = MX + d / 2 + (i + 0.5) * pitch
        w_ = pitch - 0.12
        box(s, cx - w_ / 2, 1.98, w_, 0.84, fill="white", line="line", radius=0.12, shadow=True)
        text(s, cx - w_ / 2 + 0.12, 2.04, w_ - 0.24, 0.24, {"t": "HANDS OVER", "size": 7.5, "bold": True,
                                                            "color": STAGES[i][1], "spc": 1.2})
        text(s, cx - w_ / 2 + 0.12, 2.27, w_ - 0.24, 0.55, {"t": f, "size": 10, "bold": True, "color": "ink",
                                                            "line": 1.0})
        # little tick from card to the line
        box(s, cx - 0.01, 2.82, 0.02, yc + d / 2 - 2.82 - 0.06, fill="line", line=None, shape=MSO_SHAPE.RECTANGLE)
    gradient_rect(s, MX + d / 2, yc + d / 2 - 0.035, SW - 2 * MX - d, 0.07,
                  [(0, "blue", 100), (40, "amber", 100), (70, "teal", 100), (100, "emerald", 100)], angle=0)
    for i, (key, mode, foc, zm) in enumerate(meds):
        x = MX + i * pitch
        name, acc, tint = STAGES[i]
        box(s, x - 0.06, yc - 0.06, d + 0.12, d + 0.12, fill="white", line=acc, lw=2.25, shape=MSO_SHAPE.OVAL,
            shadow=True)
        if mode == "contain":
            box(s, x, yc, d, d, fill=A.bg(key), line=None, shape=MSO_SHAPE.OVAL)
            pic(s, A.trimmed(key), x + 0.14, yc + 0.14, d - 0.28, d - 0.28, mode="contain", radius=0)
        else:
            pic(s, A.src(key), x, yc, d, d, mode="cover", ellipse=True, focus=foc, zoom=zm)
        badge(s, x + d - 0.24, yc - 0.06, 0.34, str(i + 1), fill=acc, size=11)
        text(s, x - 0.45, yc + d + 0.12, d + 0.9, 0.3, {"t": name, "size": 12.5, "bold": True, "color": "ink",
                                                        "align": "c"})
        text(s, x - 0.45, yc + d + 0.42, d + 0.9, 0.3, {"t": computes[i], "size": 9.5, "color": "body",
                                                        "align": "c"})
        # drop line to the backbone
        box(s, x + d / 2 - 0.01, yc + d + 0.76, 0.02, 5.28 - (yc + d + 0.76), fill=acc, line=None,
            shape=MSO_SHAPE.RECTANGLE)
    # backbone
    by = 5.28
    box(s, MX, by, SW - 2 * MX, 1.57, fill="soft", line=None, radius=0.18)
    text(s, MX + 0.3, by + 0.16, 4, 0.26, {"t": "THE BACKBONE  \u00b7  ONE SHARED SHIP MODEL", "size": 9.5,
                                           "bold": True, "color": "blue", "spc": 1.8})
    parts = [("Single definition", "geometry, loading, propulsor and mission, entered once"),
             ("Provenance ledger", "every number tagged with where it came from (T1 / T2 / T3)"),
             ("Change tracking", "edit the hull and downstream results are marked stale"),
             ("Quality gates", "five automatic checks before anything is signed off")]
    pw = (SW - 2 * MX - 0.6 - 3 * 0.15) / 4
    for i, (h, b) in enumerate(parts):
        x = MX + 0.3 + i * (pw + 0.15)
        box(s, x, by + 0.5, pw, 0.88, fill="white", line=None, radius=0.12)
        text(s, x + 0.18, by + 0.56, pw - 0.3, 0.8, [{"t": h, "size": 11.5, "bold": True, "color": "ink"},
                                                     {"t": b, "size": 9.5, "color": "body", "line": 1.02}],
             anchor="m")
    notes(s, "This is the idea in engineering terms. Six stages sit on one shared ship model. Each stage hands its "
             "results directly to the next: the hull stage passes geometry, draught, trim and wetted area to the tow "
             "tank; the tow tank passes the resistance curve and the wake field at the propeller to the propeller "
             "studio; the propeller passes blade geometry and performance curves to powering; powering passes shaft "
             "speed, thrust and delivered power to the sea trials; and everything lands in the dossier. Underneath, "
             "a provenance ledger tags every number with its source, change tracking marks anything that goes out "
             "of date, and five quality gates run before sign-off.")


def s05_product(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 5, "The product", "Meet Adriti Maritime Studio",
           "A modern desktop workspace that feels like one tool \u2014 because it is one tool.")
    x0, y0, w = MX, 1.98, 8.25
    h = w * 960 / 1600
    pic(s, A.src("ui3"), x0, y0, w, h, mode="cover", radius=0.12, shadow=True, border=("line", 0.75))
    callouts = [  # (px, py) on 1600x960 screenshot
        (560, 23, "Six guided stages", "Tabs across the top walk you from hull to sign-off \u2014 in order."),
        (1000, 23, "Right depth for every user", "Guided, Standard and Expert modes show as much detail as you need."),
        (690, 520, "Live 3D & surface check", "Rotate, x-ray, check blade smoothness and slice through the ship in 3D."),
        (1320, 600, "Instant blade shaping", "Adjust design curves and watch the 3D blade and key numbers update live."),
        (1112, 210, "One-click CAD & simulation", "Export reports, production CNC CAD and Ansys Fluent setups in one click."),
    ]
    lx = x0 + w + 0.35
    for i, (px, py, head, body) in enumerate(callouts):
        cx, cy = x0 + px / 1600 * w, y0 + py / 960 * h
        box(s, cx - 0.2, cy - 0.2, 0.4, 0.4, fill="amber", line="white", lw=2, shape=MSO_SHAPE.OVAL, shadow=True)
        text(s, cx - 0.2, cy - 0.2, 0.4, 0.4, {"t": str(i + 1), "size": 12, "bold": True, "color": "white",
                                               "align": "c"}, anchor="m")
        ly = y0 + 0.05 + i * 0.98
        badge(s, lx, ly, 0.36, str(i + 1), fill="amber_t", color="amber", size=12)
        text(s, lx + 0.5, ly - 0.03, SW - MX - lx - 0.5, 0.3, {"t": head, "size": 14, "bold": True, "color": "ink"})
        text(s, lx + 0.5, ly + 0.3, SW - MX - lx - 0.5, 0.6, {"t": body, "size": 11.5, "color": "body", "line": 1.05})
    notes(s, "This is the actual Studio, version 0.39, open on the propeller stage of our demonstration ship. Six "
             "numbered stages run across the top. The centre is a live 3D workspace. The right-hand side shows "
             "results and trade-off tables that update as you work, and every page can export reports and CAD in "
             "one click. Guided, Standard and Expert modes let a programme manager and a CFD specialist use the "
             "same tool at the depth that suits them.")


def s06_workflow(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 6, "How it works", "Six steps from idea to sign-off",
           "Each step hands its results straight to the next \u2014 no exports, no re-typing, no waiting.")
    data = [
        ("ui1", "cover", (0.42, 0.45), "Import the hull and check its shape, weight and stability.", "Stability & hydrostatics"),
        ("above", "cover", (0.55, 0.5), "Tow the full-size ship through virtual water at any speed.", "Resistance & wave pattern"),
        ("cpp", "contain", (0.5, 0.5), "Find and shape the best propeller for this exact hull.", "Optimised 3D blade"),
        ("ui4", "cover", (0.45, 0.45), "Match hull, propeller and engine at service speed.", "Engine power & fuel"),
        ("k_turn", "contain", (0.5, 0.5), "Turn, stop and ride rough seas \u2014 virtually.", "Manoeuvring & seakeeping"),
        ("ui6", "cover", (0.6, 0.35), "Sign off and hand over everything in one click.", "Reports, drawings, CAD"),
    ]
    gap = 0.14
    cw = (SW - 2 * MX - 5 * gap) / 6
    y0 = 2.1
    for i, (key, mode, foc, desc, get) in enumerate(data):
        title, acc, tint = STAGES[i]
        x = MX + i * (cw + gap)
        box(s, x, y0, cw, 4.72, fill="white", line="line", radius=0.16, shadow=True)
        box(s, x, y0, cw, 0.09, fill=acc, line=None, radius=0.04)
        path = A.trimmed(key) if mode == "contain" else A.src(key)
        box(s, x + 0.1, y0 + 0.2, cw - 0.2, 1.7, fill=A.bg(key) if mode == "contain" else "canvas", line=None,
            radius=0.1)
        pic(s, path, x + 0.1, y0 + 0.2, cw - 0.2, 1.7, mode=mode, radius=0.1, focus=foc,
            zoom=1.8 if key in ("ui1", "ui4", "ui6") else 1.0)
        text(s, x + 0.16, y0 + 2.05, cw - 0.3, 0.3, {"t": f"STEP {i + 1}", "size": 10, "bold": True, "color": acc, "spc": 2})
        text(s, x + 0.16, y0 + 2.33, cw - 0.3, 0.6, {"t": title, "size": 15, "bold": True, "color": "ink", "line": 0.98})
        text(s, x + 0.16, y0 + 2.98, cw - 0.3, 0.9, {"t": desc, "size": 11.5, "color": "body", "line": 1.08})
        box(s, x + 0.12, y0 + 3.95, cw - 0.24, 0.6, fill=tint, line=None, radius=0.1)
        text(s, x + 0.12, y0 + 3.95, cw - 0.24, 0.6, [
            {"t": "YOU GET", "size": 8, "bold": True, "color": acc, "spc": 1.5, "align": "c"},
            {"t": get, "size": 10.5, "bold": True, "color": "ink", "align": "c"}], anchor="m")
        if i < 5:
            ax = x + cw + gap / 2 - 0.14
            box(s, ax, y0 + 1.05 - 0.14, 0.28, 0.28, fill="white", line="line", shape=MSO_SHAPE.OVAL, shadow=True)
            text(s, ax, y0 + 1.05 - 0.14, 0.28, 0.28, {"t": "\u203a", "size": 14, "bold": True, "color": "ink",
                                                        "align": "c"}, anchor="m")
    notes(s, "Here is the whole workflow on one page. Six steps, each feeding the next: hull and stability, the "
             "virtual tow tank, the propeller studio, powering, virtual sea trials, and reports and delivery. The "
             "next slides take each step in turn and show what you see and what you get.")


def stage_header(s, n, idx, title, intro, left=True, x=None, w=4.75):
    name, acc, tint = STAGES[idx]
    x = MX if x is None else x
    box(s, x, 0.55, 0.06, 0.32, fill=acc, line=None, radius=0.03)
    text(s, x + 0.18, 0.5, 6, 0.42, {"runs": [
        {"t": f"STEP {idx + 1} OF 6  ", "color": acc, "bold": True},
        {"t": "\u00b7  " + name.upper(), "color": "muted", "bold": True}], "size": 11, "spc": 2.2,
        "font": FONT_SEMI}, anchor="m")
    text(s, x, 1.05, w, 1.4, {"t": title, "size": 30, "bold": True, "color": "ink", "line": 0.95})
    text(s, x, 2.48, w, 1.1, {"t": intro, "size": 14, "color": "body", "line": 1.12})
    footer(s, n)
    return acc, tint


def you_get(s, x, y, items, acc, tint, w=4.75):
    text(s, x, y, w, 0.28, {"t": "WHAT YOU GET", "size": 10, "bold": True, "color": acc, "spc": 2})
    cx, cy = x, y + 0.36
    for it in items:
        est = measure(it, 10.5, True) + 0.34
        if cx + est > x + w:
            cx, cy = x, cy + 0.44
        pill(s, cx, cy, it, fill=tint, color=acc, size=10.5, h=0.36, w=est)
        cx += est + 0.1


def tech_strip(s, x, y, w, body, acc, tint):
    """Small 'under the hood' technical footnote box."""
    box(s, x, y, w, 0.5, fill="canvas", line="line", radius=0.1, lw=0.5)
    box(s, x, y + 0.1, 0.05, 0.3, fill=acc, line=None, radius=0.02)
    text(s, x + 0.16, y, w - 0.26, 0.5, {"runs": [
        {"t": "UNDER THE HOOD   ", "bold": True, "color": acc, "size": 8.5, "spc": 1.2},
        {"t": body, "color": "body", "size": 9.5}], "line": 1.0}, anchor="m")


def s07_hull(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    acc, tint = stage_header(s, 7, 0, "Bring any hull. The Studio understands it.",
                             "Start from your existing design files. The Studio reads the geometry, repairs small "
                             "gaps and builds a precise digital twin of the hull.")
    pts = [("Reads your CAD", "standard hull and CAD formats, whole or half hulls"),
           ("Weighs and floats it", "displacement, draught, trim and wetted area \u2014 automatically"),
           ("Checks stability", "against international (IMO) intact-stability rules"),
           ("Adds the details", "shafts, struts, rudders and bilge keels on the model")]
    for i, (h, b) in enumerate(pts):
        check_item(s, MX, 3.55 + i * 0.5, 4.75, h, b, acc, tint, size=12.5)
    you_get(s, MX, 5.6, ["Hydrostatic tables", "Stability curve", "3D hull model"], acc, tint)
    tech_strip(s, MX, 6.45, 4.75, "OpenCascade CAD kernel \u00b7 STEP / IGES / STL import with watertight healing "
               "\u00b7 IMO 2008 Intact Stability Code checks", acc, tint)
    # imagery
    pic(s, A.src("ui1"), 5.95, 0.55, 6.8, 6.8 * 0.6, mode="cover", radius=0.12, shadow=True, border=("line", 0.75))
    box(s, 5.55, 4.15, 3.85, 2.75, fill="white", line="line", radius=0.16, shadow=True)
    pic(s, A.src("g_hull"), 5.65, 4.22, 3.65, 2.55, mode="cover", radius=0.1, zoom=1.12, focus=(0.5, 0.6))
    caption_chip(s, 5.75, 6.47, "3D hull with appendages", size=10)
    box(s, 9.6, 4.6, 3.15, 2.3, fill="white", line="line", radius=0.16, shadow=True)
    pic(s, A.trimmed("gz"), 9.72, 4.7, 2.91, 1.75, mode="contain", radius=0)
    text(s, 9.72, 6.47, 2.91, 0.3, {"t": "Stability curve, auto-checked", "size": 10, "bold": True, "color": "ink",
                                     "align": "c"})
    notes(s, "Step one. You bring your existing hull, in any of the usual CAD formats. The Studio checks and heals "
             "the geometry, then works out how the ship floats: displacement, draught, trim and wetted surface. It "
             "checks stability against the IMO rules and lets you add appendages such as shafts, struts and "
             "rudders. The screenshot is the hull page of the Studio; the animation is the 3D model of our 142-metre "
             "demonstration ship.")


def s08_tank(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    # full ship, wide 16:9 animated view
    iw = 7.15
    ih = iw * 9 / 16
    box(s, MX, 0.55, iw, ih, fill="white", line="line", radius=0.18, shadow=True)
    pic(s, A.src("g_tank_wide"), MX + 0.08, 0.63, iw - 0.16, ih - 0.16, mode="cover", radius=0.12)
    caption_chip(s, MX + 0.22, 0.55 + ih - 0.5, "Animated  \u00b7  142 m ship in its own Kelvin wave field", size=10)
    # live telemetry card (real demo-run values)
    tx, ty, tw_, th_ = MX + iw - 2.3, 0.75, 2.1, 1.62
    box(s, tx, ty, tw_, th_, fill="white", line=None, radius=0.14, shadow=True, fill_alpha=94)
    text(s, tx + 0.18, ty + 0.1, tw_ - 0.3, 0.25, {"t": "RESULT AT 20 KNOTS", "size": 8, "bold": True,
                                                  "color": "indigo", "spc": 1.4})
    rows = [("542 kN", "total resistance"), ("5.58 MW", "towing power"), ("0.99 M", "mesh cells")]
    for i, (v, l_) in enumerate(rows):
        text(s, tx + 0.18, ty + 0.38 + i * 0.4, tw_ - 0.3, 0.38, {"runs": [
            {"t": v, "bold": True, "color": "ink", "size": 14}, {"t": "  " + l_, "color": "body", "size": 9.5}]},
             anchor="m")
    ty2 = 0.55 + ih + 0.17
    th2 = 6.87 - ty2
    pic(s, A.src("stream_stern"), MX, ty2, 3.5, th2, mode="cover", radius=0.14, shadow=True, focus=(0.55, 0.25),
        zoom=1.3)
    caption_chip(s, MX + 0.12, ty2 + th2 - 0.43, "Flow into the propellers", size=9.5)
    pic(s, A.src("rhull"), MX + 3.65, ty2, 3.5, th2, mode="cover", radius=0.14, shadow=True, focus=(0.45, 0.3),
        zoom=1.35)
    caption_chip(s, MX + 3.77, ty2 + th2 - 0.43, "Pressure on the hull", size=9.5)
    x = 8.05
    acc, tint = stage_header(s, 8, 1, "A full-scale towing tank on your desk.",
                             "No scale model, no tank booking. The Studio tows the real-size ship through virtual "
                             "water \u2014 and shows you exactly what happens around it.", x=x, w=4.7)
    pts = [("Any speed, any loading", "change draught or trim in a few clicks"),
           ("See the water move", "waves, flow lines and pressure on the hull"),
           ("Know where drag comes from", "friction vs. wave-making, station by station"),
           ("Industry-grade engine", "Ansys Fluent, accelerated on your GPU")]
    for i, (h, b) in enumerate(pts):
        check_item(s, x, 3.55 + i * 0.5, 4.7, h, b, acc, tint, size=12.5)
    you_get(s, x, 5.6, ["Resistance curve", "Flow images", "Propeller wake"], acc, tint, w=4.7)
    tech_strip(s, x, 6.45, 4.7, "Two-phase VOF free surface \u00b7 SST k-omega \u00b7 poly-hexcore mesh with 8 "
               "prism layers \u00b7 ITTC domain sizing \u00b7 Fluent 2026 R1", acc, tint)
    notes(s, "Step two is the virtual tow tank. Instead of building a scale model and waiting for tank time, the "
             "Studio tows the real-size ship through virtual water at any speed or loading. Here is the whole "
             "142-metre ship at 20 knots in the wave field the Studio computed. For this case: about 542 kilonewtons "
             "of total resistance, 5.6 megawatts of towing power, on a mesh of about one million cells. Under the "
             "hood it is Ansys Fluent with a two-phase free surface, SST k-omega turbulence and a poly-hexcore mesh "
             "with prism layers on the hull, all set up automatically.")


def s09_prop(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    acc, tint = stage_header(s, 9, 2, "The right propeller, shaped for your ship.",
                             "The Studio screens ten propulsor families, then sculpts every blade to the exact flow "
                             "behind your hull.")
    pts = [("Automatic shortlist", "best propulsor type, size and blade count"),
           ("Tuned to your wake", "for higher efficiency and smoother running"),
           ("Quiet by design", "checks cavitation, underwater noise and vibration"),
           ("Strong enough", "3D structural check of every blade")]
    for i, (h, b) in enumerate(pts):
        check_item(s, MX, 3.55 + i * 0.5, 4.75, h, b, acc, tint, size=12.5)
    you_get(s, MX, 5.6, ["Optimised blade", "Noise margins", "Strength check"], acc, tint)
    tech_strip(s, MX, 6.45, 4.75, "3D panel method + Ansys Fluent rotor CFD \u00b7 cavitation and ISO 17208 "
               "underwater-noise checks \u00b7 3D finite-element blade strength", acc, tint)
    box(s, 5.75, 0.55, 7.0, 4.02, fill="white", line="line", radius=0.18, shadow=True)
    pic(s, A.src("g_cpp_pitch"), 5.83, 0.61, 6.84, 3.85, mode="contain", radius=0.1)
    pill(s, 5.95, 4.15, "3D ANIMATION", fill=tint, color=acc, size=8.5, h=0.28, pad=0.12)
    box(s, 5.75, 4.74, 3.42, 2.15, fill="white", line="line", radius=0.16, shadow=True)
    pic(s, A.trimmed("stress"), 5.85, 4.82, 3.22, 1.66, mode="contain", radius=0)
    text(s, 5.85, 6.52, 3.22, 0.3, {"t": "Blade strength map", "size": 10, "bold": True, "color": "ink", "align": "c"})
    pic(s, A.src("ui3cpp"), 9.33, 4.74, 3.42, 2.15, mode="cover", radius=0.14, shadow=True, zoom=1.6, focus=(0.55, 0.3),
        border=("line", 0.75))
    caption_chip(s, 9.45, 6.47, "Propeller page in the Studio", size=9.5)
    notes(s, "Step three, the propeller studio. The Studio first screens ten propulsor families and shortlists the "
             "best type, size and blade count. Then it shapes each blade to the actual flow behind your hull, checks "
             "cavitation, underwater noise and vibration, and confirms the blade is strong enough with a 3D "
             "structural check. The animation shows the demonstration ship's five-blade controllable-pitch propeller: "
             "each blade is bolted to a circular palm in the spherical hub, and blade, palm and bolts turn together "
             "as one rigid body about the spindle axis, from +30 degrees ahead through zero thrust to -26 degrees "
             "astern at constant shaft speed.")


def s09b_realtime_sculpt(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    acc, tint = stage_header(
        s, 11, 2,
        "Shape any blade live.\nSpot flaws early.",
        "Adjust pitch, skew or tip curl and see the 3D propeller respond on the spot \u2014 exploring dozens of "
        "options in minutes without waiting on external CAD.",
    )
    pts = [
        ("Instant interactive shaping", "drag any curve and see the 3D blades update live"),
        ("Optical quality check", "reflection stripes reveal surface ripples before tooling"),
        ("See where changes pay off", "colour maps show which zones drive thrust and noise"),
        ("Slice open any detail", "inspect foil thickness, hub fillets and nozzle tip gaps"),
    ]
    for i, (h, b) in enumerate(pts):
        check_item(s, MX, 3.55 + i * 0.5, 4.75, h, b, acc, tint, size=12.2)
    you_get(s, MX, 5.6, ["Live 3D shaping", "Surface check", "Faster turns"], acc, tint)
    tech_strip(
        s, MX, 6.45, 4.75,
        "Smooth hydrofoil surfaces from leading edge to hub fillet \u00b7 automatic fairness check before "
        "simulation or CNC export",
        acc, tint,
    )
    # Top-right: Live interactive blade-shaping animated GIF
    box(s, 5.75, 0.55, 7.0, 3.82, fill="white", line="line", radius=0.18, shadow=True)
    pic(s, A.src("g_jit_morph"), 5.83, 0.62, 6.84, 3.68, mode="contain", radius=0.1)
    pill(s, 5.95, 3.96, "LIVE 3D SHAPING", fill=tint, color=acc, size=8.5, h=0.28, pad=0.12)
    # Bottom-right left card: 4-mode visual surface inspection quad
    box(s, 5.75, 4.52, 4.18, 2.38, fill="white", line="line", radius=0.16, shadow=True)
    pic(s, A.src("glsl_quad"), 5.82, 4.59, 4.04, 2.24, mode="contain", radius=0.08)
    # Bottom-right right card: Light Studio UI with optical stripes & deliverables
    pic(s, A.src("ui3_unified"), 10.08, 4.52, 2.67, 2.38, mode="cover", radius=0.14, shadow=True,
        focus=(0.52, 0.5), border=("line", 0.75))
    caption_chip(s, 10.16, 6.48, "Live surface check in Studio", size=9.0)
    notes(
        s,
        "Here is how this helps your engineering team day to day. Instead of sending every small propeller tweak "
        "back to a separate CAD specialist and waiting days, the naval architect drags any pitch, chord, skew or "
        "tip-curl curve and sees the 3D propeller respond immediately on screen. Built-in optical reflection "
        "stripes, leading-edge smoothness maps, design-impact highlights and 3D cross-sections catch unfair "
        "ripples, cavitation hotspots and clearance issues right at the desk — long before expensive CFD runs or "
        "5-axis foundry tooling begin.",
    )


def s10_family(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 12, "Propulsor library", "Every propulsor family, in one continuous workflow.",
           "Six propulsor families plus 5 hub shapes and 5 fairwater / boss caps \u2014 designed, compared and "
           "delivered the same way.",
           accent="amber")
    tiles = [
        ("cpp", "Controllable-pitch (CPP)", "Slew pitch ahead to astern at constant RPM \u2014 checked so blades never clash."),
        ("kappel", "Tip-raked (Kappel & CLT)", "Curled blade tips that cut tip-vortex losses, fuel burn and underwater noise."),
        ("pbcf", "Boss-cap fins & stators", "Hub fins and upstream pre-swirl vanes that recover energy lost in the wake swirl."),
        ("pumpjet", "Shrouded pump-jet", "Ducted rotor and stator package for ultra-quiet submarines and UUVs."),
        ("fleet6", "Ducted Kort nozzles", "Fixed or steerable shrouds delivering maximum low-speed pull for tugs & workboats."),
        ("fleet3", "High-skew & ice-class FPP", "Low-vibration blades tailored for merchant ships, fast craft and polar ice rules."),
    ]
    cols, gap = 3, 0.22
    tw = (SW - 2 * MX - (cols - 1) * gap) / cols
    th = 2.32
    for i, (key, name, line) in enumerate(tiles):
        r, c = divmod(i, cols)
        x, y = MX + c * (tw + gap), 2.05 + r * (th + 0.2)
        box(s, x, y, tw, th, fill="white", line="line", radius=0.18, shadow=True)
        box(s, x + 0.12, y + 0.12, 1.85, th - 0.24, fill=A.bg(key), line=None, radius=0.14)
        pic(s, A.trimmed(key), x + 0.2, y + 0.2, 1.69, th - 0.4, mode="contain", radius=0)
        text(s, x + 2.15, y + 0.32, tw - 2.3, 0.3, {"t": f"0{i + 1}", "size": 11, "bold": True, "color": "amber", "spc": 1.5})
        text(s, x + 2.15, y + 0.62, tw - 2.3, 0.7, {"t": name, "size": 15.0, "bold": True, "color": "ink", "line": 0.98})
        text(s, x + 2.15, y + 1.3, tw - 2.3, 0.95, {"t": line, "size": 10.8, "color": "body", "line": 1.08})
    notes(s, "Every propulsor family runs inside the exact same six-stage Studio workflow: controllable-pitch "
             "propellers with automatic astern blade-clash checks; fuel-saving tip-raked Kappel and CLT blades; "
             "boss-cap fins and upstream pre-swirl stators; quiet shrouded pump-jets; fixed or steerable Kort "
             "nozzles for tugs and offshore vessels; and high-skew or ice-class fixed-pitch propellers. Every option "
             "is designed and scored on the same basis, so your choice is backed by fair numbers.")


def s10b_re_and_memetic(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(
        s, 13,
        "Step 3  \u00b7  Retrofit & smart optimisation",
        "Start from an existing propeller \u2014 and unlock hidden savings",
        "Turn a 3D scan or legacy offset table into an editable digital twin, then let the Studio find quieter, "
        "more efficient shapes.",
        accent="amber",
    )
    box(s, MX, 1.98, 8.05, 4.90, fill="white", line="line", radius=0.18, shadow=True)
    pic(s, A.src("re_memetic"), MX + 0.08, 2.06, 7.89, 4.74, mode="contain", radius=0.1)

    rx = MX + 8.28
    rw = SW - MX - rx
    cards = [
        ("Retrofit Without Original CAD", "blue", "blue_t",
         "Bring a 3D laser scan, vendor CAD file or offset spreadsheet \u2014 the Studio rebuilds a clean, editable "
         "propeller in seconds (within 0.1 mm)."),
        ("Best Balance of Fuel & Noise", "emerald", "emerald_t",
         "Explores hundreds of concepts broadly, then fine-tunes the winners for lowest fuel burn and vibration at "
         "your exact required thrust."),
        ("Compensated for Water Load", "amber", "amber_t",
         "Accounts for how blades flex under load, so the machined propeller twists naturally into its ideal "
         "running pitch at full power."),
        ("Built-In Class Compliance", "violet", "violet_t",
         "Every candidate is checked automatically against DNV and ABS blade strength and cavitation limits before "
         "it reaches your shortlist."),
    ]
    ch = 1.13
    gap = (4.90 - 4 * ch) / 3
    for i, (head, acc, tint, body) in enumerate(cards):
        y = 1.98 + i * (ch + gap)
        box(s, rx, y, rw, ch, fill="white", line="line", radius=0.14, shadow=True)
        box(s, rx, y + 0.14, 0.06, ch - 0.28, fill=acc, line=None, radius=0.03)
        pill(s, rx + 0.18, y + 0.12, f"0{i + 1}  \u00b7  {head}", fill=tint, color=acc, size=9.2, h=0.28, pad=0.10)
        text(s, rx + 0.18, y + 0.45, rw - 0.30, ch - 0.50,
             {"t": body, "size": 9.8, "color": "body", "line": 1.05})
    notes(
        s,
        "For fleet upgrades and retrofits, ships often lack editable 3D propeller CAD. Drop in a laser scan, a "
        "vendor file or an ISO 484 offset table from an old drawing: the Studio reconstructs an editable digital "
        "twin to within a tenth of a millimetre. From that baseline, the optimiser explores hundreds of variants "
        "and fine-tunes the best trade-offs between fuel savings and quiet running — while checking DNV and ABS "
        "strength rules and pre-compensating the manufacturing shape for blade flex under load.",
    )


def s10c_periodic_cad(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    # Top-left: Single-passage Ansys Fluent rotor test render
    iw = 7.18
    ih = 4.22
    box(s, MX, 0.55, iw, ih, fill="white", line="line", radius=0.18, shadow=True)
    pic(s, A.src("periodic_fluent"), MX + 0.08, 0.63, iw - 0.16, ih - 0.16, mode="contain", radius=0.1)

    # Bottom-left: 3 customer-value deliverable cards
    cy = 4.94
    ch = 1.94
    cw_tile = (iw - 2 * 0.16) / 3
    deliverables = [
        ("Production STEP CAD", "blue", "blue_t", "True smooth solids",
         "Exact smooth 3D solids \u2014 monobloc hubs or individual bolted CPP blades \u2014 ready straight for 5-axis CNC."),
        ("Clean Rhino & IGES", "amber", "amber_t", "Seam-free blade roots",
         "Hub and nozzle surfaces split neatly between blades so root fillets machine cleanly without seam defects."),
        ("Ansys Fluent Package", "teal", "teal_t", "80% smaller CFD run",
         "Complete single-passage geometry, boundary-layer meshing script and solver setup ready to run immediately."),
    ]
    for i, (head, acc_t, tint_t, kpi, desc) in enumerate(deliverables):
        tx = MX + i * (cw_tile + 0.16)
        box(s, tx, cy, cw_tile, ch, fill="white", line="line", radius=0.16, shadow=True)
        pill(s, tx + 0.14, cy + 0.14, head, fill=tint_t, color=acc_t, size=9.2, h=0.28, pad=0.10)
        text(s, tx + 0.16, cy + 0.50, cw_tile - 0.30, 0.32,
             {"t": kpi, "size": 12.0, "bold": True, "color": "ink"})
        text(s, tx + 0.16, cy + 0.84, cw_tile - 0.30, 1.02,
             {"t": desc, "size": 9.5, "color": "body", "line": 1.05})

    # Right column: Customer speed & manufacturing hand-off summary
    x = 8.05
    acc, tint = stage_header(
        s, 14, 2,
        "5\u00d7 faster rotor tests. Production-ready CAD.",
        "Verify your propeller in Ansys Fluent in one-fifth the usual run time \u2014 and hand the foundry smooth, "
        "exact 3D solids.",
        x=x, w=4.7,
    )
    pts = [
        ("5\u00d7 faster Ansys Fluent runs", "models one blade passage instead of the whole wheel"),
        ("Handles high-skew blades", "curved passage walls follow blade twist cleanly"),
        ("Zero manual CFD setup", "writes the full Fluent meshing and solver workflow"),
        ("Direct to 5-axis CNC", "exports exact smooth STEP, IGES and Rhino solids"),
    ]
    for i, (h, b) in enumerate(pts):
        check_item(s, x, 3.55 + i * 0.5, 4.7, h, b, acc, tint, size=12.2)
    you_get(s, x, 5.6, ["5\u00d7 faster CFD", "Exact CNC CAD", "1-click setup"], acc, tint, w=4.7)
    tech_strip(
        s, x, 6.45, 4.7,
        "Rotational-periodic single-passage Ansys Fluent 2026 R1 workflow \u00b7 STEP AP242, IGES 5.3 & Rhino .3dm",
        acc, tint,
    )
    notes(
        s,
        "Once you have chosen a propeller, you gain twice: in simulation time and in workshop hand-off. Instead of "
        "meshing all five or seven blades for a heavy rotor CFD check, one click builds a curved single-passage "
        "model for Ansys Fluent — cutting mesh size by 80 percent and delivering the same full-wheel answer five "
        "times faster, with zero manual setup. At the same time, the Studio exports smooth, exact STEP, IGES and "
        "Rhino CAD — both the hot running shape and the cold pre-twisted CNC machining shape — ready for the "
        "foundry and 5-axis milling.",
    )


def s11_power(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    acc, tint = stage_header(s, 11, 3, "From hull drag to engine size.",
                             "The Studio balances hull, propeller and engine just like a real ship at sea, and "
                             "tells you the shaft speed, power and fuel needed at service speed.")
    pts = [("Finds the balance point", "where propeller thrust meets hull drag"),
           ("Adds real-world margins", "for weather, waves and hull fouling"),
           ("Sizes the engine", "and estimates fuel burned per day"),
           ("Any layout", "single, twin or multi-shaft ships")]
    for i, (h, b) in enumerate(pts):
        check_item(s, MX, 3.55 + i * 0.5, 4.75, h, b, acc, tint, size=12.5)
    you_get(s, MX, 5.6, ["Shaft speed", "Engine power", "Fuel per day"], acc, tint)
    tech_strip(s, MX, 6.45, 4.75, "Two-pass coupled self-propulsion CFD \u00b7 propellers modelled in the hull's "
               "own wake \u00b7 ITTC 1978 full-scale extrapolation", acc, tint)
    # native power waterfall
    x0, y0, w, h = 5.75, 0.55, 7.0, 4.3
    box(s, x0, y0, w, h, fill="white", line="line", radius=0.18, shadow=True)
    text(s, x0 + 0.35, y0 + 0.25, w - 0.7, 0.3, {"t": "POWER CHAIN  \u00b7  142 m TWIN-SHAFT SHIP AT 20 KNOTS",
                                                  "size": 10, "bold": True, "color": acc, "spc": 1.6})
    bars = [("Towing power, hull with appendages", 5.58, "1A9CB0"),
            ("Delivered by the propellers in calm water", 8.39, "11877C"),
            ("With a 15% weather & fouling margin", 9.65, "0E6E70"), ("Engine (brake) power selected", 9.85, "0B1F3A")]
    maxv = 10.5
    bx, bw = x0 + 0.35, w - 0.7 - 1.25
    for i, (lbl, v, col) in enumerate(bars):
        y = y0 + 0.75 + i * 0.86
        text(s, bx, y, bw, 0.28, {"t": lbl, "size": 11.5, "color": "body"})
        box(s, bx, y + 0.32, bw, 0.32, fill="canvas", line=None, radius=0.16)
        box(s, bx, y + 0.32, bw * v / maxv, 0.32, fill=col, line=None, radius=0.16)
        text(s, bx + bw + 0.15, y + 0.2, 1.1, 0.5, {"runs": [{"t": f"{v:.2f}", "bold": True, "color": "ink", "size": 18},
                                                            {"t": " MW", "color": "muted", "size": 11}]}, anchor="m")
    # result chips row
    stats = [("108.4 RPM", "shaft speed where thrust = drag"), ("64%", "overall propulsive efficiency"),
             ("2 passes", "hull\u2013propeller loop converged")]
    sw_ = (w - 0.2 * 2) / 3
    for i, (big, small) in enumerate(stats):
        x = x0 + i * (sw_ + 0.2)
        box(s, x, 5.05, sw_, 1.82, fill=tint, line=None, radius=0.16)
        text(s, x, 5.05, sw_, 1.82, [{"t": big, "size": 26, "bold": True, "color": acc, "align": "c"},
                                     {"t": small, "size": 11, "color": "body", "align": "c"}], anchor="m")
    notes(s, "Step four, powering. Here the Studio puts hull and propeller together and finds the point where "
             "thrust exactly balances drag, just as on a real ship. For our demonstration ship at 20 knots, from the "
             "actual run: towing the hull with its appendages takes about 5.6 megawatts; the two propellers must "
             "deliver 8.4 megawatts in calm water; a 15 percent weather and fouling margin takes that to 9.65; and "
             "the engine is matched at 9.85 megawatts, with the shafts turning at 108.4 RPM and an overall "
             "propulsive efficiency of about 64 percent. The hull-propeller interaction loop converged in two "
             "passes.")


def s12_trials(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    name, acc, tint = STAGES[4]
    chrome(s, 13, "Step 5 of 6  \u00b7  Virtual sea trials", "Turning & emergency stop \u2014 before the ship exists",
           "The Studio's 6-DOF manoeuvring model sails the full-size ship through IMO turns, zig-zags and CPP "
           "crash-stops.", accent=acc)
    cw_ = (SW - 2 * MX - 0.22) / 2
    ch_ = cw_ * 9 / 16
    cards = [("g_turn_3d", "3D ANIMATION"),
             ("g_stop_3d", "3D ANIMATION")]
    for i, (key, cap) in enumerate(cards):
        x = MX + i * (cw_ + 0.22)
        box(s, x, 1.98, cw_, ch_, fill="white", line="line", radius=0.16, shadow=True)
        pic(s, A.gif_end_first(key), x + 0.06, 2.04, cw_ - 0.12, ch_ - 0.12, mode="contain", radius=0.1)
        pill(s, x + 0.16, 1.98 + ch_ - 0.42, cap, fill=tint, color=acc, size=8.5, h=0.28, pad=0.12)
    kpis = [("367 m", "Advance in 35\u00b0 turn", "IMO limit 639 m  \u00b7  PASS"),
            ("321 m", "Tactical diameter", "IMO limit 710 m  \u00b7  PASS"),
            ("75 s / 379 m", "CPP crash-stop from 20 kn", "2.7 L vs. 15 L IMO limit  \u00b7  PASS"),
            ("20.1\u00b0", "20/20 zig-zag overshoot", "IMO limit 25\u00b0  \u00b7  PASS")]
    kw_ = (SW - 2 * MX - 3 * 0.18) / 4
    ky = 1.98 + ch_ + 0.18
    kh = 6.88 - ky
    for i, (big, l1, l2) in enumerate(kpis):
        x = MX + i * (kw_ + 0.18)
        box(s, x, ky, kw_, kh, fill=tint, line=None, radius=0.14)
        text(s, x + 0.22, ky + 0.12, kw_ - 0.36, 0.48, {"t": big, "size": 22, "bold": True, "color": acc})
        text(s, x + 0.22, ky + 0.62, kw_ - 0.36, 0.65, [
            {"t": l1, "size": 11, "bold": True, "color": "ink"}, {"t": l2, "size": 10, "color": "body"}])
    notes(s, "Step five, virtual sea trials \u2014 starting with manoeuvring. Both animations come directly from the "
             "Studio's 6-DOF manoeuvring model on our 142-metre demonstration ship. On the left, a 35-degree "
             "hard-over turn: advance is 367 metres and tactical diameter is 321 metres, both well inside the IMO "
             "MSC.137(76) limits. On the right, an emergency crash-stop from 20 knots: the controllable-pitch "
             "blades slew from +30 degrees ahead to minus 26 degrees astern at constant shaft speed, bringing the "
             "ship to a halt in 75 seconds over 379 metres \u2014 2.7 ship lengths against the 15-length IMO limit.")


def s12b_seakeeping(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    name, acc, tint = STAGES[4]
    chrome(s, 14, "Step 5 of 6  \u00b7  Seakeeping & operability", "Rough-sea motion & 360\u00b0 operability",
           "Heave, pitch and roll in irregular waves across every heading \u2014 checking slamming, comfort and flight-deck limits.",
           accent=acc)
    iw = 7.35
    ih = iw * 9 / 16
    box(s, MX, 1.98, iw, ih, fill="white", line="line", radius=0.18, shadow=True)
    pic(s, A.src("g_seas_3d"), MX + 0.08, 2.06, iw - 0.16, ih - 0.16, mode="contain", radius=0.12)
    caption_chip(s, MX + 0.2, 1.98 + ih - 0.46,
                 "Animated  \u00b7  irregular bow seas (Hs 4.0 m, Tp 10 s, 20 kn)", size=9.5)
    tech_strip(s, MX, 1.98 + ih + 0.18, iw,
               "2D Frank close-fit strip theory + 2.5D high-speed RAOs \u00b7 JONSWAP irregular wave spectrum "
               "\u00b7 NATO STANAG 4154 & helicopter SHOL criteria", acc, tint)
    # right column: operability KPI + polar/checks
    x = MX + iw + 0.25
    rw = SW - MX - x
    box(s, x, 1.98, rw, 1.28, fill=tint, line=None, radius=0.16)
    text(s, x + 0.25, 2.04, 1.85, 1.15, {"t": "91.7%", "size": 34, "bold": True, "color": acc}, anchor="m")
    text(s, x + 2.1, 2.1, rw - 2.3, 1.05, [
        {"t": "360\u00b0 Operability Index", "size": 13, "bold": True, "color": "ink"},
        {"t": "Across all wave headings at 20 knots in Sea State 4\u20135 (Hs 2.5 m).", "size": 10.5,
         "color": "body", "line": 1.08}], anchor="m")
    pts = [("Irregular waves, every heading", "head, bow, beam, quartering and following seas"),
           ("Slamming & deck wetness", "bow emergence, green water and bridge accelerations"),
           ("Flight-deck SHOL limits", "helicopter launch and recovery envelope around 360\u00b0")]
    for i, (h, b) in enumerate(pts):
        check_item(s, x, 3.45 + i * 0.54, rw, h, b, acc, tint, size=11.5)
    box(s, x, 5.15, rw, 1.72, fill="white", line="line", radius=0.14, shadow=True)
    pic(s, A.src("g_stop"), x + 0.08, 5.21, rw - 0.16, 1.6, mode="cover", radius=0.1, focus=(0.95, 0.5), zoom=1.55)
    caption_chip(s, x + 0.14, 6.45, "360\u00b0 rough-sea operability polar", size=9.5)
    notes(s, "Still in Step five: rough-sea seakeeping. On the left, the 142-metre ship is sailing at 20 knots into "
             "irregular four-metre bow seas, with heave, pitch and roll driven by the Studio's strip-theory response "
             "amplitude operators. The Studio evaluates every heading around 360 degrees for slamming, deck wetness, "
             "bridge acceleration and helicopter flight-deck limits, producing an overall operability index \u2014 "
             "91.7 percent for this vessel in Sea State 4 to 5.")


def s13_reports(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    pic(s, A.src("ui6"), MX, 0.55, 7.0, 4.2, mode="cover", radius=0.14, shadow=True, border=("line", 0.75))
    caption_chip(s, MX + 0.15, 4.3, "Dossiers page  \u00b7  everything in one hub", size=10)
    box(s, MX, 4.95, 3.42, 1.92, fill="white", line="line", radius=0.16, shadow=True)
    pic(s, A.src("drawing"), MX + 0.08, 5.03, 3.26, 1.76, mode="cover", radius=0.1, zoom=2.0, focus=(0.0, 0.0))
    caption_chip(s, MX + 0.15, 6.45, "Manufacturing drawing", size=9.5)
    box(s, MX + 3.58, 4.95, 3.42, 1.92, fill=A.bg("palms"), line="line", radius=0.16, shadow=True)
    pic(s, A.trimmed("palms"), MX + 3.66, 5.03, 3.26, 1.4, mode="contain", radius=0)
    caption_chip(s, MX + 3.73, 6.45, "3D CAD of the blade (STEP)", size=9.5)
    x = 8.05
    acc, tint = stage_header(s, 13, 5, "Sign-off ready, in one click.",
                             "Every result is gathered, checked and packaged into deliverables your shipyard, "
                             "owner or class society can use directly.", x=x, w=4.7)
    pts = [("Engineering reports", "PDF, web and PowerPoint"),
           ("Production 3D CAD", "exact STEP, IGES and Rhino solids"),
           ("Manufacturing & CFD", "load-compensated CNC blades + Fluent setups"),
           ("Full audit trail", "five automatic quality gates")]
    for i, (h, b) in enumerate(pts):
        check_item(s, x, 3.55 + i * 0.5, 4.7, h, b, acc, tint, size=12.5)
    you_get(s, x, 5.6, ["Signed dossier", "Production CAD", "Fluent setup"], acc, tint, w=4.7)
    tech_strip(s, x, 6.45, 4.7, "Provenance ledger with T1 / T2 / T3 trust tiers \u00b7 stale results flagged "
               "automatically \u00b7 STEP AP242 & Rhino .3dm \u00b7 ISO 484 Class S", acc, tint)
    notes(s, "Step six, reports and delivery. The Studio gathers every result, runs five automatic quality gates "
             "and packages it all: engineering reports in PDF, web and PowerPoint formats, 3D CAD of the hull and "
             "blades as STEP files, manufacturing drawings and CNC-ready blade geometry, and a full audit trail. "
             "These go straight to the shipyard, the owner or the classification society.")


def s14_gallery(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 14, "Gallery", "See what your ship sees",
           "Real outputs from the Studio \u2014 the kind of insight that used to need a towing tank and a specialist team.")
    y0, H = 2.0, 4.85
    big_w = 6.1
    pic(s, A.src("stream_stern"), MX, y0, big_w, H, mode="cover", radius=0.16, shadow=True, focus=(0.6, 0.2), zoom=1.15)
    caption_chip(s, MX + 0.2, y0 + H - 0.5, "Flow lines streaming into the propellers")
    gx = MX + big_w + 0.2
    gw = (SW - MX - gx - 0.2) / 2
    gh = (H - 0.2) / 2
    tiles = [("fl_wave", "Wave pattern, seen from above", (0.45, 0.5), 1.25),
             ("wake", "Water speed arriving at the propeller", (0.12, 0.45), 1.9),
             ("mesh", "Automatic 3D mesh of the hull", (0.5, 0.45), 1.2),
             ("fl_cp", "Pressure on the hull surface", (0.7, 0.5), 1.0)]
    for i, (key, cap, foc, zm) in enumerate(tiles):
        r, c = divmod(i, 2)
        x, y = gx + c * (gw + 0.2), y0 + r * (gh + 0.2)
        if key == "wake":
            box(s, x, y, gw, gh, fill="white", line="line", radius=0.16, shadow=True)
            pic(s, A.trimmed(key), x + 0.06, y + 0.06, gw - 0.12, gh - 0.12, mode="cover", radius=0.12, focus=foc,
                zoom=zm)
        else:
            pic(s, A.src(key), x, y, gw, gh, mode="cover", radius=0.16, shadow=True, focus=foc, zoom=zm)
        caption_chip(s, x + 0.12, y + gh - 0.43, cap, size=9.5)
    notes(s, "A short gallery of real outputs. On the left, flow lines streaming along the stern into the two "
             "propellers. On the right: the wave pattern seen from above, the speed of the water arriving at the "
             "propeller disc, the automatic mesh the Studio builds around the hull, and the pressure on the hull "
             "surface. All generated by the Studio without manual set-up.")


def s15_proof(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 15, "Proof", "Validated against the world's leading test basins",
           "We tested the Studio blind against published measurements from famous towing tanks and propeller labs.",
           accent="teal")
    cards = [("wigley_wave", "99.65%", "University of Tokyo", "Total resistance of the international Wigley "
              "test hull in the towing tank", "Two-phase VOF \u00b7 0.70 M cells \u00b7 21 min"),
             ("fleet6", "99.6%", "MARIN, Netherlands", "Thrust of the Ka 4-70 propeller in a 19A nozzle at "
              "design load", "Rotor MRF CFD \u00b7 0.93 M cells \u00b7 11 min"),
             ("fleet3", "98.3%", "US Navy DTMB", "Thrust of reference propeller 4119 at its design point",
              "Rotor MRF CFD \u00b7 0.64 M cells \u00b7 13 min")]
    cw = (SW - 2 * MX - 2 * 0.25) / 3
    for i, (key, big, who, what, how) in enumerate(cards):
        x = MX + i * (cw + 0.25)
        box(s, x, 2.05, cw, 3.95, fill="white", line="line", radius=0.18, shadow=True)
        box(s, x + 0.12, 2.17, cw - 0.24, 1.3, fill=A.bg(key), line=None, radius=0.12)
        pic(s, A.trimmed(key), x + 0.25, 2.23, cw - 0.5, 1.18, mode="contain", radius=0)
        text(s, x + 0.3, 3.52, cw - 0.6, 0.75, {"t": big, "size": 38, "bold": True, "color": "teal"})
        text(s, x + 0.3, 4.24, cw - 0.6, 0.3, {"t": "AGREEMENT WITH MEASUREMENT", "size": 9, "bold": True,
                                                "color": "muted", "spc": 1.5})
        text(s, x + 0.3, 4.52, cw - 0.6, 0.35, {"t": who, "size": 15, "bold": True, "color": "ink"})
        text(s, x + 0.3, 4.87, cw - 0.6, 0.6, {"t": what, "size": 11, "color": "body", "line": 1.05})
        box(s, x + 0.25, 5.5, cw - 0.5, 0.34, fill="teal_t", line=None, radius=0.17)
        text(s, x + 0.25, 5.5, cw - 0.5, 0.34, {"t": how, "size": 9.5, "bold": True, "color": "teal",
                                                 "align": "c"}, anchor="m")
    box(s, MX, 6.2, SW - 2 * MX, 0.66, fill="teal_t", line=None, radius=0.33)
    text(s, MX, 6.2, SW - 2 * MX, 0.66, {"runs": [
        {"t": "The full validation suite ", "color": "ink"},
        {"t": "\u2014 2.3 million cells, three benchmarks \u2014 ", "color": "body"},
        {"t": "runs in under 50 minutes on a single GPU workstation.", "color": "teal", "bold": True}],
        "size": 14, "align": "c"}, anchor="m")
    notes(s, "Accuracy matters more than anything else, so we test the Studio against published experiments. For "
             "the international Wigley test hull, the Studio's total resistance is within 0.35 percent of the "
             "University of Tokyo towing-tank measurements. For a MARIN ducted thruster at its design load, thrust "
             "agrees within about 0.4 percent, and for the US Navy DTMB reference propeller 4119 at its design point, "
             "within about 1.7 percent. The whole suite runs in under 50 minutes on one GPU workstation (Fluent "
             "2026 R1, validation run of 8 December 2026).")


def s16_impact(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 16, "Impact", "What it delivers: one propeller retrofit, measurable gains",
           "Demonstration study on a 142 m twin-shaft naval ship at 20 knots \u2014 legacy propeller vs. a Studio-designed one.",
           accent="emerald")
    box(s, MX, 2.0, 6.15, 4.85, fill="white", line="line", radius=0.18, shadow=True)
    text(s, MX + 0.35, 2.22, 5.5, 0.3, {"runs": [{"t": "BEFORE  ", "color": "coral", "bold": True},
                                                 {"t": "legacy 4-blade      ", "color": "body"},
                                                 {"t": "AFTER  ", "color": "emerald", "bold": True},
                                                 {"t": "Studio 5-blade, wake-adapted", "color": "body"}],
                                        "size": 11.5})
    pic(s, A.trimmed("before_after"), MX + 0.15, 2.6, 5.85, 4.15, mode="contain", radius=0)
    kpis = [("Propeller efficiency", "55%", "67%", "+20%"),
            ("Engine power needed", "11.5 MW", "9.85 MW", "\u22121.6 MW"),
            ("Fuel burned per day", "50.1 t", "42.0 t", "\u22128 t/day"),
            ("Stern vibration", "13.2 kPa", "0.9 kPa", "\u221293%")]
    x0 = MX + 6.4
    kw = (SW - MX - x0 - 0.2) / 2
    for i, (lbl, before, after, delta) in enumerate(kpis):
        r, c = divmod(i, 2)
        x, y = x0 + c * (kw + 0.2), 2.0 + r * 1.75
        box(s, x, y, kw, 1.58, fill="white", line="line", radius=0.16, shadow=True)
        text(s, x + 0.25, y + 0.17, kw - 0.5, 0.3, {"t": lbl.upper(), "size": 9.5, "bold": True, "color": "muted", "spc": 1.2})
        text(s, x + 0.25, y + 0.5, kw - 0.4, 0.6, {"runs": [
            {"t": before, "color": "muted", "size": 12}, {"t": "  \u2192  ", "color": "muted", "size": 12},
            {"t": after, "color": "ink", "size": 20, "bold": True}]}, anchor="m")
        pill(s, x + 0.25, y + 1.12, delta, fill="emerald_t", color="emerald", size=11.5, h=0.32)
    box(s, x0, 5.55, SW - MX - x0, 1.3, fill="emerald", line=None, radius=0.18)
    text(s, x0 + 0.35, 5.6, 2.2, 1.2, {"t": "\u2248 1,770 t", "size": 28, "bold": True, "color": "white"}, anchor="m")
    text(s, x0 + 2.6, 5.6, SW - MX - x0 - 2.9, 1.2, {"t": "of fuel saved every year (220 days at sea) \u2014 with a "
                                                         "quieter, smoother-running ship.", "size": 13.5,
                                                     "color": "white", "line": 1.1}, anchor="m")
    notes(s, "This is what the Studio delivers in practice. In a demonstration study on a 142-metre twin-shaft "
             "naval ship at 20 knots, the Studio replaced the legacy four-blade propeller with a five-blade design "
             "adapted to the ship's wake. Propeller efficiency rose from about 55 to 67 percent, the engine power "
             "needed fell by 1.6 megawatts, fuel burn dropped by about 8 tonnes a day, roughly 1,770 tonnes a year at "
             "220 days at sea, and stern vibration fell by over 90 percent. These are study results and will vary "
             "by vessel.")


def s17_fleets(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 17, "Who it's for", "Built for every fleet",
           "Whatever you design, build or operate, the Studio has a workflow and a propulsor for it.")
    tiles = [("k_hull", "Destroyers & frigates", "Fast, quiet and long-range"),
             ("fleet2", "Corvettes & patrol", "Efficient loiter, sharp sprint"),
             ("fleet3", "Fast attack craft", "High speed, low draught"),
             ("fleet4", "Submarines & UUVs", "Stealth above all"),
             ("fleet5", "Auxiliaries & survey", "Fuel economy and endurance"),
             ("fleet6", "Tugs & harbour craft", "Maximum pull at low speed")]
    gap = 0.16
    tw = (SW - 2 * MX - 5 * gap) / 6
    for i, (key, name, line) in enumerate(tiles):
        x = MX + i * (tw + gap)
        acc = STAGES[i][1]
        box(s, x, 2.05, tw, 3.55, fill="white", line="line", radius=0.18, shadow=True)
        if key == "k_hull":
            box(s, x + 0.1, 2.15, tw - 0.2, 2.1, fill="canvas", line=None, radius=0.12)
            pic(s, A.src(key), x + 0.1, 2.15, tw - 0.2, 2.1, mode="cover", radius=0.12, zoom=1.7, focus=(0.42, 0.5))
        else:
            box(s, x + 0.1, 2.15, tw - 0.2, 2.1, fill=A.bg(key), line=None, radius=0.12)
            pic(s, A.trimmed(key), x + 0.2, 2.25, tw - 0.4, 1.9, mode="contain", radius=0)
        box(s, x + 0.2, 4.43, 0.4, 0.06, fill=acc, line=None, radius=0.03)
        text(s, x + 0.2, 4.58, tw - 0.35, 0.6, {"t": name, "size": 13.5, "bold": True, "color": "ink", "line": 0.98})
        text(s, x + 0.2, 5.15, tw - 0.35, 0.4, {"t": line, "size": 10.5, "color": "body"})
    box(s, MX, 5.85, SW - 2 * MX, 1.0, fill="canvas", line=None, radius=0.2)
    text(s, MX + 0.4, 5.85, 2.6, 1.0, {"t": "ALSO FOR", "size": 11, "bold": True, "color": "blue", "spc": 2}, anchor="m")
    x = MX + 1.75
    for lbl in ["Cargo ships", "Tankers", "Ferries", "Offshore vessels", "Research ships", "Shipyards", "Design offices",
                "Refit & retrofit"]:
        x += pill(s, x, 6.17, lbl, fill="white", color="ink", size=11, h=0.36, bold=False, line="line", pad=0.14) + 0.1
    notes(s, "The Studio is built for the whole fleet: destroyers and frigates, corvettes and patrol vessels, fast "
             "attack craft, submarines and unmanned underwater vehicles, auxiliaries and survey ships, and tugs. The "
             "same workflow serves commercial ships, shipyards, design offices and refit programmes.")


def s18_why(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 18, "Why Adriti", "Six reasons teams choose the Studio")
    pic(s, A.src("ui_ws"), MX, 1.6, 4.1, 5.25, mode="cover", radius=0.18, shadow=True, focus=(0.55, 0.4),
        border=("line", 0.75))
    caption_chip(s, MX + 0.18, 6.4, "One workspace for every discipline", size=9.5)
    items = [("All-in-one", "Hull, tank, live blade design, power, sea trials and dossiers \u2014 zero hand-offs.", "blue", "blue_t"),
             ("Proven accuracy", "Matched within 0.35\u20131.7% against UTokyo, MARIN and US Navy DTMB.", "teal", "teal_t"),
             ("Minutes, not weeks", "Instant 3D blade shaping and 5\u00d7 faster single-passage rotor CFD cut cycle time.", "amber", "amber_t"),
             ("100% on-premise", "Runs completely offline and air-gapped \u2014 your ship designs never leave your network.",
              "indigo", "indigo_t"),
             ("Works with Fluent", "Automates Ansys Fluent meshing & solving; design and screening need no solver licence.",
              "violet", "violet_t"),
             ("Retrofit to CNC", "Turn legacy scans or tables into optimised, load-compensated 5-axis CNC CAD.",
              "emerald", "emerald_t")]
    gx = MX + 4.35
    cw = (SW - MX - gx - 0.2) / 2
    ch = (5.25 - 2 * 0.18) / 3
    for i, (h, b, acc, tint) in enumerate(items):
        r, c = divmod(i, 2)
        x, y = gx + c * (cw + 0.2), 1.6 + r * (ch + 0.18)
        box(s, x, y, cw, ch, fill="white", line="line", radius=0.16, shadow=True)
        box(s, x + 0.25, y + 0.3, 0.62, 0.62, fill=tint, line=None, radius=0.14)
        text(s, x + 0.25, y + 0.3, 0.62, 0.62, {"t": f"0{i + 1}", "size": 15, "bold": True, "color": acc, "align": "c"},
             anchor="m")
        text(s, x + 1.08, y + 0.27, cw - 1.3, 0.4, {"t": h, "size": 16, "bold": True, "color": "ink"})
        text(s, x + 1.08, y + 0.68, cw - 1.3, 0.85, {"t": b, "size": 11.5, "color": "body", "line": 1.08})
    notes(s, "Why do teams choose the Studio? It is all-in-one, so there are no hand-offs. It is proven against "
             "world-leading test basins. GPU acceleration and automation turn months into hours. It runs entirely "
             "on-premise, even fully air-gapped, so designs never leave your network. It works with whichever Ansys "
             "release you have from 2024 R2 onwards, and many modules need no Ansys licence at all. And the "
             "Guided, Standard and Expert modes give everyone the right level of detail.")


def s07_tech(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 7, "Under the hood", "Proven engineering engines, fully automated",
           "Industry-standard methods behind every step \u2014 set up, run and checked by the Studio, not by hand.")
    rows = [
        ("Hull & Stability", ["OpenCascade CAD kernel: STEP, IGES, STL import", "Watertight healing, hydrostatics at "
                              "any draught & trim", "Large-angle righting-lever stability"], "IMO 2008 IS Code"),
        ("Virtual Tow Tank", ["Ansys Fluent via PyFluent, two-phase (VOF) free surface", "SST k-omega turbulence, "
                              "automatic poly-hexcore mesh", "GPU-accelerated, grid-uncertainty check"],
         "ITTC 7.5-03 \u00b7 ASME V&V 20"),
        ("Propeller Studio", ["10-architecture screening + instant interactive 3D shaping", "Legacy scan import + multi-objective fuel & noise optimiser", "Single-passage rotor CFD, ISO 17208 noise & 3D blade FEM"],
         "ISO 17208 \u00b7 DNV Silent \u00b7 ISO 484"),
        ("Powering", ["Propellers modelled behind the hull in CFD", "Two-pass hull\u2013propeller interaction loop",
                      "Full-scale extrapolation, sea margin, engine match"], "ITTC 1978 \u00b7 IMO EEDI / CII"),
        ("Virtual Sea Trials", ["6-DOF manoeuvring model with rudders & CPP", "Turning, zig-zag, 4-quadrant "
                                "crash-stop", "Seakeeping polar, helicopter deck limits"],
         "IMO MSC.137(76) \u00b7 STANAG 4154"),
        ("Reports & Delivery", ["Provenance ledger with T1 / T2 / T3 trust tiers", "Exact untessellated STEP AP242, IGES 5.3 & Rhino .3dm",
                                "HTML, PDF, PPTX dossiers + automated Ansys Fluent setups"], "STEP AP242 \u00b7 ISO 484 Class S"),
    ]
    cols, gap = 3, 0.2
    cw = (SW - 2 * MX - (cols - 1) * gap) / cols
    ch = 2.32
    for i, (name, items, std) in enumerate(rows):
        r, c = divmod(i, cols)
        x, y = MX + c * (cw + gap), 1.98 + r * (ch + 0.18)
        _n, acc, tint = STAGES[i]
        box(s, x, y, cw, ch, fill="white", line="line", radius=0.16, shadow=True)
        box(s, x, y, cw, 0.5, fill=tint, line=None, radius=0.16)
        box(s, x, y + 0.3, cw, 0.2, fill=tint, line=None, shape=MSO_SHAPE.RECTANGLE)
        badge(s, x + 0.18, y + 0.1, 0.3, str(i + 1), fill=acc, size=10)
        text(s, x + 0.6, y, cw - 0.8, 0.5, {"t": name, "size": 13.5, "bold": True, "color": "ink"}, anchor="m")
        text(s, x + 0.25, y + 0.66, cw - 0.45, 1.2, [
            {"runs": [{"t": "\u25b8  ", "color": acc, "bold": True}, {"t": it, "color": "body"}], "size": 10.5,
             "after": 3, "line": 1.02} for it in items])
        box(s, x + 0.2, y + ch - 0.47, cw - 0.4, 0.32, fill="canvas", line=None, radius=0.16)
        text(s, x + 0.2, y + ch - 0.47, cw - 0.4, 0.32, {"runs": [
            {"t": "STANDARDS  ", "bold": True, "color": acc, "size": 8, "spc": 1},
            {"t": std, "bold": True, "color": "ink", "size": 9.5}], "align": "c"}, anchor="m")
    notes(s, "For the engineers in the room, this is what runs underneath each step. Geometry uses the OpenCascade "
             "CAD kernel with automatic healing. The tow tank drives Ansys Fluent through PyFluent with a two-phase "
             "free surface, SST k-omega turbulence and automatic poly-hexcore meshing on the GPU, with a "
             "grid-uncertainty check to ASME V&V 20. The propeller studio screens ten architectures, uses a 3D panel "
             "method and rotor CFD, and checks cavitation, underwater noise to ISO 17208 and blade strength with "
             "Tet10 solid elements. Powering couples propeller and hull in two passes with ITTC 1978 scaling. Sea "
             "trials use a 6-DOF manoeuvring model and seakeeping polars against IMO and NATO criteria. Everything "
             "is audited and exported as STEP AP242 and ISO 484 manufacturing data.")


def s20_demo(prs, A):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 20, "Next  \u00b7  live demo", "Now, live: one ship through all six stages",
           "Everything you have just seen, running on this workstation \u2014 about 20 minutes.")
    # demo vessel card
    vx, vy, vw, vh = MX, 1.98, 4.3, 4.88
    box(s, vx, vy, vw, vh, fill="white", line="line", radius=0.18, shadow=True)
    pic(s, A.src("k_tank_wide"), vx + 0.1, vy + 0.1, vw - 0.2, 2.0, mode="cover", radius=0.12, focus=(0.45, 0.5),
        zoom=1.05)
    text(s, vx + 0.3, vy + 2.25, vw - 0.5, 0.26, {"t": "TODAY'S DEMO VESSEL", "size": 9, "bold": True,
                                                 "color": "blue", "spc": 1.8})
    text(s, vx + 0.3, vy + 2.5, vw - 0.5, 0.36, {"t": "Naval surface combatant (DTMB 5415 class)", "size": 13,
                                                "bold": True, "color": "ink"})
    specs = [("Length", "142 m"), ("Displacement", "8,646 t"), ("Draught", "6.15 m"), ("Service speed", "20 knots"),
             ("Propulsion", "twin 5-blade CPP, 5.14 m")]
    for i, (k_, v_) in enumerate(specs):
        y = vy + 2.98 + i * 0.36
        box(s, vx + 0.3, y + 0.33, vw - 0.6, 0.01, fill="line", line=None, shape=MSO_SHAPE.RECTANGLE)
        text(s, vx + 0.3, y, 1.6, 0.32, {"t": k_, "size": 11, "color": "body"}, anchor="m")
        text(s, vx + 1.8, y, vw - 2.1, 0.32, {"t": v_, "size": 11, "bold": True, "color": "ink", "align": "r"},
             anchor="m")
    # timeline
    tl = [("00:00", "Hull & Stability", "Load the ship, orbit the 3D hull and appendages, stability curve"),
          ("03:30", "Virtual Tow Tank", "Wave pattern, flow lines and the wake entering the propellers"),
          ("06:30", "Propeller Studio", "Live 3D blade shaping, surface quality check, optimiser & CPP pitch"),
          ("11:30", "Powering", "Run the coupled hull\u2013propeller spiral live, in seconds"),
          ("14:30", "Virtual Sea Trials", "3D crash-stop replay and the 360\u00b0 seakeeping polar"),
          ("18:00", "Reports & Delivery", "Open master dossier, production CAD & validation reports")]
    tx = vx + vw + 0.35
    tw_ = SW - MX - tx
    rh = 0.66
    box(s, tx + 0.86, 2.15, 0.03, (rh + 0.04) * 5 + 0.05, fill="line", line=None, shape=MSO_SHAPE.RECTANGLE)
    for i, (t_, st, what) in enumerate(tl):
        y = 1.98 + i * (rh + 0.04)
        _n, acc, tint = STAGES[i]
        text(s, tx, y, 0.62, rh, {"t": t_, "size": 11.5, "bold": True, "color": "muted", "align": "r"}, anchor="m")
        badge(s, tx + 0.72, y + rh / 2 - 0.16, 0.32, str(i + 1), fill=acc, size=10)
        box(s, tx + 1.2, y + 0.05, tw_ - 1.2, rh - 0.1, fill=tint, line=None, radius=0.12)
        text(s, tx + 1.4, y + 0.05, 2.15, rh - 0.1, {"t": st, "size": 12.5, "bold": True, "color": "ink"},
             anchor="m")
        text(s, tx + 3.55, y + 0.05, tw_ - 3.7, rh - 0.1, {"t": what, "size": 10.5, "color": "body", "line": 1.02},
             anchor="m")
    ny = 1.98 + 6 * (rh + 0.04) + 0.08
    box(s, tx, ny, tw_, 6.87 - ny, fill="white", line="blue", radius=0.14, lw=1.0)
    text(s, tx + 0.25, ny, tw_ - 0.4, 6.87 - ny, {"runs": [
        {"t": "Watch for:  ", "bold": True, "color": "blue"},
        {"t": "every stage picks up where the last one stopped \u2014 no files, no re-typing. Heavy CFD cases are "
              "pre-solved, so nothing waits on the solver.", "color": "ink"}], "size": 10.5, "line": 1.05}, anchor="m")
    notes(s, "That's the overview. Now let's see it live. We'll take today's demo vessel, a 142-metre DTMB 5415-class "
             "combatant with twin five-blade controllable-pitch propellers, through all six stages in about twenty "
             "minutes: the hull and stability, the virtual tow tank, the propeller studio with the before-and-after "
             "comparison and the optimiser, a live coupled self-propulsion spiral, the crash-stop replay and "
             "seakeeping polar, and finally the master dossier and validation reports. Watch how each stage picks "
             "up exactly where the previous one stopped. The heavy CFD cases are pre-solved so nothing waits on the "
             "solver.")


SLIDES = [s01_cover, s02_questions, s03_problem, s04_idea, s05_product, s06_workflow, s07_tech, s07_hull,
          s08_tank, s09_prop, s09b_realtime_sculpt, s10_family, s10b_re_and_memetic, s10c_periodic_cad,
          s11_power, s12_trials, s12b_seakeeping, s13_reports, s14_gallery,
          s15_proof, s16_impact, s17_fleets, s18_why, s20_demo]


def build(out_dir: Path) -> Path:
    import time
    out_dir.mkdir(parents=True, exist_ok=True)
    A = Assets(out_dir / "_assets")
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    prs.core_properties.title = "Adriti Maritime Studio v0.39 - Client Showcase"
    prs.core_properties.author = "Adriti Maritime"
    prs.core_properties.subject = "Client showcase pitch deck"
    for fn in SLIDES:
        CUR[0] = len(prs.slides) + 1
        fn(prs, A)
    assert len(prs.slides) == TOTAL, len(prs.slides)
    import os
    import time
    out = out_dir / "Adriti_Maritime_Studio_v0.39.0_Client_Showcase.pptx"
    tmp_out = out_dir / "Adriti_Maritime_Studio_v0.39.0_Client_Showcase.tmp.pptx"
    prs.save(tmp_out)
    for attempt in range(8):
        try:
            os.replace(tmp_out, out)
            break
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.6)
    if A.missing:
        print("MISSING:", *A.missing, sep="\n  ")
    print(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=WDB / "Adriti_Maritime_Studio_v0.39.0_Client_Showcase")
    build(ap.parse_args().out)
