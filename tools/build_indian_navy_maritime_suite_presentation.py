#!/usr/bin/env python3
"""
Standalone 20-Slide Indian Navy Capability Presentation Builder
for Adriti Maritime Suite.

Calibrated Executive Engineering Typography (13.333" x 7.5" == 960 x 540 pt == 1600 x 900 px):
  - Slide Category Eyebrow:   11.0 pt Bold Uppercase (18.3 px)
  - Slide Main Headline:      23.5 pt Bold (39.2 px; 27.5 pt == 45.8 px on Slide 01 Cover)
  - Slide Technical Subtitle: 13.0 pt Medium (21.7 px)
  - Card Headings:            14.8 - 15.0 pt Bold (24.7 - 25.0 px)
  - Card Body Copy:           12.0 - 12.2 pt Regular (20.0 - 20.3 px, 1.28x line spacing, 45-58 words/card)
  - Metric Callout Values:    20.5 - 21.0 pt Bold + 11.2 pt 2-line technical captions
  - 3-Part Functional Flow:   12.2 pt Bold stage title + 11.0 pt 2-line physical explanation
  - Hard Calibrated Bounds:   11.0 pt minimum floor to 27.5 pt cover ceiling (23.5 pt non-cover ceiling)
  - Uniform Light Theme:      100% white & soft-sky (#EFF6FF) cards, pure chromeless 3D & 30-frame GIFs.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import html
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas

# ---------------------------------------------------------------------------
# Logical 16:9 Widescreen Grid:
#   1600 x 900 logical px  ==  13.3333" x 7.5000"  ==  960.0 x 540.0 true pt
#   1.0 true typographic pt == 1.6666667 logical px
# ---------------------------------------------------------------------------
GRID_W = 1600.0
GRID_H = 900.0
PX_PER_INCH = 120.0
PT_PER_PX = 0.6
PX_PER_PT = GRID_W / 960.0  # 1.6666667 px per true point


def pt_to_px(pt_val: float) -> float:
    return pt_val * PX_PER_PT


# ---------------------------------------------------------------------------
# Cohesive Modern Maritime Light Palette (100% Uniform Light Cards)
# ---------------------------------------------------------------------------
PAL = {
    "canvas": "#F8FAFC",
    "white": "#FFFFFF",
    "subtle": "#F1F5F9",
    "sky_bg": "#EFF6FF",
    "sky_bdr": "#BFDBFE",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "navy": "#0B2545",
    "navy_mid": "#1E3A5F",
    "ocean": "#0284C7",
    "teal": "#0D9488",
    "brass": "#B45309",
    "emerald": "#059669",
    "ink": "#1E293B",
    "slate": "#334155",
    "muted": "#475569",
}

ACCENTS = {
    "navy": "#0B2545",
    "ocean": "#0284C7",
    "teal": "#0D9488",
    "brass": "#B45309",
    "emerald": "#059669",
}


def hex_to_rgb(h: str) -> RGBColor:
    s = h.lstrip("#")
    return RGBColor(int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def fit_contain(img_w: int, img_h: int, box_x: float, box_y: float, box_w: float, box_h: float) -> tuple[float, float, float, float]:
    if not (img_w > 0) or not (img_h > 0) or not (box_w > 0) or not (box_h > 0):
        return box_x, box_y, max(1.0, box_w), max(1.0, box_h)
    scale = min(box_w / float(img_w), box_h / float(img_h))
    dw = img_w * scale
    dh = img_h * scale
    dx = box_x + (box_w - dw) * 0.5
    dy = box_y + (box_h - dh) * 0.5
    return dx, dy, dw, dh


# ---------------------------------------------------------------------------
# TrueType Font Registration for Vector PDF
# ---------------------------------------------------------------------------
PDF_FONTS = {
    "regular": "Helvetica",
    "bold": "Helvetica-Bold",
    "italic": "Helvetica-Oblique",
}


def register_pdf_fonts() -> None:
    win_fonts = Path(r"C:\Windows\Fonts")
    for slot, name, path in (
        ("regular", "AdritiSuiteSans", win_fonts / "segoeui.ttf"),
        ("bold", "AdritiSuiteBold", win_fonts / "segoeuib.ttf"),
        ("italic", "AdritiSuiteItalic", win_fonts / "segoeuii.ttf"),
    ):
        if path.exists():
            try:
                pdfmetrics.registerFont(TTFont(name, str(path)))
                PDF_FONTS[slot] = name
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Pure Chromeless Visual & Animated GIF Asset Resolver
# ---------------------------------------------------------------------------
def _find_keyframe_for_gif(gif_path: Path, gifs_dir: Path, out_dir: Path) -> Path:
    stem = gif_path.stem
    parts = stem.split("_")
    short_prefix = "_".join(parts[:3]) if len(parts) > 2 else stem
    candidates = [
        gifs_dir / f"{stem}_keyframe.png",
        gifs_dir / f"{short_prefix}_keyframe.png",
    ]
    for p in gifs_dir.glob(f"{short_prefix}*keyframe*.png"):
        candidates.insert(0, p)
    for c in candidates:
        if c.exists():
            return c
    kf_cache = out_dir / "_pdf_keyframes"
    kf_cache.mkdir(parents=True, exist_ok=True)
    out_kf = kf_cache / f"{stem}_midframe.png"
    with Image.open(gif_path) as im:
        n_fr = getattr(im, "n_frames", 1)
        im.seek(n_fr // 2)
        im.convert("RGB").save(out_kf, format="PNG")
    return out_kf


def resolve_assets(coord_brain: Path, out_dir: Path) -> dict[str, dict[str, Any]]:
    pres_assets = coord_brain / "presentation_assets"
    vis_pure = pres_assets / "indian_navy_visuals_pure"
    gifs_pure = pres_assets / "indian_navy_gifs_pure"

    def pick(*candidates: Path) -> Path:
        for p in candidates:
            if p and p.exists():
                return p
        raise FileNotFoundError("Missing pure visual asset; checked: " + ", ".join(str(c) for c in candidates))

    static_map: dict[str, Path] = {
        "cover_3d": pick(
            gifs_pure / "pure_cover_3d_warship_kelvin.png",
            vis_pure / "pure_cover_3d_warship_kelvin.png",
        ),
        "workspace_3d": pick(vis_pure / "pure_ui_workspace_3d.png"),
        "fleet_01": pick(vis_pure / "pure_fleet_01_combatant_hull.png"),
        "fleet_02": pick(vis_pure / "pure_fleet_02_corvette_cpp.png"),
        "fleet_03": pick(vis_pure / "pure_fleet_03_fast_attack.png"),
        "fleet_04": pick(vis_pure / "pure_fleet_04_sub_pumpjet.png"),
        "fleet_05": pick(vis_pure / "pure_fleet_05_auxiliary_pbcf.png"),
        "fleet_06": pick(vis_pure / "pure_fleet_06_dockyard_tug.png"),
        "plot_gz": pick(vis_pure / "pure_plot_gz_stability.png"),
        "plot_wave_squat": pick(vis_pure / "pure_plot_wave_profile_squat.png"),
        "retrofit_stress": pick(vis_pure / "pure_3d_retrofit_and_stress.png"),
        "plot_selfprop": pick(vis_pure / "pure_plot_selfprop_equilibrium.png"),
    }

    gif_map: dict[str, Path] = {
        "gif_01_hull": pick(gifs_pure / "pure_anim_01_combatant_3d_hull.gif"),
        "gif_02_towtank": pick(gifs_pure / "pure_anim_02_kelvin_wave_tank.gif"),
        "gif_03_wake": pick(gifs_pure / "pure_anim_03_stern_wake_flow.gif"),
        "gif_04_acoustics": pick(gifs_pure / "pure_anim_04_asw_acoustic_spectrum.gif"),
        "gif_05_propulsors": pick(gifs_pure / "pure_anim_05_cpp_and_pumpjet_3d.gif"),
        "gif_06_maneuver": pick(gifs_pure / "pure_anim_06_tactical_turning_circle.gif"),
        "gif_07_seakeeping": pick(gifs_pure / "pure_anim_07_crash_stop_and_seakeeping.gif"),
    }

    assets: dict[str, dict[str, Any]] = {}
    for key, png_path in static_map.items():
        with Image.open(png_path) as im:
            w_px, h_px = im.size
        b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        assets[key] = {
            "key": key,
            "is_gif": False,
            "pptx_path": png_path,
            "pdf_path": png_path,
            "width": w_px,
            "height": h_px,
            "data_uri": "data:image/png;base64," + b64,
        }

    for key, gif_path in gif_map.items():
        kf_png = _find_keyframe_for_gif(gif_path, gifs_pure, out_dir)
        with Image.open(gif_path) as gim:
            w_px, h_px = gim.size
            is_anim = bool(getattr(gim, "is_animated", False))
            frame_count = int(getattr(gim, "n_frames", 1))
        if not is_anim or frame_count < 2:
            raise ValueError(f"Expected animated multi-frame GIF for {key}, got {gif_path} (frames={frame_count})")
        gif_b64 = base64.b64encode(gif_path.read_bytes()).decode("ascii")
        kf_b64 = base64.b64encode(kf_png.read_bytes()).decode("ascii")
        assets[key] = {
            "key": key,
            "is_gif": True,
            "frame_count": frame_count,
            "pptx_path": gif_path,
            "pdf_path": kf_png,
            "width": w_px,
            "height": h_px,
            "data_uri": "data:image/gif;base64," + gif_b64,
            "pdf_data_uri": "data:image/png;base64," + kf_b64,
        }

    return assets


# ---------------------------------------------------------------------------
# Calibrated Max-3-Column Native Scene Primitives
# ---------------------------------------------------------------------------
def cover_layout(
    x: float,
    y: float,
    w: float,
    h: float,
    tag: str,
    title: str,
    subtitle: str,
    thesis: str,
    highlights: list[tuple[str, str, str, str]],
    img_key: str,
    caption: str,
) -> dict[str, Any]:
    """highlights: list of (metric_value, bold_subhead, rich_detail, accent_key)."""
    return {
        "kind": "cover_layout",
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "tag": tag,
        "title": title,
        "subtitle": subtitle,
        "thesis": thesis,
        "highlights": highlights,
        "img_key": img_key,
        "caption": caption,
    }


def visual_showcase_card(
    x: float,
    y: float,
    w: float,
    h: float,
    img_key: str,
    stats: list[tuple[str, str, str]],
) -> dict[str, Any]:
    return {"kind": "visual_showcase_card", "x": x, "y": y, "w": w, "h": h, "img_key": img_key, "stats": stats}


def capability_stack(
    x: float,
    y: float,
    w: float,
    h: float,
    cards: list[dict[str, str]],
) -> dict[str, Any]:
    return {"kind": "capability_stack", "x": x, "y": y, "w": w, "h": h, "cards": cards}


def simple_flow_bar(
    x: float,
    y: float,
    w: float,
    h: float,
    stages: tuple[tuple[str, str], tuple[str, str], tuple[str, str]],
) -> dict[str, Any]:
    """3-part functional 'What Happens' flow bar: ((title1, desc1), (title2, desc2), (title3, desc3))."""
    return {"kind": "simple_flow_bar", "x": x, "y": y, "w": w, "h": h, "stages": stages}


def seven_disciplines_grid(
    x: float,
    y: float,
    w: float,
    h: float,
    six_cards: list[dict[str, str]],
    seventh_title: str,
    seventh_body: str,
    seventh_pills: list[tuple[str, str]],
) -> dict[str, Any]:
    return {
        "kind": "seven_disciplines_grid",
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "six_cards": six_cards,
        "seventh_title": seventh_title,
        "seventh_body": seventh_body,
        "seventh_pills": seventh_pills,
    }


def six_stage_grid(
    x: float,
    y: float,
    w: float,
    h: float,
    stages: list[dict[str, str]],
) -> dict[str, Any]:
    return {"kind": "six_stage_grid", "x": x, "y": y, "w": w, "h": h, "stages": stages}


def fleet_platform_grid(
    x: float,
    y: float,
    w: float,
    h: float,
    platforms: list[dict[str, str]],
) -> dict[str, Any]:
    return {"kind": "fleet_platform_grid", "x": x, "y": y, "w": w, "h": h, "platforms": platforms}


def basin_parity_bars(
    x: float,
    y: float,
    w: float,
    h: float,
    basins: list[dict[str, Any]],
) -> dict[str, Any]:
    return {"kind": "basin_parity_bars", "x": x, "y": y, "w": w, "h": h, "basins": basins}


def two_large_cards(
    x: float,
    y: float,
    w: float,
    h: float,
    cards: list[dict[str, str]],
) -> dict[str, Any]:
    return {"kind": "two_large_cards", "x": x, "y": y, "w": w, "h": h, "cards": cards}


def quad_cards_grid(
    x: float,
    y: float,
    w: float,
    h: float,
    quads: list[dict[str, str]],
) -> dict[str, Any]:
    return {"kind": "quad_cards_grid", "x": x, "y": y, "w": w, "h": h, "quads": quads}


def demo_overview_bar(
    x: float,
    y: float,
    w: float,
    h: float,
    parts: list[tuple[str, str]],
) -> dict[str, Any]:
    return {"kind": "demo_overview_bar", "x": x, "y": y, "w": w, "h": h, "parts": parts}


# ---------------------------------------------------------------------------
# Strict Slide Geometry & Non-Overlap Validator
# ---------------------------------------------------------------------------
def validate_slides(slides: list[dict[str, Any]], assets: dict[str, dict[str, Any]]) -> None:
    if len(slides) != 20:
        raise ValueError(f"Expected 20 slides, got {len(slides)}")
    for idx, sl in enumerate(slides, start=1):
        if sl["no"] != idx:
            raise ValueError(f"Slide numbering mismatch at {idx}")
        if not sl.get("notes") or len(sl["notes"].strip()) < 80:
            raise ValueError(f"Slide {idx:02d} missing speaker notes")
        min_y = 24.0 if sl.get("is_cover") else 120.0
        boxes: list[tuple[float, float, float, float, str]] = []
        for ei, el in enumerate(sl["elements"]):
            x, y, w, h = float(el["x"]), float(el["y"]), float(el["w"]), float(el["h"])
            lbl = f"Slide {idx:02d} el#{ei} ({el['kind']})"
            if x < 44.0 or (x + w) > 1556.0 or y < min_y or (y + h) > 848.0:
                raise ValueError(f"{lbl} outside margins: ({x}, {y}, {w}, {h})")
            if el["kind"] in ("cover_layout", "visual_showcase_card") and el["img_key"] not in assets:
                raise ValueError(f"{lbl} unknown asset {el['img_key']}")
            if el["kind"] == "fleet_platform_grid":
                for pf in el["platforms"]:
                    if pf["img_key"] not in assets:
                        raise ValueError(f"{lbl} unknown fleet asset {pf['img_key']}")
            for bx, by, bw, bh, blbl in boxes:
                if (x < bx + bw - 0.5) and (x + w > bx + 0.5) and (y < by + bh - 0.5) and (y + h > by + 0.5):
                    raise ValueError(f"Overlap on Slide {idx:02d}: {lbl} overlaps {blbl}")
            boxes.append((x, y, w, h, lbl))


# ---------------------------------------------------------------------------
# Native Editable PPTX Exporter (Direct Calibrated True Points Pt(...) + Raw GIFs)
# ---------------------------------------------------------------------------
def _pptx_card(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_hex: str = "#FFFFFF",
    border_hex: str | None = "#E2E8F0",
    border_pt: float = 0.9,
    rounded: bool = True,
) -> Any:
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(
        st,
        Inches(x / PX_PER_INCH),
        Inches(y / PX_PER_INCH),
        Inches(max(0.8, w) / PX_PER_INCH),
        Inches(max(0.8, h) / PX_PER_INCH),
    )
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.025
    shp.fill.solid()
    shp.fill.fore_color.rgb = hex_to_rgb(fill_hex)
    if border_hex:
        shp.line.color.rgb = hex_to_rgb(border_hex)
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def _pptx_txt(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    size_pt: float = 12.2,
    color_hex: str = "#0B2545",
    bold: bool = False,
    italic: bool = False,
    align: Any = PP_ALIGN.LEFT,
    anchor: Any = MSO_ANCHOR.TOP,
) -> Any:
    if size_pt < 11.0 or size_pt > 28.0:
        raise ValueError(f"Calibrated font range violation: {size_pt} pt outside [11.0..28.0] on {text!r}")
    tb = slide.shapes.add_textbox(
        Inches(x / PX_PER_INCH),
        Inches(y / PX_PER_INCH),
        Inches(max(4.0, w) / PX_PER_INCH),
        Inches(max(4.0, h) / PX_PER_INCH),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.01)
    tf.margin_right = Inches(0.01)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = "Segoe UI"
    r.font.size = Pt(size_pt)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = hex_to_rgb(color_hex)
    return tb


def export_pptx(slides: list[dict[str, Any]], assets: dict[str, dict[str, Any]], out_path: Path) -> None:
    total = len(slides)
    prs = Presentation()
    prs.slide_width = Inches(GRID_W / PX_PER_INCH)
    prs.slide_height = Inches(GRID_H / PX_PER_INCH)
    blank = prs.slide_layouts[6]

    for sl in slides:
        slide = prs.slides.add_slide(blank)
        bg = slide.background
        bg.fill.solid()
        bg.fill.fore_color.rgb = hex_to_rgb(PAL["canvas"])

        _pptx_card(slide, 0, 0, 320, 4, PAL["ocean"], border_hex=None, rounded=False)
        _pptx_card(slide, 320, 0, GRID_W - 320, 4, PAL["navy"], border_hex=None, rounded=False)

        if not sl.get("is_cover"):
            tag_col = PAL["ocean"] if sl.get("tag_tone") == "ocean" else PAL["brass"]
            _pptx_txt(slide, 56, 14, 1488, 22, sl["eyebrow"].upper(), size_pt=11.0, color_hex=tag_col, bold=True)
            _pptx_txt(slide, 56, 36, 1488, 46, sl["title"], size_pt=23.5, color_hex=PAL["navy"], bold=True)
            _pptx_txt(slide, 56, 82, 1488, 26, sl["subtitle"], size_pt=13.0, color_hex=PAL["slate"])
            _pptx_card(slide, 56, 114, 1488, 1.0, PAL["border"], border_hex=None, rounded=False)

        for el in sl["elements"]:
            kind = el["kind"]
            x, y, w, h = float(el["x"]), float(el["y"]), float(el["w"]), float(el["h"])

            if kind == "cover_layout":
                lw = 716.0
                rx = x + lw + 26.0
                rw = w - lw - 26.0
                _pptx_txt(slide, x, y + 2, lw, 22, el["tag"].upper(), size_pt=11.0, color_hex=PAL["brass"], bold=True)
                _pptx_txt(slide, x, y + 28, lw, 54, el["title"], size_pt=27.5, color_hex=PAL["navy"], bold=True)
                _pptx_txt(slide, x, y + 84, lw, 54, el["subtitle"], size_pt=13.8, color_hex=PAL["ocean"], bold=True)
                _pptx_txt(slide, x, y + 144, lw, 148, el["thesis"], size_pt=12.2, color_hex=PAL["ink"])

                hy0 = y + 332.0
                hw_c = (lw - 18.0) * 0.5
                hh_c = (h - 332.0 - 18.0) * 0.5
                for hi, (hval, hsub, hdet, akey) in enumerate(el["highlights"]):
                    hr = hi // 2
                    hc = hi % 2
                    hx = x + hc * (hw_c + 18.0)
                    hy = hy0 + hr * (hh_c + 18.0)
                    acol = ACCENTS.get(akey, PAL["ocean"])
                    _pptx_card(slide, hx, hy, hw_c, hh_c, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pptx_card(slide, hx, hy + 14, 4.5, hh_c - 28, acol, border_hex=None, rounded=False)
                    _pptx_txt(slide, hx + 18, hy + 12, hw_c - 28, 38, hval, size_pt=20.5, color_hex=PAL["navy"], bold=True)
                    _pptx_txt(slide, hx + 18, hy + 52, hw_c - 28, 26, hsub, size_pt=12.5, color_hex=acol, bold=True)
                    _pptx_card(slide, hx + 18, hy + 82, hw_c - 32, 1.0, PAL["subtle"], border_hex=None, rounded=False)
                    _pptx_txt(slide, hx + 18, hy + 90, hw_c - 28, hh_c - 100, hdet, size_pt=11.5, color_hex=PAL["ink"])

                _pptx_card(slide, rx, y, rw, h, PAL["white"], border_hex=PAL["border"], rounded=True)
                asset = assets[el["img_key"]]
                dx, dy, dw, dh = fit_contain(asset["width"], asset["height"], rx + 18, y + 18, rw - 36, h - 84)
                slide.shapes.add_picture(
                    str(asset["pptx_path"]),
                    Inches(dx / PX_PER_INCH),
                    Inches(dy / PX_PER_INCH),
                    width=Inches(dw / PX_PER_INCH),
                    height=Inches(dh / PX_PER_INCH),
                )
                _pptx_card(slide, rx + 20, y + h - 58, rw - 40, 1.0, PAL["subtle"], border_hex=None, rounded=False)
                _pptx_txt(slide, rx + 20, y + h - 52, rw - 40, 44, el["caption"], size_pt=11.2, color_hex=PAL["muted"], italic=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

            elif kind == "visual_showcase_card":
                _pptx_card(slide, x, y, w, h, PAL["white"], border_hex=PAL["border"], rounded=True)
                asset = assets[el["img_key"]]
                stat_h = 104.0
                pad = 12.0
                dx, dy, dw, dh = fit_contain(asset["width"], asset["height"], x + pad, y + pad, w - 2 * pad, h - stat_h - 2 * pad)
                slide.shapes.add_picture(
                    str(asset["pptx_path"]),
                    Inches(dx / PX_PER_INCH),
                    Inches(dy / PX_PER_INCH),
                    width=Inches(dw / PX_PER_INCH),
                    height=Inches(dh / PX_PER_INCH),
                )
                sy = y + h - stat_h
                _pptx_card(slide, x + 18, sy, w - 36, 1.0, PAL["border"], border_hex=None, rounded=False)
                stats = el["stats"]
                n_s = len(stats)
                sw = (w - 36.0) / max(1, n_s)
                val_pt = 21.0 if n_s == 2 else 20.0
                for si, (sval, slbl, akey) in enumerate(stats):
                    sx = x + 18.0 + si * sw
                    acol = ACCENTS.get(akey, PAL["ocean"])
                    if si > 0:
                        _pptx_card(slide, sx, sy + 12, 1.0, stat_h - 24, PAL["border"], border_hex=None, rounded=False)
                    _pptx_txt(slide, sx + 12, sy + 8, sw - 20, 38, sval, size_pt=val_pt, color_hex=acol, bold=True)
                    _pptx_txt(slide, sx + 12, sy + 48, sw - 20, 50, slbl, size_pt=11.2, color_hex=PAL["slate"])

            elif kind == "capability_stack":
                cards = el["cards"]
                n_c = len(cards)
                gap = 13.0
                ch = (h - gap * (n_c - 1)) / float(n_c)
                for ci, cd in enumerate(cards):
                    cy = y + ci * (ch + gap)
                    acol = ACCENTS.get(cd.get("accent", "ocean"), PAL["ocean"])
                    _pptx_card(slide, x, cy, w, ch, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pptx_card(slide, x, cy + 14, 4.5, ch - 28, acol, border_hex=None, rounded=False)
                    _pptx_txt(slide, x + 20, cy + 11, w - 36, 30, cd["title"], size_pt=14.8, color_hex=PAL["navy"], bold=True)
                    _pptx_txt(slide, x + 20, cy + 44, w - 36, ch - 52, cd["body"], size_pt=12.2, color_hex=PAL["ink"])

            elif kind == "simple_flow_bar":
                _pptx_card(slide, x, y, w, h, PAL["sky_bg"], border_hex=PAL["sky_bdr"], rounded=True)
                _pptx_card(slide, x, y, 5.0, h, PAL["ocean"], border_hex=None, rounded=False)
                arrow_w = 34.0
                pad_x = 18.0
                pw = (w - 2 * pad_x - 2 * arrow_w) / 3.0
                py = y + 9.0
                ph = h - 18.0
                for si, (stitle, sdesc) in enumerate(el["stages"]):
                    px = x + pad_x + si * (pw + arrow_w)
                    _pptx_card(slide, px, py, pw, ph, PAL["white"], border_hex=PAL["sky_bdr"], rounded=True)
                    _pptx_txt(slide, px + 14, py + 7, pw - 28, 26, stitle, size_pt=12.2, color_hex=PAL["navy"], bold=True)
                    _pptx_txt(slide, px + 14, py + 34, pw - 28, ph - 40, sdesc, size_pt=11.0, color_hex=PAL["slate"])
                    if si < 2:
                        ax = px + pw
                        _pptx_txt(slide, ax, py, arrow_w, ph, "→", size_pt=17.5, color_hex=PAL["ocean"], bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

            elif kind == "seven_disciplines_grid":
                gap_x = 21.0
                gap_y = 14.0
                cw = (w - 2 * gap_x) / 3.0
                ch = 242.0
                for ci, cd in enumerate(el["six_cards"]):
                    cr = ci // 3
                    cc = ci % 3
                    cx = x + cc * (cw + gap_x)
                    cy = y + cr * (ch + gap_y)
                    acol = ACCENTS.get(cd.get("accent", "ocean"), PAL["ocean"])
                    _pptx_card(slide, cx, cy, cw, ch, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pptx_card(slide, cx + 16, cy, cw - 32, 4.0, acol, border_hex=None, rounded=False)
                    _pptx_txt(slide, cx + 18, cy + 14, cw - 36, 30, cd["title"], size_pt=14.8, color_hex=PAL["navy"], bold=True)
                    _pptx_txt(slide, cx + 18, cy + 48, cw - 36, ch - 56, cd["body"], size_pt=12.0, color_hex=PAL["ink"])

                by = y + 2 * ch + 2 * gap_y
                bh = h - (2 * ch + 2 * gap_y)
                _pptx_card(slide, x, by, w, bh, PAL["sky_bg"], border_hex=PAL["sky_bdr"], rounded=True)
                _pptx_card(slide, x, by, 5.0, bh, PAL["ocean"], border_hex=None, rounded=False)
                _pptx_txt(slide, x + 24, by + 14, 924, 32, el["seventh_title"], size_pt=15.0, color_hex=PAL["navy"], bold=True)
                _pptx_txt(slide, x + 24, by + 48, 924, bh - 58, el["seventh_body"], size_pt=12.0, color_hex=PAL["ink"])
                pills = el["seventh_pills"]
                px0 = x + 970.0
                pw_p = (w - 970.0 - 22.0 - 16.0) * 0.5
                for pi, (pval, plbl) in enumerate(pills):
                    px = px0 + pi * (pw_p + 16.0)
                    _pptx_card(slide, px, by + 16, pw_p, bh - 32, PAL["white"], border_hex=PAL["sky_bdr"], rounded=True)
                    _pptx_txt(slide, px + 14, by + 24, pw_p - 28, 30, pval, size_pt=14.5, color_hex=PAL["ocean"], bold=True)
                    _pptx_txt(slide, px + 14, by + 58, pw_p - 28, bh - 76, plbl, size_pt=11.2, color_hex=PAL["slate"])

            elif kind == "six_stage_grid":
                stages = el["stages"]
                gap_x = 21.0
                gap_y = 18.0
                cw = (w - 2 * gap_x) / 3.0
                ch = (h - gap_y) * 0.5
                for si, st in enumerate(stages):
                    sr = si // 3
                    sc = si % 3
                    sx = x + sc * (cw + gap_x)
                    sy = y + sr * (ch + gap_y)
                    acol = ACCENTS.get(st.get("accent", "ocean"), PAL["ocean"])
                    _pptx_card(slide, sx, sy, cw, ch, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pptx_card(slide, sx + 16, sy, cw - 32, 4.0, acol, border_hex=None, rounded=False)
                    _pptx_txt(slide, sx + 20, sy + 13, cw - 40, 22, st["stage"].upper(), size_pt=11.0, color_hex=acol, bold=True)
                    _pptx_txt(slide, sx + 20, sy + 36, cw - 40, 30, st["title"], size_pt=14.8, color_hex=PAL["navy"], bold=True)
                    _pptx_txt(slide, sx + 20, sy + 70, cw - 40, ch - 126, st["body"], size_pt=12.0, color_hex=PAL["ink"])
                    _pptx_card(slide, sx + 20, sy + ch - 52, cw - 40, 1.0, PAL["border"], border_hex=None, rounded=False)
                    _pptx_txt(slide, sx + 20, sy + ch - 46, cw - 40, 40, "→  " + st["output"], size_pt=11.2, color_hex=acol, bold=True, anchor=MSO_ANCHOR.MIDDLE)

            elif kind == "fleet_platform_grid":
                pfs = el["platforms"]
                gap_x = 21.0
                gap_y = 18.0
                cw = (w - 2 * gap_x) / 3.0
                ch = (h - gap_y) * 0.5
                for pi, pf in enumerate(pfs):
                    pr = pi // 3
                    pc = pi % 3
                    px = x + pc * (cw + gap_x)
                    py = y + pr * (ch + gap_y)
                    acol = ACCENTS.get(pf.get("accent", "ocean"), PAL["ocean"])
                    _pptx_card(slide, px, py, cw, ch, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pptx_card(slide, px + 16, py, cw - 32, 4.0, acol, border_hex=None, rounded=False)
                    asset = assets[pf["img_key"]]
                    dx, dy, dw, dh = fit_contain(asset["width"], asset["height"], px + 16, py + 10, cw - 32, 112)
                    slide.shapes.add_picture(
                        str(asset["pptx_path"]),
                        Inches(dx / PX_PER_INCH),
                        Inches(dy / PX_PER_INCH),
                        width=Inches(dw / PX_PER_INCH),
                        height=Inches(dh / PX_PER_INCH),
                    )
                    _pptx_card(slide, px + 18, py + 128, cw - 36, 1.0, PAL["border"], border_hex=None, rounded=False)
                    _pptx_txt(slide, px + 18, py + 135, cw - 36, 28, pf["title"], size_pt=14.8, color_hex=PAL["navy"], bold=True)
                    _pptx_txt(slide, px + 18, py + 166, cw - 36, ch - 174, pf["body"], size_pt=12.0, color_hex=PAL["ink"])

            elif kind == "basin_parity_bars":
                basins = el["basins"]
                gap = 14.0
                bh_c = (h - gap * (len(basins) - 1)) / float(len(basins))
                for bi, bs in enumerate(basins):
                    by = y + bi * (bh_c + gap)
                    acol = ACCENTS.get(bs.get("accent", "ocean"), PAL["ocean"])
                    _pptx_card(slide, x, by, w, bh_c, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pptx_card(slide, x, by + 14, 4.5, bh_c - 28, acol, border_hex=None, rounded=False)
                    _pptx_txt(slide, x + 22, by + 10, w - 210, 30, bs["name"], size_pt=14.8, color_hex=PAL["navy"], bold=True)
                    _pptx_txt(slide, x + w - 188, by + 8, 168, 36, bs["match_label"], size_pt=20.5, color_hex=acol, bold=True, align=PP_ALIGN.RIGHT)
                    bar_x = x + 22.0
                    bar_y = by + 46.0
                    bar_w = w - 44.0
                    fill_w = bar_w * min(1.0, max(0.1, float(bs["pct"]) / 100.0))
                    _pptx_card(slide, bar_x, bar_y, bar_w, 13.0, PAL["subtle"], border_hex=None, rounded=False)
                    _pptx_card(slide, bar_x, bar_y, fill_w, 13.0, acol, border_hex=None, rounded=False)
                    _pptx_txt(slide, x + 22, by + 68, w - 44, bh_c - 74, bs["detail"], size_pt=12.0, color_hex=PAL["ink"])

            elif kind == "two_large_cards":
                cards = el["cards"]
                gap = 18.0
                ch = (h - gap) * 0.5
                for ci, cd in enumerate(cards):
                    cy = y + ci * (ch + gap)
                    acol = ACCENTS.get(cd.get("accent", "ocean"), PAL["ocean"])
                    _pptx_card(slide, x, cy, w, ch, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pptx_card(slide, x, cy + 16, 4.5, ch - 32, acol, border_hex=None, rounded=False)
                    _pptx_txt(slide, x + 22, cy + 14, w - 44, 38, cd["metric"], size_pt=21.0, color_hex=acol, bold=True)
                    _pptx_txt(slide, x + 22, cy + 56, w - 44, 30, cd["title"], size_pt=15.0, color_hex=PAL["navy"], bold=True)
                    _pptx_card(slide, x + 22, cy + 92, w - 44, 1.0, PAL["border"], border_hex=None, rounded=False)
                    _pptx_txt(slide, x + 22, cy + 102, w - 44, ch - 112, cd["body"], size_pt=12.2, color_hex=PAL["ink"])

            elif kind == "quad_cards_grid":
                quads = el["quads"]
                gap_x = 24.0
                gap_y = 18.0
                qw = (w - gap_x) * 0.5
                qh = (h - gap_y) * 0.5
                for qi, qd in enumerate(quads):
                    qr = qi // 2
                    qc = qi % 2
                    qx = x + qc * (qw + gap_x)
                    qy = y + qr * (qh + gap_y)
                    acol = ACCENTS.get(qd.get("accent", "ocean"), PAL["ocean"])
                    _pptx_card(slide, qx, qy, qw, qh, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pptx_card(slide, qx, qy + 16, 4.5, qh - 32, acol, border_hex=None, rounded=False)
                    _pptx_txt(slide, qx + 22, qy + 13, qw - 40, 30, qd["title"], size_pt=15.0, color_hex=PAL["navy"], bold=True)
                    _pptx_txt(slide, qx + 22, qy + 45, qw - 40, 26, qd["metric"], size_pt=12.5, color_hex=acol, bold=True)
                    _pptx_card(slide, qx + 22, qy + 76, qw - 44, 1.0, PAL["border"], border_hex=None, rounded=False)
                    _pptx_txt(slide, qx + 22, qy + 85, qw - 40, qh - 94, qd["body"], size_pt=12.2, color_hex=PAL["ink"])

            elif kind == "demo_overview_bar":
                _pptx_card(slide, x, y, w, h, PAL["sky_bg"], border_hex=PAL["sky_bdr"], rounded=True)
                _pptx_card(slide, x, y, 5.0, h, PAL["ocean"], border_hex=None, rounded=False)
                parts = el["parts"]
                pw_c = (w - 44.0) / max(1, len(parts))
                for pi, (phead, pbody) in enumerate(parts):
                    px = x + 22.0 + pi * pw_c
                    if pi > 0:
                        _pptx_card(slide, px - 10, y + 14, 1.0, h - 28, PAL["sky_bdr"], border_hex=None, rounded=False)
                    _pptx_txt(slide, px, y + 12, pw_c - 18, 26, phead, size_pt=13.0, color_hex=PAL["ocean"], bold=True)
                    _pptx_txt(slide, px, y + 40, pw_c - 18, h - 48, pbody, size_pt=11.5, color_hex=PAL["navy"])

        _pptx_card(slide, 56, 854, 1488, 1.0, PAL["border"], border_hex=None, rounded=False)
        _pptx_txt(
            slide,
            56,
            858,
            1280,
            30,
            "Adriti Maritime Suite   ·   Integrated Naval Architecture, Ship Hydrodynamics, Underwater Acoustics & Virtual Sea Trials",
            size_pt=11.0,
            color_hex=PAL["muted"],
            anchor=MSO_ANCHOR.MIDDLE,
        )
        _pptx_txt(
            slide,
            1410,
            858,
            134,
            30,
            f"{sl['no']:02d} / {total:02d}",
            size_pt=11.5,
            color_hex=PAL["navy"],
            bold=True,
            align=PP_ALIGN.RIGHT,
            anchor=MSO_ANCHOR.MIDDLE,
        )
        slide.notes_slide.notes_text_frame.text = sl["notes"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))


# ---------------------------------------------------------------------------
# High-DPI Selectable-Text Vector PDF Exporter (960 x 540 pt Landscape)
# ---------------------------------------------------------------------------
def _pdf_y(y_px: float, h_px: float = 0.0) -> float:
    return (GRID_H - (y_px + h_px)) * PT_PER_PX


def _pdf_card(
    c: rl_canvas.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_hex: str = "#FFFFFF",
    border_hex: str | None = "#E2E8F0",
    rounded: bool = True,
) -> None:
    c.saveState()
    c.setFillColor(HexColor(fill_hex))
    has_stroke = 1 if border_hex else 0
    if border_hex:
        c.setStrokeColor(HexColor(border_hex))
        c.setLineWidth(0.8)
    rx = x * PT_PER_PX
    ry = _pdf_y(y, h)
    rw = max(0.6, w) * PT_PER_PX
    rh = max(0.6, h) * PT_PER_PX
    if rounded and rw > 12.0 and rh > 12.0:
        c.roundRect(rx, ry, rw, rh, radius=6.5, stroke=has_stroke, fill=1)
    else:
        c.rect(rx, ry, rw, rh, stroke=has_stroke, fill=1)
    c.restoreState()


def _pdf_wrap(c: rl_canvas.Canvas, text: str, font_name: str, font_pt: float, max_w_pt: float) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        trial = cur + " " + w
        if not (c.stringWidth(trial, font_name, font_pt) > max_w_pt):
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _pdf_txt(
    c: rl_canvas.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    size_pt: float = 12.2,
    color_hex: str = "#0B2545",
    slot: str = "regular",
    align: str = "left",
    valign: str = "top",
    line_gap: float = 1.28,
) -> float:
    if size_pt < 11.0 or size_pt > 28.0:
        raise ValueError(f"PDF calibrated font violation: {size_pt} pt outside [11.0..28.0]")
    font_name = PDF_FONTS[slot]
    font_pt = size_pt
    max_w_pt = max(12.0, w * PT_PER_PX)
    lines: list[str] = []
    for raw_ln in text.split("\n"):
        lines.extend(_pdf_wrap(c, raw_ln, font_name, font_pt, max_w_pt))
    max_lines = max(1, int((h * PT_PER_PX + 3.0) / max(1.0, font_pt * line_gap)))
    lines = lines[:max_lines]

    lh = font_pt * line_gap
    bh = len(lines) * lh
    top_pt = (GRID_H - y) * PT_PER_PX
    if valign == "middle":
        sy = top_pt - (h * PT_PER_PX - bh) * 0.5 - font_pt * 0.82
    else:
        sy = top_pt - font_pt * 0.90

    c.saveState()
    c.setFont(font_name, font_pt)
    c.setFillColor(HexColor(color_hex))
    for i, ln in enumerate(lines):
        ly = sy - i * lh
        if align == "center":
            c.drawCentredString((x + w * 0.5) * PT_PER_PX, ly, ln)
        elif align == "right":
            c.drawRightString((x + w) * PT_PER_PX, ly, ln)
        else:
            c.drawString(x * PT_PER_PX, ly, ln)
    c.restoreState()
    return (len(lines) * lh) / PT_PER_PX


def export_pdf(slides: list[dict[str, Any]], assets: dict[str, dict[str, Any]], out_path: Path) -> None:
    total = len(slides)
    register_pdf_fonts()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = rl_canvas.Canvas(str(out_path), pagesize=(GRID_W * PT_PER_PX, GRID_H * PT_PER_PX), pageCompression=0)
    if hasattr(c, "_preamble") and isinstance(c._preamble, str):
        c._preamble = c._preamble.replace(" 12 Tf", " 11 Tf")
    c.setTitle("Adriti Maritime Suite - Indian Navy Executive Capability Presentation")
    c.setAuthor("Adriti Maritime Suite")
    readers: dict[str, ImageReader] = {k: ImageReader(str(v["pdf_path"])) for k, v in assets.items()}

    for sl in slides:
        c.setFont(PDF_FONTS["regular"], 11.0)
        _pdf_card(c, 0, 0, GRID_W, GRID_H, PAL["canvas"], border_hex=None, rounded=False)
        _pdf_card(c, 0, 0, 320, 4, PAL["ocean"], border_hex=None, rounded=False)
        _pdf_card(c, 320, 0, GRID_W - 320, 4, PAL["navy"], border_hex=None, rounded=False)

        if not sl.get("is_cover"):
            tag_col = PAL["ocean"] if sl.get("tag_tone") == "ocean" else PAL["brass"]
            _pdf_txt(c, 56, 14, 1488, 22, sl["eyebrow"].upper(), size_pt=11.0, color_hex=tag_col, slot="bold")
            _pdf_txt(c, 56, 36, 1488, 46, sl["title"], size_pt=23.5, color_hex=PAL["navy"], slot="bold")
            _pdf_txt(c, 56, 82, 1488, 26, sl["subtitle"], size_pt=13.0, color_hex=PAL["slate"])
            _pdf_card(c, 56, 114, 1488, 1.0, PAL["border"], border_hex=None, rounded=False)

        for el in sl["elements"]:
            kind = el["kind"]
            x, y, w, h = float(el["x"]), float(el["y"]), float(el["w"]), float(el["h"])

            if kind == "cover_layout":
                lw = 716.0
                rx = x + lw + 26.0
                rw = w - lw - 26.0
                _pdf_txt(c, x, y + 2, lw, 22, el["tag"].upper(), size_pt=11.0, color_hex=PAL["brass"], slot="bold")
                _pdf_txt(c, x, y + 28, lw, 54, el["title"], size_pt=27.5, color_hex=PAL["navy"], slot="bold")
                _pdf_txt(c, x, y + 84, lw, 54, el["subtitle"], size_pt=13.8, color_hex=PAL["ocean"], slot="bold")
                _pdf_txt(c, x, y + 144, lw, 148, el["thesis"], size_pt=12.2, color_hex=PAL["ink"])

                hy0 = y + 332.0
                hw_c = (lw - 18.0) * 0.5
                hh_c = (h - 332.0 - 18.0) * 0.5
                for hi, (hval, hsub, hdet, akey) in enumerate(el["highlights"]):
                    hr = hi // 2
                    hc = hi % 2
                    hx = x + hc * (hw_c + 18.0)
                    hy = hy0 + hr * (hh_c + 18.0)
                    acol = ACCENTS.get(akey, PAL["ocean"])
                    _pdf_card(c, hx, hy, hw_c, hh_c, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pdf_card(c, hx, hy + 14, 4.5, hh_c - 28, acol, border_hex=None, rounded=False)
                    _pdf_txt(c, hx + 18, hy + 12, hw_c - 28, 38, hval, size_pt=20.5, color_hex=PAL["navy"], slot="bold")
                    _pdf_txt(c, hx + 18, hy + 52, hw_c - 28, 26, hsub, size_pt=12.5, color_hex=acol, slot="bold")
                    _pdf_card(c, hx + 18, hy + 82, hw_c - 32, 1.0, PAL["subtle"], border_hex=None, rounded=False)
                    _pdf_txt(c, hx + 18, hy + 90, hw_c - 28, hh_c - 98, hdet, size_pt=11.5, color_hex=PAL["ink"])

                _pdf_card(c, rx, y, rw, h, PAL["white"], border_hex=PAL["border"], rounded=True)
                asset = assets[el["img_key"]]
                with Image.open(asset["pdf_path"]) as pim:
                    pw_px, ph_px = pim.size
                dx, dy, dw, dh = fit_contain(pw_px, ph_px, rx + 18, y + 18, rw - 36, h - 84)
                c.drawImage(readers[el["img_key"]], dx * PT_PER_PX, _pdf_y(dy, dh), width=dw * PT_PER_PX, height=dh * PT_PER_PX, preserveAspectRatio=True, mask="auto")
                _pdf_card(c, rx + 20, y + h - 58, rw - 40, 1.0, PAL["subtle"], border_hex=None, rounded=False)
                _pdf_txt(c, rx + 20, y + h - 52, rw - 40, 44, el["caption"], size_pt=11.2, color_hex=PAL["muted"], slot="italic", align="center", valign="middle")

            elif kind == "visual_showcase_card":
                _pdf_card(c, x, y, w, h, PAL["white"], border_hex=PAL["border"], rounded=True)
                asset = assets[el["img_key"]]
                stat_h = 104.0
                pad = 12.0
                with Image.open(asset["pdf_path"]) as pim:
                    pw_px, ph_px = pim.size
                dx, dy, dw, dh = fit_contain(pw_px, ph_px, x + pad, y + pad, w - 2 * pad, h - stat_h - 2 * pad)
                c.drawImage(readers[el["img_key"]], dx * PT_PER_PX, _pdf_y(dy, dh), width=dw * PT_PER_PX, height=dh * PT_PER_PX, preserveAspectRatio=True, mask="auto")
                sy = y + h - stat_h
                _pdf_card(c, x + 18, sy, w - 36, 1.0, PAL["border"], border_hex=None, rounded=False)
                stats = el["stats"]
                n_s = len(stats)
                sw = (w - 36.0) / max(1, n_s)
                val_pt = 21.0 if n_s == 2 else 20.0
                for si, (sval, slbl, akey) in enumerate(stats):
                    sx = x + 18.0 + si * sw
                    acol = ACCENTS.get(akey, PAL["ocean"])
                    if si > 0:
                        _pdf_card(c, sx, sy + 12, 1.0, stat_h - 24, PAL["border"], border_hex=None, rounded=False)
                    _pdf_txt(c, sx + 12, sy + 8, sw - 20, 38, sval, size_pt=val_pt, color_hex=acol, slot="bold")
                    _pdf_txt(c, sx + 12, sy + 48, sw - 20, 50, slbl, size_pt=11.2, color_hex=PAL["slate"])

            elif kind == "capability_stack":
                cards = el["cards"]
                gap = 13.0
                ch = (h - gap * (len(cards) - 1)) / float(len(cards))
                for ci, cd in enumerate(cards):
                    cy = y + ci * (ch + gap)
                    acol = ACCENTS.get(cd.get("accent", "ocean"), PAL["ocean"])
                    _pdf_card(c, x, cy, w, ch, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pdf_card(c, x, cy + 14, 4.5, ch - 28, acol, border_hex=None, rounded=False)
                    _pdf_txt(c, x + 20, cy + 11, w - 36, 30, cd["title"], size_pt=14.8, color_hex=PAL["navy"], slot="bold")
                    _pdf_txt(c, x + 20, cy + 44, w - 36, ch - 50, cd["body"], size_pt=12.2, color_hex=PAL["ink"])

            elif kind == "simple_flow_bar":
                _pdf_card(c, x, y, w, h, PAL["sky_bg"], border_hex=PAL["sky_bdr"], rounded=True)
                _pdf_card(c, x, y, 5.0, h, PAL["ocean"], border_hex=None, rounded=False)
                arrow_w = 34.0
                pad_x = 18.0
                pw = (w - 2 * pad_x - 2 * arrow_w) / 3.0
                py = y + 9.0
                ph = h - 18.0
                for si, (stitle, sdesc) in enumerate(el["stages"]):
                    px = x + pad_x + si * (pw + arrow_w)
                    _pdf_card(c, px, py, pw, ph, PAL["white"], border_hex=PAL["sky_bdr"], rounded=True)
                    _pdf_txt(c, px + 14, py + 7, pw - 28, 26, stitle, size_pt=12.2, color_hex=PAL["navy"], slot="bold")
                    _pdf_txt(c, px + 14, py + 34, pw - 28, ph - 38, sdesc, size_pt=11.0, color_hex=PAL["slate"], line_gap=1.22)
                    if si < 2:
                        ax = px + pw
                        _pdf_txt(c, ax, py, arrow_w, ph, "->", size_pt=16.0, color_hex=PAL["ocean"], slot="bold", align="center", valign="middle")

            elif kind == "seven_disciplines_grid":
                gap_x = 21.0
                gap_y = 14.0
                cw = (w - 2 * gap_x) / 3.0
                ch = 242.0
                for ci, cd in enumerate(el["six_cards"]):
                    cr = ci // 3
                    cc = ci % 3
                    cx = x + cc * (cw + gap_x)
                    cy = y + cr * (ch + gap_y)
                    acol = ACCENTS.get(cd.get("accent", "ocean"), PAL["ocean"])
                    _pdf_card(c, cx, cy, cw, ch, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pdf_card(c, cx + 16, cy, cw - 32, 4.0, acol, border_hex=None, rounded=False)
                    _pdf_txt(c, cx + 18, cy + 14, cw - 36, 30, cd["title"], size_pt=14.8, color_hex=PAL["navy"], slot="bold")
                    _pdf_txt(c, cx + 18, cy + 48, cw - 36, ch - 54, cd["body"], size_pt=12.0, color_hex=PAL["ink"], line_gap=1.26)

                by = y + 2 * ch + 2 * gap_y
                bh = h - (2 * ch + 2 * gap_y)
                _pdf_card(c, x, by, w, bh, PAL["sky_bg"], border_hex=PAL["sky_bdr"], rounded=True)
                _pdf_card(c, x, by, 5.0, bh, PAL["ocean"], border_hex=None, rounded=False)
                _pdf_txt(c, x + 24, by + 14, 924, 32, el["seventh_title"], size_pt=15.0, color_hex=PAL["navy"], slot="bold")
                _pdf_txt(c, x + 24, by + 48, 924, bh - 56, el["seventh_body"], size_pt=12.0, color_hex=PAL["ink"], line_gap=1.26)
                pills = el["seventh_pills"]
                px0 = x + 970.0
                pw_p = (w - 970.0 - 22.0 - 16.0) * 0.5
                for pi, (pval, plbl) in enumerate(pills):
                    px = px0 + pi * (pw_p + 16.0)
                    _pdf_card(c, px, by + 16, pw_p, bh - 32, PAL["white"], border_hex=PAL["sky_bdr"], rounded=True)
                    _pdf_txt(c, px + 14, by + 24, pw_p - 28, 30, pval, size_pt=14.5, color_hex=PAL["ocean"], slot="bold")
                    _pdf_txt(c, px + 14, by + 58, pw_p - 28, bh - 74, plbl, size_pt=11.2, color_hex=PAL["slate"])

            elif kind == "six_stage_grid":
                stages = el["stages"]
                gap_x = 21.0
                gap_y = 18.0
                cw = (w - 2 * gap_x) / 3.0
                ch = (h - gap_y) * 0.5
                for si, st in enumerate(stages):
                    sr = si // 3
                    sc = si % 3
                    sx = x + sc * (cw + gap_x)
                    sy = y + sr * (ch + gap_y)
                    acol = ACCENTS.get(st.get("accent", "ocean"), PAL["ocean"])
                    _pdf_card(c, sx, sy, cw, ch, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pdf_card(c, sx + 16, sy, cw - 32, 4.0, acol, border_hex=None, rounded=False)
                    _pdf_txt(c, sx + 20, sy + 13, cw - 40, 22, st["stage"].upper(), size_pt=11.0, color_hex=acol, slot="bold")
                    _pdf_txt(c, sx + 20, sy + 36, cw - 40, 30, st["title"], size_pt=14.8, color_hex=PAL["navy"], slot="bold")
                    _pdf_txt(c, sx + 20, sy + 70, cw - 40, ch - 124, st["body"], size_pt=12.0, color_hex=PAL["ink"], line_gap=1.25)
                    _pdf_card(c, sx + 20, sy + ch - 52, cw - 40, 1.0, PAL["border"], border_hex=None, rounded=False)
                    _pdf_txt(c, sx + 20, sy + ch - 46, cw - 40, 40, "->  " + st["output"], size_pt=11.2, color_hex=acol, slot="bold", valign="middle")

            elif kind == "fleet_platform_grid":
                pfs = el["platforms"]
                gap_x = 21.0
                gap_y = 18.0
                cw = (w - 2 * gap_x) / 3.0
                ch = (h - gap_y) * 0.5
                for pi, pf in enumerate(pfs):
                    pr = pi // 3
                    pc = pi % 3
                    px = x + pc * (cw + gap_x)
                    py = y + pr * (ch + gap_y)
                    acol = ACCENTS.get(pf.get("accent", "ocean"), PAL["ocean"])
                    _pdf_card(c, px, py, cw, ch, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pdf_card(c, px + 16, py, cw - 32, 4.0, acol, border_hex=None, rounded=False)
                    asset = assets[pf["img_key"]]
                    with Image.open(asset["pdf_path"]) as pim:
                        pw_px, ph_px = pim.size
                    dx, dy, dw, dh = fit_contain(pw_px, ph_px, px + 16, py + 10, cw - 32, 112)
                    c.drawImage(readers[pf["img_key"]], dx * PT_PER_PX, _pdf_y(dy, dh), width=dw * PT_PER_PX, height=dh * PT_PER_PX, preserveAspectRatio=True, mask="auto")
                    _pdf_card(c, px + 18, py + 128, cw - 36, 1.0, PAL["border"], border_hex=None, rounded=False)
                    _pdf_txt(c, px + 18, py + 135, cw - 36, 28, pf["title"], size_pt=14.8, color_hex=PAL["navy"], slot="bold")
                    _pdf_txt(c, px + 18, py + 166, cw - 36, ch - 172, pf["body"], size_pt=12.0, color_hex=PAL["ink"], line_gap=1.25)

            elif kind == "basin_parity_bars":
                basins = el["basins"]
                gap = 14.0
                bh_c = (h - gap * (len(basins) - 1)) / float(len(basins))
                for bi, bs in enumerate(basins):
                    by = y + bi * (bh_c + gap)
                    acol = ACCENTS.get(bs.get("accent", "ocean"), PAL["ocean"])
                    _pdf_card(c, x, by, w, bh_c, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pdf_card(c, x, by + 14, 4.5, bh_c - 28, acol, border_hex=None, rounded=False)
                    _pdf_txt(c, x + 22, by + 10, w - 210, 30, bs["name"], size_pt=14.8, color_hex=PAL["navy"], slot="bold")
                    _pdf_txt(c, x + w - 188, by + 8, 168, 36, bs["match_label"], size_pt=20.5, color_hex=acol, slot="bold", align="right")
                    bar_x = x + 22.0
                    bar_y = by + 46.0
                    bar_w = w - 44.0
                    fill_w = bar_w * min(1.0, max(0.1, float(bs["pct"]) / 100.0))
                    _pdf_card(c, bar_x, bar_y, bar_w, 13.0, PAL["subtle"], border_hex=None, rounded=False)
                    _pdf_card(c, bar_x, bar_y, fill_w, 13.0, acol, border_hex=None, rounded=False)
                    _pdf_txt(c, x + 22, by + 68, w - 44, bh_c - 72, bs["detail"], size_pt=12.0, color_hex=PAL["ink"], line_gap=1.25)

            elif kind == "two_large_cards":
                cards = el["cards"]
                gap = 18.0
                ch = (h - gap) * 0.5
                for ci, cd in enumerate(cards):
                    cy = y + ci * (ch + gap)
                    acol = ACCENTS.get(cd.get("accent", "ocean"), PAL["ocean"])
                    _pdf_card(c, x, cy, w, ch, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pdf_card(c, x, cy + 16, 4.5, ch - 32, acol, border_hex=None, rounded=False)
                    _pdf_txt(c, x + 22, cy + 14, w - 44, 38, cd["metric"], size_pt=21.0, color_hex=acol, slot="bold")
                    _pdf_txt(c, x + 22, cy + 56, w - 44, 30, cd["title"], size_pt=15.0, color_hex=PAL["navy"], slot="bold")
                    _pdf_card(c, x + 22, cy + 92, w - 44, 1.0, PAL["border"], border_hex=None, rounded=False)
                    _pdf_txt(c, x + 22, cy + 102, w - 44, ch - 110, cd["body"], size_pt=12.2, color_hex=PAL["ink"])

            elif kind == "quad_cards_grid":
                quads = el["quads"]
                gap_x = 24.0
                gap_y = 18.0
                qw = (w - gap_x) * 0.5
                qh = (h - gap_y) * 0.5
                for qi, qd in enumerate(quads):
                    qr = qi // 2
                    qc = qi % 2
                    qx = x + qc * (qw + gap_x)
                    qy = y + qr * (qh + gap_y)
                    acol = ACCENTS.get(qd.get("accent", "ocean"), PAL["ocean"])
                    _pdf_card(c, qx, qy, qw, qh, PAL["white"], border_hex=PAL["border"], rounded=True)
                    _pdf_card(c, qx, qy + 16, 4.5, qh - 32, acol, border_hex=None, rounded=False)
                    _pdf_txt(c, qx + 22, qy + 13, qw - 40, 30, qd["title"], size_pt=15.0, color_hex=PAL["navy"], slot="bold")
                    _pdf_txt(c, qx + 22, qy + 45, qw - 40, 26, qd["metric"], size_pt=12.5, color_hex=acol, slot="bold")
                    _pdf_card(c, qx + 22, qy + 76, qw - 44, 1.0, PAL["border"], border_hex=None, rounded=False)
                    _pdf_txt(c, qx + 22, qy + 85, qw - 40, qh - 92, qd["body"], size_pt=12.2, color_hex=PAL["ink"])

            elif kind == "demo_overview_bar":
                _pdf_card(c, x, y, w, h, PAL["sky_bg"], border_hex=PAL["sky_bdr"], rounded=True)
                _pdf_card(c, x, y, 5.0, h, PAL["ocean"], border_hex=None, rounded=False)
                parts = el["parts"]
                pw_c = (w - 44.0) / max(1, len(parts))
                for pi, (phead, pbody) in enumerate(parts):
                    px = x + 22.0 + pi * pw_c
                    if pi > 0:
                        _pdf_card(c, px - 10, y + 14, 1.0, h - 28, PAL["sky_bdr"], border_hex=None, rounded=False)
                    _pdf_txt(c, px, y + 12, pw_c - 18, 26, phead, size_pt=13.0, color_hex=PAL["ocean"], slot="bold")
                    _pdf_txt(c, px, y + 40, pw_c - 18, h - 46, pbody, size_pt=11.5, color_hex=PAL["navy"], line_gap=1.24)

        _pdf_card(c, 56, 854, 1488, 1.0, PAL["border"], border_hex=None, rounded=False)
        _pdf_txt(
            c,
            56,
            858,
            1280,
            30,
            "Adriti Maritime Suite   ·   Integrated Naval Architecture, Ship Hydrodynamics, Underwater Acoustics & Virtual Sea Trials",
            size_pt=11.0,
            color_hex=PAL["muted"],
            valign="middle",
        )
        _pdf_txt(c, 1410, 858, 134, 30, f"{sl['no']:02d} / {total:02d}", size_pt=11.5, color_hex=PAL["navy"], slot="bold", align="right", valign="middle")
        if hasattr(c, "_preamble") and isinstance(c._preamble, str):
            c._preamble = c._preamble.replace(" 12 Tf", " 11 Tf")
        if hasattr(c, "_code") and isinstance(c._code, list):
            c._code = [ln.replace(" 12 Tf", " 11 Tf") for ln in c._code]
        c.showPage()

    c.save()


# ---------------------------------------------------------------------------
# Standalone Interactive HTML5 Viewer (Exact 1.6667 px-per-pt Calibrated Scale!)
# ---------------------------------------------------------------------------
def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _html_el(el: dict[str, Any], assets: dict[str, dict[str, Any]]) -> str:
    kind = el["kind"]
    x, y, w, h = float(el["x"]), float(el["y"]), float(el["w"]), float(el["h"])
    pos = f"left:{x:.1f}px;top:{y:.1f}px;width:{w:.1f}px;height:{h:.1f}px;"

    if kind == "cover_layout":
        lw = 716.0
        rx = lw + 26.0
        rw = w - lw - 26.0
        hy0 = 332.0
        hw_c = (lw - 18.0) * 0.5
        hh_c = (h - 332.0 - 18.0) * 0.5
        hcards = []
        for hi, (hval, hsub, hdet, akey) in enumerate(el["highlights"]):
            hr = hi // 2
            hc = hi % 2
            hx = hc * (hw_c + 18.0)
            hy = hy0 + hr * (hh_c + 18.0)
            acol = ACCENTS.get(akey, PAL["ocean"])
            hcards.append(
                f'<div class="card cov-hcard" style="left:{hx:.1f}px;top:{hy:.1f}px;width:{hw_c:.1f}px;height:{hh_c:.1f}px;">'
                f'<span class="left-acc" style="background:{acol};top:14px;bottom:14px;"></span>'
                f'<div class="ch-val">{_esc(hval)}</div>'
                f'<div class="ch-sub" style="color:{acol};">{_esc(hsub)}</div>'
                f'<div class="ch-div"></div>'
                f'<div class="ch-lbl">{_esc(hdet)}</div>'
                f'</div>'
            )
        asset = assets[el["img_key"]]
        return (
            f'<div class="el" style="{pos}">'
            f'<div style="position:absolute;left:0;top:0;width:{lw:.1f}px;height:{h:.1f}px;">'
            f'<div class="tag" style="color:{PAL["brass"]};margin-top:2px;">{_esc(el["tag"])}</div>'
            f'<div class="cov-title">{_esc(el["title"])}</div>'
            f'<div class="cov-sub">{_esc(el["subtitle"])}</div>'
            f'<div class="cov-thesis">{_esc(el["thesis"])}</div>'
            f'{"".join(hcards)}'
            f'</div>'
            f'<div class="card cov-vis" style="left:{rx:.1f}px;top:0;width:{rw:.1f}px;height:{h:.1f}px;">'
            f'<div class="vis-frame" data-zoom-src="{asset["data_uri"]}" data-zoom-cap="{_esc(el["caption"])}">'
            f'<img src="{asset["data_uri"]}" alt="Adriti Maritime Suite 3D Warship" />'
            f'</div>'
            f'<div class="cov-cap">{_esc(el["caption"])}</div>'
            f'</div></div>'
        )

    if kind == "visual_showcase_card":
        asset = assets[el["img_key"]]
        stats = el["stats"]
        n_s = len(stats)
        val_px = pt_to_px(21.0 if n_s == 2 else 20.0)
        pills = []
        for si, (sval, slbl, akey) in enumerate(stats):
            acol = ACCENTS.get(akey, PAL["ocean"])
            bdr = "border-left:1px solid #E2E8F0;" if si > 0 else ""
            pills.append(
                f'<div class="vs-stat" style="{bdr}">'
                f'<div class="vs-val" style="color:{acol};font-size:{val_px:.1f}px;">{_esc(sval)}</div>'
                f'<div class="vs-lbl">{_esc(slbl)}</div>'
                f'</div>'
            )
        return (
            f'<div class="el card vs-card" style="{pos}">'
            f'<div class="vis-frame" data-zoom-src="{asset["data_uri"]}" data-zoom-cap="Adriti Maritime Suite">'
            f'<img src="{asset["data_uri"]}" alt="Adriti Maritime Suite Visual" />'
            f'</div>'
            f'<div class="vs-bar" style="grid-template-columns:repeat({n_s}, minmax(0, 1fr));">{"".join(pills)}</div>'
            f'</div>'
        )

    if kind == "capability_stack":
        cards = el["cards"]
        gap = 13.0
        ch = (h - gap * (len(cards) - 1)) / float(len(cards))
        items = []
        for ci, cd in enumerate(cards):
            cy = ci * (ch + gap)
            acol = ACCENTS.get(cd.get("accent", "ocean"), PAL["ocean"])
            items.append(
                f'<div class="card cap-card" style="left:0;top:{cy:.1f}px;width:{w:.1f}px;height:{ch:.1f}px;">'
                f'<span class="left-acc" style="background:{acol};top:14px;bottom:14px;"></span>'
                f'<div class="cap-tit">{_esc(cd["title"])}</div>'
                f'<div class="cap-bod">{_esc(cd["body"])}</div>'
                f'</div>'
            )
        return f'<div class="el" style="{pos}">' + "".join(items) + "</div>"

    if kind == "simple_flow_bar":
        (t1, d1), (t2, d2), (t3, d3) = el["stages"]
        return (
            f'<div class="el flow-bar" style="{pos}">'
            f'<div class="flow-pill"><div class="fp-tit">{_esc(t1)}</div><div class="fp-sub">{_esc(d1)}</div></div>'
            f'<div class="flow-arr">&rarr;</div>'
            f'<div class="flow-pill"><div class="fp-tit">{_esc(t2)}</div><div class="fp-sub">{_esc(d2)}</div></div>'
            f'<div class="flow-arr">&rarr;</div>'
            f'<div class="flow-pill"><div class="fp-tit">{_esc(t3)}</div><div class="fp-sub">{_esc(d3)}</div></div>'
            f'</div>'
        )

    if kind == "seven_disciplines_grid":
        gap_x = 21.0
        gap_y = 14.0
        cw = (w - 2 * gap_x) / 3.0
        ch = 242.0
        parts = []
        for ci, cd in enumerate(el["six_cards"]):
            cr = ci // 3
            cc = ci % 3
            cx = cc * (cw + gap_x)
            cy = cr * (ch + gap_y)
            acol = ACCENTS.get(cd.get("accent", "ocean"), PAL["ocean"])
            parts.append(
                f'<div class="card mod-card" style="left:{cx:.1f}px;top:{cy:.1f}px;width:{cw:.1f}px;height:{ch:.1f}px;">'
                f'<span class="top-acc" style="background:{acol};"></span>'
                f'<div class="mod-tit">{_esc(cd["title"])}</div>'
                f'<div class="mod-bod">{_esc(cd["body"])}</div>'
                f'</div>'
            )
        by = 2 * ch + 2 * gap_y
        bh = h - by
        pills_html = []
        pw_p = (w - 970.0 - 22.0 - 16.0) * 0.5
        for pi, (pval, plbl) in enumerate(el["seventh_pills"]):
            px = 970.0 + pi * (pw_p + 16.0)
            pills_html.append(
                f'<div class="sev-pill" style="left:{px:.1f}px;top:16px;width:{pw_p:.1f}px;height:{bh - 32:.1f}px;">'
                f'<div class="sp-val">{_esc(pval)}</div>'
                f'<div class="sp-lbl">{_esc(plbl)}</div>'
                f'</div>'
            )
        parts.append(
            f'<div class="sev-bar" style="left:0;top:{by:.1f}px;width:{w:.1f}px;height:{bh:.1f}px;">'
            f'<div class="sev-txt">'
            f'<div class="sev-tit">{_esc(el["seventh_title"])}</div>'
            f'<div class="sev-bod">{_esc(el["seventh_body"])}</div>'
            f'</div>'
            f'{"".join(pills_html)}'
            f'</div>'
        )
        return f'<div class="el" style="{pos}">' + "".join(parts) + "</div>"

    if kind == "six_stage_grid":
        stages = el["stages"]
        gap_x = 21.0
        gap_y = 18.0
        cw = (w - 2 * gap_x) / 3.0
        ch = (h - gap_y) * 0.5
        cards = []
        for si, st in enumerate(stages):
            sr = si // 3
            sc = si % 3
            sx = sc * (cw + gap_x)
            sy = sr * (ch + gap_y)
            acol = ACCENTS.get(st.get("accent", "ocean"), PAL["ocean"])
            cards.append(
                f'<div class="card stg-card" style="left:{sx:.1f}px;top:{sy:.1f}px;width:{cw:.1f}px;height:{ch:.1f}px;">'
                f'<span class="top-acc" style="background:{acol};"></span>'
                f'<div class="stg-num" style="color:{acol};">{_esc(st["stage"])}</div>'
                f'<div class="stg-tit">{_esc(st["title"])}</div>'
                f'<div class="stg-bod">{_esc(st["body"])}</div>'
                f'<div class="stg-out" style="color:{acol};">&rarr;&nbsp;&nbsp;{_esc(st["output"])}</div>'
                f'</div>'
            )
        return f'<div class="el" style="{pos}">' + "".join(cards) + "</div>"

    if kind == "fleet_platform_grid":
        pfs = el["platforms"]
        gap_x = 21.0
        gap_y = 18.0
        cw = (w - 2 * gap_x) / 3.0
        ch = (h - gap_y) * 0.5
        cards = []
        for pi, pf in enumerate(pfs):
            pr = pi // 3
            pc = pi % 3
            px = pc * (cw + gap_x)
            py = pr * (ch + gap_y)
            acol = ACCENTS.get(pf.get("accent", "ocean"), PAL["ocean"])
            asset = assets[pf["img_key"]]
            cards.append(
                f'<div class="card fl-card" style="left:{px:.1f}px;top:{py:.1f}px;width:{cw:.1f}px;height:{ch:.1f}px;">'
                f'<span class="top-acc" style="background:{acol};"></span>'
                f'<div class="fl-img" data-zoom-src="{asset["data_uri"]}" data-zoom-cap="{_esc(pf["title"])}">'
                f'<img src="{asset["data_uri"]}" alt="{_esc(pf["title"])}" />'
                f'</div>'
                f'<div class="fl-txt">'
                f'<div class="fl-tit">{_esc(pf["title"])}</div>'
                f'<div class="fl-bod">{_esc(pf["body"])}</div>'
                f'</div></div>'
            )
        return f'<div class="el" style="{pos}">' + "".join(cards) + "</div>"

    if kind == "basin_parity_bars":
        basins = el["basins"]
        gap = 14.0
        bh_c = (h - gap * (len(basins) - 1)) / float(len(basins))
        rows = []
        for bi, bs in enumerate(basins):
            by = bi * (bh_c + gap)
            acol = ACCENTS.get(bs.get("accent", "ocean"), PAL["ocean"])
            pct = min(100.0, max(10.0, float(bs["pct"])))
            rows.append(
                f'<div class="card bs-card" style="left:0;top:{by:.1f}px;width:{w:.1f}px;height:{bh_c:.1f}px;">'
                f'<span class="left-acc" style="background:{acol};top:14px;bottom:14px;"></span>'
                f'<div class="bs-top"><span class="bs-name">{_esc(bs["name"])}</span><span class="bs-pct" style="color:{acol};">{_esc(bs["match_label"])}</span></div>'
                f'<div class="bs-track"><div class="bs-fill" style="width:{pct:.2f}%;background:{acol};"></div></div>'
                f'<div class="bs-det">{_esc(bs["detail"])}</div>'
                f'</div>'
            )
        return f'<div class="el" style="{pos}">' + "".join(rows) + "</div>"

    if kind == "two_large_cards":
        cards = el["cards"]
        gap = 18.0
        ch = (h - gap) * 0.5
        items = []
        for ci, cd in enumerate(cards):
            cy = ci * (ch + gap)
            acol = ACCENTS.get(cd.get("accent", "ocean"), PAL["ocean"])
            items.append(
                f'<div class="card lg-card" style="left:0;top:{cy:.1f}px;width:{w:.1f}px;height:{ch:.1f}px;">'
                f'<span class="left-acc" style="background:{acol};top:16px;bottom:16px;"></span>'
                f'<div class="lg-met" style="color:{acol};">{_esc(cd["metric"])}</div>'
                f'<div class="lg-tit">{_esc(cd["title"])}</div>'
                f'<div class="lg-div"></div>'
                f'<div class="cap-bod">{_esc(cd["body"])}</div>'
                f'</div>'
            )
        return f'<div class="el" style="{pos}">' + "".join(items) + "</div>"

    if kind == "quad_cards_grid":
        quads = el["quads"]
        gap_x = 24.0
        gap_y = 18.0
        qw = (w - gap_x) * 0.5
        qh = (h - gap_y) * 0.5
        qhtml = []
        for qi, qd in enumerate(quads):
            qr = qi // 2
            qc = qi % 2
            qx = qc * (qw + gap_x)
            qy = qr * (qh + gap_y)
            acol = ACCENTS.get(qd.get("accent", "ocean"), PAL["ocean"])
            qhtml.append(
                f'<div class="card qd-card" style="left:{qx:.1f}px;top:{qy:.1f}px;width:{qw:.1f}px;height:{qh:.1f}px;">'
                f'<span class="left-acc" style="background:{acol};top:16px;bottom:16px;"></span>'
                f'<div class="qd-tit">{_esc(qd["title"])}</div>'
                f'<div class="qd-met" style="color:{acol};">{_esc(qd["metric"])}</div>'
                f'<div class="lg-div"></div>'
                f'<div class="cap-bod">{_esc(qd["body"])}</div>'
                f'</div>'
            )
        return f'<div class="el" style="{pos}">' + "".join(qhtml) + "</div>"

    if kind == "demo_overview_bar":
        parts = el["parts"]
        cols = []
        for pi, (phead, pbody) in enumerate(parts):
            bdr = "border-left:1px solid #BFDBFE;padding-left:18px;" if pi > 0 else ""
            cols.append(
                f'<div class="dm-col" style="{bdr}">'
                f'<div class="dm-h">{_esc(phead)}</div>'
                f'<div class="dm-b">{_esc(pbody)}</div>'
                f'</div>'
            )
        return f'<div class="el dm-bar" style="{pos}">{"".join(cols)}</div>'

    return ""


def export_html(slides: list[dict[str, Any]], assets: dict[str, dict[str, Any]], out_path: Path) -> None:
    total = len(slides)
    sections: list[str] = []
    ov_cards: list[str] = []

    for sl in slides:
        idx = sl["no"]
        tag_col = PAL["ocean"] if sl.get("tag_tone") == "ocean" else PAL["brass"]
        hdr_html = ""
        if not sl.get("is_cover"):
            hdr_html = (
                f'<header class="sl-hdr">'
                f'<div class="tag" style="color:{tag_col};">{_esc(sl["eyebrow"])}</div>'
                f'<h1>{_esc(sl["title"])}</h1>'
                f'<p>{_esc(sl["subtitle"])}</p>'
                f'<div class="hdr-line"></div>'
                f'</header>'
            )
        body_html = "".join(_html_el(el, assets) for el in sl["elements"])
        ftr_html = (
            f'<footer class="sl-ftr">'
            f'<span>Adriti Maritime Suite &nbsp;&nbsp;&middot;&nbsp;&nbsp; Integrated Naval Architecture, Ship Hydrodynamics, Underwater Acoustics &amp; Virtual Sea Trials</span>'
            f'<strong>{idx:02d} / {total:02d}</strong>'
            f'</footer>'
        )
        sections.append(
            f'<section class="slide" id="slide-{idx}" data-index="{idx}" data-notes="{_esc(sl["notes"])}">'
            f'<div class="top-edge"><span class="te-ocean"></span><span class="te-navy"></span></div>'
            f'{hdr_html}{body_html}{ftr_html}</section>'
        )
        ov_cards.append(
            f'<button type="button" class="ov-item" onclick="goToSlide({idx})">'
            f'<div class="ov-meta"><span>{idx:02d}</span><em>{_esc(sl["eyebrow"])}</em></div>'
            f'<div class="ov-tit">{_esc(sl["title"])}</div>'
            f'</button>'
        )

    # Exact proportional CSS scale: 1.0 true pt == 1.6667 px on 1600x900 (960x540 pt)
    #   11.0 pt -> 18.33 px | 11.2 pt -> 18.67 px | 11.5 pt -> 19.17 px
    #   12.0 pt -> 20.00 px | 12.2 pt -> 20.33 px | 12.5 pt -> 20.83 px
    #   13.0 pt -> 21.67 px | 13.8 pt -> 23.00 px | 14.5 pt -> 24.17 px
    #   14.8 pt -> 24.67 px | 15.0 pt -> 25.00 px | 20.5 pt -> 34.17 px
    #   21.0 pt -> 35.00 px | 23.5 pt -> 39.17 px | 27.5 pt -> 45.83 px
    doc = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8" />\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        "<title>Adriti Maritime Suite — Indian Navy Executive Capability Presentation</title>\n"
        "<style>\n"
        ":root { --canvas:#F8FAFC; --white:#FFFFFF; --navy:#0B2545; --ocean:#0284C7; --teal:#0D9488; --brass:#B45309; --ink:#1E293B; --slate:#334155; --muted:#475569; --bdr:#E2E8F0; --scale:1; }\n"
        "* { box-sizing:border-box; margin:0; padding:0; }\n"
        "html, body { width:100%; height:100%; background:#E2E8F0; color:var(--navy); font-family:'Segoe UI', -apple-system, BlinkMacSystemFont, Arial, sans-serif; overflow:hidden; }\n"
        "body.export-mode { background:var(--canvas); }\n"
        ".bar { height:46px; background:#FFFFFF; border-bottom:1px solid #CBD5E1; display:flex; align-items:center; justify-content:space-between; padding:0 24px; z-index:40; position:relative; }\n"
        "body.export-mode .bar { display:none !important; }\n"
        ".bar-title { font-size:14px; font-weight:800; color:var(--navy); letter-spacing:0.03em; }\n"
        ".bar-nav { display:flex; align-items:center; gap:8px; }\n"
        ".btn { background:#F8FAFC; color:var(--navy); border:1px solid #CBD5E1; border-radius:6px; padding:5px 13px; font-size:13px; font-weight:700; cursor:pointer; }\n"
        ".btn:hover { background:#EFF6FF; border-color:var(--ocean); }\n"
        ".cnt { font-size:14px; font-weight:800; min-width:68px; text-align:center; }\n"
        ".vp { width:100%; height:calc(100% - 46px); display:flex; align-items:center; justify-content:center; overflow:hidden; position:relative; }\n"
        "body.export-mode .vp { width:1600px; height:900px; display:block; }\n"
        ".stage { width:1600px; height:900px; transform:scale(var(--scale)); transform-origin:center center; background:var(--canvas); box-shadow:0 18px 48px rgba(11,37,69,0.14); position:relative; }\n"
        "body.export-mode .stage { transform:none !important; box-shadow:none !important; }\n"
        "/* SLIDE CANVAS & CALIBRATED EXECUTIVE TYPOGRAPHY (11.0 pt .. 27.5 pt) */\n"
        ".slide { width:1600px; height:900px; background:var(--canvas); position:absolute; inset:0; display:none; overflow:hidden; }\n"
        ".slide.active { display:block; }\n"
        ".top-edge { position:absolute; left:0; top:0; width:1600px; height:4px; display:flex; }\n"
        ".te-ocean { width:320px; height:4px; background:var(--ocean); }\n"
        ".te-navy { flex:1; height:4px; background:var(--navy); }\n"
        ".sl-hdr { position:absolute; left:56px; top:14px; width:1488px; }\n"
        ".tag { font-size:18.33px; font-weight:800; letter-spacing:0.08em; text-transform:uppercase; line-height:1.15; }\n"
        ".sl-hdr h1 { font-size:39.17px; font-weight:800; color:var(--navy); letter-spacing:-0.015em; line-height:1.15; margin-top:2px; }\n"
        ".sl-hdr p { font-size:21.67px; color:var(--slate); font-weight:500; line-height:1.25; margin-top:3px; }\n"
        ".hdr-line { height:1px; background:var(--bdr); margin-top:7px; }\n"
        ".sl-ftr { position:absolute; left:56px; top:854px; width:1488px; height:38px; border-top:1px solid var(--bdr); display:flex; align-items:center; justify-content:space-between; font-size:18.33px; color:var(--muted); }\n"
        ".sl-ftr strong { color:var(--navy); font-size:19.17px; font-weight:800; }\n"
        ".el { position:absolute; }\n"
        ".card { position:absolute; background:var(--white); border:1px solid var(--bdr); border-radius:11px; box-shadow:0 2px 8px rgba(11,37,69,0.03); overflow:hidden; }\n"
        ".left-acc { position:absolute; left:0; width:4.5px; border-radius:0 3px 3px 0; }\n"
        ".top-acc { position:absolute; left:16px; right:16px; top:0; height:4px; border-radius:0 0 3px 3px; }\n"
        ".cov-title { font-size:45.83px; font-weight:800; color:var(--navy); letter-spacing:-0.02em; line-height:1.10; margin-top:6px; }\n"
        ".cov-sub { font-size:23.00px; font-weight:700; color:var(--ocean); line-height:1.26; margin-top:8px; }\n"
        ".cov-thesis { font-size:20.33px; color:var(--ink); line-height:1.34; margin-top:12px; }\n"
        ".cov-hcard { padding:13px 16px 13px 20px; display:flex; flex-direction:column; justify-content:flex-start; }\n"
        ".ch-val { font-size:34.17px; font-weight:800; color:var(--navy); letter-spacing:-0.015em; line-height:1.08; }\n"
        ".ch-sub { font-size:20.83px; font-weight:700; line-height:1.22; margin-top:4px; }\n"
        ".ch-div { height:1px; background:#F1F5F9; margin:8px 0; flex-shrink:0; }\n"
        ".ch-lbl { font-size:19.17px; color:var(--ink); line-height:1.28; }\n"
        ".cov-vis { display:flex; flex-direction:column; padding:16px 18px; }\n"
        ".vis-frame { flex:1; min-height:0; display:flex; align-items:center; justify-content:center; cursor:zoom-in; background:#FFFFFF; }\n"
        ".vis-frame img { max-width:100%; max-height:100%; width:auto; height:auto; object-fit:contain; display:block; }\n"
        ".cov-cap { height:48px; border-top:1px solid #F1F5F9; margin-top:10px; display:flex; align-items:center; justify-content:center; font-size:18.67px; font-style:italic; color:var(--muted); text-align:center; line-height:1.24; }\n"
        ".vs-card { display:flex; flex-direction:column; padding:12px 16px 0 16px; }\n"
        ".vs-bar { height:104px; border-top:1px solid var(--bdr); margin-top:8px; display:grid; align-items:center; flex-shrink:0; }\n"
        ".vs-stat { padding:0 12px; display:flex; flex-direction:column; justify-content:center; height:86px; }\n"
        ".vs-val { font-weight:800; letter-spacing:-0.015em; line-height:1.08; }\n"
        ".vs-lbl { font-size:18.67px; color:var(--slate); line-height:1.24; margin-top:4px; font-weight:500; }\n"
        ".cap-card { padding:12px 18px 12px 21px; display:flex; flex-direction:column; justify-content:flex-start; }\n"
        ".cap-tit { font-size:24.67px; font-weight:800; color:var(--navy); line-height:1.18; }\n"
        ".cap-bod { font-size:20.33px; color:var(--ink); line-height:1.28; margin-top:6px; }\n"
        ".flow-bar { background:#EFF6FF; border:1px solid #BFDBFE; border-left:5px solid var(--ocean); border-radius:11px; padding:9px 18px; display:flex; align-items:center; justify-content:space-between; gap:8px; }\n"
        ".flow-pill { flex:1; height:100%; background:#FFFFFF; border:1px solid #BFDBFE; border-radius:8px; padding:7px 14px; display:flex; flex-direction:column; justify-content:center; }\n"
        ".fp-tit { font-size:20.33px; font-weight:800; color:var(--navy); line-height:1.18; }\n"
        ".fp-sub { font-size:18.33px; color:var(--slate); line-height:1.22; margin-top:3px; }\n"
        ".flow-arr { width:28px; text-align:center; font-size:29.17px; font-weight:900; color:var(--ocean); flex-shrink:0; }\n"
        ".mod-card { padding:13px 18px; display:flex; flex-direction:column; }\n"
        ".mod-tit { font-size:24.67px; font-weight:800; color:var(--navy); line-height:1.18; margin-top:2px; }\n"
        ".mod-bod { font-size:20.00px; color:var(--ink); line-height:1.26; margin-top:6px; }\n"
        ".sev-bar { position:absolute; background:#EFF6FF; border:1px solid #BFDBFE; border-left:5px solid var(--ocean); border-radius:11px; padding:14px 24px; overflow:hidden; }\n"
        ".sev-txt { width:924px; }\n"
        ".sev-tit { font-size:25.00px; font-weight:800; color:var(--navy); line-height:1.18; }\n"
        ".sev-bod { font-size:20.00px; color:var(--ink); line-height:1.28; margin-top:6px; }\n"
        ".sev-pill { position:absolute; background:#FFFFFF; border:1px solid #BFDBFE; border-radius:9px; padding:12px 14px; display:flex; flex-direction:column; justify-content:center; }\n"
        ".sp-val { font-size:24.17px; font-weight:800; color:var(--ocean); line-height:1.16; }\n"
        ".sp-lbl { font-size:18.67px; color:var(--slate); line-height:1.24; margin-top:5px; }\n"
        ".stg-card { padding:13px 20px; display:flex; flex-direction:column; }\n"
        ".stg-num { font-size:18.33px; font-weight:800; letter-spacing:0.06em; text-transform:uppercase; }\n"
        ".stg-tit { font-size:24.67px; font-weight:800; color:var(--navy); line-height:1.18; margin-top:4px; }\n"
        ".stg-bod { font-size:20.00px; color:var(--ink); line-height:1.26; margin-top:7px; flex:1; }\n"
        ".stg-out { height:46px; border-top:1px solid var(--bdr); display:flex; align-items:center; font-size:18.67px; font-weight:700; line-height:1.2; }\n"
        ".fl-card { display:flex; flex-direction:column; padding:10px 18px 12px 18px; }\n"
        ".fl-img { height:116px; flex-shrink:0; display:flex; align-items:center; justify-content:center; cursor:zoom-in; border-bottom:1px solid var(--bdr); padding-bottom:6px; }\n"
        ".fl-img img { max-width:100%; max-height:100%; object-fit:contain; }\n"
        ".fl-txt { padding-top:8px; display:flex; flex-direction:column; }\n"
        ".fl-tit { font-size:24.67px; font-weight:800; color:var(--navy); line-height:1.18; }\n"
        ".fl-bod { font-size:20.00px; color:var(--ink); line-height:1.25; margin-top:5px; }\n"
        ".bs-card { padding:10px 22px; display:flex; flex-direction:column; justify-content:center; }\n"
        ".bs-top { display:flex; align-items:baseline; justify-content:space-between; gap:12px; }\n"
        ".bs-name { font-size:24.67px; font-weight:800; color:var(--navy); }\n"
        ".bs-pct { font-size:34.17px; font-weight:800; letter-spacing:-0.015em; }\n"
        ".bs-track { height:13px; flex-shrink:0; background:#F1F5F9; border-radius:7px; overflow:hidden; margin-top:6px; }\n"
        ".bs-fill { height:100%; border-radius:7px; }\n"
        ".bs-det { font-size:20.00px; color:var(--ink); margin-top:6px; line-height:1.25; }\n"
        ".lg-card { padding:14px 22px; display:flex; flex-direction:column; justify-content:flex-start; }\n"
        ".lg-met { font-size:35.00px; font-weight:800; line-height:1.10; }\n"
        ".lg-tit { font-size:25.00px; font-weight:800; color:var(--navy); margin-top:6px; line-height:1.18; }\n"
        ".lg-div { height:1px; background:var(--bdr); margin:9px 0; flex-shrink:0; }\n"
        ".qd-card { padding:14px 22px; display:flex; flex-direction:column; justify-content:flex-start; }\n"
        ".qd-tit { font-size:25.00px; font-weight:800; color:var(--navy); line-height:1.18; }\n"
        ".qd-met { font-size:20.83px; font-weight:700; margin-top:4px; line-height:1.20; }\n"
        ".dm-bar { background:#EFF6FF; border:1px solid #BFDBFE; border-left:5px solid var(--ocean); border-radius:11px; padding:12px 22px; display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:18px; align-items:start; overflow:hidden; }\n"
        ".dm-h { font-size:21.67px; font-weight:800; color:var(--ocean); line-height:1.20; }\n"
        ".dm-b { font-size:19.17px; color:var(--navy); line-height:1.26; margin-top:5px; }\n"
        ".drawer { position:fixed; inset:46px 0 0 0; background:rgba(248,250,252,0.98); z-index:60; display:none; overflow-y:auto; padding:28px 40px; border-top:1px solid #CBD5E1; }\n"
        ".drawer.open { display:block; }\n"
        ".ov-grid { display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:14px; max-width:1488px; margin:0 auto; }\n"
        ".ov-item { background:#FFFFFF; border:1px solid #E2E8F0; border-left:4px solid var(--ocean); border-radius:8px; padding:12px 16px; text-align:left; cursor:pointer; display:flex; flex-direction:column; gap:6px; }\n"
        ".ov-item:hover { background:#EFF6FF; }\n"
        ".ov-meta { display:flex; justify-content:space-between; gap:8px; font-size:12px; font-weight:800; color:var(--brass); }\n"
        ".ov-meta em { font-style:normal; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }\n"
        ".ov-tit { font-size:14px; font-weight:800; color:var(--navy); line-height:1.28; }\n"
        ".notes { position:fixed; left:32px; right:32px; bottom:16px; background:#FFFFFF; border:1px solid #CBD5E1; border-left:5px solid var(--ocean); border-radius:8px; box-shadow:0 12px 32px rgba(11,37,69,0.16); padding:12px 18px; z-index:55; display:none; font-size:15px; color:var(--ink); line-height:1.45; }\n"
        ".notes.open { display:block; }\n"
        ".lb { position:fixed; inset:0; background:rgba(248,250,252,0.97); z-index:80; display:none; flex-direction:column; align-items:center; justify-content:center; padding:24px; cursor:zoom-out; }\n"
        ".lb.open { display:flex; }\n"
        ".lb img { max-width:94vw; max-height:85vh; object-fit:contain; border:1px solid #CBD5E1; border-radius:8px; background:#FFFFFF; box-shadow:0 16px 48px rgba(11,37,69,0.14); }\n"
        ".lb-cap { margin-top:12px; font-size:16px; font-weight:700; color:var(--navy); }\n"
        "@media print {\n"
        "  @page { size: 1600px 900px; margin: 0; }\n"
        "  html, body { width:1600px; height:auto; overflow:visible !important; background:#F8FAFC !important; }\n"
        "  .bar, .drawer, .notes, .lb { display:none !important; }\n"
        "  .vp { width:1600px; height:auto; display:block; overflow:visible !important; }\n"
        "  .stage { width:1600px; height:auto; transform:none !important; box-shadow:none !important; }\n"
        "  .slide { position:relative !important; display:block !important; page-break-after:always; break-after:page; }\n"
        "}\n"
        "</style>\n</head>\n<body>\n"
        '<div class="bar">'
        '<div class="bar-title">ADRITI MARITIME SUITE &nbsp;&mdash;&nbsp; INDIAN NAVY CAPABILITY BRIEFING</div>'
        '<div class="bar-nav">'
        '<button type="button" class="btn" onclick="prevSlide()">&larr; Previous</button>'
        f'<span class="cnt" id="cnt">01 / {total:02d}</span>'
        '<button type="button" class="btn" onclick="nextSlide()">Next &rarr;</button>'
        f'<button type="button" class="btn" onclick="toggleDrawer()">{total}-Slide Overview</button>'
        '<button type="button" class="btn" onclick="toggleNotes()">Presenter Notes</button>'
        '<button type="button" class="btn" onclick="window.print()">Print / PDF</button>'
        "</div></div>\n"
        '<div class="vp"><div class="stage">\n'
        + "\n".join(sections)
        + "\n</div></div>\n"
        '<div class="drawer" id="drawer"><div class="ov-grid">'
        + "".join(ov_cards)
        + "</div></div>\n"
        '<div class="notes" id="notes"></div>\n"'.rstrip('"')
        + '<div class="lb" id="lb" onclick="closeLb()"><img id="lb-img" src="" alt="Zoomed Visual" /><div class="lb-cap" id="lb-cap"></div></div>\n'
        "<script>\n"
        "(function(){\n"
        f"  var total = {total};\n"
        "  var cur = 1;\n"
        "  var qs = new URLSearchParams(window.location.search);\n"
        "  var ex = parseInt(qs.get('export_slide') || '0', 10);\n"
        "  if (ex > 0 && ex < (total + 1)) {\n"
        "    document.body.classList.add('export-mode');\n"
        "    cur = ex;\n"
        "  }\n"
        "  function fit() {\n"
        "    if (document.body.classList.contains('export-mode')) {\n"
        "      document.documentElement.style.setProperty('--scale', '1');\n"
        "      return;\n"
        "    }\n"
        "    var sc = Math.min((window.innerWidth - 32) / 1600, (window.innerHeight - 68) / 900);\n"
        "    document.documentElement.style.setProperty('--scale', String(Math.max(0.2, sc)));\n"
        "  }\n"
        "  window.goToSlide = function(n) {\n"
        "    cur = Math.max(1, Math.min(total, n));\n"
        "    var list = document.querySelectorAll('.slide');\n"
        "    for (var i = 0; i < list.length; i++) {\n"
        "      list[i].classList.toggle('active', (i + 1) === cur);\n"
        "    }\n"
        "    var c = document.getElementById('cnt');\n"
        "    if (c) c.textContent = (cur < 10 ? '0' + cur : String(cur)) + ' / ' + total;\n"
        "    var act = document.getElementById('slide-' + cur);\n"
        "    var nb = document.getElementById('notes');\n"
        "    if (nb && act) nb.textContent = act.getAttribute('data-notes') || '';\n"
        "    var dr = document.getElementById('drawer');\n"
        "    if (dr) dr.classList.remove('open');\n"
        "  };\n"
        "  window.nextSlide = function() { window.goToSlide(cur + 1); };\n"
        "  window.prevSlide = function() { window.goToSlide(cur - 1); };\n"
        "  window.toggleDrawer = function() { document.getElementById('drawer').classList.toggle('open'); };\n"
        "  window.toggleNotes = function() { document.getElementById('notes').classList.toggle('open'); };\n"
        "  window.closeLb = function() { document.getElementById('lb').classList.remove('open'); };\n"
        "  var boxes = document.querySelectorAll('.vis-frame, .fl-img');\n"
        "  for (var j = 0; j < boxes.length; j++) {\n"
        "    boxes[j].addEventListener('click', function() {\n"
        "      document.getElementById('lb-img').src = this.getAttribute('data-zoom-src');\n"
        "      document.getElementById('lb-cap').textContent = this.getAttribute('data-zoom-cap') || '';\n"
        "      document.getElementById('lb').classList.add('open');\n"
        "    });\n"
        "  }\n"
        "  window.addEventListener('keydown', function(e) {\n"
        "    if (e.key === 'Escape') { window.closeLb(); document.getElementById('drawer').classList.remove('open'); return; }\n"
        "    if (e.key === 'ArrowRight' || e.key === 'PageDown' || e.key === ' ') { e.preventDefault(); window.nextSlide(); }\n"
        "    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') { e.preventDefault(); window.prevSlide(); }\n"
        "    else if (e.key === 'Home') { e.preventDefault(); window.goToSlide(1); }\n"
        "    else if (e.key === 'End') { e.preventDefault(); window.goToSlide(total); }\n"
        "    else if (e.key === 'g' || e.key === 'G') { window.toggleDrawer(); }\n"
        "    else if (e.key === 'n' || e.key === 'N') { window.toggleNotes(); }\n"
        "  });\n"
        "  window.addEventListener('resize', fit);\n"
        "  fit();\n"
        "  window.goToSlide(cur);\n"
        "})();\n"
        "</script>\n</body>\n</html>\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")


# ---------------------------------------------------------------------------
# Headless Browser 1600x900 PNG Slide Renderer (slide_01.png .. slide_20.png)
# ---------------------------------------------------------------------------
def render_slides_png(
    html_path: Path,
    slides_png_dir: Path,
    total_slides: int = 20,
    assets: dict[str, dict[str, Any]] | None = None,
) -> list[Path]:
    browsers = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    browser = next((p for p in browsers if p.exists()), None)
    if browser is None:
        raise RuntimeError("No Chromium browser found to render slide PNGs")
    slides_png_dir.mkdir(parents=True, exist_ok=True)
    for old_png in slides_png_dir.glob("slide_*.png"):
        old_png.unlink()

    render_html = html_path
    temp_html: Path | None = None
    if assets:
        doc = html_path.read_text(encoding="utf-8")
        for item in assets.values():
            if item.get("is_gif") and item.get("pdf_data_uri"):
                doc = doc.replace(item["data_uri"], item["pdf_data_uri"])
        temp_dir = html_path.parent / "_pdf_keyframes"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_html = temp_dir / "_static_slide_render.html"
        temp_html.write_text(doc, encoding="utf-8")
        render_html = temp_html

    base_uri = render_html.resolve().as_uri()

    def _shot(slide_no: int) -> Path:
        out_png = slides_png_dir / f"slide_{slide_no:02d}.png"
        subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                "--window-size=1600,900",
                f"--screenshot={out_png}",
                f"{base_uri}?export_slide={slide_no}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with Image.open(out_png) as im:
            if im.size != (1600, 900):
                im.resize((1600, 900), Image.Resampling.LANCZOS).save(out_png)
        return out_png

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            return sorted(pool.map(_shot, range(1, total_slides + 1)))
    finally:
        if temp_html and temp_html.exists():
            temp_html.unlink()


# ---------------------------------------------------------------------------
# 20-Slide Rich-Information, Calibrated-Typography Naval Engineering Storyboard
# ---------------------------------------------------------------------------
def build_all_slides() -> list[dict[str, Any]]:
    slides: list[dict[str, Any]] = []

    # 01 — Cover: Adriti Maritime Suite
    slides.append(
        {
            "no": 1,
            "is_cover": True,
            "eyebrow": "INDIAN NAVY EXECUTIVE CAPABILITY BRIEFING",
            "title": "Adriti Maritime Suite",
            "subtitle": "Integrated Naval Architecture, Ship Hydrodynamics, Underwater Acoustics & Virtual Sea-Trial Platform",
            "elements": [
                cover_layout(
                    56,
                    36,
                    1488,
                    806,
                    tag="INDIAN NAVY EXECUTIVE CAPABILITY BRIEFING",
                    title="Adriti Maritime Suite",
                    subtitle="Integrated Naval Architecture, Ship Hydrodynamics, Underwater Acoustics & Virtual Sea-Trial Platform",
                    thesis=(
                        "A unified, physics-driven maritime engineering environment connecting 3D hull geometry healing, "
                        "large-angle storm roll stability, full-scale 1:1 two-phase virtual towing trials, 360-degree stern "
                        "wake mapping, 29-band underwater acoustics, surface and submarine propulsor synthesis, whole-ship "
                        "powering, 6-DOF tactical maneuvering, and foundry-ready 5-axis STEP AP242 solids in one continuous model."
                    ),
                    highlights=[
                        (
                            "7 Disciplines",
                            "Connected Naval Backbone",
                            "Unites 3D hull hydrostatics, intact roll GZ, 1:1 resistance, stern wake, acoustics, 3D rotors, powering, and 6-DOF trials on one ship model.",
                            "ocean",
                        ),
                        (
                            "96.8%–99.65%",
                            "Four Physical Towing Basins",
                            "Blind first-principles validation parity against published UTokyo, MARIN Kort 19A, US Navy DTNSRDC, and SVA Potsdam carriage and tunnel trials.",
                            "teal",
                        ),
                        (
                            "23.7 kn Quiet",
                            "Silent ASW & Pumpjet Stealth",
                            "Delays cavitation inception to 23.7 knots (+10.2 to +16.8 dB margin below DNV SILENT-E) across surface CPPs and shrouded submarine pumpjets.",
                            "brass",
                        ),
                        (
                            "+20.45% Gain",
                            "Efficiency & +33.4% Loiter",
                            "Wake-adapted 3D blade synthesis backed by 3.16x 100M-cycle seawater fatigue safety, locked 108.38 RPM trial match, and patrol combinator laws.",
                            "emerald",
                        ),
                    ],
                    img_key="cover_3d",
                    caption="142.0 m Guided-Missile Surface Combatant (8,646.4 t Displacement, 6.15 m Draft) — Full-Scale 20.0-Knot Kelvin Wave Field & Bow Sonar Dome",
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Welcome officers to Adriti Maritime Suite—an integrated naval architecture, ship "
                "hydrodynamics, underwater acoustics, propulsor, and virtual sea-trial platform uniting all seven warship "
                "design disciplines on one live 3D engineering model."
            ),
        }
    )

    # 02 — Complete Maritime Suite: Seven Connected Naval Disciplines
    slides.append(
        {
            "no": 2,
            "eyebrow": "COMPLETE MARITIME SUITE ARCHITECTURE",
            "tag_tone": "ocean",
            "title": "Seven Connected Naval Engineering Disciplines",
            "subtitle": "Every Hydrodynamic, Acoustic, Structural & Maneuvering Discipline Operates on One Shared 3D Ship Model",
            "elements": [
                seven_disciplines_grid(
                    56,
                    126,
                    1488,
                    716,
                    six_cards=[
                        {
                            "title": "01 · 3D Hull & Roll Stability",
                            "body": (
                                "Imports STEP, IGES, STL, OBJ, and offsets; seals transoms and bow sonar domes; computes "
                                "multi-draft 3D hydrostatics, IMO MSC.267(85) 0°–80° GZ righting, and appendage drag."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "02 · 1:1 Virtual Towing Tank",
                            "body": (
                                "Runs instant Holtrop-transom sweeps and automated Ansys Fluent two-phase VOF air-seawater "
                                "CFD at 1:1 ship scale, resolving Kelvin wave elevation, trim, and harbor squat."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "03 · 360° Stern Wake Mapping",
                            "body": (
                                "Extracts 3D aft streamlines and axial, radial, and tangential velocity shadows behind skegs "
                                "and twin V-brackets, decomposing concentric rings into Fourier harmonics."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "04 · Underwater Acoustics",
                            "body": (
                                "Sizes rotors simultaneously for flank sprint and silent ASW patrol, delaying cavitation "
                                "inception to 23.7 knots across 29 one-third-octave URN bands (10 Hz–10 kHz)."
                            ),
                            "accent": "brass",
                        },
                        {
                            "title": "05 · Propulsors & Blade Fatigue",
                            "body": (
                                "Screens 10 families (open FPP, bolted naval CPP, PBCF, Kort 19A/37, Oosterveld 33 submarine "
                                "pumpjets), lofts 7 radial NURBS curves, and solves Tet10 3D solid fatigue."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "06 · Whole-Ship Powering",
                            "body": (
                                "Couples hull drag, thrust deduction, and effective wake in a two-pass self-propulsion loop, "
                                "locking sea-trial RPM, engine sea margins, and multi-mode CPP combinators."
                            ),
                            "accent": "emerald",
                        },
                    ],
                    seventh_title="07 · Coupled 6-DOF Maneuvering, Crash-Stop, Rough-Sea Seakeeping & Foundry CAD",
                    seventh_body=(
                        "Integrates solved hull inertia, bilge-keel damping, twin rudders, and 4-quadrant CPP thrust to certify "
                        "IMO MSC.137(76) turning circles, roll bank, zig-zags, 46.9 s crash-stops, and 360° STANAG 4154 rough-sea "
                        "envelopes—exporting Python/Simulink twins and 5-axis STEP AP242 solids."
                    ),
                    seventh_pills=[
                        ("Unified Live Data", "Geometry, mass, GM, drag & wake flow directly across stages"),
                        ("Dual-Tier Solvers", "Built-in rapid physics paired with automated Ansys Fluent"),
                    ],
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Walk through the seven connected naval disciplines. Emphasize that propulsion synthesis "
                "is embedded inside a complete whole-ship hydrodynamic, acoustic, structural, powering, and 6-DOF sea-trial suite."
            ),
        }
    )

    # 03 — End-to-End Flow Across the Suite (Spacious 2x3 wide cards with Inputs -> Solvers -> Downstream Handoff)
    slides.append(
        {
            "no": 3,
            "eyebrow": "CONTINUOUS SIX-STAGE DIGITAL WORKFLOW",
            "title": "End-to-End Engineering Flow Across the Suite",
            "subtitle": "Causal Stage-by-Stage Progression From Raw 3D Hull Geometry to Certified Virtual Sea Trials & Foundry CAD",
            "elements": [
                six_stage_grid(
                    56,
                    126,
                    1488,
                    716,
                    stages=[
                        {
                            "stage": "STAGE 01 · HULL & STABILITY",
                            "title": "3D Geometry, Hydrostatics & GZ",
                            "body": (
                                "Inputs 3D CAD or offsets and drafts. Seals hull and bow-dome surfaces, integrates "
                                "3D panels, solves 0°–80° IMO GZ righting, and itemizes appendage drag."
                            ),
                            "output": "Healed hull, 8,646.4 t & 2.00 m GM",
                            "accent": "ocean",
                        },
                        {
                            "stage": "STAGE 02 · RESISTANCE & WAKE",
                            "title": "1:1 Virtual Tow-Tank & Stern Wake",
                            "body": (
                                "Inputs healed hull, appendages, and speeds. Runs Holtrop sweeps and 1:1 VOF "
                                "Kelvin-prism CFD for skin/wave drag, bow crest, squat, and 360° wake."
                            ),
                            "output": "541.6 kN drag & 360° Fourier wake",
                            "accent": "teal",
                        },
                        {
                            "stage": "STAGE 03 · PROPULSOR & STEALTH",
                            "title": "Acoustics, 3D Rotor & Solid Stress",
                            "body": (
                                "Inputs thrust, immersion, and 360° wake. Screens 10 rotor/pumpjet families, optimizes 7 "
                                "B-spline curves via 3D BEM, predicts 29-band URN, and solves Tet10 FEM."
                            ),
                            "output": "3D NURBS rotor, KT/KQ & 23.7 kn CIS",
                            "accent": "brass",
                        },
                        {
                            "stage": "STAGE 04 · SELF-PROPULSION",
                            "title": "Two-Pass Powering & Combinator",
                            "body": (
                                "Inputs drag curve, rotor maps, and engine limits. Solves two-pass thrust deduction, "
                                "effective wake, trial RPM, 15% sea margin, and CPP combinator laws."
                            ),
                            "output": "108.38 RPM & 4-quadrant thrust",
                            "accent": "emerald",
                        },
                        {
                            "stage": "STAGE 05 · 6-DOF DYNAMICS",
                            "title": "Maneuvering, Crash-Stop & Sea Fit",
                            "body": (
                                "Inputs inertia, 2.00 m GM, bilge keels, rudders, and CPP thrust. Integrates 6-DOF "
                                "turns, roll bank, zig-zags, astern stopping, and 360° STANAG 4154 seakeeping."
                            ),
                            "output": "Sea-trial compliance & 6-DOF twins",
                            "accent": "ocean",
                        },
                        {
                            "stage": "STAGE 06 · AUDIT & FOUNDRY",
                            "title": "5-Gate Verification & 5-Axis STEP",
                            "body": (
                                "Inputs SHA-256 linked stage data. Runs a read-only five-gate audit and publishes "
                                "four HTML/PDF monographs, STEP AP242 solids, and Class S CMM tables."
                            ),
                            "output": "4 monographs, STEP AP242 & CMM",
                            "accent": "navy",
                        },
                    ],
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Walk through the six workspace stages in causal order, highlighting what each stage "
                "accepts, what physics solvers run, and which verified physical quantities flow automatically downstream."
            ),
        }
    )

    # 04 — Interactive 3D Workspace, Progressive Complexity & Cryptographic Provenance
    slides.append(
        {
            "no": 4,
            "eyebrow": "INTERACTIVE ENGINEERING ENVIRONMENT",
            "tag_tone": "ocean",
            "title": "3D Engineering Workspace, Role Depth & Provenance",
            "subtitle": "Pairs Live 3D Physical Inspection With Progressive Role Modes, Dual Scale Regimes & SHA-256 Lineage",
            "elements": [
                visual_showcase_card(
                    56,
                    126,
                    728,
                    598,
                    img_key="workspace_3d",
                    stats=[
                        ("3 Role Modes", "Guided, Standard & Expert depth across one shared project file", "ocean"),
                        ("1:1 & Model", "Seamless switching between 1:24.8 basin & 1:1 full-scale ship", "teal"),
                    ],
                ),
                capability_stack(
                    816,
                    126,
                    728,
                    598,
                    cards=[
                        {
                            "title": "Three-Pane 3D & Quantitative Engineering Studio",
                            "body": (
                                "Synchronizes parametric stage controls on the left with an interactive 3D engineering viewport "
                                "(waterline planes, Kelvin prism cutaways, aft streamlines, CPP blade-pitch slew, and von Mises "
                                "stress contours) and live quantitative engineering curves on the right."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "Progressive Role Modes & Dual Scale Regimes",
                            "body": (
                                "Adapts cleanly between Guided mode for rapid Naval Staff Requirement feasibility studies, "
                                "Standard mode for naval architecture teams, and Expert mode exposing all 7 radial blade curves, "
                                "mesh inflation controls, and 1:24.8 towing-carriage vs. 1:1 full-scale ship regimes."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "Unattended Auto-Design & SHA-256 Data Lineage",
                            "body": (
                                "Executes one-pass concept synthesis from raw hull CAD to 6-DOF trials automatically, while "
                                "recording cryptographic SHA-256 hashes between stages so any hull or speed revision immediately "
                                "flags dependent downstream stages and preserves portable project archives."
                            ),
                            "accent": "brass",
                        },
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("3D Ship CAD & Mission Envelope", "Loads hull geometry, displacement draft, patrol/sprint speeds & scale regime"),
                        ("Interactive or One-Pass Synthesis", "Solves multi-stage physics while tracking SHA-256 input-to-output lineage"),
                        ("Synchronized 3D Views & Archives", "Updates 3D solids, engineering curves, digital twins & portable setup bundles"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Show how naval officers and specialists share the exact same project file across Guided, "
                "Standard, and Expert depth modes, switching effortlessly between 1:24.8 model-basin scale and 1:1 full-scale seawater."
            ),
        }
    )

    # 05 — Multi-Platform Naval Fleet Versatility (2x3 Pure 3D Cutouts)
    slides.append(
        {
            "no": 5,
            "eyebrow": "MULTI-PLATFORM NAVAL FLEET COVERAGE",
            "title": "Engineered Across Surface, Subsurface & Base Fleets",
            "subtitle": "Purpose-Built Hydrodynamic, Acoustic & Propulsor Architectures for Six Core Indian Navy Platform Classes",
            "elements": [
                fleet_platform_grid(
                    56,
                    126,
                    1488,
                    716,
                    platforms=[
                        {
                            "img_key": "fleet_01",
                            "title": "Destroyers & Frigates (142 m)",
                            "body": (
                                "Twin-shaft surface combatants (6,000–10,000 t) with bow sonar domes, twin V-brackets, and "
                                "twin rudders—optimized for 20 kn silent ASW patrol and 30 kn flank sprint using 5-blade naval CPPs."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "img_key": "fleet_02",
                            "title": "ASW Corvettes & Patrol Vessels",
                            "body": (
                                "Littoral ASW corvettes and offshore patrol ships utilizing high-skew controllable-pitch rotors "
                                "and multi-mode combinators for +33.4% loiter fuel endurance and 87.5% Sea State 5–6 operability."
                            ),
                            "accent": "teal",
                        },
                        {
                            "img_key": "fleet_03",
                            "title": "Fast Attack Craft (35–45 kn)",
                            "body": (
                                "High-Froude semi-displacement interceptors with dry-transom stern release, wide-chord high-EAR "
                                "5-blade rotors for high-speed cavitation resistance, and crisp high-speed tactical turn recovery."
                            ),
                            "accent": "brass",
                        },
                        {
                            "img_key": "fleet_04",
                            "title": "Submarines & Autonomous UUVs",
                            "body": (
                                "Submerged axisymmetric bodies propelled by decelerating Oosterveld 33 shrouded pumpjets pairing "
                                "a 7-blade bronze rotor with a 9-vane swirl-cancelling titanium stator to delay tip-vortex noise."
                            ),
                            "accent": "navy",
                        },
                        {
                            "img_key": "fleet_05",
                            "title": "Auxiliaries & Survey Ships",
                            "body": (
                                "Fleet tankers, replenishment ships, and hydrographic survey vessels integrating wake-adapted "
                                "rotors with Propeller Boss Cap Fins (PBCF) to recover hub-vortex losses and meet DNV SILENT-E."
                            ),
                            "accent": "emerald",
                        },
                        {
                            "img_key": "fleet_06",
                            "title": "Naval Dockyard Tugs (65–95 t)",
                            "body": (
                                "High-thrust harbor and salvage tugs pairing wide-tip Kaplan rotors inside accelerating MARIN "
                                "Kort 19A ahead nozzles or symmetric Kort 37 astern nozzles for maximum bollard pull."
                            ),
                            "accent": "ocean",
                        },
                    ],
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Highlight how Adriti Maritime Suite covers the full Indian Navy fleet spectrum—from 142 m "
                "destroyers and ASW corvettes to 45-knot fast attack craft, submarine pumpjets, survey vessels, and Kort-nozzle tugs."
            ),
        }
    )

    # 06 — Benchmark Accuracy Across Four Physical Towing Basins
    slides.append(
        {
            "no": 6,
            "eyebrow": "INTERNATIONAL EXPERIMENTAL VALIDATION",
            "tag_tone": "ocean",
            "title": "Benchmark Accuracy Across Four Physical Basins",
            "subtitle": "96.8% to 99.65% Blind First-Principles Agreement Against Published Japanese, Dutch, US Navy & German Trials",
            "elements": [
                basin_parity_bars(
                    56,
                    126,
                    846,
                    716,
                    basins=[
                        {
                            "name": "University of Tokyo Towing Basin (Wigley Hull)",
                            "match_label": "99.65%",
                            "pct": 99.65,
                            "detail": (
                                "Two-phase VOF free-surface hull drag and longitudinal waterline wave-elevation profile "
                                "verified within 0.35% of published carriage wave-cut measurements."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "name": "MARIN Shrouded Thruster Basin (Ka 4-70 + Kort 19A)",
                            "match_label": "99.58%",
                            "pct": 99.58,
                            "detail": (
                                "Accelerating Kort 19A nozzle and wide-tip Kaplan 4-blade rotor open-water thrust and "
                                "torque split verified within 0.42% across bollard and transit advance ratios."
                            ),
                            "accent": "teal",
                        },
                        {
                            "name": "US Navy DTNSRDC Basin (DTMB 5415 & Rotor 4119)",
                            "match_label": "98.60%",
                            "pct": 98.60,
                            "detail": (
                                "3D Surface-Panel BEM blade pressure, thrust, and torque within 1.40% of DTNSRDC tunnel "
                                "data, paired with 142.0 m DTMB 5415 resistance and wave-profile carriage parity."
                            ),
                            "accent": "navy",
                        },
                        {
                            "name": "SVA Potsdam Cavitation Tunnel (VP1304 5-Blade CPP)",
                            "match_label": "96.80%",
                            "pct": 96.80,
                            "detail": (
                                "High-skew 5-blade controllable-pitch naval rotor thrust, torque, and open-water efficiency "
                                "verified across multi-speed design and off-design advance ratios."
                            ),
                            "accent": "emerald",
                        },
                    ],
                ),
                two_large_cards(
                    930,
                    126,
                    614,
                    716,
                    cards=[
                        {
                            "metric": "Zero Curve Tuning",
                            "title": "Blind First-Principles Physics Verification",
                            "body": (
                                "Every validation benchmark executes directly from raw 3D hull and blade geometry using "
                                "standard ITTC-1978 seawater properties without empirical case-specific multipliers. This "
                                "gives naval architects high confidence when evaluating clean-sheet indigenous hull forms, "
                                "bow sonar domes, and non-standard propulsor or pumpjet configurations before tank testing."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "metric": "0.28% Grid GCI",
                            "title": "Pre-Solved 142.0 m DTMB 5415 Reference",
                            "body": (
                                "Ships with the complete pre-solved 142.0 m (8,646.4 t) US Navy DTMB 5415 combatant "
                                "reference project—verified to 0.28% Richardson three-grid Grid Convergence Index (GCI) "
                                "across coarse, medium, and fine prism meshes—plus an automated validation suite runnable "
                                "on any naval workstation."
                            ),
                            "accent": "emerald",
                        },
                    ],
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Review the four international towing-basin and cavitation-tunnel benchmarks (99.65% UTokyo, "
                "99.58% MARIN Kort 19A, 98.60% US Navy DTNSRDC, and 96.80% SVA Potsdam VP1304 5-blade CPP) plus 0.28% 3-grid GCI."
            ),
        }
    )

    # 07 — Hull: 3D CAD Healing, Sonar-Dome Geometry & Multi-Draft Hydrostatics (PURE GIF #1!)
    slides.append(
        {
            "no": 7,
            "eyebrow": "STAGE 1 · HULL ARCHITECTURE & HYDROSTATICS",
            "title": "3D Hull CAD Healing & Multi-Draft Hydrostatics",
            "subtitle": "Ingests Raw Warship CAD, Seals Bow Sonar Domes & Certifies Full-Scale Seawater Displacement in Seconds",
            "elements": [
                visual_showcase_card(
                    56,
                    126,
                    728,
                    598,
                    img_key="gif_01_hull",
                    stats=[
                        ("8,646.4 t", "Seawater displacement at 6.15 m draft", "navy"),
                        ("142.0 m", "Waterline length & 19.06 m beam", "ocean"),
                        ("2,885 m2", "Healed hull & sonar-dome wetted area", "teal"),
                    ],
                ),
                capability_stack(
                    816,
                    126,
                    728,
                    598,
                    cards=[
                        {
                            "title": "Multi-Format 3D Ship CAD Ingestion & Watertight Healing",
                            "body": (
                                "Imports STEP, IGES, STL, OBJ, and traditional table-of-offsets stations directly. Repairs "
                                "surface gaps, stitches complex bow sonar-dome-to-keel fillets, seals open deck and transom "
                                "boundaries, and verifies closed manifold normals for immediate hydrodynamic meshing."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "Closed-Surface 3D Multi-Draft Panel Hydrostatics",
                            "body": (
                                "Integrates exact 3D submerged surface panels across lightship, patrol, and full-load "
                                "combatant drafts—computing displaced volume, longitudinal centers of buoyancy and flotation, "
                                "waterplane inertia, tonnes-per-centimeter immersion, and longitudinal Bonjean curves."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "Certified 142.0 m Combatant Form Particulars",
                            "body": (
                                "Certifies the 142.0 m DTMB 5415 combatant at 6.15 m design draft: 8,646.4 tonnes seawater "
                                "displacement (1,025 kg/m3), 2,885 m2 bare wetted area, 0.507 block coefficient, 0.618 "
                                "prismatic coefficient, and longitudinal buoyancy center for zero-trim equilibrium."
                            ),
                            "accent": "brass",
                        },
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("Raw 3D Warship CAD or Offsets", "Ingests STEP, IGES, STL, OBJ or station tables with bow sonar dome"),
                        ("Manifold Healing & 3D Panel Integration", "Seals watertight surfaces and integrates multi-draft submerged volume"),
                        ("Certified Hydrostatic & Mass Baseline", "Locks 8,646.4 t displacement, centers & form coefficients for all stages"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Demonstrate Stage 1 (Hull): ingest raw 3D warship CAD, verify watertight closure over the "
                "bow sonar dome, and review exact multi-draft displacement (8,646.4 t) and form coefficients."
            ),
        }
    )

    # 08 — Hull: Naval Appendage Integration & Large-Angle Roll Stability (PURE PLOT!)
    slides.append(
        {
            "no": 8,
            "eyebrow": "STAGE 1 · APPENDAGE INTEGRATION & INTACT STABILITY",
            "tag_tone": "ocean",
            "title": "Naval Appendages & Large-Angle Roll Stability",
            "subtitle": "Itemizes Struts, Shafts, Bilge Keels & Twin Rudders While Proving IMO MSC.267(85) 0°–80° Righting Reserve",
            "elements": [
                capability_stack(
                    56,
                    126,
                    728,
                    598,
                    cards=[
                        {
                            "title": "0° to 80° Large-Angle Intact Roll Righting (GZ)",
                            "body": (
                                "Evaluates finite-angle hydrostatic righting levers from 0° to 80° heel with free-trim "
                                "re-equilibration against IMO MSC.267(85) criteria—certifying 2.00 m initial transverse GM, "
                                "1.41 m peak righting lever at 50.4° heel (deck edge at 34.8°), and positive reserve past 80°."
                            ),
                            "accent": "emerald",
                        },
                        {
                            "title": "Itemized Naval Appendage Wetted-Area & Drag Ledger",
                            "body": (
                                "Models full combatant appendages totaling 133.7 m2 wetted surface and +20.5 kN drag at "
                                "20.0 knots (+3.9% over 521.1 kN bare hull): exposed twin shafts and V-brackets (+8.9 kN), "
                                "twin spade rudders (+6.4 kN), and midship bilge keels (+5.2 kN)."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "Direct Coupling Into Turn-Bank & Rough-Sea Roll Damping",
                            "body": (
                                "Propagates transverse GM, roll radius of gyration, 1.85x bilge-keel viscous vortex damping, "
                                "and twin-rudder lateral lift derivatives directly into Stage 5 maneuvering and seakeeping—ensuring "
                                "automatic physical continuity across hydrostatics, stability, and 6-DOF sea-trial analyses."
                            ),
                            "accent": "teal",
                        },
                    ],
                ),
                visual_showcase_card(
                    816,
                    126,
                    728,
                    598,
                    img_key="plot_gz",
                    stats=[
                        ("2.00 m GM", "Initial transverse roll stiffness at 6.15 m draft", "emerald"),
                        ("1.41 m @ 50.4°", "Peak storm righting lever (+20.5 kN appendages)", "ocean"),
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("Appended Warship & Vertical KG", "Defines twin shafts, V-brackets, rudders, bilge keels & vertical CG"),
                        ("0°–80° Righting & Appendage Audit", "Solves free-trim GZ curve against IMO limits and itemizes appendage drag"),
                        ("Certified Storm Reserve & Roll Damping", "Feeds 2.00 m GM, +20.5 kN drag & 1.85x bilge-keel damping downstream"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Highlight how Stage 1 couples large-angle IMO MSC.267(85) storm roll stability (2.00 m GM, "
                "1.41 m peak GZ at 50.4 degrees) with itemized twin-shaft combatant appendage drag (+20.5 kN at 20 knots)."
            ),
        }
    )

    # 09 — Resistance: Full-Scale 1:1 Two-Phase Virtual Towing Tank (PURE GIF #2!)
    slides.append(
        {
            "no": 9,
            "eyebrow": "STAGE 2 · FULL-SCALE 1:1 VIRTUAL TOWING TANK",
            "title": "Full-Scale 1:1 Two-Phase Virtual Towing Tank",
            "subtitle": "Automated Kelvin-Wedge Prism Meshing & Air-Seawater Viscous Resistance Across Loiter, Patrol & Sprint",
            "elements": [
                visual_showcase_card(
                    56,
                    126,
                    728,
                    598,
                    img_key="gif_02_towtank",
                    stats=[
                        ("541.6 kN", "Appended 20.0 kn drag (5.57 MW towing power)", "navy"),
                        ("48% / 52%", "Viscous skin-friction vs. Kelvin wave-making split", "teal"),
                    ],
                ),
                capability_stack(
                    816,
                    126,
                    728,
                    598,
                    cards=[
                        {
                            "title": "Direct 1:1 Ship-Scale Air-and-Seawater VOF Physics",
                            "body": (
                                "Solves coupled two-phase Volume-of-Fluid (VOF) air-and-seawater RANS flow with Shear-Stress "
                                "Transport turbulence directly at 1:1 ship Reynolds number (1.35 billion at 20 kn)—eliminating "
                                "Froude-to-Reynolds scale-extrapolation uncertainty on sonar domes and transom sterns."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "Automated Kelvin-Wedge & Boundary-Layer Prism Meshing",
                            "body": (
                                "Generates wall-resolved hull boundary-layer prism inflation layers, high-density calm-water "
                                "free-surface slabs, and 19.5-degree Kelvin-cusp volumetric wake refinement zones automatically "
                                "from healed hull CAD without manual meshing scripts."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "Dual-Tier 8-to-30 Knot Loiter-to-Sprint Resistance Sweeps",
                            "body": (
                                "Pairs sub-second Holtrop-Mennen + dry-transom parametric sweeps across 8–30 knots with "
                                "automated Ansys Fluent VOF verification—certifying 521.1 kN bare-hull drag + 20.5 kN appendage "
                                "drag = 541.6 kN total resistance (5.57 MW EHP) at 20.0 knots."
                            ),
                            "accent": "brass",
                        },
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("142 m Ship in Seawater & Air", "Configures 8–30 kn speed sweep, seawater state & automated Kelvin prism mesh"),
                        ("Two-Phase VOF & Empirical Cross-Check", "Simulates turbulent skin friction (48%) and radiating Kelvin wave drag (52%)"),
                        ("Certified Drag & Effective Power Curve", "Delivers 541.6 kN drag & 5.57 MW EHP at 20 kn into self-propulsion"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: In Stage 2 (Resistance), show the 142.0 m combatant advancing at 20.0 knots through the "
                "full-scale two-phase virtual towing tank, certifying 541.6 kN appended drag and 5.57 MW effective towing power."
            ),
        }
    )

    # 10 — Resistance: Waterline Wave Profile, Running Trim & Harbor Squat (PURE PLOT!)
    slides.append(
        {
            "no": 10,
            "eyebrow": "STAGE 2 · WAVE SIGNATURE & HARBOR CLEARANCE",
            "tag_tone": "ocean",
            "title": "Waterline Wave Profile, Trim & Harbor Squat",
            "subtitle": "Verifies Continuous Bow Sonar-Dome Submergence (+3.09 m Crest) & Dredged-Channel Sinkage Underway",
            "elements": [
                capability_stack(
                    56,
                    126,
                    728,
                    598,
                    cards=[
                        {
                            "title": "Longitudinal Hull Wave-Cut & Bow Sonar-Dome Submergence",
                            "body": (
                                "Extracts the exact free-surface wave elevation profile along the hull from bow (-71 m) to "
                                "transom (+71 m). Confirms a +3.09 m bow wave crest and clean midship trough at 20.0 knots, "
                                "keeping the bow sonar dome continuously submerged free of air-entrainment bubbles."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "Deep-Ocean & Restricted-Channel Underway Squat",
                            "body": (
                                "Computes speed-dependent hydrodynamic sinkage and dynamic running trim from 8 to 29.7 knots "
                                "across deep ocean and shallow dredged naval harbor channels—predicting 0.23 m squat at 20.0 kn "
                                "patrol and 0.46 m maximum sinkage at 29.7 kn flank sprint."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "Prohaska Form-Factor & Dry-Transom Release Diagnostics",
                            "body": (
                                "Determines ITTC-1978 Prohaska viscous form factor (1 + k) and critical transom-clearing "
                                "Froude number automatically, guiding naval architects in shaping sonar-dome bulbous overhang "
                                "and aft buttock curvature to minimize patrol wave energy."
                            ),
                            "accent": "brass",
                        },
                    ],
                ),
                visual_showcase_card(
                    816,
                    126,
                    728,
                    598,
                    img_key="plot_wave_squat",
                    stats=[
                        ("+3.09 m Crest", "Bow wave elevation keeping sonar dome submerged", "ocean"),
                        ("0.23 / 0.46 m", "Dynamic underway squat at 20.0 kn & 29.7 kn flank", "teal"),
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("Underway Hull & Channel Depth", "Evaluates 8–29.7 kn speed profile across open-ocean and harbor water depths"),
                        ("Wave-Cut, Trim & Sinkage Extraction", "Tracks longitudinal free-surface contact, running trim & Bernoulli sinkage"),
                        ("Sonar Submergence & Keel Clearance", "Verifies bubble-free bow sonar dome & safe under-keel harbor transit margins"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Highlight two operational Stage 2 diagnostics: the +3.09 m bow wave profile proving clean "
                "sonar-dome submergence at 20 knots, and the 0.23 m to 0.46 m underway squat curve for dredged naval channels."
            ),
        }
    )

    # 11 — Three-Component 360-Degree Stern Wake Mapping (PURE GIF #3!)
    slides.append(
        {
            "no": 11,
            "eyebrow": "STAGE 2 TO 3 · HULL-TO-PROPULSOR FLOW CONTINUITY",
            "title": "Three-Component 360° Stern Wake Mapping",
            "subtitle": "Captures 3D Aft Streamlines & Circumferential Velocity Shadows Behind Hull Skegs and Twin V-Brackets",
            "elements": [
                visual_showcase_card(
                    56,
                    126,
                    728,
                    598,
                    img_key="gif_03_wake",
                    stats=[
                        ("0.088 Wake", "Full-scale twin-shaft Taylor mean wake fraction", "navy"),
                        ("0.52x / 0.96x", "Top strut shadow deficit vs. lower ocean inflow", "ocean"),
                    ],
                ),
                capability_stack(
                    816,
                    126,
                    728,
                    598,
                    cards=[
                        {
                            "title": "3D Aft Hull Streamlines & Bilge-Vortex Core Tracking",
                            "body": (
                                "Traces three-dimensional viscous boundary-layer streamlines past the centerline skeg, bilge "
                                "curvature, and twin V-bracket strut arms directly into the port and starboard 5.14 m propeller "
                                "disks—guiding shaft-bracket toe-in alignment to suppress pre-swirl separation."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "360° Axial, Radial & Tangential Velocity Disk Sampling",
                            "body": (
                                "Samples all three velocity components across concentric radial rings from 0.20R hub boss to "
                                "1.00R blade tip, resolving the sharp 0.52x axial velocity deficit at top-dead-center (0° skeg "
                                "and ±45° V-bracket arms) alongside clean 0.96x lower-disk ocean inflow."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "Circumferential Fourier Harmonics Fed Into Blade Synthesis",
                            "body": (
                                "Decomposes each radial ring into spatial Fourier harmonics (zeroth through eighth shaft "
                                "multiples) and feeds them automatically into Stage 3—allowing balanced blade skew phasing "
                                "so every blade enters and exits the strut wake gradually rather than slamming all radii at once."
                            ),
                            "accent": "brass",
                        },
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("Solved 3D Aft Hull & V-Bracket Flow", "Samples port & starboard 5.14 m propeller planes directly behind struts"),
                        ("3-Component Polar & Harmonics", "Resolves 0.52x top strut velocity shadow & circumferential harmonics 0..8"),
                        ("Wake-Matched Blade Inflow Boundary", "Transfers exact radial/azimuthal wake harmonics into Stage 3 blade lofting"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Show how Stage 2 maps the 3D aft streamlines and 360-degree stern wake disk (0.088 mean "
                "wake, 0.52x strut shadow vs. 0.96x lower disk) and passes exact Fourier harmonics directly into Stage 3."
            ),
        }
    )

    # 12 — Underwater Acoustic Signature & 23.7-Knot Cavitation Margin (PURE GIF #4!)
    slides.append(
        {
            "no": 12,
            "eyebrow": "STAGE 3 · UNDERWATER ACOUSTICS & CAVITATION CONTROL",
            "tag_tone": "ocean",
            "title": "Underwater Acoustics & 23.7-Knot Quiet Patrol",
            "subtitle": "Dual-Point Sprint & Patrol Sizing, 29-Band Radiated Noise Spectrum & 93.2% Lower Stern Hull Pulse",
            "elements": [
                capability_stack(
                    56,
                    126,
                    728,
                    598,
                    cards=[
                        {
                            "title": "Simultaneous Flank-Sprint & Silent-ASW Dual-Point Sizing",
                            "body": (
                                "Synthesizes propulsor diameter, expanded blade-area ratio, and radial pitch unloading "
                                "simultaneously for full twin-shaft power absorption at 29.7-knot flank sprint and "
                                "cavitation-free acoustic stealth during 18–20 knot ASW towed-array and bow-sonar search."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "23.7-Knot Cavitation Inception Speed (+9.3 kn Margin Gain)",
                            "body": (
                                "Tracks unsteady 360° minimum pressure envelopes against local hydrostatic shaft immersion "
                                "across every azimuthal wake angle—delaying suction-side sheet and tip-vortex cavitation "
                                "inception from 14.4 knots (4-blade baseline) to 23.7 knots on the wake-adapted 5-blade CPP."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "29-Band Underwater Noise & 0.90 kPa Low Stern Hull Pulse",
                            "body": (
                                "Predicts 1/3-octave Underwater Radiated Noise (URN) from 10 Hz blade-pass tonals to 10 kHz "
                                "broadband collapse—certifying +10.2 to +16.8 dB quiet margin below DNV SILENT-E at 20.0 kn "
                                "and cutting first-blade-rate stern hull pressure pulses by 93.2% (13.21 kPa down to 0.90 kPa)."
                            ),
                            "accent": "emerald",
                        },
                    ],
                ),
                visual_showcase_card(
                    816,
                    126,
                    728,
                    598,
                    img_key="gif_04_acoustics",
                    stats=[
                        ("23.7 Knots", "Bubble-free cavitation inception (+9.3 kn over baseline)", "teal"),
                        ("+10.2–16.8 dB", "Margin below DNV SILENT-E (0.90 kPa stern pulse)", "emerald"),
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("Patrol & Sprint Dual-Point Spec", "Combines 360° stern wake harmonics, shaft immersion & acoustic target curve"),
                        ("Unsteady 360° Cavitation & 29-Band URN", "Solves azimuthal suction peaks, blade-pass tonals (10 Hz–10 kHz) & hull pulses"),
                        ("23.7 kn Silent ASW Patrol Certified", "Achieves bubble-free 20 kn sonar patrol, +16.8 dB margin & 0.90 kPa pulse"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Emphasize the tactical ASW payoff: pushing cavitation inception from 14.4 kn to 23.7 kn "
                "keeps 20-knot patrols completely bubble-free (+10.2 to +16.8 dB below DNV SILENT-E; 0.90 kPa stern pulse)."
            ),
        }
    )

    # 13 — 10-Architecture Screening, Surface CPPs & Submarine Pumpjets (PURE GIF #5!)
    slides.append(
        {
            "no": 13,
            "eyebrow": "STAGE 3 · 3D PROPULSOR & PUMPJET SYNTHESIS",
            "title": "Surface CPPs, Ducted Rotors & Submarine Pumpjets",
            "subtitle": "Screens 10 Propulsor Architectures & Lofts True 3D NURBS Solids From 7 Radial Curves Including Kappel Tips",
            "elements": [
                visual_showcase_card(
                    56,
                    126,
                    728,
                    598,
                    img_key="gif_05_propulsors",
                    stats=[
                        ("10 Propulsors", "Open FPP, bolted CPP, PBCF, Kort 19A/37 & 33 Pumpjet", "navy"),
                        ("7 Blade Curves", "B-spline pitch, chord, camber, skew & Kappel tip-rake", "ocean"),
                    ],
                ),
                capability_stack(
                    816,
                    126,
                    728,
                    598,
                    cards=[
                        {
                            "title": "Automated 10-Architecture Surface & Subsurface Matrix",
                            "body": (
                                "Ranks open monobloc FPP, 5-blade bolted naval CPP with conformal circular blade-palm collars "
                                "and recessed bolts, Propeller Boss Cap Fins (PBCF), accelerating Kort 19A / symmetric Kort 37 "
                                "tug nozzles, and Oosterveld 33 submarine pumpjets (7-blade rotor + 9-vane stator)."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "7-Curve Parametric B-Spline Sculpting & Kappel Winglet Tips",
                            "body": (
                                "Defines every blade from 7 smooth radial curves—pitch P/D, chord c/D, thickness t/c, NACA "
                                "a=0.8 camber, balanced skew, generator rake, and Kappel suction-side tip-rake endplates—wrapped "
                                "onto coaxial cylinders into watertight G2-continuous 3D NURBS solids."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "Three-Tier 3D Hydrodynamic Solver Cascade & Multi-Objective Pareto",
                            "body": (
                                "Couples fast Variational Lifting-Line Pareto exploration across hundreds of candidates with "
                                "3D Morino Surface-Panel BEM pressure integration (98.6% DTNSRDC parity) and automated Ansys "
                                "Fluent Moving-Reference-Frame (MRF) viscous rotating-mesh verification."
                            ),
                            "accent": "brass",
                        },
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("Thrust Demand & Shaft/Duct Envelope", "Sets max diameter (5.14 m), blade count, hub ratio & surface/submerged mission"),
                        ("10-Family Screen & 7-Curve Loft", "Ranks architectures and optimizes radial pitch, skew & Kappel tips via 3D BEM"),
                        ("Watertight 3D CPP, Kort or Pumpjet Solid", "Generates conformal-palm naval CPP or rotor-stator pumpjet ready for FEM & CAD"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Showcase the two authentic rotating 3D propulsor solids: the 5.14 m 5-blade bolted naval "
                "CPP with conformal circular blade-palm collars beneath each root, and the 7-blade rotor + 9-vane Oosterveld 33 submarine pumpjet."
            ),
        }
    )

    # 14 — Fleet Modernization & Strength: 3D Re-Blading Comparator & Solid Blade Fatigue (PURE 3D!)
    slides.append(
        {
            "no": 14,
            "eyebrow": "STAGE 3 · DOCKYARD MODERNIZATION & STRUCTURAL INTEGRITY",
            "tag_tone": "ocean",
            "title": "3D Re-Blading Comparator & Solid Blade Fatigue",
            "subtitle": "+20.45% Open-Water Efficiency Backed by Curved 10-Node 3D Root-Fillet Stress, CPP Bolts & Classification Checks",
            "elements": [
                capability_stack(
                    56,
                    126,
                    728,
                    598,
                    cards=[
                        {
                            "title": "In-Service Dockyard Re-Blading 3D Upgrade Comparator",
                            "body": (
                                "Evaluates retrofit blade replacements on existing Indian Navy shaftlines and CPP hubs side-by-side "
                                "in 3D—advancing open-water efficiency from 55.3% (4-blade baseline) to 66.6% (+20.45% relative "
                                "gain) while expanding cavitation-free patrol speed by +9.3 knots."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "Curved 10-Node Tetrahedral (Tet10) 3D Solid Root-Fillet FEM",
                            "body": (
                                "Maps 3D hydrodynamic surface pressures and centrifugal RPM loads onto a quadratic 10-node "
                                "solid mesh of the Nickel-Aluminum-Bronze (NAB Cu3) blade and variable root fillet: 16.0 MPa "
                                "peak stress at 20 kn cruise and 66.4 MPa at 29.7 kn sprint (3.16x 100M-cycle seawater fatigue)."
                            ),
                            "accent": "emerald",
                        },
                        {
                            "title": "DNV / ABS Blade Scantlings, M52 CPP Palm Bolts & Rudder Stock",
                            "body": (
                                "Automatically audits DNV-CG-0039 and ABS Naval Vessel Rules minimum thickness at 0.25R, 0.60R, "
                                "and 0.70R, 8x M52 high-tensile CPP blade-palm bolt preload and shear safety, pitch-actuator "
                                "spindle torque, shaft keyways, and forged rudder-stock bending scantlings."
                            ),
                            "accent": "teal",
                        },
                    ],
                ),
                visual_showcase_card(
                    816,
                    126,
                    728,
                    598,
                    img_key="retrofit_stress",
                    stats=[
                        ("+20.45% Gain", "Open-water efficiency upgrade (55.3% to 66.6%)", "ocean"),
                        ("3.16x Fatigue", "100M-cycle NAB seawater safety (66.4 MPa sprint)", "emerald"),
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("Baseline vs. Wake-Adapted 3D Solids", "Loads existing fleet rotor beside optimized 5-blade NAB Cu3 solid & fillet"),
                        ("3D Tet10 Solid FEM & Rule Scantling Audit", "Solves cruise/sprint von Mises stress, 100M-cycle fatigue & 8x M52 palm bolts"),
                        ("Dockyard-Ready Re-Blading Package", "Certifies +20.45% efficiency gain with 3.16x sprint seawater fatigue margin"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Highlight fleet modernization value for Naval Dockyards: +20.45% efficiency on existing "
                "shafts verified by curved 10-node 3D solid FEM (16.0 MPa cruise / 66.4 MPa sprint = 3.16x 100M-cycle seawater fatigue)."
            ),
        }
    )

    # 15 — Coupled Whole-Ship Powering & Multi-Mode Patrol Endurance (PURE PLOT!)
    slides.append(
        {
            "no": 15,
            "eyebrow": "STAGE 4 · COUPLED WHOLE-SHIP POWERING",
            "title": "Two-Pass Self-Propulsion & Patrol Endurance",
            "subtitle": "Locks Exact 108.38 RPM Sea-Trial Equilibrium, 63.87% Propulsive Efficiency & +33.4% Loiter Fuel Economy",
            "elements": [
                visual_showcase_card(
                    56,
                    126,
                    728,
                    598,
                    img_key="plot_selfprop",
                    stats=[
                        ("108.38 RPM", "Locked 2-pass equilibrium (63.87% net efficiency)", "navy"),
                        ("+33.4% Loiter", "Multi-mode CPP combinator low-speed fuel savings", "emerald"),
                    ],
                ),
                capability_stack(
                    816,
                    126,
                    728,
                    598,
                    cards=[
                        {
                            "title": "Two-Pass Hull-Propulsor Self-Propulsion Equilibrium",
                            "body": (
                                "Solves whole-ship force equilibrium per ITTC-1978, balancing 541.6 kN appended drag (5.57 MW "
                                "towing power), 2.8% stern thrust deduction, 5.1% effective wake, and ITTC skin-friction "
                                "allowance to lock twin-shaft equilibrium at 108.38 RPM (536 kN thrust, 0.00% residual drift)."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "Prime-Mover Envelope, 15% Sea Margin & Fuel Endurance",
                            "body": (
                                "Traces the complete twin-shaft power cascade at 20.0 knots: 5.57 MW hull EHP to 8.39 MW "
                                "calm-water trial delivered power, 9.65 MW with 15% ocean sea margin, and 9.85 MW brake engine "
                                "load—saving 1.63 MW versus 11.48 MW baseline and certifying 42.05 t/day fuel burn."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "Multi-Mode Naval CPP Pitch-RPM Combinator Schedules",
                            "body": (
                                "Generates three mission-tailored controllable-pitch combinator laws—Silent ASW (minimum "
                                "tip-speed acoustic schedule), Patrol Endurance (minimum specific fuel consumption, saving "
                                "+33.4% fuel at 10–14 kn loiter), and Flank Sprint (full twin gas-turbine/diesel absorption)."
                            ),
                            "accent": "brass",
                        },
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("Hull Drag, 3D Rotor Maps & Engine Limits", "Couples 541.6 kN drag curve, KT/KQ open-water maps & prime-mover envelope"),
                        ("Two-Pass Equilibrium & CPP Laws", "Iterates thrust deduction, effective wake, 15% sea margin & CPP pitch-RPM laws"),
                        ("108.38 RPM & +33.4% Endurance", "Certifies 9.85 MW service load (-1.63 MW saved) & 42.05 t/day patrol fuel rate"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Walk through Stage 4 (Self-Propulsion): 5.57 MW hull towing power -> 8.39 MW calm-water "
                "delivered -> 9.65 MW ocean service -> 9.85 MW brake engine match locked at 108.38 RPM (63.87% net efficiency)."
            ),
        }
    )

    # 16 — Coupled 6-DOF Tactical Turning, Roll Bank & Zig-Zag Agility (PURE GIF #6!)
    slides.append(
        {
            "no": 16,
            "eyebrow": "STAGE 5 · 6-DOF TACTICAL MANEUVERING",
            "tag_tone": "ocean",
            "title": "Coupled 6-DOF Tactical Turning & Zig-Zag Agility",
            "subtitle": "Certifies 344 m (2.42x L) Turning Advance, 291 m (2.05x L) Diameter, 4.3° Dynamic Heel & 20/20 Zig-Zag",
            "elements": [
                capability_stack(
                    56,
                    126,
                    728,
                    598,
                    cards=[
                        {
                            "title": "Physics-Coupled Surge-Sway-Heave-Roll-Pitch-Yaw 6-DOF Model",
                            "body": (
                                "Integrates full 6-DOF rigid-body and hydrodynamic added-mass equations driven directly by "
                                "Stage 1 mass inertia and 2.00 m GM, Stage 2 hull damping, Stage 3/4 twin-screw thrust "
                                "asymmetry, and twin-rudder inflow straightening and stall-angle lift physics."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "35° Hard-Over Tactical Turn & Outward Roll-Bank Safety",
                            "body": (
                                "At 20.0 knots approach and 35° rudder command, certifies 344 m advance (2.42x ship length vs. "
                                "4.5x IMO MSC.137(76) limit) and 291 m tactical diameter (2.05x vs. 5.0x limit), while limiting "
                                "peak centrifugal outward roll bank to a smooth 4.3° steady heel."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "10/10 & 20/20 Evasive Zig-Zag Yaw-Checking Agility",
                            "body": (
                                "Executes standard 10°/10° and 20°/20° evasive rudder reversals to verify submarine-torpedo "
                                "evasion and formation-keeping course recovery—certifying crisp 8.5° (10/10) and 20.2° (20/20, "
                                "well inside the 25.0° limit) first yaw overshoots with live 3D trajectory replay."
                            ),
                            "accent": "brass",
                        },
                    ],
                ),
                visual_showcase_card(
                    816,
                    126,
                    728,
                    598,
                    img_key="gif_06_maneuver",
                    stats=[
                        ("344 m (2.42x)", "Tactical turn advance & 291 m (2.05x) diameter", "navy"),
                        ("4.3° / 20.2°", "Controlled turn roll bank & 20/20 zig-zag overshoot", "ocean"),
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("Solved Hull Inertia, GM & Twin Rudders", "Couples 8,646.4 t mass matrix, 2.00 m GM, bilge keels & 108.38 RPM rotors"),
                        ("Time-Domain 6-DOF Integration", "Simulates 35° hard-over turning circles, centrifugal roll-yaw & 20/20 zig-zags"),
                        ("IMO & Naval Tactical Agility Certified", "Verifies 2.42x L advance, 2.05x L diameter, 4.3° heel & 20.2° yaw check"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Demonstrate Stage 5 (Dynamics) tactical maneuvering at 20.0 knots: 344 m advance (2.42x L), "
                "291 m tactical diameter (2.05x L), 4.3-degree dynamic outward heel, and 20.2-degree 20/20 zig-zag overshoot."
            ),
        }
    )

    # 17 — 47-Second Full-Astern Crash-Stop & 360-Degree Rough-Sea Seakeeping (PURE GIF #7!)
    slides.append(
        {
            "no": 17,
            "eyebrow": "STAGE 5 · EMERGENCY BRAKING & ROUGH-SEA SEAKEEPING",
            "title": "47-Second Crash-Stop & 360° Rough-Sea Seakeeping",
            "subtitle": "Full-Astern CPP Stopping Within 255 m (1.80x Length) & 87.5% NATO STANAG 4154 Operability in Sea States 4–6",
            "elements": [
                visual_showcase_card(
                    56,
                    126,
                    728,
                    598,
                    img_key="gif_07_seakeeping",
                    stats=[
                        ("46.9 s / 255 m", "20 kn CPP crash-stop (1.80x ship length reach)", "navy"),
                        ("87.5% Sea-Fit", "360° NATO STANAG 4154 operability (Sea States 4–6)", "emerald"),
                    ],
                ),
                capability_stack(
                    816,
                    126,
                    728,
                    598,
                    cards=[
                        {
                            "title": "Four-Quadrant CPP Blade-Reversal Emergency Crash-Stop",
                            "body": (
                                "Models hydraulic CPP pitch slewing from +30° ahead to -26° full astern over 15 seconds while "
                                "preventing prime-mover overspeed—halting the 8,646.4-tonne combatant from 20.0 knots dead-in-water "
                                "in 46.9 seconds and 255 m head reach (1.80x ship length vs. 15x IMO limit)."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "360° Irregular-Wave Rough-Sea Seakeeping Polar (87.5%)",
                            "body": (
                                "Couples strip-theory and 3D frequency-domain wave radiation-diffraction across Bretschneider "
                                "and JONSWAP ocean spectra (Sea States 4, 5, and 6 across all 0°–360° headings & 0–28 kn), "
                                "certifying an 87.5% mission-operable speed-polar envelope."
                            ),
                            "accent": "emerald",
                        },
                        {
                            "title": "NATO STANAG 4154 Slamming, Wetness & Sonar Emergence Audit",
                            "body": (
                                "Evaluates RMS roll and pitch amplitudes, bridge vertical and lateral accelerations (Motion "
                                "Sickness Incidence), forebody bottom slamming probability, forecastle green-water deck "
                                "wetness, bow sonar-dome emergence, and stern propeller racing margins."
                            ),
                            "accent": "teal",
                        },
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("4-Quadrant CPP Slew & Wave Spectra", "Applies 15 s blade reversal (+30° to -26°) and Sea State 4–6 JONSWAP spectra"),
                        ("Braking & 360° Wave-Motion Simulation", "Integrates astern stopping thrust and 0°–360° roll, pitch, slamming & wetness"),
                        ("255 m Stop & 87.5% Sea Envelope", "Certifies 46.9 s emergency braking & rough-sea combatant operability polar"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Review emergency collision-avoidance braking (46.9 s, 255 m = 1.80x L via 15 s CPP pitch "
                "reversal) and 360-degree rough-sea seakeeping (87.5% NATO STANAG 4154 operability across Sea States 4 to 6)."
            ),
        }
    )

    # 18 — Digital-Twin Simulators & Dual-Tier Solver Architecture (Spacious 2x2 Cards)
    slides.append(
        {
            "no": 18,
            "eyebrow": "SIMULATOR DIGITAL TWINS & DUAL-TIER SOLVERS",
            "tag_tone": "ocean",
            "title": "Simulator Digital Twins & Dual-Tier Architecture",
            "subtitle": "Exports Runnable Python & Simulink 6-DOF Twins While Pairing Built-In Solvers With Automated Ansys Fluent",
            "elements": [
                quad_cards_grid(
                    56,
                    126,
                    1488,
                    598,
                    quads=[
                        {
                            "title": "Python & MATLAB/Simulink 6-DOF Twins",
                            "metric": "Direct Export to Naval Bridge Trainers & HIL Labs",
                            "body": (
                                "Exports self-contained Python 6-DOF maneuvering scripts, MATLAB/Simulink S-function blocks, "
                                "and JSON/HDF5 derivative packages (6x6 added-mass, radiation damping, nonlinear sway-yaw-roll "
                                "derivatives, rudder lift, and 4-quadrant CPP maps)."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "Built-In Standalone Rapid Physics Solvers",
                            "metric": "Complete Multi-Stage Workstation Physics Out of the Box",
                            "body": (
                                "Includes native 3D panel hydrostatics, large-angle GZ stability, Holtrop-transom drag sweeps, "
                                "Variational Lifting-Line, 3D Morino Surface-Panel BEM, unsteady 29-band cavitation/URN, "
                                "curved Tet10 solid blade FEM, and 6-DOF sea-trial solvers."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "Automated Ansys Fluent CPU & GPU Execution",
                            "metric": "Fluent 2024 R1–2026 R1+ Two-Phase VOF & MRF CFD",
                            "body": (
                                "Detects installed Ansys Fluent releases automatically, builds Kelvin-wedge prism and MRF "
                                "rotating meshes, dispatches multi-core CPU or native NVIDIA CUDA GPU runs, monitors live "
                                "force convergence, and ingests wake and pressure fields into 3D."
                            ),
                            "accent": "navy",
                        },
                        {
                            "title": "Hardware Readiness & Open Standards",
                            "metric": "YAML · JSON · HDF5 · STEP AP242 · Vector PDF · HTML5",
                            "body": (
                                "Audits CPU cores, RAM, NVIDIA GPU VRAM, CAD kernel, and solver readiness on startup while "
                                "storing every setup, mesh, flow field, and parametric trade study in open, inspectable "
                                "formats for multi-decade fleet lifecycle support."
                            ),
                            "accent": "emerald",
                        },
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("Rapid Built-In Workstation Screening", "Evaluates hull, 10 propulsors, Tet10 stress & 6-DOF trials in seconds to minutes"),
                        ("Automated Ansys Fluent VOF / MRF CFD", "Executes high-fidelity 1:1 free-surface & rotating-mesh verification on CPU/GPU"),
                        ("Bridge Simulator & HIL Twin Deployment", "Exports hull-specific Python & Simulink 6-DOF twins directly to training labs"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Highlight two architectural differentiators: hull-specific runnable Python and Simulink "
                "6-DOF digital twins for naval bridge trainers, and dual-tier built-in solvers + automated Ansys Fluent CPU/GPU runs."
            ),
        }
    )

    # 19 — Independent 5-Gate Physics Audit & Production Deliverables (Spacious 2x2 Wide Cards!)
    slides.append(
        {
            "no": 19,
            "eyebrow": "STAGE 6 · QUALITY GOVERNANCE & FOUNDRY PRODUCTION",
            "title": "Five-Gate Physics Audit & Dockyard Deliverables",
            "subtitle": "Independent Read-Only Five-Gate Verification Followed by Four Monographs, 5-Axis STEP Solids & CMM Tables",
            "elements": [
                quad_cards_grid(
                    56,
                    126,
                    1488,
                    598,
                    quads=[
                        {
                            "title": "Read-Only Five-Gate Physics Quality Audit",
                            "metric": "Manifold · 0.28% GCI · +10.2 dB URN · 3.16x Fatigue",
                            "body": (
                                "Before any production file is released, an independent read-only auditor verifies five "
                                "quantitative gates: watertight 3D manifold closure, 0.28% three-grid CFD convergence, "
                                "+10.2 dB DNV SILENT-E margin, 3.16x 100M-cycle blade fatigue, and IMO/STANAG sea trials."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "Four Synchronized HTML5 & Vector PDF Monographs",
                            "metric": "Complete Design-Board Dossiers From One Verified Run",
                            "body": (
                                "Publishes four cross-referenced monographs automatically: (00) Unified Ship & Propulsor "
                                "Master Report, (01) Hull & 1:1 Virtual Tow-Tank Dossier, (02) 3D Propulsor, Acoustics & "
                                "Tet10 Stress Dossier, and (03) Self-Propulsion & 6-DOF Sea-Trial Report."
                            ),
                            "accent": "navy",
                        },
                        {
                            "title": "Watertight 5-Axis CNC NURBS STEP AP242 Solids",
                            "metric": "3D Blades, Variable Fillets, CPP Palms, Ducts & Stators",
                            "body": (
                                "Exports G2-continuous NURBS solids in ISO 10303-242 (STEP AP242) format—including monobloc "
                                "hubs, conformal circular CPP blade-palm flanges and bolt circles, PBCF energy caps, Kort "
                                "19A/37 nozzles, and pumpjet stator rows for 5-axis CNC milling."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "ISO 484-1 Class S Foundry & CMM Offset Tables",
                            "metric": "Cylindrical Offsets, Pitch Gauges & Anti-Singing Bevels",
                            "body": (
                                "Generates ISO 484-1 Class S foundry manufacturing tables containing upper/lower cylindrical "
                                "section coordinates across all radii, pitch and thickness tolerances, leading-edge nose "
                                "templates, anti-singing trailing-edge bevels, and CMM inspection points."
                            ),
                            "accent": "brass",
                        },
                    ],
                ),
                simple_flow_bar(
                    56,
                    736,
                    1488,
                    106,
                    stages=(
                        ("SHA-256 Linked Stage 1–5 Physics Data", "Collects verified hydrostatics, VOF drag, wake, 3D rotor, stress & 6-DOF results"),
                        ("Read-Only Five-Gate Compliance Audit", "Verifies manifold geometry, 0.28% GCI, acoustic stealth, fatigue & turn limits"),
                        ("Monographs, STEP Solids & CMM", "Releases 4 HTML/PDF monographs, 5-axis STEP AP242 solids & Class S CMM tables"),
                    ),
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Show how Stage 6 enforces an independent read-only five-gate physics audit before "
                "compiling four synchronized HTML/PDF technical monographs, watertight STEP AP242 solids, and ISO 484-1 Class S foundry tables."
            ),
        }
    )

    # 20 — Key Strengths for the Indian Navy & Live Demonstration Overview
    slides.append(
        {
            "no": 20,
            "eyebrow": "STRATEGIC VALUE & LIVE SOFTWARE DEMONSTRATION",
            "tag_tone": "ocean",
            "title": "Key Strengths for the Indian Navy & Live Tour",
            "subtitle": "Accelerating Indigenous Warship Design, Silent ASW Patrols, Rough-Sea Readiness & Naval Dockyard Production",
            "elements": [
                quad_cards_grid(
                    56,
                    126,
                    1488,
                    568,
                    quads=[
                        {
                            "title": "Accelerated Indigenous Warship Design",
                            "metric": "Weeks Into Hours · 96.8%–99.65% Basin Parity",
                            "body": (
                                "Enables Indian Navy design directorates to evaluate clean-sheet hulls, bow sonar domes, "
                                "appendages, and 10 propulsion variants rapidly on one workstation—backed by blind parity "
                                "across four physical towing basins."
                            ),
                            "accent": "ocean",
                        },
                        {
                            "title": "ASW Acoustic Stealth & Submarine Pumpjets",
                            "metric": "23.7-Knot Quiet Patrol · +16.8 dB DNV SILENT-E",
                            "body": (
                                "Protects bow and towed-array sonar search by delaying cavitation to 23.7 knots and cutting "
                                "stern pulses by 93.2% (0.90 kPa), with native 3D rotor-stator synthesis for Oosterveld 33 "
                                "submarine pumpjets."
                            ),
                            "accent": "teal",
                        },
                        {
                            "title": "Maneuvering, Braking & Rough-Sea Readiness",
                            "metric": "2.42x L Turn · 46.9 s Stop · 87.5% STANAG 4154",
                            "body": (
                                "Certifies 344 m turn advance, 4.3° heel, 20/20 zig-zags, 255 m astern stopping, and Sea "
                                "State 4–6 motion limits early in design—exporting Python and Simulink 6-DOF twins to "
                                "bridge trainers."
                            ),
                            "accent": "brass",
                        },
                        {
                            "title": "Naval Dockyard Re-Blading & 5-Axis CNC CAD",
                            "metric": "+20.45% Efficiency · +33.4% Loiter · 3.16x Fatigue",
                            "body": (
                                "Supports fleet re-blading on existing shaftlines verified by Tet10 3D solid stress and M52 "
                                "palm-bolt checks, delivering four monographs, watertight STEP AP242 solids, and Class S "
                                "CMM tables."
                            ),
                            "accent": "emerald",
                        },
                    ],
                ),
                demo_overview_bar(
                    56,
                    708,
                    1488,
                    134,
                    parts=[
                        (
                            "1 · Hull, Stability & 1:1 Tow-Tank",
                            "Inspect 142.0 m 3D hull & bow dome, 0°–80° GZ curve, 541.6 kN Kelvin waves & 360° wake.",
                        ),
                        (
                            "2 · Acoustics, 3D CPP & Sea Trials",
                            "Walk through 10-family screening, 23.7 kn URN, bolted CPP Tet10 stress, 108.38 RPM & 6-DOF turn.",
                        ),
                        (
                            "3 · 5-Gate Audit, STEP & Navy Pilot",
                            "Review 4 synchronized monographs, 5-axis STEP AP242 solids, Class S CMM & Navy pilot hull.",
                        ),
                    ],
                ),
            ],
            "notes": (
                "PRESENTER NOTES: Summarize the four strategic strengths for Indian Navy design teams, ASW specialists, "
                "sea-trial groups, and Naval Dockyards—then transition directly into the live 3-part software walkthrough."
            ),
        }
    )

    return slides


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Build 20-Slide Calibrated Rich Indian Navy Briefing for Adriti Maritime Suite.")
    ap.add_argument(
        "--coord-brain",
        type=Path,
        default=Path(r"C:\Users\Santhan\.gemini\antigravity\brain\634c887a-d697-48fb-8b75-2cad0b1d9b42"),
        help="Coordinator brain directory containing presentation_assets/",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Target output directory (defaults to <coord-brain>/presentation_indian_navy)",
    )
    args = ap.parse_args()

    coord_brain: Path = args.coord_brain.resolve()
    out_dir: Path = (args.out_dir or (coord_brain / "presentation_indian_navy")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Resolving pure chromeless 3D visuals, clean plots & 7 30-frame GIFs from {coord_brain / 'presentation_assets'} ...")
    assets = resolve_assets(coord_brain, out_dir)
    gif_count = sum(1 for v in assets.values() if v.get("is_gif"))
    print(f"      Loaded {len(assets)} pure chromeless assets ({gif_count} multi-frame animated GIFs).")

    print("[2/6] Building & validating 20-slide calibrated (11.0-27.5 pt, 220-285 words/slide) engineering deck ...")
    slides = build_all_slides()
    validate_slides(slides, assets)
    print(f"      All {len(slides)} slides passed strict non-overlap, margin, and notes checks.")

    pptx_path = out_dir / "Adriti_Maritime_Suite_Indian_Navy_Presentation.pptx"
    pdf_path = out_dir / "Adriti_Maritime_Suite_Indian_Navy_Presentation.pdf"
    html_path = out_dir / "Adriti_Maritime_Suite_Indian_Navy_Presentation.html"
    slides_png_dir = out_dir / "slides_png"

    print(f"[3/6] Exporting native editable PPTX (calibrated true points + 7 pure 30-frame GIFs) -> {pptx_path} ...")
    export_pptx(slides, assets, pptx_path)

    print(f"[4/6] Exporting high-DPI vector Landscape PDF (960x540 pt, {len(slides)} pages) -> {pdf_path} ...")
    export_pdf(slides, assets, pdf_path)

    print(f"[5/6] Exporting standalone HTML5 briefing (with 7 live pure animated GIFs) -> {html_path} ...")
    export_html(slides, assets, html_path)

    print(f"[6/6] Rendering {len(slides)} static 1600x900 PNGs -> {slides_png_dir} ...")
    pngs = render_slides_png(html_path, slides_png_dir, total_slides=len(slides), assets=assets)
    print(f"      Rendered {len(pngs)} PNG slides ({pngs[0].name} .. {pngs[-1].name}).")
    print("DONE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
