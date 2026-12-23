#!/usr/bin/env python3
"""
Modern Client-Oriented 30-Slide Light-Theme Capabilities Presentation Builder
for Adriti Maritime Studio (v0.38.0).

Showcases WHAT Adriti Studio can do, HOW it works, and WHAT its key strengths are
across 8 distinct modern Bento layouts in three synchronized formats:
  1. Adriti_Maritime_Studio_v0.38.0_Comprehensive_Capabilities_Presentation.pptx
  2. Adriti_Maritime_Studio_v0.38.0_Comprehensive_Capabilities_Presentation.pdf
  3. Adriti_Maritime_Studio_v0.38.0_Comprehensive_Capabilities_Presentation.html
Plus 1600x900 PNG renders of all 30 slides in presentation_v038/slides_png/.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import html
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops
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
# Unified 16:9 Logical Grid (1600 x 900 px == 13.3333" x 7.5000" == 960 x 540 pt)
# ---------------------------------------------------------------------------
GRID_W = 1600.0
GRID_H = 900.0
PX_PER_INCH = 120.0
PT_PER_PX = 0.6

# ---------------------------------------------------------------------------
# Modern 100% Light-Theme Bento Palette & Stage Accent Harmonies
# ---------------------------------------------------------------------------
PAL = {
    "canvas": "#F4F7FB",
    "white": "#FFFFFF",
    "surface": "#F8FAFC",
    "track": "#E8EEF5",
    "border": "#DCE4EE",
    "border_soft": "#E2E8F0",
    "ink": "#0F172A",
    "navy": "#0F2942",
    "body": "#334155",
    "slate": "#475569",
    "muted": "#64748B",
    "sky": "#0284C7",
    "sky_soft": "#E0F2FE",
    "sky_bdr": "#7DD3FC",
    "cyan": "#0369A1",
    "cyan_soft": "#E0F2FE",
    "cyan_bdr": "#93C5FD",
    "indigo": "#1D4ED8",
    "indigo_soft": "#DBEAFE",
    "indigo_bdr": "#93C5FD",
    "teal": "#0F766E",
    "teal_soft": "#CCFBF1",
    "teal_bdr": "#5EEAD4",
    "emerald": "#047857",
    "emerald_soft": "#D1FAE5",
    "emerald_bdr": "#6EE7B7",
    "violet": "#4338CA",
    "violet_soft": "#E0E7FF",
    "violet_bdr": "#A5B4FC",
    "bronze": "#B45309",
    "bronze_soft": "#FEF3C7",
    "bronze_bdr": "#FCD34D",
    "rose": "#BE123C",
    "rose_soft": "#FFE4E6",
    "rose_bg": "#FFF1F2",
    "rose_bdr": "#FDA4AF",
    "mint_bg": "#ECFDF5",
    "ice_bg": "#F0F9FF",
    "cream_bg": "#FFFBEB",
}

ACCENTS = {
    "sky":     {"main": "#0284C7", "soft": "#E0F2FE", "bdr": "#7DD3FC", "card": "#FFFFFF"},
    "cyan":    {"main": "#0369A1", "soft": "#E0F2FE", "bdr": "#93C5FD", "card": "#FFFFFF"},
    "indigo":  {"main": "#1D4ED8", "soft": "#DBEAFE", "bdr": "#93C5FD", "card": "#FFFFFF"},
    "teal":    {"main": "#0F766E", "soft": "#CCFBF1", "bdr": "#5EEAD4", "card": "#FFFFFF"},
    "emerald": {"main": "#047857", "soft": "#D1FAE5", "bdr": "#6EE7B7", "card": "#FFFFFF"},
    "violet":  {"main": "#4338CA", "soft": "#E0E7FF", "bdr": "#A5B4FC", "card": "#FFFFFF"},
    "bronze":  {"main": "#B45309", "soft": "#FEF3C7", "bdr": "#FCD34D", "card": "#FFFFFF"},
    "rose":    {"main": "#BE123C", "soft": "#FFE4E6", "bdr": "#FDA4AF", "card": "#FFF1F2"},
    "mint":    {"main": "#047857", "soft": "#D1FAE5", "bdr": "#6EE7B7", "card": "#ECFDF5"},
    "ice":     {"main": "#0284C7", "soft": "#E0F2FE", "bdr": "#93C5FD", "card": "#F0F9FF"},
    "cream":   {"main": "#B45309", "soft": "#FEF3C7", "bdr": "#FCD34D", "card": "#FFFBEB"},
}

STAGE_TABS = [
    ("OVW", "Overview", "sky"),
    ("S1", "1 · Hull", "cyan"),
    ("S2", "2 · Tow-Tank", "indigo"),
    ("S3", "3 · Propeller", "teal"),
    ("S4", "4 · Powering", "emerald"),
    ("S5", "5 · Sea Trials", "violet"),
    ("S6", "6 · Sign-Off", "bronze"),
]

STAGE_ACCENT = {code: acc for code, _, acc in STAGE_TABS}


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
    candidates = [
        ("regular", "AdritiModernSans", win_fonts / "segoeui.ttf"),
        ("bold", "AdritiModernBold", win_fonts / "segoeuib.ttf"),
        ("italic", "AdritiModernItalic", win_fonts / "segoeuii.ttf"),
    ]
    for slot, name, path in candidates:
        if path.exists():
            try:
                pdfmetrics.registerFont(TTFont(name, str(path)))
                PDF_FONTS[slot] = name
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Auto-Whitespace Trimmer & Asset Loader
# ---------------------------------------------------------------------------
def trim_outer_whitespace(src_path: Path, cache_dir: Path, trim_enabled: bool = True) -> Path:
    if not trim_enabled:
        return src_path
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst_path = cache_dir / ("v3_" + src_path.name)
    if dst_path.exists() and not (dst_path.stat().st_mtime < src_path.stat().st_mtime):
        return dst_path
    with Image.open(src_path) as im_raw:
        im = im_raw.convert("RGB")
        w, h = im.size
        bg = Image.new("RGB", (w, h), (255, 255, 255))
        diff = ImageChops.difference(im, bg).convert("L")
        # Threshold slight near-white compression noise (> 10)
        mask = diff.point(lambda p: 255 if p > 10 else 0)
        bbox = mask.getbbox()
        if bbox is None:
            return src_path
        pad = 14
        x0 = max(0, bbox[0] - pad)
        y0 = max(0, bbox[1] - pad)
        x1 = min(w, bbox[2] + pad)
        y1 = min(h, bbox[3] + pad)
        # Only save trimmed copy if at least 6% margin is recovered
        if ((x1 - x0) * (y1 - y0)) < (0.94 * w * h):
            cropped = im.crop((x0, y0, x1, y1))
            cropped.save(dst_path, format="PNG")
            return dst_path
    return src_path


def resolve_assets(repo_root: Path, coord_brain: Path, own_brain: Path, out_dir: Path) -> dict[str, dict[str, Any]]:
    run_dir = repo_root / "runs" / "naval_dtmb5415_demo"
    bench_dir = repo_root / "benchmarks"
    pres_assets = coord_brain / "presentation_assets"
    client_vis = pres_assets / "client_visuals"
    peer_brain = coord_brain.parent / "fe670daa-8630-471b-9c07-6be1090f844b"
    cache_dir = out_dir / "_trimmed_cache"

    def pick(*candidates: Path) -> Path:
        for p in candidates:
            if p and p.exists():
                return p
        raise FileNotFoundError("Missing presentation image asset; checked: " + ", ".join(str(c) for c in candidates))

    # (path, should_trim_outer_white)
    specs: dict[str, tuple[Path, bool]] = {
        # Live Light-Theme Studio UI Screenshots (keep full 1600x960 UI window)
        "ui_stage1": (pick(pres_assets / "ui_stage1_hull_stability_1600x960.png"), False),
        "ui_stage2": (pick(pres_assets / "ui_stage2_resistance_wake_1600x960.png"), False),
        "ui_stage3": (pick(pres_assets / "ui_stage3_propulsor_3d_1600x960.png"), False),
        "ui_stage3_cpp": (pick(pres_assets / "ui_stage3_cpp_servo_1600x960.png"), False),
        "ui_stage4": (pick(pres_assets / "ui_stage4_selfprop_spiral_1600x960.png"), False),
        "ui_stage5": (pick(pres_assets / "ui_stage5_dynamics_maneuvering_1600x960.png"), False),
        "ui_stage6": (pick(pres_assets / "ui_stage6_dossiers_hub_1600x960.png"), False),
        "ui_auto_opt": (pick(coord_brain / "stage3_panel2c_after_auto_optimize_1600x960.png", own_brain / "stage3_auto_optimize_7curves_ui_1600x960.png"), False),
        "ui_compare_3d": (pick(coord_brain / "stage3_compare3d_before_after_1600x960.png"), False),
        "ui_5gate": (pick(coord_brain / "stage6_propulsor_5gate_checks_audit_1600x960.png"), False),
        "ui_v038_dossier": (pick(coord_brain / "v0380_release_ui_dossier_1600x960.png"), False),

        # High-Resolution Cropped Client Hero 3D Renders & Client Infographics (uniform 1280x960 / 1800x1000 framing)
        "hero_cpp_rotor": (pick(client_vis / "hero_3d_cpp_rotor_stern.png", run_dir / "blade_design" / "propeller_3d_views.png"), False),
        "hero_tet10_stress": (pick(client_vis / "hero_3d_tet10_stress.png", run_dir / "blade_design" / "propeller_3d_views.png"), False),
        "hero_pumpjet": (pick(client_vis / "hero_3d_pumpjet_stator.png", coord_brain / "propulsor_3d_realism_4panel.png"), False),
        "hero_pbcf": (pick(client_vis / "hero_3d_pbcf_fins.png", coord_brain / "propulsor_3d_realism_4panel.png"), False),
        "hero_kappel": (pick(client_vis / "hero_3d_kappel_tip.png", coord_brain / "kappel_tip_rake_vs_conventional_comparison.png"), False),
        "hero_cpp_palms": (pick(client_vis / "hero_3d_cpp_palms.png", coord_brain / "propulsor_3d_realism_4panel.png"), False),
        "hero_before_after": (pick(client_vis / "hero_3d_before_vs_after_pair.png", run_dir / "blade_design" / "propeller_3d_before_after.png"), False),
        "hero_kelvin": (pick(client_vis / "hero_cfd_kelvin_waves.png", run_dir / "post" / "views" / "render_above.png"), False),
        "hero_stern_wake": (pick(client_vis / "hero_cfd_stern_wake.png", run_dir / "post" / "nominal_wake.png"), False),
        "hero_pathlines": (pick(client_vis / "hero_cfd_pathlines.png", run_dir / "post" / "views" / "fluent_pathlines.png"), False),
        "chart_gains": (pick(client_vis / "client_chart_power_fuel_vibration_gains.png", pres_assets / "calc_stage4_selfprop_provenance_sheet.png"), False),
        "chart_power_chain": (pick(client_vis / "client_chart_selfprop_power_chain.png", pres_assets / "calc_stage4_selfprop_provenance_sheet.png"), False),
        "chart_sea_trials": (pick(client_vis / "client_chart_virtual_sea_trials.png", pres_assets / "calc_stage5_fossen_6dof_shol_sheet.png"), False),

        # Verified Stage 1-6 Visual Plots & Multi-Panel Sheets (auto-trimmed for bold visual presence)
        "hull_views": (pick(run_dir / "hydro" / "hull_as_understood.png"), True),
        "hydro_curves": (pick(run_dir / "hydro" / "hydrostatic_curves.png"), True),
        "stability_gz": (pick(run_dir / "hydro" / "stability_gz.png"), True),
        "mesh_hull": (pick(run_dir / "post" / "mesh_hull_surface.png"), True),
        "mesh_kelvin": (pick(run_dir / "post" / "mesh_free_surface_cut.png"), True),
        "render_hull": (pick(run_dir / "post" / "views" / "render_hull.png"), True),
        "wave_profile": (pick(run_dir / "post" / "wave_profile_hull.png"), True),
        "forces_history": (pick(run_dir / "post" / "forces_history.png"), True),
        "prop_method": (pick(run_dir / "blade_design" / "propeller_parametric_methodology.png"), True),
        "prop_3d_views": (pick(run_dir / "blade_design" / "propeller_3d_views.png"), True),
        "prop_hydro": (pick(run_dir / "blade_design" / "propeller_hydro_acoustics.png"), True),
        "prop_cav_urn": (pick(run_dir / "blade_design" / "propeller_cav_urn_campbell.png"), True),
        "prop_rudder": (pick(run_dir / "blade_design" / "propeller_rudder_bollard.png"), True),
        "prop_drawing": (pick(run_dir / "blade_design" / "propeller_drawing_2d.png"), True),
        "kappel_study": (pick(coord_brain / "kappel_tip_rake_vs_conventional_comparison.png", peer_brain / "kappel_tip_rake_vs_conventional_comparison.png"), True),
        "universal_gallery": (pick(coord_brain / "universal_ground_truth_propulsor_3d_gallery.png", bench_dir / "fig_universal_propulsors_3d.png"), True),
        "realism_4panel": (pick(coord_brain / "propulsor_3d_realism_4panel.png", own_brain / "propulsor_3d_realism_4panel.png"), True),
        "bench_wigley": (pick(bench_dir / "fig_wigley_cfd_vs_efd.png"), True),
        "bench_p4119": (pick(bench_dir / "fig_p4119_cfd_vs_efd.png"), True),
        "bench_ka470": (pick(bench_dir / "fig_ka470_19a_cfd_vs_efd.png"), True),
    }

    assets: dict[str, dict[str, Any]] = {}
    for key, (raw_path, do_trim) in specs.items():
        use_path = trim_outer_whitespace(raw_path, cache_dir, trim_enabled=do_trim)
        with Image.open(use_path) as im:
            w_px, h_px = im.size
        b64 = base64.b64encode(use_path.read_bytes()).decode("ascii")
        assets[key] = {
            "key": key,
            "path": use_path,
            "width": w_px,
            "height": h_px,
            "data_uri": "data:image/png;base64," + b64,
        }
    return assets


# ---------------------------------------------------------------------------
# Modern Bento Scene-Graph Component Constructors
# ---------------------------------------------------------------------------
def hero_header(
    x: float,
    y: float,
    w: float,
    h: float,
    kicker: str,
    title: str,
    subtitle: str,
    chips: list[str],
    accent: str = "sky",
) -> dict[str, Any]:
    return {
        "kind": "hero_header",
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "kicker": kicker,
        "title": title,
        "subtitle": subtitle,
        "chips": chips,
        "accent": accent,
    }


def stat_strip(x: float, y: float, w: float, h: float, items: list[dict[str, str]]) -> dict[str, Any]:
    return {"kind": "stat_strip", "x": x, "y": y, "w": w, "h": h, "items": items}


def visual_card(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    img_key: str,
    caption: str = "",
    tag: str = "",
    accent: str = "sky",
    window_chrome: bool = False,
) -> dict[str, Any]:
    return {
        "kind": "visual_card",
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "title": title,
        "img_key": img_key,
        "caption": caption,
        "tag": tag,
        "accent": accent,
        "window_chrome": window_chrome,
    }


def pillar_card(
    x: float,
    y: float,
    w: float,
    h: float,
    tag: str,
    title: str,
    lead: str = "",
    points: list[str] | None = None,
    accent: str = "sky",
    highlight: str = "",
) -> dict[str, Any]:
    return {
        "kind": "pillar_card",
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "tag": tag,
        "title": title,
        "lead": lead,
        "points": points or [],
        "accent": accent,
        "highlight": highlight,
    }


def step_ribbon(
    x: float,
    y: float,
    w: float,
    h: float,
    steps: list[dict[str, str]],
    accent: str = "sky",
) -> dict[str, Any]:
    return {"kind": "step_ribbon", "x": x, "y": y, "w": w, "h": h, "steps": steps, "accent": accent}


def metric_bars(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    tag: str,
    bars: list[dict[str, Any]],
    accent: str = "emerald",
    footnote: str = "",
) -> dict[str, Any]:
    """bars: [{label, badge, pct (0..100), sub, color_key}]"""
    return {
        "kind": "metric_bars",
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "title": title,
        "tag": tag,
        "bars": bars,
        "accent": accent,
        "footnote": footnote,
    }


def bento_grid(
    x: float,
    y: float,
    w: float,
    h: float,
    cols: int,
    tiles: list[dict[str, Any]],
    gap: float = 14.0,
) -> dict[str, Any]:
    """tiles: [{tag, title, metric, body, accent, img_key (optional)}]"""
    return {"kind": "bento_grid", "x": x, "y": y, "w": w, "h": h, "cols": cols, "tiles": tiles, "gap": gap}


# ---------------------------------------------------------------------------
# Strict Bounds & Non-Overlap Validator
# ---------------------------------------------------------------------------
def validate_slides(slides: list[dict[str, Any]], assets: dict[str, dict[str, Any]]) -> None:
    if len(slides) != 30:
        raise ValueError(f"Expected 30 slides, got {len(slides)}")
    for idx, sl in enumerate(slides, start=1):
        if sl["no"] != idx:
            raise ValueError(f"Slide number mismatch at {idx}")
        if not sl.get("notes") or len(sl["notes"].strip()) < 70:
            raise ValueError(f"Slide {idx:02d} missing detailed speaker notes")
        min_y = 14.0 if sl.get("custom_header") else 92.0
        boxes: list[tuple[float, float, float, float, str]] = []
        for ei, el in enumerate(sl["elements"]):
            x, y, w, h = float(el["x"]), float(el["y"]), float(el["w"]), float(el["h"])
            lbl = f"Slide {idx:02d} el#{ei} ({el['kind']})"
            if x < 28.0 or (x + w) > 1572.0 or y < min_y or (y + h) > 864.0:
                raise ValueError(f"{lbl} outside safe canvas: ({x}, {y}, {w}, {h})")
            if el["kind"] == "visual_card" and el["img_key"] not in assets:
                raise ValueError(f"{lbl} missing asset {el['img_key']}")
            if el["kind"] == "bento_grid":
                for ti, tl in enumerate(el["tiles"]):
                    if tl.get("img_key") and tl["img_key"] not in assets:
                        raise ValueError(f"{lbl} tile#{ti} missing asset {tl['img_key']}")
            for bx, by, bw, bh, blbl in boxes:
                if (x < bx + bw - 0.5) and (x + w > bx + 0.5) and (y < by + bh - 0.5) and (y + h > by + 0.5):
                    raise ValueError(f"Overlap on Slide {idx:02d}: {lbl} vs {blbl}")
            boxes.append((x, y, w, h, lbl))


# ---------------------------------------------------------------------------
# Native Editable PPTX Exporter (Rounded Modern Bento Cards & Vector Bars)
# ---------------------------------------------------------------------------
def _pptx_box(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_hex: str,
    border_hex: str | None = None,
    border_pt: float = 0.85,
    rounded: bool = True,
    radius_adj: float = 0.035,
    oval: bool = False,
) -> Any:
    st = MSO_SHAPE.OVAL if oval else (MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE)
    shp = slide.shapes.add_shape(
        st,
        Inches(x / PX_PER_INCH),
        Inches(y / PX_PER_INCH),
        Inches(max(1.0, w) / PX_PER_INCH),
        Inches(max(1.0, h) / PX_PER_INCH),
    )
    if rounded and not oval and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = radius_adj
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
    size_px: float = 13.5,
    color_hex: str = "#0F172A",
    bold: bool = False,
    italic: bool = False,
    align: Any = PP_ALIGN.LEFT,
    anchor: Any = MSO_ANCHOR.TOP,
) -> Any:
    tb = slide.shapes.add_textbox(
        Inches(x / PX_PER_INCH),
        Inches(y / PX_PER_INCH),
        Inches(max(4.0, w) / PX_PER_INCH),
        Inches(max(4.0, h) / PX_PER_INCH),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = "Segoe UI"
    r.font.size = Pt(size_px * PT_PER_PX)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = hex_to_rgb(color_hex)
    return tb


def export_pptx(slides: list[dict[str, Any]], assets: dict[str, dict[str, Any]], out_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(GRID_W / PX_PER_INCH)
    prs.slide_height = Inches(GRID_H / PX_PER_INCH)
    blank = prs.slide_layouts[6]

    for sl in slides:
        slide = prs.slides.add_slide(blank)
        bg = slide.background
        bg.fill.solid()
        bg.fill.fore_color.rgb = hex_to_rgb(PAL["canvas"])

        st_code = sl.get("stage_tab", "OVW")
        acc_info = ACCENTS[STAGE_ACCENT.get(st_code, "sky")]

        # Modern Top Accent Line
        _pptx_box(slide, 0, 0, 280, 4, acc_info["main"], None, rounded=False)
        _pptx_box(slide, 280, 0, GRID_W - 280, 4, PAL["navy"], None, rounded=False)

        if not sl.get("custom_header"):
            _pptx_box(slide, 0, 4, GRID_W, 82, PAL["white"], None, rounded=False)
            _pptx_box(slide, 0, 86, GRID_W, 1, PAL["border_soft"], None, rounded=False)

            kicker = sl["kicker"]
            kw = min(430.0, max(140.0, len(kicker) * 7.1 + 22.0))
            _pptx_box(slide, 36, 12, kw, 22, acc_info["soft"], acc_info["bdr"], border_pt=0.75, rounded=True, radius_adj=0.45)
            _pptx_txt(slide, 42, 12, kw - 12, 22, kicker.upper(), size_px=10.5, color_hex=acc_info["main"], bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

            _pptx_txt(slide, 36, 35, 1020, 29, sl["title"], size_px=22.5, color_hex=PAL["ink"], bold=True)
            _pptx_txt(slide, 36, 63, 1060, 19, sl["subtitle"], size_px=13.0, color_hex=PAL["slate"])

            # Modern Stage Pill Bar (top right)
            tx = 1044.0
            for code, label, t_acc in STAGE_TABS:
                is_act = code == st_code
                ta = ACCENTS[t_acc]
                pw = 78.0 if is_act else 66.0
                _pptx_box(
                    slide,
                    tx,
                    16,
                    pw,
                    24,
                    ta["soft"] if is_act else PAL["surface"],
                    ta["main"] if is_act else PAL["border"],
                    border_pt=1.2 if is_act else 0.65,
                    rounded=True,
                    radius_adj=0.45,
                )
                _pptx_txt(
                    slide,
                    tx + 2,
                    16,
                    pw - 4,
                    24,
                    label if is_act else code,
                    size_px=10.2,
                    color_hex=ta["main"] if is_act else PAL["muted"],
                    bold=is_act,
                    align=PP_ALIGN.CENTER,
                    anchor=MSO_ANCHOR.MIDDLE,
                )
                tx += pw + 5.0

        for el in sl["elements"]:
            kind = el["kind"]
            x, y, w, h = float(el["x"]), float(el["y"]), float(el["w"]), float(el["h"])
            acc = ACCENTS.get(el.get("accent", "sky"), ACCENTS["sky"])

            if kind == "hero_header":
                _pptx_box(slide, x, y, w, h, PAL["white"], PAL["border"], border_pt=0.95, rounded=True, radius_adj=0.04)
                _pptx_box(slide, x, y + 14, 6, h - 28, acc["main"], None, rounded=True, radius_adj=0.4)
                kw = min(460.0, max(200.0, len(el["kicker"]) * 7.2 + 26.0))
                _pptx_box(slide, x + 24, y + 16, kw, 24, acc["soft"], acc["bdr"], border_pt=0.8, rounded=True, radius_adj=0.45)
                _pptx_txt(slide, x + 30, y + 16, kw - 12, 24, el["kicker"].upper(), size_px=11.0, color_hex=acc["main"], bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

                _pptx_box(slide, x + w - 206, y + 16, 184, 24, PAL["emerald_soft"], PAL["emerald_bdr"], border_pt=0.8, rounded=True, radius_adj=0.45)
                _pptx_txt(slide, x + w - 206, y + 16, 184, 24, "ADRITI STUDIO v0.38.0", size_px=10.8, color_hex=PAL["emerald"], bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

                _pptx_txt(slide, x + 24, y + 46, w - 48, 42, el["title"], size_px=31.0, color_hex=PAL["ink"], bold=True)
                _pptx_txt(slide, x + 24, y + 91, w - 48, 26, el["subtitle"], size_px=15.5, color_hex=PAL["slate"], bold=False)

                cx_cur = x + 24.0
                for ch in el["chips"]:
                    cw = len(ch) * 6.9 + 26.0
                    _pptx_box(slide, cx_cur, y + h - 38, cw, 25, PAL["surface"], PAL["border"], border_pt=0.75, rounded=True, radius_adj=0.45)
                    _pptx_txt(slide, cx_cur + 6, y + h - 38, cw - 12, 25, ch, size_px=11.2, color_hex=PAL["navy"], bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
                    cx_cur += cw + 10.0

            elif kind == "stat_strip":
                items = el["items"]
                n = len(items)
                gap = 14.0
                cw = (w - gap * (n - 1)) / float(n)
                for i, it in enumerate(items):
                    cx = x + i * (cw + gap)
                    ia = ACCENTS.get(it.get("accent", "sky"), ACCENTS["sky"])
                    _pptx_box(slide, cx, y, cw, h, PAL["white"], PAL["border"], border_pt=0.9, rounded=True, radius_adj=0.06)
                    _pptx_box(slide, cx + 14, y, cw - 28, 4, ia["main"], None, rounded=False)
                    lw = min(cw - 24.0, max(84.0, len(it["label"]) * 6.7 + 18.0))
                    _pptx_box(slide, cx + 12, y + 11, lw, 20, ia["soft"], ia["bdr"], border_pt=0.65, rounded=True, radius_adj=0.45)
                    _pptx_txt(slide, cx + 16, y + 11, lw - 8, 20, it["label"].upper(), size_px=9.8, color_hex=ia["main"], bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
                    _pptx_txt(slide, cx + 12, y + 35, cw - 24, 30, it["value"], size_px=22.5, color_hex=PAL["ink"], bold=True, anchor=MSO_ANCHOR.MIDDLE)
                    _pptx_txt(slide, cx + 12, y + 66, cw - 24, h - 70, it.get("sub", ""), size_px=11.3, color_hex=PAL["slate"])

            elif kind == "visual_card":
                _pptx_box(slide, x, y, w, h, PAL["white"], PAL["border"], border_pt=0.95, rounded=True, radius_adj=0.03)
                hdr_h = 34.0
                _pptx_box(slide, x + 2, y + 2, w - 4, hdr_h, PAL["surface"], None, rounded=False)
                _pptx_box(slide, x, y + hdr_h, w, 1, PAL["border_soft"], None, rounded=False)
                left_off = 14.0
                if el.get("window_chrome"):
                    for di, dcol in enumerate(("#FDA4AF", "#FCD34D", "#6EE7B7")):
                        _pptx_box(slide, x + 14 + di * 14, y + 12, 9, 9, dcol, None, oval=True)
                    left_off = 60.0
                else:
                    _pptx_box(slide, x + 12, y + 9, 5, 16, acc["main"], None, rounded=True, radius_adj=0.4)
                    left_off = 24.0
                tag = el.get("tag", "")
                tw_max = w - left_off - (158.0 if tag else 16.0)
                _pptx_txt(slide, x + left_off, y + 6, tw_max, 22, el["title"], size_px=13.4, color_hex=PAL["ink"], bold=True, anchor=MSO_ANCHOR.MIDDLE)
                if tag:
                    bw = min(148.0, max(76.0, len(tag) * 6.5 + 16.0))
                    _pptx_box(slide, x + w - bw - 12, y + 7, bw, 20, acc["soft"], acc["bdr"], border_pt=0.65, rounded=True, radius_adj=0.45)
                    _pptx_txt(slide, x + w - bw - 8, y + 7, bw - 8, 20, tag.upper(), size_px=9.6, color_hex=acc["main"], bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

                cap = el.get("caption", "")
                cap_h = 24.0 if cap else 4.0
                pad = 8.0
                asset = assets[el["img_key"]]
                dx, dy, dw, dh = fit_contain(asset["width"], asset["height"], x + pad, y + hdr_h + 6.0, w - 2 * pad, h - hdr_h - cap_h - 10.0)
                slide.shapes.add_picture(
                    str(asset["path"]),
                    Inches(dx / PX_PER_INCH),
                    Inches(dy / PX_PER_INCH),
                    width=Inches(dw / PX_PER_INCH),
                    height=Inches(dh / PX_PER_INCH),
                )
                if cap:
                    _pptx_box(slide, x + 4, y + h - cap_h - 2, w - 8, cap_h, PAL["surface"], None, rounded=False)
                    _pptx_txt(slide, x + 14, y + h - cap_h - 2, w - 28, cap_h, cap, size_px=11.2, color_hex=PAL["slate"], anchor=MSO_ANCHOR.MIDDLE)

            elif kind == "pillar_card":
                _pptx_box(slide, x, y, w, h, acc["card"], acc["bdr"] if el.get("accent") in ("rose", "mint", "ice", "cream") else PAL["border"], border_pt=0.95, rounded=True, radius_adj=0.045)
                _pptx_box(slide, x, y + 14, 5, h - 28, acc["main"], None, rounded=True, radius_adj=0.4)
                tag = el["tag"]
                tw = min(w - 28.0, max(92.0, len(tag) * 6.8 + 18.0))
                _pptx_box(slide, x + 16, y + 12, tw, 21, acc["soft"], acc["bdr"], border_pt=0.65, rounded=True, radius_adj=0.45)
                _pptx_txt(slide, x + 20, y + 12, tw - 8, 21, tag.upper(), size_px=10.0, color_hex=acc["main"], bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

                _pptx_txt(slide, x + 16, y + 38, w - 30, 26, el["title"], size_px=16.2, color_hex=PAL["ink"], bold=True)
                cy_body = y + 66.0
                if el.get("lead"):
                    _pptx_txt(slide, x + 16, cy_body, w - 30, 42, el["lead"], size_px=12.6, color_hex=PAL["body"])
                    cy_body += 42.0

                hi = el.get("highlight", "")
                hi_h = 28.0 if hi else 0.0
                pts = el.get("points") or []
                if pts:
                    tb = slide.shapes.add_textbox(
                        Inches((x + 16) / PX_PER_INCH),
                        Inches(cy_body / PX_PER_INCH),
                        Inches((w - 30) / PX_PER_INCH),
                        Inches(max(20.0, (y + h - 10.0 - hi_h) - cy_body) / PX_PER_INCH),
                    )
                    tf = tb.text_frame
                    tf.word_wrap = True
                    tf.margin_left = Inches(0.01)
                    tf.margin_top = Inches(0.01)
                    marker = "✕  " if el.get("accent") == "rose" else "✓  "
                    for pi, pt_str in enumerate(pts):
                        p = tf.paragraphs[0] if pi == 0 else tf.add_paragraph()
                        p.space_after = Pt(4.0)
                        r0 = p.add_run()
                        r0.text = marker
                        r0.font.name = "Segoe UI"
                        r0.font.size = Pt(12.4 * PT_PER_PX)
                        r0.font.bold = True
                        r0.font.color.rgb = hex_to_rgb(acc["main"])
                        if " — " in pt_str:
                            head_s, rest_s = pt_str.split(" — ", 1)
                            rh = p.add_run()
                            rh.text = head_s + " — "
                            rh.font.name = "Segoe UI"
                            rh.font.size = Pt(12.4 * PT_PER_PX)
                            rh.font.bold = True
                            rh.font.color.rgb = hex_to_rgb(PAL["ink"])
                            rb = p.add_run()
                            rb.text = rest_s
                            rb.font.name = "Segoe UI"
                            rb.font.size = Pt(12.2 * PT_PER_PX)
                            rb.font.color.rgb = hex_to_rgb(PAL["body"])
                        else:
                            rb = p.add_run()
                            rb.text = pt_str
                            rb.font.name = "Segoe UI"
                            rb.font.size = Pt(12.3 * PT_PER_PX)
                            rb.font.color.rgb = hex_to_rgb(PAL["body"])

                if hi:
                    hy = y + h - hi_h - 8.0
                    _pptx_box(slide, x + 14, hy, w - 28, hi_h, acc["soft"], acc["bdr"], border_pt=0.7, rounded=True, radius_adj=0.35)
                    _pptx_txt(slide, x + 22, hy, w - 44, hi_h, hi, size_px=11.5, color_hex=acc["main"], bold=True, anchor=MSO_ANCHOR.MIDDLE)

            elif kind == "step_ribbon":
                steps = el["steps"]
                n_s = len(steps)
                gap = 18.0
                sw = (w - gap * (n_s - 1)) / float(n_s)
                for si, stp in enumerate(steps):
                    sx = x + si * (sw + gap)
                    sa = ACCENTS.get(stp.get("accent", el.get("accent", "sky")), acc)
                    _pptx_box(slide, sx, y, sw, h, PAL["white"], PAL["border"], border_pt=0.9, rounded=True, radius_adj=0.06)
                    _pptx_box(slide, sx + 12, y, sw - 24, 4, sa["main"], None, rounded=False)
                    _pptx_box(slide, sx + 12, y + 12, 28, 28, sa["soft"], sa["main"], border_pt=1.1, oval=True)
                    _pptx_txt(slide, sx + 12, y + 12, 28, 28, stp["num"], size_px=11.5, color_hex=sa["main"], bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
                    _pptx_txt(slide, sx + 48, y + 13, sw - 58, 26, stp["title"], size_px=13.8, color_hex=PAL["ink"], bold=True, anchor=MSO_ANCHOR.MIDDLE)
                    _pptx_txt(slide, sx + 14, y + 45, sw - 26, h - 52, stp["body"], size_px=11.6, color_hex=PAL["body"])
                    if si < n_s - 1:
                        _pptx_txt(slide, sx + sw + 1, y + h * 0.36, gap - 2, 24, "→", size_px=16.0, color_hex=sa["main"], bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

            elif kind == "metric_bars":
                _pptx_box(slide, x, y, w, h, PAL["white"], PAL["border"], border_pt=0.95, rounded=True, radius_adj=0.04)
                _pptx_box(slide, x, y + 14, 5, h - 28, acc["main"], None, rounded=True, radius_adj=0.4)
                tw = min(190.0, max(92.0, len(el["tag"]) * 6.6 + 18.0))
                _pptx_box(slide, x + w - tw - 14, y + 12, tw, 21, acc["soft"], acc["bdr"], border_pt=0.65, rounded=True, radius_adj=0.45)
                _pptx_txt(slide, x + w - tw - 10, y + 12, tw - 8, 21, el["tag"].upper(), size_px=9.8, color_hex=acc["main"], bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
                _pptx_txt(slide, x + 16, y + 11, w - tw - 36, 24, el["title"], size_px=15.5, color_hex=PAL["ink"], bold=True, anchor=MSO_ANCHOR.MIDDLE)

                bars = el["bars"]
                fn = el.get("footnote", "")
                fn_h = 26.0 if fn else 0.0
                top_y = y + 44.0
                avail_h = (y + h - 10.0 - fn_h) - top_y
                row_h = avail_h / max(1, len(bars))
                for bi, br in enumerate(bars):
                    by = top_y + bi * row_h
                    ba = ACCENTS.get(br.get("accent", el.get("accent", "emerald")), acc)
                    _pptx_txt(slide, x + 18, by, w * 0.58, 19, br["label"], size_px=12.4, color_hex=PAL["ink"], bold=True)
                    _pptx_txt(slide, x + w * 0.58, by, w * 0.42 - 18, 19, br["badge"], size_px=12.2, color_hex=ba["main"], bold=True, align=PP_ALIGN.RIGHT)
                    bar_w = w - 36.0
                    pct = max(4.0, min(100.0, float(br["pct"])))
                    _pptx_box(slide, x + 18, by + 21, bar_w, 11, PAL["track"], None, rounded=True, radius_adj=0.48)
                    _pptx_box(slide, x + 18, by + 21, bar_w * (pct / 100.0), 11, ba["main"], None, rounded=True, radius_adj=0.48)
                    if br.get("sub"):
                        _pptx_txt(slide, x + 18, by + 34, bar_w, 17, br["sub"], size_px=10.8, color_hex=PAL["muted"])
                if fn:
                    fy = y + h - fn_h - 7.0
                    _pptx_box(slide, x + 14, fy, w - 28, fn_h, acc["soft"], acc["bdr"], border_pt=0.65, rounded=True, radius_adj=0.35)
                    _pptx_txt(slide, x + 22, fy, w - 44, fn_h, fn, size_px=11.2, color_hex=acc["main"], bold=True, anchor=MSO_ANCHOR.MIDDLE)

            elif kind == "bento_grid":
                cols = int(el["cols"])
                tiles = el["tiles"]
                rows_n = (len(tiles) + cols - 1) // cols
                gap = float(el.get("gap", 14.0))
                tw = (w - gap * (cols - 1)) / float(cols)
                th = (h - gap * (rows_n - 1)) / float(rows_n)
                for ti, tl in enumerate(tiles):
                    rc = ti // cols
                    cc = ti % cols
                    tx = x + cc * (tw + gap)
                    ty = y + rc * (th + gap)
                    ta = ACCENTS.get(tl.get("accent", "sky"), acc)
                    _pptx_box(slide, tx, ty, tw, th, PAL["white"], PAL["border"], border_pt=0.9, rounded=True, radius_adj=0.05)
                    _pptx_box(slide, tx + 12, ty, tw - 24, 4, ta["main"], None, rounded=False)
                    tag = tl.get("tag", "")
                    if tag:
                        pw = min(tw - 24.0, max(74.0, len(tag) * 6.5 + 16.0))
                        _pptx_box(slide, tx + 12, ty + 10, pw, 19, ta["soft"], ta["bdr"], border_pt=0.6, rounded=True, radius_adj=0.45)
                        _pptx_txt(slide, tx + 16, ty + 10, pw - 8, 19, tag.upper(), size_px=9.6, color_hex=ta["main"], bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
                    cur_y = ty + (33.0 if tag else 12.0)
                    _pptx_txt(slide, tx + 12, cur_y, tw - 24, 24, tl["title"], size_px=14.0, color_hex=PAL["ink"], bold=True)
                    cur_y += 24.0
                    if tl.get("metric"):
                        _pptx_txt(slide, tx + 12, cur_y, tw - 24, 24, tl["metric"], size_px=17.5, color_hex=ta["main"], bold=True)
                        cur_y += 25.0
                    if tl.get("img_key"):
                        asset = assets[tl["img_key"]]
                        body_h = 54.0 if tl.get("body") else 8.0
                        img_h = max(40.0, (ty + th - body_h - 8.0) - cur_y)
                        dx, dy, dw, dh = fit_contain(asset["width"], asset["height"], tx + 10, cur_y, tw - 20, img_h)
                        slide.shapes.add_picture(
                            str(asset["path"]),
                            Inches(dx / PX_PER_INCH),
                            Inches(dy / PX_PER_INCH),
                            width=Inches(dw / PX_PER_INCH),
                            height=Inches(dh / PX_PER_INCH),
                        )
                        cur_y += img_h + 4.0
                    if tl.get("body"):
                        _pptx_txt(slide, tx + 12, cur_y, tw - 24, max(18.0, (ty + th - 6.0) - cur_y), tl["body"], size_px=11.4, color_hex=PAL["body"])

        # Modern Clean Footer
        _pptx_box(slide, 0, 868, GRID_W, 32, PAL["white"], None, rounded=False)
        _pptx_box(slide, 0, 868, GRID_W, 1, PAL["border_soft"], None, rounded=False)
        _pptx_txt(slide, 36, 872, 820, 24, "Adriti Maritime Studio v0.38.0  ·  Client Capabilities & Engineering Strengths", size_px=11.0, color_hex=PAL["muted"], anchor=MSO_ANCHOR.MIDDLE)
        _pptx_txt(slide, 860, 872, 590, 24, sl.get("takeaway", "Unified Ship Hydrodynamics, Custom 3D Propeller Design & Virtual Sea Trials"), size_px=11.0, color_hex=acc_info["main"], bold=True, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
        _pptx_txt(slide, 1464, 872, 100, 24, f"{sl['no']:02d} / 30", size_px=11.5, color_hex=PAL["ink"], bold=True, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)

        slide.notes_slide.notes_text_frame.text = sl["notes"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))


# ---------------------------------------------------------------------------
# High-DPI Selectable-Text Vector PDF Exporter (960 x 540 pt Landscape)
# ---------------------------------------------------------------------------
def _pdf_y(y_px: float, h_px: float = 0.0) -> float:
    return (GRID_H - (y_px + h_px)) * PT_PER_PX


def _pdf_box(
    c: rl_canvas.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_hex: str | None,
    border_hex: str | None = None,
    border_pt: float = 0.75,
    radius_px: float = 12.0,
    oval: bool = False,
) -> None:
    c.saveState()
    if fill_hex:
        c.setFillColor(HexColor(fill_hex))
    if border_hex:
        c.setStrokeColor(HexColor(border_hex))
        c.setLineWidth(border_pt)
    rx = x * PT_PER_PX
    ry = _pdf_y(y, h)
    rw = max(1.0, w) * PT_PER_PX
    rh = max(1.0, h) * PT_PER_PX
    if oval:
        c.ellipse(rx, ry, rx + rw, ry + rh, stroke=1 if border_hex else 0, fill=1 if fill_hex else 0)
    elif radius_px > 0:
        c.roundRect(rx, ry, rw, rh, radius_px * PT_PER_PX, stroke=1 if border_hex else 0, fill=1 if fill_hex else 0)
    else:
        c.rect(rx, ry, rw, rh, stroke=1 if border_hex else 0, fill=1 if fill_hex else 0)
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
    size_px: float = 13.0,
    color_hex: str = "#0F172A",
    slot: str = "regular",
    align: str = "left",
    valign: str = "top",
    line_gap: float = 1.25,
) -> float:
    font_name = PDF_FONTS[slot]
    font_pt = size_px * PT_PER_PX
    max_w_pt = max(10.0, w * PT_PER_PX)
    lines: list[str] = []
    for raw_ln in text.split("\n"):
        lines.extend(_pdf_wrap(c, raw_ln, font_name, font_pt, max_w_pt))
    max_lines = max(1, int((h * PT_PER_PX) / max(1.0, font_pt * line_gap)))
    lines = lines[:max_lines]

    lh = font_pt * line_gap
    bh = len(lines) * lh
    top_pt = (GRID_H - y) * PT_PER_PX
    box_h_pt = h * PT_PER_PX
    if valign == "middle":
        sy = top_pt - (box_h_pt - bh) * 0.5 - font_pt * 0.84
    else:
        sy = top_pt - font_pt * 0.94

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
    register_pdf_fonts()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = rl_canvas.Canvas(str(out_path), pagesize=(GRID_W * PT_PER_PX, GRID_H * PT_PER_PX), pageCompression=0)
    c.setTitle("Adriti Maritime Studio v0.38.0 - Client Capabilities Presentation")
    c.setAuthor("Adriti Maritime Studio")
    readers: dict[str, ImageReader] = {k: ImageReader(str(v["path"])) for k, v in assets.items()}

    for sl in slides:
        _pdf_box(c, 0, 0, GRID_W, GRID_H, PAL["canvas"], None, radius_px=0)
        st_code = sl.get("stage_tab", "OVW")
        acc_info = ACCENTS[STAGE_ACCENT.get(st_code, "sky")]
        _pdf_box(c, 0, 0, 280, 4, acc_info["main"], None, radius_px=0)
        _pdf_box(c, 280, 0, GRID_W - 280, 4, PAL["navy"], None, radius_px=0)

        if not sl.get("custom_header"):
            _pdf_box(c, 0, 4, GRID_W, 82, PAL["white"], None, radius_px=0)
            _pdf_box(c, 0, 86, GRID_W, 1, PAL["border_soft"], None, radius_px=0)
            kicker = sl["kicker"]
            kw = min(430.0, max(140.0, len(kicker) * 7.1 + 22.0))
            _pdf_box(c, 36, 12, kw, 22, acc_info["soft"], acc_info["bdr"], border_pt=0.65, radius_px=11)
            _pdf_txt(c, 40, 12, kw - 8, 22, kicker.upper(), size_px=10.3, color_hex=acc_info["main"], slot="bold", align="center", valign="middle")
            _pdf_txt(c, 36, 36, 1020, 28, sl["title"], size_px=22.0, color_hex=PAL["ink"], slot="bold", valign="middle")
            _pdf_txt(c, 36, 63, 1060, 19, sl["subtitle"], size_px=12.8, color_hex=PAL["slate"], valign="middle")

            tx = 1044.0
            for code, label, t_acc in STAGE_TABS:
                is_act = code == st_code
                ta = ACCENTS[t_acc]
                pw = 78.0 if is_act else 66.0
                _pdf_box(c, tx, 16, pw, 24, ta["soft"] if is_act else PAL["surface"], ta["main"] if is_act else PAL["border"], border_pt=1.0 if is_act else 0.55, radius_px=12)
                _pdf_txt(c, tx + 2, 16, pw - 4, 24, label if is_act else code, size_px=10.0, color_hex=ta["main"] if is_act else PAL["muted"], slot="bold" if is_act else "regular", align="center", valign="middle")
                tx += pw + 5.0

        for el in sl["elements"]:
            kind = el["kind"]
            x, y, w, h = float(el["x"]), float(el["y"]), float(el["w"]), float(el["h"])
            acc = ACCENTS.get(el.get("accent", "sky"), ACCENTS["sky"])

            if kind == "hero_header":
                _pdf_box(c, x, y, w, h, PAL["white"], PAL["border"], border_pt=0.85, radius_px=16)
                _pdf_box(c, x, y + 14, 6, h - 28, acc["main"], None, radius_px=3)
                kw = min(460.0, max(200.0, len(el["kicker"]) * 7.2 + 26.0))
                _pdf_box(c, x + 24, y + 16, kw, 24, acc["soft"], acc["bdr"], border_pt=0.7, radius_px=12)
                _pdf_txt(c, x + 28, y + 16, kw - 8, 24, el["kicker"].upper(), size_px=10.8, color_hex=acc["main"], slot="bold", align="center", valign="middle")
                _pdf_box(c, x + w - 206, y + 16, 184, 24, PAL["emerald_soft"], PAL["emerald_bdr"], border_pt=0.7, radius_px=12)
                _pdf_txt(c, x + w - 206, y + 16, 184, 24, "ADRITI STUDIO v0.38.0", size_px=10.6, color_hex=PAL["emerald"], slot="bold", align="center", valign="middle")
                _pdf_txt(c, x + 24, y + 46, w - 48, 42, el["title"], size_px=30.0, color_hex=PAL["ink"], slot="bold", valign="middle")
                _pdf_txt(c, x + 24, y + 91, w - 48, 26, el["subtitle"], size_px=15.0, color_hex=PAL["slate"], valign="middle")
                cx_cur = x + 24.0
                for ch in el["chips"]:
                    cw = len(ch) * 6.9 + 26.0
                    _pdf_box(c, cx_cur, y + h - 38, cw, 25, PAL["surface"], PAL["border"], border_pt=0.65, radius_px=12)
                    _pdf_txt(c, cx_cur + 4, y + h - 38, cw - 8, 25, ch, size_px=11.0, color_hex=PAL["navy"], slot="bold", align="center", valign="middle")
                    cx_cur += cw + 10.0

            elif kind == "stat_strip":
                items = el["items"]
                n = len(items)
                gap = 14.0
                cw = (w - gap * (n - 1)) / float(n)
                for i, it in enumerate(items):
                    cx = x + i * (cw + gap)
                    ia = ACCENTS.get(it.get("accent", "sky"), ACCENTS["sky"])
                    _pdf_box(c, cx, y, cw, h, PAL["white"], PAL["border"], border_pt=0.8, radius_px=14)
                    _pdf_box(c, cx + 14, y, cw - 28, 4, ia["main"], None, radius_px=0)
                    lw = min(cw - 24.0, max(84.0, len(it["label"]) * 6.7 + 18.0))
                    _pdf_box(c, cx + 12, y + 11, lw, 20, ia["soft"], ia["bdr"], border_pt=0.6, radius_px=10)
                    _pdf_txt(c, cx + 14, y + 11, lw - 4, 20, it["label"].upper(), size_px=9.6, color_hex=ia["main"], slot="bold", align="center", valign="middle")
                    _pdf_txt(c, cx + 12, y + 35, cw - 24, 30, it["value"], size_px=22.0, color_hex=PAL["ink"], slot="bold", valign="middle")
                    _pdf_txt(c, cx + 12, y + 66, cw - 24, h - 70, it.get("sub", ""), size_px=11.0, color_hex=PAL["slate"])

            elif kind == "visual_card":
                _pdf_box(c, x, y, w, h, PAL["white"], PAL["border"], border_pt=0.85, radius_px=14)
                hdr_h = 34.0
                _pdf_box(c, x + 2, y + 2, w - 4, hdr_h, PAL["surface"], None, radius_px=10)
                _pdf_box(c, x, y + hdr_h, w, 1, PAL["border_soft"], None, radius_px=0)
                if el.get("window_chrome"):
                    for di, dcol in enumerate(("#FDA4AF", "#FCD34D", "#6EE7B7")):
                        _pdf_box(c, x + 14 + di * 14, y + 12, 9, 9, dcol, None, oval=True)
                    left_off = 60.0
                else:
                    _pdf_box(c, x + 12, y + 9, 5, 16, acc["main"], None, radius_px=2.5)
                    left_off = 24.0
                tag = el.get("tag", "")
                tw_max = w - left_off - (158.0 if tag else 16.0)
                _pdf_txt(c, x + left_off, y + 6, tw_max, 22, el["title"], size_px=13.2, color_hex=PAL["ink"], slot="bold", valign="middle")
                if tag:
                    bw = min(148.0, max(76.0, len(tag) * 6.5 + 16.0))
                    _pdf_box(c, x + w - bw - 12, y + 7, bw, 20, acc["soft"], acc["bdr"], border_pt=0.6, radius_px=10)
                    _pdf_txt(c, x + w - bw - 8, y + 7, bw - 8, 20, tag.upper(), size_px=9.4, color_hex=acc["main"], slot="bold", align="center", valign="middle")
                cap = el.get("caption", "")
                cap_h = 24.0 if cap else 4.0
                pad = 8.0
                asset = assets[el["img_key"]]
                dx, dy, dw, dh = fit_contain(asset["width"], asset["height"], x + pad, y + hdr_h + 6.0, w - 2 * pad, h - hdr_h - cap_h - 10.0)
                c.drawImage(readers[el["img_key"]], dx * PT_PER_PX, _pdf_y(dy, dh), width=dw * PT_PER_PX, height=dh * PT_PER_PX, preserveAspectRatio=True, mask="auto")
                if cap:
                    _pdf_box(c, x + 4, y + h - cap_h - 2, w - 8, cap_h, PAL["surface"], None, radius_px=6)
                    _pdf_txt(c, x + 14, y + h - cap_h - 2, w - 28, cap_h, cap, size_px=11.0, color_hex=PAL["slate"], valign="middle")

            elif kind == "pillar_card":
                _pdf_box(c, x, y, w, h, acc["card"], acc["bdr"] if el.get("accent") in ("rose", "mint", "ice", "cream") else PAL["border"], border_pt=0.85, radius_px=14)
                _pdf_box(c, x, y + 14, 5, h - 28, acc["main"], None, radius_px=2.5)
                tag = el["tag"]
                tw = min(w - 28.0, max(92.0, len(tag) * 6.8 + 18.0))
                _pdf_box(c, x + 16, y + 12, tw, 21, acc["soft"], acc["bdr"], border_pt=0.6, radius_px=10)
                _pdf_txt(c, x + 18, y + 12, tw - 4, 21, tag.upper(), size_px=9.8, color_hex=acc["main"], slot="bold", align="center", valign="middle")
                _pdf_txt(c, x + 16, y + 38, w - 30, 26, el["title"], size_px=15.8, color_hex=PAL["ink"], slot="bold")
                cy_body = y + 66.0
                if el.get("lead"):
                    used = _pdf_txt(c, x + 16, cy_body, w - 30, 44, el["lead"], size_px=12.4, color_hex=PAL["body"])
                    cy_body += used + 6.0
                hi = el.get("highlight", "")
                hi_h = 28.0 if hi else 0.0
                max_by = y + h - 10.0 - hi_h
                marker = "x  " if el.get("accent") == "rose" else "+  "
                for pt_str in el.get("points") or []:
                    if not (cy_body < max_by - 12.0):
                        break
                    used = _pdf_txt(c, x + 16, cy_body, w - 30, max_by - cy_body, marker + pt_str, size_px=12.1, color_hex=PAL["body"], line_gap=1.28)
                    cy_body += used + 6.0
                if hi:
                    hy = y + h - hi_h - 8.0
                    _pdf_box(c, x + 14, hy, w - 28, hi_h, acc["soft"], acc["bdr"], border_pt=0.65, radius_px=9)
                    _pdf_txt(c, x + 22, hy, w - 44, hi_h, hi, size_px=11.3, color_hex=acc["main"], slot="bold", valign="middle")

            elif kind == "step_ribbon":
                steps = el["steps"]
                n_s = len(steps)
                gap = 18.0
                sw = (w - gap * (n_s - 1)) / float(n_s)
                for si, stp in enumerate(steps):
                    sx = x + si * (sw + gap)
                    sa = ACCENTS.get(stp.get("accent", el.get("accent", "sky")), acc)
                    _pdf_box(c, sx, y, sw, h, PAL["white"], PAL["border"], border_pt=0.8, radius_px=14)
                    _pdf_box(c, sx + 12, y, sw - 24, 4, sa["main"], None, radius_px=0)
                    _pdf_box(c, sx + 12, y + 12, 28, 28, sa["soft"], sa["main"], border_pt=1.0, oval=True)
                    _pdf_txt(c, sx + 12, y + 12, 28, 28, stp["num"], size_px=11.2, color_hex=sa["main"], slot="bold", align="center", valign="middle")
                    _pdf_txt(c, sx + 48, y + 13, sw - 58, 26, stp["title"], size_px=13.5, color_hex=PAL["ink"], slot="bold", valign="middle")
                    _pdf_txt(c, sx + 14, y + 45, sw - 26, h - 52, stp["body"], size_px=11.4, color_hex=PAL["body"])
                    if si < n_s - 1:
                        _pdf_txt(c, sx + sw + 1, y + h * 0.36, gap - 2, 24, "->", size_px=13.0, color_hex=sa["main"], slot="bold", align="center", valign="middle")

            elif kind == "metric_bars":
                _pdf_box(c, x, y, w, h, PAL["white"], PAL["border"], border_pt=0.85, radius_px=14)
                _pdf_box(c, x, y + 14, 5, h - 28, acc["main"], None, radius_px=2.5)
                tw = min(190.0, max(92.0, len(el["tag"]) * 6.6 + 18.0))
                _pdf_box(c, x + w - tw - 14, y + 12, tw, 21, acc["soft"], acc["bdr"], border_pt=0.6, radius_px=10)
                _pdf_txt(c, x + w - tw - 10, y + 12, tw - 8, 21, el["tag"].upper(), size_px=9.6, color_hex=acc["main"], slot="bold", align="center", valign="middle")
                _pdf_txt(c, x + 16, y + 11, w - tw - 36, 24, el["title"], size_px=15.2, color_hex=PAL["ink"], slot="bold", valign="middle")
                bars = el["bars"]
                fn = el.get("footnote", "")
                fn_h = 26.0 if fn else 0.0
                top_y = y + 44.0
                avail_h = (y + h - 10.0 - fn_h) - top_y
                row_h = avail_h / max(1, len(bars))
                for bi, br in enumerate(bars):
                    by = top_y + bi * row_h
                    ba = ACCENTS.get(br.get("accent", el.get("accent", "emerald")), acc)
                    _pdf_txt(c, x + 18, by, w * 0.58, 19, br["label"], size_px=12.2, color_hex=PAL["ink"], slot="bold")
                    _pdf_txt(c, x + w * 0.58, by, w * 0.42 - 18, 19, br["badge"], size_px=12.0, color_hex=ba["main"], slot="bold", align="right")
                    bar_w = w - 36.0
                    pct = max(4.0, min(100.0, float(br["pct"])))
                    _pdf_box(c, x + 18, by + 21, bar_w, 11, PAL["track"], None, radius_px=5.5)
                    _pdf_box(c, x + 18, by + 21, bar_w * (pct / 100.0), 11, ba["main"], None, radius_px=5.5)
                    if br.get("sub"):
                        _pdf_txt(c, x + 18, by + 34, bar_w, 17, br["sub"], size_px=10.6, color_hex=PAL["muted"])
                if fn:
                    fy = y + h - fn_h - 7.0
                    _pdf_box(c, x + 14, fy, w - 28, fn_h, acc["soft"], acc["bdr"], border_pt=0.6, radius_px=8)
                    _pdf_txt(c, x + 22, fy, w - 44, fn_h, fn, size_px=11.0, color_hex=acc["main"], slot="bold", valign="middle")

            elif kind == "bento_grid":
                cols = int(el["cols"])
                tiles = el["tiles"]
                rows_n = (len(tiles) + cols - 1) // cols
                gap = float(el.get("gap", 14.0))
                tw = (w - gap * (cols - 1)) / float(cols)
                th = (h - gap * (rows_n - 1)) / float(rows_n)
                for ti, tl in enumerate(tiles):
                    rc = ti // cols
                    cc = ti % cols
                    tx = x + cc * (tw + gap)
                    ty = y + rc * (th + gap)
                    ta = ACCENTS.get(tl.get("accent", "sky"), acc)
                    _pdf_box(c, tx, ty, tw, th, PAL["white"], PAL["border"], border_pt=0.8, radius_px=13)
                    _pdf_box(c, tx + 12, ty, tw - 24, 4, ta["main"], None, radius_px=0)
                    tag = tl.get("tag", "")
                    if tag:
                        pw = min(tw - 24.0, max(74.0, len(tag) * 6.5 + 16.0))
                        _pdf_box(c, tx + 12, ty + 10, pw, 19, ta["soft"], ta["bdr"], border_pt=0.55, radius_px=9.5)
                        _pdf_txt(c, tx + 14, ty + 10, pw - 4, 19, tag.upper(), size_px=9.4, color_hex=ta["main"], slot="bold", align="center", valign="middle")
                    cur_y = ty + (33.0 if tag else 12.0)
                    _pdf_txt(c, tx + 12, cur_y, tw - 24, 24, tl["title"], size_px=13.6, color_hex=PAL["ink"], slot="bold")
                    cur_y += 24.0
                    if tl.get("metric"):
                        _pdf_txt(c, tx + 12, cur_y, tw - 24, 24, tl["metric"], size_px=17.0, color_hex=ta["main"], slot="bold")
                        cur_y += 25.0
                    if tl.get("img_key"):
                        asset = assets[tl["img_key"]]
                        body_h = 54.0 if tl.get("body") else 8.0
                        img_h = max(40.0, (ty + th - body_h - 8.0) - cur_y)
                        dx, dy, dw, dh = fit_contain(asset["width"], asset["height"], tx + 10, cur_y, tw - 20, img_h)
                        c.drawImage(readers[tl["img_key"]], dx * PT_PER_PX, _pdf_y(dy, dh), width=dw * PT_PER_PX, height=dh * PT_PER_PX, preserveAspectRatio=True, mask="auto")
                        cur_y += img_h + 4.0
                    if tl.get("body"):
                        _pdf_txt(c, tx + 12, cur_y, tw - 24, max(18.0, (ty + th - 6.0) - cur_y), tl["body"], size_px=11.2, color_hex=PAL["body"])

        _pdf_box(c, 0, 868, GRID_W, 32, PAL["white"], None, radius_px=0)
        _pdf_box(c, 0, 868, GRID_W, 1, PAL["border_soft"], None, radius_px=0)
        _pdf_txt(c, 36, 872, 820, 24, "Adriti Maritime Studio v0.38.0  ·  Client Capabilities & Engineering Strengths", size_px=10.8, color_hex=PAL["muted"], valign="middle")
        _pdf_txt(c, 860, 872, 590, 24, sl.get("takeaway", "Unified Ship Hydrodynamics, Custom 3D Propeller Design & Virtual Sea Trials"), size_px=10.8, color_hex=acc_info["main"], slot="bold", align="right", valign="middle")
        _pdf_txt(c, 1464, 872, 100, 24, f"{sl['no']:02d} / 30", size_px=11.2, color_hex=PAL["ink"], slot="bold", align="right", valign="middle")
        c.showPage()

    c.save()


# ---------------------------------------------------------------------------
# Standalone Self-Contained Interactive Modern Light-Theme HTML5 Deck
# ---------------------------------------------------------------------------
def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _html_el(el: dict[str, Any], assets: dict[str, dict[str, Any]]) -> str:
    kind = el["kind"]
    x, y, w, h = float(el["x"]), float(el["y"]), float(el["w"]), float(el["h"])
    pos = f"left:{x:.1f}px;top:{y:.1f}px;width:{w:.1f}px;height:{h:.1f}px;"
    acc = ACCENTS.get(el.get("accent", "sky"), ACCENTS["sky"])

    if kind == "hero_header":
        chips = "".join(f'<span class="hero-chip">{_esc(ch)}</span>' for ch in el["chips"])
        return (
            f'<div class="el bento hero-hdr" style="{pos}">'
            f'<span class="side-pill" style="background:{acc["main"]};"></span>'
            f'<div class="hero-top">'
            f'<span class="tag-pill" style="background:{acc["soft"]};border-color:{acc["bdr"]};color:{acc["main"]};">{_esc(el["kicker"])}</span>'
            f'<span class="tag-pill" style="background:#D1FAE5;border-color:#6EE7B7;color:#047857;">ADRITI STUDIO v0.38.0</span>'
            f'</div>'
            f'<div class="hero-title">{_esc(el["title"])}</div>'
            f'<div class="hero-sub">{_esc(el["subtitle"])}</div>'
            f'<div class="hero-chips">{chips}</div>'
            f'</div>'
        )

    if kind == "stat_strip":
        items = el["items"]
        n = len(items)
        gap = 14.0
        cw = (w - gap * (n - 1)) / float(n)
        cards = []
        for i, it in enumerate(items):
            cx = i * (cw + gap)
            ia = ACCENTS.get(it.get("accent", "sky"), ACCENTS["sky"])
            cards.append(
                f'<div class="bento stat-card" style="left:{cx:.1f}px;width:{cw:.1f}px;height:{h:.1f}px;">'
                f'<span class="top-pill" style="background:{ia["main"]};"></span>'
                f'<span class="tag-pill stat-tag" style="background:{ia["soft"]};border-color:{ia["bdr"]};color:{ia["main"]};">{_esc(it["label"])}</span>'
                f'<div class="stat-val">{_esc(it["value"])}</div>'
                f'<div class="stat-sub">{_esc(it.get("sub", ""))}</div>'
                f'</div>'
            )
        return f'<div class="el" style="{pos}">' + "".join(cards) + "</div>"

    if kind == "visual_card":
        asset = assets[el["img_key"]]
        dots = (
            '<span class="win-dots"><i style="background:#FDA4AF"></i><i style="background:#FCD34D"></i><i style="background:#6EE7B7"></i></span>'
            if el.get("window_chrome")
            else f'<span class="hdr-bar" style="background:{acc["main"]};"></span>'
        )
        tag_html = (
            f'<span class="tag-pill" style="background:{acc["soft"]};border-color:{acc["bdr"]};color:{acc["main"]};">{_esc(el["tag"])}</span>'
            if el.get("tag")
            else ""
        )
        cap_html = f'<div class="vis-cap">{_esc(el["caption"])}</div>' if el.get("caption") else ""
        return (
            f'<div class="el bento vis-card" style="{pos}">'
            f'<div class="vis-hdr"><div class="vis-hdr-l">{dots}<span class="vis-title">{_esc(el["title"])}</span></div>{tag_html}</div>'
            f'<div class="vis-stage" data-zoom-src="{asset["data_uri"]}" data-zoom-cap="{_esc(el["title"] + (" — " + el["caption"] if el.get("caption") else ""))}">'
            f'<img src="{asset["data_uri"]}" alt="{_esc(el["title"])}" />'
            f'</div>'
            f'{cap_html}</div>'
        )

    if kind == "pillar_card":
        is_tinted = el.get("accent") in ("rose", "mint", "ice", "cream")
        bdr_col = acc["bdr"] if is_tinted else PAL["border"]
        lead_html = f'<p class="pil-lead">{_esc(el["lead"])}</p>' if el.get("lead") else ""
        is_rose = el.get("accent") == "rose"
        icon_ch = "&times;" if is_rose else "&#10003;"
        lis = []
        for pt_str in el.get("points") or []:
            if " — " in pt_str:
                hs, rs = pt_str.split(" — ", 1)
                txt_html = f'<strong>{_esc(hs)} &mdash;</strong> {_esc(rs)}'
            else:
                txt_html = _esc(pt_str)
            lis.append(
                f'<li><span class="pt-ic" style="background:{acc["soft"]};color:{acc["main"]};">{icon_ch}</span>'
                f'<span class="pt-tx">{txt_html}</span></li>'
            )
        ul_html = f'<ul class="pil-list">{"".join(lis)}</ul>' if lis else ""
        hi_html = (
            f'<div class="pil-hi" style="background:{acc["soft"]};border-color:{acc["bdr"]};color:{acc["main"]};">{_esc(el["highlight"])}</div>'
            if el.get("highlight")
            else ""
        )
        return (
            f'<div class="el bento pil-card" style="{pos}background:{acc["card"]};border-color:{bdr_col};">'
            f'<span class="side-pill" style="background:{acc["main"]};"></span>'
            f'<div><span class="tag-pill" style="background:{acc["soft"]};border-color:{acc["bdr"]};color:{acc["main"]};">{_esc(el["tag"])}</span>'
            f'<h3 class="pil-title">{_esc(el["title"])}</h3>{lead_html}{ul_html}</div>'
            f'{hi_html}</div>'
        )

    if kind == "step_ribbon":
        steps = el["steps"]
        n_s = len(steps)
        gap = 18.0
        sw = (w - gap * (n_s - 1)) / float(n_s)
        parts = []
        for si, stp in enumerate(steps):
            sx = si * (sw + gap)
            sa = ACCENTS.get(stp.get("accent", el.get("accent", "sky")), acc)
            parts.append(
                f'<div class="bento step-card" style="left:{sx:.1f}px;width:{sw:.1f}px;height:{h:.1f}px;">'
                f'<span class="top-pill" style="background:{sa["main"]};"></span>'
                f'<div class="step-top"><span class="step-num" style="background:{sa["soft"]};border-color:{sa["main"]};color:{sa["main"]};">{_esc(stp["num"])}</span>'
                f'<span class="step-title">{_esc(stp["title"])}</span></div>'
                f'<div class="step-body">{_esc(stp["body"])}</div>'
                f'</div>'
            )
            if si < n_s - 1:
                ax = sx + sw + 2.0
                parts.append(f'<div class="step-arr" style="left:{ax:.1f}px;width:{gap - 4:.1f}px;height:{h:.1f}px;color:{sa["main"]};">&rarr;</div>')
        return f'<div class="el" style="{pos}">' + "".join(parts) + "</div>"

    if kind == "metric_bars":
        rows_html = []
        for br in el["bars"]:
            ba = ACCENTS.get(br.get("accent", el.get("accent", "emerald")), acc)
            pct = max(4.0, min(100.0, float(br["pct"])))
            sub_html = f'<div class="mb-sub">{_esc(br["sub"])}</div>' if br.get("sub") else ""
            rows_html.append(
                f'<div class="mb-row">'
                f'<div class="mb-top"><span class="mb-lbl">{_esc(br["label"])}</span><span class="mb-bdg" style="color:{ba["main"]};">{_esc(br["badge"])}</span></div>'
                f'<div class="mb-track"><div class="mb-fill" style="width:{pct:.1f}%;background:{ba["main"]};"></div></div>'
                f'{sub_html}</div>'
            )
        fn_html = (
            f'<div class="pil-hi" style="background:{acc["soft"]};border-color:{acc["bdr"]};color:{acc["main"]};">{_esc(el["footnote"])}</div>'
            if el.get("footnote")
            else ""
        )
        return (
            f'<div class="el bento mb-card" style="{pos}">'
            f'<span class="side-pill" style="background:{acc["main"]};"></span>'
            f'<div class="mb-hdr"><span class="mb-title">{_esc(el["title"])}</span>'
            f'<span class="tag-pill" style="background:{acc["soft"]};border-color:{acc["bdr"]};color:{acc["main"]};">{_esc(el["tag"])}</span></div>'
            f'<div class="mb-list">{"".join(rows_html)}</div>'
            f'{fn_html}</div>'
        )

    if kind == "bento_grid":
        cols = int(el["cols"])
        tiles = el["tiles"]
        rows_n = (len(tiles) + cols - 1) // cols
        gap = float(el.get("gap", 14.0))
        tw = (w - gap * (cols - 1)) / float(cols)
        th = (h - gap * (rows_n - 1)) / float(rows_n)
        t_html = []
        for ti, tl in enumerate(tiles):
            rc = ti // cols
            cc = ti % cols
            tx = cc * (tw + gap)
            ty = rc * (th + gap)
            ta = ACCENTS.get(tl.get("accent", "sky"), acc)
            tag_h = (
                f'<span class="tag-pill" style="background:{ta["soft"]};border-color:{ta["bdr"]};color:{ta["main"]};align-self:flex-start;">{_esc(tl["tag"])}</span>'
                if tl.get("tag")
                else ""
            )
            met_h = f'<div class="bt-metric" style="color:{ta["main"]};">{_esc(tl["metric"])}</div>' if tl.get("metric") else ""
            img_h = ""
            if tl.get("img_key"):
                asset = assets[tl["img_key"]]
                img_h = (
                    f'<div class="bt-img vis-stage" data-zoom-src="{asset["data_uri"]}" data-zoom-cap="{_esc(tl["title"])}">'
                    f'<img src="{asset["data_uri"]}" alt="{_esc(tl["title"])}" /></div>'
                )
            body_h = f'<div class="bt-body">{_esc(tl["body"])}</div>' if tl.get("body") else ""
            t_html.append(
                f'<div class="bento bt-tile" style="left:{tx:.1f}px;top:{ty:.1f}px;width:{tw:.1f}px;height:{th:.1f}px;">'
                f'<span class="top-pill" style="background:{ta["main"]};"></span>'
                f'{tag_h}<div class="bt-title">{_esc(tl["title"])}</div>{met_h}{img_h}{body_h}</div>'
            )
        return f'<div class="el" style="{pos}">' + "".join(t_html) + "</div>"

    return ""


def export_html(slides: list[dict[str, Any]], assets: dict[str, dict[str, Any]], out_path: Path) -> None:
    sections: list[str] = []
    grid_btns: list[str] = []

    for sl in slides:
        idx = sl["no"]
        st_code = sl.get("stage_tab", "OVW")
        acc_info = ACCENTS[STAGE_ACCENT.get(st_code, "sky")]

        tabs_html = []
        for code, label, t_acc in STAGE_TABS:
            is_act = code == st_code
            ta = ACCENTS[t_acc]
            if is_act:
                tabs_html.append(
                    f'<span class="nav-pill active" style="background:{ta["soft"]};border-color:{ta["main"]};color:{ta["main"]};">{_esc(label)}</span>'
                )
            else:
                tabs_html.append(f'<span class="nav-pill">{_esc(code)}</span>')

        hdr_html = ""
        if not sl.get("custom_header"):
            hdr_html = (
                f'<header class="sl-hdr">'
                f'<div class="sl-hdr-l">'
                f'<span class="tag-pill" style="background:{acc_info["soft"]};border-color:{acc_info["bdr"]};color:{acc_info["main"]};">{_esc(sl["kicker"])}</span>'
                f'<h1>{_esc(sl["title"])}</h1>'
                f'<p>{_esc(sl["subtitle"])}</p>'
                f'</div>'
                f'<div class="sl-hdr-r">{"".join(tabs_html)}</div>'
                f'</header>'
            )

        body_html = "".join(_html_el(el, assets) for el in sl["elements"])
        ftr_html = (
            f'<footer class="sl-ftr">'
            f'<span class="ftr-l">Adriti Maritime Studio v0.38.0 &nbsp;&middot;&nbsp; Client Capabilities &amp; Engineering Strengths</span>'
            f'<span class="ftr-c" style="color:{acc_info["main"]};">{_esc(sl.get("takeaway", ""))}</span>'
            f'<span class="ftr-r">{idx:02d} / 30</span>'
            f'</footer>'
        )
        sections.append(
            f'<section class="slide" id="slide-{idx}" data-index="{idx}" data-notes="{_esc(sl["notes"])}">'
            f'<div class="top-accent"><span style="width:280px;background:{acc_info["main"]};"></span><span style="flex:1;background:#0F2942;"></span></div>'
            f'{hdr_html}{body_html}{ftr_html}</section>'
        )
        grid_btns.append(
            f'<button type="button" class="ov-card" onclick="goToSlide({idx})" style="border-top-color:{acc_info["main"]};">'
            f'<div class="ov-top"><span class="ov-num">{idx:02d}</span><span class="tag-pill" style="background:{acc_info["soft"]};border-color:{acc_info["bdr"]};color:{acc_info["main"]};">{_esc(sl["kicker"])}</span></div>'
            f'<div class="ov-title">{_esc(sl["title"])}</div>'
            f'<div class="ov-sub">{_esc(sl["subtitle"])}</div>'
            f'</button>'
        )

    doc = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8" />\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        "<title>Adriti Maritime Studio (v0.38.0) — Client Capabilities Presentation</title>\n"
        "<style>\n"
        ":root { --canvas:#F4F7FB; --ink:#0F172A; --navy:#0F2942; --body:#334155; --slate:#475569; --muted:#64748B; --bdr:#DCE4EE; --bdr-soft:#E2E8F0; --scale:1; }\n"
        "* { box-sizing:border-box; margin:0; padding:0; }\n"
        "html, body { width:100%; height:100%; background:#E9EEF5; color:var(--ink); font-family:'Segoe UI', Inter, -apple-system, BlinkMacSystemFont, Arial, sans-serif; overflow:hidden; }\n"
        "body.export-mode { background:var(--canvas); }\n"
        ".toolbar { height:46px; background:#FFFFFF; border-bottom:1px solid var(--bdr); display:flex; align-items:center; justify-content:space-between; padding:0 20px; z-index:40; position:relative; }\n"
        "body.export-mode .toolbar { display:none !important; }\n"
        ".tb-brand { font-size:13.5px; font-weight:800; color:var(--ink); letter-spacing:-0.01em; }\n"
        ".tb-nav { display:flex; align-items:center; gap:8px; }\n"
        ".tb-btn { background:#F8FAFC; color:var(--ink); border:1px solid var(--bdr); border-radius:8px; padding:5px 12px; font-size:12px; font-weight:700; cursor:pointer; transition:background 0.15s; }\n"
        ".tb-btn:hover { background:#E0F2FE; border-color:#7DD3FC; }\n"
        ".tb-count { font-size:12.5px; font-weight:800; min-width:74px; text-align:center; color:var(--ink); }\n"
        ".viewport { width:100%; height:calc(100% - 46px); display:flex; align-items:center; justify-content:center; overflow:hidden; position:relative; }\n"
        "body.export-mode .viewport { width:1600px; height:900px; display:block; }\n"
        ".stage-wrap { width:1600px; height:900px; transform:scale(var(--scale)); transform-origin:center center; background:var(--canvas); box-shadow:0 16px 44px rgba(15,23,42,0.12); position:relative; }\n"
        "body.export-mode .stage-wrap { transform:none !important; box-shadow:none !important; }\n"
        ".slide { width:1600px; height:900px; background:var(--canvas); position:absolute; inset:0; display:none; overflow:hidden; }\n"
        ".slide.active { display:block; }\n"
        ".top-accent { position:absolute; left:0; top:0; width:1600px; height:4px; display:flex; z-index:10; }\n"
        ".top-accent span { height:4px; display:block; }\n"
        ".sl-hdr { position:absolute; left:0; top:4px; width:1600px; height:82px; background:#FFFFFF; border-bottom:1px solid var(--bdr-soft); padding:8px 36px 0 36px; display:flex; justify-content:space-between; align-items:flex-start; }\n"
        ".sl-hdr-l h1 { font-size:22.5px; font-weight:800; color:var(--ink); letter-spacing:-0.015em; line-height:1.18; margin-top:3px; }\n"
        ".sl-hdr-l p { font-size:13px; color:var(--slate); margin-top:1px; }\n"
        ".sl-hdr-r { display:flex; align-items:center; gap:5px; margin-top:8px; }\n"
        ".nav-pill { display:inline-flex; align-items:center; justify-content:center; height:24px; padding:0 11px; border-radius:999px; background:#F8FAFC; border:1px solid var(--bdr); color:var(--muted); font-size:10.5px; font-weight:700; }\n"
        ".nav-pill.active { font-weight:800; border-width:1.5px; padding:0 13px; }\n"
        ".tag-pill { display:inline-flex; align-items:center; justify-content:center; border:1px solid transparent; border-radius:999px; padding:2px 11px; font-size:10px; font-weight:800; letter-spacing:0.04em; text-transform:uppercase; white-space:nowrap; }\n"
        ".sl-ftr { position:absolute; left:0; top:868px; width:1600px; height:32px; background:#FFFFFF; border-top:1px solid var(--bdr-soft); padding:0 36px; display:flex; align-items:center; justify-content:space-between; font-size:11px; }\n"
        ".ftr-l { color:var(--muted); font-weight:500; }\n"
        ".ftr-c { font-weight:800; margin-left:auto; margin-right:24px; }\n"
        ".ftr-r { color:var(--ink); font-weight:800; }\n"
        ".bento { background:#FFFFFF; border:1px solid var(--bdr); border-radius:16px; box-shadow:0 6px 20px rgba(15,23,42,0.04); overflow:hidden; }\n"
        ".el { position:absolute; }\n"
        ".side-pill { position:absolute; left:0; top:14px; bottom:14px; width:5px; border-radius:0 4px 4px 0; }\n"
        ".top-pill { position:absolute; left:16px; right:16px; top:0; height:4px; border-radius:0 0 4px 4px; }\n"
        ".hero-hdr { padding:16px 26px; display:flex; flex-direction:column; justify-content:space-between; }\n"
        ".hero-top { display:flex; align-items:center; justify-content:space-between; }\n"
        ".hero-title { font-size:31px; font-weight:800; color:var(--ink); letter-spacing:-0.02em; line-height:1.14; }\n"
        ".hero-sub { font-size:15.5px; color:var(--slate); font-weight:500; }\n"
        ".hero-chips { display:flex; flex-wrap:wrap; gap:9px; }\n"
        ".hero-chip { background:#F8FAFC; border:1px solid var(--bdr); color:var(--navy); font-size:11.3px; font-weight:700; padding:4px 13px; border-radius:999px; }\n"
        ".stat-card { position:absolute; top:0; padding:11px 14px; display:flex; flex-direction:column; justify-content:space-between; }\n"
        ".stat-tag { align-self:flex-start; }\n"
        ".stat-val { font-size:22.5px; font-weight:800; color:var(--ink); letter-spacing:-0.015em; line-height:1.15; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }\n"
        ".stat-sub { font-size:11.3px; color:var(--slate); font-weight:500; line-height:1.25; }\n"
        ".vis-card { display:flex; flex-direction:column; }\n"
        ".vis-hdr { height:35px; min-height:35px; background:#F8FAFC; border-bottom:1px solid var(--bdr-soft); padding:0 12px; display:flex; align-items:center; justify-content:space-between; gap:8px; }\n"
        ".vis-hdr-l { display:flex; align-items:center; gap:9px; min-width:0; }\n"
        ".win-dots { display:inline-flex; gap:5px; align-items:center; }\n"
        ".win-dots i { width:9px; height:9px; border-radius:50%; display:inline-block; }\n"
        ".hdr-bar { width:5px; height:16px; border-radius:3px; display:inline-block; flex-shrink:0; }\n"
        ".vis-title { font-size:13.2px; font-weight:800; color:var(--ink); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }\n"
        ".vis-stage { flex:1; min-height:0; padding:8px; display:flex; align-items:center; justify-content:center; background:#FFFFFF; cursor:zoom-in; }\n"
        ".vis-stage img { max-width:100%; max-height:100%; width:auto; height:auto; object-fit:contain; display:block; border-radius:6px; }\n"
        ".vis-cap { height:25px; min-height:25px; background:#F8FAFC; border-top:1px solid var(--bdr-soft); padding:0 14px; display:flex; align-items:center; font-size:11.2px; color:var(--slate); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }\n"
        ".pil-card { padding:13px 18px 13px 20px; display:flex; flex-direction:column; justify-content:space-between; }\n"
        ".pil-title { font-size:16.2px; font-weight:800; color:var(--ink); letter-spacing:-0.01em; margin-top:7px; line-height:1.22; }\n"
        ".pil-lead { font-size:12.5px; color:var(--body); line-height:1.36; margin-top:5px; }\n"
        ".pil-list { list-style:none; display:flex; flex-direction:column; gap:7px; margin-top:8px; }\n"
        ".pil-list li { display:flex; align-items:flex-start; gap:8px; font-size:12.2px; color:var(--body); line-height:1.34; }\n"
        ".pt-ic { width:18px; height:18px; border-radius:50%; display:inline-flex; align-items:center; justify-content:center; font-size:10.5px; font-weight:900; flex-shrink:0; margin-top:1px; }\n"
        ".pt-tx strong { color:var(--ink); font-weight:800; }\n"
        ".pil-hi { border:1px solid transparent; border-radius:10px; padding:6px 12px; font-size:11.4px; font-weight:800; line-height:1.25; margin-top:6px; }\n"
        ".step-card { position:absolute; top:0; padding:12px 14px; display:flex; flex-direction:column; gap:7px; }\n"
        ".step-top { display:flex; align-items:center; gap:9px; }\n"
        ".step-num { width:28px; height:28px; border-radius:50%; border:1.5px solid transparent; display:inline-flex; align-items:center; justify-content:center; font-size:11.5px; font-weight:800; flex-shrink:0; }\n"
        ".step-title { font-size:13.8px; font-weight:800; color:var(--ink); line-height:1.2; }\n"
        ".step-body { font-size:11.6px; color:var(--body); line-height:1.34; }\n"
        ".step-arr { position:absolute; top:0; display:flex; align-items:center; justify-content:center; font-size:18px; font-weight:900; }\n"
        ".mb-card { padding:13px 18px 13px 20px; display:flex; flex-direction:column; justify-content:space-between; }\n"
        ".mb-hdr { display:flex; align-items:center; justify-content:space-between; gap:8px; }\n"
        ".mb-title { font-size:15.5px; font-weight:800; color:var(--ink); }\n"
        ".mb-list { flex:1; display:flex; flex-direction:column; justify-content:space-around; padding:6px 0; }\n"
        ".mb-row { display:flex; flex-direction:column; gap:4px; }\n"
        ".mb-top { display:flex; align-items:baseline; justify-content:space-between; gap:8px; }\n"
        ".mb-lbl { font-size:12.4px; font-weight:800; color:var(--ink); }\n"
        ".mb-bdg { font-size:12.2px; font-weight:800; }\n"
        ".mb-track { width:100%; height:11px; background:#E8EEF5; border-radius:999px; overflow:hidden; }\n"
        ".mb-fill { height:100%; border-radius:999px; }\n"
        ".mb-sub { font-size:10.8px; color:var(--muted); }\n"
        ".bt-tile { position:absolute; padding:12px 14px; display:flex; flex-direction:column; gap:5px; }\n"
        ".bt-title { font-size:13.8px; font-weight:800; color:var(--ink); line-height:1.22; }\n"
        ".bt-metric { font-size:17.5px; font-weight:800; letter-spacing:-0.01em; line-height:1.18; }\n"
        ".bt-img { flex:1; min-height:50px; padding:4px; }\n"
        ".bt-body { font-size:11.4px; color:var(--body); line-height:1.32; }\n"
        ".drawer { position:fixed; inset:46px 0 0 0; background:rgba(244,247,251,0.98); z-index:60; display:none; overflow-y:auto; padding:24px 32px; border-top:1px solid var(--bdr); }\n"
        ".drawer.open { display:block; }\n"
        ".ov-grid { display:grid; grid-template-columns:repeat(5, minmax(0, 1fr)); gap:12px; max-width:1540px; margin:0 auto; }\n"
        ".ov-card { background:#FFFFFF; border:1px solid var(--bdr); border-top:4px solid #0284C7; border-radius:12px; padding:11px 13px; text-align:left; cursor:pointer; display:flex; flex-direction:column; gap:5px; box-shadow:0 4px 12px rgba(15,23,42,0.04); }\n"
        ".ov-card:hover { background:#F0F9FF; }\n"
        ".ov-top { display:flex; justify-content:space-between; align-items:center; gap:6px; }\n"
        ".ov-num { font-size:11.5px; font-weight:800; color:var(--ink); }\n"
        ".ov-title { font-size:12px; font-weight:800; color:var(--ink); line-height:1.25; }\n"
        ".ov-sub { font-size:10.8px; color:var(--slate); line-height:1.25; }\n"
        ".notes-bar { position:fixed; left:24px; right:24px; bottom:14px; background:#FFFFFF; border:1px solid var(--bdr); border-left:5px solid #0284C7; box-shadow:0 10px 28px rgba(15,23,42,0.14); padding:11px 16px; border-radius:12px; z-index:55; display:none; font-size:12.5px; color:var(--body); line-height:1.42; }\n"
        ".notes-bar.open { display:block; }\n"
        ".lightbox { position:fixed; inset:0; background:rgba(248,250,252,0.96); z-index:80; display:none; flex-direction:column; align-items:center; justify-content:center; padding:24px; cursor:zoom-out; }\n"
        ".lightbox.open { display:flex; }\n"
        ".lightbox img { max-width:94vw; max-height:84vh; object-fit:contain; border:1px solid var(--bdr); border-radius:12px; background:#FFFFFF; box-shadow:0 16px 44px rgba(15,23,42,0.14); }\n"
        ".lightbox-cap { margin-top:12px; font-size:13px; font-weight:800; color:var(--ink); background:#FFFFFF; border:1px solid var(--bdr); padding:6px 18px; border-radius:999px; }\n"
        "@media print {\n"
        "  @page { size: 1600px 900px; margin: 0; }\n"
        "  html, body { width:1600px; height:auto; overflow:visible !important; background:var(--canvas) !important; }\n"
        "  .toolbar, .drawer, .notes-bar, .lightbox { display:none !important; }\n"
        "  .viewport { width:1600px; height:auto; display:block; overflow:visible !important; }\n"
        "  .stage-wrap { width:1600px; height:auto; transform:none !important; box-shadow:none !important; }\n"
        "  .slide { position:relative !important; display:block !important; page-break-after:always; break-after:page; }\n"
        "}\n"
        "</style>\n</head>\n<body>\n"
        '<div class="toolbar">'
        '<div class="tb-brand">Adriti Maritime Studio (v0.38.0) &mdash; Client Capabilities &amp; Strengths</div>'
        '<div class="tb-nav">'
        '<button type="button" class="tb-btn" onclick="prevSlide()">&larr; Prev</button>'
        '<span class="tb-count" id="tb-count">01 / 30</span>'
        '<button type="button" class="tb-btn" onclick="nextSlide()">Next &rarr;</button>'
        '<button type="button" class="tb-btn" onclick="toggleGrid()">All 30 Slides</button>'
        '<button type="button" class="tb-btn" onclick="toggleNotes()">Presenter Notes</button>'
        '<button type="button" class="tb-btn" onclick="window.print()">Print / PDF</button>'
        "</div></div>\n"
        '<div class="viewport"><div class="stage-wrap">\n'
        + "\n".join(sections)
        + "\n</div></div>\n"
        '<div class="drawer" id="drawer"><div class="ov-grid">'
        + "".join(grid_btns)
        + "</div></div>\n"
        '<div class="notes-bar" id="notes-bar"></div>\n'
        '<div class="lightbox" id="lightbox" onclick="closeLb()"><img id="lb-img" src="" alt="Preview" /><div class="lightbox-cap" id="lb-cap"></div></div>\n'
        "<script>\n"
        "(function(){\n"
        "  var total = 30;\n"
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
        "    var sc = Math.min((window.innerWidth - 28) / 1600, (window.innerHeight - 66) / 900);\n"
        "    document.documentElement.style.setProperty('--scale', String(Math.max(0.2, sc)));\n"
        "  }\n"
        "  window.goToSlide = function(n) {\n"
        "    cur = Math.max(1, Math.min(total, n));\n"
        "    var list = document.querySelectorAll('.slide');\n"
        "    for (var i = 0; i < list.length; i++) {\n"
        "      list[i].classList.toggle('active', (i + 1) === cur);\n"
        "    }\n"
        "    var c = document.getElementById('tb-count');\n"
        "    if (c) c.textContent = (cur < 10 ? '0' + cur : String(cur)) + ' / ' + total;\n"
        "    var act = document.getElementById('slide-' + cur);\n"
        "    var nb = document.getElementById('notes-bar');\n"
        "    if (nb && act) nb.textContent = act.getAttribute('data-notes') || '';\n"
        "    var dr = document.getElementById('drawer');\n"
        "    if (dr) dr.classList.remove('open');\n"
        "  };\n"
        "  window.nextSlide = function() { window.goToSlide(cur + 1); };\n"
        "  window.prevSlide = function() { window.goToSlide(cur - 1); };\n"
        "  window.toggleGrid = function() { document.getElementById('drawer').classList.toggle('open'); };\n"
        "  window.toggleNotes = function() { document.getElementById('notes-bar').classList.toggle('open'); };\n"
        "  window.closeLb = function() { document.getElementById('lightbox').classList.remove('open'); };\n"
        "  var boxes = document.querySelectorAll('.vis-stage');\n"
        "  for (var j = 0; j < boxes.length; j++) {\n"
        "    boxes[j].addEventListener('click', function() {\n"
        "      document.getElementById('lb-img').src = this.getAttribute('data-zoom-src');\n"
        "      document.getElementById('lb-cap').textContent = this.getAttribute('data-zoom-cap') || '';\n"
        "      document.getElementById('lightbox').classList.add('open');\n"
        "    });\n"
        "  }\n"
        "  window.addEventListener('keydown', function(e) {\n"
        "    if (e.key === 'Escape') { window.closeLb(); document.getElementById('drawer').classList.remove('open'); return; }\n"
        "    if (e.key === 'ArrowRight' || e.key === 'PageDown' || e.key === ' ') { e.preventDefault(); window.nextSlide(); }\n"
        "    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') { e.preventDefault(); window.prevSlide(); }\n"
        "    else if (e.key === 'Home') { e.preventDefault(); window.goToSlide(1); }\n"
        "    else if (e.key === 'End') { e.preventDefault(); window.goToSlide(total); }\n"
        "    else if (e.key === 'g' || e.key === 'G') { window.toggleGrid(); }\n"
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
# Headless Browser 1600x900 PNG Slide Exporter
# ---------------------------------------------------------------------------
def render_slides_png(html_path: Path, slides_png_dir: Path) -> list[Path]:
    browsers = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    browser = next((p for p in browsers if p.exists()), None)
    if browser is None:
        raise RuntimeError("No Chromium browser found for 1600x900 PNG export")
    slides_png_dir.mkdir(parents=True, exist_ok=True)
    base_uri = html_path.resolve().as_uri()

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

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        return sorted(pool.map(_shot, range(1, 31)))


# ---------------------------------------------------------------------------
# 30 Modern Client-Oriented, Equation-Free Slides (8 Distinct Bento Layouts)
# ---------------------------------------------------------------------------
def build_slides_part1() -> list[dict[str, Any]]:
    slides: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # SLIDE 01 [Layout A] — Asymmetric Hero Cover + Floating Outcome Ribbon
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 1,
            "custom_header": True,
            "stage_tab": "OVW",
            "kicker": "Unified Naval Architecture & Propulsion Platform",
            "title": "Adriti Maritime Studio (v0.38.0)",
            "subtitle": "From 3D Ship Hull CAD to Custom-Engineered Propeller & Virtual Sea Trials in One Modern Workspace",
            "takeaway": "100% On-Premise Engineering Studio · Proven Within 0.35% to 4.24% of Physical Towing Tanks",
            "elements": [
                hero_header(
                    36,
                    16,
                    1528,
                    168,
                    "UNIFIED SHIP HYDRODYNAMICS · CUSTOM 3D PROPELLER DESIGN · VIRTUAL SEA TRIALS",
                    "Adriti Maritime Studio (v0.38.0)",
                    "Design quieter, stronger, fuel-saving ship propulsion systems from raw 3D hull geometry to manufacturing-ready foundry CAD — in hours instead of weeks.",
                    [
                        "01 · Hull Buoyancy & Stability",
                        "02 · Virtual Towing Tank",
                        "03 · Custom 3D Propeller & Hub",
                        "04 · Hull-Propeller Speed Match",
                        "05 · Virtual Sea Trials",
                        "06 · Safety Gates & Foundry CAD",
                    ],
                    accent="sky",
                ),
                pillar_card(
                    36,
                    198,
                    616,
                    514,
                    "WHY SHIPYARDS & NAVAL TEAMS CHOOSE ADRITI",
                    "One Connected Platform Instead of Six Disconnected Tools",
                    "Traditional ship and propeller design bounces files across separate hull, CFD, blade, stress, and sea-trial specialists. Adriti brings the entire engineering chain under one roof.",
                    [
                        "Custom-Fit to Every Ship's Real Wake — Shapes each 3D blade directly around the true swirling water flow behind your specific hull.",
                        "Built for Sprint Power & Quiet Cruise Together — Balances full-speed structural strength with ultra-low vibration and underwater stealth.",
                        "Zero Guesswork, Zero Canned Templates — Automatically screens open propellers, ducted tug nozzles, boss-cap fins, curved tips, and pumpjets.",
                        "Direct to Class Approval & 5-Axis CNC — Delivers watertight 3D casting CAD, precision inspection tables, and complete technical dossiers in one click.",
                    ],
                    accent="sky",
                    highlight="Reference Showcase: 142 m Twin-Shaft Vessel (8,646 Tonnes · 20-Knot Cruise / 29.7-Knot Sprint)",
                ),
                visual_card(
                    668,
                    198,
                    896,
                    300,
                    "Adriti Studio v0.38.0 — Live 3D Stern Propulsion & Automatic Shipyard Envelope",
                    "ui_stage3",
                    "Interactive 3D twin-propeller stern view with automatic sprint/cruise sizing and ranked architecture comparison.",
                    tag="Live Studio Workspace",
                    accent="sky",
                    window_chrome=True,
                ),
                visual_card(
                    668,
                    510,
                    440,
                    202,
                    "Custom 5-Blade Bronze Rotor",
                    "hero_cpp_rotor",
                    "True-to-life 3D blade, root fillet & bolted hub.",
                    tag="3D Manufacturing CAD",
                    accent="bronze",
                ),
                visual_card(
                    1124,
                    510,
                    440,
                    202,
                    "Full-Scale Virtual Towing Tank",
                    "hero_kelvin",
                    "Solved 3D bow and stern wave pattern at 20 knots.",
                    tag="3D Wave Simulation",
                    accent="indigo",
                ),
                stat_strip(
                    36,
                    726,
                    1528,
                    130,
                    [
                        {"label": "Tank-Tested Accuracy", "value": "0.35% – 4.24%", "sub": "Verified across 4 international physical test basins", "accent": "emerald"},
                        {"label": "Retrofit Efficiency Gain", "value": "+20.4% Gain", "sub": "Saves 8.05 tonnes of fuel per day on 142 m ship", "accent": "teal"},
                        {"label": "Stern Vibration Cut", "value": "-93.2% Pulse", "sub": "Drops hull pressure pulse from 13.21 to 0.90 kPa", "accent": "sky"},
                        {"label": "Multi-Speed CPP Fuel", "value": "+33.4% Saved", "sub": "Smart variable-RPM pitch schedule vs fixed RPM", "accent": "bronze"},
                        {"label": "Shipyard Deliverables", "value": "16+ Ready Files", "sub": "3D STEP CAD, inspection tables, 4 reports & simulators", "accent": "violet"},
                    ],
                ),
            ],
            "notes": (
                "Slide 01 introduces Adriti Maritime Studio v0.38.0 from a client and decision-maker perspective. "
                "It shows what the platform accomplishes: taking a raw 3D ship hull all the way to a custom-engineered 3D propeller, "
                "verified engine power, virtual sea trials, and manufacturing-ready foundry CAD inside one connected, air-gapped workspace."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 02 [Layout B] — Split Legacy vs. Adriti Contrast + Visual Bars
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 2,
            "stage_tab": "OVW",
            "kicker": "The Business & Engineering Problem We Solve",
            "title": "Why Shipyards Switch: Ending Disconnected Engineering Silos",
            "subtitle": "Replacing weeks of manual file translations and late sea-trial surprises with one seamless, error-free workflow",
            "takeaway": "Compress Propulsion Design Cycles From Weeks to Hours With Zero Manual Handoff Errors",
            "elements": [
                pillar_card(
                    36,
                    98,
                    496,
                    456,
                    "TRADITIONAL FRAGMENTED PROCESS",
                    "Six Separate Tools & Manual File Handoffs",
                    "Most marine teams still stitch together separate software for hull stability, CFD drag, blade lofting, stress checks, and maneuvering.",
                    [
                        "Weeks Lost in File Translation — Engineers spend more time repairing CAD and re-typing spreadsheets than improving ship performance.",
                        "Oversimplified Stern Flow — Passing a single average wake number hides stern flow spikes, leading to unexpected vibration at sea trials.",
                        "Single-Speed Compromise — Designing only for cruise risks blade overload at flank speed; designing only for sprint wastes daily fuel.",
                        "Out-of-Sync Reports — When draft or speed changes late in a bid, downstream stress and fuel numbers silently become outdated.",
                    ],
                    accent="rose",
                    highlight="Result: Slow tender turnaround, conservative margins, and costly sea-trial fixes.",
                ),
                pillar_card(
                    548,
                    98,
                    500,
                    456,
                    "THE ADRITI STUDIO BREAKTHROUGH",
                    "One Automated, Physics-Connected Workspace",
                    "Adriti connects hull hydrodynamics, custom 3D propeller shaping, structural safety, and sea trials into one continuous digital thread.",
                    [
                        "Direct 3D Flow-to-Blade Link — The exact 3D swirling water flow behind your hull feeds directly into custom blade shaping.",
                        "Dual-Speed Protection Built In — Automatically satisfies full-sprint structural strength and quiet-cruise efficiency on the same rotor.",
                        "One-Click Optimization & Safety Gates — Every candidate blade is automatically checked for cavitation, noise, stress, and clearance.",
                        "Tamper-Proof Change Tracking — Any hull or speed edit automatically alerts downstream stages so outdated reports never ship.",
                    ],
                    accent="mint",
                    highlight="Result: Faster bids, lower fuel burn, quieter hulls, and first-time-right sea trials.",
                ),
                visual_card(
                    1064,
                    98,
                    500,
                    456,
                    "Legacy Stock vs. Adriti Custom Rotor",
                    "hero_before_after",
                    "Side-by-side 3D comparison on identical 142 m ship stern flow.",
                    tag="Before vs After",
                    accent="teal",
                ),
                metric_bars(
                    36,
                    568,
                    1528,
                    286,
                    "Measured Impact Across Design Speed, Accuracy & Ship Performance",
                    "KEY STRENGTHS AT A GLANCE",
                    [
                        {
                            "label": "Stern Hull Vibration Pressure (142 m Twin-Shaft Ship)",
                            "badge": "-93.2% Vibration Reduction (13.21 to 0.90 kPa)",
                            "pct": 93,
                            "sub": "Eliminates severe aft-deck vibration and meets strict naval & passenger comfort limits",
                            "accent": "emerald",
                        },
                        {
                            "label": "Open-Water Propeller Efficiency (Equal Ship Thrust)",
                            "badge": "+20.4% Relative Gain (55.3% to 66.6%)",
                            "pct": 84,
                            "sub": "Cuts main-engine service power by 1,633 kW and saves 8.05 tonnes of fuel every day at sea",
                            "accent": "sky",
                        },
                        {
                            "label": "Agreement With Physical Towing-Tank Measurements",
                            "badge": "95.8% to 99.65% Match Across 4 International Tanks",
                            "pct": 98,
                            "sub": "Gives shipowners and classification reviewers physical-basin confidence before cutting steel",
                            "accent": "teal",
                        },
                    ],
                    accent="sky",
                ),
            ],
            "notes": (
                "Slide 02 contrasts the traditional fragmented 6-tool marine workflow against Adriti Studio. "
                "Decision-makers immediately see why disconnected spreadsheets and single-number wake averages cause vibration and fuel penalties, "
                "and how Adriti's unified digital thread delivers +20.4% relative propeller efficiency and -93.2% hull vibration reduction."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 03 [Layout C] — Connected 6-Step Workflow + Live Studio Hub
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 3,
            "stage_tab": "OVW",
            "kicker": "How Adriti Studio Works End to End",
            "title": "Six Seamless Steps From Raw 3D Hull CAD to Shipyard Deliverables",
            "subtitle": "Guided 1-click automation for rapid tender bids, paired with deep interactive controls for senior naval architects",
            "takeaway": "Every Stage Feeds the Next Automatically — With Built-In Change Tracking From Start to Finish",
            "elements": [
                step_ribbon(
                    36,
                    98,
                    1528,
                    196,
                    [
                        {
                            "num": "01",
                            "title": "Hull & Stability",
                            "body": "Import 3D hull CAD, verify watertightness, displacement, appendage drag & roll stability.",
                            "accent": "cyan",
                        },
                        {
                            "num": "02",
                            "title": "Virtual Tow-Tank",
                            "body": "Simulate full-scale water & wave drag, dynamic squat, and 3D swirling stern flow.",
                            "accent": "indigo",
                        },
                        {
                            "num": "03",
                            "title": "3D Propeller",
                            "body": "Auto-screen systems and sculpt a quiet, high-strength 3D blade, hub, fin & rudder.",
                            "accent": "teal",
                        },
                        {
                            "num": "04",
                            "title": "Power & Fuel",
                            "body": "Run propeller behind the hull to lock exact shaft RPM, engine MW & daily fuel burn.",
                            "accent": "emerald",
                        },
                        {
                            "num": "05",
                            "title": "Sea Trials",
                            "body": "Test IMO turning circles, zig-zags, emergency crash-stops & rough-sea operability.",
                            "accent": "violet",
                        },
                        {
                            "num": "06",
                            "title": "Audit & CAD",
                            "body": "Pass 5 independent safety gates and export 3D foundry STEP CAD & class dossiers.",
                            "accent": "bronze",
                        },
                    ],
                    accent="sky",
                ),
                pillar_card(
                    36,
                    310,
                    696,
                    544,
                    "HOW YOUR TEAM USES IT DAY TO DAY",
                    "Effortless Automation With Total Engineering Transparency",
                    "Whether evaluating a 48-hour shipyard tender or finalizing contract design, Adriti adapts to the user's workflow.",
                    [
                        "Guided One-Click Auto-Design — Press 'Auto-Design Best Propulsion System' to run Stages 1 through 6 unattended with smart shipyard defaults.",
                        "Interactive Expert Mode — Fine-tune blade curves, controllable-pitch schedules, nozzle profiles, and rudder twist with live 3D visual feedback.",
                        "Automatic Digital Seal on Every Step — Each stage stamps a digital fingerprint on its results. Change hull draft in Stage 1, and Stages 2–6 immediately prompt to refresh.",
                        "Clear Fidelity Tier Badges — Every metric clearly states whether it came from rapid preliminary screening, 3D surface-panel analysis, or full 3D viscous CFD.",
                    ],
                    accent="sky",
                    highlight="Key Strength: Junior engineers run safe, guided workflows while chief naval architects retain full control.",
                ),
                visual_card(
                    748,
                    310,
                    816,
                    544,
                    "Stage 6 Engineering Hub — Live Change-Tracking & One-Click Deliverable Center",
                    "ui_stage6",
                    "Centralized hub showing green verified stage seals, inline technical reports, and instant CAD/PDF/simulator export buttons.",
                    tag="Connected Digital Thread",
                    accent="bronze",
                    window_chrome=True,
                ),
            ],
            "notes": (
                "Slide 03 walks clients through how Adriti Studio operates across its six connected stages. "
                "Teams can either launch a guided 1-click end-to-end run for rapid tender screening or step into interactive expert controls at any stage, "
                "backed by automatic digital fingerprints that guarantee no report is ever exported from stale upstream inputs."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 04 [Layout D] — Magazine 4-Card Physical Tank Benchmark Grid
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 4,
            "stage_tab": "OVW",
            "kicker": "Proven Accuracy You Can Trust",
            "title": "Validated Against Real Physical Towing Tanks Around the World",
            "subtitle": "Blind validation across four international benchmark experiments — matching physical basin measurements within 0.35% to 4.24%",
            "takeaway": "All Four International Benchmarks Pass Strict 5% Physical Towing-Tank Tolerance",
            "elements": [
                stat_strip(
                    36,
                    98,
                    1528,
                    108,
                    [
                        {"label": "Hull Wave & Drag Tank", "value": "0.35% Drag Match", "sub": "University of Tokyo Wigley hull physical tow basin", "accent": "emerald"},
                        {"label": "Open-Water Propeller", "value": "1.43% Efficiency Match", "sub": "US Navy DTNSRDC Propeller 4119 tank benchmark", "accent": "sky"},
                        {"label": "Ducted Tug Nozzle", "value": "0.42% Heavy-Tow Match", "sub": "MARIN Netherlands Ka 4-70 in Kort 19A nozzle", "accent": "teal"},
                        {"label": "5-Blade Skewed CPP", "value": "Under 3.5% Match", "sub": "SVA Potsdam Germany VP1304 controllable-pitch test", "accent": "violet"},
                    ],
                ),
                bento_grid(
                    36,
                    220,
                    1528,
                    634,
                    cols=4,
                    tiles=[
                        {
                            "tag": "BENCHMARK 01 · JAPAN",
                            "title": "Tokyo Wigley Ship Hull Basin",
                            "metric": "99.65% Drag Agreement",
                            "img_key": "bench_wigley",
                            "body": "Captures bow wave height, shoulder trough, skin friction, and total hull drag within 0.35% across 704,262 3D cells.",
                            "accent": "emerald",
                        },
                        {
                            "tag": "BENCHMARK 02 · USA",
                            "title": "US Navy DTMB 4119 Propeller",
                            "metric": "98.6% Efficiency Match",
                            "img_key": "bench_p4119",
                            "body": "Matches physical rotating-arm thrust (-1.74%) and efficiency (+1.43%) across light, design, and heavy operating loads.",
                            "accent": "sky",
                        },
                        {
                            "tag": "BENCHMARK 03 · NETHERLANDS",
                            "title": "MARIN Ka 4-70 + Kort 19A Nozzle",
                            "metric": "99.58% Tow Thrust Match",
                            "img_key": "bench_ka470",
                            "body": "Resolves exact blade-tip-to-shroud gap flow, matching heavy towing thrust (-0.42%) and static bollard torque (+0.33%).",
                            "accent": "teal",
                        },
                        {
                            "tag": "BENCHMARK 04 · GERMANY",
                            "title": "SVA Potsdam VP1304 5-Blade CPP",
                            "metric": "Under 3.5% Across Curve",
                            "img_key": "universal_gallery",
                            "body": "Validates Adriti's rapid 3D blade-surface solver on a modern high-skew 5-blade controllable-pitch marine rotor.",
                            "accent": "violet",
                        },
                    ],
                ),
            ],
            "notes": (
                "Slide 04 gives shipowners, yards, and classification societies hard proof that Adriti's simulations match real-world water. "
                "Across four famous physical test-tank benchmarks in Japan, the United States, the Netherlands, and Germany, Adriti matches physical "
                "force, torque, wave profile, and efficiency measurements within 0.35% to 4.24%."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 05 [Layout E] — Stage 1A: 3D Hull Import & Buoyancy Intelligence
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 5,
            "stage_tab": "S1",
            "kicker": "Stage 1A · Smart 3D Hull Onboarding",
            "title": "Instant 3D Hull Import, Buoyancy & Displacement Intelligence",
            "subtitle": "Drop in any raw 3D ship CAD file and receive exact displacement, trim balance, and hull-form diagnostics in seconds",
            "takeaway": "142.0 m Showcase Hull Verified Instantly: 8,646.4 Tonnes Displacement · 2,885 sq m Wetted Surface",
            "elements": [
                visual_card(
                    36,
                    98,
                    872,
                    456,
                    "Stage 1 Workspace — Live 3D Hull Inspection, Scale Selector & Fleet Comparison",
                    "ui_stage1",
                    "Automatic bow/stern orientation, full-scale vs model-scale toggle, principal dimensions, and submerged area curve.",
                    tag="Stage 1 Live UI",
                    accent="cyan",
                    window_chrome=True,
                ),
                visual_card(
                    36,
                    568,
                    872,
                    286,
                    "Complete Multi-Draft Buoyancy & Immersion Atlas",
                    "hydro_curves",
                    "Automatically traces displacement, buoyancy center, and immersion tonnage from keel to deep-load draft.",
                    tag="All-Draft Curves",
                    accent="cyan",
                ),
                pillar_card(
                    924,
                    98,
                    640,
                    242,
                    "WHAT IT DOES",
                    "Turns Raw Ship CAD Into Certified Naval Hydrostatics",
                    "Reads STEP, IGES, STL, or OBJ hull files directly, checks that the 3D shell is watertight, and computes exact submerged volume, displacement, and hull fineness.",
                    [
                        "Detects sonar domes, bulbous bows, and immersed transoms automatically.",
                        "Benchmarks your hull drag potential against peer vessels of the same class.",
                    ],
                    accent="cyan",
                ),
                pillar_card(
                    924,
                    354,
                    640,
                    242,
                    "HOW IT WORKS",
                    "Zero Manual Station Cutting or Unit Headaches",
                    "Select your design draft and operating speed — Adriti auto-detects meters vs millimeters, aligns coordinate axes, and integrates directly over the true 3D curved hull.",
                    [
                        "Switch seamlessly between 1:1 Full-Scale Sea Trial and Model-Basin Scale.",
                        "Highlights submerged volume distribution along the ship to spot wave humps early.",
                    ],
                    accent="sky",
                ),
                pillar_card(
                    924,
                    610,
                    640,
                    244,
                    "KEY STRENGTH",
                    "Eliminates Early CAD & Displacement Errors",
                    "Catches open gaps, flipped normals, or center-of-gravity mismatches in the first 30 seconds — before a single hour of CFD simulation is spent.",
                    [
                        "142.0 m Length · 19.06 m Beam · 6.15 m Draft · 8,646.4 Tonnes Verified.",
                    ],
                    accent="emerald",
                    highlight="Strength: True 3D surface accuracy without legacy 20-station approximation drift.",
                ),
            ],
            "notes": (
                "Slide 05 showcases Stage 1A: 3D hull import and buoyancy intelligence. Naval architects simply open a 3D hull file; "
                "Adriti automatically verifies watertight geometry, detects units and bow orientation, computes exact 8,646.4-tonne displacement "
                "across all drafts, and benchmarks hull fineness against peer vessels."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 06 [Layout F] — Stage 1B: Appendages & All-Angle Roll Stability
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 6,
            "stage_tab": "S1",
            "kicker": "Stage 1B · Real-World Appendages & Capsize Safety",
            "title": "Appendage Drag Accounting & All-Angle Roll Stability Assurance",
            "subtitle": "Accounting for rudders, shafts, struts & bilge keels while proving IMO intact roll safety all the way to 90 degrees heel",
            "takeaway": "2.00 m Initial Stability Margin · IMO Capsize Criteria Certified · +76.3% Roll Damping From Bilge Keels & Fins",
            "elements": [
                step_ribbon(
                    36,
                    98,
                    1528,
                    152,
                    [
                        {
                            "num": "01",
                            "title": "Toggle Real Hull Appendages",
                            "body": "Enable twin V-struts, exposed shafts, bilge keels, active stabilizer fins, and rudders with one click — no complex CAD re-meshing needed.",
                            "accent": "cyan",
                        },
                        {
                            "num": "02",
                            "title": "Simulate 0 to 90 Deg Roll Heel",
                            "body": "Tilts the true 3D ship hull across steep heel angles while allowing natural vertical heave so displaced water volume stays exact.",
                            "accent": "sky",
                        },
                        {
                            "num": "03",
                            "title": "Certify Drag & IMO Safety",
                            "body": "Quantifies exact added appendage resistance (+20.5 kN), roll-damping boost (+76.3%), and automatic IMO intact stability pass/fail.",
                            "accent": "emerald",
                        },
                    ],
                    accent="cyan",
                ),
                visual_card(
                    36,
                    266,
                    754,
                    444,
                    "Automatic 3-View Hull & Stern Disk Verification",
                    "hull_views",
                    "Profile, waterplane, and body-plan stations confirming bow dome, flat-of-bottom, and twin propeller planes.",
                    tag="3-View Blueprint",
                    accent="cyan",
                ),
                visual_card(
                    810,
                    266,
                    754,
                    444,
                    "Large-Angle Roll Righting Curve & Deck-Edge Immersion Margin",
                    "stability_gz",
                    "Strong positive righting lever peaking at 1.41 m near 50 deg heel — exceeding every IMO intact stability threshold.",
                    tag="IMO Roll Safety",
                    accent="emerald",
                ),
                stat_strip(
                    36,
                    724,
                    1528,
                    130,
                    [
                        {"label": "Initial Stability Margin", "value": "2.00 m Margin", "sub": "Over 13x above the 0.15 m IMO minimum requirement", "accent": "emerald"},
                        {"label": "Peak Roll Recovery", "value": "1.41 m @ 50 Deg", "sub": "Deck edge stays dry up to 34.8 deg heel angle", "accent": "cyan"},
                        {"label": "Full Appendage Drag", "value": "+20.5 kN (+3.9%)", "sub": "Struts, shafts, bilge keels & twin rudders accounted for", "accent": "sky"},
                        {"label": "Roll Damping Boost", "value": "+76.3% Damping", "sub": "Feeds directly into Stage 5 rough-weather seakeeping", "accent": "teal"},
                    ],
                ),
            ],
            "notes": (
                "Slide 06 demonstrates Stage 1B: appendage drag accounting and large-angle intact roll stability. "
                "Bare-hull CFD alone underpredicts real ship power if shafts, struts, bilge keels, and rudders are ignored. Adriti accounts for their "
                "20.5 kN drag and +76.3% roll-damping benefit immediately while certifying IMO roll recovery up to 90 degrees heel."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 07 [Layout G] — Stage 1C: Automated Ship & Wave Mesh Generation
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 7,
            "stage_tab": "S1",
            "kicker": "Stage 1C · Zero-Headache CFD Grid Automation",
            "title": "One-Click Automated Ship, Wave-Zone & Boundary-Layer Meshing",
            "subtitle": "Eliminating days of manual CFD meshing expertise with physics-guided wave refinement and hull skin-friction layers",
            "takeaway": "989,797 High-Quality 3D Cells Built Unattended · 92.7% Average Cell Quality · Zero Manual Scripting",
            "elements": [
                pillar_card(
                    36,
                    98,
                    650,
                    370,
                    "WHAT IT DOES & HOW IT WORKS",
                    "Builds a Basin-Grade 3D Computational Grid Automatically",
                    "Manual CFD meshing is normally the biggest bottleneck in marine simulation. Adriti automates the entire virtual towing-tank domain from speed and hull length alone.",
                    [
                        "Automatic Bow-to-Stern Wave Zone — Shapes a dedicated V-shaped wave-capture zone matching the ship's exact 19.5-degree wave wake.",
                        "Precision Stern Propeller Box — Concentrates fine cells right where the twin propellers sit so swirling inflow is crisp and accurate.",
                        "8-Layer Hull Skin Stack — Automatically grows 8 thin prism layers (starting at 1.27 mm) along the hull to capture water friction accurately.",
                    ],
                    accent="cyan",
                    highlight="Strength: Non-CFD specialists get repeatable, senior-analyst mesh quality every run.",
                ),
                metric_bars(
                    36,
                    482,
                    650,
                    372,
                    "Automated Grid Quality & Turnaround Benchmarks",
                    "BUILT-IN QUALITY CHECKS",
                    [
                        {
                            "label": "Average 3D Cell Geometric Quality",
                            "badge": "92.7% Orthogonal Quality",
                            "pct": 93,
                            "sub": "Every single cell passes solver stability checks automatically before solving",
                            "accent": "emerald",
                        },
                        {
                            "label": "Meshing Setup Effort Saved vs Manual CAD-to-CFD",
                            "badge": "2–3 Days Reduced to Unattended Minutes",
                            "pct": 95,
                            "sub": "Zero hand-built sizing boxes, zero manual surface wrapping, zero script editing",
                            "accent": "sky",
                        },
                        {
                            "label": "Stern Propeller Disk Flow Coverage",
                            "badge": "100% Submerged High-Density Disk",
                            "pct": 100,
                            "sub": "464 clean flow sample points inside the 5.14 m propeller circle",
                            "accent": "cyan",
                        },
                    ],
                    accent="cyan",
                ),
                visual_card(
                    702,
                    98,
                    862,
                    370,
                    "Curvature-Refined 3D Hull Surface Mesh (Sonar Dome, Bilge & Transom)",
                    "mesh_hull",
                    "Fine polyhedral surface cells wrap smoothly around high-curvature bow sonar dome and stern skeg.",
                    tag="989,797 Total Cells",
                    accent="cyan",
                ),
                visual_card(
                    702,
                    482,
                    862,
                    372,
                    "Overhead Waterline Cut Showing Automatic V-Shaped Wave Refinement Zone",
                    "mesh_kelvin",
                    "Cells automatically cluster inside the ship's wave wedge and transition smoothly to the outer virtual tank.",
                    tag="Smart Wave Zone",
                    accent="indigo",
                ),
            ],
            "notes": (
                "Slide 07 highlights Stage 1C automated 3D meshing. Instead of spending two to three days building manual CFD refinement boxes, "
                "the user simply clicks run: Adriti sizes the 8-layer hull skin stack, the V-shaped Kelvin wave zone, and the stern propeller box automatically, "
                "producing nearly one million cells at 92.7% average cell quality."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 08 [Layout E] — Stage 2A: Virtual Towing Tank Drag & Power
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 8,
            "stage_tab": "S2",
            "kicker": "Stage 2A · Full-Scale Virtual Towing Tank",
            "title": "Simulating Real Air-and-Seawater Ship Drag Without Basin Delays",
            "subtitle": "Full-scale 3D two-phase water-and-air simulation separating skin friction, wave-making drag, and topside wind resistance",
            "takeaway": "20-Knot Full-Scale Result: 521.1 kN Bare-Hull Drag · 541.6 kN Appended Drag · 5.57 MW Effective Towing Power",
            "elements": [
                visual_card(
                    36,
                    98,
                    872,
                    460,
                    "Stage 2 Workspace — Virtual Tow-Tank Resistance, Wave Profile & Fleet Benchmark",
                    "ui_stage2",
                    "Live 3D hull wave visualization paired with drag breakdown cards, multi-speed curve, and stern wake launcher.",
                    tag="Stage 2 Live UI",
                    accent="indigo",
                    window_chrome=True,
                ),
                visual_card(
                    36,
                    572,
                    872,
                    282,
                    "Automatic Whole-Wave-Cycle Force Settling Monitor (450 Iterations)",
                    "forces_history",
                    "Averages forces across a full natural gravity-wave period so tank sloshing never biases reported resistance.",
                    tag="Settled Drag Audit",
                    accent="indigo",
                ),
                pillar_card(
                    924,
                    98,
                    640,
                    242,
                    "WHAT IT DOES",
                    "Measures True Full-Scale Ship Resistance on Your Workstation",
                    "Runs a virtual towing tank with both seawater and air, capturing sonar-dome wave drag, transom stern suction, water friction, and above-water wind drag.",
                    [
                        "Separates friction drag (48.0%) from wave & form pressure drag (52.0%) so hull designers know exactly what to refine.",
                    ],
                    accent="indigo",
                ),
                pillar_card(
                    924,
                    354,
                    640,
                    242,
                    "HOW IT WORKS",
                    "Direct Full-Scale Simulation + Instant Empirical Cross-Check",
                    "Solves directly at 1:1 ship size (avoiding model-scale Reynolds extrapolation uncertainty) while plotting a classical empirical speed curve alongside for sanity checking.",
                    [
                        "Supports multi-speed sweeps from slow loiter (7 knots) up to flank sprint (31+ knots).",
                    ],
                    accent="sky",
                ),
                pillar_card(
                    924,
                    610,
                    640,
                    244,
                    "KEY STRENGTH",
                    "Catches Complex Hull Drag That Simple Formulas Miss",
                    "On our 142 m sonar-dome hull, simplified textbook formulas underpredict drag by over 100 kN. Adriti's 3D wave solver captures the real 541.6 kN load early.",
                    [
                        "Saves months of physical model-tank booking lead time during hull iteration.",
                    ],
                    accent="emerald",
                    highlight="Verified Output: 541.6 kN Total Ship Drag (5.57 MW Towing Need at 20.0 Knots).",
                ),
            ],
            "notes": (
                "Slide 08 covers Stage 2A virtual towing-tank simulation. By solving real two-phase air-and-seawater flow directly at 1:1 full ship scale, "
                "Adriti captures bow-dome and immersed-transom wave resistance that simplified empirical regressions miss, delivering settled 521.1 kN bare-hull "
                "and 541.6 kN appended ship resistance at 20 knots."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 09 [Layout F] — Stage 2B: Bow Waves, Pressure Hotspots & Squat
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 9,
            "stage_tab": "S2",
            "kicker": "Stage 2B · Visual Flow Diagnostics & Underway Attitude",
            "title": "Visualizing Bow Waves, Hull Pressure Hotspots & Running Squat",
            "subtitle": "Pinpointing where hull lines waste wave energy and verifying how much the ship sinks and trims at cruising speed",
            "takeaway": "Mild 0.23 m Running Sinkage & +0.03 Deg Trim Confirmed — Over 5.2 m Shaft Immersion Preserved",
            "elements": [
                step_ribbon(
                    36,
                    98,
                    1528,
                    150,
                    [
                        {
                            "num": "01",
                            "title": "Inspect 3D Wave Train",
                            "body": "Visualize the complete 3D bow crest, shoulder trough, and stern wake to evaluate wave-making energy and coastal wash.",
                            "accent": "indigo",
                        },
                        {
                            "num": "02",
                            "title": "Spot Hull Pressure Zones",
                            "body": "Color-mapped hull pressure highlights bow stagnation, sonar-dome suction, and shoulder acceleration for targeted hull fairing.",
                            "accent": "sky",
                        },
                        {
                            "num": "03",
                            "title": "Verify Underway Squat & Trim",
                            "body": "Calculates exact dynamic sinkage (0.23 m) and bow trim (+63 mm) to confirm shallow-water keel clearance and propeller submergence.",
                            "accent": "emerald",
                        },
                    ],
                    accent="indigo",
                ),
                visual_card(
                    36,
                    264,
                    754,
                    446,
                    "Solved 3D Free-Surface Wave Pattern Around the 142 m Hull",
                    "hero_kelvin",
                    "Crisp diverging bow and stern wave crests solved at 20.0 knots cruising speed.",
                    tag="3D Wave Elevation",
                    accent="indigo",
                ),
                visual_card(
                    810,
                    264,
                    754,
                    446,
                    "3D Hull Surface Pressure Map & Waterline Wave Contact",
                    "render_hull",
                    "High-pressure bow cushion (red) and low-pressure shoulder/dome acceleration zones (blue) clearly exposed.",
                    tag="Pressure Hotspots",
                    accent="sky",
                ),
                stat_strip(
                    36,
                    724,
                    1528,
                    130,
                    [
                        {"label": "Underway Hull Sinkage", "value": "0.23 m Squat", "sub": "Only 0.16% of ship length at 20 knots — safe channel margin", "accent": "indigo"},
                        {"label": "Dynamic Running Trim", "value": "+0.03 Deg (+63 mm)", "sub": "Balanced underway posture with minimal trim drag penalty", "accent": "sky"},
                        {"label": "Propeller Submergence", "value": "5.27 m Depth", "sub": "Over 100% of propeller diameter submerged — zero air drawing", "accent": "emerald"},
                        {"label": "Natural Wave Length", "value": "67.8 m Wave", "sub": "2.1 wave cycles along hull confirming favorable Froude regime", "accent": "teal"},
                    ],
                ),
            ],
            "notes": (
                "Slide 09 shows how Stage 2B turns complex CFD fields into actionable visual insight for naval architects and shipowners: "
                "3D free-surface wave patterns, hull surface pressure hotspots for lines fairing, and dynamic underway squat/trim verification confirming "
                "5.27 m propeller shaft submergence with zero risk of surface air-drawing."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 10 [Layout G] — Stage 2C: 3D Stern Wake Feeding the Propellers
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 10,
            "stage_tab": "S2",
            "kicker": "Stage 2C · Bridging Hull Flow to Propeller Design",
            "title": "Mapping the True 3D Swirling Stern Wake Feeding the Propellers",
            "subtitle": "Capturing every hull-shadow spike and inclined-shaft cross-flow so the Stage 3 propeller is custom-built for your stern",
            "takeaway": "464 Stern Disk Flow Points Sampled · Automatically Guides 5-Blade Count & 26.6-Deg Vibration-Canceling Sweep",
            "elements": [
                pillar_card(
                    36,
                    98,
                    650,
                    382,
                    "WHY THIS LINK IS A GAME-CHANGER",
                    "No More Designing Propellers in the Dark",
                    "A ship propeller does not spin in uniform open water — it spins through the turbulent shadow of the hull, sonar dome, and shaft brackets.",
                    [
                        "Full 360-Degree Flow Map — Samples axial speed, swirling rotation, and inward flow across 464 points inside the exact inclined propeller circle.",
                        "Pinpoints the Top-Dead-Center Wake Spike — Exposes the slower water shadow behind the hull skeg and struts where cavitation and vibration start.",
                        "Recommends Optimal Blade Count & Sweep — Automatically steers Stage 3 away from 4-blade resonance toward a smooth 5-blade swept design.",
                    ],
                    accent="indigo",
                    highlight="Strength: Seamless handoff from Stage 2 CFD straight into Stage 3 blade shaping.",
                ),
                metric_bars(
                    36,
                    494,
                    650,
                    360,
                    "What the Stern Wake Survey Reveals on Our 142 m Ship",
                    "STERN INFLOW DIAGNOSTICS",
                    [
                        {
                            "label": "Clean High-Energy Water Reaching Twin Disks",
                            "badge": "94.8% of Ship Speed (9.76 m/s)",
                            "pct": 95,
                            "sub": "Twin outward-offset shafts enjoy clean, unobstructed water outside the central skeg",
                            "accent": "emerald",
                        },
                        {
                            "label": "Strut & Hull Shadow Slowdown at 12 O'Clock",
                            "badge": "26.7% Local Slowdown Peak",
                            "pct": 68,
                            "sub": "Sharp top-of-disk wake spike that a single average wake number would completely miss",
                            "accent": "bronze",
                        },
                        {
                            "label": "Propeller Disk Submergence & Clearance Health",
                            "badge": "100% Wetted · Zero Hull Blockage",
                            "pct": 100,
                            "sub": "Every blade tip stays safely clear of the hull plating and free surface",
                            "accent": "indigo",
                        },
                    ],
                    accent="indigo",
                ),
                visual_card(
                    702,
                    98,
                    862,
                    382,
                    "360-Degree Propeller Disk Inflow Map & Radial Velocity Profile",
                    "hero_stern_wake",
                    "Color map reveals the exact 12 o'clock hull boundary-layer shadow (blue/green) vs fast outer flow (red).",
                    tag="3D Wake Map",
                    accent="indigo",
                ),
                visual_card(
                    702,
                    494,
                    862,
                    360,
                    "3D Underwater Flow Ribbons Tracing Water Into the Stern Plane",
                    "hero_pathlines",
                    "Smooth 3D streamlines confirm clean bilge flow without separated vortex breakdown ahead of the rotors.",
                    tag="3D Flow Ribbons",
                    accent="sky",
                ),
            ],
            "notes": (
                "Slide 10 highlights one of Adriti's biggest competitive strengths: Stage 2C samples all three velocity components across 464 points "
                "on the exact inclined propeller plane and passes that 360-degree map directly to Stage 3. Identifying the 26.7% slowdown peak at 12 o'clock "
                "is what enables Stage 3 to eliminate 93.2% of hull vibration."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 11 [Layout A] — Stage 3A: Dual-Point Shipyard Envelope Opener
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 11,
            "stage_tab": "S3",
            "kicker": "Stage 3A · Smart Shipyard Sizing Envelope",
            "title": "Designing for Both Maximum Sprint Power & Quiet Cruising Together",
            "subtitle": "Automatic shipyard sizing laws prevent the classic trap of propellers that are quiet at cruise but overload or cavitate at full speed",
            "takeaway": "One Rotor Satisfies Both: 32.3 MW/Shaft Flank Sprint (29.7 Knots) + Quiet DNV SILENT-E Cruise (20.0 Knots)",
            "elements": [
                pillar_card(
                    36,
                    98,
                    616,
                    598,
                    "STAGE 3 CORE STRENGTH · DUAL-POINT INTELLIGENCE",
                    "Real Ships Don't Operate at Just One Speed",
                    "Naval vessels, patrol craft, ferries, and tugs must cruise quietly and efficiently every day — yet deliver massive thrust at full emergency power without bending blades or eroding metal.",
                    [
                        "Automatic Ship-Type Recognition — Recognizes vessel proportions and speed regime automatically to apply proven shipyard diameter and hull-clearance rules.",
                        "100% Flank-Speed Strength Lock — Sizes blade surface area (75.2% disk ratio) and outer blade thickness so blades survive 32.3 MW per shaft at 29.7 knots.",
                        "20-Knot Quiet-Cruise Tuning — Shapes pitch, camber, and 26.6-degree blade sweep at 108.4 RPM so daily cruising is ultra-quiet and cavitation-free.",
                        "Hull & Keel Clearance Guardrails — Automatically positions the 5.14 m rotor with 1.27 m hull tip clearance to stop hull vibration before it starts.",
                    ],
                    accent="teal",
                    highlight="No manual trial-and-error between structural and acoustic teams.",
                ),
                visual_card(
                    668,
                    98,
                    896,
                    598,
                    "Stage 3 Propulsor Studio — Dual-Point Sprint/Cruise Envelope & 3D Twin-Rotor Stern View",
                    "ui_stage3",
                    "Right dock displays both the 29.7-knot Flank MCR structural point and the 20.0-knot Stealth Cruise acoustic point side by side.",
                    tag="Dual-Point Studio",
                    accent="teal",
                    window_chrome=True,
                ),
                stat_strip(
                    36,
                    710,
                    1528,
                    144,
                    [
                        {"label": "Optimal Rotor Diameter", "value": "5.14 m Diameter", "sub": "83.6% of ship draft — maximizes efficiency inside stern clearance", "accent": "teal"},
                        {"label": "Hull Tip Clearance", "value": "1.27 m Safe Gap", "sub": "24.7% of diameter — keeps aft-deck vibration whisper-low", "accent": "sky"},
                        {"label": "Full-Sprint Survival", "value": "32.3 MW / Shaft", "sub": "29.7 knots @ 185.8 RPM · 3.16x fatigue safety margin", "accent": "bronze"},
                        {"label": "Daily Quiet Cruise", "value": "3.88 MW / Shaft", "sub": "20.0 knots @ 108.4 RPM · +10.2 dB quiet stealth margin", "accent": "emerald"},
                    ],
                ),
            ],
            "notes": (
                "Slide 11 opens Stage 3 Propulsor Design with Adriti's Dual-Point Shipyard Envelope. "
                "Instead of sizing a propeller for a single operating point, Adriti automatically enforces 29.7-knot flank-sprint blade area and structural "
                "strength (32.3 MW/shaft) simultaneously with 20.0-knot quiet-cruise efficiency and DNV SILENT-E acoustic limits."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 12 [Layout G] — Stage 3B: Autonomous Architecture & ESD Tournament
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 12,
            "stage_tab": "S3",
            "kicker": "Stage 3B · Automated Concept & Energy-Saving Screening",
            "title": "Autonomous Propulsion & Energy-Saving Device Tournament",
            "subtitle": "Test 10 complete shaft, propeller, nozzle, boss-cap fin, pre-swirl stator & twisted-rudder combinations automatically",
            "takeaway": "10 Complete Propulsion Systems Ranked Automatically · Up to 200 kW Saved With Energy-Saving Devices",
            "elements": [
                metric_bars(
                    36,
                    98,
                    720,
                    470,
                    "Live Tournament Ranking — Total Propulsion Power Needed (Lower Is Better)",
                    "10 SYSTEMS SCREENED",
                    [
                        {
                            "label": "#1 Single-Shaft CPP + Pre-Swirl Stator + Twisted Rudder & Bulb",
                            "badge": "6,340 kW · Lowest Power",
                            "pct": 76,
                            "sub": "Recovers 200 kW of rotational wake energy vs bare single-shaft rotor",
                            "accent": "emerald",
                        },
                        {
                            "label": "#2 Twin-Shaft CPP + Twisted Rudder & Costa Bulb (Best Twin-Shaft)",
                            "badge": "6,366 kW · Top Twin-Shaft",
                            "pct": 77,
                            "sub": "Saves 136 kW vs bare twin-shaft while preserving naval twin-engine redundancy",
                            "accent": "teal",
                        },
                        {
                            "label": "#3 Twin-Shaft CPP + Propeller Boss Cap Fins (PBCF)",
                            "badge": "6,411 kW · -91 kW Hub Gain",
                            "pct": 79,
                            "sub": "Compact boss-cap fins eliminate hub-vortex drag with zero hull modifications",
                            "accent": "sky",
                        },
                        {
                            "label": "#4 Twin-Shaft CPP Bare Reference (No Energy-Saving Devices)",
                            "badge": "6,502 kW · Baseline Twin",
                            "pct": 83,
                            "sub": "Clean unassisted twin-rotor benchmark before swirl-recovery appendages",
                            "accent": "bronze",
                        },
                    ],
                    accent="teal",
                    footnote="Every ranked candidate is pre-verified against cavitation, noise, and structural safety limits.",
                ),
                pillar_card(
                    36,
                    582,
                    720,
                    272,
                    "HOW THE TOURNAMENT HELPS CLIENTS",
                    "Objective Trade-Offs Before Committing to Machinery",
                    "In a single automated sweep, shipowners compare 1 to 4 shafts, fixed vs controllable pitch, open rotors vs ducted nozzles, and bolt-on energy-saving devices.",
                    [
                        "Quantifies exact kilowatt savings of Pre-Swirl Stators, Boss-Cap Fins, and Twisted Rudders on your hull.",
                        "Disqualifies any high-efficiency option that violates hull vibration or structural safety rules.",
                    ],
                    accent="emerald",
                ),
                visual_card(
                    772,
                    98,
                    792,
                    756,
                    "Physics-Generated 3D Propulsion Families Screened by Adriti Studio",
                    "universal_gallery",
                    "Open FPP/CPP rotors, accelerating tug nozzles, polar ice blades, high-speed rotors, and ducted pumpjets.",
                    tag="All Propulsor Families",
                    accent="teal",
                ),
            ],
            "notes": (
                "Slide 12 showcases Stage 3B's Autonomous Propulsion & Energy-Saving Device Tournament. "
                "Instead of guessing whether boss-cap fins, pre-swirl stators, or twisted rudders pay off on a specific hull, Adriti automatically "
                "evaluates and ranks 10 complete propulsion architectures, proving 91 to 200 kW of clean energy recovery while enforcing all safety gates."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 13 [Layout E] — Stage 3C: Custom 7-Curve 3D Blade Shaping
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 13,
            "stage_tab": "S3",
            "kicker": "Stage 3C · Custom 3D Blade Sculpting Engine",
            "title": "Shaping Every Blade From Root Fillet to Tip With Seven Smooth Curves",
            "subtitle": "Replacing rigid catalog propeller charts with smooth, continuous 3D hydrofoil sculpting tailored to your wake",
            "takeaway": "Smooth Manufacturing-Grade 3D Surface · Anti-Singing Trailing Edge · Compound Structural Root Fillet Included",
            "elements": [
                visual_card(
                    36,
                    98,
                    872,
                    756,
                    "Inside the 3D Blade Engine — Control Curves, Foils & 3D Wrapping",
                    "prop_method",
                    "Top: Smooth radial control curves & true-aspect blade cross-sections; Bottom: 3D helical wrapping onto hub & 10-step design loop.",
                    tag="3D Sculpting Architecture",
                    accent="teal",
                ),
                pillar_card(
                    924,
                    98,
                    640,
                    242,
                    "WHAT IT DOES",
                    "Sculpts True 3D Hydrofoil Blades — Never Flat-Plate Approximations",
                    "Controls seven intuitive radial distributions from hub to tip: blade pitch, width, thickness, curvature, sweepback, axial tilt, and curved tip endplates.",
                    [
                        "Blends low-drag hydrofoil profiles from a thick, rugged root collar out to a whisper-thin anti-singing tip.",
                    ],
                    accent="teal",
                ),
                pillar_card(
                    924,
                    354,
                    640,
                    242,
                    "HOW IT WORKS",
                    "Smooth Interactive Sliders With Instant 3D Solid Rebuilding",
                    "Adjust tip pitch unloading, peak-width location, sweep angle, or curved tip-rake in the Stage 3 panel — Adriti wraps the 2D sections into a watertight 3D solid in seconds.",
                    [
                        "Automatically builds the variable-radius structural root fillet (172 to 431 mm) and anti-singing trailing-edge bevel.",
                    ],
                    accent="sky",
                ),
                pillar_card(
                    924,
                    610,
                    640,
                    244,
                    "KEY STRENGTH",
                    "Zero Surface Waviness & Zero Self-Intersection Guarantees",
                    "Because every radial curve is mathematically smooth, CNC cutters glide cleanly across the blade with zero ripples, bumps, or neighboring-blade collisions (602 mm minimum gap).",
                    [
                        "Ready for direct 3D stress simulation and 5-axis foundry milling with zero manual CAD cleanup.",
                    ],
                    accent="bronze",
                    highlight="Strength: Unlocks modern wake-adapted shapes impossible with 1970s standard series charts.",
                ),
            ],
            "notes": (
                "Slide 13 explains how Stage 3C shapes a custom 3D propeller without burying the client in spline algebra. "
                "Seven smooth control curves govern pitch, blade width, thickness, camber, sweep, tilt, and tip curvature from hub to tip, "
                "automatically adding the compound structural root fillet and anti-singing trailing edge in a watertight 3D solid."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 14 [Layout F] — Stage 3D: 1-Click Optimizer & Kappel Curved Tips
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 14,
            "stage_tab": "S3",
            "kicker": "Stage 3D · One-Click Optimization & Curved-Tip Technology",
            "title": "One-Click Blade & Kappel Curved-Tip Vortex-Relief Optimization",
            "subtitle": "Automatically exploring curved endplate tips and radial unloading to squeeze out extra fuel savings and silence tip noise",
            "takeaway": "Kappel Curved-Tip Breakthrough: +3.86% Extra Efficiency · +4.46 Knots Cavitation Margin · -12.3 dB Underwater Noise",
            "elements": [
                step_ribbon(
                    36,
                    98,
                    1528,
                    150,
                    [
                        {
                            "num": "01",
                            "title": "Click 'Auto-Optimize 7 Curves'",
                            "body": "Launch an automated multi-candidate search directly from the Stage 3 sidebar — no external optimizer setup required.",
                            "accent": "teal",
                        },
                        {
                            "num": "02",
                            "title": "Explore Curved Kappel Endplates",
                            "body": "Tests smooth suction-side curved blade tips that act like aircraft winglets, blocking high-pressure water from leaking over the tip.",
                            "accent": "bronze",
                        },
                        {
                            "num": "03",
                            "title": "Promote Only 5-Gate Winners",
                            "body": "Automatically locks required ship thrust and only accepts designs that cut power while passing all 5 structural & acoustic safety gates.",
                            "accent": "emerald",
                        },
                    ],
                    accent="teal",
                ),
                visual_card(
                    36,
                    264,
                    754,
                    446,
                    "Live Stage 3 UI — One-Click 7-Curve + Tip-Rake Optimizer & Verified Gain Banner",
                    "ui_auto_opt",
                    "16 of 16 tested candidates pass all 5 safety gates, saving an extra 61.1 kW per shaft and cutting erosion risk to zero.",
                    tag="One-Click Optimizer",
                    accent="teal",
                    window_chrome=True,
                ),
                visual_card(
                    810,
                    264,
                    754,
                    446,
                    "Conventional Flat Tip vs. Smooth Kappel Winglet-Style Curved Tip",
                    "kappel_study",
                    "Curving the outer blade tip toward the suction side weakens the trailing tip vortex, boosting efficiency and stealth.",
                    tag="Winglet-Tip Physics",
                    accent="bronze",
                ),
                stat_strip(
                    36,
                    724,
                    1528,
                    130,
                    [
                        {"label": "Kappel Efficiency Boost", "value": "+3.86% Efficiency", "sub": "Winglet-style tip barrier retains lift out to the blade tip", "accent": "emerald"},
                        {"label": "Cavitation Speed Gain", "value": "+4.46 Knots Quiet", "sub": "Delays tip-vortex cavitation from 19.5 up to 23.9 knots", "accent": "teal"},
                        {"label": "Underwater Noise Cut", "value": "-12.3 dB Quieter", "sub": "Dramatic drop in broadband tip-vortex radiated sound", "accent": "sky"},
                        {"label": "142 m Ship Extra Polish", "value": "-61.1 kW / Shaft", "sub": "16 of 16 candidates pass 5/5 gates · Erosion risk 0.000", "accent": "bronze"},
                    ],
                ),
            ],
            "notes": (
                "Slide 14 showcases Stage 3D's 1-click 7-curve and Kappel curved-tip optimizer. Just like winglets on modern airliners, "
                "curving the outer propeller tip suppresses tip-vortex leakage — delivering up to +3.86% efficiency, +4.46 knots higher cavitation-free speed, "
                "and -12.3 dB quieter underwater noise, all accessible from a single button click."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 15 [Layout H] — Stage 3E: Universal 10-Vessel Fleet Coverage
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 15,
            "stage_tab": "S3",
            "kicker": "Stage 3E · Fleet-Wide Versatility Across Every Maritime Sector",
            "title": "One Platform for Every Fleet: Ten Ship Classes, Zero Canned Templates",
            "subtitle": "Whether you build supertankers, container liners, harbor tugs, icebreakers, warships, or autonomous submersibles — Adriti adapts from physics",
            "takeaway": "10 Distinct Maritime Sectors Covered Out of the Box · Commercial, Offshore, Polar, Passenger & Defense",
            "elements": [
                visual_card(
                    36,
                    98,
                    1528,
                    360,
                    "Ten Distinct 3D Propulsors Generated Automatically From Vessel Mission & Inflow Conditions",
                    "universal_gallery",
                    "Every rotor, hub, nozzle, boss-cap fin, and stator row above was synthesized automatically by Adriti's physics engine.",
                    tag="Universal 3D Gallery",
                    accent="teal",
                ),
                bento_grid(
                    36,
                    472,
                    1528,
                    382,
                    cols=5,
                    gap=12.0,
                    tiles=[
                        {
                            "tag": "01 · TANKERS & BULK",
                            "title": "VLCC & Bulk Carriers",
                            "metric": "Slow-RPM + Curved Tip",
                            "body": "4-blade high-efficiency rotors with Kappel tips & pre-swirl stators for maximum EEDI fuel cuts.",
                            "accent": "sky",
                        },
                        {
                            "tag": "02 · CONTAINER LINERS",
                            "title": "Ultra-Large Container",
                            "metric": "6-Blade 60+ MW",
                            "body": "Wide 6-blade high-sweep rotors carrying massive single-shaft power with low aft-accommodation vibration.",
                            "accent": "indigo",
                        },
                        {
                            "tag": "03 · PASSENGER & ROPAX",
                            "title": "Ferries & Cruise Ships",
                            "metric": "Passenger Comfort",
                            "body": "Twin 5-blade controllable-pitch rotors + boss-cap fins meeting strict cabin comfort vibration standards.",
                            "accent": "cyan",
                        },
                        {
                            "tag": "04 · NAVAL COMBATANTS",
                            "title": "Frigates & Destroyers",
                            "metric": "Sprint + ASW Stealth",
                            "body": "Dual-point 30-knot sprint strength + whisper-quiet DNV SILENT-E cruise for sonar superiority.",
                            "accent": "teal",
                        },
                        {
                            "tag": "05 · HARBOR & ESCORT TUGS",
                            "title": "ASD & Towing Tugs",
                            "metric": "Kort 19A / 37 Nozzles",
                            "body": "Wide-tip Kaplan rotors inside accelerating nozzles delivering +44% extra static bollard pull.",
                            "accent": "bronze",
                        },
                        {
                            "tag": "06 · POLAR ICEBREAKERS",
                            "title": "Arctic & Baltic Ice Class",
                            "metric": "Ice-Milling Strength",
                            "body": "Heavy-hub 4-blade rotors with reinforced ice-impact edges certified to Polar Class pyramid loads.",
                            "accent": "sky",
                        },
                        {
                            "tag": "07 · FAST PATROL CRAFT",
                            "title": "35–45 Knot Interceptors",
                            "metric": "High-Speed Solidity",
                            "body": "High-area, erosion-resistant sections engineered for inclined shafts and extreme cavitation loads.",
                            "accent": "rose",
                        },
                        {
                            "tag": "08 · RESEARCH VESSELS",
                            "title": "Oceanographic & Survey",
                            "metric": "Ultra-Quiet Sonar",
                            "body": "Tip-unloaded blades + boss-cap vortex fins keeping hydrophone self-noise below ICES 209 limits.",
                            "accent": "emerald",
                        },
                        {
                            "tag": "09 · OFFSHORE DP VESSELS",
                            "title": "Dynamic Positioning",
                            "metric": "Symmetric Kort 37",
                            "body": "Bi-directional ducted thrusters delivering over 80% reverse-to-ahead station-keeping thrust.",
                            "accent": "violet",
                        },
                        {
                            "tag": "10 · SUBMERSIBLES & AUVS",
                            "title": "Submerged Pumpjets",
                            "metric": "7B Rotor + 9V Stator",
                            "body": "Decelerating Oosterveld 33 shroud with titanium guide vanes canceling roll torque & delaying noise.",
                            "accent": "teal",
                        },
                    ],
                ),
            ],
            "notes": (
                "Slide 15 demonstrates why a shipyard group, design consultancy, or propulsion manufacturer only needs one platform across its entire portfolio. "
                "Adriti automatically synthesizes physically authentic 3D propulsors across ten distinct maritime sectors — from supertankers and tugs to icebreakers and AUV pumpjets."
            ),
        }
    )

    return slides


def build_slides_part2() -> list[dict[str, Any]]:
    slides: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # SLIDE 16 [Layout D] — Stage 3F: 4-Card 3D Hardware Realism Bento Grid
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 16,
            "stage_tab": "S3",
            "kicker": "Stage 3F · True-to-Life Marine Engineering Hardware",
            "title": "Real Shipyard Hardware Fidelity: Every Palm Collar, Fin, Shroud & Stator",
            "subtitle": "Not cartoon placeholders — Adriti models the actual machined hubs, bolt flanges, boss-cap winglets, and stator guide vanes",
            "takeaway": "Foundry-Ready Solid Geometry Across Open, Bolted-CPP, Boss-Cap Fin, Ducted & Pumpjet Propulsors",
            "elements": [
                stat_strip(
                    36,
                    98,
                    1528,
                    108,
                    [
                        {"label": "Controllable-Pitch Hubs", "value": "Flush Palm Collars", "sub": "816 mm circular blade palms + bolted flat aft cap", "accent": "bronze"},
                        {"label": "Boss-Cap Energy Fins", "value": "+1.4% Fuel Recovery", "sub": "Mini fairwater winglets break up hub-vortex drag", "accent": "emerald"},
                        {"label": "Submerged Pumpjets", "value": "7B Rotor + 9V Stator", "sub": "Decelerating shroud + titanium swirl-recovery vanes", "accent": "teal"},
                        {"label": "Kappel Winglet Tips", "value": "Smooth Curved Endplate", "sub": "Suppresses tip-vortex roll-up and broadband noise", "accent": "sky"},
                    ],
                ),
                bento_grid(
                    36,
                    220,
                    1528,
                    634,
                    cols=4,
                    tiles=[
                        {
                            "tag": "HARDWARE 01 · CPP HUBS",
                            "title": "Bolted Blade-Palm Collars",
                            "metric": "Machined 1.54 m Hub Boss",
                            "img_key": "hero_cpp_palms",
                            "body": "Models flush circular palm flanges, bolt circles, and truncated bolted end-caps exactly as built on controllable-pitch ships.",
                            "accent": "bronze",
                        },
                        {
                            "tag": "HARDWARE 02 · ENERGY FINS",
                            "title": "Propeller Boss Cap Fins",
                            "metric": "Bolt-On Hub Vortex Cure",
                            "img_key": "hero_pbcf",
                            "body": "Places staggered mini-hydrofoils behind each blade root to eliminate hub-vortex cavitation and recover 1.4% shaft power.",
                            "accent": "emerald",
                        },
                        {
                            "tag": "HARDWARE 03 · PUMPJETS",
                            "title": "Shroud + Titanium Stator",
                            "metric": "+5.2 Knots Quiet Speed",
                            "img_key": "hero_pumpjet",
                            "body": "Pairs a 7-blade bronze rotor with 9 stationary titanium guide vanes inside a decelerating shroud for submersibles & AUVs.",
                            "accent": "teal",
                        },
                        {
                            "tag": "HARDWARE 04 · TIP WINGLETS",
                            "title": "Kappel Curved Tip-Rake",
                            "metric": "+3.9% Efficiency Boost",
                            "img_key": "hero_kappel",
                            "body": "Smoothly curves the outer blade into a suction-side barrier that keeps high-pressure water from spilling over the tip.",
                            "accent": "sky",
                        },
                    ],
                ),
            ],
            "notes": (
                "Slide 16 showcases Stage 3F's true-to-life 3D marine hardware fidelity across four distinct propulsion technologies: "
                "machined controllable-pitch blade-palm collars, bolt-on boss-cap energy-saving fins, decelerating pumpjets with stationary titanium stators, "
                "and smooth winglet-style Kappel curved tips."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 17 [Layout B] — Stage 3G: Client Retrofit Before vs. After
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 17,
            "stage_tab": "S3",
            "kicker": "Stage 3G · High-Impact Fleet Retrofit & Re-Blading Tool",
            "title": "Import a Client's Existing Propeller & Prove Exact Retrofit Gains",
            "subtitle": "Upload a ship's current propeller CAD or scan, test it in the exact same hull wake, and show dramatic side-by-side improvements",
            "takeaway": "142 m Ship Re-Blading Proof: +20.4% Efficiency · -1,633 kW Engine Power · -8.05 Tonnes/Day Fuel · -93.2% Vibration",
            "elements": [
                visual_card(
                    36,
                    98,
                    754,
                    430,
                    "Live Studio 'Compare 3D: Before vs. After' Interactive Client View",
                    "ui_compare_3d",
                    "Appears automatically whenever a client baseline propeller is imported — zero clutter on newbuild projects.",
                    tag="Interactive Comparator",
                    accent="teal",
                    window_chrome=True,
                ),
                visual_card(
                    810,
                    98,
                    754,
                    430,
                    "Measured Client Retrofit Gains: Efficiency, Power, Fuel & Vibration",
                    "chart_gains",
                    "Apples-to-apples comparison at identical ship speed (20 knots) and identical required thrust (267.9 kN per shaft).",
                    tag="Executive Gains",
                    accent="emerald",
                ),
                pillar_card(
                    36,
                    542,
                    754,
                    312,
                    "BEFORE · LEGACY 4-BLADE STOCK PROPELLER",
                    "High Fuel Burn & Severe Aft-Deck Vibration",
                    "Generic 4-blade low-sweep stock rotor operating inside the 142 m ship's steep stern wake shadow.",
                    [
                        "55.3% Propeller Efficiency — Wastes 11.48 MW of main-engine service power (50.1 tonnes/day fuel).",
                        "13.21 kPa Hull Pressure Pulse — Over 7x above comfort limits, causing severe structural vibration.",
                    ],
                    accent="rose",
                    highlight="Unacceptable vibration & excess fuel burn on existing hull.",
                ),
                pillar_card(
                    810,
                    542,
                    754,
                    312,
                    "AFTER · ADRITI 5-BLADE WAKE-ADAPTED ROTOR",
                    "Whisper-Quiet Operation & Massive Daily Fuel Savings",
                    "Custom 5-blade 26.6-degree swept rotor shaped directly around the ship's 360-degree stern wake.",
                    [
                        "66.6% Propeller Efficiency (+20.4% Relative Gain) — Cuts service power to 9.85 MW (saves 8.05 tonnes/day fuel).",
                        "0.90 kPa Hull Pressure Pulse (-93.2% Cut) — Comfortably inside strict 1.80 kPa naval & passenger limits.",
                    ],
                    accent="mint",
                    highlight="Saves 1,770 tonnes of fuel and 5,513 tonnes of CO2 every year.",
                ),
            ],
            "notes": (
                "Slide 17 highlights one of the strongest sales and consulting features in Adriti Studio: Stage 3G's conditional 3D Before-vs-After comparator. "
                "A propulsion supplier or naval consultant can import a shipowner's existing propeller CAD, evaluate it in the ship's real wake, and visually "
                "prove a +20.4% relative efficiency gain, 8.05 tonnes/day fuel reduction, and 93.2% hull vibration cut."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 18 [Layout E] — Stage 3H: Multi-Tier Hydrodynamic Testing
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 18,
            "stage_tab": "S3",
            "kicker": "Stage 3H · Fast Screening Meets Basin-Grade Sign-Off",
            "title": "Multi-Tier Hydrodynamic Testing: Seconds to Screen, GPU CFD to Certify",
            "subtitle": "Explore dozens of blade variants in seconds, then lock final contract guarantees with full 3D rotating-flow Navier-Stokes CFD",
            "takeaway": "Hits Target Ship Thrust Within 0.03% (77 Newtons on 268 kN) · Full Off-Design Speed Curve Verified",
            "elements": [
                visual_card(
                    36,
                    98,
                    872,
                    756,
                    "Hydrodynamic Sign-Off — Full Speed Curve, Blade Load & Pulses",
                    "prop_hydro",
                    "Top: Radial blade load & full open-water performance curve; Bottom: Harmonic hull vibration bars & DNV/ABS thickness margin.",
                    tag="Full Performance Curve",
                    accent="teal",
                ),
                pillar_card(
                    924,
                    98,
                    640,
                    242,
                    "WHAT IT DOES",
                    "Combines Rapid 3D Blade Solvers With Full GPU CFD",
                    "Engineers don't have to choose between speed and accuracy. Adriti uses three progressive solver tiers that share the exact same 3D solid propeller.",
                    [
                        "Generates the entire thrust, torque, and efficiency curve from static harbor pull up to high-speed sprint.",
                    ],
                    accent="teal",
                ),
                pillar_card(
                    924,
                    354,
                    640,
                    242,
                    "HOW IT WORKS",
                    "Automatic Three-Step Precision Ladder",
                    "Starts with instant circulation sizing, refines over thousands of true 3D curved blade panels across 36 rotation steps, and finishes with GPU-accelerated 3D viscous CFD.",
                    [
                        "Automatically fine-tunes blade pitch (-0.95 deg viscous trim) so real-world water matches target RPM.",
                    ],
                    accent="sky",
                ),
                pillar_card(
                    924,
                    610,
                    640,
                    244,
                    "KEY STRENGTH",
                    "Pinpoint Thrust Accuracy With Zero Over- or Under-Pitching",
                    "Prevents the costly shipyard mistake of casting a 'heavy' propeller that overloads the main diesel or gas turbine before reaching contract RPM.",
                    [
                        "Matches required 267.93 kN shaft thrust within 0.03% (268.01 kN verified).",
                    ],
                    accent="emerald",
                    highlight="Strength: Explore 20 ideas before lunch, certify the winner on GPU before end of day.",
                ),
            ],
            "notes": (
                "Slide 18 explains Stage 3H's multi-tier hydrodynamic testing ladder in clear client terms: rapid preliminary screening to explore ideas in seconds, "
                "full 3D curved-surface panel analysis across 36 wake rotation steps for exact thrust matching (within 0.03%), and GPU-accelerated 3D viscous CFD "
                "to prevent engine overload or RPM mismatch at sea trials."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 19 [Layout F] — Stage 3I: Stopping Cavitation, Vibration & Noise
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 19,
            "stage_tab": "S3",
            "kicker": "Stage 3I · Blade Protection, Onboard Comfort & Underwater Stealth",
            "title": "Eliminating Cavitation Erosion, Hull Vibration & Underwater Noise",
            "subtitle": "Simulating a full 360-degree blade revolution through the stern wake to protect metal, crew comfort, and acoustic stealth",
            "takeaway": "0.90 kPa Low Vibration · Cavitation-Free Up to 23.7 Knots · +10.2 to +16.8 dB Quieter Than DNV SILENT-E Limit",
            "elements": [
                step_ribbon(
                    36,
                    98,
                    1528,
                    150,
                    [
                        {
                            "num": "01",
                            "title": "360-Degree Cavitation Scan",
                            "body": "Tracks vapor-bubble formation across 36 angular positions as each blade sweeps through the 12 o'clock hull shadow.",
                            "accent": "teal",
                        },
                        {
                            "num": "02",
                            "title": "3D Stern Hull Vibration Check",
                            "body": "Measures pressure pulses against the actual 3D overhead stern plating and coordinates twin-shaft phase angle (36 deg) to cancel throb.",
                            "accent": "sky",
                        },
                        {
                            "num": "03",
                            "title": "29-Band Underwater Noise Audit",
                            "body": "Predicts underwater radiated sound from 10 Hz to 10 kHz against strict DNV SILENT-E naval, cruise, and marine-wildlife limits.",
                            "accent": "emerald",
                        },
                    ],
                    accent="teal",
                ),
                visual_card(
                    36,
                    264,
                    820,
                    446,
                    "360-Degree Cavitation Radar, 29-Band Underwater Noise Spectrum & Resonance Check",
                    "prop_cav_urn",
                    "Red dashed line shows DNV SILENT-E ceiling — our custom 5-blade rotor stays 10.2 to 16.8 dB quieter across all 29 bands.",
                    tag="DNV SILENT-E Certified",
                    accent="teal",
                ),
                metric_bars(
                    872,
                    264,
                    692,
                    446,
                    "Acoustic, Comfort & Blade-Life Safety Margins",
                    "QUIET & EROSION-FREE",
                    [
                        {
                            "label": "Aft-Hull Pressure Pulse (Limit 1.80 kPa)",
                            "badge": "0.90 kPa · 50% Safety Headroom",
                            "pct": 50,
                            "sub": "Smooth cabin & combat-system deck comfort — down 93.2% from 13.21 kPa baseline",
                            "accent": "emerald",
                        },
                        {
                            "label": "Cavitation-Free Quiet Speed Margin",
                            "badge": "23.7 Knots vs 20.0-Knot Cruise",
                            "pct": 86,
                            "sub": "+3.7 knots of clean, bubble-free margin above daily cruising speed",
                            "accent": "teal",
                        },
                        {
                            "label": "DNV SILENT-E Underwater Noise Compliance",
                            "badge": "+10.2 to +16.8 dB Quiet Margin",
                            "pct": 92,
                            "sub": "Passes every single frequency band from low blade-rate tones to 10 kHz hiss",
                            "accent": "sky",
                        },
                        {
                            "label": "Blade Metal Erosion Risk After 1-Click Polish",
                            "badge": "0.000 Erosion Risk (Safe Limit 0.35)",
                            "pct": 8,
                            "sub": "Protects bronze blades from pitting and unscheduled drydock weld repairs",
                            "accent": "emerald",
                        },
                    ],
                    accent="teal",
                ),
                stat_strip(
                    36,
                    724,
                    1528,
                    130,
                    [
                        {"label": "Hull Vibration Pulse", "value": "0.90 kPa", "sub": "Half of the strict 1.80 kPa ISO / DNV ceiling", "accent": "emerald"},
                        {"label": "Quiet Inception Speed", "value": "23.7 Knots", "sub": "Zero tip-vortex cavitation across full 20-knot cruise", "accent": "teal"},
                        {"label": "Radiated Sound Margin", "value": "+16.8 dB Quiet", "sub": "Certified below DNV SILENT-E across 10 Hz – 10 kHz", "accent": "sky"},
                        {"label": "Twin-Shaft Phase Lock", "value": "36.0 Deg Sync", "sub": "Optimal port/starboard blade timing minimizes hull throb", "accent": "violet"},
                    ],
                ),
            ],
            "notes": (
                "Slide 19 covers Stage 3I cavitation, hull vibration, and underwater radiated noise. For cruise ships, port environmentally regulated ships, "
                "research vessels, and naval combatants, noise and vibration are mission-critical. Adriti proves 0.90 kPa low vibration, cavitation-free cruising "
                "up to 23.7 knots, zero blade-erosion risk, and +10.2 to +16.8 dB quiet margin below DNV SILENT-E."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 20 [Layout G] — Stage 3J: 3D Blade Stress, Resonance & Fatigue
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 20,
            "stage_tab": "S3",
            "kicker": "Stage 3J · Built to Survive Decades at Sea",
            "title": "3D Blade Stress, Underwater Resonance & 100-Million-Cycle Fatigue",
            "subtitle": "Testing the true 3D solid blade and root fillet under both daily cruising and extreme 29.7-knot full-power sprint loads",
            "takeaway": "Nickel-Aluminum Bronze Certified: 3.16x Fatigue Safety at 64.6 MW Full Sprint · 18.1x Fatigue Safety at 20-Knot Cruise",
            "elements": [
                metric_bars(
                    36,
                    98,
                    680,
                    450,
                    "Structural & Seawater Fatigue Safety Margins (Above 1.80x Required)",
                    "DNV & ABS CERTIFIED",
                    [
                        {
                            "label": "20-Knot Daily Cruise Yield Safety (16.0 MPa Peak Stress)",
                            "badge": "16.2x Yield Safety Factor",
                            "pct": 94,
                            "sub": "Ultra-lightly stressed Nickel-Aluminum Bronze (260 MPa yield strength)",
                            "accent": "emerald",
                        },
                        {
                            "label": "20-Knot Seawater Corrosion-Fatigue Safety (100M Cycles)",
                            "badge": "18.1x Fatigue Safety Factor",
                            "pct": 96,
                            "sub": "Survives decades of continuous wake-shadow load cycling without root cracks",
                            "accent": "teal",
                        },
                        {
                            "label": "29.7-Knot Full-Sprint Fatigue Safety (32.3 MW / Shaft)",
                            "badge": "3.16x Sprint Safety (Limit 1.80x)",
                            "pct": 78,
                            "sub": "66.4 MPa peak stress & just 2.55 mm tip flex under 1,511 kN thrust per shaft",
                            "accent": "bronze",
                        },
                        {
                            "label": "Classification Minimum Blade Thickness Rule (DNV & ABS)",
                            "badge": "118.6% of Required Rule Thickness",
                            "pct": 85,
                            "sub": "+18.6% extra structural thickness reserve across root, mid-span, and tip",
                            "accent": "sky",
                        },
                    ],
                    accent="bronze",
                    footnote="Underwater natural blade frequency (51.1 Hz) stays 181% clear of blade-rate vibration — zero singing or resonance.",
                ),
                pillar_card(
                    36,
                    562,
                    680,
                    292,
                    "HOW ADRITI GUARANTEES STRUCTURAL INTEGRITY",
                    "True 3D Solid Root-Fillet Stress — Not Beam Guesses",
                    "Most preliminary tools treat a curved marine blade like a simple flat cantilever beam, missing stress hotspots where the blade meets the hub.",
                    [
                        "3D Curved-Element Solid Mesh — Explicitly models the 172 to 431 mm compound root fillet where peak bending concentrates.",
                        "Submerged Added-Water Resonance — Includes 5.55 tonnes of entrained seawater inertia so modal Campbell checks reflect real ocean operation.",
                    ],
                    accent="bronze",
                ),
                visual_card(
                    732,
                    98,
                    832,
                    756,
                    "3D Solid Nickel-Aluminum Bronze Rotor — Root-Fillet Stress Distribution",
                    "hero_tet10_stress",
                    "Vivid 3D solid stress map showing low 16.0 MPa root-fillet stress (16.2x yield margin) and bolted hub boss.",
                    tag="3D Solid Stress Map",
                    accent="bronze",
                ),
            ],
            "notes": (
                "Slide 20 demonstrates Stage 3J structural certification. Instead of simplified beam formulas, Adriti builds a true 3D curved solid mesh "
                "including the compound root fillet, applies real 3D water pressure and centrifugal spin forces, checks underwater vibration resonance, "
                "and certifies 100-million-cycle seawater corrosion-fatigue life at both 20-knot cruise (18.1x margin) and 29.7-knot full sprint (3.16x margin)."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 21 [Layout E] — Stage 3K: Controllable-Pitch Hub & Combinator
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 21,
            "stage_tab": "S3",
            "kicker": "Stage 3K · Controllable-Pitch Hub Mechanics & Smart Fuel Control",
            "title": "Controllable-Pitch Hub Actuation, Clash-Free Reversal & Fuel Combinator",
            "subtitle": "Engineering the internal hydraulic cylinder, palm bolts, blade-passing clearance, and multi-speed RPM-pitch fuel schedule",
            "takeaway": "+33.4% Multi-Mission Fuel Saved vs Fixed-RPM Mode · 241 mm Safe Blade-Reversal Gap · 8x M52 Hub Bolts Certified",
            "elements": [
                visual_card(
                    36,
                    98,
                    872,
                    756,
                    "Stage 3 'CPP & Servo' Engineering Dock — Combinator Fuel Curve & Prime-Mover Envelope",
                    "ui_stage3_cpp",
                    "Live view of variable-RPM combinator pitch schedule, engine thermal/surge limits, servo bore, and 3D blade-pitch slider.",
                    tag="CPP & Servo Studio",
                    accent="teal",
                    window_chrome=True,
                ),
                pillar_card(
                    924,
                    98,
                    640,
                    242,
                    "WHAT IT DOES",
                    "Designs the Complete Mechanical Hub & Engine Control Law",
                    "Goes far beyond outer blade hydrodynamics: sizes the internal hydraulic servo cylinder, hub-palm bolts, emergency astern oil pump, and optimal RPM-vs-pitch schedule.",
                    [
                        "Proves the 1,172 mm hydraulic cylinder (124 bar) packages cleanly inside the 1,542 mm hub boss.",
                    ],
                    accent="teal",
                ),
                pillar_card(
                    924,
                    354,
                    640,
                    242,
                    "HOW IT WORKS",
                    "3D Full-Reversal Collision Sweep & 4-Mission Engine Matching",
                    "Rotates all 5 neighboring 3D blades from +20 deg ahead through zero pitch to -26 deg full astern while matching diesel/gas-turbine fuel maps across loiter, patrol, cruise, and sprint.",
                    [
                        "Certifies 241 mm operating gap (127.9 mm at zero-pitch crossover) — 100% clash-free reversal.",
                    ],
                    accent="sky",
                ),
                pillar_card(
                    924,
                    610,
                    640,
                    244,
                    "KEY STRENGTH",
                    "Cuts Multi-Mission Fuel Burn by 33.4% Over Constant-RPM Operation",
                    "Ships running constant shaft RPM at part-load thrash water inefficiently. Adriti's coordinated RPM-and-pitch curve saves 125.7 kg/h (772 kW per shaft) across the mission profile.",
                    [
                        "188.6 kW hydraulic unit achieves full SOLAS ahead-to-astern reversal in 15.0 seconds · 8x M52 bolts at 20.3x safety.",
                    ],
                    accent="emerald",
                    highlight="Strength: Mechanical hub team and propulsion control team get one unified sign-off.",
                ),
            ],
            "notes": (
                "Slide 21 highlights Stage 3K's unique controllable-pitch propeller engineering depth. Mechanical designers get verified spindle torque, "
                "8x M52 palm bolt safety (20.3x), a 1,172 mm hydraulic servo cylinder that fits inside the 1,542 mm hub, 15-second SOLAS astern pump sizing, "
                "and guaranteed 127.9 mm clash-free blade passing — while operators gain +33.4% weighted multi-speed fuel savings."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 22 [Layout F] — Stage 3L: Twisted Rudders & Static Bollard Pull
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 22,
            "stage_tab": "S3",
            "kicker": "Stage 3L · Integrated Rudder Steering & Harbor Pulling Power",
            "title": "Co-Designed Twisted Rudders, SOLAS Steering Gear & Bollard Pull",
            "subtitle": "Aligning rudder leading edges to propeller swirl for cavitation-free steering and certifying static quayside pulling power",
            "takeaway": "2,403 kN Peak Steering Force · 28-Second SOLAS Steering Gear Sized · 262.8 Tonnes Static Bollard Pull",
            "elements": [
                step_ribbon(
                    36,
                    98,
                    1528,
                    150,
                    [
                        {
                            "num": "01",
                            "title": "Twist Rudder to Match Swirl",
                            "body": "Twists upper and lower rudder leading edges (+/-3.8 deg) into the rotating propeller slipstream to stop rudder erosion and recover thrust.",
                            "accent": "teal",
                        },
                        {
                            "num": "02",
                            "title": "Size Forged Stock & SOLAS Ram",
                            "body": "Sweeps helm from -35 to +35 deg to size the forged rudder stock and hydraulic ram for mandatory SOLAS 28-second hard-over steering.",
                            "accent": "sky",
                        },
                        {
                            "num": "03",
                            "title": "Certify Static Bollard Pull",
                            "body": "Evaluates zero-speed ahead and astern pulling power (including Kort 19A & 37 nozzle trade-offs) for tugs, offshore vessels, and harbor trials.",
                            "accent": "bronze",
                        },
                    ],
                    accent="teal",
                ),
                visual_card(
                    36,
                    264,
                    900,
                    446,
                    "Twisted-Rudder Steering Force, Forged Stock Torque & Quayside Bollard Pull Charts",
                    "prop_rudder",
                    "Top: Cavitation-free steering band (+/-10 deg) & SOLAS stock torque; Bottom: Ahead/astern bollard pull & Kort 19A/37 nozzle boost.",
                    tag="Rudder & Bollard Suite",
                    accent="teal",
                ),
                pillar_card(
                    952,
                    264,
                    612,
                    446,
                    "KEY STRENGTH · WHOLE-STERN CO-DESIGN",
                    "Propeller, Rudder & Steering Gear Designed as One Unit",
                    "Designing a rudder without knowing the exact swirl leaving the propeller leads to rudder-horn cavitation pitting and undersized steering rams.",
                    [
                        "Cavitation-Free Cruising Helm — Keeps routine +/-10 deg course-keeping completely free of erosive bubble collapse.",
                        "SOLAS II-1 Reg. 29 Ready — Sizes the 643 kN-m stock torque, 145 mm hydraulic ram bore (160 bar), and 33.4 kW pump automatically.",
                        "Instant Nozzle Trade-Off — Compares open-rotor pull (262.8 t) against MARIN Kort 19A (383 t) and bi-directional Kort 37 (373 t).",
                    ],
                    accent="bronze",
                    highlight="Feeds exact rudder forces straight into Stage 5 virtual turning trials.",
                ),
                stat_strip(
                    36,
                    724,
                    1528,
                    130,
                    [
                        {"label": "Swirl-Adapted Twist", "value": "+/-3.77 Deg Twist", "sub": "Matched to 4.59 deg slipstream swirl across 18.3 sq m rudder", "accent": "teal"},
                        {"label": "Max Steering Lift", "value": "2,403 kN Force", "sub": "High-authority turning force at 35 deg hard-over helm", "accent": "sky"},
                        {"label": "SOLAS Steering Pump", "value": "33.4 kW · 28 Sec", "sub": "+35 to -30 deg hard-over compliance at full speed", "accent": "indigo"},
                        {"label": "Static Bollard Pull", "value": "262.8 t / 210.6 t", "sub": "Ahead / Astern net pull (80.1% reverse thrust ratio)", "accent": "bronze"},
                    ],
                ),
            ],
            "notes": (
                "Slide 22 covers Stage 3L whole-stern integration: twisted-leading-edge rudder shaping, forged rudder-stock and SOLAS 28-second steering-gear "
                "hydraulic sizing (643 kNm torque, 33.4 kW pump), and static zero-speed ahead/astern bollard pull certification including open vs Kort 19A/37 nozzle comparisons."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 23 [Layout G] — Stage 3M: Direct to Foundry, Cold-Mold CNC & CMM
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 23,
            "stage_tab": "S3",
            "kicker": "Stage 3M · Direct-to-Foundry & 5-Axis CNC Manufacturing",
            "title": "Pre-Deformed CNC Casting CAD, Workshop Drawings & Class S Inspection",
            "subtitle": "Compensating automatically for underwater blade flexing and handing the foundry watertight STEP solids & CMM inspection tables",
            "takeaway": "ISO 484-1 Class S Precision Certified · Dual Hot-Running & Cold-Mold STEP AP242 Solids Exported",
            "elements": [
                metric_bars(
                    36,
                    98,
                    680,
                    430,
                    "ISO 484-1 Class S Foundry & CNC Precision Envelope (5.14 m Rotor)",
                    "HIGHEST PRECISION TIER",
                    [
                        {
                            "label": "Propeller Mean Pitch Tolerance (+/-0.50%)",
                            "badge": "+/-32.7 mm on 6,547 mm Pitch",
                            "pct": 95,
                            "sub": "Locks exact engine-matching RPM across all five machined blades",
                            "accent": "emerald",
                        },
                        {
                            "label": "Reference 70%-Radius Thickness Tolerance (+2% / -1%)",
                            "badge": "+2.39 mm / -1.20 mm Window",
                            "pct": 92,
                            "sub": "Preserves hydrofoil cavitation bucket and DNV structural scantlings",
                            "accent": "teal",
                        },
                        {
                            "label": "Outer Tip Radius & Blade Indexing Symmetry",
                            "badge": "+/-2.57 mm Tip · +/-0.25 Deg Spacing",
                            "pct": 97,
                            "sub": "Eliminates mass unbalance and shaft-rate vibration at 185.8 RPM",
                            "accent": "sky",
                        },
                    ],
                    accent="teal",
                    footnote="Anti-singing trailing-edge bevel (minimum 1.21 mm edge) built directly into exported 3D CAD.",
                ),
                pillar_card(
                    36,
                    542,
                    680,
                    312,
                    "WHY FOUNDRIES & PATTERN MAKERS LOVE ADRITI",
                    "Cold-Mold Pre-Deformation Built Right In",
                    "Under 1,511 kN of water thrust, bronze blades flex slightly (2.55 mm at flank power). If a foundry machines the running shape cold, it deflects off-pitch at sea.",
                    [
                        "Automatic Cold-Mold Unloading — Pre-bends the unloaded 3D CNC solid in reverse so it flexes into the exact target shape underway.",
                        "Zero Manual CAD Redrawing — Exports watertight STEP AP242 solids plus Excel/CSV coordinate-measuring-machine (CMM) check sheets.",
                    ],
                    accent="bronze",
                ),
                visual_card(
                    732,
                    98,
                    832,
                    756,
                    "Automated 4-View Naval Workshop Drawing & Foil Sections",
                    "prop_drawing",
                    "Generated automatically alongside watertight 3D STEP AP242 CAD for classification approval and shop-floor QA.",
                    tag="Workshop Blueprint",
                    accent="bronze",
                ),
            ],
            "notes": (
                "Slide 23 demonstrates Stage 3M direct-to-foundry readiness. Adriti automatically computes the cold-mold unloaded 3D casting geometry "
                "(so the blade flexes into the exact optimal shape under water load), generates traditional 4-view naval workshop drawings, "
                "and exports watertight STEP AP242 CAD plus ISO 484-1 Class S CMM inspection spreadsheets."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 24 [Layout E] — Stage 4A: Hull-and-Propeller Self-Propulsion Match
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 24,
            "stage_tab": "S4",
            "kicker": "Stage 4A · Hull & Propeller Operating Together",
            "title": "True Self-Propulsion Match: Exact Shaft RPM & Main Engine Power",
            "subtitle": "Spinning the custom 3D propeller directly behind the 3D ship hull in water to lock trial speed, shaft RPM, and engine megawatts",
            "takeaway": "Exact 108.38 RPM Balance (0.00% Drift) · 63.9% Propulsive Efficiency · 8.39 MW Calm Trial -> 9.85 MW Service Engine Power",
            "elements": [
                visual_card(
                    36,
                    98,
                    872,
                    394,
                    "Stage 4 Workspace — Two-Pass Hull-Propeller Coupling & Powering Sign-Off",
                    "ui_stage4",
                    "Live self-propulsion dashboard confirming exact two-pass RPM convergence, hull suction, and main-engine brake power.",
                    tag="Stage 4 Live UI",
                    accent="emerald",
                    window_chrome=True,
                ),
                visual_card(
                    36,
                    506,
                    872,
                    348,
                    "From Hull Drag to Main Engine Selection: Complete Twin-Shaft Power Chain",
                    "chart_power_chain",
                    "Clear power progression from 5.57 MW hull towing need to 8.39 MW calm trial and 9.85 MW all-weather main engine power.",
                    tag="Engine Power Chain",
                    accent="emerald",
                ),
                pillar_card(
                    924,
                    98,
                    640,
                    242,
                    "WHAT IT DOES",
                    "Measures How Propeller Suction & Hull Flow Interact",
                    "When a propeller spins behind a ship, its suction slightly pulls back on the stern (2.75% thrust deduction) while accelerating stern boundary-layer water.",
                    [
                        "Finds the exact self-propulsion shaft speed (108.38 RPM) where propeller thrust equals real ship drag.",
                    ],
                    accent="emerald",
                ),
                pillar_card(
                    924,
                    354,
                    640,
                    242,
                    "HOW IT WORKS",
                    "Automated Two-Pass Hull-Propeller Feedback Loop",
                    "Places the Stage 3 propeller's real 3D thrust and swirl forces directly inside the Stage 2 virtual towing tank and iterates until RPM settles to 0.00% drift.",
                    [
                        "Applies standard 15% weather sea margin and shaft-bearing losses to size prime-mover brake power.",
                    ],
                    accent="teal",
                ),
                pillar_card(
                    924,
                    610,
                    640,
                    244,
                    "KEY STRENGTH",
                    "De-Risks Speed-Power Contract Guarantees Before Sea Trials",
                    "Shipyards sign strict contract penalties on trial speed and engine load. Two-way hull-propeller coupling eliminates nasty RPM or speed shortfalls on delivery day.",
                    [
                        "8.39 MW Calm-Water Trial · 9.65 MW With 15% Weather Margin · 9.85 MW Engine Power.",
                    ],
                    accent="sky",
                    highlight="Strength: 63.9% behind-hull propulsive efficiency (up from 55.3% legacy baseline).",
                ),
            ],
            "notes": (
                "Slide 24 explains Stage 4A self-propulsion in crisp executive terms. Instead of estimating hull-propeller interaction from textbook factors, "
                "Adriti runs the custom 3D propeller inside the 3D virtual towing tank behind the hull, locking the exact 108.38 RPM equilibrium speed (0.00% drift), "
                "8.39 MW calm-water trial power, and 9.85 MW all-weather main-engine power."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 25 [Layout G] — Stage 4B: Fuel Burn, IMO Carbon & Traceability
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 25,
            "stage_tab": "S4",
            "kicker": "Stage 4B · Verified Fuel Savings, Decarbonization & Audit Trail",
            "title": "Audited Daily Fuel Burn, IMO Carbon Compliance & Design Traceability",
            "subtitle": "Translating hydrodynamic efficiency directly into tonnes of fuel saved, annual CO2 reductions, and tamper-proof stage tracking",
            "takeaway": "-8.05 Tonnes/Day Fuel Saved · -1,770 Tonnes/Year Fuel · -5,513 Tonnes/Year CO2 Abated · Zero Outdated Reports",
            "elements": [
                metric_bars(
                    36,
                    98,
                    700,
                    446,
                    "Verified Fuel & Carbon Reductions (220 Operational Sea Days / Year)",
                    "AUDITED PHYSICAL TONNAGE",
                    [
                        {
                            "label": "Daily Ship Fuel Burn at 20 Knots (50.1 -> 42.05 t/day)",
                            "badge": "-8.05 Tonnes Fuel Saved / Day",
                            "pct": 84,
                            "sub": "87.6 kg per nautical mile based on certified main-engine specific fuel rate",
                            "accent": "emerald",
                        },
                        {
                            "label": "Annual Fleet Fuel Consumption (11,021 -> 9,250 t/yr)",
                            "badge": "-1,770 Tonnes Fuel Saved / Year",
                            "pct": 84,
                            "sub": "Extends naval unrefueled cruising range by +19% on the exact same bunker tanks",
                            "accent": "teal",
                        },
                        {
                            "label": "Annual Carbon Dioxide Emissions (34,319 -> 28,806 tCO2/yr)",
                            "badge": "-5,513 Tonnes CO2 Cut / Year",
                            "pct": 84,
                            "sub": "Automatic IMO EEDI, EEXI, and annual CII carbon-intensity rating ledger",
                            "accent": "sky",
                        },
                    ],
                    accent="emerald",
                    footnote="100% physical fuel-mass & CO2 accounting — backed directly by Stage 4 coupled engine power.",
                ),
                pillar_card(
                    36,
                    558,
                    700,
                    296,
                    "BUILT-IN GOVERNANCE · TAMPER-PROOF DIGITAL THREAD",
                    "Every Number Traces Back to the Exact Hull & Blade",
                    "Classification reviewers and shipowners need absolute certainty that fuel and speed claims match the latest CAD revision.",
                    [
                        "Six Linked Digital Fingerprints — Links Hull, Tow-Tank, Propeller, Self-Propulsion, Sea Trials, and Final Dossier automatically.",
                        "Zero Stale-Data Risk — Currently 0 stale stages across all 6 steps; any upstream tweak instantly flags downstream reports to update.",
                    ],
                    accent="emerald",
                ),
                visual_card(
                    752,
                    98,
                    812,
                    756,
                    "Executive Comparison: Power, Daily Fuel, Annual CO2 & Vibration Reductions",
                    "chart_gains",
                    "Clear client-ready proof of fuel tonnage, CO2 abatement, and comfort improvements from wake-adapted propulsion.",
                    tag="Verified Client Impact",
                    accent="emerald",
                ),
            ],
            "notes": (
                "Slide 25 shows how Stage 4B converts megawatt reductions into audited daily fuel tonnage (42.05 vs 50.10 tonnes/day, saving 8.05 tonnes/day), "
                "annual fuel savings (1,770 tonnes/year), annual CO2 cuts (5,513 tonnes/year, plus +19% unrefueled mission range), and IMO EEDI/EEXI/CII compliance — "
                "all locked by an automatic 6-stage digital audit trail."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 26 [Layout E] — Stage 5A: Virtual Sea Trials (Turning & Zig-Zag)
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 26,
            "stage_tab": "S5",
            "kicker": "Stage 5A · Virtual Sea Trials Before Cutting Steel",
            "title": "Testing Full 6-Degree-of-Freedom IMO Turning & Zig-Zag Agility",
            "subtitle": "Proving harbor maneuverability, turning radius, roll heel in turns, and course-checking agility months before sea trials",
            "takeaway": "100% IMO Maneuvering Pass: 2.42x Length Turning Advance (Limit 4.5x) · 2.05x Tactical Diameter (Limit 5.0x)",
            "elements": [
                visual_card(
                    36,
                    98,
                    872,
                    394,
                    "Stage 5 Workspace — Interactive 6-DOF Turning Circle, Zig-Zag & Seakeeping Simulator",
                    "ui_stage5",
                    "Run standard IMO maneuvers, inspect coupled roll angles during hard turns, and export digital-twin autopilot models.",
                    tag="Stage 5 Live UI",
                    accent="violet",
                    window_chrome=True,
                ),
                visual_card(
                    36,
                    506,
                    872,
                    348,
                    "Virtual Sea-Trial Scorecard — Turning Circle, Emergency Stop & All-Weather Envelope",
                    "chart_sea_trials",
                    "Tight 2.4x ship-length turning advance — nearly twice as agile as the 4.5x IMO regulatory maximum.",
                    tag="Virtual Sea Trials",
                    accent="violet",
                ),
                pillar_card(
                    924,
                    98,
                    640,
                    242,
                    "WHAT IT DOES",
                    "Runs Standard IMO Delivery Trials on Your Desktop",
                    "Simulates all six ship motions together (forward surge, sideways drift, heave, roll, pitch, and yaw) during 35-degree hard-over turns and 10/10 & 20/20 zig-zags.",
                    [
                        "Predicts outward roll heel (-3.14 deg) and natural speed drop (40.7%) in tight high-speed turns.",
                    ],
                    accent="violet",
                ),
                pillar_card(
                    924,
                    354,
                    640,
                    242,
                    "HOW IT WORKS",
                    "Powered Directly by Your Ship's Real Hull, Blade & Rudder",
                    "Zero generic lookup guesses — uses Stage 1 stability & appendage damping, Stage 2 hull drag, Stage 3 propeller & twisted-rudder forces, and Stage 4 wake.",
                    [
                        "Tests twin-shaft differential thrust and rudder-jam scenarios for safety and redundancy studies.",
                    ],
                    accent="indigo",
                ),
                pillar_card(
                    924,
                    610,
                    640,
                    244,
                    "KEY STRENGTH",
                    "Exports Live Digital Twins for Bridge & Autopilot Teams",
                    "Hands control-system engineers a ready-to-run standalone Python simulator and MATLAB/Simulink package for hardware-in-the-loop autopilot tuning.",
                    [
                        "10/10 Zig-Zag Overshoot: 7.36 deg (Limit 11.9 deg PASS) · 20/20 Overshoot: 20.18 deg (Limit 25.0 deg PASS).",
                    ],
                    accent="emerald",
                    highlight="Strength: Proves rudder & propulsion sizing meet IMO maneuverability on Day 1.",
                ),
            ],
            "notes": (
                "Slide 26 showcases Stage 5A virtual sea trials. Because Adriti already knows the exact hull stability, drag, propeller thrust, and twisted-rudder "
                "lift, it simulates full 6-degree-of-freedom IMO turning circles (2.42x ship length advance vs 4.5x limit) and zig-zag course-checking trials "
                "automatically — and exports standalone Python and MATLAB/Simulink digital twins."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 27 [Layout F] — Stage 5B: Emergency Crash-Stop & 360-Deg Weather
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 27,
            "stage_tab": "S5",
            "kicker": "Stage 5B · Emergency Stopping & Rough-Ocean Mission Readiness",
            "title": "Emergency CPP Crash-Stop & 360-Degree All-Weather / Helicopter Limits",
            "subtitle": "Proving collision-avoidance stopping distance and certifying crew comfort & flight-deck safety across rough seas",
            "takeaway": "Full 20 Knots to Dead-in-Water in 46.9 Seconds (255 m = 1.8x Ship Length) · 93.1% Helicopter Flight-Deck Availability",
            "elements": [
                step_ribbon(
                    36,
                    98,
                    1528,
                    150,
                    [
                        {
                            "num": "01",
                            "title": "15-Second Full-Astern Slew",
                            "body": "Commands the controllable-pitch blades from +30.1 deg ahead to -26.0 deg full astern in 15 seconds, unleashing 3,719 kN of braking thrust.",
                            "accent": "violet",
                        },
                        {
                            "num": "02",
                            "title": "Verify Collision-Stop Distance",
                            "body": "Brings the 8,646-tonne ship from 20 knots to a complete halt in 46.9 seconds and 255 m — over 8x shorter than the IMO 15-length limit.",
                            "accent": "emerald",
                        },
                        {
                            "num": "03",
                            "title": "Map 360-Deg Sea-State Limits",
                            "body": "Evaluates head, beam, and following waves across Sea States 4 to 6 for bow slamming, crew motion sickness, and helicopter landing safety.",
                            "accent": "sky",
                        },
                    ],
                    accent="violet",
                ),
                visual_card(
                    36,
                    264,
                    820,
                    446,
                    "Client Sea-Trial Overview — Turning Agility, 47-Second Crash-Stop & 360-Deg Weather Polar",
                    "chart_sea_trials",
                    "Clear visual proof of turning margin, emergency stopping distance (255 m), and all-heading rough-weather capability.",
                    tag="Mission Readiness",
                    accent="violet",
                ),
                metric_bars(
                    872,
                    264,
                    692,
                    446,
                    "Emergency Stopping & Rough-Sea Operability Margins",
                    "IMO & NATO CERTIFIED",
                    [
                        {
                            "label": "Emergency Crash-Stop Distance (1.80x vs 15.0x IMO Limit)",
                            "badge": "255 m Stop · 88% Safety Margin",
                            "pct": 88,
                            "sub": "Twin outward-turning CPP stops dead straight with 0.0 m sideways drift",
                            "accent": "emerald",
                        },
                        {
                            "label": "Helicopter Flight-Deck Operability (Sea States 4 to 6)",
                            "badge": "93.1% All-Heading Availability",
                            "pct": 93,
                            "sub": "Safe roll, pitch, and vertical deck motion across 0 to 360 deg wave headings",
                            "accent": "violet",
                        },
                        {
                            "label": "NATO STANAG 4154 Crew Transit Comfort & Slamming",
                            "badge": "Zero Bow Slams · 6.3% Motion Index",
                            "pct": 87,
                            "sub": "Mild 0.037 g bridge vertical acceleration keeps crew effective on long patrols",
                            "accent": "sky",
                        },
                    ],
                    accent="violet",
                    footnote="Gives operators a practical bridge polar chart showing safe headings in heavy weather.",
                ),
                stat_strip(
                    36,
                    724,
                    1528,
                    130,
                    [
                        {"label": "Time to Full Stop", "value": "46.9 Seconds", "sub": "From 20.0 knots full ahead to dead-in-water", "accent": "emerald"},
                        {"label": "Stopping Head-Reach", "value": "255.4 Meters", "sub": "1.80 ship lengths vs 15.0 ship-length IMO maximum", "accent": "violet"},
                        {"label": "Peak Astern Braking", "value": "379 Tonnes Brake", "sub": "3,719 kN reverse thrust achieved 10.2 s into maneuver", "accent": "bronze"},
                        {"label": "Flight-Deck SHOL", "value": "93.1% Operable", "sub": "High aviation & boarding availability in rough seas", "accent": "sky"},
                    ],
                ),
            ],
            "notes": (
                "Slide 27 covers Stage 5B emergency crash-stop performance and 360-degree rough-water operability. "
                "Thanks to controllable-pitch blade reversal in 15 seconds, the 8,646-tonne vessel stops from 20 knots in just 46.9 seconds and 255 meters "
                "(1.8 ship lengths vs the 15-length IMO limit), while achieving 93.1% all-heading helicopter flight-deck operability."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 28 [Layout H-5] — Stage 6A: Five Independent Safety Gates
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 28,
            "stage_tab": "S6",
            "kicker": "Stage 6A · Built-In Checks & Balances Quality Assurance",
            "title": "Five Independent Engineering Safety Gates Before Any Design Signs Off",
            "subtitle": "An impartial, read-only automated reviewer audits clearance, thrust, noise, structural strength, and CNC precision independently",
            "takeaway": "5 of 5 Independent Safety Gates Certified · Zero Advisories · Tamper-Proof Chief Engineer Sign-Off",
            "elements": [
                bento_grid(
                    36,
                    98,
                    1528,
                    256,
                    cols=5,
                    gap=12.0,
                    tiles=[
                        {
                            "tag": "SAFETY GATE 01",
                            "title": "3D Solid & Clearance",
                            "metric": "602 mm Blade Gap",
                            "body": "Confirms watertight 3D solid, 261 mm fillet gap, clash-free CPP reversal & 1.21 mm anti-singing edge.",
                            "accent": "emerald",
                        },
                        {
                            "tag": "SAFETY GATE 02",
                            "title": "Exact Thrust & RPM",
                            "metric": "0.03% Thrust Match",
                            "body": "Verifies propeller delivers exact required ship thrust at target RPM with 0.00% self-propulsion drift.",
                            "accent": "sky",
                        },
                        {
                            "tag": "SAFETY GATE 03",
                            "title": "Vibration & Stealth",
                            "metric": "0.90 kPa · +10.2 dB",
                            "body": "Checks hull vibration (limit 1.80 kPa), 23.7-knot cavitation margin & all 29 DNV SILENT-E noise bands.",
                            "accent": "teal",
                        },
                        {
                            "tag": "SAFETY GATE 04",
                            "title": "Full-Power Strength",
                            "metric": "3.16x Sprint Safety",
                            "body": "Certifies DNV/ABS blade thickness (+18.6%), root-fillet stress & 100M-cycle seawater fatigue at 64.6 MW.",
                            "accent": "bronze",
                        },
                        {
                            "tag": "SAFETY GATE 05",
                            "title": "Foundry & CNC Ready",
                            "metric": "ISO 484-1 Class S",
                            "body": "Audits cold-mold pre-deformation convergence, Class S inspection tolerances & manifold STEP CAD.",
                            "accent": "violet",
                        },
                    ],
                ),
                visual_card(
                    36,
                    370,
                    860,
                    484,
                    "Live Stage 6 Independent 5-Gate Checks & Balances Audit Report",
                    "ui_5gate",
                    "Every gate displays its measured physical value, governing classification rule, and green PASS verdict.",
                    tag="5 of 5 Gates Passed",
                    accent="emerald",
                    window_chrome=True,
                ),
                pillar_card(
                    912,
                    370,
                    652,
                    484,
                    "KEY STRENGTH · ARCHITECTURAL SEPARATION OF DUTIES",
                    "The Solver Never Grades Its Own Homework",
                    "In critical marine and defense engineering, design generation and safety verification must be independent. Adriti builds that separation directly into the software.",
                    [
                        "Read-Only Impartial Auditor — Stage 6 re-inspects the finished 3D blade geometry and flow results from scratch and cannot silently alter numbers.",
                        "Blocks Premature Sign-Off — Refuses to stamp 'Certified' on final reports if even one safety gate fails or if any upstream stage was edited.",
                        "Multi-Grid Convergence Confidence — Includes automated coarse-medium-fine grid checks so numerical uncertainty is bounded and transparent.",
                    ],
                    accent="bronze",
                    highlight="Gives Chief Naval Architects & Classification Surveyors instant audit confidence.",
                ),
            ],
            "notes": (
                "Slide 28 highlights Stage 6A's built-in governance: five independent, read-only safety gates covering 3D clearance, exact thrust/RPM match, "
                "vibration and underwater stealth, full-sprint structural fatigue, and ISO Class S foundry tolerances. Because the auditor is read-only and "
                "separate from the design optimizer, chief engineers and classification reviewers can trust every green PASS badge."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 29 [Layout H-Split] — Stage 6B: 16+ Shipyard & Foundry Deliverables
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 29,
            "stage_tab": "S6",
            "kicker": "Stage 6B · Instant Handover to Yard, Class, Foundry & Bridge Teams",
            "title": "One Click to Complete Shipyard, Classification & Foundry Deliverables",
            "subtitle": "Eliminating weeks of manual report writing and CAD preparation with 16+ synchronized engineering deliverables",
            "takeaway": "123 Pages of Technical Reports + 3 Watertight STEP Solids + Class S Inspection Tables + 6-DOF Digital Twins",
            "elements": [
                visual_card(
                    36,
                    98,
                    636,
                    370,
                    "Stage 6 Deliverables Hub — One-Click Export & Inline Preview",
                    "ui_stage6",
                    "Export individual PDF/HTML dossiers or bundle all 16+ CAD, CMM & report files into one folder.",
                    tag="One-Click Export",
                    accent="bronze",
                    window_chrome=True,
                ),
                visual_card(
                    36,
                    484,
                    636,
                    370,
                    "Publication-Grade Technical Reports Generated Automatically",
                    "ui_v038_dossier",
                    "Clean charts, 3D views, audit tables, and digital provenance seals formatted for classification review.",
                    tag="123 Pages Total",
                    accent="sky",
                    window_chrome=True,
                ),
                bento_grid(
                    688,
                    98,
                    876,
                    756,
                    cols=3,
                    gap=12.0,
                    tiles=[
                        {
                            "tag": "REPORT 01 · 40 PAGES",
                            "title": "Unified Master Report",
                            "metric": "PDF + Interactive HTML",
                            "body": "Complete Stage 1–6 ship & propulsion summary for shipowners & project directors.",
                            "accent": "sky",
                        },
                        {
                            "tag": "REPORT 02 · 51 PAGES",
                            "title": "Virtual Tow-Tank Report",
                            "metric": "PDF + Interactive HTML",
                            "body": "Hull hydrostatics, roll stability, 3D wave patterns, drag breakdown & stern wake maps.",
                            "accent": "indigo",
                        },
                        {
                            "tag": "REPORT 03 · 26 PAGES",
                            "title": "3D Propulsor Dossier",
                            "metric": "PDF + Interactive HTML",
                            "body": "Blade geometry, cavitation/SILENT-E noise, 3D solid stress, CPP hub & rudder sign-off.",
                            "accent": "teal",
                        },
                        {
                            "tag": "REPORT 04 · 6 PAGES",
                            "title": "Tank Validation Proof",
                            "metric": "PDF + Audit Ledger",
                            "body": "Side-by-side accuracy proof against Tokyo, US Navy, MARIN & Potsdam tank tests.",
                            "accent": "emerald",
                        },
                        {
                            "tag": "3D CAD 01 · STEP AP242",
                            "title": "Hot-Running 3D Solid",
                            "metric": "Watertight B-Rep CAD",
                            "body": "Exact underway 3D rotor, compound root fillet & hub solid for assembly & CFD.",
                            "accent": "bronze",
                        },
                        {
                            "tag": "3D CAD 02 · STEP AP242",
                            "title": "Cold-Mold CNC Solid",
                            "metric": "5-Axis Pattern CAD",
                            "body": "Pre-deformed unloaded casting & milling solid compensating for underwater blade flex.",
                            "accent": "bronze",
                        },
                        {
                            "tag": "METROLOGY · EXCEL & CSV",
                            "title": "ISO 484 Class S Tables",
                            "metric": "CMM Inspection Ready",
                            "body": "Cylindrical blade section coordinates and pass/fail shop-floor tolerance envelopes.",
                            "accent": "teal",
                        },
                        {
                            "tag": "BLUEPRINT · 300 DPI",
                            "title": "4-View Naval Drawing",
                            "metric": "Workshop Print Sheet",
                            "body": "Traditional expanded blade outline, pitch/thickness profiles & transverse projection.",
                            "accent": "cyan",
                        },
                        {
                            "tag": "DIGITAL TWINS · 6-DOF",
                            "title": "Python & Simulink Twins",
                            "metric": "Autopilot & Bridge Ready",
                            "body": "Standalone 6-DOF maneuvering, CPP crash-stop & rough-sea simulator models.",
                            "accent": "violet",
                        },
                    ],
                ),
            ],
            "notes": (
                "Slide 29 showcases the sheer completeness of Stage 6B's deliverable bundle. With one click, Adriti produces 123 pages across four technical "
                "reports (PDF and interactive HTML), watertight hot-running and cold-mold 5-axis CNC STEP AP242 solids, ISO 484 Class S CMM inspection workbooks, "
                "4-view workshop drawings, and standalone Python + MATLAB/Simulink 6-DOF digital twins."
            ),
        }
    )

    # -----------------------------------------------------------------------
    # SLIDE 30 [Layout A-Close] — Turnkey Air-Gapped Deployment & Value Summary
    # -----------------------------------------------------------------------
    slides.append(
        {
            "no": 30,
            "custom_header": True,
            "stage_tab": "OVW",
            "kicker": "Deployment & Customer Value Summary",
            "title": "Ready for Your Engineering Team: Sovereign, Modern & Proven",
            "subtitle": "100% air-gapped on-premise security, seamless Ansys Fluent integration, and measurable value for every maritime stakeholder",
            "takeaway": "Adriti Maritime Studio v0.38.0 · Turnkey Air-Gapped Workstation Platform",
            "elements": [
                hero_header(
                    36,
                    16,
                    1528,
                    156,
                    "TURNKEY DEPLOYMENT · ZERO CLOUD LOCK-IN · IMMEDIATE ENGINEERING IMPACT",
                    "Deploy Adriti Studio v0.38.0 Across Your Maritime Programs",
                    "Keep classified naval hull lines and proprietary propeller IP 100% inside your facility — on standard engineering workstations.",
                    [
                        "100% Air-Gapped Local Desktop App",
                        "Ansys Fluent 2024 R1 – 2026 R1+ Ready (CPU & GPU)",
                        "Standalone Rapid 3D Mode Included",
                        "Newbuilds & Fleet Retrofits",
                    ],
                    accent="sky",
                ),
                pillar_card(
                    36,
                    186,
                    740,
                    316,
                    "DEPLOYMENT & ECOSYSTEM STRENGTHS",
                    "Fits Seamlessly Into Shipyard & Defense IT Environments",
                    "Installs cleanly as a self-contained Windows desktop studio with zero internet dependency and zero external telemetry.",
                    [
                        "Classified-Facility Air-Gap Ready — Hull CAD, stern wakes, and acoustic signatures never leave your local workstation.",
                        "Plugs Into Existing Ansys Fluent Licenses — Automates Fluent 2024 R1 through 2026 R1+ on multi-core CPUs or NVIDIA RTX GPUs — and runs rapid 3D blade design even without CFD.",
                        "Fast Onboarding for Whole Teams — Guided 1-click wizards empower junior engineers on Day 1 while giving senior specialists full 3D control.",
                    ],
                    accent="sky",
                ),
                visual_card(
                    792,
                    186,
                    772,
                    316,
                    "One Unified Platform Spanning Commercial Fleets, Tugs, Icebreakers & Defense",
                    "universal_gallery",
                    "Proven physics across 10 vessel classes and validated within 0.35% to 4.24% of international towing tanks.",
                    tag="Fleet-Wide Coverage",
                    accent="teal",
                ),
                bento_grid(
                    36,
                    516,
                    1528,
                    338,
                    cols=5,
                    gap=12.0,
                    tiles=[
                        {
                            "tag": "FOR SHIPYARDS",
                            "title": "Faster Bids, Zero Drift",
                            "metric": "Weeks -> Hours",
                            "body": "Compress tender propulsion sizing into hours and lock exact 108.4 RPM speed-power guarantees before sea trials.",
                            "accent": "sky",
                        },
                        {
                            "tag": "FOR SHIPOWNERS",
                            "title": "Fuel & Carbon Cuts",
                            "metric": "-8.05 t/Day Fuel",
                            "body": "Prove +20.4% retrofit efficiency gains, cut 5,513 tonnes of CO2 per year, and eliminate aft-deck vibration (-93.2%).",
                            "accent": "emerald",
                        },
                        {
                            "tag": "FOR NAVAL DEFENSE",
                            "title": "Sprint + ASW Stealth",
                            "metric": "+16.8 dB Quiet",
                            "body": "Combine 30-knot flank structural survival (3.16x safety) with DNV SILENT-E quiet cruising and 93.1% helideck readiness.",
                            "accent": "teal",
                        },
                        {
                            "tag": "FOR FOUNDRIES",
                            "title": "First-Time-Right CNC",
                            "metric": "Cold-Mold STEP",
                            "body": "Go straight to 5-axis milling with pre-deformed casting solids, 4-view blueprints, and ISO Class S CMM tables.",
                            "accent": "bronze",
                        },
                        {
                            "tag": "FOR CLASS & AUDIT",
                            "title": "Transparent Sign-Off",
                            "metric": "5/5 Safety Gates",
                            "body": "Review 123 pages of traceable technical dossiers backed by 4 physical tank benchmarks and independent safety gates.",
                            "accent": "violet",
                        },
                    ],
                ),
            ],
            "notes": (
                "Slide 30 closes the presentation with a clear, persuasive summary of deployment simplicity and stakeholder value: "
                "100% air-gapped on-premise security, plug-and-play compatibility with Ansys Fluent 2024 R1 through 2026 R1+ (plus standalone 3D design mode), "
                "and quantified wins for shipyards, shipowners, naval programs, propeller foundries, and classification reviewers."
            ),
        }
    )

    return slides


def build_all_slides() -> list[dict[str, Any]]:
    return build_slides_part1() + build_slides_part2()


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the Modern Client-Oriented 30-Slide Light-Theme Capabilities Presentation for Adriti Studio v0.38.0."
    )
    default_repo = Path(__file__).resolve().parent.parent
    default_coord_brain = Path(r"C:\Users\Santhan\.gemini\antigravity\brain\634c887a-d697-48fb-8b75-2cad0b1d9b42")
    default_own_brain = Path(r"C:\Users\Santhan\.gemini\antigravity\brain\26ecb20c-3ac8-4a8b-bf95-fbfbeefe9502")
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    parser.add_argument("--coord-brain", type=Path, default=default_coord_brain)
    parser.add_argument("--own-brain", type=Path, default=default_own_brain)
    parser.add_argument("--out-dir", type=Path, default=default_coord_brain / "presentation_v038")
    parser.add_argument("--skip-png", action="store_true", help="Skip headless browser 1600x900 PNG slide rendering")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = "Adriti_Maritime_Studio_v0.38.0_Comprehensive_Capabilities_Presentation"
    out_pptx = out_dir / f"{stem}.pptx"
    out_pdf = out_dir / f"{stem}.pdf"
    out_html = out_dir / f"{stem}.html"
    slides_png_dir = out_dir / "slides_png"

    print("[1/5] Resolving & auto-trimming Stage 1-6 UI screenshots, 3D hero crops & client infographics...")
    assets = resolve_assets(args.repo_root, args.coord_brain, args.own_brain, out_dir)
    print(f"      Loaded {len(assets)} visual assets.")

    print("[2/5] Validating 30-slide 8-layout modern Bento scene graph...")
    slides = build_all_slides()
    validate_slides(slides, assets)
    print("      Layout validation PASS: 30 slides, 8 distinct layouts, 0 overlaps.")

    print(f"[3/5] Exporting native rounded-card PPTX -> {out_pptx}")
    export_pptx(slides, assets, out_pptx)

    print(f"[4/5] Exporting high-DPI selectable-text vector PDF -> {out_pdf}")
    export_pdf(slides, assets, out_pdf)

    print(f"[5/5] Exporting standalone interactive HTML5 Bento deck -> {out_html}")
    export_html(slides, assets, out_html)

    if not args.skip_png:
        print(f"[PNG] Rendering 30 slides at exact 1600x900 -> {slides_png_dir}")
        pngs = render_slides_png(out_html, slides_png_dir)
        print(f"      Rendered {len(pngs)} slide PNGs ({pngs[0].name} .. {pngs[-1].name}).")

    print("DONE:")
    for p in (out_pptx, out_pdf, out_html):
        print(f"  {p.name}: {p.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
