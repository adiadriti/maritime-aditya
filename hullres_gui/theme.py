"""
theme.py — the Adriti design system applied to Qt.

Tokens are those of the Adriti Design System (colours sampled from the logo and
the technical-report deck): navy #1B365D is the structural colour, amber
#B45309 the only accent, white pages, hairline borders, square corners, flat
fills, no shadows. Type is Cambria Bold for titles and big numbers and Calibri
for everything else; when those Microsoft fonts are not installed the
metric-compatible open fonts Caladea / Carlito bundled under assets/fonts are
registered and used instead (SIL OFL, see assets/fonts/OFL.txt).

Qt style sheets cannot express letter-spacing or text-transform, so caps
labels are upper-cased in code and tracked with QFont (see ``caps_font``).
"""

from __future__ import annotations

from pathlib import Path

from qtpy import QtGui, QtWidgets
from qtpy.QtCore import Qt

ASSETS = Path(__file__).resolve().parent / "assets"

# ---- colour tokens -----------------------------------------------------------------------
C = {
    # brand (logo)
    "brand_blue": "#1C4586", "brand_orange": "#EF7F1A", "brand_charcoal": "#2B2A29",
    # navy — primary structural colour
    "navy_900": "#1B365D", "navy_600": "#3B4B86", "navy_500": "#4A6FA5", "navy_300": "#93A8C8", "navy_200": "#C8D2E0", "navy_50": "#EEF2F7",
    # amber — accent
    "amber_800": "#92400E", "amber_700": "#B45309", "amber_400": "#E8A15A", "amber_100": "#FBEFE0", "amber_50": "#FFF4E6",
    # semantic
    "red_900": "#7F1D1D", "red_700": "#B91C1C", "red_50": "#F8E7E7",
    "green_900": "#14532D", "green_800": "#166534", "green_100": "#D9F2E1", "green_50": "#E7F2EA",
    # neutrals
    "ink_900": "#1F2937", "ink_600": "#4B5563", "ink_500": "#6B7280", "ink_400": "#9CA3AF", "ink_300": "#D1D5DB", "ink_200": "#E5E7EB", "ink_50": "#F9FAFB",
    "white": "#FFFFFF", "cream": "#F4F1EC",
}
NAVY, AMBER, INK = C["navy_900"], C["amber_700"], C["ink_900"]
NAVY_HOVER = "#182F52"        # brightness(0.88) of navy — primary button hover
AMBER_HOVER = "#9E4908"
STATUS = {"good": (C["green_800"], C["green_50"], C["green_900"]), "warn": (C["amber_700"], C["amber_100"], C["amber_800"]),
          "bad": (C["red_700"], C["red_50"], C["red_900"]), "info": (C["navy_900"], C["navy_50"], C["navy_900"]),
          "neutral": (C["ink_500"], C["ink_50"], C["ink_600"])}
CHART = [C["navy_900"], C["navy_500"], C["amber_700"], C["red_700"], C["ink_400"], C["green_800"]]
# viewport (CAD renders on white: cool grey-blue; accent for the waterline and selection)
VIEW = {
    "background": "#FFFFFF", "hull_dry": "#A9B9CF", "hull_wet": C["navy_500"], "hull_ghost": C["navy_200"], "waterline": AMBER,
    "selected": C["amber_400"], "water_plane": C["navy_300"], "plane_edges": AMBER, "boi": C["green_800"], "boi_widget": AMBER,
    "free_surface": C["navy_300"], "axes": (C["navy_900"], C["amber_700"], C["ink_500"]), "text": INK,
    "roles": {"inflow": C["navy_500"], "outflow": C["amber_400"], "side": C["ink_400"], "midplane": C["navy_300"], "midplane_finer": C["navy_300"],
              "top": C["navy_200"], "bottom": C["ink_500"], "interface": C["navy_300"], "ship": "#A9B9CF"},
    "groups": [C["red_700"], C["green_800"], C["navy_600"], C["amber_800"], C["ink_500"], C["navy_500"]],
}

_fonts = {"body": "Calibri", "heading": "Cambria", "mono": "Consolas"}


def register_fonts(app: QtWidgets.QApplication) -> dict:
    """Use Calibri / Cambria when installed; otherwise register the bundled Carlito / Caladea."""
    db = QtGui.QFontDatabase
    installed = set(db.families())
    for f in sorted((ASSETS / "fonts").glob("*.ttf")):
        db.addApplicationFont(str(f))
    installed_after = set(db.families())
    _fonts["body"] = "Calibri" if "Calibri" in installed else ("Carlito" if "Carlito" in installed_after else "Segoe UI")
    _fonts["heading"] = "Cambria" if "Cambria" in installed else ("Caladea" if "Caladea" in installed_after else "Georgia")
    _fonts["mono"] = "Consolas" if "Consolas" in installed else ("DejaVu Sans Mono" if "DejaVu Sans Mono" in installed else "monospace")
    return dict(_fonts)


def fonts() -> dict:
    return dict(_fonts)


def caps_font(size_px: int = 12, bold: bool = True, family: str | None = None) -> QtGui.QFont:
    """Bold caps label with 0.1 em tracking (the deck's kicker / card-header style)."""
    f = QtGui.QFont(family or _fonts["body"])
    f.setPointSizeF(size_px * 0.75)
    f.setBold(bold)
    f.setLetterSpacing(QtGui.QFont.PercentageSpacing, 110)
    return f


def heading_font(size_px: int = 20) -> QtGui.QFont:
    f = QtGui.QFont(_fonts["heading"])
    f.setPointSizeF(size_px * 0.75)
    f.setBold(True)
    return f


def body_font(size_px: int = 14, bold: bool = False, italic: bool = False) -> QtGui.QFont:
    f = QtGui.QFont(_fonts["body"])
    f.setPointSizeF(size_px * 0.75)
    f.setBold(bold)
    f.setItalic(italic)
    return f


def _write_chevron_png(path: Path, rgb: tuple[int, int, int], up: bool) -> Path:
    """Generate a crisp anti-aliased RGBA chevron PNG without requiring an active QGuiApplication."""
    import struct
    import zlib

    w, h = 20, 12
    cx = (w - 1) / 2.0
    # V or ^ stroke from x=4..15, y=3..8
    ax, ay = 4.5, (8.0 if up else 3.0)
    bx, by = cx, (3.0 if up else 8.0)
    dx, dy = (w - 1) - 4.5, (8.0 if up else 3.0)
    half_t = 1.15

    def seg_dist(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
        vx, vy = x1 - x0, y1 - y0
        ln2 = vx * vx + vy * vy
        t = max(0.0, min(1.0, ((px - x0) * vx + (py - y0) * vy) / ln2))
        qx, qy = x0 + t * vx, y0 + t * vy
        return ((px - qx) ** 2 + (py - qy) ** 2) ** 0.5

    raw = bytearray()
    r, g, b = rgb
    for y in range(h):
        raw.append(0)  # filter type 0
        for x in range(w):
            dist = min(seg_dist(x, y, ax, ay, bx, by), seg_dist(x, y, bx, by, dx, dy))
            cov = max(0.0, min(1.0, half_t + 0.5 - dist))
            raw.extend((r, g, b, int(round(cov * 255))))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return path


def _chevron_paths() -> dict[str, str]:
    specs = {
        "up": ("chevron_up.png", (27, 54, 93), True),
        "down": ("chevron_down.png", (27, 54, 93), False),
        "up_disabled": ("chevron_up_disabled.png", (156, 163, 175), True),
        "down_disabled": ("chevron_down_disabled.png", (156, 163, 175), False),
    }
    out = {}
    for key, (fname, rgb, up) in specs.items():
        p = ASSETS / fname
        if not p.is_file():
            try:
                _write_chevron_png(p, rgb, up)
            except OSError:
                pass
        out[key] = p.as_posix()
    return out


def qss() -> str:
    body, head, mono = _fonts["body"], _fonts["heading"], _fonts["mono"]
    check = (ASSETS / "check.png").as_posix()
    chev = _chevron_paths()
    return f"""
QWidget {{ font-family: "{body}"; font-size: 14px; color: {INK}; }}
QMainWindow, QDialog, QStackedWidget, QScrollArea, QSplitter {{ background: {C['white']}; }}
QToolTip {{ background: {C['white']}; color: {INK}; border: 1px solid {C['ink_300']}; padding: 4px 6px; }}
QMenu {{ background: {C['white']}; color: {INK}; border: 1px solid {C['ink_300']}; padding: 4px 0; }}
QMenu::item {{ background: transparent; color: {INK}; padding: 6px 24px 6px 14px; }}
QMenu::item:selected {{ background: {C['navy_50']}; color: {NAVY}; }}
QMenu::item:disabled {{ color: {C['ink_400']}; background: transparent; }}
QMenu::separator {{ height: 1px; background: {C['ink_200']}; margin: 4px 0; }}

/* ---- buttons: caps, square, flat (design-system Button) ---- */
QPushButton {{ background: {C['white']}; color: {NAVY}; border: 1px solid {C['ink_300']}; border-radius: 0; padding: 0 16px; min-height: 32px; font-weight: 700; font-size: 12px; }}
QPushButton:hover {{ background: {C['navy_50']}; }}
QPushButton:pressed {{ background: {C['navy_200']}; }}
QPushButton:disabled {{ color: {C['ink_400']}; border-color: {C['ink_200']}; background: {C['white']}; }}
QPushButton:checked {{ background: {NAVY}; color: {C['white']}; border-color: {NAVY}; }}
QPushButton#primary {{ background: {NAVY}; color: {C['white']}; border: 1px solid {NAVY}; }}
QPushButton#primary:hover {{ background: {NAVY_HOVER}; }}
QPushButton#primary:disabled {{ background: {C['navy_300']}; border-color: {C['navy_300']}; color: {C['white']}; }}
QPushButton#accent {{ background: {AMBER}; color: {C['white']}; border: 1px solid {AMBER}; }}
QPushButton#accent:hover {{ background: {AMBER_HOVER}; }}
QPushButton#ghost {{ background: transparent; border: 1px solid transparent; }}
QPushButton#ghost:hover {{ background: {C['navy_50']}; }}
QPushButton#ghost:disabled {{ color: {C['ink_400']}; border: 1px solid transparent; background: transparent; }}
QPushButton#danger {{ background: {C['white']}; color: {C['red_700']}; border: 1px solid {C['red_700']}; }}
QPushButton#danger:hover {{ background: {C['red_50']}; }}
QPushButton#danger:disabled {{ color: {C['ink_400']}; border-color: {C['ink_200']}; background: {C['white']}; }}

/* ---- inputs: 1 px hairline, 2 px navy edge on focus ---- */
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{ background: {C['white']}; border: 1px solid {C['ink_300']}; border-radius: 0; padding: 0 8px; min-height: 30px; selection-background-color: {C['navy_200']}; selection-color: {INK}; }}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus {{ border: 2px solid {NAVY}; padding: 0 7px; }}
QLineEdit:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled, QComboBox:disabled {{ background: {C['ink_50']}; color: {C['ink_400']}; }}
QDoubleSpinBox::up-button, QSpinBox::up-button, QDoubleSpinBox::down-button, QSpinBox::down-button {{ width: 18px; border-left: 1px solid {C['ink_300']}; background: {C['ink_50']}; }}
QDoubleSpinBox::up-button:hover, QSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover, QSpinBox::down-button:hover {{ background: {C['navy_50']}; }}
QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {{ image: url("{chev['up']}"); width: 10px; height: 6px; }}
QDoubleSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:off, QSpinBox::up-arrow:disabled, QSpinBox::up-arrow:off {{ image: url("{chev['up_disabled']}"); width: 10px; height: 6px; }}
QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {{ image: url("{chev['down']}"); width: 10px; height: 6px; }}
QDoubleSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:off, QSpinBox::down-arrow:disabled, QSpinBox::down-arrow:off {{ image: url("{chev['down_disabled']}"); width: 10px; height: 6px; }}
QComboBox::drop-down {{ width: 24px; border-left: 1px solid {C['ink_300']}; background: {C['ink_50']}; }}
QComboBox::drop-down:hover {{ background: {C['navy_50']}; }}
QComboBox::down-arrow {{ image: url("{chev['down']}"); width: 10px; height: 6px; }}
QComboBox::down-arrow:disabled {{ image: url("{chev['down_disabled']}"); width: 10px; height: 6px; }}
QComboBox QAbstractItemView {{ background: {C['white']}; color: {INK}; border: 1px solid {C['ink_300']}; selection-background-color: {C['navy_50']}; selection-color: {INK}; outline: 0; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {C['ink_400']}; background: {C['white']}; }}
QCheckBox::indicator:checked {{ background: {NAVY}; border-color: {NAVY}; image: url("{check}"); }}
QCheckBox::indicator:disabled {{ border-color: {C['ink_300']}; background: {C['ink_50']}; }}
QSlider::groove:horizontal {{ height: 2px; background: {C['ink_300']}; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -7px 0; background: {NAVY}; border: 1px solid {NAVY}; border-radius: 7px; }}
QSlider::sub-page:horizontal {{ background: {NAVY}; }}

/* ---- tables and trees: navy header row, hairlines, zebra ---- */
QTableWidget, QTableView, QTreeWidget, QTreeView, QListWidget {{ background: {C['white']}; alternate-background-color: {C['ink_50']}; border: 1px solid {C['ink_300']}; gridline-color: {C['ink_300']}; selection-background-color: {C['navy_50']}; selection-color: {INK}; outline: 0; }}
QHeaderView::section {{ background: {NAVY}; color: {C['white']}; font-weight: 700; font-size: 12px; padding: 0 10px; min-height: 32px; border: none; border-right: 1px solid {C['navy_600']}; }}
QTableCornerButton::section {{ background: {NAVY}; border: none; }}
QListWidget::item {{ padding: 6px 8px; border-bottom: 1px solid {C['ink_200']}; }}
QListWidget::item:selected {{ background: {C['navy_50']}; color: {INK}; border-left: 3px solid {NAVY}; }}

/* ---- text areas ---- */
QPlainTextEdit, QTextEdit {{ background: {C['ink_50']}; color: {C['ink_600']}; border: 1px solid {C['ink_300']}; font-family: "{mono}"; font-size: 12px; selection-background-color: {C['navy_200']}; }}
QPlainTextEdit#console {{ border-top: 1px solid {C['ink_300']}; border-left: none; border-right: none; border-bottom: none; }}

/* ---- scroll bars, splitters, progress ---- */
QScrollArea {{ border: none; background: {C['white']}; }}
QScrollBar:vertical {{ background: {C['ink_50']}; width: 10px; margin: 0; border-left: 1px solid {C['ink_200']}; }}
QScrollBar::handle:vertical {{ background: {C['ink_300']}; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {C['ink_400']}; }}
QScrollBar:horizontal {{ background: {C['ink_50']}; height: 10px; margin: 0; border-top: 1px solid {C['ink_200']}; }}
QScrollBar::handle:horizontal {{ background: {C['ink_300']}; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QSplitter::handle {{ background: {C['ink_200']}; }}
QSplitter::handle:hover {{ background: {C['amber_400']}; }}
QSplitter::handle:horizontal {{ width: 6px; }}
QSplitter::handle:vertical {{ height: 6px; }}
QProgressBar {{ background: #ECEAE4; color: #111827; font-weight: 700; text-align: center; border: none; border-radius: 0; max-height: 6px; }}
QProgressBar::chunk {{ background: #F59E0B; }}

/* ---- named pieces of the chrome ---- */
QFrame#spine {{ background: {NAVY}; }}
QFrame#nav {{ background: {C['white']}; border-right: 1px solid {C['ink_300']}; }}
QFrame#navItem {{ background: {C['white']}; border-bottom: 1px solid {C['ink_200']}; }}
QFrame#navItem:hover {{ background: {C['navy_50']}; }}
QFrame#navItem[active="true"] {{ background: {NAVY}; }}
QFrame#navItem[active="true"] QLabel#navTitle, QFrame#navItem[active="true"] QLabel#navCaption {{ color: {C['white']}; }}
QFrame#navItem QLabel#navTitle {{ color: {NAVY}; font-weight: 700; font-size: 14px; }}
QFrame#navItem QLabel#navCaption {{ color: {C['ink_500']}; font-size: 12px; }}
QFrame#navItem QLabel#navNumber {{ background: {AMBER}; color: {C['white']}; font-family: "{head}"; font-weight: 700; font-size: 13px; min-width: 26px; max-width: 26px; min-height: 26px; max-height: 26px; border-radius: 13px; }}
QFrame#header {{ background: {C['white']}; border-bottom: 1px solid {C['ink_300']}; }}
QFrame#actionBar {{ background: {C['white']}; border-bottom: 1px solid {C['ink_200']}; }}
QFrame#accentRule {{ background: {AMBER}; min-height: 4px; max-height: 4px; min-width: 60px; max-width: 60px; }}
QLabel#appTitle {{ font-family: "{head}"; font-weight: 700; font-size: 22px; color: {NAVY}; }}
QLabel#appSubtitle {{ color: {C['ink_500']}; font-size: 13px; }}
QLabel#kicker {{ color: {C['ink_500']}; font-weight: 700; font-size: 11px; }}
QLabel#wordmark {{ color: {C['brand_charcoal']}; font-weight: 700; font-size: 22px; }}
QFrame#callout {{ background: {NAVY}; }}
QFrame#callout QLabel {{ color: {C['white']}; }}
QLabel#calloutLabel {{ color: {C['amber_400']}; font-weight: 700; font-size: 12px; }}
QLabel#calloutText {{ color: {C['white']}; font-size: 13px; }}

/* ---- panel (card) : navy header strip + white / cream body ---- */
QFrame#panel {{ background: {C['white']}; border: 1px solid {C['ink_300']}; }}
QFrame#panel[fill="cream"] {{ background: {C['cream']}; }}
QFrame#panel[fill="info"] {{ background: {C['navy_50']}; border: 1px solid {C['navy_200']}; }}
QFrame#panelHeader {{ background: {NAVY}; min-height: 36px; max-height: 36px; }}
QFrame#panelHeader[tone="warn"] {{ background: {AMBER}; }}
QFrame#panelHeader[tone="good"] {{ background: {C['green_800']}; }}
QFrame#panelHeader[tone="bad"] {{ background: {C['red_700']}; }}
QFrame#panelHeader QLabel {{ color: {C['white']}; font-weight: 700; font-size: 12px; }}
QLabel#title {{ font-family: "{head}"; font-weight: 700; font-size: 20px; color: {NAVY}; }}
QFrame#info {{ background: {C['navy_50']}; border: 1px solid {C['navy_200']}; }}
QFrame#info QLabel {{ color: {C['ink_600']}; font-size: 13px; }}
QLabel#hint {{ color: {C['ink_600']}; font-size: 13px; font-style: italic; }}
QLabel#ok {{ color: {C['green_800']}; }} QLabel#warn {{ color: {C['amber_700']}; }} QLabel#err {{ color: {C['red_700']}; }}
QLabel#pill-good {{ background: {C['green_800']}; color: {C['white']}; border-radius: 10px; padding: 2px 12px; font-weight: 700; font-size: 11px; }}
QLabel#pill-warn {{ background: {AMBER}; color: {C['white']}; border-radius: 10px; padding: 2px 12px; font-weight: 700; font-size: 11px; }}
QLabel#pill-bad {{ background: {C['red_700']}; color: {C['white']}; border-radius: 10px; padding: 2px 12px; font-weight: 700; font-size: 11px; }}
QLabel#pill-info {{ background: {NAVY}; color: {C['white']}; border-radius: 10px; padding: 2px 12px; font-weight: 700; font-size: 11px; }}
QLabel#pill-neutral {{ background: {C['ink_500']}; color: {C['white']}; border-radius: 10px; padding: 2px 12px; font-weight: 700; font-size: 11px; }}
QFrame#viewportFrame {{ background: {C['white']}; border: 1px solid {C['ink_300']}; }}
"""


def apply(app: QtWidgets.QApplication) -> None:
    app.setStyle("Fusion")
    register_fonts(app)
    pal = QtGui.QPalette()
    pal.setColor(QtGui.QPalette.Window, QtGui.QColor(C["white"]))
    pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor(INK))
    pal.setColor(QtGui.QPalette.Base, QtGui.QColor(C["white"]))
    pal.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor(C["ink_50"]))
    pal.setColor(QtGui.QPalette.ToolTipBase, QtGui.QColor(C["white"]))
    pal.setColor(QtGui.QPalette.ToolTipText, QtGui.QColor(INK))
    pal.setColor(QtGui.QPalette.Text, QtGui.QColor(INK))
    pal.setColor(QtGui.QPalette.Button, QtGui.QColor(C["white"]))
    pal.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(NAVY))
    pal.setColor(QtGui.QPalette.Highlight, QtGui.QColor(C["navy_200"]))
    pal.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor(INK))
    pal.setColor(QtGui.QPalette.Link, QtGui.QColor(NAVY))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor(C["ink_400"]))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor(C["ink_400"]))
    app.setPalette(pal)
    app.setFont(body_font(14))
    app.setStyleSheet(qss())
