"""Step navigation rail (Nav, NavItem) and workflow page constants."""

from __future__ import annotations

import os
from typing import List

os.environ.setdefault("QT_API", "pyside6")
from qtpy import QtWidgets  # noqa: E402
from qtpy.QtCore import Qt, Signal  # noqa: E402

from .. import theme  # noqa: E402
from ..widgets import kicker  # noqa: E402

PAGES = [
    "Tow tank", "Geometry", "Waterline", "Domain & BOI", "Boundaries",
    "Mesh", "Solve", "Results", "Blade design", "Studies", "Runs", "Checks",
]
CAPTIONS = [
    "Hull, conditions, run, results",
    "Hull file and orientation",
    "Draft, trim, hydrostatics, speed",
    "Symmetry, extents, BOIs, propeller plane",
    "Faces, Fluent types, groups",
    "Sizes, y+ prisms, adaption, refinement",
    "Run, speed sweep, advanced settings",
    "Coefficients, curve, y+, wake, PDF",
    "First-principles blade, BEM, FEM, STEP & CMM",
    "Speeds, conditions, hull variants",
    "Run database and comparison",
    "Set-up and environment checks",
]
ALL_STAGES = ["hydro", "check", "geometry", "mesh", "solve", "post", "report"]


class NavItem(QtWidgets.QFrame):
    clicked = Signal(int)

    def __init__(self, index: int, title: str, caption: str, parent=None):
        super().__init__(parent)
        self.index = index
        self.setObjectName("navItem")
        self.setProperty("active", "false")
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(f"{title} — {caption}")
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(14, 7, 12, 7)
        lay.setSpacing(12)
        num = QtWidgets.QLabel("★" if index == 0 else f"{index}")
        num.setObjectName("navNumber")
        num.setAlignment(Qt.AlignCenter)
        lay.addWidget(num, 0, Qt.AlignTop)
        self._text_box = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(self._text_box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(1)
        t = QtWidgets.QLabel(title)
        t.setObjectName("navTitle")
        c = QtWidgets.QLabel(caption)
        c.setObjectName("navCaption")
        c.setWordWrap(True)
        col.addWidget(t)
        col.addWidget(c)
        lay.addWidget(self._text_box, 1)

    def set_compact(self, compact: bool) -> None:
        self._text_box.setVisible(not compact)
        self.layout().setContentsMargins(14 if not compact else 15, 7, 12 if not compact else 8, 7)

    def set_active(self, active: bool) -> None:
        self.setProperty("active", "true" if active else "false")
        for w in [self] + self.findChildren(QtWidgets.QLabel):
            w.style().unpolish(w)
            w.style().polish(w)
        self.update()

    def mousePressEvent(self, ev):  # noqa: N802
        if ev.button() == Qt.LeftButton:
            self.clicked.emit(self.index)
        super().mousePressEvent(ev)


class Nav(QtWidgets.QFrame):
    """Step list wrapped in a frameless scroll area with a compact-rail toggle."""

    currentRowChanged = Signal(int)
    EXPANDED_WIDTH = 236
    COMPACT_WIDTH = 58

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("nav")
        self._compact = False
        self.setFixedWidth(self.EXPANDED_WIDTH)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        head = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(head)
        hl.setContentsMargins(14, 10, 10, 6)
        hl.setSpacing(6)
        self._kicker = kicker("Workflow")
        hl.addWidget(self._kicker, 1)
        self.toggle_btn = QtWidgets.QToolButton()
        self.toggle_btn.setText("«")
        self.toggle_btn.setToolTip("Collapse or expand the step navigation rail")
        self.toggle_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_btn.setFixedSize(26, 24)
        self.toggle_btn.setStyleSheet(
            f"QToolButton {{ background: transparent; color: {theme.C['ink_600']}; border: 1px solid {theme.C['ink_200']}; font-weight: 700; }}"
            f"QToolButton:hover {{ background: {theme.C['navy_50']}; color: {theme.NAVY}; }}"
        )
        self.toggle_btn.clicked.connect(lambda: self.set_compact(not self._compact))
        hl.addWidget(self.toggle_btn, 0, Qt.AlignRight)
        lay.addWidget(head)

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setMinimumHeight(120)
        list_host = QtWidgets.QWidget()
        list_host.setObjectName("nav")
        list_lay = QtWidgets.QVBoxLayout(list_host)
        list_lay.setContentsMargins(0, 0, 0, 8)
        list_lay.setSpacing(0)
        self.items: List[NavItem] = []
        for i, (p, c) in enumerate(zip(PAGES, CAPTIONS)):
            it = NavItem(i, p, c)
            it.clicked.connect(self.setCurrentRow)
            self.items.append(it)
            list_lay.addWidget(it)
        list_lay.addStretch(1)
        self.scroll.setWidget(list_host)
        lay.addWidget(self.scroll, 1)
        self._row = -1

    @property
    def is_compact(self) -> bool:
        return self._compact

    def set_compact(self, compact: bool) -> None:
        self._compact = bool(compact)
        self._kicker.setVisible(not self._compact)
        self.toggle_btn.setText("»" if self._compact else "«")
        self.setFixedWidth(self.COMPACT_WIDTH if self._compact else self.EXPANDED_WIDTH)
        for it in self.items:
            it.set_compact(self._compact)

    def currentRow(self) -> int:  # noqa: N802
        return self._row

    def setCurrentRow(self, row: int) -> None:  # noqa: N802
        if row == self._row:
            return
        self._row = row
        for it in self.items:
            it.set_active(it.index == row)
        self.currentRowChanged.emit(row)
