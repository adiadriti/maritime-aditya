"""widgets.py — Qt building blocks in the Adriti design system (Panel, Button, Field, Badge, DataTable)."""

from __future__ import annotations

from typing import Callable, List, Optional

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

from . import theme


def spin(lo: float, hi: float, step: float, decimals: int = 3, suffix: str = "", width: int = 92) -> QtWidgets.QDoubleSpinBox:
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(decimals)
    if suffix:
        s.setSuffix(" " + suffix)
    s.setMinimumWidth(width)
    s.setKeyboardTracking(False)
    s.setAlignment(Qt.AlignLeft)
    return s


def ispin(lo: int, hi: int, step: int = 1, width: int = 90) -> QtWidgets.QSpinBox:
    s = QtWidgets.QSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setMinimumWidth(width)
    s.setKeyboardTracking(False)
    s.setAlignment(Qt.AlignLeft)
    return s


def set_silent(widget, value) -> None:
    """Set a spin box / combo without firing its change signal."""
    widget.blockSignals(True)
    try:
        if isinstance(widget, QtWidgets.QComboBox):
            i = widget.findText(str(value))
            if i >= 0:
                widget.setCurrentIndex(i)
            elif widget.isEditable():
                widget.setEditText(str(value))
        elif isinstance(widget, (QtWidgets.QCheckBox, QtWidgets.QRadioButton, QtWidgets.QAbstractButton)):
            widget.setChecked(bool(value))
        elif isinstance(widget, QtWidgets.QLineEdit):
            widget.setText(str(value))
        else:
            widget.setValue(value)
    finally:
        widget.blockSignals(False)


class _HelpBus(QtCore.QObject):
    """One signal for the whole window: a card's '?' asks for the help of that card (its title in upper case)."""

    requested = QtCore.Signal(str)


help_bus = _HelpBus()


def _repolish(w: QtWidgets.QWidget) -> None:
    w.style().unpolish(w)
    w.style().polish(w)
    w.update()


class Card(QtWidgets.QFrame):
    """Design-system Panel: 36 px navy header strip with a white caps label, hairline
    border, square corners, white (or cream / info) body holding a form layout."""

    def __init__(self, title: str, parent=None, tone: str = "info", fill: str = "white"):
        super().__init__(parent)
        self.setObjectName("panel")
        self.setProperty("fill", fill)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.header = QtWidgets.QFrame()
        self.header.setObjectName("panelHeader")
        self.header.setProperty("tone", tone)
        hl = QtWidgets.QHBoxLayout(self.header)
        hl.setContentsMargins(14, 0, 14, 0)
        self.header_label = QtWidgets.QLabel(title.upper())
        self.header_label.setFont(theme.caps_font(12))
        hl.addWidget(self.header_label)
        hl.addStretch(1)
        self.meta = QtWidgets.QLabel("")
        self.meta.setFont(theme.caps_font(11))
        hl.addWidget(self.meta)
        self.help_key = title.upper()
        self.view_only = False                    # True: nothing on the card changes the set-up, so a run does not lock it
        self.help_btn = QtWidgets.QToolButton()
        self.help_btn.setObjectName("cardHelp")
        self.help_btn.setText("?")
        self.help_btn.setCursor(Qt.PointingHandCursor)
        self.help_btn.setFocusPolicy(Qt.NoFocus)
        self.help_btn.setFixedSize(22, 22)
        self.help_btn.setToolTip("What every item on this card means (opens the help beside the page)")
        self.help_btn.setStyleSheet(
            f"QToolButton#cardHelp {{ background: transparent; color: {theme.C['white']}; border: 1px solid {theme.C['white']}; border-radius: 11px; "
            f"font-weight: 800; padding: 0; }} QToolButton#cardHelp:hover {{ background: {theme.C['white']}; color: {theme.NAVY}; }}")
        self.help_btn.clicked.connect(lambda _c=False: help_bus.requested.emit(self.help_key))
        hl.addSpacing(8)
        hl.addWidget(self.help_btn)
        outer.addWidget(self.header)
        self.body = QtWidgets.QFrame()
        self.body.setObjectName("panelBody")
        self.form = QtWidgets.QFormLayout(self.body)
        self.form.setContentsMargins(14, 12, 14, 14)
        self.form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)       # narrow panel: the field goes under its label
        self.form.setHorizontalSpacing(12)
        self.form.setVerticalSpacing(8)
        outer.addWidget(self.body)

    def set_fill(self, fill: str) -> None:
        self.setProperty("fill", fill)
        _repolish(self)

    def set_tone(self, tone: str) -> None:
        self.header.setProperty("tone", tone)
        _repolish(self.header)

    def set_meta(self, text: str) -> None:
        self.meta.setText(text.upper())

    @staticmethod
    def _polish_toggles(widget: QtWidgets.QWidget, clip: bool = False) -> None:
        toggles = ([widget] if isinstance(widget, (QtWidgets.QCheckBox, QtWidgets.QRadioButton)) else []) + (
            widget.findChildren(QtWidgets.QCheckBox) + widget.findChildren(QtWidgets.QRadioButton)
            if isinstance(widget, QtWidgets.QWidget) else []
        )
        for cb in toggles:
            if not cb.toolTip() and cb.text().strip():
                cb.setToolTip(cb.text().strip())
            cb.setMinimumWidth(0)
            if clip and cb is widget:
                cb.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)

    def row(self, label: str, widget) -> None:
        lab = QtWidgets.QLabel(label)
        lab.setFont(theme.body_font(13))
        pal = lab.palette()
        pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor(theme.C["ink_600"]))
        lab.setPalette(pal)
        if isinstance(widget, QtWidgets.QWidget):
            self._polish_toggles(widget, clip=False)
        self.form.addRow(lab, widget)

    def widget_row(self, widget) -> None:
        if isinstance(widget, QtWidgets.QWidget):
            # long option texts must not widen the page: let the layout clip rather than scroll, with full tooltip
            self._polish_toggles(widget, clip=True)
        self.form.addRow(widget)


def hint(text: str) -> QtWidgets.QFrame:
    """Info panel: navy-50 fill, navy-200 hairline — the deck's explanatory box."""
    fr = QtWidgets.QFrame()
    fr.setObjectName("info")
    lay = QtWidgets.QVBoxLayout(fr)
    lay.setContentsMargins(14, 10, 14, 10)
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lay.addWidget(lab)
    return fr


def caption(text: str) -> QtWidgets.QLabel:
    """Italic grey note ("why it matters" style)."""
    lab = QtWidgets.QLabel(text)
    lab.setObjectName("hint")
    lab.setWordWrap(True)
    return lab


def title(text: str, subtitle: Optional[str] = None) -> QtWidgets.QWidget:
    """Page title: short amber rule, Cambria Bold navy title, optional grey one-sentence subtitle."""
    w = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(w)
    lay.setContentsMargins(0, 2, 0, 0)
    lay.setSpacing(6)
    rule = QtWidgets.QFrame()
    rule.setObjectName("accentRule")
    lay.addWidget(rule, 0, Qt.AlignLeft)
    lab = QtWidgets.QLabel(text)
    lab.setObjectName("title")
    lab.setFont(theme.heading_font(20))
    lay.addWidget(lab)
    if subtitle:
        sub = QtWidgets.QLabel(subtitle)
        sub.setObjectName("appSubtitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)
    return w


def kicker(text: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text.upper())
    lab.setObjectName("kicker")
    lab.setFont(theme.caps_font(11))
    return lab


def pill(text: str, tone: str = "info") -> QtWidgets.QLabel:
    """Status pill (fully rounded, solid semantic fill, white caps)."""
    lab = QtWidgets.QLabel(text.upper())
    lab.setObjectName(f"pill-{tone}")
    lab.setFont(theme.caps_font(11))
    lab.setAlignment(Qt.AlignCenter)
    lab.setMinimumWidth(max(80, lab.fontMetrics().horizontalAdvance(lab.text()) + 24))
    return lab


def set_pill(lab: QtWidgets.QLabel, text: str, tone: str) -> None:
    lab.setText(text.upper())
    lab.setObjectName(f"pill-{tone}")
    lab.setMinimumWidth(max(80, lab.fontMetrics().horizontalAdvance(lab.text()) + 24))
    _repolish(lab)


class FlowLayout(QtWidgets.QLayout):
    """Lays its widgets out left to right and wraps them onto the next row when the width runs out, so a
    bar of buttons never sets a minimum width for the window (its minimum is its widest widget)."""

    def __init__(self, parent=None, spacing: int = 8):
        super().__init__(parent)
        self._items: List[QtWidgets.QLayoutItem] = []
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i):  # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):  # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._arrange(QtCore.QRect(0, 0, width, 0), True)

    def setGeometry(self, rect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._arrange(rect, False)

    def sizeHint(self):  # noqa: N802
        w = h = 0                                    # everything on one row
        for it in self._items:
            if it.isEmpty():
                continue
            s = it.sizeHint()
            w += s.width() + self.spacing()
            h = max(h, s.height())
        m = self.contentsMargins()
        return QtCore.QSize(max(0, w - self.spacing()) + m.left() + m.right(), h + m.top() + m.bottom())

    def minimumSize(self):  # noqa: N802
        s = QtCore.QSize(0, 0)
        for it in self._items:
            if not it.isEmpty():
                s = s.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return s + QtCore.QSize(m.left() + m.right(), m.top() + m.bottom())

    def _arrange(self, rect, test: bool) -> int:
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line, sp = r.x(), r.y(), 0, self.spacing()
        for it in self._items:
            if it.isEmpty():
                continue
            hint = it.sizeHint()
            if x > r.x() and x + hint.width() > r.right() + 1:      # wrap
                x, y, line = r.x(), y + line + sp, 0
            if not test:
                it.setGeometry(QtCore.QRect(QtCore.QPoint(x, y), hint))
            x += hint.width() + sp
            line = max(line, hint.height())
        return y + line - rect.y() + m.bottom()


def breakable(text) -> str:
    """Let a word-wrapped label break a long path: a zero-width space after every path separator."""
    return str(text).replace("\\", "\\\u200b").replace("/", "/\u200b")


def flow(*widgets, spacing: int = 8) -> QtWidgets.QWidget:
    """A row of widgets that wraps onto the next line when the page is narrow."""
    w = QtWidgets.QWidget()
    lay = FlowLayout(w, spacing=spacing)
    for x in widgets:
        lay.addWidget(x)
    return w


def button(text: str, slot: Optional[Callable] = None, primary: bool = False, danger: bool = False, tip: str = "",
           accent: bool = False, ghost: bool = False, checkable: bool = False) -> QtWidgets.QPushButton:
    """Design-system Button: caps, bold, 0.1 em tracking, square, flat."""
    b = QtWidgets.QPushButton(text.upper())
    b.setFont(theme.caps_font(12))
    b.setCursor(Qt.PointingHandCursor)
    if primary:
        b.setObjectName("primary")
    elif accent:
        b.setObjectName("accent")
    elif danger:
        b.setObjectName("danger")
    elif ghost:
        b.setObjectName("ghost")
    if tip:
        b.setToolTip(tip)
    if checkable:
        b.setCheckable(True)
    if slot:
        b.clicked.connect(slot)
    return b


def hbox(*widgets, stretch_last: bool = False) -> QtWidgets.QWidget:
    w = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(8)
    for x in widgets:
        lay.addWidget(x)
    if stretch_last:
        lay.addStretch(1)
    return w


KEEP_ALIGNMENT = Qt.UserRole + 20      # item data: True on a cell that keeps its own alignment (a status badge)


class LeftDelegate(QtWidgets.QStyledItemDelegate):
    """Every cell starts at the left edge of its column, whatever alignment the item asked for."""

    def initStyleOption(self, option, index):  # noqa: N802
        super().initStyleOption(option, index)
        if not index.data(KEEP_ALIGNMENT):
            option.displayAlignment = Qt.AlignLeft | Qt.AlignVCenter


class ColumnFitter(QtCore.QObject):
    """Columns of a table or tree that fit their contents, follow the width of the panel and can be dragged.

    Every column but the last takes the width of its contents (capped at a share of the table so that one
    long text cannot push the others out); the last column takes the rest.  A column the user has dragged
    keeps the width it was given.  The widths are worked out again when the contents or the width of the
    table change."""

    def __init__(self, view, max_share: float = 0.6, wrap_rows: bool = False):
        super().__init__(view)
        self.view, self.max_share, self.wrap_rows = view, float(max_share), bool(wrap_rows)
        self.header = view.header() if isinstance(view, QtWidgets.QTreeView) else view.horizontalHeader()
        self.user = set()
        self._busy = False
        self.header.setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        self.header.setStretchLastSection(True)
        self.header.setMinimumSectionSize(48)
        if not (hasattr(view, "isSortingEnabled") and view.isSortingEnabled()):
            self.header.setSectionsClickable(False)
        self.header.setToolTip("Drag the line between two column titles to change the width; double-click it to fit the contents")
        self.header.sectionResized.connect(self._resized)
        self.header.sectionHandleDoubleClicked.connect(self._double)
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self.fit)
        m = view.model()
        for sig in (m.modelReset, m.rowsInserted, m.rowsRemoved, m.dataChanged, m.layoutChanged):
            sig.connect(lambda *a: self._timer.start())
        view.viewport().installEventFilter(self)
        self._timer.start()

    def _resized(self, index, _old, _new):
        if not self._busy and QtWidgets.QApplication.mouseButtons() & Qt.LeftButton:
            self.user.add(index)                         # dragged by hand: leave it alone from now on
            if self.wrap_rows:
                self.view.resizeRowsToContents()

    def _double(self, index):
        self.user.discard(index)
        self.fit()

    def eventFilter(self, obj, ev):  # noqa: N802
        if ev.type() == QtCore.QEvent.Resize:
            self._timer.start()
        return False

    def fit(self) -> None:
        v, h = self.view, self.header
        n = h.count()
        if n == 0 or self._busy:
            return
        self._busy = True
        try:
            v.updateGeometries()
            total = max(120, v.viewport().width())
            cap = int(self.max_share * total) if n == 2 else int(max(0.2, self.max_share / max(1, n - 1) * 1.6) * total)
            for c in range(n - 1):
                if c in self.user or h.isSectionHidden(c) or h.sectionResizeMode(c) == QtWidgets.QHeaderView.Fixed:
                    continue
                want = max(v.sizeHintForColumn(c), h.sectionSizeHint(c)) + 14
                h.resizeSection(c, max(48, min(want, cap)))
            if self.wrap_rows:
                v.resizeRowsToContents()
        finally:
            self._busy = False


def tune_tables(root: QtWidgets.QWidget) -> int:
    """Left-aligned cells and fitting, draggable columns for every table and tree under `root` (once each)."""
    n = 0
    for v in root.findChildren(QtWidgets.QTableWidget) + root.findChildren(QtWidgets.QTreeWidget):
        if v.property("tuned") or v.property("own_columns"):
            continue
        v.setProperty("tuned", True)
        v.setItemDelegate(LeftDelegate(v))
        if isinstance(v, QtWidgets.QTreeWidget):
            if v.isHeaderHidden():
                continue
            v.header().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            v._fitter = ColumnFitter(v, max_share=0.5)
        else:
            v.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            if not isinstance(v, KeyValueTable):
                v.setWordWrap(True)
                v._fitter = ColumnFitter(v, max_share=0.6, wrap_rows=bool(v.property("wrap_rows")))
        n += 1
    return n


class KeyValueTable(QtWidgets.QTableWidget):
    """Two-column read-only DataTable: navy header, bold first column, zebra rows, hairlines.  The value
    starts at the left edge of its column; the columns fit their contents and can be dragged; a long
    text wraps inside its cell and the row grows with it."""

    def __init__(self, parent=None, headers=("Quantity", "Value")):
        super().__init__(0, 2, parent)
        self.setHorizontalHeaderLabels(list(headers))
        self.horizontalHeader().setHighlightSections(False)
        self.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setWordWrap(True)
        self.setTextElideMode(Qt.ElideNone)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.verticalHeader().setDefaultSectionSize(28)
        self.verticalHeader().setMinimumSectionSize(28)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setProperty("tuned", True)
        self.setItemDelegate(LeftDelegate(self))
        self._fitter = ColumnFitter(self, max_share=0.55, wrap_rows=True)

    def set_rows(self, rows) -> None:
        rows = list(rows)
        self.setRowCount(len(rows))
        bold = theme.body_font(13, bold=True)
        for i, (k, v) in enumerate(rows):
            key = QtWidgets.QTableWidgetItem(str(k))
            key.setFont(bold)
            self.setItem(i, 0, key)
            if isinstance(v, float):
                txt = f"{v:.5g}" if abs(v) < 1e5 else f"{v:.4e}"
            else:
                txt = str(v)
            it = QtWidgets.QTableWidgetItem(txt)
            it.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self.setItem(i, 1, it)


class Expander(QtWidgets.QWidget):
    """A folded section: a caps toggle button ("▸ title") that reveals a Card below it.
    Used for the advanced Fluent settings the design keeps out of sight by default."""

    toggled = QtCore.Signal(bool)

    def __init__(self, title_text: str, card: QtWidgets.QWidget, note: str = "", parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self._title = title_text.upper()
        self.button = QtWidgets.QToolButton()
        self.button.setObjectName("expander")
        self.button.setCheckable(True)
        self.button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.button.setFont(theme.caps_font(12))
        self.button.setCursor(Qt.PointingHandCursor)
        self.button.setStyleSheet(f"QToolButton#expander {{ background: {theme.C['white']}; color: {theme.NAVY}; border: 1px solid {theme.C['ink_300']}; "
                                  f"padding: 6px 14px; text-align: left; }} QToolButton#expander:checked {{ background: {theme.C['navy_50']}; }}")
        self.button.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.button.setMinimumWidth(0)
        lay.addWidget(self.button)
        if note:
            lay.addWidget(caption(note))
        self.card = card
        self.card.setVisible(False)
        lay.addWidget(self.card)
        self.button.toggled.connect(self._toggle)
        self._toggle(False)

    def _toggle(self, open_: bool) -> None:
        self.card.setVisible(open_)
        self.button.setText(("▾  " if open_ else "▸  ") + self._title)
        self.toggled.emit(open_)

    def set_open(self, open_: bool) -> None:
        self.button.setChecked(open_)


def stack(*widgets, spacing: int = 12) -> QtWidgets.QWidget:
    """Widgets one under the other in a plain container (several cards behind one Expander)."""
    w = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(spacing)
    for x in widgets:
        lay.addWidget(x)
    return w


class WheelGuard(QtCore.QObject):
    """The mouse wheel scrolls the page.  It changes a number, a choice, a slider or the zoom of a graph only
    after that field or graph has been clicked (it then has the keyboard focus); clicking anywhere else gives
    the wheel back to the page.  Nested tables, trees, lists and text panes also pass wheel events up to the
    page when unfocused or when focused and already at their vertical scroll extreme."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._seen = set()
        self._scroll_views = (
            QtWidgets.QTableWidget,
            QtWidgets.QTreeWidget,
            QtWidgets.QListWidget,
            QtWidgets.QPlainTextEdit,
        )
        self._kinds = [
            QtWidgets.QAbstractSpinBox,
            QtWidgets.QComboBox,
            QtWidgets.QAbstractSlider,
            *self._scroll_views,
        ]
        try:
            import pyqtgraph as pg

            self._kinds.append(pg.GraphicsView)
        except Exception:  # pragma: no cover - pyqtgraph missing: nothing to guard there
            pass
        self._kinds = tuple(self._kinds)

    def install(self, root: QtWidgets.QWidget) -> int:
        """Guard every number field, choice, slider, nested scroll view and graph under `root` that sits on a
        scrolling page (once each).  The filter is put on those widgets only, and on the part of each that
        receives the wheel: an application-wide filter written in Python would see every event of every object."""
        n = 0
        for w in root.findChildren(QtWidgets.QWidget):
            if not isinstance(w, self._kinds) or isinstance(w, QtWidgets.QScrollBar) or id(w) in self._seen or self.page_of(w) is None:
                continue
            self._seen.add(id(w))
            targets = [w]
            if isinstance(w, QtWidgets.QAbstractScrollArea):           # a graph or nested table/tree/list/text: the wheel goes to its viewport
                targets.append(w.viewport())
                if isinstance(w, self._scroll_views) and w.focusPolicy() == Qt.WheelFocus:
                    w.setFocusPolicy(Qt.StrongFocus)
            else:
                targets += w.findChildren(QtWidgets.QLineEdit)         # a number field or an editable choice: to its text line
                if w.focusPolicy() == Qt.WheelFocus:
                    w.setFocusPolicy(Qt.StrongFocus)                   # the wheel alone must not select the field
            for t in targets:
                t.installEventFilter(self)
            n += 1
        return n

    def guarded(self, w) -> Optional[QtWidgets.QWidget]:
        for _ in range(5):
            if w is None or not isinstance(w, QtWidgets.QWidget) or w.isWindow():
                return None
            if isinstance(w, QtWidgets.QScrollBar):
                return None
            if isinstance(w, self._kinds):
                return w
            w = w.parentWidget()
        return None

    @staticmethod
    def has_focus(w: QtWidgets.QWidget) -> bool:
        f = QtWidgets.QApplication.focusWidget()
        return f is not None and (f is w or w.isAncestorOf(f))

    @staticmethod
    def page_of(w: QtWidgets.QWidget) -> Optional[QtWidgets.QAbstractScrollArea]:
        p = w.parentWidget()
        while p is not None:
            if isinstance(p, QtWidgets.QScrollArea):
                return p
            p = p.parentWidget()
        return None

    def eventFilter(self, obj, ev):  # noqa: N802
        if ev.type() != QtCore.QEvent.Wheel:
            return False
        g = self.guarded(obj)
        if g is None:
            return False
        page = self.page_of(g)
        if page is None:
            return False                                  # not on a scrolling page (a dialog): the usual behaviour
        d = ev.pixelDelta().y() if not ev.pixelDelta().isNull() else ev.angleDelta().y()
        if self.has_focus(g):
            if isinstance(g, self._scroll_views):
                vbar = g.verticalScrollBar()
                at_bottom = d < 0 and vbar.value() >= vbar.maximum()
                at_top = d > 0 and vbar.value() <= vbar.minimum()
                if not (at_bottom or at_top):
                    return False
            else:
                return False
        bar = page.verticalScrollBar()
        bar.setValue(bar.value() - int(d))
        return True


def guard_plot(w) -> None:
    """A graph zooms and pans with the mouse only after it has been clicked; a navy frame shows that it is selected."""
    if not isinstance(w, QtWidgets.QWidget) or isinstance(w, QtWidgets.QLabel):
        return
    w.setFocusPolicy(Qt.ClickFocus)
    w.setToolTip("Click the graph to select it: the wheel then zooms it. Click anywhere else and the wheel scrolls the page again. "
                 "Right-click for the axis options and the data export.")
    w.setStyleSheet(f"QGraphicsView {{ border: 1px solid {theme.C['ink_300']}; }} QGraphicsView:focus {{ border: 2px solid {theme.NAVY}; }}")


class ScrollPanel(QtWidgets.QScrollArea):
    """Page base: a scrollable vertical stack; adjacent cards alternate white and cream."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.body = QtWidgets.QWidget()
        self.vbox = QtWidgets.QVBoxLayout(self.body)
        self.vbox.setContentsMargins(16, 12, 16, 12)
        self.vbox.setSpacing(12)
        self.setWidget(self.body)
        self._cards = 0
        self.lock_banner = QtWidgets.QLabel("")
        self.lock_banner.setObjectName("lockBanner")
        self.lock_banner.setWordWrap(True)
        self.lock_banner.setStyleSheet(f"QLabel#lockBanner {{ background: {theme.AMBER}; color: {theme.C['white']}; font-weight: 700; padding: 8px 12px; }}")
        self.lock_banner.setVisible(False)
        self.vbox.addWidget(self.lock_banner)
        self.locked = False

    def set_locked(self, on: bool, text: str = "") -> None:
        """While a run is going the page shows its values and cannot change them: every card body is
        disabled (the page still scrolls and the '?' of each card still works)."""
        self.locked = bool(on)
        self.lock_banner.setText(text or "A run is going: this page is locked until it ends. Stop the run to change the set-up.")
        self.lock_banner.setVisible(self.locked)
        for card in self.findChildren(Card):
            card.body.setEnabled(not self.locked or bool(getattr(card, "view_only", False)))

    def add(self, w) -> None:
        if isinstance(w, Card):
            if self._cards % 2 == 1 and w.property("fill") == "white":
                w.set_fill("cream")
            self._cards += 1
        self.vbox.addWidget(w)

    def finish(self) -> None:
        self.vbox.addStretch(1)
