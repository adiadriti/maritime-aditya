"""
help.py — the help sidebar: for every page, card, input, table row, chart and coefficient of the
suite, what it is, why it matters, and how to read its value, written for someone new to ship
resistance and CFD.  It opens with the "?" button at the right of the action bar (or F1), follows the
page that is shown, and searches every topic.

The topics are in ``help_content.py`` (TOPICS): one dict per item with an ``id``, the ``group`` it is
listed under (a page name, "Getting started", "Reports" or "Glossary"), a ``title``, ``keys`` (words
it is found by), and the texts ``what``, ``why`` and ``read`` (how to read it: what a value means,
typical values, what to do when it is off), optionally ``where`` (where it is set: page, card, config
key) and ``related`` (ids of other topics).
"""

from __future__ import annotations

import html
from typing import Dict, List, Optional

from qtpy import QtCore, QtWidgets
from qtpy.QtCore import Qt, Signal

from . import theme

try:
    from .help_content import GROUPS, TOPICS
except Exception:  # pragma: no cover - the content module is generated; the panel still opens without it
    GROUPS, TOPICS = ["Getting started"], [{"id": "start", "group": "Getting started", "title": "Help", "what": "The help content is missing.",
                                              "why": "", "read": ""}]
try:
    # per card: the topic it belongs to, and every item the card shows with its full name and meaning
    from .help_items import CARD_TOPIC, ITEMS
except Exception:  # pragma: no cover - without the item texts a card's '?' still opens its topic
    CARD_TOPIC, ITEMS = {}, {}
try:                                     # the cards of the Quick start page, the mesh picture, the queue and the report cover
    from .help_items_quick import CARD_TOPIC as _CARD_TOPIC_2, ITEMS as _ITEMS_2

    CARD_TOPIC.update(_CARD_TOPIC_2)
    for _key, _rows in _ITEMS_2.items():
        _have = {r[0] for r in ITEMS.get(_key) or []}
        ITEMS[_key] = list(ITEMS.get(_key) or []) + [r for r in _rows if r[0] not in _have]
except ImportError:
    pass
TOPIC_CARDS: Dict[str, List[str]] = {}
for _card, _tid in CARD_TOPIC.items():
    TOPIC_CARDS.setdefault(_tid, []).append(_card)


def _esc(s) -> str:
    return html.escape(str(s or ""))


def _para(text: str) -> str:
    """Plain text with blank-line paragraphs and '- ' bullets into HTML."""
    out, bullets = [], []
    for block in str(text or "").split("\n\n"):
        lines = [ln.rstrip() for ln in block.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        if all(ln.lstrip().startswith(("- ", "• ")) for ln in lines):
            out.append("<ul>" + "".join(f"<li>{_esc(ln.lstrip()[2:])}</li>" for ln in lines) + "</ul>")
        else:
            out.append("<p>" + _esc(" ".join(lines)) + "</p>")
    del bullets
    return "".join(out)


class HelpPanel(QtWidgets.QFrame):
    """The sidebar.  ``show_page(name)`` follows the main window; ``show_topic(id)`` opens one topic."""

    closed = Signal()
    inputRequested = Signal(str)       # a guide link to an input of the Tow tank page ('input:<key>')

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("helpPanel")
        self.setMinimumWidth(320)
        self.topics: Dict[str, dict] = {t["id"]: t for t in TOPICS}
        self._items: Dict[str, QtWidgets.QTreeWidgetItem] = {}
        self._groups: Dict[str, QtWidgets.QTreeWidgetItem] = {}
        self.setStyleSheet(
            f"QFrame#helpPanel {{ background: {theme.C['white']}; border-left: 3px solid {theme.NAVY}; }}"
            f"QLabel#helpTitle {{ color: {theme.NAVY}; font-weight: 800; font-size: 15px; letter-spacing: 1px; }}"
            f"QTreeWidget {{ border: 1px solid {theme.C['ink_300']}; }}"
            f"QTextBrowser {{ border: 1px solid {theme.C['ink_300']}; padding: 6px; }}")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 10, 10)
        lay.setSpacing(8)
        head = QtWidgets.QHBoxLayout()
        t = QtWidgets.QLabel("HELP")
        t.setObjectName("helpTitle")
        head.addWidget(t)
        head.addStretch(1)
        self.follow = QtWidgets.QCheckBox("follow the page")
        self.follow.setChecked(True)
        self.follow.setToolTip("Show the topics of the page that is open")
        head.addWidget(self.follow)
        close = QtWidgets.QToolButton()
        close.setText("×")
        close.setToolTip("Close the help (F1)")
        close.setAutoRaise(True)
        close.clicked.connect(self.closed.emit)
        head.addWidget(close)
        lay.addLayout(head)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Search: y+, GM, wake, KT, residual …")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        lay.addWidget(self.search)
        split = QtWidgets.QSplitter(Qt.Vertical)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.currentItemChanged.connect(self._picked)
        self.browser = QtWidgets.QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(self._link)
        split.addWidget(self.tree)
        split.addWidget(self.browser)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        split.setSizes([260, 420])
        lay.addWidget(split, 1)
        self._build_tree()
        first = next((t for t in TOPICS if t.get("group") == GROUPS[0]), TOPICS[0] if TOPICS else None)
        if first:
            self.show_topic(first["id"])

    # ------------------------------------------------------------------ content
    def _build_tree(self) -> None:
        self.tree.clear()
        self._items, self._groups = {}, {}
        for g in GROUPS:
            gi = QtWidgets.QTreeWidgetItem([g])
            f = gi.font(0)
            f.setBold(True)
            gi.setFont(0, f)
            gi.setFlags(gi.flags() & ~Qt.ItemIsSelectable)
            self.tree.addTopLevelItem(gi)
            self._groups[g] = gi
        for t in TOPICS:
            gi = self._groups.get(t.get("group")) or self._groups.setdefault(t.get("group", "Other"), QtWidgets.QTreeWidgetItem([t.get("group", "Other")]))
            if gi.treeWidget() is None:
                self.tree.addTopLevelItem(gi)
            it = QtWidgets.QTreeWidgetItem([t["title"]])
            it.setData(0, Qt.UserRole, t["id"])
            gi.addChild(it)
            self._items[t["id"]] = it

    def items_html(self, card: str) -> str:
        """Every item of one card: its label as shown, the full name behind an abbreviation, what it means."""
        rows = ITEMS.get(card) or []
        if not rows:
            return ""
        navy, amber, ink = theme.NAVY, theme.AMBER, theme.C["ink_500"]
        h = [f"<h4 style='color:{amber}; margin:10px 0 4px 0; text-transform:uppercase; letter-spacing:1px'>Every item on the card "
             f"&lsquo;{_esc(card.capitalize())}&rsquo;</h4>"]
        for label, full, text in rows:
            name = f"<b style='color:{navy}'>{_esc(label)}</b>" + (f" &nbsp;<span style='color:{ink}'>= {_esc(full)}</span>" if full else "")
            h.append(f"<p style='margin:0 0 7px 0'>{name}<br>{_esc(text)}</p>")
        return "".join(h)

    def html_for(self, tid: str, card: Optional[str] = None) -> str:
        t = self.topics.get(tid)
        if not t:
            return "<p>No such topic.</p>"
        navy, amber = theme.NAVY, theme.AMBER
        h = [f"<h2 style='color:{navy}; margin:0 0 4px 0'>{_esc(t['title'])}</h2>",
             f"<div style='color:{theme.C['ink_500']}; font-size:11px; margin-bottom:8px'>{_esc(t.get('group'))}</div>"]
        if card:                                   # opened from a card's '?': the items of that card come first
            h.append(self.items_html(card))
        for key, head in (("what", "What it is"), ("why", "Why it matters"), ("read", "How to read it"), ("where", "Where it is set")):
            if t.get(key):
                h.append(f"<h4 style='color:{amber}; margin:10px 0 2px 0; text-transform:uppercase; letter-spacing:1px'>{head}</h4>{_para(t[key])}")
        if t.get("inputs"):                        # the guide: every input with a link to its field
            rows = "".join(f"<li style='margin-bottom:5px'><a href='input:{_esc(k)}' style='color:{navy}'><b>{_esc(lab)}</b></a> — {_esc(g)}</li>"
                           for k, lab, g in t["inputs"])
            h.append(f"<h4 style='color:{amber}; margin:10px 0 2px 0; text-transform:uppercase; letter-spacing:1px'>The inputs</h4><ul>{rows}</ul>")
        rel = [r for r in t.get("related") or [] if r in self.topics]
        if rel:
            links = ", ".join(f"<a href='help:{_esc(r)}' style='color:{navy}'>{_esc(self.topics[r]['title'])}</a>" for r in rel)
            h.append(f"<h4 style='color:{amber}; margin:10px 0 2px 0; text-transform:uppercase; letter-spacing:1px'>Related</h4><p>{links}</p>")
        if not card:                               # opened from the library: the items of the card(s) of this topic follow
            h += [self.items_html(c) for c in TOPIC_CARDS.get(tid, [])]
        return "".join(h)

    def show_card(self, card: str, page: str = "") -> None:
        """The '?' of a card (its title in upper case): the topic of that card with every item of the card explained first."""
        tid = CARD_TOPIC.get(card)
        if tid not in self.topics:
            gi = self._groups.get(page)
            tid = gi.child(0).data(0, Qt.UserRole) if gi is not None and gi.childCount() else None
        if tid not in self.topics:
            return
        if self.search.text():
            self.search.clear()
        self.show_topic(tid)
        self.browser.setHtml(self.html_for(tid, card=card))
        self.current_card = card

    def show_topic(self, tid: str) -> None:
        if tid not in self.topics:
            return
        self.browser.setHtml(self.html_for(tid))
        it = self._items.get(tid)
        if it is not None and self.tree.currentItem() is not it:
            self.tree.blockSignals(True)
            self.tree.setCurrentItem(it)
            self.tree.scrollToItem(it)
            self.tree.blockSignals(False)
        self.current = tid

    def show_page(self, page: str) -> None:
        """The main window switched to `page`: open its group and its first topic (the page overview)."""
        if not self.follow.isChecked() or self.search.text().strip():
            return
        gi = self._groups.get(page)
        if gi is None:
            return
        self.tree.collapseAll()
        gi.setExpanded(True)
        if gi.childCount():
            self.show_topic(gi.child(0).data(0, Qt.UserRole))

    # ------------------------------------------------------------------ interaction
    def _picked(self, cur, _prev) -> None:
        if cur is None:
            return
        tid = cur.data(0, Qt.UserRole)
        if tid:
            self.show_topic(tid)
        else:
            cur.setExpanded(True)

    def _link(self, url: QtCore.QUrl) -> None:
        s = url.toString()
        if s.startswith("help:"):
            self.show_topic(s[5:])
        elif s.startswith("input:"):
            self.inputRequested.emit(s[6:])

    def matches(self, text: str) -> List[str]:
        """Topic ids whose title, keys or texts contain every word of `text` (case-insensitive)."""
        words = [w for w in text.lower().split() if w]
        if not words:
            return [t["id"] for t in TOPICS]
        out = []
        for t in TOPICS:
            items = " ".join(" ".join(row) for c in TOPIC_CARDS.get(t["id"], []) for row in ITEMS.get(c) or [])
            hay = " ".join([t.get("title", ""), " ".join(t.get("keys") or []), t.get("what", ""), t.get("why", ""), t.get("read", ""),
                            t.get("where", ""), items]).lower()
            title = (t.get("title", "") + " " + " ".join(t.get("keys") or [])).lower()
            if all(w in hay for w in words):
                out.append((0 if all(w in title for w in words) else 1, t["id"]))
        return [tid for _rank, tid in sorted(out, key=lambda r: r[0])]

    def _filter(self, text: str) -> None:
        hits = set(self.matches(text))
        for g, gi in self._groups.items():
            shown = 0
            for i in range(gi.childCount()):
                ch = gi.child(i)
                vis = ch.data(0, Qt.UserRole) in hits
                ch.setHidden(not vis)
                shown += vis
            gi.setHidden(shown == 0)
            gi.setExpanded(bool(text.strip()) and shown > 0)
        if text.strip():
            ranked = self.matches(text)
            if ranked:
                self.show_topic(ranked[0])
