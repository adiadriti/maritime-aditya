"""What the first user of the GUI asked for after a live run: values at the left of their table cell and columns
that fit and can be dragged; a '?' on every card that explains every item of that card; the propeller plane; a
simple mesh quality (coarse / medium / fine) with the wall y+ that follows; hull faces assigned by themselves; a
sweep's mesh sized for its highest speed with the remesh-or-keep question; a set-up that is locked while a run
is going; and a mouse wheel that scrolls the page until a field or a graph is clicked.  All without Ansys."""
import json
from pathlib import Path

import pytest

qtw = pytest.importorskip("qtpy.QtWidgets")
pytest.importorskip("trimesh")
from qtpy import QtCore, QtGui  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_APP = []


def _app():
    if not _APP:
        _APP.append(qtw.QApplication.instance() or qtw.QApplication([]))
    return _APP[0]


def _project(tmp_path=None):
    _app()
    import yaml

    from hullres_gui.state import Project

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if tmp_path is not None:
        cfg["work_dir"] = str(tmp_path / "wigley_demo")
        cfg["database"]["path"] = str(tmp_path / "index.sqlite")
    prj = Project(cfg, ROOT, None)
    msgs = []
    prj.message.connect(msgs.append)
    return prj, msgs


def _panels(prj):
    from hullres_gui.panels_extra import ChecksPanel, RunsPanel
    from hullres_gui.panels_quick import QuickStartPanel
    from hullres_gui.panels_run import MeshPanel, ResultsPanel, SolvePanel
    from hullres_gui.panels_setup import BoundariesPanel, DomainPanel, GeometryPanel, WaterlinePanel
    from hullres_gui.panels_study import StudiesPanel

    return [QuickStartPanel(prj), GeometryPanel(prj), WaterlinePanel(prj), DomainPanel(prj), BoundariesPanel(prj), MeshPanel(prj), SolvePanel(prj), ResultsPanel(prj),
            StudiesPanel(prj), RunsPanel(prj), ChecksPanel(prj, lambda: "test renderer")]


def test_table_values_start_at_the_left_and_columns_can_be_dragged():
    _app()
    from hullres_gui.widgets import KEEP_ALIGNMENT, KeyValueTable, LeftDelegate, tune_tables

    t = KeyValueTable()
    t.resize(420, 300)
    t.set_rows([("LWL [m]", 4.0), ("A long name that would otherwise push the value off the table [N·m, bow up +]", "12.5")])
    assert t.item(0, 1).textAlignment() & Qt.AlignLeft and not (t.item(0, 1).textAlignment() & Qt.AlignRight)
    h = t.horizontalHeader()
    assert h.sectionResizeMode(0) == qtw.QHeaderView.Interactive and h.stretchLastSection()      # draggable; the last column takes the rest
    t._fitter.fit()
    assert 48 <= h.sectionSize(0) <= 0.56 * max(120, t.viewport().width()) + 1                    # fits its contents, capped at a share
    # any other table of a page: right-aligned and centred cells are drawn at the left, a status badge keeps its place
    box = qtw.QWidget()
    lay = qtw.QVBoxLayout(box)
    plain = qtw.QTableWidget(1, 3)
    for c, (text, al) in enumerate((("OK", Qt.AlignCenter), ("1.452", Qt.AlignRight | Qt.AlignVCenter), ("0.267", Qt.AlignCenter))):
        it = qtw.QTableWidgetItem(text)
        it.setTextAlignment(al)
        plain.setItem(0, c, it)
    plain.item(0, 0).setData(KEEP_ALIGNMENT, True)
    lay.addWidget(plain)
    assert tune_tables(box) == 1 and tune_tables(box) == 0                                         # once
    d = plain.itemDelegate()
    assert isinstance(d, LeftDelegate)
    opt = qtw.QStyleOptionViewItem()
    d.initStyleOption(opt, plain.model().index(0, 1))
    assert opt.displayAlignment == (Qt.AlignLeft | Qt.AlignVCenter)
    d.initStyleOption(opt, plain.model().index(0, 0))
    assert opt.displayAlignment & Qt.AlignHCenter
    assert plain.horizontalHeader().sectionResizeMode(1) == qtw.QHeaderView.Interactive


def test_every_card_has_a_help_mark_that_explains_every_item():
    """Each card of each page: a '?' in its title bar, a topic of the help library, and an entry with the full name
    and the meaning for every label, tick box, button and table row the card shows."""
    prj, _msgs = _project()
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))
    from hullres_gui import help as help_mod
    from hullres_gui.help import HelpPanel
    from hullres_gui.widgets import Card, KeyValueTable, help_bus

    hp = HelpPanel()
    asked = []
    help_bus.requested.connect(asked.append)
    n_cards = 0
    for panel in _panels(prj):
        for card in panel.findChildren(Card):
            n_cards += 1
            key = card.help_key
            assert card.help_btn.text() == "?" and card.help_btn.toolTip()
            assert help_mod.CARD_TOPIC.get(key) in hp.topics, key
            have = {row[0] for row in help_mod.ITEMS.get(key) or []}
            assert have, key
            shown = []
            form = card.form
            for r in range(form.rowCount()):
                it = form.itemAt(r, qtw.QFormLayout.LabelRole)
                if it is not None and isinstance(it.widget(), qtw.QLabel):
                    shown.append(it.widget().text())
            shown += [w.text().strip() for w in card.findChildren(qtw.QCheckBox) + card.findChildren(qtw.QRadioButton) if w.text().strip()]
            shown += [w.text().strip() for w in card.findChildren(qtw.QPushButton) if w.text().strip()]
            for t in card.findChildren(KeyValueTable):
                shown += [t.horizontalHeaderItem(c).text() for c in range(2) if t.horizontalHeaderItem(c).text() not in ("Quantity", "Value")]
            missing = [s for s in shown if s not in have and not s.startswith(("y+ at ", "Wall y+ at ", "Refinement box "))]
            assert not missing, (key, missing)
            for label, full, text in help_mod.ITEMS[key]:
                assert label and text and isinstance(full, str), (key, label)
    assert n_cards >= 53          # with the Quick start page, the mesh picture, the run queue and the report cover
    # the '?' asks for the card; the panel then shows the items of that card first
    panel = _panels(prj)[2]
    card = next(c for c in panel.findChildren(Card) if c.help_key == "CENTRE OF GRAVITY AND STABILITY")
    card.help_btn.click()
    assert asked[-1] == "CENTRE OF GRAVITY AND STABILITY"
    hp.show_card(asked[-1], page="Waterline")
    html = hp.browser.toPlainText()
    assert hp.current == "wl_cg" and html.index("Every item on the card") < html.index("What it is".upper() if "WHAT IT IS" in html else "What it is")
    for word in ("LCG from midship", "Longitudinal centre of gravity", "KM_T", "metacentre", "GM_L", "MCT1cm"):
        assert word in html, word
    # the library shows the items of a topic's card too, and the search finds an item by its full name
    assert "Every item on the card" in hp.html_for("wl_hydro_table") and "Tonnes per centimetre" in hp.html_for("wl_hydro_table")
    assert "wl_hydro_table" in hp.matches("tonnes per centimetre")


def test_mesh_quality_sets_the_sizes_and_the_wall_yplus(tmp_path):
    prj, _msgs = _project(tmp_path)
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))
    prj.set_draft(0.25)
    from hullres_gui.panels_run import QUALITY, MeshPanel, quality_of, quality_summary

    pm = MeshPanel(prj)
    medium = quality_summary(prj)
    base = prj.compute_params(tmp_path / "medium")
    assert medium["quality"] == "medium" and medium["size_factor"] == 1.0 and pm.q_buttons["medium"].isChecked()
    assert not pm.detail.card.isVisibleTo(pm)                                   # the detailed settings are folded
    got = {}
    for key in ("coarse", "fine"):
        pm.q_buttons[key].click()
        got[key] = quality_summary(prj)
        assert prj.cfg["mesh"]["size_factor"] == QUALITY[key]["default"] == got[key]["size_factor"] and prj.cfg["mesh"]["quality"] == key
        assert pm.q_buttons[key].isChecked() and quality_of(prj.cfg["mesh"]["size_factor"]) == key
    # the first cell at the hull and the wall y+ follow the quality, inside the wall-function range
    assert got["coarse"]["yplus"] == pytest.approx(1.41 * medium["yplus"], rel=1e-6) and got["fine"]["yplus"] == pytest.approx(0.71 * medium["yplus"], rel=1e-6)
    assert got["coarse"]["first_height"] > medium["first_height"] > got["fine"]["first_height"]
    labels = [r[0] for r in got["fine"]["rows"]]
    assert labels[:3] == ["Hull face size", "Wave-zone cell size", "First cell at the hull"] and any(lab.startswith("Wall y+ at ") for lab in labels)
    fine = prj.compute_params(tmp_path / "fine")
    assert fine["mesh_sizes"]["face_size_ship"] == pytest.approx(0.71 * base["mesh_sizes"]["face_size_ship"], rel=1e-5)
    assert fine["prism_design"]["first_height"] == pytest.approx(0.71 * base["prism_design"]["first_height"], rel=1e-4)
    # the level moves inside the class; the finest level never leaves the wall-function range
    pm.q_slider.setValue(100)
    assert prj.cfg["mesh"]["size_factor"] == pytest.approx(0.5) and pm.q_buttons["fine"].isChecked()
    assert quality_summary(prj)["yplus"] == pytest.approx(max(30.0, 0.5 * medium["yplus"]), rel=1e-6)
    pm.q_slider.setValue(0)
    assert prj.cfg["mesh"]["size_factor"] == pytest.approx(0.85)
    # medium is the derived mesh again, value for value
    pm.q_buttons["medium"].click()
    again = prj.compute_params(tmp_path / "again")
    assert again["mesh_sizes"]["face_size_ship"] == base["mesh_sizes"]["face_size_ship"] and again["prism_design"]["first_height"] == base["prism_design"]["first_height"]


def test_yplus_factor_leaves_a_wall_resolved_mesh_alone():
    from hullres import yplus as yp

    cfg = {"mesh": {"face_size_ship": 0.01, "auto_size": False, "yplus_factor": 1.41, "hull_prisms": {"enabled": True, "target_yplus": 1.0, "growth": 1.2}}}
    d = yp.design_from_config(cfg, 1.452, 3.014, 998.2, 0.000889)
    assert d.target_yplus == pytest.approx(1.0)
    cfg["mesh"]["hull_prisms"]["target_yplus"] = 50.0
    assert yp.design_from_config(cfg, 1.452, 3.014, 998.2, 0.000889).target_yplus == pytest.approx(70.5)
    cfg["mesh"]["yplus_factor"] = 0.5
    assert yp.design_from_config(cfg, 1.452, 3.014, 998.2, 0.000889).target_yplus == pytest.approx(30.0)      # not into the buffer layer


def test_hull_faces_are_assigned_by_themselves_and_can_be_checked(tmp_path):
    pytest.importorskip("cadquery")
    prj, msgs = _project(tmp_path)
    from hullres_gui.panels_setup import BoundariesPanel

    prj.load_hull(str(ROOT / "examples" / "wigley" / "wigley_half.step"))
    assert prj.hull_groups == {} and prj.cfg["project_name"] == "wigley_demo"          # the demo is left as it was validated
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.step"))
    roles = prj.detect_face_roles()
    assert sorted(roles.values()) == ["centre plane", "deck", "ship", "transom"]
    assert {g: len(v) for g, v in prj.hull_groups.items()} == {"deck": 1, "transom": 1}
    assert any("hull faces assigned from their place and direction" in m and "check them on the Boundaries page" in m for m in msgs)
    # a hull of the user's gives the project its own name and output folder
    assert prj.cfg["project_name"] == "transom_half" and Path(prj.cfg["work_dir"]).name == "transom_half"
    p = prj.compute_params(tmp_path / "p")
    assert sorted(p["boundaries"]["hull_face_groups"]) == ["ship_deck", "ship_transom"]
    bp = BoundariesPanel(prj)
    hull = bp.tree.topLevelItem(1)
    rows = {hull.child(i).text(1): hull.child(i).text(4) for i in range(hull.childCount())}
    assert "transom" in rows["transom"] and "deck" in rows["deck"]
    assert bp.tree.headerItem().text(4) == "Found from the shape"
    # the user's check: move a face, clear everything, assign again
    idx = prj.hull_groups["deck"][0]
    prj.set_face_group(idx, "ship")
    assert "deck" not in prj.hull_groups
    bp._clear_groups()
    assert prj.hull_groups == {} and prj.cfg["boundaries"]["auto_groups"] is False
    bp._auto_assign()
    assert sorted(prj.hull_groups) == ["deck", "transom"] and prj.cfg["boundaries"]["auto_groups"] is True
    # a mesh file is one surface: nothing to assign, and it says so
    prj2, msgs2 = _project(tmp_path)
    prj2.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))
    assert prj2.hull_groups == {} and any("no separate faces" in m for m in msgs2)


def test_sweep_mesh_question(tmp_path):
    from hullres_gui.dialogs import sweep_mesh_choice

    ch = sweep_mesh_choice([1.0, 1.5, 2.0], 1.452, tmp_path / "none")
    assert not ch["has_mesh"] and ch["recommend"] == "remesh" and ch["v_top"] == 2.0 and ch["v_low"] == 1.0 and "highest speed" in ch["text"]
    w = tmp_path / "run"
    (w / "mesh").mkdir(parents=True)
    (w / "mesh" / "hull.msh.h5").write_bytes(b"mesh")
    for sized, want, word in ((1.452, "remesh", "below the highest speed"), (2.0, "keep", "can be used as it is"), (2.6, "keep", "above the highest speed"),
                              (None, "remesh", "not recorded")):
        (w / "mesh" / "mesh_manifest.json").write_text(json.dumps({"mesh_file": str(w / "mesh" / "hull.msh.h5"), "cell_count": 1522161, "sizing_speed": sized}),
                                                       encoding="utf-8")
        ch = sweep_mesh_choice([1.0, 1.5, 2.0], 1.452, w)
        assert ch["has_mesh"] and ch["recommend"] == want and word in ch["detail"] and "1 522 161 cells" in ch["detail"], (sized, ch["detail"])
    # a mesh whose file is gone is no mesh
    (w / "mesh" / "hull.msh.h5").unlink()
    assert not sweep_mesh_choice([1.0, 2.0], 1.452, w)["has_mesh"]


def test_pages_lock_while_a_run_is_going():
    prj, _msgs = _project()
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))
    from hullres_gui.panels_setup import WaterlinePanel
    from hullres_gui.widgets import Card

    wl = WaterlinePanel(prj)
    cards = wl.findChildren(Card)
    assert cards and all(c.body.isEnabled() for c in cards) and not wl.lock_banner.isVisibleTo(wl)
    wl.set_locked(True, "A run is going: locked.")
    assert all(not c.body.isEnabled() for c in cards) and wl.locked and wl.lock_banner.text() == "A run is going: locked."
    assert all(c.help_btn.isEnabled() for c in cards)                           # the help of a card still opens
    wl.set_locked(False)
    assert all(c.body.isEnabled() for c in cards) and not wl.locked


def test_wheel_scrolls_the_page_until_a_field_or_graph_is_clicked():
    app = _app()
    pg = pytest.importorskip("pyqtgraph")
    from hullres_gui.widgets import ScrollPanel, WheelGuard, guard_plot, ispin

    guard = WheelGuard()
    page = ScrollPanel()
    sp = ispin(0, 100000)
    sp.setValue(3000)
    combo = qtw.QComboBox()
    combo.addItems(["run the full iteration count", "stop when numerically converged"])
    plot = pg.PlotWidget()
    guard_plot(plot)
    for w in (sp, combo, plot):
        page.add(w)
    for _ in range(30):
        page.add(qtw.QLabel("filler"))
    page.resize(400, 300)
    assert plot.focusPolicy() == Qt.ClickFocus
    # the filter sits on the three widgets (and the parts of each that receive the wheel), not on the whole application
    assert guard.install(page) == 3 and guard.install(page) == 0
    assert sp.focusPolicy() == Qt.StrongFocus                                        # the wheel alone does not select a field
    assert guard.guarded(sp) is sp and guard.guarded(sp.findChild(qtw.QLineEdit)) is sp and guard.guarded(combo) is combo
    assert guard.guarded(plot.viewport()) is plot and guard.guarded(page.verticalScrollBar()) is None and guard.guarded(page.body) is None
    assert guard.page_of(sp) is page and guard.page_of(plot) is page

    def wheel(widget):
        pos = QtCore.QPointF(5, 5)
        return QtGui.QWheelEvent(pos, pos, QtCore.QPoint(0, 0), QtCore.QPoint(0, -120), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)

    bar = page.verticalScrollBar()
    bar.setRange(0, 2000)
    for w in (sp, combo, plot.viewport()):
        bar.setValue(0)
        assert guard.eventFilter(w, wheel(w)) is True and bar.value() == 120          # taken by the page; the field never sees it
    assert sp.value() == 3000 and combo.currentIndex() == 0
    assert guard.eventFilter(page.body, wheel(page.body)) is False                    # the page's own wheel is untouched
    # once a field or a graph has been clicked (it has the focus) the wheel is its own again
    seen = []
    guard.has_focus = lambda w: (seen.append(w), True)[1]
    bar.setValue(0)
    for w, owner in ((sp, sp), (combo, combo), (plot.viewport(), plot)):
        assert guard.eventFilter(w, wheel(w)) is False and seen[-1] is owner and bar.value() == 0
    del guard.has_focus
    # a field in a dialog (no scrolling page around it) keeps the usual behaviour
    lone = ispin(0, 10)
    assert guard.eventFilter(lone, wheel(lone)) is False
    del app
