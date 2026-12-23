"""Main window shell: Adriti chrome, panels stack, help sidebar, logging, and close handling."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("QT_API", "pyside6")
from qtpy import QtCore, QtGui, QtWidgets  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402

from hullres import runqueue as rq  # noqa: E402

from .. import theme  # noqa: E402
from ..alerts import Notifier  # noqa: E402
from ..help import HelpPanel  # noqa: E402
from ..panels import (  # noqa: E402
    BladeDesignPanel,
    BoundariesPanel,
    ChecksPanel,
    DomainPanel,
    GeometryPanel,
    MeshPanel,
    QuickStartPanel,
    ResultsPanel,
    RunsPanel,
    SolvePanel,
    StudiesPanel,
    WaterlinePanel,
)
from ..state import Project  # noqa: E402
from ..viewport import Viewport  # noqa: E402
from ..widgets import FlowLayout, WheelGuard, button, help_bus, kicker, tune_tables  # noqa: E402
from ..workers import PipelineWorker  # noqa: E402
from .nav import PAGES, Nav  # noqa: E402
from .project_actions import ProjectActionsMixin  # noqa: E402
from .run_controller import RunControllerMixin  # noqa: E402
from .scene_sync import SceneSyncMixin  # noqa: E402


class MainWindow(QtWidgets.QMainWindow, ProjectActionsMixin, SceneSyncMixin, RunControllerMixin):
    HEADER_LOGO_MIN = 820
    LEFT_MIN_WITH_HELP = 430
    COMPACT_BAR_BELOW = 760
    _STICKY_STAGE_PREFIXES = (
        "STAGE ",
        "STOPP",
        "TERMINAT",
        "DESIGNS AT ONCE",
        "AT ONCE",
        "PIPELINE ",
        "FINISHED",
        "QUEUE ",
        "CLOSING",
    )

    def __init__(self, prj: Project):
        super().__init__()
        from .. import app as _app_mod

        self.prj = prj
        self.worker: Optional[PipelineWorker] = None
        self.interactive = True
        screen = QtGui.QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            self.resize(min(1680, max(960, avail.width() - 40)), min(1000, max(600, avail.height() - 40)))
        else:
            self.resize(1680, 1000)
        icon = theme.ASSETS / "adriti-mark.png"
        if icon.exists():
            self.setWindowIcon(QtGui.QIcon(str(icon)))

        root = QtWidgets.QWidget()
        root_l = QtWidgets.QVBoxLayout(root)
        root_l.setContentsMargins(0, 0, 0, 0)
        root_l.setSpacing(0)
        self.setCentralWidget(root)
        body = QtWidgets.QWidget()
        body_l = QtWidgets.QHBoxLayout(body)
        body_l.setContentsMargins(0, 0, 0, 0)
        body_l.setSpacing(0)
        root_l.addWidget(body, 1)

        # ---- navy spine + navigation ----------------------------------------------------
        spine = QtWidgets.QFrame()
        spine.setObjectName("spine")
        spine.setFixedWidth(17)
        body_l.addWidget(spine)
        self.nav = Nav()
        body_l.addWidget(self.nav)

        # ---- centre column -------------------------------------------------------------
        centre = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(centre)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(self._build_header())
        cl.addWidget(self._build_action_bar())
        self.viewport = Viewport(self)
        vf = QtWidgets.QFrame()
        vf.setObjectName("viewportFrame")
        vf.setMinimumHeight(160)
        vfl = QtWidgets.QVBoxLayout(vf)
        vfl.setContentsMargins(0, 0, 0, 0)
        vfl.addWidget(self.viewport)
        self.console = QtWidgets.QPlainTextEdit()
        self.console.setObjectName("console")
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(5000)
        self.console.setMinimumHeight(60)
        vsplit = QtWidgets.QSplitter(Qt.Vertical)
        vsplit.addWidget(vf)
        vsplit.addWidget(self.console)
        vsplit.setStretchFactor(0, 5)
        vsplit.setStretchFactor(1, 1)
        vsplit.setSizes([700, 150])
        cl.addWidget(vsplit, 1)

        # ---- pages ----------------------------------------------------------------------
        self.pages = QtWidgets.QStackedWidget()
        self.pages.setMinimumHeight(180)
        self.p_quick = QuickStartPanel(prj)
        self.p_geo = GeometryPanel(prj)
        self.p_wl = WaterlinePanel(prj)
        self.p_dom = DomainPanel(prj)
        self.p_bnd = BoundariesPanel(prj)
        self.p_mesh = MeshPanel(prj)
        self.p_solve = SolvePanel(prj)
        self.p_res = ResultsPanel(prj)
        self.p_blade = BladeDesignPanel(prj)
        self.p_study = StudiesPanel(prj)
        self.p_runs = RunsPanel(prj)
        self.p_chk = ChecksPanel(prj, self.viewport.renderer_info)
        for p in (self.p_quick, self.p_geo, self.p_wl, self.p_dom, self.p_bnd, self.p_mesh, self.p_solve, self.p_res, self.p_blade, self.p_study, self.p_runs, self.p_chk):
            self.pages.addWidget(p)
        self.pages.setMinimumWidth(360)
        hsplit = QtWidgets.QSplitter(Qt.Horizontal)
        hsplit.addWidget(centre)
        hsplit.addWidget(self.pages)
        self.help = HelpPanel()
        self.help.setVisible(False)
        self.help.closed.connect(lambda: self.help_btn.setChecked(False))
        hsplit.addWidget(self.help)
        hsplit.setStretchFactor(0, 3)
        hsplit.setStretchFactor(1, 2)
        hsplit.setStretchFactor(2, 1)
        hsplit.setSizes([860, 600, 0])
        self._hsplit = hsplit
        body_l.addWidget(hsplit, 1)

        # ---- bottom line: status callout ------------------------------------------------
        root_l.addWidget(self._build_callout())

        # ---- wiring ---------------------------------------------------------------------
        self.nav.currentRowChanged.connect(self._page_changed)
        prj.changed.connect(self._on_changed)
        prj.message.connect(self.log)
        self.viewport.waterlineMoved.connect(self._wl_dragging)
        self.viewport.waterlineReleased.connect(self._wl_released)
        self.viewport.facePicked.connect(self._face_picked)
        self.viewport.boiEdited.connect(self._boi_edited_in_viewport)
        self.viewport.boiReleased.connect(lambda _n: self._refresh_bois())
        self.p_dom.gizmoToggled.connect(lambda _v: self._refresh_bois())
        self.p_geo.requestOpen.connect(self.open_hull)
        self.p_quick.requestOpenHull.connect(self.open_hull)
        self.p_quick.requestRun.connect(self.run_stages)
        self.p_quick.requestQueue.connect(lambda kind: self.queue_add(kind))
        self.p_quick.requestPage.connect(lambda name: self.nav.setCurrentRow(PAGES.index(name)))
        self.p_quick.requestHullCheck.connect(self.check_hull)
        self.p_quick.work_provider = self._work_dir
        self.help.inputRequested.connect(self._focus_input)
        self.p_bnd.requestSelect.connect(self._select_from_list)
        self.p_mesh.requestRun.connect(self.run_stages)
        self.p_mesh.requestCheck.connect(lambda: (self.p_chk.run_setup(), self.p_mesh.refresh("mesh")))
        self.p_mesh.requestShowMesh.connect(self._show_mesh)
        self.p_mesh.requestHideMesh.connect(self._hide_mesh)
        self.p_solve.requestQueue.connect(self._queue_action)
        self.p_solve.requestRun.connect(self.run_stages)
        self.p_solve.requestStop.connect(self.stop_run)
        self.p_solve.requestTerminate.connect(self.terminate_run)
        self.p_res.requestRun.connect(self.run_stages)
        self.p_res.requestReport.connect(self.build_report)
        self.p_res.requestShowYplus.connect(self._show_yplus)
        self.p_res.requestShowWake.connect(self._show_wake)
        self.p_res.requestShowField.connect(self._show_field)
        self.p_res.requestShowFreeSurface.connect(self._show_free_surface)
        self.p_res.flow_card.requestStreamlines3d.connect(self._show_flow_streamlines)
        self.p_res.flow_card.requestVectors3d.connect(self._show_flow_vectors)
        self.p_blade.work_provider = self._work_dir
        self.p_blade.requestShowRotor3D.connect(self._show_designed_rotor_3d)
        self.p_blade.requestFocusRotor3D.connect(lambda: self.viewport.focus_designed_propeller())
        self.p_blade.requestClearRotor3D.connect(lambda: self.viewport.clear_designed_propeller())
        self._discard_after_terminate = False
        self.p_runs.requestOpenConfig.connect(self._open_config_text)
        self.p_study.queue_getter = lambda: self.queue
        self.p_study.work_getter = self._work_dir
        self.p_study.cfg_getter = self._study_base_cfg
        self.p_study.requestRun.connect(self._study_run)
        self.p_study.requestParallel.connect(self._study_parallel)
        self.p_study.requestLoad.connect(self._study_load)
        self._wl_timer = QtCore.QTimer(self)
        self._wl_timer.setSingleShot(True)
        self._wl_timer.setInterval(120)
        self._wl_timer.timeout.connect(lambda: self.prj.set_waterline_z(self._wl_pending, final=True))
        self._wl_pending = None
        self._shortcuts()
        self._locked = False
        help_bus.requested.connect(self._card_help)
        self._wheel_guard = WheelGuard(self)
        self._wheel_guard.install(self)
        tune_tables(self)
        self.p_dom.requestFocusPropeller.connect(self._focus_propeller)
        self._job = None
        self._queue_active = False
        self._queue_halt = False
        self._active_work: Optional[Path] = None
        self._close_pending = False
        self.queue = rq.RunQueue(_app_mod.queue_file())
        self.notifier = Notifier(self)
        self.p_solve.set_alerts(self.notifier.enabled, self.notifier.sound)
        self.p_solve.alertsChanged.connect(self._alerts_changed)
        self.p_solve.show_queue(self.queue)
        self.nav.setCurrentRow(0)
        self.p_res.set_work_dir(self._work_dir())
        self._refresh_continue()
        self._title()
        self.log(f"ready · project {prj.config_path or '(unsaved)'} · renderer {self.viewport.renderer_info()} · fonts {theme.fonts()['body']} / {theme.fonts()['heading']}")

    def _build_header(self) -> QtWidgets.QFrame:
        fr = QtWidgets.QFrame()
        fr.setObjectName("header")
        lay = QtWidgets.QHBoxLayout(fr)
        lay.setContentsMargins(24, 14, 24, 12)
        left = QtWidgets.QVBoxLayout()
        left.setSpacing(5)
        rule = QtWidgets.QFrame()
        rule.setObjectName("accentRule")
        left.addWidget(rule, 0, Qt.AlignLeft)
        t = QtWidgets.QLabel("Hull still-water resistance")
        t.setObjectName("appTitle")
        t.setFont(theme.heading_font(22))
        t.setWordWrap(True)
        left.addWidget(t)
        s = QtWidgets.QLabel("Upload a hull, set the water baseline, mesh and solve in Fluent; the resistance curve, the wall y+, the nominal wake and the report come back.")
        s.setObjectName("appSubtitle")
        s.setWordWrap(True)
        s.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        t.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        left.addWidget(s)
        lay.addLayout(left, 1)
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(kicker("Adriti Techno Engineering  ·  PyAnsys pipeline  ·  Ansys 2026 R1"), 0, Qt.AlignRight)
        logo = QtWidgets.QWidget()
        ll = QtWidgets.QHBoxLayout(logo)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(8)
        mark = QtWidgets.QLabel()
        pm = QtGui.QPixmap(str(theme.ASSETS / "adriti-mark.png"))
        if not pm.isNull():
            mark.setPixmap(pm.scaledToHeight(34, Qt.SmoothTransformation))
        ll.addWidget(mark)
        word = QtWidgets.QLabel("Adriti")
        word.setObjectName("wordmark")
        word.setFont(theme.body_font(22, bold=True))
        ll.addWidget(word)
        right.addWidget(logo, 0, Qt.AlignRight)
        rw = QtWidgets.QWidget()
        rw.setLayout(right)
        lay.addWidget(rw, 0)
        self._header_right = rw
        self._header = fr
        fr.installEventFilter(self)
        return fr

    def _build_action_bar(self) -> QtWidgets.QFrame:
        from .. import app as _app_mod

        fr = QtWidgets.QFrame()
        fr.setObjectName("actionBar")
        outer = QtWidgets.QHBoxLayout(fr)
        outer.setContentsMargins(24, 8, 24, 8)
        outer.setSpacing(8)
        flow_w = QtWidgets.QWidget()
        lay = FlowLayout(flow_w, spacing=8)
        outer.addWidget(flow_w, 1)
        self.project_btn = QtWidgets.QToolButton()
        self.project_btn.setText("PROJECT  ▾")
        self.project_btn.setFont(theme.caps_font(12))
        self.project_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.project_btn.setCursor(Qt.PointingHandCursor)
        self.project_btn.setStyleSheet(
            f"QToolButton {{ background: {theme.C['white']}; color: {theme.NAVY}; border: 1px solid {theme.C['ink_300']}; padding: 0 14px; min-height: 32px; font-weight: 700; }}"
            f"QToolButton::menu-indicator {{ image: none; }} QToolButton:hover {{ background: {theme.C['navy_50']}; }}"
        )
        self.project_menu = QtWidgets.QMenu(self)
        self.project_menu.addAction("New project", self.new_project, QtGui.QKeySequence.New)
        self.project_menu.addAction("New from template…", self.new_from_template)
        self.project_menu.addAction("Open project…", self.open_project, QtGui.QKeySequence.Open)
        self.recent_menu = self.project_menu.addMenu("Open recent")
        self.project_menu.addSeparator()
        self.project_menu.addAction("Save", self.save_project, QtGui.QKeySequence.Save)
        self.project_menu.addAction("Save as…", self.save_project_as, QtGui.QKeySequence.SaveAs)
        self.project_menu.addAction("Save as template…", self.save_as_template)
        self.project_menu.addAction("Template folder…", self.choose_template_folder)
        self.project_menu.addSeparator()
        self.project_menu.addAction("Open hull…", self.open_hull)
        self.project_menu.addAction("Output folder…", self.choose_work_dir)
        self.project_menu.addAction("Open work folder", self._open_work_folder)
        self.project_menu.aboutToShow.connect(self._fill_recent)
        self.project_btn.setMenu(self.project_menu)
        lay.addWidget(self.project_btn)
        self.act_open = button("Open hull", self.open_hull)
        self.act_save = button("Save", self.save_project, tip="Save the project file (Ctrl+S)")
        lay.addWidget(self.act_open)
        lay.addWidget(self.act_save)
        gap0 = QtWidgets.QWidget()
        gap0.setFixedWidth(10)
        lay.addWidget(gap0)
        self.act_run = button("Run all", self.run_all, primary=True, tip="hydro → checks → geometry → mesh → solve / sweep / sequence → post → PDF report")
        self.act_hydro = button("Hydro only", lambda: self.run_stages(["hydro", "check"]))
        lay.addWidget(self.act_run)
        lay.addWidget(self.act_hydro)
        self.act_dry = button("Dry run", checkable=True, tip="Run the pipeline without launching Ansys products: prints the plan and writes the hydrostatics only")
        self.act_dry.setChecked(not _app_mod._ansys_available())
        lay.addWidget(self.act_dry)
        self.act_stop = button("Stop…", self.stop_run, danger=True, tip="Stop the run: keep or discard the current state, or let the stage finish")
        self.act_term = button("Terminate…", self.terminate_run, danger=True, tip="Kill the Fluent session at once; keep or delete the files on disk")
        self.act_stop.setEnabled(False)
        self.act_term.setEnabled(False)
        lay.addWidget(self.act_stop)
        lay.addWidget(self.act_term)
        gap = QtWidgets.QWidget()
        gap.setFixedWidth(12)
        lay.addWidget(gap)
        self._view_buttons = []
        for name, key in (("Iso", "iso"), ("Top", "top"), ("Side", "side"), ("Front", "front")):
            self._view_buttons.append(button(name, lambda _c=False, k=key: self.viewport.view(k), ghost=True))
        self._view_buttons.append(button("Fit", self.fit_all, ghost=True))
        self._view_buttons.append(button("Fit hull", self.fit_hull, ghost=True))
        self._view_buttons.append(button("Propeller", lambda: self._focus_propeller(), ghost=True, tip="Show the propeller plane with its name and zoom the 3-D view on it"))
        self.act_domain = button("Show domain", checkable=True)
        self.act_domain.setChecked(True)
        self.act_domain.toggled.connect(lambda _v: self._refresh_domain())
        self._view_buttons.append(self.act_domain)
        self._view_buttons.append(button("Screenshot", self.screenshot))
        for b in self._view_buttons:
            lay.addWidget(b)
        self.view_menu_btn = QtWidgets.QToolButton()
        self.view_menu_btn.setText("VIEW  ▾")
        self.view_menu_btn.setFont(theme.caps_font(12))
        self.view_menu_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.view_menu_btn.setCursor(Qt.PointingHandCursor)
        self.view_menu_btn.setStyleSheet(self.project_btn.styleSheet())
        vm = QtWidgets.QMenu(self)
        for name, key in (("Isometric", "iso"), ("Top", "top"), ("Side", "side"), ("Front", "front")):
            vm.addAction(name, lambda k=key: self.viewport.view(k))
        vm.addSeparator()
        vm.addAction("Fit everything", self.fit_all)
        vm.addAction("Fit hull", self.fit_hull)
        vm.addAction("Zoom on the propeller plane", lambda: self._focus_propeller())
        vm.addSeparator()
        self._act_domain_menu = vm.addAction("Show domain")
        self._act_domain_menu.setCheckable(True)
        self._act_domain_menu.setChecked(True)
        self._act_domain_menu.toggled.connect(self.act_domain.setChecked)
        self.act_domain.toggled.connect(self._act_domain_menu.setChecked)
        vm.addAction("Screenshot…", self.screenshot)
        self.view_menu_btn.setMenu(vm)
        self.view_menu_btn.setVisible(False)
        lay.addWidget(self.view_menu_btn)
        self.help_btn = button("?", checkable=True, tip="Help: what every item is, why it matters and how to read it (F1)")
        self.help_btn.setFixedWidth(38)
        self.help_btn.toggled.connect(self._toggle_help)
        outer.addWidget(self.help_btn, 0, Qt.AlignTop)
        return fr

    def _build_callout(self) -> QtWidgets.QFrame:
        fr = QtWidgets.QFrame()
        fr.setObjectName("callout")
        fr.setFixedHeight(44)
        lay = QtWidgets.QHBoxLayout(fr)
        lay.setContentsMargins(24, 0, 24, 0)
        lay.setSpacing(18)
        lab = QtWidgets.QLabel("STATUS")
        lab.setObjectName("calloutLabel")
        lab.setFont(theme.caps_font(12))
        lay.addWidget(lab)
        self.status_lab = QtWidgets.QLabel("no hull loaded")
        self.status_lab.setObjectName("calloutText")
        self.status_lab.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        lay.addWidget(self.status_lab, 1)
        self.stage_lab = QtWidgets.QLabel("")
        self.stage_lab.setObjectName("calloutLabel")
        self.stage_lab.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.stage_lab.setFont(theme.caps_font(11))
        lay.addWidget(self.stage_lab, 2)
        self.conv_lab = QtWidgets.QLabel("")
        self.conv_lab.setObjectName("calloutLabel")
        self.conv_lab.setFont(theme.caps_font(11))
        self.conv_lab.setToolTip("Convergence marks: NUM = every scaled residual below the target; ENG = the drag coefficient steady within the band")
        lay.addWidget(self.conv_lab)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setObjectName("runProgress")
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(True)
        self.progress.setFormat("%p %")
        self.progress.setMinimumWidth(120)
        self.progress.setMaximumWidth(300)
        self.progress.setFixedHeight(18)
        self.progress.setStyleSheet(
            f"QProgressBar#runProgress {{ max-height: 18px; min-height: 18px; background: #ECEAE4; border: 1px solid {theme.C['navy_300']}; "
            f"text-align: center; color: #111827; font-weight: 700; font-size: 11px; }} QProgressBar#runProgress::chunk {{ background: #F59E0B; }}"
        )
        self.progress.setVisible(False)
        lay.addWidget(self.progress)
        return fr

    def _shortcuts(self) -> None:
        for seq, slot in (
            (QtGui.QKeySequence.New, self.new_project),
            (QtGui.QKeySequence.Open, self.open_project),
            (QtGui.QKeySequence.Save, self.save_project),
            (QtGui.QKeySequence.SaveAs, self.save_project_as),
            (QtGui.QKeySequence(Qt.Key_F1), lambda: self.help_btn.toggle()),
        ):
            sc = QtGui.QShortcut(seq, self)
            sc.activated.connect(slot)

    def eventFilter(self, obj, ev):  # noqa: N802
        if obj is getattr(self, "_header", None) and ev.type() == QtCore.QEvent.Resize:
            self._header_right.setVisible(obj.width() >= self.HEADER_LOGO_MIN)
            compact = obj.width() < self.COMPACT_BAR_BELOW
            for b in getattr(self, "_view_buttons", []):
                b.setVisible(not compact)
            if getattr(self, "view_menu_btn", None) is not None:
                self.view_menu_btn.setVisible(compact)
        return super().eventFilter(obj, ev)

    def _toggle_help(self, on: bool) -> None:
        self.help.setVisible(bool(on))
        if on:
            sizes = self._hsplit.sizes()
            if sizes[2] < 300:
                want = 340 if sum(sizes) < 1500 else 380
                take = want - sizes[2]
                left = max(self.LEFT_MIN_WITH_HELP, sizes[0] - take)
                page = max(self.pages.minimumWidth(), sizes[0] + sizes[1] - take - left)
                self._hsplit.setSizes([left, page, want])
            if not getattr(self, "_help_for_card", False):
                self.help.show_page(PAGES[max(0, self.nav.currentRow())])

    def _card_help(self, key: str) -> None:
        self._help_for_card = True
        try:
            if not self.help_btn.isChecked():
                self.help_btn.setChecked(True)
            self.help.show_card(key, page=PAGES[max(0, self.nav.currentRow())])
        finally:
            self._help_for_card = False

    def _focus_propeller(self) -> None:
        if PAGES[max(self.nav.currentRow(), 0)] == "Blade design" and getattr(self.viewport, "_designed_prop_center", None) is not None:
            if self.viewport.focus_designed_propeller():
                self.log("3-D view: zoomed on the synthesized 3-D propeller rotor and physics overlays")
                return
        if self.prj.propeller_disk() is None:
            self.log("the propeller plane is switched off: tick 'extract the nominal wake' on the Domain & BOI page")
            return
        self._refresh_propeller(force=True)
        if self.viewport.focus_propeller():
            self.log("3-D view: the propeller plane (amber disk, with its name); 'Fit' or 'Fit hull' brings the whole hull back")

    def _propeller_default(self) -> None:
        wanted = self._propeller_wanted()
        if wanted and getattr(self, "_prop_stale", False):
            QtCore.QTimer.singleShot(0, self._refresh_propeller)
        if PAGES[max(self.nav.currentRow(), 0)] == "Domain & BOI":
            QtCore.QTimer.singleShot(0, self.p_dom.refresh_propeller_if_stale)
        self.viewport.set_propeller_visible(wanted)

    def _propeller_wanted(self) -> bool:
        page = PAGES[max(self.nav.currentRow(), 0)]
        return page == "Domain & BOI" or (page == "Results" and bool(getattr(self, "_wake_on", False)))

    def _work_dir(self) -> Path:
        w = Path(self.prj.cfg.get("work_dir", "runs/default"))
        return w if w.is_absolute() else self.prj.base_dir / w

    def _title(self) -> None:
        name = self.prj.config_path.name if self.prj.config_path else "unsaved project"
        self.setWindowTitle(f"{self.prj.project_name} — {name}{' *' if self.prj.dirty else ''} — Hull still-water resistance — Adriti Techno Engineering")

    def _focus_input(self, key: str) -> None:
        self.nav.setCurrentRow(0)
        QtCore.QTimer.singleShot(0, lambda: self.p_quick.focus_input(key))

    def _append_log(self, line: str) -> None:
        con = getattr(self, "console", None)
        if con is not None:
            con.appendPlainText(f"{time.strftime('%H:%M:%S')}  {line}")
        slab = getattr(self, "stage_lab", None)
        if slab is None or not str(line).strip():
            return
        txt_attr = getattr(slab, "text", "")
        cur = str((txt_attr() if callable(txt_attr) else txt_attr) or "").strip()
        if getattr(self, "_locked", False) or (cur and cur.startswith(MainWindow._STICKY_STAGE_PREFIXES)):
            return
        short = str(line).strip()
        slab.setText((short[:69] + "…" if len(short) > 70 else short).upper())

    def log(self, line: str) -> None:
        MainWindow._append_log(self, line)

    def closeEvent(self, ev):  # noqa: N802
        pool = getattr(self, "_pool", None)
        if pool is not None:
            if self.interactive:
                ans = QtWidgets.QMessageBox.question(self, "Designs are running", "Designs of a study are running at once. Stop them and save their state before the window closes?")
                if ans != QtWidgets.QMessageBox.Yes:
                    ev.ignore()
                    return
            pool.request_stop("save")
            self.log("closing when the designs running at once have stopped ...")
            t = QtCore.QTimer(self)
            t.timeout.connect(lambda: (self.close() if getattr(self, "_pool", None) is None else None))
            t.start(1000)
            ev.ignore()
            return
        rw = getattr(self, "_report_worker", None)
        if rw is not None and rw.isRunning():
            if not getattr(self, "_close_after_reports", False):
                self._close_after_reports = True
                self.log("closing when the reports are written ...")
                self.stage_lab.setText("CLOSING WHEN THE REPORTS ARE WRITTEN")
            ev.ignore()
            return
        p_study = getattr(self, "p_study", None)
        srw = getattr(p_study, "_report_worker", None) if p_study is not None else None
        if srw is not None and srw.isRunning() is True:
            if not getattr(self, "_close_after_study_report", False):
                self._close_after_study_report = True
                self.log("closing when the study report is written ...")
                srw.finished.connect(lambda: QtCore.QTimer.singleShot(0, self.close))
            ev.ignore()
            return
        if self.worker is not None and self.worker.isRunning():
            if getattr(self, "_close_pending", False):
                ev.ignore()
                return
            if self.interactive:
                box = QtWidgets.QMessageBox(self)
                box.setWindowTitle("Run in progress")
                box.setText(
                    "A pipeline run is still in progress (Fluent may be running).\nHow should it end before the window closes?\n\n"
                    "A stop while Fluent is still starting or setting up keeps nothing of that solve: nothing has been computed yet."
                )
                b_save = box.addButton("Stop and save the state", QtWidgets.QMessageBox.AcceptRole)
                b_term = box.addButton("Terminate Fluent (keep files)", QtWidgets.QMessageBox.DestructiveRole)
                box.addButton(QtWidgets.QMessageBox.Cancel)
                box.exec()
                if box.clickedButton() is b_save:
                    self.worker.request_stop("save")
                elif box.clickedButton() is b_term:
                    self.worker.terminate(keep_files=True)
                else:
                    ev.ignore()
                    return
            else:
                self.worker.request_stop("save")
            self._close_pending = True
            self.log("closing when the run has ended ...")
            ev.ignore()
            return
        if self._confirm_discard():
            p_res = getattr(self, "p_res", None)
            if p_res is not None and hasattr(p_res, "flow_card"):
                p_res.flow_card.stop_reader()
            p_chk = getattr(self, "p_chk", None)
            if p_chk is not None and hasattr(p_chk, "stop_workers"):
                p_chk.stop_workers()
            if p_study is not None and hasattr(p_study, "stop_workers"):
                p_study.stop_workers()
            p_blade = getattr(self, "p_blade", None)
            if p_blade is not None and hasattr(p_blade, "stop_workers"):
                p_blade.stop_workers()
            prj = getattr(self, "prj", None)
            if prj is not None and hasattr(prj, "cleanup"):
                prj.cleanup()
            vp = getattr(self, "viewport", None)
            if vp is not None and hasattr(vp, "cleanup"):
                vp.cleanup()
            ev.accept()
        else:
            ev.ignore()
