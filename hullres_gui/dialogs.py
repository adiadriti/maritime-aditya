"""
dialogs.py — the small modal dialogs of the GUI.

* :class:`StartDialog`  — where a project lives: asked at start-up (unless switched off) and
  for *New project*: a folder and a name for the project file, or an existing project to open.
  The run outputs (``work_dir``) and the run database follow the project folder.
* :class:`RunDialog`    — asked before every run that launches Ansys: the number of cores for
  the solver and the mesher, the precision, the iteration count, the Fluent window and the
  output folder.  The answers are written into the project so they persist.
* :class:`StopDialog`   — *Stop* (finish the current iteration block, then keep or discard the
  state) and *Terminate* (kill Fluent now, keep or delete what is on disk).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from qtpy import QtCore, QtWidgets
from qtpy.QtCore import Qt

from . import theme
from .widgets import button, caption, ispin

FLUENT_STAGES = ("geometry", "mesh", "solve", "sweep", "refine", "sequence")
SOLVE_STAGES = ("solve", "sweep", "refine", "sequence")


def _settings() -> QtCore.QSettings:
    return QtCore.QSettings("Adriti", "hullres")


def _browse_dir(parent, start: str, title: str = "Choose a folder") -> Optional[str]:
    d = QtWidgets.QFileDialog.getExistingDirectory(parent, title, start or str(Path.home()))
    return d or None


def _in_onedrive(p: Path) -> bool:
    if any("onedrive" in part.lower() for part in p.parts):
        return True
    for key in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        od = os.environ.get(key)
        if od:
            try:
                p.resolve().relative_to(Path(od).resolve())
                return True
            except ValueError:
                pass
    return False


def default_project_root() -> Path:
    """Where new projects go unless the user chooses otherwise: the last folder used (when outside
    OneDrive), else ``~/Documents/hullres_projects`` — or ``%LOCALAPPDATA%/hullres/projects`` when
    ``Documents`` lives inside OneDrive so solver files avoid OneDrive sync locks."""
    last = _settings().value("last_project_dir", "")
    if last and Path(str(last)).exists() and not _in_onedrive(Path(str(last))):
        return Path(str(last))
    docs_str = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DocumentsLocation)
    docs = Path(docs_str) if docs_str else (Path.home() / "Documents")
    if _in_onedrive(docs):
        local = os.environ.get("LOCALAPPDATA")
        if local and not _in_onedrive(Path(local)):
            return Path(local) / "hullres" / "projects"
        if not _in_onedrive(Path.home()):
            return Path.home() / "hullres_projects"
        return Path(local or Path.home()) / "hullres" / "projects"
    return (docs if docs.exists() else Path.home()) / "hullres_projects"


def _dialog_style(dlg: QtWidgets.QDialog) -> None:
    dlg.setStyleSheet(f"QDialog {{ background: {theme.C['white']}; }} QGroupBox {{ font-weight: 700; color: {theme.NAVY}; border: 1px solid {theme.C['ink_300']}; margin-top: 10px; padding: 10px 8px 6px 8px; }}"
                      f"QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; }}")


# ==========================================================================================
class StartDialog(QtWidgets.QDialog):
    """Project location.  ``action`` after ``exec()``: 'new' (folder, name), 'open' (path) or 'skip'."""

    def __init__(self, parent, prj, flavour: str = "start"):
        super().__init__(parent)
        self.prj, self.flavour = prj, flavour
        self.action, self.folder, self.name, self.path = "skip", None, None, None
        self.setWindowTitle("Where should the project live?" if flavour == "start" else "New project")
        self.setMinimumWidth(640)
        _dialog_style(self)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setSpacing(10)
        head = QtWidgets.QLabel("Choose the folder of the project. The project file, every run output "
                                "(<i>runs/&lt;project&gt;</i>) and the run database are kept there.")
        head.setWordWrap(True)
        lay.addWidget(head)

        g = QtWidgets.QGroupBox("New project in a folder")
        gl = QtWidgets.QFormLayout(g)
        self.folder_edit = QtWidgets.QLineEdit(str(default_project_root()))
        self.folder_edit.setMinimumWidth(380)
        gl.addRow("Folder", self._with_browse(self.folder_edit))
        self.name_edit = QtWidgets.QLineEdit(getattr(prj, "project_name", "") or "hull_project")
        gl.addRow("Project name", self.name_edit)
        self.preview = QtWidgets.QLabel("")
        self.preview.setObjectName("hint")
        self.preview.setWordWrap(True)
        gl.addRow("", self.preview)
        b_new = button("Create project here", self._new, primary=True)
        gl.addRow("", b_new)
        lay.addWidget(g)

        if flavour == "start":
            o = QtWidgets.QGroupBox("Open an existing project")
            ol = QtWidgets.QVBoxLayout(o)
            self.recent = QtWidgets.QListWidget()
            self.recent.setMaximumHeight(110)
            for p in (prj.recent() if hasattr(prj, "recent") else []):
                self.recent.addItem(p)
            self.recent.itemDoubleClicked.connect(lambda _it: self._open_selected())
            ol.addWidget(self.recent)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(button("Open selected", self._open_selected))
            row.addWidget(button("Browse for a project file…", self._open_browse))
            row.addStretch(1)
            ol.addLayout(row)
            lay.addWidget(o)

        foot = QtWidgets.QHBoxLayout()
        if flavour == "start":
            self.ask_again = QtWidgets.QCheckBox("ask again at the next start")
            self.ask_again.setChecked(bool(_settings().value("ask_start", True, type=bool)))
            foot.addWidget(self.ask_again)
        foot.addStretch(1)
        foot.addWidget(button("Continue with the current settings" if flavour == "start" else "Cancel", self._skip, ghost=True))
        lay.addLayout(foot)
        self.folder_edit.textChanged.connect(self._preview)
        self.name_edit.textChanged.connect(self._preview)
        self._preview()

    def _with_browse(self, edit: QtWidgets.QLineEdit) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, 1)
        h.addWidget(button("Browse…", lambda: self._browse(edit)))
        return w

    def _browse(self, edit):
        d = _browse_dir(self, edit.text(), "Project folder")
        if d:
            edit.setText(d)

    def _preview(self):
        name = safe_project_name(self.name_edit.text())
        folder = Path(self.folder_edit.text().strip() or str(default_project_root()))   # the folder _new creates
        self.preview.setText(f"project file {folder / (name + '.yaml')}  ·  outputs {folder / 'runs' / name}  ·  database {folder / 'runs' / 'index.sqlite'}")

    def _remember(self):
        if hasattr(self, "ask_again"):
            _settings().setValue("ask_start", self.ask_again.isChecked())

    def _new(self):
        folder = Path(self.folder_edit.text().strip() or str(default_project_root()))
        name = safe_project_name(self.name_edit.text())
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Project folder", f"The folder cannot be created:\n{exc}")
            return
        _settings().setValue("last_project_dir", str(folder))
        self.action, self.folder, self.name = "new", folder, name
        self._remember()
        self.accept()

    def _open_selected(self):
        it = self.recent.currentItem() if hasattr(self, "recent") else None
        if it is None:
            return
        self.action, self.path = "open", it.text()
        self._remember()
        self.accept()

    def _open_browse(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open project", str(default_project_root()), "Hull resistance project (*.yaml *.yml)")
        if path:
            _settings().setValue("last_project_dir", str(Path(path).parent))
            self.action, self.path = "open", path
            self._remember()
            self.accept()

    def _skip(self):
        self.action = "skip"
        self._remember()
        self.reject()

    @staticmethod
    def should_ask() -> bool:
        return bool(_settings().value("ask_start", True, type=bool))

    @staticmethod
    def apply_new_project(prj, folder: Path, name: str) -> Path:
        """Point an (unsaved) project at ``folder``: project file, run outputs and database; saves it."""
        folder = Path(folder)
        name = safe_project_name(name)
        prj.cfg["project_name"] = name
        if getattr(prj, "hull", None) is None:             # a new project starts without the example hull of config.yaml
            hull = prj.cfg.setdefault("hull", {})
            hull["file"], hull["mesh_file"] = None, None
            # ... and without the example's centre of gravity
            prj.cfg.setdefault("stability", {}).update({"lcg": None, "kg": None, "tcg": 0.0, "tow_height": None})
        prj.cfg["work_dir"] = str(folder / "runs" / name)
        prj.cfg.setdefault("database", {})["path"] = str(folder / "runs" / "index.sqlite")
        (folder / "runs").mkdir(parents=True, exist_ok=True)
        return prj.save(folder / f"{name}.yaml")


_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def safe_project_name(text: str) -> str:
    """A project name that is a valid file and folder name everywhere: the characters Windows
    reserves (<>:"/\\|?* and control characters) and spaces become '_', trailing dots and spaces
    go, and a device name (CON, NUL, COM1 ...) gets a leading '_'.  The name also names the Fluent
    files and the report."""
    import re

    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", (text or "").strip()).replace(" ", "_").rstrip(" .") or "hull_project"
    if s.split(".")[0].upper() in _RESERVED:
        s = "_" + s
    return s


# ==========================================================================================
class RunDialog(QtWidgets.QDialog):
    """Run settings asked right before Fluent is launched."""

    def __init__(self, parent, prj, stages: List[str], work: Path):
        super().__init__(parent)
        self.prj, self.stages = prj, list(stages)
        self.setWindowTitle("Run settings")
        self.setMinimumWidth(620)
        _dialog_style(self)
        cfg = prj.cfg
        ncpu = os.cpu_count() or 4
        lay = QtWidgets.QVBoxLayout(self)
        lay.setSpacing(10)
        from hullres.tank import run_kind_words

        head = QtWidgets.QLabel(f"Stages: <b>{' → '.join(self.stages)}</b>. The run computes {run_kind_words(cfg)}. This machine "
                                f"has {ncpu} logical cores; each Fluent process needs an HPC licence token beyond the first few cores.")
        head.setWordWrap(True)
        lay.addWidget(head)

        g = QtWidgets.QGroupBox("Processes and precision")
        gl = QtWidgets.QFormLayout(g)
        self._cfg_solver_cores = int((cfg.get("solver") or {}).get("processor_count", 4))
        self._cfg_mesh_cores = int((cfg.get("mesh") or {}).get("processor_count", 4))
        self.solver_cores = ispin(1, 4096)                 # the same bounds as the Solve / Mesh pages: a 64-process
        self.solver_cores.setValue(self._cfg_solver_cores)   # project opened on a laptop keeps its count
        self.mesh_cores = ispin(1, 1024)
        self.mesh_cores.setValue(self._cfg_mesh_cores)
        self.prec = QtWidgets.QComboBox()
        self.prec.addItems(["double", "single"])
        self.prec.setCurrentText(str((cfg.get("solver") or {}).get("precision", "double")))
        gl.addRow("Solver cores (Fluent solver)", self.solver_cores)
        gl.addRow("Meshing cores (Fluent Meshing)", self.mesh_cores)
        gl.addRow("Precision", self.prec)
        self.show_win = QtWidgets.QCheckBox("show the Fluent window while it runs")
        self.show_win.setChecked(bool((cfg.get("solver") or {}).get("show_fluent_window")) or (cfg.get("solver") or {}).get("ui_mode") == "gui")
        gl.addRow("", self.show_win)
        lay.addWidget(g)

        self.iters = None
        self.per_point = any(st in ("sweep", "refine") for st in self.stages)
        if any(st in SOLVE_STAGES for st in self.stages):
            s = QtWidgets.QGroupBox("Solver")
            sl = QtWidgets.QFormLayout(s)
            self.iters = ispin(1, 200000, 100)
            per_speed = (cfg.get("sweep") or {}).get("iterations_per_speed") if "sweep" in self.stages else None
            self.iters.setValue(int(per_speed or (cfg.get("solver") or {}).get("iterations", 3000)))
            sl.addRow("Iterations" + (" per speed / level" if self.per_point else (" on the last mesh" if "sequence" in self.stages else "")), self.iters)
            self.stop_every = ispin(1, 1000, 5)
            self.stop_every.setValue(int((cfg.get("solver") or {}).get("stop_check_every", 20) or 20))
            sl.addRow("Stop check every N iterations", self.stop_every)
            sl.addRow("", caption("A Stop request takes effect at the end of the running iteration where Fluent supports the interrupt, "
                                  "and at the end of the current block of N iterations otherwise."))
            lay.addWidget(s)

        o = QtWidgets.QGroupBox("Where the files go")
        ol = QtWidgets.QFormLayout(o)
        self._work_seed = str(work)
        self.work_edit = QtWidgets.QLineEdit(str(work))
        self.work_edit.setMinimumWidth(380)
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.work_edit, 1)
        h.addWidget(button("Browse…", self._browse))
        ol.addRow("Output folder (work_dir)", w)
        proj = prj.config_path if getattr(prj, "config_path", None) else "(unsaved project — use Save to choose its location)"
        ol.addRow("Project file", QtWidgets.QLabel(str(proj)))
        ol.addRow("", caption("Mesh, case and data files, the post-processing and the PDF / HTML reports are written below this folder "
                              "(solver/, post/, report/)."))
        lay.addWidget(o)

        foot = QtWidgets.QHBoxLayout()
        self.ask_again = QtWidgets.QCheckBox("ask before every run")
        self.ask_again.setChecked(bool(_settings().value("ask_run", True, type=bool)))
        foot.addWidget(self.ask_again)
        foot.addStretch(1)
        foot.addWidget(button("Cancel", self.reject, ghost=True))
        foot.addWidget(button("Run", self.accept, primary=True))
        lay.addLayout(foot)

    def _browse(self):
        d = _browse_dir(self, self.work_edit.text(), "Output folder")
        if d:
            self.work_edit.setText(d)

    def accept(self):
        """The output folder must be usable before anything is stored or started."""
        text = self.work_edit.text().strip()
        if text:
            try:
                Path(text).mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                QtWidgets.QMessageBox.warning(self, "Output folder", f"The output folder cannot be used:\n{text}\n{exc}")
                return
        super().accept()

    @property
    def iterations(self) -> Optional[int]:
        """The iteration count the engineer confirmed (None when the dialog had no solver part)."""
        return int(self.iters.value()) if self.iters is not None else None

    @staticmethod
    def should_ask() -> bool:
        return bool(_settings().value("ask_run", True, type=bool))

    def apply(self) -> Path:
        """Write the answers into the project configuration; returns the output folder."""
        cfg = self.prj.cfg
        if int(self.solver_cores.value()) != self._cfg_solver_cores:
            cfg.setdefault("solver", {})["processor_count"] = int(self.solver_cores.value())
        if int(self.mesh_cores.value()) != self._cfg_mesh_cores:
            cfg.setdefault("mesh", {})["processor_count"] = int(self.mesh_cores.value())
        cfg.setdefault("solver", {})["precision"] = self.prec.currentText()
        cfg["solver"]["show_fluent_window"] = bool(self.show_win.isChecked())
        cfg["solver"]["ui_mode"] = "gui" if self.show_win.isChecked() else "hidden_gui"
        if self.iters is not None:
            if "sweep" in self.stages:
                cfg.setdefault("sweep", {})["iterations_per_speed"] = int(self.iters.value())
            else:
                cfg["solver"]["iterations"] = int(self.iters.value())
            cfg["solver"]["stop_check_every"] = int(self.stop_every.value())
        text = self.work_edit.text().strip()
        if text and text != self._work_seed:
            cfg["work_dir"] = text                   # an unchanged field keeps the project's (relative) setting
        work = Path(text or cfg.get("work_dir", "runs/default"))
        _settings().setValue("ask_run", self.ask_again.isChecked())
        self.prj.touch("config")
        return work


# ==========================================================================================
class StopDialog(QtWidgets.QDialog):
    """Stop or terminate a running pipeline.  ``mode()`` after ``exec()``:
    stop: 'save' | 'discard' | 'stage'; terminate: 'terminate_keep' | 'terminate_discard'."""

    def __init__(self, parent, flavour: str, state: Optional[dict] = None):
        super().__init__(parent)
        self.flavour = flavour
        st = state or {}
        self.setWindowTitle("Stop the run" if flavour == "stop" else "Terminate the run")
        self.setMinimumWidth(560)
        _dialog_style(self)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setSpacing(10)
        where = st.get("summary") or (st.get("stage") or "the pipeline")
        if flavour == "stop":
            head = QtWidgets.QLabel(f"The run is at <b>{where}</b>.<br>What should happen to the results?")
        else:
            head = QtWidgets.QLabel(f"The run is at <b>{where}</b>.<br><b>Terminate kills the Fluent process at once</b>: the iterations stop immediately "
                                    "and nothing more is written. What should happen to the files already on disk?")
        head.setWordWrap(True)
        lay.addWidget(head)
        # the decision is easier with the state of the run in words: which check holds, which does not and why
        said = list(((st.get("convergence") or {}).get("narrative") or []))
        if said:
            box = QtWidgets.QFrame()
            box.setObjectName("callout")
            bl = QtWidgets.QVBoxLayout(box)
            bl.setContentsMargins(12, 8, 12, 8)
            cap = QtWidgets.QLabel("WHAT THE CHECKS SAY NOW")
            cap.setObjectName("calloutLabel")
            txt = QtWidgets.QLabel(" ".join(said))
            txt.setObjectName("calloutText")
            txt.setWordWrap(True)
            bl.addWidget(cap)
            bl.addWidget(txt)
            lay.addWidget(box)
        self.group = QtWidgets.QButtonGroup(self)
        self.radios = {}
        if flavour == "stop":
            opts = [("save", "Save the current state", "Finish the running iteration (block), write case + data, post-process and report the solution as it is now. "
                                                       "A stop while Fluent is still starting or setting up keeps nothing: nothing has been computed yet."),
                    ("discard", "Discard the current state", "Finish the running iteration (block), write nothing more and close Fluent. The report file written so far stays; "
                                                             "the finished points of a sweep or refinement study are still reported."),
                    ("stage", "Stop after the current stage", "Let the stage finish normally (the whole solve; for a sweep or refinement study the current point); "
                                                               "no further Ansys work starts, the reports of what finished are written.")]
        else:
            opts = [("terminate_keep", "Keep the files on disk", "Autosaves, the report file and anything already written stay in the run folder."),
                    ("terminate_discard", "Delete the partial solver outputs", "The solver output folder of the current point is removed (case, autosaves, report file).")]
        pre_solve = flavour == "stop" and str(st.get("stage") or "") not in ("", "solve", "sweep", "refine", "post", "report")
        if pre_solve:                                    # nothing is solved yet: every answer ends the run after this stage
            c = caption(f"No solve has started yet: whichever answer is chosen, the {st.get('stage')} stage finishes and the run ends "
                        "there (meshing cannot be interrupted); the stages that finished are kept.")
            c.setWordWrap(True)
            lay.addWidget(c)
        for i, (key, label, note) in enumerate(opts):
            rb = QtWidgets.QRadioButton(label)
            rb.setChecked((key == "stage") if pre_solve else (i == 0))
            self.group.addButton(rb)
            self.radios[key] = rb
            lay.addWidget(rb)
            c = caption(note)
            c.setContentsMargins(24, 0, 0, 4)
            lay.addWidget(c)
        foot = QtWidgets.QHBoxLayout()
        foot.addStretch(1)
        foot.addWidget(button("Cancel", self.reject, ghost=True))
        foot.addWidget(button("Stop" if flavour == "stop" else "Terminate", self.accept, danger=True))
        lay.addLayout(foot)

    def mode(self) -> str:
        for key, rb in self.radios.items():
            if rb.isChecked():
                return key
        return "stage" if self.flavour == "stop" else "terminate_keep"


# ==========================================================================================
def sweep_mesh_choice(speeds, design_speed: float, work) -> dict:
    """What the user has to decide before a speed sweep: the sweep runs on ONE mesh, which has to suit its
    highest speed.  Returns the facts and the recommendation ('remesh' or 'keep') for the question the main
    window asks: ``{"has_mesh", "v_top", "v_low", "n", "cells", "sized_for", "recommend", "text", "detail"}``."""
    import json
    from pathlib import Path

    vs = [float(v) for v in (speeds or [])] + [float(design_speed)]
    v_top, v_low = max(vs), min(vs)
    out = {"has_mesh": False, "v_top": v_top, "v_low": v_low, "n": len(speeds or []), "cells": None, "sized_for": None, "recommend": "remesh"}
    out["text"] = (f"The sweep runs {out['n']} speeds from {v_low:.4g} to {v_top:.4g} m/s on one mesh. That mesh has to suit the highest speed, "
                   f"{v_top:.4g} m/s: the first cell at the hull (y+), the free-surface band and the wave zone are sized for it.")
    man = None
    try:
        man = json.loads((Path(work) / "mesh" / "mesh_manifest.json").read_text(encoding="utf-8"))
    except Exception:
        man = None
    if not man or not man.get("mesh_file") or not Path(str(man["mesh_file"])).exists():
        out["detail"] = "There is no mesh in the output folder yet: one is generated for the highest speed."
        return out
    out["has_mesh"], out["cells"], out["sized_for"] = True, man.get("cell_count"), man.get("sizing_speed")
    cells = f"{int(out['cells']):,} cells".replace(",", " ") if out["cells"] else "an unknown number of cells"
    s = out["sized_for"]
    if s is None:
        out["detail"] = (f"The mesh in the output folder has {cells}. The speed it was sized for is not recorded (it was made by an earlier version), "
                         "so remeshing is the safe choice.")
    elif abs(float(s) - v_top) <= 0.005 * v_top:
        out["recommend"] = "keep"
        out["detail"] = f"The mesh in the output folder has {cells} and was sized for {float(s):.4g} m/s, the highest speed of this sweep: it can be used as it is."
    elif float(s) < v_top:
        out["detail"] = (f"The mesh in the output folder has {cells} and was sized for {float(s):.4g} m/s, below the highest speed of this sweep. At {v_top:.4g} m/s "
                         f"the wall y+ would be about {v_top / float(s):.2f} times its target and the bow wave could rise out of the fine band: remeshing is recommended.")
    else:
        out["recommend"] = "keep"
        out["detail"] = (f"The mesh in the output folder has {cells} and was sized for {float(s):.4g} m/s, above the highest speed of this sweep. It is finer at "
                         "the wall than this sweep needs and can be used; remesh if the hull, the waterline, the domain or the boxes changed since.")
    return out
