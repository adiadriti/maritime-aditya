"""Project file management, templates, hull loading/checking, and screenshot actions."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("QT_API", "pyside6")
from qtpy import QtCore, QtGui, QtWidgets  # noqa: E402

from ..dialogs import default_project_root  # noqa: E402
from ..state import _default_config_path  # noqa: E402


class ProjectActionsMixin:
    """New/open/save project, templates, work folder, hull loading/checking, and screenshots."""

    def _confirm_discard(self) -> bool:
        if not self.prj.dirty or not self.interactive:
            return True
        r = QtWidgets.QMessageBox.question(
            self, "Unsaved changes", "The project has unsaved changes. Save them first?",
            QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel,
        )
        if r == QtWidgets.QMessageBox.Save:
            return self.save_project() is not None
        return r == QtWidgets.QMessageBox.Discard

    def new_project(self) -> None:
        from .. import app as _app_mod

        if self._refuse_while_running("starting a new project") or not self._confirm_discard():
            return
        self.prj.new()
        self.viewport.clear_all()
        if self.interactive:
            dlg = _app_mod.StartDialog(self, self.prj, flavour="new")
            if dlg.exec() and dlg.action == "new":
                self.apply_project_location(dlg.folder, dlg.name)
        self._title()

    def choose_template_folder(self) -> Optional[str]:
        start = self.prj.template_folder or str(Path.home())
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder of the tow-tank templates", start)
        if folder:
            self.prj.set_template_folder(folder)
            self.log(f"templates are read from and saved to {folder}")
        return folder or None

    def new_from_template(self, template: Optional[dict] = None) -> None:
        """A new project from a template: the built-in one or one of the template folder."""
        from hullres import templates as tpl
        from .. import app as _app_mod

        if self._refuse_while_running("starting a new project") or not self._confirm_discard():
            return
        if template is None:
            found = [t for t in tpl.available(self.prj.template_folder) if not t.get("error")]
            bad = [t for t in tpl.available(self.prj.template_folder) if t.get("error")]
            for t in bad:
                self.log(f"template not readable: {t['name']}: {t['error']}")
            names = [t["name"] + (" (built in)" if t.get("builtin") else "") for t in found]
            name, ok = QtWidgets.QInputDialog.getItem(self, "New from template", "Template:", names, 0, False)
            if not ok:
                return
            template = found[names.index(name)]
        self.prj.new()
        self.viewport.clear_all()
        self.prj.apply_template(template)
        if self.interactive:
            dlg = _app_mod.StartDialog(self, self.prj, flavour="new")
            if dlg.exec() and dlg.action == "new":
                self.apply_project_location(dlg.folder, dlg.name)
        self.nav.setCurrentRow(0)
        self.log(f"new project from the template '{template.get('name')}': open the hull (step 1 of the Tow tank page)")
        self._title()

    def save_as_template(self, name: Optional[str] = None, description: str = "", folder: Optional[str] = None) -> Optional[Path]:
        """Save this project's mesh, solver, post-processing, domain rules, and water settings as a hull-free template."""
        from hullres import templates as tpl

        if name is None:
            name, ok = QtWidgets.QInputDialog.getText(self, "Save as template", "Name of the template:")
            if not ok or not name.strip():
                return None
            description, ok = QtWidgets.QInputDialog.getMultiLineText(self, "Save as template", "What it is for (shown when it is chosen):")
            if not ok:
                return None
        folder = folder or self.prj.template_folder or self.choose_template_folder()
        if not folder:
            return None
        keys = (self.prj.cfg.get("template") or {}).get("inputs")
        inputs = [i for i in tpl.INPUTS if i["key"] in keys] if keys else None
        safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in name).strip().replace(" ", "_") or "template"
        path = tpl.save(tpl.make(self.prj.to_cfg(), name, description, inputs=inputs), Path(folder) / safe)
        self.log(f"template saved: {path}")
        return path

    def apply_project_location(self, folder, name: str) -> Optional[Path]:
        """Put the project file, the run outputs and the database into ``folder``."""
        from .. import app as _app_mod

        try:
            p = _app_mod.StartDialog.apply_new_project(self.prj, Path(folder), name)
        except Exception as exc:
            self.log(f"project folder not usable: {exc}")
            QtWidgets.QMessageBox.critical(self, "Project folder", f"The project could not be created there.\n{exc}")
            return None
        self.p_res.set_work_dir(self._work_dir())
        self.log(f"project created: {p} · outputs go to {self.prj.cfg.get('work_dir')}")
        self._title()
        return p

    def choose_work_dir(self) -> Optional[Path]:
        """Ask where the run outputs should be written (work_dir)."""
        start = str(self._work_dir().parent if self._work_dir().parent.exists() else Path.home())
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder for the run files (work_dir)", start)
        if not d:
            return None
        self.prj.cfg["work_dir"] = d
        self.prj.touch("config")
        self.p_res.set_work_dir(self._work_dir())
        self._refresh_continue()
        self.log(f"run outputs will be written to {d}")
        return Path(d)

    def start_dialog(self) -> None:
        """The start-up question: where should the project live (new folder, recent project, or carry on)."""
        from .. import app as _app_mod

        dlg = _app_mod.StartDialog(self, self.prj, flavour="start")
        if not dlg.exec():
            return
        if dlg.action == "new" and dlg.folder:
            self.apply_project_location(dlg.folder, dlg.name or "hull_project")
        elif dlg.action == "open" and dlg.path:
            self.open_project_file(dlg.path)

    def open_project(self) -> None:
        if self._refuse_while_running("opening another project") or not self._confirm_discard():
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open project", str(self.prj.config_path.parent if self.prj.config_path else self.prj.root),
            "Hull resistance project (*.yaml *.yml)",
        )
        if path:
            self.open_project_file(path)

    def open_project_file(self, path: str) -> None:
        if self._refuse_while_running("opening another project"):
            return
        try:
            self.prj.open(path)
        except Exception as exc:
            self.log(f"could not open {path}: {exc}")
            QtWidgets.QMessageBox.critical(self, "Project", f"The project could not be opened.\n{exc}")
            return
        self.p_res.set_work_dir(self._work_dir())
        self._title()

    def _open_config_text(self, text: str) -> None:
        """A configuration stored in the run database, loaded as an unsaved project."""
        if not self._confirm_discard():
            return
        tmp = self._work_dir().parent / "_from_database.yaml"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(text, encoding="utf-8")
        self.prj.open(tmp)
        self.prj.config_path = None
        self.prj.dirty = True
        self._title()
        self.log("configuration of the selected run loaded (unsaved project)")

    def save_project(self) -> Optional[Path]:
        protected = {(self.prj.root / "config.yaml").resolve(), _default_config_path(self.prj.root).resolve()}
        if self.prj.config_path is None or self.prj.config_path.resolve() in protected:
            return self.save_project_as()
        p = self.prj.save()
        self._title()
        return p

    def save_project_as(self) -> Optional[Path]:
        protected = {(self.prj.root / "config.yaml").resolve(), _default_config_path(self.prj.root).resolve()}
        if self.prj.config_path is not None and self.prj.config_path.resolve() not in protected:
            default = str(self.prj.config_path)
        else:
            default_dir = default_project_root()
            default_dir.mkdir(parents=True, exist_ok=True)
            default = str(default_dir / f"{self.prj.project_name}.yaml")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save project as", default, "Hull resistance project (*.yaml *.yml)")
        if not path:
            return None
        p = self.prj.save(path)
        self._title()
        return p

    def save_config(self) -> Optional[Path]:
        return self.save_project_as()

    def _fill_recent(self) -> None:
        self.recent_menu.clear()
        items = self.prj.recent()
        if not items:
            a = self.recent_menu.addAction("(none)")
            a.setEnabled(False)
        for p in items:
            self.recent_menu.addAction(p, lambda _c=False, pp=p: (self._confirm_discard() and self.open_project_file(pp)))

    def _open_work_folder(self) -> None:
        w = self._work_dir()
        w.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(w)))

    def open_hull(self) -> None:
        if self._refuse_while_running("loading another hull"):
            return
        start = str(self.prj.config_path.parent) if self.prj.config_path else str(self.prj.settings.value("last_hull_dir", str(self.prj.root)))
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open hull", start, "Hull geometry (*.step *.stp *.iges *.igs *.stl *.obj *.ply);;All files (*)",
        )
        if path:
            self.prj.settings.setValue("last_hull_dir", str(Path(path).parent))
            self.load_hull(path)

    def load_hull(self, path: str) -> None:
        if self._refuse_while_running("loading another hull"):
            return
        try:
            t0 = time.time()
            self.prj.load_hull(path)
            self.log(f"hull loaded: {path} ({time.time() - t0:.1f} s)")
        except Exception as exc:
            self.log(f"could not load {path}: {exc}")
            QtWidgets.QMessageBox.critical(self, "Hull", f"The hull could not be loaded.\n{exc}")

    def check_hull(self) -> None:
        """Check hull watertightness/manifoldness, mark defects in 3-D view, and offer mesh repair when needed."""
        import numpy as np

        from hullres import hullcheck
        from hullres import hydrostatics as hydro

        prj = self.prj
        if prj.hull is None:
            self.log("load a hull first (step 1 of the Tow tank page)")
            return
        mesh = prj.hull.mesh
        target = prj.full if prj.full is not None else (hydro.make_full_hull(mesh)[0] if hydro.classify_symmetry(mesh)["kind"] == "half" else mesh)
        res = hullcheck.check(target)
        if prj.symmetry.get("repaired"):
            seam_note = f"centre-plane seam healed ({prj.symmetry['repaired']})"
            res["repaired_seam"] = prj.symmetry["repaired"]
            res["summary"] = f"{res['summary']} [{seam_note}]"
        res["file"] = prj.cfg["hull"].get("file")
        self.p_quick.show_check(res)
        self.log("hull check: " + res["summary"])
        pts = np.asarray(res.get("points"), dtype=float).reshape(-1, 3)
        if len(pts):
            M = prj.trim_matrix()
            self.viewport.show_marks((M[:3, :3] @ pts.T).T + M[:3, 3])
        else:
            self.viewport.clear_marks()
        if res["ok"] or prj.hull.kind != "mesh":
            return
        r = QtWidgets.QMessageBox.question(
            self, "Repair the hull", res["summary"] + "\n\nRepair the surface mesh — merge coincident points, drop faces of zero area "
            "and duplicates, turn the normals consistently, close small holes — and load the result as a new file next to the original?",
        )
        if r != QtWidgets.QMessageBox.Yes:
            return
        try:
            out, notes = hullcheck.repair_file(prj.hull.path)
        except Exception as exc:
            self.log(f"the repair failed: {exc}")
            return
        self.log(f"hull repaired ({'; '.join(notes)}): {out}")
        self.load_hull(str(out))
        self.check_hull()

    def screenshot(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Screenshot", str(self.prj.root / "viewport.png"), "PNG (*.png)")
        if path:
            self.viewport.screenshot(path)
            self.log(f"screenshot saved: {path}")
