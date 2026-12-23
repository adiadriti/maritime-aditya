"""
flow_browser.py — the 'Flow around the hull' card of the Results page.

The flow read back from the saved case and data (hullres.flowfield, post/flowfield.npz) shown plane by
plane: a transverse section, the centre plane, a depth plane or the propeller plane, coloured by the
axial velocity, the axial vorticity, the turbulence or the pressure of the flow, with the in-plane flow as
arrows, the hull section (grey) and the free surface (blue line).  The value under the mouse is shown
below the graph.  'Read the flow field' reads it for a run folder that has none (a separate process,
no licence); it is not offered while a run is going.
"""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import QThread, Signal

from . import theme
from .widgets import Card, button, caption, guard_plot, hbox

try:
    import pyqtgraph as pg
except Exception:  # pragma: no cover
    pg = None

PLANES = (("section", "Transverse section"), ("centre", "Centre plane"), ("depth", "Depth plane"), ("propeller", "Propeller plane"))
COLOURS = {
    "section": (("u", "Axial velocity u/V"), ("wx", "Axial vorticity ωx L/V"), ("k", "Turbulent kinetic energy k/V²")),
    "centre": (("u", "Axial velocity u/V"), ("cp", "Pressure of the flow C_p")),
    "depth": (("u", "Axial velocity u/V"), ("cp", "Pressure of the flow C_p")),
    "propeller": (("u", "Axial velocity u/V"),),
}


class FlowReader(QThread):
    """Run ``python -m hullres.flowfield`` via ``subprocess.Popen`` so the child can be cancelled cleanly."""

    done = Signal(dict)

    def __init__(self, work: Path, parent=None):
        super().__init__(parent)
        self.work = Path(work)
        self._proc = None
        self._cancelled = False
        self._lock = threading.Lock()

    def cancel(self) -> None:
        """Terminate the background flowfield subprocess immediately."""
        with self._lock:
            self._cancelled = True
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
            else:
                proc.terminate()
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass

    def run(self) -> None:
        import json
        import sys

        if self._cancelled:
            self.done.emit({"skipped": "cancelled"})
            return
        root = Path(__file__).resolve().parents[1]
        cmd = [sys.executable, "-m", "hullres.flowfield", str(self.work.resolve()), "--scale", "1", "--views"]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.setdefault("PYTHONUTF8", "1")
        try:
            with self._lock:
                if self._cancelled:
                    self.done.emit({"skipped": "cancelled"})
                    return
                self._proc = subprocess.Popen(
                    cmd,
                    cwd=str(root),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
            stdout, stderr = self._proc.communicate(timeout=900)
        except subprocess.TimeoutExpired:
            self.cancel()
            res = {"skipped": "flowfield extraction timed out"}
            self.done.emit(res)
            return
        except Exception as exc:  # pragma: no cover - the subprocess reports its own failures
            res = {"skipped": f"{type(exc).__name__}: {exc}"}
            self.done.emit(res)
            return
        finally:
            with self._lock:
                self._proc = None
        if self._cancelled:
            self.done.emit({"skipped": "cancelled"})
            return
        res = None
        for line in reversed((stdout or "").splitlines()):
            if line.startswith("{"):
                try:
                    res = json.loads(line)
                    break
                except ValueError:
                    break
        if res is None:
            msg = (stderr or stdout or "no output").strip().splitlines()[-1:] or ["no output"]
            res = {"skipped": msg[0][:200]}
        self.done.emit(res)


def _cmap(name: str):
    try:
        return pg.colormap.getFromMatplotlib(name)
    except Exception:
        return pg.colormap.get("CET-D1" if name.startswith("RdBu") else "viridis")


def _nice(a: float) -> float:
    if not np.isfinite(a) or a <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(a))
    for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if a <= m * e + 1e-12:
            return float(m * e)
    return float(10 * e)


def streamlines_3d(f: Optional[dict]) -> Optional[dict]:
    """The flow field's 3-D streamlines for the 3-D view: points (CFD frame), line offsets, u/V at each point, and
    whether the computed half is to be mirrored.  None without streamlines."""
    if not f or "sl_points" not in f or len(f["sl_points"]) < 2:
        return None
    pts = np.asarray(f["sl_points"], dtype=float)
    off = np.asarray(f["sl_offsets"], dtype=int)
    u = np.asarray(f["sl_u"], dtype=float) if "sl_u" in f else np.full(len(pts), np.nan)
    return {"points": pts, "offsets": off, "u": u, "mirror": bool((f.get("meta") or {}).get("half", True)),
            "lines": int(len(off) - 1)}


def plane_vectors_3d(f: Optional[dict], key: str, i: int = 0, n: int = 24) -> Optional[dict]:
    """The in-plane flow of a transverse section or the propeller plane as 3-D arrows at the plane's place: about n x n
    points (CFD frame), the vectors (0, v, w)/V, u/V for the colour, the grid step, a label.  Water only (the water
    fraction 0.5 or more), the computed half mirrored.  None for the other planes (they show no arrows)."""
    if not f or key not in ("section", "propeller"):
        return None
    from hullres import flow_views as fv

    pre = "sec" if key == "section" else "pp"
    if f"{pre}_v" not in f:
        return None
    y, z = np.asarray(f[f"{pre}_y"], dtype=float), np.asarray(f[f"{pre}_z"], dtype=float)
    pick = (lambda a: np.asarray(a[i], dtype=float)) if key == "section" else (lambda a: np.asarray(a, dtype=float))
    U, Vv, W, F = pick(f[f"{pre}_u"]), pick(f[f"{pre}_v"]), pick(f[f"{pre}_w"]), pick(f[f"{pre}_vof"])
    meta = f.get("meta") or {}
    if bool(meta.get("half", True)):
        yy, U = fv._mirror(y, U)
        _, Vv = fv._mirror(y, Vv, -1.0)
        _, W = fv._mirror(y, W)
        _, F = fv._mirror(y, F)
        y = yy
    x = float(f["sec_x"][i]) if key == "section" else float((meta.get("disk") or {}).get("x", 0.0))
    step = max(1, len(y) // int(n))
    Y, Z = np.meshgrid(y[::step], z[::step])
    u, v, w, fr = U[::step, ::step], Vv[::step, ::step], W[::step, ::step], F[::step, ::step]
    ok = np.isfinite(v) & np.isfinite(w) & (np.nan_to_num(fr, nan=0.0) >= 0.5)
    if not ok.any():
        return None
    pts = np.column_stack([np.full(int(ok.sum()), x), Y[ok], Z[ok]])
    vec = np.column_stack([np.zeros(int(ok.sum())), v[ok], w[ok]])
    lab = (f"the in-plane flow at x = {x:+.3f} m" if key == "section" else f"the in-plane flow at the propeller plane, x = {x:+.3f} m")
    return {"points": pts, "vectors": vec, "u": np.where(np.isfinite(u[ok]), u[ok], np.nan), "spacing": float(step * (y[1] - y[0])),
            "label": lab, "plane": key, "index": int(i)}


class FlowCard(Card):
    """Browse post/flowfield.npz plane by plane; draw its streamlines and a plane's arrows in the 3-D view."""

    requestStreamlines3d = Signal(object)        # streamlines_3d(...) or None (hide)
    requestVectors3d = Signal(object)            # plane_vectors_3d(...) or None (hide)

    def __init__(self, parent=None):
        super().__init__("Flow around the hull", parent)
        self.view_only = True                       # looking changes nothing; reading is refused while a run is going
        self.work: Optional[Path] = None
        self.f: Optional[dict] = None
        self.d: Optional[dict] = None
        self._running = False
        self._reader: Optional[FlowReader] = None
        self._shown: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, str]] = None   # x, y, values (ny, nx), label
        self.status = caption("no flow field yet: it is read from the saved case and data at the end of the post stage (post.flow_field)")
        self.widget_row(self.status)
        self.read_btn = button("Read the flow field", self._read, tip="Read the flow from the saved case and data of this run folder "
                               "(a separate process, no licence; about 20 s for 1.5 million cells) and draw its pictures")
        self.widget_row(hbox(self.read_btn, stretch_last=True))
        self.plane = QtWidgets.QComboBox()
        for key, lab in PLANES:
            self.plane.addItem(lab, key)
        self.row("Plane", self.plane)
        self.where = QtWidgets.QComboBox()
        self.where.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.where.setMinimumContentsLength(16)
        self.row("Position", self.where)
        self.colour = QtWidgets.QComboBox()
        self.row("Colour", self.colour)
        self.arrows = QtWidgets.QCheckBox("in-plane flow as arrows")
        self.arrows.setChecked(True)
        self.widget_row(self.arrows)
        self.sl3d = QtWidgets.QCheckBox("streamlines in the 3-D view")
        self.vec3d = QtWidgets.QCheckBox("this plane's arrows in the 3-D view")
        self.widget_row(hbox(self.sl3d, self.vec3d, stretch_last=True))
        if pg is not None:
            self.plot = pg.PlotWidget(background="w")
            self.plot.setMinimumHeight(380)
            for ax in ("left", "bottom"):
                self.plot.getAxis(ax).enableAutoSIPrefix(False)        # metres stay metres
                self.plot.getAxis(ax).setPen(pg.mkPen(theme.C["ink_600"]))
                self.plot.getAxis(ax).setTextPen(pg.mkPen(theme.C["ink_600"]))
            self.plot.showGrid(x=True, y=True, alpha=0.12)
            self.plot.getPlotItem().getViewBox().setBorder(pg.mkPen(theme.C["ink_300"]))
            guard_plot(self.plot)
            self.plot.scene().sigMouseMoved.connect(self._hover)
            self.img = pg.ImageItem()
            self.plot.addItem(self.img)
            self.cbar = pg.ColorBarItem(values=(0.0, 1.0), colorMap=_cmap("viridis"), interactive=False, width=14)
            self.cbar.setImageItem(self.img, insert_in=self.plot.getPlotItem())
            self.cbar.axis.enableAutoSIPrefix(False)
            self.iso = pg.IsocurveItem(level=0.5, pen=pg.mkPen(theme.NAVY, width=2))
            self.iso.setParentItem(self.img)
            self.vec = pg.PlotDataItem(pen=pg.mkPen(theme.C["ink_900"] if "ink_900" in theme.C else "#1F2937", width=1), connect="pairs")
            self.plot.addItem(self.vec)
            self.hull_item: Optional[QtWidgets.QGraphicsPolygonItem] = None
            self.disk_item: Optional[QtWidgets.QGraphicsEllipseItem] = None
        else:  # pragma: no cover
            self.plot = QtWidgets.QLabel("pyqtgraph not installed")
        self.widget_row(self.plot)
        self.hover = caption("")
        self.widget_row(self.hover)
        self.plane.currentIndexChanged.connect(lambda _i: self._plane_changed())
        self.where.currentIndexChanged.connect(lambda _i: (self.draw(), self._emit_vectors() if self.vec3d.isChecked() else None))
        self.colour.currentIndexChanged.connect(lambda _i: self.draw())
        self.arrows.toggled.connect(lambda _b: self.draw())
        self.sl3d.toggled.connect(lambda _b: self._emit_streamlines())
        self.vec3d.toggled.connect(lambda _b: self._emit_vectors())
        self._set_enabled()

    # ---- state ------------------------------------------------------------------------------------
    def set_work(self, work: Optional[Path]) -> None:
        self.work = Path(work) if work else None
        self.reload()

    def set_run_active(self, on: bool) -> None:
        self._running = bool(on)
        self._set_enabled()

    def _can_read(self) -> bool:
        if self.work is None or self._running or self._reader is not None:
            return False
        try:
            from hullres import flowfield

            return (self.work / "post" / "surfaces_3d.npz").is_file() and flowfield.find_case_data(self.work) is not None
        except Exception:
            return False

    def _set_enabled(self) -> None:
        self.read_btn.setEnabled(self._can_read())
        if self._running:
            self.read_btn.setToolTip("Not while a run is going: the reading takes 1-2 GB beside Fluent")
        have = self.f is not None
        for w in (self.plane, self.where, self.colour, self.arrows):
            w.setEnabled(have)
        self.sl3d.setEnabled(have and streamlines_3d(self.f) is not None)
        self.vec3d.setEnabled(have and self.plane.currentData() in ("section", "propeller"))

    def _stamp(self):
        """What the shown flow was read from: the folder and the times of the files behind it."""
        if self.work is None:
            return None
        out = [str(self.work)]
        for rel in ("post/flowfield.npz", "post/surfaces_3d.npz"):
            try:
                out.append((self.work / rel).stat().st_mtime)
            except OSError:
                out.append(None)
        try:
            from hullres import flowfield

            cas = flowfield.find_case_data(self.work)
            out.append(cas.with_name(cas.name[: -len(".cas.h5")] + ".dat.h5").stat().st_mtime if cas is not None else None)
        except Exception:
            out.append(None)
        return tuple(out)

    def reload(self, force: bool = False) -> None:
        stamp = self._stamp()
        if not force and stamp is not None and stamp == getattr(self, "_loaded", None):
            self._set_enabled()                     # nothing changed on disk: keep the planes as they are
            return
        self._loaded = stamp
        self.f, self.d = None, None
        why = "no run folder"
        if self.work is not None:
            try:
                from hullres import cfd_views, flowfield

                self.f, why = flowfield.load_current(self.work)
                if self.f is not None:
                    self.d = cfd_views.load(self.work)
            except Exception as exc:
                self.f, why = None, f"cannot read post/flowfield.npz ({exc})"
        if self.f is None:
            self.status.setText(why + (". 'Read the flow field' reads it now." if self._can_read() else ""))
        else:
            m = self.f.get("meta") or {}
            src = (m.get("source") or {}).get("case", "")
            self.status.setText(f"Read from {src or 'the saved case and data'}: {len(self.f['sec_x'])} sections, centre plane, "
                                f"{len(self.f['dep_z'])} depth planes" + (", propeller plane" if "pp_u" in self.f else "")
                                + f", {m.get('streamlines', 0)} streamlines. Velocities over the ship speed V"
                                + ("; the computed half is mirrored about the centre plane." if m.get("half", True) else "."))
        self._set_enabled()
        self._plane_changed()
        self._emit_streamlines()

    # ---- the 3-D view ---------------------------------------------------------------------------------
    def _emit_streamlines(self) -> None:
        self.requestStreamlines3d.emit(streamlines_3d(self.f) if (self.sl3d.isChecked() and self.sl3d.isEnabled()) else None)

    def _emit_vectors(self) -> None:
        key = self.plane.currentData()
        d = None
        if self.vec3d.isChecked() and self.f is not None and key in ("section", "propeller"):
            d = plane_vectors_3d(self.f, key, int(self.where.currentData() or 0))
        self.requestVectors3d.emit(d)

    def reset_3d(self) -> None:
        """Untick the 3-D toggles without asking for a drawing (the page is left: the view clears itself)."""
        for cb in (self.sl3d, self.vec3d):
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)

    def _read(self) -> None:
        if not self._can_read():
            return
        self._reader = FlowReader(self.work, self)
        self._reader.done.connect(self._read_done)
        self.status.setText("reading the flow field from the saved case and data…")
        self._reader.start()
        self._set_enabled()

    def _read_done(self, res: dict) -> None:
        self._reader = None
        if res.get("skipped") == "cancelled":
            self._set_enabled()
            return
        self.reload(force=True)
        if res.get("skipped"):
            self.status.setText(f"flow field not read: {res['skipped']}")

    def stop_reader(self, wait_ms: int = 3000) -> None:
        """Cancel and wait for any running FlowReader thread before widget/window teardown."""
        r = self._reader
        if r is not None:
            try:
                r.done.disconnect(self._read_done)
            except Exception:
                pass
            r.cancel()
            if r.isRunning():
                r.wait(wait_ms)
            self._reader = None

    # ---- drawing -------------------------------------------------------------------------------------
    def _plane_changed(self) -> None:
        key = self.plane.currentData()
        for cb in (self.where, self.colour):
            cb.blockSignals(True)
            cb.clear()
        if self.f is not None:
            f = self.f
            if key == "section":
                labels = (f.get("meta") or {}).get("section_labels") or [""] * len(f["sec_x"])
                for i, (x, lab) in enumerate(zip(f["sec_x"], labels)):
                    self.where.addItem(f"{lab}  (x = {float(x):+.3f} m)", i)
                self.where.setCurrentIndex(min(5, self.where.count() - 1))
            elif key == "depth":
                for i, (z, fr) in enumerate(zip(f["dep_z"], f["dep_frac"])):
                    self.where.addItem(f"{100 * float(fr):.0f} % of the draught  (z = {float(z):+.3f} m)", i)
            else:
                self.where.addItem("—", 0)
            for c, lab in COLOURS[key]:
                self.colour.addItem(lab, c)
        self.where.setEnabled(self.f is not None and key in ("section", "depth"))
        self.arrows.setEnabled(self.f is not None and key in ("section", "propeller"))
        self.vec3d.setEnabled(self.f is not None and key in ("section", "propeller"))
        for cb in (self.where, self.colour):
            cb.blockSignals(False)
        self.draw()
        if self.vec3d.isChecked():
            self._emit_vectors()

    def _clear(self) -> None:
        if pg is None:
            return
        self.img.clear()
        self.iso.setData(None)
        self.vec.setData([], [])
        for it in (self.hull_item, self.disk_item):
            if it is not None:
                self.plot.removeItem(it)
        self.hull_item = self.disk_item = None
        self._shown = None
        self.hover.setText("")

    def draw(self) -> None:
        if pg is None:
            return
        self._clear()
        if self.f is None:
            return
        try:
            self._draw()
        except Exception as exc:                  # a damaged or older file: say so, do not take the page down
            self._clear()
            self.hover.setText(f"cannot draw this plane: {type(exc).__name__}: {exc}")

    def _draw(self) -> None:
        from hullres import flow_views as fv

        f, d = self.f, self.d or {}
        half = bool((f.get("meta") or {}).get("half", True))
        key, col = self.plane.currentData(), self.colour.currentData() or "u"
        i = int(self.where.currentData() or 0)
        vec = None
        poly = None
        if key in ("section", "propeller"):
            pre = "sec" if key == "section" else "pp"
            y, z = np.asarray(f[f"{pre}_y"], dtype=float), np.asarray(f[f"{pre}_z"], dtype=float)
            pick = (lambda a: np.asarray(a[i], dtype=float)) if key == "section" else (lambda a: np.asarray(a, dtype=float))
            F = pick(f[f"{pre}_vof"])
            A = {"u": pick(f[f"{pre}_u"]), "wx": pick(f["sec_wx"]) if key == "section" else None,
                 "k": pick(f["sec_k"]) if key == "section" else None}[col]
            Vv, W = pick(f[f"{pre}_v"]), pick(f[f"{pre}_w"])
            if half:
                yy, A = fv._mirror(y, A, -1.0 if col == "wx" else 1.0)
                _, F = fv._mirror(y, F)
                _, Vv = fv._mirror(y, Vv, -1.0)
                _, W = fv._mirror(y, W)
                y = yy
            if col != "wx":
                A = fv._water(A, F)
            water = np.nan_to_num(F, nan=0.0) >= 0.5
            Vv, W = np.where(water, Vv, np.nan), np.where(water, W, np.nan)
            xs, ys, xl, yl = y, z, "y [m]  (looking forward)", "z [m]"
            if self.arrows.isChecked():
                vec = (Vv, W)
            x_sec = float(f["sec_x"][i]) if key == "section" else float(((f.get("meta") or {}).get("disk") or {}).get("x", 0.0))
            poly = fv._section_poly(d, x_sec) if d else None
            iso = F
        elif key == "centre":
            xs, ys = np.asarray(f["cen_x"], dtype=float), np.asarray(f["cen_z"], dtype=float)
            F = np.asarray(f["cen_vof"], dtype=float)
            A = fv._water(np.asarray(f["cen_u"], dtype=float), F) if col == "u" else np.asarray(f["cen_cp"], dtype=float)
            xl, yl = "x [m]  (bow on the left, flow towards +x)", "z [m]"
            iso = F
            if d:
                try:
                    cv = fv._cv()
                    v, t = cv.side_triangles(d)
                    sx, lo, hi = cv.side_outline(v, t)
                    poly = np.column_stack([np.r_[sx, sx[::-1]], np.r_[hi, lo[::-1]]])
                except Exception:
                    poly = None
        else:                                                       # depth plane: arrays (y, x)
            xs, y = np.asarray(f["dep_x"], dtype=float), np.asarray(f["dep_y"], dtype=float)
            F = np.asarray(f["dep_vof"][i], dtype=float)
            A = fv._water(np.asarray(f["dep_u"][i], dtype=float), F) if col == "u" else np.asarray(f["dep_cp"][i], dtype=float)
            if half:
                y2, A = fv._mirror(y, A, axis=0)
                _, F = fv._mirror(y, F, axis=0)
                y = y2
            ys, xl, yl = y, "x [m]  (bow on the left, flow towards +x)", "y [m]"
            poly = fv._depth_poly(d, float(f["dep_z"][i])) if d else None
            iso = None
        lab = dict(COLOURS[key])[col]
        lo, hi, cmap = self._levels(A, col, key)
        # ImageItem: first array axis along x
        self.img.setImage(np.ascontiguousarray(A.T), autoLevels=False, levels=(lo, hi))
        dx = (xs[-1] - xs[0]) / max(len(xs) - 1, 1)
        dy = (ys[-1] - ys[0]) / max(len(ys) - 1, 1)
        self.img.setRect(QtCore.QRectF(xs[0] - dx / 2, ys[0] - dy / 2, xs[-1] - xs[0] + dx, ys[-1] - ys[0] + dy))
        self.cbar.setColorMap(cmap)
        self.cbar.setLevels((lo, hi))
        self.cbar.axis.setLabel(lab)
        if iso is not None and np.isfinite(iso).any():
            # blank cells (inside the hull) count as water below the still water and as air above it, so that the
            # line is the free surface and does not run round the hull
            filled = np.where(np.isnan(iso), (np.asarray(ys)[:, None] < 0.0).astype(float), iso)
            self.iso.setData(np.ascontiguousarray(filled.T))
        if vec is not None:
            self._vectors(xs, ys, *vec)
        if poly is not None and len(poly) > 2:
            qp = QtGui.QPolygonF([QtCore.QPointF(float(a), float(b)) for a, b in poly])
            self.hull_item = QtWidgets.QGraphicsPolygonItem(qp)
            self.hull_item.setBrush(QtGui.QBrush(QtGui.QColor("#D1D5DB")))
            self.hull_item.setPen(pg.mkPen(theme.C["ink_600"], width=1))
            self.hull_item.setZValue(5)
            self.plot.addItem(self.hull_item)
        if key == "propeller":
            dk = (f.get("meta") or {}).get("disk") or {}
            R = float((f.get("meta") or {}).get("propeller_R") or 0.5 * float(dk.get("D", 0.0) or 0.0))
            if R > 0:
                yc, zc = float(dk.get("y", 0.0)), float(dk.get("z", 0.0))
                self.disk_item = QtWidgets.QGraphicsEllipseItem(yc - R, zc - R, 2 * R, 2 * R)
                pen = pg.mkPen("w", width=2, style=QtCore.Qt.DashLine)
                pen.setCosmetic(True)
                self.disk_item.setPen(pen)
                self.disk_item.setZValue(6)
                self.plot.addItem(self.disk_item)
        self.plot.setLabel("bottom", xl, color=theme.C["ink_600"])
        self.plot.setLabel("left", yl, color=theme.C["ink_600"])
        self.plot.setAspectLocked(key in ("section", "propeller"), ratio=1.0)
        self.plot.getPlotItem().getViewBox().setRange(xRange=(float(xs[0]), float(xs[-1])), yRange=(float(ys[0]), float(ys[-1])), padding=0.02)
        self._shown = (np.asarray(xs), np.asarray(ys), A, lab)
        self.hover.setText("Move the mouse over the graph for the value at a point.")

    @staticmethod
    def _levels(A: np.ndarray, col: str, key: str):
        fin = A[np.isfinite(A)]
        if col == "u" and key in ("section", "propeller"):
            return 0.3 if key == "section" else 0.0, 1.1, _cmap("viridis")
        if col == "u":
            a = _nice(max(0.05, float(np.percentile(np.abs(fin - 1.0), 99)) if fin.size else 0.25))
            return 1.0 - a, 1.0 + a, _cmap("RdBu_r")
        if col == "k":
            return 0.0, _nice(float(np.percentile(fin, 99)) if fin.size else 0.01), _cmap("viridis")
        m = _nice(float(np.percentile(np.abs(fin), 97 if col == "wx" else 98)) if fin.size else 1.0)
        return -m, m, _cmap("RdBu_r")

    def _vectors(self, y: np.ndarray, z: np.ndarray, V: np.ndarray, W: np.ndarray) -> None:
        step = max(1, len(y) // 24)
        Y, Z = np.meshgrid(y[::step], z[::step])
        v, w = V[::step, ::step], W[::step, ::step]
        ok = np.isfinite(v) & np.isfinite(w)
        if not ok.any():
            return
        Y, Z, v, w = Y[ok], Z[ok], v[ok], w[ok]
        sp = np.hypot(v, w)
        ref = float(np.percentile(sp, 90)) or 1.0
        L = 0.9 * step * (y[1] - y[0]) / ref                         # the 90th-percentile arrow spans most of a grid step
        ex, ez = Y + v * L, Z + w * L
        ang = np.arctan2(ez - Z, ex - Y)
        hl = 0.3 * np.hypot(ex - Y, ez - Z)
        segs = [np.column_stack([Y, ex]), np.column_stack([Z, ez])]
        hx, hz = [], []
        for s in (+1, -1):                                           # the two strokes of each arrow head
            a = ang + np.pi - s * 0.45
            hx.append(np.column_stack([ex, ex + hl * np.cos(a)]))
            hz.append(np.column_stack([ez, ez + hl * np.sin(a)]))
        xx = np.concatenate([segs[0]] + hx).ravel()
        zz = np.concatenate([segs[1]] + hz).ravel()
        self.vec.setData(xx, zz)
        self.vec.setZValue(4)

    def _hover(self, pos) -> None:
        if self._shown is None or pg is None:
            return
        vb = self.plot.getPlotItem().getViewBox()
        if not vb.sceneBoundingRect().contains(pos):
            return
        p = vb.mapSceneToView(pos)
        xs, ys, A, lab = self._shown
        if not (xs[0] <= p.x() <= xs[-1] and ys[0] <= p.y() <= ys[-1]):
            self.hover.setText("")
            return
        i = int(np.argmin(np.abs(ys - p.y())))
        j = int(np.argmin(np.abs(xs - p.x())))
        val = A[i, j]
        names = {"section": ("y", "z"), "propeller": ("y", "z"), "centre": ("x", "z"), "depth": ("x", "y")}[self.plane.currentData()]
        txt = f"{names[0]} = {xs[j]:+.3f} m, {names[1]} = {ys[i]:+.3f} m: "
        sym = {"u": "u/V", "wx": "ωx L/V", "k": "k/V²", "cp": "C_p"}.get(self.colour.currentData() or "u", "")
        self.hover.setText(txt + (f"{sym} = {val:.3f}" if np.isfinite(val) else "no water here (hull, air or outside)"))

    def values_shown(self) -> Dict[str, object]:
        """What the graph shows now (for the tests)."""
        if self._shown is None:
            return {}
        xs, ys, A, lab = self._shown
        vx = self.vec.getData()[0]
        return {"x": xs, "y": ys, "values": A, "label": lab, "vectors": 0 if vx is None else len(vx) // 6}
