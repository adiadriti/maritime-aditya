"""Chart helpers, series export and live progress / monitor plotting mixin for ``SolvePanel``."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
from qtpy import QtGui, QtWidgets
from qtpy.QtCore import Qt

from .. import theme
from ..widgets import guard_plot, set_pill

try:
    import pyqtgraph as pg

    pg.setConfigOptions(antialias=True, background="w", foreground=theme.C["ink_600"])
except Exception:  # pragma: no cover
    pg = None

STOP_POLICIES = [
    ("none", "run the full iteration count"),
    ("numerical", "stop when numerically converged (residuals)"),
    ("engineering", "stop when the drag coefficient is steady (engineering)"),
    ("either", "stop at the first of the two marks"),
    ("both", "stop when both marks are reached"),
]


def _plot_widget(title_text: str, xlabel: str, ylabel: str, height: int = 240):
    if pg is None:
        return QtWidgets.QLabel("pyqtgraph not installed")
    w = pg.PlotWidget()
    w.setTitle(title_text, color=theme.NAVY, size="11pt", bold=True)
    w.setLabel("bottom", xlabel, color=theme.C["ink_600"])
    w.setLabel("left", ylabel, color=theme.C["ink_600"])
    w.showGrid(x=True, y=True, alpha=0.15)
    w.getPlotItem().getViewBox().setBorder(pg.mkPen(theme.C["ink_300"]))
    w.setMinimumHeight(height)
    w.addLegend(offset=(10, 10), labelTextColor=theme.C["ink_600"], brush=pg.mkBrush(255, 255, 255, 200))
    try:
        act = QtGui.QAction("Export chart data (CSV / JSON)…", w)
        act.triggered.connect(lambda _c=False, ww=w, t=title_text: export_plot_data(ww, ww, t))
        w.getPlotItem().getViewBox().menu.addSeparator()
        w.getPlotItem().getViewBox().menu.addAction(act)
    except Exception:  # pragma: no cover
        pass
    guard_plot(w)
    return w


def plot_series(widget) -> list:
    """(name, x, y) of every curve drawn in a pyqtgraph plot."""
    if pg is None or not hasattr(widget, "getPlotItem"):
        return []
    out = []
    for it in widget.getPlotItem().listDataItems():
        try:
            x, y = it.getOriginalDataset() if hasattr(it, "getOriginalDataset") else it.getData()
        except Exception:
            continue
        if x is None or y is None:
            continue
        name = it.name() or f"series {len(out) + 1}"
        out.append((str(name), np.asarray(x, dtype=float), np.asarray(y, dtype=float)))
    return out


def write_series(path: Path, series: list, title: str = "") -> Path:
    """Write (name, x, y) curves as CSV (columns per curve) or JSON, by the file extension."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        path.write_text(
            json.dumps({"title": title, "series": [{"name": n, "x": x.tolist(), "y": y.tolist()} for n, x, y in series]}, indent=1),
            encoding="utf-8",
        )
        return path
    n = max((len(x) for _, x, _y in series), default=0)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([h for name, _x, _y in series for h in (f"{name}: x", f"{name}: y")])
        for i in range(n):
            row = []
            for _name, x, y in series:
                row += [f"{x[i]:.10g}" if i < len(x) else "", f"{y[i]:.10g}" if i < len(y) else ""]
            w.writerow(row)
    return path


def export_plot_data(widget, parent=None, title: str = "chart") -> Optional[Path]:
    """File dialog + export of the curves of a chart (CSV or JSON)."""
    series = plot_series(widget)
    if not series:
        QtWidgets.QMessageBox.information(parent, "Export chart data", "This chart has no curves to export yet.")
        return None
    stem = "".join(c if c.isalnum() else "_" for c in title).strip("_").lower() or "chart"
    path, flt = QtWidgets.QFileDialog.getSaveFileName(parent, "Export chart data", f"{stem}.csv", "CSV (*.csv);;JSON (*.json)")
    if not path:
        return None
    p = Path(path)
    if "JSON" in flt and p.suffix.lower() != ".json":
        p = p.with_suffix(".json")
    elif "CSV" in flt and p.suffix.lower() not in (".csv", ".json"):
        p = p.with_suffix(".csv")
    return write_series(p, series, title)


def _hms(seconds: float) -> str:
    s = int(max(0.0, seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _failing(eng: dict) -> str:
    """Which steady-drag criterion fails, with its value and limit (the pill and the progress table)."""
    tol = float(eng.get("tolerance_pct", 0.5) or 0.5)
    band, drift, trend = eng.get("band_pct"), eng.get("drift_pct"), eng.get("trend_pct")
    if band is not None and band > tol:
        return f"band {band:.2f} % > {tol:g} %"
    if drift is not None and drift > 0.5 * tol:
        return f"drift {drift:.2f} % > {0.5 * tol:g} %"
    if trend is not None and trend > 0.25 * tol:
        return f"trend {trend:.2f} % > {0.25 * tol:.3g} %"
    return f"within the band, counts from it {eng.get('min_iterations', '?')}"


class SolveMonitorsMixin:
    """Live progress tracking, residual plotting and report-file monitor refresh for ``SolvePanel``."""

    def _on_tick(self) -> None:
        if not self.isVisible():
            self._progress_dirty = True
            return
        self._refresh_progress_table()

    def _on_monitor_timer(self) -> None:
        if not self.isVisible():
            self._monitors_dirty = True
            return
        self.refresh_monitors()

    def update_progress(self, d: dict) -> None:
        """Called for every hullres.progress report of the running pipeline."""
        self._last_progress = dict(d)
        frac = float(d.get("fraction") or 0.0)
        self.prog_bar.setValue(int(round(1000 * min(max(frac, 0.0), 1.0))))
        self.prog_bar.setFormat(f"{100 * frac:.0f} %  ·  {d.get('summary') or ''}"[:170])
        tone = "bad" if d.get("failed") else ("good" if d.get("finished") else "warn")
        set_pill(self.prog_stage, (d.get("stage") or "idle") + (" · failed" if d.get("failed") else (" · finished" if d.get("finished") else "")), tone)
        self._set_conv_pills(d.get("convergence") or {})
        nar = (d.get("convergence") or {}).get("narrative")
        if nar:
            self.conv_text.setText(" ".join(nar))
        it = d.get("iteration")
        res = d.get("residuals") or {}
        if it is not None and res and (not self._res_hist["it"] or it > self._res_hist["it"][-1]):
            self._res_hist["it"].append(int(it))
            names = list(self._res_hist["res"]) + [k for k in res if k not in self._res_hist["res"]]
            for k in names:
                self._res_hist["res"].setdefault(k, [float("nan")] * (len(self._res_hist["it"]) - 1)).append(float(res.get(k, float("nan"))))
        elif it is not None and self._res_hist["it"] and it < self._res_hist["it"][-1]:
            self._res_hist = {"it": [int(it)], "res": {k: [float(v)] for k, v in res.items()}}
        win = self.window()
        if win is not self and win.isVisible() and not self.isVisible():
            self._progress_dirty = True
            return
        if time.time() - self._res_drawn > 1.0:
            self._draw_residuals()
        self._refresh_progress_table()

    def _set_conv_pills(self, conv: dict) -> None:
        num, eng = conv.get("numerical") or {}, conv.get("engineering") or {}
        if num.get("converged"):
            set_pill(self.conv_num, f"numerical ✓ it {num.get('iteration')}", "good")
        elif num.get("residual_max") is not None:
            tgt = float(num.get("target", 1e-3) or 1e-3)
            if num["residual_max"] <= tgt:
                set_pill(self.conv_num, f"numerical below {tgt:.0e}, counts from it {num.get('min_iterations', '?')}", "warn")
            else:
                set_pill(self.conv_num, f"numerical {num['residual_max']:.1e} > {tgt:.0e}", "warn")
        else:
            set_pill(self.conv_num, "numerical: —", "neutral")
        if eng.get("converged"):
            set_pill(self.conv_eng, f"engineering ✓ it {eng.get('iteration')}", "good")
        elif eng.get("band_pct") is not None:
            set_pill(self.conv_eng, "engineering " + _failing(eng), "warn")
        else:
            set_pill(self.conv_eng, "engineering: —", "neutral")

    def _draw_residuals(self) -> None:
        if pg is None or not self._res_hist["it"]:
            return
        self._res_drawn = time.time()
        self.plot_res.clear()
        it = np.asarray(self._res_hist["it"], dtype=float)
        for i, (k, v) in enumerate(self._res_hist["res"].items()):
            y = np.asarray(v, dtype=float)
            if len(y) != len(it):
                continue
            ok = np.isfinite(y) & (y > 0)
            if ok.any():
                self.plot_res.plot(it[ok], y[ok], pen=pg.mkPen(theme.CHART[i % len(theme.CHART)], width=1.5), name=k)

    def _refresh_progress_table(self) -> None:
        d = self._last_progress
        if not d:
            return
        now = time.time()
        rows = [("Stage", f"{d.get('stage') or '—'} ({int(d.get('stage_index') or 0) + 1} of {d.get('stage_count') or '?'})"), ("Task", d.get("task") or "—")]
        if d.get("points"):
            rows.append(("Point", f"{d.get('point')} of {d['points']}" + (f" — {d.get('point_label')}" if d.get("point_label") else "")))
        it, n = d.get("iteration"), d.get("iterations")
        if n:
            rows.append(("Iteration", f"{it if it is not None else 0} of {n}  ({100.0 * (it or 0) / n:.1f} %)"))
        if d.get("run_started"):
            rows.append(("Elapsed (run / stage)", f"{_hms(now - d['run_started'])} / {_hms(now - d['stage_started']) if d.get('stage_started') else '—'}"))
        if d.get("rate_s_per_iter"):
            rows.append(("Seconds per iteration", f"{d['rate_s_per_iter']:.2f}"))
            if it is not None and n:
                remaining = max(0.0, (n - it) * d["rate_s_per_iter"] - (now - (d.get("updated") or now)))
                rows.append(("Estimated time to go", _hms(remaining)))
        if d.get("fluent_time_remaining"):
            rows.append(("Fluent's remaining-time estimate (this block)", str(d["fluent_time_remaining"])))
        if d.get("cells"):
            rows.append(("Cells created", f"{int(d['cells']):,}"))
        res = d.get("residuals") or {}
        num0 = (d.get("convergence") or {}).get("numerical") or {}
        if num0.get("residual_max") is not None:
            rows.append(("Residuals (max)", f"{num0['residual_max']:.2e} ({num0.get('worst_equation')})"))
        elif res:
            worst = max(res, key=lambda k: res[k])
            rows.append(("Residuals (max)", f"{res[worst]:.2e} ({worst})"))
        if res:
            rows.append(("Continuity residual", f"{res.get('continuity', float('nan')):.2e}" if "continuity" in res else "—"))
        mon = d.get("monitors") or {}
        for key, label in (
            ("cd_drag", "C_d (drag coefficient)"),
            ("cf_friction", "C_f (friction coefficient)"),
            ("rt_drag_force", "Drag force [N]"),
            ("yplus_avg", "Hull y+ (average)"),
            ("v_max", "Fastest flow in the domain [m/s]"),
        ):
            for k, v in mon.items():
                if k.startswith(key):
                    rows.append((label, f"{v:.5g}"))
                    break
        conv = d.get("convergence") or {}
        num, eng = conv.get("numerical") or {}, conv.get("engineering") or {}
        if num:
            rows.append(("Numerical mark",
                         f"reached (since iteration {num.get('iteration')})" if num.get("converged")
                         else (f"max residual {num['residual_max']:.2e} ({num.get('worst_equation')}) > {num.get('target', 1e-3):g}"
                               if num.get("residual_max") is not None else "no residuals yet")))
        if eng:
            W = eng.get("window_used") or eng.get("window")
            rows.append(("Engineering mark",
                         f"reached (since iteration {eng.get('iteration')})" if eng.get("converged")
                         else (f"{eng.get('quantity')} over {W} it: {_failing(eng)}" if eng.get("band_pct") is not None
                               else f"waiting for {eng.get('quantity')} samples")))
            if eng.get("band_pct") is not None:
                tol = float(eng.get("tolerance_pct", 0.5) or 0.5)
                parts = [f"band {eng['band_pct']:.2f} % (≤ {tol:g})"]
                if eng.get("drift_pct") is not None:
                    parts.append(f"half-window drift {eng['drift_pct']:.2f} % (≤ {0.5 * tol:g})")
                if eng.get("trend_pct") is not None:
                    parts.append(f"trend {eng['trend_pct']:.2f} % (≤ {0.25 * tol:.3g})")
                rows.append(("Steady-drag criteria", ", ".join(parts)))
            if eng.get("u_i_pct") is not None:
                rows.append(("Iterative uncertainty (± half the range)", f"{eng['u_i_pct']:.2f} %"))
            if eng.get("period"):
                rows.append(("Drag oscillation period", f"about {eng['period']:.0f} iterations" + (f" (the check uses {W})" if W != eng.get("window") else "")))
        if conv.get("stop_on"):
            rows.append(("Stop policy", dict(STOP_POLICIES).get(conv["stop_on"], conv["stop_on"])))
        if d.get("failed"):
            rows.append(("Failed", str(d["failed"])))
        self.prog_table.set_rows(rows)

    def reset_progress(self) -> None:
        self._last_progress = {}
        self._res_hist = {"it": [], "res": {}}
        self._progress_dirty = False
        self._monitors_dirty = False
        self.prog_bar.setValue(0)
        self.prog_bar.setFormat("idle")
        set_pill(self.prog_stage, "idle", "neutral")
        set_pill(self.conv_num, "numerical: —", "neutral")
        set_pill(self.conv_eng, "engineering: —", "neutral")
        self.prog_table.set_rows([])
        if pg is not None:
            self.plot_res.clear()

    def export_monitors(self, fmt: str = "csv") -> Optional[Path]:
        rf = self._latest_report_file()
        if rf is None:
            QtWidgets.QMessageBox.information(self, "Export monitors", "No report file yet: run the solver first.")
            return None
        from hullres.post_pyfluent import parse_report_file

        hist = parse_report_file(rf)
        if not hist:
            return None
        it = hist.get("iteration", np.arange(len(next(iter(hist.values())))))
        series = [(k, np.asarray(it, dtype=float), np.asarray(v, dtype=float)) for k, v in hist.items() if k != "iteration"]
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export monitors", str(rf.parent / f"monitors.{fmt}"), "CSV (*.csv)" if fmt == "csv" else "JSON (*.json)"
        )
        if not path:
            return None
        return write_series(Path(path), series, f"monitors — {rf}")

    def _latest_report_file(self) -> Optional[Path]:
        if self._report_file is None:
            return None
        work = self._report_file.parent.parent
        candidates = [self._report_file, work / "solver" / "selfprop" / "coefficients.out"]
        for sub in ("sweep", "refine", "sequence"):
            d = work / sub
            if d.exists():
                candidates += list(d.glob("*/solver/coefficients.out"))
        candidates = [c for c in candidates if c.exists()]
        return max(candidates, key=lambda c: c.stat().st_mtime) if candidates else None

    def refresh_monitors(self) -> None:
        rf = self._latest_report_file()
        if pg is None or rf is None:
            return
        from hullres.histories import moving_mean
        from hullres.post_pyfluent import report_history

        hist = report_history(rf)
        if not hist:
            return
        it = hist.get("iteration", np.arange(len(next(iter(hist.values())))))
        for p in (self.plot_cd, self.plot_f, self.plot_y):
            p.clear()
        colors = theme.CHART
        win = int(((self.prj.cfg.get("solver") or {}).get("convergence") or {}).get("window", 200) or 200)
        i = 0
        for k, v in hist.items():
            if k == "iteration":
                continue
            kl = k.lower()
            target = self.plot_y if "yplus" in kl else (self.plot_f if "force" in kl else self.plot_cd)
            target.plot(it, v, pen=pg.mkPen(colors[i % len(colors)], width=2), name=k)
            if target is self.plot_cd and (kl.startswith("cd_") or kl.startswith("cf_")):
                ix, mm = moving_mean(v, win)
                if len(mm):
                    target.plot(np.asarray(it)[ix], mm, pen=pg.mkPen(colors[i % len(colors)], width=2.5, style=Qt.DashLine),
                                name=f"{k}, mean of the last {max(2, win)}")
            i += 1
        self.plot_cd.setTitle(f"Drag / friction coefficient — {rf.parent.parent.name}", color=theme.NAVY, size="11pt", bold=True)
