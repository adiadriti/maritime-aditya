"""
histories.py — what the charts derive from a run's histories, in one place for the figures of the post stage, the
interactive report, the deck and the GUI's live charts.

    moving_mean     the mean of the last ``window`` samples at every sample (the line the steady-drag check judges)
    force_shares    the shares of the drag that come from the shear on the wall and from the pressure, at every
                    iteration: the friction coefficient monitor over the drag coefficient monitor (both are made
                    dimensionless with the same density, speed and reference area, see solver_pyfluent.setup_case)
    WallClock       the wall time of a solve at every iteration it printed, kept in ``<solver folder>/wall_time.csv``
    read_wall_time  that file back, with the seconds each iteration took
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

WALL_FILE = "wall_time.csv"
WALL_HEADER = "iteration,wall_time_s"


def column(hist: Dict[str, Any], key: str) -> Optional[str]:
    """The history's column whose name starts with ``key`` (Fluent may add a suffix to a report's name)."""
    return next((c for c in (hist or {}) if c != "iteration" and c.lower().startswith(key.lower())), None)


def moving_mean(y, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """(index of the last sample of each window, the mean over that window). Empty when there are not more samples
    than the window (a line needs a few points)."""
    y = np.asarray(y, dtype=float)
    w = max(2, int(window))
    if len(y) <= w:
        return np.zeros(0, dtype=int), np.zeros(0)
    ok = np.isfinite(y)
    if not ok.all():                                     # a missing sample must not wipe out a whole window
        y = np.where(ok, y, np.nan)
        c = np.convolve(np.nan_to_num(y), np.ones(w), mode="valid")
        n = np.convolve(ok.astype(float), np.ones(w), mode="valid")
        with np.errstate(invalid="ignore", divide="ignore"):
            mm = np.where(n > 0.5 * w, c / np.maximum(n, 1.0), np.nan)
    else:
        mm = np.convolve(y, np.ones(w) / w, mode="valid")
    return np.arange(w - 1, len(y)), mm


def force_shares(hist: Dict[str, Any]) -> Optional[Dict[str, np.ndarray]]:
    """The shear and pressure shares of the drag at every iteration, in per cent: 100 C_F / C_T and the rest.

    An iteration whose drag coefficient is not positive (the first iterations of a start, a blow-up) has no share: a
    share of a drag that pushes the hull forward means nothing.  None when either monitor is missing."""
    cd, cf = column(hist, "cd_drag"), column(hist, "cf_friction")
    if not cd or not cf:
        return None
    it = np.asarray(hist.get("iteration", np.arange(1, len(hist[cd]) + 1)), dtype=float)
    t, f = np.asarray(hist[cd], dtype=float), np.asarray(hist[cf], dtype=float)
    n = min(len(it), len(t), len(f))
    it, t, f = it[:n], t[:n], f[:n]
    ok = np.isfinite(t) & np.isfinite(f) & (t > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        shear = np.where(ok, 100.0 * f / np.where(ok, t, 1.0), np.nan)
    return {"iteration": it, "shear_pct": shear, "pressure_pct": 100.0 - shear}


class WallClock:
    """The wall time at every iteration a solve prints, written to ``<out_dir>/wall_time.csv``.

    A continuation (``before`` > 0) carries on from the time the file already holds, so the column is the time spent
    on the whole solve.  After a retry from a blow-up the iterations it replaced leave the file and are written again
    as they are computed once more; the clock keeps running, so the step at the restart is the time the retry cost."""

    def __init__(self, out_dir, before: int = 0):
        self.path = Path(out_dir) / WALL_FILE
        self.rows: Dict[int, float] = {}
        self.offset = 0.0
        if before:
            old = read_wall_time(self.path.parent)
            if old:
                keep = old["iteration"] <= before
                self.rows = {int(i): float(s) for i, s in zip(old["iteration"][keep], old["wall_time_s"][keep])}
                self.offset = float(max(self.rows.values())) if self.rows else 0.0
        self.t0 = time.time()

    def record(self, iteration: int) -> None:
        self.rows[int(iteration)] = self.offset + (time.time() - self.t0)

    def write(self) -> Optional[Path]:
        if not self.rows:
            return None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(WALL_HEADER + "\n" + "".join(f"{i},{s:.3f}\n" for i, s in sorted(self.rows.items())), encoding="utf-8")
            tmp.replace(self.path)
            return self.path
        except OSError:
            return None


def read_wall_time(solver_dir) -> Optional[Dict[str, np.ndarray]]:
    """``wall_time.csv`` of a solver folder: iteration, wall_time_s, and s_per_iteration (the time between two
    printed iterations over the iterations between them).  None when there is no file or fewer than two rows."""
    p = Path(solver_dir) / WALL_FILE
    try:
        a = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
    except (OSError, ValueError):
        return None
    if a.ndim != 2 or a.shape[1] < 2 or len(a) < 2:
        return None
    a = a[np.argsort(a[:, 0], kind="stable")]
    it, s = a[:, 0], a[:, 1]
    step = np.diff(it)
    with np.errstate(invalid="ignore", divide="ignore"):
        per = np.r_[np.nan, np.where(step > 0, np.diff(s) / np.where(step > 0, step, 1.0), np.nan)]
    return {"iteration": it, "wall_time_s": s, "s_per_iteration": per}


def wall_summary(w: Optional[Dict[str, np.ndarray]]) -> Optional[Dict[str, float]]:
    """The total wall time and the median time per iteration of a solve (for tables and captions)."""
    if not w or len(w.get("iteration", [])) < 2:
        return None
    per = w["s_per_iteration"][np.isfinite(w["s_per_iteration"]) & (w["s_per_iteration"] > 0)]
    return {"total_s": float(w["wall_time_s"][-1]), "iterations": int(w["iteration"][-1] - w["iteration"][0] + 1),
            "median_s_per_iteration": float(np.median(per)) if len(per) else float("nan")}
