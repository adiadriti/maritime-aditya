"""
convergence.py — the two convergence marks of a solve and the stop policy built on them.

*Numerical convergence*: every scaled residual Fluent prints (continuity, momentum,
turbulence, volume fraction) is below ``residual_target`` (Fluent's own default criterion is
1e-3 for all equations).  A subset of equations can be named; the continuity residual of a
pseudo-transient VOF run often settles well above 1e-3 while the forces are perfectly
steady, which is why the second mark exists.

*Engineering convergence*: the quantity the engineer cares about (the drag coefficient
monitor ``cd_drag`` by default) stays inside a band of ``tolerance_pct`` per cent of its mean
over the last ``window`` iterations, the means of the two halves of that window differ by less
than half the tolerance and the linear trend fitted across the window amounts to less than a
quarter of it (no drift, no steady ramp).  Nothing is declared before ``min_iterations``.

The stop policy ``stop_on`` is ``none`` (run the configured iteration count), ``numerical``,
``engineering``, ``either`` or ``both``.  :class:`ConvergenceMonitor` is fed with the
transcript records while the solver runs (see :mod:`hullres.progress`), decides when to stop,
and the same class assesses a finished run from its report file and transcript for the
reports.  Everything here is plain numpy; no Fluent session is needed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

STOP_POLICIES = ("none", "numerical", "engineering", "either", "both")


@dataclass
class ConvergenceSettings:
    residual_target: float = 1.0e-3
    equations: List[str] = field(default_factory=list)      # empty: every residual Fluent prints
    quantity: str = "cd_drag"                                # report definition (prefix match on the transcript header)
    window: int = 200
    tolerance_pct: float = 0.5
    min_iterations: int = 200
    stop_on: str = "none"

    @classmethod
    def from_config(cls, cfg: dict) -> "ConvergenceSettings":
        c = ((cfg.get("solver") or {}).get("convergence") or {}) if isinstance(cfg, dict) else {}
        s = cls()
        s.residual_target = float(c.get("residual_target", s.residual_target) or s.residual_target)
        eq = c.get("equations") or []
        s.equations = [str(e) for e in eq] if isinstance(eq, (list, tuple)) else [str(eq)]
        s.quantity = str(c.get("quantity", s.quantity) or s.quantity)
        s.window = max(10, int(c.get("window", s.window) or s.window))
        s.tolerance_pct = float(c.get("tolerance_pct", s.tolerance_pct) or s.tolerance_pct)
        s.min_iterations = max(1, int(c.get("min_iterations", s.min_iterations) or s.min_iterations))
        policy = str(c.get("stop_on", s.stop_on) or "none").lower()
        s.stop_on = policy if policy in STOP_POLICIES else "none"
        return s

    def as_dict(self) -> dict:
        return asdict(self)


def dominant_period(y, min_period: int = 4, min_strength: float = 0.3):
    """The dominant period of a series in samples and the height of its autocorrelation peak (0..1), from the
    linearly detrended series; (None, strength) when there is no clear periodic part."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 4 * min_period:
        return None, 0.0
    t = np.arange(n, dtype=float)
    yd = y - np.polyval(np.polyfit(t, y, 1), t)
    if not np.any(np.abs(yd) > 0):
        return None, 0.0
    f = np.fft.rfft(yd, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    if acf[0] <= 0:
        return None, 0.0
    acf = acf / acf[0]
    neg = np.where(acf < 0.0)[0]
    if not len(neg) or neg[0] >= n // 2 - 2:
        return None, 0.0
    lo, hi = int(neg[0]), n // 2
    k = lo + int(np.argmax(acf[lo:hi]))
    strength = float(acf[k])
    if strength < min_strength or k < min_period:
        return None, strength
    kk = float(k)
    if 1 <= k < n - 1:                                  # parabola through the peak
        a, b, c = acf[k - 1], acf[k], acf[k + 1]
        den = a - 2.0 * b + c
        if den < 0:
            kk = k + 0.5 * (a - c) / den
    return kk, strength


def swing(y, min_period: int = 20, skip: float = None):
    """A slow swing of a series that has only a couple of periods in it, where the autocorrelation of
    :func:`dominant_period` is too weak: the upward crossings of its mean, with a hysteresis of a tenth of its standard
    deviation, after the first ``skip`` of the series (the start-up).  Returns (the period in samples or None, the
    indices of the upward crossings in the whole series).  At least two crossings (one whole period), regular to within
    half a period.  The free-surface drag of the first live self-propelled runs swung over 410 to 445 iterations, and
    1 000 iterations held little more than two of them."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 3 * min_period or not np.all(np.isfinite(y)):
        return None, []
    if skip is None:                                     # a third of the series first; less when that leaves under a period
        best = (None, [])
        for sk in (1.0 / 3.0, 0.25, 0.2):
            best = swing(y, min_period, sk)
            if best[0] is not None:
                return best
        return best
    start = int(n * float(skip))
    z = y[start:]
    m, h = float(np.mean(z)), 0.1 * float(np.std(z))
    if h <= 0.0:
        return None, []
    ups, low = [], False
    for i in range(len(z)):
        if z[i] < m - h:
            low = True
        elif z[i] > m + h and low:
            j = i
            while j > 0 and z[j - 1] >= m:                  # back to where it crossed the mean
                j -= 1
            ups.append(start + j)
            low = False
    if len(ups) < 2:
        return None, ups
    d = np.diff(ups).astype(float)
    p = float(np.median(d))
    if p < min_period or (len(d) >= 2 and float(d.max() - d.min()) > 0.5 * p):
        return None, ups
    return p, ups


def _matches(name: str, wanted: str) -> bool:
    n, w = name.lower(), wanted.lower()
    return n == w or n.startswith(w) or w.startswith(n)


class ConvergenceMonitor:
    """Keeps the residual and monitor histories and evaluates the two marks after every record."""

    def __init__(self, settings: Optional[ConvergenceSettings] = None):
        self.s = settings or ConvergenceSettings()
        self.iterations: List[int] = []
        self.residuals: Dict[str, List[float]] = {}
        self.quantity_name: Optional[str] = None
        self.quantity: List[float] = []
        self._num_since: Optional[int] = None       # first iteration of the current converged streak
        self._eng_since: Optional[int] = None
        self.numerical_at: Optional[int] = None     # first iteration at which the mark was ever reached
        self.engineering_at: Optional[int] = None
        self._fresh_from: Optional[int] = None      # the solve went back to this iteration: the residual rule starts again after it
        # False after a start from an interpolated solution (a level of a mesh sequence): Fluent scales each residual by
        # its first iterations, which are then those of a nearly converged field, so "above 1" no longer means "worse
        # than at the start"; the not-a-number and runaway-drag rules still hold
        self.residual_divergence: bool = True
        self.state: Dict[str, Any] = self._evaluate()

    # ---- feeding ---------------------------------------------------------------------------
    def feed(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        """One transcript record (``progress.TranscriptParser.feed``) -> the updated state."""
        it = rec.get("iteration")
        if it is None:
            return self.state
        it = int(it)
        if self.iterations and it == self.iterations[-1]:
            # Fluent prints the last iteration again when the next block of iterations starts: the same
            # record, not a new run.  It replaces the one that is there and the history goes on.
            self.iterations.pop()
            for v in self.residuals.values():
                if v:
                    v.pop()
            if self.quantity:
                self.quantity.pop()
        elif self.iterations and it < self.iterations[-1]:
            # the numbering went back: a re-initialised run (from 1: start again) or a state read back (the iterations
            # from ``it`` on were superseded); either way only what came before ``it`` is still part of this solve
            self._truncate(sum(1 for x in self.iterations if x < it))
        self.iterations.append(it)
        res = rec.get("residuals") or {}
        for k in list(self.residuals) + [k for k in res if k not in self.residuals]:      # keep the transcript order
            self.residuals.setdefault(k, [float("nan")] * (len(self.iterations) - 1)).append(float(res.get(k, float("nan"))))
        mon = rec.get("monitors") or {}
        val = None
        exact = [k for k in mon if k.lower() == self.s.quantity.lower()]
        cands = exact or sorted((k for k in mon if _matches(k, self.s.quantity)), key=len)
        if cands:
            val, self.quantity_name = mon[cands[0]], cands[0]
        self.quantity.append(float(val) if val is not None else float("nan"))
        self.state = self._evaluate()
        return self.state

    def _truncate(self, keep: int) -> None:
        """Keep the first ``keep`` records of the history."""
        self.iterations = self.iterations[:keep]
        self.residuals = {k: v[:keep] for k, v in self.residuals.items()}
        self.quantity = self.quantity[:keep]
        self._num_since = self._eng_since = None
        last = self.iterations[-1] if self.iterations else 0
        if self.numerical_at is not None and self.numerical_at > last:
            self.numerical_at = None
        if self.engineering_at is not None and self.engineering_at > last:
            self.engineering_at = None
        if self._fresh_from is not None and self._fresh_from > last:
            self._fresh_from = None

    def rolled_back(self, to_iteration: int) -> Dict[str, Any]:
        """The solve went back to the saved state of ``to_iteration`` (a retry after a blow-up): the iterations after it
        leave the history, and the residual rule of :meth:`diverged` starts afresh from there, with its start-up grace
        (Fluent may scale the residuals anew once a state is read back).  The drag history goes on unbroken."""
        self._truncate(sum(1 for x in self.iterations if x <= int(to_iteration)))
        self._fresh_from = int(to_iteration)
        self.state = self._evaluate()
        return self.state

    def healthy(self, lookback: int = 100, factor: float = 10.0, floor: float = 1.0) -> bool:
        """Whether the state at the last iteration is a safe one to go back to after a blow-up: not one of the
        conditions of :meth:`diverged` holds on its own (same thresholds) - every residual a number, at or below
        ``floor`` and within ``factor`` times its low of the last ``lookback`` iterations; the monitored quantity a
        number within ``factor`` times its typical size.  A state on the way up to a blow-up is not kept."""
        if len(self.iterations) < 5:
            return False
        for r in self.residuals.values():
            a = np.asarray(r[-lookback:], dtype=float)
            if not a.size or not math.isfinite(a[-1]):
                return False
            if not self.residual_divergence:
                continue
            fin = a[np.isfinite(a)]
            low = float(fin.min()) if fin.size else 0.0
            if a[-1] > floor or (low > 0 and a[-1] > factor * low):
                return False
        q = np.asarray(self.quantity[-lookback:], dtype=float)
        if q.size and np.isfinite(q).any():               # a run without the monitored quantity is judged on its residuals
            if not math.isfinite(q[-1]):
                return False
            ref = float(np.median(np.abs(q[np.isfinite(q)])))
            if ref > 0 and abs(q[-1]) > factor * ref:
                return False
        return True

    def feed_history(self, iterations: Sequence[int], residuals: Dict[str, Sequence[float]], monitors: Dict[str, Sequence[float]]) -> Dict[str, Any]:
        """Replay a finished run (parsed transcript + report file)."""
        for i, it in enumerate(iterations):
            rec = {"iteration": int(it), "residuals": {k: (v[i] if i < len(v) and v[i] is not None else float("nan")) for k, v in residuals.items()},
                   "monitors": {k: (v[i] if i < len(v) and v[i] is not None else float("nan")) for k, v in monitors.items()}}
            self.feed(rec)
        return self.state

    # ---- evaluation ------------------------------------------------------------------------
    def _numerical(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"converged": False, "iteration": None, "target": self.s.residual_target, "residual_max": None, "worst_equation": None, "equations": [],
                               "min_iterations": self.s.min_iterations}
        if not self.iterations:
            return out
        names = [k for k in self.residuals if not self.s.equations or any(_matches(k, e) for e in self.s.equations)]
        out["equations"] = names
        last = {k: self.residuals[k][-1] for k in names if self.residuals[k] and math.isfinite(self.residuals[k][-1])}
        if not last:
            return out
        worst = max(last, key=lambda k: last[k])
        out["residual_max"], out["worst_equation"] = float(last[worst]), worst
        ok = last[worst] <= self.s.residual_target and self.iterations[-1] >= self.s.min_iterations
        out["converged"] = bool(ok)
        return out

    def _engineering(self) -> Dict[str, Any]:
        W = int(self.s.window)
        out: Dict[str, Any] = {"converged": False, "iteration": None, "quantity": self.quantity_name or self.s.quantity, "window": W,
                               "tolerance_pct": self.s.tolerance_pct, "band_pct": None, "drift_pct": None, "trend_pct": None, "mean": None, "samples": 0,
                               "min_iterations": self.s.min_iterations, "window_used": W, "period": None, "u_i_pct": None}
        q = np.asarray(self.quantity, dtype=float)
        q = q[np.isfinite(q)] if q.size else q
        out["samples"] = int(q.size)
        # a drag that oscillates more slowly than half the window would pass and fail the check in turn: the check
        # then looks at two whole periods of the oscillation, whatever the hull, speed or mesh
        if q.size >= max(2 * W, 40):
            per, _strength = dominant_period(q[-min(q.size, max(4 * W, 1000)):])
            if per is not None:
                out["period"] = float(per)
                if 2.0 * per > W and int(math.ceil(2.0 * per)) <= q.size:
                    W = int(math.ceil(2.0 * per))
                    out["window_used"] = W
        if q.size < max(W, 10) or not self.iterations or self.iterations[-1] < self.s.min_iterations:
            if q.size >= 10:
                w = q[-min(W, q.size):]
                m = float(np.mean(w))
                out["mean"] = m
                if m != 0:
                    out["band_pct"] = 100.0 * float(w.max() - w.min()) / abs(m)
            return out
        w = q[-W:]
        m = float(np.mean(w))
        out["mean"] = m
        if m == 0 or not math.isfinite(m):
            return out
        half = W // 2
        band = 100.0 * float(w.max() - w.min()) / abs(m)
        drift = 100.0 * abs(float(np.mean(w[half:])) - float(np.mean(w[:half]))) / abs(m)
        # a steady ramp passes the half-window test whenever it passes the band (the halves differ by
        # exactly half the band), so the fitted linear trend across the window is checked as well
        per_used = out.get("period") if int(out.get("window_used") or 0) > int(self.s.window) else None
        if per_used and int(round(per_used)) >= 2 and W >= int(round(per_used)) + 2:
            # over whole periods a straight line through an oscillation still has a slope that depends on the
            # phase; the one-period moving average keeps a real drift and removes the oscillation
            P = int(round(per_used))
            ma = np.convolve(w, np.ones(P) / P, mode="valid")
            slope = float(np.polyfit(np.arange(len(ma), dtype=float), ma, 1)[0])
        else:
            slope = float(np.polyfit(np.arange(W, dtype=float), w, 1)[0])
        trend = 100.0 * abs(slope) * W / abs(m)
        out["band_pct"], out["drift_pct"], out["trend_pct"] = band, drift, trend
        out["u_i_pct"] = 0.5 * band                    # iterative uncertainty: half the range over the window (ITTC)
        out["converged"] = bool(band <= self.s.tolerance_pct and drift <= 0.5 * self.s.tolerance_pct and trend <= 0.25 * self.s.tolerance_pct)
        return out

    def _evaluate(self) -> Dict[str, Any]:
        num, eng = self._numerical(), self._engineering()
        it = self.iterations[-1] if self.iterations else None
        if num["converged"]:
            self._num_since = self._num_since if self._num_since is not None else it
            self.numerical_at = self.numerical_at if self.numerical_at is not None else it
        else:
            self._num_since = None
        if eng["converged"]:
            self._eng_since = self._eng_since if self._eng_since is not None else it
            self.engineering_at = self.engineering_at if self.engineering_at is not None else it
        else:
            self._eng_since = None
        num["iteration"] = self._num_since
        num["first_reached"] = self.numerical_at
        eng["iteration"] = self._eng_since
        eng["first_reached"] = self.engineering_at
        policy = self.s.stop_on
        stop = {"none": False, "numerical": num["converged"], "engineering": eng["converged"],
                "either": num["converged"] or eng["converged"], "both": num["converged"] and eng["converged"]}.get(policy, False)
        return {"numerical": num, "engineering": eng, "stop_on": policy, "should_stop": bool(stop), "iteration": it,
                "summary": self.describe(num, eng),
                "narrative": narrative(num, eng, policy, bool(stop), it, self.s, self._residual_trend(num.get("worst_equation")))}

    def _residual_trend(self, eq: Optional[str]):
        """(decades per 1000 iterations, iterations used) of a residual over the recent history, or None."""
        if not eq or eq not in self.residuals or len(self.iterations) < 50:
            return None
        n = min(len(self.iterations), max(200, int(self.s.window)))
        it = np.asarray(self.iterations[-n:], dtype=float)
        r = np.asarray(self.residuals[eq][-n:], dtype=float)
        ok = np.isfinite(r) & (r > 0)
        if ok.sum() < 50:
            return None
        slope = float(np.polyfit(it[ok], np.log10(r[ok]), 1)[0])
        return 1000.0 * slope, int(ok.sum())

    def should_stop(self) -> bool:
        return bool(self.state.get("should_stop"))

    def diverged(self, lookback: int = 100, factor: float = 10.0, floor: float = 1.0, persist: int = 5,
                 min_iterations: int = 30) -> Optional[str]:
        """A statement when the solve is diverging, else None.  General rules, no case-specific numbers:

        * a residual or the monitored quantity is not a number;
        * a scaled residual stands above ``floor`` (Fluent scales each residual by its largest value in the first
          iterations, so above 1 is worse than at the start) and more than ``factor`` times its lowest value of the
          last ``lookback`` iterations, for ``persist`` iterations in a row (a jump after a mesh adaption decays
          within a few iterations and does not count);
        * the monitored quantity grows in size at every one of the last ``persist`` iterations and stands at more
          than ``factor`` times its typical size before them (its median magnitude over the last ``lookback``):
          a force that runs away instead of settling.

        Nothing but a not-a-number is judged before ``min_iterations`` (the start-up of a free-surface solve)."""
        if len(self.iterations) < 5:
            return None
        it = self.iterations[-1]
        for k, r in self.residuals.items():
            if r and not math.isfinite(r[-1]) and any(math.isfinite(x) for x in r[:-1]):
                return f"the solve diverged at iteration {it}: the {k} residual is not a number"
        q = self.quantity
        if len(q) > 5 and not math.isfinite(q[-1]) and all(math.isfinite(x) for x in q[-6:-1]):
            return f"the solve diverged at iteration {it}: {quantity_words(self.quantity_name or self.s.quantity).lower()} is not a number"
        if len(self.iterations) < max(min_iterations, persist + 10):
            return None
        # after a state was read back the residuals are judged only from there on, with the same start-up grace
        i0 = sum(1 for x in self.iterations if x <= self._fresh_from) if self._fresh_from is not None else 0
        residual_rule = self.residual_divergence and len(self.iterations) - i0 >= max(min_iterations, persist + 10)
        for k, r in (self.residuals.items() if residual_rule else ()):
            a = np.asarray(r[max(i0, len(r) - (lookback + persist)):], dtype=float)
            if len(a) < persist + 10 or not np.all(np.isfinite(a)):
                continue
            low = float(a[:-persist].min())
            tail = a[-persist:]
            if low > 0 and np.all(tail > floor) and np.all(tail > factor * low):
                return (f"the solve diverged at iteration {it}: the {k} residual rose from {low:.1e} to {float(tail[-1]):.1e} "
                        f"(above 1: worse than at the start) and stayed there for {persist} iterations")
        qa = np.asarray(q[-(lookback + persist + 1):], dtype=float)
        if len(qa) >= persist + 11 and np.all(np.isfinite(qa)):
            ref = float(np.median(np.abs(qa[:-persist])))
            mag = np.abs(qa[-(persist + 1):])
            if ref > 0 and np.all(np.diff(mag) > 0) and np.all(mag[1:] > factor * ref):
                name = quantity_words(self.quantity_name or self.s.quantity)
                return (f"the solve diverged at iteration {it}: {name.lower()} ran away from about {ref:.3g} to {float(qa[-1]):.3g}, "
                        f"growing at every one of the last {persist} iterations")
        return None

    @staticmethod
    def describe(num: Dict[str, Any], eng: Dict[str, Any]) -> str:
        a = ("numerical: converged" + (f" since it. {num['iteration']}" if num.get("iteration") else "")) if num.get("converged") else (
            f"numerical: max residual {num['residual_max']:.2e} ({num['worst_equation']}) vs {num['target']:.0e}" if num.get("residual_max") is not None else "numerical: no residuals yet")
        if eng.get("converged"):
            b = f"engineering: {eng['quantity']} steady within {eng['band_pct']:.2f} % over {eng['window']} it" + (f" since it. {eng['iteration']}" if eng.get("iteration") else "")
        elif eng.get("band_pct") is not None:
            b = f"engineering: {eng['quantity']} band {eng['band_pct']:.2f} % (tol {eng['tolerance_pct']:g} %, window {eng['window']})"
        else:
            b = f"engineering: waiting for {eng.get('quantity')} samples"
        return a + " · " + b


def _pct(x: float) -> str:
    return f"{x:.2f}" if abs(x) < 10 else f"{x:.1f}"


def _about(n: float) -> str:
    """A rough iteration count, to two significant figures."""
    n = float(n)
    if n < 100:
        return f"{int(round(n))}"
    mag = 10 ** (int(math.floor(math.log10(n))) - 1)
    return f"{int(round(n / mag) * mag):,}"


def quantity_words(q: Optional[str]) -> str:
    q = str(q or "")
    for key, words in (("cd_drag", "The drag coefficient"), ("cf_friction", "The friction coefficient"), ("rt_drag_force", "The drag force"),
                       ("cz_vertical", "The vertical-force coefficient"), ("cm_pitch", "The pitch-moment coefficient")):
        if q.lower().startswith(key):
            return words
    return f"The monitored quantity {q}" if q else "The monitored quantity"


def narrative(num: Dict[str, Any], eng: Dict[str, Any], policy: str = "none", stop: bool = False, iteration: Optional[int] = None,
              settings: Optional["ConvergenceSettings"] = None, residual_trend=None) -> List[str]:
    """What the convergence state means, in sentences an engineer can act on: which check holds and since
    when, which does not and why (with the numbers and what the check allows), the residual trend, and what
    the stop policy will do.  ``residual_trend`` = (decades per 1000 iterations, iterations used)."""
    s = settings or ConvergenceSettings()
    out: List[str] = []
    if iteration is None and num.get("residual_max") is None and eng.get("mean") is None:
        return ["No iterations yet."]
    tgt = float(num.get("target") or s.residual_target)
    # ---- the residuals
    if num.get("converged"):
        line = f"All residuals have been below {tgt:g} since iteration {num.get('iteration')}"
        if num.get("first_reached") and num.get("iteration") and num["first_reached"] < num["iteration"]:
            line += f" (they first got there at iteration {num['first_reached']}, rose above it and came back)"
        out.append(line + ".")
    elif num.get("residual_max") is not None:
        rmax, eq = float(num["residual_max"]), num.get("worst_equation") or "?"
        line = f"The largest residual is {eq} at {rmax:.1e}, {rmax / tgt:.1f} times the {tgt:g} target"
        if residual_trend:
            dec, used = residual_trend
            if dec < -0.05:
                line += f"; it is falling ({abs(dec):.2f} decades per 1000 iterations over the last {used})"
                to_go = (math.log10(tgt) - math.log10(rmax)) / (dec / 1000.0) if rmax > 0 else float("nan")
                if 0 < to_go < 1e6:
                    line += f", which would reach the target in about {_about(to_go)} more iterations"
            elif dec > 0.05:
                line += f"; it is rising ({dec:.2f} decades per 1000 iterations over the last {used})"
            else:
                line += (f"; it has levelled off over the last {used} iterations, which is common at a free surface: judge the run by "
                         "the steady-drag check")
        if num.get("first_reached"):
            line += f". All residuals were below the target at iteration {num['first_reached']} but have risen above it since"
        if iteration is not None and iteration < s.min_iterations:
            line += f" (the check counts only from iteration {s.min_iterations})"
        out.append(line + ".")
    # ---- the monitored quantity (the drag)
    name = quantity_words(eng.get("quantity") or s.quantity)
    W, tol = int(eng.get("window_used") or eng.get("window") or s.window), float(eng.get("tolerance_pct") or s.tolerance_pct)
    band, drift, trend, mean = (eng.get(k) for k in ("band_pct", "drift_pct", "trend_pct", "mean"))
    of_mean = f" of its mean {float(mean):.5g}" if mean is not None else ""
    if eng.get("converged"):
        line = f"{name} has been steady since iteration {eng.get('iteration')}: over the last {W} iterations it stays within "
        line += f"{_pct(float(band))} %{of_mean} ({tol:g} % allowed)" if band is not None else f"the {tol:g} % band"
        if trend is not None:
            line += f" and does not drift ({_pct(float(trend))} % trend, {0.25 * tol:.3g} % allowed)"
        out.append(line + ", so the steady-drag check is held.")
    elif band is None or (drift is None and trend is None and iteration is not None and iteration < s.min_iterations):
        n = int(eng.get("samples") or 0)
        if iteration is not None and iteration < s.min_iterations:
            out.append(f"The steady-drag check starts at iteration {s.min_iterations} and looks at the last {W} iterations "
                       f"({n} values of {name[0].lower() + name[1:]} so far).")
        else:
            out.append(f"The steady-drag check needs {W} values; {n} so far.")
    else:
        band = float(band)
        why = []
        if band > tol:
            why.append(f"varies by {_pct(band)} % over the last {W} iterations ({tol:g} % allowed)")
        if drift is not None and float(drift) > 0.5 * tol:
            why.append(f"has moved by {_pct(float(drift))} % between the two halves of that window ({0.5 * tol:g} % allowed)")
        if trend is not None and float(trend) > 0.25 * tol:
            why.append(("is still drifting very slightly" if float(trend) < tol else "is still drifting")
                       + f" ({_pct(float(trend))} % over the last {W} iterations; {0.25 * tol:.3g} % allowed)")
        if not why:                                      # inside the band, the window not yet full or before the minimum count
            why.append(f"is within the band ({_pct(band)} %) but the check counts only from iteration {s.min_iterations} "
                       f"and over a full window of {W} iterations")
        text = why[0] if len(why) == 1 else ", ".join(why[:-1]) + " and " + why[-1]
        line = f"{name} {text}, so the steady-drag check is not yet held"
        if eng.get("first_reached"):
            line += f" (it was held at iteration {eng['first_reached']} and lost again)"
        out.append(line + (f". Its mean over the window is {float(mean):.5g}." if mean is not None else "."))
    if eng.get("period") and int(eng.get("window_used") or 0) > int(eng.get("window") or 0):
        out.append(f"{name} oscillates with a period of about {_about(eng['period'])} iterations, longer than half the "
                   f"{int(eng['window'])}-iteration window, so the check looks at two periods ({int(eng['window_used'])} iterations).")
    if eng.get("u_i_pct") is not None and eng.get("mean") is not None:
        out.append(f"Iterative uncertainty of {name[0].lower() + name[1:]}: about ±{_pct(float(eng['u_i_pct']))} % "
                   f"(half its range over the last {W} iterations).")
    # ---- what the stop policy will do
    pol = str(policy or "none")
    if stop:
        out.append({"numerical": "The residual check holds and the stop policy asks for it: the solve ends at this block.",
                    "engineering": "The steady-drag check holds and the stop policy asks for it: the solve ends at this block.",
                    "either": "One of the two checks holds and the stop policy asks for either: the solve ends at this block.",
                    "both": "Both checks hold and the stop policy asks for both: the solve ends at this block."}.get(pol, "The solve ends at this block."))
    else:
        out.append({"none": "The stop policy is 'none': the solve runs the configured number of iterations whatever the checks say.",
                    "numerical": "The solve stops early once the residual check holds.",
                    "engineering": "The solve stops early once the steady-drag check holds.",
                    "either": "The solve stops early once either check holds.",
                    "both": "The solve stops early once both checks hold."}.get(pol, f"Stop policy: {pol}."))
    return out


def narrative_from_state(cv: Dict[str, Any], settings: Optional["ConvergenceSettings"] = None) -> List[str]:
    """The narrative of a stored convergence block (results of an older post: no histories, no trend)."""
    if not cv:
        return []
    if cv.get("narrative"):
        return list(cv["narrative"])
    return narrative(cv.get("numerical") or {}, cv.get("engineering") or {}, cv.get("stop_on") or "none", bool(cv.get("should_stop")),
                     cv.get("iteration"), settings, None)


def run_outcome(stopped, n_run, n_cfg) -> str:
    """How a solve ended, in words, for the reports."""
    how = {"converged": "stopped by the convergence policy", "save": "stopped by the user (state kept)",
           "discard": "stopped by the user (state discarded)"}.get(str(stopped or ""))
    if how:
        return how
    try:
        if n_run and n_cfg and int(n_run) < int(n_cfg):
            return "a saved state taken before the configured count"
    except (TypeError, ValueError):
        pass
    return "the configured iteration count was run"


def retry_words(results: dict) -> str:
    """'recovered from a blow-up at iteration N: ...' when the solve went back to a healthy state, else ''."""
    rr = (results or {}).get("divergence_retries") or []
    if not rr:
        return ""
    parts = [f"at iteration {int(r['detected_at'])} back to iteration {int(r['restarted_from'])} with the time-scale factor "
             f"{float(r['time_scale_factor']):g}" for r in rr]
    return f"recovered from {len(rr)} blow-up{'s' if len(rr) > 1 else ''} (" + "; ".join(parts) + ")"


def continued_words(results: dict) -> str:
    """'continued from iteration N' when the solve was carried on from a saved state, else ''."""
    cf = (results or {}).get("continued_from") or {}
    if not cf.get("iteration"):
        return ""
    src = "the last autosave" if cf.get("kind") == "autosave" else "its saved state"
    return f"continued from {src} at iteration {int(cf['iteration'])} for {int(cf.get('iterations') or 0)} more iterations"


def history_matches(results: dict, hist: dict, transcript: Optional[str] = None) -> bool:
    """Whether a solver folder's monitor history (the parsed report file) and its newest transcript with
    iterations belong to these post-processed results.  The post stage records what it read
    (``monitor_source``: rows, last values, transcript name); older results are compared by their row
    count and tail means.  Content, not file times: a copied folder keeps its match."""
    results = results or {}
    n_post = results.get("iterations")
    if n_post is None:
        return True                                     # nothing recorded to compare with
    if not hist:
        return False                                    # the report file is gone or empty: a later set-up rewrote it
    n_hist = len(next(iter(hist.values())))
    if n_hist != int(n_post):
        return False
    src = results.get("monitor_source") or {}
    if src:
        for k, v in (src.get("last") or {}).items():
            if k in hist and not math.isclose(float(hist[k][-1]), float(v), rel_tol=1e-9, abs_tol=1e-300):
                return False
        if src.get("transcript") and transcript and transcript != src["transcript"]:
            return False                                # a later Fluent session iterated in this folder
        return True
    n = min(200, n_hist)
    for k, v in (results.get("monitor_tail_mean") or {}).items():
        if k in hist and not math.isclose(float(np.mean(hist[k][-n:])), float(v), rel_tol=1e-9, abs_tol=1e-300):
            return False
    return True


def solver_folder_matches(work, results: dict) -> bool:
    """history_matches for a run folder's solver/ (report file and transcripts)."""
    from pathlib import Path

    from . import progress
    from .post_pyfluent import parse_report_file

    rf = Path(work) / "solver" / "coefficients.out"
    trn = progress.latest_transcript(Path(work) / "solver")
    return history_matches(results, parse_report_file(rf) if rf.exists() else {}, trn.name if trn is not None else None)


def results_stopped(results: dict, manifest: dict, matches: bool = True):
    """How the solve that produced these results ended: what the post stage recorded; for older results
    the solver manifest, only when the solver folder still belongs to them (a discarded solve is never
    post-processed, so its "discard" never describes post results)."""
    cv = (results or {}).get("convergence") or {}
    if "stopped" in cv:
        return cv["stopped"]
    st = (manifest or {}).get("stopped")
    return None if (st == "discard" or not matches) else st


def mark_when(m: dict) -> str:
    """Where a convergence mark stands: held since an iteration, reached once and lost, or never."""
    if m.get("converged"):
        return f"since iteration {m.get('iteration')}"
    if m.get("first_reached"):
        return f"reached at {m['first_reached']}, not held"
    return "\u2014"


def engineering_detail(e: dict) -> str:
    tol = float(e.get("tolerance_pct", 0.5) or 0.5)
    parts = []
    for key, name, lim in (("band_pct", "band", tol), ("drift_pct", "drift", 0.5 * tol), ("trend_pct", "trend", 0.25 * tol)):
        if e.get(key) is not None:
            parts.append(f"{name} {e[key]:.2f} % (limit {lim:.3g} %)")
    return "; " + ", ".join(parts) if parts else ""


def assess_from_files(report_file, transcript_file, settings: ConvergenceSettings, report_names: Sequence[str] = ()) -> Dict[str, Any]:
    """Final assessment of a finished run from ``coefficients.out`` and the Fluent transcript."""
    from . import progress
    from .post_pyfluent import parse_report_file
    from pathlib import Path

    mon = ConvergenceMonitor(settings)
    tr = progress.parse_transcript_file(transcript_file, report_names) if transcript_file else {"iteration": [], "residuals": {}, "monitors": {}}
    hist = parse_report_file(Path(report_file)) if report_file and Path(report_file).exists() else {}
    its = list(tr.get("iteration") or [])
    monitors: Dict[str, Sequence[float]] = dict(tr.get("monitors") or {})
    if hist and "iteration" in hist:
        # the report file is the authoritative monitor history (full names, every iteration)
        rit = [int(round(x)) for x in hist["iteration"]]
        if not its:
            its = rit
        lookup = {it: i for i, it in enumerate(rit)}
        for k, v in hist.items():
            if k == "iteration":
                continue
            monitors[k] = [float(v[lookup[it]]) if it in lookup else float("nan") for it in its]
    mon.feed_history(its, tr.get("residuals") or {}, monitors)
    st = dict(mon.state)
    st["settings"] = settings.as_dict()
    st["iterations_assessed"] = len(its)
    return st
