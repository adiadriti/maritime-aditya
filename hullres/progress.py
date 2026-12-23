"""
progress.py — one place where the pipeline says how far it is.

The stages call :func:`report` with whatever they know (the stage, a task name, the
iteration and the iteration count, the sweep point or refinement level, the number of cells
the mesher has created).  The module keeps the latest state, derives the elapsed time, the
rate, the estimated time to go and an overall fraction, writes the state to
``<work_dir>/progress.json`` (at most once a second, atomically) and hands it to every sink
the host registered: the GUI worker turns it into a Qt signal, the command line prints a
compact line now and then.

The Fluent solver transcript is parsed here too.  During ``iterate`` Fluent prints a header
line naming the residual and report columns::

      iter  continuity  x-velocity ...  vf-water   yplus_min ... cd_drag     time/iter

and then one line per iteration::

       948  5.8639e-03  5.1142e-07 ...  7.1114e-06  4.3591e-01 ... 4.8754e-03  3:48:13 2052

(the last two tokens are Fluent's own estimate of the remaining wall time and the number of
iterations left).  :class:`TranscriptParser` recognises both; :func:`attach_transcript`
registers it as a PyFluent transcript callback for the duration of a solve.  Everything is
thread safe: PyFluent delivers the transcript from its streaming thread while the pipeline
thread reports stages, and the GUI reads from its own thread.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

STAGE_TASKS = {"hydro": "hydrostatics", "check": "set-up checks", "geometry": "building the fluid domain", "mesh": "meshing",
               "solve": "solving", "continue": "continuing the solve", "post": "post-processing", "sweep": "speed sweep", "refine": "refinement study", "sequence": "mesh sequence", "report": "writing the reports"}
STOP_MODES = ("stage", "save", "discard")      # stop after the stage | stop now, keep the state | stop now, write nothing

_lock = threading.RLock()
_state: Dict[str, Any] = {}
_sinks: List[Callable[[dict], None]] = []
_file: Optional[Path] = None
_last_write = 0.0
_samples: Deque[Tuple[float, int]] = deque(maxlen=40)       # (time, iteration) for the rate estimate
_sessions: List[Any] = []                                    # live PyFluent / Geometry sessions (for interrupt / terminate)
_terminate_requested = False                                 # a Terminate that arrived while no session was registered
_job_handle: Optional[int] = None                            # singleton Win32 Job Object (KILL_ON_JOB_CLOSE)


class StoppedByUser(Exception):
    """Raised inside the pipeline when the user stopped the run; ``str(exc)`` is the stop mode."""


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8", attempts: int = 8) -> Path:
    """Atomically write ``text`` to ``path`` via a PID+thread-unique ``.tmp`` sibling, with
    backoff retries on ``PermissionError`` (Windows antivirus / synced-folder / concurrent readers)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding=encoding)
    tries = max(1, int(attempts))
    try:
        for attempt in range(tries):
            try:
                os.replace(tmp, p)
                return p
            except PermissionError:
                if attempt + 1 >= tries:
                    raise
                time.sleep(0.025 * (attempt + 1))
    finally:
        try:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return p


# --------------------------------------------------------------------------------------
# Win32 Job Object: ensure child process trees never outlive the parent Python process
# --------------------------------------------------------------------------------------
def _ensure_job_object() -> Optional[int]:
    """Create (once) a Win32 Job Object configured with KILL_ON_JOB_CLOSE | BREAKAWAY_OK."""
    global _job_handle
    if os.name != "nt":
        return None
    with _lock:
        if _job_handle is not None:
            return _job_handle or None
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            k32.SetInformationJobObject.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            job = k32.CreateJobObjectW(None, None)
            if not job:
                _job_handle = 0
                return None
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            # JOB_OBJECT_LIMIT_BREAKAWAY_OK (0x0800) | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000)
            info.BasicLimitInformation.LimitFlags = 0x00000800 | 0x00002000
            if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                k32.CloseHandle(job)
                _job_handle = 0
                return None
            _job_handle = int(job)
            return _job_handle
        except Exception:
            _job_handle = 0
            return None


def assign_to_job_object(pid_or_handle: Any) -> bool:
    """Assign a child process (``subprocess.Popen``, Win32 process handle, or integer PID) to a
    Win32 Job Object with ``KILL_ON_JOB_CLOSE | BREAKAWAY_OK``.  No-op (returns ``False``) on POSIX
    or when assignment is refused by the OS."""
    if os.name != "nt" or pid_or_handle is None:
        return False
    job = _ensure_job_object()
    if not job:
        return False
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        raw_handle = getattr(pid_or_handle, "_handle", None)
        if raw_handle is not None:
            return bool(k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(raw_handle))))
        if isinstance(pid_or_handle, ctypes.c_void_p):
            return bool(pid_or_handle.value and k32.AssignProcessToJobObject(wintypes.HANDLE(job), pid_or_handle))
        val = int(pid_or_handle)
        if val <= 0:
            return False
        # PROCESS_SET_QUOTA (0x0100) | PROCESS_TERMINATE (0x0001)
        proc_h = k32.OpenProcess(0x0100 | 0x0001, False, val)
        if proc_h:
            try:
                return bool(k32.AssignProcessToJobObject(wintypes.HANDLE(job), proc_h))
            finally:
                k32.CloseHandle(proc_h)
        return bool(k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(val)))
    except Exception:
        return False


# --------------------------------------------------------------------------------------
# live Fluent / Geometry sessions: interrupt the iterations or kill them from another thread
# --------------------------------------------------------------------------------------
def _kill_pid_tree(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            r = subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return r.returncode == 0
        os.kill(int(pid), signal.SIGTERM)
        for _ in range(10):
            try:
                os.kill(int(pid), 0)
            except OSError:
                return True
            time.sleep(0.05)
        try:
            os.kill(int(pid), getattr(signal, "SIGKILL", signal.SIGTERM))
        except OSError:
            pass
        return True
    except Exception:
        return False


def _kill_session(session: Any) -> bool:
    """Force-close a PyFluent session or a PyAnsys Geometry ``Modeler`` (and its backend PID)."""
    if session is None:
        return False
    acted = False
    modeler_pid = getattr(getattr(getattr(session, "client", None), "_product_instance", None), "_pid", None)
    if hasattr(session, "force_exit") or hasattr(session, "exit"):
        try:
            session.force_exit()
            acted = True
        except Exception:
            try:
                session.exit(timeout=5)
                acted = True
            except TypeError:
                try:
                    session.exit()
                    acted = True
                except Exception:
                    pass
            except Exception:
                pass
    if hasattr(session, "close") and not acted:
        try:
            session.close()
            acted = True
        except Exception:
            pass
    if modeler_pid:
        try:
            if _kill_pid_tree(int(modeler_pid)):
                acted = True
        except Exception:
            pass
    return acted


def register_session(session) -> None:
    """Remember a PyFluent session (meshing or solver) or PyAnsys Geometry ``Modeler`` so a stop or
    terminate request can reach it.  A session launched after the user already pressed Terminate is
    killed at once."""
    with _lock:
        _purge_sessions()
        kill = _terminate_requested
        if session is not None and not kill and all(s is not session for s in _sessions):
            _sessions.append(session)
    if kill and session is not None:
        _kill_session(session)
        raise StoppedByUser("terminate")


def unregister_session(session) -> None:
    """Remove a closed PyFluent session or Geometry ``Modeler`` from the active session registry."""
    if session is None:
        return
    with _lock:
        _sessions[:] = [s for s in _sessions if s is not session]


def _alive(session) -> bool:
    if session is None:
        return False
    try:
        if getattr(session, "_closed", False) is True or getattr(session, "is_closed", False) is True:
            return False
        if hasattr(session, "_fluent_connection"):
            conn = getattr(session, "_fluent_connection", None)
            if conn is None:
                return False
            if getattr(conn, "_closed", False) is True or getattr(conn, "is_closed", False) is True:
                return False
            if getattr(conn, "_channel", True) is None:
                return False
        if hasattr(session, "client"):
            client = getattr(session, "client", None)
            if client is None:
                return False
            if getattr(client, "_closed", False) is True or getattr(client, "is_closed", False) is True:
                return False
            if getattr(client, "_channel", True) is None:
                return False
        return True
    except Exception:
        return False


def _purge_sessions() -> None:
    _sessions[:] = [s for s in _sessions if _alive(s)]


def sessions() -> List[Any]:
    with _lock:
        _purge_sessions()
        return list(_sessions)


def interrupt_sessions() -> int:
    """Ask every live solver to stop at the end of the current iteration (Fluent 2023 R2+:
    ``solution.run_calculation.interrupt``).  Returns how many sessions accepted the request;
    a solver that does not know the command simply finishes its current iteration block."""
    n = 0
    for s in sessions():
        try:
            s.settings.solution.run_calculation.interrupt(interrupt_at="end of iteration")
            n += 1
        except Exception:
            try:
                s.settings.solution.run_calculation.interrupt()
                n += 1
            except Exception:
                pass
    return n


def request_terminate() -> None:
    """Mark the run as terminated (cheap, safe on the GUI thread): a session that registers from
    now on is killed at once.  :func:`reset` clears the request."""
    global _terminate_requested
    with _lock:
        _terminate_requested = True


def terminate_requested() -> bool:
    with _lock:
        return _terminate_requested


def terminate_sessions() -> int:
    """Kill every live Fluent or Geometry session now (unsaved progress is lost).  Returns the count.
    A session that starts later in the same run (one was being launched) is killed when it
    registers; :func:`reset` clears the request."""
    request_terminate()
    n = 0
    for s in sessions():
        if _kill_session(s):
            n += 1
        unregister_session(s)
    return n


# --------------------------------------------------------------------------------------
# sinks and the state file
# --------------------------------------------------------------------------------------
def add_sink(fn: Callable[[dict], None]) -> None:
    """Call ``fn(state)`` after every report (from whichever thread reported)."""
    with _lock:
        if fn not in _sinks:
            _sinks.append(fn)


def remove_sink(fn: Callable[[dict], None]) -> None:
    with _lock:
        if fn in _sinks:
            _sinks.remove(fn)


def set_file(path: Optional[str | Path]) -> None:
    """Where the state is written (``None`` disables the file)."""
    global _file
    with _lock:
        _file = Path(path) if path else None


def snapshot() -> Dict[str, Any]:
    with _lock:
        return dict(_state)


def reset(stages: Sequence[str] = (), work_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Start a new run: clear the state, remember the stage list and the state file."""
    global _state, _last_write, _terminate_requested
    with _lock:
        _state = {"stages": list(stages), "stage_count": len(stages), "stage_index": 0, "stage": None, "task": None,
                  "run_started": time.time(), "finished": False, "failed": None, "fraction": 0.0}
        _samples.clear()
        _last_write = 0.0
        _terminate_requested = False
    set_file(Path(work_dir) / "progress.json" if work_dir is not None else None)     # None: no file for this run
    return report(force=True)


def _fmt_hms(seconds: Optional[float]) -> str:
    if seconds is None or not (seconds >= 0) or seconds == float("inf"):
        return "—"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _derive(st: Dict[str, Any]) -> None:
    """Fill the derived fields (elapsed, rate, ETA, overall fraction) in place."""
    now = time.time()
    st["updated"] = now
    if st.get("run_started"):
        st["elapsed_s"] = now - st["run_started"]
    if st.get("stage_started"):
        st["stage_elapsed_s"] = now - st["stage_started"]
    it, n = st.get("iteration"), st.get("iterations")
    rate = None
    if len(_samples) >= 2:
        (t0, i0), (t1, i1) = _samples[0], _samples[-1]
        if i1 > i0 and t1 > t0:
            rate = (t1 - t0) / (i1 - i0)
    st["rate_s_per_iter"] = rate
    if it is not None and n and rate:
        st["eta_s"] = max(0.0, (n - it) * rate)
    elif st.get("fluent_time_remaining_s") is not None:
        st["eta_s"] = st["fluent_time_remaining_s"]
    else:
        st["eta_s"] = None
    st["eta"] = _fmt_hms(st.get("eta_s"))
    st["elapsed"] = _fmt_hms(st.get("elapsed_s"))
    # fraction of the whole run: finished stages + the part of the current one that is known
    count = max(int(st.get("stage_count") or 1), 1)
    part = 0.0
    if it is not None and n:
        part = min(max(it / n, 0.0), 1.0)
    pts, pt = st.get("points"), st.get("point")
    if pts and pt:
        part = ((pt - 1) + part) / pts if (it is not None and n) else (pt - 1) / pts
    idx = int(st.get("stage_index") or 0)
    st["stage_fraction"] = part
    st["fraction"] = 1.0 if st.get("finished") else min(max((idx + part) / count, 0.0), 1.0)
    st["percent"] = 100.0 * st["fraction"]
    # one-line summary for status bars and logs
    bits = []
    if st.get("stage"):
        bits.append(str(st["stage"]))
    if st.get("task") and st.get("task") != STAGE_TASKS.get(str(st.get("stage")), None):
        bits.append(str(st["task"]))
    if pts and pt:
        bits.append(f"point {pt}/{pts}" + (f" ({st['point_label']})" if st.get("point_label") else ""))
    if it is not None and n:
        bits.append(f"iteration {it}/{n}")
        if rate:
            bits.append(f"{rate:.2f} s/it")
        if st.get("eta_s") is not None:
            bits.append(f"ETA {st['eta']}")
    if st.get("cells"):
        bits.append(f"{int(st['cells']):,} cells")
    if st.get("failed"):
        bits.append("FAILED")
    elif st.get("finished"):
        bits.append("finished")
    st["summary"] = " · ".join(bits)


def report(force: bool = False, **fields) -> Dict[str, Any]:
    """Merge ``fields`` into the state, derive the rest, notify the sinks and write the file.

    Recognised fields: ``stage``, ``stage_index``, ``task``, ``iteration``, ``iterations``,
    ``iterations_remaining``, ``fluent_time_remaining``, ``residuals`` (dict), ``monitors``
    (dict), ``point``, ``points``, ``point_label``, ``cells``, ``message``, ``finished``,
    ``failed``.  A new ``stage`` resets the stage clock and the per-stage counters; a new
    ``iterations`` total restarts the iteration rate estimate."""
    global _last_write
    with _lock:
        st = _state
        if "stage" in fields and fields["stage"] != st.get("stage"):
            st["stage_started"] = time.time()
            for k in ("iteration", "iterations", "iterations_remaining", "fluent_time_remaining", "fluent_time_remaining_s",
                      "residuals", "monitors", "point", "points", "point_label", "cells", "solver_dir", "convergence"):
                st.pop(k, None)
            _samples.clear()
            st["task"] = STAGE_TASKS.get(str(fields["stage"]), str(fields["stage"]))
            if "stage_index" not in fields and fields["stage"] in (st.get("stages") or []):
                fields["stage_index"] = (st.get("stages") or []).index(fields["stage"])
        if "iterations" in fields and fields["iterations"] != st.get("iterations"):
            _samples.clear()
            st.pop("iteration", None)
        if "point" in fields and fields["point"] != st.get("point"):
            _samples.clear()
            for k in ("iteration", "iterations_remaining", "fluent_time_remaining", "fluent_time_remaining_s", "residuals", "monitors", "solver_dir", "convergence"):
                st.pop(k, None)
        if fields.get("iteration") is not None:
            if _samples and int(fields["iteration"]) < _samples[-1][1]:
                _samples.clear()                     # the solve went back to a saved state: the rate starts again
            _samples.append((time.time(), int(fields["iteration"])))
        if "fluent_time_remaining" in fields:
            st["fluent_time_remaining_s"] = _parse_hms(fields["fluent_time_remaining"])
        st.update({k: v for k, v in fields.items() if k != "force"})
        _derive(st)
        snap = dict(st)
        sinks = list(_sinks)
        now = time.time()
        write = _file is not None and (force or now - _last_write >= 1.0 or snap.get("finished") or snap.get("failed"))
        if write and _write_file(snap):
            _last_write = now
    for fn in sinks:
        try:
            fn(snap)
        except Exception:
            pass
    return snap


def _write_file(snap: Dict[str, Any]) -> bool:
    """Atomic write of progress.json via PID+thread-unique .tmp + PermissionError backoff."""
    path = _file
    if path is None:
        return False
    text = json.dumps(snap, indent=1, default=str)
    try:
        atomic_write_text(path, text, attempts=6)
        return True
    except Exception:
        try:
            path.write_text(text, encoding="utf-8")   # last resort: in place
            return True
        except Exception:
            return False


def _parse_hms(text) -> Optional[float]:
    if text is None:
        return None
    try:
        parts = [int(p) for p in str(text).strip().split(":")]
    except ValueError:
        return None
    if not parts:
        return None
    s = 0
    for p in parts:
        s = s * 60 + p
    return float(s)


# --------------------------------------------------------------------------------------
# the Fluent transcript
# --------------------------------------------------------------------------------------
_RX_HEADER = re.compile(r"^\s*iter\s+(.+?)\s+time/iter\s*$")
# a value in a residual line: 1.2345e-03, or not-a-number / infinity as the C runtime prints them (nan, -nan(ind), inf,
# 1.#QNAN, 1.#INF), so that a solution that has gone to not-a-number still reaches the divergence check
_NUM = r"[-+]?(?:\d+\.\d+e[-+]\d+|nan(?:\(ind\))?|inf(?:inity)?|1\.#(?:QNAN|SNAN|IND|INF)\d*(?:e[-+]\d+)?)"
_RX_ITER = re.compile(r"^\s*(\d+)\s+((?:" + _NUM + r"\s+)+)(\d+:\d{2}:\d{2})\s+(\d+)\s*$", re.IGNORECASE)


def _value(token: str) -> float:
    t = token.lower()
    if "nan" in t or "#ind" in t:
        return float("nan")
    if "inf" in t:
        return float("-inf") if t.startswith("-") else float("inf")
    return float(token)
_RESIDUAL_NAMES = {"continuity", "x-velocity", "y-velocity", "z-velocity", "k", "omega", "epsilon", "energy", "nut", "intermit", "retheta",
                   "x-mom", "y-mom", "z-mom", "pressure", "temperature", "do-intensity", "uds-0", "enthalpy"}


def _is_residual(name: str) -> bool:
    n = name.lower()
    return n in _RESIDUAL_NAMES or n.startswith(("vf-", "mp-", "x-vel", "y-vel", "z-vel", "uds"))


class TranscriptParser:
    """Turn Fluent's residual lines into dicts.  ``feed`` returns the parsed record of an
    iteration line, or ``None`` for every other line."""

    def __init__(self, report_names: Sequence[str] = ()):
        self.report_names = list(report_names)
        self.residual_names: List[str] = []
        self.monitor_names: List[str] = []
        self.header_seen = False

    def _full_name(self, token: str) -> str:
        """Fluent truncates report names to ten characters in the header: map them back
        (an exact name first, then the shortest report name that starts with the token)."""
        if token in self.report_names:
            return token
        cands = sorted((n for n in self.report_names if n.startswith(token)), key=len)
        return cands[0] if cands else token

    def set_header(self, names: Sequence[str]) -> None:
        self.residual_names = [n for n in names if _is_residual(n)]
        self.monitor_names = [self._full_name(n) for n in names if not _is_residual(n)]
        self.header_seen = True

    def feed(self, line: str) -> Optional[Dict[str, Any]]:
        m = _RX_HEADER.match(line)
        if m:
            self.set_header(m.group(1).split())
            return None
        m = _RX_ITER.match(line)
        if not m:
            return None
        it = int(m.group(1))
        try:
            values = [_value(x) for x in m.group(2).split()]
        except ValueError:
            return None
        rec: Dict[str, Any] = {"iteration": it, "fluent_time_remaining": m.group(3), "iterations_remaining": int(m.group(4))}
        if self.residual_names or self.monitor_names:
            n_res = len(self.residual_names)
            if len(values) != n_res + len(self.monitor_names):
                return None                          # a line that does not match the header would shift every column
            rec["residuals"] = dict(zip(self.residual_names, values[:n_res]))
            rec["monitors"] = dict(zip(self.monitor_names, values[n_res:]))
        else:                                        # no header seen: the values are nameless residuals
            rec["residuals"] = {f"r{i}": v for i, v in enumerate(values)}
            rec["monitors"] = {}
        return rec


class _TranscriptHandle:
    def __init__(self, solver, cb_id, parser: TranscriptParser):
        self.solver, self.cb_id, self.parser = solver, cb_id, parser

    def detach(self) -> None:
        if self.cb_id is None:
            return
        try:
            self.solver.transcript.unregister_callback(self.cb_id)
        except Exception:
            pass
        self.cb_id = None


def attach_transcript(solver, iterations: Optional[int] = None, report_names: Sequence[str] = (), on_record=None,
                      offset: int = 0) -> _TranscriptHandle:
    """Parse the solver transcript while it iterates and :func:`report` every iteration.
    Returns a handle whose ``detach()`` unregisters the callback (never raises).  ``offset`` is taken off the iteration
    the progress shows (a speed started from the one before counts its own iterations); ``on_record`` gets Fluent's own."""
    parser = TranscriptParser(report_names)
    if iterations is not None:
        report(iterations=int(iterations), iteration=0)

    def _on_transcript(text: str, *_a, **_k) -> None:
        for line in str(text).splitlines():
            rec = parser.feed(line)
            if rec is None:
                continue
            # Fluent's "iterations remaining" counts the current iterate() call only; with the
            # block-wise solve that is the end of the block, so it serves as the total only when
            # the caller did not know one (a transcript replayed without a configured count)
            if iterations is None and snapshot().get("iterations") is None:
                rec["iterations"] = rec["iteration"] + rec["iterations_remaining"]
            if on_record is not None:
                try:
                    on_record(rec)
                except Exception:
                    pass
            if offset:
                rec = dict(rec, iteration=int(rec["iteration"]) - int(offset))
            report(**rec)

    try:
        cb_id = solver.transcript.register_callback(_on_transcript)
    except Exception:
        cb_id = None
    return _TranscriptHandle(solver, cb_id, parser)


def _transcript_records(p: Path, report_names: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """The records of the last run of consecutive iterations in one transcript file (iterations that a later, lower
    iteration number superseded are dropped: a re-initialised run starts again, a state read back goes on from there)."""
    parser = TranscriptParser(report_names)
    runs: List[List[Dict[str, Any]]] = [[]]
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                rec = parser.feed(line.rstrip("\n"))
                if rec is None:
                    continue
                # the same iteration again (the start of a block) replaces the record; a lower one means a re-initialised
                # run (from 1) or a state read back after a blow-up: the iterations from there on were superseded
                while runs[-1] and rec["iteration"] <= runs[-1][-1]["iteration"]:
                    runs[-1].pop()
                runs[-1].append(rec)
    except OSError:
        return []
    return runs[-1]


def _earlier_records(p: Path, first: int, report_names: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """The iterations before ``first`` of a continued solve: a continuation runs in a new Fluent session, which
    writes its own transcript and goes on counting where the saved state stopped.  The older transcripts of the
    same folder hold the iterations before it."""
    try:
        older = sorted((q for q in p.parent.glob("fluent-*.trn") if q != p and q.stat().st_mtime <= p.stat().st_mtime),
                       key=lambda q: q.stat().st_mtime, reverse=True)
    except OSError:
        return []
    out: List[Dict[str, Any]] = []
    for q in older:
        if first <= 1:
            break
        recs = [r for r in _transcript_records(q, report_names) if r["iteration"] < first]
        if not recs:
            continue                                  # a session that only read the case (post-processing)
        if recs[-1]["iteration"] < first - 1 and out:
            break                                     # a gap: not the same solve
        out = recs + out
        first = recs[0]["iteration"]
    return out


def parse_transcript_file(path: str | Path, report_names: Sequence[str] = (), join_earlier: bool = True) -> Dict[str, Any]:
    """Residual and monitor histories from a saved Fluent transcript (``fluent-*.trn``):
    ``{"iteration": [...], "residuals": {name: [...]}, "monitors": {name: [...]}}``.  Later
    iterate calls restart the numbering at 1 (a re-initialised sweep point), so only the last
    run of consecutive iterations is kept.  A transcript that starts after iteration 1 is a
    continued solve: with ``join_earlier`` the iterations before it are taken from the older
    transcripts of the same folder, so the history is whole."""
    p = Path(path)
    out: Dict[str, Any] = {"iteration": [], "residuals": {}, "monitors": {}}
    if not p.exists():
        return out
    if join_earlier:
        recs = _transcript_records(p, report_names)
        if recs and recs[0]["iteration"] > 1:
            recs = _earlier_records(p, int(recs[0]["iteration"]), report_names) + recs
        return _history_from_records(recs)
    return _history_from_records(_transcript_records(p, report_names))


def _history_from_records(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"iteration": [], "residuals": {}, "monitors": {}}
    if not recs:
        return out
    out["iteration"] = [r["iteration"] for r in recs]
    names_r = sorted({k for r in recs for k in r["residuals"]}, key=lambda k: list(recs[-1]["residuals"]).index(k) if k in recs[-1]["residuals"] else 99)
    names_m = sorted({k for r in recs for k in r["monitors"]}, key=lambda k: list(recs[-1]["monitors"]).index(k) if k in recs[-1]["monitors"] else 99)
    out["residuals"] = {k: [r["residuals"].get(k) for r in recs] for k in names_r}
    out["monitors"] = {k: [r["monitors"].get(k) for r in recs] for k in names_m}
    return out


def latest_transcript(solver_dir: str | Path, with_iterations: bool = True) -> Optional[Path]:
    """The newest ``fluent-*.trn`` in a solver folder (Fluent writes one per session); with
    ``with_iterations`` the newest one that actually holds iteration lines (a later session
    that only read the case for post-processing is skipped)."""
    d = Path(solver_dir)
    if not d.exists():
        return None
    files = sorted(d.glob("fluent-*.trn"), key=lambda q: q.stat().st_mtime, reverse=True)
    if not files:
        return None
    if not with_iterations:
        return files[0]
    for f in files:
        try:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if _RX_HEADER.match(line):
                        return f
        except OSError:
            continue
    return files[0]


def console_sink(every_percent: float = 5.0) -> Callable[[dict], None]:
    """A sink for the command line: one ``[progress]`` line per stage change and every
    ``every_percent`` of a solve (the transcript already shows every iteration)."""
    last = {"stage": None, "pct": -1e9, "point": None}

    def _sink(st: dict) -> None:
        it, n = st.get("iteration"), st.get("iterations")
        pct = 100.0 * it / n if (it is not None and n) else None
        changed = st.get("stage") != last["stage"] or st.get("point") != last["point"]
        due = pct is not None and pct - last["pct"] >= every_percent
        if changed or due or st.get("finished") or st.get("failed"):
            last.update({"stage": st.get("stage"), "point": st.get("point"), "pct": pct if pct is not None else -1e9})
            print(f"[progress] {st.get('percent', 0):5.1f} %  {st.get('summary', '')}  (elapsed {st.get('elapsed', '—')})", flush=True)
    return _sink
