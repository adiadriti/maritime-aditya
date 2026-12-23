"""
workers.py — run the pipeline stages in a background thread with live log lines and progress.

The GUI never blocks: the stage functions of ``run_hull_resistance`` run in a QThread, their
``print`` output is routed line by line to the console panel, every progress report of
:mod:`hullres.progress` (stage, iteration, residuals, convergence marks, ETA) arrives as the
``progress`` signal, and the ``finished_ok`` signal carries the updated pipeline state (or
``failed`` the error).

Stopping: ``request_stop("stage")`` lets the current stage finish (the old behaviour);
``request_stop("save")`` ends the solve at the next iteration block (Fluent is asked to
interrupt the running block too), writes case+data and goes on to post-processing and the
reports; ``request_stop("discard")`` ends the solve and writes nothing more.
``terminate(keep_files)`` kills the Fluent session at once.
"""

from __future__ import annotations

import contextlib
import io
import sys
import threading
import traceback
from pathlib import Path
from typing import List, Optional

from qtpy.QtCore import QThread, Signal

from hullres import progress
from hullres.progress import StoppedByUser


class _SignalWriter(io.TextIOBase):
    """A text stream that emits complete lines through a Qt signal.

    Writes arrive from any thread: PyFluent prints the Fluent transcript from its streaming
    thread, not from the pipeline thread, so the old "pass other threads through to
    sys.__stdout__" lost the whole solver transcript (and crashed under pythonw, where
    sys.__stdout__ is None).  One buffer per thread is kept under a lock; lines from other
    threads are prefixed so the user can tell Fluent's transcript from the stage messages."""

    def __init__(self, emit, fallback=None):
        super().__init__()
        self._emit = emit
        self._bufs: dict = {}
        self._lock = threading.Lock()
        self._fallback = fallback
        self._thread = threading.get_ident()

    def _prefix(self, tid: int) -> str:
        return "" if tid == self._thread else "[fluent] "

    def write(self, s):  # noqa: D401
        s = str(s)
        if not s:
            return 0
        tid = threading.get_ident()
        with self._lock:
            buf = self._bufs.get(tid, "") + s
            lines = []
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                lines.append(line)
            self._bufs[tid] = buf
        for line in lines:
            self._emit(self._prefix(tid) + line.rstrip("\r"))
        return len(s)

    def flush(self):
        with self._lock:
            pending = [(tid, b) for tid, b in self._bufs.items() if b]
            self._bufs = {}
        for tid, b in pending:
            self._emit(self._prefix(tid) + b)


# kept for older callers
_Stopped = StoppedByUser

STOP_AFTER_STAGE, STOP_SAVE, STOP_DISCARD = "stage", "save", "discard"
TERMINATE_KEEP, TERMINATE_DISCARD = "terminate_keep", "terminate_discard"


class PipelineWorker(QThread):
    line = Signal(str)
    stage_started = Signal(str)
    stage_done = Signal(str)
    progress = Signal(dict)            # hullres.progress state after every report
    stopped = Signal(str)              # the stop / terminate mode, when the user ended the run
    terminated = Signal(int)           # how many Fluent sessions the terminate helper killed
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, cfg: dict, root: Path, stages: List[str], dry_run: bool, iterations: Optional[int] = None, setup_only: bool = False,
                 base: Optional[Path] = None):
        super().__init__()
        self.cfg = cfg
        self.root = Path(root)                     # the code (run_hull_resistance.py)
        self.base = Path(base) if base else self.root   # relative project paths: the project file's folder, as on the command line
        self.stages = stages
        self.dry_run = dry_run
        self.iterations = iterations
        self.setup_only = setup_only
        self._stop: Optional[str] = None
        self._terminated = False
        self._sink = self.progress.emit            # one bound object, so add_sink / remove_sink see the same callable

    # ---- control from the GUI thread ---------------------------------------------------------
    @property
    def stop_mode(self) -> Optional[str]:
        return self._stop

    def request_stop(self, mode: str = STOP_AFTER_STAGE) -> None:
        """'stage': finish the current stage; 'save' / 'discard': stop the solve now."""
        self._stop = mode if mode in progress.STOP_MODES else STOP_AFTER_STAGE
        if self._stop in (STOP_SAVE, STOP_DISCARD):
            # the interrupt is a gRPC call that may wait on the busy solver: never on the GUI thread
            threading.Thread(target=progress.interrupt_sessions, name="fluent-interrupt", daemon=True).start()

    def terminate(self, keep_files: bool = True) -> None:
        """Kill every live Fluent session now (in a helper thread: PyFluent's clean-up script can take
        a while).  The cooperative stop also sees the request, so a solver that survived the kill
        still leaves at the next block (kept or discarded)."""
        self._stop = TERMINATE_KEEP if keep_files else TERMINATE_DISCARD
        self._terminated = True
        progress.request_terminate()              # at once: a session still being launched is killed when it registers
        threading.Thread(target=lambda: self.terminated.emit(progress.terminate_sessions()), name="fluent-terminate", daemon=True).start()

    @property
    def terminating(self) -> bool:
        return self._terminated

    def _should_stop(self) -> Optional[str]:
        """What the pipeline polls: the terminate modes count as a stop of the matching kind."""
        return {TERMINATE_KEEP: STOP_SAVE, TERMINATE_DISCARD: STOP_DISCARD}.get(self._stop, self._stop)

    # ---- the thread -------------------------------------------------------------------------------
    def run(self) -> None:  # noqa: C901
        import time

        state: dict = {}
        writer = _SignalWriter(self.line.emit, sys.__stdout__)
        try:
            sys.path.insert(0, str(self.root))
            import run_hull_resistance as pipe  # noqa: WPS433

            cfg = pipe.resolve_config_paths(dict(self.cfg), self.base)   # relative project paths -> the project file's folder
            work = Path(cfg.get("work_dir", "runs/default"))
            if not work.is_absolute():
                work = self.base / work
            work.mkdir(parents=True, exist_ok=True)
            cfg["work_dir"] = str(work)
            state = pipe.load_state(work)
        except Exception:
            self.failed.emit(traceback.format_exc())
            return

        t = {}

        def on_start(st):
            mode = self._stop
            # after a stop nothing that starts new Ansys work runs; the post-processing and the
            # reports of what finished still do (a kept solve, the finished sweep points)
            if mode and st not in ("post", "report"):
                if str(mode).startswith("terminate"):
                    raise StoppedByUser(mode)
                # the stop took effect between stages: what finished is kept, nothing of st starts, and a
                # "save" or "discard" had nothing to save or discard
                state["stopped_before_stage"] = st
                raise StoppedByUser("stage")
            t[st] = time.time()
            self.stage_started.emit(st)

        def on_done(st):
            self.line.emit(f"[{st}] done in {time.time() - t.get(st, time.time()):.1f} s")
            self.stage_done.emit(st)

        def public(s: dict) -> dict:
            return {k: v for k, v in s.items() if not str(k).startswith("_")}

        progress.add_sink(self._sink)
        try:
            with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                state = pipe.run_stages(cfg, self.stages, dry_run=self.dry_run, iterations=self.iterations, setup_only=self.setup_only,
                                        work=work, state=state, on_stage_start=on_start, on_stage_done=on_done,
                                        should_stop=self._should_stop)
            writer.flush()
            if self._terminated:
                state["stopped_by_user"] = self._stop
            self.finished_ok.emit(public(state))
        except StoppedByUser as exc:
            writer.flush()
            self.line.emit(f"stopped by user ({exc})")
            # what happened, not what was asked: a "save" before the first iteration is a discard
            mode = self._stop if str(self._stop or "").startswith("terminate") else (str(exc) or self._stop)
            state["stopped_by_user"] = mode
            self.stopped.emit(mode)
            self.finished_ok.emit(public(state))
        except (SystemExit, Exception) as exc:
            writer.flush()
            if self._terminated:
                self.line.emit("terminated by user: the Fluent session was killed")
                state["stopped_by_user"] = self._stop or TERMINATE_KEEP
                self.stopped.emit(self._stop or TERMINATE_KEEP)
                self.finished_ok.emit(public(state))
            elif isinstance(exc, SystemExit):
                self.failed.emit(str(exc))
            else:
                self.failed.emit(traceback.format_exc())
        finally:
            progress.remove_sink(self._sink)
