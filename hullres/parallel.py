"""
parallel.py — several entries of the run queue at once, each in a process of its own.

A study's designs normally run one after the other in the GUI's own pipeline thread.  With *designs at once* above 1
they run as separate processes of the command-line pipeline instead (``run_hull_resistance.py <config> --stages ...``),
at most ``n`` at a time.  The cores are split between them: each gets ``processor_count // n`` for the solver and for
the mesher.  Each process writes its own folder (``progress.json``, ``run.log``, the run's files); the queue file
records each entry's state as for a run of the GUI.

Every running design takes a Fluent licence (and the HPC licences of its cores).  A design that finds no licence free
fails, and is run again with *Run again what failed*.

    pool = Pool(queue, n=2)
    pool.add([job_id, ...])
    while pool.poll():          # from a timer: starts what may start, records what ended
        ...
    pool.request_stop("save")   # each run stops as the GUI's Stop does (stage | save | discard), by a file in its folder
    pool.stop()                 # ends every process tree (Fluent included); the entries are marked stopped
    kill_trees(pool.terminate())   # the same without waiting: the GUI's Terminate, the kill in a helper thread;
                                   # poll() then records each design as stopped

    python -m hullres.parallel <study folder> --at-once 2     # a study's designs from the command line
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from .progress import assign_to_job_object, atomic_write_text

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "run_hull_resistance.py"
EXIT_STOPPED = 3                                     # run_hull_resistance.py: stopped by the user
_cleanup_lock = threading.Lock()
_cleanup_threads: List[threading.Thread] = []


def split_cores(cfg: dict, n: int) -> Dict[str, int]:
    """The solver's and the mesher's cores of one of ``n`` runs at once: the configuration's count shared out."""
    n = max(1, int(n))
    sol = int(((cfg.get("solver") or {}).get("processor_count")) or 4)
    msh = int(((cfg.get("mesh") or {}).get("processor_count")) or sol)
    return {"solver": max(1, sol // n), "mesh": max(1, msh // n)}


def command(job: Dict[str, Any], cfg_path: Path, python: Optional[str] = None, script: Optional[Path] = None) -> List[str]:
    return [python or sys.executable, str(script or SCRIPT), str(cfg_path), "--stages", ",".join(job["stages"]), "--quiet-progress"]


def _kill_tree(proc: subprocess.Popen) -> None:
    """End a run and everything it started (Fluent's processes).  Escalates SIGTERM -> SIGKILL on POSIX."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
            deadline = time.monotonic() + 2.5
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            if proc.poll() is None:
                try:
                    os.killpg(pgid, getattr(signal, "SIGKILL", signal.SIGTERM))
                except ProcessLookupError:
                    pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def kill_trees(designs: List[Dict[str, Any]]) -> int:
    """End the process trees of the designs :meth:`Pool.terminate` returned (taskkill takes a moment: the GUI calls this
    in a helper thread).  On 17 November, live, this ended two designs' Fluent sessions in 3.5 s with no solver process
    left.  Returns how many were ended."""
    for d in designs:
        _kill_tree(d["proc"])
    return len(designs)


def discard_partial(work: Path, solver_dir: Optional[str | Path], started: Optional[float]) -> str:
    """What Terminate's "delete the files" removes, for a run of the GUI and for a design run at once alike: the files
    the run wrote in its solver folder (newer than its start).  An earlier solve's files in that folder are kept, and
    so is everything when the solve finished before the kill (its final case and data, written by this run, exist).
    The run's state forgets the files removed.  Returns a line for the log ("" when there is no solver folder)."""
    import shutil

    work, d = Path(work), (Path(solver_dir) if solver_dir else None)
    sp = work / "pipeline_state.json"
    try:
        cdf = json.loads(sp.read_text(encoding="utf-8")).get("case_data_final")
        if cdf and d and str(Path(cdf).resolve()).startswith(str(d.resolve())) and Path(cdf).exists() \
                and (started is None or Path(cdf).stat().st_mtime >= started - 1.0):
            return f"the solve finished before the terminate took effect: {cdf} is kept"
    except Exception:
        pass
    if not (d and d.exists() and str(d.resolve()).startswith(str(work.resolve()))):
        return ""
    files = [p for p in d.rglob("*") if p.is_file()]
    newer = [p for p in files if started is None or p.stat().st_mtime >= started - 1.0]
    removed = 0
    for p in newer:
        try:
            p.unlink()
            removed += 1
        except OSError:
            pass
    if removed == len(files):
        shutil.rmtree(d, ignore_errors=True)
    if sp.exists():
        try:
            st = json.loads(sp.read_text(encoding="utf-8"))
            for k in ("case_setup", "case_data_final", "report_file"):
                if str(st.get(k, "")).startswith(str(d)):
                    st.pop(k, None)
            atomic_write_text(sp, json.dumps(st, indent=2))
        except Exception:
            pass
    if not removed:
        return f"no partial solver outputs to remove in {d}"
    return f"partial solver outputs removed: {removed} file(s) in {d}" + (f"; {len(files) - removed} older file(s) kept" if removed < len(files) else "")


def _after_kill(work: Path) -> None:
    """A design whose process was killed (or failed) cannot end what its Fluent sessions left running: look for it from
    here, in a tracked helper thread, and say so in the design's run.log."""
    from . import fluent_mpi

    def note(line: str, w=Path(work)) -> None:
        try:
            with open(w / "run.log", "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass

    t = threading.Thread(target=fluent_mpi.sweep, args=(Path(work),),
                         kwargs={"wait_s": 10.0, "log": note, "include_hung_nodes": True},
                         name="fluent-leftovers", daemon=True)
    with _cleanup_lock:
        _cleanup_threads[:] = [th for th in _cleanup_threads if th.is_alive()]
        _cleanup_threads.append(t)
    t.start()


def wait_cleanup(timeout: float = 35.0) -> None:
    """Wait synchronously for any pending MPI leftover sweeps started by :func:`_after_kill`."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    with _cleanup_lock:
        pending = list(_cleanup_threads)
    for th in pending:
        rem = max(0.0, deadline - time.monotonic())
        if th.is_alive():
            th.join(timeout=rem)
    with _cleanup_lock:
        _cleanup_threads[:] = [th for th in _cleanup_threads if th.is_alive()]


def _tail(path: Path, n: int = 1500) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-n:]
    except OSError:
        return ""


class Pool:
    """Runs the given queue entries, at most ``n`` at a time, each as a process of the command-line pipeline."""

    def __init__(self, queue, n: int = 2, log: Callable[[str], None] = print, python: Optional[str] = None,
                 script: Optional[Path] = None, popen: Callable[..., Any] = subprocess.Popen):
        self.queue, self.n, self.log = queue, max(1, int(n)), log
        self.python, self.script, self.popen = python, script, popen
        self.waiting: List[int] = []
        self.running: Dict[int, Dict[str, Any]] = {}       # job id -> {proc, log file handle, started}
        self.stopped = False

    def add(self, job_ids) -> None:
        for jid in job_ids:
            if jid not in self.waiting and jid not in self.running:
                self.waiting.append(int(jid))

    def _start(self, job: Dict[str, Any]) -> None:
        work = Path(job["work_dir"])
        work.mkdir(parents=True, exist_ok=True)
        cfg = json.loads(json.dumps(job["cfg"], default=str))
        cores = split_cores(cfg, self.n)
        cfg.setdefault("solver", {})["processor_count"] = cores["solver"]
        cfg.setdefault("mesh", {})["processor_count"] = cores["mesh"]
        cfg["work_dir"] = str(work)
        cfg_path = work / "job_config.yaml"
        atomic_write_text(cfg_path, yaml.safe_dump(cfg, sort_keys=False))
        fh = open(work / "run.log", "w", encoding="utf-8", errors="replace")
        kw: Dict[str, Any] = {"cwd": str(ROOT), "stdout": fh, "stderr": subprocess.STDOUT}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kw["start_new_session"] = True
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        proc = self.popen(command(job, cfg_path, self.python, self.script), env=env, **kw)
        if os.name == "nt" and isinstance(proc, subprocess.Popen):
            assign_to_job_object(proc)
        self.queue.start(job["id"])
        self.running[job["id"]] = {"proc": proc, "fh": fh, "started": time.time(), "work": work}
        self.log(f"at once: {job['label']!r} started ({cores['solver']} solver cores; log {work / 'run.log'})")

    def _ended(self, jid: int, code: int) -> None:
        from . import runqueue as rq

        r = self.running.pop(jid)
        try:
            r["fh"].close()
        except Exception:
            pass
        job = self.queue.get(jid)
        if job is None:
            return
        try:                                           # a run stopped with its state kept ends normally: it is still a stop
            kept = bool(json.loads((r["work"] / "pipeline_state.json").read_text(encoding="utf-8")).get("stopped_by_user"))
        except Exception:
            kept = False
        if code not in (0, EXIT_STOPPED):              # killed or failed: its own run could not look for Fluent's leftovers
            _after_kill(r["work"])
        if code == EXIT_STOPPED or (self.stopped and code != 0) or (code == 0 and kept):
            how, err = rq.STOPPED, ""
        elif code == 0:
            how, err = rq.DONE, ""
        else:
            how, err = rq.FAILED, _tail(r["work"] / "run.log")
        summary = rq.summary_from_folder(job["work_dir"], job["kind"])
        if how == rq.STOPPED:
            summary = "stopped by the user" + (f"; kept: {summary}" if summary else "")
        self.queue.finish(jid, how, summary, err)
        self.log(f"at once: {job['label']!r} {rq.STATE_WORDS[how]}" + (f" · {summary}" if summary else "")
                 + (f" (exit code {code}; see {r['work'] / 'run.log'})" if how == rq.FAILED else ""))

    def poll(self) -> bool:
        """Record what ended and start what may start.  True while anything runs or waits."""
        for jid, r in list(self.running.items()):
            code = r["proc"].poll()
            if code is not None:
                self._ended(jid, int(code))
        while not self.stopped and self.waiting and len(self.running) < self.n:
            jid = self.waiting.pop(0)
            job = self.queue.get(jid)
            if job is None or job.get("state") != "pending":
                continue
            try:
                self._start(job)
            except Exception as exc:
                from . import runqueue as rq

                self.queue.finish(jid, rq.FAILED, "", f"could not be started: {exc}")
                self.log(f"at once: {job['label']!r} could not be started ({exc})")
        return bool(self.running or (self.waiting and not self.stopped))

    def request_stop(self, mode: str = "stage") -> int:
        """Ask every running design to stop as the GUI's Stop does: ``stage`` (the stage finishes), ``save`` (the solve
        ends at its next block and its state is kept and reported) or ``discard``.  Nothing more starts.  Returns how
        many were asked."""
        from run_hull_resistance import STOP_FILE

        self.stopped = True
        self.waiting.clear()
        for r in self.running.values():
            try:
                atomic_write_text(r["work"] / STOP_FILE, str(mode))
            except OSError:
                pass
        return len(self.running)

    def terminate(self) -> List[Dict[str, Any]]:
        """Terminate without waiting: nothing more starts and what waits stays waiting in the queue.  Returns the running
        designs ({id, label, proc, work, started, solver_dir}) for :func:`kill_trees`; ``poll`` then records each as
        stopped.  ``solver_dir`` is the design's solver folder while it is in a solve (from its progress.json), for
        :func:`discard_partial`."""
        self.stopped = True
        self.waiting.clear()
        out = []
        for jid, r in list(self.running.items()):
            try:
                st = json.loads((r["work"] / "progress.json").read_text(encoding="utf-8"))
            except Exception:
                st = {}
            in_solve = st.get("stage") in ("solve", "sweep", "refine", "sequence") and bool(st.get("solver_dir"))
            out.append({"id": jid, "label": (self.queue.get(jid) or {}).get("label", jid), "proc": r["proc"], "work": r["work"],
                        "started": r["started"], "solver_dir": st.get("solver_dir") if in_solve else None})
        return out

    def stop(self) -> int:
        """End every running process tree and wait (30 s at most) until each is recorded as stopped; what waits stays
        waiting in the queue.  Returns how many were ended."""
        n = kill_trees(self.terminate())
        t0 = time.time()
        while self.running and time.time() - t0 < 30:
            for jid, r in list(self.running.items()):
                code = r["proc"].poll()
                if code is not None:
                    self._ended(jid, int(code))
            if self.running:
                time.sleep(0.2)
        self.waiting.clear()
        return n

    def progress(self) -> Dict[int, Dict[str, Any]]:
        """What each running design says of itself (its progress.json): percent and summary."""
        out = {}
        for jid, r in self.running.items():
            try:
                st = json.loads((r["work"] / "progress.json").read_text(encoding="utf-8"))
            except Exception:
                st = {}
            out[jid] = {"percent": st.get("percent"), "summary": st.get("summary") or st.get("task") or "", "elapsed_s": time.time() - r["started"]}
        return out

    def describe(self) -> str:
        p = self.progress()
        bits = []
        for jid in self.running:
            job = self.queue.get(jid) or {}
            pc = p.get(jid, {}).get("percent")
            bits.append(f"{job.get('label', jid)}" + (f" {pc:.0f} %" if isinstance(pc, (int, float)) else ""))
        return f"{len(self.running)} running ({', '.join(bits)})" + (f", {len(self.waiting)} waiting" if self.waiting else "")
def main(argv=None) -> int:
    """Run a study's designs that have no result, ``--at-once`` at a time, from the command line."""
    import argparse

    from . import runqueue as rq
    from . import studies as st

    ap = argparse.ArgumentParser(description="Run the designs of a study, several at once (each takes a Fluent licence)")
    ap.add_argument("study_dir")
    ap.add_argument("--at-once", type=int, default=2)
    ap.add_argument("--again", action="store_true", help="also the designs that ended (failed, stopped or done)")
    a = ap.parse_args(argv)
    d = Path(a.study_dir).resolve()
    study = st.load(d)
    queue = rq.RunQueue(d / "queue.json")
    jobs = st.enqueue(d, study, queue, again=a.again)
    pool = Pool(queue, a.at_once)
    pool.add([j["id"] for j in jobs] + [j["id"] for j in queue.jobs if j["state"] == rq.PENDING])
    try:
        while pool.poll():
            time.sleep(5.0)
    except KeyboardInterrupt:
        print("stopping: the running designs end their stage")
        pool.request_stop("stage")
        try:
            while pool.poll():
                time.sleep(2.0)
        except KeyboardInterrupt:
            print("terminating running designs now")
            pool.stop()
    finally:
        if pool.running:
            pool.stop()
        wait_cleanup()
    rows = st.collect(d, study, queue)
    atomic_write_text(d / "study_state.json", json.dumps({"updated": time.time(), "rows": rows}, indent=1, default=str))
    print(st.describe(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
