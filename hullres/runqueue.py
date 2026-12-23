"""
runqueue.py — a list of runs that are carried out one after the other.

Each job is a complete copy of a project configuration with its own output folder, so the
project can be changed (another draught, another speed, another hull) and added again.  The
queue is a JSON file: it survives a restart of the program, and a job that was running when
the program closed is marked as interrupted.  Nothing here starts a run: the GUI (or any
caller) takes ``next_pending()``, runs its stages and reports back with ``finish()``.
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .progress import atomic_write_text

PENDING, RUNNING, DONE, STOPPED, FAILED = "pending", "running", "done", "stopped", "failed"
STATES = (PENDING, RUNNING, DONE, STOPPED, FAILED)
STATE_WORDS = {PENDING: "waiting", RUNNING: "running", DONE: "finished", STOPPED: "stopped", FAILED: "failed"}


def _pid_alive(pid: Any) -> bool:
    """True when an OS process with ``pid`` is currently alive (not exited / zombie)."""
    try:
        p = int(pid)
    except (TypeError, ValueError):
        return False
    if p <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k32.GetExitCodeProcess.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            # PROCESS_QUERY_LIMITED_INFORMATION = 0x1000; STILL_ACTIVE = 259
            h = k32.OpenProcess(0x1000, False, p)
            if not h:
                return ctypes.get_last_error() == 5     # ERROR_ACCESS_DENIED: alive under another account
            try:
                code = wintypes.DWORD(0)
                if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return True
                return int(code.value) == 259
            finally:
                k32.CloseHandle(h)
        except Exception:
            return False
    try:
        os.kill(p, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    stat_file = Path(f"/proc/{p}/stat")
    if stat_file.is_file():
        try:
            raw = stat_file.read_text(encoding="utf-8", errors="replace")
            rp = raw.rfind(")")
            if rp > 0 and raw[rp + 2:rp + 3] == "Z":
                return False
        except OSError:
            pass
    return True

# what a job runs: key -> (stages, the words for the list)
KINDS = {
    "single": (["hydro", "check", "geometry", "mesh", "solve", "post", "report"], "Mesh, solve and report at one speed"),
    "sweep": (["hydro", "check", "geometry", "mesh", "sweep", "report"], "Speed sweep (resistance curve)"),
    "refine": (["hydro", "check", "geometry", "refine", "report"], "Mesh refinement study (coarse, medium, fine)"),
    "sequence": (["hydro", "check", "sequence", "report"], "Mesh sequence, coarse to fine, at one speed"),
}


def safe_name(text: str, limit: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._")
    return (s or "job")[:limit]


def queue_root(work_dir: str | Path) -> Path:
    """Where the jobs of a project write: next to its own output folder, never inside it."""
    w = Path(work_dir)
    return w.parent / f"{w.name}_queue"


class RunQueue:
    def __init__(self, path: Optional[str | Path] = None, *, recover_same_process: bool = True):
        self.recover_same_process = recover_same_process
        self.path = Path(path) if path else None
        self.jobs: List[Dict[str, Any]] = []
        self.load()

    # ---- storage -----------------------------------------------------------------------------
    def load(self) -> None:
        self.jobs = []
        if self.path is None or not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        for j in data.get("jobs") or []:
            if not isinstance(j, dict) or "cfg" not in j or j.get("kind") not in KINDS:
                continue
            if j.get("state") == RUNNING:
                pid = j.get("pid")
                # Studio reconstructs the view while its own worker is active.
                same_owner = str(pid) == str(os.getpid())
                if not pid or (same_owner and self.recover_same_process) or (not same_owner and not _pid_alive(pid)):
                    j["state"], j["summary"] = STOPPED, "interrupted: the program was closed while this job was running"
                    j["pid"] = None
            if j.get("state") not in STATES:
                j["state"] = PENDING
            self.jobs.append(j)

    def save(self) -> None:
        if self.path is None:
            return
        atomic_write_text(self.path, json.dumps({"version": 1, "jobs": self.jobs}, indent=1))

    # ---- editing -----------------------------------------------------------------------------
    def _next_id(self) -> int:
        return 1 + max([int(j["id"]) for j in self.jobs] or [0])

    def add(self, cfg: dict, kind: str = "single", label: str = "", root: Optional[str | Path] = None,
            work_dir: Optional[str | Path] = None) -> Dict[str, Any]:
        """Add a copy of ``cfg`` as a job.  Its output folder is ``work_dir`` when given (a design of a study: a folder
        of its own whatever the queue's numbering), else ``<root>/<nn>_<label>`` (``root``: by default the queue
        folder next to the configuration's own work_dir)."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind of job: {kind}")
        cfg = copy.deepcopy(cfg)
        jid = self._next_id()
        label = str(label).strip() or f"{cfg.get('project_name', 'hull')} {jid}"
        root = Path(root) if root else queue_root(cfg.get("work_dir", "runs/default"))
        work = Path(work_dir) if work_dir else root / f"{jid:02d}_{safe_name(label)}"
        cfg["work_dir"] = str(work)
        if kind == "sweep":
            cfg.setdefault("sweep", {})["enabled"] = True
        if kind == "sequence":
            cfg.setdefault("sequence", {})["enabled"] = True
        job = {"id": jid, "label": label, "kind": kind, "stages": list(KINDS[kind][0]), "work_dir": str(work), "cfg": cfg, "state": PENDING,
               "added": time.time(), "started": None, "ended": None, "summary": "", "error": ""}
        self.jobs.append(job)
        self.save()
        return job

    def get(self, jid: int) -> Optional[Dict[str, Any]]:
        return next((j for j in self.jobs if int(j["id"]) == int(jid)), None)

    def remove(self, jid: int) -> bool:
        j = self.get(jid)
        if j is None or j["state"] == RUNNING:
            return False
        self.jobs.remove(j)
        self.save()
        return True

    def clear(self, finished_only: bool = False) -> int:
        """Remove the jobs that are not running (``finished_only``: only those that ended)."""
        keep = [j for j in self.jobs if j["state"] == RUNNING or (finished_only and j["state"] == PENDING)]
        n = len(self.jobs) - len(keep)
        self.jobs = keep
        self.save()
        return n

    def move(self, jid: int, delta: int) -> bool:
        j = self.get(jid)
        if j is None:
            return False
        i = self.jobs.index(j)
        k = min(max(i + int(delta), 0), len(self.jobs) - 1)
        if k == i:
            return False
        self.jobs.insert(k, self.jobs.pop(i))
        self.save()
        return True

    def requeue(self, jid: int) -> bool:
        """A job that ended (stopped or failed, or finished) waits again."""
        j = self.get(jid)
        if j is None or j["state"] in (RUNNING, PENDING):
            return False
        j.update(state=PENDING, pid=None, started=None, ended=None, summary="", error="")
        self.save()
        return True

    # ---- running -----------------------------------------------------------------------------
    def next_pending(self) -> Optional[Dict[str, Any]]:
        return next((j for j in self.jobs if j["state"] == PENDING), None)

    def running(self) -> Optional[Dict[str, Any]]:
        return next((j for j in self.jobs if j["state"] == RUNNING), None)

    def start(self, jid: int, pid: Optional[int] = None) -> Dict[str, Any]:
        j = self.get(jid)
        j.update(state=RUNNING, pid=int(pid if pid is not None else os.getpid()), started=time.time(), ended=None, summary="", error="")
        self.save()
        return j

    def finish(self, jid: int, state: str = DONE, summary: str = "", error: str = "") -> Dict[str, Any]:
        j = self.get(jid)
        j.update(state=state if state in STATES else FAILED, pid=None, ended=time.time(), summary=str(summary or ""), error=str(error or "")[-2000:])
        self.save()
        return j

    # ---- words -------------------------------------------------------------------------------
    def counts(self) -> Dict[str, int]:
        return {s: sum(1 for j in self.jobs if j["state"] == s) for s in STATES}

    def describe(self) -> str:
        c = self.counts()
        n = len(self.jobs)
        if not n:
            return "the queue is empty"
        bits = [f"{c[DONE]} of {n} finished"]
        for s in (RUNNING, PENDING, STOPPED, FAILED):
            if c[s]:
                bits.append(f"{c[s]} {STATE_WORDS[s]}")
        return ", ".join(bits)


def job_duration(job: Dict[str, Any]) -> Optional[float]:
    if job.get("started") and job.get("ended"):
        return float(job["ended"]) - float(job["started"])
    return None


def summary_from_folder(work: str | Path, kind: str = "single") -> str:
    """What a finished job produced, in a few words, read from its output folder."""
    work = Path(work)

    def load(p: Path):
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    if kind == "sweep":
        sw = load(work / "sweep" / "sweep_results.json") or {}
        rows = sw.get("rows") or []
        if rows:
            v = [float(r.get("V_ms") or r.get("V") or 0.0) for r in rows]
            rt = [float(r.get("R_T_N") or 0.0) for r in rows]
            return f"{len(rows)} speeds, {min(v):.3g} to {max(v):.3g} m/s · R_T {min(rt):.4g} to {max(rt):.4g} N"
        return ""
    if kind == "refine":
        rf = load(work / "refine" / "refinement_results.json") or {}
        g = ((rf.get("gci") or {}).get("C_T") or {})
        if g.get("f_ext") is not None:
            return f"{len(rf.get('levels') or [])} levels · C_T {float(g['f_ext']):.4g} extrapolated, GCI {100 * float(g.get('gci_fine') or 0):.2f} %"
        return f"{len(rf.get('levels') or [])} levels" if rf.get("levels") else ""
    res = load(work / "post" / "resistance_results.json") or {}
    fs = res.get("full_ship") or {}
    if fs.get("C_T") is None:
        return ""
    cv = res.get("convergence") or {}
    marks = ""
    if cv.get("engineering") is not None:
        marks = " · engineering check " + ("reached" if (cv.get("engineering") or {}).get("converged") else "not reached")
    sq = res.get("sequence") or {}
    seq_words = (f" · {sq.get('n_levels')} meshes" + ("" if sq.get("settled") is not False else ", sinkage and trim not settled")) if sq else ""
    return f"C_T {float(fs['C_T']):.4g} · R_T {float(fs.get('R_total') or 0.0):.4g} N · {res.get('iterations') or '?'} iterations{marks}{seq_words}"
