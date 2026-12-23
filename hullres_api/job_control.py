"""Ownership of long running desktop jobs and their terminal status."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict
from uuid import uuid4

from hullres.progress import StoppedByUser, atomic_write_text


MAX_DISK_JOB_HISTORY = 50


def _infer_stage_for_job(kind: str, metadata: dict[str, Any]) -> str:
    if metadata.get("stage"):
        return str(metadata["stage"])
    k = str(kind or "").lower()
    if k in ("cfd_pipeline",):
        return "selfprop" if metadata.get("mode") == "fluent_cfd" else "cfd"
    if k in ("blade_synthesis", "blade_rans", "blade_import", "blade_rerate", "parametric_optimize"):
        return "propulsor"
    if k in ("run_two_pass_spiral", "selfprop"):
        return "selfprop"
    if k in ("run_queue",):
        return "studies"
    if k in ("auto_synthesize",):
        return "hull"
    return "cfd"


def _infer_result_target(kind: str, stage: str, metadata: dict[str, Any]) -> dict[str, str]:
    rt = metadata.get("result_target")
    if isinstance(rt, dict) and (rt.get("stage") or rt.get("studio")):
        out_rt = {str(k): str(v) for k, v in rt.items() if v is not None}
        st_val = out_rt.get("stage") or out_rt.get("studio") or stage or "cfd"
        out_rt.setdefault("stage", st_val)
        out_rt.setdefault("studio", st_val)
        return out_rt
    k = str(kind or "").lower()
    if k == "blade_rerate":
        return {"stage": "propulsor", "studio": "propulsor", "subject": "propulsor"}
    if k in ("blade_synthesis", "blade_rans", "blade_import"):
        return {"stage": "propulsor", "studio": "propulsor", "subject": "prop_analytics"}
    if k == "parametric_optimize":
        return {"stage": "propulsor", "studio": "propulsor", "subject": "prop_shape"}
    if k == "run_two_pass_spiral" or metadata.get("mode") == "fluent_cfd":
        return {"stage": "selfprop", "studio": "selfprop", "subject": "sp_coupled_cfd"}
    if k == "run_queue":
        return {"stage": "reports", "studio": "reports", "subject": "rep_studies"}
    if k == "auto_synthesize":
        return {"stage": "reports", "studio": "reports", "subject": "rep_dossier"}
    stages_arg = [str(s) for s in (metadata.get("stages") or [])]
    if stages_arg == ["hydro"] or stages_arg == ["mesh"]:
        subj = "refinements" if "mesh" in stages_arg else "waterplane"
        return {"stage": "hull", "studio": "hull", "subject": subj}
    st_def = stage or "cfd"
    return {"stage": st_def, "studio": st_def, "subject": "cfd_results"}


def _json_sanitize_job(val: Any) -> Any:
    if val is None or isinstance(val, (bool, str, int)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, dict):
        return {str(k): _json_sanitize_job(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return [_json_sanitize_job(x) for x in val]
    return str(val)


class PreflightError(ValueError):
    """A requested operation cannot run with the selected inputs or installation."""


class JobFailed(RuntimeError):
    """A blocking Studio operation failed after being accepted."""


class StudioJob(TypedDict, total=False):
    id: str
    kind: str
    title: str
    stage: str
    status: Literal["running", "stopping", "completed", "stopped", "failed"]
    started_at: float
    finished_at: float | None
    ended_at: float | None
    elapsed_s: float
    phase: str
    error: str | None
    stopped: str | None
    stop_mode: str | None
    stages: list[str]
    dry_run: bool
    mode: str
    work_dir: str
    input_snapshot: dict[str, Any]
    result_target: dict[str, str]
    succeeded: int
    failed: int


class JobReceipt(TypedDict):
    started: bool
    job: StudioJob


class JobControl:
    """One active writer per session. Keep terminal states available for reconnects.

    Read access and all decisions about ownership use the StudioSession lock. A
    worker never consults the latest project to determine its own job identity.
    """

    def _init_jobs(self) -> None:
        self.active_job: StudioJob | None = None
        self.last_job: StudioJob | None = None
        self._job_history: OrderedDict[str, StudioJob] = OrderedDict()
        self._stop_mode: str | None = None
        self._terminated = False

    def _capture_job_input_snapshot_unlocked(self) -> dict[str, Any]:
        prj = getattr(self, "prj", None)
        if prj is None:
            return {}
        cfg = getattr(prj, "cfg", None) or {}
        hull_cfg = cfg.get("hull") or {}
        wl_cfg = cfg.get("waterline") or {}
        sp_cfg = cfg.get("speed") or {}
        prop_cfg = cfg.get("propeller") or {}
        bi = getattr(self, "blade_inputs", None) or {}
        snap: dict[str, Any] = {
            "project_name": cfg.get("project_name"),
            "hull_file": hull_cfg.get("file"),
            "scale_ratio": hull_cfg.get("scale_ratio", 1.0),
            "draft": getattr(prj, "draft", None) if hasattr(prj, "draft") else wl_cfg.get("draft"),
            "speed_ms": getattr(prj, "speed_ms", None) if hasattr(prj, "speed_ms") else sp_cfg.get("speed_ms"),
            "propeller_model": prop_cfg.get("model"),
        }
        if bi:
            snap["blade_kind"] = bi.get("kind")
            snap["blade_Z"] = bi.get("Z")
            snap["blade_D_m"] = bi.get("D_m")
        return _json_sanitize_job(snap)

    @staticmethod
    def _history_file_for(work_dir: str | Path) -> Path:
        return Path(work_dir) / "jobs_history.json"

    @staticmethod
    def _read_disk_job_history(work_dir: str | Path) -> list[StudioJob]:
        fp = JobControl._history_file_for(work_dir)
        if not fp.is_file():
            return []
        try:
            raw = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [dict(item) for item in raw if isinstance(item, dict) and item.get("id")][:MAX_DISK_JOB_HISTORY]
        except (OSError, ValueError, TypeError):
            pass
        return []

    @staticmethod
    def _job_summary_record(job: StudioJob) -> StudioJob:
        started = float(job.get("started_at") or time.time())
        finished = job.get("finished_at") if job.get("finished_at") is not None else job.get("ended_at")
        if finished is not None:
            elapsed = round(max(0.0, float(finished) - started), 3)
        elif job.get("elapsed_s") is not None:
            elapsed = float(job["elapsed_s"])
        else:
            elapsed = round(max(0.0, time.time() - started), 3)
        out: StudioJob = {
            "id": str(job.get("id") or ""),
            "kind": str(job.get("kind") or ""),
            "title": str(job.get("title") or ""),
            "stage": str(job.get("stage") or "cfd"),
            "status": job.get("status") or "completed",
            "started_at": started,
            "finished_at": float(finished) if finished is not None else None,
            "ended_at": float(finished) if finished is not None else None,
            "elapsed_s": elapsed,
            "phase": str(job.get("phase") or job.get("status") or "running"),
            "error": job.get("error"),
            "stopped": job.get("stopped"),
            "stop_mode": job.get("stop_mode") or job.get("stopped"),
            "work_dir": str(job.get("work_dir") or ""),
            "input_snapshot": dict(job.get("input_snapshot") or {}),
            "result_target": dict(job.get("result_target") or {}),
        }
        for opt_k in ("stages", "dry_run", "mode", "succeeded", "failed"):
            if opt_k in job and job[opt_k] is not None:
                out[opt_k] = job[opt_k]
        return _json_sanitize_job(out)

    def _persist_job_history_unlocked(self, job: StudioJob) -> None:
        wd_str = str(job.get("work_dir") or self.work_dir())
        if not wd_str:
            return
        try:
            wd_path = Path(wd_str)
            wd_path.mkdir(parents=True, exist_ok=True)
            entries = self._read_disk_job_history(wd_path)
            rec = self._job_summary_record(job)
            rec_id = rec["id"]
            updated = [e for e in entries if e.get("id") != rec_id]
            updated.insert(0, rec)
            updated.sort(key=lambda e: float(e.get("started_at") or 0.0), reverse=True)
            trimmed = updated[:MAX_DISK_JOB_HISTORY]
            atomic_write_text(
                self._history_file_for(wd_path),
                json.dumps(_json_sanitize_job(trimmed), indent=2, allow_nan=False),
            )
        except OSError:
            pass

    def require_idle(self) -> None:
        with self._lock:
            if self.active_job is not None:
                raise RuntimeError(f"Another job is currently running: {self.active_job['title']}")

    def job_status(self, job_id: str) -> StudioJob | None:
        with self._lock:
            job = self._job_history.get(job_id)
            if job:
                return self._job_summary_record(job)
            for item in self._read_disk_job_history(self.work_dir()):
                if item.get("id") == job_id:
                    return self._job_summary_record(item)
            return None

    def job_history_list(self, limit: int = MAX_DISK_JOB_HISTORY) -> list[StudioJob]:
        with self._lock:
            wd_cur = str(self.work_dir())
            by_id: dict[str, StudioJob] = {}
            for item in self._read_disk_job_history(wd_cur):
                if item.get("id"):
                    by_id[str(item["id"])] = self._job_summary_record(item)
            for jid, mem_job in self._job_history.items():
                if not mem_job.get("work_dir") or str(mem_job.get("work_dir")) == wd_cur:
                    by_id[jid] = self._job_summary_record(mem_job)
            ordered = sorted(by_id.values(), key=lambda e: float(e.get("started_at") or 0.0), reverse=True)
            return ordered[: max(1, min(int(limit), MAX_DISK_JOB_HISTORY))]

    def jobs_snapshot(self) -> dict[str, Any]:
        with self._lock:
            history = self.job_history_list()
            active = self._job_summary_record(self.active_job) if self.active_job else None
            last = self._job_summary_record(self.last_job) if self.last_job else (history[0] if history and history[0].get("status") != "running" else None)
            return {
                "active": active,
                "last": last,
                "history": history,
                "stop_requested": self._stop_mode,
            }

    def _begin_job(self, kind: str, title: str, **metadata: Any) -> StudioJob:
        with self._lock:
            self.require_idle()
            self._stop_mode = None
            self._terminated = False
            if hasattr(self, "last_progress"):
                self.last_progress = {}
            stage = _infer_stage_for_job(kind, metadata)
            result_target = _infer_result_target(kind, stage, metadata)
            input_snapshot = metadata.pop("input_snapshot", None)
            if input_snapshot is None:
                input_snapshot = self._capture_job_input_snapshot_unlocked()
            now = time.time()
            job: StudioJob = {
                **metadata,
                "id": uuid4().hex,
                "kind": kind,
                "title": title,
                "stage": stage,
                "work_dir": str(self.work_dir()),
                "started_at": now,
                "finished_at": None,
                "ended_at": None,
                "elapsed_s": 0.0,
                "status": "running",
                "phase": str(metadata.get("phase") or "running"),
                "stop_mode": None,
                "input_snapshot": input_snapshot,
                "result_target": result_target,
            }
            self.active_job = job
            self._job_history[job["id"]] = job
            if len(self._job_history) > 128:
                self._job_history.popitem(last=False)
            self._persist_job_history_unlocked(job)
            self.broadcast({"type": "job_started", "job": self._job_summary_record(job)})
            return job

    def _finish_job(self, job: StudioJob, *, error: str | None = None, stopped: str | None = None) -> None:
        with self._lock:
            if self.active_job is not job:
                return
            if self._terminated:
                stopped = self._stop_mode or "terminate_discard"
                error = None
            now = time.time()
            job["status"] = "failed" if error else "stopped" if stopped else "completed"
            job["ended_at"] = now
            job["finished_at"] = now
            job["elapsed_s"] = round(max(0.0, now - float(job.get("started_at") or now)), 3)
            job["phase"] = "failed" if error else "stopped" if stopped else "completed"
            if error:
                job["error"] = error
                self._append_log_unlocked(f"[{job['kind']}] Failed: {error}")
            if stopped:
                job["stopped"] = stopped
                job["stop_mode"] = self._stop_mode or stopped
                self._append_log_unlocked(f"[{job['kind']}] Stopped ({stopped})")
            self._job_history[job["id"]] = dict(job)
            self._persist_job_history_unlocked(job)
            self.last_job = self._job_summary_record(job)
            if job.get("mode") == "fluent_cfd" and self._spiral_state.get("status") == "running":
                self._spiral_state.update(status=job["status"], error=error, dry_run=job.get("dry_run"))
            self.active_job = None
            self._stop_mode = None
            self._terminated = False
            self._studies_dirty = True
            self._disk_telem_cache = (None, {})
            self._cfd_res_cache = (None, {})
            self.broadcast({
                "type": "job_done", "job": dict(self.last_job), "kind": job["kind"],
                "ok": job["status"] == "completed", "error": error, "stopped": stopped,
            })

    def _run_job(self, job: StudioJob, worker: Callable[[], None], *, sync: bool) -> dict[str, Any]:
        # Capture the receipt before the worker can finish or another job can start.
        receipt: JobReceipt = {"started": True, "job": self._job_summary_record(job)}

        def run() -> None:
            try:
                worker()
            except StoppedByUser as exc:
                self._finish_job(job, stopped=str(exc) or "stage")
            except (Exception, SystemExit) as exc:
                self._finish_job(job, error=str(exc) or type(exc).__name__)
            else:
                self._finish_job(job)

        if sync:
            run()
            if job.get("error"):
                raise JobFailed(job["error"])
            return self.snapshot()
        try:
            threading.Thread(target=run, name=f"studio-{job['kind']}", daemon=True).start()
        except RuntimeError as exc:
            self._finish_job(job, error=str(exc))
            raise
        return receipt
