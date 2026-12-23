"""Explicit continuation of a verified Studio resistance checkpoint."""

import copy
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from hullres import recovery
from .job_control import PreflightError


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    job_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    checkpoint_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    iterations: int = Field(ge=1, le=100000)


def create_recovery_router(sess):
    router = APIRouter(prefix="/api/studio/recovery")

    @router.get("")
    def status():
        import run_hull_resistance as pipe

        with sess._lock:
            if sess.active_job:
                return dict(status="running", can_resume=False, message="Wait for the current job to finish.")
            cfg = pipe.resolve_config_paths(copy.deepcopy(sess.prj.to_cfg()), sess.prj.base_dir)
            cfg.setdefault("propeller", {})
            work = Path(cfg.get("work_dir") or sess.prj.base_dir / "runs/default")
        return recovery.inspect(cfg, work)

    @router.post("/resume")
    def resume(request: ResumeRequest):
        try:
            return sess.start_cfd_pipeline(
                ["continue", "post"], iterations=request.iterations, recover_from=request.model_dump()
            )
        except (RuntimeError, recovery.RecoveryError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except PreflightError as exc:
            msg = str(exc)
            return JSONResponse(
                status_code=422,
                content={
                    "detail": msg,
                    "errors": [{
                        "field": "recovery.checkpoint_id",
                        "code": "recovery_preflight_failed",
                        "message": msg,
                        "fix_stage": "cfd",
                        "fix_subject": "cfd_solver_mesh",
                    }],
                },
            )

    return router
