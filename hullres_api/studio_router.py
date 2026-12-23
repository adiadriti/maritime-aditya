"""Desktop additions. Studies run on private snapshots and never write solver results."""

from __future__ import annotations

from .features import VALIDATION_WORKSPACE

import copy
import hashlib
import json
import os
import re
import threading
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field


class Controls(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    blades: int = Field(4, ge=2, le=7)
    screws: int = Field(1, ge=1, le=4)
    pitch: float = Field(1, ge=0.5, le=1.4)
    area: float = Field(0.65, ge=0.3, le=1.05)
    advance: float = Field(0.65, gt=0, le=1.6)
    diameter: float = Field(0.25, gt=0, le=30)
    eta_r: float = Field(1, ge=0.5, le=1.5)
    gamma: float = Field(3.3, ge=1, le=7)
    curve: Literal["series", "project"] = "series"


class GridRequest(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    max_cells:int=Field(3_000_000, ge=50_000, le=500_000_000,strict=True)
    target_pct:float=Field(2.,ge=.1,le=10.)
    auto_extend:bool=Field(True,strict=True)


class GridApplication(GridRequest):
    token:str=Field(pattern=r"^[0-9a-f]{64}$")


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    kind: Literal["resistance", "form", "design", "rating", "coupling", "waves"]
    method: Literal["factorial", "lhs", "sobol", "adaptive", "sensitivity", "morris"]
    budget: int = Field(16, ge=8, le=128)
    seed: int = Field(42, ge=0, le=2147483646)
    lower: tuple[float, float]
    upper: tuple[float, float]
    settings: Controls = Field(default_factory=Controls)
    secondary_min: float | None = None
    secondary_max: float | None = None


def compute(sess, q):
    low, high = np.array(q.lower), np.array(q.upper)
    limits = {
        "resistance": ((0.001, 0.0001), (150.0, 100.0)),
        "form": ((0.8, 0.8), (1.2, 1.2)),
        "design": ((0.5, 0.3), (1.4, 1.05)),
        "rating": ((0.0, 0.01), (150.0, 100000.0)),
        "coupling": ((-0.5, -0.5), (0.9, 0.9)),
        "waves": ((0.001, 0.1), (100.0, 100.0)),
    }
    lo, hi = limits[q.kind]
    if not (np.all(low < high) and np.all(low >= lo) and np.all(high <= hi)):
        raise ValueError(f"Each lower bound must be below its upper bound within {lo} to {hi}.")
    if q.kind in ("resistance", "form") and q.budget > 32:
        raise ValueError("Geometry studies have a 32-point limit.")
    with sess._lock:
        p = sess.prj
        cfg = copy.deepcopy(p.cfg)
        curve = None
        if q.kind in ("coupling", "rating") and q.settings.curve == "project":
            from hullres.propeller import curve_from_cfg

            curve = curve_from_cfg(cfg, p.base_dir)
        need = q.kind in ("resistance", "form", "coupling")
        if need and (p.full is None or p.hyd is None):
            raise ValueError("Import a hull and resolve hydrostatic errors first.")
        mesh = p.full.copy() if need else None
        params = dict(rho=p.rho, mu=p.mu, g=p.g, speed=p.speed_ms, draft=p.draft if need else 0.0)
        if q.kind in ("form", "coupling") and params["speed"] <= 0:
            raise ValueError("Set a positive operating speed first.")
        work = sess.work_dir()
        project = p.project_name
    fingerprint = hashlib.sha256(json.dumps([cfg, params], sort_keys=True, default=str).encode())
    if mesh is not None:
        fingerprint.update(mesh.vertices.tobytes())
        fingerprint.update(mesh.faces.tobytes())
    if curve is not None:
        for values in (curve.J, curve.KT, curve.KQ):
            fingerprint.update(values.tobytes())
    from hullres.exploration import STUDIES, evaluator, run_experiment

    observe = evaluator(q.kind, mesh, cfg, **params, settings=q.settings, fixed_curve=curve)
    report = run_experiment(q.kind, q.method, q.budget, q.seed, low, high, observe,
                            secondary_min=q.secondary_min, secondary_max=q.secondary_max)
    rows_r = report.get("rows") or []
    n_total = len(rows_r)
    n_rejected = sum(1 for r in rows_r if r.get("y") is None)
    n_review = sum(1 for r in rows_r if r.get("y") is not None and bool(r.get("warnings")))
    n_outside = sum(1 for r in rows_r if r.get("y") is not None and not r.get("warnings") and not r.get("eligible"))
    n_eligible = sum(1 for r in rows_r if bool(r.get("eligible")))
    report.update(
        request=q.model_dump(),
        schema=1,
        axes=STUDIES[q.kind],
        project=project,
        inputs=params,
        fingerprint=fingerprint.hexdigest(),
        created=datetime.now(timezone.utc).isoformat(),
        curve=str(curve.source) if curve is not None else None,
        fidelity="Screening calculation only. No CFD or regulatory approval.",
        counts={
            "total": n_total,
            "eligible": n_eligible,
            "review": n_review,
            "outside_limits": n_outside,
            "rejected": n_rejected,
            "excluded": n_rejected + n_review,
        },
    )
    data = json.dumps(report, allow_nan=False, default=lambda x: x.item(), indent=2)
    path = work / "explorer"
    path.mkdir(parents=True, exist_ok=True)
    name = f"{q.kind}-{hashlib.sha256(data.encode()).hexdigest()}.json"
    temp = path / (uuid4().hex + ".tmp")
    temp.write_text(data, encoding="utf-8")
    os.replace(temp, path / name)
    return dict(json.loads(data), path=str(path / name), study_id=name)


def _archive(folder, name):
    if not re.fullmatch(r"[a-z]+-[0-9a-f]{64}\.json", name):
        raise ValueError("Invalid study identifier")
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2_000_000:
        raise ValueError("Study file is unavailable")
    data = path.read_text(encoding="utf-8")
    saved = json.loads(data)
    spec = Experiment.model_validate(saved["request"])
    if saved["schema"] != 1 or name != f"{spec.kind}-{hashlib.sha256(data.encode()).hexdigest()}.json":
        raise ValueError("Study content or schema has changed")
    return dict(saved, path=str(path), study_id=name)


def create_studio_router(sess):
    routes = APIRouter(prefix="/api/studio")
    lock = threading.Lock()

    @routes.get("/studies")
    def studies():
        folder = sess.work_dir() / "explorer"
        entries = []
        for file in folder.glob("*.json"):
            try:
                data = _archive(folder, file.name)
                entries.append(
                    dict(
                        id=file.name,
                        created=data["created"],
                        kind=data["request"]["kind"],
                        method=data["request"]["method"],
                        points=len(data["rows"]),
                    )
                )
            except (ValueError, TypeError, OSError, KeyError):
                continue
        return sorted(entries, key=lambda r: r["created"], reverse=True)[:50]

    @routes.get("/studies/{name}")
    def saved(name: str):
        try:
            return _archive(sess.work_dir() / "explorer", name)
        except (ValueError, TypeError, OSError, KeyError) as exc:
            raise HTTPException(404, "Study missing or modified.") from exc

    @routes.get("/studies/{name}/prediction")
    def prediction(name: str, a: float, b: float):
        try:
            if not np.isfinite([a, b]).all():
                raise ValueError("Enter two finite values")
            from hullres.exploration import interpolate

            return interpolate(saved(name), a, b)
        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            raise HTTPException(422, str(exc)) from exc

    def grid(request,apply):
        from hullres.adaptive_grid import project_plan
        try:
            return project_plan(sess,request,apply=apply)
        except (ValueError,ArithmeticError,KeyError) as exc:
            raise HTTPException(422,str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409,str(exc)) from exc

    @routes.post("/refinement/plan")
    def plan(request:GridRequest):
        return grid(request,False)

    @routes.post("/refinement/apply")
    def apply_plan(request:GridApplication):
        return grid(request,True)

    if VALIDATION_WORKSPACE:
        @routes.get("/qualification")
        def qualification():
            from hullres.qualification import assess
            return assess(sess.root)

        @routes.get("/validation")
        def validation():
            from hullres.validation_suite import validation_results

            return validation_results(sess.root)

    @routes.post("/resistance")
    def resistance():
        from dataclasses import asdict

        from hullres import naval_arch as na

        with sess._lock:
            p = sess.prj
            errors = []
            if p.full is None:
                errors.append({
                    "field": "hull.file",
                    "code": "missing_hull",
                    "message": "Import a hull geometry (STEP/IGES/STL) before estimating resistance.",
                    "fix_stage": "hull",
                    "fix_subject": "hull_surface",
                })
            elif p.hyd is None:
                errors.append({
                    "field": "waterline.draft",
                    "code": "invalid_hydrostatics",
                    "message": str(getattr(p, "hyd_error", None) or "Resolve hydrostatic waterline errors before estimating resistance."),
                    "fix_stage": "hull",
                    "fix_subject": "waterplane",
                })
            if p.speed_ms <= 0:
                errors.append({
                    "field": "speed.value",
                    "code": "non_positive_speed",
                    "message": "Set a positive operating speed (> 0 m/s) to run the empirical resistance estimate.",
                    "fix_stage": "cfd",
                    "fix_subject": "cfd_speed_waves",
                })
            if errors:
                return JSONResponse(
                    status_code=422,
                    content={
                        "detail": "; ".join(e["message"] for e in errors),
                        "errors": errors,
                    },
                )
            try:
                h, cfg = asdict(p.hyd), copy.deepcopy(p.cfg)
                feature = p.features()
                hc = cfg.get("holtrop") or {}
                inp = na.holtrop_input(h, feature, hc, p.rho, p.mu, p.g)
                points, warnings = [], set()
                for v in np.linspace(0.5, 1.5, 21) * p.speed_ms:
                    r = na.empirical_resistance(
                        inp,
                        float(v),
                        hyd=h,
                        feats=feature,
                        cfg=cfg,
                        include_correlation_allowance=bool(hc.get("include_correlation_allowance", True)),
                    )
                    if not np.isfinite([r.R_T, r.P_E, r.fn]).all() or r.R_T <= 0:
                        raise ValueError("Invalid empirical resistance at this operating point.")
                    limits = [
                        k[6:].replace("_", " ") + " outside regression range"
                        for k, ok in r.notes.items()
                        if k.startswith("valid_") and not ok
                    ]
                    if r.notes.get("warning"):
                        limits.append(str(r.notes["warning"]))
                    method = str(r.notes.get("regime") or "displacement_holtrop")
                    points.append(
                        dict(
                            speed=float(v),
                            force=float(r.R_T),
                            power=float(r.P_E),
                            fn=float(r.fn),
                            model=method,
                            warnings=limits,
                        )
                    )
                    if len(points) == 11:
                        warnings.update(limits)
                fingerprint = hashlib.sha256(json.dumps([h, cfg], default=str, sort_keys=True).encode())
                fingerprint.update(p.full.vertices.tobytes())
                fingerprint.update(p.full.faces.tobytes())
                return dict(
                    points=points,
                    point=points[10],
                    method="Empirical",
                    warnings=sorted(warnings),
                    draft=p.draft,
                    trim=p.trim_deg,
                    hull=p.hull.path.name if getattr(p.hull, "path", None) else p.project_name,
                    rho=p.rho,
                    time=datetime.now(timezone.utc).isoformat(),
                    id=fingerprint.hexdigest(),
                )
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                msg = str(exc)
                return JSONResponse(
                    status_code=422,
                    content={
                        "detail": msg,
                        "errors": [{
                            "field": "speed.value",
                            "code": "empirical_resistance_error",
                            "message": msg,
                            "fix_stage": "cfd",
                            "fix_subject": "cfd_speed_waves",
                        }],
                    },
                )

    @routes.post("/explore")
    def explore(request: Experiment):
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "Another experiment is already running.")
        try:
            return compute(sess, request)
        except (ValueError, ArithmeticError, OSError, RuntimeError) as exc:
            msg = str(exc)
            low_m = msg.lower()
            if "hull" in low_m or "hydrostatic" in low_m:
                err_item = {
                    "field": "hull.file",
                    "code": "missing_hull",
                    "message": msg,
                    "fix_stage": "hull",
                    "fix_subject": "hull_surface",
                }
            elif "speed" in low_m:
                err_item = {
                    "field": "speed.value",
                    "code": "non_positive_speed",
                    "message": msg,
                    "fix_stage": "cfd",
                    "fix_subject": "cfd_speed_waves",
                }
            elif "budget" in low_m or "limit" in low_m and "32-point" in low_m:
                err_item = {
                    "field": "budget",
                    "code": "budget_exceeded",
                    "message": msg,
                    "fix_stage": "studies",
                }
            elif "bound" in low_m:
                err_item = {
                    "field": "bounds",
                    "code": "invalid_bounds",
                    "message": msg,
                    "fix_stage": "studies",
                }
            else:
                err_item = {
                    "field": "study",
                    "code": "explore_validation_error",
                    "message": msg,
                    "fix_stage": "studies",
                }
            return JSONResponse(
                status_code=422,
                content={"detail": msg, "errors": [err_item]},
            )
        finally:
            lock.release()

    return routes
