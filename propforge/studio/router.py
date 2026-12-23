"""Stateless Mountable FastAPI `APIRouter` for PropForge Studio & Adriti Maritime Studio Integration.

Follows AGENTS.md Section 4.4:
- Zero global mutable singletons (`create_propforge_router(session)` binds explicitly to a session instance).
- Strict `SafeJSONResponse` (`allow_nan=False`) scrubbing non-finite values & NumPy/Path types.
- Exposes zero-copy 4-byte-aligned `HRBS` v1 binary mesh stream at `/api/propforge/mesh.hrbs` and `/api/mesh/rotor`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response

from propforge.schema.maritime_studio import sanitize_json_meta

from .session import PropForgeStudioSession


class SafeJSONResponse(JSONResponse):
    """NaN/Inf-safe JSONResponse matching Adriti Maritime Studio's `hullres_api.server.SafeJSONResponse`."""

    def render(self, content: Any) -> bytes:
        return json.dumps(
            sanitize_json_meta(content),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")


def create_propforge_router(session: PropForgeStudioSession) -> APIRouter:
    """Build a self-contained FastAPI `APIRouter` ready for standalone Studio or `hullres_api` mounting."""
    router = APIRouter(default_response_class=SafeJSONResponse)
    export_cache_dir = Path(tempfile.gettempdir()) / "propforge_exports"
    export_cache_dir.mkdir(parents=True, exist_ok=True)

    @router.get("/api/propforge/health")
    def get_health() -> Dict[str, Any]:
        return {"status": "ok", "engine": "propforge", "version": "0.1.0", "offline_only": True}

    @router.get("/api/propforge/state")
    def get_state() -> Dict[str, Any]:
        return session.get_state_payload()

    @router.post("/api/propforge/preset/{preset_id}")
    def post_load_preset(preset_id: str) -> Dict[str, Any]:
        try:
            return session.load_preset(preset_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/propforge/control_point")
    def post_update_control_point(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        try:
            return session.update_control_point(
                law_name=str(payload["law_name"]),
                cp_index=int(payload["cp_index"]),
                value=float(payload["value"]) if payload.get("value") is not None else None,
                min_val=float(payload["min_val"]) if payload.get("min_val") is not None else None,
                max_val=float(payload["max_val"]) if payload.get("max_val") is not None else None,
                locked=bool(payload["locked"]) if payload.get("locked") is not None else None,
            )
        except (KeyError, IndexError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/propforge/params")
    def post_update_params(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        try:
            return session.update_operating_or_top_params(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/propforge/spec")
    def post_load_spec(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        try:
            return session.load_spec_dict(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/propforge/hullres_geometry")
    def get_hullres_geometry() -> Dict[str, Any]:
        return session.export_hullres_dict()

    @router.get("/api/propforge/mesh.hrbs")
    @router.get("/api/mesh/rotor")
    def get_hrbs_mesh() -> Response:
        raw = session.get_hrbs_bytes()
        return Response(
            content=raw,
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store", "X-PropForge-Wire": "HRBS-v1"},
        )

    @router.post("/api/propforge/optimize/start")
    def post_optimize_start(payload: Optional[Dict[str, Any]] = Body(default=None)) -> Dict[str, Any]:
        body = payload or {}
        return session.start_background_optimization(
            algorithm=str(body.get("algorithm", "nsga2")),
            n_evaluations=int(body.get("n_evaluations", 12)),
            pop_size=int(body.get("pop_size", 6)),
        )

    @router.get("/api/propforge/optimize/status")
    def get_optimize_status() -> Dict[str, Any]:
        return session.get_optimization_status()

    @router.post("/api/propforge/optimize/load/{eval_id}")
    def post_optimize_load_candidate(eval_id: int) -> Dict[str, Any]:
        try:
            return session.load_optimization_candidate(eval_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/api/propforge/export/3dm")
    def download_nurbs_3dm() -> FileResponse:
        stem = session.spec.preset_id or "propforge_rotor"
        out_p = export_cache_dir / f"{stem}_clocked_nurbs.3dm"
        session.export_3dm_to_path(out_p)
        return FileResponse(path=str(out_p), filename=out_p.name, media_type="application/octet-stream")

    @router.get("/api/propforge/export/stl")
    def download_named_stl() -> FileResponse:
        stem = session.spec.preset_id or "propforge_rotor"
        out_p = export_cache_dir / f"{stem}_named_cfd.stl"
        session.export_stl_to_path(out_p)
        return FileResponse(path=str(out_p), filename=out_p.name, media_type="model/stl")

    @router.get("/api/propforge/export/obj")
    def download_obj() -> FileResponse:
        stem = session.spec.preset_id or "propforge_rotor"
        out_p = export_cache_dir / f"{stem}.obj"
        session.export_obj_to_path(out_p)
        return FileResponse(path=str(out_p), filename=out_p.name, media_type="text/plain")

    @router.get("/api/propforge/export/spec.json")
    def download_spec_json() -> Response:
        sp = session.spec
        stem = sp.preset_id or "propforge_design"
        return Response(
            content=sp.to_json(indent=2).encode("utf-8"),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{stem}.propforge.json"'},
        )

    return router
