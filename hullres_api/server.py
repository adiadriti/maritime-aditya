"""
server.py — FastAPI + WebSocket + Binary 3D Scene Sidecar for Adriti Maritime Studio.

Serves:
- ``/api/*`` JSON REST endpoints with 100% v1 customization parity across all 4 Studios
- ``/api/config/yaml`` live YAML inspector/editor
- ``/api/mesh/*`` 4-byte-aligned ``HRBS`` binary Float32/Uint32 3D geometry & scalar endpoints
- ``/ws/events`` real-time log, CFD convergence, and 3D RANS iteration WebSocket stream
"""

from __future__ import annotations

from .features import EXPORT_DIR, VALIDATION_WORKSPACE

import argparse
import asyncio
import contextlib
import json
import math
import os
import platform
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from .desktop_security import install_local_security, local_file
from .job_control import JobFailed, PreflightError
from .studio_router import create_studio_router
from .recovery import create_recovery_router
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from hullres import studies as st_mod
from hullres import templates as tpl_mod

from . import __version__, bootstrap
from .session import ROOT, StudioSession, _json_safe


class SafeJSONResponse(JSONResponse):
    """JSONResponse that recursively scrubs NaN/Inf/numpy/Path values so browser JSON.parse never fails."""

    def render(self, content: Any) -> bytes:
        return json.dumps(
            _json_safe(content),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")


_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="14" fill="#071221"/>'
    '<circle cx="32" cy="32" r="22" fill="none" stroke="#18b6d9" stroke-width="2.5" opacity="0.45"/>'
    '<path d="M32 10 C38 18 39 26 32 32 C25 26 26 18 32 10 Z" fill="#22d3ee"/>'
    '<path d="M51 43 C41 44 35 39 32 32 C39 29 47 34 51 43 Z" fill="#0ea5e9"/>'
    '<path d="M13 43 C17 34 25 29 32 32 C29 39 23 44 13 43 Z" fill="#38bdf8"/>'
    '<circle cx="32" cy="32" r="5.5" fill="#e2f3fb" stroke="#071221" stroke-width="2"/>'
    "</svg>"
)


def _validate_finite(
    val: Any,
    name: str,
    *,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    strictly_pos: bool = False,
) -> float:
    """Validate that ``val`` is a finite float within optional physical bounds, raising HTTP 400 otherwise."""
    if isinstance(val, bool):
        raise HTTPException(status_code=400, detail=f"Invalid numeric value for '{name}'")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid numeric value for '{name}': {val!r}") from exc
    if not math.isfinite(f):
        raise HTTPException(status_code=400, detail=f"Non-finite value (NaN/Inf) not allowed for '{name}'")
    if strictly_pos and f <= 0.0:
        raise HTTPException(status_code=400, detail=f"'{name}' must be strictly positive (got {f})")
    if lo is not None and f < lo:
        raise HTTPException(status_code=400, detail=f"'{name}' = {f} is below minimum allowed ({lo})")
    if hi is not None and f > hi:
        raise HTTPException(status_code=400, detail=f"'{name}' = {f} exceeds maximum allowed ({hi})")
    return f


def _safe_query_float(val: Optional[float], default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    return float(val) if math.isfinite(float(val)) else default

_SESSION: Optional[StudioSession] = None
_SESSION_LOCK = threading.Lock()


def get_session() -> StudioSession:
    global _SESSION
    if _SESSION is None:
        with _SESSION_LOCK:
            if _SESSION is None:
                _SESSION = StudioSession(ROOT)
    return _SESSION


def _native_windows_dialog(
    mode: str,
    title: str = "Select File",
    initial_dir: Optional[str] = None,
    filter_spec: str = "All files (*.*)|*.*",
    default_name: str = "",
) -> Optional[str]:
    """Open a native Windows Explorer file/folder dialog on an STA PowerShell helper process."""
    if platform.system() != "Windows":
        return None
    init_d = str(Path(initial_dir or ROOT).resolve()).replace("'", "''")
    t_esc = title.replace("'", "''")
    f_esc = filter_spec.replace("'", "''")
    n_esc = default_name.replace("'", "''")

    if mode == "folder":
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
            f"$d.Description = '{t_esc}'; $d.SelectedPath = '{init_d}'; "
            "if ($d.ShowDialog() -eq 'OK') { [Console]::Out.Write($d.SelectedPath) }"
        )
    elif mode == "save":
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$d = New-Object System.Windows.Forms.SaveFileDialog; "
            f"$d.Title = '{t_esc}'; $d.InitialDirectory = '{init_d}'; $d.Filter = '{f_esc}'; $d.FileName = '{n_esc}'; "
            "if ($d.ShowDialog() -eq 'OK') { [Console]::Out.Write($d.FileName) }"
        )
    elif mode == "open_multi":
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$d = New-Object System.Windows.Forms.OpenFileDialog; "
            f"$d.Title = '{t_esc}'; $d.InitialDirectory = '{init_d}'; $d.Filter = '{f_esc}'; $d.Multiselect = $true; "
            "if ($d.ShowDialog() -eq 'OK') { [Console]::Out.Write(($d.FileNames -join '|')) }"
        )
    else:
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$d = New-Object System.Windows.Forms.OpenFileDialog; "
            f"$d.Title = '{t_esc}'; $d.InitialDirectory = '{init_d}'; $d.Filter = '{f_esc}'; "
            "if ($d.ShowDialog() -eq 'OK') { [Console]::Out.Write($d.FileName) }"
        )

    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-STA", "-Command", ps],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )
        chosen = (proc.stdout or "").strip()
        return chosen if chosen else None
    except Exception:
        return None


def create_app(session: Optional[StudioSession] = None) -> FastAPI:
    sess = session or get_session()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        sess.attach_loop(asyncio.get_running_loop())

        def _prewarm_doctor() -> None:
            try:
                req_v = (sess.prj.cfg.get("solver") or {}).get("product_version")
                bootstrap.environment_report(sess.work_dir(), requested_ansys_version=req_v)
            except Exception:
                pass

        threading.Thread(target=_prewarm_doctor, name="env-doctor-prewarm", daemon=True).start()
        yield

    app = FastAPI(
        title="Adriti Maritime Propulsion & Hull CFD Studio API",
        version=__version__,
        lifespan=lifespan,
        default_response_class=SafeJSONResponse,
    )
    mutation_lock = asyncio.Lock()

    @app.middleware("http")
    async def serialize_project_changes(request, call_next):
        # Allow progress reads and stop requests even during a blocking run.
        if request.method in ("OPTIONS", "GET", "HEAD") or request.url.path in {
            "/api/cfd/stop", "/api/project/inspect", "/api/open_path",
        }:
            return await call_next(request)
        async with mutation_lock:
            active = sess.active_job
            if active is not None:
                return JSONResponse(
                    {"detail": "Wait for the active job to finish before changing this project.",
                     "job": dict(active)}, status_code=409)
            return await call_next(request)

    install_local_security(app, sess)

    @app.get("/api/jobs")
    def studio_jobs() -> Dict[str, Any]:
        return sess.jobs_snapshot()

    @app.get("/api/jobs/{job_id}")
    def studio_job(job_id: str) -> Dict[str, Any]:
        job = sess.job_status(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job")
        return job

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon_ico() -> Response:
        return Response(
            content=_FAVICON_SVG,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    # ------------------------------------------------------------------ Health & Doctor
    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "studio": "Adriti Maritime Studio",
            "pid": os.getpid(),
        }

    @app.get("/api/doctor")
    def doctor(refresh: bool = False) -> Dict[str, Any]:
        if refresh:
            sess.refresh_hardware_cache()
        req_ver = (sess.prj.cfg.get("solver") or {}).get("product_version")
        return bootstrap.environment_report(
            sess.work_dir(),
            requested_ansys_version=req_ver,
            force_refresh=bool(refresh),
        )

    @app.get("/api/help")
    def help_catalog_get() -> Dict[str, Any]:
        from . import help_catalog

        base = help_catalog.build_help_catalog_static()
        return {
            **base,
            "live_requirements": help_catalog.evaluate_live_requirements(sess),
        }

    @app.post("/api/doctor/provision")
    def doctor_provision(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        offline = payload.get("offline")
        upgrade_latest = bool(payload.get("upgrade_latest", False))
        refresh_wheelhouse = bool(payload.get("refresh_wheelhouse", False))
        rep = bootstrap.provision_environment(
            progress_cb=lambda m: sess.broadcast({"type": "provision_progress", "message": m}),
            offline=offline,
            upgrade_latest=upgrade_latest,
            refresh_wheelhouse=refresh_wheelhouse,
        )
        sess.refresh_hardware_cache()
        return rep

    @app.post("/api/dialog/file")
    def file_dialog(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        kind = str(payload.get("kind") or "open_hull")
        base_d = str(sess.prj.base_dir)
        if kind == "open_hull":
            path = _native_windows_dialog(
                "open",
                "Open Hull Geometry (STEP / IGES / STL / OBJ)",
                base_d,
                "Hull CAD & Surface Meshes (*.step;*.stp;*.iges;*.igs;*.stl;*.obj;*.ply)|*.step;*.stp;*.iges;*.igs;*.stl;*.obj;*.ply|All files (*.*)|*.*",
            )
        elif kind == "open_hulls_multi":
            path = _native_windows_dialog(
                "open_multi",
                "Select Hull CAD Files for Parametric Study",
                base_d,
                "Hull CAD & Surface Meshes (*.step;*.stp;*.iges;*.igs;*.stl;*.obj)|*.step;*.stp;*.iges;*.igs;*.stl;*.obj|All files (*.*)|*.*",
            )
        elif kind == "open_csv":
            path = _native_windows_dialog(
                "open",
                "Select Open-Water Curve CSV (J, KT, KQ)",
                base_d,
                "CSV Files (*.csv;*.txt)|*.csv;*.txt|All files (*.*)|*.*",
            )
        elif kind == "open_project":
            path = _native_windows_dialog(
                "open",
                "Open Saved Project (.amsproj Archive or .yaml Config)",
                base_d,
                "Adriti Studio Project & YAML (*.amsproj;*.yaml;*.yml;*.zip)|*.amsproj;*.yaml;*.yml;*.zip|Adriti Project Archive (*.amsproj)|*.amsproj|YAML Project (*.yaml;*.yml)|*.yaml;*.yml|All files (*.*)|*.*",
            )
        elif kind == "save_project_archive":
            path = _native_windows_dialog(
                "save",
                "Save Portable Project Archive (.amsproj)",
                base_d,
                "Adriti Studio Project Archive (*.amsproj)|*.amsproj|YAML Configuration (*.yaml)|*.yaml|All files (*.*)|*.*",
                default_name=f"{sess.prj.project_name or 'project'}.amsproj",
            )
        elif kind == "save_project":
            path = _native_windows_dialog(
                "save",
                "Save Project Configuration As",
                base_d,
                "Adriti Studio Project Archive (*.amsproj)|*.amsproj|YAML Project (*.yaml)|*.yaml|All files (*.*)|*.*",
                default_name=f"{sess.prj.project_name or 'project'}.amsproj",
            )
        elif kind == "save_csv":
            path = _native_windows_dialog(
                "save",
                "Export CSV File",
                base_d,
                "CSV (*.csv)|*.csv|All files (*.*)|*.*",
                default_name="runs_export.csv",
            )
        elif kind == "open_blade_cad":
            path = _native_windows_dialog(
                "open",
                "Select Client 3D Propeller CAD (STEP / IGES / STL / OBJ)",
                base_d,
                "Propeller 3D CAD & Meshes (*.step;*.stp;*.iges;*.igs;*.stl;*.obj)|*.step;*.stp;*.iges;*.igs;*.stl;*.obj|All files (*.*)|*.*",
            )
        elif kind == "open_blade_offsets":
            path = _native_windows_dialog(
                "open",
                "Select Client Propeller Radial Offsets Table (.csv / .xlsx / .pff)",
                base_d,
                "Propeller Offsets (*.csv;*.xlsx;*.pff;*.txt)|*.csv;*.xlsx;*.pff;*.txt|All files (*.*)|*.*",
            )
        elif kind == "save_blade_offsets_template":
            path = _native_windows_dialog(
                "save",
                "Save Sample Client Propeller Offsets Template (.csv)",
                base_d,
                "CSV Template (*.csv)|*.csv|All files (*.*)|*.*",
                default_name="client_propeller_offsets_template.csv",
            )
        else:
            path = _native_windows_dialog("folder", "Select Output Folder", base_d)
        return {"selected": path}

    # ------------------------------------------------------------------ Full State & Raw YAML Config
    @app.get("/api/state")
    def state() -> Dict[str, Any]:
        return sess.snapshot()

    @app.post("/api/scale/regime")
    def scale_regime_set(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        mode_raw = str(payload.get("mode") or "model").strip().lower()
        if mode_raw not in ("model", "full_scale"):
            raise HTTPException(status_code=400, detail=f"Invalid scale regime mode '{mode_raw}'; expected 'model' or 'full_scale'")
        if payload.get("design_scale_ratio") is not None:
            _validate_finite(payload["design_scale_ratio"], "design_scale_ratio", lo=1.0, hi=500.0)
        if payload.get("cad_drawn_at") is not None and str(payload["cad_drawn_at"]) not in ("auto", "model", "ship"):
            raise HTTPException(status_code=400, detail="cad_drawn_at must be 'auto', 'model', or 'ship'")
        try:
            return sess.set_scale_regime(payload)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/commercial/update")
    def commercial_settings_update(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        bounds_map = {
            "sfoc_g_kwh": (50.0, 600.0),
            "sea_margin_pct": (0.0, 100.0),
            "sea_days_per_year": (1.0, 366.0),
            "co2_factor_t_per_t_fuel": (0.0, 10.0),
            "design_scale_ratio": (1.0, 500.0),
        }
        for bk, (lo_b, hi_b) in bounds_map.items():
            if payload.get(bk) is not None:
                _validate_finite(payload[bk], bk, lo=lo_b, hi=hi_b)
        try:
            return sess.update_commercial_settings(payload)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/config/yaml")
    def config_yaml_get() -> Dict[str, Any]:
        return {"yaml": sess.get_config_yaml()}

    @app.post("/api/config/yaml")
    def config_yaml_apply(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        txt = str(payload.get("yaml") or "")
        raw_dirty = payload.get("mark_dirty")
        mark_dirty = bool(raw_dirty) if isinstance(raw_dirty, bool) else None
        try:
            return sess.apply_config_yaml(txt, mark_dirty=mark_dirty)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/project/new")
    def project_new() -> Dict[str, Any]:
        return sess.new_project()

    @app.post("/api/project/demo")
    def project_demo() -> Dict[str, Any]:
        with sess.project_transition():
            sess.prj.new()
            demo_hull = ROOT / "examples" / "wigley" / "wigley_half.step"
            if not demo_hull.is_file():
                demo_hull = ROOT / "examples" / "wigley" / "wigley_half.stl"
            if demo_hull.is_file():
                sess.prj.load_hull(demo_hull, preserve_config=True)
                sess.prj.dirty = False
                sess.populate_blade_from_run_or_hull()
            return sess.snapshot()

    @app.post("/api/project/inspect")
    def project_inspect(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        from . import project_archive

        p_str = payload.get("path")
        if not p_str:
            raise HTTPException(status_code=400, detail="Missing project file path")
        try:
            return project_archive.inspect_project_file(p_str, ROOT)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/project/open")
    def project_open(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        from . import project_archive

        p_str = payload.get("path")
        if not p_str or not Path(str(p_str)).is_file():
            raise HTTPException(status_code=400, detail=f"Project file not found: {p_str}")
        include_results = bool(payload.get("include_results", True))
        extract_dir = payload.get("extract_dir")
        try:
            return project_archive.load_project_bundle(
                sess,
                p_str,
                include_results=include_results,
                extract_dir=extract_dir,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/project/save")
    def project_save(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        from . import project_archive

        p_str = payload.get("path")
        include_results = bool(payload.get("include_results", True))
        include_raw_fluent_h5 = bool(payload.get("include_raw_fluent_h5", False))
        try:
            return project_archive.save_project_bundle(
                sess,
                p_str if p_str else None,
                include_results=include_results,
                include_raw_fluent_h5=include_raw_fluent_h5,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/project/clear_results")
    def project_clear_results() -> Dict[str, Any]:
        from . import project_archive

        return project_archive.clear_loaded_results(sess)

    @app.post("/api/project/clear_recent")
    def project_clear_recent() -> Dict[str, Any]:
        return sess.clear_recent_projects()

    @app.get("/api/project/benchmarks" if VALIDATION_WORKSPACE else "/api/project/demos")
    def project_benchmarks() -> Dict[str, Any]:
        return sess._discover_validated_benchmarks()

    @app.post("/api/project/load_benchmark" if VALIDATION_WORKSPACE else "/api/project/load_demo")
    def project_load_benchmark(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        from . import project_archive

        p_str = str(payload.get("path") or "").strip()
        b_id = str(payload.get("id") or "").strip().lower()
        include_results = bool(payload.get("include_results", True))
        if not p_str and b_id:
            for item_b in (sess._discover_validated_benchmarks().get("items") or []):
                it_id = str(item_b.get("id") or "").lower()
                if it_id == b_id or b_id in it_id:
                    p_str = str(item_b.get("path") or "").strip()
                    break
        if not p_str:
            raise HTTPException(status_code=400, detail="Missing demo or project path")
        bp = Path(p_str)
        if not bp.is_absolute():
            bp = (ROOT / bp).resolve()
        if not VALIDATION_WORKSPACE and bp.resolve() not in {
            Path(item["path"]).resolve() for item in sess._discover_validated_benchmarks()["items"]
        }:
            raise HTTPException(status_code=404, detail="Unknown demo")
        if not bp.is_file():
            raise HTTPException(status_code=404, detail=f"Project not found: {bp}")
        ext_dir = ROOT / "runs" / f"benchmark_{bp.stem}_{'with_results' if include_results else 'setup_only'}"
        try:
            return project_archive.load_project_bundle(
                sess,
                bp,
                include_results=include_results,
                extract_dir=ext_dir,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/project/template")
    def project_template(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        tid = str(payload.get("id") or "").strip()
        if not tid:
            raise HTTPException(status_code=400, detail="Missing template id")
        with sess._lock:
            builtins = getattr(tpl_mod, "BUILTIN", {})
            applied = False
            if tid in builtins:
                sess.prj.apply_template(builtins[tid])
                applied = True
            elif hasattr(tpl_mod, "builtin_templates"):
                tlist = list(tpl_mod.builtin_templates())
                if tid.isdigit() and 0 <= int(tid) < len(tlist):
                    sess.prj.apply_template(tlist[int(tid)])
                    applied = True
                else:
                    for t_item in tlist:
                        if str(t_item.get("id") or t_item.get("name") or "").lower() == tid.lower():
                            sess.prj.apply_template(t_item)
                            applied = True
                            break
            if not applied:
                raise HTTPException(status_code=404, detail=f"Template not found: {tid}")
            if not sess._blade_inflows_customized:
                sess._fast_refresh_blade_inflows_unlocked(geometry_changed=True)
            return sess.snapshot()

    # ------------------------------------------------------------------ Studio 1: Hull, Boundaries, Domain & Mesh
    @app.post("/api/project/auto_synthesize")
    def project_auto_synthesize(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        try:
            return sess.auto_synthesize_project(payload)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/hull/load")
    def hull_load(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        p_str = payload.get("path")
        if not p_str:
            raise HTTPException(status_code=400, detail="Missing hull file path")
        hp = Path(str(p_str))
        if not hp.is_absolute():
            hp = (sess.prj.base_dir / hp) if (sess.prj.base_dir / hp).exists() else (ROOT / hp)
        if not hp.is_file():
            raise HTTPException(status_code=404, detail=f"Hull file not found: {hp}")
        if payload.get("units_scale") is not None:
            _validate_finite(payload["units_scale"], "units_scale", lo=1e-6, hi=1e4, strictly_pos=True)
        if payload.get("cad_units_scale") is not None:
            _validate_finite(payload["cad_units_scale"], "cad_units_scale", lo=1e-6, hi=1e4, strictly_pos=True)
        try:
            return sess.load_hull_clean_with_autoinfer(hp, payload)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/hull/check")
    def hull_check() -> Dict[str, Any]:
        return sess.check_hull_geometry()

    @app.post("/api/hull/reload")
    def hull_reload(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        if payload.get("units_scale") is not None:
            _validate_finite(payload["units_scale"], "units_scale", lo=1e-6, hi=1e4, strictly_pos=True)
        if payload.get("cad_units_scale") is not None:
            _validate_finite(payload["cad_units_scale"], "cad_units_scale", lo=1e-6, hi=1e4, strictly_pos=True)
        try:
            return sess.reload_hull_axes_units(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/hull/flip_axis")
    def hull_flip_axis() -> Dict[str, Any]:
        with sess._lock:
            sess.prj.flip_length_axis()
            sess._model_disk_cfd = None
            if not sess._blade_inflows_customized:
                sess._fast_refresh_blade_inflows_unlocked(geometry_changed=True)
            return sess.snapshot()

    @app.post("/api/hull/auto_faces")
    def hull_auto_faces() -> Dict[str, Any]:
        return sess.auto_assign_faces_with_summary()

    @app.post("/api/hull/face_group")
    def hull_face_group(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        if "face_index" not in payload:
            raise HTTPException(status_code=400, detail="Missing face_index")
        with sess._lock:
            if sess.prj.hull is None:
                raise HTTPException(status_code=400, detail="No hull geometry loaded")
            idx = int(_validate_finite(payload["face_index"], "face_index", lo=0, hi=max(sess.prj.hull.n_faces - 1, 0)))
            grp = str(payload.get("group") or "ship")
            sess.prj.set_face_group(idx, grp)
            return sess.snapshot()

    @app.post("/api/boundaries/update")
    def boundaries_update(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        try:
            return sess.update_boundaries(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/hydro/update")
    def hydro_update(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        hydro_bounds = {
            "units_scale": (1e-6, 1e4, True),
            "cad_units_scale": (1e-6, 1e4, True),
            "scale_ratio": (1.0, 500.0, True),
            "draft": (1e-4, 500.0, True),
            "draft_ap": (1e-4, 500.0, True),
            "draft_fp": (1e-4, 500.0, True),
            "displacement_t": (1e-6, 2.0e6, True),
            "displacement_kg": (1e-3, 2.0e9, True),
            "trim_deg": (-25.0, 25.0, False),
            "heel_deg": (-60.0, 60.0, False),
            "drift_deg": (-45.0, 45.0, False),
            "waterline_z": (-500.0, 500.0, False),
        }
        for hk, (lo_h, hi_h, pos_h) in hydro_bounds.items():
            if payload.get(hk) is not None:
                _validate_finite(payload[hk], hk, lo=lo_h, hi=hi_h, strictly_pos=pos_h)
        if isinstance(payload.get("stability"), dict):
            for sk in ("kg", "lcg", "tcg", "tow_height"):
                if payload["stability"].get(sk) is not None:
                    _validate_finite(payload["stability"][sk], f"stability.{sk}", lo=-500.0, hi=500.0)
        try:
            return sess.update_hydro(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/appendages")
    def appendages_update(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        for ak, (lo_a, hi_a) in (
            ("v_strut_area_m2", (0.0, 5000.0)),
            ("shaft_length_m", (0.0, 200.0)),
            ("shaft_diameter_m", (0.0, 10.0)),
            ("bossing_area_m2", (0.0, 5000.0)),
            ("bilge_keel_length_over_L", (0.0, 0.85)),
            ("bilge_keel_span_m", (0.0, 10.0)),
            ("skeg_area_m2", (0.0, 5000.0)),
            ("rudder_area_m2", (0.0, 5000.0)),
            ("beta_scale_factor", (0.40, 1.0)),
            ("fin_damping_factor", (1.0, 5.0)),
        ):
            if payload.get(ak) is not None:
                _validate_finite(payload[ak], ak, lo=lo_a, hi=hi_a)
        try:
            return sess.update_appendages(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/spiral/run_two_pass")
    def spiral_run_two_pass(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        try:
            return sess.run_two_pass_spiral(payload)
        except (JobFailed, PreflightError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/domain/update")
    def domain_update(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        if isinstance(payload.get("domain_ratios"), dict):
            for dk, dv in payload["domain_ratios"].items():
                if dv is not None:
                    _validate_finite(dv, f"domain_ratios.{dk}", lo=0.05, hi=50.0, strictly_pos=True)
        if isinstance(payload.get("mesh"), dict):
            m_pay = payload["mesh"]
            if m_pay.get("size_factor") is not None:
                _validate_finite(m_pay["size_factor"], "mesh.size_factor", lo=0.15, hi=5.0, strictly_pos=True)
        try:
            return sess.update_domain_and_mesh(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------ Studio 2: Tow Tank, Numerics & Run Queue
    @app.post("/api/cfd/config")
    def cfd_config(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        if isinstance(payload.get("speed"), dict) and payload["speed"].get("value") is not None:
            _validate_finite(payload["speed"]["value"], "speed.value", lo=0.0, hi=250.0, strictly_pos=False)
        if isinstance(payload.get("waves"), dict):
            w_pay = payload["waves"]
            if w_pay.get("wave_height_m") is not None:
                _validate_finite(w_pay["wave_height_m"], "waves.wave_height_m", lo=0.0, hi=40.0)
            if w_pay.get("wave_period_s") is not None:
                _validate_finite(w_pay["wave_period_s"], "waves.wave_period_s", lo=0.05, hi=60.0, strictly_pos=True)
            if w_pay.get("gamma") is not None:
                _validate_finite(w_pay["gamma"], "waves.gamma", lo=1.0, hi=15.0)
        try:
            return sess.update_cfd_config(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/cfd/checks")
    def cfd_checks() -> Dict[str, Any]:
        return sess.run_setup_checks()

    @app.post("/api/cfd/run")
    def cfd_run(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        stages = payload.get("stages") or ["hydro", "geometry", "mesh", "solve", "post", "report"]
        dry_run = bool(payload.get("dry_run", False))
        iters = payload.get("iterations")
        if iters is not None:
            _validate_finite(iters, "iterations", lo=1, hi=100000, strictly_pos=True)
        sync_flag = bool(payload.get("sync", False))
        try:
            return sess.start_cfd_pipeline(
                [str(s) for s in stages],
                dry_run=dry_run,
                iterations=int(iters) if iters is not None else None,
                sync=sync_flag,
            )
        except (JobFailed, PreflightError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/cfd/stop")
    def cfd_stop(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        mode = str(payload.get("mode") or "save")
        try:
            return sess.stop_active_job(mode, job_id=payload.get("job_id"))
        except PreflightError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/cfd/live_telemetry")
    def cfd_live_telemetry() -> Dict[str, Any]:
        return sess.get_live_telemetry()

    @app.post("/api/cfd/reports")
    def cfd_reports() -> Dict[str, Any]:
        wd = sess.work_dir()
        cfg = sess.prj.to_cfg()
        try:
            # Use the headless CLI stage so checks, output formats and paths agree.
            from run_hull_resistance import stage_report

            out = stage_report(cfg, wd, {}, dry=False)
            sess._cfd_res_cache = (None, {})
            formats = ("pdf", "html", "pptx")
            reports = {fmt: str(out[f"report_{fmt}"]) for fmt in formats if out.get(f"report_{fmt}")}
            missing = [fmt for fmt in formats if (cfg.get("report") or {}).get(fmt, True) and fmt not in reports]
            if missing:
                raise RuntimeError("; ".join(out.get("report_errors") or ["Report unavailable: " + ", ".join(missing)]))
            return {"ok": True, "reports": reports, "state": sess.snapshot()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/queue/action")
    def queue_action(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        try:
            return sess.queue_action(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------ Studio 3: Propulsor Studio
    @app.post("/api/blade/populate")
    def blade_populate(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return sess.populate_blade_from_run_or_hull(payload)

    @app.post("/api/blade/synthesize")
    def blade_synthesize(payload: Dict[str, Any] = Body(default={}), confirm_live_mf: bool = False) -> Dict[str, Any]:
        sync_flag = bool(payload.pop("sync", False)) if isinstance(payload, dict) else False
        try:
            return sess.start_blade_synthesis(payload, sync=sync_flag, confirm_live_mf=confirm_live_mf)
        except (JobFailed, PreflightError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/blade/cfd_domain")
    def blade_cfd_domain(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        try:
            return sess.build_blade_openwater_domain(mode=str(payload.get("mode") or "periodic"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/blade/pareto_preview")
    def blade_pareto_preview(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        try:
            return sess.preview_pareto_candidate(
                cand_id=payload.get("candidate_id"),
                params_dict=payload.get("params"),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/blade/nurbs_curves")
    def blade_nurbs_get() -> Dict[str, Any]:
        return sess.get_blade_nurbs_curves()

    @app.post("/api/blade/nurbs_curves")
    def blade_nurbs_update(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        try:
            return sess.update_blade_nurbs_curves(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/blade/jit_drag")
    def blade_jit_drag(payload: Dict[str, Any] = Body(default={})) -> Response:
        try:
            hrbs_bytes = sess.jit_drag_blade_nurbs(payload)
            return Response(content=hrbs_bytes, media_type="application/octet-stream")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    _PARAMETRIC_CURVE_BOUNDS: Dict[str, tuple[float, float]] = {
        "p_hub_ratio": (0.55, 1.30),
        "p_07_over_D": (0.35, 2.20),
        "p_tip_ratio": (0.65, 1.25),
        "r_max_pitch": (0.25, 0.96),
        "root_unload_exp": (0.80, 4.00),
        "tip_unload_exp": (0.80, 4.00),
        "expanded_area_ratio": (0.25, 1.35),
        "r_cmax_over_R": (0.42, 0.85),
        "c_hub_over_cmax": (0.30, 0.95),
        "c_tip_over_cmax": (0.005, 0.88),
        "tip_roundness_kaplan": (0.25, 0.85),
        "skew_tip_deg": (-45.0, 55.0),
        "r_zero_cross": (0.25, 0.80),
        "forward_belly_deg": (-20.0, 20.0),
        "tip_sweep_exponent": (1.0, 4.5),
        "rake_deg": (-20.0, 25.0),
        "tip_rake_over_D": (-0.06, 0.06),
        "tip_rake_start_r": (0.80, 0.94),
        "tip_rake_exponent": (1.5, 6.0),
        "t_hub_over_D": (0.010, 0.120),
        "t_07_over_D": (0.003, 0.060),
        "t_tip_over_D": (0.001, 0.030),
        "taper_exponent": (0.80, 4.50),
        "f_hub_over_c": (0.0, 0.08),
        "f_07_over_c": (0.0, 0.08),
        "f_tip_over_c": (0.0, 0.08),
        "r_fmax": (0.25, 0.92),
        "camber_scale": (0.20, 2.50),
        "r_blend_center": (0.25, 0.75),
        "x_tmax": (0.22, 0.65),
        "x_fmax": (0.25, 0.75),
        "r_le_scale": (0.35, 2.50),
        "te_thickness_over_c": (0.0005, 0.025),
    }

    def _validate_parametric_overrides_tree(node: Any, prefix: str = "") -> None:
        if isinstance(node, dict):
            for k_sub, v_sub in node.items():
                if k_sub in ("reset", "retrim_thrust", "from_baseline", "kaplan_duct"):
                    continue
                if isinstance(v_sub, dict):
                    _validate_parametric_overrides_tree(v_sub, f"{prefix}{k_sub}.")
                elif isinstance(v_sub, (list, tuple)):
                    for idx_v, elem_v in enumerate(v_sub):
                        _validate_finite(elem_v, f"{prefix}{k_sub}[{idx_v}]", lo=-100.0, hi=100.0)
                elif k_sub in ("foil_root_family", "foil_tip_family", "hand", "kind", "ice_class"):
                    continue
                elif v_sub is not None and k_sub in _PARAMETRIC_CURVE_BOUNDS:
                    lo_b, hi_b = _PARAMETRIC_CURVE_BOUNDS[k_sub]
                    _validate_finite(v_sub, f"{prefix}{k_sub}", lo=lo_b, hi=hi_b)

    @app.get("/api/blade/parametric_curves")
    def blade_parametric_curves_get() -> Dict[str, Any]:
        from . import blade_bridge

        return blade_bridge.get_session_parametric_curves(sess)

    @app.post("/api/blade/parametric_curves")
    def blade_parametric_curves_update(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        from . import blade_bridge

        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Payload must be a JSON object")
        if not bool(payload.get("reset", False)):
            _validate_parametric_overrides_tree(payload)
        try:
            return blade_bridge.update_session_parametric_curves(sess, payload)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/blade/parametric_curves/optimize")
    def blade_parametric_curves_optimize(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Payload must be a JSON object")
        if payload.get("objective_focus") is not None:
            raw_f = str(payload["objective_focus"]).strip().lower()
            if raw_f not in ("balanced", "min_power", "cavitation_stealth"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid objective_focus '{payload['objective_focus']}'; expected 'balanced', 'min_power', or 'cavitation_stealth'",
                )
        if payload.get("n_candidates") is not None:
            _validate_finite(payload["n_candidates"], "n_candidates", lo=4.0, hi=48.0)
        if payload.get("include_tip_rake") is not None and not isinstance(payload["include_tip_rake"], (bool, int)):
            raise HTTPException(status_code=400, detail="'include_tip_rake' must be a boolean")
        try:
            return sess.optimize_parametric_curves(payload)
        except HTTPException:
            raise
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/blade/export_cad")
    def blade_export_cad() -> Dict[str, Any]:
        try:
            return sess.export_blade_cad_bundle()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/blade/openusd_stern")
    def blade_openusd_stern(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        try:
            return sess.export_openusd_stern_stage(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/blade/inject_vof")
    def blade_inject_vof() -> Dict[str, Any]:
        return sess.inject_blade_into_vof()

    @app.post("/api/blade/import_client")
    def blade_import_client(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        try:
            return sess.start_client_blade_import(payload, sync=bool(payload.get("sync", False)))
        except (JobFailed, PreflightError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/blade/rerate")
    def blade_rerate(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return blade_import_client({**payload, "source_mode": "rerate", "pin_as_baseline": False})

    @app.post("/api/blade/pin_baseline")
    def blade_pin_baseline(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        return sess.pin_current_blade_as_client_baseline(
            clear=bool(payload.get("clear", False)),
            label=payload.get("label"),
        )

    @app.post("/api/blade/sample_offsets_csv")
    def blade_sample_offsets_csv(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        from hullres.blade import client_propeller

        dest = payload.get("dest_path")
        if not dest:
            picked = _native_windows_dialog(
                "save",
                "Save Sample Client Propeller Offsets Template (.csv)",
                str(sess.prj.base_dir),
                "CSV Template (*.csv)|*.csv|All files (*.*)|*.*",
                default_name="client_propeller_offsets_template.csv",
            )
            if not picked:
                return {"ok": False, "canceled": True}
            dest = picked if str(picked).lower().endswith(".csv") else f"{picked}.csv"
        d_m = float(sess.blade_inputs.get("D_m") or 0.25)
        z_i = int(sess.blade_inputs.get("Z") or 4) or 4
        out_p = client_propeller.write_sample_client_offsets_csv(str(dest), D_m=d_m, Z=z_i)
        return {"ok": True, "canceled": False, "saved_path": str(out_p)}

    @app.post("/api/blade/apply_upgrade")
    def blade_apply_upgrade(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        try:
            return sess.apply_blade_upgrade(payload)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/blade/rans_signoff")
    def blade_rans_signoff(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        try:
            return sess.start_blade_rans_signoff(
                use_gpu=payload.get("use_gpu"),
                mrf_mode=payload.get("mrf_mode"),
                multi_j_curve=payload.get("multi_j_curve"),
                iterations_per_J=payload.get("iterations_per_J"),
                sync=bool(payload.get("sync", False)),
            )
        except (JobFailed, PreflightError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    # ------------------------------------------------------------------ Fossen 6-DOF Python Extractor, 4Q Crash-Stop, ILOS Autopilot & 360 Seakeeping
    @app.post("/api/fossen/auto_remediate")
    def fossen_auto_remediate(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        try:
            return sess.auto_remediate_dynamics(payload)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/fossen/evaluate")
    def fossen_evaluate(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        fossen_num_bounds = {
            "r44_over_B": (0.15, 0.65),
            "r55_over_L": (0.12, 0.45),
            "r66_over_L": (0.12, 0.45),
            "omega_enc": (0.01, 25.0),
            "astern_rpm_ratio": (0.05, 1.5),
            "rudder_hold_deg": (-45.0, 45.0),
            "seakeeping_Hs_m": (0.01, 30.0),
            "seakeeping_Tp_s": (0.2, 40.0),
            "seakeeping_heading_deg": (-360.0, 360.0),
            "current_speed_kn": (0.0, 20.0),
            "current_dir_deg": (-360.0, 360.0),
            "wind_speed_kn": (0.0, 120.0),
            "wind_dir_deg": (-360.0, 360.0),
            "cpp_slew_time_s": (1.0, 120.0),
            "cpp_ahead_pitch_deg": (-10.0, 55.0),
            "cpp_astern_pitch_deg": (-55.0, 10.0),
            "twin_diff_rpm_pct": (-100.0, 100.0),
            "rudder_jam_deg": (-45.0, 45.0),
            "bridge_x_over_L": (-0.5, 0.5),
            "fin_damping_factor": (1.0, 5.0),
        }
        for fk, (lo_f, hi_f) in fossen_num_bounds.items():
            if payload.get(fk) is not None:
                _validate_finite(payload[fk], fk, lo=lo_f, hi=hi_f)
        with sess._lock:
            for k in tuple(sess._fossen_opts.keys()):
                if k in payload:
                    sess._fossen_opts[k] = payload[k]
            sess._fossen_cache = (None, {"available": False})
        return sess.snapshot()

    @app.post("/api/fossen/crash_stop")
    def fossen_crash_stop(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        if payload.get("astern_rpm_ratio") is not None:
            _validate_finite(payload["astern_rpm_ratio"], "astern_rpm_ratio", lo=0.05, hi=1.5, strictly_pos=True)
        if payload.get("rudder_hold_deg") is not None:
            _validate_finite(payload["rudder_hold_deg"], "rudder_hold_deg", lo=-45.0, hi=45.0)
        if payload.get("cpp_slew_time_s") is not None:
            _validate_finite(payload["cpp_slew_time_s"], "cpp_slew_time_s", lo=1.0, hi=120.0, strictly_pos=True)
        with sess._lock:
            if "machinery_mode" in payload:
                req_mm = str(payload["machinery_mode"])
                kind_cur = str(sess.blade_inputs.get("kind") or "fpp").strip().lower()
                if sess.blade_result is not None:
                    kind_cur = str(getattr(sess.blade_result.spec, "kind", kind_cur) or kind_cur).strip().lower()
                if req_mm == "cpp_slew" and kind_cur != "cpp":
                    req_mm = "auto"
                sess._fossen_opts["machinery_mode"] = req_mm
            if "astern_rpm_ratio" in payload and payload["astern_rpm_ratio"] is not None:
                sess._fossen_opts["astern_rpm_ratio"] = float(payload["astern_rpm_ratio"])
            if "rudder_hold_deg" in payload and payload["rudder_hold_deg"] is not None:
                sess._fossen_opts["rudder_hold_deg"] = float(payload["rudder_hold_deg"])
            for ck_cs in ("cpp_slew_time_s", "cpp_ahead_pitch_deg", "cpp_astern_pitch_deg"):
                if ck_cs in payload:
                    sess._fossen_opts[ck_cs] = float(payload[ck_cs]) if payload[ck_cs] is not None else None
            sess._fossen_cache = (None, {"available": False})
        return sess.snapshot()

    @app.post("/api/fossen/autopilot")
    def fossen_autopilot(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        ap_bounds = {
            "current_speed_kn": (0.0, 20.0),
            "current_dir_deg": (-360.0, 360.0),
            "wind_speed_kn": (0.0, 120.0),
            "wind_dir_deg": (-360.0, 360.0),
            "cpp_slew_time_s": (1.0, 120.0),
            "cpp_ahead_pitch_deg": (-10.0, 55.0),
            "cpp_astern_pitch_deg": (-55.0, 10.0),
            "twin_diff_rpm_pct": (-100.0, 100.0),
            "rudder_jam_deg": (-45.0, 45.0),
            "bridge_x_over_L": (-0.5, 0.5),
            "fin_damping_factor": (1.0, 5.0),
        }
        for ak, (lo_a, hi_a) in ap_bounds.items():
            if payload.get(ak) is not None:
                _validate_finite(payload[ak], ak, lo=lo_a, hi=hi_a)
        with sess._lock:
            if "mission_id" in payload:
                sess._fossen_opts["autopilot_mission_id"] = str(payload["mission_id"])
                if str(payload["mission_id"]) != "custom" and "waypoints_over_L" not in payload:
                    sess._fossen_opts["autopilot_waypoints_over_L"] = None
            if "waypoints_over_L" in payload:
                sess._fossen_opts["autopilot_waypoints_over_L"] = payload["waypoints_over_L"]
            for k in ("current_speed_kn", "current_dir_deg", "wind_speed_kn", "wind_dir_deg"):
                if k in payload and payload[k] is not None:
                    sess._fossen_opts[k] = float(payload[k])
            if "cpp_mode" in payload:
                sess._fossen_opts["cpp_mode"] = str(payload["cpp_mode"]) if payload["cpp_mode"] else None
                if payload.get("cpp_mode") in ("combinator", "pto_constant_rpm"):
                    sess.blade_inputs["cpp_control_mode"] = str(payload["cpp_mode"])
                    sess._blade_ser_cache = (None, {})
            if "twin_diff_rpm_pct" in payload and payload["twin_diff_rpm_pct"] is not None:
                _validate_finite(payload["twin_diff_rpm_pct"], "twin_diff_rpm_pct", lo=-100.0, hi=100.0)
                sess._fossen_opts["twin_diff_rpm_pct"] = float(payload["twin_diff_rpm_pct"])
            if "rudder_jam_deg" in payload:
                if payload["rudder_jam_deg"] is not None:
                    _validate_finite(payload["rudder_jam_deg"], "rudder_jam_deg", lo=-45.0, hi=45.0)
                    sess._fossen_opts["rudder_jam_deg"] = float(payload["rudder_jam_deg"])
                else:
                    sess._fossen_opts["rudder_jam_deg"] = None
            sess._fossen_cache = (None, {"available": False})
        return sess.snapshot()

    @app.post("/api/fossen/seakeeping")
    def fossen_seakeeping(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        if payload.get("Hs_m") is not None:
            _validate_finite(payload["Hs_m"], "Hs_m", lo=0.01, hi=30.0, strictly_pos=True)
        if payload.get("Tp_s") is not None:
            _validate_finite(payload["Tp_s"], "Tp_s", lo=0.2, hi=40.0, strictly_pos=True)
        if payload.get("active_heading_deg") is not None:
            _validate_finite(payload["active_heading_deg"], "active_heading_deg", lo=-360.0, hi=360.0)
        with sess._lock:
            if "criteria_id" in payload:
                sess._fossen_opts["seakeeping_criteria"] = str(payload["criteria_id"])
            if "Hs_m" in payload and payload["Hs_m"] is not None:
                sess._fossen_opts["seakeeping_Hs_m"] = float(payload["Hs_m"])
            if "Tp_s" in payload and payload["Tp_s"] is not None:
                sess._fossen_opts["seakeeping_Tp_s"] = float(payload["Tp_s"])
            if "active_heading_deg" in payload and payload["active_heading_deg"] is not None:
                sess._fossen_opts["seakeeping_heading_deg"] = float(payload["active_heading_deg"])
            for sk_opt in ("polar_mode", "seakeeping_solver_tier"):
                if sk_opt in payload and payload[sk_opt]:
                    sess._fossen_opts[sk_opt] = str(payload[sk_opt])
            if "polar_target" in payload and payload["polar_target"]:
                pt_s = str(payload["polar_target"]).strip().lower()
                sess._fossen_opts["polar_mode"] = "shol_flight_deck" if "shol" in pt_s else "hull_stanag"
            if "shol_enabled" in payload and payload["shol_enabled"] is not None:
                sess._fossen_opts["shol_enabled"] = bool(payload["shol_enabled"])
            if "fin_stabilizer_enabled" in payload and payload["fin_stabilizer_enabled"] is not None:
                sess._fossen_opts["fin_stabilizer_enabled"] = bool(payload["fin_stabilizer_enabled"])
            if "bridge_x_over_L" in payload and payload["bridge_x_over_L"] is not None:
                _validate_finite(payload["bridge_x_over_L"], "bridge_x_over_L", lo=-0.5, hi=0.5)
                sess._fossen_opts["bridge_x_over_L"] = float(payload["bridge_x_over_L"])
            if "helideck_xyz" in payload:
                sess._fossen_opts["helideck_xyz"] = payload["helideck_xyz"]
            sess._fossen_cache = (None, {"available": False})
        return sess.snapshot()

    @app.post("/api/fossen/export")
    def fossen_export(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        from hullres import fossen as fos_mod

        fmt = str(payload.get("format") or "python").strip().lower()
        dest_raw = payload.get("dest_path")
        workspace_only = bool(payload.get("workspace_only", False))
        open_after = bool(payload.get("open_after", False))

        f_data = fos_mod.extract_fossen_model(
            sess,
            scale_mode=str(payload.get("scale_mode") or sess._fossen_opts.get("scale_mode") or "active"),
            gyradius_r44_over_B=float(sess._fossen_opts.get("r44_over_B") or 0.35),
            gyradius_r55_over_L=float(sess._fossen_opts.get("r55_over_L") or 0.25),
            gyradius_r66_over_L=float(sess._fossen_opts.get("r66_over_L") or 0.25),
            omega_enc_override=sess._fossen_opts.get("omega_enc"),
            include_stations=True,
            machinery_mode=str(sess._fossen_opts.get("machinery_mode") or "auto"),
            astern_rpm_ratio=float(sess._fossen_opts.get("astern_rpm_ratio") or 0.72),
            rudder_hold_deg=float(sess._fossen_opts.get("rudder_hold_deg") or 0.0),
            seakeeping_criteria=str(sess._fossen_opts.get("seakeeping_criteria") or "nordforsk_merchant"),
            seakeeping_Hs_m=sess._fossen_opts.get("seakeeping_Hs_m"),
            seakeeping_Tp_s=sess._fossen_opts.get("seakeeping_Tp_s"),
            seakeeping_heading_deg=sess._fossen_opts.get("seakeeping_heading_deg"),
            autopilot_mission_id=str(sess._fossen_opts.get("autopilot_mission_id") or "harbor_sbend"),
            autopilot_waypoints_over_L=sess._fossen_opts.get("autopilot_waypoints_over_L"),
            current_speed_kn=float(sess._fossen_opts.get("current_speed_kn") if sess._fossen_opts.get("current_speed_kn") is not None else 0.8),
            current_dir_deg=float(sess._fossen_opts.get("current_dir_deg") if sess._fossen_opts.get("current_dir_deg") is not None else 90.0),
            wind_speed_kn=float(sess._fossen_opts.get("wind_speed_kn") if sess._fossen_opts.get("wind_speed_kn") is not None else 12.0),
            wind_dir_deg=float(sess._fossen_opts.get("wind_dir_deg") if sess._fossen_opts.get("wind_dir_deg") is not None else 135.0),
        )
        if not f_data.get("available"):
            raise HTTPException(status_code=400, detail=str(f_data.get("reason") or "Load a hull before exporting Fossen parameters"))

        stem = st_mod.safe_name(str(f_data.get("vessel_name") or "adriti_vessel"), 28).replace("-", "_")
        if not stem or stem[0].isdigit():
            stem = f"vessel_{stem}"
        ws_fossen_dir = sess.work_dir() / "fossen_python"
        ws_fossen_dir.mkdir(parents=True, exist_ok=True)

        if fmt == "bundle" or workspace_only:
            target_dir = Path(str(dest_raw)) if dest_raw else ws_fossen_dir
            if fmt == "bundle" and not dest_raw and not workspace_only:
                picked_d = _native_windows_dialog("folder", "Select Folder for Python Fossen 6-DOF Bundle", str(sess.prj.base_dir))
                if not picked_d:
                    return {"ok": False, "canceled": True}
                target_dir = Path(picked_d) / f"{stem}_fossen_python"
            files = fos_mod.export_fossen_bundle(f_data, target_dir)
            if open_after and platform.system() == "Windows" and Path(files["directory"]).is_dir():
                os.startfile(files["directory"])  # type: ignore[attr-defined]
            return {"ok": True, "canceled": False, "saved_path": files["python_sim"], "files": files}

        ext_map = {
            "python": (".py", f"{stem}_fossen_6dof.py", "Python 6-DOF Simulator (*.py)|*.py|All files (*.*)|*.*", fos_mod.export_fossen_python_sim),
            "matlab": (".m", f"{stem}_fossen_mss.m", "MATLAB Fossen MSS Vessel (*.m)|*.m|All files (*.*)|*.*", fos_mod.export_fossen_matlab_mss),
            "json": (".json", f"{stem}_fossen_params.json", "JSON Parameters (*.json)|*.json|All files (*.*)|*.*", fos_mod.export_fossen_json),
            "yaml": (".yaml", f"{stem}_fossen_params.yaml", "YAML Parameters (*.yaml)|*.yaml|All files (*.*)|*.*", fos_mod.export_fossen_yaml),
            "npz": (".npz", f"{stem}_fossen_matrices.npz", "NumPy Compressed Matrices (*.npz)|*.npz|All files (*.*)|*.*", fos_mod.export_fossen_npz),
        }
        ext, def_name, f_spec, fn_writer = ext_map.get(fmt, ext_map["python"])
        if not dest_raw:
            picked = _native_windows_dialog("save", f"Export Fossen 6-DOF ({def_name})", str(ws_fossen_dir), f_spec, default_name=def_name)
            if not picked:
                return {"ok": False, "canceled": True}
            dest_raw = picked if str(picked).lower().endswith(ext) else f"{picked}{ext}"

        saved = fn_writer(f_data, str(dest_raw))
        # Also mirror into workspace fossen_python/ so Tab 5 Reports Hub always finds the latest Python deliverables
        with contextlib.suppress(Exception):
            fos_mod.export_fossen_bundle(f_data, ws_fossen_dir)
        if open_after and platform.system() == "Windows" and saved.parent.is_dir():
            os.startfile(str(saved.parent))  # type: ignore[attr-defined]
        return {"ok": True, "canceled": False, "saved_path": str(saved), "filename": saved.name}

    @app.post("/api/fossen/create_maneuvering_study")
    def fossen_create_maneuvering_study(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        if sess.prj.hull is None:
            raise HTTPException(status_code=400, detail="Load a hull before creating a maneuvering study")
        study_mode = str(payload.get("mode") or "combined").strip().lower()
        is_model = float(sess.prj.scale_ratio or 1.0) <= 1.5 and float(sess.prj.L or 3.0) < 12.0
        unit = "m/s" if is_model else "kn"
        sp_val = round(float(sess.prj.speed_ms if is_model else sess.prj.speed_ms / 0.514444), 4)
        rows: List[Dict[str, Any]] = []
        if study_mode in ("drift", "combined"):
            for beta in (0.0, 2.0, 4.0, 8.0, 12.0):
                rows.append({"label": f"Steady Drift beta={beta:g} deg", "speed": sp_val, "drift_deg": beta, "yaw_rate_r_prime": 0.0})
        if study_mode in ("rotating_arm", "combined"):
            for rp_val in (0.12, 0.24, 0.35):
                rows.append({"label": f"Steady Rotating-Arm MRF r'={rp_val:.2f}", "speed": sp_val, "drift_deg": 0.0, "yaw_rate_r_prime": rp_val})
        st_title = (
            "Fossen Steady Drift + Rotating-Arm MRF Identification"
            if study_mode == "combined"
            else ("Fossen Steady Static-Drift CFD" if study_mode == "drift" else "Fossen Steady Rotating-Arm MRF CFD")
        )
        cfg = sess.prj.to_cfg()
        cfg.setdefault("domain", {})["symmetry"] = "full"
        st_obj = st_mod.new_study(cfg, st_title, "table", "single", rows, unit=unit)
        root_st = st_mod.study_root(sess.work_dir())
        d = root_st / st_mod.safe_name(st_obj["name"])
        st_mod.save(d, st_obj)
        sess.active_study_dir = d
        sess._studies_dirty = True
        return {"ok": True, "study_path": str(d), "study_name": st_title, "n_designs": len(rows), "state": sess.snapshot()}

    # ------------------------------------------------------------------ Studio 4: Studies & SQLite Run DB
    @app.post("/api/studies/create")
    def studies_create(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        if sess.prj.hull is None:
            raise HTTPException(status_code=400, detail="Load a hull before creating a parametric study")
        name = str(payload.get("name") or "Speed Matrix")
        kind = str(payload.get("kind") or "speeds")
        run_kind = str(payload.get("run") or "single")
        unit = str(payload.get("unit") or "kn")
        if kind == "speeds":
            raw_sp = payload.get("speeds") or [8, 10, 12, 14]
            if isinstance(raw_sp, str):
                vals = [float(x) for x in raw_sp.replace(";", ",").split(",") if x.strip()]
            else:
                vals = [float(x) for x in raw_sp]
            rows = st_mod.speed_rows(vals)
        elif kind == "hulls":
            h_list = payload.get("hulls") or []
            if isinstance(h_list, str):
                h_list = [x.strip() for x in h_list.replace("|", "\n").splitlines() if x.strip()]
            rows = [{"hull_file": str(hp)} for hp in h_list if str(hp).strip()]
        else:
            rows = list(payload.get("rows") or [])
        try:
            cfg = sess.prj.to_cfg()
            st_obj = st_mod.new_study(cfg, name, kind, run_kind, rows, unit=unit)
            root_st = st_mod.study_root(sess.work_dir())
            d = root_st / st_mod.safe_name(st_obj["name"])
            st_mod.save(d, st_obj)
            sess.active_study_dir = d
            sess._studies_dirty = True
            return sess.snapshot()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/studies/select")
    def studies_select(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        p_str = payload.get("path")
        if p_str and Path(p_str).is_dir():
            sess.active_study_dir = Path(p_str)
            sess._studies_dirty = True
        return sess.snapshot()

    @app.post("/api/studies/action")
    def studies_action(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        try:
            return sess.studies_action(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/studies/report")
    def studies_build_report() -> Dict[str, Any]:
        if not sess.active_study_dir or not (sess.active_study_dir / "study.json").is_file():
            raise HTTPException(status_code=400, detail="Select or create a study first")
        s_meta = st_mod.load(sess.active_study_dir)
        rows = st_mod.collect(sess.active_study_dir, s_meta, sess.get_run_queue())
        from hullres import study_report

        out = study_report.build(sess.active_study_dir, s_meta, rows)
        sess._studies_dirty = True
        return {"ok": True, "files": {k: str(v) for k, v in (out or {}).items() if v}, "state": sess.snapshot()}

    @app.post("/api/blade/build_dossier")
    def blade_build_dossier() -> Dict[str, Any]:
        if sess.blade_result is None:
            raise HTTPException(status_code=400, detail="Synthesize or load a 3D Propulsor first")
        from hullres.blade import dossier as _dos

        out_d = sess.blade_out_dir()
        files_d = _dos.generate_dossier(sess.blade_result, out_d)
        sess.blade_result.cad_files.update(files_d)
        sess._blade_ser_cache = (None, {})
        return {"ok": True, "files": {k: str(v) for k, v in files_d.items() if v}, "state": sess.snapshot()}

    @app.post("/api/reports/build_unified")
    def reports_build_unified() -> Dict[str, Any]:
        from . import unified_report

        files_u = unified_report.build_unified_report(sess, ensure_subreports=True)
        return {"ok": True, "files": files_u, "state": sess.snapshot()}

    @app.post("/api/reports/export_single")
    def reports_export_single(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        from . import unified_report

        src_raw = str(payload.get("source_path") or "").strip()
        if not src_raw:
            raise HTTPException(status_code=400, detail="Missing source_path")
        src_p = Path(src_raw)
        if not src_p.is_file():
            cand_p = sess._reroot_portable_path(src_raw, want_dir=False)
            if cand_p.is_file():
                src_p = cand_p
        src_p = local_file(sess, src_p)
        if not src_p.is_file():
            raise HTTPException(status_code=404, detail=f"Report file not found: {src_raw}")

        dest_raw = payload.get("dest_path")
        suggested = str(payload.get("suggested_name") or src_p.name).strip() or src_p.name
        if not dest_raw:
            ext = src_p.suffix.lower()
            filter_map = {
                ".html": "Standalone Interactive HTML (*.html)|*.html|All files (*.*)|*.*",
                ".htm": "Standalone Interactive HTML (*.html)|*.html|All files (*.*)|*.*",
                ".pdf": "PDF Engineering Report (*.pdf)|*.pdf|All files (*.*)|*.*",
                ".pptx": "PowerPoint Slide Deck (*.pptx)|*.pptx|All files (*.*)|*.*",
                ".xlsx": "Excel Workbook (*.xlsx)|*.xlsx|All files (*.*)|*.*",
                ".csv": "CSV Data Table (*.csv)|*.csv|All files (*.*)|*.*",
                ".json": "JSON Report (*.json)|*.json|All files (*.*)|*.*",
            }
            f_spec = filter_map.get(ext, f"{ext.upper().lstrip('.')} File (*{ext})|*{ext}|All files (*.*)|*.*")
            init_dir = str(sess.work_dir() / EXPORT_DIR) if (sess.work_dir() / EXPORT_DIR).is_dir() else str(sess.prj.base_dir)
            picked = _native_windows_dialog(
                "save",
                f"Export Report File As ({suggested})",
                init_dir,
                f_spec,
                default_name=suggested,
            )
            if not picked:
                return {"ok": False, "canceled": True}
            dest_raw = picked
            if ext and not str(dest_raw).lower().endswith(ext):
                dest_raw = f"{dest_raw}{ext}"

        res_exp = unified_report.export_single_report_file(sess, src_p, str(dest_raw))
        return {**res_exp, "canceled": False}

    @app.post("/api/reports/export_bundle")
    def reports_export_bundle(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        from . import unified_report

        mode = str(payload.get("mode") or "folder").strip().lower()
        scope = str(payload.get("scope") or "all").strip().lower()
        dest_raw = payload.get("dest_path")
        open_after = bool(payload.get("open_after", False))
        prj_slug = unified_report._safe_slug(sess.prj.project_name or sess.work_dir().name or "project")

        if mode == "workspace_hub":
            hub_dir = sess.work_dir() / EXPORT_DIR
            res = unified_report.export_reports_to_folder(sess, hub_dir, scope=scope, ensure_unified=True)
            if open_after and platform.system() == "Windows" and hub_dir.is_dir():
                os.startfile(str(hub_dir))  # type: ignore[attr-defined]
            return {**res, "canceled": False, "state": sess.snapshot()}

        if mode == "zip":
            if not dest_raw:
                suffix_lbl = "HTML_Only" if scope == "html_only" else ("All_Reports_HTML_PDF" if scope == "all" else f"{scope}_Reports")
                picked = _native_windows_dialog(
                    "save",
                    "Export Reports & HTML Bundle (.zip)",
                    str(sess.prj.base_dir),
                    "ZIP Archive (*.zip)|*.zip|All files (*.*)|*.*",
                    default_name=f"{prj_slug}_{suffix_lbl}.zip",
                )
                if not picked:
                    return {"ok": False, "canceled": True}
                dest_raw = picked if str(picked).lower().endswith(".zip") else f"{picked}.zip"
            res = unified_report.export_reports_to_zip(sess, str(dest_raw), scope=scope, ensure_unified=True)
            if open_after and platform.system() == "Windows" and Path(res["folder"]).is_dir():
                os.startfile(res["folder"])  # type: ignore[attr-defined]
            return {**res, "canceled": False, "state": sess.snapshot()}

        # Default mode == "folder": export all HTML + PDF + companion report files side-by-side in one folder
        if not dest_raw:
            picked_dir = _native_windows_dialog(
                "folder",
                "Select Folder to Export HTML & Engineering Report Files",
                str(sess.prj.base_dir),
            )
            if not picked_dir:
                return {"ok": False, "canceled": True}
            # Place inside a clean subfolder unless user selected an empty or already-named reports folder
            p_dir = Path(picked_dir)
            if any(p_dir.iterdir()) and not p_dir.name.lower().endswith(("reports", "exported_reports")):
                dest_raw = str(p_dir / f"{prj_slug}_Exported_Reports")
            else:
                dest_raw = str(p_dir)

        res = unified_report.export_reports_to_folder(sess, str(dest_raw), scope=scope, ensure_unified=True)
        if open_after and platform.system() == "Windows" and Path(res["exported_dir"]).is_dir():
            os.startfile(res["exported_dir"])  # type: ignore[attr-defined]
        return {**res, "canceled": False, "state": sess.snapshot()}

    @app.get("/api/reports/download_zip")
    def reports_download_zip(scope: str = Query(default="all")) -> FileResponse:
        from . import unified_report

        prj_slug = unified_report._safe_slug(sess.prj.project_name or sess.work_dir().name or "project")
        tmp_zip = sess.work_dir() / "report" / f"{prj_slug}_{scope}_reports_export.zip"
        unified_report.export_reports_to_zip(sess, tmp_zip, scope=scope, ensure_unified=True)
        return FileResponse(str(tmp_zip), filename=tmp_zip.name, media_type="application/zip")

    @app.api_route("/api/file_preview", methods=["GET", "HEAD"])
    def file_preview(request: Request, path: str = Query(...)) -> Response:
        fp = Path(path)
        if not fp.is_file():
            fp = sess._reroot_portable_path(path, want_dir=False)
        fp = local_file(sess, fp)
        if not fp.is_file():
            raise HTTPException(status_code=404, detail="Preview file not found")
        ext = fp.suffix.lower()
        mtype: Optional[str] = None
        if ext in (".html", ".htm"):
            from . import unified_report

            payload = unified_report.make_html_self_contained(fp)
            return Response(
                content=b"" if request.method == "HEAD" else payload,
                media_type="text/html; charset=utf-8",
                headers={"Content-Disposition": "inline", "Content-Length": str(len(payload))},
            )
        elif ext == ".pdf":
            mtype = "application/pdf"
        elif ext == ".png":
            mtype = "image/png"
        return FileResponse(str(fp), media_type=mtype, headers={"Content-Disposition": "inline"})

    @app.api_route("/api/files/download", methods=["GET", "HEAD"])
    def file_download(request: Request, path: str = Query(...)) -> Response:
        fp = Path(path)
        if not fp.is_file():
            fp = sess._reroot_portable_path(path, want_dir=False)
        fp = local_file(sess, fp)
        if not fp.is_file():
            raise HTTPException(status_code=404, detail=f"File not found: {path}")
        if fp.suffix.lower() in (".html", ".htm"):
            from . import unified_report

            payload = unified_report.make_html_self_contained(fp)
            return Response(
                content=b"" if request.method == "HEAD" else payload,
                media_type="application/octet-stream",
                headers={
                    "Content-Disposition": f'attachment; filename="{fp.name}"',
                    "Content-Length": str(len(payload)),
                },
            )
        return FileResponse(str(fp), filename=fp.name, media_type="application/octet-stream")

    _BLOCKED_OPEN_SUFFIXES = {
        ".exe", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".jse",
        ".wsf", ".wsh", ".py", ".pyw", ".msi", ".lnk", ".scr", ".com", ".hta",
    }

    @app.post("/api/open_path")
    def open_local_path(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        target = payload.get("path")
        if not target:
            raise HTTPException(status_code=404, detail="Path is empty")
        p = Path(str(target))
        if not p.exists():
            cand_d = sess._reroot_portable_path(str(target), want_dir=True)
            cand_f = sess._reroot_portable_path(str(target), want_dir=False)
            p = cand_d if cand_d.exists() else (cand_f if cand_f.exists() else p)
        if not p.is_dir() and p.suffix.lower() in _BLOCKED_OPEN_SUFFIXES:
            raise HTTPException(
                status_code=403,
                detail="Executable and script files cannot be launched directly; download or open the containing folder instead.",
            )
        p = local_file(sess, p, folder=True)
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Path does not exist: {target}")
        if platform.system() == "Windows":
            os.startfile(str(p))  # type: ignore[attr-defined]
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])
        return {"opened": str(p)}

    # ------------------------------------------------------------------ Binary 3D Scene Endpoints (HRBS)
    @app.get("/api/mesh/hull")
    def mesh_hull() -> Response:
        data = sess.binary_hull_scene()
        return Response(content=data, media_type="application/octet-stream")

    @app.get("/api/mesh/rotor")
    def mesh_rotor(
        pitch_deg: float = Query(default=0.0),
        helm_deg: float = Query(default=0.0),
        unloaded: bool = Query(default=False),
        cavity: bool = Query(default=True),
        vortices: bool = Query(default=True),
        nozzle: bool = Query(default=True),
    ) -> Response:
        data = sess.binary_rotor_scene(
            pitch_deg=_safe_query_float(pitch_deg, 0.0) or 0.0,
            helm_deg=_safe_query_float(helm_deg, 0.0) or 0.0,
            unloaded=unloaded,
            cavity=cavity,
            vortices=vortices,
            nozzle=nozzle,
        )
        return Response(content=data, media_type="application/octet-stream")

    @app.get("/api/mesh/rotor_baseline")
    def mesh_rotor_baseline(
        pitch_deg: float = Query(default=0.0),
        helm_deg: float = Query(default=0.0),
        cavity: bool = Query(default=True),
        vortices: bool = Query(default=True),
        nozzle: bool = Query(default=True),
    ) -> Response:
        data = sess.binary_baseline_rotor_scene(
            pitch_deg=_safe_query_float(pitch_deg, 0.0) or 0.0,
            helm_deg=_safe_query_float(helm_deg, 0.0) or 0.0,
            cavity=cavity,
            vortices=vortices,
            nozzle=nozzle,
        )
        return Response(content=data, media_type="application/octet-stream")

    @app.get("/api/mesh/cfd_post")
    def mesh_cfd_post() -> Response:
        data = sess.binary_cfd_post_scene()
        return Response(content=data, media_type="application/octet-stream")

    @app.get("/api/mesh/cfd_flowfield")
    def mesh_cfd_flowfield(
        mode: str = Query(default="auto"),
        section_pos: Optional[float] = Query(default=None),
        depth_idx: int = Query(default=1),
        mirror: bool = Query(default=True),
        only: str = Query(default="all"),
        vortex_criterion: str = Query(default="q"),
        vortex_level: Optional[float] = Query(default=None),
        suction_level: Optional[float] = Query(default=None),
    ) -> Response:
        data = sess.binary_cfd_flowfield_scene(
            mode=mode,
            section_pos=_safe_query_float(section_pos),
            depth_idx=depth_idx,
            mirror_half=mirror,
            only=only,
            vortex_criterion=vortex_criterion,
            vortex_level=_safe_query_float(vortex_level),
            suction_level=_safe_query_float(suction_level),
        )
        return Response(content=data, media_type="application/octet-stream")

    @app.get("/api/mesh/fluent_preview")
    def mesh_fluent_preview(
        groups: str = Query(default="hull,centre,water"),
        cut_x: Optional[float] = Query(default=None),
        cut_y: Optional[float] = Query(default=None),
        cut_z: Optional[float] = Query(default=None),
        source_mode: str = Query(default="auto"),
    ) -> Response:
        grp_list = [g.strip() for g in str(groups).split(",") if g.strip()]
        data = sess.binary_fluent_mesh_preview(
            grp_list or ["hull", "centre", "water"],
            cut_x=_safe_query_float(cut_x),
            cut_y=_safe_query_float(cut_y),
            cut_z=_safe_query_float(cut_z),
            source_mode=source_mode,
        )
        return Response(content=data, media_type="application/octet-stream")

    # ------------------------------------------------------------------ Real-Time WebSocket Event Stream
    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket) -> None:
        await ws.accept()
        sess.attach_loop(asyncio.get_running_loop())
        q = sess.subscribe()
        try:
            await ws.send_text(json.dumps({"type": "connected", "version": __version__}, allow_nan=False))
            while True:
                ev = await q.get()
                await ws.send_text(json.dumps(_json_safe(ev), ensure_ascii=False, allow_nan=False))
        except WebSocketDisconnect:
            pass
        finally:
            sess.unsubscribe(q)

    app.include_router(create_studio_router(sess))
    app.include_router(create_recovery_router(sess))
    # ------------------------------------------------------------------ Static Production UI Bundle
    dist_dir = ROOT / "hullres_desktop" / "dist"
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="studio_ui")

    return app


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Adriti Maritime Studio FastAPI Sidecar")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--project", default=None, help="Optional project YAML file to open at startup")
    a = ap.parse_args(argv)

    sess = get_session()
    if a.project and Path(a.project).is_file():
        from . import project_archive

        project_archive.load_project_bundle(sess, a.project, include_results=True)

    app = create_app(sess)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
