"""Offline Loopback (`127.0.0.1`) FastAPI + Static Asset Host for PropForge Studio."""

from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .router import SafeJSONResponse, create_propforge_router
from .session import PropForgeStudioSession

_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="12" fill="#0b111a"/>'
    '<circle cx="32" cy="32" r="23" fill="none" stroke="#22d3ee" stroke-width="2.2" opacity="0.5"/>'
    '<path d="M32 9 C39 18 40 26 32 32 C24 26 25 18 32 9 Z" fill="#eab308"/>'
    '<path d="M52 44 C41 45 35 40 32 32 C40 28 48 34 52 44 Z" fill="#f59e0b"/>'
    '<path d="M12 44 C16 34 24 28 32 32 C29 40 23 45 12 44 Z" fill="#fbbf24"/>'
    '<circle cx="32" cy="32" r="5.5" fill="#e2e8f0" stroke="#0b111a" stroke-width="2"/>'
    "</svg>"
)


def resolve_static_dir() -> Path:
    """Resolve `studio/static` directory in both standard source/wheel installs and PyInstaller `_MEIPASS`."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        cand = Path(meipass) / "propforge" / "studio" / "static"
        if cand.is_dir():
            return cand
    return Path(__file__).resolve().parent / "static"


def create_studio_app(
    session: Optional[PropForgeStudioSession] = None,
    *,
    initial_preset: str = "high_skew_5blade_merchant",
) -> Tuple[FastAPI, PropForgeStudioSession]:
    """Create the offline `127.0.0.1` PropForge Studio FastAPI application."""
    sess = session if session is not None else PropForgeStudioSession(initial_preset=initial_preset)
    static_dir = resolve_static_dir()

    app = FastAPI(
        title="PropForge Studio",
        version="0.1.0",
        default_response_class=SafeJSONResponse,
        docs_url=None,
        redoc_url=None,
    )
    app.include_router(create_propforge_router(sess))
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/favicon.ico", include_in_schema=False)
    def get_favicon() -> Response:
        return Response(content=_FAVICON_SVG, media_type="image/svg+xml")

    @app.get("/", include_in_schema=False)
    def get_index() -> FileResponse:
        return FileResponse(
            str(static_dir / "index.html"),
            headers={"Cache-Control": "no-store"},
        )

    return app, sess


def find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class BackgroundUvicornServer:
    """Non-blocking background Uvicorn server bound strictly to `127.0.0.1` for `pywebview` desktop hosting."""

    def __init__(self, app: FastAPI, host: str = "127.0.0.1", port: Optional[int] = None) -> None:
        self.host = host
        self.port = int(port if port is not None else find_free_loopback_port())
        config = uvicorn.Config(app, host=self.host, port=self.port, log_level="warning", access_log=False)
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name="propforge-uvicorn", daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, timeout_s: float = 5.0) -> str:
        self._thread.start()
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if getattr(self._server, "started", False):
                return self.base_url
            time.sleep(0.02)
        raise RuntimeError(f"PropForge Studio loopback server failed to bind {self.base_url} within {timeout_s}s")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=2.0)


def run_studio_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8050,
    initial_preset: str = "high_skew_5blade_merchant",
) -> None:
    """Run PropForge Studio synchronously on `http://127.0.0.1:8050` (`propforge serve`)."""
    app, _ = create_studio_app(initial_preset=initial_preset)
    uvicorn.run(app, host=host, port=int(port), log_level="info")
