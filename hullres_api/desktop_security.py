"""Local desktop transport boundary, shared by WebView2 and the loopback UI."""

import os
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import HTTPException
from starlette.datastructures import Headers
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import PlainTextResponse

from hullres import studies

_TAURI_WEBVIEWS = (
    "http://tauri.localhost",
    "https://tauri.localhost",
    "tauri://localhost",
)
_DEV_WEBVIEWS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


def _allowed_webviews() -> tuple[str, ...]:
    if os.environ.get("HULLRES_TAURI") == "1" and os.environ.get("HULLRES_DEV_CORS") != "1":
        return _TAURI_WEBVIEWS
    return (*_TAURI_WEBVIEWS, *_DEV_WEBVIEWS)


_WEBVIEWS = _allowed_webviews()
_TYPES = set(
    (
        "pdf html htm png jpg jpeg gif webp bmp txt log csv tsv json yaml yml md xml "
        "xlsx xls docx pptx zip amsproj step stp iges igs stl obj ply vtp vtk vtu "
        "vtm glb gltf dat out h5 msh cas trn mp4 webm gif npz npy "
        "3dm usda usdc usd py m pff"
    ).split()
)


def local_file(session, path, *, folder=False):
    p = Path(path).resolve()
    wd = Path(session.work_dir()).resolve()
    roots = [Path(session.root).resolve(), wd, studies.study_root(wd).resolve()]
    base_dir = getattr(getattr(session, "prj", None), "base_dir", None)
    if base_dir is not None:
        roots.append(Path(base_dir).resolve())
    allowed = any(r.parent != r and p.is_relative_to(r) for r in roots)
    if not allowed or (not (folder and p.is_dir()) and p.suffix.lower()[1:] not in _TYPES):
        raise HTTPException(403, "Only project documents, geometry and results can be opened here.")
    return p


class LocalOnly:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        host = headers.get("host", "").lower()
        origin = headers.get("origin")
        try:
            hostname = urlsplit("//" + host).hostname
        except ValueError:
            hostname = None
        webviews = _allowed_webviews()
        is_read_preview = (
            scope["type"] == "http"
            and str(scope.get("method") or "").upper() in ("GET", "HEAD")
            and scope.get("path") in ("/api/file_preview", "/api/files/download")
        )
        origin_absent_or_null = (not origin) or (origin.strip().lower() == "null")
        bad_host = hostname not in ("localhost", "127.0.0.1", "::1", "testserver")
        if is_read_preview and origin_absent_or_null:
            bad_origin = False
            bad_cross_site = False
        else:
            bad_origin = bool(origin) and origin not in (*webviews, "http://" + host, "https://" + host)
            bad_cross_site = origin_absent_or_null and headers.get("sec-fetch-site") == "cross-site"
        if bad_host or bad_origin or bad_cross_site:
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1008})
            return await PlainTextResponse("Local desktop requests only", 403)(scope, receive, send)

        async def guard(message):
            if message["type"] == "http.response.start":
                h = message.setdefault("headers", [])
                h.append((b"x-content-type-options", b"nosniff"))
                if scope["path"] == "/api/file_preview":
                    if any(k == b"content-type" and b"html" in v for k, v in h):
                        h.append(
                            (
                                b"content-security-policy",
                                b"sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' blob:; style-src 'unsafe-inline' http://127.0.0.1:* http://localhost:*; img-src data: blob: http://127.0.0.1:* http://localhost:*; font-src data: http://127.0.0.1:* http://localhost:*; worker-src blob:",
                            )
                        )
            await send(message)

        return await self.app(scope, receive, guard)


def install_local_security(app, sess):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(_allowed_webviews()),
        allow_headers=["Content-Type", "Range"],
        allow_methods=["GET", "HEAD", "POST", "DELETE", "PUT", "PATCH"],
    )
    app.add_middleware(LocalOnly)
