"""Standalone Dark-Mode Windows Desktop Host (`pywebview` + `edgechromium` WebView2) & `< 3s` Smoke Test.

Obeys AGENTS.md Section 5:
- Uses `pywebview` (BSD-3-Clause) on Windows (`edgechromium` WebView2 backend), zero browser URL bar, 100% offline.
- Exposes `StudioDesktopAPI` Python-JS bridge for native Windows Open/Save-As file dialogs (`*.propforge.json`,
  `*.3dm`, `*.stl`, `*.obj`).
- Never calls a blocking `webview.start()` without an automated teardown timer under `--smoke-test`; verifies
  Python-JS bridge + WebGL2 context + all 5 GLSL engineering shaders, writes a JSON health receipt, and auto-closes
  cleanly in `< 3 seconds` returning exit code `0`.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .server import BackgroundUvicornServer, create_studio_app
from .session import PropForgeStudioSession


class StudioDesktopAPI:
    """Python-JS desktop bridge exposed to `window.pywebview.api` inside PropForge Studio."""

    def __init__(
        self,
        session: PropForgeStudioSession,
        *,
        smoke_event: Optional[threading.Event] = None,
        smoke_Box: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._session = session
        self._window: Any = None
        self._smoke_event = smoke_event
        self._smoke_box = smoke_Box if smoke_Box is not None else {}

    def attach_window(self, window: Any) -> None:
        self._window = window

    def ping(self) -> Dict[str, Any]:
        """Verify live Python <-> JavaScript desktop bridge roundtrip."""
        return {
            "ok": True,
            "bridge": "StudioDesktopAPI",
            "app": "PropForge Studio",
            "backend": "edgechromium",
            "offline": True,
        }

    def report_smoke_health(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Receive WebGL2 + 5-GLSL-shader compilation health report from frontend during `--smoke-test`."""
        self._smoke_box["report"] = dict(payload or {})
        self._smoke_box["received_at"] = time.perf_counter()
        if self._smoke_event is not None:
            self._smoke_event.set()
        return {"ack": True}

    def open_project_dialog(self) -> Dict[str, Any]:
        """Open native Windows file dialog for `*.propforge.json` / `*.yaml` and load into session."""
        import webview

        if self._window is None:
            return {"cancelled": True}
        result = self._window.create_file_dialog(
            webview.OPEN_DIALOG,
            allow_multiple=False,
            file_types=("PropForge Project (*.propforge.json;*.json;*.yaml;*.yml)", "All files (*.*)"),
        )
        if not result:
            return {"cancelled": True}
        chosen = Path(result[0] if isinstance(result, (list, tuple)) else str(result))
        from propforge.schema import PropellerSpec

        spec = PropellerSpec.load(chosen)
        state = self._session.load_spec_dict(spec.model_dump(mode="json"))
        return {"cancelled": False, "path": str(chosen), "state": state}

    def save_project_dialog(self) -> Dict[str, Any]:
        """Open native Windows Save-As dialog for `*.propforge.json`."""
        import webview

        if self._window is None:
            return {"cancelled": True}
        stem = self._session.spec.preset_id or "propforge_design"
        result = self._window.create_file_dialog(
            webview.SAVE_DIALOG,
            save_filename=f"{stem}.propforge.json",
            file_types=("PropForge Project (*.propforge.json;*.json)", "YAML Spec (*.yaml)"),
        )
        if not result:
            return {"cancelled": True}
        chosen = Path(result[0] if isinstance(result, (list, tuple)) else str(result))
        self._session.spec.save(chosen)
        return {"cancelled": False, "path": str(chosen)}

    def export_3dm_dialog(self) -> Dict[str, Any]:
        """Open native Windows Save-As dialog for clocked-seam Rhino NURBS `*.3dm` export."""
        import webview

        if self._window is None:
            return {"cancelled": True}
        stem = self._session.spec.preset_id or "propforge_rotor"
        result = self._window.create_file_dialog(
            webview.SAVE_DIALOG,
            save_filename=f"{stem}_clocked_nurbs.3dm",
            file_types=("Rhino 3D NURBS (*.3dm)",),
        )
        if not result:
            return {"cancelled": True}
        chosen = Path(result[0] if isinstance(result, (list, tuple)) else str(result))
        rep = self._session.export_3dm_to_path(chosen)
        return {"cancelled": False, "path": str(chosen), "report": rep}

    def export_stl_dialog(self) -> Dict[str, Any]:
        """Open native Windows Save-As dialog for multi-solid named CFD `*.stl` export."""
        import webview

        if self._window is None:
            return {"cancelled": True}
        stem = self._session.spec.preset_id or "propforge_rotor"
        result = self._window.create_file_dialog(
            webview.SAVE_DIALOG,
            save_filename=f"{stem}_named_cfd.stl",
            file_types=("Multi-Solid Named CFD STL (*.stl)",),
        )
        if not result:
            return {"cancelled": True}
        chosen = Path(result[0] if isinstance(result, (list, tuple)) else str(result))
        rep = self._session.export_stl_to_path(chosen)
        return {"cancelled": False, "path": str(chosen), "report": rep}


def launch_studio_desktop(
    *,
    smoke_test: bool = False,
    receipt_path: Optional[Path] = None,
    initial_preset: str = "high_skew_5blade_merchant",
) -> int:
    """Launch PropForge Studio native Windows desktop window (`pywebview` `edgechromium`)."""
    import webview

    app, session = create_studio_app(initial_preset=initial_preset)
    server = BackgroundUvicornServer(app, host="127.0.0.1")
    base_url = server.start()
    target_url = f"{base_url}/?desktop=1" + ("&smoke=1" if smoke_test else "")

    smoke_event = threading.Event()
    smoke_box: Dict[str, Any] = {}
    desktop_api = StudioDesktopAPI(session, smoke_event=smoke_event, smoke_Box=smoke_box)

    window = webview.create_window(
        title="PropForge Studio — Parametric Marine Propulsion CAD & Optimization",
        url=target_url,
        js_api=desktop_api,
        width=1600,
        height=980,
        min_size=(1180, 740),
        background_color="#0b111a",
        text_select=False,
    )
    desktop_api.attach_window(window)

    t_window_open = time.perf_counter()

    def _smoke_supervisor() -> None:
        # Wait up to 2.4s for JS bridge + WebGL2 + 5-GLSL-shader health receipt, then destroy window (< 3.0s guarantee!)
        smoke_event.wait(timeout=2.4)
        time.sleep(0.05)
        try:
            window.destroy()
        except Exception:
            pass

    try:
        if smoke_test:
            webview.start(_smoke_supervisor, gui="edgechromium", debug=False)
        else:
            webview.start(gui="edgechromium", debug=False)
    finally:
        window_elapsed_s = time.perf_counter() - t_window_open
        server.stop()
        session._dag.clear_cache()

    if not smoke_test:
        return 0

    rep = smoke_box.get("report") or {}
    bridge_ok = bool(rep.get("bridge_ok", False))
    webgl2_ok = bool(rep.get("webgl2_ok", False))
    shaders_ok = bool(rep.get("all_5_shaders_compiled", False))
    mesh_loaded = bool(rep.get("mesh_triangles", 0) > 0)
    passed = bool(bridge_ok and webgl2_ok and shaders_ok and mesh_loaded and window_elapsed_s < 3.0)

    out_receipt = receipt_path if receipt_path is not None else (Path(tempfile.gettempdir()) / "propforge_smoke_receipt.json")
    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt_doc = {
        "passed": passed,
        "window_elapsed_s": round(window_elapsed_s, 3),
        "bridge_ok": bridge_ok,
        "webgl2_ok": webgl2_ok,
        "all_5_shaders_compiled": shaders_ok,
        "compiled_shaders": rep.get("compiled_shaders", []),
        "gl_renderer": rep.get("gl_renderer", ""),
        "mesh_triangles": rep.get("mesh_triangles", 0),
        "errors": rep.get("errors", []),
    }
    out_receipt.write_text(json.dumps(receipt_doc, indent=2), encoding="utf-8")
    print(json.dumps(receipt_doc, indent=2))
    return 0 if passed else 1
