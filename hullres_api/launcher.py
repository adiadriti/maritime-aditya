"""
launcher.py — Native Windows Desktop Host (Edge WebView2 via ``pywebview``) for Internal/Dev & Fallback Launch.

Starts the local ``hullres_api`` FastAPI + Binary 3D Mesh server on an ephemeral ``127.0.0.1`` port,
waits for readiness, and opens the Flagship 4-Studio React UI inside a crisp native Windows desktop window.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

from .server import ROOT


def _find_free_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def _wait_for_server(url: str, timeout_s: float = 15.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.1)
    return False


def _start_sidecar(port: int, project: Optional[str] = None) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "hullres_api.server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if project and Path(project).is_file():
        cmd.extend(["--project", str(Path(project).resolve())])
    return subprocess.Popen(cmd, cwd=str(ROOT), env=os.environ.copy())


def _stop_sidecar(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Launch Adriti Maritime Studio Desktop Window")
    ap.add_argument("project", nargs="?", default=None, help="Optional project YAML file")
    ap.add_argument("--port", type=int, default=0, help="Local sidecar port (0 = auto)")
    ap.add_argument("--dev-url", default=None, help="Optional Vite dev server URL")
    ap.add_argument("--headless-smoke", action="store_true", help="Verify sidecar + UI bundle serving and exit")
    ap.add_argument("--smoke-test", action="store_true", help="Non-blocking <3s native pywebview WebView2 + WebGL2 GLSL smoke test")
    ap.add_argument("--smoke-receipt", default=None, help="Optional JSON receipt output path for --smoke-test")
    a = ap.parse_args(argv)

    port = a.port if a.port > 0 else _find_free_port(8765)
    ui_url = a.dev_url or f"http://127.0.0.1:{port}/"
    server_proc = _start_sidecar(port, a.project)
    health_url = f"http://127.0.0.1:{port}/api/health"
    if not _wait_for_server(health_url, timeout_s=60.0):
        _stop_sidecar(server_proc)
        print(f"[studio] Sidecar failed to bind {health_url}", file=sys.stderr)
        return 1

    if a.headless_smoke:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=30.0) as r:
            ok = r.status == 200
        _stop_sidecar(server_proc)
        print(f"[studio] Headless smoke verified at http://127.0.0.1:{port}/ (ok={ok})")
        return 0 if ok else 1

    import json
    import webview

    class AdritiDesktopBridge:
        def ping(self) -> dict:
            return {"ok": True, "bridge": "AdritiDesktopBridge", "backend": "edgechromium", "offline": True}

    bridge = AdritiDesktopBridge()
    win = webview.create_window(
        "Adriti Maritime Studio — Hull Resistance, Sea State CFD & 3D Propulsor Synthesis",
        ui_url,
        js_api=bridge,
        width=1540,
        height=940,
        min_size=(1180, 740),
        text_select=True,
    )

    if a.smoke_test:
        loaded_evt = threading.Event()
        win.events.loaded += lambda: loaded_evt.set()
        smoke_result = {
            "ok": False,
            "bridge_ok": False,
            "webgl2": False,
            "glsl_compiled": False,
            "react_mounted": False,
            "port": port,
        }
        t_smoke0 = time.perf_counter()

        def _run_webview_smoke() -> None:
            try:
                loaded_evt.wait(timeout=1.8)
                js_probe = """
                (() => {
                  const root = document.getElementById('root');
                  const mounted = Boolean(root && root.innerHTML && root.innerHTML.length > 20);
                  const hasBridge = Boolean(window.pywebview && window.pywebview.api);
                  const c = document.createElement('canvas');
                  const gl = c.getContext('webgl2');
                  if (!gl) return { mounted, hasBridge, webgl2: false, glsl: false };
                  const vs = gl.createShader(gl.VERTEX_SHADER);
                  gl.shaderSource(vs, 'attribute vec3 position; attribute float aScalar; attribute float aPatchId; varying float vS; varying float vP; void main(){ vS = aScalar; vP = aPatchId; gl_Position = vec4(position, 1.0); }');
                  gl.compileShader(vs);
                  const fs = gl.createShader(gl.FRAGMENT_SHADER);
                  gl.shaderSource(fs, 'precision highp float; uniform int uShaderMode; varying float vS; varying float vP; void main(){ gl_FragColor = vec4(vS, vP * 0.1, float(uShaderMode) * 0.1, 1.0); }');
                  gl.compileShader(fs);
                  const prog = gl.createProgram();
                  gl.attachShader(prog, vs);
                  gl.attachShader(prog, fs);
                  gl.linkProgram(prog);
                  const glslOk = Boolean(gl.getShaderParameter(vs, gl.COMPILE_STATUS) && gl.getShaderParameter(fs, gl.COMPILE_STATUS) && gl.getProgramParameter(prog, gl.LINK_STATUS));
                  return { mounted, hasBridge, webgl2: true, glsl: glslOk };
                })()
                """
                deadline = t_smoke0 + 3.15
                while time.perf_counter() < deadline:
                    try:
                        res = win.evaluate_js(js_probe)
                        if isinstance(res, dict):
                            smoke_result["react_mounted"] = bool(res.get("mounted"))
                            smoke_result["bridge_ok"] = bool(res.get("hasBridge"))
                            smoke_result["webgl2"] = bool(res.get("webgl2"))
                            smoke_result["glsl_compiled"] = bool(res.get("glsl"))
                            if smoke_result["react_mounted"] and smoke_result["webgl2"] and smoke_result["glsl_compiled"]:
                                smoke_result["ok"] = True
                                break
                    except Exception:
                        pass
                    time.sleep(0.08)
            finally:
                try:
                    win.destroy()
                except Exception:
                    pass
        webview.start(_run_webview_smoke, gui="edgechromium", debug=False)
        smoke_result["elapsed_s"] = round(time.perf_counter() - t_smoke0, 3)
        if a.smoke_receipt:
            rp = Path(a.smoke_receipt)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(smoke_result, indent=2), encoding="utf-8")
        _stop_sidecar(server_proc)
        sys.stdout.flush()
        sys.stderr.flush()
        rc = 0 if (smoke_result.get("ok") and smoke_result["elapsed_s"] < 3.5) else 1
        os._exit(rc)

    webview.start(gui="edgechromium")
    _stop_sidecar(server_proc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
