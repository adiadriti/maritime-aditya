"""Phase 1 Swarm Audit — Specialist 5 (`maritime-ui-auditor`):
Air-Gapped Studio UI, WebGL2 Shaders & 6-Stage Shared Ship-Model Digital Thread Audit
for Adriti Maritime Studio (`hullres_api` + `hullres_desktop` + `hullres` + `propforge`).

Scope covered:
1. Dynamic Path Resolution across `hullres_api/` (`server.py`, `session.py`, `binary_mesh.py`, `launcher.py`)
   and `hullres_desktop/` (`src/App.tsx`, `src/components/Viewport3D.tsx`,
   `src/components/studios/PropulsorStudio.tsx`, `src/components/charts/EngineeringCharts.tsx`, `dist/`).
2. 100% Air-Gapped Zero-Telemetry Audit across `hullres_desktop/src/`, `hullres_desktop/dist/`,
   `hullres_desktop/index.html`, `hullres_api/`, `hullres/`, `propforge/`, and runtime YAML configs.
3. Non-blocking native Windows Edge WebView2 `--smoke-test` (`< 3.5 s`, exit `0`, React mount, WebGL2, GLSL)
   and complete Stage 3 WebGL2 GLSL shader + `HRBS` binary buffer audit (`/api/mesh/rotor`,
   `/api/mesh/rotor_baseline`, `/api/blade/jit_drag`, all 5 GLSL shader families + `X-Ray`,
   `Compare 3D: Before vs. After`, `Spin Rotor`, `Unloaded CNC`, `Clip 3D` axial/radial, and `CPP Δφ`).
4. 6-Stage Digital Thread & `T1/T2/T3` Provenance Ledger Handshake:
   - Stage 1–2 -> Stage 3 `/api/blade/populate` hull resistance/wake pull,
   - Live `CPP & Servo` + `Radial NURBS & Fillet` (`/api/blade/nurbs_curves` & `/api/blade/jit_drag`),
   - Downstream `STALE` invalidation of Stages 4 (`selfprop`), 5 (`dynamics`), and 6 (`dossiers`) upon
     Stage 3 blade/NURBS/JIT/hub/CPP edits,
   - `K_T(J), K_Q(J)` open-water & 4-quadrant CPP handoff into Stages 4 and 5 with zero `NaN`s.
"""

from __future__ import annotations

import json
import math
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hullres import fossen as fossen_mod
from hullres_api import binary_mesh, launcher, server, session
from hullres_api.binary_mesh import MAGIC, VERSION, unpack_binary_bundle
from hullres_api.server import create_app
from hullres_api.session import StudioSession


REPO_ROOT = Path(__file__).resolve().parents[2]
API_DIR = REPO_ROOT / "hullres_api"
DESKTOP_DIR = REPO_ROOT / "hullres_desktop"


def _assert_no_nan_or_inf_tree(node: Any, path: str = "root") -> None:
    """Recursively verify zero NaN/Inf floats anywhere inside a nested JSON/dict/list payload."""
    if isinstance(node, float):
        assert math.isfinite(node), f"Non-finite float ({node!r}) found at {path}"
    elif isinstance(node, np.floating):
        assert np.isfinite(node), f"Non-finite numpy float ({node!r}) found at {path}"
    elif isinstance(node, np.ndarray):
        if np.issubdtype(node.dtype, np.floating):
            assert bool(np.all(np.isfinite(node))), f"Non-finite values in ndarray at {path}"
    elif isinstance(node, dict):
        for k, v in node.items():
            _assert_no_nan_or_inf_tree(v, f"{path}.{k}")
    elif isinstance(node, (list, tuple)):
        for idx, item in enumerate(node):
            _assert_no_nan_or_inf_tree(item, f"{path}[{idx}]")


def _audit_hrbs_wire_and_rotor_buffers(raw_bytes: bytes, *, require_hub: bool = True) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Validate 4-byte-aligned HRBS v1 binary wire format and per-vertex Stage 3 WebGL2 attribute buffers."""
    assert len(raw_bytes) >= 16, f"HRBS payload too short ({len(raw_bytes)} bytes)"
    magic, ver, hlen = struct.unpack("<4sII", raw_bytes[:12])
    assert magic == MAGIC == b"HRBS", f"Expected magic b'HRBS', got {magic!r}"
    assert ver == VERSION == 1, f"Expected HRBS version 1, got {ver}"
    assert hlen % 4 == 0, f"HRBS JSON header length ({hlen}) is not 4-byte padded"
    data_start = 12 + hlen
    assert data_start % 4 == 0, f"HRBS binary data offset ({data_start}) is not 4-byte aligned"

    envelope = json.loads(raw_bytes[12:data_start].decode("utf-8"))
    buf_dir = envelope.get("buffers") or {}
    for bname, desc in buf_dir.items():
        rel_off = int(desc["relByteOffset"])
        blen = int(desc["byteLength"])
        abs_off = data_start + rel_off
        assert abs_off % 4 == 0, f"Buffer '{bname}' absolute byte offset {abs_off} violates 4-byte Float32Array alignment"
        assert blen % 4 == 0, f"Buffer '{bname}' byteLength {blen} is not a multiple of 4"
        assert abs_off + blen <= len(raw_bytes), f"Buffer '{bname}' exceeds HRBS payload bounds"

    meta, bufs = unpack_binary_bundle(raw_bytes)
    _assert_no_nan_or_inf_tree(meta, "hrbs.meta")
    assert meta.get("loaded") is True, "Rotor HRBS bundle reported loaded=False"

    assert "blades_positions" in bufs and "blades_normals" in bufs and "blades_indices" in bufs
    b_pos = bufs["blades_positions"]
    b_nrm = bufs["blades_normals"]
    b_idx = bufs["blades_indices"]
    assert b_pos.ndim == 2 and b_pos.shape[1] == 3 and len(b_pos) >= 30
    assert b_nrm.shape == b_pos.shape
    assert b_idx.ndim == 2 and b_idx.shape[1] == 3 and len(b_idx) >= 10
    n_b_verts = int(len(b_pos))
    assert int(np.max(b_idx)) < n_b_verts, f"blades_indices max {int(np.max(b_idx))} >= vertexCount {n_b_verts}"

    nrm_lens = np.linalg.norm(b_nrm.astype(np.float64), axis=1)
    assert bool(np.all(np.isfinite(nrm_lens)))
    assert float(np.min(nrm_lens)) > 0.90 and float(np.max(nrm_lens)) < 1.10, (
        f"Blade normals not unit-normalized: min={float(np.min(nrm_lens)):.4f}, max={float(np.max(nrm_lens)):.4f}"
    )

    for glsl_attr_buf in (
        "blades_mean_H",
        "blades_gaussian_K",
        "blades_jax_sensitivity",
        "blades_patch_id",
        "blades_r_over_R",
        "blades_thickness_mm",
    ):
        assert glsl_attr_buf in bufs, f"Missing Stage 3 WebGL2 attribute buffer '{glsl_attr_buf}'"
        arr = bufs[glsl_attr_buf]
        assert arr.shape == (n_b_verts,), (
            f"Buffer length mismatch on '{glsl_attr_buf}': shape={arr.shape}, expected ({n_b_verts},)"
        )
        assert bool(np.all(np.isfinite(arr))), f"NaN/Inf detected in '{glsl_attr_buf}'"

    if require_hub:
        for h_buf in ("hub_positions", "hub_normals", "hub_indices", "hub_patch_id"):
            assert h_buf in bufs, f"Missing hub buffer '{h_buf}'"
        h_pos = bufs["hub_positions"]
        h_nrm = bufs["hub_normals"]
        h_idx = bufs["hub_indices"]
        h_pid = bufs["hub_patch_id"]
        n_h_verts = int(len(h_pos))
        assert h_pos.ndim == 2 and h_pos.shape[1] == 3 and n_h_verts >= 12
        assert h_nrm.shape == h_pos.shape
        assert h_pid.shape == (n_h_verts,)
        assert int(np.max(h_idx)) < n_h_verts
        assert bool(np.all(np.isfinite(h_pos))) and bool(np.all(np.isfinite(h_nrm))) and bool(np.all(np.isfinite(h_pid)))

    return meta, bufs


@pytest.fixture(scope="module")
def isolated_studio(tmp_path_factory: pytest.TempPathFactory) -> Tuple[StudioSession, TestClient, Path]:
    """Create a strictly isolated StudioSession + FastAPI TestClient rooted in tmp_path (never mutating get_session())."""
    tmp_root = tmp_path_factory.mktemp("maritime_ui_audit")
    work_dir = tmp_root / "studio_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    sess = StudioSession(REPO_ROOT)
    assert sess is not server._SESSION, "StudioSession must be an isolated instance, not global _SESSION"
    sess.prj.cfg["work_dir"] = str(work_dir)
    sess.prj.cfg.setdefault("database", {})["path"] = str(tmp_root / "isolated_index.sqlite")

    app = create_app(sess)
    client = TestClient(app)
    return sess, client, tmp_root


# ==============================================================================
# 1. Dynamic Path Resolution
# ==============================================================================
class TestDynamicPathResolution:
    def test_dynamic_path_resolution_api_and_desktop_tree(self) -> None:
        expected_api_files = {
            "server.py": API_DIR / "server.py",
            "session.py": API_DIR / "session.py",
            "binary_mesh.py": API_DIR / "binary_mesh.py",
            "launcher.py": API_DIR / "launcher.py",
            "blade_bridge.py": API_DIR / "blade_bridge.py",
        }
        for label, fp in expected_api_files.items():
            assert fp.is_file() and fp.stat().st_size > 512, f"Missing or empty hullres_api file {label}: {fp}"

        expected_desktop_files = {
            "index.html": DESKTOP_DIR / "index.html",
            "src/App.tsx": DESKTOP_DIR / "src" / "App.tsx",
            "src/components/Viewport3D.tsx": DESKTOP_DIR / "src" / "components" / "Viewport3D.tsx",
            "src/components/BeforeAfter3DComparator.tsx": DESKTOP_DIR / "src" / "components" / "BeforeAfter3DComparator.tsx",
            "src/components/studios/PropulsorStudio.tsx": DESKTOP_DIR / "src" / "components" / "studios" / "PropulsorStudio.tsx",
            "src/components/charts/EngineeringCharts.tsx": DESKTOP_DIR / "src" / "components" / "charts" / "EngineeringCharts.tsx",
            "src/components/ui/Primitives.tsx": DESKTOP_DIR / "src" / "components" / "ui" / "Primitives.tsx",
            "src/api/client.ts": DESKTOP_DIR / "src" / "api" / "client.ts",
            "src/api/hrbs.ts": DESKTOP_DIR / "src" / "api" / "hrbs.ts",
            "dist/index.html": DESKTOP_DIR / "dist" / "index.html",
            "dist/assets/app-propforge.js": DESKTOP_DIR / "dist" / "assets" / "app-propforge.js",
        }
        for label, fp in expected_desktop_files.items():
            assert fp.is_file() and fp.stat().st_size > 120, f"Missing or empty hullres_desktop file {label}: {fp}"

        # Confirm Python modules resolve back to active repo root
        assert Path(server.__file__).resolve() == (API_DIR / "server.py").resolve()
        assert Path(session.__file__).resolve() == (API_DIR / "session.py").resolve()
        assert Path(binary_mesh.__file__).resolve() == (API_DIR / "binary_mesh.py").resolve()
        assert Path(launcher.__file__).resolve() == (API_DIR / "launcher.py").resolve()

        # Confirm production dist/index.html points to local /assets/app-propforge.js
        dist_html = (DESKTOP_DIR / "dist" / "index.html").read_text(encoding="utf-8")
        assert "/assets/app-propforge.js" in dist_html
        css_refs = re.findall(r'href="(/assets/[^"]+\.css)"', dist_html)
        assert len(css_refs) >= 1, "dist/index.html missing local CSS bundle reference"
        for rel_css in css_refs:
            css_fp = DESKTOP_DIR / "dist" / rel_css.lstrip("/")
            assert css_fp.is_file() and css_fp.stat().st_size > 1024, f"Missing referenced CSS asset: {css_fp}"


# ==============================================================================
# 2. 100% Air-Gapped Zero-Telemetry Audit
# ==============================================================================
class TestAirGappedZeroTelemetry:
    FORBIDDEN_CDN_OR_FONT_PAT = re.compile(
        r"(unpkg\.com|jsdelivr\.net|cdnjs\.cloudflare\.com|cdn\.plot\.ly|"
        r"fonts\.googleapis\.com|fonts\.gstatic\.com|maxcdn\.bootstrapcdn\.com|"
        r"ajax\.googleapis\.com|esm\.sh|skypack\.dev)",
        re.IGNORECASE,
    )
    FORBIDDEN_TELEMETRY_PAT = re.compile(
        r"(google-analytics\.com|googletagmanager\.com|sentry\.io|sentry_sdk|"
        r"mixpanel\.com|posthog\.com|segment\.io|segment\.com|plausible\.io|"
        r"navigator\.sendBeacon|datadoghq\.com|clarity\.ms)",
        re.IGNORECASE,
    )
    URL_PAT = re.compile(r"(?:https?|wss?)://[A-Za-z0-9._~:/?#\[\]@!$&()*+,;=%-]+", re.IGNORECASE)

    # Inert third-party error-documentation URLs baked inside vendored React / R3F minified Error() strings
    INERT_VENDOR_DOC_PREFIXES = (
        "https://reactjs.org/docs/error-decoder.html",
        "https://react.dev/errors/",
        "https://docs.pmnd.rs/react-three-fiber/",
    )
    ALLOWED_SCHEMA_OR_LOOPBACK_SUBSTRS = (
        "127.0.0.1",
        "localhost",
        "www.w3.org/",
        "schemas.openxmlformats.org/",
    )

    def test_frontend_ui_src_dist_and_index_zero_external_urls_cdns_or_beacons(self) -> None:
        scan_files: List[Path] = [
            DESKTOP_DIR / "index.html",
            DESKTOP_DIR / "dist" / "index.html",
        ]
        scan_files.extend(
            p
            for p in (DESKTOP_DIR / "src").rglob("*")
            if p.is_file() and p.suffix.lower() in {".ts", ".tsx", ".js", ".jsx", ".css", ".html", ".json"}
        )
        scan_files.extend(
            p
            for p in (DESKTOP_DIR / "dist").rglob("*")
            if p.is_file() and p.suffix.lower() in {".js", ".css", ".html", ".json"}
        )

        violations: List[str] = []
        for fp in sorted(set(scan_files)):
            rel = fp.relative_to(REPO_ROOT)
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            is_minified_dist_js = "dist" in fp.parts and fp.suffix.lower() == ".js"

            for m in self.FORBIDDEN_CDN_OR_FONT_PAT.finditer(txt):
                violations.append(f"{rel}: forbidden CDN/font host '{m.group(0)}'")

            for m in self.FORBIDDEN_TELEMETRY_PAT.finditer(txt):
                violations.append(f"{rel}: forbidden analytics/telemetry beacon '{m.group(0)}'")

            if re.search(r"@import\s+url\(\s*['\"]?https?://", txt, re.IGNORECASE):
                violations.append(f"{rel}: external CSS @import url(http...)")

            for m in self.URL_PAT.finditer(txt):
                url = m.group(0)
                if any(ok in url for ok in self.ALLOWED_SCHEMA_OR_LOOPBACK_SUBSTRS):
                    continue
                if is_minified_dist_js and url.startswith(self.INERT_VENDOR_DOC_PREFIXES):
                    continue
                violations.append(f"{rel}: external runtime URL '{url}'")

        assert not violations, "Air-gapped frontend UI violations detected:\n  - " + "\n  - ".join(violations)

    def test_backend_and_runtime_configs_zero_external_cdn_or_outbound_calls(self) -> None:
        scan_roots = [
            REPO_ROOT / "hullres_api",
            REPO_ROOT / "hullres",
            REPO_ROOT / "propforge",
            REPO_ROOT / "demos",
        ]
        runtime_files: List[Path] = []
        for sr in scan_roots:
            if not sr.exists():
                continue
            for p in sr.rglob("*"):
                if not p.is_file() or "__pycache__" in p.parts or "node_modules" in p.parts:
                    continue
                if p.suffix.lower() in {".py", ".js", ".css", ".html", ".yaml", ".yml"}:
                    runtime_files.append(p)

        violations: List[str] = []
        telemetry_import_pat = re.compile(
            r"^\s*(?:import|from)\s+(?:sentry_sdk|posthog|mixpanel|opentelemetry|segment|amplitude)\b",
            re.MULTILINE,
        )

        for fp in sorted(set(runtime_files)):
            rel = fp.relative_to(REPO_ROOT)
            txt = fp.read_text(encoding="utf-8", errors="ignore")

            for m in self.FORBIDDEN_CDN_OR_FONT_PAT.finditer(txt):
                line_no = txt.count("\n", 0, m.start()) + 1
                violations.append(f"{rel}:{line_no}: forbidden external CDN host '{m.group(0)}'")

            for m in self.FORBIDDEN_TELEMETRY_PAT.finditer(txt):
                line_no = txt.count("\n", 0, m.start()) + 1
                violations.append(f"{rel}:{line_no}: forbidden telemetry/beacon reference '{m.group(0)}'")

            if fp.suffix.lower() == ".py":
                for m in telemetry_import_pat.finditer(txt):
                    line_no = txt.count("\n", 0, m.start()) + 1
                    violations.append(f"{rel}:{line_no}: forbidden telemetry SDK import '{m.group(0).strip()}'")

            for m in self.URL_PAT.finditer(txt):
                url = m.group(0)
                if any(ok in url for ok in self.ALLOWED_SCHEMA_OR_LOOPBACK_SUBSTRS):
                    continue
                if "{self.host}" in url:
                    continue
                line_no = txt.count("\n", 0, m.start()) + 1
                violations.append(f"{rel}:{line_no}: external runtime URL '{url}'")

        assert not violations, (
            "Air-gapped backend/runtime config scan detected external CDN or non-loopback URLs:\n  - "
            + "\n  - ".join(violations)
        )


# ==============================================================================
# 3. Smoke Test & WebGL2 Shader / Stage 3 Viewport Mode Integrity
# ==============================================================================
class TestSmokeAndWebGL2Shaders:
    def test_native_desktop_webview2_smoke_test_under_3p5s(self, tmp_path: Path) -> None:
        receipt_path = tmp_path / "maritime_studio_smoke_receipt.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "hullres_api.launcher",
                "--port",
                "0",
                "--smoke-test",
                "--smoke-receipt",
                str(receipt_path),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=45.0,
            check=False,
        )
        receipt_txt = receipt_path.read_text(encoding="utf-8") if receipt_path.is_file() else "<missing>"
        assert proc.returncode == 0, (
            f"Native desktop WebView2 smoke test exited with rc={proc.returncode}.\n"
            f"Receipt: {receipt_txt}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert receipt_path.is_file(), "Smoke test did not write --smoke-receipt JSON file"
        data = json.loads(receipt_txt)
        assert data.get("ok") is True, f"Smoke receipt ok != True: {data}"
        assert data.get("react_mounted") is True, f"React failed to mount in WebView2: {data}"
        assert data.get("bridge_ok") is True, f"AdritiDesktopBridge JS API missing in WebView2: {data}"
        assert data.get("webgl2") is True, f"WebGL2 context unavailable in WebView2: {data}"
        assert data.get("glsl_compiled") is True, f"WebGL2 GLSL shader compile/link failed: {data}"
        elapsed_s = float(data.get("elapsed_s", 999.0))
        assert 0.0 < elapsed_s < 3.5, f"Smoke test elapsed_s={elapsed_s:.3f}s exceeded 3.5s gate"

    def test_webgl2_glsl_shader_uniforms_attributes_and_stage3_ui_modes(self) -> None:
        vp_src = (DESKTOP_DIR / "src" / "components" / "Viewport3D.tsx").read_text(encoding="utf-8")
        comp_src = (DESKTOP_DIR / "src" / "components" / "BeforeAfter3DComparator.tsx").read_text(encoding="utf-8")
        bundle_src = (DESKTOP_DIR / "dist" / "assets" / "app-propforge.js").read_text(encoding="utf-8", errors="ignore")

        vert_m = re.search(r"const\s+PROPFORGE_GLSL_VERT\s*=\s*(?:/\*.*?\*/\s*)?`(.*?)`;", vp_src, re.DOTALL)
        frag_m = re.search(r"const\s+PROPFORGE_GLSL_FRAG\s*=\s*(?:/\*.*?\*/\s*)?`(.*?)`;", vp_src, re.DOTALL)
        assert vert_m is not None, "PROPFORGE_GLSL_VERT shader source not found in Viewport3D.tsx"
        assert frag_m is not None, "PROPFORGE_GLSL_FRAG shader source not found in Viewport3D.tsx"
        vert_glsl = vert_m.group(1)
        frag_glsl = frag_m.group(1)

        # Parse custom vertex attributes, varyings, and fragment uniforms directly from GLSL source
        vert_attrs = {name: ty for ty, name in re.findall(r"\battribute\s+(float|vec[234]|int)\s+(\w+)\s*;", vert_glsl)}
        vert_varyings = {name: ty for ty, name in re.findall(r"\bvarying\s+(float|vec[234])\s+(\w+)\s*;", vert_glsl)}
        frag_varyings = {name: ty for ty, name in re.findall(r"\bvarying\s+(float|vec[234])\s+(\w+)\s*;", frag_glsl)}
        frag_uniforms = {name: ty for ty, name in re.findall(r"\buniform\s+(int|float|vec[234]|mat[34])\s+(\w+)\s*;", frag_glsl)}

        assert vert_attrs == {"aScalar": "float", "aPatchId": "float"}
        assert vert_varyings == frag_varyings == {
            "vWorldPos": "vec3",
            "vWorldNormal": "vec3",
            "vScalar": "float",
            "vPatchId": "float",
        }, f"Vertex/Fragment varying mismatch: vert={vert_varyings} vs frag={frag_varyings}"

        expected_uniforms = {
            "uShaderMode": "int",
            "uScalarMin": "float",
            "uScalarMax": "float",
            "uZebraFreq": "float",
            "uOpacity": "float",
            "uClipEnabled": "int",
            "uClipAxis": "int",
            "uClipValue": "float",
            "uSpinOrigin": "vec3",
        }
        assert frag_uniforms == expected_uniforms, f"Unexpected GLSL uniforms: {frag_uniforms}"

        # Every declared GLSL uniform must be passed by makeGlslUniforms in Viewport3D.tsx AND present in dist bundle
        uniforms_fn_m = re.search(r"const\s+makeGlslUniforms\s*=\s*\([^)]*\)\s*=>\s*\(\{(.*?)\}\);", vp_src, re.DOTALL)
        assert uniforms_fn_m is not None, "makeGlslUniforms helper missing in Viewport3D.tsx"
        supplied_uniform_keys: Set[str] = set(re.findall(r"\b(u[A-Z]\w+)\s*:", uniforms_fn_m.group(1)))
        assert supplied_uniform_keys == set(expected_uniforms.keys()), (
            f"makeGlslUniforms keys {supplied_uniform_keys} != fragment uniforms {set(expected_uniforms.keys())}"
        )

        # Verify BufferAttribute bindings on bladeGeom, hubGeom, and twin-shaft mirrorBufferGeometryAcrossY
        assert len(re.findall(r'setAttribute\("aScalar"', vp_src)) >= 3, (
            "aScalar must be bound on bladeGeom, hubGeom, and preserved in mirrorBufferGeometryAcrossY"
        )
        assert len(re.findall(r'setAttribute\("aPatchId"', vp_src)) >= 3, (
            "aPatchId must be bound on bladeGeom, hubGeom, and preserved in mirrorBufferGeometryAcrossY"
        )

        # Verify all 5 GLSL shader families (7 selectable options covering modes 0..5)
        required_shader_modes = (
            "glsl_metallic_bronze",  # Mode 0: Metallic Cu3 NAB
            "glsl_metallic_cfrp",    # Mode 1: Metallic Woven CFRP
            "glsl_zebra",            # Mode 2: Optical Reflection / Zebra Stripes
            "glsl_curvature_H",      # Mode 3: Mean Curvature H
            "glsl_curvature_K",      # Mode 3: Gaussian Curvature K
            "glsl_cfd_zones",        # Mode 4: Semantic CFD Zones
            "glsl_jax_sens",         # Mode 5: Live Shape-Change / JAX Sensitivity Map
        )
        for sm in required_shader_modes:
            assert sm in vp_src, f"Shader mode '{sm}' missing in Viewport3D.tsx"
            assert sm in bundle_src, f"Shader mode '{sm}' missing in compiled dist/assets/app-propforge.js"
        for mode_idx in range(6):
            assert f"uShaderMode == {mode_idx}" in frag_glsl, f"Fragment shader missing branch uShaderMode == {mode_idx}"

        # Verify all required Stage 3 interactive modes in Viewport3D.tsx, Comparator, and compiled dist bundle
        for token in (
            "X-Ray",
            "X-Ray Hull",
            "Ghost Shroud",
            "Compare 3D: Before vs. After",
            "Spin Rotor",
            "Unloaded CNC",
            "Clip 3D",
            "Cyl R",
            "Axial X",
        ):
            assert token in vp_src, f"Stage 3 viewport mode '{token}' missing in Viewport3D.tsx"
            assert token in bundle_src, f"Stage 3 viewport mode '{token}' missing in dist/assets/app-propforge.js"

        assert "CPP Δφ" in vp_src
        assert ("CPP Δφ" in bundle_src) or ("cpp \\u0394\\u03c6" in bundle_src.lower()), (
            "Live 'CPP Δφ' pitch articulation control missing from dist/assets/app-propforge.js"
        )
        assert "BeforeAfter3DComparator" in comp_src and "SyncedCameraController" in comp_src

    def test_hrbs_rotor_baseline_and_jit_drag_buffer_integrity_and_cpp_slew(
        self, isolated_studio: Tuple[StudioSession, TestClient, Path]
    ) -> None:
        _sess, client, _tmp = isolated_studio

        # Synthesize an open 5-blade CPP rotor first so all 6 radial laws (including rake) have active sensitivity
        r_syn = client.post(
            "/api/blade/synthesize",
            json={
                "sync": True,
                "kind": "cpp",
                "Z": 5,
                "nozzle_profile": "none",
                "pbcf_enabled": True,
                "opt_mode": "direct",
                "export_cad": False,
            },
        )
        assert r_syn.status_code == 200, r_syn.text

        # Pin baseline for 'Compare 3D: Before vs. After' and verify /api/mesh/rotor_baseline HRBS buffers
        r_pin = client.post("/api/blade/pin_baseline", json={"label": "Stage 3 Audit Baseline"})
        assert r_pin.status_code == 200
        r_base = client.get("/api/mesh/rotor_baseline?pitch_deg=-10.0")
        assert r_base.status_code == 200
        base_meta, _base_bufs = _audit_hrbs_wire_and_rotor_buffers(r_base.content)
        assert base_meta["is_cpp"] is True
        assert math.isclose(float(base_meta["pitch_preview_deg"]), -10.0, abs_tol=1e-4)

        # Audit /api/mesh/rotor across ahead (+18 deg), design (0 deg), and astern (-26 deg) CPP Δφ slewing
        m0, b0 = _audit_hrbs_wire_and_rotor_buffers(client.get("/api/mesh/rotor?pitch_deg=0.0&unloaded=false").content)
        m_ahd, b_ahd = _audit_hrbs_wire_and_rotor_buffers(client.get("/api/mesh/rotor?pitch_deg=18.0&unloaded=false").content)
        m_ast, b_ast = _audit_hrbs_wire_and_rotor_buffers(client.get("/api/mesh/rotor?pitch_deg=-26.0&unloaded=false").content)

        assert m0["is_cpp"] is True and m0["Z"] == 5
        assert len(m0["spin_origin"]) == 3 and len(m0["spin_axis"]) == 3
        assert b0["blades_positions"].shape == b_ahd["blades_positions"].shape == b_ast["blades_positions"].shape
        delta_ahd = float(np.max(np.linalg.norm(b_ahd["blades_positions"] - b0["blades_positions"], axis=1)))
        delta_ast = float(np.max(np.linalg.norm(b_ast["blades_positions"] - b0["blades_positions"], axis=1)))
        assert delta_ahd > 1.0e-4, f"CPP +18 deg pitch slew failed to articulate rotor vertices (max delta={delta_ahd})"
        assert delta_ast > 1.0e-4, f"CPP -26 deg astern pitch slew failed to articulate rotor vertices (max delta={delta_ast})"

        # Verify Semantic CFD zone IDs cover all 6 blade regions (0..5) and hub (6)
        blade_pids = set(np.unique(b0["blades_patch_id"]).astype(int).tolist())
        assert {0, 1, 2, 3, 4, 5}.issubset(blade_pids), f"Missing blade semantic CFD zone IDs in /api/mesh/rotor: {blade_pids}"
        assert "pbcf_positions" in b0 and len(b0["pbcf_positions"]) > 0, "PBCF 3D buffers missing when pbcf_enabled=True"

        # Audit /api/blade/jit_drag HRBS buffers across all 6 radial NURBS laws + live CPP Δφ preview
        for law in ("pitch", "chord", "skew", "rake", "thickness", "camber"):
            r_jit = client.post(
                "/api/blade/jit_drag",
                json={"active_law": law, "active_cp_idx": 2, "pitch_preview_deg": -14.0},
            )
            assert r_jit.status_code == 200, f"jit_drag failed on law={law}: {r_jit.text}"
            jm, jb = _audit_hrbs_wire_and_rotor_buffers(r_jit.content)
            assert jm.get("jit_drag") is True
            assert math.isclose(float(jm["pitch_preview_deg"]), -14.0, abs_tol=1e-4)
            sens_l2 = float(np.linalg.norm(jb["blades_jax_sensitivity"]))
            assert sens_l2 > 1.0e-6, f"Zero JAX surface-normal sensitivity n.(dS/dp) for law='{law}' in /api/blade/jit_drag"
            _assert_no_nan_or_inf_tree(jm.get("nurbs"), f"jit_drag.{law}.nurbs")

    def test_unloaded_cnc_mode_before_and_after_live_nurbs_edit(
        self, isolated_studio: Tuple[StudioSession, TestClient, Path]
    ) -> None:
        _sess, client, _tmp = isolated_studio

        # Reset any live preview override first
        client.post("/api/blade/nurbs_curves", json={"reset": True})

        _, b_hot = _audit_hrbs_wire_and_rotor_buffers(client.get("/api/mesh/rotor?unloaded=false").content)
        _, b_cold = _audit_hrbs_wire_and_rotor_buffers(client.get("/api/mesh/rotor?unloaded=true").content)
        assert b_hot["blades_positions"].shape == b_cold["blades_positions"].shape
        pre_edit_deflection = float(np.max(np.linalg.norm(b_hot["blades_positions"] - b_cold["blades_positions"], axis=1)))
        assert pre_edit_deflection > 1.0e-6, (
            f"Unloaded CNC rotor mesh identical to running hot mesh before edit (delta={pre_edit_deflection:.3e})"
        )

        # Apply a live Radial NURBS pitch edit, then verify Unloaded CNC still distinguishes cold-jig vs hot running blade
        nc = client.get("/api/blade/nurbs_curves").json()
        edited_pitch = [round(float(v) * 1.06, 5) for v in nc["params"]["pitch_ctrl"]]
        r_upd = client.post("/api/blade/nurbs_curves", json={"pitch_ctrl": edited_pitch})
        assert r_upd.status_code == 200

        _, b_hot_after = _audit_hrbs_wire_and_rotor_buffers(client.get("/api/mesh/rotor?unloaded=false").content)
        _, b_cold_after = _audit_hrbs_wire_and_rotor_buffers(client.get("/api/mesh/rotor?unloaded=true").content)
        post_edit_deflection = float(
            np.max(np.linalg.norm(b_hot_after["blades_positions"] - b_cold_after["blades_positions"], axis=1))
        )
        client.post("/api/blade/nurbs_curves", json={"reset": True})
        assert post_edit_deflection > 1.0e-6, (
            "Unloaded CNC toggle (/api/mesh/rotor?unloaded=true) ignored after live NURBS edit: "
            f"max vertex delta between unloaded=true and unloaded=false collapsed to {post_edit_deflection:.3e} m "
            "(session._encode_blade_result_scene_unlocked short-circuits on geom_override=preview_pareto_geom)."
        )


# ==============================================================================
# 4. 6-Stage Digital Thread & Provenance Handshake
# ==============================================================================
class TestSixStageDigitalThreadProvenance:
    def test_stage1_2_to_stage3_populate_and_live_cpp_nurbs_fillet_updates(
        self, isolated_studio: Tuple[StudioSession, TestClient, Path]
    ) -> None:
        _sess, client, _tmp = isolated_studio

        # Update Stage 2 speed and verify Stage 3 /api/blade/populate pulls fresh hull resistance & wake operating point
        r_spd1 = client.post("/api/cfd/config", json={"speed": {"unit": "m/s", "value": 1.35}})
        assert r_spd1.status_code == 200
        st_pop1 = client.post("/api/blade/populate", json={}).json()
        in1 = st_pop1["blade"]["inputs"]

        r_spd2 = client.post("/api/cfd/config", json={"speed": {"unit": "m/s", "value": 1.60}})
        assert r_spd2.status_code == 200
        st_pop2 = client.post("/api/blade/populate", json={"kind": "cpp", "Z": 5}).json()
        in2 = st_pop2["blade"]["inputs"]

        assert math.isclose(float(in1["ship_speed_ms"]), 1.35, rel_tol=1e-3)
        assert math.isclose(float(in2["ship_speed_ms"]), 1.60, rel_tol=1e-3)
        assert float(in2["thrust_req_kN"]) > float(in1["thrust_req_kN"]) > 0.0, (
            f"Stage 3 thrust_req_kN did not scale with Stage 1-2 resistance: {in1['thrust_req_kN']} -> {in2['thrust_req_kN']}"
        )
        assert 0.0 < float(in2["wake_fraction_eff"]) < 0.60
        assert 0.0 < float(in2["thrust_deduction"]) < 0.45
        assert float(in2["D_m"]) > 0.0 and float(in2["shaft_immersion_m"]) > 0.0

        # Synthesize Stage 3 CPP propulsor and verify live CPP & Servo + Radial NURBS & Fillet updates
        r_syn = client.post(
            "/api/blade/synthesize",
            json={
                "sync": True,
                "kind": "cpp",
                "Z": 5,
                "cpp_astern_max_deg": -26.0,
                "cpp_ahead_max_deg": 20.0,
                "cpp_reversal_time_s": 15.0,
                "opt_mode": "direct",
                "export_cad": False,
            },
        )
        assert r_syn.status_code == 200
        st_syn = r_syn.json()
        cpp_wf = st_syn["blade"]["cpp_workflow"]
        assert cpp_wf["available"] is True
        _assert_no_nan_or_inf_tree(cpp_wf, "blade.cpp_workflow")

        # Live update CPP & Servo bounds/mode
        st_cpp = client.post(
            "/api/blade/populate",
            json={
                "_live_preview_only": True,
                "cpp_astern_max_deg": -22.0,
                "cpp_reversal_time_s": 11.0,
                "cpp_control_mode": "pto_constant_rpm",
            },
        ).json()
        cpp_wf2 = st_cpp["blade"]["cpp_workflow"]
        assert cpp_wf2["available"] is True
        assert math.isclose(float(cpp_wf2["pitch_min_deg"]), -22.0, abs_tol=1e-3)
        _assert_no_nan_or_inf_tree(cpp_wf2, "blade.cpp_workflow_updated")

        # Live update Radial NURBS & Variable Root Fillet
        nurbs0 = client.get("/api/blade/nurbs_curves").json()
        assert nurbs0.get("available") is True
        new_pitch_ctrl = [round(float(x) * 1.05, 5) for x in nurbs0["params"]["pitch_ctrl"]]
        r_nurbs = client.post(
            "/api/blade/nurbs_curves",
            json={
                "pitch_ctrl": new_pitch_ctrl,
                "fillet": {"r_le_over_t": 0.28, "r_mid_over_t": 0.76, "r_te_over_t": 0.24},
            },
        )
        assert r_nurbs.status_code == 200
        nb_body = r_nurbs.json()
        assert nb_body["nurbs"]["params"]["pitch_ctrl"] == new_pitch_ctrl
        assert nb_body["sdf_audit"]["net_root_fillet_clearance_mm"] is not None
        _assert_no_nan_or_inf_tree(nb_body["nurbs"], "nurbs_updated")
        _assert_no_nan_or_inf_tree(nb_body["sdf_audit"], "sdf_audit_updated")

        # Reset speed & NURBS back to clean baseline
        client.post("/api/blade/nurbs_curves", json={"reset": True})
        client.post("/api/cfd/config", json={"speed": {"unit": "m/s", "value": 1.452}})

    def test_stage3_edits_flag_downstream_stages_4_5_and_6_stale_in_provenance_ledger(
        self, isolated_studio: Tuple[StudioSession, TestClient, Path]
    ) -> None:
        _sess, client, _tmp = isolated_studio

        # Synthesize clean 5-blade CPP rotor once, then re-anchor cleanly via nurbs reset + 2-pass spiral (< 0.5 s)
        client.post(
            "/api/blade/populate",
            json={
                "kind": "cpp",
                "Z": 5,
                "hub_ratio": 0.26,
                "cpp_astern_max_deg": -26.0,
                "cpp_ahead_max_deg": 20.0,
                "cpp_reversal_time_s": 15.0,
                "cpp_control_mode": "combinator",
            },
        )
        r_s = client.post(
            "/api/blade/synthesize",
            json={"sync": True, "kind": "cpp", "Z": 5, "hub_ratio": 0.26, "opt_mode": "direct", "export_cad": False},
        )
        assert r_s.status_code == 200

        def _anchor_clean_six_stage_state() -> Dict[str, Any]:
            client.post("/api/blade/nurbs_curves", json={"reset": True})
            client.post(
                "/api/blade/populate",
                json={
                    "_live_preview_only": True,
                    "kind": "cpp",
                    "Z": 5,
                    "hub_ratio": 0.26,
                    "cpp_astern_max_deg": -26.0,
                    "cpp_ahead_max_deg": 20.0,
                    "cpp_reversal_time_s": 15.0,
                    "cpp_control_mode": "combinator",
                },
            )
            r_sp = client.post("/api/spiral/run_two_pass", json={"mode": "surrogate_fast"})
            assert r_sp.status_code == 200
            st = r_sp.json()
            stages = st["provenance"]["stages"]
            for st_key in ("hull", "towed_cfd", "blade", "selfprop", "dynamics", "dossiers"):
                assert st_key in stages, f"Missing stage '{st_key}' in provenance ledger"
                assert stages[st_key]["fidelity_tier"] in ("T1_EMPIRICAL", "T2_PANEL_BEM", "T3_RANS_CERTIFIED")
                assert stages[st_key]["stale"] is False, (
                    f"Stage '{st_key}' should be clean (stale=False) immediately after 2-pass anchor, got {stages[st_key]}"
                )
            return st

        failures: List[str] = []

        # Case 1: Radial NURBS curve + fillet edit via POST /api/blade/nurbs_curves
        st_base = _anchor_clean_six_stage_state()
        h_blade_0 = st_base["provenance"]["hashes"]["blade_hash"]
        nc0 = client.get("/api/blade/nurbs_curves").json()
        p_edit = [round(float(v) * 1.10, 5) for v in nc0["params"]["pitch_ctrl"]]
        st_nurbs = client.post("/api/blade/nurbs_curves", json={"pitch_ctrl": p_edit}).json()["state"]
        prov_nurbs = st_nurbs["provenance"]
        if prov_nurbs["hashes"]["blade_hash"] == h_blade_0:
            failures.append(
                f"[NURBS /api/blade/nurbs_curves] blade_hash did not change ({h_blade_0}) after +10% pitch_ctrl edit"
            )
        for ds in ("selfprop", "dynamics", "dossiers"):
            if prov_nurbs["stages"][ds]["stale"] is not True:
                failures.append(
                    f"[NURBS /api/blade/nurbs_curves] downstream stage '{ds}' failed to flag STALE (got stale={prov_nurbs['stages'][ds]['stale']})"
                )

        # Case 2: Live JIT drag commit via POST /api/blade/jit_drag (commit=True)
        client.post("/api/blade/nurbs_curves", json={"reset": True})
        st_base2 = _anchor_clean_six_stage_state()
        h_blade_2 = st_base2["provenance"]["hashes"]["blade_hash"]
        r_jit = client.post(
            "/api/blade/jit_drag",
            json={"pitch_ctrl": p_edit, "active_law": "pitch", "active_cp_idx": 2, "commit": True},
        )
        assert r_jit.status_code == 200
        st_jit = client.get("/api/state").json()
        prov_jit = st_jit["provenance"]
        if prov_jit["hashes"]["blade_hash"] == h_blade_2:
            failures.append(
                f"[JIT /api/blade/jit_drag commit=True] blade_hash did not change ({h_blade_2}) after pitch_ctrl commit"
            )
        for ds in ("selfprop", "dynamics", "dossiers"):
            if prov_jit["stages"][ds]["stale"] is not True:
                failures.append(
                    f"[JIT /api/blade/jit_drag commit=True] downstream stage '{ds}' failed to flag STALE (got stale={prov_jit['stages'][ds]['stale']})"
                )

        # Case 3: Hub geometry edit (hub_ratio) in Stage 3
        client.post("/api/blade/nurbs_curves", json={"reset": True})
        st_base3 = _anchor_clean_six_stage_state()
        h_blade_3 = st_base3["provenance"]["hashes"]["blade_hash"]
        st_hub = client.post("/api/blade/nurbs_curves", json={"hub_ratio": 0.31}).json()["state"]
        prov_hub = st_hub["provenance"]
        if prov_hub["hashes"]["blade_hash"] == h_blade_3:
            failures.append(
                f"[Hub Edit hub_ratio 0.26->0.31] blade_hash did not change ({h_blade_3})"
            )
        for ds in ("selfprop", "dynamics", "dossiers"):
            if prov_hub["stages"][ds]["stale"] is not True:
                failures.append(
                    f"[Hub Edit hub_ratio 0.26->0.31] downstream stage '{ds}' failed to flag STALE (got stale={prov_hub['stages'][ds]['stale']})"
                )

        # Case 4: CPP & Servo parameter edit (CPP astern crash-stop pitch & servo slew time) in Stage 3
        client.post("/api/blade/nurbs_curves", json={"reset": True})
        st_base4 = _anchor_clean_six_stage_state()
        h_blade_4 = st_base4["provenance"]["hashes"]["blade_hash"]
        st_cpp = client.post(
            "/api/blade/populate",
            json={"_live_preview_only": True, "cpp_astern_max_deg": -18.0, "cpp_reversal_time_s": 8.5},
        ).json()
        prov_cpp = st_cpp["provenance"]
        if prov_cpp["hashes"]["blade_hash"] == h_blade_4:
            failures.append(
                f"[CPP Edit cpp_astern_max_deg -26->-18, slew 15->8.5s] blade_hash did not change ({h_blade_4})"
            )
        for ds in ("selfprop", "dynamics", "dossiers"):
            if prov_cpp["stages"][ds]["stale"] is not True:
                failures.append(
                    f"[CPP Edit cpp_astern_max_deg -26->-18] downstream stage '{ds}' failed to flag STALE (got stale={prov_cpp['stages'][ds]['stale']})"
                )

        assert not failures, (
            "Stage 3 -> Stages 4/5/6 Provenance Ledger STALE invalidation failures:\n  - "
            + "\n  - ".join(failures)
        )

    def test_stage3_kt_kq_openwater_and_four_quadrant_cpp_handoff_to_stages_4_and_5(
        self, isolated_studio: Tuple[StudioSession, TestClient, Path]
    ) -> None:
        _sess, client, _tmp = isolated_studio

        r_syn = client.post(
            "/api/blade/synthesize",
            json={
                "sync": True,
                "kind": "cpp",
                "Z": 5,
                "cpp_astern_max_deg": -26.0,
                "cpp_reversal_time_s": 14.0,
                "opt_mode": "direct",
                "export_cad": False,
            },
        )
        assert r_syn.status_code == 200

        # Stage 4 handoff via 2-pass spiral
        st_sp = client.post("/api/spiral/run_two_pass", json={"mode": "surrogate_fast"}).json()
        _assert_no_nan_or_inf_tree(st_sp["blade"]["open_water"], "blade.open_water")
        _assert_no_nan_or_inf_tree(st_sp["spiral"], "spiral")
        _assert_no_nan_or_inf_tree(st_sp["fossen"], "fossen")

        ow0 = st_sp["blade"]["open_water"]
        j_vec = np.asarray(ow0["J"], dtype=float)
        kt_vec = np.asarray(ow0["KT"], dtype=float)
        kq10_vec = np.asarray(ow0["KQ10"], dtype=float)
        assert len(j_vec) >= 6 and len(j_vec) == len(kt_vec) == len(kq10_vec)
        assert float(kt_vec[0]) > float(kt_vec[-1]), "Open-water KT(J) should decrease from bollard toward zero-thrust J"
        assert float(st_sp["spiral"]["rpm_pass2"]) > 0.0
        assert 0.1 < float(st_sp["spiral"]["eta_D"]) < 0.95

        # Stage 5 Fossen actuators & 4-quadrant Wageningen/CPP evaluation across all 4 quadrants + zero crossings
        act0 = st_sp["fossen"]["actuators"]
        assert act0["is_cpp"] is True and act0["propulsor_kind"] == "cpp"
        kt_poly0 = act0["KT_poly"]
        kq_poly0 = act0["KQ_poly"]
        assert len(kt_poly0) == 3 and len(kq_poly0) == 3

        D_m = float(act0["D_m"])
        w_wake = float(act0["w_wake"])
        n0_rps = float(act0["n0_rps"])
        u0_ms = float(st_sp["fossen"]["metadata"]["U0_ms"])

        for u_test in (u0_ms, 0.5 * u0_ms, 0.0, -0.6 * u0_ms):
            for n_test in (n0_rps, 0.4 * n0_rps, 0.0, -0.72 * n0_rps):
                for p_norm in (1.0, 0.35, 0.0, -0.5, -0.95):
                    T_1, Q_1, beta_deg = fossen_mod.wageningen_4quadrant_thrust_torque(
                        u_test, n_test, D_m, 1025.9, w_wake, kt_poly0, kq_poly0, pitch_norm=p_norm
                    )
                    assert math.isfinite(T_1) and math.isfinite(Q_1) and math.isfinite(beta_deg), (
                        f"NaN/Inf in 4-quadrant CPP force at u={u_test}, n={n_test}, pitch_norm={p_norm}: "
                        f"T={T_1}, Q={Q_1}, beta={beta_deg}"
                    )

        # Ahead bollard thrust must be positive; astern CPP pitch (-0.85) with ahead shaft spin (+n0) must reverse thrust (< 0)!
        t_ahead, _, _ = fossen_mod.wageningen_4quadrant_thrust_torque(
            0.2 * u0_ms, n0_rps, D_m, 1025.9, w_wake, kt_poly0, kq_poly0, pitch_norm=1.0
        )
        t_astern_cpp, _, _ = fossen_mod.wageningen_4quadrant_thrust_torque(
            0.2 * u0_ms, n0_rps, D_m, 1025.9, w_wake, kt_poly0, kq_poly0, pitch_norm=-0.85
        )
        assert t_ahead > 0.0 and t_astern_cpp < 0.0, (
            f"4-quadrant CPP pitch reversal failed to reverse thrust sign: T_ahead={t_ahead}, T_astern_cpp={t_astern_cpp}"
        )

        # Verify Stage 3 CPP astern crash-stop pitch handoff into Stage 5 crash-stop trajectory
        st_cs_mild = client.post(
            "/api/fossen/crash_stop",
            json={"machinery_mode": "cpp_slew", "cpp_astern_pitch_deg": -14.0, "cpp_slew_time_s": 14.0},
        ).json()
        st_cs_deep = client.post(
            "/api/fossen/crash_stop",
            json={"machinery_mode": "cpp_slew", "cpp_astern_pitch_deg": -28.0, "cpp_slew_time_s": 14.0},
        ).json()
        cs_mild = st_cs_mild["fossen"]["imo_maneuvers"]["crash_stop"]
        cs_deep = st_cs_deep["fossen"]["imo_maneuvers"]["crash_stop"]
        _assert_no_nan_or_inf_tree(cs_mild, "crash_stop.mild")
        _assert_no_nan_or_inf_tree(cs_deep, "crash_stop.deep")
        assert float(cs_deep["track_reach_over_L"]) < float(cs_mild["track_reach_over_L"]), (
            f"Deeper CPP astern pitch (-28 vs -14 deg) did not shorten crash-stop reach: "
            f"{cs_deep['track_reach_over_L']}L vs {cs_mild['track_reach_over_L']}L"
        )

        # Verify editing Stage 3 radial NURBS pitch curve propagates updated KT(J), KQ(J) to open_water AND Stage 5 KT_poly
        nc_cur = client.get("/api/blade/nurbs_curves").json()
        boosted_pitch = [round(float(x) * 1.15, 5) for x in nc_cur["params"]["pitch_ctrl"]]
        st_after_nurbs = client.post("/api/blade/nurbs_curves", json={"pitch_ctrl": boosted_pitch}).json()["state"]
        ow_after = st_after_nurbs["blade"]["open_water"]
        kt_poly_after = st_after_nurbs["fossen"]["actuators"]["KT_poly"]
        client.post("/api/blade/nurbs_curves", json={"reset": True})

        assert not np.allclose(ow_after["KT"], ow0["KT"], atol=1e-4), (
            f"Stage 3 /api/blade/nurbs_curves +15% pitch edit failed to update blade.open_water KT(J): "
            f"before={ow0['KT'][:4]} vs after={ow_after['KT'][:4]}"
        )
        assert not np.allclose(kt_poly_after, kt_poly0, atol=1e-5), (
            f"Stage 3 /api/blade/nurbs_curves +15% pitch edit failed to propagate updated KT_poly to Stage 5 Fossen: "
            f"before={kt_poly0} vs after={kt_poly_after}"
        )
